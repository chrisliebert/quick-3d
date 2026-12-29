// Copyright (C) 2016-2026 Chris Liebert
//! WebGPU rendering backend powered by `wgpu` (native Vulkan/DX12/Metal and browser `wasm32`).

pub mod compute_features;
pub mod environment;
pub mod lighting;
pub mod pipeline;
pub mod post;
pub mod resources;
pub mod shaders;
pub mod textures;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use frustum_query::frustum::Frustum;
use glam::{Mat4, Vec3};

use crate::backend::{BackendCapabilities, BackendKind, RendererBackend};
use crate::camera::Camera;
use crate::common::{AlphaMode, BoundingSphere, Mesh};
#[cfg(not(target_arch = "wasm32"))]
use crate::renderer::{
    MeshRenderInfo, OverlayBatch, RenderStats, RendererError, ResolvedMaterial, SamplerConfig,
    TextureColorSpace,
};
#[cfg(target_arch = "wasm32")]
use crate::renderer_wasm::{
    MeshRenderInfo, OverlayBatch, RenderStats, RendererError, ResolvedMaterial, SamplerConfig,
    TextureColorSpace,
};
use crate::scene::Scene;
use crate::scenegraph::{CullBvh, CullScratch, SceneGraph};
use crate::shader::Shader;

use self::compute_features::{
    GpuCullObject, GpuMorphParams, WebGpuGiProbeSystem, WebGpuGpuCullSystem,
    WebGpuParticleSystem, WebGpuSkinMorphSystem,
};
use self::environment::{
    OitResources, OverlayResources, SkyboxParamsUniform, SkyboxResources, SsrHistoryTargets,
    WebGpuDecalTable, WebGpuProbeSystem,
};
#[cfg(not(target_arch = "wasm32"))]
use self::environment::WebGpuDecalRecord;
#[cfg(not(target_arch = "wasm32"))]
use self::lighting::{WebGpuDirectionalLightRecord, WebGpuLightRecord};
use self::lighting::WebGpuLightingSystem;
use self::pipeline::{FrameAttachments, LitPipelineCache, LitPipelineKey};
use self::post::{HDR_COLOR_FORMAT, PostFrameStats, WebGpuPostProcessor};
use self::resources::{
    DrawUniformRing, WebGpuDrawUniforms, WebGpuFrameUniforms, WebGpuMaterialSlot,
    WebGpuMaterialUniforms, WebGpuMeshSlot, build_frame_uniforms, create_buffer_init,
};
use self::textures::{
    WebGpuTextureSlot, create_default_cubemap, create_material_sampler, create_skybox_sampler,
    upload_cubemap_rgba8,
};

/// Callback invoked for device-loss or uncaptured GPU error notifications.
#[cfg(not(target_arch = "wasm32"))]
pub type ErrorCallback = Box<dyn FnMut(String) + Send>;
/// Callback invoked for device-loss or uncaptured GPU error notifications (wasm32 non-`Send`).
#[cfg(target_arch = "wasm32")]
pub type ErrorCallback = Box<dyn FnMut(String)>;

/// Backend selection strategy for [`WebGpuBackend`] (`B-169`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum WebGpuBackendPreference {
    /// Prefer WebGPU and automatically fall back to WebGL2 (`GL`) when WebGPU is unavailable.
    #[default]
    Auto,
    /// Require WebGPU without WebGL2/GL fallback.
    WebGpuOnly,
    /// Force the WebGL2 (`GL`) downlevel backend (useful for testing fallback behavior).
    WebGl2,
}

impl WebGpuBackendPreference {
    /// Map the high-level backend preference onto `wgpu::Backends`.
    #[inline]
    #[must_use]
    pub const fn to_backends(self) -> wgpu::Backends {
        match self {
            WebGpuBackendPreference::Auto => {
                #[cfg(target_arch = "wasm32")]
                {
                    wgpu::Backends::BROWSER_WEBGPU.union(wgpu::Backends::GL)
                }
                #[cfg(not(target_arch = "wasm32"))]
                {
                    wgpu::Backends::PRIMARY
                }
            }
            WebGpuBackendPreference::WebGpuOnly => {
                #[cfg(target_arch = "wasm32")]
                {
                    wgpu::Backends::BROWSER_WEBGPU
                }
                #[cfg(not(target_arch = "wasm32"))]
                {
                    wgpu::Backends::PRIMARY
                }
            }
            WebGpuBackendPreference::WebGl2 => wgpu::Backends::GL,
        }
    }
}

/// Runtime configuration used when initializing [`WebGpuBackend`].
#[derive(Clone, Debug)]
pub struct WebGpuConfig {
    /// Preferred GPU adapter power profile.
    pub power_preference: wgpu::PowerPreference,
    /// High-level backend selection preference (`Auto`, `WebGpuOnly`, or `WebGl2`).
    pub backend_preference: WebGpuBackendPreference,
    /// Optional explicit backend mask (`Some(...)` overrides `backend_preference`).
    pub backends: Option<wgpu::Backends>,
    /// Requested MSAA sample count (`1`, `2`, or `4`; clamped to adapter limits).
    pub msaa_samples: u32,
    /// Prefer FIFO/VSync presentation when supported by the surface.
    pub vsync: bool,
    /// Force fallback/software adapter selection when available (useful for headless tests).
    pub force_fallback_adapter: bool,
}

impl Default for WebGpuConfig {
    fn default() -> Self {
        Self {
            power_preference: wgpu::PowerPreference::HighPerformance,
            backend_preference: WebGpuBackendPreference::Auto,
            backends: None,
            msaa_samples: 1,
            vsync: true,
            force_fallback_adapter: false,
        }
    }
}

/// Shared callback/error state owned by [`WebGpuBackend`] and captured by `wgpu` hooks.
struct CallbackSlot {
    device_lost: AtomicBool,
    last_error: Mutex<Option<String>>,
    device_lost_cb: Mutex<Option<ErrorCallback>>,
    uncaptured_error_cb: Mutex<Option<ErrorCallback>>,
}

impl CallbackSlot {
    fn new() -> Self {
        Self {
            device_lost: AtomicBool::new(false),
            last_error: Mutex::new(None),
            device_lost_cb: Mutex::new(None),
            uncaptured_error_cb: Mutex::new(None),
        }
    }

    fn record_error(&self, msg: String) {
        if let Ok(mut guard) = self.last_error.lock() {
            *guard = Some(msg.clone());
        }
        if let Ok(mut guard) = self.uncaptured_error_cb.lock() {
            if let Some(cb) = guard.as_mut() {
                cb(msg);
            }
        }
    }

    fn record_device_lost(&self, msg: String) {
        self.device_lost.store(true, Ordering::SeqCst);
        if let Ok(mut guard) = self.last_error.lock() {
            *guard = Some(msg.clone());
        }
        if let Ok(mut guard) = self.device_lost_cb.lock() {
            if let Some(cb) = guard.as_mut() {
                cb(msg);
            }
        }
    }
}

#[cfg(target_arch = "wasm32")]
struct WasmSendSlot(Arc<CallbackSlot>);
#[cfg(target_arch = "wasm32")]
impl WasmSendSlot {
    fn record_error(&self, msg: String) {
        self.0.record_error(msg);
    }
    fn record_device_lost(&self, msg: String) {
        self.0.record_device_lost(msg);
    }
}
#[cfg(target_arch = "wasm32")]
unsafe impl Send for WasmSendSlot {}
#[cfg(target_arch = "wasm32")]
unsafe impl Sync for WasmSendSlot {}

/// Derive portable [`BackendCapabilities`] from an initialized `wgpu::Adapter`.
#[must_use]
pub fn capabilities_from_adapter(adapter: &wgpu::Adapter) -> BackendCapabilities {
    let features = adapter.features();
    let limits = adapter.limits();
    let info = adapter.get_info();
    let downlevel = adapter.get_downlevel_capabilities();

    let has_compute_flag = downlevel
        .flags
        .contains(wgpu::DownlevelFlags::COMPUTE_SHADERS);
    let is_gl_backend = matches!(info.backend, wgpu::Backend::Gl);
    let is_gl_downlevel = is_gl_backend || !has_compute_flag;
    let compute = !is_gl_downlevel && limits.max_compute_invocations_per_workgroup > 0;
    let storage_buffers = !is_gl_backend
        && limits.max_storage_buffers_per_shader_stage > 0
        && limits.max_storage_buffer_binding_size > 0;
    let multi_draw_indirect = features.contains(wgpu::Features::MULTI_DRAW_INDIRECT_COUNT);
    let draw_indirect_count = features.contains(wgpu::Features::MULTI_DRAW_INDIRECT_COUNT);
    let float16 = features.contains(wgpu::Features::SHADER_F16);
    let float32_filterable = features.contains(wgpu::Features::FLOAT32_FILTERABLE);

    // Core WebGPU guarantees sample counts 1 and 4 for standard renderable color/depth formats.
    let max_sample_count = if is_gl_downlevel { 1 } else { 4 };
    let max_anisotropy = if is_gl_downlevel { 1.0 } else { 16.0 };

    BackendCapabilities {
        compute,
        storage_buffers,
        float16,
        float32_filterable,
        multi_draw_indirect,
        draw_indirect_count,
        max_anisotropy,
        max_sample_count,
        max_storage_buffer_binding_size: limits.max_storage_buffer_binding_size,
        max_storage_buffers_per_shader_stage: limits.max_storage_buffers_per_shader_stage,
        max_texture_dimension_2d: limits.max_texture_dimension_2d,
        ray_tracing_supported: false,
    }
}

fn select_surface_format(caps: &wgpu::SurfaceCapabilities) -> wgpu::TextureFormat {
    caps.formats
        .iter()
        .copied()
        .find(|f| {
            matches!(
                f,
                wgpu::TextureFormat::Bgra8UnormSrgb | wgpu::TextureFormat::Rgba8UnormSrgb
            )
        })
        .unwrap_or_else(|| {
            caps.formats
                .first()
                .copied()
                .unwrap_or(wgpu::TextureFormat::Bgra8UnormSrgb)
        })
}

fn select_present_mode(caps: &wgpu::SurfaceCapabilities, vsync: bool) -> wgpu::PresentMode {
    if vsync {
        if caps.present_modes.contains(&wgpu::PresentMode::Fifo) {
            wgpu::PresentMode::Fifo
        } else {
            caps.present_modes
                .first()
                .copied()
                .unwrap_or(wgpu::PresentMode::Fifo)
        }
    } else if caps.present_modes.contains(&wgpu::PresentMode::Mailbox) {
        wgpu::PresentMode::Mailbox
    } else if caps.present_modes.contains(&wgpu::PresentMode::Immediate) {
        wgpu::PresentMode::Immediate
    } else {
        wgpu::PresentMode::Fifo
    }
}

fn build_instance(config: &WebGpuConfig) -> wgpu::Instance {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = config
        .backends
        .unwrap_or_else(|| config.backend_preference.to_backends());
    wgpu::Instance::new(desc)
}

/// Negotiate device limits appropriate for the selected adapter, using
/// `Limits::downlevel_webgl2_defaults()` on downlevel/WebGL2 adapters.
#[must_use]
fn negotiate_device_limits(adapter: &wgpu::Adapter, caps: &BackendCapabilities) -> wgpu::Limits {
    let adapter_limits = adapter.limits();
    if caps.is_downlevel() {
        let downlevel = wgpu::Limits::downlevel_webgl2_defaults().using_resolution(adapter_limits.clone());
        if downlevel.check_limits(&adapter_limits) {
            downlevel
        } else {
            adapter_limits
        }
    } else {
        adapter_limits
    }
}

async fn init_adapter_and_device(
    instance: &wgpu::Instance,
    compatible_surface: Option<&wgpu::Surface<'_>>,
    config: &WebGpuConfig,
) -> Result<
    (
        wgpu::Adapter,
        wgpu::Device,
        wgpu::Queue,
        BackendCapabilities,
        Arc<CallbackSlot>,
    ),
    RendererError,
> {
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: config.power_preference,
            force_fallback_adapter: config.force_fallback_adapter,
            compatible_surface,
            apply_limit_buckets: false,
        })
        .await
        .map_err(|e| RendererError::VulkanError(format!("WebGPU adapter request failed: {e}")))?;

    let adapter_caps = capabilities_from_adapter(&adapter);
    let adapter_features = adapter.features();

    let mut required_features = wgpu::Features::empty();
    for opt in [
        wgpu::Features::FLOAT32_FILTERABLE,
        wgpu::Features::SHADER_F16,
        wgpu::Features::MULTI_DRAW_INDIRECT_COUNT,
    ] {
        if adapter_features.contains(opt) {
            required_features |= opt;
        }
    }

    let required_limits = negotiate_device_limits(&adapter, &adapter_caps);
    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("quick3d-webgpu-device"),
            required_features,
            required_limits,
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            default_queue: Default::default(),
        })
        .await
        .map_err(|e| RendererError::VulkanError(format!("WebGPU device request failed: {e}")))?;

    let callbacks = Arc::new(CallbackSlot::new());

    {
        #[cfg(not(target_arch = "wasm32"))]
        let err_slot = Arc::clone(&callbacks);
        #[cfg(target_arch = "wasm32")]
        let err_slot = WasmSendSlot(Arc::clone(&callbacks));
        device.on_uncaptured_error(Arc::new(move |error: wgpu::Error| {
            let msg = format!("WebGPU uncaptured error: {error}");
            err_slot.record_error(msg);
        }));
    }

    {
        #[cfg(not(target_arch = "wasm32"))]
        let lost_slot = Arc::clone(&callbacks);
        #[cfg(target_arch = "wasm32")]
        let lost_slot = WasmSendSlot(Arc::clone(&callbacks));
        device.set_device_lost_callback(move |reason: wgpu::DeviceLostReason, message: String| {
            let msg = format!("WebGPU device lost ({reason:?}): {message}");
            lost_slot.record_device_lost(msg);
        });
    }

    Ok((adapter, device, queue, adapter_caps, callbacks))
}

struct PlannedDraw {
    mesh_idx: usize,
    draw_uniform_idx: usize,
    morph_offset: u32,
    cull_backface: bool,
    alpha_blend: bool,
}

fn default_material_record() -> ResolvedMaterial {
    ResolvedMaterial {
        diffuse: [0.8, 0.8, 0.8],
        albedo_slot: None,
        normal_slot: None,
        roughness_slot: None,
        metallic_slot: None,
        height_slot: None,
        emissive_slot: None,
        ao_slot: None,
        clearcoat_normal_slot: None,
        parallax_enabled: false,
        metallic_factor: 0.0,
        roughness_factor: 0.85,
        opacity: 1.0,
        alpha_mode: AlphaMode::Opaque,
        double_sided: false,
        uv_scale: [1.0, 1.0],
        uv_offset: [0.0, 0.0],
        emissive_factor: [0.0, 0.0, 0.0],
        unlit: false,
        clearcoat_factor: 0.0,
        clearcoat_roughness: 0.0,
        sheen_color: [0.0, 0.0, 0.0],
        sheen_roughness: 0.0,
        transmission_factor: 0.0,
        ior: crate::common::DEFAULT_IOR,
    }
}

/// Cached offscreen target + CPU-mappable readback buffer reused across multi-shot captures.
#[cfg(not(target_arch = "wasm32"))]
struct ReadbackCache {
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
    color_tex: wgpu::Texture,
    color_view: wgpu::TextureView,
    staging: wgpu::Buffer,
    padded_bpr: u32,
}

/// WebGPU implementation of [`RendererBackend`].
///
/// Works with both native `wgpu` adapters (Vulkan/DX12/Metal/software) and browser
/// `wasm32` `HtmlCanvasElement` surfaces.
pub struct WebGpuBackend {
    _instance: wgpu::Instance,
    adapter: wgpu::Adapter,
    device: wgpu::Device,
    queue: wgpu::Queue,
    surface: Option<wgpu::Surface<'static>>,
    surface_config: Option<wgpu::SurfaceConfiguration>,
    surface_format: wgpu::TextureFormat,
    extent: (u32, u32),
    capabilities: BackendCapabilities,
    callbacks: Arc<CallbackSlot>,
    config: WebGpuConfig,
    msaa_samples: u32,
    sampler_config: SamplerConfig,

    pipeline_cache: LitPipelineCache,
    frame_uniform_buffer: wgpu::Buffer,
    draw_ring: DrawUniformRing,
    frame_bind_group: wgpu::BindGroup,
    lighting: WebGpuLightingSystem,
    lighting_bind_group: wgpu::BindGroup,
    skybox: SkyboxResources,
    skybox_bind_group: wgpu::BindGroup,
    probes: WebGpuProbeSystem,
    ssr_history: SsrHistoryTargets,
    oit: OitResources,
    overlay: OverlayResources,
    decals: WebGpuDecalTable,
    skin_morph: WebGpuSkinMorphSystem,
    gpu_cull: WebGpuGpuCullSystem,
    particles: WebGpuParticleSystem,
    gi: WebGpuGiProbeSystem,
    extra_bind_group: wgpu::BindGroup,
    post: WebGpuPostProcessor,
    last_post_stats: PostFrameStats,
    attachments: FrameAttachments,

    white_tex: WebGpuTextureSlot,
    flat_normal_tex: WebGpuTextureSlot,
    material_sampler: wgpu::Sampler,
    skybox_sampler: wgpu::Sampler,
    skybox_tex: wgpu::Texture,
    skybox_view: wgpu::TextureView,
    skybox_mip_count: u32,
    has_custom_cubemap: bool,

    texture_slots: Vec<Option<WebGpuTextureSlot>>,
    material_slots: Vec<Option<WebGpuMaterialSlot>>,
    default_material: WebGpuMaterialSlot,
    mesh_slots: Vec<Option<WebGpuMeshSlot>>,

    scene_bounds: BoundingSphere,
    skybox_enabled: bool,
    shadows_enabled: bool,
    local_lights_enabled: bool,
    reflections_enabled: bool,
    overlay_batch: OverlayBatch,
    selected_mesh_indices: Vec<usize>,

    cull_scratch: CullScratch,
    visible_scratch: Vec<usize>,
    opaque_scratch: Vec<usize>,
    blended_scratch: Vec<(f32, usize)>,
    draw_uniforms_scratch: Vec<WebGpuDrawUniforms>,
    planned_draws_scratch: Vec<PlannedDraw>,
    fixed_dt: Option<f32>,
    last_baked_probe_id: Option<usize>,
    headless_target: Option<(u32, u32, wgpu::TextureFormat, wgpu::Texture, wgpu::TextureView)>,
    #[cfg(not(target_arch = "wasm32"))]
    last_particle_time: Option<std::time::Instant>,
    #[cfg(not(target_arch = "wasm32"))]
    readback_cache: Option<ReadbackCache>,
}

impl WebGpuBackend {
    #[allow(clippy::too_many_arguments)]
    fn build_state(
        instance: wgpu::Instance,
        adapter: wgpu::Adapter,
        device: wgpu::Device,
        queue: wgpu::Queue,
        surface: Option<wgpu::Surface<'static>>,
        surface_config: Option<wgpu::SurfaceConfiguration>,
        surface_format: wgpu::TextureFormat,
        extent: (u32, u32),
        capabilities: BackendCapabilities,
        callbacks: Arc<CallbackSlot>,
        config: WebGpuConfig,
    ) -> Result<Self, RendererError> {
        let msaa_samples = capabilities.clamp_msaa_samples(config.msaa_samples);
        let sampler_config = SamplerConfig::default();
        let cube_array_supported = adapter
            .get_downlevel_capabilities()
            .flags
            .contains(wgpu::DownlevelFlags::CUBE_ARRAY_TEXTURES);

        let frame_uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("quick3d-webgpu-frame-ubo"),
            size: std::mem::size_of::<WebGpuFrameUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let min_align = device.limits().min_uniform_buffer_offset_alignment;
        let draw_ring = DrawUniformRing::new(&device, min_align, 64);

        let lighting = WebGpuLightingSystem::new(
            &device,
            &queue,
            &capabilities,
            cube_array_supported,
            &frame_uniform_buffer,
            &draw_ring.buffer,
        );
        let pipeline_cache =
            LitPipelineCache::new(&device, lighting.local_cube_array_view.is_some());

        let white_tex = WebGpuTextureSlot::solid_1x1(
            &device,
            &queue,
            &capabilities,
            "quick3d-webgpu-white",
            [255, 255, 255, 255],
            TextureColorSpace::Srgb,
        )?;
        let flat_normal_tex = WebGpuTextureSlot::solid_1x1(
            &device,
            &queue,
            &capabilities,
            "quick3d-webgpu-flat-normal",
            [128, 128, 255, 255],
            TextureColorSpace::Linear,
        )?;
        let material_sampler = create_material_sampler(&device, sampler_config, &capabilities);
        let skybox_sampler = create_skybox_sampler(&device);
        let (skybox_tex, skybox_view, skybox_mip_count) = create_default_cubemap(&device, &queue);

        let frame_bind_group = Self::create_frame_bind_group(
            &device,
            &pipeline_cache.frame_bgl,
            &frame_uniform_buffer,
            &draw_ring.buffer,
            &skybox_view,
            &skybox_sampler,
        );

        let skybox = SkyboxResources::new(&device, &queue);
        let skybox_bind_group = skybox.create_bind_group(
            &device,
            &frame_uniform_buffer,
            &skybox_view,
            &skybox_sampler,
        );
        let probes = WebGpuProbeSystem::new(&device, &queue, &capabilities);
        let post = WebGpuPostProcessor::new(&device, &queue, &capabilities, extent.0, extent.1);
        let ssr_history = SsrHistoryTargets::new(&device, extent.0, extent.1, HDR_COLOR_FORMAT);
        let oit = OitResources::new(
            &device,
            extent.0,
            extent.1,
            &pipeline_cache.pipeline_layout,
        );
        let overlay = OverlayResources::new(&device);
        let decals = WebGpuDecalTable::default();
        let skin_morph = WebGpuSkinMorphSystem::new(&device, &queue);
        let gpu_cull = WebGpuGpuCullSystem::new(&device, &queue, &capabilities);
        let particles = WebGpuParticleSystem::new(&device, &queue, &capabilities);
        let gi = WebGpuGiProbeSystem::new(&device, &queue, &capabilities);
        let extra_bind_group = Self::create_extra_bind_group(
            &device,
            &pipeline_cache.extra_bgl,
            &skin_morph,
            &gi,
        );
        let mut lighting = lighting;
        lighting.update_shadow_skin_bg(
            &device,
            &skin_morph.skin_matrices_buf,
            &skin_morph.skin_influences_buf,
            &skin_morph.morph_params_ring,
            &skin_morph.morph_deltas_buf,
            &skin_morph.morph_weights_buf,
        );
        let lighting_bind_group = Self::create_lighting_bind_group(
            &device,
            &pipeline_cache.lighting_bgl,
            &lighting,
            &probes.fallback_view,
            &ssr_history,
        );

        let default_mat_resolved = default_material_record();
        let default_mat_buf = create_buffer_init(
            &device,
            &queue,
            "quick3d-webgpu-default-mat",
            bytemuck::bytes_of(&WebGpuMaterialUniforms::from_resolved(&default_mat_resolved)),
            wgpu::BufferUsages::UNIFORM,
        );
        let default_mat_bg = Self::create_material_bind_group(
            &device,
            &pipeline_cache.material_bgl,
            &default_mat_buf,
            &default_mat_resolved,
            &[],
            &white_tex,
            &flat_normal_tex,
            &material_sampler,
        );

        let attachments =
            FrameAttachments::new(&device, extent.0, extent.1, msaa_samples, HDR_COLOR_FORMAT);

        Ok(Self {
            _instance: instance,
            adapter,
            device,
            queue,
            surface,
            surface_config,
            surface_format,
            extent,
            capabilities,
            callbacks,
            config,
            msaa_samples,
            sampler_config,
            pipeline_cache,
            frame_uniform_buffer,
            draw_ring,
            frame_bind_group,
            lighting,
            lighting_bind_group,
            skybox,
            skybox_bind_group,
            probes,
            ssr_history,
            oit,
            overlay,
            decals,
            skin_morph,
            gpu_cull,
            particles,
            gi,
            extra_bind_group,
            post,
            last_post_stats: PostFrameStats::default(),
            attachments,
            white_tex,
            flat_normal_tex,
            material_sampler,
            skybox_sampler,
            skybox_tex,
            skybox_view,
            skybox_mip_count,
            has_custom_cubemap: false,
            texture_slots: Vec::new(),
            material_slots: Vec::new(),
            default_material: WebGpuMaterialSlot {
                uniform_buffer: default_mat_buf,
                resolved: default_mat_resolved,
                bind_group: Some(default_mat_bg),
            },
            mesh_slots: Vec::new(),
            scene_bounds: BoundingSphere {
                center: Vec3::ZERO,
                radius: 1.0,
            },
            skybox_enabled: true,
            shadows_enabled: true,
            local_lights_enabled: true,
            reflections_enabled: true,
            overlay_batch: OverlayBatch::default(),
            selected_mesh_indices: Vec::new(),
            cull_scratch: CullScratch::default(),
            visible_scratch: Vec::new(),
            opaque_scratch: Vec::new(),
            blended_scratch: Vec::new(),
            draw_uniforms_scratch: Vec::new(),
            planned_draws_scratch: Vec::new(),
            fixed_dt: None,
            last_baked_probe_id: None,
            headless_target: None,
            #[cfg(not(target_arch = "wasm32"))]
            last_particle_time: None,
            #[cfg(not(target_arch = "wasm32"))]
            readback_cache: None,
        })
    }

    fn create_frame_bind_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        frame_ubo: &wgpu::Buffer,
        draw_ring: &wgpu::Buffer,
        skybox_view: &wgpu::TextureView,
        skybox_sampler: &wgpu::Sampler,
    ) -> wgpu::BindGroup {
        let draw_size =
            core::num::NonZeroU64::new(std::mem::size_of::<WebGpuDrawUniforms>() as u64);
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("quick3d-webgpu-frame-bg"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: frame_ubo.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: draw_ring,
                        offset: 0,
                        size: draw_size,
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(skybox_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(skybox_sampler),
                },
            ],
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn create_material_bind_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        mat_ubo: &wgpu::Buffer,
        resolved: &ResolvedMaterial,
        textures: &[Option<WebGpuTextureSlot>],
        white: &WebGpuTextureSlot,
        flat_normal: &WebGpuTextureSlot,
        sampler: &wgpu::Sampler,
    ) -> wgpu::BindGroup {
        fn pick_view<'a>(
            slot: Option<usize>,
            textures: &'a [Option<WebGpuTextureSlot>],
            fallback: &'a WebGpuTextureSlot,
        ) -> &'a wgpu::TextureView {
            slot.and_then(|i| textures.get(i))
                .and_then(Option::as_ref)
                .map(|t| &t.view)
                .unwrap_or(&fallback.view)
        }
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("quick3d-webgpu-material-bg"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: mat_ubo.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(pick_view(
                        resolved.albedo_slot,
                        textures,
                        white,
                    )),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(pick_view(
                        resolved.normal_slot,
                        textures,
                        flat_normal,
                    )),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(pick_view(
                        resolved.roughness_slot,
                        textures,
                        white,
                    )),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(pick_view(
                        resolved.metallic_slot,
                        textures,
                        white,
                    )),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(pick_view(
                        resolved.height_slot,
                        textures,
                        white,
                    )),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(pick_view(
                        resolved.emissive_slot,
                        textures,
                        white,
                    )),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(pick_view(
                        resolved.ao_slot,
                        textures,
                        white,
                    )),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(pick_view(
                        resolved.clearcoat_normal_slot,
                        textures,
                        flat_normal,
                    )),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
            ],
        })
    }

    fn create_lighting_bind_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        lighting: &WebGpuLightingSystem,
        probe_view: &wgpu::TextureView,
        ssr_history: &SsrHistoryTargets,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("quick3d-webgpu-lighting-bg"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: lighting.lights_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: lighting.cluster_grid_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: lighting.cluster_indices_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: lighting.decal_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: lighting.decal_cluster_grid_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: lighting.decal_cluster_indices_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(&lighting.csm_array_view),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::Sampler(&lighting.shadow_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(
                        lighting.local_shadow_binding_view(),
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::TextureView(probe_view),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: wgpu::BindingResource::TextureView(&ssr_history.color_view),
                },
                wgpu::BindGroupEntry {
                    binding: 11,
                    resource: wgpu::BindingResource::TextureView(&ssr_history.depth_view),
                },
            ],
        })
    }

    fn create_extra_bind_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        skin_morph: &WebGpuSkinMorphSystem,
        gi: &WebGpuGiProbeSystem,
    ) -> wgpu::BindGroup {
        let mp_size = core::num::NonZeroU64::new(std::mem::size_of::<GpuMorphParams>() as u64);
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("quick3d-webgpu-extra-bg"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: skin_morph.skin_matrices_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: skin_morph.skin_influences_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &skin_morph.morph_params_ring,
                        offset: 0,
                        size: mp_size,
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: skin_morph.morph_deltas_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: skin_morph.morph_weights_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: gi.gi_ubo.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: gi.probes_buf.as_entire_binding(),
                },
            ],
        })
    }

    fn rebuild_extra_bind_group(&mut self) {
        self.extra_bind_group = Self::create_extra_bind_group(
            &self.device,
            &self.pipeline_cache.extra_bgl,
            &self.skin_morph,
            &self.gi,
        );
        self.lighting.update_shadow_skin_bg(
            &self.device,
            &self.skin_morph.skin_matrices_buf,
            &self.skin_morph.skin_influences_buf,
            &self.skin_morph.morph_params_ring,
            &self.skin_morph.morph_deltas_buf,
            &self.skin_morph.morph_weights_buf,
        );
    }

    fn rebuild_lighting_bind_group(&mut self, camera_pos: Vec3) {
        self.last_baked_probe_id = self.probes.nearest_baked(camera_pos).map(|p| p.id);
        let probe_view = self.probes.active_view(camera_pos);
        self.lighting_bind_group = Self::create_lighting_bind_group(
            &self.device,
            &self.pipeline_cache.lighting_bgl,
            &self.lighting,
            probe_view,
            &self.ssr_history,
        );
    }

    fn rebuild_frame_bind_group(&mut self) {
        self.frame_bind_group = Self::create_frame_bind_group(
            &self.device,
            &self.pipeline_cache.frame_bgl,
            &self.frame_uniform_buffer,
            &self.draw_ring.buffer,
            &self.skybox_view,
            &self.skybox_sampler,
        );
        self.skybox_bind_group = self.skybox.create_bind_group(
            &self.device,
            &self.frame_uniform_buffer,
            &self.skybox_view,
            &self.skybox_sampler,
        );
        self.lighting.rebuild_shadow_frame_bg(
            &self.device,
            &self.frame_uniform_buffer,
            &self.draw_ring.buffer,
        );
    }

    fn invalidate_material_bind_groups(&mut self) {
        for slot in self.material_slots.iter_mut().flatten() {
            slot.bind_group = None;
        }
        self.default_material.bind_group = Some(Self::create_material_bind_group(
            &self.device,
            &self.pipeline_cache.material_bgl,
            &self.default_material.uniform_buffer,
            &self.default_material.resolved,
            &self.texture_slots,
            &self.white_tex,
            &self.flat_normal_tex,
            &self.material_sampler,
        ));
    }

    fn ensure_material_bind_groups(&mut self) {
        for slot in self.material_slots.iter_mut().flatten() {
            if slot.bind_group.is_none() {
                slot.bind_group = Some(Self::create_material_bind_group(
                    &self.device,
                    &self.pipeline_cache.material_bgl,
                    &slot.uniform_buffer,
                    &slot.resolved,
                    &self.texture_slots,
                    &self.white_tex,
                    &self.flat_normal_tex,
                    &self.material_sampler,
                ));
            }
        }
    }

    /// Create a headless offscreen `WebGpuBackend` without a window surface.
    pub async fn new_headless(
        width: u32,
        height: u32,
        config: WebGpuConfig,
    ) -> Result<Self, RendererError> {
        let instance = build_instance(&config);
        let (adapter, device, queue, capabilities, callbacks) =
            init_adapter_and_device(&instance, None, &config).await?;
        let extent = (width.max(1), height.max(1));
        Self::build_state(
            instance,
            adapter,
            device,
            queue,
            None,
            None,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            extent,
            capabilities,
            callbacks,
            config,
        )
    }

    /// Create a `WebGpuBackend` targeting a native window handle.
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn from_window_handle(
        target: impl Into<wgpu::SurfaceTarget<'static>>,
        width: u32,
        height: u32,
        config: WebGpuConfig,
    ) -> Result<Self, RendererError> {
        let instance = build_instance(&config);
        let surface = instance
            .create_surface(target)
            .map_err(|e| RendererError::VulkanError(format!("WebGPU create_surface failed: {e}")))?;
        Self::finish_with_surface(instance, surface, width, height, config).await
    }

    /// Create a `WebGpuBackend` from raw platform display/window handles.
    ///
    /// # Safety
    /// `raw_display_handle` and `raw_window_handle` must refer to a valid window
    /// that outlives the returned `WebGpuBackend`.
    #[cfg(not(target_arch = "wasm32"))]
    pub async unsafe fn from_raw_handles(
        raw_display_handle: raw_window_handle::RawDisplayHandle,
        raw_window_handle: raw_window_handle::RawWindowHandle,
        width: u32,
        height: u32,
        config: WebGpuConfig,
    ) -> Result<Self, RendererError> {
        let instance = build_instance(&config);
        let surface = unsafe {
            instance.create_surface_unsafe(wgpu::SurfaceTargetUnsafe::RawHandle {
                raw_display_handle: Some(raw_display_handle),
                raw_window_handle,
            })
        }
        .map_err(|e| {
            RendererError::VulkanError(format!("WebGPU create_surface_unsafe failed: {e}"))
        })?;
        Self::finish_with_surface(instance, surface, width, height, config).await
    }

    /// Create a `WebGpuBackend` targeting a browser `HtmlCanvasElement`.
    #[cfg(target_arch = "wasm32")]
    pub async fn from_canvas(
        canvas: web_sys::HtmlCanvasElement,
        width: u32,
        height: u32,
        config: WebGpuConfig,
    ) -> Result<Self, RendererError> {
        let instance = build_instance(&config);
        let surface = instance
            .create_surface(wgpu::SurfaceTarget::Canvas(canvas))
            .map_err(|e| RendererError::VulkanError(format!("WebGPU canvas surface failed: {e}")))?;
        Self::finish_with_surface(instance, surface, width, height, config).await
    }

    async fn finish_with_surface(
        instance: wgpu::Instance,
        surface: wgpu::Surface<'static>,
        width: u32,
        height: u32,
        config: WebGpuConfig,
    ) -> Result<Self, RendererError> {
        let (adapter, device, queue, capabilities, callbacks) =
            init_adapter_and_device(&instance, Some(&surface), &config).await?;
        let surf_caps = surface.get_capabilities(&adapter);
        let format = select_surface_format(&surf_caps);
        let present_mode = select_present_mode(&surf_caps, config.vsync);
        let alpha_mode = surf_caps
            .alpha_modes
            .first()
            .copied()
            .unwrap_or(wgpu::CompositeAlphaMode::Auto);
        let extent = (width.max(1), height.max(1));
        let surface_config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            format,
            color_space: wgpu::SurfaceColorSpace::Auto,
            width: extent.0,
            height: extent.1,
            present_mode,
            desired_maximum_frame_latency: 2,
            alpha_mode,
            view_formats: vec![],
        };
        surface.configure(&device, &surface_config);

        Self::build_state(
            instance,
            adapter,
            device,
            queue,
            Some(surface),
            Some(surface_config),
            format,
            extent,
            capabilities,
            callbacks,
            config,
        )
    }

    /// Borrow the underlying `wgpu::Device`.
    #[inline]
    #[must_use]
    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    /// Borrow the underlying `wgpu::Queue`.
    #[inline]
    #[must_use]
    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    /// Borrow the underlying `wgpu::Adapter`.
    #[inline]
    #[must_use]
    pub fn adapter(&self) -> &wgpu::Adapter {
        &self.adapter
    }

    /// Active adapter metadata (driver name, backend family, device type).
    #[must_use]
    pub fn adapter_info(&self) -> wgpu::AdapterInfo {
        self.adapter.get_info()
    }

    /// Active color attachment format used for presentation or offscreen rendering.
    #[inline]
    #[must_use]
    pub fn surface_format(&self) -> wgpu::TextureFormat {
        self.surface_format
    }

    /// Active backend configuration.
    #[inline]
    #[must_use]
    pub fn config(&self) -> &WebGpuConfig {
        &self.config
    }

    /// Active capabilities detected from the adapter.
    #[inline]
    #[must_use]
    pub fn backend_capabilities(&self) -> BackendCapabilities {
        self.capabilities
    }

    /// Returns `true` when running on a downlevel (e.g. WebGL2) adapter without compute/SSBOs.
    #[inline]
    #[must_use]
    pub fn is_downlevel(&self) -> bool {
        self.capabilities.is_downlevel()
    }

    /// Active graphics API label reported by the selected adapter (`"webgl2"` or `"webgpu"`).
    #[must_use]
    pub fn backend_label(&self) -> &'static str {
        match self.adapter.get_info().backend {
            wgpu::Backend::Gl => "webgl2",
            wgpu::Backend::BrowserWebGpu => "webgpu",
            wgpu::Backend::Vulkan => "webgpu-vulkan",
            wgpu::Backend::Metal => "webgpu-metal",
            wgpu::Backend::Dx12 => "webgpu-dx12",
            wgpu::Backend::Noop => "webgpu-noop",
        }
    }

    /// Human-readable capability report detailing active vs degraded features.
    #[must_use]
    pub fn active_feature_report(&self) -> String {
        format!(
            "backend={} ({}); {}",
            self.backend_label(),
            self.adapter.get_info().name,
            self.capabilities.active_feature_report()
        )
    }

    /// Add a portable [`WebGpuLightRecord`] directly (usable on both native and `wasm32`).
    pub fn add_light_record(&mut self, record: lighting::WebGpuLightRecord) -> Option<usize> {
        let id = self.lighting.lights.add(record);
        if id.is_some() {
            self.lighting.shadow_dirty = true;
        }
        id
    }

    /// Active MSAA sample count (`1`, `2`, or `4`).
    #[inline]
    #[must_use]
    pub fn msaa_samples(&self) -> u32 {
        self.msaa_samples
    }

    /// Returns `true` because the WebGPU backend renders into an `Rgba16Float` HDR target.
    #[inline]
    #[must_use]
    pub fn hdr_target_enabled(&self) -> bool {
        true
    }

    /// Post-processing pass execution summary from the most recent frame.
    #[inline]
    #[must_use]
    pub fn last_post_stats(&self) -> PostFrameStats {
        self.last_post_stats
    }

    /// Returns `false` because hardware RT bounce GI is unsupported on core WebGPU.
    #[inline]
    #[must_use]
    pub fn is_gi_rt_bounce_supported(&self) -> bool {
        self.gi.is_rt_bounce_supported()
    }

    /// Human-readable status explaining WebGPU's non-RT SH L2 GI mode.
    #[inline]
    #[must_use]
    pub fn gi_rt_bounce_report(&self) -> &'static str {
        self.gi.rt_bounce_report()
    }

    /// Borrow the WebGPU post-processing subsystem.
    #[inline]
    #[must_use]
    pub fn post_processor(&self) -> &WebGpuPostProcessor {
        &self.post
    }

    /// Mutably borrow the WebGPU post-processing subsystem.
    #[inline]
    #[must_use]
    pub fn post_processor_mut(&mut self) -> &mut WebGpuPostProcessor {
        &mut self.post
    }

    /// Update requested MSAA sample count (clamped to [`BackendCapabilities::max_sample_count`]).
    pub fn set_msaa_samples(&mut self, samples: u32) {
        let clamped = self.capabilities.clamp_msaa_samples(samples);
        if clamped != self.msaa_samples {
            self.msaa_samples = clamped;
            self.config.msaa_samples = clamped;
            self.attachments = FrameAttachments::new(
                &self.device,
                self.extent.0,
                self.extent.1,
                self.msaa_samples,
                HDR_COLOR_FORMAT,
            );
        }
    }

    /// Active material sampler configuration.
    #[inline]
    #[must_use]
    pub fn sampler_config(&self) -> SamplerConfig {
        self.sampler_config
    }

    /// Reconfigure the shared material sampler (clamping anisotropy to backend limits).
    pub fn set_sampler_config(&mut self, config: SamplerConfig) {
        self.sampler_config = config;
        self.material_sampler =
            create_material_sampler(&self.device, config, &self.capabilities);
        self.invalidate_material_bind_groups();
    }

    /// Trigger the registered device-lost callback with a synthetic reason message
    /// (used by integration tests verifying device-loss hook wiring).
    #[doc(hidden)]
    pub fn notify_device_lost(&self, reason: &str) {
        self.callbacks
            .record_device_lost(format!("WebGPU device lost (Simulated): {reason}"));
    }

    /// Trigger the registered uncaptured-error callback with a synthetic message.
    #[doc(hidden)]
    pub fn notify_uncaptured_error(&self, message: &str) {
        self.callbacks.record_error(message.to_string());
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_lit_pass(
        &mut self,
        _target_texture: &wgpu::Texture,
        target_view: &wgpu::TextureView,
        color_format: wgpu::TextureFormat,
        width: u32,
        height: u32,
        camera: &Camera,
        scene: &Scene,
        scene_graph: &mut SceneGraph,
        cull_bvh: &mut CullBvh,
        mesh_infos: &[MeshRenderInfo],
    ) -> Result<(wgpu::CommandBuffer, RenderStats), RendererError> {
        let max_dim = self.capabilities.max_texture_dimension_2d.max(1);
        let w = width.clamp(1, max_dim);
        let h = height.clamp(1, max_dim);
        let sc = self.msaa_samples.max(1);
        let hdr_format = HDR_COLOR_FORMAT;
        if !self.attachments.matches(w, h, sc, hdr_format) {
            self.attachments = FrameAttachments::new(&self.device, w, h, sc, hdr_format);
        }
        self.post.ensure_size(&self.device, w, h);

        // 1. Update scene graph and BVH-cull visible meshes.
        scene_graph.refresh_all_transforms();
        let frustum = Frustum::from_modelview_and_projection_2d(
            &camera.modelview_matrix,
            &camera.projection_matrix,
        );
        self.visible_scratch.clear();
        cull_bvh.collect_visible_into(
            scene_graph,
            &frustum,
            &mut self.cull_scratch,
            &mut self.visible_scratch,
        );

        let total_objects = self
            .mesh_slots
            .iter()
            .filter(|s| s.as_ref().map(|m| m.alive).unwrap_or(false))
            .count();

        // 2. Partition visible meshes into opaque (sorted by texture) and blended (back-to-front).
        self.opaque_scratch.clear();
        self.blended_scratch.clear();
        for &mesh_idx in &self.visible_scratch {
            let Some(slot) = self.mesh_slots.get(mesh_idx).and_then(Option::as_ref) else {
                continue;
            };
            if !slot.alive || slot.index_count == 0 {
                continue;
            }
            let info = mesh_infos.get(mesh_idx);
            if let Some(i) = info {
                if !i.alive {
                    continue;
                }
            }
            let alpha_mode = info.map(|i| i.alpha_mode).unwrap_or(AlphaMode::Opaque);
            if matches!(alpha_mode, AlphaMode::Blend) {
                let dist_sq = slot
                    .model
                    .w_axis
                    .truncate()
                    .distance_squared(camera.position);
                self.blended_scratch.push((dist_sq, mesh_idx));
            } else {
                self.opaque_scratch.push(mesh_idx);
            }
        }
        self.opaque_scratch.sort_unstable_by_key(|&idx| {
            (
                mesh_infos.get(idx).map(|i| i.texture_index).unwrap_or(0),
                idx,
            )
        });
        self.blended_scratch.sort_by(|a, b| b.0.total_cmp(&a.0));

        // 3. Populate dynamic per-draw uniform ring & skin/morph SSBOs.
        self.draw_uniforms_scratch.clear();
        self.planned_draws_scratch.clear();
        let mut draw_mesh_indices: Vec<usize> = Vec::with_capacity(
            self.opaque_scratch.len() + self.blended_scratch.len(),
        );
        for &mesh_idx in self
            .opaque_scratch
            .iter()
            .chain(self.blended_scratch.iter().map(|(_, idx)| idx))
        {
            if self.mesh_slots.get(mesh_idx).and_then(Option::as_ref).is_some() {
                draw_mesh_indices.push(mesh_idx);
            }
        }
        let (extra_reallocated, skin_morph_meta) =
            self.skin_morph
                .prepare(&self.device, &self.queue, &draw_mesh_indices);
        if extra_reallocated {
            self.rebuild_extra_bind_group();
        }
        self.gi.sync_uniforms(&self.queue);

        let mut visible_triangles = 0usize;
        let mut cull_objects: Vec<GpuCullObject> = Vec::with_capacity(draw_mesh_indices.len());

        for (meta_idx, &mesh_idx) in draw_mesh_indices.iter().enumerate() {
            let Some(slot) = self.mesh_slots.get(mesh_idx).and_then(Option::as_ref) else {
                continue;
            };
            let mat = scene
                .meshes
                .get(mesh_idx)
                .and_then(|m| scene.materials.get(m.material_index));
            let info = mesh_infos.get(mesh_idx);
            let mat_diffuse = info.map(|i| i.material_diffuse).unwrap_or_else(|| {
                let rgb = mat.map(|m| m.diffuse).unwrap_or([0.8, 0.8, 0.8]);
                [rgb[0], rgb[1], rgb[2], 0.0]
            });
            let alpha_mode = info
                .map(|i| i.alpha_mode)
                .or_else(|| mat.map(|m| m.alpha_mode))
                .unwrap_or(AlphaMode::Opaque);
            let double_sided = info
                .map(|i| i.double_sided)
                .or_else(|| mat.map(|m| m.double_sided))
                .unwrap_or(false);

            let key = LitPipelineKey::for_mesh(alpha_mode, double_sided, sc, hdr_format);
            let (skin_w, morph_offset) = skin_morph_meta
                .get(meta_idx)
                .copied()
                .unwrap_or(([0.0; 3], 0));
            let mut normal_cols = slot.normal_cols;
            normal_cols[0][3] = skin_w[0];
            normal_cols[1][3] = skin_w[1];
            normal_cols[2][3] = skin_w[2];
            let draw_uniform_idx = self.draw_uniforms_scratch.len();
            self.draw_uniforms_scratch.push(WebGpuDrawUniforms::from_parts(
                slot.model,
                normal_cols,
                mat_diffuse,
            ));
            self.planned_draws_scratch.push(PlannedDraw {
                mesh_idx,
                draw_uniform_idx,
                morph_offset,
                cull_backface: key.cull_backface,
                alpha_blend: key.alpha_blend,
            });
            let (world_min, world_max, sphere_center, sphere_radius) = slot.world_bounds();
            cull_objects.push(GpuCullObject {
                sphere_center_radius: [
                    sphere_center.x,
                    sphere_center.y,
                    sphere_center.z,
                    sphere_radius,
                ],
                aabb_min: [world_min.x, world_min.y, world_min.z, 0.0],
                aabb_max: [world_max.x, world_max.y, world_max.z, 0.0],
                cmd0: [slot.index_count, slot.instance_count, 0, 0],
                cmd1: [0, 0, 0, 0],
            });
            visible_triangles += (slot.index_count as usize / 3) * (slot.instance_count as usize);
        }

        if self
            .draw_ring
            .ensure_capacity(&self.device, self.draw_uniforms_scratch.len())
        {
            self.rebuild_frame_bind_group();
        }
        self.draw_ring
            .upload(&self.queue, &self.draw_uniforms_scratch);

        // 4. Upload dynamic lights, decals, ensure cluster grid & SSR history, build FrameUniforms.
        let (active_lights, shadow_candidates, lights_reallocated) =
            self.lighting.upload_lights(&self.device, &self.queue);
        let packed_decals = self.decals.pack();
        let active_decals = packed_decals.len();
        let decals_reallocated = self
            .lighting
            .ensure_decal_capacity(&self.device, active_decals);
        if active_decals > 0 {
            self.queue.write_buffer(
                &self.lighting.decal_buffer,
                0,
                bytemuck::cast_slice(packed_decals),
            );
        }
        let grid_reallocated = self.lighting.ensure_cluster_grid(&self.device, w, h);
        let mut ssr_reallocated = false;
        if !self.ssr_history.matches(w, h, hdr_format) {
            self.ssr_history = SsrHistoryTargets::new(&self.device, w, h, hdr_format);
            ssr_reallocated = true;
        }
        let nearest_baked_probe_id = self.probes.nearest_baked(camera.position).map(|p| p.id);
        if lights_reallocated
            || decals_reallocated
            || grid_reallocated
            || ssr_reallocated
            || nearest_baked_probe_id != self.last_baked_probe_id
        {
            self.rebuild_lighting_bind_group(camera.position);
        }

        // Lit pass renders linear HDR into `hdr_target`; tonemapping runs in the compositor.
        let mut frame_ubo = build_frame_uniforms(
            camera.projection_matrix,
            camera.modelview_matrix,
            Mat4::IDENTITY.to_cols_array_2d(),
            Vec3::new(30.0, 60.0, 20.0),
            w,
            h,
            self.reflections_enabled,
            self.skybox_enabled,
            self.has_custom_cubemap,
            self.skybox_mip_count,
            false,
        );
        frame_ubo.reflection_params[3] =
            if self.reflections_enabled && self.ssr_history.valid && sc == 1 {
                1.0
            } else {
                0.0
            };
        if let Some(probe) = self.probes.nearest_baked(camera.position) {
            frame_ubo.probe_position = [
                probe.position.x,
                probe.position.y,
                probe.position.z,
                probe.radius,
            ];
            frame_ubo.probe_box_min = [
                probe.aabb_min.x,
                probe.aabb_min.y,
                probe.aabb_min.z,
                if probe.parallax_corrected { 1.0 } else { 0.0 },
            ];
            frame_ubo.probe_box_max = [probe.aabb_max.x, probe.aabb_max.y, probe.aabb_max.z, 0.0];
        }

        let local_shadow_slots = self.lighting.fill_frame_uniforms(
            &mut frame_ubo,
            camera,
            &self.scene_bounds,
            active_lights,
            &shadow_candidates,
            active_decals,
            self.decals.enabled,
        );
        let cast_primary_shadow = frame_ubo.light_pos[3] > 0.5;
        self.queue
            .write_buffer(&self.frame_uniform_buffer, 0, bytemuck::bytes_of(&frame_ubo));
        self.queue.write_buffer(
            &self.skybox.params_buffer,
            0,
            bytemuck::bytes_of(&SkyboxParamsUniform {
                params: [
                    if self.has_custom_cubemap { 1.0 } else { 0.0 },
                    1.0,
                    0.0,
                    0.0,
                ],
            }),
        );
        self.ensure_material_bind_groups();

        let use_oit = self.oit.enabled && sc == 1 && !self.blended_scratch.is_empty();
        if use_oit {
            self.oit.ensure_size(&self.device, w, h);
            let _ = self.oit.resolve_pipeline(&self.device, hdr_format);
        }

        for d in &self.planned_draws_scratch {
            let key = LitPipelineKey {
                cull_backface: d.cull_backface,
                alpha_blend: d.alpha_blend,
                sample_count: sc,
                color_format: hdr_format,
            };
            let _ = self.pipeline_cache.get_or_create(&self.device, key);
        }
        if self.skybox_enabled {
            let _ = self.skybox.get_or_create(&self.device, hdr_format, sc);
        }
        let mesh_models: Vec<Option<Mat4>> = self
            .mesh_slots
            .iter()
            .map(|s| s.as_ref().filter(|m| m.alive).map(|m| m.model))
            .collect();
        let overlay_counts = self.overlay.prepare(
            &self.device,
            &self.queue,
            camera,
            &self.overlay_batch,
            &self.selected_mesh_indices,
            scene,
            &mesh_models,
        );
        if overlay_counts.is_some() {
            if sc == 1 {
                self.overlay.ensure_pipelines(&self.device, color_format, 1);
            } else {
                self.overlay.ensure_pipelines(&self.device, hdr_format, sc);
            }
        }

        // 5. Encode shadow passes, Forward3D compute cull, lit + skybox, OIT, overlays, and SSR history copy.
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("quick3d-webgpu-frame-encoder"),
            });

        self.lighting.encode_shadow_passes(
            &self.queue,
            &mut encoder,
            cast_primary_shadow,
            &local_shadow_slots,
            |pass, sel_offset| {
                for d in &self.planned_draws_scratch {
                    if d.alpha_blend {
                        continue;
                    }
                    let Some(mesh) = self.mesh_slots.get(d.mesh_idx).and_then(Option::as_ref)
                    else {
                        continue;
                    };
                    let dyn_offset = self.draw_ring.offset_of(d.draw_uniform_idx);
                    pass.set_bind_group(
                        0,
                        &self.lighting.shadow_frame_bg,
                        &[dyn_offset, sel_offset],
                    );
                    pass.set_bind_group(1, &self.lighting.shadow_skin_bg, &[d.morph_offset]);
                    pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                    pass.set_vertex_buffer(1, mesh.instance_buffer.slice(..));
                    pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..mesh.index_count, 0, 0..mesh.instance_count);
                }
            },
        );
        self.lighting.shadow_dirty = false;

        self.lighting.encode_light_cull(
            &self.queue,
            &mut encoder,
            camera,
            w,
            h,
            active_lights,
            active_decals,
            self.decals.enabled,
        );

        let gpu_cull_active = self.gpu_cull.encode_cull(
            &self.device,
            &self.queue,
            &mut encoder,
            Mat4::from_cols_array_2d(&camera.projection_matrix),
            Mat4::from_cols_array_2d(&camera.modelview_matrix),
            &cull_objects,
        );

        let particle_dt = if let Some(fixed) = self.fixed_dt {
            #[cfg(not(target_arch = "wasm32"))]
            {
                self.last_particle_time = Some(std::time::Instant::now());
            }
            fixed
        } else {
            #[cfg(not(target_arch = "wasm32"))]
            {
                let now = std::time::Instant::now();
                let dt = self
                    .last_particle_time
                    .map(|prev| (now - prev).as_secs_f32())
                    .unwrap_or(1.0 / 60.0);
                self.last_particle_time = Some(now);
                dt.clamp(0.0, 0.1)
            }
            #[cfg(target_arch = "wasm32")]
            {
                1.0 / 60.0
            }
        };
        let particle_step = self.particles.encode_update(
            &self.device,
            &self.queue,
            &mut encoder,
            particle_dt,
        );

        {
            let (color_view, resolve_target) =
                if let Some(msaa_view) = &self.attachments.msaa_color_view {
                    (msaa_view, Some(&self.post.hdr_target.view))
                } else {
                    (&self.post.hdr_target.view, None)
                };
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("quick3d-webgpu-lit-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: color_view,
                    depth_slice: None,
                    resolve_target,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.08,
                            g: 0.14,
                            b: 0.24,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.attachments.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });

            for d in &self.planned_draws_scratch {
                if use_oit && d.alpha_blend {
                    continue;
                }
                let Some(mesh) = self.mesh_slots.get(d.mesh_idx).and_then(Option::as_ref) else {
                    continue;
                };
                let key = LitPipelineKey {
                    cull_backface: d.cull_backface,
                    alpha_blend: d.alpha_blend,
                    sample_count: sc,
                    color_format: hdr_format,
                };
                let pipeline = self.pipeline_cache.get_or_create(&self.device, key);
                let mat_idx = mesh_infos
                    .get(d.mesh_idx)
                    .and_then(|i| i.material_index)
                    .or_else(|| scene.meshes.get(d.mesh_idx).map(|m| m.material_index));
                let mat_bg = mat_idx
                    .and_then(|mi| self.material_slots.get(mi))
                    .and_then(Option::as_ref)
                    .and_then(|s| s.bind_group.as_ref())
                    .or(self.default_material.bind_group.as_ref());
                let Some(mat_bg) = mat_bg else {
                    continue;
                };

                let dyn_offset = self.draw_ring.offset_of(d.draw_uniform_idx);
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &self.frame_bind_group, &[dyn_offset]);
                pass.set_bind_group(1, mat_bg, &[]);
                pass.set_bind_group(2, &self.lighting_bind_group, &[]);
                pass.set_bind_group(3, &self.extra_bind_group, &[d.morph_offset]);
                pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                pass.set_vertex_buffer(1, mesh.instance_buffer.slice(..));
                pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                if gpu_cull_active {
                    let cmd_off = WebGpuGpuCullSystem::command_offset_bytes(d.draw_uniform_idx);
                    pass.draw_indexed_indirect(&self.gpu_cull.commands_buf, cmd_off);
                } else {
                    pass.draw_indexed(0..mesh.index_count, 0, 0..mesh.instance_count);
                }
            }

            if self.skybox_enabled {
                let sky_pipe = self.skybox.get_or_create(&self.device, hdr_format, sc);
                pass.set_pipeline(sky_pipe);
                pass.set_bind_group(0, &self.skybox_bind_group, &[]);
                pass.set_vertex_buffer(0, self.skybox.vertex_buffer.slice(..));
                pass.set_index_buffer(
                    self.skybox.index_buffer.slice(..),
                    wgpu::IndexFormat::Uint32,
                );
                pass.draw_indexed(0..self.skybox.index_count, 0, 0..1);
            }
        }

        // Apply SSAO to the opaque HDR buffer *before* OIT transparencies and additive/emissive
        // particles are composited so neither is darkened by SSAO (matching Vulkan's render order).
        if sc == 1 && (use_oit || particle_step.is_some()) {
            self.post.encode_pre_transparency_ssao(
                &self.device,
                &self.queue,
                &mut encoder,
                &self.attachments.depth_view,
                true,
                Mat4::from_cols_array_2d(&camera.projection_matrix),
            );
        }

        // Weighted blended OIT accumulation + fullscreen resolve pass (non-MSAA).
        if use_oit {
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("quick3d-webgpu-oit-accum"),
                    color_attachments: &[
                        Some(wgpu::RenderPassColorAttachment {
                            view: &self.oit.accum_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                store: wgpu::StoreOp::Store,
                            },
                        }),
                        Some(wgpu::RenderPassColorAttachment {
                            view: &self.oit.reveal_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color {
                                    r: 1.0,
                                    g: 0.0,
                                    b: 0.0,
                                    a: 0.0,
                                }),
                                store: wgpu::StoreOp::Store,
                            },
                        }),
                    ],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &self.attachments.depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(self.oit.accumulate_pipeline());
                for d in &self.planned_draws_scratch {
                    if !d.alpha_blend {
                        continue;
                    }
                    let Some(mesh) = self.mesh_slots.get(d.mesh_idx).and_then(Option::as_ref)
                    else {
                        continue;
                    };
                    let mat_idx = mesh_infos
                        .get(d.mesh_idx)
                        .and_then(|i| i.material_index)
                        .or_else(|| scene.meshes.get(d.mesh_idx).map(|m| m.material_index));
                    let mat_bg = mat_idx
                        .and_then(|mi| self.material_slots.get(mi))
                        .and_then(Option::as_ref)
                        .and_then(|s| s.bind_group.as_ref())
                        .or(self.default_material.bind_group.as_ref());
                    let Some(mat_bg) = mat_bg else {
                        continue;
                    };
                    let dyn_offset = self.draw_ring.offset_of(d.draw_uniform_idx);
                    pass.set_bind_group(0, &self.frame_bind_group, &[dyn_offset]);
                    pass.set_bind_group(1, mat_bg, &[]);
                    pass.set_bind_group(2, &self.lighting_bind_group, &[]);
                    pass.set_bind_group(3, &self.extra_bind_group, &[d.morph_offset]);
                    pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                    pass.set_vertex_buffer(1, mesh.instance_buffer.slice(..));
                    pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..mesh.index_count, 0, 0..mesh.instance_count);
                }
            }
            let resolve_pipe = self.oit.resolve_pipeline(&self.device, hdr_format);
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("quick3d-webgpu-oit-resolve"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.post.hdr_target.view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(resolve_pipe);
            pass.set_bind_group(0, &self.oit.resolve_bg, &[]);
            pass.draw(0..3, 0..1);
        }

        // Render GPU-driven billboard/ribbon particles via indirect draw into the HDR target.
        if let Some((use_ribbon, blend_mode)) = particle_step {
            let (color_view, resolve_target) =
                if let Some(msaa_view) = &self.attachments.msaa_color_view {
                    (msaa_view, Some(&self.post.hdr_target.view))
                } else {
                    (&self.post.hdr_target.view, None)
                };
            self.particles.encode_draw(
                &self.device,
                &self.queue,
                &mut encoder,
                color_view,
                resolve_target,
                &self.attachments.depth_view,
                hdr_format,
                sc,
                Mat4::from_cols_array_2d(&camera.projection_matrix),
                Mat4::from_cols_array_2d(&camera.modelview_matrix),
                camera.right,
                camera.up,
                camera.position,
                use_ribbon,
                blend_mode,
            );
        }

        // Capture completed HDR frame color & depth for next frame's SSR / transmission history,
        // and update the Hi-Z occlusion pyramid when single-sampled.
        if sc == 1 {
            self.ssr_history.record_copy(
                &mut encoder,
                &self.post.hdr_target.texture,
                &self.attachments.depth_texture,
            );
            self.gpu_cull.encode_hiz_downsample(
                &self.device,
                &self.queue,
                &mut encoder,
                &self.attachments.depth_view,
                w,
                h,
                Mat4::from_cols_array_2d(&camera.projection_matrix),
                Mat4::from_cols_array_2d(&camera.modelview_matrix),
            );
        } else {
            self.ssr_history.valid = false;
            self.gpu_cull.invalidate_hiz();
        }

        // For MSAA paths, composite overlays into the HDR MSAA target before post-processing.
        if sc > 1 {
            if let Some(counts) = overlay_counts {
                let (color_view, resolve_target) =
                    if let Some(msaa_view) = &self.attachments.msaa_color_view {
                        (msaa_view, Some(&self.post.hdr_target.view))
                    } else {
                        (&self.post.hdr_target.view, None)
                    };
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("quick3d-webgpu-overlay-pass-msaa"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: color_view,
                        depth_slice: None,
                        resolve_target,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &self.attachments.depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                self.overlay.draw(&mut pass, hdr_format, sc, counts);
            }
        }

        // Run ordered PassNode post-processing chain from `hdr_target` into `target_view`.
        let sun_dir = Vec3::new(
            frame_ubo.light_pos[0],
            frame_ubo.light_pos[1],
            frame_ubo.light_pos[2],
        );
        let post_stats = self.post.encode(
            &self.device,
            &self.queue,
            &mut encoder,
            target_view,
            color_format,
            &self.attachments.depth_view,
            sc == 1,
            Mat4::from_cols_array_2d(&camera.projection_matrix),
            Mat4::from_cols_array_2d(&camera.modelview_matrix),
            camera.position,
            sun_dir,
            camera.near_plane,
            camera.far_plane,
        );
        self.last_post_stats = post_stats;

        // Draw crisp editor overlays (grid, selection wireframes, gizmos) after post-processing.
        if sc == 1 && self.post.settings.is_pass_enabled(post::WebGpuPostPass::Ui) {
            if let Some(counts) = overlay_counts {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("quick3d-webgpu-overlay-pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: target_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &self.attachments.depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                self.overlay.draw(&mut pass, color_format, 1, counts);
            }
        }

        let draw_calls = self.planned_draws_scratch.len();
        let visible_objects = draw_calls;
        let culled_objects = total_objects.saturating_sub(visible_objects);
        let stats = RenderStats {
            visible_objects,
            total_objects,
            culled_objects,
            draw_calls,
            visible_triangles,
            shadow_pass_rendered: self.lighting.shadows_enabled
                && (cast_primary_shadow || !local_shadow_slots.is_empty()),
            reflections_pass_rendered: self.reflections_enabled && self.ssr_history.valid,
            msaa_samples: sc,
            active_lights,
            shadow_cascades: self.lighting.shadow_cascades,
            reflection_probes: self.probes.probes.len(),
            forward_plus: self.lighting.is_forward_plus_active(),
            ..Default::default()
        };
        Ok((encoder.finish(), stats))
    }

    /// Render the scene offscreen into a tightly packed RGBA8 buffer (`width * height * 4`).
    ///
    /// Intended for headless verification and software-adapter parity tests (`B-171`).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn render_scene_to_rgba(
        &mut self,
        width: u32,
        height: u32,
        camera: &Camera,
        scene: &Scene,
        scene_graph: &mut SceneGraph,
        cull_bvh: &mut CullBvh,
    ) -> Result<(Vec<u8>, RenderStats), RendererError> {
        self.render_to_rgba(width, height, camera, scene, scene_graph, cull_bvh, &[])
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn render_to_rgba(
        &mut self,
        width: u32,
        height: u32,
        camera: &Camera,
        scene: &Scene,
        scene_graph: &mut SceneGraph,
        cull_bvh: &mut CullBvh,
        mesh_infos: &[MeshRenderInfo],
    ) -> Result<(Vec<u8>, RenderStats), RendererError> {
        self.render_to_rgba_with_format(
            width,
            height,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            camera,
            scene,
            scene_graph,
            cull_bvh,
            mesh_infos,
        )
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[allow(clippy::too_many_arguments)]
    fn render_to_rgba_with_format(
        &mut self,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
        camera: &Camera,
        scene: &Scene,
        scene_graph: &mut SceneGraph,
        cull_bvh: &mut CullBvh,
        mesh_infos: &[MeshRenderInfo],
    ) -> Result<(Vec<u8>, RenderStats), RendererError> {
        let max_dim = self.capabilities.max_texture_dimension_2d.max(1);
        let w = width.clamp(1, max_dim);
        let h = height.clamp(1, max_dim);
        let unpadded_bpr = w * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bpr = unpadded_bpr.div_ceil(align) * align;

        let needs_rebuild = match self.readback_cache.as_ref() {
            Some(c) => c.width != w || c.height != h || c.format != format,
            None => true,
        };
        if needs_rebuild {
            let color_tex = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("quick3d-webgpu-offscreen-color"),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let color_view = color_tex.create_view(&wgpu::TextureViewDescriptor::default());
            let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("quick3d-webgpu-readback"),
                size: (padded_bpr as u64) * (h as u64),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            self.readback_cache = Some(ReadbackCache {
                width: w,
                height: h,
                format,
                color_tex,
                color_view,
                staging,
                padded_bpr,
            });
        }

        // Take ownership temporarily so `encode_lit_pass` can borrow `&mut self`.
        let cache = self.readback_cache.take().unwrap();
        let (render_cmd, stats) = match self.encode_lit_pass(
            &cache.color_tex,
            &cache.color_view,
            cache.format,
            w,
            h,
            camera,
            scene,
            scene_graph,
            cull_bvh,
            mesh_infos,
        ) {
            Ok(res) => res,
            Err(err) => {
                self.readback_cache = Some(cache);
                return Err(err);
            }
        };

        let mut copy_encoder =
            self.device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("quick3d-webgpu-readback-copy"),
                });
        copy_encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &cache.color_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &cache.staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(cache.padded_bpr),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit([render_cmd, copy_encoder.finish()]);

        let res = (|| -> Result<Vec<u8>, RendererError> {
            let slice = cache.staging.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
            rx.recv()
                .map_err(|e| RendererError::VulkanError(format!("readback channel error: {e}")))?
                .map_err(|e| RendererError::VulkanError(format!("readback map_async error: {e}")))?;

            let mapped = slice
                .get_mapped_range()
                .map_err(|e| RendererError::VulkanError(format!("readback map range error: {e}")))?;
            let mut rgba = Vec::with_capacity((unpadded_bpr * h) as usize);
            for row in 0..h as usize {
                let start = row * (cache.padded_bpr as usize);
                rgba.extend_from_slice(&mapped[start..start + unpadded_bpr as usize]);
            }
            drop(mapped);
            cache.staging.unmap();
            Ok(rgba)
        })();
        self.readback_cache = Some(cache);
        Ok((res?, stats))
    }
}

impl RendererBackend for WebGpuBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::WebGpu
    }

    fn capabilities(&self) -> BackendCapabilities {
        self.capabilities
    }

    fn is_device_lost(&self) -> bool {
        self.callbacks.device_lost.load(Ordering::SeqCst)
    }

    fn take_last_error(&self) -> Option<String> {
        self.callbacks
            .last_error
            .lock()
            .ok()
            .and_then(|mut g| g.take())
    }

    fn set_device_lost_callback(&mut self, callback: ErrorCallback) {
        if let Ok(mut guard) = self.callbacks.device_lost_cb.lock() {
            *guard = Some(callback);
        }
    }

    fn set_uncaptured_error_callback(&mut self, callback: ErrorCallback) {
        if let Ok(mut guard) = self.callbacks.uncaptured_error_cb.lock() {
            *guard = Some(callback);
        }
    }

    fn extent(&self) -> (u32, u32) {
        self.extent
    }

    fn resize(&mut self, width: u32, height: u32) -> Result<bool, RendererError> {
        if width == 0 || height == 0 {
            return Ok(false);
        }
        let w = width.min(self.capabilities.max_texture_dimension_2d.max(1));
        let h = height.min(self.capabilities.max_texture_dimension_2d.max(1));
        if self.extent == (w, h) {
            return Ok(false);
        }
        self.extent = (w, h);
        if let (Some(surface), Some(cfg)) = (&self.surface, self.surface_config.as_mut()) {
            cfg.width = w;
            cfg.height = h;
            surface.configure(&self.device, cfg);
        }
        self.post.ensure_size(&self.device, w, h);
        self.gpu_cull.invalidate_hiz();
        self.attachments =
            FrameAttachments::new(&self.device, w, h, self.msaa_samples, HDR_COLOR_FORMAT);
        Ok(true)
    }

    fn scene_bounds(&self) -> BoundingSphere {
        self.scene_bounds
    }

    fn set_scene_bounds(&mut self, bounds: BoundingSphere) {
        self.scene_bounds = bounds;
    }

    fn mark_shadow_dirty(&mut self) {
        self.lighting.shadow_dirty = true;
    }

    fn set_skybox_enabled(&mut self, enabled: bool) {
        self.skybox_enabled = enabled;
    }

    fn is_skybox_enabled(&self) -> bool {
        self.skybox_enabled
    }

    fn set_shadows_enabled(&mut self, enabled: bool) {
        self.shadows_enabled = enabled;
        self.lighting.shadows_enabled = enabled;
        self.lighting.shadow_dirty = true;
    }

    fn is_shadows_enabled(&self) -> bool {
        self.lighting.shadows_enabled
    }

    fn set_local_lights_enabled(&mut self, enabled: bool) {
        self.local_lights_enabled = enabled;
        self.lighting.local_lights_enabled = enabled;
    }

    fn is_local_lights_enabled(&self) -> bool {
        self.lighting.local_lights_enabled
    }

    fn set_forward_plus_enabled(&mut self, enabled: bool) {
        self.lighting.forward_plus_enabled = enabled && self.lighting.forward_plus_supported;
    }

    fn is_forward_plus_enabled(&self) -> bool {
        self.lighting.is_forward_plus_active()
    }

    fn set_local_light_shadows_enabled(&mut self, enabled: bool) {
        self.lighting.local_light_shadows_enabled =
            enabled && self.lighting.local_shadow_capacity > 0;
        self.lighting.shadow_dirty = true;
    }

    fn is_local_light_shadows_enabled(&self) -> bool {
        self.lighting.local_light_shadows_enabled
    }

    fn set_shadow_cascades(&mut self, cascades: u32) {
        self.lighting.shadow_cascades = cascades.clamp(1, lighting::MAX_SHADOW_CASCADES as u32);
        self.lighting.shadow_dirty = true;
    }

    fn shadow_cascade_count(&self) -> u32 {
        self.lighting.shadow_cascades
    }

    fn set_tonemapping_enabled(&mut self, enabled: bool) {
        self.post.settings.tonemap_enabled = enabled;
    }

    fn is_tonemapping_enabled(&self) -> bool {
        self.post.settings.tonemap_enabled
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn set_tonemap_mode(&mut self, mode: crate::renderer::TonemapMode) {
        self.post.settings.tonemap_mode = mode.into();
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn tonemap_mode(&self) -> crate::renderer::TonemapMode {
        self.post.settings.tonemap_mode.into()
    }

    fn set_exposure(&mut self, exposure: f32) {
        self.post.settings.exposure = if exposure.is_finite() {
            exposure.max(0.0)
        } else {
            1.0
        };
    }

    fn exposure(&self) -> f32 {
        self.post.settings.exposure
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn set_bloom_config(&mut self, config: crate::renderer::BloomConfig) {
        self.post.settings.set_bloom_config(config);
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn bloom_config(&self) -> crate::renderer::BloomConfig {
        self.post.settings.bloom_config()
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn set_ssao_config(&mut self, config: crate::renderer::SsaoConfig) {
        self.post.settings.set_ssao_config(config);
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn ssao_config(&self) -> crate::renderer::SsaoConfig {
        self.post.settings.ssao_config()
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn set_fog_config(&mut self, config: crate::renderer::FogConfig) {
        self.post.settings.set_fog_config(config);
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn fog_config(&self) -> crate::renderer::FogConfig {
        self.post.settings.fog_config()
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn set_fxaa_config(&mut self, config: crate::renderer::FxaaConfig) {
        self.post.settings.set_fxaa_config(config);
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn fxaa_config(&self) -> crate::renderer::FxaaConfig {
        self.post.settings.fxaa_config()
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn set_lut_config(&mut self, config: crate::renderer::LutConfig) {
        self.post.settings.set_lut_config(config);
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn lut_config(&self) -> crate::renderer::LutConfig {
        self.post.settings.lut_config()
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn set_lut_data(&mut self, size: u32, data: &[[f32; 4]]) -> Result<(), RendererError> {
        self.post.set_lut_data(&self.device, &self.queue, size, data)
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn set_dof_config(&mut self, config: crate::renderer::DepthOfFieldConfig) {
        self.post.settings.set_dof_config(config);
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn dof_config(&self) -> crate::renderer::DepthOfFieldConfig {
        self.post.settings.dof_config()
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn set_motion_blur_config(&mut self, config: crate::renderer::MotionBlurConfig) {
        self.post.settings.set_motion_blur_config(config);
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn motion_blur_config(&self) -> crate::renderer::MotionBlurConfig {
        self.post.settings.motion_blur_config()
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn set_post_chain(&mut self, chain: &[crate::renderer::PassNode]) {
        self.post.settings.set_chain(chain);
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn post_chain(&self) -> Vec<crate::renderer::PassNode> {
        self.post.settings.native_chain()
    }

    fn set_oit_enabled(&mut self, enabled: bool) {
        self.oit.enabled = enabled;
    }

    fn is_oit_enabled(&self) -> bool {
        self.oit.enabled
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn add_reflection_probe(
        &mut self,
        position: Vec3,
        radius: f32,
    ) -> Result<crate::renderer::ReflectionProbeId, RendererError> {
        let id = self
            .probes
            .add_probe(&self.device, position, radius)
            .map_err(RendererError::VulkanError)?;
        Ok(crate::renderer::ReflectionProbeId(id))
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn remove_reflection_probe(&mut self, id: crate::renderer::ReflectionProbeId) -> bool {
        self.probes.remove_probe(id.0)
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn set_reflection_probe_bounds(
        &mut self,
        id: crate::renderer::ReflectionProbeId,
        aabb_min: Vec3,
        aabb_max: Vec3,
    ) -> bool {
        self.probes.set_bounds(id.0, aabb_min, aabb_max)
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn reflection_probe_bounds(
        &self,
        id: crate::renderer::ReflectionProbeId,
    ) -> Option<(Vec3, Vec3)> {
        self.probes.bounds(id.0)
    }

    fn bake_reflection_probes(
        &mut self,
        _shader: &Shader,
        camera: &Camera,
        scene_graph: &mut SceneGraph,
        mesh_infos: &[MeshRenderInfo],
    ) -> Result<(), RendererError> {
        if self.probes.probes.is_empty() {
            return Ok(());
        }
        scene_graph.refresh_all_transforms();
        let probe_format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let face_size = self.probes.face_size;
        let draw_count = self.mesh_slots.iter().filter(|s| s.as_ref().is_some_and(|m| m.alive)).count();
        self.draw_uniforms_scratch.clear();
        let mut draw_list: Vec<(usize, usize, bool, bool)> = Vec::with_capacity(draw_count);
        for (mesh_idx, slot) in self.mesh_slots.iter().enumerate() {
            let Some(mesh) = slot.as_ref() else { continue };
            if !mesh.alive || mesh.index_count == 0 {
                continue;
            }
            let info = mesh_infos.get(mesh_idx);
            let mat_diffuse = info.map(|i| i.material_diffuse).unwrap_or([0.8, 0.8, 0.8, 0.0]);
            let alpha_mode = info.map(|i| i.alpha_mode).unwrap_or(AlphaMode::Opaque);
            let double_sided = info.map(|i| i.double_sided).unwrap_or(false);
            let key = LitPipelineKey::for_mesh(alpha_mode, double_sided, 1, probe_format);
            let du_idx = self.draw_uniforms_scratch.len();
            self.draw_uniforms_scratch.push(WebGpuDrawUniforms::from_parts(
                mesh.model,
                mesh.normal_cols,
                mat_diffuse,
            ));
            draw_list.push((mesh_idx, du_idx, key.cull_backface, key.alpha_blend));
        }
        if self.draw_ring.ensure_capacity(&self.device, self.draw_uniforms_scratch.len()) {
            self.rebuild_frame_bind_group();
        }
        self.draw_ring.upload(&self.queue, &self.draw_uniforms_scratch);
        self.ensure_material_bind_groups();

        for &(_, _, cull_backface, alpha_blend) in &draw_list {
            let _ = self.pipeline_cache.get_or_create(
                &self.device,
                LitPipelineKey {
                    cull_backface,
                    alpha_blend,
                    sample_count: 1,
                    color_format: probe_format,
                },
            );
        }
        if self.skybox_enabled {
            let _ = self.skybox.get_or_create(&self.device, probe_format, 1);
        }

        // Rebuild lighting bind group with fallback probe view during baking so we never
        // sample the cubemap currently attached as a render target.
        let bake_lighting_bg = Self::create_lighting_bind_group(
            &self.device,
            &self.pipeline_cache.lighting_bgl,
            &self.lighting,
            &self.probes.fallback_view,
            &self.ssr_history,
        );

        let probe_count = self.probes.probes.len();
        for p_idx in 0..probe_count {
            let probe_pos = self.probes.probes[p_idx].position;
            for (face, (fwd, up)) in environment::PROBE_FACE_DIRS.iter().enumerate() {
                let face_cam = environment::probe_face_camera(probe_pos, *fwd, *up);
                let mut frame_ubo = build_frame_uniforms(
                    face_cam.projection_matrix,
                    face_cam.modelview_matrix,
                    Mat4::IDENTITY.to_cols_array_2d(),
                    Vec3::new(30.0, 60.0, 20.0),
                    face_size,
                    face_size,
                    false,
                    self.skybox_enabled,
                    self.has_custom_cubemap,
                    self.skybox_mip_count,
                    false,
                );
                let (_, primary_idx, primary_dir) =
                    self.lighting.dir_lights.pack(&mut frame_ubo.dir_lights);
                frame_ubo.dir_light_params = [
                    self.lighting.dir_lights.len() as f32,
                    primary_idx as f32,
                    0.0,
                    0.0,
                ];
                let sun = primary_dir * 70.0;
                frame_ubo.light_pos = [sun.x, sun.y, sun.z, 0.0];
                frame_ubo.reflection_params[3] = 0.0;
                self.queue.write_buffer(
                    &self.frame_uniform_buffer,
                    0,
                    bytemuck::bytes_of(&frame_ubo),
                );
                let mut encoder =
                    self.device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("quick3d-webgpu-probe-bake"),
                        });
                {
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("quick3d-webgpu-probe-face"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &self.probes.probes[p_idx].face_views[face],
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color {
                                    r: 0.38,
                                    g: 0.68,
                                    b: 0.92,
                                    a: 1.0,
                                }),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view: &self.probes.probe_depth_view,
                            depth_ops: Some(wgpu::Operations {
                                load: wgpu::LoadOp::Clear(1.0),
                                store: wgpu::StoreOp::Store,
                            }),
                            stencil_ops: None,
                        }),
                        timestamp_writes: None,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    for &(mesh_idx, du_idx, cull_backface, alpha_blend) in &draw_list {
                        let Some(mesh) =
                            self.mesh_slots.get(mesh_idx).and_then(Option::as_ref)
                        else {
                            continue;
                        };
                        let key = LitPipelineKey {
                            cull_backface,
                            alpha_blend,
                            sample_count: 1,
                            color_format: probe_format,
                        };
                        let pipe = self.pipeline_cache.get_or_create(&self.device, key);
                        let mat_bg = mesh_infos
                            .get(mesh_idx)
                            .and_then(|i| i.material_index)
                            .and_then(|mi| self.material_slots.get(mi))
                            .and_then(Option::as_ref)
                            .and_then(|s| s.bind_group.as_ref())
                            .or(self.default_material.bind_group.as_ref());
                        let Some(mat_bg) = mat_bg else { continue };
                        let dyn_offset = self.draw_ring.offset_of(du_idx);
                        pass.set_pipeline(pipe);
                        pass.set_bind_group(0, &self.frame_bind_group, &[dyn_offset]);
                        pass.set_bind_group(1, mat_bg, &[]);
                        pass.set_bind_group(2, &bake_lighting_bg, &[]);
                        pass.set_bind_group(3, &self.extra_bind_group, &[0]);
                        pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                        pass.set_vertex_buffer(1, mesh.instance_buffer.slice(..));
                        pass.set_index_buffer(
                            mesh.index_buffer.slice(..),
                            wgpu::IndexFormat::Uint32,
                        );
                        pass.draw_indexed(0..mesh.index_count, 0, 0..mesh.instance_count);
                    }
                    if self.skybox_enabled {
                        let sky_pipe =
                            self.skybox.get_or_create(&self.device, probe_format, 1);
                        pass.set_pipeline(sky_pipe);
                        pass.set_bind_group(0, &self.skybox_bind_group, &[]);
                        pass.set_vertex_buffer(0, self.skybox.vertex_buffer.slice(..));
                        pass.set_index_buffer(
                            self.skybox.index_buffer.slice(..),
                            wgpu::IndexFormat::Uint32,
                        );
                        pass.draw_indexed(0..self.skybox.index_count, 0, 0..1);
                    }
                }
                self.queue.submit(std::iter::once(encoder.finish()));
            }
            self.probes.probes[p_idx].baked = true;
        }
        self.rebuild_lighting_bind_group(camera.position);
        Ok(())
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn add_decal(&mut self, desc: crate::renderer::DecalDesc) -> Option<crate::renderer::DecalId> {
        self.decals
            .add(WebGpuDecalRecord::from_renderer(desc))
            .map(crate::renderer::DecalId)
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn remove_decal(&mut self, id: crate::renderer::DecalId) -> bool {
        self.decals.remove(id.0)
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn set_decal_transform(&mut self, id: crate::renderer::DecalId, transform: Mat4) -> bool {
        self.decals.set_transform(id.0, transform)
    }

    fn decal_count(&self) -> usize {
        self.decals.len()
    }

    fn set_decals_enabled(&mut self, enabled: bool) {
        self.decals.enabled = enabled;
    }

    fn is_decals_enabled(&self) -> bool {
        self.decals.enabled
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn set_sampler_config(&mut self, config: SamplerConfig) -> Result<(), RendererError> {
        WebGpuBackend::set_sampler_config(self, config);
        Ok(())
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn sampler_config(&self) -> SamplerConfig {
        self.sampler_config
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn add_light(&mut self, light: crate::renderer::Light) -> Option<usize> {
        let id = self
            .lighting
            .lights
            .add(WebGpuLightRecord::from_renderer_light(light));
        if id.is_some() {
            self.lighting.shadow_dirty = true;
        }
        id
    }

    fn remove_light(&mut self, id: usize) -> bool {
        let removed = self.lighting.lights.remove(id);
        if removed {
            self.lighting.shadow_dirty = true;
        }
        removed
    }

    fn set_light_transform(&mut self, id: usize, position: Vec3, direction: Vec3) -> bool {
        let updated = self.lighting.lights.set_transform(id, position, direction);
        if updated {
            self.lighting.shadow_dirty = true;
        }
        updated
    }

    fn light_count(&self) -> usize {
        self.lighting.lights.len()
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn add_directional_light(&mut self, light: crate::renderer::DirectionalLight) -> Option<usize> {
        let id = self
            .lighting
            .dir_lights
            .add(WebGpuDirectionalLightRecord::from_renderer(light));
        if id.is_some() {
            self.lighting.shadow_dirty = true;
        }
        id
    }

    fn remove_directional_light(&mut self, id: usize) -> bool {
        let removed = self.lighting.dir_lights.remove(id);
        if removed {
            self.lighting.shadow_dirty = true;
        }
        removed
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn set_directional_light(
        &mut self,
        id: usize,
        light: crate::renderer::DirectionalLight,
    ) -> bool {
        let updated = self
            .lighting
            .dir_lights
            .set(id, WebGpuDirectionalLightRecord::from_renderer(light));
        if updated {
            self.lighting.shadow_dirty = true;
        }
        updated
    }

    fn directional_light_count(&self) -> usize {
        self.lighting.dir_lights.len()
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn directional_lights(&self) -> Vec<(usize, crate::renderer::DirectionalLight)> {
        self.lighting
            .dir_lights
            .entries()
            .into_iter()
            .map(|(i, r)| (i, r.to_renderer()))
            .collect()
    }

    fn set_reflections_enabled(&mut self, enabled: bool) {
        self.reflections_enabled = enabled;
    }

    fn is_reflections_enabled(&self) -> bool {
        self.reflections_enabled
    }

    fn set_ray_tracing_enabled(&mut self, _enabled: bool) {}

    fn is_ray_tracing_enabled(&self) -> bool {
        false
    }

    fn is_ray_tracing_supported(&self) -> bool {
        false
    }

    fn set_skybox_cubemap(&mut self, size: u32, packed_rgba: &[u8]) -> Result<(), RendererError> {
        let (tex, view, mips) = upload_cubemap_rgba8(&self.device, &self.queue, size, packed_rgba)?;
        self.skybox_tex = tex;
        self.skybox_view = view;
        self.skybox_mip_count = mips;
        self.has_custom_cubemap = true;
        self.rebuild_frame_bind_group();
        Ok(())
    }

    fn use_procedural_skybox(&mut self) {
        self.has_custom_cubemap = false;
        self.skybox_enabled = true;
    }

    fn set_overlay_batch(&mut self, batch: OverlayBatch) {
        self.overlay_batch = batch;
    }

    fn clear_overlay(&mut self) {
        self.overlay_batch.clear();
    }

    fn set_selected_mesh_indices(&mut self, indices: Vec<usize>) {
        self.selected_mesh_indices = indices;
    }

    fn upload_texture_slot(
        &mut self,
        slot_idx: usize,
        _reused: bool,
        rgba: &[u8],
        width: u32,
        height: u32,
        color_space: TextureColorSpace,
    ) -> Result<(), RendererError> {
        let tex = WebGpuTextureSlot::upload_rgba8(
            &self.device,
            &self.queue,
            &self.capabilities,
            "quick3d-webgpu-tex",
            rgba,
            width,
            height,
            color_space,
        )?;
        if slot_idx >= self.texture_slots.len() {
            self.texture_slots.resize_with(slot_idx + 1, || None);
        }
        self.texture_slots[slot_idx] = Some(tex);
        self.invalidate_material_bind_groups();
        Ok(())
    }

    fn remove_texture_slot(&mut self, slot_idx: usize) {
        if let Some(slot) = self.texture_slots.get_mut(slot_idx) {
            *slot = None;
            self.invalidate_material_bind_groups();
        }
    }

    fn upsert_material_slot(
        &mut self,
        slot_idx: usize,
        _is_new_slot: bool,
        material: &ResolvedMaterial,
    ) -> Result<(), RendererError> {
        let ubo = WebGpuMaterialUniforms::from_resolved(material);
        if slot_idx >= self.material_slots.len() {
            self.material_slots.resize_with(slot_idx + 1, || None);
        }
        if let Some(existing) = self.material_slots[slot_idx].as_mut() {
            self.queue
                .write_buffer(&existing.uniform_buffer, 0, bytemuck::bytes_of(&ubo));
            existing.resolved = material.clone();
            existing.bind_group = None;
        } else {
            let uniform_buffer = create_buffer_init(
                &self.device,
                &self.queue,
                "quick3d-webgpu-mat-ubo",
                bytemuck::bytes_of(&ubo),
                wgpu::BufferUsages::UNIFORM,
            );
            self.material_slots[slot_idx] = Some(WebGpuMaterialSlot {
                uniform_buffer,
                resolved: material.clone(),
                bind_group: None,
            });
        }
        Ok(())
    }

    fn remove_material_slot(&mut self, slot_idx: usize) {
        if let Some(slot) = self.material_slots.get_mut(slot_idx) {
            *slot = None;
        }
    }

    fn upsert_mesh_slot(
        &mut self,
        slot_idx: usize,
        _is_new_slot: bool,
        mesh: &Mesh,
        transform: Mat4,
        normal_cols: [[f32; 4]; 3],
    ) -> Result<u32, RendererError> {
        let uploaded =
            WebGpuMeshSlot::upload(&self.device, &self.queue, mesh, transform, normal_cols)?;
        let index_count = uploaded.index_count;
        if slot_idx >= self.mesh_slots.len() {
            self.mesh_slots.resize_with(slot_idx + 1, || None);
        }
        self.mesh_slots[slot_idx] = Some(uploaded);
        Ok(index_count)
    }

    fn update_mesh_transform(
        &mut self,
        slot_idx: usize,
        transform: Mat4,
        normal_cols: [[f32; 4]; 3],
    ) {
        if let Some(Some(slot)) = self.mesh_slots.get_mut(slot_idx) {
            slot.model = transform;
            slot.normal_cols = normal_cols;
        }
    }

    fn remove_mesh_slot(&mut self, slot_idx: usize) {
        if let Some(slot) = self.mesh_slots.get_mut(slot_idx) {
            *slot = None;
        }
        self.skin_morph.remove_mesh_slot(slot_idx);
    }

    fn set_gpu_culling_enabled(&mut self, enabled: bool) {
        self.gpu_cull.gpu_culling_enabled = enabled;
    }

    fn is_gpu_culling_enabled(&self) -> bool {
        self.gpu_cull.is_active()
    }

    fn draw_indirect_count_supported(&self) -> bool {
        self.gpu_cull.multi_draw_indirect
    }

    fn set_hiz_culling_enabled(&mut self, enabled: bool) {
        self.gpu_cull.hiz_culling_enabled = enabled;
        if !enabled {
            self.gpu_cull.invalidate_hiz();
        }
    }

    fn is_hiz_culling_enabled(&self) -> bool {
        self.gpu_cull.hiz_culling_enabled && self.gpu_cull.is_active()
    }

    fn set_gi_grid_config(&mut self, config: crate::gi::GiProbeGridConfig) {
        if self.gi.set_config(&self.device, &self.queue, config) {
            self.rebuild_extra_bind_group();
        }
    }

    fn gi_grid_config(&self) -> crate::gi::GiProbeGridConfig {
        self.gi.config.clone()
    }

    fn bake_gi_probes(&mut self) -> Result<(), RendererError> {
        let (active_lights, _, _) = self.lighting.upload_lights(&self.device, &self.queue);
        let sun_dir = self
            .lighting
            .dir_lights
            .entries()
            .first()
            .map(|(_, d)| d.direction)
            .unwrap_or(Vec3::new(0.3, 0.8, 0.4));
        let sun_color = self
            .lighting
            .dir_lights
            .entries()
            .first()
            .map(|(_, d)| Vec3::from_array(d.color))
            .unwrap_or(Vec3::new(1.0, 0.96, 0.9));
        let sun_intensity = self
            .lighting
            .dir_lights
            .entries()
            .first()
            .map(|(_, d)| d.intensity)
            .unwrap_or(1.0);
        self.gi.bake(
            &self.device,
            &self.queue,
            &self.lighting.lights_buffer,
            active_lights as u32,
            sun_dir,
            sun_color,
            sun_intensity,
        )
    }

    fn set_gi_enabled(&mut self, enabled: bool) {
        self.gi.config.enabled = enabled;
        self.gi.sync_uniforms(&self.queue);
    }

    fn is_gi_enabled(&self) -> bool {
        self.gi.config.enabled
    }

    fn set_gi_intensity(&mut self, intensity: f32) {
        self.gi.config.intensity = if intensity.is_finite() {
            intensity.max(0.0)
        } else {
            1.0
        };
        self.gi.sync_uniforms(&self.queue);
    }

    fn gi_probe_count(&self) -> usize {
        self.gi.probe_count()
    }

    fn add_particle_emitter(
        &mut self,
        config: crate::particles::ParticleEmitterConfig,
    ) -> Option<crate::particles::ParticleEmitterId> {
        self.particles.add_emitter(config)
    }

    fn remove_particle_emitter(&mut self, id: crate::particles::ParticleEmitterId) -> bool {
        self.particles.remove_emitter(id)
    }

    fn set_particle_emitter_config(
        &mut self,
        id: crate::particles::ParticleEmitterId,
        config: crate::particles::ParticleEmitterConfig,
    ) -> bool {
        self.particles.set_emitter_config(id, config)
    }

    fn particle_emitter_count(&self) -> usize {
        self.particles.emitter_count()
    }

    fn set_particles_enabled(&mut self, enabled: bool) {
        self.particles.enabled = enabled;
    }

    fn is_particles_enabled(&self) -> bool {
        self.particles.enabled
    }

    fn set_mesh_skin_influences(
        &mut self,
        slot_idx: usize,
        influences: &[crate::common::VertexSkinInfluence],
    ) -> Result<(), RendererError> {
        self.skin_morph.set_mesh_skin_influences(slot_idx, influences);
        Ok(())
    }

    fn set_skin_palette(
        &mut self,
        skin_index: usize,
        matrices: &[Mat4],
    ) -> Result<(), RendererError> {
        self.skin_morph.set_skin_palette(skin_index, matrices);
        Ok(())
    }

    fn set_mesh_skin_index(&mut self, slot_idx: usize, skin_index: usize) {
        self.skin_morph.set_mesh_skin_index(slot_idx, skin_index);
    }

    fn set_mesh_morph_targets(
        &mut self,
        slot_idx: usize,
        targets: &[crate::common::MorphTarget],
    ) -> Result<(), RendererError> {
        self.skin_morph.set_mesh_morph_targets(slot_idx, targets);
        Ok(())
    }

    fn set_morph_weights(
        &mut self,
        slot_idx: usize,
        weights: &[f32],
    ) -> Result<(), RendererError> {
        self.skin_morph.set_morph_weights(slot_idx, weights);
        Ok(())
    }

    fn set_mesh_instances(
        &mut self,
        slot_idx: usize,
        transforms: &[Mat4],
    ) -> Result<(), RendererError> {
        let Some(Some(slot)) = self.mesh_slots.get_mut(slot_idx) else {
            return Err(RendererError::VulkanError(format!(
                "invalid WebGPU mesh slot {slot_idx}"
            )));
        };
        slot.set_instances(&self.device, &self.queue, transforms);
        Ok(())
    }

    fn mesh_instance_count(&self, slot_idx: usize) -> usize {
        self.mesh_slots
            .get(slot_idx)
            .and_then(Option::as_ref)
            .map(|s| s.instance_count as usize)
            .unwrap_or(1)
    }

    fn adapter_name(&self) -> String {
        let info = self.adapter.get_info();
        format!("{} ({:?})", info.name, info.backend)
    }

    fn readiness_state(&self) -> crate::capture::RenderReadiness {
        crate::capture::RenderReadiness {
            shadows_ready: !self.lighting.shadow_dirty,
            reflections_history_ready: self.ssr_history.valid,
            prev_view_proj_ready: self.post.prev_view_proj_valid(),
            hiz_ready: self.gpu_cull.hiz_valid,
        }
    }

    fn set_fixed_dt(&mut self, dt: Option<f32>) {
        self.fixed_dt = dt.map(|v| v.max(0.0));
    }

    fn reset_temporal_state(&mut self) {
        self.lighting.shadow_dirty = true;
        self.ssr_history.valid = false;
        self.post.reset_history();
        self.gpu_cull.invalidate_hiz();
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn render_and_readback(
        &mut self,
        width: u32,
        height: u32,
        _shader: &Shader,
        camera: &Camera,
        scene: &Scene,
        scene_graph: &mut SceneGraph,
        cull_bvh: &mut CullBvh,
        mesh_infos: &[MeshRenderInfo],
        format: crate::capture::ReadbackFormat,
    ) -> Result<(crate::capture::CapturedImage, RenderStats), RendererError> {
        let wgpu_fmt = match format {
            crate::capture::ReadbackFormat::Rgba8Srgb => wgpu::TextureFormat::Rgba8UnormSrgb,
            crate::capture::ReadbackFormat::Rgba8Unorm => wgpu::TextureFormat::Rgba8Unorm,
        };
        let (rgba, stats) = self.render_to_rgba_with_format(
            width,
            height,
            wgpu_fmt,
            camera,
            scene,
            scene_graph,
            cull_bvh,
            mesh_infos,
        )?;
        let img = crate::capture::CapturedImage::new(width.max(1), height.max(1), format, rgba)?;
        Ok((img, stats))
    }

    fn render_frame(
        &mut self,
        width: u32,
        height: u32,
        _shader: &Shader,
        camera: &Camera,
        scene: &Scene,
        scene_graph: &mut SceneGraph,
        cull_bvh: &mut CullBvh,
        mesh_infos: &[MeshRenderInfo],
    ) -> Result<RenderStats, RendererError> {
        #[cfg(not(target_arch = "wasm32"))]
        let t0 = std::time::Instant::now();

        if self.callbacks.device_lost.load(Ordering::SeqCst) {
            return Err(RendererError::VulkanError(
                "WebGPU device is lost; recreate renderer".to_string(),
            ));
        }

        let _ = self.resize(width, height)?;
        let (w, h) = self.extent;

        let Some(surface) = &self.surface else {
            let needs_new = !matches!(
                self.headless_target.as_ref(),
                Some((tw, th, tf, _, _)) if *tw == w && *th == h && *tf == self.surface_format
            );
            if needs_new {
                let color_tex = self.device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("quick3d-webgpu-headless-target"),
                    size: wgpu::Extent3d {
                        width: w,
                        height: h,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: self.surface_format,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                });
                let view = color_tex.create_view(&wgpu::TextureViewDescriptor::default());
                self.headless_target = Some((w, h, self.surface_format, color_tex, view));
            }
            let (_, _, _, color_tex, view) = self.headless_target.take().unwrap();
            let res = self.encode_lit_pass(
                &color_tex,
                &view,
                self.surface_format,
                w,
                h,
                camera,
                scene,
                scene_graph,
                cull_bvh,
                mesh_infos,
            );
            self.headless_target = Some((w, h, self.surface_format, color_tex, view));
            #[cfg_attr(target_arch = "wasm32", allow(unused_mut))]
            let (cmd, mut stats) = res?;
            self.queue.submit(std::iter::once(cmd));
            #[cfg(not(target_arch = "wasm32"))]
            {
                stats.cpu_frame_ms = t0.elapsed().as_secs_f64() * 1000.0;
            }
            return Ok(stats);
        };

        let frame = match surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(tex)
            | wgpu::CurrentSurfaceTexture::Suboptimal(tex) => tex,
            wgpu::CurrentSurfaceTexture::Outdated => {
                if let Some(cfg) = &self.surface_config {
                    surface.configure(&self.device, cfg);
                }
                return Ok(RenderStats {
                    total_objects: mesh_infos.len(),
                    msaa_samples: self.msaa_samples,
                    ..Default::default()
                });
            }
            wgpu::CurrentSurfaceTexture::Lost => {
                self.callbacks
                    .record_device_lost("WebGPU surface lost during acquire".to_string());
                return Err(RendererError::VulkanError("WebGPU surface lost".to_string()));
            }
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
                return Ok(RenderStats {
                    total_objects: mesh_infos.len(),
                    msaa_samples: self.msaa_samples,
                    ..Default::default()
                });
            }
            wgpu::CurrentSurfaceTexture::Validation => {
                return Err(RendererError::VulkanError(
                    "WebGPU surface validation error".to_string(),
                ));
            }
        };

        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        #[cfg_attr(target_arch = "wasm32", allow(unused_mut))]
        let (cmd, mut stats) = self.encode_lit_pass(
            &frame.texture,
            &view,
            self.surface_format,
            w,
            h,
            camera,
            scene,
            scene_graph,
            cull_bvh,
            mesh_infos,
        )?;
        self.queue.submit(std::iter::once(cmd));
        self.queue.present(frame);

        #[cfg(not(target_arch = "wasm32"))]
        {
            stats.cpu_frame_ms = t0.elapsed().as_secs_f64() * 1000.0;
        }
        Ok(stats)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_backend_preference_and_config_defaults() {
        let cfg = WebGpuConfig::default();
        assert_eq!(cfg.backend_preference, WebGpuBackendPreference::Auto);
        assert!(cfg.backends.is_none());
        assert_eq!(
            WebGpuBackendPreference::WebGl2.to_backends(),
            wgpu::Backends::GL
        );
        #[cfg(not(target_arch = "wasm32"))]
        {
            assert_eq!(
                WebGpuBackendPreference::Auto.to_backends(),
                wgpu::Backends::PRIMARY
            );
            assert_eq!(
                WebGpuBackendPreference::WebGpuOnly.to_backends(),
                wgpu::Backends::PRIMARY
            );
        }
    }
}
