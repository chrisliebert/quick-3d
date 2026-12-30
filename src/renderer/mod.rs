// Copyright(C) 2016-2026 Chris Liebert

use std::cell::RefCell;
use std::io::{Error, ErrorKind};
#[cfg(target_os = "macos")]
use std::path::Path;

use glam::{Mat4, Vec3};
use raw_window_handle::{HasDisplayHandle, HasWindowHandle, RawDisplayHandle, RawWindowHandle};

use crate::backend::RendererBackend;
use crate::camera::Camera;
use crate::common::{calculate_bounding_sphere, AlphaMode, BoundingSphere, Mesh};
use crate::display::Display;
use crate::heightfield::Heightfield;
use crate::scene::Scene;
use crate::scenegraph::{pick_scene_ray, CullBvh, Ray, RayHit, SceneGraph};
use crate::shader::Shader;

pub mod ibl;
pub mod post;
pub mod types;

pub use crate::backend::BackendCapabilities;
pub use crate::capture::*;
pub use crate::backend::vulkan::{
    fit_directional_shadow_matrix, plan_auto_batches, projected_screen_diameter,
    select_lod_range, AutoBatch, AUTO_BATCH_MIN_COUNT, LOD0_MAX_SCREEN_PX, LOD1_MAX_SCREEN_PX,
    PROBE_FACE_SIZE,
};
pub use crate::culling::*;
pub use crate::ffi::renderer::*;
pub use crate::gi;
pub use crate::gi::*;
pub use crate::particles;
pub use crate::particles::*;
pub use ibl::*;
pub use post::*;
pub use types::*;

#[cfg(not(target_os = "macos"))]
use crate::backend::vulkan::VulkanState;

/// 3D renderer owning the `Scene`, `SceneGraph`, BVH cull tree, and GPU backend
/// (`VulkanState` today, abstracted behind `RendererBackend` for future Apple Metal support).
pub struct Renderer {
    pub scene: Scene,
    scene_graph: RefCell<SceneGraph>,
    cull_bvh: RefCell<CullBvh>,
    mesh_infos: Vec<MeshRenderInfo>,
    mesh_slots: SlotTable,
    texture_slots: SlotTable,
    texture_names: Vec<Option<String>>,
    material_slots: MaterialTable,
    backend: RefCell<Box<dyn RendererBackend>>,
    last_stats: RefCell<RenderStats>,
}

impl Renderer {
    /// Active rendering backend identifier (e.g. `"vulkan"`, `"metal"`, or `"webgpu"`).
    pub fn backend_name(&self) -> &'static str {
        self.backend.borrow().kind().as_str()
    }

    /// Query runtime backend capabilities and limits.
    pub fn capabilities(&self) -> BackendCapabilities {
        self.backend.borrow().capabilities()
    }

    /// Returns `true` if the underlying GPU device has been lost.
    pub fn is_device_lost(&self) -> bool {
        self.backend.borrow().is_device_lost()
    }

    /// Register a callback invoked when the GPU device is lost.
    pub fn set_device_lost_callback(&self, callback: Box<dyn FnMut(String) + Send>) {
        self.backend.borrow_mut().set_device_lost_callback(callback);
    }

    /// Register a callback invoked on uncaptured GPU errors.
    pub fn set_uncaptured_error_callback(&self, callback: Box<dyn FnMut(String) + Send>) {
        self.backend
            .borrow_mut()
            .set_uncaptured_error_callback(callback);
    }

    /// Shared WebGPU backend initialization helper (`feature = "webgpu"`).
    #[cfg(feature = "webgpu")]
    fn build_with_webgpu_backend(
        mut backend: crate::backend::webgpu::WebGpuBackend,
        scene: Scene,
        scene_graph: SceneGraph,
        cull_bvh: CullBvh,
    ) -> Result<Self, RendererError> {
        let decoded_images = crate::backend::vulkan::textures::decode_scene_images_parallel(&scene.images);
        let (texture_inputs, texture_color_spaces, texture_by_key, texture_names) =
            plan_scene_texture_uploads(&scene, decoded_images);
        for (idx, (decoded, &cs)) in texture_inputs
            .iter()
            .zip(texture_color_spaces.iter())
            .enumerate()
        {
            backend.upload_texture_slot(
                idx,
                false,
                &decoded.pixels,
                decoded.width,
                decoded.height,
                cs,
            )?;
        }

        let texture_slots = SlotTable::new(texture_names.len());
        let initial_materials =
            build_initial_material_records(&scene.materials, &texture_by_key, &texture_slots);
        let material_slots = MaterialTable::from_initial(initial_materials);
        for (mi, mat) in scene.materials.iter().enumerate() {
            let lookup = |name: &str, cs: TextureColorSpace| -> Option<usize> {
                if name.is_empty() || name == "DEFAULT_BLANK_TEXTURE.png" {
                    None
                } else {
                    texture_by_key.get(&(name.to_string(), cs)).copied()
                }
            };
            let resolved = ResolvedMaterial {
                diffuse: mat.diffuse,
                albedo_slot: lookup(&mat.diffuse_texname, TextureColorSpace::Srgb),
                normal_slot: lookup(&mat.normal_texname, TextureColorSpace::Linear),
                roughness_slot: lookup(&mat.roughness_texname, TextureColorSpace::Linear),
                metallic_slot: lookup(&mat.metallic_texname, TextureColorSpace::Linear),
                height_slot: lookup(&mat.height_texname, TextureColorSpace::Linear),
                emissive_slot: lookup(&mat.emissive_texname, TextureColorSpace::Srgb),
                ao_slot: lookup(&mat.ao_texname, TextureColorSpace::Linear),
                clearcoat_normal_slot: lookup(
                    &mat.clearcoat_normal_texname,
                    TextureColorSpace::Linear,
                ),
                parallax_enabled: mat.parallax_enabled,
                metallic_factor: mat.metallic_factor,
                roughness_factor: mat.roughness_factor,
                opacity: mat.opacity,
                alpha_mode: mat.alpha_mode,
                double_sided: mat.double_sided,
                uv_scale: mat.uv_scale,
                uv_offset: mat.uv_offset,
                emissive_factor: mat.emissive_factor,
                unlit: mat.unlit,
                clearcoat_factor: mat.clearcoat_factor,
                clearcoat_roughness: mat.clearcoat_roughness,
                sheen_color: mat.sheen_color,
                sheen_roughness: mat.sheen_roughness,
                transmission_factor: mat.transmission_factor,
                ior: mat.ior,
            };
            backend.upsert_material_slot(mi, true, &resolved)?;
        }

        let mut mesh_infos = Vec::with_capacity(scene.meshes.len());
        for (i, mesh) in scene.meshes.iter().enumerate() {
            let transform = *mesh.matrix.borrow();
            let index_count = backend.upsert_mesh_slot(
                i,
                true,
                mesh,
                transform,
                compute_normal_matrix_cols(transform),
            )?;
            let mat = scene.materials.get(mesh.material_index);
            let diffuse = mat.map(|m| m.diffuse).unwrap_or([0.8, 0.8, 0.8]);
            let alpha_mode = mat.map(|m| m.alpha_mode).unwrap_or(AlphaMode::Opaque);
            let double_sided = mat.map(|m| m.double_sided).unwrap_or(false);
            let tex_name = mat.map(|m| m.diffuse_texname.as_str()).unwrap_or("");
            let is_blank_name = tex_name.is_empty() || tex_name == "DEFAULT_BLANK_TEXTURE.png";
            let tex_idx = if tex_name.is_empty() {
                0
            } else {
                texture_by_key
                    .get(&(tex_name.to_string(), TextureColorSpace::Srgb))
                    .copied()
                    .unwrap_or(0)
            };
            let has_custom_texture = !is_blank_name && tex_idx > 0;
            mesh_infos.push(MeshRenderInfo {
                first_index: 0,
                index_count,
                texture_index: tex_idx,
                material_index: mat.map(|_| mesh.material_index),
                alpha_mode,
                double_sided,
                material_diffuse: [
                    diffuse[0],
                    diffuse[1],
                    diffuse[2],
                    if has_custom_texture { 1.0 } else { 0.0 },
                ],
                alive: true,
                has_custom_buffers: false,
                lod_ranges: Vec::new(),
            });
        }

        backend.set_scene_bounds(scene_graph.compute_scene_bounds());
        let msaa_samples = backend
            .capabilities()
            .clamp_msaa_samples(backend.config().msaa_samples);
        let mesh_slots = SlotTable::new(mesh_infos.len());
        let initial_stats = RenderStats {
            total_objects: mesh_slots.alive_count(),
            msaa_samples,
            ..Default::default()
        };

        Ok(Self {
            scene,
            scene_graph: RefCell::new(scene_graph),
            cull_bvh: RefCell::new(cull_bvh),
            mesh_infos,
            mesh_slots,
            texture_slots,
            texture_names,
            material_slots,
            backend: RefCell::new(Box::new(backend)),
            last_stats: RefCell::new(initial_stats),
        })
    }

    /// Create a new renderer backed by WebGPU (`feature = "webgpu"`) from a `Display`.
    #[cfg(feature = "webgpu")]
    pub async fn new_webgpu(display: &Display, scene: Scene) -> Result<Self, RendererError> {
        let raw_display = display
            .window()
            .display_handle()
            .map_err(|e| RendererError::VulkanError(e.to_string()))?
            .as_raw();
        let raw_window = display
            .window()
            .window_handle()
            .map_err(|e| RendererError::VulkanError(e.to_string()))?
            .as_raw();
        let (width, height) = display.inner_size();
        // SAFETY: `display`'s window outlives the caller-managed WebGPU surface creation
        // when callers keep `Display` alive for the lifetime of `Renderer`.
        unsafe { Self::from_raw_handles_webgpu(raw_display, raw_window, width, height, scene).await }
    }

    /// Create a new WebGPU renderer bound to an owned `wgpu::SurfaceTarget`.
    #[cfg(feature = "webgpu")]
    pub async fn from_window_handle_webgpu(
        target: impl Into<wgpu::SurfaceTarget<'static>>,
        width: u32,
        height: u32,
        scene: Scene,
    ) -> Result<Self, RendererError> {
        let scene_graph = SceneGraph::from_scene(&scene);
        let cull_bvh = CullBvh::build(&scene_graph, 16);
        let backend = crate::backend::webgpu::WebGpuBackend::from_window_handle(
            target,
            width,
            height,
            crate::backend::webgpu::WebGpuConfig::default(),
        )
        .await?;
        Self::build_with_webgpu_backend(backend, scene, scene_graph, cull_bvh)
    }

    /// Create a new WebGPU renderer from raw platform display/window handles.
    ///
    /// # Safety
    /// `raw_display_handle` and `raw_window_handle` must refer to a valid window
    /// that outlives the returned `Renderer`.
    #[cfg(feature = "webgpu")]
    pub async unsafe fn from_raw_handles_webgpu(
        raw_display_handle: RawDisplayHandle,
        raw_window_handle: RawWindowHandle,
        width: u32,
        height: u32,
        scene: Scene,
    ) -> Result<Self, RendererError> {
        let scene_graph = SceneGraph::from_scene(&scene);
        let cull_bvh = CullBvh::build(&scene_graph, 16);
        let backend = unsafe {
            crate::backend::webgpu::WebGpuBackend::from_raw_handles(
                raw_display_handle,
                raw_window_handle,
                width,
                height,
                crate::backend::webgpu::WebGpuConfig::default(),
            )
        }
        .await?;
        Self::build_with_webgpu_backend(backend, scene, scene_graph, cull_bvh)
    }

    /// Create a headless offscreen WebGPU renderer (no window required).
    #[cfg(feature = "webgpu")]
    pub async fn new_webgpu_headless(
        width: u32,
        height: u32,
        scene: Scene,
    ) -> Result<Self, RendererError> {
        Self::new_webgpu_headless_with_config(width, height, scene, HeadlessConfig::default()).await
    }

    /// Create a headless offscreen WebGPU renderer configured with [`HeadlessConfig`].
    #[cfg(feature = "webgpu")]
    pub async fn new_webgpu_headless_with_config(
        width: u32,
        height: u32,
        scene: Scene,
        config: HeadlessConfig,
    ) -> Result<Self, RendererError> {
        let scene_graph = SceneGraph::from_scene(&scene);
        let cull_bvh = CullBvh::build(&scene_graph, 16);
        let wgpu_cfg = crate::backend::webgpu::WebGpuConfig {
            msaa_samples: config.msaa_samples,
            force_fallback_adapter: matches!(config.adapter, HeadlessAdapter::Software),
            ..crate::backend::webgpu::WebGpuConfig::default()
        };
        let mut backend =
            crate::backend::webgpu::WebGpuBackend::new_headless(width, height, wgpu_cfg).await?;
        backend.set_fixed_dt(config.fixed_dt);
        Self::build_with_webgpu_backend(backend, scene, scene_graph, cull_bvh)
    }

    /// Create a headless offscreen renderer (no window required) using the default
    /// platform backend (Vulkan on Windows/Linux).
    pub fn new_headless(width: u32, height: u32, scene: Scene) -> Result<Self, RendererError> {
        Self::new_headless_with_config(width, height, scene, HeadlessConfig::default())
    }

    /// Create a headless offscreen renderer configured with [`HeadlessConfig`].
    pub fn new_headless_with_config(
        width: u32,
        height: u32,
        scene: Scene,
        config: HeadlessConfig,
    ) -> Result<Self, RendererError> {
        #[cfg(not(target_os = "macos"))]
        {
            let shader = Shader::default_vulkan()?;
            let scene_graph = SceneGraph::from_scene(&scene);
            let cull_bvh = CullBvh::build(&scene_graph, 16);
            let (mut vulkan, init) =
                VulkanState::new_headless(width, height, &scene, &shader, &config)?;
            let mesh_infos = init.mesh_infos;
            let mesh_slots = SlotTable::new(mesh_infos.len());
            let texture_slots = SlotTable::new(vulkan.textures.len());
            let texture_names = init.texture_names;
            let material_slots = MaterialTable::from_initial(build_initial_material_records(
                &scene.materials,
                &init.texture_by_key,
                &texture_slots,
            ));
            vulkan.cached_scene_bounds = scene_graph.compute_scene_bounds();
            let msaa_raw = vulkan.msaa_samples.as_raw();
            let initial_stats = RenderStats {
                total_objects: mesh_slots.alive_count(),
                msaa_samples: msaa_raw,
                ..Default::default()
            };
            Ok(Self {
                scene,
                scene_graph: RefCell::new(scene_graph),
                cull_bvh: RefCell::new(cull_bvh),
                mesh_infos,
                mesh_slots,
                texture_slots,
                texture_names,
                material_slots,
                backend: RefCell::new(Box::new(vulkan)),
                last_stats: RefCell::new(initial_stats),
            })
        }
        #[cfg(target_os = "macos")]
        {
            let scene_graph = SceneGraph::from_scene(&scene);
            let cull_bvh = CullBvh::build(&scene_graph, 16);
            let mut surface = crate::backend::metal::MetalSurface::new_detached(width, height)?;
            surface.set_msaa_samples(config.msaa_samples);
            surface.set_fixed_dt(config.fixed_dt);
            surface.pipeline_mut().compile_all_msl_libraries()?;
            Self::build_with_metal_surface(surface, scene, scene_graph, cull_bvh)
        }
    }

    /// Shared macOS Metal backend initialization for `Renderer::new` and
    /// `Renderer::from_raw_handles`.
    #[cfg(target_os = "macos")]
    fn build_with_metal_surface(
        mut surface: crate::backend::metal::MetalSurface,
        scene: Scene,
        scene_graph: SceneGraph,
        cull_bvh: CullBvh,
    ) -> Result<Self, RendererError> {
        let decoded_images = crate::backend::vulkan::textures::decode_scene_images_parallel(&scene.images);
        let (texture_inputs, texture_color_spaces, texture_by_key, texture_names) =
            plan_scene_texture_uploads(&scene, decoded_images);
        for (idx, (decoded, &cs)) in texture_inputs
            .iter()
            .zip(texture_color_spaces.iter())
            .enumerate()
        {
            surface.upload_texture_slot(
                idx,
                false,
                &decoded.pixels,
                decoded.width,
                decoded.height,
                cs,
            )?;
        }

        let texture_slots = SlotTable::new(texture_names.len());
        let initial_materials =
            build_initial_material_records(&scene.materials, &texture_by_key, &texture_slots);
        let material_slots = MaterialTable::from_initial(initial_materials);
        for (mi, mat) in scene.materials.iter().enumerate() {
            let lookup = |name: &str, cs: TextureColorSpace| -> Option<usize> {
                if name.is_empty() || name == "DEFAULT_BLANK_TEXTURE.png" {
                    None
                } else {
                    texture_by_key.get(&(name.to_string(), cs)).copied()
                }
            };
            let resolved = ResolvedMaterial {
                diffuse: mat.diffuse,
                albedo_slot: lookup(&mat.diffuse_texname, TextureColorSpace::Srgb),
                normal_slot: lookup(&mat.normal_texname, TextureColorSpace::Linear),
                roughness_slot: lookup(&mat.roughness_texname, TextureColorSpace::Linear),
                metallic_slot: lookup(&mat.metallic_texname, TextureColorSpace::Linear),
                height_slot: lookup(&mat.height_texname, TextureColorSpace::Linear),
                emissive_slot: lookup(&mat.emissive_texname, TextureColorSpace::Srgb),
                ao_slot: lookup(&mat.ao_texname, TextureColorSpace::Linear),
                clearcoat_normal_slot: lookup(
                    &mat.clearcoat_normal_texname,
                    TextureColorSpace::Linear,
                ),
                parallax_enabled: mat.parallax_enabled,
                metallic_factor: mat.metallic_factor,
                roughness_factor: mat.roughness_factor,
                opacity: mat.opacity,
                alpha_mode: mat.alpha_mode,
                double_sided: mat.double_sided,
                uv_scale: mat.uv_scale,
                uv_offset: mat.uv_offset,
                emissive_factor: mat.emissive_factor,
                unlit: mat.unlit,
                clearcoat_factor: mat.clearcoat_factor,
                clearcoat_roughness: mat.clearcoat_roughness,
                sheen_color: mat.sheen_color,
                sheen_roughness: mat.sheen_roughness,
                transmission_factor: mat.transmission_factor,
                ior: mat.ior,
            };
            surface.upsert_material_slot(mi, true, &resolved)?;
        }

        let mut mesh_infos = Vec::with_capacity(scene.meshes.len());
        for (i, mesh) in scene.meshes.iter().enumerate() {
            let transform = *mesh.matrix.borrow();
            let index_count = surface.upsert_mesh_slot(
                i,
                true,
                mesh,
                transform,
                compute_normal_matrix_cols(transform),
            )?;
            let mat = scene.materials.get(mesh.material_index);
            let mat_opt = mat.map(|_| mesh.material_index);
            let diffuse = mat.map(|m| m.diffuse).unwrap_or([0.8, 0.8, 0.8]);
            let alpha_mode = mat.map(|m| m.alpha_mode).unwrap_or(AlphaMode::Opaque);
            let double_sided = mat.map(|m| m.double_sided).unwrap_or(false);
            let tex_name = mat.map(|m| m.diffuse_texname.as_str()).unwrap_or("");
            let is_blank_name = tex_name.is_empty() || tex_name == "DEFAULT_BLANK_TEXTURE.png";
            let tex_idx = if tex_name.is_empty() {
                0
            } else {
                texture_by_key
                    .get(&(tex_name.to_string(), TextureColorSpace::Srgb))
                    .copied()
                    .unwrap_or(0)
            };
            let has_custom_texture = !is_blank_name && tex_idx > 0;
            mesh_infos.push(MeshRenderInfo {
                first_index: 0,
                index_count,
                texture_index: tex_idx,
                material_index: mat_opt,
                alpha_mode,
                double_sided,
                material_diffuse: [
                    diffuse[0],
                    diffuse[1],
                    diffuse[2],
                    if has_custom_texture { 1.0 } else { 0.0 },
                ],
                alive: true,
                has_custom_buffers: false,
                lod_ranges: Vec::new(),
            });
        }

        if let Some((size, pixels)) =
            crate::backend::vulkan::textures::try_load_skybox_dir(Path::new("textures/skybox"))
        {
            surface.set_skybox_cubemap(size, &pixels)?;
        } else {
            surface.use_procedural_skybox();
        }
        surface.set_scene_bounds(scene_graph.compute_scene_bounds());

        let mesh_slots = SlotTable::new(mesh_infos.len());
        let msaa_samples = surface.pipeline().msaa_sample_count() as u32;
        let initial_stats = RenderStats {
            total_objects: mesh_slots.alive_count(),
            msaa_samples,
            ..Default::default()
        };

        Ok(Self {
            scene,
            scene_graph: RefCell::new(scene_graph),
            cull_bvh: RefCell::new(cull_bvh),
            mesh_infos,
            mesh_slots,
            texture_slots,
            texture_names,
            material_slots,
            backend: RefCell::new(Box::new(surface)),
            last_stats: RefCell::new(initial_stats),
        })
    }

    /// Create a new renderer bound directly to an external macOS `MetalCanvasHandle`
    /// (`NSView` / `CAMetalLayer` / optional `MTLDevice`).
    #[cfg(target_os = "macos")]
    pub fn from_metal_canvas_handle(
        handle: crate::backend::metal::MetalCanvasHandle,
        scene: Scene,
    ) -> Result<Self, RendererError> {
        let scene_graph = SceneGraph::from_scene(&scene);
        let cull_bvh = CullBvh::build(&scene_graph, 16);
        let surface = crate::backend::metal::MetalSurface::from_canvas_handle(handle)?;
        Self::build_with_metal_surface(surface, scene, scene_graph, cull_bvh)
    }

    /// Create a new renderer from a `Scene` owned by a `quick3d::display::Display`.
    /// Empty scenes (0 meshes) are allowed and render the skybox / clear color.
    pub fn new(display: &Display, scene: Scene) -> Result<Self, RendererError> {
        let shader = Shader::default_vulkan()?;
        let scene_graph = SceneGraph::from_scene(&scene);
        let cull_bvh = CullBvh::build(&scene_graph, 16);
        #[cfg(target_os = "macos")]
        {
            let _ = &shader;
            use raw_window_handle::HasWindowHandle;
            let raw_window = display
                .window()
                .window_handle()
                .map_err(|e| RendererError::VulkanError(e.to_string()))?
                .as_raw();
            // SAFETY: the winit AppKit window handle is valid on this thread and
            // outlives the renderer; MetalSurface attaches the CAMetalLayer on the
            // main thread (winit's AppKit NSViews are main-thread-only).
            let surface = unsafe {
                crate::backend::metal::MetalSurface::from_window(
                    raw_window_handle::RawDisplayHandle::AppKit(
                        raw_window_handle::AppKitDisplayHandle::new(),
                    ),
                    raw_window,
                    display.inner_size().0.max(1),
                    display.inner_size().1.max(1),
                )
            }?;
            return Self::build_with_metal_surface(surface, scene, scene_graph, cull_bvh);
        }
        #[cfg(not(target_os = "macos"))]
        {
            let (mut vulkan, init) = VulkanState::new(display, &scene, &shader)?;
            let mesh_infos = init.mesh_infos;
            let mesh_slots = SlotTable::new(mesh_infos.len());
            let texture_slot_count = vulkan.textures.len();
            let texture_slots = SlotTable::new(texture_slot_count);
            let texture_names = init.texture_names;
            let material_slots = MaterialTable::from_initial(build_initial_material_records(
                &scene.materials,
                &init.texture_by_key,
                &texture_slots,
            ));
            vulkan.cached_scene_bounds = scene_graph.compute_scene_bounds();
            let msaa_raw = vulkan.msaa_samples.as_raw();
            let initial_stats = RenderStats {
                total_objects: mesh_slots.alive_count(),
                msaa_samples: msaa_raw,
                ..Default::default()
            };

            Ok(Self {
                scene,
                scene_graph: RefCell::new(scene_graph),
                cull_bvh: RefCell::new(cull_bvh),
                mesh_infos,
                mesh_slots,
                texture_slots,
                texture_names,
                material_slots,
                backend: RefCell::new(Box::new(vulkan)),
                last_stats: RefCell::new(initial_stats),
            })
        }
    }

    /// Create a new renderer bound to an external window/surface implementing
    /// `raw-window-handle` 0.6 (`HasDisplayHandle + HasWindowHandle`).
    pub fn from_window_handle<W: HasDisplayHandle + HasWindowHandle>(
        window: &W,
        width: u32,
        height: u32,
        scene: Scene,
    ) -> Result<Self, RendererError> {
        let raw_display = window
            .display_handle()
            .map_err(|e| RendererError::VulkanError(e.to_string()))?
            .as_raw();
        let raw_window = window
            .window_handle()
            .map_err(|e| RendererError::VulkanError(e.to_string()))?
            .as_raw();
        unsafe { Self::from_raw_handles(raw_display, raw_window, width, height, scene) }
    }

    /// Create a new renderer from raw `raw-window-handle` 0.6 handles and an initial extent.
    /// Empty scenes (0 meshes) are allowed and render the skybox / clear color.
    ///
    /// # Safety
    /// The caller must ensure `raw_display` and `raw_window` refer to valid native handles
    /// that outlive the returned `Renderer`.
    pub unsafe fn from_raw_handles(
        raw_display: RawDisplayHandle,
        raw_window: RawWindowHandle,
        width: u32,
        height: u32,
        scene: Scene,
    ) -> Result<Self, RendererError> {
        let shader = Shader::default_vulkan()?;
        let scene_graph = SceneGraph::from_scene(&scene);
        let cull_bvh = CullBvh::build(&scene_graph, 16);
        #[cfg(target_os = "macos")]
        {
            let _ = &shader;
            let surface = unsafe {
                crate::backend::metal::MetalSurface::from_window(
                    raw_display,
                    raw_window,
                    width.max(1),
                    height.max(1),
                )
            }?;
            return Self::build_with_metal_surface(surface, scene, scene_graph, cull_bvh);
        }
        #[cfg(not(target_os = "macos"))]
        {
            let (mut vulkan, init) = VulkanState::new_from_raw_handles(
                raw_display,
                raw_window,
                width,
                height,
                &scene,
                &shader,
                None,
            )?;
            let mesh_infos = init.mesh_infos;
            let mesh_slots = SlotTable::new(mesh_infos.len());
            let texture_slot_count = vulkan.textures.len();
            let texture_slots = SlotTable::new(texture_slot_count);
            let texture_names = init.texture_names;
            let material_slots = MaterialTable::from_initial(build_initial_material_records(
                &scene.materials,
                &init.texture_by_key,
                &texture_slots,
            ));
            vulkan.cached_scene_bounds = scene_graph.compute_scene_bounds();
            let msaa_raw = vulkan.msaa_samples.as_raw();
            let initial_stats = RenderStats {
                total_objects: mesh_slots.alive_count(),
                msaa_samples: msaa_raw,
                ..Default::default()
            };

            Ok(Self {
                scene,
                scene_graph: RefCell::new(scene_graph),
                cull_bvh: RefCell::new(cull_bvh),
                mesh_infos,
                mesh_slots,
                texture_slots,
                texture_names,
                material_slots,
                backend: RefCell::new(Box::new(vulkan)),
                last_stats: RefCell::new(initial_stats),
            })
        }
    }

    /// Current swapchain extent `(width, height)` in physical pixels.
    pub fn extent(&self) -> (u32, u32) {
        self.backend.borrow().extent()
    }

    /// Recreate the swapchain for an explicit physical pixel extent.
    /// Returns `Ok(false)` without modifying GPU resources when either dimension is zero.
    pub fn resize(&self, width: u32, height: u32) -> Result<bool, RendererError> {
        self.backend.borrow_mut().resize(width, height)
    }

    /// Per-frame rendering and visibility culling statistics from the last rendered frame.
    pub fn stats(&self) -> RenderStats {
        self.last_stats.borrow().clone()
    }

    /// Aggregate world-space bounding sphere of the loaded scene.
    pub fn scene_bounds(&self) -> BoundingSphere {
        self.backend.borrow().scene_bounds()
    }

    /// Enable or disable skybox rendering.
    pub fn set_skybox_enabled(&self, enabled: bool) {
        self.backend.borrow_mut().set_skybox_enabled(enabled);
    }

    /// Returns whether skybox rendering is currently enabled.
    pub fn is_skybox_enabled(&self) -> bool {
        self.backend.borrow().is_skybox_enabled()
    }

    /// Enable or disable directional shadow mapping.
    /// Default is enabled. Toggling does not rebuild the renderer or re-upload the scene.
    pub fn set_shadows_enabled(&self, enabled: bool) {
        self.backend.borrow_mut().set_shadows_enabled(enabled);
    }

    /// Returns whether directional shadow mapping is currently enabled.
    pub fn is_shadows_enabled(&self) -> bool {
        self.backend.borrow().is_shadows_enabled()
    }

    /// Adds a point light. Returns its light id, or `None` when all 16 slots are in use.
    pub fn add_point_light(
        &self,
        position: Vec3,
        color: [f32; 3],
        intensity: f32,
        range: f32,
    ) -> Option<usize> {
        self.backend
            .borrow_mut()
            .add_light(Light::point(position, color, intensity, range))
    }

    /// Adds a spot light (cone half-angles in radians). Returns its light id,
    /// or `None` when all slots are in use.
    #[allow(clippy::too_many_arguments)]
    pub fn add_spot_light(
        &self,
        position: Vec3,
        color: [f32; 3],
        intensity: f32,
        range: f32,
        direction: Vec3,
        inner_cone: f32,
        outer_cone: f32,
    ) -> Option<usize> {
        self.backend.borrow_mut().add_light(Light::spot(
            position, color, intensity, range, direction, inner_cone, outer_cone,
        ))
    }

    /// Adds a rectangular area light centered at `position`, emitting along `normal`,
    /// with horizontal span along `right` and total dimensions `(width, height)`.
    #[allow(clippy::too_many_arguments)]
    pub fn add_rect_light(
        &self,
        position: Vec3,
        color: [f32; 3],
        intensity: f32,
        range: f32,
        normal: Vec3,
        right: Vec3,
        width: f32,
        height: f32,
    ) -> Option<usize> {
        self.backend.borrow_mut().add_light(Light::rect(
            position, color, intensity, range, normal, right, width, height,
        ))
    }

    /// Adds a cylindrical/capsule tube area light centered at `position`, oriented
    /// along `axis` with total `length` and cross-section `radius`.
    #[allow(clippy::too_many_arguments)]
    pub fn add_tube_light(
        &self,
        position: Vec3,
        color: [f32; 3],
        intensity: f32,
        range: f32,
        axis: Vec3,
        length: f32,
        radius: f32,
    ) -> Option<usize> {
        self.backend.borrow_mut().add_light(Light::tube(
            position, color, intensity, range, axis, length, radius,
        ))
    }

    /// Removes a light by id. Returns `true` if a light was removed.
    pub fn remove_light(&self, id: usize) -> bool {
        self.backend.borrow_mut().remove_light(id)
    }

    /// Moves a light and (for spot lights) re-aims it. Returns `true` if the id is live.
    pub fn set_light_transform(&self, id: usize, position: Vec3, direction: Vec3) -> bool {
        self.backend
            .borrow_mut()
            .set_light_transform(id, position, direction)
    }

    /// Number of lights currently resident in the light array.
    pub fn light_count(&self) -> usize {
        self.backend.borrow().light_count()
    }

    /// Add a deferred/clustered oriented box decal (B-156).
    /// Returns its stable [`DecalId`], or `None` when the table is full or unsupported.
    pub fn add_decal(&self, desc: DecalDesc) -> Option<DecalId> {
        self.backend.borrow_mut().add_decal(desc)
    }

    /// Remove a decal by [`DecalId`]. Returns `true` if removed.
    pub fn remove_decal(&self, id: DecalId) -> bool {
        self.backend.borrow_mut().remove_decal(id)
    }

    /// Update a live decal's world transform matrix. Returns `true` if live.
    pub fn set_decal_transform(&self, id: DecalId, transform: Mat4) -> bool {
        self.backend.borrow_mut().set_decal_transform(id, transform)
    }

    /// Number of live decals registered in the backend.
    pub fn decal_count(&self) -> usize {
        self.backend.borrow().decal_count()
    }

    /// Enable or disable clustered decal evaluation at runtime.
    pub fn set_decals_enabled(&self, enabled: bool) {
        self.backend.borrow_mut().set_decals_enabled(enabled);
    }

    /// Returns whether clustered decal evaluation is enabled.
    pub fn is_decals_enabled(&self) -> bool {
        self.backend.borrow().is_decals_enabled()
    }

    /// Configure the SH L2 Global Illumination probe volume (B-157).
    pub fn set_gi_grid_config(&self, config: GiProbeGridConfig) {
        self.backend.borrow_mut().set_gi_grid_config(config);
    }

    /// Returns the active SH L2 Global Illumination probe volume configuration (B-157).
    pub fn gi_grid_config(&self) -> GiProbeGridConfig {
        self.backend.borrow().gi_grid_config()
    }

    /// Bake/update SH L2 Global Illumination probes from the current scene lighting (B-157).
    pub fn bake_gi_probes(&self) -> Result<(), RendererError> {
        self.backend.borrow_mut().bake_gi_probes()
    }

    /// Enable or disable indirect diffuse GI probe sampling (B-157).
    pub fn set_gi_enabled(&self, enabled: bool) {
        self.backend.borrow_mut().set_gi_enabled(enabled);
    }

    /// Returns whether indirect diffuse GI probe sampling is enabled (B-157).
    pub fn is_gi_enabled(&self) -> bool {
        self.backend.borrow().is_gi_enabled()
    }

    /// Set indirect diffuse GI irradiance multiplier (B-157).
    pub fn set_gi_intensity(&self, intensity: f32) {
        self.backend.borrow_mut().set_gi_intensity(intensity);
    }

    /// Returns the total number of probes in the active GI probe volume (B-157).
    pub fn gi_probe_count(&self) -> usize {
        self.backend.borrow().gi_probe_count()
    }

    /// Add a GPU compute particle, billboard, or ribbon emitter (B-152).
    pub fn add_particle_emitter(&self, config: ParticleEmitterConfig) -> Option<ParticleEmitterId> {
        self.backend.borrow_mut().add_particle_emitter(config)
    }

    /// Remove a particle emitter by [`ParticleEmitterId`] (B-152).
    pub fn remove_particle_emitter(&self, id: ParticleEmitterId) -> bool {
        self.backend.borrow_mut().remove_particle_emitter(id)
    }

    /// Update a live particle emitter's configuration (B-152).
    pub fn set_particle_emitter_config(
        &self,
        id: ParticleEmitterId,
        config: ParticleEmitterConfig,
    ) -> bool {
        self.backend
            .borrow_mut()
            .set_particle_emitter_config(id, config)
    }

    /// Number of live particle emitters registered in the backend (B-152).
    pub fn particle_emitter_count(&self) -> usize {
        self.backend.borrow().particle_emitter_count()
    }

    /// Enable or disable global GPU particle simulation and rendering (B-152).
    pub fn set_particles_enabled(&self, enabled: bool) {
        self.backend.borrow_mut().set_particles_enabled(enabled);
    }

    /// Returns whether GPU particle simulation and rendering are enabled (B-152).
    pub fn is_particles_enabled(&self) -> bool {
        self.backend.borrow().is_particles_enabled()
    }

    /// Add a dynamic directional light (up to [`MAX_DIRECTIONAL_LIGHTS`]).
    /// Slot 0 is seeded with the default sun. Returns `None` when full.
    pub fn add_directional_light(&self, light: DirectionalLight) -> Option<usize> {
        self.backend.borrow_mut().add_directional_light(light)
    }

    /// Remove a directional light by slot id. Returns `false` if the slot was empty/invalid.
    pub fn remove_directional_light(&self, id: usize) -> bool {
        self.backend.borrow_mut().remove_directional_light(id)
    }

    /// Update an existing directional light slot in place.
    pub fn set_directional_light(&self, id: usize, light: DirectionalLight) -> bool {
        self.backend.borrow_mut().set_directional_light(id, light)
    }

    /// Number of active directional lights.
    pub fn directional_light_count(&self) -> usize {
        self.backend.borrow().directional_light_count()
    }

    /// Snapshot of all active `(slot_id, DirectionalLight)` entries.
    pub fn directional_lights(&self) -> Vec<(usize, DirectionalLight)> {
        self.backend.borrow().directional_lights()
    }

    /// Registers a reflection probe at `position` with influence `radius`.
    /// Radiance is captured by `bake_reflection_probes`.
    pub fn add_reflection_probe(
        &self,
        position: Vec3,
        radius: f32,
    ) -> Result<ReflectionProbeId, RendererError> {
        self.backend
            .borrow_mut()
            .add_reflection_probe(position, radius)
    }

    /// Registers a reflection probe with explicit proxy AABB bounds for
    /// Parallax Corrected Cubemaps (PCC) (B-137).
    pub fn add_reflection_probe_with_bounds(
        &self,
        position: Vec3,
        radius: f32,
        aabb_min: Vec3,
        aabb_max: Vec3,
    ) -> Result<ReflectionProbeId, RendererError> {
        let id = self.add_reflection_probe(position, radius)?;
        let _ = self.set_reflection_probe_bounds(id, aabb_min, aabb_max);
        Ok(id)
    }

    /// Updates the proxy AABB bounds used for ray-box parallax correction (B-137).
    pub fn set_reflection_probe_bounds(
        &self,
        id: ReflectionProbeId,
        aabb_min: Vec3,
        aabb_max: Vec3,
    ) -> bool {
        self.backend
            .borrow_mut()
            .set_reflection_probe_bounds(id, aabb_min, aabb_max)
    }

    /// Returns the proxy AABB `(min, max)` bounds for a reflection probe (B-137).
    pub fn reflection_probe_bounds(&self, id: ReflectionProbeId) -> Option<(Vec3, Vec3)> {
        self.backend.borrow().reflection_probe_bounds(id)
    }

    /// Removes a reflection probe. Returns `true` if the id was live.
    pub fn remove_reflection_probe(&self, id: ReflectionProbeId) -> bool {
        self.backend.borrow_mut().remove_reflection_probe(id)
    }

    /// Re-captures every registered probe from the scene as rendered with the
    /// mesh transforms of the last rendered frame.
    pub fn bake_reflection_probes(
        &self,
        shader: &Shader,
        camera: &Camera,
    ) -> Result<(), RendererError> {
        let mut backend = self.backend.borrow_mut();
        let mut graph = self.scene_graph.borrow_mut();
        backend.bake_reflection_probes(shader, camera, &mut graph, &self.mesh_infos)
    }

    /// Enable or disable automatic GPU instancing of meshes that share a
    /// material (8 or more visible meshes). Default is enabled.
    pub fn set_auto_instancing_enabled(&self, enabled: bool) {
        self.backend
            .borrow_mut()
            .set_auto_instancing_enabled(enabled);
    }

    /// Returns whether automatic GPU instancing is currently enabled.
    pub fn is_auto_instancing_enabled(&self) -> bool {
        self.backend.borrow().is_auto_instancing_enabled()
    }

    /// Enable or disable GPU compute frustum culling and multi-draw indirect
    /// for manual and automatic instancing batches (B-143).
    pub fn set_gpu_culling_enabled(&self, enabled: bool) {
        self.backend.borrow_mut().set_gpu_culling_enabled(enabled);
    }

    /// Returns whether GPU compute frustum culling and multi-draw indirect are enabled (B-143).
    pub fn is_gpu_culling_enabled(&self) -> bool {
        self.backend.borrow().is_gpu_culling_enabled()
    }

    /// Returns whether the active Vulkan device enables `drawIndirectCount` (Vulkan 1.2).
    pub fn draw_indirect_count_supported(&self) -> bool {
        self.backend.borrow().draw_indirect_count_supported()
    }

    /// Enable or disable Hierarchical-Z (Hi-Z) previous-frame depth pyramid occlusion culling (B-148).
    pub fn set_hiz_culling_enabled(&self, enabled: bool) {
        self.backend.borrow_mut().set_hiz_culling_enabled(enabled);
    }

    /// Returns whether Hierarchical-Z (Hi-Z) occlusion culling is currently enabled (B-148).
    pub fn is_hiz_culling_enabled(&self) -> bool {
        self.backend.borrow().is_hiz_culling_enabled()
    }

    /// Enable or disable ACES tonemapping at the end of the lit pass.
    /// Default is enabled.
    pub fn set_tonemapping_enabled(&self, enabled: bool) {
        self.backend.borrow_mut().set_tonemapping_enabled(enabled);
    }

    /// Returns whether ACES tonemapping is currently enabled.
    pub fn is_tonemapping_enabled(&self) -> bool {
        self.backend.borrow().is_tonemapping_enabled()
    }

    /// Select the HDR-to-LDR tonemapping curve (`Aces`, `Agx`, `Reinhard`, or `None`).
    pub fn set_tonemap_mode(&self, mode: TonemapMode) {
        self.backend.borrow_mut().set_tonemap_mode(mode);
    }

    /// Returns the active tonemapping curve.
    pub fn tonemap_mode(&self) -> TonemapMode {
        self.backend.borrow().tonemap_mode()
    }

    /// Set the linear exposure multiplier applied before tonemapping (clamped `>= 0.0`).
    pub fn set_exposure(&self, exposure: f32) {
        let clamped = if exposure.is_finite() {
            exposure.max(0.0)
        } else {
            1.0
        };
        self.backend.borrow_mut().set_exposure(clamped);
    }

    /// Returns the active linear exposure multiplier.
    pub fn exposure(&self) -> f32 {
        self.backend.borrow().exposure()
    }

    /// Update the HDR bloom configuration at runtime.
    pub fn set_bloom_config(&self, config: BloomConfig) {
        self.backend.borrow_mut().set_bloom_config(config);
    }

    /// Returns the active HDR bloom configuration.
    pub fn bloom_config(&self) -> BloomConfig {
        self.backend.borrow().bloom_config()
    }

    /// Update the half-resolution SSAO configuration at runtime.
    pub fn set_ssao_config(&self, config: SsaoConfig) {
        self.backend.borrow_mut().set_ssao_config(config);
    }

    /// Returns the active half-resolution SSAO configuration.
    pub fn ssao_config(&self) -> SsaoConfig {
        self.backend.borrow().ssao_config()
    }

    /// Update the linear-HDR distance and height exponential fog configuration (B-134).
    pub fn set_fog_config(&self, config: FogConfig) {
        self.backend.borrow_mut().set_fog_config(config);
    }

    /// Returns the active fog configuration (B-134).
    pub fn fog_config(&self) -> FogConfig {
        self.backend.borrow().fog_config()
    }

    /// Enable or disable linear-HDR exponential fog without altering other fog parameters (B-134).
    pub fn set_fog_enabled(&self, enabled: bool) {
        let mut cfg = self.fog_config();
        cfg.enabled = enabled;
        self.set_fog_config(cfg);
    }

    /// Returns whether linear-HDR exponential fog is currently enabled (B-134).
    pub fn is_fog_enabled(&self) -> bool {
        self.fog_config().enabled
    }

    /// Update the FXAA post-processing anti-aliasing configuration (B-136).
    pub fn set_fxaa_config(&self, config: FxaaConfig) {
        self.backend.borrow_mut().set_fxaa_config(config);
    }

    /// Returns the active FXAA configuration (B-136).
    pub fn fxaa_config(&self) -> FxaaConfig {
        self.backend.borrow().fxaa_config()
    }

    /// Enable or disable FXAA edge smoothing without altering quality/thresholds (B-136).
    pub fn set_fxaa_enabled(&self, enabled: bool) {
        let mut cfg = self.fxaa_config();
        cfg.enabled = enabled;
        self.set_fxaa_config(cfg);
    }

    /// Returns whether FXAA anti-aliasing is currently enabled (B-136).
    pub fn is_fxaa_enabled(&self) -> bool {
        self.fxaa_config().enabled
    }

    /// Update the 3D LUT color grading configuration at runtime (B-144).
    pub fn set_lut_config(&self, config: LutConfig) {
        self.backend.borrow_mut().set_lut_config(config);
    }

    /// Returns the active 3D LUT color grading configuration (B-144).
    pub fn lut_config(&self) -> LutConfig {
        self.backend.borrow().lut_config()
    }

    /// Upload custom `size × size × size` RGBA float data for 3D LUT color grading (B-144).
    pub fn set_lut_data(&self, size: u32, data: &[[f32; 4]]) -> Result<(), RendererError> {
        self.backend.borrow_mut().set_lut_data(size, data)
    }

    /// Update the Depth of Field bokeh blur configuration at runtime (B-144).
    pub fn set_dof_config(&self, config: DepthOfFieldConfig) {
        self.backend.borrow_mut().set_dof_config(config);
    }

    /// Returns the active Depth of Field configuration (B-144).
    pub fn dof_config(&self) -> DepthOfFieldConfig {
        self.backend.borrow().dof_config()
    }

    /// Update the camera motion blur configuration at runtime (B-144).
    pub fn set_motion_blur_config(&self, config: MotionBlurConfig) {
        self.backend.borrow_mut().set_motion_blur_config(config);
    }

    /// Returns the active camera motion blur configuration (B-144).
    pub fn motion_blur_config(&self) -> MotionBlurConfig {
        self.backend.borrow().motion_blur_config()
    }

    /// Set the texture sampler anisotropic filtering level (clamped to device limits).
    pub fn set_sampler_anisotropy(&self, anisotropy: f32) -> Result<(), RendererError> {
        let mut cfg = self.backend.borrow().sampler_config();
        cfg.anisotropy = anisotropy;
        self.backend.borrow_mut().set_sampler_config(cfg)
    }

    /// Set the texture sampler mipmap LOD bias (clamped to device limits).
    pub fn set_sampler_mip_lod_bias(&self, bias: f32) -> Result<(), RendererError> {
        let mut cfg = self.backend.borrow().sampler_config();
        cfg.mip_lod_bias = bias;
        self.backend.borrow_mut().set_sampler_config(cfg)
    }

    /// Replace the shared texture sampler configuration (clamped to device limits).
    pub fn set_sampler_config(&self, config: SamplerConfig) -> Result<(), RendererError> {
        self.backend.borrow_mut().set_sampler_config(config)
    }

    /// Returns the active shared texture sampler configuration.
    pub fn sampler_config(&self) -> SamplerConfig {
        self.backend.borrow().sampler_config()
    }

    /// Replaces the ordered compositor pass chain (B-091).
    ///
    /// The chain is normalized first: duplicate passes are dropped, `Lit` is
    /// prepended when missing (nothing shades without it), and an empty slice
    /// restores [`default_post_chain`]. Inactive nodes stay in place so runtime
    /// toggles never reorder the frame.
    pub fn set_post_chain(&self, chain: &[PassNode]) {
        let normalized = if chain.is_empty() {
            default_post_chain()
        } else {
            normalize_post_chain(chain)
        };
        self.backend.borrow_mut().set_post_chain(&normalized);
    }

    /// Returns the active compositor chain, in execution order.
    pub fn post_chain(&self) -> Vec<PassNode> {
        self.backend.borrow().post_chain()
    }

    /// Enables or disables one compositor pass without changing the chain order.
    /// Returns `true` when a matching node was found.
    pub fn set_post_pass_enabled(&self, pass: PostPass, enabled: bool) -> bool {
        let mut chain = self.post_chain();
        let mut found = false;
        for node in chain.iter_mut() {
            if node.pass == pass {
                node.enabled = enabled;
                found = true;
                break;
            }
        }
        if found {
            self.backend.borrow_mut().set_post_chain(&chain);
        }
        found
    }

    /// Returns whether a compositor pass would run right now (enabled in the
    /// chain and supported by the current device state).
    pub fn is_post_pass_enabled(&self, pass: PostPass) -> bool {
        let chain = self.post_chain();
        let stats = self.stats();
        plan_post_passes(
            &chain,
            stats.hdr_target,
            self.is_tonemapping_enabled(),
            self.is_reflections_enabled(),
        )
        .contains(&pass)
    }

    /// Enables or disables the bloom compositor pass without reordering the chain (B-092).
    pub fn set_bloom_enabled(&self, enabled: bool) -> bool {
        self.set_post_pass_enabled(PostPass::Bloom, enabled)
    }

    /// Returns whether the bloom compositor pass is active for the current device state (B-092).
    pub fn is_bloom_enabled(&self) -> bool {
        self.is_post_pass_enabled(PostPass::Bloom)
    }

    /// Enables or disables the half-res SSAO compositor pass without reordering the chain (B-092).
    pub fn set_ssao_enabled(&self, enabled: bool) -> bool {
        self.set_post_pass_enabled(PostPass::Ssao, enabled)
    }

    /// Returns whether the half-res SSAO compositor pass is active for the current device state (B-092).
    pub fn is_ssao_enabled(&self) -> bool {
        self.is_post_pass_enabled(PostPass::Ssao)
    }

    /// Enable or disable weighted blended order-independent transparency (B-097).
    /// When disabled (default), transparent meshes render back-to-front in the main pass.
    pub fn set_oit_enabled(&self, enabled: bool) {
        self.backend.borrow_mut().set_oit_enabled(enabled);
    }

    /// Returns whether weighted blended OIT is currently enabled (B-097).
    pub fn is_oit_enabled(&self) -> bool {
        self.backend.borrow().is_oit_enabled()
    }

    /// Returns `(cached_entries, hits, misses)` for the shader permutation cache (B-098).
    pub fn shader_permutation_cache_stats(&self) -> (usize, u64, u64) {
        self.backend.borrow().shader_permutation_cache_stats()
    }

    /// Enable or disable Forward+ tile light culling (16x16 tile light lists).
    /// Default is enabled. Has no effect when no local lights are active.
    pub fn set_forward_plus_enabled(&self, enabled: bool) {
        self.backend.borrow_mut().set_forward_plus_enabled(enabled);
    }

    /// Returns whether Forward+ tile light culling is currently enabled.
    pub fn is_forward_plus_enabled(&self) -> bool {
        self.backend.borrow().is_forward_plus_enabled()
    }

    /// Enable or disable point/spot light shadow mapping into the cube-array
    /// atlas (Vulkan backend). Default is enabled. Other backends store the
    /// flag but render no local shadow GPU path.
    pub fn set_local_light_shadows_enabled(&self, enabled: bool) {
        self.backend
            .borrow_mut()
            .set_local_light_shadows_enabled(enabled);
    }

    /// Returns whether local (point/spot) light shadows are currently enabled.
    pub fn is_local_light_shadows_enabled(&self) -> bool {
        self.backend.borrow().is_local_light_shadows_enabled()
    }

    /// Sets the number of directional shadow cascades (1..=3). Default is 3.
    /// Values outside the range are clamped.
    pub fn set_shadow_cascades(&self, cascades: u32) {
        self.backend.borrow_mut().set_shadow_cascades(cascades);
    }

    /// Returns the active directional shadow cascade count.
    pub fn shadow_cascade_count(&self) -> u32 {
        self.backend.borrow().shadow_cascade_count()
    }

    /// Enable or disable point/spot light contribution to the lit pass.
    /// Default is enabled.
    pub fn set_local_lights_enabled(&self, enabled: bool) {
        self.backend.borrow_mut().set_local_lights_enabled(enabled);
    }

    /// Returns whether point/spot lights are currently enabled.
    pub fn is_local_lights_enabled(&self) -> bool {
        self.backend.borrow().is_local_lights_enabled()
    }

    /// Enable or disable scene reflections (skybox environment + screen-space hits).
    /// Default is enabled. Toggling does not rebuild the renderer or re-upload the scene.
    pub fn set_reflections_enabled(&self, enabled: bool) {
        self.backend.borrow_mut().set_reflections_enabled(enabled);
    }

    /// Returns whether scene reflections are currently enabled.
    pub fn is_reflections_enabled(&self) -> bool {
        self.backend.borrow().is_reflections_enabled()
    }

    /// Enable or disable hardware ray tracing for the lit pass.
    /// Default is disabled. Enabling is a no-op when the device or backend
    /// does not support Vulkan ray query. Toggling does not rebuild the
    /// renderer or re-upload the scene.
    pub fn set_ray_tracing_enabled(&self, enabled: bool) {
        self.backend.borrow_mut().set_ray_tracing_enabled(enabled);
    }

    /// Returns whether hardware ray tracing is currently enabled.
    pub fn is_ray_tracing_enabled(&self) -> bool {
        self.backend.borrow().is_ray_tracing_enabled()
    }

    /// Returns whether the current backend/device can run the ray-tracing path.
    pub fn is_ray_tracing_supported(&self) -> bool {
        self.backend.borrow().is_ray_tracing_supported()
    }

    /// Upload 6 square RGBA8 cubemap faces (`+X, -X, +Y, -Y, +Z, -Z`) for skybox rendering.
    pub fn set_skybox_cubemap_faces(
        &self,
        faces_rgba: [&[u8]; 6],
        size: u32,
    ) -> Result<(), RendererError> {
        if size == 0 {
            return Err(RendererError::VulkanError(
                "skybox cubemap face size must be greater than zero".to_string(),
            ));
        }
        let expected_len = (size as usize)
            .checked_mul(size as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| {
                RendererError::VulkanError("skybox cubemap dimensions overflow".to_string())
            })?;
        let mut packed = Vec::with_capacity(expected_len * 6);
        for (idx, face) in faces_rgba.iter().enumerate() {
            if face.len() != expected_len {
                return Err(RendererError::VulkanError(format!(
                    "skybox face {} byte length {} does not match {}x{} RGBA ({})",
                    idx,
                    face.len(),
                    size,
                    size,
                    expected_len
                )));
            }
            packed.extend_from_slice(face);
        }
        self.backend.borrow_mut().set_skybox_cubemap(size, &packed)
    }

    /// Switch back to the built-in procedural atmospheric skybox shader.
    pub fn use_procedural_skybox(&self) {
        self.backend.borrow_mut().use_procedural_skybox();
    }

    /// Replace the editor overlay batch (grid lines, bounding lines, gizmo lines/tris).
    pub fn set_overlay_batch(&self, batch: OverlayBatch) {
        self.backend.borrow_mut().set_overlay_batch(batch);
    }

    /// Clear all editor overlay geometry.
    pub fn clear_overlay(&self) {
        self.backend.borrow_mut().clear_overlay();
    }

    /// Configure active selected mesh IDs to highlight with an automatic wireframe overlay.
    pub fn set_selected_meshes(&self, ids: &[MeshId]) {
        let mut indices = Vec::with_capacity(ids.len());
        for id in ids {
            if let Some(idx) = self.mesh_slots.validate(id.index, id.generation) {
                indices.push(idx);
            }
        }
        self.backend.borrow_mut().set_selected_mesh_indices(indices);
    }

    /// Perform BVH-accelerated CPU ray-triangle object picking from normalized device coordinates `[-1, 1]`.
    pub fn pick_ray(&self, camera: &Camera, ndc_x: f32, ndc_y: f32) -> Option<(MeshId, RayHit)> {
        let ray = Ray::from_ndc(
            ndc_x,
            ndc_y,
            &camera.modelview_matrix,
            &camera.projection_matrix,
        )?;
        let graph = self.scene_graph.borrow();
        let mut bvh = self.cull_bvh.borrow_mut();
        if bvh.is_dirty() {
            *bvh = CullBvh::build(&graph, 16);
        }
        let hit = pick_scene_ray(&self.scene, &graph, &bvh, &ray)?;
        let alive = self
            .mesh_infos
            .get(hit.mesh_index)
            .map(|m| m.alive)
            .unwrap_or(false);
        if !alive {
            return None;
        }
        let mesh_id = MeshId {
            index: hit.mesh_index as u32,
            generation: *self.mesh_slots.generations.get(hit.mesh_index)?,
        };
        Some((mesh_id, hit))
    }

    /// Look up a live `Mesh` by name.
    pub fn get_mesh(&self, name: &str) -> Result<&Mesh, Error> {
        for (idx, mesh) in self.scene.meshes.iter().enumerate() {
            if self.mesh_infos.get(idx).map(|m| m.alive).unwrap_or(false) && mesh.name == name {
                return Ok(mesh);
            }
        }
        Err(Error::new(ErrorKind::NotFound, "Unable to load mesh"))
    }

    /// Return all currently live `MeshId` handles.
    pub fn mesh_ids(&self) -> Vec<MeshId> {
        self.mesh_slots
            .alive
            .iter()
            .enumerate()
            .filter_map(|(i, &alive)| {
                if alive {
                    Some(MeshId {
                        index: i as u32,
                        generation: self.mesh_slots.generations[i],
                    })
                } else {
                    None
                }
            })
            .collect()
    }

    /// Look up a live `MeshId` by mesh name.
    pub fn mesh_id_by_name(&self, name: &str) -> Option<MeshId> {
        for (i, mesh) in self.scene.meshes.iter().enumerate() {
            if self.mesh_infos.get(i).map(|m| m.alive).unwrap_or(false) && mesh.name == name {
                return Some(MeshId {
                    index: i as u32,
                    generation: self.mesh_slots.generations[i],
                });
            }
        }
        None
    }

    /// Upload a new RGBA8 GPU texture using sRGB color space and return its stable `TextureId`.
    ///
    /// For non-color PBR maps (normal, roughness, metallic), prefer
    /// [`Self::upload_texture_with_color_space`] with [`TextureColorSpace::Linear`].
    pub fn upload_texture(
        &mut self,
        name: impl Into<String>,
        rgba: &[u8],
        width: u32,
        height: u32,
    ) -> Result<TextureId, RendererError> {
        self.upload_texture_with_color_space(name, rgba, width, height, TextureColorSpace::Srgb)
    }

    /// Upload a new RGBA8 GPU texture with an explicit color space (`Srgb` for albedo,
    /// `Linear` / `R8G8B8A8_UNORM` for normal, roughness, and metallic maps) and return
    /// its stable `TextureId`.
    pub fn upload_texture_with_color_space(
        &mut self,
        name: impl Into<String>,
        rgba: &[u8],
        width: u32,
        height: u32,
        color_space: TextureColorSpace,
    ) -> Result<TextureId, RendererError> {
        let (slot_idx, generation, reused) = self.texture_slots.alloc();
        if let Err(err) = self.backend.borrow_mut().upload_texture_slot(
            slot_idx,
            reused,
            rgba,
            width,
            height,
            color_space,
        ) {
            let _ = self.texture_slots.free_slot(slot_idx as u32, generation);
            return Err(err);
        }
        if reused {
            self.texture_names[slot_idx] = Some(name.into());
        } else {
            self.texture_names.push(Some(name.into()));
        }
        Ok(TextureId {
            index: slot_idx as u32,
            generation,
        })
    }

    /// Remove a dynamically uploaded texture, deferring GPU destruction until safe.
    /// Slot 0 (the built-in 1x1 white fallback texture) cannot be removed.
    /// Any live `MaterialId` referencing this texture falls back cleanly to defaults.
    pub fn remove_texture(&mut self, id: TextureId) -> Result<(), RendererError> {
        if id.index == 0 {
            return Err(RendererError::VulkanError(
                "cannot remove built-in default white texture".to_string(),
            ));
        }
        let slot_idx = self
            .texture_slots
            .free_slot(id.index, id.generation)
            .ok_or_else(|| RendererError::VulkanError("stale or invalid TextureId".to_string()))?;
        self.backend.borrow_mut().remove_texture_slot(slot_idx);
        if let Some(n) = self.texture_names.get_mut(slot_idx) {
            *n = None;
        }
        // Reset any live mesh still pointing directly at this texture back to fallback slot 0.
        for info in &mut self.mesh_infos {
            if info.texture_index == slot_idx {
                info.texture_index = 0;
                info.material_diffuse[3] = 0.0;
            }
        }
        // Strip the removed texture from any live PBR materials and refresh their GPU descriptors.
        // Attempt every affected material rather than returning early on the first error so no
        // remaining live material stays bound to a destroyed texture slot.
        let modified_mats = self.material_slots.strip_texture(id);
        let mut first_err: Option<RendererError> = None;
        for (mat_idx, cleared_albedo) in modified_mats {
            if cleared_albedo {
                for info in &mut self.mesh_infos {
                    if info.material_index == Some(mat_idx) {
                        info.texture_index = 0;
                        info.material_diffuse[3] = 0.0;
                    }
                }
            }
            if let Some(desc) = self.material_slots.get(mat_idx).cloned() {
                match self.resolve_material_desc(&desc) {
                    Ok(resolved) => {
                        if let Err(err) = self
                            .backend
                            .borrow_mut()
                            .upsert_material_slot(mat_idx, false, &resolved)
                        {
                            if first_err.is_none() {
                                first_err = Some(err);
                            }
                        }
                    }
                    Err(err) => {
                        if first_err.is_none() {
                            first_err = Some(err);
                        }
                    }
                }
            }
        }
        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(())
    }

    fn resolve_optional_texture_slot_in(
        texture_slots: &SlotTable,
        texture_id: Option<TextureId>,
    ) -> Result<Option<usize>, RendererError> {
        match texture_id {
            None => Ok(None),
            Some(tid) => {
                let idx = texture_slots
                    .validate(tid.index, tid.generation)
                    .ok_or_else(|| {
                        RendererError::VulkanError("stale or invalid TextureId".to_string())
                    })?;
                Ok(Some(idx))
            }
        }
    }

    fn resolve_material_desc_with(
        texture_slots: &SlotTable,
        desc: &MaterialDesc,
    ) -> Result<ResolvedMaterial, RendererError> {
        Ok(ResolvedMaterial {
            diffuse: desc.diffuse,
            albedo_slot: Self::resolve_optional_texture_slot_in(texture_slots, desc.albedo_texture)?,
            normal_slot: Self::resolve_optional_texture_slot_in(texture_slots, desc.normal_texture)?,
            roughness_slot: Self::resolve_optional_texture_slot_in(texture_slots, desc.roughness_texture)?,
            metallic_slot: Self::resolve_optional_texture_slot_in(texture_slots, desc.metallic_texture)?,
            height_slot: Self::resolve_optional_texture_slot_in(texture_slots, desc.height_texture)?,
            emissive_slot: Self::resolve_optional_texture_slot_in(texture_slots, desc.emissive_texture)?,
            ao_slot: Self::resolve_optional_texture_slot_in(texture_slots, desc.ao_texture)?,
            clearcoat_normal_slot: Self::resolve_optional_texture_slot_in(
                texture_slots,
                desc.clearcoat_normal_texture,
            )?,
            parallax_enabled: desc.parallax_enabled,
            metallic_factor: desc.metallic_factor,
            roughness_factor: desc.roughness_factor,
            opacity: desc.opacity,
            alpha_mode: desc.alpha_mode,
            double_sided: desc.double_sided,
            uv_scale: desc.uv_scale,
            uv_offset: desc.uv_offset,
            emissive_factor: desc.emissive_factor,
            unlit: desc.unlit,
            clearcoat_factor: desc.clearcoat_factor,
            clearcoat_roughness: desc.clearcoat_roughness,
            sheen_color: desc.sheen_color,
            sheen_roughness: desc.sheen_roughness,
            transmission_factor: desc.transmission_factor,
            ior: desc.ior,
        })
    }

    fn resolve_material_desc(
        &self,
        desc: &MaterialDesc,
    ) -> Result<ResolvedMaterial, RendererError> {
        Self::resolve_material_desc_with(&self.texture_slots, desc)
    }

    /// Look up a live `MaterialId` by material name.
    pub fn material_id_by_name(&self, name: &str) -> Option<MaterialId> {
        self.material_slots.find_by_name(name)
    }

    /// Register a new runtime PBR material without recreating `Renderer`.
    pub fn add_material(&mut self, desc: MaterialDesc) -> Result<MaterialId, RendererError> {
        let resolved = self.resolve_material_desc(&desc)?;
        let (slot_idx, generation, reused) = self.material_slots.alloc(desc);
        if let Err(err) = self
            .backend
            .borrow_mut()
            .upsert_material_slot(slot_idx, !reused, &resolved)
        {
            self.material_slots.rollback_alloc(slot_idx, generation);
            return Err(err);
        }
        Ok(MaterialId {
            index: slot_idx as u32,
            generation,
        })
    }

    /// Update an existing live PBR material in place (with deferred GPU retirement).
    /// Also syncs cached draw state (`alpha_mode`, `texture_index`, `material_diffuse`)
    /// for all live meshes referencing this material.
    pub fn update_material(
        &mut self,
        id: MaterialId,
        desc: MaterialDesc,
    ) -> Result<(), RendererError> {
        let slot_idx = self
            .material_slots
            .validate(id)
            .ok_or_else(|| RendererError::VulkanError("stale or invalid MaterialId".to_string()))?;
        let resolved = self.resolve_material_desc(&desc)?;
        self.backend
            .borrow_mut()
            .upsert_material_slot(slot_idx, false, &resolved)?;
        let _ = self.material_slots.update(id, desc);
        let tex_idx = resolved.albedo_slot.unwrap_or(0);
        let mat_diffuse = resolved.to_material_diffuse();
        for info in &mut self.mesh_infos {
            if info.material_index == Some(slot_idx) {
                info.texture_index = tex_idx;
                info.alpha_mode = resolved.alpha_mode;
                info.double_sided = resolved.double_sided;
                info.material_diffuse = mat_diffuse;
            }
        }
        Ok(())
    }

    /// Remove a live PBR material, deferring GPU descriptor/UBO destruction until safe.
    /// Any live mesh referencing it reverts to its fallback diffuse state (`material_index = None`).
    pub fn remove_material(&mut self, id: MaterialId) -> Result<(), RendererError> {
        let slot_idx = self
            .material_slots
            .remove(id)
            .ok_or_else(|| RendererError::VulkanError("stale or invalid MaterialId".to_string()))?;
        self.backend.borrow_mut().remove_material_slot(slot_idx);
        for info in &mut self.mesh_infos {
            if info.material_index == Some(slot_idx) {
                info.material_index = None;
                info.alpha_mode = AlphaMode::Opaque;
                info.double_sided = false;
                info.texture_index = 0;
                info.material_diffuse[3] = 0.0;
            }
        }
        Ok(())
    }

    /// Assign (or clear with `None`) a runtime PBR material on a live mesh.
    pub fn set_mesh_material(
        &mut self,
        mesh_id: MeshId,
        material_id: Option<MaterialId>,
    ) -> Result<(), RendererError> {
        let mesh_slot = self
            .mesh_slots
            .validate(mesh_id.index, mesh_id.generation)
            .ok_or_else(|| RendererError::VulkanError("stale or invalid MeshId".to_string()))?;
        match material_id {
            None => {
                self.mesh_infos[mesh_slot].material_index = None;
                self.mesh_infos[mesh_slot].alpha_mode = AlphaMode::Opaque;
                self.mesh_infos[mesh_slot].double_sided = false;
                self.mesh_infos[mesh_slot].texture_index = 0;
                self.mesh_infos[mesh_slot].material_diffuse[3] = 0.0;
                Ok(())
            }
            Some(mid) => {
                let mat_slot = self.material_slots.validate(mid).ok_or_else(|| {
                    RendererError::VulkanError("stale or invalid MaterialId".to_string())
                })?;
                let desc = self.material_slots.get(mat_slot).ok_or_else(|| {
                    RendererError::VulkanError("stale or invalid MaterialId".to_string())
                })?;
                let resolved = Self::resolve_material_desc_with(&self.texture_slots, desc)?;
                let info = &mut self.mesh_infos[mesh_slot];
                info.material_index = Some(mat_slot);
                info.alpha_mode = resolved.alpha_mode;
                info.double_sided = resolved.double_sided;
                info.texture_index = resolved.albedo_slot.unwrap_or(0);
                info.material_diffuse = resolved.to_material_diffuse();
                self.scene.meshes[mesh_slot].material_index = mat_slot;
                Ok(())
            }
        }
    }

    /// Add a new mesh at runtime bound to an optional PBR `MaterialId`.
    pub fn add_mesh_with_material(
        &mut self,
        mesh: Mesh,
        material_id: Option<MaterialId>,
    ) -> Result<MeshId, RendererError> {
        let id = self.add_mesh(mesh, None, [0.8, 0.8, 0.8])?;
        if let Some(mid) = material_id {
            if let Err(err) = self.set_mesh_material(id, Some(mid)) {
                let _ = self.remove_mesh(id);
                return Err(err);
            }
        }
        Ok(id)
    }

    /// Replace an existing mesh's geometry/transform and bind an optional PBR `MaterialId`.
    pub fn update_mesh_with_material(
        &mut self,
        id: MeshId,
        mesh: Mesh,
        material_id: Option<MaterialId>,
    ) -> Result<(), RendererError> {
        self.update_mesh(id, mesh, None, [0.8, 0.8, 0.8])?;
        self.set_mesh_material(id, material_id)
    }

    /// Replace a live mesh with the current generated geometry of a Heightfield.
    pub fn update_heightfield_mesh(
        &mut self,
        id: MeshId,
        heightfield: &Heightfield,
        texture_id: Option<TextureId>,
        material_diffuse: [f32; 3],
    ) -> Result<(), RendererError> {
        self.update_mesh(id, heightfield.mesh(), texture_id, material_diffuse)
    }

    fn resolve_texture_slot(
        &self,
        texture_id: Option<TextureId>,
    ) -> Result<(usize, bool), RendererError> {
        match texture_id {
            None => Ok((0, false)),
            Some(tid) => {
                let idx = self
                    .texture_slots
                    .validate(tid.index, tid.generation)
                    .ok_or_else(|| {
                        RendererError::VulkanError("stale or invalid TextureId".to_string())
                    })?;
                Ok((idx, idx > 0))
            }
        }
    }

    /// Add a new mesh at runtime without recreating the Vulkan device or swapchain.
    pub fn add_mesh(
        &mut self,
        mesh: Mesh,
        texture_id: Option<TextureId>,
        material_diffuse: [f32; 3],
    ) -> Result<MeshId, RendererError> {
        let (tex_idx, has_custom_tex) = self.resolve_texture_slot(texture_id)?;
        let (local_center, local_radius) = if mesh.radius > 0.0 {
            (Vec3::from(mesh.center), mesh.radius)
        } else {
            let s = calculate_bounding_sphere(&mesh.vertices);
            (s.center, s.radius)
        };
        let transform = *mesh.matrix.borrow();

        let mut backend = self.backend.borrow_mut();
        let normal_cols = compute_normal_matrix_cols(transform);
        let (slot_idx, generation, reused) = self.mesh_slots.alloc();
        let index_count =
            match backend.upsert_mesh_slot(slot_idx, !reused, &mesh, transform, normal_cols) {
                Ok(cnt) => cnt,
                Err(err) => {
                    let _ = self.mesh_slots.free_slot(slot_idx as u32, generation);
                    return Err(err);
                }
            };
        let info = MeshRenderInfo {
            first_index: 0,
            index_count,
            texture_index: tex_idx,
            material_index: None,
            alpha_mode: AlphaMode::Opaque,
            double_sided: false,
            material_diffuse: [
                material_diffuse[0],
                material_diffuse[1],
                material_diffuse[2],
                if has_custom_tex { 1.0 } else { 0.0 },
            ],
            alive: true,
            has_custom_buffers: true,
            lod_ranges: Vec::new(),
        };

        if reused {
            self.mesh_infos[slot_idx] = info;
            self.scene.meshes[slot_idx] = mesh;
        } else {
            self.mesh_infos.push(info);
            self.scene.meshes.push(mesh);
        }

        let name = self.scene.meshes[slot_idx].name.clone();
        let mut graph = self.scene_graph.borrow_mut();
        graph.add_mesh_node(name, slot_idx, local_center, local_radius, transform);
        self.cull_bvh.borrow_mut().mark_dirty();
        backend.set_scene_bounds(graph.compute_scene_bounds());
        backend.mark_shadow_dirty();

        Ok(MeshId {
            index: slot_idx as u32,
            generation,
        })
    }

    /// Replace an existing mesh's geometry/material/transform while keeping its `MeshId` stable.
    pub fn update_mesh(
        &mut self,
        id: MeshId,
        mesh: Mesh,
        texture_id: Option<TextureId>,
        material_diffuse: [f32; 3],
    ) -> Result<(), RendererError> {
        let slot_idx = self
            .mesh_slots
            .validate(id.index, id.generation)
            .ok_or_else(|| RendererError::VulkanError("stale or invalid MeshId".to_string()))?;
        let (tex_idx, has_custom_tex) = self.resolve_texture_slot(texture_id)?;
        let (local_center, local_radius) = if mesh.radius > 0.0 {
            (Vec3::from(mesh.center), mesh.radius)
        } else {
            let s = calculate_bounding_sphere(&mesh.vertices);
            (s.center, s.radius)
        };
        let transform = *mesh.matrix.borrow();

        let mut backend = self.backend.borrow_mut();
        let index_count = backend.upsert_mesh_slot(
            slot_idx,
            false,
            &mesh,
            transform,
            compute_normal_matrix_cols(transform),
        )?;

        self.mesh_infos[slot_idx] = MeshRenderInfo {
            first_index: 0,
            index_count,
            texture_index: tex_idx,
            material_index: None,
            alpha_mode: AlphaMode::Opaque,
            double_sided: false,
            material_diffuse: [
                material_diffuse[0],
                material_diffuse[1],
                material_diffuse[2],
                if has_custom_tex { 1.0 } else { 0.0 },
            ],
            alive: true,
            has_custom_buffers: true,
            lod_ranges: Vec::new(),
        };
        self.scene.meshes[slot_idx] = mesh;

        let mut graph = self.scene_graph.borrow_mut();
        let mut bvh = self.cull_bvh.borrow_mut();
        if let Some(sphere) =
            graph.update_mesh_node(slot_idx, local_center, local_radius, transform)
        {
            bvh.update_mesh_bounds(slot_idx, sphere);
        } else {
            bvh.mark_dirty();
        }
        backend.set_scene_bounds(graph.compute_scene_bounds());
        backend.mark_shadow_dirty();
        Ok(())
    }

    /// Update a live mesh's transform and incrementally refit `CullBvh` + scene bounds.
    pub fn set_mesh_transform(&mut self, id: MeshId, transform: Mat4) -> Result<(), RendererError> {
        let slot_idx = self
            .mesh_slots
            .validate(id.index, id.generation)
            .ok_or_else(|| RendererError::VulkanError("stale or invalid MeshId".to_string()))?;
        *self.scene.meshes[slot_idx].matrix.borrow_mut() = transform;
        let mut backend = self.backend.borrow_mut();
        backend.update_mesh_transform(slot_idx, transform, compute_normal_matrix_cols(transform));

        let mut graph = self.scene_graph.borrow_mut();
        let mut bvh = self.cull_bvh.borrow_mut();
        if let Some(sphere) = graph.sync_mesh_matrix(slot_idx, transform) {
            bvh.update_mesh_bounds(slot_idx, sphere);
        } else {
            bvh.mark_dirty();
        }
        backend.set_scene_bounds(graph.compute_scene_bounds());
        backend.mark_shadow_dirty();
        Ok(())
    }

    /// Remove a mesh from rendering, invalidating its `MeshId` and deferring GPU buffer cleanup.
    pub fn remove_mesh(&mut self, id: MeshId) -> Result<(), RendererError> {
        let slot_idx = self
            .mesh_slots
            .free_slot(id.index, id.generation)
            .ok_or_else(|| RendererError::VulkanError("stale or invalid MeshId".to_string()))?;
        let mut backend = self.backend.borrow_mut();
        backend.remove_mesh_slot(slot_idx);
        self.mesh_infos[slot_idx].alive = false;
        self.mesh_infos[slot_idx].index_count = 0;
        self.mesh_infos[slot_idx].has_custom_buffers = false;
        self.mesh_infos[slot_idx].lod_ranges.clear();
        self.scene.meshes[slot_idx].vertices.clear();
        self.scene.meshes[slot_idx].indices.clear();
        self.scene.meshes[slot_idx].lods.clear();

        let mut graph = self.scene_graph.borrow_mut();
        graph.remove_mesh_node(slot_idx);
        self.cull_bvh.borrow_mut().mark_dirty();
        backend.set_scene_bounds(graph.compute_scene_bounds());
        backend.mark_shadow_dirty();
        Ok(())
    }

    /// Assign per-instance model transforms to a live mesh so it draws via hardware instancing
    /// (`cmd_draw_indexed` with `instance_count = transforms.len()`). Passing an empty slice clears
    /// custom instances and reverts to a single identity draw.
    pub fn set_mesh_instances(
        &mut self,
        id: MeshId,
        transforms: &[Mat4],
    ) -> Result<(), RendererError> {
        let slot_idx = self
            .mesh_slots
            .validate(id.index, id.generation)
            .ok_or_else(|| RendererError::VulkanError("stale or invalid MeshId".to_string()))?;
        self.backend
            .borrow_mut()
            .set_mesh_instances(slot_idx, transforms)
    }

    /// Remove custom hardware instances from a mesh, reverting to a single draw.
    pub fn clear_mesh_instances(&mut self, id: MeshId) -> Result<(), RendererError> {
        self.set_mesh_instances(id, &[])
    }

    /// Return the active hardware instance count for a live mesh (`1` when non-instanced).
    pub fn mesh_instance_count(&self, id: MeshId) -> Option<usize> {
        let slot_idx = self.mesh_slots.validate(id.index, id.generation)?;
        Some(self.backend.borrow().mesh_instance_count(slot_idx))
    }

    /// Upload or replace per-vertex 4-bone skeletal skinning influences for a live mesh (`B-096`).
    /// Passing an empty slice clears skinning and reverts the mesh to the unskinned fast path.
    pub fn set_mesh_skin_influences(
        &mut self,
        id: MeshId,
        influences: &[crate::common::VertexSkinInfluence],
    ) -> Result<(), RendererError> {
        let slot_idx = self
            .mesh_slots
            .validate(id.index, id.generation)
            .ok_or_else(|| RendererError::VulkanError("stale or invalid MeshId".to_string()))?;
        self.backend
            .borrow_mut()
            .set_mesh_skin_influences(slot_idx, influences)
    }

    /// Clear skeletal skinning influences from a live mesh.
    pub fn clear_mesh_skin_influences(&mut self, id: MeshId) -> Result<(), RendererError> {
        self.set_mesh_skin_influences(id, &[])
    }

    /// Select which skin palette index (`0`, `1`, ...) a live skinned mesh reads from (`B-096`).
    pub fn set_mesh_skin_index(&mut self, id: MeshId, skin_index: usize) -> Result<(), RendererError> {
        let slot_idx = self
            .mesh_slots
            .validate(id.index, id.generation)
            .ok_or_else(|| RendererError::VulkanError("stale or invalid MeshId".to_string()))?;
        self.backend
            .borrow_mut()
            .set_mesh_skin_index(slot_idx, skin_index);
        Ok(())
    }

    /// Upload the joint matrix palette (`inverse(mesh_world) * joint_world * inverse_bind_matrix`)
    /// for `skin_index`. Fails if `matrices.len() > quick3d::common::MAX_SKIN_JOINTS`.
    pub fn set_skin_palette(
        &mut self,
        skin_index: usize,
        matrices: &[Mat4],
    ) -> Result<(), RendererError> {
        self.backend
            .borrow_mut()
            .set_skin_palette(skin_index, matrices)
    }

    /// Clear a skin palette slot (reverts meshes referencing it to unskinned fallback).
    pub fn clear_skin_palette(&mut self, skin_index: usize) -> Result<(), RendererError> {
        self.set_skin_palette(skin_index, &[])
    }

    /// Upload both the per-vertex skin influences and current animated palette for a glTF mesh
    /// from a [`crate::formats::GltfModel`] and evaluated [`SceneGraph`] (`B-064` / `B-096`).
    #[cfg(feature = "format-gltf")]
    pub fn upload_gltf_mesh_skin(
        &mut self,
        id: MeshId,
        model: &crate::formats::GltfModel,
        gltf_mesh_index: usize,
        graph: &SceneGraph,
    ) -> Result<(), RendererError> {
        let mesh_skin = model
            .mesh_skins
            .get(gltf_mesh_index)
            .and_then(|s| s.as_ref())
            .ok_or_else(|| {
                RendererError::VulkanError(format!(
                    "glTF mesh {gltf_mesh_index} has no skeletal skin data"
                ))
            })?;
        let palette = model
            .mesh_skin_palette(gltf_mesh_index, graph)
            .ok_or_else(|| {
                RendererError::VulkanError(format!(
                    "failed to evaluate skin palette for glTF mesh {gltf_mesh_index}"
                ))
            })?;
        let influences = mesh_skin.influences();
        self.set_mesh_skin_index(id, mesh_skin.skin_index)?;
        self.set_mesh_skin_influences(id, &influences)?;
        self.set_skin_palette(mesh_skin.skin_index, &palette)?;
        Ok(())
    }

    /// Upload or replace morph targets (blend shapes) for a live mesh (`B-158`).
    /// Passing an empty slice clears morph targets and disables morphing for the mesh.
    pub fn set_mesh_morph_targets(
        &mut self,
        id: MeshId,
        targets: &[crate::common::MorphTarget],
    ) -> Result<(), RendererError> {
        let slot_idx = self
            .mesh_slots
            .validate(id.index, id.generation)
            .ok_or_else(|| RendererError::VulkanError("stale or invalid MeshId".to_string()))?;
        self.backend
            .borrow_mut()
            .set_mesh_morph_targets(slot_idx, targets)
    }

    /// Clear morph targets from a live mesh (`B-158`).
    pub fn clear_mesh_morph_targets(&mut self, id: MeshId) -> Result<(), RendererError> {
        self.set_mesh_morph_targets(id, &[])
    }

    /// Update runtime morph target weights for a live mesh (`B-158`).
    pub fn set_morph_weights(&mut self, id: MeshId, weights: &[f32]) -> Result<(), RendererError> {
        let slot_idx = self
            .mesh_slots
            .validate(id.index, id.generation)
            .ok_or_else(|| RendererError::VulkanError("stale or invalid MeshId".to_string()))?;
        self.backend
            .borrow_mut()
            .set_morph_weights(slot_idx, weights)
    }

    /// Upload morph targets and default weights from a [`crate::formats::GltfModel`] mesh (`B-158`).
    #[cfg(feature = "format-gltf")]
    pub fn upload_gltf_mesh_morph_targets(
        &mut self,
        id: MeshId,
        model: &crate::formats::GltfModel,
        gltf_mesh_index: usize,
    ) -> Result<(), RendererError> {
        let targets = model.mesh_morph_targets(gltf_mesh_index);
        self.set_mesh_morph_targets(id, targets)?;
        let weights = model.mesh_morph_weights(gltf_mesh_index);
        if !weights.is_empty() {
            self.set_morph_weights(id, weights)?;
        }
        Ok(())
    }

    /// Render the scene using the provided `Shader`, `Camera`, and `Display`.
    pub fn render(
        &self,
        display: &Display,
        shader: &Shader,
        camera: &Camera,
    ) -> Result<(), RendererError> {
        let (width, height) = display.inner_size();
        self.render_with_extent(shader, camera, width, height)
    }

    /// Active adapter/device name reported by the GPU driver.
    pub fn adapter_name(&self) -> String {
        self.backend.borrow().adapter_name()
    }

    /// Snapshot of multi-frame rendering readiness (shadows, SSR, motion blur, Hi-Z).
    pub fn readiness_state(&self) -> RenderReadiness {
        self.backend.borrow().readiness_state()
    }

    /// Override frame delta time in seconds for deterministic captures (`None` uses wall clock).
    pub fn set_fixed_dt(&self, dt: Option<f32>) {
        self.backend.borrow_mut().set_fixed_dt(dt);
    }

    /// Reset temporal/history state so repeated canonical captures start identically.
    pub fn reset_temporal_state(&self) {
        self.backend.borrow_mut().reset_temporal_state();
    }

    /// Render according to `options.settle` and read back the settled frame as RGBA8.
    pub fn capture_frame(
        &self,
        shader: &Shader,
        camera: &Camera,
        options: &CaptureOptions,
    ) -> Result<(CapturedImage, RenderStats, u32), RendererError> {
        let (width, height) = self.backend.borrow().extent();
        let width = width.max(1);
        let height = height.max(1);

        let settle = &options.settle;
        let shadows_on = self.is_shadows_enabled();
        let reflections_on = self.is_reflections_enabled();
        let motion_blur_on = self.motion_blur_config().enabled;
        let hiz_on = self.is_hiz_culling_enabled();

        if settle.reset_temporal_state {
            self.backend.borrow_mut().reset_temporal_state();
        }
        if settle.fixed_dt.is_some() {
            self.backend.borrow_mut().set_fixed_dt(settle.fixed_dt);
        }

        let warmup = settle.warmup_frames.max(1);
        let mut max_frames = warmup.max(settle.max_history_frames);
        if let Some(ref cc) = settle.wait_for_content {
            max_frames = max_frames.max(cc.max_frames);
        }

        let mut prev_img: Option<CapturedImage> = None;
        let mut frames_rendered: u32 = 0;

        loop {
            frames_rendered += 1;
            let history_ready = !settle.wait_for_history
                || self
                    .backend
                    .borrow()
                    .readiness_state()
                    .is_ready(shadows_on, reflections_on, motion_blur_on, hiz_on);

            let want_readback = !settle.readback_only_on_last
                || settle.wait_for_content.is_some()
                || (frames_rendered >= warmup && history_ready)
                || frames_rendered >= max_frames;

            if !want_readback {
                let mut backend = self.backend.borrow_mut();
                let mut graph = self.scene_graph.borrow_mut();
                let mut bvh = self.cull_bvh.borrow_mut();
                let stats = backend.render_frame(
                    width,
                    height,
                    shader,
                    camera,
                    &self.scene,
                    &mut graph,
                    &mut bvh,
                    &self.mesh_infos,
                )?;
                *self.last_stats.borrow_mut() = stats;
                continue;
            }

            let (img, stats) = {
                let mut backend = self.backend.borrow_mut();
                let mut graph = self.scene_graph.borrow_mut();
                let mut bvh = self.cull_bvh.borrow_mut();
                backend.render_and_readback(
                    width,
                    height,
                    shader,
                    camera,
                    &self.scene,
                    &mut graph,
                    &mut bvh,
                    &self.mesh_infos,
                    options.readback_format,
                )?
            };
            *self.last_stats.borrow_mut() = stats.clone();

            let history_ready_after = !settle.wait_for_history
                || self
                    .backend
                    .borrow()
                    .readiness_state()
                    .is_ready(shadows_on, reflections_on, motion_blur_on, hiz_on);

            if frames_rendered >= warmup && history_ready_after {
                let content_ok = match settle.wait_for_content {
                    None => true,
                    Some(ref cc) => {
                        let non_clear = img.non_clear_ratio(cc.clear_color, cc.clear_tolerance);
                        let ratio_ok = non_clear >= cc.min_non_clear_ratio;
                        let delta_ok = match (cc.max_interframe_mean_diff, prev_img.as_ref()) {
                            (None, _) => true,
                            (Some(_), None) => false,
                            (Some(max_d), Some(prev)) => prev.mean_abs_diff(&img) <= max_d,
                        };
                        ratio_ok && delta_ok
                    }
                };
                if content_ok {
                    return Ok((img, stats, frames_rendered));
                }
            }

            if frames_rendered >= max_frames {
                if let Some(ref cc) = settle.wait_for_content {
                    let non_clear = img.non_clear_ratio(cc.clear_color, cc.clear_tolerance);
                    if non_clear < cc.min_non_clear_ratio {
                        return Err(RendererError::VulkanError(format!(
                            "capture settle timed out after {frames_rendered} frames: non_clear_ratio={non_clear:.4} < {:.4}",
                            cc.min_non_clear_ratio
                        )));
                    }
                }
                return Ok((img, stats, frames_rendered));
            }
            prev_img = Some(img);
        }
    }

    /// Capture a settled frame and save it as a PNG file.
    pub fn capture_png(
        &self,
        shader: &Shader,
        camera: &Camera,
        path: impl AsRef<std::path::Path>,
        options: &CaptureOptions,
    ) -> Result<(String, RenderStats, u32), RendererError> {
        let (img, stats, frames) = self.capture_frame(shader, camera, options)?;
        let sha = img.pixel_sha256();
        img.save_png(path)?;
        Ok((sha, stats, frames))
    }

    /// Capture multiple named shots sharing this renderer instance.
    pub fn capture_shots(
        &self,
        shader: &Shader,
        shots: &[ShotSpec],
    ) -> Result<Vec<ShotResult>, RendererError> {
        let mut results = Vec::with_capacity(shots.len());
        for shot in shots {
            let (img, stats, frames_rendered) =
                self.capture_frame(shader, &shot.camera, &shot.options)?;
            let pixel_sha256 = img.pixel_sha256();
            img.save_png(&shot.output_path)?;
            results.push(ShotResult {
                name: shot.name.clone(),
                output_path: shot.output_path.clone(),
                width: img.width,
                height: img.height,
                pixel_sha256,
                frames_rendered,
                stats,
            });
        }
        Ok(results)
    }

    /// Render the scene using an explicit physical pixel extent `(width, height)`,
    /// suitable for external GUI event loops embedding `Renderer`.
    pub fn render_with_extent(
        &self,
        shader: &Shader,
        camera: &Camera,
        width: u32,
        height: u32,
    ) -> Result<(), RendererError> {
        let mut backend = self.backend.borrow_mut();
        let mut graph = self.scene_graph.borrow_mut();
        let mut bvh = self.cull_bvh.borrow_mut();
        let stats = backend.render_frame(
            width,
            height,
            shader,
            camera,
            &self.scene,
            &mut graph,
            &mut bvh,
            &self.mesh_infos,
        )?;
        *self.last_stats.borrow_mut() = stats;
        Ok(())
    }
}
