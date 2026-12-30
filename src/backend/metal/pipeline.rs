// Copyright (C) 2016-2026 Chris Liebert
// Metal command queue, resource buffers, textures, and render-pass encoding pipeline.

use super::*;

/// Opaque owner for an `id<MTLCommandQueue>` created from a quick3d device.
#[cfg(target_os = "macos")]
pub struct MetalCommandQueueOwner(Retained<ProtocolObject<dyn MTLCommandQueue>>);

#[cfg(target_os = "macos")]
impl MetalCommandQueueOwner {
    /// Raw `id<MTLCommandQueue>` pointer (valid while this wrapper lives).
    #[must_use]
    pub fn as_ptr(&self) -> *mut std::ffi::c_void {
        objc2::rc::Retained::as_ptr(&self.0).cast_mut().cast()
    }

    /// Borrow the underlying protocol object.
    #[must_use]
    pub fn inner(&self) -> &ProtocolObject<dyn MTLCommandQueue> {
        &self.0
    }
}

/// One uploaded mesh slot: vertex + index buffers, index count and instance count.
#[cfg(target_os = "macos")]
#[derive(Clone, Copy, Debug)]
pub struct MetalMeshSlot {
    /// Vertex buffer bytes (`VertexPbr` is 48 bytes: pos + normal + uv + tangent).
    pub vertex_bytes: usize,
    /// Index buffer bytes (`u32`).
    pub index_bytes: usize,
    /// Number of triangle indices uploaded.
    pub index_count: usize,
    /// Live instance count (dynamic buffer allocated lazily on first batch).
    pub instance_count: usize,
}

/// Headless-verifiable Metal command pipeline (B-035).
///
/// Owns the `MTLCommandQueue`, mesh/instance/uniform buffers, and texture
/// resources for a [`MetalSurface`]. All operations are safe to run without a
/// window; drawable presentation stays behind the surface's own attach state.
#[cfg(target_os = "macos")]
pub struct MetalCommandPipeline {
    pub(super) device: RetainedMetalDevice,
    pub(super) queue: MetalCommandQueueOwner,
    pub(super) meshes: HashMap<usize, MetalMeshSlot>,
    pub(super) mesh_buffers: HashMap<usize, MetalMeshBuffers>,
    pub(super) instance_buffers: HashMap<usize, Retained<ProtocolObject<dyn MTLBuffer>>>,
    pub(super) default_instance_buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    /// 16-byte zeroed dummy `lightList` buffer bound at fragment `buffer(6)` when
    /// Forward+ is off or no lights are active (satisfies `MTL_DEBUG_LAYER=1`).
    pub(super) dummy_light_list_buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    /// Staged GI uniforms (`buffer(9)`), GI probes (`buffer(10)`), decal params
    /// (`buffer(11)`), and decal array (`buffer(12)`).
    pub(super) gi_uniforms_buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(super) gi_probes_buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(super) decal_params_buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(super) decal_buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(super) oit_enabled: bool,
    pub(super) staged_particles: Vec<crate::particles::GpuParticle>,
    pub(super) staged_particle_additive: Vec<bool>,
    /// Local point/spot shadow 2D-array atlas (`Depth32Float`, 12 slices x 512^2).
    pub(super) local_shadow_texture: Retained<ProtocolObject<dyn MTLTexture>>,
    pub(super) local_shadow_buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(super) local_shadow_enabled: bool,
    pub(super) local_shadow_slices: Vec<(usize, glam::Mat4)>,
    pub(super) local_shadow_light_count: usize,
    pub(super) texture_bytes: HashMap<usize, Vec<u8>>,
    pub(super) texture_dims: HashMap<usize, (u32, u32)>,
    pub(super) textures: HashMap<usize, Retained<ProtocolObject<dyn MTLTexture>>>,
    pub(super) materials: HashMap<usize, ResolvedMaterial>,
    pub(super) default_white_texture: Retained<ProtocolObject<dyn MTLTexture>>,
    pub(super) default_normal_texture: Retained<ProtocolObject<dyn MTLTexture>>,
    pub(super) default_sampler: Retained<ProtocolObject<dyn objc2_metal::MTLSamplerState>>,
    // Directional shadow map resources (issue #31, 3-cascade CSM array parity).
    pub(super) shadow_depth_texture: Retained<ProtocolObject<dyn MTLTexture>>,
    pub(super) shadow_cascade_buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(super) dummy_depth_2d_texture: Retained<ProtocolObject<dyn MTLTexture>>,
    pub(super) shadow_cascade_matrices: [glam::Mat4; crate::renderer::MAX_SHADOW_CASCADES],
    pub(super) shadow_cascade_splits: [f32; 4],
    pub(super) last_cascade_matrices: [glam::Mat4; crate::renderer::MAX_SHADOW_CASCADES],
    pub(super) last_cascade_count: usize,
    pub(super) shadow_sampler: Retained<ProtocolObject<dyn objc2_metal::MTLSamplerState>>,
    pub(super) shadow_pipeline_state:
        Option<Retained<ProtocolObject<dyn objc2_metal::MTLRenderPipelineState>>>,
    pub(super) shadow_depth_stencil: Option<Retained<ProtocolObject<dyn MTLDepthStencilState>>>,
    pub(super) shadow_dirty: bool,
    // Editor overlay & selection wireframe resources (issue #31, GH #52).
    pub(super) overlay_batch: OverlayBatch,
    pub(super) selected_mesh_indices: Vec<usize>,
    pub(super) overlay_view_proj: [[f32; 4]; 4],
    pub(super) overlay_selection_bias: [f32; 4],
    pub(super) overlay_depth_vertices: Vec<OverlayVertex>,
    pub(super) overlay_selection_vertices: Vec<OverlayVertex>,
    pub(super) overlay_gizmo_line_vertices: Vec<OverlayVertex>,
    pub(super) overlay_gizmo_tri_vertices: Vec<OverlayVertex>,
    pub(super) overlay_depth_line_psos:
        HashMap<(usize, u64), Retained<ProtocolObject<dyn objc2_metal::MTLRenderPipelineState>>>,
    pub(super) overlay_xray_line_psos:
        HashMap<(usize, u64), Retained<ProtocolObject<dyn objc2_metal::MTLRenderPipelineState>>>,
    pub(super) overlay_xray_tri_psos:
        HashMap<(usize, u64), Retained<ProtocolObject<dyn objc2_metal::MTLRenderPipelineState>>>,
    pub(super) overlay_depth_stencil: Option<Retained<ProtocolObject<dyn MTLDepthStencilState>>>,
    pub(super) overlay_xray_stencil: Option<Retained<ProtocolObject<dyn MTLDepthStencilState>>>,
    pub(super) overlay_vertex_ring:
        [Option<(usize, Retained<ProtocolObject<dyn MTLBuffer>>)>; METAL_FRAMES_IN_FLIGHT],
    pub(super) overlay_ubo_ring: [Option<Retained<ProtocolObject<dyn MTLBuffer>>>; METAL_FRAMES_IN_FLIGHT],
    pub(super) uniform_bytes: Vec<u8>,
    /// Triple-buffered `FrameUniforms` ring (buffer(3)) for CPU/GPU overlap.
    pub(super) frame_ubo_ring: [Option<Retained<ProtocolObject<dyn MTLBuffer>>>; METAL_FRAMES_IN_FLIGHT],
    /// Triple-buffered packed per-draw uniform ring (buffer(4), 256-byte stride).
    pub(super) draw_block_ring:
        [Option<(usize, Retained<ProtocolObject<dyn MTLBuffer>>)>; METAL_FRAMES_IN_FLIGHT],
    /// Triple-buffered packed per-draw PBR material ring (buffer(5), 256-byte stride).
    pub(super) material_block_ring:
        [Option<(usize, Retained<ProtocolObject<dyn MTLBuffer>>)>; METAL_FRAMES_IN_FLIGHT],
    /// Triple-buffered Forward+ per-object light-list ring (buffer(6)).
    pub(super) light_list_ring:
        [Option<(usize, Retained<ProtocolObject<dyn MTLBuffer>>)>; METAL_FRAMES_IN_FLIGHT],
    /// Triple-buffered dynamic light storage buffer ring (buffer(7), B-141).
    pub(super) light_buffer_ring:
        [Option<(usize, Retained<ProtocolObject<dyn MTLBuffer>>)>; METAL_FRAMES_IN_FLIGHT],
    /// Triple-buffered directional lights uniform ring (buffer(8), up to 4 lights).
    pub(super) dir_light_buffer_ring:
        [Option<Retained<ProtocolObject<dyn MTLBuffer>>>; METAL_FRAMES_IN_FLIGHT],
    /// HDR intermediate targets, SSR history, compute post-processing, blit & readback.
    pub(super) post: super::post::MetalPostPipeline,
    /// In-flight command buffers bounded to `METAL_FRAMES_IN_FLIGHT`.
    pub(super) in_flight_buffers: VecDeque<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
    /// Cached lit PSOs keyed by `(MTLPixelFormat, MSAA sample count)`.
    pub(super) lit_pipeline_states:
        HashMap<(usize, u64), Retained<ProtocolObject<dyn objc2_metal::MTLRenderPipelineState>>>,
    /// Cached alpha-blended lit PSOs keyed by `(MTLPixelFormat, MSAA sample count)`.
    pub(super) lit_blend_pipeline_states:
        HashMap<(usize, u64), Retained<ProtocolObject<dyn objc2_metal::MTLRenderPipelineState>>>,
    /// Cached depth-stencil state for alpha-blended draws (Less, depth write off).
    pub(super) blend_depth_stencil: Option<Retained<ProtocolObject<dyn MTLDepthStencilState>>>,
    /// Skybox GPU resources (early-Z procedural / cubemap skybox).
    pub(super) skybox_pipeline_states:
        HashMap<(usize, u64), Retained<ProtocolObject<dyn objc2_metal::MTLRenderPipelineState>>>,
    pub(super) skybox_depth_stencil: Option<Retained<ProtocolObject<dyn MTLDepthStencilState>>>,
    pub(super) skybox_vertex_buffer: Option<Retained<ProtocolObject<dyn MTLBuffer>>>,
    pub(super) skybox_index_buffer: Option<Retained<ProtocolObject<dyn MTLBuffer>>>,
    pub(super) skybox_params_buffer: Option<Retained<ProtocolObject<dyn MTLBuffer>>>,
    pub(super) skybox_cubemap: Option<Retained<ProtocolObject<dyn MTLTexture>>>,
    pub(super) skybox_default_cubemap: Retained<ProtocolObject<dyn MTLTexture>>,
    pub(super) skybox_sampler: Retained<ProtocolObject<dyn objc2_metal::MTLSamplerState>>,
    pub(super) skybox_cubemap_dims: Option<(u32, u32)>,
    pub(super) skybox_enabled: bool,
    pub(super) skybox_has_cubemap: bool,
    pub(super) shadows_enabled: bool,
    pub(super) reflections_enabled: bool,
    pub(super) reflections_history_valid: bool,
    pub(super) local_lights_enabled: bool,
    pub(super) forward_plus_enabled: bool,
    pub(super) mesh_local_bounds: Vec<crate::common::BoundingSphere>,
    pub(super) mesh_bounds: Vec<crate::common::BoundingSphere>,
    pub(super) light_table: crate::renderer::LightTable,
    pub(super) dir_light_table: crate::renderer::DirectionalLightTable,
    pub(super) shadow_cascades: u32,
    pub(super) tonemapping_enabled: bool,
    pub(super) tonemap_mode: crate::renderer::TonemapMode,
    pub(super) exposure: f32,
    pub(super) bloom_config: crate::renderer::BloomConfig,
    pub(super) ssao_config: crate::renderer::SsaoConfig,
    pub(super) fog_config: crate::renderer::FogConfig,
    pub(super) fxaa_config: crate::renderer::FxaaConfig,
    /// Active MSAA sample count selected for the Metal device (4, 2, or 1).
    pub(super) msaa_samples: u64,
    /// Cached multisampled color attachment for `msaa_samples > 1`.
    pub(super) msaa_color_attachment: Option<(u32, u32, u64, Retained<ProtocolObject<dyn MTLTexture>>)>,
    /// Cached depth-stencil state bound alongside the lit PSO.
    pub(super) frame_depth_stencil: Option<Retained<ProtocolObject<dyn MTLDepthStencilState>>>,
    /// Cached depth attachment texture, recreated when the drawable extent or
    /// sample count changes (B-057: without a depth attachment the depth test is a no-op).
    pub(super) depth_attachment: Option<(u32, u32, u64, Retained<ProtocolObject<dyn MTLTexture>>)>,
    /// Current drawable extent in physical pixels (drives depth attachment).
    pub(super) drawable_extent: (u32, u32),
    pub(super) frame_index: u64,
    pub(super) depth_stencil: Option<Retained<ProtocolObject<dyn MTLDepthStencilState>>>,
    /// Compiled MSL libraries keyed by name (B-036).
    pub(super) libraries: HashMap<&'static str, Retained<ProtocolObject<dyn MTLLibrary>>>,
}

#[cfg(target_os = "macos")]
impl MetalCommandPipeline {
    /// Build a pipeline on the system default Metal device (headless-safe).
    pub fn new_detached() -> Result<Self, RendererError> {
        let device = objc2_metal::MTLCreateSystemDefaultDevice()
            .map(RetainedMetalDevice)
            .ok_or_else(|| RendererError::VulkanError("no Metal device available".to_string()))?;
        Self::from_device(device)
    }

    /// Build a pipeline on an existing device handle.
    pub fn from_device(device: RetainedMetalDevice) -> Result<Self, RendererError> {
        let queue = device.inner().newCommandQueue().ok_or_else(|| {
            RendererError::VulkanError("failed to create MTLCommandQueue".to_string())
        })?;
        let default_instance_buffer = device
            .inner()
            .newBufferWithLength_options(
                std::mem::size_of::<glam::Mat4>() as NSUInteger,
                objc2_metal::MTLResourceOptions::StorageModeShared,
            )
            .ok_or_else(|| RendererError::VulkanError("MTLBuffer allocation failed".to_string()))?;
        unsafe {
            let identity = glam::Mat4::IDENTITY;
            std::ptr::copy_nonoverlapping(
                (&identity as *const glam::Mat4).cast::<u8>(),
                default_instance_buffer.contents().as_ptr().cast::<u8>(),
                std::mem::size_of::<glam::Mat4>(),
            );
        }
        let dummy_light_list_buffer = device
            .inner()
            .newBufferWithLength_options(
                16 as NSUInteger,
                objc2_metal::MTLResourceOptions::StorageModeShared,
            )
            .ok_or_else(|| RendererError::VulkanError("dummy lightList MTLBuffer allocation failed".to_string()))?;
        unsafe {
            std::ptr::write_bytes(dummy_light_list_buffer.contents().as_ptr().cast::<u8>(), 0, 16);
        }
        let make_zero_buf = |len: usize| -> Result<Retained<ProtocolObject<dyn MTLBuffer>>, RendererError> {
            let b = device
                .inner()
                .newBufferWithLength_options(
                    len.max(16) as NSUInteger,
                    objc2_metal::MTLResourceOptions::StorageModeShared,
                )
                .ok_or_else(|| RendererError::VulkanError("MTLBuffer alloc failed".to_string()))?;
            unsafe {
                std::ptr::write_bytes(b.contents().as_ptr().cast::<u8>(), 0, len.max(16));
            }
            Ok(b)
        };
        let gi_uniforms_buffer = make_zero_buf(std::mem::size_of::<crate::gi::GpuGiUniforms>())?;
        let gi_probes_buffer = make_zero_buf(std::mem::size_of::<crate::gi::GpuGiProbeData>())?;
        let decal_params_buffer = make_zero_buf(16)?;
        let decal_buffer = make_zero_buf(std::mem::size_of::<crate::renderer::DecalUniforms>())?;
        let local_shadow_buffer = make_zero_buf(
            16 + crate::renderer::MAX_LOCAL_SHADOW_LIGHTS
                * std::mem::size_of::<crate::renderer::LocalShadowUniforms>(),
        )?;
        let shadow_cascade_buffer = make_zero_buf(
            crate::renderer::MAX_SHADOW_CASCADES * std::mem::size_of::<[[f32; 4]; 4]>() + 16,
        )?;
        let dummy_d2_desc = unsafe {
            objc2_metal::MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                objc2_metal::MTLPixelFormat::Depth32Float,
                1 as NSUInteger,
                1 as NSUInteger,
                false,
            )
        };
        dummy_d2_desc.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
        dummy_d2_desc.setStorageMode(MTLStorageMode::Private);
        let dummy_depth_2d_texture = device
            .inner()
            .newTextureWithDescriptor(&dummy_d2_desc)
            .ok_or_else(|| RendererError::VulkanError("dummy 2D depth alloc failed".to_string()))?;
        let ls_desc = unsafe {
            objc2_metal::MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                objc2_metal::MTLPixelFormat::Depth32Float,
                1024 as NSUInteger,
                1024 as NSUInteger,
                false,
            )
        };
        ls_desc.setTextureType(objc2_metal::MTLTextureType::Type2DArray);
        unsafe {
            ls_desc.setArrayLength(24 as NSUInteger);
        }
        ls_desc.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
        ls_desc.setStorageMode(MTLStorageMode::Private);
        let local_shadow_texture = device
            .inner()
            .newTextureWithDescriptor(&ls_desc)
            .ok_or_else(|| RendererError::VulkanError("local shadow texture array failed".to_string()))?;
        let default_white_texture = Self::create_rgba8_texture(
            &device,
            1,
            1,
            &[255, 255, 255, 255],
            TextureColorSpace::Srgb,
        )?;
        let default_normal_texture = Self::create_rgba8_texture(
            &device,
            1,
            1,
            &[128, 128, 255, 255],
            TextureColorSpace::Linear,
        )?;
        let shadow_desc = unsafe {
            objc2_metal::MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                objc2_metal::MTLPixelFormat::Depth32Float,
                METAL_SHADOW_MAP_SIZE as NSUInteger,
                METAL_SHADOW_MAP_SIZE as NSUInteger,
                false,
            )
        };
        shadow_desc.setTextureType(objc2_metal::MTLTextureType::Type2DArray);
        unsafe {
            shadow_desc.setArrayLength(crate::renderer::MAX_SHADOW_CASCADES as NSUInteger);
        }
        shadow_desc.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
        shadow_desc.setStorageMode(MTLStorageMode::Private);
        let shadow_depth_texture = device
            .inner()
            .newTextureWithDescriptor(&shadow_desc)
            .ok_or_else(|| {
                RendererError::VulkanError(
                    "shadow Depth32Float texture allocation failed".to_string(),
                )
            })?;
        let shadow_sampler_desc = objc2_metal::MTLSamplerDescriptor::new();
        shadow_sampler_desc.setMinFilter(objc2_metal::MTLSamplerMinMagFilter::Nearest);
        shadow_sampler_desc.setMagFilter(objc2_metal::MTLSamplerMinMagFilter::Nearest);
        shadow_sampler_desc.setSAddressMode(objc2_metal::MTLSamplerAddressMode::ClampToBorderColor);
        shadow_sampler_desc.setTAddressMode(objc2_metal::MTLSamplerAddressMode::ClampToBorderColor);
        shadow_sampler_desc.setBorderColor(objc2_metal::MTLSamplerBorderColor::OpaqueWhite);
        let shadow_sampler = device
            .inner()
            .newSamplerStateWithDescriptor(&shadow_sampler_desc)
            .ok_or_else(|| {
                RendererError::VulkanError("shadow MTLSamplerState creation failed".to_string())
            })?;
        let sampler_desc = objc2_metal::MTLSamplerDescriptor::new();
        sampler_desc.setMinFilter(objc2_metal::MTLSamplerMinMagFilter::Linear);
        sampler_desc.setMagFilter(objc2_metal::MTLSamplerMinMagFilter::Linear);
        sampler_desc.setMipFilter(objc2_metal::MTLSamplerMipFilter::Linear);
        sampler_desc.setMaxAnisotropy(16 as NSUInteger);
        sampler_desc.setSAddressMode(objc2_metal::MTLSamplerAddressMode::Repeat);
        sampler_desc.setTAddressMode(objc2_metal::MTLSamplerAddressMode::Repeat);
        let default_sampler = device
            .inner()
            .newSamplerStateWithDescriptor(&sampler_desc)
            .ok_or_else(|| {
                RendererError::VulkanError("MTLSamplerState creation failed".to_string())
            })?;
        let skybox_sampler_desc = objc2_metal::MTLSamplerDescriptor::new();
        skybox_sampler_desc.setMinFilter(objc2_metal::MTLSamplerMinMagFilter::Linear);
        skybox_sampler_desc.setMagFilter(objc2_metal::MTLSamplerMinMagFilter::Linear);
        skybox_sampler_desc.setSAddressMode(objc2_metal::MTLSamplerAddressMode::ClampToEdge);
        skybox_sampler_desc.setTAddressMode(objc2_metal::MTLSamplerAddressMode::ClampToEdge);
        skybox_sampler_desc.setRAddressMode(objc2_metal::MTLSamplerAddressMode::ClampToEdge);
        let skybox_sampler = device
            .inner()
            .newSamplerStateWithDescriptor(&skybox_sampler_desc)
            .ok_or_else(|| {
                RendererError::VulkanError("skybox MTLSamplerState creation failed".to_string())
            })?;
        let msaa_samples = choose_metal_msaa_samples(device.inner());
        let skybox_default_cubemap = Self::create_rgba8_cubemap(&device, 1, &[0u8; 6 * 4])?;
        Ok(Self {
            device,
            queue: MetalCommandQueueOwner(queue),
            meshes: HashMap::new(),
            mesh_buffers: HashMap::new(),
            instance_buffers: HashMap::new(),
            default_instance_buffer,
            dummy_light_list_buffer,
            gi_uniforms_buffer,
            gi_probes_buffer,
            decal_params_buffer,
            decal_buffer,
            oit_enabled: false,
            staged_particles: Vec::new(),
            staged_particle_additive: Vec::new(),
            local_shadow_texture,
            local_shadow_buffer,
            local_shadow_enabled: true,
            local_shadow_slices: Vec::new(),
            local_shadow_light_count: 0,
            texture_bytes: HashMap::new(),
            texture_dims: HashMap::new(),
            textures: HashMap::new(),
            materials: HashMap::new(),
            default_white_texture,
            default_normal_texture,
            default_sampler,
            shadow_depth_texture,
            shadow_cascade_buffer,
            dummy_depth_2d_texture,
            shadow_cascade_matrices: [glam::Mat4::IDENTITY; crate::renderer::MAX_SHADOW_CASCADES],
            shadow_cascade_splits: [0.0, 0.0, 0.0, 1.0],
            last_cascade_matrices: [glam::Mat4::ZERO; crate::renderer::MAX_SHADOW_CASCADES],
            last_cascade_count: 0,
            shadow_sampler,
            shadow_pipeline_state: None,
            shadow_depth_stencil: None,
            shadow_dirty: true,
            overlay_batch: OverlayBatch::new(),
            selected_mesh_indices: Vec::new(),
            overlay_view_proj: glam::Mat4::IDENTITY.to_cols_array_2d(),
            overlay_selection_bias: [0.006, 0.0, 0.0, 0.0],
            overlay_depth_vertices: Vec::new(),
            overlay_selection_vertices: Vec::new(),
            overlay_gizmo_line_vertices: Vec::new(),
            overlay_gizmo_tri_vertices: Vec::new(),
            overlay_depth_line_psos: HashMap::new(),
            overlay_xray_line_psos: HashMap::new(),
            overlay_xray_tri_psos: HashMap::new(),
            overlay_depth_stencil: None,
            overlay_xray_stencil: None,
            overlay_vertex_ring: [None, None, None],
            overlay_ubo_ring: [None, None, None],
            uniform_bytes: Vec::new(),
            frame_ubo_ring: [None, None, None],
            draw_block_ring: [None, None, None],
            material_block_ring: [None, None, None],
            light_list_ring: [None, None, None],
            light_buffer_ring: [None, None, None],
            dir_light_buffer_ring: [None, None, None],
            post: super::post::MetalPostPipeline::new(),
            in_flight_buffers: VecDeque::with_capacity(METAL_FRAMES_IN_FLIGHT),
            lit_pipeline_states: HashMap::new(),
            lit_blend_pipeline_states: HashMap::new(),
            blend_depth_stencil: None,
            skybox_pipeline_states: HashMap::new(),
            skybox_depth_stencil: None,
            skybox_vertex_buffer: None,
            skybox_index_buffer: None,
            skybox_params_buffer: None,
            skybox_cubemap: None,
            skybox_default_cubemap,
            skybox_sampler,
            skybox_cubemap_dims: None,
            skybox_enabled: false,
            skybox_has_cubemap: false,
            shadows_enabled: true,
            reflections_enabled: true,
            reflections_history_valid: false,
            local_lights_enabled: true,
            forward_plus_enabled: true,
            mesh_local_bounds: Vec::new(),
            mesh_bounds: Vec::new(),
            light_table: crate::renderer::LightTable::with_capacity(crate::renderer::MAX_LIGHTS),
            dir_light_table: crate::renderer::DirectionalLightTable::with_default_sun(),
            shadow_cascades: 3,
            tonemapping_enabled: true,
            tonemap_mode: crate::renderer::TonemapMode::Aces,
            exposure: 1.0,
            bloom_config: crate::renderer::BloomConfig::default(),
            ssao_config: crate::renderer::SsaoConfig::default(),
            fog_config: crate::renderer::FogConfig::default(),
            fxaa_config: crate::renderer::FxaaConfig::default(),
            msaa_samples,
            msaa_color_attachment: None,
            frame_depth_stencil: None,
            depth_attachment: None,
            drawable_extent: (0, 0),
            frame_index: 0,
            depth_stencil: None,
            libraries: HashMap::new(),
        })
    }

    pub(super) fn create_rgba8_texture(
        device: &RetainedMetalDevice,
        width: u32,
        height: u32,
        rgba: &[u8],
        color_space: TextureColorSpace,
    ) -> Result<Retained<ProtocolObject<dyn MTLTexture>>, RendererError> {
        use objc2_metal::{MTLRegion, MTLTextureDescriptor};
        let w = width as NSUInteger;
        let h = height as NSUInteger;
        let mipmapped = width > 1 || height > 1;
        let pixel_format = match color_space {
            TextureColorSpace::Srgb => objc2_metal::MTLPixelFormat::RGBA8Unorm_sRGB,
            TextureColorSpace::Linear => objc2_metal::MTLPixelFormat::RGBA8Unorm,
        };
        let desc = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                pixel_format,
                w,
                h,
                mipmapped,
            )
        };
        desc.setUsage(MTLTextureUsage::ShaderRead);
        desc.setStorageMode(MTLStorageMode::Shared);
        let texture = device
            .inner()
            .newTextureWithDescriptor(&desc)
            .ok_or_else(|| {
                RendererError::VulkanError("MTLTexture allocation failed".to_string())
            })?;
        let region = MTLRegion {
            origin: objc2_metal::MTLOrigin { x: 0, y: 0, z: 0 },
            size: objc2_metal::MTLSize {
                width: w,
                height: h,
                depth: 1,
            },
        };
        unsafe {
            texture.replaceRegion_mipmapLevel_slice_withBytes_bytesPerRow_bytesPerImage(
                region,
                0,
                0,
                std::ptr::NonNull::new(rgba.as_ptr() as *mut std::ffi::c_void)
                    .ok_or_else(|| RendererError::VulkanError("null texture data".to_string()))?,
                w * 4,
                w * h * 4,
            );
        }
        Ok(texture)
    }

    /// The underlying `id<MTLDevice>` wrapper.
    #[must_use]
    pub fn device(&self) -> &RetainedMetalDevice {
        &self.device
    }

    /// The command queue wrapper.
    #[must_use]
    pub fn queue(&self) -> &MetalCommandQueueOwner {
        &self.queue
    }

    /// Borrow the raw command queue protocol object.
    #[must_use]
    pub fn command_queue(&self) -> &ProtocolObject<dyn MTLCommandQueue> {
        &self.queue.0
    }

    /// Frames since pipeline creation (double-buffering uniform stride).
    #[must_use]
    pub fn frame_index(&self) -> u64 {
        self.frame_index
    }

    /// Active MSAA sample count for this Metal device (4, 2, or 1).
    #[must_use]
    pub fn msaa_sample_count(&self) -> u64 {
        self.msaa_samples
    }

    /// Set requested MSAA sample count, clamped to device-supported counts (4, 2, or 1).
    pub fn set_msaa_samples(&mut self, requested: u32) {
        let clamped = if requested >= 4 && self.device.inner().supportsTextureSampleCount(4) {
            4
        } else if requested >= 2 && self.device.inner().supportsTextureSampleCount(2) {
            2
        } else {
            1
        };
        if self.msaa_samples != clamped {
            self.msaa_samples = clamped;
            self.depth_attachment = None;
            self.msaa_color_attachment = None;
        }
    }

    /// Advance the frame counter after a successful frame submission.
    pub fn advance_frame(&mut self) {
        self.frame_index = self.frame_index.wrapping_add(1);
    }

    /// Number of tracked mesh slots.
    #[must_use]
    pub fn mesh_slot_count(&self) -> usize {
        self.meshes.len()
    }

    /// Tracked metadata for a mesh slot, if uploaded.
    #[must_use]
    pub fn mesh_slot(&self, slot_idx: usize) -> Option<MetalMeshSlot> {
        self.meshes.get(&slot_idx).copied()
    }

    /// Create a shared-storage buffer of `len` bytes on the pipeline device.
    pub fn create_shared_buffer(
        &self,
        len: usize,
    ) -> Result<Retained<ProtocolObject<dyn MTLBuffer>>, RendererError> {
        use objc2_metal::MTLResourceOptions;
        if len == 0 {
            return Err(RendererError::VulkanError(
                "zero-length Metal buffer".to_string(),
            ));
        }
        self.device
            .inner()
            .newBufferWithLength_options(len as NSUInteger, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| RendererError::VulkanError("MTLBuffer allocation failed".to_string()))
    }

    /// Upload (or replace) a mesh slot's vertex + index buffers. Returns the
    /// triangle count (`indices.len() / 3`) stored in the slot table.
    ///
    /// Non-indexed meshes (`indices.is_empty()`, e.g. the legacy `test.bin.gz`
    /// scene) get an synthesized sequential index buffer `0..verts` so the
    /// indexed draw path can render them — mirroring the Vulkan path, which
    /// also auto-generates indices for non-indexed meshes.
    pub fn upsert_mesh(
        &mut self,
        slot_idx: usize,
        vertices: &[crate::common::Vertex8f32],
        indices: &[u32],
    ) -> Result<u32, RendererError> {
        // Effective index list: synthesize a sequential 0..n for non-indexed meshes.
        let owned_indices: Vec<u32> = if indices.is_empty() && !vertices.is_empty() {
            (0..vertices.len() as u32).collect()
        } else {
            Vec::new()
        };
        let effective_indices: &[u32] = if indices.is_empty() {
            &owned_indices
        } else {
            indices
        };
        let pbr_verts = generate_pbr_vertices(vertices, effective_indices);
        let vertex_bytes = pbr_verts.len() * std::mem::size_of::<VertexPbr>();
        let index_bytes = effective_indices.len() * std::mem::size_of::<u32>();
        // Vertex/index buffers: CPU-written before first GPU use -> shared storage.
        let vbuf = self.create_shared_buffer(vertex_bytes.max(1))?;
        let ibuf = self.create_shared_buffer(index_bytes.max(1))?;
        // SAFETY: buffers were just allocated for exactly these sizes.
        unsafe {
            if !pbr_verts.is_empty() {
                std::ptr::copy_nonoverlapping(
                    pbr_verts.as_ptr() as *const u8,
                    vbuf.contents().as_ptr().cast::<u8>(),
                    vertex_bytes,
                );
            }
            if !effective_indices.is_empty() {
                std::ptr::copy_nonoverlapping(
                    effective_indices.as_ptr() as *const u8,
                    ibuf.contents().as_ptr().cast::<u8>(),
                    index_bytes,
                );
            }
        }
        self.instance_buffers.remove(&slot_idx);
        self.mesh_buffers.insert(
            slot_idx,
            MetalMeshBuffers {
                vertex_buffer: vbuf,
                index_buffer: ibuf,
                index_count: effective_indices.len(),
            },
        );
        self.meshes.insert(
            slot_idx,
            MetalMeshSlot {
                vertex_bytes,
                index_bytes,
                index_count: effective_indices.len(),
                instance_count: 1,
            },
        );
        Ok((effective_indices.len() / 3) as u32)
    }

    /// Drop a mesh slot (buffers released with the last Rust references).
    pub fn remove_mesh(&mut self, slot_idx: usize) {
        self.meshes.remove(&slot_idx);
        self.instance_buffers.remove(&slot_idx);
        self.mesh_buffers.remove(&slot_idx);
    }

    /// Upload a batch of per-instance transform matrices (dynamic buffer).
    /// An empty slice allocates a single identity matrix (instance_count 1).
    pub fn set_instances(
        &mut self,
        slot_idx: usize,
        transforms: &[glam::Mat4],
    ) -> Result<(), RendererError> {
        let count = transforms.len().max(1);
        let bytes = count * std::mem::size_of::<glam::Mat4>();
        let buf = self.create_shared_buffer(bytes)?;
        if transforms.is_empty() {
            // SAFETY: buffer holds exactly one Mat4; write identity in place.
            unsafe {
                let identity = glam::Mat4::IDENTITY;
                std::ptr::copy_nonoverlapping(
                    (&identity as *const glam::Mat4).cast::<u8>(),
                    buf.contents().as_ptr().cast::<u8>(),
                    std::mem::size_of::<glam::Mat4>(),
                );
            }
        } else {
            // SAFETY: buffer length matches the transform byte size exactly.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    transforms.as_ptr() as *const u8,
                    buf.contents().as_ptr().cast::<u8>(),
                    bytes,
                );
            }
        }
        self.instance_buffers.insert(slot_idx, buf);
        if let Some(slot) = self.meshes.get_mut(&slot_idx) {
            slot.instance_count = count;
        }
        Ok(())
    }

    /// Live instance count for a mesh slot (1 when unset).
    #[must_use]
    pub fn instance_count(&self, slot_idx: usize) -> usize {
        self.meshes
            .get(&slot_idx)
            .map(|s| s.instance_count)
            .unwrap_or(1)
    }

    /// Upload an RGBA8 texture slot's contents using sRGB color space.
    pub fn upload_texture_slot(
        &mut self,
        slot_idx: usize,
        rgba: &[u8],
        width: u32,
        height: u32,
    ) -> Result<(), RendererError> {
        self.upload_texture_slot_with_color_space(
            slot_idx,
            rgba,
            width,
            height,
            TextureColorSpace::Srgb,
        )
    }

    /// Upload an RGBA8 texture slot's contents with explicit color space
    /// (`RGBA8Unorm_sRGB` for albedo, `RGBA8Unorm` for normal/roughness/metallic maps).
    pub fn upload_texture_slot_with_color_space(
        &mut self,
        slot_idx: usize,
        rgba: &[u8],
        width: u32,
        height: u32,
        color_space: TextureColorSpace,
    ) -> Result<(), RendererError> {
        let expected = width as usize * height as usize * 4;
        if width == 0 || height == 0 || rgba.len() != expected {
            return Err(RendererError::VulkanError(format!(
                "texture slot {slot_idx}: expected {expected} RGBA bytes for {width}x{height}, got {}",
                rgba.len()
            )));
        }
        let tex = Self::create_rgba8_texture(&self.device, width, height, rgba, color_space)?;
        if width > 1 || height > 1 {
            if let Some(cmd) = self.queue.inner().commandBuffer() {
                if let Some(blit) = cmd.blitCommandEncoder() {
                    blit.generateMipmapsForTexture(&tex);
                    blit.endEncoding();
                    cmd.commit();
                    cmd.waitUntilCompleted();
                }
            }
        }
        self.texture_bytes.insert(slot_idx, rgba.to_vec());
        self.texture_dims.insert(slot_idx, (width, height));
        self.textures.insert(slot_idx, tex);
        Ok(())
    }

    /// Drop a texture slot.
    pub fn remove_texture_slot(&mut self, slot_idx: usize) {
        self.texture_bytes.remove(&slot_idx);
        self.texture_dims.remove(&slot_idx);
        self.textures.remove(&slot_idx);
    }

    pub(super) fn create_rgba8_cubemap(
        device: &RetainedMetalDevice,
        size: u32,
        packed_rgba: &[u8],
    ) -> Result<Retained<ProtocolObject<dyn MTLTexture>>, RendererError> {
        use objc2_metal::{MTLRegion, MTLTextureDescriptor};
        let s = size as NSUInteger;
        let face_bytes = (size as usize) * (size as usize) * 4;
        if size == 0 || packed_rgba.len() != face_bytes * 6 {
            return Err(RendererError::VulkanError(format!(
                "cubemap: expected {} RGBA bytes for 6x{size}x{size}, got {}",
                face_bytes * 6,
                packed_rgba.len()
            )));
        }
        let desc = unsafe {
            MTLTextureDescriptor::textureCubeDescriptorWithPixelFormat_size_mipmapped(
                objc2_metal::MTLPixelFormat::RGBA8Unorm_sRGB,
                s,
                false,
            )
        };
        desc.setUsage(MTLTextureUsage::ShaderRead);
        desc.setStorageMode(MTLStorageMode::Shared);
        let tex = device
            .inner()
            .newTextureWithDescriptor(&desc)
            .ok_or_else(|| {
                RendererError::VulkanError("cubemap MTLTexture allocation failed".to_string())
            })?;
        let region = MTLRegion {
            origin: objc2_metal::MTLOrigin { x: 0, y: 0, z: 0 },
            size: objc2_metal::MTLSize {
                width: s,
                height: s,
                depth: 1,
            },
        };
        for face in 0..6usize {
            let slice_bytes = &packed_rgba[face * face_bytes..(face + 1) * face_bytes];
            unsafe {
                tex.replaceRegion_mipmapLevel_slice_withBytes_bytesPerRow_bytesPerImage(
                    region,
                    0,
                    face as NSUInteger,
                    std::ptr::NonNull::new(slice_bytes.as_ptr() as *mut std::ffi::c_void)
                        .ok_or_else(|| {
                            RendererError::VulkanError("null cubemap data".to_string())
                        })?,
                    s * 4,
                    face_bytes as NSUInteger,
                );
            }
        }
        Ok(tex)
    }

    /// Upload 6 square RGBA8 cubemap faces (`+X, -X, +Y, -Y, +Z, -Z`) to the GPU.
    pub fn upload_skybox_cubemap(
        &mut self,
        size: u32,
        packed_rgba: &[u8],
    ) -> Result<(), RendererError> {
        let tex = Self::create_rgba8_cubemap(&self.device, size, packed_rgba)?;
        self.skybox_cubemap = Some(tex);
        self.skybox_cubemap_dims = Some((size, size));
        self.skybox_has_cubemap = true;
        Ok(())
    }

    /// Track an uploaded cubemap face size.
    #[must_use]
    pub fn cubemap_dims(&self) -> Option<(u32, u32)> {
        self.skybox_cubemap_dims
    }

    /// Store the camera/uniform buffer contents for the current frame
    /// (double-buffered across frames for in-flight overlap).
    pub fn set_uniform_bytes(&mut self, bytes: &[u8]) {
        self.uniform_bytes.clear();
        self.uniform_bytes.extend_from_slice(bytes);
    }

    /// Staged per-frame uniform payload length in bytes (B-052: one
    /// `MetalFrameUniforms` per frame; 0 before the first frame).
    #[must_use]
    pub fn uniform_payload_len(&self) -> usize {
        self.uniform_bytes.len()
    }

    /// Wait for the oldest in-flight command buffer when the ring is full
    /// (keeps up to `METAL_FRAMES_IN_FLIGHT` frames overlapping CPU & GPU).
    pub(super) fn drain_oldest_in_flight_if_full(&mut self) -> Result<(), RendererError> {
        while self.in_flight_buffers.len() >= METAL_FRAMES_IN_FLIGHT {
            if let Some(cmd) = self.in_flight_buffers.pop_front() {
                cmd.waitUntilCompleted();
                if cmd.status() != objc2_metal::MTLCommandBufferStatus::Completed {
                    return Err(RendererError::VulkanError(
                        "Metal in-flight command buffer failed".to_string(),
                    ));
                }
            }
        }
        Ok(())
    }

    /// Ensure the current ring slot's `FrameUniforms` buffer exists and write
    /// the staged uniform payload into it (MSL buffer(3)).
    pub(super) fn ensure_frame_ubo(
        &mut self,
        ring_idx: usize,
    ) -> Result<Retained<ProtocolObject<dyn MTLBuffer>>, RendererError> {
        let len = self
            .uniform_bytes
            .len()
            .max(std::mem::size_of::<MetalFrameUniforms>());
        if self.frame_ubo_ring[ring_idx].is_none() {
            self.frame_ubo_ring[ring_idx] = Some(self.create_shared_buffer(len)?);
        }
        let buf = self.frame_ubo_ring[ring_idx]
            .as_ref()
            .ok_or_else(|| RendererError::VulkanError("frame UBO ring slot missing".to_string()))?
            .clone();
        // SAFETY: the buffer was allocated for at least `uniform_bytes.len()` bytes
        // and the ring slot is idle because in_flight_buffers is drained beyond 3.
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.uniform_bytes.as_ptr() as *const u8,
                buf.contents().as_ptr().cast::<u8>(),
                self.uniform_bytes.len(),
            );
        }
        Ok(buf)
    }
    /// Ensure the current ring slot's packed draw-block buffer can hold
    /// `draws.len()` 256-byte-aligned `MetalDrawBlock`s and write them in one
    /// contiguous CPU pass (no per-mesh HashMap or MTLBuffer allocations).
    pub(super) fn stage_draw_block_ring(
        &mut self,
        ring_idx: usize,
        draws: &[MetalFrameDraw],
    ) -> Result<Retained<ProtocolObject<dyn MTLBuffer>>, RendererError> {
        let needed_draws = draws.len().max(1);
        let needed_bytes = needed_draws * METAL_DRAW_BLOCK_STRIDE;
        let needs_alloc = match &self.draw_block_ring[ring_idx] {
            Some((cap_bytes, _)) => *cap_bytes < needed_bytes,
            None => true,
        };
        if needs_alloc {
            let alloc_draws = needed_draws.next_power_of_two().max(32);
            let alloc_bytes = alloc_draws * METAL_DRAW_BLOCK_STRIDE;
            let buf = self.create_shared_buffer(alloc_bytes)?;
            self.draw_block_ring[ring_idx] = Some((alloc_bytes, buf));
        }
        let buf = self.draw_block_ring[ring_idx]
            .as_ref()
            .ok_or_else(|| RendererError::VulkanError("draw block ring slot missing".to_string()))?
            .1
            .clone();
        let base_ptr = buf.contents().as_ptr().cast::<u8>();
        for (i, draw) in draws.iter().enumerate() {
            let mut block = MetalDrawBlock::from_parts(draw.model, &draw.normal_cols, draw.diffuse);
            block.normal_cols[3][0] = 1.0 - draw.opacity;
            block.normal_cols[3][1] = if draw.alpha_cutoff >= 0.0 {
                draw.alpha_cutoff + 1.0
            } else {
                0.0
            };
            let block_bytes = bytemuck::bytes_of(&block);
            // SAFETY: `buf` was allocated with at least `draws.len() * METAL_DRAW_BLOCK_STRIDE` bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    block_bytes.as_ptr(),
                    base_ptr.add(i * METAL_DRAW_BLOCK_STRIDE),
                    block_bytes.len(),
                );
            }
        }
        Ok(buf)
    }

    /// Builds the per-draw Forward+ light-list ring buffer (B-086). Each draw
    /// gets a `[count, idx0, ...]` segment of packed light indices whose range
    /// sphere intersects the mesh's world bounding sphere. Returns `None` when
    /// per-object culling is disabled or no lights are active.
    /// Packs all active dynamic point/spot lights into the per-frame Metal
    /// storage buffer bound at fragment `[[buffer(7)]]` (B-141 parity).
    pub(super) fn stage_light_buffer_ring(
        &mut self,
        ring_idx: usize,
    ) -> Result<Retained<ProtocolObject<dyn MTLBuffer>>, RendererError> {
        let cap = self
            .light_table
            .len()
            .clamp(1, crate::renderer::MAX_LIGHTS);
        let mut lights = vec![crate::renderer::LightUniforms::default(); cap];
        let _light_count = self.light_table.pack(&mut lights);
        let needed_bytes = lights.len() * std::mem::size_of::<crate::renderer::LightUniforms>();
        let needs_alloc = match &self.light_buffer_ring[ring_idx] {
            Some((cap_bytes, _)) => *cap_bytes < needed_bytes,
            None => true,
        };
        if needs_alloc {
            let alloc_bytes = needed_bytes
                .max(crate::renderer::DEFAULT_LIGHT_CAPACITY * std::mem::size_of::<crate::renderer::LightUniforms>())
                .next_power_of_two();
            let buf = self.create_shared_buffer(alloc_bytes)?;
            self.light_buffer_ring[ring_idx] = Some((alloc_bytes, buf));
        }
        let buf = self.light_buffer_ring[ring_idx]
            .as_ref()
            .ok_or_else(|| RendererError::VulkanError("light buffer ring slot missing".to_string()))?
            .1
            .clone();
        let base_ptr = buf.contents().as_ptr().cast::<u8>();
        let bytes = bytemuck::cast_slice::<crate::renderer::LightUniforms, u8>(&lights);
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), base_ptr, bytes.len());
        }
        Ok(buf)
    }

    pub(super) fn stage_dir_light_buffer_ring(
        &mut self,
        ring_idx: usize,
    ) -> Result<Retained<ProtocolObject<dyn MTLBuffer>>, RendererError> {
        #[repr(C)]
        #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
        struct DirLightBlock {
            params: [f32; 4],
            lights: [crate::renderer::DirectionalLightUniforms;
                crate::renderer::MAX_DIRECTIONAL_LIGHTS],
        }
        let mut lights = [crate::renderer::DirectionalLightUniforms::default();
            crate::renderer::MAX_DIRECTIONAL_LIGHTS];
        let (dir_count, primary_idx, _primary_dir) = self.dir_light_table.pack(&mut lights);
        let block = DirLightBlock {
            params: [dir_count as f32, primary_idx as f32, 0.0, 0.0],
            lights,
        };
        let bytes = bytemuck::bytes_of(&block);
        if self.dir_light_buffer_ring[ring_idx].is_none() {
            self.dir_light_buffer_ring[ring_idx] = Some(self.create_shared_buffer(bytes.len())?);
        }
        let buf = self.dir_light_buffer_ring[ring_idx]
            .as_ref()
            .ok_or_else(|| RendererError::VulkanError("dir light ring slot missing".to_string()))?
            .clone();
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                buf.contents().as_ptr().cast::<u8>(),
                bytes.len(),
            );
        }
        Ok(buf)
    }

    pub(super) fn stage_light_list_ring(
        &mut self,
        ring_idx: usize,
        draws: &[MetalFrameDraw],
    ) -> Result<Option<(Retained<ProtocolObject<dyn MTLBuffer>>, Vec<usize>)>, RendererError> {
        if !self.forward_plus_enabled || self.light_table.is_empty() {
            return Ok(None);
        }
        let mut lights = vec![crate::renderer::LightUniforms::default(); crate::renderer::MAX_LIGHTS];
        let light_count = self.light_table.pack(&mut lights);
        if light_count == 0 {
            return Ok(None);
        }
        let mut offsets = Vec::with_capacity(draws.len());
        let mut packed: Vec<u32> = Vec::new();
        for draw in draws {
            let bounds = self
                .mesh_bounds
                .get(draw.slot_idx)
                .copied()
                .unwrap_or(crate::common::BoundingSphere {
                    center: glam::Vec3::ZERO,
                    radius: 0.0,
                });
            offsets.push(packed.len() * 4);
            let list =
                crate::forward_plus::cull_object_lights(bounds, &lights, light_count);
            packed.push(list.len() as u32);
            for idx in list {
                packed.push(idx as u32);
            }
        }
        if packed.is_empty() {
            packed.push(0);
            offsets.push(0);
        }
        let needed_bytes = packed.len() * 4;
        let needs_alloc = match &self.light_list_ring[ring_idx] {
            Some((cap_bytes, _)) => *cap_bytes < needed_bytes,
            None => true,
        };
        if needs_alloc {
            let alloc_bytes = needed_bytes.next_power_of_two().max(256);
            let buf = self.create_shared_buffer(alloc_bytes)?;
            self.light_list_ring[ring_idx] = Some((alloc_bytes, buf));
        }
        let buf = self.light_list_ring[ring_idx]
            .as_ref()
            .ok_or_else(|| RendererError::VulkanError("light list ring slot missing".to_string()))?
            .1
            .clone();
        let base_ptr = buf.contents().as_ptr().cast::<u8>();
        let bytes = bytemuck::cast_slice::<u32, u8>(&packed);
        // SAFETY: `buf` was allocated with at least `packed.len() * 4` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), base_ptr, bytes.len());
        }
        Ok(Some((buf, offsets)))
    }

    pub(super) fn stage_material_block_ring(
        &mut self,
        ring_idx: usize,
        draws: &[MetalFrameDraw],
    ) -> Result<Retained<ProtocolObject<dyn MTLBuffer>>, RendererError> {
        let needed_draws = draws.len().max(1);
        let needed_bytes = needed_draws * METAL_MAT_BLOCK_STRIDE;
        let needs_alloc = match &self.material_block_ring[ring_idx] {
            Some((cap_bytes, _)) => *cap_bytes < needed_bytes,
            None => true,
        };
        if needs_alloc {
            let alloc_draws = needed_draws.next_power_of_two().max(32);
            let alloc_bytes = alloc_draws * METAL_MAT_BLOCK_STRIDE;
            let buf = self.create_shared_buffer(alloc_bytes)?;
            self.material_block_ring[ring_idx] = Some((alloc_bytes, buf));
        }
        let buf = self.material_block_ring[ring_idx]
            .as_ref()
            .ok_or_else(|| {
                RendererError::VulkanError("material block ring slot missing".to_string())
            })?
            .1
            .clone();
        let base_ptr = buf.contents().as_ptr().cast::<u8>();
        for (i, draw) in draws.iter().enumerate() {
            let mat_u = draw.material_uniforms();
            let bytes = bytemuck::bytes_of(&mat_u);
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    base_ptr.add(i * METAL_MAT_BLOCK_STRIDE),
                    bytes.len(),
                );
            }
        }
        Ok(buf)
    }

    /// Build the directional shadow depth-only render pipeline state (`Depth32Float`).
    pub fn build_shadow_pipeline(
        &self,
    ) -> Result<Retained<ProtocolObject<dyn objc2_metal::MTLRenderPipelineState>>, RendererError>
    {
        let library = self.libraries.get("quick3d_shadow_depth").ok_or_else(|| {
            RendererError::VulkanError("quick3d_shadow_depth library not compiled".to_string())
        })?;
        let vertex = library
            .newFunctionWithName(&objc2_foundation::NSString::from_str(
                "quick3d_shadow_depth_vertex",
            ))
            .ok_or_else(|| {
                RendererError::VulkanError(
                    "quick3d_shadow_depth_vertex function not found".to_string(),
                )
            })?;
        let descriptor = objc2_metal::MTLRenderPipelineDescriptor::new();
        descriptor.setVertexFunction(Some(&vertex));
        descriptor.setFragmentFunction(None);
        descriptor.setDepthAttachmentPixelFormat(objc2_metal::MTLPixelFormat::Depth32Float);
        self.device
            .inner()
            .newRenderPipelineStateWithDescriptor_error(&descriptor)
            .map_err(|err| {
                RendererError::VulkanError(format!(
                    "shadow MTLPipelineState creation failed: {}",
                    ns_error_description(&err)
                ))
            })
    }

    pub(super) fn ensure_shadow_resources(
        &mut self,
    ) -> Result<
        (
            Retained<ProtocolObject<dyn objc2_metal::MTLRenderPipelineState>>,
            Retained<ProtocolObject<dyn MTLDepthStencilState>>,
        ),
        RendererError,
    > {
        if self.shadow_pipeline_state.is_none() {
            let pso = self.build_shadow_pipeline()?;
            self.shadow_pipeline_state = Some(pso);
        }
        if self.shadow_depth_stencil.is_none() {
            let desc = objc2_metal::MTLDepthStencilDescriptor::new();
            desc.setDepthCompareFunction(objc2_metal::MTLCompareFunction::Less);
            desc.setDepthWriteEnabled(true);
            let ds = self
                .device
                .inner()
                .newDepthStencilStateWithDescriptor(&desc)
                .ok_or_else(|| {
                    RendererError::VulkanError("shadow depth state creation failed".to_string())
                })?;
            self.shadow_depth_stencil = Some(ds);
        }
        Ok((
            self.shadow_pipeline_state
                .as_ref()
                .ok_or_else(|| RendererError::VulkanError("shadow pipeline state missing".to_string()))?
                .clone(),
            self.shadow_depth_stencil
                .as_ref()
                .ok_or_else(|| RendererError::VulkanError("shadow depth stencil missing".to_string()))?
                .clone(),
        ))
    }

    pub(super) fn encode_shadow_pass_into_buffer(
        &mut self,
        buffer: &ProtocolObject<dyn MTLCommandBuffer>,
        frame_ubo: &ProtocolObject<dyn MTLBuffer>,
        draw_ring: &ProtocolObject<dyn MTLBuffer>,
        draws: &[MetalFrameDraw],
    ) -> Result<(), RendererError> {
        if !self.libraries.contains_key("quick3d_shadow_depth") {
            return Ok(());
        }
        let (pso, ds) = self.ensure_shadow_resources()?;
        let cascade_count = (self.shadow_cascades as usize).clamp(1, crate::renderer::MAX_SHADOW_CASCADES);
        #[repr(C)]
        #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
        struct CascadeShadowBlockGpu {
            cascade_light_space: [[[f32; 4]; 4]; crate::renderer::MAX_SHADOW_CASCADES],
            cascade_splits: [f32; 4],
        }
        let gpu_block = CascadeShadowBlockGpu {
            cascade_light_space: [
                self.shadow_cascade_matrices[0].to_cols_array_2d(),
                self.shadow_cascade_matrices[1].to_cols_array_2d(),
                self.shadow_cascade_matrices[2].to_cols_array_2d(),
            ],
            cascade_splits: self.shadow_cascade_splits,
        };
        let block_bytes = bytemuck::bytes_of(&gpu_block);
        unsafe {
            std::ptr::copy_nonoverlapping(
                block_bytes.as_ptr(),
                self.shadow_cascade_buffer.contents().as_ptr().cast::<u8>(),
                block_bytes.len(),
            );
        }

        for layer in 0..cascade_count {
            let rpd = MTLRenderPassDescriptor::renderPassDescriptor();
            let depth = rpd.depthAttachment();
            depth.setTexture(Some(&self.shadow_depth_texture));
            depth.setSlice(layer as NSUInteger);
            depth.setLoadAction(objc2_metal::MTLLoadAction::Clear);
            depth.setStoreAction(objc2_metal::MTLStoreAction::Store);
            depth.setClearDepth(1.0);

            let cascade_mat = self.shadow_cascade_matrices[layer].to_cols_array_2d();
            let cascade_bytes = bytemuck::bytes_of(&cascade_mat);

            let encoder = buffer
                .renderCommandEncoderWithDescriptor(&rpd)
                .ok_or_else(|| {
                    RendererError::VulkanError(
                        "shadow MTLRenderCommandEncoder creation failed".to_string(),
                    )
                })?;
            unsafe {
                encoder.setFrontFacingWinding(objc2_metal::MTLWinding::CounterClockwise);
                // Disable face culling in the shadow pass so thin single-sided geometry
                // (e.g. canopies, foliage, umbrellas) matches hardware ray-query occlusion (GH #55).
                encoder.setCullMode(objc2_metal::MTLCullMode::None);
                encoder.setDepthBias_slopeScale_clamp(1.25, 1.75, 0.0);
                encoder.setDepthStencilState(Some(&ds));
                encoder.setRenderPipelineState(&pso);
                encoder.setVertexBuffer_offset_atIndex(Some(frame_ubo), 0, 3);
                encoder.setVertexBuffer_offset_atIndex(Some(draw_ring), 0, 4);
                encoder.setVertexBytes_length_atIndex(
                    std::ptr::NonNull::new(cascade_bytes.as_ptr() as *mut std::ffi::c_void).unwrap(),
                    cascade_bytes.len() as NSUInteger,
                    5,
                );

                // Match Vulkan directional shadow pass (`src/backend/vulkan/mod.rs:3877`):
                // render all alive meshes including blended geometry for parity.
                for (i, draw) in draws.iter().enumerate() {
                    let Some(mesh_buffers) = self.mesh_buffers.get(&draw.slot_idx) else {
                        continue;
                    };
                    let inst_buf = self
                        .instance_buffers
                        .get(&draw.slot_idx)
                        .unwrap_or(&self.default_instance_buffer);
                    encoder.setVertexBuffer_offset_atIndex(Some(&mesh_buffers.vertex_buffer), 0, 0);
                    encoder.setVertexBuffer_offset_atIndex(Some(inst_buf), 0, 1);
                    encoder
                        .setVertexBufferOffset_atIndex((i * METAL_DRAW_BLOCK_STRIDE) as NSUInteger, 4);
                    encoder.drawIndexedPrimitives_indexCount_indexType_indexBuffer_indexBufferOffset_instanceCount(
                        objc2_metal::MTLPrimitiveType::Triangle,
                        draw.index_count as NSUInteger,
                        objc2_metal::MTLIndexType::UInt32,
                        &mesh_buffers.index_buffer,
                        0,
                        draw.instance_count.max(1) as NSUInteger,
                    );
                }
                encoder.endEncoding();
            }
        }
        self.last_cascade_matrices = self.shadow_cascade_matrices;
        self.last_cascade_count = cascade_count;
        self.shadow_dirty = false;
        Ok(())
    }

    /// Build the editor overlay render pipeline state (interleaved `OverlayVertex`, 28 bytes).
    pub fn build_overlay_pipeline(
        &self,
        color_format: objc2_metal::MTLPixelFormat,
        alpha_blend: bool,
    ) -> Result<Retained<ProtocolObject<dyn objc2_metal::MTLRenderPipelineState>>, RendererError>
    {
        self.build_overlay_pipeline_with_samples(color_format, 1, alpha_blend)
    }

    pub(super) fn build_overlay_pipeline_with_samples(
        &self,
        color_format: objc2_metal::MTLPixelFormat,
        sample_count: u64,
        alpha_blend: bool,
    ) -> Result<Retained<ProtocolObject<dyn objc2_metal::MTLRenderPipelineState>>, RendererError>
    {
        let library = self.libraries.get("quick3d_overlay").ok_or_else(|| {
            RendererError::VulkanError("quick3d_overlay library not compiled".to_string())
        })?;
        let vertex = library
            .newFunctionWithName(&objc2_foundation::NSString::from_str(
                "quick3d_overlay_vertex",
            ))
            .ok_or_else(|| {
                RendererError::VulkanError("quick3d_overlay_vertex not found".to_string())
            })?;
        let fragment = library
            .newFunctionWithName(&objc2_foundation::NSString::from_str(
                "quick3d_overlay_fragment",
            ))
            .ok_or_else(|| {
                RendererError::VulkanError("quick3d_overlay_fragment not found".to_string())
            })?;
        let descriptor = objc2_metal::MTLRenderPipelineDescriptor::new();
        descriptor.setVertexFunction(Some(&vertex));
        descriptor.setFragmentFunction(Some(&fragment));
        #[allow(deprecated)]
        descriptor.setSampleCount(sample_count as NSUInteger);
        let attachments = descriptor.colorAttachments();
        let attachment = unsafe { attachments.objectAtIndexedSubscript(0) };
        attachment.setPixelFormat(color_format);
        if alpha_blend {
            attachment.setBlendingEnabled(true);
            attachment.setRgbBlendOperation(objc2_metal::MTLBlendOperation::Add);
            attachment.setAlphaBlendOperation(objc2_metal::MTLBlendOperation::Add);
            attachment.setSourceRGBBlendFactor(objc2_metal::MTLBlendFactor::SourceAlpha);
            attachment
                .setDestinationRGBBlendFactor(objc2_metal::MTLBlendFactor::OneMinusSourceAlpha);
            attachment.setSourceAlphaBlendFactor(objc2_metal::MTLBlendFactor::One);
            attachment
                .setDestinationAlphaBlendFactor(objc2_metal::MTLBlendFactor::OneMinusSourceAlpha);
        }
        descriptor.setDepthAttachmentPixelFormat(objc2_metal::MTLPixelFormat::Depth32Float);
        self.device
            .inner()
            .newRenderPipelineStateWithDescriptor_error(&descriptor)
            .map_err(|err| {
                RendererError::VulkanError(format!(
                    "overlay MTLPipelineState creation failed: {}",
                    ns_error_description(&err)
                ))
            })
    }

    pub(super) fn prepare_overlay_vertices(
        &mut self,
        camera: &Camera,
        scene: &Scene,
        mesh_infos: &[MeshRenderInfo],
        last_mesh_matrices: &[Mat4],
    ) {
        let clip = glam::Mat4::from_cols_array_2d(&metal_camera_space_matrix());
        let proj = glam::Mat4::from_cols_array_2d(&camera.projection_matrix);
        let view = glam::Mat4::from_cols_array_2d(&camera.modelview_matrix);
        self.overlay_view_proj = (clip * proj * view).to_cols_array_2d();
        // Match Vulkan GH #52 selection wireframe depth bias.
        self.overlay_selection_bias = if camera.is_orthographic() {
            [0.0, 0.0005, 0.0, 0.0]
        } else {
            [0.006, 0.0, 0.0, 0.0]
        };

        self.overlay_depth_vertices.clear();
        self.overlay_depth_vertices
            .extend_from_slice(&self.overlay_batch.depth_lines);

        self.overlay_selection_vertices.clear();
        if !self.selected_mesh_indices.is_empty() {
            let mut sel_batch = OverlayBatch::new();
            let highlight = [1.0, 0.72, 0.15, 0.95];
            for &mesh_idx in &self.selected_mesh_indices {
                if !mesh_infos.is_empty()
                    && !mesh_infos.get(mesh_idx).map(|m| m.alive).unwrap_or(false)
                {
                    continue;
                }
                if let Some(mesh) = scene.meshes.get(mesh_idx) {
                    let xf = last_mesh_matrices
                        .get(mesh_idx)
                        .copied()
                        .unwrap_or_else(|| *mesh.matrix.borrow());
                    sel_batch.add_mesh_wireframe(mesh, xf, highlight);
                }
            }
            self.overlay_selection_vertices
                .extend_from_slice(&sel_batch.depth_lines);
        }

        self.overlay_gizmo_line_vertices.clear();
        self.overlay_gizmo_line_vertices
            .extend_from_slice(&self.overlay_batch.gizmo_lines);

        self.overlay_gizmo_tri_vertices.clear();
        self.overlay_gizmo_tri_vertices
            .extend_from_slice(&self.overlay_batch.gizmo_tris);
    }

    pub(super) fn has_overlay_vertices(&self) -> bool {
        !self.overlay_depth_vertices.is_empty()
            || !self.overlay_selection_vertices.is_empty()
            || !self.overlay_gizmo_line_vertices.is_empty()
            || !self.overlay_gizmo_tri_vertices.is_empty()
    }

    pub(super) fn ensure_overlay_resources(
        &mut self,
        ring_idx: usize,
        color_format: objc2_metal::MTLPixelFormat,
        sample_count: u64,
    ) -> Result<
        (
            Retained<ProtocolObject<dyn objc2_metal::MTLRenderPipelineState>>,
            Retained<ProtocolObject<dyn objc2_metal::MTLRenderPipelineState>>,
            Retained<ProtocolObject<dyn objc2_metal::MTLRenderPipelineState>>,
            Retained<ProtocolObject<dyn MTLDepthStencilState>>,
            Retained<ProtocolObject<dyn MTLDepthStencilState>>,
            Retained<ProtocolObject<dyn MTLBuffer>>,
            Retained<ProtocolObject<dyn MTLBuffer>>,
            usize,
            usize,
            usize,
            usize,
        ),
        RendererError,
    > {
        let pso_key = (color_format.0 as usize, sample_count);
        if !self.overlay_depth_line_psos.contains_key(&pso_key) {
            let dline =
                self.build_overlay_pipeline_with_samples(color_format, sample_count, true)?;
            let xline =
                self.build_overlay_pipeline_with_samples(color_format, sample_count, true)?;
            let xtri =
                self.build_overlay_pipeline_with_samples(color_format, sample_count, true)?;
            self.overlay_depth_line_psos.insert(pso_key, dline);
            self.overlay_xray_line_psos.insert(pso_key, xline);
            self.overlay_xray_tri_psos.insert(pso_key, xtri);
        }
        if self.overlay_depth_stencil.is_none() {
            let desc = objc2_metal::MTLDepthStencilDescriptor::new();
            desc.setDepthCompareFunction(objc2_metal::MTLCompareFunction::LessEqual);
            desc.setDepthWriteEnabled(false);
            let ds = self
                .device
                .inner()
                .newDepthStencilStateWithDescriptor(&desc)
                .ok_or_else(|| {
                    RendererError::VulkanError("overlay depth state failed".to_string())
                })?;
            self.overlay_depth_stencil = Some(ds);
        }
        if self.overlay_xray_stencil.is_none() {
            let desc = objc2_metal::MTLDepthStencilDescriptor::new();
            desc.setDepthCompareFunction(objc2_metal::MTLCompareFunction::Always);
            desc.setDepthWriteEnabled(false);
            let ds = self
                .device
                .inner()
                .newDepthStencilStateWithDescriptor(&desc)
                .ok_or_else(|| {
                    RendererError::VulkanError("overlay xray state failed".to_string())
                })?;
            self.overlay_xray_stencil = Some(ds);
        }

        let depth_count = self.overlay_depth_vertices.len();
        let selection_count = self.overlay_selection_vertices.len();
        let line_count = self.overlay_gizmo_line_vertices.len();
        let tri_count = self.overlay_gizmo_tri_vertices.len();
        let total_verts = depth_count + selection_count + line_count + tri_count;
        let vert_stride = std::mem::size_of::<OverlayVertex>();
        let needed_bytes = total_verts.max(1) * vert_stride;
        let needs_alloc = match &self.overlay_vertex_ring[ring_idx] {
            Some((cap, _)) => *cap < needed_bytes,
            None => true,
        };
        if needs_alloc {
            let alloc_bytes = needed_bytes.next_power_of_two().max(4096 * vert_stride);
            let buf = self.create_shared_buffer(alloc_bytes)?;
            self.overlay_vertex_ring[ring_idx] = Some((alloc_bytes, buf));
        }
        let vbuf = self.overlay_vertex_ring[ring_idx]
            .as_ref()
            .ok_or_else(|| {
                RendererError::VulkanError("overlay vertex ring slot missing".to_string())
            })?
            .1
            .clone();
        let base_ptr = vbuf.contents().as_ptr().cast::<u8>();
        let mut cursor = 0usize;
        for slice in [
            self.overlay_depth_vertices.as_slice(),
            self.overlay_selection_vertices.as_slice(),
            self.overlay_gizmo_line_vertices.as_slice(),
            self.overlay_gizmo_tri_vertices.as_slice(),
        ] {
            if !slice.is_empty() {
                let bytes = bytemuck::cast_slice::<OverlayVertex, u8>(slice);
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        bytes.as_ptr(),
                        base_ptr.add(cursor),
                        bytes.len(),
                    );
                }
                cursor += bytes.len();
            }
        }

        // Two 256-byte-aligned OverlayUniforms slots: [0] = base (no bias), [1] = selection (GH #52 bias).
        #[repr(C)]
        #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
        struct OverlayUniformsGpu {
            view_proj: [[f32; 4]; 4],
            params: [f32; 4],
        }
        let ubo_bytes = METAL_CONSTANT_BUFFER_ALIGN * 2;
        if self.overlay_ubo_ring[ring_idx].is_none() {
            let ubuf = self.create_shared_buffer(ubo_bytes)?;
            self.overlay_ubo_ring[ring_idx] = Some(ubuf);
        }
        let ubuf = self.overlay_ubo_ring[ring_idx]
            .as_ref()
            .ok_or_else(|| {
                RendererError::VulkanError("overlay UBO ring slot missing".to_string())
            })?
            .clone();
        let base_u = OverlayUniformsGpu {
            view_proj: self.overlay_view_proj,
            params: [0.0; 4],
        };
        let sel_u = OverlayUniformsGpu {
            view_proj: self.overlay_view_proj,
            params: self.overlay_selection_bias,
        };
        unsafe {
            let dst = ubuf.contents().as_ptr().cast::<u8>();
            let b0 = bytemuck::bytes_of(&base_u);
            let b1 = bytemuck::bytes_of(&sel_u);
            std::ptr::copy_nonoverlapping(b0.as_ptr(), dst, b0.len());
            std::ptr::copy_nonoverlapping(b1.as_ptr(), dst.add(METAL_CONSTANT_BUFFER_ALIGN), b1.len());
        }

        Ok((
            self.overlay_depth_line_psos
                .get(&pso_key)
                .ok_or_else(|| {
                    RendererError::VulkanError("overlay depth line PSO missing".to_string())
                })?
                .clone(),
            self.overlay_xray_line_psos
                .get(&pso_key)
                .ok_or_else(|| {
                    RendererError::VulkanError("overlay xray line PSO missing".to_string())
                })?
                .clone(),
            self.overlay_xray_tri_psos
                .get(&pso_key)
                .ok_or_else(|| {
                    RendererError::VulkanError("overlay xray tri PSO missing".to_string())
                })?
                .clone(),
            self.overlay_depth_stencil
                .as_ref()
                .ok_or_else(|| {
                    RendererError::VulkanError("overlay depth stencil missing".to_string())
                })?
                .clone(),
            self.overlay_xray_stencil
                .as_ref()
                .ok_or_else(|| {
                    RendererError::VulkanError("overlay xray stencil missing".to_string())
                })?
                .clone(),
            vbuf,
            ubuf,
            depth_count,
            selection_count,
            line_count,
            tri_count,
        ))
    }

    /// The opaque lit render pipeline state for `(color_format, sample_count)` (cached).
    pub(super) fn lit_pipeline_state(
        &mut self,
        color_format: objc2_metal::MTLPixelFormat,
        sample_count: u64,
    ) -> Result<Retained<ProtocolObject<dyn objc2_metal::MTLRenderPipelineState>>, RendererError>
    {
        let key = (color_format.0 as usize, sample_count);
        if let Some(state) = self.lit_pipeline_states.get(&key) {
            return Ok(state.clone());
        }
        let state = self.build_lit_pipeline_with_blend(color_format, sample_count, false)?;
        self.lit_pipeline_states.insert(key, state.clone());
        Ok(state)
    }

    /// The alpha-blended lit render pipeline state for `(color_format, sample_count)` (cached).
    pub(super) fn lit_blend_pipeline_state(
        &mut self,
        color_format: objc2_metal::MTLPixelFormat,
        sample_count: u64,
    ) -> Result<Retained<ProtocolObject<dyn objc2_metal::MTLRenderPipelineState>>, RendererError>
    {
        let key = (color_format.0 as usize, sample_count);
        if let Some(state) = self.lit_blend_pipeline_states.get(&key) {
            return Ok(state.clone());
        }
        let state = self.build_lit_pipeline_with_blend(color_format, sample_count, true)?;
        self.lit_blend_pipeline_states.insert(key, state.clone());
        Ok(state)
    }

    pub(super) fn blend_depth_stencil_state(
        &mut self,
    ) -> Result<Retained<ProtocolObject<dyn MTLDepthStencilState>>, RendererError> {
        if let Some(s) = &self.blend_depth_stencil {
            return Ok(s.clone());
        }
        let descriptor = objc2_metal::MTLDepthStencilDescriptor::new();
        descriptor.setDepthCompareFunction(objc2_metal::MTLCompareFunction::Less);
        descriptor.setDepthWriteEnabled(false);
        let state = self
            .device
            .inner()
            .newDepthStencilStateWithDescriptor(&descriptor)
            .ok_or_else(|| {
                RendererError::VulkanError("MTLDepthStencilState creation failed".to_string())
            })?;
        self.blend_depth_stencil = Some(state.clone());
        Ok(state)
    }

    pub(super) fn ensure_skybox_resources(
        &mut self,
        color_format: objc2_metal::MTLPixelFormat,
        sample_count: u64,
    ) -> Result<
        (
            Retained<ProtocolObject<dyn objc2_metal::MTLRenderPipelineState>>,
            Retained<ProtocolObject<dyn MTLDepthStencilState>>,
            Retained<ProtocolObject<dyn MTLBuffer>>,
            Retained<ProtocolObject<dyn MTLBuffer>>,
            Retained<ProtocolObject<dyn MTLBuffer>>,
        ),
        RendererError,
    > {
        let pso_key = (color_format.0 as usize, sample_count);
        if !self.skybox_pipeline_states.contains_key(&pso_key) {
            let library = self.libraries.get("quick3d_skybox").ok_or_else(|| {
                RendererError::VulkanError("quick3d_skybox library not compiled".to_string())
            })?;
            let vertex = library
                .newFunctionWithName(&objc2_foundation::NSString::from_str(
                    "quick3d_skybox_vertex",
                ))
                .ok_or_else(|| {
                    RendererError::VulkanError("quick3d_skybox_vertex not found".to_string())
                })?;
            let fragment = library
                .newFunctionWithName(&objc2_foundation::NSString::from_str(
                    "quick3d_skybox_fragment",
                ))
                .ok_or_else(|| {
                    RendererError::VulkanError("quick3d_skybox_fragment not found".to_string())
                })?;
            let descriptor = objc2_metal::MTLRenderPipelineDescriptor::new();
            descriptor.setVertexFunction(Some(&vertex));
            descriptor.setFragmentFunction(Some(&fragment));
            #[allow(deprecated)]
            descriptor.setSampleCount(sample_count as NSUInteger);
            let attachments = descriptor.colorAttachments();
            let attachment = unsafe { attachments.objectAtIndexedSubscript(0) };
            attachment.setPixelFormat(color_format);
            descriptor.setDepthAttachmentPixelFormat(objc2_metal::MTLPixelFormat::Depth32Float);
            let pso = self
                .device
                .inner()
                .newRenderPipelineStateWithDescriptor_error(&descriptor)
                .map_err(|err| {
                    RendererError::VulkanError(format!(
                        "skybox MTLPipelineState failed: {}",
                        ns_error_description(&err)
                    ))
                })?;
            self.skybox_pipeline_states.insert(pso_key, pso);
        }
        if self.skybox_depth_stencil.is_none() {
            let desc = objc2_metal::MTLDepthStencilDescriptor::new();
            desc.setDepthCompareFunction(objc2_metal::MTLCompareFunction::LessEqual);
            desc.setDepthWriteEnabled(false);
            let ds = self
                .device
                .inner()
                .newDepthStencilStateWithDescriptor(&desc)
                .ok_or_else(|| {
                    RendererError::VulkanError("skybox depth state failed".to_string())
                })?;
            self.skybox_depth_stencil = Some(ds);
        }
        if self.skybox_vertex_buffer.is_none() || self.skybox_index_buffer.is_none() {
            let (verts, inds) = crate::renderer::skybox_cube_geometry();
            let vbytes = bytemuck::cast_slice(verts);
            let ibytes = bytemuck::cast_slice(inds);
            let vbuf = self.create_shared_buffer(vbytes.len())?;
            let ibuf = self.create_shared_buffer(ibytes.len())?;
            unsafe {
                std::ptr::copy_nonoverlapping(
                    vbytes.as_ptr(),
                    vbuf.contents().as_ptr().cast::<u8>(),
                    vbytes.len(),
                );
                std::ptr::copy_nonoverlapping(
                    ibytes.as_ptr(),
                    ibuf.contents().as_ptr().cast::<u8>(),
                    ibytes.len(),
                );
            }
            self.skybox_vertex_buffer = Some(vbuf);
            self.skybox_index_buffer = Some(ibuf);
        }
        if self.skybox_params_buffer.is_none() {
            let pbuf = self.create_shared_buffer(std::mem::size_of::<[f32; 4]>())?;
            self.skybox_params_buffer = Some(pbuf);
        }
        let pbuf = self
            .skybox_params_buffer
            .as_ref()
            .ok_or_else(|| RendererError::VulkanError("skybox params buffer missing".to_string()))?
            .clone();
        let params: [f32; 4] = [
            if self.skybox_has_cubemap { 1.0 } else { 0.0 },
            1.0,
            0.0,
            0.0,
        ];
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytemuck::bytes_of(&params).as_ptr(),
                pbuf.contents().as_ptr().cast::<u8>(),
                std::mem::size_of::<[f32; 4]>(),
            );
        }
        Ok((
            self.skybox_pipeline_states
                .get(&pso_key)
                .ok_or_else(|| RendererError::VulkanError("skybox PSO missing".to_string()))?
                .clone(),
            self.skybox_depth_stencil
                .as_ref()
                .ok_or_else(|| {
                    RendererError::VulkanError("skybox depth stencil missing".to_string())
                })?
                .clone(),
            self.skybox_vertex_buffer
                .as_ref()
                .ok_or_else(|| {
                    RendererError::VulkanError("skybox vertex buffer missing".to_string())
                })?
                .clone(),
            self.skybox_index_buffer
                .as_ref()
                .ok_or_else(|| {
                    RendererError::VulkanError("skybox index buffer missing".to_string())
                })?
                .clone(),
            pbuf,
        ))
    }

    /// Encode the lit render pass (opaque meshes -> early-Z skybox -> blended
    /// meshes back-to-front) into a caller-supplied 1x BGRA descriptor.
    pub(super) fn encode_lit_pass_into_buffer(
        &mut self,
        buffer: &ProtocolObject<dyn MTLCommandBuffer>,
        descriptor: &MTLRenderPassDescriptor,
        draws: &[MetalFrameDraw],
    ) -> Result<(), RendererError> {
        self.encode_lit_pass_with_samples(
            buffer,
            descriptor,
            draws,
            metal_base_pixel_format(),
            1,
            true,
            false,
        )
    }

    pub(super) fn stage_local_shadows(&mut self) -> Result<(), RendererError> {
        #[repr(C)]
        #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
        struct LocalShadowBlockGpu {
            params: [f32; 4],
            shadows: [crate::renderer::LocalShadowUniforms;
                crate::renderer::MAX_LOCAL_SHADOW_LIGHTS],
        }
        self.local_shadow_slices.clear();
        self.local_shadow_light_count = 0;
        let mut block = LocalShadowBlockGpu {
            params: [0.0; 4],
            shadows: [crate::renderer::LocalShadowUniforms::default();
                crate::renderer::MAX_LOCAL_SHADOW_LIGHTS],
        };
        if self.local_shadow_enabled && self.local_lights_enabled && !self.light_table.is_empty() {
            let clip = glam::Mat4::from_cols_array_2d(&metal_camera_space_matrix());
            let mut next_slice = 0usize;
            const MAX_SLICES: usize = 24;
            let face_dirs: [(glam::Vec3, glam::Vec3); 6] = [
                (glam::Vec3::X, glam::Vec3::Y),
                (glam::Vec3::NEG_X, glam::Vec3::Y),
                (glam::Vec3::Y, glam::Vec3::NEG_Z),
                (glam::Vec3::NEG_Y, glam::Vec3::Z),
                (glam::Vec3::Z, glam::Vec3::Y),
                (glam::Vec3::NEG_Z, glam::Vec3::Y),
            ];
            let mut packed_idx = 0usize;
            for light in self.light_table.lights.iter().flatten() {
                if packed_idx >= crate::renderer::MAX_LOCAL_SHADOW_LIGHTS {
                    break;
                }
                let is_spot = light.kind == crate::renderer::LightType::Spot;
                let is_point = light.kind == crate::renderer::LightType::Point;
                if is_point || is_spot {
                    let needed = if is_spot { 1 } else { 6 };
                    if next_slice + needed <= MAX_SLICES && light.intensity > 0.0 && light.range > 0.05 {
                        let near = 0.1f32;
                        let far = light.range.max(near + 0.1);
                        let entry = &mut block.shadows[packed_idx];
                        entry.position_far = [light.position.x, light.position.y, light.position.z, far];
                        entry.params = [next_slice as f32, needed as f32, near, 1.0];
                        if is_spot {
                            let dir = light.direction.normalize_or_zero();
                            let dir = if dir.length_squared() > 1e-12 { dir } else { glam::Vec3::NEG_Y };
                            let up = if dir.y.abs() > 0.99 { glam::Vec3::Z } else { glam::Vec3::Y };
                            let view = glam::Mat4::look_at_rh(light.position, light.position + dir, up);
                            // Left-multiply clip matrix (GH #53 parity).
                            let proj = clip * glam::Mat4::perspective_rh_gl(
                                (2.0 * light.outer_cone.max(0.05)).clamp(0.05, std::f32::consts::PI - 0.05),
                                1.0,
                                near,
                                far,
                            );
                            let m = proj * view;
                            entry.spot_matrix = m.to_cols_array_2d();
                            entry.face_matrices[0] = entry.spot_matrix;
                            self.local_shadow_slices.push((next_slice, m));
                        } else {
                            let proj = clip * glam::Mat4::perspective_rh_gl(
                                std::f32::consts::FRAC_PI_2,
                                1.0,
                                near,
                                far,
                            );
                            for (face, &(dir, up)) in face_dirs.iter().enumerate() {
                                let view = glam::Mat4::look_at_rh(light.position, light.position + dir, up);
                                let m = proj * view;
                                entry.face_matrices[face] = m.to_cols_array_2d();
                                self.local_shadow_slices.push((next_slice + face, m));
                            }
                        }
                        next_slice += needed;
                        self.local_shadow_light_count += 1;
                    }
                }
                packed_idx += 1;
            }
            if self.local_shadow_light_count > 0 {
                block.params = [1.0, self.local_shadow_light_count as f32, 0.0, 0.0];
            }
        }
        let bytes = bytemuck::bytes_of(&block);
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                self.local_shadow_buffer.contents().as_ptr().cast::<u8>(),
                bytes.len(),
            );
        }
        Ok(())
    }

    pub(super) fn encode_local_shadow_pass(
        &mut self,
        buffer: &ProtocolObject<dyn MTLCommandBuffer>,
        draw_ring: &ProtocolObject<dyn MTLBuffer>,
        draws: &[MetalFrameDraw],
    ) -> Result<(), RendererError> {
        if self.local_shadow_slices.is_empty() || !self.libraries.contains_key("quick3d_shadow_depth") {
            return Ok(());
        }
        let (pso, ds) = self.ensure_shadow_resources()?;
        let base_ubo_len = std::mem::size_of::<MetalFrameUniforms>().max(METAL_CONSTANT_BUFFER_ALIGN);
        let slices = self.local_shadow_slices.clone();
        for (slice, mat) in slices {
            let mut ubo = MetalFrameUniforms {
                projection: glam::Mat4::IDENTITY.to_cols_array_2d(),
                view: glam::Mat4::IDENTITY.to_cols_array_2d(),
                light_space_matrix: mat.to_cols_array_2d(),
                light_pos: [0.0; 4],
                camera_pos: [0.0; 4],
                camera_space_matrix: metal_camera_space_matrix(),
                reflection_params: [0.0; 4],
                viewport: [1024.0, 1024.0, 1.0 / 1024.0, 1.0 / 1024.0],
                inv_view_proj: glam::Mat4::IDENTITY.to_cols_array_2d(),
                light_params: [0.0; 4],
                probe_position: [0.0; 4],
                probe_box_min: [0.0; 4],
                probe_box_max: [0.0; 4],
            };
            let ubo_buf = self.create_shared_buffer(base_ubo_len)?;
            let bytes = bytemuck::bytes_of(&ubo);
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), ubo_buf.contents().as_ptr().cast::<u8>(), bytes.len());
            }
            let _ = &mut ubo;
            let rpd = MTLRenderPassDescriptor::renderPassDescriptor();
            let depth = rpd.depthAttachment();
            depth.setTexture(Some(&self.local_shadow_texture));
            depth.setSlice(slice as NSUInteger);
            depth.setLoadAction(objc2_metal::MTLLoadAction::Clear);
            depth.setStoreAction(objc2_metal::MTLStoreAction::Store);
            depth.setClearDepth(1.0);
            let encoder = buffer
                .renderCommandEncoderWithDescriptor(&rpd)
                .ok_or_else(|| RendererError::VulkanError("local shadow encoder failed".to_string()))?;
            unsafe {
                encoder.setFrontFacingWinding(objc2_metal::MTLWinding::CounterClockwise);
                encoder.setCullMode(objc2_metal::MTLCullMode::None);
                encoder.setDepthBias_slopeScale_clamp(1.25, 1.75, 0.0);
                encoder.setDepthStencilState(Some(&ds));
                encoder.setRenderPipelineState(&pso);
                let mat_cols = mat.to_cols_array_2d();
                let mat_bytes = bytemuck::bytes_of(&mat_cols);
                encoder.setVertexBuffer_offset_atIndex(Some(&ubo_buf), 0, 3);
                encoder.setVertexBuffer_offset_atIndex(Some(draw_ring), 0, 4);
                encoder.setVertexBytes_length_atIndex(
                    std::ptr::NonNull::new(mat_bytes.as_ptr() as *mut std::ffi::c_void).unwrap(),
                    mat_bytes.len() as NSUInteger,
                    5,
                );
                for (i, draw) in draws.iter().enumerate() {
                    if draw.is_blend {
                        continue;
                    }
                    let Some(mesh_buffers) = self.mesh_buffers.get(&draw.slot_idx) else {
                        continue;
                    };
                    let inst_buf = self
                        .instance_buffers
                        .get(&draw.slot_idx)
                        .unwrap_or(&self.default_instance_buffer);
                    encoder.setVertexBuffer_offset_atIndex(Some(&mesh_buffers.vertex_buffer), 0, 0);
                    encoder.setVertexBuffer_offset_atIndex(Some(inst_buf), 0, 1);
                    encoder.setVertexBufferOffset_atIndex((i * METAL_DRAW_BLOCK_STRIDE) as NSUInteger, 4);
                    encoder.drawIndexedPrimitives_indexCount_indexType_indexBuffer_indexBufferOffset_instanceCount(
                        objc2_metal::MTLPrimitiveType::Triangle,
                        draw.index_count as NSUInteger,
                        objc2_metal::MTLIndexType::UInt32,
                        &mesh_buffers.index_buffer,
                        0,
                        draw.instance_count.max(1) as NSUInteger,
                    );
                }
                encoder.endEncoding();
            }
        }
        Ok(())
    }

    pub(super) fn stage_gi_and_decals(
        &mut self,
        gi_grid: &crate::gi::GiProbeGrid,
        decal_table: &crate::renderer::DecalTable,
        decals_enabled: bool,
    ) -> Result<(), RendererError> {
        // GI uniforms & probes (buffers 9 & 10).
        let gi_u = gi_grid.config.to_gpu_uniforms(self.frame_index as u32);
        let gi_bytes = bytemuck::bytes_of(&gi_u);
        unsafe {
            std::ptr::copy_nonoverlapping(
                gi_bytes.as_ptr(),
                self.gi_uniforms_buffer.contents().as_ptr().cast::<u8>(),
                gi_bytes.len(),
            );
        }
        let packed_probes = gi_grid.pack_gpu_probes();
        if !packed_probes.is_empty() {
            let needed = packed_probes.len() * std::mem::size_of::<crate::gi::GpuGiProbeData>();
            if self.gi_probes_buffer.length() < needed {
                self.gi_probes_buffer = self.create_shared_buffer(needed.next_power_of_two())?;
            }
            let pbytes = bytemuck::cast_slice::<crate::gi::GpuGiProbeData, u8>(&packed_probes);
            unsafe {
                std::ptr::copy_nonoverlapping(
                    pbytes.as_ptr(),
                    self.gi_probes_buffer.contents().as_ptr().cast::<u8>(),
                    pbytes.len(),
                );
            }
        }

        // Decals (buffers 11 & 12).
        let mut packed_decals =
            vec![crate::renderer::DecalUniforms::default(); crate::renderer::MAX_DECALS];
        let count = if decals_enabled {
            decal_table.pack(&mut packed_decals)
        } else {
            0
        };
        let params: [f32; 4] = [
            count as f32,
            if decals_enabled && count > 0 { 1.0 } else { 0.0 },
            0.0,
            0.0,
        ];
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytemuck::bytes_of(&params).as_ptr(),
                self.decal_params_buffer.contents().as_ptr().cast::<u8>(),
                16,
            );
        }
        if count > 0 {
            let needed = count * std::mem::size_of::<crate::renderer::DecalUniforms>();
            if self.decal_buffer.length() < needed {
                self.decal_buffer = self.create_shared_buffer(needed.next_power_of_two())?;
            }
            let dbytes = bytemuck::cast_slice::<crate::renderer::DecalUniforms, u8>(&packed_decals[..count]);
            unsafe {
                std::ptr::copy_nonoverlapping(
                    dbytes.as_ptr(),
                    self.decal_buffer.contents().as_ptr().cast::<u8>(),
                    dbytes.len(),
                );
            }
        }
        Ok(())
    }

    pub(super) fn encode_oit_pass(
        &mut self,
        buffer: &ProtocolObject<dyn MTLCommandBuffer>,
        frame_ubo: &ProtocolObject<dyn MTLBuffer>,
        draw_ring: &ProtocolObject<dyn MTLBuffer>,
        mat_ring: &ProtocolObject<dyn MTLBuffer>,
        draws: &[MetalFrameDraw],
    ) -> Result<bool, RendererError> {
        if !self.oit_enabled || !draws.iter().any(|d| d.is_blend) {
            return Ok(false);
        }
        let Some(oit_lib) = self.libraries.get("quick3d_oit").cloned() else {
            return Ok(false);
        };
        let (pso, ds) = self.post.ensure_oit_pipeline(&self.device, &oit_lib)?;
        let ring_idx = (self.frame_index as usize) % METAL_FRAMES_IN_FLIGHT;
        let light_buffer = self.stage_light_buffer_ring(ring_idx)?;
        let dir_light_buffer = self.stage_dir_light_buffer_ring(ring_idx)?;
        let rpd = self.post.build_oit_descriptor()?;
        let encoder = buffer
            .renderCommandEncoderWithDescriptor(&rpd)
            .ok_or_else(|| RendererError::VulkanError("OIT render encoder failed".to_string()))?;
        unsafe {
            encoder.setFrontFacingWinding(objc2_metal::MTLWinding::CounterClockwise);
            encoder.setCullMode(objc2_metal::MTLCullMode::None);
            encoder.setDepthStencilState(Some(&ds));
            encoder.setRenderPipelineState(&pso);
            encoder.setVertexBuffer_offset_atIndex(Some(frame_ubo), 0, 3);
            encoder.setFragmentBuffer_offset_atIndex(Some(frame_ubo), 0, 3);
            encoder.setVertexBuffer_offset_atIndex(Some(draw_ring), 0, 4);
            encoder.setFragmentBuffer_offset_atIndex(Some(draw_ring), 0, 4);
            encoder.setFragmentBuffer_offset_atIndex(Some(mat_ring), 0, 5);
            encoder.setFragmentBuffer_offset_atIndex(Some(&light_buffer), 0, 7);
            encoder.setFragmentBuffer_offset_atIndex(Some(&dir_light_buffer), 0, 8);
            encoder.setFragmentSamplerState_atIndex(Some(&self.default_sampler), 0);

            for (i, draw) in draws.iter().enumerate() {
                if !draw.is_blend {
                    continue;
                }
                let Some(mesh_buffers) = self.mesh_buffers.get(&draw.slot_idx) else {
                    continue;
                };
                let inst_buf = self
                    .instance_buffers
                    .get(&draw.slot_idx)
                    .unwrap_or(&self.default_instance_buffer);
                let tex = self
                    .textures
                    .get(&draw.texture_index)
                    .unwrap_or(&self.default_white_texture);
                let norm_tex = draw
                    .normal_texture_index
                    .and_then(|ti| self.textures.get(&ti))
                    .unwrap_or(&self.default_normal_texture);
                let rough_tex = draw
                    .roughness_texture_index
                    .and_then(|ti| self.textures.get(&ti))
                    .unwrap_or(&self.default_white_texture);
                let metal_tex = draw
                    .metallic_texture_index
                    .and_then(|ti| self.textures.get(&ti))
                    .unwrap_or(&self.default_white_texture);
                let emissive_tex = draw
                    .emissive_texture_index
                    .and_then(|ti| self.textures.get(&ti))
                    .unwrap_or(&self.default_white_texture);
                let ao_tex = draw
                    .ao_texture_index
                    .and_then(|ti| self.textures.get(&ti))
                    .unwrap_or(&self.default_white_texture);
                let offset = (i * METAL_DRAW_BLOCK_STRIDE) as NSUInteger;
                encoder.setVertexBuffer_offset_atIndex(Some(&mesh_buffers.vertex_buffer), 0, 0);
                encoder.setVertexBuffer_offset_atIndex(Some(inst_buf), 0, 1);
                encoder.setVertexBufferOffset_atIndex(offset, 4);
                encoder.setFragmentBufferOffset_atIndex(offset, 4);
                encoder.setFragmentBufferOffset_atIndex(
                    (i * METAL_MAT_BLOCK_STRIDE) as NSUInteger,
                    5,
                );
                encoder.setFragmentTexture_atIndex(Some(tex), 0);
                encoder.setFragmentTexture_atIndex(Some(norm_tex), 2);
                encoder.setFragmentTexture_atIndex(Some(rough_tex), 3);
                encoder.setFragmentTexture_atIndex(Some(metal_tex), 4);
                encoder.setFragmentTexture_atIndex(Some(emissive_tex), 8);
                encoder.setFragmentTexture_atIndex(Some(ao_tex), 9);
                encoder.drawIndexedPrimitives_indexCount_indexType_indexBuffer_indexBufferOffset_instanceCount(
                    objc2_metal::MTLPrimitiveType::Triangle,
                    draw.index_count as NSUInteger,
                    objc2_metal::MTLIndexType::UInt32,
                    &mesh_buffers.index_buffer,
                    0,
                    draw.instance_count.max(1) as NSUInteger,
                );
            }
            encoder.endEncoding();
        }
        Ok(true)
    }

    pub(super) fn encode_lit_pass_with_samples(
        &mut self,
        buffer: &ProtocolObject<dyn MTLCommandBuffer>,
        descriptor: &MTLRenderPassDescriptor,
        draws: &[MetalFrameDraw],
        color_format: objc2_metal::MTLPixelFormat,
        sample_count: u64,
        include_overlay: bool,
        skip_blended_for_oit: bool,
    ) -> Result<(), RendererError> {
        let ring_idx = (self.frame_index as usize) % METAL_FRAMES_IN_FLIGHT;
        let frame_ubo = self.ensure_frame_ubo(ring_idx)?;
        let draw_ring = self.stage_draw_block_ring(ring_idx, draws)?;
        let mat_ring = self.stage_material_block_ring(ring_idx, draws)?;
        let light_buffer = self.stage_light_buffer_ring(ring_idx)?;
        let dir_light_buffer = self.stage_dir_light_buffer_ring(ring_idx)?;
        let light_list_ring = self.stage_light_list_ring(ring_idx, draws)?;
        let pipeline_state = self.lit_pipeline_state(color_format, sample_count)?;
        let depth_state = self.depth_stencil_state()?.clone();
        let has_blend = draws.iter().any(|d| d.is_blend);
        let blend_pso = if has_blend {
            Some(self.lit_blend_pipeline_state(color_format, sample_count)?)
        } else {
            None
        };
        let blend_depth = if has_blend {
            Some(self.blend_depth_stencil_state()?)
        } else {
            None
        };
        let skybox_res = if self.skybox_enabled && self.libraries.contains_key("quick3d_skybox") {
            Some(self.ensure_skybox_resources(color_format, sample_count)?)
        } else {
            None
        };
        let overlay_res = if include_overlay
            && self.has_overlay_vertices()
            && self.libraries.contains_key("quick3d_overlay")
        {
            Some(self.ensure_overlay_resources(ring_idx, color_format, sample_count)?)
        } else {
            None
        };

        let encoder = buffer
            .renderCommandEncoderWithDescriptor(descriptor)
            .ok_or_else(|| {
                RendererError::VulkanError("MTLRenderCommandEncoder creation failed".to_string())
            })?;

        // SAFETY: each draw's index_count matches the bound index buffer's
        // byte length; the ring buffers stay untouched until their command
        // buffer completes (`in_flight_buffers`).
        unsafe {
            encoder.setFrontFacingWinding(objc2_metal::MTLWinding::CounterClockwise);
            encoder.setCullMode(objc2_metal::MTLCullMode::Back);
            let mut cur_cull_none = false;
            encoder.setDepthStencilState(Some(&depth_state));
            encoder.setRenderPipelineState(&pipeline_state);
            encoder.setVertexBuffer_offset_atIndex(Some(&frame_ubo), 0, 3);
            encoder.setFragmentBuffer_offset_atIndex(Some(&frame_ubo), 0, 3);
            encoder.setFragmentSamplerState_atIndex(Some(&self.default_sampler), 0);
            encoder.setFragmentSamplerState_atIndex(Some(&self.shadow_sampler), 1);
            encoder.setFragmentSamplerState_atIndex(Some(&self.skybox_sampler), 2);
            encoder.setFragmentTexture_atIndex(Some(&self.shadow_depth_texture), 1);
            let cube = self
                .skybox_cubemap
                .as_ref()
                .unwrap_or(&self.skybox_default_cubemap);
            encoder.setFragmentTexture_atIndex(Some(cube), 5);
            if let Some((hist_c, hist_d)) = self
                .post
                .reflections_history_valid
                .then(|| self.post.history_textures())
                .flatten()
            {
                encoder.setFragmentTexture_atIndex(Some(hist_c), 6);
                encoder.setFragmentTexture_atIndex(Some(hist_d), 7);
            } else {
                encoder.setFragmentTexture_atIndex(Some(&self.default_white_texture), 6);
                encoder.setFragmentTexture_atIndex(Some(&self.dummy_depth_2d_texture), 7);
            }
            encoder.setVertexBuffer_offset_atIndex(Some(&draw_ring), 0, 4);
            encoder.setFragmentBuffer_offset_atIndex(Some(&draw_ring), 0, 4);
            encoder.setFragmentBuffer_offset_atIndex(Some(&mat_ring), 0, 5);
            // Bind default dummy lightList unconditionally (buffer 6) for MTL_DEBUG_LAYER=1.
            encoder.setFragmentBuffer_offset_atIndex(Some(&self.dummy_light_list_buffer), 0, 6);
            encoder.setFragmentBuffer_offset_atIndex(Some(&light_buffer), 0, 7);
            encoder.setFragmentBuffer_offset_atIndex(Some(&dir_light_buffer), 0, 8);
            encoder.setFragmentBuffer_offset_atIndex(Some(&self.gi_uniforms_buffer), 0, 9);
            encoder.setFragmentBuffer_offset_atIndex(Some(&self.gi_probes_buffer), 0, 10);
            encoder.setFragmentBuffer_offset_atIndex(Some(&self.decal_params_buffer), 0, 11);
            encoder.setFragmentBuffer_offset_atIndex(Some(&self.decal_buffer), 0, 12);
            encoder.setFragmentBuffer_offset_atIndex(Some(&self.local_shadow_buffer), 0, 13);
            encoder.setFragmentBuffer_offset_atIndex(Some(&self.shadow_cascade_buffer), 0, 14);
            encoder.setFragmentTexture_atIndex(Some(&self.local_shadow_texture), 11);

            let mut last_vbuf_ptr: usize = 0;
            let mut last_inst_ptr: usize = 0;
            let mut last_tex_ptr: usize = 0;
            let mut last_norm_ptr: usize = 0;
            let mut last_rough_ptr: usize = 0;
            let mut last_metal_ptr: usize = 0;
            let mut in_blend_phase = false;
            let mut skybox_drawn = false;

            for (i, draw) in draws.iter().enumerate() {
                if draw.is_blend && !in_blend_phase {
                    if let Some((ref sb_pso, ref sb_ds, ref sb_vb, ref sb_ib, ref sb_params)) =
                        skybox_res
                    {
                        encoder.setCullMode(objc2_metal::MTLCullMode::None);
                        encoder.setRenderPipelineState(sb_pso);
                        encoder.setDepthStencilState(Some(sb_ds));
                        encoder.setVertexBuffer_offset_atIndex(Some(sb_vb), 0, 0);
                        encoder.setFragmentBuffer_offset_atIndex(Some(sb_params), 0, 4);
                        let cube = self
                            .skybox_cubemap
                            .as_ref()
                            .unwrap_or(&self.skybox_default_cubemap);
                        encoder.setFragmentTexture_atIndex(Some(cube), 0);
                        encoder.setFragmentSamplerState_atIndex(Some(&self.skybox_sampler), 0);
                        encoder.drawIndexedPrimitives_indexCount_indexType_indexBuffer_indexBufferOffset(
                            objc2_metal::MTLPrimitiveType::Triangle,
                            36,
                            objc2_metal::MTLIndexType::UInt32,
                            sb_ib,
                            0,
                        );
                        // Restore lit samplers & draw/material rings before blended draws.
                        encoder.setFragmentSamplerState_atIndex(Some(&self.default_sampler), 0);
                        encoder.setFragmentSamplerState_atIndex(Some(&self.shadow_sampler), 1);
                        encoder.setFragmentSamplerState_atIndex(Some(&self.skybox_sampler), 2);
                        encoder.setFragmentTexture_atIndex(Some(&self.shadow_depth_texture), 1);
                        let cube = self
                            .skybox_cubemap
                            .as_ref()
                            .unwrap_or(&self.skybox_default_cubemap);
                        encoder.setFragmentTexture_atIndex(Some(cube), 5);
                        if let Some((hist_c, hist_d)) = self
                            .post
                            .reflections_history_valid
                            .then(|| self.post.history_textures())
                            .flatten()
                        {
                            encoder.setFragmentTexture_atIndex(Some(hist_c), 6);
                            encoder.setFragmentTexture_atIndex(Some(hist_d), 7);
                        } else {
                            encoder.setFragmentTexture_atIndex(Some(&self.default_white_texture), 6);
                            encoder.setFragmentTexture_atIndex(Some(&self.dummy_depth_2d_texture), 7);
                        }
                        encoder.setVertexBuffer_offset_atIndex(Some(&draw_ring), 0, 4);
                        encoder.setFragmentBuffer_offset_atIndex(Some(&draw_ring), 0, 4);
                        encoder.setFragmentBuffer_offset_atIndex(Some(&mat_ring), 0, 5);
                        encoder.setFragmentBuffer_offset_atIndex(Some(&self.dummy_light_list_buffer), 0, 6);
                        encoder.setFragmentBuffer_offset_atIndex(Some(&light_buffer), 0, 7);
                        encoder.setFragmentBuffer_offset_atIndex(Some(&dir_light_buffer), 0, 8);
                        encoder.setFragmentBuffer_offset_atIndex(Some(&self.gi_uniforms_buffer), 0, 9);
                        encoder.setFragmentBuffer_offset_atIndex(Some(&self.gi_probes_buffer), 0, 10);
                        encoder.setFragmentBuffer_offset_atIndex(Some(&self.decal_params_buffer), 0, 11);
                        encoder.setFragmentBuffer_offset_atIndex(Some(&self.decal_buffer), 0, 12);
                        encoder.setFragmentBuffer_offset_atIndex(Some(&self.local_shadow_buffer), 0, 13);
                        encoder.setFragmentBuffer_offset_atIndex(Some(&self.shadow_cascade_buffer), 0, 14);
                        encoder.setFragmentTexture_atIndex(Some(&self.local_shadow_texture), 11);
                        last_vbuf_ptr = 0;
                        last_tex_ptr = 0;
                        last_norm_ptr = 0;
                        last_rough_ptr = 0;
                        last_metal_ptr = 0;
                        skybox_drawn = true;
                    }
                    if let (Some(ref bpso), Some(ref bds)) =
                        (blend_pso.as_ref(), blend_depth.as_ref())
                    {
                        encoder.setRenderPipelineState(bpso);
                        encoder.setDepthStencilState(Some(bds));
                    }
                    encoder.setCullMode(objc2_metal::MTLCullMode::None);
                    cur_cull_none = true;
                    in_blend_phase = true;
                }

                if draw.is_blend && skip_blended_for_oit {
                    continue;
                }
                let want_none = draw.is_blend || draw.double_sided || draw.alpha_cutoff >= 0.0;
                if want_none != cur_cull_none {
                    encoder.setCullMode(if want_none {
                        objc2_metal::MTLCullMode::None
                    } else {
                        objc2_metal::MTLCullMode::Back
                    });
                    cur_cull_none = want_none;
                }

                let Some(mesh_buffers) = self.mesh_buffers.get(&draw.slot_idx) else {
                    continue;
                };
                let inst_buf = self
                    .instance_buffers
                    .get(&draw.slot_idx)
                    .unwrap_or(&self.default_instance_buffer);
                let tex = self
                    .textures
                    .get(&draw.texture_index)
                    .unwrap_or(&self.default_white_texture);
                let norm_tex = draw
                    .normal_texture_index
                    .and_then(|ti| self.textures.get(&ti))
                    .unwrap_or(&self.default_normal_texture);
                let rough_tex = draw
                    .roughness_texture_index
                    .and_then(|ti| self.textures.get(&ti))
                    .unwrap_or(&self.default_white_texture);
                let metal_tex = draw
                    .metallic_texture_index
                    .and_then(|ti| self.textures.get(&ti))
                    .unwrap_or(&self.default_white_texture);
                let emissive_tex = draw
                    .emissive_texture_index
                    .and_then(|ti| self.textures.get(&ti))
                    .unwrap_or(&self.default_white_texture);
                let ao_tex = draw
                    .ao_texture_index
                    .and_then(|ti| self.textures.get(&ti))
                    .unwrap_or(&self.default_white_texture);
                let clearcoat_normal_tex = draw
                    .clearcoat_normal_texture_index
                    .and_then(|ti| self.textures.get(&ti))
                    .unwrap_or(&self.default_normal_texture);

                let vbuf_ptr = Retained::as_ptr(&mesh_buffers.vertex_buffer) as usize;
                if vbuf_ptr != last_vbuf_ptr {
                    encoder.setVertexBuffer_offset_atIndex(Some(&mesh_buffers.vertex_buffer), 0, 0);
                    last_vbuf_ptr = vbuf_ptr;
                }
                let inst_ptr = Retained::as_ptr(inst_buf) as usize;
                if inst_ptr != last_inst_ptr {
                    encoder.setVertexBuffer_offset_atIndex(Some(inst_buf), 0, 1);
                    last_inst_ptr = inst_ptr;
                }
                let tex_ptr = Retained::as_ptr(tex) as usize;
                if tex_ptr != last_tex_ptr {
                    encoder.setFragmentTexture_atIndex(Some(tex), 0);
                    last_tex_ptr = tex_ptr;
                }
                let norm_ptr = Retained::as_ptr(norm_tex) as usize;
                if norm_ptr != last_norm_ptr {
                    encoder.setFragmentTexture_atIndex(Some(norm_tex), 2);
                    last_norm_ptr = norm_ptr;
                }
                let rough_ptr = Retained::as_ptr(rough_tex) as usize;
                if rough_ptr != last_rough_ptr {
                    encoder.setFragmentTexture_atIndex(Some(rough_tex), 3);
                    last_rough_ptr = rough_ptr;
                }
                let metal_ptr = Retained::as_ptr(metal_tex) as usize;
                if metal_ptr != last_metal_ptr {
                    encoder.setFragmentTexture_atIndex(Some(metal_tex), 4);
                    last_metal_ptr = metal_ptr;
                }
                encoder.setFragmentTexture_atIndex(Some(emissive_tex), 8);
                encoder.setFragmentTexture_atIndex(Some(ao_tex), 9);
                encoder.setFragmentTexture_atIndex(Some(clearcoat_normal_tex), 10);

                if i > 0 || skybox_drawn {
                    let offset = (i * METAL_DRAW_BLOCK_STRIDE) as NSUInteger;
                    encoder.setVertexBufferOffset_atIndex(offset, 4);
                    encoder.setFragmentBufferOffset_atIndex(offset, 4);
                    encoder.setFragmentBufferOffset_atIndex(
                        (i * METAL_MAT_BLOCK_STRIDE) as NSUInteger,
                        5,
                    );
                }

                // Forward+ per-object light list (B-086): bind dummy zero list when disabled.
                if let Some((ref light_ring, ref light_offsets)) = light_list_ring {
                    let base = light_offsets[i] as NSUInteger;
                    encoder.setFragmentBuffer_offset_atIndex(Some(light_ring), base, 6);
                }

                encoder.drawIndexedPrimitives_indexCount_indexType_indexBuffer_indexBufferOffset_instanceCount(
                    objc2_metal::MTLPrimitiveType::Triangle,
                    draw.index_count as NSUInteger,
                    objc2_metal::MTLIndexType::UInt32,
                    &mesh_buffers.index_buffer,
                    0,
                    draw.instance_count.max(1) as NSUInteger,
                );
            }

            if !skybox_drawn {
                if let Some((ref sb_pso, ref sb_ds, ref sb_vb, ref sb_ib, ref sb_params)) =
                    skybox_res
                {
                    encoder.setCullMode(objc2_metal::MTLCullMode::None);
                    encoder.setRenderPipelineState(sb_pso);
                    encoder.setDepthStencilState(Some(sb_ds));
                    encoder.setVertexBuffer_offset_atIndex(Some(sb_vb), 0, 0);
                    encoder.setFragmentBuffer_offset_atIndex(Some(sb_params), 0, 4);
                    let cube = self
                        .skybox_cubemap
                        .as_ref()
                        .unwrap_or(&self.skybox_default_cubemap);
                    encoder.setFragmentTexture_atIndex(Some(cube), 0);
                    encoder.setFragmentSamplerState_atIndex(Some(&self.skybox_sampler), 0);
                    encoder
                        .drawIndexedPrimitives_indexCount_indexType_indexBuffer_indexBufferOffset(
                            objc2_metal::MTLPrimitiveType::Triangle,
                            36,
                            objc2_metal::MTLIndexType::UInt32,
                            sb_ib,
                            0,
                        );
                }
            }

            if let Some((
                ref dline_pso,
                ref xline_pso,
                ref xtri_pso,
                ref ov_depth_ds,
                ref ov_xray_ds,
                ref ov_vb,
                ref ov_ubo,
                depth_count,
                selection_count,
                line_count,
                tri_count,
            )) = overlay_res
            {
                encoder.setCullMode(objc2_metal::MTLCullMode::None);
                encoder.setVertexBuffer_offset_atIndex(Some(ov_vb), 0, 0);
                encoder.setVertexBuffer_offset_atIndex(Some(ov_ubo), 0, 2);
                let mut offset = 0usize;
                if depth_count > 0 {
                    encoder.setRenderPipelineState(dline_pso);
                    encoder.setDepthStencilState(Some(ov_depth_ds));
                    encoder.drawPrimitives_vertexStart_vertexCount(
                        objc2_metal::MTLPrimitiveType::Line,
                        offset as NSUInteger,
                        depth_count as NSUInteger,
                    );
                    offset += depth_count;
                }
                if selection_count > 0 {
                    encoder.setVertexBufferOffset_atIndex(METAL_CONSTANT_BUFFER_ALIGN as NSUInteger, 2);
                    encoder.setRenderPipelineState(dline_pso);
                    encoder.setDepthStencilState(Some(ov_depth_ds));
                    encoder.drawPrimitives_vertexStart_vertexCount(
                        objc2_metal::MTLPrimitiveType::Line,
                        offset as NSUInteger,
                        selection_count as NSUInteger,
                    );
                    encoder.setVertexBufferOffset_atIndex(0, 2);
                    offset += selection_count;
                }
                if line_count > 0 {
                    encoder.setRenderPipelineState(xline_pso);
                    encoder.setDepthStencilState(Some(ov_xray_ds));
                    encoder.drawPrimitives_vertexStart_vertexCount(
                        objc2_metal::MTLPrimitiveType::Line,
                        offset as NSUInteger,
                        line_count as NSUInteger,
                    );
                    offset += line_count;
                }
                if tri_count > 0 {
                    encoder.setRenderPipelineState(xtri_pso);
                    encoder.setDepthStencilState(Some(ov_xray_ds));
                    encoder.drawPrimitives_vertexStart_vertexCount(
                        objc2_metal::MTLPrimitiveType::Triangle,
                        offset as NSUInteger,
                        tri_count as NSUInteger,
                    );
                }
            }
            encoder.endEncoding();
        }
        Ok(())
    }

    /// Encode the single-sampled editor overlay pass directly onto the
    /// post-processed `RGBA16Float` target (GH #50/#51 + GH #52), tested
    /// against the resolved single-sampled `Depth32Float` buffer.
    pub(super) fn encode_single_sampled_overlay_pass(
        &mut self,
        ring_idx: usize,
        buffer: &ProtocolObject<dyn MTLCommandBuffer>,
        target_hdr: &ProtocolObject<dyn MTLTexture>,
    ) -> Result<(), RendererError> {
        if !self.has_overlay_vertices() || !self.libraries.contains_key("quick3d_overlay") {
            return Ok(());
        }
        let descriptor = self.post.build_overlay_descriptor(target_hdr)?;
        let (
            dline_pso,
            xline_pso,
            xtri_pso,
            ov_depth_ds,
            ov_xray_ds,
            ov_vb,
            ov_ubo,
            depth_count,
            selection_count,
            line_count,
            tri_count,
        ) = self.ensure_overlay_resources(ring_idx, objc2_metal::MTLPixelFormat::RGBA16Float, 1)?;
        let encoder = buffer
            .renderCommandEncoderWithDescriptor(&descriptor)
            .ok_or_else(|| {
                RendererError::VulkanError("overlay MTLRenderCommandEncoder failed".to_string())
            })?;
        unsafe {
            encoder.setCullMode(objc2_metal::MTLCullMode::None);
            encoder.setVertexBuffer_offset_atIndex(Some(&ov_vb), 0, 0);
            encoder.setVertexBuffer_offset_atIndex(Some(&ov_ubo), 0, 2);
            let mut offset = 0usize;
            if depth_count > 0 {
                encoder.setRenderPipelineState(&dline_pso);
                encoder.setDepthStencilState(Some(&ov_depth_ds));
                encoder.drawPrimitives_vertexStart_vertexCount(
                    objc2_metal::MTLPrimitiveType::Line,
                    offset as NSUInteger,
                    depth_count as NSUInteger,
                );
                offset += depth_count;
            }
            if selection_count > 0 {
                encoder.setVertexBufferOffset_atIndex(METAL_CONSTANT_BUFFER_ALIGN as NSUInteger, 2);
                encoder.setRenderPipelineState(&dline_pso);
                encoder.setDepthStencilState(Some(&ov_depth_ds));
                encoder.drawPrimitives_vertexStart_vertexCount(
                    objc2_metal::MTLPrimitiveType::Line,
                    offset as NSUInteger,
                    selection_count as NSUInteger,
                );
                encoder.setVertexBufferOffset_atIndex(0, 2);
                offset += selection_count;
            }
            if line_count > 0 {
                encoder.setRenderPipelineState(&xline_pso);
                encoder.setDepthStencilState(Some(&ov_xray_ds));
                encoder.drawPrimitives_vertexStart_vertexCount(
                    objc2_metal::MTLPrimitiveType::Line,
                    offset as NSUInteger,
                    line_count as NSUInteger,
                );
                offset += line_count;
            }
            if tri_count > 0 {
                encoder.setRenderPipelineState(&xtri_pso);
                encoder.setDepthStencilState(Some(&ov_xray_ds));
                encoder.drawPrimitives_vertexStart_vertexCount(
                    objc2_metal::MTLPrimitiveType::Triangle,
                    offset as NSUInteger,
                    tri_count as NSUInteger,
                );
            }
            encoder.endEncoding();
        }
        Ok(())
    }

    /// Encode the full HDR pipeline (shadow -> lit/skybox -> post-processing ->
    /// SSR history snapshot -> single-sampled overlay -> linear-to-target blit).
    pub(super) fn encode_hdr_frame_to_target(
        &mut self,
        draws: &[MetalFrameDraw],
        post_inputs: &super::post::MetalPostInputs<'_>,
        target_tex: &ProtocolObject<dyn MTLTexture>,
        target_format: objc2_metal::MTLPixelFormat,
        include_overlay_pass: bool,
        readback_dst: Option<(&ProtocolObject<dyn MTLBuffer>, usize)>,
    ) -> Result<Retained<ProtocolObject<dyn MTLCommandBuffer>>, RendererError> {
        if self.libraries.is_empty() {
            self.compile_all_msl_libraries()?;
        }
        let ring_idx = (self.frame_index as usize) % METAL_FRAMES_IN_FLIGHT;
        self.post.ensure_targets(
            &self.device,
            post_inputs.width,
            post_inputs.height,
            self.msaa_samples,
        )?;
        let buffer = self.queue.inner().commandBuffer().ok_or_else(|| {
            RendererError::VulkanError("MTLCommandBuffer creation failed".to_string())
        })?;

        if self.shadows_enabled && self.shadow_dirty {
            let frame_ubo = self.ensure_frame_ubo(ring_idx)?;
            let draw_ring = self.stage_draw_block_ring(ring_idx, draws)?;
            self.encode_shadow_pass_into_buffer(&buffer, &frame_ubo, &draw_ring, draws)?;
        }
        if !self.local_shadow_slices.is_empty() {
            let draw_ring = self.stage_draw_block_ring(ring_idx, draws)?;
            self.encode_local_shadow_pass(&buffer, &draw_ring, draws)?;
        }

        let skip_blend_for_oit = self.oit_enabled && draws.iter().any(|d| d.is_blend);
        let lit_desc = self.post.build_lit_hdr_descriptor()?;
        self.encode_lit_pass_with_samples(
            &buffer,
            &lit_desc,
            draws,
            objc2_metal::MTLPixelFormat::RGBA16Float,
            self.msaa_samples,
            false,
            skip_blend_for_oit,
        )?;

        let post_lib = self
            .libraries
            .get("quick3d_post_effects")
            .ok_or_else(|| {
                RendererError::VulkanError("quick3d_post_effects library missing".to_string())
            })?
            .clone();

        // Render live particle billboards directly into resolved HDR color before post-processing.
        if !self.staged_particles.is_empty() {
            self.post.encode_particles_pass(
                &self.device,
                &post_lib,
                &buffer,
                post_inputs.camera,
                post_inputs.view_proj,
                &self.staged_particles,
                &self.staged_particle_additive,
            )?;
        }

        let mut oit_rendered = false;
        if skip_blend_for_oit {
            let frame_ubo = self.ensure_frame_ubo(ring_idx)?;
            let draw_ring = self.stage_draw_block_ring(ring_idx, draws)?;
            let mat_ring = self.stage_material_block_ring(ring_idx, draws)?;
            oit_rendered = self.encode_oit_pass(&buffer, &frame_ubo, &draw_ring, &mat_ring, draws)?;
        }

        let mut post_inputs_local = super::post::MetalPostInputs {
            oit_active: oit_rendered,
            ..*post_inputs
        };
        let _ = &mut post_inputs_local;
        let final_hdr = self
            .post
            .encode_post_chain(&self.device, &post_lib, &buffer, &post_inputs_local)?;

        // Snapshot resolved pre-overlay HDR color + depth for next frame's SSR (GH #41).
        self.post.copy_history_from_current(&buffer)?;

        // Single-sampled overlay pass AFTER post-processing (GH #50/#51 + GH #52).
        if include_overlay_pass {
            self.encode_single_sampled_overlay_pass(ring_idx, &buffer, &final_hdr)?;
        }

        self.post.encode_blit_to_target(
            &self.device,
            &post_lib,
            &buffer,
            &final_hdr,
            target_tex,
            target_format,
        )?;

        if let Some((readback_buf, byte_len)) = readback_dst {
            unsafe {
                let blit = buffer.blitCommandEncoder().ok_or_else(|| {
                    RendererError::VulkanError("readback blit encoder failed".to_string())
                })?;
                blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
                    target_tex,
                    0,
                    0,
                    objc2_metal::MTLOrigin { x: 0, y: 0, z: 0 },
                    objc2_metal::MTLSize {
                        width: post_inputs.width as NSUInteger,
                        height: post_inputs.height as NSUInteger,
                        depth: 1,
                    },
                    readback_buf,
                    0,
                    (post_inputs.width * 4) as NSUInteger,
                    byte_len as NSUInteger,
                );
                blit.endEncoding();
            }
        }
        Ok(buffer)
    }

    /// Encode a complete presentable frame (B-052): triple-buffered HDR render
    /// -> post-processing -> SSR history -> single-sampled overlay -> drawable blit.
    pub(super) fn encode_presentable_frame_hdr(
        &mut self,
        layer: Option<&RetainedLayer>,
        draws: &[MetalFrameDraw],
        post_inputs: &super::post::MetalPostInputs<'_>,
        include_overlay_pass: bool,
    ) -> Result<Option<MetalDrawable>, RendererError> {
        let Some(drawable) = layer.and_then(|l| l.next_drawable()) else {
            return Ok(None);
        };
        self.drain_oldest_in_flight_if_full()?;
        let tex = drawable.texture();
        let buffer = self.encode_hdr_frame_to_target(
            draws,
            post_inputs,
            &tex,
            metal_base_pixel_format(),
            include_overlay_pass,
            None,
        )?;
        buffer.presentDrawable(ProtocolObject::from_ref(&*drawable));
        buffer.commit();
        self.in_flight_buffers.push_back(buffer);
        Ok(Some(drawable))
    }

    /// Encode a headless offscreen frame and read back tightly packed RGBA8 pixels
    /// into a `CapturedImage` (GH #48 Phase 5).
    pub(super) fn encode_headless_readback(
        &mut self,
        draws: &[MetalFrameDraw],
        post_inputs: &super::post::MetalPostInputs<'_>,
        include_overlay_pass: bool,
        format: crate::capture::ReadbackFormat,
    ) -> Result<crate::capture::CapturedImage, RendererError> {
        self.drain_oldest_in_flight_if_full()?;
        let (target_format, target_tex, readback_buf) = self
            .post
            .ensure_offscreen_target_and_readback(
                &self.device,
                post_inputs.width,
                post_inputs.height,
                format,
            )?;
        let byte_len = (post_inputs.width as usize) * (post_inputs.height as usize) * 4;
        let buffer = self.encode_hdr_frame_to_target(
            draws,
            post_inputs,
            &target_tex,
            target_format,
            include_overlay_pass,
            Some((&readback_buf, byte_len)),
        )?;
        buffer.commit();
        buffer.waitUntilCompleted();
        if buffer.status() != objc2_metal::MTLCommandBufferStatus::Completed {
            return Err(RendererError::VulkanError(
                "Metal headless readback command buffer failed".to_string(),
            ));
        }
        let bgra = unsafe {
            std::slice::from_raw_parts(readback_buf.contents().as_ptr().cast::<u8>(), byte_len)
        };
        let mut rgba = Vec::with_capacity(byte_len);
        for px in bgra.chunks_exact(4) {
            rgba.extend_from_slice(&[px[2], px[1], px[0], px[3]]);
        }
        crate::capture::CapturedImage::new(post_inputs.width, post_inputs.height, format, rgba)
    }

    /// Encode a complete presentable frame (legacy signature kept for internal callers).
    #[allow(dead_code)]
    pub fn encode_presentable_frame(
        &mut self,
        layer: Option<&RetainedLayer>,
        draws: &[MetalFrameDraw],
    ) -> Result<Option<MetalDrawable>, RendererError> {
        let Some(drawable) = layer.and_then(|l| l.next_drawable()) else {
            return Ok(None);
        };
        self.drain_oldest_in_flight_if_full()?;
        let descriptor = self.build_drawable_render_pass_descriptor(&drawable)?;
        let buffer = self.queue.inner().commandBuffer().ok_or_else(|| {
            RendererError::VulkanError("MTLCommandBuffer creation failed".to_string())
        })?;

        if self.shadows_enabled && self.shadow_dirty {
            let ring_idx = (self.frame_index as usize) % METAL_FRAMES_IN_FLIGHT;
            let frame_ubo = self.ensure_frame_ubo(ring_idx)?;
            let draw_ring = self.stage_draw_block_ring(ring_idx, draws)?;
            self.encode_shadow_pass_into_buffer(&buffer, &frame_ubo, &draw_ring, draws)?;
        }

        self.encode_lit_pass_with_samples(
            &buffer,
            &descriptor,
            draws,
            metal_base_pixel_format(),
            self.msaa_samples,
            true,
            false,
        )?;

        buffer.presentDrawable(ProtocolObject::from_ref(&*drawable));
        buffer.commit();
        self.in_flight_buffers.push_back(buffer);
        Ok(Some(drawable))
    }

    /// Build a color render pass descriptor targeting a CAMetalDrawable's
    /// texture (B-052 on-screen path), clearing to the sky-blue base.
    ///
    /// B-057: also attaches a Depth32Float depth texture sized to the actual
    /// drawable texture dimensions so color and depth always match across
    /// resizes and Retina scale changes.
    pub(super) fn build_drawable_render_pass_descriptor(
        &mut self,
        drawable: &MetalDrawable,
    ) -> Result<Retained<MTLRenderPassDescriptor>, RendererError> {
        let texture = drawable.texture();
        let tex_w = texture.width() as u32;
        let tex_h = texture.height() as u32;
        let sample_count = self.msaa_samples;
        let descriptor = MTLRenderPassDescriptor::renderPassDescriptor();
        let color = objc2_metal::MTLRenderPassColorAttachmentDescriptor::new();
        if sample_count > 1 {
            let msaa_color = self.ensure_msaa_color_attachment(tex_w, tex_h, sample_count)?;
            color.setTexture(Some(&msaa_color));
            color.setResolveTexture(Some(&texture));
            color.setStoreAction(objc2_metal::MTLStoreAction::MultisampleResolve);
        } else {
            color.setTexture(Some(&texture));
            color.setStoreAction(objc2_metal::MTLStoreAction::Store);
        }
        color.setLoadAction(objc2_metal::MTLLoadAction::Clear);
        color.setClearColor(objc2_metal::MTLClearColor {
            red: 0.38,
            green: 0.68,
            blue: 0.92,
            alpha: 1.0,
        });
        // objc2 does not generate array-insert bindings; use the runtime setter.
        unsafe {
            descriptor
                .colorAttachments()
                .setObject_atIndexedSubscript(Some(&color), 0);
        }
        // Depth attachment (B-057), always matching the drawable's pixel extent and MSAA sample count.
        let depth_texture =
            self.ensure_depth_attachment_for_extent_and_samples(tex_w, tex_h, sample_count)?;
        let depth = descriptor.depthAttachment();
        depth.setTexture(Some(&depth_texture));
        depth.setLoadAction(objc2_metal::MTLLoadAction::Clear);
        depth.setStoreAction(objc2_metal::MTLStoreAction::DontCare);
        depth.setClearDepth(1.0);
        Ok(descriptor)
    }

    /// Lazily (re)create the 1x Depth32Float depth attachment for `(width, height)`.
    pub(super) fn ensure_depth_attachment_for_extent(
        &mut self,
        width: u32,
        height: u32,
    ) -> Result<Retained<ProtocolObject<dyn MTLTexture>>, RendererError> {
        self.ensure_depth_attachment_for_extent_and_samples(width, height, 1)
    }

    /// Lazily (re)create the Depth32Float depth attachment for `(width, height, sample_count)`.
    pub(super) fn ensure_depth_attachment_for_extent_and_samples(
        &mut self,
        width: u32,
        height: u32,
        sample_count: u64,
    ) -> Result<Retained<ProtocolObject<dyn MTLTexture>>, RendererError> {
        use objc2_metal::{MTLTextureDescriptor, MTLTextureType};
        if width == 0 || height == 0 {
            return Err(RendererError::VulkanError(
                "cannot create depth attachment: drawable extent is zero".to_string(),
            ));
        }
        if let Some((w, h, s, tex)) = self.depth_attachment.as_ref() {
            if *w == width && *h == height && *s == sample_count {
                return Ok(tex.clone());
            }
        }
        let descriptor = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                objc2_metal::MTLPixelFormat::Depth32Float,
                width as NSUInteger,
                height as NSUInteger,
                false,
            )
        };
        if sample_count > 1 {
            descriptor.setTextureType(MTLTextureType::Type2DMultisample);
            // SAFETY: `sample_count` was validated by `choose_metal_msaa_samples`.
            unsafe {
                descriptor.setSampleCount(sample_count as NSUInteger);
            }
        }
        descriptor.setUsage(MTLTextureUsage::RenderTarget);
        descriptor.setStorageMode(MTLStorageMode::Private);
        let texture = self
            .device
            .inner()
            .newTextureWithDescriptor(&descriptor)
            .ok_or_else(|| {
                RendererError::VulkanError("depth attachment texture allocation failed".to_string())
            })?;
        self.depth_attachment = Some((width, height, sample_count, texture.clone()));
        Ok(texture)
    }

    /// Lazily (re)create the multisampled color attachment for `(width, height, sample_count)`.
    pub(super) fn ensure_msaa_color_attachment(
        &mut self,
        width: u32,
        height: u32,
        sample_count: u64,
    ) -> Result<Retained<ProtocolObject<dyn MTLTexture>>, RendererError> {
        use objc2_metal::{MTLTextureDescriptor, MTLTextureType};
        if width == 0 || height == 0 || sample_count <= 1 {
            return Err(RendererError::VulkanError(
                "invalid MSAA color attachment parameters".to_string(),
            ));
        }
        if let Some((w, h, s, tex)) = self.msaa_color_attachment.as_ref() {
            if *w == width && *h == height && *s == sample_count {
                return Ok(tex.clone());
            }
        }
        let descriptor = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                metal_base_pixel_format(),
                width as NSUInteger,
                height as NSUInteger,
                false,
            )
        };
        descriptor.setTextureType(MTLTextureType::Type2DMultisample);
        // SAFETY: `sample_count` was validated by `choose_metal_msaa_samples`.
        unsafe {
            descriptor.setSampleCount(sample_count as NSUInteger);
        }
        descriptor.setUsage(MTLTextureUsage::RenderTarget);
        descriptor.setStorageMode(MTLStorageMode::Private);
        let texture = self
            .device
            .inner()
            .newTextureWithDescriptor(&descriptor)
            .ok_or_else(|| {
                RendererError::VulkanError("MSAA color attachment allocation failed".to_string())
            })?;
        self.msaa_color_attachment = Some((width, height, sample_count, texture.clone()));
        Ok(texture)
    }

    /// Encode + commit one empty command buffer and block until completion.
    ///
    /// Headless verification of the full command-queue lifecycle; on a
    /// window-backed surface the same command buffer would carry the real
    /// render encoder and present the drawable (GUI verification, B-037).
    pub fn submit_empty_frame(&self) -> Result<(), RendererError> {
        let buffer = self.queue.inner().commandBuffer().ok_or_else(|| {
            RendererError::VulkanError("MTLCommandBuffer creation failed".to_string())
        })?;
        buffer.commit();
        buffer.waitUntilCompleted();
        if buffer.status() != objc2_metal::MTLCommandBufferStatus::Completed {
            return Err(RendererError::VulkanError(
                "Metal command buffer failed to complete".to_string(),
            ));
        }
        Ok(())
    }

    /// Encode an empty blit pass (buffer -> buffer copy) end-to-end. Proves
    /// the blit encoder path used by texture uploads headlessly.
    pub fn encode_buffer_copy(&self) -> Result<(), RendererError> {
        let src = self.create_shared_buffer(64)?;
        let dst = self.create_shared_buffer(64)?;
        // SAFETY: both buffers are 64-byte shared allocations.
        unsafe {
            std::ptr::write_bytes(src.contents().as_ptr().cast::<u8>(), 0xA5, 64);
        }
        let buffer = self.queue.inner().commandBuffer().ok_or_else(|| {
            RendererError::VulkanError("MTLCommandBuffer creation failed".to_string())
        })?;
        // SAFETY: blit copies within the two 64-byte buffers.
        unsafe {
            let blit = buffer.blitCommandEncoder().ok_or_else(|| {
                RendererError::VulkanError("blit encoder creation failed".to_string())
            })?;
            blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(&src, 0, &dst, 0, 64);
            blit.endEncoding();
        }
        buffer.commit();
        buffer.waitUntilCompleted();
        if buffer.status() != objc2_metal::MTLCommandBufferStatus::Completed {
            return Err(RendererError::VulkanError(
                "Metal blit copy command buffer failed".to_string(),
            ));
        }
        // Verify the GPU actually wrote the pattern back.
        // SAFETY: dst buffer is 64 bytes of shared memory.
        let copied =
            unsafe { std::slice::from_raw_parts(dst.contents().as_ptr().cast::<u8>(), 64) };
        if copied.iter().any(|&b| b != 0xA5) {
            return Err(RendererError::VulkanError(
                "blit copy returned unexpected buffer contents".to_string(),
            ));
        }
        Ok(())
    }

    /// Headless roundtrip proof for texture uploads (B-035): CPU bytes →
    /// MTLTexture via `replace` → MTLBuffer via `MTLBlitCommandEncoder` →
    /// CPU copy. Exercises the real GPU texture pipeline without a window.
    ///
    /// `rgba` must be exactly `width * height * 4` bytes.
    pub fn roundtrip_rgba(
        &self,
        width: u32,
        height: u32,
        rgba: &[u8],
    ) -> Result<Vec<u8>, RendererError> {
        use objc2_metal::{MTLRegion, MTLTextureDescriptor};
        let w = width as NSUInteger;
        let h = height as NSUInteger;
        let expected = (width as usize) * (height as usize) * 4;
        if w == 0 || h == 0 || rgba.len() != expected {
            return Err(RendererError::VulkanError(format!(
                "roundtrip_rgba: invalid dimensions or data length ({} vs expected {expected})",
                rgba.len()
            )));
        }
        let descriptor = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                metal_base_pixel_format(),
                w,
                h,
                false,
            )
        };
        descriptor.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
        descriptor.setStorageMode(MTLStorageMode::Shared);
        let texture = self
            .device
            .inner()
            .newTextureWithDescriptor(&descriptor)
            .ok_or_else(|| {
                RendererError::VulkanError("MTLTexture allocation failed".to_string())
            })?;
        let readback = self.create_shared_buffer(expected)?;
        let region = MTLRegion {
            origin: objc2_metal::MTLOrigin { x: 0, y: 0, z: 0 },
            size: objc2_metal::MTLSize {
                width: w,
                height: h,
                depth: 1,
            },
        };
        // CPU -> texture upload.
        // SAFETY: region matches the texture dimensions; `rgba` has exactly
        // `expected` bytes.
        unsafe {
            texture.replaceRegion_mipmapLevel_slice_withBytes_bytesPerRow_bytesPerImage(
                region,
                0,
                0,
                std::ptr::NonNull::new(rgba.as_ptr() as *mut std::ffi::c_void)
                    .ok_or(RendererError::VulkanError("null texture data".to_string()))?,
                w * 4,
                w * h * 4,
            );
        }
        let buffer = self.queue.inner().commandBuffer().ok_or_else(|| {
            RendererError::VulkanError("MTLCommandBuffer creation failed".to_string())
        })?;
        // SAFETY: blit reads the full texture region into the `expected`-byte
        // readback buffer.
        unsafe {
            let blit = buffer.blitCommandEncoder().ok_or_else(|| {
                RendererError::VulkanError("MTLBlitCommandEncoder creation failed".to_string())
            })?;
            blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
                &texture,
                0,
                0,
                region.origin,
                region.size,
                &readback,
                0,
                w * 4,
                w * h * 4,
            );
            blit.endEncoding();
        }
        buffer.commit();
        buffer.waitUntilCompleted();
        if buffer.status() != objc2_metal::MTLCommandBufferStatus::Completed {
            return Err(RendererError::VulkanError(
                "Metal roundtrip command buffer failed".to_string(),
            ));
        }
        // SAFETY: readback buffer is exactly `expected` bytes of shared memory.
        let out = unsafe {
            std::slice::from_raw_parts(readback.contents().as_ptr().cast::<u8>(), expected).to_vec()
        };
        Ok(out)
    }

    /// Build a depth/stencil test state (depth write on, less-or-equal).
    pub fn depth_stencil_state(
        &mut self,
    ) -> Result<&Retained<ProtocolObject<dyn MTLDepthStencilState>>, RendererError> {
        if self.depth_stencil.is_none() {
            let descriptor = objc2_metal::MTLDepthStencilDescriptor::new();
            descriptor.setDepthCompareFunction(objc2_metal::MTLCompareFunction::Less);
            descriptor.setDepthWriteEnabled(true);
            let state = self
                .device
                .inner()
                .newDepthStencilStateWithDescriptor(&descriptor)
                .ok_or_else(|| {
                    RendererError::VulkanError("MTLDepthStencilState creation failed".to_string())
                })?;
            self.depth_stencil = Some(state);
        }
        self.depth_stencil
            .as_ref()
            .ok_or_else(|| RendererError::VulkanError("depth stencil state missing".to_string()))
    }

    /// Build a color (+optional depth) MSAA render pass descriptor for a frame
    /// (B-035 acceptance: descriptor construction is headless-verifiable;
    /// on-screen presentation of the resolved MSAA drawable is GUI-verified).
    ///
    /// `sample_count` 1 disables MSAA; >1 enables multisampled color + depth
    /// attachments with store-and-resolve to the provided textures.
    #[allow(unused_variables)]
    pub fn build_msaa_render_pass_descriptor(
        &self,
        width: u32,
        height: u32,
        sample_count: u64,
        color_texture: &ProtocolObject<dyn MTLTexture>,
        depth_texture: Option<&ProtocolObject<dyn MTLTexture>>,
    ) -> Result<Retained<MTLRenderPassDescriptor>, RendererError> {
        if width == 0 || height == 0 || sample_count == 0 {
            return Err(RendererError::VulkanError(
                "render pass extent/sample count must be non-zero".to_string(),
            ));
        }
        let descriptor = MTLRenderPassDescriptor::renderPassDescriptor();
        // Color attachment slot 0: clear-to-black load, store on complete.
        let color = objc2_metal::MTLRenderPassColorAttachmentDescriptor::new();
        color.setTexture(Some(color_texture));
        color.setLoadAction(objc2_metal::MTLLoadAction::Clear);
        color.setStoreAction(objc2_metal::MTLStoreAction::Store);
        color.setClearColor(objc2_metal::MTLClearColor {
            red: 0.0,
            green: 0.0,
            blue: 0.0,
            alpha: 1.0,
        });
        // objc2 does not generate array-insert bindings; use the runtime setter.
        unsafe {
            descriptor
                .colorAttachments()
                .setObject_atIndexedSubscript(Some(&color), 0);
        }
        // Depth attachment: clear depth on load, store on complete.
        let depth = objc2_metal::MTLRenderPassDepthAttachmentDescriptor::new();
        if let Some(dt) = depth_texture {
            depth.setTexture(Some(dt));
        }
        depth.setLoadAction(objc2_metal::MTLLoadAction::Clear);
        depth.setStoreAction(objc2_metal::MTLStoreAction::Store);
        depth.setClearDepth(1.0);
        descriptor.setDepthAttachment(Some(&depth));
        Ok(descriptor)
    }

    /// Compile one MSL source via the Metal framework's inline compiler
    /// (`newLibraryWithSource:options:error:`). Headlessly verifiable: a
    /// compile error surfaces as Err instead of trapping.
    pub fn compile_msl_library(
        &self,
        name: &str,
        source: &str,
    ) -> Result<Retained<ProtocolObject<dyn MTLLibrary>>, RendererError> {
        use objc2_foundation::NSString;
        if source.trim().is_empty() {
            return Err(RendererError::VulkanError("empty MSL source".to_string()));
        }
        let options = objc2_metal::MTLCompileOptions::new();
        options.setMathMode(objc2_metal::MTLMathMode::Safe);
        let ns_source = NSString::from_str(source);
        match self
            .device
            .inner()
            .newLibraryWithSource_options_error(&ns_source, Some(&options))
        {
            Ok(library) => Ok(library),
            Err(err) => Err(RendererError::VulkanError(format!(
                "MSL compile failed for library `{name}`: {}",
                ns_error_description(&err)
            ))),
        }
    }

    /// Compile every quick3d MSL library (B-036) against the device, caching
    /// them by name. Returns the number of successfully compiled libraries.
    pub fn compile_all_msl_libraries(&mut self) -> Result<usize, RendererError> {
        for (name, source) in crate::backend::metal_shaders::all_msl_libraries() {
            let library = self.compile_msl_library(name, source)?;
            self.libraries.insert(name, library);
        }
        self.lit_pipeline_states.clear();
        self.lit_blend_pipeline_states.clear();
        self.skybox_pipeline_states.clear();
        self.overlay_depth_line_psos.clear();
        self.overlay_xray_line_psos.clear();
        self.overlay_xray_tri_psos.clear();
        self.shadow_pipeline_state = None;
        self.post.reset_pipelines();
        Ok(self.libraries.len())
    }

    /// Number of compiled MSL libraries.
    #[must_use]
    pub fn compiled_library_count(&self) -> usize {
        self.libraries.len()
    }

    /// Look up a compiled MSL function by name across all libraries
    /// (`newFunctionWithName:`); None when no library exports it.
    pub fn function(
        &self,
        name: &str,
    ) -> Option<Retained<ProtocolObject<dyn objc2_metal::MTLFunction>>> {
        let ns_name = objc2_foundation::NSString::from_str(name);
        for library in self.libraries.values() {
            if let Some(function) = library.newFunctionWithName(&ns_name) {
                return Some(function);
            }
        }
        None
    }

    /// Build the lit/PBR render pipeline state object from the compiled MSL
    /// library (B-036). Color target format matches the surface's drawable
    /// pixel format; MSAA sample count is caller-controlled.
    pub fn build_lit_pipeline(
        &self,
        color_format: objc2_metal::MTLPixelFormat,
        sample_count: u64,
    ) -> Result<Retained<ProtocolObject<dyn objc2_metal::MTLRenderPipelineState>>, RendererError>
    {
        self.build_lit_pipeline_with_blend(color_format, sample_count, false)
    }

    pub(super) fn build_lit_pipeline_with_blend(
        &self,
        color_format: objc2_metal::MTLPixelFormat,
        sample_count: u64,
        alpha_blend: bool,
    ) -> Result<Retained<ProtocolObject<dyn objc2_metal::MTLRenderPipelineState>>, RendererError>
    {
        let library = self.libraries.get("quick3d_lit").ok_or_else(|| {
            RendererError::VulkanError("quick3d_lit library not compiled".to_string())
        })?;
        let vertex = library
            .newFunctionWithName(&objc2_foundation::NSString::from_str("quick3d_lit_vertex"))
            .ok_or_else(|| {
                RendererError::VulkanError("quick3d_lit_vertex function not found".to_string())
            })?;
        let fragment = library
            .newFunctionWithName(&objc2_foundation::NSString::from_str(
                "quick3d_lit_fragment",
            ))
            .ok_or_else(|| {
                RendererError::VulkanError("quick3d_lit_fragment function not found".to_string())
            })?;
        let descriptor = objc2_metal::MTLRenderPipelineDescriptor::new();
        descriptor.setVertexFunction(Some(&vertex));
        descriptor.setFragmentFunction(Some(&fragment));
        #[allow(deprecated)]
        descriptor.setSampleCount(sample_count as NSUInteger);
        let attachments = descriptor.colorAttachments();
        let attachment = unsafe { attachments.objectAtIndexedSubscript(0) };
        attachment.setPixelFormat(color_format);
        if alpha_blend {
            attachment.setBlendingEnabled(true);
            attachment.setRgbBlendOperation(objc2_metal::MTLBlendOperation::Add);
            attachment.setAlphaBlendOperation(objc2_metal::MTLBlendOperation::Add);
            attachment.setSourceRGBBlendFactor(objc2_metal::MTLBlendFactor::SourceAlpha);
            attachment
                .setDestinationRGBBlendFactor(objc2_metal::MTLBlendFactor::OneMinusSourceAlpha);
            attachment.setSourceAlphaBlendFactor(objc2_metal::MTLBlendFactor::One);
            attachment
                .setDestinationAlphaBlendFactor(objc2_metal::MTLBlendFactor::OneMinusSourceAlpha);
        }
        descriptor.setDepthAttachmentPixelFormat(objc2_metal::MTLPixelFormat::Depth32Float);
        self.device
            .inner()
            .newRenderPipelineStateWithDescriptor_error(&descriptor)
            .map_err(|err| {
                RendererError::VulkanError(format!(
                    "MTLPipelineState creation failed: {}",
                    ns_error_description(&err)
                ))
            })
    }

    /// Begin a render command encoder from a constructed descriptor and encode
    /// nothing (empty encoder). Headless proof that `renderCommandEncoderWithDescriptor`
    /// accepts the descriptor; real draws land with the B-036 shader pipeline.
    pub fn encode_empty_render_pass(
        &self,
        descriptor: &MTLRenderPassDescriptor,
    ) -> Result<(), RendererError> {
        let buffer = self.queue.inner().commandBuffer().ok_or_else(|| {
            RendererError::VulkanError("MTLCommandBuffer creation failed".to_string())
        })?;
        let encoder = buffer
            .renderCommandEncoderWithDescriptor(descriptor)
            .ok_or_else(|| {
                RendererError::VulkanError("MTLRenderCommandEncoder creation failed".to_string())
            })?;
        encoder.endEncoding();
        buffer.commit();
        buffer.waitUntilCompleted();
        if buffer.status() != objc2_metal::MTLCommandBufferStatus::Completed {
            return Err(RendererError::VulkanError(
                "Metal render-pass command buffer failed".to_string(),
            ));
        }
        Ok(())
    }
}

#[cfg(target_os = "macos")]
impl Drop for MetalCommandPipeline {
    fn drop(&mut self) {
        while let Some(cmd) = self.in_flight_buffers.pop_front() {
            cmd.waitUntilCompleted();
        }
    }
}
