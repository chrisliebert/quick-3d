// Copyright(C) 2016-2026 Chris Liebert

use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

use ash::vk;
use bytemuck::{Pod, Zeroable};
use frustum_query::frustum::Frustum;
use glam::{Mat4, Vec3};
use raw_window_handle::{HasDisplayHandle, HasWindowHandle, RawDisplayHandle, RawWindowHandle};

use crate::backend::{BackendKind, RendererBackend};
use crate::camera::Camera;
use crate::common::{generate_pbr_vertices, AlphaMode, BoundingSphere, Mesh, VertexPbr};
use crate::dbloader::{decode_image_blob, decode_image_bytes};
use crate::display::{Display, DisplayRendererGuard};
use crate::scene::Scene;
use crate::scenegraph::{CullBvh, CullScratch, SceneGraph};
use crate::shader::Shader;

pub(crate) mod batching;
pub(crate) mod cull;
mod descriptors;
pub(crate) mod gi;
mod hdr;
mod overlay;
pub(crate) mod particles;
mod pipelines;
pub(crate) mod post;
pub(crate) mod probes;
pub(crate) mod resources;
pub(crate) mod shadows;
pub(crate) mod swapchain;
pub(crate) mod textures;
#[cfg(test)]
mod tests;

pub use self::probes::PROBE_FACE_SIZE;
pub use self::shadows::fit_directional_shadow_matrix;
pub(crate) use self::shadows::{round_local_shadow_layers, shadow_cascade_splits};
#[cfg(test)]
pub(crate) use self::shadows::fit_cascade_shadow_matrix;
pub use self::swapchain::AUTO_BATCH_MIN_COUNT;
pub use self::batching::{
    plan_auto_batches, projected_screen_diameter, select_lod_range, AutoBatch,
    LOD0_MAX_SCREEN_PX, LOD1_MAX_SCREEN_PX,
};
use self::descriptors::{
    create_reflection_descriptor_set_layout, create_skin_descriptor_resources,
    write_cluster_bindings, write_decal_cluster_bindings, write_decal_ssbo_binding,
    write_light_ssbo_binding,
};
pub(crate) use self::swapchain::{
    begin_single_time_commands, copy_buffer, end_single_time_commands, find_memory_type,
};
use self::pipelines::*;
use self::post::*;
use self::probes::*;
use self::resources::*;
use self::shadows::*;
use self::swapchain::*;
use self::textures::*;
pub use crate::renderer::ibl::*;
pub use crate::renderer::post::*;
pub use crate::renderer::types::*;

const OVERLAY_VERT_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/shaders/overlay.vert.spv"));
const LIGHT_CULL_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/shaders/vulkan_light_cull.comp.spv"));
const OVERLAY_FRAG_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/shaders/overlay.frag.spv"));
const BLOOM_DOWNSAMPLE_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/shaders/bloom_downsample.comp.spv"));
const BLOOM_BLUR_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/shaders/bloom_blur.comp.spv"));
const SSAO_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/shaders/ssao.comp.spv"));
const POST_COMPOSITE_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/shaders/post_composite.comp.spv"));
const FXAA_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/shaders/fxaa.comp.spv"));
const POST_DOF_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/shaders/post_dof.comp.spv"));
const POST_MOTION_BLUR_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/shaders/post_motion_blur.comp.spv"));
const POST_LUT_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/shaders/post_lut.comp.spv"));
const VULKAN_OIT_FRAG_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/shaders/vulkan_oit.frag.spv"));


type MeshLodEntry = ((u32, u32), Vec<(u32, u32)>);

/// Offscreen color target and persistent host-visible staging buffer for headless
/// Vulkan readback (GH #48).
pub(crate) struct HeadlessTarget {
    pub(crate) color_image: vk::Image,
    pub(crate) color_memory: vk::DeviceMemory,
    pub(crate) color_view: vk::ImageView,
    pub(crate) color_format: vk::Format,
    pub(crate) color_layout: vk::ImageLayout,
    pub(crate) readback_buffer: vk::Buffer,
    pub(crate) readback_memory: vk::DeviceMemory,
    pub(crate) readback_mapped: *mut u8,
    pub(crate) readback_size: vk::DeviceSize,
}

unsafe extern "system" fn vulkan_debug_callback(
    message_severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    _message_type: vk::DebugUtilsMessageTypeFlagsEXT,
    p_callback_data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    p_user_data: *mut std::ffi::c_void,
) -> vk::Bool32 {
    if message_severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR)
        && !p_callback_data.is_null()
        && !p_user_data.is_null()
    {
        let data = &*p_callback_data;
        if !data.p_message.is_null() {
            let msg = std::ffi::CStr::from_ptr(data.p_message)
                .to_string_lossy()
                .into_owned();
            let slot = &*(p_user_data as *const std::sync::Mutex<Option<String>>);
            if let Ok(mut guard) = slot.lock() {
                *guard = Some(msg);
            }
        }
    }
    vk::FALSE
}

fn create_headless_target(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    device: &ash::Device,
    extent: vk::Extent2D,
    readback_format: crate::capture::ReadbackFormat,
) -> Result<HeadlessTarget, RendererError> {
    let preferred_format = match readback_format {
        crate::capture::ReadbackFormat::Rgba8Srgb => vk::Format::R8G8B8A8_SRGB,
        crate::capture::ReadbackFormat::Rgba8Unorm => vk::Format::R8G8B8A8_UNORM,
    };
    let props = unsafe {
        instance.get_physical_device_format_properties(physical_device, preferred_format)
    };
    let color_format = if props
        .optimal_tiling_features
        .contains(vk::FormatFeatureFlags::BLIT_DST | vk::FormatFeatureFlags::TRANSFER_SRC)
    {
        preferred_format
    } else {
        match readback_format {
            crate::capture::ReadbackFormat::Rgba8Srgb => vk::Format::B8G8R8A8_SRGB,
            crate::capture::ReadbackFormat::Rgba8Unorm => vk::Format::B8G8R8A8_UNORM,
        }
    };
    let (color_image, color_memory, color_view) = create_image_and_view(
        instance,
        physical_device,
        device,
        extent,
        color_format,
        vk::SampleCountFlags::TYPE_1,
        vk::ImageUsageFlags::COLOR_ATTACHMENT
            | vk::ImageUsageFlags::TRANSFER_DST
            | vk::ImageUsageFlags::TRANSFER_SRC,
        vk::ImageAspectFlags::COLOR,
    )?;
    let readback_size =
        (extent.width.max(1) as vk::DeviceSize) * (extent.height.max(1) as vk::DeviceSize) * 4;
    let (readback_buffer, readback_memory) = create_buffer(
        instance,
        physical_device,
        device,
        readback_size,
        vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )?;
    let readback_mapped = unsafe {
        device.map_memory(readback_memory, 0, readback_size, vk::MemoryMapFlags::empty())?
            as *mut u8
    };
    Ok(HeadlessTarget {
        color_image,
        color_memory,
        color_view,
        color_format,
        color_layout: vk::ImageLayout::UNDEFINED,
        readback_buffer,
        readback_memory,
        readback_mapped,
        readback_size,
    })
}

pub(crate) struct VulkanState {
    _entry: ash::Entry,
    instance: ash::Instance,
    surface_loader: Option<ash::khr::surface::Instance>,
    surface: vk::SurfaceKHR,
    physical_device: vk::PhysicalDevice,
    device: ash::Device,
    graphics_queue: vk::Queue,
    queue_family_index: u32,
    adapter_name: String,
    last_error: std::sync::Arc<std::sync::Mutex<Option<String>>>,
    debug_utils: Option<(ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
    headless_target: Option<HeadlessTarget>,
    fixed_dt: Option<f32>,

    swapchain_loader: Option<ash::khr::swapchain::Device>,
    swapchain: vk::SwapchainKHR,
    swapchain_format: vk::Format,
    swapchain_extent: vk::Extent2D,
    swapchain_images: Vec<vk::Image>,
    swapchain_image_views: Vec<vk::ImageView>,
    /// Per-image tracked layout for `swapchain_images` (B-101): initialized to
    /// `UNDEFINED` and advanced to `PRESENT_SRC_KHR` after the HDR blit/present.
    swapchain_image_layouts: Vec<vk::ImageLayout>,
    /// HDR scene color target (B-088). `hdr_target` is false when the device
    /// cannot render to a 16-bit float attachment, in which case the swapchain
    /// is still the direct render target.
    hdr_target: bool,
    hdr_format: vk::Format,
    hdr_color_image: [vk::Image; MAX_FRAMES_IN_FLIGHT],
    hdr_color_memory: [vk::DeviceMemory; MAX_FRAMES_IN_FLIGHT],
    hdr_color_view: [vk::ImageView; MAX_FRAMES_IN_FLIGHT],
    tonemapping_enabled: bool,
    tonemap_mode: TonemapMode,
    exposure: f32,
    bloom_config: BloomConfig,
    ssao_config: SsaoConfig,
    fog_config: FogConfig,
    fxaa_config: FxaaConfig,
    lut_config: LutConfig,
    dof_config: DepthOfFieldConfig,
    motion_blur_config: MotionBlurConfig,
    prev_view_proj: [Mat4; MAX_FRAMES_IN_FLIGHT],
    prev_view_proj_valid: [bool; MAX_FRAMES_IN_FLIGHT],
    oit_enabled: bool,
    /// Ordered compositor pass chain (B-091, B-092).
    post_chain: Vec<PassNode>,
    /// GPU resources for bloom and SSAO compute passes (B-092).
    post_resources: Option<PostProcessResources>,
    // Baked reflection probes (B-087)
    reflection_probes: Vec<ReflectionProbe>,
    probe_uniform_dirty: bool,
    probe_render_pass: vk::RenderPass,
    probe_face_image: vk::Image,
    probe_face_memory: vk::DeviceMemory,
    probe_face_view: vk::ImageView,
    probe_depth: (vk::Image, vk::DeviceMemory, vk::ImageView),
    probe_pipeline_layout: vk::PipelineLayout,
    probe_pipeline: vk::Pipeline,
    probe_framebuffers: [vk::Framebuffer; 6],
    /// (first_index, index_count) chosen for each mesh by the last LOD selection.
    selected_lod_ranges: Vec<(u32, u32)>,
    /// Base bounding sphere (center, radius) per mesh for LOD selection.
    mesh_bounds: Vec<([f32; 3], f32)>,
    /// Base index range and LOD ranges per mesh (mirrors `MeshRenderInfo`).
    mesh_lod_ranges: Vec<MeshLodEntry>,
    /// Runtime toggle + per-frame instance buffers for automatic GPU instancing (B-095).
    auto_instancing_enabled: bool,
    auto_instance_buffers: [(vk::Buffer, vk::DeviceMemory, *mut u8); MAX_FRAMES_IN_FLIGHT],
    auto_instance_capacity: [usize; MAX_FRAMES_IN_FLIGHT],
    /// GPU compute frustum culling & multi-draw indirect state (B-143).
    draw_indirect_count_supported: bool,
    multi_draw_indirect_supported: bool,
    draw_indirect_first_instance_supported: bool,
    gpu_culling_enabled: bool,
    gpu_cull: Option<cull::GpuCullResources>,
    hiz_culling_enabled: bool,
    hiz: Option<cull::HizResources>,
    gpu_cull_objects_scratch: Vec<crate::culling::GpuCullObject>,
    framebuffers: Vec<vk::Framebuffer>,
    overlay_framebuffers: Vec<vk::Framebuffer>,

    pub(crate) msaa_samples: vk::SampleCountFlags,
    msaa_color_image: [Option<vk::Image>; MAX_FRAMES_IN_FLIGHT],
    msaa_color_memory: [Option<vk::DeviceMemory>; MAX_FRAMES_IN_FLIGHT],
    msaa_color_view: [Option<vk::ImageView>; MAX_FRAMES_IN_FLIGHT],

    depth_format: vk::Format,
    depth_image: [vk::Image; MAX_FRAMES_IN_FLIGHT],
    depth_memory: [vk::DeviceMemory; MAX_FRAMES_IN_FLIGHT],
    depth_view: [vk::ImageView; MAX_FRAMES_IN_FLIGHT],

    render_pass: vk::RenderPass,
    overlay_render_pass: vk::RenderPass,
    descriptor_set_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    graphics_pipeline: vk::Pipeline,
    graphics_pipeline_double_sided: vk::Pipeline,
    blend_pipeline: vk::Pipeline,
    /// Cached `(vertex, fragment)` Vulkan shader modules keyed by runtime permutation (B-098).
    shader_permutation_cache: crate::shader::ShaderPermutationCache<CachedShaderModules>,
    last_permutation_key: Option<crate::shader::ShaderPermutationKey>,
    active_shader_vert_spv: Vec<u32>,
    active_shader_frag_spv: Vec<u32>,

    command_pool: vk::CommandPool,
    command_buffers: [vk::CommandBuffer; MAX_FRAMES_IN_FLIGHT],

    image_available_semaphores: [vk::Semaphore; MAX_FRAMES_IN_FLIGHT],
    render_finished_semaphores: Vec<vk::Semaphore>,
    in_flight_fences: [vk::Fence; MAX_FRAMES_IN_FLIGHT],
    images_in_flight: Vec<vk::Fence>,
    current_frame: usize,

    vertex_buffer: vk::Buffer,
    vertex_memory: vk::DeviceMemory,
    index_buffer: vk::Buffer,
    index_memory: vk::DeviceMemory,

    frame_ubo_buffers: [vk::Buffer; MAX_FRAMES_IN_FLIGHT],
    frame_ubo_memories: [vk::DeviceMemory; MAX_FRAMES_IN_FLIGHT],
    frame_ubo_mapped: [*mut u8; MAX_FRAMES_IN_FLIGHT],

    descriptor_pool: vk::DescriptorPool,
    shared_sampler: vk::Sampler,
    anisotropy_supported: bool,
    device_max_anisotropy: f32,
    device_max_lod_bias: f32,
    backend_capabilities: crate::backend::BackendCapabilities,
    sampler_config: SamplerConfig,
    default_normal_image: vk::Image,
    default_normal_memory: vk::DeviceMemory,
    default_normal_view: vk::ImageView,
    default_material_ubo: vk::Buffer,
    default_material_ubo_mem: vk::DeviceMemory,
    default_instance_buffer: vk::Buffer,
    default_instance_memory: vk::DeviceMemory,
    pub(crate) textures: Vec<Option<VulkanTexture>>,
    materials: Vec<Option<VulkanMaterial>>,
    transparent_scratch: Vec<(f32, usize)>,
    custom_mesh_buffers: Vec<Option<GpuMeshBuffer>>,
    instance_buffers: Vec<Option<GpuInstanceBuffer>>,
    retired_buffers: [Vec<RetiredBuffer>; MAX_FRAMES_IN_FLIGHT],
    retired_textures: [Vec<RetiredTexture>; MAX_FRAMES_IN_FLIGHT],
    retired_materials: [Vec<RetiredMaterial>; MAX_FRAMES_IN_FLIGHT],

    // Shadow resources (double-buffered for true MAX_FRAMES_IN_FLIGHT=2 overlap, B-145)
    shadow_depth_format: vk::Format,
    shadow_render_pass: vk::RenderPass,
    shadow_depth_image: [vk::Image; MAX_FRAMES_IN_FLIGHT],
    shadow_depth_memory: [vk::DeviceMemory; MAX_FRAMES_IN_FLIGHT],
    shadow_depth_view: [vk::ImageView; MAX_FRAMES_IN_FLIGHT],
    /// Per-layer 2D views into the cascade array, one framebuffer each per frame slot.
    shadow_layer_views: [[vk::ImageView; MAX_SHADOW_CASCADES]; MAX_FRAMES_IN_FLIGHT],
    shadow_sampler: vk::Sampler,
    shadow_framebuffers: [[vk::Framebuffer; MAX_SHADOW_CASCADES]; MAX_FRAMES_IN_FLIGHT],
    shadow_descriptor_set_layout: vk::DescriptorSetLayout,
    shadow_descriptor_sets: [vk::DescriptorSet; MAX_FRAMES_IN_FLIGHT],
    shadow_pipeline_layout: vk::PipelineLayout,
    shadow_pipeline: vk::Pipeline,
    shadow_pipeline_double_sided: vk::Pipeline,

    // Local (point/spot) shadow cube-array atlas (B-089, double-buffered for B-145)
    local_light_shadows_enabled: bool,
    local_shadow_depth_format: vk::Format,
    local_shadow_image: [vk::Image; MAX_FRAMES_IN_FLIGHT],
    local_shadow_memory: [vk::DeviceMemory; MAX_FRAMES_IN_FLIGHT],
    local_shadow_cube_view: [vk::ImageView; MAX_FRAMES_IN_FLIGHT],
    local_shadow_layer_views: [Vec<vk::ImageView>; MAX_FRAMES_IN_FLIGHT],
    local_shadow_sampler: vk::Sampler,
    local_shadow_framebuffers: [Vec<vk::Framebuffer>; MAX_FRAMES_IN_FLIGHT],
    local_shadow_layer_capacity: u32,

    // Skybox resources
    skybox_vertex_buffer: vk::Buffer,
    skybox_vertex_memory: vk::DeviceMemory,
    skybox_index_buffer: vk::Buffer,
    skybox_index_memory: vk::DeviceMemory,
    skybox_descriptor_set_layout: vk::DescriptorSetLayout,
    skybox_pipeline_layout: vk::PipelineLayout,
    skybox_pipeline: vk::Pipeline,
    skybox_cubemap: VulkanCubemap,
    skybox_enabled: bool,
    skybox_has_cubemap: bool,
    shadows_enabled: bool,
    local_lights_enabled: bool,
    light_table: LightTable,
    dir_light_table: DirectionalLightTable,
    /// Active directional shadow cascade count (1..=3).
    shadow_cascades: u32,
    last_cascade_count: [usize; MAX_FRAMES_IN_FLIGHT],
    last_cascade_matrices: [[Mat4; MAX_SHADOW_CASCADES]; MAX_FRAMES_IN_FLIGHT],

    // Hardware ray tracing (Vulkan ray query + BLAS/TLAS)
    ray_tracing: crate::raytracing::VulkanRayTracing,
    mesh_instance_cpu: Vec<Option<Vec<Mat4>>>,

    // Scene reflections (skybox environment + previous-frame SSR)
    reflections_enabled: bool,
    reflections_history_valid: bool,
    swapchain_transfer_src: bool,
    reflection_descriptor_set_layout: vk::DescriptorSetLayout,
    reflection_descriptor_sets: [vk::DescriptorSet; MAX_FRAMES_IN_FLIGHT],
    reflection_color_sampler: vk::Sampler,
    reflection_depth_sampler: vk::Sampler,
    reflection_history_color: [vk::Image; MAX_FRAMES_IN_FLIGHT],
    reflection_history_color_memory: [vk::DeviceMemory; MAX_FRAMES_IN_FLIGHT],
    reflection_history_color_view: [vk::ImageView; MAX_FRAMES_IN_FLIGHT],
    reflection_history_depth: [vk::Image; MAX_FRAMES_IN_FLIGHT],
    reflection_history_depth_memory: [vk::DeviceMemory; MAX_FRAMES_IN_FLIGHT],
    reflection_history_depth_view: [vk::ImageView; MAX_FRAMES_IN_FLIGHT],
    reflection_history_layout_ready: [bool; MAX_FRAMES_IN_FLIGHT],
    ssr_depth_resolve_image: [Option<vk::Image>; MAX_FRAMES_IN_FLIGHT],
    ssr_depth_resolve_memory: [Option<vk::DeviceMemory>; MAX_FRAMES_IN_FLIGHT],
    ssr_depth_resolve_view: [Option<vk::ImageView>; MAX_FRAMES_IN_FLIGHT],

    // Forward3D clustered light culling (16x16 tiles x Z_SLICES logarithmic froxels)
    forward_plus_enabled: bool,
    forward_plus_set_layout: vk::DescriptorSetLayout,
    forward_plus_pool: vk::DescriptorPool,
    forward_plus_sets: [vk::DescriptorSet; MAX_FRAMES_IN_FLIGHT],
    forward_plus_pipeline_layout: vk::PipelineLayout,
    forward_plus_pipeline: vk::Pipeline,
    // Compact cluster grid buffer: uvec2(offset, count) per froxel (8 bytes/cell)
    forward_plus_buffers: [(vk::Buffer, vk::DeviceMemory); MAX_FRAMES_IN_FLIGHT],
    forward_plus_mapped: [*mut u8; MAX_FRAMES_IN_FLIGHT],
    forward_plus_capacity: [usize; MAX_FRAMES_IN_FLIGHT],
    // Global cluster light index buffer: data[0] = atomic counter, data[1..] = light indices
    cluster_indices_buffers: [(vk::Buffer, vk::DeviceMemory); MAX_FRAMES_IN_FLIGHT],
    cluster_indices_mapped: [*mut u8; MAX_FRAMES_IN_FLIGHT],
    forward_plus_tiles: (u32, u32),

    // Dynamic point/spot/area light storage buffer (B-141, B-155), bound at set=1 binding=4
    // for all graphics pipelines and set=0 binding=2 for light culling compute.
    light_ssbo_buffers: [(vk::Buffer, vk::DeviceMemory); MAX_FRAMES_IN_FLIGHT],
    light_ssbo_mapped: [*mut u8; MAX_FRAMES_IN_FLIGHT],
    light_ssbo_capacity: [usize; MAX_FRAMES_IN_FLIGHT],
    light_pack_scratch: Vec<LightUniforms>,

    // Deferred/clustered screen-space decals (B-156)
    decals_enabled: bool,
    decal_table: DecalTable,
    decal_ssbo_buffers: [(vk::Buffer, vk::DeviceMemory); MAX_FRAMES_IN_FLIGHT],
    decal_ssbo_mapped: [*mut u8; MAX_FRAMES_IN_FLIGHT],
    decal_ssbo_capacity: [usize; MAX_FRAMES_IN_FLIGHT],
    decal_grid_buffers: [(vk::Buffer, vk::DeviceMemory); MAX_FRAMES_IN_FLIGHT],
    decal_grid_mapped: [*mut u8; MAX_FRAMES_IN_FLIGHT],
    decal_grid_capacity: [usize; MAX_FRAMES_IN_FLIGHT],
    decal_indices_buffers: [(vk::Buffer, vk::DeviceMemory); MAX_FRAMES_IN_FLIGHT],
    decal_indices_mapped: [*mut u8; MAX_FRAMES_IN_FLIGHT],
    decal_pack_scratch: Vec<DecalUniforms>,

    // SH L2 Global Illumination probe volume & compute update pass (B-157)
    gi: gi::VulkanGiResources,

    // GPU compute particle, billboard, and ribbon emitter system (B-152)
    particles: particles::VulkanParticleResources,
    last_particle_instant: Option<std::time::Instant>,

    // 4-bone GPU skeletal skinning resources (B-096)
    skin_descriptor_set_layout: vk::DescriptorSetLayout,
    skin_descriptor_pool: vk::DescriptorPool,
    skin_descriptor_sets: [vk::DescriptorSet; MAX_FRAMES_IN_FLIGHT],
    skin_palette_buffers: [(vk::Buffer, vk::DeviceMemory, *mut u8); MAX_FRAMES_IN_FLIGHT],
    skin_palette_caps: [usize; MAX_FRAMES_IN_FLIGHT],
    skin_influence_buffers: [(vk::Buffer, vk::DeviceMemory, *mut u8); MAX_FRAMES_IN_FLIGHT],
    skin_influence_caps: [usize; MAX_FRAMES_IN_FLIGHT],
    mesh_skin_influences: Vec<Option<Vec<GpuSkinInfluence>>>,
    mesh_skin_indices: Vec<usize>,
    mesh_base_vertices: Vec<u32>,
    skin_palettes: Vec<Vec<Mat4>>,
    skin_slot_ranges: Vec<Option<(u32, u32)>>,
    skin_influences_dirty: [bool; MAX_FRAMES_IN_FLIGHT],
    skin_palettes_dirty: [bool; MAX_FRAMES_IN_FLIGHT],

    // Double-buffered glTF morph target / blend shape resources (B-158)
    morph_params_stride: usize,
    morph_params_buffers: [(vk::Buffer, vk::DeviceMemory, *mut u8); MAX_FRAMES_IN_FLIGHT],
    morph_params_caps: [usize; MAX_FRAMES_IN_FLIGHT],
    morph_delta_buffers: [(vk::Buffer, vk::DeviceMemory, *mut u8); MAX_FRAMES_IN_FLIGHT],
    morph_delta_caps: [usize; MAX_FRAMES_IN_FLIGHT],
    morph_weight_buffers: [(vk::Buffer, vk::DeviceMemory, *mut u8); MAX_FRAMES_IN_FLIGHT],
    morph_weight_caps: [usize; MAX_FRAMES_IN_FLIGHT],
    mesh_morph_data: Vec<Option<(Vec<GpuMorphDelta>, u32, u32)>>,
    mesh_morph_weights: Vec<Vec<f32>>,
    mesh_morph_dyn_offsets: Vec<u32>,
    morph_dirty: [bool; MAX_FRAMES_IN_FLIGHT],
    morph_weights_dirty: [bool; MAX_FRAMES_IN_FLIGHT],

    // Editor overlay resources (grid, selection wireframes, always-on-top gizmos)
    overlay_pipeline_layout: vk::PipelineLayout,
    overlay_depth_line_pipeline: vk::Pipeline,
    overlay_xray_line_pipeline: vk::Pipeline,
    overlay_xray_tri_pipeline: vk::Pipeline,
    overlay_vertex_buffers: [vk::Buffer; MAX_FRAMES_IN_FLIGHT],
    overlay_vertex_memories: [vk::DeviceMemory; MAX_FRAMES_IN_FLIGHT],
    overlay_vertex_mapped: [*mut u8; MAX_FRAMES_IN_FLIGHT],
    overlay_vertex_caps: [usize; MAX_FRAMES_IN_FLIGHT],
    overlay_batch: OverlayBatch,
    selected_mesh_indices: Vec<usize>,
    overlay_scratch: Vec<OverlayVertex>,

    shadow_dirty: [bool; MAX_FRAMES_IN_FLIGHT],
    swapchain_dirty: bool,
    last_light_pos: [Vec3; MAX_FRAMES_IN_FLIGHT],
    last_light_space_matrix: [Mat4; MAX_FRAMES_IN_FLIGHT],
    last_mesh_matrices: Vec<Mat4>,
    last_mesh_normal_cols: Vec<[[f32; 4]; 3]>,
    pub(crate) cached_scene_bounds: BoundingSphere,
    cull_scratch: CullScratch,
    visible_meshes: Vec<usize>,
    active_shader_name: String,
    active_shader_vert_hash: u64,
    active_shader_frag_hash: u64,
    active_shadow_vert_hash: u64,
    active_skybox_vert_hash: u64,
    active_skybox_frag_hash: u64,
    // Keep last so `Drop` destroys Vulkan device/surface before releasing the display slot.
    _renderer_guard: Option<DisplayRendererGuard>,
}

impl VulkanState {
    pub(crate) fn new(
        display: &Display,
        scene: &Scene,
        shader: &Shader,
    ) -> Result<(Self, SceneGpuInit), RendererError> {
        let renderer_guard = display
            .acquire_renderer_guard()
            .map_err(RendererError::VulkanError)?;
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
        let (win_w, win_h) = display.inner_size();
        unsafe {
            Self::new_from_raw_handles(
                raw_display,
                raw_window,
                win_w,
                win_h,
                scene,
                shader,
                Some(renderer_guard),
            )
        }
    }

    pub(crate) unsafe fn new_from_raw_handles(
        raw_display: RawDisplayHandle,
        raw_window: RawWindowHandle,
        win_w: u32,
        win_h: u32,
        scene: &Scene,
        shader: &Shader,
        renderer_guard: Option<DisplayRendererGuard>,
    ) -> Result<(Self, SceneGpuInit), RendererError> {
        Self::new_internal(
            Some((raw_display, raw_window, renderer_guard)),
            None,
            win_w,
            win_h,
            scene,
            shader,
        )
    }

    pub(crate) fn new_headless(
        width: u32,
        height: u32,
        scene: &Scene,
        shader: &Shader,
        config: &crate::capture::HeadlessConfig,
    ) -> Result<(Self, SceneGpuInit), RendererError> {
        unsafe {
            Self::new_internal(
                None,
                Some(config),
                width.max(1),
                height.max(1),
                scene,
                shader,
            )
        }
    }

    unsafe fn new_internal(
        window_init: Option<(RawDisplayHandle, RawWindowHandle, Option<DisplayRendererGuard>)>,
        headless_cfg: Option<&crate::capture::HeadlessConfig>,
        win_w: u32,
        win_h: u32,
        scene: &Scene,
        shader: &Shader,
    ) -> Result<(Self, SceneGpuInit), RendererError> {
        // Validate index bounds up front so invalid meshes fail before allocating GPU resources.
        // Empty scenes (0 meshes or 0 vertices) are allowed so editors can render skybox/overlays.
        let total_verts: usize = scene.meshes.iter().map(|m| m.vertices.len()).sum();
        let total_indices: usize = scene
            .meshes
            .iter()
            .map(|m| {
                if m.indices.is_empty() {
                    m.vertices.len()
                } else {
                    m.indices.len()
                }
            })
            .sum::<usize>()
            + scene
                .meshes
                .iter()
                .flat_map(|m| m.lods.iter().map(|l| l.indices.len()))
                .sum::<usize>();
        for mesh in &scene.meshes {
            validate_mesh_indices(mesh)?;
            for lod in &mesh.lods {
                if let Some(&bad) = lod
                    .indices
                    .iter()
                    .find(|&&i| (i as usize) >= mesh.vertices.len())
                {
                    return Err(RendererError::VulkanError(format!(
                        "mesh '{}' LOD has out-of-bounds vertex index {} (vertices: {})",
                        mesh.name,
                        bad,
                        mesh.vertices.len()
                    )));
                }
            }
        }

        let entry = ash_entry()
            .map_err(|e| RendererError::VulkanError(format!("Failed to load Vulkan: {}", e)))?;

        let is_headless = window_init.is_none();
        let want_validation = headless_cfg.map(|c| c.validation).unwrap_or(false);
        let mut instance_exts: Vec<*const libc::c_char> = if let Some((raw_display, _, _)) = &window_init {
            ash_window::enumerate_required_extensions(*raw_display)?.to_vec()
        } else {
            Vec::new()
        };
        let mut enabled_layers: Vec<*const libc::c_char> = Vec::new();
        let mut use_debug_utils = false;
        if want_validation {
            let layer_name = c"VK_LAYER_KHRONOS_validation";
            if let Ok(layers) = unsafe { entry.enumerate_instance_layer_properties() } {
                if layers.iter().any(|l| {
                    let n = unsafe { std::ffi::CStr::from_ptr(l.layer_name.as_ptr()) };
                    n == layer_name
                }) {
                    enabled_layers.push(layer_name.as_ptr());
                }
            }
            if let Ok(exts) = unsafe { entry.enumerate_instance_extension_properties(None) } {
                if exts.iter().any(|e| {
                    let n = unsafe { std::ffi::CStr::from_ptr(e.extension_name.as_ptr()) };
                    n == ash::ext::debug_utils::NAME
                }) {
                    instance_exts.push(ash::ext::debug_utils::NAME.as_ptr());
                    use_debug_utils = true;
                }
            }
        }

        let app_name = c"quick3d";
        let engine_name = c"quick3d-vulkan";
        let app_info = vk::ApplicationInfo::default()
            .application_name(app_name)
            .application_version(vk::make_api_version(0, 0, 2, 0))
            .engine_name(engine_name)
            .engine_version(vk::make_api_version(0, 0, 2, 0))
            .api_version(vk::make_api_version(0, 1, 2, 0));

        let instance_create_info = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_layer_names(&enabled_layers)
            .enabled_extension_names(&instance_exts);

        let instance = unsafe { entry.create_instance(&instance_create_info, None)? };
        let last_error = std::sync::Arc::new(std::sync::Mutex::new(None));
        let debug_utils = if use_debug_utils {
            let loader = ash::ext::debug_utils::Instance::new(&entry, &instance);
            let msg_info = vk::DebugUtilsMessengerCreateInfoEXT::default()
                .message_severity(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR)
                .message_type(
                    vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                        | vk::DebugUtilsMessageTypeFlagsEXT::GENERAL,
                )
                .pfn_user_callback(Some(vulkan_debug_callback))
                .user_data(std::sync::Arc::as_ptr(&last_error) as *mut std::ffi::c_void);
            unsafe { loader.create_debug_utils_messenger(&msg_info, None) }
                .ok()
                .map(|m| (loader, m))
        } else {
            None
        };

        let (surface_loader, surface, renderer_guard, physical_device, queue_family_index, adapter_name) =
            if let Some((raw_display, raw_window, guard)) = window_init {
                let sl = ash::khr::surface::Instance::new(&entry, &instance);
                let surf = unsafe {
                    ash_window::create_surface(&entry, &instance, raw_display, raw_window, None)?
                };
                let (pd, qidx) = pick_physical_device(&instance, &sl, surf)?;
                let props = unsafe { instance.get_physical_device_properties(pd) };
                let name = unsafe { std::ffi::CStr::from_ptr(props.device_name.as_ptr()) }
                    .to_string_lossy()
                    .into_owned();
                (Some(sl), surf, guard, pd, qidx, name)
            } else {
                let pref = headless_cfg
                    .map(|c| c.adapter)
                    .unwrap_or(crate::capture::HeadlessAdapter::Auto);
                let (pd, qidx, name) = pick_physical_device_headless(&instance, pref)?;
                (None, vk::SurfaceKHR::null(), None, pd, qidx, name)
            };

        let queue_priorities = [1.0f32];
        let queue_create_info = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family_index)
            .queue_priorities(&queue_priorities)];

        let dev_props = unsafe { instance.get_physical_device_properties(physical_device) };
        let dev_features = unsafe { instance.get_physical_device_features(physical_device) };
        let anisotropy_enabled = dev_features.sampler_anisotropy == vk::TRUE;
        let device_max_anisotropy = dev_props.limits.max_sampler_anisotropy.max(1.0);
        let device_max_lod_bias = dev_props.limits.max_sampler_lod_bias.max(0.0);
        let min_ubo_align = dev_props.limits.min_uniform_buffer_offset_alignment.max(1) as usize;
        let sampler_config = SamplerConfig::default().clamp_to_limits(
            anisotropy_enabled,
            device_max_anisotropy,
            device_max_lod_bias,
        );
        let max_anisotropy = sampler_config.anisotropy;
        let msaa_samples = if let Some(cfg) = headless_cfg {
            choose_msaa_samples_clamped(&dev_props, cfg.msaa_samples)
        } else {
            choose_msaa_samples(&dev_props)
        };
        let cube_array_supported = dev_features.image_cube_array == vk::TRUE;
        let independent_blend_supported = dev_features.independent_blend == vk::TRUE;
        let multi_draw_indirect_supported = dev_features.multi_draw_indirect == vk::TRUE;
        let draw_indirect_first_instance_supported =
            dev_features.draw_indirect_first_instance == vk::TRUE;
        let enabled_features = vk::PhysicalDeviceFeatures::default()
            .sampler_anisotropy(anisotropy_enabled)
            .image_cube_array(cube_array_supported)
            .independent_blend(independent_blend_supported)
            .multi_draw_indirect(multi_draw_indirect_supported)
            .draw_indirect_first_instance(draw_indirect_first_instance_supported);
        let ray_tracing_supported =
            crate::raytracing::query_ray_tracing_support(&instance, physical_device);

        let mut vulkan12_query = vk::PhysicalDeviceVulkan12Features::default();
        let mut features2_query =
            vk::PhysicalDeviceFeatures2::default().push_next(&mut vulkan12_query);
        if dev_props.api_version >= vk::API_VERSION_1_2 {
            unsafe {
                instance.get_physical_device_features2(physical_device, &mut features2_query);
            }
        }
        let draw_indirect_count_supported = dev_props.api_version >= vk::API_VERSION_1_2
            && vulkan12_query.draw_indirect_count == vk::TRUE;
        let float16_supported = dev_props.api_version >= vk::API_VERSION_1_2
            && vulkan12_query.shader_float16 == vk::TRUE;
        let backend_capabilities = crate::backend::BackendCapabilities {
            compute: true,
            storage_buffers: dev_props.limits.max_per_stage_descriptor_storage_buffers > 0,
            float16: float16_supported,
            float32_filterable: true,
            multi_draw_indirect: multi_draw_indirect_supported,
            draw_indirect_count: draw_indirect_count_supported,
            max_anisotropy: if anisotropy_enabled {
                device_max_anisotropy
            } else {
                1.0
            },
            max_sample_count: msaa_samples.as_raw(),
            max_storage_buffer_binding_size: dev_props.limits.max_storage_buffer_range as u64,
            max_storage_buffers_per_shader_stage: dev_props
                .limits
                .max_per_stage_descriptor_storage_buffers,
            max_texture_dimension_2d: dev_props.limits.max_image_dimension2_d,
            ray_tracing_supported,
        };

        let mut device_extensions = Vec::new();
        if !is_headless {
            device_extensions.push(ash::khr::swapchain::NAME.as_ptr());
        }
        if ray_tracing_supported {
            device_extensions.push(ash::khr::deferred_host_operations::NAME.as_ptr());
            device_extensions.push(ash::khr::acceleration_structure::NAME.as_ptr());
            device_extensions.push(ash::khr::ray_query::NAME.as_ptr());
        }
        let mut vulkan12_features = vk::PhysicalDeviceVulkan12Features::default()
            .buffer_device_address(ray_tracing_supported)
            .draw_indirect_count(draw_indirect_count_supported);
        let mut as_features = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default()
            .acceleration_structure(ray_tracing_supported);
        let mut rq_features =
            vk::PhysicalDeviceRayQueryFeaturesKHR::default().ray_query(ray_tracing_supported);
        let mut device_create_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_create_info)
            .enabled_extension_names(&device_extensions)
            .enabled_features(&enabled_features);
        if dev_props.api_version >= vk::API_VERSION_1_2 {
            device_create_info = device_create_info.push_next(&mut vulkan12_features);
        }
        if ray_tracing_supported {
            device_create_info = device_create_info
                .push_next(&mut as_features)
                .push_next(&mut rq_features);
        }

        let device = unsafe { instance.create_device(physical_device, &device_create_info, None)? };
        let graphics_queue = unsafe { device.get_device_queue(queue_family_index, 0) };

        let (
            swapchain_loader,
            swapchain,
            swapchain_format,
            swapchain_extent,
            swapchain_images,
            swapchain_image_views,
            swapchain_transfer_src,
            swapchain_transfer_dst,
            headless_target,
        ) = if is_headless {
            let extent = vk::Extent2D {
                width: win_w.max(1),
                height: win_h.max(1),
            };
            let rfmt = headless_cfg
                .map(|c| c.readback_format)
                .unwrap_or(crate::capture::ReadbackFormat::Rgba8Srgb);
            let hl = create_headless_target(&instance, physical_device, &device, extent, rfmt)?;
            let fmt = hl.color_format;
            let img = hl.color_image;
            let view = hl.color_view;
            (None, vk::SwapchainKHR::null(), fmt, extent, vec![img], vec![view], true, true, Some(hl))
        } else {
            let scl = ash::khr::swapchain::Device::new(&instance, &device);
            let (sc, fmt, ext, imgs, tsrc, tdst) = create_swapchain(
                surface_loader.as_ref().unwrap(),
                &scl,
                physical_device,
                surface,
                win_w,
                win_h,
                vk::SwapchainKHR::null(),
            )?;
            let views = create_swapchain_image_views(&device, &imgs, fmt)?;
            (Some(scl), sc, fmt, ext, imgs, views, tsrc, tdst, None)
        };

        let hdr_format = pick_hdr_color_format(&instance, physical_device);
        let hdr_target = hdr_format.is_some() && swapchain_transfer_dst;
        let color_format = hdr_format.unwrap_or(swapchain_format);
        let mut hdr_color_image = [vk::Image::null(); MAX_FRAMES_IN_FLIGHT];
        let mut hdr_color_memory = [vk::DeviceMemory::null(); MAX_FRAMES_IN_FLIGHT];
        let mut hdr_color_view = [vk::ImageView::null(); MAX_FRAMES_IN_FLIGHT];
        let mut msaa_color_image = [None; MAX_FRAMES_IN_FLIGHT];
        let mut msaa_color_memory = [None; MAX_FRAMES_IN_FLIGHT];
        let mut msaa_color_view = [None; MAX_FRAMES_IN_FLIGHT];
        let depth_format = find_depth_format(&instance, physical_device)?;
        let mut depth_image = [vk::Image::null(); MAX_FRAMES_IN_FLIGHT];
        let mut depth_memory = [vk::DeviceMemory::null(); MAX_FRAMES_IN_FLIGHT];
        let mut depth_view = [vk::ImageView::null(); MAX_FRAMES_IN_FLIGHT];
        let mut ssr_depth_resolve_image = [None; MAX_FRAMES_IN_FLIGHT];
        let mut ssr_depth_resolve_memory = [None; MAX_FRAMES_IN_FLIGHT];
        let mut ssr_depth_resolve_view = [None; MAX_FRAMES_IN_FLIGHT];
        let depth_usage = if msaa_samples == vk::SampleCountFlags::TYPE_1 {
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                | vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::TRANSFER_SRC
        } else {
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
        };
        for i in 0..MAX_FRAMES_IN_FLIGHT {
            let (himg, hmem, hview) = create_image_and_view(
                &instance,
                physical_device,
                &device,
                swapchain_extent,
                color_format,
                vk::SampleCountFlags::TYPE_1,
                vk::ImageUsageFlags::COLOR_ATTACHMENT
                    | vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::TRANSFER_DST
                    | vk::ImageUsageFlags::SAMPLED
                    | vk::ImageUsageFlags::STORAGE,
                vk::ImageAspectFlags::COLOR,
            )?;
            hdr_color_image[i] = himg;
            hdr_color_memory[i] = hmem;
            hdr_color_view[i] = hview;
            if msaa_samples != vk::SampleCountFlags::TYPE_1 {
                let (mimg, mmem, mview) = create_image_and_view(
                    &instance,
                    physical_device,
                    &device,
                    swapchain_extent,
                    color_format,
                    msaa_samples,
                    vk::ImageUsageFlags::COLOR_ATTACHMENT,
                    vk::ImageAspectFlags::COLOR,
                )?;
                msaa_color_image[i] = Some(mimg);
                msaa_color_memory[i] = Some(mmem);
                msaa_color_view[i] = Some(mview);
            }
            let (dimg, dmem, dview) = create_depth_resources(
                &instance,
                physical_device,
                &device,
                swapchain_extent,
                depth_format,
                msaa_samples,
                depth_usage,
            )?;
            depth_image[i] = dimg;
            depth_memory[i] = dmem;
            depth_view[i] = dview;
            if msaa_samples != vk::SampleCountFlags::TYPE_1 {
                let (rimg, rmem, rview) = create_depth_resources(
                    &instance,
                    physical_device,
                    &device,
                    swapchain_extent,
                    depth_format,
                    vk::SampleCountFlags::TYPE_1,
                    vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                        | vk::ImageUsageFlags::SAMPLED
                        | vk::ImageUsageFlags::TRANSFER_SRC,
                )?;
                ssr_depth_resolve_image[i] = Some(rimg);
                ssr_depth_resolve_memory[i] = Some(rmem);
                ssr_depth_resolve_view[i] = Some(rview);
            }
        }

        let render_pass =
            create_main_render_pass(&device, color_format, depth_format, msaa_samples, hdr_target)?;
        let overlay_render_pass =
            create_overlay_render_pass(&device, color_format, depth_format, hdr_target)?;
        // With an HDR target each frame-in-flight slot owns its own offscreen
        // target + framebuffer (B-145); otherwise each swapchain image is a target.
        let mut framebuffers = Vec::new();
        let mut overlay_framebuffers = Vec::new();
        if hdr_target {
            for i in 0..MAX_FRAMES_IN_FLIGHT {
                framebuffers.extend(create_framebuffers(
                    &device,
                    render_pass,
                    &[hdr_color_view[i]],
                    msaa_color_view[i],
                    depth_view[i],
                    ssr_depth_resolve_view[i],
                    swapchain_extent,
                )?);
                overlay_framebuffers.extend(create_framebuffers(
                    &device,
                    overlay_render_pass,
                    &[hdr_color_view[i]],
                    None,
                    ssr_depth_resolve_view[i].unwrap_or(depth_view[i]),
                    None,
                    swapchain_extent,
                )?);
            }
        } else {
            framebuffers = create_framebuffers(
                &device,
                render_pass,
                &swapchain_image_views,
                msaa_color_view[0],
                depth_view[0],
                ssr_depth_resolve_view[0],
                swapchain_extent,
            )?;
            overlay_framebuffers = create_framebuffers(
                &device,
                overlay_render_pass,
                &swapchain_image_views,
                None,
                ssr_depth_resolve_view[0].unwrap_or(depth_view[0]),
                None,
                swapchain_extent,
            )?;
        }

        let descriptor_set_layout = create_main_descriptor_set_layout(&device)?;
        let reflection_descriptor_set_layout = create_reflection_descriptor_set_layout(&device)?;
        let (forward_plus_set_layout, forward_plus_pool, forward_plus_sets) =
            create_forward_plus_descriptor_sets(&device)?;
        let (forward_plus_pipeline_layout, forward_plus_pipeline) =
            create_forward_plus_pipeline(&device, forward_plus_set_layout)?;
        let (
            skin_descriptor_set_layout,
            skin_descriptor_pool,
            skin_descriptor_sets,
            skin_palette_buffers,
            skin_palette_caps,
            skin_influence_buffers,
            skin_influence_caps,
            morph_gpu,
        ) = create_skin_descriptor_resources(&instance, physical_device, &device, min_ubo_align)?;
        let (pipeline_layout, graphics_pipeline, graphics_pipeline_double_sided, blend_pipeline) =
            create_main_pipeline(
            &device,
            render_pass,
            descriptor_set_layout,
            reflection_descriptor_set_layout,
            forward_plus_set_layout,
            skin_descriptor_set_layout,
            msaa_samples,
            shader,
        )?;

        let command_pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(queue_family_index)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let command_pool = unsafe { device.create_command_pool(&command_pool_info, None)? };

        let cmd_alloc = vk::CommandBufferAllocateInfo::default()
            .command_pool(command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(MAX_FRAMES_IN_FLIGHT as u32);
        let cmd_vec = unsafe { device.allocate_command_buffers(&cmd_alloc)? };
        let command_buffers = [cmd_vec[0], cmd_vec[1]];

        let semaphore_info = vk::SemaphoreCreateInfo::default();
        let fence_info = vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED);
        let image_available_semaphores = [
            unsafe { device.create_semaphore(&semaphore_info, None)? },
            unsafe { device.create_semaphore(&semaphore_info, None)? },
        ];
        let in_flight_fences = [unsafe { device.create_fence(&fence_info, None)? }, unsafe {
            device.create_fence(&fence_info, None)?
        }];
        let images_in_flight = vec![vk::Fence::null(); swapchain_images.len()];
        let mut render_finished_semaphores = Vec::with_capacity(swapchain_images.len());
        for _ in 0..swapchain_images.len() {
            render_finished_semaphores
                .push(unsafe { device.create_semaphore(&semaphore_info, None)? });
        }

        let ubo_size = std::mem::size_of::<FrameUniforms>() as vk::DeviceSize;
        let mut frame_ubo_buffers = [vk::Buffer::null(); MAX_FRAMES_IN_FLIGHT];
        let mut frame_ubo_memories = [vk::DeviceMemory::null(); MAX_FRAMES_IN_FLIGHT];
        let mut frame_ubo_mapped = [std::ptr::null_mut(); MAX_FRAMES_IN_FLIGHT];
        for i in 0..MAX_FRAMES_IN_FLIGHT {
            let (buf, mem) = create_buffer(
                &instance,
                physical_device,
                &device,
                ubo_size,
                vk::BufferUsageFlags::UNIFORM_BUFFER,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )?;
            let mapped =
                unsafe { device.map_memory(mem, 0, ubo_size, vk::MemoryMapFlags::empty())? }
                    as *mut u8;
            frame_ubo_buffers[i] = buf;
            frame_ubo_memories[i] = mem;
            frame_ubo_mapped[i] = mapped;
        }

        let pool_texture_cap = (scene.images.len() as u32 + scene.materials.len() as u32 + 64)
            .max(MIN_DESCRIPTOR_TEXTURES);
        let mut pool_sizes = vec![
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count((pool_texture_cap * 10 + 16) * MAX_FRAMES_IN_FLIGHT as u32),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count((pool_texture_cap * 2 + 16) * MAX_FRAMES_IN_FLIGHT as u32),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(16 + MAX_FRAMES_IN_FLIGHT as u32 * 24),
        ];
        if ray_tracing_supported {
            pool_sizes.push(
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
                    .descriptor_count(4),
            );
        }
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET)
            .pool_sizes(&pool_sizes)
            .max_sets((pool_texture_cap * 2 + 20) * MAX_FRAMES_IN_FLIGHT as u32);
        let descriptor_pool = unsafe { device.create_descriptor_pool(&pool_info, None)? };

        let mut ray_tracing = crate::raytracing::VulkanRayTracing::default();
        if ray_tracing_supported {
            ray_tracing.init_supported(&instance, &device, physical_device, descriptor_pool)?;
        }

        let sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
            .address_mode_u(vk::SamplerAddressMode::REPEAT)
            .address_mode_v(vk::SamplerAddressMode::REPEAT)
            .address_mode_w(vk::SamplerAddressMode::REPEAT)
            .mip_lod_bias(sampler_config.mip_lod_bias)
            .min_lod(0.0)
            .max_lod(16.0)
            .anisotropy_enable(anisotropy_enabled && sampler_config.anisotropy > 1.0)
            .max_anisotropy(sampler_config.anisotropy);
        let shared_sampler = unsafe { device.create_sampler(&sampler_info, None)? };

        // Shadow resources (double-buffered for B-145)
        let shadow_depth_format = depth_format;
        let shadow_render_pass = create_shadow_render_pass(&device, shadow_depth_format)?;
        let shadow_extent = vk::Extent2D {
            width: SHADOW_MAP_SIZE,
            height: SHADOW_MAP_SIZE,
        };
        let mut shadow_depth_image = [vk::Image::null(); MAX_FRAMES_IN_FLIGHT];
        let mut shadow_depth_memory = [vk::DeviceMemory::null(); MAX_FRAMES_IN_FLIGHT];
        let mut shadow_depth_view = [vk::ImageView::null(); MAX_FRAMES_IN_FLIGHT];
        let mut shadow_layer_views =
            [[vk::ImageView::null(); MAX_SHADOW_CASCADES]; MAX_FRAMES_IN_FLIGHT];
        let mut shadow_framebuffers =
            [[vk::Framebuffer::null(); MAX_SHADOW_CASCADES]; MAX_FRAMES_IN_FLIGHT];
        let shadow_sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::NEAREST)
            .min_filter(vk::Filter::NEAREST)
            .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_BORDER)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_BORDER)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_BORDER)
            .border_color(vk::BorderColor::FLOAT_OPAQUE_WHITE)
            .min_lod(0.0)
            .max_lod(1.0)
            .max_anisotropy(1.0)
            .compare_enable(false);
        let shadow_sampler = unsafe { device.create_sampler(&shadow_sampler_info, None)? };
        for f in 0..MAX_FRAMES_IN_FLIGHT {
            let (simg, smem, sview, slayers) = create_shadow_cascade_resources(
                &instance,
                physical_device,
                &device,
                shadow_extent,
                shadow_depth_format,
                MAX_SHADOW_CASCADES as u32,
            )?;
            shadow_depth_image[f] = simg;
            shadow_depth_memory[f] = smem;
            shadow_depth_view[f] = sview;
            shadow_layer_views[f] = slayers;
            for (layer, fb) in shadow_framebuffers[f].iter_mut().enumerate() {
                let shadow_attachments = [shadow_layer_views[f][layer]];
                let shadow_fb_info = vk::FramebufferCreateInfo::default()
                    .render_pass(shadow_render_pass)
                    .attachments(&shadow_attachments)
                    .width(SHADOW_MAP_SIZE)
                    .height(SHADOW_MAP_SIZE)
                    .layers(1);
                *fb = unsafe { device.create_framebuffer(&shadow_fb_info, None)? };
            }
        }

        let (
            shadow_descriptor_set_layout,
            shadow_descriptor_sets,
            shadow_pipeline_layout,
            shadow_pipeline,
            shadow_pipeline_double_sided,
        ) = create_shadow_pipeline(
            &device,
            shadow_render_pass,
            descriptor_pool,
            skin_descriptor_set_layout,
            &frame_ubo_buffers,
            shader,
        )?;

        // Local (point/spot) shadow cube-array atlas (B-089). Starts with no
        // lights, so the initial capacity is 0 and it is (re)created lazily in
        // render_frame once lights with shadows appear.
        let local_shadow_sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::NEAREST)
            .min_filter(vk::Filter::NEAREST)
            .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_BORDER)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_BORDER)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_BORDER)
            .border_color(vk::BorderColor::FLOAT_OPAQUE_WHITE)
            .min_lod(0.0)
            .max_lod(1.0)
            .max_anisotropy(1.0)
            .compare_enable(false);
        let local_shadow_sampler =
            unsafe { device.create_sampler(&local_shadow_sampler_info, None)? };
        // Binding 7 must never hold a null image view (nullDescriptor is not enabled),
        // so start with tiny 1x1 cube placeholders that the lazy atlas replaces.
        let mut local_shadow_image = [vk::Image::null(); MAX_FRAMES_IN_FLIGHT];
        let mut local_shadow_memory = [vk::DeviceMemory::null(); MAX_FRAMES_IN_FLIGHT];
        let mut local_shadow_cube_view = [vk::ImageView::null(); MAX_FRAMES_IN_FLIGHT];
        let mut local_shadow_layer_views: [Vec<vk::ImageView>; MAX_FRAMES_IN_FLIGHT] =
            [Vec::new(), Vec::new()];
        for f in 0..MAX_FRAMES_IN_FLIGHT {
            let (limg, lmem, lcview, llviews) = create_local_shadow_resources(
                &instance,
                physical_device,
                &device,
                vk::Extent2D {
                    width: 1,
                    height: 1,
                },
                shadow_depth_format,
                6,
            )?;
            local_shadow_image[f] = limg;
            local_shadow_memory[f] = lmem;
            local_shadow_cube_view[f] = lcview;
            local_shadow_layer_views[f] = llviews;
        }
        transition_depth_layers_to_shader_read(
            &device,
            command_pool,
            graphics_queue,
            &local_shadow_image,
            6,
        )?;

        // Skybox resources
        let (skybox_vertex_buffer, skybox_vertex_memory) = upload_device_local_buffer(
            &instance,
            physical_device,
            &device,
            command_pool,
            graphics_queue,
            bytemuck::cast_slice(&SKYBOX_CUBE_VERTICES),
            vk::BufferUsageFlags::VERTEX_BUFFER,
        )?;
        let (skybox_index_buffer, skybox_index_memory) = upload_device_local_buffer(
            &instance,
            physical_device,
            &device,
            command_pool,
            graphics_queue,
            bytemuck::cast_slice(&SKYBOX_CUBE_INDICES),
            vk::BufferUsageFlags::INDEX_BUFFER,
        )?;
        let skybox_descriptor_set_layout = create_skybox_descriptor_set_layout(&device)?;
        let (skybox_pipeline_layout, skybox_pipeline) = create_skybox_pipeline(
            &device,
            render_pass,
            skybox_descriptor_set_layout,
            msaa_samples,
            shader,
        )?;
        let (
            overlay_pipeline_layout,
            overlay_depth_line_pipeline,
            overlay_xray_line_pipeline,
            overlay_xray_tri_pipeline,
        ) = create_overlay_pipelines(&device, overlay_render_pass, vk::SampleCountFlags::TYPE_1)?;
        let overlay_byte_cap =
            (INITIAL_OVERLAY_VERTEX_CAP * std::mem::size_of::<OverlayVertex>()) as vk::DeviceSize;
        let mut overlay_vertex_buffers = [vk::Buffer::null(); MAX_FRAMES_IN_FLIGHT];
        let mut overlay_vertex_memories = [vk::DeviceMemory::null(); MAX_FRAMES_IN_FLIGHT];
        let mut overlay_vertex_mapped = [std::ptr::null_mut(); MAX_FRAMES_IN_FLIGHT];
        for i in 0..MAX_FRAMES_IN_FLIGHT {
            let (buf, mem) = create_buffer(
                &instance,
                physical_device,
                &device,
                overlay_byte_cap,
                vk::BufferUsageFlags::VERTEX_BUFFER,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )?;
            let mapped = unsafe {
                device.map_memory(mem, 0, overlay_byte_cap, vk::MemoryMapFlags::empty())?
            } as *mut u8;
            overlay_vertex_buffers[i] = buf;
            overlay_vertex_memories[i] = mem;
            overlay_vertex_mapped[i] = mapped;
        }
        let (skybox_size, skybox_pixels, skybox_has_cubemap) =
            if let Some((size, pixels)) = try_load_skybox_dir(Path::new("textures/skybox")) {
                (size, pixels, true)
            } else {
                (1u32, vec![0u8; 6 * 4], false)
            };
        let skybox_cubemap = upload_cubemap_rgba(
            &instance,
            physical_device,
            &device,
            command_pool,
            graphics_queue,
            descriptor_pool,
            skybox_descriptor_set_layout,
            &frame_ubo_buffers,
            skybox_size,
            &skybox_pixels,
            anisotropy_enabled && max_anisotropy > 1.0,
            max_anisotropy,
            sampler_config.mip_lod_bias,
        )?;

        let reflection_color_sampler = unsafe {
            device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .min_lod(0.0)
                    .max_lod(0.0),
                None,
            )?
        };
        let reflection_depth_sampler = unsafe {
            device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::NEAREST)
                    .min_filter(vk::Filter::NEAREST)
                    .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .min_lod(0.0)
                    .max_lod(0.0),
                None,
            )?
        };
        let reflection_ds_layouts = [reflection_descriptor_set_layout; MAX_FRAMES_IN_FLIGHT];
        let reflection_ds_alloc = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(descriptor_pool)
            .set_layouts(&reflection_ds_layouts);
        let reflection_ds_vec = unsafe { device.allocate_descriptor_sets(&reflection_ds_alloc)? };
        let reflection_descriptor_sets = [reflection_ds_vec[0], reflection_ds_vec[1]];

        let mut reflection_history_color = [vk::Image::null(); MAX_FRAMES_IN_FLIGHT];
        let mut reflection_history_color_memory = [vk::DeviceMemory::null(); MAX_FRAMES_IN_FLIGHT];
        let mut reflection_history_color_view = [vk::ImageView::null(); MAX_FRAMES_IN_FLIGHT];
        let mut reflection_history_depth = [vk::Image::null(); MAX_FRAMES_IN_FLIGHT];
        let mut reflection_history_depth_memory = [vk::DeviceMemory::null(); MAX_FRAMES_IN_FLIGHT];
        let mut reflection_history_depth_view = [vk::ImageView::null(); MAX_FRAMES_IN_FLIGHT];
        for i in 0..MAX_FRAMES_IN_FLIGHT {
            let (color, color_mem, color_view) = create_image_and_view(
                &instance,
                physical_device,
                &device,
                swapchain_extent,
                color_format,
                vk::SampleCountFlags::TYPE_1,
                vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                vk::ImageAspectFlags::COLOR,
            )?;
            let (depth, depth_mem, depth_view) = create_depth_resources(
                &instance,
                physical_device,
                &device,
                swapchain_extent,
                depth_format,
                vk::SampleCountFlags::TYPE_1,
                vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
            )?;
            reflection_history_color[i] = color;
            reflection_history_color_memory[i] = color_mem;
            reflection_history_color_view[i] = color_view;
            reflection_history_depth[i] = depth;
            reflection_history_depth_memory[i] = depth_mem;
            reflection_history_depth_view[i] = depth_view;
        }
        write_reflection_descriptor_sets(
            &device,
            &reflection_descriptor_sets,
            skybox_cubemap.view,
            skybox_cubemap.sampler,
            &reflection_history_color_view,
            &reflection_history_depth_view,
            reflection_color_sampler,
            reflection_depth_sampler,
        );
        write_probe_binding(
            &device,
            &reflection_descriptor_sets,
            skybox_cubemap.view,
            skybox_cubemap.sampler,
        );
        // Eagerly allocate the dynamic light SSBOs (DEFAULT_LIGHT_CAPACITY = 128)
        // so set=1 binding=4 and set=0 binding=2 are always valid before frame 0.
        let mut light_ssbo_buffers =
            [(vk::Buffer::null(), vk::DeviceMemory::null()); MAX_FRAMES_IN_FLIGHT];
        let mut light_ssbo_mapped = [std::ptr::null_mut(); MAX_FRAMES_IN_FLIGHT];
        let light_ssbo_capacity = [DEFAULT_LIGHT_CAPACITY; MAX_FRAMES_IN_FLIGHT];
        let init_light_bytes =
            (DEFAULT_LIGHT_CAPACITY * std::mem::size_of::<LightUniforms>()) as vk::DeviceSize;
        let mut cluster_indices_buffers =
            [(vk::Buffer::null(), vk::DeviceMemory::null()); MAX_FRAMES_IN_FLIGHT];
        let mut cluster_indices_mapped = [std::ptr::null_mut(); MAX_FRAMES_IN_FLIGHT];
        let mut forward_plus_buffers =
            [(vk::Buffer::null(), vk::DeviceMemory::null()); MAX_FRAMES_IN_FLIGHT];
        let mut forward_plus_mapped = [std::ptr::null_mut(); MAX_FRAMES_IN_FLIGHT];
        let init_grid_bytes = (64usize * 8) as vk::DeviceSize;
        let init_idx_bytes =
            ((1 + crate::forward_plus::MAX_CLUSTER_INDICES) * std::mem::size_of::<u32>())
                as vk::DeviceSize;
        for i in 0..MAX_FRAMES_IN_FLIGHT {
            let (lbuf, lmem) = create_buffer(
                &instance,
                physical_device,
                &device,
                init_light_bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )?;
            let lmapped = unsafe {
                device.map_memory(lmem, 0, init_light_bytes, vk::MemoryMapFlags::empty())?
            } as *mut u8;
            unsafe {
                std::ptr::write_bytes(lmapped, 0, init_light_bytes as usize);
            }
            light_ssbo_buffers[i] = (lbuf, lmem);
            light_ssbo_mapped[i] = lmapped;
            write_light_ssbo_binding(
                &device,
                reflection_descriptor_sets[i],
                forward_plus_sets[i],
                lbuf,
            );

            let (gbuf, gmem) = create_buffer(
                &instance,
                physical_device,
                &device,
                init_grid_bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )?;
            let gmapped = unsafe {
                device.map_memory(gmem, 0, init_grid_bytes, vk::MemoryMapFlags::empty())?
            } as *mut u8;
            unsafe {
                std::ptr::write_bytes(gmapped, 0, init_grid_bytes as usize);
                // Sentinel: disabled until first Forward3D dispatch fills the grid.
                let header = std::slice::from_raw_parts_mut(gmapped.cast::<u32>(), 2);
                header[0] = 0;
                header[1] = u32::MAX;
            }
            forward_plus_buffers[i] = (gbuf, gmem);
            forward_plus_mapped[i] = gmapped;

            let (ibuf, imem) = create_buffer(
                &instance,
                physical_device,
                &device,
                init_idx_bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )?;
            let imapped = unsafe {
                device.map_memory(imem, 0, init_idx_bytes, vk::MemoryMapFlags::empty())?
            } as *mut u8;
            unsafe {
                std::ptr::write_bytes(imapped, 0, init_idx_bytes as usize);
            }
            cluster_indices_buffers[i] = (ibuf, imem);
            cluster_indices_mapped[i] = imapped;

            write_cluster_bindings(
                &device,
                reflection_descriptor_sets[i],
                forward_plus_sets[i],
                gbuf,
                ibuf,
            );
            let ubo_info = [vk::DescriptorBufferInfo::default()
                .buffer(frame_ubo_buffers[i])
                .offset(0)
                .range(std::mem::size_of::<FrameUniforms>() as vk::DeviceSize)];
            let ubo_write = [vk::WriteDescriptorSet::default()
                .dst_set(forward_plus_sets[i])
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .buffer_info(&ubo_info)];
            unsafe { device.update_descriptor_sets(&ubo_write, &[]) };
        }
        // Eagerly allocate double-buffered decal SSBOs and cluster buffers (B-156).
        let mut decal_ssbo_buffers =
            [(vk::Buffer::null(), vk::DeviceMemory::null()); MAX_FRAMES_IN_FLIGHT];
        let mut decal_ssbo_mapped = [std::ptr::null_mut(); MAX_FRAMES_IN_FLIGHT];
        let decal_ssbo_capacity = [DEFAULT_DECAL_CAPACITY; MAX_FRAMES_IN_FLIGHT];
        let init_decal_bytes =
            (DEFAULT_DECAL_CAPACITY * std::mem::size_of::<DecalUniforms>()) as vk::DeviceSize;
        let mut decal_grid_buffers =
            [(vk::Buffer::null(), vk::DeviceMemory::null()); MAX_FRAMES_IN_FLIGHT];
        let mut decal_grid_mapped = [std::ptr::null_mut(); MAX_FRAMES_IN_FLIGHT];
        let mut decal_indices_buffers =
            [(vk::Buffer::null(), vk::DeviceMemory::null()); MAX_FRAMES_IN_FLIGHT];
        let mut decal_indices_mapped = [std::ptr::null_mut(); MAX_FRAMES_IN_FLIGHT];
        let init_decal_idx_bytes =
            ((1 + crate::forward_plus::MAX_DECAL_CLUSTER_INDICES) * std::mem::size_of::<u32>())
                as vk::DeviceSize;
        for i in 0..MAX_FRAMES_IN_FLIGHT {
            let (dbuf, dmem) = create_buffer(
                &instance,
                physical_device,
                &device,
                init_decal_bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )?;
            let dmapped = unsafe {
                device.map_memory(dmem, 0, init_decal_bytes, vk::MemoryMapFlags::empty())?
            } as *mut u8;
            unsafe {
                std::ptr::write_bytes(dmapped, 0, init_decal_bytes as usize);
            }
            decal_ssbo_buffers[i] = (dbuf, dmem);
            decal_ssbo_mapped[i] = dmapped;
            write_decal_ssbo_binding(
                &device,
                reflection_descriptor_sets[i],
                forward_plus_sets[i],
                dbuf,
            );

            let (dgbuf, dgmem) = create_buffer(
                &instance,
                physical_device,
                &device,
                init_grid_bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )?;
            let dgmapped = unsafe {
                device.map_memory(dgmem, 0, init_grid_bytes, vk::MemoryMapFlags::empty())?
            } as *mut u8;
            unsafe {
                std::ptr::write_bytes(dgmapped, 0, init_grid_bytes as usize);
                let header = std::slice::from_raw_parts_mut(dgmapped.cast::<u32>(), 2);
                header[0] = 0;
                header[1] = u32::MAX;
            }
            decal_grid_buffers[i] = (dgbuf, dgmem);
            decal_grid_mapped[i] = dgmapped;

            let (dibuf, dimem) = create_buffer(
                &instance,
                physical_device,
                &device,
                init_decal_idx_bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )?;
            let dimapped = unsafe {
                device.map_memory(dimem, 0, init_decal_idx_bytes, vk::MemoryMapFlags::empty())?
            } as *mut u8;
            unsafe {
                std::ptr::write_bytes(dimapped, 0, init_decal_idx_bytes as usize);
            }
            decal_indices_buffers[i] = (dibuf, dimem);
            decal_indices_mapped[i] = dimapped;

            write_decal_cluster_bindings(
                &device,
                reflection_descriptor_sets[i],
                forward_plus_sets[i],
                dgbuf,
                dibuf,
            );
        }
        let mut gi = gi::VulkanGiResources::new(
            &instance,
            physical_device,
            &device,
            &reflection_descriptor_sets,
            &light_ssbo_buffers,
        )?;
        if ray_tracing.supported {
            let _ = gi.ensure_rt_pipeline(&device, ray_tracing.descriptor_set_layout);
        }
        let particles = particles::VulkanParticleResources::new(
            &instance,
            physical_device,
            &device,
            render_pass,
            msaa_samples,
        )?;
        {
            let cmd = begin_single_time_commands(&device, command_pool)?;
            let mut barriers = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT * 2);
            for i in 0..MAX_FRAMES_IN_FLIGHT {
                barriers.push(
                    vk::ImageMemoryBarrier::default()
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(reflection_history_color[i])
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        })
                        .dst_access_mask(vk::AccessFlags::SHADER_READ),
                );
                barriers.push(
                    vk::ImageMemoryBarrier::default()
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(reflection_history_depth[i])
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: vk::ImageAspectFlags::DEPTH,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        })
                        .dst_access_mask(vk::AccessFlags::SHADER_READ),
                );
            }
            unsafe {
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &barriers,
                );
            }
            end_single_time_commands(&device, command_pool, graphics_queue, cmd)?;
        }

        // Upload unified PBR vertex (with tangents) and index buffers (1-element placeholder when empty).
        let mut all_vertices: Vec<VertexPbr> = Vec::with_capacity(total_verts.max(1));
        let mut all_indices: Vec<u32> = Vec::with_capacity(total_indices.max(1));
        let mut mesh_ranges: Vec<(u32, u32)> = Vec::with_capacity(scene.meshes.len());
        let mut mesh_base_vertices: Vec<u32> = Vec::with_capacity(scene.meshes.len());
        let mut mesh_lod_ranges: Vec<Vec<(u32, u32)>> = Vec::with_capacity(scene.meshes.len());
        for mesh in &scene.meshes {
            let base_vertex = all_vertices.len() as u32;
            mesh_base_vertices.push(base_vertex);
            let pbr_verts = generate_pbr_vertices(&mesh.vertices, &mesh.indices);
            all_vertices.extend_from_slice(&pbr_verts);
            let first_index = all_indices.len() as u32;
            if mesh.indices.is_empty() {
                let count = mesh.vertices.len() as u32;
                all_indices.extend(base_vertex..(base_vertex + count));
                mesh_ranges.push((first_index, count));
            } else {
                let count = mesh.indices.len() as u32;
                all_indices.extend(mesh.indices.iter().map(|&idx| base_vertex + idx));
                mesh_ranges.push((first_index, count));
            }
            // LOD index buffers reuse the base vertex range (index-only LODs).
            let mut lod_ranges = Vec::with_capacity(mesh.lods.len());
            for lod in &mesh.lods {
                let lod_first = all_indices.len() as u32;
                let lod_count = lod.indices.len() as u32;
                all_indices.extend(lod.indices.iter().map(|&idx| base_vertex + idx));
                lod_ranges.push((lod_first, lod_count));
            }
            mesh_lod_ranges.push(lod_ranges);
        }
        if all_vertices.is_empty() {
            all_vertices.push(VertexPbr {
                position: [0.0, 0.0, 0.0],
                normal: [0.0, 1.0, 0.0],
                texcoord: [0.0, 0.0],
                tangent: [1.0, 0.0, 0.0, 1.0],
            });
        }
        if all_indices.is_empty() {
            all_indices.push(0);
        }
        let (vertex_buffer, vertex_memory) = upload_device_local_buffer(
            &instance,
            physical_device,
            &device,
            command_pool,
            graphics_queue,
            bytemuck::cast_slice(&all_vertices),
            vk::BufferUsageFlags::VERTEX_BUFFER,
        )?;
        let (index_buffer, index_memory) = upload_device_local_buffer(
            &instance,
            physical_device,
            &device,
            command_pool,
            graphics_queue,
            bytemuck::cast_slice(&all_indices),
            vk::BufferUsageFlags::INDEX_BUFFER,
        )?;

        // Decode textures in parallel and upload with a single batched GPU command buffer
        let decoded_images = decode_scene_images_parallel(&scene.images);
        let (texture_inputs, texture_color_spaces, texture_by_key, texture_names) =
            plan_scene_texture_uploads(scene, decoded_images);
        let identity_instance = InstanceData::from_mat4(Mat4::IDENTITY);
        let (default_instance_buffer, default_instance_memory) = upload_device_local_buffer(
            &instance,
            physical_device,
            &device,
            command_pool,
            graphics_queue,
            bytemuck::bytes_of(&identity_instance),
            vk::BufferUsageFlags::VERTEX_BUFFER,
        )?;
        let default_mat_ubo = MaterialUniforms::default();
        let (default_material_ubo, default_material_ubo_mem) = upload_device_local_buffer(
            &instance,
            physical_device,
            &device,
            command_pool,
            graphics_queue,
            bytemuck::bytes_of(&default_mat_ubo),
            vk::BufferUsageFlags::UNIFORM_BUFFER,
        )?;
        let (default_normal_image, default_normal_memory, default_normal_view) = {
            let mut norm_batch = upload_raw_texture_images(
                &instance,
                physical_device,
                &device,
                command_pool,
                graphics_queue,
                &[DecodedRgba {
                    width: 1,
                    height: 1,
                    pixels: vec![128, 128, 255, 255],
                }],
            )?;
            norm_batch.pop().ok_or_else(|| {
                RendererError::VulkanError("missing default normal texture".to_string())
            })?
        };

        let textures: Vec<Option<VulkanTexture>> = upload_rgba_textures_batch(
            &instance,
            physical_device,
            &device,
            command_pool,
            graphics_queue,
            descriptor_pool,
            descriptor_set_layout,
            shared_sampler,
            &shadow_depth_view,
            shadow_sampler,
            default_normal_view,
            default_material_ubo,
            &frame_ubo_buffers,
            &local_shadow_cube_view,
            local_shadow_sampler,
            &texture_inputs,
            &texture_color_spaces,
        )?
        .into_iter()
        .map(Some)
        .collect();

        let white_view = textures
            .first()
            .and_then(|t| t.as_ref())
            .map(|t| t.view)
            .ok_or_else(|| {
                RendererError::VulkanError("missing default white texture".to_string())
            })?;
        let mut materials: Vec<Option<VulkanMaterial>> = Vec::with_capacity(scene.materials.len());
        for mat in &scene.materials {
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
            let mat_uniforms = resolved.to_uniforms();
            let (ubo_buffer, ubo_memory) = upload_device_local_buffer(
                &instance,
                physical_device,
                &device,
                command_pool,
                graphics_queue,
                bytemuck::bytes_of(&mat_uniforms),
                vk::BufferUsageFlags::UNIFORM_BUFFER,
            )?;
            let albedo_view = resolved
                .albedo_slot
                .and_then(|i| textures.get(i))
                .and_then(|t| t.as_ref())
                .map(|t| t.view)
                .unwrap_or(white_view);
            let normal_view = resolved
                .normal_slot
                .and_then(|i| textures.get(i))
                .and_then(|t| t.as_ref())
                .map(|t| t.view)
                .unwrap_or(default_normal_view);
            let rough_view = resolved
                .roughness_slot
                .and_then(|i| textures.get(i))
                .and_then(|t| t.as_ref())
                .map(|t| t.view)
                .unwrap_or(white_view);
            let metal_view = resolved
                .metallic_slot
                .and_then(|i| textures.get(i))
                .and_then(|t| t.as_ref())
                .map(|t| t.view)
                .unwrap_or(white_view);
            let height_view = resolved
                .height_slot
                .and_then(|i| textures.get(i))
                .and_then(|t| t.as_ref())
                .map(|t| t.view)
                .unwrap_or(white_view);
            let emissive_view = resolved
                .emissive_slot
                .and_then(|i| textures.get(i))
                .and_then(|t| t.as_ref())
                .map(|t| t.view)
                .unwrap_or(white_view);
            let ao_view = resolved
                .ao_slot
                .and_then(|i| textures.get(i))
                .and_then(|t| t.as_ref())
                .map(|t| t.view)
                .unwrap_or(white_view);
            let clearcoat_normal_view = resolved
                .clearcoat_normal_slot
                .and_then(|i| textures.get(i))
                .and_then(|t| t.as_ref())
                .map(|t| t.view)
                .unwrap_or(default_normal_view);

            let ds_layouts = [descriptor_set_layout; MAX_FRAMES_IN_FLIGHT];
            let ds_alloc = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(descriptor_pool)
                .set_layouts(&ds_layouts);
            let ds_vec = unsafe { device.allocate_descriptor_sets(&ds_alloc)? };
            let descriptor_sets = [ds_vec[0], ds_vec[1]];
            write_pbr_descriptor_sets(
                &device,
                &descriptor_sets,
                shared_sampler,
                &shadow_depth_view,
                shadow_sampler,
                albedo_view,
                normal_view,
                rough_view,
                metal_view,
                height_view,
                emissive_view,
                ao_view,
                clearcoat_normal_view,
                &frame_ubo_buffers,
                ubo_buffer,
                &local_shadow_cube_view,
                local_shadow_sampler,
            );
            materials.push(Some(VulkanMaterial {
                ubo_buffer,
                ubo_memory,
                descriptor_sets,
                views: [
                    albedo_view,
                    normal_view,
                    rough_view,
                    metal_view,
                    height_view,
                    emissive_view,
                    ao_view,
                    clearcoat_normal_view,
                ],
            }));
        }

        let mut mesh_infos = Vec::with_capacity(scene.meshes.len());
        let mut custom_mesh_buffers = Vec::with_capacity(scene.meshes.len());
        let mut instance_buffers = Vec::with_capacity(scene.meshes.len());
        for (i, mesh) in scene.meshes.iter().enumerate() {
            let (first_index, index_count) = mesh_ranges[i];
            let mat = scene.materials.get(mesh.material_index);
            let mat_opt = if mat.is_some() {
                Some(mesh.material_index)
            } else {
                None
            };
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
                first_index,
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
                lod_ranges: mesh_lod_ranges[i].clone(),
            });
            custom_mesh_buffers.push(None);
            instance_buffers.push(None);
        }
        let mesh_instance_cpu = vec![None; scene.meshes.len()];

        let initial_matrices: Vec<Mat4> = scene.meshes.iter().map(|m| *m.matrix.borrow()).collect();
        let initial_normal_cols: Vec<[[f32; 4]; 3]> = initial_matrices
            .iter()
            .copied()
            .map(compute_normal_matrix_cols)
            .collect();
        let visible_meshes = Vec::with_capacity(scene.meshes.len());

        let post_resources = if hdr_target {
            let depth_src_views = [
                ssr_depth_resolve_view[0].unwrap_or(depth_view[0]),
                ssr_depth_resolve_view[1].unwrap_or(depth_view[1]),
            ];
            PostProcessResources::create(
                &instance,
                physical_device,
                &device,
                command_pool,
                graphics_queue,
                swapchain_extent,
                color_format,
                depth_format,
                &hdr_color_view,
                &depth_src_views,
                pipeline_layout,
                &shader.vertex_spv,
            )
            .ok()
        } else {
            None
        };

        let gpu_cull = cull::GpuCullResources::create(
            &instance,
            physical_device,
            &device,
            command_pool,
            graphics_queue,
        )
        .ok();
        let hiz_depth_views = [
            ssr_depth_resolve_view[0].unwrap_or(depth_view[0]),
            ssr_depth_resolve_view[1].unwrap_or(depth_view[1]),
        ];
        let hiz = cull::HizResources::create(
            &instance,
            physical_device,
            &device,
            swapchain_extent,
            &hiz_depth_views,
        )
        .ok();

        let initial_perm_key = crate::shader::ShaderPermutationKey::new(0, 1, false, true);
        let mut shader_permutation_cache =
            crate::shader::ShaderPermutationCache::<CachedShaderModules>::with_default_capacity();
        if let (Ok(vm), Ok(fm)) = (
            create_shader_module(&device, &shader.vertex_spv),
            create_shader_module(&device, &shader.fragment_spv),
        ) {
            shader_permutation_cache.insert(
                initial_perm_key,
                CachedShaderModules {
                    vert_module: vm,
                    frag_module: fm,
                },
            );
        }

        Ok((
            Self {
                _entry: entry,
                instance,
                surface_loader,
                surface,
                physical_device,
                device,
                graphics_queue,
                queue_family_index,
                adapter_name,
                last_error,
                debug_utils,
                headless_target,
                fixed_dt: headless_cfg.and_then(|c| c.fixed_dt),
                swapchain_loader,
                swapchain,
                swapchain_format,
                swapchain_extent,
                swapchain_image_layouts: vec![vk::ImageLayout::UNDEFINED; swapchain_images.len()],
                swapchain_images,
                swapchain_image_views,
                hdr_target,
                hdr_format: color_format,
                hdr_color_image,
                hdr_color_memory,
                hdr_color_view,
                tonemapping_enabled: true,
                tonemap_mode: TonemapMode::Aces,
                exposure: 1.0,
                bloom_config: BloomConfig::default(),
                ssao_config: SsaoConfig::default(),
                fog_config: FogConfig::default(),
                fxaa_config: FxaaConfig::default(),
                lut_config: LutConfig::default(),
                dof_config: DepthOfFieldConfig::default(),
                motion_blur_config: MotionBlurConfig::default(),
                prev_view_proj: [Mat4::IDENTITY; MAX_FRAMES_IN_FLIGHT],
                prev_view_proj_valid: [false; MAX_FRAMES_IN_FLIGHT],
                oit_enabled: false,
                post_chain: default_post_chain(),
                post_resources,
                reflection_probes: Vec::new(),
                probe_uniform_dirty: true,
                probe_render_pass: vk::RenderPass::null(),
                probe_face_image: vk::Image::null(),
                probe_face_memory: vk::DeviceMemory::null(),
                probe_face_view: vk::ImageView::null(),
                probe_depth: (
                    vk::Image::null(),
                    vk::DeviceMemory::null(),
                    vk::ImageView::null(),
                ),
                probe_pipeline_layout: vk::PipelineLayout::null(),
                probe_pipeline: vk::Pipeline::null(),
                probe_framebuffers: [vk::Framebuffer::null(); 6],
                selected_lod_ranges: Vec::new(),
                auto_instancing_enabled: true,
                auto_instance_buffers: [(
                    vk::Buffer::null(),
                    vk::DeviceMemory::null(),
                    std::ptr::null_mut(),
                ); MAX_FRAMES_IN_FLIGHT],
                auto_instance_capacity: [0; MAX_FRAMES_IN_FLIGHT],
                draw_indirect_count_supported,
                multi_draw_indirect_supported,
                draw_indirect_first_instance_supported,
                gpu_culling_enabled: true,
                gpu_cull,
                hiz_culling_enabled: true,
                hiz,
                gpu_cull_objects_scratch: Vec::new(),
                mesh_bounds: scene.meshes.iter().map(|m| (m.center, m.radius)).collect(),
                mesh_lod_ranges: mesh_ranges
                    .iter()
                    .copied()
                    .zip(mesh_lod_ranges.iter().cloned())
                    .collect(),
                framebuffers,
                overlay_framebuffers,
                msaa_samples,
                msaa_color_image,
                msaa_color_memory,
                msaa_color_view,
                depth_format,
                depth_image,
                depth_memory,
                depth_view,
                render_pass,
                overlay_render_pass,
                descriptor_set_layout,
                pipeline_layout,
                graphics_pipeline,
                graphics_pipeline_double_sided,
                blend_pipeline,
                shader_permutation_cache,
                last_permutation_key: Some(initial_perm_key),
                active_shader_vert_spv: shader.vertex_spv.clone(),
                active_shader_frag_spv: shader.fragment_spv.clone(),
                command_pool,
                command_buffers,
                image_available_semaphores,
                render_finished_semaphores,
                in_flight_fences,
                images_in_flight,
                current_frame: 0,
                vertex_buffer,
                vertex_memory,
                index_buffer,
                index_memory,
                frame_ubo_buffers,
                frame_ubo_memories,
                frame_ubo_mapped,
                descriptor_pool,
                shared_sampler,
                anisotropy_supported: anisotropy_enabled,
                device_max_anisotropy,
                device_max_lod_bias,
                backend_capabilities,
                sampler_config,
                default_normal_image,
                default_normal_memory,
                default_normal_view,
                default_material_ubo,
                default_material_ubo_mem,
                default_instance_buffer,
                default_instance_memory,
                textures,
                materials,
                transparent_scratch: Vec::new(),
                custom_mesh_buffers,
                instance_buffers,
                retired_buffers: [Vec::new(), Vec::new()],
                retired_textures: [Vec::new(), Vec::new()],
                retired_materials: [Vec::new(), Vec::new()],
                shadow_depth_format,
                shadow_render_pass,
                shadow_depth_image,
                shadow_depth_memory,
                shadow_depth_view,
                shadow_layer_views,
                shadow_sampler,
                shadow_framebuffers,
                local_lights_enabled: true,
                light_table: LightTable::with_capacity(MAX_LIGHTS),
                dir_light_table: DirectionalLightTable::with_default_sun(),
                shadow_cascades: 3,
                last_cascade_count: [0; MAX_FRAMES_IN_FLIGHT],
                last_cascade_matrices: [[Mat4::IDENTITY; MAX_SHADOW_CASCADES]; MAX_FRAMES_IN_FLIGHT],
                shadow_descriptor_set_layout,
                shadow_descriptor_sets,
                shadow_pipeline_layout,
                shadow_pipeline,
                shadow_pipeline_double_sided,
                local_light_shadows_enabled: true,
                local_shadow_depth_format: shadow_depth_format,
                local_shadow_image,
                local_shadow_memory,
                local_shadow_cube_view,
                local_shadow_layer_views,
                local_shadow_sampler,
                local_shadow_framebuffers: [Vec::new(), Vec::new()],
                local_shadow_layer_capacity: 0,
                skybox_vertex_buffer,
                skybox_vertex_memory,
                skybox_index_buffer,
                skybox_index_memory,
                skybox_descriptor_set_layout,
                skybox_pipeline_layout,
                skybox_pipeline,
                skybox_cubemap,
                skybox_enabled: true,
                skybox_has_cubemap,
                shadows_enabled: true,
                ray_tracing,
                mesh_instance_cpu,
                reflections_enabled: true,
                reflections_history_valid: false,
                swapchain_transfer_src,
                reflection_descriptor_set_layout,
                reflection_descriptor_sets,
                reflection_color_sampler,
                reflection_depth_sampler,
                reflection_history_color,
                reflection_history_color_memory,
                reflection_history_color_view,
                reflection_history_depth,
                reflection_history_depth_memory,
                reflection_history_depth_view,
                reflection_history_layout_ready: [true; MAX_FRAMES_IN_FLIGHT],
                ssr_depth_resolve_image,
                ssr_depth_resolve_memory,
                ssr_depth_resolve_view,
                forward_plus_enabled: true,
                forward_plus_set_layout,
                forward_plus_pool,
                forward_plus_sets,
                forward_plus_pipeline_layout,
                forward_plus_pipeline,
                forward_plus_buffers,
                forward_plus_mapped,
                forward_plus_capacity: [init_grid_bytes as usize; MAX_FRAMES_IN_FLIGHT],
                cluster_indices_buffers,
                cluster_indices_mapped,
                forward_plus_tiles: (1, 1),
                light_ssbo_buffers,
                light_ssbo_mapped,
                light_ssbo_capacity,
                light_pack_scratch: Vec::with_capacity(DEFAULT_LIGHT_CAPACITY),
                decals_enabled: true,
                decal_table: DecalTable::with_capacity(MAX_DECALS),
                decal_ssbo_buffers,
                decal_ssbo_mapped,
                decal_ssbo_capacity,
                decal_grid_buffers,
                decal_grid_mapped,
                decal_grid_capacity: [init_grid_bytes as usize; MAX_FRAMES_IN_FLIGHT],
                decal_indices_buffers,
                decal_indices_mapped,
                decal_pack_scratch: Vec::with_capacity(DEFAULT_DECAL_CAPACITY),
                gi,
                particles,
                last_particle_instant: None,
                skin_descriptor_set_layout,
                skin_descriptor_pool,
                skin_descriptor_sets,
                skin_palette_buffers,
                skin_palette_caps,
                skin_influence_buffers,
                skin_influence_caps,
                mesh_skin_influences: vec![None; scene.meshes.len()],
                mesh_skin_indices: vec![0; scene.meshes.len()],
                mesh_base_vertices,
                skin_palettes: Vec::new(),
                skin_slot_ranges: vec![None; scene.meshes.len()],
                skin_influences_dirty: [false; MAX_FRAMES_IN_FLIGHT],
                skin_palettes_dirty: [false; MAX_FRAMES_IN_FLIGHT],
                morph_params_stride: morph_gpu.params_stride,
                morph_params_buffers: morph_gpu.params_buffers,
                morph_params_caps: morph_gpu.params_caps,
                morph_delta_buffers: morph_gpu.delta_buffers,
                morph_delta_caps: morph_gpu.delta_caps,
                morph_weight_buffers: morph_gpu.weight_buffers,
                morph_weight_caps: morph_gpu.weight_caps,
                mesh_morph_data: vec![None; scene.meshes.len()],
                mesh_morph_weights: vec![Vec::new(); scene.meshes.len()],
                mesh_morph_dyn_offsets: vec![0; scene.meshes.len()],
                morph_dirty: [false; MAX_FRAMES_IN_FLIGHT],
                morph_weights_dirty: [false; MAX_FRAMES_IN_FLIGHT],
                overlay_pipeline_layout,
                overlay_depth_line_pipeline,
                overlay_xray_line_pipeline,
                overlay_xray_tri_pipeline,
                overlay_vertex_buffers,
                overlay_vertex_memories,
                overlay_vertex_mapped,
                overlay_vertex_caps: [INITIAL_OVERLAY_VERTEX_CAP; MAX_FRAMES_IN_FLIGHT],
                overlay_batch: OverlayBatch::new(),
                selected_mesh_indices: Vec::new(),
                overlay_scratch: Vec::new(),
                shadow_dirty: [true; MAX_FRAMES_IN_FLIGHT],
                swapchain_dirty: false,
                last_light_pos: [Vec3::ZERO; MAX_FRAMES_IN_FLIGHT],
                last_light_space_matrix: [Mat4::IDENTITY; MAX_FRAMES_IN_FLIGHT],
                last_mesh_matrices: initial_matrices,
                last_mesh_normal_cols: initial_normal_cols,
                cached_scene_bounds: BoundingSphere {
                    center: Vec3::ZERO,
                    radius: 0.0,
                },
                cull_scratch: CullScratch::default(),
                visible_meshes,
                active_shader_name: shader.name.clone(),
                active_shader_vert_hash: hash_spirv_words(&shader.vertex_spv),
                active_shader_frag_hash: hash_spirv_words(&shader.fragment_spv),
                active_shadow_vert_hash: hash_spirv_words(&shader.shadow_vertex_spv),
                active_skybox_vert_hash: hash_spirv_words(&shader.skybox_vertex_spv),
                active_skybox_frag_hash: hash_spirv_words(&shader.skybox_fragment_spv),
                _renderer_guard: renderer_guard,
            },
            SceneGpuInit {
                mesh_infos,
                texture_by_key,
                texture_names,
            },
        ))
    }

    fn recreate_swapchain(&mut self, w: u32, h: u32) -> Result<bool, RendererError> {
        if w == 0 || h == 0 {
            return Ok(false);
        }

        unsafe {
            self.device.device_wait_idle()?;
            for &fb in &self.framebuffers {
                self.device.destroy_framebuffer(fb, None);
            }
            for &fb in &self.overlay_framebuffers {
                self.device.destroy_framebuffer(fb, None);
            }
            for &iv in &self.swapchain_image_views {
                self.device.destroy_image_view(iv, None);
            }
            for i in 0..MAX_FRAMES_IN_FLIGHT {
                if let Some(view) = self.msaa_color_view[i].take() {
                    self.device.destroy_image_view(view, None);
                }
                if let Some(img) = self.msaa_color_image[i].take() {
                    self.device.destroy_image(img, None);
                }
                if let Some(mem) = self.msaa_color_memory[i].take() {
                    self.device.free_memory(mem, None);
                }
                self.device.destroy_image_view(self.depth_view[i], None);
                self.device.destroy_image(self.depth_image[i], None);
                self.device.free_memory(self.depth_memory[i], None);
                if let Some(view) = self.ssr_depth_resolve_view[i].take() {
                    self.device.destroy_image_view(view, None);
                }
                if let Some(img) = self.ssr_depth_resolve_image[i].take() {
                    self.device.destroy_image(img, None);
                }
                if let Some(mem) = self.ssr_depth_resolve_memory[i].take() {
                    self.device.free_memory(mem, None);
                }
            }
        }
        self.destroy_reflection_history();

        let (swapchain, format, extent, images, transfer_src, transfer_dst) =
            if let Some(hl_old) = self.headless_target.take() {
                unsafe {
                    self.device.unmap_memory(hl_old.readback_memory);
                    self.device.destroy_buffer(hl_old.readback_buffer, None);
                    self.device.free_memory(hl_old.readback_memory, None);
                    self.device.destroy_image(hl_old.color_image, None);
                    self.device.free_memory(hl_old.color_memory, None);
                }
                let extent = vk::Extent2D {
                    width: w.max(1),
                    height: h.max(1),
                };
                let rfmt = match hl_old.color_format {
                    vk::Format::R8G8B8A8_UNORM | vk::Format::B8G8R8A8_UNORM => {
                        crate::capture::ReadbackFormat::Rgba8Unorm
                    }
                    _ => crate::capture::ReadbackFormat::Rgba8Srgb,
                };
                let hl = create_headless_target(
                    &self.instance,
                    self.physical_device,
                    &self.device,
                    extent,
                    rfmt,
                )?;
                let fmt = hl.color_format;
                let img = hl.color_image;
                self.headless_target = Some(hl);
                (vk::SwapchainKHR::null(), fmt, extent, vec![img], true, true)
            } else {
                let old_swapchain = self.swapchain;
                let scl = self.swapchain_loader.as_ref().unwrap();
                let sl = self.surface_loader.as_ref().unwrap();
                let res = create_swapchain(
                    sl,
                    scl,
                    self.physical_device,
                    self.surface,
                    w,
                    h,
                    old_swapchain,
                )?;
                unsafe {
                    scl.destroy_swapchain(old_swapchain, None);
                }
                res
            };

        if images.len() != self.render_finished_semaphores.len() {
            let semaphore_info = vk::SemaphoreCreateInfo::default();
            unsafe {
                for &sem in &self.render_finished_semaphores {
                    self.device.destroy_semaphore(sem, None);
                }
            }
            let mut sems = Vec::with_capacity(images.len());
            for _ in 0..images.len() {
                sems.push(unsafe { self.device.create_semaphore(&semaphore_info, None)? });
            }
            self.render_finished_semaphores = sems;
        }

        self.swapchain = swapchain;
        self.swapchain_format = format;
        self.swapchain_extent = extent;
        self.swapchain_image_layouts = vec![vk::ImageLayout::UNDEFINED; images.len()];
        self.images_in_flight = vec![vk::Fence::null(); images.len()];
        self.swapchain_images = images;
        self.swapchain_transfer_src = transfer_src;
        // HDR targeting is decided once at surface creation; surface usage flags
        // are stable for the lifetime of the surface.
        let _ = transfer_dst;
        self.reflections_history_valid = false;
        self.swapchain_image_views = if let Some(hl) = self.headless_target.as_ref() {
            vec![hl.color_view]
        } else {
            create_swapchain_image_views(
                &self.device,
                &self.swapchain_images,
                self.swapchain_format,
            )?
        };
        self.destroy_reflection_history();
        let depth_usage = if self.msaa_samples == vk::SampleCountFlags::TYPE_1 {
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                | vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::TRANSFER_SRC
        } else {
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
        };
        for i in 0..MAX_FRAMES_IN_FLIGHT {
            if self.hdr_target {
                unsafe {
                    if self.hdr_color_view[i] != vk::ImageView::null() {
                        self.device.destroy_image_view(self.hdr_color_view[i], None);
                    }
                    if self.hdr_color_image[i] != vk::Image::null() {
                        self.device.destroy_image(self.hdr_color_image[i], None);
                    }
                    if self.hdr_color_memory[i] != vk::DeviceMemory::null() {
                        self.device.free_memory(self.hdr_color_memory[i], None);
                    }
                }
                let (img, mem, view) = create_image_and_view(
                    &self.instance,
                    self.physical_device,
                    &self.device,
                    self.swapchain_extent,
                    self.hdr_format,
                    vk::SampleCountFlags::TYPE_1,
                    vk::ImageUsageFlags::COLOR_ATTACHMENT
                        | vk::ImageUsageFlags::TRANSFER_SRC
                        | vk::ImageUsageFlags::TRANSFER_DST
                        | vk::ImageUsageFlags::SAMPLED
                        | vk::ImageUsageFlags::STORAGE,
                    vk::ImageAspectFlags::COLOR,
                )?;
                self.hdr_color_image[i] = img;
                self.hdr_color_memory[i] = mem;
                self.hdr_color_view[i] = view;
            }
            if self.msaa_samples != vk::SampleCountFlags::TYPE_1 {
                let (img, mem, view) = create_image_and_view(
                    &self.instance,
                    self.physical_device,
                    &self.device,
                    self.swapchain_extent,
                    self.hdr_format,
                    self.msaa_samples,
                    vk::ImageUsageFlags::COLOR_ATTACHMENT,
                    vk::ImageAspectFlags::COLOR,
                )?;
                self.msaa_color_image[i] = Some(img);
                self.msaa_color_memory[i] = Some(mem);
                self.msaa_color_view[i] = Some(view);
            }
            let (dimg, dmem, dview) = create_depth_resources(
                &self.instance,
                self.physical_device,
                &self.device,
                self.swapchain_extent,
                self.depth_format,
                self.msaa_samples,
                depth_usage,
            )?;
            self.depth_image[i] = dimg;
            self.depth_memory[i] = dmem;
            self.depth_view[i] = dview;
            if self.msaa_samples != vk::SampleCountFlags::TYPE_1 {
                let (rimg, rmem, rview) = create_depth_resources(
                    &self.instance,
                    self.physical_device,
                    &self.device,
                    self.swapchain_extent,
                    self.depth_format,
                    vk::SampleCountFlags::TYPE_1,
                    vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                        | vk::ImageUsageFlags::SAMPLED
                        | vk::ImageUsageFlags::TRANSFER_SRC,
                )?;
                self.ssr_depth_resolve_image[i] = Some(rimg);
                self.ssr_depth_resolve_memory[i] = Some(rmem);
                self.ssr_depth_resolve_view[i] = Some(rview);
            }
        }
        self.create_reflection_history()?;
        self.framebuffers.clear();
        self.overlay_framebuffers.clear();
        if self.hdr_target {
            for i in 0..MAX_FRAMES_IN_FLIGHT {
                self.framebuffers.extend(create_framebuffers(
                    &self.device,
                    self.render_pass,
                    &[self.hdr_color_view[i]],
                    self.msaa_color_view[i],
                    self.depth_view[i],
                    self.ssr_depth_resolve_view[i],
                    self.swapchain_extent,
                )?);
                self.overlay_framebuffers.extend(create_framebuffers(
                    &self.device,
                    self.overlay_render_pass,
                    &[self.hdr_color_view[i]],
                    None,
                    self.ssr_depth_resolve_view[i].unwrap_or(self.depth_view[i]),
                    None,
                    self.swapchain_extent,
                )?);
            }
        } else {
            self.framebuffers = create_framebuffers(
                &self.device,
                self.render_pass,
                &self.swapchain_image_views,
                self.msaa_color_view[0],
                self.depth_view[0],
                self.ssr_depth_resolve_view[0],
                self.swapchain_extent,
            )?;
            self.overlay_framebuffers = create_framebuffers(
                &self.device,
                self.overlay_render_pass,
                &self.swapchain_image_views,
                None,
                self.ssr_depth_resolve_view[0].unwrap_or(self.depth_view[0]),
                None,
                self.swapchain_extent,
            )?;
        }
        self.write_reflection_descriptors();
        self.write_probe_descriptor();
        let depth_src_views = [
            self.ssr_depth_resolve_view[0].unwrap_or(self.depth_view[0]),
            self.ssr_depth_resolve_view[1].unwrap_or(self.depth_view[1]),
        ];
        if let Some(post) = self.post_resources.as_mut() {
            post.rebuild(
                &self.instance,
                self.physical_device,
                &self.device,
                self.swapchain_extent,
                self.hdr_format,
                &self.hdr_color_view,
                &depth_src_views,
            )?;
        }
        if let Some(hiz) = self.hiz.as_mut() {
            let _ = hiz.rebuild(
                &self.instance,
                self.physical_device,
                &self.device,
                self.swapchain_extent,
                &depth_src_views,
            );
        }

        Ok(true)
    }

    /// Destroys the local shadow atlas resources (must be called outside a
    /// frame; callers are expected to have waited for device idle).
    fn destroy_local_shadow_resources(&mut self) {
        unsafe {
            for f in 0..MAX_FRAMES_IN_FLIGHT {
                for fb in self.local_shadow_framebuffers[f].drain(..) {
                    if fb != vk::Framebuffer::null() {
                        self.device.destroy_framebuffer(fb, None);
                    }
                }
                for view in self.local_shadow_layer_views[f].drain(..) {
                    self.device.destroy_image_view(view, None);
                }
                if self.local_shadow_cube_view[f] != vk::ImageView::null() {
                    self.device
                        .destroy_image_view(self.local_shadow_cube_view[f], None);
                    self.local_shadow_cube_view[f] = vk::ImageView::null();
                }
                if self.local_shadow_image[f] != vk::Image::null() {
                    self.device.destroy_image(self.local_shadow_image[f], None);
                    self.local_shadow_image[f] = vk::Image::null();
                }
                if self.local_shadow_memory[f] != vk::DeviceMemory::null() {
                    self.device.free_memory(self.local_shadow_memory[f], None);
                    self.local_shadow_memory[f] = vk::DeviceMemory::null();
                }
            }
        }
        self.local_shadow_layer_capacity = 0;
    }

    /// (Re)creates the local shadow cube atlas with `layers` cube faces
    /// (rounded up to a multiple of 6) and refreshes the lit descriptor set
    /// binding for it.
    fn recreate_local_shadow_resources(&mut self, layers: u32) -> Result<(), RendererError> {
        unsafe {
            self.device.device_wait_idle()?;
        }
        self.destroy_local_shadow_resources();
        let extent = vk::Extent2D {
            width: LOCAL_SHADOW_MAP_SIZE,
            height: LOCAL_SHADOW_MAP_SIZE,
        };
        for f in 0..MAX_FRAMES_IN_FLIGHT {
            let (image, memory, cube_view, layer_views) = create_local_shadow_resources(
                &self.instance,
                self.physical_device,
                &self.device,
                extent,
                self.local_shadow_depth_format,
                layers,
            )?;
            self.local_shadow_image[f] = image;
            self.local_shadow_memory[f] = memory;
            self.local_shadow_cube_view[f] = cube_view;
            self.local_shadow_layer_views[f] = layer_views;
            for view in &self.local_shadow_layer_views[f] {
                let fb_info = vk::FramebufferCreateInfo::default()
                    .render_pass(self.shadow_render_pass)
                    .attachments(std::slice::from_ref(view))
                    .width(LOCAL_SHADOW_MAP_SIZE)
                    .height(LOCAL_SHADOW_MAP_SIZE)
                    .layers(1);
                let fb = unsafe { self.device.create_framebuffer(&fb_info, None)? };
                self.local_shadow_framebuffers[f].push(fb);
            }
        }
        let rounded_layers = round_local_shadow_layers(layers).max(6);
        transition_depth_layers_to_shader_read(
            &self.device,
            self.command_pool,
            self.graphics_queue,
            &self.local_shadow_image,
            rounded_layers,
        )?;
        self.local_shadow_layer_capacity = round_local_shadow_layers(layers);
        self.write_local_shadow_descriptors();
        Ok(())
    }

    /// Rewrites the `localShadowCube` binding (set 0, binding 7) on every live
    /// material and texture descriptor set with the per-frame cube-array view + sampler.
    fn write_local_shadow_descriptors(&mut self) {
        if self.local_shadow_cube_view[0] == vk::ImageView::null() {
            return;
        }
        let infos = [
            [vk::DescriptorImageInfo::default()
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .image_view(self.local_shadow_cube_view[0])
                .sampler(self.local_shadow_sampler)],
            [vk::DescriptorImageInfo::default()
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .image_view(self.local_shadow_cube_view[1])
                .sampler(self.local_shadow_sampler)],
        ];
        let mut writes = Vec::new();
        for slot in self.materials.iter().flatten() {
            for (i, &set) in slot.descriptor_sets.iter().enumerate() {
                writes.push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(LOCAL_SHADOW_BINDING)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(&infos[i]),
                );
            }
        }
        for slot in self.textures.iter().flatten() {
            for (i, &set) in slot.descriptor_sets.iter().enumerate() {
                writes.push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(LOCAL_SHADOW_BINDING)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(&infos[i]),
                );
            }
        }
        unsafe { self.device.update_descriptor_sets(&writes, &[]) };
    }

    fn current_permutation_key(&self) -> crate::shader::ShaderPermutationKey {
        crate::shader::ShaderPermutationKey::new(
            if self.local_lights_enabled {
                self.light_table.len()
            } else {
                0
            },
            self.shadow_cascades,
            self.ray_tracing.active() && self.active_shader_name == "default",
            self.tonemapping_enabled,
        )
    }

    fn ensure_permutation_cached(&mut self, key: crate::shader::ShaderPermutationKey) {
        if self.shader_permutation_cache.get(&key).is_some() {
            return;
        }
        if self.active_shader_vert_spv.is_empty() || self.active_shader_frag_spv.is_empty() {
            return;
        }
        let Ok(vm) = create_shader_module(&self.device, &self.active_shader_vert_spv) else {
            return;
        };
        let fm = match create_shader_module(&self.device, &self.active_shader_frag_spv) {
            Ok(m) => m,
            Err(_) => {
                unsafe { self.device.destroy_shader_module(vm, None) };
                return;
            }
        };
        if let Some((_, evicted)) = self.shader_permutation_cache.insert(
            key,
            CachedShaderModules {
                vert_module: vm,
                frag_module: fm,
            },
        ) {
            unsafe {
                self.device.destroy_shader_module(evicted.frag_module, None);
                self.device.destroy_shader_module(evicted.vert_module, None);
            }
        }
    }

    fn ensure_shader(&mut self, shader: &Shader) -> Result<(), RendererError> {
        let vert_hash = hash_spirv_words(&shader.vertex_spv);
        let frag_hash = hash_spirv_words(&shader.fragment_spv);
        let shadow_vert_hash = hash_spirv_words(&shader.shadow_vertex_spv);
        let sky_vert_hash = hash_spirv_words(&shader.skybox_vertex_spv);
        let sky_frag_hash = hash_spirv_words(&shader.skybox_fragment_spv);

        let main_unchanged = self.active_shader_name == shader.name
            && self.active_shader_vert_hash == vert_hash
            && self.active_shader_frag_hash == frag_hash;
        let shadow_unchanged = self.active_shadow_vert_hash == shadow_vert_hash;
        let skybox_unchanged = self.active_skybox_vert_hash == sky_vert_hash
            && self.active_skybox_frag_hash == sky_frag_hash;
        if main_unchanged && shadow_unchanged && skybox_unchanged {
            return Ok(());
        }
        unsafe {
            self.device.device_wait_idle()?;
        }
        if !main_unchanged {
            unsafe {
                self.device.destroy_pipeline(self.blend_pipeline, None);
                self.device
                    .destroy_pipeline(self.graphics_pipeline_double_sided, None);
                self.device.destroy_pipeline(self.graphics_pipeline, None);
                self.device
                    .destroy_pipeline_layout(self.pipeline_layout, None);
                for entry in self.shader_permutation_cache.drain_values() {
                    self.device.destroy_shader_module(entry.frag_module, None);
                    self.device.destroy_shader_module(entry.vert_module, None);
                }
            }
            let vert_mod = create_shader_module(&self.device, &shader.vertex_spv)?;
            let frag_mod = match create_shader_module(&self.device, &shader.fragment_spv) {
                Ok(m) => m,
                Err(err) => {
                    unsafe { self.device.destroy_shader_module(vert_mod, None) };
                    return Err(err);
                }
            };
            let (
                pipeline_layout,
                graphics_pipeline,
                graphics_pipeline_double_sided,
                blend_pipeline,
            ) = match create_main_pipeline_with_modules(
                    &self.device,
                    self.render_pass,
                    self.descriptor_set_layout,
                    self.reflection_descriptor_set_layout,
                    self.forward_plus_set_layout,
                    self.skin_descriptor_set_layout,
                    self.msaa_samples,
                    vert_mod,
                    frag_mod,
                ) {
                    Ok(p) => p,
                    Err(err) => {
                        unsafe {
                            self.device.destroy_shader_module(frag_mod, None);
                            self.device.destroy_shader_module(vert_mod, None);
                        }
                        return Err(err);
                    }
                };
            let perm_key = self.current_permutation_key();
            if let Some((_, evicted)) = self.shader_permutation_cache.insert(
                perm_key,
                CachedShaderModules {
                    vert_module: vert_mod,
                    frag_module: frag_mod,
                },
            ) {
                unsafe {
                    self.device.destroy_shader_module(evicted.frag_module, None);
                    self.device.destroy_shader_module(evicted.vert_module, None);
                }
            }
            self.last_permutation_key = Some(perm_key);
            self.active_shader_vert_spv = shader.vertex_spv.clone();
            self.active_shader_frag_spv = shader.fragment_spv.clone();
            self.pipeline_layout = pipeline_layout;
            self.graphics_pipeline = graphics_pipeline;
            self.graphics_pipeline_double_sided = graphics_pipeline_double_sided;
            self.blend_pipeline = blend_pipeline;
            self.active_shader_name = shader.name.clone();
            self.active_shader_vert_hash = vert_hash;
            self.active_shader_frag_hash = frag_hash;
        }
        if !shadow_unchanged {
            unsafe {
                self.device
                    .destroy_pipeline(self.shadow_pipeline_double_sided, None);
                self.device.destroy_pipeline(self.shadow_pipeline, None);
                self.device
                    .destroy_pipeline_layout(self.shadow_pipeline_layout, None);
            }
            let (shadow_layout, shadow_pipeline, shadow_pipeline_double_sided) =
                create_shadow_graphics_pipeline(
                    &self.device,
                    self.shadow_render_pass,
                    self.shadow_descriptor_set_layout,
                    self.skin_descriptor_set_layout,
                    shader,
                )?;
            self.shadow_pipeline_layout = shadow_layout;
            self.shadow_pipeline = shadow_pipeline;
            self.shadow_pipeline_double_sided = shadow_pipeline_double_sided;
            self.active_shadow_vert_hash = shadow_vert_hash;
            self.shadow_dirty = [true; MAX_FRAMES_IN_FLIGHT];
        }
        if !skybox_unchanged {
            unsafe {
                self.device.destroy_pipeline(self.skybox_pipeline, None);
                self.device
                    .destroy_pipeline_layout(self.skybox_pipeline_layout, None);
            }
            let (skybox_layout, skybox_pipeline) = create_skybox_pipeline(
                &self.device,
                self.render_pass,
                self.skybox_descriptor_set_layout,
                self.msaa_samples,
                shader,
            )?;
            self.skybox_pipeline_layout = skybox_layout;
            self.skybox_pipeline = skybox_pipeline;
            self.active_skybox_vert_hash = sky_vert_hash;
            self.active_skybox_frag_hash = sky_frag_hash;
        }
        Ok(())
    }


    fn set_skybox_cubemap(&mut self, size: u32, pixels: &[u8]) -> Result<(), RendererError> {
        unsafe {
            self.device.device_wait_idle()?;
        }
        let (image, memory, view) = create_and_upload_cubemap_image(
            &self.instance,
            self.physical_device,
            &self.device,
            self.command_pool,
            self.graphics_queue,
            size,
            pixels,
        )?;
        unsafe {
            self.device
                .destroy_image_view(self.skybox_cubemap.view, None);
            self.device.destroy_image(self.skybox_cubemap.image, None);
            self.device.free_memory(self.skybox_cubemap.memory, None);
        }
        self.skybox_cubemap.image = image;
        self.skybox_cubemap.memory = memory;
        self.skybox_cubemap.view = view;
        self.skybox_cubemap.mip_levels = ibl_mip_count(size);
        // The replacement upload brings its own prefiltered IBL chain, so widen
        // the sampler's LOD range to match it.
        self.refresh_skybox_ibl_sampler(size)?;
        update_skybox_descriptor_sets(
            &self.device,
            &self.skybox_cubemap.descriptor_sets,
            view,
            self.skybox_cubemap.sampler,
            &self.frame_ubo_buffers,
        );
        self.skybox_has_cubemap = true;
        self.skybox_enabled = true;
        self.write_reflection_descriptors();
        Ok(())
    }

    /// Recreates the skybox sampler so its `max_lod` covers the prefiltered IBL
    /// chain of a freshly uploaded cubemap (B-090) and matches the active
    /// anisotropy / mip LOD bias configuration.
    fn refresh_skybox_ibl_sampler(&mut self, size: u32) -> Result<(), RendererError> {
        let aniso_on = self.anisotropy_supported && self.sampler_config.anisotropy > 1.0;
        let sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .mip_lod_bias(self.sampler_config.mip_lod_bias)
            .min_lod(0.0)
            .max_lod((ibl_mip_count(size) - 1) as f32)
            .anisotropy_enable(aniso_on)
            .max_anisotropy(if aniso_on {
                self.sampler_config.anisotropy
            } else {
                1.0
            });
        let sampler = unsafe { self.device.create_sampler(&sampler_info, None)? };
        let old = std::mem::replace(&mut self.skybox_cubemap.sampler, sampler);
        unsafe { self.device.destroy_sampler(old, None) };
        Ok(())
    }

    /// Recreates `shared_sampler` and updates all live texture/material descriptor sets.
    fn apply_sampler_config(&mut self, config: SamplerConfig) -> Result<(), RendererError> {
        let clamped = config.clamp_to_limits(
            self.anisotropy_supported,
            self.device_max_anisotropy,
            self.device_max_lod_bias,
        );
        if clamped == self.sampler_config {
            return Ok(());
        }
        unsafe {
            self.device.device_wait_idle()?;
        }
        let aniso_on = self.anisotropy_supported && clamped.anisotropy > 1.0;
        let sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
            .address_mode_u(vk::SamplerAddressMode::REPEAT)
            .address_mode_v(vk::SamplerAddressMode::REPEAT)
            .address_mode_w(vk::SamplerAddressMode::REPEAT)
            .mip_lod_bias(clamped.mip_lod_bias)
            .min_lod(0.0)
            .max_lod(16.0)
            .anisotropy_enable(aniso_on)
            .max_anisotropy(if aniso_on { clamped.anisotropy } else { 1.0 });
        let new_sampler = unsafe { self.device.create_sampler(&sampler_info, None)? };
        unsafe {
            let _ = self.device.device_wait_idle();
        }
        let old_sampler = std::mem::replace(&mut self.shared_sampler, new_sampler);
        self.sampler_config = clamped;

        let white_view = self
            .textures
            .first()
            .and_then(|t| t.as_ref())
            .map(|t| t.view)
            .unwrap_or(self.default_normal_view);
        for tex in self.textures.iter().flatten() {
            write_pbr_descriptor_sets(
                &self.device,
                &tex.descriptor_sets,
                self.shared_sampler,
                &self.shadow_depth_view,
                self.shadow_sampler,
                tex.view,
                self.default_normal_view,
                white_view,
                white_view,
                white_view,
                white_view,
                white_view,
                self.default_normal_view,
                &self.frame_ubo_buffers,
                self.default_material_ubo,
                &self.local_shadow_cube_view,
                self.local_shadow_sampler,
            );
        }
        for mat in self.materials.iter().flatten() {
            write_pbr_descriptor_sets(
                &self.device,
                &mat.descriptor_sets,
                self.shared_sampler,
                &self.shadow_depth_view,
                self.shadow_sampler,
                mat.views[0],
                mat.views[1],
                mat.views[2],
                mat.views[3],
                mat.views[4],
                mat.views[5],
                mat.views[6],
                mat.views[7],
                &self.frame_ubo_buffers,
                mat.ubo_buffer,
                &self.local_shadow_cube_view,
                self.local_shadow_sampler,
            );
        }
        let skybox_size = (1u32 << self.skybox_cubemap.mip_levels.saturating_sub(1)).max(1);
        self.refresh_skybox_ibl_sampler(skybox_size)?;
        update_skybox_descriptor_sets(
            &self.device,
            &self.skybox_cubemap.descriptor_sets,
            self.skybox_cubemap.view,
            self.skybox_cubemap.sampler,
            &self.frame_ubo_buffers,
        );
        self.write_probe_descriptor();
        self.write_reflection_descriptors();
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_sampler(old_sampler, None);
        }
        Ok(())
    }


    /// Ensures the per-frame Forward3D cluster grid storage buffer exists and is
    /// mapped (`uvec2(offset, count)` = 8 bytes per froxel), growing and rebinding
    /// both `forward_plus_sets[frame]` and `reflection_descriptor_sets[frame]`.
    fn ensure_forward_plus_buffer(
        &mut self,
        frame: usize,
        froxel_count: usize,
    ) -> Result<*mut u8, RendererError> {
        let needed = (froxel_count * 8).max(8);
        if self.forward_plus_capacity[frame] >= needed
            && self.forward_plus_buffers[frame].0 != vk::Buffer::null()
        {
            return Ok(self.forward_plus_mapped[frame]);
        }
        unsafe {
            let (old_buf, old_mem) = self.forward_plus_buffers[frame];
            if old_buf != vk::Buffer::null() {
                if !self.forward_plus_mapped[frame].is_null() {
                    self.device.unmap_memory(old_mem);
                }
                self.retired_buffers[frame].push(RetiredBuffer {
                    buffer: old_buf,
                    memory: old_mem,
                });
                self.forward_plus_buffers[frame] = (vk::Buffer::null(), vk::DeviceMemory::null());
                self.forward_plus_mapped[frame] = std::ptr::null_mut();
            }
            let alloc_capacity = needed.max(4096).next_power_of_two();
            let (buffer, memory) = create_buffer(
                &self.instance,
                self.physical_device,
                &self.device,
                alloc_capacity as vk::DeviceSize,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )?;
            let mapped = self.device.map_memory(
                memory,
                0,
                alloc_capacity as vk::DeviceSize,
                vk::MemoryMapFlags::empty(),
            )?;
            self.forward_plus_buffers[frame] = (buffer, memory);
            self.forward_plus_mapped[frame] = mapped as *mut u8;
            write_cluster_bindings(
                &self.device,
                self.reflection_descriptor_sets[frame],
                self.forward_plus_sets[frame],
                buffer,
                self.cluster_indices_buffers[frame].0,
            );
            let ubo_info = [vk::DescriptorBufferInfo::default()
                .buffer(self.frame_ubo_buffers[frame])
                .offset(0)
                .range(std::mem::size_of::<FrameUniforms>() as vk::DeviceSize)];
            let writes = [vk::WriteDescriptorSet::default()
                .dst_set(self.forward_plus_sets[frame])
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .buffer_info(&ubo_info)];
            self.device.update_descriptor_sets(&writes, &[]);
            self.forward_plus_capacity[frame] = alloc_capacity;
            Ok(self.forward_plus_mapped[frame])
        }
    }

    /// Ensures the per-frame dynamic light storage buffer fits at least
    /// `required_lights` entries (starting at `DEFAULT_LIGHT_CAPACITY` and
    /// growing to the next power of two up to `MAX_LIGHTS`), retiring any
    /// replaced buffer via `retired_buffers[frame]`.
    fn ensure_light_ssbo(
        &mut self,
        frame: usize,
        required_lights: usize,
    ) -> Result<*mut u8, RendererError> {
        let clamped_req = required_lights.min(MAX_LIGHTS);
        if self.light_ssbo_capacity[frame] >= clamped_req
            && self.light_ssbo_buffers[frame].0 != vk::Buffer::null()
        {
            return Ok(self.light_ssbo_mapped[frame]);
        }
        let new_cap = clamped_req
            .max(DEFAULT_LIGHT_CAPACITY)
            .next_power_of_two()
            .min(MAX_LIGHTS);
        let new_bytes = (new_cap * std::mem::size_of::<LightUniforms>()) as vk::DeviceSize;
        let (new_buf, new_mem) = create_buffer(
            &self.instance,
            self.physical_device,
            &self.device,
            new_bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        let new_ptr = unsafe {
            self.device
                .map_memory(new_mem, 0, new_bytes, vk::MemoryMapFlags::empty())?
        } as *mut u8;
        unsafe {
            std::ptr::write_bytes(new_ptr, 0, new_bytes as usize);
        }
        let (old_buf, old_mem) = self.light_ssbo_buffers[frame];
        let old_ptr = self.light_ssbo_mapped[frame];
        if old_buf != vk::Buffer::null() {
            if !old_ptr.is_null() {
                unsafe { self.device.unmap_memory(old_mem) };
            }
            self.retired_buffers[frame].push(RetiredBuffer {
                buffer: old_buf,
                memory: old_mem,
            });
        }
        self.light_ssbo_buffers[frame] = (new_buf, new_mem);
        self.light_ssbo_mapped[frame] = new_ptr;
        self.light_ssbo_capacity[frame] = new_cap;
        write_light_ssbo_binding(
            &self.device,
            self.reflection_descriptor_sets[frame],
            self.forward_plus_sets[frame],
            new_buf,
        );
        self.gi.refresh_light_binding(&self.device, frame, new_buf);
        Ok(new_ptr)
    }

    /// Ensures the per-frame clustered decal grid SSBO fits `froxel_count` cells (8B each).
    fn ensure_decal_grid_buffer(
        &mut self,
        frame: usize,
        froxel_count: usize,
    ) -> Result<*mut u8, RendererError> {
        let needed = (froxel_count * 8).max(8);
        if self.decal_grid_capacity[frame] >= needed
            && self.decal_grid_buffers[frame].0 != vk::Buffer::null()
        {
            return Ok(self.decal_grid_mapped[frame]);
        }
        unsafe {
            let (old_buf, old_mem) = self.decal_grid_buffers[frame];
            if old_buf != vk::Buffer::null() {
                if !self.decal_grid_mapped[frame].is_null() {
                    self.device.unmap_memory(old_mem);
                }
                self.retired_buffers[frame].push(RetiredBuffer {
                    buffer: old_buf,
                    memory: old_mem,
                });
                self.decal_grid_buffers[frame] = (vk::Buffer::null(), vk::DeviceMemory::null());
                self.decal_grid_mapped[frame] = std::ptr::null_mut();
            }
            let alloc_capacity = needed.max(4096).next_power_of_two();
            let (buffer, memory) = create_buffer(
                &self.instance,
                self.physical_device,
                &self.device,
                alloc_capacity as vk::DeviceSize,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )?;
            let mapped = self.device.map_memory(
                memory,
                0,
                alloc_capacity as vk::DeviceSize,
                vk::MemoryMapFlags::empty(),
            )?;
            self.decal_grid_buffers[frame] = (buffer, memory);
            self.decal_grid_mapped[frame] = mapped as *mut u8;
            write_decal_cluster_bindings(
                &self.device,
                self.reflection_descriptor_sets[frame],
                self.forward_plus_sets[frame],
                buffer,
                self.decal_indices_buffers[frame].0,
            );
            self.decal_grid_capacity[frame] = alloc_capacity;
            Ok(self.decal_grid_mapped[frame])
        }
    }

    /// Ensures the per-frame dynamic decal SSBO fits at least `required_decals` entries.
    fn ensure_decal_ssbo(
        &mut self,
        frame: usize,
        required_decals: usize,
    ) -> Result<*mut u8, RendererError> {
        let clamped_req = required_decals.min(MAX_DECALS);
        if self.decal_ssbo_capacity[frame] >= clamped_req
            && self.decal_ssbo_buffers[frame].0 != vk::Buffer::null()
        {
            return Ok(self.decal_ssbo_mapped[frame]);
        }
        let new_cap = clamped_req
            .max(DEFAULT_DECAL_CAPACITY)
            .next_power_of_two()
            .min(MAX_DECALS);
        let new_bytes = (new_cap * std::mem::size_of::<DecalUniforms>()) as vk::DeviceSize;
        let (new_buf, new_mem) = create_buffer(
            &self.instance,
            self.physical_device,
            &self.device,
            new_bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        let new_ptr = unsafe {
            self.device
                .map_memory(new_mem, 0, new_bytes, vk::MemoryMapFlags::empty())?
        } as *mut u8;
        unsafe {
            std::ptr::write_bytes(new_ptr, 0, new_bytes as usize);
        }
        let (old_buf, old_mem) = self.decal_ssbo_buffers[frame];
        let old_ptr = self.decal_ssbo_mapped[frame];
        if old_buf != vk::Buffer::null() {
            if !old_ptr.is_null() {
                unsafe { self.device.unmap_memory(old_mem) };
            }
            self.retired_buffers[frame].push(RetiredBuffer {
                buffer: old_buf,
                memory: old_mem,
            });
        }
        self.decal_ssbo_buffers[frame] = (new_buf, new_mem);
        self.decal_ssbo_mapped[frame] = new_ptr;
        self.decal_ssbo_capacity[frame] = new_cap;
        write_decal_ssbo_binding(
            &self.device,
            self.reflection_descriptor_sets[frame],
            self.forward_plus_sets[frame],
            new_buf,
        );
        Ok(new_ptr)
    }

    fn flush_retired_for_frame(&mut self, frame: usize) {
        unsafe {
            for buf in self.retired_buffers[frame].drain(..) {
                self.device.destroy_buffer(buf.buffer, None);
                self.device.free_memory(buf.memory, None);
            }
            for tex in self.retired_textures[frame].drain(..) {
                let _ = self
                    .device
                    .free_descriptor_sets(self.descriptor_pool, &tex.descriptor_sets);
                self.device.destroy_image_view(tex.view, None);
                self.device.destroy_image(tex.image, None);
                self.device.free_memory(tex.memory, None);
            }
            for mat in self.retired_materials[frame].drain(..) {
                let _ = self
                    .device
                    .free_descriptor_sets(self.descriptor_pool, &mat.descriptor_sets);
                self.device.destroy_buffer(mat.ubo_buffer, None);
                self.device.free_memory(mat.ubo_memory, None);
            }
        }
    }

    fn create_material_gpu(&self, mat: &ResolvedMaterial) -> Result<VulkanMaterial, RendererError> {
        let white_view = self
            .textures
            .first()
            .and_then(|t| t.as_ref())
            .map(|t| t.view)
            .ok_or_else(|| {
                RendererError::VulkanError("default white texture missing".to_string())
            })?;
        let mat_uniforms = mat.to_uniforms();
        let (ubo_buffer, ubo_memory) = upload_device_local_buffer(
            &self.instance,
            self.physical_device,
            &self.device,
            self.command_pool,
            self.graphics_queue,
            bytemuck::bytes_of(&mat_uniforms),
            vk::BufferUsageFlags::UNIFORM_BUFFER,
        )?;
        let albedo_view = mat
            .albedo_slot
            .and_then(|i| self.textures.get(i))
            .and_then(|t| t.as_ref())
            .map(|t| t.view)
            .unwrap_or(white_view);
        let normal_view = mat
            .normal_slot
            .and_then(|i| self.textures.get(i))
            .and_then(|t| t.as_ref())
            .map(|t| t.view)
            .unwrap_or(self.default_normal_view);
        let rough_view = mat
            .roughness_slot
            .and_then(|i| self.textures.get(i))
            .and_then(|t| t.as_ref())
            .map(|t| t.view)
            .unwrap_or(white_view);
        let metal_view = mat
            .metallic_slot
            .and_then(|i| self.textures.get(i))
            .and_then(|t| t.as_ref())
            .map(|t| t.view)
            .unwrap_or(white_view);
        let height_view = mat
            .height_slot
            .and_then(|i| self.textures.get(i))
            .and_then(|t| t.as_ref())
            .map(|t| t.view)
            .unwrap_or(white_view);
        let emissive_view = mat
            .emissive_slot
            .and_then(|i| self.textures.get(i))
            .and_then(|t| t.as_ref())
            .map(|t| t.view)
            .unwrap_or(white_view);
        let ao_view = mat
            .ao_slot
            .and_then(|i| self.textures.get(i))
            .and_then(|t| t.as_ref())
            .map(|t| t.view)
            .unwrap_or(white_view);
        let clearcoat_normal_view = mat
            .clearcoat_normal_slot
            .and_then(|i| self.textures.get(i))
            .and_then(|t| t.as_ref())
            .map(|t| t.view)
            .unwrap_or(self.default_normal_view);

        let ds_layouts = [self.descriptor_set_layout; MAX_FRAMES_IN_FLIGHT];
        let ds_alloc = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(self.descriptor_pool)
            .set_layouts(&ds_layouts);
        let ds_vec = match unsafe { self.device.allocate_descriptor_sets(&ds_alloc) } {
            Ok(v) => v,
            Err(err) => {
                unsafe {
                    self.device.destroy_buffer(ubo_buffer, None);
                    self.device.free_memory(ubo_memory, None);
                }
                return Err(err.into());
            }
        };
        let descriptor_sets = [ds_vec[0], ds_vec[1]];
        write_pbr_descriptor_sets(
            &self.device,
            &descriptor_sets,
            self.shared_sampler,
            &self.shadow_depth_view,
            self.shadow_sampler,
            albedo_view,
            normal_view,
            rough_view,
            metal_view,
            height_view,
            emissive_view,
            ao_view,
            clearcoat_normal_view,
            &self.frame_ubo_buffers,
            ubo_buffer,
            &self.local_shadow_cube_view,
            self.local_shadow_sampler,
        );
        Ok(VulkanMaterial {
            ubo_buffer,
            ubo_memory,
            descriptor_sets,
            views: [
                albedo_view,
                normal_view,
                rough_view,
                metal_view,
                height_view,
                emissive_view,
                ao_view,
                clearcoat_normal_view,
            ],
        })
    }

    fn retire_material(&mut self, slot_idx: usize) {
        if let Some(Some(old)) = self.materials.get_mut(slot_idx).map(Option::take) {
            let f = self.current_frame;
            self.retired_materials[f].push(RetiredMaterial {
                ubo_buffer: old.ubo_buffer,
                ubo_memory: old.ubo_memory,
                descriptor_sets: old.descriptor_sets,
            });
        }
    }

    fn upload_mesh_buffer(&self, mesh: &Mesh) -> Result<(GpuMeshBuffer, u32), RendererError> {
        validate_mesh_indices(mesh)?;
        let (verts, indices): (Vec<VertexPbr>, Vec<u32>) = if mesh.vertices.is_empty() {
            (
                vec![VertexPbr {
                    position: [0.0, 0.0, 0.0],
                    normal: [0.0, 1.0, 0.0],
                    texcoord: [0.0, 0.0],
                    tangent: [1.0, 0.0, 0.0, 1.0],
                }],
                vec![0],
            )
        } else if mesh.indices.is_empty() {
            (
                generate_pbr_vertices(&mesh.vertices, &[]),
                (0..mesh.vertices.len() as u32).collect(),
            )
        } else {
            (
                generate_pbr_vertices(&mesh.vertices, &mesh.indices),
                mesh.indices.clone(),
            )
        };
        let index_count = if mesh.vertices.is_empty() {
            0
        } else {
            indices.len() as u32
        };
        let (vertex_buffer, vertex_memory) = upload_device_local_buffer(
            &self.instance,
            self.physical_device,
            &self.device,
            self.command_pool,
            self.graphics_queue,
            bytemuck::cast_slice(&verts),
            vk::BufferUsageFlags::VERTEX_BUFFER,
        )?;
        let (index_buffer, index_memory) = upload_device_local_buffer(
            &self.instance,
            self.physical_device,
            &self.device,
            self.command_pool,
            self.graphics_queue,
            bytemuck::cast_slice(&indices),
            vk::BufferUsageFlags::INDEX_BUFFER,
        )?;
        Ok((
            GpuMeshBuffer {
                vertex_buffer,
                vertex_memory,
                index_buffer,
                index_memory,
            },
            index_count,
        ))
    }

    fn retire_mesh_buffer(&mut self, slot_idx: usize) {
        if let Some(Some(old)) = self.custom_mesh_buffers.get_mut(slot_idx).map(Option::take) {
            let f = self.current_frame;
            self.retired_buffers[f].push(RetiredBuffer {
                buffer: old.vertex_buffer,
                memory: old.vertex_memory,
            });
            self.retired_buffers[f].push(RetiredBuffer {
                buffer: old.index_buffer,
                memory: old.index_memory,
            });
        }
    }

    fn retire_instance_buffer(&mut self, slot_idx: usize) {
        if let Some(Some(old)) = self.instance_buffers.get_mut(slot_idx).map(Option::take) {
            let f = self.current_frame;
            self.retired_buffers[f].push(RetiredBuffer {
                buffer: old.buffer,
                memory: old.memory,
            });
        }
    }

    fn upload_instance_buffer(
        &self,
        transforms: &[Mat4],
    ) -> Result<GpuInstanceBuffer, RendererError> {
        let data: Vec<InstanceData> = transforms
            .iter()
            .copied()
            .map(InstanceData::from_mat4)
            .collect();
        let (buffer, memory) = upload_device_local_buffer(
            &self.instance,
            self.physical_device,
            &self.device,
            self.command_pool,
            self.graphics_queue,
            bytemuck::cast_slice(&data),
            vk::BufferUsageFlags::VERTEX_BUFFER,
        )?;
        Ok(GpuInstanceBuffer {
            buffer,
            memory,
            count: transforms.len() as u32,
        })
    }

    fn upload_single_texture(
        &self,
        rgba: &[u8],
        width: u32,
        height: u32,
        color_space: TextureColorSpace,
    ) -> Result<VulkanTexture, RendererError> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| RendererError::VulkanError("texture dimensions overflow".to_string()))?;
        if width == 0 || height == 0 || rgba.len() != expected {
            return Err(RendererError::VulkanError(format!(
                "invalid RGBA texture data: {}x{} expects {} bytes, got {}",
                width,
                height,
                expected,
                rgba.len()
            )));
        }
        let mut uploaded = upload_rgba_textures_batch(
            &self.instance,
            self.physical_device,
            &self.device,
            self.command_pool,
            self.graphics_queue,
            self.descriptor_pool,
            self.descriptor_set_layout,
            self.shared_sampler,
            &self.shadow_depth_view,
            self.shadow_sampler,
            self.default_normal_view,
            self.default_material_ubo,
            &self.frame_ubo_buffers,
            &self.local_shadow_cube_view,
            self.local_shadow_sampler,
            &[DecodedRgba {
                width,
                height,
                pixels: rgba.to_vec(),
            }],
            &[color_space],
        )?;
        uploaded.pop().ok_or_else(|| {
            RendererError::VulkanError("failed to upload dynamic texture".to_string())
        })
    }

    /// Records the local (point/spot) shadow pass into the cube-array atlas.
    /// Per enabled light × face, renders into
    /// `local_shadow_framebuffers[base_layer + face]` with push constants
    /// `material_diffuse = [1000 + face, light_slot, 0, 0]` (the shadow vertex
    /// shader treats x >= 1000 as the local-shadow path, B-089).
    fn record_local_shadow_pass(
        &self,
        cmd: vk::CommandBuffer,
        frame_idx: usize,
        light_slots: &[usize],
        mesh_infos: &[MeshRenderInfo],
    ) {
        if self.local_shadow_framebuffers[frame_idx].is_empty() {
            return;
        }
        let clear_values = [vk::ClearValue {
            depth_stencil: vk::ClearDepthStencilValue {
                depth: 1.0,
                stencil: 0,
            },
        }];
        unsafe {
            self.device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.shadow_pipeline);
            self.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.shadow_pipeline_layout,
                0,
                &[self.shadow_descriptor_sets[frame_idx]],
                &[],
            );
            self.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.shadow_pipeline_layout,
                1,
                &[self.skin_descriptor_sets[frame_idx]],
                &[0],
            );
            self.device.cmd_set_viewport(
                cmd,
                0,
                &[vk::Viewport {
                    x: 0.0,
                    y: 0.0,
                    width: LOCAL_SHADOW_MAP_SIZE as f32,
                    height: LOCAL_SHADOW_MAP_SIZE as f32,
                    min_depth: 0.0,
                    max_depth: 1.0,
                }],
            );
            self.device.cmd_set_scissor(
                cmd,
                0,
                &[vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: vk::Extent2D {
                        width: LOCAL_SHADOW_MAP_SIZE,
                        height: LOCAL_SHADOW_MAP_SIZE,
                    },
                }],
            );
        }
        let mut cur_local_shadow_ds = false;
        let mut last_local_morph_offset = 0u32;
        for &slot in light_slots {
            // `slot` is the packed index among live lights (matching FrameUniforms.local_shadows
            // and the packed LightBuffer SSBO, B-196).
            let light = match self.light_table.lights.iter().flatten().nth(slot) {
                Some(l) => l,
                None => continue,
            };
            let face_count = if light.kind == LightType::Spot { 1 } else { 6 };
            let base_layer = slot * 6;
            for face in 0..face_count {
                let layer = base_layer + face;
                if layer >= self.local_shadow_framebuffers[frame_idx].len() {
                    continue;
                }
                let rp_begin = vk::RenderPassBeginInfo::default()
                    .render_pass(self.shadow_render_pass)
                    .framebuffer(self.local_shadow_framebuffers[frame_idx][layer])
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D {
                            width: LOCAL_SHADOW_MAP_SIZE,
                            height: LOCAL_SHADOW_MAP_SIZE,
                        },
                    })
                    .clear_values(&clear_values);
                unsafe {
                    self.device
                        .cmd_begin_render_pass(cmd, &rp_begin, vk::SubpassContents::INLINE);
                    let mut using_shared_buffers = true;
                    self.device
                        .cmd_bind_vertex_buffers(cmd, 0, &[self.vertex_buffer], &[0]);
                    self.device
                        .cmd_bind_index_buffer(cmd, self.index_buffer, 0, vk::IndexType::UINT32);
                    for (idx, info) in mesh_infos.iter().enumerate() {
                        if !info.alive || info.index_count == 0 {
                            continue;
                        }
                        let want_ds = info.is_double_sided();
                        if want_ds != cur_local_shadow_ds {
                            self.device.cmd_bind_pipeline(
                                cmd,
                                vk::PipelineBindPoint::GRAPHICS,
                                if want_ds {
                                    self.shadow_pipeline_double_sided
                                } else {
                                    self.shadow_pipeline
                                },
                            );
                            cur_local_shadow_ds = want_ds;
                        }
                        if info.has_custom_buffers {
                            if let Some(Some(custom)) = self.custom_mesh_buffers.get(idx) {
                                self.device.cmd_bind_vertex_buffers(
                                    cmd,
                                    0,
                                    &[custom.vertex_buffer],
                                    &[0],
                                );
                                self.device.cmd_bind_index_buffer(
                                    cmd,
                                    custom.index_buffer,
                                    0,
                                    vk::IndexType::UINT32,
                                );
                                using_shared_buffers = false;
                            } else {
                                continue;
                            }
                        } else if !using_shared_buffers {
                            self.device
                                .cmd_bind_vertex_buffers(cmd, 0, &[self.vertex_buffer], &[0]);
                            self.device.cmd_bind_index_buffer(
                                cmd,
                                self.index_buffer,
                                0,
                                vk::IndexType::UINT32,
                            );
                            using_shared_buffers = true;
                        }
                        let pc = self.push_constants_for_mesh(
                            idx,
                            self.last_mesh_matrices[idx],
                            [[0.0; 4]; 3],
                            // x >= 1000 selects the local-shadow path:
                            // face = x - 1000, light slot = y.
                            [1000.0 + face as f32, slot as f32, 0.0, 0.0],
                        );
                        self.bind_morph_offset_if_changed(
                            cmd,
                            self.shadow_pipeline_layout,
                            1,
                            frame_idx,
                            idx,
                            &mut last_local_morph_offset,
                        );
                        self.device.cmd_push_constants(
                            cmd,
                            self.shadow_pipeline_layout,
                            vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                            0,
                            bytemuck::bytes_of(&pc),
                        );
                        let (inst_buf, inst_count) = self
                            .instance_buffers
                            .get(idx)
                            .and_then(|o| o.as_ref())
                            .map(|b| (b.buffer, b.count))
                            .unwrap_or((self.default_instance_buffer, 1));
                        self.device
                            .cmd_bind_vertex_buffers(cmd, 1, &[inst_buf], &[0]);
                        let (lod_first, lod_count) = self.selected_lod_ranges[idx];
                        self.device
                            .cmd_draw_indexed(cmd, lod_count, inst_count, lod_first, 0, 0);
                    }
                    self.device.cmd_end_render_pass(cmd);
                }
            }
        }
    }
}

/// `fn record_shadow_pass` follows: the cascade directional shadow pass.
impl VulkanState {
    fn record_shadow_pass(
        &self,
        cmd: vk::CommandBuffer,
        frame_idx: usize,
        mesh_infos: &[MeshRenderInfo],
    ) {
        let clear_values = [vk::ClearValue {
            depth_stencil: vk::ClearDepthStencilValue {
                depth: 1.0,
                stencil: 0,
            },
        }];
        let cascade_count = (self.shadow_cascades as usize).clamp(1, MAX_SHADOW_CASCADES);

        unsafe {
            self.device.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.shadow_pipeline,
            );
            self.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.shadow_pipeline_layout,
                0,
                &[self.shadow_descriptor_sets[frame_idx]],
                &[],
            );
            self.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.shadow_pipeline_layout,
                1,
                &[self.skin_descriptor_sets[frame_idx]],
                &[0],
            );
            self.device.cmd_set_viewport(
                cmd,
                0,
                &[vk::Viewport {
                    x: 0.0,
                    y: 0.0,
                    width: SHADOW_MAP_SIZE as f32,
                    height: SHADOW_MAP_SIZE as f32,
                    min_depth: 0.0,
                    max_depth: 1.0,
                }],
            );
            self.device.cmd_set_scissor(
                cmd,
                0,
                &[vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: vk::Extent2D {
                        width: SHADOW_MAP_SIZE,
                        height: SHADOW_MAP_SIZE,
                    },
                }],
            );
        }
        let mut cur_shadow_ds = false;
        let mut last_shadow_morph_offset = 0u32;
        for cascade in 0..cascade_count {
            let rp_begin = vk::RenderPassBeginInfo::default()
                .render_pass(self.shadow_render_pass)
                .framebuffer(self.shadow_framebuffers[frame_idx][cascade])
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: vk::Extent2D {
                        width: SHADOW_MAP_SIZE,
                        height: SHADOW_MAP_SIZE,
                    },
                })
                .clear_values(&clear_values);

            unsafe {
                self.device
                    .cmd_begin_render_pass(cmd, &rp_begin, vk::SubpassContents::INLINE);
                let mut using_shared_buffers = true;
                self.device
                    .cmd_bind_vertex_buffers(cmd, 0, &[self.vertex_buffer], &[0]);
                self.device
                    .cmd_bind_index_buffer(cmd, self.index_buffer, 0, vk::IndexType::UINT32);

                for (idx, info) in mesh_infos.iter().enumerate() {
                    if !info.alive || info.index_count == 0 {
                        continue;
                    }
                    let want_ds = info.is_double_sided();
                    if want_ds != cur_shadow_ds {
                        self.device.cmd_bind_pipeline(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            if want_ds {
                                self.shadow_pipeline_double_sided
                            } else {
                                self.shadow_pipeline
                            },
                        );
                        cur_shadow_ds = want_ds;
                    }
                    if info.has_custom_buffers {
                        if let Some(Some(custom)) = self.custom_mesh_buffers.get(idx) {
                            self.device.cmd_bind_vertex_buffers(
                                cmd,
                                0,
                                &[custom.vertex_buffer],
                                &[0],
                            );
                            self.device.cmd_bind_index_buffer(
                                cmd,
                                custom.index_buffer,
                                0,
                                vk::IndexType::UINT32,
                            );
                            using_shared_buffers = false;
                        } else {
                            continue;
                        }
                    } else if !using_shared_buffers {
                        self.device
                            .cmd_bind_vertex_buffers(cmd, 0, &[self.vertex_buffer], &[0]);
                        self.device.cmd_bind_index_buffer(
                            cmd,
                            self.index_buffer,
                            0,
                            vk::IndexType::UINT32,
                        );
                        using_shared_buffers = true;
                    }
                    let pc = self.push_constants_for_mesh(
                        idx,
                        self.last_mesh_matrices[idx],
                        [[0.0; 4]; 3],
                        // x selects the cascade whose light-space matrix transforms this draw.
                        [cascade as f32, 0.0, 0.0, 0.0],
                    );
                    self.bind_morph_offset_if_changed(
                        cmd,
                        self.shadow_pipeline_layout,
                        1,
                        frame_idx,
                        idx,
                        &mut last_shadow_morph_offset,
                    );
                    self.device.cmd_push_constants(
                        cmd,
                        self.shadow_pipeline_layout,
                        vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                        0,
                        bytemuck::bytes_of(&pc),
                    );
                    let (inst_buf, inst_count) = self
                        .instance_buffers
                        .get(idx)
                        .and_then(|o| o.as_ref())
                        .map(|b| (b.buffer, b.count))
                        .unwrap_or((self.default_instance_buffer, 1));
                    self.device
                        .cmd_bind_vertex_buffers(cmd, 1, &[inst_buf], &[0]);
                    // The shadow pass uses the same LOD choice as the lit pass (recorded per mesh).
                    let (lod_first, lod_count) = self.selected_lod_ranges[idx];
                    self.device
                        .cmd_draw_indexed(cmd, lod_count, inst_count, lod_first, 0, 0);
                }
            }
            unsafe {
                self.device.cmd_end_render_pass(cmd);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn render_frame(
        &mut self,
        win_w: u32,
        win_h: u32,
        shader: &Shader,
        camera: &Camera,
        scene: &Scene,
        scene_graph: &mut SceneGraph,
        cull_bvh: &mut CullBvh,
        mesh_infos: &[MeshRenderInfo],
    ) -> Result<RenderStats, RendererError> {
        self.render_frame_internal(
            win_w,
            win_h,
            shader,
            camera,
            scene,
            scene_graph,
            cull_bvh,
            mesh_infos,
            None,
        )
        .map(|(_, stats)| stats)
    }

    #[allow(clippy::too_many_arguments)]
    fn render_frame_internal(
        &mut self,
        win_w: u32,
        win_h: u32,
        shader: &Shader,
        camera: &Camera,
        scene: &Scene,
        scene_graph: &mut SceneGraph,
        cull_bvh: &mut CullBvh,
        mesh_infos: &[MeshRenderInfo],
        capture_format: Option<crate::capture::ReadbackFormat>,
    ) -> Result<(Option<crate::capture::CapturedImage>, RenderStats), RendererError> {
        // B-089: grow the local shadow cube atlas lazily when shadow-casting
        // local lights are present and exceed the allocated layer capacity.
        let local_light_count = if self.local_light_shadows_enabled && self.local_lights_enabled {
            self.light_table.len()
        } else {
            0
        };
        let required_layers = round_local_shadow_layers((local_light_count * 6) as u32);
        if local_light_count > 0 && required_layers > self.local_shadow_layer_capacity {
            self.recreate_local_shadow_resources(required_layers)?;
        }

        match classify_swapchain_extent(self.swapchain_dirty, self.swapchain_extent, win_w, win_h) {
            SwapchainExtentAction::SkipZero => {
                return Ok((None, RenderStats {
                    total_objects: scene.meshes.len(),
                    culled_objects: scene.meshes.len(),
                    msaa_samples: self.msaa_samples.as_raw(),
                    ..Default::default()
                }));
            }
            SwapchainExtentAction::Recreate(w, h) => {
                if !self.recreate_swapchain(w, h)? {
                    return Ok((None, RenderStats {
                        total_objects: scene.meshes.len(),
                        culled_objects: scene.meshes.len(),
                        msaa_samples: self.msaa_samples.as_raw(),
                        ..Default::default()
                    }));
                }
                self.swapchain_dirty = false;
            }
            SwapchainExtentAction::Keep => {}
        }

        self.ensure_shader(shader)?;

        let frame = self.current_frame;
        // True MAX_FRAMES_IN_FLIGHT=2 overlap (B-145): every per-frame render,
        // depth, MSAA, shadow, local-shadow, post, and Hi-Z target is double-buffered,
        // so wait ONLY on the current frame slot's fence.
        unsafe {
            self.device
                .wait_for_fences(&[self.in_flight_fences[frame]], true, u64::MAX)?;
        }
        self.flush_retired_for_frame(frame);

        let is_headless = self.headless_target.is_some();
        let image_index = if is_headless {
            0u32
        } else {
            let mut acquired_image_index = None;
            for attempt in 0..2 {
                let acquire = unsafe {
                    self.swapchain_loader.as_ref().unwrap().acquire_next_image(
                        self.swapchain,
                        u64::MAX,
                        self.image_available_semaphores[frame],
                        vk::Fence::null(),
                    )
                };
                match acquire {
                    Ok((idx, suboptimal)) => {
                        if suboptimal {
                            self.swapchain_dirty = true;
                        }
                        acquired_image_index = Some(idx);
                        break;
                    }
                    Err(vk::Result::ERROR_OUT_OF_DATE_KHR) if attempt == 0 => {
                        self.swapchain_dirty = true;
                        if !self.recreate_swapchain(win_w, win_h)? {
                            return Ok((None, RenderStats {
                                total_objects: scene.meshes.len(),
                                culled_objects: scene.meshes.len(),
                                msaa_samples: self.msaa_samples.as_raw(),
                                ..Default::default()
                            }));
                        }
                        self.swapchain_dirty = false;
                    }
                    Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                        self.swapchain_dirty = true;
                        return Ok((None, RenderStats {
                            total_objects: scene.meshes.len(),
                            culled_objects: scene.meshes.len(),
                            msaa_samples: self.msaa_samples.as_raw(),
                            ..Default::default()
                        }));
                    }
                    Err(e) => return Err(RendererError::from(e)),
                }
            }
            match acquired_image_index {
                Some(idx) => idx,
                None => {
                    return Ok((None, RenderStats {
                        total_objects: scene.meshes.len(),
                        culled_objects: scene.meshes.len(),
                        msaa_samples: self.msaa_samples.as_raw(),
                        ..Default::default()
                    }));
                }
            }
        };

        // For direct-to-swapchain fallback (no HDR offscreen target), all
        // swapchain framebuffers share `depth_view[0]` / `msaa_color_view[0]` /
        // `ssr_depth_resolve_view[0]`, so wait for all other in-flight fences
        // before reusing them across concurrent frames targeting different images.
        if !self.hdr_target {
            let mut wait_fences = [vk::Fence::null(); MAX_FRAMES_IN_FLIGHT];
            let mut wait_count = 0;
            for (i, &fence) in self.in_flight_fences.iter().enumerate() {
                if i != frame && fence != vk::Fence::null() {
                    wait_fences[wait_count] = fence;
                    wait_count += 1;
                }
            }
            if wait_count > 0 {
                unsafe {
                    self.device
                        .wait_for_fences(&wait_fences[..wait_count], true, u64::MAX)?;
                }
            }
        }
        if let Some(slot) = self.images_in_flight.get_mut(image_index as usize) {
            *slot = self.in_flight_fences[frame];
        }

        let cpu_start = std::time::Instant::now();

        // Detect mesh matrix updates (e.g. movable Torus) and incrementally refit BVH + normal matrices.
        let mut meshes_moved = false;
        for (idx, mesh) in scene.meshes.iter().enumerate() {
            if !mesh_infos.get(idx).map(|m| m.alive).unwrap_or(false) {
                continue;
            }
            let current = *mesh.matrix.borrow();
            if self.last_mesh_matrices.get(idx).copied() != Some(current) {
                if idx < self.last_mesh_matrices.len() {
                    self.last_mesh_matrices[idx] = current;
                    self.last_mesh_normal_cols[idx] = compute_normal_matrix_cols(current);
                }
                if let Some(sphere) = scene_graph.sync_mesh_matrix(idx, current) {
                    cull_bvh.update_mesh_bounds(idx, sphere);
                } else {
                    cull_bvh.mark_dirty();
                }
                meshes_moved = true;
                self.ray_tracing.dirty = true;
            }
        }
        scene_graph.refresh_dirty_transforms();
        scene_graph.propagate_visibility();
        cull_bvh.set_node_visibility(scene_graph);
        if cull_bvh.is_dirty() {
            *cull_bvh = CullBvh::build(scene_graph, 16);
            self.cached_scene_bounds = scene_graph.compute_scene_bounds();
            self.shadow_dirty = [true; MAX_FRAMES_IN_FLIGHT];
        } else if meshes_moved {
            self.cached_scene_bounds = scene_graph.compute_scene_bounds();
            self.shadow_dirty = [true; MAX_FRAMES_IN_FLIGHT];
        }

        let scene_bounds = if self.cached_scene_bounds.radius > 0.0 {
            self.cached_scene_bounds
        } else {
            BoundingSphere {
                center: Vec3::ZERO,
                radius: 1.0,
            }
        };
        let mut dir_lights = [DirectionalLightUniforms::default(); MAX_DIRECTIONAL_LIGHTS];
        let (dir_light_count, primary_dir_idx, primary_dir) =
            self.dir_light_table.pack(&mut dir_lights);
        let light_pos = primary_dir * 70.0;
        let light_moved = self.last_light_pos[frame].distance(light_pos) > 0.001;
        let light_space_matrix = fit_directional_shadow_matrix(camera, &scene_bounds, light_pos);
        let cascade_count = (self.shadow_cascades as usize).clamp(1, MAX_SHADOW_CASCADES);
        let cascade_splits = shadow_cascade_splits(cascade_count);
        let mut cascade_matrices = [light_space_matrix; MAX_SHADOW_CASCADES];
        for (i, split) in cascade_splits.iter().enumerate().take(cascade_count) {
            cascade_matrices[i] = fit_cascade_shadow_matrix(camera, split[0], split[1], light_pos);
        }
        let cascade_changed = cascade_matrices != self.last_cascade_matrices[frame]
            || cascade_count != self.last_cascade_count[frame];
        if cascade_changed {
            self.last_cascade_matrices[frame] = cascade_matrices;
            self.last_cascade_count[frame] = cascade_count;
        }

        let vw = self.swapchain_extent.width.max(1) as f32;
        let vh = self.swapchain_extent.height.max(1) as f32;
        let (probe_position, probe_box_min, probe_box_max) = self
            .reflection_probes
            .iter()
            .filter(|p| p.baked)
            .min_by(|a, b| {
                a.position
                    .distance_squared(camera.position)
                    .total_cmp(&b.position.distance_squared(camera.position))
            })
            .map(|p| {
                (
                    [p.position.x, p.position.y, p.position.z, p.radius],
                    [
                        p.aabb_min.x,
                        p.aabb_min.y,
                        p.aabb_min.z,
                        if p.parallax_corrected { 1.0 } else { 0.0 },
                    ],
                    [p.aabb_max.x, p.aabb_max.y, p.aabb_max.z, 0.0],
                )
            })
            .unwrap_or(([0.0; 4], [0.0; 4], [0.0; 4]));

        // B-089: per-light cube/spot shadow matrices. Slot order matches the
        // packed LightUniforms array (live lights in slot order).
        let shadow_slot_count = if self.local_lights_enabled {
            self.light_table.len()
        } else {
            0
        };
        let local_shadows_enabled =
            self.local_light_shadows_enabled && self.local_lights_enabled && shadow_slot_count > 0;
        let mut local_shadows = [LocalShadowUniforms::default(); MAX_LOCAL_SHADOW_LIGHTS];
        if local_shadows_enabled {
            let near = 0.1f32;
            for (slot, light) in self.light_table.lights.iter().flatten().enumerate() {
                if slot >= MAX_LOCAL_SHADOW_LIGHTS {
                    break;
                }
                if matches!(light.kind, LightType::Rect | LightType::Tube) {
                    continue;
                }
                let entry = &mut local_shadows[slot];
                entry.position_far = [
                    light.position.x,
                    light.position.y,
                    light.position.z,
                    light.range.max(0.001),
                ];
                entry.params = [
                    slot as f32,
                    if light.kind == LightType::Spot { 1.0 } else { 6.0 },
                    near,
                    1.0,
                ];
                if light.kind == LightType::Spot {
                    let dir = if light.direction.length_squared() > 1e-12 {
                        light.direction.normalize()
                    } else {
                        Vec3::new(0.0, -1.0, 0.0)
                    };
                    let up = spot_up_for_direction(dir);
                    let view = Mat4::look_at_rh(light.position, light.position + dir, up);
                    let proj = vulkan_clip_matrix()
                        * Mat4::perspective_rh_gl(
                            (2.0 * light.outer_cone.max(0.01))
                                .clamp(0.01, std::f32::consts::PI - 0.01),
                            1.0,
                            near,
                            light.range.max(0.001),
                        );
                    let m = proj * view;
                    entry.spot_matrix = m.to_cols_array_2d();
                    entry.face_matrices[0] = entry.spot_matrix;
                } else {
                    let proj = vulkan_clip_matrix()
                        * Mat4::perspective_rh_gl(
                            std::f32::consts::FRAC_PI_2,
                            1.0,
                            near,
                            light.range.max(0.001),
                        );
                    for face in 0..6 {
                        let (dir, up) = cube_face_dir_up(face);
                        let view = Mat4::look_at_rh(light.position, light.position + dir, -up);
                        entry.face_matrices[face] = (proj * view).to_cols_array_2d();
                    }
                }
            }
        }
        // Compositor gates resolved once per frame (B-091): a disabled node turns
        // its GPU work off without reordering the chain.
        let node_enabled = |pass: PostPass| -> bool {
            self.post_chain
                .iter()
                .any(|n| n.pass == pass && n.enabled)
        };
        let ssr_pass_enabled = node_enabled(PostPass::Ssr);
        let tonemap_pass_enabled = node_enabled(PostPass::Tonemap);
        let bloom_pass_enabled = node_enabled(PostPass::Bloom);
        let ssao_pass_enabled = node_enabled(PostPass::Ssao);
        let sr_enabled = self.reflections_enabled && ssr_pass_enabled;
        let tonemap_active = self.tonemapping_enabled
            && self.tonemap_mode != TonemapMode::None
            && tonemap_pass_enabled;
        let exposure_active = (self.exposure - 1.0).abs() > 1e-4;
        let bloom_active = self.hdr_target && self.post_resources.is_some() && bloom_pass_enabled;
        let ssao_active = self.hdr_target && self.post_resources.is_some() && ssao_pass_enabled;
        let fog_active = self.hdr_target && self.post_resources.is_some() && self.fog_config.enabled;
        let fxaa_chain_allows = self
            .post_chain
            .iter()
            .find(|n| n.pass == PostPass::Fxaa)
            .map(|n| n.enabled)
            .unwrap_or(true);
        let fxaa_active = self.hdr_target
            && self.post_resources.is_some()
            && self.fxaa_config.enabled
            && fxaa_chain_allows;
        let dof_chain_allows = self
            .post_chain
            .iter()
            .find(|n| n.pass == PostPass::DepthOfField)
            .map(|n| n.enabled)
            .unwrap_or(true);
        let dof_active = self.hdr_target
            && self.post_resources.is_some()
            && self.dof_config.enabled
            && dof_chain_allows;
        let mb_chain_allows = self
            .post_chain
            .iter()
            .find(|n| n.pass == PostPass::MotionBlur)
            .map(|n| n.enabled)
            .unwrap_or(true);
        let motion_blur_active = self.hdr_target
            && self.post_resources.is_some()
            && self.motion_blur_config.enabled
            && mb_chain_allows;
        let lut_chain_allows = self
            .post_chain
            .iter()
            .find(|n| n.pass == PostPass::ColorGrading)
            .map(|n| n.enabled)
            .unwrap_or(true);
        let lut_active = self.hdr_target
            && self.post_resources.is_some()
            && self.lut_config.enabled
            && lut_chain_allows;
        let curr_view_proj = vulkan_clip_matrix()
            * Mat4::from_cols_array_2d(&camera.projection_matrix)
            * Mat4::from_cols_array_2d(&camera.modelview_matrix);
        let oit_enabled = self.oit_enabled && self.hdr_target && self.post_resources.is_some();
        let oit_active;
        let perm_key = crate::shader::ShaderPermutationKey::new(
            if self.local_lights_enabled {
                self.light_table.len()
            } else {
                0
            },
            self.shadow_cascades,
            self.ray_tracing.active() && self.active_shader_name == "default",
            tonemap_active,
        );
        if self.last_permutation_key != Some(perm_key) {
            self.ensure_permutation_cached(perm_key);
            self.last_permutation_key = Some(perm_key);
        }

        let uniforms = FrameUniforms {
            projection: camera.projection_matrix,
            view: camera.modelview_matrix,
            light_space_matrix: light_space_matrix.to_cols_array_2d(),
            light_pos: [
                light_pos.x,
                light_pos.y,
                light_pos.z,
                if self.shadows_enabled { 1.0 } else { 0.0 },
            ],
            camera_pos: extract_camera_world_pos(&camera.modelview_matrix),
            reflection_params: [
                if sr_enabled { 1.0 } else { 0.0 },
                if self.skybox_enabled { 1.0 } else { 0.0 },
                if self.skybox_has_cubemap { 1.0 } else { 0.0 },
                if self.reflections_history_valid && self.swapchain_transfer_src {
                    1.0
                } else {
                    0.0
                },
            ],
            viewport: [vw, vh, 1.0 / vw, 1.0 / vh],
            inv_view_proj: reflection_inv_view_proj(
                &camera.projection_matrix,
                &camera.modelview_matrix,
            )
            .to_cols_array_2d(),
            light_params: [
                if self.local_lights_enabled { 1.0 } else { 0.0 },
                0.0,
                // On HDR targets ACES runs at the end of `post_composite.comp` so
                // SSAO, OIT, and bloom stay strictly in linear HDR space. Only
                // the direct-to-swapchain fallback tonemaps inside `vulkan.frag`.
                if tonemap_active && !self.hdr_target {
                    1.0
                } else {
                    0.0
                },
                // Prefiltered IBL mip count (0 disables skybox-based IBL, B-090).
                if self.skybox_has_cubemap {
                    self.skybox_cubemap.mip_levels as f32
                } else {
                    0.0
                },
            ],
            cascade_light_space: cascade_matrices.map(|m| m.to_cols_array_2d()),
            cascade_splits: [
                cascade_splits[0][1],
                cascade_splits[1][1],
                cascade_splits[2][1],
                cascade_count as f32,
            ],
            probe_position,
            local_shadows,
            dir_light_params: [dir_light_count as f32, primary_dir_idx as f32, 0.0, 0.0],
            dir_lights,
            probe_box_min,
            probe_box_max,
            cluster_params: crate::forward_plus::cluster_params(camera.near(), camera.far()),
            decal_params: [0.0; 4],
        };
        let mut uniforms = uniforms;
        let light_count = if self.local_lights_enabled {
            let cap = self.light_table.len().min(MAX_LIGHTS);
            self.light_pack_scratch.resize(cap.max(1), LightUniforms::default());
            let packed = self.light_table.pack(&mut self.light_pack_scratch);
            let light_ptr = self.ensure_light_ssbo(frame, packed)?;
            let copy_count = packed.max(1);
            let bytes = bytemuck::cast_slice::<LightUniforms, u8>(
                &self.light_pack_scratch[..copy_count],
            );
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), light_ptr, bytes.len());
            }
            packed
        } else {
            0
        };
        uniforms.light_params[1] = light_count as f32;
        let decal_count = if self.decals_enabled && !self.decal_table.is_empty() {
            let cap = self.decal_table.len().min(MAX_DECALS);
            self.decal_pack_scratch.resize(cap.max(1), DecalUniforms::default());
            let packed = self.decal_table.pack(&mut self.decal_pack_scratch);
            let decal_ptr = self.ensure_decal_ssbo(frame, packed)?;
            let copy_count = packed.max(1);
            let bytes = bytemuck::cast_slice::<DecalUniforms, u8>(
                &self.decal_pack_scratch[..copy_count],
            );
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), decal_ptr, bytes.len());
            }
            packed
        } else {
            0
        };
        uniforms.decal_params = [
            decal_count as f32,
            crate::forward_plus::MAX_DECALS_PER_CLUSTER as f32,
            if decal_count > 0 { 1.0 } else { 0.0 },
            0.0,
        ];
        let forward_plus_active = self.forward_plus_enabled
            && ((self.local_lights_enabled && light_count > 0) || decal_count > 0);
        let tile_dims = if forward_plus_active {
            crate::forward_plus::tile_grid(self.swapchain_extent.width, self.swapchain_extent.height)
        } else {
            (1, 1)
        };
        self.forward_plus_tiles = tile_dims;
        let froxel_total =
            (tile_dims.0 as usize) * (tile_dims.1 as usize) * (crate::forward_plus::Z_SLICES as usize);
        let forward_plus_mapped = self.ensure_forward_plus_buffer(frame, froxel_total.max(1))?;
        let decal_grid_mapped = self.ensure_decal_grid_buffer(frame, froxel_total.max(1))?;

        if !forward_plus_active {
            uniforms.cluster_params[2] = 0.0;
        }
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytemuck::bytes_of(&uniforms).as_ptr(),
                self.frame_ubo_mapped[frame],
                std::mem::size_of::<FrameUniforms>(),
            );
        }

        let rt_wanted = self.ray_tracing.enabled
            && self.ray_tracing.supported
            && self.active_shader_name == "default";
        if rt_wanted && (self.ray_tracing.dirty || !self.ray_tracing.built) {
            self.rebuild_ray_tracing(scene, mesh_infos)?;
        }
        let rt_active = rt_wanted && self.ray_tracing.active();

        let need_shadow_pass = self.shadows_enabled
            && !rt_active
            && (self.shadow_dirty[frame]
                || light_moved
                || cascade_changed
                || self.last_light_space_matrix[frame] != light_space_matrix);
        if need_shadow_pass {
            self.last_light_pos[frame] = light_pos;
            self.last_light_space_matrix[frame] = light_space_matrix;
            self.shadow_dirty[frame] = false;
        }

        unsafe {
            self.device.reset_fences(&[self.in_flight_fences[frame]])?;
            self.device.reset_command_buffer(
                self.command_buffers[frame],
                vk::CommandBufferResetFlags::empty(),
            )?;
        }

        let frustum = Frustum::from_modelview_and_projection_2d(
            &camera.modelview_matrix,
            &camera.projection_matrix,
        );
        cull_bvh.collect_visible_into(
            scene_graph,
            &frustum,
            &mut self.cull_scratch,
            &mut self.visible_meshes,
        );
        self.visible_meshes.sort_unstable_by_key(|&idx| {
            let info = &mesh_infos[idx];
            (info.is_double_sided(), info.material_index, info.texture_index)
        });

        let cmd = self.command_buffers[frame];
        let begin_info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        let clear_values = [
            vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: [0.38, 0.68, 0.92, 1.0],
                },
            },
            vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: 1.0,
                    stencil: 0,
                },
            },
        ];
        let rp_begin = vk::RenderPassBeginInfo::default()
            .render_pass(self.render_pass)
            .framebuffer(
                self.framebuffers[if self.hdr_target {
                    frame
                } else {
                    image_index as usize
                }],
            )
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: self.swapchain_extent,
            })
            .clear_values(&clear_values);

        let viewport = vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: self.swapchain_extent.width as f32,
            height: self.swapchain_extent.height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let scissor = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: self.swapchain_extent,
        };

        let mut draw_calls = 0usize;
        let mut visible_indices = 0usize;
        let lit_layout = if rt_active {
            self.ray_tracing.pipeline_layout
        } else {
            self.pipeline_layout
        };
        let lit_pipeline = if rt_active {
            self.ray_tracing.graphics_pipeline
        } else {
            self.graphics_pipeline
        };
        let lit_pipeline_double_sided = if rt_active {
            self.ray_tracing.graphics_pipeline_double_sided
        } else {
            self.graphics_pipeline_double_sided
        };
        let lit_blend_pipeline = if rt_active {
            self.ray_tracing.blend_pipeline
        } else {
            self.blend_pipeline
        };

        // Upload per-frame skeletal skinning matrices and influences before shadow/main passes (B-096).
        self.sync_skin_buffers(frame)?;

        let lod_selections = self.select_mesh_lods(camera);

        // Plan automatic instancing batches before command recording so we can
        // upload instance transforms and run GPU frustum culling (B-143) in one
        // compute dispatch prior to the main render pass.
        let batch_items: Vec<(usize, Option<usize>, (u32, u32))> = self
            .visible_meshes
            .iter()
            .filter_map(|&mesh_idx| {
                let info = mesh_infos.get(mesh_idx)?;
                let (base, _) = self.mesh_lod_ranges.get(mesh_idx)?;
                let lod = self
                    .selected_lod_ranges
                    .get(mesh_idx)
                    .copied()
                    .unwrap_or(*base);
                (info.alive
                    && info.index_count > 0
                    && !info.has_custom_buffers
                    && !self.is_mesh_skinned(mesh_idx)
                    && info.alpha_mode != AlphaMode::Blend
                    && info.material_index.is_some())
                .then_some((mesh_idx, info.material_index, lod))
            })
            .collect();
        let (auto_batches, batched_meshes) = if self.auto_instancing_enabled {
            plan_auto_batches(&batch_items, AUTO_BATCH_MIN_COUNT)
        } else {
            (Vec::new(), Vec::new())
        };
        let auto_batches_drawn = auto_batches.len();

        let total_auto_members: usize = auto_batches
            .iter()
            .flat_map(|b| b.groups.iter().map(|g| g.2.len()))
            .sum();
        let auto_inst_ptr = if !auto_batches.is_empty() {
            self.ensure_auto_instance_buffer(frame, total_auto_members)
                .ok()
        } else {
            None
        };
        let mut auto_batch_slot_ranges: Vec<(usize, usize)> = Vec::with_capacity(auto_batches.len());
        if let Some(dst) = auto_inst_ptr {
            let mut slot = 0usize;
            for batch in &auto_batches {
                let start = slot;
                for (_first, _count, members) in &batch.groups {
                    for &mesh_idx in members {
                        unsafe {
                            *dst.add(slot) =
                                InstanceData::from_mat4(self.last_mesh_matrices[mesh_idx]);
                        }
                        slot += 1;
                    }
                }
                auto_batch_slot_ranges.push((start, slot - start));
            }
        }

        // Build GPU cull objects for manual instanced meshes and auto-instanced batches (B-143).
        let gpu_cull_active = self.gpu_culling_enabled && self.gpu_cull.is_some();
        let mut manual_indirect_slots: Vec<(usize, u32, u32)> = Vec::new();
        let mut auto_indirect_plans: Vec<(u32, u32, u32)> = Vec::new();
        let mut next_batch_id = 0u32;
        self.gpu_cull_objects_scratch.clear();
        if gpu_cull_active {
            // 1. Manual instanced meshes.
            for &mesh_idx in &self.visible_meshes {
                if batched_meshes.binary_search(&mesh_idx).is_ok() {
                    continue;
                }
                let Some(info) = mesh_infos.get(mesh_idx) else {
                    continue;
                };
                if !info.alive || info.index_count == 0 || info.alpha_mode == AlphaMode::Blend {
                    continue;
                }
                let Some(inst_buf) = self.instance_buffers.get(mesh_idx).and_then(|o| o.as_ref())
                else {
                    continue;
                };
                let (local_center, local_radius) = self
                    .mesh_bounds
                    .get(mesh_idx)
                    .copied()
                    .unwrap_or(([0.0; 3], 0.0));
                let base_model = self.last_mesh_matrices[mesh_idx];
                let (aabb_min, aabb_max, world_center, world_radius, flags) =
                    if let Some(Some(inst_mats)) = self.mesh_instance_cpu.get(mesh_idx) {
                        if inst_mats.is_empty() {
                            let (mn, mx, c, r) =
                                crate::culling::compute_world_aabb_from_local_sphere(
                                    &base_model,
                                    Vec3::from(local_center),
                                    local_radius,
                                );
                            (mn, mx, c, r, 0u32)
                        } else {
                            let mut umin = Vec3::splat(f32::MAX);
                            let mut umax = Vec3::splat(f32::MIN);
                            for &inst_m in inst_mats {
                                let world = base_model * inst_m;
                                let (mn, mx, _, _) =
                                    crate::culling::compute_world_aabb_from_local_sphere(
                                        &world,
                                        Vec3::from(local_center),
                                        local_radius,
                                    );
                                umin = umin.min(mn);
                                umax = umax.max(mx);
                            }
                            let c = (umin + umax) * 0.5;
                            let r = (umax - c).length();
                            (umin, umax, c, r, 0u32)
                        }
                    } else {
                        (
                            Vec3::ZERO,
                            Vec3::ZERO,
                            Vec3::ZERO,
                            0.0,
                            crate::culling::GPU_CULL_FLAG_FORCE_VISIBLE,
                        )
                    };
                let batch_id = next_batch_id;
                next_batch_id += 1;
                let batch_offset = self.gpu_cull_objects_scratch.len() as u32;
                self.gpu_cull_objects_scratch
                    .push(crate::culling::GpuCullObject {
                        sphere_center_radius: [
                            world_center.x,
                            world_center.y,
                            world_center.z,
                            world_radius,
                        ],
                        aabb_min: [aabb_min.x, aabb_min.y, aabb_min.z, 0.0],
                        aabb_max: [aabb_max.x, aabb_max.y, aabb_max.z, 0.0],
                        draw_cmd: crate::culling::pack_indirect_command(
                            info.index_count,
                            inst_buf.count,
                            info.first_index,
                            0,
                            0,
                        ),
                        batch_id,
                        batch_offset,
                        flags,
                    });
                manual_indirect_slots.push((mesh_idx, batch_id, batch_offset));
            }

            // 2. Automatic instancing batches (multi-draw indirect per material batch).
            if auto_inst_ptr.is_some()
                && self.multi_draw_indirect_supported
                && self.draw_indirect_first_instance_supported
            {
                for (bi, batch) in auto_batches.iter().enumerate() {
                    let batch_id = next_batch_id;
                    next_batch_id += 1;
                    let batch_offset = self.gpu_cull_objects_scratch.len() as u32;
                    let mut slot = auto_batch_slot_ranges[bi].0 as u32;
                    for (first, count, members) in &batch.groups {
                        for &mesh_idx in members {
                            let (local_center, local_radius) = self
                                .mesh_bounds
                                .get(mesh_idx)
                                .copied()
                                .unwrap_or(([0.0; 3], 0.0));
                            let (aabb_min, aabb_max, world_center, world_radius) =
                                crate::culling::compute_world_aabb_from_local_sphere(
                                    &self.last_mesh_matrices[mesh_idx],
                                    Vec3::from(local_center),
                                    local_radius,
                                );
                            self.gpu_cull_objects_scratch.push(
                                crate::culling::GpuCullObject {
                                    sphere_center_radius: [
                                        world_center.x,
                                        world_center.y,
                                        world_center.z,
                                        world_radius,
                                    ],
                                    aabb_min: [aabb_min.x, aabb_min.y, aabb_min.z, 0.0],
                                    aabb_max: [aabb_max.x, aabb_max.y, aabb_max.z, 0.0],
                                    draw_cmd: crate::culling::pack_indirect_command(
                                        *count, 1, *first, 0, slot,
                                    ),
                                    batch_id,
                                    batch_offset,
                                    flags: 0,
                                },
                            );
                            slot += 1;
                        }
                    }
                    let max_draws = self.gpu_cull_objects_scratch.len() as u32 - batch_offset;
                    auto_indirect_plans.push((batch_id, batch_offset, max_draws));
                }
            }
        }

        // Grow GPU cull buffers if needed before recording commands.
        let mut cull_indirect_buf = vk::Buffer::null();
        let mut cull_count_buf = vk::Buffer::null();
        let prev_frame = (frame + MAX_FRAMES_IN_FLIGHT - 1) % MAX_FRAMES_IN_FLIGHT;
        let curr_vp_vk = vulkan_clip_matrix()
            * Mat4::from_cols_array_2d(&camera.projection_matrix)
            * Mat4::from_cols_array_2d(&camera.modelview_matrix);
        if gpu_cull_active && !self.gpu_cull_objects_scratch.is_empty() {
            let obj_count = self.gpu_cull_objects_scratch.len();
            let batch_count = next_batch_id.max(1) as usize;
            let hiz_prev_info = self
                .hiz
                .as_ref()
                .filter(|_| self.hiz_culling_enabled)
                .map(|h| {
                    let pf = &h.frames[prev_frame];
                    (
                        pf.valid && pf.extent == self.swapchain_extent && pf.full_view != vk::ImageView::null(),
                        pf.full_view,
                        h.sampler,
                        pf.extent,
                        pf.mip_levels,
                        pf.view_proj_vk,
                    )
                });
            if let Some(cull) = self.gpu_cull.as_mut() {
                let (use_hiz, hiz_view, hiz_sampler, hiz_ext, hiz_mips, hiz_vp) =
                    match hiz_prev_info {
                        Some((true, v, s, ext, mips, vp)) => (true, v, s, ext, mips, vp),
                        _ => (
                            false,
                            cull.dummy_hiz_view,
                            cull.dummy_hiz_sampler,
                            vk::Extent2D {
                                width: 1,
                                height: 1,
                            },
                            1,
                            curr_vp_vk,
                        ),
                    };
                cull.ensure_capacity(
                    &self.instance,
                    self.physical_device,
                    &self.device,
                    frame,
                    obj_count,
                    batch_count,
                    hiz_view,
                    hiz_sampler,
                    &mut self.retired_buffers[frame],
                )?;
                let fb = &mut cull.frames[frame];
                // Bind either previous-frame Hi-Z pyramid or 1x1 dummy texture on binding 4,
                // skipping redundant descriptor writes when unchanged.
                if fb.last_hiz_view != hiz_view || fb.last_hiz_sampler != hiz_sampler {
                    let hiz_bind_info = [vk::DescriptorImageInfo::default()
                        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                        .image_view(hiz_view)
                        .sampler(hiz_sampler)];
                    let hiz_write = [vk::WriteDescriptorSet::default()
                        .dst_set(fb.descriptor_set)
                        .dst_binding(4)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(&hiz_bind_info)];
                    unsafe { self.device.update_descriptor_sets(&hiz_write, &[]) };
                    fb.last_hiz_view = hiz_view;
                    fb.last_hiz_sampler = hiz_sampler;
                }

                let vp_gl = Mat4::from_cols_array_2d(&camera.projection_matrix)
                    * Mat4::from_cols_array_2d(&camera.modelview_matrix);
                let planes = crate::culling::extract_frustum_planes_gl(&vp_gl);
                let cull_ubo = crate::culling::GpuCullUniforms {
                    view_proj: if use_hiz { hiz_vp } else { curr_vp_vk }.to_cols_array_2d(),
                    frustum_planes: planes,
                    hiz_params: [
                        hiz_ext.width as f32,
                        hiz_ext.height as f32,
                        hiz_mips as f32,
                        if use_hiz { 1.0 } else { 0.0 },
                    ],
                    object_params: [
                        obj_count as u32,
                        obj_count as u32,
                        if self.draw_indirect_count_supported {
                            1
                        } else {
                            0
                        },
                        0,
                    ],
                };
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        bytemuck::bytes_of(&cull_ubo).as_ptr(),
                        fb.ubo_mapped,
                        std::mem::size_of::<crate::culling::GpuCullUniforms>(),
                    );
                    let obj_bytes = bytemuck::cast_slice::<crate::culling::GpuCullObject, u8>(
                        &self.gpu_cull_objects_scratch,
                    );
                    std::ptr::copy_nonoverlapping(
                        obj_bytes.as_ptr(),
                        fb.objects_mapped,
                        obj_bytes.len(),
                    );
                    std::ptr::write_bytes(fb.count_mapped, 0, batch_count * std::mem::size_of::<u32>());
                }
                cull_indirect_buf = fb.indirect_buf;
                cull_count_buf = fb.count_buf;
            }
        }
        let mut gi_retired = Vec::new();
        self.gi.sync_frame(
            &self.instance,
            self.physical_device,
            &self.device,
            frame,
            self.reflection_descriptor_sets[frame],
            self.light_ssbo_buffers[frame].0,
            &mut gi_retired,
        )?;
        for (buffer, memory) in gi_retired {
            self.retired_buffers[frame].push(RetiredBuffer { buffer, memory });
        }
        unsafe {
            self.device.begin_command_buffer(cmd, &begin_info)?;
            if need_shadow_pass {
                self.record_shadow_pass(cmd, frame, mesh_infos);
            }
            // B-089: local point/spot shadow pass into the cube-array atlas.
            let mut local_shadow_slots = [0usize; MAX_LOCAL_SHADOW_LIGHTS];
            let mut local_shadow_count = 0usize;
            if self.local_light_shadows_enabled
                && self.local_lights_enabled
                && !self.local_shadow_framebuffers[frame].is_empty()
            {
                // Use packed indices among live lights to match FrameUniforms.local_shadows
                // and LightBuffer (B-196).
                for (slot, lt) in self.light_table.lights.iter().flatten().enumerate() {
                    if slot >= MAX_LOCAL_SHADOW_LIGHTS {
                        break;
                    }
                    if matches!(lt.kind, LightType::Point | LightType::Spot) {
                        local_shadow_slots[local_shadow_count] = slot;
                        local_shadow_count += 1;
                    }
                }
            }
            if local_shadow_count > 0 {
                self.record_local_shadow_pass(
                    cmd,
                    frame,
                    &local_shadow_slots[..local_shadow_count],
                    mesh_infos,
                );
            }
            if forward_plus_active {
                // Reset atomic index counters and sentinel cells before dispatching Forward3D.
                *self.cluster_indices_mapped[frame].cast::<u32>() = 0;
                *self.decal_indices_mapped[frame].cast::<u32>() = 0;
                let header = std::slice::from_raw_parts_mut(forward_plus_mapped.cast::<u32>(), 2);
                header[0] = 0;
                header[1] = 0;
                let d_header = std::slice::from_raw_parts_mut(decal_grid_mapped.cast::<u32>(), 2);
                d_header[0] = 0;
                d_header[1] = 0;
                self.device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.forward_plus_pipeline,
                );
                self.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.forward_plus_pipeline_layout,
                    0,
                    &[self.forward_plus_sets[frame]],
                    &[],
                );
                let wg = crate::forward_plus::CLUSTER_WORKGROUP_DIM;
                self.device.cmd_dispatch(
                    cmd,
                    tile_dims.0.div_ceil(wg),
                    tile_dims.1.div_ceil(wg),
                    crate::forward_plus::Z_SLICES.div_ceil(wg),
                );
                let barriers = [
                    vk::BufferMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .buffer(self.forward_plus_buffers[frame].0)
                        .offset(0)
                        .size(vk::WHOLE_SIZE),
                    vk::BufferMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .buffer(self.cluster_indices_buffers[frame].0)
                        .offset(0)
                        .size(vk::WHOLE_SIZE),
                    vk::BufferMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .buffer(self.decal_grid_buffers[frame].0)
                        .offset(0)
                        .size(vk::WHOLE_SIZE),
                    vk::BufferMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .buffer(self.decal_indices_buffers[frame].0)
                        .offset(0)
                        .size(vk::WHOLE_SIZE),
                ];
                self.device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &barriers,
                    &[],
                );
            } else {
                // Sentinel cell[0].y = u32::MAX tells localLights() & applyDecals()
                // to bypass Forward3D clusters and iterate active records directly.
                let header = std::slice::from_raw_parts_mut(forward_plus_mapped.cast::<u32>(), 2);
                header[0] = 0;
                header[1] = u32::MAX;
                let d_header = std::slice::from_raw_parts_mut(decal_grid_mapped.cast::<u32>(), 2);
                d_header[0] = 0;
                d_header[1] = u32::MAX;
            }
            if cull_indirect_buf != vk::Buffer::null() {
                if let Some(cull) = self.gpu_cull.as_ref() {
                    let fb = &cull.frames[frame];
                    self.device.cmd_bind_pipeline(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        cull.pipeline,
                    );
                    self.device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        cull.pipeline_layout,
                        0,
                        &[fb.descriptor_set],
                        &[],
                    );
                    let obj_count = self.gpu_cull_objects_scratch.len() as u32;
                    let groups = obj_count.div_ceil(crate::culling::GPU_CULL_WORKGROUP_SIZE);
                    self.device.cmd_dispatch(cmd, groups, 1, 1);
                    let cull_barriers = [
                        vk::BufferMemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                            .dst_access_mask(vk::AccessFlags::INDIRECT_COMMAND_READ)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .buffer(cull_indirect_buf)
                            .offset(0)
                            .size(vk::WHOLE_SIZE),
                        vk::BufferMemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                            .dst_access_mask(vk::AccessFlags::INDIRECT_COMMAND_READ)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .buffer(cull_count_buf)
                            .offset(0)
                            .size(vk::WHOLE_SIZE),
                    ];
                    self.device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::DRAW_INDIRECT,
                        vk::DependencyFlags::empty(),
                        &[],
                        &cull_barriers,
                        &[],
                    );
                }
            }
            if self.gi.grid.config.enabled {
                let (sun_dir, sun_color, sun_intensity) = self
                    .dir_light_table
                    .entries()
                    .into_iter()
                    .next()
                    .map(|(_, l)| (l.direction, l.color, l.intensity))
                    .unwrap_or((Vec3::new(0.3, 0.8, 0.4).normalize(), [1.0, 0.96, 0.88], 2.5));
                let rt_ds = (rt_active && self.ray_tracing.active())
                    .then_some(self.ray_tracing.descriptor_set);
                self.gi.record_update_pass(
                    &self.device,
                    cmd,
                    frame,
                    sun_dir,
                    sun_color,
                    sun_intensity,
                    self.light_pack_scratch.len() as u32,
                    rt_ds,
                );
            }
            let particle_dt = if let Some(fixed) = self.fixed_dt {
                fixed.max(0.0)
            } else {
                let now = std::time::Instant::now();
                let dt = self
                    .last_particle_instant
                    .map(|prev| now.duration_since(prev).as_secs_f32().clamp(0.0, 0.1))
                    .unwrap_or(1.0 / 60.0);
                self.last_particle_instant = Some(now);
                dt
            };
            let mut particle_retired = Vec::new();
            self.particles.sync_and_record_compute(
                &self.instance,
                self.physical_device,
                &self.device,
                cmd,
                frame,
                camera,
                particle_dt,
                &mut particle_retired,
            )?;
            for (buffer, memory) in particle_retired {
                self.retired_buffers[frame].push(RetiredBuffer { buffer, memory });
            }
            self.device
                .cmd_begin_render_pass(cmd, &rp_begin, vk::SubpassContents::INLINE);
            self.device.cmd_set_viewport(cmd, 0, &[viewport]);
            self.device.cmd_set_scissor(cmd, 0, &[scissor]);

            self.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                lit_layout,
                1,
                &[self.reflection_descriptor_sets[frame]],
                &[],
            );
            if rt_active {
                self.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    lit_layout,
                    2,
                    &[self.ray_tracing.descriptor_set],
                    &[],
                );
            }
            self.device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, lit_pipeline);
            if !rt_active {
                self.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    lit_layout,
                    2,
                    &[self.forward_plus_sets[frame]],
                    &[],
                );
            }
            self.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                lit_layout,
                3,
                &[self.skin_descriptor_sets[frame]],
                &[0],
            );
            let mut last_morph_offset = 0u32;
            let mut using_shared_buffers = true;
            self.device
                .cmd_bind_vertex_buffers(cmd, 0, &[self.vertex_buffer], &[0]);
            self.device
                .cmd_bind_index_buffer(cmd, self.index_buffer, 0, vk::IndexType::UINT32);

            self.transparent_scratch.clear();
            let cam_pos = Vec3::new(
                uniforms.camera_pos[0],
                uniforms.camera_pos[1],
                uniforms.camera_pos[2],
            );

            let mut last_bound_ds: Option<vk::DescriptorSet> = None;
            let tex_len = self.textures.len();
            let mut manual_indirect_cursor = 0usize;
            let indirect_stride =
                std::mem::size_of::<crate::culling::DrawIndexedIndirectCommand>() as u32;

            let mut cur_double_sided = false;
            for &mesh_idx in &self.visible_meshes {
                if batched_meshes.binary_search(&mesh_idx).is_ok() {
                    continue;
                }
                let Some(info) = mesh_infos.get(mesh_idx) else {
                    continue;
                };
                if !info.alive || info.index_count == 0 {
                    continue;
                }
                if info.alpha_mode == AlphaMode::Blend {
                    let center = self.last_mesh_matrices[mesh_idx].w_axis.truncate();
                    let dist_sq = center.distance_squared(cam_pos);
                    self.transparent_scratch.push((dist_sq, mesh_idx));
                    continue;
                }
                let want_ds = info.is_double_sided();
                if want_ds != cur_double_sided {
                    self.device.cmd_bind_pipeline(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        if want_ds {
                            lit_pipeline_double_sided
                        } else {
                            lit_pipeline
                        },
                    );
                    cur_double_sided = want_ds;
                }
                if info.has_custom_buffers {
                    if let Some(Some(custom)) = self.custom_mesh_buffers.get(mesh_idx) {
                        self.device
                            .cmd_bind_vertex_buffers(cmd, 0, &[custom.vertex_buffer], &[0]);
                        self.device.cmd_bind_index_buffer(
                            cmd,
                            custom.index_buffer,
                            0,
                            vk::IndexType::UINT32,
                        );
                        using_shared_buffers = false;
                    } else {
                        continue;
                    }
                } else if !using_shared_buffers {
                    self.device
                        .cmd_bind_vertex_buffers(cmd, 0, &[self.vertex_buffer], &[0]);
                    self.device.cmd_bind_index_buffer(
                        cmd,
                        self.index_buffer,
                        0,
                        vk::IndexType::UINT32,
                    );
                    using_shared_buffers = true;
                }
                draw_calls += 1;
                visible_indices += info.index_count as usize;

                let ds = info
                    .material_index
                    .and_then(|mi| self.materials.get(mi))
                    .and_then(|m| m.as_ref())
                    .map(|m| m.descriptor_sets[frame])
                    .or_else(|| {
                        let mut tex_idx = info.texture_index.min(tex_len.saturating_sub(1));
                        if self
                            .textures
                            .get(tex_idx)
                            .and_then(|t| t.as_ref())
                            .is_none()
                        {
                            tex_idx = 0;
                        }
                        self.textures
                            .get(tex_idx)
                            .and_then(|t| t.as_ref())
                            .map(|t| t.descriptor_sets[frame])
                    });
                if let Some(ds) = ds {
                    if last_bound_ds != Some(ds) {
                        if rt_active {
                            self.device.cmd_bind_descriptor_sets(
                                cmd,
                                vk::PipelineBindPoint::GRAPHICS,
                                lit_layout,
                                0,
                                &[
                                    ds,
                                    self.reflection_descriptor_sets[frame],
                                    self.ray_tracing.descriptor_set,
                                ],
                                &[],
                            );
                        } else {
                            self.device.cmd_bind_descriptor_sets(
                                cmd,
                                vk::PipelineBindPoint::GRAPHICS,
                                lit_layout,
                                0,
                                &[ds, self.reflection_descriptor_sets[frame]],
                                &[],
                            );
                        }
                        last_bound_ds = Some(ds);
                    }
                }

                let pc = self.push_constants_for_mesh(
                    mesh_idx,
                    self.last_mesh_matrices[mesh_idx],
                    self.last_mesh_normal_cols[mesh_idx],
                    info.material_diffuse,
                );
                self.bind_morph_offset_if_changed(
                    cmd,
                    lit_layout,
                    3,
                    frame,
                    mesh_idx,
                    &mut last_morph_offset,
                );
                self.device.cmd_push_constants(
                    cmd,
                    lit_layout,
                    vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                    0,
                    bytemuck::bytes_of(&pc),
                );
                let (inst_buf, inst_count) = self
                    .instance_buffers
                    .get(mesh_idx)
                    .and_then(|o| o.as_ref())
                    .map(|b| (b.buffer, b.count))
                    .unwrap_or((self.default_instance_buffer, 1));
                self.device
                    .cmd_bind_vertex_buffers(cmd, 1, &[inst_buf], &[0]);
                if let Some(&(_, batch_id, batch_offset)) = manual_indirect_slots
                    .get(manual_indirect_cursor)
                    .filter(|e| e.0 == mesh_idx)
                {
                    manual_indirect_cursor += 1;
                    let cmd_offset =
                        (batch_offset as vk::DeviceSize) * (indirect_stride as vk::DeviceSize);
                    if self.draw_indirect_count_supported {
                        let cnt_offset =
                            (batch_id as vk::DeviceSize) * (std::mem::size_of::<u32>() as vk::DeviceSize);
                        self.device.cmd_draw_indexed_indirect_count(
                            cmd,
                            cull_indirect_buf,
                            cmd_offset,
                            cull_count_buf,
                            cnt_offset,
                            1,
                            indirect_stride,
                        );
                    } else {
                        self.device.cmd_draw_indexed_indirect(
                            cmd,
                            cull_indirect_buf,
                            cmd_offset,
                            1,
                            indirect_stride,
                        );
                    }
                } else {
                    self.device.cmd_draw_indexed(
                        cmd,
                        info.index_count,
                        inst_count,
                        info.first_index,
                        0,
                        0,
                    );
                }
            }

            // Instanced batches: one descriptor bind per material, multi-draw indirect
            // when GPU culling is active (B-143), otherwise one draw per geometry group.
            if !auto_batches.is_empty() {
                if !using_shared_buffers {
                    self.device
                        .cmd_bind_vertex_buffers(cmd, 0, &[self.vertex_buffer], &[0]);
                    self.device.cmd_bind_index_buffer(
                        cmd,
                        self.index_buffer,
                        0,
                        vk::IndexType::UINT32,
                    );
                }
                if auto_inst_ptr.is_some() {
                    let use_indirect = !auto_indirect_plans.is_empty()
                        && cull_indirect_buf != vk::Buffer::null();
                    let inst_buf = self.auto_instance_buffers[frame].0;
                    for (bi, batch) in auto_batches.iter().enumerate() {
                        let batch_ds = batch
                            .groups
                            .first()
                            .and_then(|g| g.2.first())
                            .and_then(|&mi| mesh_infos.get(mi))
                            .map(|info| info.is_double_sided())
                            .unwrap_or(false);
                        if batch_ds != cur_double_sided {
                            self.device.cmd_bind_pipeline(
                                cmd,
                                vk::PipelineBindPoint::GRAPHICS,
                                if batch_ds {
                                    lit_pipeline_double_sided
                                } else {
                                    lit_pipeline
                                },
                            );
                            cur_double_sided = batch_ds;
                        }
                        let ds = batch
                            .material_index
                            .and_then(|mi| self.materials.get(mi))
                            .and_then(|m| m.as_ref())
                            .map(|m| m.descriptor_sets[frame]);
                        if let Some(ds) = ds {
                            if rt_active {
                                self.device.cmd_bind_descriptor_sets(
                                    cmd,
                                    vk::PipelineBindPoint::GRAPHICS,
                                    lit_layout,
                                    0,
                                    &[
                                        ds,
                                        self.reflection_descriptor_sets[frame],
                                        self.ray_tracing.descriptor_set,
                                    ],
                                    &[],
                                );
                            } else {
                                self.device.cmd_bind_descriptor_sets(
                                    cmd,
                                    vk::PipelineBindPoint::GRAPHICS,
                                    lit_layout,
                                    0,
                                    &[ds, self.reflection_descriptor_sets[frame]],
                                    &[],
                                );
                            }
                        }
                        let pc = PushConstants {
                            model: Mat4::IDENTITY.to_cols_array_2d(),
                            normal_cols: [
                                [0.0, 0.0, 0.0, 0.0],
                                [0.0, 0.0, 0.0, 0.0],
                                [0.0, 0.0, 0.0, 0.0],
                            ],
                            material_diffuse: batch
                                .material_index
                                .and_then(|mi| {
                                    mesh_infos.iter().find(|i| i.material_index == Some(mi))
                                })
                                .map(|i| i.material_diffuse)
                                .unwrap_or([1.0, 1.0, 1.0, 0.0]),
                        };
                        self.device.cmd_push_constants(
                            cmd,
                            lit_layout,
                            vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                            0,
                            bytemuck::bytes_of(&pc),
                        );
                        if use_indirect {
                            let (batch_id, batch_offset, max_draws) = auto_indirect_plans[bi];
                            self.device
                                .cmd_bind_vertex_buffers(cmd, 1, &[inst_buf], &[0]);
                            let cmd_offset = (batch_offset as vk::DeviceSize)
                                * (indirect_stride as vk::DeviceSize);
                            if self.draw_indirect_count_supported {
                                let cnt_offset = (batch_id as vk::DeviceSize)
                                    * (std::mem::size_of::<u32>() as vk::DeviceSize);
                                self.device.cmd_draw_indexed_indirect_count(
                                    cmd,
                                    cull_indirect_buf,
                                    cmd_offset,
                                    cull_count_buf,
                                    cnt_offset,
                                    max_draws,
                                    indirect_stride,
                                );
                            } else {
                                self.device.cmd_draw_indexed_indirect(
                                    cmd,
                                    cull_indirect_buf,
                                    cmd_offset,
                                    max_draws,
                                    indirect_stride,
                                );
                            }
                            draw_calls += 1;
                            for (_first, count, members) in &batch.groups {
                                visible_indices += (*count as usize) * members.len();
                            }
                        } else {
                            let mut slot = auto_batch_slot_ranges[bi].0;
                            for (first, count, members) in &batch.groups {
                                self.device.cmd_bind_vertex_buffers(
                                    cmd,
                                    1,
                                    &[inst_buf],
                                    &[(slot * std::mem::size_of::<InstanceData>())
                                        as vk::DeviceSize],
                                );
                                self.device.cmd_draw_indexed(
                                    cmd,
                                    *count,
                                    members.len() as u32,
                                    *first,
                                    0,
                                    0,
                                );
                                slot += members.len();
                                draw_calls += 1;
                                visible_indices += (*count as usize) * members.len();
                            }
                        }
                    }
                } else {
                    // Fall back to individual draws for every batched mesh.
                    let mut cur_mat_ds = vk::DescriptorSet::null();
                    for &mesh_idx in &batched_meshes {
                        if let Some(info) = mesh_infos.get(mesh_idx) {
                            let want_ds = info.is_double_sided();
                            if want_ds != cur_double_sided {
                                self.device.cmd_bind_pipeline(
                                    cmd,
                                    vk::PipelineBindPoint::GRAPHICS,
                                    if want_ds {
                                        lit_pipeline_double_sided
                                    } else {
                                        lit_pipeline
                                    },
                                );
                                cur_double_sided = want_ds;
                            }
                            let ds = info
                                .material_index
                                .and_then(|mi| self.materials.get(mi))
                                .and_then(|m| m.as_ref())
                                .map(|m| m.descriptor_sets[frame]);
                            if let Some(ds) = ds {
                                if ds != cur_mat_ds {
                                    if rt_active {
                                        self.device.cmd_bind_descriptor_sets(
                                            cmd,
                                            vk::PipelineBindPoint::GRAPHICS,
                                            lit_layout,
                                            0,
                                            &[
                                                ds,
                                                self.reflection_descriptor_sets[frame],
                                                self.ray_tracing.descriptor_set,
                                            ],
                                            &[],
                                        );
                                    } else {
                                        self.device.cmd_bind_descriptor_sets(
                                            cmd,
                                            vk::PipelineBindPoint::GRAPHICS,
                                            lit_layout,
                                            0,
                                            &[ds, self.reflection_descriptor_sets[frame]],
                                            &[],
                                        );
                                    }
                                    cur_mat_ds = ds;
                                }
                            }
                            let (first, count) = self.selected_lod_ranges[mesh_idx];
                            let pc = PushConstants {
                                model: self.last_mesh_matrices[mesh_idx].to_cols_array_2d(),
                                normal_cols: self.last_mesh_normal_cols[mesh_idx],
                                material_diffuse: info.material_diffuse,
                            };
                            self.device.cmd_push_constants(
                                cmd,
                                lit_layout,
                                vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                                0,
                                bytemuck::bytes_of(&pc),
                            );
                            self.device.cmd_bind_vertex_buffers(
                                cmd,
                                1,
                                &[self.default_instance_buffer],
                                &[0],
                            );
                            self.device.cmd_draw_indexed(cmd, count, 1, first, 0, 0);
                            draw_calls += 1;
                            visible_indices += count as usize;
                        }
                    }
                }
                // Restore the identity instance binding for later passes.
                self.device
                    .cmd_bind_vertex_buffers(cmd, 1, &[self.default_instance_buffer], &[0]);
            }

            // Draw skybox after opaque geometry so early-Z rejects occluded background fragments.
            if self.skybox_enabled {
                self.device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.skybox_pipeline,
                );
                self.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.skybox_pipeline_layout,
                    0,
                    &[self.skybox_cubemap.descriptor_sets[frame]],
                    &[],
                );
                self.device
                    .cmd_bind_vertex_buffers(cmd, 0, &[self.skybox_vertex_buffer], &[0]);
                self.device.cmd_bind_index_buffer(
                    cmd,
                    self.skybox_index_buffer,
                    0,
                    vk::IndexType::UINT32,
                );
                let sky_pc = SkyboxPushConstants {
                    params: [
                        if self.skybox_has_cubemap { 1.0 } else { 0.0 },
                        1.0,
                        0.0,
                        0.0,
                    ],
                };
                self.device.cmd_push_constants(
                    cmd,
                    self.skybox_pipeline_layout,
                    vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                    0,
                    bytemuck::bytes_of(&sky_pc),
                );
                self.device
                    .cmd_draw_indexed(cmd, SKYBOX_CUBE_INDICES.len() as u32, 1, 0, 0, 0);
            }

            // Draw alpha-blended transparent meshes back-to-front after skybox when OIT is off.
            oit_active = oit_enabled && !self.transparent_scratch.is_empty();
            if !self.transparent_scratch.is_empty() && !oit_active {
                self.transparent_scratch
                    .sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
                self.device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    lit_blend_pipeline,
                );
                self.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    lit_layout,
                    1,
                    &[self.reflection_descriptor_sets[frame]],
                    &[],
                );
                if rt_active {
                    self.device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        lit_layout,
                        2,
                        &[self.ray_tracing.descriptor_set],
                        &[],
                    );
                } else {
                    self.device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        lit_layout,
                        2,
                        &[self.forward_plus_sets[frame]],
                        &[],
                    );
                }
                self.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    lit_layout,
                    3,
                    &[self.skin_descriptor_sets[frame]],
                    &[0],
                );
                let mut last_morph_offset_t = 0u32;
                let mut using_shared_t = false;
                let mut last_bound_ds_t: Option<vk::DescriptorSet> = None;
                for &(_, mesh_idx) in &self.transparent_scratch {
                    let info = &mesh_infos[mesh_idx];
                    if info.has_custom_buffers {
                        if let Some(Some(custom)) = self.custom_mesh_buffers.get(mesh_idx) {
                            self.device.cmd_bind_vertex_buffers(
                                cmd,
                                0,
                                &[custom.vertex_buffer],
                                &[0],
                            );
                            self.device.cmd_bind_index_buffer(
                                cmd,
                                custom.index_buffer,
                                0,
                                vk::IndexType::UINT32,
                            );
                            using_shared_t = false;
                        } else {
                            continue;
                        }
                    } else if !using_shared_t {
                        self.device
                            .cmd_bind_vertex_buffers(cmd, 0, &[self.vertex_buffer], &[0]);
                        self.device.cmd_bind_index_buffer(
                            cmd,
                            self.index_buffer,
                            0,
                            vk::IndexType::UINT32,
                        );
                        using_shared_t = true;
                    }
                    draw_calls += 1;
                    visible_indices += info.index_count as usize;
                    let ds = info
                        .material_index
                        .and_then(|mi| self.materials.get(mi))
                        .and_then(|m| m.as_ref())
                        .map(|m| m.descriptor_sets[frame])
                        .or_else(|| {
                            let mut tex_idx = info.texture_index.min(tex_len.saturating_sub(1));
                            if self
                                .textures
                                .get(tex_idx)
                                .and_then(|t| t.as_ref())
                                .is_none()
                            {
                                tex_idx = 0;
                            }
                            self.textures
                                .get(tex_idx)
                                .and_then(|t| t.as_ref())
                                .map(|t| t.descriptor_sets[frame])
                        });
                    if let Some(ds) = ds {
                        if last_bound_ds_t != Some(ds) {
                            if rt_active {
                                self.device.cmd_bind_descriptor_sets(
                                    cmd,
                                    vk::PipelineBindPoint::GRAPHICS,
                                    lit_layout,
                                    0,
                                    &[
                                        ds,
                                        self.reflection_descriptor_sets[frame],
                                        self.ray_tracing.descriptor_set,
                                    ],
                                    &[],
                                );
                            } else {
                                self.device.cmd_bind_descriptor_sets(
                                    cmd,
                                    vk::PipelineBindPoint::GRAPHICS,
                                    lit_layout,
                                    0,
                                    &[ds, self.reflection_descriptor_sets[frame]],
                                    &[],
                                );
                            }
                            last_bound_ds_t = Some(ds);
                        }
                    }
                    let pc = self.push_constants_for_mesh(
                        mesh_idx,
                        self.last_mesh_matrices[mesh_idx],
                        self.last_mesh_normal_cols[mesh_idx],
                        info.material_diffuse,
                    );
                    self.bind_morph_offset_if_changed(
                        cmd,
                        lit_layout,
                        3,
                        frame,
                        mesh_idx,
                        &mut last_morph_offset_t,
                    );
                    self.device.cmd_push_constants(
                        cmd,
                        lit_layout,
                        vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                        0,
                        bytemuck::bytes_of(&pc),
                    );
                    let (inst_buf, inst_count) = self
                        .instance_buffers
                        .get(mesh_idx)
                        .and_then(|o| o.as_ref())
                        .map(|b| (b.buffer, b.count))
                        .unwrap_or((self.default_instance_buffer, 1));
                    self.device
                        .cmd_bind_vertex_buffers(cmd, 1, &[inst_buf], &[0]);
                    self.device.cmd_draw_indexed(
                        cmd,
                        info.index_count,
                        inst_count,
                        info.first_index,
                        0,
                        0,
                    );
                }
            }

            self.particles.record_draw(&self.device, cmd, frame);
            self.device.cmd_end_render_pass(cmd);
            self.capture_reflection_history(cmd, frame, image_index);

            // Build current-frame Hi-Z depth pyramid for next frame's occlusion test (B-148).
            if self.hiz_culling_enabled && self.gpu_culling_enabled {
                let hiz_depth_img = self.ssr_depth_resolve_image[frame].unwrap_or(self.depth_image[frame]);
                if let Some(hiz) = self.hiz.as_mut() {
                    hiz.record_build(&self.device, cmd, frame, hiz_depth_img, curr_vp_vk);
                }
            }

            // Weighted blended OIT accumulation pass (B-097): draws transparent
            // meshes unsorted into accum (RGBA16F) + revealage (R16F) against the
            // read-only scene depth buffer.
            if oit_active {
                if let Some(post) = self.post_resources.as_ref() {
                    let oit_begin = vk::RenderPassBeginInfo::default()
                        .render_pass(post.oit_render_pass)
                        .framebuffer(post.frames[frame].oit_framebuffer)
                        .render_area(vk::Rect2D {
                            offset: vk::Offset2D { x: 0, y: 0 },
                            extent: self.swapchain_extent,
                        })
                        .clear_values(&[
                            vk::ClearValue {
                                color: vk::ClearColorValue {
                                    float32: [0.0, 0.0, 0.0, 0.0],
                                },
                            },
                            vk::ClearValue {
                                color: vk::ClearColorValue {
                                    float32: [1.0, 0.0, 0.0, 0.0],
                                },
                            },
                        ]);
                    self.device
                        .cmd_begin_render_pass(cmd, &oit_begin, vk::SubpassContents::INLINE);
                    self.device.cmd_set_viewport(cmd, 0, &[viewport]);
                    self.device.cmd_set_scissor(cmd, 0, &[scissor]);
                    self.device.cmd_bind_pipeline(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        post.oit_pipeline,
                    );
                    self.device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        self.pipeline_layout,
                        1,
                        &[self.reflection_descriptor_sets[frame]],
                        &[],
                    );
                    self.device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        self.pipeline_layout,
                        2,
                        &[self.forward_plus_sets[frame]],
                        &[],
                    );
                    self.device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        self.pipeline_layout,
                        3,
                        &[self.skin_descriptor_sets[frame]],
                        &[0],
                    );
                    let mut last_morph_offset_oit = 0u32;
                    let mut using_shared_oit = false;
                    let mut last_bound_ds_oit: Option<vk::DescriptorSet> = None;
                    for &(_, mesh_idx) in &self.transparent_scratch {
                        let info = &mesh_infos[mesh_idx];
                        if info.has_custom_buffers {
                            if let Some(Some(custom)) = self.custom_mesh_buffers.get(mesh_idx) {
                                self.device.cmd_bind_vertex_buffers(
                                    cmd,
                                    0,
                                    &[custom.vertex_buffer],
                                    &[0],
                                );
                                self.device.cmd_bind_index_buffer(
                                    cmd,
                                    custom.index_buffer,
                                    0,
                                    vk::IndexType::UINT32,
                                );
                                using_shared_oit = false;
                            } else {
                                continue;
                            }
                        } else if !using_shared_oit {
                            self.device
                                .cmd_bind_vertex_buffers(cmd, 0, &[self.vertex_buffer], &[0]);
                            self.device.cmd_bind_index_buffer(
                                cmd,
                                self.index_buffer,
                                0,
                                vk::IndexType::UINT32,
                            );
                            using_shared_oit = true;
                        }
                        draw_calls += 1;
                        visible_indices += info.index_count as usize;
                        let ds = info
                            .material_index
                            .and_then(|mi| self.materials.get(mi))
                            .and_then(|m| m.as_ref())
                            .map(|m| m.descriptor_sets[frame])
                            .or_else(|| {
                                let mut tex_idx = info.texture_index.min(tex_len.saturating_sub(1));
                                if self
                                    .textures
                                    .get(tex_idx)
                                    .and_then(|t| t.as_ref())
                                    .is_none()
                                {
                                    tex_idx = 0;
                                }
                                self.textures
                                    .get(tex_idx)
                                    .and_then(|t| t.as_ref())
                                    .map(|t| t.descriptor_sets[frame])
                            });
                        if let Some(ds) = ds {
                            if last_bound_ds_oit != Some(ds) {
                                self.device.cmd_bind_descriptor_sets(
                                    cmd,
                                    vk::PipelineBindPoint::GRAPHICS,
                                    self.pipeline_layout,
                                    0,
                                    &[ds, self.reflection_descriptor_sets[frame]],
                                    &[],
                                );
                                last_bound_ds_oit = Some(ds);
                            }
                        }
                        let pc = self.push_constants_for_mesh(
                            mesh_idx,
                            self.last_mesh_matrices[mesh_idx],
                            self.last_mesh_normal_cols[mesh_idx],
                            info.material_diffuse,
                        );
                        self.bind_morph_offset_if_changed(
                            cmd,
                            self.pipeline_layout,
                            3,
                            frame,
                            mesh_idx,
                            &mut last_morph_offset_oit,
                        );
                        self.device.cmd_push_constants(
                            cmd,
                            self.pipeline_layout,
                            vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                            0,
                            bytemuck::bytes_of(&pc),
                        );
                        let (inst_buf, inst_count) = self
                            .instance_buffers
                            .get(mesh_idx)
                            .and_then(|o| o.as_ref())
                            .map(|b| (b.buffer, b.count))
                            .unwrap_or((self.default_instance_buffer, 1));
                        self.device
                            .cmd_bind_vertex_buffers(cmd, 1, &[inst_buf], &[0]);
                        self.device.cmd_draw_indexed(
                            cmd,
                            info.index_count,
                            inst_count,
                            info.first_index,
                            0,
                            0,
                        );
                    }
                    self.device.cmd_end_render_pass(cmd);
                }
            }

            // Compositor: bloom + half-res SSAO + OIT resolve + fog + exposure/tonemap + DoF + motion blur + 3D LUT + FXAA compute passes.
            if bloom_active
                || ssao_active
                || oit_active
                || fog_active
                || dof_active
                || motion_blur_active
                || lut_active
                || fxaa_active
                || tonemap_active
                || exposure_active
            {
                let hdr_layout = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
                let depth_src_image =
                    self.ssr_depth_resolve_image[frame].unwrap_or(self.depth_image[frame]);
                if let Some(post) = self.post_resources.as_mut() {
                    post.record(
                        &self.device,
                        cmd,
                        frame,
                        self.hdr_color_image[frame],
                        hdr_layout,
                        depth_src_image,
                        self.swapchain_extent,
                        camera,
                        bloom_active,
                        ssao_active,
                        oit_active,
                        tonemap_active,
                        self.exposure,
                        self.tonemap_mode,
                        fog_active,
                        light_pos,
                        fxaa_active,
                        dof_active,
                        motion_blur_active,
                        lut_active,
                        self.prev_view_proj[frame],
                        self.prev_view_proj_valid[frame],
                    );
                }
            }
            self.prev_view_proj[frame] = curr_view_proj;
            self.prev_view_proj_valid[frame] = true;
            // Compositor: the UI node controls whether editor overlays draw (B-091).
            let ui_pass_enabled = self
                .post_chain
                .iter()
                .any(|n| n.pass == PostPass::Ui && n.enabled);
            if ui_pass_enabled
                && (!self.overlay_batch.is_empty() || !self.selected_mesh_indices.is_empty())
            {
                let overlay_begin = vk::RenderPassBeginInfo::default()
                    .render_pass(self.overlay_render_pass)
                    .framebuffer(
                        self.overlay_framebuffers[if self.hdr_target {
                            frame
                        } else {
                            image_index as usize
                        }],
                    )
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: self.swapchain_extent,
                    });
                self.device
                    .cmd_begin_render_pass(cmd, &overlay_begin, vk::SubpassContents::INLINE);
                self.device.cmd_set_viewport(cmd, 0, &[viewport]);
                self.device.cmd_set_scissor(cmd, 0, &[scissor]);
                self.record_overlay_pass(cmd, frame, camera, scene, mesh_infos)?;
                self.device.cmd_end_render_pass(cmd);
            }
            let want_readback = capture_format.is_some();
            if is_headless {
                self.blit_hdr_to_headless(cmd, frame, want_readback);
            } else {
                self.blit_hdr_to_swapchain(cmd, frame, image_index);
            }
            self.device.end_command_buffer(cmd)?;
        }

        let command_buffers = [self.command_buffers[frame]];
        let render_finished = self.render_finished_semaphores[image_index as usize];
        let wait_semaphores = [self.image_available_semaphores[frame]];
        let wait_stages = [
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT | vk::PipelineStageFlags::TRANSFER,
        ];
        let signal_semaphores = [render_finished];
        let submit_info = if is_headless {
            vk::SubmitInfo::default().command_buffers(&command_buffers)
        } else {
            vk::SubmitInfo::default()
                .wait_semaphores(&wait_semaphores)
                .wait_dst_stage_mask(&wait_stages)
                .command_buffers(&command_buffers)
                .signal_semaphores(&signal_semaphores)
        };

        unsafe {
            self.device.queue_submit(
                self.graphics_queue,
                &[submit_info],
                self.in_flight_fences[frame],
            )?;
        }

        let cpu_frame_ms = cpu_start.elapsed().as_secs_f64() * 1000.0;

        let captured_image = if let Some(req_fmt) = capture_format {
            if let Some(hl) = self.headless_target.as_ref() {
                unsafe {
                    self.device
                        .wait_for_fences(&[self.in_flight_fences[frame]], true, u64::MAX)?;
                }
                let w = self.swapchain_extent.width.max(1);
                let h = self.swapchain_extent.height.max(1);
                let expected = (w as usize) * (h as usize) * 4;
                let raw = unsafe {
                    std::slice::from_raw_parts(hl.readback_mapped, expected)
                };
                let is_bgra = matches!(
                    hl.color_format,
                    vk::Format::B8G8R8A8_SRGB | vk::Format::B8G8R8A8_UNORM
                );
                let rgba = if is_bgra {
                    let mut out = Vec::with_capacity(expected);
                    for px in raw.chunks_exact(4) {
                        out.extend_from_slice(&[px[2], px[1], px[0], px[3]]);
                    }
                    out
                } else {
                    raw.to_vec()
                };
                Some(crate::capture::CapturedImage::new(w, h, req_fmt, rgba)?)
            } else {
                None
            }
        } else {
            None
        };

        if !is_headless {
            let swapchains = [self.swapchain];
            let image_indices = [image_index];
            let present_info = vk::PresentInfoKHR::default()
                .wait_semaphores(&signal_semaphores)
                .swapchains(&swapchains)
                .image_indices(&image_indices);

            let present_res = unsafe {
                self.swapchain_loader
                    .as_ref()
                    .unwrap()
                    .queue_present(self.graphics_queue, &present_info)
            };
            match present_res {
                Ok(false) => {}
                Ok(true)
                | Err(vk::Result::ERROR_OUT_OF_DATE_KHR)
                | Err(vk::Result::SUBOPTIMAL_KHR) => {
                    self.swapchain_dirty = true;
                }
                Err(e) => return Err(RendererError::from(e)),
            }
        }

        self.current_frame = (frame + 1) % MAX_FRAMES_IN_FLIGHT;
        let total_objects = mesh_infos.iter().filter(|m| m.alive).count();
        // Compositor chain: report the implemented passes that actually ran (B-091, B-092, B-097).
        let mut post_passes: Vec<PostPass> = plan_post_passes(
            &self.post_chain,
            self.hdr_target,
            self.tonemapping_enabled,
            self.reflections_enabled,
        )
        .into_iter()
        .filter(|p| is_post_pass_implemented(*p))
        .filter(|p| match p {
            PostPass::Bloom => bloom_active,
            PostPass::Ssao => ssao_active,
            PostPass::Oit => oit_active,
            _ => true,
        })
        .collect();
        if oit_active && !post_passes.contains(&PostPass::Oit) {
            let insert_at = post_passes
                .iter()
                .position(|&p| p == PostPass::Bloom || p == PostPass::Tonemap || p == PostPass::Ui)
                .unwrap_or(post_passes.len());
            post_passes.insert(insert_at, PostPass::Oit);
        }
        Ok((captured_image, RenderStats {
            visible_objects: draw_calls,
            total_objects,
            culled_objects: total_objects.saturating_sub(draw_calls),
            draw_calls,
            visible_triangles: visible_indices / 3,
            cpu_frame_ms,
            shadow_pass_rendered: need_shadow_pass,
            reflections_pass_rendered: sr_enabled,
            ray_tracing_active: self.ray_tracing.active() && self.active_shader_name == "default",
            msaa_samples: self.msaa_samples.as_raw(),
            active_lights: if self.local_lights_enabled {
                self.light_table.len()
            } else {
                0
            },
            local_shadow_lights: if self.local_light_shadows_enabled
                && self.local_lights_enabled
                && !self.local_shadow_framebuffers[frame].is_empty()
            {
                self.light_table.len()
            } else {
                0
            },
            forward_plus: forward_plus_active,
            shadow_cascades: self.shadow_cascades,
            hdr_target: self.hdr_target,
            reflection_probes: self.reflection_probes.iter().filter(|p| p.baked).count(),
            lod_selections,
            auto_batches: auto_batches_drawn,
            post_passes,
        }))
    }
}

impl Drop for VulkanState {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            for i in 0..MAX_FRAMES_IN_FLIGHT {
                if !self.frame_ubo_mapped[i].is_null() {
                    self.device.unmap_memory(self.frame_ubo_memories[i]);
                    self.frame_ubo_mapped[i] = std::ptr::null_mut();
                }
            }
            for f in 0..MAX_FRAMES_IN_FLIGHT {
                for fb in self.shadow_framebuffers[f] {
                    if fb != vk::Framebuffer::null() {
                        self.device.destroy_framebuffer(fb, None);
                    }
                }
                for view in self.shadow_layer_views[f] {
                    self.device.destroy_image_view(view, None);
                }
                self.device.destroy_image_view(self.shadow_depth_view[f], None);
                self.device.destroy_image(self.shadow_depth_image[f], None);
                self.device.free_memory(self.shadow_depth_memory[f], None);
            }
            self.device
                .destroy_pipeline(self.shadow_pipeline_double_sided, None);
            self.device.destroy_pipeline(self.shadow_pipeline, None);
            self.device
                .destroy_pipeline_layout(self.shadow_pipeline_layout, None);
            self.device
                .destroy_descriptor_set_layout(self.shadow_descriptor_set_layout, None);
            self.device.destroy_sampler(self.shadow_sampler, None);
            self.device
                .destroy_render_pass(self.shadow_render_pass, None);
            self.destroy_local_shadow_resources();
            if self.local_shadow_sampler != vk::Sampler::null() {
                self.device.destroy_sampler(self.local_shadow_sampler, None);
            }

            for i in 0..MAX_FRAMES_IN_FLIGHT {
                if !self.overlay_vertex_mapped[i].is_null() {
                    self.device.unmap_memory(self.overlay_vertex_memories[i]);
                    self.overlay_vertex_mapped[i] = std::ptr::null_mut();
                }
                self.device
                    .destroy_buffer(self.overlay_vertex_buffers[i], None);
                self.device
                    .free_memory(self.overlay_vertex_memories[i], None);
            }
            self.device
                .destroy_pipeline(self.overlay_xray_tri_pipeline, None);
            self.device
                .destroy_pipeline(self.overlay_xray_line_pipeline, None);
            self.device
                .destroy_pipeline(self.overlay_depth_line_pipeline, None);
            self.device
                .destroy_pipeline_layout(self.overlay_pipeline_layout, None);

            self.device.destroy_pipeline(self.skybox_pipeline, None);
            self.device
                .destroy_pipeline_layout(self.skybox_pipeline_layout, None);
            self.device
                .destroy_descriptor_set_layout(self.skybox_descriptor_set_layout, None);
            self.device
                .destroy_sampler(self.skybox_cubemap.sampler, None);
            self.device
                .destroy_image_view(self.skybox_cubemap.view, None);
            self.device.destroy_image(self.skybox_cubemap.image, None);
            self.device.free_memory(self.skybox_cubemap.memory, None);
            self.device.destroy_buffer(self.skybox_index_buffer, None);
            self.device.free_memory(self.skybox_index_memory, None);
            self.device.destroy_buffer(self.skybox_vertex_buffer, None);
            self.device.free_memory(self.skybox_vertex_memory, None);

            for f in 0..MAX_FRAMES_IN_FLIGHT {
                self.flush_retired_for_frame(f);
            }
            for buf in self.instance_buffers.drain(..).flatten() {
                self.device.destroy_buffer(buf.buffer, None);
                self.device.free_memory(buf.memory, None);
            }
            for buf in self.custom_mesh_buffers.drain(..).flatten() {
                self.device.destroy_buffer(buf.index_buffer, None);
                self.device.free_memory(buf.index_memory, None);
                self.device.destroy_buffer(buf.vertex_buffer, None);
                self.device.free_memory(buf.vertex_memory, None);
            }
            for mat in self.materials.drain(..).flatten() {
                self.device.destroy_buffer(mat.ubo_buffer, None);
                self.device.free_memory(mat.ubo_memory, None);
            }
            for tex in self.textures.drain(..).flatten() {
                self.device.destroy_image_view(tex.view, None);
                self.device.destroy_image(tex.image, None);
                self.device.free_memory(tex.memory, None);
            }
            self.device
                .destroy_image_view(self.default_normal_view, None);
            self.device.destroy_image(self.default_normal_image, None);
            self.device.free_memory(self.default_normal_memory, None);
            self.device
                .destroy_buffer(self.default_instance_buffer, None);
            self.device.free_memory(self.default_instance_memory, None);
            self.device.destroy_buffer(self.default_material_ubo, None);
            self.device.free_memory(self.default_material_ubo_mem, None);
            self.device.destroy_sampler(self.shared_sampler, None);
            self.device
                .destroy_descriptor_pool(self.descriptor_pool, None);

            for i in 0..MAX_FRAMES_IN_FLIGHT {
                self.device.destroy_buffer(self.frame_ubo_buffers[i], None);
                self.device.free_memory(self.frame_ubo_memories[i], None);
            }
            self.device.destroy_buffer(self.index_buffer, None);
            self.device.free_memory(self.index_memory, None);
            self.device.destroy_buffer(self.vertex_buffer, None);
            self.device.free_memory(self.vertex_memory, None);

            for &sem in &self.render_finished_semaphores {
                self.device.destroy_semaphore(sem, None);
            }
            for i in 0..MAX_FRAMES_IN_FLIGHT {
                self.device
                    .destroy_semaphore(self.image_available_semaphores[i], None);
                self.device.destroy_fence(self.in_flight_fences[i], None);
            }
            self.device.destroy_command_pool(self.command_pool, None);

            for &fb in &self.framebuffers {
                self.device.destroy_framebuffer(fb, None);
            }
            for &fb in &self.overlay_framebuffers {
                self.device.destroy_framebuffer(fb, None);
            }
            for &iv in &self.swapchain_image_views {
                self.device.destroy_image_view(iv, None);
            }
            if let Some(hl) = self.headless_target.take() {
                self.device.unmap_memory(hl.readback_memory);
                self.device.destroy_buffer(hl.readback_buffer, None);
                self.device.free_memory(hl.readback_memory, None);
                self.device.destroy_image(hl.color_image, None);
                self.device.free_memory(hl.color_memory, None);
            }
            for i in 0..MAX_FRAMES_IN_FLIGHT {
                if let Some(view) = self.msaa_color_view[i].take() {
                    self.device.destroy_image_view(view, None);
                }
                if let Some(img) = self.msaa_color_image[i].take() {
                    self.device.destroy_image(img, None);
                }
                if let Some(mem) = self.msaa_color_memory[i].take() {
                    self.device.free_memory(mem, None);
                }
                self.device.destroy_image_view(self.depth_view[i], None);
                self.device.destroy_image(self.depth_image[i], None);
                self.device.free_memory(self.depth_memory[i], None);
                if let Some(view) = self.ssr_depth_resolve_view[i].take() {
                    self.device.destroy_image_view(view, None);
                }
                if let Some(img) = self.ssr_depth_resolve_image[i].take() {
                    self.device.destroy_image(img, None);
                }
                if let Some(mem) = self.ssr_depth_resolve_memory[i].take() {
                    self.device.free_memory(mem, None);
                }
            }
            if let Some(mut post) = self.post_resources.take() {
                post.destroy(&self.device);
            }
            self.destroy_hdr_target();
            for (frame_idx, (buf, mem)) in self.forward_plus_buffers.iter().enumerate() {
                if *buf != vk::Buffer::null() {
                    if !self.forward_plus_mapped[frame_idx].is_null() {
                        self.device.unmap_memory(*mem);
                    }
                    self.device.destroy_buffer(*buf, None);
                    self.device.free_memory(*mem, None);
                }
            }
            for (frame_idx, (buf, mem)) in self.cluster_indices_buffers.iter().enumerate() {
                if *buf != vk::Buffer::null() {
                    if !self.cluster_indices_mapped[frame_idx].is_null() {
                        self.device.unmap_memory(*mem);
                    }
                    self.device.destroy_buffer(*buf, None);
                    self.device.free_memory(*mem, None);
                }
            }
            for (frame_idx, (buf, mem)) in self.light_ssbo_buffers.iter().enumerate() {
                if *buf != vk::Buffer::null() {
                    if !self.light_ssbo_mapped[frame_idx].is_null() {
                        self.device.unmap_memory(*mem);
                    }
                    self.device.destroy_buffer(*buf, None);
                    self.device.free_memory(*mem, None);
                }
            }
            for (frame_idx, (buf, mem)) in self.decal_grid_buffers.iter().enumerate() {
                if *buf != vk::Buffer::null() {
                    if !self.decal_grid_mapped[frame_idx].is_null() {
                        self.device.unmap_memory(*mem);
                    }
                    self.device.destroy_buffer(*buf, None);
                    self.device.free_memory(*mem, None);
                }
            }
            for (frame_idx, (buf, mem)) in self.decal_indices_buffers.iter().enumerate() {
                if *buf != vk::Buffer::null() {
                    if !self.decal_indices_mapped[frame_idx].is_null() {
                        self.device.unmap_memory(*mem);
                    }
                    self.device.destroy_buffer(*buf, None);
                    self.device.free_memory(*mem, None);
                }
            }
            for (frame_idx, (buf, mem)) in self.decal_ssbo_buffers.iter().enumerate() {
                if *buf != vk::Buffer::null() {
                    if !self.decal_ssbo_mapped[frame_idx].is_null() {
                        self.device.unmap_memory(*mem);
                    }
                    self.device.destroy_buffer(*buf, None);
                    self.device.free_memory(*mem, None);
                }
            }
            self.particles.destroy(&self.device);
            self.gi.destroy(&self.device);
            self.device
                .destroy_descriptor_set_layout(self.forward_plus_set_layout, None);
            self.device
                .destroy_descriptor_pool(self.forward_plus_pool, None);
            self.device
                .destroy_pipeline(self.forward_plus_pipeline, None);
            self.device
                .destroy_pipeline_layout(self.forward_plus_pipeline_layout, None);
            for (buf, mem, ptr) in self.skin_palette_buffers {
                if buf != vk::Buffer::null() {
                    if !ptr.is_null() {
                        self.device.unmap_memory(mem);
                    }
                    self.device.destroy_buffer(buf, None);
                    self.device.free_memory(mem, None);
                }
            }
            for (buf, mem, ptr) in self.skin_influence_buffers {
                if buf != vk::Buffer::null() {
                    if !ptr.is_null() {
                        self.device.unmap_memory(mem);
                    }
                    self.device.destroy_buffer(buf, None);
                    self.device.free_memory(mem, None);
                }
            }
            for (buf, mem, ptr) in self.morph_params_buffers {
                if buf != vk::Buffer::null() {
                    if !ptr.is_null() {
                        self.device.unmap_memory(mem);
                    }
                    self.device.destroy_buffer(buf, None);
                    self.device.free_memory(mem, None);
                }
            }
            for (buf, mem, ptr) in self.morph_delta_buffers {
                if buf != vk::Buffer::null() {
                    if !ptr.is_null() {
                        self.device.unmap_memory(mem);
                    }
                    self.device.destroy_buffer(buf, None);
                    self.device.free_memory(mem, None);
                }
            }
            for (buf, mem, ptr) in self.morph_weight_buffers {
                if buf != vk::Buffer::null() {
                    if !ptr.is_null() {
                        self.device.unmap_memory(mem);
                    }
                    self.device.destroy_buffer(buf, None);
                    self.device.free_memory(mem, None);
                }
            }
            self.device
                .destroy_descriptor_pool(self.skin_descriptor_pool, None);
            self.device
                .destroy_descriptor_set_layout(self.skin_descriptor_set_layout, None);
            if let Some(mut hiz) = self.hiz.take() {
                hiz.destroy(&self.device);
            }
            if let Some(mut cull) = self.gpu_cull.take() {
                cull.destroy(&self.device);
            }
            for (buf, mem, ptr) in self.auto_instance_buffers {
                if buf != vk::Buffer::null() {
                    if !ptr.is_null() {
                        self.device.unmap_memory(mem);
                    }
                    self.device.destroy_buffer(buf, None);
                    self.device.free_memory(mem, None);
                }
            }
            self.destroy_reflection_history();
            for probe in self.reflection_probes.drain(..) {
                self.device.destroy_image_view(probe.cubemap.view, None);
                self.device.destroy_image(probe.cubemap.image, None);
                self.device.free_memory(probe.cubemap.memory, None);
                self.device.destroy_sampler(probe.cubemap.sampler, None);
            }
            if self.probe_pipeline != vk::Pipeline::null() {
                let mut seen = Vec::with_capacity(6);
                for fb in self.probe_framebuffers {
                    if fb != vk::Framebuffer::null() && !seen.contains(&fb) {
                        self.device.destroy_framebuffer(fb, None);
                        seen.push(fb);
                    }
                }
                self.device.destroy_pipeline(self.probe_pipeline, None);
                self.device
                    .destroy_pipeline_layout(self.probe_pipeline_layout, None);
                self.device
                    .destroy_render_pass(self.probe_render_pass, None);
                self.device.destroy_image_view(self.probe_face_view, None);
                self.device.destroy_image(self.probe_face_image, None);
                self.device.free_memory(self.probe_face_memory, None);
                self.device.destroy_image_view(self.probe_depth.2, None);
                self.device.destroy_image(self.probe_depth.0, None);
                self.device.free_memory(self.probe_depth.1, None);
            }
            self.device
                .destroy_sampler(self.reflection_color_sampler, None);
            self.device
                .destroy_sampler(self.reflection_depth_sampler, None);
            self.device
                .destroy_descriptor_set_layout(self.reflection_descriptor_set_layout, None);

            self.device.destroy_pipeline(self.blend_pipeline, None);
            self.device
                .destroy_pipeline(self.graphics_pipeline_double_sided, None);
            self.device.destroy_pipeline(self.graphics_pipeline, None);
            for entry in self.shader_permutation_cache.drain_values() {
                self.device.destroy_shader_module(entry.frag_module, None);
                self.device.destroy_shader_module(entry.vert_module, None);
            }
            self.device
                .destroy_pipeline_layout(self.pipeline_layout, None);
            self.device
                .destroy_descriptor_set_layout(self.descriptor_set_layout, None);
            self.ray_tracing.destroy(&self.device);
            self.device
                .destroy_render_pass(self.overlay_render_pass, None);
            self.device.destroy_render_pass(self.render_pass, None);
            if let Some(scl) = self.swapchain_loader.as_ref() {
                scl.destroy_swapchain(self.swapchain, None);
            }
            self.device.destroy_device(None);
            if let Some(sl) = self.surface_loader.as_ref() {
                sl.destroy_surface(self.surface, None);
            }
            if let Some((du, messenger)) = self.debug_utils.take() {
                du.destroy_debug_utils_messenger(messenger, None);
            }
            self.instance.destroy_instance(None);
        }
    }
}


impl VulkanState {
    fn ensure_rt_pipelines(&mut self) -> Result<(), RendererError> {
        if !self.ray_tracing.supported {
            return Ok(());
        }
        if self.ray_tracing.graphics_pipeline != vk::Pipeline::null() {
            return Ok(());
        }
        let (layout, graphics, graphics_double_sided, blend) = create_rt_pipelines(
            &self.device,
            self.render_pass,
            self.descriptor_set_layout,
            self.reflection_descriptor_set_layout,
            self.ray_tracing.descriptor_set_layout,
            self.skin_descriptor_set_layout,
            self.msaa_samples,
        )?;
        self.ray_tracing.pipeline_layout = layout;
        self.ray_tracing.graphics_pipeline = graphics;
        self.ray_tracing.graphics_pipeline_double_sided = graphics_double_sided;
        self.ray_tracing.blend_pipeline = blend;
        Ok(())
    }

    fn rebuild_ray_tracing(
        &mut self,
        scene: &Scene,
        mesh_infos: &[MeshRenderInfo],
    ) -> Result<(), RendererError> {
        self.ensure_rt_pipelines()?;
        let alive: Vec<bool> = (0..scene.meshes.len())
            .map(|i| mesh_infos.get(i).map(|m| m.alive).unwrap_or(false))
            .collect();
        let diffuse: Vec<[f32; 4]> = (0..scene.meshes.len())
            .map(|i| {
                mesh_infos
                    .get(i)
                    .map(|m| m.material_diffuse)
                    .unwrap_or([0.8, 0.8, 0.8, 1.0])
            })
            .collect();
        let packed = crate::raytracing::pack_rt_scene(
            scene,
            &alive,
            &self.last_mesh_matrices,
            &self.mesh_instance_cpu,
            &diffuse,
        );
        self.ray_tracing.rebuild(
            &self.instance,
            self.physical_device,
            &self.device,
            self.command_pool,
            self.graphics_queue,
            &packed,
        )
    }
}

impl RendererBackend for VulkanState {
    fn kind(&self) -> BackendKind {
        BackendKind::Vulkan
    }

    fn capabilities(&self) -> crate::backend::BackendCapabilities {
        self.backend_capabilities
    }

    fn extent(&self) -> (u32, u32) {
        (self.swapchain_extent.width, self.swapchain_extent.height)
    }

    fn resize(&mut self, width: u32, height: u32) -> Result<bool, RendererError> {
        match classify_swapchain_extent(self.swapchain_dirty, self.swapchain_extent, width, height)
        {
            SwapchainExtentAction::SkipZero => Ok(false),
            SwapchainExtentAction::Keep => Ok(true),
            SwapchainExtentAction::Recreate(w, h) => {
                let recreated = self.recreate_swapchain(w, h)?;
                if recreated {
                    self.swapchain_dirty = false;
                }
                Ok(recreated)
            }
        }
    }

    fn scene_bounds(&self) -> BoundingSphere {
        self.cached_scene_bounds
    }

    fn set_scene_bounds(&mut self, bounds: BoundingSphere) {
        self.cached_scene_bounds = bounds;
    }

    fn mark_shadow_dirty(&mut self) {
        self.shadow_dirty = [true; MAX_FRAMES_IN_FLIGHT];
    }

    fn set_skybox_enabled(&mut self, enabled: bool) {
        self.skybox_enabled = enabled;
    }

    fn is_skybox_enabled(&self) -> bool {
        self.skybox_enabled
    }

    fn set_shadows_enabled(&mut self, enabled: bool) {
        if self.shadows_enabled != enabled {
            self.shadows_enabled = enabled;
            if enabled {
                self.shadow_dirty = [true; MAX_FRAMES_IN_FLIGHT];
            }
        }
    }

    fn is_shadows_enabled(&self) -> bool {
        self.shadows_enabled
    }

    fn set_local_lights_enabled(&mut self, enabled: bool) {
        self.local_lights_enabled = enabled;
    }

    fn is_local_lights_enabled(&self) -> bool {
        self.local_lights_enabled
    }

    fn set_shadow_cascades(&mut self, cascades: u32) {
        let cascades = cascades.clamp(1, MAX_SHADOW_CASCADES as u32);
        if self.shadow_cascades != cascades {
            self.shadow_cascades = cascades;
            self.shadow_dirty = [true; MAX_FRAMES_IN_FLIGHT];
        }
    }

    fn shadow_cascade_count(&self) -> u32 {
        self.shadow_cascades
    }

    fn set_tonemapping_enabled(&mut self, enabled: bool) {
        self.tonemapping_enabled = enabled;
        if enabled && self.tonemap_mode == TonemapMode::None {
            self.tonemap_mode = TonemapMode::Aces;
        }
    }

    fn set_auto_instancing_enabled(&mut self, enabled: bool) {
        self.auto_instancing_enabled = enabled;
    }

    fn is_auto_instancing_enabled(&self) -> bool {
        self.auto_instancing_enabled
    }

    fn set_gpu_culling_enabled(&mut self, enabled: bool) {
        self.gpu_culling_enabled = enabled;
    }

    fn is_gpu_culling_enabled(&self) -> bool {
        self.gpu_culling_enabled
    }

    fn draw_indirect_count_supported(&self) -> bool {
        self.draw_indirect_count_supported
    }

    fn set_hiz_culling_enabled(&mut self, enabled: bool) {
        self.hiz_culling_enabled = enabled;
    }

    fn is_hiz_culling_enabled(&self) -> bool {
        self.hiz_culling_enabled
    }

    fn is_tonemapping_enabled(&self) -> bool {
        self.tonemapping_enabled && self.tonemap_mode != TonemapMode::None
    }

    fn set_tonemap_mode(&mut self, mode: TonemapMode) {
        self.tonemap_mode = mode;
        self.tonemapping_enabled = mode != TonemapMode::None;
    }

    fn tonemap_mode(&self) -> TonemapMode {
        if self.tonemapping_enabled {
            self.tonemap_mode
        } else {
            TonemapMode::None
        }
    }

    fn set_exposure(&mut self, exposure: f32) {
        self.exposure = if exposure.is_finite() {
            exposure.max(0.0)
        } else {
            1.0
        };
    }

    fn exposure(&self) -> f32 {
        self.exposure
    }

    fn set_bloom_config(&mut self, config: BloomConfig) {
        self.bloom_config = config;
        if let Some(post) = self.post_resources.as_mut() {
            post.bloom_config = config;
        }
    }

    fn bloom_config(&self) -> BloomConfig {
        self.bloom_config
    }

    fn set_ssao_config(&mut self, config: SsaoConfig) {
        self.ssao_config = config;
        if let Some(post) = self.post_resources.as_mut() {
            post.ssao_config = config;
        }
    }

    fn ssao_config(&self) -> SsaoConfig {
        self.ssao_config
    }

    fn set_fog_config(&mut self, config: FogConfig) {
        self.fog_config = config;
        if let Some(post) = self.post_resources.as_mut() {
            post.fog_config = config;
        }
    }

    fn fog_config(&self) -> FogConfig {
        self.fog_config
    }

    fn set_fxaa_config(&mut self, config: FxaaConfig) {
        self.fxaa_config = config;
        if let Some(post) = self.post_resources.as_mut() {
            post.fxaa_config = config;
        }
    }

    fn fxaa_config(&self) -> FxaaConfig {
        self.fxaa_config
    }

    fn set_lut_config(&mut self, config: LutConfig) {
        self.lut_config = config;
        if let Some(post) = self.post_resources.as_mut() {
            post.lut_config = config;
        }
    }

    fn lut_config(&self) -> LutConfig {
        self.lut_config
    }

    fn set_lut_data(&mut self, size: u32, data: &[[f32; 4]]) -> Result<(), RendererError> {
        if let Some(post) = self.post_resources.as_mut() {
            post.replace_lut_data(
                &self.instance,
                self.physical_device,
                &self.device,
                self.command_pool,
                self.graphics_queue,
                size,
                data,
            )?;
        }
        self.lut_config.size = size;
        Ok(())
    }

    fn set_dof_config(&mut self, config: DepthOfFieldConfig) {
        self.dof_config = config;
        if let Some(post) = self.post_resources.as_mut() {
            post.dof_config = config;
        }
    }

    fn dof_config(&self) -> DepthOfFieldConfig {
        self.dof_config
    }

    fn set_motion_blur_config(&mut self, config: MotionBlurConfig) {
        self.motion_blur_config = config;
        if let Some(post) = self.post_resources.as_mut() {
            post.motion_blur_config = config;
        }
    }

    fn motion_blur_config(&self) -> MotionBlurConfig {
        self.motion_blur_config
    }

    fn set_sampler_config(&mut self, config: SamplerConfig) -> Result<(), RendererError> {
        self.apply_sampler_config(config)
    }

    fn sampler_config(&self) -> SamplerConfig {
        self.sampler_config
    }

    fn set_oit_enabled(&mut self, enabled: bool) {
        self.oit_enabled = enabled;
    }

    fn is_oit_enabled(&self) -> bool {
        self.oit_enabled
    }

    fn shader_permutation_cache_stats(&self) -> (usize, u64, u64) {
        (
            self.shader_permutation_cache.len(),
            self.shader_permutation_cache.hits(),
            self.shader_permutation_cache.misses(),
        )
    }

    fn set_post_chain(&mut self, chain: &[PassNode]) {
        self.post_chain = normalize_post_chain(chain);
    }

    fn post_chain(&self) -> Vec<PassNode> {
        self.post_chain.clone()
    }

    fn set_forward_plus_enabled(&mut self, enabled: bool) {
        self.forward_plus_enabled = enabled;
    }

    fn is_forward_plus_enabled(&self) -> bool {
        self.forward_plus_enabled
    }

    fn set_local_light_shadows_enabled(&mut self, enabled: bool) {
        self.local_light_shadows_enabled = enabled;
    }

    fn is_local_light_shadows_enabled(&self) -> bool {
        self.local_light_shadows_enabled
    }

    fn add_reflection_probe(
        &mut self,
        position: Vec3,
        radius: f32,
    ) -> Result<ReflectionProbeId, RendererError> {
        VulkanState::add_reflection_probe(self, position, radius)
    }

    fn remove_reflection_probe(&mut self, id: ReflectionProbeId) -> bool {
        VulkanState::remove_reflection_probe(self, id)
    }

    fn set_reflection_probe_bounds(
        &mut self,
        id: ReflectionProbeId,
        aabb_min: Vec3,
        aabb_max: Vec3,
    ) -> bool {
        VulkanState::set_reflection_probe_bounds(self, id, aabb_min, aabb_max)
    }

    fn reflection_probe_bounds(&self, id: ReflectionProbeId) -> Option<(Vec3, Vec3)> {
        VulkanState::reflection_probe_bounds(self, id)
    }

    fn bake_reflection_probes(
        &mut self,
        shader: &Shader,
        camera: &Camera,
        scene_graph: &mut SceneGraph,
        mesh_infos: &[MeshRenderInfo],
    ) -> Result<(), RendererError> {
        VulkanState::bake_probe_cubemaps(self, shader, camera, scene_graph, mesh_infos)
    }

    fn add_light(&mut self, light: Light) -> Option<usize> {
        self.light_table.add(light)
    }

    fn remove_light(&mut self, id: usize) -> bool {
        self.light_table.remove(id)
    }

    fn set_light_transform(&mut self, id: usize, position: Vec3, direction: Vec3) -> bool {
        self.light_table.set_transform(id, position, direction)
    }

    fn light_count(&self) -> usize {
        self.light_table.len()
    }

    fn add_decal(&mut self, desc: DecalDesc) -> Option<DecalId> {
        self.decal_table.add(desc)
    }

    fn remove_decal(&mut self, id: DecalId) -> bool {
        self.decal_table.remove(id)
    }

    fn set_decal_transform(&mut self, id: DecalId, transform: Mat4) -> bool {
        self.decal_table.set_transform(id, transform)
    }

    fn decal_count(&self) -> usize {
        self.decal_table.len()
    }

    fn set_decals_enabled(&mut self, enabled: bool) {
        self.decals_enabled = enabled;
    }

    fn is_decals_enabled(&self) -> bool {
        self.decals_enabled
    }

    fn set_gi_grid_config(&mut self, config: crate::renderer::gi::GiProbeGridConfig) {
        self.gi.set_config(config);
    }

    fn gi_grid_config(&self) -> crate::renderer::gi::GiProbeGridConfig {
        self.gi.grid.config.clone()
    }

    fn bake_gi_probes(&mut self) -> Result<(), RendererError> {
        let (sun_dir, sun_color, sun_intensity) = self
            .dir_light_table
            .entries()
            .into_iter()
            .next()
            .map(|(_, l)| (l.direction, l.color, l.intensity))
            .unwrap_or((Vec3::new(0.3, 0.8, 0.4).normalize(), [1.0, 0.96, 0.88], 2.5));
        let local_lights: Vec<(Vec3, [f32; 3], f32, f32)> = self
            .light_table
            .lights
            .iter()
            .flatten()
            .map(|l| (l.position, l.color, l.intensity, l.range))
            .collect();
        self.gi
            .request_bake(sun_dir, sun_color, sun_intensity, &local_lights);
        Ok(())
    }

    fn set_gi_enabled(&mut self, enabled: bool) {
        self.gi.set_enabled(enabled);
    }

    fn is_gi_enabled(&self) -> bool {
        self.gi.grid.config.enabled
    }

    fn set_gi_intensity(&mut self, intensity: f32) {
        self.gi.set_intensity(intensity);
    }

    fn gi_probe_count(&self) -> usize {
        self.gi.grid.probe_count()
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
        self.particles.system.emitter_count()
    }

    fn set_particles_enabled(&mut self, enabled: bool) {
        self.particles.system.set_enabled(enabled);
    }

    fn is_particles_enabled(&self) -> bool {
        self.particles.system.is_enabled()
    }

    fn add_directional_light(&mut self, light: DirectionalLight) -> Option<usize> {
        let slot = self.dir_light_table.add(light)?;
        self.shadow_dirty = [true; MAX_FRAMES_IN_FLIGHT];
        Some(slot)
    }

    fn remove_directional_light(&mut self, id: usize) -> bool {
        let removed = self.dir_light_table.remove(id);
        if removed {
            self.shadow_dirty = [true; MAX_FRAMES_IN_FLIGHT];
        }
        removed
    }

    fn set_directional_light(&mut self, id: usize, light: DirectionalLight) -> bool {
        let updated = self.dir_light_table.set(id, light);
        if updated {
            self.shadow_dirty = [true; MAX_FRAMES_IN_FLIGHT];
        }
        updated
    }

    fn directional_light_count(&self) -> usize {
        self.dir_light_table.len()
    }

    fn directional_lights(&self) -> Vec<(usize, DirectionalLight)> {
        self.dir_light_table.entries()
    }

    fn set_reflections_enabled(&mut self, enabled: bool) {
        self.reflections_enabled = enabled;
        if !enabled {
            self.reflections_history_valid = false;
        }
    }

    fn is_reflections_enabled(&self) -> bool {
        self.reflections_enabled
    }

    fn set_ray_tracing_enabled(&mut self, enabled: bool) {
        self.ray_tracing.set_enabled(enabled);
    }

    fn is_ray_tracing_enabled(&self) -> bool {
        self.ray_tracing.enabled
    }

    fn is_ray_tracing_supported(&self) -> bool {
        self.ray_tracing.supported
    }

    fn set_skybox_cubemap(&mut self, size: u32, packed_rgba: &[u8]) -> Result<(), RendererError> {
        VulkanState::set_skybox_cubemap(self, size, packed_rgba)
    }

    fn use_procedural_skybox(&mut self) {
        self.skybox_has_cubemap = false;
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
        reused: bool,
        rgba: &[u8],
        width: u32,
        height: u32,
        color_space: TextureColorSpace,
    ) -> Result<(), RendererError> {
        let tex = self.upload_single_texture(rgba, width, height, color_space)?;
        if reused {
            if let Some(old) = self.textures[slot_idx].replace(tex) {
                let f = self.current_frame;
                self.retired_textures[f].push(RetiredTexture {
                    image: old.image,
                    memory: old.memory,
                    view: old.view,
                    descriptor_sets: old.descriptor_sets,
                });
            }
        } else {
            self.textures.push(Some(tex));
        }
        Ok(())
    }

    fn remove_texture_slot(&mut self, slot_idx: usize) {
        if let Some(Some(old)) = self.textures.get_mut(slot_idx).map(Option::take) {
            let f = self.current_frame;
            self.retired_textures[f].push(RetiredTexture {
                image: old.image,
                memory: old.memory,
                view: old.view,
                descriptor_sets: old.descriptor_sets,
            });
        }
    }

    fn upsert_material_slot(
        &mut self,
        slot_idx: usize,
        is_new_slot: bool,
        material: &ResolvedMaterial,
    ) -> Result<(), RendererError> {
        let gpu_mat = self.create_material_gpu(material)?;
        if is_new_slot {
            self.materials.push(Some(gpu_mat));
        } else {
            self.retire_material(slot_idx);
            if slot_idx >= self.materials.len() {
                self.materials.resize_with(slot_idx + 1, || None);
            }
            self.materials[slot_idx] = Some(gpu_mat);
        }
        Ok(())
    }

    fn remove_material_slot(&mut self, slot_idx: usize) {
        self.retire_material(slot_idx);
    }

    fn upsert_mesh_slot(
        &mut self,
        slot_idx: usize,
        is_new_slot: bool,
        mesh: &Mesh,
        transform: Mat4,
        normal_cols: [[f32; 4]; 3],
    ) -> Result<u32, RendererError> {
        let (gpu_buf, index_count) = self.upload_mesh_buffer(mesh)?;
        if is_new_slot {
            self.custom_mesh_buffers.push(Some(gpu_buf));
            self.instance_buffers.push(None);
            self.mesh_instance_cpu.push(None);
            self.mesh_skin_influences.push(None);
            self.mesh_skin_indices.push(0);
            self.mesh_base_vertices.push(0);
            self.skin_slot_ranges.push(None);
            self.last_mesh_matrices.push(transform);
            self.last_mesh_normal_cols.push(normal_cols);
        } else {
            self.retire_mesh_buffer(slot_idx);
            self.custom_mesh_buffers[slot_idx] = Some(gpu_buf);
            if slot_idx < self.mesh_base_vertices.len() {
                self.mesh_base_vertices[slot_idx] = 0;
            }
            self.last_mesh_matrices[slot_idx] = transform;
            self.last_mesh_normal_cols[slot_idx] = normal_cols;
        }
        self.ray_tracing.dirty = true;
        Ok(index_count)
    }

    fn update_mesh_transform(
        &mut self,
        slot_idx: usize,
        transform: Mat4,
        normal_cols: [[f32; 4]; 3],
    ) {
        self.last_mesh_matrices[slot_idx] = transform;
        self.last_mesh_normal_cols[slot_idx] = normal_cols;
        self.ray_tracing.dirty = true;
    }

    fn remove_mesh_slot(&mut self, slot_idx: usize) {
        self.retire_mesh_buffer(slot_idx);
        self.retire_instance_buffer(slot_idx);
        if let Some(slot) = self.mesh_instance_cpu.get_mut(slot_idx) {
            *slot = None;
        }
        if let Some(slot) = self.mesh_skin_influences.get_mut(slot_idx) {
            if slot.take().is_some() {
                self.skin_influences_dirty = [true; MAX_FRAMES_IN_FLIGHT];
            }
        }
        if let Some(slot) = self.skin_slot_ranges.get_mut(slot_idx) {
            *slot = None;
        }
        if let Some(slot) = self.mesh_morph_data.get_mut(slot_idx) {
            if slot.take().is_some() {
                self.morph_dirty = [true; MAX_FRAMES_IN_FLIGHT];
                self.morph_weights_dirty = [true; MAX_FRAMES_IN_FLIGHT];
            }
        }
        if let Some(slot) = self.mesh_morph_weights.get_mut(slot_idx) {
            slot.clear();
        }
        if let Some(slot) = self.mesh_morph_dyn_offsets.get_mut(slot_idx) {
            *slot = 0;
        }
        self.ray_tracing.dirty = true;
    }

    fn set_mesh_skin_influences(
        &mut self,
        slot_idx: usize,
        influences: &[crate::common::VertexSkinInfluence],
    ) -> Result<(), RendererError> {
        if self.mesh_skin_influences.len() <= slot_idx {
            self.mesh_skin_influences.resize_with(slot_idx + 1, || None);
        }
        if self.mesh_skin_indices.len() <= slot_idx {
            self.mesh_skin_indices.resize(slot_idx + 1, 0);
        }
        if self.skin_slot_ranges.len() <= slot_idx {
            self.skin_slot_ranges.resize(slot_idx + 1, None);
        }
        if influences.is_empty() {
            self.mesh_skin_influences[slot_idx] = None;
            self.skin_slot_ranges[slot_idx] = None;
        } else {
            self.mesh_skin_influences[slot_idx] = Some(pack_skin_influences(influences));
        }
        self.skin_influences_dirty = [true; MAX_FRAMES_IN_FLIGHT];
        self.shadow_dirty = [true; MAX_FRAMES_IN_FLIGHT];
        Ok(())
    }

    fn set_skin_palette(
        &mut self,
        skin_index: usize,
        matrices: &[Mat4],
    ) -> Result<(), RendererError> {
        if matrices.len() > crate::common::MAX_SKIN_JOINTS {
            return Err(RendererError::VulkanError(format!(
                "Vulkan skin palette {} exceeds MAX_SKIN_JOINTS ({} > {})",
                skin_index,
                matrices.len(),
                crate::common::MAX_SKIN_JOINTS
            )));
        }
        if self.skin_palettes.len() <= skin_index {
            self.skin_palettes.resize_with(skin_index + 1, Vec::new);
        }
        self.skin_palettes[skin_index] = matrices.to_vec();
        self.skin_palettes_dirty = [true; MAX_FRAMES_IN_FLIGHT];
        self.shadow_dirty = [true; MAX_FRAMES_IN_FLIGHT];
        Ok(())
    }

    fn set_mesh_skin_index(&mut self, slot_idx: usize, skin_index: usize) {
        if self.mesh_skin_indices.len() <= slot_idx {
            self.mesh_skin_indices.resize(slot_idx + 1, 0);
        }
        self.mesh_skin_indices[slot_idx] = skin_index;
        self.shadow_dirty = [true; MAX_FRAMES_IN_FLIGHT];
    }

    fn set_mesh_morph_targets(
        &mut self,
        slot_idx: usize,
        targets: &[crate::common::MorphTarget],
    ) -> Result<(), RendererError> {
        if self.mesh_morph_data.len() <= slot_idx {
            self.mesh_morph_data.resize_with(slot_idx + 1, || None);
        }
        if self.mesh_morph_weights.len() <= slot_idx {
            self.mesh_morph_weights.resize_with(slot_idx + 1, Vec::new);
        }
        if self.mesh_morph_dyn_offsets.len() <= slot_idx {
            self.mesh_morph_dyn_offsets.resize(slot_idx + 1, 0);
        }
        if targets.is_empty() {
            self.mesh_morph_data[slot_idx] = None;
            self.mesh_morph_weights[slot_idx].clear();
            self.mesh_morph_dyn_offsets[slot_idx] = 0;
        } else {
            let (packed, target_count, vertex_count) = pack_morph_deltas(targets);
            let default_weights: Vec<f32> = targets.iter().map(|t| t.default_weight).collect();
            self.mesh_morph_data[slot_idx] = Some((packed, target_count, vertex_count));
            self.mesh_morph_weights[slot_idx] = default_weights;
        }
        self.morph_dirty = [true; MAX_FRAMES_IN_FLIGHT];
        self.morph_weights_dirty = [true; MAX_FRAMES_IN_FLIGHT];
        self.shadow_dirty = [true; MAX_FRAMES_IN_FLIGHT];
        Ok(())
    }

    fn set_morph_weights(
        &mut self,
        slot_idx: usize,
        weights: &[f32],
    ) -> Result<(), RendererError> {
        if self.mesh_morph_weights.len() <= slot_idx {
            self.mesh_morph_weights.resize_with(slot_idx + 1, Vec::new);
        }
        self.mesh_morph_weights[slot_idx] = weights.to_vec();
        self.morph_weights_dirty = [true; MAX_FRAMES_IN_FLIGHT];
        self.shadow_dirty = [true; MAX_FRAMES_IN_FLIGHT];
        Ok(())
    }

    fn set_mesh_instances(
        &mut self,
        slot_idx: usize,
        transforms: &[Mat4],
    ) -> Result<(), RendererError> {
        if transforms.is_empty() {
            self.retire_instance_buffer(slot_idx);
            if let Some(slot) = self.mesh_instance_cpu.get_mut(slot_idx) {
                *slot = None;
            }
            self.shadow_dirty = [true; MAX_FRAMES_IN_FLIGHT];
            self.ray_tracing.dirty = true;
            return Ok(());
        }
        let gpu_inst = self.upload_instance_buffer(transforms)?;
        self.retire_instance_buffer(slot_idx);
        if slot_idx >= self.instance_buffers.len() {
            self.instance_buffers.resize_with(slot_idx + 1, || None);
        }
        if slot_idx >= self.mesh_instance_cpu.len() {
            self.mesh_instance_cpu.resize_with(slot_idx + 1, || None);
        }
        self.instance_buffers[slot_idx] = Some(gpu_inst);
        self.mesh_instance_cpu[slot_idx] = Some(transforms.to_vec());
        self.shadow_dirty = [true; MAX_FRAMES_IN_FLIGHT];
        self.ray_tracing.dirty = true;
        Ok(())
    }

    fn mesh_instance_count(&self, slot_idx: usize) -> usize {
        self.instance_buffers
            .get(slot_idx)
            .and_then(|o| o.as_ref())
            .map(|b| b.count as usize)
            .unwrap_or(1)
    }

    fn adapter_name(&self) -> String {
        self.adapter_name.clone()
    }

    fn take_last_error(&self) -> Option<String> {
        self.last_error.lock().ok().and_then(|mut g| g.take())
    }

    fn readiness_state(&self) -> crate::capture::RenderReadiness {
        let hiz_ready = self
            .hiz
            .as_ref()
            .map(|h| h.frames.iter().all(|f| f.valid))
            .unwrap_or(false);
        crate::capture::RenderReadiness {
            shadows_ready: self.shadow_dirty.iter().all(|&d| !d),
            reflections_history_ready: self.reflections_history_valid,
            prev_view_proj_ready: self.prev_view_proj_valid.iter().all(|&v| v),
            hiz_ready,
        }
    }

    fn set_fixed_dt(&mut self, dt: Option<f32>) {
        self.fixed_dt = dt.map(|v| v.max(0.0));
    }

    fn reset_temporal_state(&mut self) {
        self.shadow_dirty = [true; MAX_FRAMES_IN_FLIGHT];
        self.reflections_history_valid = false;
        self.prev_view_proj_valid = [false; MAX_FRAMES_IN_FLIGHT];
        self.last_particle_instant = None;
        if let Some(hiz) = self.hiz.as_mut() {
            for f in &mut hiz.frames {
                f.valid = false;
            }
        }
    }

    fn render_and_readback(
        &mut self,
        width: u32,
        height: u32,
        shader: &Shader,
        camera: &Camera,
        scene: &Scene,
        scene_graph: &mut SceneGraph,
        cull_bvh: &mut CullBvh,
        mesh_infos: &[MeshRenderInfo],
        format: crate::capture::ReadbackFormat,
    ) -> Result<(crate::capture::CapturedImage, RenderStats), RendererError> {
        let (img_opt, stats) = self.render_frame_internal(
            width,
            height,
            shader,
            camera,
            scene,
            scene_graph,
            cull_bvh,
            mesh_infos,
            Some(format),
        )?;
        let img = img_opt.ok_or_else(|| {
            RendererError::VulkanError(
                "render_and_readback is only supported on headless Vulkan targets".to_string(),
            )
        })?;
        Ok((img, stats))
    }

    #[allow(clippy::too_many_arguments)]
    fn render_frame(
        &mut self,
        width: u32,
        height: u32,
        shader: &Shader,
        camera: &Camera,
        scene: &Scene,
        scene_graph: &mut SceneGraph,
        cull_bvh: &mut CullBvh,
        mesh_infos: &[MeshRenderInfo],
    ) -> Result<RenderStats, RendererError> {
        VulkanState::render_frame(
            self,
            width,
            height,
            shader,
            camera,
            scene,
            scene_graph,
            cull_bvh,
            mesh_infos,
        )
    }
}





#[cfg(not(target_arch = "wasm32"))]
#[cfg(feature = "ash-loaded")]
fn ash_entry() -> Result<ash::Entry, String> {
    unsafe { ash::Entry::load() }.map_err(|e| e.to_string())
}

#[cfg(not(target_arch = "wasm32"))]
#[cfg(not(feature = "ash-loaded"))]
fn ash_entry() -> Result<ash::Entry, String> {
    Ok(ash::Entry::linked())
}
