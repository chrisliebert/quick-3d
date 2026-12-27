// Copyright(C) 2016-2026 Chris Liebert

use std::ffi::CString;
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
#[cfg(feature = "sqlite")]
use crate::dbloader::DBLoader;
use crate::dbloader::{decode_image_blob, decode_image_bytes};
use crate::display::{Display, DisplayRendererGuard};
use crate::scene::Scene;
use crate::scenegraph::{CullBvh, CullScratch, SceneGraph};
use crate::shader::Shader;

pub(crate) mod post;
pub(crate) mod probes;

pub use self::probes::PROBE_FACE_SIZE;
use self::post::*;
use self::probes::*;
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
const VULKAN_OIT_FRAG_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/shaders/vulkan_oit.frag.spv"));


pub(crate) struct VulkanState {
    _entry: ash::Entry,
    instance: ash::Instance,
    surface_loader: ash::khr::surface::Instance,
    surface: vk::SurfaceKHR,
    physical_device: vk::PhysicalDevice,
    device: ash::Device,
    graphics_queue: vk::Queue,
    queue_family_index: u32,

    swapchain_loader: ash::khr::swapchain::Device,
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
    hdr_color_image: vk::Image,
    hdr_color_memory: vk::DeviceMemory,
    hdr_color_view: vk::ImageView,
    tonemapping_enabled: bool,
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
    mesh_lod_ranges: Vec<((u32, u32), Vec<(u32, u32)>)>,
    /// Runtime toggle + per-frame instance buffers for automatic GPU instancing (B-095).
    auto_instancing_enabled: bool,
    auto_instance_buffers: [(vk::Buffer, vk::DeviceMemory, *mut u8); MAX_FRAMES_IN_FLIGHT],
    auto_instance_capacity: usize,
    framebuffers: Vec<vk::Framebuffer>,
    overlay_framebuffers: Vec<vk::Framebuffer>,

    pub(crate) msaa_samples: vk::SampleCountFlags,
    msaa_color_image: Option<vk::Image>,
    msaa_color_memory: Option<vk::DeviceMemory>,
    msaa_color_view: Option<vk::ImageView>,

    depth_format: vk::Format,
    depth_image: vk::Image,
    depth_memory: vk::DeviceMemory,
    depth_view: vk::ImageView,

    render_pass: vk::RenderPass,
    overlay_render_pass: vk::RenderPass,
    descriptor_set_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    graphics_pipeline: vk::Pipeline,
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

    // Shadow resources
    shadow_depth_format: vk::Format,
    shadow_render_pass: vk::RenderPass,
    shadow_depth_image: vk::Image,
    shadow_depth_memory: vk::DeviceMemory,
    shadow_depth_view: vk::ImageView,
    /// Per-layer 2D views into the cascade array, one framebuffer each.
    shadow_layer_views: [vk::ImageView; MAX_SHADOW_CASCADES],
    shadow_sampler: vk::Sampler,
    shadow_framebuffers: [vk::Framebuffer; MAX_SHADOW_CASCADES],
    shadow_descriptor_set_layout: vk::DescriptorSetLayout,
    shadow_descriptor_sets: [vk::DescriptorSet; MAX_FRAMES_IN_FLIGHT],
    shadow_pipeline_layout: vk::PipelineLayout,
    shadow_pipeline: vk::Pipeline,

    // Local (point/spot) shadow cube-array atlas (B-089)
    local_light_shadows_enabled: bool,
    local_shadow_depth_format: vk::Format,
    local_shadow_image: vk::Image,
    local_shadow_memory: vk::DeviceMemory,
    local_shadow_cube_view: vk::ImageView,
    local_shadow_layer_views: Vec<vk::ImageView>,
    local_shadow_sampler: vk::Sampler,
    local_shadow_framebuffers: Vec<vk::Framebuffer>,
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
    /// Active directional shadow cascade count (1..=3).
    shadow_cascades: u32,
    last_cascade_count: usize,
    last_cascade_matrices: [Mat4; MAX_SHADOW_CASCADES],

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
    ssr_depth_resolve_image: Option<vk::Image>,
    ssr_depth_resolve_memory: Option<vk::DeviceMemory>,
    ssr_depth_resolve_view: Option<vk::ImageView>,

    // Forward+ tiled light culling (16x16 screen tiles, GPU compute pass)
    forward_plus_enabled: bool,
    forward_plus_set_layout: vk::DescriptorSetLayout,
    forward_plus_pool: vk::DescriptorPool,
    forward_plus_sets: [vk::DescriptorSet; MAX_FRAMES_IN_FLIGHT],
    forward_plus_pipeline_layout: vk::PipelineLayout,
    forward_plus_pipeline: vk::Pipeline,
    forward_plus_buffers: [(vk::Buffer, vk::DeviceMemory); MAX_FRAMES_IN_FLIGHT],
    forward_plus_mapped: [*mut u8; MAX_FRAMES_IN_FLIGHT],
    forward_plus_capacity: usize,
    forward_plus_tiles: (u32, u32),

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

    shadow_dirty: bool,
    swapchain_dirty: bool,
    last_light_pos: Vec3,
    last_light_space_matrix: Mat4,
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

        let required_extensions = ash_window::enumerate_required_extensions(raw_display)?;
        let app_name = CString::new("quick3d").unwrap();
        let engine_name = CString::new("quick3d-vulkan").unwrap();
        let app_info = vk::ApplicationInfo::default()
            .application_name(&app_name)
            .application_version(vk::make_api_version(0, 0, 2, 0))
            .engine_name(&engine_name)
            .engine_version(vk::make_api_version(0, 0, 2, 0))
            .api_version(vk::make_api_version(0, 1, 2, 0));

        let instance_create_info = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_extension_names(required_extensions);

        let instance = unsafe { entry.create_instance(&instance_create_info, None)? };
        let surface_loader = ash::khr::surface::Instance::new(&entry, &instance);
        let surface = unsafe {
            ash_window::create_surface(&entry, &instance, raw_display, raw_window, None)?
        };

        let (physical_device, queue_family_index) =
            pick_physical_device(&instance, &surface_loader, surface)?;

        let queue_priorities = [1.0f32];
        let queue_create_info = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family_index)
            .queue_priorities(&queue_priorities)];

        let dev_props = unsafe { instance.get_physical_device_properties(physical_device) };
        let dev_features = unsafe { instance.get_physical_device_features(physical_device) };
        let anisotropy_enabled = dev_features.sampler_anisotropy == vk::TRUE;
        let max_anisotropy = dev_props.limits.max_sampler_anisotropy.clamp(1.0, 8.0);
        let msaa_samples = choose_msaa_samples(&dev_props);
        let cube_array_supported = dev_features.image_cube_array == vk::TRUE;
        let independent_blend_supported = dev_features.independent_blend == vk::TRUE;
        let enabled_features = vk::PhysicalDeviceFeatures::default()
            .sampler_anisotropy(anisotropy_enabled)
            .image_cube_array(cube_array_supported)
            .independent_blend(independent_blend_supported);
        let ray_tracing_supported =
            crate::raytracing::query_ray_tracing_support(&instance, physical_device);

        let mut device_extensions = vec![ash::khr::swapchain::NAME.as_ptr()];
        if ray_tracing_supported {
            device_extensions.push(ash::khr::deferred_host_operations::NAME.as_ptr());
            device_extensions.push(ash::khr::acceleration_structure::NAME.as_ptr());
            device_extensions.push(ash::khr::ray_query::NAME.as_ptr());
        }
        let mut vulkan12_features = vk::PhysicalDeviceVulkan12Features::default()
            .buffer_device_address(ray_tracing_supported);
        let mut as_features = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default()
            .acceleration_structure(ray_tracing_supported);
        let mut rq_features =
            vk::PhysicalDeviceRayQueryFeaturesKHR::default().ray_query(ray_tracing_supported);
        let mut device_create_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_create_info)
            .enabled_extension_names(&device_extensions)
            .enabled_features(&enabled_features);
        if ray_tracing_supported {
            device_create_info = device_create_info
                .push_next(&mut vulkan12_features)
                .push_next(&mut as_features)
                .push_next(&mut rq_features);
        }

        let device = unsafe { instance.create_device(physical_device, &device_create_info, None)? };
        let graphics_queue = unsafe { device.get_device_queue(queue_family_index, 0) };

        let swapchain_loader = ash::khr::swapchain::Device::new(&instance, &device);
        let (
            swapchain,
            swapchain_format,
            swapchain_extent,
            swapchain_images,
            swapchain_transfer_src,
            swapchain_transfer_dst,
        ) = create_swapchain(
            &surface_loader,
            &swapchain_loader,
            physical_device,
            surface,
            win_w,
            win_h,
            vk::SwapchainKHR::null(),
        )?;
        let swapchain_image_views =
            create_swapchain_image_views(&device, &swapchain_images, swapchain_format)?;

        let hdr_format = pick_hdr_color_format(&instance, physical_device);
        let hdr_target = hdr_format.is_some() && swapchain_transfer_dst;
        let color_format = hdr_format.unwrap_or(swapchain_format);
        let (hdr_color_image, hdr_color_memory, hdr_color_view) = create_image_and_view(
            &instance,
            physical_device,
            &device,
            swapchain_extent,
            color_format,
            vk::SampleCountFlags::TYPE_1,
            vk::ImageUsageFlags::COLOR_ATTACHMENT
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST
                | vk::ImageUsageFlags::SAMPLED,
            vk::ImageAspectFlags::COLOR,
        )?;
        let (msaa_color_image, msaa_color_memory, msaa_color_view) =
            if msaa_samples != vk::SampleCountFlags::TYPE_1 {
                let (img, mem, view) = create_image_and_view(
                    &instance,
                    physical_device,
                    &device,
                    swapchain_extent,
                    color_format,
                    msaa_samples,
                    vk::ImageUsageFlags::COLOR_ATTACHMENT,
                    vk::ImageAspectFlags::COLOR,
                )?;
                (Some(img), Some(mem), Some(view))
            } else {
                (None, None, None)
            };

        let depth_format = find_depth_format(&instance, physical_device)?;
        let (depth_image, depth_memory, depth_view) = create_depth_resources(
            &instance,
            physical_device,
            &device,
            swapchain_extent,
            depth_format,
            msaa_samples,
            if msaa_samples == vk::SampleCountFlags::TYPE_1 {
                vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                    | vk::ImageUsageFlags::SAMPLED
                    | vk::ImageUsageFlags::TRANSFER_SRC
            } else {
                vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
            },
        )?;

        let (ssr_depth_resolve_image, ssr_depth_resolve_memory, ssr_depth_resolve_view) =
            if msaa_samples != vk::SampleCountFlags::TYPE_1 {
                let (img, mem, view) = create_depth_resources(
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
                (Some(img), Some(mem), Some(view))
            } else {
                (None, None, None)
            };

        let render_pass =
            create_main_render_pass(&device, color_format, depth_format, msaa_samples, hdr_target)?;
        let overlay_render_pass =
            create_overlay_render_pass(&device, color_format, depth_format, msaa_samples, hdr_target)?;
        // With an HDR target the scene resolves into one offscreen image that is
        // blitted to the swapchain; otherwise each swapchain image is a target.
        let color_views: Vec<vk::ImageView> = if hdr_target {
            vec![hdr_color_view]
        } else {
            swapchain_image_views.clone()
        };
        let framebuffers = create_framebuffers(
            &device,
            render_pass,
            &color_views,
            msaa_color_view,
            depth_view,
            ssr_depth_resolve_view,
            swapchain_extent,
        )?;
        let overlay_framebuffers = create_framebuffers(
            &device,
            overlay_render_pass,
            &color_views,
            msaa_color_view,
            depth_view,
            ssr_depth_resolve_view,
            swapchain_extent,
        )?;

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
        ) = create_skin_descriptor_resources(&instance, physical_device, &device)?;
        let (pipeline_layout, graphics_pipeline, blend_pipeline) = create_main_pipeline(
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
        let mut render_finished_semaphores = Vec::with_capacity(swapchain_images.len());
        for _ in 0..swapchain_images.len() {
            render_finished_semaphores
                .push(unsafe { device.create_semaphore(&semaphore_info, None)? });
        }
        let images_in_flight = vec![vk::Fence::null(); swapchain_images.len()];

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
                .descriptor_count((pool_texture_cap * 7 + 16) * MAX_FRAMES_IN_FLIGHT as u32),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count((pool_texture_cap * 2 + 16) * MAX_FRAMES_IN_FLIGHT as u32),
        ];
        if ray_tracing_supported {
            pool_sizes.push(
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(16),
            );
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
            .min_lod(0.0)
            .max_lod(16.0)
            .anisotropy_enable(anisotropy_enabled)
            .max_anisotropy(if anisotropy_enabled {
                max_anisotropy
            } else {
                1.0
            });
        let shared_sampler = unsafe { device.create_sampler(&sampler_info, None)? };

        // Shadow resources
        let shadow_depth_format = depth_format;
        let shadow_render_pass = create_shadow_render_pass(&device, shadow_depth_format)?;
        let shadow_extent = vk::Extent2D {
            width: SHADOW_MAP_SIZE,
            height: SHADOW_MAP_SIZE,
        };
        let (shadow_depth_image, shadow_depth_memory, shadow_depth_view, shadow_layer_views) =
            create_shadow_cascade_resources(
                &instance,
                physical_device,
                &device,
                shadow_extent,
                shadow_depth_format,
                MAX_SHADOW_CASCADES as u32,
            )?;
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
        let mut shadow_framebuffers = [vk::Framebuffer::null(); MAX_SHADOW_CASCADES];
        for (layer, fb) in shadow_framebuffers.iter_mut().enumerate() {
            let shadow_attachments = [shadow_layer_views[layer]];
            let shadow_fb_info = vk::FramebufferCreateInfo::default()
                .render_pass(shadow_render_pass)
                .attachments(&shadow_attachments)
                .width(SHADOW_MAP_SIZE)
                .height(SHADOW_MAP_SIZE)
                .layers(1);
            *fb = unsafe { device.create_framebuffer(&shadow_fb_info, None)? };
        }

        let (
            shadow_descriptor_set_layout,
            shadow_descriptor_sets,
            shadow_pipeline_layout,
            shadow_pipeline,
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
        // so start with a tiny 1x1 cube placeholder that the lazy atlas replaces.
        let (local_shadow_image, local_shadow_memory, local_shadow_cube_view, _) =
            create_local_shadow_resources(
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
        ) = create_overlay_pipelines(&device, overlay_render_pass, msaa_samples)?;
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
            norm_batch.pop().expect("default normal texture")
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
            shadow_depth_view,
            shadow_sampler,
            default_normal_view,
            default_material_ubo,
            &frame_ubo_buffers,
            local_shadow_cube_view,
            local_shadow_sampler,
            &texture_inputs,
            &texture_color_spaces,
        )?
        .into_iter()
        .map(Some)
        .collect();

        let white_view = textures[0].as_ref().unwrap().view;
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
                parallax_enabled: mat.parallax_enabled,
                metallic_factor: mat.metallic_factor,
                roughness_factor: mat.roughness_factor,
                opacity: mat.opacity,
                alpha_mode: mat.alpha_mode,
                uv_scale: mat.uv_scale,
                uv_offset: mat.uv_offset,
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
                shadow_depth_view,
                shadow_sampler,
                albedo_view,
                normal_view,
                rough_view,
                metal_view,
                height_view,
                &frame_ubo_buffers,
                ubo_buffer,
                local_shadow_cube_view,
                local_shadow_sampler,
            );
            materials.push(Some(VulkanMaterial {
                ubo_buffer,
                ubo_memory,
                descriptor_sets,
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
            let depth_src_view = ssr_depth_resolve_view.unwrap_or(depth_view);
            PostProcessResources::create(
                &instance,
                physical_device,
                &device,
                swapchain_extent,
                color_format,
                depth_format,
                hdr_color_view,
                depth_src_view,
                pipeline_layout,
                &shader.vertex_spv,
            )
            .ok()
        } else {
            None
        };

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
                auto_instance_capacity: 0,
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
                shadow_cascades: 3,
                last_cascade_count: 0,
                last_cascade_matrices: [Mat4::IDENTITY; MAX_SHADOW_CASCADES],
                shadow_descriptor_set_layout,
                shadow_descriptor_sets,
                shadow_pipeline_layout,
                shadow_pipeline,
                local_light_shadows_enabled: true,
                local_shadow_depth_format: shadow_depth_format,
                local_shadow_image,
                local_shadow_memory,
                local_shadow_cube_view,
                local_shadow_layer_views: Vec::new(),
                local_shadow_sampler,
                local_shadow_framebuffers: Vec::new(),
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
                forward_plus_buffers: [
                    (vk::Buffer::null(), vk::DeviceMemory::null()),
                    (vk::Buffer::null(), vk::DeviceMemory::null()),
                ],
                forward_plus_mapped: [std::ptr::null_mut(); MAX_FRAMES_IN_FLIGHT],
                forward_plus_capacity: 0,
                forward_plus_tiles: (1, 1),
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
                shadow_dirty: true,
                swapchain_dirty: false,
                last_light_pos: Vec3::ZERO,
                last_light_space_matrix: Mat4::IDENTITY,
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
            if let Some(view) = self.msaa_color_view.take() {
                self.device.destroy_image_view(view, None);
            }
            if let Some(img) = self.msaa_color_image.take() {
                self.device.destroy_image(img, None);
            }
            if let Some(mem) = self.msaa_color_memory.take() {
                self.device.free_memory(mem, None);
            }
            self.device.destroy_image_view(self.depth_view, None);
            self.device.destroy_image(self.depth_image, None);
            self.device.free_memory(self.depth_memory, None);
            if let Some(view) = self.ssr_depth_resolve_view.take() {
                self.device.destroy_image_view(view, None);
            }
            if let Some(img) = self.ssr_depth_resolve_image.take() {
                self.device.destroy_image(img, None);
            }
            if let Some(mem) = self.ssr_depth_resolve_memory.take() {
                self.device.free_memory(mem, None);
            }
        }
        self.destroy_reflection_history();

        let old_swapchain = self.swapchain;
        let (swapchain, format, extent, images, transfer_src, transfer_dst) = create_swapchain(
            &self.surface_loader,
            &self.swapchain_loader,
            self.physical_device,
            self.surface,
            w,
            h,
            old_swapchain,
        )?;
        unsafe {
            self.swapchain_loader.destroy_swapchain(old_swapchain, None);
        }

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
        self.images_in_flight = vec![vk::Fence::null(); images.len()];

        self.swapchain = swapchain;
        self.swapchain_format = format;
        self.swapchain_extent = extent;
        self.swapchain_image_layouts = vec![vk::ImageLayout::UNDEFINED; images.len()];
        self.swapchain_images = images;
        self.swapchain_transfer_src = transfer_src;
        // HDR targeting is decided once at surface creation; surface usage flags
        // are stable for the lifetime of the surface.
        let _ = transfer_dst;
        self.reflections_history_valid = false;
        self.swapchain_image_views = create_swapchain_image_views(
            &self.device,
            &self.swapchain_images,
            self.swapchain_format,
        )?;
        if self.hdr_target {
            unsafe {
                self.device.destroy_image_view(self.hdr_color_view, None);
                self.device.destroy_image(self.hdr_color_image, None);
                self.device.free_memory(self.hdr_color_memory, None);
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
                    | vk::ImageUsageFlags::SAMPLED,
                vk::ImageAspectFlags::COLOR,
            )?;
            self.hdr_color_image = img;
            self.hdr_color_memory = mem;
            self.hdr_color_view = view;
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
            self.msaa_color_image = Some(img);
            self.msaa_color_memory = Some(mem);
            self.msaa_color_view = Some(view);
        }

        let (depth_image, depth_memory, depth_view) = create_depth_resources(
            &self.instance,
            self.physical_device,
            &self.device,
            self.swapchain_extent,
            self.depth_format,
            self.msaa_samples,
            if self.msaa_samples == vk::SampleCountFlags::TYPE_1 {
                vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                    | vk::ImageUsageFlags::SAMPLED
                    | vk::ImageUsageFlags::TRANSFER_SRC
            } else {
                vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
            },
        )?;
        self.depth_image = depth_image;
        self.depth_memory = depth_memory;
        self.depth_view = depth_view;
        self.destroy_reflection_history();
        if self.msaa_samples != vk::SampleCountFlags::TYPE_1 {
            let (img, mem, view) = create_depth_resources(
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
            self.ssr_depth_resolve_image = Some(img);
            self.ssr_depth_resolve_memory = Some(mem);
            self.ssr_depth_resolve_view = Some(view);
        }
        self.create_reflection_history()?;
        let color_views: Vec<vk::ImageView> = if self.hdr_target {
            vec![self.hdr_color_view]
        } else {
            self.swapchain_image_views.clone()
        };
        self.framebuffers = create_framebuffers(
            &self.device,
            self.render_pass,
            &color_views,
            self.msaa_color_view,
            self.depth_view,
            self.ssr_depth_resolve_view,
            self.swapchain_extent,
        )?;
        self.overlay_framebuffers = create_framebuffers(
            &self.device,
            self.overlay_render_pass,
            &color_views,
            self.msaa_color_view,
            self.depth_view,
            self.ssr_depth_resolve_view,
            self.swapchain_extent,
        )?;
        self.write_reflection_descriptors();
        self.write_probe_descriptor();
        if let Some(post) = self.post_resources.as_mut() {
            let depth_src_view = self.ssr_depth_resolve_view.unwrap_or(self.depth_view);
            post.rebuild(
                &self.instance,
                self.physical_device,
                &self.device,
                self.swapchain_extent,
                self.hdr_format,
                self.hdr_color_view,
                depth_src_view,
            )?;
        }

        Ok(true)
    }

    /// Destroys the local shadow atlas resources (must be called outside a
    /// frame; callers are expected to have waited for device idle).
    fn destroy_local_shadow_resources(&mut self) {
        unsafe {
            for fb in self.local_shadow_framebuffers.drain(..) {
                if fb != vk::Framebuffer::null() {
                    self.device.destroy_framebuffer(fb, None);
                }
            }
            for view in self.local_shadow_layer_views.drain(..) {
                self.device.destroy_image_view(view, None);
            }
            if self.local_shadow_cube_view != vk::ImageView::null() {
                self.device.destroy_image_view(self.local_shadow_cube_view, None);
                self.local_shadow_cube_view = vk::ImageView::null();
            }
            if self.local_shadow_image != vk::Image::null() {
                self.device.destroy_image(self.local_shadow_image, None);
                self.local_shadow_image = vk::Image::null();
            }
            if self.local_shadow_memory != vk::DeviceMemory::null() {
                self.device.free_memory(self.local_shadow_memory, None);
                self.local_shadow_memory = vk::DeviceMemory::null();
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
        let (image, memory, cube_view, layer_views) = create_local_shadow_resources(
            &self.instance,
            self.physical_device,
            &self.device,
            extent,
            self.local_shadow_depth_format,
            layers,
        )?;
        self.local_shadow_image = image;
        self.local_shadow_memory = memory;
        self.local_shadow_cube_view = cube_view;
        self.local_shadow_layer_views = layer_views;
        self.local_shadow_layer_capacity = round_local_shadow_layers(layers);
        for view in &self.local_shadow_layer_views {
            let fb_info = vk::FramebufferCreateInfo::default()
                .render_pass(self.shadow_render_pass)
                .attachments(std::slice::from_ref(view))
                .width(LOCAL_SHADOW_MAP_SIZE)
                .height(LOCAL_SHADOW_MAP_SIZE)
                .layers(1);
            let fb = unsafe { self.device.create_framebuffer(&fb_info, None)? };
            self.local_shadow_framebuffers.push(fb);
        }
        self.write_local_shadow_descriptors();
        Ok(())
    }

    /// Rewrites the `localShadowCube` binding (set 0, binding 7) on every live
    /// material descriptor set with the current cube-array view + sampler.
    fn write_local_shadow_descriptors(&mut self) {
        if self.local_shadow_cube_view == vk::ImageView::null() {
            return;
        }
        let info = [vk::DescriptorImageInfo::default()
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .image_view(self.local_shadow_cube_view)
            .sampler(self.local_shadow_sampler)];
        let mut writes = Vec::new();
        for slot in self.materials.iter().flatten() {
            for set in slot.descriptor_sets {
                writes.push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(LOCAL_SHADOW_BINDING)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(&info),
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
            let (pipeline_layout, graphics_pipeline, blend_pipeline) =
                match create_main_pipeline_with_modules(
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
            self.blend_pipeline = blend_pipeline;
            self.active_shader_name = shader.name.clone();
            self.active_shader_vert_hash = vert_hash;
            self.active_shader_frag_hash = frag_hash;
        }
        if !shadow_unchanged {
            unsafe {
                self.device.destroy_pipeline(self.shadow_pipeline, None);
                self.device
                    .destroy_pipeline_layout(self.shadow_pipeline_layout, None);
            }
            let (shadow_layout, shadow_pipeline) = create_shadow_graphics_pipeline(
                &self.device,
                self.shadow_render_pass,
                self.shadow_descriptor_set_layout,
                self.skin_descriptor_set_layout,
                shader,
            )?;
            self.shadow_pipeline_layout = shadow_layout;
            self.shadow_pipeline = shadow_pipeline;
            self.active_shadow_vert_hash = shadow_vert_hash;
            self.shadow_dirty = true;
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

    fn ensure_overlay_buffer_capacity(
        &mut self,
        frame: usize,
        needed_verts: usize,
    ) -> Result<(), RendererError> {
        if needed_verts <= self.overlay_vertex_caps[frame] {
            return Ok(());
        }
        let new_cap = needed_verts
            .next_power_of_two()
            .max(INITIAL_OVERLAY_VERTEX_CAP);
        let byte_size = (new_cap * std::mem::size_of::<OverlayVertex>()) as vk::DeviceSize;
        let (new_buf, new_mem) = create_buffer(
            &self.instance,
            self.physical_device,
            &self.device,
            byte_size,
            vk::BufferUsageFlags::VERTEX_BUFFER,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        let new_mapped = unsafe {
            self.device
                .map_memory(new_mem, 0, byte_size, vk::MemoryMapFlags::empty())?
        } as *mut u8;
        unsafe {
            if !self.overlay_vertex_mapped[frame].is_null() {
                self.device
                    .unmap_memory(self.overlay_vertex_memories[frame]);
            }
            self.device
                .destroy_buffer(self.overlay_vertex_buffers[frame], None);
            self.device
                .free_memory(self.overlay_vertex_memories[frame], None);
        }
        self.overlay_vertex_buffers[frame] = new_buf;
        self.overlay_vertex_memories[frame] = new_mem;
        self.overlay_vertex_mapped[frame] = new_mapped;
        self.overlay_vertex_caps[frame] = new_cap;
        Ok(())
    }

    fn record_overlay_pass(
        &mut self,
        cmd: vk::CommandBuffer,
        frame: usize,
        camera: &Camera,
        scene: &Scene,
        mesh_infos: &[MeshRenderInfo],
    ) -> Result<(), RendererError> {
        let has_selection = !self.selected_mesh_indices.is_empty();
        if self.overlay_batch.is_empty() && !has_selection {
            return Ok(());
        }

        // Build unified vertex buffer slice: [depth_lines | selection_wireframes | gizmo_lines | gizmo_tris]
        self.overlay_scratch.clear();
        self.overlay_scratch
            .extend_from_slice(&self.overlay_batch.depth_lines);
        if has_selection {
            let mut tmp = OverlayBatch::new();
            for &mesh_idx in &self.selected_mesh_indices {
                if !mesh_infos.get(mesh_idx).map(|m| m.alive).unwrap_or(false) {
                    continue;
                }
                if let Some(mesh) = scene.meshes.get(mesh_idx) {
                    let world = self
                        .last_mesh_matrices
                        .get(mesh_idx)
                        .copied()
                        .unwrap_or_else(|| *mesh.matrix.borrow());
                    tmp.add_mesh_wireframe(mesh, world, [1.0, 0.72, 0.15, 0.95]);
                }
            }
            self.overlay_scratch.extend_from_slice(&tmp.depth_lines);
        }
        let depth_line_count = self.overlay_scratch.len() as u32;

        let gizmo_line_start = self.overlay_scratch.len() as u32;
        self.overlay_scratch
            .extend_from_slice(&self.overlay_batch.gizmo_lines);
        let gizmo_line_count = self.overlay_batch.gizmo_lines.len() as u32;

        let gizmo_tri_start = self.overlay_scratch.len() as u32;
        self.overlay_scratch
            .extend_from_slice(&self.overlay_batch.gizmo_tris);
        let gizmo_tri_count = self.overlay_batch.gizmo_tris.len() as u32;

        let total = self.overlay_scratch.len();
        if total == 0 {
            return Ok(());
        }

        self.ensure_overlay_buffer_capacity(frame, total)?;
        let byte_len = total * std::mem::size_of::<OverlayVertex>();
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytemuck::cast_slice::<OverlayVertex, u8>(&self.overlay_scratch).as_ptr(),
                self.overlay_vertex_mapped[frame],
                byte_len,
            );
        }

        let vp = Mat4::from_cols_array_2d(&camera.projection_matrix)
            * Mat4::from_cols_array_2d(&camera.modelview_matrix);
        let pc = OverlayPushConstants {
            view_proj: vp.to_cols_array_2d(),
        };

        unsafe {
            self.device.cmd_bind_vertex_buffers(
                cmd,
                0,
                &[self.overlay_vertex_buffers[frame]],
                &[0],
            );
            self.device.cmd_push_constants(
                cmd,
                self.overlay_pipeline_layout,
                vk::ShaderStageFlags::VERTEX,
                0,
                bytemuck::bytes_of(&pc),
            );
            if depth_line_count > 0 {
                self.device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.overlay_depth_line_pipeline,
                );
                self.device.cmd_draw(cmd, depth_line_count, 1, 0, 0);
            }
            if gizmo_tri_count > 0 {
                self.device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.overlay_xray_tri_pipeline,
                );
                self.device
                    .cmd_draw(cmd, gizmo_tri_count, 1, gizmo_tri_start, 0);
            }
            if gizmo_line_count > 0 {
                self.device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.overlay_xray_line_pipeline,
                );
                self.device
                    .cmd_draw(cmd, gizmo_line_count, 1, gizmo_line_start, 0);
            }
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
    /// chain of a freshly uploaded cubemap (B-090).
    fn refresh_skybox_ibl_sampler(&mut self, size: u32) -> Result<(), RendererError> {
        let sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .min_lod(0.0)
            .max_lod((ibl_mip_count(size) - 1) as f32)
            .anisotropy_enable(false)
            .max_anisotropy(1.0);
        let sampler = unsafe { self.device.create_sampler(&sampler_info, None)? };
        let old = std::mem::replace(&mut self.skybox_cubemap.sampler, sampler);
        unsafe { self.device.destroy_sampler(old, None) };
        Ok(())
    }

    fn destroy_reflection_history(&mut self) {
        unsafe {
            for i in 0..MAX_FRAMES_IN_FLIGHT {
                if self.reflection_history_color_view[i] != vk::ImageView::null() {
                    self.device
                        .destroy_image_view(self.reflection_history_color_view[i], None);
                    self.reflection_history_color_view[i] = vk::ImageView::null();
                }
                if self.reflection_history_color[i] != vk::Image::null() {
                    self.device
                        .destroy_image(self.reflection_history_color[i], None);
                    self.reflection_history_color[i] = vk::Image::null();
                }
                if self.reflection_history_color_memory[i] != vk::DeviceMemory::null() {
                    self.device
                        .free_memory(self.reflection_history_color_memory[i], None);
                    self.reflection_history_color_memory[i] = vk::DeviceMemory::null();
                }
                if self.reflection_history_depth_view[i] != vk::ImageView::null() {
                    self.device
                        .destroy_image_view(self.reflection_history_depth_view[i], None);
                    self.reflection_history_depth_view[i] = vk::ImageView::null();
                }
                if self.reflection_history_depth[i] != vk::Image::null() {
                    self.device
                        .destroy_image(self.reflection_history_depth[i], None);
                    self.reflection_history_depth[i] = vk::Image::null();
                }
                if self.reflection_history_depth_memory[i] != vk::DeviceMemory::null() {
                    self.device
                        .free_memory(self.reflection_history_depth_memory[i], None);
                    self.reflection_history_depth_memory[i] = vk::DeviceMemory::null();
                }
                self.reflection_history_layout_ready[i] = false;
            }
        }
        self.reflections_history_valid = false;
    }

    fn create_reflection_history(&mut self) -> Result<(), RendererError> {
        for i in 0..MAX_FRAMES_IN_FLIGHT {
            let history_color_format = if self.hdr_target {
                self.hdr_format
            } else {
                self.swapchain_format
            };
            let (color, color_mem, color_view) = create_image_and_view(
                &self.instance,
                self.physical_device,
                &self.device,
                self.swapchain_extent,
                history_color_format,
                vk::SampleCountFlags::TYPE_1,
                vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                vk::ImageAspectFlags::COLOR,
            )?;
            let (depth, depth_mem, depth_view) = create_depth_resources(
                &self.instance,
                self.physical_device,
                &self.device,
                self.swapchain_extent,
                self.depth_format,
                vk::SampleCountFlags::TYPE_1,
                vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
            )?;
            self.reflection_history_color[i] = color;
            self.reflection_history_color_memory[i] = color_mem;
            self.reflection_history_color_view[i] = color_view;
            self.reflection_history_depth[i] = depth;
            self.reflection_history_depth_memory[i] = depth_mem;
            self.reflection_history_depth_view[i] = depth_view;
            self.reflection_history_layout_ready[i] = false;
        }
        let cmd = begin_single_time_commands(&self.device, self.command_pool)?;
        let mut barriers = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT * 2);
        for i in 0..MAX_FRAMES_IN_FLIGHT {
            barriers.push(
                vk::ImageMemoryBarrier::default()
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(self.reflection_history_color[i])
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
                    .image(self.reflection_history_depth[i])
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::DEPTH,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .dst_access_mask(vk::AccessFlags::SHADER_READ),
            );
            self.reflection_history_layout_ready[i] = true;
        }
        unsafe {
            self.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &barriers,
            );
        }
        end_single_time_commands(&self.device, self.command_pool, self.graphics_queue, cmd)?;
        Ok(())
    }

    /// Ensures the per-frame tile light list storage buffer exists and is
    /// mapped, growing (and rebinding descriptor set `frame`) when the tile
    /// count grows past the current allocation.
    fn ensure_forward_plus_buffer(
        &mut self,
        frame: usize,
        tile_count: usize,
    ) -> Result<*mut u8, RendererError> {
        let needed = (tile_count * crate::forward_plus::TILE_LIST_STRIDE * 4).max(4);
        if self.forward_plus_capacity >= needed
            && self.forward_plus_buffers[frame].0 != vk::Buffer::null()
        {
            return Ok(self.forward_plus_mapped[frame]);
        }
        unsafe {
            if self.forward_plus_buffers[frame].0 != vk::Buffer::null() {
                self.device.unmap_memory(self.forward_plus_buffers[frame].1);
                self.device
                    .destroy_buffer(self.forward_plus_buffers[frame].0, None);
                self.device
                    .free_memory(self.forward_plus_buffers[frame].1, None);
                self.forward_plus_buffers[frame] = (vk::Buffer::null(), vk::DeviceMemory::null());
                self.forward_plus_mapped[frame] = std::ptr::null_mut();
            }
            let alloc_capacity = needed.max(4096);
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
            let buffer_info = [vk::DescriptorBufferInfo::default()
                .buffer(buffer)
                .offset(0)
                .range(alloc_capacity as vk::DeviceSize)];
            let ubo_info = [vk::DescriptorBufferInfo::default()
                .buffer(self.frame_ubo_buffers[frame])
                .offset(0)
                .range(std::mem::size_of::<FrameUniforms>() as vk::DeviceSize)];
            let writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(self.forward_plus_sets[frame])
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .buffer_info(&ubo_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(self.forward_plus_sets[frame])
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&buffer_info),
            ];
            self.device.update_descriptor_sets(&writes, &[]);
            self.forward_plus_capacity = alloc_capacity;
            Ok(self.forward_plus_mapped[frame])
        }
    }

    fn write_reflection_descriptors(&self) {
        if self.reflection_history_color_view[0] == vk::ImageView::null() {
            return;
        }
        write_reflection_descriptor_sets(
            &self.device,
            &self.reflection_descriptor_sets,
            self.skybox_cubemap.view,
            self.skybox_cubemap.sampler,
            &self.reflection_history_color_view,
            &self.reflection_history_depth_view,
            self.reflection_color_sampler,
            self.reflection_depth_sampler,
        );
    }

    fn capture_reflection_history(
        &mut self,
        cmd: vk::CommandBuffer,
        frame: usize,
        image_index: u32,
    ) {
        if !self.reflections_enabled || !self.swapchain_transfer_src {
            return;
        }
        let extent = self.swapchain_extent;
        let color_src = if self.hdr_target {
            self.hdr_color_image
        } else {
            self.swapchain_images[image_index as usize]
        };
        let depth_src = if let Some(img) = self.ssr_depth_resolve_image {
            img
        } else {
            self.depth_image
        };
        let color_dst = self.reflection_history_color[frame];
        let depth_dst = self.reflection_history_depth[frame];
        let history_old = if self.reflection_history_layout_ready[frame] {
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        } else {
            vk::ImageLayout::UNDEFINED
        };

        let color_range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let depth_range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::DEPTH,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };

        let color_restored_layout = if self.hdr_target {
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
        } else {
            vk::ImageLayout::PRESENT_SRC_KHR
        };
        let barriers = [
            vk::ImageMemoryBarrier::default()
                .old_layout(color_restored_layout)
                .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(color_src)
                .subresource_range(color_range)
                .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ),
            vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(depth_src)
                .subresource_range(depth_range)
                .src_access_mask(vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ),
            vk::ImageMemoryBarrier::default()
                .old_layout(history_old)
                .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(color_dst)
                .subresource_range(color_range)
                .src_access_mask(vk::AccessFlags::SHADER_READ)
                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE),
            vk::ImageMemoryBarrier::default()
                .old_layout(history_old)
                .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(depth_dst)
                .subresource_range(depth_range)
                .src_access_mask(vk::AccessFlags::SHADER_READ)
                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE),
        ];
        unsafe {
            self.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                    | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS
                    | vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &barriers,
            );
            let color_copy = [vk::ImageCopy::default()
                .src_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .dst_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .extent(vk::Extent3D {
                    width: extent.width,
                    height: extent.height,
                    depth: 1,
                })];
            self.device.cmd_copy_image(
                cmd,
                color_src,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                color_dst,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &color_copy,
            );
            let depth_copy = [vk::ImageCopy::default()
                .src_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::DEPTH,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .dst_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::DEPTH,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .extent(vk::Extent3D {
                    width: extent.width,
                    height: extent.height,
                    depth: 1,
                })];
            self.device.cmd_copy_image(
                cmd,
                depth_src,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                depth_dst,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &depth_copy,
            );
            let restore = [
                vk::ImageMemoryBarrier::default()
                    .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                    .new_layout(color_restored_layout)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(color_src)
                    .subresource_range(color_range)
                    .src_access_mask(vk::AccessFlags::TRANSFER_READ)
                    .dst_access_mask(vk::AccessFlags::MEMORY_READ),
                vk::ImageMemoryBarrier::default()
                    .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                    .new_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(depth_src)
                    .subresource_range(depth_range)
                    .src_access_mask(vk::AccessFlags::TRANSFER_READ)
                    .dst_access_mask(vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE),
                vk::ImageMemoryBarrier::default()
                    .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(color_dst)
                    .subresource_range(color_range)
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ),
                vk::ImageMemoryBarrier::default()
                    .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(depth_dst)
                    .subresource_range(depth_range)
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ),
            ];
            self.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::FRAGMENT_SHADER
                    | vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                    | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &restore,
            );
        }
        self.reflection_history_layout_ready[frame] = true;
        self.reflections_history_valid = true;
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
            self.shadow_depth_view,
            self.shadow_sampler,
            albedo_view,
            normal_view,
            rough_view,
            metal_view,
            height_view,
            &self.frame_ubo_buffers,
            ubo_buffer,
            self.local_shadow_cube_view,
            self.local_shadow_sampler,
        );
        Ok(VulkanMaterial {
            ubo_buffer,
            ubo_memory,
            descriptor_sets,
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
            self.shadow_depth_view,
            self.shadow_sampler,
            self.default_normal_view,
            self.default_material_ubo,
            &self.frame_ubo_buffers,
            self.local_shadow_cube_view,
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

/// GL cube-face conventions for point-light shadow maps (B-089):
/// (face direction, up vector) for faces 0..5 in +X, -X, +Y, -Y, +Z, -Z order.
fn cube_face_dir_up(face: usize) -> (Vec3, Vec3) {
    match face {
        0 => (Vec3::X, Vec3::new(0.0, -1.0, 0.0)),
        1 => (-Vec3::X, Vec3::new(0.0, -1.0, 0.0)),
        2 => (Vec3::Y, Vec3::Z),
        3 => (-Vec3::Y, -Vec3::Z),
        4 => (Vec3::Z, Vec3::new(0.0, -1.0, 0.0)),
        _ => (-Vec3::Z, Vec3::new(0.0, -1.0, 0.0)),
    }
}

/// Picks an up vector that is not (anti)parallel to `dir` for spot shadow views.
fn spot_up_for_direction(dir: Vec3) -> Vec3 {
    let abs = dir.abs();
    if abs.y < abs.x && abs.y < abs.z {
        Vec3::Y
    } else if abs.x <= abs.z {
        Vec3::X
    } else {
        Vec3::Z
    }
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
        if self.local_shadow_framebuffers.is_empty() {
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
                &[],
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
        for &slot in light_slots {
            let light = match self.light_table.get(slot) {
                Some(l) => l,
                None => continue,
            };
            let face_count = if light.kind == LightType::Spot { 1 } else { 6 };
            let base_layer = slot * 6;
            for face in 0..face_count {
                let layer = base_layer + face;
                if layer as usize >= self.local_shadow_framebuffers.len() {
                    continue;
                }
                let rp_begin = vk::RenderPassBeginInfo::default()
                    .render_pass(self.shadow_render_pass)
                    .framebuffer(self.local_shadow_framebuffers[layer as usize])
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
                &[],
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
        for cascade in 0..cascade_count {
            let rp_begin = vk::RenderPassBeginInfo::default()
                .render_pass(self.shadow_render_pass)
                .framebuffer(self.shadow_framebuffers[cascade])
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
                return Ok(RenderStats {
                    total_objects: scene.meshes.len(),
                    culled_objects: scene.meshes.len(),
                    msaa_samples: self.msaa_samples.as_raw(),
                    ..Default::default()
                });
            }
            SwapchainExtentAction::Recreate(w, h) => {
                if !self.recreate_swapchain(w, h)? {
                    return Ok(RenderStats {
                        total_objects: scene.meshes.len(),
                        culled_objects: scene.meshes.len(),
                        msaa_samples: self.msaa_samples.as_raw(),
                        ..Default::default()
                    });
                }
                self.swapchain_dirty = false;
            }
            SwapchainExtentAction::Keep => {}
        }

        self.ensure_shader(shader)?;

        let frame = self.current_frame;
        // Wait for all in-flight frames because scene/shadow/post-process render
        // targets (HDR color, depth, MSAA, SSAO, bloom, scratch) are shared
        // across frames in flight; overlapping submissions can race and flicker.
        unsafe {
            self.device
                .wait_for_fences(&self.in_flight_fences, true, u64::MAX)?;
        }
        self.flush_retired_for_frame(frame);

        let mut acquired_image_index = None;
        for attempt in 0..2 {
            let acquire = unsafe {
                self.swapchain_loader.acquire_next_image(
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
                        return Ok(RenderStats {
                            total_objects: scene.meshes.len(),
                            culled_objects: scene.meshes.len(),
                            msaa_samples: self.msaa_samples.as_raw(),
                            ..Default::default()
                        });
                    }
                    self.swapchain_dirty = false;
                }
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                    self.swapchain_dirty = true;
                    return Ok(RenderStats {
                        total_objects: scene.meshes.len(),
                        culled_objects: scene.meshes.len(),
                        msaa_samples: self.msaa_samples.as_raw(),
                        ..Default::default()
                    });
                }
                Err(e) => return Err(RendererError::from(e)),
            }
        }
        let image_index = match acquired_image_index {
            Some(idx) => idx,
            None => {
                return Ok(RenderStats {
                    total_objects: scene.meshes.len(),
                    culled_objects: scene.meshes.len(),
                    msaa_samples: self.msaa_samples.as_raw(),
                    ..Default::default()
                });
            }
        };

        if let Some(&prev_fence) = self.images_in_flight.get(image_index as usize) {
            if prev_fence != vk::Fence::null() && prev_fence != self.in_flight_fences[frame] {
                unsafe {
                    self.device.wait_for_fences(&[prev_fence], true, u64::MAX)?;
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
            self.shadow_dirty = true;
        } else if meshes_moved {
            self.cached_scene_bounds = scene_graph.compute_scene_bounds();
            self.shadow_dirty = true;
        }

        let scene_bounds = if self.cached_scene_bounds.radius > 0.0 {
            self.cached_scene_bounds
        } else {
            BoundingSphere {
                center: Vec3::ZERO,
                radius: 1.0,
            }
        };
        let light_pos = Vec3::new(30.0, 60.0, 20.0);
        let light_moved = self.last_light_pos.distance(light_pos) > 0.001;
        let light_space_matrix = fit_directional_shadow_matrix(camera, &scene_bounds, light_pos);
        let cascade_count = (self.shadow_cascades as usize).clamp(1, MAX_SHADOW_CASCADES);
        let cascade_splits = shadow_cascade_splits(cascade_count);
        let mut cascade_matrices = [light_space_matrix; MAX_SHADOW_CASCADES];
        for (i, split) in cascade_splits.iter().enumerate().take(cascade_count) {
            cascade_matrices[i] = fit_cascade_shadow_matrix(camera, split[0], split[1], light_pos);
        }
        let cascade_changed = cascade_matrices != self.last_cascade_matrices
            || cascade_count != self.last_cascade_count;
        if cascade_changed {
            self.last_cascade_matrices = cascade_matrices;
            self.last_cascade_count = cascade_count;
        }

        let vw = self.swapchain_extent.width.max(1) as f32;
        let vh = self.swapchain_extent.height.max(1) as f32;
        let probe_position = self
            .reflection_probes
            .iter()
            .filter(|p| p.baked)
            .min_by(|a, b| {
                a.position
                    .distance_squared(camera.position)
                    .total_cmp(&b.position.distance_squared(camera.position))
            })
            .map(|p| [p.position.x, p.position.y, p.position.z, p.radius])
            .unwrap_or([0.0; 4]);

        // B-089: per-light cube/spot shadow matrices. Slot order matches the
        // packed LightUniforms array (live lights in slot order).
        let shadow_slot_count = if self.local_lights_enabled {
            self.light_table.len()
        } else {
            0
        };
        let local_shadows_enabled =
            self.local_light_shadows_enabled && self.local_lights_enabled && shadow_slot_count > 0;
        let mut local_shadows = [LocalShadowUniforms::default(); MAX_LIGHTS];
        if local_shadows_enabled {
            let near = 0.1f32;
            for (slot, light) in self.light_table.lights.iter().flatten().enumerate() {
                if slot >= MAX_LIGHTS {
                    break;
                }
                let entry = &mut local_shadows[slot];
                entry.position_far = [
                    light.position.x,
                    light.position.y,
                    light.position.z,
                    light.range.max(0.001),
                ];
                entry.params = [
                    (slot * 6) as f32,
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
                    let proj = Mat4::perspective_rh_gl(
                        (2.0 * light.outer_cone.max(0.01)).clamp(0.01, std::f32::consts::PI - 0.01),
                        1.0,
                        near,
                        light.range.max(0.001),
                    ) * vulkan_clip_matrix();
                    let m = proj * view;
                    entry.spot_matrix = m.to_cols_array_2d();
                    entry.face_matrices[0] = entry.spot_matrix;
                } else {
                    let proj = Mat4::perspective_rh_gl(
                        std::f32::consts::FRAC_PI_2,
                        1.0,
                        near,
                        light.range.max(0.001),
                    ) * vulkan_clip_matrix();
                    for face in 0..6 {
                        let (dir, up) = cube_face_dir_up(face);
                        let view = Mat4::look_at_rh(light.position, light.position + dir, up);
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
        let tonemap_active = self.tonemapping_enabled && tonemap_pass_enabled;
        let bloom_active = self.hdr_target && self.post_resources.is_some() && bloom_pass_enabled;
        let ssao_active = self.hdr_target && self.post_resources.is_some() && ssao_pass_enabled;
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
                if tonemap_active { 1.0 } else { 0.0 },
                // Prefiltered IBL mip count (0 disables skybox-based IBL, B-090).
                if self.skybox_has_cubemap {
                    self.skybox_cubemap.mip_levels as f32
                } else {
                    0.0
                },
            ],
            lights: [LightUniforms::default(); MAX_LIGHTS],
            cascade_light_space: cascade_matrices.map(|m| m.to_cols_array_2d()),
            cascade_splits: [
                cascade_splits[0][1],
                cascade_splits[1][1],
                cascade_splits[2][1],
                cascade_count as f32,
            ],
            probe_position,
            local_shadows,
        };
        let mut uniforms = uniforms;
        let light_count = if self.local_lights_enabled {
            self.light_table.pack(&mut uniforms.lights)
        } else {
            0
        };
        uniforms.light_params[1] = light_count as f32;
        let forward_plus_active = self.forward_plus_enabled
            && self.local_lights_enabled
            && light_count > 0;
        let tile_dims = if forward_plus_active {
            crate::forward_plus::tile_grid(self.swapchain_extent.width, self.swapchain_extent.height)
        } else {
            (1, 1)
        };
        self.forward_plus_tiles = tile_dims;
        let tile_total = (tile_dims.0 * tile_dims.1) as usize;
        let forward_plus_mapped = if forward_plus_active {
            Some(self.ensure_forward_plus_buffer(frame, tile_total)?)
        } else {
            None
        };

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
        let forward_plus_active = forward_plus_active && !rt_active;

        let need_shadow_pass = self.shadows_enabled
            && !rt_active
            && (self.shadow_dirty
                || light_moved
                || cascade_changed
                || self.last_light_space_matrix != light_space_matrix);
        if need_shadow_pass {
            self.last_light_pos = light_pos;
            self.last_light_space_matrix = light_space_matrix;
            self.shadow_dirty = false;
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
        self.visible_meshes
            .sort_unstable_by_key(|&idx| mesh_infos[idx].texture_index);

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
                    0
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
        let lit_blend_pipeline = if rt_active {
            self.ray_tracing.blend_pipeline
        } else {
            self.blend_pipeline
        };

        // Upload per-frame skeletal skinning matrices and influences before shadow/main passes (B-096).
        self.sync_skin_buffers(frame)?;

        let lod_selections = self.select_mesh_lods(camera);
        let auto_batches_drawn;
        unsafe {
            self.device.begin_command_buffer(cmd, &begin_info)?;
            if need_shadow_pass {
                self.record_shadow_pass(cmd, frame, mesh_infos);
            }
            // B-089: local point/spot shadow pass into the cube-array atlas.
            let local_shadow_slots: Vec<usize> = if self.local_light_shadows_enabled
                && self.local_lights_enabled
                && !self.local_shadow_framebuffers.is_empty()
            {
                self.light_table
                    .lights
                    .iter()
                    .enumerate()
                    .filter_map(|(slot, l)| l.as_ref().map(|_| slot))
                    .take(MAX_LIGHTS)
                    .collect()
            } else {
                Vec::new()
            };
            if !local_shadow_slots.is_empty() {
                self.record_local_shadow_pass(cmd, frame, &local_shadow_slots, mesh_infos);
            }
            if forward_plus_active {
                let mapped = forward_plus_mapped.expect("forward+ buffer mapped");
                // `ensure_forward_plus_buffer` allocates tile_count * STRIDE u32 words
                // (= * 4 bytes); slice by that word count, not the byte count.
                let words = tile_total * crate::forward_plus::TILE_LIST_STRIDE;
                let slice = std::slice::from_raw_parts_mut(mapped.cast::<u32>(), words);
                slice.fill(0);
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
                self.device.cmd_dispatch(
                    cmd,
                    tile_dims.0,
                    tile_dims.1,
                    1,
                );
                let compute_barrier = vk::BufferMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(self.forward_plus_buffers[frame].0)
                    .offset(0)
                    .size(vk::WHOLE_SIZE);
                self.device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[compute_barrier],
                    &[],
                );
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
            if forward_plus_active {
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
                &[],
            );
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

            // Automatic instancing: visible shared-buffer opaque meshes that share a
            // material (>= AUTO_BATCH_MIN_COUNT) are drawn in instanced batches below.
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
            auto_batches_drawn = auto_batches.len();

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
                            self.device.cmd_bind_descriptor_sets(
                                cmd,
                                vk::PipelineBindPoint::GRAPHICS,
                                lit_layout,
                                1,
                                &[self.reflection_descriptor_sets[frame]],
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

            // Instanced batches: one descriptor bind per material, one draw per geometry group.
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
                let total_members: usize = auto_batches
                    .iter()
                    .flat_map(|b| b.groups.iter().map(|g| g.2.len()))
                    .sum();
                match self.ensure_auto_instance_buffer(frame, total_members) {
                    Ok(dst) => {
                        let mut slot = 0usize;
                        for batch in &auto_batches {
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
                            for (first, count, members) in &batch.groups {
                                for (k, &mesh_idx) in members.iter().enumerate() {
                                    *dst.add(slot + k) =
                                        InstanceData::from_mat4(self.last_mesh_matrices[mesh_idx]);
                                }
                                let inst_buf = self.auto_instance_buffers[frame].0;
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
                    Err(_) => {
                        // Fall back to individual draws for every batched mesh.
                        for &mesh_idx in &batched_meshes {
                            if let Some(info) = mesh_infos.get(mesh_idx) {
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
                }
                self.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    lit_layout,
                    3,
                    &[self.skin_descriptor_sets[frame]],
                    &[],
                );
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

            self.device.cmd_end_render_pass(cmd);
            self.capture_reflection_history(cmd, frame, image_index);

            // Weighted blended OIT accumulation pass (B-097): draws transparent
            // meshes unsorted into accum (RGBA16F) + revealage (R16F) against the
            // read-only scene depth buffer.
            if oit_active {
                if let Some(post) = self.post_resources.as_ref() {
                    let oit_begin = vk::RenderPassBeginInfo::default()
                        .render_pass(post.oit_render_pass)
                        .framebuffer(post.oit_framebuffer)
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
                        3,
                        &[self.skin_descriptor_sets[frame]],
                        &[],
                    );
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

            // Compositor: bloom + half-res SSAO + OIT resolve compute passes (B-092, B-097).
            if bloom_active || ssao_active || oit_active {
                let hdr_layout = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
                let depth_src_image = self.ssr_depth_resolve_image.unwrap_or(self.depth_image);
                if let Some(post) = self.post_resources.as_mut() {
                    post.record(
                        &self.device,
                        cmd,
                        frame,
                        self.hdr_color_image,
                        hdr_layout,
                        depth_src_image,
                        self.swapchain_extent,
                        camera,
                        bloom_active,
                        ssao_active,
                        oit_active,
                    );
                }
            }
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
                            0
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
            self.blit_hdr_to_swapchain(cmd, image_index);
            self.device.end_command_buffer(cmd)?;
        }

        let wait_semaphores = [self.image_available_semaphores[frame]];
        // Wait at BOTH COLOR_ATTACHMENT_OUTPUT (direct swapchain render pass)
        // and TRANSFER (HDR->swapchain blit and reflection history copy) (B-101).
        let wait_stages = [
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT | vk::PipelineStageFlags::TRANSFER,
        ];
        let render_finished = self.render_finished_semaphores[image_index as usize];
        let signal_semaphores = [render_finished];
        let command_buffers = [self.command_buffers[frame]];
        let submit_info = vk::SubmitInfo::default()
            .wait_semaphores(&wait_semaphores)
            .wait_dst_stage_mask(&wait_stages)
            .command_buffers(&command_buffers)
            .signal_semaphores(&signal_semaphores);

        unsafe {
            self.device.queue_submit(
                self.graphics_queue,
                &[submit_info],
                self.in_flight_fences[frame],
            )?;
        }

        let cpu_frame_ms = cpu_start.elapsed().as_secs_f64() * 1000.0;

        let swapchains = [self.swapchain];
        let image_indices = [image_index];
        let present_info = vk::PresentInfoKHR::default()
            .wait_semaphores(&signal_semaphores)
            .swapchains(&swapchains)
            .image_indices(&image_indices);

        let present_res = unsafe {
            self.swapchain_loader
                .queue_present(self.graphics_queue, &present_info)
        };
        match present_res {
            Ok(false) => {}
            Ok(true) | Err(vk::Result::ERROR_OUT_OF_DATE_KHR) | Err(vk::Result::SUBOPTIMAL_KHR) => {
                self.swapchain_dirty = true;
            }
            Err(e) => return Err(RendererError::from(e)),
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
        Ok(RenderStats {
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
                && !self.local_shadow_framebuffers.is_empty()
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
        })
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
            for fb in self.shadow_framebuffers {
                if fb != vk::Framebuffer::null() {
                    self.device.destroy_framebuffer(fb, None);
                }
            }
            for view in self.shadow_layer_views {
                self.device.destroy_image_view(view, None);
            }
            self.device.destroy_pipeline(self.shadow_pipeline, None);
            self.device
                .destroy_pipeline_layout(self.shadow_pipeline_layout, None);
            self.device
                .destroy_descriptor_set_layout(self.shadow_descriptor_set_layout, None);
            self.device.destroy_sampler(self.shadow_sampler, None);
            self.device.destroy_image_view(self.shadow_depth_view, None);
            self.device.destroy_image(self.shadow_depth_image, None);
            self.device.free_memory(self.shadow_depth_memory, None);
            self.device
                .destroy_render_pass(self.shadow_render_pass, None);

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
            if let Some(view) = self.msaa_color_view.take() {
                self.device.destroy_image_view(view, None);
            }
            if let Some(img) = self.msaa_color_image.take() {
                self.device.destroy_image(img, None);
            }
            if let Some(mem) = self.msaa_color_memory.take() {
                self.device.free_memory(mem, None);
            }
            self.device.destroy_image_view(self.depth_view, None);
            self.device.destroy_image(self.depth_image, None);
            self.device.free_memory(self.depth_memory, None);
            if let Some(view) = self.ssr_depth_resolve_view.take() {
                self.device.destroy_image_view(view, None);
            }
            if let Some(img) = self.ssr_depth_resolve_image.take() {
                self.device.destroy_image(img, None);
            }
            if let Some(mem) = self.ssr_depth_resolve_memory.take() {
                self.device.free_memory(mem, None);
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
            self.device
                .destroy_descriptor_pool(self.skin_descriptor_pool, None);
            self.device
                .destroy_descriptor_set_layout(self.skin_descriptor_set_layout, None);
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
                for fb in self.probe_framebuffers {
                    self.device.destroy_framebuffer(fb, None);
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
            self.swapchain_loader
                .destroy_swapchain(self.swapchain, None);
            self.device.destroy_device(None);
            self.surface_loader.destroy_surface(self.surface, None);
            self.instance.destroy_instance(None);
        }
    }
}

/// Compute a scene-anchored directional light-space matrix (invariant under camera rotation/movement),
/// ported from `VulkanBackend::fitDirectionalShadowMatrix` in `sdlgl3-wavefront`.
pub fn fit_directional_shadow_matrix(
    camera: &Camera,
    scene_bounds: &BoundingSphere,
    light_pos: Vec3,
) -> Mat4 {
    let has_bounds = scene_bounds.radius > 0.1;
    let camera_anchored = !(has_bounds && scene_bounds.radius <= 100.0);
    let (mut shadow_center, sphere_radius, z_padding) = if !camera_anchored {
        let r = (scene_bounds.radius * 1.05).max(3.5);
        (scene_bounds.center, r, r.max(10.0))
    } else {
        let near_dist = 0.1f32;
        let shadow_dist = 25.0f32;
        let p = camera.projection_matrix;
        let p11 = if p[1][1] != 0.0 { p[1][1] } else { 2.4142 };
        let p00 = if p[0][0] != 0.0 { p[0][0] } else { 1.358 };
        let mut r = 10.0f32;
        for d in [near_dist, shadow_dist] {
            let h = d / p11;
            let w = d / p00;
            let c = camera.position + camera.direction * d;
            for sx in [-1.0f32, 1.0] {
                for sy in [-1.0f32, 1.0] {
                    let corner = c + camera.right * (w * sx) + camera.up * (h * sy);
                    r = r.max(corner.distance(camera.position));
                }
            }
        }
        (camera.position, r, 45.0)
    };

    let light_dir = light_pos.normalize_or_zero();
    let light_dir = if light_dir.length_squared() > 0.0 {
        light_dir
    } else {
        Vec3::new(0.3, 0.8, 0.4).normalize()
    };
    let light_up = if light_dir.y.abs() > 0.99 {
        Vec3::Z
    } else {
        Vec3::Y
    };

    if camera_anchored {
        // Snap camera-anchored shadow frustum to shadow-map texel increments to stop shadow edge crawl.
        let light_right = light_up.cross(light_dir).normalize();
        let ortho_up = light_dir.cross(light_right).normalize();
        let texel_size = (2.0 * sphere_radius) / (SHADOW_MAP_SIZE as f32);
        if texel_size > 0.0 {
            let x = (shadow_center.dot(light_right) / texel_size).round() * texel_size;
            let y = (shadow_center.dot(ortho_up) / texel_size).round() * texel_size;
            let z = shadow_center.dot(light_dir);
            shadow_center = light_right * x + ortho_up * y + light_dir * z;
        }
    }

    let light_distance = sphere_radius + z_padding;
    let light_eye = shadow_center + light_dir * light_distance;
    let light_view = Mat4::look_at_rh(light_eye, shadow_center, light_up);
    let light_proj = Mat4::orthographic_rh_gl(
        -sphere_radius,
        sphere_radius,
        -sphere_radius,
        sphere_radius,
        0.0,
        2.0 * light_distance,
    );

    let clip = Mat4::from_cols_array(&[
        1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5, 1.0,
    ]);

    clip * light_proj * light_view
}

/// Cascade split distances (start, end) from the camera, in world units,
/// blended evenly between linear and logarithmic spacing.
#[must_use]
pub(crate) fn shadow_cascade_splits(count: usize) -> [[f32; 2]; MAX_SHADOW_CASCADES] {
    let count = count.clamp(1, MAX_SHADOW_CASCADES);
    let near = 0.1f32;
    let far = 120.0f32;
    let mut out = [[0.0; 2]; MAX_SHADOW_CASCADES];
    let mut start = near;
    for i in 0..count {
        let t1 = (i + 1) as f32 / count as f32;
        let end = if i + 1 == count {
            far
        } else {
            0.5 * (far * t1) + 0.5 * (near * (far / near).powf(t1))
        };
        out[i] = [start, end];
        start = end;
    }
    out
}

/// Light-space matrix for one cascade: an orthographic frustum fitted to the
/// camera frustum slice between `near_dist` and `far_dist`, snapped to shadow
/// map texels to prevent edge crawl.
#[must_use]
pub(crate) fn fit_cascade_shadow_matrix(
    camera: &Camera,
    near_dist: f32,
    far_dist: f32,
    light_pos: Vec3,
) -> Mat4 {
    let p = camera.projection_matrix;
    let p11 = if p[1][1] != 0.0 { p[1][1] } else { 2.4142 };
    let p00 = if p[0][0] != 0.0 { p[0][0] } else { 1.358 };
    let mut corners = [Vec3::ZERO; 8];
    let mut n = 0;
    for d in [near_dist, far_dist] {
        let h = d / p11;
        let w = d / p00;
        let c = camera.position + camera.direction * d;
        for sx in [-1.0f32, 1.0] {
            for sy in [-1.0f32, 1.0] {
                corners[n] = c + camera.right * (w * sx) + camera.up * (h * sy);
                n += 1;
            }
        }
    }
    let mut center = Vec3::ZERO;
    for c in corners {
        center += c;
    }
    center /= n as f32;
    let radius = corners
        .iter()
        .fold(0.0f32, |r, c| r.max(c.distance(center)))
        .max(1.0);

    let light_dir = light_pos.normalize_or_zero();
    let light_dir = if light_dir.length_squared() > 0.0 {
        light_dir
    } else {
        Vec3::new(0.3, 0.8, 0.4).normalize()
    };
    let light_up = if light_dir.y.abs() > 0.99 {
        Vec3::Z
    } else {
        Vec3::Y
    };
    let light_right = light_up.cross(light_dir).normalize();
    let ortho_up = light_dir.cross(light_right).normalize();
    let texel_size = (2.0 * radius) / (SHADOW_MAP_SIZE as f32);
    if texel_size > 0.0 {
        let x = (center.dot(light_right) / texel_size).round() * texel_size;
        let y = (center.dot(ortho_up) / texel_size).round() * texel_size;
        let z = center.dot(light_dir);
        center = light_right * x + ortho_up * y + light_dir * z;
    }

    let light_distance = radius + 50.0;
    let light_eye = center + light_dir * light_distance;
    let light_view = Mat4::look_at_rh(light_eye, center, light_up);
    let light_proj =
        Mat4::orthographic_rh_gl(-radius, radius, -radius, radius, 0.0, 2.0 * light_distance);
    let clip = Mat4::from_cols_array(&[
        1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5, 1.0,
    ]);
    clip * light_proj * light_view
}

/// Creates the cascade shadow depth image as a `VK_IMAGE_2D_ARRAY` with
/// `layers` layers, a whole-array view (for `sampler2DArray`) and one
/// 2D-compatible view per layer (for render pass framebuffers).
fn create_shadow_cascade_resources(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    device: &ash::Device,
    extent: vk::Extent2D,
    format: vk::Format,
    layers: u32,
) -> Result<
    (
        vk::Image,
        vk::DeviceMemory,
        vk::ImageView,
        [vk::ImageView; MAX_SHADOW_CASCADES],
    ),
    RendererError,
> {
    let image_info = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .extent(vk::Extent3D {
            width: extent.width,
            height: extent.height,
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(layers)
        .format(format)
        .tiling(vk::ImageTiling::OPTIMAL)
        .initial_layout(vk::ImageLayout::UNDEFINED)
        .usage(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::SAMPLED)
        .samples(vk::SampleCountFlags::TYPE_1)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .flags(vk::ImageCreateFlags::empty());
    let image = unsafe { device.create_image(&image_info, None)? };
    let req = unsafe { device.get_image_memory_requirements(image) };
    let mem_type = find_memory_type(
        instance,
        physical_device,
        req.memory_type_bits,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    let alloc = vk::MemoryAllocateInfo::default()
        .allocation_size(req.size)
        .memory_type_index(mem_type);
    let memory = unsafe { device.allocate_memory(&alloc, None)? };
    unsafe { device.bind_image_memory(image, memory, 0)? };

    let array_view_info = vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(vk::ImageViewType::TYPE_2D_ARRAY)
        .format(format)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::DEPTH,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: layers,
        });
    let array_view = unsafe { device.create_image_view(&array_view_info, None)? };

    let mut layer_views = [vk::ImageView::null(); MAX_SHADOW_CASCADES];
    for (layer, view) in layer_views.iter_mut().enumerate() {
        if layer as u32 >= layers {
            break;
        }
        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::DEPTH,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: layer as u32,
                layer_count: 1,
            });
        *view = unsafe { device.create_image_view(&view_info, None)? };
    }
    Ok((image, memory, array_view, layer_views))
}

/// Rounds `layers` up to the next multiple of 6 so cube(-array) views are valid.
pub(crate) fn round_local_shadow_layers(layers: u32) -> u32 {
    ((layers + 5) / 6) * 6
}

/// Creates the local (point/spot) shadow cube-array atlas: image, device memory,
/// a `CUBE_ARRAY` sampling view, and per-layer 2D views (B-089).
fn create_local_shadow_resources(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    device: &ash::Device,
    extent: vk::Extent2D,
    format: vk::Format,
    layers: u32,
) -> Result<
    (
        vk::Image,
        vk::DeviceMemory,
        vk::ImageView,
        Vec<vk::ImageView>,
    ),
    RendererError,
> {
    let layers = round_local_shadow_layers(layers).max(6);
    let image_info = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .extent(vk::Extent3D {
            width: extent.width,
            height: extent.height,
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(layers)
        .format(format)
        .tiling(vk::ImageTiling::OPTIMAL)
        .initial_layout(vk::ImageLayout::UNDEFINED)
        .usage(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::SAMPLED)
        .samples(vk::SampleCountFlags::TYPE_1)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .flags(vk::ImageCreateFlags::CUBE_COMPATIBLE);
    let image = unsafe { device.create_image(&image_info, None)? };
    let req = unsafe { device.get_image_memory_requirements(image) };
    let mem_type = find_memory_type(
        instance,
        physical_device,
        req.memory_type_bits,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    let alloc = vk::MemoryAllocateInfo::default()
        .allocation_size(req.size)
        .memory_type_index(mem_type);
    let memory = unsafe { device.allocate_memory(&alloc, None)? };
    unsafe { device.bind_image_memory(image, memory, 0)? };

    let cube_view_info = vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(vk::ImageViewType::CUBE_ARRAY)
        .format(format)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::DEPTH,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: layers,
        });
    let cube_view = unsafe { device.create_image_view(&cube_view_info, None)? };

    let mut layer_views = Vec::with_capacity(layers as usize);
    for layer in 0..layers {
        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::DEPTH,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: layer,
                layer_count: 1,
            });
        let view = unsafe { device.create_image_view(&view_info, None)? };
        layer_views.push(view);
    }
    Ok((image, memory, cube_view, layer_views))
}

impl VulkanState {
    fn ensure_rt_pipelines(&mut self) -> Result<(), RendererError> {
        if !self.ray_tracing.supported {
            return Ok(());
        }
        if self.ray_tracing.graphics_pipeline != vk::Pipeline::null() {
            return Ok(());
        }
        let (layout, graphics, blend) = create_rt_pipelines(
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
        self.shadow_dirty = true;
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
                self.shadow_dirty = true;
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
            self.shadow_dirty = true;
        }
    }

    fn shadow_cascade_count(&self) -> u32 {
        self.shadow_cascades
    }

    fn set_tonemapping_enabled(&mut self, enabled: bool) {
        self.tonemapping_enabled = enabled;
    }

    fn set_auto_instancing_enabled(&mut self, enabled: bool) {
        self.auto_instancing_enabled = enabled;
    }

    fn is_auto_instancing_enabled(&self) -> bool {
        self.auto_instancing_enabled
    }

    fn is_tonemapping_enabled(&self) -> bool {
        self.tonemapping_enabled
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
        self.shadow_dirty = true;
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
        self.shadow_dirty = true;
        Ok(())
    }

    fn set_mesh_skin_index(&mut self, slot_idx: usize, skin_index: usize) {
        if self.mesh_skin_indices.len() <= slot_idx {
            self.mesh_skin_indices.resize(slot_idx + 1, 0);
        }
        self.mesh_skin_indices[slot_idx] = skin_index;
        self.shadow_dirty = true;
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
            self.shadow_dirty = true;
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
        self.shadow_dirty = true;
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


// ---------------------------------------------------------------------------
// Vulkan helper functions
// ---------------------------------------------------------------------------

fn pick_physical_device(
    instance: &ash::Instance,
    surface_loader: &ash::khr::surface::Instance,
    surface: vk::SurfaceKHR,
) -> Result<(vk::PhysicalDevice, u32), RendererError> {
    let devices = unsafe { instance.enumerate_physical_devices()? };
    if devices.is_empty() {
        return Err(RendererError::VulkanError(
            "no Vulkan physical devices found".to_string(),
        ));
    }

    let mut candidates: Vec<(i32, vk::PhysicalDevice, u32)> = Vec::new();
    for dev in devices {
        let props = unsafe { instance.get_physical_device_properties(dev) };
        let name = unsafe { std::ffi::CStr::from_ptr(props.device_name.as_ptr()) }
            .to_string_lossy()
            .to_string();
        let qfams = unsafe { instance.get_physical_device_queue_family_properties(dev) };
        let q_idx = qfams.iter().enumerate().position(|(idx, q)| {
            let graphics = q.queue_flags.contains(vk::QueueFlags::GRAPHICS);
            let present = unsafe {
                surface_loader
                    .get_physical_device_surface_support(dev, idx as u32, surface)
                    .unwrap_or(false)
            };
            graphics && present
        });
        if let Some(idx) = q_idx {
            let mut score = match props.device_type {
                vk::PhysicalDeviceType::DISCRETE_GPU => 1000,
                vk::PhysicalDeviceType::INTEGRATED_GPU => 500,
                vk::PhysicalDeviceType::VIRTUAL_GPU => 200,
                _ => 50,
            };
            // Prefer native vendor Vulkan drivers over Direct3D12 Dozen translation layers.
            if name.contains("Direct3D12") {
                score -= 250;
            }
            candidates.push((score, dev, idx as u32));
        }
    }

    candidates.sort_by(|a, b| b.0.cmp(&a.0));
    candidates
        .first()
        .map(|&(_, dev, q)| (dev, q))
        .ok_or_else(|| RendererError::VulkanError("no suitable Vulkan GPU/queue found".to_string()))
}

pub(crate) fn find_memory_type(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    type_filter: u32,
    properties: vk::MemoryPropertyFlags,
) -> Result<u32, RendererError> {
    let mem_props = unsafe { instance.get_physical_device_memory_properties(physical_device) };
    for i in 0..mem_props.memory_type_count {
        let suitable = (type_filter & (1 << i)) != 0;
        let has_props = mem_props.memory_types[i as usize]
            .property_flags
            .contains(properties);
        if suitable && has_props {
            return Ok(i);
        }
    }
    Err(RendererError::VulkanError(
        "failed to find suitable Vulkan memory type".to_string(),
    ))
}

fn create_buffer(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    device: &ash::Device,
    size: vk::DeviceSize,
    usage: vk::BufferUsageFlags,
    properties: vk::MemoryPropertyFlags,
) -> Result<(vk::Buffer, vk::DeviceMemory), RendererError> {
    let info = vk::BufferCreateInfo::default()
        .size(size)
        .usage(usage)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    let buffer = unsafe { device.create_buffer(&info, None)? };
    let req = unsafe { device.get_buffer_memory_requirements(buffer) };
    let mem_type = find_memory_type(instance, physical_device, req.memory_type_bits, properties)?;
    let alloc = vk::MemoryAllocateInfo::default()
        .allocation_size(req.size)
        .memory_type_index(mem_type);
    let memory = unsafe { device.allocate_memory(&alloc, None)? };
    unsafe { device.bind_buffer_memory(buffer, memory, 0)? };
    Ok((buffer, memory))
}

pub(crate) fn begin_single_time_commands(
    device: &ash::Device,
    command_pool: vk::CommandPool,
) -> Result<vk::CommandBuffer, RendererError> {
    let alloc = vk::CommandBufferAllocateInfo::default()
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_pool(command_pool)
        .command_buffer_count(1);
    let cmd = unsafe { device.allocate_command_buffers(&alloc)?[0] };
    let begin =
        vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
    unsafe { device.begin_command_buffer(cmd, &begin)? };
    Ok(cmd)
}

pub(crate) fn end_single_time_commands(
    device: &ash::Device,
    command_pool: vk::CommandPool,
    queue: vk::Queue,
    cmd: vk::CommandBuffer,
) -> Result<(), RendererError> {
    unsafe {
        device.end_command_buffer(cmd)?;
        let cmds = [cmd];
        let submit = vk::SubmitInfo::default().command_buffers(&cmds);
        device.queue_submit(queue, &[submit], vk::Fence::null())?;
        device.queue_wait_idle(queue)?;
        device.free_command_buffers(command_pool, &cmds);
    }
    Ok(())
}

fn upload_device_local_buffer(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    device: &ash::Device,
    command_pool: vk::CommandPool,
    graphics_queue: vk::Queue,
    bytes: &[u8],
    usage: vk::BufferUsageFlags,
) -> Result<(vk::Buffer, vk::DeviceMemory), RendererError> {
    let size = bytes.len() as vk::DeviceSize;
    let (staging_buf, staging_mem) = create_buffer(
        instance,
        physical_device,
        device,
        size,
        vk::BufferUsageFlags::TRANSFER_SRC,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )?;
    unsafe {
        let ptr = device.map_memory(staging_mem, 0, size, vk::MemoryMapFlags::empty())? as *mut u8;
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len());
        device.unmap_memory(staging_mem);
    }
    let (buffer, memory) = create_buffer(
        instance,
        physical_device,
        device,
        size,
        vk::BufferUsageFlags::TRANSFER_DST | usage,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    copy_buffer(
        device,
        command_pool,
        graphics_queue,
        staging_buf,
        buffer,
        size,
    )?;
    unsafe {
        device.destroy_buffer(staging_buf, None);
        device.free_memory(staging_mem, None);
    }
    Ok((buffer, memory))
}

pub(crate) fn copy_buffer(
    device: &ash::Device,
    command_pool: vk::CommandPool,
    queue: vk::Queue,
    src: vk::Buffer,
    dst: vk::Buffer,
    size: vk::DeviceSize,
) -> Result<(), RendererError> {
    let cmd = begin_single_time_commands(device, command_pool)?;
    let region = vk::BufferCopy::default().size(size);
    unsafe { device.cmd_copy_buffer(cmd, src, dst, &[region]) };
    end_single_time_commands(device, command_pool, queue, cmd)
}

fn choose_msaa_samples(props: &vk::PhysicalDeviceProperties) -> vk::SampleCountFlags {
    let counts =
        props.limits.framebuffer_color_sample_counts & props.limits.framebuffer_depth_sample_counts;
    if counts.contains(vk::SampleCountFlags::TYPE_4) {
        vk::SampleCountFlags::TYPE_4
    } else if counts.contains(vk::SampleCountFlags::TYPE_2) {
        vk::SampleCountFlags::TYPE_2
    } else {
        vk::SampleCountFlags::TYPE_1
    }
}

fn create_swapchain(
    surface_loader: &ash::khr::surface::Instance,
    swapchain_loader: &ash::khr::swapchain::Device,
    physical_device: vk::PhysicalDevice,
    surface: vk::SurfaceKHR,
    win_w: u32,
    win_h: u32,
    old_swapchain: vk::SwapchainKHR,
) -> Result<
    (
        vk::SwapchainKHR,
        vk::Format,
        vk::Extent2D,
        Vec<vk::Image>,
        bool,
        bool,
    ),
    RendererError,
> {
    let caps = unsafe {
        surface_loader.get_physical_device_surface_capabilities(physical_device, surface)?
    };
    let formats =
        unsafe { surface_loader.get_physical_device_surface_formats(physical_device, surface)? };
    if formats.is_empty() {
        return Err(RendererError::VulkanError(
            "surface reported zero supported Vulkan formats".to_string(),
        ));
    }
    let present_modes = unsafe {
        surface_loader.get_physical_device_surface_present_modes(physical_device, surface)?
    };
    let present_mode = if present_modes.contains(&vk::PresentModeKHR::MAILBOX) {
        vk::PresentModeKHR::MAILBOX
    } else if present_modes.contains(&vk::PresentModeKHR::FIFO_RELAXED) {
        vk::PresentModeKHR::FIFO_RELAXED
    } else {
        vk::PresentModeKHR::FIFO
    };
    let chosen_format = formats
        .iter()
        .copied()
        .find(|f| {
            f.format == vk::Format::B8G8R8A8_SRGB
                && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR
        })
        .or_else(|| {
            formats
                .iter()
                .copied()
                .find(|f| f.format == vk::Format::B8G8R8A8_UNORM)
        })
        .unwrap_or(formats[0]);

    let mut extent = if caps.current_extent.width != u32::MAX {
        caps.current_extent
    } else {
        vk::Extent2D {
            width: win_w.max(1).clamp(
                caps.min_image_extent.width.max(1),
                caps.max_image_extent.width.max(1),
            ),
            height: win_h.max(1).clamp(
                caps.min_image_extent.height.max(1),
                caps.max_image_extent.height.max(1),
            ),
        }
    };
    extent.width = extent.width.max(1);
    extent.height = extent.height.max(1);

    let composite_alpha = [
        vk::CompositeAlphaFlagsKHR::OPAQUE,
        vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
        vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED,
        vk::CompositeAlphaFlagsKHR::INHERIT,
    ]
    .into_iter()
    .find(|flag| caps.supported_composite_alpha.contains(*flag))
    .unwrap_or(vk::CompositeAlphaFlagsKHR::OPAQUE);

    let min_desired = if present_mode == vk::PresentModeKHR::MAILBOX {
        3
    } else {
        2
    };
    let mut image_count = (caps.min_image_count + 1).max(min_desired);
    if caps.max_image_count > 0 && image_count > caps.max_image_count {
        image_count = caps.max_image_count;
    }

    let transfer_src = caps
        .supported_usage_flags
        .contains(vk::ImageUsageFlags::TRANSFER_SRC);
    let transfer_dst = caps
        .supported_usage_flags
        .contains(vk::ImageUsageFlags::TRANSFER_DST);
    let mut image_usage = vk::ImageUsageFlags::COLOR_ATTACHMENT;
    if transfer_src {
        image_usage |= vk::ImageUsageFlags::TRANSFER_SRC;
    }
    if transfer_dst {
        image_usage |= vk::ImageUsageFlags::TRANSFER_DST;
    }

    let info = vk::SwapchainCreateInfoKHR::default()
        .surface(surface)
        .min_image_count(image_count)
        .image_format(chosen_format.format)
        .image_color_space(chosen_format.color_space)
        .image_extent(extent)
        .image_array_layers(1)
        .image_usage(image_usage)
        .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
        .pre_transform(caps.current_transform)
        .composite_alpha(composite_alpha)
        .present_mode(present_mode)
        .clipped(true)
        .old_swapchain(old_swapchain);

    let swapchain = unsafe { swapchain_loader.create_swapchain(&info, None)? };
    let images = unsafe { swapchain_loader.get_swapchain_images(swapchain)? };
    Ok((
        swapchain,
        chosen_format.format,
        extent,
        images,
        transfer_src,
        transfer_dst,
    ))
}

fn create_swapchain_image_views(
    device: &ash::Device,
    images: &[vk::Image],
    format: vk::Format,
) -> Result<Vec<vk::ImageView>, RendererError> {
    let mut views = Vec::with_capacity(images.len());
    for &image in images {
        let info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        views.push(unsafe { device.create_image_view(&info, None)? });
    }
    Ok(views)
}

/// Minimum number of visible meshes sharing a material before they are batched
/// into instanced draws (B-095).
pub const AUTO_BATCH_MIN_COUNT: usize = 8;

/// Groups `items` (mesh index, material key, geometry range) into instancing
/// batches: every material key with at least `min_count` members yields one
/// batch of geometry groups (same index range -> one instanced draw each).
/// Returns `(batches, batched_mesh_indices)`.
#[must_use]
pub fn plan_auto_batches(
    items: &[(usize, Option<usize>, (u32, u32))],
    min_count: usize,
) -> (Vec<AutoBatch>, Vec<usize>) {
    let mut by_material: std::collections::HashMap<Option<usize>, Vec<usize>> =
        std::collections::HashMap::new();
    for (i, (idx, mat, _geom)) in items.iter().enumerate() {
        let _ = idx;
        by_material.entry(*mat).or_default().push(i);
    }
    let mut batches = Vec::new();
    let mut batched = Vec::new();
    for (mat, members) in by_material {
        if members.len() < min_count.max(1) {
            continue;
        }
        let mut groups: Vec<(u32, u32, Vec<usize>)> = Vec::new();
        for &mi in &members {
            let (mesh_idx, _, geom) = items[mi];
            match groups
                .iter_mut()
                .find(|(f, c, _)| *f == geom.0 && *c == geom.1)
            {
                Some((_, _, list)) => list.push(mesh_idx),
                None => groups.push((geom.0, geom.1, vec![mesh_idx])),
            }
        }
        for (_, _, list) in &groups {
            batched.extend_from_slice(list);
        }
        batches.push(AutoBatch {
            material_index: mat,
            groups,
        });
    }
    batches.sort_by_key(|b| b.material_index);
    batched.sort_unstable();
    (batches, batched)
}

/// One automatic instancing batch: a material and its geometry groups.
#[derive(Clone, Debug)]
pub struct AutoBatch {
    pub material_index: Option<usize>,
    /// (first_index, index_count, member mesh indices) — one instanced draw per group.
    pub groups: Vec<(u32, u32, Vec<usize>)>,
}

/// Screen-space thresholds (in pixels of projected bounding-sphere diameter)
/// below which each LOD level is selected.
pub const LOD0_MAX_SCREEN_PX: f32 = 96.0;
pub const LOD1_MAX_SCREEN_PX: f32 = 32.0;

/// Picks the index range for a mesh given its projected screen diameter.
/// `lod_ranges` is ordered coarsest-first (generated level 0 then 1).
#[must_use]
pub fn select_lod_range(base: (u32, u32), lod_ranges: &[(u32, u32)], screen_px: f32) -> (u32, u32) {
    if lod_ranges.is_empty() || !screen_px.is_finite() {
        return base;
    }
    if screen_px < LOD1_MAX_SCREEN_PX && lod_ranges.len() >= 2 {
        lod_ranges[1]
    } else if screen_px < LOD0_MAX_SCREEN_PX {
        lod_ranges[0]
    } else {
        base
    }
}

/// Projected screen diameter (pixels) of a bounding sphere.
#[must_use]
pub fn projected_screen_diameter(radius: f32, distance: f32, fov_y: f32, viewport_h: f32) -> f32 {
    let dist = distance.max(radius.max(1e-4));
    (2.0 * radius / dist) * (viewport_h / (2.0 * (fov_y * 0.5).tan()))
}

impl VulkanState {
    /// Updates `selected_lod_ranges` for every mesh from the camera and
    /// returns how many meshes will draw a generated LOD level.
    fn select_mesh_lods(&mut self, camera: &Camera) -> usize {
        let n = self.last_mesh_matrices.len();
        if self.selected_lod_ranges.len() != n {
            self.selected_lod_ranges = vec![(0, 0); n];
        }
        let p = camera.projection_matrix;
        let p11 = if p[1][1] != 0.0 { p[1][1] } else { 2.4142 };
        let fov_y = 2.0 * (1.0f32 / p11).atan();
        let viewport_h = self.swapchain_extent.height.max(1) as f32;
        let mut selections = 0;
        for idx in 0..n {
            let Some(&(base, ref lod_ranges)) = self.mesh_lod_ranges.get(idx) else {
                self.selected_lod_ranges[idx] = (0, 0);
                continue;
            };
            let (center, radius) = self
                .mesh_bounds
                .get(idx)
                .copied()
                .unwrap_or(([0.0; 3], 0.0));
            let chosen = if lod_ranges.is_empty() {
                base
            } else {
                let model = self.last_mesh_matrices[idx];
                let world_center = model.transform_point3(Vec3::from(center));
                let scale = model.transform_vector3(Vec3::X).length();
                let px = projected_screen_diameter(
                    radius * scale,
                    world_center.distance(camera.position),
                    fov_y,
                    viewport_h,
                );
                let r = select_lod_range(base, lod_ranges, px);
                if r != base {
                    selections += 1;
                }
                r
            };
            self.selected_lod_ranges[idx] = chosen;
        }
        selections
    }

    /// Grows (if needed) the per-frame host-visible instance buffer used by
    /// automatic batches and returns the mapped pointer for `frame`.
    fn ensure_auto_instance_buffer(
        &mut self,
        frame: usize,
        count: usize,
    ) -> Result<*mut InstanceData, RendererError> {
        if count <= self.auto_instance_capacity {
            return Ok(self.auto_instance_buffers[frame].2 as *mut InstanceData);
        }
        unsafe {
            let (buf, mem, _ptr) = self.auto_instance_buffers[frame];
            if buf != vk::Buffer::null() {
                self.device.unmap_memory(mem);
                self.device.destroy_buffer(buf, None);
                self.device.free_memory(mem, None);
            }
        }
        let capacity = count.max(64).next_power_of_two();
        let size = (capacity * std::mem::size_of::<InstanceData>()) as vk::DeviceSize;
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(vk::BufferUsageFlags::VERTEX_BUFFER | vk::BufferUsageFlags::STORAGE_BUFFER)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { self.device.create_buffer(&info, None)? };
        let req = unsafe { self.device.get_buffer_memory_requirements(buffer) };
        let mem_type = find_memory_type(
            &self.instance,
            self.physical_device,
            req.memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type);
        let memory = unsafe { self.device.allocate_memory(&alloc, None)? };
        unsafe {
            self.device.bind_buffer_memory(buffer, memory, 0)?;
            let ptr = self
                .device
                .map_memory(memory, 0, size, vk::MemoryMapFlags::empty())?
                as *mut u8;
            self.auto_instance_buffers[frame] = (buffer, memory, ptr);
        }
        self.auto_instance_capacity = capacity;
        Ok(self.auto_instance_buffers[frame].2 as *mut InstanceData)
    }

    fn destroy_hdr_target(&mut self) {
        unsafe {
            self.device.destroy_image_view(self.hdr_color_view, None);
            self.device.destroy_image(self.hdr_color_image, None);
            self.device.free_memory(self.hdr_color_memory, None);
        }
    }

    /// Copies the resolved HDR scene into the swapchain image and transitions
    /// the swapchain image from its tracked layout (`UNDEFINED` on first use,
    /// `PRESENT_SRC_KHR` after present) to `TRANSFER_DST_OPTIMAL` and back to
    /// `PRESENT_SRC_KHR` (B-101).
    fn blit_hdr_to_swapchain(&mut self, cmd: vk::CommandBuffer, image_index: u32) {
        if !self.hdr_target {
            return;
        }
        let idx = image_index as usize;
        let dst = self.swapchain_images[idx];
        let dst_old_layout = self.swapchain_image_layouts[idx];
        let range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let barriers = [
            vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(self.hdr_color_image)
                .subresource_range(range)
                .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ),
            vk::ImageMemoryBarrier::default()
                .old_layout(dst_old_layout)
                .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(dst)
                .subresource_range(range)
                .src_access_mask(vk::AccessFlags::empty())
                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE),
        ];
        unsafe {
            self.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT | vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &barriers,
            );
            let blit = [vk::ImageBlit::default()
                .src_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .src_offsets([
                    vk::Offset3D { x: 0, y: 0, z: 0 },
                    vk::Offset3D {
                        x: self.swapchain_extent.width as i32,
                        y: self.swapchain_extent.height as i32,
                        z: 1,
                    },
                ])
                .dst_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .dst_offsets([
                    vk::Offset3D { x: 0, y: 0, z: 0 },
                    vk::Offset3D {
                        x: self.swapchain_extent.width as i32,
                        y: self.swapchain_extent.height as i32,
                        z: 1,
                    },
                ])];
            self.device.cmd_blit_image(
                cmd,
                self.hdr_color_image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                dst,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &blit,
                vk::Filter::NEAREST,
            );
            let restore = [
                vk::ImageMemoryBarrier::default()
                    .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                    .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(self.hdr_color_image)
                    .subresource_range(range)
                    .src_access_mask(vk::AccessFlags::TRANSFER_READ)
                    .dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE),
                vk::ImageMemoryBarrier::default()
                    .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(dst)
                    .subresource_range(range)
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::empty()),
            ];
            self.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &restore,
            );
        }
        self.swapchain_image_layouts[idx] = vk::ImageLayout::PRESENT_SRC_KHR;
    }
}

/// Prefers `R16G16B16A16_SFLOAT` for the HDR lit target; `None` falls back to
/// rendering straight into the swapchain format.
fn pick_hdr_color_format(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
) -> Option<vk::Format> {
    let format = vk::Format::R16G16B16A16_SFLOAT;
    let props = unsafe { instance.get_physical_device_format_properties(physical_device, format) };
    let linear = props.linear_tiling_features;
    let optimal = props.optimal_tiling_features;
    let supported = (linear | optimal).contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT);
    if supported {
        Some(format)
    } else {
        None
    }
}


/// Allocates a CUBE_COMPATIBLE image in `SHADER_READ_ONLY_OPTIMAL`-ready
/// layout (`UNDEFINED` until the first bake copies into it).
fn create_empty_cubemap(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    device: &ash::Device,
    size: u32,
    format: vk::Format,
) -> Result<(vk::Image, vk::DeviceMemory, vk::ImageView), RendererError> {
    let image_info = vk::ImageCreateInfo::default()
        .flags(vk::ImageCreateFlags::CUBE_COMPATIBLE)
        .image_type(vk::ImageType::TYPE_2D)
        .extent(vk::Extent3D {
            width: size,
            height: size,
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(6)
        .format(format)
        .tiling(vk::ImageTiling::OPTIMAL)
        .initial_layout(vk::ImageLayout::UNDEFINED)
        .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED)
        .samples(vk::SampleCountFlags::TYPE_1)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    let image = unsafe { device.create_image(&image_info, None)? };
    let req = unsafe { device.get_image_memory_requirements(image) };
    let mem_type = find_memory_type(
        instance,
        physical_device,
        req.memory_type_bits,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    let alloc = vk::MemoryAllocateInfo::default()
        .allocation_size(req.size)
        .memory_type_index(mem_type);
    let memory = unsafe { device.allocate_memory(&alloc, None)? };
    unsafe { device.bind_image_memory(image, memory, 0)? };
    let view_info = vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(vk::ImageViewType::CUBE)
        .format(format)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 6,
        });
    let view = unsafe { device.create_image_view(&view_info, None)? };
    Ok((image, memory, view))
}

fn find_depth_format(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
) -> Result<vk::Format, RendererError> {
    for format in [
        vk::Format::D32_SFLOAT,
        vk::Format::D32_SFLOAT_S8_UINT,
        vk::Format::D24_UNORM_S8_UINT,
    ] {
        let props =
            unsafe { instance.get_physical_device_format_properties(physical_device, format) };
        if props
            .optimal_tiling_features
            .contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT)
        {
            return Ok(format);
        }
    }
    Err(RendererError::VulkanError(
        "no supported depth format found".to_string(),
    ))
}

#[allow(clippy::too_many_arguments)]
fn create_image_and_view(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    device: &ash::Device,
    extent: vk::Extent2D,
    format: vk::Format,
    samples: vk::SampleCountFlags,
    usage: vk::ImageUsageFlags,
    aspect_mask: vk::ImageAspectFlags,
) -> Result<(vk::Image, vk::DeviceMemory, vk::ImageView), RendererError> {
    let image_info = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .extent(vk::Extent3D {
            width: extent.width,
            height: extent.height,
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(1)
        .format(format)
        .tiling(vk::ImageTiling::OPTIMAL)
        .initial_layout(vk::ImageLayout::UNDEFINED)
        .usage(usage)
        .samples(samples)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    let image = unsafe { device.create_image(&image_info, None)? };
    let req = unsafe { device.get_image_memory_requirements(image) };
    let mem_type = find_memory_type(
        instance,
        physical_device,
        req.memory_type_bits,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    let alloc = vk::MemoryAllocateInfo::default()
        .allocation_size(req.size)
        .memory_type_index(mem_type);
    let memory = unsafe { device.allocate_memory(&alloc, None)? };
    unsafe { device.bind_image_memory(image, memory, 0)? };

    let view_info = vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(format)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        });
    let view = unsafe { device.create_image_view(&view_info, None)? };
    Ok((image, memory, view))
}

#[allow(clippy::too_many_arguments)]
fn create_depth_resources(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    device: &ash::Device,
    extent: vk::Extent2D,
    format: vk::Format,
    samples: vk::SampleCountFlags,
    usage: vk::ImageUsageFlags,
) -> Result<(vk::Image, vk::DeviceMemory, vk::ImageView), RendererError> {
    create_image_and_view(
        instance,
        physical_device,
        device,
        extent,
        format,
        samples,
        usage,
        vk::ImageAspectFlags::DEPTH,
    )
}

fn create_reflection_descriptor_set_layout(
    device: &ash::Device,
) -> Result<vk::DescriptorSetLayout, RendererError> {
    let bindings = [
        vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(1)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(2)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(3)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(4)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
    ];
    let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
    Ok(unsafe { device.create_descriptor_set_layout(&info, None)? })
}

/// Bindings for the tile light-cull compute set, matching
/// `shaders/vulkan_light_cull.comp`: binding 0 = FrameUniforms UBO,
/// binding 1 = tile light-list storage buffer.
fn create_skin_descriptor_set_layout(
    device: &ash::Device,
) -> Result<vk::DescriptorSetLayout, RendererError> {
    let bindings = [
        vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .stage_flags(vk::ShaderStageFlags::VERTEX),
        vk::DescriptorSetLayoutBinding::default()
            .binding(1)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .stage_flags(vk::ShaderStageFlags::VERTEX),
    ];
    let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
    Ok(unsafe { device.create_descriptor_set_layout(&info, None)? })
}

#[allow(clippy::type_complexity)]
fn create_skin_descriptor_resources(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    device: &ash::Device,
) -> Result<
    (
        vk::DescriptorSetLayout,
        vk::DescriptorPool,
        [vk::DescriptorSet; MAX_FRAMES_IN_FLIGHT],
        [(vk::Buffer, vk::DeviceMemory, *mut u8); MAX_FRAMES_IN_FLIGHT],
        [usize; MAX_FRAMES_IN_FLIGHT],
        [(vk::Buffer, vk::DeviceMemory, *mut u8); MAX_FRAMES_IN_FLIGHT],
        [usize; MAX_FRAMES_IN_FLIGHT],
    ),
    RendererError,
> {
    let layout = create_skin_descriptor_set_layout(device)?;
    let pool_sizes = [vk::DescriptorPoolSize::default()
        .ty(vk::DescriptorType::STORAGE_BUFFER)
        .descriptor_count((MAX_FRAMES_IN_FLIGHT * 2) as u32)];
    let pool_info = vk::DescriptorPoolCreateInfo::default()
        .max_sets(MAX_FRAMES_IN_FLIGHT as u32)
        .pool_sizes(&pool_sizes);
    let pool = unsafe { device.create_descriptor_pool(&pool_info, None)? };
    let layouts = [layout; MAX_FRAMES_IN_FLIGHT];
    let alloc = vk::DescriptorSetAllocateInfo::default()
        .descriptor_pool(pool)
        .set_layouts(&layouts);
    let sets_vec = unsafe { device.allocate_descriptor_sets(&alloc)? };
    let sets = [sets_vec[0], sets_vec[1]];

    let init_pal_cap = crate::common::MAX_SKIN_JOINTS;
    let init_pal_bytes = (init_pal_cap * std::mem::size_of::<[[f32; 4]; 4]>()) as vk::DeviceSize;
    let identity_palette = vec![Mat4::IDENTITY.to_cols_array_2d(); init_pal_cap];

    let init_inf_cap = 1usize;
    let init_inf_bytes = (init_inf_cap * std::mem::size_of::<GpuSkinInfluence>()) as vk::DeviceSize;
    let default_inf = [GpuSkinInfluence::default()];

    let mut palette_buffers = [(vk::Buffer::null(), vk::DeviceMemory::null(), std::ptr::null_mut()); MAX_FRAMES_IN_FLIGHT];
    let mut influence_buffers = [(vk::Buffer::null(), vk::DeviceMemory::null(), std::ptr::null_mut()); MAX_FRAMES_IN_FLIGHT];
    for i in 0..MAX_FRAMES_IN_FLIGHT {
        let (pbuf, pmem) = create_buffer(
            instance,
            physical_device,
            device,
            init_pal_bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        let pptr = unsafe { device.map_memory(pmem, 0, init_pal_bytes, vk::MemoryMapFlags::empty())? }
            as *mut u8;
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytemuck::cast_slice::<_, u8>(&identity_palette).as_ptr(),
                pptr,
                init_pal_bytes as usize,
            );
        }
        palette_buffers[i] = (pbuf, pmem, pptr);

        let (ibuf, imem) = create_buffer(
            instance,
            physical_device,
            device,
            init_inf_bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        let iptr = unsafe { device.map_memory(imem, 0, init_inf_bytes, vk::MemoryMapFlags::empty())? }
            as *mut u8;
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytemuck::cast_slice::<_, u8>(&default_inf).as_ptr(),
                iptr,
                init_inf_bytes as usize,
            );
        }
        influence_buffers[i] = (ibuf, imem, iptr);

        update_skin_descriptor_set(device, sets[i], pbuf, ibuf);
    }

    Ok((
        layout,
        pool,
        sets,
        palette_buffers,
        [init_pal_cap; MAX_FRAMES_IN_FLIGHT],
        influence_buffers,
        [init_inf_cap; MAX_FRAMES_IN_FLIGHT],
    ))
}

fn update_skin_descriptor_set(
    device: &ash::Device,
    set: vk::DescriptorSet,
    palette_buffer: vk::Buffer,
    influence_buffer: vk::Buffer,
) {
    let pal_info = [vk::DescriptorBufferInfo::default()
        .buffer(palette_buffer)
        .offset(0)
        .range(vk::WHOLE_SIZE)];
    let inf_info = [vk::DescriptorBufferInfo::default()
        .buffer(influence_buffer)
        .offset(0)
        .range(vk::WHOLE_SIZE)];
    let writes = [
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&pal_info),
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(1)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&inf_info),
    ];
    unsafe { device.update_descriptor_sets(&writes, &[]) };
}

impl VulkanState {
    #[inline]
    fn is_mesh_skinned(&self, mesh_idx: usize) -> bool {
        self.mesh_skin_influences
            .get(mesh_idx)
            .and_then(|o| o.as_ref())
            .is_some_and(|v| !v.is_empty())
    }

    #[inline]
    fn push_constants_for_mesh(
        &self,
        mesh_idx: usize,
        model: Mat4,
        base_normal_cols: [[f32; 4]; 3],
        material_diffuse: [f32; 4],
    ) -> PushConstants {
        let skin = self
            .skin_slot_ranges
            .get(mesh_idx)
            .and_then(|o| *o)
            .and_then(|(inf_offset, _inf_count)| {
                let skin_idx = self.mesh_skin_indices.get(mesh_idx).copied().unwrap_or(0);
                let palette = self.skin_palettes.get(skin_idx)?;
                if palette.is_empty() {
                    return None;
                }
                let palette_base = (skin_idx * crate::common::MAX_SKIN_JOINTS) as u32;
                let base_vertex = self.mesh_base_vertices.get(mesh_idx).copied().unwrap_or(0);
                let joint_count = palette.len().min(crate::common::MAX_SKIN_JOINTS) as u32;
                Some((palette_base, inf_offset, base_vertex, joint_count))
            });
        PushConstants {
            model: model.to_cols_array_2d(),
            normal_cols: encode_skin_push_cols(base_normal_cols, skin),
            material_diffuse,
        }
    }

    /// Upload the current frame's skeletal skinning palette SSBO and (when dirty)
    /// repacked per-vertex influence SSBO for `frame`. Old buffers are retired
    /// via `retired_buffers[frame]` so in-flight GPU work is never overwritten.
    fn sync_skin_buffers(&mut self, frame: usize) -> Result<(), RendererError> {
        let mut need_desc_update = false;

        if self.skin_influences_dirty[frame] {
            let mut packed_inf: Vec<GpuSkinInfluence> = Vec::new();
            let max_slots = self.mesh_skin_influences.len();
            if self.skin_slot_ranges.len() < max_slots {
                self.skin_slot_ranges.resize(max_slots, None);
            }
            for (slot_idx, slot) in self.mesh_skin_influences.iter().enumerate() {
                if let Some(infs) = slot.as_ref().filter(|v| !v.is_empty()) {
                    let offset = packed_inf.len() as u32;
                    let count = infs.len() as u32;
                    packed_inf.extend_from_slice(infs);
                    self.skin_slot_ranges[slot_idx] = Some((offset, count));
                } else {
                    self.skin_slot_ranges[slot_idx] = None;
                }
            }
            if packed_inf.is_empty() {
                packed_inf.push(GpuSkinInfluence::default());
            }
            if packed_inf.len() > self.skin_influence_caps[frame] {
                let new_cap = packed_inf.len().next_power_of_two().max(64);
                let new_bytes =
                    (new_cap * std::mem::size_of::<GpuSkinInfluence>()) as vk::DeviceSize;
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
                let (old_buf, old_mem, old_ptr) = self.skin_influence_buffers[frame];
                if old_buf != vk::Buffer::null() {
                    if !old_ptr.is_null() {
                        unsafe { self.device.unmap_memory(old_mem) };
                    }
                    self.retired_buffers[frame].push(RetiredBuffer {
                        buffer: old_buf,
                        memory: old_mem,
                    });
                }
                self.skin_influence_buffers[frame] = (new_buf, new_mem, new_ptr);
                self.skin_influence_caps[frame] = new_cap;
                need_desc_update = true;
            }
            let bytes: &[u8] = bytemuck::cast_slice(&packed_inf);
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    self.skin_influence_buffers[frame].2,
                    bytes.len(),
                );
            }
            self.skin_influences_dirty[frame] = false;
        }

        // Upload active skin palettes every frame so animated joint updates are always fresh.
        if !self.skin_palettes.is_empty() || self.skin_palettes_dirty[frame] {
            let (packed_pal, _counts) = pack_skin_palettes(&self.skin_palettes);
            if packed_pal.len() > self.skin_palette_caps[frame] {
                let new_cap = packed_pal
                    .len()
                    .next_power_of_two()
                    .max(crate::common::MAX_SKIN_JOINTS);
                let new_bytes =
                    (new_cap * std::mem::size_of::<[[f32; 4]; 4]>()) as vk::DeviceSize;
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
                let (old_buf, old_mem, old_ptr) = self.skin_palette_buffers[frame];
                if old_buf != vk::Buffer::null() {
                    if !old_ptr.is_null() {
                        unsafe { self.device.unmap_memory(old_mem) };
                    }
                    self.retired_buffers[frame].push(RetiredBuffer {
                        buffer: old_buf,
                        memory: old_mem,
                    });
                }
                self.skin_palette_buffers[frame] = (new_buf, new_mem, new_ptr);
                self.skin_palette_caps[frame] = new_cap;
                need_desc_update = true;
            }
            let bytes: &[u8] = bytemuck::cast_slice(&packed_pal);
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    self.skin_palette_buffers[frame].2,
                    bytes.len(),
                );
            }
            self.skin_palettes_dirty[frame] = false;
        }

        if need_desc_update {
            update_skin_descriptor_set(
                &self.device,
                self.skin_descriptor_sets[frame],
                self.skin_palette_buffers[frame].0,
                self.skin_influence_buffers[frame].0,
            );
        }
        Ok(())
    }
}

fn create_forward_plus_descriptor_layout(
    device: &ash::Device,
) -> Result<vk::DescriptorSetLayout, RendererError> {
    let bindings = [
        vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
            .stage_flags(vk::ShaderStageFlags::COMPUTE),
        vk::DescriptorSetLayoutBinding::default()
            .binding(1)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .stage_flags(vk::ShaderStageFlags::COMPUTE),
    ];
    let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
    Ok(unsafe { device.create_descriptor_set_layout(&info, None)? })
}

fn create_forward_plus_descriptor_sets(
    device: &ash::Device,
) -> Result<
    (
        vk::DescriptorSetLayout,
        vk::DescriptorPool,
        [vk::DescriptorSet; MAX_FRAMES_IN_FLIGHT],
    ),
    RendererError,
> {
    let layout = create_forward_plus_descriptor_layout(device)?;
    // Dedicated pool: the tile-list buffer is rebound per frame on resize.
    let pool_sizes = [
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::UNIFORM_BUFFER)
            .descriptor_count(MAX_FRAMES_IN_FLIGHT as u32),
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(MAX_FRAMES_IN_FLIGHT as u32),
    ];
    let pool_info = vk::DescriptorPoolCreateInfo::default()
        .max_sets(MAX_FRAMES_IN_FLIGHT as u32)
        .pool_sizes(&pool_sizes);
    let pool = unsafe { device.create_descriptor_pool(&pool_info, None)? };
    let layouts = [layout; MAX_FRAMES_IN_FLIGHT];
    let alloc = vk::DescriptorSetAllocateInfo::default()
        .descriptor_pool(pool)
        .set_layouts(&layouts);
    let sets = unsafe { device.allocate_descriptor_sets(&alloc)? };
    Ok((layout, pool, [sets[0], sets[1]]))
}

fn create_forward_plus_pipeline(
    device: &ash::Device,
    set_layout: vk::DescriptorSetLayout,
) -> Result<(vk::PipelineLayout, vk::Pipeline), RendererError> {
    let words: Vec<u32> = LIGHT_CULL_SPV
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let module = create_shader_module(device, &words)?;
    let entry = CString::new("main").unwrap();
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(&entry);
    let set_layouts = [set_layout];
    let layout_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);
    let layout = unsafe { device.create_pipeline_layout(&layout_info, None)? };
    let info = vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(layout);
    let pipeline = unsafe {
        device
            .create_compute_pipelines(vk::PipelineCache::null(), &[info], None)
            .map_err(|(_, e)| e)?[0]
    };
    unsafe { device.destroy_shader_module(module, None) };
    Ok((layout, pipeline))
}


fn write_probe_binding(
    device: &ash::Device,
    descriptor_sets: &[vk::DescriptorSet; MAX_FRAMES_IN_FLIGHT],
    view: vk::ImageView,
    sampler: vk::Sampler,
) {
    let info = [vk::DescriptorImageInfo::default()
        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .image_view(view)
        .sampler(sampler)];
    let writes = [
        vk::WriteDescriptorSet::default()
            .dst_set(descriptor_sets[0])
            .dst_binding(3)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&info),
        vk::WriteDescriptorSet::default()
            .dst_set(descriptor_sets[1])
            .dst_binding(3)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&info),
    ];
    unsafe { device.update_descriptor_sets(&writes, &[]) };
}

fn write_reflection_descriptor_sets(
    device: &ash::Device,
    descriptor_sets: &[vk::DescriptorSet; MAX_FRAMES_IN_FLIGHT],
    cubemap_view: vk::ImageView,
    cubemap_sampler: vk::Sampler,
    color_views: &[vk::ImageView; MAX_FRAMES_IN_FLIGHT],
    depth_views: &[vk::ImageView; MAX_FRAMES_IN_FLIGHT],
    color_sampler: vk::Sampler,
    depth_sampler: vk::Sampler,
) {
    for i in 0..MAX_FRAMES_IN_FLIGHT {
        let prev = (i + MAX_FRAMES_IN_FLIGHT - 1) % MAX_FRAMES_IN_FLIGHT;
        let cube_info = [vk::DescriptorImageInfo::default()
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .image_view(cubemap_view)
            .sampler(cubemap_sampler)];
        let color_info = [vk::DescriptorImageInfo::default()
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .image_view(color_views[prev])
            .sampler(color_sampler)];
        let depth_info = [vk::DescriptorImageInfo::default()
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .image_view(depth_views[prev])
            .sampler(depth_sampler)];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(descriptor_sets[i])
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&cube_info),
            vk::WriteDescriptorSet::default()
                .dst_set(descriptor_sets[i])
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&color_info),
            vk::WriteDescriptorSet::default()
                .dst_set(descriptor_sets[i])
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&depth_info),
        ];
        unsafe { device.update_descriptor_sets(&writes, &[]) };
    }
}

fn create_main_render_pass(
    device: &ash::Device,
    color_format: vk::Format,
    depth_format: vk::Format,
    msaa_samples: vk::SampleCountFlags,
    hdr_target: bool,
) -> Result<vk::RenderPass, RendererError> {
    let color_final_layout = if hdr_target {
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
    } else {
        vk::ImageLayout::PRESENT_SRC_KHR
    };
    let use_msaa = msaa_samples != vk::SampleCountFlags::TYPE_1;
    let color_ref = [vk::AttachmentReference::default()
        .attachment(0)
        .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
    let depth_ref = vk::AttachmentReference::default()
        .attachment(1)
        .layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
    let _resolve_ref = [vk::AttachmentReference::default()
        .attachment(2)
        .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];

    let dependencies = [vk::SubpassDependency::default()
        .src_subpass(vk::SUBPASS_EXTERNAL)
        .dst_subpass(0)
        .src_stage_mask(
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS,
        )
        .dst_stage_mask(
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS,
        )
        .dst_access_mask(
            vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
        )];

    if use_msaa {
        let attachments = [
            vk::AttachmentDescription2::default()
                .format(color_format)
                .samples(msaa_samples)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL),
            vk::AttachmentDescription2::default()
                .format(depth_format)
                .samples(msaa_samples)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .final_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
            vk::AttachmentDescription2::default()
                .format(color_format)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::DONT_CARE)
                .store_op(vk::AttachmentStoreOp::STORE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .final_layout(color_final_layout),
            vk::AttachmentDescription2::default()
                .format(depth_format)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::DONT_CARE)
                .store_op(vk::AttachmentStoreOp::STORE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .final_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
        ];
        let color_ref2 = [vk::AttachmentReference2::default()
            .attachment(0)
            .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .aspect_mask(vk::ImageAspectFlags::COLOR)];
        let depth_ref2 = vk::AttachmentReference2::default()
            .attachment(1)
            .layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
            .aspect_mask(vk::ImageAspectFlags::DEPTH);
        let resolve_ref2 = [vk::AttachmentReference2::default()
            .attachment(2)
            .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .aspect_mask(vk::ImageAspectFlags::COLOR)];
        let depth_resolve_ref = vk::AttachmentReference2::default()
            .attachment(3)
            .layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
            .aspect_mask(vk::ImageAspectFlags::DEPTH);
        let mut depth_resolve = vk::SubpassDescriptionDepthStencilResolve::default()
            .depth_resolve_mode(vk::ResolveModeFlags::SAMPLE_ZERO)
            .depth_stencil_resolve_attachment(&depth_resolve_ref);
        let subpasses = [vk::SubpassDescription2::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&color_ref2)
            .depth_stencil_attachment(&depth_ref2)
            .resolve_attachments(&resolve_ref2)
            .push_next(&mut depth_resolve)];
        let dependencies2 = [vk::SubpassDependency2::default()
            .src_subpass(vk::SUBPASS_EXTERNAL)
            .dst_subpass(0)
            .src_stage_mask(
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                    | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS,
            )
            .dst_stage_mask(
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                    | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS,
            )
            .dst_access_mask(
                vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
            )];
        let info = vk::RenderPassCreateInfo2::default()
            .attachments(&attachments)
            .subpasses(&subpasses)
            .dependencies(&dependencies2);
        Ok(unsafe { device.create_render_pass2(&info, None)? })
    } else {
        let attachments = [
            vk::AttachmentDescription::default()
                .format(color_format)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .final_layout(color_final_layout),
            vk::AttachmentDescription::default()
                .format(depth_format)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .final_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
        ];
        let subpasses = [vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&color_ref)
            .depth_stencil_attachment(&depth_ref)];
        let info = vk::RenderPassCreateInfo::default()
            .attachments(&attachments)
            .subpasses(&subpasses)
            .dependencies(&dependencies);
        Ok(unsafe { device.create_render_pass(&info, None)? })
    }
}

fn create_overlay_render_pass(
    device: &ash::Device,
    color_format: vk::Format,
    depth_format: vk::Format,
    msaa_samples: vk::SampleCountFlags,
    hdr_target: bool,
) -> Result<vk::RenderPass, RendererError> {
    let color_layout = if hdr_target {
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
    } else {
        vk::ImageLayout::PRESENT_SRC_KHR
    };
    let use_msaa = msaa_samples != vk::SampleCountFlags::TYPE_1;
    let color_ref = [vk::AttachmentReference::default()
        .attachment(0)
        .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
    let depth_ref = vk::AttachmentReference::default()
        .attachment(1)
        .layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
    let dependencies = [vk::SubpassDependency::default()
        .src_subpass(vk::SUBPASS_EXTERNAL)
        .dst_subpass(0)
        .src_stage_mask(
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                | vk::PipelineStageFlags::TRANSFER,
        )
        .dst_stage_mask(
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS,
        )
        .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE | vk::AccessFlags::TRANSFER_READ)
        .dst_access_mask(
            vk::AccessFlags::COLOR_ATTACHMENT_READ
                | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
        )];

    if use_msaa {
        let attachments = [
            vk::AttachmentDescription2::default()
                .format(color_format)
                .samples(msaa_samples)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL),
            vk::AttachmentDescription2::default()
                .format(depth_format)
                .samples(msaa_samples)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                .final_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
            vk::AttachmentDescription2::default()
                .format(color_format)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::DONT_CARE)
                .store_op(vk::AttachmentStoreOp::STORE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(color_layout)
                .final_layout(color_layout),
            vk::AttachmentDescription2::default()
                .format(depth_format)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::DONT_CARE)
                .store_op(vk::AttachmentStoreOp::STORE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                .final_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
        ];
        let color_ref2 = [vk::AttachmentReference2::default()
            .attachment(0)
            .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .aspect_mask(vk::ImageAspectFlags::COLOR)];
        let depth_ref2 = vk::AttachmentReference2::default()
            .attachment(1)
            .layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
            .aspect_mask(vk::ImageAspectFlags::DEPTH);
        let resolve_ref2 = [vk::AttachmentReference2::default()
            .attachment(2)
            .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .aspect_mask(vk::ImageAspectFlags::COLOR)];
        let depth_resolve_ref = vk::AttachmentReference2::default()
            .attachment(3)
            .layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
            .aspect_mask(vk::ImageAspectFlags::DEPTH);
        let mut depth_resolve = vk::SubpassDescriptionDepthStencilResolve::default()
            .depth_resolve_mode(vk::ResolveModeFlags::SAMPLE_ZERO)
            .depth_stencil_resolve_attachment(&depth_resolve_ref);
        let subpasses = [vk::SubpassDescription2::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&color_ref2)
            .depth_stencil_attachment(&depth_ref2)
            .resolve_attachments(&resolve_ref2)
            .push_next(&mut depth_resolve)];
        let dependencies2 = [vk::SubpassDependency2::default()
            .src_subpass(vk::SUBPASS_EXTERNAL)
            .dst_subpass(0)
            .src_stage_mask(
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                    | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags::TRANSFER,
            )
            .dst_stage_mask(
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                    | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS,
            )
            .src_access_mask(
                vk::AccessFlags::COLOR_ATTACHMENT_WRITE | vk::AccessFlags::TRANSFER_READ,
            )
            .dst_access_mask(
                vk::AccessFlags::COLOR_ATTACHMENT_READ
                    | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
            )];
        let info = vk::RenderPassCreateInfo2::default()
            .attachments(&attachments)
            .subpasses(&subpasses)
            .dependencies(&dependencies2);
        Ok(unsafe { device.create_render_pass2(&info, None)? })
    } else {
        let attachments = [
            vk::AttachmentDescription::default()
                .format(color_format)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(color_layout)
                .final_layout(color_layout),
            vk::AttachmentDescription::default()
                .format(depth_format)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                .final_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
        ];
        let subpasses = [vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&color_ref)
            .depth_stencil_attachment(&depth_ref)];
        let info = vk::RenderPassCreateInfo::default()
            .attachments(&attachments)
            .subpasses(&subpasses)
            .dependencies(&dependencies);
        Ok(unsafe { device.create_render_pass(&info, None)? })
    }
}

fn create_framebuffers(
    device: &ash::Device,
    render_pass: vk::RenderPass,
    swapchain_views: &[vk::ImageView],
    msaa_color_view: Option<vk::ImageView>,
    depth_view: vk::ImageView,
    depth_resolve_view: Option<vk::ImageView>,
    extent: vk::Extent2D,
) -> Result<Vec<vk::Framebuffer>, RendererError> {
    let mut fbs = Vec::with_capacity(swapchain_views.len());
    for &sv in swapchain_views {
        let fb = if let Some(msaa_cv) = msaa_color_view {
            let resolve_view = depth_resolve_view.ok_or_else(|| {
                RendererError::VulkanError(
                    "MSAA framebuffer requires a resolved depth view for SSR".to_string(),
                )
            })?;
            let attachments = [msaa_cv, depth_view, sv, resolve_view];
            let info = vk::FramebufferCreateInfo::default()
                .render_pass(render_pass)
                .attachments(&attachments)
                .width(extent.width)
                .height(extent.height)
                .layers(1);
            unsafe { device.create_framebuffer(&info, None)? }
        } else {
            let attachments = [sv, depth_view];
            let info = vk::FramebufferCreateInfo::default()
                .render_pass(render_pass)
                .attachments(&attachments)
                .width(extent.width)
                .height(extent.height)
                .layers(1);
            unsafe { device.create_framebuffer(&info, None)? }
        };
        fbs.push(fb);
    }
    Ok(fbs)
}

fn create_main_descriptor_set_layout(
    device: &ash::Device,
) -> Result<vk::DescriptorSetLayout, RendererError> {
    let bindings = [
        vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(1)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(2)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
            .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(3)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(4)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(5)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(6)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(LOCAL_SHADOW_BINDING)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(HEIGHT_TEXTURE_BINDING)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
    ];
    let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
    Ok(unsafe { device.create_descriptor_set_layout(&info, None)? })
}

struct CachedShaderModules {
    vert_module: vk::ShaderModule,
    frag_module: vk::ShaderModule,
}

fn create_shader_module(
    device: &ash::Device,
    words: &[u32],
) -> Result<vk::ShaderModule, RendererError> {
    let info = vk::ShaderModuleCreateInfo::default().code(words);
    Ok(unsafe { device.create_shader_module(&info, None)? })
}

#[allow(clippy::too_many_arguments)]
fn create_main_pipeline(
    device: &ash::Device,
    render_pass: vk::RenderPass,
    descriptor_set_layout: vk::DescriptorSetLayout,
    reflection_set_layout: vk::DescriptorSetLayout,
    forward_plus_set_layout: vk::DescriptorSetLayout,
    skin_set_layout: vk::DescriptorSetLayout,
    msaa_samples: vk::SampleCountFlags,
    shader: &Shader,
) -> Result<(vk::PipelineLayout, vk::Pipeline, vk::Pipeline), RendererError> {
    let vert_mod = create_shader_module(device, &shader.vertex_spv)?;
    let frag_mod = match create_shader_module(device, &shader.fragment_spv) {
        Ok(m) => m,
        Err(err) => {
            unsafe { device.destroy_shader_module(vert_mod, None) };
            return Err(err);
        }
    };
    let result = create_main_pipeline_with_modules(
        device,
        render_pass,
        descriptor_set_layout,
        reflection_set_layout,
        forward_plus_set_layout,
        skin_set_layout,
        msaa_samples,
        vert_mod,
        frag_mod,
    );
    unsafe {
        device.destroy_shader_module(frag_mod, None);
        device.destroy_shader_module(vert_mod, None);
    }
    result
}

#[allow(clippy::too_many_arguments)]
fn create_main_pipeline_with_modules(
    device: &ash::Device,
    render_pass: vk::RenderPass,
    descriptor_set_layout: vk::DescriptorSetLayout,
    reflection_set_layout: vk::DescriptorSetLayout,
    forward_plus_set_layout: vk::DescriptorSetLayout,
    skin_set_layout: vk::DescriptorSetLayout,
    msaa_samples: vk::SampleCountFlags,
    vert_mod: vk::ShaderModule,
    frag_mod: vk::ShaderModule,
) -> Result<(vk::PipelineLayout, vk::Pipeline, vk::Pipeline), RendererError> {
    let entry_name = CString::new("main").unwrap();

    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vert_mod)
            .name(&entry_name),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(frag_mod)
            .name(&entry_name),
    ];

    let binding_desc = [
        vk::VertexInputBindingDescription::default()
            .binding(0)
            .stride(std::mem::size_of::<VertexPbr>() as u32)
            .input_rate(vk::VertexInputRate::VERTEX),
        vk::VertexInputBindingDescription::default()
            .binding(1)
            .stride(std::mem::size_of::<InstanceData>() as u32)
            .input_rate(vk::VertexInputRate::INSTANCE),
    ];
    let attr_descs = [
        vk::VertexInputAttributeDescription::default()
            .binding(0)
            .location(0)
            .format(vk::Format::R32G32B32_SFLOAT)
            .offset(0),
        vk::VertexInputAttributeDescription::default()
            .binding(0)
            .location(1)
            .format(vk::Format::R32G32B32_SFLOAT)
            .offset(12),
        vk::VertexInputAttributeDescription::default()
            .binding(0)
            .location(2)
            .format(vk::Format::R32G32_SFLOAT)
            .offset(24),
        vk::VertexInputAttributeDescription::default()
            .binding(0)
            .location(3)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .offset(32),
        vk::VertexInputAttributeDescription::default()
            .binding(1)
            .location(4)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .offset(0),
        vk::VertexInputAttributeDescription::default()
            .binding(1)
            .location(5)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .offset(16),
        vk::VertexInputAttributeDescription::default()
            .binding(1)
            .location(6)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .offset(32),
        vk::VertexInputAttributeDescription::default()
            .binding(1)
            .location(7)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .offset(48),
    ];
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&binding_desc)
        .vertex_attribute_descriptions(&attr_descs);
    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST)
        .primitive_restart_enable(false);

    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic_state =
        vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

    let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .line_width(1.0)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE);

    let multisampling =
        vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(msaa_samples);

    let color_blend_opaque = [vk::PipelineColorBlendAttachmentState::default()
        .color_write_mask(vk::ColorComponentFlags::RGBA)
        .blend_enable(false)];
    let color_blending_opaque =
        vk::PipelineColorBlendStateCreateInfo::default().attachments(&color_blend_opaque);

    let color_blend_alpha = [vk::PipelineColorBlendAttachmentState::default()
        .color_write_mask(vk::ColorComponentFlags::RGBA)
        .blend_enable(true)
        .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
        .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
        .color_blend_op(vk::BlendOp::ADD)
        .src_alpha_blend_factor(vk::BlendFactor::ONE)
        .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
        .alpha_blend_op(vk::BlendOp::ADD)];
    let color_blending_alpha =
        vk::PipelineColorBlendStateCreateInfo::default().attachments(&color_blend_alpha);

    let depth_stencil_opaque = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(true)
        .depth_compare_op(vk::CompareOp::LESS);
    let depth_stencil_alpha = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(false)
        .depth_compare_op(vk::CompareOp::LESS);

    let set_layouts = [
        descriptor_set_layout,
        reflection_set_layout,
        forward_plus_set_layout,
        skin_set_layout,
    ];
    let push_ranges = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)
        .offset(0)
        .size(std::mem::size_of::<PushConstants>() as u32)];
    let layout_info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(&set_layouts)
        .push_constant_ranges(&push_ranges);
    let pipeline_layout = unsafe { device.create_pipeline_layout(&layout_info, None)? };

    let pipeline_infos = [
        vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&input_assembly)
            .viewport_state(&viewport_state)
            .dynamic_state(&dynamic_state)
            .rasterization_state(&rasterizer)
            .multisample_state(&multisampling)
            .color_blend_state(&color_blending_opaque)
            .depth_stencil_state(&depth_stencil_opaque)
            .layout(pipeline_layout)
            .render_pass(render_pass)
            .subpass(0),
        vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&input_assembly)
            .viewport_state(&viewport_state)
            .dynamic_state(&dynamic_state)
            .rasterization_state(&rasterizer)
            .multisample_state(&multisampling)
            .color_blend_state(&color_blending_alpha)
            .depth_stencil_state(&depth_stencil_alpha)
            .layout(pipeline_layout)
            .render_pass(render_pass)
            .subpass(0),
    ];

    let pipelines = unsafe {
        device
            .create_graphics_pipelines(vk::PipelineCache::null(), &pipeline_infos, None)
            .map_err(|(_, e)| RendererError::from(e))?
    };

    Ok((pipeline_layout, pipelines[0], pipelines[1]))
}

fn create_rt_pipelines(
    device: &ash::Device,
    render_pass: vk::RenderPass,
    descriptor_set_layout: vk::DescriptorSetLayout,
    reflection_set_layout: vk::DescriptorSetLayout,
    rt_set_layout: vk::DescriptorSetLayout,
    skin_set_layout: vk::DescriptorSetLayout,
    msaa_samples: vk::SampleCountFlags,
) -> Result<(vk::PipelineLayout, vk::Pipeline, vk::Pipeline), RendererError> {
    let shader = Shader::default_vulkan().map_err(RendererError::ShaderError)?;
    let rt_frag = crate::raytracing::rt_fragment_spv_words()?;
    let vert_mod = create_shader_module(device, &shader.vertex_spv)?;
    let frag_mod = create_shader_module(device, &rt_frag)?;
    let entry_name = CString::new("main").unwrap();

    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vert_mod)
            .name(&entry_name),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(frag_mod)
            .name(&entry_name),
    ];

    let binding_desc = [
        vk::VertexInputBindingDescription::default()
            .binding(0)
            .stride(std::mem::size_of::<VertexPbr>() as u32)
            .input_rate(vk::VertexInputRate::VERTEX),
        vk::VertexInputBindingDescription::default()
            .binding(1)
            .stride(std::mem::size_of::<InstanceData>() as u32)
            .input_rate(vk::VertexInputRate::INSTANCE),
    ];
    let attr_descs = [
        vk::VertexInputAttributeDescription::default()
            .binding(0)
            .location(0)
            .format(vk::Format::R32G32B32_SFLOAT)
            .offset(0),
        vk::VertexInputAttributeDescription::default()
            .binding(0)
            .location(1)
            .format(vk::Format::R32G32B32_SFLOAT)
            .offset(12),
        vk::VertexInputAttributeDescription::default()
            .binding(0)
            .location(2)
            .format(vk::Format::R32G32_SFLOAT)
            .offset(24),
        vk::VertexInputAttributeDescription::default()
            .binding(0)
            .location(3)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .offset(32),
        vk::VertexInputAttributeDescription::default()
            .binding(1)
            .location(4)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .offset(0),
        vk::VertexInputAttributeDescription::default()
            .binding(1)
            .location(5)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .offset(16),
        vk::VertexInputAttributeDescription::default()
            .binding(1)
            .location(6)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .offset(32),
        vk::VertexInputAttributeDescription::default()
            .binding(1)
            .location(7)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .offset(48),
    ];
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&binding_desc)
        .vertex_attribute_descriptions(&attr_descs);
    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST)
        .primitive_restart_enable(false);
    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic_state =
        vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
    let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .line_width(1.0)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE);
    let multisampling =
        vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(msaa_samples);
    let color_blend_opaque = [vk::PipelineColorBlendAttachmentState::default()
        .color_write_mask(vk::ColorComponentFlags::RGBA)
        .blend_enable(false)];
    let color_blending_opaque =
        vk::PipelineColorBlendStateCreateInfo::default().attachments(&color_blend_opaque);
    let color_blend_alpha = [vk::PipelineColorBlendAttachmentState::default()
        .color_write_mask(vk::ColorComponentFlags::RGBA)
        .blend_enable(true)
        .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
        .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
        .color_blend_op(vk::BlendOp::ADD)
        .src_alpha_blend_factor(vk::BlendFactor::ONE)
        .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
        .alpha_blend_op(vk::BlendOp::ADD)];
    let color_blending_alpha =
        vk::PipelineColorBlendStateCreateInfo::default().attachments(&color_blend_alpha);
    let depth_stencil_opaque = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(true)
        .depth_compare_op(vk::CompareOp::LESS);
    let depth_stencil_alpha = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(false)
        .depth_compare_op(vk::CompareOp::LESS);

    let set_layouts = [
        descriptor_set_layout,
        reflection_set_layout,
        rt_set_layout,
        skin_set_layout,
    ];
    let push_ranges = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)
        .offset(0)
        .size(std::mem::size_of::<PushConstants>() as u32)];
    let layout_info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(&set_layouts)
        .push_constant_ranges(&push_ranges);
    let pipeline_layout = unsafe { device.create_pipeline_layout(&layout_info, None)? };

    let pipeline_infos = [
        vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&input_assembly)
            .viewport_state(&viewport_state)
            .dynamic_state(&dynamic_state)
            .rasterization_state(&rasterizer)
            .multisample_state(&multisampling)
            .color_blend_state(&color_blending_opaque)
            .depth_stencil_state(&depth_stencil_opaque)
            .layout(pipeline_layout)
            .render_pass(render_pass)
            .subpass(0),
        vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&input_assembly)
            .viewport_state(&viewport_state)
            .dynamic_state(&dynamic_state)
            .rasterization_state(&rasterizer)
            .multisample_state(&multisampling)
            .color_blend_state(&color_blending_alpha)
            .depth_stencil_state(&depth_stencil_alpha)
            .layout(pipeline_layout)
            .render_pass(render_pass)
            .subpass(0),
    ];
    let pipelines = unsafe {
        device
            .create_graphics_pipelines(vk::PipelineCache::null(), &pipeline_infos, None)
            .map_err(|(_, e)| RendererError::from(e))?
    };
    unsafe {
        device.destroy_shader_module(frag_mod, None);
        device.destroy_shader_module(vert_mod, None);
    }
    Ok((pipeline_layout, pipelines[0], pipelines[1]))
}

fn create_shadow_render_pass(
    device: &ash::Device,
    depth_format: vk::Format,
) -> Result<vk::RenderPass, RendererError> {
    let depth_attachment = [vk::AttachmentDescription::default()
        .format(depth_format)
        .samples(vk::SampleCountFlags::TYPE_1)
        .load_op(vk::AttachmentLoadOp::CLEAR)
        .store_op(vk::AttachmentStoreOp::STORE)
        .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
        .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
        .initial_layout(vk::ImageLayout::UNDEFINED)
        .final_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];

    let depth_ref = vk::AttachmentReference::default()
        .attachment(0)
        .layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
    let subpass = [vk::SubpassDescription::default()
        .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
        .depth_stencil_attachment(&depth_ref)];
    let dependencies = [
        vk::SubpassDependency::default()
            .src_subpass(vk::SUBPASS_EXTERNAL)
            .dst_subpass(0)
            .src_stage_mask(vk::PipelineStageFlags::FRAGMENT_SHADER)
            .dst_stage_mask(vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS)
            .src_access_mask(vk::AccessFlags::SHADER_READ)
            .dst_access_mask(vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE)
            .dependency_flags(vk::DependencyFlags::BY_REGION),
        vk::SubpassDependency::default()
            .src_subpass(0)
            .dst_subpass(vk::SUBPASS_EXTERNAL)
            .src_stage_mask(vk::PipelineStageFlags::LATE_FRAGMENT_TESTS)
            .dst_stage_mask(vk::PipelineStageFlags::FRAGMENT_SHADER)
            .src_access_mask(vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ)
            .dependency_flags(vk::DependencyFlags::BY_REGION),
    ];

    let info = vk::RenderPassCreateInfo::default()
        .attachments(&depth_attachment)
        .subpasses(&subpass)
        .dependencies(&dependencies);
    Ok(unsafe { device.create_render_pass(&info, None)? })
}

fn create_shadow_graphics_pipeline(
    device: &ash::Device,
    shadow_render_pass: vk::RenderPass,
    shadow_ds_layout: vk::DescriptorSetLayout,
    skin_set_layout: vk::DescriptorSetLayout,
    shader: &Shader,
) -> Result<(vk::PipelineLayout, vk::Pipeline), RendererError> {
    let vert_mod = create_shader_module(device, &shader.shadow_vertex_spv)?;
    let entry_name = CString::new("main").unwrap();
    let stages = [vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::VERTEX)
        .module(vert_mod)
        .name(&entry_name)];

    let binding_desc = [
        vk::VertexInputBindingDescription::default()
            .binding(0)
            .stride(std::mem::size_of::<VertexPbr>() as u32)
            .input_rate(vk::VertexInputRate::VERTEX),
        vk::VertexInputBindingDescription::default()
            .binding(1)
            .stride(std::mem::size_of::<InstanceData>() as u32)
            .input_rate(vk::VertexInputRate::INSTANCE),
    ];
    let attr_descs = [
        vk::VertexInputAttributeDescription::default()
            .binding(0)
            .location(0)
            .format(vk::Format::R32G32B32_SFLOAT)
            .offset(0),
        vk::VertexInputAttributeDescription::default()
            .binding(1)
            .location(4)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .offset(0),
        vk::VertexInputAttributeDescription::default()
            .binding(1)
            .location(5)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .offset(16),
        vk::VertexInputAttributeDescription::default()
            .binding(1)
            .location(6)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .offset(32),
        vk::VertexInputAttributeDescription::default()
            .binding(1)
            .location(7)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .offset(48),
    ];
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&binding_desc)
        .vertex_attribute_descriptions(&attr_descs);
    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST)
        .primitive_restart_enable(false);

    let viewports = [vk::Viewport {
        x: 0.0,
        y: 0.0,
        width: SHADOW_MAP_SIZE as f32,
        height: SHADOW_MAP_SIZE as f32,
        min_depth: 0.0,
        max_depth: 1.0,
    }];
    let scissors = [vk::Rect2D {
        offset: vk::Offset2D { x: 0, y: 0 },
        extent: vk::Extent2D {
            width: SHADOW_MAP_SIZE,
            height: SHADOW_MAP_SIZE,
        },
    }];
    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewports(&viewports)
        .scissors(&scissors);
    // Both shadow passes set viewport/scissor per target (cascade 2048², local 1024²).
    let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic_state =
        vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

    let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .line_width(1.0)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .depth_bias_enable(true)
        .depth_bias_constant_factor(1.25)
        .depth_bias_slope_factor(1.75);

    let multisampling = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);

    let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(true)
        .depth_compare_op(vk::CompareOp::LESS_OR_EQUAL);

    let color_blending = vk::PipelineColorBlendStateCreateInfo::default();

    let push_ranges = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)
        .offset(0)
        .size(std::mem::size_of::<PushConstants>() as u32)];
    let pipeline_set_layouts = [shadow_ds_layout, skin_set_layout];
    let layout_info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(&pipeline_set_layouts)
        .push_constant_ranges(&push_ranges);
    let shadow_pipeline_layout = unsafe { device.create_pipeline_layout(&layout_info, None)? };

    let pipeline_info = [vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport_state)
        .rasterization_state(&rasterizer)
        .multisample_state(&multisampling)
        .color_blend_state(&color_blending)
        .depth_stencil_state(&depth_stencil)
        .dynamic_state(&dynamic_state)
        .layout(shadow_pipeline_layout)
        .render_pass(shadow_render_pass)
        .subpass(0)];

    let shadow_pipeline = unsafe {
        device
            .create_graphics_pipelines(vk::PipelineCache::null(), &pipeline_info, None)
            .map_err(|(_, e)| RendererError::from(e))?[0]
    };

    unsafe { device.destroy_shader_module(vert_mod, None) };
    Ok((shadow_pipeline_layout, shadow_pipeline))
}

fn create_shadow_pipeline(
    device: &ash::Device,
    shadow_render_pass: vk::RenderPass,
    descriptor_pool: vk::DescriptorPool,
    skin_set_layout: vk::DescriptorSetLayout,
    frame_ubo_buffers: &[vk::Buffer; MAX_FRAMES_IN_FLIGHT],
    shader: &Shader,
) -> Result<
    (
        vk::DescriptorSetLayout,
        [vk::DescriptorSet; MAX_FRAMES_IN_FLIGHT],
        vk::PipelineLayout,
        vk::Pipeline,
    ),
    RendererError,
> {
    let bindings = [vk::DescriptorSetLayoutBinding::default()
        .binding(2)
        .descriptor_count(1)
        .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
        .stage_flags(vk::ShaderStageFlags::VERTEX)];
    let ds_layout_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
    let shadow_ds_layout = unsafe { device.create_descriptor_set_layout(&ds_layout_info, None)? };

    let ds_layouts = [shadow_ds_layout; MAX_FRAMES_IN_FLIGHT];
    let ds_alloc = vk::DescriptorSetAllocateInfo::default()
        .descriptor_pool(descriptor_pool)
        .set_layouts(&ds_layouts);
    let ds_vec = unsafe { device.allocate_descriptor_sets(&ds_alloc)? };
    let shadow_ds_sets = [ds_vec[0], ds_vec[1]];

    for i in 0..MAX_FRAMES_IN_FLIGHT {
        let ubo_info = [vk::DescriptorBufferInfo::default()
            .buffer(frame_ubo_buffers[i])
            .offset(0)
            .range(std::mem::size_of::<FrameUniforms>() as vk::DeviceSize)];
        let write = [vk::WriteDescriptorSet::default()
            .dst_set(shadow_ds_sets[i])
            .dst_binding(2)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
            .buffer_info(&ubo_info)];
        unsafe { device.update_descriptor_sets(&write, &[]) };
    }

    let (shadow_pipeline_layout, shadow_pipeline) = create_shadow_graphics_pipeline(
        device,
        shadow_render_pass,
        shadow_ds_layout,
        skin_set_layout,
        shader,
    )?;

    Ok((
        shadow_ds_layout,
        shadow_ds_sets,
        shadow_pipeline_layout,
        shadow_pipeline,
    ))
}

fn create_skybox_descriptor_set_layout(
    device: &ash::Device,
) -> Result<vk::DescriptorSetLayout, RendererError> {
    let bindings = [
        vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(2)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
            .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT),
    ];
    let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
    Ok(unsafe { device.create_descriptor_set_layout(&info, None)? })
}

fn create_skybox_pipeline(
    device: &ash::Device,
    render_pass: vk::RenderPass,
    descriptor_set_layout: vk::DescriptorSetLayout,
    msaa_samples: vk::SampleCountFlags,
    shader: &Shader,
) -> Result<(vk::PipelineLayout, vk::Pipeline), RendererError> {
    let vert_mod = create_shader_module(device, &shader.skybox_vertex_spv)?;
    let frag_mod = create_shader_module(device, &shader.skybox_fragment_spv)?;
    let entry_name = CString::new("main").unwrap();

    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vert_mod)
            .name(&entry_name),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(frag_mod)
            .name(&entry_name),
    ];

    let binding_desc = [vk::VertexInputBindingDescription::default()
        .binding(0)
        .stride(std::mem::size_of::<[f32; 3]>() as u32)
        .input_rate(vk::VertexInputRate::VERTEX)];
    let attr_descs = [vk::VertexInputAttributeDescription::default()
        .binding(0)
        .location(0)
        .format(vk::Format::R32G32B32_SFLOAT)
        .offset(0)];
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&binding_desc)
        .vertex_attribute_descriptions(&attr_descs);
    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST)
        .primitive_restart_enable(false);

    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic_state =
        vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

    let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .line_width(1.0)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE);

    let multisampling =
        vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(msaa_samples);

    let color_blend_attachment = [vk::PipelineColorBlendAttachmentState::default()
        .color_write_mask(vk::ColorComponentFlags::RGBA)
        .blend_enable(false)];
    let color_blending =
        vk::PipelineColorBlendStateCreateInfo::default().attachments(&color_blend_attachment);

    // Drawn after opaque meshes at z = w so early-Z rejects occluded background pixels.
    let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(false)
        .depth_compare_op(vk::CompareOp::LESS_OR_EQUAL);

    let set_layouts = [descriptor_set_layout];
    let push_ranges = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)
        .offset(0)
        .size(std::mem::size_of::<SkyboxPushConstants>() as u32)];
    let layout_info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(&set_layouts)
        .push_constant_ranges(&push_ranges);
    let pipeline_layout = unsafe { device.create_pipeline_layout(&layout_info, None)? };

    let pipeline_info = [vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport_state)
        .dynamic_state(&dynamic_state)
        .rasterization_state(&rasterizer)
        .multisample_state(&multisampling)
        .color_blend_state(&color_blending)
        .depth_stencil_state(&depth_stencil)
        .layout(pipeline_layout)
        .render_pass(render_pass)
        .subpass(0)];

    let pipeline = unsafe {
        device
            .create_graphics_pipelines(vk::PipelineCache::null(), &pipeline_info, None)
            .map_err(|(_, e)| RendererError::from(e))?[0]
    };

    unsafe {
        device.destroy_shader_module(frag_mod, None);
        device.destroy_shader_module(vert_mod, None);
    }

    Ok((pipeline_layout, pipeline))
}

fn create_overlay_pipelines(
    device: &ash::Device,
    render_pass: vk::RenderPass,
    msaa_samples: vk::SampleCountFlags,
) -> Result<(vk::PipelineLayout, vk::Pipeline, vk::Pipeline, vk::Pipeline), RendererError> {
    let vert_words = bytes_to_spirv_words(OVERLAY_VERT_SPV)?;
    let frag_words = bytes_to_spirv_words(OVERLAY_FRAG_SPV)?;
    let vert_mod = create_shader_module(device, &vert_words)?;
    let frag_mod = create_shader_module(device, &frag_words)?;
    let entry_name = CString::new("main").unwrap();

    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vert_mod)
            .name(&entry_name),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(frag_mod)
            .name(&entry_name),
    ];

    let binding_desc = [vk::VertexInputBindingDescription::default()
        .binding(0)
        .stride(std::mem::size_of::<OverlayVertex>() as u32)
        .input_rate(vk::VertexInputRate::VERTEX)];
    let attr_descs = [
        vk::VertexInputAttributeDescription::default()
            .binding(0)
            .location(0)
            .format(vk::Format::R32G32B32_SFLOAT)
            .offset(0),
        vk::VertexInputAttributeDescription::default()
            .binding(0)
            .location(1)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .offset(12),
    ];
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&binding_desc)
        .vertex_attribute_descriptions(&attr_descs);
    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic_state =
        vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
    let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .line_width(1.0)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE);
    let multisampling =
        vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(msaa_samples);
    let color_blend_attachment = [vk::PipelineColorBlendAttachmentState::default()
        .color_write_mask(vk::ColorComponentFlags::RGBA)
        .blend_enable(true)
        .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
        .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
        .color_blend_op(vk::BlendOp::ADD)
        .src_alpha_blend_factor(vk::BlendFactor::ONE)
        .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
        .alpha_blend_op(vk::BlendOp::ADD)];
    let color_blending =
        vk::PipelineColorBlendStateCreateInfo::default().attachments(&color_blend_attachment);

    let push_ranges = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::VERTEX)
        .offset(0)
        .size(std::mem::size_of::<OverlayPushConstants>() as u32)];
    let layout_info = vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push_ranges);
    let pipeline_layout = unsafe { device.create_pipeline_layout(&layout_info, None)? };

    let line_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::LINE_LIST)
        .primitive_restart_enable(false);
    let tri_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST)
        .primitive_restart_enable(false);
    let depth_tested = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(false)
        .depth_compare_op(vk::CompareOp::LESS_OR_EQUAL);
    let xray = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(false)
        .depth_write_enable(false);

    let infos = [
        vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&line_assembly)
            .viewport_state(&viewport_state)
            .dynamic_state(&dynamic_state)
            .rasterization_state(&rasterizer)
            .multisample_state(&multisampling)
            .color_blend_state(&color_blending)
            .depth_stencil_state(&depth_tested)
            .layout(pipeline_layout)
            .render_pass(render_pass)
            .subpass(0),
        vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&line_assembly)
            .viewport_state(&viewport_state)
            .dynamic_state(&dynamic_state)
            .rasterization_state(&rasterizer)
            .multisample_state(&multisampling)
            .color_blend_state(&color_blending)
            .depth_stencil_state(&xray)
            .layout(pipeline_layout)
            .render_pass(render_pass)
            .subpass(0),
        vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&tri_assembly)
            .viewport_state(&viewport_state)
            .dynamic_state(&dynamic_state)
            .rasterization_state(&rasterizer)
            .multisample_state(&multisampling)
            .color_blend_state(&color_blending)
            .depth_stencil_state(&xray)
            .layout(pipeline_layout)
            .render_pass(render_pass)
            .subpass(0),
    ];

    let pipelines = unsafe {
        device
            .create_graphics_pipelines(vk::PipelineCache::null(), &infos, None)
            .map_err(|(_, e)| RendererError::from(e))?
    };

    unsafe {
        device.destroy_shader_module(frag_mod, None);
        device.destroy_shader_module(vert_mod, None);
    }

    Ok((pipeline_layout, pipelines[0], pipelines[1], pipelines[2]))
}

fn bytes_to_spirv_words(bytes: &[u8]) -> Result<Vec<u32>, RendererError> {
    if bytes.is_empty() || bytes.len() % 4 != 0 {
        return Err(RendererError::VulkanError(
            "embedded overlay SPIR-V byte length invalid".to_string(),
        ));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn try_load_skybox_dir(dir: &Path) -> Option<(u32, Vec<u8>)> {
    if !dir.is_dir() {
        return None;
    }
    const FACE_SETS: [[&str; 6]; 3] = [
        ["px", "nx", "py", "ny", "pz", "nz"],
        ["right", "left", "top", "bottom", "front", "back"],
        ["posx", "negx", "posy", "negy", "posz", "negz"],
    ];
    const EXTS: [&str; 5] = ["png", "jpg", "jpeg", "tga", "bmp"];

    for names in FACE_SETS {
        let mut paths: [Option<std::path::PathBuf>; 6] = Default::default();
        for (i, stem) in names.iter().enumerate() {
            for ext in EXTS {
                let candidate = dir.join(format!("{}.{}", stem, ext));
                if candidate.is_file() {
                    paths[i] = Some(candidate);
                    break;
                }
            }
        }
        if paths.iter().any(|p| p.is_none()) {
            continue;
        }
        let mut target_size: Option<u32> = None;
        let mut packed = Vec::new();
        let mut ok = true;
        for path in paths.into_iter().flatten() {
            let Ok(raw) = fs::read(&path) else {
                ok = false;
                break;
            };
            let decoded = decode_image_bytes(&path.to_string_lossy(), &raw);
            let Ok(img) = decoded else {
                ok = false;
                break;
            };
            let rgba = img.to_rgba8();
            let (w, h) = rgba.dimensions();
            let size = *target_size.get_or_insert_with(|| w.max(h).max(1));
            if w != size || h != size {
                let resized = image::imageops::resize(
                    &rgba,
                    size,
                    size,
                    image::imageops::FilterType::Triangle,
                );
                packed.extend_from_slice(resized.as_raw());
            } else {
                packed.extend_from_slice(rgba.as_raw());
            }
        }
        if ok {
            if let Some(size) = target_size {
                return Some((size, packed));
            }
        }
    }
    None
}


#[allow(clippy::too_many_arguments)]
fn create_and_upload_cubemap_image(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    device: &ash::Device,
    command_pool: vk::CommandPool,
    graphics_queue: vk::Queue,
    size: u32,
    packed_faces_rgba: &[u8],
) -> Result<(vk::Image, vk::DeviceMemory, vk::ImageView), RendererError> {
    // Roughness-filtered mip chain (B-090): the base level holds the raw faces
    // and every subsequent level is a progressively wider linear-space blur, so
    // `textureLod(env, R, roughness * maxLod)` approximates prefiltered IBL.
    let face_bytes = (size as usize) * (size as usize) * 4 * 6;
    let base: Vec<u8> = if packed_faces_rgba.len() == face_bytes {
        packed_faces_rgba.to_vec()
    } else {
        // Tolerate truncated/oversized face blocks so the upload stays well-formed.
        let mut padded = vec![0u8; face_bytes];
        let n = padded.len().min(packed_faces_rgba.len());
        padded[..n].copy_from_slice(&packed_faces_rgba[..n]);
        padded
    };
    let mip_levels = ibl_mip_count(size);
    let chain = build_ibl_mip_chain(size, &base, mip_levels);
    let mut packed = Vec::with_capacity(face_bytes * 4 / 3);
    let mut level_offsets = Vec::with_capacity(chain.len());
    for level in &chain {
        level_offsets.push(packed.len() as vk::DeviceSize);
        packed.extend_from_slice(level);
    }

    let image_size = packed.len() as vk::DeviceSize;
    let (staging_buf, staging_mem) = create_buffer(
        instance,
        physical_device,
        device,
        image_size,
        vk::BufferUsageFlags::TRANSFER_SRC,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )?;
    unsafe {
        let ptr =
            device.map_memory(staging_mem, 0, image_size, vk::MemoryMapFlags::empty())? as *mut u8;
        std::ptr::copy_nonoverlapping(packed.as_ptr(), ptr, packed.len());
        device.unmap_memory(staging_mem);
    }

    let format = vk::Format::R8G8B8A8_SRGB;
    let image_info = vk::ImageCreateInfo::default()
        .flags(vk::ImageCreateFlags::CUBE_COMPATIBLE)
        .image_type(vk::ImageType::TYPE_2D)
        .extent(vk::Extent3D {
            width: size,
            height: size,
            depth: 1,
        })
        .mip_levels(mip_levels)
        .array_layers(6)
        .format(format)
        .tiling(vk::ImageTiling::OPTIMAL)
        .initial_layout(vk::ImageLayout::UNDEFINED)
        .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED)
        .samples(vk::SampleCountFlags::TYPE_1)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    let image = unsafe { device.create_image(&image_info, None)? };
    let req = unsafe { device.get_image_memory_requirements(image) };
    let mem_type = find_memory_type(
        instance,
        physical_device,
        req.memory_type_bits,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    let alloc = vk::MemoryAllocateInfo::default()
        .allocation_size(req.size)
        .memory_type_index(mem_type);
    let memory = unsafe { device.allocate_memory(&alloc, None)? };
    unsafe { device.bind_image_memory(image, memory, 0)? };

    let cmd = begin_single_time_commands(device, command_pool)?;
    let range = vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: mip_levels,
        base_array_layer: 0,
        layer_count: 6,
    };
    let to_dst = vk::ImageMemoryBarrier::default()
        .old_layout(vk::ImageLayout::UNDEFINED)
        .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(range)
        .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE);
    unsafe {
        device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[to_dst],
        );
    }

    let mut regions = Vec::with_capacity(chain.len());
    for (level, level_bytes) in chain.iter().enumerate() {
        let level_dim = ibl_mip_dim(size, level as u32);
        debug_assert_eq!(
            level_bytes.len(),
            (level_dim * level_dim * 4 * 6) as usize,
            "IBL mip level {level} has an unexpected byte length"
        );
        regions.push(
            vk::BufferImageCopy::default()
                .buffer_offset(level_offsets[level])
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: level as u32,
                    base_array_layer: 0,
                    layer_count: 6,
                })
                .image_extent(vk::Extent3D {
                    width: level_dim,
                    height: level_dim,
                    depth: 1,
                }),
        );
    }
    unsafe {
        device.cmd_copy_buffer_to_image(
            cmd,
            staging_buf,
            image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &regions,
        );
    }

    let to_shader = vk::ImageMemoryBarrier::default()
        .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
        .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(range)
        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
        .dst_access_mask(vk::AccessFlags::SHADER_READ);
    unsafe {
        device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::FRAGMENT_SHADER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[to_shader],
        );
    }
    end_single_time_commands(device, command_pool, graphics_queue, cmd)?;

    unsafe {
        device.destroy_buffer(staging_buf, None);
        device.free_memory(staging_mem, None);
    }

    let view_info = vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(vk::ImageViewType::CUBE)
        .format(format)
        .subresource_range(range);
    let view = unsafe { device.create_image_view(&view_info, None)? };

    Ok((image, memory, view))
}

fn update_skybox_descriptor_sets(
    device: &ash::Device,
    descriptor_sets: &[vk::DescriptorSet; MAX_FRAMES_IN_FLIGHT],
    view: vk::ImageView,
    sampler: vk::Sampler,
    frame_ubo_buffers: &[vk::Buffer; MAX_FRAMES_IN_FLIGHT],
) {
    let cube_info = [vk::DescriptorImageInfo::default()
        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .image_view(view)
        .sampler(sampler)];
    for i in 0..MAX_FRAMES_IN_FLIGHT {
        let ubo_info = [vk::DescriptorBufferInfo::default()
            .buffer(frame_ubo_buffers[i])
            .offset(0)
            .range(std::mem::size_of::<FrameUniforms>() as vk::DeviceSize)];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(descriptor_sets[i])
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&cube_info),
            vk::WriteDescriptorSet::default()
                .dst_set(descriptor_sets[i])
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .buffer_info(&ubo_info),
        ];
        unsafe { device.update_descriptor_sets(&writes, &[]) };
    }
}

#[allow(clippy::too_many_arguments)]
fn upload_cubemap_rgba(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    device: &ash::Device,
    command_pool: vk::CommandPool,
    graphics_queue: vk::Queue,
    descriptor_pool: vk::DescriptorPool,
    descriptor_set_layout: vk::DescriptorSetLayout,
    frame_ubo_buffers: &[vk::Buffer; MAX_FRAMES_IN_FLIGHT],
    size: u32,
    packed_faces_rgba: &[u8],
) -> Result<VulkanCubemap, RendererError> {
    let (image, memory, view) = create_and_upload_cubemap_image(
        instance,
        physical_device,
        device,
        command_pool,
        graphics_queue,
        size,
        packed_faces_rgba,
    )?;

    let sampler_info = vk::SamplerCreateInfo::default()
        .mag_filter(vk::Filter::LINEAR)
        .min_filter(vk::Filter::LINEAR)
        .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
        .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .min_lod(0.0)
        // Expose the prefiltered IBL chain (B-090) to roughness-based lookups.
        .max_lod((ibl_mip_count(size) - 1) as f32)
        .anisotropy_enable(false)
        .max_anisotropy(1.0);
    let sampler = unsafe { device.create_sampler(&sampler_info, None)? };

    let ds_layouts = [descriptor_set_layout; MAX_FRAMES_IN_FLIGHT];
    let ds_alloc = vk::DescriptorSetAllocateInfo::default()
        .descriptor_pool(descriptor_pool)
        .set_layouts(&ds_layouts);
    let ds_vec = unsafe { device.allocate_descriptor_sets(&ds_alloc)? };
    let descriptor_sets = [ds_vec[0], ds_vec[1]];

    update_skybox_descriptor_sets(device, &descriptor_sets, view, sampler, frame_ubo_buffers);

    Ok(VulkanCubemap {
        image,
        memory,
        view,
        sampler,
        descriptor_sets,
        mip_levels: ibl_mip_count(size),
    })
}

#[derive(Clone)]
pub(crate) struct DecodedRgba {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) pixels: Vec<u8>,
}

fn decode_scene_images_parallel(images: &[crate::common::ImageBlob]) -> Vec<Option<DecodedRgba>> {
    if images.is_empty() {
        return Vec::new();
    }
    let decode_one = |blob: &crate::common::ImageBlob| -> Option<DecodedRgba> {
        let decoded = decode_image_blob(blob);
        match decoded {
            Ok(img) => {
                let rgba = img.to_rgba8();
                let (width, height) = rgba.dimensions();
                let pixels = rgba.into_raw();
                if width == 0 || height == 0 || pixels.is_empty() {
                    eprintln!(
                        "Warning: skipping degenerate {}x{} texture '{}'",
                        width, height, blob.name
                    );
                    return None;
                }
                Some(DecodedRgba {
                    width,
                    height,
                    pixels,
                })
            }
            Err(e) => {
                eprintln!(
                    "Warning: skipping unreadable texture '{}': {}",
                    blob.name, e
                );
                None
            }
        }
    };

    if images.len() == 1 {
        return vec![decode_one(&images[0])];
    }

    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(images.len())
        .max(1);
    let next_idx = AtomicUsize::new(0);
    let mut results: Vec<Option<DecodedRgba>> = (0..images.len()).map(|_| None).collect();

    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(workers);
        for _ in 0..workers {
            handles.push(s.spawn(|| {
                let mut local = Vec::new();
                loop {
                    let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                    if idx >= images.len() {
                        break;
                    }
                    local.push((idx, decode_one(&images[idx])));
                }
                local
            }));
        }
        for h in handles {
            if let Ok(local) = h.join() {
                for (idx, item) in local {
                    results[idx] = item;
                }
            }
        }
    });

    results
}

/// Binding of the local shadow cube-array sampler in the lit descriptor set
/// (set 0). Bindings 0..6 are already allocated; this is the next free slot.
pub(crate) const LOCAL_SHADOW_BINDING: u32 = 7;
pub(crate) const HEIGHT_TEXTURE_BINDING: u32 = 8;

#[allow(clippy::too_many_arguments)]
fn write_pbr_descriptor_sets(
    device: &ash::Device,
    descriptor_sets: &[vk::DescriptorSet; MAX_FRAMES_IN_FLIGHT],
    shared_sampler: vk::Sampler,
    shadow_view: vk::ImageView,
    shadow_sampler: vk::Sampler,
    albedo_view: vk::ImageView,
    normal_view: vk::ImageView,
    roughness_view: vk::ImageView,
    metallic_view: vk::ImageView,
    height_view: vk::ImageView,
    frame_ubo_buffers: &[vk::Buffer; MAX_FRAMES_IN_FLIGHT],
    material_ubo: vk::Buffer,
    local_shadow_view: vk::ImageView,
    local_shadow_sampler: vk::Sampler,
) {
    let albedo_info = [vk::DescriptorImageInfo::default()
        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .image_view(albedo_view)
        .sampler(shared_sampler)];
    let shadow_info = [vk::DescriptorImageInfo::default()
        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .image_view(shadow_view)
        .sampler(shadow_sampler)];
    let normal_info = [vk::DescriptorImageInfo::default()
        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .image_view(normal_view)
        .sampler(shared_sampler)];
    let rough_info = [vk::DescriptorImageInfo::default()
        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .image_view(roughness_view)
        .sampler(shared_sampler)];
    let metal_info = [vk::DescriptorImageInfo::default()
        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .image_view(metallic_view)
        .sampler(shared_sampler)];
    let height_info = [vk::DescriptorImageInfo::default()
        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .image_view(height_view)
        .sampler(shared_sampler)];
    let mat_ubo_info = [vk::DescriptorBufferInfo::default()
        .buffer(material_ubo)
        .offset(0)
        .range(std::mem::size_of::<MaterialUniforms>() as vk::DeviceSize)];
    let local_shadow_info = [vk::DescriptorImageInfo::default()
        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .image_view(local_shadow_view)
        .sampler(local_shadow_sampler)];

    for i in 0..MAX_FRAMES_IN_FLIGHT {
        let ubo_info = [vk::DescriptorBufferInfo::default()
            .buffer(frame_ubo_buffers[i])
            .offset(0)
            .range(std::mem::size_of::<FrameUniforms>() as vk::DeviceSize)];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(descriptor_sets[i])
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&albedo_info),
            vk::WriteDescriptorSet::default()
                .dst_set(descriptor_sets[i])
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&shadow_info),
            vk::WriteDescriptorSet::default()
                .dst_set(descriptor_sets[i])
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .buffer_info(&ubo_info),
            vk::WriteDescriptorSet::default()
                .dst_set(descriptor_sets[i])
                .dst_binding(3)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&normal_info),
            vk::WriteDescriptorSet::default()
                .dst_set(descriptor_sets[i])
                .dst_binding(4)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&rough_info),
            vk::WriteDescriptorSet::default()
                .dst_set(descriptor_sets[i])
                .dst_binding(5)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&metal_info),
            vk::WriteDescriptorSet::default()
                .dst_set(descriptor_sets[i])
                .dst_binding(6)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .buffer_info(&mat_ubo_info),
            vk::WriteDescriptorSet::default()
                .dst_set(descriptor_sets[i])
                .dst_binding(LOCAL_SHADOW_BINDING)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&local_shadow_info),
            vk::WriteDescriptorSet::default()
                .dst_set(descriptor_sets[i])
                .dst_binding(HEIGHT_TEXTURE_BINDING)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&height_info),
        ];
        unsafe { device.update_descriptor_sets(&writes, &[]) };
    }
}

fn upload_raw_texture_images(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    device: &ash::Device,
    command_pool: vk::CommandPool,
    graphics_queue: vk::Queue,
    inputs: &[DecodedRgba],
) -> Result<Vec<(vk::Image, vk::DeviceMemory, vk::ImageView)>, RendererError> {
    let format = vk::Format::R8G8B8A8_UNORM;
    let mut out = Vec::with_capacity(inputs.len());
    for tex in inputs {
        let image_size = tex.pixels.len() as vk::DeviceSize;
        let (staging_buf, staging_mem) = create_buffer(
            instance,
            physical_device,
            device,
            image_size,
            vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        unsafe {
            let ptr = device.map_memory(staging_mem, 0, image_size, vk::MemoryMapFlags::empty())?
                as *mut u8;
            std::ptr::copy_nonoverlapping(tex.pixels.as_ptr(), ptr, tex.pixels.len());
            device.unmap_memory(staging_mem);
        }
        let img_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .extent(vk::Extent3D {
                width: tex.width,
                height: tex.height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .format(format)
            .tiling(vk::ImageTiling::OPTIMAL)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .samples(vk::SampleCountFlags::TYPE_1);
        let image = unsafe { device.create_image(&img_info, None)? };
        let req = unsafe { device.get_image_memory_requirements(image) };
        let mem_type = find_memory_type(
            instance,
            physical_device,
            req.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type);
        let memory = unsafe { device.allocate_memory(&alloc, None)? };
        unsafe { device.bind_image_memory(image, memory, 0)? };

        let cmd = begin_single_time_commands(device, command_pool)?;
        record_texture_upload_and_mips(device, cmd, staging_buf, image, tex.width, tex.height, 1);
        end_single_time_commands(device, command_pool, graphics_queue, cmd)?;
        unsafe {
            device.destroy_buffer(staging_buf, None);
            device.free_memory(staging_mem, None);
        }
        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        let view = unsafe { device.create_image_view(&view_info, None)? };
        out.push((image, memory, view));
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn upload_rgba_textures_batch(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    device: &ash::Device,
    command_pool: vk::CommandPool,
    graphics_queue: vk::Queue,
    descriptor_pool: vk::DescriptorPool,
    descriptor_set_layout: vk::DescriptorSetLayout,
    shared_sampler: vk::Sampler,
    shadow_view: vk::ImageView,
    shadow_sampler: vk::Sampler,
    default_normal_view: vk::ImageView,
    default_material_ubo: vk::Buffer,
    frame_ubo_buffers: &[vk::Buffer; MAX_FRAMES_IN_FLIGHT],
    local_shadow_view: vk::ImageView,
    local_shadow_sampler: vk::Sampler,
    inputs: &[DecodedRgba],
    color_spaces: &[TextureColorSpace],
) -> Result<Vec<VulkanTexture>, RendererError> {
    if inputs.is_empty() {
        return Ok(Vec::new());
    }
    debug_assert_eq!(inputs.len(), color_spaces.len());

    let srgb_props = unsafe {
        instance.get_physical_device_format_properties(physical_device, vk::Format::R8G8B8A8_SRGB)
    };
    let srgb_linear_blit = srgb_props
        .optimal_tiling_features
        .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR);
    let unorm_props = unsafe {
        instance.get_physical_device_format_properties(physical_device, vk::Format::R8G8B8A8_UNORM)
    };
    let unorm_linear_blit = unorm_props
        .optimal_tiling_features
        .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR);

    struct PendingTexture {
        width: u32,
        height: u32,
        mip_levels: u32,
        format: vk::Format,
        staging_buf: vk::Buffer,
        staging_mem: vk::DeviceMemory,
        image: vk::Image,
        memory: vk::DeviceMemory,
    }

    let mut pending = Vec::with_capacity(inputs.len());
    for (tex, &cs) in inputs.iter().zip(color_spaces.iter()) {
        let format = cs.vk_format();
        let supports_linear_blit = match cs {
            TextureColorSpace::Srgb => srgb_linear_blit,
            TextureColorSpace::Linear => unorm_linear_blit,
        };
        let image_size = tex.pixels.len() as vk::DeviceSize;
        let (staging_buf, staging_mem) = create_buffer(
            instance,
            physical_device,
            device,
            image_size,
            vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        unsafe {
            let ptr = device.map_memory(staging_mem, 0, image_size, vk::MemoryMapFlags::empty())?
                as *mut u8;
            std::ptr::copy_nonoverlapping(tex.pixels.as_ptr(), ptr, tex.pixels.len());
            device.unmap_memory(staging_mem);
        }

        let mip_levels = if supports_linear_blit {
            ((tex.width.max(tex.height).max(1) as f32).log2().floor() as u32 + 1).max(1)
        } else {
            1
        };

        let image_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .extent(vk::Extent3D {
                width: tex.width,
                height: tex.height,
                depth: 1,
            })
            .mip_levels(mip_levels)
            .array_layers(1)
            .format(format)
            .tiling(vk::ImageTiling::OPTIMAL)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .usage(
                vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::TRANSFER_DST
                    | vk::ImageUsageFlags::SAMPLED,
            )
            .samples(vk::SampleCountFlags::TYPE_1)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let image = unsafe { device.create_image(&image_info, None)? };
        let req = unsafe { device.get_image_memory_requirements(image) };
        let mem_type = find_memory_type(
            instance,
            physical_device,
            req.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type);
        let memory = unsafe { device.allocate_memory(&alloc, None)? };
        unsafe { device.bind_image_memory(image, memory, 0)? };

        pending.push(PendingTexture {
            width: tex.width,
            height: tex.height,
            mip_levels,
            format,
            staging_buf,
            staging_mem,
            image,
            memory,
        });
    }

    let cmd = begin_single_time_commands(device, command_pool)?;
    for p in &pending {
        record_texture_upload_and_mips(
            device,
            cmd,
            p.staging_buf,
            p.image,
            p.width,
            p.height,
            p.mip_levels,
        );
    }
    end_single_time_commands(device, command_pool, graphics_queue, cmd)?;

    let mut out = Vec::with_capacity(pending.len());
    let ds_layouts = [descriptor_set_layout; MAX_FRAMES_IN_FLIGHT];

    for p in pending {
        unsafe {
            device.destroy_buffer(p.staging_buf, None);
            device.free_memory(p.staging_mem, None);
        }

        let view_info = vk::ImageViewCreateInfo::default()
            .image(p.image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(p.format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: p.mip_levels,
                base_array_layer: 0,
                layer_count: 1,
            });
        let view = unsafe { device.create_image_view(&view_info, None)? };

        let ds_alloc = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(descriptor_pool)
            .set_layouts(&ds_layouts);
        let ds_vec = unsafe { device.allocate_descriptor_sets(&ds_alloc)? };
        let descriptor_sets = [ds_vec[0], ds_vec[1]];

        write_pbr_descriptor_sets(
            device,
            &descriptor_sets,
            shared_sampler,
            shadow_view,
            shadow_sampler,
            view,
            default_normal_view,
            view,
            view,
            view,
            frame_ubo_buffers,
            default_material_ubo,
            local_shadow_view,
            local_shadow_sampler,
        );

        out.push(VulkanTexture {
            image: p.image,
            memory: p.memory,
            view,
            descriptor_sets,
        });
    }

    Ok(out)
}

fn record_texture_upload_and_mips(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    staging_buffer: vk::Buffer,
    image: vk::Image,
    width: u32,
    height: u32,
    mip_levels: u32,
) {
    let to_dst = vk::ImageMemoryBarrier::default()
        .old_layout(vk::ImageLayout::UNDEFINED)
        .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: mip_levels,
            base_array_layer: 0,
            layer_count: 1,
        })
        .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE);

    unsafe {
        device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[to_dst],
        );
    }

    let region = vk::BufferImageCopy::default()
        .image_subresource(vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        })
        .image_extent(vk::Extent3D {
            width,
            height,
            depth: 1,
        });
    unsafe {
        device.cmd_copy_buffer_to_image(
            cmd,
            staging_buffer,
            image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[region],
        );
    }

    let mut mip_w = width as i32;
    let mut mip_h = height as i32;
    for level in 1..mip_levels {
        let to_src = vk::ImageMemoryBarrier::default()
            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: level - 1,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            })
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ);

        unsafe {
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_src],
            );
        }

        let next_w = (mip_w / 2).max(1);
        let next_h = (mip_h / 2).max(1);
        let blit = vk::ImageBlit::default()
            .src_offsets([
                vk::Offset3D { x: 0, y: 0, z: 0 },
                vk::Offset3D {
                    x: mip_w,
                    y: mip_h,
                    z: 1,
                },
            ])
            .src_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: level - 1,
                base_array_layer: 0,
                layer_count: 1,
            })
            .dst_offsets([
                vk::Offset3D { x: 0, y: 0, z: 0 },
                vk::Offset3D {
                    x: next_w,
                    y: next_h,
                    z: 1,
                },
            ])
            .dst_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: level,
                base_array_layer: 0,
                layer_count: 1,
            });

        unsafe {
            device.cmd_blit_image(
                cmd,
                image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[blit],
                vk::Filter::LINEAR,
            );
        }

        let to_shader = vk::ImageMemoryBarrier::default()
            .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: level - 1,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            })
            .src_access_mask(vk::AccessFlags::TRANSFER_READ)
            .dst_access_mask(vk::AccessFlags::SHADER_READ);

        unsafe {
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_shader],
            );
        }

        mip_w = next_w;
        mip_h = next_h;
    }

    let last_to_shader = vk::ImageMemoryBarrier::default()
        .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
        .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: mip_levels - 1,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        })
        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
        .dst_access_mask(vk::AccessFlags::SHADER_READ);

    unsafe {
        device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::FRAGMENT_SHADER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[last_to_shader],
        );
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use glam::Mat3;
    use crate::common::{Material, Vertex8f32};

    #[test]
    fn test_push_constants_within_vulkan_128_byte_guarantee() {
        assert_eq!(std::mem::size_of::<PushConstants>(), 128);
        let non_uniform = Mat4::from_scale(Vec3::new(2.0, 4.0, 0.5));
        let cols = compute_normal_matrix_cols(non_uniform);
        assert!((cols[0][0] - 0.5).abs() < 1e-6);
        assert!((cols[1][1] - 0.25).abs() < 1e-6);
        assert!((cols[2][2] - 2.0).abs() < 1e-6);
        assert_ne!(
            hash_spirv_words(&[0x0723_0203, 1, 2, 3]),
            hash_spirv_words(&[0x0723_0203, 1, 2, 4])
        );
    }

    #[test]
    fn test_gpu_skin_influence_layout_and_packing() {
        use crate::common::{skin_vertex, VertexSkinInfluence, MAX_SKIN_JOINTS};

        assert_eq!(std::mem::size_of::<GpuSkinInfluence>(), 32);
        assert_eq!(std::mem::align_of::<GpuSkinInfluence>(), 4);

        let src = [
            VertexSkinInfluence {
                joints: [0, 2, 1, 3],
                weights: [0.5, 0.25, 0.25, 0.0],
            },
            VertexSkinInfluence::default(),
        ];
        let packed = pack_skin_influences(&src);
        assert_eq!(packed.len(), 2);
        assert_eq!(packed[0].joints, [0, 2, 1, 3]);
        assert_eq!(packed[0].weights, [0.5, 0.25, 0.25, 0.0]);
        assert_eq!(packed[1].joints, [0, 0, 0, 0]);
        assert_eq!(packed[1].weights, [1.0, 0.0, 0.0, 0.0]);

        // Empty palette produces one identity-padded MAX_SKIN_JOINTS block.
        let (empty_pal, empty_counts) = pack_skin_palettes(&[]);
        assert_eq!(empty_pal.len(), MAX_SKIN_JOINTS);
        assert!(empty_counts.is_empty());
        assert_eq!(empty_pal[0], Mat4::IDENTITY.to_cols_array_2d());
        assert_eq!(empty_pal[MAX_SKIN_JOINTS - 1], Mat4::IDENTITY.to_cols_array_2d());

        // Non-empty palette packs matrices and pads trailing entries with identity.
        let j0 = Mat4::from_translation(Vec3::new(1.0, 2.0, 3.0));
        let j1 = Mat4::from_rotation_z(std::f32::consts::FRAC_PI_2);
        let (pal, counts) = pack_skin_palettes(&[vec![j0, j1]]);
        assert_eq!(counts, vec![2]);
        assert_eq!(pal.len(), MAX_SKIN_JOINTS);
        assert_eq!(pal[0], j0.to_cols_array_2d());
        assert_eq!(pal[1], j1.to_cols_array_2d());
        assert_eq!(pal[2], Mat4::IDENTITY.to_cols_array_2d());

        // Packed layout agrees identically with CPU reference skinning math.
        let palette = [j0, j1];
        let (ref_pos, ref_norm) = skin_vertex(
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            src[0].joints,
            src[0].weights,
            &palette,
        );
        let mut blended = Mat4::ZERO;
        let mut wsum = 0.0f32;
        for i in 0..4 {
            let w = packed[0].weights[i];
            let j = packed[0].joints[i] as usize;
            if w > 0.0 && j < counts[0] as usize {
                blended += Mat4::from_cols_array_2d(&pal[j]) * w;
                wsum += w;
            }
        }
        let skin_mat = blended * (1.0 / wsum);
        let gpu_pos = (skin_mat * glam::Vec4::new(0.0, 1.0, 0.0, 1.0)).truncate();
        let gpu_norm = (Mat3::from_mat4(skin_mat) * Vec3::new(1.0, 0.0, 0.0)).normalize();
        assert!((gpu_pos - Vec3::from(ref_pos)).length() < 1e-5);
        assert!((gpu_norm - Vec3::from(ref_norm)).length() < 1e-5);
    }

    #[test]
    fn test_encode_skin_push_cols_fallback_and_offsets() {
        let base = compute_normal_matrix_cols(Mat4::IDENTITY);
        let unskinned = encode_skin_push_cols(base, None);
        assert_eq!(unskinned[0][3], 0.0);
        assert_eq!(unskinned[1][3], 0.0);
        assert_eq!(unskinned[2][3], 0.0);

        // Shared buffer mesh starting at vertex 1234 with influences at offset 500.
        let shared = encode_skin_push_cols(base, Some((128, 500, 1234, 24)));
        assert_eq!(shared[0][3], 129.0);
        assert_eq!(shared[1][3], -734.0);
        assert_eq!(shared[2][3], 24.0);
        // Simulate shader index math for local vertex 7:
        let gl_vertex_index = 1234i32 + 7;
        assert_eq!(shared[1][3] as i32 + gl_vertex_index, 507);
        // Normal xyz columns remain untouched.
        assert_eq!(shared[0][0], 1.0);
        assert_eq!(shared[1][1], 1.0);
        assert_eq!(shared[2][2], 1.0);
    }

    #[test]
    fn test_classify_swapchain_extent() {
        let ext = vk::Extent2D {
            width: 1280,
            height: 720,
        };
        assert_eq!(
            classify_swapchain_extent(false, ext, 0, 720),
            SwapchainExtentAction::SkipZero
        );
        assert_eq!(
            classify_swapchain_extent(true, ext, 1280, 0),
            SwapchainExtentAction::SkipZero
        );
        assert_eq!(
            classify_swapchain_extent(false, ext, 0, 0),
            SwapchainExtentAction::SkipZero
        );
        assert_eq!(
            classify_swapchain_extent(false, ext, 1280, 720),
            SwapchainExtentAction::Keep
        );
        assert_eq!(
            classify_swapchain_extent(true, ext, 1280, 720),
            SwapchainExtentAction::Recreate(1280, 720)
        );
        assert_eq!(
            classify_swapchain_extent(false, ext, 800, 600),
            SwapchainExtentAction::Recreate(800, 600)
        );
    }

    #[test]
    fn test_slot_table_generations_and_mesh_index_validation() {
        let mut slots = SlotTable::new(2);
        assert_eq!(slots.alive_count(), 2);
        assert_eq!(slots.validate(0, 0), Some(0));
        assert_eq!(slots.validate(0, 1), None);

        assert_eq!(slots.free_slot(0, 0), Some(0));
        assert_eq!(slots.alive_count(), 1);
        assert_eq!(slots.validate(0, 0), None);
        assert_eq!(slots.free_slot(0, 0), None);

        let (idx, gen, reused) = slots.alloc();
        assert!(reused);
        assert_eq!(idx, 0);
        assert_eq!(gen, 1);
        assert_eq!(slots.validate(0, 1), Some(0));
        assert_eq!(slots.validate(0, 0), None);

        let good_mesh = Mesh {
            name: "tri".to_string(),
            vertices: vec![
                Vertex8f32::from_f64(0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
                Vertex8f32::from_f64(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0),
                Vertex8f32::from_f64(0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0),
            ],
            indices: vec![0, 1, 2],
            lods: Vec::new(),
            material_index: 0,
            radius: 1.0,
            center: [0.0, 0.0, 0.0],
            matrix: RefCell::new(Mat4::IDENTITY),
        };
        assert!(validate_mesh_indices(&good_mesh).is_ok());

        let mut bad_mesh = good_mesh;
        bad_mesh.indices.push(3);
        assert!(validate_mesh_indices(&bad_mesh).is_err());
    }

    #[test]
    fn test_overlay_batch_and_spirv_valid() {
        let vert_words = bytes_to_spirv_words(OVERLAY_VERT_SPV).expect("overlay.vert.spv");
        let frag_words = bytes_to_spirv_words(OVERLAY_FRAG_SPV).expect("overlay.frag.spv");
        assert_eq!(vert_words.first().copied(), Some(0x0723_0203));
        assert_eq!(frag_words.first().copied(), Some(0x0723_0203));

        let mut batch = OverlayBatch::new();
        assert!(batch.is_empty());
        batch.add_grid(2, 1.0, [0.5, 0.5, 0.5, 1.0]);
        assert_eq!(batch.depth_lines.len(), 20);
        batch.add_axis_gizmo(Vec3::ZERO, 1.5);
        assert_eq!(batch.gizmo_lines.len(), 6);
        let tri_mesh = Mesh {
            name: "tri".to_string(),
            vertices: vec![
                Vertex8f32::from_f64(0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
                Vertex8f32::from_f64(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0),
                Vertex8f32::from_f64(0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0),
            ],
            indices: vec![0, 1, 2],
            lods: Vec::new(),
            material_index: 0,
            radius: 1.0,
            center: [0.0, 0.0, 0.0],
            matrix: RefCell::new(Mat4::IDENTITY),
        };
        batch.add_mesh_wireframe(&tri_mesh, Mat4::IDENTITY, [1.0, 0.7, 0.1, 1.0]);
        assert_eq!(batch.depth_lines.len(), 26);
        assert_eq!(std::mem::size_of::<OverlayVertex>(), 28);
        batch.push_gizmo_tri(Vec3::ZERO, Vec3::X, Vec3::Y, [1.0, 0.0, 0.0, 0.8]);
        assert_eq!(batch.total_vertices(), 35);
    }

    #[test]
    fn test_pbr_uniforms_and_camera_pos_extraction() {
        assert_eq!(std::mem::size_of::<MaterialUniforms>(), 64);
        assert_eq!(std::mem::size_of::<LightUniforms>(), 64);
        assert_eq!(
            std::mem::size_of::<LocalShadowUniforms>(),
            32 + 64 + 6 * 64
        );
        assert_eq!(
            std::mem::size_of::<FrameUniforms>(),
            336 + 64 * MAX_LIGHTS + 64 * MAX_SHADOW_CASCADES + 16 + 16
                + (32 + 64 + 6 * 64) * MAX_LIGHTS
        );
        let camera =
            crate::camera::Camera::look_at(1280.0, 720.0, Vec3::new(0.0, 2.0, 6.0), Vec3::ZERO);
        let inv = reflection_inv_view_proj(&camera.projection_matrix, &camera.modelview_matrix);
        let view_proj = vulkan_clip_matrix()
            * Mat4::from_cols_array_2d(&camera.projection_matrix)
            * Mat4::from_cols_array_2d(&camera.modelview_matrix);
        let reconstructed = view_proj * inv;
        assert!((reconstructed.w_axis.w - 1.0).abs() < 1e-3);
        let view = Mat4::look_at_rh(Vec3::new(3.0, 4.0, 5.0), Vec3::ZERO, Vec3::Y);
        let cam_pos = extract_camera_world_pos(&view.to_cols_array_2d());
        assert!((cam_pos[0] - 3.0).abs() < 1e-4);
        assert!((cam_pos[1] - 4.0).abs() < 1e-4);
        assert!((cam_pos[2] - 5.0).abs() < 1e-4);
    }

    #[test]
    fn test_light_table_bookkeeping_and_uniform_layout() {
        let mut table = LightTable::with_capacity(MAX_LIGHTS);
        assert!(table.is_empty());
        assert!(table.remove(0) == false);

        let a = table
            .add(Light::point(
                Vec3::new(1.0, 2.0, 3.0),
                [1.0, 0.5, 0.25],
                8.0,
                12.0,
            ))
            .unwrap();
        let b = table
            .add(Light::spot(
                Vec3::new(0.0, 5.0, 0.0),
                [0.2, 0.4, 1.0],
                20.0,
                25.0,
                Vec3::new(0.0, -1.0, 0.0),
                0.5,
                0.8,
            ))
            .unwrap();
        assert_ne!(a, b);
        assert_eq!(table.len(), 2);

        // Removing a light frees its slot for reuse; ids remain stable.
        assert!(table.remove(a));
        assert_eq!(table.len(), 1);
        assert!(table.remove(a) == false);
        let c = table
            .add(Light::point(Vec3::new(-1.0, 0.0, 0.0), [1.0; 3], 1.0, 5.0))
            .unwrap();
        assert_eq!(c, a);
        assert_eq!(table.len(), 2);

        assert!(table.set_transform(c, Vec3::new(4.0, 5.0, 6.0), Vec3::Z));
        let moved = table.get(c).unwrap();
        assert_eq!(moved.position, Vec3::new(4.0, 5.0, 6.0));

        // Fill to capacity; the 17th light is rejected.
        while table.len() < MAX_LIGHTS {
            assert!(table.add(Light::default()).is_some());
        }
        assert!(table.add(Light::default()).is_none());
        assert_eq!(table.len(), MAX_LIGHTS);

        // Packing writes live lights densely and zero-fills the rest.
        let mut out = [LightUniforms::default(); MAX_LIGHTS];
        assert_eq!(table.pack(&mut out), MAX_LIGHTS);
        assert!(out.iter().all(|l| l.position[3] > 0.0));
        table.remove(b);
        table.remove(c);
        out[0].position[3] = 99.0;
        assert_eq!(table.pack(&mut out), MAX_LIGHTS - 2);
        assert_eq!(out[MAX_LIGHTS - 1].position[3], 0.0);
        assert!(out[..MAX_LIGHTS - 2].iter().all(|l| l.position[3] > 0.0));

        // Spot lights carry normalized direction, type flag and cone cosines.
        let spot = Light::spot(
            Vec3::ZERO,
            [1.0; 3],
            1.0,
            10.0,
            Vec3::new(0.0, -2.0, 0.0),
            0.5,
            0.8,
        )
        .uniforms();
        assert_eq!(spot.direction, [0.0, -1.0, 0.0, 1.0]);
        assert!((spot.spot[0] - 0.5f32.cos()).abs() < 1e-6);
        assert!((spot.spot[1] - 0.8f32.cos()).abs() < 1e-6);
        let point = Light::point(Vec3::ZERO, [1.0; 3], 1.0, 10.0).uniforms();
        assert_eq!(point.direction[3], 0.0);
    }

    #[test]
    fn test_shadow_cascade_splits_and_matrices() {
        for count in 1..=MAX_SHADOW_CASCADES {
            let splits = shadow_cascade_splits(count);
            for i in 0..count {
                assert!(
                    splits[i][1] > splits[i][0],
                    "cascade {i} must have positive depth range"
                );
                if i > 0 {
                    assert!((splits[i][0] - splits[i - 1][1]).abs() < 1e-4);
                }
            }
            assert!((splits[count - 1][1] - 120.0).abs() < 1e-3);
            for i in count..MAX_SHADOW_CASCADES {
                assert_eq!(splits[i], [0.0, 0.0]);
            }
        }
        let camera =
            crate::camera::Camera::look_at(1280.0, 720.0, Vec3::new(0.0, 2.0, 6.0), Vec3::ZERO);
        let light_pos = Vec3::new(30.0, 60.0, 20.0);
        let m0 = fit_cascade_shadow_matrix(&camera, 0.1, 20.0, light_pos);
        let m1 = fit_cascade_shadow_matrix(&camera, 20.0, 60.0, light_pos);
        let m2 = fit_cascade_shadow_matrix(&camera, 60.0, 120.0, light_pos);
        assert_ne!(m0, m1);
        assert_ne!(m1, m2);
        // Each cascade is an invertible light-space transform; the near slice
        // resolves a smaller world radius per texel than the far slice.
        for m in [m0, m1, m2] {
            assert!(m.determinant().abs() > 1e-10);
        }
        let scale = |m: &Mat4| Vec3::new(m.col(0).length(), m.col(1).length(), m.col(2).length());
        assert!(scale(&m0).x > scale(&m2).x);
    }

    #[test]
    fn test_reflection_probe_face_cameras_cover_all_axes() {
        let center = Vec3::new(1.0, 2.0, 3.0);
        let mut dirs = Vec::new();
        for (forward, up) in PROBE_FACE_DIRS {
            let cam = probe_face_camera(center, forward, up);
            assert!((cam.position - center).length() < 1e-6);
            assert!((cam.direction - forward).length() < 1e-6);
            // Right-handed basis: right = forward x up, all unit length.
            assert!((cam.right.length() - 1.0).abs() < 1e-4);
            assert!(cam.right.dot(cam.up).abs() < 1e-4);
            // View matrix maps the probe center to the origin.
            let view = Mat4::from_cols_array_2d(&cam.modelview_matrix);
            let origin = view.transform_point3(center);
            assert!(origin.length() < 1e-4);
            dirs.push(forward);
        }
        for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
            assert!(
                dirs.contains(&axis) && dirs.contains(&-axis),
                "missing {axis:?}"
            );
        }
        let id = ReflectionProbeId(7);
        assert_eq!(id.index(), 7);
    }

    #[test]
    fn test_lod_selection_by_projected_size() {
        let base = (0u32, 300u32);
        let lods = vec![(300u32, 150u32), (450u32, 75u32)];
        // Near / large on screen: full resolution.
        assert_eq!(select_lod_range(base, &lods, 400.0), base);
        assert_eq!(select_lod_range(base, &lods, LOD0_MAX_SCREEN_PX), base);
        // Medium: first generated level.
        assert_eq!(select_lod_range(base, &lods, 50.0), lods[0]);
        // Tiny: coarsest level.
        assert_eq!(select_lod_range(base, &lods, 8.0), lods[1]);
        // No LODs or invalid input: base range.
        assert_eq!(select_lod_range(base, &[], 1.0), base);
        assert_eq!(select_lod_range(base, &lods, f32::NAN), base);
        // A single generated level is used for both thresholds.
        assert_eq!(select_lod_range(base, &lods[..1], 8.0), lods[0]);
        // Projection: a unit sphere at unit distance with a 90-degree FOV spans the viewport height.
        let px = projected_screen_diameter(1.0, 1.0, std::f32::consts::FRAC_PI_2, 720.0);
        assert!((px - 720.0).abs() < 1e-3);
        // Halving the distance roughly doubles the projected size.
        let far = projected_screen_diameter(0.25, 2.0, std::f32::consts::FRAC_PI_2, 720.0);
        let near = projected_screen_diameter(0.25, 1.0, std::f32::consts::FRAC_PI_2, 720.0);
        assert!(near > far * 1.9);
        // Distance never drops below the radius, so a point inside the sphere stays finite.
        assert!(projected_screen_diameter(1.0, 0.0, 1.0, 100.0).is_finite());
    }

    #[test]
    fn test_plan_auto_batches_by_material_and_geometry() {
        // 8 meshes share material 0 (two geometry groups), 3 share material 1, 2 untextured.
        let mut items = Vec::new();
        for i in 0..8 {
            let geom = if i < 5 {
                (0u32, 30u32)
            } else {
                (100u32, 12u32)
            };
            items.push((i, Some(0), geom));
        }
        for i in 8..11 {
            items.push((i, Some(1), (200u32, 9u32)));
        }
        for i in 11..13 {
            items.push((i, None, (300u32, 3u32)));
        }
        let (batches, batched) = plan_auto_batches(&items, AUTO_BATCH_MIN_COUNT);
        assert_eq!(batches.len(), 1, "only material 0 reaches the minimum");
        assert_eq!(batches[0].material_index, Some(0));
        assert_eq!(batches[0].groups.len(), 2);
        assert_eq!(batches[0].groups[0], (0, 30, vec![0, 1, 2, 3, 4]));
        assert_eq!(batches[0].groups[1], (100, 12, vec![5, 6, 7]));
        assert_eq!(batched, vec![0, 1, 2, 3, 4, 5, 6, 7]);
        // Raising the threshold disables batching entirely.
        let (none, none_batched) = plan_auto_batches(&items, 9);
        assert!(none.is_empty() && none_batched.is_empty());
        // Lowering it batches material 1 as well, never untextured meshes by accident.
        let (two, _) = plan_auto_batches(&items, 3);
        assert_eq!(two.len(), 2);
        assert_eq!(two[1].material_index, Some(1));
    }

    #[test]
    fn test_instance_data_layout() {
        assert_eq!(std::mem::size_of::<InstanceData>(), 64);
        let t = Mat4::from_translation(Vec3::new(1.0, 2.0, 3.0));
        let inst = InstanceData::from_mat4(t);
        assert_eq!(inst.model[3], [1.0, 2.0, 3.0, 1.0]);
    }

    #[test]
    fn test_texture_color_space_formats_and_scene_planning() {
        assert_eq!(
            TextureColorSpace::Srgb.vk_format(),
            vk::Format::R8G8B8A8_SRGB
        );
        assert_eq!(
            TextureColorSpace::Linear.vk_format(),
            vk::Format::R8G8B8A8_UNORM
        );

        let mut mat = Material::new("pbr", [1.0, 1.0, 1.0], "albedo.png");
        mat.normal_texname = "normal.png".to_string();
        mat.roughness_texname = "rough.png".to_string();
        mat.metallic_texname = "metal.png".to_string();

        // Dual-use texture referenced as both albedo (sRGB) and roughness (Linear).
        let mut mat_dual = Material::new("dual", [1.0, 1.0, 1.0], "shared.png");
        mat_dual.roughness_texname = "shared.png".to_string();

        let mk_img = |name: &str| crate::common::ImageBlob {
            name: name.to_string(),
            image: Vec::new(),
        };
        let scene = Scene {
            materials: vec![mat, mat_dual],
            meshes: Vec::new(),
            images: vec![
                mk_img("albedo.png"),
                mk_img("normal.png"),
                mk_img("rough.png"),
                mk_img("metal.png"),
                mk_img("shared.png"),
                mk_img("unused.png"),
            ],
        };
        let decoded = vec![
            Some(DecodedRgba {
                width: 1,
                height: 1,
                pixels: vec![200, 100, 50, 255],
            }),
            Some(DecodedRgba {
                width: 1,
                height: 1,
                pixels: vec![128, 128, 255, 255],
            }),
            Some(DecodedRgba {
                width: 1,
                height: 1,
                pixels: vec![0, 128, 0, 255],
            }),
            Some(DecodedRgba {
                width: 1,
                height: 1,
                pixels: vec![0, 0, 255, 255],
            }),
            Some(DecodedRgba {
                width: 1,
                height: 1,
                pixels: vec![128, 128, 128, 255],
            }),
            Some(DecodedRgba {
                width: 1,
                height: 1,
                pixels: vec![10, 20, 30, 255],
            }),
        ];

        let (inputs, color_spaces, by_key, names) = plan_scene_texture_uploads(&scene, decoded);
        // slot 0 = white fallback, then albedo(1), normal(2), rough(3), metal(4), shared sRGB(5), shared Linear(6), unused sRGB(7)
        assert_eq!(inputs.len(), 8);
        assert_eq!(color_spaces.len(), 8);
        assert_eq!(names.len(), 8);
        assert_eq!(color_spaces[0], TextureColorSpace::Srgb);
        assert_eq!(
            color_spaces[by_key[&("albedo.png".to_string(), TextureColorSpace::Srgb)]],
            TextureColorSpace::Srgb
        );
        assert_eq!(
            color_spaces[by_key[&("normal.png".to_string(), TextureColorSpace::Linear)]],
            TextureColorSpace::Linear
        );
        assert_eq!(
            color_spaces[by_key[&("rough.png".to_string(), TextureColorSpace::Linear)]],
            TextureColorSpace::Linear
        );
        assert_eq!(
            color_spaces[by_key[&("metal.png".to_string(), TextureColorSpace::Linear)]],
            TextureColorSpace::Linear
        );
        let shared_srgb = by_key[&("shared.png".to_string(), TextureColorSpace::Srgb)];
        let shared_lin = by_key[&("shared.png".to_string(), TextureColorSpace::Linear)];
        assert_ne!(shared_srgb, shared_lin);
        assert_eq!(color_spaces[shared_srgb], TextureColorSpace::Srgb);
        assert_eq!(color_spaces[shared_lin], TextureColorSpace::Linear);
        assert_eq!(
            color_spaces[by_key[&("unused.png".to_string(), TextureColorSpace::Srgb)]],
            TextureColorSpace::Srgb
        );

        // Verify neutral normal map (128, 128, 255) decodes linearly to ~ (0, 0, 1).
        let nx = (128.0f32 / 255.0) * 2.0 - 1.0;
        let ny = (128.0f32 / 255.0) * 2.0 - 1.0;
        let nz = (255.0f32 / 255.0) * 2.0 - 1.0;
        assert!(nx.abs() < 0.01 && ny.abs() < 0.01 && (nz - 1.0).abs() < 0.01);
        // Contrast with sRGB-decoded value (~0.214 -> ~ -0.57 skew).
        let srgb_mid = ((0.50196f32 + 0.055) / 1.055).powf(2.4);
        assert!((srgb_mid * 2.0 - 1.0).abs() > 0.5);
    }

    #[test]
    fn test_material_table_lifecycle_and_texture_fallback() {
        let tid_albedo = TextureId {
            index: 1,
            generation: 0,
        };
        let tid_normal = TextureId {
            index: 2,
            generation: 0,
        };
        let tid_rough = TextureId {
            index: 3,
            generation: 0,
        };
        let tid_metal = TextureId {
            index: 4,
            generation: 0,
        };

        let mut table = MaterialTable::from_initial(Vec::new());
        let desc = MaterialDesc {
            name: "hero".to_string(),
            diffuse: [0.9, 0.2, 0.1],
            albedo_texture: Some(tid_albedo),
            normal_texture: Some(tid_normal),
            roughness_texture: Some(tid_rough),
            metallic_texture: Some(tid_metal),
            height_texture: None,
            parallax_enabled: false,
            metallic_factor: 1.0,
            roughness_factor: 0.4,
            opacity: 0.8,
            alpha_mode: AlphaMode::Mask(0.5),
            uv_scale: [2.0, 3.0],
            uv_offset: [0.1, 0.2],
        };
        let (idx, gen, reused) = table.alloc(desc.clone());
        assert_eq!((idx, gen, reused), (0, 0, false));
        let mid = MaterialId {
            index: idx as u32,
            generation: gen,
        };
        assert_eq!(table.find_by_name("hero"), Some(mid));
        assert_eq!(table.validate(mid), Some(0));

        // Update in place.
        let mut updated = desc.clone();
        updated.metallic_factor = 0.75;
        updated.alpha_mode = AlphaMode::Blend;
        assert_eq!(table.update(mid, updated.clone()), Some(0));
        assert_eq!(table.get(0).unwrap().metallic_factor, 0.75);
        assert_eq!(table.get(0).unwrap().alpha_mode, AlphaMode::Blend);

        // Removing albedo marks cleared_albedo = true and leaves other maps intact.
        let touched = table.strip_texture(tid_albedo);
        assert_eq!(touched, vec![(0, true)]);
        let after_albedo = table.get(0).unwrap();
        assert_eq!(after_albedo.albedo_texture, None);
        assert_eq!(after_albedo.normal_texture, Some(tid_normal));

        // Removing non-albedo map marks cleared_albedo = false.
        let touched_n = table.strip_texture(tid_normal);
        assert_eq!(touched_n, vec![(0, false)]);
        assert_eq!(table.get(0).unwrap().normal_texture, None);
        assert_eq!(table.get(0).unwrap().metallic_texture, Some(tid_metal));

        // Remove and verify stale handle rejection + slot reuse with bumped generation.
        assert_eq!(table.remove(mid), Some(0));
        assert_eq!(table.validate(mid), None);
        assert_eq!(table.update(mid, desc.clone()), None);
        assert_eq!(table.remove(mid), None);
        assert_eq!(table.find_by_name("hero"), None);

        let (idx2, gen2, reused2) = table.alloc(MaterialDesc {
            name: "replacement".to_string(),
            ..Default::default()
        });
        assert_eq!((idx2, gen2, reused2), (0, 1, true));
        assert_eq!(table.validate(mid), None);

        // Verify ResolvedMaterial::to_uniforms packs PBR factors, UV transform, and flags.
        let resolved = ResolvedMaterial {
            diffuse: [0.5, 0.6, 0.7],
            albedo_slot: None,
            normal_slot: Some(2),
            roughness_slot: Some(3),
            metallic_slot: Some(4),
            height_slot: Some(5),
            parallax_enabled: true,
            metallic_factor: 1.0,
            roughness_factor: 0.35,
            opacity: 0.9,
            alpha_mode: AlphaMode::Mask(0.45),
            uv_scale: [2.0, 4.0],
            uv_offset: [0.25, -0.5],
        };
        let u = resolved.to_uniforms();
        assert_eq!(u.pbr_params, [1.0, 0.35, 0.9, 0.45]);
        assert_eq!(u.uv_transform, [2.0, 4.0, 0.25, -0.5]);
        assert_eq!(u.map_flags, [0.0, 1.0, 1.0, 1.0]);
        assert_eq!(
            u.parallax_params,
            [1.0, crate::common::DEFAULT_PARALLAX_SCALE, 1.0, 0.0]
        );
        assert_eq!(resolved.to_material_diffuse(), [0.5, 0.6, 0.7, 0.0]);
    }

    #[test]
    fn test_compositor_chain_normalization_and_planning() {
        // Default chain runs lit → ssao → ssr → bloom → tonemap → ui in order.
        let chain = default_post_chain();
        assert_eq!(
            chain.iter().map(|n| n.pass).collect::<Vec<_>>(),
            vec![
                PostPass::Lit,
                PostPass::Ssao,
                PostPass::Ssr,
                PostPass::Bloom,
                PostPass::Tonemap,
                PostPass::Ui
            ]
        );
        assert!(chain.iter().all(|n| n.enabled));

        // `Lit` is mandatory: a disabled Lit node is re-enabled by normalization.
        let lit_off = vec![
            PassNode::new(PostPass::Lit).with_enabled(false),
            PassNode::new(PostPass::Ui),
        ];
        let norm_lit = normalize_post_chain(&lit_off);
        assert_eq!(norm_lit[0].pass, PostPass::Lit);
        assert!(norm_lit[0].enabled);

        // Normalization drops duplicates and prepends Lit when it is missing.
        let dup = vec![
            PassNode::new(PostPass::Tonemap),
            PassNode::new(PostPass::Tonemap),
            PassNode::new(PostPass::Ui),
        ];
        let norm = normalize_post_chain(&dup);
        assert_eq!(
            norm.iter().map(|n| n.pass).collect::<Vec<_>>(),
            vec![PostPass::Lit, PostPass::Tonemap, PostPass::Ui]
        );

        // Planning honours enabled flags and device state.
        let mut chain = default_post_chain();
        let plan = plan_post_passes(&chain, true, true, true);
        assert_eq!(
            plan,
            vec![
                PostPass::Lit,
                PostPass::Ssao,
                PostPass::Ssr,
                PostPass::Bloom,
                PostPass::Tonemap,
                PostPass::Ui
            ]
        );
        // Tonemap, Bloom, and SSAO require an HDR target; SSR requires reflections.
        let plan_no_hdr = plan_post_passes(&chain, false, true, true);
        assert!(!plan_no_hdr.contains(&PostPass::Tonemap));
        assert!(!plan_no_hdr.contains(&PostPass::Bloom));
        assert!(!plan_no_hdr.contains(&PostPass::Ssao));
        let plan_no_refl = plan_post_passes(&chain, true, true, false);
        assert!(!plan_no_refl.contains(&PostPass::Ssr));
        // Disabling a node keeps its position but removes it from the plan.
        chain[2] = chain[2].with_enabled(false); // Ssr
        let plan_disabled = plan_post_passes(&chain, true, true, true);
        assert_eq!(
            plan_disabled,
            vec![
                PostPass::Lit,
                PostPass::Ssao,
                PostPass::Bloom,
                PostPass::Tonemap,
                PostPass::Ui
            ]
        );

        // Name round-trip and unknown names.
        for pass in [
            PostPass::Lit,
            PostPass::Ssao,
            PostPass::Ssr,
            PostPass::Bloom,
            PostPass::Tonemap,
            PostPass::Ui,
        ] {
            assert_eq!(PostPass::from_name(pass.as_str()), Some(pass));
            assert!(
                is_post_pass_implemented(pass),
                "{pass:?} must be implemented after B-092"
            );
        }
        assert_eq!(PostPass::from_name("ao"), Some(PostPass::Ssao));
        assert_eq!(PostPass::from_name("nope"), None);
    }

    #[test]
    fn test_bloom_config_mip_chain_and_threshold_math() {
        let cfg = BloomConfig::default();
        assert!(cfg.threshold > 0.0);
        assert!(cfg.intensity >= 0.0);
        assert_eq!(cfg.mip_levels, BLOOM_MIP_LEVELS);

        // Half-res level 0, halving per level, clamped to 1x1.
        assert_eq!(
            bloom_mip_chain(1280, 720, 5),
            vec![(640, 360), (320, 180), (160, 90), (80, 45), (40, 22)]
        );
        assert_eq!(bloom_mip_chain(0, 0, 0), vec![(1, 1)]);
        assert_eq!(bloom_mip_chain(4, 4, 99).len(), BLOOM_MIP_LEVELS);
        assert!(bloom_mip_chain(4, 4, 99).iter().all(|&(w, h)| w >= 1 && h >= 1));

        // Soft-knee luminance threshold: zero well below knee, monotonic above.
        assert_eq!(bloom_threshold_weight(0.0, 1.0, 0.5), 0.0);
        assert_eq!(bloom_threshold_weight(0.4, 1.0, 0.5), 0.0);
        assert_eq!(bloom_threshold_weight(f32::NAN, 1.0, 0.5), 0.0);
        let w_knee = bloom_threshold_weight(1.0, 1.0, 0.5);
        let w_mid = bloom_threshold_weight(1.5, 1.0, 0.5);
        let w_hi = bloom_threshold_weight(4.0, 1.0, 0.5);
        assert!(w_knee > 0.0 && w_knee < w_mid && w_mid < w_hi && w_hi <= 1.0);
    }

    #[test]
    fn test_gaussian_kernel_weights_normalized_and_symmetric() {
        let w = gaussian_kernel_5_weights(2.0);
        let total = w[0] + 2.0 * (w[1] + w[2] + w[3] + w[4]);
        assert!((total - 1.0).abs() < 1e-5, "kernel sum was {total}");
        assert!(w[0] > w[1] && w[1] > w[2] && w[2] > w[3] && w[3] > w[4] && w[4] > 0.0);

        // Smaller sigma concentrates more energy at the center tap.
        let sharp = gaussian_kernel_5_weights(0.5);
        assert!(sharp[0] > w[0]);
        let sharp_total = sharp[0] + 2.0 * (sharp[1] + sharp[2] + sharp[3] + sharp[4]);
        assert!((sharp_total - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_ssao_extent_and_hemisphere_kernel() {
        assert_eq!(ssao_extent(1280, 720), (640, 360));
        assert_eq!(ssao_extent(1281, 721), (641, 361));
        assert_eq!(ssao_extent(0, 0), (1, 1));

        let k = ssao_hemisphere_kernel(SSAO_KERNEL_SIZE);
        assert_eq!(k.len(), SSAO_KERNEL_SIZE);
        for s in &k {
            let v = Vec3::from_array(*s);
            assert!(v.z >= 0.0, "sample must lie in +Z hemisphere: {s:?}");
            let len = v.length();
            assert!(len > 0.0 && len <= 1.0001, "sample len out of range: {len}");
        }
        // Determinism + quadratic bias toward origin.
        assert_eq!(k, ssao_hemisphere_kernel(SSAO_KERNEL_SIZE));
        let first_len = Vec3::from_array(k[0]).length();
        let last_len = Vec3::from_array(k[SSAO_KERNEL_SIZE - 1]).length();
        assert!(first_len < last_len);
    }

    #[test]
    fn test_post_shaders_spirv_valid() {
        for (name, bytes) in [
            ("bloom_downsample.comp", BLOOM_DOWNSAMPLE_SPV),
            ("bloom_blur.comp", BLOOM_BLUR_SPV),
            ("ssao.comp", SSAO_SPV),
            ("post_composite.comp", POST_COMPOSITE_SPV),
            ("vulkan_oit.frag", VULKAN_OIT_FRAG_SPV),
        ] {
            assert!(!bytes.is_empty() && bytes.len() % 4 == 0, "{name} invalid size");
            let magic = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            assert_eq!(magic, 0x0723_0203, "{name} missing SPIR-V magic");
        }
    }

    #[test]
    fn test_oit_weight_order_independence_and_resolve() {
        let bg = [0.2, 0.4, 0.6];
        // Empty buffers preserve background exactly.
        assert_eq!(oit_resolve_pixel(bg, [0.0; 4], 1.0), bg);

        // Single fragment matches standard Porter-Duff over.
        let (acc1, rev1) = oit_accumulate_fragments(&[([1.0, 0.0, 0.0], 0.5, 5.0)]);
        assert!((rev1 - 0.5).abs() < 1e-6);
        let out1 = oit_resolve_pixel(bg, acc1, rev1);
        assert!((out1[0] - 0.6).abs() < 1e-5);
        assert!((out1[1] - 0.2).abs() < 1e-5);
        assert!((out1[2] - 0.3).abs() < 1e-5);

        // Opaque fragment fully replaces background.
        let (acc_op, rev_op) = oit_accumulate_fragments(&[([0.1, 0.9, 0.2], 1.0, 2.0)]);
        assert!(rev_op.abs() < 1e-6);
        let out_op = oit_resolve_pixel(bg, acc_op, rev_op);
        for c in 0..3 {
            assert!((out_op[c] - [0.1, 0.9, 0.2][c]).abs() < 1e-5);
        }

        // Order independence: reversing/permuting fragments produces the same result.
        let fwd = [
            ([1.0, 0.2, 0.1], 0.4, 2.0),
            ([0.1, 0.9, 0.3], 0.6, 8.0),
            ([0.2, 0.3, 1.0], 0.3, 25.0),
        ];
        let rev = [fwd[2], fwd[0], fwd[1]];
        let (af, rf) = oit_accumulate_fragments(&fwd);
        let (ar, rr) = oit_accumulate_fragments(&rev);
        let of = oit_resolve_pixel(bg, af, rf);
        let or = oit_resolve_pixel(bg, ar, rr);
        assert!((rf - rr).abs() < 1e-6);
        for c in 0..3 {
            assert!((of[c] - or[c]).abs() < 1e-5, "channel {c}: {of:?} vs {or:?}");
        }

        // Nearer fragments carry higher weight than farther fragments of equal alpha.
        let w_near = oit_weight(1.0, 0.5);
        let w_far = oit_weight(40.0, 0.5);
        assert!(w_near > w_far);
        assert!(w_near.is_finite() && w_far.is_finite());
        assert!(oit_weight(0.0, 1.0) <= 3000.0);
        assert!(oit_weight(1e6, 1.0) >= 1e-2);
    }

    #[test]
    fn test_ibl_mip_dimensions_and_count() {
        // Count is clamped to the 6-level budget and never zero.
        assert_eq!(ibl_mip_count(1), 1);
        assert_eq!(ibl_mip_count(2), 2);
        assert_eq!(ibl_mip_count(32), 6);
        assert_eq!(ibl_mip_count(1024), IBL_MAX_MIP_LEVELS);
        // Levels halve per mip and stop at 1x1.
        assert_eq!(ibl_mip_dim(32, 0), 32);
        assert_eq!(ibl_mip_dim(32, 3), 4);
        assert_eq!(ibl_mip_dim(32, 5), 1);
        assert_eq!(ibl_mip_dim(1, 3), 1);
    }

    #[test]
    fn test_cube_face_dir_uv_roundtrip() {
        for face in 0..6 {
            // Interior texel centers only: exact cube edges are ambiguous by design.
            for (u, v) in [(0.5f32, 0.5f32), (0.25, 0.75), (0.125, 0.875)] {
                let dir = cube_face_dir(face, u, v);
                let (rt_face, rt_u, rt_v) = cube_dir_to_face_uv(dir).expect("non-zero direction");
                assert_eq!(rt_face, face, "face {face} at ({u}, {v})");
                assert!((rt_u - u).abs() < 1e-4 && (rt_v - v).abs() < 1e-4);
            }
        }
        assert!(cube_dir_to_face_uv(Vec3::ZERO).is_none());
    }

    #[test]
    fn test_ibl_mip_chain_level_lengths_and_blur() {
        // 4x4 faces so the chain fits the 6-level budget.
        let size = 4u32;
        let face_texels = (size * size) as usize;
        // Base level: a checkerboard of black/white so blurring is measurable.
        let mut packed = vec![0u8; face_texels * 4 * 6];
        for face in 0..6usize {
            for y in 0..size {
                for x in 0..size {
                    let i = (face * face_texels + (y * size + x) as usize) * 4;
                    let on = (x + y) % 2 == 0;
                    let v = if on { 255u8 } else { 0u8 };
                    packed[i] = v;
                    packed[i + 1] = v;
                    packed[i + 2] = v;
                    packed[i + 3] = 255;
                }
            }
        }
        let chain = build_ibl_mip_chain(size, &packed, ibl_mip_count(size));
        assert_eq!(chain.len(), ibl_mip_count(size) as usize);
        for (level, bytes) in chain.iter().enumerate() {
            let dim = ibl_mip_dim(size, level as u32);
            assert_eq!(bytes.len(), (dim * dim * 4 * 6) as usize, "level {level}");
        }
        // Base level is the untouched source (linear round-trip within rounding).
        assert!(chain[0]
            .chunks_exact(4)
            .zip(packed.chunks_exact(4))
            .all(|(a, b)| (a[0] as i16 - b[0] as i16).abs() <= 1));
        // The coarsest level is a wide-cone average: the checkerboard contrast
        // must collapse toward mid grey rather than stay black/white. Because
        // the blur runs in linear light, sRGB(0.5) ≈ 188 is the expected center.
        let coarsest = chain.last().unwrap();
        let mean: f32 = coarsest.chunks_exact(4).map(|p| p[0] as f32).sum::<f32>()
            / coarsest.chunks_exact(4).count() as f32;
        assert!((mean - 188.0).abs() < 12.0, "coarsest mean {mean}");
        assert!(coarsest.chunks_exact(4).all(|p| p[0] > 120 && p[0] < 235));
    }

    #[test]
    fn test_ibl_prefilter_of_uniform_cubemap_is_preserved() {
        let size = 4u32;
        let face_texels = (size * size) as usize;
        let mut packed = vec![0u8; face_texels * 4 * 6];
        for px in packed.chunks_exact_mut(4) {
            px.copy_from_slice(&[128, 128, 128, 255]);
        }
        let chain = build_ibl_mip_chain(size, &packed, ibl_mip_count(size));
        // A constant environment must survive prefiltering unchanged at every mip.
        for (level, bytes) in chain.iter().enumerate() {
            for px in bytes.chunks_exact(4) {
                assert!(
                    (px[0] as i16 - 128).abs() <= 2,
                    "level {level} drifted to {}",
                    px[0]
                );
            }
        }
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
