// Copyright(C) 2016-2026 Chris Liebert

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::CString;
use std::fs;
use std::io::{Error, ErrorKind};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

use ash::vk;
use bytemuck::{Pod, Zeroable};
use frustum_query::frustum::Frustum;
use glam::{Mat3, Mat4, Vec3};
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};

use crate::camera::Camera;
use crate::common::{BoundingSphere, Mesh, Vertex8f32};
#[cfg(feature = "sqlite")]
use crate::dbloader::DBLoader;
use crate::dbloader::{decode_image_blob, decode_image_bytes};
use crate::display::{Display, DisplayRendererGuard};
use crate::scene::Scene;
use crate::scenegraph::{CullBvh, CullScratch, SceneGraph};
use crate::shader::{Shader, ShaderError};

const SHADOW_MAP_SIZE: u32 = 2048;
const MIN_DESCRIPTOR_TEXTURES: u32 = 1024;
const MAX_FRAMES_IN_FLIGHT: usize = 2;

#[inline]
fn hash_spirv_words(words: &[u32]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &w in words {
        hash ^= w as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct FrameUniforms {
    projection: [[f32; 4]; 4],
    view: [[f32; 4]; 4],
    light_space_matrix: [[f32; 4]; 4],
    light_pos: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct PushConstants {
    model: [[f32; 4]; 4],
    normal_cols: [[f32; 4]; 3],
    material_diffuse: [f32; 4],
}

#[inline]
fn compute_normal_matrix_cols(model: Mat4) -> [[f32; 4]; 3] {
    let m3 = Mat3::from_mat4(model);
    let det = m3.determinant();
    let nm = if det.abs() > 1e-8 {
        m3.inverse().transpose()
    } else {
        Mat3::IDENTITY
    };
    let cols = nm.to_cols_array_2d();
    [
        [cols[0][0], cols[0][1], cols[0][2], 0.0],
        [cols[1][0], cols[1][1], cols[1][2], 0.0],
        [cols[2][0], cols[2][1], cols[2][2], 0.0],
    ]
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct SkyboxPushConstants {
    params: [f32; 4],
}

const SKYBOX_CUBE_VERTICES: [[f32; 3]; 8] = [
    [-1.0, -1.0, 1.0],
    [1.0, -1.0, 1.0],
    [1.0, 1.0, 1.0],
    [-1.0, 1.0, 1.0],
    [-1.0, -1.0, -1.0],
    [1.0, -1.0, -1.0],
    [1.0, 1.0, -1.0],
    [-1.0, 1.0, -1.0],
];

const SKYBOX_CUBE_INDICES: [u32; 36] = [
    0, 1, 2, 2, 3, 0, // +Z
    5, 4, 7, 7, 6, 5, // -Z
    4, 0, 3, 3, 7, 4, // -X
    1, 5, 6, 6, 2, 1, // +X
    3, 2, 6, 6, 7, 3, // +Y
    4, 5, 1, 1, 0, 4, // -Y
];

/// Unit cube vertex positions and triangle indices used for skybox rendering.
pub fn skybox_cube_geometry() -> (&'static [[f32; 3]; 8], &'static [u32; 36]) {
    (&SKYBOX_CUBE_VERTICES, &SKYBOX_CUBE_INDICES)
}

#[derive(Clone, Debug)]
struct MeshRenderInfo {
    first_index: u32,
    index_count: u32,
    texture_index: usize,
    material_diffuse: [f32; 4],
}

#[derive(Clone)]
struct VulkanTexture {
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    descriptor_sets: [vk::DescriptorSet; MAX_FRAMES_IN_FLIGHT],
}

#[derive(Clone)]
struct VulkanCubemap {
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    sampler: vk::Sampler,
    descriptor_sets: [vk::DescriptorSet; MAX_FRAMES_IN_FLIGHT],
}

#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct RenderStats {
    pub visible_objects: usize,
    pub total_objects: usize,
    pub culled_objects: usize,
    pub draw_calls: usize,
    pub visible_triangles: usize,
    pub cpu_frame_ms: f64,
    pub shadow_pass_rendered: bool,
    pub msaa_samples: u32,
}

#[derive(Debug)]
pub enum RendererError {
    EmptySceneError,
    ImageLoadingError(image::ImageError),
    ShaderError(ShaderError),
    VulkanError(String),
}

impl From<vk::Result> for RendererError {
    fn from(err: vk::Result) -> Self {
        RendererError::VulkanError(format!("Vulkan error: {:?}", err))
    }
}

impl From<ShaderError> for RendererError {
    fn from(err: ShaderError) -> Self {
        RendererError::ShaderError(err)
    }
}

impl From<image::ImageError> for RendererError {
    fn from(err: image::ImageError) -> Self {
        RendererError::ImageLoadingError(err)
    }
}

struct VulkanState {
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
    framebuffers: Vec<vk::Framebuffer>,

    msaa_samples: vk::SampleCountFlags,
    msaa_color_image: Option<vk::Image>,
    msaa_color_memory: Option<vk::DeviceMemory>,
    msaa_color_view: Option<vk::ImageView>,

    depth_format: vk::Format,
    depth_image: vk::Image,
    depth_memory: vk::DeviceMemory,
    depth_view: vk::ImageView,

    render_pass: vk::RenderPass,
    descriptor_set_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    graphics_pipeline: vk::Pipeline,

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
    textures: Vec<VulkanTexture>,

    // Shadow resources
    shadow_depth_format: vk::Format,
    shadow_render_pass: vk::RenderPass,
    shadow_depth_image: vk::Image,
    shadow_depth_memory: vk::DeviceMemory,
    shadow_depth_view: vk::ImageView,
    shadow_sampler: vk::Sampler,
    shadow_framebuffer: vk::Framebuffer,
    shadow_descriptor_set_layout: vk::DescriptorSetLayout,
    shadow_descriptor_sets: [vk::DescriptorSet; MAX_FRAMES_IN_FLIGHT],
    shadow_pipeline_layout: vk::PipelineLayout,
    shadow_pipeline: vk::Pipeline,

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

    shadow_dirty: bool,
    swapchain_dirty: bool,
    last_light_pos: Vec3,
    last_light_space_matrix: Mat4,
    last_mesh_matrices: Vec<Mat4>,
    last_mesh_normal_cols: Vec<[[f32; 4]; 3]>,
    cached_scene_bounds: BoundingSphere,
    cull_scratch: CullScratch,
    visible_meshes: Vec<usize>,
    active_shader_name: String,
    active_shader_vert_hash: u64,
    active_shader_frag_hash: u64,
    active_shadow_vert_hash: u64,
    active_skybox_vert_hash: u64,
    active_skybox_frag_hash: u64,
    // Keep last so `Drop` destroys Vulkan device/surface before releasing the display slot.
    _renderer_guard: DisplayRendererGuard,
}

impl VulkanState {
    fn new(
        display: &Display,
        scene: &Scene,
        shader: &Shader,
    ) -> Result<(Self, Vec<MeshRenderInfo>), RendererError> {
        // Validate geometry and index bounds up front so invalid scenes fail before allocating GPU resources.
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
            .sum();
        if total_verts == 0 || total_indices == 0 {
            return Err(RendererError::EmptySceneError);
        }
        for mesh in &scene.meshes {
            let vlen = mesh.vertices.len();
            if let Some(&bad_idx) = mesh.indices.iter().find(|&&idx| (idx as usize) >= vlen) {
                return Err(RendererError::VulkanError(format!(
                    "mesh '{}' has out-of-bounds vertex index {} (vertices: {})",
                    mesh.name, bad_idx, vlen
                )));
            }
        }

        let renderer_guard = display
            .acquire_renderer_guard()
            .map_err(RendererError::VulkanError)?;

        let entry = unsafe { ash::Entry::load() }
            .map_err(|e| RendererError::VulkanError(format!("Failed to load Vulkan: {}", e)))?;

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
        let enabled_features =
            vk::PhysicalDeviceFeatures::default().sampler_anisotropy(anisotropy_enabled);

        let device_extensions = [ash::khr::swapchain::NAME.as_ptr()];
        let device_create_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_create_info)
            .enabled_extension_names(&device_extensions)
            .enabled_features(&enabled_features);

        let device = unsafe { instance.create_device(physical_device, &device_create_info, None)? };
        let graphics_queue = unsafe { device.get_device_queue(queue_family_index, 0) };

        let swapchain_loader = ash::khr::swapchain::Device::new(&instance, &device);
        let (win_w, win_h) = display.inner_size();
        let (swapchain, swapchain_format, swapchain_extent, swapchain_images) =
            create_swapchain(&surface_loader, &swapchain_loader, physical_device, surface, win_w, win_h, vk::SwapchainKHR::null())?;
        let swapchain_image_views = create_swapchain_image_views(&device, &swapchain_images, swapchain_format)?;

        let (msaa_color_image, msaa_color_memory, msaa_color_view) = if msaa_samples != vk::SampleCountFlags::TYPE_1 {
            let (img, mem, view) = create_image_and_view(
                &instance,
                physical_device,
                &device,
                swapchain_extent,
                swapchain_format,
                msaa_samples,
                vk::ImageUsageFlags::TRANSIENT_ATTACHMENT | vk::ImageUsageFlags::COLOR_ATTACHMENT,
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
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
        )?;

        let render_pass =
            create_main_render_pass(&device, swapchain_format, depth_format, msaa_samples)?;
        let framebuffers = create_framebuffers(
            &device,
            render_pass,
            &swapchain_image_views,
            msaa_color_view,
            depth_view,
            swapchain_extent,
        )?;

        let descriptor_set_layout = create_main_descriptor_set_layout(&device)?;
        let (pipeline_layout, graphics_pipeline) = create_main_pipeline(
            &device,
            render_pass,
            descriptor_set_layout,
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
        let in_flight_fences = [
            unsafe { device.create_fence(&fence_info, None)? },
            unsafe { device.create_fence(&fence_info, None)? },
        ];
        let mut render_finished_semaphores = Vec::with_capacity(swapchain_images.len());
        for _ in 0..swapchain_images.len() {
            render_finished_semaphores.push(unsafe { device.create_semaphore(&semaphore_info, None)? });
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
            let mapped = unsafe {
                device.map_memory(mem, 0, ubo_size, vk::MemoryMapFlags::empty())?
            } as *mut u8;
            frame_ubo_buffers[i] = buf;
            frame_ubo_memories[i] = mem;
            frame_ubo_mapped[i] = mapped;
        }

        let pool_texture_cap = (scene.images.len() as u32 + 8).max(MIN_DESCRIPTOR_TEXTURES);
        let pool_sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count((pool_texture_cap * 2 + 8) * MAX_FRAMES_IN_FLIGHT as u32),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count((pool_texture_cap + 8) * MAX_FRAMES_IN_FLIGHT as u32),
        ];
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .pool_sizes(&pool_sizes)
            .max_sets((pool_texture_cap + 8) * MAX_FRAMES_IN_FLIGHT as u32);
        let descriptor_pool = unsafe { device.create_descriptor_pool(&pool_info, None)? };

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
            .max_anisotropy(if anisotropy_enabled { max_anisotropy } else { 1.0 });
        let shared_sampler = unsafe { device.create_sampler(&sampler_info, None)? };

        // Shadow resources
        let shadow_depth_format = depth_format;
        let shadow_render_pass = create_shadow_render_pass(&device, shadow_depth_format)?;
        let shadow_extent = vk::Extent2D {
            width: SHADOW_MAP_SIZE,
            height: SHADOW_MAP_SIZE,
        };
        let (shadow_depth_image, shadow_depth_memory, shadow_depth_view) = create_depth_resources(
            &instance,
            physical_device,
            &device,
            shadow_extent,
            shadow_depth_format,
            vk::SampleCountFlags::TYPE_1,
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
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
        let shadow_attachments = [shadow_depth_view];
        let shadow_fb_info = vk::FramebufferCreateInfo::default()
            .render_pass(shadow_render_pass)
            .attachments(&shadow_attachments)
            .width(SHADOW_MAP_SIZE)
            .height(SHADOW_MAP_SIZE)
            .layers(1);
        let shadow_framebuffer = unsafe { device.create_framebuffer(&shadow_fb_info, None)? };

        let (
            shadow_descriptor_set_layout,
            shadow_descriptor_sets,
            shadow_pipeline_layout,
            shadow_pipeline,
        ) = create_shadow_pipeline(
            &device,
            shadow_render_pass,
            descriptor_pool,
            &frame_ubo_buffers,
            shader,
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

        // Upload unified vertex and index buffers with exact pre-allocation
        let mut all_vertices: Vec<Vertex8f32> = Vec::with_capacity(total_verts);
        let mut all_indices: Vec<u32> = Vec::with_capacity(total_indices);
        let mut mesh_ranges: Vec<(u32, u32)> = Vec::with_capacity(scene.meshes.len());
        for mesh in &scene.meshes {
            let base_vertex = all_vertices.len() as u32;
            all_vertices.extend_from_slice(&mesh.vertices);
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
        let mut texture_inputs: Vec<DecodedRgba> = Vec::with_capacity(decoded_images.len() + 1);
        texture_inputs.push(DecodedRgba {
            width: 1,
            height: 1,
            pixels: vec![255, 255, 255, 255],
        });
        let mut texture_by_name: HashMap<String, usize> =
            HashMap::with_capacity(decoded_images.len());
        for (name, decoded_opt) in scene.images.iter().zip(decoded_images) {
            if let Some(decoded) = decoded_opt {
                let idx = texture_inputs.len();
                texture_inputs.push(decoded);
                texture_by_name.insert(name.name.clone(), idx);
            }
        }
        let textures = upload_rgba_textures_batch(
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
            &frame_ubo_buffers,
            &texture_inputs,
        )?;

        let mut mesh_infos = Vec::with_capacity(scene.meshes.len());
        for (i, mesh) in scene.meshes.iter().enumerate() {
            let (first_index, index_count) = mesh_ranges[i];
            let mat = scene.materials.get(mesh.material_index);
            let diffuse = mat.map(|m| m.diffuse).unwrap_or([0.8, 0.8, 0.8]);
            let tex_name = mat.map(|m| m.diffuse_texname.as_str()).unwrap_or("");
            let is_blank_name = tex_name.is_empty() || tex_name == "DEFAULT_BLANK_TEXTURE.png";
            let tex_idx = if tex_name.is_empty() {
                0
            } else {
                texture_by_name.get(tex_name).copied().unwrap_or(0)
            };
            let has_custom_texture = !is_blank_name && tex_idx > 0;
            mesh_infos.push(MeshRenderInfo {
                first_index,
                index_count,
                texture_index: tex_idx,
                material_diffuse: [
                    diffuse[0],
                    diffuse[1],
                    diffuse[2],
                    if has_custom_texture { 1.0 } else { 0.0 },
                ],
            });
        }

        let initial_matrices: Vec<Mat4> = scene.meshes.iter().map(|m| *m.matrix.borrow()).collect();
        let initial_normal_cols: Vec<[[f32; 4]; 3]> = initial_matrices
            .iter()
            .copied()
            .map(compute_normal_matrix_cols)
            .collect();
        let visible_meshes = Vec::with_capacity(scene.meshes.len());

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
                swapchain_images,
                swapchain_image_views,
                framebuffers,
                msaa_samples,
                msaa_color_image,
                msaa_color_memory,
                msaa_color_view,
                depth_format,
                depth_image,
                depth_memory,
                depth_view,
                render_pass,
                descriptor_set_layout,
                pipeline_layout,
                graphics_pipeline,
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
                textures,
                shadow_depth_format,
                shadow_render_pass,
                shadow_depth_image,
                shadow_depth_memory,
                shadow_depth_view,
                shadow_sampler,
                shadow_framebuffer,
                shadow_descriptor_set_layout,
                shadow_descriptor_sets,
                shadow_pipeline_layout,
                shadow_pipeline,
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
            mesh_infos,
        ))
    }

    fn recreate_swapchain(&mut self, display: &Display) -> Result<bool, RendererError> {
        let (w, h) = display.inner_size();
        if w == 0 || h == 0 {
            return Ok(false);
        }

        unsafe {
            self.device.device_wait_idle()?;
            for &fb in &self.framebuffers {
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
        }

        let old_swapchain = self.swapchain;
        let (swapchain, format, extent, images) = create_swapchain(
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
        self.swapchain_images = images;
        self.swapchain_image_views =
            create_swapchain_image_views(&self.device, &self.swapchain_images, self.swapchain_format)?;

        if self.msaa_samples != vk::SampleCountFlags::TYPE_1 {
            let (img, mem, view) = create_image_and_view(
                &self.instance,
                self.physical_device,
                &self.device,
                self.swapchain_extent,
                self.swapchain_format,
                self.msaa_samples,
                vk::ImageUsageFlags::TRANSIENT_ATTACHMENT | vk::ImageUsageFlags::COLOR_ATTACHMENT,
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
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
        )?;
        self.depth_image = depth_image;
        self.depth_memory = depth_memory;
        self.depth_view = depth_view;
        self.framebuffers = create_framebuffers(
            &self.device,
            self.render_pass,
            &self.swapchain_image_views,
            self.msaa_color_view,
            self.depth_view,
            self.swapchain_extent,
        )?;

        Ok(true)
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
                self.device.destroy_pipeline(self.graphics_pipeline, None);
                self.device.destroy_pipeline_layout(self.pipeline_layout, None);
            }
            let (pipeline_layout, graphics_pipeline) = create_main_pipeline(
                &self.device,
                self.render_pass,
                self.descriptor_set_layout,
                self.msaa_samples,
                shader,
            )?;
            self.pipeline_layout = pipeline_layout;
            self.graphics_pipeline = graphics_pipeline;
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
            self.device.destroy_image_view(self.skybox_cubemap.view, None);
            self.device.destroy_image(self.skybox_cubemap.image, None);
            self.device.free_memory(self.skybox_cubemap.memory, None);
        }
        self.skybox_cubemap.image = image;
        self.skybox_cubemap.memory = memory;
        self.skybox_cubemap.view = view;
        update_skybox_descriptor_sets(
            &self.device,
            &self.skybox_cubemap.descriptor_sets,
            view,
            self.skybox_cubemap.sampler,
            &self.frame_ubo_buffers,
        );
        self.skybox_has_cubemap = true;
        self.skybox_enabled = true;
        Ok(())
    }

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
        let rp_begin = vk::RenderPassBeginInfo::default()
            .render_pass(self.shadow_render_pass)
            .framebuffer(self.shadow_framebuffer)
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
            self.device
                .cmd_bind_vertex_buffers(cmd, 0, &[self.vertex_buffer], &[0]);
            self.device
                .cmd_bind_index_buffer(cmd, self.index_buffer, 0, vk::IndexType::UINT32);

            for (idx, info) in mesh_infos.iter().enumerate() {
                if info.index_count == 0 {
                    continue;
                }
                let model = self.last_mesh_matrices[idx].to_cols_array_2d();
                let pc = PushConstants {
                    model,
                    normal_cols: [[0.0; 4]; 3],
                    material_diffuse: [1.0, 1.0, 1.0, 0.0],
                };
                self.device.cmd_push_constants(
                    cmd,
                    self.shadow_pipeline_layout,
                    vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                    0,
                    bytemuck::bytes_of(&pc),
                );
                self.device
                    .cmd_draw_indexed(cmd, info.index_count, 1, info.first_index, 0, 0);
            }

            self.device.cmd_end_render_pass(cmd);
        }
    }

    fn render_frame(
        &mut self,
        display: &Display,
        shader: &Shader,
        camera: &Camera,
        scene: &Scene,
        scene_graph: &mut SceneGraph,
        cull_bvh: &mut CullBvh,
        mesh_infos: &[MeshRenderInfo],
    ) -> Result<RenderStats, RendererError> {
        let (win_w, win_h) = display.inner_size();
        if win_w == 0 || win_h == 0 {
            return Ok(RenderStats {
                total_objects: scene.meshes.len(),
                culled_objects: scene.meshes.len(),
                msaa_samples: self.msaa_samples.as_raw(),
                ..Default::default()
            });
        }
        if self.swapchain_dirty
            || win_w != self.swapchain_extent.width
            || win_h != self.swapchain_extent.height
        {
            if !self.recreate_swapchain(display)? {
                return Ok(RenderStats {
                    total_objects: scene.meshes.len(),
                    culled_objects: scene.meshes.len(),
                    msaa_samples: self.msaa_samples.as_raw(),
                    ..Default::default()
                });
            }
            self.swapchain_dirty = false;
        }

        self.ensure_shader(shader)?;

        let frame = self.current_frame;
        unsafe {
            self.device
                .wait_for_fences(&[self.in_flight_fences[frame]], true, u64::MAX)?;
        }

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
                    if !self.recreate_swapchain(display)? {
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

        // Detect mesh matrix updates (e.g. movable Torus) and sync scene graph + BVH + normal matrices.
        let mut meshes_moved = false;
        for (idx, mesh) in scene.meshes.iter().enumerate() {
            let current = *mesh.matrix.borrow();
            if self.last_mesh_matrices.get(idx).copied() != Some(current) {
                if idx < self.last_mesh_matrices.len() {
                    self.last_mesh_matrices[idx] = current;
                    self.last_mesh_normal_cols[idx] = compute_normal_matrix_cols(current);
                }
                meshes_moved = true;
            }
        }
        if meshes_moved {
            scene_graph.sync_from_scene(scene);
            *cull_bvh = CullBvh::build(scene_graph, 16);
            self.cached_scene_bounds = scene_graph.compute_scene_bounds();
            self.shadow_dirty = true;
        }

        let scene_bounds = self.cached_scene_bounds;
        let light_pos = Vec3::new(30.0, 60.0, 20.0);
        let light_moved = self.last_light_pos.distance(light_pos) > 0.001;
        let light_space_matrix = fit_directional_shadow_matrix(camera, &scene_bounds, light_pos);

        let uniforms = FrameUniforms {
            projection: camera.projection_matrix,
            view: camera.modelview_matrix,
            light_space_matrix: light_space_matrix.to_cols_array_2d(),
            light_pos: [light_pos.x, light_pos.y, light_pos.z, 1.0],
        };
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytemuck::bytes_of(&uniforms).as_ptr(),
                self.frame_ubo_mapped[frame],
                std::mem::size_of::<FrameUniforms>(),
            );
        }

        let need_shadow_pass =
            self.shadow_dirty || light_moved || self.last_light_space_matrix != light_space_matrix;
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
        cull_bvh.collect_visible_into(&frustum, &mut self.cull_scratch, &mut self.visible_meshes);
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
            .framebuffer(self.framebuffers[image_index as usize])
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

        unsafe {
            self.device.begin_command_buffer(cmd, &begin_info)?;
            if need_shadow_pass {
                self.record_shadow_pass(cmd, frame, mesh_infos);
            }
            self.device
                .cmd_begin_render_pass(cmd, &rp_begin, vk::SubpassContents::INLINE);
            self.device.cmd_set_viewport(cmd, 0, &[viewport]);
            self.device.cmd_set_scissor(cmd, 0, &[scissor]);

            self.device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.graphics_pipeline);
            self.device
                .cmd_bind_vertex_buffers(cmd, 0, &[self.vertex_buffer], &[0]);
            self.device
                .cmd_bind_index_buffer(cmd, self.index_buffer, 0, vk::IndexType::UINT32);

            let mut last_bound_tex_idx: Option<usize> = None;
            let tex_len = self.textures.len();
            for &mesh_idx in &self.visible_meshes {
                let info = &mesh_infos[mesh_idx];
                if info.index_count == 0 {
                    continue;
                }
                draw_calls += 1;
                visible_indices += info.index_count as usize;

                let tex_idx = info.texture_index.min(tex_len - 1);
                if last_bound_tex_idx != Some(tex_idx) {
                    let tex = &self.textures[tex_idx];
                    self.device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        self.pipeline_layout,
                        0,
                        &[tex.descriptor_sets[frame]],
                        &[],
                    );
                    last_bound_tex_idx = Some(tex_idx);
                }

                let pc = PushConstants {
                    model: self.last_mesh_matrices[mesh_idx].to_cols_array_2d(),
                    normal_cols: self.last_mesh_normal_cols[mesh_idx],
                    material_diffuse: info.material_diffuse,
                };
                self.device.cmd_push_constants(
                    cmd,
                    self.pipeline_layout,
                    vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                    0,
                    bytemuck::bytes_of(&pc),
                );
                self.device
                    .cmd_draw_indexed(cmd, info.index_count, 1, info.first_index, 0, 0);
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
                self.device.cmd_draw_indexed(
                    cmd,
                    SKYBOX_CUBE_INDICES.len() as u32,
                    1,
                    0,
                    0,
                    0,
                );
            }

            self.device.cmd_end_render_pass(cmd);
            self.device.end_command_buffer(cmd)?;
        }

        let wait_semaphores = [self.image_available_semaphores[frame]];
        let wait_stages = [vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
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
        let total_objects = scene.meshes.len();
        Ok(RenderStats {
            visible_objects: draw_calls,
            total_objects,
            culled_objects: total_objects.saturating_sub(draw_calls),
            draw_calls,
            visible_triangles: visible_indices / 3,
            cpu_frame_ms,
            shadow_pass_rendered: need_shadow_pass,
            msaa_samples: self.msaa_samples.as_raw(),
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
            self.device.destroy_framebuffer(self.shadow_framebuffer, None);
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

            self.device.destroy_pipeline(self.skybox_pipeline, None);
            self.device
                .destroy_pipeline_layout(self.skybox_pipeline_layout, None);
            self.device
                .destroy_descriptor_set_layout(self.skybox_descriptor_set_layout, None);
            self.device.destroy_sampler(self.skybox_cubemap.sampler, None);
            self.device.destroy_image_view(self.skybox_cubemap.view, None);
            self.device.destroy_image(self.skybox_cubemap.image, None);
            self.device.free_memory(self.skybox_cubemap.memory, None);
            self.device.destroy_buffer(self.skybox_index_buffer, None);
            self.device.free_memory(self.skybox_index_memory, None);
            self.device.destroy_buffer(self.skybox_vertex_buffer, None);
            self.device.free_memory(self.skybox_vertex_memory, None);

            for tex in &self.textures {
                self.device.destroy_image_view(tex.view, None);
                self.device.destroy_image(tex.image, None);
                self.device.free_memory(tex.memory, None);
            }
            self.device.destroy_sampler(self.shared_sampler, None);
            self.device.destroy_descriptor_pool(self.descriptor_pool, None);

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

            self.device.destroy_pipeline(self.graphics_pipeline, None);
            self.device
                .destroy_pipeline_layout(self.pipeline_layout, None);
            self.device
                .destroy_descriptor_set_layout(self.descriptor_set_layout, None);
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
        1.0, 0.0, 0.0, 0.0,
        0.0, -1.0, 0.0, 0.0,
        0.0, 0.0, 0.5, 0.0,
        0.0, 0.0, 0.5, 1.0,
    ]);

    clip * light_proj * light_view
}

/// Vulkan-backed 3D renderer owning the `Scene`, `SceneGraph`, BVH cull tree,
/// GPU buffers/textures, and directional shadow pass.
pub struct Renderer {
    pub scene: Scene,
    scene_graph: RefCell<SceneGraph>,
    cull_bvh: RefCell<CullBvh>,
    mesh_infos: Vec<MeshRenderInfo>,
    vulkan: RefCell<VulkanState>,
    last_stats: RefCell<RenderStats>,
}

impl Renderer {
    /// Create a new Vulkan renderer from a `Scene`.
    pub fn new(display: &Display, scene: Scene) -> Result<Self, RendererError> {
        if scene.meshes.is_empty() {
            return Err(RendererError::EmptySceneError);
        }
        let shader = Shader::default_vulkan()?;
        let scene_graph = SceneGraph::from_scene(&scene);
        let cull_bvh = CullBvh::build(&scene_graph, 16);
        let (mut vulkan, mesh_infos) = VulkanState::new(display, &scene, &shader)?;
        vulkan.cached_scene_bounds = scene_graph.compute_scene_bounds();
        let initial_stats = RenderStats {
            total_objects: scene.meshes.len(),
            msaa_samples: vulkan.msaa_samples.as_raw(),
            ..Default::default()
        };

        Ok(Self {
            scene,
            scene_graph: RefCell::new(scene_graph),
            cull_bvh: RefCell::new(cull_bvh),
            mesh_infos,
            vulkan: RefCell::new(vulkan),
            last_stats: RefCell::new(initial_stats),
        })
    }

    /// Per-frame rendering and visibility culling statistics from the last rendered frame.
    pub fn stats(&self) -> RenderStats {
        *self.last_stats.borrow()
    }

    /// Aggregate world-space bounding sphere of the loaded scene.
    pub fn scene_bounds(&self) -> BoundingSphere {
        self.vulkan.borrow().cached_scene_bounds
    }

    /// Enable or disable skybox rendering.
    pub fn set_skybox_enabled(&self, enabled: bool) {
        self.vulkan.borrow_mut().skybox_enabled = enabled;
    }

    /// Returns whether skybox rendering is currently enabled.
    pub fn is_skybox_enabled(&self) -> bool {
        self.vulkan.borrow().skybox_enabled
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
        self.vulkan.borrow_mut().set_skybox_cubemap(size, &packed)
    }

    /// Switch back to the built-in procedural atmospheric skybox shader.
    pub fn use_procedural_skybox(&self) {
        let mut vk_state = self.vulkan.borrow_mut();
        vk_state.skybox_has_cubemap = false;
        vk_state.skybox_enabled = true;
    }

    /// Look up a `Mesh` by name.
    pub fn get_mesh(&self, name: &str) -> Result<&Mesh, Error> {
        for mesh in &self.scene.meshes {
            if mesh.name == name {
                return Ok(mesh);
            }
        }
        Err(Error::new(ErrorKind::NotFound, "Unable to load mesh"))
    }

    /// Render the scene using the provided `Shader` and `Camera`.
    pub fn render(
        &self,
        display: &Display,
        shader: &Shader,
        camera: &Camera,
    ) -> Result<(), RendererError> {
        let mut vulkan = self.vulkan.borrow_mut();
        let mut graph = self.scene_graph.borrow_mut();
        let mut bvh = self.cull_bvh.borrow_mut();
        let stats = vulkan.render_frame(
            display,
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

fn find_memory_type(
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

fn begin_single_time_commands(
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

fn end_single_time_commands(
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
    copy_buffer(device, command_pool, graphics_queue, staging_buf, buffer, size)?;
    unsafe {
        device.destroy_buffer(staging_buf, None);
        device.free_memory(staging_mem, None);
    }
    Ok((buffer, memory))
}

fn copy_buffer(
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
) -> Result<(vk::SwapchainKHR, vk::Format, vk::Extent2D, Vec<vk::Image>), RendererError> {
    let caps = unsafe {
        surface_loader.get_physical_device_surface_capabilities(physical_device, surface)?
    };
    let formats = unsafe {
        surface_loader.get_physical_device_surface_formats(physical_device, surface)?
    };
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
            width: win_w
                .max(1)
                .clamp(caps.min_image_extent.width.max(1), caps.max_image_extent.width.max(1)),
            height: win_h
                .max(1)
                .clamp(caps.min_image_extent.height.max(1), caps.max_image_extent.height.max(1)),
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

    let info = vk::SwapchainCreateInfoKHR::default()
        .surface(surface)
        .min_image_count(image_count)
        .image_format(chosen_format.format)
        .image_color_space(chosen_format.color_space)
        .image_extent(extent)
        .image_array_layers(1)
        .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT)
        .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
        .pre_transform(caps.current_transform)
        .composite_alpha(composite_alpha)
        .present_mode(present_mode)
        .clipped(true)
        .old_swapchain(old_swapchain);

    let swapchain = unsafe { swapchain_loader.create_swapchain(&info, None)? };
    let images = unsafe { swapchain_loader.get_swapchain_images(swapchain)? };
    Ok((swapchain, chosen_format.format, extent, images))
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

fn find_depth_format(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
) -> Result<vk::Format, RendererError> {
    for format in [
        vk::Format::D32_SFLOAT,
        vk::Format::D32_SFLOAT_S8_UINT,
        vk::Format::D24_UNORM_S8_UINT,
    ] {
        let props = unsafe { instance.get_physical_device_format_properties(physical_device, format) };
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

fn create_main_render_pass(
    device: &ash::Device,
    color_format: vk::Format,
    depth_format: vk::Format,
    msaa_samples: vk::SampleCountFlags,
) -> Result<vk::RenderPass, RendererError> {
    let use_msaa = msaa_samples != vk::SampleCountFlags::TYPE_1;
    let color_ref = [vk::AttachmentReference::default()
        .attachment(0)
        .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
    let depth_ref = vk::AttachmentReference::default()
        .attachment(1)
        .layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
    let resolve_ref = [vk::AttachmentReference::default()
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
            vk::AttachmentDescription::default()
                .format(color_format)
                .samples(msaa_samples)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::DONT_CARE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL),
            vk::AttachmentDescription::default()
                .format(depth_format)
                .samples(msaa_samples)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::DONT_CARE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .final_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
            vk::AttachmentDescription::default()
                .format(color_format)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::DONT_CARE)
                .store_op(vk::AttachmentStoreOp::STORE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .final_layout(vk::ImageLayout::PRESENT_SRC_KHR),
        ];
        let subpasses = [vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&color_ref)
            .depth_stencil_attachment(&depth_ref)
            .resolve_attachments(&resolve_ref)];
        let info = vk::RenderPassCreateInfo::default()
            .attachments(&attachments)
            .subpasses(&subpasses)
            .dependencies(&dependencies);
        Ok(unsafe { device.create_render_pass(&info, None)? })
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
                .final_layout(vk::ImageLayout::PRESENT_SRC_KHR),
            vk::AttachmentDescription::default()
                .format(depth_format)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::DONT_CARE)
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

fn create_framebuffers(
    device: &ash::Device,
    render_pass: vk::RenderPass,
    swapchain_views: &[vk::ImageView],
    msaa_color_view: Option<vk::ImageView>,
    depth_view: vk::ImageView,
    extent: vk::Extent2D,
) -> Result<Vec<vk::Framebuffer>, RendererError> {
    let mut fbs = Vec::with_capacity(swapchain_views.len());
    for &sv in swapchain_views {
        let fb = if let Some(msaa_cv) = msaa_color_view {
            let attachments = [msaa_cv, depth_view, sv];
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
    ];
    let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
    Ok(unsafe { device.create_descriptor_set_layout(&info, None)? })
}

fn create_shader_module(
    device: &ash::Device,
    words: &[u32],
) -> Result<vk::ShaderModule, RendererError> {
    let info = vk::ShaderModuleCreateInfo::default().code(words);
    Ok(unsafe { device.create_shader_module(&info, None)? })
}

fn create_main_pipeline(
    device: &ash::Device,
    render_pass: vk::RenderPass,
    descriptor_set_layout: vk::DescriptorSetLayout,
    msaa_samples: vk::SampleCountFlags,
    shader: &Shader,
) -> Result<(vk::PipelineLayout, vk::Pipeline), RendererError> {
    let vert_mod = create_shader_module(device, &shader.vertex_spv)?;
    let frag_mod = create_shader_module(device, &shader.fragment_spv)?;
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
        .stride(std::mem::size_of::<Vertex8f32>() as u32)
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
            .format(vk::Format::R32G32B32_SFLOAT)
            .offset(12),
        vk::VertexInputAttributeDescription::default()
            .binding(0)
            .location(2)
            .format(vk::Format::R32G32_SFLOAT)
            .offset(24),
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

    let multisampling = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(msaa_samples);

    let color_blend_attachment = [vk::PipelineColorBlendAttachmentState::default()
        .color_write_mask(vk::ColorComponentFlags::RGBA)
        .blend_enable(false)];
    let color_blending = vk::PipelineColorBlendStateCreateInfo::default()
        .attachments(&color_blend_attachment);

    let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(true)
        .depth_compare_op(vk::CompareOp::LESS);

    let set_layouts = [descriptor_set_layout];
    let push_ranges = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)
        .offset(0)
        .size(std::mem::size_of::<PushConstants>() as u32)];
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
    shader: &Shader,
) -> Result<(vk::PipelineLayout, vk::Pipeline), RendererError> {
    let vert_mod = create_shader_module(device, &shader.shadow_vertex_spv)?;
    let entry_name = CString::new("main").unwrap();
    let stages = [vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::VERTEX)
        .module(vert_mod)
        .name(&entry_name)];

    let binding_desc = [vk::VertexInputBindingDescription::default()
        .binding(0)
        .stride(std::mem::size_of::<Vertex8f32>() as u32)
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
    let pipeline_set_layouts = [shadow_ds_layout];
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
        shader,
    )?;

    Ok((shadow_ds_layout, shadow_ds_sets, shadow_pipeline_layout, shadow_pipeline))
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
                let resized =
                    image::imageops::resize(&rgba, size, size, image::imageops::FilterType::Triangle);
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
    let image_size = packed_faces_rgba.len() as vk::DeviceSize;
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
        std::ptr::copy_nonoverlapping(packed_faces_rgba.as_ptr(), ptr, packed_faces_rgba.len());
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

    let cmd = begin_single_time_commands(device, command_pool)?;
    let range = vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: 1,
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

    let region = vk::BufferImageCopy::default()
        .image_subresource(vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 6,
        })
        .image_extent(vk::Extent3D {
            width: size,
            height: size,
            depth: 1,
        });
    unsafe {
        device.cmd_copy_buffer_to_image(
            cmd,
            staging_buf,
            image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[region],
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
        .max_lod(1.0)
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
    })
}

struct DecodedRgba {
    width: u32,
    height: u32,
    pixels: Vec<u8>,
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
                eprintln!("Warning: skipping unreadable texture '{}': {}", blob.name, e);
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
    frame_ubo_buffers: &[vk::Buffer; MAX_FRAMES_IN_FLIGHT],
    inputs: &[DecodedRgba],
) -> Result<Vec<VulkanTexture>, RendererError> {
    if inputs.is_empty() {
        return Ok(Vec::new());
    }

    let format = vk::Format::R8G8B8A8_SRGB;
    let fmt_props = unsafe { instance.get_physical_device_format_properties(physical_device, format) };
    let supports_linear_blit = fmt_props
        .optimal_tiling_features
        .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR);

    struct PendingTexture {
        width: u32,
        height: u32,
        mip_levels: u32,
        staging_buf: vk::Buffer,
        staging_mem: vk::DeviceMemory,
        image: vk::Image,
        memory: vk::DeviceMemory,
    }

    let mut pending = Vec::with_capacity(inputs.len());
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
    let shadow_info = [vk::DescriptorImageInfo::default()
        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .image_view(shadow_view)
        .sampler(shadow_sampler)];

    for p in pending {
        unsafe {
            device.destroy_buffer(p.staging_buf, None);
            device.free_memory(p.staging_mem, None);
        }

        let view_info = vk::ImageViewCreateInfo::default()
            .image(p.image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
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

        let diffuse_info = [vk::DescriptorImageInfo::default()
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .image_view(view)
            .sampler(shared_sampler)];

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
                    .image_info(&diffuse_info),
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
            ];
            unsafe { device.update_descriptor_sets(&writes, &[]) };
        }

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

// ---------------------------------------------------------------------------
// C FFI exports
// ---------------------------------------------------------------------------

#[cfg(feature = "sqlite")]
#[no_mangle]
pub extern "C" fn create_renderer_from_db_loader(
    dbloader: *const DBLoader,
    display: *const Display,
) -> Box<Renderer> {
    assert!(!dbloader.is_null(), "dbloader pointer must not be null");
    assert!(!display.is_null(), "display pointer must not be null");
    let dbloader = unsafe { &*dbloader };
    let display = unsafe { &*display };
    let scene = dbloader
        .load_scene()
        .expect("Unable to load scene from SQLite");
    let renderer = Renderer::new(display, scene).expect("Unable to create renderer");
    Box::new(renderer)
}

#[cfg(not(feature = "sqlite"))]
#[no_mangle]
pub extern "C" fn create_renderer_from_db_loader(
    _dbloader: *const libc::c_void,
    _display: *const Display,
) -> Box<Renderer> {
    panic!("The SQLite feature is not enabled");
}

fn renderer_from_scene_file<F>(
    file: *const libc::c_char,
    display: *const Display,
    kind: &str,
    load: F,
) -> Box<Renderer>
where
    F: FnOnce(String) -> Result<Scene, crate::scene::SceneError>,
{
    assert!(!display.is_null(), "display pointer must not be null");
    let display = unsafe { &*display };
    let filename = crate::cstr_to_string(file, "file");
    let scene = load(filename.clone())
        .unwrap_or_else(|e| panic!("Unable to load {} {}: {:?}", kind, filename, e));
    let renderer = Renderer::new(display, scene).expect("Unable to create renderer");
    Box::new(renderer)
}

#[no_mangle]
pub extern "C" fn create_renderer_from_compressed_binary(
    file: *const libc::c_char,
    display: *const Display,
) -> Box<Renderer> {
    renderer_from_scene_file(
        file,
        display,
        "compressed binary file",
        Scene::from_compressed_binary_file,
    )
}

#[no_mangle]
pub extern "C" fn create_renderer_from_binary(
    file: *const libc::c_char,
    display: *const Display,
) -> Box<Renderer> {
    renderer_from_scene_file(file, display, "binary file", Scene::from_binary_file)
}

/// `extern Renderer create_renderer_from_obj(const char* filename, Display display);`
#[no_mangle]
pub extern "C" fn create_renderer_from_obj(
    file: *const libc::c_char,
    display: *const Display,
) -> Box<Renderer> {
    renderer_from_scene_file(file, display, "OBJ file", Scene::from_obj_file)
}

/// `extern void renderer_set_skybox_enabled(Renderer renderer, bool enabled);`
#[no_mangle]
pub extern "C" fn renderer_set_skybox_enabled(renderer: *const Renderer, enabled: bool) {
    if let Some(renderer) = unsafe { renderer.as_ref() } {
        renderer.set_skybox_enabled(enabled);
    }
}

/// `extern bool renderer_is_skybox_enabled(Renderer renderer);`
#[no_mangle]
pub extern "C" fn renderer_is_skybox_enabled(renderer: *const Renderer) -> bool {
    unsafe { renderer.as_ref() }.is_some_and(Renderer::is_skybox_enabled)
}

#[no_mangle]
pub extern "C" fn free_renderer(ptr: *mut Renderer) {
    if !ptr.is_null() {
        let box_ptr: Box<Renderer> = unsafe { Box::from_raw(ptr) };
        drop(box_ptr);
    }
}

#[no_mangle]
pub extern "C" fn render(
    renderer: *const Renderer,
    shader: *const Shader,
    camera: *const Camera,
    display: *const Display,
) {
    assert!(!renderer.is_null(), "renderer pointer must not be null");
    assert!(!shader.is_null(), "shader pointer must not be null");
    assert!(!camera.is_null(), "camera pointer must not be null");
    assert!(!display.is_null(), "display pointer must not be null");
    let renderer = unsafe { &*renderer };
    let shader = unsafe { &*shader };
    let camera = unsafe { &*camera };
    let display = unsafe { &*display };
    if let Err(e) = renderer.render(display, shader, camera) {
        panic!("Vulkan render failed: {:?}", e);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
