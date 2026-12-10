// Copyright(C) 2016-2026 Chris Liebert

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::io::{Error, ErrorKind};

use ash::vk;
use bytemuck::{Pod, Zeroable};
use frustum_query::frustum::Frustum;
use glam::{Mat4, Vec3};
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};

use crate::camera::Camera;
use crate::common::{BoundingSphere, Mesh, Vertex8f32};
#[cfg(feature = "sqlite")]
use crate::dbloader::DBLoader;
use crate::display::Display;
use crate::objloader::sanitize_png_bytes;
use crate::scene::Scene;
use crate::scenegraph::{CullBvh, SceneGraph};
use crate::shader::{Shader, ShaderError};

const SHADOW_MAP_SIZE: u32 = 2048;
const MAX_TEXTURES: u32 = 1024;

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
    material_diffuse: [f32; 4],
}

#[derive(Clone, Debug)]
struct MeshRenderInfo {
    first_index: u32,
    index_count: u32,
    material_index: usize,
    texture_index: usize,
    has_custom_texture: bool,
}

#[derive(Clone, Copy)]
struct VulkanTexture {
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    descriptor_set: vk::DescriptorSet,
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

    depth_format: vk::Format,
    depth_image: vk::Image,
    depth_memory: vk::DeviceMemory,
    depth_view: vk::ImageView,

    render_pass: vk::RenderPass,
    descriptor_set_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    graphics_pipeline: vk::Pipeline,

    command_pool: vk::CommandPool,
    command_buffer: vk::CommandBuffer,

    image_available_semaphore: vk::Semaphore,
    render_finished_semaphore: vk::Semaphore,
    in_flight_fence: vk::Fence,

    vertex_buffer: vk::Buffer,
    vertex_memory: vk::DeviceMemory,
    index_buffer: vk::Buffer,
    index_memory: vk::DeviceMemory,

    frame_ubo_buffer: vk::Buffer,
    frame_ubo_memory: vk::DeviceMemory,
    frame_ubo_mapped: *mut u8,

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
    shadow_descriptor_set: vk::DescriptorSet,
    shadow_pipeline_layout: vk::PipelineLayout,
    shadow_pipeline: vk::Pipeline,

    shadow_dirty: bool,
    swapchain_dirty: bool,
    last_light_pos: Vec3,
    last_light_space_matrix: Mat4,
    last_mesh_matrices: Vec<Mat4>,
    active_shader_name: String,
    active_shader_vert_len: usize,
    active_shader_frag_len: usize,
}

impl VulkanState {
    fn new(
        display: &Display,
        scene: &Scene,
        shader: &Shader,
    ) -> Result<(Self, Vec<MeshRenderInfo>), RendererError> {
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

        let device_extensions = [ash::khr::swapchain::NAME.as_ptr()];
        let device_create_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_create_info)
            .enabled_extension_names(&device_extensions);

        let device = unsafe { instance.create_device(physical_device, &device_create_info, None)? };
        let graphics_queue = unsafe { device.get_device_queue(queue_family_index, 0) };

        let swapchain_loader = ash::khr::swapchain::Device::new(&instance, &device);
        let (win_w, win_h) = display.inner_size();
        let (swapchain, swapchain_format, swapchain_extent, swapchain_images) =
            create_swapchain(&surface_loader, &swapchain_loader, physical_device, surface, win_w, win_h, vk::SwapchainKHR::null())?;
        let swapchain_image_views = create_swapchain_image_views(&device, &swapchain_images, swapchain_format)?;

        let depth_format = find_depth_format(&instance, physical_device)?;
        let (depth_image, depth_memory, depth_view) = create_depth_resources(
            &instance,
            physical_device,
            &device,
            swapchain_extent,
            depth_format,
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
        )?;

        let render_pass = create_main_render_pass(&device, swapchain_format, depth_format)?;
        let framebuffers = create_framebuffers(
            &device,
            render_pass,
            &swapchain_image_views,
            depth_view,
            swapchain_extent,
        )?;

        let descriptor_set_layout = create_main_descriptor_set_layout(&device)?;
        let (pipeline_layout, graphics_pipeline) = create_main_pipeline(
            &device,
            render_pass,
            descriptor_set_layout,
            shader,
        )?;

        let command_pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(queue_family_index)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let command_pool = unsafe { device.create_command_pool(&command_pool_info, None)? };

        let cmd_alloc = vk::CommandBufferAllocateInfo::default()
            .command_pool(command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let command_buffer = unsafe { device.allocate_command_buffers(&cmd_alloc)?[0] };

        let semaphore_info = vk::SemaphoreCreateInfo::default();
        let fence_info = vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED);
        let image_available_semaphore = unsafe { device.create_semaphore(&semaphore_info, None)? };
        let render_finished_semaphore = unsafe { device.create_semaphore(&semaphore_info, None)? };
        let in_flight_fence = unsafe { device.create_fence(&fence_info, None)? };

        let ubo_size = std::mem::size_of::<FrameUniforms>() as vk::DeviceSize;
        let (frame_ubo_buffer, frame_ubo_memory) = create_buffer(
            &instance,
            physical_device,
            &device,
            ubo_size,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        let frame_ubo_mapped = unsafe {
            device.map_memory(frame_ubo_memory, 0, ubo_size, vk::MemoryMapFlags::empty())?
        } as *mut u8;

        let pool_sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(MAX_TEXTURES * 2),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(MAX_TEXTURES + 8),
        ];
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .pool_sizes(&pool_sizes)
            .max_sets(MAX_TEXTURES + 8);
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
            .max_anisotropy(1.0);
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
            shadow_descriptor_set,
            shadow_pipeline_layout,
            shadow_pipeline,
        ) = create_shadow_pipeline(
            &device,
            shadow_render_pass,
            descriptor_pool,
            frame_ubo_buffer,
            shader,
        )?;

        // Upload unified vertex and index buffers
        let mut all_vertices: Vec<Vertex8f32> = Vec::new();
        let mut all_indices: Vec<u32> = Vec::new();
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
        if all_vertices.is_empty() || all_indices.is_empty() {
            return Err(RendererError::EmptySceneError);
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

        // Upload textures (index 0 is always synthesized 1x1 white fallback)
        let mut textures: Vec<VulkanTexture> = Vec::new();
        let mut texture_by_name: HashMap<String, usize> = HashMap::new();

        let fallback_tex = upload_rgba_texture(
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
            frame_ubo_buffer,
            1,
            1,
            &[255, 255, 255, 255],
        )?;
        textures.push(fallback_tex);

        for blob in &scene.images {
            let decoded = image::load_from_memory(&blob.image).or_else(|orig_err| {
                if let Some(clean) = sanitize_png_bytes(&blob.image) {
                    image::load_from_memory(&clean)
                } else {
                    Err(orig_err)
                }
            });
            let rgba = match decoded {
                Ok(img) => img.to_rgba8(),
                Err(e) => {
                    eprintln!("Warning: skipping unreadable texture '{}': {}", blob.name, e);
                    continue;
                }
            };
            let (w, h) = rgba.dimensions();
            let idx = textures.len();
            let tex = upload_rgba_texture(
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
                frame_ubo_buffer,
                w,
                h,
                rgba.as_raw(),
            )?;
            textures.push(tex);
            texture_by_name.insert(blob.name.clone(), idx);
        }

        let mut mesh_infos = Vec::with_capacity(scene.meshes.len());
        for (i, mesh) in scene.meshes.iter().enumerate() {
            let (first_index, index_count) = mesh_ranges[i];
            let mat = scene.materials.get(mesh.material_index);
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
                material_index: mesh.material_index,
                texture_index: tex_idx,
                has_custom_texture,
            });
        }

        let initial_matrices: Vec<Mat4> = scene.meshes.iter().map(|m| *m.matrix.borrow()).collect();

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
                depth_format,
                depth_image,
                depth_memory,
                depth_view,
                render_pass,
                descriptor_set_layout,
                pipeline_layout,
                graphics_pipeline,
                command_pool,
                command_buffer,
                image_available_semaphore,
                render_finished_semaphore,
                in_flight_fence,
                vertex_buffer,
                vertex_memory,
                index_buffer,
                index_memory,
                frame_ubo_buffer,
                frame_ubo_memory,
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
                shadow_descriptor_set,
                shadow_pipeline_layout,
                shadow_pipeline,
                shadow_dirty: true,
                swapchain_dirty: false,
                last_light_pos: Vec3::ZERO,
                last_light_space_matrix: Mat4::IDENTITY,
                last_mesh_matrices: initial_matrices,
                active_shader_name: shader.name.clone(),
                active_shader_vert_len: shader.vertex_spv.len(),
                active_shader_frag_len: shader.fragment_spv.len(),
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

        self.swapchain = swapchain;
        self.swapchain_format = format;
        self.swapchain_extent = extent;
        self.swapchain_images = images;
        self.swapchain_image_views =
            create_swapchain_image_views(&self.device, &self.swapchain_images, self.swapchain_format)?;

        let (depth_image, depth_memory, depth_view) = create_depth_resources(
            &self.instance,
            self.physical_device,
            &self.device,
            self.swapchain_extent,
            self.depth_format,
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
        )?;
        self.depth_image = depth_image;
        self.depth_memory = depth_memory;
        self.depth_view = depth_view;
        self.framebuffers = create_framebuffers(
            &self.device,
            self.render_pass,
            &self.swapchain_image_views,
            self.depth_view,
            self.swapchain_extent,
        )?;

        Ok(true)
    }

    fn ensure_shader(&mut self, shader: &Shader) -> Result<(), RendererError> {
        if self.active_shader_name == shader.name
            && self.active_shader_vert_len == shader.vertex_spv.len()
            && self.active_shader_frag_len == shader.fragment_spv.len()
        {
            return Ok(());
        }
        unsafe {
            self.device.device_wait_idle()?;
            self.device.destroy_pipeline(self.graphics_pipeline, None);
            self.device.destroy_pipeline_layout(self.pipeline_layout, None);
        }
        let (pipeline_layout, graphics_pipeline) = create_main_pipeline(
            &self.device,
            self.render_pass,
            self.descriptor_set_layout,
            shader,
        )?;
        self.pipeline_layout = pipeline_layout;
        self.graphics_pipeline = graphics_pipeline;
        self.active_shader_name = shader.name.clone();
        self.active_shader_vert_len = shader.vertex_spv.len();
        self.active_shader_frag_len = shader.fragment_spv.len();
        Ok(())
    }

    fn render_shadow_pass(
        &self,
        scene: &Scene,
        mesh_infos: &[MeshRenderInfo],
    ) -> Result<(), RendererError> {
        let cmd = begin_single_time_commands(&self.device, self.command_pool)?;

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
                &[self.shadow_descriptor_set],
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
                let model = scene.meshes[idx].matrix.borrow().to_cols_array_2d();
                let pc = PushConstants {
                    model,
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

        end_single_time_commands(&self.device, self.command_pool, self.graphics_queue, cmd)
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
    ) -> Result<(), RendererError> {
        let (win_w, win_h) = display.inner_size();
        if win_w == 0 || win_h == 0 {
            return Ok(());
        }
        if self.swapchain_dirty
            || win_w != self.swapchain_extent.width
            || win_h != self.swapchain_extent.height
        {
            if !self.recreate_swapchain(display)? {
                return Ok(());
            }
            self.swapchain_dirty = false;
        }

        self.ensure_shader(shader)?;

        // Detect mesh matrix updates (e.g. movable Torus) and sync scene graph + BVH.
        let mut meshes_moved = false;
        for (idx, mesh) in scene.meshes.iter().enumerate() {
            let current = *mesh.matrix.borrow();
            if self.last_mesh_matrices.get(idx).copied() != Some(current) {
                if idx < self.last_mesh_matrices.len() {
                    self.last_mesh_matrices[idx] = current;
                }
                meshes_moved = true;
            }
        }
        if meshes_moved {
            scene_graph.sync_from_scene(scene);
            *cull_bvh = CullBvh::build(scene_graph, 16);
            self.shadow_dirty = true;
        }

        let scene_bounds = scene_graph.compute_scene_bounds();
        let light_pos = Vec3::new(30.0, 60.0, 20.0);
        let light_moved = self.last_light_pos.distance(light_pos) > 0.001;
        let light_space_matrix = fit_directional_shadow_matrix(camera, &scene_bounds, light_pos);

        unsafe {
            self.device
                .wait_for_fences(&[self.in_flight_fence], true, u64::MAX)?;
        }

        let uniforms = FrameUniforms {
            projection: camera.projection_matrix,
            view: camera.modelview_matrix,
            light_space_matrix: light_space_matrix.to_cols_array_2d(),
            light_pos: [light_pos.x, light_pos.y, light_pos.z, 1.0],
        };
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytemuck::bytes_of(&uniforms).as_ptr(),
                self.frame_ubo_mapped,
                std::mem::size_of::<FrameUniforms>(),
            );
        }

        if self.shadow_dirty || light_moved || self.last_light_space_matrix != light_space_matrix {
            self.render_shadow_pass(scene, mesh_infos)?;
            self.last_light_pos = light_pos;
            self.last_light_space_matrix = light_space_matrix;
            self.shadow_dirty = false;
        }

        let acquire = unsafe {
            self.swapchain_loader.acquire_next_image(
                self.swapchain,
                u64::MAX,
                self.image_available_semaphore,
                vk::Fence::null(),
            )
        };
        let image_index = match acquire {
            Ok((idx, suboptimal)) => {
                if suboptimal {
                    self.swapchain_dirty = true;
                }
                idx
            }
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                self.swapchain_dirty = true;
                let _ = self.recreate_swapchain(display)?;
                return Ok(());
            }
            Err(e) => return Err(RendererError::from(e)),
        };

        unsafe {
            self.device.reset_fences(&[self.in_flight_fence])?;
            self.device
                .reset_command_buffer(self.command_buffer, vk::CommandBufferResetFlags::empty())?;
        }

        let frustum = Frustum::from_modelview_and_projection_2d(
            &camera.modelview_matrix,
            &camera.projection_matrix,
        );
        let visible_meshes = cull_bvh.collect_visible(scene_graph, &frustum);

        let cmd = self.command_buffer;
        let begin_info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        let clear_values = [
            vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: [1.0, 0.8, 0.8, 1.0],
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

        unsafe {
            self.device.begin_command_buffer(cmd, &begin_info)?;
            self.device
                .cmd_begin_render_pass(cmd, &rp_begin, vk::SubpassContents::INLINE);
            self.device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.graphics_pipeline);
            self.device.cmd_set_viewport(cmd, 0, &[viewport]);
            self.device.cmd_set_scissor(cmd, 0, &[scissor]);
            self.device
                .cmd_bind_vertex_buffers(cmd, 0, &[self.vertex_buffer], &[0]);
            self.device
                .cmd_bind_index_buffer(cmd, self.index_buffer, 0, vk::IndexType::UINT32);

            for mesh_idx in visible_meshes {
                let info = &mesh_infos[mesh_idx];
                if info.index_count == 0 {
                    continue;
                }
                let mesh = &scene.meshes[mesh_idx];
                let diffuse = scene
                    .materials
                    .get(info.material_index)
                    .map(|m| m.diffuse)
                    .unwrap_or([0.8, 0.8, 0.8]);

                let tex = &self.textures[info.texture_index.min(self.textures.len() - 1)];
                self.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.pipeline_layout,
                    0,
                    &[tex.descriptor_set],
                    &[],
                );

                let pc = PushConstants {
                    model: mesh.matrix.borrow().to_cols_array_2d(),
                    material_diffuse: [
                        diffuse[0],
                        diffuse[1],
                        diffuse[2],
                        if info.has_custom_texture { 1.0 } else { 0.0 },
                    ],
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

            self.device.cmd_end_render_pass(cmd);
            self.device.end_command_buffer(cmd)?;
        }

        let wait_semaphores = [self.image_available_semaphore];
        let wait_stages = [vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
        let signal_semaphores = [self.render_finished_semaphore];
        let command_buffers = [self.command_buffer];
        let submit_info = vk::SubmitInfo::default()
            .wait_semaphores(&wait_semaphores)
            .wait_dst_stage_mask(&wait_stages)
            .command_buffers(&command_buffers)
            .signal_semaphores(&signal_semaphores);

        unsafe {
            self.device
                .queue_submit(self.graphics_queue, &[submit_info], self.in_flight_fence)?;
        }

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

        Ok(())
    }
}

impl Drop for VulkanState {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            if !self.frame_ubo_mapped.is_null() {
                self.device.unmap_memory(self.frame_ubo_memory);
                self.frame_ubo_mapped = std::ptr::null_mut();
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

            for tex in &self.textures {
                self.device.destroy_image_view(tex.view, None);
                self.device.destroy_image(tex.image, None);
                self.device.free_memory(tex.memory, None);
            }
            self.device.destroy_sampler(self.shared_sampler, None);
            self.device.destroy_descriptor_pool(self.descriptor_pool, None);

            self.device.destroy_buffer(self.frame_ubo_buffer, None);
            self.device.free_memory(self.frame_ubo_memory, None);
            self.device.destroy_buffer(self.index_buffer, None);
            self.device.free_memory(self.index_memory, None);
            self.device.destroy_buffer(self.vertex_buffer, None);
            self.device.free_memory(self.vertex_memory, None);

            self.device
                .destroy_semaphore(self.render_finished_semaphore, None);
            self.device
                .destroy_semaphore(self.image_available_semaphore, None);
            self.device.destroy_fence(self.in_flight_fence, None);
            self.device.destroy_command_pool(self.command_pool, None);

            for &fb in &self.framebuffers {
                self.device.destroy_framebuffer(fb, None);
            }
            for &iv in &self.swapchain_image_views {
                self.device.destroy_image_view(iv, None);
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
    let (shadow_center, sphere_radius, z_padding) = if has_bounds && scene_bounds.radius <= 100.0 {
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
        let (vulkan, mesh_infos) = VulkanState::new(display, &scene, &shader)?;

        Ok(Self {
            scene,
            scene_graph: RefCell::new(scene_graph),
            cull_bvh: RefCell::new(cull_bvh),
            mesh_infos,
            vulkan: RefCell::new(vulkan),
        })
    }

    /// Aggregate world-space bounding sphere of the loaded scene.
    pub fn scene_bounds(&self) -> BoundingSphere {
        self.scene_graph.borrow().compute_scene_bounds()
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
        vulkan.render_frame(
            display,
            shader,
            camera,
            &self.scene,
            &mut graph,
            &mut bvh,
            &self.mesh_infos,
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
        let name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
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

    let extent = if caps.current_extent.width != u32::MAX {
        caps.current_extent
    } else {
        vk::Extent2D {
            width: win_w.clamp(caps.min_image_extent.width, caps.max_image_extent.width),
            height: win_h.clamp(caps.min_image_extent.height, caps.max_image_extent.height),
        }
    };

    let mut image_count = (caps.min_image_count + 1).max(2);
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
        .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
        .present_mode(vk::PresentModeKHR::FIFO)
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

fn create_depth_resources(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    device: &ash::Device,
    extent: vk::Extent2D,
    format: vk::Format,
    usage: vk::ImageUsageFlags,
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
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(format)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::DEPTH,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        });
    let view = unsafe { device.create_image_view(&view_info, None)? };
    Ok((image, memory, view))
}

fn create_main_render_pass(
    device: &ash::Device,
    color_format: vk::Format,
    depth_format: vk::Format,
) -> Result<vk::RenderPass, RendererError> {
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
    let color_ref = [vk::AttachmentReference::default()
        .attachment(0)
        .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
    let depth_ref = vk::AttachmentReference::default()
        .attachment(1)
        .layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
    let subpasses = [vk::SubpassDescription::default()
        .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
        .color_attachments(&color_ref)
        .depth_stencil_attachment(&depth_ref)];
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
    let info = vk::RenderPassCreateInfo::default()
        .attachments(&attachments)
        .subpasses(&subpasses)
        .dependencies(&dependencies);
    Ok(unsafe { device.create_render_pass(&info, None)? })
}

fn create_framebuffers(
    device: &ash::Device,
    render_pass: vk::RenderPass,
    color_views: &[vk::ImageView],
    depth_view: vk::ImageView,
    extent: vk::Extent2D,
) -> Result<Vec<vk::Framebuffer>, RendererError> {
    let mut fbs = Vec::with_capacity(color_views.len());
    for &cv in color_views {
        let attachments = [cv, depth_view];
        let info = vk::FramebufferCreateInfo::default()
            .render_pass(render_pass)
            .attachments(&attachments)
            .width(extent.width)
            .height(extent.height)
            .layers(1);
        fbs.push(unsafe { device.create_framebuffer(&info, None)? });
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
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);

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

fn create_shadow_pipeline(
    device: &ash::Device,
    shadow_render_pass: vk::RenderPass,
    descriptor_pool: vk::DescriptorPool,
    frame_ubo_buffer: vk::Buffer,
    shader: &Shader,
) -> Result<
    (
        vk::DescriptorSetLayout,
        vk::DescriptorSet,
        vk::PipelineLayout,
        vk::Pipeline,
    ),
    RendererError,
> {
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

    let bindings = [vk::DescriptorSetLayoutBinding::default()
        .binding(2)
        .descriptor_count(1)
        .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
        .stage_flags(vk::ShaderStageFlags::VERTEX)];
    let ds_layout_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
    let shadow_ds_layout = unsafe { device.create_descriptor_set_layout(&ds_layout_info, None)? };

    let ds_layouts = [shadow_ds_layout];
    let ds_alloc = vk::DescriptorSetAllocateInfo::default()
        .descriptor_pool(descriptor_pool)
        .set_layouts(&ds_layouts);
    let shadow_ds = unsafe { device.allocate_descriptor_sets(&ds_alloc)?[0] };

    let ubo_info = [vk::DescriptorBufferInfo::default()
        .buffer(frame_ubo_buffer)
        .offset(0)
        .range(std::mem::size_of::<FrameUniforms>() as vk::DeviceSize)];
    let write = [vk::WriteDescriptorSet::default()
        .dst_set(shadow_ds)
        .dst_binding(2)
        .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
        .buffer_info(&ubo_info)];
    unsafe { device.update_descriptor_sets(&write, &[]) };

    let push_ranges = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)
        .offset(0)
        .size(std::mem::size_of::<PushConstants>() as u32)];
    let layout_info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(&ds_layouts)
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
    Ok((shadow_ds_layout, shadow_ds, shadow_pipeline_layout, shadow_pipeline))
}

#[allow(clippy::too_many_arguments)]
fn upload_rgba_texture(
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
    frame_ubo_buffer: vk::Buffer,
    width: u32,
    height: u32,
    rgba_pixels: &[u8],
) -> Result<VulkanTexture, RendererError> {
    let image_size = rgba_pixels.len() as vk::DeviceSize;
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
        std::ptr::copy_nonoverlapping(rgba_pixels.as_ptr(), ptr, rgba_pixels.len());
        device.unmap_memory(staging_mem);
    }

    let format = vk::Format::R8G8B8A8_SRGB;
    let fmt_props = unsafe { instance.get_physical_device_format_properties(physical_device, format) };
    let supports_linear_blit = fmt_props
        .optimal_tiling_features
        .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR);
    let mip_levels = if supports_linear_blit {
        (width.max(height) as f32).log2().floor() as u32 + 1
    } else {
        1
    };

    let image_info = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .extent(vk::Extent3D {
            width,
            height,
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

    transition_and_upload_mips(
        device,
        command_pool,
        graphics_queue,
        staging_buf,
        image,
        width,
        height,
        mip_levels,
    )?;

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
            level_count: mip_levels,
            base_array_layer: 0,
            layer_count: 1,
        });
    let view = unsafe { device.create_image_view(&view_info, None)? };

    let ds_layouts = [descriptor_set_layout];
    let ds_alloc = vk::DescriptorSetAllocateInfo::default()
        .descriptor_pool(descriptor_pool)
        .set_layouts(&ds_layouts);
    let descriptor_set = unsafe { device.allocate_descriptor_sets(&ds_alloc)?[0] };

    let diffuse_info = [vk::DescriptorImageInfo::default()
        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .image_view(view)
        .sampler(shared_sampler)];
    let shadow_info = [vk::DescriptorImageInfo::default()
        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .image_view(shadow_view)
        .sampler(shadow_sampler)];
    let ubo_info = [vk::DescriptorBufferInfo::default()
        .buffer(frame_ubo_buffer)
        .offset(0)
        .range(std::mem::size_of::<FrameUniforms>() as vk::DeviceSize)];

    let writes = [
        vk::WriteDescriptorSet::default()
            .dst_set(descriptor_set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&diffuse_info),
        vk::WriteDescriptorSet::default()
            .dst_set(descriptor_set)
            .dst_binding(1)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&shadow_info),
        vk::WriteDescriptorSet::default()
            .dst_set(descriptor_set)
            .dst_binding(2)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
            .buffer_info(&ubo_info),
    ];
    unsafe { device.update_descriptor_sets(&writes, &[]) };

    Ok(VulkanTexture {
        image,
        memory,
        view,
        descriptor_set,
    })
}

#[allow(clippy::too_many_arguments)]
fn transition_and_upload_mips(
    device: &ash::Device,
    command_pool: vk::CommandPool,
    graphics_queue: vk::Queue,
    staging_buffer: vk::Buffer,
    image: vk::Image,
    width: u32,
    height: u32,
    mip_levels: u32,
) -> Result<(), RendererError> {
    let cmd = begin_single_time_commands(device, command_pool)?;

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

    end_single_time_commands(device, command_pool, graphics_queue, cmd)
}

// ---------------------------------------------------------------------------
// C FFI exports
// ---------------------------------------------------------------------------

#[cfg(feature = "sqlite")]
#[no_mangle]
pub extern "C" fn create_renderer_from_db_loader(
    dbloader: &DBLoader,
    display: &Display,
) -> Box<Renderer> {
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
    _display: &Display,
) -> Box<Renderer> {
    panic!("The SQLite feature is not enabled");
}

#[no_mangle]
pub extern "C" fn create_renderer_from_compressed_binary(
    file: *const libc::c_char,
    display: &Display,
) -> Box<Renderer> {
    let filename = unsafe { CStr::from_ptr(file).to_string_lossy().into_owned() };
    let scene = Scene::from_compressed_binary_file(filename.clone())
        .unwrap_or_else(|e| panic!("Unable to load compressed binary file {}: {:?}", filename, e));
    let renderer = Renderer::new(display, scene).expect("Unable to create renderer");
    Box::new(renderer)
}

#[no_mangle]
pub extern "C" fn create_renderer_from_binary(
    file: *const libc::c_char,
    display: &Display,
) -> Box<Renderer> {
    let filename = unsafe { CStr::from_ptr(file).to_string_lossy().into_owned() };
    let scene = Scene::from_binary_file(filename.clone())
        .unwrap_or_else(|e| panic!("Unable to load binary file {}: {:?}", filename, e));
    let renderer = Renderer::new(display, scene).expect("Unable to create renderer");
    Box::new(renderer)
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
    renderer: &Renderer,
    shader: &Shader,
    camera: &Camera,
    display: &Display,
) {
    if let Err(e) = renderer.render(display, shader, camera) {
        panic!("Vulkan render failed: {:?}", e);
    }
}
