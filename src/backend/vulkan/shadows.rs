// Copyright(C) 2016-2026 Chris Liebert
// Cascaded directional and local-light shadow map helpers.

use super::*;

/// Returns `(half_width, half_height)` of the camera frustum at view depth `d`.
/// For orthographic cameras, extents are constant (`1 / |p00|`, `1 / |p11|`).
#[inline]
fn frustum_half_extents(camera: &Camera, d: f32) -> (f32, f32) {
    let p = camera.projection_matrix;
    let p11 = if p[1][1] != 0.0 { p[1][1] } else { 2.4142 };
    let p00 = if p[0][0] != 0.0 { p[0][0] } else { 1.358 };
    if camera.is_orthographic() {
        (1.0 / p00.abs(), 1.0 / p11.abs())
    } else {
        (d / p00, d / p11)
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
        let mut r = 10.0f32;
        for d in [near_dist, shadow_dist] {
            let (w, h) = frustum_half_extents(camera, d);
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
    for (i, slot) in out.iter_mut().enumerate().take(count) {
        let t1 = (i + 1) as f32 / count as f32;
        let end = if i + 1 == count {
            far
        } else {
            0.5 * (far * t1) + 0.5 * (near * (far / near).powf(t1))
        };
        *slot = [start, end];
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
    let mut corners = [Vec3::ZERO; 8];
    let mut n = 0;
    for d in [near_dist, far_dist] {
        let (w, h) = frustum_half_extents(camera, d);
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
pub(super) fn create_shadow_cascade_resources(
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
    layers.div_ceil(6) * 6
}

/// Creates the local (point/spot) shadow cube-array atlas: image, device memory,
/// a `CUBE_ARRAY` sampling view, and per-layer 2D views (B-089).
/// Transitions newly created depth array/cube images from `UNDEFINED` to
/// `SHADER_READ_ONLY_OPTIMAL` so frames that bind them without rendering into
/// every layer never trigger invalid-layout hazards.
pub(super) fn transition_depth_layers_to_shader_read(
    device: &ash::Device,
    command_pool: vk::CommandPool,
    graphics_queue: vk::Queue,
    images: &[vk::Image],
    layer_count: u32,
) -> Result<(), RendererError> {
    if images.is_empty() || layer_count == 0 {
        return Ok(());
    }
    let alloc_info = vk::CommandBufferAllocateInfo::default()
        .command_pool(command_pool)
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(1);
    let cmd = unsafe { device.allocate_command_buffers(&alloc_info)? }[0];
    let begin_info =
        vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
    unsafe {
        device.begin_command_buffer(cmd, &begin_info)?;
        let barriers: Vec<vk::ImageMemoryBarrier<'_>> = images
            .iter()
            .filter(|&&img| img != vk::Image::null())
            .map(|&img| {
                vk::ImageMemoryBarrier::default()
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(img)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::DEPTH,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count,
                    })
                    .src_access_mask(vk::AccessFlags::empty())
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)
            })
            .collect();
        if !barriers.is_empty() {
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
        device.end_command_buffer(cmd)?;
        let submit = [vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd))];
        device.queue_submit(graphics_queue, &submit, vk::Fence::null())?;
        device.queue_wait_idle(graphics_queue)?;
        device.free_command_buffers(command_pool, std::slice::from_ref(&cmd));
    }
    Ok(())
}

pub(super) fn create_local_shadow_resources(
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

pub(super) fn create_shadow_render_pass(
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

pub(super) fn create_shadow_graphics_pipeline(
    device: &ash::Device,
    shadow_render_pass: vk::RenderPass,
    shadow_ds_layout: vk::DescriptorSetLayout,
    skin_set_layout: vk::DescriptorSetLayout,
    shader: &Shader,
) -> Result<(vk::PipelineLayout, vk::Pipeline, vk::Pipeline), RendererError> {
    let vert_mod = create_shader_module(device, &shader.shadow_vertex_spv)?;
    let entry_name = c"main";
    let stages = [vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::VERTEX)
        .module(vert_mod)
        .name(entry_name)];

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

    // Disable face culling in the shadow pass so thin single-sided geometry
    // (e.g. canopies, foliage, umbrellas) matches hardware ray-query occlusion (GH #55).
    let rasterizer_back = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .line_width(1.0)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .depth_bias_enable(true)
        .depth_bias_constant_factor(1.25)
        .depth_bias_slope_factor(1.75);
    let rasterizer_none = vk::PipelineRasterizationStateCreateInfo::default()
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

    let pipeline_info = [
        vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&input_assembly)
            .viewport_state(&viewport_state)
            .rasterization_state(&rasterizer_back)
            .multisample_state(&multisampling)
            .color_blend_state(&color_blending)
            .depth_stencil_state(&depth_stencil)
            .dynamic_state(&dynamic_state)
            .layout(shadow_pipeline_layout)
            .render_pass(shadow_render_pass)
            .subpass(0),
        vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&input_assembly)
            .viewport_state(&viewport_state)
            .rasterization_state(&rasterizer_none)
            .multisample_state(&multisampling)
            .color_blend_state(&color_blending)
            .depth_stencil_state(&depth_stencil)
            .dynamic_state(&dynamic_state)
            .layout(shadow_pipeline_layout)
            .render_pass(shadow_render_pass)
            .subpass(0),
    ];

    let shadow_pipelines = unsafe {
        device
            .create_graphics_pipelines(vk::PipelineCache::null(), &pipeline_info, None)
            .map_err(|(_, e)| RendererError::from(e))?
    };

    unsafe { device.destroy_shader_module(vert_mod, None) };
    Ok((shadow_pipeline_layout, shadow_pipelines[0], shadow_pipelines[1]))
}

pub(super) fn create_shadow_pipeline(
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

    let (shadow_pipeline_layout, shadow_pipeline, shadow_pipeline_double_sided) =
        create_shadow_graphics_pipeline(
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
        shadow_pipeline_double_sided,
    ))
}
