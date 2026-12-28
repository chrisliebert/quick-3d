// Copyright(C) 2016-2026 Chris Liebert
// Device selection, memory/buffer helpers, swapchain, and depth target setup.

use super::*;

// ---------------------------------------------------------------------------
// Vulkan helper functions
// ---------------------------------------------------------------------------

pub(super) fn pick_physical_device(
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

    candidates.sort_by_key(|c| std::cmp::Reverse(c.0));
    candidates
        .first()
        .map(|&(_, dev, q)| (dev, q))
        .ok_or_else(|| RendererError::VulkanError("no suitable Vulkan GPU/queue found".to_string()))
}

pub(super) fn pick_physical_device_headless(
    instance: &ash::Instance,
    preference: crate::capture::HeadlessAdapter,
) -> Result<(vk::PhysicalDevice, u32, String), RendererError> {
    let devices = unsafe { instance.enumerate_physical_devices()? };
    if devices.is_empty() {
        return Err(RendererError::VulkanError(
            "no Vulkan physical devices found".to_string(),
        ));
    }

    let mut candidates: Vec<(i32, vk::PhysicalDevice, u32, String)> = Vec::new();
    for dev in devices {
        let props = unsafe { instance.get_physical_device_properties(dev) };
        let name = unsafe { std::ffi::CStr::from_ptr(props.device_name.as_ptr()) }
            .to_string_lossy()
            .to_string();
        let qfams = unsafe { instance.get_physical_device_queue_family_properties(dev) };
        let q_idx = qfams.iter().enumerate().position(|(_, q)| {
            q.queue_flags.contains(vk::QueueFlags::GRAPHICS)
                && q.queue_flags.contains(vk::QueueFlags::COMPUTE)
                && q.queue_flags.contains(vk::QueueFlags::TRANSFER)
        });
        let q_idx = q_idx.or_else(|| {
            qfams
                .iter()
                .position(|q| q.queue_flags.contains(vk::QueueFlags::GRAPHICS))
        });
        if let Some(idx) = q_idx {
            let is_software = props.device_type == vk::PhysicalDeviceType::CPU
                || name.to_ascii_lowercase().contains("llvmpipe")
                || name.to_ascii_lowercase().contains("lavapipe")
                || name.to_ascii_lowercase().contains("swiftshader");
            let mut score = match (preference, props.device_type, is_software) {
                (crate::capture::HeadlessAdapter::Software, _, true) => 2000,
                (crate::capture::HeadlessAdapter::Software, vk::PhysicalDeviceType::VIRTUAL_GPU, _) => 1200,
                (crate::capture::HeadlessAdapter::Software, vk::PhysicalDeviceType::INTEGRATED_GPU, _) => 400,
                (crate::capture::HeadlessAdapter::Software, vk::PhysicalDeviceType::DISCRETE_GPU, _) => 300,
                (_, vk::PhysicalDeviceType::DISCRETE_GPU, false) => 1000,
                (_, vk::PhysicalDeviceType::INTEGRATED_GPU, false) => 500,
                (_, vk::PhysicalDeviceType::VIRTUAL_GPU, _) => 200,
                _ => 50,
            };
            if !matches!(preference, crate::capture::HeadlessAdapter::Software)
                && name.contains("Direct3D12")
            {
                score -= 250;
            }
            candidates.push((score, dev, idx as u32, name));
        }
    }

    candidates.sort_by_key(|c| std::cmp::Reverse(c.0));
    candidates
        .into_iter()
        .next()
        .map(|(_, dev, q, name)| (dev, q, name))
        .ok_or_else(|| {
            RendererError::VulkanError("no suitable headless Vulkan GPU/queue found".to_string())
        })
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

pub(super) fn create_buffer(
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

pub(super) fn upload_device_local_buffer(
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

pub(super) fn choose_msaa_samples(props: &vk::PhysicalDeviceProperties) -> vk::SampleCountFlags {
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

pub(super) fn choose_msaa_samples_clamped(
    props: &vk::PhysicalDeviceProperties,
    requested: u32,
) -> vk::SampleCountFlags {
    let counts =
        props.limits.framebuffer_color_sample_counts & props.limits.framebuffer_depth_sample_counts;
    if requested >= 4 && counts.contains(vk::SampleCountFlags::TYPE_4) {
        vk::SampleCountFlags::TYPE_4
    } else if requested >= 2 && counts.contains(vk::SampleCountFlags::TYPE_2) {
        vk::SampleCountFlags::TYPE_2
    } else {
        vk::SampleCountFlags::TYPE_1
    }
}

pub(super) type SwapchainBundle = (
    vk::SwapchainKHR,
    vk::Format,
    vk::Extent2D,
    Vec<vk::Image>,
    bool,
    bool,
);

pub(super) fn create_swapchain(
    surface_loader: &ash::khr::surface::Instance,
    swapchain_loader: &ash::khr::swapchain::Device,
    physical_device: vk::PhysicalDevice,
    surface: vk::SurfaceKHR,
    win_w: u32,
    win_h: u32,
    old_swapchain: vk::SwapchainKHR,
) -> Result<SwapchainBundle, RendererError> {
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

pub(super) fn create_swapchain_image_views(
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


/// Prefers `R16G16B16A16_SFLOAT` for the HDR lit target; `None` falls back to
/// rendering straight into the swapchain format.
pub(super) fn pick_hdr_color_format(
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


pub(super) fn find_depth_format(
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
pub(super) fn create_image_and_view(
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
pub(super) fn create_depth_resources(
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
