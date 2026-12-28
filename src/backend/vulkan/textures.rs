// Copyright(C) 2016-2026 Chris Liebert
// Texture decoding, mipmap generation, cubemap upload, and PBR descriptor binding.

use super::*;

/// Allocates a CUBE_COMPATIBLE image in `SHADER_READ_ONLY_OPTIMAL`-ready
/// layout (`UNDEFINED` until the first bake copies into it).
pub(super) fn create_empty_cubemap(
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

pub(super) fn try_load_skybox_dir(dir: &Path) -> Option<(u32, Vec<u8>)> {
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
pub(super) fn create_and_upload_cubemap_image(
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

pub(super) fn update_skybox_descriptor_sets(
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
pub(super) fn upload_cubemap_rgba(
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
    anisotropy_enabled: bool,
    max_anisotropy: f32,
    mip_lod_bias: f32,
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
        .mip_lod_bias(mip_lod_bias)
        .min_lod(0.0)
        // Expose the prefiltered IBL chain (B-090) to roughness-based lookups.
        .max_lod((ibl_mip_count(size) - 1) as f32)
        .anisotropy_enable(anisotropy_enabled)
        .max_anisotropy(if anisotropy_enabled {
            max_anisotropy.max(1.0)
        } else {
            1.0
        });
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

pub(super) fn decode_scene_images_parallel(images: &[crate::common::ImageBlob]) -> Vec<Option<DecodedRgba>> {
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
pub(crate) const EMISSIVE_TEXTURE_BINDING: u32 = 9;
pub(crate) const AO_TEXTURE_BINDING: u32 = 10;
pub(crate) const CLEARCOAT_NORMAL_TEXTURE_BINDING: u32 = 11;

#[allow(clippy::too_many_arguments)]
pub(super) fn write_pbr_descriptor_sets(
    device: &ash::Device,
    descriptor_sets: &[vk::DescriptorSet; MAX_FRAMES_IN_FLIGHT],
    shared_sampler: vk::Sampler,
    shadow_views: &[vk::ImageView; MAX_FRAMES_IN_FLIGHT],
    shadow_sampler: vk::Sampler,
    albedo_view: vk::ImageView,
    normal_view: vk::ImageView,
    roughness_view: vk::ImageView,
    metallic_view: vk::ImageView,
    height_view: vk::ImageView,
    emissive_view: vk::ImageView,
    ao_view: vk::ImageView,
    clearcoat_normal_view: vk::ImageView,
    frame_ubo_buffers: &[vk::Buffer; MAX_FRAMES_IN_FLIGHT],
    material_ubo: vk::Buffer,
    local_shadow_views: &[vk::ImageView; MAX_FRAMES_IN_FLIGHT],
    local_shadow_sampler: vk::Sampler,
) {
    let albedo_info = [vk::DescriptorImageInfo::default()
        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .image_view(albedo_view)
        .sampler(shared_sampler)];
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
    let emissive_info = [vk::DescriptorImageInfo::default()
        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .image_view(emissive_view)
        .sampler(shared_sampler)];
    let ao_info = [vk::DescriptorImageInfo::default()
        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .image_view(ao_view)
        .sampler(shared_sampler)];
    let clearcoat_normal_info = [vk::DescriptorImageInfo::default()
        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .image_view(clearcoat_normal_view)
        .sampler(shared_sampler)];
    let mat_ubo_info = [vk::DescriptorBufferInfo::default()
        .buffer(material_ubo)
        .offset(0)
        .range(std::mem::size_of::<MaterialUniforms>() as vk::DeviceSize)];

    for i in 0..MAX_FRAMES_IN_FLIGHT {
        let shadow_info = [vk::DescriptorImageInfo::default()
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .image_view(shadow_views[i])
            .sampler(shadow_sampler)];
        let local_shadow_info = [vk::DescriptorImageInfo::default()
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .image_view(local_shadow_views[i])
            .sampler(local_shadow_sampler)];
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
            vk::WriteDescriptorSet::default()
                .dst_set(descriptor_sets[i])
                .dst_binding(EMISSIVE_TEXTURE_BINDING)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&emissive_info),
            vk::WriteDescriptorSet::default()
                .dst_set(descriptor_sets[i])
                .dst_binding(AO_TEXTURE_BINDING)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&ao_info),
            vk::WriteDescriptorSet::default()
                .dst_set(descriptor_sets[i])
                .dst_binding(CLEARCOAT_NORMAL_TEXTURE_BINDING)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&clearcoat_normal_info),
        ];
        unsafe { device.update_descriptor_sets(&writes, &[]) };
    }
}

pub(super) fn upload_raw_texture_images(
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
pub(super) fn upload_rgba_textures_batch(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    device: &ash::Device,
    command_pool: vk::CommandPool,
    graphics_queue: vk::Queue,
    descriptor_pool: vk::DescriptorPool,
    descriptor_set_layout: vk::DescriptorSetLayout,
    shared_sampler: vk::Sampler,
    shadow_views: &[vk::ImageView; MAX_FRAMES_IN_FLIGHT],
    shadow_sampler: vk::Sampler,
    default_normal_view: vk::ImageView,
    default_material_ubo: vk::Buffer,
    frame_ubo_buffers: &[vk::Buffer; MAX_FRAMES_IN_FLIGHT],
    local_shadow_views: &[vk::ImageView; MAX_FRAMES_IN_FLIGHT],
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
            shadow_views,
            shadow_sampler,
            view,
            default_normal_view,
            view,
            view,
            view,
            view,
            view,
            default_normal_view,
            frame_ubo_buffers,
            default_material_ubo,
            local_shadow_views,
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

pub(super) fn record_texture_upload_and_mips(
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
