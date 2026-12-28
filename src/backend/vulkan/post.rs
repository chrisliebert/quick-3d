// Copyright(C) 2016-2026 Chris Liebert
// Vulkan bloom, SSAO, OIT, and compositor compute/graphics passes.

use super::*;

// ---------------------------------------------------------------------------
// Bloom (threshold + downsample + separable Gaussian) and half-res SSAO (B-092)
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub(crate) struct BloomDownsamplePushConstants {
    pub(crate) params: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub(crate) struct BloomBlurPushConstants {
    pub(crate) step_and_unused: [f32; 4],
    pub(crate) weights0: [f32; 4],
    pub(crate) weights1: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub(crate) struct PostCompositePushConstants {
    pub(crate) params: [f32; 4],
    pub(crate) oit_params: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub(crate) struct SsaoUniforms {
    pub(crate) proj: [[f32; 4]; 4],
    pub(crate) inv_proj: [[f32; 4]; 4],
    pub(crate) params: [f32; 4],
    pub(crate) kernel: [[f32; 4]; SSAO_KERNEL_SIZE],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub(crate) struct FogUniforms {
    pub(crate) inv_view_proj: [[f32; 4]; 4],
    pub(crate) camera_pos: [f32; 4],
    pub(crate) sun_dir_and_active: [f32; 4],
    pub(crate) color_and_density: [f32; 4],
    pub(crate) height_and_start: [f32; 4],
    pub(crate) height_base_and_aerial: [f32; 4],
    pub(crate) horizon_color: [f32; 4],
    pub(crate) sun_color: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub(crate) struct FxaaPushConstants {
    pub(crate) params: [f32; 4],
}

pub(crate) struct PostImage {
    pub(crate) image: vk::Image,
    pub(crate) memory: vk::DeviceMemory,
    pub(crate) view: vk::ImageView,
    pub(crate) extent: vk::Extent2D,
}

pub(crate) struct PostProcessResources {
    pub(crate) bloom_config: BloomConfig,
    pub(crate) ssao_config: SsaoConfig,
    pub(crate) fog_config: FogConfig,
    pub(crate) fxaa_config: FxaaConfig,
    pub(crate) format: vk::Format,
    pub(crate) sampler: vk::Sampler,
    pub(crate) descriptor_pool: vk::DescriptorPool,

    pub(crate) bloom_down_set_layout: vk::DescriptorSetLayout,
    pub(crate) bloom_down_pipeline_layout: vk::PipelineLayout,
    pub(crate) bloom_down_pipeline: vk::Pipeline,
    pub(crate) bloom_down_sets: [vk::DescriptorSet; BLOOM_MIP_LEVELS],

    pub(crate) bloom_blur_pipeline_layout: vk::PipelineLayout,
    pub(crate) bloom_blur_pipeline: vk::Pipeline,
    pub(crate) bloom_blur_h_sets: [vk::DescriptorSet; BLOOM_MIP_LEVELS],
    pub(crate) bloom_blur_v_sets: [vk::DescriptorSet; BLOOM_MIP_LEVELS],

    pub(crate) ssao_set_layout: vk::DescriptorSetLayout,
    pub(crate) ssao_pipeline_layout: vk::PipelineLayout,
    pub(crate) ssao_pipeline: vk::Pipeline,
    pub(crate) ssao_sets: [vk::DescriptorSet; MAX_FRAMES_IN_FLIGHT],
    pub(crate) ssao_uniform_buffers: [(vk::Buffer, vk::DeviceMemory, *mut u8); MAX_FRAMES_IN_FLIGHT],
    pub(crate) ssao_kernel: [[f32; 4]; SSAO_KERNEL_SIZE],

    pub(crate) composite_set_layout: vk::DescriptorSetLayout,
    pub(crate) composite_pipeline_layout: vk::PipelineLayout,
    pub(crate) composite_pipeline: vk::Pipeline,
    pub(crate) composite_sets: [vk::DescriptorSet; MAX_FRAMES_IN_FLIGHT],
    pub(crate) fog_uniform_buffers: [(vk::Buffer, vk::DeviceMemory, *mut u8); MAX_FRAMES_IN_FLIGHT],
    pub(crate) fxaa_pipeline_layout: vk::PipelineLayout,
    pub(crate) fxaa_pipeline: vk::Pipeline,
    pub(crate) fxaa_set: vk::DescriptorSet,

    pub(crate) bloom_mips: Vec<PostImage>,
    pub(crate) bloom_blur_temp: Vec<PostImage>,
    pub(crate) ssao_image: PostImage,
    pub(crate) scratch_image: PostImage,
    pub(crate) oit_accum: PostImage,
    pub(crate) oit_reveal: PostImage,
    pub(crate) oit_render_pass: vk::RenderPass,
    pub(crate) oit_framebuffer: vk::Framebuffer,
    pub(crate) oit_pipeline: vk::Pipeline,
    pub(crate) layouts_initialized: bool,
}

pub(crate) fn create_compute_pipeline_with_push(
    device: &ash::Device,
    spv_bytes: &[u8],
    set_layout: vk::DescriptorSetLayout,
    push_bytes: u32,
) -> Result<(vk::PipelineLayout, vk::Pipeline), RendererError> {
    let words: Vec<u32> = spv_bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let module = create_shader_module(device, &words)?;
    let entry = c"main";
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(entry);
    let set_layouts = [set_layout];
    let push_ranges = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .offset(0)
        .size(push_bytes)];
    let mut layout_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);
    if push_bytes > 0 {
        layout_info = layout_info.push_constant_ranges(&push_ranges);
    }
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

pub(crate) fn create_post_image(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    device: &ash::Device,
    extent: vk::Extent2D,
    format: vk::Format,
) -> Result<PostImage, RendererError> {
    let safe_extent = vk::Extent2D {
        width: extent.width.max(1),
        height: extent.height.max(1),
    };
    let (image, memory, view) = create_image_and_view(
        instance,
        physical_device,
        device,
        safe_extent,
        format,
        vk::SampleCountFlags::TYPE_1,
        vk::ImageUsageFlags::STORAGE
            | vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::TRANSFER_SRC,
        vk::ImageAspectFlags::COLOR,
    )?;
    Ok(PostImage {
        image,
        memory,
        view,
        extent: safe_extent,
    })
}

pub(crate) fn destroy_post_image(device: &ash::Device, img: &PostImage) {
    unsafe {
        device.destroy_image_view(img.view, None);
        device.destroy_image(img.image, None);
        device.free_memory(img.memory, None);
    }
}

pub(crate) fn image_barrier(
    image: vk::Image,
    aspect: vk::ImageAspectFlags,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
    src_access: vk::AccessFlags,
    dst_access: vk::AccessFlags,
) -> vk::ImageMemoryBarrier<'static> {
    vk::ImageMemoryBarrier::default()
        .old_layout(old_layout)
        .new_layout(new_layout)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: aspect,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        })
        .src_access_mask(src_access)
        .dst_access_mask(dst_access)
}

impl PostProcessResources {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn create(
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        device: &ash::Device,
        extent: vk::Extent2D,
        format: vk::Format,
        depth_format: vk::Format,
        hdr_color_view: vk::ImageView,
        depth_src_view: vk::ImageView,
        lit_pipeline_layout: vk::PipelineLayout,
        vert_spv_words: &[u32],
    ) -> Result<Self, RendererError> {
        let props =
            unsafe { instance.get_physical_device_format_properties(physical_device, format) };
        let storage_ok = props
            .optimal_tiling_features
            .contains(vk::FormatFeatureFlags::STORAGE_IMAGE | vk::FormatFeatureFlags::SAMPLED_IMAGE);
        if !storage_ok {
            return Err(RendererError::VulkanError(format!(
                "HDR format {format:?} lacks STORAGE_IMAGE support for post-processing"
            )));
        }

        let bloom_config = BloomConfig::default();
        let ssao_config = SsaoConfig::default();
        let fog_config = FogConfig::default();
        let fxaa_config = FxaaConfig::default();

        let sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
            .max_lod(0.0);
        let sampler = unsafe { device.create_sampler(&sampler_info, None)? };

        let bloom_bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_count(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_count(1)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        let bloom_down_set_layout = unsafe {
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bloom_bindings),
                None,
            )?
        };
        let (bloom_down_pipeline_layout, bloom_down_pipeline) = create_compute_pipeline_with_push(
            device,
            BLOOM_DOWNSAMPLE_SPV,
            bloom_down_set_layout,
            std::mem::size_of::<BloomDownsamplePushConstants>() as u32,
        )?;
        let (bloom_blur_pipeline_layout, bloom_blur_pipeline) = create_compute_pipeline_with_push(
            device,
            BLOOM_BLUR_SPV,
            bloom_down_set_layout,
            std::mem::size_of::<BloomBlurPushConstants>() as u32,
        )?;

        let ssao_bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_count(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_count(1)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_count(1)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        let ssao_set_layout = unsafe {
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&ssao_bindings),
                None,
            )?
        };
        let (ssao_pipeline_layout, ssao_pipeline) =
            create_compute_pipeline_with_push(device, SSAO_SPV, ssao_set_layout, 0)?;

        let composite_bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_count(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_count(BLOOM_MIP_LEVELS as u32)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_count(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(3)
                .descriptor_count(1)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(4)
                .descriptor_count(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(5)
                .descriptor_count(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(6)
                .descriptor_count(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(7)
                .descriptor_count(1)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        let composite_set_layout = unsafe {
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&composite_bindings),
                None,
            )?
        };
        let (composite_pipeline_layout, composite_pipeline) = create_compute_pipeline_with_push(
            device,
            POST_COMPOSITE_SPV,
            composite_set_layout,
            std::mem::size_of::<PostCompositePushConstants>() as u32,
        )?;
        let (fxaa_pipeline_layout, fxaa_pipeline) = create_compute_pipeline_with_push(
            device,
            FXAA_SPV,
            bloom_down_set_layout,
            std::mem::size_of::<FxaaPushConstants>() as u32,
        )?;

        let total_sets = (BLOOM_MIP_LEVELS * 3 + MAX_FRAMES_IN_FLIGHT * 2 + 1) as u32;
        let pool_sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(
                    (BLOOM_MIP_LEVELS * 3
                        + 1
                        + MAX_FRAMES_IN_FLIGHT
                        + MAX_FRAMES_IN_FLIGHT * (BLOOM_MIP_LEVELS + 5)) as u32,
                ),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(total_sets),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count((MAX_FRAMES_IN_FLIGHT * 2) as u32),
        ];
        let descriptor_pool = unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(total_sets)
                    .pool_sizes(&pool_sizes),
                None,
            )?
        };

        let mut set_layouts = Vec::with_capacity(total_sets as usize);
        set_layouts.extend(std::iter::repeat_n(bloom_down_set_layout, BLOOM_MIP_LEVELS * 3));
        set_layouts.extend(std::iter::repeat_n(ssao_set_layout, MAX_FRAMES_IN_FLIGHT));
        set_layouts.extend(std::iter::repeat_n(composite_set_layout, MAX_FRAMES_IN_FLIGHT));
        set_layouts.push(bloom_down_set_layout);
        let allocated = unsafe {
            device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(descriptor_pool)
                    .set_layouts(&set_layouts),
            )?
        };
        let bloom_down_sets: [vk::DescriptorSet; BLOOM_MIP_LEVELS] =
            allocated[0..BLOOM_MIP_LEVELS].try_into().map_err(|_| {
                RendererError::VulkanError("unexpected bloom_down descriptor set count".to_string())
            })?;
        let bloom_blur_h_sets: [vk::DescriptorSet; BLOOM_MIP_LEVELS] =
            allocated[BLOOM_MIP_LEVELS..BLOOM_MIP_LEVELS * 2]
                .try_into()
                .map_err(|_| {
                    RendererError::VulkanError(
                        "unexpected bloom_blur_h descriptor set count".to_string(),
                    )
                })?;
        let bloom_blur_v_sets: [vk::DescriptorSet; BLOOM_MIP_LEVELS] =
            allocated[BLOOM_MIP_LEVELS * 2..BLOOM_MIP_LEVELS * 3]
                .try_into()
                .map_err(|_| {
                    RendererError::VulkanError(
                        "unexpected bloom_blur_v descriptor set count".to_string(),
                    )
                })?;
        let ssao_base = BLOOM_MIP_LEVELS * 3;
        let ssao_sets: [vk::DescriptorSet; MAX_FRAMES_IN_FLIGHT] =
            allocated[ssao_base..ssao_base + MAX_FRAMES_IN_FLIGHT]
                .try_into()
                .map_err(|_| {
                    RendererError::VulkanError("unexpected ssao descriptor set count".to_string())
                })?;
        let composite_base = ssao_base + MAX_FRAMES_IN_FLIGHT;
        let composite_sets: [vk::DescriptorSet; MAX_FRAMES_IN_FLIGHT] =
            allocated[composite_base..composite_base + MAX_FRAMES_IN_FLIGHT]
                .try_into()
                .map_err(|_| {
                    RendererError::VulkanError(
                        "unexpected composite descriptor set count".to_string(),
                    )
                })?;
        let fxaa_set = allocated[composite_base + MAX_FRAMES_IN_FLIGHT];

        let mut ssao_uniform_buffers = [
            (vk::Buffer::null(), vk::DeviceMemory::null(), std::ptr::null_mut()),
            (vk::Buffer::null(), vk::DeviceMemory::null(), std::ptr::null_mut()),
        ];
        let ubo_size = std::mem::size_of::<SsaoUniforms>() as vk::DeviceSize;
        for slot in &mut ssao_uniform_buffers {
            let buffer = unsafe {
                device.create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(ubo_size)
                        .usage(vk::BufferUsageFlags::UNIFORM_BUFFER)
                        .sharing_mode(vk::SharingMode::EXCLUSIVE),
                    None,
                )?
            };
            let req = unsafe { device.get_buffer_memory_requirements(buffer) };
            let mem_type = find_memory_type(
                instance,
                physical_device,
                req.memory_type_bits,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )?;
            let memory = unsafe {
                device.allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(req.size)
                        .memory_type_index(mem_type),
                    None,
                )?
            };
            let ptr = unsafe {
                device.bind_buffer_memory(buffer, memory, 0)?;
                device.map_memory(memory, 0, ubo_size, vk::MemoryMapFlags::empty())? as *mut u8
            };
            *slot = (buffer, memory, ptr);
        }

        let mut fog_uniform_buffers = [
            (vk::Buffer::null(), vk::DeviceMemory::null(), std::ptr::null_mut()),
            (vk::Buffer::null(), vk::DeviceMemory::null(), std::ptr::null_mut()),
        ];
        let fog_ubo_size = std::mem::size_of::<FogUniforms>() as vk::DeviceSize;
        for slot in &mut fog_uniform_buffers {
            let buffer = unsafe {
                device.create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(fog_ubo_size)
                        .usage(vk::BufferUsageFlags::UNIFORM_BUFFER)
                        .sharing_mode(vk::SharingMode::EXCLUSIVE),
                    None,
                )?
            };
            let req = unsafe { device.get_buffer_memory_requirements(buffer) };
            let mem_type = find_memory_type(
                instance,
                physical_device,
                req.memory_type_bits,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )?;
            let memory = unsafe {
                device.allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(req.size)
                        .memory_type_index(mem_type),
                    None,
                )?
            };
            let ptr = unsafe {
                device.bind_buffer_memory(buffer, memory, 0)?;
                device.map_memory(memory, 0, fog_ubo_size, vk::MemoryMapFlags::empty())? as *mut u8
            };
            *slot = (buffer, memory, ptr);
        }

        let kernel_vec = ssao_hemisphere_kernel(SSAO_KERNEL_SIZE);
        let mut ssao_kernel = [[0.0f32; 4]; SSAO_KERNEL_SIZE];
        for (dst, src) in ssao_kernel.iter_mut().zip(kernel_vec.iter()) {
            *dst = [src[0], src[1], src[2], 0.0];
        }

        let (bloom_mips, bloom_blur_temp, ssao_image, scratch_image) =
            Self::alloc_targets(instance, physical_device, device, extent, format)?;
        let (oit_accum, oit_reveal) =
            Self::alloc_oit_targets(instance, physical_device, device, extent)?;
        let oit_render_pass = create_oit_render_pass(device, depth_format)?;
        let oit_framebuffer = create_oit_framebuffer(
            device,
            oit_render_pass,
            oit_accum.view,
            oit_reveal.view,
            depth_src_view,
            extent,
        )?;
        let oit_pipeline =
            create_oit_pipeline(device, oit_render_pass, lit_pipeline_layout, vert_spv_words)?;

        let res = Self {
            bloom_config,
            ssao_config,
            fog_config,
            fxaa_config,
            format,
            sampler,
            descriptor_pool,
            bloom_down_set_layout,
            bloom_down_pipeline_layout,
            bloom_down_pipeline,
            bloom_down_sets,
            bloom_blur_pipeline_layout,
            bloom_blur_pipeline,
            bloom_blur_h_sets,
            bloom_blur_v_sets,
            ssao_set_layout,
            ssao_pipeline_layout,
            ssao_pipeline,
            ssao_sets,
            ssao_uniform_buffers,
            ssao_kernel,
            composite_set_layout,
            composite_pipeline_layout,
            composite_pipeline,
            composite_sets,
            fog_uniform_buffers,
            fxaa_pipeline_layout,
            fxaa_pipeline,
            fxaa_set,
            bloom_mips,
            bloom_blur_temp,
            ssao_image,
            scratch_image,
            oit_accum,
            oit_reveal,
            oit_render_pass,
            oit_framebuffer,
            oit_pipeline,
            layouts_initialized: false,
        };
        res.write_descriptors(device, hdr_color_view, depth_src_view);
        Ok(res)
    }

    pub(crate) fn alloc_oit_targets(
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        device: &ash::Device,
        extent: vk::Extent2D,
    ) -> Result<(PostImage, PostImage), RendererError> {
        let safe_extent = vk::Extent2D {
            width: extent.width.max(1),
            height: extent.height.max(1),
        };
        let usage = vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED;
        let (acc_img, acc_mem, acc_view) = create_image_and_view(
            instance,
            physical_device,
            device,
            safe_extent,
            vk::Format::R16G16B16A16_SFLOAT,
            vk::SampleCountFlags::TYPE_1,
            usage,
            vk::ImageAspectFlags::COLOR,
        )?;
        let (rev_img, rev_mem, rev_view) = create_image_and_view(
            instance,
            physical_device,
            device,
            safe_extent,
            vk::Format::R16_SFLOAT,
            vk::SampleCountFlags::TYPE_1,
            usage,
            vk::ImageAspectFlags::COLOR,
        )?;
        Ok((
            PostImage {
                image: acc_img,
                memory: acc_mem,
                view: acc_view,
                extent: safe_extent,
            },
            PostImage {
                image: rev_img,
                memory: rev_mem,
                view: rev_view,
                extent: safe_extent,
            },
        ))
    }

    pub(crate) fn alloc_targets(
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        device: &ash::Device,
        extent: vk::Extent2D,
        format: vk::Format,
    ) -> Result<(Vec<PostImage>, Vec<PostImage>, PostImage, PostImage), RendererError> {
        let chain = bloom_mip_chain(extent.width, extent.height, BLOOM_MIP_LEVELS);
        let mut bloom_mips = Vec::with_capacity(chain.len());
        let mut bloom_blur_temp = Vec::with_capacity(chain.len());
        for (w, h) in chain {
            let e = vk::Extent2D {
                width: w,
                height: h,
            };
            bloom_mips.push(create_post_image(instance, physical_device, device, e, format)?);
            bloom_blur_temp.push(create_post_image(
                instance,
                physical_device,
                device,
                e,
                format,
            )?);
        }
        let (sw, sh) = ssao_extent(extent.width, extent.height);
        let ssao_image = create_post_image(
            instance,
            physical_device,
            device,
            vk::Extent2D {
                width: sw,
                height: sh,
            },
            format,
        )?;
        let scratch_image = create_post_image(instance, physical_device, device, extent, format)?;
        Ok((bloom_mips, bloom_blur_temp, ssao_image, scratch_image))
    }

    pub(crate) fn write_descriptors(
        &self,
        device: &ash::Device,
        hdr_color_view: vk::ImageView,
        depth_src_view: vk::ImageView,
    ) {
        for i in 0..BLOOM_MIP_LEVELS {
            let down_src_view = if i == 0 {
                hdr_color_view
            } else {
                self.bloom_mips[i - 1].view
            };
            let down_src_info = [vk::DescriptorImageInfo::default()
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .image_view(down_src_view)
                .sampler(self.sampler)];
            let down_dst_info = [vk::DescriptorImageInfo::default()
                .image_layout(vk::ImageLayout::GENERAL)
                .image_view(self.bloom_mips[i].view)];
            let h_src_info = [vk::DescriptorImageInfo::default()
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .image_view(self.bloom_mips[i].view)
                .sampler(self.sampler)];
            let h_dst_info = [vk::DescriptorImageInfo::default()
                .image_layout(vk::ImageLayout::GENERAL)
                .image_view(self.bloom_blur_temp[i].view)];
            let v_src_info = [vk::DescriptorImageInfo::default()
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .image_view(self.bloom_blur_temp[i].view)
                .sampler(self.sampler)];
            let v_dst_info = [vk::DescriptorImageInfo::default()
                .image_layout(vk::ImageLayout::GENERAL)
                .image_view(self.bloom_mips[i].view)];
            let writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(self.bloom_down_sets[i])
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&down_src_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(self.bloom_down_sets[i])
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(&down_dst_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(self.bloom_blur_h_sets[i])
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&h_src_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(self.bloom_blur_h_sets[i])
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(&h_dst_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(self.bloom_blur_v_sets[i])
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&v_src_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(self.bloom_blur_v_sets[i])
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(&v_dst_info),
            ];
            unsafe { device.update_descriptor_sets(&writes, &[]) };
        }

        let depth_info = [vk::DescriptorImageInfo::default()
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .image_view(depth_src_view)
            .sampler(self.sampler)];
        let ssao_dst_info = [vk::DescriptorImageInfo::default()
            .image_layout(vk::ImageLayout::GENERAL)
            .image_view(self.ssao_image.view)];
        for frame in 0..MAX_FRAMES_IN_FLIGHT {
            let ubo_info = [vk::DescriptorBufferInfo::default()
                .buffer(self.ssao_uniform_buffers[frame].0)
                .offset(0)
                .range(std::mem::size_of::<SsaoUniforms>() as vk::DeviceSize)];
            let writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(self.ssao_sets[frame])
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&depth_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(self.ssao_sets[frame])
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(&ssao_dst_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(self.ssao_sets[frame])
                    .dst_binding(2)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .buffer_info(&ubo_info),
            ];
            unsafe { device.update_descriptor_sets(&writes, &[]) };
        }

        let hdr_info = [vk::DescriptorImageInfo::default()
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .image_view(hdr_color_view)
            .sampler(self.sampler)];
        let bloom_infos: Vec<vk::DescriptorImageInfo> = self
            .bloom_mips
            .iter()
            .map(|mip| {
                vk::DescriptorImageInfo::default()
                    .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    .image_view(mip.view)
                    .sampler(self.sampler)
            })
            .collect();
        let ssao_read_info = [vk::DescriptorImageInfo::default()
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .image_view(self.ssao_image.view)
            .sampler(self.sampler)];
        let scratch_dst_info = [vk::DescriptorImageInfo::default()
            .image_layout(vk::ImageLayout::GENERAL)
            .image_view(self.scratch_image.view)];
        let oit_accum_info = [vk::DescriptorImageInfo::default()
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .image_view(self.oit_accum.view)
            .sampler(self.sampler)];
        let oit_reveal_info = [vk::DescriptorImageInfo::default()
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .image_view(self.oit_reveal.view)
            .sampler(self.sampler)];
        for frame in 0..MAX_FRAMES_IN_FLIGHT {
            let fog_ubo_info = [vk::DescriptorBufferInfo::default()
                .buffer(self.fog_uniform_buffers[frame].0)
                .offset(0)
                .range(std::mem::size_of::<FogUniforms>() as vk::DeviceSize)];
            let writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(self.composite_sets[frame])
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&hdr_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(self.composite_sets[frame])
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&bloom_infos),
                vk::WriteDescriptorSet::default()
                    .dst_set(self.composite_sets[frame])
                    .dst_binding(2)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&ssao_read_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(self.composite_sets[frame])
                    .dst_binding(3)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(&scratch_dst_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(self.composite_sets[frame])
                    .dst_binding(4)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&oit_accum_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(self.composite_sets[frame])
                    .dst_binding(5)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&oit_reveal_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(self.composite_sets[frame])
                    .dst_binding(6)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&depth_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(self.composite_sets[frame])
                    .dst_binding(7)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .buffer_info(&fog_ubo_info),
            ];
            unsafe { device.update_descriptor_sets(&writes, &[]) };
        }
        let fxaa_writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(self.fxaa_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&hdr_info),
            vk::WriteDescriptorSet::default()
                .dst_set(self.fxaa_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&scratch_dst_info),
        ];
        unsafe { device.update_descriptor_sets(&fxaa_writes, &[]) };
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn rebuild(
        &mut self,
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        device: &ash::Device,
        extent: vk::Extent2D,
        format: vk::Format,
        hdr_color_view: vk::ImageView,
        depth_src_view: vk::ImageView,
    ) -> Result<(), RendererError> {
        for img in self.bloom_mips.drain(..) {
            destroy_post_image(device, &img);
        }
        for img in self.bloom_blur_temp.drain(..) {
            destroy_post_image(device, &img);
        }
        destroy_post_image(device, &self.ssao_image);
        destroy_post_image(device, &self.scratch_image);
        unsafe { device.destroy_framebuffer(self.oit_framebuffer, None) };
        destroy_post_image(device, &self.oit_accum);
        destroy_post_image(device, &self.oit_reveal);
        let (bloom_mips, bloom_blur_temp, ssao_image, scratch_image) =
            Self::alloc_targets(instance, physical_device, device, extent, format)?;
        let (oit_accum, oit_reveal) =
            Self::alloc_oit_targets(instance, physical_device, device, extent)?;
        let oit_framebuffer = create_oit_framebuffer(
            device,
            self.oit_render_pass,
            oit_accum.view,
            oit_reveal.view,
            depth_src_view,
            extent,
        )?;
        self.format = format;
        self.bloom_mips = bloom_mips;
        self.bloom_blur_temp = bloom_blur_temp;
        self.ssao_image = ssao_image;
        self.scratch_image = scratch_image;
        self.oit_accum = oit_accum;
        self.oit_reveal = oit_reveal;
        self.oit_framebuffer = oit_framebuffer;
        self.layouts_initialized = false;
        self.write_descriptors(device, hdr_color_view, depth_src_view);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record(
        &mut self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        frame: usize,
        hdr_color_image: vk::Image,
        hdr_layout: vk::ImageLayout,
        depth_src_image: vk::Image,
        extent: vk::Extent2D,
        camera: &Camera,
        bloom_active: bool,
        ssao_active: bool,
        oit_active: bool,
        tonemap_active: bool,
        exposure: f32,
        tonemap_mode: TonemapMode,
        fog_active: bool,
        sun_dir: Vec3,
        fxaa_active: bool,
    ) {
        let active_mips = self.bloom_config.mip_levels.clamp(1, BLOOM_MIP_LEVELS);
        let init_needed = !self.layouts_initialized;
        let depth_needed = ssao_active || fog_active;

        // Transition HDR color target into shader-read for bloom/composite.
        let hdr_to_read = [image_barrier(
            hdr_color_image,
            vk::ImageAspectFlags::COLOR,
            hdr_layout,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
            vk::AccessFlags::SHADER_READ,
        )];
        unsafe {
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &hdr_to_read,
            );
        }

        // First-use initialization so every descriptor bound by composite sits in a valid layout.
        if init_needed {
            let mut init_barriers = Vec::with_capacity(self.bloom_mips.len() * 2 + 1);
            for mip in &self.bloom_mips {
                init_barriers.push(image_barrier(
                    mip.image,
                    vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::AccessFlags::empty(),
                    vk::AccessFlags::SHADER_READ,
                ));
            }
            for tmp in &self.bloom_blur_temp {
                init_barriers.push(image_barrier(
                    tmp.image,
                    vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::AccessFlags::empty(),
                    vk::AccessFlags::SHADER_READ,
                ));
            }
            init_barriers.push(image_barrier(
                self.ssao_image.image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::AccessFlags::empty(),
                vk::AccessFlags::SHADER_READ,
            ));
            if !oit_active {
                init_barriers.push(image_barrier(
                    self.oit_accum.image,
                    vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::AccessFlags::empty(),
                    vk::AccessFlags::SHADER_READ,
                ));
                init_barriers.push(image_barrier(
                    self.oit_reveal.image,
                    vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::AccessFlags::empty(),
                    vk::AccessFlags::SHADER_READ,
                ));
            }
            unsafe {
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &init_barriers,
                );
            }
            self.layouts_initialized = true;
        }

        // Transition depth once if SSAO or composite fog samples it.
        if depth_needed {
            let depth_to_read = [image_barrier(
                depth_src_image,
                vk::ImageAspectFlags::DEPTH,
                vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                vk::AccessFlags::SHADER_READ,
            )];
            unsafe {
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &depth_to_read,
                );
            }
        }

        // Half-resolution depth-based SSAO pass.
        if ssao_active {
            let proj = vulkan_clip_matrix() * Mat4::from_cols_array_2d(&camera.projection_matrix);
            let inv_proj = proj.inverse();
            let ubo = SsaoUniforms {
                proj: proj.to_cols_array_2d(),
                inv_proj: inv_proj.to_cols_array_2d(),
                params: [
                    self.ssao_config.radius,
                    self.ssao_config.bias,
                    self.ssao_config.intensity,
                    self.ssao_config.power,
                ],
                kernel: self.ssao_kernel,
            };
            unsafe {
                std::ptr::copy_nonoverlapping(
                    (&ubo as *const SsaoUniforms).cast::<u8>(),
                    self.ssao_uniform_buffers[frame].2,
                    std::mem::size_of::<SsaoUniforms>(),
                );
            }
            let begin_barriers = [image_barrier(
                self.ssao_image.image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::GENERAL,
                vk::AccessFlags::SHADER_READ,
                vk::AccessFlags::SHADER_WRITE,
            )];
            unsafe {
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &begin_barriers,
                );
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.ssao_pipeline);
                device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.ssao_pipeline_layout,
                    0,
                    &[self.ssao_sets[frame]],
                    &[],
                );
                device.cmd_dispatch(
                    cmd,
                    self.ssao_image.extent.width.div_ceil(8),
                    self.ssao_image.extent.height.div_ceil(8),
                    1,
                );
                let end_barriers = [image_barrier(
                    self.ssao_image.image,
                    vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::GENERAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::AccessFlags::SHADER_WRITE,
                    vk::AccessFlags::SHADER_READ,
                )];
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &end_barriers,
                );
            }
        }

        // Bloom threshold + downsample chain + separable 9-tap Gaussian blur.
        if bloom_active {
            let w = gaussian_kernel_5_weights(self.bloom_config.blur_sigma);
            for i in 0..active_mips {
                let mip_ext = self.bloom_mips[i].extent;
                let gx = mip_ext.width.div_ceil(8);
                let gy = mip_ext.height.div_ceil(8);
                let down_pc = BloomDownsamplePushConstants {
                    params: [
                        self.bloom_config.threshold,
                        self.bloom_config.knee,
                        if i == 0 { 1.0 } else { 0.0 },
                        0.0,
                    ],
                };
                unsafe {
                    let to_general = [image_barrier(
                        self.bloom_mips[i].image,
                        vk::ImageAspectFlags::COLOR,
                        vk::ImageLayout::UNDEFINED,
                        vk::ImageLayout::GENERAL,
                        vk::AccessFlags::SHADER_READ,
                        vk::AccessFlags::SHADER_WRITE,
                    )];
                    device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &to_general,
                    );
                    device.cmd_bind_pipeline(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.bloom_down_pipeline,
                    );
                    device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.bloom_down_pipeline_layout,
                        0,
                        &[self.bloom_down_sets[i]],
                        &[],
                    );
                    device.cmd_push_constants(
                        cmd,
                        self.bloom_down_pipeline_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::bytes_of(&down_pc),
                    );
                    device.cmd_dispatch(cmd, gx, gy, 1);

                    // Downsample output is read by both the next mip and the horizontal blur.
                    let to_read = [image_barrier(
                        self.bloom_mips[i].image,
                        vk::ImageAspectFlags::COLOR,
                        vk::ImageLayout::GENERAL,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        vk::AccessFlags::SHADER_WRITE,
                        vk::AccessFlags::SHADER_READ,
                    )];
                    device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &to_read,
                    );
                }
            }

            for i in 0..active_mips {
                let mip_ext = self.bloom_mips[i].extent;
                let gx = mip_ext.width.div_ceil(8);
                let gy = mip_ext.height.div_ceil(8);
                let h_pc = BloomBlurPushConstants {
                    step_and_unused: [1.0 / mip_ext.width.max(1) as f32, 0.0, 0.0, 0.0],
                    weights0: [w[0], w[1], w[2], w[3]],
                    weights1: [w[4], 0.0, 0.0, 0.0],
                };
                let v_pc = BloomBlurPushConstants {
                    step_and_unused: [0.0, 1.0 / mip_ext.height.max(1) as f32, 0.0, 0.0],
                    weights0: [w[0], w[1], w[2], w[3]],
                    weights1: [w[4], 0.0, 0.0, 0.0],
                };
                unsafe {
                    let h_begin = [image_barrier(
                        self.bloom_blur_temp[i].image,
                        vk::ImageAspectFlags::COLOR,
                        vk::ImageLayout::UNDEFINED,
                        vk::ImageLayout::GENERAL,
                        vk::AccessFlags::SHADER_READ,
                        vk::AccessFlags::SHADER_WRITE,
                    )];
                    device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &h_begin,
                    );
                    device.cmd_bind_pipeline(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.bloom_blur_pipeline,
                    );
                    device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.bloom_blur_pipeline_layout,
                        0,
                        &[self.bloom_blur_h_sets[i]],
                        &[],
                    );
                    device.cmd_push_constants(
                        cmd,
                        self.bloom_blur_pipeline_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::bytes_of(&h_pc),
                    );
                    device.cmd_dispatch(cmd, gx, gy, 1);

                    let v_begin = [
                        image_barrier(
                            self.bloom_blur_temp[i].image,
                            vk::ImageAspectFlags::COLOR,
                            vk::ImageLayout::GENERAL,
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                            vk::AccessFlags::SHADER_WRITE,
                            vk::AccessFlags::SHADER_READ,
                        ),
                        image_barrier(
                            self.bloom_mips[i].image,
                            vk::ImageAspectFlags::COLOR,
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                            vk::ImageLayout::GENERAL,
                            vk::AccessFlags::SHADER_READ,
                            vk::AccessFlags::SHADER_WRITE,
                        ),
                    ];
                    device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &v_begin,
                    );
                    device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.bloom_blur_pipeline_layout,
                        0,
                        &[self.bloom_blur_v_sets[i]],
                        &[],
                    );
                    device.cmd_push_constants(
                        cmd,
                        self.bloom_blur_pipeline_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::bytes_of(&v_pc),
                    );
                    device.cmd_dispatch(cmd, gx, gy, 1);

                    let v_end = [image_barrier(
                        self.bloom_mips[i].image,
                        vk::ImageAspectFlags::COLOR,
                        vk::ImageLayout::GENERAL,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        vk::AccessFlags::SHADER_WRITE,
                        vk::AccessFlags::SHADER_READ,
                    )];
                    device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &v_end,
                    );
                }
            }
        }

        let inv_view_proj =
            reflection_inv_view_proj(&camera.projection_matrix, &camera.modelview_matrix);
        let cam_pos = extract_camera_world_pos(&camera.modelview_matrix);
        let sdir = sun_dir.normalize_or_zero();
        let fog_ubo = FogUniforms {
            inv_view_proj: inv_view_proj.to_cols_array_2d(),
            camera_pos: cam_pos,
            sun_dir_and_active: [sdir.x, sdir.y, sdir.z, if fog_active { 1.0 } else { 0.0 }],
            color_and_density: [
                self.fog_config.color[0].max(0.0),
                self.fog_config.color[1].max(0.0),
                self.fog_config.color[2].max(0.0),
                self.fog_config.density.max(0.0),
            ],
            height_and_start: [
                self.fog_config.start_distance.max(0.0),
                self.fog_config.max_opacity.clamp(0.0, 1.0),
                self.fog_config.height_density.max(0.0),
                self.fog_config.height_falloff.max(0.0),
            ],
            height_base_and_aerial: [
                self.fog_config.height_base,
                self.fog_config.aerial_perspective.clamp(0.0, 1.0),
                self.fog_config.sun_intensity.max(0.0),
                self.fog_config.sun_exponent.max(1.0),
            ],
            horizon_color: [
                self.fog_config.horizon_color[0].max(0.0),
                self.fog_config.horizon_color[1].max(0.0),
                self.fog_config.horizon_color[2].max(0.0),
                0.0,
            ],
            sun_color: [
                self.fog_config.sun_color[0].max(0.0),
                self.fog_config.sun_color[1].max(0.0),
                self.fog_config.sun_color[2].max(0.0),
                0.0,
            ],
        };
        unsafe {
            std::ptr::copy_nonoverlapping(
                (&fog_ubo as *const FogUniforms).cast::<u8>(),
                self.fog_uniform_buffers[frame].2,
                std::mem::size_of::<FogUniforms>(),
            );
        }

        // Composite onto scratch, copy back to HDR color target, and restore layout.
        let safe_exposure = if exposure.is_finite() {
            exposure.max(0.0)
        } else {
            1.0
        };
        let comp_pc = PostCompositePushConstants {
            params: [
                self.bloom_config.intensity,
                active_mips as f32,
                if bloom_active { 1.0 } else { 0.0 },
                if ssao_active { 1.0 } else { 0.0 },
            ],
            oit_params: [
                if oit_active { 1.0 } else { 0.0 },
                if tonemap_active { 1.0 } else { 0.0 },
                safe_exposure,
                tonemap_mode.as_shader_id(),
            ],
        };
        unsafe {
            let scratch_begin = [image_barrier(
                self.scratch_image.image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::GENERAL,
                vk::AccessFlags::TRANSFER_READ,
                vk::AccessFlags::SHADER_WRITE,
            )];
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &scratch_begin,
            );
            device.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.composite_pipeline,
            );
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.composite_pipeline_layout,
                0,
                &[self.composite_sets[frame]],
                &[],
            );
            device.cmd_push_constants(
                cmd,
                self.composite_pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&comp_pc),
            );
            device.cmd_dispatch(
                cmd,
                extent.width.div_ceil(8),
                extent.height.div_ceil(8),
                1,
            );

            let copy_begin = [
                image_barrier(
                    self.scratch_image.image,
                    vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::GENERAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::AccessFlags::SHADER_WRITE,
                    vk::AccessFlags::TRANSFER_READ,
                ),
                image_barrier(
                    hdr_color_image,
                    vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::AccessFlags::SHADER_READ,
                    vk::AccessFlags::TRANSFER_WRITE,
                ),
            ];
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &copy_begin,
            );
            let copy = [vk::ImageCopy::default()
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
            device.cmd_copy_image(
                cmd,
                self.scratch_image.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                hdr_color_image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &copy,
            );
            if fxaa_active {
                let (_, _, _, max_steps) = self.fxaa_config.quality.params();
                let fxaa_pc = FxaaPushConstants {
                    params: [
                        self.fxaa_config.edge_threshold.clamp(0.01, 1.0),
                        self.fxaa_config.edge_threshold_min.clamp(0.0, 0.5),
                        self.fxaa_config.subpix_quality.clamp(0.0, 1.0),
                        max_steps as f32,
                    ],
                };
                let fxaa_begin = [
                    image_barrier(
                        hdr_color_image,
                        vk::ImageAspectFlags::COLOR,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        vk::AccessFlags::TRANSFER_WRITE,
                        vk::AccessFlags::SHADER_READ,
                    ),
                    image_barrier(
                        self.scratch_image.image,
                        vk::ImageAspectFlags::COLOR,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        vk::ImageLayout::GENERAL,
                        vk::AccessFlags::TRANSFER_READ,
                        vk::AccessFlags::SHADER_WRITE,
                    ),
                ];
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &fxaa_begin,
                );
                device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.fxaa_pipeline,
                );
                device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.fxaa_pipeline_layout,
                    0,
                    &[self.fxaa_set],
                    &[],
                );
                device.cmd_push_constants(
                    cmd,
                    self.fxaa_pipeline_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&fxaa_pc),
                );
                device.cmd_dispatch(
                    cmd,
                    extent.width.div_ceil(8),
                    extent.height.div_ceil(8),
                    1,
                );
                let fxaa_copy_begin = [
                    image_barrier(
                        self.scratch_image.image,
                        vk::ImageAspectFlags::COLOR,
                        vk::ImageLayout::GENERAL,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        vk::AccessFlags::SHADER_WRITE,
                        vk::AccessFlags::TRANSFER_READ,
                    ),
                    image_barrier(
                        hdr_color_image,
                        vk::ImageAspectFlags::COLOR,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::AccessFlags::SHADER_READ,
                        vk::AccessFlags::TRANSFER_WRITE,
                    ),
                ];
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &fxaa_copy_begin,
                );
                device.cmd_copy_image(
                    cmd,
                    self.scratch_image.image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    hdr_color_image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &copy,
                );
            }
            let restore = [image_barrier(
                hdr_color_image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                hdr_layout,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
            )];
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &restore,
            );
            if depth_needed {
                let depth_restore = [image_barrier(
                    depth_src_image,
                    vk::ImageAspectFlags::DEPTH,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                    vk::AccessFlags::SHADER_READ,
                    vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                )];
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &depth_restore,
                );
            }
        }
    }

    pub(crate) fn destroy(&mut self, device: &ash::Device) {
        for img in self.bloom_mips.drain(..) {
            destroy_post_image(device, &img);
        }
        for img in self.bloom_blur_temp.drain(..) {
            destroy_post_image(device, &img);
        }
        destroy_post_image(device, &self.ssao_image);
        destroy_post_image(device, &self.scratch_image);
        unsafe {
            device.destroy_pipeline(self.oit_pipeline, None);
            device.destroy_framebuffer(self.oit_framebuffer, None);
            device.destroy_render_pass(self.oit_render_pass, None);
        }
        destroy_post_image(device, &self.oit_accum);
        destroy_post_image(device, &self.oit_reveal);
        for (buf, mem, ptr) in self.ssao_uniform_buffers {
            if buf != vk::Buffer::null() {
                unsafe {
                    if !ptr.is_null() {
                        device.unmap_memory(mem);
                    }
                    device.destroy_buffer(buf, None);
                    device.free_memory(mem, None);
                }
            }
        }
        for (buf, mem, ptr) in self.fog_uniform_buffers {
            if buf != vk::Buffer::null() {
                unsafe {
                    if !ptr.is_null() {
                        device.unmap_memory(mem);
                    }
                    device.destroy_buffer(buf, None);
                    device.free_memory(mem, None);
                }
            }
        }
        unsafe {
            device.destroy_descriptor_pool(self.descriptor_pool, None);
            device.destroy_pipeline(self.fxaa_pipeline, None);
            device.destroy_pipeline_layout(self.fxaa_pipeline_layout, None);
            device.destroy_pipeline(self.composite_pipeline, None);
            device.destroy_pipeline_layout(self.composite_pipeline_layout, None);
            device.destroy_descriptor_set_layout(self.composite_set_layout, None);
            device.destroy_pipeline(self.ssao_pipeline, None);
            device.destroy_pipeline_layout(self.ssao_pipeline_layout, None);
            device.destroy_descriptor_set_layout(self.ssao_set_layout, None);
            device.destroy_pipeline(self.bloom_blur_pipeline, None);
            device.destroy_pipeline_layout(self.bloom_blur_pipeline_layout, None);
            device.destroy_pipeline(self.bloom_down_pipeline, None);
            device.destroy_pipeline_layout(self.bloom_down_pipeline_layout, None);
            device.destroy_descriptor_set_layout(self.bloom_down_set_layout, None);
            device.destroy_sampler(self.sampler, None);
        }
    }
}

pub(crate) fn create_oit_render_pass(
    device: &ash::Device,
    depth_format: vk::Format,
) -> Result<vk::RenderPass, RendererError> {
    let attachments = [
        vk::AttachmentDescription::default()
            .format(vk::Format::R16G16B16A16_SFLOAT)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
            .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .final_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
        vk::AttachmentDescription::default()
            .format(vk::Format::R16_SFLOAT)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
            .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .final_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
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
    let color_refs = [
        vk::AttachmentReference {
            attachment: 0,
            layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        },
        vk::AttachmentReference {
            attachment: 1,
            layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        },
    ];
    let depth_ref = vk::AttachmentReference {
        attachment: 2,
        layout: vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
    };
    let subpass = [vk::SubpassDescription::default()
        .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
        .color_attachments(&color_refs)
        .depth_stencil_attachment(&depth_ref)];
    let deps = [
        vk::SubpassDependency::default()
            .src_subpass(vk::SUBPASS_EXTERNAL)
            .dst_subpass(0)
            .src_stage_mask(
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                    | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
            )
            .dst_stage_mask(
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                    | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS,
            )
            .src_access_mask(vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE)
            .dst_access_mask(
                vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ,
            ),
        vk::SubpassDependency::default()
            .src_subpass(0)
            .dst_subpass(vk::SUBPASS_EXTERNAL)
            .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
            .dst_stage_mask(vk::PipelineStageFlags::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ),
    ];
    let info = vk::RenderPassCreateInfo::default()
        .attachments(&attachments)
        .subpasses(&subpass)
        .dependencies(&deps);
    Ok(unsafe { device.create_render_pass(&info, None)? })
}

pub(crate) fn create_oit_framebuffer(
    device: &ash::Device,
    render_pass: vk::RenderPass,
    accum_view: vk::ImageView,
    reveal_view: vk::ImageView,
    depth_view: vk::ImageView,
    extent: vk::Extent2D,
) -> Result<vk::Framebuffer, RendererError> {
    let attachments = [accum_view, reveal_view, depth_view];
    let info = vk::FramebufferCreateInfo::default()
        .render_pass(render_pass)
        .attachments(&attachments)
        .width(extent.width.max(1))
        .height(extent.height.max(1))
        .layers(1);
    Ok(unsafe { device.create_framebuffer(&info, None)? })
}

pub(crate) fn create_oit_pipeline(
    device: &ash::Device,
    render_pass: vk::RenderPass,
    pipeline_layout: vk::PipelineLayout,
    vert_spv_words: &[u32],
) -> Result<vk::Pipeline, RendererError> {
    let frag_words: Vec<u32> = VULKAN_OIT_FRAG_SPV
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let vert_mod = create_shader_module(device, vert_spv_words)?;
    let frag_mod = create_shader_module(device, &frag_words)?;
    let entry_name = c"main";
    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vert_mod)
            .name(entry_name),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(frag_mod)
            .name(entry_name),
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
            .format(vk::Format::R32G32B32_SFLOAT)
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
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .line_width(1.0)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE);
    let multisampling = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(false)
        .depth_compare_op(vk::CompareOp::LESS);
    let blend_attachments = [
        vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(true)
            .src_color_blend_factor(vk::BlendFactor::ONE)
            .dst_color_blend_factor(vk::BlendFactor::ONE)
            .color_blend_op(vk::BlendOp::ADD)
            .src_alpha_blend_factor(vk::BlendFactor::ONE)
            .dst_alpha_blend_factor(vk::BlendFactor::ONE)
            .alpha_blend_op(vk::BlendOp::ADD)
            .color_write_mask(vk::ColorComponentFlags::RGBA),
        vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(true)
            .src_color_blend_factor(vk::BlendFactor::ZERO)
            .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_COLOR)
            .color_blend_op(vk::BlendOp::ADD)
            .src_alpha_blend_factor(vk::BlendFactor::ZERO)
            .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .alpha_blend_op(vk::BlendOp::ADD)
            .color_write_mask(vk::ColorComponentFlags::R),
    ];
    let color_blending =
        vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_attachments);
    let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic_state =
        vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
    let info = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport_state)
        .rasterization_state(&rasterizer)
        .multisample_state(&multisampling)
        .depth_stencil_state(&depth_stencil)
        .color_blend_state(&color_blending)
        .dynamic_state(&dynamic_state)
        .layout(pipeline_layout)
        .render_pass(render_pass)
        .subpass(0);
    let res = unsafe {
        device
            .create_graphics_pipelines(vk::PipelineCache::null(), &[info], None)
            .map_err(|(_, e)| RendererError::from(e))
    };
    unsafe {
        device.destroy_shader_module(vert_mod, None);
        device.destroy_shader_module(frag_mod, None);
    }
    Ok(res?[0])
}
