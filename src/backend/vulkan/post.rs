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

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub(crate) struct DofPushConstants {
    pub(crate) params0: [f32; 4],
    pub(crate) params1: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub(crate) struct MotionBlurUniforms {
    pub(crate) inv_view_proj: [[f32; 4]; 4],
    pub(crate) prev_view_proj: [[f32; 4]; 4],
    pub(crate) params: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub(crate) struct LutPushConstants {
    pub(crate) params: [f32; 4],
}

pub(crate) struct PostImage {
    pub(crate) image: vk::Image,
    pub(crate) memory: vk::DeviceMemory,
    pub(crate) view: vk::ImageView,
    pub(crate) extent: vk::Extent2D,
}

pub(crate) struct PostFrameTargets {
    pub(crate) bloom_down_sets: [vk::DescriptorSet; BLOOM_MIP_LEVELS],
    pub(crate) bloom_blur_h_sets: [vk::DescriptorSet; BLOOM_MIP_LEVELS],
    pub(crate) bloom_blur_v_sets: [vk::DescriptorSet; BLOOM_MIP_LEVELS],
    pub(crate) fxaa_set: vk::DescriptorSet,
    pub(crate) dof_set: vk::DescriptorSet,
    pub(crate) motion_blur_set: vk::DescriptorSet,
    pub(crate) lut_set: vk::DescriptorSet,
    pub(crate) fxaa_set_alt: vk::DescriptorSet,
    pub(crate) dof_set_alt: vk::DescriptorSet,
    pub(crate) motion_blur_set_alt: vk::DescriptorSet,
    pub(crate) lut_set_alt: vk::DescriptorSet,
    pub(crate) bloom_mips: Vec<PostImage>,
    pub(crate) bloom_blur_temp: Vec<PostImage>,
    pub(crate) ssao_image: PostImage,
    pub(crate) scratch_image: PostImage,
    pub(crate) oit_accum: PostImage,
    pub(crate) oit_reveal: PostImage,
    pub(crate) oit_framebuffer: vk::Framebuffer,
    pub(crate) layouts_initialized: bool,
}

impl PostFrameTargets {
    fn destroy(&mut self, device: &ash::Device) {
        for img in self.bloom_mips.drain(..) {
            destroy_post_image(device, &img);
        }
        for img in self.bloom_blur_temp.drain(..) {
            destroy_post_image(device, &img);
        }
        destroy_post_image(device, &self.ssao_image);
        destroy_post_image(device, &self.scratch_image);
        unsafe {
            if self.oit_framebuffer != vk::Framebuffer::null() {
                device.destroy_framebuffer(self.oit_framebuffer, None);
                self.oit_framebuffer = vk::Framebuffer::null();
            }
        }
        destroy_post_image(device, &self.oit_accum);
        destroy_post_image(device, &self.oit_reveal);
    }
}

pub(crate) struct PostProcessResources {
    pub(crate) bloom_config: BloomConfig,
    pub(crate) ssao_config: SsaoConfig,
    pub(crate) fog_config: FogConfig,
    pub(crate) fxaa_config: FxaaConfig,
    pub(crate) lut_config: LutConfig,
    pub(crate) dof_config: DepthOfFieldConfig,
    pub(crate) motion_blur_config: MotionBlurConfig,
    pub(crate) format: vk::Format,
    pub(crate) sampler: vk::Sampler,
    pub(crate) descriptor_pool: vk::DescriptorPool,

    pub(crate) bloom_down_set_layout: vk::DescriptorSetLayout,
    pub(crate) bloom_down_pipeline_layout: vk::PipelineLayout,
    pub(crate) bloom_down_pipeline: vk::Pipeline,

    pub(crate) bloom_blur_pipeline_layout: vk::PipelineLayout,
    pub(crate) bloom_blur_pipeline: vk::Pipeline,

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

    pub(crate) dof_set_layout: vk::DescriptorSetLayout,
    pub(crate) dof_pipeline_layout: vk::PipelineLayout,
    pub(crate) dof_pipeline: vk::Pipeline,

    pub(crate) motion_blur_set_layout: vk::DescriptorSetLayout,
    pub(crate) motion_blur_pipeline_layout: vk::PipelineLayout,
    pub(crate) motion_blur_pipeline: vk::Pipeline,
    pub(crate) motion_blur_uniform_buffers:
        [(vk::Buffer, vk::DeviceMemory, *mut u8); MAX_FRAMES_IN_FLIGHT],

    pub(crate) lut_set_layout: vk::DescriptorSetLayout,
    pub(crate) lut_pipeline_layout: vk::PipelineLayout,
    pub(crate) lut_pipeline: vk::Pipeline,
    pub(crate) lut_image: vk::Image,
    pub(crate) lut_memory: vk::DeviceMemory,
    pub(crate) lut_view: vk::ImageView,
    pub(crate) lut_size: u32,

    pub(crate) oit_render_pass: vk::RenderPass,
    pub(crate) oit_pipeline: vk::Pipeline,
    pub(crate) frames: [PostFrameTargets; MAX_FRAMES_IN_FLIGHT],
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
        command_pool: vk::CommandPool,
        graphics_queue: vk::Queue,
        extent: vk::Extent2D,
        format: vk::Format,
        depth_format: vk::Format,
        hdr_color_views: &[vk::ImageView; MAX_FRAMES_IN_FLIGHT],
        depth_src_views: &[vk::ImageView; MAX_FRAMES_IN_FLIGHT],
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
        let lut_config = LutConfig::default();
        let dof_config = DepthOfFieldConfig::default();
        let motion_blur_config = MotionBlurConfig::default();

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

        let dof_bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_count(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_count(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_count(1)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        let dof_set_layout = unsafe {
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&dof_bindings),
                None,
            )?
        };
        let (dof_pipeline_layout, dof_pipeline) = create_compute_pipeline_with_push(
            device,
            POST_DOF_SPV,
            dof_set_layout,
            std::mem::size_of::<DofPushConstants>() as u32,
        )?;

        let mb_bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_count(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_count(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_count(1)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(3)
                .descriptor_count(1)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        let motion_blur_set_layout = unsafe {
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&mb_bindings),
                None,
            )?
        };
        let (motion_blur_pipeline_layout, motion_blur_pipeline) =
            create_compute_pipeline_with_push(
                device,
                POST_MOTION_BLUR_SPV,
                motion_blur_set_layout,
                0,
            )?;

        let lut_set_layout = unsafe {
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&dof_bindings),
                None,
            )?
        };
        let (lut_pipeline_layout, lut_pipeline) = create_compute_pipeline_with_push(
            device,
            POST_LUT_SPV,
            lut_set_layout,
            std::mem::size_of::<LutPushConstants>() as u32,
        )?;

        let total_sets = ((BLOOM_MIP_LEVELS * 3 + 10) * MAX_FRAMES_IN_FLIGHT) as u32;
        let pool_sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(
                    (((BLOOM_MIP_LEVELS * 3 + 14) * MAX_FRAMES_IN_FLIGHT)
                        + MAX_FRAMES_IN_FLIGHT
                        + MAX_FRAMES_IN_FLIGHT * (BLOOM_MIP_LEVELS + 5)) as u32,
                ),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(total_sets),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count((MAX_FRAMES_IN_FLIGHT * 4) as u32),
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
        set_layouts.extend(std::iter::repeat_n(
            bloom_down_set_layout,
            BLOOM_MIP_LEVELS * 3 * MAX_FRAMES_IN_FLIGHT,
        ));
        set_layouts.extend(std::iter::repeat_n(ssao_set_layout, MAX_FRAMES_IN_FLIGHT));
        set_layouts.extend(std::iter::repeat_n(
            composite_set_layout,
            MAX_FRAMES_IN_FLIGHT,
        ));
        set_layouts.extend(std::iter::repeat_n(
            bloom_down_set_layout,
            MAX_FRAMES_IN_FLIGHT,
        ));
        set_layouts.extend(std::iter::repeat_n(dof_set_layout, MAX_FRAMES_IN_FLIGHT));
        set_layouts.extend(std::iter::repeat_n(
            motion_blur_set_layout,
            MAX_FRAMES_IN_FLIGHT,
        ));
        set_layouts.extend(std::iter::repeat_n(lut_set_layout, MAX_FRAMES_IN_FLIGHT));
        set_layouts.extend(std::iter::repeat_n(
            bloom_down_set_layout,
            MAX_FRAMES_IN_FLIGHT,
        ));
        set_layouts.extend(std::iter::repeat_n(dof_set_layout, MAX_FRAMES_IN_FLIGHT));
        set_layouts.extend(std::iter::repeat_n(
            motion_blur_set_layout,
            MAX_FRAMES_IN_FLIGHT,
        ));
        set_layouts.extend(std::iter::repeat_n(lut_set_layout, MAX_FRAMES_IN_FLIGHT));
        let allocated = unsafe {
            device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(descriptor_pool)
                    .set_layouts(&set_layouts),
            )?
        };
        let mut cursor = 0usize;
        let mut bloom_down_sets_arr = [[vk::DescriptorSet::null(); BLOOM_MIP_LEVELS]; MAX_FRAMES_IN_FLIGHT];
        let mut bloom_blur_h_sets_arr = [[vk::DescriptorSet::null(); BLOOM_MIP_LEVELS]; MAX_FRAMES_IN_FLIGHT];
        let mut bloom_blur_v_sets_arr = [[vk::DescriptorSet::null(); BLOOM_MIP_LEVELS]; MAX_FRAMES_IN_FLIGHT];
        for f in 0..MAX_FRAMES_IN_FLIGHT {
            bloom_down_sets_arr[f] =
                allocated[cursor..cursor + BLOOM_MIP_LEVELS]
                    .try_into()
                    .map_err(|_| {
                        RendererError::VulkanError(
                            "unexpected bloom_down descriptor set count".to_string(),
                        )
                    })?;
            cursor += BLOOM_MIP_LEVELS;
            bloom_blur_h_sets_arr[f] =
                allocated[cursor..cursor + BLOOM_MIP_LEVELS]
                    .try_into()
                    .map_err(|_| {
                        RendererError::VulkanError(
                            "unexpected bloom_blur_h descriptor set count".to_string(),
                        )
                    })?;
            cursor += BLOOM_MIP_LEVELS;
            bloom_blur_v_sets_arr[f] =
                allocated[cursor..cursor + BLOOM_MIP_LEVELS]
                    .try_into()
                    .map_err(|_| {
                        RendererError::VulkanError(
                            "unexpected bloom_blur_v descriptor set count".to_string(),
                        )
                    })?;
            cursor += BLOOM_MIP_LEVELS;
        }
        let ssao_sets: [vk::DescriptorSet; MAX_FRAMES_IN_FLIGHT] =
            allocated[cursor..cursor + MAX_FRAMES_IN_FLIGHT]
                .try_into()
                .map_err(|_| {
                    RendererError::VulkanError("unexpected ssao descriptor set count".to_string())
                })?;
        cursor += MAX_FRAMES_IN_FLIGHT;
        let composite_sets: [vk::DescriptorSet; MAX_FRAMES_IN_FLIGHT] =
            allocated[cursor..cursor + MAX_FRAMES_IN_FLIGHT]
                .try_into()
                .map_err(|_| {
                    RendererError::VulkanError(
                        "unexpected composite descriptor set count".to_string(),
                    )
                })?;
        cursor += MAX_FRAMES_IN_FLIGHT;
        let fxaa_sets: [vk::DescriptorSet; MAX_FRAMES_IN_FLIGHT] =
            allocated[cursor..cursor + MAX_FRAMES_IN_FLIGHT]
                .try_into()
                .map_err(|_| {
                    RendererError::VulkanError("unexpected fxaa descriptor set count".to_string())
                })?;
        cursor += MAX_FRAMES_IN_FLIGHT;
        let dof_sets: [vk::DescriptorSet; MAX_FRAMES_IN_FLIGHT] =
            allocated[cursor..cursor + MAX_FRAMES_IN_FLIGHT]
                .try_into()
                .map_err(|_| {
                    RendererError::VulkanError("unexpected dof descriptor set count".to_string())
                })?;
        cursor += MAX_FRAMES_IN_FLIGHT;
        let motion_blur_sets: [vk::DescriptorSet; MAX_FRAMES_IN_FLIGHT] =
            allocated[cursor..cursor + MAX_FRAMES_IN_FLIGHT]
                .try_into()
                .map_err(|_| {
                    RendererError::VulkanError(
                        "unexpected motion blur descriptor set count".to_string(),
                    )
                })?;
        cursor += MAX_FRAMES_IN_FLIGHT;
        let lut_sets: [vk::DescriptorSet; MAX_FRAMES_IN_FLIGHT] =
            allocated[cursor..cursor + MAX_FRAMES_IN_FLIGHT]
                .try_into()
                .map_err(|_| {
                    RendererError::VulkanError("unexpected lut descriptor set count".to_string())
                })?;
        cursor += MAX_FRAMES_IN_FLIGHT;
        let fxaa_sets_alt: [vk::DescriptorSet; MAX_FRAMES_IN_FLIGHT] =
            allocated[cursor..cursor + MAX_FRAMES_IN_FLIGHT]
                .try_into()
                .map_err(|_| {
                    RendererError::VulkanError(
                        "unexpected fxaa alt descriptor set count".to_string(),
                    )
                })?;
        cursor += MAX_FRAMES_IN_FLIGHT;
        let dof_sets_alt: [vk::DescriptorSet; MAX_FRAMES_IN_FLIGHT] =
            allocated[cursor..cursor + MAX_FRAMES_IN_FLIGHT]
                .try_into()
                .map_err(|_| {
                    RendererError::VulkanError(
                        "unexpected dof alt descriptor set count".to_string(),
                    )
                })?;
        cursor += MAX_FRAMES_IN_FLIGHT;
        let motion_blur_sets_alt: [vk::DescriptorSet; MAX_FRAMES_IN_FLIGHT] =
            allocated[cursor..cursor + MAX_FRAMES_IN_FLIGHT]
                .try_into()
                .map_err(|_| {
                    RendererError::VulkanError(
                        "unexpected motion blur alt descriptor set count".to_string(),
                    )
                })?;
        cursor += MAX_FRAMES_IN_FLIGHT;
        let lut_sets_alt: [vk::DescriptorSet; MAX_FRAMES_IN_FLIGHT] =
            allocated[cursor..cursor + MAX_FRAMES_IN_FLIGHT]
                .try_into()
                .map_err(|_| {
                    RendererError::VulkanError(
                        "unexpected lut alt descriptor set count".to_string(),
                    )
                })?;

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

        let mut motion_blur_uniform_buffers = [
            (vk::Buffer::null(), vk::DeviceMemory::null(), std::ptr::null_mut()),
            (vk::Buffer::null(), vk::DeviceMemory::null(), std::ptr::null_mut()),
        ];
        let mb_ubo_size = std::mem::size_of::<MotionBlurUniforms>() as vk::DeviceSize;
        for slot in &mut motion_blur_uniform_buffers {
            let buffer = unsafe {
                device.create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(mb_ubo_size)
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
                device.map_memory(memory, 0, mb_ubo_size, vk::MemoryMapFlags::empty())? as *mut u8
            };
            *slot = (buffer, memory, ptr);
        }

        let identity_lut = generate_identity_lut_3d(DEFAULT_LUT_SIZE);
        let (lut_image, lut_memory, lut_view) = create_lut_texture_3d(
            instance,
            physical_device,
            device,
            command_pool,
            graphics_queue,
            DEFAULT_LUT_SIZE,
            &identity_lut,
        )?;
        let lut_size = DEFAULT_LUT_SIZE;

        let kernel_vec = ssao_hemisphere_kernel(SSAO_KERNEL_SIZE);
        let mut ssao_kernel = [[0.0f32; 4]; SSAO_KERNEL_SIZE];
        for (dst, src) in ssao_kernel.iter_mut().zip(kernel_vec.iter()) {
            *dst = [src[0], src[1], src[2], 0.0];
        }

        let oit_render_pass = create_oit_render_pass(device, depth_format)?;
        let oit_pipeline =
            create_oit_pipeline(device, oit_render_pass, lit_pipeline_layout, vert_spv_words)?;

        let mut frame_targets = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);
        for f in 0..MAX_FRAMES_IN_FLIGHT {
            let (bloom_mips, bloom_blur_temp, ssao_image, scratch_image) =
                Self::alloc_targets(instance, physical_device, device, extent, format)?;
            let (oit_accum, oit_reveal) =
                Self::alloc_oit_targets(instance, physical_device, device, extent)?;
            let oit_framebuffer = create_oit_framebuffer(
                device,
                oit_render_pass,
                oit_accum.view,
                oit_reveal.view,
                depth_src_views[f],
                extent,
            )?;
            frame_targets.push(PostFrameTargets {
                bloom_down_sets: bloom_down_sets_arr[f],
                bloom_blur_h_sets: bloom_blur_h_sets_arr[f],
                bloom_blur_v_sets: bloom_blur_v_sets_arr[f],
                fxaa_set: fxaa_sets[f],
                dof_set: dof_sets[f],
                motion_blur_set: motion_blur_sets[f],
                lut_set: lut_sets[f],
                fxaa_set_alt: fxaa_sets_alt[f],
                dof_set_alt: dof_sets_alt[f],
                motion_blur_set_alt: motion_blur_sets_alt[f],
                lut_set_alt: lut_sets_alt[f],
                bloom_mips,
                bloom_blur_temp,
                ssao_image,
                scratch_image,
                oit_accum,
                oit_reveal,
                oit_framebuffer,
                layouts_initialized: false,
            });
        }
        let mut iter = frame_targets.into_iter();
        let f0 = iter
            .next()
            .ok_or_else(|| RendererError::VulkanError("missing post frame 0".to_string()))?;
        let f1 = iter
            .next()
            .ok_or_else(|| RendererError::VulkanError("missing post frame 1".to_string()))?;

        let res = Self {
            bloom_config,
            ssao_config,
            fog_config,
            fxaa_config,
            lut_config,
            dof_config,
            motion_blur_config,
            format,
            sampler,
            descriptor_pool,
            bloom_down_set_layout,
            bloom_down_pipeline_layout,
            bloom_down_pipeline,
            bloom_blur_pipeline_layout,
            bloom_blur_pipeline,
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
            dof_set_layout,
            dof_pipeline_layout,
            dof_pipeline,
            motion_blur_set_layout,
            motion_blur_pipeline_layout,
            motion_blur_pipeline,
            motion_blur_uniform_buffers,
            lut_set_layout,
            lut_pipeline_layout,
            lut_pipeline,
            lut_image,
            lut_memory,
            lut_view,
            lut_size,
            oit_render_pass,
            oit_pipeline,
            frames: [f0, f1],
        };
        res.write_descriptors(device, hdr_color_views, depth_src_views);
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
        hdr_color_views: &[vk::ImageView; MAX_FRAMES_IN_FLIGHT],
        depth_src_views: &[vk::ImageView; MAX_FRAMES_IN_FLIGHT],
    ) {
        for frame in 0..MAX_FRAMES_IN_FLIGHT {
            let f = &self.frames[frame];
            let hdr_color_view = hdr_color_views[frame];
            let depth_src_view = depth_src_views[frame];
            for i in 0..BLOOM_MIP_LEVELS {
                let down_src_view = if i == 0 {
                    hdr_color_view
                } else {
                    f.bloom_mips[i - 1].view
                };
                let down_src_info = [vk::DescriptorImageInfo::default()
                    .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    .image_view(down_src_view)
                    .sampler(self.sampler)];
                let down_dst_info = [vk::DescriptorImageInfo::default()
                    .image_layout(vk::ImageLayout::GENERAL)
                    .image_view(f.bloom_mips[i].view)];
                let h_src_info = [vk::DescriptorImageInfo::default()
                    .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    .image_view(f.bloom_mips[i].view)
                    .sampler(self.sampler)];
                let h_dst_info = [vk::DescriptorImageInfo::default()
                    .image_layout(vk::ImageLayout::GENERAL)
                    .image_view(f.bloom_blur_temp[i].view)];
                let v_src_info = [vk::DescriptorImageInfo::default()
                    .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    .image_view(f.bloom_blur_temp[i].view)
                    .sampler(self.sampler)];
                let v_dst_info = [vk::DescriptorImageInfo::default()
                    .image_layout(vk::ImageLayout::GENERAL)
                    .image_view(f.bloom_mips[i].view)];
                let writes = [
                    vk::WriteDescriptorSet::default()
                        .dst_set(f.bloom_down_sets[i])
                        .dst_binding(0)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(&down_src_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(f.bloom_down_sets[i])
                        .dst_binding(1)
                        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                        .image_info(&down_dst_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(f.bloom_blur_h_sets[i])
                        .dst_binding(0)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(&h_src_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(f.bloom_blur_h_sets[i])
                        .dst_binding(1)
                        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                        .image_info(&h_dst_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(f.bloom_blur_v_sets[i])
                        .dst_binding(0)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(&v_src_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(f.bloom_blur_v_sets[i])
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
                .image_view(f.ssao_image.view)];
            let ssao_ubo_info = [vk::DescriptorBufferInfo::default()
                .buffer(self.ssao_uniform_buffers[frame].0)
                .offset(0)
                .range(std::mem::size_of::<SsaoUniforms>() as vk::DeviceSize)];
            let ssao_writes = [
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
                    .buffer_info(&ssao_ubo_info),
            ];
            unsafe { device.update_descriptor_sets(&ssao_writes, &[]) };

            let hdr_info = [vk::DescriptorImageInfo::default()
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .image_view(hdr_color_view)
                .sampler(self.sampler)];
            let bloom_infos: Vec<vk::DescriptorImageInfo> = f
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
                .image_view(f.ssao_image.view)
                .sampler(self.sampler)];
            let scratch_dst_info = [vk::DescriptorImageInfo::default()
                .image_layout(vk::ImageLayout::GENERAL)
                .image_view(f.scratch_image.view)];
            let oit_accum_info = [vk::DescriptorImageInfo::default()
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .image_view(f.oit_accum.view)
                .sampler(self.sampler)];
            let oit_reveal_info = [vk::DescriptorImageInfo::default()
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .image_view(f.oit_reveal.view)
                .sampler(self.sampler)];
            let fog_ubo_info = [vk::DescriptorBufferInfo::default()
                .buffer(self.fog_uniform_buffers[frame].0)
                .offset(0)
                .range(std::mem::size_of::<FogUniforms>() as vk::DeviceSize)];
            let comp_writes = [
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
            unsafe { device.update_descriptor_sets(&comp_writes, &[]) };

            let fxaa_writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(f.fxaa_set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&hdr_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(f.fxaa_set)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(&scratch_dst_info),
            ];
            let dof_writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(f.dof_set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&hdr_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(f.dof_set)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&depth_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(f.dof_set)
                    .dst_binding(2)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(&scratch_dst_info),
            ];
            let mb_ubo_info = [vk::DescriptorBufferInfo::default()
                .buffer(self.motion_blur_uniform_buffers[frame].0)
                .offset(0)
                .range(std::mem::size_of::<MotionBlurUniforms>() as vk::DeviceSize)];
            let mb_writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(f.motion_blur_set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&hdr_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(f.motion_blur_set)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&depth_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(f.motion_blur_set)
                    .dst_binding(2)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(&scratch_dst_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(f.motion_blur_set)
                    .dst_binding(3)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .buffer_info(&mb_ubo_info),
            ];
            let lut_info = [vk::DescriptorImageInfo::default()
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .image_view(self.lut_view)
                .sampler(self.sampler)];
            let lut_writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(f.lut_set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&hdr_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(f.lut_set)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&lut_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(f.lut_set)
                    .dst_binding(2)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(&scratch_dst_info),
            ];
            let scratch_read_info = [vk::DescriptorImageInfo::default()
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .image_view(f.scratch_image.view)
                .sampler(self.sampler)];
            let hdr_dst_info = [vk::DescriptorImageInfo::default()
                .image_layout(vk::ImageLayout::GENERAL)
                .image_view(hdr_color_view)];
            let fxaa_alt_writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(f.fxaa_set_alt)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&scratch_read_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(f.fxaa_set_alt)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(&hdr_dst_info),
            ];
            let dof_alt_writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(f.dof_set_alt)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&scratch_read_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(f.dof_set_alt)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&depth_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(f.dof_set_alt)
                    .dst_binding(2)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(&hdr_dst_info),
            ];
            let mb_alt_writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(f.motion_blur_set_alt)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&scratch_read_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(f.motion_blur_set_alt)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&depth_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(f.motion_blur_set_alt)
                    .dst_binding(2)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(&hdr_dst_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(f.motion_blur_set_alt)
                    .dst_binding(3)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .buffer_info(&mb_ubo_info),
            ];
            let lut_alt_writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(f.lut_set_alt)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&scratch_read_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(f.lut_set_alt)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&lut_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(f.lut_set_alt)
                    .dst_binding(2)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(&hdr_dst_info),
            ];
            unsafe {
                device.update_descriptor_sets(&fxaa_writes, &[]);
                device.update_descriptor_sets(&dof_writes, &[]);
                device.update_descriptor_sets(&mb_writes, &[]);
                device.update_descriptor_sets(&lut_writes, &[]);
                device.update_descriptor_sets(&fxaa_alt_writes, &[]);
                device.update_descriptor_sets(&dof_alt_writes, &[]);
                device.update_descriptor_sets(&mb_alt_writes, &[]);
                device.update_descriptor_sets(&lut_alt_writes, &[]);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn rebuild(
        &mut self,
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        device: &ash::Device,
        extent: vk::Extent2D,
        format: vk::Format,
        hdr_color_views: &[vk::ImageView; MAX_FRAMES_IN_FLIGHT],
        depth_src_views: &[vk::ImageView; MAX_FRAMES_IN_FLIGHT],
    ) -> Result<(), RendererError> {
        self.format = format;
        for (frame, f) in self.frames.iter_mut().enumerate() {
            f.destroy(device);
            let (bloom_mips, bloom_blur_temp, ssao_image, scratch_image) =
                Self::alloc_targets(instance, physical_device, device, extent, format)?;
            let (oit_accum, oit_reveal) =
                Self::alloc_oit_targets(instance, physical_device, device, extent)?;
            let oit_framebuffer = create_oit_framebuffer(
                device,
                self.oit_render_pass,
                oit_accum.view,
                oit_reveal.view,
                depth_src_views[frame],
                extent,
            )?;
            f.bloom_mips = bloom_mips;
            f.bloom_blur_temp = bloom_blur_temp;
            f.ssao_image = ssao_image;
            f.scratch_image = scratch_image;
            f.oit_accum = oit_accum;
            f.oit_reveal = oit_reveal;
            f.oit_framebuffer = oit_framebuffer;
            f.layouts_initialized = false;
        }
        self.write_descriptors(device, hdr_color_views, depth_src_views);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn replace_lut_data(
        &mut self,
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        device: &ash::Device,
        command_pool: vk::CommandPool,
        graphics_queue: vk::Queue,
        size: u32,
        data: &[[f32; 4]],
    ) -> Result<(), RendererError> {
        let (new_img, new_mem, new_view) = create_lut_texture_3d(
            instance,
            physical_device,
            device,
            command_pool,
            graphics_queue,
            size,
            data,
        )?;
        unsafe {
            let _ = device.device_wait_idle();
            if self.lut_view != vk::ImageView::null() {
                device.destroy_image_view(self.lut_view, None);
            }
            if self.lut_image != vk::Image::null() {
                device.destroy_image(self.lut_image, None);
            }
            if self.lut_memory != vk::DeviceMemory::null() {
                device.free_memory(self.lut_memory, None);
            }
        }
        self.lut_image = new_img;
        self.lut_memory = new_mem;
        self.lut_view = new_view;
        self.lut_size = size;
        self.lut_config.size = size;
        let lut_info = [vk::DescriptorImageInfo::default()
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .image_view(self.lut_view)
            .sampler(self.sampler)];
        for f in &self.frames {
            let writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(f.lut_set)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&lut_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(f.lut_set_alt)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&lut_info),
            ];
            unsafe { device.update_descriptor_sets(&writes, &[]) };
        }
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
        dof_active: bool,
        motion_blur_active: bool,
        lut_active: bool,
        prev_view_proj: Mat4,
        prev_view_proj_valid: bool,
    ) {
        let active_mips = self.bloom_config.mip_levels.clamp(1, BLOOM_MIP_LEVELS);
        let init_needed = !self.frames[frame].layouts_initialized;
        let depth_needed = ssao_active || fog_active || dof_active || motion_blur_active;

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
            let pf = &mut self.frames[frame];
            let mut init_barriers = Vec::with_capacity(pf.bloom_mips.len() * 2 + 3);
            for mip in &pf.bloom_mips {
                init_barriers.push(image_barrier(
                    mip.image,
                    vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::AccessFlags::empty(),
                    vk::AccessFlags::SHADER_READ,
                ));
            }
            for tmp in &pf.bloom_blur_temp {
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
                pf.ssao_image.image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::AccessFlags::empty(),
                vk::AccessFlags::SHADER_READ,
            ));
            if !oit_active {
                init_barriers.push(image_barrier(
                    pf.oit_accum.image,
                    vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::AccessFlags::empty(),
                    vk::AccessFlags::SHADER_READ,
                ));
                init_barriers.push(image_barrier(
                    pf.oit_reveal.image,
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
            pf.layouts_initialized = true;
        }
        let pf = &self.frames[frame];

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
                pf.ssao_image.image,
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
                    pf.ssao_image.extent.width.div_ceil(8),
                    pf.ssao_image.extent.height.div_ceil(8),
                    1,
                );
                let end_barriers = [image_barrier(
                    pf.ssao_image.image,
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
                let mip_ext = pf.bloom_mips[i].extent;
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
                        pf.bloom_mips[i].image,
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
                        &[pf.bloom_down_sets[i]],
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
                        pf.bloom_mips[i].image,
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
                let mip_ext = pf.bloom_mips[i].extent;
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
                        pf.bloom_blur_temp[i].image,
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
                        &[pf.bloom_blur_h_sets[i]],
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
                            pf.bloom_blur_temp[i].image,
                            vk::ImageAspectFlags::COLOR,
                            vk::ImageLayout::GENERAL,
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                            vk::AccessFlags::SHADER_WRITE,
                            vk::AccessFlags::SHADER_READ,
                        ),
                        image_barrier(
                            pf.bloom_mips[i].image,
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
                        &[pf.bloom_blur_v_sets[i]],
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
                        pf.bloom_mips[i].image,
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
                pf.scratch_image.image,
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

            // Ping-pong post passes directly between scratch_image and hdr_color_image
            // without intermediate full-res vkCmdCopyImage passes (B-225).
            // Composite wrote to scratch_image while hdr_color_image stayed SHADER_READ_ONLY_OPTIMAL.
            let mut in_scratch = true;
            let ping_pong = |src_is_scratch: bool| {
                if src_is_scratch {
                    [
                        image_barrier(
                            pf.scratch_image.image,
                            vk::ImageAspectFlags::COLOR,
                            vk::ImageLayout::GENERAL,
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                            vk::AccessFlags::SHADER_WRITE,
                            vk::AccessFlags::SHADER_READ,
                        ),
                        image_barrier(
                            hdr_color_image,
                            vk::ImageAspectFlags::COLOR,
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                            vk::ImageLayout::GENERAL,
                            vk::AccessFlags::SHADER_READ,
                            vk::AccessFlags::SHADER_WRITE,
                        ),
                    ]
                } else {
                    [
                        image_barrier(
                            hdr_color_image,
                            vk::ImageAspectFlags::COLOR,
                            vk::ImageLayout::GENERAL,
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                            vk::AccessFlags::SHADER_WRITE,
                            vk::AccessFlags::SHADER_READ,
                        ),
                        image_barrier(
                            pf.scratch_image.image,
                            vk::ImageAspectFlags::COLOR,
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                            vk::ImageLayout::GENERAL,
                            vk::AccessFlags::SHADER_READ,
                            vk::AccessFlags::SHADER_WRITE,
                        ),
                    ]
                }
            };
            if dof_active {
                let dof_pc = DofPushConstants {
                    params0: [
                        self.dof_config.focus_distance.max(0.01),
                        self.dof_config.focus_range.max(0.0),
                        self.dof_config.max_blur_radius.max(0.0),
                        self.dof_config.near_blur_scale.max(0.0),
                    ],
                    params1: [
                        self.dof_config.far_blur_scale.max(0.0),
                        camera.near().max(1e-4),
                        camera.far().max(camera.near() + 1.0),
                        0.0,
                    ],
                };
                let begin = ping_pong(in_scratch);
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &begin,
                );
                let set = if in_scratch {
                    pf.dof_set_alt
                } else {
                    pf.dof_set
                };
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.dof_pipeline);
                device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.dof_pipeline_layout,
                    0,
                    &[set],
                    &[],
                );
                device.cmd_push_constants(
                    cmd,
                    self.dof_pipeline_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&dof_pc),
                );
                device.cmd_dispatch(cmd, extent.width.div_ceil(8), extent.height.div_ceil(8), 1);
                in_scratch = !in_scratch;
            }
            if motion_blur_active {
                let mb_ubo = MotionBlurUniforms {
                    inv_view_proj: inv_view_proj.to_cols_array_2d(),
                    prev_view_proj: prev_view_proj.to_cols_array_2d(),
                    params: [
                        self.motion_blur_config.strength.clamp(0.0, 2.0),
                        self.motion_blur_config.max_velocity_px.max(1.0),
                        self.motion_blur_config.sample_count.clamp(1, 16) as f32,
                        if prev_view_proj_valid { 1.0 } else { 0.0 },
                    ],
                };
                std::ptr::copy_nonoverlapping(
                    (&mb_ubo as *const MotionBlurUniforms).cast::<u8>(),
                    self.motion_blur_uniform_buffers[frame].2,
                    std::mem::size_of::<MotionBlurUniforms>(),
                );
                let begin = ping_pong(in_scratch);
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &begin,
                );
                let set = if in_scratch {
                    pf.motion_blur_set_alt
                } else {
                    pf.motion_blur_set
                };
                device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.motion_blur_pipeline,
                );
                device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.motion_blur_pipeline_layout,
                    0,
                    &[set],
                    &[],
                );
                device.cmd_dispatch(cmd, extent.width.div_ceil(8), extent.height.div_ceil(8), 1);
                in_scratch = !in_scratch;
            }
            if lut_active {
                let lut_pc = LutPushConstants {
                    params: [
                        self.lut_config.intensity.clamp(0.0, 1.0),
                        self.lut_size.max(2) as f32,
                        0.0,
                        0.0,
                    ],
                };
                let begin = ping_pong(in_scratch);
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &begin,
                );
                let set = if in_scratch {
                    pf.lut_set_alt
                } else {
                    pf.lut_set
                };
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.lut_pipeline);
                device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.lut_pipeline_layout,
                    0,
                    &[set],
                    &[],
                );
                device.cmd_push_constants(
                    cmd,
                    self.lut_pipeline_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&lut_pc),
                );
                device.cmd_dispatch(cmd, extent.width.div_ceil(8), extent.height.div_ceil(8), 1);
                in_scratch = !in_scratch;
            }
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
                let fxaa_begin = ping_pong(in_scratch);
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &fxaa_begin,
                );
                let set = if in_scratch {
                    pf.fxaa_set_alt
                } else {
                    pf.fxaa_set
                };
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
                    &[set],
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
                in_scratch = !in_scratch;
            }
            if in_scratch {
                let copy_begin = [
                    image_barrier(
                        pf.scratch_image.image,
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
                    pf.scratch_image.image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    hdr_color_image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &copy,
                );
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
            } else {
                let restore = [image_barrier(
                    hdr_color_image,
                    vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::GENERAL,
                    hdr_layout,
                    vk::AccessFlags::SHADER_WRITE,
                    vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                )];
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &restore,
                );
            }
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
        for f in &mut self.frames {
            f.destroy(device);
        }
        unsafe {
            device.destroy_pipeline(self.oit_pipeline, None);
            device.destroy_render_pass(self.oit_render_pass, None);
        }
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
        for (buf, mem, ptr) in self.motion_blur_uniform_buffers {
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
            if self.lut_view != vk::ImageView::null() {
                device.destroy_image_view(self.lut_view, None);
            }
            if self.lut_image != vk::Image::null() {
                device.destroy_image(self.lut_image, None);
            }
            if self.lut_memory != vk::DeviceMemory::null() {
                device.free_memory(self.lut_memory, None);
            }
            device.destroy_descriptor_pool(self.descriptor_pool, None);
            device.destroy_pipeline(self.lut_pipeline, None);
            device.destroy_pipeline_layout(self.lut_pipeline_layout, None);
            device.destroy_descriptor_set_layout(self.lut_set_layout, None);
            device.destroy_pipeline(self.motion_blur_pipeline, None);
            device.destroy_pipeline_layout(self.motion_blur_pipeline_layout, None);
            device.destroy_descriptor_set_layout(self.motion_blur_set_layout, None);
            device.destroy_pipeline(self.dof_pipeline, None);
            device.destroy_pipeline_layout(self.dof_pipeline_layout, None);
            device.destroy_descriptor_set_layout(self.dof_set_layout, None);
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

pub(crate) fn create_lut_texture_3d(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    device: &ash::Device,
    command_pool: vk::CommandPool,
    graphics_queue: vk::Queue,
    size: u32,
    data: &[[f32; 4]],
) -> Result<(vk::Image, vk::DeviceMemory, vk::ImageView), RendererError> {
    let expected = (size as usize)
        .checked_mul(size as usize)
        .and_then(|v| v.checked_mul(size as usize))
        .ok_or_else(|| RendererError::VulkanError("LUT size overflow".to_string()))?;
    if size < 2 || data.len() != expected {
        return Err(RendererError::VulkanError(format!(
            "invalid 3D LUT data: size={size}, len={} (expected {expected})",
            data.len()
        )));
    }
    let mut pixels = Vec::with_capacity(expected * 4);
    for px in data {
        pixels.push((px[0].clamp(0.0, 1.0) * 255.0).round() as u8);
        pixels.push((px[1].clamp(0.0, 1.0) * 255.0).round() as u8);
        pixels.push((px[2].clamp(0.0, 1.0) * 255.0).round() as u8);
        pixels.push((px[3].clamp(0.0, 1.0) * 255.0).round() as u8);
    }
    let byte_len = pixels.len() as vk::DeviceSize;
    let (staging_buf, staging_mem) = create_buffer(
        instance,
        physical_device,
        device,
        byte_len,
        vk::BufferUsageFlags::TRANSFER_SRC,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )?;
    let mapped = unsafe {
        device.map_memory(staging_mem, 0, byte_len, vk::MemoryMapFlags::empty())?
    } as *mut u8;
    unsafe {
        std::ptr::copy_nonoverlapping(pixels.as_ptr(), mapped, pixels.len());
        device.unmap_memory(staging_mem);
    }

    let img_info = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_3D)
        .format(vk::Format::R8G8B8A8_UNORM)
        .extent(vk::Extent3D {
            width: size,
            height: size,
            depth: size,
        })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(vk::ImageLayout::UNDEFINED);
    let image = unsafe { device.create_image(&img_info, None)? };
    let req = unsafe { device.get_image_memory_requirements(image) };
    let mem_type = find_memory_type(
        instance,
        physical_device,
        req.memory_type_bits,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    let memory = unsafe {
        device.allocate_memory(
            &vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(mem_type),
            None,
        )?
    };
    unsafe { device.bind_image_memory(image, memory, 0)? };

    let cmd = begin_single_time_commands(device, command_pool)?;
    let to_dst = [image_barrier(
        image,
        vk::ImageAspectFlags::COLOR,
        vk::ImageLayout::UNDEFINED,
        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        vk::AccessFlags::empty(),
        vk::AccessFlags::TRANSFER_WRITE,
    )];
    let region = [vk::BufferImageCopy::default()
        .image_subresource(vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        })
        .image_extent(vk::Extent3D {
            width: size,
            height: size,
            depth: size,
        })];
    let to_read = [image_barrier(
        image,
        vk::ImageAspectFlags::COLOR,
        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        vk::AccessFlags::TRANSFER_WRITE,
        vk::AccessFlags::SHADER_READ,
    )];
    unsafe {
        device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &to_dst,
        );
        device.cmd_copy_buffer_to_image(
            cmd,
            staging_buf,
            image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &region,
        );
        device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &to_read,
        );
    }
    end_single_time_commands(device, command_pool, graphics_queue, cmd)?;
    unsafe {
        device.destroy_buffer(staging_buf, None);
        device.free_memory(staging_mem, None);
    }

    let view_info = vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(vk::ImageViewType::TYPE_3D)
        .format(vk::Format::R8G8B8A8_UNORM)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        });
    let view = unsafe { device.create_image_view(&view_info, None)? };
    Ok((image, memory, view))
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
