// Copyright (C) 2016-2026 Chris Liebert
// Vulkan GPU frustum culling and multi-draw indirect command buffers (B-143).

use super::*;
use crate::culling::{DrawIndexedIndirectCommand, GpuCullObject, GpuCullUniforms};

pub(crate) const GPU_FRUSTUM_CULL_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/shaders/gpu_frustum_cull.comp.spv"));

const INITIAL_CULL_OBJECT_CAP: usize = 256;
const INITIAL_CULL_BATCH_CAP: usize = 64;

/// Per-frame GPU buffers for compute frustum culling and multi-draw indirect.
pub(crate) struct GpuCullFrameBuffers {
    pub(crate) ubo_buf: vk::Buffer,
    pub(crate) ubo_mem: vk::DeviceMemory,
    pub(crate) ubo_mapped: *mut u8,
    pub(crate) objects_buf: vk::Buffer,
    pub(crate) objects_mem: vk::DeviceMemory,
    pub(crate) objects_mapped: *mut u8,
    pub(crate) objects_cap: usize,
    pub(crate) indirect_buf: vk::Buffer,
    pub(crate) indirect_mem: vk::DeviceMemory,
    pub(crate) indirect_cap: usize,
    pub(crate) count_buf: vk::Buffer,
    pub(crate) count_mem: vk::DeviceMemory,
    pub(crate) count_mapped: *mut u8,
    pub(crate) count_cap: usize,
    pub(crate) descriptor_set: vk::DescriptorSet,
    pub(crate) last_hiz_view: vk::ImageView,
    pub(crate) last_hiz_sampler: vk::Sampler,
}

/// GPU frustum culling pipeline and double-buffered per-frame command/count buffers.
pub(crate) struct GpuCullResources {
    pub(crate) set_layout: vk::DescriptorSetLayout,
    pub(crate) pool: vk::DescriptorPool,
    pub(crate) pipeline_layout: vk::PipelineLayout,
    pub(crate) pipeline: vk::Pipeline,
    pub(crate) dummy_hiz_image: vk::Image,
    pub(crate) dummy_hiz_mem: vk::DeviceMemory,
    pub(crate) dummy_hiz_view: vk::ImageView,
    pub(crate) dummy_hiz_sampler: vk::Sampler,
    pub(crate) frames: [GpuCullFrameBuffers; MAX_FRAMES_IN_FLIGHT],
}

impl GpuCullResources {
    fn create_mapped_buffer(
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        device: &ash::Device,
        bytes: vk::DeviceSize,
        usage: vk::BufferUsageFlags,
    ) -> Result<(vk::Buffer, vk::DeviceMemory, *mut u8), RendererError> {
        let (buf, mem) = create_buffer(
            instance,
            physical_device,
            device,
            bytes.max(16),
            usage,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        let ptr = unsafe {
            device.map_memory(mem, 0, bytes.max(16), vk::MemoryMapFlags::empty())?
        } as *mut u8;
        unsafe {
            std::ptr::write_bytes(ptr, 0, bytes.max(16) as usize);
        }
        Ok((buf, mem, ptr))
    }

    pub(crate) fn create(
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        device: &ash::Device,
        command_pool: vk::CommandPool,
        graphics_queue: vk::Queue,
    ) -> Result<Self, RendererError> {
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
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_count(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(3)
                .descriptor_count(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(4)
                .descriptor_count(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        let set_layout = unsafe {
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )?
        };
        let (pipeline_layout, pipeline) =
            create_compute_pipeline_with_push(device, GPU_FRUSTUM_CULL_SPV, set_layout, 0)?;

        let pool_sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(MAX_FRAMES_IN_FLIGHT as u32),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(MAX_FRAMES_IN_FLIGHT as u32 * 3),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(MAX_FRAMES_IN_FLIGHT as u32),
        ];
        let pool = unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(MAX_FRAMES_IN_FLIGHT as u32)
                    .pool_sizes(&pool_sizes),
                None,
            )?
        };
        let layouts = [set_layout; MAX_FRAMES_IN_FLIGHT];
        let sets = unsafe {
            device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&layouts),
            )?
        };

        // 1x1 dummy R32_SFLOAT depth image so binding 4 is always valid when Hi-Z is disabled.
        let (dummy_hiz_image, dummy_hiz_mem, dummy_hiz_view) = create_image_and_view(
            instance,
            physical_device,
            device,
            vk::Extent2D {
                width: 1,
                height: 1,
            },
            vk::Format::R32_SFLOAT,
            vk::SampleCountFlags::TYPE_1,
            vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
            vk::ImageAspectFlags::COLOR,
        )?;
        let dummy_hiz_sampler = unsafe {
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
        {
            let cmd = begin_single_time_commands(device, command_pool)?;
            let range = vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            };
            let to_dst = [vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(dummy_hiz_image)
                .subresource_range(range)
                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)];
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
                device.cmd_clear_color_image(
                    cmd,
                    dummy_hiz_image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &vk::ClearColorValue {
                        float32: [1.0, 1.0, 1.0, 1.0],
                    },
                    &[range],
                );
                let to_read = [vk::ImageMemoryBarrier::default()
                    .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(dummy_hiz_image)
                    .subresource_range(range)
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)];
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
        }

        let ubo_bytes = std::mem::size_of::<GpuCullUniforms>() as vk::DeviceSize;
        let obj_bytes =
            (INITIAL_CULL_OBJECT_CAP * std::mem::size_of::<GpuCullObject>()) as vk::DeviceSize;
        let cmd_bytes = (INITIAL_CULL_OBJECT_CAP
            * std::mem::size_of::<DrawIndexedIndirectCommand>())
            as vk::DeviceSize;
        let count_bytes = (INITIAL_CULL_BATCH_CAP * std::mem::size_of::<u32>()) as vk::DeviceSize;

        let mut frame_vec = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);
        for &descriptor_set in sets.iter().take(MAX_FRAMES_IN_FLIGHT) {
            let (ubo_buf, ubo_mem, ubo_mapped) = Self::create_mapped_buffer(
                instance,
                physical_device,
                device,
                ubo_bytes,
                vk::BufferUsageFlags::UNIFORM_BUFFER,
            )?;
            let (objects_buf, objects_mem, objects_mapped) = Self::create_mapped_buffer(
                instance,
                physical_device,
                device,
                obj_bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER,
            )?;
            let (indirect_buf, indirect_mem) = create_buffer(
                instance,
                physical_device,
                device,
                cmd_bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::INDIRECT_BUFFER,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )?;
            let (count_buf, count_mem, count_mapped) = Self::create_mapped_buffer(
                instance,
                physical_device,
                device,
                count_bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::INDIRECT_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_DST,
            )?;
            let mut fb = GpuCullFrameBuffers {
                ubo_buf,
                ubo_mem,
                ubo_mapped,
                objects_buf,
                objects_mem,
                objects_mapped,
                objects_cap: INITIAL_CULL_OBJECT_CAP,
                indirect_buf,
                indirect_mem,
                indirect_cap: INITIAL_CULL_OBJECT_CAP,
                count_buf,
                count_mem,
                count_mapped,
                count_cap: INITIAL_CULL_BATCH_CAP,
                descriptor_set,
                last_hiz_view: vk::ImageView::null(),
                last_hiz_sampler: vk::Sampler::null(),
            };
            Self::write_frame_descriptors(device, &mut fb, dummy_hiz_view, dummy_hiz_sampler);
            frame_vec.push(fb);
        }
        let mut iter = frame_vec.into_iter();
        let f0 = iter.next().ok_or_else(|| {
            RendererError::VulkanError("missing GPU cull frame 0 buffers".to_string())
        })?;
        let f1 = iter.next().ok_or_else(|| {
            RendererError::VulkanError("missing GPU cull frame 1 buffers".to_string())
        })?;

        Ok(Self {
            set_layout,
            pool,
            pipeline_layout,
            pipeline,
            dummy_hiz_image,
            dummy_hiz_mem,
            dummy_hiz_view,
            dummy_hiz_sampler,
            frames: [f0, f1],
        })
    }

    pub(crate) fn write_frame_descriptors(
        device: &ash::Device,
        fb: &mut GpuCullFrameBuffers,
        hiz_view: vk::ImageView,
        hiz_sampler: vk::Sampler,
    ) {
        let ubo_info = [vk::DescriptorBufferInfo::default()
            .buffer(fb.ubo_buf)
            .offset(0)
            .range(std::mem::size_of::<GpuCullUniforms>() as vk::DeviceSize)];
        let obj_info = [vk::DescriptorBufferInfo::default()
            .buffer(fb.objects_buf)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let cmd_info = [vk::DescriptorBufferInfo::default()
            .buffer(fb.indirect_buf)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let count_info = [vk::DescriptorBufferInfo::default()
            .buffer(fb.count_buf)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let hiz_info = [vk::DescriptorImageInfo::default()
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .image_view(hiz_view)
            .sampler(hiz_sampler)];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(fb.descriptor_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .buffer_info(&ubo_info),
            vk::WriteDescriptorSet::default()
                .dst_set(fb.descriptor_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&obj_info),
            vk::WriteDescriptorSet::default()
                .dst_set(fb.descriptor_set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&cmd_info),
            vk::WriteDescriptorSet::default()
                .dst_set(fb.descriptor_set)
                .dst_binding(3)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&count_info),
            vk::WriteDescriptorSet::default()
                .dst_set(fb.descriptor_set)
                .dst_binding(4)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&hiz_info),
        ];
        unsafe { device.update_descriptor_sets(&writes, &[]) };
        fb.last_hiz_view = hiz_view;
        fb.last_hiz_sampler = hiz_sampler;
    }

    /// Grows per-frame GPU cull buffers if needed (retiring old buffers into `retired`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ensure_capacity(
        &mut self,
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        device: &ash::Device,
        frame: usize,
        object_count: usize,
        batch_count: usize,
        hiz_view: vk::ImageView,
        hiz_sampler: vk::Sampler,
        retired: &mut Vec<RetiredBuffer>,
    ) -> Result<(), RendererError> {
        let fb = &mut self.frames[frame];
        let mut need_rebind = false;

        if object_count > fb.objects_cap {
            let new_cap = object_count.max(INITIAL_CULL_OBJECT_CAP).next_power_of_two();
            let new_bytes = (new_cap * std::mem::size_of::<GpuCullObject>()) as vk::DeviceSize;
            let (new_buf, new_mem, new_ptr) = Self::create_mapped_buffer(
                instance,
                physical_device,
                device,
                new_bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER,
            )?;
            unsafe {
                if !fb.objects_mapped.is_null() {
                    device.unmap_memory(fb.objects_mem);
                }
            }
            retired.push(RetiredBuffer {
                buffer: fb.objects_buf,
                memory: fb.objects_mem,
            });
            fb.objects_buf = new_buf;
            fb.objects_mem = new_mem;
            fb.objects_mapped = new_ptr;
            fb.objects_cap = new_cap;
            need_rebind = true;
        }

        if object_count > fb.indirect_cap {
            let new_cap = object_count.max(INITIAL_CULL_OBJECT_CAP).next_power_of_two();
            let new_bytes =
                (new_cap * std::mem::size_of::<DrawIndexedIndirectCommand>()) as vk::DeviceSize;
            let (new_buf, new_mem) = create_buffer(
                instance,
                physical_device,
                device,
                new_bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::INDIRECT_BUFFER,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )?;
            retired.push(RetiredBuffer {
                buffer: fb.indirect_buf,
                memory: fb.indirect_mem,
            });
            fb.indirect_buf = new_buf;
            fb.indirect_mem = new_mem;
            fb.indirect_cap = new_cap;
            need_rebind = true;
        }

        if batch_count > fb.count_cap {
            let new_cap = batch_count.max(INITIAL_CULL_BATCH_CAP).next_power_of_two();
            let new_bytes = (new_cap * std::mem::size_of::<u32>()) as vk::DeviceSize;
            let (new_buf, new_mem, new_ptr) = Self::create_mapped_buffer(
                instance,
                physical_device,
                device,
                new_bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::INDIRECT_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_DST,
            )?;
            unsafe {
                if !fb.count_mapped.is_null() {
                    device.unmap_memory(fb.count_mem);
                }
            }
            retired.push(RetiredBuffer {
                buffer: fb.count_buf,
                memory: fb.count_mem,
            });
            fb.count_buf = new_buf;
            fb.count_mem = new_mem;
            fb.count_mapped = new_ptr;
            fb.count_cap = new_cap;
            need_rebind = true;
        }

        if need_rebind {
            Self::write_frame_descriptors(device, fb, hiz_view, hiz_sampler);
        }
        Ok(())
    }

    pub(crate) fn destroy(&mut self, device: &ash::Device) {
        unsafe {
            for fb in &mut self.frames {
                if !fb.ubo_mapped.is_null() {
                    device.unmap_memory(fb.ubo_mem);
                    fb.ubo_mapped = std::ptr::null_mut();
                }
                device.destroy_buffer(fb.ubo_buf, None);
                device.free_memory(fb.ubo_mem, None);

                if !fb.objects_mapped.is_null() {
                    device.unmap_memory(fb.objects_mem);
                    fb.objects_mapped = std::ptr::null_mut();
                }
                device.destroy_buffer(fb.objects_buf, None);
                device.free_memory(fb.objects_mem, None);

                device.destroy_buffer(fb.indirect_buf, None);
                device.free_memory(fb.indirect_mem, None);

                if !fb.count_mapped.is_null() {
                    device.unmap_memory(fb.count_mem);
                    fb.count_mapped = std::ptr::null_mut();
                }
                device.destroy_buffer(fb.count_buf, None);
                device.free_memory(fb.count_mem, None);
            }
            device.destroy_sampler(self.dummy_hiz_sampler, None);
            device.destroy_image_view(self.dummy_hiz_view, None);
            device.destroy_image(self.dummy_hiz_image, None);
            device.free_memory(self.dummy_hiz_mem, None);
            device.destroy_descriptor_pool(self.pool, None);
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.pipeline_layout, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

// ---------------------------------------------------------------------------
// Hierarchical-Z (Hi-Z) depth pyramid GPU resources (B-148)
// ---------------------------------------------------------------------------

pub(crate) const HIZ_DOWNSAMPLE_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/shaders/hiz_downsample.comp.spv"));

const HIZ_MAX_MIPS: u32 = 16;

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct HizPushConstants {
    src_dst: [u32; 4],
    params: [u32; 4],
}

pub(crate) struct HizFramePyramid {
    pub(crate) image: vk::Image,
    pub(crate) memory: vk::DeviceMemory,
    pub(crate) full_view: vk::ImageView,
    pub(crate) mip_views: Vec<vk::ImageView>,
    pub(crate) descriptor_sets: Vec<vk::DescriptorSet>,
    pub(crate) extent: vk::Extent2D,
    pub(crate) mip_levels: u32,
    pub(crate) valid: bool,
    pub(crate) view_proj_vk: Mat4,
}

impl HizFramePyramid {
    fn empty() -> Self {
        Self {
            image: vk::Image::null(),
            memory: vk::DeviceMemory::null(),
            full_view: vk::ImageView::null(),
            mip_views: Vec::new(),
            descriptor_sets: Vec::new(),
            extent: vk::Extent2D {
                width: 0,
                height: 0,
            },
            mip_levels: 0,
            valid: false,
            view_proj_vk: Mat4::IDENTITY,
        }
    }

    fn destroy(&mut self, device: &ash::Device) {
        unsafe {
            for view in self.mip_views.drain(..) {
                device.destroy_image_view(view, None);
            }
            if self.full_view != vk::ImageView::null() {
                device.destroy_image_view(self.full_view, None);
                self.full_view = vk::ImageView::null();
            }
            if self.image != vk::Image::null() {
                device.destroy_image(self.image, None);
                self.image = vk::Image::null();
            }
            if self.memory != vk::DeviceMemory::null() {
                device.free_memory(self.memory, None);
                self.memory = vk::DeviceMemory::null();
            }
        }
        self.descriptor_sets.clear();
        self.mip_levels = 0;
        self.valid = false;
    }
}

/// Double-buffered Hi-Z depth pyramid builder and sampler resources (B-148).
pub(crate) struct HizResources {
    pub(crate) set_layout: vk::DescriptorSetLayout,
    pub(crate) pool: vk::DescriptorPool,
    pub(crate) pipeline_layout: vk::PipelineLayout,
    pub(crate) pipeline: vk::Pipeline,
    pub(crate) sampler: vk::Sampler,
    pub(crate) frames: [HizFramePyramid; MAX_FRAMES_IN_FLIGHT],
}

impl HizResources {
    pub(crate) fn create(
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        device: &ash::Device,
        extent: vk::Extent2D,
        depth_views: &[vk::ImageView; MAX_FRAMES_IN_FLIGHT],
    ) -> Result<Self, RendererError> {
        let props = unsafe {
            instance.get_physical_device_format_properties(physical_device, vk::Format::R32_SFLOAT)
        };
        if !props
            .optimal_tiling_features
            .contains(vk::FormatFeatureFlags::STORAGE_IMAGE | vk::FormatFeatureFlags::SAMPLED_IMAGE)
        {
            return Err(RendererError::VulkanError(
                "R32_SFLOAT lacks STORAGE_IMAGE/SAMPLED_IMAGE support for Hi-Z".to_string(),
            ));
        }

        let bindings = [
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
        let set_layout = unsafe {
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )?
        };
        let (pipeline_layout, pipeline) = create_compute_pipeline_with_push(
            device,
            HIZ_DOWNSAMPLE_SPV,
            set_layout,
            std::mem::size_of::<HizPushConstants>() as u32,
        )?;
        let pool_sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(HIZ_MAX_MIPS * MAX_FRAMES_IN_FLIGHT as u32),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(HIZ_MAX_MIPS * MAX_FRAMES_IN_FLIGHT as u32),
        ];
        let pool = unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(HIZ_MAX_MIPS * MAX_FRAMES_IN_FLIGHT as u32)
                    .pool_sizes(&pool_sizes),
                None,
            )?
        };
        let sampler = unsafe {
            device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::NEAREST)
                    .min_filter(vk::Filter::NEAREST)
                    .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .min_lod(0.0)
                    .max_lod(HIZ_MAX_MIPS as f32),
                None,
            )?
        };

        let mut res = Self {
            set_layout,
            pool,
            pipeline_layout,
            pipeline,
            sampler,
            frames: [HizFramePyramid::empty(), HizFramePyramid::empty()],
        };
        if let Err(err) = res.rebuild(instance, physical_device, device, extent, depth_views) {
            res.destroy(device);
            return Err(err);
        }
        Ok(res)
    }

    pub(crate) fn rebuild(
        &mut self,
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        device: &ash::Device,
        extent: vk::Extent2D,
        depth_views: &[vk::ImageView; MAX_FRAMES_IN_FLIGHT],
    ) -> Result<(), RendererError> {
        for f in &mut self.frames {
            f.destroy(device);
        }
        unsafe {
            device.reset_descriptor_pool(self.pool, vk::DescriptorPoolResetFlags::empty())?;
        }
        let safe_extent = vk::Extent2D {
            width: extent.width.max(1),
            height: extent.height.max(1),
        };
        let mip_levels =
            crate::culling::hiz_mip_count(safe_extent.width, safe_extent.height).min(HIZ_MAX_MIPS);

        for (frame_idx, &depth_view) in depth_views.iter().enumerate().take(MAX_FRAMES_IN_FLIGHT) {
            let image_info = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .extent(vk::Extent3D {
                    width: safe_extent.width,
                    height: safe_extent.height,
                    depth: 1,
                })
                .mip_levels(mip_levels)
                .array_layers(1)
                .format(vk::Format::R32_SFLOAT)
                .tiling(vk::ImageTiling::OPTIMAL)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .usage(vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED)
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
            let memory = unsafe {
                device.allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(req.size)
                        .memory_type_index(mem_type),
                    None,
                )?
            };
            unsafe { device.bind_image_memory(image, memory, 0)? };

            let full_view = unsafe {
                device.create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(image)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(vk::Format::R32_SFLOAT)
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            base_mip_level: 0,
                            level_count: mip_levels,
                            base_array_layer: 0,
                            layer_count: 1,
                        }),
                    None,
                )?
            };
            let mut mip_views = Vec::with_capacity(mip_levels as usize);
            for mip in 0..mip_levels {
                let mv = unsafe {
                    device.create_image_view(
                        &vk::ImageViewCreateInfo::default()
                            .image(image)
                            .view_type(vk::ImageViewType::TYPE_2D)
                            .format(vk::Format::R32_SFLOAT)
                            .subresource_range(vk::ImageSubresourceRange {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                base_mip_level: mip,
                                level_count: 1,
                                base_array_layer: 0,
                                layer_count: 1,
                            }),
                        None,
                    )?
                };
                mip_views.push(mv);
            }

            let layouts = vec![self.set_layout; mip_levels as usize];
            let descriptor_sets = unsafe {
                device.allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(self.pool)
                        .set_layouts(&layouts),
                )?
            };

            for mip in 0..mip_levels as usize {
                let src_view = if mip == 0 {
                    depth_view
                } else {
                    mip_views[mip - 1]
                };
                let src_info = [vk::DescriptorImageInfo::default()
                    .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    .image_view(src_view)
                    .sampler(self.sampler)];
                let dst_info = [vk::DescriptorImageInfo::default()
                    .image_layout(vk::ImageLayout::GENERAL)
                    .image_view(mip_views[mip])];
                let writes = [
                    vk::WriteDescriptorSet::default()
                        .dst_set(descriptor_sets[mip])
                        .dst_binding(0)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(&src_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(descriptor_sets[mip])
                        .dst_binding(1)
                        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                        .image_info(&dst_info),
                ];
                unsafe { device.update_descriptor_sets(&writes, &[]) };
            }

            self.frames[frame_idx] = HizFramePyramid {
                image,
                memory,
                full_view,
                mip_views,
                descriptor_sets,
                extent: safe_extent,
                mip_levels,
                valid: false,
                view_proj_vk: Mat4::IDENTITY,
            };
        }
        Ok(())
    }

    pub(crate) fn record_build(
        &mut self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        frame: usize,
        depth_image: vk::Image,
        view_proj_vk: Mat4,
    ) {
        let f = &mut self.frames[frame];
        if f.image == vk::Image::null() || f.mip_levels == 0 {
            return;
        }
        let depth_range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::DEPTH,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let all_mips_range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: f.mip_levels,
            base_array_layer: 0,
            layer_count: 1,
        };
        let begin_barriers = [
            vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(depth_image)
                .subresource_range(depth_range)
                .src_access_mask(vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ),
            vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::GENERAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(f.image)
                .subresource_range(all_mips_range)
                .src_access_mask(vk::AccessFlags::empty())
                .dst_access_mask(vk::AccessFlags::SHADER_WRITE),
        ];
        unsafe {
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::LATE_FRAGMENT_TESTS
                    | vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &begin_barriers,
            );
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline);

            for mip in 0..f.mip_levels {
                if mip > 0 {
                    let prev_range = vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: mip - 1,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    };
                    let prev_to_read = [vk::ImageMemoryBarrier::default()
                        .old_layout(vk::ImageLayout::GENERAL)
                        .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(f.image)
                        .subresource_range(prev_range)
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ)];
                    device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &prev_to_read,
                    );
                }
                let (src_w, src_h) = if mip == 0 {
                    (f.extent.width.max(1), f.extent.height.max(1))
                } else {
                    crate::culling::hiz_mip_dimensions(f.extent.width, f.extent.height, mip - 1)
                };
                let (dst_w, dst_h) =
                    crate::culling::hiz_mip_dimensions(f.extent.width, f.extent.height, mip);
                let pc = HizPushConstants {
                    src_dst: [src_w, src_h, dst_w, dst_h],
                    params: [if mip == 0 { 0 } else { 1 }, 0, 0, 0],
                };
                device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipeline_layout,
                    0,
                    &[f.descriptor_sets[mip as usize]],
                    &[],
                );
                device.cmd_push_constants(
                    cmd,
                    self.pipeline_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&pc),
                );
                let gx = dst_w.div_ceil(crate::culling::HIZ_WORKGROUP_DIM);
                let gy = dst_h.div_ceil(crate::culling::HIZ_WORKGROUP_DIM);
                device.cmd_dispatch(cmd, gx, gy, 1);
            }

            let last_range = vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: f.mip_levels - 1,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            };
            let end_hiz = [vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::GENERAL)
                .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(f.image)
                .subresource_range(last_range)
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ)];
            let end_depth = [vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .new_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(depth_image)
                .subresource_range(depth_range)
                .src_access_mask(vk::AccessFlags::SHADER_READ)
                .dst_access_mask(vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE)];
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &end_hiz,
            );
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &end_depth,
            );
        }
        f.valid = true;
        f.view_proj_vk = view_proj_vk;
    }

    pub(crate) fn destroy(&mut self, device: &ash::Device) {
        for f in &mut self.frames {
            f.destroy(device);
        }
        unsafe {
            device.destroy_sampler(self.sampler, None);
            device.destroy_descriptor_pool(self.pool, None);
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.pipeline_layout, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}
