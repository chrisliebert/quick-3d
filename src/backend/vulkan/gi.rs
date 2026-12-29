// Copyright (C) 2016-2026 Chris Liebert
// Vulkan SH L2 GI irradiance probe volume GPU resources & compute update pass (B-157).

use ash::vk;
use bytemuck::{Pod, Zeroable};
use glam::Vec3;

use super::swapchain::create_buffer;
use super::{create_shader_module, MAX_FRAMES_IN_FLIGHT};
use crate::renderer::gi::{GiProbeGrid, GiProbeGridConfig, GpuGiProbeData, GpuGiUniforms};
use crate::renderer::RendererError;

pub(crate) const GI_PROBE_UPDATE_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/shaders/gi_probe_update.comp.spv"));
pub(crate) const GI_PROBE_UPDATE_RT_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/shaders/gi_probe_update_rt.comp.spv"));

const GI_WORKGROUP_SIZE: u32 = 64;
const DEFAULT_GI_PROBE_CAPACITY: usize = 64;

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub(super) struct GiPushConstants {
    pub(super) sun_dir: [f32; 4],
    pub(super) sun_color: [f32; 4],
    pub(super) sky_color: [f32; 4],
    pub(super) ground_color: [f32; 4],
    pub(super) counts: [u32; 4],
}

pub(super) struct VulkanGiResources {
    pub(super) grid: GiProbeGrid,
    pub(super) uniform_buffers: [(vk::Buffer, vk::DeviceMemory, *mut u8); MAX_FRAMES_IN_FLIGHT],
    pub(super) probe_buffers: [(vk::Buffer, vk::DeviceMemory, *mut u8); MAX_FRAMES_IN_FLIGHT],
    pub(super) probe_caps: [usize; MAX_FRAMES_IN_FLIGHT],
    pub(super) compute_set_layout: vk::DescriptorSetLayout,
    pub(super) compute_pool: vk::DescriptorPool,
    pub(super) compute_sets: [vk::DescriptorSet; MAX_FRAMES_IN_FLIGHT],
    pub(super) compute_pipeline_layout: vk::PipelineLayout,
    pub(super) compute_pipeline: vk::Pipeline,
    pub(super) rt_pipeline_layout: vk::PipelineLayout,
    pub(super) rt_pipeline: vk::Pipeline,
    pub(super) cpu_dirty: [bool; MAX_FRAMES_IN_FLIGHT],
    pub(super) pending_compute_frames: u32,
    pub(super) use_hysteresis_next: bool,
    pub(super) frame_counter: u32,
    pack_scratch: Vec<GpuGiProbeData>,
}

fn spv_words(bytes: &[u8]) -> Result<Vec<u32>, RendererError> {
    if bytes.is_empty() || !bytes.len().is_multiple_of(4) {
        return Err(RendererError::VulkanError(
            "invalid SPIR-V byte length".to_string(),
        ));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

impl VulkanGiResources {
    pub(super) fn new(
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        device: &ash::Device,
        reflection_sets: &[vk::DescriptorSet; MAX_FRAMES_IN_FLIGHT],
        light_ssbo_buffers: &[(vk::Buffer, vk::DeviceMemory); MAX_FRAMES_IN_FLIGHT],
    ) -> Result<Self, RendererError> {
        let grid = GiProbeGrid::default();
        let initial_cap = grid.probe_count().max(DEFAULT_GI_PROBE_CAPACITY);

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
        ];
        let compute_set_layout = unsafe {
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )?
        };

        let pool_sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(MAX_FRAMES_IN_FLIGHT as u32),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count((MAX_FRAMES_IN_FLIGHT * 2) as u32),
        ];
        let compute_pool = unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .pool_sizes(&pool_sizes)
                    .max_sets(MAX_FRAMES_IN_FLIGHT as u32),
                None,
            )?
        };
        let set_layouts = [compute_set_layout; MAX_FRAMES_IN_FLIGHT];
        let sets_vec = unsafe {
            device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(compute_pool)
                    .set_layouts(&set_layouts),
            )?
        };
        let compute_sets = [sets_vec[0], sets_vec[1]];

        let push_ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(std::mem::size_of::<GiPushConstants>() as u32)];
        let compute_pipeline_layout = unsafe {
            device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(std::slice::from_ref(&compute_set_layout))
                    .push_constant_ranges(&push_ranges),
                None,
            )?
        };
        let comp_words = spv_words(GI_PROBE_UPDATE_SPV)?;
        let comp_module = create_shader_module(device, &comp_words)?;
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(comp_module)
            .name(c"main");
        let cp_info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(compute_pipeline_layout);
        let cp_res = unsafe {
            device.create_compute_pipelines(vk::PipelineCache::null(), &[cp_info], None)
        };
        unsafe { device.destroy_shader_module(comp_module, None) };
        let compute_pipeline = cp_res.map_err(|(_, e)| RendererError::VulkanError(e.to_string()))?[0];

        let ubo_bytes = std::mem::size_of::<GpuGiUniforms>() as vk::DeviceSize;
        let probe_bytes = (initial_cap * std::mem::size_of::<GpuGiProbeData>()) as vk::DeviceSize;
        let mut uniform_buffers =
            [(vk::Buffer::null(), vk::DeviceMemory::null(), std::ptr::null_mut());
                MAX_FRAMES_IN_FLIGHT];
        let mut probe_buffers =
            [(vk::Buffer::null(), vk::DeviceMemory::null(), std::ptr::null_mut());
                MAX_FRAMES_IN_FLIGHT];

        for i in 0..MAX_FRAMES_IN_FLIGHT {
            let (ubuf, umem) = create_buffer(
                instance,
                physical_device,
                device,
                ubo_bytes,
                vk::BufferUsageFlags::UNIFORM_BUFFER,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )?;
            let uptr =
                unsafe { device.map_memory(umem, 0, ubo_bytes, vk::MemoryMapFlags::empty())? }
                    as *mut u8;
            let init_u = grid.config.to_gpu_uniforms(0);
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytemuck::bytes_of(&init_u).as_ptr(),
                    uptr,
                    ubo_bytes as usize,
                );
            }
            uniform_buffers[i] = (ubuf, umem, uptr);

            let (pbuf, pmem) = create_buffer(
                instance,
                physical_device,
                device,
                probe_bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )?;
            let pptr =
                unsafe { device.map_memory(pmem, 0, probe_bytes, vk::MemoryMapFlags::empty())? }
                    as *mut u8;
            unsafe { std::ptr::write_bytes(pptr, 0, probe_bytes as usize) };
            probe_buffers[i] = (pbuf, pmem, pptr);

            super::descriptors::write_gi_bindings(device, reflection_sets[i], ubuf, pbuf);
            Self::write_compute_set(device, compute_sets[i], ubuf, pbuf, light_ssbo_buffers[i].0);
        }

        Ok(Self {
            grid,
            uniform_buffers,
            probe_buffers,
            probe_caps: [initial_cap; MAX_FRAMES_IN_FLIGHT],
            compute_set_layout,
            compute_pool,
            compute_sets,
            compute_pipeline_layout,
            compute_pipeline,
            rt_pipeline_layout: vk::PipelineLayout::null(),
            rt_pipeline: vk::Pipeline::null(),
            cpu_dirty: [true; MAX_FRAMES_IN_FLIGHT],
            pending_compute_frames: 0,
            use_hysteresis_next: false,
            frame_counter: 0,
            pack_scratch: Vec::with_capacity(initial_cap),
        })
    }

    fn write_compute_set(
        device: &ash::Device,
        compute_set: vk::DescriptorSet,
        ubo_buf: vk::Buffer,
        probe_buf: vk::Buffer,
        light_buf: vk::Buffer,
    ) {
        let ubo_info = [vk::DescriptorBufferInfo::default()
            .buffer(ubo_buf)
            .offset(0)
            .range(std::mem::size_of::<GpuGiUniforms>() as vk::DeviceSize)];
        let probe_info = [vk::DescriptorBufferInfo::default()
            .buffer(probe_buf)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let light_info = [vk::DescriptorBufferInfo::default()
            .buffer(light_buf)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(compute_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .buffer_info(&ubo_info),
            vk::WriteDescriptorSet::default()
                .dst_set(compute_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&probe_info),
            vk::WriteDescriptorSet::default()
                .dst_set(compute_set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&light_info),
        ];
        unsafe { device.update_descriptor_sets(&writes, &[]) };
    }

    pub(super) fn refresh_light_binding(
        &self,
        device: &ash::Device,
        frame: usize,
        light_buf: vk::Buffer,
    ) {
        Self::write_compute_set(
            device,
            self.compute_sets[frame],
            self.uniform_buffers[frame].0,
            self.probe_buffers[frame].0,
            light_buf,
        );
    }

    pub(super) fn ensure_rt_pipeline(
        &mut self,
        device: &ash::Device,
        rt_set_layout: vk::DescriptorSetLayout,
    ) -> Result<(), RendererError> {
        if self.rt_pipeline != vk::Pipeline::null() || rt_set_layout == vk::DescriptorSetLayout::null()
        {
            return Ok(());
        }
        let layouts = [self.compute_set_layout, rt_set_layout];
        let push_ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(std::mem::size_of::<GiPushConstants>() as u32)];
        let layout = unsafe {
            device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&layouts)
                    .push_constant_ranges(&push_ranges),
                None,
            )?
        };
        let words = spv_words(GI_PROBE_UPDATE_RT_SPV)?;
        let module = create_shader_module(device, &words)?;
        let entry = c"main";
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(entry);
        let cp_info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(layout);
        let res = unsafe {
            device.create_compute_pipelines(vk::PipelineCache::null(), &[cp_info], None)
        };
        unsafe { device.destroy_shader_module(module, None) };
        match res {
            Ok(pipelines) => {
                self.rt_pipeline_layout = layout;
                self.rt_pipeline = pipelines[0];
                Ok(())
            }
            Err((_, e)) => {
                unsafe { device.destroy_pipeline_layout(layout, None) };
                Err(RendererError::VulkanError(e.to_string()))
            }
        }
    }

    pub(super) fn set_config(&mut self, config: GiProbeGridConfig) {
        self.grid.resize(config);
        self.cpu_dirty = [true; MAX_FRAMES_IN_FLIGHT];
    }

    pub(super) fn set_enabled(&mut self, enabled: bool) {
        self.grid.config.enabled = enabled;
        if enabled {
            self.pending_compute_frames = MAX_FRAMES_IN_FLIGHT as u32;
        }
    }

    pub(super) fn set_intensity(&mut self, intensity: f32) {
        self.grid.config.intensity = if intensity.is_finite() {
            intensity.max(0.0)
        } else {
            1.0
        };
    }

    pub(super) fn request_bake(
        &mut self,
        sun_dir: Vec3,
        sun_color: [f32; 3],
        sun_intensity: f32,
        local_lights: &[(Vec3, [f32; 3], f32, f32)],
    ) {
        self.grid.bake_analytical(
            [0.45, 0.62, 0.85],
            [0.28, 0.25, 0.21],
            sun_dir,
            sun_color,
            sun_intensity,
            local_lights,
            0.0,
        );
        self.cpu_dirty = [true; MAX_FRAMES_IN_FLIGHT];
        self.pending_compute_frames = MAX_FRAMES_IN_FLIGHT as u32;
        self.use_hysteresis_next = false;
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn sync_frame(
        &mut self,
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        device: &ash::Device,
        frame: usize,
        reflection_set: vk::DescriptorSet,
        light_buf: vk::Buffer,
        retired: &mut Vec<(vk::Buffer, vk::DeviceMemory)>,
    ) -> Result<(), RendererError> {
        let needed = self.grid.probe_count().max(1);
        if needed > self.probe_caps[frame] {
            let new_cap = needed.next_power_of_two().max(DEFAULT_GI_PROBE_CAPACITY);
            let bytes = (new_cap * std::mem::size_of::<GpuGiProbeData>()) as vk::DeviceSize;
            let (new_buf, new_mem) = create_buffer(
                instance,
                physical_device,
                device,
                bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )?;
            let new_ptr =
                unsafe { device.map_memory(new_mem, 0, bytes, vk::MemoryMapFlags::empty())? }
                    as *mut u8;
            unsafe { std::ptr::write_bytes(new_ptr, 0, bytes as usize) };

            let (old_buf, old_mem, old_ptr) = self.probe_buffers[frame];
            if old_buf != vk::Buffer::null() {
                if !old_ptr.is_null() {
                    unsafe { device.unmap_memory(old_mem) };
                }
                retired.push((old_buf, old_mem));
            }
            self.probe_buffers[frame] = (new_buf, new_mem, new_ptr);
            self.probe_caps[frame] = new_cap;
            super::descriptors::write_gi_bindings(
                device,
                reflection_set,
                self.uniform_buffers[frame].0,
                new_buf,
            );
            Self::write_compute_set(
                device,
                self.compute_sets[frame],
                self.uniform_buffers[frame].0,
                new_buf,
                light_buf,
            );
            self.cpu_dirty[frame] = true;
        }

        let u = self.grid.config.to_gpu_uniforms(self.frame_counter);
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytemuck::bytes_of(&u).as_ptr(),
                self.uniform_buffers[frame].2,
                std::mem::size_of::<GpuGiUniforms>(),
            );
        }

        if self.cpu_dirty[frame] {
            self.grid.pack_gpu_probes_into(&mut self.pack_scratch);
            let copy_bytes =
                self.pack_scratch.len() * std::mem::size_of::<GpuGiProbeData>();
            if copy_bytes > 0 {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        self.pack_scratch.as_ptr().cast::<u8>(),
                        self.probe_buffers[frame].2,
                        copy_bytes,
                    );
                }
            }
            self.cpu_dirty[frame] = false;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_update_pass(
        &mut self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        frame: usize,
        sun_dir: Vec3,
        sun_color: [f32; 3],
        sun_intensity: f32,
        light_count: u32,
        rt_descriptor_set: Option<vk::DescriptorSet>,
    ) {
        if !self.grid.config.enabled || self.grid.probe_count() == 0 {
            return;
        }
        let pcs = GiPushConstants {
            sun_dir: [sun_dir.x, sun_dir.y, sun_dir.z, sun_intensity],
            sun_color: [sun_color[0], sun_color[1], sun_color[2], 1.0],
            sky_color: [0.45, 0.62, 0.85, 1.0],
            ground_color: [0.28, 0.25, 0.21, 1.0],
            counts: [
                light_count,
                self.frame_counter,
                if self.use_hysteresis_next { 1 } else { 0 },
                0,
            ],
        };
        let pcs_bytes = bytemuck::bytes_of(&pcs);
        let groups = (self.grid.probe_count() as u32).div_ceil(GI_WORKGROUP_SIZE);

        unsafe {
            // Keep GI probe temporal history consistent across double-buffered frames:
            // copy previous frame's probe buffer into this frame's buffer before blending.
            let probe_count = self.grid.probe_count();
            if self.use_hysteresis_next && MAX_FRAMES_IN_FLIGHT > 1 && probe_count > 0 {
                let prev_frame = (frame + MAX_FRAMES_IN_FLIGHT - 1) % MAX_FRAMES_IN_FLIGHT;
                if self.probe_caps[prev_frame] >= probe_count
                    && self.probe_caps[frame] >= probe_count
                {
                    let copy_bytes =
                        (probe_count * std::mem::size_of::<GpuGiProbeData>()) as vk::DeviceSize;
                    let pre_barriers = [
                        vk::BufferMemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                            .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .buffer(self.probe_buffers[prev_frame].0)
                            .offset(0)
                            .size(copy_bytes),
                        vk::BufferMemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::SHADER_READ)
                            .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .buffer(self.probe_buffers[frame].0)
                            .offset(0)
                            .size(copy_bytes),
                    ];
                    device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER
                            | vk::PipelineStageFlags::FRAGMENT_SHADER,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &pre_barriers,
                        &[],
                    );
                    let region = [vk::BufferCopy::default().size(copy_bytes)];
                    device.cmd_copy_buffer(
                        cmd,
                        self.probe_buffers[prev_frame].0,
                        self.probe_buffers[frame].0,
                        &region,
                    );
                    let post_barrier = [vk::BufferMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(
                            vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                        )
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .buffer(self.probe_buffers[frame].0)
                        .offset(0)
                        .size(copy_bytes)];
                    device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &post_barrier,
                        &[],
                    );
                }
            }

            if let Some(rt_ds) = rt_descriptor_set.filter(|_| self.rt_pipeline != vk::Pipeline::null())
            {
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.rt_pipeline);
                device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.rt_pipeline_layout,
                    0,
                    &[self.compute_sets[frame], rt_ds],
                    &[],
                );
                device.cmd_push_constants(
                    cmd,
                    self.rt_pipeline_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    pcs_bytes,
                );
            } else {
                device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.compute_pipeline,
                );
                device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.compute_pipeline_layout,
                    0,
                    &[self.compute_sets[frame]],
                    &[],
                );
                device.cmd_push_constants(
                    cmd,
                    self.compute_pipeline_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    pcs_bytes,
                );
            }
            device.cmd_dispatch(cmd, groups, 1, 1);

            let barrier = [vk::BufferMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(self.probe_buffers[frame].0)
                .offset(0)
                .size(vk::WHOLE_SIZE)];
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &barrier,
                &[],
            );
        }

        if self.pending_compute_frames > 0 {
            self.pending_compute_frames -= 1;
            if self.pending_compute_frames == 0 {
                self.use_hysteresis_next = true;
            }
        }
        self.frame_counter = self.frame_counter.wrapping_add(1);
    }

    pub(super) fn destroy(&mut self, device: &ash::Device) {
        unsafe {
            if self.rt_pipeline != vk::Pipeline::null() {
                device.destroy_pipeline(self.rt_pipeline, None);
                self.rt_pipeline = vk::Pipeline::null();
            }
            if self.rt_pipeline_layout != vk::PipelineLayout::null() {
                device.destroy_pipeline_layout(self.rt_pipeline_layout, None);
                self.rt_pipeline_layout = vk::PipelineLayout::null();
            }
            if self.compute_pipeline != vk::Pipeline::null() {
                device.destroy_pipeline(self.compute_pipeline, None);
                self.compute_pipeline = vk::Pipeline::null();
            }
            if self.compute_pipeline_layout != vk::PipelineLayout::null() {
                device.destroy_pipeline_layout(self.compute_pipeline_layout, None);
                self.compute_pipeline_layout = vk::PipelineLayout::null();
            }
            for (buf, mem, ptr) in &mut self.probe_buffers {
                if *buf != vk::Buffer::null() {
                    if !ptr.is_null() {
                        device.unmap_memory(*mem);
                        *ptr = std::ptr::null_mut();
                    }
                    device.destroy_buffer(*buf, None);
                    device.free_memory(*mem, None);
                    *buf = vk::Buffer::null();
                    *mem = vk::DeviceMemory::null();
                }
            }
            for (buf, mem, ptr) in &mut self.uniform_buffers {
                if *buf != vk::Buffer::null() {
                    if !ptr.is_null() {
                        device.unmap_memory(*mem);
                        *ptr = std::ptr::null_mut();
                    }
                    device.destroy_buffer(*buf, None);
                    device.free_memory(*mem, None);
                    *buf = vk::Buffer::null();
                    *mem = vk::DeviceMemory::null();
                }
            }
            if self.compute_pool != vk::DescriptorPool::null() {
                device.destroy_descriptor_pool(self.compute_pool, None);
                self.compute_pool = vk::DescriptorPool::null();
            }
            if self.compute_set_layout != vk::DescriptorSetLayout::null() {
                device.destroy_descriptor_set_layout(self.compute_set_layout, None);
                self.compute_set_layout = vk::DescriptorSetLayout::null();
            }
        }
    }
}
