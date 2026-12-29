// Copyright (C) 2016-2026 Chris Liebert
// Vulkan GPU compute particle, billboard, and ribbon emitter backend (B-152).

use ash::vk;
use glam::Mat4;

use super::swapchain::create_buffer;
use super::{create_shader_module, vulkan_clip_matrix, MAX_FRAMES_IN_FLIGHT};
use crate::camera::Camera;
use crate::particles::{
    GpuParticle, GpuParticleComputeUniforms, GpuParticleEmitter, GpuParticleViewUniforms,
    ParticleBlendMode, ParticleDrawIndirectCommand, ParticleEmitterConfig, ParticleEmitterId,
    ParticleSystem, MAX_PARTICLE_EMITTERS,
};
use crate::renderer::RendererError;

pub(crate) const PARTICLE_UPDATE_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/shaders/particle_update.comp.spv"));
pub(crate) const PARTICLE_VERT_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/shaders/particle.vert.spv"));
pub(crate) const PARTICLE_FRAG_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/shaders/particle.frag.spv"));

const PARTICLE_WORKGROUP_SIZE: u32 = 64;
const INITIAL_PARTICLE_CAPACITY: usize = 256;

fn spv_words(bytes: &[u8]) -> Result<Vec<u32>, RendererError> {
    if bytes.is_empty() || !bytes.len().is_multiple_of(4) {
        return Err(RendererError::VulkanError(
            "invalid particle SPIR-V byte length".to_string(),
        ));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

pub(super) struct ParticleFrameBuffers {
    compute_ubo: (vk::Buffer, vk::DeviceMemory, *mut u8),
    emitter_buf: (vk::Buffer, vk::DeviceMemory, *mut u8),
    indirect_buf: (vk::Buffer, vk::DeviceMemory, *mut u8),
    alive_buf: (vk::Buffer, vk::DeviceMemory),
    view_ubo: (vk::Buffer, vk::DeviceMemory, *mut u8),
    compute_set: vk::DescriptorSet,
    draw_set: vk::DescriptorSet,
}

pub(super) struct VulkanParticleResources {
    pub(super) system: ParticleSystem,
    particle_buf: (vk::Buffer, vk::DeviceMemory),
    particle_cap: usize,
    frames: [ParticleFrameBuffers; MAX_FRAMES_IN_FLIGHT],
    compute_set_layout: vk::DescriptorSetLayout,
    draw_set_layout: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    compute_pipeline_layout: vk::PipelineLayout,
    compute_pipeline: vk::Pipeline,
    draw_pipeline_layout: vk::PipelineLayout,
    alpha_pipeline: vk::Pipeline,
    additive_pipeline: vk::Pipeline,
    emitter_scratch: Vec<GpuParticleEmitter>,
    elapsed_time: f32,
    frame_seed: u32,
    last_draw_ready: [bool; MAX_FRAMES_IN_FLIGHT],
    needs_clear: bool,
}

impl VulkanParticleResources {
    pub(super) fn new(
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        device: &ash::Device,
        render_pass: vk::RenderPass,
        msaa_samples: vk::SampleCountFlags,
    ) -> Result<Self, RendererError> {
        let compute_bindings = [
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
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        let compute_set_layout = unsafe {
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&compute_bindings),
                None,
            )?
        };

        let draw_bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_count(1)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .stage_flags(vk::ShaderStageFlags::VERTEX),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_count(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .stage_flags(vk::ShaderStageFlags::VERTEX),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_count(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .stage_flags(vk::ShaderStageFlags::VERTEX),
        ];
        let draw_set_layout = unsafe {
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&draw_bindings),
                None,
            )?
        };

        let pool_sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count((MAX_FRAMES_IN_FLIGHT * 2) as u32),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count((MAX_FRAMES_IN_FLIGHT * 6) as u32),
        ];
        let pool = unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .pool_sizes(&pool_sizes)
                    .max_sets((MAX_FRAMES_IN_FLIGHT * 2) as u32),
                None,
            )?
        };

        let compute_layouts = [compute_set_layout; MAX_FRAMES_IN_FLIGHT];
        let compute_sets = unsafe {
            device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&compute_layouts),
            )?
        };
        let draw_layouts = [draw_set_layout; MAX_FRAMES_IN_FLIGHT];
        let draw_sets = unsafe {
            device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&draw_layouts),
            )?
        };

        let particle_bytes =
            (INITIAL_PARTICLE_CAPACITY * std::mem::size_of::<GpuParticle>()) as vk::DeviceSize;
        let particle_buf = create_buffer(
            instance,
            physical_device,
            device,
            particle_bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;

        let mut frames_vec = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);
        let compute_ubo_bytes = std::mem::size_of::<GpuParticleComputeUniforms>() as vk::DeviceSize;
        let emitter_bytes =
            (MAX_PARTICLE_EMITTERS * std::mem::size_of::<GpuParticleEmitter>()) as vk::DeviceSize;
        let indirect_bytes = std::mem::size_of::<ParticleDrawIndirectCommand>() as vk::DeviceSize;
        let alive_bytes = (INITIAL_PARTICLE_CAPACITY * std::mem::size_of::<u32>()) as vk::DeviceSize;
        let view_ubo_bytes = std::mem::size_of::<GpuParticleViewUniforms>() as vk::DeviceSize;

        for i in 0..MAX_FRAMES_IN_FLIGHT {
            let (cb, cm) = create_buffer(
                instance,
                physical_device,
                device,
                compute_ubo_bytes,
                vk::BufferUsageFlags::UNIFORM_BUFFER,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )?;
            let cp = unsafe { device.map_memory(cm, 0, compute_ubo_bytes, vk::MemoryMapFlags::empty())? }
                as *mut u8;
            unsafe { std::ptr::write_bytes(cp, 0, compute_ubo_bytes as usize) };

            let (eb, em) = create_buffer(
                instance,
                physical_device,
                device,
                emitter_bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )?;
            let ep = unsafe { device.map_memory(em, 0, emitter_bytes, vk::MemoryMapFlags::empty())? }
                as *mut u8;
            unsafe { std::ptr::write_bytes(ep, 0, emitter_bytes as usize) };

            let (ib, im) = create_buffer(
                instance,
                physical_device,
                device,
                indirect_bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::INDIRECT_BUFFER,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )?;
            let ip = unsafe { device.map_memory(im, 0, indirect_bytes, vk::MemoryMapFlags::empty())? }
                as *mut u8;
            unsafe { std::ptr::write_bytes(ip, 0, indirect_bytes as usize) };

            let alive_buf = create_buffer(
                instance,
                physical_device,
                device,
                alive_bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )?;

            let (vb, vm) = create_buffer(
                instance,
                physical_device,
                device,
                view_ubo_bytes,
                vk::BufferUsageFlags::UNIFORM_BUFFER,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )?;
            let vp = unsafe { device.map_memory(vm, 0, view_ubo_bytes, vk::MemoryMapFlags::empty())? }
                as *mut u8;
            unsafe { std::ptr::write_bytes(vp, 0, view_ubo_bytes as usize) };

            let fb = ParticleFrameBuffers {
                compute_ubo: (cb, cm, cp),
                emitter_buf: (eb, em, ep),
                indirect_buf: (ib, im, ip),
                alive_buf,
                view_ubo: (vb, vm, vp),
                compute_set: compute_sets[i],
                draw_set: draw_sets[i],
            };
            Self::write_frame_descriptors(device, &fb, particle_buf.0);
            frames_vec.push(fb);
        }

        let mut iter = frames_vec.into_iter();
        let frames = [
            iter.next().ok_or_else(|| {
                RendererError::VulkanError("missing particle frame 0".to_string())
            })?,
            iter.next().ok_or_else(|| {
                RendererError::VulkanError("missing particle frame 1".to_string())
            })?,
        ];

        let compute_pipeline_layout = unsafe {
            device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(std::slice::from_ref(&compute_set_layout)),
                None,
            )?
        };
        let comp_words = spv_words(PARTICLE_UPDATE_SPV)?;
        let comp_mod = create_shader_module(device, &comp_words)?;
        let comp_stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(comp_mod)
            .name(c"main");
        let cp_res = unsafe {
            device.create_compute_pipelines(
                vk::PipelineCache::null(),
                &[vk::ComputePipelineCreateInfo::default()
                    .stage(comp_stage)
                    .layout(compute_pipeline_layout)],
                None,
            )
        };
        unsafe { device.destroy_shader_module(comp_mod, None) };
        let compute_pipeline = cp_res.map_err(|(_, e)| RendererError::VulkanError(e.to_string()))?[0];

        let draw_pipeline_layout = unsafe {
            device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(std::slice::from_ref(&draw_set_layout)),
                None,
            )?
        };
        let (alpha_pipeline, additive_pipeline) =
            Self::create_draw_pipelines(device, draw_pipeline_layout, render_pass, msaa_samples)?;

        Ok(Self {
            system: ParticleSystem::new(),
            particle_buf,
            particle_cap: INITIAL_PARTICLE_CAPACITY,
            frames,
            compute_set_layout,
            draw_set_layout,
            pool,
            compute_pipeline_layout,
            compute_pipeline,
            draw_pipeline_layout,
            alpha_pipeline,
            additive_pipeline,
            emitter_scratch: Vec::with_capacity(MAX_PARTICLE_EMITTERS),
            elapsed_time: 0.0,
            frame_seed: 1,
            last_draw_ready: [false; MAX_FRAMES_IN_FLIGHT],
            needs_clear: true,
        })
    }

    fn write_frame_descriptors(
        device: &ash::Device,
        fb: &ParticleFrameBuffers,
        particle_buf: vk::Buffer,
    ) {
        let cu = [vk::DescriptorBufferInfo::default()
            .buffer(fb.compute_ubo.0)
            .offset(0)
            .range(std::mem::size_of::<GpuParticleComputeUniforms>() as vk::DeviceSize)];
        let em = [vk::DescriptorBufferInfo::default()
            .buffer(fb.emitter_buf.0)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let pb = [vk::DescriptorBufferInfo::default()
            .buffer(particle_buf)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let ind = [vk::DescriptorBufferInfo::default()
            .buffer(fb.indirect_buf.0)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let al = [vk::DescriptorBufferInfo::default()
            .buffer(fb.alive_buf.0)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let vu = [vk::DescriptorBufferInfo::default()
            .buffer(fb.view_ubo.0)
            .offset(0)
            .range(std::mem::size_of::<GpuParticleViewUniforms>() as vk::DeviceSize)];

        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(fb.compute_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .buffer_info(&cu),
            vk::WriteDescriptorSet::default()
                .dst_set(fb.compute_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&em),
            vk::WriteDescriptorSet::default()
                .dst_set(fb.compute_set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&pb),
            vk::WriteDescriptorSet::default()
                .dst_set(fb.compute_set)
                .dst_binding(3)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&ind),
            vk::WriteDescriptorSet::default()
                .dst_set(fb.compute_set)
                .dst_binding(4)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&al),
            vk::WriteDescriptorSet::default()
                .dst_set(fb.draw_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .buffer_info(&vu),
            vk::WriteDescriptorSet::default()
                .dst_set(fb.draw_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&pb),
            vk::WriteDescriptorSet::default()
                .dst_set(fb.draw_set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&al),
        ];
        unsafe { device.update_descriptor_sets(&writes, &[]) };
    }

    fn create_draw_pipelines(
        device: &ash::Device,
        layout: vk::PipelineLayout,
        render_pass: vk::RenderPass,
        msaa_samples: vk::SampleCountFlags,
    ) -> Result<(vk::Pipeline, vk::Pipeline), RendererError> {
        let vert_words = spv_words(PARTICLE_VERT_SPV)?;
        let frag_words = spv_words(PARTICLE_FRAG_SPV)?;
        let vert_mod = create_shader_module(device, &vert_words)?;
        let frag_mod = create_shader_module(device, &frag_words)?;

        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(vert_mod)
                .name(c"main"),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(frag_mod)
                .name(c"main"),
        ];
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
        let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let viewport_state = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let raster = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .line_width(1.0);
        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(msaa_samples);
        let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(true)
            .depth_write_enable(false)
            .depth_compare_op(vk::CompareOp::LESS_OR_EQUAL);
        let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);

        let alpha_att = [vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(true)
            .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
            .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .color_blend_op(vk::BlendOp::ADD)
            .src_alpha_blend_factor(vk::BlendFactor::ONE)
            .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .alpha_blend_op(vk::BlendOp::ADD)
            .color_write_mask(vk::ColorComponentFlags::RGBA)];
        let additive_att = [vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(true)
            .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
            .dst_color_blend_factor(vk::BlendFactor::ONE)
            .color_blend_op(vk::BlendOp::ADD)
            .src_alpha_blend_factor(vk::BlendFactor::ONE)
            .dst_alpha_blend_factor(vk::BlendFactor::ONE)
            .alpha_blend_op(vk::BlendOp::ADD)
            .color_write_mask(vk::ColorComponentFlags::RGBA)];

        let alpha_blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&alpha_att);
        let additive_blend =
            vk::PipelineColorBlendStateCreateInfo::default().attachments(&additive_att);

        let infos = [
            vk::GraphicsPipelineCreateInfo::default()
                .stages(&stages)
                .vertex_input_state(&vertex_input)
                .input_assembly_state(&input_assembly)
                .viewport_state(&viewport_state)
                .rasterization_state(&raster)
                .multisample_state(&multisample)
                .depth_stencil_state(&depth_stencil)
                .color_blend_state(&alpha_blend)
                .dynamic_state(&dynamic)
                .layout(layout)
                .render_pass(render_pass)
                .subpass(0),
            vk::GraphicsPipelineCreateInfo::default()
                .stages(&stages)
                .vertex_input_state(&vertex_input)
                .input_assembly_state(&input_assembly)
                .viewport_state(&viewport_state)
                .rasterization_state(&raster)
                .multisample_state(&multisample)
                .depth_stencil_state(&depth_stencil)
                .color_blend_state(&additive_blend)
                .dynamic_state(&dynamic)
                .layout(layout)
                .render_pass(render_pass)
                .subpass(0),
        ];

        let res = unsafe { device.create_graphics_pipelines(vk::PipelineCache::null(), &infos, None) };
        unsafe {
            device.destroy_shader_module(frag_mod, None);
            device.destroy_shader_module(vert_mod, None);
        }
        let pipes = res.map_err(|(_, e)| RendererError::VulkanError(e.to_string()))?;
        Ok((pipes[0], pipes[1]))
    }

    pub(super) fn recreate_draw_pipelines(
        &mut self,
        device: &ash::Device,
        render_pass: vk::RenderPass,
        msaa_samples: vk::SampleCountFlags,
    ) -> Result<(), RendererError> {
        let (alpha, additive) = Self::create_draw_pipelines(
            device,
            self.draw_pipeline_layout,
            render_pass,
            msaa_samples,
        )?;
        unsafe {
            if self.alpha_pipeline != vk::Pipeline::null() {
                device.destroy_pipeline(self.alpha_pipeline, None);
            }
            if self.additive_pipeline != vk::Pipeline::null() {
                device.destroy_pipeline(self.additive_pipeline, None);
            }
        }
        self.alpha_pipeline = alpha;
        self.additive_pipeline = additive;
        Ok(())
    }

    pub(super) fn add_emitter(&mut self, config: ParticleEmitterConfig) -> Option<ParticleEmitterId> {
        self.system.add_emitter(config)
    }

    pub(super) fn remove_emitter(&mut self, id: ParticleEmitterId) -> bool {
        self.system.remove_emitter(id)
    }

    pub(super) fn set_emitter_config(
        &mut self,
        id: ParticleEmitterId,
        config: ParticleEmitterConfig,
    ) -> bool {
        self.system.set_emitter_config(id, config)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn sync_and_record_compute(
        &mut self,
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        frame: usize,
        camera: &Camera,
        dt: f32,
        retired: &mut Vec<(vk::Buffer, vk::DeviceMemory)>,
    ) -> Result<(), RendererError> {
        self.last_draw_ready[frame] = false;
        let total = self.system.total_capacity() as usize;
        if !self.system.is_enabled() || self.system.emitter_count() == 0 || total == 0 {
            return Ok(());
        }

        if total > self.particle_cap {
            let new_cap = total.next_power_of_two().max(INITIAL_PARTICLE_CAPACITY);
            let new_particle = create_buffer(
                instance,
                physical_device,
                device,
                (new_cap * std::mem::size_of::<GpuParticle>()) as vk::DeviceSize,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )?;
            retired.push(self.particle_buf);
            self.particle_buf = new_particle;
            self.particle_cap = new_cap;
            for fb in &mut self.frames {
                let new_alive = create_buffer(
                    instance,
                    physical_device,
                    device,
                    (new_cap * std::mem::size_of::<u32>()) as vk::DeviceSize,
                    vk::BufferUsageFlags::STORAGE_BUFFER,
                    vk::MemoryPropertyFlags::DEVICE_LOCAL,
                )?;
                retired.push(fb.alive_buf);
                fb.alive_buf = new_alive;
                Self::write_frame_descriptors(device, fb, self.particle_buf.0);
            }
            self.needs_clear = true;
        }

        if self.needs_clear {
            unsafe {
                device.cmd_fill_buffer(cmd, self.particle_buf.0, 0, vk::WHOLE_SIZE, 0);
                let clear_barrier = vk::BufferMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(self.particle_buf.0)
                    .offset(0)
                    .size(vk::WHOLE_SIZE);
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[clear_barrier],
                    &[],
                );
            }
            self.needs_clear = false;
        }

        self.elapsed_time += dt.max(0.0);
        self.frame_seed = self.frame_seed.wrapping_mul(1664525).wrapping_add(1013904223);
        self.system.pack_gpu_emitters(dt, &mut self.emitter_scratch);
        let em_count = self.emitter_scratch.len();
        let fb = &self.frames[frame];

        let c_ubo = GpuParticleComputeUniforms {
            sim_params: [dt.max(0.0), self.elapsed_time, em_count as f32, total as f32],
            flags: [self.frame_seed, 1, 0, 0],
        };
        let reset_cmd = ParticleDrawIndirectCommand {
            vertex_count: 6,
            instance_count: total as u32,
            first_vertex: 0,
            first_instance: 0,
        };
        let proj = vulkan_clip_matrix() * Mat4::from_cols_array_2d(&camera.projection_matrix);
        let view = Mat4::from_cols_array_2d(&camera.modelview_matrix);
        let vp = proj * view;
        let all_ribbon = !self.emitter_scratch.is_empty()
            && self
                .emitter_scratch
                .iter()
                .all(|e| e.meta[0] == crate::particles::ParticleRenderMode::Ribbon as u32);
        let right = [view.col(0).x, view.col(1).x, view.col(2).x, if all_ribbon { 1.0 } else { 0.0 }];
        let up = [view.col(0).y, view.col(1).y, view.col(2).y, 0.0];
        let v_ubo = GpuParticleViewUniforms {
            view_proj: vp.to_cols_array_2d(),
            camera_right: right,
            camera_up: up,
            camera_pos: [camera.position.x, camera.position.y, camera.position.z, 1.0],
        };

        unsafe {
            std::ptr::copy_nonoverlapping(
                bytemuck::bytes_of(&c_ubo).as_ptr(),
                fb.compute_ubo.2,
                std::mem::size_of::<GpuParticleComputeUniforms>(),
            );
            if em_count > 0 {
                std::ptr::copy_nonoverlapping(
                    self.emitter_scratch.as_ptr().cast::<u8>(),
                    fb.emitter_buf.2,
                    em_count * std::mem::size_of::<GpuParticleEmitter>(),
                );
            }
            std::ptr::copy_nonoverlapping(
                bytemuck::bytes_of(&reset_cmd).as_ptr(),
                fb.indirect_buf.2,
                std::mem::size_of::<ParticleDrawIndirectCommand>(),
            );
            std::ptr::copy_nonoverlapping(
                bytemuck::bytes_of(&v_ubo).as_ptr(),
                fb.view_ubo.2,
                std::mem::size_of::<GpuParticleViewUniforms>(),
            );

            let pre_compute_barrier = vk::BufferMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_READ)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(self.particle_buf.0)
                .offset(0)
                .size(vk::WHOLE_SIZE);
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::VERTEX_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[pre_compute_barrier],
                &[],
            );

            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.compute_pipeline);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.compute_pipeline_layout,
                0,
                &[fb.compute_set],
                &[],
            );
            let groups = (total as u32).div_ceil(PARTICLE_WORKGROUP_SIZE);
            device.cmd_dispatch(cmd, groups, 1, 1);

            let barriers = [
                vk::BufferMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(self.particle_buf.0)
                    .offset(0)
                    .size(vk::WHOLE_SIZE),
                vk::BufferMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(fb.alive_buf.0)
                    .offset(0)
                    .size(vk::WHOLE_SIZE),
                vk::BufferMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::INDIRECT_COMMAND_READ)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(fb.indirect_buf.0)
                    .offset(0)
                    .size(vk::WHOLE_SIZE),
            ];
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::VERTEX_SHADER | vk::PipelineStageFlags::DRAW_INDIRECT,
                vk::DependencyFlags::empty(),
                &[],
                &barriers,
                &[],
            );
        }
        self.last_draw_ready[frame] = true;
        Ok(())
    }

    pub(super) fn record_draw(&self, device: &ash::Device, cmd: vk::CommandBuffer, frame: usize) {
        if !self.last_draw_ready[frame] {
            return;
        }
        let use_additive = !self.emitter_scratch.is_empty()
            && self
                .emitter_scratch
                .iter()
                .all(|e| e.meta[1] == ParticleBlendMode::Additive as u32);
        let pipe = if use_additive {
            self.additive_pipeline
        } else {
            self.alpha_pipeline
        };
        let fb = &self.frames[frame];
        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipe);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.draw_pipeline_layout,
                0,
                &[fb.draw_set],
                &[],
            );
            device.cmd_draw_indirect(cmd, fb.indirect_buf.0, 0, 1, 16);
        }
    }

    pub(super) fn destroy(&mut self, device: &ash::Device) {
        unsafe {
            if self.alpha_pipeline != vk::Pipeline::null() {
                device.destroy_pipeline(self.alpha_pipeline, None);
                self.alpha_pipeline = vk::Pipeline::null();
            }
            if self.additive_pipeline != vk::Pipeline::null() {
                device.destroy_pipeline(self.additive_pipeline, None);
                self.additive_pipeline = vk::Pipeline::null();
            }
            if self.draw_pipeline_layout != vk::PipelineLayout::null() {
                device.destroy_pipeline_layout(self.draw_pipeline_layout, None);
                self.draw_pipeline_layout = vk::PipelineLayout::null();
            }
            if self.compute_pipeline != vk::Pipeline::null() {
                device.destroy_pipeline(self.compute_pipeline, None);
                self.compute_pipeline = vk::Pipeline::null();
            }
            if self.compute_pipeline_layout != vk::PipelineLayout::null() {
                device.destroy_pipeline_layout(self.compute_pipeline_layout, None);
                self.compute_pipeline_layout = vk::PipelineLayout::null();
            }
            for fb in &mut self.frames {
                for (buf, mem, ptr) in [
                    &mut fb.compute_ubo,
                    &mut fb.emitter_buf,
                    &mut fb.indirect_buf,
                    &mut fb.view_ubo,
                ] {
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
                if fb.alive_buf.0 != vk::Buffer::null() {
                    device.destroy_buffer(fb.alive_buf.0, None);
                    device.free_memory(fb.alive_buf.1, None);
                    fb.alive_buf = (vk::Buffer::null(), vk::DeviceMemory::null());
                }
            }
            if self.particle_buf.0 != vk::Buffer::null() {
                device.destroy_buffer(self.particle_buf.0, None);
                device.free_memory(self.particle_buf.1, None);
                self.particle_buf = (vk::Buffer::null(), vk::DeviceMemory::null());
            }
            if self.pool != vk::DescriptorPool::null() {
                device.destroy_descriptor_pool(self.pool, None);
                self.pool = vk::DescriptorPool::null();
            }
            if self.draw_set_layout != vk::DescriptorSetLayout::null() {
                device.destroy_descriptor_set_layout(self.draw_set_layout, None);
                self.draw_set_layout = vk::DescriptorSetLayout::null();
            }
            if self.compute_set_layout != vk::DescriptorSetLayout::null() {
                device.destroy_descriptor_set_layout(self.compute_set_layout, None);
                self.compute_set_layout = vk::DescriptorSetLayout::null();
            }
        }
    }
}
