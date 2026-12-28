// Copyright (C) 2016-2026 Chris Liebert
// Reflection and skeletal skinning descriptor layouts, resources, and per-frame sync.

use super::*;

pub(super) fn write_light_ssbo_binding(
    device: &ash::Device,
    reflection_set: vk::DescriptorSet,
    forward_plus_set: vk::DescriptorSet,
    light_buffer: vk::Buffer,
) {
    let info = [vk::DescriptorBufferInfo::default()
        .buffer(light_buffer)
        .offset(0)
        .range(vk::WHOLE_SIZE)];
    let writes = [
        vk::WriteDescriptorSet::default()
            .dst_set(reflection_set)
            .dst_binding(4)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&info),
        vk::WriteDescriptorSet::default()
            .dst_set(forward_plus_set)
            .dst_binding(2)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&info),
    ];
    unsafe { device.update_descriptor_sets(&writes, &[]) };
}

pub(super) fn write_cluster_bindings(
    device: &ash::Device,
    reflection_set: vk::DescriptorSet,
    forward_plus_set: vk::DescriptorSet,
    cluster_grid_buffer: vk::Buffer,
    cluster_indices_buffer: vk::Buffer,
) {
    let grid_info = [vk::DescriptorBufferInfo::default()
        .buffer(cluster_grid_buffer)
        .offset(0)
        .range(vk::WHOLE_SIZE)];
    let idx_info = [vk::DescriptorBufferInfo::default()
        .buffer(cluster_indices_buffer)
        .offset(0)
        .range(vk::WHOLE_SIZE)];
    let writes = [
        vk::WriteDescriptorSet::default()
            .dst_set(reflection_set)
            .dst_binding(5)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&grid_info),
        vk::WriteDescriptorSet::default()
            .dst_set(reflection_set)
            .dst_binding(6)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&idx_info),
        vk::WriteDescriptorSet::default()
            .dst_set(forward_plus_set)
            .dst_binding(1)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&grid_info),
        vk::WriteDescriptorSet::default()
            .dst_set(forward_plus_set)
            .dst_binding(3)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&idx_info),
    ];
    unsafe { device.update_descriptor_sets(&writes, &[]) };
}

pub(super) fn write_decal_ssbo_binding(
    device: &ash::Device,
    reflection_set: vk::DescriptorSet,
    forward_plus_set: vk::DescriptorSet,
    decal_buffer: vk::Buffer,
) {
    let info = [vk::DescriptorBufferInfo::default()
        .buffer(decal_buffer)
        .offset(0)
        .range(vk::WHOLE_SIZE)];
    let writes = [
        vk::WriteDescriptorSet::default()
            .dst_set(reflection_set)
            .dst_binding(7)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&info),
        vk::WriteDescriptorSet::default()
            .dst_set(forward_plus_set)
            .dst_binding(4)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&info),
    ];
    unsafe { device.update_descriptor_sets(&writes, &[]) };
}

pub(super) fn write_decal_cluster_bindings(
    device: &ash::Device,
    reflection_set: vk::DescriptorSet,
    forward_plus_set: vk::DescriptorSet,
    decal_grid_buffer: vk::Buffer,
    decal_indices_buffer: vk::Buffer,
) {
    let grid_info = [vk::DescriptorBufferInfo::default()
        .buffer(decal_grid_buffer)
        .offset(0)
        .range(vk::WHOLE_SIZE)];
    let idx_info = [vk::DescriptorBufferInfo::default()
        .buffer(decal_indices_buffer)
        .offset(0)
        .range(vk::WHOLE_SIZE)];
    let writes = [
        vk::WriteDescriptorSet::default()
            .dst_set(reflection_set)
            .dst_binding(8)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&grid_info),
        vk::WriteDescriptorSet::default()
            .dst_set(reflection_set)
            .dst_binding(9)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&idx_info),
        vk::WriteDescriptorSet::default()
            .dst_set(forward_plus_set)
            .dst_binding(5)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&grid_info),
        vk::WriteDescriptorSet::default()
            .dst_set(forward_plus_set)
            .dst_binding(6)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&idx_info),
    ];
    unsafe { device.update_descriptor_sets(&writes, &[]) };
}

pub(super) fn write_gi_bindings(
    device: &ash::Device,
    reflection_set: vk::DescriptorSet,
    gi_ubo_buffer: vk::Buffer,
    gi_probe_buffer: vk::Buffer,
) {
    let ubo_info = [vk::DescriptorBufferInfo::default()
        .buffer(gi_ubo_buffer)
        .offset(0)
        .range(std::mem::size_of::<crate::renderer::gi::GpuGiUniforms>() as vk::DeviceSize)];
    let probe_info = [vk::DescriptorBufferInfo::default()
        .buffer(gi_probe_buffer)
        .offset(0)
        .range(vk::WHOLE_SIZE)];
    let writes = [
        vk::WriteDescriptorSet::default()
            .dst_set(reflection_set)
            .dst_binding(10)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
            .buffer_info(&ubo_info),
        vk::WriteDescriptorSet::default()
            .dst_set(reflection_set)
            .dst_binding(11)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&probe_info),
    ];
    unsafe { device.update_descriptor_sets(&writes, &[]) };
}

pub(super) fn create_reflection_descriptor_set_layout(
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
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(3)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(4)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(5)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(6)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(7)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(8)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(9)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(10)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(11)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
    ];
    let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
    Ok(unsafe { device.create_descriptor_set_layout(&info, None)? })
}

/// Bindings for the tile light-cull compute set, matching
/// `shaders/vulkan_light_cull.comp`: binding 0 = FrameUniforms UBO,
/// binding 1 = tile light-list storage buffer.
pub(super) fn create_skin_descriptor_set_layout(
    device: &ash::Device,
) -> Result<vk::DescriptorSetLayout, RendererError> {
    let bindings = [
        vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .stage_flags(vk::ShaderStageFlags::VERTEX),
        vk::DescriptorSetLayoutBinding::default()
            .binding(1)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .stage_flags(vk::ShaderStageFlags::VERTEX),
        vk::DescriptorSetLayoutBinding::default()
            .binding(2)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
            .stage_flags(vk::ShaderStageFlags::VERTEX),
        vk::DescriptorSetLayoutBinding::default()
            .binding(3)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .stage_flags(vk::ShaderStageFlags::VERTEX),
        vk::DescriptorSetLayoutBinding::default()
            .binding(4)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .stage_flags(vk::ShaderStageFlags::VERTEX),
    ];
    let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
    Ok(unsafe { device.create_descriptor_set_layout(&info, None)? })
}

pub(super) struct MorphGpuResources {
    pub(super) params_stride: usize,
    pub(super) params_buffers: [(vk::Buffer, vk::DeviceMemory, *mut u8); MAX_FRAMES_IN_FLIGHT],
    pub(super) params_caps: [usize; MAX_FRAMES_IN_FLIGHT],
    pub(super) delta_buffers: [(vk::Buffer, vk::DeviceMemory, *mut u8); MAX_FRAMES_IN_FLIGHT],
    pub(super) delta_caps: [usize; MAX_FRAMES_IN_FLIGHT],
    pub(super) weight_buffers: [(vk::Buffer, vk::DeviceMemory, *mut u8); MAX_FRAMES_IN_FLIGHT],
    pub(super) weight_caps: [usize; MAX_FRAMES_IN_FLIGHT],
}

#[allow(clippy::type_complexity)]
pub(super) fn create_skin_descriptor_resources(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    device: &ash::Device,
    min_ubo_align: usize,
) -> Result<
    (
        vk::DescriptorSetLayout,
        vk::DescriptorPool,
        [vk::DescriptorSet; MAX_FRAMES_IN_FLIGHT],
        [(vk::Buffer, vk::DeviceMemory, *mut u8); MAX_FRAMES_IN_FLIGHT],
        [usize; MAX_FRAMES_IN_FLIGHT],
        [(vk::Buffer, vk::DeviceMemory, *mut u8); MAX_FRAMES_IN_FLIGHT],
        [usize; MAX_FRAMES_IN_FLIGHT],
        MorphGpuResources,
    ),
    RendererError,
> {
    let layout = create_skin_descriptor_set_layout(device)?;
    let pool_sizes = [
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count((MAX_FRAMES_IN_FLIGHT * 4) as u32),
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
            .descriptor_count(MAX_FRAMES_IN_FLIGHT as u32),
    ];
    let pool_info = vk::DescriptorPoolCreateInfo::default()
        .max_sets(MAX_FRAMES_IN_FLIGHT as u32)
        .pool_sizes(&pool_sizes);
    let pool = unsafe { device.create_descriptor_pool(&pool_info, None)? };
    let layouts = [layout; MAX_FRAMES_IN_FLIGHT];
    let alloc = vk::DescriptorSetAllocateInfo::default()
        .descriptor_pool(pool)
        .set_layouts(&layouts);
    let sets_vec = unsafe { device.allocate_descriptor_sets(&alloc)? };
    let sets = [sets_vec[0], sets_vec[1]];

    let init_pal_cap = crate::common::MAX_SKIN_JOINTS;
    let init_pal_bytes = (init_pal_cap * std::mem::size_of::<[[f32; 4]; 4]>()) as vk::DeviceSize;
    let identity_palette = vec![Mat4::IDENTITY.to_cols_array_2d(); init_pal_cap];

    let init_inf_cap = 1usize;
    let init_inf_bytes = (init_inf_cap * std::mem::size_of::<GpuSkinInfluence>()) as vk::DeviceSize;
    let default_inf = [GpuSkinInfluence::default()];

    let align = min_ubo_align.max(1);
    let raw_params_size = std::mem::size_of::<GpuMorphParams>();
    let params_stride = raw_params_size.div_ceil(align) * align;
    let init_params_cap = 1usize;
    let init_params_bytes = (init_params_cap * params_stride) as vk::DeviceSize;
    let default_params = GpuMorphParams::default();

    let init_delta_cap = 1usize;
    let init_delta_bytes = (init_delta_cap * std::mem::size_of::<GpuMorphDelta>()) as vk::DeviceSize;
    let default_delta = [GpuMorphDelta::default()];

    let init_weight_cap = 4usize;
    let init_weight_bytes = (init_weight_cap * std::mem::size_of::<f32>()) as vk::DeviceSize;
    let default_weights = [0.0f32; 4];

    let mut palette_buffers = [(vk::Buffer::null(), vk::DeviceMemory::null(), std::ptr::null_mut()); MAX_FRAMES_IN_FLIGHT];
    let mut influence_buffers = [(vk::Buffer::null(), vk::DeviceMemory::null(), std::ptr::null_mut()); MAX_FRAMES_IN_FLIGHT];
    let mut morph_params_buffers = [(vk::Buffer::null(), vk::DeviceMemory::null(), std::ptr::null_mut()); MAX_FRAMES_IN_FLIGHT];
    let mut morph_delta_buffers = [(vk::Buffer::null(), vk::DeviceMemory::null(), std::ptr::null_mut()); MAX_FRAMES_IN_FLIGHT];
    let mut morph_weight_buffers = [(vk::Buffer::null(), vk::DeviceMemory::null(), std::ptr::null_mut()); MAX_FRAMES_IN_FLIGHT];
    for i in 0..MAX_FRAMES_IN_FLIGHT {
        let (pbuf, pmem) = create_buffer(
            instance,
            physical_device,
            device,
            init_pal_bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        let pptr = unsafe { device.map_memory(pmem, 0, init_pal_bytes, vk::MemoryMapFlags::empty())? }
            as *mut u8;
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytemuck::cast_slice::<_, u8>(&identity_palette).as_ptr(),
                pptr,
                init_pal_bytes as usize,
            );
        }
        palette_buffers[i] = (pbuf, pmem, pptr);

        let (ibuf, imem) = create_buffer(
            instance,
            physical_device,
            device,
            init_inf_bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        let iptr = unsafe { device.map_memory(imem, 0, init_inf_bytes, vk::MemoryMapFlags::empty())? }
            as *mut u8;
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytemuck::cast_slice::<_, u8>(&default_inf).as_ptr(),
                iptr,
                init_inf_bytes as usize,
            );
        }
        influence_buffers[i] = (ibuf, imem, iptr);

        let (mpbuf, mpmem) = create_buffer(
            instance,
            physical_device,
            device,
            init_params_bytes,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        let mpptr = unsafe { device.map_memory(mpmem, 0, init_params_bytes, vk::MemoryMapFlags::empty())? }
            as *mut u8;
        unsafe {
            std::ptr::write_bytes(mpptr, 0, init_params_bytes as usize);
            std::ptr::copy_nonoverlapping(
                bytemuck::bytes_of(&default_params).as_ptr(),
                mpptr,
                raw_params_size,
            );
        }
        morph_params_buffers[i] = (mpbuf, mpmem, mpptr);

        let (mdbuf, mdmem) = create_buffer(
            instance,
            physical_device,
            device,
            init_delta_bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        let mdptr = unsafe { device.map_memory(mdmem, 0, init_delta_bytes, vk::MemoryMapFlags::empty())? }
            as *mut u8;
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytemuck::cast_slice::<_, u8>(&default_delta).as_ptr(),
                mdptr,
                init_delta_bytes as usize,
            );
        }
        morph_delta_buffers[i] = (mdbuf, mdmem, mdptr);

        let (mwbuf, mwmem) = create_buffer(
            instance,
            physical_device,
            device,
            init_weight_bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        let mwptr = unsafe { device.map_memory(mwmem, 0, init_weight_bytes, vk::MemoryMapFlags::empty())? }
            as *mut u8;
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytemuck::cast_slice::<_, u8>(&default_weights).as_ptr(),
                mwptr,
                init_weight_bytes as usize,
            );
        }
        morph_weight_buffers[i] = (mwbuf, mwmem, mwptr);

        update_skin_descriptor_set(device, sets[i], pbuf, ibuf, mpbuf, mdbuf, mwbuf);
    }

    Ok((
        layout,
        pool,
        sets,
        palette_buffers,
        [init_pal_cap; MAX_FRAMES_IN_FLIGHT],
        influence_buffers,
        [init_inf_cap; MAX_FRAMES_IN_FLIGHT],
        MorphGpuResources {
            params_stride,
            params_buffers: morph_params_buffers,
            params_caps: [init_params_cap; MAX_FRAMES_IN_FLIGHT],
            delta_buffers: morph_delta_buffers,
            delta_caps: [init_delta_cap; MAX_FRAMES_IN_FLIGHT],
            weight_buffers: morph_weight_buffers,
            weight_caps: [init_weight_cap; MAX_FRAMES_IN_FLIGHT],
        },
    ))
}

pub(super) fn update_skin_descriptor_set(
    device: &ash::Device,
    set: vk::DescriptorSet,
    palette_buffer: vk::Buffer,
    influence_buffer: vk::Buffer,
    morph_params_buffer: vk::Buffer,
    morph_delta_buffer: vk::Buffer,
    morph_weight_buffer: vk::Buffer,
) {
    let pal_info = [vk::DescriptorBufferInfo::default()
        .buffer(palette_buffer)
        .offset(0)
        .range(vk::WHOLE_SIZE)];
    let inf_info = [vk::DescriptorBufferInfo::default()
        .buffer(influence_buffer)
        .offset(0)
        .range(vk::WHOLE_SIZE)];
    let mp_info = [vk::DescriptorBufferInfo::default()
        .buffer(morph_params_buffer)
        .offset(0)
        .range(std::mem::size_of::<GpuMorphParams>() as vk::DeviceSize)];
    let md_info = [vk::DescriptorBufferInfo::default()
        .buffer(morph_delta_buffer)
        .offset(0)
        .range(vk::WHOLE_SIZE)];
    let mw_info = [vk::DescriptorBufferInfo::default()
        .buffer(morph_weight_buffer)
        .offset(0)
        .range(vk::WHOLE_SIZE)];
    let writes = [
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&pal_info),
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(1)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&inf_info),
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(2)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
            .buffer_info(&mp_info),
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(3)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&md_info),
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(4)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&mw_info),
    ];
    unsafe { device.update_descriptor_sets(&writes, &[]) };
}

impl VulkanState {
    #[inline]
    pub(super) fn morph_dyn_offset_for_mesh(&self, mesh_idx: usize) -> u32 {
        self.mesh_morph_dyn_offsets
            .get(mesh_idx)
            .copied()
            .unwrap_or(0)
    }

    #[inline]
    pub(super) fn bind_morph_offset_if_changed(
        &self,
        cmd: vk::CommandBuffer,
        layout: vk::PipelineLayout,
        set_index: u32,
        frame: usize,
        mesh_idx: usize,
        last_offset: &mut u32,
    ) {
        let offset = self.morph_dyn_offset_for_mesh(mesh_idx);
        if offset != *last_offset {
            unsafe {
                self.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    layout,
                    set_index,
                    &[self.skin_descriptor_sets[frame]],
                    &[offset],
                );
            }
            *last_offset = offset;
        }
    }
    #[inline]
    pub(super) fn is_mesh_skinned(&self, mesh_idx: usize) -> bool {
        self.mesh_skin_influences
            .get(mesh_idx)
            .and_then(|o| o.as_ref())
            .is_some_and(|v| !v.is_empty())
    }

    #[inline]
    pub(super) fn push_constants_for_mesh(
        &self,
        mesh_idx: usize,
        model: Mat4,
        base_normal_cols: [[f32; 4]; 3],
        material_diffuse: [f32; 4],
    ) -> PushConstants {
        let skin = self
            .skin_slot_ranges
            .get(mesh_idx)
            .and_then(|o| *o)
            .and_then(|(inf_offset, _inf_count)| {
                let skin_idx = self.mesh_skin_indices.get(mesh_idx).copied().unwrap_or(0);
                let palette = self.skin_palettes.get(skin_idx)?;
                if palette.is_empty() {
                    return None;
                }
                let palette_base = (skin_idx * crate::common::MAX_SKIN_JOINTS) as u32;
                let base_vertex = self.mesh_base_vertices.get(mesh_idx).copied().unwrap_or(0);
                let joint_count = palette.len().min(crate::common::MAX_SKIN_JOINTS) as u32;
                Some((palette_base, inf_offset, base_vertex, joint_count))
            });
        PushConstants {
            model: model.to_cols_array_2d(),
            normal_cols: encode_skin_push_cols(base_normal_cols, skin),
            material_diffuse,
        }
    }

    /// Upload the current frame's skeletal skinning palette SSBO and (when dirty)
    /// repacked per-vertex influence SSBO for `frame`. Old buffers are retired
    /// via `retired_buffers[frame]` so in-flight GPU work is never overwritten.
    pub(super) fn sync_skin_buffers(&mut self, frame: usize) -> Result<(), RendererError> {
        let mut need_desc_update = false;

        if self.skin_influences_dirty[frame] {
            let mut packed_inf: Vec<GpuSkinInfluence> = Vec::new();
            let max_slots = self.mesh_skin_influences.len();
            if self.skin_slot_ranges.len() < max_slots {
                self.skin_slot_ranges.resize(max_slots, None);
            }
            for (slot_idx, slot) in self.mesh_skin_influences.iter().enumerate() {
                if let Some(infs) = slot.as_ref().filter(|v| !v.is_empty()) {
                    let offset = packed_inf.len() as u32;
                    let count = infs.len() as u32;
                    packed_inf.extend_from_slice(infs);
                    self.skin_slot_ranges[slot_idx] = Some((offset, count));
                } else {
                    self.skin_slot_ranges[slot_idx] = None;
                }
            }
            if packed_inf.is_empty() {
                packed_inf.push(GpuSkinInfluence::default());
            }
            if packed_inf.len() > self.skin_influence_caps[frame] {
                let new_cap = packed_inf.len().next_power_of_two().max(64);
                let new_bytes =
                    (new_cap * std::mem::size_of::<GpuSkinInfluence>()) as vk::DeviceSize;
                let (new_buf, new_mem) = create_buffer(
                    &self.instance,
                    self.physical_device,
                    &self.device,
                    new_bytes,
                    vk::BufferUsageFlags::STORAGE_BUFFER,
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                )?;
                let new_ptr = unsafe {
                    self.device
                        .map_memory(new_mem, 0, new_bytes, vk::MemoryMapFlags::empty())?
                } as *mut u8;
                let (old_buf, old_mem, old_ptr) = self.skin_influence_buffers[frame];
                if old_buf != vk::Buffer::null() {
                    if !old_ptr.is_null() {
                        unsafe { self.device.unmap_memory(old_mem) };
                    }
                    self.retired_buffers[frame].push(RetiredBuffer {
                        buffer: old_buf,
                        memory: old_mem,
                    });
                }
                self.skin_influence_buffers[frame] = (new_buf, new_mem, new_ptr);
                self.skin_influence_caps[frame] = new_cap;
                need_desc_update = true;
            }
            let bytes: &[u8] = bytemuck::cast_slice(&packed_inf);
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    self.skin_influence_buffers[frame].2,
                    bytes.len(),
                );
            }
            self.skin_influences_dirty[frame] = false;
        }

        // Upload active skin palettes every frame so animated joint updates are always fresh.
        if !self.skin_palettes.is_empty() || self.skin_palettes_dirty[frame] {
            let (packed_pal, _counts) = pack_skin_palettes(&self.skin_palettes);
            if packed_pal.len() > self.skin_palette_caps[frame] {
                let new_cap = packed_pal
                    .len()
                    .next_power_of_two()
                    .max(crate::common::MAX_SKIN_JOINTS);
                let new_bytes =
                    (new_cap * std::mem::size_of::<[[f32; 4]; 4]>()) as vk::DeviceSize;
                let (new_buf, new_mem) = create_buffer(
                    &self.instance,
                    self.physical_device,
                    &self.device,
                    new_bytes,
                    vk::BufferUsageFlags::STORAGE_BUFFER,
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                )?;
                let new_ptr = unsafe {
                    self.device
                        .map_memory(new_mem, 0, new_bytes, vk::MemoryMapFlags::empty())?
                } as *mut u8;
                let (old_buf, old_mem, old_ptr) = self.skin_palette_buffers[frame];
                if old_buf != vk::Buffer::null() {
                    if !old_ptr.is_null() {
                        unsafe { self.device.unmap_memory(old_mem) };
                    }
                    self.retired_buffers[frame].push(RetiredBuffer {
                        buffer: old_buf,
                        memory: old_mem,
                    });
                }
                self.skin_palette_buffers[frame] = (new_buf, new_mem, new_ptr);
                self.skin_palette_caps[frame] = new_cap;
                need_desc_update = true;
            }
            let bytes: &[u8] = bytemuck::cast_slice(&packed_pal);
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    self.skin_palette_buffers[frame].2,
                    bytes.len(),
                );
            }
            self.skin_palettes_dirty[frame] = false;
        }

        if self.morph_dirty[frame] || self.morph_weights_dirty[frame] {
            let max_slots = self.mesh_morph_data.len();
            if self.mesh_morph_dyn_offsets.len() < max_slots {
                self.mesh_morph_dyn_offsets.resize(max_slots, 0);
            }
            let stride = self.morph_params_stride;
            let mut params_list: Vec<GpuMorphParams> = vec![GpuMorphParams::default()];
            let mut packed_deltas: Vec<GpuMorphDelta> = Vec::new();
            let mut packed_weights: Vec<f32> = Vec::new();
            for (slot_idx, slot) in self.mesh_morph_data.iter().enumerate() {
                if let Some((deltas, target_count, vertex_count)) = slot.as_ref() {
                    if *target_count == 0 || *vertex_count == 0 || deltas.is_empty() {
                        self.mesh_morph_dyn_offsets[slot_idx] = 0;
                        continue;
                    }
                    let delta_base = packed_deltas.len() as u32;
                    let weight_base = packed_weights.len() as u32;
                    packed_deltas.extend_from_slice(deltas);
                    let weights = self.mesh_morph_weights.get(slot_idx);
                    for t in 0..(*target_count as usize) {
                        let w = weights
                            .and_then(|wv| wv.get(t))
                            .copied()
                            .filter(|v| v.is_finite())
                            .unwrap_or(0.0);
                        packed_weights.push(w);
                    }
                    let base_vertex = self.mesh_base_vertices.get(slot_idx).copied().unwrap_or(0);
                    let param_slot = params_list.len();
                    params_list.push(GpuMorphParams {
                        params: [*target_count, *vertex_count, base_vertex, delta_base],
                        extra: [weight_base, 0, 0, 0],
                    });
                    self.mesh_morph_dyn_offsets[slot_idx] = (param_slot * stride) as u32;
                } else {
                    self.mesh_morph_dyn_offsets[slot_idx] = 0;
                }
            }
            if packed_deltas.is_empty() {
                packed_deltas.push(GpuMorphDelta::default());
            }
            if packed_weights.is_empty() {
                packed_weights.push(0.0);
            }

            if params_list.len() > self.morph_params_caps[frame] {
                let new_cap = params_list.len().next_power_of_two().max(4);
                let new_bytes = (new_cap * stride) as vk::DeviceSize;
                let (new_buf, new_mem) = create_buffer(
                    &self.instance,
                    self.physical_device,
                    &self.device,
                    new_bytes,
                    vk::BufferUsageFlags::UNIFORM_BUFFER,
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                )?;
                let new_ptr = unsafe {
                    self.device
                        .map_memory(new_mem, 0, new_bytes, vk::MemoryMapFlags::empty())?
                } as *mut u8;
                let (old_buf, old_mem, old_ptr) = self.morph_params_buffers[frame];
                if old_buf != vk::Buffer::null() {
                    if !old_ptr.is_null() {
                        unsafe { self.device.unmap_memory(old_mem) };
                    }
                    self.retired_buffers[frame].push(RetiredBuffer {
                        buffer: old_buf,
                        memory: old_mem,
                    });
                }
                self.morph_params_buffers[frame] = (new_buf, new_mem, new_ptr);
                self.morph_params_caps[frame] = new_cap;
                need_desc_update = true;
            }
            let raw_params_size = std::mem::size_of::<GpuMorphParams>();
            for (slot_i, p) in params_list.iter().enumerate() {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        bytemuck::bytes_of(p).as_ptr(),
                        self.morph_params_buffers[frame].2.add(slot_i * stride),
                        raw_params_size,
                    );
                }
            }

            if self.morph_dirty[frame] {
                if packed_deltas.len() > self.morph_delta_caps[frame] {
                    let new_cap = packed_deltas.len().next_power_of_two().max(64);
                    let new_bytes =
                        (new_cap * std::mem::size_of::<GpuMorphDelta>()) as vk::DeviceSize;
                    let (new_buf, new_mem) = create_buffer(
                        &self.instance,
                        self.physical_device,
                        &self.device,
                        new_bytes,
                        vk::BufferUsageFlags::STORAGE_BUFFER,
                        vk::MemoryPropertyFlags::HOST_VISIBLE
                            | vk::MemoryPropertyFlags::HOST_COHERENT,
                    )?;
                    let new_ptr = unsafe {
                        self.device
                            .map_memory(new_mem, 0, new_bytes, vk::MemoryMapFlags::empty())?
                    } as *mut u8;
                    let (old_buf, old_mem, old_ptr) = self.morph_delta_buffers[frame];
                    if old_buf != vk::Buffer::null() {
                        if !old_ptr.is_null() {
                            unsafe { self.device.unmap_memory(old_mem) };
                        }
                        self.retired_buffers[frame].push(RetiredBuffer {
                            buffer: old_buf,
                            memory: old_mem,
                        });
                    }
                    self.morph_delta_buffers[frame] = (new_buf, new_mem, new_ptr);
                    self.morph_delta_caps[frame] = new_cap;
                    need_desc_update = true;
                }
                let dbytes: &[u8] = bytemuck::cast_slice(&packed_deltas);
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        dbytes.as_ptr(),
                        self.morph_delta_buffers[frame].2,
                        dbytes.len(),
                    );
                }
                self.morph_dirty[frame] = false;
            }

            if packed_weights.len() > self.morph_weight_caps[frame] {
                let new_cap = packed_weights.len().next_power_of_two().max(16);
                let new_bytes = (new_cap * std::mem::size_of::<f32>()) as vk::DeviceSize;
                let (new_buf, new_mem) = create_buffer(
                    &self.instance,
                    self.physical_device,
                    &self.device,
                    new_bytes,
                    vk::BufferUsageFlags::STORAGE_BUFFER,
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                )?;
                let new_ptr = unsafe {
                    self.device
                        .map_memory(new_mem, 0, new_bytes, vk::MemoryMapFlags::empty())?
                } as *mut u8;
                let (old_buf, old_mem, old_ptr) = self.morph_weight_buffers[frame];
                if old_buf != vk::Buffer::null() {
                    if !old_ptr.is_null() {
                        unsafe { self.device.unmap_memory(old_mem) };
                    }
                    self.retired_buffers[frame].push(RetiredBuffer {
                        buffer: old_buf,
                        memory: old_mem,
                    });
                }
                self.morph_weight_buffers[frame] = (new_buf, new_mem, new_ptr);
                self.morph_weight_caps[frame] = new_cap;
                need_desc_update = true;
            }
            let wbytes: &[u8] = bytemuck::cast_slice(&packed_weights);
            unsafe {
                std::ptr::copy_nonoverlapping(
                    wbytes.as_ptr(),
                    self.morph_weight_buffers[frame].2,
                    wbytes.len(),
                );
            }
            self.morph_weights_dirty[frame] = false;
        }

        if need_desc_update {
            update_skin_descriptor_set(
                &self.device,
                self.skin_descriptor_sets[frame],
                self.skin_palette_buffers[frame].0,
                self.skin_influence_buffers[frame].0,
                self.morph_params_buffers[frame].0,
                self.morph_delta_buffers[frame].0,
                self.morph_weight_buffers[frame].0,
            );
        }
        Ok(())
    }
}

