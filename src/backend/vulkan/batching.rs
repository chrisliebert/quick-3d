// Copyright (C) 2016-2026 Chris Liebert
// Automatic instancing batch planning and screen-space LOD selection.

use super::*;

/// Groups `items` (mesh index, material key, geometry range) into instancing
/// batches: every material key with at least `min_count` members yields one
/// batch of geometry groups (same index range -> one instanced draw each).
/// Returns `(batches, batched_mesh_indices)`.
#[must_use]
pub fn plan_auto_batches(
    items: &[(usize, Option<usize>, (u32, u32))],
    min_count: usize,
) -> (Vec<AutoBatch>, Vec<usize>) {
    let mut by_material: std::collections::HashMap<Option<usize>, Vec<usize>> =
        std::collections::HashMap::new();
    for (i, (idx, mat, _geom)) in items.iter().enumerate() {
        let _ = idx;
        by_material.entry(*mat).or_default().push(i);
    }
    let mut batches = Vec::new();
    let mut batched = Vec::new();
    for (mat, members) in by_material {
        if members.len() < min_count.max(1) {
            continue;
        }
        let mut groups: Vec<(u32, u32, Vec<usize>)> = Vec::new();
        for &mi in &members {
            let (mesh_idx, _, geom) = items[mi];
            match groups
                .iter_mut()
                .find(|(f, c, _)| *f == geom.0 && *c == geom.1)
            {
                Some((_, _, list)) => list.push(mesh_idx),
                None => groups.push((geom.0, geom.1, vec![mesh_idx])),
            }
        }
        for (_, _, list) in &groups {
            batched.extend_from_slice(list);
        }
        batches.push(AutoBatch {
            material_index: mat,
            groups,
        });
    }
    batches.sort_by_key(|b| b.material_index);
    batched.sort_unstable();
    (batches, batched)
}

/// One automatic instancing batch: a material and its geometry groups.
#[derive(Clone, Debug)]
pub struct AutoBatch {
    pub material_index: Option<usize>,
    /// (first_index, index_count, member mesh indices) — one instanced draw per group.
    pub groups: Vec<(u32, u32, Vec<usize>)>,
}

/// Screen-space thresholds (in pixels of projected bounding-sphere diameter)
/// below which each LOD level is selected.
pub const LOD0_MAX_SCREEN_PX: f32 = 96.0;
pub const LOD1_MAX_SCREEN_PX: f32 = 32.0;

/// Picks the index range for a mesh given its projected screen diameter.
/// `lod_ranges` is ordered coarsest-first (generated level 0 then 1).
#[must_use]
pub fn select_lod_range(base: (u32, u32), lod_ranges: &[(u32, u32)], screen_px: f32) -> (u32, u32) {
    if lod_ranges.is_empty() || !screen_px.is_finite() {
        return base;
    }
    if screen_px < LOD1_MAX_SCREEN_PX && lod_ranges.len() >= 2 {
        lod_ranges[1]
    } else if screen_px < LOD0_MAX_SCREEN_PX {
        lod_ranges[0]
    } else {
        base
    }
}

/// Projected screen diameter (pixels) of a bounding sphere.
#[must_use]
pub fn projected_screen_diameter(radius: f32, distance: f32, fov_y: f32, viewport_h: f32) -> f32 {
    let dist = distance.max(radius.max(1e-4));
    (2.0 * radius / dist) * (viewport_h / (2.0 * (fov_y * 0.5).tan()))
}

impl VulkanState {
    /// Updates `selected_lod_ranges` for every mesh from the camera and
    /// returns how many meshes will draw a generated LOD level.
    pub(super) fn select_mesh_lods(&mut self, camera: &Camera) -> usize {
        let n = self.last_mesh_matrices.len();
        if self.selected_lod_ranges.len() != n {
            self.selected_lod_ranges = vec![(0, 0); n];
        }
        let p = camera.projection_matrix;
        let p11 = if p[1][1] != 0.0 { p[1][1] } else { 2.4142 };
        let fov_y = 2.0 * (1.0f32 / p11).atan();
        let viewport_h = self.swapchain_extent.height.max(1) as f32;
        let mut selections = 0;
        for idx in 0..n {
            let Some(&(base, ref lod_ranges)) = self.mesh_lod_ranges.get(idx) else {
                self.selected_lod_ranges[idx] = (0, 0);
                continue;
            };
            let (center, radius) = self
                .mesh_bounds
                .get(idx)
                .copied()
                .unwrap_or(([0.0; 3], 0.0));
            let chosen = if lod_ranges.is_empty() {
                base
            } else {
                let model = self.last_mesh_matrices[idx];
                let world_center = model.transform_point3(Vec3::from(center));
                let scale = model.transform_vector3(Vec3::X).length();
                let px = projected_screen_diameter(
                    radius * scale,
                    world_center.distance(camera.position),
                    fov_y,
                    viewport_h,
                );
                let r = select_lod_range(base, lod_ranges, px);
                if r != base {
                    selections += 1;
                }
                r
            };
            self.selected_lod_ranges[idx] = chosen;
        }
        selections
    }

    /// Grows (if needed) the per-frame host-visible instance buffer used by
    /// automatic batches and returns the mapped pointer for `frame`.
    pub(super) fn ensure_auto_instance_buffer(
        &mut self,
        frame: usize,
        count: usize,
    ) -> Result<*mut InstanceData, RendererError> {
        if count <= self.auto_instance_capacity[frame] {
            return Ok(self.auto_instance_buffers[frame].2 as *mut InstanceData);
        }
        unsafe {
            let (buf, mem, ptr) = self.auto_instance_buffers[frame];
            if buf != vk::Buffer::null() {
                if !ptr.is_null() {
                    self.device.unmap_memory(mem);
                }
                self.retired_buffers[frame].push(RetiredBuffer {
                    buffer: buf,
                    memory: mem,
                });
            }
        }
        let capacity = count.max(64).next_power_of_two();
        let size = (capacity * std::mem::size_of::<InstanceData>()) as vk::DeviceSize;
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(vk::BufferUsageFlags::VERTEX_BUFFER | vk::BufferUsageFlags::STORAGE_BUFFER)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { self.device.create_buffer(&info, None)? };
        let req = unsafe { self.device.get_buffer_memory_requirements(buffer) };
        let mem_type = find_memory_type(
            &self.instance,
            self.physical_device,
            req.memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type);
        let memory = unsafe { self.device.allocate_memory(&alloc, None)? };
        unsafe {
            self.device.bind_buffer_memory(buffer, memory, 0)?;
            let ptr = self
                .device
                .map_memory(memory, 0, size, vk::MemoryMapFlags::empty())?
                as *mut u8;
            self.auto_instance_buffers[frame] = (buffer, memory, ptr);
        }
        self.auto_instance_capacity[frame] = capacity;
        Ok(self.auto_instance_buffers[frame].2 as *mut InstanceData)
    }
}
