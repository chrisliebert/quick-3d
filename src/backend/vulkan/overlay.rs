// Copyright (C) 2016-2026 Chris Liebert
// Editor overlay vertex buffer management and draw pass recording.

use super::*;

impl VulkanState {
    pub(super) fn ensure_overlay_buffer_capacity(
        &mut self,
        frame: usize,
        needed_verts: usize,
    ) -> Result<(), RendererError> {
        if needed_verts <= self.overlay_vertex_caps[frame] {
            return Ok(());
        }
        let new_cap = needed_verts
            .next_power_of_two()
            .max(INITIAL_OVERLAY_VERTEX_CAP);
        let byte_size = (new_cap * std::mem::size_of::<OverlayVertex>()) as vk::DeviceSize;
        let (new_buf, new_mem) = create_buffer(
            &self.instance,
            self.physical_device,
            &self.device,
            byte_size,
            vk::BufferUsageFlags::VERTEX_BUFFER,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        let new_mapped = unsafe {
            self.device
                .map_memory(new_mem, 0, byte_size, vk::MemoryMapFlags::empty())?
        } as *mut u8;
        unsafe {
            if !self.overlay_vertex_mapped[frame].is_null() {
                self.device
                    .unmap_memory(self.overlay_vertex_memories[frame]);
            }
            self.device
                .destroy_buffer(self.overlay_vertex_buffers[frame], None);
            self.device
                .free_memory(self.overlay_vertex_memories[frame], None);
        }
        self.overlay_vertex_buffers[frame] = new_buf;
        self.overlay_vertex_memories[frame] = new_mem;
        self.overlay_vertex_mapped[frame] = new_mapped;
        self.overlay_vertex_caps[frame] = new_cap;
        Ok(())
    }

    pub(super) fn record_overlay_pass(
        &mut self,
        cmd: vk::CommandBuffer,
        frame: usize,
        camera: &Camera,
        scene: &Scene,
        mesh_infos: &[MeshRenderInfo],
    ) -> Result<(), RendererError> {
        let has_selection = !self.selected_mesh_indices.is_empty();
        if self.overlay_batch.is_empty() && !has_selection {
            return Ok(());
        }

        // Build unified vertex buffer slice: [depth_lines | selection_wireframes | gizmo_lines | gizmo_tris]
        self.overlay_scratch.clear();
        self.overlay_scratch
            .extend_from_slice(&self.overlay_batch.depth_lines);
        let depth_line_count = self.overlay_scratch.len() as u32;

        let selection_line_start = self.overlay_scratch.len() as u32;
        if has_selection {
            let mut tmp = OverlayBatch::new();
            for &mesh_idx in &self.selected_mesh_indices {
                if !mesh_infos.get(mesh_idx).map(|m| m.alive).unwrap_or(false) {
                    continue;
                }
                if let Some(mesh) = scene.meshes.get(mesh_idx) {
                    let world = self
                        .last_mesh_matrices
                        .get(mesh_idx)
                        .copied()
                        .unwrap_or_else(|| *mesh.matrix.borrow());
                    tmp.add_mesh_wireframe(mesh, world, [1.0, 0.72, 0.15, 0.95]);
                }
            }
            self.overlay_scratch.extend_from_slice(&tmp.depth_lines);
        }
        let selection_line_count = (self.overlay_scratch.len() as u32) - selection_line_start;

        let gizmo_line_start = self.overlay_scratch.len() as u32;
        self.overlay_scratch
            .extend_from_slice(&self.overlay_batch.gizmo_lines);
        let gizmo_line_count = self.overlay_batch.gizmo_lines.len() as u32;

        let gizmo_tri_start = self.overlay_scratch.len() as u32;
        self.overlay_scratch
            .extend_from_slice(&self.overlay_batch.gizmo_tris);
        let gizmo_tri_count = self.overlay_batch.gizmo_tris.len() as u32;

        let total = self.overlay_scratch.len();
        if total == 0 {
            return Ok(());
        }

        self.ensure_overlay_buffer_capacity(frame, total)?;
        let byte_len = total * std::mem::size_of::<OverlayVertex>();
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytemuck::cast_slice::<OverlayVertex, u8>(&self.overlay_scratch).as_ptr(),
                self.overlay_vertex_mapped[frame],
                byte_len,
            );
        }

        let vp = Mat4::from_cols_array_2d(&camera.projection_matrix)
            * Mat4::from_cols_array_2d(&camera.modelview_matrix);
        let pc_base = OverlayPushConstants {
            view_proj: vp.to_cols_array_2d(),
            params: [0.0; 4],
        };
        let pc_selection = OverlayPushConstants {
            view_proj: vp.to_cols_array_2d(),
            params: if camera.is_orthographic() {
                [0.0, 0.0005, 0.0, 0.0]
            } else {
                [0.006, 0.0, 0.0, 0.0]
            },
        };

        unsafe {
            self.device.cmd_bind_vertex_buffers(
                cmd,
                0,
                &[self.overlay_vertex_buffers[frame]],
                &[0],
            );
            self.device.cmd_push_constants(
                cmd,
                self.overlay_pipeline_layout,
                vk::ShaderStageFlags::VERTEX,
                0,
                bytemuck::bytes_of(&pc_base),
            );
            if depth_line_count > 0 {
                self.device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.overlay_depth_line_pipeline,
                );
                self.device.cmd_draw(cmd, depth_line_count, 1, 0, 0);
            }
            if selection_line_count > 0 {
                self.device.cmd_push_constants(
                    cmd,
                    self.overlay_pipeline_layout,
                    vk::ShaderStageFlags::VERTEX,
                    0,
                    bytemuck::bytes_of(&pc_selection),
                );
                self.device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.overlay_depth_line_pipeline,
                );
                self.device
                    .cmd_draw(cmd, selection_line_count, 1, selection_line_start, 0);
                self.device.cmd_push_constants(
                    cmd,
                    self.overlay_pipeline_layout,
                    vk::ShaderStageFlags::VERTEX,
                    0,
                    bytemuck::bytes_of(&pc_base),
                );
            }
            if gizmo_tri_count > 0 {
                self.device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.overlay_xray_tri_pipeline,
                );
                self.device
                    .cmd_draw(cmd, gizmo_tri_count, 1, gizmo_tri_start, 0);
            }
            if gizmo_line_count > 0 {
                self.device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.overlay_xray_line_pipeline,
                );
                self.device
                    .cmd_draw(cmd, gizmo_line_count, 1, gizmo_line_start, 0);
            }
        }
        Ok(())
    }
}
