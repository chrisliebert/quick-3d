// Copyright(C) 2016-2026 Chris Liebert
// Vulkan reflection probe registry and cubemap baking.

use super::*;

/// A reflection probe plus its baked cubemap.
pub(crate) struct ReflectionProbe {
    pub(crate) position: Vec3,
    pub(crate) radius: f32,
    pub(crate) aabb_min: Vec3,
    pub(crate) aabb_max: Vec3,
    pub(crate) parallax_corrected: bool,
    pub(crate) baked: bool,
    pub(crate) cubemap: VulkanCubemap,
}

/// Face order matches Vulkan cubemap layers: +X, -X, +Y, -Y, +Z, -Z.
/// `up` is negated relative to the raw cubemap table to cancel the
/// `vulkan_clip_matrix()` Y-flip applied when rendering each face (B-195).
pub(crate) const PROBE_FACE_DIRS: [(Vec3, Vec3); 6] = [
    (Vec3::X, Vec3::Y),
    (Vec3::NEG_X, Vec3::Y),
    (Vec3::Y, Vec3::NEG_Z),
    (Vec3::NEG_Y, Vec3::Z),
    (Vec3::Z, Vec3::Y),
    (Vec3::NEG_Z, Vec3::Y),
];

/// Resolution of each baked probe cubemap face.
pub const PROBE_FACE_SIZE: u32 = 128;

/// Build a 90-degree camera for one cubemap face. The pitch clamp in
/// `Camera::look_at` prevents straight-up/down aims, so fields are set directly.
pub(crate) fn probe_face_camera(position: Vec3, forward: Vec3, up: Vec3) -> Camera {
    let projection =
        Mat4::perspective_rh_gl(std::f32::consts::FRAC_PI_2, 1.0, 0.1, 500.0).to_cols_array_2d();
    Camera {
        modelview_matrix: Mat4::look_at_rh(position, position + forward, up).to_cols_array_2d(),
        projection_matrix: projection,
        position,
        direction: forward,
        right: forward.cross(up).normalize_or_zero(),
        up,
        yaw: 0.0,
        pitch: 0.0,
        roll: 0.0,
        fov_rad: std::f32::consts::FRAC_PI_2,
        near_plane: 0.1,
        far_plane: 500.0,
        aspect: 1.0,
        target_distance: 1.0,
        ortho_bounds: [-1.0, 1.0, -1.0, 1.0],
        is_ortho: false,
    }
}

impl VulkanState {
    /// Renders the six cubemap faces for every registered probe into a shared
    /// 6-layer render target, then copies each face into the probe's cubemap.
    pub(crate) fn bake_probe_cubemaps(
        &mut self,
        shader: &Shader,
        camera: &Camera,
        scene_graph: &mut SceneGraph,
        mesh_infos: &[MeshRenderInfo],
    ) -> Result<(), RendererError> {
        let probe_count = self.reflection_probes.len();
        if probe_count == 0 {
            return Ok(());
        }
        self.ensure_probe_resources(shader)?;

        let viewport = vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: PROBE_FACE_SIZE as f32,
            height: PROBE_FACE_SIZE as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let scissor = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D {
                width: PROBE_FACE_SIZE,
                height: PROBE_FACE_SIZE,
            },
        };
        let clear_values = [
            vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: [0.38, 0.68, 0.92, 1.0],
                },
            },
            vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: 1.0,
                    stencil: 0,
                },
            },
        ];
        let probe_bounds = scene_graph.compute_scene_bounds();
        let _ = camera;
        let frame = self.current_frame;
        for probe_idx in 0..probe_count {
            let probe_pos = self.reflection_probes[probe_idx].position;
            for (face, (forward, up)) in PROBE_FACE_DIRS.iter().enumerate() {
                let face_camera = probe_face_camera(probe_pos, *forward, *up);
                // Frame uniforms: reuse the frame UBO scratch of the current frame slot.
                // Submit & wait per face below so the GPU reads this face's uniforms before
                // the CPU overwrites frame_ubo_mapped[frame] for the next face (B-195).
                let mut dir_lights =
                    [DirectionalLightUniforms::default(); MAX_DIRECTIONAL_LIGHTS];
                let (dir_light_count, primary_dir_idx, primary_dir) =
                    self.dir_light_table.pack(&mut dir_lights);
                let light_pos = primary_dir * 70.0;
                let uniforms = FrameUniforms {
                    projection: face_camera.projection_matrix,
                    view: face_camera.modelview_matrix,
                    light_space_matrix: fit_directional_shadow_matrix(
                        &face_camera,
                        &probe_bounds,
                        light_pos,
                    )
                    .to_cols_array_2d(),
                    light_pos: [light_pos.x, light_pos.y, light_pos.z, 0.0],
                    camera_pos: [probe_pos.x, probe_pos.y, probe_pos.z, 1.0],
                    reflection_params: [
                        if self.reflections_enabled { 1.0 } else { 0.0 },
                        if self.skybox_enabled { 1.0 } else { 0.0 },
                        if self.skybox_has_cubemap { 1.0 } else { 0.0 },
                        0.0,
                    ],
                    viewport: [
                        PROBE_FACE_SIZE as f32,
                        PROBE_FACE_SIZE as f32,
                        1.0 / PROBE_FACE_SIZE as f32,
                        1.0 / PROBE_FACE_SIZE as f32,
                    ],
                    inv_view_proj: reflection_inv_view_proj(
                        &face_camera.projection_matrix,
                        &face_camera.modelview_matrix,
                    )
                    .to_cols_array_2d(),
                    light_params: [0.0, 0.0, 0.0, 0.0],
                    cascade_light_space: [Mat4::IDENTITY.to_cols_array_2d(); MAX_SHADOW_CASCADES],
                    cascade_splits: [0.0, 0.0, 0.0, 1.0],
                    probe_position: [0.0; 4],
                    local_shadows: [LocalShadowUniforms::default(); MAX_LOCAL_SHADOW_LIGHTS],
                    dir_light_params: [dir_light_count as f32, primary_dir_idx as f32, 0.0, 0.0],
                    dir_lights,
                    probe_box_min: [0.0; 4],
                    probe_box_max: [0.0; 4],
                    cluster_params: [0.1, 1000.0, 0.0, 0.0],
                    decal_params: [0.0; 4],
                };
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        bytemuck::bytes_of(&uniforms).as_ptr(),
                        self.frame_ubo_mapped[frame],
                        std::mem::size_of::<FrameUniforms>(),
                    );
                }
                let cmd = begin_single_time_commands(&self.device, self.command_pool)?;
                unsafe {
                    self.device.cmd_bind_pipeline(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        self.probe_pipeline,
                    );
                    self.device.cmd_set_viewport(cmd, 0, &[viewport]);
                    self.device.cmd_set_scissor(cmd, 0, &[scissor]);
                }
                let rp_begin = vk::RenderPassBeginInfo::default()
                    .render_pass(self.probe_render_pass)
                    .framebuffer(self.probe_framebuffers[face])
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D {
                            width: PROBE_FACE_SIZE,
                            height: PROBE_FACE_SIZE,
                        },
                    })
                    .clear_values(&clear_values);
                unsafe {
                    self.device
                        .cmd_begin_render_pass(cmd, &rp_begin, vk::SubpassContents::INLINE);
                }
                self.record_probe_face(cmd, frame, mesh_infos);
                unsafe {
                    self.device.cmd_end_render_pass(cmd);
                }
                // Copy the rendered face into this probe's cubemap layer.
                let scratch_range = vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                };
                // Transition only this face's layer so previous faces are preserved (B-195).
                let cube_range = vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: face as u32,
                    layer_count: 1,
                };
                let probe_image = self.reflection_probes[probe_idx].cubemap.image;
                let barriers = [
                    vk::ImageMemoryBarrier::default()
                        .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                        .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(self.probe_face_image)
                        .subresource_range(scratch_range)
                        .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                        .dst_access_mask(vk::AccessFlags::TRANSFER_READ),
                    vk::ImageMemoryBarrier::default()
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(probe_image)
                        .subresource_range(cube_range)
                        .src_access_mask(vk::AccessFlags::empty())
                        .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE),
                ];
                unsafe {
                    self.device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                            | vk::PipelineStageFlags::FRAGMENT_SHADER,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &barriers,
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
                            base_array_layer: face as u32,
                            layer_count: 1,
                        })
                        .extent(vk::Extent3D {
                            width: PROBE_FACE_SIZE,
                            height: PROBE_FACE_SIZE,
                            depth: 1,
                        })];
                    self.device.cmd_copy_image(
                        cmd,
                        self.probe_face_image,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        probe_image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &copy,
                    );
                    let restore = [
                        vk::ImageMemoryBarrier::default()
                            .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                            .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .image(self.probe_face_image)
                            .subresource_range(scratch_range)
                            .src_access_mask(vk::AccessFlags::TRANSFER_READ)
                            .dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE),
                        vk::ImageMemoryBarrier::default()
                            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                            .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .image(probe_image)
                            .subresource_range(cube_range)
                            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                            .dst_access_mask(vk::AccessFlags::SHADER_READ),
                    ];
                    self.device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                            | vk::PipelineStageFlags::FRAGMENT_SHADER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &restore,
                    );
                }
                end_single_time_commands(
                    &self.device,
                    self.command_pool,
                    self.graphics_queue,
                    cmd,
                )?;
            }
            self.reflection_probes[probe_idx].baked = true;
        }
        self.write_probe_descriptor();
        Ok(())
    }

    /// Draws every live mesh once with the probe pipeline (no culling: a probe
    /// sees the whole scene around it).
    pub(crate) fn record_probe_face(
        &self,
        cmd: vk::CommandBuffer,
        frame: usize,
        mesh_infos: &[MeshRenderInfo],
    ) {
        let tex_len = self.textures.len();
        unsafe {
            let mut using_shared = false;
            let mut last_ds: Option<vk::DescriptorSet> = None;
            self.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.probe_pipeline_layout,
                1,
                &[self.reflection_descriptor_sets[frame]],
                &[],
            );
            self.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.probe_pipeline_layout,
                3,
                &[self.skin_descriptor_sets[frame]],
                &[0],
            );
            let mut last_probe_morph_offset = 0u32;
            for (idx, info) in mesh_infos.iter().enumerate() {
                if !info.alive || info.index_count == 0 {
                    continue;
                }
                if info.has_custom_buffers {
                    if let Some(Some(custom)) = self.custom_mesh_buffers.get(idx) {
                        self.device
                            .cmd_bind_vertex_buffers(cmd, 0, &[custom.vertex_buffer], &[0]);
                        self.device.cmd_bind_index_buffer(
                            cmd,
                            custom.index_buffer,
                            0,
                            vk::IndexType::UINT32,
                        );
                        using_shared = false;
                    } else {
                        continue;
                    }
                } else if !using_shared {
                    self.device
                        .cmd_bind_vertex_buffers(cmd, 0, &[self.vertex_buffer], &[0]);
                    self.device.cmd_bind_index_buffer(
                        cmd,
                        self.index_buffer,
                        0,
                        vk::IndexType::UINT32,
                    );
                    using_shared = true;
                }
                let ds = info
                    .material_index
                    .and_then(|mi| self.materials.get(mi))
                    .and_then(|m| m.as_ref())
                    .map(|m| m.descriptor_sets[frame])
                    .or_else(|| {
                        let mut tex_idx = info.texture_index.min(tex_len.saturating_sub(1));
                        if self
                            .textures
                            .get(tex_idx)
                            .and_then(|t| t.as_ref())
                            .is_none()
                        {
                            tex_idx = 0;
                        }
                        self.textures
                            .get(tex_idx)
                            .and_then(|t| t.as_ref())
                            .map(|t| t.descriptor_sets[frame])
                    });
                if let Some(ds) = ds {
                    if last_ds != Some(ds) {
                        self.device.cmd_bind_descriptor_sets(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            self.probe_pipeline_layout,
                            0,
                            &[ds],
                            &[],
                        );
                        last_ds = Some(ds);
                    }
                }
                let pc = self.push_constants_for_mesh(
                    idx,
                    self.last_mesh_matrices[idx],
                    self.last_mesh_normal_cols[idx],
                    info.material_diffuse,
                );
                self.bind_morph_offset_if_changed(
                    cmd,
                    self.probe_pipeline_layout,
                    3,
                    frame,
                    idx,
                    &mut last_probe_morph_offset,
                );
                self.device.cmd_push_constants(
                    cmd,
                    self.probe_pipeline_layout,
                    vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                    0,
                    bytemuck::bytes_of(&pc),
                );
                let (inst_buf, inst_count) = self
                    .instance_buffers
                    .get(idx)
                    .and_then(|o| o.as_ref())
                    .map(|b| (b.buffer, b.count))
                    .unwrap_or((self.default_instance_buffer, 1));
                self.device
                    .cmd_bind_vertex_buffers(cmd, 1, &[inst_buf], &[0]);
                self.device.cmd_draw_indexed(
                    cmd,
                    info.index_count,
                    inst_count,
                    info.first_index,
                    0,
                    0,
                );
            }
        }
    }

    /// Lazily creates the probe render pass/pipeline, the shared face target
    /// and its six (one per face, identical) framebuffers.
    pub(crate) fn ensure_probe_resources(&mut self, shader: &Shader) -> Result<(), RendererError> {
        if self.probe_pipeline != vk::Pipeline::null() {
            return Ok(());
        }
        let extent = vk::Extent2D {
            width: PROBE_FACE_SIZE,
            height: PROBE_FACE_SIZE,
        };
        let render_pass = create_main_render_pass(
            &self.device,
            self.hdr_format,
            self.depth_format,
            vk::SampleCountFlags::TYPE_1,
            true,
        )?;
        let (face_image, face_memory, face_view) = create_image_and_view(
            &self.instance,
            self.physical_device,
            &self.device,
            extent,
            self.hdr_format,
            vk::SampleCountFlags::TYPE_1,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
            vk::ImageAspectFlags::COLOR,
        )?;
        let depth = create_depth_resources(
            &self.instance,
            self.physical_device,
            &self.device,
            extent,
            self.depth_format,
            vk::SampleCountFlags::TYPE_1,
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
        )?;
        let (pipeline_layout, pipeline, ds_pipeline, blend_pipeline) = create_main_pipeline(
            &self.device,
            render_pass,
            self.descriptor_set_layout,
            self.reflection_descriptor_set_layout,
            self.forward_plus_set_layout,
            self.skin_descriptor_set_layout,
            vk::SampleCountFlags::TYPE_1,
            shader,
        )?;
        unsafe {
            self.device.destroy_pipeline(ds_pipeline, None);
            self.device.destroy_pipeline(blend_pipeline, None);
        }
        let attachments = [face_view, depth.2];
        let fb_info = vk::FramebufferCreateInfo::default()
            .render_pass(render_pass)
            .attachments(&attachments)
            .width(PROBE_FACE_SIZE)
            .height(PROBE_FACE_SIZE)
            .layers(1);
        let framebuffer = unsafe { self.device.create_framebuffer(&fb_info, None)? };
        self.probe_render_pass = render_pass;
        self.probe_face_image = face_image;
        self.probe_face_memory = face_memory;
        self.probe_face_view = face_view;
        self.probe_depth = depth;
        self.probe_pipeline_layout = pipeline_layout;
        self.probe_pipeline = pipeline;
        self.probe_framebuffers = [framebuffer; 6];
        Ok(())
    }

    /// Points the probe sampler descriptor at the most recently baked probe.
    pub(crate) fn write_probe_descriptor(&self) {
        // Before any bake, binding 3 mirrors the skybox cubemap so the shader
        // never samples an unbound descriptor; `probe_position.w` stays 0 so it
        // is not blended in.
        let (view, sampler) = match self.reflection_probes.iter().find(|p| p.baked) {
            Some(probe) => (probe.cubemap.view, probe.cubemap.sampler),
            None => (self.skybox_cubemap.view, self.skybox_cubemap.sampler),
        };
        let info = [vk::DescriptorImageInfo::default()
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .image_view(view)
            .sampler(sampler)];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(self.reflection_descriptor_sets[0])
                .dst_binding(3)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&info),
            vk::WriteDescriptorSet::default()
                .dst_set(self.reflection_descriptor_sets[1])
                .dst_binding(3)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&info),
        ];
        unsafe { self.device.update_descriptor_sets(&writes, &[]) };
    }

    pub(crate) fn add_reflection_probe(
        &mut self,
        position: Vec3,
        radius: f32,
    ) -> Result<ReflectionProbeId, RendererError> {
        let (image, memory, view) = create_empty_cubemap(
            &self.instance,
            self.physical_device,
            &self.device,
            PROBE_FACE_SIZE,
            self.hdr_format,
        )?;
        let sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .max_lod(1.0);
        let sampler = unsafe { self.device.create_sampler(&sampler_info, None)? };
        let descriptor_sets = self.reflection_descriptor_sets;
        let id = self.reflection_probes.len();
        let safe_radius = radius.max(0.0);
        self.reflection_probes.push(ReflectionProbe {
            position,
            radius: safe_radius,
            aabb_min: position - Vec3::splat(safe_radius),
            aabb_max: position + Vec3::splat(safe_radius),
            parallax_corrected: safe_radius > 0.0,
            baked: false,
            cubemap: VulkanCubemap {
                image,
                memory,
                view,
                sampler,
                descriptor_sets,
                mip_levels: 1,
            },
        });
        self.probe_uniform_dirty = true;
        Ok(ReflectionProbeId(id))
    }

    pub(crate) fn set_reflection_probe_bounds(
        &mut self,
        id: ReflectionProbeId,
        aabb_min: Vec3,
        aabb_max: Vec3,
    ) -> bool {
        let Some(probe) = self.reflection_probes.get_mut(id.0) else {
            return false;
        };
        let mn = aabb_min.min(aabb_max);
        let mx = aabb_min.max(aabb_max);
        probe.aabb_min = mn;
        probe.aabb_max = mx;
        probe.parallax_corrected = mx.x > mn.x && mx.y > mn.y && mx.z > mn.z;
        self.probe_uniform_dirty = true;
        true
    }

    pub(crate) fn reflection_probe_bounds(&self, id: ReflectionProbeId) -> Option<(Vec3, Vec3)> {
        self.reflection_probes
            .get(id.0)
            .map(|p| (p.aabb_min, p.aabb_max))
    }

    pub(crate) fn remove_reflection_probe(&mut self, id: ReflectionProbeId) -> bool {
        if id.0 >= self.reflection_probes.len() {
            return false;
        }
        let probe = self.reflection_probes.remove(id.0);
        self.probe_uniform_dirty = true;
        unsafe {
            let _ = self.device.device_wait_idle();
        }
        self.write_probe_descriptor();
        unsafe {
            self.device.destroy_image_view(probe.cubemap.view, None);
            self.device.destroy_image(probe.cubemap.image, None);
            self.device.free_memory(probe.cubemap.memory, None);
            self.device.destroy_sampler(probe.cubemap.sampler, None);
        }
        true
    }
}
