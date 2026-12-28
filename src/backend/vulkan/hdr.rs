// Copyright (C) 2016-2026 Chris Liebert
// HDR render target blit and SSR reflection history capture.

use super::*;

impl VulkanState {
    pub(super) fn destroy_reflection_history(&mut self) {
        unsafe {
            for i in 0..MAX_FRAMES_IN_FLIGHT {
                if self.reflection_history_color_view[i] != vk::ImageView::null() {
                    self.device
                        .destroy_image_view(self.reflection_history_color_view[i], None);
                    self.reflection_history_color_view[i] = vk::ImageView::null();
                }
                if self.reflection_history_color[i] != vk::Image::null() {
                    self.device
                        .destroy_image(self.reflection_history_color[i], None);
                    self.reflection_history_color[i] = vk::Image::null();
                }
                if self.reflection_history_color_memory[i] != vk::DeviceMemory::null() {
                    self.device
                        .free_memory(self.reflection_history_color_memory[i], None);
                    self.reflection_history_color_memory[i] = vk::DeviceMemory::null();
                }
                if self.reflection_history_depth_view[i] != vk::ImageView::null() {
                    self.device
                        .destroy_image_view(self.reflection_history_depth_view[i], None);
                    self.reflection_history_depth_view[i] = vk::ImageView::null();
                }
                if self.reflection_history_depth[i] != vk::Image::null() {
                    self.device
                        .destroy_image(self.reflection_history_depth[i], None);
                    self.reflection_history_depth[i] = vk::Image::null();
                }
                if self.reflection_history_depth_memory[i] != vk::DeviceMemory::null() {
                    self.device
                        .free_memory(self.reflection_history_depth_memory[i], None);
                    self.reflection_history_depth_memory[i] = vk::DeviceMemory::null();
                }
                self.reflection_history_layout_ready[i] = false;
            }
        }
        self.reflections_history_valid = false;
    }

    pub(super) fn create_reflection_history(&mut self) -> Result<(), RendererError> {
        for i in 0..MAX_FRAMES_IN_FLIGHT {
            let history_color_format = if self.hdr_target {
                self.hdr_format
            } else {
                self.swapchain_format
            };
            let (color, color_mem, color_view) = create_image_and_view(
                &self.instance,
                self.physical_device,
                &self.device,
                self.swapchain_extent,
                history_color_format,
                vk::SampleCountFlags::TYPE_1,
                vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                vk::ImageAspectFlags::COLOR,
            )?;
            let (depth, depth_mem, depth_view) = create_depth_resources(
                &self.instance,
                self.physical_device,
                &self.device,
                self.swapchain_extent,
                self.depth_format,
                vk::SampleCountFlags::TYPE_1,
                vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
            )?;
            self.reflection_history_color[i] = color;
            self.reflection_history_color_memory[i] = color_mem;
            self.reflection_history_color_view[i] = color_view;
            self.reflection_history_depth[i] = depth;
            self.reflection_history_depth_memory[i] = depth_mem;
            self.reflection_history_depth_view[i] = depth_view;
            self.reflection_history_layout_ready[i] = false;
        }
        let cmd = begin_single_time_commands(&self.device, self.command_pool)?;
        let mut barriers = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT * 2);
        for i in 0..MAX_FRAMES_IN_FLIGHT {
            barriers.push(
                vk::ImageMemoryBarrier::default()
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(self.reflection_history_color[i])
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .dst_access_mask(vk::AccessFlags::SHADER_READ),
            );
            barriers.push(
                vk::ImageMemoryBarrier::default()
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(self.reflection_history_depth[i])
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::DEPTH,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .dst_access_mask(vk::AccessFlags::SHADER_READ),
            );
            self.reflection_history_layout_ready[i] = true;
        }
        unsafe {
            self.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &barriers,
            );
        }
        end_single_time_commands(&self.device, self.command_pool, self.graphics_queue, cmd)?;
        Ok(())
    }
    pub(super) fn write_reflection_descriptors(&self) {
        if self.reflection_history_color_view[0] == vk::ImageView::null() {
            return;
        }
        write_reflection_descriptor_sets(
            &self.device,
            &self.reflection_descriptor_sets,
            self.skybox_cubemap.view,
            self.skybox_cubemap.sampler,
            &self.reflection_history_color_view,
            &self.reflection_history_depth_view,
            self.reflection_color_sampler,
            self.reflection_depth_sampler,
        );
    }

    pub(super) fn capture_reflection_history(
        &mut self,
        cmd: vk::CommandBuffer,
        frame: usize,
        image_index: u32,
    ) {
        if !self.reflections_enabled || !self.swapchain_transfer_src {
            return;
        }
        let extent = self.swapchain_extent;
        let color_src = if self.hdr_target {
            self.hdr_color_image[frame]
        } else {
            self.swapchain_images[image_index as usize]
        };
        let depth_src = if let Some(img) = self.ssr_depth_resolve_image[frame] {
            img
        } else {
            self.depth_image[frame]
        };
        let color_dst = self.reflection_history_color[frame];
        let depth_dst = self.reflection_history_depth[frame];
        let history_old = if self.reflection_history_layout_ready[frame] {
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        } else {
            vk::ImageLayout::UNDEFINED
        };

        let color_range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let depth_range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::DEPTH,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };

        let color_restored_layout = if self.hdr_target {
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
        } else {
            vk::ImageLayout::PRESENT_SRC_KHR
        };
        let barriers = [
            vk::ImageMemoryBarrier::default()
                .old_layout(color_restored_layout)
                .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(color_src)
                .subresource_range(color_range)
                .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ),
            vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(depth_src)
                .subresource_range(depth_range)
                .src_access_mask(vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ),
            vk::ImageMemoryBarrier::default()
                .old_layout(history_old)
                .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(color_dst)
                .subresource_range(color_range)
                .src_access_mask(vk::AccessFlags::SHADER_READ)
                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE),
            vk::ImageMemoryBarrier::default()
                .old_layout(history_old)
                .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(depth_dst)
                .subresource_range(depth_range)
                .src_access_mask(vk::AccessFlags::SHADER_READ)
                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE),
        ];
        unsafe {
            self.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                    | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS
                    | vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &barriers,
            );
            let color_copy = [vk::ImageCopy::default()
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
            self.device.cmd_copy_image(
                cmd,
                color_src,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                color_dst,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &color_copy,
            );
            let depth_copy = [vk::ImageCopy::default()
                .src_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::DEPTH,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .dst_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::DEPTH,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .extent(vk::Extent3D {
                    width: extent.width,
                    height: extent.height,
                    depth: 1,
                })];
            self.device.cmd_copy_image(
                cmd,
                depth_src,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                depth_dst,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &depth_copy,
            );
            let restore = [
                vk::ImageMemoryBarrier::default()
                    .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                    .new_layout(color_restored_layout)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(color_src)
                    .subresource_range(color_range)
                    .src_access_mask(vk::AccessFlags::TRANSFER_READ)
                    .dst_access_mask(vk::AccessFlags::MEMORY_READ),
                vk::ImageMemoryBarrier::default()
                    .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                    .new_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(depth_src)
                    .subresource_range(depth_range)
                    .src_access_mask(vk::AccessFlags::TRANSFER_READ)
                    .dst_access_mask(vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE),
                vk::ImageMemoryBarrier::default()
                    .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(color_dst)
                    .subresource_range(color_range)
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ),
                vk::ImageMemoryBarrier::default()
                    .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(depth_dst)
                    .subresource_range(depth_range)
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ),
            ];
            self.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::FRAGMENT_SHADER
                    | vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                    | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &restore,
            );
        }
        self.reflection_history_layout_ready[frame] = true;
        self.reflections_history_valid = true;
    }

    pub(super) fn destroy_hdr_target(&mut self) {
        unsafe {
            for i in 0..MAX_FRAMES_IN_FLIGHT {
                if self.hdr_color_view[i] != vk::ImageView::null() {
                    self.device.destroy_image_view(self.hdr_color_view[i], None);
                    self.hdr_color_view[i] = vk::ImageView::null();
                }
                if self.hdr_color_image[i] != vk::Image::null() {
                    self.device.destroy_image(self.hdr_color_image[i], None);
                    self.hdr_color_image[i] = vk::Image::null();
                }
                if self.hdr_color_memory[i] != vk::DeviceMemory::null() {
                    self.device.free_memory(self.hdr_color_memory[i], None);
                    self.hdr_color_memory[i] = vk::DeviceMemory::null();
                }
            }
        }
    }

    /// Copies the resolved HDR scene into the swapchain image and transitions
    /// the swapchain image from its tracked layout (`UNDEFINED` on first use,
    /// `PRESENT_SRC_KHR` after present) to `TRANSFER_DST_OPTIMAL` and back to
    /// `PRESENT_SRC_KHR` (B-101).
    pub(super) fn blit_hdr_to_swapchain(
        &mut self,
        cmd: vk::CommandBuffer,
        frame: usize,
        image_index: u32,
    ) {
        if !self.hdr_target {
            return;
        }
        let idx = image_index as usize;
        let hdr_img = self.hdr_color_image[frame];
        let dst = self.swapchain_images[idx];
        let dst_old_layout = self.swapchain_image_layouts[idx];
        let range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let barriers = [
            vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(hdr_img)
                .subresource_range(range)
                .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ),
            vk::ImageMemoryBarrier::default()
                .old_layout(dst_old_layout)
                .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(dst)
                .subresource_range(range)
                .src_access_mask(vk::AccessFlags::empty())
                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE),
        ];
        unsafe {
            self.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT | vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &barriers,
            );
            let blit = [vk::ImageBlit::default()
                .src_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .src_offsets([
                    vk::Offset3D { x: 0, y: 0, z: 0 },
                    vk::Offset3D {
                        x: self.swapchain_extent.width as i32,
                        y: self.swapchain_extent.height as i32,
                        z: 1,
                    },
                ])
                .dst_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .dst_offsets([
                    vk::Offset3D { x: 0, y: 0, z: 0 },
                    vk::Offset3D {
                        x: self.swapchain_extent.width as i32,
                        y: self.swapchain_extent.height as i32,
                        z: 1,
                    },
                ])];
            self.device.cmd_blit_image(
                cmd,
                hdr_img,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                dst,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &blit,
                vk::Filter::NEAREST,
            );
            let restore = [
                vk::ImageMemoryBarrier::default()
                    .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                    .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(hdr_img)
                    .subresource_range(range)
                    .src_access_mask(vk::AccessFlags::TRANSFER_READ)
                    .dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE),
                vk::ImageMemoryBarrier::default()
                    .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(dst)
                    .subresource_range(range)
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::empty()),
            ];
            self.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &restore,
            );
        }
        self.swapchain_image_layouts[idx] = vk::ImageLayout::PRESENT_SRC_KHR;
    }

    /// Blits the resolved HDR target into the headless RGBA8 sRGB/UNORM image and
    /// optionally copies the pixels into the persistent host-visible readback buffer.
    pub(super) fn blit_hdr_to_headless(
        &mut self,
        cmd: vk::CommandBuffer,
        frame: usize,
        copy_to_readback: bool,
    ) {
        let Some(ref mut hl) = self.headless_target else {
            return;
        };
        let hdr_img = self.hdr_color_image[frame];
        let dst = hl.color_image;
        let dst_old_layout = hl.color_layout;
        let range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        if self.hdr_target {
            let barriers = [
                vk::ImageMemoryBarrier::default()
                    .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(hdr_img)
                    .subresource_range(range)
                    .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_READ),
                vk::ImageMemoryBarrier::default()
                    .old_layout(dst_old_layout)
                    .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(dst)
                    .subresource_range(range)
                    .src_access_mask(vk::AccessFlags::empty())
                    .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE),
            ];
            unsafe {
                self.device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                        | vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &barriers,
                );
                let blit = [vk::ImageBlit::default()
                    .src_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .src_offsets([
                        vk::Offset3D { x: 0, y: 0, z: 0 },
                        vk::Offset3D {
                            x: self.swapchain_extent.width as i32,
                            y: self.swapchain_extent.height as i32,
                            z: 1,
                        },
                    ])
                    .dst_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .dst_offsets([
                        vk::Offset3D { x: 0, y: 0, z: 0 },
                        vk::Offset3D {
                            x: self.swapchain_extent.width as i32,
                            y: self.swapchain_extent.height as i32,
                            z: 1,
                        },
                    ])];
                self.device.cmd_blit_image(
                    cmd,
                    hdr_img,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    dst,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &blit,
                    vk::Filter::NEAREST,
                );
                let restore_hdr = [vk::ImageMemoryBarrier::default()
                    .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                    .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(hdr_img)
                    .subresource_range(range)
                    .src_access_mask(vk::AccessFlags::TRANSFER_READ)
                    .dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)];
                self.device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &restore_hdr,
                );
            }
            hl.color_layout = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
        }

        if copy_to_readback {
            let src_layout = if self.hdr_target {
                vk::ImageLayout::TRANSFER_DST_OPTIMAL
            } else {
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
            };
            let to_src = [vk::ImageMemoryBarrier::default()
                .old_layout(src_layout)
                .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(dst)
                .subresource_range(range)
                .src_access_mask(
                    vk::AccessFlags::TRANSFER_WRITE | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                )
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ)];
            let region = [vk::BufferImageCopy::default()
                .buffer_offset(0)
                .buffer_row_length(0)
                .buffer_image_height(0)
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
                .image_extent(vk::Extent3D {
                    width: self.swapchain_extent.width,
                    height: self.swapchain_extent.height,
                    depth: 1,
                })];
            unsafe {
                self.device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TRANSFER
                        | vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &to_src,
                );
                self.device.cmd_copy_image_to_buffer(
                    cmd,
                    dst,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    hl.readback_buffer,
                    &region,
                );
            }
            hl.color_layout = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
        }
    }
}
