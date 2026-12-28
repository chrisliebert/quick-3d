// Copyright(C) 2016-2026 Chris Liebert
// Vulkan-only GPU buffer, material, texture, cubemap, and deferred-retirement resource handles.

use ash::vk;

use crate::renderer::types::MAX_FRAMES_IN_FLIGHT;

pub(crate) struct GpuMeshBuffer {
    pub(crate) vertex_buffer: vk::Buffer,
    pub(crate) vertex_memory: vk::DeviceMemory,
    pub(crate) index_buffer: vk::Buffer,
    pub(crate) index_memory: vk::DeviceMemory,
}

pub(crate) struct GpuInstanceBuffer {
    pub(crate) buffer: vk::Buffer,
    pub(crate) memory: vk::DeviceMemory,
    pub(crate) count: u32,
}

pub(crate) struct RetiredBuffer {
    pub(crate) buffer: vk::Buffer,
    pub(crate) memory: vk::DeviceMemory,
}

pub(crate) struct RetiredTexture {
    pub(crate) image: vk::Image,
    pub(crate) memory: vk::DeviceMemory,
    pub(crate) view: vk::ImageView,
    pub(crate) descriptor_sets: [vk::DescriptorSet; MAX_FRAMES_IN_FLIGHT],
}

pub(crate) struct RetiredMaterial {
    pub(crate) ubo_buffer: vk::Buffer,
    pub(crate) ubo_memory: vk::DeviceMemory,
    pub(crate) descriptor_sets: [vk::DescriptorSet; MAX_FRAMES_IN_FLIGHT],
}

pub(crate) struct VulkanMaterial {
    pub(crate) ubo_buffer: vk::Buffer,
    pub(crate) ubo_memory: vk::DeviceMemory,
    pub(crate) descriptor_sets: [vk::DescriptorSet; MAX_FRAMES_IN_FLIGHT],
    /// `[albedo, normal, roughness, metallic, height, emissive, ao, clearcoat_normal]` views for sampler refresh.
    pub(crate) views: [vk::ImageView; 8],
}

#[derive(Clone)]
pub(crate) struct VulkanTexture {
    pub(crate) image: vk::Image,
    pub(crate) memory: vk::DeviceMemory,
    pub(crate) view: vk::ImageView,
    pub(crate) descriptor_sets: [vk::DescriptorSet; MAX_FRAMES_IN_FLIGHT],
}

#[derive(Clone)]
pub(crate) struct VulkanCubemap {
    pub(crate) image: vk::Image,
    pub(crate) memory: vk::DeviceMemory,
    pub(crate) view: vk::ImageView,
    pub(crate) sampler: vk::Sampler,
    pub(crate) descriptor_sets: [vk::DescriptorSet; MAX_FRAMES_IN_FLIGHT],
    /// Mip levels present in `image` (base + prefiltered IBL chain, B-090).
    pub(crate) mip_levels: u32,
}
