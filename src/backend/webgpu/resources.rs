// Copyright (C) 2016-2026 Chris Liebert
//! GPU uniform structs, mesh/instance buffers, and dynamic per-draw ring for WebGPU (`B-162`).

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3, Vec4};

use crate::common::{AlphaMode, Mesh, VertexPbr, generate_pbr_vertices};
#[cfg(not(target_arch = "wasm32"))]
use crate::renderer::{RendererError, ResolvedMaterial};
#[cfg(target_arch = "wasm32")]
use crate::renderer_wasm::{RendererError, ResolvedMaterial};

use crate::backend::webgpu::lighting::{MAX_SHADOW_CASCADES, WebGpuLocalShadowUniforms};

/// Maximum directional lights matching `shaders/wgsl/vulkan.frag.wgsl`.
pub const MAX_WEBGPU_DIRECTIONAL_LIGHTS: usize = 4;

/// One directional light entry in [`WebGpuFrameUniforms`] (32 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct WebGpuDirectionalLightUniforms {
    /// `xyz` = normalized direction toward light, `w` = cast_shadows (0/1).
    pub direction: [f32; 4],
    /// `rgb` = linear color, `w` = intensity (0 disables slot).
    pub color: [f32; 4],
}

/// Core frame uniform block matching `FrameUniforms` in `shaders/wgsl/vulkan.{vert,frag}.wgsl`
/// (8448 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable)]
pub struct WebGpuFrameUniforms {
    pub projection: [[f32; 4]; 4],
    pub view: [[f32; 4]; 4],
    pub light_space_matrix: [[f32; 4]; 4],
    pub light_pos: [f32; 4],
    pub camera_pos: [f32; 4],
    /// `x` = reflections enabled, `y` = skybox enabled, `z` = cubemap skybox, `w` = SSR history valid.
    pub reflection_params: [f32; 4],
    /// `xy` = viewport size, `zw` = inverse viewport size.
    pub viewport: [f32; 4],
    pub inv_view_proj: [[f32; 4]; 4],
    /// `x` = local lights enabled, `y` = active light count, `z` = ACES tonemap enabled, `w` = IBL mip count.
    pub light_params: [f32; 4],
    /// Light-space matrix per directional shadow cascade (cascade 0 matches `light_space_matrix`).
    pub cascade_light_space: [[[f32; 4]; 4]; MAX_SHADOW_CASCADES],
    /// `xyz` = cascade split end distances, `w` = active cascade count.
    pub cascade_splits: [f32; 4],
    /// `xyz` = reflection probe position, `w` = radius (0 disables probe blending).
    pub probe_position: [f32; 4],
    /// Per-local-light shadow metadata and face matrices.
    pub local_shadows: [WebGpuLocalShadowUniforms; crate::backend::webgpu::lighting::MAX_LOCAL_SHADOW_LIGHTS],
    /// `x` = active directional light count, `y` = primary shadow index, `zw` = reserved.
    pub dir_light_params: [f32; 4],
    pub dir_lights: [WebGpuDirectionalLightUniforms; MAX_WEBGPU_DIRECTIONAL_LIGHTS],
    /// `xyz` = active probe proxy AABB min, `w` = PCC enabled (0/1).
    pub probe_box_min: [f32; 4],
    /// `xyz` = active probe proxy AABB max, `w` = reserved.
    pub probe_box_max: [f32; 4],
    /// Forward3D params: `x` = near, `y` = far, `z` = Z_SLICES (0 disables), `w` = Z_SLICES/ln(far/near).
    pub cluster_params: [f32; 4],
    /// Decal params: `x` = active count, `y` = max per cluster, `z` = enabled (0/1), `w` = reserved.
    pub decal_params: [f32; 4],
}

impl Default for WebGpuFrameUniforms {
    fn default() -> Self {
        Self::zeroed()
    }
}

/// Per-draw uniform block replacing Vulkan push constants in `shaders/wgsl/vulkan.{vert,frag}.wgsl`
/// (128 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct WebGpuDrawUniforms {
    pub model: [[f32; 4]; 4],
    pub normal_col0: [f32; 4],
    pub normal_col1: [f32; 4],
    pub normal_col2: [f32; 4],
    /// `rgb` = linear diffuse fallback color, `a` = hasCustomAlbedoTexture (0/1).
    pub material_diffuse: [f32; 4],
}

impl WebGpuDrawUniforms {
    /// Construct from a world transform, 3-column normal matrix, and diffuse/flag vector.
    #[inline]
    #[must_use]
    pub fn from_parts(model: Mat4, normal_cols: [[f32; 4]; 3], material_diffuse: [f32; 4]) -> Self {
        Self {
            model: model.to_cols_array_2d(),
            normal_col0: normal_cols[0],
            normal_col1: normal_cols[1],
            normal_col2: normal_cols[2],
            material_diffuse,
        }
    }
}

/// Material uniform block matching `MaterialUniforms` in `shaders/wgsl/vulkan.frag.wgsl`
/// and `renderer::types::MaterialUniforms` (144 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable)]
pub struct WebGpuMaterialUniforms {
    /// `x` = metallicFactor, `y` = roughnessFactor, `z` = opacity, `w` = alphaCutoff (< 0 disables).
    pub pbr_params: [f32; 4],
    /// `xy` = uvScale, `zw` = uvOffset.
    pub uv_transform: [f32; 4],
    /// `x` = hasAlbedo, `y` = hasNormal, `z` = hasRoughness, `w` = hasMetallic.
    pub map_flags: [f32; 4],
    /// `x` = parallaxEnabled, `y` = parallaxScale, `z` = hasHeight, `w` = hasEmissive.
    pub parallax_params: [f32; 4],
    /// `rgb` = linear emissiveFactor, `w` = unlit (0/1).
    pub emissive_params: [f32; 4],
    /// `x` = hasAo, `y` = aoStrength, `zw` = reserved.
    pub ao_params: [f32; 4],
    /// `x` = clearcoatFactor, `y` = clearcoatRoughness, `z` = hasClearcoatNormal, `w` = reserved.
    pub clearcoat_params: [f32; 4],
    /// `rgb` = sheenColor, `w` = sheenRoughness.
    pub sheen_params: [f32; 4],
    /// `x` = transmissionFactor, `y` = ior (default 1.5), `zw` = reserved.
    pub transmission_params: [f32; 4],
}

impl Default for WebGpuMaterialUniforms {
    fn default() -> Self {
        Self {
            pbr_params: [0.0, 0.85, 1.0, -1.0],
            uv_transform: [1.0, 1.0, 0.0, 0.0],
            map_flags: [0.0, 0.0, 0.0, 0.0],
            parallax_params: [0.0, crate::common::DEFAULT_PARALLAX_SCALE, 0.0, 0.0],
            emissive_params: [0.0, 0.0, 0.0, 0.0],
            ao_params: [0.0, 1.0, 0.0, 0.0],
            clearcoat_params: [0.0, 0.0, 0.0, 0.0],
            sheen_params: [0.0, 0.0, 0.0, 0.0],
            transmission_params: [0.0, crate::common::DEFAULT_IOR, 0.0, 0.0],
        }
    }
}

impl WebGpuMaterialUniforms {
    /// Convert a [`ResolvedMaterial`] into its 144-byte GPU uniform payload.
    #[must_use]
    pub(crate) fn from_resolved(mat: &ResolvedMaterial) -> Self {
        let alpha_cutoff = match mat.alpha_mode {
            AlphaMode::Mask(c) => c,
            AlphaMode::Opaque | AlphaMode::Blend => -1.0,
        };
        let has_height = mat.height_slot.is_some();
        Self {
            pbr_params: [
                mat.metallic_factor.clamp(0.0, 1.0),
                mat.roughness_factor.clamp(0.04, 1.0),
                mat.opacity.clamp(0.0, 1.0),
                alpha_cutoff,
            ],
            uv_transform: [
                mat.uv_scale[0],
                mat.uv_scale[1],
                mat.uv_offset[0],
                mat.uv_offset[1],
            ],
            map_flags: [
                if mat.albedo_slot.is_some() { 1.0 } else { 0.0 },
                if mat.normal_slot.is_some() { 1.0 } else { 0.0 },
                if mat.roughness_slot.is_some() {
                    1.0
                } else {
                    0.0
                },
                if mat.metallic_slot.is_some() {
                    1.0
                } else {
                    0.0
                },
            ],
            parallax_params: [
                if mat.parallax_enabled && has_height {
                    1.0
                } else {
                    0.0
                },
                crate::common::DEFAULT_PARALLAX_SCALE,
                if has_height { 1.0 } else { 0.0 },
                if mat.emissive_slot.is_some() {
                    1.0
                } else {
                    0.0
                },
            ],
            emissive_params: [
                mat.emissive_factor[0].max(0.0),
                mat.emissive_factor[1].max(0.0),
                mat.emissive_factor[2].max(0.0),
                if mat.unlit { 1.0 } else { 0.0 },
            ],
            ao_params: [if mat.ao_slot.is_some() { 1.0 } else { 0.0 }, 1.0, 0.0, 0.0],
            clearcoat_params: [
                mat.clearcoat_factor.clamp(0.0, 1.0),
                mat.clearcoat_roughness.clamp(0.0, 1.0),
                if mat.clearcoat_normal_slot.is_some() {
                    1.0
                } else {
                    0.0
                },
                0.0,
            ],
            sheen_params: [
                mat.sheen_color[0].max(0.0),
                mat.sheen_color[1].max(0.0),
                mat.sheen_color[2].max(0.0),
                mat.sheen_roughness.clamp(0.0, 1.0),
            ],
            transmission_params: [
                mat.transmission_factor.clamp(0.0, 1.0),
                if mat.ior.is_finite() && mat.ior > 0.0 {
                    mat.ior.clamp(1.0, 3.0)
                } else {
                    crate::common::DEFAULT_IOR
                },
                0.0,
                0.0,
            ],
        }
    }
}

/// WebGPU clip-space conversion matrix for OpenGL RH projection (`+Y` up, Z `[-1,1] -> [0,1]`).
#[inline]
#[must_use]
pub fn webgpu_clip_matrix() -> Mat4 {
    Mat4::from_cols(
        Vec4::X,
        Vec4::Y,
        Vec4::new(0.0, 0.0, 0.5, 0.0),
        Vec4::new(0.0, 0.0, 0.5, 1.0),
    )
}

/// Extract world-space camera position from a column-major view matrix.
#[inline]
#[must_use]
pub fn extract_camera_pos(view: &[[f32; 4]; 4]) -> [f32; 4] {
    let m = Mat4::from_cols_array_2d(view);
    if m.determinant().abs() > 1e-12 {
        let p = m.inverse().w_axis;
        [p.x, p.y, p.z, 1.0]
    } else {
        [0.0, 0.0, 0.0, 1.0]
    }
}

/// Build the per-frame [`WebGpuFrameUniforms`] payload.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn build_frame_uniforms(
    projection: [[f32; 4]; 4],
    view: [[f32; 4]; 4],
    light_space_matrix: [[f32; 4]; 4],
    light_pos: Vec3,
    width: u32,
    height: u32,
    reflections_enabled: bool,
    skybox_enabled: bool,
    has_cubemap: bool,
    cubemap_mip_count: u32,
    tonemap_enabled: bool,
) -> WebGpuFrameUniforms {
    let w = width.max(1) as f32;
    let h = height.max(1) as f32;
    let vp = webgpu_clip_matrix() * Mat4::from_cols_array_2d(&projection) * Mat4::from_cols_array_2d(&view);
    let inv_view_proj = if vp.determinant().abs() > 1e-12 {
        vp.inverse().to_cols_array_2d()
    } else {
        Mat4::IDENTITY.to_cols_array_2d()
    };
    let sun_dir = if light_pos.length_squared() > 1e-12 {
        light_pos.normalize()
    } else {
        Vec3::new(30.0, 60.0, 20.0).normalize()
    };
    let mut dir_lights = [WebGpuDirectionalLightUniforms::default(); MAX_WEBGPU_DIRECTIONAL_LIGHTS];
    dir_lights[0] = WebGpuDirectionalLightUniforms {
        direction: [sun_dir.x, sun_dir.y, sun_dir.z, 1.0],
        color: [2.45, 2.38, 2.25, 1.0],
    };

    WebGpuFrameUniforms {
        projection,
        view,
        light_space_matrix,
        light_pos: [light_pos.x, light_pos.y, light_pos.z, 1.0],
        camera_pos: extract_camera_pos(&view),
        reflection_params: [
            if reflections_enabled { 1.0 } else { 0.0 },
            if skybox_enabled { 1.0 } else { 0.0 },
            if has_cubemap { 1.0 } else { 0.0 },
            0.0,
        ],
        viewport: [w, h, 1.0 / w, 1.0 / h],
        inv_view_proj,
        light_params: [
            0.0,
            0.0,
            if tonemap_enabled { 1.0 } else { 0.0 },
            if has_cubemap {
                cubemap_mip_count as f32
            } else {
                0.0
            },
        ],
        cascade_light_space: [Mat4::IDENTITY.to_cols_array_2d(); MAX_SHADOW_CASCADES],
        cascade_splits: [120.0, 120.0, 120.0, 1.0],
        probe_position: [0.0; 4],
        local_shadows: [WebGpuLocalShadowUniforms::default();
            crate::backend::webgpu::lighting::MAX_LOCAL_SHADOW_LIGHTS],
        dir_light_params: [1.0, 0.0, 0.0, 0.0],
        dir_lights,
        probe_box_min: [0.0; 4],
        probe_box_max: [0.0; 4],
        cluster_params: [0.1, 1000.0, 0.0, 0.0],
        decal_params: [0.0; 4],
    }
}

/// Align `size` up to `alignment` (which must be a power of two).
#[inline]
#[must_use]
pub const fn align_up(size: usize, alignment: usize) -> usize {
    if alignment == 0 {
        return size;
    }
    let mask = alignment - 1;
    (size + mask) & !mask
}

/// Helper to create a tightly initialized GPU buffer with exact byte size.
pub fn create_buffer_init(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    contents: &[u8],
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    let min_size = contents.len().max(16) as u64;
    let aligned_size = (min_size + 3) & !3;
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: aligned_size,
        usage: usage | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    if !contents.is_empty() {
        if contents.len().is_multiple_of(4) {
            queue.write_buffer(&buffer, 0, contents);
        } else {
            let mut padded = Vec::with_capacity(aligned_size as usize);
            padded.extend_from_slice(contents);
            padded.resize(aligned_size as usize, 0);
            queue.write_buffer(&buffer, 0, &padded);
        }
    }
    buffer
}

/// Transform an axis-aligned bounding box by `mat` and return the tight enclosing world AABB.
#[inline]
#[must_use]
fn transform_aabb(min: Vec3, max: Vec3, mat: Mat4) -> (Vec3, Vec3) {
    let corners = [
        Vec3::new(min.x, min.y, min.z),
        Vec3::new(max.x, min.y, min.z),
        Vec3::new(min.x, max.y, min.z),
        Vec3::new(max.x, max.y, min.z),
        Vec3::new(min.x, min.y, max.z),
        Vec3::new(max.x, min.y, max.z),
        Vec3::new(min.x, max.y, max.z),
        Vec3::new(max.x, max.y, max.z),
    ];
    let mut out_min = Vec3::splat(f32::INFINITY);
    let mut out_max = Vec3::splat(f32::NEG_INFINITY);
    for c in corners {
        let p = mat.transform_point3(c);
        out_min = out_min.min(p);
        out_max = out_max.max(p);
    }
    (out_min, out_max)
}

/// GPU resources backing one mesh slot in [`super::WebGpuBackend`].
pub struct WebGpuMeshSlot {
    pub vertex_buffer: wgpu::Buffer,
    pub index_buffer: wgpu::Buffer,
    pub index_count: u32,
    pub vertex_count: u32,
    pub instance_buffer: wgpu::Buffer,
    instance_capacity: usize,
    pub instance_count: u32,
    pub model: Mat4,
    pub normal_cols: [[f32; 4]; 3],
    pub local_aabb_min: Vec3,
    pub local_aabb_max: Vec3,
    instance_bounds: Option<(Vec3, Vec3)>,
    pub alive: bool,
}

impl WebGpuMeshSlot {
    /// Upload a CPU [`Mesh`] (converting `Vertex8f32` to `VertexPbr` with tangents).
    pub fn upload(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mesh: &Mesh,
        model: Mat4,
        normal_cols: [[f32; 4]; 3],
    ) -> Result<Self, RendererError> {
        let indices: Vec<u32> = if mesh.indices.is_empty() {
            (0..mesh.vertices.len() as u32).collect()
        } else {
            mesh.indices.clone()
        };
        if let Some(&bad) = indices.iter().find(|&&i| (i as usize) >= mesh.vertices.len()) {
            return Err(RendererError::VulkanError(format!(
                "mesh '{}' has out-of-bounds vertex index {bad} (vertices: {})",
                mesh.name,
                mesh.vertices.len()
            )));
        }

        let pbr_verts: Vec<VertexPbr> = generate_pbr_vertices(&mesh.vertices, &indices);
        let (local_aabb_min, local_aabb_max) = if mesh.vertices.is_empty() {
            (Vec3::ZERO, Vec3::ZERO)
        } else {
            let mut bmin = Vec3::splat(f32::INFINITY);
            let mut bmax = Vec3::splat(f32::NEG_INFINITY);
            for v in &mesh.vertices {
                let p = Vec3::from_array(v.position);
                bmin = bmin.min(p);
                bmax = bmax.max(p);
            }
            (bmin, bmax)
        };
        let vertex_buffer = create_buffer_init(
            device,
            queue,
            "quick3d-webgpu-vb",
            bytemuck::cast_slice(&pbr_verts),
            wgpu::BufferUsages::VERTEX,
        );
        let index_buffer = create_buffer_init(
            device,
            queue,
            "quick3d-webgpu-ib",
            bytemuck::cast_slice(&indices),
            wgpu::BufferUsages::INDEX,
        );
        let identity = Mat4::IDENTITY.to_cols_array_2d();
        let instance_buffer = create_buffer_init(
            device,
            queue,
            "quick3d-webgpu-inst",
            bytemuck::cast_slice(&[identity]),
            wgpu::BufferUsages::VERTEX,
        );

        Ok(Self {
            vertex_buffer,
            index_buffer,
            index_count: indices.len() as u32,
            vertex_count: pbr_verts.len() as u32,
            instance_buffer,
            instance_capacity: 1,
            instance_count: 1,
            model,
            normal_cols,
            local_aabb_min,
            local_aabb_max,
            instance_bounds: None,
            alive: true,
        })
    }

    /// Compute the world-space `(aabb_min, aabb_max, sphere_center, sphere_radius)` enclosing
    /// this mesh (expanded across all instance transforms when instanced).
    #[inline]
    #[must_use]
    pub fn world_bounds(&self) -> (Vec3, Vec3, Vec3, f32) {
        let (base_min, base_max) = self
            .instance_bounds
            .unwrap_or((self.local_aabb_min, self.local_aabb_max));
        let (world_min, world_max) = transform_aabb(base_min, base_max, self.model);
        let center = 0.5 * (world_min + world_max);
        let radius = (world_max - center).length();
        (world_min, world_max, center, radius)
    }

    /// Replace per-instance model transforms (`&[]` resets to single identity instance).
    pub fn set_instances(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        transforms: &[Mat4],
    ) {
        if transforms.is_empty() {
            let identity = Mat4::IDENTITY.to_cols_array_2d();
            if self.instance_capacity >= 1 {
                queue.write_buffer(&self.instance_buffer, 0, bytemuck::cast_slice(&[identity]));
            } else {
                self.instance_buffer = create_buffer_init(
                    device,
                    queue,
                    "quick3d-webgpu-inst",
                    bytemuck::cast_slice(&[identity]),
                    wgpu::BufferUsages::VERTEX,
                );
                self.instance_capacity = 1;
            }
            self.instance_count = 1;
            self.instance_bounds = None;
            return;
        }
        let mut union_min = Vec3::splat(f32::INFINITY);
        let mut union_max = Vec3::splat(f32::NEG_INFINITY);
        for m in transforms {
            let (imin, imax) = transform_aabb(self.local_aabb_min, self.local_aabb_max, *m);
            union_min = union_min.min(imin);
            union_max = union_max.max(imax);
        }
        let mats: Vec<[[f32; 4]; 4]> = transforms.iter().map(|m| m.to_cols_array_2d()).collect();
        if mats.len() <= self.instance_capacity {
            queue.write_buffer(&self.instance_buffer, 0, bytemuck::cast_slice(&mats));
        } else {
            self.instance_buffer = create_buffer_init(
                device,
                queue,
                "quick3d-webgpu-inst",
                bytemuck::cast_slice(&mats),
                wgpu::BufferUsages::VERTEX,
            );
            self.instance_capacity = mats.len();
        }
        self.instance_count = mats.len() as u32;
        self.instance_bounds = Some((union_min, union_max));
    }
}

/// CPU-cached material record plus its GPU uniform buffer and lazily rebuilt bind group.
pub struct WebGpuMaterialSlot {
    pub uniform_buffer: wgpu::Buffer,
    pub(crate) resolved: ResolvedMaterial,
    pub bind_group: Option<wgpu::BindGroup>,
}

/// Dynamic-offset uniform ring holding per-draw [`WebGpuDrawUniforms`] blocks.
pub struct DrawUniformRing {
    pub buffer: wgpu::Buffer,
    pub stride: usize,
    pub capacity: usize,
}

impl DrawUniformRing {
    /// Allocate a ring aligned to `min_uniform_buffer_offset_alignment`.
    #[must_use]
    pub fn new(device: &wgpu::Device, min_alignment: u32, initial_capacity: usize) -> Self {
        let align = (min_alignment as usize).max(256);
        let stride = align_up(std::mem::size_of::<WebGpuDrawUniforms>(), align);
        let capacity = initial_capacity.max(16);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("quick3d-webgpu-draw-ring"),
            size: (stride * capacity) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            buffer,
            stride,
            capacity,
        }
    }

    /// Ensure the ring can hold at least `needed` draws; returns `true` if reallocated.
    pub fn ensure_capacity(&mut self, device: &wgpu::Device, needed: usize) -> bool {
        if needed <= self.capacity {
            return false;
        }
        let mut new_cap = self.capacity.max(16);
        while new_cap < needed {
            new_cap *= 2;
        }
        self.buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("quick3d-webgpu-draw-ring"),
            size: (self.stride * new_cap) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.capacity = new_cap;
        true
    }

    /// Write a contiguous slice of draw blocks into the ring buffer.
    pub fn upload(&self, queue: &wgpu::Queue, draws: &[WebGpuDrawUniforms]) {
        if draws.is_empty() {
            return;
        }
        let mut staging = vec![0u8; draws.len() * self.stride];
        let block_size = std::mem::size_of::<WebGpuDrawUniforms>();
        for (i, d) in draws.iter().enumerate() {
            let offset = i * self.stride;
            staging[offset..offset + block_size].copy_from_slice(bytemuck::bytes_of(d));
        }
        queue.write_buffer(&self.buffer, 0, &staging);
    }

    /// Dynamic byte offset for draw index `i`.
    #[inline]
    #[must_use]
    pub fn offset_of(&self, i: usize) -> u32 {
        (i * self.stride) as u32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_webgpu_uniform_sizes_and_alignment() {
        assert_eq!(std::mem::size_of::<WebGpuDirectionalLightUniforms>(), 32);
        assert_eq!(std::mem::size_of::<WebGpuFrameUniforms>(), 8448);
        assert_eq!(std::mem::size_of::<WebGpuDrawUniforms>(), 128);
        assert_eq!(std::mem::size_of::<WebGpuMaterialUniforms>(), 144);
        assert_eq!(std::mem::size_of::<VertexPbr>(), 48);
        assert_eq!(std::mem::size_of::<WebGpuFrameUniforms>() % 16, 0);
        assert_eq!(std::mem::size_of::<WebGpuDrawUniforms>() % 16, 0);
        assert_eq!(std::mem::size_of::<WebGpuMaterialUniforms>() % 16, 0);
    }

    #[test]
    fn test_webgpu_clip_matrix_preserves_y_up_and_remaps_z() {
        let clip = webgpu_clip_matrix();
        let near = clip * Vec4::new(0.0, 1.0, -1.0, 1.0);
        let far = clip * Vec4::new(0.0, -1.0, 1.0, 1.0);
        assert!((near.y - 1.0).abs() < 1e-6);
        assert!((far.y + 1.0).abs() < 1e-6);
        assert!(near.z.abs() < 1e-6);
        assert!((far.z - 1.0).abs() < 1e-6);
    }
}
