// Copyright (C) 2016-2026 Chris Liebert
// Pure CPU helpers for GPU frustum culling and multi-draw indirect command packing (B-143).

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3, Vec4};

/// Compute shader workgroup size used by `shaders/gpu_frustum_cull.comp`.
pub const GPU_CULL_WORKGROUP_SIZE: u32 = 64;

/// Vulkan-compatible `VkDrawIndexedIndirectCommand` (20 bytes, `#[repr(C)]`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct DrawIndexedIndirectCommand {
    pub index_count: u32,
    pub instance_count: u32,
    pub first_index: u32,
    pub vertex_offset: i32,
    pub first_instance: u32,
}

/// Per-object input record consumed by `shaders/gpu_frustum_cull.comp` (80 bytes, std430-aligned).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuCullObject {
    /// `xyz` = world-space bounding sphere center, `w` = world-space radius.
    pub sphere_center_radius: [f32; 4],
    /// `xyz` = world-space AABB min, `w` = unused.
    pub aabb_min: [f32; 4],
    /// `xyz` = world-space AABB max, `w` = unused.
    pub aabb_max: [f32; 4],
    /// Draw command template emitted when the object survives culling.
    pub draw_cmd: DrawIndexedIndirectCommand,
    /// Index into the per-batch atomic draw count buffer.
    pub batch_id: u32,
    /// Base command slot offset for this object's batch in the compacted command buffer.
    pub batch_offset: u32,
    /// Bit 0 = skip frustum cull (always visible). Reserved bits must be 0.
    pub flags: u32,
}

/// Uniform block uploaded to `shaders/gpu_frustum_cull.comp` (192 bytes, std140-aligned).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuCullUniforms {
    /// Vulkan clip-space view-projection (`vulkan_clip_matrix() * proj * view`),
    /// used for Hi-Z occlusion reprojection (previous frame VP when Hi-Z is active).
    pub view_proj: [[f32; 4]; 4],
    /// Six normalized inward-facing frustum planes `(nx, ny, nz, d)` where `dot(n, p) + d >= 0` is inside.
    pub frustum_planes: [[f32; 4]; 6],
    /// `xy` = Hi-Z base dimensions, `z` = Hi-Z mip count, `w` = Hi-Z enabled (`1.0`/`0.0`).
    pub hiz_params: [f32; 4],
    /// `x` = object count, `y` = max output draw commands, `z` = compact mode (`1` = atomic compact, `0` = in-place mask), `w` = flags.
    pub object_params: [u32; 4],
}

/// Flag on [`GpuCullObject::flags`] indicating that the object should bypass frustum/occlusion culling.
pub const GPU_CULL_FLAG_FORCE_VISIBLE: u32 = 1 << 0;

/// Packs a [`DrawIndexedIndirectCommand`] matching `VkDrawIndexedIndirectCommand`.
#[inline]
#[must_use]
pub const fn pack_indirect_command(
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    vertex_offset: i32,
    first_instance: u32,
) -> DrawIndexedIndirectCommand {
    DrawIndexedIndirectCommand {
        index_count,
        instance_count,
        first_index,
        vertex_offset,
        first_instance,
    }
}

/// Returns `true` when an indirect command represents at least one drawn instance.
#[inline]
#[must_use]
pub const fn validate_indirect_command(cmd: &DrawIndexedIndirectCommand) -> bool {
    cmd.index_count > 0 && cmd.instance_count > 0
}

/// Normalizes a plane `(nx, ny, nz, d)` so `|(nx, ny, nz)| == 1`.
#[inline]
fn normalize_plane(p: Vec4) -> [f32; 4] {
    let n = p.truncate();
    let len = n.length();
    if len > 1e-8 && len.is_finite() {
        [p.x / len, p.y / len, p.z / len, p.w / len]
    } else {
        [0.0, 0.0, 0.0, 1.0]
    }
}

/// Extracts six normalized inward-facing frustum planes from an OpenGL-style `[-1, 1]`
/// clip-space view-projection matrix (`proj * view`) using the Gribb-Hartmann method.
///
/// Order: `[left, right, bottom, top, near, far]`.
#[must_use]
pub fn extract_frustum_planes_gl(view_proj_gl: &Mat4) -> [[f32; 4]; 6] {
    let r0 = view_proj_gl.row(0);
    let r1 = view_proj_gl.row(1);
    let r2 = view_proj_gl.row(2);
    let r3 = view_proj_gl.row(3);
    [
        normalize_plane(r3 + r0), // left
        normalize_plane(r3 - r0), // right
        normalize_plane(r3 + r1), // bottom
        normalize_plane(r3 - r1), // top
        normalize_plane(r3 + r2), // near (OpenGL z >= -w)
        normalize_plane(r3 - r2), // far  (OpenGL z <=  w)
    ]
}

/// Computes a conservative world-space AABB enclosing a sphere.
#[inline]
#[must_use]
pub fn compute_world_aabb_from_sphere(center: Vec3, radius: f32) -> (Vec3, Vec3) {
    let r = radius.max(0.0);
    let ext = Vec3::splat(r);
    (center - ext, center + ext)
}

/// Transforms a local bounding sphere into world space and returns
/// `(world_aabb_min, world_aabb_max, world_center, world_radius)`.
#[must_use]
pub fn compute_world_aabb_from_local_sphere(
    model: &Mat4,
    local_center: Vec3,
    local_radius: f32,
) -> (Vec3, Vec3, Vec3, f32) {
    let world_center = model.transform_point3(local_center);
    let sx = model.x_axis.truncate().length();
    let sy = model.y_axis.truncate().length();
    let sz = model.z_axis.truncate().length();
    let max_scale = sx.max(sy).max(sz);
    let world_radius = local_radius.max(0.0) * max_scale;
    let (aabb_min, aabb_max) = compute_world_aabb_from_sphere(world_center, world_radius);
    (aabb_min, aabb_max, world_center, world_radius)
}

/// Returns `true` if a sphere intersects or lies inside all six frustum planes.
#[inline]
#[must_use]
pub fn sphere_in_frustum_planes(planes: &[[f32; 4]; 6], center: Vec3, radius: f32) -> bool {
    let r = radius.max(0.0);
    for p in planes {
        let dist = p[0] * center.x + p[1] * center.y + p[2] * center.z + p[3];
        if dist < -r {
            return false;
        }
    }
    true
}

/// Returns `true` if an axis-aligned bounding box intersects or lies inside all six frustum planes.
#[inline]
#[must_use]
pub fn aabb_in_frustum_planes(planes: &[[f32; 4]; 6], aabb_min: Vec3, aabb_max: Vec3) -> bool {
    for p in planes {
        let px = if p[0] >= 0.0 { aabb_max.x } else { aabb_min.x };
        let py = if p[1] >= 0.0 { aabb_max.y } else { aabb_min.y };
        let pz = if p[2] >= 0.0 { aabb_max.z } else { aabb_min.z };
        if p[0] * px + p[1] * py + p[2] * pz + p[3] < 0.0 {
            return false;
        }
    }
    true
}

/// Evaluates whether a [`GpuCullObject`] survives frustum culling.
#[inline]
#[must_use]
pub fn cull_object_frustum(obj: &GpuCullObject, planes: &[[f32; 4]; 6]) -> bool {
    if (obj.flags & GPU_CULL_FLAG_FORCE_VISIBLE) != 0 {
        return true;
    }
    let center = Vec3::new(
        obj.sphere_center_radius[0],
        obj.sphere_center_radius[1],
        obj.sphere_center_radius[2],
    );
    let radius = obj.sphere_center_radius[3];
    if radius > 0.0 && !sphere_in_frustum_planes(planes, center, radius) {
        return false;
    }
    let aabb_min = Vec3::new(obj.aabb_min[0], obj.aabb_min[1], obj.aabb_min[2]);
    let aabb_max = Vec3::new(obj.aabb_max[0], obj.aabb_max[1], obj.aabb_max[2]);
    aabb_in_frustum_planes(planes, aabb_min, aabb_max)
}

/// CPU reference implementation matching `shaders/gpu_frustum_cull.comp` compact mode:
/// returns only visible [`DrawIndexedIndirectCommand`] entries.
#[must_use]
pub fn build_indirect_draw_commands(
    objects: &[GpuCullObject],
    planes: &[[f32; 4]; 6],
) -> Vec<DrawIndexedIndirectCommand> {
    objects
        .iter()
        .filter(|obj| validate_indirect_command(&obj.draw_cmd) && cull_object_frustum(obj, planes))
        .map(|obj| obj.draw_cmd)
        .collect()
}

/// CPU reference implementation matching `shaders/gpu_frustum_cull.comp` in-place mode:
/// preserves slot indices and zeroes `instance_count` for culled objects.
#[must_use]
pub fn build_indirect_draw_commands_inplace(
    objects: &[GpuCullObject],
    planes: &[[f32; 4]; 6],
) -> Vec<DrawIndexedIndirectCommand> {
    objects
        .iter()
        .map(|obj| {
            let mut cmd = obj.draw_cmd;
            if !cull_object_frustum(obj, planes) {
                cmd.instance_count = 0;
            }
            cmd
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Hierarchical-Z (Hi-Z) occlusion culling math helpers (B-148)
// Standard Vulkan [0, 1] depth convention: near = 0.0, far = 1.0.
// Pyramid reduction uses conservative MAX; occlusion test is z_min > occ + bias.
// ---------------------------------------------------------------------------

/// Compute shader workgroup dimension used by `shaders/hiz_downsample.comp`.
pub const HIZ_WORKGROUP_DIM: u32 = 8;

/// Default conservative depth bias used when comparing projected AABB near depth against Hi-Z.
pub const HIZ_DEFAULT_DEPTH_BIAS: f32 = 1e-4;

/// Returns the `(width, height)` of Hi-Z mip `level` (`level = 0` is base resolution).
#[inline]
#[must_use]
pub const fn hiz_mip_dimensions(width: u32, height: u32, level: u32) -> (u32, u32) {
    let w = width >> level;
    let h = height >> level;
    (if w > 0 { w } else { 1 }, if h > 0 { h } else { 1 })
}

/// Returns the number of mip levels in a full Hi-Z depth pyramid (`>= 1`).
#[inline]
#[must_use]
pub const fn hiz_mip_count(width: u32, height: u32) -> u32 {
    let mut max_dim = if width > height { width } else { height };
    if max_dim <= 1 {
        return 1;
    }
    let mut levels = 1u32;
    while max_dim > 1 {
        max_dim >>= 1;
        levels += 1;
    }
    levels
}

/// Returns the dimensions of every mip level from base `0` down to `1x1`.
#[must_use]
pub fn hiz_mip_chain(width: u32, height: u32) -> Vec<(u32, u32)> {
    let count = hiz_mip_count(width, height);
    (0..count)
        .map(|lvl| hiz_mip_dimensions(width.max(1), height.max(1), lvl))
        .collect()
}

/// Builds a conservative MAX-reduced Hi-Z depth pyramid on the CPU (matching
/// `shaders/hiz_downsample.comp`, including odd-edge texels so nothing is skipped).
#[must_use]
pub fn hiz_build_pyramid_cpu(depth: &[f32], width: u32, height: u32) -> Vec<Vec<f32>> {
    let base_w = width.max(1) as usize;
    let base_h = height.max(1) as usize;
    if depth.len() < base_w * base_h {
        return Vec::new();
    }
    let count = hiz_mip_count(width.max(1), height.max(1));
    let mut pyramid = Vec::with_capacity(count as usize);
    pyramid.push(depth[..base_w * base_h].to_vec());

    for level in 1..count {
        let (src_w, src_h) = hiz_mip_dimensions(width.max(1), height.max(1), level - 1);
        let (dst_w, dst_h) = hiz_mip_dimensions(width.max(1), height.max(1), level);
        let prev = &pyramid[(level - 1) as usize];
        let mut curr = vec![0.0f32; (dst_w as usize) * (dst_h as usize)];
        let extra_x = src_w > 1 && (src_w & 1) == 1;
        let extra_y = src_h > 1 && (src_h & 1) == 1;
        let sample = |x: u32, y: u32| -> f32 {
            let cx = x.min(src_w - 1) as usize;
            let cy = y.min(src_h - 1) as usize;
            prev[cy * (src_w as usize) + cx]
        };

        for y in 0..dst_h {
            let sy = y * 2;
            for x in 0..dst_w {
                let sx = x * 2;
                let mut d = sample(sx, sy)
                    .max(sample(sx + 1, sy))
                    .max(sample(sx, sy + 1))
                    .max(sample(sx + 1, sy + 1));
                if extra_x && x == dst_w - 1 {
                    d = d.max(sample(sx + 2, sy)).max(sample(sx + 2, sy + 1));
                }
                if extra_y && y == dst_h - 1 {
                    d = d.max(sample(sx, sy + 2)).max(sample(sx + 1, sy + 2));
                }
                if extra_x && extra_y && x == dst_w - 1 && y == dst_h - 1 {
                    d = d.max(sample(sx + 2, sy + 2));
                }
                curr[(y as usize) * (dst_w as usize) + (x as usize)] = d;
            }
        }
        pyramid.push(curr);
    }
    pyramid
}

/// Projects an axis-aligned bounding box through a Vulkan clip-space `view_proj`
/// matrix (`vulkan_clip_matrix() * proj * view`) into screen UV `[0, 1]^2` and
/// closest depth `z_min` in `[0, 1]`.
///
/// Returns `None` if any corner lies behind/on the near plane (`w <= 1e-5`) or is
/// non-finite, so callers conservatively treat the object as visible.
#[must_use]
pub fn hiz_project_aabb_uv_z(
    view_proj_vk: &Mat4,
    aabb_min: Vec3,
    aabb_max: Vec3,
) -> Option<([f32; 2], [f32; 2], f32)> {
    let corners = [
        Vec3::new(aabb_min.x, aabb_min.y, aabb_min.z),
        Vec3::new(aabb_max.x, aabb_min.y, aabb_min.z),
        Vec3::new(aabb_min.x, aabb_max.y, aabb_min.z),
        Vec3::new(aabb_max.x, aabb_max.y, aabb_min.z),
        Vec3::new(aabb_min.x, aabb_min.y, aabb_max.z),
        Vec3::new(aabb_max.x, aabb_min.y, aabb_max.z),
        Vec3::new(aabb_min.x, aabb_max.y, aabb_max.z),
        Vec3::new(aabb_max.x, aabb_max.y, aabb_max.z),
    ];

    let mut min_u = f32::INFINITY;
    let mut min_v = f32::INFINITY;
    let mut max_u = f32::NEG_INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    let mut min_z = f32::INFINITY;

    for c in corners {
        let clip = *view_proj_vk * c.extend(1.0);
        if !clip.is_finite() || clip.w <= 1e-5 {
            return None;
        }
        let ndc_x = clip.x / clip.w;
        let ndc_y = clip.y / clip.w;
        let ndc_z = clip.z / clip.w;
        let u = ndc_x * 0.5 + 0.5;
        let v = ndc_y * 0.5 + 0.5;
        min_u = min_u.min(u);
        min_v = min_v.min(v);
        max_u = max_u.max(u);
        max_v = max_v.max(v);
        min_z = min_z.min(ndc_z);
    }

    let uv_min = [min_u.clamp(0.0, 1.0), min_v.clamp(0.0, 1.0)];
    let uv_max = [max_u.clamp(0.0, 1.0), max_v.clamp(0.0, 1.0)];
    let z_min = min_z.clamp(0.0, 1.0);
    Some((uv_min, uv_max, z_min))
}

/// Selects the Hi-Z mip level whose texel footprint covers `[uv_min, uv_max]`.
#[inline]
#[must_use]
pub fn hiz_select_mip(
    uv_min: [f32; 2],
    uv_max: [f32; 2],
    width: u32,
    height: u32,
    mip_count: u32,
) -> u32 {
    if mip_count <= 1 {
        return 0;
    }
    let span_x = (uv_max[0] - uv_min[0]).max(0.0) * (width.max(1) as f32);
    let span_y = (uv_max[1] - uv_min[1]).max(0.0) * (height.max(1) as f32);
    let span = span_x.max(span_y).max(1.0);
    let mip = span.log2().ceil().max(0.0) as u32;
    mip.min(mip_count - 1)
}

/// Samples the conservative maximum depth of the four screen-space corners of
/// `[uv_min, uv_max]` at `mip` from a CPU Hi-Z pyramid.
#[must_use]
pub fn hiz_sample_max(
    pyramid: &[Vec<f32>],
    width: u32,
    height: u32,
    uv_min: [f32; 2],
    uv_max: [f32; 2],
    mip: u32,
) -> f32 {
    if pyramid.is_empty() {
        return 1.0;
    }
    let lvl = (mip as usize).min(pyramid.len() - 1);
    let (mw, mh) = hiz_mip_dimensions(width.max(1), height.max(1), lvl as u32);
    let data = &pyramid[lvl];
    if data.len() < (mw as usize) * (mh as usize) {
        return 1.0;
    }
    let fetch = |u: f32, v: f32| -> f32 {
        let tx = ((u.clamp(0.0, 1.0) * (mw as f32)) as u32).min(mw - 1) as usize;
        let ty = ((v.clamp(0.0, 1.0) * (mh as f32)) as u32).min(mh - 1) as usize;
        data[ty * (mw as usize) + tx]
    };
    fetch(uv_min[0], uv_min[1])
        .max(fetch(uv_max[0], uv_min[1]))
        .max(fetch(uv_min[0], uv_max[1]))
        .max(fetch(uv_max[0], uv_max[1]))
}

/// Returns `true` when an object's closest projected depth `z_min` lies behind
/// the sampled conservative Hi-Z occluder depth (standard Vulkan `[0, 1]` depth).
#[inline]
#[must_use]
pub fn hiz_is_occluded(z_min: f32, occluder_depth: f32, bias: f32) -> bool {
    if !z_min.is_finite() || !occluder_depth.is_finite() {
        return false;
    }
    let b = if bias.is_finite() { bias.max(0.0) } else { 0.0 };
    z_min > occluder_depth + b
}

/// Full CPU Hi-Z occlusion test for a world-space AABB.
/// Returns `true` if the AABB is safely occluded by `pyramid`, `false` otherwise.
#[must_use]
pub fn hiz_cull_aabb(
    view_proj_vk: &Mat4,
    pyramid: &[Vec<f32>],
    width: u32,
    height: u32,
    aabb_min: Vec3,
    aabb_max: Vec3,
    bias: f32,
) -> bool {
    if pyramid.is_empty() || width == 0 || height == 0 {
        return false;
    }
    let Some((uv_min, uv_max, z_min)) = hiz_project_aabb_uv_z(view_proj_vk, aabb_min, aabb_max)
    else {
        return false;
    };
    let mip = hiz_select_mip(uv_min, uv_max, width, height, pyramid.len() as u32);
    let occ_depth = hiz_sample_max(pyramid, width, height, uv_min, uv_max, mip);
    hiz_is_occluded(z_min, occ_depth, bias)
}
