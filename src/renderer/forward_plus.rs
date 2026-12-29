// Copyright (C) 2016-2026 Chris Liebert
// Forward+ clustered light culling helpers shared by the Vulkan compute pass,
// the Metal per-object light-list path, and CPU-side unit tests.

use glam::{Mat4, Vec3, Vec4};

use crate::renderer::LightUniforms;

/// Tile edge length in pixels (16x16 screen tiles).
pub const TILE_SIZE: u32 = 16;
/// Maximum number of dynamic lights supported by the light storage buffer.
pub const MAX_LIGHTS: usize = 1024;
/// Maximum number of light indices stored per tile in the tile-light-list buffer.
pub const MAX_LIGHTS_PER_TILE: usize = 128;
/// u32 words per tile in the legacy 2D tile-light-list storage buffer:
/// `[count, idx0, idx1, ..., idx127]` padded to 132 words (16-byte aligned).
pub const TILE_LIST_STRIDE: usize = 132;
/// Number of logarithmic depth slices in the Forward3D froxel grid (B-147).
pub const Z_SLICES: u32 = 16;
/// Maximum number of light indices stored per 3D froxel cluster.
pub const MAX_LIGHTS_PER_CLUSTER: usize = 128;
/// Capacity (in `u32` words) of the compact global cluster light index list
/// (`data[0]` is the atomic write cursor; light indices occupy `data[1..]`).
pub const MAX_CLUSTER_INDICES: usize = 1 << 20;
/// Maximum number of decal indices stored per 3D froxel cluster (B-156).
pub const MAX_DECALS_PER_CLUSTER: usize = 32;
/// Capacity (in `u32` words) of the compact global cluster decal index list (B-156).
pub const MAX_DECAL_CLUSTER_INDICES: usize = 1 << 17;
/// Compute workgroup edge size along X/Y/Z for Forward3D froxel culling (`4x4x4 = 64` threads).
pub const CLUSTER_WORKGROUP_DIM: u32 = 4;

/// Selects a 16x16 screen tile from a fragment coordinate (top-left origin).
#[inline]
pub fn tile_coord(x: f32, y: f32) -> (u32, u32) {
    (
        (x.max(0.0) as u32) / TILE_SIZE,
        (y.max(0.0) as u32) / TILE_SIZE,
    )
}

#[inline]
pub fn tile_grid(width: u32, height: u32) -> (u32, u32) {
    (
        width.max(1).div_ceil(TILE_SIZE),
        height.max(1).div_ceil(TILE_SIZE),
    )
}

#[inline]
pub fn tile_count(width: u32, height: u32) -> usize {
    let (gx, gy) = tile_grid(width, height);
    (gx * gy) as usize
}

/// Dimensions `(grid_x, grid_y, z_slices)` of the Forward3D froxel grid.
#[inline]
pub fn cluster_grid_dims(width: u32, height: u32) -> (u32, u32, u32) {
    let (gx, gy) = tile_grid(width, height);
    (gx, gy, Z_SLICES)
}

/// Total number of 3D froxels in the Forward3D cluster grid.
#[inline]
pub fn cluster_count(width: u32, height: u32) -> usize {
    let (gx, gy, gz) = cluster_grid_dims(width, height);
    (gx as usize) * (gy as usize) * (gz as usize)
}

/// Flattened index of froxel `(tx, ty, tz)` matching `vulkan_light_cull.comp` and fragment shaders.
#[inline]
pub fn cluster_index(tx: u32, ty: u32, tz: u32, gx: u32, gy: u32) -> usize {
    ((tz * gy + ty) * gx + tx) as usize
}

/// Logarithmic view-space depth interval `(z_near, z_far)` for slice `slice` in `0..num_slices`.
#[inline]
pub fn cluster_z_bounds(slice: u32, near: f32, far: f32, num_slices: u32) -> (f32, f32) {
    let n = near.max(1e-4);
    let f = far.max(n + 1e-3);
    let s = num_slices.max(1);
    let k0 = slice.min(s.saturating_sub(1)) as f32 / s as f32;
    let k1 = (slice.min(s.saturating_sub(1)) + 1) as f32 / s as f32;
    let ratio = f / n;
    (n * ratio.powf(k0), n * ratio.powf(k1))
}

/// Maps a positive view-space depth (`-view_pos.z`) to its logarithmic froxel slice index.
#[inline]
pub fn depth_to_cluster_slice(view_depth: f32, near: f32, far: f32, num_slices: u32) -> u32 {
    let n = near.max(1e-4);
    let f = far.max(n + 1e-3);
    let s = num_slices.max(1);
    let d = view_depth.max(n);
    let log_range = (f / n).ln().max(1e-5);
    let slice = ((d / n).ln() * (s as f32 / log_range)).floor();
    slice.clamp(0.0, (s - 1) as f32) as u32
}

/// Packs `FrameUniforms::cluster_params`: `[near, far, Z_SLICES, Z_SLICES / ln(far / near)]`.
#[inline]
pub fn cluster_params(near: f32, far: f32) -> [f32; 4] {
    let n = near.max(1e-4);
    let f = far.max(n + 1e-3);
    let s = Z_SLICES as f32;
    [n, f, s, s / (f / n).ln().max(1e-5)]
}

#[inline]
fn normalize_plane(p: Vec4) -> [f32; 4] {
    let len = Vec3::new(p.x, p.y, p.z).length().max(1e-6);
    [p.x / len, p.y / len, p.z / len, p.w / len]
}

/// Six normalized view-space frustum planes of one 16x16 tile. Each plane is
/// `[nx, ny, nz, d]` with `dot(n, p) + d >= 0` inside (conservative for spheres:
/// `>= -radius`). Order: left, right, bottom, top, near, far.
#[must_use]
pub fn tile_frustum_planes(
    tile_x: u32,
    tile_y: u32,
    width: u32,
    height: u32,
    view: &[[f32; 4]; 4],
    inv_view_proj: &[[f32; 4]; 4],
) -> [[f32; 4]; 6] {
    // `inv_view_proj` maps Vulkan NDC (x,y in [-1,1], z in [0,1]) -> world;
    // `view * inv_view_proj` maps NDC -> view space, so its inverse is the
    // view -> clip matrix whose Gribb-Hartmann rows are the frustum planes.
    let inv = Mat4::from_cols_array_2d(inv_view_proj);
    let clip_to_view = Mat4::from_cols_array_2d(view) * inv;
    let det = clip_to_view.determinant();
    let view_to_clip = if det.is_finite() && det.abs() > 1e-12 {
        clip_to_view.inverse()
    } else {
        Mat4::IDENTITY
    };
    let m = view_to_clip.to_cols_array_2d();
    let row = |i: usize| Vec4::new(m[0][i], m[1][i], m[2][i], m[3][i]);
    let r0 = row(0);
    let r1 = row(1);
    let r2 = row(2);
    let r3 = row(3);
    let w = width.max(1) as f32;
    let h = height.max(1) as f32;
    let x0 = (tile_x as f32 * TILE_SIZE as f32) / w * 2.0 - 1.0;
    let x1 = ((tile_x + 1) as f32 * TILE_SIZE as f32).min(w) / w * 2.0 - 1.0;
    // Vulkan NDC Y is flipped by `vulkan_clip_matrix()`, so screen y=0 (top)
    // maps to NDC y=-1 and y=height (bottom) maps to NDC y=+1 (y0 < y1).
    let y0 = (tile_y as f32 * TILE_SIZE as f32) / h * 2.0 - 1.0;
    let y1 = ((tile_y + 1) as f32 * TILE_SIZE as f32).min(h) / h * 2.0 - 1.0;
    let raw = [
        r0 - r3 * x0,
        r3 * x1 - r0,
        r1 - r3 * y0,
        r3 * y1 - r1,
        r2,
        r3 - r2,
    ];
    let mut out = [[0.0; 4]; 6];
    for (i, p) in raw.iter().enumerate() {
        out[i] = normalize_plane(*p);
    }
    out
}

#[inline]
fn sphere_intersects_planes(center: Vec3, radius: f32, planes: &[[f32; 4]; 6]) -> bool {
    planes
        .iter()
        .all(|p| p[0] * center.x + p[1] * center.y + p[2] * center.z + p[3] >= -radius)
}

/// CPU reference for the Vulkan tile-light-list compute pass. Returns the
/// light indices assigned to `(tile_x, tile_y)`, ascending, matching
/// `shaders/vulkan_light_cull.comp` exactly.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn cull_tile_lights(
    tile_x: u32,
    tile_y: u32,
    width: u32,
    height: u32,
    view: &[[f32; 4]; 4],
    inv_view_proj: &[[f32; 4]; 4],
    lights: &[LightUniforms],
    light_count: usize,
) -> Vec<usize> {
    let view_mat = Mat4::from_cols_array_2d(view);
    let planes = tile_frustum_planes(tile_x, tile_y, width, height, view, inv_view_proj);
    let mut out = Vec::new();
    for (i, light) in lights
        .iter()
        .take(light_count.min(MAX_LIGHTS).min(lights.len()))
        .enumerate()
    {
        let radius = crate::renderer::light_culling_radius(light);
        if radius <= 0.0 {
            continue;
        }
        let world = Vec3::new(light.position[0], light.position[1], light.position[2]);
        let center = view_mat.transform_point3(world);
        if sphere_intersects_planes(center, radius, &planes) {
            out.push(i);
        }
    }
    out
}

/// Packs per-tile light lists into the storage buffer layout consumed by
/// `shaders/vulkan_light_cull.comp` and `shaders/vulkan.frag`: `TILE_LIST_STRIDE`
/// u32 words per tile, `[count, idx0, ...]`.
#[must_use]
pub fn build_tile_light_lists(
    width: u32,
    height: u32,
    view: &[[f32; 4]; 4],
    inv_view_proj: &[[f32; 4]; 4],
    lights: &[LightUniforms],
    light_count: usize,
) -> Vec<u32> {
    let (gx, gy) = tile_grid(width, height);
    let mut out = vec![0u32; (gx * gy) as usize * TILE_LIST_STRIDE];
    for ty in 0..gy {
        for tx in 0..gx {
            let list =
                cull_tile_lights(tx, ty, width, height, view, inv_view_proj, lights, light_count);
            let base = (ty * gx + tx) as usize * TILE_LIST_STRIDE;
            let count = list.len().min(MAX_LIGHTS_PER_TILE);
            out[base] = count as u32;
            for (n, &idx) in list.iter().enumerate().take(count) {
                out[base + 1 + n] = idx as u32;
            }
        }
    }
    out
}

/// Six normalized view-space frustum planes for one 3D froxel `(tile_x, tile_y, tile_z)`
/// using logarithmic depth slicing between `near` and `far`.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn froxel_frustum_planes(
    tile_x: u32,
    tile_y: u32,
    tile_z: u32,
    width: u32,
    height: u32,
    near: f32,
    far: f32,
    view: &[[f32; 4]; 4],
    inv_view_proj: &[[f32; 4]; 4],
) -> [[f32; 4]; 6] {
    let mut planes = tile_frustum_planes(tile_x, tile_y, width, height, view, inv_view_proj);
    let (slice_near, slice_far) = cluster_z_bounds(tile_z, near, far, Z_SLICES);
    // Right-handed view space looks down -Z, so depth = -z:
    //   near: -z >= slice_near  => -z - slice_near >= 0
    //   far:  -z <= slice_far   =>  z + slice_far  >= 0
    planes[4] = [0.0, 0.0, -1.0, -slice_near];
    planes[5] = [0.0, 0.0, 1.0, slice_far];
    planes
}

/// CPU reference for the Forward3D compute culling pass (`shaders/vulkan_light_cull.comp`).
/// Returns ascending light indices whose range sphere intersects froxel `(tile_x, tile_y, tile_z)`.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn cull_froxel_lights(
    tile_x: u32,
    tile_y: u32,
    tile_z: u32,
    width: u32,
    height: u32,
    near: f32,
    far: f32,
    view: &[[f32; 4]; 4],
    inv_view_proj: &[[f32; 4]; 4],
    lights: &[LightUniforms],
    light_count: usize,
) -> Vec<usize> {
    let view_mat = Mat4::from_cols_array_2d(view);
    let planes = froxel_frustum_planes(
        tile_x,
        tile_y,
        tile_z,
        width,
        height,
        near,
        far,
        view,
        inv_view_proj,
    );
    let mut out = Vec::new();
    for (i, light) in lights
        .iter()
        .take(light_count.min(MAX_LIGHTS).min(lights.len()))
        .enumerate()
    {
        let radius = crate::renderer::light_culling_radius(light);
        if radius <= 0.0 {
            continue;
        }
        let world = Vec3::new(light.position[0], light.position[1], light.position[2]);
        let center = view_mat.transform_point3(world);
        if sphere_intersects_planes(center, radius, &planes) {
            out.push(i);
            if out.len() >= MAX_LIGHTS_PER_CLUSTER {
                break;
            }
        }
    }
    out
}

/// Packs all Forward3D froxels into the compact `(cluster_grid, cluster_indices)`
/// layout consumed by `vulkan.frag`, `vulkan_oit.frag`, and `vulkan_rt.frag`:
/// - `cluster_grid[froxel_idx] = [offset, count]`
/// - `cluster_indices[0] = total_count`, indices occupy `cluster_indices[1..]`.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn build_cluster_light_lists(
    width: u32,
    height: u32,
    near: f32,
    far: f32,
    view: &[[f32; 4]; 4],
    inv_view_proj: &[[f32; 4]; 4],
    lights: &[LightUniforms],
    light_count: usize,
) -> (Vec<[u32; 2]>, Vec<u32>) {
    let (gx, gy, gz) = cluster_grid_dims(width, height);
    let mut grid = vec![[0u32; 2]; (gx * gy * gz) as usize];
    let mut indices = vec![0u32];

    let view_mat = Mat4::from_cols_array_2d(view);
    let inv = Mat4::from_cols_array_2d(inv_view_proj);
    let clip_to_view = view_mat * inv;
    let det = clip_to_view.determinant();
    let view_to_clip = if det.is_finite() && det.abs() > 1e-12 {
        clip_to_view.inverse()
    } else {
        Mat4::IDENTITY
    };
    let m = view_to_clip.to_cols_array_2d();
    let row = |i: usize| Vec4::new(m[0][i], m[1][i], m[2][i], m[3][i]);
    let r0 = row(0);
    let r1 = row(1);
    let r3 = row(3);
    let w = width.max(1) as f32;
    let h = height.max(1) as f32;

    // Precompute tile XY frustum planes once per tile (reused across all Z slices).
    let mut tile_planes = Vec::with_capacity((gx * gy) as usize);
    for ty in 0..gy {
        let y0 = (ty as f32 * TILE_SIZE as f32) / h * 2.0 - 1.0;
        let y1 = ((ty + 1) as f32 * TILE_SIZE as f32).min(h) / h * 2.0 - 1.0;
        let bottom = normalize_plane(r1 - r3 * y0);
        let top = normalize_plane(r3 * y1 - r1);
        for tx in 0..gx {
            let x0 = (tx as f32 * TILE_SIZE as f32) / w * 2.0 - 1.0;
            let x1 = ((tx + 1) as f32 * TILE_SIZE as f32).min(w) / w * 2.0 - 1.0;
            tile_planes.push([
                normalize_plane(r0 - r3 * x0),
                normalize_plane(r3 * x1 - r0),
                bottom,
                top,
                [0.0; 4],
                [0.0; 4],
            ]);
        }
    }

    // Transform active lights into view space once.
    let active_lights: Vec<(usize, Vec3, f32)> = lights
        .iter()
        .take(light_count.min(MAX_LIGHTS).min(lights.len()))
        .enumerate()
        .filter_map(|(i, light)| {
            let radius = crate::renderer::light_culling_radius(light);
            if radius <= 0.0 {
                return None;
            }
            let world = Vec3::new(light.position[0], light.position[1], light.position[2]);
            Some((i, view_mat.transform_point3(world), radius))
        })
        .collect();

    let mut scratch = Vec::with_capacity(MAX_LIGHTS_PER_CLUSTER);
    for tz in 0..gz {
        let (slice_near, slice_far) = cluster_z_bounds(tz, near, far, Z_SLICES);
        let near_plane = [0.0, 0.0, -1.0, -slice_near];
        let far_plane = [0.0, 0.0, 1.0, slice_far];
        for ty in 0..gy {
            for tx in 0..gx {
                let mut planes = tile_planes[(ty * gx + tx) as usize];
                planes[4] = near_plane;
                planes[5] = far_plane;
                scratch.clear();
                for &(i, center, radius) in &active_lights {
                    if sphere_intersects_planes(center, radius, &planes) {
                        scratch.push(i);
                        if scratch.len() >= MAX_LIGHTS_PER_CLUSTER {
                            break;
                        }
                    }
                }
                let offset = (indices.len() - 1) as u32;
                let cell_idx = cluster_index(tx, ty, tz, gx, gy);
                if scratch.is_empty() || (offset as usize) + scratch.len() > MAX_CLUSTER_INDICES {
                    grid[cell_idx] = [0, 0];
                } else {
                    grid[cell_idx] = [offset, scratch.len() as u32];
                    for &idx in &scratch {
                        indices.push(idx as u32);
                    }
                }
            }
        }
    }
    indices[0] = (indices.len() - 1) as u32;
    (grid, indices)
}

/// CPU reference for the Forward3D clustered decal culling pass (B-156).
/// Returns ascending decal indices whose bounding sphere intersects froxel `(tile_x, tile_y, tile_z)`.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn cull_froxel_decals(
    tile_x: u32,
    tile_y: u32,
    tile_z: u32,
    width: u32,
    height: u32,
    near: f32,
    far: f32,
    view: &[[f32; 4]; 4],
    inv_view_proj: &[[f32; 4]; 4],
    decals: &[crate::renderer::DecalUniforms],
    decal_count: usize,
) -> Vec<usize> {
    let view_mat = Mat4::from_cols_array_2d(view);
    let planes = froxel_frustum_planes(
        tile_x,
        tile_y,
        tile_z,
        width,
        height,
        near,
        far,
        view,
        inv_view_proj,
    );
    let mut out = Vec::new();
    for (i, decal) in decals
        .iter()
        .take(decal_count.min(crate::renderer::MAX_DECALS).min(decals.len()))
        .enumerate()
    {
        let radius = decal.bounds[3];
        if radius <= 0.0 {
            continue;
        }
        let world = Vec3::new(decal.bounds[0], decal.bounds[1], decal.bounds[2]);
        let center = view_mat.transform_point3(world);
        if sphere_intersects_planes(center, radius, &planes) {
            out.push(i);
            if out.len() >= MAX_DECALS_PER_CLUSTER {
                break;
            }
        }
    }
    out
}

/// Per-object light list for the Metal backend: lights whose range sphere
/// intersects the mesh's world-space bounding sphere.
#[must_use]
pub fn cull_object_lights(
    bounds: crate::common::BoundingSphere,
    lights: &[LightUniforms],
    light_count: usize,
) -> Vec<usize> {
    let mut out = Vec::new();
    for (i, light) in lights
        .iter()
        .take(light_count.min(MAX_LIGHTS).min(lights.len()))
        .enumerate()
    {
        let radius = crate::renderer::light_culling_radius(light);
        if radius <= 0.0 {
            continue;
        }
        let center = Vec3::new(light.position[0], light.position[1], light.position[2]);
        if center.distance(bounds.center) <= radius + bounds.radius {
            out.push(i);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::Camera;
    use crate::renderer::{Light, LightTable};

    #[test]
    fn tile_list_membership_matches_known_light_configuration() {
        let camera = Camera::look_at(320.0, 320.0, Vec3::new(0.0, 0.0, 10.0), Vec3::ZERO);
        let mut table = LightTable::with_capacity(MAX_LIGHTS);
        assert_eq!(
            table.add(Light::point(Vec3::new(-4.0, 0.0, 0.0), [1.0; 3], 1.0, 2.0)),
            Some(0)
        );
        assert_eq!(
            table.add(Light::point(Vec3::new(4.0, 0.0, 0.0), [1.0; 3], 1.0, 2.0)),
            Some(1)
        );
        // Camera at (0,0,10) looking toward origin (-Z), so +Z is behind it.
        assert_eq!(
            table.add(Light::point(Vec3::new(0.0, 0.0, 100.0), [1.0; 3], 1.0, 1.0)),
            Some(2)
        );
        let mut lights = [LightUniforms::default(); MAX_LIGHTS];
        let count = table.pack(&mut lights);
        assert_eq!(count, 3);

        let inv = crate::renderer::reflection_inv_view_proj(
            &camera.projection_matrix,
            &camera.modelview_matrix,
        )
        .to_cols_array_2d();
        let view = camera.modelview_matrix;
        // 320x320 with 16px tiles -> 20x20 grid. Light 0 sits left of the camera,
        // light 1 to the right, light 2 is behind the camera.
        let left = cull_tile_lights(0, 10, 320, 320, &view, &inv, &lights, count);
        let right = cull_tile_lights(19, 10, 320, 320, &view, &inv, &lights, count);
        let center = cull_tile_lights(10, 10, 320, 320, &view, &inv, &lights, count);
        assert!(
            left.contains(&0) && !left.contains(&1),
            "left tile must contain only the left light: {left:?}"
        );
        assert!(
            right.contains(&1) && !right.contains(&0),
            "right tile must contain only the right light: {right:?}"
        );
        assert!(!left.contains(&2) && !right.contains(&2) && !center.contains(&2));

        let lists = build_tile_light_lists(320, 320, &view, &inv, &lights, count);
        assert_eq!(lists.len(), 400 * TILE_LIST_STRIDE);
        let base = (10 * 20) * TILE_LIST_STRIDE;
        assert_eq!(lists[base] as usize, left.len());
    }

    #[test]
    fn object_light_list_intersects_bounding_sphere() {
        let mut table = LightTable::with_capacity(MAX_LIGHTS);
        table.add(Light::point(Vec3::new(5.0, 0.0, 0.0), [1.0; 3], 1.0, 3.0));
        table.add(Light::point(Vec3::new(50.0, 0.0, 0.0), [1.0; 3], 1.0, 3.0));
        let mut lights = [LightUniforms::default(); MAX_LIGHTS];
        let count = table.pack(&mut lights);
        let list = cull_object_lights(
            crate::common::BoundingSphere {
                center: Vec3::new(4.0, 0.0, 0.0),
                radius: 1.0,
            },
            &lights,
            count,
        );
        assert_eq!(list, vec![0]);
    }

    #[test]
    fn forward3d_froxel_depth_slicing_and_culling() {
        let near = 0.1f32;
        let far = 100.0f32;
        let (z0, z1) = cluster_z_bounds(0, near, far, Z_SLICES);
        assert!((z0 - near).abs() < 1e-5 && z1 > z0);
        let (_, z_last) = cluster_z_bounds(Z_SLICES - 1, near, far, Z_SLICES);
        assert!((z_last - far).abs() < 1e-3);
        for s in 0..Z_SLICES {
            let (a, b) = cluster_z_bounds(s, near, far, Z_SLICES);
            let mid = (a * b).sqrt();
            assert_eq!(depth_to_cluster_slice(mid, near, far, Z_SLICES), s);
        }
        assert_eq!(depth_to_cluster_slice(0.0, near, far, Z_SLICES), 0);
        assert_eq!(
            depth_to_cluster_slice(far * 10.0, near, far, Z_SLICES),
            Z_SLICES - 1
        );

        let camera = Camera::look_at(320.0, 180.0, Vec3::new(0.0, 0.0, 0.0), Vec3::NEG_Z);
        let inv = crate::renderer::reflection_inv_view_proj(
            &camera.projection_matrix,
            &camera.modelview_matrix,
        )
        .to_cols_array_2d();
        let mut table = LightTable::with_capacity(MAX_LIGHTS);
        // Light close to camera (depth = 2.0), far from camera (depth = 50.0)
        table.add(Light::point(Vec3::new(0.0, 0.0, -2.0), [1.0; 3], 1.0, 0.5));
        table.add(Light::point(Vec3::new(0.0, 0.0, -50.0), [1.0; 3], 1.0, 1.0));
        let mut lights = vec![LightUniforms::default(); 2];
        let count = table.pack(&mut lights);

        let s_near = depth_to_cluster_slice(2.0, near, far, Z_SLICES);
        let s_far = depth_to_cluster_slice(50.0, near, far, Z_SLICES);
        assert_ne!(s_near, s_far);

        let (gx, gy, gz) = cluster_grid_dims(320, 180);
        assert_eq!(gz, Z_SLICES);
        let (cx, cy) = tile_coord(160.0, 90.0);
        let list_near = cull_froxel_lights(
            cx,
            cy,
            s_near,
            320,
            180,
            near,
            far,
            &camera.modelview_matrix,
            &inv,
            &lights,
            count,
        );
        let list_far = cull_froxel_lights(
            cx,
            cy,
            s_far,
            320,
            180,
            near,
            far,
            &camera.modelview_matrix,
            &inv,
            &lights,
            count,
        );
        assert_eq!(list_near, vec![0]);
        assert_eq!(list_far, vec![1]);

        let (grid, indices) = build_cluster_light_lists(
            320,
            180,
            near,
            far,
            &camera.modelview_matrix,
            &inv,
            &lights,
            count,
        );
        assert_eq!(grid.len(), cluster_count(320, 180));
        assert!(indices[0] > 0);
        let cell = grid[cluster_index(cx, cy, s_far, gx, gy)];
        assert_eq!(cell[1], 1);
        assert_eq!(indices[1 + cell[0] as usize], 1);

        // Regression guard for Vulkan Y-flip tile coordinates: a light above the
        // camera (y > 0) must land in top tiles (low tile_y), not bottom tiles.
        let mut v_table = LightTable::with_capacity(MAX_LIGHTS);
        v_table.add(Light::point(Vec3::new(0.0, 2.5, -10.0), [1.0; 3], 1.0, 0.5));
        let mut v_lights = vec![LightUniforms::default(); 1];
        let v_count = v_table.pack(&mut v_lights);
        let s_mid = depth_to_cluster_slice(10.0, near, far, Z_SLICES);
        let top_hits = cull_froxel_lights(
            cx,
            2,
            s_mid,
            320,
            180,
            near,
            far,
            &camera.modelview_matrix,
            &inv,
            &v_lights,
            v_count,
        );
        let bot_hits = cull_froxel_lights(
            cx,
            gy - 3,
            s_mid,
            320,
            180,
            near,
            far,
            &camera.modelview_matrix,
            &inv,
            &v_lights,
            v_count,
        );
        assert_eq!(top_hits, vec![0], "upper light must hit top tile");
        assert!(bot_hits.is_empty(), "upper light must not hit bottom tile");
    }
}
