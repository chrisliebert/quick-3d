// Copyright (C) 2016-2026 Chris Liebert
// Forward+ clustered light culling helpers shared by the Vulkan compute pass,
// the Metal per-object light-list path, and CPU-side unit tests.

use glam::{Mat4, Vec3, Vec4};

use crate::renderer::LightUniforms;

/// Tile edge length in pixels (16x16 screen tiles).
pub const TILE_SIZE: u32 = 16;
pub const MAX_LIGHTS: usize = 16;
/// u32 words per tile in the tile-light-list storage buffer:
/// `[count, idx0, idx1, ..., idx15]` padded to 32 words for alignment.
pub const TILE_LIST_STRIDE: usize = 32;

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
        (width.max(1) + TILE_SIZE - 1) / TILE_SIZE,
        (height.max(1) + TILE_SIZE - 1) / TILE_SIZE,
    )
}

#[inline]
pub fn tile_count(width: u32, height: u32) -> usize {
    let (gx, gy) = tile_grid(width, height);
    (gx * gy) as usize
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
    let view_to_clip = (Mat4::from_cols_array_2d(view) * inv).inverse();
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
    // Screen y grows downward while Vulkan NDC y grows upward (so y0 > y1).
    let y0 = 1.0 - (tile_y as f32 * TILE_SIZE as f32) / h * 2.0;
    let y1 = 1.0 - ((tile_y + 1) as f32 * TILE_SIZE as f32).min(h) / h * 2.0;
    let raw = [
        r0 - r3 * x0,
        r3 * x1 - r0,
        r1 - r3 * y1,
        r3 * y0 - r1,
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
pub fn cull_tile_lights(
    tile_x: u32,
    tile_y: u32,
    width: u32,
    height: u32,
    view: &[[f32; 4]; 4],
    inv_view_proj: &[[f32; 4]; 4],
    lights: &[LightUniforms; MAX_LIGHTS],
    light_count: usize,
) -> Vec<usize> {
    let view_mat = Mat4::from_cols_array_2d(view);
    let planes = tile_frustum_planes(tile_x, tile_y, width, height, view, inv_view_proj);
    let mut out = Vec::new();
    for (i, light) in lights.iter().take(light_count.min(MAX_LIGHTS)).enumerate() {
        let range = light.position[3];
        if range <= 0.0 {
            continue;
        }
        let world = Vec3::new(light.position[0], light.position[1], light.position[2]);
        let center = view_mat.transform_point3(world);
        if sphere_intersects_planes(center, range, &planes) {
            out.push(i);
        }
    }
    out
}

/// Packs per-tile light lists

/// Packs per-tile light lists into the storage buffer layout consumed by
/// `shaders/vulkan_light_cull.comp` and `shaders/vulkan.frag`: `TILE_LIST_STRIDE`
/// u32 words per tile, `[count, idx0, ...]`.
#[must_use]
pub fn build_tile_light_lists(
    width: u32,
    height: u32,
    view: &[[f32; 4]; 4],
    inv_view_proj: &[[f32; 4]; 4],
    lights: &[LightUniforms; MAX_LIGHTS],
    light_count: usize,
) -> Vec<u32> {
    let (gx, gy) = tile_grid(width, height);
    let mut out = vec![0u32; (gx * gy) as usize * TILE_LIST_STRIDE];
    for ty in 0..gy {
        for tx in 0..gx {
            let list =
                cull_tile_lights(tx, ty, width, height, view, inv_view_proj, lights, light_count);
            let base = (ty * gx + tx) as usize * TILE_LIST_STRIDE;
            out[base] = list.len() as u32;
            for (n, &idx) in list.iter().enumerate().take(MAX_LIGHTS) {
                out[base + 1 + n] = idx as u32;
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
    lights: &[LightUniforms; MAX_LIGHTS],
    light_count: usize,
) -> Vec<usize> {
    let mut out = Vec::new();
    for (i, light) in lights.iter().take(light_count.min(MAX_LIGHTS)).enumerate() {
        let range = light.position[3];
        if range <= 0.0 {
            continue;
        }
        let center = Vec3::new(light.position[0], light.position[1], light.position[2]);
        if center.distance(bounds.center) <= range + bounds.radius {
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
}
