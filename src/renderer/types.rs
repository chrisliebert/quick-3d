// Copyright(C) 2016-2026 Chris Liebert

use std::collections::HashMap;

use ash::vk;
use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Mat4, Vec3};

use crate::common::{AlphaMode, Material, Mesh};
use crate::scene::Scene;
use crate::shader::ShaderError;

use crate::renderer::post::{default_post_chain, PostPass};

pub(crate) const INITIAL_OVERLAY_VERTEX_CAP: usize = 4096;

/// Vertex format for unlit editor overlays (world grid, selection wireframes, gizmos).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable)]
pub struct OverlayVertex {
    pub position: [f32; 3],
    pub color: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub(crate) struct OverlayPushConstants {
    pub(crate) view_proj: [[f32; 4]; 4],
    /// `x` = relative perspective depth bias toward camera (`z -= x * (w - z)`),
    /// `y` = constant NDC depth bias toward camera (`z -= y * w`, used for ortho).
    pub(crate) params: [f32; 4],
}

/// CPU-side batch of editor overlay primitives rendered after the skybox pass.
#[derive(Clone, Debug, Default)]
pub struct OverlayBatch {
    /// Depth-tested line segments (`LINE_LIST`): world grid, bounds, selection wireframes.
    pub depth_lines: Vec<OverlayVertex>,
    /// Always-on-top line segments (`LINE_LIST`, depth test disabled): transform gizmo lines.
    pub gizmo_lines: Vec<OverlayVertex>,
    /// Always-on-top filled triangles (`TRIANGLE_LIST`, depth test disabled): gizmo handles.
    pub gizmo_tris: Vec<OverlayVertex>,
}

impl OverlayBatch {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.depth_lines.clear();
        self.gizmo_lines.clear();
        self.gizmo_tris.clear();
    }

    pub fn is_empty(&self) -> bool {
        self.depth_lines.is_empty() && self.gizmo_lines.is_empty() && self.gizmo_tris.is_empty()
    }

    pub fn total_vertices(&self) -> usize {
        self.depth_lines.len() + self.gizmo_lines.len() + self.gizmo_tris.len()
    }

    pub fn push_depth_line(&mut self, a: Vec3, b: Vec3, color: [f32; 4]) {
        self.depth_lines.push(OverlayVertex {
            position: a.to_array(),
            color,
        });
        self.depth_lines.push(OverlayVertex {
            position: b.to_array(),
            color,
        });
    }

    pub fn push_gizmo_line(&mut self, a: Vec3, b: Vec3, color: [f32; 4]) {
        self.gizmo_lines.push(OverlayVertex {
            position: a.to_array(),
            color,
        });
        self.gizmo_lines.push(OverlayVertex {
            position: b.to_array(),
            color,
        });
    }

    pub fn push_gizmo_tri(&mut self, a: Vec3, b: Vec3, c: Vec3, color: [f32; 4]) {
        self.gizmo_tris.push(OverlayVertex {
            position: a.to_array(),
            color,
        });
        self.gizmo_tris.push(OverlayVertex {
            position: b.to_array(),
            color,
        });
        self.gizmo_tris.push(OverlayVertex {
            position: c.to_array(),
            color,
        });
    }

    /// Append a ground-plane XZ grid centered at the origin.
    pub fn add_grid(&mut self, half_extent: i32, step: f32, color: [f32; 4]) {
        let half = half_extent.max(1);
        let max_coord = half as f32 * step;
        for i in -half..=half {
            let offset = i as f32 * step;
            let x_col = if i == 0 {
                [0.85, 0.25, 0.25, color[3]]
            } else {
                color
            };
            let z_col = if i == 0 {
                [0.25, 0.45, 0.9, color[3]]
            } else {
                color
            };
            self.push_depth_line(
                Vec3::new(-max_coord, 0.0, offset),
                Vec3::new(max_coord, 0.0, offset),
                x_col,
            );
            self.push_depth_line(
                Vec3::new(offset, 0.0, -max_coord),
                Vec3::new(offset, 0.0, max_coord),
                z_col,
            );
        }
    }

    /// Append an always-on-top RGB XYZ axis gizmo at `origin`.
    pub fn add_axis_gizmo(&mut self, origin: Vec3, length: f32) {
        self.push_gizmo_line(origin, origin + Vec3::X * length, [1.0, 0.2, 0.2, 1.0]);
        self.push_gizmo_line(origin, origin + Vec3::Y * length, [0.2, 1.0, 0.2, 1.0]);
        self.push_gizmo_line(origin, origin + Vec3::Z * length, [0.2, 0.5, 1.0, 1.0]);
    }

    /// Append world-space triangle wireframe edges for `mesh` (used for active selection outline).
    pub fn add_mesh_wireframe(&mut self, mesh: &Mesh, transform: Mat4, color: [f32; 4]) {
        let tri_count = if mesh.indices.is_empty() {
            mesh.vertices.len() / 3
        } else {
            mesh.indices.len() / 3
        };
        for t in 0..tri_count {
            let (i0, i1, i2) = if mesh.indices.is_empty() {
                (t * 3, t * 3 + 1, t * 3 + 2)
            } else {
                (
                    mesh.indices[t * 3] as usize,
                    mesh.indices[t * 3 + 1] as usize,
                    mesh.indices[t * 3 + 2] as usize,
                )
            };
            let (Some(v0), Some(v1), Some(v2)) = (
                mesh.vertices.get(i0),
                mesh.vertices.get(i1),
                mesh.vertices.get(i2),
            ) else {
                continue;
            };
            let p0 = transform.transform_point3(Vec3::from(v0.position));
            let p1 = transform.transform_point3(Vec3::from(v1.position));
            let p2 = transform.transform_point3(Vec3::from(v2.position));
            self.push_depth_line(p0, p1, color);
            self.push_depth_line(p1, p2, color);
            self.push_depth_line(p2, p0, color);
        }
    }
}

pub(crate) const SHADOW_MAP_SIZE: u32 = 2048;
/// Resolution of each cube face in the local (point/spot) shadow atlas (B-089).
pub const LOCAL_SHADOW_MAP_SIZE: u32 = 1024;
/// Maximum number of directional shadow cascades (B-085).
pub const MAX_SHADOW_CASCADES: usize = 3;
/// Maximum number of local lights that cast cube/spot shadows in `FrameUniforms`.
/// Separate from [`MAX_LIGHTS`] so the UBO stays well under Vulkan's 16 KiB minimum.
pub const MAX_LOCAL_SHADOW_LIGHTS: usize = 16;
/// Maximum number of cube-array layers in the local shadow atlas
/// (`MAX_LOCAL_SHADOW_LIGHTS * 6`; only the rounded capacity is actually allocated).
pub const MAX_LOCAL_SHADOW_LAYERS: usize = MAX_LOCAL_SHADOW_LIGHTS * 6;
pub(crate) const MIN_DESCRIPTOR_TEXTURES: u32 = 1024;
/// Number of frames allowed in flight simultaneously with true CPU/GPU overlap
/// (B-145). All per-frame render, depth, MSAA, shadow, local-shadow, post,
/// reflection history, GPU cull, and Hi-Z resources are double-buffered.
pub(crate) const MAX_FRAMES_IN_FLIGHT: usize = 2;

#[inline]
pub(crate) fn hash_spirv_words(words: &[u32]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &w in words {
        hash ^= w as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub(crate) struct FrameUniforms {
    pub(crate) projection: [[f32; 4]; 4],
    pub(crate) view: [[f32; 4]; 4],
    pub(crate) light_space_matrix: [[f32; 4]; 4],
    pub(crate) light_pos: [f32; 4],
    pub(crate) camera_pos: [f32; 4],
    /// x = reflections enabled, y = skybox enabled, z = cubemap skybox, w = SSR history valid
    pub(crate) reflection_params: [f32; 4],
    /// xy = viewport size, zw = inverse viewport size
    pub(crate) viewport: [f32; 4],
    pub(crate) inv_view_proj: [[f32; 4]; 4],
    /// x = local lights enabled, y = active light count, z = ACES tonemap enabled,
    /// w = prefiltered skybox IBL mip count (0 when there is no cubemap, B-090)
    pub(crate) light_params: [f32; 4],
    /// Light-space matrix per cascade (cascade 0 equals `light_space_matrix`).
    pub(crate) cascade_light_space: [[[f32; 4]; 4]; MAX_SHADOW_CASCADES],
    /// xyz = cascade split end distances from the camera, w = cascade count
    pub(crate) cascade_splits: [f32; 4],
    /// xyz = probe position, w = probe radius (0 when no baked probe)
    pub(crate) probe_position: [f32; 4],
    /// Per-light local shadow data (position, cube layers, spot/cube matrices).
    pub(crate) local_shadows: [LocalShadowUniforms; MAX_LOCAL_SHADOW_LIGHTS],
    /// x = active directional light count, y = primary shadow-casting packed index, zw = reserved
    pub(crate) dir_light_params: [f32; 4],
    /// Active directional lights (slot 0 seeded with default sun).
    pub(crate) dir_lights: [DirectionalLightUniforms; MAX_DIRECTIONAL_LIGHTS],
    /// xyz = active reflection probe proxy AABB min, w = PCC enabled (0/1) (B-137)
    pub(crate) probe_box_min: [f32; 4],
    /// xyz = active reflection probe proxy AABB max, w = reserved (B-137)
    pub(crate) probe_box_max: [f32; 4],
    /// Forward3D logarithmic Z slice params (B-147):
    /// x = near, y = far, z = Z_SLICES (0 disables clustered lookup), w = Z_SLICES / ln(far / near)
    pub(crate) cluster_params: [f32; 4],
    /// Clustered screen-space decal params (B-156):
    /// x = active decal count, y = max decals per cluster, z = decals enabled (0/1), w = reserved
    pub(crate) decal_params: [f32; 4],
}

/// Maximum number of dynamic directional lights supported by the lit shaders.
pub const MAX_DIRECTIONAL_LIGHTS: usize = 4;

/// Default sun direction vector (normalized `(30, 60, 20)` matching legacy `light_pos`).
pub const DEFAULT_SUN_POSITION: Vec3 = Vec3::new(30.0, 60.0, 20.0);

/// Default sun linear radiance color (matching legacy `sunRadiance`).
pub const DEFAULT_SUN_COLOR: [f32; 3] = [2.45, 2.38, 2.25];

/// Default sun intensity multiplier.
pub const DEFAULT_SUN_INTENSITY: f32 = 1.0;

/// One entry of the fixed-capacity directional light array uploaded to the lit shader (32 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct DirectionalLightUniforms {
    /// xyz = normalized direction toward the light, w = cast_shadows (0/1)
    pub direction: [f32; 4],
    /// rgb = linear color, w = intensity (0 disables slot)
    pub color: [f32; 4],
}

/// Dynamic directional light (sun, moon, fill light).
///
/// `direction` points **toward** the light source (matching `fit_directional_shadow_matrix`
/// and shader `L` vectors).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct DirectionalLight {
    pub direction: Vec3,
    pub color: [f32; 3],
    pub intensity: f32,
    pub cast_shadows: bool,
}

impl Default for DirectionalLight {
    fn default() -> Self {
        Self::default_sun()
    }
}

impl DirectionalLight {
    /// Default sun seeded in slot 0 so existing scenes render identically out of the box.
    #[must_use]
    pub fn default_sun() -> Self {
        Self {
            direction: DEFAULT_SUN_POSITION.normalize(),
            color: DEFAULT_SUN_COLOR,
            intensity: DEFAULT_SUN_INTENSITY,
            cast_shadows: true,
        }
    }

    /// Construct a directional light with normalized direction toward the light.
    #[must_use]
    pub fn new(direction: Vec3, color: [f32; 3], intensity: f32, cast_shadows: bool) -> Self {
        Self {
            direction: if direction.is_finite() && direction.length_squared() > 1e-12 {
                direction.normalize()
            } else {
                DEFAULT_SUN_POSITION.normalize()
            },
            color,
            intensity: if intensity.is_finite() {
                intensity.max(0.0)
            } else {
                0.0
            },
            cast_shadows,
        }
    }

    /// Normalized direction toward the light, falling back to the default sun direction.
    #[must_use]
    pub fn normalized_direction(&self) -> Vec3 {
        if self.direction.is_finite() && self.direction.length_squared() > 1e-12 {
            self.direction.normalize()
        } else {
            DEFAULT_SUN_POSITION.normalize()
        }
    }

    #[must_use]
    pub fn uniforms(&self) -> DirectionalLightUniforms {
        let dir = self.normalized_direction();
        let intensity = if self.intensity.is_finite() {
            self.intensity.max(0.0)
        } else {
            0.0
        };
        DirectionalLightUniforms {
            direction: [
                dir.x,
                dir.y,
                dir.z,
                if self.cast_shadows { 1.0 } else { 0.0 },
            ],
            color: [self.color[0], self.color[1], self.color[2], intensity],
        }
    }
}

/// Fixed-capacity table storing up to [`MAX_DIRECTIONAL_LIGHTS`] directional lights.
#[derive(Clone, Debug)]
pub struct DirectionalLightTable {
    pub lights: [Option<DirectionalLight>; MAX_DIRECTIONAL_LIGHTS],
    live: usize,
}

impl Default for DirectionalLightTable {
    fn default() -> Self {
        Self::with_default_sun()
    }
}

impl DirectionalLightTable {
    /// Empty directional light table (0 lights).
    #[must_use]
    pub fn empty() -> Self {
        Self {
            lights: [None; MAX_DIRECTIONAL_LIGHTS],
            live: 0,
        }
    }

    /// Table seeded with the default sun in slot 0.
    #[must_use]
    pub fn with_default_sun() -> Self {
        let mut lights = [None; MAX_DIRECTIONAL_LIGHTS];
        lights[0] = Some(DirectionalLight::default_sun());
        Self { lights, live: 1 }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.live
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.live == 0
    }

    pub fn add(&mut self, light: DirectionalLight) -> Option<usize> {
        let (slot, entry) = self
            .lights
            .iter_mut()
            .enumerate()
            .find(|(_, entry)| entry.is_none())?;
        *entry = Some(light);
        self.live += 1;
        Some(slot)
    }

    pub fn remove(&mut self, id: usize) -> bool {
        match self.lights.get_mut(id) {
            Some(entry @ Some(_)) => {
                *entry = None;
                self.live -= 1;
                true
            }
            _ => false,
        }
    }

    pub fn set(&mut self, id: usize, light: DirectionalLight) -> bool {
        match self.lights.get_mut(id) {
            Some(Some(slot)) => {
                *slot = light;
                true
            }
            _ => false,
        }
    }

    #[must_use]
    pub fn get(&self, id: usize) -> Option<&DirectionalLight> {
        self.lights.get(id).and_then(Option::as_ref)
    }

    #[must_use]
    pub fn entries(&self) -> Vec<(usize, DirectionalLight)> {
        self.lights
            .iter()
            .enumerate()
            .filter_map(|(i, l)| l.map(|v| (i, v)))
            .collect()
    }

    /// Returns `(packed_count, primary_packed_idx, primary_direction)` for shadow/skybox alignment.
    /// The primary light is the first active light with `cast_shadows == true`, falling back to
    /// the first active light, or `DEFAULT_SUN_POSITION.normalize()` when no directional lights exist.
    pub fn pack(
        &self,
        out: &mut [DirectionalLightUniforms; MAX_DIRECTIONAL_LIGHTS],
    ) -> (usize, usize, Vec3) {
        out.fill(DirectionalLightUniforms::default());
        let mut n = 0usize;
        let mut primary_shadow: Option<(usize, Vec3)> = None;
        let mut first_light: Option<(usize, Vec3)> = None;
        for light in self.lights.iter().flatten() {
            if n >= MAX_DIRECTIONAL_LIGHTS {
                break;
            }
            let dir = light.normalized_direction();
            out[n] = light.uniforms();
            if first_light.is_none() {
                first_light = Some((n, dir));
            }
            if light.cast_shadows && primary_shadow.is_none() {
                primary_shadow = Some((n, dir));
            }
            n += 1;
        }
        let (primary_idx, primary_dir) = primary_shadow
            .or(first_light)
            .unwrap_or((0, DEFAULT_SUN_POSITION.normalize()));
        (n, primary_idx, primary_dir)
    }
}

/// One entry of the per-light local (point/spot) shadow array in `FrameUniforms`
/// (~448 bytes; 16 lights ≈ 7 KB, total UBO stays under the 16 KB min guarantee).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct LocalShadowUniforms {
    /// xyz = light position, w = far plane (light range)
    pub(crate) position_far: [f32; 4],
    /// x = base cube-array layer, y = face count (6 point / 1 spot),
    /// z = near plane (0.1), w = enabled (0/1)
    pub(crate) params: [f32; 4],
    /// xyzw columns of the spot light-space matrix (spot only; unused for point)
    pub(crate) spot_matrix: [[f32; 4]; 4],
    /// 6 cube-face view-proj matrices (GL face conventions). For spot lights the
    /// single spot matrix is stored in `face_matrices[0]` so the shadow vertex
    /// shader has one uniform path.
    pub(crate) face_matrices: [[[f32; 4]; 4]; 6],
}

/// Default initial capacity for the dynamic GPU light storage buffer (B-141).
pub const DEFAULT_LIGHT_CAPACITY: usize = 128;

/// Maximum number of point/spot lights supported by the dynamic light storage buffer.
pub const MAX_LIGHTS: usize = 1024;

/// One entry of the fixed-capacity light array uploaded to the lit shader (64 bytes).
///
/// Encoding by light type (`direction[3]`):
/// - `0.0` = `Point`
/// - `1.0` = `Spot` (`spot[0]` = `cos(inner_cone)`, `spot[1]` = `cos(outer_cone)`)
/// - `2.0` = `Rect` (`direction[0..3]` = emitting normal, `spot[0]` = `half_width`,
///   `spot[1]` = `half_height`, `spot[2..4]` = octahedral-encoded unit `right` axis)
/// - `3.0` = `Tube` (`direction[0..3]` = unit tube axis, `spot[0]` = `half_length`,
///   `spot[1]` = `radius`)
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct LightUniforms {
    /// xyz = world-space position, w = range (<= 0 disables the slot)
    pub position: [f32; 4],
    /// rgb = linear color, w = intensity
    pub color: [f32; 4],
    /// xyz = direction / rect normal / tube axis, w = type (0=point, 1=spot, 2=rect, 3=tube)
    pub direction: [f32; 4],
    /// Type-specific parameters (spot cone cosines, rect half-extents + oct right, tube half-len + radius)
    pub spot: [f32; 4],
}

/// Kind of a local light.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum LightType {
    Point,
    Spot,
    /// Rectangular area light (emits along `direction`, spanned by `right` and `up = direction × right`).
    Rect,
    /// Cylindrical/capsule tube area light (segment along `direction` with `half_length` and `radius`).
    Tube,
}

/// Encode a unit 3D direction into 2D octahedral coordinates in `[-1, 1]^2` (Cigolle et al. 2014).
#[must_use]
pub fn encode_octahedral_dir(v: Vec3) -> [f32; 2] {
    let n = v.normalize_or_zero();
    if n == Vec3::ZERO {
        return [1.0, 0.0];
    }
    let l1 = n.x.abs() + n.y.abs() + n.z.abs();
    let mut ox = n.x / l1;
    let mut oy = n.y / l1;
    if n.z < 0.0 {
        let old_x = ox;
        let old_y = oy;
        ox = (1.0 - old_y.abs()) * if old_x >= 0.0 { 1.0 } else { -1.0 };
        oy = (1.0 - old_x.abs()) * if old_y >= 0.0 { 1.0 } else { -1.0 };
    }
    [ox, oy]
}

/// Decode 2D octahedral coordinates in `[-1, 1]^2` back into a unit 3D direction.
#[must_use]
pub fn decode_octahedral_dir(oct: [f32; 2]) -> Vec3 {
    let mut x = oct[0];
    let mut y = oct[1];
    let z = 1.0 - x.abs() - y.abs();
    if z < 0.0 {
        let old_x = x;
        let old_y = y;
        x = (1.0 - old_y.abs()) * if old_x >= 0.0 { 1.0 } else { -1.0 };
        y = (1.0 - old_x.abs()) * if old_y >= 0.0 { 1.0 } else { -1.0 };
    }
    Vec3::new(x, y, z).normalize_or_zero()
}

/// Returns the orthonormal `(normal, right, up)` basis for a rect area light.
#[must_use]
pub fn rect_light_basis(normal: Vec3, right_hint: Vec3) -> (Vec3, Vec3, Vec3) {
    let n = if normal.length_squared() > 1e-12 {
        normal.normalize()
    } else {
        Vec3::NEG_Y
    };
    let mut r = right_hint - n * right_hint.dot(n);
    if r.length_squared() <= 1e-12 {
        let fallback = if n.x.abs() < 0.9 { Vec3::X } else { Vec3::Z };
        r = fallback - n * fallback.dot(n);
    }
    let r = r.normalize_or_zero();
    let u = n.cross(r).normalize_or_zero();
    (n, r, u)
}

/// Conservative world-space bounding sphere radius used by Forward3D / Forward+ culling.
/// Returns `0.0` when `range <= 0.0` (disabled slot).
#[must_use]
pub fn light_culling_radius(light: &LightUniforms) -> f32 {
    let range = light.position[3];
    if range <= 0.0 {
        return 0.0;
    }
    let kind = light.direction[3];
    if kind > 2.5 {
        // Tube: range + half_length + radius
        range + light.spot[0].max(0.0) + light.spot[1].max(0.0)
    } else if kind > 1.5 {
        // Rect: range + half-diagonal
        let hw = light.spot[0].max(0.0);
        let hh = light.spot[1].max(0.0);
        range + hw.hypot(hh)
    } else {
        range
    }
}

/// Representative closest point on a rectangular area light to `world_pos`, plus
/// the specular representative point along reflection ray `reflect_dir` (Karis 2013).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn rect_light_representative_points(
    center: Vec3,
    normal: Vec3,
    right: Vec3,
    half_width: f32,
    half_height: f32,
    world_pos: Vec3,
    reflect_dir: Vec3,
) -> (Vec3, Vec3) {
    let (n, r, u) = rect_light_basis(normal, right);
    let hw = half_width.max(0.0);
    let hh = half_height.max(0.0);
    let d = world_pos - center;
    let du = d.dot(r).clamp(-hw, hw);
    let dv = d.dot(u).clamp(-hh, hh);
    let closest_diffuse = center + r * du + u * dv;

    let r_dot_ln = reflect_dir.dot(n);
    let spec_pt = if r_dot_ln.abs() > 1e-4 {
        let t = (center - world_pos).dot(n) / r_dot_ln;
        if t > 0.0 {
            let hit = world_pos + reflect_dir * t - center;
            let hu = hit.dot(r).clamp(-hw, hw);
            let hv = hit.dot(u).clamp(-hh, hh);
            center + r * hu + u * hv
        } else {
            closest_diffuse
        }
    } else {
        closest_diffuse
    };
    (closest_diffuse, spec_pt)
}

/// Closest point on a tube light's central line segment to `world_pos`, plus
/// Karis (2013) sphere-expanded specular representative point along `reflect_dir`.
#[must_use]
pub fn tube_light_representative_points(
    center: Vec3,
    axis: Vec3,
    half_length: f32,
    radius: f32,
    world_pos: Vec3,
    reflect_dir: Vec3,
) -> (Vec3, Vec3) {
    let dir = if axis.length_squared() > 1e-12 {
        axis.normalize()
    } else {
        Vec3::X
    };
    let hl = half_length.max(0.0);
    let rad = radius.max(0.0);
    let p0 = center - dir * hl;
    let p1 = center + dir * hl;
    let seg = p1 - p0;
    let seg_len_sq = seg.length_squared();
    let t_diff = if seg_len_sq > 1e-12 {
        ((world_pos - p0).dot(seg) / seg_len_sq).clamp(0.0, 1.0)
    } else {
        0.5
    };
    let closest_diffuse = p0 + seg * t_diff;

    let l0 = p0 - world_pos;
    let ld = seg;
    let r_dir = reflect_dir.normalize_or_zero();
    let r_dot_l0 = r_dir.dot(l0);
    let r_dot_ld = r_dir.dot(ld);
    let l0_dot_ld = l0.dot(ld);
    let denom = (ld.dot(ld) - r_dot_ld * r_dot_ld).max(1e-6);
    let t_spec = ((r_dot_l0 * r_dot_ld - l0_dot_ld) / denom).clamp(0.0, 1.0);
    let closest_on_seg = l0 + ld * t_spec;
    let center_to_ray = closest_on_seg.dot(r_dir) * r_dir - closest_on_seg;
    let c2r_len = center_to_ray.length();
    let spec_offset = center_to_ray * (rad / c2r_len.max(1e-4)).clamp(0.0, 1.0);
    let spec_pt = world_pos + closest_on_seg + spec_offset;
    (closest_diffuse, spec_pt)
}

/// A point, spot, rect area, or tube area light in the renderer's dynamic light buffer.
#[derive(Copy, Clone, Debug)]
pub struct Light {
    pub kind: LightType,
    pub position: Vec3,
    pub color: [f32; 3],
    pub intensity: f32,
    pub range: f32,
    pub direction: Vec3,
    /// Half-angle of the fully lit cone, in radians (Spot).
    pub inner_cone: f32,
    /// Half-angle of the falloff edge, in radians (Spot).
    pub outer_cone: f32,
    /// Local right axis for rectangular area lights (orthogonalized against `direction`).
    pub right: Vec3,
    /// Half-width along `right` for `LightType::Rect`.
    pub half_width: f32,
    /// Half-height along `up = direction × right` for `LightType::Rect`.
    pub half_height: f32,
    /// Half-length along `direction` for `LightType::Tube`.
    pub half_length: f32,
    /// Tube radius for `LightType::Tube`.
    pub radius: f32,
}

impl Default for Light {
    fn default() -> Self {
        Self {
            kind: LightType::Point,
            position: Vec3::ZERO,
            color: [1.0, 1.0, 1.0],
            intensity: 1.0,
            range: 10.0,
            direction: Vec3::new(0.0, -1.0, 0.0),
            inner_cone: 0.785,
            outer_cone: 1.047,
            right: Vec3::X,
            half_width: 1.0,
            half_height: 1.0,
            half_length: 1.0,
            radius: 0.1,
        }
    }
}

impl Light {
    #[must_use]
    pub fn point(position: Vec3, color: [f32; 3], intensity: f32, range: f32) -> Self {
        Self {
            kind: LightType::Point,
            position,
            color,
            intensity,
            range,
            ..Self::default()
        }
    }

    #[must_use]
    pub fn spot(
        position: Vec3,
        color: [f32; 3],
        intensity: f32,
        range: f32,
        direction: Vec3,
        inner_cone: f32,
        outer_cone: f32,
    ) -> Self {
        Self {
            kind: LightType::Spot,
            position,
            color,
            intensity,
            range,
            direction,
            inner_cone,
            outer_cone,
            ..Self::default()
        }
    }

    /// Rectangular area light centered at `position`, emitting along `normal`,
    /// spanned horizontally by `right` (`width × height` total dimensions).
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn rect(
        position: Vec3,
        color: [f32; 3],
        intensity: f32,
        range: f32,
        normal: Vec3,
        right: Vec3,
        width: f32,
        height: f32,
    ) -> Self {
        let (n, r, _) = rect_light_basis(normal, right);
        Self {
            kind: LightType::Rect,
            position,
            color,
            intensity,
            range,
            direction: n,
            right: r,
            half_width: (width * 0.5).max(0.01),
            half_height: (height * 0.5).max(0.01),
            ..Self::default()
        }
    }

    /// Cylindrical/capsule tube area light centered at `position`, oriented along
    /// `axis` with total `length` and cross-section `radius`.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn tube(
        position: Vec3,
        color: [f32; 3],
        intensity: f32,
        range: f32,
        axis: Vec3,
        length: f32,
        radius: f32,
    ) -> Self {
        let dir = if axis.length_squared() > 1e-12 {
            axis.normalize()
        } else {
            Vec3::X
        };
        Self {
            kind: LightType::Tube,
            position,
            color,
            intensity,
            range,
            direction: dir,
            half_length: (length * 0.5).max(0.0),
            radius: radius.max(0.01),
            ..Self::default()
        }
    }

    #[must_use]
    pub fn uniforms(&self) -> LightUniforms {
        let dir = if self.direction.length_squared() > 1e-12 {
            self.direction.normalize()
        } else {
            Vec3::new(0.0, -1.0, 0.0)
        };
        let (type_id, spot) = match self.kind {
            LightType::Point => (0.0, [self.inner_cone.cos(), self.outer_cone.cos(), 0.0, 0.0]),
            LightType::Spot => (1.0, [self.inner_cone.cos(), self.outer_cone.cos(), 0.0, 0.0]),
            LightType::Rect => {
                let (_, r, _) = rect_light_basis(dir, self.right);
                let oct = encode_octahedral_dir(r);
                (
                    2.0,
                    [
                        self.half_width.max(0.0),
                        self.half_height.max(0.0),
                        oct[0],
                        oct[1],
                    ],
                )
            }
            LightType::Tube => (
                3.0,
                [self.half_length.max(0.0), self.radius.max(0.0), 0.0, 0.0],
            ),
        };
        LightUniforms {
            position: [
                self.position.x,
                self.position.y,
                self.position.z,
                self.range,
            ],
            color: [self.color[0], self.color[1], self.color[2], self.intensity],
            direction: [dir.x, dir.y, dir.z, type_id],
            spot,
        }
    }
}

/// CPU-side bookkeeping for the dynamic light storage buffer.
#[derive(Debug, Default)]
pub struct LightTable {
    pub(crate) lights: Vec<Option<Light>>,
    pub(crate) live: usize,
}

impl LightTable {
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            lights: vec![None; capacity],
            live: 0,
        }
    }

    pub fn capacity(&self) -> usize {
        self.lights.len()
    }

    pub fn len(&self) -> usize {
        self.live
    }

    pub fn is_empty(&self) -> bool {
        self.live == 0
    }

    /// Adds a light, returning its slot index or `None` when the table is full.
    pub fn add(&mut self, light: Light) -> Option<usize> {
        let slot = self.lights.iter().position(Option::is_none)?;
        self.lights[slot] = Some(light);
        self.live += 1;
        Some(slot)
    }

    pub fn remove(&mut self, id: usize) -> bool {
        match self.lights.get_mut(id) {
            Some(entry @ Some(_)) => {
                *entry = None;
                self.live -= 1;
                true
            }
            _ => false,
        }
    }

    pub fn get(&self, id: usize) -> Option<&Light> {
        self.lights.get(id).and_then(Option::as_ref)
    }

    pub fn set_transform(&mut self, id: usize, position: Vec3, direction: Vec3) -> bool {
        match self.lights.get_mut(id) {
            Some(Some(light)) => {
                light.position = position;
                light.direction = direction;
                true
            }
            _ => false,
        }
    }

    /// Writes the active lights densely into `out` in slot order.
    pub fn pack(&self, out: &mut [LightUniforms]) -> usize {
        out.fill(LightUniforms::default());
        let mut n = 0;
        for light in self.lights.iter().flatten() {
            if n >= out.len() {
                break;
            }
            out[n] = light.uniforms();
            n += 1;
        }
        n
    }
}

/// Default initial capacity for the dynamic GPU decal storage buffer (B-156).
pub const DEFAULT_DECAL_CAPACITY: usize = 64;

/// Maximum number of oriented box decals supported by the dynamic decal SSBO (B-156).
pub const MAX_DECALS: usize = 256;

/// Opaque handle to a screen-space decal registered in [`DecalTable`] / [`crate::renderer::Renderer`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct DecalId(pub usize);

impl DecalId {
    /// Raw slot index in the decal table.
    #[inline]
    #[must_use]
    pub fn index(self) -> usize {
        self.0
    }
}

/// Blending mode applied when compositing a screen-space decal onto the surface (B-156).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum DecalBlendMode {
    /// Standard linear alpha blend (`mix(surface, decal, weight)`).
    #[default]
    Alpha,
    /// Multiplicative tint (`mix(surface, surface * decal, weight)`).
    Multiply,
    /// Additive glow/scorch highlight (`surface + decal * weight`).
    Additive,
}

impl DecalBlendMode {
    /// Numeric shader identifier matching `shaders/vulkan.frag`.
    #[inline]
    #[must_use]
    pub fn as_shader_id(self) -> f32 {
        match self {
            DecalBlendMode::Alpha => 0.0,
            DecalBlendMode::Multiply => 1.0,
            DecalBlendMode::Additive => 2.0,
        }
    }
}

/// GPU-ready oriented box decal record uploaded to the dynamic `DecalBuffer` SSBO (192 bytes, std430).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct DecalUniforms {
    /// Maps world space into decal local unit-cube space `[-0.5, 0.5]^3`.
    pub inv_model: [[f32; 4]; 4],
    /// Maps decal local unit-cube space into world space.
    pub model: [[f32; 4]; 4],
    /// Linear RGBA albedo tint and base opacity.
    pub albedo: [f32; 4],
    /// x = target roughness, y = roughness blend `[0, 1]`, z = normal strength `[0, 1]`, w = blend mode id
    pub params: [f32; 4],
    /// xyz = world center, w = world bounding sphere radius (`<= 0` disables slot)
    pub bounds: [f32; 4],
    /// x = edge fade width `[0, 0.5]`, yzw = reserved
    pub extra: [f32; 4],
}

/// CPU-side description of an oriented box screen-space decal (B-156).
///
/// The decal occupies the transformed unit cube `[-0.5, 0.5]^3`, projects along
/// local `-Z` (matching surfaces whose normal faces local `+Z`), and maps UV
/// coordinates linearly from `local.xy + 0.5`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct DecalDesc {
    /// World transform of the decal box (position, rotation, and scale = box dimensions).
    pub transform: Mat4,
    /// Linear RGB color tint and alpha opacity (`a` in `[0, 1]`).
    pub albedo: [f32; 4],
    /// Target surface roughness in `[0.04, 1.0]`.
    pub roughness: f32,
    /// Blend weight for roughness override in `[0, 1]` (`0` leaves surface unchanged).
    pub roughness_blend: f32,
    /// Blend weight for normal orientation toward the decal projection face in `[0, 1]`.
    pub normal_strength: f32,
    /// Albedo blending mode.
    pub blend_mode: DecalBlendMode,
    /// Smooth border falloff width near the unit-cube edge (`[0, 0.5]`).
    pub edge_fade: f32,
    /// Enables or disables this decal without removing its slot.
    pub enabled: bool,
}

impl Default for DecalDesc {
    fn default() -> Self {
        Self {
            transform: Mat4::IDENTITY,
            albedo: [1.0, 1.0, 1.0, 1.0],
            roughness: 0.85,
            roughness_blend: 0.0,
            normal_strength: 0.0,
            blend_mode: DecalBlendMode::Alpha,
            edge_fade: 0.1,
            enabled: true,
        }
    }
}

impl DecalDesc {
    /// Construct a default alpha-blended decal at `transform` with linear RGBA `albedo`.
    #[must_use]
    pub fn new(transform: Mat4, albedo: [f32; 4]) -> Self {
        Self {
            transform,
            albedo,
            ..Self::default()
        }
    }

    /// World-space bounding sphere `(center, radius)` enclosing the oriented box.
    #[must_use]
    pub fn bounding_sphere(&self) -> (Vec3, f32) {
        let center = self.transform.w_axis.truncate();
        let ex = self.transform.x_axis.truncate().length_squared();
        let ey = self.transform.y_axis.truncate().length_squared();
        let ez = self.transform.z_axis.truncate().length_squared();
        let radius = 0.5 * (ex + ey + ez).sqrt();
        (center, if radius.is_finite() { radius } else { 0.0 })
    }

    /// Pack into GPU-ready [`DecalUniforms`]. Disabled or singular boxes get `bounds[3] = 0.0`.
    #[must_use]
    pub fn uniforms(&self) -> DecalUniforms {
        let (center, radius) = self.bounding_sphere();
        let det = self.transform.determinant();
        if !self.enabled || det.abs() <= 1e-10 || radius <= 1e-6 {
            return DecalUniforms::default();
        }
        let inv = self.transform.inverse();
        DecalUniforms {
            inv_model: inv.to_cols_array_2d(),
            model: self.transform.to_cols_array_2d(),
            albedo: [
                self.albedo[0].max(0.0),
                self.albedo[1].max(0.0),
                self.albedo[2].max(0.0),
                self.albedo[3].clamp(0.0, 1.0),
            ],
            params: [
                self.roughness.clamp(0.04, 1.0),
                self.roughness_blend.clamp(0.0, 1.0),
                self.normal_strength.clamp(0.0, 1.0),
                self.blend_mode.as_shader_id(),
            ],
            bounds: [center.x, center.y, center.z, radius],
            extra: [self.edge_fade.clamp(0.0, 0.5), 0.0, 0.0, 0.0],
        }
    }
}

/// Projects a world-space point into decal UV space `[0, 1]^2` if it lies inside
/// the oriented unit cube `[-0.5, 0.5]^3`. Returns `None` outside the box.
#[must_use]
pub fn project_point_to_decal(world_pos: Vec3, inv_model: &Mat4) -> Option<[f32; 2]> {
    let local = inv_model.transform_point3(world_pos);
    if !local.is_finite()
        || local.x.abs() > 0.5
        || local.y.abs() > 0.5
        || local.z.abs() > 0.5
    {
        return None;
    }
    Some([local.x + 0.5, local.y + 0.5])
}

/// Pure CPU reference for `applyDecals` in `shaders/vulkan.frag`.
/// Returns `(blended_albedo, blended_roughness, effective_weight)`.
#[must_use]
pub fn evaluate_decal_blend(
    surface_albedo: [f32; 3],
    surface_roughness: f32,
    desc: &DecalDesc,
    world_pos: Vec3,
    surface_normal: Vec3,
) -> ([f32; 3], f32, f32) {
    if !desc.enabled || desc.transform.determinant().abs() <= 1e-10 {
        return (surface_albedo, surface_roughness, 0.0);
    }
    let inv = desc.transform.inverse();
    let local = inv.transform_point3(world_pos);
    if !local.is_finite()
        || local.x.abs() > 0.5
        || local.y.abs() > 0.5
        || local.z.abs() > 0.5
    {
        return (surface_albedo, surface_roughness, 0.0);
    }
    let max_coord = local.x.abs().max(local.y.abs()).max(local.z.abs());
    let edge_dist = (0.5 - max_coord).max(0.0);
    let fade_w = desc.edge_fade.clamp(0.0, 0.5);
    let edge_alpha = if fade_w > 1e-5 {
        let t = (edge_dist / fade_w).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    } else {
        1.0
    };
    let decal_fwd = desc.transform.z_axis.truncate().normalize_or_zero();
    let n_dot = surface_normal.normalize_or_zero().dot(decal_fwd);
    let angle_fade = if n_dot <= 0.0 {
        0.0
    } else {
        let t = (n_dot / 0.25).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let w = (desc.albedo[3].clamp(0.0, 1.0) * edge_alpha * angle_fade).clamp(0.0, 1.0);
    let out_albedo = match desc.blend_mode {
        DecalBlendMode::Alpha => [
            surface_albedo[0] * (1.0 - w) + desc.albedo[0].max(0.0) * w,
            surface_albedo[1] * (1.0 - w) + desc.albedo[1].max(0.0) * w,
            surface_albedo[2] * (1.0 - w) + desc.albedo[2].max(0.0) * w,
        ],
        DecalBlendMode::Multiply => [
            surface_albedo[0] * (1.0 - w + desc.albedo[0].max(0.0) * w),
            surface_albedo[1] * (1.0 - w + desc.albedo[1].max(0.0) * w),
            surface_albedo[2] * (1.0 - w + desc.albedo[2].max(0.0) * w),
        ],
        DecalBlendMode::Additive => [
            surface_albedo[0] + desc.albedo[0].max(0.0) * w,
            surface_albedo[1] + desc.albedo[1].max(0.0) * w,
            surface_albedo[2] + desc.albedo[2].max(0.0) * w,
        ],
    };
    let rw = (desc.roughness_blend.clamp(0.0, 1.0) * w).clamp(0.0, 1.0);
    let out_roughness = (surface_roughness * (1.0 - rw) + desc.roughness.clamp(0.04, 1.0) * rw)
        .clamp(0.04, 1.0);
    (out_albedo, out_roughness, w)
}

/// CPU-side bookkeeping table for the dynamic clustered decal storage buffer (B-156).
#[derive(Debug, Default)]
pub struct DecalTable {
    pub(crate) decals: Vec<Option<DecalDesc>>,
    pub(crate) live: usize,
}

impl DecalTable {
    /// Create a decal table with fixed slot capacity (clamped to at least `1`).
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            decals: vec![None; capacity.max(1)],
            live: 0,
        }
    }

    #[must_use]
    pub fn capacity(&self) -> usize {
        self.decals.len()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.live
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.live == 0
    }

    /// Add a decal, returning its stable [`DecalId`] or `None` when full.
    pub fn add(&mut self, desc: DecalDesc) -> Option<DecalId> {
        let slot = self.decals.iter().position(Option::is_none)?;
        self.decals[slot] = Some(desc);
        self.live += 1;
        Some(DecalId(slot))
    }

    /// Remove a decal by id. Returns `true` if a live decal was removed.
    pub fn remove(&mut self, id: DecalId) -> bool {
        match self.decals.get_mut(id.0) {
            Some(entry @ Some(_)) => {
                *entry = None;
                self.live -= 1;
                true
            }
            _ => false,
        }
    }

    /// Look up a live decal descriptor by id.
    #[must_use]
    pub fn get(&self, id: DecalId) -> Option<&DecalDesc> {
        self.decals.get(id.0).and_then(Option::as_ref)
    }

    /// Update a live decal's world transform. Returns `true` if found.
    pub fn set_transform(&mut self, id: DecalId, transform: Mat4) -> bool {
        match self.decals.get_mut(id.0) {
            Some(Some(d)) => {
                d.transform = transform;
                true
            }
            _ => false,
        }
    }

    /// Replace a live decal's full descriptor. Returns `true` if found.
    pub fn set_desc(&mut self, id: DecalId, desc: DecalDesc) -> bool {
        match self.decals.get_mut(id.0) {
            Some(Some(d)) => {
                *d = desc;
                true
            }
            _ => false,
        }
    }

    /// Pack live decals densely into `out` and return the packed count.
    pub fn pack(&self, out: &mut [DecalUniforms]) -> usize {
        out.fill(DecalUniforms::default());
        let mut n = 0;
        for decal in self.decals.iter().flatten() {
            if n >= out.len() {
                break;
            }
            out[n] = decal.uniforms();
            n += 1;
        }
        n
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub(crate) struct MaterialUniforms {
    // x = metallicFactor, y = roughnessFactor, z = opacity, w = alphaCutoff (< 0 disables cutout)
    pub(crate) pbr_params: [f32; 4],
    // xy = uvScale, zw = uvOffset
    pub(crate) uv_transform: [f32; 4],
    // x = hasAlbedo, y = hasNormal, z = hasRoughness, w = hasMetallic
    pub(crate) map_flags: [f32; 4],
    // x = parallaxEnabled, y = parallaxScale, z = hasHeight, w = hasEmissive
    pub(crate) parallax_params: [f32; 4],
    // rgb = linear emissiveFactor, w = unlit (0.0 or 1.0)
    pub(crate) emissive_params: [f32; 4],
    // x = hasAo, y = aoStrength, zw = reserved
    pub(crate) ao_params: [f32; 4],
    // x = clearcoatFactor, y = clearcoatRoughness, z = hasClearcoatNormal, w = reserved (B-142)
    pub(crate) clearcoat_params: [f32; 4],
    // rgb = sheenColor, w = sheenRoughness (B-142)
    pub(crate) sheen_params: [f32; 4],
    // x = transmissionFactor, y = ior (default 1.5), zw = reserved (B-142)
    pub(crate) transmission_params: [f32; 4],
}

impl Default for MaterialUniforms {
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

#[inline]
pub(crate) fn extract_camera_world_pos(view: &[[f32; 4]; 4]) -> [f32; 4] {
    let m = Mat4::from_cols_array_2d(view);
    if m.determinant().abs() > 1e-12 {
        let p = m.inverse().w_axis;
        [p.x, p.y, p.z, 1.0]
    } else {
        [0.0, 0.0, 0.0, 1.0]
    }
}

/// Vulkan clip conversion used by `shaders/vulkan.vert` (Y flip + Z remap).
pub(crate) fn vulkan_clip_matrix() -> Mat4 {
    Mat4::from_cols(
        glam::Vec4::X,
        -glam::Vec4::Y,
        glam::Vec4::new(0.0, 0.0, 0.5, 0.0),
        glam::Vec4::new(0.0, 0.0, 0.5, 1.0),
    )
}

/// Cube-face forward/up vectors following the GL cube map convention (+X, -X, +Y, -Y, +Z, -Z).
pub(crate) fn cube_face_dir_up(face: usize) -> (Vec3, Vec3) {
    const DIRS: [(Vec3, Vec3); 6] = [
        (Vec3::X, Vec3::new(0.0, -1.0, 0.0)),
        (Vec3::NEG_X, Vec3::new(0.0, -1.0, 0.0)),
        (Vec3::Y, Vec3::new(0.0, 0.0, 1.0)),
        (Vec3::NEG_Y, Vec3::new(0.0, 0.0, -1.0)),
        (Vec3::Z, Vec3::new(0.0, -1.0, 0.0)),
        (Vec3::NEG_Z, Vec3::new(0.0, -1.0, 0.0)),
    ];
    DIRS[face.min(5)]
}

/// A stable up vector perpendicular to a spot light direction.
pub(crate) fn spot_up_for_direction(dir: Vec3) -> Vec3 {
    let up = if dir.x.abs() < 0.9 {
        Vec3::X
    } else {
        Vec3::Y
    };
    (up - dir * up.dot(dir)).normalize_or_zero()
}

/// Inverse of the Vulkan view-projection used to reconstruct world positions for SSR.
pub(crate) fn reflection_inv_view_proj(projection: &[[f32; 4]; 4], view: &[[f32; 4]; 4]) -> Mat4 {
    let view_proj = vulkan_clip_matrix()
        * Mat4::from_cols_array_2d(projection)
        * Mat4::from_cols_array_2d(view);
    if view_proj.determinant().abs() > 1e-12 {
        view_proj.inverse()
    } else {
        Mat4::IDENTITY
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub(crate) struct PushConstants {
    pub(crate) model: [[f32; 4]; 4],
    pub(crate) normal_cols: [[f32; 4]; 3],
    pub(crate) material_diffuse: [f32; 4],
}

#[inline]
pub(crate) fn compute_normal_matrix_cols(model: Mat4) -> [[f32; 4]; 3] {
    compute_normal_matrix_cols_pub(model)
}

/// Public alias of the internal `compute_normal_matrix_cols` helper for the Metal backend, which
/// mirrors the Vulkan per-mesh normal-matrix computation.
#[inline]
pub fn compute_normal_matrix_cols_public(model: Mat4) -> [[f32; 4]; 3] {
    compute_normal_matrix_cols_pub(model)
}

pub(crate) fn compute_normal_matrix_cols_pub(model: Mat4) -> [[f32; 4]; 3] {
    let m3 = Mat3::from_mat4(model);
    let det = m3.determinant();
    let nm = if det.abs() > 1e-8 {
        m3.inverse().transpose()
    } else {
        Mat3::IDENTITY
    };
    let cols = nm.to_cols_array_2d();
    [
        [cols[0][0], cols[0][1], cols[0][2], 0.0],
        [cols[1][0], cols[1][1], cols[1][2], 0.0],
        [cols[2][0], cols[2][1], cols[2][2], 0.0],
    ]
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub(crate) struct SkyboxPushConstants {
    pub(crate) params: [f32; 4],
}

pub(crate) const SKYBOX_CUBE_VERTICES: [[f32; 3]; 8] = [
    [-1.0, -1.0, 1.0],
    [1.0, -1.0, 1.0],
    [1.0, 1.0, 1.0],
    [-1.0, 1.0, 1.0],
    [-1.0, -1.0, -1.0],
    [1.0, -1.0, -1.0],
    [1.0, 1.0, -1.0],
    [-1.0, 1.0, -1.0],
];

pub(crate) const SKYBOX_CUBE_INDICES: [u32; 36] = [
    0, 1, 2, 2, 3, 0, // +Z
    5, 4, 7, 7, 6, 5, // -Z
    4, 0, 3, 3, 7, 4, // -X
    1, 5, 6, 6, 2, 1, // +X
    3, 2, 6, 6, 7, 3, // +Y
    4, 5, 1, 1, 0, 4, // -Y
];

/// Unit cube vertex positions and triangle indices used for skybox rendering.
pub fn skybox_cube_geometry() -> (&'static [[f32; 3]; 8], &'static [u32; 36]) {
    (&SKYBOX_CUBE_VERTICES, &SKYBOX_CUBE_INDICES)
}

/// Stable generational handle referencing a mesh registered with `Renderer`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct MeshId {
    pub(crate) index: u32,
    pub(crate) generation: u32,
}

impl MeshId {
    #[inline]
    pub fn index(self) -> usize {
        self.index as usize
    }

    #[inline]
    pub fn generation(self) -> u32 {
        self.generation
    }
}

/// Color space used when uploading RGBA8 textures to the GPU.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum TextureColorSpace {
    /// sRGB-encoded color data (e.g., albedo/diffuse maps).
    #[default]
    Srgb,
    /// Linear non-color data (e.g., normal, roughness, metallic maps).
    Linear,
}

impl TextureColorSpace {
    #[inline]
    pub(crate) fn vk_format(self) -> vk::Format {
        match self {
            TextureColorSpace::Srgb => vk::Format::R8G8B8A8_SRGB,
            TextureColorSpace::Linear => vk::Format::R8G8B8A8_UNORM,
        }
    }
}

/// Stable generational handle referencing a GPU texture registered with `Renderer`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct TextureId {
    pub(crate) index: u32,
    pub(crate) generation: u32,
}

impl TextureId {
    #[inline]
    pub fn index(self) -> usize {
        self.index as usize
    }

    #[inline]
    pub fn generation(self) -> u32 {
        self.generation
    }
}

/// Texture sampler filtering configuration.
///
/// Anisotropy is automatically clamped to `[1.0, device_max_anisotropy]` (or `1.0`
/// when `sampler_anisotropy` is unsupported). `mip_lod_bias` is clamped to
/// `[-device_max_lod_bias, device_max_lod_bias]`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SamplerConfig {
    /// Requested anisotropic filtering level (`1.0` disables anisotropy; typical `1.0..=16.0`).
    pub anisotropy: f32,
    /// Mipmap LOD bias applied during texture sampling (negative = sharper, positive = blurrier).
    pub mip_lod_bias: f32,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self {
            anisotropy: 16.0,
            mip_lod_bias: 0.0,
        }
    }
}

impl SamplerConfig {
    /// Clamp `anisotropy` and `mip_lod_bias` safely against device limits.
    pub fn clamp_to_limits(
        self,
        anisotropy_supported: bool,
        max_anisotropy: f32,
        max_lod_bias: f32,
    ) -> Self {
        let max_a = if anisotropy_supported && max_anisotropy.is_finite() {
            max_anisotropy.max(1.0)
        } else {
            1.0
        };
        let max_b = if max_lod_bias.is_finite() {
            max_lod_bias.max(0.0)
        } else {
            0.0
        };
        let anisotropy = if self.anisotropy.is_finite() {
            self.anisotropy.clamp(1.0, max_a)
        } else {
            1.0
        };
        let mip_lod_bias = if self.mip_lod_bias.is_finite() {
            self.mip_lod_bias.clamp(-max_b, max_b)
        } else {
            0.0
        };
        Self {
            anisotropy,
            mip_lod_bias,
        }
    }
}

/// Stable generational handle referencing a PBR material registered with `Renderer`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct MaterialId {
    pub(crate) index: u32,
    pub(crate) generation: u32,
}

impl MaterialId {
    #[inline]
    pub fn index(self) -> usize {
        self.index as usize
    }

    #[inline]
    pub fn generation(self) -> u32 {
        self.generation
    }
}

/// Runtime PBR material descriptor referencing live `TextureId` handles.
///
/// `metallic_factor` and `roughness_factor` act as **multipliers** when their
/// corresponding linear textures are bound.
#[derive(Clone, Debug, PartialEq)]
pub struct MaterialDesc {
    pub name: String,
    pub diffuse: [f32; 3],
    /// Albedo/diffuse texture (`TextureColorSpace::Srgb`).
    pub albedo_texture: Option<TextureId>,
    /// Tangent-space normal map (`TextureColorSpace::Linear`).
    pub normal_texture: Option<TextureId>,
    /// Roughness map (`TextureColorSpace::Linear`, green channel).
    pub roughness_texture: Option<TextureId>,
    /// Metallic map (`TextureColorSpace::Linear`, blue channel).
    pub metallic_texture: Option<TextureId>,
    /// Optional height/displacement map (`TextureColorSpace::Linear`, red channel).
    pub height_texture: Option<TextureId>,
    /// Enable tangent-space parallax occlusion mapping when `height_texture` is bound.
    pub parallax_enabled: bool,
    pub metallic_factor: f32,
    pub roughness_factor: f32,
    pub opacity: f32,
    pub alpha_mode: AlphaMode,
    /// Render both front and back faces without backface culling.
    pub double_sided: bool,
    pub uv_scale: [f32; 2],
    pub uv_offset: [f32; 2],
    /// Linear RGB emissive radiance multiplier (B-135).
    pub emissive_factor: [f32; 3],
    /// Optional sRGB emissive texture multiplied with `emissive_factor` (B-135).
    pub emissive_texture: Option<TextureId>,
    /// Optional linear ambient occlusion texture (red channel) (B-135).
    pub ao_texture: Option<TextureId>,
    /// Render material unlit (`albedo + emissive`) (B-135).
    pub unlit: bool,
    /// Dielectric clear coat layer weight in `[0.0, 1.0]` (B-142).
    pub clearcoat_factor: f32,
    /// Clear coat lobe roughness in `[0.0, 1.0]` (B-142).
    pub clearcoat_roughness: f32,
    /// Optional tangent-space clear coat normal map (`TextureColorSpace::Linear`) (B-142).
    pub clearcoat_normal_texture: Option<TextureId>,
    /// Microfiber sheen RGB tint color (B-142).
    pub sheen_color: [f32; 3],
    /// Microfiber sheen roughness in `[0.0, 1.0]` (B-142).
    pub sheen_roughness: f32,
    /// Dielectric transmission / refraction weight in `[0.0, 1.0]` (B-142).
    pub transmission_factor: f32,
    /// Index of refraction (default `1.5`) (B-142).
    pub ior: f32,
}

impl Default for MaterialDesc {
    fn default() -> Self {
        Self {
            name: String::new(),
            diffuse: [0.8, 0.8, 0.8],
            albedo_texture: None,
            normal_texture: None,
            roughness_texture: None,
            metallic_texture: None,
            height_texture: None,
            parallax_enabled: false,
            metallic_factor: 0.0,
            roughness_factor: 0.85,
            opacity: 1.0,
            alpha_mode: AlphaMode::Opaque,
            double_sided: false,
            uv_scale: [1.0, 1.0],
            uv_offset: [0.0, 0.0],
            emissive_factor: [0.0, 0.0, 0.0],
            emissive_texture: None,
            ao_texture: None,
            unlit: false,
            clearcoat_factor: 0.0,
            clearcoat_roughness: 0.0,
            clearcoat_normal_texture: None,
            sheen_color: [0.0, 0.0, 0.0],
            sheen_roughness: 0.0,
            transmission_factor: 0.0,
            ior: crate::common::DEFAULT_IOR,
        }
    }
}

/// Backend-ready PBR material parameters with resolved texture slot indices.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ResolvedMaterial {
    pub diffuse: [f32; 3],
    pub albedo_slot: Option<usize>,
    pub normal_slot: Option<usize>,
    pub roughness_slot: Option<usize>,
    pub metallic_slot: Option<usize>,
    pub height_slot: Option<usize>,
    pub emissive_slot: Option<usize>,
    pub ao_slot: Option<usize>,
    pub clearcoat_normal_slot: Option<usize>,
    pub parallax_enabled: bool,
    pub metallic_factor: f32,
    pub roughness_factor: f32,
    pub opacity: f32,
    pub alpha_mode: AlphaMode,
    pub double_sided: bool,
    pub uv_scale: [f32; 2],
    pub uv_offset: [f32; 2],
    pub emissive_factor: [f32; 3],
    pub unlit: bool,
    pub clearcoat_factor: f32,
    pub clearcoat_roughness: f32,
    pub sheen_color: [f32; 3],
    pub sheen_roughness: f32,
    pub transmission_factor: f32,
    pub ior: f32,
}

impl ResolvedMaterial {
    pub(crate) fn to_uniforms(&self) -> MaterialUniforms {
        let alpha_cutoff = match self.alpha_mode {
            AlphaMode::Mask(c) => c,
            AlphaMode::Opaque | AlphaMode::Blend => -1.0,
        };
        let has_height = self.height_slot.is_some();
        MaterialUniforms {
            pbr_params: [
                self.metallic_factor.clamp(0.0, 1.0),
                self.roughness_factor.clamp(0.04, 1.0),
                self.opacity.clamp(0.0, 1.0),
                alpha_cutoff,
            ],
            uv_transform: [
                self.uv_scale[0],
                self.uv_scale[1],
                self.uv_offset[0],
                self.uv_offset[1],
            ],
            map_flags: [
                if self.albedo_slot.is_some() { 1.0 } else { 0.0 },
                if self.normal_slot.is_some() { 1.0 } else { 0.0 },
                if self.roughness_slot.is_some() {
                    1.0
                } else {
                    0.0
                },
                if self.metallic_slot.is_some() {
                    1.0
                } else {
                    0.0
                },
            ],
            parallax_params: [
                if self.parallax_enabled && has_height {
                    1.0
                } else {
                    0.0
                },
                crate::common::DEFAULT_PARALLAX_SCALE,
                if has_height { 1.0 } else { 0.0 },
                if self.emissive_slot.is_some() {
                    1.0
                } else {
                    0.0
                },
            ],
            emissive_params: [
                self.emissive_factor[0].max(0.0),
                self.emissive_factor[1].max(0.0),
                self.emissive_factor[2].max(0.0),
                if self.unlit { 1.0 } else { 0.0 },
            ],
            ao_params: [if self.ao_slot.is_some() { 1.0 } else { 0.0 }, 1.0, 0.0, 0.0],
            clearcoat_params: [
                self.clearcoat_factor.clamp(0.0, 1.0),
                self.clearcoat_roughness.clamp(0.0, 1.0),
                if self.clearcoat_normal_slot.is_some() {
                    1.0
                } else {
                    0.0
                },
                0.0,
            ],
            sheen_params: [
                self.sheen_color[0].max(0.0),
                self.sheen_color[1].max(0.0),
                self.sheen_color[2].max(0.0),
                self.sheen_roughness.clamp(0.0, 1.0),
            ],
            transmission_params: [
                self.transmission_factor.clamp(0.0, 1.0),
                if self.ior.is_finite() && self.ior > 0.0 {
                    self.ior.clamp(1.0, 3.0)
                } else {
                    crate::common::DEFAULT_IOR
                },
                0.0,
                0.0,
            ],
        }
    }

    pub(crate) fn to_material_diffuse(&self) -> [f32; 4] {
        [
            self.diffuse[0],
            self.diffuse[1],
            self.diffuse[2],
            if self.albedo_slot.is_some() { 1.0 } else { 0.0 },
        ]
    }
}

/// CPU-side generational table backing runtime PBR materials and texture-removal fallback.
#[derive(Clone, Debug)]
pub(crate) struct MaterialTable {
    pub(crate) slots: SlotTable,
    pub(crate) records: Vec<Option<MaterialDesc>>,
}

impl MaterialTable {
    pub(crate) fn from_initial(records: Vec<Option<MaterialDesc>>) -> Self {
        let len = records.len();
        let mut slots = SlotTable::new(len);
        for (i, rec) in records.iter().enumerate() {
            if rec.is_none() {
                slots.alive[i] = false;
                slots.free.push(i as u32);
            }
        }
        Self { slots, records }
    }

    pub(crate) fn alloc(&mut self, desc: MaterialDesc) -> (usize, u32, bool) {
        let (slot_idx, generation, reused) = self.slots.alloc();
        if reused {
            self.records[slot_idx] = Some(desc);
        } else {
            self.records.push(Some(desc));
        }
        (slot_idx, generation, reused)
    }

    pub(crate) fn rollback_alloc(&mut self, slot_idx: usize, generation: u32) {
        let _ = self.slots.free_slot(slot_idx as u32, generation);
        if let Some(rec) = self.records.get_mut(slot_idx) {
            *rec = None;
        }
    }

    pub(crate) fn validate(&self, id: MaterialId) -> Option<usize> {
        self.slots.validate(id.index, id.generation)
    }

    pub(crate) fn get(&self, slot_idx: usize) -> Option<&MaterialDesc> {
        self.records.get(slot_idx).and_then(|r| r.as_ref())
    }

    pub(crate) fn update(&mut self, id: MaterialId, desc: MaterialDesc) -> Option<usize> {
        let slot_idx = self.validate(id)?;
        self.records[slot_idx] = Some(desc);
        Some(slot_idx)
    }

    pub(crate) fn remove(&mut self, id: MaterialId) -> Option<usize> {
        let slot_idx = self.slots.free_slot(id.index, id.generation)?;
        self.records[slot_idx] = None;
        Some(slot_idx)
    }

    pub(crate) fn find_by_name(&self, name: &str) -> Option<MaterialId> {
        for (i, rec) in self.records.iter().enumerate() {
            if self.slots.alive.get(i).copied().unwrap_or(false) {
                if let Some(mat) = rec {
                    if mat.name == name {
                        return Some(MaterialId {
                            index: i as u32,
                            generation: self.slots.generations[i],
                        });
                    }
                }
            }
        }
        None
    }

    /// Clear any references to `removed_tid` across all live materials.
    /// Returns `(material_slot_idx, cleared_albedo)` for every modified material.
    pub(crate) fn strip_texture(&mut self, removed_tid: TextureId) -> Vec<(usize, bool)> {
        let mut modified = Vec::new();
        for (i, rec_opt) in self.records.iter_mut().enumerate() {
            if !self.slots.alive.get(i).copied().unwrap_or(false) {
                continue;
            }
            let Some(mat) = rec_opt.as_mut() else {
                continue;
            };
            let mut changed = false;
            let mut cleared_albedo = false;
            if mat.albedo_texture == Some(removed_tid) {
                mat.albedo_texture = None;
                changed = true;
                cleared_albedo = true;
            }
            if mat.normal_texture == Some(removed_tid) {
                mat.normal_texture = None;
                changed = true;
            }
            if mat.roughness_texture == Some(removed_tid) {
                mat.roughness_texture = None;
                changed = true;
            }
            if mat.metallic_texture == Some(removed_tid) {
                mat.metallic_texture = None;
                changed = true;
            }
            if mat.height_texture == Some(removed_tid) {
                mat.height_texture = None;
                changed = true;
            }
            if mat.emissive_texture == Some(removed_tid) {
                mat.emissive_texture = None;
                changed = true;
            }
            if mat.ao_texture == Some(removed_tid) {
                mat.ao_texture = None;
                changed = true;
            }
            if changed {
                modified.push((i, cleared_albedo));
            }
        }
        modified
    }
}

#[derive(Clone, Debug)]
pub(crate) struct SlotTable {
    pub(crate) generations: Vec<u32>,
    pub(crate) alive: Vec<bool>,
    pub(crate) free: Vec<u32>,
}

impl SlotTable {
    pub(crate) fn new(initial_len: usize) -> Self {
        Self {
            generations: vec![0; initial_len],
            alive: vec![true; initial_len],
            free: Vec::new(),
        }
    }

    pub(crate) fn alloc(&mut self) -> (usize, u32, bool) {
        if let Some(idx) = self.free.pop() {
            let i = idx as usize;
            self.alive[i] = true;
            (i, self.generations[i], true)
        } else {
            let i = self.generations.len();
            self.generations.push(0);
            self.alive.push(true);
            (i, 0, false)
        }
    }

    pub(crate) fn validate(&self, index: u32, generation: u32) -> Option<usize> {
        let i = index as usize;
        if i < self.alive.len() && self.alive[i] && self.generations[i] == generation {
            Some(i)
        } else {
            None
        }
    }

    pub(crate) fn free_slot(&mut self, index: u32, generation: u32) -> Option<usize> {
        let i = self.validate(index, generation)?;
        self.alive[i] = false;
        self.generations[i] = self.generations[i].wrapping_add(1);
        self.free.push(index);
        Some(i)
    }

    pub(crate) fn alive_count(&self) -> usize {
        self.alive.iter().filter(|&&a| a).count()
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub(crate) struct InstanceData {
    pub(crate) model: [[f32; 4]; 4],
}

impl InstanceData {
    #[inline]
    pub(crate) fn from_mat4(m: Mat4) -> Self {
        Self {
            model: m.to_cols_array_2d(),
        }
    }
}

/// std430-aligned 4-bone skinning influence entry uploaded to the Vulkan SSBO (`B-096`).
///
/// Widens [`crate::common::VertexSkinInfluence::joints`] from `u16` to `u32` so
/// plain GLSL 450 works without `VK_KHR_16bit_storage` / `VK_KHR_shader_float16_int8`.
/// Size is 32 bytes (16-byte aligned, zero padding).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuSkinInfluence {
    pub joints: [u32; crate::common::SKIN_INFLUENCES_PER_VERTEX],
    pub weights: [f32; crate::common::SKIN_INFLUENCES_PER_VERTEX],
}

impl Default for GpuSkinInfluence {
    fn default() -> Self {
        Self {
            joints: [0; crate::common::SKIN_INFLUENCES_PER_VERTEX],
            weights: [1.0, 0.0, 0.0, 0.0],
        }
    }
}

impl From<crate::common::VertexSkinInfluence> for GpuSkinInfluence {
    #[inline]
    fn from(v: crate::common::VertexSkinInfluence) -> Self {
        Self {
            joints: [
                v.joints[0] as u32,
                v.joints[1] as u32,
                v.joints[2] as u32,
                v.joints[3] as u32,
            ],
            weights: v.weights,
        }
    }
}

/// Pack portable [`crate::common::VertexSkinInfluence`] entries into std430 GPU records.
pub fn pack_skin_influences(
    influences: &[crate::common::VertexSkinInfluence],
) -> Vec<GpuSkinInfluence> {
    influences.iter().copied().map(GpuSkinInfluence::from).collect()
}

/// Pack per-skin joint palettes into a contiguous `mat4` array padded with
/// `Mat4::IDENTITY` to `MAX_SKIN_JOINTS` entries per skin slot.
///
/// Returns `(packed_matrices, palette_joint_counts)`.
pub fn pack_skin_palettes(
    palettes: &[Vec<Mat4>],
) -> (Vec<[[f32; 4]; 4]>, Vec<u32>) {
    let max_joints = crate::common::MAX_SKIN_JOINTS;
    if palettes.is_empty() {
        return (
            vec![Mat4::IDENTITY.to_cols_array_2d(); max_joints],
            Vec::new(),
        );
    }
    let mut packed = Vec::with_capacity(palettes.len() * max_joints);
    let mut counts = Vec::with_capacity(palettes.len());
    for palette in palettes {
        let len = palette.len().min(max_joints);
        counts.push(len as u32);
        for &m in &palette[..len] {
            packed.push(m.to_cols_array_2d());
        }
        for _ in len..max_joints {
            packed.push(Mat4::IDENTITY.to_cols_array_2d());
        }
    }
    (packed, counts)
}

/// Encode skeletal skinning metadata into the unused `.w` components of
/// `PushConstants::normal_cols` so `PushConstants` stays exactly 128 bytes.
///
/// - When `skin` is `None`: clears `.w` to `0.0` (unskinned fast path).
/// - When `skin` is `Some((palette_base, influence_offset, base_vertex, joint_count))`:
///   - `cols[0][3] = (palette_base + 1) as f32`
///   - `cols[1][3] = (influence_offset as i64 - base_vertex as i64) as f32`
///   - `cols[2][3] = joint_count as f32`
#[inline]
pub fn encode_skin_push_cols(
    mut base_normal_cols: [[f32; 4]; 3],
    skin: Option<(u32, u32, u32, u32)>,
) -> [[f32; 4]; 3] {
    match skin {
        None => {
            base_normal_cols[0][3] = 0.0;
            base_normal_cols[1][3] = 0.0;
            base_normal_cols[2][3] = 0.0;
        }
        Some((palette_base, influence_offset, base_vertex, joint_count)) => {
            base_normal_cols[0][3] = (palette_base + 1) as f32;
            base_normal_cols[1][3] = (influence_offset as i64 - base_vertex as i64) as f32;
            base_normal_cols[2][3] = joint_count as f32;
        }
    }
    base_normal_cols
}

/// std430-aligned per-vertex morph target delta uploaded to the Vulkan SSBO (`B-158`).
///
/// Size is 48 bytes (16-byte aligned, zero padding).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuMorphDelta {
    /// xyz = position delta, w = reserved
    pub position: [f32; 4],
    /// xyz = normal delta, w = reserved
    pub normal: [f32; 4],
    /// xyz = tangent delta, w = reserved
    pub tangent: [f32; 4],
}

impl From<crate::common::MorphTargetDelta> for GpuMorphDelta {
    #[inline]
    fn from(d: crate::common::MorphTargetDelta) -> Self {
        Self {
            position: [d.position[0], d.position[1], d.position[2], 0.0],
            normal: [d.normal[0], d.normal[1], d.normal[2], 0.0],
            tangent: [d.tangent[0], d.tangent[1], d.tangent[2], 0.0],
        }
    }
}

/// std140-aligned per-mesh morph dispatch parameters bound via `UNIFORM_BUFFER_DYNAMIC` (`B-158`).
///
/// Size is 32 bytes; each mesh slot in the buffer is padded to
/// `minUniformBufferOffsetAlignment`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuMorphParams {
    /// x = target_count (0 disables morphing), y = vertex_count, z = base_vertex, w = delta_base
    pub params: [u32; 4],
    /// x = weight_base, yzw = reserved
    pub extra: [u32; 4],
}

/// Pack a slice of [`crate::common::MorphTarget`]s into a flat target-major
/// [`GpuMorphDelta`] array (`target_index * vertex_count + vertex_index`).
pub fn pack_morph_deltas(targets: &[crate::common::MorphTarget]) -> (Vec<GpuMorphDelta>, u32, u32) {
    let target_count = targets.len();
    let vertex_count = targets
        .first()
        .map(|t| t.deltas.len())
        .unwrap_or(0);
    if target_count == 0 || vertex_count == 0 {
        return (Vec::new(), 0, 0);
    }
    let mut out = Vec::with_capacity(target_count * vertex_count);
    for target in targets {
        let len = target.deltas.len().min(vertex_count);
        for d in &target.deltas[..len] {
            out.push(GpuMorphDelta::from(*d));
        }
        for _ in len..vertex_count {
            out.push(GpuMorphDelta::default());
        }
    }
    (out, target_count as u32, vertex_count as u32)
}

pub(crate) struct SceneGpuInit {
    pub(crate) mesh_infos: Vec<MeshRenderInfo>,
    pub(crate) texture_by_key: HashMap<(String, TextureColorSpace), usize>,
    pub(crate) texture_names: Vec<Option<String>>,
}

#[derive(Clone)]
pub(crate) struct DecodedRgba {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) pixels: Vec<u8>,
}

pub(crate) fn collect_texture_color_spaces<'a>(materials: &'a [Material]) -> HashMap<&'a str, (bool, bool)> {
    let mut usage: HashMap<&'a str, (bool, bool)> = HashMap::new();
    let mut mark = |name: &'a str, cs: TextureColorSpace| {
        if name.is_empty() || name == "DEFAULT_BLANK_TEXTURE.png" {
            return;
        }
        let entry = usage.entry(name).or_insert((false, false));
        match cs {
            TextureColorSpace::Srgb => entry.0 = true,
            TextureColorSpace::Linear => entry.1 = true,
        }
    };
    for mat in materials {
        mark(&mat.diffuse_texname, TextureColorSpace::Srgb);
        mark(&mat.normal_texname, TextureColorSpace::Linear);
        mark(&mat.roughness_texname, TextureColorSpace::Linear);
        mark(&mat.metallic_texname, TextureColorSpace::Linear);
        mark(&mat.height_texname, TextureColorSpace::Linear);
        mark(&mat.emissive_texname, TextureColorSpace::Srgb);
        mark(&mat.ao_texname, TextureColorSpace::Linear);
        mark(&mat.clearcoat_normal_texname, TextureColorSpace::Linear);
    }
    usage
}

pub(crate) type PlannedTextureUploads = (
    Vec<DecodedRgba>,
    Vec<TextureColorSpace>,
    HashMap<(String, TextureColorSpace), usize>,
    Vec<Option<String>>,
);

pub(crate) fn plan_scene_texture_uploads(
    scene: &Scene,
    decoded_images: Vec<Option<DecodedRgba>>,
) -> PlannedTextureUploads {
    let usage = collect_texture_color_spaces(&scene.materials);
    let mut texture_inputs: Vec<DecodedRgba> = Vec::with_capacity(decoded_images.len() + 1);
    let mut texture_color_spaces: Vec<TextureColorSpace> =
        Vec::with_capacity(decoded_images.len() + 1);
    let mut texture_names: Vec<Option<String>> = Vec::with_capacity(decoded_images.len() + 1);
    let mut texture_by_key: HashMap<(String, TextureColorSpace), usize> =
        HashMap::with_capacity(decoded_images.len());

    texture_inputs.push(DecodedRgba {
        width: 1,
        height: 1,
        pixels: vec![255, 255, 255, 255],
    });
    texture_color_spaces.push(TextureColorSpace::Srgb);
    texture_names.push(Some("__default_white__".to_string()));

    for (img, decoded_opt) in scene.images.iter().zip(decoded_images) {
        let Some(decoded) = decoded_opt else {
            continue;
        };
        let (needs_srgb, needs_linear) = usage
            .get(img.name.as_str())
            .copied()
            .unwrap_or((true, false));
        // If unreferenced by any material, still upload once as Srgb.
        let (emit_srgb, emit_linear) = if !needs_srgb && !needs_linear {
            (true, false)
        } else {
            (needs_srgb, needs_linear)
        };
        if emit_srgb && emit_linear {
            let srgb_idx = texture_inputs.len();
            texture_inputs.push(decoded.clone());
            texture_color_spaces.push(TextureColorSpace::Srgb);
            texture_names.push(Some(img.name.clone()));
            texture_by_key.insert((img.name.clone(), TextureColorSpace::Srgb), srgb_idx);

            let lin_idx = texture_inputs.len();
            texture_inputs.push(decoded);
            texture_color_spaces.push(TextureColorSpace::Linear);
            texture_names.push(Some(img.name.clone()));
            texture_by_key.insert((img.name.clone(), TextureColorSpace::Linear), lin_idx);
        } else if emit_linear {
            let lin_idx = texture_inputs.len();
            texture_inputs.push(decoded);
            texture_color_spaces.push(TextureColorSpace::Linear);
            texture_names.push(Some(img.name.clone()));
            texture_by_key.insert((img.name.clone(), TextureColorSpace::Linear), lin_idx);
        } else {
            let srgb_idx = texture_inputs.len();
            texture_inputs.push(decoded);
            texture_color_spaces.push(TextureColorSpace::Srgb);
            texture_names.push(Some(img.name.clone()));
            texture_by_key.insert((img.name.clone(), TextureColorSpace::Srgb), srgb_idx);
        }
    }

    (
        texture_inputs,
        texture_color_spaces,
        texture_by_key,
        texture_names,
    )
}

pub(crate) fn build_initial_material_records(
    materials: &[Material],
    texture_by_key: &HashMap<(String, TextureColorSpace), usize>,
    texture_slots: &SlotTable,
) -> Vec<Option<MaterialDesc>> {
    let lookup_id = |name: &str, cs: TextureColorSpace| -> Option<TextureId> {
        if name.is_empty() || name == "DEFAULT_BLANK_TEXTURE.png" {
            return None;
        }
        let &idx = texture_by_key.get(&(name.to_string(), cs))?;
        let gen = *texture_slots.generations.get(idx)?;
        Some(TextureId {
            index: idx as u32,
            generation: gen,
        })
    };
    materials
        .iter()
        .map(|mat| {
            Some(MaterialDesc {
                name: mat.name.clone(),
                diffuse: mat.diffuse,
                albedo_texture: lookup_id(&mat.diffuse_texname, TextureColorSpace::Srgb),
                normal_texture: lookup_id(&mat.normal_texname, TextureColorSpace::Linear),
                roughness_texture: lookup_id(&mat.roughness_texname, TextureColorSpace::Linear),
                metallic_texture: lookup_id(&mat.metallic_texname, TextureColorSpace::Linear),
                height_texture: lookup_id(&mat.height_texname, TextureColorSpace::Linear),
                parallax_enabled: mat.parallax_enabled,
                metallic_factor: mat.metallic_factor,
                roughness_factor: mat.roughness_factor,
                opacity: mat.opacity,
                alpha_mode: mat.alpha_mode,
                double_sided: mat.double_sided,
                uv_scale: mat.uv_scale,
                uv_offset: mat.uv_offset,
                emissive_factor: mat.emissive_factor,
                emissive_texture: lookup_id(&mat.emissive_texname, TextureColorSpace::Srgb),
                ao_texture: lookup_id(&mat.ao_texname, TextureColorSpace::Linear),
                unlit: mat.unlit,
                clearcoat_factor: mat.clearcoat_factor,
                clearcoat_roughness: mat.clearcoat_roughness,
                clearcoat_normal_texture: lookup_id(
                    &mat.clearcoat_normal_texname,
                    TextureColorSpace::Linear,
                ),
                sheen_color: mat.sheen_color,
                sheen_roughness: mat.sheen_roughness,
                transmission_factor: mat.transmission_factor,
                ior: mat.ior,
            })
        })
        .collect()
}

pub(crate) fn validate_mesh_indices(mesh: &Mesh) -> Result<(), RendererError> {
    let vlen = mesh.vertices.len();
    if let Some(&bad_idx) = mesh.indices.iter().find(|&&idx| (idx as usize) >= vlen) {
        return Err(RendererError::VulkanError(format!(
            "mesh '{}' has out-of-bounds vertex index {} (vertices: {})",
            mesh.name, bad_idx, vlen
        )));
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub(crate) struct MeshRenderInfo {
    pub first_index: u32,
    pub index_count: u32,
    pub texture_index: usize,
    pub material_index: Option<usize>,
    pub alpha_mode: AlphaMode,
    pub double_sided: bool,
    pub material_diffuse: [f32; 4],
    pub alive: bool,
    pub has_custom_buffers: bool,
    /// Index ranges of the generated LOD levels (coarsest first) in the shared index buffer.
    pub lod_ranges: Vec<(u32, u32)>,
}

impl MeshRenderInfo {
    /// Returns `true` when this mesh should be rasterized without backface culling
    /// (`double_sided`, alpha-cutout `Mask`, or alpha-blended `Blend`).
    #[inline]
    pub(crate) fn is_double_sided(&self) -> bool {
        self.double_sided || self.alpha_mode != AlphaMode::Opaque
    }
}

#[doc(hidden)]
impl Default for RenderStats {
    fn default() -> Self {
        Self {
            visible_objects: 0,
            total_objects: 0,
            culled_objects: 0,
            draw_calls: 0,
            visible_triangles: 0,
            cpu_frame_ms: 0.0,
            shadow_pass_rendered: false,
            reflections_pass_rendered: false,
            ray_tracing_active: false,
            msaa_samples: 0,
            active_lights: 0,
            forward_plus: false,
            shadow_cascades: 0,
            hdr_target: false,
            reflection_probes: 0,
            lod_selections: 0,
            auto_batches: 0,
            local_shadow_lights: 0,
            post_passes: default_post_chain()
                .into_iter()
                .map(|node| node.pass)
                .collect(),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct RenderStats {
    pub visible_objects: usize,
    pub total_objects: usize,
    pub culled_objects: usize,
    pub draw_calls: usize,
    pub visible_triangles: usize,
    pub cpu_frame_ms: f64,
    pub shadow_pass_rendered: bool,
    pub reflections_pass_rendered: bool,
    pub ray_tracing_active: bool,
    pub msaa_samples: u32,
    pub active_lights: usize,
    pub shadow_cascades: u32,
    pub hdr_target: bool,
    pub reflection_probes: usize,
    /// Number of meshes drawn with a generated LOD level instead of full resolution.
    pub lod_selections: usize,
    /// Number of material batches drawn with automatic GPU instancing.
    pub auto_batches: usize,
    /// Forward+ tile light culling was active (Vulkan path with local lights).
    pub forward_plus: bool,
    /// Number of local (point/spot) lights that rendered shadow faces this frame (B-089).
    pub local_shadow_lights: usize,
    /// Compositor passes that actually ran, in execution order (B-091).
    pub post_passes: Vec<PostPass>,
}

#[derive(Debug)]
pub enum RendererError {
    EmptySceneError,
    ImageLoadingError(image::ImageError),
    ShaderError(ShaderError),
    VulkanError(String),
}

impl From<vk::Result> for RendererError {
    fn from(err: vk::Result) -> Self {
        RendererError::VulkanError(format!("Vulkan error: {:?}", err))
    }
}

impl From<ShaderError> for RendererError {
    fn from(err: ShaderError) -> Self {
        RendererError::ShaderError(err)
    }
}

impl From<image::ImageError> for RendererError {
    fn from(err: image::ImageError) -> Self {
        RendererError::ImageLoadingError(err)
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum SwapchainExtentAction {
    SkipZero,
    Keep,
    Recreate(u32, u32),
}

#[inline]
pub(crate) fn classify_swapchain_extent(
    swapchain_dirty: bool,
    current_extent: vk::Extent2D,
    requested_width: u32,
    requested_height: u32,
) -> SwapchainExtentAction {
    if requested_width == 0 || requested_height == 0 {
        return SwapchainExtentAction::SkipZero;
    }
    if swapchain_dirty
        || requested_width != current_extent.width
        || requested_height != current_extent.height
    {
        SwapchainExtentAction::Recreate(requested_width, requested_height)
    } else {
        SwapchainExtentAction::Keep
    }
}

/// Handle to a baked reflection probe (B-087).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct ReflectionProbeId(pub(crate) usize);

impl ReflectionProbeId {
    #[must_use]
    pub fn index(&self) -> usize {
        self.0
    }
}

