// Copyright(C) 2016-2026 Chris Liebert

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::CString;
use std::fs;
use std::io::{Error, ErrorKind};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

use ash::vk;
use bytemuck::{Pod, Zeroable};
use frustum_query::frustum::Frustum;
use glam::{Mat3, Mat4, Vec3};
use raw_window_handle::{HasDisplayHandle, HasWindowHandle, RawDisplayHandle, RawWindowHandle};

use crate::backend::{BackendKind, RendererBackend};
use crate::camera::Camera;
use crate::common::{
    calculate_bounding_sphere, generate_pbr_vertices, AlphaMode, BoundingSphere, Material, Mesh,
    VertexPbr,
};
#[cfg(feature = "sqlite")]
use crate::dbloader::DBLoader;
use crate::dbloader::{decode_image_blob, decode_image_bytes};
use crate::display::{Display, DisplayRendererGuard};
use crate::heightfield::Heightfield;
use crate::scene::Scene;
use crate::scenegraph::{pick_scene_ray, CullBvh, CullScratch, Ray, RayHit, SceneGraph};
use crate::shader::{Shader, ShaderError};

const OVERLAY_VERT_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/shaders/overlay.vert.spv"));
const LIGHT_CULL_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/shaders/vulkan_light_cull.comp.spv"));
const OVERLAY_FRAG_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/shaders/overlay.frag.spv"));
const BLOOM_DOWNSAMPLE_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/shaders/bloom_downsample.comp.spv"));
const BLOOM_BLUR_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/shaders/bloom_blur.comp.spv"));
const SSAO_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/shaders/ssao.comp.spv"));
const POST_COMPOSITE_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/shaders/post_composite.comp.spv"));
const VULKAN_OIT_FRAG_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/shaders/vulkan_oit.frag.spv"));
const INITIAL_OVERLAY_VERTEX_CAP: usize = 4096;

/// Vertex format for unlit editor overlays (world grid, selection wireframes, gizmos).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable)]
pub struct OverlayVertex {
    pub position: [f32; 3],
    pub color: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct OverlayPushConstants {
    view_proj: [[f32; 4]; 4],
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

const SHADOW_MAP_SIZE: u32 = 2048;
/// Resolution of each cube face in the local (point/spot) shadow atlas (B-089).
pub const LOCAL_SHADOW_MAP_SIZE: u32 = 1024;
/// Maximum number of directional shadow cascades (B-085).
pub const MAX_SHADOW_CASCADES: usize = 3;
/// Maximum number of cube-array layers in the local shadow atlas
/// (`MAX_LIGHTS * 6`; only the rounded capacity is actually allocated).
pub const MAX_LOCAL_SHADOW_LAYERS: usize = MAX_LIGHTS * 6;
const MIN_DESCRIPTOR_TEXTURES: u32 = 1024;
const MAX_FRAMES_IN_FLIGHT: usize = 2;

#[inline]
fn hash_spirv_words(words: &[u32]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &w in words {
        hash ^= w as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct FrameUniforms {
    projection: [[f32; 4]; 4],
    view: [[f32; 4]; 4],
    light_space_matrix: [[f32; 4]; 4],
    light_pos: [f32; 4],
    camera_pos: [f32; 4],
    /// x = reflections enabled, y = skybox enabled, z = cubemap skybox, w = SSR history valid
    reflection_params: [f32; 4],
    /// xy = viewport size, zw = inverse viewport size
    viewport: [f32; 4],
    inv_view_proj: [[f32; 4]; 4],
    /// x = local lights enabled, y = active light count, z = ACES tonemap enabled,
    /// w = prefiltered skybox IBL mip count (0 when there is no cubemap, B-090)
    light_params: [f32; 4],
    lights: [LightUniforms; MAX_LIGHTS],
    /// Light-space matrix per cascade (cascade 0 equals `light_space_matrix`).
    cascade_light_space: [[[f32; 4]; 4]; MAX_SHADOW_CASCADES],
    /// xyz = cascade split end distances from the camera, w = cascade count
    cascade_splits: [f32; 4],
    /// xyz = probe position, w = probe radius (0 when no baked probe)
    probe_position: [f32; 4],
    /// Per-light local shadow data (position, cube layers, spot/cube matrices).
    local_shadows: [LocalShadowUniforms; MAX_LIGHTS],
}

/// One entry of the per-light local (point/spot) shadow array in `FrameUniforms`
/// (~448 bytes; 16 lights ≈ 7 KB, total UBO stays under the 16 KB min guarantee).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct LocalShadowUniforms {
    /// xyz = light position, w = far plane (light range)
    position_far: [f32; 4],
    /// x = base cube-array layer, y = face count (6 point / 1 spot),
    /// z = near plane (0.1), w = enabled (0/1)
    params: [f32; 4],
    /// xyzw columns of the spot light-space matrix (spot only; unused for point)
    spot_matrix: [[f32; 4]; 4],
    /// 6 cube-face view-proj matrices (GL face conventions). For spot lights the
    /// single spot matrix is stored in `face_matrices[0]` so the shadow vertex
    /// shader has one uniform path.
    face_matrices: [[[f32; 4]; 4]; 6],
}

/// Maximum number of point/spot lights supported by the lit shader.
pub const MAX_LIGHTS: usize = 16;

/// One entry of the fixed-capacity light array uploaded to the lit shader (64 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct LightUniforms {
    /// xyz = world-space position, w = range (<= 0 disables the slot)
    pub position: [f32; 4],
    /// rgb = linear color, w = intensity
    pub color: [f32; 4],
    /// xyz = spot direction, w = type (0 = point, 1 = spot)
    pub direction: [f32; 4],
    /// x = cos(inner cone), y = cos(outer cone)
    pub spot: [f32; 4],
}

/// Kind of a local light.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum LightType {
    Point,
    Spot,
}

/// A point or spot light in the renderer's fixed-capacity light array.
#[derive(Copy, Clone, Debug)]
pub struct Light {
    pub kind: LightType,
    pub position: Vec3,
    pub color: [f32; 3],
    pub intensity: f32,
    pub range: f32,
    pub direction: Vec3,
    /// Half-angle of the fully lit cone, in radians.
    pub inner_cone: f32,
    /// Half-angle of the falloff edge, in radians.
    pub outer_cone: f32,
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
        }
    }

    #[must_use]
    pub fn uniforms(&self) -> LightUniforms {
        let dir = if self.direction.length_squared() > 1e-12 {
            self.direction.normalize()
        } else {
            Vec3::new(0.0, -1.0, 0.0)
        };
        LightUniforms {
            position: [
                self.position.x,
                self.position.y,
                self.position.z,
                self.range,
            ],
            color: [self.color[0], self.color[1], self.color[2], self.intensity],
            direction: [
                dir.x,
                dir.y,
                dir.z,
                if self.kind == LightType::Spot {
                    1.0
                } else {
                    0.0
                },
            ],
            spot: [self.inner_cone.cos(), self.outer_cone.cos(), 0.0, 0.0],
        }
    }
}

/// CPU-side bookkeeping for the fixed-capacity light array.
#[derive(Debug, Default)]
pub struct LightTable {
    lights: Vec<Option<Light>>,
    live: usize,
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

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct MaterialUniforms {
    // x = metallicFactor, y = roughnessFactor, z = opacity, w = alphaCutoff (< 0 disables cutout)
    pbr_params: [f32; 4],
    // xy = uvScale, zw = uvOffset
    uv_transform: [f32; 4],
    // x = hasAlbedo, y = hasNormal, z = hasRoughness, w = hasMetallic
    map_flags: [f32; 4],
    // x = parallaxEnabled, y = parallaxScale, z = hasHeight, w = reserved
    parallax_params: [f32; 4],
}

impl Default for MaterialUniforms {
    fn default() -> Self {
        Self {
            pbr_params: [0.0, 0.85, 1.0, -1.0],
            uv_transform: [1.0, 1.0, 0.0, 0.0],
            map_flags: [0.0, 0.0, 0.0, 0.0],
            parallax_params: [0.0, crate::common::DEFAULT_PARALLAX_SCALE, 0.0, 0.0],
        }
    }
}

#[inline]
fn extract_camera_world_pos(view: &[[f32; 4]; 4]) -> [f32; 4] {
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
fn cube_face_dir_up(face: usize) -> (Vec3, Vec3) {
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
fn spot_up_for_direction(dir: Vec3) -> Vec3 {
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
struct PushConstants {
    model: [[f32; 4]; 4],
    normal_cols: [[f32; 4]; 3],
    material_diffuse: [f32; 4],
}

#[inline]
fn compute_normal_matrix_cols(model: Mat4) -> [[f32; 4]; 3] {
    compute_normal_matrix_cols_pub(model)
}

/// Public alias of [`compute_normal_matrix_cols`] for the Metal backend, which
/// mirrors the Vulkan per-mesh normal-matrix computation.
#[inline]
pub fn compute_normal_matrix_cols_public(model: Mat4) -> [[f32; 4]; 3] {
    compute_normal_matrix_cols_pub(model)
}

fn compute_normal_matrix_cols_pub(model: Mat4) -> [[f32; 4]; 3] {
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
struct SkyboxPushConstants {
    params: [f32; 4],
}

const SKYBOX_CUBE_VERTICES: [[f32; 3]; 8] = [
    [-1.0, -1.0, 1.0],
    [1.0, -1.0, 1.0],
    [1.0, 1.0, 1.0],
    [-1.0, 1.0, 1.0],
    [-1.0, -1.0, -1.0],
    [1.0, -1.0, -1.0],
    [1.0, 1.0, -1.0],
    [-1.0, 1.0, -1.0],
];

const SKYBOX_CUBE_INDICES: [u32; 36] = [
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
    index: u32,
    generation: u32,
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
    index: u32,
    generation: u32,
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

/// Stable generational handle referencing a PBR material registered with `Renderer`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct MaterialId {
    index: u32,
    generation: u32,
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
    pub uv_scale: [f32; 2],
    pub uv_offset: [f32; 2],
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
            uv_scale: [1.0, 1.0],
            uv_offset: [0.0, 0.0],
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
    pub parallax_enabled: bool,
    pub metallic_factor: f32,
    pub roughness_factor: f32,
    pub opacity: f32,
    pub alpha_mode: AlphaMode,
    pub uv_scale: [f32; 2],
    pub uv_offset: [f32; 2],
}

impl ResolvedMaterial {
    fn to_uniforms(&self) -> MaterialUniforms {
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
struct MaterialTable {
    slots: SlotTable,
    records: Vec<Option<MaterialDesc>>,
}

impl MaterialTable {
    fn from_initial(records: Vec<Option<MaterialDesc>>) -> Self {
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

    fn alloc(&mut self, desc: MaterialDesc) -> (usize, u32, bool) {
        let (slot_idx, generation, reused) = self.slots.alloc();
        if reused {
            self.records[slot_idx] = Some(desc);
        } else {
            self.records.push(Some(desc));
        }
        (slot_idx, generation, reused)
    }

    fn rollback_alloc(&mut self, slot_idx: usize, generation: u32) {
        let _ = self.slots.free_slot(slot_idx as u32, generation);
        if let Some(rec) = self.records.get_mut(slot_idx) {
            *rec = None;
        }
    }

    fn validate(&self, id: MaterialId) -> Option<usize> {
        self.slots.validate(id.index, id.generation)
    }

    fn get(&self, slot_idx: usize) -> Option<&MaterialDesc> {
        self.records.get(slot_idx).and_then(|r| r.as_ref())
    }

    fn update(&mut self, id: MaterialId, desc: MaterialDesc) -> Option<usize> {
        let slot_idx = self.validate(id)?;
        self.records[slot_idx] = Some(desc);
        Some(slot_idx)
    }

    fn remove(&mut self, id: MaterialId) -> Option<usize> {
        let slot_idx = self.slots.free_slot(id.index, id.generation)?;
        self.records[slot_idx] = None;
        Some(slot_idx)
    }

    fn find_by_name(&self, name: &str) -> Option<MaterialId> {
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
    fn strip_texture(&mut self, removed_tid: TextureId) -> Vec<(usize, bool)> {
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
            if changed {
                modified.push((i, cleared_albedo));
            }
        }
        modified
    }
}

#[derive(Clone, Debug)]
struct SlotTable {
    generations: Vec<u32>,
    alive: Vec<bool>,
    free: Vec<u32>,
}

impl SlotTable {
    fn new(initial_len: usize) -> Self {
        Self {
            generations: vec![0; initial_len],
            alive: vec![true; initial_len],
            free: Vec::new(),
        }
    }

    fn alloc(&mut self) -> (usize, u32, bool) {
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

    fn validate(&self, index: u32, generation: u32) -> Option<usize> {
        let i = index as usize;
        if i < self.alive.len() && self.alive[i] && self.generations[i] == generation {
            Some(i)
        } else {
            None
        }
    }

    fn free_slot(&mut self, index: u32, generation: u32) -> Option<usize> {
        let i = self.validate(index, generation)?;
        self.alive[i] = false;
        self.generations[i] = self.generations[i].wrapping_add(1);
        self.free.push(index);
        Some(i)
    }

    fn alive_count(&self) -> usize {
        self.alive.iter().filter(|&&a| a).count()
    }
}

struct GpuMeshBuffer {
    vertex_buffer: vk::Buffer,
    vertex_memory: vk::DeviceMemory,
    index_buffer: vk::Buffer,
    index_memory: vk::DeviceMemory,
}

struct GpuInstanceBuffer {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    count: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct InstanceData {
    model: [[f32; 4]; 4],
}

impl InstanceData {
    #[inline]
    fn from_mat4(m: Mat4) -> Self {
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

struct RetiredBuffer {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
}

struct RetiredTexture {
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    descriptor_sets: [vk::DescriptorSet; MAX_FRAMES_IN_FLIGHT],
}

struct RetiredMaterial {
    ubo_buffer: vk::Buffer,
    ubo_memory: vk::DeviceMemory,
    descriptor_sets: [vk::DescriptorSet; MAX_FRAMES_IN_FLIGHT],
}

struct SceneGpuInit {
    mesh_infos: Vec<MeshRenderInfo>,
    texture_by_key: HashMap<(String, TextureColorSpace), usize>,
    texture_names: Vec<Option<String>>,
}

fn collect_texture_color_spaces<'a>(materials: &'a [Material]) -> HashMap<&'a str, (bool, bool)> {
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
    }
    usage
}

fn plan_scene_texture_uploads(
    scene: &Scene,
    decoded_images: Vec<Option<DecodedRgba>>,
) -> (
    Vec<DecodedRgba>,
    Vec<TextureColorSpace>,
    HashMap<(String, TextureColorSpace), usize>,
    Vec<Option<String>>,
) {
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

fn build_initial_material_records(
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
                uv_scale: mat.uv_scale,
                uv_offset: mat.uv_offset,
            })
        })
        .collect()
}

fn validate_mesh_indices(mesh: &Mesh) -> Result<(), RendererError> {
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
    pub material_diffuse: [f32; 4],
    pub alive: bool,
    pub has_custom_buffers: bool,
    /// Index ranges of the generated LOD levels (coarsest first) in the shared index buffer.
    pub lod_ranges: Vec<(u32, u32)>,
}

struct VulkanMaterial {
    ubo_buffer: vk::Buffer,
    ubo_memory: vk::DeviceMemory,
    descriptor_sets: [vk::DescriptorSet; MAX_FRAMES_IN_FLIGHT],
}

#[derive(Clone)]
struct VulkanTexture {
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    descriptor_sets: [vk::DescriptorSet; MAX_FRAMES_IN_FLIGHT],
}

#[derive(Clone)]
struct VulkanCubemap {
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    sampler: vk::Sampler,
    descriptor_sets: [vk::DescriptorSet; MAX_FRAMES_IN_FLIGHT],
    /// Mip levels present in `image` (base + prefiltered IBL chain, B-090).
    mip_levels: u32,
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

/// One node of the post-processing compositor chain (B-091).
///
/// The chain is an ordered `Vec<PassNode>`; each node names the pass to run and
/// whether it is currently active. Inactive nodes stay in the chain (and in
/// their position) but are skipped, so runtime toggles never reorder the frame.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PassNode {
    /// Which compositor pass this node executes.
    pub pass: PostPass,
    /// When false the node is skipped even though it stays in the chain.
    pub enabled: bool,
}

impl PassNode {
    /// A node for `pass`, enabled by default.
    #[must_use]
    pub fn new(pass: PostPass) -> Self {
        Self {
            pass,
            enabled: true,
        }
    }

    /// Same node with the enabled flag overridden.
    #[must_use]
    pub fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }
}

/// Kind of compositor pass in the post chain (B-091, B-092).
///
/// Ordered in [`default_post_chain`] order: `Lit` (opaque + skybox +
/// transparent), `Ssao` (half-res depth-based ambient occlusion), `Ssr`
/// (screen-space reflections), `Bloom` (threshold + downsample + separable
/// Gaussian), `Tonemap` (ACES + HDR→swapchain resolve), then `Ui` (editor
/// overlays).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum PostPass {
    /// Opaque geometry, skybox, and transparent meshes into the scene target.
    Lit,
    /// Half-resolution depth-based screen-space ambient occlusion (B-092).
    Ssao,
    /// Screen-space reflection resolve.
    Ssr,
    /// Weighted blended order-independent transparency (B-097).
    Oit,
    /// Threshold + downsample chain + separable Gaussian bloom (B-092).
    Bloom,
    /// ACES tonemap and HDR-to-swapchain resolve.
    Tonemap,
    /// Editor overlays (grid, selection wireframes, gizmos).
    Ui,
}

impl PostPass {
    /// Stable identifier used in stats, logs, and FFI string round-trips.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            PostPass::Lit => "lit",
            PostPass::Ssao => "ssao",
            PostPass::Ssr => "ssr",
            PostPass::Oit => "oit",
            PostPass::Bloom => "bloom",
            PostPass::Tonemap => "tonemap",
            PostPass::Ui => "ui",
        }
    }

    /// Parses a pass name produced by [`PostPass::as_str`] (case-insensitive).
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "lit" | "lighting" | "gbuffer" => Some(PostPass::Lit),
            "ssao" | "ao" | "ambient_occlusion" => Some(PostPass::Ssao),
            "ssr" | "reflections" => Some(PostPass::Ssr),
            "oit" | "transparency" => Some(PostPass::Oit),
            "bloom" => Some(PostPass::Bloom),
            "tonemap" | "tone" | "resolve" => Some(PostPass::Tonemap),
            "ui" | "overlay" | "overlays" => Some(PostPass::Ui),
            _ => None,
        }
    }
}

/// The default compositor chain: lit → SSAO → SSR → bloom → tonemap → UI (B-091, B-092).
#[must_use]
pub fn default_post_chain() -> Vec<PassNode> {
    vec![
        PassNode::new(PostPass::Lit),
        PassNode::new(PostPass::Ssao),
        PassNode::new(PostPass::Ssr),
        PassNode::new(PostPass::Bloom),
        PassNode::new(PostPass::Tonemap),
        PassNode::new(PostPass::Ui),
    ]
}

/// Normalizes a requested chain into a well-formed compositor chain (B-091).
///
/// Rules: duplicate passes keep only the first occurrence (so a chain can never
/// run a pass twice), `Lit` is prepended when it is missing and is always kept
/// enabled (nothing can be shaded without it), the requested ordering is
/// otherwise preserved, and an empty request yields the [`default_post_chain`].
#[must_use]
pub fn normalize_post_chain(chain: &[PassNode]) -> Vec<PassNode> {
    let mut out: Vec<PassNode> = Vec::with_capacity(chain.len().max(1));
    for node in chain {
        if !out.iter().any(|n| n.pass == node.pass) {
            out.push(*node);
        }
    }
    match out.iter().position(|n| n.pass == PostPass::Lit) {
        Some(idx) => out[idx].enabled = true,
        None => out.insert(0, PassNode::new(PostPass::Lit)),
    }
    out
}

/// Passes that would execute for `chain`, in order (B-091, B-092).
///
/// `Tonemap` only runs when the device rendered into an HDR target and
/// tonemapping is enabled; `Bloom` and `Ssao` require an HDR target on the
/// Vulkan compute compositor; `Ssr` only runs when reflections are enabled.
#[must_use]
pub fn plan_post_passes(
    chain: &[PassNode],
    hdr_target: bool,
    tonemapping_enabled: bool,
    reflections_enabled: bool,
) -> Vec<PostPass> {
    chain
        .iter()
        .filter(|node| node.enabled)
        .filter(|node| match node.pass {
            PostPass::Tonemap => hdr_target && tonemapping_enabled,
            PostPass::Bloom | PostPass::Ssao | PostPass::Oit => hdr_target,
            PostPass::Ssr => reflections_enabled,
            _ => true,
        })
        .map(|node| node.pass)
        .collect()
}

/// Whether a compositor pass currently has GPU work on this backend (B-091, B-092, B-097).
#[must_use]
pub fn is_post_pass_implemented(pass: PostPass) -> bool {
    matches!(
        pass,
        PostPass::Lit
            | PostPass::Ssao
            | PostPass::Ssr
            | PostPass::Oit
            | PostPass::Bloom
            | PostPass::Tonemap
            | PostPass::Ui
    )
}

/// McGuire & Bavoil (2013) weighted blended OIT weight function.
/// Mirrors `oitWeight` in `shaders/vulkan_oit.frag`.
#[must_use]
pub fn oit_weight(view_depth: f32, alpha: f32) -> f32 {
    let z = view_depth.abs().max(0.0);
    let z2 = z / 5.0;
    let z6 = z / 200.0;
    let denom = 1e-5 + z2 * z2 + z6.powi(6);
    let w = (10.0 / denom).clamp(1e-2, 3e3);
    alpha.clamp(0.0, 1.0) * w
}

/// Accumulate transparent fragments `(linear_rgb, alpha, view_depth)` into
/// `(accum_rgba, revealage)`. Order-independent (commutative and associative up
/// to floating-point rounding).
#[must_use]
pub fn oit_accumulate_fragments(fragments: &[([f32; 3], f32, f32)]) -> ([f32; 4], f32) {
    let mut accum = [0.0f32; 4];
    let mut reveal = 1.0f32;
    for &(color, alpha, depth) in fragments {
        let a = alpha.clamp(0.0, 1.0);
        if a <= 1e-5 {
            continue;
        }
        let w = oit_weight(depth, a);
        accum[0] += color[0].max(0.0) * a * w;
        accum[1] += color[1].max(0.0) * a * w;
        accum[2] += color[2].max(0.0) * a * w;
        accum[3] += a * w;
        reveal *= 1.0 - a;
    }
    (accum, reveal)
}

/// Resolve accumulated weighted-blended OIT buffers over an opaque HDR pixel.
/// Mirrors the OIT branch in `shaders/post_composite.comp`.
#[must_use]
pub fn oit_resolve_pixel(background: [f32; 3], accum: [f32; 4], reveal: f32) -> [f32; 3] {
    let r = reveal.clamp(0.0, 1.0);
    if r >= 0.9999 {
        return background;
    }
    let denom = accum[3].max(1e-5);
    [
        (accum[0].max(0.0) / denom) * (1.0 - r) + background[0] * r,
        (accum[1].max(0.0) / denom) * (1.0 - r) + background[1] * r,
        (accum[2].max(0.0) / denom) * (1.0 - r) + background[2] * r,
    ]
}

/// Maximum number of downsample/blur levels in the bloom mip chain (B-092).
pub const BLOOM_MIP_LEVELS: usize = 5;

/// Number of hemisphere samples evaluated by the SSAO compute pass (B-092).
pub const SSAO_KERNEL_SIZE: usize = 16;

/// Runtime parameters for the threshold + separable Gaussian bloom pass (B-092).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct BloomConfig {
    /// Linear luminance threshold above which pixels contribute to bloom.
    pub threshold: f32,
    /// Soft-knee transition width around `threshold`.
    pub knee: f32,
    /// Composite multiplier added back onto the HDR scene target.
    pub intensity: f32,
    /// Requested mip chain depth, clamped to `1..=BLOOM_MIP_LEVELS`.
    pub mip_levels: usize,
    /// Gaussian blur standard deviation in texels (9-tap separable kernel).
    pub blur_sigma: f32,
}

impl Default for BloomConfig {
    fn default() -> Self {
        Self {
            threshold: 1.0,
            knee: 0.5,
            intensity: 0.25,
            mip_levels: BLOOM_MIP_LEVELS,
            blur_sigma: 2.0,
        }
    }
}

/// Runtime parameters for the half-res depth-based SSAO pass (B-092).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SsaoConfig {
    /// View-space sampling hemisphere radius.
    pub radius: f32,
    /// Depth bias preventing self-occlusion on flat surfaces.
    pub bias: f32,
    /// Occlusion strength multiplier.
    pub intensity: f32,
    /// Contrast exponent applied to `1.0 - occlusion`.
    pub power: f32,
}

impl Default for SsaoConfig {
    fn default() -> Self {
        Self {
            radius: 0.5,
            bias: 0.025,
            intensity: 0.85,
            power: 1.4,
        }
    }
}

/// Extent of bloom mip `level` (`level = 0` is half-resolution of the scene).
#[must_use]
pub fn bloom_mip_extent(base_w: u32, base_h: u32, level: usize) -> (u32, u32) {
    let mut w = base_w.max(1);
    let mut h = base_h.max(1);
    for _ in 0..=level {
        w = (w / 2).max(1);
        h = (h / 2).max(1);
    }
    (w, h)
}

/// Ordered bloom downsample mip chain extents (`1..=BLOOM_MIP_LEVELS` levels).
#[must_use]
pub fn bloom_mip_chain(base_w: u32, base_h: u32, requested_levels: usize) -> Vec<(u32, u32)> {
    let levels = requested_levels.clamp(1, BLOOM_MIP_LEVELS);
    (0..levels)
        .map(|lvl| bloom_mip_extent(base_w, base_h, lvl))
        .collect()
}

/// Soft-knee luminance weight matching `shaders/bloom_downsample.comp`.
#[must_use]
pub fn bloom_threshold_weight(luminance: f32, threshold: f32, knee: f32) -> f32 {
    if !luminance.is_finite() || luminance <= 0.0 {
        return 0.0;
    }
    let k = knee.max(1e-4);
    let soft = (luminance - threshold + k).clamp(0.0, 2.0 * k);
    let soft = (soft * soft) / (4.0 * k);
    let contrib = soft.max(luminance - threshold) / luminance.max(1e-4);
    contrib.max(0.0)
}

/// Half-kernel weights `[w0, w1, w2, w3, w4]` for a normalized symmetric
/// 9-tap separable Gaussian blur (`w0 + 2*(w1+w2+w3+w4) == 1.0`).
#[must_use]
pub fn gaussian_kernel_5_weights(sigma: f32) -> [f32; 5] {
    let s = sigma.max(0.1);
    let mut w = [0.0f32; 5];
    for (i, slot) in w.iter_mut().enumerate() {
        let x = i as f32 / s;
        *slot = (-0.5 * x * x).exp();
    }
    let sum = w[0] + 2.0 * (w[1] + w[2] + w[3] + w[4]);
    let inv = 1.0 / sum.max(1e-6);
    for slot in &mut w {
        *slot *= inv;
    }
    w
}

/// Half-resolution extent used by the SSAO pass (B-092).
#[must_use]
pub fn ssao_extent(base_w: u32, base_h: u32) -> (u32, u32) {
    (base_w.max(1).div_ceil(2), base_h.max(1).div_ceil(2))
}

/// Deterministic tangent-space hemisphere kernel (`z >= 0`, length in `(0, 1]`)
/// with samples quadratically biased closer to the origin.
#[must_use]
pub fn ssao_hemisphere_kernel(count: usize) -> Vec<[f32; 3]> {
    let n = count.max(1);
    let mut out = Vec::with_capacity(n);
    // Golden-angle Fibonacci hemisphere distribution (zero RNG dependency).
    const GOLDEN_ANGLE: f32 = 2.399_963_2;
    for i in 0..n {
        let t = (i as f32 + 0.5) / n as f32;
        let z = 1.0 - t;
        let r = (1.0 - z * z).max(0.0).sqrt();
        let theta = i as f32 * GOLDEN_ANGLE;
        let raw = Vec3::new(r * theta.cos(), r * theta.sin(), z).normalize_or_zero();
        let dir = if raw.length_squared() > 0.0 {
            raw
        } else {
            Vec3::Z
        };
        let frac = i as f32 / n as f32;
        let scale = 0.1 + 0.9 * (frac * frac);
        let s = dir * scale;
        out.push([s.x, s.y, s.z]);
    }
    out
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
enum SwapchainExtentAction {
    SkipZero,
    Keep,
    Recreate(u32, u32),
}

#[inline]
fn classify_swapchain_extent(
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

struct VulkanState {
    _entry: ash::Entry,
    instance: ash::Instance,
    surface_loader: ash::khr::surface::Instance,
    surface: vk::SurfaceKHR,
    physical_device: vk::PhysicalDevice,
    device: ash::Device,
    graphics_queue: vk::Queue,
    queue_family_index: u32,

    swapchain_loader: ash::khr::swapchain::Device,
    swapchain: vk::SwapchainKHR,
    swapchain_format: vk::Format,
    swapchain_extent: vk::Extent2D,
    swapchain_images: Vec<vk::Image>,
    swapchain_image_views: Vec<vk::ImageView>,
    /// Per-image tracked layout for `swapchain_images` (B-101): initialized to
    /// `UNDEFINED` and advanced to `PRESENT_SRC_KHR` after the HDR blit/present.
    swapchain_image_layouts: Vec<vk::ImageLayout>,
    /// HDR scene color target (B-088). `hdr_target` is false when the device
    /// cannot render to a 16-bit float attachment, in which case the swapchain
    /// is still the direct render target.
    hdr_target: bool,
    hdr_format: vk::Format,
    hdr_color_image: vk::Image,
    hdr_color_memory: vk::DeviceMemory,
    hdr_color_view: vk::ImageView,
    tonemapping_enabled: bool,
    oit_enabled: bool,
    /// Ordered compositor pass chain (B-091, B-092).
    post_chain: Vec<PassNode>,
    /// GPU resources for bloom and SSAO compute passes (B-092).
    post_resources: Option<PostProcessResources>,
    // Baked reflection probes (B-087)
    reflection_probes: Vec<ReflectionProbe>,
    probe_uniform_dirty: bool,
    probe_render_pass: vk::RenderPass,
    probe_face_image: vk::Image,
    probe_face_memory: vk::DeviceMemory,
    probe_face_view: vk::ImageView,
    probe_depth: (vk::Image, vk::DeviceMemory, vk::ImageView),
    probe_pipeline_layout: vk::PipelineLayout,
    probe_pipeline: vk::Pipeline,
    probe_framebuffers: [vk::Framebuffer; 6],
    /// (first_index, index_count) chosen for each mesh by the last LOD selection.
    selected_lod_ranges: Vec<(u32, u32)>,
    /// Base bounding sphere (center, radius) per mesh for LOD selection.
    mesh_bounds: Vec<([f32; 3], f32)>,
    /// Base index range and LOD ranges per mesh (mirrors `MeshRenderInfo`).
    mesh_lod_ranges: Vec<((u32, u32), Vec<(u32, u32)>)>,
    /// Runtime toggle + per-frame instance buffers for automatic GPU instancing (B-095).
    auto_instancing_enabled: bool,
    auto_instance_buffers: [(vk::Buffer, vk::DeviceMemory, *mut u8); MAX_FRAMES_IN_FLIGHT],
    auto_instance_capacity: usize,
    framebuffers: Vec<vk::Framebuffer>,
    overlay_framebuffers: Vec<vk::Framebuffer>,

    msaa_samples: vk::SampleCountFlags,
    msaa_color_image: Option<vk::Image>,
    msaa_color_memory: Option<vk::DeviceMemory>,
    msaa_color_view: Option<vk::ImageView>,

    depth_format: vk::Format,
    depth_image: vk::Image,
    depth_memory: vk::DeviceMemory,
    depth_view: vk::ImageView,

    render_pass: vk::RenderPass,
    overlay_render_pass: vk::RenderPass,
    descriptor_set_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    graphics_pipeline: vk::Pipeline,
    blend_pipeline: vk::Pipeline,
    /// Cached `(vertex, fragment)` Vulkan shader modules keyed by runtime permutation (B-098).
    shader_permutation_cache: crate::shader::ShaderPermutationCache<CachedShaderModules>,
    last_permutation_key: Option<crate::shader::ShaderPermutationKey>,
    active_shader_vert_spv: Vec<u32>,
    active_shader_frag_spv: Vec<u32>,

    command_pool: vk::CommandPool,
    command_buffers: [vk::CommandBuffer; MAX_FRAMES_IN_FLIGHT],

    image_available_semaphores: [vk::Semaphore; MAX_FRAMES_IN_FLIGHT],
    render_finished_semaphores: Vec<vk::Semaphore>,
    in_flight_fences: [vk::Fence; MAX_FRAMES_IN_FLIGHT],
    images_in_flight: Vec<vk::Fence>,
    current_frame: usize,

    vertex_buffer: vk::Buffer,
    vertex_memory: vk::DeviceMemory,
    index_buffer: vk::Buffer,
    index_memory: vk::DeviceMemory,

    frame_ubo_buffers: [vk::Buffer; MAX_FRAMES_IN_FLIGHT],
    frame_ubo_memories: [vk::DeviceMemory; MAX_FRAMES_IN_FLIGHT],
    frame_ubo_mapped: [*mut u8; MAX_FRAMES_IN_FLIGHT],

    descriptor_pool: vk::DescriptorPool,
    shared_sampler: vk::Sampler,
    default_normal_image: vk::Image,
    default_normal_memory: vk::DeviceMemory,
    default_normal_view: vk::ImageView,
    default_material_ubo: vk::Buffer,
    default_material_ubo_mem: vk::DeviceMemory,
    default_instance_buffer: vk::Buffer,
    default_instance_memory: vk::DeviceMemory,
    textures: Vec<Option<VulkanTexture>>,
    materials: Vec<Option<VulkanMaterial>>,
    transparent_scratch: Vec<(f32, usize)>,
    custom_mesh_buffers: Vec<Option<GpuMeshBuffer>>,
    instance_buffers: Vec<Option<GpuInstanceBuffer>>,
    retired_buffers: [Vec<RetiredBuffer>; MAX_FRAMES_IN_FLIGHT],
    retired_textures: [Vec<RetiredTexture>; MAX_FRAMES_IN_FLIGHT],
    retired_materials: [Vec<RetiredMaterial>; MAX_FRAMES_IN_FLIGHT],

    // Shadow resources
    shadow_depth_format: vk::Format,
    shadow_render_pass: vk::RenderPass,
    shadow_depth_image: vk::Image,
    shadow_depth_memory: vk::DeviceMemory,
    shadow_depth_view: vk::ImageView,
    /// Per-layer 2D views into the cascade array, one framebuffer each.
    shadow_layer_views: [vk::ImageView; MAX_SHADOW_CASCADES],
    shadow_sampler: vk::Sampler,
    shadow_framebuffers: [vk::Framebuffer; MAX_SHADOW_CASCADES],
    shadow_descriptor_set_layout: vk::DescriptorSetLayout,
    shadow_descriptor_sets: [vk::DescriptorSet; MAX_FRAMES_IN_FLIGHT],
    shadow_pipeline_layout: vk::PipelineLayout,
    shadow_pipeline: vk::Pipeline,

    // Local (point/spot) shadow cube-array atlas (B-089)
    local_light_shadows_enabled: bool,
    local_shadow_depth_format: vk::Format,
    local_shadow_image: vk::Image,
    local_shadow_memory: vk::DeviceMemory,
    local_shadow_cube_view: vk::ImageView,
    local_shadow_layer_views: Vec<vk::ImageView>,
    local_shadow_sampler: vk::Sampler,
    local_shadow_framebuffers: Vec<vk::Framebuffer>,
    local_shadow_layer_capacity: u32,

    // Skybox resources
    skybox_vertex_buffer: vk::Buffer,
    skybox_vertex_memory: vk::DeviceMemory,
    skybox_index_buffer: vk::Buffer,
    skybox_index_memory: vk::DeviceMemory,
    skybox_descriptor_set_layout: vk::DescriptorSetLayout,
    skybox_pipeline_layout: vk::PipelineLayout,
    skybox_pipeline: vk::Pipeline,
    skybox_cubemap: VulkanCubemap,
    skybox_enabled: bool,
    skybox_has_cubemap: bool,
    shadows_enabled: bool,
    local_lights_enabled: bool,
    light_table: LightTable,
    /// Active directional shadow cascade count (1..=3).
    shadow_cascades: u32,
    last_cascade_count: usize,
    last_cascade_matrices: [Mat4; MAX_SHADOW_CASCADES],

    // Hardware ray tracing (Vulkan ray query + BLAS/TLAS)
    ray_tracing: crate::raytracing::VulkanRayTracing,
    mesh_instance_cpu: Vec<Option<Vec<Mat4>>>,

    // Scene reflections (skybox environment + previous-frame SSR)
    reflections_enabled: bool,
    reflections_history_valid: bool,
    swapchain_transfer_src: bool,
    reflection_descriptor_set_layout: vk::DescriptorSetLayout,
    reflection_descriptor_sets: [vk::DescriptorSet; MAX_FRAMES_IN_FLIGHT],
    reflection_color_sampler: vk::Sampler,
    reflection_depth_sampler: vk::Sampler,
    reflection_history_color: [vk::Image; MAX_FRAMES_IN_FLIGHT],
    reflection_history_color_memory: [vk::DeviceMemory; MAX_FRAMES_IN_FLIGHT],
    reflection_history_color_view: [vk::ImageView; MAX_FRAMES_IN_FLIGHT],
    reflection_history_depth: [vk::Image; MAX_FRAMES_IN_FLIGHT],
    reflection_history_depth_memory: [vk::DeviceMemory; MAX_FRAMES_IN_FLIGHT],
    reflection_history_depth_view: [vk::ImageView; MAX_FRAMES_IN_FLIGHT],
    reflection_history_layout_ready: [bool; MAX_FRAMES_IN_FLIGHT],
    ssr_depth_resolve_image: Option<vk::Image>,
    ssr_depth_resolve_memory: Option<vk::DeviceMemory>,
    ssr_depth_resolve_view: Option<vk::ImageView>,

    // Forward+ tiled light culling (16x16 screen tiles, GPU compute pass)
    forward_plus_enabled: bool,
    forward_plus_set_layout: vk::DescriptorSetLayout,
    forward_plus_pool: vk::DescriptorPool,
    forward_plus_sets: [vk::DescriptorSet; MAX_FRAMES_IN_FLIGHT],
    forward_plus_pipeline_layout: vk::PipelineLayout,
    forward_plus_pipeline: vk::Pipeline,
    forward_plus_buffers: [(vk::Buffer, vk::DeviceMemory); MAX_FRAMES_IN_FLIGHT],
    forward_plus_mapped: [*mut u8; MAX_FRAMES_IN_FLIGHT],
    forward_plus_capacity: usize,
    forward_plus_tiles: (u32, u32),

    // 4-bone GPU skeletal skinning resources (B-096)
    skin_descriptor_set_layout: vk::DescriptorSetLayout,
    skin_descriptor_pool: vk::DescriptorPool,
    skin_descriptor_sets: [vk::DescriptorSet; MAX_FRAMES_IN_FLIGHT],
    skin_palette_buffers: [(vk::Buffer, vk::DeviceMemory, *mut u8); MAX_FRAMES_IN_FLIGHT],
    skin_palette_caps: [usize; MAX_FRAMES_IN_FLIGHT],
    skin_influence_buffers: [(vk::Buffer, vk::DeviceMemory, *mut u8); MAX_FRAMES_IN_FLIGHT],
    skin_influence_caps: [usize; MAX_FRAMES_IN_FLIGHT],
    mesh_skin_influences: Vec<Option<Vec<GpuSkinInfluence>>>,
    mesh_skin_indices: Vec<usize>,
    mesh_base_vertices: Vec<u32>,
    skin_palettes: Vec<Vec<Mat4>>,
    skin_slot_ranges: Vec<Option<(u32, u32)>>,
    skin_influences_dirty: [bool; MAX_FRAMES_IN_FLIGHT],
    skin_palettes_dirty: [bool; MAX_FRAMES_IN_FLIGHT],

    // Editor overlay resources (grid, selection wireframes, always-on-top gizmos)
    overlay_pipeline_layout: vk::PipelineLayout,
    overlay_depth_line_pipeline: vk::Pipeline,
    overlay_xray_line_pipeline: vk::Pipeline,
    overlay_xray_tri_pipeline: vk::Pipeline,
    overlay_vertex_buffers: [vk::Buffer; MAX_FRAMES_IN_FLIGHT],
    overlay_vertex_memories: [vk::DeviceMemory; MAX_FRAMES_IN_FLIGHT],
    overlay_vertex_mapped: [*mut u8; MAX_FRAMES_IN_FLIGHT],
    overlay_vertex_caps: [usize; MAX_FRAMES_IN_FLIGHT],
    overlay_batch: OverlayBatch,
    selected_mesh_indices: Vec<usize>,
    overlay_scratch: Vec<OverlayVertex>,

    shadow_dirty: bool,
    swapchain_dirty: bool,
    last_light_pos: Vec3,
    last_light_space_matrix: Mat4,
    last_mesh_matrices: Vec<Mat4>,
    last_mesh_normal_cols: Vec<[[f32; 4]; 3]>,
    cached_scene_bounds: BoundingSphere,
    cull_scratch: CullScratch,
    visible_meshes: Vec<usize>,
    active_shader_name: String,
    active_shader_vert_hash: u64,
    active_shader_frag_hash: u64,
    active_shadow_vert_hash: u64,
    active_skybox_vert_hash: u64,
    active_skybox_frag_hash: u64,
    // Keep last so `Drop` destroys Vulkan device/surface before releasing the display slot.
    _renderer_guard: Option<DisplayRendererGuard>,
}

impl VulkanState {
    fn new(
        display: &Display,
        scene: &Scene,
        shader: &Shader,
    ) -> Result<(Self, SceneGpuInit), RendererError> {
        let renderer_guard = display
            .acquire_renderer_guard()
            .map_err(RendererError::VulkanError)?;
        let raw_display = display
            .window()
            .display_handle()
            .map_err(|e| RendererError::VulkanError(e.to_string()))?
            .as_raw();
        let raw_window = display
            .window()
            .window_handle()
            .map_err(|e| RendererError::VulkanError(e.to_string()))?
            .as_raw();
        let (win_w, win_h) = display.inner_size();
        unsafe {
            Self::new_from_raw_handles(
                raw_display,
                raw_window,
                win_w,
                win_h,
                scene,
                shader,
                Some(renderer_guard),
            )
        }
    }

    unsafe fn new_from_raw_handles(
        raw_display: RawDisplayHandle,
        raw_window: RawWindowHandle,
        win_w: u32,
        win_h: u32,
        scene: &Scene,
        shader: &Shader,
        renderer_guard: Option<DisplayRendererGuard>,
    ) -> Result<(Self, SceneGpuInit), RendererError> {
        // Validate index bounds up front so invalid meshes fail before allocating GPU resources.
        // Empty scenes (0 meshes or 0 vertices) are allowed so editors can render skybox/overlays.
        let total_verts: usize = scene.meshes.iter().map(|m| m.vertices.len()).sum();
        let total_indices: usize = scene
            .meshes
            .iter()
            .map(|m| {
                if m.indices.is_empty() {
                    m.vertices.len()
                } else {
                    m.indices.len()
                }
            })
            .sum::<usize>()
            + scene
                .meshes
                .iter()
                .flat_map(|m| m.lods.iter().map(|l| l.indices.len()))
                .sum::<usize>();
        for mesh in &scene.meshes {
            validate_mesh_indices(mesh)?;
            for lod in &mesh.lods {
                if let Some(&bad) = lod
                    .indices
                    .iter()
                    .find(|&&i| (i as usize) >= mesh.vertices.len())
                {
                    return Err(RendererError::VulkanError(format!(
                        "mesh '{}' LOD has out-of-bounds vertex index {} (vertices: {})",
                        mesh.name,
                        bad,
                        mesh.vertices.len()
                    )));
                }
            }
        }

        let entry = ash_entry()
            .map_err(|e| RendererError::VulkanError(format!("Failed to load Vulkan: {}", e)))?;

        let required_extensions = ash_window::enumerate_required_extensions(raw_display)?;
        let app_name = CString::new("quick3d").unwrap();
        let engine_name = CString::new("quick3d-vulkan").unwrap();
        let app_info = vk::ApplicationInfo::default()
            .application_name(&app_name)
            .application_version(vk::make_api_version(0, 0, 2, 0))
            .engine_name(&engine_name)
            .engine_version(vk::make_api_version(0, 0, 2, 0))
            .api_version(vk::make_api_version(0, 1, 2, 0));

        let instance_create_info = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_extension_names(required_extensions);

        let instance = unsafe { entry.create_instance(&instance_create_info, None)? };
        let surface_loader = ash::khr::surface::Instance::new(&entry, &instance);
        let surface = unsafe {
            ash_window::create_surface(&entry, &instance, raw_display, raw_window, None)?
        };

        let (physical_device, queue_family_index) =
            pick_physical_device(&instance, &surface_loader, surface)?;

        let queue_priorities = [1.0f32];
        let queue_create_info = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family_index)
            .queue_priorities(&queue_priorities)];

        let dev_props = unsafe { instance.get_physical_device_properties(physical_device) };
        let dev_features = unsafe { instance.get_physical_device_features(physical_device) };
        let anisotropy_enabled = dev_features.sampler_anisotropy == vk::TRUE;
        let max_anisotropy = dev_props.limits.max_sampler_anisotropy.clamp(1.0, 8.0);
        let msaa_samples = choose_msaa_samples(&dev_props);
        let cube_array_supported = dev_features.image_cube_array == vk::TRUE;
        let independent_blend_supported = dev_features.independent_blend == vk::TRUE;
        let enabled_features = vk::PhysicalDeviceFeatures::default()
            .sampler_anisotropy(anisotropy_enabled)
            .image_cube_array(cube_array_supported)
            .independent_blend(independent_blend_supported);
        let ray_tracing_supported =
            crate::raytracing::query_ray_tracing_support(&instance, physical_device);

        let mut device_extensions = vec![ash::khr::swapchain::NAME.as_ptr()];
        if ray_tracing_supported {
            device_extensions.push(ash::khr::deferred_host_operations::NAME.as_ptr());
            device_extensions.push(ash::khr::acceleration_structure::NAME.as_ptr());
            device_extensions.push(ash::khr::ray_query::NAME.as_ptr());
        }
        let mut vulkan12_features = vk::PhysicalDeviceVulkan12Features::default()
            .buffer_device_address(ray_tracing_supported);
        let mut as_features = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default()
            .acceleration_structure(ray_tracing_supported);
        let mut rq_features =
            vk::PhysicalDeviceRayQueryFeaturesKHR::default().ray_query(ray_tracing_supported);
        let mut device_create_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_create_info)
            .enabled_extension_names(&device_extensions)
            .enabled_features(&enabled_features);
        if ray_tracing_supported {
            device_create_info = device_create_info
                .push_next(&mut vulkan12_features)
                .push_next(&mut as_features)
                .push_next(&mut rq_features);
        }

        let device = unsafe { instance.create_device(physical_device, &device_create_info, None)? };
        let graphics_queue = unsafe { device.get_device_queue(queue_family_index, 0) };

        let swapchain_loader = ash::khr::swapchain::Device::new(&instance, &device);
        let (
            swapchain,
            swapchain_format,
            swapchain_extent,
            swapchain_images,
            swapchain_transfer_src,
            swapchain_transfer_dst,
        ) = create_swapchain(
            &surface_loader,
            &swapchain_loader,
            physical_device,
            surface,
            win_w,
            win_h,
            vk::SwapchainKHR::null(),
        )?;
        let swapchain_image_views =
            create_swapchain_image_views(&device, &swapchain_images, swapchain_format)?;

        let hdr_format = pick_hdr_color_format(&instance, physical_device);
        let hdr_target = hdr_format.is_some() && swapchain_transfer_dst;
        let color_format = hdr_format.unwrap_or(swapchain_format);
        let (hdr_color_image, hdr_color_memory, hdr_color_view) = create_image_and_view(
            &instance,
            physical_device,
            &device,
            swapchain_extent,
            color_format,
            vk::SampleCountFlags::TYPE_1,
            vk::ImageUsageFlags::COLOR_ATTACHMENT
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST
                | vk::ImageUsageFlags::SAMPLED,
            vk::ImageAspectFlags::COLOR,
        )?;
        let (msaa_color_image, msaa_color_memory, msaa_color_view) =
            if msaa_samples != vk::SampleCountFlags::TYPE_1 {
                let (img, mem, view) = create_image_and_view(
                    &instance,
                    physical_device,
                    &device,
                    swapchain_extent,
                    color_format,
                    msaa_samples,
                    vk::ImageUsageFlags::COLOR_ATTACHMENT,
                    vk::ImageAspectFlags::COLOR,
                )?;
                (Some(img), Some(mem), Some(view))
            } else {
                (None, None, None)
            };

        let depth_format = find_depth_format(&instance, physical_device)?;
        let (depth_image, depth_memory, depth_view) = create_depth_resources(
            &instance,
            physical_device,
            &device,
            swapchain_extent,
            depth_format,
            msaa_samples,
            if msaa_samples == vk::SampleCountFlags::TYPE_1 {
                vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                    | vk::ImageUsageFlags::SAMPLED
                    | vk::ImageUsageFlags::TRANSFER_SRC
            } else {
                vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
            },
        )?;

        let (ssr_depth_resolve_image, ssr_depth_resolve_memory, ssr_depth_resolve_view) =
            if msaa_samples != vk::SampleCountFlags::TYPE_1 {
                let (img, mem, view) = create_depth_resources(
                    &instance,
                    physical_device,
                    &device,
                    swapchain_extent,
                    depth_format,
                    vk::SampleCountFlags::TYPE_1,
                    vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                        | vk::ImageUsageFlags::SAMPLED
                        | vk::ImageUsageFlags::TRANSFER_SRC,
                )?;
                (Some(img), Some(mem), Some(view))
            } else {
                (None, None, None)
            };

        let render_pass =
            create_main_render_pass(&device, color_format, depth_format, msaa_samples, hdr_target)?;
        let overlay_render_pass =
            create_overlay_render_pass(&device, color_format, depth_format, msaa_samples, hdr_target)?;
        // With an HDR target the scene resolves into one offscreen image that is
        // blitted to the swapchain; otherwise each swapchain image is a target.
        let color_views: Vec<vk::ImageView> = if hdr_target {
            vec![hdr_color_view]
        } else {
            swapchain_image_views.clone()
        };
        let framebuffers = create_framebuffers(
            &device,
            render_pass,
            &color_views,
            msaa_color_view,
            depth_view,
            ssr_depth_resolve_view,
            swapchain_extent,
        )?;
        let overlay_framebuffers = create_framebuffers(
            &device,
            overlay_render_pass,
            &color_views,
            msaa_color_view,
            depth_view,
            ssr_depth_resolve_view,
            swapchain_extent,
        )?;

        let descriptor_set_layout = create_main_descriptor_set_layout(&device)?;
        let reflection_descriptor_set_layout = create_reflection_descriptor_set_layout(&device)?;
        let (forward_plus_set_layout, forward_plus_pool, forward_plus_sets) =
            create_forward_plus_descriptor_sets(&device)?;
        let (forward_plus_pipeline_layout, forward_plus_pipeline) =
            create_forward_plus_pipeline(&device, forward_plus_set_layout)?;
        let (
            skin_descriptor_set_layout,
            skin_descriptor_pool,
            skin_descriptor_sets,
            skin_palette_buffers,
            skin_palette_caps,
            skin_influence_buffers,
            skin_influence_caps,
        ) = create_skin_descriptor_resources(&instance, physical_device, &device)?;
        let (pipeline_layout, graphics_pipeline, blend_pipeline) = create_main_pipeline(
            &device,
            render_pass,
            descriptor_set_layout,
            reflection_descriptor_set_layout,
            forward_plus_set_layout,
            skin_descriptor_set_layout,
            msaa_samples,
            shader,
        )?;

        let command_pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(queue_family_index)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let command_pool = unsafe { device.create_command_pool(&command_pool_info, None)? };

        let cmd_alloc = vk::CommandBufferAllocateInfo::default()
            .command_pool(command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(MAX_FRAMES_IN_FLIGHT as u32);
        let cmd_vec = unsafe { device.allocate_command_buffers(&cmd_alloc)? };
        let command_buffers = [cmd_vec[0], cmd_vec[1]];

        let semaphore_info = vk::SemaphoreCreateInfo::default();
        let fence_info = vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED);
        let image_available_semaphores = [
            unsafe { device.create_semaphore(&semaphore_info, None)? },
            unsafe { device.create_semaphore(&semaphore_info, None)? },
        ];
        let in_flight_fences = [unsafe { device.create_fence(&fence_info, None)? }, unsafe {
            device.create_fence(&fence_info, None)?
        }];
        let mut render_finished_semaphores = Vec::with_capacity(swapchain_images.len());
        for _ in 0..swapchain_images.len() {
            render_finished_semaphores
                .push(unsafe { device.create_semaphore(&semaphore_info, None)? });
        }
        let images_in_flight = vec![vk::Fence::null(); swapchain_images.len()];

        let ubo_size = std::mem::size_of::<FrameUniforms>() as vk::DeviceSize;
        let mut frame_ubo_buffers = [vk::Buffer::null(); MAX_FRAMES_IN_FLIGHT];
        let mut frame_ubo_memories = [vk::DeviceMemory::null(); MAX_FRAMES_IN_FLIGHT];
        let mut frame_ubo_mapped = [std::ptr::null_mut(); MAX_FRAMES_IN_FLIGHT];
        for i in 0..MAX_FRAMES_IN_FLIGHT {
            let (buf, mem) = create_buffer(
                &instance,
                physical_device,
                &device,
                ubo_size,
                vk::BufferUsageFlags::UNIFORM_BUFFER,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )?;
            let mapped =
                unsafe { device.map_memory(mem, 0, ubo_size, vk::MemoryMapFlags::empty())? }
                    as *mut u8;
            frame_ubo_buffers[i] = buf;
            frame_ubo_memories[i] = mem;
            frame_ubo_mapped[i] = mapped;
        }

        let pool_texture_cap = (scene.images.len() as u32 + scene.materials.len() as u32 + 64)
            .max(MIN_DESCRIPTOR_TEXTURES);
        let mut pool_sizes = vec![
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count((pool_texture_cap * 7 + 16) * MAX_FRAMES_IN_FLIGHT as u32),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count((pool_texture_cap * 2 + 16) * MAX_FRAMES_IN_FLIGHT as u32),
        ];
        if ray_tracing_supported {
            pool_sizes.push(
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(16),
            );
            pool_sizes.push(
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
                    .descriptor_count(4),
            );
        }
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET)
            .pool_sizes(&pool_sizes)
            .max_sets((pool_texture_cap * 2 + 20) * MAX_FRAMES_IN_FLIGHT as u32);
        let descriptor_pool = unsafe { device.create_descriptor_pool(&pool_info, None)? };

        let mut ray_tracing = crate::raytracing::VulkanRayTracing::default();
        if ray_tracing_supported {
            ray_tracing.init_supported(&instance, &device, physical_device, descriptor_pool)?;
        }

        let sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
            .address_mode_u(vk::SamplerAddressMode::REPEAT)
            .address_mode_v(vk::SamplerAddressMode::REPEAT)
            .address_mode_w(vk::SamplerAddressMode::REPEAT)
            .min_lod(0.0)
            .max_lod(16.0)
            .anisotropy_enable(anisotropy_enabled)
            .max_anisotropy(if anisotropy_enabled {
                max_anisotropy
            } else {
                1.0
            });
        let shared_sampler = unsafe { device.create_sampler(&sampler_info, None)? };

        // Shadow resources
        let shadow_depth_format = depth_format;
        let shadow_render_pass = create_shadow_render_pass(&device, shadow_depth_format)?;
        let shadow_extent = vk::Extent2D {
            width: SHADOW_MAP_SIZE,
            height: SHADOW_MAP_SIZE,
        };
        let (shadow_depth_image, shadow_depth_memory, shadow_depth_view, shadow_layer_views) =
            create_shadow_cascade_resources(
                &instance,
                physical_device,
                &device,
                shadow_extent,
                shadow_depth_format,
                MAX_SHADOW_CASCADES as u32,
            )?;
        let shadow_sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::NEAREST)
            .min_filter(vk::Filter::NEAREST)
            .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_BORDER)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_BORDER)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_BORDER)
            .border_color(vk::BorderColor::FLOAT_OPAQUE_WHITE)
            .min_lod(0.0)
            .max_lod(1.0)
            .max_anisotropy(1.0)
            .compare_enable(false);
        let shadow_sampler = unsafe { device.create_sampler(&shadow_sampler_info, None)? };
        let mut shadow_framebuffers = [vk::Framebuffer::null(); MAX_SHADOW_CASCADES];
        for (layer, fb) in shadow_framebuffers.iter_mut().enumerate() {
            let shadow_attachments = [shadow_layer_views[layer]];
            let shadow_fb_info = vk::FramebufferCreateInfo::default()
                .render_pass(shadow_render_pass)
                .attachments(&shadow_attachments)
                .width(SHADOW_MAP_SIZE)
                .height(SHADOW_MAP_SIZE)
                .layers(1);
            *fb = unsafe { device.create_framebuffer(&shadow_fb_info, None)? };
        }

        let (
            shadow_descriptor_set_layout,
            shadow_descriptor_sets,
            shadow_pipeline_layout,
            shadow_pipeline,
        ) = create_shadow_pipeline(
            &device,
            shadow_render_pass,
            descriptor_pool,
            skin_descriptor_set_layout,
            &frame_ubo_buffers,
            shader,
        )?;

        // Local (point/spot) shadow cube-array atlas (B-089). Starts with no
        // lights, so the initial capacity is 0 and it is (re)created lazily in
        // render_frame once lights with shadows appear.
        let local_shadow_sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::NEAREST)
            .min_filter(vk::Filter::NEAREST)
            .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_BORDER)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_BORDER)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_BORDER)
            .border_color(vk::BorderColor::FLOAT_OPAQUE_WHITE)
            .min_lod(0.0)
            .max_lod(1.0)
            .max_anisotropy(1.0)
            .compare_enable(false);
        let local_shadow_sampler =
            unsafe { device.create_sampler(&local_shadow_sampler_info, None)? };
        // Binding 7 must never hold a null image view (nullDescriptor is not enabled),
        // so start with a tiny 1x1 cube placeholder that the lazy atlas replaces.
        let (local_shadow_image, local_shadow_memory, local_shadow_cube_view, _) =
            create_local_shadow_resources(
                &instance,
                physical_device,
                &device,
                vk::Extent2D {
                    width: 1,
                    height: 1,
                },
                shadow_depth_format,
                6,
            )?;

        // Skybox resources
        let (skybox_vertex_buffer, skybox_vertex_memory) = upload_device_local_buffer(
            &instance,
            physical_device,
            &device,
            command_pool,
            graphics_queue,
            bytemuck::cast_slice(&SKYBOX_CUBE_VERTICES),
            vk::BufferUsageFlags::VERTEX_BUFFER,
        )?;
        let (skybox_index_buffer, skybox_index_memory) = upload_device_local_buffer(
            &instance,
            physical_device,
            &device,
            command_pool,
            graphics_queue,
            bytemuck::cast_slice(&SKYBOX_CUBE_INDICES),
            vk::BufferUsageFlags::INDEX_BUFFER,
        )?;
        let skybox_descriptor_set_layout = create_skybox_descriptor_set_layout(&device)?;
        let (skybox_pipeline_layout, skybox_pipeline) = create_skybox_pipeline(
            &device,
            render_pass,
            skybox_descriptor_set_layout,
            msaa_samples,
            shader,
        )?;
        let (
            overlay_pipeline_layout,
            overlay_depth_line_pipeline,
            overlay_xray_line_pipeline,
            overlay_xray_tri_pipeline,
        ) = create_overlay_pipelines(&device, overlay_render_pass, msaa_samples)?;
        let overlay_byte_cap =
            (INITIAL_OVERLAY_VERTEX_CAP * std::mem::size_of::<OverlayVertex>()) as vk::DeviceSize;
        let mut overlay_vertex_buffers = [vk::Buffer::null(); MAX_FRAMES_IN_FLIGHT];
        let mut overlay_vertex_memories = [vk::DeviceMemory::null(); MAX_FRAMES_IN_FLIGHT];
        let mut overlay_vertex_mapped = [std::ptr::null_mut(); MAX_FRAMES_IN_FLIGHT];
        for i in 0..MAX_FRAMES_IN_FLIGHT {
            let (buf, mem) = create_buffer(
                &instance,
                physical_device,
                &device,
                overlay_byte_cap,
                vk::BufferUsageFlags::VERTEX_BUFFER,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )?;
            let mapped = unsafe {
                device.map_memory(mem, 0, overlay_byte_cap, vk::MemoryMapFlags::empty())?
            } as *mut u8;
            overlay_vertex_buffers[i] = buf;
            overlay_vertex_memories[i] = mem;
            overlay_vertex_mapped[i] = mapped;
        }
        let (skybox_size, skybox_pixels, skybox_has_cubemap) =
            if let Some((size, pixels)) = try_load_skybox_dir(Path::new("textures/skybox")) {
                (size, pixels, true)
            } else {
                (1u32, vec![0u8; 6 * 4], false)
            };
        let skybox_cubemap = upload_cubemap_rgba(
            &instance,
            physical_device,
            &device,
            command_pool,
            graphics_queue,
            descriptor_pool,
            skybox_descriptor_set_layout,
            &frame_ubo_buffers,
            skybox_size,
            &skybox_pixels,
        )?;

        let reflection_color_sampler = unsafe {
            device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .min_lod(0.0)
                    .max_lod(0.0),
                None,
            )?
        };
        let reflection_depth_sampler = unsafe {
            device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::NEAREST)
                    .min_filter(vk::Filter::NEAREST)
                    .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .min_lod(0.0)
                    .max_lod(0.0),
                None,
            )?
        };
        let reflection_ds_layouts = [reflection_descriptor_set_layout; MAX_FRAMES_IN_FLIGHT];
        let reflection_ds_alloc = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(descriptor_pool)
            .set_layouts(&reflection_ds_layouts);
        let reflection_ds_vec = unsafe { device.allocate_descriptor_sets(&reflection_ds_alloc)? };
        let reflection_descriptor_sets = [reflection_ds_vec[0], reflection_ds_vec[1]];

        let mut reflection_history_color = [vk::Image::null(); MAX_FRAMES_IN_FLIGHT];
        let mut reflection_history_color_memory = [vk::DeviceMemory::null(); MAX_FRAMES_IN_FLIGHT];
        let mut reflection_history_color_view = [vk::ImageView::null(); MAX_FRAMES_IN_FLIGHT];
        let mut reflection_history_depth = [vk::Image::null(); MAX_FRAMES_IN_FLIGHT];
        let mut reflection_history_depth_memory = [vk::DeviceMemory::null(); MAX_FRAMES_IN_FLIGHT];
        let mut reflection_history_depth_view = [vk::ImageView::null(); MAX_FRAMES_IN_FLIGHT];
        for i in 0..MAX_FRAMES_IN_FLIGHT {
            let (color, color_mem, color_view) = create_image_and_view(
                &instance,
                physical_device,
                &device,
                swapchain_extent,
                color_format,
                vk::SampleCountFlags::TYPE_1,
                vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                vk::ImageAspectFlags::COLOR,
            )?;
            let (depth, depth_mem, depth_view) = create_depth_resources(
                &instance,
                physical_device,
                &device,
                swapchain_extent,
                depth_format,
                vk::SampleCountFlags::TYPE_1,
                vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
            )?;
            reflection_history_color[i] = color;
            reflection_history_color_memory[i] = color_mem;
            reflection_history_color_view[i] = color_view;
            reflection_history_depth[i] = depth;
            reflection_history_depth_memory[i] = depth_mem;
            reflection_history_depth_view[i] = depth_view;
        }
        write_reflection_descriptor_sets(
            &device,
            &reflection_descriptor_sets,
            skybox_cubemap.view,
            skybox_cubemap.sampler,
            &reflection_history_color_view,
            &reflection_history_depth_view,
            reflection_color_sampler,
            reflection_depth_sampler,
        );
        write_probe_binding(
            &device,
            &reflection_descriptor_sets,
            skybox_cubemap.view,
            skybox_cubemap.sampler,
        );
        {
            let cmd = begin_single_time_commands(&device, command_pool)?;
            let mut barriers = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT * 2);
            for i in 0..MAX_FRAMES_IN_FLIGHT {
                barriers.push(
                    vk::ImageMemoryBarrier::default()
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(reflection_history_color[i])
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
                        .image(reflection_history_depth[i])
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: vk::ImageAspectFlags::DEPTH,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        })
                        .dst_access_mask(vk::AccessFlags::SHADER_READ),
                );
            }
            unsafe {
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &barriers,
                );
            }
            end_single_time_commands(&device, command_pool, graphics_queue, cmd)?;
        }

        // Upload unified PBR vertex (with tangents) and index buffers (1-element placeholder when empty).
        let mut all_vertices: Vec<VertexPbr> = Vec::with_capacity(total_verts.max(1));
        let mut all_indices: Vec<u32> = Vec::with_capacity(total_indices.max(1));
        let mut mesh_ranges: Vec<(u32, u32)> = Vec::with_capacity(scene.meshes.len());
        let mut mesh_base_vertices: Vec<u32> = Vec::with_capacity(scene.meshes.len());
        let mut mesh_lod_ranges: Vec<Vec<(u32, u32)>> = Vec::with_capacity(scene.meshes.len());
        for mesh in &scene.meshes {
            let base_vertex = all_vertices.len() as u32;
            mesh_base_vertices.push(base_vertex);
            let pbr_verts = generate_pbr_vertices(&mesh.vertices, &mesh.indices);
            all_vertices.extend_from_slice(&pbr_verts);
            let first_index = all_indices.len() as u32;
            if mesh.indices.is_empty() {
                let count = mesh.vertices.len() as u32;
                all_indices.extend(base_vertex..(base_vertex + count));
                mesh_ranges.push((first_index, count));
            } else {
                let count = mesh.indices.len() as u32;
                all_indices.extend(mesh.indices.iter().map(|&idx| base_vertex + idx));
                mesh_ranges.push((first_index, count));
            }
            // LOD index buffers reuse the base vertex range (index-only LODs).
            let mut lod_ranges = Vec::with_capacity(mesh.lods.len());
            for lod in &mesh.lods {
                let lod_first = all_indices.len() as u32;
                let lod_count = lod.indices.len() as u32;
                all_indices.extend(lod.indices.iter().map(|&idx| base_vertex + idx));
                lod_ranges.push((lod_first, lod_count));
            }
            mesh_lod_ranges.push(lod_ranges);
        }
        if all_vertices.is_empty() {
            all_vertices.push(VertexPbr {
                position: [0.0, 0.0, 0.0],
                normal: [0.0, 1.0, 0.0],
                texcoord: [0.0, 0.0],
                tangent: [1.0, 0.0, 0.0, 1.0],
            });
        }
        if all_indices.is_empty() {
            all_indices.push(0);
        }
        let (vertex_buffer, vertex_memory) = upload_device_local_buffer(
            &instance,
            physical_device,
            &device,
            command_pool,
            graphics_queue,
            bytemuck::cast_slice(&all_vertices),
            vk::BufferUsageFlags::VERTEX_BUFFER,
        )?;
        let (index_buffer, index_memory) = upload_device_local_buffer(
            &instance,
            physical_device,
            &device,
            command_pool,
            graphics_queue,
            bytemuck::cast_slice(&all_indices),
            vk::BufferUsageFlags::INDEX_BUFFER,
        )?;

        // Decode textures in parallel and upload with a single batched GPU command buffer
        let decoded_images = decode_scene_images_parallel(&scene.images);
        let (texture_inputs, texture_color_spaces, texture_by_key, texture_names) =
            plan_scene_texture_uploads(scene, decoded_images);
        let identity_instance = InstanceData::from_mat4(Mat4::IDENTITY);
        let (default_instance_buffer, default_instance_memory) = upload_device_local_buffer(
            &instance,
            physical_device,
            &device,
            command_pool,
            graphics_queue,
            bytemuck::bytes_of(&identity_instance),
            vk::BufferUsageFlags::VERTEX_BUFFER,
        )?;
        let default_mat_ubo = MaterialUniforms::default();
        let (default_material_ubo, default_material_ubo_mem) = upload_device_local_buffer(
            &instance,
            physical_device,
            &device,
            command_pool,
            graphics_queue,
            bytemuck::bytes_of(&default_mat_ubo),
            vk::BufferUsageFlags::UNIFORM_BUFFER,
        )?;
        let (default_normal_image, default_normal_memory, default_normal_view) = {
            let mut norm_batch = upload_raw_texture_images(
                &instance,
                physical_device,
                &device,
                command_pool,
                graphics_queue,
                &[DecodedRgba {
                    width: 1,
                    height: 1,
                    pixels: vec![128, 128, 255, 255],
                }],
            )?;
            norm_batch.pop().expect("default normal texture")
        };

        let textures: Vec<Option<VulkanTexture>> = upload_rgba_textures_batch(
            &instance,
            physical_device,
            &device,
            command_pool,
            graphics_queue,
            descriptor_pool,
            descriptor_set_layout,
            shared_sampler,
            shadow_depth_view,
            shadow_sampler,
            default_normal_view,
            default_material_ubo,
            &frame_ubo_buffers,
            local_shadow_cube_view,
            local_shadow_sampler,
            &texture_inputs,
            &texture_color_spaces,
        )?
        .into_iter()
        .map(Some)
        .collect();

        let white_view = textures[0].as_ref().unwrap().view;
        let mut materials: Vec<Option<VulkanMaterial>> = Vec::with_capacity(scene.materials.len());
        for mat in &scene.materials {
            let lookup = |name: &str, cs: TextureColorSpace| -> Option<usize> {
                if name.is_empty() || name == "DEFAULT_BLANK_TEXTURE.png" {
                    None
                } else {
                    texture_by_key.get(&(name.to_string(), cs)).copied()
                }
            };
            let resolved = ResolvedMaterial {
                diffuse: mat.diffuse,
                albedo_slot: lookup(&mat.diffuse_texname, TextureColorSpace::Srgb),
                normal_slot: lookup(&mat.normal_texname, TextureColorSpace::Linear),
                roughness_slot: lookup(&mat.roughness_texname, TextureColorSpace::Linear),
                metallic_slot: lookup(&mat.metallic_texname, TextureColorSpace::Linear),
                height_slot: lookup(&mat.height_texname, TextureColorSpace::Linear),
                parallax_enabled: mat.parallax_enabled,
                metallic_factor: mat.metallic_factor,
                roughness_factor: mat.roughness_factor,
                opacity: mat.opacity,
                alpha_mode: mat.alpha_mode,
                uv_scale: mat.uv_scale,
                uv_offset: mat.uv_offset,
            };
            let mat_uniforms = resolved.to_uniforms();
            let (ubo_buffer, ubo_memory) = upload_device_local_buffer(
                &instance,
                physical_device,
                &device,
                command_pool,
                graphics_queue,
                bytemuck::bytes_of(&mat_uniforms),
                vk::BufferUsageFlags::UNIFORM_BUFFER,
            )?;
            let albedo_view = resolved
                .albedo_slot
                .and_then(|i| textures.get(i))
                .and_then(|t| t.as_ref())
                .map(|t| t.view)
                .unwrap_or(white_view);
            let normal_view = resolved
                .normal_slot
                .and_then(|i| textures.get(i))
                .and_then(|t| t.as_ref())
                .map(|t| t.view)
                .unwrap_or(default_normal_view);
            let rough_view = resolved
                .roughness_slot
                .and_then(|i| textures.get(i))
                .and_then(|t| t.as_ref())
                .map(|t| t.view)
                .unwrap_or(white_view);
            let metal_view = resolved
                .metallic_slot
                .and_then(|i| textures.get(i))
                .and_then(|t| t.as_ref())
                .map(|t| t.view)
                .unwrap_or(white_view);
            let height_view = resolved
                .height_slot
                .and_then(|i| textures.get(i))
                .and_then(|t| t.as_ref())
                .map(|t| t.view)
                .unwrap_or(white_view);

            let ds_layouts = [descriptor_set_layout; MAX_FRAMES_IN_FLIGHT];
            let ds_alloc = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(descriptor_pool)
                .set_layouts(&ds_layouts);
            let ds_vec = unsafe { device.allocate_descriptor_sets(&ds_alloc)? };
            let descriptor_sets = [ds_vec[0], ds_vec[1]];
            write_pbr_descriptor_sets(
                &device,
                &descriptor_sets,
                shared_sampler,
                shadow_depth_view,
                shadow_sampler,
                albedo_view,
                normal_view,
                rough_view,
                metal_view,
                height_view,
                &frame_ubo_buffers,
                ubo_buffer,
                local_shadow_cube_view,
                local_shadow_sampler,
            );
            materials.push(Some(VulkanMaterial {
                ubo_buffer,
                ubo_memory,
                descriptor_sets,
            }));
        }

        let mut mesh_infos = Vec::with_capacity(scene.meshes.len());
        let mut custom_mesh_buffers = Vec::with_capacity(scene.meshes.len());
        let mut instance_buffers = Vec::with_capacity(scene.meshes.len());
        for (i, mesh) in scene.meshes.iter().enumerate() {
            let (first_index, index_count) = mesh_ranges[i];
            let mat = scene.materials.get(mesh.material_index);
            let mat_opt = if mat.is_some() {
                Some(mesh.material_index)
            } else {
                None
            };
            let diffuse = mat.map(|m| m.diffuse).unwrap_or([0.8, 0.8, 0.8]);
            let alpha_mode = mat.map(|m| m.alpha_mode).unwrap_or(AlphaMode::Opaque);
            let tex_name = mat.map(|m| m.diffuse_texname.as_str()).unwrap_or("");
            let is_blank_name = tex_name.is_empty() || tex_name == "DEFAULT_BLANK_TEXTURE.png";
            let tex_idx = if tex_name.is_empty() {
                0
            } else {
                texture_by_key
                    .get(&(tex_name.to_string(), TextureColorSpace::Srgb))
                    .copied()
                    .unwrap_or(0)
            };
            let has_custom_texture = !is_blank_name && tex_idx > 0;
            mesh_infos.push(MeshRenderInfo {
                first_index,
                index_count,
                texture_index: tex_idx,
                material_index: mat_opt,
                alpha_mode,
                material_diffuse: [
                    diffuse[0],
                    diffuse[1],
                    diffuse[2],
                    if has_custom_texture { 1.0 } else { 0.0 },
                ],
                alive: true,
                has_custom_buffers: false,
                lod_ranges: mesh_lod_ranges[i].clone(),
            });
            custom_mesh_buffers.push(None);
            instance_buffers.push(None);
        }
        let mesh_instance_cpu = vec![None; scene.meshes.len()];

        let initial_matrices: Vec<Mat4> = scene.meshes.iter().map(|m| *m.matrix.borrow()).collect();
        let initial_normal_cols: Vec<[[f32; 4]; 3]> = initial_matrices
            .iter()
            .copied()
            .map(compute_normal_matrix_cols)
            .collect();
        let visible_meshes = Vec::with_capacity(scene.meshes.len());

        let post_resources = if hdr_target {
            let depth_src_view = ssr_depth_resolve_view.unwrap_or(depth_view);
            PostProcessResources::create(
                &instance,
                physical_device,
                &device,
                swapchain_extent,
                color_format,
                depth_format,
                hdr_color_view,
                depth_src_view,
                pipeline_layout,
                &shader.vertex_spv,
            )
            .ok()
        } else {
            None
        };

        let initial_perm_key = crate::shader::ShaderPermutationKey::new(0, 1, false, true);
        let mut shader_permutation_cache =
            crate::shader::ShaderPermutationCache::<CachedShaderModules>::with_default_capacity();
        if let (Ok(vm), Ok(fm)) = (
            create_shader_module(&device, &shader.vertex_spv),
            create_shader_module(&device, &shader.fragment_spv),
        ) {
            shader_permutation_cache.insert(
                initial_perm_key,
                CachedShaderModules {
                    vert_module: vm,
                    frag_module: fm,
                },
            );
        }

        Ok((
            Self {
                _entry: entry,
                instance,
                surface_loader,
                surface,
                physical_device,
                device,
                graphics_queue,
                queue_family_index,
                swapchain_loader,
                swapchain,
                swapchain_format,
                swapchain_extent,
                swapchain_image_layouts: vec![vk::ImageLayout::UNDEFINED; swapchain_images.len()],
                swapchain_images,
                swapchain_image_views,
                hdr_target,
                hdr_format: color_format,
                hdr_color_image,
                hdr_color_memory,
                hdr_color_view,
                tonemapping_enabled: true,
                oit_enabled: false,
                post_chain: default_post_chain(),
                post_resources,
                reflection_probes: Vec::new(),
                probe_uniform_dirty: true,
                probe_render_pass: vk::RenderPass::null(),
                probe_face_image: vk::Image::null(),
                probe_face_memory: vk::DeviceMemory::null(),
                probe_face_view: vk::ImageView::null(),
                probe_depth: (
                    vk::Image::null(),
                    vk::DeviceMemory::null(),
                    vk::ImageView::null(),
                ),
                probe_pipeline_layout: vk::PipelineLayout::null(),
                probe_pipeline: vk::Pipeline::null(),
                probe_framebuffers: [vk::Framebuffer::null(); 6],
                selected_lod_ranges: Vec::new(),
                auto_instancing_enabled: true,
                auto_instance_buffers: [(
                    vk::Buffer::null(),
                    vk::DeviceMemory::null(),
                    std::ptr::null_mut(),
                ); MAX_FRAMES_IN_FLIGHT],
                auto_instance_capacity: 0,
                mesh_bounds: scene.meshes.iter().map(|m| (m.center, m.radius)).collect(),
                mesh_lod_ranges: mesh_ranges
                    .iter()
                    .copied()
                    .zip(mesh_lod_ranges.iter().cloned())
                    .collect(),
                framebuffers,
                overlay_framebuffers,
                msaa_samples,
                msaa_color_image,
                msaa_color_memory,
                msaa_color_view,
                depth_format,
                depth_image,
                depth_memory,
                depth_view,
                render_pass,
                overlay_render_pass,
                descriptor_set_layout,
                pipeline_layout,
                graphics_pipeline,
                blend_pipeline,
                shader_permutation_cache,
                last_permutation_key: Some(initial_perm_key),
                active_shader_vert_spv: shader.vertex_spv.clone(),
                active_shader_frag_spv: shader.fragment_spv.clone(),
                command_pool,
                command_buffers,
                image_available_semaphores,
                render_finished_semaphores,
                in_flight_fences,
                images_in_flight,
                current_frame: 0,
                vertex_buffer,
                vertex_memory,
                index_buffer,
                index_memory,
                frame_ubo_buffers,
                frame_ubo_memories,
                frame_ubo_mapped,
                descriptor_pool,
                shared_sampler,
                default_normal_image,
                default_normal_memory,
                default_normal_view,
                default_material_ubo,
                default_material_ubo_mem,
                default_instance_buffer,
                default_instance_memory,
                textures,
                materials,
                transparent_scratch: Vec::new(),
                custom_mesh_buffers,
                instance_buffers,
                retired_buffers: [Vec::new(), Vec::new()],
                retired_textures: [Vec::new(), Vec::new()],
                retired_materials: [Vec::new(), Vec::new()],
                shadow_depth_format,
                shadow_render_pass,
                shadow_depth_image,
                shadow_depth_memory,
                shadow_depth_view,
                shadow_layer_views,
                shadow_sampler,
                shadow_framebuffers,
                local_lights_enabled: true,
                light_table: LightTable::with_capacity(MAX_LIGHTS),
                shadow_cascades: 3,
                last_cascade_count: 0,
                last_cascade_matrices: [Mat4::IDENTITY; MAX_SHADOW_CASCADES],
                shadow_descriptor_set_layout,
                shadow_descriptor_sets,
                shadow_pipeline_layout,
                shadow_pipeline,
                local_light_shadows_enabled: true,
                local_shadow_depth_format: shadow_depth_format,
                local_shadow_image,
                local_shadow_memory,
                local_shadow_cube_view,
                local_shadow_layer_views: Vec::new(),
                local_shadow_sampler,
                local_shadow_framebuffers: Vec::new(),
                local_shadow_layer_capacity: 0,
                skybox_vertex_buffer,
                skybox_vertex_memory,
                skybox_index_buffer,
                skybox_index_memory,
                skybox_descriptor_set_layout,
                skybox_pipeline_layout,
                skybox_pipeline,
                skybox_cubemap,
                skybox_enabled: true,
                skybox_has_cubemap,
                shadows_enabled: true,
                ray_tracing,
                mesh_instance_cpu,
                reflections_enabled: true,
                reflections_history_valid: false,
                swapchain_transfer_src,
                reflection_descriptor_set_layout,
                reflection_descriptor_sets,
                reflection_color_sampler,
                reflection_depth_sampler,
                reflection_history_color,
                reflection_history_color_memory,
                reflection_history_color_view,
                reflection_history_depth,
                reflection_history_depth_memory,
                reflection_history_depth_view,
                reflection_history_layout_ready: [true; MAX_FRAMES_IN_FLIGHT],
                ssr_depth_resolve_image,
                ssr_depth_resolve_memory,
                ssr_depth_resolve_view,
                forward_plus_enabled: true,
                forward_plus_set_layout,
                forward_plus_pool,
                forward_plus_sets,
                forward_plus_pipeline_layout,
                forward_plus_pipeline,
                forward_plus_buffers: [
                    (vk::Buffer::null(), vk::DeviceMemory::null()),
                    (vk::Buffer::null(), vk::DeviceMemory::null()),
                ],
                forward_plus_mapped: [std::ptr::null_mut(); MAX_FRAMES_IN_FLIGHT],
                forward_plus_capacity: 0,
                forward_plus_tiles: (1, 1),
                skin_descriptor_set_layout,
                skin_descriptor_pool,
                skin_descriptor_sets,
                skin_palette_buffers,
                skin_palette_caps,
                skin_influence_buffers,
                skin_influence_caps,
                mesh_skin_influences: vec![None; scene.meshes.len()],
                mesh_skin_indices: vec![0; scene.meshes.len()],
                mesh_base_vertices,
                skin_palettes: Vec::new(),
                skin_slot_ranges: vec![None; scene.meshes.len()],
                skin_influences_dirty: [false; MAX_FRAMES_IN_FLIGHT],
                skin_palettes_dirty: [false; MAX_FRAMES_IN_FLIGHT],
                overlay_pipeline_layout,
                overlay_depth_line_pipeline,
                overlay_xray_line_pipeline,
                overlay_xray_tri_pipeline,
                overlay_vertex_buffers,
                overlay_vertex_memories,
                overlay_vertex_mapped,
                overlay_vertex_caps: [INITIAL_OVERLAY_VERTEX_CAP; MAX_FRAMES_IN_FLIGHT],
                overlay_batch: OverlayBatch::new(),
                selected_mesh_indices: Vec::new(),
                overlay_scratch: Vec::new(),
                shadow_dirty: true,
                swapchain_dirty: false,
                last_light_pos: Vec3::ZERO,
                last_light_space_matrix: Mat4::IDENTITY,
                last_mesh_matrices: initial_matrices,
                last_mesh_normal_cols: initial_normal_cols,
                cached_scene_bounds: BoundingSphere {
                    center: Vec3::ZERO,
                    radius: 0.0,
                },
                cull_scratch: CullScratch::default(),
                visible_meshes,
                active_shader_name: shader.name.clone(),
                active_shader_vert_hash: hash_spirv_words(&shader.vertex_spv),
                active_shader_frag_hash: hash_spirv_words(&shader.fragment_spv),
                active_shadow_vert_hash: hash_spirv_words(&shader.shadow_vertex_spv),
                active_skybox_vert_hash: hash_spirv_words(&shader.skybox_vertex_spv),
                active_skybox_frag_hash: hash_spirv_words(&shader.skybox_fragment_spv),
                _renderer_guard: renderer_guard,
            },
            SceneGpuInit {
                mesh_infos,
                texture_by_key,
                texture_names,
            },
        ))
    }

    fn recreate_swapchain(&mut self, w: u32, h: u32) -> Result<bool, RendererError> {
        if w == 0 || h == 0 {
            return Ok(false);
        }

        unsafe {
            self.device.device_wait_idle()?;
            for &fb in &self.framebuffers {
                self.device.destroy_framebuffer(fb, None);
            }
            for &fb in &self.overlay_framebuffers {
                self.device.destroy_framebuffer(fb, None);
            }
            for &iv in &self.swapchain_image_views {
                self.device.destroy_image_view(iv, None);
            }
            if let Some(view) = self.msaa_color_view.take() {
                self.device.destroy_image_view(view, None);
            }
            if let Some(img) = self.msaa_color_image.take() {
                self.device.destroy_image(img, None);
            }
            if let Some(mem) = self.msaa_color_memory.take() {
                self.device.free_memory(mem, None);
            }
            self.device.destroy_image_view(self.depth_view, None);
            self.device.destroy_image(self.depth_image, None);
            self.device.free_memory(self.depth_memory, None);
            if let Some(view) = self.ssr_depth_resolve_view.take() {
                self.device.destroy_image_view(view, None);
            }
            if let Some(img) = self.ssr_depth_resolve_image.take() {
                self.device.destroy_image(img, None);
            }
            if let Some(mem) = self.ssr_depth_resolve_memory.take() {
                self.device.free_memory(mem, None);
            }
        }
        self.destroy_reflection_history();

        let old_swapchain = self.swapchain;
        let (swapchain, format, extent, images, transfer_src, transfer_dst) = create_swapchain(
            &self.surface_loader,
            &self.swapchain_loader,
            self.physical_device,
            self.surface,
            w,
            h,
            old_swapchain,
        )?;
        unsafe {
            self.swapchain_loader.destroy_swapchain(old_swapchain, None);
        }

        if images.len() != self.render_finished_semaphores.len() {
            let semaphore_info = vk::SemaphoreCreateInfo::default();
            unsafe {
                for &sem in &self.render_finished_semaphores {
                    self.device.destroy_semaphore(sem, None);
                }
            }
            let mut sems = Vec::with_capacity(images.len());
            for _ in 0..images.len() {
                sems.push(unsafe { self.device.create_semaphore(&semaphore_info, None)? });
            }
            self.render_finished_semaphores = sems;
        }
        self.images_in_flight = vec![vk::Fence::null(); images.len()];

        self.swapchain = swapchain;
        self.swapchain_format = format;
        self.swapchain_extent = extent;
        self.swapchain_image_layouts = vec![vk::ImageLayout::UNDEFINED; images.len()];
        self.swapchain_images = images;
        self.swapchain_transfer_src = transfer_src;
        // HDR targeting is decided once at surface creation; surface usage flags
        // are stable for the lifetime of the surface.
        let _ = transfer_dst;
        self.reflections_history_valid = false;
        self.swapchain_image_views = create_swapchain_image_views(
            &self.device,
            &self.swapchain_images,
            self.swapchain_format,
        )?;
        if self.hdr_target {
            unsafe {
                self.device.destroy_image_view(self.hdr_color_view, None);
                self.device.destroy_image(self.hdr_color_image, None);
                self.device.free_memory(self.hdr_color_memory, None);
            }
            let (img, mem, view) = create_image_and_view(
                &self.instance,
                self.physical_device,
                &self.device,
                self.swapchain_extent,
                self.hdr_format,
                vk::SampleCountFlags::TYPE_1,
                vk::ImageUsageFlags::COLOR_ATTACHMENT
                    | vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::SAMPLED,
                vk::ImageAspectFlags::COLOR,
            )?;
            self.hdr_color_image = img;
            self.hdr_color_memory = mem;
            self.hdr_color_view = view;
        }

        if self.msaa_samples != vk::SampleCountFlags::TYPE_1 {
            let (img, mem, view) = create_image_and_view(
                &self.instance,
                self.physical_device,
                &self.device,
                self.swapchain_extent,
                self.hdr_format,
                self.msaa_samples,
                vk::ImageUsageFlags::COLOR_ATTACHMENT,
                vk::ImageAspectFlags::COLOR,
            )?;
            self.msaa_color_image = Some(img);
            self.msaa_color_memory = Some(mem);
            self.msaa_color_view = Some(view);
        }

        let (depth_image, depth_memory, depth_view) = create_depth_resources(
            &self.instance,
            self.physical_device,
            &self.device,
            self.swapchain_extent,
            self.depth_format,
            self.msaa_samples,
            if self.msaa_samples == vk::SampleCountFlags::TYPE_1 {
                vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                    | vk::ImageUsageFlags::SAMPLED
                    | vk::ImageUsageFlags::TRANSFER_SRC
            } else {
                vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
            },
        )?;
        self.depth_image = depth_image;
        self.depth_memory = depth_memory;
        self.depth_view = depth_view;
        self.destroy_reflection_history();
        if self.msaa_samples != vk::SampleCountFlags::TYPE_1 {
            let (img, mem, view) = create_depth_resources(
                &self.instance,
                self.physical_device,
                &self.device,
                self.swapchain_extent,
                self.depth_format,
                vk::SampleCountFlags::TYPE_1,
                vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                    | vk::ImageUsageFlags::SAMPLED
                    | vk::ImageUsageFlags::TRANSFER_SRC,
            )?;
            self.ssr_depth_resolve_image = Some(img);
            self.ssr_depth_resolve_memory = Some(mem);
            self.ssr_depth_resolve_view = Some(view);
        }
        self.create_reflection_history()?;
        let color_views: Vec<vk::ImageView> = if self.hdr_target {
            vec![self.hdr_color_view]
        } else {
            self.swapchain_image_views.clone()
        };
        self.framebuffers = create_framebuffers(
            &self.device,
            self.render_pass,
            &color_views,
            self.msaa_color_view,
            self.depth_view,
            self.ssr_depth_resolve_view,
            self.swapchain_extent,
        )?;
        self.overlay_framebuffers = create_framebuffers(
            &self.device,
            self.overlay_render_pass,
            &color_views,
            self.msaa_color_view,
            self.depth_view,
            self.ssr_depth_resolve_view,
            self.swapchain_extent,
        )?;
        self.write_reflection_descriptors();
        self.write_probe_descriptor();
        if let Some(post) = self.post_resources.as_mut() {
            let depth_src_view = self.ssr_depth_resolve_view.unwrap_or(self.depth_view);
            post.rebuild(
                &self.instance,
                self.physical_device,
                &self.device,
                self.swapchain_extent,
                self.hdr_format,
                self.hdr_color_view,
                depth_src_view,
            )?;
        }

        Ok(true)
    }

    /// Destroys the local shadow atlas resources (must be called outside a
    /// frame; callers are expected to have waited for device idle).
    fn destroy_local_shadow_resources(&mut self) {
        unsafe {
            for fb in self.local_shadow_framebuffers.drain(..) {
                if fb != vk::Framebuffer::null() {
                    self.device.destroy_framebuffer(fb, None);
                }
            }
            for view in self.local_shadow_layer_views.drain(..) {
                self.device.destroy_image_view(view, None);
            }
            if self.local_shadow_cube_view != vk::ImageView::null() {
                self.device.destroy_image_view(self.local_shadow_cube_view, None);
                self.local_shadow_cube_view = vk::ImageView::null();
            }
            if self.local_shadow_image != vk::Image::null() {
                self.device.destroy_image(self.local_shadow_image, None);
                self.local_shadow_image = vk::Image::null();
            }
            if self.local_shadow_memory != vk::DeviceMemory::null() {
                self.device.free_memory(self.local_shadow_memory, None);
                self.local_shadow_memory = vk::DeviceMemory::null();
            }
        }
        self.local_shadow_layer_capacity = 0;
    }

    /// (Re)creates the local shadow cube atlas with `layers` cube faces
    /// (rounded up to a multiple of 6) and refreshes the lit descriptor set
    /// binding for it.
    fn recreate_local_shadow_resources(&mut self, layers: u32) -> Result<(), RendererError> {
        unsafe {
            self.device.device_wait_idle()?;
        }
        self.destroy_local_shadow_resources();
        let extent = vk::Extent2D {
            width: LOCAL_SHADOW_MAP_SIZE,
            height: LOCAL_SHADOW_MAP_SIZE,
        };
        let (image, memory, cube_view, layer_views) = create_local_shadow_resources(
            &self.instance,
            self.physical_device,
            &self.device,
            extent,
            self.local_shadow_depth_format,
            layers,
        )?;
        self.local_shadow_image = image;
        self.local_shadow_memory = memory;
        self.local_shadow_cube_view = cube_view;
        self.local_shadow_layer_views = layer_views;
        self.local_shadow_layer_capacity = round_local_shadow_layers(layers);
        for view in &self.local_shadow_layer_views {
            let fb_info = vk::FramebufferCreateInfo::default()
                .render_pass(self.shadow_render_pass)
                .attachments(std::slice::from_ref(view))
                .width(LOCAL_SHADOW_MAP_SIZE)
                .height(LOCAL_SHADOW_MAP_SIZE)
                .layers(1);
            let fb = unsafe { self.device.create_framebuffer(&fb_info, None)? };
            self.local_shadow_framebuffers.push(fb);
        }
        self.write_local_shadow_descriptors();
        Ok(())
    }

    /// Rewrites the `localShadowCube` binding (set 0, binding 7) on every live
    /// material descriptor set with the current cube-array view + sampler.
    fn write_local_shadow_descriptors(&mut self) {
        if self.local_shadow_cube_view == vk::ImageView::null() {
            return;
        }
        let info = [vk::DescriptorImageInfo::default()
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .image_view(self.local_shadow_cube_view)
            .sampler(self.local_shadow_sampler)];
        let mut writes = Vec::new();
        for slot in self.materials.iter().flatten() {
            for set in slot.descriptor_sets {
                writes.push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(LOCAL_SHADOW_BINDING)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(&info),
                );
            }
        }
        unsafe { self.device.update_descriptor_sets(&writes, &[]) };
    }

    fn current_permutation_key(&self) -> crate::shader::ShaderPermutationKey {
        crate::shader::ShaderPermutationKey::new(
            if self.local_lights_enabled {
                self.light_table.len()
            } else {
                0
            },
            self.shadow_cascades,
            self.ray_tracing.active() && self.active_shader_name == "default",
            self.tonemapping_enabled,
        )
    }

    fn ensure_permutation_cached(&mut self, key: crate::shader::ShaderPermutationKey) {
        if self.shader_permutation_cache.get(&key).is_some() {
            return;
        }
        if self.active_shader_vert_spv.is_empty() || self.active_shader_frag_spv.is_empty() {
            return;
        }
        let Ok(vm) = create_shader_module(&self.device, &self.active_shader_vert_spv) else {
            return;
        };
        let fm = match create_shader_module(&self.device, &self.active_shader_frag_spv) {
            Ok(m) => m,
            Err(_) => {
                unsafe { self.device.destroy_shader_module(vm, None) };
                return;
            }
        };
        if let Some((_, evicted)) = self.shader_permutation_cache.insert(
            key,
            CachedShaderModules {
                vert_module: vm,
                frag_module: fm,
            },
        ) {
            unsafe {
                self.device.destroy_shader_module(evicted.frag_module, None);
                self.device.destroy_shader_module(evicted.vert_module, None);
            }
        }
    }

    fn ensure_shader(&mut self, shader: &Shader) -> Result<(), RendererError> {
        let vert_hash = hash_spirv_words(&shader.vertex_spv);
        let frag_hash = hash_spirv_words(&shader.fragment_spv);
        let shadow_vert_hash = hash_spirv_words(&shader.shadow_vertex_spv);
        let sky_vert_hash = hash_spirv_words(&shader.skybox_vertex_spv);
        let sky_frag_hash = hash_spirv_words(&shader.skybox_fragment_spv);

        let main_unchanged = self.active_shader_name == shader.name
            && self.active_shader_vert_hash == vert_hash
            && self.active_shader_frag_hash == frag_hash;
        let shadow_unchanged = self.active_shadow_vert_hash == shadow_vert_hash;
        let skybox_unchanged = self.active_skybox_vert_hash == sky_vert_hash
            && self.active_skybox_frag_hash == sky_frag_hash;
        if main_unchanged && shadow_unchanged && skybox_unchanged {
            return Ok(());
        }
        unsafe {
            self.device.device_wait_idle()?;
        }
        if !main_unchanged {
            unsafe {
                self.device.destroy_pipeline(self.blend_pipeline, None);
                self.device.destroy_pipeline(self.graphics_pipeline, None);
                self.device
                    .destroy_pipeline_layout(self.pipeline_layout, None);
                for entry in self.shader_permutation_cache.drain_values() {
                    self.device.destroy_shader_module(entry.frag_module, None);
                    self.device.destroy_shader_module(entry.vert_module, None);
                }
            }
            let vert_mod = create_shader_module(&self.device, &shader.vertex_spv)?;
            let frag_mod = match create_shader_module(&self.device, &shader.fragment_spv) {
                Ok(m) => m,
                Err(err) => {
                    unsafe { self.device.destroy_shader_module(vert_mod, None) };
                    return Err(err);
                }
            };
            let (pipeline_layout, graphics_pipeline, blend_pipeline) =
                match create_main_pipeline_with_modules(
                    &self.device,
                    self.render_pass,
                    self.descriptor_set_layout,
                    self.reflection_descriptor_set_layout,
                    self.forward_plus_set_layout,
                    self.skin_descriptor_set_layout,
                    self.msaa_samples,
                    vert_mod,
                    frag_mod,
                ) {
                    Ok(p) => p,
                    Err(err) => {
                        unsafe {
                            self.device.destroy_shader_module(frag_mod, None);
                            self.device.destroy_shader_module(vert_mod, None);
                        }
                        return Err(err);
                    }
                };
            let perm_key = self.current_permutation_key();
            if let Some((_, evicted)) = self.shader_permutation_cache.insert(
                perm_key,
                CachedShaderModules {
                    vert_module: vert_mod,
                    frag_module: frag_mod,
                },
            ) {
                unsafe {
                    self.device.destroy_shader_module(evicted.frag_module, None);
                    self.device.destroy_shader_module(evicted.vert_module, None);
                }
            }
            self.last_permutation_key = Some(perm_key);
            self.active_shader_vert_spv = shader.vertex_spv.clone();
            self.active_shader_frag_spv = shader.fragment_spv.clone();
            self.pipeline_layout = pipeline_layout;
            self.graphics_pipeline = graphics_pipeline;
            self.blend_pipeline = blend_pipeline;
            self.active_shader_name = shader.name.clone();
            self.active_shader_vert_hash = vert_hash;
            self.active_shader_frag_hash = frag_hash;
        }
        if !shadow_unchanged {
            unsafe {
                self.device.destroy_pipeline(self.shadow_pipeline, None);
                self.device
                    .destroy_pipeline_layout(self.shadow_pipeline_layout, None);
            }
            let (shadow_layout, shadow_pipeline) = create_shadow_graphics_pipeline(
                &self.device,
                self.shadow_render_pass,
                self.shadow_descriptor_set_layout,
                self.skin_descriptor_set_layout,
                shader,
            )?;
            self.shadow_pipeline_layout = shadow_layout;
            self.shadow_pipeline = shadow_pipeline;
            self.active_shadow_vert_hash = shadow_vert_hash;
            self.shadow_dirty = true;
        }
        if !skybox_unchanged {
            unsafe {
                self.device.destroy_pipeline(self.skybox_pipeline, None);
                self.device
                    .destroy_pipeline_layout(self.skybox_pipeline_layout, None);
            }
            let (skybox_layout, skybox_pipeline) = create_skybox_pipeline(
                &self.device,
                self.render_pass,
                self.skybox_descriptor_set_layout,
                self.msaa_samples,
                shader,
            )?;
            self.skybox_pipeline_layout = skybox_layout;
            self.skybox_pipeline = skybox_pipeline;
            self.active_skybox_vert_hash = sky_vert_hash;
            self.active_skybox_frag_hash = sky_frag_hash;
        }
        Ok(())
    }

    fn ensure_overlay_buffer_capacity(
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

    fn record_overlay_pass(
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
        let depth_line_count = self.overlay_scratch.len() as u32;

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
        let pc = OverlayPushConstants {
            view_proj: vp.to_cols_array_2d(),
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
                bytemuck::bytes_of(&pc),
            );
            if depth_line_count > 0 {
                self.device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.overlay_depth_line_pipeline,
                );
                self.device.cmd_draw(cmd, depth_line_count, 1, 0, 0);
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

    fn set_skybox_cubemap(&mut self, size: u32, pixels: &[u8]) -> Result<(), RendererError> {
        unsafe {
            self.device.device_wait_idle()?;
        }
        let (image, memory, view) = create_and_upload_cubemap_image(
            &self.instance,
            self.physical_device,
            &self.device,
            self.command_pool,
            self.graphics_queue,
            size,
            pixels,
        )?;
        unsafe {
            self.device
                .destroy_image_view(self.skybox_cubemap.view, None);
            self.device.destroy_image(self.skybox_cubemap.image, None);
            self.device.free_memory(self.skybox_cubemap.memory, None);
        }
        self.skybox_cubemap.image = image;
        self.skybox_cubemap.memory = memory;
        self.skybox_cubemap.view = view;
        self.skybox_cubemap.mip_levels = ibl_mip_count(size);
        // The replacement upload brings its own prefiltered IBL chain, so widen
        // the sampler's LOD range to match it.
        self.refresh_skybox_ibl_sampler(size)?;
        update_skybox_descriptor_sets(
            &self.device,
            &self.skybox_cubemap.descriptor_sets,
            view,
            self.skybox_cubemap.sampler,
            &self.frame_ubo_buffers,
        );
        self.skybox_has_cubemap = true;
        self.skybox_enabled = true;
        self.write_reflection_descriptors();
        Ok(())
    }

    /// Recreates the skybox sampler so its `max_lod` covers the prefiltered IBL
    /// chain of a freshly uploaded cubemap (B-090).
    fn refresh_skybox_ibl_sampler(&mut self, size: u32) -> Result<(), RendererError> {
        let sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .min_lod(0.0)
            .max_lod((ibl_mip_count(size) - 1) as f32)
            .anisotropy_enable(false)
            .max_anisotropy(1.0);
        let sampler = unsafe { self.device.create_sampler(&sampler_info, None)? };
        let old = std::mem::replace(&mut self.skybox_cubemap.sampler, sampler);
        unsafe { self.device.destroy_sampler(old, None) };
        Ok(())
    }

    fn destroy_reflection_history(&mut self) {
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

    fn create_reflection_history(&mut self) -> Result<(), RendererError> {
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

    /// Ensures the per-frame tile light list storage buffer exists and is
    /// mapped, growing (and rebinding descriptor set `frame`) when the tile
    /// count grows past the current allocation.
    fn ensure_forward_plus_buffer(
        &mut self,
        frame: usize,
        tile_count: usize,
    ) -> Result<*mut u8, RendererError> {
        let needed = (tile_count * crate::forward_plus::TILE_LIST_STRIDE * 4).max(4);
        if self.forward_plus_capacity >= needed
            && self.forward_plus_buffers[frame].0 != vk::Buffer::null()
        {
            return Ok(self.forward_plus_mapped[frame]);
        }
        unsafe {
            if self.forward_plus_buffers[frame].0 != vk::Buffer::null() {
                self.device.unmap_memory(self.forward_plus_buffers[frame].1);
                self.device
                    .destroy_buffer(self.forward_plus_buffers[frame].0, None);
                self.device
                    .free_memory(self.forward_plus_buffers[frame].1, None);
                self.forward_plus_buffers[frame] = (vk::Buffer::null(), vk::DeviceMemory::null());
                self.forward_plus_mapped[frame] = std::ptr::null_mut();
            }
            let alloc_capacity = needed.max(4096);
            let (buffer, memory) = create_buffer(
                &self.instance,
                self.physical_device,
                &self.device,
                alloc_capacity as vk::DeviceSize,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )?;
            let mapped = self.device.map_memory(
                memory,
                0,
                alloc_capacity as vk::DeviceSize,
                vk::MemoryMapFlags::empty(),
            )?;
            self.forward_plus_buffers[frame] = (buffer, memory);
            self.forward_plus_mapped[frame] = mapped as *mut u8;
            let buffer_info = [vk::DescriptorBufferInfo::default()
                .buffer(buffer)
                .offset(0)
                .range(alloc_capacity as vk::DeviceSize)];
            let ubo_info = [vk::DescriptorBufferInfo::default()
                .buffer(self.frame_ubo_buffers[frame])
                .offset(0)
                .range(std::mem::size_of::<FrameUniforms>() as vk::DeviceSize)];
            let writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(self.forward_plus_sets[frame])
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .buffer_info(&ubo_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(self.forward_plus_sets[frame])
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&buffer_info),
            ];
            self.device.update_descriptor_sets(&writes, &[]);
            self.forward_plus_capacity = alloc_capacity;
            Ok(self.forward_plus_mapped[frame])
        }
    }

    fn write_reflection_descriptors(&self) {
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

    fn capture_reflection_history(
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
            self.hdr_color_image
        } else {
            self.swapchain_images[image_index as usize]
        };
        let depth_src = if let Some(img) = self.ssr_depth_resolve_image {
            img
        } else {
            self.depth_image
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

    fn flush_retired_for_frame(&mut self, frame: usize) {
        unsafe {
            for buf in self.retired_buffers[frame].drain(..) {
                self.device.destroy_buffer(buf.buffer, None);
                self.device.free_memory(buf.memory, None);
            }
            for tex in self.retired_textures[frame].drain(..) {
                let _ = self
                    .device
                    .free_descriptor_sets(self.descriptor_pool, &tex.descriptor_sets);
                self.device.destroy_image_view(tex.view, None);
                self.device.destroy_image(tex.image, None);
                self.device.free_memory(tex.memory, None);
            }
            for mat in self.retired_materials[frame].drain(..) {
                let _ = self
                    .device
                    .free_descriptor_sets(self.descriptor_pool, &mat.descriptor_sets);
                self.device.destroy_buffer(mat.ubo_buffer, None);
                self.device.free_memory(mat.ubo_memory, None);
            }
        }
    }

    fn create_material_gpu(&self, mat: &ResolvedMaterial) -> Result<VulkanMaterial, RendererError> {
        let white_view = self
            .textures
            .first()
            .and_then(|t| t.as_ref())
            .map(|t| t.view)
            .ok_or_else(|| {
                RendererError::VulkanError("default white texture missing".to_string())
            })?;
        let mat_uniforms = mat.to_uniforms();
        let (ubo_buffer, ubo_memory) = upload_device_local_buffer(
            &self.instance,
            self.physical_device,
            &self.device,
            self.command_pool,
            self.graphics_queue,
            bytemuck::bytes_of(&mat_uniforms),
            vk::BufferUsageFlags::UNIFORM_BUFFER,
        )?;
        let albedo_view = mat
            .albedo_slot
            .and_then(|i| self.textures.get(i))
            .and_then(|t| t.as_ref())
            .map(|t| t.view)
            .unwrap_or(white_view);
        let normal_view = mat
            .normal_slot
            .and_then(|i| self.textures.get(i))
            .and_then(|t| t.as_ref())
            .map(|t| t.view)
            .unwrap_or(self.default_normal_view);
        let rough_view = mat
            .roughness_slot
            .and_then(|i| self.textures.get(i))
            .and_then(|t| t.as_ref())
            .map(|t| t.view)
            .unwrap_or(white_view);
        let metal_view = mat
            .metallic_slot
            .and_then(|i| self.textures.get(i))
            .and_then(|t| t.as_ref())
            .map(|t| t.view)
            .unwrap_or(white_view);
        let height_view = mat
            .height_slot
            .and_then(|i| self.textures.get(i))
            .and_then(|t| t.as_ref())
            .map(|t| t.view)
            .unwrap_or(white_view);

        let ds_layouts = [self.descriptor_set_layout; MAX_FRAMES_IN_FLIGHT];
        let ds_alloc = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(self.descriptor_pool)
            .set_layouts(&ds_layouts);
        let ds_vec = match unsafe { self.device.allocate_descriptor_sets(&ds_alloc) } {
            Ok(v) => v,
            Err(err) => {
                unsafe {
                    self.device.destroy_buffer(ubo_buffer, None);
                    self.device.free_memory(ubo_memory, None);
                }
                return Err(err.into());
            }
        };
        let descriptor_sets = [ds_vec[0], ds_vec[1]];
        write_pbr_descriptor_sets(
            &self.device,
            &descriptor_sets,
            self.shared_sampler,
            self.shadow_depth_view,
            self.shadow_sampler,
            albedo_view,
            normal_view,
            rough_view,
            metal_view,
            height_view,
            &self.frame_ubo_buffers,
            ubo_buffer,
            self.local_shadow_cube_view,
            self.local_shadow_sampler,
        );
        Ok(VulkanMaterial {
            ubo_buffer,
            ubo_memory,
            descriptor_sets,
        })
    }

    fn retire_material(&mut self, slot_idx: usize) {
        if let Some(Some(old)) = self.materials.get_mut(slot_idx).map(Option::take) {
            let f = self.current_frame;
            self.retired_materials[f].push(RetiredMaterial {
                ubo_buffer: old.ubo_buffer,
                ubo_memory: old.ubo_memory,
                descriptor_sets: old.descriptor_sets,
            });
        }
    }

    fn upload_mesh_buffer(&self, mesh: &Mesh) -> Result<(GpuMeshBuffer, u32), RendererError> {
        validate_mesh_indices(mesh)?;
        let (verts, indices): (Vec<VertexPbr>, Vec<u32>) = if mesh.vertices.is_empty() {
            (
                vec![VertexPbr {
                    position: [0.0, 0.0, 0.0],
                    normal: [0.0, 1.0, 0.0],
                    texcoord: [0.0, 0.0],
                    tangent: [1.0, 0.0, 0.0, 1.0],
                }],
                vec![0],
            )
        } else if mesh.indices.is_empty() {
            (
                generate_pbr_vertices(&mesh.vertices, &[]),
                (0..mesh.vertices.len() as u32).collect(),
            )
        } else {
            (
                generate_pbr_vertices(&mesh.vertices, &mesh.indices),
                mesh.indices.clone(),
            )
        };
        let index_count = if mesh.vertices.is_empty() {
            0
        } else {
            indices.len() as u32
        };
        let (vertex_buffer, vertex_memory) = upload_device_local_buffer(
            &self.instance,
            self.physical_device,
            &self.device,
            self.command_pool,
            self.graphics_queue,
            bytemuck::cast_slice(&verts),
            vk::BufferUsageFlags::VERTEX_BUFFER,
        )?;
        let (index_buffer, index_memory) = upload_device_local_buffer(
            &self.instance,
            self.physical_device,
            &self.device,
            self.command_pool,
            self.graphics_queue,
            bytemuck::cast_slice(&indices),
            vk::BufferUsageFlags::INDEX_BUFFER,
        )?;
        Ok((
            GpuMeshBuffer {
                vertex_buffer,
                vertex_memory,
                index_buffer,
                index_memory,
            },
            index_count,
        ))
    }

    fn retire_mesh_buffer(&mut self, slot_idx: usize) {
        if let Some(Some(old)) = self.custom_mesh_buffers.get_mut(slot_idx).map(Option::take) {
            let f = self.current_frame;
            self.retired_buffers[f].push(RetiredBuffer {
                buffer: old.vertex_buffer,
                memory: old.vertex_memory,
            });
            self.retired_buffers[f].push(RetiredBuffer {
                buffer: old.index_buffer,
                memory: old.index_memory,
            });
        }
    }

    fn retire_instance_buffer(&mut self, slot_idx: usize) {
        if let Some(Some(old)) = self.instance_buffers.get_mut(slot_idx).map(Option::take) {
            let f = self.current_frame;
            self.retired_buffers[f].push(RetiredBuffer {
                buffer: old.buffer,
                memory: old.memory,
            });
        }
    }

    fn upload_instance_buffer(
        &self,
        transforms: &[Mat4],
    ) -> Result<GpuInstanceBuffer, RendererError> {
        let data: Vec<InstanceData> = transforms
            .iter()
            .copied()
            .map(InstanceData::from_mat4)
            .collect();
        let (buffer, memory) = upload_device_local_buffer(
            &self.instance,
            self.physical_device,
            &self.device,
            self.command_pool,
            self.graphics_queue,
            bytemuck::cast_slice(&data),
            vk::BufferUsageFlags::VERTEX_BUFFER,
        )?;
        Ok(GpuInstanceBuffer {
            buffer,
            memory,
            count: transforms.len() as u32,
        })
    }

    fn upload_single_texture(
        &self,
        rgba: &[u8],
        width: u32,
        height: u32,
        color_space: TextureColorSpace,
    ) -> Result<VulkanTexture, RendererError> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| RendererError::VulkanError("texture dimensions overflow".to_string()))?;
        if width == 0 || height == 0 || rgba.len() != expected {
            return Err(RendererError::VulkanError(format!(
                "invalid RGBA texture data: {}x{} expects {} bytes, got {}",
                width,
                height,
                expected,
                rgba.len()
            )));
        }
        let mut uploaded = upload_rgba_textures_batch(
            &self.instance,
            self.physical_device,
            &self.device,
            self.command_pool,
            self.graphics_queue,
            self.descriptor_pool,
            self.descriptor_set_layout,
            self.shared_sampler,
            self.shadow_depth_view,
            self.shadow_sampler,
            self.default_normal_view,
            self.default_material_ubo,
            &self.frame_ubo_buffers,
            self.local_shadow_cube_view,
            self.local_shadow_sampler,
            &[DecodedRgba {
                width,
                height,
                pixels: rgba.to_vec(),
            }],
            &[color_space],
        )?;
        uploaded.pop().ok_or_else(|| {
            RendererError::VulkanError("failed to upload dynamic texture".to_string())
        })
    }

/// GL cube-face conventions for point-light shadow maps (B-089):
/// (face direction, up vector) for faces 0..5 in +X, -X, +Y, -Y, +Z, -Z order.
fn cube_face_dir_up(face: usize) -> (Vec3, Vec3) {
    match face {
        0 => (Vec3::X, Vec3::new(0.0, -1.0, 0.0)),
        1 => (-Vec3::X, Vec3::new(0.0, -1.0, 0.0)),
        2 => (Vec3::Y, Vec3::Z),
        3 => (-Vec3::Y, -Vec3::Z),
        4 => (Vec3::Z, Vec3::new(0.0, -1.0, 0.0)),
        _ => (-Vec3::Z, Vec3::new(0.0, -1.0, 0.0)),
    }
}

/// Picks an up vector that is not (anti)parallel to `dir` for spot shadow views.
fn spot_up_for_direction(dir: Vec3) -> Vec3 {
    let abs = dir.abs();
    if abs.y < abs.x && abs.y < abs.z {
        Vec3::Y
    } else if abs.x <= abs.z {
        Vec3::X
    } else {
        Vec3::Z
    }
}

    /// Records the local (point/spot) shadow pass into the cube-array atlas.
    /// Per enabled light × face, renders into
    /// `local_shadow_framebuffers[base_layer + face]` with push constants
    /// `material_diffuse = [1000 + face, light_slot, 0, 0]` (the shadow vertex
    /// shader treats x >= 1000 as the local-shadow path, B-089).
    fn record_local_shadow_pass(
        &self,
        cmd: vk::CommandBuffer,
        frame_idx: usize,
        light_slots: &[usize],
        mesh_infos: &[MeshRenderInfo],
    ) {
        if self.local_shadow_framebuffers.is_empty() {
            return;
        }
        let clear_values = [vk::ClearValue {
            depth_stencil: vk::ClearDepthStencilValue {
                depth: 1.0,
                stencil: 0,
            },
        }];
        unsafe {
            self.device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.shadow_pipeline);
            self.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.shadow_pipeline_layout,
                0,
                &[self.shadow_descriptor_sets[frame_idx]],
                &[],
            );
            self.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.shadow_pipeline_layout,
                1,
                &[self.skin_descriptor_sets[frame_idx]],
                &[],
            );
            self.device.cmd_set_viewport(
                cmd,
                0,
                &[vk::Viewport {
                    x: 0.0,
                    y: 0.0,
                    width: LOCAL_SHADOW_MAP_SIZE as f32,
                    height: LOCAL_SHADOW_MAP_SIZE as f32,
                    min_depth: 0.0,
                    max_depth: 1.0,
                }],
            );
            self.device.cmd_set_scissor(
                cmd,
                0,
                &[vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: vk::Extent2D {
                        width: LOCAL_SHADOW_MAP_SIZE,
                        height: LOCAL_SHADOW_MAP_SIZE,
                    },
                }],
            );
        }
        for &slot in light_slots {
            let light = match self.light_table.get(slot) {
                Some(l) => l,
                None => continue,
            };
            let face_count = if light.kind == LightType::Spot { 1 } else { 6 };
            let base_layer = slot * 6;
            for face in 0..face_count {
                let layer = base_layer + face;
                if layer as usize >= self.local_shadow_framebuffers.len() {
                    continue;
                }
                let rp_begin = vk::RenderPassBeginInfo::default()
                    .render_pass(self.shadow_render_pass)
                    .framebuffer(self.local_shadow_framebuffers[layer as usize])
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D {
                            width: LOCAL_SHADOW_MAP_SIZE,
                            height: LOCAL_SHADOW_MAP_SIZE,
                        },
                    })
                    .clear_values(&clear_values);
                unsafe {
                    self.device
                        .cmd_begin_render_pass(cmd, &rp_begin, vk::SubpassContents::INLINE);
                    let mut using_shared_buffers = true;
                    self.device
                        .cmd_bind_vertex_buffers(cmd, 0, &[self.vertex_buffer], &[0]);
                    self.device
                        .cmd_bind_index_buffer(cmd, self.index_buffer, 0, vk::IndexType::UINT32);
                    for (idx, info) in mesh_infos.iter().enumerate() {
                        if !info.alive || info.index_count == 0 {
                            continue;
                        }
                        if info.has_custom_buffers {
                            if let Some(Some(custom)) = self.custom_mesh_buffers.get(idx) {
                                self.device.cmd_bind_vertex_buffers(
                                    cmd,
                                    0,
                                    &[custom.vertex_buffer],
                                    &[0],
                                );
                                self.device.cmd_bind_index_buffer(
                                    cmd,
                                    custom.index_buffer,
                                    0,
                                    vk::IndexType::UINT32,
                                );
                                using_shared_buffers = false;
                            } else {
                                continue;
                            }
                        } else if !using_shared_buffers {
                            self.device
                                .cmd_bind_vertex_buffers(cmd, 0, &[self.vertex_buffer], &[0]);
                            self.device.cmd_bind_index_buffer(
                                cmd,
                                self.index_buffer,
                                0,
                                vk::IndexType::UINT32,
                            );
                            using_shared_buffers = true;
                        }
                        let pc = self.push_constants_for_mesh(
                            idx,
                            self.last_mesh_matrices[idx],
                            [[0.0; 4]; 3],
                            // x >= 1000 selects the local-shadow path:
                            // face = x - 1000, light slot = y.
                            [1000.0 + face as f32, slot as f32, 0.0, 0.0],
                        );
                        self.device.cmd_push_constants(
                            cmd,
                            self.shadow_pipeline_layout,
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
                        let (lod_first, lod_count) = self.selected_lod_ranges[idx];
                        self.device
                            .cmd_draw_indexed(cmd, lod_count, inst_count, lod_first, 0, 0);
                    }
                    self.device.cmd_end_render_pass(cmd);
                }
            }
        }
    }
}

/// `fn record_shadow_pass` follows: the cascade directional shadow pass.
impl VulkanState {
    fn record_shadow_pass(
        &self,
        cmd: vk::CommandBuffer,
        frame_idx: usize,
        mesh_infos: &[MeshRenderInfo],
    ) {
        let clear_values = [vk::ClearValue {
            depth_stencil: vk::ClearDepthStencilValue {
                depth: 1.0,
                stencil: 0,
            },
        }];
        let cascade_count = (self.shadow_cascades as usize).clamp(1, MAX_SHADOW_CASCADES);

        unsafe {
            self.device.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.shadow_pipeline,
            );
            self.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.shadow_pipeline_layout,
                0,
                &[self.shadow_descriptor_sets[frame_idx]],
                &[],
            );
            self.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.shadow_pipeline_layout,
                1,
                &[self.skin_descriptor_sets[frame_idx]],
                &[],
            );
            self.device.cmd_set_viewport(
                cmd,
                0,
                &[vk::Viewport {
                    x: 0.0,
                    y: 0.0,
                    width: SHADOW_MAP_SIZE as f32,
                    height: SHADOW_MAP_SIZE as f32,
                    min_depth: 0.0,
                    max_depth: 1.0,
                }],
            );
            self.device.cmd_set_scissor(
                cmd,
                0,
                &[vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: vk::Extent2D {
                        width: SHADOW_MAP_SIZE,
                        height: SHADOW_MAP_SIZE,
                    },
                }],
            );
        }
        for cascade in 0..cascade_count {
            let rp_begin = vk::RenderPassBeginInfo::default()
                .render_pass(self.shadow_render_pass)
                .framebuffer(self.shadow_framebuffers[cascade])
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: vk::Extent2D {
                        width: SHADOW_MAP_SIZE,
                        height: SHADOW_MAP_SIZE,
                    },
                })
                .clear_values(&clear_values);

            unsafe {
                self.device
                    .cmd_begin_render_pass(cmd, &rp_begin, vk::SubpassContents::INLINE);
                let mut using_shared_buffers = true;
                self.device
                    .cmd_bind_vertex_buffers(cmd, 0, &[self.vertex_buffer], &[0]);
                self.device
                    .cmd_bind_index_buffer(cmd, self.index_buffer, 0, vk::IndexType::UINT32);

                for (idx, info) in mesh_infos.iter().enumerate() {
                    if !info.alive || info.index_count == 0 {
                        continue;
                    }
                    if info.has_custom_buffers {
                        if let Some(Some(custom)) = self.custom_mesh_buffers.get(idx) {
                            self.device.cmd_bind_vertex_buffers(
                                cmd,
                                0,
                                &[custom.vertex_buffer],
                                &[0],
                            );
                            self.device.cmd_bind_index_buffer(
                                cmd,
                                custom.index_buffer,
                                0,
                                vk::IndexType::UINT32,
                            );
                            using_shared_buffers = false;
                        } else {
                            continue;
                        }
                    } else if !using_shared_buffers {
                        self.device
                            .cmd_bind_vertex_buffers(cmd, 0, &[self.vertex_buffer], &[0]);
                        self.device.cmd_bind_index_buffer(
                            cmd,
                            self.index_buffer,
                            0,
                            vk::IndexType::UINT32,
                        );
                        using_shared_buffers = true;
                    }
                    let pc = self.push_constants_for_mesh(
                        idx,
                        self.last_mesh_matrices[idx],
                        [[0.0; 4]; 3],
                        // x selects the cascade whose light-space matrix transforms this draw.
                        [cascade as f32, 0.0, 0.0, 0.0],
                    );
                    self.device.cmd_push_constants(
                        cmd,
                        self.shadow_pipeline_layout,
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
                    // The shadow pass uses the same LOD choice as the lit pass (recorded per mesh).
                    let (lod_first, lod_count) = self.selected_lod_ranges[idx];
                    self.device
                        .cmd_draw_indexed(cmd, lod_count, inst_count, lod_first, 0, 0);
                }
            }
            unsafe {
                self.device.cmd_end_render_pass(cmd);
            }
        }
    }

    fn render_frame(
        &mut self,
        win_w: u32,
        win_h: u32,
        shader: &Shader,
        camera: &Camera,
        scene: &Scene,
        scene_graph: &mut SceneGraph,
        cull_bvh: &mut CullBvh,
        mesh_infos: &[MeshRenderInfo],
    ) -> Result<RenderStats, RendererError> {
        // B-089: grow the local shadow cube atlas lazily when shadow-casting
        // local lights are present and exceed the allocated layer capacity.
        let local_light_count = if self.local_light_shadows_enabled && self.local_lights_enabled {
            self.light_table.len()
        } else {
            0
        };
        let required_layers = round_local_shadow_layers((local_light_count * 6) as u32);
        if local_light_count > 0 && required_layers > self.local_shadow_layer_capacity {
            self.recreate_local_shadow_resources(required_layers)?;
        }

        match classify_swapchain_extent(self.swapchain_dirty, self.swapchain_extent, win_w, win_h) {
            SwapchainExtentAction::SkipZero => {
                return Ok(RenderStats {
                    total_objects: scene.meshes.len(),
                    culled_objects: scene.meshes.len(),
                    msaa_samples: self.msaa_samples.as_raw(),
                    ..Default::default()
                });
            }
            SwapchainExtentAction::Recreate(w, h) => {
                if !self.recreate_swapchain(w, h)? {
                    return Ok(RenderStats {
                        total_objects: scene.meshes.len(),
                        culled_objects: scene.meshes.len(),
                        msaa_samples: self.msaa_samples.as_raw(),
                        ..Default::default()
                    });
                }
                self.swapchain_dirty = false;
            }
            SwapchainExtentAction::Keep => {}
        }

        self.ensure_shader(shader)?;

        let frame = self.current_frame;
        unsafe {
            self.device
                .wait_for_fences(&[self.in_flight_fences[frame]], true, u64::MAX)?;
        }
        self.flush_retired_for_frame(frame);

        let mut acquired_image_index = None;
        for attempt in 0..2 {
            let acquire = unsafe {
                self.swapchain_loader.acquire_next_image(
                    self.swapchain,
                    u64::MAX,
                    self.image_available_semaphores[frame],
                    vk::Fence::null(),
                )
            };
            match acquire {
                Ok((idx, suboptimal)) => {
                    if suboptimal {
                        self.swapchain_dirty = true;
                    }
                    acquired_image_index = Some(idx);
                    break;
                }
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) if attempt == 0 => {
                    self.swapchain_dirty = true;
                    if !self.recreate_swapchain(win_w, win_h)? {
                        return Ok(RenderStats {
                            total_objects: scene.meshes.len(),
                            culled_objects: scene.meshes.len(),
                            msaa_samples: self.msaa_samples.as_raw(),
                            ..Default::default()
                        });
                    }
                    self.swapchain_dirty = false;
                }
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                    self.swapchain_dirty = true;
                    return Ok(RenderStats {
                        total_objects: scene.meshes.len(),
                        culled_objects: scene.meshes.len(),
                        msaa_samples: self.msaa_samples.as_raw(),
                        ..Default::default()
                    });
                }
                Err(e) => return Err(RendererError::from(e)),
            }
        }
        let image_index = match acquired_image_index {
            Some(idx) => idx,
            None => {
                return Ok(RenderStats {
                    total_objects: scene.meshes.len(),
                    culled_objects: scene.meshes.len(),
                    msaa_samples: self.msaa_samples.as_raw(),
                    ..Default::default()
                });
            }
        };

        if let Some(&prev_fence) = self.images_in_flight.get(image_index as usize) {
            if prev_fence != vk::Fence::null() && prev_fence != self.in_flight_fences[frame] {
                unsafe {
                    self.device.wait_for_fences(&[prev_fence], true, u64::MAX)?;
                }
            }
        }
        if let Some(slot) = self.images_in_flight.get_mut(image_index as usize) {
            *slot = self.in_flight_fences[frame];
        }

        let cpu_start = std::time::Instant::now();

        // Detect mesh matrix updates (e.g. movable Torus) and incrementally refit BVH + normal matrices.
        let mut meshes_moved = false;
        for (idx, mesh) in scene.meshes.iter().enumerate() {
            if !mesh_infos.get(idx).map(|m| m.alive).unwrap_or(false) {
                continue;
            }
            let current = *mesh.matrix.borrow();
            if self.last_mesh_matrices.get(idx).copied() != Some(current) {
                if idx < self.last_mesh_matrices.len() {
                    self.last_mesh_matrices[idx] = current;
                    self.last_mesh_normal_cols[idx] = compute_normal_matrix_cols(current);
                }
                if let Some(sphere) = scene_graph.sync_mesh_matrix(idx, current) {
                    cull_bvh.update_mesh_bounds(idx, sphere);
                } else {
                    cull_bvh.mark_dirty();
                }
                meshes_moved = true;
                self.ray_tracing.dirty = true;
            }
        }
        scene_graph.refresh_dirty_transforms();
        scene_graph.propagate_visibility();
        cull_bvh.set_node_visibility(scene_graph);
        if cull_bvh.is_dirty() {
            *cull_bvh = CullBvh::build(scene_graph, 16);
            self.cached_scene_bounds = scene_graph.compute_scene_bounds();
            self.shadow_dirty = true;
        } else if meshes_moved {
            self.cached_scene_bounds = scene_graph.compute_scene_bounds();
            self.shadow_dirty = true;
        }

        let scene_bounds = if self.cached_scene_bounds.radius > 0.0 {
            self.cached_scene_bounds
        } else {
            BoundingSphere {
                center: Vec3::ZERO,
                radius: 1.0,
            }
        };
        let light_pos = Vec3::new(30.0, 60.0, 20.0);
        let light_moved = self.last_light_pos.distance(light_pos) > 0.001;
        let light_space_matrix = fit_directional_shadow_matrix(camera, &scene_bounds, light_pos);
        let cascade_count = (self.shadow_cascades as usize).clamp(1, MAX_SHADOW_CASCADES);
        let cascade_splits = shadow_cascade_splits(cascade_count);
        let mut cascade_matrices = [light_space_matrix; MAX_SHADOW_CASCADES];
        for (i, split) in cascade_splits.iter().enumerate().take(cascade_count) {
            cascade_matrices[i] = fit_cascade_shadow_matrix(camera, split[0], split[1], light_pos);
        }
        let cascade_changed = cascade_matrices != self.last_cascade_matrices
            || cascade_count != self.last_cascade_count;
        if cascade_changed {
            self.last_cascade_matrices = cascade_matrices;
            self.last_cascade_count = cascade_count;
        }

        let vw = self.swapchain_extent.width.max(1) as f32;
        let vh = self.swapchain_extent.height.max(1) as f32;
        let probe_position = self
            .reflection_probes
            .iter()
            .filter(|p| p.baked)
            .min_by(|a, b| {
                a.position
                    .distance_squared(camera.position)
                    .total_cmp(&b.position.distance_squared(camera.position))
            })
            .map(|p| [p.position.x, p.position.y, p.position.z, p.radius])
            .unwrap_or([0.0; 4]);

        // B-089: per-light cube/spot shadow matrices. Slot order matches the
        // packed LightUniforms array (live lights in slot order).
        let shadow_slot_count = if self.local_lights_enabled {
            self.light_table.len()
        } else {
            0
        };
        let local_shadows_enabled =
            self.local_light_shadows_enabled && self.local_lights_enabled && shadow_slot_count > 0;
        let mut local_shadows = [LocalShadowUniforms::default(); MAX_LIGHTS];
        if local_shadows_enabled {
            let near = 0.1f32;
            for (slot, light) in self.light_table.lights.iter().flatten().enumerate() {
                if slot >= MAX_LIGHTS {
                    break;
                }
                let entry = &mut local_shadows[slot];
                entry.position_far = [
                    light.position.x,
                    light.position.y,
                    light.position.z,
                    light.range.max(0.001),
                ];
                entry.params = [
                    (slot * 6) as f32,
                    if light.kind == LightType::Spot { 1.0 } else { 6.0 },
                    near,
                    1.0,
                ];
                if light.kind == LightType::Spot {
                    let dir = if light.direction.length_squared() > 1e-12 {
                        light.direction.normalize()
                    } else {
                        Vec3::new(0.0, -1.0, 0.0)
                    };
                    let up = spot_up_for_direction(dir);
                    let view = Mat4::look_at_rh(light.position, light.position + dir, up);
                    let proj = Mat4::perspective_rh_gl(
                        (2.0 * light.outer_cone.max(0.01)).clamp(0.01, std::f32::consts::PI - 0.01),
                        1.0,
                        near,
                        light.range.max(0.001),
                    ) * vulkan_clip_matrix();
                    let m = proj * view;
                    entry.spot_matrix = m.to_cols_array_2d();
                    entry.face_matrices[0] = entry.spot_matrix;
                } else {
                    let proj = Mat4::perspective_rh_gl(
                        std::f32::consts::FRAC_PI_2,
                        1.0,
                        near,
                        light.range.max(0.001),
                    ) * vulkan_clip_matrix();
                    for face in 0..6 {
                        let (dir, up) = cube_face_dir_up(face);
                        let view = Mat4::look_at_rh(light.position, light.position + dir, up);
                        entry.face_matrices[face] = (proj * view).to_cols_array_2d();
                    }
                }
            }
        }
        // Compositor gates resolved once per frame (B-091): a disabled node turns
        // its GPU work off without reordering the chain.
        let node_enabled = |pass: PostPass| -> bool {
            self.post_chain
                .iter()
                .any(|n| n.pass == pass && n.enabled)
        };
        let ssr_pass_enabled = node_enabled(PostPass::Ssr);
        let tonemap_pass_enabled = node_enabled(PostPass::Tonemap);
        let bloom_pass_enabled = node_enabled(PostPass::Bloom);
        let ssao_pass_enabled = node_enabled(PostPass::Ssao);
        let sr_enabled = self.reflections_enabled && ssr_pass_enabled;
        let tonemap_active = self.tonemapping_enabled && tonemap_pass_enabled;
        let bloom_active = self.hdr_target && self.post_resources.is_some() && bloom_pass_enabled;
        let ssao_active = self.hdr_target && self.post_resources.is_some() && ssao_pass_enabled;
        let oit_enabled = self.oit_enabled && self.hdr_target && self.post_resources.is_some();
        let oit_active;
        let perm_key = crate::shader::ShaderPermutationKey::new(
            if self.local_lights_enabled {
                self.light_table.len()
            } else {
                0
            },
            self.shadow_cascades,
            self.ray_tracing.active() && self.active_shader_name == "default",
            tonemap_active,
        );
        if self.last_permutation_key != Some(perm_key) {
            self.ensure_permutation_cached(perm_key);
            self.last_permutation_key = Some(perm_key);
        }

        let uniforms = FrameUniforms {
            projection: camera.projection_matrix,
            view: camera.modelview_matrix,
            light_space_matrix: light_space_matrix.to_cols_array_2d(),
            light_pos: [
                light_pos.x,
                light_pos.y,
                light_pos.z,
                if self.shadows_enabled { 1.0 } else { 0.0 },
            ],
            camera_pos: extract_camera_world_pos(&camera.modelview_matrix),
            reflection_params: [
                if sr_enabled { 1.0 } else { 0.0 },
                if self.skybox_enabled { 1.0 } else { 0.0 },
                if self.skybox_has_cubemap { 1.0 } else { 0.0 },
                if self.reflections_history_valid && self.swapchain_transfer_src {
                    1.0
                } else {
                    0.0
                },
            ],
            viewport: [vw, vh, 1.0 / vw, 1.0 / vh],
            inv_view_proj: reflection_inv_view_proj(
                &camera.projection_matrix,
                &camera.modelview_matrix,
            )
            .to_cols_array_2d(),
            light_params: [
                if self.local_lights_enabled { 1.0 } else { 0.0 },
                0.0,
                if tonemap_active { 1.0 } else { 0.0 },
                // Prefiltered IBL mip count (0 disables skybox-based IBL, B-090).
                if self.skybox_has_cubemap {
                    self.skybox_cubemap.mip_levels as f32
                } else {
                    0.0
                },
            ],
            lights: [LightUniforms::default(); MAX_LIGHTS],
            cascade_light_space: cascade_matrices.map(|m| m.to_cols_array_2d()),
            cascade_splits: [
                cascade_splits[0][1],
                cascade_splits[1][1],
                cascade_splits[2][1],
                cascade_count as f32,
            ],
            probe_position,
            local_shadows,
        };
        let mut uniforms = uniforms;
        let light_count = if self.local_lights_enabled {
            self.light_table.pack(&mut uniforms.lights)
        } else {
            0
        };
        uniforms.light_params[1] = light_count as f32;
        let forward_plus_active = self.forward_plus_enabled
            && self.local_lights_enabled
            && light_count > 0;
        let tile_dims = if forward_plus_active {
            crate::forward_plus::tile_grid(self.swapchain_extent.width, self.swapchain_extent.height)
        } else {
            (1, 1)
        };
        self.forward_plus_tiles = tile_dims;
        let tile_total = (tile_dims.0 * tile_dims.1) as usize;
        let forward_plus_mapped = if forward_plus_active {
            Some(self.ensure_forward_plus_buffer(frame, tile_total)?)
        } else {
            None
        };

        unsafe {
            std::ptr::copy_nonoverlapping(
                bytemuck::bytes_of(&uniforms).as_ptr(),
                self.frame_ubo_mapped[frame],
                std::mem::size_of::<FrameUniforms>(),
            );
        }

        let rt_wanted = self.ray_tracing.enabled
            && self.ray_tracing.supported
            && self.active_shader_name == "default";
        if rt_wanted && (self.ray_tracing.dirty || !self.ray_tracing.built) {
            self.rebuild_ray_tracing(scene, mesh_infos)?;
        }
        let rt_active = rt_wanted && self.ray_tracing.active();
        let forward_plus_active = forward_plus_active && !rt_active;

        let need_shadow_pass = self.shadows_enabled
            && !rt_active
            && (self.shadow_dirty
                || light_moved
                || cascade_changed
                || self.last_light_space_matrix != light_space_matrix);
        if need_shadow_pass {
            self.last_light_pos = light_pos;
            self.last_light_space_matrix = light_space_matrix;
            self.shadow_dirty = false;
        }

        unsafe {
            self.device.reset_fences(&[self.in_flight_fences[frame]])?;
            self.device.reset_command_buffer(
                self.command_buffers[frame],
                vk::CommandBufferResetFlags::empty(),
            )?;
        }

        let frustum = Frustum::from_modelview_and_projection_2d(
            &camera.modelview_matrix,
            &camera.projection_matrix,
        );
        cull_bvh.collect_visible_into(
            scene_graph,
            &frustum,
            &mut self.cull_scratch,
            &mut self.visible_meshes,
        );
        self.visible_meshes
            .sort_unstable_by_key(|&idx| mesh_infos[idx].texture_index);

        let cmd = self.command_buffers[frame];
        let begin_info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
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
        let rp_begin = vk::RenderPassBeginInfo::default()
            .render_pass(self.render_pass)
            .framebuffer(
                self.framebuffers[if self.hdr_target {
                    0
                } else {
                    image_index as usize
                }],
            )
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: self.swapchain_extent,
            })
            .clear_values(&clear_values);

        let viewport = vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: self.swapchain_extent.width as f32,
            height: self.swapchain_extent.height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let scissor = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: self.swapchain_extent,
        };

        let mut draw_calls = 0usize;
        let mut visible_indices = 0usize;
        let lit_layout = if rt_active {
            self.ray_tracing.pipeline_layout
        } else {
            self.pipeline_layout
        };
        let lit_pipeline = if rt_active {
            self.ray_tracing.graphics_pipeline
        } else {
            self.graphics_pipeline
        };
        let lit_blend_pipeline = if rt_active {
            self.ray_tracing.blend_pipeline
        } else {
            self.blend_pipeline
        };

        // Upload per-frame skeletal skinning matrices and influences before shadow/main passes (B-096).
        self.sync_skin_buffers(frame)?;

        let lod_selections = self.select_mesh_lods(camera);
        let auto_batches_drawn;
        unsafe {
            self.device.begin_command_buffer(cmd, &begin_info)?;
            if need_shadow_pass {
                self.record_shadow_pass(cmd, frame, mesh_infos);
            }
            // B-089: local point/spot shadow pass into the cube-array atlas.
            let local_shadow_slots: Vec<usize> = if self.local_light_shadows_enabled
                && self.local_lights_enabled
                && !self.local_shadow_framebuffers.is_empty()
            {
                self.light_table
                    .lights
                    .iter()
                    .enumerate()
                    .filter_map(|(slot, l)| l.as_ref().map(|_| slot))
                    .take(MAX_LIGHTS)
                    .collect()
            } else {
                Vec::new()
            };
            if !local_shadow_slots.is_empty() {
                self.record_local_shadow_pass(cmd, frame, &local_shadow_slots, mesh_infos);
            }
            if forward_plus_active {
                let mapped = forward_plus_mapped.expect("forward+ buffer mapped");
                // `ensure_forward_plus_buffer` allocates tile_count * STRIDE u32 words
                // (= * 4 bytes); slice by that word count, not the byte count.
                let words = tile_total * crate::forward_plus::TILE_LIST_STRIDE;
                let slice = std::slice::from_raw_parts_mut(mapped.cast::<u32>(), words);
                slice.fill(0);
                self.device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.forward_plus_pipeline,
                );
                self.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.forward_plus_pipeline_layout,
                    0,
                    &[self.forward_plus_sets[frame]],
                    &[],
                );
                self.device.cmd_dispatch(
                    cmd,
                    tile_dims.0,
                    tile_dims.1,
                    1,
                );
                let compute_barrier = vk::BufferMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(self.forward_plus_buffers[frame].0)
                    .offset(0)
                    .size(vk::WHOLE_SIZE);
                self.device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[compute_barrier],
                    &[],
                );
            }
            self.device
                .cmd_begin_render_pass(cmd, &rp_begin, vk::SubpassContents::INLINE);
            self.device.cmd_set_viewport(cmd, 0, &[viewport]);
            self.device.cmd_set_scissor(cmd, 0, &[scissor]);

            self.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                lit_layout,
                1,
                &[self.reflection_descriptor_sets[frame]],
                &[],
            );
            if rt_active {
                self.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    lit_layout,
                    2,
                    &[self.ray_tracing.descriptor_set],
                    &[],
                );
            }
            self.device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, lit_pipeline);
            if forward_plus_active {
                self.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    lit_layout,
                    2,
                    &[self.forward_plus_sets[frame]],
                    &[],
                );
            }
            self.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                lit_layout,
                3,
                &[self.skin_descriptor_sets[frame]],
                &[],
            );
            let mut using_shared_buffers = true;
            self.device
                .cmd_bind_vertex_buffers(cmd, 0, &[self.vertex_buffer], &[0]);
            self.device
                .cmd_bind_index_buffer(cmd, self.index_buffer, 0, vk::IndexType::UINT32);

            self.transparent_scratch.clear();
            let cam_pos = Vec3::new(
                uniforms.camera_pos[0],
                uniforms.camera_pos[1],
                uniforms.camera_pos[2],
            );

            let mut last_bound_ds: Option<vk::DescriptorSet> = None;
            let tex_len = self.textures.len();

            // Automatic instancing: visible shared-buffer opaque meshes that share a
            // material (>= AUTO_BATCH_MIN_COUNT) are drawn in instanced batches below.
            let batch_items: Vec<(usize, Option<usize>, (u32, u32))> = self
                .visible_meshes
                .iter()
                .filter_map(|&mesh_idx| {
                    let info = mesh_infos.get(mesh_idx)?;
                    let (base, _) = self.mesh_lod_ranges.get(mesh_idx)?;
                    let lod = self
                        .selected_lod_ranges
                        .get(mesh_idx)
                        .copied()
                        .unwrap_or(*base);
                    (info.alive
                        && info.index_count > 0
                        && !info.has_custom_buffers
                        && !self.is_mesh_skinned(mesh_idx)
                        && info.alpha_mode != AlphaMode::Blend
                        && info.material_index.is_some())
                    .then_some((mesh_idx, info.material_index, lod))
                })
                .collect();
            let (auto_batches, batched_meshes) = if self.auto_instancing_enabled {
                plan_auto_batches(&batch_items, AUTO_BATCH_MIN_COUNT)
            } else {
                (Vec::new(), Vec::new())
            };
            auto_batches_drawn = auto_batches.len();

            for &mesh_idx in &self.visible_meshes {
                if batched_meshes.binary_search(&mesh_idx).is_ok() {
                    continue;
                }
                let Some(info) = mesh_infos.get(mesh_idx) else {
                    continue;
                };
                if !info.alive || info.index_count == 0 {
                    continue;
                }
                if info.alpha_mode == AlphaMode::Blend {
                    let center = self.last_mesh_matrices[mesh_idx].w_axis.truncate();
                    let dist_sq = center.distance_squared(cam_pos);
                    self.transparent_scratch.push((dist_sq, mesh_idx));
                    continue;
                }
                if info.has_custom_buffers {
                    if let Some(Some(custom)) = self.custom_mesh_buffers.get(mesh_idx) {
                        self.device
                            .cmd_bind_vertex_buffers(cmd, 0, &[custom.vertex_buffer], &[0]);
                        self.device.cmd_bind_index_buffer(
                            cmd,
                            custom.index_buffer,
                            0,
                            vk::IndexType::UINT32,
                        );
                        using_shared_buffers = false;
                    } else {
                        continue;
                    }
                } else if !using_shared_buffers {
                    self.device
                        .cmd_bind_vertex_buffers(cmd, 0, &[self.vertex_buffer], &[0]);
                    self.device.cmd_bind_index_buffer(
                        cmd,
                        self.index_buffer,
                        0,
                        vk::IndexType::UINT32,
                    );
                    using_shared_buffers = true;
                }
                draw_calls += 1;
                visible_indices += info.index_count as usize;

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
                    if last_bound_ds != Some(ds) {
                        if rt_active {
                            self.device.cmd_bind_descriptor_sets(
                                cmd,
                                vk::PipelineBindPoint::GRAPHICS,
                                lit_layout,
                                0,
                                &[
                                    ds,
                                    self.reflection_descriptor_sets[frame],
                                    self.ray_tracing.descriptor_set,
                                ],
                                &[],
                            );
                        } else {
                            self.device.cmd_bind_descriptor_sets(
                                cmd,
                                vk::PipelineBindPoint::GRAPHICS,
                                lit_layout,
                                0,
                                &[ds, self.reflection_descriptor_sets[frame]],
                                &[],
                            );
                            self.device.cmd_bind_descriptor_sets(
                                cmd,
                                vk::PipelineBindPoint::GRAPHICS,
                                lit_layout,
                                1,
                                &[self.reflection_descriptor_sets[frame]],
                                &[],
                            );
                        }
                        last_bound_ds = Some(ds);
                    }
                }

                let pc = self.push_constants_for_mesh(
                    mesh_idx,
                    self.last_mesh_matrices[mesh_idx],
                    self.last_mesh_normal_cols[mesh_idx],
                    info.material_diffuse,
                );
                self.device.cmd_push_constants(
                    cmd,
                    lit_layout,
                    vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                    0,
                    bytemuck::bytes_of(&pc),
                );
                let (inst_buf, inst_count) = self
                    .instance_buffers
                    .get(mesh_idx)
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

            // Instanced batches: one descriptor bind per material, one draw per geometry group.
            if !auto_batches.is_empty() {
                if !using_shared_buffers {
                    self.device
                        .cmd_bind_vertex_buffers(cmd, 0, &[self.vertex_buffer], &[0]);
                    self.device.cmd_bind_index_buffer(
                        cmd,
                        self.index_buffer,
                        0,
                        vk::IndexType::UINT32,
                    );
                }
                let total_members: usize = auto_batches
                    .iter()
                    .flat_map(|b| b.groups.iter().map(|g| g.2.len()))
                    .sum();
                match self.ensure_auto_instance_buffer(frame, total_members) {
                    Ok(dst) => {
                        let mut slot = 0usize;
                        for batch in &auto_batches {
                            let ds = batch
                                .material_index
                                .and_then(|mi| self.materials.get(mi))
                                .and_then(|m| m.as_ref())
                                .map(|m| m.descriptor_sets[frame]);
                            if let Some(ds) = ds {
                                if rt_active {
                                    self.device.cmd_bind_descriptor_sets(
                                        cmd,
                                        vk::PipelineBindPoint::GRAPHICS,
                                        lit_layout,
                                        0,
                                        &[
                                            ds,
                                            self.reflection_descriptor_sets[frame],
                                            self.ray_tracing.descriptor_set,
                                        ],
                                        &[],
                                    );
                                } else {
                                    self.device.cmd_bind_descriptor_sets(
                                        cmd,
                                        vk::PipelineBindPoint::GRAPHICS,
                                        lit_layout,
                                        0,
                                        &[ds, self.reflection_descriptor_sets[frame]],
                                        &[],
                                    );
                                }
                            }
                            let pc = PushConstants {
                                model: Mat4::IDENTITY.to_cols_array_2d(),
                                normal_cols: [
                                    [0.0, 0.0, 0.0, 0.0],
                                    [0.0, 0.0, 0.0, 0.0],
                                    [0.0, 0.0, 0.0, 0.0],
                                ],
                                material_diffuse: batch
                                    .material_index
                                    .and_then(|mi| {
                                        mesh_infos.iter().find(|i| i.material_index == Some(mi))
                                    })
                                    .map(|i| i.material_diffuse)
                                    .unwrap_or([1.0, 1.0, 1.0, 0.0]),
                            };
                            self.device.cmd_push_constants(
                                cmd,
                                lit_layout,
                                vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                                0,
                                bytemuck::bytes_of(&pc),
                            );
                            for (first, count, members) in &batch.groups {
                                for (k, &mesh_idx) in members.iter().enumerate() {
                                    *dst.add(slot + k) =
                                        InstanceData::from_mat4(self.last_mesh_matrices[mesh_idx]);
                                }
                                let inst_buf = self.auto_instance_buffers[frame].0;
                                self.device.cmd_bind_vertex_buffers(
                                    cmd,
                                    1,
                                    &[inst_buf],
                                    &[(slot * std::mem::size_of::<InstanceData>())
                                        as vk::DeviceSize],
                                );
                                self.device.cmd_draw_indexed(
                                    cmd,
                                    *count,
                                    members.len() as u32,
                                    *first,
                                    0,
                                    0,
                                );
                                slot += members.len();
                                draw_calls += 1;
                                visible_indices += (*count as usize) * members.len();
                            }
                        }
                    }
                    Err(_) => {
                        // Fall back to individual draws for every batched mesh.
                        for &mesh_idx in &batched_meshes {
                            if let Some(info) = mesh_infos.get(mesh_idx) {
                                let (first, count) = self.selected_lod_ranges[mesh_idx];
                                let pc = PushConstants {
                                    model: self.last_mesh_matrices[mesh_idx].to_cols_array_2d(),
                                    normal_cols: self.last_mesh_normal_cols[mesh_idx],
                                    material_diffuse: info.material_diffuse,
                                };
                                self.device.cmd_push_constants(
                                    cmd,
                                    lit_layout,
                                    vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                                    0,
                                    bytemuck::bytes_of(&pc),
                                );
                                self.device.cmd_bind_vertex_buffers(
                                    cmd,
                                    1,
                                    &[self.default_instance_buffer],
                                    &[0],
                                );
                                self.device.cmd_draw_indexed(cmd, count, 1, first, 0, 0);
                                draw_calls += 1;
                                visible_indices += count as usize;
                            }
                        }
                    }
                }
                // Restore the identity instance binding for later passes.
                self.device
                    .cmd_bind_vertex_buffers(cmd, 1, &[self.default_instance_buffer], &[0]);
            }

            // Draw skybox after opaque geometry so early-Z rejects occluded background fragments.
            if self.skybox_enabled {
                self.device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.skybox_pipeline,
                );
                self.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.skybox_pipeline_layout,
                    0,
                    &[self.skybox_cubemap.descriptor_sets[frame]],
                    &[],
                );
                self.device
                    .cmd_bind_vertex_buffers(cmd, 0, &[self.skybox_vertex_buffer], &[0]);
                self.device.cmd_bind_index_buffer(
                    cmd,
                    self.skybox_index_buffer,
                    0,
                    vk::IndexType::UINT32,
                );
                let sky_pc = SkyboxPushConstants {
                    params: [
                        if self.skybox_has_cubemap { 1.0 } else { 0.0 },
                        1.0,
                        0.0,
                        0.0,
                    ],
                };
                self.device.cmd_push_constants(
                    cmd,
                    self.skybox_pipeline_layout,
                    vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                    0,
                    bytemuck::bytes_of(&sky_pc),
                );
                self.device
                    .cmd_draw_indexed(cmd, SKYBOX_CUBE_INDICES.len() as u32, 1, 0, 0, 0);
            }

            // Draw alpha-blended transparent meshes back-to-front after skybox when OIT is off.
            oit_active = oit_enabled && !self.transparent_scratch.is_empty();
            if !self.transparent_scratch.is_empty() && !oit_active {
                self.transparent_scratch
                    .sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
                self.device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    lit_blend_pipeline,
                );
                self.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    lit_layout,
                    1,
                    &[self.reflection_descriptor_sets[frame]],
                    &[],
                );
                if rt_active {
                    self.device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        lit_layout,
                        2,
                        &[self.ray_tracing.descriptor_set],
                        &[],
                    );
                }
                self.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    lit_layout,
                    3,
                    &[self.skin_descriptor_sets[frame]],
                    &[],
                );
                let mut using_shared_t = false;
                let mut last_bound_ds_t: Option<vk::DescriptorSet> = None;
                for &(_, mesh_idx) in &self.transparent_scratch {
                    let info = &mesh_infos[mesh_idx];
                    if info.has_custom_buffers {
                        if let Some(Some(custom)) = self.custom_mesh_buffers.get(mesh_idx) {
                            self.device.cmd_bind_vertex_buffers(
                                cmd,
                                0,
                                &[custom.vertex_buffer],
                                &[0],
                            );
                            self.device.cmd_bind_index_buffer(
                                cmd,
                                custom.index_buffer,
                                0,
                                vk::IndexType::UINT32,
                            );
                            using_shared_t = false;
                        } else {
                            continue;
                        }
                    } else if !using_shared_t {
                        self.device
                            .cmd_bind_vertex_buffers(cmd, 0, &[self.vertex_buffer], &[0]);
                        self.device.cmd_bind_index_buffer(
                            cmd,
                            self.index_buffer,
                            0,
                            vk::IndexType::UINT32,
                        );
                        using_shared_t = true;
                    }
                    draw_calls += 1;
                    visible_indices += info.index_count as usize;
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
                        if last_bound_ds_t != Some(ds) {
                            if rt_active {
                                self.device.cmd_bind_descriptor_sets(
                                    cmd,
                                    vk::PipelineBindPoint::GRAPHICS,
                                    lit_layout,
                                    0,
                                    &[
                                        ds,
                                        self.reflection_descriptor_sets[frame],
                                        self.ray_tracing.descriptor_set,
                                    ],
                                    &[],
                                );
                            } else {
                                self.device.cmd_bind_descriptor_sets(
                                    cmd,
                                    vk::PipelineBindPoint::GRAPHICS,
                                    lit_layout,
                                    0,
                                    &[ds, self.reflection_descriptor_sets[frame]],
                                    &[],
                                );
                            }
                            last_bound_ds_t = Some(ds);
                        }
                    }
                    let pc = self.push_constants_for_mesh(
                        mesh_idx,
                        self.last_mesh_matrices[mesh_idx],
                        self.last_mesh_normal_cols[mesh_idx],
                        info.material_diffuse,
                    );
                    self.device.cmd_push_constants(
                        cmd,
                        lit_layout,
                        vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                        0,
                        bytemuck::bytes_of(&pc),
                    );
                    let (inst_buf, inst_count) = self
                        .instance_buffers
                        .get(mesh_idx)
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

            self.device.cmd_end_render_pass(cmd);
            self.capture_reflection_history(cmd, frame, image_index);

            // Weighted blended OIT accumulation pass (B-097): draws transparent
            // meshes unsorted into accum (RGBA16F) + revealage (R16F) against the
            // read-only scene depth buffer.
            if oit_active {
                if let Some(post) = self.post_resources.as_ref() {
                    let oit_begin = vk::RenderPassBeginInfo::default()
                        .render_pass(post.oit_render_pass)
                        .framebuffer(post.oit_framebuffer)
                        .render_area(vk::Rect2D {
                            offset: vk::Offset2D { x: 0, y: 0 },
                            extent: self.swapchain_extent,
                        })
                        .clear_values(&[
                            vk::ClearValue {
                                color: vk::ClearColorValue {
                                    float32: [0.0, 0.0, 0.0, 0.0],
                                },
                            },
                            vk::ClearValue {
                                color: vk::ClearColorValue {
                                    float32: [1.0, 0.0, 0.0, 0.0],
                                },
                            },
                        ]);
                    self.device
                        .cmd_begin_render_pass(cmd, &oit_begin, vk::SubpassContents::INLINE);
                    self.device.cmd_set_viewport(cmd, 0, &[viewport]);
                    self.device.cmd_set_scissor(cmd, 0, &[scissor]);
                    self.device.cmd_bind_pipeline(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        post.oit_pipeline,
                    );
                    self.device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        self.pipeline_layout,
                        1,
                        &[self.reflection_descriptor_sets[frame]],
                        &[],
                    );
                    self.device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        self.pipeline_layout,
                        3,
                        &[self.skin_descriptor_sets[frame]],
                        &[],
                    );
                    let mut using_shared_oit = false;
                    let mut last_bound_ds_oit: Option<vk::DescriptorSet> = None;
                    for &(_, mesh_idx) in &self.transparent_scratch {
                        let info = &mesh_infos[mesh_idx];
                        if info.has_custom_buffers {
                            if let Some(Some(custom)) = self.custom_mesh_buffers.get(mesh_idx) {
                                self.device.cmd_bind_vertex_buffers(
                                    cmd,
                                    0,
                                    &[custom.vertex_buffer],
                                    &[0],
                                );
                                self.device.cmd_bind_index_buffer(
                                    cmd,
                                    custom.index_buffer,
                                    0,
                                    vk::IndexType::UINT32,
                                );
                                using_shared_oit = false;
                            } else {
                                continue;
                            }
                        } else if !using_shared_oit {
                            self.device
                                .cmd_bind_vertex_buffers(cmd, 0, &[self.vertex_buffer], &[0]);
                            self.device.cmd_bind_index_buffer(
                                cmd,
                                self.index_buffer,
                                0,
                                vk::IndexType::UINT32,
                            );
                            using_shared_oit = true;
                        }
                        draw_calls += 1;
                        visible_indices += info.index_count as usize;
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
                            if last_bound_ds_oit != Some(ds) {
                                self.device.cmd_bind_descriptor_sets(
                                    cmd,
                                    vk::PipelineBindPoint::GRAPHICS,
                                    self.pipeline_layout,
                                    0,
                                    &[ds, self.reflection_descriptor_sets[frame]],
                                    &[],
                                );
                                last_bound_ds_oit = Some(ds);
                            }
                        }
                        let pc = self.push_constants_for_mesh(
                            mesh_idx,
                            self.last_mesh_matrices[mesh_idx],
                            self.last_mesh_normal_cols[mesh_idx],
                            info.material_diffuse,
                        );
                        self.device.cmd_push_constants(
                            cmd,
                            self.pipeline_layout,
                            vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                            0,
                            bytemuck::bytes_of(&pc),
                        );
                        let (inst_buf, inst_count) = self
                            .instance_buffers
                            .get(mesh_idx)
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
                    self.device.cmd_end_render_pass(cmd);
                }
            }

            // Compositor: bloom + half-res SSAO + OIT resolve compute passes (B-092, B-097).
            if bloom_active || ssao_active || oit_active {
                let hdr_layout = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
                let depth_src_image = self.ssr_depth_resolve_image.unwrap_or(self.depth_image);
                if let Some(post) = self.post_resources.as_mut() {
                    post.record(
                        &self.device,
                        cmd,
                        frame,
                        self.hdr_color_image,
                        hdr_layout,
                        depth_src_image,
                        self.swapchain_extent,
                        camera,
                        bloom_active,
                        ssao_active,
                        oit_active,
                    );
                }
            }
            // Compositor: the UI node controls whether editor overlays draw (B-091).
            let ui_pass_enabled = self
                .post_chain
                .iter()
                .any(|n| n.pass == PostPass::Ui && n.enabled);
            if ui_pass_enabled
                && (!self.overlay_batch.is_empty() || !self.selected_mesh_indices.is_empty())
            {
                let overlay_begin = vk::RenderPassBeginInfo::default()
                    .render_pass(self.overlay_render_pass)
                    .framebuffer(
                        self.overlay_framebuffers[if self.hdr_target {
                            0
                        } else {
                            image_index as usize
                        }],
                    )
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: self.swapchain_extent,
                    });
                self.device
                    .cmd_begin_render_pass(cmd, &overlay_begin, vk::SubpassContents::INLINE);
                self.device.cmd_set_viewport(cmd, 0, &[viewport]);
                self.device.cmd_set_scissor(cmd, 0, &[scissor]);
                self.record_overlay_pass(cmd, frame, camera, scene, mesh_infos)?;
                self.device.cmd_end_render_pass(cmd);
            }
            self.blit_hdr_to_swapchain(cmd, image_index);
            self.device.end_command_buffer(cmd)?;
        }

        let wait_semaphores = [self.image_available_semaphores[frame]];
        // Wait at BOTH COLOR_ATTACHMENT_OUTPUT (direct swapchain render pass)
        // and TRANSFER (HDR->swapchain blit and reflection history copy) (B-101).
        let wait_stages = [
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT | vk::PipelineStageFlags::TRANSFER,
        ];
        let render_finished = self.render_finished_semaphores[image_index as usize];
        let signal_semaphores = [render_finished];
        let command_buffers = [self.command_buffers[frame]];
        let submit_info = vk::SubmitInfo::default()
            .wait_semaphores(&wait_semaphores)
            .wait_dst_stage_mask(&wait_stages)
            .command_buffers(&command_buffers)
            .signal_semaphores(&signal_semaphores);

        unsafe {
            self.device.queue_submit(
                self.graphics_queue,
                &[submit_info],
                self.in_flight_fences[frame],
            )?;
        }

        let cpu_frame_ms = cpu_start.elapsed().as_secs_f64() * 1000.0;

        let swapchains = [self.swapchain];
        let image_indices = [image_index];
        let present_info = vk::PresentInfoKHR::default()
            .wait_semaphores(&signal_semaphores)
            .swapchains(&swapchains)
            .image_indices(&image_indices);

        let present_res = unsafe {
            self.swapchain_loader
                .queue_present(self.graphics_queue, &present_info)
        };
        match present_res {
            Ok(false) => {}
            Ok(true) | Err(vk::Result::ERROR_OUT_OF_DATE_KHR) | Err(vk::Result::SUBOPTIMAL_KHR) => {
                self.swapchain_dirty = true;
            }
            Err(e) => return Err(RendererError::from(e)),
        }

        self.current_frame = (frame + 1) % MAX_FRAMES_IN_FLIGHT;
        let total_objects = mesh_infos.iter().filter(|m| m.alive).count();
        // Compositor chain: report the implemented passes that actually ran (B-091, B-092, B-097).
        let mut post_passes: Vec<PostPass> = plan_post_passes(
            &self.post_chain,
            self.hdr_target,
            self.tonemapping_enabled,
            self.reflections_enabled,
        )
        .into_iter()
        .filter(|p| is_post_pass_implemented(*p))
        .filter(|p| match p {
            PostPass::Bloom => bloom_active,
            PostPass::Ssao => ssao_active,
            PostPass::Oit => oit_active,
            _ => true,
        })
        .collect();
        if oit_active && !post_passes.contains(&PostPass::Oit) {
            let insert_at = post_passes
                .iter()
                .position(|&p| p == PostPass::Bloom || p == PostPass::Tonemap || p == PostPass::Ui)
                .unwrap_or(post_passes.len());
            post_passes.insert(insert_at, PostPass::Oit);
        }
        Ok(RenderStats {
            visible_objects: draw_calls,
            total_objects,
            culled_objects: total_objects.saturating_sub(draw_calls),
            draw_calls,
            visible_triangles: visible_indices / 3,
            cpu_frame_ms,
            shadow_pass_rendered: need_shadow_pass,
            reflections_pass_rendered: sr_enabled,
            ray_tracing_active: self.ray_tracing.active() && self.active_shader_name == "default",
            msaa_samples: self.msaa_samples.as_raw(),
            active_lights: if self.local_lights_enabled {
                self.light_table.len()
            } else {
                0
            },
            local_shadow_lights: if self.local_light_shadows_enabled
                && self.local_lights_enabled
                && !self.local_shadow_framebuffers.is_empty()
            {
                self.light_table.len()
            } else {
                0
            },
            forward_plus: forward_plus_active,
            shadow_cascades: self.shadow_cascades,
            hdr_target: self.hdr_target,
            reflection_probes: self.reflection_probes.iter().filter(|p| p.baked).count(),
            lod_selections,
            auto_batches: auto_batches_drawn,
            post_passes,
        })
    }
}

impl Drop for VulkanState {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            for i in 0..MAX_FRAMES_IN_FLIGHT {
                if !self.frame_ubo_mapped[i].is_null() {
                    self.device.unmap_memory(self.frame_ubo_memories[i]);
                    self.frame_ubo_mapped[i] = std::ptr::null_mut();
                }
            }
            for fb in self.shadow_framebuffers {
                if fb != vk::Framebuffer::null() {
                    self.device.destroy_framebuffer(fb, None);
                }
            }
            for view in self.shadow_layer_views {
                self.device.destroy_image_view(view, None);
            }
            self.device.destroy_pipeline(self.shadow_pipeline, None);
            self.device
                .destroy_pipeline_layout(self.shadow_pipeline_layout, None);
            self.device
                .destroy_descriptor_set_layout(self.shadow_descriptor_set_layout, None);
            self.device.destroy_sampler(self.shadow_sampler, None);
            self.device.destroy_image_view(self.shadow_depth_view, None);
            self.device.destroy_image(self.shadow_depth_image, None);
            self.device.free_memory(self.shadow_depth_memory, None);
            self.device
                .destroy_render_pass(self.shadow_render_pass, None);

            for i in 0..MAX_FRAMES_IN_FLIGHT {
                if !self.overlay_vertex_mapped[i].is_null() {
                    self.device.unmap_memory(self.overlay_vertex_memories[i]);
                    self.overlay_vertex_mapped[i] = std::ptr::null_mut();
                }
                self.device
                    .destroy_buffer(self.overlay_vertex_buffers[i], None);
                self.device
                    .free_memory(self.overlay_vertex_memories[i], None);
            }
            self.device
                .destroy_pipeline(self.overlay_xray_tri_pipeline, None);
            self.device
                .destroy_pipeline(self.overlay_xray_line_pipeline, None);
            self.device
                .destroy_pipeline(self.overlay_depth_line_pipeline, None);
            self.device
                .destroy_pipeline_layout(self.overlay_pipeline_layout, None);

            self.device.destroy_pipeline(self.skybox_pipeline, None);
            self.device
                .destroy_pipeline_layout(self.skybox_pipeline_layout, None);
            self.device
                .destroy_descriptor_set_layout(self.skybox_descriptor_set_layout, None);
            self.device
                .destroy_sampler(self.skybox_cubemap.sampler, None);
            self.device
                .destroy_image_view(self.skybox_cubemap.view, None);
            self.device.destroy_image(self.skybox_cubemap.image, None);
            self.device.free_memory(self.skybox_cubemap.memory, None);
            self.device.destroy_buffer(self.skybox_index_buffer, None);
            self.device.free_memory(self.skybox_index_memory, None);
            self.device.destroy_buffer(self.skybox_vertex_buffer, None);
            self.device.free_memory(self.skybox_vertex_memory, None);

            for f in 0..MAX_FRAMES_IN_FLIGHT {
                self.flush_retired_for_frame(f);
            }
            for buf in self.instance_buffers.drain(..).flatten() {
                self.device.destroy_buffer(buf.buffer, None);
                self.device.free_memory(buf.memory, None);
            }
            for buf in self.custom_mesh_buffers.drain(..).flatten() {
                self.device.destroy_buffer(buf.index_buffer, None);
                self.device.free_memory(buf.index_memory, None);
                self.device.destroy_buffer(buf.vertex_buffer, None);
                self.device.free_memory(buf.vertex_memory, None);
            }
            for mat in self.materials.drain(..).flatten() {
                self.device.destroy_buffer(mat.ubo_buffer, None);
                self.device.free_memory(mat.ubo_memory, None);
            }
            for tex in self.textures.drain(..).flatten() {
                self.device.destroy_image_view(tex.view, None);
                self.device.destroy_image(tex.image, None);
                self.device.free_memory(tex.memory, None);
            }
            self.device
                .destroy_image_view(self.default_normal_view, None);
            self.device.destroy_image(self.default_normal_image, None);
            self.device.free_memory(self.default_normal_memory, None);
            self.device
                .destroy_buffer(self.default_instance_buffer, None);
            self.device.free_memory(self.default_instance_memory, None);
            self.device.destroy_buffer(self.default_material_ubo, None);
            self.device.free_memory(self.default_material_ubo_mem, None);
            self.device.destroy_sampler(self.shared_sampler, None);
            self.device
                .destroy_descriptor_pool(self.descriptor_pool, None);

            for i in 0..MAX_FRAMES_IN_FLIGHT {
                self.device.destroy_buffer(self.frame_ubo_buffers[i], None);
                self.device.free_memory(self.frame_ubo_memories[i], None);
            }
            self.device.destroy_buffer(self.index_buffer, None);
            self.device.free_memory(self.index_memory, None);
            self.device.destroy_buffer(self.vertex_buffer, None);
            self.device.free_memory(self.vertex_memory, None);

            for &sem in &self.render_finished_semaphores {
                self.device.destroy_semaphore(sem, None);
            }
            for i in 0..MAX_FRAMES_IN_FLIGHT {
                self.device
                    .destroy_semaphore(self.image_available_semaphores[i], None);
                self.device.destroy_fence(self.in_flight_fences[i], None);
            }
            self.device.destroy_command_pool(self.command_pool, None);

            for &fb in &self.framebuffers {
                self.device.destroy_framebuffer(fb, None);
            }
            for &fb in &self.overlay_framebuffers {
                self.device.destroy_framebuffer(fb, None);
            }
            for &iv in &self.swapchain_image_views {
                self.device.destroy_image_view(iv, None);
            }
            if let Some(view) = self.msaa_color_view.take() {
                self.device.destroy_image_view(view, None);
            }
            if let Some(img) = self.msaa_color_image.take() {
                self.device.destroy_image(img, None);
            }
            if let Some(mem) = self.msaa_color_memory.take() {
                self.device.free_memory(mem, None);
            }
            self.device.destroy_image_view(self.depth_view, None);
            self.device.destroy_image(self.depth_image, None);
            self.device.free_memory(self.depth_memory, None);
            if let Some(view) = self.ssr_depth_resolve_view.take() {
                self.device.destroy_image_view(view, None);
            }
            if let Some(img) = self.ssr_depth_resolve_image.take() {
                self.device.destroy_image(img, None);
            }
            if let Some(mem) = self.ssr_depth_resolve_memory.take() {
                self.device.free_memory(mem, None);
            }
            if let Some(mut post) = self.post_resources.take() {
                post.destroy(&self.device);
            }
            self.destroy_hdr_target();
            for (frame_idx, (buf, mem)) in self.forward_plus_buffers.iter().enumerate() {
                if *buf != vk::Buffer::null() {
                    if !self.forward_plus_mapped[frame_idx].is_null() {
                        self.device.unmap_memory(*mem);
                    }
                    self.device.destroy_buffer(*buf, None);
                    self.device.free_memory(*mem, None);
                }
            }
            self.device
                .destroy_descriptor_set_layout(self.forward_plus_set_layout, None);
            self.device
                .destroy_descriptor_pool(self.forward_plus_pool, None);
            self.device
                .destroy_pipeline(self.forward_plus_pipeline, None);
            self.device
                .destroy_pipeline_layout(self.forward_plus_pipeline_layout, None);
            for (buf, mem, ptr) in self.skin_palette_buffers {
                if buf != vk::Buffer::null() {
                    if !ptr.is_null() {
                        self.device.unmap_memory(mem);
                    }
                    self.device.destroy_buffer(buf, None);
                    self.device.free_memory(mem, None);
                }
            }
            for (buf, mem, ptr) in self.skin_influence_buffers {
                if buf != vk::Buffer::null() {
                    if !ptr.is_null() {
                        self.device.unmap_memory(mem);
                    }
                    self.device.destroy_buffer(buf, None);
                    self.device.free_memory(mem, None);
                }
            }
            self.device
                .destroy_descriptor_pool(self.skin_descriptor_pool, None);
            self.device
                .destroy_descriptor_set_layout(self.skin_descriptor_set_layout, None);
            for (buf, mem, ptr) in self.auto_instance_buffers {
                if buf != vk::Buffer::null() {
                    if !ptr.is_null() {
                        self.device.unmap_memory(mem);
                    }
                    self.device.destroy_buffer(buf, None);
                    self.device.free_memory(mem, None);
                }
            }
            self.destroy_reflection_history();
            for probe in self.reflection_probes.drain(..) {
                self.device.destroy_image_view(probe.cubemap.view, None);
                self.device.destroy_image(probe.cubemap.image, None);
                self.device.free_memory(probe.cubemap.memory, None);
                self.device.destroy_sampler(probe.cubemap.sampler, None);
            }
            if self.probe_pipeline != vk::Pipeline::null() {
                for fb in self.probe_framebuffers {
                    self.device.destroy_framebuffer(fb, None);
                }
                self.device.destroy_pipeline(self.probe_pipeline, None);
                self.device
                    .destroy_pipeline_layout(self.probe_pipeline_layout, None);
                self.device
                    .destroy_render_pass(self.probe_render_pass, None);
                self.device.destroy_image_view(self.probe_face_view, None);
                self.device.destroy_image(self.probe_face_image, None);
                self.device.free_memory(self.probe_face_memory, None);
                self.device.destroy_image_view(self.probe_depth.2, None);
                self.device.destroy_image(self.probe_depth.0, None);
                self.device.free_memory(self.probe_depth.1, None);
            }
            self.device
                .destroy_sampler(self.reflection_color_sampler, None);
            self.device
                .destroy_sampler(self.reflection_depth_sampler, None);
            self.device
                .destroy_descriptor_set_layout(self.reflection_descriptor_set_layout, None);

            self.device.destroy_pipeline(self.blend_pipeline, None);
            self.device.destroy_pipeline(self.graphics_pipeline, None);
            for entry in self.shader_permutation_cache.drain_values() {
                self.device.destroy_shader_module(entry.frag_module, None);
                self.device.destroy_shader_module(entry.vert_module, None);
            }
            self.device
                .destroy_pipeline_layout(self.pipeline_layout, None);
            self.device
                .destroy_descriptor_set_layout(self.descriptor_set_layout, None);
            self.ray_tracing.destroy(&self.device);
            self.device
                .destroy_render_pass(self.overlay_render_pass, None);
            self.device.destroy_render_pass(self.render_pass, None);
            self.swapchain_loader
                .destroy_swapchain(self.swapchain, None);
            self.device.destroy_device(None);
            self.surface_loader.destroy_surface(self.surface, None);
            self.instance.destroy_instance(None);
        }
    }
}

/// Compute a scene-anchored directional light-space matrix (invariant under camera rotation/movement),
/// ported from `VulkanBackend::fitDirectionalShadowMatrix` in `sdlgl3-wavefront`.
pub fn fit_directional_shadow_matrix(
    camera: &Camera,
    scene_bounds: &BoundingSphere,
    light_pos: Vec3,
) -> Mat4 {
    let has_bounds = scene_bounds.radius > 0.1;
    let camera_anchored = !(has_bounds && scene_bounds.radius <= 100.0);
    let (mut shadow_center, sphere_radius, z_padding) = if !camera_anchored {
        let r = (scene_bounds.radius * 1.05).max(3.5);
        (scene_bounds.center, r, r.max(10.0))
    } else {
        let near_dist = 0.1f32;
        let shadow_dist = 25.0f32;
        let p = camera.projection_matrix;
        let p11 = if p[1][1] != 0.0 { p[1][1] } else { 2.4142 };
        let p00 = if p[0][0] != 0.0 { p[0][0] } else { 1.358 };
        let mut r = 10.0f32;
        for d in [near_dist, shadow_dist] {
            let h = d / p11;
            let w = d / p00;
            let c = camera.position + camera.direction * d;
            for sx in [-1.0f32, 1.0] {
                for sy in [-1.0f32, 1.0] {
                    let corner = c + camera.right * (w * sx) + camera.up * (h * sy);
                    r = r.max(corner.distance(camera.position));
                }
            }
        }
        (camera.position, r, 45.0)
    };

    let light_dir = light_pos.normalize_or_zero();
    let light_dir = if light_dir.length_squared() > 0.0 {
        light_dir
    } else {
        Vec3::new(0.3, 0.8, 0.4).normalize()
    };
    let light_up = if light_dir.y.abs() > 0.99 {
        Vec3::Z
    } else {
        Vec3::Y
    };

    if camera_anchored {
        // Snap camera-anchored shadow frustum to shadow-map texel increments to stop shadow edge crawl.
        let light_right = light_up.cross(light_dir).normalize();
        let ortho_up = light_dir.cross(light_right).normalize();
        let texel_size = (2.0 * sphere_radius) / (SHADOW_MAP_SIZE as f32);
        if texel_size > 0.0 {
            let x = (shadow_center.dot(light_right) / texel_size).round() * texel_size;
            let y = (shadow_center.dot(ortho_up) / texel_size).round() * texel_size;
            let z = shadow_center.dot(light_dir);
            shadow_center = light_right * x + ortho_up * y + light_dir * z;
        }
    }

    let light_distance = sphere_radius + z_padding;
    let light_eye = shadow_center + light_dir * light_distance;
    let light_view = Mat4::look_at_rh(light_eye, shadow_center, light_up);
    let light_proj = Mat4::orthographic_rh_gl(
        -sphere_radius,
        sphere_radius,
        -sphere_radius,
        sphere_radius,
        0.0,
        2.0 * light_distance,
    );

    let clip = Mat4::from_cols_array(&[
        1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5, 1.0,
    ]);

    clip * light_proj * light_view
}

/// Cascade split distances (start, end) from the camera, in world units,
/// blended evenly between linear and logarithmic spacing.
#[must_use]
pub(crate) fn shadow_cascade_splits(count: usize) -> [[f32; 2]; MAX_SHADOW_CASCADES] {
    let count = count.clamp(1, MAX_SHADOW_CASCADES);
    let near = 0.1f32;
    let far = 120.0f32;
    let mut out = [[0.0; 2]; MAX_SHADOW_CASCADES];
    let mut start = near;
    for i in 0..count {
        let t1 = (i + 1) as f32 / count as f32;
        let end = if i + 1 == count {
            far
        } else {
            0.5 * (far * t1) + 0.5 * (near * (far / near).powf(t1))
        };
        out[i] = [start, end];
        start = end;
    }
    out
}

/// Light-space matrix for one cascade: an orthographic frustum fitted to the
/// camera frustum slice between `near_dist` and `far_dist`, snapped to shadow
/// map texels to prevent edge crawl.
#[must_use]
pub(crate) fn fit_cascade_shadow_matrix(
    camera: &Camera,
    near_dist: f32,
    far_dist: f32,
    light_pos: Vec3,
) -> Mat4 {
    let p = camera.projection_matrix;
    let p11 = if p[1][1] != 0.0 { p[1][1] } else { 2.4142 };
    let p00 = if p[0][0] != 0.0 { p[0][0] } else { 1.358 };
    let mut corners = [Vec3::ZERO; 8];
    let mut n = 0;
    for d in [near_dist, far_dist] {
        let h = d / p11;
        let w = d / p00;
        let c = camera.position + camera.direction * d;
        for sx in [-1.0f32, 1.0] {
            for sy in [-1.0f32, 1.0] {
                corners[n] = c + camera.right * (w * sx) + camera.up * (h * sy);
                n += 1;
            }
        }
    }
    let mut center = Vec3::ZERO;
    for c in corners {
        center += c;
    }
    center /= n as f32;
    let radius = corners
        .iter()
        .fold(0.0f32, |r, c| r.max(c.distance(center)))
        .max(1.0);

    let light_dir = light_pos.normalize_or_zero();
    let light_dir = if light_dir.length_squared() > 0.0 {
        light_dir
    } else {
        Vec3::new(0.3, 0.8, 0.4).normalize()
    };
    let light_up = if light_dir.y.abs() > 0.99 {
        Vec3::Z
    } else {
        Vec3::Y
    };
    let light_right = light_up.cross(light_dir).normalize();
    let ortho_up = light_dir.cross(light_right).normalize();
    let texel_size = (2.0 * radius) / (SHADOW_MAP_SIZE as f32);
    if texel_size > 0.0 {
        let x = (center.dot(light_right) / texel_size).round() * texel_size;
        let y = (center.dot(ortho_up) / texel_size).round() * texel_size;
        let z = center.dot(light_dir);
        center = light_right * x + ortho_up * y + light_dir * z;
    }

    let light_distance = radius + 50.0;
    let light_eye = center + light_dir * light_distance;
    let light_view = Mat4::look_at_rh(light_eye, center, light_up);
    let light_proj =
        Mat4::orthographic_rh_gl(-radius, radius, -radius, radius, 0.0, 2.0 * light_distance);
    let clip = Mat4::from_cols_array(&[
        1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5, 1.0,
    ]);
    clip * light_proj * light_view
}

/// Creates the cascade shadow depth image as a `VK_IMAGE_2D_ARRAY` with
/// `layers` layers, a whole-array view (for `sampler2DArray`) and one
/// 2D-compatible view per layer (for render pass framebuffers).
fn create_shadow_cascade_resources(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    device: &ash::Device,
    extent: vk::Extent2D,
    format: vk::Format,
    layers: u32,
) -> Result<
    (
        vk::Image,
        vk::DeviceMemory,
        vk::ImageView,
        [vk::ImageView; MAX_SHADOW_CASCADES],
    ),
    RendererError,
> {
    let image_info = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .extent(vk::Extent3D {
            width: extent.width,
            height: extent.height,
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(layers)
        .format(format)
        .tiling(vk::ImageTiling::OPTIMAL)
        .initial_layout(vk::ImageLayout::UNDEFINED)
        .usage(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::SAMPLED)
        .samples(vk::SampleCountFlags::TYPE_1)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .flags(vk::ImageCreateFlags::empty());
    let image = unsafe { device.create_image(&image_info, None)? };
    let req = unsafe { device.get_image_memory_requirements(image) };
    let mem_type = find_memory_type(
        instance,
        physical_device,
        req.memory_type_bits,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    let alloc = vk::MemoryAllocateInfo::default()
        .allocation_size(req.size)
        .memory_type_index(mem_type);
    let memory = unsafe { device.allocate_memory(&alloc, None)? };
    unsafe { device.bind_image_memory(image, memory, 0)? };

    let array_view_info = vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(vk::ImageViewType::TYPE_2D_ARRAY)
        .format(format)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::DEPTH,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: layers,
        });
    let array_view = unsafe { device.create_image_view(&array_view_info, None)? };

    let mut layer_views = [vk::ImageView::null(); MAX_SHADOW_CASCADES];
    for (layer, view) in layer_views.iter_mut().enumerate() {
        if layer as u32 >= layers {
            break;
        }
        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::DEPTH,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: layer as u32,
                layer_count: 1,
            });
        *view = unsafe { device.create_image_view(&view_info, None)? };
    }
    Ok((image, memory, array_view, layer_views))
}

/// Rounds `layers` up to the next multiple of 6 so cube(-array) views are valid.
pub(crate) fn round_local_shadow_layers(layers: u32) -> u32 {
    ((layers + 5) / 6) * 6
}

/// Creates the local (point/spot) shadow cube-array atlas: image, device memory,
/// a `CUBE_ARRAY` sampling view, and per-layer 2D views (B-089).
fn create_local_shadow_resources(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    device: &ash::Device,
    extent: vk::Extent2D,
    format: vk::Format,
    layers: u32,
) -> Result<
    (
        vk::Image,
        vk::DeviceMemory,
        vk::ImageView,
        Vec<vk::ImageView>,
    ),
    RendererError,
> {
    let layers = round_local_shadow_layers(layers).max(6);
    let image_info = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .extent(vk::Extent3D {
            width: extent.width,
            height: extent.height,
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(layers)
        .format(format)
        .tiling(vk::ImageTiling::OPTIMAL)
        .initial_layout(vk::ImageLayout::UNDEFINED)
        .usage(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::SAMPLED)
        .samples(vk::SampleCountFlags::TYPE_1)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .flags(vk::ImageCreateFlags::CUBE_COMPATIBLE);
    let image = unsafe { device.create_image(&image_info, None)? };
    let req = unsafe { device.get_image_memory_requirements(image) };
    let mem_type = find_memory_type(
        instance,
        physical_device,
        req.memory_type_bits,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    let alloc = vk::MemoryAllocateInfo::default()
        .allocation_size(req.size)
        .memory_type_index(mem_type);
    let memory = unsafe { device.allocate_memory(&alloc, None)? };
    unsafe { device.bind_image_memory(image, memory, 0)? };

    let cube_view_info = vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(vk::ImageViewType::CUBE_ARRAY)
        .format(format)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::DEPTH,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: layers,
        });
    let cube_view = unsafe { device.create_image_view(&cube_view_info, None)? };

    let mut layer_views = Vec::with_capacity(layers as usize);
    for layer in 0..layers {
        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::DEPTH,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: layer,
                layer_count: 1,
            });
        let view = unsafe { device.create_image_view(&view_info, None)? };
        layer_views.push(view);
    }
    Ok((image, memory, cube_view, layer_views))
}

impl VulkanState {
    fn ensure_rt_pipelines(&mut self) -> Result<(), RendererError> {
        if !self.ray_tracing.supported {
            return Ok(());
        }
        if self.ray_tracing.graphics_pipeline != vk::Pipeline::null() {
            return Ok(());
        }
        let (layout, graphics, blend) = create_rt_pipelines(
            &self.device,
            self.render_pass,
            self.descriptor_set_layout,
            self.reflection_descriptor_set_layout,
            self.ray_tracing.descriptor_set_layout,
            self.skin_descriptor_set_layout,
            self.msaa_samples,
        )?;
        self.ray_tracing.pipeline_layout = layout;
        self.ray_tracing.graphics_pipeline = graphics;
        self.ray_tracing.blend_pipeline = blend;
        Ok(())
    }

    fn rebuild_ray_tracing(
        &mut self,
        scene: &Scene,
        mesh_infos: &[MeshRenderInfo],
    ) -> Result<(), RendererError> {
        self.ensure_rt_pipelines()?;
        let alive: Vec<bool> = (0..scene.meshes.len())
            .map(|i| mesh_infos.get(i).map(|m| m.alive).unwrap_or(false))
            .collect();
        let diffuse: Vec<[f32; 4]> = (0..scene.meshes.len())
            .map(|i| {
                mesh_infos
                    .get(i)
                    .map(|m| m.material_diffuse)
                    .unwrap_or([0.8, 0.8, 0.8, 1.0])
            })
            .collect();
        let packed = crate::raytracing::pack_rt_scene(
            scene,
            &alive,
            &self.last_mesh_matrices,
            &self.mesh_instance_cpu,
            &diffuse,
        );
        self.ray_tracing.rebuild(
            &self.instance,
            self.physical_device,
            &self.device,
            self.command_pool,
            self.graphics_queue,
            &packed,
        )
    }
}

impl RendererBackend for VulkanState {
    fn kind(&self) -> BackendKind {
        BackendKind::Vulkan
    }

    fn extent(&self) -> (u32, u32) {
        (self.swapchain_extent.width, self.swapchain_extent.height)
    }

    fn resize(&mut self, width: u32, height: u32) -> Result<bool, RendererError> {
        match classify_swapchain_extent(self.swapchain_dirty, self.swapchain_extent, width, height)
        {
            SwapchainExtentAction::SkipZero => Ok(false),
            SwapchainExtentAction::Keep => Ok(true),
            SwapchainExtentAction::Recreate(w, h) => {
                let recreated = self.recreate_swapchain(w, h)?;
                if recreated {
                    self.swapchain_dirty = false;
                }
                Ok(recreated)
            }
        }
    }

    fn scene_bounds(&self) -> BoundingSphere {
        self.cached_scene_bounds
    }

    fn set_scene_bounds(&mut self, bounds: BoundingSphere) {
        self.cached_scene_bounds = bounds;
    }

    fn mark_shadow_dirty(&mut self) {
        self.shadow_dirty = true;
    }

    fn set_skybox_enabled(&mut self, enabled: bool) {
        self.skybox_enabled = enabled;
    }

    fn is_skybox_enabled(&self) -> bool {
        self.skybox_enabled
    }

    fn set_shadows_enabled(&mut self, enabled: bool) {
        if self.shadows_enabled != enabled {
            self.shadows_enabled = enabled;
            if enabled {
                self.shadow_dirty = true;
            }
        }
    }

    fn is_shadows_enabled(&self) -> bool {
        self.shadows_enabled
    }

    fn set_local_lights_enabled(&mut self, enabled: bool) {
        self.local_lights_enabled = enabled;
    }

    fn is_local_lights_enabled(&self) -> bool {
        self.local_lights_enabled
    }

    fn set_shadow_cascades(&mut self, cascades: u32) {
        let cascades = cascades.clamp(1, MAX_SHADOW_CASCADES as u32);
        if self.shadow_cascades != cascades {
            self.shadow_cascades = cascades;
            self.shadow_dirty = true;
        }
    }

    fn shadow_cascade_count(&self) -> u32 {
        self.shadow_cascades
    }

    fn set_tonemapping_enabled(&mut self, enabled: bool) {
        self.tonemapping_enabled = enabled;
    }

    fn set_auto_instancing_enabled(&mut self, enabled: bool) {
        self.auto_instancing_enabled = enabled;
    }

    fn is_auto_instancing_enabled(&self) -> bool {
        self.auto_instancing_enabled
    }

    fn is_tonemapping_enabled(&self) -> bool {
        self.tonemapping_enabled
    }

    fn set_oit_enabled(&mut self, enabled: bool) {
        self.oit_enabled = enabled;
    }

    fn is_oit_enabled(&self) -> bool {
        self.oit_enabled
    }

    fn shader_permutation_cache_stats(&self) -> (usize, u64, u64) {
        (
            self.shader_permutation_cache.len(),
            self.shader_permutation_cache.hits(),
            self.shader_permutation_cache.misses(),
        )
    }

    fn set_post_chain(&mut self, chain: &[PassNode]) {
        self.post_chain = normalize_post_chain(chain);
    }

    fn post_chain(&self) -> Vec<PassNode> {
        self.post_chain.clone()
    }

    fn set_forward_plus_enabled(&mut self, enabled: bool) {
        self.forward_plus_enabled = enabled;
    }

    fn is_forward_plus_enabled(&self) -> bool {
        self.forward_plus_enabled
    }

    fn set_local_light_shadows_enabled(&mut self, enabled: bool) {
        self.local_light_shadows_enabled = enabled;
    }

    fn is_local_light_shadows_enabled(&self) -> bool {
        self.local_light_shadows_enabled
    }

    fn add_reflection_probe(
        &mut self,
        position: Vec3,
        radius: f32,
    ) -> Result<ReflectionProbeId, RendererError> {
        VulkanState::add_reflection_probe(self, position, radius)
    }

    fn remove_reflection_probe(&mut self, id: ReflectionProbeId) -> bool {
        VulkanState::remove_reflection_probe(self, id)
    }

    fn bake_reflection_probes(
        &mut self,
        shader: &Shader,
        camera: &Camera,
        scene_graph: &mut SceneGraph,
        mesh_infos: &[MeshRenderInfo],
    ) -> Result<(), RendererError> {
        VulkanState::bake_probe_cubemaps(self, shader, camera, scene_graph, mesh_infos)
    }

    fn add_light(&mut self, light: Light) -> Option<usize> {
        self.light_table.add(light)
    }

    fn remove_light(&mut self, id: usize) -> bool {
        self.light_table.remove(id)
    }

    fn set_light_transform(&mut self, id: usize, position: Vec3, direction: Vec3) -> bool {
        self.light_table.set_transform(id, position, direction)
    }

    fn light_count(&self) -> usize {
        self.light_table.len()
    }

    fn set_reflections_enabled(&mut self, enabled: bool) {
        self.reflections_enabled = enabled;
        if !enabled {
            self.reflections_history_valid = false;
        }
    }

    fn is_reflections_enabled(&self) -> bool {
        self.reflections_enabled
    }

    fn set_ray_tracing_enabled(&mut self, enabled: bool) {
        self.ray_tracing.set_enabled(enabled);
    }

    fn is_ray_tracing_enabled(&self) -> bool {
        self.ray_tracing.enabled
    }

    fn is_ray_tracing_supported(&self) -> bool {
        self.ray_tracing.supported
    }

    fn set_skybox_cubemap(&mut self, size: u32, packed_rgba: &[u8]) -> Result<(), RendererError> {
        VulkanState::set_skybox_cubemap(self, size, packed_rgba)
    }

    fn use_procedural_skybox(&mut self) {
        self.skybox_has_cubemap = false;
        self.skybox_enabled = true;
    }

    fn set_overlay_batch(&mut self, batch: OverlayBatch) {
        self.overlay_batch = batch;
    }

    fn clear_overlay(&mut self) {
        self.overlay_batch.clear();
    }

    fn set_selected_mesh_indices(&mut self, indices: Vec<usize>) {
        self.selected_mesh_indices = indices;
    }

    fn upload_texture_slot(
        &mut self,
        slot_idx: usize,
        reused: bool,
        rgba: &[u8],
        width: u32,
        height: u32,
        color_space: TextureColorSpace,
    ) -> Result<(), RendererError> {
        let tex = self.upload_single_texture(rgba, width, height, color_space)?;
        if reused {
            if let Some(old) = self.textures[slot_idx].replace(tex) {
                let f = self.current_frame;
                self.retired_textures[f].push(RetiredTexture {
                    image: old.image,
                    memory: old.memory,
                    view: old.view,
                    descriptor_sets: old.descriptor_sets,
                });
            }
        } else {
            self.textures.push(Some(tex));
        }
        Ok(())
    }

    fn remove_texture_slot(&mut self, slot_idx: usize) {
        if let Some(Some(old)) = self.textures.get_mut(slot_idx).map(Option::take) {
            let f = self.current_frame;
            self.retired_textures[f].push(RetiredTexture {
                image: old.image,
                memory: old.memory,
                view: old.view,
                descriptor_sets: old.descriptor_sets,
            });
        }
    }

    fn upsert_material_slot(
        &mut self,
        slot_idx: usize,
        is_new_slot: bool,
        material: &ResolvedMaterial,
    ) -> Result<(), RendererError> {
        let gpu_mat = self.create_material_gpu(material)?;
        if is_new_slot {
            self.materials.push(Some(gpu_mat));
        } else {
            self.retire_material(slot_idx);
            if slot_idx >= self.materials.len() {
                self.materials.resize_with(slot_idx + 1, || None);
            }
            self.materials[slot_idx] = Some(gpu_mat);
        }
        Ok(())
    }

    fn remove_material_slot(&mut self, slot_idx: usize) {
        self.retire_material(slot_idx);
    }

    fn upsert_mesh_slot(
        &mut self,
        slot_idx: usize,
        is_new_slot: bool,
        mesh: &Mesh,
        transform: Mat4,
        normal_cols: [[f32; 4]; 3],
    ) -> Result<u32, RendererError> {
        let (gpu_buf, index_count) = self.upload_mesh_buffer(mesh)?;
        if is_new_slot {
            self.custom_mesh_buffers.push(Some(gpu_buf));
            self.instance_buffers.push(None);
            self.mesh_instance_cpu.push(None);
            self.mesh_skin_influences.push(None);
            self.mesh_skin_indices.push(0);
            self.mesh_base_vertices.push(0);
            self.skin_slot_ranges.push(None);
            self.last_mesh_matrices.push(transform);
            self.last_mesh_normal_cols.push(normal_cols);
        } else {
            self.retire_mesh_buffer(slot_idx);
            self.custom_mesh_buffers[slot_idx] = Some(gpu_buf);
            if slot_idx < self.mesh_base_vertices.len() {
                self.mesh_base_vertices[slot_idx] = 0;
            }
            self.last_mesh_matrices[slot_idx] = transform;
            self.last_mesh_normal_cols[slot_idx] = normal_cols;
        }
        self.ray_tracing.dirty = true;
        Ok(index_count)
    }

    fn update_mesh_transform(
        &mut self,
        slot_idx: usize,
        transform: Mat4,
        normal_cols: [[f32; 4]; 3],
    ) {
        self.last_mesh_matrices[slot_idx] = transform;
        self.last_mesh_normal_cols[slot_idx] = normal_cols;
        self.ray_tracing.dirty = true;
    }

    fn remove_mesh_slot(&mut self, slot_idx: usize) {
        self.retire_mesh_buffer(slot_idx);
        self.retire_instance_buffer(slot_idx);
        if let Some(slot) = self.mesh_instance_cpu.get_mut(slot_idx) {
            *slot = None;
        }
        if let Some(slot) = self.mesh_skin_influences.get_mut(slot_idx) {
            if slot.take().is_some() {
                self.skin_influences_dirty = [true; MAX_FRAMES_IN_FLIGHT];
            }
        }
        if let Some(slot) = self.skin_slot_ranges.get_mut(slot_idx) {
            *slot = None;
        }
        self.ray_tracing.dirty = true;
    }

    fn set_mesh_skin_influences(
        &mut self,
        slot_idx: usize,
        influences: &[crate::common::VertexSkinInfluence],
    ) -> Result<(), RendererError> {
        if self.mesh_skin_influences.len() <= slot_idx {
            self.mesh_skin_influences.resize_with(slot_idx + 1, || None);
        }
        if self.mesh_skin_indices.len() <= slot_idx {
            self.mesh_skin_indices.resize(slot_idx + 1, 0);
        }
        if self.skin_slot_ranges.len() <= slot_idx {
            self.skin_slot_ranges.resize(slot_idx + 1, None);
        }
        if influences.is_empty() {
            self.mesh_skin_influences[slot_idx] = None;
            self.skin_slot_ranges[slot_idx] = None;
        } else {
            self.mesh_skin_influences[slot_idx] = Some(pack_skin_influences(influences));
        }
        self.skin_influences_dirty = [true; MAX_FRAMES_IN_FLIGHT];
        self.shadow_dirty = true;
        Ok(())
    }

    fn set_skin_palette(
        &mut self,
        skin_index: usize,
        matrices: &[Mat4],
    ) -> Result<(), RendererError> {
        if matrices.len() > crate::common::MAX_SKIN_JOINTS {
            return Err(RendererError::VulkanError(format!(
                "Vulkan skin palette {} exceeds MAX_SKIN_JOINTS ({} > {})",
                skin_index,
                matrices.len(),
                crate::common::MAX_SKIN_JOINTS
            )));
        }
        if self.skin_palettes.len() <= skin_index {
            self.skin_palettes.resize_with(skin_index + 1, Vec::new);
        }
        self.skin_palettes[skin_index] = matrices.to_vec();
        self.skin_palettes_dirty = [true; MAX_FRAMES_IN_FLIGHT];
        self.shadow_dirty = true;
        Ok(())
    }

    fn set_mesh_skin_index(&mut self, slot_idx: usize, skin_index: usize) {
        if self.mesh_skin_indices.len() <= slot_idx {
            self.mesh_skin_indices.resize(slot_idx + 1, 0);
        }
        self.mesh_skin_indices[slot_idx] = skin_index;
        self.shadow_dirty = true;
    }

    fn set_mesh_instances(
        &mut self,
        slot_idx: usize,
        transforms: &[Mat4],
    ) -> Result<(), RendererError> {
        if transforms.is_empty() {
            self.retire_instance_buffer(slot_idx);
            if let Some(slot) = self.mesh_instance_cpu.get_mut(slot_idx) {
                *slot = None;
            }
            self.shadow_dirty = true;
            self.ray_tracing.dirty = true;
            return Ok(());
        }
        let gpu_inst = self.upload_instance_buffer(transforms)?;
        self.retire_instance_buffer(slot_idx);
        if slot_idx >= self.instance_buffers.len() {
            self.instance_buffers.resize_with(slot_idx + 1, || None);
        }
        if slot_idx >= self.mesh_instance_cpu.len() {
            self.mesh_instance_cpu.resize_with(slot_idx + 1, || None);
        }
        self.instance_buffers[slot_idx] = Some(gpu_inst);
        self.mesh_instance_cpu[slot_idx] = Some(transforms.to_vec());
        self.shadow_dirty = true;
        self.ray_tracing.dirty = true;
        Ok(())
    }

    fn mesh_instance_count(&self, slot_idx: usize) -> usize {
        self.instance_buffers
            .get(slot_idx)
            .and_then(|o| o.as_ref())
            .map(|b| b.count as usize)
            .unwrap_or(1)
    }

    fn render_frame(
        &mut self,
        width: u32,
        height: u32,
        shader: &Shader,
        camera: &Camera,
        scene: &Scene,
        scene_graph: &mut SceneGraph,
        cull_bvh: &mut CullBvh,
        mesh_infos: &[MeshRenderInfo],
    ) -> Result<RenderStats, RendererError> {
        VulkanState::render_frame(
            self,
            width,
            height,
            shader,
            camera,
            scene,
            scene_graph,
            cull_bvh,
            mesh_infos,
        )
    }
}

/// 3D renderer owning the `Scene`, `SceneGraph`, BVH cull tree, and GPU backend
/// (`VulkanState` today, abstracted behind `RendererBackend` for future Apple Metal support).
pub struct Renderer {
    pub scene: Scene,
    scene_graph: RefCell<SceneGraph>,
    cull_bvh: RefCell<CullBvh>,
    mesh_infos: Vec<MeshRenderInfo>,
    mesh_slots: SlotTable,
    texture_slots: SlotTable,
    texture_names: Vec<Option<String>>,
    material_slots: MaterialTable,
    backend: RefCell<Box<dyn RendererBackend>>,
    last_stats: RefCell<RenderStats>,
}

impl Renderer {
    /// Active rendering backend identifier (e.g. `"vulkan"` or `"metal"`).
    pub fn backend_name(&self) -> &'static str {
        self.backend.borrow().kind().as_str()
    }

    /// Shared macOS Metal backend initialization for `Renderer::new` and
    /// `Renderer::from_raw_handles`.
    #[cfg(target_os = "macos")]
    fn build_with_metal_surface(
        mut surface: crate::backend::metal::MetalSurface,
        scene: Scene,
        scene_graph: SceneGraph,
        cull_bvh: CullBvh,
    ) -> Result<Self, RendererError> {
        let decoded_images = decode_scene_images_parallel(&scene.images);
        let (texture_inputs, texture_color_spaces, texture_by_key, texture_names) =
            plan_scene_texture_uploads(&scene, decoded_images);
        for (idx, (decoded, &cs)) in texture_inputs
            .iter()
            .zip(texture_color_spaces.iter())
            .enumerate()
        {
            surface.upload_texture_slot(
                idx,
                false,
                &decoded.pixels,
                decoded.width,
                decoded.height,
                cs,
            )?;
        }

        let texture_slots = SlotTable::new(texture_names.len());
        let initial_materials =
            build_initial_material_records(&scene.materials, &texture_by_key, &texture_slots);
        let material_slots = MaterialTable::from_initial(initial_materials);
        for (mi, mat) in scene.materials.iter().enumerate() {
            let lookup = |name: &str, cs: TextureColorSpace| -> Option<usize> {
                if name.is_empty() || name == "DEFAULT_BLANK_TEXTURE.png" {
                    None
                } else {
                    texture_by_key.get(&(name.to_string(), cs)).copied()
                }
            };
            let resolved = ResolvedMaterial {
                diffuse: mat.diffuse,
                albedo_slot: lookup(&mat.diffuse_texname, TextureColorSpace::Srgb),
                normal_slot: lookup(&mat.normal_texname, TextureColorSpace::Linear),
                roughness_slot: lookup(&mat.roughness_texname, TextureColorSpace::Linear),
                metallic_slot: lookup(&mat.metallic_texname, TextureColorSpace::Linear),
                height_slot: lookup(&mat.height_texname, TextureColorSpace::Linear),
                parallax_enabled: mat.parallax_enabled,
                metallic_factor: mat.metallic_factor,
                roughness_factor: mat.roughness_factor,
                opacity: mat.opacity,
                alpha_mode: mat.alpha_mode,
                uv_scale: mat.uv_scale,
                uv_offset: mat.uv_offset,
            };
            surface.upsert_material_slot(mi, true, &resolved)?;
        }

        let mut mesh_infos = Vec::with_capacity(scene.meshes.len());
        for (i, mesh) in scene.meshes.iter().enumerate() {
            let transform = *mesh.matrix.borrow();
            let index_count = surface.upsert_mesh_slot(
                i,
                true,
                mesh,
                transform,
                compute_normal_matrix_cols(transform),
            )?;
            let mat = scene.materials.get(mesh.material_index);
            let mat_opt = mat.map(|_| mesh.material_index);
            let diffuse = mat.map(|m| m.diffuse).unwrap_or([0.8, 0.8, 0.8]);
            let alpha_mode = mat.map(|m| m.alpha_mode).unwrap_or(AlphaMode::Opaque);
            let tex_name = mat.map(|m| m.diffuse_texname.as_str()).unwrap_or("");
            let is_blank_name = tex_name.is_empty() || tex_name == "DEFAULT_BLANK_TEXTURE.png";
            let tex_idx = if tex_name.is_empty() {
                0
            } else {
                texture_by_key
                    .get(&(tex_name.to_string(), TextureColorSpace::Srgb))
                    .copied()
                    .unwrap_or(0)
            };
            let has_custom_texture = !is_blank_name && tex_idx > 0;
            mesh_infos.push(MeshRenderInfo {
                first_index: 0,
                index_count,
                texture_index: tex_idx,
                material_index: mat_opt,
                alpha_mode,
                material_diffuse: [
                    diffuse[0],
                    diffuse[1],
                    diffuse[2],
                    if has_custom_texture { 1.0 } else { 0.0 },
                ],
                alive: true,
                has_custom_buffers: false,
                lod_ranges: Vec::new(),
            });
        }

        if let Some((size, pixels)) = try_load_skybox_dir(Path::new("textures/skybox")) {
            surface.set_skybox_cubemap(size, &pixels)?;
        } else {
            surface.use_procedural_skybox();
        }
        surface.set_scene_bounds(scene_graph.compute_scene_bounds());

        let mesh_slots = SlotTable::new(mesh_infos.len());
        let initial_stats = RenderStats {
            total_objects: mesh_slots.alive_count(),
            msaa_samples: 1,
            ..Default::default()
        };

        Ok(Self {
            scene,
            scene_graph: RefCell::new(scene_graph),
            cull_bvh: RefCell::new(cull_bvh),
            mesh_infos,
            mesh_slots,
            texture_slots,
            texture_names,
            material_slots,
            backend: RefCell::new(Box::new(surface)),
            last_stats: RefCell::new(initial_stats),
        })
    }

    /// Create a new renderer bound directly to an external macOS `MetalCanvasHandle`
    /// (`NSView` / `CAMetalLayer` / optional `MTLDevice`).
    #[cfg(target_os = "macos")]
    pub fn from_metal_canvas_handle(
        handle: crate::backend::metal::MetalCanvasHandle,
        scene: Scene,
    ) -> Result<Self, RendererError> {
        let scene_graph = SceneGraph::from_scene(&scene);
        let cull_bvh = CullBvh::build(&scene_graph, 16);
        let surface = crate::backend::metal::MetalSurface::from_canvas_handle(handle)?;
        Self::build_with_metal_surface(surface, scene, scene_graph, cull_bvh)
    }

    /// Create a new renderer from a `Scene` owned by a `quick3d::display::Display`.
    /// Empty scenes (0 meshes) are allowed and render the skybox / clear color.
    pub fn new(display: &Display, scene: Scene) -> Result<Self, RendererError> {
        let shader = Shader::default_vulkan()?;
        let scene_graph = SceneGraph::from_scene(&scene);
        let cull_bvh = CullBvh::build(&scene_graph, 16);
        #[cfg(target_os = "macos")]
        {
            let _ = &shader;
            use raw_window_handle::HasWindowHandle;
            let raw_window = display
                .window()
                .window_handle()
                .map_err(|e| RendererError::VulkanError(e.to_string()))?
                .as_raw();
            // SAFETY: the winit AppKit window handle is valid on this thread and
            // outlives the renderer; MetalSurface attaches the CAMetalLayer on the
            // main thread (winit's AppKit NSViews are main-thread-only).
            let surface = unsafe {
                crate::backend::metal::MetalSurface::from_window(
                    raw_window_handle::RawDisplayHandle::AppKit(
                        raw_window_handle::AppKitDisplayHandle::new(),
                    ),
                    raw_window,
                    display.inner_size().0.max(1),
                    display.inner_size().1.max(1),
                )
            }?;
            return Self::build_with_metal_surface(surface, scene, scene_graph, cull_bvh);
        }
        #[cfg(not(target_os = "macos"))]
        {
            let (mut vulkan, init) = VulkanState::new(display, &scene, &shader)?;
            let mesh_infos = init.mesh_infos;
            let mesh_slots = SlotTable::new(mesh_infos.len());
            let texture_slot_count = vulkan.textures.len();
            let texture_slots = SlotTable::new(texture_slot_count);
            let texture_names = init.texture_names;
            let material_slots = MaterialTable::from_initial(build_initial_material_records(
                &scene.materials,
                &init.texture_by_key,
                &texture_slots,
            ));
            vulkan.cached_scene_bounds = scene_graph.compute_scene_bounds();
            let msaa_raw = vulkan.msaa_samples.as_raw();
            let initial_stats = RenderStats {
                total_objects: mesh_slots.alive_count(),
                msaa_samples: msaa_raw,
                ..Default::default()
            };

            Ok(Self {
                scene,
                scene_graph: RefCell::new(scene_graph),
                cull_bvh: RefCell::new(cull_bvh),
                mesh_infos,
                mesh_slots,
                texture_slots,
                texture_names,
                material_slots,
                backend: RefCell::new(Box::new(vulkan)),
                last_stats: RefCell::new(initial_stats),
            })
        }
    }

    /// Create a new renderer bound to an external window/surface implementing
    /// `raw-window-handle` 0.6 (`HasDisplayHandle + HasWindowHandle`).
    pub fn from_window_handle<W: HasDisplayHandle + HasWindowHandle>(
        window: &W,
        width: u32,
        height: u32,
        scene: Scene,
    ) -> Result<Self, RendererError> {
        let raw_display = window
            .display_handle()
            .map_err(|e| RendererError::VulkanError(e.to_string()))?
            .as_raw();
        let raw_window = window
            .window_handle()
            .map_err(|e| RendererError::VulkanError(e.to_string()))?
            .as_raw();
        unsafe { Self::from_raw_handles(raw_display, raw_window, width, height, scene) }
    }

    /// Create a new renderer from raw `raw-window-handle` 0.6 handles and an initial extent.
    /// Empty scenes (0 meshes) are allowed and render the skybox / clear color.
    ///
    /// # Safety
    /// The caller must ensure `raw_display` and `raw_window` refer to valid native handles
    /// that outlive the returned `Renderer`.
    pub unsafe fn from_raw_handles(
        raw_display: RawDisplayHandle,
        raw_window: RawWindowHandle,
        width: u32,
        height: u32,
        scene: Scene,
    ) -> Result<Self, RendererError> {
        let shader = Shader::default_vulkan()?;
        let scene_graph = SceneGraph::from_scene(&scene);
        let cull_bvh = CullBvh::build(&scene_graph, 16);
        #[cfg(target_os = "macos")]
        {
            let _ = &shader;
            let surface = unsafe {
                crate::backend::metal::MetalSurface::from_window(
                    raw_display,
                    raw_window,
                    width.max(1),
                    height.max(1),
                )
            }?;
            return Self::build_with_metal_surface(surface, scene, scene_graph, cull_bvh);
        }
        #[cfg(not(target_os = "macos"))]
        {
            let (mut vulkan, init) = VulkanState::new_from_raw_handles(
                raw_display,
                raw_window,
                width,
                height,
                &scene,
                &shader,
                None,
            )?;
            let mesh_infos = init.mesh_infos;
            let mesh_slots = SlotTable::new(mesh_infos.len());
            let texture_slot_count = vulkan.textures.len();
            let texture_slots = SlotTable::new(texture_slot_count);
            let texture_names = init.texture_names;
            let material_slots = MaterialTable::from_initial(build_initial_material_records(
                &scene.materials,
                &init.texture_by_key,
                &texture_slots,
            ));
            vulkan.cached_scene_bounds = scene_graph.compute_scene_bounds();
            let msaa_raw = vulkan.msaa_samples.as_raw();
            let initial_stats = RenderStats {
                total_objects: mesh_slots.alive_count(),
                msaa_samples: msaa_raw,
                ..Default::default()
            };

            Ok(Self {
                scene,
                scene_graph: RefCell::new(scene_graph),
                cull_bvh: RefCell::new(cull_bvh),
                mesh_infos,
                mesh_slots,
                texture_slots,
                texture_names,
                material_slots,
                backend: RefCell::new(Box::new(vulkan)),
                last_stats: RefCell::new(initial_stats),
            })
        }
    }

    /// Current swapchain extent `(width, height)` in physical pixels.
    pub fn extent(&self) -> (u32, u32) {
        self.backend.borrow().extent()
    }

    /// Recreate the swapchain for an explicit physical pixel extent.
    /// Returns `Ok(false)` without modifying GPU resources when either dimension is zero.
    pub fn resize(&self, width: u32, height: u32) -> Result<bool, RendererError> {
        self.backend.borrow_mut().resize(width, height)
    }

    /// Per-frame rendering and visibility culling statistics from the last rendered frame.
    pub fn stats(&self) -> RenderStats {
        self.last_stats.borrow().clone()
    }

    /// Aggregate world-space bounding sphere of the loaded scene.
    pub fn scene_bounds(&self) -> BoundingSphere {
        self.backend.borrow().scene_bounds()
    }

    /// Enable or disable skybox rendering.
    pub fn set_skybox_enabled(&self, enabled: bool) {
        self.backend.borrow_mut().set_skybox_enabled(enabled);
    }

    /// Returns whether skybox rendering is currently enabled.
    pub fn is_skybox_enabled(&self) -> bool {
        self.backend.borrow().is_skybox_enabled()
    }

    /// Enable or disable directional shadow mapping.
    /// Default is enabled. Toggling does not rebuild the renderer or re-upload the scene.
    pub fn set_shadows_enabled(&self, enabled: bool) {
        self.backend.borrow_mut().set_shadows_enabled(enabled);
    }

    /// Returns whether directional shadow mapping is currently enabled.
    pub fn is_shadows_enabled(&self) -> bool {
        self.backend.borrow().is_shadows_enabled()
    }

    /// Adds a point light. Returns its light id, or `None` when all 16 slots are in use.
    pub fn add_point_light(
        &self,
        position: Vec3,
        color: [f32; 3],
        intensity: f32,
        range: f32,
    ) -> Option<usize> {
        self.backend
            .borrow_mut()
            .add_light(Light::point(position, color, intensity, range))
    }

    /// Adds a spot light (cone half-angles in radians). Returns its light id,
    /// or `None` when all 16 slots are in use.
    pub fn add_spot_light(
        &self,
        position: Vec3,
        color: [f32; 3],
        intensity: f32,
        range: f32,
        direction: Vec3,
        inner_cone: f32,
        outer_cone: f32,
    ) -> Option<usize> {
        self.backend.borrow_mut().add_light(Light::spot(
            position, color, intensity, range, direction, inner_cone, outer_cone,
        ))
    }

    /// Removes a light by id. Returns `true` if a light was removed.
    pub fn remove_light(&self, id: usize) -> bool {
        self.backend.borrow_mut().remove_light(id)
    }

    /// Moves a light and (for spot lights) re-aims it. Returns `true` if the id is live.
    pub fn set_light_transform(&self, id: usize, position: Vec3, direction: Vec3) -> bool {
        self.backend
            .borrow_mut()
            .set_light_transform(id, position, direction)
    }

    /// Number of lights currently resident in the light array.
    pub fn light_count(&self) -> usize {
        self.backend.borrow().light_count()
    }

    /// Registers a reflection probe at `position` with influence `radius`.
    /// Radiance is captured by `bake_reflection_probes`.
    pub fn add_reflection_probe(
        &self,
        position: Vec3,
        radius: f32,
    ) -> Result<ReflectionProbeId, RendererError> {
        self.backend
            .borrow_mut()
            .add_reflection_probe(position, radius)
    }

    /// Removes a reflection probe. Returns `true` if the id was live.
    pub fn remove_reflection_probe(&self, id: ReflectionProbeId) -> bool {
        self.backend.borrow_mut().remove_reflection_probe(id)
    }

    /// Re-captures every registered probe from the scene as rendered with the
    /// mesh transforms of the last rendered frame.
    pub fn bake_reflection_probes(
        &self,
        shader: &Shader,
        camera: &Camera,
    ) -> Result<(), RendererError> {
        let mut backend = self.backend.borrow_mut();
        let mut graph = self.scene_graph.borrow_mut();
        backend.bake_reflection_probes(shader, camera, &mut graph, &self.mesh_infos)
    }

    /// Enable or disable automatic GPU instancing of meshes that share a
    /// material (8 or more visible meshes). Default is enabled.
    pub fn set_auto_instancing_enabled(&self, enabled: bool) {
        self.backend
            .borrow_mut()
            .set_auto_instancing_enabled(enabled);
    }

    /// Returns whether automatic GPU instancing is currently enabled.
    pub fn is_auto_instancing_enabled(&self) -> bool {
        self.backend.borrow().is_auto_instancing_enabled()
    }

    /// Enable or disable ACES tonemapping at the end of the lit pass.
    /// Default is enabled.
    pub fn set_tonemapping_enabled(&self, enabled: bool) {
        self.backend.borrow_mut().set_tonemapping_enabled(enabled);
    }

    /// Returns whether ACES tonemapping is currently enabled.
    pub fn is_tonemapping_enabled(&self) -> bool {
        self.backend.borrow().is_tonemapping_enabled()
    }

    /// Replaces the ordered compositor pass chain (B-091).
    ///
    /// The chain is normalized first: duplicate passes are dropped, `Lit` is
    /// prepended when missing (nothing shades without it), and an empty slice
    /// restores [`default_post_chain`]. Inactive nodes stay in place so runtime
    /// toggles never reorder the frame.
    pub fn set_post_chain(&self, chain: &[PassNode]) {
        let normalized = if chain.is_empty() {
            default_post_chain()
        } else {
            normalize_post_chain(chain)
        };
        self.backend.borrow_mut().set_post_chain(&normalized);
    }

    /// Returns the active compositor chain, in execution order.
    pub fn post_chain(&self) -> Vec<PassNode> {
        self.backend.borrow().post_chain()
    }

    /// Enables or disables one compositor pass without changing the chain order.
    /// Returns `true` when a matching node was found.
    pub fn set_post_pass_enabled(&self, pass: PostPass, enabled: bool) -> bool {
        let mut chain = self.post_chain();
        let mut found = false;
        for node in chain.iter_mut() {
            if node.pass == pass {
                node.enabled = enabled;
                found = true;
                break;
            }
        }
        if found {
            self.backend.borrow_mut().set_post_chain(&chain);
        }
        found
    }

    /// Returns whether a compositor pass would run right now (enabled in the
    /// chain and supported by the current device state).
    pub fn is_post_pass_enabled(&self, pass: PostPass) -> bool {
        let chain = self.post_chain();
        let stats = self.stats();
        plan_post_passes(
            &chain,
            stats.hdr_target,
            self.is_tonemapping_enabled(),
            self.is_reflections_enabled(),
        )
        .contains(&pass)
    }

    /// Enables or disables the bloom compositor pass without reordering the chain (B-092).
    pub fn set_bloom_enabled(&self, enabled: bool) -> bool {
        self.set_post_pass_enabled(PostPass::Bloom, enabled)
    }

    /// Returns whether the bloom compositor pass is active for the current device state (B-092).
    pub fn is_bloom_enabled(&self) -> bool {
        self.is_post_pass_enabled(PostPass::Bloom)
    }

    /// Enables or disables the half-res SSAO compositor pass without reordering the chain (B-092).
    pub fn set_ssao_enabled(&self, enabled: bool) -> bool {
        self.set_post_pass_enabled(PostPass::Ssao, enabled)
    }

    /// Returns whether the half-res SSAO compositor pass is active for the current device state (B-092).
    pub fn is_ssao_enabled(&self) -> bool {
        self.is_post_pass_enabled(PostPass::Ssao)
    }

    /// Enable or disable weighted blended order-independent transparency (B-097).
    /// When disabled (default), transparent meshes render back-to-front in the main pass.
    pub fn set_oit_enabled(&self, enabled: bool) {
        self.backend.borrow_mut().set_oit_enabled(enabled);
    }

    /// Returns whether weighted blended OIT is currently enabled (B-097).
    pub fn is_oit_enabled(&self) -> bool {
        self.backend.borrow().is_oit_enabled()
    }

    /// Returns `(cached_entries, hits, misses)` for the shader permutation cache (B-098).
    pub fn shader_permutation_cache_stats(&self) -> (usize, u64, u64) {
        self.backend.borrow().shader_permutation_cache_stats()
    }

    /// Enable or disable Forward+ tile light culling (16x16 tile light lists).
    /// Default is enabled. Has no effect when no local lights are active.
    pub fn set_forward_plus_enabled(&self, enabled: bool) {
        self.backend.borrow_mut().set_forward_plus_enabled(enabled);
    }

    /// Returns whether Forward+ tile light culling is currently enabled.
    pub fn is_forward_plus_enabled(&self) -> bool {
        self.backend.borrow().is_forward_plus_enabled()
    }

    /// Enable or disable point/spot light shadow mapping into the cube-array
    /// atlas (Vulkan backend). Default is enabled. Other backends store the
    /// flag but render no local shadow GPU path.
    pub fn set_local_light_shadows_enabled(&self, enabled: bool) {
        self.backend
            .borrow_mut()
            .set_local_light_shadows_enabled(enabled);
    }

    /// Returns whether local (point/spot) light shadows are currently enabled.
    pub fn is_local_light_shadows_enabled(&self) -> bool {
        self.backend.borrow().is_local_light_shadows_enabled()
    }

    /// Sets the number of directional shadow cascades (1..=3). Default is 3.
    /// Values outside the range are clamped.
    pub fn set_shadow_cascades(&self, cascades: u32) {
        self.backend.borrow_mut().set_shadow_cascades(cascades);
    }

    /// Returns the active directional shadow cascade count.
    pub fn shadow_cascade_count(&self) -> u32 {
        self.backend.borrow().shadow_cascade_count()
    }

    /// Enable or disable point/spot light contribution to the lit pass.
    /// Default is enabled.
    pub fn set_local_lights_enabled(&self, enabled: bool) {
        self.backend.borrow_mut().set_local_lights_enabled(enabled);
    }

    /// Returns whether point/spot lights are currently enabled.
    pub fn is_local_lights_enabled(&self) -> bool {
        self.backend.borrow().is_local_lights_enabled()
    }

    /// Enable or disable scene reflections (skybox environment + screen-space hits).
    /// Default is enabled. Toggling does not rebuild the renderer or re-upload the scene.
    pub fn set_reflections_enabled(&self, enabled: bool) {
        self.backend.borrow_mut().set_reflections_enabled(enabled);
    }

    /// Returns whether scene reflections are currently enabled.
    pub fn is_reflections_enabled(&self) -> bool {
        self.backend.borrow().is_reflections_enabled()
    }

    /// Enable or disable hardware ray tracing for the lit pass.
    /// Default is disabled. Enabling is a no-op when the device or backend
    /// does not support Vulkan ray query. Toggling does not rebuild the
    /// renderer or re-upload the scene.
    pub fn set_ray_tracing_enabled(&self, enabled: bool) {
        self.backend.borrow_mut().set_ray_tracing_enabled(enabled);
    }

    /// Returns whether hardware ray tracing is currently enabled.
    pub fn is_ray_tracing_enabled(&self) -> bool {
        self.backend.borrow().is_ray_tracing_enabled()
    }

    /// Returns whether the current backend/device can run the ray-tracing path.
    pub fn is_ray_tracing_supported(&self) -> bool {
        self.backend.borrow().is_ray_tracing_supported()
    }

    /// Upload 6 square RGBA8 cubemap faces (`+X, -X, +Y, -Y, +Z, -Z`) for skybox rendering.
    pub fn set_skybox_cubemap_faces(
        &self,
        faces_rgba: [&[u8]; 6],
        size: u32,
    ) -> Result<(), RendererError> {
        if size == 0 {
            return Err(RendererError::VulkanError(
                "skybox cubemap face size must be greater than zero".to_string(),
            ));
        }
        let expected_len = (size as usize)
            .checked_mul(size as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| {
                RendererError::VulkanError("skybox cubemap dimensions overflow".to_string())
            })?;
        let mut packed = Vec::with_capacity(expected_len * 6);
        for (idx, face) in faces_rgba.iter().enumerate() {
            if face.len() != expected_len {
                return Err(RendererError::VulkanError(format!(
                    "skybox face {} byte length {} does not match {}x{} RGBA ({})",
                    idx,
                    face.len(),
                    size,
                    size,
                    expected_len
                )));
            }
            packed.extend_from_slice(face);
        }
        self.backend.borrow_mut().set_skybox_cubemap(size, &packed)
    }

    /// Switch back to the built-in procedural atmospheric skybox shader.
    pub fn use_procedural_skybox(&self) {
        self.backend.borrow_mut().use_procedural_skybox();
    }

    /// Replace the editor overlay batch (grid lines, bounding lines, gizmo lines/tris).
    pub fn set_overlay_batch(&self, batch: OverlayBatch) {
        self.backend.borrow_mut().set_overlay_batch(batch);
    }

    /// Clear all editor overlay geometry.
    pub fn clear_overlay(&self) {
        self.backend.borrow_mut().clear_overlay();
    }

    /// Configure active selected mesh IDs to highlight with an automatic wireframe overlay.
    pub fn set_selected_meshes(&self, ids: &[MeshId]) {
        let mut indices = Vec::with_capacity(ids.len());
        for id in ids {
            if let Some(idx) = self.mesh_slots.validate(id.index, id.generation) {
                indices.push(idx);
            }
        }
        self.backend.borrow_mut().set_selected_mesh_indices(indices);
    }

    /// Perform BVH-accelerated CPU ray-triangle object picking from normalized device coordinates `[-1, 1]`.
    pub fn pick_ray(&self, camera: &Camera, ndc_x: f32, ndc_y: f32) -> Option<(MeshId, RayHit)> {
        let ray = Ray::from_ndc(
            ndc_x,
            ndc_y,
            &camera.modelview_matrix,
            &camera.projection_matrix,
        )?;
        let graph = self.scene_graph.borrow();
        let bvh = self.cull_bvh.borrow();
        let hit = pick_scene_ray(&self.scene, &graph, &bvh, &ray)?;
        let alive = self
            .mesh_infos
            .get(hit.mesh_index)
            .map(|m| m.alive)
            .unwrap_or(false);
        if !alive {
            return None;
        }
        let mesh_id = MeshId {
            index: hit.mesh_index as u32,
            generation: *self.mesh_slots.generations.get(hit.mesh_index)?,
        };
        Some((mesh_id, hit))
    }

    /// Look up a live `Mesh` by name.
    pub fn get_mesh(&self, name: &str) -> Result<&Mesh, Error> {
        for (idx, mesh) in self.scene.meshes.iter().enumerate() {
            if self.mesh_infos.get(idx).map(|m| m.alive).unwrap_or(false) && mesh.name == name {
                return Ok(mesh);
            }
        }
        Err(Error::new(ErrorKind::NotFound, "Unable to load mesh"))
    }

    /// Return all currently live `MeshId` handles.
    pub fn mesh_ids(&self) -> Vec<MeshId> {
        self.mesh_slots
            .alive
            .iter()
            .enumerate()
            .filter_map(|(i, &alive)| {
                if alive {
                    Some(MeshId {
                        index: i as u32,
                        generation: self.mesh_slots.generations[i],
                    })
                } else {
                    None
                }
            })
            .collect()
    }

    /// Look up a live `MeshId` by mesh name.
    pub fn mesh_id_by_name(&self, name: &str) -> Option<MeshId> {
        for (i, mesh) in self.scene.meshes.iter().enumerate() {
            if self.mesh_infos.get(i).map(|m| m.alive).unwrap_or(false) && mesh.name == name {
                return Some(MeshId {
                    index: i as u32,
                    generation: self.mesh_slots.generations[i],
                });
            }
        }
        None
    }

    /// Upload a new RGBA8 GPU texture using sRGB color space and return its stable `TextureId`.
    ///
    /// For non-color PBR maps (normal, roughness, metallic), prefer
    /// [`Self::upload_texture_with_color_space`] with [`TextureColorSpace::Linear`].
    pub fn upload_texture(
        &mut self,
        name: impl Into<String>,
        rgba: &[u8],
        width: u32,
        height: u32,
    ) -> Result<TextureId, RendererError> {
        self.upload_texture_with_color_space(name, rgba, width, height, TextureColorSpace::Srgb)
    }

    /// Upload a new RGBA8 GPU texture with an explicit color space (`Srgb` for albedo,
    /// `Linear` / `R8G8B8A8_UNORM` for normal, roughness, and metallic maps) and return
    /// its stable `TextureId`.
    pub fn upload_texture_with_color_space(
        &mut self,
        name: impl Into<String>,
        rgba: &[u8],
        width: u32,
        height: u32,
        color_space: TextureColorSpace,
    ) -> Result<TextureId, RendererError> {
        let (slot_idx, generation, reused) = self.texture_slots.alloc();
        if let Err(err) = self.backend.borrow_mut().upload_texture_slot(
            slot_idx,
            reused,
            rgba,
            width,
            height,
            color_space,
        ) {
            let _ = self.texture_slots.free_slot(slot_idx as u32, generation);
            return Err(err);
        }
        if reused {
            self.texture_names[slot_idx] = Some(name.into());
        } else {
            self.texture_names.push(Some(name.into()));
        }
        Ok(TextureId {
            index: slot_idx as u32,
            generation,
        })
    }

    /// Remove a dynamically uploaded texture, deferring GPU destruction until safe.
    /// Slot 0 (the built-in 1x1 white fallback texture) cannot be removed.
    /// Any live `MaterialId` referencing this texture falls back cleanly to defaults.
    pub fn remove_texture(&mut self, id: TextureId) -> Result<(), RendererError> {
        if id.index == 0 {
            return Err(RendererError::VulkanError(
                "cannot remove built-in default white texture".to_string(),
            ));
        }
        let slot_idx = self
            .texture_slots
            .free_slot(id.index, id.generation)
            .ok_or_else(|| RendererError::VulkanError("stale or invalid TextureId".to_string()))?;
        self.backend.borrow_mut().remove_texture_slot(slot_idx);
        if let Some(n) = self.texture_names.get_mut(slot_idx) {
            *n = None;
        }
        // Reset any live mesh still pointing directly at this texture back to fallback slot 0.
        for info in &mut self.mesh_infos {
            if info.texture_index == slot_idx {
                info.texture_index = 0;
                info.material_diffuse[3] = 0.0;
            }
        }
        // Strip the removed texture from any live PBR materials and refresh their GPU descriptors.
        let modified_mats = self.material_slots.strip_texture(id);
        for (mat_idx, cleared_albedo) in modified_mats {
            if let Some(desc) = self.material_slots.get(mat_idx).cloned() {
                let resolved = self.resolve_material_desc(&desc)?;
                self.backend
                    .borrow_mut()
                    .upsert_material_slot(mat_idx, false, &resolved)?;
                if cleared_albedo {
                    for info in &mut self.mesh_infos {
                        if info.material_index == Some(mat_idx) {
                            info.texture_index = 0;
                            info.material_diffuse[3] = 0.0;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn resolve_optional_texture_slot(
        &self,
        texture_id: Option<TextureId>,
    ) -> Result<Option<usize>, RendererError> {
        match texture_id {
            None => Ok(None),
            Some(tid) => {
                let idx = self
                    .texture_slots
                    .validate(tid.index, tid.generation)
                    .ok_or_else(|| {
                        RendererError::VulkanError("stale or invalid TextureId".to_string())
                    })?;
                Ok(Some(idx))
            }
        }
    }

    fn resolve_material_desc(
        &self,
        desc: &MaterialDesc,
    ) -> Result<ResolvedMaterial, RendererError> {
        Ok(ResolvedMaterial {
            diffuse: desc.diffuse,
            albedo_slot: self.resolve_optional_texture_slot(desc.albedo_texture)?,
            normal_slot: self.resolve_optional_texture_slot(desc.normal_texture)?,
            roughness_slot: self.resolve_optional_texture_slot(desc.roughness_texture)?,
            metallic_slot: self.resolve_optional_texture_slot(desc.metallic_texture)?,
            height_slot: self.resolve_optional_texture_slot(desc.height_texture)?,
            parallax_enabled: desc.parallax_enabled,
            metallic_factor: desc.metallic_factor,
            roughness_factor: desc.roughness_factor,
            opacity: desc.opacity,
            alpha_mode: desc.alpha_mode,
            uv_scale: desc.uv_scale,
            uv_offset: desc.uv_offset,
        })
    }

    /// Look up a live `MaterialId` by material name.
    pub fn material_id_by_name(&self, name: &str) -> Option<MaterialId> {
        self.material_slots.find_by_name(name)
    }

    /// Register a new runtime PBR material without recreating `Renderer`.
    pub fn add_material(&mut self, desc: MaterialDesc) -> Result<MaterialId, RendererError> {
        let resolved = self.resolve_material_desc(&desc)?;
        let (slot_idx, generation, reused) = self.material_slots.alloc(desc);
        if let Err(err) = self
            .backend
            .borrow_mut()
            .upsert_material_slot(slot_idx, !reused, &resolved)
        {
            self.material_slots.rollback_alloc(slot_idx, generation);
            return Err(err);
        }
        Ok(MaterialId {
            index: slot_idx as u32,
            generation,
        })
    }

    /// Update an existing live PBR material in place (with deferred GPU retirement).
    /// Also syncs cached draw state (`alpha_mode`, `texture_index`, `material_diffuse`)
    /// for all live meshes referencing this material.
    pub fn update_material(
        &mut self,
        id: MaterialId,
        desc: MaterialDesc,
    ) -> Result<(), RendererError> {
        let slot_idx = self
            .material_slots
            .validate(id)
            .ok_or_else(|| RendererError::VulkanError("stale or invalid MaterialId".to_string()))?;
        let resolved = self.resolve_material_desc(&desc)?;
        self.backend
            .borrow_mut()
            .upsert_material_slot(slot_idx, false, &resolved)?;
        let _ = self.material_slots.update(id, desc);
        let tex_idx = resolved.albedo_slot.unwrap_or(0);
        let mat_diffuse = resolved.to_material_diffuse();
        for info in &mut self.mesh_infos {
            if info.material_index == Some(slot_idx) {
                info.texture_index = tex_idx;
                info.alpha_mode = resolved.alpha_mode;
                info.material_diffuse = mat_diffuse;
            }
        }
        Ok(())
    }

    /// Remove a live PBR material, deferring GPU descriptor/UBO destruction until safe.
    /// Any live mesh referencing it reverts to its fallback diffuse state (`material_index = None`).
    pub fn remove_material(&mut self, id: MaterialId) -> Result<(), RendererError> {
        let slot_idx = self
            .material_slots
            .remove(id)
            .ok_or_else(|| RendererError::VulkanError("stale or invalid MaterialId".to_string()))?;
        self.backend.borrow_mut().remove_material_slot(slot_idx);
        for info in &mut self.mesh_infos {
            if info.material_index == Some(slot_idx) {
                info.material_index = None;
                info.alpha_mode = AlphaMode::Opaque;
                info.texture_index = 0;
                info.material_diffuse[3] = 0.0;
            }
        }
        Ok(())
    }

    /// Assign (or clear with `None`) a runtime PBR material on a live mesh.
    pub fn set_mesh_material(
        &mut self,
        mesh_id: MeshId,
        material_id: Option<MaterialId>,
    ) -> Result<(), RendererError> {
        let mesh_slot = self
            .mesh_slots
            .validate(mesh_id.index, mesh_id.generation)
            .ok_or_else(|| RendererError::VulkanError("stale or invalid MeshId".to_string()))?;
        match material_id {
            None => {
                self.mesh_infos[mesh_slot].material_index = None;
                self.mesh_infos[mesh_slot].alpha_mode = AlphaMode::Opaque;
                self.mesh_infos[mesh_slot].texture_index = 0;
                self.mesh_infos[mesh_slot].material_diffuse[3] = 0.0;
                Ok(())
            }
            Some(mid) => {
                let mat_slot = self.material_slots.validate(mid).ok_or_else(|| {
                    RendererError::VulkanError("stale or invalid MaterialId".to_string())
                })?;
                let desc = self
                    .material_slots
                    .get(mat_slot)
                    .ok_or_else(|| {
                        RendererError::VulkanError("stale or invalid MaterialId".to_string())
                    })?
                    .clone();
                let resolved = self.resolve_material_desc(&desc)?;
                let info = &mut self.mesh_infos[mesh_slot];
                info.material_index = Some(mat_slot);
                info.alpha_mode = resolved.alpha_mode;
                info.texture_index = resolved.albedo_slot.unwrap_or(0);
                info.material_diffuse = resolved.to_material_diffuse();
                self.scene.meshes[mesh_slot].material_index = mat_slot;
                Ok(())
            }
        }
    }

    /// Add a new mesh at runtime bound to an optional PBR `MaterialId`.
    pub fn add_mesh_with_material(
        &mut self,
        mesh: Mesh,
        material_id: Option<MaterialId>,
    ) -> Result<MeshId, RendererError> {
        let id = self.add_mesh(mesh, None, [0.8, 0.8, 0.8])?;
        if let Some(mid) = material_id {
            if let Err(err) = self.set_mesh_material(id, Some(mid)) {
                let _ = self.remove_mesh(id);
                return Err(err);
            }
        }
        Ok(id)
    }

    /// Replace an existing mesh's geometry/transform and bind an optional PBR `MaterialId`.
    pub fn update_mesh_with_material(
        &mut self,
        id: MeshId,
        mesh: Mesh,
        material_id: Option<MaterialId>,
    ) -> Result<(), RendererError> {
        self.update_mesh(id, mesh, None, [0.8, 0.8, 0.8])?;
        self.set_mesh_material(id, material_id)
    }

    /// Replace a live mesh with the current generated geometry of a Heightfield.
    pub fn update_heightfield_mesh(
        &mut self,
        id: MeshId,
        heightfield: &Heightfield,
        texture_id: Option<TextureId>,
        material_diffuse: [f32; 3],
    ) -> Result<(), RendererError> {
        self.update_mesh(id, heightfield.mesh(), texture_id, material_diffuse)
    }

    fn resolve_texture_slot(
        &self,
        texture_id: Option<TextureId>,
    ) -> Result<(usize, bool), RendererError> {
        match texture_id {
            None => Ok((0, false)),
            Some(tid) => {
                let idx = self
                    .texture_slots
                    .validate(tid.index, tid.generation)
                    .ok_or_else(|| {
                        RendererError::VulkanError("stale or invalid TextureId".to_string())
                    })?;
                Ok((idx, idx > 0))
            }
        }
    }

    /// Add a new mesh at runtime without recreating the Vulkan device or swapchain.
    pub fn add_mesh(
        &mut self,
        mesh: Mesh,
        texture_id: Option<TextureId>,
        material_diffuse: [f32; 3],
    ) -> Result<MeshId, RendererError> {
        let (tex_idx, has_custom_tex) = self.resolve_texture_slot(texture_id)?;
        let (local_center, local_radius) = if mesh.radius > 0.0 {
            (Vec3::from(mesh.center), mesh.radius)
        } else {
            let s = calculate_bounding_sphere(&mesh.vertices);
            (s.center, s.radius)
        };
        let transform = *mesh.matrix.borrow();

        let mut backend = self.backend.borrow_mut();
        let normal_cols = compute_normal_matrix_cols(transform);
        let (slot_idx, generation, reused) = self.mesh_slots.alloc();
        let index_count =
            match backend.upsert_mesh_slot(slot_idx, !reused, &mesh, transform, normal_cols) {
                Ok(cnt) => cnt,
                Err(err) => {
                    let _ = self.mesh_slots.free_slot(slot_idx as u32, generation);
                    return Err(err);
                }
            };
        let info = MeshRenderInfo {
            first_index: 0,
            index_count,
            texture_index: tex_idx,
            material_index: None,
            alpha_mode: AlphaMode::Opaque,
            material_diffuse: [
                material_diffuse[0],
                material_diffuse[1],
                material_diffuse[2],
                if has_custom_tex { 1.0 } else { 0.0 },
            ],
            alive: true,
            has_custom_buffers: true,
            lod_ranges: Vec::new(),
        };

        if reused {
            self.mesh_infos[slot_idx] = info;
            self.scene.meshes[slot_idx] = mesh;
        } else {
            self.mesh_infos.push(info);
            self.scene.meshes.push(mesh);
        }

        let name = self.scene.meshes[slot_idx].name.clone();
        let mut graph = self.scene_graph.borrow_mut();
        graph.add_mesh_node(name, slot_idx, local_center, local_radius, transform);
        self.cull_bvh.borrow_mut().mark_dirty();
        backend.set_scene_bounds(graph.compute_scene_bounds());
        backend.mark_shadow_dirty();

        Ok(MeshId {
            index: slot_idx as u32,
            generation,
        })
    }

    /// Replace an existing mesh's geometry/material/transform while keeping its `MeshId` stable.
    pub fn update_mesh(
        &mut self,
        id: MeshId,
        mesh: Mesh,
        texture_id: Option<TextureId>,
        material_diffuse: [f32; 3],
    ) -> Result<(), RendererError> {
        let slot_idx = self
            .mesh_slots
            .validate(id.index, id.generation)
            .ok_or_else(|| RendererError::VulkanError("stale or invalid MeshId".to_string()))?;
        let (tex_idx, has_custom_tex) = self.resolve_texture_slot(texture_id)?;
        let (local_center, local_radius) = if mesh.radius > 0.0 {
            (Vec3::from(mesh.center), mesh.radius)
        } else {
            let s = calculate_bounding_sphere(&mesh.vertices);
            (s.center, s.radius)
        };
        let transform = *mesh.matrix.borrow();

        let mut backend = self.backend.borrow_mut();
        let index_count = backend.upsert_mesh_slot(
            slot_idx,
            false,
            &mesh,
            transform,
            compute_normal_matrix_cols(transform),
        )?;

        self.mesh_infos[slot_idx] = MeshRenderInfo {
            first_index: 0,
            index_count,
            texture_index: tex_idx,
            material_index: None,
            alpha_mode: AlphaMode::Opaque,
            material_diffuse: [
                material_diffuse[0],
                material_diffuse[1],
                material_diffuse[2],
                if has_custom_tex { 1.0 } else { 0.0 },
            ],
            alive: true,
            has_custom_buffers: true,
            lod_ranges: Vec::new(),
        };
        self.scene.meshes[slot_idx] = mesh;

        let mut graph = self.scene_graph.borrow_mut();
        let mut bvh = self.cull_bvh.borrow_mut();
        if let Some(sphere) =
            graph.update_mesh_node(slot_idx, local_center, local_radius, transform)
        {
            bvh.update_mesh_bounds(slot_idx, sphere);
        } else {
            bvh.mark_dirty();
        }
        backend.set_scene_bounds(graph.compute_scene_bounds());
        backend.mark_shadow_dirty();
        Ok(())
    }

    /// Update a live mesh's transform and incrementally refit `CullBvh` + scene bounds.
    pub fn set_mesh_transform(&mut self, id: MeshId, transform: Mat4) -> Result<(), RendererError> {
        let slot_idx = self
            .mesh_slots
            .validate(id.index, id.generation)
            .ok_or_else(|| RendererError::VulkanError("stale or invalid MeshId".to_string()))?;
        *self.scene.meshes[slot_idx].matrix.borrow_mut() = transform;
        let mut backend = self.backend.borrow_mut();
        backend.update_mesh_transform(slot_idx, transform, compute_normal_matrix_cols(transform));

        let mut graph = self.scene_graph.borrow_mut();
        let mut bvh = self.cull_bvh.borrow_mut();
        if let Some(sphere) = graph.sync_mesh_matrix(slot_idx, transform) {
            bvh.update_mesh_bounds(slot_idx, sphere);
        } else {
            bvh.mark_dirty();
        }
        backend.set_scene_bounds(graph.compute_scene_bounds());
        backend.mark_shadow_dirty();
        Ok(())
    }

    /// Remove a mesh from rendering, invalidating its `MeshId` and deferring GPU buffer cleanup.
    pub fn remove_mesh(&mut self, id: MeshId) -> Result<(), RendererError> {
        let slot_idx = self
            .mesh_slots
            .free_slot(id.index, id.generation)
            .ok_or_else(|| RendererError::VulkanError("stale or invalid MeshId".to_string()))?;
        let mut backend = self.backend.borrow_mut();
        backend.remove_mesh_slot(slot_idx);
        self.mesh_infos[slot_idx].alive = false;
        self.mesh_infos[slot_idx].index_count = 0;
        self.mesh_infos[slot_idx].has_custom_buffers = false;
        self.scene.meshes[slot_idx].vertices.clear();
        self.scene.meshes[slot_idx].indices.clear();

        let mut graph = self.scene_graph.borrow_mut();
        graph.remove_mesh_node(slot_idx);
        self.cull_bvh.borrow_mut().mark_dirty();
        backend.set_scene_bounds(graph.compute_scene_bounds());
        backend.mark_shadow_dirty();
        Ok(())
    }

    /// Assign per-instance model transforms to a live mesh so it draws via hardware instancing
    /// (`cmd_draw_indexed` with `instance_count = transforms.len()`). Passing an empty slice clears
    /// custom instances and reverts to a single identity draw.
    pub fn set_mesh_instances(
        &mut self,
        id: MeshId,
        transforms: &[Mat4],
    ) -> Result<(), RendererError> {
        let slot_idx = self
            .mesh_slots
            .validate(id.index, id.generation)
            .ok_or_else(|| RendererError::VulkanError("stale or invalid MeshId".to_string()))?;
        self.backend
            .borrow_mut()
            .set_mesh_instances(slot_idx, transforms)
    }

    /// Remove custom hardware instances from a mesh, reverting to a single draw.
    pub fn clear_mesh_instances(&mut self, id: MeshId) -> Result<(), RendererError> {
        self.set_mesh_instances(id, &[])
    }

    /// Return the active hardware instance count for a live mesh (`1` when non-instanced).
    pub fn mesh_instance_count(&self, id: MeshId) -> Option<usize> {
        let slot_idx = self.mesh_slots.validate(id.index, id.generation)?;
        Some(self.backend.borrow().mesh_instance_count(slot_idx))
    }

    /// Upload or replace per-vertex 4-bone skeletal skinning influences for a live mesh (`B-096`).
    /// Passing an empty slice clears skinning and reverts the mesh to the unskinned fast path.
    pub fn set_mesh_skin_influences(
        &mut self,
        id: MeshId,
        influences: &[crate::common::VertexSkinInfluence],
    ) -> Result<(), RendererError> {
        let slot_idx = self
            .mesh_slots
            .validate(id.index, id.generation)
            .ok_or_else(|| RendererError::VulkanError("stale or invalid MeshId".to_string()))?;
        self.backend
            .borrow_mut()
            .set_mesh_skin_influences(slot_idx, influences)
    }

    /// Clear skeletal skinning influences from a live mesh.
    pub fn clear_mesh_skin_influences(&mut self, id: MeshId) -> Result<(), RendererError> {
        self.set_mesh_skin_influences(id, &[])
    }

    /// Select which skin palette index (`0`, `1`, ...) a live skinned mesh reads from (`B-096`).
    pub fn set_mesh_skin_index(&mut self, id: MeshId, skin_index: usize) -> Result<(), RendererError> {
        let slot_idx = self
            .mesh_slots
            .validate(id.index, id.generation)
            .ok_or_else(|| RendererError::VulkanError("stale or invalid MeshId".to_string()))?;
        self.backend
            .borrow_mut()
            .set_mesh_skin_index(slot_idx, skin_index);
        Ok(())
    }

    /// Upload the joint matrix palette (`inverse(mesh_world) * joint_world * inverse_bind_matrix`)
    /// for `skin_index`. Fails if `matrices.len() > quick3d::common::MAX_SKIN_JOINTS`.
    pub fn set_skin_palette(
        &mut self,
        skin_index: usize,
        matrices: &[Mat4],
    ) -> Result<(), RendererError> {
        self.backend
            .borrow_mut()
            .set_skin_palette(skin_index, matrices)
    }

    /// Clear a skin palette slot (reverts meshes referencing it to unskinned fallback).
    pub fn clear_skin_palette(&mut self, skin_index: usize) -> Result<(), RendererError> {
        self.set_skin_palette(skin_index, &[])
    }

    /// Upload both the per-vertex skin influences and current animated palette for a glTF mesh
    /// from a [`crate::formats::GltfModel`] and evaluated [`SceneGraph`] (`B-064` / `B-096`).
    #[cfg(feature = "format-gltf")]
    pub fn upload_gltf_mesh_skin(
        &mut self,
        id: MeshId,
        model: &crate::formats::GltfModel,
        gltf_mesh_index: usize,
        graph: &SceneGraph,
    ) -> Result<(), RendererError> {
        let mesh_skin = model
            .mesh_skins
            .get(gltf_mesh_index)
            .and_then(|s| s.as_ref())
            .ok_or_else(|| {
                RendererError::VulkanError(format!(
                    "glTF mesh {gltf_mesh_index} has no skeletal skin data"
                ))
            })?;
        let palette = model
            .mesh_skin_palette(gltf_mesh_index, graph)
            .ok_or_else(|| {
                RendererError::VulkanError(format!(
                    "failed to evaluate skin palette for glTF mesh {gltf_mesh_index}"
                ))
            })?;
        let influences = mesh_skin.influences();
        self.set_mesh_skin_index(id, mesh_skin.skin_index)?;
        self.set_mesh_skin_influences(id, &influences)?;
        self.set_skin_palette(mesh_skin.skin_index, &palette)?;
        Ok(())
    }

    /// Render the scene using the provided `Shader`, `Camera`, and `Display`.
    pub fn render(
        &self,
        display: &Display,
        shader: &Shader,
        camera: &Camera,
    ) -> Result<(), RendererError> {
        let (width, height) = display.inner_size();
        self.render_with_extent(shader, camera, width, height)
    }

    /// Render the scene using an explicit physical pixel extent `(width, height)`,
    /// suitable for external GUI event loops embedding `Renderer`.
    pub fn render_with_extent(
        &self,
        shader: &Shader,
        camera: &Camera,
        width: u32,
        height: u32,
    ) -> Result<(), RendererError> {
        let mut backend = self.backend.borrow_mut();
        let mut graph = self.scene_graph.borrow_mut();
        let mut bvh = self.cull_bvh.borrow_mut();
        let stats = backend.render_frame(
            width,
            height,
            shader,
            camera,
            &self.scene,
            &mut graph,
            &mut bvh,
            &self.mesh_infos,
        )?;
        *self.last_stats.borrow_mut() = stats;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Vulkan helper functions
// ---------------------------------------------------------------------------

fn pick_physical_device(
    instance: &ash::Instance,
    surface_loader: &ash::khr::surface::Instance,
    surface: vk::SurfaceKHR,
) -> Result<(vk::PhysicalDevice, u32), RendererError> {
    let devices = unsafe { instance.enumerate_physical_devices()? };
    if devices.is_empty() {
        return Err(RendererError::VulkanError(
            "no Vulkan physical devices found".to_string(),
        ));
    }

    let mut candidates: Vec<(i32, vk::PhysicalDevice, u32)> = Vec::new();
    for dev in devices {
        let props = unsafe { instance.get_physical_device_properties(dev) };
        let name = unsafe { std::ffi::CStr::from_ptr(props.device_name.as_ptr()) }
            .to_string_lossy()
            .to_string();
        let qfams = unsafe { instance.get_physical_device_queue_family_properties(dev) };
        let q_idx = qfams.iter().enumerate().position(|(idx, q)| {
            let graphics = q.queue_flags.contains(vk::QueueFlags::GRAPHICS);
            let present = unsafe {
                surface_loader
                    .get_physical_device_surface_support(dev, idx as u32, surface)
                    .unwrap_or(false)
            };
            graphics && present
        });
        if let Some(idx) = q_idx {
            let mut score = match props.device_type {
                vk::PhysicalDeviceType::DISCRETE_GPU => 1000,
                vk::PhysicalDeviceType::INTEGRATED_GPU => 500,
                vk::PhysicalDeviceType::VIRTUAL_GPU => 200,
                _ => 50,
            };
            // Prefer native vendor Vulkan drivers over Direct3D12 Dozen translation layers.
            if name.contains("Direct3D12") {
                score -= 250;
            }
            candidates.push((score, dev, idx as u32));
        }
    }

    candidates.sort_by(|a, b| b.0.cmp(&a.0));
    candidates
        .first()
        .map(|&(_, dev, q)| (dev, q))
        .ok_or_else(|| RendererError::VulkanError("no suitable Vulkan GPU/queue found".to_string()))
}

pub(crate) fn find_memory_type(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    type_filter: u32,
    properties: vk::MemoryPropertyFlags,
) -> Result<u32, RendererError> {
    let mem_props = unsafe { instance.get_physical_device_memory_properties(physical_device) };
    for i in 0..mem_props.memory_type_count {
        let suitable = (type_filter & (1 << i)) != 0;
        let has_props = mem_props.memory_types[i as usize]
            .property_flags
            .contains(properties);
        if suitable && has_props {
            return Ok(i);
        }
    }
    Err(RendererError::VulkanError(
        "failed to find suitable Vulkan memory type".to_string(),
    ))
}

fn create_buffer(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    device: &ash::Device,
    size: vk::DeviceSize,
    usage: vk::BufferUsageFlags,
    properties: vk::MemoryPropertyFlags,
) -> Result<(vk::Buffer, vk::DeviceMemory), RendererError> {
    let info = vk::BufferCreateInfo::default()
        .size(size)
        .usage(usage)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    let buffer = unsafe { device.create_buffer(&info, None)? };
    let req = unsafe { device.get_buffer_memory_requirements(buffer) };
    let mem_type = find_memory_type(instance, physical_device, req.memory_type_bits, properties)?;
    let alloc = vk::MemoryAllocateInfo::default()
        .allocation_size(req.size)
        .memory_type_index(mem_type);
    let memory = unsafe { device.allocate_memory(&alloc, None)? };
    unsafe { device.bind_buffer_memory(buffer, memory, 0)? };
    Ok((buffer, memory))
}

pub(crate) fn begin_single_time_commands(
    device: &ash::Device,
    command_pool: vk::CommandPool,
) -> Result<vk::CommandBuffer, RendererError> {
    let alloc = vk::CommandBufferAllocateInfo::default()
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_pool(command_pool)
        .command_buffer_count(1);
    let cmd = unsafe { device.allocate_command_buffers(&alloc)?[0] };
    let begin =
        vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
    unsafe { device.begin_command_buffer(cmd, &begin)? };
    Ok(cmd)
}

pub(crate) fn end_single_time_commands(
    device: &ash::Device,
    command_pool: vk::CommandPool,
    queue: vk::Queue,
    cmd: vk::CommandBuffer,
) -> Result<(), RendererError> {
    unsafe {
        device.end_command_buffer(cmd)?;
        let cmds = [cmd];
        let submit = vk::SubmitInfo::default().command_buffers(&cmds);
        device.queue_submit(queue, &[submit], vk::Fence::null())?;
        device.queue_wait_idle(queue)?;
        device.free_command_buffers(command_pool, &cmds);
    }
    Ok(())
}

fn upload_device_local_buffer(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    device: &ash::Device,
    command_pool: vk::CommandPool,
    graphics_queue: vk::Queue,
    bytes: &[u8],
    usage: vk::BufferUsageFlags,
) -> Result<(vk::Buffer, vk::DeviceMemory), RendererError> {
    let size = bytes.len() as vk::DeviceSize;
    let (staging_buf, staging_mem) = create_buffer(
        instance,
        physical_device,
        device,
        size,
        vk::BufferUsageFlags::TRANSFER_SRC,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )?;
    unsafe {
        let ptr = device.map_memory(staging_mem, 0, size, vk::MemoryMapFlags::empty())? as *mut u8;
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len());
        device.unmap_memory(staging_mem);
    }
    let (buffer, memory) = create_buffer(
        instance,
        physical_device,
        device,
        size,
        vk::BufferUsageFlags::TRANSFER_DST | usage,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    copy_buffer(
        device,
        command_pool,
        graphics_queue,
        staging_buf,
        buffer,
        size,
    )?;
    unsafe {
        device.destroy_buffer(staging_buf, None);
        device.free_memory(staging_mem, None);
    }
    Ok((buffer, memory))
}

pub(crate) fn copy_buffer(
    device: &ash::Device,
    command_pool: vk::CommandPool,
    queue: vk::Queue,
    src: vk::Buffer,
    dst: vk::Buffer,
    size: vk::DeviceSize,
) -> Result<(), RendererError> {
    let cmd = begin_single_time_commands(device, command_pool)?;
    let region = vk::BufferCopy::default().size(size);
    unsafe { device.cmd_copy_buffer(cmd, src, dst, &[region]) };
    end_single_time_commands(device, command_pool, queue, cmd)
}

fn choose_msaa_samples(props: &vk::PhysicalDeviceProperties) -> vk::SampleCountFlags {
    let counts =
        props.limits.framebuffer_color_sample_counts & props.limits.framebuffer_depth_sample_counts;
    if counts.contains(vk::SampleCountFlags::TYPE_4) {
        vk::SampleCountFlags::TYPE_4
    } else if counts.contains(vk::SampleCountFlags::TYPE_2) {
        vk::SampleCountFlags::TYPE_2
    } else {
        vk::SampleCountFlags::TYPE_1
    }
}

fn create_swapchain(
    surface_loader: &ash::khr::surface::Instance,
    swapchain_loader: &ash::khr::swapchain::Device,
    physical_device: vk::PhysicalDevice,
    surface: vk::SurfaceKHR,
    win_w: u32,
    win_h: u32,
    old_swapchain: vk::SwapchainKHR,
) -> Result<
    (
        vk::SwapchainKHR,
        vk::Format,
        vk::Extent2D,
        Vec<vk::Image>,
        bool,
        bool,
    ),
    RendererError,
> {
    let caps = unsafe {
        surface_loader.get_physical_device_surface_capabilities(physical_device, surface)?
    };
    let formats =
        unsafe { surface_loader.get_physical_device_surface_formats(physical_device, surface)? };
    if formats.is_empty() {
        return Err(RendererError::VulkanError(
            "surface reported zero supported Vulkan formats".to_string(),
        ));
    }
    let present_modes = unsafe {
        surface_loader.get_physical_device_surface_present_modes(physical_device, surface)?
    };
    let present_mode = if present_modes.contains(&vk::PresentModeKHR::MAILBOX) {
        vk::PresentModeKHR::MAILBOX
    } else if present_modes.contains(&vk::PresentModeKHR::FIFO_RELAXED) {
        vk::PresentModeKHR::FIFO_RELAXED
    } else {
        vk::PresentModeKHR::FIFO
    };
    let chosen_format = formats
        .iter()
        .copied()
        .find(|f| {
            f.format == vk::Format::B8G8R8A8_SRGB
                && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR
        })
        .or_else(|| {
            formats
                .iter()
                .copied()
                .find(|f| f.format == vk::Format::B8G8R8A8_UNORM)
        })
        .unwrap_or(formats[0]);

    let mut extent = if caps.current_extent.width != u32::MAX {
        caps.current_extent
    } else {
        vk::Extent2D {
            width: win_w.max(1).clamp(
                caps.min_image_extent.width.max(1),
                caps.max_image_extent.width.max(1),
            ),
            height: win_h.max(1).clamp(
                caps.min_image_extent.height.max(1),
                caps.max_image_extent.height.max(1),
            ),
        }
    };
    extent.width = extent.width.max(1);
    extent.height = extent.height.max(1);

    let composite_alpha = [
        vk::CompositeAlphaFlagsKHR::OPAQUE,
        vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
        vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED,
        vk::CompositeAlphaFlagsKHR::INHERIT,
    ]
    .into_iter()
    .find(|flag| caps.supported_composite_alpha.contains(*flag))
    .unwrap_or(vk::CompositeAlphaFlagsKHR::OPAQUE);

    let min_desired = if present_mode == vk::PresentModeKHR::MAILBOX {
        3
    } else {
        2
    };
    let mut image_count = (caps.min_image_count + 1).max(min_desired);
    if caps.max_image_count > 0 && image_count > caps.max_image_count {
        image_count = caps.max_image_count;
    }

    let transfer_src = caps
        .supported_usage_flags
        .contains(vk::ImageUsageFlags::TRANSFER_SRC);
    let transfer_dst = caps
        .supported_usage_flags
        .contains(vk::ImageUsageFlags::TRANSFER_DST);
    let mut image_usage = vk::ImageUsageFlags::COLOR_ATTACHMENT;
    if transfer_src {
        image_usage |= vk::ImageUsageFlags::TRANSFER_SRC;
    }
    if transfer_dst {
        image_usage |= vk::ImageUsageFlags::TRANSFER_DST;
    }

    let info = vk::SwapchainCreateInfoKHR::default()
        .surface(surface)
        .min_image_count(image_count)
        .image_format(chosen_format.format)
        .image_color_space(chosen_format.color_space)
        .image_extent(extent)
        .image_array_layers(1)
        .image_usage(image_usage)
        .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
        .pre_transform(caps.current_transform)
        .composite_alpha(composite_alpha)
        .present_mode(present_mode)
        .clipped(true)
        .old_swapchain(old_swapchain);

    let swapchain = unsafe { swapchain_loader.create_swapchain(&info, None)? };
    let images = unsafe { swapchain_loader.get_swapchain_images(swapchain)? };
    Ok((
        swapchain,
        chosen_format.format,
        extent,
        images,
        transfer_src,
        transfer_dst,
    ))
}

fn create_swapchain_image_views(
    device: &ash::Device,
    images: &[vk::Image],
    format: vk::Format,
) -> Result<Vec<vk::ImageView>, RendererError> {
    let mut views = Vec::with_capacity(images.len());
    for &image in images {
        let info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        views.push(unsafe { device.create_image_view(&info, None)? });
    }
    Ok(views)
}

/// Minimum number of visible meshes sharing a material before they are batched
/// into instanced draws (B-095).
pub const AUTO_BATCH_MIN_COUNT: usize = 8;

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
    fn select_mesh_lods(&mut self, camera: &Camera) -> usize {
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
    fn ensure_auto_instance_buffer(
        &mut self,
        frame: usize,
        count: usize,
    ) -> Result<*mut InstanceData, RendererError> {
        if count <= self.auto_instance_capacity {
            return Ok(self.auto_instance_buffers[frame].2 as *mut InstanceData);
        }
        unsafe {
            let (buf, mem, _ptr) = self.auto_instance_buffers[frame];
            if buf != vk::Buffer::null() {
                self.device.unmap_memory(mem);
                self.device.destroy_buffer(buf, None);
                self.device.free_memory(mem, None);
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
        self.auto_instance_capacity = capacity;
        Ok(self.auto_instance_buffers[frame].2 as *mut InstanceData)
    }

    fn destroy_hdr_target(&mut self) {
        unsafe {
            self.device.destroy_image_view(self.hdr_color_view, None);
            self.device.destroy_image(self.hdr_color_image, None);
            self.device.free_memory(self.hdr_color_memory, None);
        }
    }

    /// Copies the resolved HDR scene into the swapchain image and transitions
    /// the swapchain image from its tracked layout (`UNDEFINED` on first use,
    /// `PRESENT_SRC_KHR` after present) to `TRANSFER_DST_OPTIMAL` and back to
    /// `PRESENT_SRC_KHR` (B-101).
    fn blit_hdr_to_swapchain(&mut self, cmd: vk::CommandBuffer, image_index: u32) {
        if !self.hdr_target {
            return;
        }
        let idx = image_index as usize;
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
                .image(self.hdr_color_image)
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
                self.hdr_color_image,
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
                    .image(self.hdr_color_image)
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
}

/// Prefers `R16G16B16A16_SFLOAT` for the HDR lit target; `None` falls back to
/// rendering straight into the swapchain format.
fn pick_hdr_color_format(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
) -> Option<vk::Format> {
    let format = vk::Format::R16G16B16A16_SFLOAT;
    let props = unsafe { instance.get_physical_device_format_properties(physical_device, format) };
    let linear = props.linear_tiling_features;
    let optimal = props.optimal_tiling_features;
    let supported = (linear | optimal).contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT);
    if supported {
        Some(format)
    } else {
        None
    }
}

/// Handle to a baked reflection probe (B-087).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct ReflectionProbeId(usize);

impl ReflectionProbeId {
    #[must_use]
    pub fn index(&self) -> usize {
        self.0
    }
}

/// A reflection probe plus its baked cubemap.
struct ReflectionProbe {
    position: Vec3,
    radius: f32,
    baked: bool,
    cubemap: VulkanCubemap,
}

/// Face order matches Vulkan cubemap layers: +X, -X, +Y, -Y, +Z, -Z.
const PROBE_FACE_DIRS: [(Vec3, Vec3); 6] = [
    (Vec3::X, Vec3::NEG_Y),
    (Vec3::NEG_X, Vec3::NEG_Y),
    (Vec3::Y, Vec3::Z),
    (Vec3::NEG_Y, Vec3::NEG_Z),
    (Vec3::Z, Vec3::NEG_Y),
    (Vec3::NEG_Z, Vec3::NEG_Y),
];

/// Resolution of each baked probe cubemap face.
pub const PROBE_FACE_SIZE: u32 = 128;

/// Build a 90-degree camera for one cubemap face. The pitch clamp in
/// `Camera::look_at` prevents straight-up/down aims, so fields are set directly.
fn probe_face_camera(position: Vec3, forward: Vec3, up: Vec3) -> Camera {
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
    }
}

impl VulkanState {
    /// Renders the six cubemap faces for every registered probe into a shared
    /// 6-layer render target, then copies each face into the probe's cubemap.
    fn bake_probe_cubemaps(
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

        let cmd = begin_single_time_commands(&self.device, self.command_pool)?;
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
        unsafe {
            self.device.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.probe_pipeline,
            );
            self.device.cmd_set_viewport(cmd, 0, &[viewport]);
            self.device.cmd_set_scissor(cmd, 0, &[scissor]);
        }
        for probe_idx in 0..probe_count {
            let probe_pos = self.reflection_probes[probe_idx].position;
            for (face, (forward, up)) in PROBE_FACE_DIRS.iter().enumerate() {
                let face_camera = probe_face_camera(probe_pos, *forward, *up);
                // Frame uniforms: reuse the frame UBO scratch of the current frame slot.
                let light_pos = Vec3::new(30.0, 60.0, 20.0);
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
                    lights: [LightUniforms::default(); MAX_LIGHTS],
                    cascade_light_space: [Mat4::IDENTITY.to_cols_array_2d(); MAX_SHADOW_CASCADES],
                    cascade_splits: [0.0, 0.0, 0.0, 1.0],
                    probe_position: [0.0; 4],
                    local_shadows: [LocalShadowUniforms::default(); MAX_LIGHTS],
                };
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        bytemuck::bytes_of(&uniforms).as_ptr(),
                        self.frame_ubo_mapped[frame],
                        std::mem::size_of::<FrameUniforms>(),
                    );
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
                let face_range = vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 6,
                };
                let probe_image = self.reflection_probes[probe_idx].cubemap.image;
                let barriers = [
                    vk::ImageMemoryBarrier::default()
                        .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                        .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(self.probe_face_image)
                        .subresource_range(face_range)
                        .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                        .dst_access_mask(vk::AccessFlags::TRANSFER_READ),
                    vk::ImageMemoryBarrier::default()
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(probe_image)
                        .subresource_range(face_range)
                        .src_access_mask(vk::AccessFlags::SHADER_READ)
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
                            .subresource_range(face_range)
                            .src_access_mask(vk::AccessFlags::TRANSFER_READ)
                            .dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE),
                        vk::ImageMemoryBarrier::default()
                            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                            .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .image(probe_image)
                            .subresource_range(face_range)
                            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                            .dst_access_mask(vk::AccessFlags::SHADER_READ),
                    ];
                    self.device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::FRAGMENT_SHADER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &restore,
                    );
                }
            }
            self.reflection_probes[probe_idx].baked = true;
        }
        end_single_time_commands(&self.device, self.command_pool, self.graphics_queue, cmd)?;
        self.write_probe_descriptor();
        Ok(())
    }

    /// Draws every live mesh once with the probe pipeline (no culling: a probe
    /// sees the whole scene around it).
    fn record_probe_face(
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
                &[],
            );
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
    fn ensure_probe_resources(&mut self, shader: &Shader) -> Result<(), RendererError> {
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
        let (pipeline_layout, pipeline, _blend) = create_main_pipeline(
            &self.device,
            render_pass,
            self.descriptor_set_layout,
            self.reflection_descriptor_set_layout,
            self.forward_plus_set_layout,
            self.skin_descriptor_set_layout,
            vk::SampleCountFlags::TYPE_1,
            shader,
        )?;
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
    fn write_probe_descriptor(&self) {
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

    fn add_reflection_probe(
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
        self.reflection_probes.push(ReflectionProbe {
            position,
            radius: radius.max(0.0),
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

    fn remove_reflection_probe(&mut self, id: ReflectionProbeId) -> bool {
        if id.0 >= self.reflection_probes.len() {
            return false;
        }
        let probe = self.reflection_probes.remove(id.0);
        unsafe {
            self.device.destroy_image_view(probe.cubemap.view, None);
            self.device.destroy_image(probe.cubemap.image, None);
            self.device.free_memory(probe.cubemap.memory, None);
            self.device.destroy_sampler(probe.cubemap.sampler, None);
        }
        self.probe_uniform_dirty = true;
        self.write_probe_descriptor();
        true
    }
}

/// Allocates a CUBE_COMPATIBLE image in `SHADER_READ_ONLY_OPTIMAL`-ready
/// layout (`UNDEFINED` until the first bake copies into it).
fn create_empty_cubemap(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    device: &ash::Device,
    size: u32,
    format: vk::Format,
) -> Result<(vk::Image, vk::DeviceMemory, vk::ImageView), RendererError> {
    let image_info = vk::ImageCreateInfo::default()
        .flags(vk::ImageCreateFlags::CUBE_COMPATIBLE)
        .image_type(vk::ImageType::TYPE_2D)
        .extent(vk::Extent3D {
            width: size,
            height: size,
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(6)
        .format(format)
        .tiling(vk::ImageTiling::OPTIMAL)
        .initial_layout(vk::ImageLayout::UNDEFINED)
        .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED)
        .samples(vk::SampleCountFlags::TYPE_1)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    let image = unsafe { device.create_image(&image_info, None)? };
    let req = unsafe { device.get_image_memory_requirements(image) };
    let mem_type = find_memory_type(
        instance,
        physical_device,
        req.memory_type_bits,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    let alloc = vk::MemoryAllocateInfo::default()
        .allocation_size(req.size)
        .memory_type_index(mem_type);
    let memory = unsafe { device.allocate_memory(&alloc, None)? };
    unsafe { device.bind_image_memory(image, memory, 0)? };
    let view_info = vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(vk::ImageViewType::CUBE)
        .format(format)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 6,
        });
    let view = unsafe { device.create_image_view(&view_info, None)? };
    Ok((image, memory, view))
}

fn find_depth_format(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
) -> Result<vk::Format, RendererError> {
    for format in [
        vk::Format::D32_SFLOAT,
        vk::Format::D32_SFLOAT_S8_UINT,
        vk::Format::D24_UNORM_S8_UINT,
    ] {
        let props =
            unsafe { instance.get_physical_device_format_properties(physical_device, format) };
        if props
            .optimal_tiling_features
            .contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT)
        {
            return Ok(format);
        }
    }
    Err(RendererError::VulkanError(
        "no supported depth format found".to_string(),
    ))
}

#[allow(clippy::too_many_arguments)]
fn create_image_and_view(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    device: &ash::Device,
    extent: vk::Extent2D,
    format: vk::Format,
    samples: vk::SampleCountFlags,
    usage: vk::ImageUsageFlags,
    aspect_mask: vk::ImageAspectFlags,
) -> Result<(vk::Image, vk::DeviceMemory, vk::ImageView), RendererError> {
    let image_info = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .extent(vk::Extent3D {
            width: extent.width,
            height: extent.height,
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(1)
        .format(format)
        .tiling(vk::ImageTiling::OPTIMAL)
        .initial_layout(vk::ImageLayout::UNDEFINED)
        .usage(usage)
        .samples(samples)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    let image = unsafe { device.create_image(&image_info, None)? };
    let req = unsafe { device.get_image_memory_requirements(image) };
    let mem_type = find_memory_type(
        instance,
        physical_device,
        req.memory_type_bits,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    let alloc = vk::MemoryAllocateInfo::default()
        .allocation_size(req.size)
        .memory_type_index(mem_type);
    let memory = unsafe { device.allocate_memory(&alloc, None)? };
    unsafe { device.bind_image_memory(image, memory, 0)? };

    let view_info = vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(format)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        });
    let view = unsafe { device.create_image_view(&view_info, None)? };
    Ok((image, memory, view))
}

#[allow(clippy::too_many_arguments)]
fn create_depth_resources(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    device: &ash::Device,
    extent: vk::Extent2D,
    format: vk::Format,
    samples: vk::SampleCountFlags,
    usage: vk::ImageUsageFlags,
) -> Result<(vk::Image, vk::DeviceMemory, vk::ImageView), RendererError> {
    create_image_and_view(
        instance,
        physical_device,
        device,
        extent,
        format,
        samples,
        usage,
        vk::ImageAspectFlags::DEPTH,
    )
}

fn create_reflection_descriptor_set_layout(
    device: &ash::Device,
) -> Result<vk::DescriptorSetLayout, RendererError> {
    let bindings = [
        vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(1)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(2)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(3)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(4)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
    ];
    let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
    Ok(unsafe { device.create_descriptor_set_layout(&info, None)? })
}

/// Bindings for the tile light-cull compute set, matching
/// `shaders/vulkan_light_cull.comp`: binding 0 = FrameUniforms UBO,
/// binding 1 = tile light-list storage buffer.
fn create_skin_descriptor_set_layout(
    device: &ash::Device,
) -> Result<vk::DescriptorSetLayout, RendererError> {
    let bindings = [
        vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .stage_flags(vk::ShaderStageFlags::VERTEX),
        vk::DescriptorSetLayoutBinding::default()
            .binding(1)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .stage_flags(vk::ShaderStageFlags::VERTEX),
    ];
    let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
    Ok(unsafe { device.create_descriptor_set_layout(&info, None)? })
}

#[allow(clippy::type_complexity)]
fn create_skin_descriptor_resources(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    device: &ash::Device,
) -> Result<
    (
        vk::DescriptorSetLayout,
        vk::DescriptorPool,
        [vk::DescriptorSet; MAX_FRAMES_IN_FLIGHT],
        [(vk::Buffer, vk::DeviceMemory, *mut u8); MAX_FRAMES_IN_FLIGHT],
        [usize; MAX_FRAMES_IN_FLIGHT],
        [(vk::Buffer, vk::DeviceMemory, *mut u8); MAX_FRAMES_IN_FLIGHT],
        [usize; MAX_FRAMES_IN_FLIGHT],
    ),
    RendererError,
> {
    let layout = create_skin_descriptor_set_layout(device)?;
    let pool_sizes = [vk::DescriptorPoolSize::default()
        .ty(vk::DescriptorType::STORAGE_BUFFER)
        .descriptor_count((MAX_FRAMES_IN_FLIGHT * 2) as u32)];
    let pool_info = vk::DescriptorPoolCreateInfo::default()
        .max_sets(MAX_FRAMES_IN_FLIGHT as u32)
        .pool_sizes(&pool_sizes);
    let pool = unsafe { device.create_descriptor_pool(&pool_info, None)? };
    let layouts = [layout; MAX_FRAMES_IN_FLIGHT];
    let alloc = vk::DescriptorSetAllocateInfo::default()
        .descriptor_pool(pool)
        .set_layouts(&layouts);
    let sets_vec = unsafe { device.allocate_descriptor_sets(&alloc)? };
    let sets = [sets_vec[0], sets_vec[1]];

    let init_pal_cap = crate::common::MAX_SKIN_JOINTS;
    let init_pal_bytes = (init_pal_cap * std::mem::size_of::<[[f32; 4]; 4]>()) as vk::DeviceSize;
    let identity_palette = vec![Mat4::IDENTITY.to_cols_array_2d(); init_pal_cap];

    let init_inf_cap = 1usize;
    let init_inf_bytes = (init_inf_cap * std::mem::size_of::<GpuSkinInfluence>()) as vk::DeviceSize;
    let default_inf = [GpuSkinInfluence::default()];

    let mut palette_buffers = [(vk::Buffer::null(), vk::DeviceMemory::null(), std::ptr::null_mut()); MAX_FRAMES_IN_FLIGHT];
    let mut influence_buffers = [(vk::Buffer::null(), vk::DeviceMemory::null(), std::ptr::null_mut()); MAX_FRAMES_IN_FLIGHT];
    for i in 0..MAX_FRAMES_IN_FLIGHT {
        let (pbuf, pmem) = create_buffer(
            instance,
            physical_device,
            device,
            init_pal_bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        let pptr = unsafe { device.map_memory(pmem, 0, init_pal_bytes, vk::MemoryMapFlags::empty())? }
            as *mut u8;
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytemuck::cast_slice::<_, u8>(&identity_palette).as_ptr(),
                pptr,
                init_pal_bytes as usize,
            );
        }
        palette_buffers[i] = (pbuf, pmem, pptr);

        let (ibuf, imem) = create_buffer(
            instance,
            physical_device,
            device,
            init_inf_bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        let iptr = unsafe { device.map_memory(imem, 0, init_inf_bytes, vk::MemoryMapFlags::empty())? }
            as *mut u8;
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytemuck::cast_slice::<_, u8>(&default_inf).as_ptr(),
                iptr,
                init_inf_bytes as usize,
            );
        }
        influence_buffers[i] = (ibuf, imem, iptr);

        update_skin_descriptor_set(device, sets[i], pbuf, ibuf);
    }

    Ok((
        layout,
        pool,
        sets,
        palette_buffers,
        [init_pal_cap; MAX_FRAMES_IN_FLIGHT],
        influence_buffers,
        [init_inf_cap; MAX_FRAMES_IN_FLIGHT],
    ))
}

fn update_skin_descriptor_set(
    device: &ash::Device,
    set: vk::DescriptorSet,
    palette_buffer: vk::Buffer,
    influence_buffer: vk::Buffer,
) {
    let pal_info = [vk::DescriptorBufferInfo::default()
        .buffer(palette_buffer)
        .offset(0)
        .range(vk::WHOLE_SIZE)];
    let inf_info = [vk::DescriptorBufferInfo::default()
        .buffer(influence_buffer)
        .offset(0)
        .range(vk::WHOLE_SIZE)];
    let writes = [
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&pal_info),
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(1)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&inf_info),
    ];
    unsafe { device.update_descriptor_sets(&writes, &[]) };
}

impl VulkanState {
    #[inline]
    fn is_mesh_skinned(&self, mesh_idx: usize) -> bool {
        self.mesh_skin_influences
            .get(mesh_idx)
            .and_then(|o| o.as_ref())
            .is_some_and(|v| !v.is_empty())
    }

    #[inline]
    fn push_constants_for_mesh(
        &self,
        mesh_idx: usize,
        model: Mat4,
        base_normal_cols: [[f32; 4]; 3],
        material_diffuse: [f32; 4],
    ) -> PushConstants {
        let skin = self
            .skin_slot_ranges
            .get(mesh_idx)
            .and_then(|o| *o)
            .and_then(|(inf_offset, _inf_count)| {
                let skin_idx = self.mesh_skin_indices.get(mesh_idx).copied().unwrap_or(0);
                let palette = self.skin_palettes.get(skin_idx)?;
                if palette.is_empty() {
                    return None;
                }
                let palette_base = (skin_idx * crate::common::MAX_SKIN_JOINTS) as u32;
                let base_vertex = self.mesh_base_vertices.get(mesh_idx).copied().unwrap_or(0);
                let joint_count = palette.len().min(crate::common::MAX_SKIN_JOINTS) as u32;
                Some((palette_base, inf_offset, base_vertex, joint_count))
            });
        PushConstants {
            model: model.to_cols_array_2d(),
            normal_cols: encode_skin_push_cols(base_normal_cols, skin),
            material_diffuse,
        }
    }

    /// Upload the current frame's skeletal skinning palette SSBO and (when dirty)
    /// repacked per-vertex influence SSBO for `frame`. Old buffers are retired
    /// via `retired_buffers[frame]` so in-flight GPU work is never overwritten.
    fn sync_skin_buffers(&mut self, frame: usize) -> Result<(), RendererError> {
        let mut need_desc_update = false;

        if self.skin_influences_dirty[frame] {
            let mut packed_inf: Vec<GpuSkinInfluence> = Vec::new();
            let max_slots = self.mesh_skin_influences.len();
            if self.skin_slot_ranges.len() < max_slots {
                self.skin_slot_ranges.resize(max_slots, None);
            }
            for (slot_idx, slot) in self.mesh_skin_influences.iter().enumerate() {
                if let Some(infs) = slot.as_ref().filter(|v| !v.is_empty()) {
                    let offset = packed_inf.len() as u32;
                    let count = infs.len() as u32;
                    packed_inf.extend_from_slice(infs);
                    self.skin_slot_ranges[slot_idx] = Some((offset, count));
                } else {
                    self.skin_slot_ranges[slot_idx] = None;
                }
            }
            if packed_inf.is_empty() {
                packed_inf.push(GpuSkinInfluence::default());
            }
            if packed_inf.len() > self.skin_influence_caps[frame] {
                let new_cap = packed_inf.len().next_power_of_two().max(64);
                let new_bytes =
                    (new_cap * std::mem::size_of::<GpuSkinInfluence>()) as vk::DeviceSize;
                let (new_buf, new_mem) = create_buffer(
                    &self.instance,
                    self.physical_device,
                    &self.device,
                    new_bytes,
                    vk::BufferUsageFlags::STORAGE_BUFFER,
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                )?;
                let new_ptr = unsafe {
                    self.device
                        .map_memory(new_mem, 0, new_bytes, vk::MemoryMapFlags::empty())?
                } as *mut u8;
                let (old_buf, old_mem, old_ptr) = self.skin_influence_buffers[frame];
                if old_buf != vk::Buffer::null() {
                    if !old_ptr.is_null() {
                        unsafe { self.device.unmap_memory(old_mem) };
                    }
                    self.retired_buffers[frame].push(RetiredBuffer {
                        buffer: old_buf,
                        memory: old_mem,
                    });
                }
                self.skin_influence_buffers[frame] = (new_buf, new_mem, new_ptr);
                self.skin_influence_caps[frame] = new_cap;
                need_desc_update = true;
            }
            let bytes: &[u8] = bytemuck::cast_slice(&packed_inf);
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    self.skin_influence_buffers[frame].2,
                    bytes.len(),
                );
            }
            self.skin_influences_dirty[frame] = false;
        }

        // Upload active skin palettes every frame so animated joint updates are always fresh.
        if !self.skin_palettes.is_empty() || self.skin_palettes_dirty[frame] {
            let (packed_pal, _counts) = pack_skin_palettes(&self.skin_palettes);
            if packed_pal.len() > self.skin_palette_caps[frame] {
                let new_cap = packed_pal
                    .len()
                    .next_power_of_two()
                    .max(crate::common::MAX_SKIN_JOINTS);
                let new_bytes =
                    (new_cap * std::mem::size_of::<[[f32; 4]; 4]>()) as vk::DeviceSize;
                let (new_buf, new_mem) = create_buffer(
                    &self.instance,
                    self.physical_device,
                    &self.device,
                    new_bytes,
                    vk::BufferUsageFlags::STORAGE_BUFFER,
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                )?;
                let new_ptr = unsafe {
                    self.device
                        .map_memory(new_mem, 0, new_bytes, vk::MemoryMapFlags::empty())?
                } as *mut u8;
                let (old_buf, old_mem, old_ptr) = self.skin_palette_buffers[frame];
                if old_buf != vk::Buffer::null() {
                    if !old_ptr.is_null() {
                        unsafe { self.device.unmap_memory(old_mem) };
                    }
                    self.retired_buffers[frame].push(RetiredBuffer {
                        buffer: old_buf,
                        memory: old_mem,
                    });
                }
                self.skin_palette_buffers[frame] = (new_buf, new_mem, new_ptr);
                self.skin_palette_caps[frame] = new_cap;
                need_desc_update = true;
            }
            let bytes: &[u8] = bytemuck::cast_slice(&packed_pal);
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    self.skin_palette_buffers[frame].2,
                    bytes.len(),
                );
            }
            self.skin_palettes_dirty[frame] = false;
        }

        if need_desc_update {
            update_skin_descriptor_set(
                &self.device,
                self.skin_descriptor_sets[frame],
                self.skin_palette_buffers[frame].0,
                self.skin_influence_buffers[frame].0,
            );
        }
        Ok(())
    }
}

fn create_forward_plus_descriptor_layout(
    device: &ash::Device,
) -> Result<vk::DescriptorSetLayout, RendererError> {
    let bindings = [
        vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
            .stage_flags(vk::ShaderStageFlags::COMPUTE),
        vk::DescriptorSetLayoutBinding::default()
            .binding(1)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .stage_flags(vk::ShaderStageFlags::COMPUTE),
    ];
    let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
    Ok(unsafe { device.create_descriptor_set_layout(&info, None)? })
}

fn create_forward_plus_descriptor_sets(
    device: &ash::Device,
) -> Result<
    (
        vk::DescriptorSetLayout,
        vk::DescriptorPool,
        [vk::DescriptorSet; MAX_FRAMES_IN_FLIGHT],
    ),
    RendererError,
> {
    let layout = create_forward_plus_descriptor_layout(device)?;
    // Dedicated pool: the tile-list buffer is rebound per frame on resize.
    let pool_sizes = [
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::UNIFORM_BUFFER)
            .descriptor_count(MAX_FRAMES_IN_FLIGHT as u32),
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(MAX_FRAMES_IN_FLIGHT as u32),
    ];
    let pool_info = vk::DescriptorPoolCreateInfo::default()
        .max_sets(MAX_FRAMES_IN_FLIGHT as u32)
        .pool_sizes(&pool_sizes);
    let pool = unsafe { device.create_descriptor_pool(&pool_info, None)? };
    let layouts = [layout; MAX_FRAMES_IN_FLIGHT];
    let alloc = vk::DescriptorSetAllocateInfo::default()
        .descriptor_pool(pool)
        .set_layouts(&layouts);
    let sets = unsafe { device.allocate_descriptor_sets(&alloc)? };
    Ok((layout, pool, [sets[0], sets[1]]))
}

fn create_forward_plus_pipeline(
    device: &ash::Device,
    set_layout: vk::DescriptorSetLayout,
) -> Result<(vk::PipelineLayout, vk::Pipeline), RendererError> {
    let words: Vec<u32> = LIGHT_CULL_SPV
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let module = create_shader_module(device, &words)?;
    let entry = CString::new("main").unwrap();
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(&entry);
    let set_layouts = [set_layout];
    let layout_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);
    let layout = unsafe { device.create_pipeline_layout(&layout_info, None)? };
    let info = vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(layout);
    let pipeline = unsafe {
        device
            .create_compute_pipelines(vk::PipelineCache::null(), &[info], None)
            .map_err(|(_, e)| e)?[0]
    };
    unsafe { device.destroy_shader_module(module, None) };
    Ok((layout, pipeline))
}

// ---------------------------------------------------------------------------
// Bloom (threshold + downsample + separable Gaussian) and half-res SSAO (B-092)
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct BloomDownsamplePushConstants {
    params: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct BloomBlurPushConstants {
    step_and_unused: [f32; 4],
    weights0: [f32; 4],
    weights1: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct PostCompositePushConstants {
    params: [f32; 4],
    oit_params: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct SsaoUniforms {
    proj: [[f32; 4]; 4],
    inv_proj: [[f32; 4]; 4],
    params: [f32; 4],
    kernel: [[f32; 4]; SSAO_KERNEL_SIZE],
}

struct PostImage {
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    extent: vk::Extent2D,
}

struct PostProcessResources {
    bloom_config: BloomConfig,
    ssao_config: SsaoConfig,
    format: vk::Format,
    sampler: vk::Sampler,
    descriptor_pool: vk::DescriptorPool,

    bloom_down_set_layout: vk::DescriptorSetLayout,
    bloom_down_pipeline_layout: vk::PipelineLayout,
    bloom_down_pipeline: vk::Pipeline,
    bloom_down_sets: [vk::DescriptorSet; BLOOM_MIP_LEVELS],

    bloom_blur_pipeline_layout: vk::PipelineLayout,
    bloom_blur_pipeline: vk::Pipeline,
    bloom_blur_h_sets: [vk::DescriptorSet; BLOOM_MIP_LEVELS],
    bloom_blur_v_sets: [vk::DescriptorSet; BLOOM_MIP_LEVELS],

    ssao_set_layout: vk::DescriptorSetLayout,
    ssao_pipeline_layout: vk::PipelineLayout,
    ssao_pipeline: vk::Pipeline,
    ssao_sets: [vk::DescriptorSet; MAX_FRAMES_IN_FLIGHT],
    ssao_uniform_buffers: [(vk::Buffer, vk::DeviceMemory, *mut u8); MAX_FRAMES_IN_FLIGHT],
    ssao_kernel: [[f32; 4]; SSAO_KERNEL_SIZE],

    composite_set_layout: vk::DescriptorSetLayout,
    composite_pipeline_layout: vk::PipelineLayout,
    composite_pipeline: vk::Pipeline,
    composite_set: vk::DescriptorSet,

    bloom_mips: Vec<PostImage>,
    bloom_blur_temp: Vec<PostImage>,
    ssao_image: PostImage,
    scratch_image: PostImage,
    oit_accum: PostImage,
    oit_reveal: PostImage,
    oit_render_pass: vk::RenderPass,
    oit_framebuffer: vk::Framebuffer,
    oit_pipeline: vk::Pipeline,
    layouts_initialized: bool,
}

fn create_compute_pipeline_with_push(
    device: &ash::Device,
    spv_bytes: &[u8],
    set_layout: vk::DescriptorSetLayout,
    push_bytes: u32,
) -> Result<(vk::PipelineLayout, vk::Pipeline), RendererError> {
    let words: Vec<u32> = spv_bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let module = create_shader_module(device, &words)?;
    let entry = CString::new("main").unwrap();
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(&entry);
    let set_layouts = [set_layout];
    let push_ranges = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .offset(0)
        .size(push_bytes)];
    let mut layout_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);
    if push_bytes > 0 {
        layout_info = layout_info.push_constant_ranges(&push_ranges);
    }
    let layout = unsafe { device.create_pipeline_layout(&layout_info, None)? };
    let info = vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(layout);
    let pipeline = unsafe {
        device
            .create_compute_pipelines(vk::PipelineCache::null(), &[info], None)
            .map_err(|(_, e)| e)?[0]
    };
    unsafe { device.destroy_shader_module(module, None) };
    Ok((layout, pipeline))
}

fn create_post_image(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    device: &ash::Device,
    extent: vk::Extent2D,
    format: vk::Format,
) -> Result<PostImage, RendererError> {
    let safe_extent = vk::Extent2D {
        width: extent.width.max(1),
        height: extent.height.max(1),
    };
    let (image, memory, view) = create_image_and_view(
        instance,
        physical_device,
        device,
        safe_extent,
        format,
        vk::SampleCountFlags::TYPE_1,
        vk::ImageUsageFlags::STORAGE
            | vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::TRANSFER_SRC,
        vk::ImageAspectFlags::COLOR,
    )?;
    Ok(PostImage {
        image,
        memory,
        view,
        extent: safe_extent,
    })
}

fn destroy_post_image(device: &ash::Device, img: &PostImage) {
    unsafe {
        device.destroy_image_view(img.view, None);
        device.destroy_image(img.image, None);
        device.free_memory(img.memory, None);
    }
}

fn image_barrier(
    image: vk::Image,
    aspect: vk::ImageAspectFlags,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
    src_access: vk::AccessFlags,
    dst_access: vk::AccessFlags,
) -> vk::ImageMemoryBarrier<'static> {
    vk::ImageMemoryBarrier::default()
        .old_layout(old_layout)
        .new_layout(new_layout)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: aspect,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        })
        .src_access_mask(src_access)
        .dst_access_mask(dst_access)
}

impl PostProcessResources {
    #[allow(clippy::too_many_arguments)]
    fn create(
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        device: &ash::Device,
        extent: vk::Extent2D,
        format: vk::Format,
        depth_format: vk::Format,
        hdr_color_view: vk::ImageView,
        depth_src_view: vk::ImageView,
        lit_pipeline_layout: vk::PipelineLayout,
        vert_spv_words: &[u32],
    ) -> Result<Self, RendererError> {
        let props =
            unsafe { instance.get_physical_device_format_properties(physical_device, format) };
        let storage_ok = props
            .optimal_tiling_features
            .contains(vk::FormatFeatureFlags::STORAGE_IMAGE | vk::FormatFeatureFlags::SAMPLED_IMAGE);
        if !storage_ok {
            return Err(RendererError::VulkanError(format!(
                "HDR format {format:?} lacks STORAGE_IMAGE support for post-processing"
            )));
        }

        let bloom_config = BloomConfig::default();
        let ssao_config = SsaoConfig::default();

        let sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
            .max_lod(0.0);
        let sampler = unsafe { device.create_sampler(&sampler_info, None)? };

        let bloom_bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_count(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_count(1)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        let bloom_down_set_layout = unsafe {
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bloom_bindings),
                None,
            )?
        };
        let (bloom_down_pipeline_layout, bloom_down_pipeline) = create_compute_pipeline_with_push(
            device,
            BLOOM_DOWNSAMPLE_SPV,
            bloom_down_set_layout,
            std::mem::size_of::<BloomDownsamplePushConstants>() as u32,
        )?;
        let (bloom_blur_pipeline_layout, bloom_blur_pipeline) = create_compute_pipeline_with_push(
            device,
            BLOOM_BLUR_SPV,
            bloom_down_set_layout,
            std::mem::size_of::<BloomBlurPushConstants>() as u32,
        )?;

        let ssao_bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_count(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_count(1)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_count(1)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        let ssao_set_layout = unsafe {
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&ssao_bindings),
                None,
            )?
        };
        let (ssao_pipeline_layout, ssao_pipeline) =
            create_compute_pipeline_with_push(device, SSAO_SPV, ssao_set_layout, 0)?;

        let composite_bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_count(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_count(BLOOM_MIP_LEVELS as u32)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_count(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(3)
                .descriptor_count(1)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(4)
                .descriptor_count(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(5)
                .descriptor_count(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        let composite_set_layout = unsafe {
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&composite_bindings),
                None,
            )?
        };
        let (composite_pipeline_layout, composite_pipeline) = create_compute_pipeline_with_push(
            device,
            POST_COMPOSITE_SPV,
            composite_set_layout,
            std::mem::size_of::<PostCompositePushConstants>() as u32,
        )?;

        let total_sets = (BLOOM_MIP_LEVELS * 3 + MAX_FRAMES_IN_FLIGHT + 1) as u32;
        let pool_sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(
                    (BLOOM_MIP_LEVELS * 3 + MAX_FRAMES_IN_FLIGHT + BLOOM_MIP_LEVELS + 4) as u32,
                ),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(total_sets),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(MAX_FRAMES_IN_FLIGHT as u32),
        ];
        let descriptor_pool = unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(total_sets)
                    .pool_sizes(&pool_sizes),
                None,
            )?
        };

        let mut set_layouts = Vec::with_capacity(total_sets as usize);
        set_layouts.extend(std::iter::repeat_n(bloom_down_set_layout, BLOOM_MIP_LEVELS * 3));
        set_layouts.extend(std::iter::repeat_n(ssao_set_layout, MAX_FRAMES_IN_FLIGHT));
        set_layouts.push(composite_set_layout);
        let allocated = unsafe {
            device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(descriptor_pool)
                    .set_layouts(&set_layouts),
            )?
        };
        let bloom_down_sets: [vk::DescriptorSet; BLOOM_MIP_LEVELS] =
            allocated[0..BLOOM_MIP_LEVELS].try_into().unwrap();
        let bloom_blur_h_sets: [vk::DescriptorSet; BLOOM_MIP_LEVELS] =
            allocated[BLOOM_MIP_LEVELS..BLOOM_MIP_LEVELS * 2]
                .try_into()
                .unwrap();
        let bloom_blur_v_sets: [vk::DescriptorSet; BLOOM_MIP_LEVELS] =
            allocated[BLOOM_MIP_LEVELS * 2..BLOOM_MIP_LEVELS * 3]
                .try_into()
                .unwrap();
        let ssao_base = BLOOM_MIP_LEVELS * 3;
        let ssao_sets: [vk::DescriptorSet; MAX_FRAMES_IN_FLIGHT] =
            allocated[ssao_base..ssao_base + MAX_FRAMES_IN_FLIGHT]
                .try_into()
                .unwrap();
        let composite_set = allocated[ssao_base + MAX_FRAMES_IN_FLIGHT];

        let mut ssao_uniform_buffers = [
            (vk::Buffer::null(), vk::DeviceMemory::null(), std::ptr::null_mut()),
            (vk::Buffer::null(), vk::DeviceMemory::null(), std::ptr::null_mut()),
        ];
        let ubo_size = std::mem::size_of::<SsaoUniforms>() as vk::DeviceSize;
        for slot in &mut ssao_uniform_buffers {
            let buffer = unsafe {
                device.create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(ubo_size)
                        .usage(vk::BufferUsageFlags::UNIFORM_BUFFER)
                        .sharing_mode(vk::SharingMode::EXCLUSIVE),
                    None,
                )?
            };
            let req = unsafe { device.get_buffer_memory_requirements(buffer) };
            let mem_type = find_memory_type(
                instance,
                physical_device,
                req.memory_type_bits,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )?;
            let memory = unsafe {
                device.allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(req.size)
                        .memory_type_index(mem_type),
                    None,
                )?
            };
            let ptr = unsafe {
                device.bind_buffer_memory(buffer, memory, 0)?;
                device.map_memory(memory, 0, ubo_size, vk::MemoryMapFlags::empty())? as *mut u8
            };
            *slot = (buffer, memory, ptr);
        }

        let kernel_vec = ssao_hemisphere_kernel(SSAO_KERNEL_SIZE);
        let mut ssao_kernel = [[0.0f32; 4]; SSAO_KERNEL_SIZE];
        for (dst, src) in ssao_kernel.iter_mut().zip(kernel_vec.iter()) {
            *dst = [src[0], src[1], src[2], 0.0];
        }

        let (bloom_mips, bloom_blur_temp, ssao_image, scratch_image) =
            Self::alloc_targets(instance, physical_device, device, extent, format)?;
        let (oit_accum, oit_reveal) =
            Self::alloc_oit_targets(instance, physical_device, device, extent)?;
        let oit_render_pass = create_oit_render_pass(device, depth_format)?;
        let oit_framebuffer = create_oit_framebuffer(
            device,
            oit_render_pass,
            oit_accum.view,
            oit_reveal.view,
            depth_src_view,
            extent,
        )?;
        let oit_pipeline =
            create_oit_pipeline(device, oit_render_pass, lit_pipeline_layout, vert_spv_words)?;

        let res = Self {
            bloom_config,
            ssao_config,
            format,
            sampler,
            descriptor_pool,
            bloom_down_set_layout,
            bloom_down_pipeline_layout,
            bloom_down_pipeline,
            bloom_down_sets,
            bloom_blur_pipeline_layout,
            bloom_blur_pipeline,
            bloom_blur_h_sets,
            bloom_blur_v_sets,
            ssao_set_layout,
            ssao_pipeline_layout,
            ssao_pipeline,
            ssao_sets,
            ssao_uniform_buffers,
            ssao_kernel,
            composite_set_layout,
            composite_pipeline_layout,
            composite_pipeline,
            composite_set,
            bloom_mips,
            bloom_blur_temp,
            ssao_image,
            scratch_image,
            oit_accum,
            oit_reveal,
            oit_render_pass,
            oit_framebuffer,
            oit_pipeline,
            layouts_initialized: false,
        };
        res.write_descriptors(device, hdr_color_view, depth_src_view);
        Ok(res)
    }

    fn alloc_oit_targets(
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        device: &ash::Device,
        extent: vk::Extent2D,
    ) -> Result<(PostImage, PostImage), RendererError> {
        let safe_extent = vk::Extent2D {
            width: extent.width.max(1),
            height: extent.height.max(1),
        };
        let usage = vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED;
        let (acc_img, acc_mem, acc_view) = create_image_and_view(
            instance,
            physical_device,
            device,
            safe_extent,
            vk::Format::R16G16B16A16_SFLOAT,
            vk::SampleCountFlags::TYPE_1,
            usage,
            vk::ImageAspectFlags::COLOR,
        )?;
        let (rev_img, rev_mem, rev_view) = create_image_and_view(
            instance,
            physical_device,
            device,
            safe_extent,
            vk::Format::R16_SFLOAT,
            vk::SampleCountFlags::TYPE_1,
            usage,
            vk::ImageAspectFlags::COLOR,
        )?;
        Ok((
            PostImage {
                image: acc_img,
                memory: acc_mem,
                view: acc_view,
                extent: safe_extent,
            },
            PostImage {
                image: rev_img,
                memory: rev_mem,
                view: rev_view,
                extent: safe_extent,
            },
        ))
    }

    fn alloc_targets(
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        device: &ash::Device,
        extent: vk::Extent2D,
        format: vk::Format,
    ) -> Result<(Vec<PostImage>, Vec<PostImage>, PostImage, PostImage), RendererError> {
        let chain = bloom_mip_chain(extent.width, extent.height, BLOOM_MIP_LEVELS);
        let mut bloom_mips = Vec::with_capacity(chain.len());
        let mut bloom_blur_temp = Vec::with_capacity(chain.len());
        for (w, h) in chain {
            let e = vk::Extent2D {
                width: w,
                height: h,
            };
            bloom_mips.push(create_post_image(instance, physical_device, device, e, format)?);
            bloom_blur_temp.push(create_post_image(
                instance,
                physical_device,
                device,
                e,
                format,
            )?);
        }
        let (sw, sh) = ssao_extent(extent.width, extent.height);
        let ssao_image = create_post_image(
            instance,
            physical_device,
            device,
            vk::Extent2D {
                width: sw,
                height: sh,
            },
            format,
        )?;
        let scratch_image = create_post_image(instance, physical_device, device, extent, format)?;
        Ok((bloom_mips, bloom_blur_temp, ssao_image, scratch_image))
    }

    fn write_descriptors(
        &self,
        device: &ash::Device,
        hdr_color_view: vk::ImageView,
        depth_src_view: vk::ImageView,
    ) {
        for i in 0..BLOOM_MIP_LEVELS {
            let down_src_view = if i == 0 {
                hdr_color_view
            } else {
                self.bloom_mips[i - 1].view
            };
            let down_src_info = [vk::DescriptorImageInfo::default()
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .image_view(down_src_view)
                .sampler(self.sampler)];
            let down_dst_info = [vk::DescriptorImageInfo::default()
                .image_layout(vk::ImageLayout::GENERAL)
                .image_view(self.bloom_mips[i].view)];
            let h_src_info = [vk::DescriptorImageInfo::default()
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .image_view(self.bloom_mips[i].view)
                .sampler(self.sampler)];
            let h_dst_info = [vk::DescriptorImageInfo::default()
                .image_layout(vk::ImageLayout::GENERAL)
                .image_view(self.bloom_blur_temp[i].view)];
            let v_src_info = [vk::DescriptorImageInfo::default()
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .image_view(self.bloom_blur_temp[i].view)
                .sampler(self.sampler)];
            let v_dst_info = [vk::DescriptorImageInfo::default()
                .image_layout(vk::ImageLayout::GENERAL)
                .image_view(self.bloom_mips[i].view)];
            let writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(self.bloom_down_sets[i])
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&down_src_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(self.bloom_down_sets[i])
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(&down_dst_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(self.bloom_blur_h_sets[i])
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&h_src_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(self.bloom_blur_h_sets[i])
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(&h_dst_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(self.bloom_blur_v_sets[i])
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&v_src_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(self.bloom_blur_v_sets[i])
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(&v_dst_info),
            ];
            unsafe { device.update_descriptor_sets(&writes, &[]) };
        }

        let depth_info = [vk::DescriptorImageInfo::default()
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .image_view(depth_src_view)
            .sampler(self.sampler)];
        let ssao_dst_info = [vk::DescriptorImageInfo::default()
            .image_layout(vk::ImageLayout::GENERAL)
            .image_view(self.ssao_image.view)];
        for frame in 0..MAX_FRAMES_IN_FLIGHT {
            let ubo_info = [vk::DescriptorBufferInfo::default()
                .buffer(self.ssao_uniform_buffers[frame].0)
                .offset(0)
                .range(std::mem::size_of::<SsaoUniforms>() as vk::DeviceSize)];
            let writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(self.ssao_sets[frame])
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&depth_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(self.ssao_sets[frame])
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(&ssao_dst_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(self.ssao_sets[frame])
                    .dst_binding(2)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .buffer_info(&ubo_info),
            ];
            unsafe { device.update_descriptor_sets(&writes, &[]) };
        }

        let hdr_info = [vk::DescriptorImageInfo::default()
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .image_view(hdr_color_view)
            .sampler(self.sampler)];
        let bloom_infos: Vec<vk::DescriptorImageInfo> = self
            .bloom_mips
            .iter()
            .map(|mip| {
                vk::DescriptorImageInfo::default()
                    .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    .image_view(mip.view)
                    .sampler(self.sampler)
            })
            .collect();
        let ssao_read_info = [vk::DescriptorImageInfo::default()
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .image_view(self.ssao_image.view)
            .sampler(self.sampler)];
        let scratch_dst_info = [vk::DescriptorImageInfo::default()
            .image_layout(vk::ImageLayout::GENERAL)
            .image_view(self.scratch_image.view)];
        let oit_accum_info = [vk::DescriptorImageInfo::default()
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .image_view(self.oit_accum.view)
            .sampler(self.sampler)];
        let oit_reveal_info = [vk::DescriptorImageInfo::default()
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .image_view(self.oit_reveal.view)
            .sampler(self.sampler)];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(self.composite_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&hdr_info),
            vk::WriteDescriptorSet::default()
                .dst_set(self.composite_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&bloom_infos),
            vk::WriteDescriptorSet::default()
                .dst_set(self.composite_set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&ssao_read_info),
            vk::WriteDescriptorSet::default()
                .dst_set(self.composite_set)
                .dst_binding(3)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&scratch_dst_info),
            vk::WriteDescriptorSet::default()
                .dst_set(self.composite_set)
                .dst_binding(4)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&oit_accum_info),
            vk::WriteDescriptorSet::default()
                .dst_set(self.composite_set)
                .dst_binding(5)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&oit_reveal_info),
        ];
        unsafe { device.update_descriptor_sets(&writes, &[]) };
    }

    #[allow(clippy::too_many_arguments)]
    fn rebuild(
        &mut self,
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        device: &ash::Device,
        extent: vk::Extent2D,
        format: vk::Format,
        hdr_color_view: vk::ImageView,
        depth_src_view: vk::ImageView,
    ) -> Result<(), RendererError> {
        for img in self.bloom_mips.drain(..) {
            destroy_post_image(device, &img);
        }
        for img in self.bloom_blur_temp.drain(..) {
            destroy_post_image(device, &img);
        }
        destroy_post_image(device, &self.ssao_image);
        destroy_post_image(device, &self.scratch_image);
        unsafe { device.destroy_framebuffer(self.oit_framebuffer, None) };
        destroy_post_image(device, &self.oit_accum);
        destroy_post_image(device, &self.oit_reveal);
        let (bloom_mips, bloom_blur_temp, ssao_image, scratch_image) =
            Self::alloc_targets(instance, physical_device, device, extent, format)?;
        let (oit_accum, oit_reveal) =
            Self::alloc_oit_targets(instance, physical_device, device, extent)?;
        let oit_framebuffer = create_oit_framebuffer(
            device,
            self.oit_render_pass,
            oit_accum.view,
            oit_reveal.view,
            depth_src_view,
            extent,
        )?;
        self.format = format;
        self.bloom_mips = bloom_mips;
        self.bloom_blur_temp = bloom_blur_temp;
        self.ssao_image = ssao_image;
        self.scratch_image = scratch_image;
        self.oit_accum = oit_accum;
        self.oit_reveal = oit_reveal;
        self.oit_framebuffer = oit_framebuffer;
        self.layouts_initialized = false;
        self.write_descriptors(device, hdr_color_view, depth_src_view);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn record(
        &mut self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        frame: usize,
        hdr_color_image: vk::Image,
        hdr_layout: vk::ImageLayout,
        depth_src_image: vk::Image,
        extent: vk::Extent2D,
        camera: &Camera,
        bloom_active: bool,
        ssao_active: bool,
        oit_active: bool,
    ) {
        let active_mips = self.bloom_config.mip_levels.clamp(1, BLOOM_MIP_LEVELS);
        let init_needed = !self.layouts_initialized;

        // Transition HDR color target into shader-read for bloom/composite.
        let hdr_to_read = [image_barrier(
            hdr_color_image,
            vk::ImageAspectFlags::COLOR,
            hdr_layout,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
            vk::AccessFlags::SHADER_READ,
        )];
        unsafe {
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &hdr_to_read,
            );
        }

        // First-use initialization so every descriptor bound by composite sits in a valid layout.
        if init_needed {
            let mut init_barriers = Vec::with_capacity(self.bloom_mips.len() * 2 + 1);
            for mip in &self.bloom_mips {
                init_barriers.push(image_barrier(
                    mip.image,
                    vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::AccessFlags::empty(),
                    vk::AccessFlags::SHADER_READ,
                ));
            }
            for tmp in &self.bloom_blur_temp {
                init_barriers.push(image_barrier(
                    tmp.image,
                    vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::AccessFlags::empty(),
                    vk::AccessFlags::SHADER_READ,
                ));
            }
            init_barriers.push(image_barrier(
                self.ssao_image.image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::AccessFlags::empty(),
                vk::AccessFlags::SHADER_READ,
            ));
            if !oit_active {
                init_barriers.push(image_barrier(
                    self.oit_accum.image,
                    vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::AccessFlags::empty(),
                    vk::AccessFlags::SHADER_READ,
                ));
                init_barriers.push(image_barrier(
                    self.oit_reveal.image,
                    vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::AccessFlags::empty(),
                    vk::AccessFlags::SHADER_READ,
                ));
            }
            unsafe {
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &init_barriers,
                );
            }
            self.layouts_initialized = true;
        }

        // Half-resolution depth-based SSAO pass.
        if ssao_active {
            let proj = vulkan_clip_matrix() * Mat4::from_cols_array_2d(&camera.projection_matrix);
            let inv_proj = proj.inverse();
            let ubo = SsaoUniforms {
                proj: proj.to_cols_array_2d(),
                inv_proj: inv_proj.to_cols_array_2d(),
                params: [
                    self.ssao_config.radius,
                    self.ssao_config.bias,
                    self.ssao_config.intensity,
                    self.ssao_config.power,
                ],
                kernel: self.ssao_kernel,
            };
            unsafe {
                std::ptr::copy_nonoverlapping(
                    (&ubo as *const SsaoUniforms).cast::<u8>(),
                    self.ssao_uniform_buffers[frame].2,
                    std::mem::size_of::<SsaoUniforms>(),
                );
            }
            let begin_barriers = [
                image_barrier(
                    depth_src_image,
                    vk::ImageAspectFlags::DEPTH,
                    vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                    vk::AccessFlags::SHADER_READ,
                ),
                image_barrier(
                    self.ssao_image.image,
                    vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::GENERAL,
                    vk::AccessFlags::empty(),
                    vk::AccessFlags::SHADER_WRITE,
                ),
            ];
            unsafe {
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &begin_barriers,
                );
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.ssao_pipeline);
                device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.ssao_pipeline_layout,
                    0,
                    &[self.ssao_sets[frame]],
                    &[],
                );
                device.cmd_dispatch(
                    cmd,
                    self.ssao_image.extent.width.div_ceil(8),
                    self.ssao_image.extent.height.div_ceil(8),
                    1,
                );
                let end_barriers = [
                    image_barrier(
                        self.ssao_image.image,
                        vk::ImageAspectFlags::COLOR,
                        vk::ImageLayout::GENERAL,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        vk::AccessFlags::SHADER_WRITE,
                        vk::AccessFlags::SHADER_READ,
                    ),
                    image_barrier(
                        depth_src_image,
                        vk::ImageAspectFlags::DEPTH,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                        vk::AccessFlags::SHADER_READ,
                        vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                    ),
                ];
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER
                        | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &end_barriers,
                );
            }
        }

        // Bloom threshold + downsample chain + separable 9-tap Gaussian blur.
        if bloom_active {
            let w = gaussian_kernel_5_weights(self.bloom_config.blur_sigma);
            for i in 0..active_mips {
                let mip_ext = self.bloom_mips[i].extent;
                let gx = mip_ext.width.div_ceil(8);
                let gy = mip_ext.height.div_ceil(8);
                let down_pc = BloomDownsamplePushConstants {
                    params: [
                        self.bloom_config.threshold,
                        self.bloom_config.knee,
                        if i == 0 { 1.0 } else { 0.0 },
                        0.0,
                    ],
                };
                unsafe {
                    let to_general = [image_barrier(
                        self.bloom_mips[i].image,
                        vk::ImageAspectFlags::COLOR,
                        vk::ImageLayout::UNDEFINED,
                        vk::ImageLayout::GENERAL,
                        vk::AccessFlags::empty(),
                        vk::AccessFlags::SHADER_WRITE,
                    )];
                    device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &to_general,
                    );
                    device.cmd_bind_pipeline(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.bloom_down_pipeline,
                    );
                    device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.bloom_down_pipeline_layout,
                        0,
                        &[self.bloom_down_sets[i]],
                        &[],
                    );
                    device.cmd_push_constants(
                        cmd,
                        self.bloom_down_pipeline_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::bytes_of(&down_pc),
                    );
                    device.cmd_dispatch(cmd, gx, gy, 1);

                    // Downsample output is read by both the next mip and the horizontal blur.
                    let to_read = [image_barrier(
                        self.bloom_mips[i].image,
                        vk::ImageAspectFlags::COLOR,
                        vk::ImageLayout::GENERAL,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        vk::AccessFlags::SHADER_WRITE,
                        vk::AccessFlags::SHADER_READ,
                    )];
                    device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &to_read,
                    );
                }
            }

            for i in 0..active_mips {
                let mip_ext = self.bloom_mips[i].extent;
                let gx = mip_ext.width.div_ceil(8);
                let gy = mip_ext.height.div_ceil(8);
                let h_pc = BloomBlurPushConstants {
                    step_and_unused: [1.0 / mip_ext.width.max(1) as f32, 0.0, 0.0, 0.0],
                    weights0: [w[0], w[1], w[2], w[3]],
                    weights1: [w[4], 0.0, 0.0, 0.0],
                };
                let v_pc = BloomBlurPushConstants {
                    step_and_unused: [0.0, 1.0 / mip_ext.height.max(1) as f32, 0.0, 0.0],
                    weights0: [w[0], w[1], w[2], w[3]],
                    weights1: [w[4], 0.0, 0.0, 0.0],
                };
                unsafe {
                    let h_begin = [image_barrier(
                        self.bloom_blur_temp[i].image,
                        vk::ImageAspectFlags::COLOR,
                        vk::ImageLayout::UNDEFINED,
                        vk::ImageLayout::GENERAL,
                        vk::AccessFlags::empty(),
                        vk::AccessFlags::SHADER_WRITE,
                    )];
                    device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &h_begin,
                    );
                    device.cmd_bind_pipeline(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.bloom_blur_pipeline,
                    );
                    device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.bloom_blur_pipeline_layout,
                        0,
                        &[self.bloom_blur_h_sets[i]],
                        &[],
                    );
                    device.cmd_push_constants(
                        cmd,
                        self.bloom_blur_pipeline_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::bytes_of(&h_pc),
                    );
                    device.cmd_dispatch(cmd, gx, gy, 1);

                    let v_begin = [
                        image_barrier(
                            self.bloom_blur_temp[i].image,
                            vk::ImageAspectFlags::COLOR,
                            vk::ImageLayout::GENERAL,
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                            vk::AccessFlags::SHADER_WRITE,
                            vk::AccessFlags::SHADER_READ,
                        ),
                        image_barrier(
                            self.bloom_mips[i].image,
                            vk::ImageAspectFlags::COLOR,
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                            vk::ImageLayout::GENERAL,
                            vk::AccessFlags::SHADER_READ,
                            vk::AccessFlags::SHADER_WRITE,
                        ),
                    ];
                    device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &v_begin,
                    );
                    device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.bloom_blur_pipeline_layout,
                        0,
                        &[self.bloom_blur_v_sets[i]],
                        &[],
                    );
                    device.cmd_push_constants(
                        cmd,
                        self.bloom_blur_pipeline_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::bytes_of(&v_pc),
                    );
                    device.cmd_dispatch(cmd, gx, gy, 1);

                    let v_end = [image_barrier(
                        self.bloom_mips[i].image,
                        vk::ImageAspectFlags::COLOR,
                        vk::ImageLayout::GENERAL,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        vk::AccessFlags::SHADER_WRITE,
                        vk::AccessFlags::SHADER_READ,
                    )];
                    device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &v_end,
                    );
                }
            }
        }

        // Composite onto scratch, copy back to HDR color target, and restore layout.
        let comp_pc = PostCompositePushConstants {
            params: [
                self.bloom_config.intensity,
                active_mips as f32,
                if bloom_active { 1.0 } else { 0.0 },
                if ssao_active { 1.0 } else { 0.0 },
            ],
            oit_params: [if oit_active { 1.0 } else { 0.0 }, 0.0, 0.0, 0.0],
        };
        unsafe {
            let scratch_begin = [image_barrier(
                self.scratch_image.image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::GENERAL,
                vk::AccessFlags::empty(),
                vk::AccessFlags::SHADER_WRITE,
            )];
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &scratch_begin,
            );
            device.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.composite_pipeline,
            );
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.composite_pipeline_layout,
                0,
                &[self.composite_set],
                &[],
            );
            device.cmd_push_constants(
                cmd,
                self.composite_pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&comp_pc),
            );
            device.cmd_dispatch(
                cmd,
                extent.width.div_ceil(8),
                extent.height.div_ceil(8),
                1,
            );

            let copy_begin = [
                image_barrier(
                    self.scratch_image.image,
                    vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::GENERAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::AccessFlags::SHADER_WRITE,
                    vk::AccessFlags::TRANSFER_READ,
                ),
                image_barrier(
                    hdr_color_image,
                    vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::AccessFlags::SHADER_READ,
                    vk::AccessFlags::TRANSFER_WRITE,
                ),
            ];
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &copy_begin,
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
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .extent(vk::Extent3D {
                    width: extent.width,
                    height: extent.height,
                    depth: 1,
                })];
            device.cmd_copy_image(
                cmd,
                self.scratch_image.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                hdr_color_image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &copy,
            );
            let restore = [image_barrier(
                hdr_color_image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                hdr_layout,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
            )];
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &restore,
            );
        }
    }

    fn destroy(&mut self, device: &ash::Device) {
        for img in self.bloom_mips.drain(..) {
            destroy_post_image(device, &img);
        }
        for img in self.bloom_blur_temp.drain(..) {
            destroy_post_image(device, &img);
        }
        destroy_post_image(device, &self.ssao_image);
        destroy_post_image(device, &self.scratch_image);
        unsafe {
            device.destroy_pipeline(self.oit_pipeline, None);
            device.destroy_framebuffer(self.oit_framebuffer, None);
            device.destroy_render_pass(self.oit_render_pass, None);
        }
        destroy_post_image(device, &self.oit_accum);
        destroy_post_image(device, &self.oit_reveal);
        for (buf, mem, ptr) in self.ssao_uniform_buffers {
            if buf != vk::Buffer::null() {
                unsafe {
                    if !ptr.is_null() {
                        device.unmap_memory(mem);
                    }
                    device.destroy_buffer(buf, None);
                    device.free_memory(mem, None);
                }
            }
        }
        unsafe {
            device.destroy_descriptor_pool(self.descriptor_pool, None);
            device.destroy_pipeline(self.composite_pipeline, None);
            device.destroy_pipeline_layout(self.composite_pipeline_layout, None);
            device.destroy_descriptor_set_layout(self.composite_set_layout, None);
            device.destroy_pipeline(self.ssao_pipeline, None);
            device.destroy_pipeline_layout(self.ssao_pipeline_layout, None);
            device.destroy_descriptor_set_layout(self.ssao_set_layout, None);
            device.destroy_pipeline(self.bloom_blur_pipeline, None);
            device.destroy_pipeline_layout(self.bloom_blur_pipeline_layout, None);
            device.destroy_pipeline(self.bloom_down_pipeline, None);
            device.destroy_pipeline_layout(self.bloom_down_pipeline_layout, None);
            device.destroy_descriptor_set_layout(self.bloom_down_set_layout, None);
            device.destroy_sampler(self.sampler, None);
        }
    }
}

fn create_oit_render_pass(
    device: &ash::Device,
    depth_format: vk::Format,
) -> Result<vk::RenderPass, RendererError> {
    let attachments = [
        vk::AttachmentDescription::default()
            .format(vk::Format::R16G16B16A16_SFLOAT)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
            .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .final_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
        vk::AttachmentDescription::default()
            .format(vk::Format::R16_SFLOAT)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
            .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .final_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
        vk::AttachmentDescription::default()
            .format(depth_format)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE)
            .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
            .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
            .initial_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
            .final_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
    ];
    let color_refs = [
        vk::AttachmentReference {
            attachment: 0,
            layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        },
        vk::AttachmentReference {
            attachment: 1,
            layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        },
    ];
    let depth_ref = vk::AttachmentReference {
        attachment: 2,
        layout: vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
    };
    let subpass = [vk::SubpassDescription::default()
        .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
        .color_attachments(&color_refs)
        .depth_stencil_attachment(&depth_ref)];
    let deps = [
        vk::SubpassDependency::default()
            .src_subpass(vk::SUBPASS_EXTERNAL)
            .dst_subpass(0)
            .src_stage_mask(
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                    | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
            )
            .dst_stage_mask(
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                    | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS,
            )
            .src_access_mask(vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE)
            .dst_access_mask(
                vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ,
            ),
        vk::SubpassDependency::default()
            .src_subpass(0)
            .dst_subpass(vk::SUBPASS_EXTERNAL)
            .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
            .dst_stage_mask(vk::PipelineStageFlags::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ),
    ];
    let info = vk::RenderPassCreateInfo::default()
        .attachments(&attachments)
        .subpasses(&subpass)
        .dependencies(&deps);
    Ok(unsafe { device.create_render_pass(&info, None)? })
}

fn create_oit_framebuffer(
    device: &ash::Device,
    render_pass: vk::RenderPass,
    accum_view: vk::ImageView,
    reveal_view: vk::ImageView,
    depth_view: vk::ImageView,
    extent: vk::Extent2D,
) -> Result<vk::Framebuffer, RendererError> {
    let attachments = [accum_view, reveal_view, depth_view];
    let info = vk::FramebufferCreateInfo::default()
        .render_pass(render_pass)
        .attachments(&attachments)
        .width(extent.width.max(1))
        .height(extent.height.max(1))
        .layers(1);
    Ok(unsafe { device.create_framebuffer(&info, None)? })
}

fn create_oit_pipeline(
    device: &ash::Device,
    render_pass: vk::RenderPass,
    pipeline_layout: vk::PipelineLayout,
    vert_spv_words: &[u32],
) -> Result<vk::Pipeline, RendererError> {
    let frag_words: Vec<u32> = VULKAN_OIT_FRAG_SPV
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let vert_mod = create_shader_module(device, vert_spv_words)?;
    let frag_mod = create_shader_module(device, &frag_words)?;
    let entry_name = CString::new("main").unwrap();
    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vert_mod)
            .name(&entry_name),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(frag_mod)
            .name(&entry_name),
    ];

    let binding_desc = [
        vk::VertexInputBindingDescription::default()
            .binding(0)
            .stride(std::mem::size_of::<VertexPbr>() as u32)
            .input_rate(vk::VertexInputRate::VERTEX),
        vk::VertexInputBindingDescription::default()
            .binding(1)
            .stride(std::mem::size_of::<InstanceData>() as u32)
            .input_rate(vk::VertexInputRate::INSTANCE),
    ];
    let attr_descs = [
        vk::VertexInputAttributeDescription::default()
            .binding(0)
            .location(0)
            .format(vk::Format::R32G32B32_SFLOAT)
            .offset(0),
        vk::VertexInputAttributeDescription::default()
            .binding(0)
            .location(1)
            .format(vk::Format::R32G32B32_SFLOAT)
            .offset(12),
        vk::VertexInputAttributeDescription::default()
            .binding(0)
            .location(2)
            .format(vk::Format::R32G32B32_SFLOAT)
            .offset(24),
        vk::VertexInputAttributeDescription::default()
            .binding(0)
            .location(3)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .offset(32),
        vk::VertexInputAttributeDescription::default()
            .binding(1)
            .location(4)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .offset(0),
        vk::VertexInputAttributeDescription::default()
            .binding(1)
            .location(5)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .offset(16),
        vk::VertexInputAttributeDescription::default()
            .binding(1)
            .location(6)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .offset(32),
        vk::VertexInputAttributeDescription::default()
            .binding(1)
            .location(7)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .offset(48),
    ];
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&binding_desc)
        .vertex_attribute_descriptions(&attr_descs);
    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .line_width(1.0)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE);
    let multisampling = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(false)
        .depth_compare_op(vk::CompareOp::LESS);
    let blend_attachments = [
        vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(true)
            .src_color_blend_factor(vk::BlendFactor::ONE)
            .dst_color_blend_factor(vk::BlendFactor::ONE)
            .color_blend_op(vk::BlendOp::ADD)
            .src_alpha_blend_factor(vk::BlendFactor::ONE)
            .dst_alpha_blend_factor(vk::BlendFactor::ONE)
            .alpha_blend_op(vk::BlendOp::ADD)
            .color_write_mask(vk::ColorComponentFlags::RGBA),
        vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(true)
            .src_color_blend_factor(vk::BlendFactor::ZERO)
            .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_COLOR)
            .color_blend_op(vk::BlendOp::ADD)
            .src_alpha_blend_factor(vk::BlendFactor::ZERO)
            .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .alpha_blend_op(vk::BlendOp::ADD)
            .color_write_mask(vk::ColorComponentFlags::R),
    ];
    let color_blending =
        vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_attachments);
    let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic_state =
        vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
    let info = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport_state)
        .rasterization_state(&rasterizer)
        .multisample_state(&multisampling)
        .depth_stencil_state(&depth_stencil)
        .color_blend_state(&color_blending)
        .dynamic_state(&dynamic_state)
        .layout(pipeline_layout)
        .render_pass(render_pass)
        .subpass(0);
    let res = unsafe {
        device
            .create_graphics_pipelines(vk::PipelineCache::null(), &[info], None)
            .map_err(|(_, e)| RendererError::from(e))
    };
    unsafe {
        device.destroy_shader_module(vert_mod, None);
        device.destroy_shader_module(frag_mod, None);
    }
    Ok(res?[0])
}

fn write_probe_binding(
    device: &ash::Device,
    descriptor_sets: &[vk::DescriptorSet; MAX_FRAMES_IN_FLIGHT],
    view: vk::ImageView,
    sampler: vk::Sampler,
) {
    let info = [vk::DescriptorImageInfo::default()
        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .image_view(view)
        .sampler(sampler)];
    let writes = [
        vk::WriteDescriptorSet::default()
            .dst_set(descriptor_sets[0])
            .dst_binding(3)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&info),
        vk::WriteDescriptorSet::default()
            .dst_set(descriptor_sets[1])
            .dst_binding(3)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&info),
    ];
    unsafe { device.update_descriptor_sets(&writes, &[]) };
}

fn write_reflection_descriptor_sets(
    device: &ash::Device,
    descriptor_sets: &[vk::DescriptorSet; MAX_FRAMES_IN_FLIGHT],
    cubemap_view: vk::ImageView,
    cubemap_sampler: vk::Sampler,
    color_views: &[vk::ImageView; MAX_FRAMES_IN_FLIGHT],
    depth_views: &[vk::ImageView; MAX_FRAMES_IN_FLIGHT],
    color_sampler: vk::Sampler,
    depth_sampler: vk::Sampler,
) {
    for i in 0..MAX_FRAMES_IN_FLIGHT {
        let prev = (i + MAX_FRAMES_IN_FLIGHT - 1) % MAX_FRAMES_IN_FLIGHT;
        let cube_info = [vk::DescriptorImageInfo::default()
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .image_view(cubemap_view)
            .sampler(cubemap_sampler)];
        let color_info = [vk::DescriptorImageInfo::default()
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .image_view(color_views[prev])
            .sampler(color_sampler)];
        let depth_info = [vk::DescriptorImageInfo::default()
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .image_view(depth_views[prev])
            .sampler(depth_sampler)];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(descriptor_sets[i])
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&cube_info),
            vk::WriteDescriptorSet::default()
                .dst_set(descriptor_sets[i])
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&color_info),
            vk::WriteDescriptorSet::default()
                .dst_set(descriptor_sets[i])
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&depth_info),
        ];
        unsafe { device.update_descriptor_sets(&writes, &[]) };
    }
}

fn create_main_render_pass(
    device: &ash::Device,
    color_format: vk::Format,
    depth_format: vk::Format,
    msaa_samples: vk::SampleCountFlags,
    hdr_target: bool,
) -> Result<vk::RenderPass, RendererError> {
    let color_final_layout = if hdr_target {
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
    } else {
        vk::ImageLayout::PRESENT_SRC_KHR
    };
    let use_msaa = msaa_samples != vk::SampleCountFlags::TYPE_1;
    let color_ref = [vk::AttachmentReference::default()
        .attachment(0)
        .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
    let depth_ref = vk::AttachmentReference::default()
        .attachment(1)
        .layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
    let _resolve_ref = [vk::AttachmentReference::default()
        .attachment(2)
        .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];

    let dependencies = [vk::SubpassDependency::default()
        .src_subpass(vk::SUBPASS_EXTERNAL)
        .dst_subpass(0)
        .src_stage_mask(
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS,
        )
        .dst_stage_mask(
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS,
        )
        .dst_access_mask(
            vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
        )];

    if use_msaa {
        let attachments = [
            vk::AttachmentDescription2::default()
                .format(color_format)
                .samples(msaa_samples)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL),
            vk::AttachmentDescription2::default()
                .format(depth_format)
                .samples(msaa_samples)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .final_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
            vk::AttachmentDescription2::default()
                .format(color_format)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::DONT_CARE)
                .store_op(vk::AttachmentStoreOp::STORE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .final_layout(color_final_layout),
            vk::AttachmentDescription2::default()
                .format(depth_format)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::DONT_CARE)
                .store_op(vk::AttachmentStoreOp::STORE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .final_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
        ];
        let color_ref2 = [vk::AttachmentReference2::default()
            .attachment(0)
            .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .aspect_mask(vk::ImageAspectFlags::COLOR)];
        let depth_ref2 = vk::AttachmentReference2::default()
            .attachment(1)
            .layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
            .aspect_mask(vk::ImageAspectFlags::DEPTH);
        let resolve_ref2 = [vk::AttachmentReference2::default()
            .attachment(2)
            .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .aspect_mask(vk::ImageAspectFlags::COLOR)];
        let depth_resolve_ref = vk::AttachmentReference2::default()
            .attachment(3)
            .layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
            .aspect_mask(vk::ImageAspectFlags::DEPTH);
        let mut depth_resolve = vk::SubpassDescriptionDepthStencilResolve::default()
            .depth_resolve_mode(vk::ResolveModeFlags::SAMPLE_ZERO)
            .depth_stencil_resolve_attachment(&depth_resolve_ref);
        let subpasses = [vk::SubpassDescription2::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&color_ref2)
            .depth_stencil_attachment(&depth_ref2)
            .resolve_attachments(&resolve_ref2)
            .push_next(&mut depth_resolve)];
        let dependencies2 = [vk::SubpassDependency2::default()
            .src_subpass(vk::SUBPASS_EXTERNAL)
            .dst_subpass(0)
            .src_stage_mask(
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                    | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS,
            )
            .dst_stage_mask(
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                    | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS,
            )
            .dst_access_mask(
                vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
            )];
        let info = vk::RenderPassCreateInfo2::default()
            .attachments(&attachments)
            .subpasses(&subpasses)
            .dependencies(&dependencies2);
        Ok(unsafe { device.create_render_pass2(&info, None)? })
    } else {
        let attachments = [
            vk::AttachmentDescription::default()
                .format(color_format)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .final_layout(color_final_layout),
            vk::AttachmentDescription::default()
                .format(depth_format)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .final_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
        ];
        let subpasses = [vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&color_ref)
            .depth_stencil_attachment(&depth_ref)];
        let info = vk::RenderPassCreateInfo::default()
            .attachments(&attachments)
            .subpasses(&subpasses)
            .dependencies(&dependencies);
        Ok(unsafe { device.create_render_pass(&info, None)? })
    }
}

fn create_overlay_render_pass(
    device: &ash::Device,
    color_format: vk::Format,
    depth_format: vk::Format,
    msaa_samples: vk::SampleCountFlags,
    hdr_target: bool,
) -> Result<vk::RenderPass, RendererError> {
    let color_layout = if hdr_target {
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
    } else {
        vk::ImageLayout::PRESENT_SRC_KHR
    };
    let use_msaa = msaa_samples != vk::SampleCountFlags::TYPE_1;
    let color_ref = [vk::AttachmentReference::default()
        .attachment(0)
        .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
    let depth_ref = vk::AttachmentReference::default()
        .attachment(1)
        .layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
    let dependencies = [vk::SubpassDependency::default()
        .src_subpass(vk::SUBPASS_EXTERNAL)
        .dst_subpass(0)
        .src_stage_mask(
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                | vk::PipelineStageFlags::TRANSFER,
        )
        .dst_stage_mask(
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS,
        )
        .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE | vk::AccessFlags::TRANSFER_READ)
        .dst_access_mask(
            vk::AccessFlags::COLOR_ATTACHMENT_READ
                | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
        )];

    if use_msaa {
        let attachments = [
            vk::AttachmentDescription2::default()
                .format(color_format)
                .samples(msaa_samples)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL),
            vk::AttachmentDescription2::default()
                .format(depth_format)
                .samples(msaa_samples)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                .final_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
            vk::AttachmentDescription2::default()
                .format(color_format)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::DONT_CARE)
                .store_op(vk::AttachmentStoreOp::STORE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(color_layout)
                .final_layout(color_layout),
            vk::AttachmentDescription2::default()
                .format(depth_format)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::DONT_CARE)
                .store_op(vk::AttachmentStoreOp::STORE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                .final_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
        ];
        let color_ref2 = [vk::AttachmentReference2::default()
            .attachment(0)
            .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .aspect_mask(vk::ImageAspectFlags::COLOR)];
        let depth_ref2 = vk::AttachmentReference2::default()
            .attachment(1)
            .layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
            .aspect_mask(vk::ImageAspectFlags::DEPTH);
        let resolve_ref2 = [vk::AttachmentReference2::default()
            .attachment(2)
            .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .aspect_mask(vk::ImageAspectFlags::COLOR)];
        let depth_resolve_ref = vk::AttachmentReference2::default()
            .attachment(3)
            .layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
            .aspect_mask(vk::ImageAspectFlags::DEPTH);
        let mut depth_resolve = vk::SubpassDescriptionDepthStencilResolve::default()
            .depth_resolve_mode(vk::ResolveModeFlags::SAMPLE_ZERO)
            .depth_stencil_resolve_attachment(&depth_resolve_ref);
        let subpasses = [vk::SubpassDescription2::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&color_ref2)
            .depth_stencil_attachment(&depth_ref2)
            .resolve_attachments(&resolve_ref2)
            .push_next(&mut depth_resolve)];
        let dependencies2 = [vk::SubpassDependency2::default()
            .src_subpass(vk::SUBPASS_EXTERNAL)
            .dst_subpass(0)
            .src_stage_mask(
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                    | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags::TRANSFER,
            )
            .dst_stage_mask(
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                    | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS,
            )
            .src_access_mask(
                vk::AccessFlags::COLOR_ATTACHMENT_WRITE | vk::AccessFlags::TRANSFER_READ,
            )
            .dst_access_mask(
                vk::AccessFlags::COLOR_ATTACHMENT_READ
                    | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
            )];
        let info = vk::RenderPassCreateInfo2::default()
            .attachments(&attachments)
            .subpasses(&subpasses)
            .dependencies(&dependencies2);
        Ok(unsafe { device.create_render_pass2(&info, None)? })
    } else {
        let attachments = [
            vk::AttachmentDescription::default()
                .format(color_format)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(color_layout)
                .final_layout(color_layout),
            vk::AttachmentDescription::default()
                .format(depth_format)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                .final_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
        ];
        let subpasses = [vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&color_ref)
            .depth_stencil_attachment(&depth_ref)];
        let info = vk::RenderPassCreateInfo::default()
            .attachments(&attachments)
            .subpasses(&subpasses)
            .dependencies(&dependencies);
        Ok(unsafe { device.create_render_pass(&info, None)? })
    }
}

fn create_framebuffers(
    device: &ash::Device,
    render_pass: vk::RenderPass,
    swapchain_views: &[vk::ImageView],
    msaa_color_view: Option<vk::ImageView>,
    depth_view: vk::ImageView,
    depth_resolve_view: Option<vk::ImageView>,
    extent: vk::Extent2D,
) -> Result<Vec<vk::Framebuffer>, RendererError> {
    let mut fbs = Vec::with_capacity(swapchain_views.len());
    for &sv in swapchain_views {
        let fb = if let Some(msaa_cv) = msaa_color_view {
            let resolve_view = depth_resolve_view.ok_or_else(|| {
                RendererError::VulkanError(
                    "MSAA framebuffer requires a resolved depth view for SSR".to_string(),
                )
            })?;
            let attachments = [msaa_cv, depth_view, sv, resolve_view];
            let info = vk::FramebufferCreateInfo::default()
                .render_pass(render_pass)
                .attachments(&attachments)
                .width(extent.width)
                .height(extent.height)
                .layers(1);
            unsafe { device.create_framebuffer(&info, None)? }
        } else {
            let attachments = [sv, depth_view];
            let info = vk::FramebufferCreateInfo::default()
                .render_pass(render_pass)
                .attachments(&attachments)
                .width(extent.width)
                .height(extent.height)
                .layers(1);
            unsafe { device.create_framebuffer(&info, None)? }
        };
        fbs.push(fb);
    }
    Ok(fbs)
}

fn create_main_descriptor_set_layout(
    device: &ash::Device,
) -> Result<vk::DescriptorSetLayout, RendererError> {
    let bindings = [
        vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(1)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(2)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
            .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(3)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(4)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(5)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(6)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(LOCAL_SHADOW_BINDING)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(HEIGHT_TEXTURE_BINDING)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
    ];
    let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
    Ok(unsafe { device.create_descriptor_set_layout(&info, None)? })
}

struct CachedShaderModules {
    vert_module: vk::ShaderModule,
    frag_module: vk::ShaderModule,
}

fn create_shader_module(
    device: &ash::Device,
    words: &[u32],
) -> Result<vk::ShaderModule, RendererError> {
    let info = vk::ShaderModuleCreateInfo::default().code(words);
    Ok(unsafe { device.create_shader_module(&info, None)? })
}

#[allow(clippy::too_many_arguments)]
fn create_main_pipeline(
    device: &ash::Device,
    render_pass: vk::RenderPass,
    descriptor_set_layout: vk::DescriptorSetLayout,
    reflection_set_layout: vk::DescriptorSetLayout,
    forward_plus_set_layout: vk::DescriptorSetLayout,
    skin_set_layout: vk::DescriptorSetLayout,
    msaa_samples: vk::SampleCountFlags,
    shader: &Shader,
) -> Result<(vk::PipelineLayout, vk::Pipeline, vk::Pipeline), RendererError> {
    let vert_mod = create_shader_module(device, &shader.vertex_spv)?;
    let frag_mod = match create_shader_module(device, &shader.fragment_spv) {
        Ok(m) => m,
        Err(err) => {
            unsafe { device.destroy_shader_module(vert_mod, None) };
            return Err(err);
        }
    };
    let result = create_main_pipeline_with_modules(
        device,
        render_pass,
        descriptor_set_layout,
        reflection_set_layout,
        forward_plus_set_layout,
        skin_set_layout,
        msaa_samples,
        vert_mod,
        frag_mod,
    );
    unsafe {
        device.destroy_shader_module(frag_mod, None);
        device.destroy_shader_module(vert_mod, None);
    }
    result
}

#[allow(clippy::too_many_arguments)]
fn create_main_pipeline_with_modules(
    device: &ash::Device,
    render_pass: vk::RenderPass,
    descriptor_set_layout: vk::DescriptorSetLayout,
    reflection_set_layout: vk::DescriptorSetLayout,
    forward_plus_set_layout: vk::DescriptorSetLayout,
    skin_set_layout: vk::DescriptorSetLayout,
    msaa_samples: vk::SampleCountFlags,
    vert_mod: vk::ShaderModule,
    frag_mod: vk::ShaderModule,
) -> Result<(vk::PipelineLayout, vk::Pipeline, vk::Pipeline), RendererError> {
    let entry_name = CString::new("main").unwrap();

    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vert_mod)
            .name(&entry_name),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(frag_mod)
            .name(&entry_name),
    ];

    let binding_desc = [
        vk::VertexInputBindingDescription::default()
            .binding(0)
            .stride(std::mem::size_of::<VertexPbr>() as u32)
            .input_rate(vk::VertexInputRate::VERTEX),
        vk::VertexInputBindingDescription::default()
            .binding(1)
            .stride(std::mem::size_of::<InstanceData>() as u32)
            .input_rate(vk::VertexInputRate::INSTANCE),
    ];
    let attr_descs = [
        vk::VertexInputAttributeDescription::default()
            .binding(0)
            .location(0)
            .format(vk::Format::R32G32B32_SFLOAT)
            .offset(0),
        vk::VertexInputAttributeDescription::default()
            .binding(0)
            .location(1)
            .format(vk::Format::R32G32B32_SFLOAT)
            .offset(12),
        vk::VertexInputAttributeDescription::default()
            .binding(0)
            .location(2)
            .format(vk::Format::R32G32_SFLOAT)
            .offset(24),
        vk::VertexInputAttributeDescription::default()
            .binding(0)
            .location(3)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .offset(32),
        vk::VertexInputAttributeDescription::default()
            .binding(1)
            .location(4)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .offset(0),
        vk::VertexInputAttributeDescription::default()
            .binding(1)
            .location(5)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .offset(16),
        vk::VertexInputAttributeDescription::default()
            .binding(1)
            .location(6)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .offset(32),
        vk::VertexInputAttributeDescription::default()
            .binding(1)
            .location(7)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .offset(48),
    ];
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&binding_desc)
        .vertex_attribute_descriptions(&attr_descs);
    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST)
        .primitive_restart_enable(false);

    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic_state =
        vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

    let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .line_width(1.0)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE);

    let multisampling =
        vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(msaa_samples);

    let color_blend_opaque = [vk::PipelineColorBlendAttachmentState::default()
        .color_write_mask(vk::ColorComponentFlags::RGBA)
        .blend_enable(false)];
    let color_blending_opaque =
        vk::PipelineColorBlendStateCreateInfo::default().attachments(&color_blend_opaque);

    let color_blend_alpha = [vk::PipelineColorBlendAttachmentState::default()
        .color_write_mask(vk::ColorComponentFlags::RGBA)
        .blend_enable(true)
        .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
        .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
        .color_blend_op(vk::BlendOp::ADD)
        .src_alpha_blend_factor(vk::BlendFactor::ONE)
        .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
        .alpha_blend_op(vk::BlendOp::ADD)];
    let color_blending_alpha =
        vk::PipelineColorBlendStateCreateInfo::default().attachments(&color_blend_alpha);

    let depth_stencil_opaque = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(true)
        .depth_compare_op(vk::CompareOp::LESS);
    let depth_stencil_alpha = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(false)
        .depth_compare_op(vk::CompareOp::LESS);

    let set_layouts = [
        descriptor_set_layout,
        reflection_set_layout,
        forward_plus_set_layout,
        skin_set_layout,
    ];
    let push_ranges = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)
        .offset(0)
        .size(std::mem::size_of::<PushConstants>() as u32)];
    let layout_info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(&set_layouts)
        .push_constant_ranges(&push_ranges);
    let pipeline_layout = unsafe { device.create_pipeline_layout(&layout_info, None)? };

    let pipeline_infos = [
        vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&input_assembly)
            .viewport_state(&viewport_state)
            .dynamic_state(&dynamic_state)
            .rasterization_state(&rasterizer)
            .multisample_state(&multisampling)
            .color_blend_state(&color_blending_opaque)
            .depth_stencil_state(&depth_stencil_opaque)
            .layout(pipeline_layout)
            .render_pass(render_pass)
            .subpass(0),
        vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&input_assembly)
            .viewport_state(&viewport_state)
            .dynamic_state(&dynamic_state)
            .rasterization_state(&rasterizer)
            .multisample_state(&multisampling)
            .color_blend_state(&color_blending_alpha)
            .depth_stencil_state(&depth_stencil_alpha)
            .layout(pipeline_layout)
            .render_pass(render_pass)
            .subpass(0),
    ];

    let pipelines = unsafe {
        device
            .create_graphics_pipelines(vk::PipelineCache::null(), &pipeline_infos, None)
            .map_err(|(_, e)| RendererError::from(e))?
    };

    Ok((pipeline_layout, pipelines[0], pipelines[1]))
}

fn create_rt_pipelines(
    device: &ash::Device,
    render_pass: vk::RenderPass,
    descriptor_set_layout: vk::DescriptorSetLayout,
    reflection_set_layout: vk::DescriptorSetLayout,
    rt_set_layout: vk::DescriptorSetLayout,
    skin_set_layout: vk::DescriptorSetLayout,
    msaa_samples: vk::SampleCountFlags,
) -> Result<(vk::PipelineLayout, vk::Pipeline, vk::Pipeline), RendererError> {
    let shader = Shader::default_vulkan().map_err(RendererError::ShaderError)?;
    let rt_frag = crate::raytracing::rt_fragment_spv_words()?;
    let vert_mod = create_shader_module(device, &shader.vertex_spv)?;
    let frag_mod = create_shader_module(device, &rt_frag)?;
    let entry_name = CString::new("main").unwrap();

    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vert_mod)
            .name(&entry_name),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(frag_mod)
            .name(&entry_name),
    ];

    let binding_desc = [
        vk::VertexInputBindingDescription::default()
            .binding(0)
            .stride(std::mem::size_of::<VertexPbr>() as u32)
            .input_rate(vk::VertexInputRate::VERTEX),
        vk::VertexInputBindingDescription::default()
            .binding(1)
            .stride(std::mem::size_of::<InstanceData>() as u32)
            .input_rate(vk::VertexInputRate::INSTANCE),
    ];
    let attr_descs = [
        vk::VertexInputAttributeDescription::default()
            .binding(0)
            .location(0)
            .format(vk::Format::R32G32B32_SFLOAT)
            .offset(0),
        vk::VertexInputAttributeDescription::default()
            .binding(0)
            .location(1)
            .format(vk::Format::R32G32B32_SFLOAT)
            .offset(12),
        vk::VertexInputAttributeDescription::default()
            .binding(0)
            .location(2)
            .format(vk::Format::R32G32_SFLOAT)
            .offset(24),
        vk::VertexInputAttributeDescription::default()
            .binding(0)
            .location(3)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .offset(32),
        vk::VertexInputAttributeDescription::default()
            .binding(1)
            .location(4)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .offset(0),
        vk::VertexInputAttributeDescription::default()
            .binding(1)
            .location(5)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .offset(16),
        vk::VertexInputAttributeDescription::default()
            .binding(1)
            .location(6)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .offset(32),
        vk::VertexInputAttributeDescription::default()
            .binding(1)
            .location(7)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .offset(48),
    ];
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&binding_desc)
        .vertex_attribute_descriptions(&attr_descs);
    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST)
        .primitive_restart_enable(false);
    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic_state =
        vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
    let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .line_width(1.0)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE);
    let multisampling =
        vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(msaa_samples);
    let color_blend_opaque = [vk::PipelineColorBlendAttachmentState::default()
        .color_write_mask(vk::ColorComponentFlags::RGBA)
        .blend_enable(false)];
    let color_blending_opaque =
        vk::PipelineColorBlendStateCreateInfo::default().attachments(&color_blend_opaque);
    let color_blend_alpha = [vk::PipelineColorBlendAttachmentState::default()
        .color_write_mask(vk::ColorComponentFlags::RGBA)
        .blend_enable(true)
        .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
        .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
        .color_blend_op(vk::BlendOp::ADD)
        .src_alpha_blend_factor(vk::BlendFactor::ONE)
        .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
        .alpha_blend_op(vk::BlendOp::ADD)];
    let color_blending_alpha =
        vk::PipelineColorBlendStateCreateInfo::default().attachments(&color_blend_alpha);
    let depth_stencil_opaque = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(true)
        .depth_compare_op(vk::CompareOp::LESS);
    let depth_stencil_alpha = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(false)
        .depth_compare_op(vk::CompareOp::LESS);

    let set_layouts = [
        descriptor_set_layout,
        reflection_set_layout,
        rt_set_layout,
        skin_set_layout,
    ];
    let push_ranges = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)
        .offset(0)
        .size(std::mem::size_of::<PushConstants>() as u32)];
    let layout_info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(&set_layouts)
        .push_constant_ranges(&push_ranges);
    let pipeline_layout = unsafe { device.create_pipeline_layout(&layout_info, None)? };

    let pipeline_infos = [
        vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&input_assembly)
            .viewport_state(&viewport_state)
            .dynamic_state(&dynamic_state)
            .rasterization_state(&rasterizer)
            .multisample_state(&multisampling)
            .color_blend_state(&color_blending_opaque)
            .depth_stencil_state(&depth_stencil_opaque)
            .layout(pipeline_layout)
            .render_pass(render_pass)
            .subpass(0),
        vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&input_assembly)
            .viewport_state(&viewport_state)
            .dynamic_state(&dynamic_state)
            .rasterization_state(&rasterizer)
            .multisample_state(&multisampling)
            .color_blend_state(&color_blending_alpha)
            .depth_stencil_state(&depth_stencil_alpha)
            .layout(pipeline_layout)
            .render_pass(render_pass)
            .subpass(0),
    ];
    let pipelines = unsafe {
        device
            .create_graphics_pipelines(vk::PipelineCache::null(), &pipeline_infos, None)
            .map_err(|(_, e)| RendererError::from(e))?
    };
    unsafe {
        device.destroy_shader_module(frag_mod, None);
        device.destroy_shader_module(vert_mod, None);
    }
    Ok((pipeline_layout, pipelines[0], pipelines[1]))
}

fn create_shadow_render_pass(
    device: &ash::Device,
    depth_format: vk::Format,
) -> Result<vk::RenderPass, RendererError> {
    let depth_attachment = [vk::AttachmentDescription::default()
        .format(depth_format)
        .samples(vk::SampleCountFlags::TYPE_1)
        .load_op(vk::AttachmentLoadOp::CLEAR)
        .store_op(vk::AttachmentStoreOp::STORE)
        .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
        .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
        .initial_layout(vk::ImageLayout::UNDEFINED)
        .final_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];

    let depth_ref = vk::AttachmentReference::default()
        .attachment(0)
        .layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
    let subpass = [vk::SubpassDescription::default()
        .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
        .depth_stencil_attachment(&depth_ref)];
    let dependencies = [
        vk::SubpassDependency::default()
            .src_subpass(vk::SUBPASS_EXTERNAL)
            .dst_subpass(0)
            .src_stage_mask(vk::PipelineStageFlags::FRAGMENT_SHADER)
            .dst_stage_mask(vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS)
            .src_access_mask(vk::AccessFlags::SHADER_READ)
            .dst_access_mask(vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE)
            .dependency_flags(vk::DependencyFlags::BY_REGION),
        vk::SubpassDependency::default()
            .src_subpass(0)
            .dst_subpass(vk::SUBPASS_EXTERNAL)
            .src_stage_mask(vk::PipelineStageFlags::LATE_FRAGMENT_TESTS)
            .dst_stage_mask(vk::PipelineStageFlags::FRAGMENT_SHADER)
            .src_access_mask(vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ)
            .dependency_flags(vk::DependencyFlags::BY_REGION),
    ];

    let info = vk::RenderPassCreateInfo::default()
        .attachments(&depth_attachment)
        .subpasses(&subpass)
        .dependencies(&dependencies);
    Ok(unsafe { device.create_render_pass(&info, None)? })
}

fn create_shadow_graphics_pipeline(
    device: &ash::Device,
    shadow_render_pass: vk::RenderPass,
    shadow_ds_layout: vk::DescriptorSetLayout,
    skin_set_layout: vk::DescriptorSetLayout,
    shader: &Shader,
) -> Result<(vk::PipelineLayout, vk::Pipeline), RendererError> {
    let vert_mod = create_shader_module(device, &shader.shadow_vertex_spv)?;
    let entry_name = CString::new("main").unwrap();
    let stages = [vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::VERTEX)
        .module(vert_mod)
        .name(&entry_name)];

    let binding_desc = [
        vk::VertexInputBindingDescription::default()
            .binding(0)
            .stride(std::mem::size_of::<VertexPbr>() as u32)
            .input_rate(vk::VertexInputRate::VERTEX),
        vk::VertexInputBindingDescription::default()
            .binding(1)
            .stride(std::mem::size_of::<InstanceData>() as u32)
            .input_rate(vk::VertexInputRate::INSTANCE),
    ];
    let attr_descs = [
        vk::VertexInputAttributeDescription::default()
            .binding(0)
            .location(0)
            .format(vk::Format::R32G32B32_SFLOAT)
            .offset(0),
        vk::VertexInputAttributeDescription::default()
            .binding(1)
            .location(4)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .offset(0),
        vk::VertexInputAttributeDescription::default()
            .binding(1)
            .location(5)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .offset(16),
        vk::VertexInputAttributeDescription::default()
            .binding(1)
            .location(6)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .offset(32),
        vk::VertexInputAttributeDescription::default()
            .binding(1)
            .location(7)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .offset(48),
    ];
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&binding_desc)
        .vertex_attribute_descriptions(&attr_descs);
    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST)
        .primitive_restart_enable(false);

    let viewports = [vk::Viewport {
        x: 0.0,
        y: 0.0,
        width: SHADOW_MAP_SIZE as f32,
        height: SHADOW_MAP_SIZE as f32,
        min_depth: 0.0,
        max_depth: 1.0,
    }];
    let scissors = [vk::Rect2D {
        offset: vk::Offset2D { x: 0, y: 0 },
        extent: vk::Extent2D {
            width: SHADOW_MAP_SIZE,
            height: SHADOW_MAP_SIZE,
        },
    }];
    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewports(&viewports)
        .scissors(&scissors);
    // Both shadow passes set viewport/scissor per target (cascade 2048², local 1024²).
    let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic_state =
        vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

    let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .line_width(1.0)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .depth_bias_enable(true)
        .depth_bias_constant_factor(1.25)
        .depth_bias_slope_factor(1.75);

    let multisampling = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);

    let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(true)
        .depth_compare_op(vk::CompareOp::LESS_OR_EQUAL);

    let color_blending = vk::PipelineColorBlendStateCreateInfo::default();

    let push_ranges = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)
        .offset(0)
        .size(std::mem::size_of::<PushConstants>() as u32)];
    let pipeline_set_layouts = [shadow_ds_layout, skin_set_layout];
    let layout_info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(&pipeline_set_layouts)
        .push_constant_ranges(&push_ranges);
    let shadow_pipeline_layout = unsafe { device.create_pipeline_layout(&layout_info, None)? };

    let pipeline_info = [vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport_state)
        .rasterization_state(&rasterizer)
        .multisample_state(&multisampling)
        .color_blend_state(&color_blending)
        .depth_stencil_state(&depth_stencil)
        .dynamic_state(&dynamic_state)
        .layout(shadow_pipeline_layout)
        .render_pass(shadow_render_pass)
        .subpass(0)];

    let shadow_pipeline = unsafe {
        device
            .create_graphics_pipelines(vk::PipelineCache::null(), &pipeline_info, None)
            .map_err(|(_, e)| RendererError::from(e))?[0]
    };

    unsafe { device.destroy_shader_module(vert_mod, None) };
    Ok((shadow_pipeline_layout, shadow_pipeline))
}

fn create_shadow_pipeline(
    device: &ash::Device,
    shadow_render_pass: vk::RenderPass,
    descriptor_pool: vk::DescriptorPool,
    skin_set_layout: vk::DescriptorSetLayout,
    frame_ubo_buffers: &[vk::Buffer; MAX_FRAMES_IN_FLIGHT],
    shader: &Shader,
) -> Result<
    (
        vk::DescriptorSetLayout,
        [vk::DescriptorSet; MAX_FRAMES_IN_FLIGHT],
        vk::PipelineLayout,
        vk::Pipeline,
    ),
    RendererError,
> {
    let bindings = [vk::DescriptorSetLayoutBinding::default()
        .binding(2)
        .descriptor_count(1)
        .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
        .stage_flags(vk::ShaderStageFlags::VERTEX)];
    let ds_layout_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
    let shadow_ds_layout = unsafe { device.create_descriptor_set_layout(&ds_layout_info, None)? };

    let ds_layouts = [shadow_ds_layout; MAX_FRAMES_IN_FLIGHT];
    let ds_alloc = vk::DescriptorSetAllocateInfo::default()
        .descriptor_pool(descriptor_pool)
        .set_layouts(&ds_layouts);
    let ds_vec = unsafe { device.allocate_descriptor_sets(&ds_alloc)? };
    let shadow_ds_sets = [ds_vec[0], ds_vec[1]];

    for i in 0..MAX_FRAMES_IN_FLIGHT {
        let ubo_info = [vk::DescriptorBufferInfo::default()
            .buffer(frame_ubo_buffers[i])
            .offset(0)
            .range(std::mem::size_of::<FrameUniforms>() as vk::DeviceSize)];
        let write = [vk::WriteDescriptorSet::default()
            .dst_set(shadow_ds_sets[i])
            .dst_binding(2)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
            .buffer_info(&ubo_info)];
        unsafe { device.update_descriptor_sets(&write, &[]) };
    }

    let (shadow_pipeline_layout, shadow_pipeline) = create_shadow_graphics_pipeline(
        device,
        shadow_render_pass,
        shadow_ds_layout,
        skin_set_layout,
        shader,
    )?;

    Ok((
        shadow_ds_layout,
        shadow_ds_sets,
        shadow_pipeline_layout,
        shadow_pipeline,
    ))
}

fn create_skybox_descriptor_set_layout(
    device: &ash::Device,
) -> Result<vk::DescriptorSetLayout, RendererError> {
    let bindings = [
        vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(2)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
            .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT),
    ];
    let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
    Ok(unsafe { device.create_descriptor_set_layout(&info, None)? })
}

fn create_skybox_pipeline(
    device: &ash::Device,
    render_pass: vk::RenderPass,
    descriptor_set_layout: vk::DescriptorSetLayout,
    msaa_samples: vk::SampleCountFlags,
    shader: &Shader,
) -> Result<(vk::PipelineLayout, vk::Pipeline), RendererError> {
    let vert_mod = create_shader_module(device, &shader.skybox_vertex_spv)?;
    let frag_mod = create_shader_module(device, &shader.skybox_fragment_spv)?;
    let entry_name = CString::new("main").unwrap();

    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vert_mod)
            .name(&entry_name),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(frag_mod)
            .name(&entry_name),
    ];

    let binding_desc = [vk::VertexInputBindingDescription::default()
        .binding(0)
        .stride(std::mem::size_of::<[f32; 3]>() as u32)
        .input_rate(vk::VertexInputRate::VERTEX)];
    let attr_descs = [vk::VertexInputAttributeDescription::default()
        .binding(0)
        .location(0)
        .format(vk::Format::R32G32B32_SFLOAT)
        .offset(0)];
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&binding_desc)
        .vertex_attribute_descriptions(&attr_descs);
    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST)
        .primitive_restart_enable(false);

    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic_state =
        vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

    let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .line_width(1.0)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE);

    let multisampling =
        vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(msaa_samples);

    let color_blend_attachment = [vk::PipelineColorBlendAttachmentState::default()
        .color_write_mask(vk::ColorComponentFlags::RGBA)
        .blend_enable(false)];
    let color_blending =
        vk::PipelineColorBlendStateCreateInfo::default().attachments(&color_blend_attachment);

    // Drawn after opaque meshes at z = w so early-Z rejects occluded background pixels.
    let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(false)
        .depth_compare_op(vk::CompareOp::LESS_OR_EQUAL);

    let set_layouts = [descriptor_set_layout];
    let push_ranges = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)
        .offset(0)
        .size(std::mem::size_of::<SkyboxPushConstants>() as u32)];
    let layout_info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(&set_layouts)
        .push_constant_ranges(&push_ranges);
    let pipeline_layout = unsafe { device.create_pipeline_layout(&layout_info, None)? };

    let pipeline_info = [vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport_state)
        .dynamic_state(&dynamic_state)
        .rasterization_state(&rasterizer)
        .multisample_state(&multisampling)
        .color_blend_state(&color_blending)
        .depth_stencil_state(&depth_stencil)
        .layout(pipeline_layout)
        .render_pass(render_pass)
        .subpass(0)];

    let pipeline = unsafe {
        device
            .create_graphics_pipelines(vk::PipelineCache::null(), &pipeline_info, None)
            .map_err(|(_, e)| RendererError::from(e))?[0]
    };

    unsafe {
        device.destroy_shader_module(frag_mod, None);
        device.destroy_shader_module(vert_mod, None);
    }

    Ok((pipeline_layout, pipeline))
}

fn create_overlay_pipelines(
    device: &ash::Device,
    render_pass: vk::RenderPass,
    msaa_samples: vk::SampleCountFlags,
) -> Result<(vk::PipelineLayout, vk::Pipeline, vk::Pipeline, vk::Pipeline), RendererError> {
    let vert_words = bytes_to_spirv_words(OVERLAY_VERT_SPV)?;
    let frag_words = bytes_to_spirv_words(OVERLAY_FRAG_SPV)?;
    let vert_mod = create_shader_module(device, &vert_words)?;
    let frag_mod = create_shader_module(device, &frag_words)?;
    let entry_name = CString::new("main").unwrap();

    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vert_mod)
            .name(&entry_name),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(frag_mod)
            .name(&entry_name),
    ];

    let binding_desc = [vk::VertexInputBindingDescription::default()
        .binding(0)
        .stride(std::mem::size_of::<OverlayVertex>() as u32)
        .input_rate(vk::VertexInputRate::VERTEX)];
    let attr_descs = [
        vk::VertexInputAttributeDescription::default()
            .binding(0)
            .location(0)
            .format(vk::Format::R32G32B32_SFLOAT)
            .offset(0),
        vk::VertexInputAttributeDescription::default()
            .binding(0)
            .location(1)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .offset(12),
    ];
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&binding_desc)
        .vertex_attribute_descriptions(&attr_descs);
    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic_state =
        vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
    let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .line_width(1.0)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE);
    let multisampling =
        vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(msaa_samples);
    let color_blend_attachment = [vk::PipelineColorBlendAttachmentState::default()
        .color_write_mask(vk::ColorComponentFlags::RGBA)
        .blend_enable(true)
        .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
        .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
        .color_blend_op(vk::BlendOp::ADD)
        .src_alpha_blend_factor(vk::BlendFactor::ONE)
        .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
        .alpha_blend_op(vk::BlendOp::ADD)];
    let color_blending =
        vk::PipelineColorBlendStateCreateInfo::default().attachments(&color_blend_attachment);

    let push_ranges = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::VERTEX)
        .offset(0)
        .size(std::mem::size_of::<OverlayPushConstants>() as u32)];
    let layout_info = vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push_ranges);
    let pipeline_layout = unsafe { device.create_pipeline_layout(&layout_info, None)? };

    let line_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::LINE_LIST)
        .primitive_restart_enable(false);
    let tri_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST)
        .primitive_restart_enable(false);
    let depth_tested = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(false)
        .depth_compare_op(vk::CompareOp::LESS_OR_EQUAL);
    let xray = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(false)
        .depth_write_enable(false);

    let infos = [
        vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&line_assembly)
            .viewport_state(&viewport_state)
            .dynamic_state(&dynamic_state)
            .rasterization_state(&rasterizer)
            .multisample_state(&multisampling)
            .color_blend_state(&color_blending)
            .depth_stencil_state(&depth_tested)
            .layout(pipeline_layout)
            .render_pass(render_pass)
            .subpass(0),
        vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&line_assembly)
            .viewport_state(&viewport_state)
            .dynamic_state(&dynamic_state)
            .rasterization_state(&rasterizer)
            .multisample_state(&multisampling)
            .color_blend_state(&color_blending)
            .depth_stencil_state(&xray)
            .layout(pipeline_layout)
            .render_pass(render_pass)
            .subpass(0),
        vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&tri_assembly)
            .viewport_state(&viewport_state)
            .dynamic_state(&dynamic_state)
            .rasterization_state(&rasterizer)
            .multisample_state(&multisampling)
            .color_blend_state(&color_blending)
            .depth_stencil_state(&xray)
            .layout(pipeline_layout)
            .render_pass(render_pass)
            .subpass(0),
    ];

    let pipelines = unsafe {
        device
            .create_graphics_pipelines(vk::PipelineCache::null(), &infos, None)
            .map_err(|(_, e)| RendererError::from(e))?
    };

    unsafe {
        device.destroy_shader_module(frag_mod, None);
        device.destroy_shader_module(vert_mod, None);
    }

    Ok((pipeline_layout, pipelines[0], pipelines[1], pipelines[2]))
}

fn bytes_to_spirv_words(bytes: &[u8]) -> Result<Vec<u32>, RendererError> {
    if bytes.is_empty() || bytes.len() % 4 != 0 {
        return Err(RendererError::VulkanError(
            "embedded overlay SPIR-V byte length invalid".to_string(),
        ));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn try_load_skybox_dir(dir: &Path) -> Option<(u32, Vec<u8>)> {
    if !dir.is_dir() {
        return None;
    }
    const FACE_SETS: [[&str; 6]; 3] = [
        ["px", "nx", "py", "ny", "pz", "nz"],
        ["right", "left", "top", "bottom", "front", "back"],
        ["posx", "negx", "posy", "negy", "posz", "negz"],
    ];
    const EXTS: [&str; 5] = ["png", "jpg", "jpeg", "tga", "bmp"];

    for names in FACE_SETS {
        let mut paths: [Option<std::path::PathBuf>; 6] = Default::default();
        for (i, stem) in names.iter().enumerate() {
            for ext in EXTS {
                let candidate = dir.join(format!("{}.{}", stem, ext));
                if candidate.is_file() {
                    paths[i] = Some(candidate);
                    break;
                }
            }
        }
        if paths.iter().any(|p| p.is_none()) {
            continue;
        }
        let mut target_size: Option<u32> = None;
        let mut packed = Vec::new();
        let mut ok = true;
        for path in paths.into_iter().flatten() {
            let Ok(raw) = fs::read(&path) else {
                ok = false;
                break;
            };
            let decoded = decode_image_bytes(&path.to_string_lossy(), &raw);
            let Ok(img) = decoded else {
                ok = false;
                break;
            };
            let rgba = img.to_rgba8();
            let (w, h) = rgba.dimensions();
            let size = *target_size.get_or_insert_with(|| w.max(h).max(1));
            if w != size || h != size {
                let resized = image::imageops::resize(
                    &rgba,
                    size,
                    size,
                    image::imageops::FilterType::Triangle,
                );
                packed.extend_from_slice(resized.as_raw());
            } else {
                packed.extend_from_slice(rgba.as_raw());
            }
        }
        if ok {
            if let Some(size) = target_size {
                return Some((size, packed));
            }
        }
    }
    None
}

/// Number of mip levels in the prefiltered skybox IBL chain (B-090).
///
/// Six levels of roughness quantization are enough for `roughness * maxLod`
/// lookups while keeping the CPU-side prefilter cost bounded on large skyboxes.
pub const IBL_MAX_MIP_LEVELS: u32 = 6;

/// Roughness-filtered mip count for a cubemap of edge `size` (1..=6 levels).
#[must_use]
pub fn ibl_mip_count(size: u32) -> u32 {
    let size = size.max(1);
    (u32::BITS - size.leading_zeros())
        .min(IBL_MAX_MIP_LEVELS)
        .max(1)
}

/// Edge length of mip `level` in a cubemap of edge `size`.
#[must_use]
pub fn ibl_mip_dim(size: u32, level: u32) -> u32 {
    (size.max(1) >> level).max(1)
}

/// Direction of the texel center `(u, v)` on cube `face` (Vulkan face order
/// `+X, -X, +Y, -Y, +Z, -Z`).
fn cube_face_dir(face: usize, u: f32, v: f32) -> Vec3 {
    let sc = 2.0 * u - 1.0;
    let tc = 2.0 * v - 1.0;
    let dir = match face {
        0 => Vec3::new(1.0, -tc, -sc),
        1 => Vec3::new(-1.0, -tc, sc),
        2 => Vec3::new(sc, 1.0, tc),
        3 => Vec3::new(sc, -1.0, -tc),
        4 => Vec3::new(sc, -tc, 1.0),
        _ => Vec3::new(-sc, -tc, -1.0),
    };
    dir.normalize()
}

/// Inverse of [`cube_face_dir`]: cube face index plus face-local `(u, v)` for a
/// direction. `None` for a degenerate (zero-length) direction.
fn cube_dir_to_face_uv(dir: Vec3) -> Option<(usize, f32, f32)> {
    let (ax, ay, az) = (dir.x.abs(), dir.y.abs(), dir.z.abs());
    let (face, sc, tc, m) = if ax >= ay && ax >= az {
        if dir.x > 0.0 {
            (0, -dir.z, -dir.y, ax)
        } else {
            (1, dir.z, -dir.y, ax)
        }
    } else if ay >= az {
        if dir.y > 0.0 {
            (2, dir.x, dir.z, ay)
        } else {
            (3, dir.x, -dir.z, ay)
        }
    } else if dir.z > 0.0 {
        (4, dir.x, -dir.y, az)
    } else {
        (5, -dir.x, -dir.y, az)
    };
    if !(m > 1e-12) || !m.is_finite() {
        return None;
    }
    Some((face, 0.5 * (sc / m + 1.0), 0.5 * (tc / m + 1.0)))
}

/// One RGBA8 cube face layer of the IBL chain (always `size * size * 4` bytes).
struct IblLevel {
    size: u32,
    /// Six faces of linear-light RGB triples (no sRGB transfer applied yet).
    faces: Vec<Vec<[f32; 3]>>,
}

impl IblLevel {
    fn new(size: u32) -> Self {
        let texels = (size * size) as usize;
        Self {
            size,
            faces: (0..6).map(|_| vec![[0.0; 3]; texels]).collect(),
        }
    }

    /// Bilinear sample in linear space with cube-face edge clamping.
    fn sample(&self, dir: Vec3) -> [f32; 3] {
        let Some((face, u, v)) = cube_dir_to_face_uv(dir) else {
            return [0.0; 3];
        };
        let n = self.size as f32;
        let x = (u * n - 0.5).clamp(0.0, n - 1.0);
        let y = (v * n - 0.5).clamp(0.0, n - 1.0);
        let x0 = x.floor() as u32;
        let y0 = y.floor() as u32;
        let x1 = (x0 + 1).min(self.size - 1);
        let y1 = (y0 + 1).min(self.size - 1);
        let tx = x - x0 as f32;
        let ty = y - y0 as f32;
        let texels = &self.faces[face];
        let at = |ix: u32, iy: u32| texels[(iy * self.size + ix) as usize];
        let c00 = at(x0, y0);
        let c10 = at(x1, y0);
        let c01 = at(x0, y1);
        let c11 = at(x1, y1);
        let mut out = [0.0f32; 3];
        for c in 0..3 {
            let top = c00[c] * (1.0 - tx) + c10[c] * tx;
            let bottom = c01[c] * (1.0 - tx) + c11[c] * tx;
            out[c] = top * (1.0 - ty) + bottom * ty;
        }
        out
    }
}

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb(c: f32) -> f32 {
    let c = c.max(0.0);
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// Decodes one packed RGBA8 cube face set (base level) into linear-light texels.
fn decode_cubemap_base(size: u32, packed: &[u8]) -> IblLevel {
    let mut level = IblLevel::new(size);
    let face_texels = (size * size) as usize;
    for (face, out) in level.faces.iter_mut().enumerate() {
        let base = face * face_texels * 4;
        for (i, texel) in out.iter_mut().enumerate() {
            let idx = base + i * 4;
            if idx + 3 >= packed.len() {
                continue;
            }
            *texel = [
                srgb_to_linear(packed[idx] as f32 / 255.0),
                srgb_to_linear(packed[idx + 1] as f32 / 255.0),
                srgb_to_linear(packed[idx + 2] as f32 / 255.0),
            ];
        }
    }
    level
}

/// Prefilters `source` into `out` with a cosine-weighted cone of half-angle
/// `cone` (radians), ramping the tap count with the mip index.
fn prefilter_level(source: &IblLevel, out: &mut IblLevel, cone: f32, level: u32) {
    let out_size = out.size;
    let taps = (6 + 6 * level as usize).min(42);
    let tan_cone = cone.tan();
    for (face, texels) in out.faces.iter_mut().enumerate() {
        for (i, texel) in texels.iter_mut().enumerate() {
            let tx = (i as u32) % out_size;
            let ty = (i as u32) / out_size;
            let u = (tx as f32 + 0.5) / out_size as f32;
            let v = (ty as f32 + 0.5) / out_size as f32;
            let dir = cube_face_dir(face, u, v);
            if cone <= 1e-4 {
                *texel = source.sample(dir);
                continue;
            }
            let up = if dir.y.abs() > 0.99 {
                Vec3::new(0.0, 0.0, 1.0)
            } else {
                Vec3::Y
            };
            let tangent = dir.cross(up).normalize();
            let bitangent = tangent.cross(dir);
            let mut sum = [0.0f32; 3];
            let mut weight_sum = 0.0f32;
            for t in 0..taps {
                // Golden-angle spiral keeps the disc evenly covered per tap count.
                let ang = t as f32 * 2.399_963_1;
                let radius = (((t as f32 + 0.5) / taps as f32).sqrt()) * tan_cone;
                let offset = tangent * (radius * ang.cos()) + bitangent * (radius * ang.sin());
                let sample_dir = (dir + offset).normalize();
                // Cosine-weighted weight relative to the center direction.
                let w = sample_dir.dot(dir).max(0.0);
                let s = source.sample(sample_dir);
                for c in 0..3 {
                    sum[c] += s[c] * w;
                }
                weight_sum += w;
            }
            if weight_sum > 1e-6 {
                *texel = [
                    sum[0] / weight_sum,
                    sum[1] / weight_sum,
                    sum[2] / weight_sum,
                ];
            } else {
                *texel = source.sample(dir);
            }
        }
    }
}

/// Builds the roughness-filtered mip chain for `packed` (6 × `size`² RGBA8
/// faces, sRGB encoded), returning one sRGB-encoded RGBA8 buffer per level.
#[must_use]
pub fn build_ibl_mip_chain(size: u32, packed: &[u8], levels: u32) -> Vec<Vec<u8>> {
    let levels = levels.clamp(1, ibl_mip_count(size));
    let mut chain: Vec<Vec<u8>> = Vec::with_capacity(levels as usize);
    let base = decode_cubemap_base(size, packed);
    let mut current = base;
    for level in 0..levels {
        if level > 0 {
            let out_size = ibl_mip_dim(size, level);
            let mut next = IblLevel::new(out_size);
            // Roughness for this level maps to the cone half-angle of the blur.
            let roughness = (level as f32 / (levels.saturating_sub(1)).max(1) as f32).sqrt();
            let cone = roughness * 0.55;
            prefilter_level(&current, &mut next, cone, level);
            current = next;
        }
        let mut bytes = Vec::with_capacity((current.size * current.size * 4 * 6) as usize);
        for face in &current.faces {
            for texel in face {
                bytes.push((linear_to_srgb(texel[0]) * 255.0 + 0.5).clamp(0.0, 255.0) as u8);
                bytes.push((linear_to_srgb(texel[1]) * 255.0 + 0.5).clamp(0.0, 255.0) as u8);
                bytes.push((linear_to_srgb(texel[2]) * 255.0 + 0.5).clamp(0.0, 255.0) as u8);
                bytes.push(255);
            }
        }
        chain.push(bytes);
    }
    chain
}

#[allow(clippy::too_many_arguments)]
fn create_and_upload_cubemap_image(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    device: &ash::Device,
    command_pool: vk::CommandPool,
    graphics_queue: vk::Queue,
    size: u32,
    packed_faces_rgba: &[u8],
) -> Result<(vk::Image, vk::DeviceMemory, vk::ImageView), RendererError> {
    // Roughness-filtered mip chain (B-090): the base level holds the raw faces
    // and every subsequent level is a progressively wider linear-space blur, so
    // `textureLod(env, R, roughness * maxLod)` approximates prefiltered IBL.
    let face_bytes = (size as usize) * (size as usize) * 4 * 6;
    let base: Vec<u8> = if packed_faces_rgba.len() == face_bytes {
        packed_faces_rgba.to_vec()
    } else {
        // Tolerate truncated/oversized face blocks so the upload stays well-formed.
        let mut padded = vec![0u8; face_bytes];
        let n = padded.len().min(packed_faces_rgba.len());
        padded[..n].copy_from_slice(&packed_faces_rgba[..n]);
        padded
    };
    let mip_levels = ibl_mip_count(size);
    let chain = build_ibl_mip_chain(size, &base, mip_levels);
    let mut packed = Vec::with_capacity(face_bytes * 4 / 3);
    let mut level_offsets = Vec::with_capacity(chain.len());
    for level in &chain {
        level_offsets.push(packed.len() as vk::DeviceSize);
        packed.extend_from_slice(level);
    }

    let image_size = packed.len() as vk::DeviceSize;
    let (staging_buf, staging_mem) = create_buffer(
        instance,
        physical_device,
        device,
        image_size,
        vk::BufferUsageFlags::TRANSFER_SRC,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )?;
    unsafe {
        let ptr =
            device.map_memory(staging_mem, 0, image_size, vk::MemoryMapFlags::empty())? as *mut u8;
        std::ptr::copy_nonoverlapping(packed.as_ptr(), ptr, packed.len());
        device.unmap_memory(staging_mem);
    }

    let format = vk::Format::R8G8B8A8_SRGB;
    let image_info = vk::ImageCreateInfo::default()
        .flags(vk::ImageCreateFlags::CUBE_COMPATIBLE)
        .image_type(vk::ImageType::TYPE_2D)
        .extent(vk::Extent3D {
            width: size,
            height: size,
            depth: 1,
        })
        .mip_levels(mip_levels)
        .array_layers(6)
        .format(format)
        .tiling(vk::ImageTiling::OPTIMAL)
        .initial_layout(vk::ImageLayout::UNDEFINED)
        .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED)
        .samples(vk::SampleCountFlags::TYPE_1)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    let image = unsafe { device.create_image(&image_info, None)? };
    let req = unsafe { device.get_image_memory_requirements(image) };
    let mem_type = find_memory_type(
        instance,
        physical_device,
        req.memory_type_bits,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    let alloc = vk::MemoryAllocateInfo::default()
        .allocation_size(req.size)
        .memory_type_index(mem_type);
    let memory = unsafe { device.allocate_memory(&alloc, None)? };
    unsafe { device.bind_image_memory(image, memory, 0)? };

    let cmd = begin_single_time_commands(device, command_pool)?;
    let range = vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: mip_levels,
        base_array_layer: 0,
        layer_count: 6,
    };
    let to_dst = vk::ImageMemoryBarrier::default()
        .old_layout(vk::ImageLayout::UNDEFINED)
        .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(range)
        .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE);
    unsafe {
        device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[to_dst],
        );
    }

    let mut regions = Vec::with_capacity(chain.len());
    for (level, level_bytes) in chain.iter().enumerate() {
        let level_dim = ibl_mip_dim(size, level as u32);
        debug_assert_eq!(
            level_bytes.len(),
            (level_dim * level_dim * 4 * 6) as usize,
            "IBL mip level {level} has an unexpected byte length"
        );
        regions.push(
            vk::BufferImageCopy::default()
                .buffer_offset(level_offsets[level])
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: level as u32,
                    base_array_layer: 0,
                    layer_count: 6,
                })
                .image_extent(vk::Extent3D {
                    width: level_dim,
                    height: level_dim,
                    depth: 1,
                }),
        );
    }
    unsafe {
        device.cmd_copy_buffer_to_image(
            cmd,
            staging_buf,
            image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &regions,
        );
    }

    let to_shader = vk::ImageMemoryBarrier::default()
        .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
        .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(range)
        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
        .dst_access_mask(vk::AccessFlags::SHADER_READ);
    unsafe {
        device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::FRAGMENT_SHADER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[to_shader],
        );
    }
    end_single_time_commands(device, command_pool, graphics_queue, cmd)?;

    unsafe {
        device.destroy_buffer(staging_buf, None);
        device.free_memory(staging_mem, None);
    }

    let view_info = vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(vk::ImageViewType::CUBE)
        .format(format)
        .subresource_range(range);
    let view = unsafe { device.create_image_view(&view_info, None)? };

    Ok((image, memory, view))
}

fn update_skybox_descriptor_sets(
    device: &ash::Device,
    descriptor_sets: &[vk::DescriptorSet; MAX_FRAMES_IN_FLIGHT],
    view: vk::ImageView,
    sampler: vk::Sampler,
    frame_ubo_buffers: &[vk::Buffer; MAX_FRAMES_IN_FLIGHT],
) {
    let cube_info = [vk::DescriptorImageInfo::default()
        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .image_view(view)
        .sampler(sampler)];
    for i in 0..MAX_FRAMES_IN_FLIGHT {
        let ubo_info = [vk::DescriptorBufferInfo::default()
            .buffer(frame_ubo_buffers[i])
            .offset(0)
            .range(std::mem::size_of::<FrameUniforms>() as vk::DeviceSize)];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(descriptor_sets[i])
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&cube_info),
            vk::WriteDescriptorSet::default()
                .dst_set(descriptor_sets[i])
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .buffer_info(&ubo_info),
        ];
        unsafe { device.update_descriptor_sets(&writes, &[]) };
    }
}

#[allow(clippy::too_many_arguments)]
fn upload_cubemap_rgba(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    device: &ash::Device,
    command_pool: vk::CommandPool,
    graphics_queue: vk::Queue,
    descriptor_pool: vk::DescriptorPool,
    descriptor_set_layout: vk::DescriptorSetLayout,
    frame_ubo_buffers: &[vk::Buffer; MAX_FRAMES_IN_FLIGHT],
    size: u32,
    packed_faces_rgba: &[u8],
) -> Result<VulkanCubemap, RendererError> {
    let (image, memory, view) = create_and_upload_cubemap_image(
        instance,
        physical_device,
        device,
        command_pool,
        graphics_queue,
        size,
        packed_faces_rgba,
    )?;

    let sampler_info = vk::SamplerCreateInfo::default()
        .mag_filter(vk::Filter::LINEAR)
        .min_filter(vk::Filter::LINEAR)
        .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
        .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .min_lod(0.0)
        // Expose the prefiltered IBL chain (B-090) to roughness-based lookups.
        .max_lod((ibl_mip_count(size) - 1) as f32)
        .anisotropy_enable(false)
        .max_anisotropy(1.0);
    let sampler = unsafe { device.create_sampler(&sampler_info, None)? };

    let ds_layouts = [descriptor_set_layout; MAX_FRAMES_IN_FLIGHT];
    let ds_alloc = vk::DescriptorSetAllocateInfo::default()
        .descriptor_pool(descriptor_pool)
        .set_layouts(&ds_layouts);
    let ds_vec = unsafe { device.allocate_descriptor_sets(&ds_alloc)? };
    let descriptor_sets = [ds_vec[0], ds_vec[1]];

    update_skybox_descriptor_sets(device, &descriptor_sets, view, sampler, frame_ubo_buffers);

    Ok(VulkanCubemap {
        image,
        memory,
        view,
        sampler,
        descriptor_sets,
        mip_levels: ibl_mip_count(size),
    })
}

#[derive(Clone)]
struct DecodedRgba {
    width: u32,
    height: u32,
    pixels: Vec<u8>,
}

fn decode_scene_images_parallel(images: &[crate::common::ImageBlob]) -> Vec<Option<DecodedRgba>> {
    if images.is_empty() {
        return Vec::new();
    }
    let decode_one = |blob: &crate::common::ImageBlob| -> Option<DecodedRgba> {
        let decoded = decode_image_blob(blob);
        match decoded {
            Ok(img) => {
                let rgba = img.to_rgba8();
                let (width, height) = rgba.dimensions();
                let pixels = rgba.into_raw();
                if width == 0 || height == 0 || pixels.is_empty() {
                    eprintln!(
                        "Warning: skipping degenerate {}x{} texture '{}'",
                        width, height, blob.name
                    );
                    return None;
                }
                Some(DecodedRgba {
                    width,
                    height,
                    pixels,
                })
            }
            Err(e) => {
                eprintln!(
                    "Warning: skipping unreadable texture '{}': {}",
                    blob.name, e
                );
                None
            }
        }
    };

    if images.len() == 1 {
        return vec![decode_one(&images[0])];
    }

    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(images.len())
        .max(1);
    let next_idx = AtomicUsize::new(0);
    let mut results: Vec<Option<DecodedRgba>> = (0..images.len()).map(|_| None).collect();

    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(workers);
        for _ in 0..workers {
            handles.push(s.spawn(|| {
                let mut local = Vec::new();
                loop {
                    let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                    if idx >= images.len() {
                        break;
                    }
                    local.push((idx, decode_one(&images[idx])));
                }
                local
            }));
        }
        for h in handles {
            if let Ok(local) = h.join() {
                for (idx, item) in local {
                    results[idx] = item;
                }
            }
        }
    });

    results
}

/// Binding of the local shadow cube-array sampler in the lit descriptor set
/// (set 0). Bindings 0..6 are already allocated; this is the next free slot.
pub(crate) const LOCAL_SHADOW_BINDING: u32 = 7;
pub(crate) const HEIGHT_TEXTURE_BINDING: u32 = 8;

#[allow(clippy::too_many_arguments)]
fn write_pbr_descriptor_sets(
    device: &ash::Device,
    descriptor_sets: &[vk::DescriptorSet; MAX_FRAMES_IN_FLIGHT],
    shared_sampler: vk::Sampler,
    shadow_view: vk::ImageView,
    shadow_sampler: vk::Sampler,
    albedo_view: vk::ImageView,
    normal_view: vk::ImageView,
    roughness_view: vk::ImageView,
    metallic_view: vk::ImageView,
    height_view: vk::ImageView,
    frame_ubo_buffers: &[vk::Buffer; MAX_FRAMES_IN_FLIGHT],
    material_ubo: vk::Buffer,
    local_shadow_view: vk::ImageView,
    local_shadow_sampler: vk::Sampler,
) {
    let albedo_info = [vk::DescriptorImageInfo::default()
        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .image_view(albedo_view)
        .sampler(shared_sampler)];
    let shadow_info = [vk::DescriptorImageInfo::default()
        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .image_view(shadow_view)
        .sampler(shadow_sampler)];
    let normal_info = [vk::DescriptorImageInfo::default()
        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .image_view(normal_view)
        .sampler(shared_sampler)];
    let rough_info = [vk::DescriptorImageInfo::default()
        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .image_view(roughness_view)
        .sampler(shared_sampler)];
    let metal_info = [vk::DescriptorImageInfo::default()
        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .image_view(metallic_view)
        .sampler(shared_sampler)];
    let height_info = [vk::DescriptorImageInfo::default()
        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .image_view(height_view)
        .sampler(shared_sampler)];
    let mat_ubo_info = [vk::DescriptorBufferInfo::default()
        .buffer(material_ubo)
        .offset(0)
        .range(std::mem::size_of::<MaterialUniforms>() as vk::DeviceSize)];
    let local_shadow_info = [vk::DescriptorImageInfo::default()
        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .image_view(local_shadow_view)
        .sampler(local_shadow_sampler)];

    for i in 0..MAX_FRAMES_IN_FLIGHT {
        let ubo_info = [vk::DescriptorBufferInfo::default()
            .buffer(frame_ubo_buffers[i])
            .offset(0)
            .range(std::mem::size_of::<FrameUniforms>() as vk::DeviceSize)];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(descriptor_sets[i])
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&albedo_info),
            vk::WriteDescriptorSet::default()
                .dst_set(descriptor_sets[i])
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&shadow_info),
            vk::WriteDescriptorSet::default()
                .dst_set(descriptor_sets[i])
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .buffer_info(&ubo_info),
            vk::WriteDescriptorSet::default()
                .dst_set(descriptor_sets[i])
                .dst_binding(3)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&normal_info),
            vk::WriteDescriptorSet::default()
                .dst_set(descriptor_sets[i])
                .dst_binding(4)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&rough_info),
            vk::WriteDescriptorSet::default()
                .dst_set(descriptor_sets[i])
                .dst_binding(5)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&metal_info),
            vk::WriteDescriptorSet::default()
                .dst_set(descriptor_sets[i])
                .dst_binding(6)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .buffer_info(&mat_ubo_info),
            vk::WriteDescriptorSet::default()
                .dst_set(descriptor_sets[i])
                .dst_binding(LOCAL_SHADOW_BINDING)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&local_shadow_info),
            vk::WriteDescriptorSet::default()
                .dst_set(descriptor_sets[i])
                .dst_binding(HEIGHT_TEXTURE_BINDING)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&height_info),
        ];
        unsafe { device.update_descriptor_sets(&writes, &[]) };
    }
}

fn upload_raw_texture_images(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    device: &ash::Device,
    command_pool: vk::CommandPool,
    graphics_queue: vk::Queue,
    inputs: &[DecodedRgba],
) -> Result<Vec<(vk::Image, vk::DeviceMemory, vk::ImageView)>, RendererError> {
    let format = vk::Format::R8G8B8A8_UNORM;
    let mut out = Vec::with_capacity(inputs.len());
    for tex in inputs {
        let image_size = tex.pixels.len() as vk::DeviceSize;
        let (staging_buf, staging_mem) = create_buffer(
            instance,
            physical_device,
            device,
            image_size,
            vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        unsafe {
            let ptr = device.map_memory(staging_mem, 0, image_size, vk::MemoryMapFlags::empty())?
                as *mut u8;
            std::ptr::copy_nonoverlapping(tex.pixels.as_ptr(), ptr, tex.pixels.len());
            device.unmap_memory(staging_mem);
        }
        let img_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .extent(vk::Extent3D {
                width: tex.width,
                height: tex.height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .format(format)
            .tiling(vk::ImageTiling::OPTIMAL)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .samples(vk::SampleCountFlags::TYPE_1);
        let image = unsafe { device.create_image(&img_info, None)? };
        let req = unsafe { device.get_image_memory_requirements(image) };
        let mem_type = find_memory_type(
            instance,
            physical_device,
            req.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type);
        let memory = unsafe { device.allocate_memory(&alloc, None)? };
        unsafe { device.bind_image_memory(image, memory, 0)? };

        let cmd = begin_single_time_commands(device, command_pool)?;
        record_texture_upload_and_mips(device, cmd, staging_buf, image, tex.width, tex.height, 1);
        end_single_time_commands(device, command_pool, graphics_queue, cmd)?;
        unsafe {
            device.destroy_buffer(staging_buf, None);
            device.free_memory(staging_mem, None);
        }
        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        let view = unsafe { device.create_image_view(&view_info, None)? };
        out.push((image, memory, view));
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn upload_rgba_textures_batch(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    device: &ash::Device,
    command_pool: vk::CommandPool,
    graphics_queue: vk::Queue,
    descriptor_pool: vk::DescriptorPool,
    descriptor_set_layout: vk::DescriptorSetLayout,
    shared_sampler: vk::Sampler,
    shadow_view: vk::ImageView,
    shadow_sampler: vk::Sampler,
    default_normal_view: vk::ImageView,
    default_material_ubo: vk::Buffer,
    frame_ubo_buffers: &[vk::Buffer; MAX_FRAMES_IN_FLIGHT],
    local_shadow_view: vk::ImageView,
    local_shadow_sampler: vk::Sampler,
    inputs: &[DecodedRgba],
    color_spaces: &[TextureColorSpace],
) -> Result<Vec<VulkanTexture>, RendererError> {
    if inputs.is_empty() {
        return Ok(Vec::new());
    }
    debug_assert_eq!(inputs.len(), color_spaces.len());

    let srgb_props = unsafe {
        instance.get_physical_device_format_properties(physical_device, vk::Format::R8G8B8A8_SRGB)
    };
    let srgb_linear_blit = srgb_props
        .optimal_tiling_features
        .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR);
    let unorm_props = unsafe {
        instance.get_physical_device_format_properties(physical_device, vk::Format::R8G8B8A8_UNORM)
    };
    let unorm_linear_blit = unorm_props
        .optimal_tiling_features
        .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR);

    struct PendingTexture {
        width: u32,
        height: u32,
        mip_levels: u32,
        format: vk::Format,
        staging_buf: vk::Buffer,
        staging_mem: vk::DeviceMemory,
        image: vk::Image,
        memory: vk::DeviceMemory,
    }

    let mut pending = Vec::with_capacity(inputs.len());
    for (tex, &cs) in inputs.iter().zip(color_spaces.iter()) {
        let format = cs.vk_format();
        let supports_linear_blit = match cs {
            TextureColorSpace::Srgb => srgb_linear_blit,
            TextureColorSpace::Linear => unorm_linear_blit,
        };
        let image_size = tex.pixels.len() as vk::DeviceSize;
        let (staging_buf, staging_mem) = create_buffer(
            instance,
            physical_device,
            device,
            image_size,
            vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        unsafe {
            let ptr = device.map_memory(staging_mem, 0, image_size, vk::MemoryMapFlags::empty())?
                as *mut u8;
            std::ptr::copy_nonoverlapping(tex.pixels.as_ptr(), ptr, tex.pixels.len());
            device.unmap_memory(staging_mem);
        }

        let mip_levels = if supports_linear_blit {
            ((tex.width.max(tex.height).max(1) as f32).log2().floor() as u32 + 1).max(1)
        } else {
            1
        };

        let image_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .extent(vk::Extent3D {
                width: tex.width,
                height: tex.height,
                depth: 1,
            })
            .mip_levels(mip_levels)
            .array_layers(1)
            .format(format)
            .tiling(vk::ImageTiling::OPTIMAL)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .usage(
                vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::TRANSFER_DST
                    | vk::ImageUsageFlags::SAMPLED,
            )
            .samples(vk::SampleCountFlags::TYPE_1)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let image = unsafe { device.create_image(&image_info, None)? };
        let req = unsafe { device.get_image_memory_requirements(image) };
        let mem_type = find_memory_type(
            instance,
            physical_device,
            req.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type);
        let memory = unsafe { device.allocate_memory(&alloc, None)? };
        unsafe { device.bind_image_memory(image, memory, 0)? };

        pending.push(PendingTexture {
            width: tex.width,
            height: tex.height,
            mip_levels,
            format,
            staging_buf,
            staging_mem,
            image,
            memory,
        });
    }

    let cmd = begin_single_time_commands(device, command_pool)?;
    for p in &pending {
        record_texture_upload_and_mips(
            device,
            cmd,
            p.staging_buf,
            p.image,
            p.width,
            p.height,
            p.mip_levels,
        );
    }
    end_single_time_commands(device, command_pool, graphics_queue, cmd)?;

    let mut out = Vec::with_capacity(pending.len());
    let ds_layouts = [descriptor_set_layout; MAX_FRAMES_IN_FLIGHT];

    for p in pending {
        unsafe {
            device.destroy_buffer(p.staging_buf, None);
            device.free_memory(p.staging_mem, None);
        }

        let view_info = vk::ImageViewCreateInfo::default()
            .image(p.image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(p.format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: p.mip_levels,
                base_array_layer: 0,
                layer_count: 1,
            });
        let view = unsafe { device.create_image_view(&view_info, None)? };

        let ds_alloc = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(descriptor_pool)
            .set_layouts(&ds_layouts);
        let ds_vec = unsafe { device.allocate_descriptor_sets(&ds_alloc)? };
        let descriptor_sets = [ds_vec[0], ds_vec[1]];

        write_pbr_descriptor_sets(
            device,
            &descriptor_sets,
            shared_sampler,
            shadow_view,
            shadow_sampler,
            view,
            default_normal_view,
            view,
            view,
            view,
            frame_ubo_buffers,
            default_material_ubo,
            local_shadow_view,
            local_shadow_sampler,
        );

        out.push(VulkanTexture {
            image: p.image,
            memory: p.memory,
            view,
            descriptor_sets,
        });
    }

    Ok(out)
}

fn record_texture_upload_and_mips(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    staging_buffer: vk::Buffer,
    image: vk::Image,
    width: u32,
    height: u32,
    mip_levels: u32,
) {
    let to_dst = vk::ImageMemoryBarrier::default()
        .old_layout(vk::ImageLayout::UNDEFINED)
        .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: mip_levels,
            base_array_layer: 0,
            layer_count: 1,
        })
        .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE);

    unsafe {
        device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[to_dst],
        );
    }

    let region = vk::BufferImageCopy::default()
        .image_subresource(vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        })
        .image_extent(vk::Extent3D {
            width,
            height,
            depth: 1,
        });
    unsafe {
        device.cmd_copy_buffer_to_image(
            cmd,
            staging_buffer,
            image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[region],
        );
    }

    let mut mip_w = width as i32;
    let mut mip_h = height as i32;
    for level in 1..mip_levels {
        let to_src = vk::ImageMemoryBarrier::default()
            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: level - 1,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            })
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ);

        unsafe {
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_src],
            );
        }

        let next_w = (mip_w / 2).max(1);
        let next_h = (mip_h / 2).max(1);
        let blit = vk::ImageBlit::default()
            .src_offsets([
                vk::Offset3D { x: 0, y: 0, z: 0 },
                vk::Offset3D {
                    x: mip_w,
                    y: mip_h,
                    z: 1,
                },
            ])
            .src_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: level - 1,
                base_array_layer: 0,
                layer_count: 1,
            })
            .dst_offsets([
                vk::Offset3D { x: 0, y: 0, z: 0 },
                vk::Offset3D {
                    x: next_w,
                    y: next_h,
                    z: 1,
                },
            ])
            .dst_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: level,
                base_array_layer: 0,
                layer_count: 1,
            });

        unsafe {
            device.cmd_blit_image(
                cmd,
                image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[blit],
                vk::Filter::LINEAR,
            );
        }

        let to_shader = vk::ImageMemoryBarrier::default()
            .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: level - 1,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            })
            .src_access_mask(vk::AccessFlags::TRANSFER_READ)
            .dst_access_mask(vk::AccessFlags::SHADER_READ);

        unsafe {
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_shader],
            );
        }

        mip_w = next_w;
        mip_h = next_h;
    }

    let last_to_shader = vk::ImageMemoryBarrier::default()
        .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
        .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: mip_levels - 1,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        })
        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
        .dst_access_mask(vk::AccessFlags::SHADER_READ);

    unsafe {
        device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::FRAGMENT_SHADER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[last_to_shader],
        );
    }
}

// ---------------------------------------------------------------------------
// C FFI exports
// ---------------------------------------------------------------------------

macro_rules! ffi_ref {
    ($ty:ty, $kind:expr, $handle:expr) => {
        crate::ffi_handles::get_ptr::<$ty>($handle, $kind).map(|ptr| unsafe { &*ptr })
    };
}

macro_rules! ffi_mut {
    ($ty:ty, $kind:expr, $handle:expr) => {
        crate::ffi_handles::get_mut_ptr::<$ty>($handle, $kind).map(|ptr| unsafe { &mut *ptr })
    };
}

#[cfg(feature = "sqlite")]
#[no_mangle]
pub extern "C" fn create_renderer_from_db_loader(dbloader: u64, display: u64) -> u64 {
    let (Some(dbloader), Some(display)) = (
        crate::ffi_handles::get_ptr::<DBLoader>(dbloader, crate::ffi_handles::DB_LOADER),
        crate::ffi_handles::get_ptr::<Display>(display, crate::ffi_handles::DISPLAY),
    ) else {
        return 0;
    };
    let dbloader = unsafe { &*dbloader };
    let display = unsafe { &*display };
    let scene = dbloader
        .load_scene()
        .expect("Unable to load scene from SQLite");
    let renderer = Renderer::new(display, scene).expect("Unable to create renderer");
    crate::ffi_handles::insert(crate::ffi_handles::RENDERER, renderer)
}

#[cfg(not(feature = "sqlite"))]
#[no_mangle]
pub extern "C" fn create_renderer_from_db_loader(_dbloader: u64, _display: u64) -> u64 {
    panic!("The SQLite feature is not enabled");
}

unsafe fn renderer_from_scene_file<F>(
    file: *const libc::c_char,
    display_handle: u64,
    kind: &str,
    load: F,
) -> u64
where
    F: FnOnce(String) -> Result<Scene, crate::scene::SceneError>,
{
    let Some(display) =
        crate::ffi_handles::get_ptr::<Display>(display_handle, crate::ffi_handles::DISPLAY)
    else {
        return 0;
    };
    let display = unsafe { &*display };
    let filename = unsafe { crate::cstr_to_string(file, "file") };
    let scene = load(filename.clone())
        .unwrap_or_else(|e| panic!("Unable to load {} {}: {:?}", kind, filename, e));
    let renderer = Renderer::new(display, scene).expect("Unable to create renderer");
    crate::ffi_handles::insert(crate::ffi_handles::RENDERER, renderer)
}

#[no_mangle]
/// # Safety
/// `file` must point to a valid NUL-terminated C string.
pub unsafe extern "C" fn create_renderer_from_compressed_binary(
    file: *const libc::c_char,
    display: u64,
) -> u64 {
    unsafe {
        renderer_from_scene_file(
            file,
            display,
            "compressed binary file",
            Scene::from_compressed_binary_file,
        )
    }
}

#[no_mangle]
/// # Safety
/// `file` must point to a valid NUL-terminated C string.
pub unsafe extern "C" fn create_renderer_from_binary(
    file: *const libc::c_char,
    display: u64,
) -> u64 {
    unsafe { renderer_from_scene_file(file, display, "binary file", Scene::from_binary_file) }
}

/// `extern Renderer create_renderer_from_obj(const char* filename, Display display);`
#[no_mangle]
/// # Safety
/// `file` must point to a valid NUL-terminated C string.
pub unsafe extern "C" fn create_renderer_from_obj(file: *const libc::c_char, display: u64) -> u64 {
    unsafe { renderer_from_scene_file(file, display, "OBJ file", Scene::from_obj_file) }
}

/// `extern void renderer_set_skybox_enabled(Renderer renderer, bool enabled);`
#[no_mangle]
pub extern "C" fn renderer_set_skybox_enabled(renderer: u64, enabled: bool) {
    if let Some(renderer) = ffi_ref!(Renderer, crate::ffi_handles::RENDERER, renderer) {
        renderer.set_skybox_enabled(enabled);
    }
}

/// `extern bool renderer_is_skybox_enabled(Renderer renderer);`
#[no_mangle]
pub extern "C" fn renderer_is_skybox_enabled(renderer: u64) -> bool {
    crate::ffi_handles::with(
        renderer,
        crate::ffi_handles::RENDERER,
        Renderer::is_skybox_enabled,
    )
    .unwrap_or(false)
}

/// `extern void renderer_set_shadows_enabled(Renderer renderer, bool enabled);`
#[no_mangle]
pub extern "C" fn renderer_set_shadows_enabled(renderer: u64, enabled: bool) {
    if let Some(renderer) = ffi_ref!(Renderer, crate::ffi_handles::RENDERER, renderer) {
        renderer.set_shadows_enabled(enabled);
    }
}

/// `extern bool renderer_is_shadows_enabled(Renderer renderer);`
#[no_mangle]
pub extern "C" fn renderer_is_shadows_enabled(renderer: u64) -> bool {
    crate::ffi_handles::with(
        renderer,
        crate::ffi_handles::RENDERER,
        Renderer::is_shadows_enabled,
    )
    .unwrap_or(false)
}

/// `extern void renderer_set_reflections_enabled(Renderer renderer, bool enabled);`
#[no_mangle]
pub extern "C" fn renderer_set_reflections_enabled(renderer: u64, enabled: bool) {
    if let Some(renderer) = ffi_ref!(Renderer, crate::ffi_handles::RENDERER, renderer) {
        renderer.set_reflections_enabled(enabled);
    }
}

/// `extern bool renderer_is_reflections_enabled(Renderer renderer);`
#[no_mangle]
pub extern "C" fn renderer_is_reflections_enabled(renderer: u64) -> bool {
    crate::ffi_handles::with(
        renderer,
        crate::ffi_handles::RENDERER,
        Renderer::is_reflections_enabled,
    )
    .unwrap_or(false)
}

/// `extern void renderer_set_ray_tracing_enabled(Renderer renderer, bool enabled);`
#[no_mangle]
pub extern "C" fn renderer_set_ray_tracing_enabled(renderer: u64, enabled: bool) {
    if let Some(renderer) = ffi_ref!(Renderer, crate::ffi_handles::RENDERER, renderer) {
        renderer.set_ray_tracing_enabled(enabled);
    }
}

/// `extern bool renderer_is_ray_tracing_enabled(Renderer renderer);`
#[no_mangle]
pub extern "C" fn renderer_is_ray_tracing_enabled(renderer: u64) -> bool {
    crate::ffi_handles::with(
        renderer,
        crate::ffi_handles::RENDERER,
        Renderer::is_ray_tracing_enabled,
    )
    .unwrap_or(false)
}

/// `extern void renderer_set_local_lights_enabled(Renderer renderer, bool enabled);`
#[no_mangle]
pub extern "C" fn renderer_set_local_lights_enabled(renderer: u64, enabled: bool) {
    if let Some(renderer) = ffi_ref!(Renderer, crate::ffi_handles::RENDERER, renderer) {
        renderer.set_local_lights_enabled(enabled);
    }
}

/// `extern bool renderer_is_local_lights_enabled(Renderer renderer);`
#[no_mangle]
pub extern "C" fn renderer_is_local_lights_enabled(renderer: u64) -> bool {
    crate::ffi_handles::with(
        renderer,
        crate::ffi_handles::RENDERER,
        Renderer::is_local_lights_enabled,
    )
    .unwrap_or(false)
}

/// `extern int renderer_add_point_light(Renderer renderer, float x, float y, float z, float r, float g, float b, float intensity, float range);`
/// Returns the light id (>= 0) or -1 when the light array is full.
#[no_mangle]
pub extern "C" fn renderer_add_point_light(
    renderer: u64,
    x: libc::c_float,
    y: libc::c_float,
    z: libc::c_float,
    r: libc::c_float,
    g: libc::c_float,
    b: libc::c_float,
    intensity: libc::c_float,
    range: libc::c_float,
) -> libc::c_int {
    match ffi_ref!(Renderer, crate::ffi_handles::RENDERER, renderer) {
        Some(renderer) => renderer
            .add_point_light(Vec3::new(x, y, z), [r, g, b], intensity, range)
            .map_or(-1, |id| id as libc::c_int),
        None => -1,
    }
}

/// `extern int renderer_add_spot_light(Renderer renderer, float x, float y, float z, float r, float g, float b, float intensity, float range, float dx, float dy, float dz, float inner_cone, float outer_cone);`
/// Returns the light id (>= 0) or -1 when the light array is full.
#[no_mangle]
pub extern "C" fn renderer_add_spot_light(
    renderer: u64,
    x: libc::c_float,
    y: libc::c_float,
    z: libc::c_float,
    r: libc::c_float,
    g: libc::c_float,
    b: libc::c_float,
    intensity: libc::c_float,
    range: libc::c_float,
    dx: libc::c_float,
    dy: libc::c_float,
    dz: libc::c_float,
    inner_cone: libc::c_float,
    outer_cone: libc::c_float,
) -> libc::c_int {
    match ffi_ref!(Renderer, crate::ffi_handles::RENDERER, renderer) {
        Some(renderer) => renderer
            .add_spot_light(
                Vec3::new(x, y, z),
                [r, g, b],
                intensity,
                range,
                Vec3::new(dx, dy, dz),
                inner_cone,
                outer_cone,
            )
            .map_or(-1, |id| id as libc::c_int),
        None => -1,
    }
}

/// `extern bool renderer_remove_light(Renderer renderer, int light_id);`
#[no_mangle]
pub extern "C" fn renderer_remove_light(renderer: u64, light_id: libc::c_int) -> bool {
    match ffi_ref!(Renderer, crate::ffi_handles::RENDERER, renderer) {
        Some(renderer) if light_id >= 0 => renderer.remove_light(light_id as usize),
        _ => false,
    }
}

/// `extern bool renderer_set_light_transform(Renderer renderer, int light_id, float x, float y, float z, float dx, float dy, float dz);`
#[no_mangle]
pub extern "C" fn renderer_set_light_transform(
    renderer: u64,
    light_id: libc::c_int,
    x: libc::c_float,
    y: libc::c_float,
    z: libc::c_float,
    dx: libc::c_float,
    dy: libc::c_float,
    dz: libc::c_float,
) -> bool {
    match ffi_ref!(Renderer, crate::ffi_handles::RENDERER, renderer) {
        Some(renderer) if light_id >= 0 => renderer.set_light_transform(
            light_id as usize,
            Vec3::new(x, y, z),
            Vec3::new(dx, dy, dz),
        ),
        _ => false,
    }
}

/// `extern int renderer_light_count(Renderer renderer);`
#[no_mangle]
pub extern "C" fn renderer_light_count(renderer: u64) -> libc::c_int {
    match ffi_ref!(Renderer, crate::ffi_handles::RENDERER, renderer) {
        Some(renderer) => renderer.light_count() as libc::c_int,
        None => -1,
    }
}

/// `extern void renderer_set_shadow_cascades(Renderer renderer, int cascades);`
#[no_mangle]
pub extern "C" fn renderer_set_shadow_cascades(renderer: u64, cascades: libc::c_int) {
    if let Some(renderer) = ffi_ref!(Renderer, crate::ffi_handles::RENDERER, renderer) {
        renderer.set_shadow_cascades(cascades.max(1) as u32);
    }
}

/// `extern int renderer_shadow_cascade_count(Renderer renderer);`
#[no_mangle]
pub extern "C" fn renderer_shadow_cascade_count(renderer: u64) -> libc::c_int {
    match ffi_ref!(Renderer, crate::ffi_handles::RENDERER, renderer) {
        Some(renderer) => renderer.shadow_cascade_count() as libc::c_int,
        None => -1,
    }
}

/// `extern void renderer_set_tonemapping_enabled(Renderer renderer, bool enabled);`
#[no_mangle]
pub extern "C" fn renderer_set_tonemapping_enabled(renderer: u64, enabled: bool) {
    if let Some(renderer) = ffi_ref!(Renderer, crate::ffi_handles::RENDERER, renderer) {
        renderer.set_tonemapping_enabled(enabled);
    }
}

/// `extern bool renderer_is_tonemapping_enabled(Renderer renderer);`
#[no_mangle]
pub extern "C" fn renderer_is_tonemapping_enabled(renderer: u64) -> bool {
    crate::ffi_handles::with(
        renderer,
        crate::ffi_handles::RENDERER,
        Renderer::is_tonemapping_enabled,
    )
    .unwrap_or(false)
}

/// `extern void renderer_set_post_chain(Renderer renderer, const char* passes);`
///
/// `passes` is a comma-separated ordered list of pass names (`lit`, `ssr`,
/// `bloom`, `tonemap`, `ui`). Unknown names are ignored, `lit` is always
/// included, and an empty/NULL string restores the default chain (B-091).
#[no_mangle]
/// # Safety
/// `passes` must be NULL or point to a valid NUL-terminated C string.
pub unsafe extern "C" fn renderer_set_post_chain(
    renderer: u64,
    passes: *const libc::c_char,
) {
    if let Some(renderer) = ffi_ref!(Renderer, crate::ffi_handles::RENDERER, renderer) {
        if passes.is_null() {
            renderer.set_post_chain(&[]);
            return;
        }
        let names = unsafe { crate::cstr_to_string(passes, "passes") };
        let chain: Vec<PassNode> = names
            .split(',')
            .filter_map(PostPass::from_name)
            .map(PassNode::new)
            .collect();
        renderer.set_post_chain(&chain);
    }
}

/// `extern bool renderer_set_post_pass_enabled(Renderer renderer, const char* pass, bool enabled);`
#[no_mangle]
/// # Safety
/// `pass` must point to a valid NUL-terminated C string.
pub unsafe extern "C" fn renderer_set_post_pass_enabled(
    renderer: u64,
    pass: *const libc::c_char,
    enabled: bool,
) -> bool {
    if pass.is_null() {
        return false;
    }
    let Some(name) = PostPass::from_name(&unsafe { crate::cstr_to_string(pass, "pass") }) else {
        return false;
    };
    crate::ffi_handles::with(renderer, crate::ffi_handles::RENDERER, |r: &Renderer| {
        r.set_post_pass_enabled(name, enabled)
    })
    .unwrap_or(false)
}

/// `extern bool renderer_is_post_pass_enabled(Renderer renderer, const char* pass);`
#[no_mangle]
/// # Safety
/// `pass` must point to a valid NUL-terminated C string.
pub unsafe extern "C" fn renderer_is_post_pass_enabled(
    renderer: u64,
    pass: *const libc::c_char,
) -> bool {
    if pass.is_null() {
        return false;
    }
    let Some(name) = PostPass::from_name(&unsafe { crate::cstr_to_string(pass, "pass") }) else {
        return false;
    };
    crate::ffi_handles::with(renderer, crate::ffi_handles::RENDERER, |r: &Renderer| {
        r.is_post_pass_enabled(name)
    })
    .unwrap_or(false)
}

/// `extern int renderer_post_pass_count(Renderer renderer);`
///
/// Number of compositor passes that ran in the last frame (B-091).
#[no_mangle]
pub extern "C" fn renderer_post_pass_count(renderer: u64) -> libc::c_int {
    crate::ffi_handles::with(renderer, crate::ffi_handles::RENDERER, |r: &Renderer| {
        r.stats().post_passes.len() as libc::c_int
    })
    .unwrap_or(0)
}

/// `extern int renderer_add_reflection_probe(Renderer renderer, float x, float y, float z, float radius);`
/// Returns the probe id (>= 0) or -1 on failure.
#[no_mangle]
pub extern "C" fn renderer_add_reflection_probe(
    renderer: u64,
    x: libc::c_float,
    y: libc::c_float,
    z: libc::c_float,
    radius: libc::c_float,
) -> libc::c_int {
    match ffi_ref!(Renderer, crate::ffi_handles::RENDERER, renderer) {
        Some(renderer) => renderer
            .add_reflection_probe(Vec3::new(x, y, z), radius)
            .map_or(-1, |id| id.index() as libc::c_int),
        None => -1,
    }
}

/// `extern bool renderer_remove_reflection_probe(Renderer renderer, int probe_id);`
#[no_mangle]
pub extern "C" fn renderer_remove_reflection_probe(renderer: u64, probe_id: libc::c_int) -> bool {
    match ffi_ref!(Renderer, crate::ffi_handles::RENDERER, renderer) {
        Some(renderer) if probe_id >= 0 => {
            renderer.remove_reflection_probe(ReflectionProbeId(probe_id as usize))
        }
        _ => false,
    }
}

/// `extern bool renderer_bake_reflection_probes(Renderer renderer, unsigned long long shader, unsigned long long camera);`
#[no_mangle]
pub extern "C" fn renderer_bake_reflection_probes(renderer: u64, shader: u64, camera: u64) -> bool {
    let (Some(renderer), Some(shader), Some(camera)) = (
        ffi_ref!(Renderer, crate::ffi_handles::RENDERER, renderer),
        ffi_ref!(Shader, crate::ffi_handles::SHADER, shader),
        ffi_ref!(Camera, crate::ffi_handles::CAMERA, camera),
    ) else {
        return false;
    };
    renderer.bake_reflection_probes(shader, camera).is_ok()
}

/// `extern int renderer_reflection_probe_count(Renderer renderer);`
#[no_mangle]
pub extern "C" fn renderer_reflection_probe_count(renderer: u64) -> libc::c_int {
    match ffi_ref!(Renderer, crate::ffi_handles::RENDERER, renderer) {
        Some(renderer) => renderer.stats().reflection_probes as libc::c_int,
        None => -1,
    }
}

/// `extern void renderer_set_auto_instancing_enabled(Renderer renderer, bool enabled);`
#[no_mangle]
pub extern "C" fn renderer_set_auto_instancing_enabled(renderer: u64, enabled: bool) {
    if let Some(renderer) = ffi_ref!(Renderer, crate::ffi_handles::RENDERER, renderer) {
        renderer.set_auto_instancing_enabled(enabled);
    }
}

/// `extern bool renderer_is_auto_instancing_enabled(Renderer renderer);`
#[no_mangle]
pub extern "C" fn renderer_is_auto_instancing_enabled(renderer: u64) -> bool {
    crate::ffi_handles::with(
        renderer,
        crate::ffi_handles::RENDERER,
        Renderer::is_auto_instancing_enabled,
    )
    .unwrap_or(false)
}

/// `extern void renderer_set_forward_plus_enabled(Renderer renderer, bool enabled);`
#[no_mangle]
pub extern "C" fn renderer_set_forward_plus_enabled(renderer: u64, enabled: bool) {
    if let Some(renderer) = ffi_ref!(Renderer, crate::ffi_handles::RENDERER, renderer) {
        renderer.set_forward_plus_enabled(enabled);
    }
}

/// `extern bool renderer_is_forward_plus_enabled(Renderer renderer);`
#[no_mangle]
pub extern "C" fn renderer_is_forward_plus_enabled(renderer: u64) -> bool {
    crate::ffi_handles::with(
        renderer,
        crate::ffi_handles::RENDERER,
        Renderer::is_forward_plus_enabled,
    )
    .unwrap_or(false)
}

/// `extern bool renderer_is_ray_tracing_supported(Renderer renderer);
#[no_mangle]
pub extern "C" fn renderer_is_ray_tracing_supported(renderer: u64) -> bool {
    crate::ffi_handles::with(
        renderer,
        crate::ffi_handles::RENDERER,
        Renderer::is_ray_tracing_supported,
    )
    .unwrap_or(false)
}

#[inline]
fn opt_texture_id(index: libc::c_int, generation: libc::c_int) -> Option<TextureId> {
    if index < 0 || generation < 0 {
        None
    } else {
        Some(TextureId {
            index: index as u32,
            generation: generation as u32,
        })
    }
}

#[inline]
fn opt_material_id(index: libc::c_int, generation: libc::c_int) -> Option<MaterialId> {
    if index < 0 || generation < 0 {
        None
    } else {
        Some(MaterialId {
            index: index as u32,
            generation: generation as u32,
        })
    }
}

#[inline]
fn opt_mesh_id(index: libc::c_int, generation: libc::c_int) -> Option<MeshId> {
    if index < 0 || generation < 0 {
        None
    } else {
        Some(MeshId {
            index: index as u32,
            generation: generation as u32,
        })
    }
}

#[inline]
fn decode_alpha_mode(alpha_mode: libc::c_int, alpha_cutoff: libc::c_float) -> AlphaMode {
    match alpha_mode {
        1 => AlphaMode::Mask(alpha_cutoff),
        2 => AlphaMode::Blend,
        _ => AlphaMode::Opaque,
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn build_material_desc_from_ffi(
    name: *const libc::c_char,
    diffuse_r: libc::c_float,
    diffuse_g: libc::c_float,
    diffuse_b: libc::c_float,
    metallic_factor: libc::c_float,
    roughness_factor: libc::c_float,
    opacity: libc::c_float,
    alpha_mode: libc::c_int,
    alpha_cutoff: libc::c_float,
    uv_scale_x: libc::c_float,
    uv_scale_y: libc::c_float,
    uv_offset_x: libc::c_float,
    uv_offset_y: libc::c_float,
    albedo_idx: libc::c_int,
    albedo_gen: libc::c_int,
    normal_idx: libc::c_int,
    normal_gen: libc::c_int,
    rough_idx: libc::c_int,
    rough_gen: libc::c_int,
    metal_idx: libc::c_int,
    metal_gen: libc::c_int,
) -> MaterialDesc {
    let name_str = if name.is_null() {
        String::new()
    } else {
        unsafe { crate::cstr_to_string(name, "name") }
    };
    MaterialDesc {
        name: name_str,
        diffuse: [diffuse_r, diffuse_g, diffuse_b],
        albedo_texture: opt_texture_id(albedo_idx, albedo_gen),
        normal_texture: opt_texture_id(normal_idx, normal_gen),
        roughness_texture: opt_texture_id(rough_idx, rough_gen),
        metallic_texture: opt_texture_id(metal_idx, metal_gen),
        height_texture: None,
        parallax_enabled: false,
        metallic_factor,
        roughness_factor,
        opacity,
        alpha_mode: decode_alpha_mode(alpha_mode, alpha_cutoff),
        uv_scale: [uv_scale_x, uv_scale_y],
        uv_offset: [uv_offset_x, uv_offset_y],
    }
}

/// Upload an RGBA8 GPU texture (`linear = false` for sRGB albedo, `linear = true` for
/// linear normal/roughness/metallic maps). Returns the texture slot index (`>= 0`) and
/// writes its generation to `out_generation` if non-null, or returns `-1` on error.
#[no_mangle]
/// # Safety
/// `name` must be a valid C string if non-null. `rgba` must reference `width * height * 4`
/// readable bytes. `out_generation` must be writable when non-null.
pub unsafe extern "C" fn renderer_upload_texture(
    renderer: u64,
    name: *const libc::c_char,
    rgba: *const libc::c_void,
    width: libc::c_int,
    height: libc::c_int,
    linear: bool,
    out_generation: *mut libc::c_int,
) -> libc::c_int {
    let Some(renderer) = (ffi_mut!(Renderer, crate::ffi_handles::RENDERER, renderer)) else {
        return -1;
    };
    if rgba.is_null() || width <= 0 || height <= 0 {
        return -1;
    }
    let Some(byte_len) = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(4))
    else {
        return -1;
    };
    let name_str = if name.is_null() {
        String::new()
    } else {
        unsafe { crate::cstr_to_string(name, "name") }
    };
    let pixels = unsafe { std::slice::from_raw_parts(rgba.cast::<u8>(), byte_len) };
    let color_space = if linear {
        TextureColorSpace::Linear
    } else {
        TextureColorSpace::Srgb
    };
    match renderer.upload_texture_with_color_space(
        name_str,
        pixels,
        width as u32,
        height as u32,
        color_space,
    ) {
        Ok(id) => {
            if !out_generation.is_null() {
                unsafe { *out_generation = id.generation() as libc::c_int };
            }
            id.index() as libc::c_int
        }
        Err(_) => -1,
    }
}

/// Remove a dynamically uploaded texture by generational handle. Returns `true` on success.
#[no_mangle]
pub extern "C" fn renderer_remove_texture(
    renderer: u64,
    index: libc::c_int,
    generation: libc::c_int,
) -> bool {
    let Some(renderer) = (ffi_mut!(Renderer, crate::ffi_handles::RENDERER, renderer)) else {
        return false;
    };
    let Some(id) = opt_texture_id(index, generation) else {
        return false;
    };
    renderer.remove_texture(id).is_ok()
}

/// Register a runtime PBR material. `alpha_mode`: `0 = Opaque`, `1 = Mask`, `2 = Blend`.
/// Texture indices `< 0` mean no texture bound for that slot.
/// Returns the material slot index (`>= 0`) and writes its generation to `out_generation`, or `-1` on error.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
/// # Safety
/// `name` must be a valid C string if non-null. `out_generation` must be writable when non-null.
pub unsafe extern "C" fn renderer_add_material(
    renderer: u64,
    name: *const libc::c_char,
    diffuse_r: libc::c_float,
    diffuse_g: libc::c_float,
    diffuse_b: libc::c_float,
    metallic_factor: libc::c_float,
    roughness_factor: libc::c_float,
    opacity: libc::c_float,
    alpha_mode: libc::c_int,
    alpha_cutoff: libc::c_float,
    uv_scale_x: libc::c_float,
    uv_scale_y: libc::c_float,
    uv_offset_x: libc::c_float,
    uv_offset_y: libc::c_float,
    albedo_idx: libc::c_int,
    albedo_gen: libc::c_int,
    normal_idx: libc::c_int,
    normal_gen: libc::c_int,
    rough_idx: libc::c_int,
    rough_gen: libc::c_int,
    metal_idx: libc::c_int,
    metal_gen: libc::c_int,
    out_generation: *mut libc::c_int,
) -> libc::c_int {
    let Some(renderer) = (ffi_mut!(Renderer, crate::ffi_handles::RENDERER, renderer)) else {
        return -1;
    };
    let desc = unsafe {
        build_material_desc_from_ffi(
            name,
            diffuse_r,
            diffuse_g,
            diffuse_b,
            metallic_factor,
            roughness_factor,
            opacity,
            alpha_mode,
            alpha_cutoff,
            uv_scale_x,
            uv_scale_y,
            uv_offset_x,
            uv_offset_y,
            albedo_idx,
            albedo_gen,
            normal_idx,
            normal_gen,
            rough_idx,
            rough_gen,
            metal_idx,
            metal_gen,
        )
    };
    match renderer.add_material(desc) {
        Ok(id) => {
            if !out_generation.is_null() {
                unsafe { *out_generation = id.generation() as libc::c_int };
            }
            id.index() as libc::c_int
        }
        Err(_) => -1,
    }
}

/// Update an existing live PBR material in place. Returns `true` on success.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
/// # Safety
/// `name` must be a valid C string if non-null.
pub unsafe extern "C" fn renderer_update_material(
    renderer: u64,
    id_index: libc::c_int,
    id_generation: libc::c_int,
    name: *const libc::c_char,
    diffuse_r: libc::c_float,
    diffuse_g: libc::c_float,
    diffuse_b: libc::c_float,
    metallic_factor: libc::c_float,
    roughness_factor: libc::c_float,
    opacity: libc::c_float,
    alpha_mode: libc::c_int,
    alpha_cutoff: libc::c_float,
    uv_scale_x: libc::c_float,
    uv_scale_y: libc::c_float,
    uv_offset_x: libc::c_float,
    uv_offset_y: libc::c_float,
    albedo_idx: libc::c_int,
    albedo_gen: libc::c_int,
    normal_idx: libc::c_int,
    normal_gen: libc::c_int,
    rough_idx: libc::c_int,
    rough_gen: libc::c_int,
    metal_idx: libc::c_int,
    metal_gen: libc::c_int,
) -> bool {
    let Some(renderer) = (ffi_mut!(Renderer, crate::ffi_handles::RENDERER, renderer)) else {
        return false;
    };
    let Some(id) = opt_material_id(id_index, id_generation) else {
        return false;
    };
    let desc = unsafe {
        build_material_desc_from_ffi(
            name,
            diffuse_r,
            diffuse_g,
            diffuse_b,
            metallic_factor,
            roughness_factor,
            opacity,
            alpha_mode,
            alpha_cutoff,
            uv_scale_x,
            uv_scale_y,
            uv_offset_x,
            uv_offset_y,
            albedo_idx,
            albedo_gen,
            normal_idx,
            normal_gen,
            rough_idx,
            rough_gen,
            metal_idx,
            metal_gen,
        )
    };
    renderer.update_material(id, desc).is_ok()
}

/// Remove a live PBR material by generational handle. Returns `true` on success.
#[no_mangle]
pub extern "C" fn renderer_remove_material(
    renderer: u64,
    index: libc::c_int,
    generation: libc::c_int,
) -> bool {
    let Some(renderer) = (ffi_mut!(Renderer, crate::ffi_handles::RENDERER, renderer)) else {
        return false;
    };
    let Some(id) = opt_material_id(index, generation) else {
        return false;
    };
    renderer.remove_material(id).is_ok()
}

/// Look up a live PBR material by name. Returns its slot index (`>= 0`) and writes
/// its generation to `out_generation` if non-null, or returns `-1` if not found.
#[no_mangle]
/// # Safety
/// `name` must be a valid C string when non-null. `out_generation` must be writable when non-null.
pub unsafe extern "C" fn renderer_material_id_by_name(
    renderer: u64,
    name: *const libc::c_char,
    out_generation: *mut libc::c_int,
) -> libc::c_int {
    let Some(renderer) = (ffi_ref!(Renderer, crate::ffi_handles::RENDERER, renderer)) else {
        return -1;
    };
    if name.is_null() {
        return -1;
    }
    let name_str = unsafe { crate::cstr_to_string(name, "name") };
    match renderer.material_id_by_name(&name_str) {
        Some(id) => {
            if !out_generation.is_null() {
                unsafe { *out_generation = id.generation() as libc::c_int };
            }
            id.index() as libc::c_int
        }
        None => -1,
    }
}

/// Assign a runtime PBR material to a live mesh. Pass `mat_index < 0` to clear.
#[no_mangle]
pub extern "C" fn renderer_set_mesh_material(
    renderer: u64,
    mesh_index: libc::c_int,
    mesh_gen: libc::c_int,
    mat_index: libc::c_int,
    mat_gen: libc::c_int,
) -> bool {
    let Some(renderer) = (ffi_mut!(Renderer, crate::ffi_handles::RENDERER, renderer)) else {
        return false;
    };
    let Some(mesh_id) = opt_mesh_id(mesh_index, mesh_gen) else {
        return false;
    };
    let mat_id = opt_material_id(mat_index, mat_gen);
    renderer.set_mesh_material(mesh_id, mat_id).is_ok()
}

/// Look up a live mesh by name. Returns its slot index (`>= 0`) and writes its
/// generation to `out_generation` if non-null, or returns `-1` if not found.
#[no_mangle]
/// # Safety
/// `name` must be a valid C string when non-null. `out_generation` must be writable when non-null.
pub unsafe extern "C" fn renderer_mesh_id_by_name(
    renderer: u64,
    name: *const libc::c_char,
    out_generation: *mut libc::c_int,
) -> libc::c_int {
    let Some(renderer) = (ffi_ref!(Renderer, crate::ffi_handles::RENDERER, renderer)) else {
        return -1;
    };
    if name.is_null() {
        return -1;
    }
    let name_str = unsafe { crate::cstr_to_string(name, "name") };
    match renderer.mesh_id_by_name(&name_str) {
        Some(id) => {
            if !out_generation.is_null() {
                unsafe { *out_generation = id.generation() as libc::c_int };
            }
            id.index() as libc::c_int
        }
        None => -1,
    }
}

/// Update a live mesh's transform from 16 column-major floats. Returns `true` on success.
#[no_mangle]
/// # Safety
/// `matrix_col_major` must point to 16 readable floats.
pub unsafe extern "C" fn renderer_set_mesh_transform(
    renderer: u64,
    mesh_index: libc::c_int,
    mesh_gen: libc::c_int,
    matrix_col_major: *const libc::c_float,
) -> bool {
    let Some(renderer) = (ffi_mut!(Renderer, crate::ffi_handles::RENDERER, renderer)) else {
        return false;
    };
    let Some(mesh_id) = opt_mesh_id(mesh_index, mesh_gen) else {
        return false;
    };
    if matrix_col_major.is_null() {
        return false;
    }
    let slice = unsafe { std::slice::from_raw_parts(matrix_col_major, 16) };
    let mat = Mat4::from_cols_slice(slice);
    renderer.set_mesh_transform(mesh_id, mat).is_ok()
}

/// Remove a live mesh by generational handle. Returns `true` on success.
#[no_mangle]
pub extern "C" fn renderer_remove_mesh(
    renderer: u64,
    mesh_index: libc::c_int,
    mesh_gen: libc::c_int,
) -> bool {
    let Some(renderer) = (ffi_mut!(Renderer, crate::ffi_handles::RENDERER, renderer)) else {
        return false;
    };
    let Some(mesh_id) = opt_mesh_id(mesh_index, mesh_gen) else {
        return false;
    };
    renderer.remove_mesh(mesh_id).is_ok()
}

/// Set hardware instancing transforms (`instance_count` × 16 column-major floats).
/// Passing `instance_count == 0` clears custom instances. Returns `true` on success.
#[no_mangle]
/// # Safety
/// For positive `instance_count`, `matrices_col_major` must point to `instance_count * 16`
/// readable floats.
pub unsafe extern "C" fn renderer_set_mesh_instances(
    renderer: u64,
    mesh_index: libc::c_int,
    mesh_gen: libc::c_int,
    matrices_col_major: *const libc::c_float,
    instance_count: libc::c_int,
) -> bool {
    let Some(renderer) = (ffi_mut!(Renderer, crate::ffi_handles::RENDERER, renderer)) else {
        return false;
    };
    let Some(mesh_id) = opt_mesh_id(mesh_index, mesh_gen) else {
        return false;
    };
    if instance_count < 0 {
        return false;
    }
    if instance_count == 0 {
        return renderer.clear_mesh_instances(mesh_id).is_ok();
    }
    if matrices_col_major.is_null() {
        return false;
    }
    let Some(total_floats) = (instance_count as usize).checked_mul(16) else {
        return false;
    };
    let raw = unsafe { std::slice::from_raw_parts(matrices_col_major, total_floats) };
    let transforms: Vec<Mat4> = raw.chunks_exact(16).map(Mat4::from_cols_slice).collect();
    renderer.set_mesh_instances(mesh_id, &transforms).is_ok()
}

/// Clear custom hardware instances from a live mesh. Returns `true` on success.
#[no_mangle]
pub extern "C" fn renderer_clear_mesh_instances(
    renderer: u64,
    mesh_index: libc::c_int,
    mesh_gen: libc::c_int,
) -> bool {
    let Some(renderer) = (ffi_mut!(Renderer, crate::ffi_handles::RENDERER, renderer)) else {
        return false;
    };
    let Some(mesh_id) = opt_mesh_id(mesh_index, mesh_gen) else {
        return false;
    };
    renderer.clear_mesh_instances(mesh_id).is_ok()
}

/// Return the active instance count for a live mesh (`1` if non-instanced, `-1` if stale).
#[no_mangle]
pub extern "C" fn renderer_mesh_instance_count(
    renderer: u64,
    mesh_index: libc::c_int,
    mesh_gen: libc::c_int,
) -> libc::c_int {
    let Some(renderer) = (ffi_ref!(Renderer, crate::ffi_handles::RENDERER, renderer)) else {
        return -1;
    };
    let Some(mesh_id) = opt_mesh_id(mesh_index, mesh_gen) else {
        return -1;
    };
    renderer
        .mesh_instance_count(mesh_id)
        .map(|c| c as libc::c_int)
        .unwrap_or(-1)
}

/// Clear any active editor overlay batch.
#[no_mangle]
pub extern "C" fn renderer_clear_overlay(renderer: u64) {
    if let Some(renderer) = ffi_ref!(Renderer, crate::ffi_handles::RENDERER, renderer) {
        renderer.clear_overlay();
    }
}

/// Cast a picking ray through normalized device coordinates `(ndc_x, ndc_y)` in `[-1, 1]`.
/// Returns the hit mesh slot index (`>= 0`) and writes generation/distance to the optional
/// out pointers, or returns `-1` on miss.
#[no_mangle]
/// # Safety
/// Each non-null output pointer must point to a writable value of its declared type.
pub unsafe extern "C" fn renderer_pick_ray(
    renderer: u64,
    camera: u64,
    ndc_x: libc::c_float,
    ndc_y: libc::c_float,
    out_mesh_gen: *mut libc::c_int,
    out_distance: *mut libc::c_float,
) -> libc::c_int {
    let (Some(renderer), Some(camera)) = (
        ffi_ref!(Renderer, crate::ffi_handles::RENDERER, renderer),
        ffi_ref!(Camera, crate::ffi_handles::CAMERA, camera),
    ) else {
        return -1;
    };
    match renderer.pick_ray(camera, ndc_x, ndc_y) {
        Some((mesh_id, hit)) => {
            if !out_mesh_gen.is_null() {
                unsafe { *out_mesh_gen = mesh_id.generation() as libc::c_int };
            }
            if !out_distance.is_null() {
                unsafe { *out_distance = hit.distance };
            }
            mesh_id.index() as libc::c_int
        }
        None => -1,
    }
}

/// Resize the renderer swapchain/surface to `(width, height)`. Returns `true` if resized.
#[no_mangle]
pub extern "C" fn renderer_resize(renderer: u64, width: libc::c_int, height: libc::c_int) -> bool {
    let Some(renderer) = (ffi_ref!(Renderer, crate::ffi_handles::RENDERER, renderer)) else {
        return false;
    };
    if width <= 0 || height <= 0 {
        return false;
    }
    renderer
        .resize(width as u32, height as u32)
        .unwrap_or(false)
}

/// Render a frame using an explicit pixel extent `(width, height)`. Returns `true` on success.
#[no_mangle]
pub extern "C" fn renderer_render_with_extent(
    renderer: u64,
    shader: u64,
    camera: u64,
    width: libc::c_int,
    height: libc::c_int,
) -> bool {
    let (Some(renderer), Some(shader), Some(camera)) = (
        ffi_ref!(Renderer, crate::ffi_handles::RENDERER, renderer),
        ffi_ref!(Shader, crate::ffi_handles::SHADER, shader),
        ffi_ref!(Camera, crate::ffi_handles::CAMERA, camera),
    ) else {
        return false;
    };
    if width <= 0 || height <= 0 {
        return false;
    }
    renderer
        .render_with_extent(shader, camera, width as u32, height as u32)
        .is_ok()
}

#[no_mangle]
pub extern "C" fn free_renderer(handle: u64) {
    crate::ffi_handles::remove::<Renderer>(handle, crate::ffi_handles::RENDERER);
}

#[no_mangle]
pub extern "C" fn render(renderer: u64, shader: u64, camera: u64, display: u64) {
    let (Some(renderer), Some(shader), Some(camera), Some(display)) = (
        ffi_ref!(Renderer, crate::ffi_handles::RENDERER, renderer),
        ffi_ref!(Shader, crate::ffi_handles::SHADER, shader),
        ffi_ref!(Camera, crate::ffi_handles::CAMERA, camera),
        ffi_ref!(Display, crate::ffi_handles::DISPLAY, display),
    ) else {
        return;
    };
    if let Err(e) = renderer.render(display, shader, camera) {
        panic!("Vulkan render failed: {:?}", e);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::Vertex8f32;

    #[test]
    fn test_push_constants_within_vulkan_128_byte_guarantee() {
        assert_eq!(std::mem::size_of::<PushConstants>(), 128);
        let non_uniform = Mat4::from_scale(Vec3::new(2.0, 4.0, 0.5));
        let cols = compute_normal_matrix_cols(non_uniform);
        assert!((cols[0][0] - 0.5).abs() < 1e-6);
        assert!((cols[1][1] - 0.25).abs() < 1e-6);
        assert!((cols[2][2] - 2.0).abs() < 1e-6);
        assert_ne!(
            hash_spirv_words(&[0x0723_0203, 1, 2, 3]),
            hash_spirv_words(&[0x0723_0203, 1, 2, 4])
        );
    }

    #[test]
    fn test_gpu_skin_influence_layout_and_packing() {
        use crate::common::{skin_vertex, VertexSkinInfluence, MAX_SKIN_JOINTS};

        assert_eq!(std::mem::size_of::<GpuSkinInfluence>(), 32);
        assert_eq!(std::mem::align_of::<GpuSkinInfluence>(), 4);

        let src = [
            VertexSkinInfluence {
                joints: [0, 2, 1, 3],
                weights: [0.5, 0.25, 0.25, 0.0],
            },
            VertexSkinInfluence::default(),
        ];
        let packed = pack_skin_influences(&src);
        assert_eq!(packed.len(), 2);
        assert_eq!(packed[0].joints, [0, 2, 1, 3]);
        assert_eq!(packed[0].weights, [0.5, 0.25, 0.25, 0.0]);
        assert_eq!(packed[1].joints, [0, 0, 0, 0]);
        assert_eq!(packed[1].weights, [1.0, 0.0, 0.0, 0.0]);

        // Empty palette produces one identity-padded MAX_SKIN_JOINTS block.
        let (empty_pal, empty_counts) = pack_skin_palettes(&[]);
        assert_eq!(empty_pal.len(), MAX_SKIN_JOINTS);
        assert!(empty_counts.is_empty());
        assert_eq!(empty_pal[0], Mat4::IDENTITY.to_cols_array_2d());
        assert_eq!(empty_pal[MAX_SKIN_JOINTS - 1], Mat4::IDENTITY.to_cols_array_2d());

        // Non-empty palette packs matrices and pads trailing entries with identity.
        let j0 = Mat4::from_translation(Vec3::new(1.0, 2.0, 3.0));
        let j1 = Mat4::from_rotation_z(std::f32::consts::FRAC_PI_2);
        let (pal, counts) = pack_skin_palettes(&[vec![j0, j1]]);
        assert_eq!(counts, vec![2]);
        assert_eq!(pal.len(), MAX_SKIN_JOINTS);
        assert_eq!(pal[0], j0.to_cols_array_2d());
        assert_eq!(pal[1], j1.to_cols_array_2d());
        assert_eq!(pal[2], Mat4::IDENTITY.to_cols_array_2d());

        // Packed layout agrees identically with CPU reference skinning math.
        let palette = [j0, j1];
        let (ref_pos, ref_norm) = skin_vertex(
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            src[0].joints,
            src[0].weights,
            &palette,
        );
        let mut blended = Mat4::ZERO;
        let mut wsum = 0.0f32;
        for i in 0..4 {
            let w = packed[0].weights[i];
            let j = packed[0].joints[i] as usize;
            if w > 0.0 && j < counts[0] as usize {
                blended += Mat4::from_cols_array_2d(&pal[j]) * w;
                wsum += w;
            }
        }
        let skin_mat = blended * (1.0 / wsum);
        let gpu_pos = (skin_mat * glam::Vec4::new(0.0, 1.0, 0.0, 1.0)).truncate();
        let gpu_norm = (Mat3::from_mat4(skin_mat) * Vec3::new(1.0, 0.0, 0.0)).normalize();
        assert!((gpu_pos - Vec3::from(ref_pos)).length() < 1e-5);
        assert!((gpu_norm - Vec3::from(ref_norm)).length() < 1e-5);
    }

    #[test]
    fn test_encode_skin_push_cols_fallback_and_offsets() {
        let base = compute_normal_matrix_cols(Mat4::IDENTITY);
        let unskinned = encode_skin_push_cols(base, None);
        assert_eq!(unskinned[0][3], 0.0);
        assert_eq!(unskinned[1][3], 0.0);
        assert_eq!(unskinned[2][3], 0.0);

        // Shared buffer mesh starting at vertex 1234 with influences at offset 500.
        let shared = encode_skin_push_cols(base, Some((128, 500, 1234, 24)));
        assert_eq!(shared[0][3], 129.0);
        assert_eq!(shared[1][3], -734.0);
        assert_eq!(shared[2][3], 24.0);
        // Simulate shader index math for local vertex 7:
        let gl_vertex_index = 1234i32 + 7;
        assert_eq!(shared[1][3] as i32 + gl_vertex_index, 507);
        // Normal xyz columns remain untouched.
        assert_eq!(shared[0][0], 1.0);
        assert_eq!(shared[1][1], 1.0);
        assert_eq!(shared[2][2], 1.0);
    }

    #[test]
    fn test_classify_swapchain_extent() {
        let ext = vk::Extent2D {
            width: 1280,
            height: 720,
        };
        assert_eq!(
            classify_swapchain_extent(false, ext, 0, 720),
            SwapchainExtentAction::SkipZero
        );
        assert_eq!(
            classify_swapchain_extent(true, ext, 1280, 0),
            SwapchainExtentAction::SkipZero
        );
        assert_eq!(
            classify_swapchain_extent(false, ext, 0, 0),
            SwapchainExtentAction::SkipZero
        );
        assert_eq!(
            classify_swapchain_extent(false, ext, 1280, 720),
            SwapchainExtentAction::Keep
        );
        assert_eq!(
            classify_swapchain_extent(true, ext, 1280, 720),
            SwapchainExtentAction::Recreate(1280, 720)
        );
        assert_eq!(
            classify_swapchain_extent(false, ext, 800, 600),
            SwapchainExtentAction::Recreate(800, 600)
        );
    }

    #[test]
    fn test_slot_table_generations_and_mesh_index_validation() {
        let mut slots = SlotTable::new(2);
        assert_eq!(slots.alive_count(), 2);
        assert_eq!(slots.validate(0, 0), Some(0));
        assert_eq!(slots.validate(0, 1), None);

        assert_eq!(slots.free_slot(0, 0), Some(0));
        assert_eq!(slots.alive_count(), 1);
        assert_eq!(slots.validate(0, 0), None);
        assert_eq!(slots.free_slot(0, 0), None);

        let (idx, gen, reused) = slots.alloc();
        assert!(reused);
        assert_eq!(idx, 0);
        assert_eq!(gen, 1);
        assert_eq!(slots.validate(0, 1), Some(0));
        assert_eq!(slots.validate(0, 0), None);

        let good_mesh = Mesh {
            name: "tri".to_string(),
            vertices: vec![
                Vertex8f32::from_f64(0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
                Vertex8f32::from_f64(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0),
                Vertex8f32::from_f64(0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0),
            ],
            indices: vec![0, 1, 2],
            lods: Vec::new(),
            material_index: 0,
            radius: 1.0,
            center: [0.0, 0.0, 0.0],
            matrix: RefCell::new(Mat4::IDENTITY),
        };
        assert!(validate_mesh_indices(&good_mesh).is_ok());

        let mut bad_mesh = good_mesh;
        bad_mesh.indices.push(3);
        assert!(validate_mesh_indices(&bad_mesh).is_err());
    }

    #[test]
    fn test_overlay_batch_and_spirv_valid() {
        let vert_words = bytes_to_spirv_words(OVERLAY_VERT_SPV).expect("overlay.vert.spv");
        let frag_words = bytes_to_spirv_words(OVERLAY_FRAG_SPV).expect("overlay.frag.spv");
        assert_eq!(vert_words.first().copied(), Some(0x0723_0203));
        assert_eq!(frag_words.first().copied(), Some(0x0723_0203));

        let mut batch = OverlayBatch::new();
        assert!(batch.is_empty());
        batch.add_grid(2, 1.0, [0.5, 0.5, 0.5, 1.0]);
        assert_eq!(batch.depth_lines.len(), 20);
        batch.add_axis_gizmo(Vec3::ZERO, 1.5);
        assert_eq!(batch.gizmo_lines.len(), 6);
        let tri_mesh = Mesh {
            name: "tri".to_string(),
            vertices: vec![
                Vertex8f32::from_f64(0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
                Vertex8f32::from_f64(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0),
                Vertex8f32::from_f64(0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0),
            ],
            indices: vec![0, 1, 2],
            lods: Vec::new(),
            material_index: 0,
            radius: 1.0,
            center: [0.0, 0.0, 0.0],
            matrix: RefCell::new(Mat4::IDENTITY),
        };
        batch.add_mesh_wireframe(&tri_mesh, Mat4::IDENTITY, [1.0, 0.7, 0.1, 1.0]);
        assert_eq!(batch.depth_lines.len(), 26);
        assert_eq!(std::mem::size_of::<OverlayVertex>(), 28);
        batch.push_gizmo_tri(Vec3::ZERO, Vec3::X, Vec3::Y, [1.0, 0.0, 0.0, 0.8]);
        assert_eq!(batch.total_vertices(), 35);
    }

    #[test]
    fn test_pbr_uniforms_and_camera_pos_extraction() {
        assert_eq!(std::mem::size_of::<MaterialUniforms>(), 64);
        assert_eq!(std::mem::size_of::<LightUniforms>(), 64);
        assert_eq!(
            std::mem::size_of::<LocalShadowUniforms>(),
            32 + 64 + 6 * 64
        );
        assert_eq!(
            std::mem::size_of::<FrameUniforms>(),
            336 + 64 * MAX_LIGHTS + 64 * MAX_SHADOW_CASCADES + 16 + 16
                + (32 + 64 + 6 * 64) * MAX_LIGHTS
        );
        let camera =
            crate::camera::Camera::look_at(1280.0, 720.0, Vec3::new(0.0, 2.0, 6.0), Vec3::ZERO);
        let inv = reflection_inv_view_proj(&camera.projection_matrix, &camera.modelview_matrix);
        let view_proj = vulkan_clip_matrix()
            * Mat4::from_cols_array_2d(&camera.projection_matrix)
            * Mat4::from_cols_array_2d(&camera.modelview_matrix);
        let reconstructed = view_proj * inv;
        assert!((reconstructed.w_axis.w - 1.0).abs() < 1e-3);
        let view = Mat4::look_at_rh(Vec3::new(3.0, 4.0, 5.0), Vec3::ZERO, Vec3::Y);
        let cam_pos = extract_camera_world_pos(&view.to_cols_array_2d());
        assert!((cam_pos[0] - 3.0).abs() < 1e-4);
        assert!((cam_pos[1] - 4.0).abs() < 1e-4);
        assert!((cam_pos[2] - 5.0).abs() < 1e-4);
    }

    #[test]
    fn test_light_table_bookkeeping_and_uniform_layout() {
        let mut table = LightTable::with_capacity(MAX_LIGHTS);
        assert!(table.is_empty());
        assert!(table.remove(0) == false);

        let a = table
            .add(Light::point(
                Vec3::new(1.0, 2.0, 3.0),
                [1.0, 0.5, 0.25],
                8.0,
                12.0,
            ))
            .unwrap();
        let b = table
            .add(Light::spot(
                Vec3::new(0.0, 5.0, 0.0),
                [0.2, 0.4, 1.0],
                20.0,
                25.0,
                Vec3::new(0.0, -1.0, 0.0),
                0.5,
                0.8,
            ))
            .unwrap();
        assert_ne!(a, b);
        assert_eq!(table.len(), 2);

        // Removing a light frees its slot for reuse; ids remain stable.
        assert!(table.remove(a));
        assert_eq!(table.len(), 1);
        assert!(table.remove(a) == false);
        let c = table
            .add(Light::point(Vec3::new(-1.0, 0.0, 0.0), [1.0; 3], 1.0, 5.0))
            .unwrap();
        assert_eq!(c, a);
        assert_eq!(table.len(), 2);

        assert!(table.set_transform(c, Vec3::new(4.0, 5.0, 6.0), Vec3::Z));
        let moved = table.get(c).unwrap();
        assert_eq!(moved.position, Vec3::new(4.0, 5.0, 6.0));

        // Fill to capacity; the 17th light is rejected.
        while table.len() < MAX_LIGHTS {
            assert!(table.add(Light::default()).is_some());
        }
        assert!(table.add(Light::default()).is_none());
        assert_eq!(table.len(), MAX_LIGHTS);

        // Packing writes live lights densely and zero-fills the rest.
        let mut out = [LightUniforms::default(); MAX_LIGHTS];
        assert_eq!(table.pack(&mut out), MAX_LIGHTS);
        assert!(out.iter().all(|l| l.position[3] > 0.0));
        table.remove(b);
        table.remove(c);
        out[0].position[3] = 99.0;
        assert_eq!(table.pack(&mut out), MAX_LIGHTS - 2);
        assert_eq!(out[MAX_LIGHTS - 1].position[3], 0.0);
        assert!(out[..MAX_LIGHTS - 2].iter().all(|l| l.position[3] > 0.0));

        // Spot lights carry normalized direction, type flag and cone cosines.
        let spot = Light::spot(
            Vec3::ZERO,
            [1.0; 3],
            1.0,
            10.0,
            Vec3::new(0.0, -2.0, 0.0),
            0.5,
            0.8,
        )
        .uniforms();
        assert_eq!(spot.direction, [0.0, -1.0, 0.0, 1.0]);
        assert!((spot.spot[0] - 0.5f32.cos()).abs() < 1e-6);
        assert!((spot.spot[1] - 0.8f32.cos()).abs() < 1e-6);
        let point = Light::point(Vec3::ZERO, [1.0; 3], 1.0, 10.0).uniforms();
        assert_eq!(point.direction[3], 0.0);
    }

    #[test]
    fn test_shadow_cascade_splits_and_matrices() {
        for count in 1..=MAX_SHADOW_CASCADES {
            let splits = shadow_cascade_splits(count);
            for i in 0..count {
                assert!(
                    splits[i][1] > splits[i][0],
                    "cascade {i} must have positive depth range"
                );
                if i > 0 {
                    assert!((splits[i][0] - splits[i - 1][1]).abs() < 1e-4);
                }
            }
            assert!((splits[count - 1][1] - 120.0).abs() < 1e-3);
            for i in count..MAX_SHADOW_CASCADES {
                assert_eq!(splits[i], [0.0, 0.0]);
            }
        }
        let camera =
            crate::camera::Camera::look_at(1280.0, 720.0, Vec3::new(0.0, 2.0, 6.0), Vec3::ZERO);
        let light_pos = Vec3::new(30.0, 60.0, 20.0);
        let m0 = fit_cascade_shadow_matrix(&camera, 0.1, 20.0, light_pos);
        let m1 = fit_cascade_shadow_matrix(&camera, 20.0, 60.0, light_pos);
        let m2 = fit_cascade_shadow_matrix(&camera, 60.0, 120.0, light_pos);
        assert_ne!(m0, m1);
        assert_ne!(m1, m2);
        // Each cascade is an invertible light-space transform; the near slice
        // resolves a smaller world radius per texel than the far slice.
        for m in [m0, m1, m2] {
            assert!(m.determinant().abs() > 1e-10);
        }
        let scale = |m: &Mat4| Vec3::new(m.col(0).length(), m.col(1).length(), m.col(2).length());
        assert!(scale(&m0).x > scale(&m2).x);
    }

    #[test]
    fn test_reflection_probe_face_cameras_cover_all_axes() {
        let center = Vec3::new(1.0, 2.0, 3.0);
        let mut dirs = Vec::new();
        for (forward, up) in PROBE_FACE_DIRS {
            let cam = probe_face_camera(center, forward, up);
            assert!((cam.position - center).length() < 1e-6);
            assert!((cam.direction - forward).length() < 1e-6);
            // Right-handed basis: right = forward x up, all unit length.
            assert!((cam.right.length() - 1.0).abs() < 1e-4);
            assert!(cam.right.dot(cam.up).abs() < 1e-4);
            // View matrix maps the probe center to the origin.
            let view = Mat4::from_cols_array_2d(&cam.modelview_matrix);
            let origin = view.transform_point3(center);
            assert!(origin.length() < 1e-4);
            dirs.push(forward);
        }
        for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
            assert!(
                dirs.contains(&axis) && dirs.contains(&-axis),
                "missing {axis:?}"
            );
        }
        let id = ReflectionProbeId(7);
        assert_eq!(id.index(), 7);
    }

    #[test]
    fn test_lod_selection_by_projected_size() {
        let base = (0u32, 300u32);
        let lods = vec![(300u32, 150u32), (450u32, 75u32)];
        // Near / large on screen: full resolution.
        assert_eq!(select_lod_range(base, &lods, 400.0), base);
        assert_eq!(select_lod_range(base, &lods, LOD0_MAX_SCREEN_PX), base);
        // Medium: first generated level.
        assert_eq!(select_lod_range(base, &lods, 50.0), lods[0]);
        // Tiny: coarsest level.
        assert_eq!(select_lod_range(base, &lods, 8.0), lods[1]);
        // No LODs or invalid input: base range.
        assert_eq!(select_lod_range(base, &[], 1.0), base);
        assert_eq!(select_lod_range(base, &lods, f32::NAN), base);
        // A single generated level is used for both thresholds.
        assert_eq!(select_lod_range(base, &lods[..1], 8.0), lods[0]);
        // Projection: a unit sphere at unit distance with a 90-degree FOV spans the viewport height.
        let px = projected_screen_diameter(1.0, 1.0, std::f32::consts::FRAC_PI_2, 720.0);
        assert!((px - 720.0).abs() < 1e-3);
        // Halving the distance roughly doubles the projected size.
        let far = projected_screen_diameter(0.25, 2.0, std::f32::consts::FRAC_PI_2, 720.0);
        let near = projected_screen_diameter(0.25, 1.0, std::f32::consts::FRAC_PI_2, 720.0);
        assert!(near > far * 1.9);
        // Distance never drops below the radius, so a point inside the sphere stays finite.
        assert!(projected_screen_diameter(1.0, 0.0, 1.0, 100.0).is_finite());
    }

    #[test]
    fn test_plan_auto_batches_by_material_and_geometry() {
        // 8 meshes share material 0 (two geometry groups), 3 share material 1, 2 untextured.
        let mut items = Vec::new();
        for i in 0..8 {
            let geom = if i < 5 {
                (0u32, 30u32)
            } else {
                (100u32, 12u32)
            };
            items.push((i, Some(0), geom));
        }
        for i in 8..11 {
            items.push((i, Some(1), (200u32, 9u32)));
        }
        for i in 11..13 {
            items.push((i, None, (300u32, 3u32)));
        }
        let (batches, batched) = plan_auto_batches(&items, AUTO_BATCH_MIN_COUNT);
        assert_eq!(batches.len(), 1, "only material 0 reaches the minimum");
        assert_eq!(batches[0].material_index, Some(0));
        assert_eq!(batches[0].groups.len(), 2);
        assert_eq!(batches[0].groups[0], (0, 30, vec![0, 1, 2, 3, 4]));
        assert_eq!(batches[0].groups[1], (100, 12, vec![5, 6, 7]));
        assert_eq!(batched, vec![0, 1, 2, 3, 4, 5, 6, 7]);
        // Raising the threshold disables batching entirely.
        let (none, none_batched) = plan_auto_batches(&items, 9);
        assert!(none.is_empty() && none_batched.is_empty());
        // Lowering it batches material 1 as well, never untextured meshes by accident.
        let (two, _) = plan_auto_batches(&items, 3);
        assert_eq!(two.len(), 2);
        assert_eq!(two[1].material_index, Some(1));
    }

    #[test]
    fn test_instance_data_layout() {
        assert_eq!(std::mem::size_of::<InstanceData>(), 64);
        let t = Mat4::from_translation(Vec3::new(1.0, 2.0, 3.0));
        let inst = InstanceData::from_mat4(t);
        assert_eq!(inst.model[3], [1.0, 2.0, 3.0, 1.0]);
    }

    #[test]
    fn test_texture_color_space_formats_and_scene_planning() {
        assert_eq!(
            TextureColorSpace::Srgb.vk_format(),
            vk::Format::R8G8B8A8_SRGB
        );
        assert_eq!(
            TextureColorSpace::Linear.vk_format(),
            vk::Format::R8G8B8A8_UNORM
        );

        let mut mat = Material::new("pbr", [1.0, 1.0, 1.0], "albedo.png");
        mat.normal_texname = "normal.png".to_string();
        mat.roughness_texname = "rough.png".to_string();
        mat.metallic_texname = "metal.png".to_string();

        // Dual-use texture referenced as both albedo (sRGB) and roughness (Linear).
        let mut mat_dual = Material::new("dual", [1.0, 1.0, 1.0], "shared.png");
        mat_dual.roughness_texname = "shared.png".to_string();

        let mk_img = |name: &str| crate::common::ImageBlob {
            name: name.to_string(),
            image: Vec::new(),
        };
        let scene = Scene {
            materials: vec![mat, mat_dual],
            meshes: Vec::new(),
            images: vec![
                mk_img("albedo.png"),
                mk_img("normal.png"),
                mk_img("rough.png"),
                mk_img("metal.png"),
                mk_img("shared.png"),
                mk_img("unused.png"),
            ],
        };
        let decoded = vec![
            Some(DecodedRgba {
                width: 1,
                height: 1,
                pixels: vec![200, 100, 50, 255],
            }),
            Some(DecodedRgba {
                width: 1,
                height: 1,
                pixels: vec![128, 128, 255, 255],
            }),
            Some(DecodedRgba {
                width: 1,
                height: 1,
                pixels: vec![0, 128, 0, 255],
            }),
            Some(DecodedRgba {
                width: 1,
                height: 1,
                pixels: vec![0, 0, 255, 255],
            }),
            Some(DecodedRgba {
                width: 1,
                height: 1,
                pixels: vec![128, 128, 128, 255],
            }),
            Some(DecodedRgba {
                width: 1,
                height: 1,
                pixels: vec![10, 20, 30, 255],
            }),
        ];

        let (inputs, color_spaces, by_key, names) = plan_scene_texture_uploads(&scene, decoded);
        // slot 0 = white fallback, then albedo(1), normal(2), rough(3), metal(4), shared sRGB(5), shared Linear(6), unused sRGB(7)
        assert_eq!(inputs.len(), 8);
        assert_eq!(color_spaces.len(), 8);
        assert_eq!(names.len(), 8);
        assert_eq!(color_spaces[0], TextureColorSpace::Srgb);
        assert_eq!(
            color_spaces[by_key[&("albedo.png".to_string(), TextureColorSpace::Srgb)]],
            TextureColorSpace::Srgb
        );
        assert_eq!(
            color_spaces[by_key[&("normal.png".to_string(), TextureColorSpace::Linear)]],
            TextureColorSpace::Linear
        );
        assert_eq!(
            color_spaces[by_key[&("rough.png".to_string(), TextureColorSpace::Linear)]],
            TextureColorSpace::Linear
        );
        assert_eq!(
            color_spaces[by_key[&("metal.png".to_string(), TextureColorSpace::Linear)]],
            TextureColorSpace::Linear
        );
        let shared_srgb = by_key[&("shared.png".to_string(), TextureColorSpace::Srgb)];
        let shared_lin = by_key[&("shared.png".to_string(), TextureColorSpace::Linear)];
        assert_ne!(shared_srgb, shared_lin);
        assert_eq!(color_spaces[shared_srgb], TextureColorSpace::Srgb);
        assert_eq!(color_spaces[shared_lin], TextureColorSpace::Linear);
        assert_eq!(
            color_spaces[by_key[&("unused.png".to_string(), TextureColorSpace::Srgb)]],
            TextureColorSpace::Srgb
        );

        // Verify neutral normal map (128, 128, 255) decodes linearly to ~ (0, 0, 1).
        let nx = (128.0f32 / 255.0) * 2.0 - 1.0;
        let ny = (128.0f32 / 255.0) * 2.0 - 1.0;
        let nz = (255.0f32 / 255.0) * 2.0 - 1.0;
        assert!(nx.abs() < 0.01 && ny.abs() < 0.01 && (nz - 1.0).abs() < 0.01);
        // Contrast with sRGB-decoded value (~0.214 -> ~ -0.57 skew).
        let srgb_mid = ((0.50196f32 + 0.055) / 1.055).powf(2.4);
        assert!((srgb_mid * 2.0 - 1.0).abs() > 0.5);
    }

    #[test]
    fn test_material_table_lifecycle_and_texture_fallback() {
        let tid_albedo = TextureId {
            index: 1,
            generation: 0,
        };
        let tid_normal = TextureId {
            index: 2,
            generation: 0,
        };
        let tid_rough = TextureId {
            index: 3,
            generation: 0,
        };
        let tid_metal = TextureId {
            index: 4,
            generation: 0,
        };

        let mut table = MaterialTable::from_initial(Vec::new());
        let desc = MaterialDesc {
            name: "hero".to_string(),
            diffuse: [0.9, 0.2, 0.1],
            albedo_texture: Some(tid_albedo),
            normal_texture: Some(tid_normal),
            roughness_texture: Some(tid_rough),
            metallic_texture: Some(tid_metal),
            height_texture: None,
            parallax_enabled: false,
            metallic_factor: 1.0,
            roughness_factor: 0.4,
            opacity: 0.8,
            alpha_mode: AlphaMode::Mask(0.5),
            uv_scale: [2.0, 3.0],
            uv_offset: [0.1, 0.2],
        };
        let (idx, gen, reused) = table.alloc(desc.clone());
        assert_eq!((idx, gen, reused), (0, 0, false));
        let mid = MaterialId {
            index: idx as u32,
            generation: gen,
        };
        assert_eq!(table.find_by_name("hero"), Some(mid));
        assert_eq!(table.validate(mid), Some(0));

        // Update in place.
        let mut updated = desc.clone();
        updated.metallic_factor = 0.75;
        updated.alpha_mode = AlphaMode::Blend;
        assert_eq!(table.update(mid, updated.clone()), Some(0));
        assert_eq!(table.get(0).unwrap().metallic_factor, 0.75);
        assert_eq!(table.get(0).unwrap().alpha_mode, AlphaMode::Blend);

        // Removing albedo marks cleared_albedo = true and leaves other maps intact.
        let touched = table.strip_texture(tid_albedo);
        assert_eq!(touched, vec![(0, true)]);
        let after_albedo = table.get(0).unwrap();
        assert_eq!(after_albedo.albedo_texture, None);
        assert_eq!(after_albedo.normal_texture, Some(tid_normal));

        // Removing non-albedo map marks cleared_albedo = false.
        let touched_n = table.strip_texture(tid_normal);
        assert_eq!(touched_n, vec![(0, false)]);
        assert_eq!(table.get(0).unwrap().normal_texture, None);
        assert_eq!(table.get(0).unwrap().metallic_texture, Some(tid_metal));

        // Remove and verify stale handle rejection + slot reuse with bumped generation.
        assert_eq!(table.remove(mid), Some(0));
        assert_eq!(table.validate(mid), None);
        assert_eq!(table.update(mid, desc.clone()), None);
        assert_eq!(table.remove(mid), None);
        assert_eq!(table.find_by_name("hero"), None);

        let (idx2, gen2, reused2) = table.alloc(MaterialDesc {
            name: "replacement".to_string(),
            ..Default::default()
        });
        assert_eq!((idx2, gen2, reused2), (0, 1, true));
        assert_eq!(table.validate(mid), None);

        // Verify ResolvedMaterial::to_uniforms packs PBR factors, UV transform, and flags.
        let resolved = ResolvedMaterial {
            diffuse: [0.5, 0.6, 0.7],
            albedo_slot: None,
            normal_slot: Some(2),
            roughness_slot: Some(3),
            metallic_slot: Some(4),
            height_slot: Some(5),
            parallax_enabled: true,
            metallic_factor: 1.0,
            roughness_factor: 0.35,
            opacity: 0.9,
            alpha_mode: AlphaMode::Mask(0.45),
            uv_scale: [2.0, 4.0],
            uv_offset: [0.25, -0.5],
        };
        let u = resolved.to_uniforms();
        assert_eq!(u.pbr_params, [1.0, 0.35, 0.9, 0.45]);
        assert_eq!(u.uv_transform, [2.0, 4.0, 0.25, -0.5]);
        assert_eq!(u.map_flags, [0.0, 1.0, 1.0, 1.0]);
        assert_eq!(
            u.parallax_params,
            [1.0, crate::common::DEFAULT_PARALLAX_SCALE, 1.0, 0.0]
        );
        assert_eq!(resolved.to_material_diffuse(), [0.5, 0.6, 0.7, 0.0]);
    }

    #[test]
    fn test_compositor_chain_normalization_and_planning() {
        // Default chain runs lit → ssao → ssr → bloom → tonemap → ui in order.
        let chain = default_post_chain();
        assert_eq!(
            chain.iter().map(|n| n.pass).collect::<Vec<_>>(),
            vec![
                PostPass::Lit,
                PostPass::Ssao,
                PostPass::Ssr,
                PostPass::Bloom,
                PostPass::Tonemap,
                PostPass::Ui
            ]
        );
        assert!(chain.iter().all(|n| n.enabled));

        // `Lit` is mandatory: a disabled Lit node is re-enabled by normalization.
        let lit_off = vec![
            PassNode::new(PostPass::Lit).with_enabled(false),
            PassNode::new(PostPass::Ui),
        ];
        let norm_lit = normalize_post_chain(&lit_off);
        assert_eq!(norm_lit[0].pass, PostPass::Lit);
        assert!(norm_lit[0].enabled);

        // Normalization drops duplicates and prepends Lit when it is missing.
        let dup = vec![
            PassNode::new(PostPass::Tonemap),
            PassNode::new(PostPass::Tonemap),
            PassNode::new(PostPass::Ui),
        ];
        let norm = normalize_post_chain(&dup);
        assert_eq!(
            norm.iter().map(|n| n.pass).collect::<Vec<_>>(),
            vec![PostPass::Lit, PostPass::Tonemap, PostPass::Ui]
        );

        // Planning honours enabled flags and device state.
        let mut chain = default_post_chain();
        let plan = plan_post_passes(&chain, true, true, true);
        assert_eq!(
            plan,
            vec![
                PostPass::Lit,
                PostPass::Ssao,
                PostPass::Ssr,
                PostPass::Bloom,
                PostPass::Tonemap,
                PostPass::Ui
            ]
        );
        // Tonemap, Bloom, and SSAO require an HDR target; SSR requires reflections.
        let plan_no_hdr = plan_post_passes(&chain, false, true, true);
        assert!(!plan_no_hdr.contains(&PostPass::Tonemap));
        assert!(!plan_no_hdr.contains(&PostPass::Bloom));
        assert!(!plan_no_hdr.contains(&PostPass::Ssao));
        let plan_no_refl = plan_post_passes(&chain, true, true, false);
        assert!(!plan_no_refl.contains(&PostPass::Ssr));
        // Disabling a node keeps its position but removes it from the plan.
        chain[2] = chain[2].with_enabled(false); // Ssr
        let plan_disabled = plan_post_passes(&chain, true, true, true);
        assert_eq!(
            plan_disabled,
            vec![
                PostPass::Lit,
                PostPass::Ssao,
                PostPass::Bloom,
                PostPass::Tonemap,
                PostPass::Ui
            ]
        );

        // Name round-trip and unknown names.
        for pass in [
            PostPass::Lit,
            PostPass::Ssao,
            PostPass::Ssr,
            PostPass::Bloom,
            PostPass::Tonemap,
            PostPass::Ui,
        ] {
            assert_eq!(PostPass::from_name(pass.as_str()), Some(pass));
            assert!(
                is_post_pass_implemented(pass),
                "{pass:?} must be implemented after B-092"
            );
        }
        assert_eq!(PostPass::from_name("ao"), Some(PostPass::Ssao));
        assert_eq!(PostPass::from_name("nope"), None);
    }

    #[test]
    fn test_bloom_config_mip_chain_and_threshold_math() {
        let cfg = BloomConfig::default();
        assert!(cfg.threshold > 0.0);
        assert!(cfg.intensity >= 0.0);
        assert_eq!(cfg.mip_levels, BLOOM_MIP_LEVELS);

        // Half-res level 0, halving per level, clamped to 1x1.
        assert_eq!(
            bloom_mip_chain(1280, 720, 5),
            vec![(640, 360), (320, 180), (160, 90), (80, 45), (40, 22)]
        );
        assert_eq!(bloom_mip_chain(0, 0, 0), vec![(1, 1)]);
        assert_eq!(bloom_mip_chain(4, 4, 99).len(), BLOOM_MIP_LEVELS);
        assert!(bloom_mip_chain(4, 4, 99).iter().all(|&(w, h)| w >= 1 && h >= 1));

        // Soft-knee luminance threshold: zero well below knee, monotonic above.
        assert_eq!(bloom_threshold_weight(0.0, 1.0, 0.5), 0.0);
        assert_eq!(bloom_threshold_weight(0.4, 1.0, 0.5), 0.0);
        assert_eq!(bloom_threshold_weight(f32::NAN, 1.0, 0.5), 0.0);
        let w_knee = bloom_threshold_weight(1.0, 1.0, 0.5);
        let w_mid = bloom_threshold_weight(1.5, 1.0, 0.5);
        let w_hi = bloom_threshold_weight(4.0, 1.0, 0.5);
        assert!(w_knee > 0.0 && w_knee < w_mid && w_mid < w_hi && w_hi <= 1.0);
    }

    #[test]
    fn test_gaussian_kernel_weights_normalized_and_symmetric() {
        let w = gaussian_kernel_5_weights(2.0);
        let total = w[0] + 2.0 * (w[1] + w[2] + w[3] + w[4]);
        assert!((total - 1.0).abs() < 1e-5, "kernel sum was {total}");
        assert!(w[0] > w[1] && w[1] > w[2] && w[2] > w[3] && w[3] > w[4] && w[4] > 0.0);

        // Smaller sigma concentrates more energy at the center tap.
        let sharp = gaussian_kernel_5_weights(0.5);
        assert!(sharp[0] > w[0]);
        let sharp_total = sharp[0] + 2.0 * (sharp[1] + sharp[2] + sharp[3] + sharp[4]);
        assert!((sharp_total - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_ssao_extent_and_hemisphere_kernel() {
        assert_eq!(ssao_extent(1280, 720), (640, 360));
        assert_eq!(ssao_extent(1281, 721), (641, 361));
        assert_eq!(ssao_extent(0, 0), (1, 1));

        let k = ssao_hemisphere_kernel(SSAO_KERNEL_SIZE);
        assert_eq!(k.len(), SSAO_KERNEL_SIZE);
        for s in &k {
            let v = Vec3::from_array(*s);
            assert!(v.z >= 0.0, "sample must lie in +Z hemisphere: {s:?}");
            let len = v.length();
            assert!(len > 0.0 && len <= 1.0001, "sample len out of range: {len}");
        }
        // Determinism + quadratic bias toward origin.
        assert_eq!(k, ssao_hemisphere_kernel(SSAO_KERNEL_SIZE));
        let first_len = Vec3::from_array(k[0]).length();
        let last_len = Vec3::from_array(k[SSAO_KERNEL_SIZE - 1]).length();
        assert!(first_len < last_len);
    }

    #[test]
    fn test_post_shaders_spirv_valid() {
        for (name, bytes) in [
            ("bloom_downsample.comp", BLOOM_DOWNSAMPLE_SPV),
            ("bloom_blur.comp", BLOOM_BLUR_SPV),
            ("ssao.comp", SSAO_SPV),
            ("post_composite.comp", POST_COMPOSITE_SPV),
            ("vulkan_oit.frag", VULKAN_OIT_FRAG_SPV),
        ] {
            assert!(!bytes.is_empty() && bytes.len() % 4 == 0, "{name} invalid size");
            let magic = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            assert_eq!(magic, 0x0723_0203, "{name} missing SPIR-V magic");
        }
    }

    #[test]
    fn test_oit_weight_order_independence_and_resolve() {
        let bg = [0.2, 0.4, 0.6];
        // Empty buffers preserve background exactly.
        assert_eq!(oit_resolve_pixel(bg, [0.0; 4], 1.0), bg);

        // Single fragment matches standard Porter-Duff over.
        let (acc1, rev1) = oit_accumulate_fragments(&[([1.0, 0.0, 0.0], 0.5, 5.0)]);
        assert!((rev1 - 0.5).abs() < 1e-6);
        let out1 = oit_resolve_pixel(bg, acc1, rev1);
        assert!((out1[0] - 0.6).abs() < 1e-5);
        assert!((out1[1] - 0.2).abs() < 1e-5);
        assert!((out1[2] - 0.3).abs() < 1e-5);

        // Opaque fragment fully replaces background.
        let (acc_op, rev_op) = oit_accumulate_fragments(&[([0.1, 0.9, 0.2], 1.0, 2.0)]);
        assert!(rev_op.abs() < 1e-6);
        let out_op = oit_resolve_pixel(bg, acc_op, rev_op);
        for c in 0..3 {
            assert!((out_op[c] - [0.1, 0.9, 0.2][c]).abs() < 1e-5);
        }

        // Order independence: reversing/permuting fragments produces the same result.
        let fwd = [
            ([1.0, 0.2, 0.1], 0.4, 2.0),
            ([0.1, 0.9, 0.3], 0.6, 8.0),
            ([0.2, 0.3, 1.0], 0.3, 25.0),
        ];
        let rev = [fwd[2], fwd[0], fwd[1]];
        let (af, rf) = oit_accumulate_fragments(&fwd);
        let (ar, rr) = oit_accumulate_fragments(&rev);
        let of = oit_resolve_pixel(bg, af, rf);
        let or = oit_resolve_pixel(bg, ar, rr);
        assert!((rf - rr).abs() < 1e-6);
        for c in 0..3 {
            assert!((of[c] - or[c]).abs() < 1e-5, "channel {c}: {of:?} vs {or:?}");
        }

        // Nearer fragments carry higher weight than farther fragments of equal alpha.
        let w_near = oit_weight(1.0, 0.5);
        let w_far = oit_weight(40.0, 0.5);
        assert!(w_near > w_far);
        assert!(w_near.is_finite() && w_far.is_finite());
        assert!(oit_weight(0.0, 1.0) <= 3000.0);
        assert!(oit_weight(1e6, 1.0) >= 1e-2);
    }

    #[test]
    fn test_ibl_mip_dimensions_and_count() {
        // Count is clamped to the 6-level budget and never zero.
        assert_eq!(ibl_mip_count(1), 1);
        assert_eq!(ibl_mip_count(2), 2);
        assert_eq!(ibl_mip_count(32), 6);
        assert_eq!(ibl_mip_count(1024), IBL_MAX_MIP_LEVELS);
        // Levels halve per mip and stop at 1x1.
        assert_eq!(ibl_mip_dim(32, 0), 32);
        assert_eq!(ibl_mip_dim(32, 3), 4);
        assert_eq!(ibl_mip_dim(32, 5), 1);
        assert_eq!(ibl_mip_dim(1, 3), 1);
    }

    #[test]
    fn test_cube_face_dir_uv_roundtrip() {
        for face in 0..6 {
            // Interior texel centers only: exact cube edges are ambiguous by design.
            for (u, v) in [(0.5f32, 0.5f32), (0.25, 0.75), (0.125, 0.875)] {
                let dir = cube_face_dir(face, u, v);
                let (rt_face, rt_u, rt_v) = cube_dir_to_face_uv(dir).expect("non-zero direction");
                assert_eq!(rt_face, face, "face {face} at ({u}, {v})");
                assert!((rt_u - u).abs() < 1e-4 && (rt_v - v).abs() < 1e-4);
            }
        }
        assert!(cube_dir_to_face_uv(Vec3::ZERO).is_none());
    }

    #[test]
    fn test_ibl_mip_chain_level_lengths_and_blur() {
        // 4x4 faces so the chain fits the 6-level budget.
        let size = 4u32;
        let face_texels = (size * size) as usize;
        // Base level: a checkerboard of black/white so blurring is measurable.
        let mut packed = vec![0u8; face_texels * 4 * 6];
        for face in 0..6usize {
            for y in 0..size {
                for x in 0..size {
                    let i = (face * face_texels + (y * size + x) as usize) * 4;
                    let on = (x + y) % 2 == 0;
                    let v = if on { 255u8 } else { 0u8 };
                    packed[i] = v;
                    packed[i + 1] = v;
                    packed[i + 2] = v;
                    packed[i + 3] = 255;
                }
            }
        }
        let chain = build_ibl_mip_chain(size, &packed, ibl_mip_count(size));
        assert_eq!(chain.len(), ibl_mip_count(size) as usize);
        for (level, bytes) in chain.iter().enumerate() {
            let dim = ibl_mip_dim(size, level as u32);
            assert_eq!(bytes.len(), (dim * dim * 4 * 6) as usize, "level {level}");
        }
        // Base level is the untouched source (linear round-trip within rounding).
        assert!(chain[0]
            .chunks_exact(4)
            .zip(packed.chunks_exact(4))
            .all(|(a, b)| (a[0] as i16 - b[0] as i16).abs() <= 1));
        // The coarsest level is a wide-cone average: the checkerboard contrast
        // must collapse toward mid grey rather than stay black/white. Because
        // the blur runs in linear light, sRGB(0.5) ≈ 188 is the expected center.
        let coarsest = chain.last().unwrap();
        let mean: f32 = coarsest.chunks_exact(4).map(|p| p[0] as f32).sum::<f32>()
            / coarsest.chunks_exact(4).count() as f32;
        assert!((mean - 188.0).abs() < 12.0, "coarsest mean {mean}");
        assert!(coarsest.chunks_exact(4).all(|p| p[0] > 120 && p[0] < 235));
    }

    #[test]
    fn test_ibl_prefilter_of_uniform_cubemap_is_preserved() {
        let size = 4u32;
        let face_texels = (size * size) as usize;
        let mut packed = vec![0u8; face_texels * 4 * 6];
        for px in packed.chunks_exact_mut(4) {
            px.copy_from_slice(&[128, 128, 128, 255]);
        }
        let chain = build_ibl_mip_chain(size, &packed, ibl_mip_count(size));
        // A constant environment must survive prefiltering unchanged at every mip.
        for (level, bytes) in chain.iter().enumerate() {
            for px in bytes.chunks_exact(4) {
                assert!(
                    (px[0] as i16 - 128).abs() <= 2,
                    "level {level} drifted to {}",
                    px[0]
                );
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[cfg(feature = "ash-loaded")]
fn ash_entry() -> Result<ash::Entry, String> {
    unsafe { ash::Entry::load() }.map_err(|e| e.to_string())
}

#[cfg(not(target_arch = "wasm32"))]
#[cfg(not(feature = "ash-loaded"))]
fn ash_entry() -> Result<ash::Entry, String> {
    Ok(ash::Entry::linked())
}
