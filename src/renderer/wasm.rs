// Copyright(C) 2016-2026 Chris Liebert
//
// WASM-safe subset of the `renderer` module's public API (B-043).
//
// The native `crate::renderer` module pulls in `ash`, `ash-window`, `winit`,
// and `raw-window-handle`, none of which compile for `wasm32-unknown-unknown`
// (ash 0.38's `loaded` feature requires `libloading`, which is not wasm-compatible).
// This module exposes the same type names the `backend::RendererBackend` trait and
// CPU-side consumers (scene graph, BVH, tests) reference, so the portable half of
// quick-3d (scene loading, scene graph, culling, math) builds for wasm while the
// GPU backend stays native-only.

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};

use crate::camera::Camera;
use crate::common::{AlphaMode, BoundingSphere, Mesh};
use crate::shader::ShaderError;

const SHADOW_MAP_SIZE: u32 = 2048;

/// Vertex format for unlit editor overlays (world grid, selection wireframes, gizmos).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable)]
pub struct OverlayVertex {
    pub position: [f32; 3],
    pub color: [f32; 4],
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

/// Per-mesh GPU resource bookkeeping mirrored from the native `renderer` module
/// so the backend trait signature stays identical across targets.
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
}

/// Per-frame rendering and visibility culling statistics from the last rendered frame.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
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
    pub lod_selections: usize,
    pub auto_batches: usize,
    /// Forward+ clustered light culling active for the frame.
    pub forward_plus: bool,
    /// Compositor passes that ran, in execution order (B-091 mirror for wasm32).
    pub post_passes: PostPassSet,
}

/// Compositor pass kinds, mirroring `quick3d::renderer::PostPass` for wasm32 (B-091).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum PostPass {
    Lit,
    Ssao,
    Ssr,
    Oit,
    Bloom,
    Tonemap,
    Fxaa,
    Ui,
}

impl PostPass {
    /// Stable pass identifier (`"lit"`, `"ssao"`, `"ssr"`, `"oit"`, `"bloom"`, `"tonemap"`, `"fxaa"`, `"ui"`).
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            PostPass::Lit => "lit",
            PostPass::Ssao => "ssao",
            PostPass::Ssr => "ssr",
            PostPass::Oit => "oit",
            PostPass::Bloom => "bloom",
            PostPass::Tonemap => "tonemap",
            PostPass::Fxaa => "fxaa",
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
            "fxaa" | "aa" | "antialiasing" => Some(PostPass::Fxaa),
            "ui" | "overlay" | "overlays" => Some(PostPass::Ui),
            _ => None,
        }
    }

    const ALL: [PostPass; 8] = [
        PostPass::Lit,
        PostPass::Ssao,
        PostPass::Ssr,
        PostPass::Oit,
        PostPass::Bloom,
        PostPass::Tonemap,
        PostPass::Fxaa,
        PostPass::Ui,
    ];

    const fn bit(self) -> u8 {
        match self {
            PostPass::Lit => 1,
            PostPass::Ssr => 2,
            PostPass::Bloom => 4,
            PostPass::Tonemap => 8,
            PostPass::Ui => 16,
            PostPass::Ssao => 32,
            PostPass::Oit => 64,
            PostPass::Fxaa => 128,
        }
    }
}

/// `Copy` set of compositor pass kinds executed in a frame (B-091, wasm32 mirror).
///
/// Kept as a bitmask so the wasm32 `RenderStats` stays `Copy`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct PostPassSet(pub u8);

impl PostPassSet {
    /// Empty set.
    #[must_use]
    pub const fn empty() -> Self {
        Self(0)
    }

    /// The default compositor chain: lit → SSAO → SSR → bloom → tonemap → UI.
    #[must_use]
    pub const fn default_chain() -> Self {
        Self(1 | 2 | 4 | 8 | 16 | 32)
    }

    /// Adds `pass` to the set.
    pub fn insert(&mut self, pass: PostPass) {
        self.0 |= pass.bit();
    }

    /// Whether `pass` is in the set.
    #[must_use]
    pub const fn contains(self, pass: PostPass) -> bool {
        self.0 & pass.bit() != 0
    }

    /// Number of passes in the set.
    #[must_use]
    pub const fn len(self) -> usize {
        self.0.count_ones() as usize
    }

    /// Whether the set is empty.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Passes in canonical `Lit → Ssao → Ssr → Bloom → Tonemap → Ui` order.
    #[must_use]
    pub fn iter(self) -> impl Iterator<Item = PostPass> {
        PostPass::ALL.into_iter().filter(move |p| self.contains(*p))
    }
}

/// Renderer errors that can occur without a Vulkan device (CPU-side validation).
#[derive(Debug)]
pub enum RendererError {
    EmptySceneError,
    ImageLoadingError(image::ImageError),
    ShaderError(ShaderError),
    VulkanError(String),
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

/// Color space used when uploading RGBA8 textures to the GPU.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum TextureColorSpace {
    /// sRGB-encoded color data (e.g., albedo/diffuse maps).
    #[default]
    Srgb,
    /// Linear non-color data (e.g., normal, roughness, metallic maps).
    Linear,
}

/// Backend-ready PBR material parameters with resolved texture slot indices.
#[derive(Clone, Debug, PartialEq)]
pub struct ResolvedMaterial {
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

/// HDR-to-LDR tonemapping curve selector (WASM parity mirror of `renderer::post::TonemapMode`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum TonemapMode {
    #[default]
    Aces,
    Agx,
    Reinhard,
    None,
}

/// Runtime parameters for HDR bloom (WASM parity mirror of `renderer::post::BloomConfig`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct BloomConfig {
    pub threshold: f32,
    pub knee: f32,
    pub intensity: f32,
    pub mip_levels: usize,
    pub blur_sigma: f32,
}

impl Default for BloomConfig {
    fn default() -> Self {
        Self {
            threshold: 1.0,
            knee: 0.5,
            intensity: 0.25,
            mip_levels: 5,
            blur_sigma: 1.5,
        }
    }
}

/// Runtime parameters for half-res SSAO (WASM parity mirror of `renderer::post::SsaoConfig`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SsaoConfig {
    pub radius: f32,
    pub bias: f32,
    pub intensity: f32,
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

/// Quality preset for FXAA (WASM parity mirror of `renderer::post::FxaaQuality`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum FxaaQuality {
    Low,
    #[default]
    Medium,
    High,
    Extreme,
}

/// Runtime parameters for FXAA (WASM parity mirror of `renderer::post::FxaaConfig`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct FxaaConfig {
    pub enabled: bool,
    pub quality: FxaaQuality,
    pub edge_threshold: f32,
    pub edge_threshold_min: f32,
    pub subpix_quality: f32,
}

impl Default for FxaaConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            quality: FxaaQuality::Medium,
            edge_threshold: 0.166,
            edge_threshold_min: 0.0625,
            subpix_quality: 0.75,
        }
    }
}

/// Runtime parameters for linear-HDR exponential fog (WASM parity mirror of `renderer::post::FogConfig`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct FogConfig {
    pub enabled: bool,
    pub color: [f32; 3],
    pub density: f32,
    pub start_distance: f32,
    pub max_opacity: f32,
    pub height_density: f32,
    pub height_falloff: f32,
    pub height_base: f32,
    pub horizon_color: [f32; 3],
    pub aerial_perspective: f32,
    pub sun_color: [f32; 3],
    pub sun_intensity: f32,
    pub sun_exponent: f32,
}

impl Default for FogConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            color: [0.55, 0.65, 0.78],
            density: 0.015,
            start_distance: 2.0,
            max_opacity: 1.0,
            height_density: 0.02,
            height_falloff: 0.12,
            height_base: 0.0,
            horizon_color: [0.72, 0.80, 0.92],
            aerial_perspective: 0.65,
            sun_color: [1.0, 0.88, 0.68],
            sun_intensity: 0.35,
            sun_exponent: 12.0,
        }
    }
}
