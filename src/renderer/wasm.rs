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
pub use crate::backend::BackendCapabilities;

#[cfg(target_arch = "wasm32")]
use crate::common::{AlphaMode, BoundingSphere, Mesh};
use crate::shader::ShaderError;

const SHADOW_MAP_SIZE: u32 = 2048;

/// Determinant-guarded normal matrix helper mirroring `renderer::types::compute_normal_matrix_cols_pub`.
pub(crate) fn compute_normal_matrix_cols_pub(model: Mat4) -> [[f32; 4]; 3] {
    let m3 = glam::Mat3::from_mat4(model);
    let det = m3.determinant();
    let nm = if det.is_finite() && det.abs() > 1e-8 {
        m3.inverse().transpose()
    } else {
        glam::Mat3::IDENTITY
    };
    let cols = nm.to_cols_array_2d();
    [
        [cols[0][0], cols[0][1], cols[0][2], 0.0],
        [cols[1][0], cols[1][1], cols[1][2], 0.0],
        [cols[2][0], cols[2][1], cols[2][2], 0.0],
    ]
}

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

/// Texture sampler filtering configuration (WASM parity mirror of `renderer::types::SamplerConfig`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SamplerConfig {
    /// Requested anisotropic filtering level (`1.0` disables anisotropy; typical `1.0..=16.0`).
    pub anisotropy: f32,
    /// Mipmap LOD bias applied during texture sampling.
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
    #[must_use]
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

/// Runtime parameters for cubic 3D LUT color grading (WASM parity mirror).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct LutConfig {
    pub enabled: bool,
    pub intensity: f32,
    pub size: u32,
}

impl Default for LutConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            intensity: 1.0,
            size: 16,
        }
    }
}

/// Runtime parameters for Depth of Field bokeh blur (WASM parity mirror).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct DepthOfFieldConfig {
    pub enabled: bool,
    pub focus_distance: f32,
    pub focus_range: f32,
    pub max_blur_radius: f32,
}

impl Default for DepthOfFieldConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            focus_distance: 10.0,
            focus_range: 5.0,
            max_blur_radius: 8.0,
        }
    }
}

/// Runtime parameters for camera motion blur (WASM parity mirror).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct MotionBlurConfig {
    pub enabled: bool,
    pub strength: f32,
    pub max_pixels: f32,
    pub samples: u32,
}

impl Default for MotionBlurConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            strength: 0.5,
            max_pixels: 24.0,
            samples: 8,
        }
    }
}

/// Browser-side WebGPU renderer wrapper (`wasm32` + `feature = "webgpu"`).
#[cfg(all(target_arch = "wasm32", feature = "webgpu"))]
pub struct WebGpuRenderer {
    pub scene: crate::scene::Scene,
    scene_graph: std::cell::RefCell<crate::scenegraph::SceneGraph>,
    cull_bvh: std::cell::RefCell<crate::scenegraph::CullBvh>,
    mesh_infos: Vec<MeshRenderInfo>,
    backend: std::cell::RefCell<crate::backend::webgpu::WebGpuBackend>,
    last_stats: std::cell::RefCell<RenderStats>,
}

#[cfg(all(target_arch = "wasm32", feature = "webgpu"))]
pub use crate::backend::webgpu::{WebGpuBackendPreference, WebGpuConfig};

#[cfg(all(target_arch = "wasm32", feature = "webgpu"))]
impl WebGpuRenderer {
    /// Async constructor creating a WebGPU renderer attached to a browser `HtmlCanvasElement`.
    pub async fn from_canvas(
        canvas: web_sys::HtmlCanvasElement,
        scene: crate::scene::Scene,
    ) -> Result<Self, RendererError> {
        Self::from_canvas_with_config(canvas, scene, WebGpuConfig::default()).await
    }

    /// Async constructor creating a WebGPU renderer with an explicit [`WebGpuConfig`].
    pub async fn from_canvas_with_config(
        canvas: web_sys::HtmlCanvasElement,
        scene: crate::scene::Scene,
        config: WebGpuConfig,
    ) -> Result<Self, RendererError> {
        let width = canvas.width().max(1);
        let height = canvas.height().max(1);
        let backend = crate::backend::webgpu::WebGpuBackend::from_canvas(
            canvas, width, height, config,
        )
        .await?;
        Ok(Self::from_backend(backend, scene))
    }

    /// Async constructor alias matching `Renderer::new_webgpu` on native targets.
    pub async fn new_webgpu(
        canvas: web_sys::HtmlCanvasElement,
        scene: crate::scene::Scene,
    ) -> Result<Self, RendererError> {
        Self::from_canvas(canvas, scene).await
    }

    /// Headless browser/worker constructor without a canvas surface.
    pub async fn new_headless(
        width: u32,
        height: u32,
        scene: crate::scene::Scene,
    ) -> Result<Self, RendererError> {
        let backend = crate::backend::webgpu::WebGpuBackend::new_headless(
            width,
            height,
            crate::backend::webgpu::WebGpuConfig::default(),
        )
        .await?;
        Ok(Self::from_backend(backend, scene))
    }

    fn from_backend(
        mut backend: crate::backend::webgpu::WebGpuBackend,
        scene: crate::scene::Scene,
    ) -> Self {
        use crate::backend::RendererBackend;
        let scene_graph = crate::scenegraph::SceneGraph::from_scene(&scene);
        let cull_bvh = crate::scenegraph::CullBvh::build(&scene_graph, 16);
        let mesh_infos = scene
            .meshes
            .iter()
            .map(|mesh| {
                let mat = scene.materials.get(mesh.material_index);
                let diffuse = mat.map(|m| m.diffuse).unwrap_or([0.8, 0.8, 0.8]);
                MeshRenderInfo {
                    first_index: 0,
                    index_count: mesh.indices.len() as u32,
                    texture_index: 0,
                    material_index: mat.map(|_| mesh.material_index),
                    alpha_mode: mat.map(|m| m.alpha_mode).unwrap_or(AlphaMode::Opaque),
                    double_sided: mat.map(|m| m.double_sided).unwrap_or(false),
                    material_diffuse: [diffuse[0], diffuse[1], diffuse[2], 0.0],
                    alive: true,
                    has_custom_buffers: false,
                }
            })
            .collect();
        backend.set_scene_bounds(scene_graph.compute_scene_bounds());
        Self {
            scene,
            scene_graph: std::cell::RefCell::new(scene_graph),
            cull_bvh: std::cell::RefCell::new(cull_bvh),
            mesh_infos,
            backend: std::cell::RefCell::new(backend),
            last_stats: std::cell::RefCell::new(RenderStats::default()),
        }
    }

    /// Active backend name (`"webgpu"`).
    #[must_use]
    pub fn backend_name(&self) -> &'static str {
        "webgpu"
    }

    /// Query runtime backend capabilities and limits.
    #[must_use]
    pub fn capabilities(&self) -> BackendCapabilities {
        self.backend.borrow().backend_capabilities()
    }

    /// Returns `true` when running on a downlevel (e.g. WebGL2) adapter.
    #[must_use]
    pub fn is_downlevel(&self) -> bool {
        self.backend.borrow().is_downlevel()
    }

    /// Active graphics API label reported by the adapter (`"webgpu"`, `"webgl2"`, etc.).
    #[must_use]
    pub fn adapter_backend_name(&self) -> &'static str {
        self.backend.borrow().backend_label()
    }

    /// Adapter device name string.
    #[must_use]
    pub fn adapter_name(&self) -> String {
        self.backend.borrow().adapter_info().name
    }

    /// Human-readable capability report detailing active vs degraded features.
    #[must_use]
    pub fn active_feature_report(&self) -> String {
        self.backend.borrow().active_feature_report()
    }

    /// Returns active MSAA sample count (`1`, `2`, or `4`).
    #[must_use]
    pub fn msaa_samples(&self) -> u32 {
        self.backend.borrow().msaa_samples()
    }

    /// Update requested MSAA sample count (clamped to adapter limits).
    pub fn set_msaa_samples(&self, samples: u32) {
        self.backend.borrow_mut().set_msaa_samples(samples);
    }

    pub fn set_shadows_enabled(&self, enabled: bool) {
        use crate::backend::RendererBackend;
        self.backend.borrow_mut().set_shadows_enabled(enabled);
    }

    pub fn set_skybox_enabled(&self, enabled: bool) {
        use crate::backend::RendererBackend;
        self.backend.borrow_mut().set_skybox_enabled(enabled);
    }

    pub fn set_forward_plus_enabled(&self, enabled: bool) {
        use crate::backend::RendererBackend;
        self.backend.borrow_mut().set_forward_plus_enabled(enabled);
    }

    pub fn set_oit_enabled(&self, enabled: bool) {
        use crate::backend::RendererBackend;
        self.backend.borrow_mut().set_oit_enabled(enabled);
    }

    pub fn set_tonemapping_enabled(&self, enabled: bool) {
        use crate::backend::RendererBackend;
        self.backend.borrow_mut().set_tonemapping_enabled(enabled);
    }

    pub fn set_tonemap_mode(&self, mode: TonemapMode) {
        use crate::backend::webgpu::post::WebGpuTonemapMode;
        let mapped = match mode {
            TonemapMode::Aces => WebGpuTonemapMode::Aces,
            TonemapMode::Agx => WebGpuTonemapMode::Agx,
            TonemapMode::Reinhard => WebGpuTonemapMode::Reinhard,
            TonemapMode::None => WebGpuTonemapMode::None,
        };
        self.backend.borrow_mut().post_processor_mut().settings.tonemap_mode = mapped;
    }

    pub fn set_exposure(&self, exposure: f32) {
        use crate::backend::RendererBackend;
        self.backend.borrow_mut().set_exposure(exposure);
    }

    pub fn set_bloom_enabled(&self, enabled: bool) {
        use crate::backend::webgpu::post::WebGpuPostPass;
        self.backend
            .borrow_mut()
            .post_processor_mut()
            .settings
            .set_pass_enabled(WebGpuPostPass::Bloom, enabled);
    }

    pub fn set_ssao_enabled(&self, enabled: bool) {
        use crate::backend::webgpu::post::WebGpuPostPass;
        self.backend
            .borrow_mut()
            .post_processor_mut()
            .settings
            .set_pass_enabled(WebGpuPostPass::Ssao, enabled);
    }

    pub fn set_fxaa_enabled(&self, enabled: bool) {
        let mut backend = self.backend.borrow_mut();
        let settings = &mut backend.post_processor_mut().settings;
        settings.fxaa_enabled = enabled;
        settings.set_pass_enabled(crate::backend::webgpu::post::WebGpuPostPass::Fxaa, enabled);
    }

    pub fn set_fog_enabled(&self, enabled: bool) {
        self.backend.borrow_mut().post_processor_mut().settings.fog_enabled = enabled;
    }

    pub fn set_local_lights_enabled(&self, enabled: bool) {
        use crate::backend::RendererBackend;
        self.backend.borrow_mut().set_local_lights_enabled(enabled);
    }

    pub fn add_point_light(&self, position: Vec3, color: [f32; 3], intensity: f32, range: f32) {
        let mut backend = self.backend.borrow_mut();
        let rec = crate::backend::webgpu::lighting::WebGpuLightRecord {
            kind: crate::backend::webgpu::lighting::WebGpuLightKind::Point,
            position,
            color,
            intensity,
            range,
            ..Default::default()
        };
        let _ = backend.add_light_record(rec);
    }

    /// Upload the scene's textures, materials, and meshes into the WebGPU backend.
    pub fn upload_scene(&self) -> Result<(), RendererError> {
        use std::collections::HashMap;
        use crate::backend::RendererBackend;

        let mut backend = self.backend.borrow_mut();
        let mut tex_slots: HashMap<String, usize> = HashMap::new();
        for (i, blob) in self.scene.images.iter().enumerate() {
            let Ok(img) = image::load_from_memory(&blob.image) else {
                continue;
            };
            let rgba = img.to_rgba8();
            let (w, h) = rgba.dimensions();
            if backend
                .upload_texture_slot(i, false, rgba.as_raw(), w, h, TextureColorSpace::Srgb)
                .is_ok()
            {
                tex_slots.insert(blob.name.clone(), i);
            }
        }
        let lookup = |name: &str| -> Option<usize> {
            if name.is_empty() {
                None
            } else {
                tex_slots.get(name).copied()
            }
        };
        for (i, mat) in self.scene.materials.iter().enumerate() {
            let resolved = ResolvedMaterial {
                diffuse: mat.diffuse,
                albedo_slot: lookup(&mat.diffuse_texname),
                normal_slot: lookup(&mat.normal_texname),
                roughness_slot: lookup(&mat.roughness_texname),
                metallic_slot: lookup(&mat.metallic_texname),
                height_slot: lookup(&mat.height_texname),
                emissive_slot: lookup(&mat.emissive_texname),
                ao_slot: lookup(&mat.ao_texname),
                clearcoat_normal_slot: lookup(&mat.clearcoat_normal_texname),
                parallax_enabled: mat.parallax_enabled,
                metallic_factor: mat.metallic_factor,
                roughness_factor: mat.roughness_factor,
                opacity: mat.opacity,
                alpha_mode: mat.alpha_mode,
                double_sided: mat.double_sided,
                uv_scale: mat.uv_scale,
                uv_offset: mat.uv_offset,
                emissive_factor: mat.emissive_factor,
                unlit: mat.unlit,
                clearcoat_factor: mat.clearcoat_factor,
                clearcoat_roughness: mat.clearcoat_roughness,
                sheen_color: mat.sheen_color,
                sheen_roughness: mat.sheen_roughness,
                transmission_factor: mat.transmission_factor,
                ior: mat.ior,
            };
            let _ = backend.upsert_material_slot(i, true, &resolved);
        }
        for (i, mesh) in self.scene.meshes.iter().enumerate() {
            let model = *mesh.matrix.borrow();
            let normal_cols = compute_normal_matrix_cols_pub(model);
            let _ = backend.upsert_mesh_slot(i, true, mesh, model, normal_cols);
        }
        Ok(())
    }

    /// Replace the active scene, clearing previous GPU slots and uploading the new scene.
    pub fn replace_scene(&mut self, scene: crate::scene::Scene) -> Result<(), RendererError> {
        use crate::backend::RendererBackend;

        let old_meshes = self.scene.meshes.len();
        let old_mats = self.scene.materials.len();
        let old_texs = self.scene.images.len();

        {
            let mut backend = self.backend.borrow_mut();
            for i in 0..old_meshes {
                backend.remove_mesh_slot(i);
            }
            for i in 0..old_mats {
                backend.remove_material_slot(i);
            }
            for i in 0..old_texs {
                backend.remove_texture_slot(i);
            }
        }

        let scene_graph = crate::scenegraph::SceneGraph::from_scene(&scene);
        let cull_bvh = crate::scenegraph::CullBvh::build(&scene_graph, 16);
        let mesh_infos = scene
            .meshes
            .iter()
            .map(|mesh| {
                let mat = scene.materials.get(mesh.material_index);
                let diffuse = mat.map(|m| m.diffuse).unwrap_or([0.8, 0.8, 0.8]);
                MeshRenderInfo {
                    first_index: 0,
                    index_count: mesh.indices.len() as u32,
                    texture_index: 0,
                    material_index: mat.map(|_| mesh.material_index),
                    alpha_mode: mat.map(|m| m.alpha_mode).unwrap_or(AlphaMode::Opaque),
                    double_sided: mat.map(|m| m.double_sided).unwrap_or(false),
                    material_diffuse: [diffuse[0], diffuse[1], diffuse[2], 0.0],
                    alive: true,
                    has_custom_buffers: false,
                }
            })
            .collect();
        self.backend
            .borrow_mut()
            .set_scene_bounds(scene_graph.compute_scene_bounds());
        self.scene = scene;
        *self.scene_graph.borrow_mut() = scene_graph;
        *self.cull_bvh.borrow_mut() = cull_bvh;
        self.mesh_infos = mesh_infos;
        self.upload_scene()
    }

    /// Returns `true` if the underlying WebGPU device has been lost.
    #[must_use]
    pub fn is_device_lost(&self) -> bool {
        use crate::backend::RendererBackend;
        self.backend.borrow().is_device_lost()
    }

    /// Register a callback invoked when the WebGPU device is lost.
    pub fn set_device_lost_callback(&self, cb: crate::backend::webgpu::ErrorCallback) {
        use crate::backend::RendererBackend;
        self.backend.borrow_mut().set_device_lost_callback(cb);
    }

    /// Register a callback invoked on uncaptured WebGPU errors.
    pub fn set_uncaptured_error_callback(&self, cb: crate::backend::webgpu::ErrorCallback) {
        use crate::backend::RendererBackend;
        self.backend.borrow_mut().set_uncaptured_error_callback(cb);
    }

    /// Render a single frame to the configured canvas surface.
    pub fn render_with_extent(
        &self,
        shader: &crate::shader::Shader,
        camera: &Camera,
        width: u32,
        height: u32,
    ) -> Result<RenderStats, RendererError> {
        use crate::backend::RendererBackend;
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
        Ok(stats)
    }

    /// Stats recorded from the last rendered frame.
    #[must_use]
    pub fn last_stats(&self) -> RenderStats {
        *self.last_stats.borrow()
    }
}
