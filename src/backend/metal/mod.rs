// Copyright (C) 2016-2026 Chris Liebert

pub(crate) mod pipeline;
#[cfg(target_os = "macos")]
pub(crate) mod post;
pub(crate) mod shaders;

#[cfg(target_os = "macos")]
pub use self::pipeline::MetalCommandPipeline;
// Native Apple Metal surface integration (GH #23, B-034).
//
// This module provides the macOS-only window/surface plumbing for the Metal
// backend: a `MetalSurface` that owns a CAMetalLayer drawable surface over a
// winit-created window, plus a `MetalCanvasHandle` external-embedding path
// (NSView / CAMetalLayer / MTLDevice). The actual command-encoding pipeline
// (B-035) and MSL shader compilation (B-036) build on these handles.
//
// Surface/device objects are real Obj-C handles (apple-metal `MetalDevice`,
// raw-window-metal `Layer`, objc2-quartz-core `CAMetalLayer`). They can be
// created on any thread, but installing a layer into an NSView and reading
// window-backed handles must happen on the main thread.

use crate::backend::{BackendKind, RendererBackend};
use crate::camera::Camera;
use crate::common::{generate_pbr_vertices, BoundingSphere, Mesh, VertexPbr};
use crate::renderer::{
    MeshRenderInfo, OverlayBatch, OverlayVertex, RenderStats, RendererError, ResolvedMaterial,
    TextureColorSpace,
};
use crate::scene::Scene;
use crate::scenegraph::{CullBvh, SceneGraph};
use crate::shader::Shader;

use glam::Mat4;

/// Native handle bundle for an externally-provided Metal canvas
/// (e.g. an NSView embedded in a host GUI toolkit). Mirrors the Vulkan
/// `raw-window-handle` embedding path used by `Renderer::from_window_handle`.
#[derive(Copy, Clone, Debug)]
pub struct MetalCanvasHandle {
    /// `id<MTLDevice>` pointer (null → the system default device is created
    /// lazily on first use, mirroring the Vulkan physical-device fallback).
    pub device: *const std::ffi::c_void,
    /// `CAMetalLayer` backing view pointer (null → a CAMetalLayer is created
    /// from scratch, detached from any view until a host attaches it).
    pub layer: *mut std::ffi::c_void,
    /// Initial drawable extent in physical pixels.
    pub extent: (u32, u32),
}

/// Resolve a raw `id<MTLDevice>` pointer (+1 owned) into a retained protocol object.
///
/// # Safety
/// `ptr` must be a valid `id<MTLDevice>` whose ownership the caller transfers.
#[must_use]
pub unsafe fn retain_metal_device(ptr: *mut std::ffi::c_void) -> Option<RetainedMetalDevice> {
    use objc2::rc::Retained;
    use objc2::runtime::ProtocolObject;

    if ptr.is_null() {
        return None;
    }
    let proto =
        unsafe { Retained::retain(ptr.cast::<ProtocolObject<dyn objc2_metal::MTLDevice>>()) }?;
    Some(RetainedMetalDevice(proto))
}

/// Per-draw CPU-side block bound at MSL buffer indices 4-6 for each draw:
/// `model` (buffer 4), `normalCols` (buffer 5), `materialDiffuse` (buffer 6).
/// The three fields are laid out contiguously so the MSL `DrawBlock` struct
/// maps 1:1 (offsets 0 / 64 / 128 bytes).
#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct MetalDrawBlock {
    model: [[f32; 4]; 4],
    normal_cols: [[f32; 4]; 4],
    material_diffuse: [f32; 4],
}

#[cfg(target_os = "macos")]
impl MetalDrawBlock {
    /// Byte offset of the `normalCols` field within the block (buffer 5).
    const NORMAL_COLS_OFFSET: usize = std::mem::size_of::<[[f32; 4]; 4]>();
    /// Byte offset of the `material_diffuse` field within the block (buffer 6).
    const DIFFUSE_OFFSET: usize = 2 * std::mem::size_of::<[[f32; 4]; 4]>();

    #[must_use]
    fn from_parts(model: glam::Mat4, normal_cols: &[[f32; 4]; 3], diffuse: [f32; 4]) -> Self {
        let (model4, normal4) = build_metal_draw_matrices(model, normal_cols);
        Self {
            model: model4.to_cols_array_2d(),
            normal_cols: normal4,
            material_diffuse: diffuse,
        }
    }
}

/// Number of overlapping frames kept in flight on the Metal command queue
/// (triple-buffered ring for `FrameUniforms` and packed per-draw blocks).
#[cfg(target_os = "macos")]
const METAL_FRAMES_IN_FLIGHT: usize = 3;

/// Constant-buffer offset alignment required by macOS Metal (`setVertexBufferOffset`).
#[cfg(target_os = "macos")]
const METAL_CONSTANT_BUFFER_ALIGN: usize = 256;

/// Aligned byte stride of one `MetalDrawBlock` inside the per-frame draw ring.
#[cfg(target_os = "macos")]
const METAL_DRAW_BLOCK_STRIDE: usize =
    (std::mem::size_of::<MetalDrawBlock>() + METAL_CONSTANT_BUFFER_ALIGN - 1)
        & !(METAL_CONSTANT_BUFFER_ALIGN - 1);

/// Mirrors `MaterialUniforms` in `src/backend/metal/shaders.rs` and `src/renderer/types.rs` (144 bytes).
#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct MetalMaterialUniforms {
    /// x = metallicFactor, y = roughnessFactor, z = opacity, w = alphaCutoff (< 0 disables cutout)
    pbr_params: [f32; 4],
    /// xy = uvScale, zw = uvOffset
    uv_transform: [f32; 4],
    /// x = hasAlbedo, y = hasNormal, z = hasRoughness, w = hasMetallic
    map_flags: [f32; 4],
    /// x = parallaxEnabled, y = parallaxScale, z = hasHeight, w = hasEmissive
    parallax_params: [f32; 4],
    /// rgb = linear emissiveFactor, w = unlit (0.0 or 1.0)
    emissive_params: [f32; 4],
    /// x = hasAo, y = aoStrength, zw = reserved
    ao_params: [f32; 4],
    /// x = clearcoatFactor, y = clearcoatRoughness, z = hasClearcoatNormal, w = reserved (B-142)
    clearcoat_params: [f32; 4],
    /// rgb = sheenColor, w = sheenRoughness (B-142)
    sheen_params: [f32; 4],
    /// x = transmissionFactor, y = ior (default 1.5), zw = reserved (B-142)
    transmission_params: [f32; 4],
}

#[cfg(target_os = "macos")]
impl Default for MetalMaterialUniforms {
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

/// Aligned byte stride of one `MetalMaterialUniforms` inside the per-frame material ring.
#[cfg(target_os = "macos")]
const METAL_MAT_BLOCK_STRIDE: usize =
    (std::mem::size_of::<MetalMaterialUniforms>() + METAL_CONSTANT_BUFFER_ALIGN - 1)
        & !(METAL_CONSTANT_BUFFER_ALIGN - 1);

#[cfg(target_os = "macos")]
const METAL_SHADOW_MAP_SIZE: u32 = 2048;

/// Zero-allocation draw-list planner into caller-owned scratch buffers: drops
/// explicitly dead/empty meshes, collects opaque draws sorted by texture index
/// for state-change minimization, and collects `AlphaMode::Blend` draws sorted
/// back-to-front (farthest first).
#[cfg(target_os = "macos")]
fn plan_metal_draw_list_into(
    visible_meshes: &[usize],
    mesh_infos: &[MeshRenderInfo],
    scene_meshes: &[Mesh],
    camera_pos: glam::Vec3,
    opaque_out: &mut Vec<usize>,
    blended_out: &mut Vec<(f32, usize)>,
) {
    opaque_out.clear();
    blended_out.clear();
    for &mesh_idx in visible_meshes {
        match mesh_infos.get(mesh_idx) {
            Some(info) if !info.alive || info.index_count == 0 => continue,
            Some(info) => {
                if info.alpha_mode == crate::common::AlphaMode::Blend {
                    let dist_sq = scene_meshes
                        .get(mesh_idx)
                        .map(|m| {
                            m.matrix
                                .borrow()
                                .w_axis
                                .truncate()
                                .distance_squared(camera_pos)
                        })
                        .unwrap_or(0.0);
                    blended_out.push((dist_sq, mesh_idx));
                } else {
                    opaque_out.push(mesh_idx);
                }
            }
            None => opaque_out.push(mesh_idx),
        }
    }
    // Batch opaque draws by texture_index (then slot order) to cut redundant
    // setFragmentTexture / pipeline state churn on Metal.
    if !mesh_infos.is_empty() && opaque_out.len() > 1 {
        opaque_out.sort_unstable_by_key(|&idx| {
            (
                mesh_infos.get(idx).map(|i| i.texture_index).unwrap_or(0),
                idx,
            )
        });
    }
    blended_out.sort_by(|a, b| b.0.total_cmp(&a.0));
}

/// Pure draw-list planner mirroring `VulkanState::render_frame`'s visible-mesh
/// loop: drop explicitly dead/empty meshes, draw opaque first, then
/// `AlphaMode::Blend` meshes back-to-front (farthest first). Meshes without a
/// `MeshRenderInfo` entry (the macOS `Renderer` path keeps `mesh_infos`
/// empty) are treated as alive/opaque; their index counts are resolved by the
/// caller from the pipeline's mesh slots. Returns (opaque, blended) mesh
/// indices in draw order.
#[cfg(target_os = "macos")]
#[must_use]
#[allow(dead_code)]
fn plan_metal_draw_list(
    visible_meshes: &[usize],
    mesh_infos: &[MeshRenderInfo],
    alpha_modes: &[crate::common::AlphaMode],
    mesh_centers: &[glam::Vec3],
    camera_pos: glam::Vec3,
) -> (Vec<usize>, Vec<usize>) {
    let mut opaque = Vec::new();
    let mut blended: Vec<(f32, usize)> = Vec::new();
    for &mesh_idx in visible_meshes {
        match mesh_infos.get(mesh_idx) {
            Some(info) if !info.alive || info.index_count == 0 => continue,
            Some(info) => {
                // The `alpha_modes` side table mirrors the scene meshes; prefer
                // its entry when present (defensive: info.alpha_mode agrees).
                let blend = alpha_modes
                    .get(mesh_idx)
                    .map(|m| *m == crate::common::AlphaMode::Blend)
                    .unwrap_or(false)
                    || info.alpha_mode == crate::common::AlphaMode::Blend;
                if blend {
                    let dist_sq = mesh_centers
                        .get(mesh_idx)
                        .map(|c| c.distance_squared(camera_pos))
                        .unwrap_or(0.0);
                    blended.push((dist_sq, mesh_idx));
                } else {
                    opaque.push(mesh_idx);
                }
            }
            // No info entry (macOS Renderer path): treat as alive opaque.
            None => opaque.push(mesh_idx),
        }
    }
    blended.sort_by(|a, b| b.0.total_cmp(&a.0));
    (opaque, blended.into_iter().map(|(_, idx)| idx).collect())
}

/// One frame draw entry: the mesh slot to draw plus its CPU-side draw-block
/// contents (model matrix, normal columns, material diffuse). `instance_count`
/// is 0 when the mesh has no instance buffer (identity model transform).
#[cfg(target_os = "macos")]
#[derive(Copy, Clone, Debug)]
pub struct MetalFrameDraw {
    slot_idx: usize,
    index_count: usize,
    instance_count: usize,
    texture_index: usize,
    normal_texture_index: Option<usize>,
    roughness_texture_index: Option<usize>,
    metallic_texture_index: Option<usize>,
    emissive_texture_index: Option<usize>,
    ao_texture_index: Option<usize>,
    clearcoat_normal_texture_index: Option<usize>,
    emissive_factor: [f32; 3],
    unlit: bool,
    clearcoat_factor: f32,
    clearcoat_roughness: f32,
    sheen_color: [f32; 3],
    sheen_roughness: f32,
    transmission_factor: f32,
    ior: f32,
    model: glam::Mat4,
    normal_cols: [[f32; 4]; 3],
    diffuse: [f32; 4],
    opacity: f32,
    alpha_cutoff: f32,
    is_blend: bool,
    double_sided: bool,
    metallic_factor: f32,
    roughness_factor: f32,
    uv_scale: [f32; 2],
    uv_offset: [f32; 2],
    has_albedo_map: bool,
}

#[cfg(target_os = "macos")]
impl MetalFrameDraw {
    #[must_use]
    fn new(
        slot_idx: usize,
        index_count: usize,
        instance_count: usize,
        texture_index: usize,
        model: glam::Mat4,
        normal_cols: [[f32; 4]; 3],
        diffuse: [f32; 4],
    ) -> Self {
        Self {
            slot_idx,
            index_count,
            instance_count,
            texture_index,
            normal_texture_index: None,
            roughness_texture_index: None,
            metallic_texture_index: None,
            emissive_texture_index: None,
            ao_texture_index: None,
            clearcoat_normal_texture_index: None,
            emissive_factor: [0.0, 0.0, 0.0],
            unlit: false,
            clearcoat_factor: 0.0,
            clearcoat_roughness: 0.0,
            sheen_color: [0.0, 0.0, 0.0],
            sheen_roughness: 0.0,
            transmission_factor: 0.0,
            ior: crate::common::DEFAULT_IOR,
            model,
            normal_cols,
            diffuse,
            opacity: 1.0,
            alpha_cutoff: -1.0,
            is_blend: false,
            double_sided: false,
            metallic_factor: 0.0,
            roughness_factor: 0.85,
            uv_scale: [1.0, 1.0],
            uv_offset: [0.0, 0.0],
            has_albedo_map: diffuse[3] > 0.5,
        }
    }

    #[must_use]
    fn with_alpha(mut self, opacity: f32, alpha_cutoff: f32, is_blend: bool) -> Self {
        self.opacity = opacity.clamp(0.0, 1.0);
        self.alpha_cutoff = alpha_cutoff;
        self.is_blend = is_blend;
        self
    }

    #[must_use]
    fn with_double_sided(mut self, double_sided: bool) -> Self {
        self.double_sided = double_sided;
        self
    }

    #[must_use]
    fn with_pbr(
        mut self,
        metallic_factor: f32,
        roughness_factor: f32,
        uv_scale: [f32; 2],
        uv_offset: [f32; 2],
        normal_tex: Option<usize>,
        rough_tex: Option<usize>,
        metal_tex: Option<usize>,
        has_albedo_map: bool,
    ) -> Self {
        self.metallic_factor = metallic_factor.clamp(0.0, 1.0);
        self.roughness_factor = roughness_factor.clamp(0.04, 1.0);
        self.uv_scale = uv_scale;
        self.uv_offset = uv_offset;
        self.normal_texture_index = normal_tex;
        self.roughness_texture_index = rough_tex;
        self.metallic_texture_index = metal_tex;
        self.has_albedo_map = has_albedo_map;
        self
    }

    #[must_use]
    #[allow(clippy::too_many_arguments)]
    fn with_pbr_extensions(
        mut self,
        clearcoat_factor: f32,
        clearcoat_roughness: f32,
        clearcoat_normal_tex: Option<usize>,
        sheen_color: [f32; 3],
        sheen_roughness: f32,
        transmission_factor: f32,
        ior: f32,
    ) -> Self {
        self.clearcoat_factor = clearcoat_factor.clamp(0.0, 1.0);
        self.clearcoat_roughness = clearcoat_roughness.clamp(0.0, 1.0);
        self.clearcoat_normal_texture_index = clearcoat_normal_tex;
        self.sheen_color = sheen_color;
        self.sheen_roughness = sheen_roughness.clamp(0.0, 1.0);
        self.transmission_factor = transmission_factor.clamp(0.0, 1.0);
        self.ior = if ior.is_finite() && ior > 0.0 {
            ior.clamp(1.0, 3.0)
        } else {
            crate::common::DEFAULT_IOR
        };
        self
    }

    #[must_use]
    fn with_emissive_ao(
        mut self,
        emissive_factor: [f32; 3],
        emissive_tex: Option<usize>,
        ao_tex: Option<usize>,
        unlit: bool,
    ) -> Self {
        self.emissive_factor = emissive_factor;
        self.emissive_texture_index = emissive_tex;
        self.ao_texture_index = ao_tex;
        self.unlit = unlit;
        self
    }

    #[must_use]
    fn material_uniforms(&self) -> MetalMaterialUniforms {
        MetalMaterialUniforms {
            pbr_params: [
                self.metallic_factor,
                self.roughness_factor,
                self.opacity,
                self.alpha_cutoff,
            ],
            uv_transform: [
                self.uv_scale[0],
                self.uv_scale[1],
                self.uv_offset[0],
                self.uv_offset[1],
            ],
            map_flags: [
                if self.has_albedo_map { 1.0 } else { 0.0 },
                if self.normal_texture_index.is_some() {
                    1.0
                } else {
                    0.0
                },
                if self.roughness_texture_index.is_some() {
                    1.0
                } else {
                    0.0
                },
                if self.metallic_texture_index.is_some() {
                    1.0
                } else {
                    0.0
                },
            ],
            parallax_params: [
                0.0,
                crate::common::DEFAULT_PARALLAX_SCALE,
                0.0,
                if self.emissive_texture_index.is_some() {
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
            ao_params: [
                if self.ao_texture_index.is_some() {
                    1.0
                } else {
                    0.0
                },
                1.0,
                0.0,
                0.0,
            ],
            clearcoat_params: [
                self.clearcoat_factor.clamp(0.0, 1.0),
                self.clearcoat_roughness.clamp(0.0, 1.0),
                if self.clearcoat_normal_texture_index.is_some() {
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
                self.ior,
                0.0,
                0.0,
            ],
        }
    }
}

/// Opaque owner for a raw `id<MTLDevice>` adopted from a caller pointer.
#[derive(Clone)]
pub struct RetainedMetalDevice(
    objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn objc2_metal::MTLDevice>>,
);

// ---------------------------------------------------------------------------
// B-052: pure (headlessly testable) uniform-payload construction helpers.
// These contain no Obj-C runtime references, so their layouts are verified by
// unit tests on every platform.
// ---------------------------------------------------------------------------

/// CPU-side mirror of the MSL `FrameUniforms` struct in `metal_shaders.rs`
/// (`quick3d_lit`). Layout mirrors renderer.rs `FrameUniforms` (first five
/// fields) plus the Metal-specific camera-space clip conversion matrix.
///
/// Column-major `[[f32; 4]; 4]` arrays match `bytemuck::Pod`/Metal semantics:
/// a `[[f32; 4]; 4]` is row-indexed (`m[col][row]`), i.e. `from_cols_array_2d`
/// layout, identical to `glam::Mat4`.
#[cfg(target_os = "macos")]
#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct MetalFrameUniforms {
    projection: [[f32; 4]; 4],
    view: [[f32; 4]; 4],
    light_space_matrix: [[f32; 4]; 4],
    light_pos: [f32; 4],
    camera_pos: [f32; 4],
    /// Metal clip-space conversion (Y-flip + [-1,1]→[0,1] z remap) applied to
    /// the camera-space position. Mirrors the Vulkan vertex shader's flip.
    camera_space_matrix: [[f32; 4]; 4],
    reflection_params: [f32; 4],
    viewport: [f32; 4],
    inv_view_proj: [[f32; 4]; 4],
    light_params: [f32; 4],
    probe_position: [f32; 4],
    probe_box_min: [f32; 4],
    probe_box_max: [f32; 4],
}

/// The camera-space -> Metal clip-space conversion matrix (z remap only).
/// Unlike Vulkan (whose NDC Y points down), Metal NDC has +Y pointing up just
/// like OpenGL (`Mat4::perspective_rh_gl`), so Y is kept at +1.0 and only Z
/// is remapped from [-1, 1] -> [0, 1].
#[cfg(target_os = "macos")]
#[must_use]
fn metal_camera_space_matrix() -> [[f32; 4]; 4] {
    // Column-major: column j is the image of basis vector j.
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.5, 0.0],
        [0.0, 0.0, 0.5, 1.0],
    ]
}

#[cfg(target_os = "macos")]
#[inline]
fn metal_frustum_half_extents(camera: &Camera, d: f32) -> (f32, f32) {
    let p = camera.projection_matrix;
    let p11 = if p[1][1] != 0.0 { p[1][1] } else { 2.4142 };
    let p00 = if p[0][0] != 0.0 { p[0][0] } else { 1.358 };
    if camera.is_orthographic() {
        (1.0 / p00.abs(), 1.0 / p11.abs())
    } else {
        (d / p00, d / p11)
    }
}

#[cfg(target_os = "macos")]
fn metal_shadow_cascade_splits(count: usize) -> [[f32; 2]; crate::renderer::MAX_SHADOW_CASCADES] {
    let count = count.clamp(1, crate::renderer::MAX_SHADOW_CASCADES);
    let near = 0.1f32;
    let far = 120.0f32;
    let mut out = [[0.0; 2]; crate::renderer::MAX_SHADOW_CASCADES];
    let mut start = near;
    for (i, slot) in out.iter_mut().enumerate().take(count) {
        let t1 = (i + 1) as f32 / count as f32;
        let end = if i + 1 == count {
            far
        } else {
            0.5 * (far * t1) + 0.5 * (near * (far / near).powf(t1))
        };
        *slot = [start, end];
        start = end;
    }
    out
}

#[cfg(target_os = "macos")]
fn metal_fit_directional_shadow_matrix(
    camera: &Camera,
    scene_bounds: &BoundingSphere,
    light_pos: glam::Vec3,
) -> Mat4 {
    let has_bounds = scene_bounds.radius > 0.1;
    let camera_anchored = !(has_bounds && scene_bounds.radius <= 100.0);
    let (mut shadow_center, sphere_radius, z_padding) = if !camera_anchored {
        let r = (scene_bounds.radius * 1.05).max(3.5);
        (scene_bounds.center, r, r.max(10.0))
    } else {
        let mut r = 10.0f32;
        for d in [0.1f32, 25.0f32] {
            let (w, h) = metal_frustum_half_extents(camera, d);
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
        glam::Vec3::new(0.3, 0.8, 0.4).normalize()
    };
    let light_up = if light_dir.y.abs() > 0.99 {
        glam::Vec3::Z
    } else {
        glam::Vec3::Y
    };
    if camera_anchored {
        let light_right = light_up.cross(light_dir).normalize();
        let ortho_up = light_dir.cross(light_right).normalize();
        let texel_size = (2.0 * sphere_radius) / (METAL_SHADOW_MAP_SIZE as f32);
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
    Mat4::from_cols_array_2d(&metal_camera_space_matrix()) * light_proj * light_view
}

#[cfg(target_os = "macos")]
fn metal_fit_cascade_shadow_matrix(
    camera: &Camera,
    near_dist: f32,
    far_dist: f32,
    light_pos: glam::Vec3,
) -> Mat4 {
    let mut corners = [glam::Vec3::ZERO; 8];
    let mut n = 0;
    for d in [near_dist, far_dist] {
        let (w, h) = metal_frustum_half_extents(camera, d);
        let c = camera.position + camera.direction * d;
        for sx in [-1.0f32, 1.0] {
            for sy in [-1.0f32, 1.0] {
                corners[n] = c + camera.right * (w * sx) + camera.up * (h * sy);
                n += 1;
            }
        }
    }
    let mut center = glam::Vec3::ZERO;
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
        glam::Vec3::new(0.3, 0.8, 0.4).normalize()
    };
    let light_up = if light_dir.y.abs() > 0.99 {
        glam::Vec3::Z
    } else {
        glam::Vec3::Y
    };
    let light_right = light_up.cross(light_dir).normalize();
    let ortho_up = light_dir.cross(light_right).normalize();
    let texel_size = (2.0 * radius) / (METAL_SHADOW_MAP_SIZE as f32);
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
    Mat4::from_cols_array_2d(&metal_camera_space_matrix()) * light_proj * light_view
}

/// Build the shared `FrameUniforms` payload for a frame. Mirrors the Vulkan
/// frame path's uniform construction (projection, view, light-space matrix,
/// light position, camera position) plus the Metal camera-space matrix.
#[cfg(target_os = "macos")]
#[must_use]
fn build_metal_frame_uniforms(
    projection: &[[f32; 4]; 4],
    view: &[[f32; 4]; 4],
    light_space_matrix: &[[f32; 4]; 4],
    light_pos: glam::Vec3,
    camera_pos: [f32; 4],
) -> MetalFrameUniforms {
    let camera_space = metal_camera_space_matrix();
    let view_proj = glam::Mat4::from_cols_array_2d(&camera_space)
        * glam::Mat4::from_cols_array_2d(projection)
        * glam::Mat4::from_cols_array_2d(view);
    let inv_view_proj = if view_proj.determinant().abs() > 1e-12 {
        view_proj.inverse()
    } else {
        glam::Mat4::IDENTITY
    };
    MetalFrameUniforms {
        projection: *projection,
        view: *view,
        light_space_matrix: *light_space_matrix,
        light_pos: [light_pos.x, light_pos.y, light_pos.z, 1.0],
        camera_pos,
        camera_space_matrix: camera_space,
        reflection_params: [1.0, 1.0, 0.0, 0.0],
        viewport: [1.0, 1.0, 1.0, 1.0],
        inv_view_proj: inv_view_proj.to_cols_array_2d(),
        light_params: [1.0, 0.0, 0.0, 0.0],
        probe_position: [0.0; 4],
        probe_box_min: [0.0; 4],
        probe_box_max: [0.0; 4],
    }
}

/// Build the per-draw model/normal-column matrix pair for a mesh's world
/// transform. `normal_cols` is the renderer's `[[f32; 4]; 3]` normal matrix
/// (inverse-transpose of the model's 3x3), widened to a column-major 4x4 for
/// the MSL `normalCols * float4(normal, 0.0)` multiply.
#[cfg(target_os = "macos")]
#[must_use]
fn build_metal_draw_matrices(
    model: glam::Mat4,
    normal_cols: &[[f32; 4]; 3],
) -> (glam::Mat4, [[f32; 4]; 4]) {
    let mut normal4 = [[0.0_f32; 4]; 4];
    for col in 0..3 {
        for row in 0..4 {
            normal4[col][row] = normal_cols[col][row];
        }
    }
    normal4[3][3] = 1.0;
    (model, normal4)
}

/// One mesh slot's GPU-side vertex + index buffers (kept for the B-052 frame
/// encoder's indexed draws).
#[cfg(target_os = "macos")]
#[derive(Clone)]
struct MetalMeshBuffers {
    vertex_buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    index_buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    index_count: usize,
}

/// Extract the camera world position from a column-major view matrix
/// (inverse-translated origin), mirroring renderer.rs's `extract_camera_world_pos`.
#[cfg(target_os = "macos")]
#[must_use]
fn metal_extract_camera_world_pos(view: &[[f32; 4]; 4]) -> [f32; 4] {
    let m = glam::Mat4::from_cols_array_2d(view);
    if m.determinant().abs() > 1e-12 {
        let p = m.inverse().w_axis;
        [p.x, p.y, p.z, 1.0]
    } else {
        [0.0, 0.0, 0.0, 1.0]
    }
}

impl RetainedMetalDevice {
    /// Raw `id<MTLDevice>` pointer (valid while this wrapper lives).
    #[must_use]
    pub fn as_ptr(&self) -> *mut std::ffi::c_void {
        objc2::rc::Retained::as_ptr(&self.0).cast_mut().cast()
    }

    /// Borrow the underlying protocol object.
    #[must_use]
    pub fn inner(&self) -> &objc2::runtime::ProtocolObject<dyn objc2_metal::MTLDevice> {
        &self.0
    }
}

/// Resolve a `CAMetalLayer` pointer to an owned, retained `CAMetalLayer`.
///
/// # Safety
/// `ptr` must be a valid `CAMetalLayer` whose lifetime the caller is
/// transferring (a +1-owned reference), or null (returns None).
#[must_use]
pub unsafe fn retain_metal_layer(ptr: *mut std::ffi::c_void) -> Option<RetainedLayer> {
    use objc2::rc::Retained;
    use objc2_quartz_core::CAMetalLayer;

    if ptr.is_null() {
        return None;
    }
    // Retain takes its own +1, so the borrowed reference stays valid.
    let retained = unsafe { Retained::retain(ptr.cast::<CAMetalLayer>())? };
    Some(RetainedLayer(retained))
}

/// Opaque owner for a `CAMetalLayer` created for a quick3d surface.
pub struct RetainedLayer(objc2::rc::Retained<objc2_quartz_core::CAMetalLayer>);

/// Typed `CAMetalDrawable` returned by `CAMetalLayer::nextDrawable`.
type MetalDrawable =
    objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn objc2_quartz_core::CAMetalDrawable>>;

/// Per-frame CPU-side drawable render target (color/depth textures + pass
/// descriptor). Created lazily on first presentation and rebuilt on resize.
#[cfg(target_os = "macos")]
struct MetalDrawableFrame {
    width: u32,
    height: u32,
    sample_count: u64,
    color_texture: Retained<ProtocolObject<dyn objc2_metal::MTLTexture>>,
    depth_texture: Option<Retained<ProtocolObject<dyn objc2_metal::MTLTexture>>>,
    descriptor: Retained<objc2_metal::MTLRenderPassDescriptor>,
}

impl RetainedLayer {
    /// Acquire the layer's next drawable (B-052 on-screen presentation).
    /// None while the layer has no attached device or the display is occluded.
    #[must_use]
    pub fn next_drawable(&self) -> Option<MetalDrawable> {
        self.0.nextDrawable()
    }

    /// Raw `CAMetalLayer` pointer (valid while this wrapper lives).
    #[must_use]
    pub fn as_ptr(&self) -> *mut std::ffi::c_void {
        objc2::rc::Retained::as_ptr(&self.0).cast_mut().cast()
    }

    /// Set the drawable extent in physical pixels.
    pub fn set_drawable_size(&self, width: u32, height: u32) {
        use objc2_core_foundation::CGSize;
        self.0
            .setDrawableSize(CGSize::new(width as f64, height as f64));
    }

    /// Current drawable extent in physical pixels.
    #[must_use]
    pub fn drawable_size(&self) -> (u32, u32) {
        use objc2_core_foundation::CGSize;
        let s: CGSize = self.0.drawableSize();
        (s.width as u32, s.height as u32)
    }

    /// Attach this layer's `device` property, returning true when the layer now
    /// has a Metal device.
    pub fn attach_device(&self, device: &RetainedMetalDevice) -> bool {
        self.0.setDevice(Some(device.inner()));
        self.0.device().is_some()
    }

    /// Borrow the underlying typed layer.
    #[must_use]
    pub fn inner(&self) -> &objc2_quartz_core::CAMetalLayer {
        &self.0
    }
}

/// macOS Metal surface attached to a winit window.
///
/// Standalone path: `Display` creates the winit window; the CAMetalLayer is
/// inserted as the window's content view layer. External path: callers supply a
/// `MetalCanvasHandle` obtained from their own NSView/CAMetalLayer.
pub struct MetalSurface {
    extent: (u32, u32),
    /// Cached scene aggregate bounds mirrored from the renderer.
    cached_bounds: BoundingSphere,
    /// Whether the procedural skybox is active.
    skybox_enabled: bool,
    /// Runtime directional-shadow toggle.
    shadows_enabled: bool,
    /// Runtime scene-reflection toggle (skybox environment + SSR).
    reflections_enabled: bool,
    /// Ordered compositor pass chain (B-091).
    post_chain: Vec<crate::renderer::PassNode>,
    oit_enabled: bool,
    /// Real Obj-C surface handle (None until the main-thread attach runs).
    layer: Option<RetainedLayer>,
    /// Real `id<MTLDevice>` (None → system default resolved on attach).
    device: Option<RetainedMetalDevice>,
    /// Skybox cubemap face bytes + face size (B-036 binds an MTLTexture).
    cubemap_bytes: Vec<u8>,
    cubemap_dims: Option<(u32, u32)>,
    /// Whether this surface still needs its main-thread window attachment.
    pending_attach: bool,
    /// Per-mesh last-seen world matrices (B-052 movement detection).
    last_mesh_matrices: Vec<Mat4>,
    /// Per-mesh cached normal matrices for the last-seen matrices.
    last_mesh_normal_cols: Vec<[[f32; 4]; 3]>,
    /// Reusable per-frame scratch buffers to avoid steady-state heap allocations.
    cull_scratch: crate::scenegraph::CullScratch,
    visible_meshes_scratch: Vec<usize>,
    opaque_scratch: Vec<usize>,
    blended_scratch: Vec<(f32, usize)>,
    /// Per-mesh 4-bone skeletal skinning influences (parity hook for B-064 / B-096).
    mesh_skin_influences: Vec<Vec<crate::common::VertexSkinInfluence>>,
    /// Per-mesh skin palette index (B-096).
    mesh_skin_indices: Vec<usize>,
    /// Per-skin joint matrix palettes (`inverse(mesh_world) * joint_world * IBM`).
    skin_palettes: Vec<Vec<Mat4>>,
    /// Per-mesh morph target definitions and runtime weights (B-158 parity).
    mesh_morph_targets: Vec<Vec<crate::common::MorphTarget>>,
    mesh_morph_weights: Vec<Vec<f32>>,
    /// Local point/spot shadow toggle (B-089 parity).
    local_light_shadows_enabled: bool,
    /// Post-processing parity configs (B-144).
    lut_config: crate::renderer::LutConfig,
    dof_config: crate::renderer::DepthOfFieldConfig,
    motion_blur_config: crate::renderer::MotionBlurConfig,
    /// Oriented-box decal registry parity (B-156).
    decal_table: crate::renderer::DecalTable,
    decals_enabled: bool,
    /// Reflection probe metadata parity (B-087 / B-137).
    reflection_probes: Vec<(
        crate::renderer::ReflectionProbeId,
        glam::Vec3,
        f32,
        Option<(glam::Vec3, glam::Vec3)>,
    )>,
    next_reflection_probe_id: usize,
    /// Portable SH L2 GI probe grid parity (B-157).
    gi_grid: crate::gi::GiProbeGrid,
    /// Portable GPU particle emitter registry parity (B-152).
    particle_system: crate::particles::ParticleSystem,
    /// CPU-simulated particle pool mirrored into Metal billboard draws.
    particles_cpu: Vec<crate::particles::GpuParticle>,
    /// Optional fixed delta time override (seconds) for deterministic captures (GH #48).
    fixed_dt: Option<f32>,
    draws_scratch: Vec<MetalFrameDraw>,
    /// Headless-verifiable resource & command pipeline (B-035). Created
    /// eagerly for detached surfaces; window-backed attach shares the same
    /// device so buffer/texture resources stay coherent.
    pipeline: MetalCommandPipeline,
}

impl MetalSurface {
    /// Create a Metal surface for a winit-created window (standalone `Display` path).
    ///
    /// This performs the AppKit window/layer attachment and must run on the
    /// application's main thread (winit's AppKit `NSView` handles are only
    /// valid there). Use [`Self::from detached_window`] to construct the
    /// surface off the main thread and attach it later on the main thread via
    /// [`Self::attach_from_window`].
    ///
    /// # Safety
    /// The caller must ensure the window handle outlives the surface, and that
    /// the call runs on the main thread.
    pub unsafe fn from_window(
        raw_display: raw_window_handle::RawDisplayHandle,
        raw_window: raw_window_handle::RawWindowHandle,
        width: u32,
        height: u32,
    ) -> Result<Self, RendererError> {
        let _ = &raw_display;
        let mut surface = Self::new_detached(width, height)?;
        // SAFETY: caller guarantees main-thread + valid window handle.
        surface.attach_from_window(raw_window)?;
        Ok(surface)
    }

    /// Construct a surface with no window attachment yet (extent only). Safe on
    /// any thread; call [`Self::attach_from_window`] /
    /// [`Self::attach_from_canvas_handle`] on the main thread to bind a real
    /// `CAMetalLayer` + `id<MTLDevice>`.
    pub fn new_detached(width: u32, height: u32) -> Result<Self, RendererError> {
        if width == 0 || height == 0 {
            return Err(RendererError::VulkanError(
                "Metal surface extent must be non-zero".to_string(),
            ));
        }
        Ok(Self {
            extent: (width, height),
            cached_bounds: BoundingSphere {
                center: glam::Vec3::ZERO,
                radius: 0.0,
            },
            skybox_enabled: false,
            shadows_enabled: true,
            reflections_enabled: true,
            post_chain: crate::renderer::default_post_chain(),
            oit_enabled: false,
            layer: None,
            device: None,
            pending_attach: true,
            last_mesh_matrices: Vec::new(),
            last_mesh_normal_cols: Vec::new(),
            cull_scratch: crate::scenegraph::CullScratch::default(),
            visible_meshes_scratch: Vec::new(),
            opaque_scratch: Vec::new(),
            blended_scratch: Vec::new(),
            mesh_skin_influences: Vec::new(),
            mesh_skin_indices: Vec::new(),
            skin_palettes: Vec::new(),
            mesh_morph_targets: Vec::new(),
            mesh_morph_weights: Vec::new(),
            local_light_shadows_enabled: true,
            lut_config: crate::renderer::LutConfig::default(),
            dof_config: crate::renderer::DepthOfFieldConfig::default(),
            motion_blur_config: crate::renderer::MotionBlurConfig::default(),
            decal_table: crate::renderer::DecalTable::with_capacity(
                crate::renderer::DEFAULT_DECAL_CAPACITY,
            ),
            decals_enabled: true,
            reflection_probes: Vec::new(),
            next_reflection_probe_id: 0,
            gi_grid: crate::gi::GiProbeGrid::default(),
            particle_system: crate::particles::ParticleSystem::new(),
            particles_cpu: Vec::new(),
            fixed_dt: None,
            draws_scratch: Vec::new(),
            cubemap_bytes: Vec::new(),
            cubemap_dims: None,
            pipeline: MetalCommandPipeline::new_detached()?,
        })
    }

    /// Attach the surface to a winit-provided AppKit window handle on the main
    /// thread, creating a `CAMetalLayer` and binding the system default device.
    pub fn attach_from_window(
        &mut self,
        raw_window: raw_window_handle::RawWindowHandle,
    ) -> Result<(), RendererError> {
        use raw_window_handle::RawWindowHandle as RwhHandle;
        match raw_window {
            RwhHandle::AppKit(appkit) => {
                // SAFETY: the AppKit handle holds a valid main-thread NSView;
                // raw-window-metal makes the view layer-backed and returns its
                // root (or an inserted sub) CAMetalLayer.
                let layer = unsafe { raw_window_metal::Layer::from_ns_view(appkit.ns_view) };
                // Consume the Layer wrapper; the returned pointer is +1 owned.
                let layer_ptr = layer.into_raw().as_ptr();
                self.bind_native_layer(layer_ptr, true)
            }
            other => Err(RendererError::VulkanError(format!(
                "unsupported window handle for Metal surface: {other:?}"
            ))),
        }
    }

    /// Attach a real Obj-C `CAMetalLayer` pointer to this surface. If
    /// `device` is provided the layer's `device` property is bound to it, else
    /// the system default device is resolved and bound. A null `layer_ptr`
    /// leaves the surface in pending-attach state (extent-only contract, as
    /// used by `Renderer::new` before window attachment lands).
    pub fn attach_from_canvas_handle(
        &mut self,
        handle: MetalCanvasHandle,
    ) -> Result<(), RendererError> {
        if handle.extent.0 == 0 || handle.extent.1 == 0 {
            return Err(RendererError::VulkanError(
                "Metal canvas extent must be non-zero".to_string(),
            ));
        }
        // Optional externally-provided device; retain it if non-null.
        if !handle.device.is_null() {
            let retained = unsafe { retain_metal_device(handle.device.cast_mut()) };
            if let Some(device) = retained {
                // Rebind the pipeline onto the externally-provided device so
                // buffers/queues share the host's GPU.
                self.pipeline = MetalCommandPipeline::from_device(device.clone())?;
                self.pipeline.drawable_extent = self.extent;
                self.device = Some(device);
            }
        }
        if handle.layer.is_null() {
            return Ok(());
        }
        self.bind_native_layer(handle.layer, true)
    }

    /// Internal: bind a raw `CAMetalLayer` pointer, resolving/attaching a device.
    fn bind_native_layer(
        &mut self,
        layer_ptr: *mut std::ffi::c_void,
        _owned: bool,
    ) -> Result<(), RendererError> {
        // SAFETY: caller guarantees layer_ptr is a valid CAMetalLayer or null.
        let layer = unsafe { retain_metal_layer(layer_ptr) }.ok_or_else(|| {
            RendererError::VulkanError("null/invalid CAMetalLayer pointer".to_string())
        })?;
        layer.inner().setPixelFormat(metal_base_pixel_format());
        layer.set_drawable_size(self.extent.0, self.extent.1);

        // Resolve a device: use provided, else system default.
        let device = self
            .device
            .take()
            .or_else(|| objc2_metal::MTLCreateSystemDefaultDevice().map(RetainedMetalDevice))
            .ok_or_else(|| RendererError::VulkanError("no Metal device available".to_string()))?;
        if !layer.attach_device(&device) {
            return Err(RendererError::VulkanError(
                "failed to bind MTLDevice to CAMetalLayer".to_string(),
            ));
        }
        self.device = Some(device.clone());
        self.layer = Some(layer);
        self.pending_attach = false;
        // The detached pipeline has no device-bound libraries; compile the MSL
        // set against the real device so render_frame can build its render
        // pipeline (B-052). Idempotent: existing libraries are replaced by name.
        self.pipeline = MetalCommandPipeline::from_device(device)?;
        self.pipeline.drawable_extent = self.extent;
        self.pipeline.compile_all_msl_libraries()?;
        Ok(())
    }

    /// Create a Metal surface from an externally provided canvas handle.
    ///
    /// A null `handle.layer` yields a detached (extent-only) surface; a real
    /// layer pointer is bound immediately and must originate from the main
    /// thread when backed by an NSView.
    pub fn from_canvas_handle(handle: MetalCanvasHandle) -> Result<Self, RendererError> {
        if handle.extent.0 == 0 || handle.extent.1 == 0 {
            return Err(RendererError::VulkanError(
                "Metal canvas extent must be non-zero".to_string(),
            ));
        }
        let mut surface = Self::new_detached(handle.extent.0, handle.extent.1)?;
        // Optional externally-provided device; retain it if non-null.
        if !handle.device.is_null() {
            // SAFETY: caller guarantees a valid +1-owned id<MTLDevice>.
            surface.device = unsafe { retain_metal_device(handle.device.cast_mut()) };
        }
        if handle.layer.is_null() {
            return Ok(surface);
        }
        surface.bind_native_layer(handle.layer, true)?;
        Ok(surface)
    }

    /// Borrow the B-035 resource & command pipeline for this surface.
    #[must_use]
    pub fn pipeline(&self) -> &MetalCommandPipeline {
        &self.pipeline
    }

    /// Mutably borrow the B-035 resource & command pipeline.
    pub fn pipeline_mut(&mut self) -> &mut MetalCommandPipeline {
        &mut self.pipeline
    }

    /// Whether the surface still lacks a bound `CAMetalLayer` (main-thread attach pending).
    #[must_use]
    pub fn is_pending_attach(&self) -> bool {
        self.pending_attach
    }

    /// Raw `CAMetalLayer` pointer once attached, else null.
    #[must_use]
    pub fn layer_ptr(&self) -> *mut std::ffi::c_void {
        match &self.layer {
            Some(l) => l.as_ptr(),
            None => std::ptr::null_mut(),
        }
    }

    /// Raw `id<MTLDevice>` pointer once attached, else null.
    #[must_use]
    pub fn device_ptr(&self) -> *mut std::ffi::c_void {
        match &self.device {
            Some(d) => d.as_ptr(),
            None => std::ptr::null_mut(),
        }
    }

    /// Current drawable extent in physical pixels `(width, height)`.
    #[must_use]
    pub fn surface_extent(&self) -> (u32, u32) {
        self.extent
    }

    /// Set requested MSAA sample count (clamped to device support: 4, 2, or 1).
    pub fn set_msaa_samples(&mut self, samples: u32) {
        self.pipeline.set_msaa_samples(samples);
    }

    /// Update the drawable extent (kept in sync with the window's inner size).
    pub fn set_surface_extent(&mut self, width: u32, height: u32) {
        if width > 0 && height > 0 {
            self.extent = (width, height);
            self.pipeline.drawable_extent = (width, height);
            if let Some(layer) = &self.layer {
                layer.set_drawable_size(width, height);
            }
        }
    }
}

impl RendererBackend for MetalSurface {
    fn kind(&self) -> BackendKind {
        BackendKind::Metal
    }

    fn capabilities(&self) -> crate::backend::BackendCapabilities {
        let dev = self.pipeline.device().inner();
        let max_sample_count = if dev.supportsTextureSampleCount(4) {
            4
        } else if dev.supportsTextureSampleCount(2) {
            2
        } else {
            1
        };
        crate::backend::BackendCapabilities {
            compute: true,
            storage_buffers: true,
            float16: true,
            float32_filterable: false,
            multi_draw_indirect: false,
            draw_indirect_count: false,
            max_anisotropy: 16.0,
            max_sample_count,
            max_storage_buffer_binding_size: dev.maxBufferLength() as u64,
            max_storage_buffers_per_shader_stage: 31,
            max_texture_dimension_2d: 16384,
            ray_tracing_supported: false,
        }
    }

    fn adapter_name(&self) -> String {
        self.pipeline.device().inner().name().to_string()
    }

    fn readiness_state(&self) -> crate::capture::RenderReadiness {
        crate::capture::RenderReadiness {
            shadows_ready: !self.shadows_enabled || !self.pipeline.shadow_dirty,
            reflections_history_ready: !self.reflections_enabled
                || self.pipeline.post.reflections_history_valid,
            prev_view_proj_ready: !self.motion_blur_config.enabled
                || self.pipeline.post.prev_view_proj_valid,
            hiz_ready: true,
        }
    }

    fn set_fixed_dt(&mut self, dt: Option<f32>) {
        self.fixed_dt = dt.filter(|d| d.is_finite() && *d >= 0.0);
    }

    fn reset_temporal_state(&mut self) {
        self.pipeline.shadow_dirty = true;
        self.pipeline.reflections_history_valid = false;
        self.pipeline.post.reset_temporal_state();
        self.particles_cpu.clear();
        let cap = self.particle_system.total_capacity() as usize;
        if cap > 0 {
            self.particles_cpu
                .resize(cap, crate::particles::GpuParticle::default());
        }
    }

    fn extent(&self) -> (u32, u32) {
        self.extent
    }

    fn resize(&mut self, width: u32, height: u32) -> Result<bool, RendererError> {
        if width == 0 || height == 0 {
            return Ok(false);
        }
        self.extent = (width, height);
        // Keep the CAMetalLayer drawable in sync; the pipeline's depth
        // attachment is recreated lazily on the next frame (B-057).
        self.pipeline.drawable_extent = (width, height);
        if let Some(layer) = &self.layer {
            layer.set_drawable_size(width, height);
        }
        Ok(true)
    }

    fn scene_bounds(&self) -> BoundingSphere {
        self.cached_bounds
    }

    fn set_scene_bounds(&mut self, bounds: BoundingSphere) {
        self.cached_bounds = bounds;
    }

    fn mark_shadow_dirty(&mut self) {
        self.pipeline.shadow_dirty = true;
    }

    fn set_skybox_enabled(&mut self, enabled: bool) {
        self.skybox_enabled = enabled;
        self.pipeline.skybox_enabled = enabled;
    }

    fn is_skybox_enabled(&self) -> bool {
        self.skybox_enabled
    }

    fn set_shadows_enabled(&mut self, enabled: bool) {
        if self.shadows_enabled != enabled {
            self.shadows_enabled = enabled;
            self.pipeline.shadows_enabled = enabled;
            if enabled {
                self.pipeline.shadow_dirty = true;
            }
        }
    }

    fn is_shadows_enabled(&self) -> bool {
        self.shadows_enabled
    }

    fn set_local_lights_enabled(&mut self, enabled: bool) {
        self.pipeline.local_lights_enabled = enabled;
    }

    fn is_local_lights_enabled(&self) -> bool {
        self.pipeline.local_lights_enabled
    }

    fn set_forward_plus_enabled(&mut self, enabled: bool) {
        self.pipeline.forward_plus_enabled = enabled;
    }

    fn is_forward_plus_enabled(&self) -> bool {
        self.pipeline.forward_plus_enabled
    }

    fn set_local_light_shadows_enabled(&mut self, enabled: bool) {
        self.local_light_shadows_enabled = enabled;
        self.pipeline.local_shadow_enabled = enabled;
    }

    fn is_local_light_shadows_enabled(&self) -> bool {
        self.local_light_shadows_enabled
    }

    fn set_shadow_cascades(&mut self, cascades: u32) {
        self.pipeline.shadow_cascades =
            cascades.clamp(1, crate::renderer::MAX_SHADOW_CASCADES as u32);
    }

    fn shadow_cascade_count(&self) -> u32 {
        self.pipeline.shadow_cascades
    }

    fn set_tonemapping_enabled(&mut self, enabled: bool) {
        self.pipeline.tonemapping_enabled = enabled;
        if enabled && self.pipeline.tonemap_mode == crate::renderer::TonemapMode::None {
            self.pipeline.tonemap_mode = crate::renderer::TonemapMode::Aces;
        }
    }

    fn is_tonemapping_enabled(&self) -> bool {
        self.pipeline.tonemapping_enabled
            && self.pipeline.tonemap_mode != crate::renderer::TonemapMode::None
    }

    fn set_tonemap_mode(&mut self, mode: crate::renderer::TonemapMode) {
        self.pipeline.tonemap_mode = mode;
        self.pipeline.tonemapping_enabled = mode != crate::renderer::TonemapMode::None;
    }

    fn tonemap_mode(&self) -> crate::renderer::TonemapMode {
        if self.pipeline.tonemapping_enabled {
            self.pipeline.tonemap_mode
        } else {
            crate::renderer::TonemapMode::None
        }
    }

    fn set_exposure(&mut self, exposure: f32) {
        self.pipeline.exposure = if exposure.is_finite() {
            exposure.max(0.0)
        } else {
            1.0
        };
    }

    fn exposure(&self) -> f32 {
        self.pipeline.exposure
    }

    fn set_bloom_config(&mut self, config: crate::renderer::BloomConfig) {
        self.pipeline.bloom_config = config;
    }

    fn bloom_config(&self) -> crate::renderer::BloomConfig {
        self.pipeline.bloom_config
    }

    fn set_ssao_config(&mut self, config: crate::renderer::SsaoConfig) {
        self.pipeline.ssao_config = config;
    }

    fn ssao_config(&self) -> crate::renderer::SsaoConfig {
        self.pipeline.ssao_config
    }

    fn set_fog_config(&mut self, config: crate::renderer::FogConfig) {
        self.pipeline.fog_config = config;
    }

    fn fog_config(&self) -> crate::renderer::FogConfig {
        self.pipeline.fog_config
    }

    fn set_fxaa_config(&mut self, config: crate::renderer::FxaaConfig) {
        self.pipeline.fxaa_config = config;
    }

    fn fxaa_config(&self) -> crate::renderer::FxaaConfig {
        self.pipeline.fxaa_config
    }

    fn set_lut_config(&mut self, config: crate::renderer::LutConfig) {
        self.lut_config = config;
    }

    fn lut_config(&self) -> crate::renderer::LutConfig {
        self.lut_config
    }

    fn set_lut_data(&mut self, size: u32, data: &[[f32; 4]]) -> Result<(), RendererError> {
        self.pipeline.post.upload_lut_data(&self.pipeline.device, size, data)?;
        self.lut_config.size = size;
        Ok(())
    }

    fn set_dof_config(&mut self, config: crate::renderer::DepthOfFieldConfig) {
        self.dof_config = config;
    }

    fn dof_config(&self) -> crate::renderer::DepthOfFieldConfig {
        self.dof_config
    }

    fn set_motion_blur_config(&mut self, config: crate::renderer::MotionBlurConfig) {
        self.motion_blur_config = config;
    }

    fn motion_blur_config(&self) -> crate::renderer::MotionBlurConfig {
        self.motion_blur_config
    }

    fn set_post_chain(&mut self, chain: &[crate::renderer::PassNode]) {
        self.post_chain = crate::renderer::normalize_post_chain(chain);
    }

    fn post_chain(&self) -> Vec<crate::renderer::PassNode> {
        self.post_chain.clone()
    }

    fn set_oit_enabled(&mut self, enabled: bool) {
        self.oit_enabled = enabled;
        self.pipeline.oit_enabled = enabled;
    }

    fn is_oit_enabled(&self) -> bool {
        self.oit_enabled
    }

    fn set_mesh_skin_influences(
        &mut self,
        slot_idx: usize,
        influences: &[crate::common::VertexSkinInfluence],
    ) -> Result<(), RendererError> {
        if self.mesh_skin_influences.len() <= slot_idx {
            self.mesh_skin_influences.resize_with(slot_idx + 1, Vec::new);
        }
        self.mesh_skin_influences[slot_idx] = influences.to_vec();
        Ok(())
    }

    fn set_skin_palette(
        &mut self,
        skin_index: usize,
        matrices: &[Mat4],
    ) -> Result<(), RendererError> {
        if matrices.len() > crate::common::MAX_SKIN_JOINTS {
            return Err(RendererError::VulkanError(format!(
                "Metal skin palette {} exceeds MAX_SKIN_JOINTS ({} > {})",
                skin_index,
                matrices.len(),
                crate::common::MAX_SKIN_JOINTS
            )));
        }
        if self.skin_palettes.len() <= skin_index {
            self.skin_palettes.resize_with(skin_index + 1, Vec::new);
        }
        self.skin_palettes[skin_index] = matrices.to_vec();
        Ok(())
    }

    fn set_mesh_skin_index(&mut self, slot_idx: usize, skin_index: usize) {
        if self.mesh_skin_indices.len() <= slot_idx {
            self.mesh_skin_indices.resize(slot_idx + 1, 0);
        }
        self.mesh_skin_indices[slot_idx] = skin_index;
    }

    fn set_mesh_morph_targets(
        &mut self,
        slot_idx: usize,
        targets: &[crate::common::MorphTarget],
    ) -> Result<(), RendererError> {
        if self.mesh_morph_targets.len() <= slot_idx {
            self.mesh_morph_targets.resize_with(slot_idx + 1, Vec::new);
        }
        if self.mesh_morph_weights.len() <= slot_idx {
            self.mesh_morph_weights.resize_with(slot_idx + 1, Vec::new);
        }
        self.mesh_morph_targets[slot_idx] = targets.to_vec();
        self.mesh_morph_weights[slot_idx] = targets.iter().map(|t| t.default_weight).collect();
        Ok(())
    }

    fn set_morph_weights(
        &mut self,
        slot_idx: usize,
        weights: &[f32],
    ) -> Result<(), RendererError> {
        if self.mesh_morph_weights.len() <= slot_idx {
            self.mesh_morph_weights.resize_with(slot_idx + 1, Vec::new);
        }
        self.mesh_morph_weights[slot_idx] = weights.to_vec();
        Ok(())
    }

    fn add_reflection_probe(
        &mut self,
        position: glam::Vec3,
        radius: f32,
    ) -> Result<crate::renderer::ReflectionProbeId, RendererError> {
        let id = crate::renderer::ReflectionProbeId(self.next_reflection_probe_id);
        self.next_reflection_probe_id = self.next_reflection_probe_id.saturating_add(1);
        self.reflection_probes.push((id, position, radius.max(0.0), None));
        Ok(id)
    }

    fn remove_reflection_probe(&mut self, id: crate::renderer::ReflectionProbeId) -> bool {
        let before = self.reflection_probes.len();
        self.reflection_probes.retain(|(pid, _, _, _)| *pid != id);
        self.reflection_probes.len() != before
    }

    fn set_reflection_probe_bounds(
        &mut self,
        id: crate::renderer::ReflectionProbeId,
        aabb_min: glam::Vec3,
        aabb_max: glam::Vec3,
    ) -> bool {
        for (pid, _, _, bounds) in &mut self.reflection_probes {
            if *pid == id {
                *bounds = Some((aabb_min, aabb_max));
                return true;
            }
        }
        false
    }

    fn reflection_probe_bounds(
        &self,
        id: crate::renderer::ReflectionProbeId,
    ) -> Option<(glam::Vec3, glam::Vec3)> {
        self.reflection_probes
            .iter()
            .find(|(pid, _, _, _)| *pid == id)
            .and_then(|(_, _, _, bounds)| *bounds)
    }

    fn add_decal(&mut self, desc: crate::renderer::DecalDesc) -> Option<crate::renderer::DecalId> {
        self.decal_table.add(desc)
    }

    fn remove_decal(&mut self, id: crate::renderer::DecalId) -> bool {
        self.decal_table.remove(id)
    }

    fn set_decal_transform(&mut self, id: crate::renderer::DecalId, transform: Mat4) -> bool {
        self.decal_table.set_transform(id, transform)
    }

    fn decal_count(&self) -> usize {
        self.decal_table.len()
    }

    fn set_decals_enabled(&mut self, enabled: bool) {
        self.decals_enabled = enabled;
    }

    fn is_decals_enabled(&self) -> bool {
        self.decals_enabled
    }

    fn set_gi_grid_config(&mut self, config: crate::gi::GiProbeGridConfig) {
        self.gi_grid.resize(config);
    }

    fn gi_grid_config(&self) -> crate::gi::GiProbeGridConfig {
        self.gi_grid.config.clone()
    }

    fn bake_gi_probes(&mut self) -> Result<(), RendererError> {
        let (sun_dir, sun_color, sun_intensity) = self
            .pipeline
            .dir_light_table
            .entries()
            .into_iter()
            .next()
            .map(|(_, l)| (l.direction, l.color, l.intensity))
            .unwrap_or((glam::Vec3::new(0.3, 0.8, 0.4).normalize(), [1.0, 0.96, 0.88], 2.5));
        let local_lights: Vec<(glam::Vec3, [f32; 3], f32, f32)> = self
            .pipeline
            .light_table
            .lights
            .iter()
            .flatten()
            .map(|l| (l.position, l.color, l.intensity, l.range))
            .collect();
        self.gi_grid.bake_analytical(
            [0.45, 0.62, 0.85],
            [0.28, 0.25, 0.21],
            sun_dir,
            sun_color,
            sun_intensity,
            &local_lights,
            0.0,
        );
        Ok(())
    }

    fn set_gi_enabled(&mut self, enabled: bool) {
        self.gi_grid.config.enabled = enabled;
    }

    fn is_gi_enabled(&self) -> bool {
        self.gi_grid.config.enabled
    }

    fn set_gi_intensity(&mut self, intensity: f32) {
        self.gi_grid.config.intensity = if intensity.is_finite() {
            intensity.max(0.0)
        } else {
            1.0
        };
    }

    fn gi_probe_count(&self) -> usize {
        self.gi_grid.probe_count()
    }

    fn add_particle_emitter(
        &mut self,
        config: crate::particles::ParticleEmitterConfig,
    ) -> Option<crate::particles::ParticleEmitterId> {
        self.particle_system.add_emitter(config)
    }

    fn remove_particle_emitter(&mut self, id: crate::particles::ParticleEmitterId) -> bool {
        self.particle_system.remove_emitter(id)
    }

    fn set_particle_emitter_config(
        &mut self,
        id: crate::particles::ParticleEmitterId,
        config: crate::particles::ParticleEmitterConfig,
    ) -> bool {
        self.particle_system.set_emitter_config(id, config)
    }

    fn particle_emitter_count(&self) -> usize {
        self.particle_system.emitter_count()
    }

    fn set_particles_enabled(&mut self, enabled: bool) {
        self.particle_system.set_enabled(enabled);
    }

    fn is_particles_enabled(&self) -> bool {
        self.particle_system.is_enabled()
    }

    fn add_light(&mut self, light: crate::renderer::Light) -> Option<usize> {
        self.pipeline.light_table.add(light)
    }

    fn remove_light(&mut self, id: usize) -> bool {
        self.pipeline.light_table.remove(id)
    }

    fn set_light_transform(
        &mut self,
        id: usize,
        position: glam::Vec3,
        direction: glam::Vec3,
    ) -> bool {
        self.pipeline
            .light_table
            .set_transform(id, position, direction)
    }

    fn light_count(&self) -> usize {
        self.pipeline.light_table.len()
    }

    fn add_directional_light(&mut self, light: crate::renderer::DirectionalLight) -> Option<usize> {
        let slot = self.pipeline.dir_light_table.add(light)?;
        self.pipeline.shadow_dirty = true;
        Some(slot)
    }

    fn remove_directional_light(&mut self, id: usize) -> bool {
        let removed = self.pipeline.dir_light_table.remove(id);
        if removed {
            self.pipeline.shadow_dirty = true;
        }
        removed
    }

    fn set_directional_light(
        &mut self,
        id: usize,
        light: crate::renderer::DirectionalLight,
    ) -> bool {
        let updated = self.pipeline.dir_light_table.set(id, light);
        if updated {
            self.pipeline.shadow_dirty = true;
        }
        updated
    }

    fn directional_light_count(&self) -> usize {
        self.pipeline.dir_light_table.len()
    }

    fn directional_lights(&self) -> Vec<(usize, crate::renderer::DirectionalLight)> {
        self.pipeline.dir_light_table.entries()
    }

    fn set_reflections_enabled(&mut self, enabled: bool) {
        self.reflections_enabled = enabled;
        self.pipeline.reflections_enabled = enabled;
        if !enabled {
            self.pipeline.reflections_history_valid = false;
            self.pipeline.post.reflections_history_valid = false;
        }
    }

    fn is_reflections_enabled(&self) -> bool {
        self.reflections_enabled
    }

    fn set_ray_tracing_enabled(&mut self, _enabled: bool) {}

    fn is_ray_tracing_enabled(&self) -> bool {
        false
    }

    fn is_ray_tracing_supported(&self) -> bool {
        false
    }

    fn set_skybox_cubemap(&mut self, size: u32, packed_rgba: &[u8]) -> Result<(), RendererError> {
        let expected = (size as usize) * (size as usize) * 4 * 6;
        if !packed_rgba.is_empty() && packed_rgba.len() != expected {
            return Err(RendererError::VulkanError(format!(
                "skybox cubemap: expected {expected} RGBA bytes, got {}",
                packed_rgba.len()
            )));
        }
        self.cubemap_dims = if size > 0 { Some((size, size)) } else { None };
        self.cubemap_bytes = packed_rgba.to_vec();
        if size > 0 && !packed_rgba.is_empty() {
            self.pipeline.upload_skybox_cubemap(size, packed_rgba)?;
            self.skybox_enabled = true;
            self.pipeline.skybox_enabled = true;
        } else {
            self.pipeline.skybox_has_cubemap = false;
            self.pipeline.skybox_cubemap_dims = None;
        }
        Ok(())
    }

    fn use_procedural_skybox(&mut self) {
        self.skybox_enabled = true;
        self.pipeline.skybox_enabled = true;
        self.pipeline.skybox_has_cubemap = false;
    }

    fn set_overlay_batch(&mut self, batch: OverlayBatch) {
        self.pipeline.overlay_batch = batch;
    }

    fn clear_overlay(&mut self) {
        self.pipeline.overlay_batch.clear();
    }

    fn set_selected_mesh_indices(&mut self, indices: Vec<usize>) {
        self.pipeline.selected_mesh_indices = indices;
    }

    fn upload_texture_slot(
        &mut self,
        slot_idx: usize,
        _reused: bool,
        rgba: &[u8],
        width: u32,
        height: u32,
        color_space: TextureColorSpace,
    ) -> Result<(), RendererError> {
        self.pipeline.upload_texture_slot_with_color_space(
            slot_idx,
            rgba,
            width,
            height,
            color_space,
        )
    }

    fn remove_texture_slot(&mut self, slot_idx: usize) {
        self.pipeline.remove_texture_slot(slot_idx);
    }

    fn upsert_material_slot(
        &mut self,
        slot_idx: usize,
        _is_new_slot: bool,
        material: &ResolvedMaterial,
    ) -> Result<(), RendererError> {
        self.pipeline.materials.insert(slot_idx, material.clone());
        Ok(())
    }

    fn remove_material_slot(&mut self, slot_idx: usize) {
        self.pipeline.materials.remove(&slot_idx);
    }

    fn upsert_mesh_slot(
        &mut self,
        slot_idx: usize,
        _is_new_slot: bool,
        mesh: &Mesh,
        transform: Mat4,
        normal_cols: [[f32; 4]; 3],
    ) -> Result<u32, RendererError> {
        let triangles = self
            .pipeline
            .upsert_mesh(slot_idx, &mesh.vertices, &mesh.indices)?;
        if self.last_mesh_matrices.len() <= slot_idx {
            self.last_mesh_matrices.resize(slot_idx + 1, Mat4::ZERO);
            self.last_mesh_normal_cols
                .resize(slot_idx + 1, [[0.0; 4]; 3]);
        }
        self.last_mesh_matrices[slot_idx] = transform;
        self.last_mesh_normal_cols[slot_idx] = normal_cols;
        if self.pipeline.mesh_bounds.len() <= slot_idx {
            let empty = crate::common::BoundingSphere {
                center: glam::Vec3::ZERO,
                radius: 0.0,
            };
            self.pipeline.mesh_local_bounds.resize(slot_idx + 1, empty);
            self.pipeline.mesh_bounds.resize(slot_idx + 1, empty);
        }
        let local_center = glam::Vec3::from_array(mesh.center);
        let max_scale = transform
            .x_axis
            .truncate()
            .length()
            .max(transform.y_axis.truncate().length())
            .max(transform.z_axis.truncate().length())
            .max(1e-4);
        self.pipeline.mesh_local_bounds[slot_idx] = crate::common::BoundingSphere {
            center: local_center,
            radius: mesh.radius,
        };
        self.pipeline.mesh_bounds[slot_idx] = crate::common::BoundingSphere {
            center: transform.transform_point3(local_center),
            radius: mesh.radius * max_scale,
        };
        Ok(self
            .pipeline
            .mesh_slot(slot_idx)
            .map(|s| s.index_count as u32)
            .unwrap_or(triangles * 3))
    }

    fn update_mesh_transform(
        &mut self,
        slot_idx: usize,
        transform: Mat4,
        normal_cols: [[f32; 4]; 3],
    ) {
        if slot_idx < self.last_mesh_matrices.len() {
            self.last_mesh_matrices[slot_idx] = transform;
            self.last_mesh_normal_cols[slot_idx] = normal_cols;
        }
        if let (Some(local), Some(bounds)) = (
            self.pipeline.mesh_local_bounds.get(slot_idx).copied(),
            self.pipeline.mesh_bounds.get_mut(slot_idx),
        ) {
            let max_scale = transform
                .x_axis
                .truncate()
                .length()
                .max(transform.y_axis.truncate().length())
                .max(transform.z_axis.truncate().length())
                .max(1e-4);
            bounds.center = transform.transform_point3(local.center);
            bounds.radius = local.radius * max_scale;
        }
    }

    fn remove_mesh_slot(&mut self, slot_idx: usize) {
        self.pipeline.remove_mesh(slot_idx);
    }

    fn set_mesh_instances(
        &mut self,
        slot_idx: usize,
        transforms: &[Mat4],
    ) -> Result<(), RendererError> {
        // B-035: instanced draw buffers.
        self.pipeline.set_instances(slot_idx, transforms)
    }

    fn mesh_instance_count(&self, slot_idx: usize) -> usize {
        self.pipeline.instance_count(slot_idx)
    }

    fn render_and_readback(
        &mut self,
        width: u32,
        height: u32,
        shader: &Shader,
        camera: &Camera,
        scene: &Scene,
        scene_graph: &mut SceneGraph,
        cull_bvh: &mut CullBvh,
        mesh_infos: &[MeshRenderInfo],
        format: crate::capture::ReadbackFormat,
    ) -> Result<(crate::capture::CapturedImage, RenderStats), RendererError> {
        let cpu_start = std::time::Instant::now();
        if width == 0 || height == 0 {
            return Err(RendererError::VulkanError(
                "headless capture extent must be non-zero".to_string(),
            ));
        }
        let prep = self.prepare_frame_state(
            width,
            height,
            shader,
            camera,
            scene,
            scene_graph,
            cull_bvh,
            mesh_infos,
        )?;
        let post_inputs = self.build_post_inputs(camera, &prep);
        let include_overlay = self.is_post_pass_active(crate::renderer::PostPass::Ui);
        let img = self.pipeline.encode_headless_readback(
            &self.draws_scratch,
            &post_inputs,
            include_overlay,
            format,
        )?;
        self.pipeline.reflections_history_valid = self.pipeline.post.reflections_history_valid;
        self.pipeline.advance_frame();
        let stats = self.build_render_stats(cpu_start, prep.total, prep.draw_calls, prep.visible_triangles, prep.shadow_will_render);
        Ok((img, stats))
    }

    #[allow(clippy::too_many_arguments)]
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
        let cpu_start = std::time::Instant::now();
        if width == 0 || height == 0 {
            let total = if mesh_infos.is_empty() {
                scene.meshes.len()
            } else {
                mesh_infos.iter().filter(|m| m.alive).count()
            };
            return Ok(RenderStats {
                total_objects: total,
                msaa_samples: self.pipeline.msaa_sample_count() as u32,
                ..Default::default()
            });
        }
        let prep = self.prepare_frame_state(
            width,
            height,
            shader,
            camera,
            scene,
            scene_graph,
            cull_bvh,
            mesh_infos,
        )?;
        let post_inputs = self.build_post_inputs(camera, &prep);
        let include_overlay = self.is_post_pass_active(crate::renderer::PostPass::Ui);
        if self.layer.is_some() {
            self.pipeline.encode_presentable_frame_hdr(
                self.layer.as_ref(),
                &self.draws_scratch,
                &post_inputs,
                include_overlay,
            )?;
            self.pipeline.reflections_history_valid = self.pipeline.post.reflections_history_valid;
        }
        self.pipeline.advance_frame();
        Ok(self.build_render_stats(
            cpu_start,
            prep.total,
            prep.draw_calls,
            prep.visible_triangles,
            prep.shadow_will_render && self.layer.is_some(),
        ))
    }
}

#[cfg(target_os = "macos")]
struct MetalFramePrep {
    total: usize,
    draw_calls: usize,
    visible_triangles: usize,
    shadow_will_render: bool,
    camera_pos: [f32; 4],
    sun_dir: glam::Vec3,
    view_proj: Mat4,
    inv_view_proj: Mat4,
}

#[cfg(target_os = "macos")]
impl MetalSurface {
    #[inline]
    fn is_post_pass_active(&self, pass: crate::renderer::PostPass) -> bool {
        self.post_chain
            .iter()
            .find(|n| n.pass == pass)
            .map(|n| n.enabled)
            .unwrap_or(true)
    }

    fn build_post_inputs<'a>(
        &self,
        camera: &'a Camera,
        prep: &MetalFramePrep,
    ) -> self::post::MetalPostInputs<'a> {
        let proj_clip = Mat4::from_cols_array_2d(&metal_camera_space_matrix())
            * Mat4::from_cols_array_2d(&camera.projection_matrix);
        let inv_proj_clip = if proj_clip.determinant().abs() > 1e-12 {
            proj_clip.inverse()
        } else {
            Mat4::IDENTITY
        };
        self::post::MetalPostInputs {
            width: self.extent.0,
            height: self.extent.1,
            camera,
            camera_pos: prep.camera_pos,
            sun_dir: prep.sun_dir,
            proj_clip,
            inv_proj_clip,
            view_proj: prep.view_proj,
            inv_view_proj: prep.inv_view_proj,
            tonemapping_enabled: self.pipeline.tonemapping_enabled
                && self.is_post_pass_active(crate::renderer::PostPass::Tonemap),
            tonemap_mode: self.pipeline.tonemap_mode,
            exposure: self.pipeline.exposure,
            bloom_config: self.pipeline.bloom_config,
            ssao_config: self.pipeline.ssao_config,
            fog_config: self.pipeline.fog_config,
            fxaa_config: self.pipeline.fxaa_config,
            lut_config: self.lut_config,
            dof_config: self.dof_config,
            motion_blur_config: self.motion_blur_config,
            bloom_enabled: self.is_post_pass_active(crate::renderer::PostPass::Bloom),
            ssao_enabled: self.is_post_pass_active(crate::renderer::PostPass::Ssao),
            oit_active: false,
            dof_enabled: self.is_post_pass_active(crate::renderer::PostPass::DepthOfField),
            motion_blur_enabled: self.is_post_pass_active(crate::renderer::PostPass::MotionBlur),
            lut_enabled: self.is_post_pass_active(crate::renderer::PostPass::ColorGrading),
            fxaa_enabled: self.is_post_pass_active(crate::renderer::PostPass::Fxaa),
        }
    }

    fn build_render_stats(
        &self,
        cpu_start: std::time::Instant,
        total: usize,
        draw_calls: usize,
        visible_triangles: usize,
        shadow_pass_rendered: bool,
    ) -> RenderStats {
        let visible = self.draws_scratch.len();
        RenderStats {
            visible_objects: visible,
            total_objects: total,
            culled_objects: total.saturating_sub(visible),
            draw_calls,
            visible_triangles,
            cpu_frame_ms: cpu_start.elapsed().as_secs_f64() * 1000.0,
            shadow_pass_rendered,
            reflections_pass_rendered: self.reflections_enabled,
            ray_tracing_active: false,
            msaa_samples: self.pipeline.msaa_sample_count() as u32,
            shadow_cascades: self.pipeline.shadow_cascades,
            hdr_target: true,
            reflection_probes: self.reflection_probes.len(),
            lod_selections: 0,
            auto_batches: 0,
            active_lights: if self.pipeline.local_lights_enabled {
                self.pipeline.light_table.len()
            } else {
                0
            },
            forward_plus: self.pipeline.forward_plus_enabled
                && !self.pipeline.light_table.is_empty(),
            local_shadow_lights: self.pipeline.local_shadow_light_count,
            post_passes: crate::renderer::plan_post_passes(
                &self.post_chain,
                true,
                self.pipeline.tonemapping_enabled,
                self.reflections_enabled,
            )
            .into_iter()
            .filter(|p| crate::renderer::is_post_pass_implemented(*p))
            .collect(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_frame_state(
        &mut self,
        width: u32,
        height: u32,
        _shader: &Shader,
        camera: &Camera,
        scene: &Scene,
        scene_graph: &mut SceneGraph,
        cull_bvh: &mut CullBvh,
        mesh_infos: &[MeshRenderInfo],
    ) -> Result<MetalFramePrep, RendererError> {
        if (width, height) != self.extent {
            self.set_surface_extent(width, height);
        }

        // Mirror the Vulkan frame path's per-frame scene sync: detect moved
        // mesh matrices, refit the BVH, mark shadows dirty, and propagate visibility.
        let mut meshes_moved = false;
        for (idx, mesh) in scene.meshes.iter().enumerate() {
            if mesh_infos.get(idx).map(|m| !m.alive).unwrap_or(false) {
                continue;
            }
            let current = *mesh.matrix.borrow();
            if self.last_mesh_matrices.get(idx).copied() != Some(current) {
                if self.last_mesh_matrices.len() <= idx {
                    self.last_mesh_matrices
                        .resize(scene.meshes.len(), Mat4::ZERO);
                    self.last_mesh_normal_cols
                        .resize(scene.meshes.len(), [[0.0; 4]; 3]);
                }
                self.last_mesh_matrices[idx] = current;
                self.last_mesh_normal_cols[idx] =
                    crate::renderer::compute_normal_matrix_cols_public(current);
                if let Some(sphere) = scene_graph.sync_mesh_matrix(idx, current) {
                    cull_bvh.update_mesh_bounds(idx, sphere);
                } else {
                    cull_bvh.mark_dirty();
                }
                meshes_moved = true;
            }
        }
        scene_graph.refresh_dirty_transforms();
        scene_graph.propagate_visibility();
        cull_bvh.set_node_visibility(scene_graph);
        if cull_bvh.is_dirty() {
            *cull_bvh = CullBvh::build(scene_graph, 16);
            self.set_scene_bounds(scene_graph.compute_scene_bounds());
            self.pipeline.shadow_dirty = true;
        } else if meshes_moved {
            self.set_scene_bounds(scene_graph.compute_scene_bounds());
            self.pipeline.shadow_dirty = true;
        }
        let bounds = if self.cached_bounds.radius > 0.0 {
            self.cached_bounds
        } else {
            BoundingSphere {
                center: glam::Vec3::ZERO,
                radius: 1.0,
            }
        };
        self.cached_bounds = bounds;

        // Frame uniforms (mirror VulkanState::render_frame's construction).
        let mut dir_lights = [crate::renderer::DirectionalLightUniforms::default();
            crate::renderer::MAX_DIRECTIONAL_LIGHTS];
        let (_dir_count, _primary_idx, primary_dir) =
            self.pipeline.dir_light_table.pack(&mut dir_lights);
        let light_pos = primary_dir * 70.0;
        let light_space_matrix =
            metal_fit_directional_shadow_matrix(camera, &bounds, light_pos);
        let cascade_count = (self.pipeline.shadow_cascades as usize)
            .clamp(1, crate::renderer::MAX_SHADOW_CASCADES);
        let splits = metal_shadow_cascade_splits(cascade_count);
        let mut cascade_matrices = [light_space_matrix; crate::renderer::MAX_SHADOW_CASCADES];
        for (i, split) in splits.iter().enumerate().take(cascade_count) {
            cascade_matrices[i] =
                metal_fit_cascade_shadow_matrix(camera, split[0], split[1], light_pos);
        }
        self.pipeline.shadow_cascade_matrices = cascade_matrices;
        self.pipeline.shadow_cascade_splits = [
            splits[0][1],
            splits[1][1],
            splits[2][1],
            cascade_count as f32,
        ];
        if cascade_matrices != self.pipeline.last_cascade_matrices
            || cascade_count != self.pipeline.last_cascade_count
        {
            self.pipeline.shadow_dirty = true;
        }
        let camera_pos = metal_extract_camera_world_pos(&camera.modelview_matrix);
        let mut frame_uniforms = build_metal_frame_uniforms(
            &camera.projection_matrix,
            &camera.modelview_matrix,
            &light_space_matrix.to_cols_array_2d(),
            light_pos,
            camera_pos,
        );
        let vw = self.extent.0.max(1) as f32;
        let vh = self.extent.1.max(1) as f32;
        frame_uniforms.reflection_params = [
            if self.reflections_enabled { 1.0 } else { 0.0 },
            if self.skybox_enabled { 1.0 } else { 0.0 },
            if self.pipeline.skybox_has_cubemap {
                1.0
            } else {
                0.0
            },
            if self.pipeline.post.reflections_history_valid {
                1.0
            } else {
                0.0
            },
        ];
        frame_uniforms.light_pos[3] = if self.shadows_enabled { 1.0 } else { 0.0 };
        let light_count = if self.pipeline.local_lights_enabled {
            self.pipeline.light_table.len().min(crate::renderer::MAX_LIGHTS)
        } else {
            0
        };
        // light_params.z = 0.0: HDR target outputs linear color; post-composite handles tonemap/exposure.
        frame_uniforms.light_params = [
            if self.pipeline.local_lights_enabled {
                1.0
            } else {
                0.0
            },
            light_count as f32,
            0.0,
            if self.pipeline.forward_plus_enabled {
                1.0
            } else {
                0.0
            },
        ];
        frame_uniforms.viewport = [vw, vh, 1.0 / vw, 1.0 / vh];
        let view_proj = Mat4::from_cols_array_2d(&metal_camera_space_matrix())
            * Mat4::from_cols_array_2d(&camera.projection_matrix)
            * Mat4::from_cols_array_2d(&camera.modelview_matrix);
        let inv_view_proj = Mat4::from_cols_array_2d(&frame_uniforms.inv_view_proj);
        self.pipeline
            .set_uniform_bytes(bytemuck::bytes_of(&frame_uniforms));

        // Frustum-cull the scene graph into reusable scratch buffers (zero steady-state alloc).
        let frustum = frustum_query::frustum::Frustum::from_modelview_and_projection_2d(
            &camera.modelview_matrix,
            &camera.projection_matrix,
        );
        self.visible_meshes_scratch.clear();
        cull_bvh.collect_visible_into(
            scene_graph,
            &frustum,
            &mut self.cull_scratch,
            &mut self.visible_meshes_scratch,
        );

        // Plan the draw order: texture-sorted opaque first, then blended back-to-front.
        let cam_pos = glam::Vec3::new(camera_pos[0], camera_pos[1], camera_pos[2]);
        plan_metal_draw_list_into(
            &self.visible_meshes_scratch,
            mesh_infos,
            &scene.meshes,
            cam_pos,
            &mut self.opaque_scratch,
            &mut self.blended_scratch,
        );

        // Ensure runtime-added meshes have GPU buffers even when `mesh_infos`
        // was never populated for them (the macOS `Renderer::new` path leaves
        // it empty). Slot indices mirror scene mesh indices.
        if self.pipeline.mesh_slot_count() < scene.meshes.len() {
            for (idx, mesh) in scene.meshes.iter().enumerate() {
                if self.pipeline.mesh_slot(idx).is_none() {
                    self.pipeline
                        .upsert_mesh(idx, &mesh.vertices, &mesh.indices)?;
                }
            }
        }

        self.draws_scratch.clear();
        let mut draw_calls = 0usize;
        let mut visible_triangles = 0usize;
        for &mesh_idx in self
            .opaque_scratch
            .iter()
            .chain(self.blended_scratch.iter().map(|(_, idx)| idx))
        {
            let mesh_ref = scene.meshes.get(mesh_idx);
            let mat_ref = mesh_ref.and_then(|m| scene.materials.get(m.material_index));
            let resolved_mat = mesh_infos
                .get(mesh_idx)
                .and_then(|info| info.material_index)
                .or_else(|| mesh_ref.map(|m| m.material_index))
                .and_then(|mi| self.pipeline.materials.get(&mi));
            let (diffuse, texture_index, alpha_mode) = mesh_infos
                .get(mesh_idx)
                .map(|info| (info.material_diffuse, info.texture_index, info.alpha_mode))
                .unwrap_or_else(|| {
                    if let Some(rm) = resolved_mat {
                        let am = rm.alpha_mode;
                        let ti = rm.albedo_slot.unwrap_or(0);
                        let diff = [
                            rm.diffuse[0],
                            rm.diffuse[1],
                            rm.diffuse[2],
                            if rm.albedo_slot.is_some() { 1.0 } else { 0.0 },
                        ];
                        (diff, ti, am)
                    } else {
                        let mat_diffuse = mat_ref
                            .map(|mat| [mat.diffuse[0], mat.diffuse[1], mat.diffuse[2], 0.0])
                            .unwrap_or([0.8, 0.8, 0.8, 0.0]);
                        let am = mat_ref
                            .map(|mat| mat.alpha_mode)
                            .unwrap_or(crate::common::AlphaMode::Opaque);
                        (mat_diffuse, 0, am)
                    }
                });
            let opacity = resolved_mat
                .map(|m| m.opacity.clamp(0.0, 1.0))
                .or_else(|| mat_ref.map(|m| m.opacity.clamp(0.0, 1.0)))
                .unwrap_or(1.0);
            let (alpha_cutoff, is_blend) = match alpha_mode {
                crate::common::AlphaMode::Opaque => (-1.0, false),
                crate::common::AlphaMode::Mask(c) => (c.clamp(0.0, 1.0), false),
                crate::common::AlphaMode::Blend => (-1.0, true),
            };
            let is_double_sided = mesh_infos
                .get(mesh_idx)
                .map(|info| info.is_double_sided())
                .unwrap_or_else(|| {
                    resolved_mat
                        .map(|rm| rm.double_sided || rm.alpha_mode != crate::common::AlphaMode::Opaque)
                        .or_else(|| {
                            mat_ref.map(|m| m.double_sided || m.alpha_mode != crate::common::AlphaMode::Opaque)
                        })
                        .unwrap_or(false)
                });
            let (
                metallic_factor,
                roughness_factor,
                uv_scale,
                uv_offset,
                norm_t,
                rough_t,
                metal_t,
                has_albedo,
            ) = if let Some(rm) = resolved_mat {
                (
                    rm.metallic_factor,
                    rm.roughness_factor,
                    rm.uv_scale,
                    rm.uv_offset,
                    rm.normal_slot,
                    rm.roughness_slot,
                    rm.metallic_slot,
                    rm.albedo_slot.is_some() || diffuse[3] > 0.5,
                )
            } else if let Some(mat) = mat_ref {
                (
                    mat.metallic_factor,
                    mat.roughness_factor,
                    mat.uv_scale,
                    mat.uv_offset,
                    None,
                    None,
                    None,
                    diffuse[3] > 0.5,
                )
            } else {
                (
                    0.0,
                    0.85,
                    [1.0, 1.0],
                    [0.0, 0.0],
                    None,
                    None,
                    None,
                    diffuse[3] > 0.5,
                )
            };
            let Some(slot) = self.pipeline.mesh_slot(mesh_idx) else {
                continue;
            };
            if slot.index_count == 0 {
                continue;
            }
            let model = mesh_ref
                .map(|m| *m.matrix.borrow())
                .unwrap_or(glam::Mat4::IDENTITY);
            let normal_cols = self
                .last_mesh_normal_cols
                .get(mesh_idx)
                .copied()
                .unwrap_or_else(|| crate::renderer::compute_normal_matrix_cols_public(model));
            self.draws_scratch.push(
                MetalFrameDraw::new(
                    mesh_idx,
                    slot.index_count,
                    slot.instance_count,
                    texture_index,
                    model,
                    normal_cols,
                    diffuse,
                )
                .with_alpha(opacity, alpha_cutoff, is_blend)
                .with_double_sided(is_double_sided)
                .with_pbr(
                    metallic_factor,
                    roughness_factor,
                    uv_scale,
                    uv_offset,
                    norm_t,
                    rough_t,
                    metal_t,
                    has_albedo,
                )
                .with_emissive_ao(
                    resolved_mat
                        .map(|rm| rm.emissive_factor)
                        .or_else(|| mat_ref.map(|m| m.emissive_factor))
                        .unwrap_or([0.0, 0.0, 0.0]),
                    resolved_mat.and_then(|rm| rm.emissive_slot),
                    resolved_mat.and_then(|rm| rm.ao_slot),
                    resolved_mat
                        .map(|rm| rm.unlit)
                        .or_else(|| mat_ref.map(|m| m.unlit))
                        .unwrap_or(false),
                )
                .with_pbr_extensions(
                    resolved_mat
                        .map(|rm| rm.clearcoat_factor)
                        .or_else(|| mat_ref.map(|m| m.clearcoat_factor))
                        .unwrap_or(0.0),
                    resolved_mat
                        .map(|rm| rm.clearcoat_roughness)
                        .or_else(|| mat_ref.map(|m| m.clearcoat_roughness))
                        .unwrap_or(0.0),
                    resolved_mat.and_then(|rm| rm.clearcoat_normal_slot),
                    resolved_mat
                        .map(|rm| rm.sheen_color)
                        .or_else(|| mat_ref.map(|m| m.sheen_color))
                        .unwrap_or([0.0, 0.0, 0.0]),
                    resolved_mat
                        .map(|rm| rm.sheen_roughness)
                        .or_else(|| mat_ref.map(|m| m.sheen_roughness))
                        .unwrap_or(0.0),
                    resolved_mat
                        .map(|rm| rm.transmission_factor)
                        .or_else(|| mat_ref.map(|m| m.transmission_factor))
                        .unwrap_or(0.0),
                    resolved_mat
                        .map(|rm| rm.ior)
                        .or_else(|| mat_ref.map(|m| m.ior))
                        .unwrap_or(crate::common::DEFAULT_IOR),
                ),
            );
            draw_calls += 1;
            visible_triangles += slot.index_count / 3;
        }
        self.pipeline.skybox_enabled = self.skybox_enabled;
        self.pipeline.oit_enabled =
            self.oit_enabled && self.is_post_pass_active(crate::renderer::PostPass::Oit);
        self.pipeline
            .stage_gi_and_decals(&self.gi_grid, &self.decal_table, self.decals_enabled)?;
        self.pipeline.stage_local_shadows()?;
        self.pipeline.staged_particles.clear();
        self.pipeline.staged_particle_additive.clear();
        if self.particle_system.is_enabled() && self.particle_system.emitter_count() > 0 {
            let cap = self.particle_system.total_capacity() as usize;
            if self.particles_cpu.len() != cap {
                self.particles_cpu
                    .resize(cap, crate::particles::GpuParticle::default());
            }
            let dt = self.fixed_dt.unwrap_or(1.0 / 60.0).clamp(0.0, 0.1);
            let _alive = self.particle_system.step_cpu(dt, &mut self.particles_cpu);
            let mut additive_by_id = [false; crate::particles::MAX_PARTICLE_EMITTERS];
            for slot in 0..crate::particles::MAX_PARTICLE_EMITTERS {
                if let Some(cfg) = self
                    .particle_system
                    .emitter_config(crate::particles::ParticleEmitterId(slot))
                {
                    additive_by_id[slot] =
                        cfg.blend_mode == crate::particles::ParticleBlendMode::Additive;
                }
            }
            for p in &self.particles_cpu {
                if p.params[3] > 0.5 {
                    let eid = (p.params[2].round() as usize)
                        .min(crate::particles::MAX_PARTICLE_EMITTERS - 1);
                    self.pipeline.staged_particles.push(*p);
                    self.pipeline
                        .staged_particle_additive
                        .push(additive_by_id[eid]);
                }
            }
        }
        let shadow_will_render = self.shadows_enabled && self.pipeline.shadow_dirty;
        self.pipeline
            .prepare_overlay_vertices(camera, scene, mesh_infos, &self.last_mesh_matrices);

        let total = if mesh_infos.is_empty() {
            scene.meshes.len()
        } else {
            mesh_infos.iter().filter(|m| m.alive).count()
        };

        Ok(MetalFramePrep {
            total,
            draw_calls,
            visible_triangles,
            shadow_will_render,
            camera_pos,
            sun_dir: primary_dir,
            view_proj,
            inv_view_proj,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_metal_surface_scaffold_contract() {
        let mut surface = MetalSurface::from_canvas_handle(MetalCanvasHandle {
            device: std::ptr::null(),
            layer: std::ptr::null_mut(),
            extent: (640, 480),
        })
        .unwrap();
        assert_eq!(surface.kind().as_str(), "metal");
        assert_eq!(surface.extent(), (640, 480));
        assert!(surface.resize(0, 100).unwrap() == false);
        assert!(surface.resize(1024, 768).unwrap());
        assert_eq!(surface.extent(), (1024, 768));
        assert!(MetalSurface::from_canvas_handle(MetalCanvasHandle {
            device: std::ptr::null(),
            layer: std::ptr::null_mut(),
            extent: (0, 0),
        })
        .is_err());
        // Null handles leave the surface detached but valid.
        assert!(surface.is_pending_attach());
        assert!(surface.layer_ptr().is_null());
        assert!(surface.device_ptr().is_null());
        assert!(surface.is_shadows_enabled());
        surface.set_shadows_enabled(false);
        assert!(!surface.is_shadows_enabled());
        surface.set_shadows_enabled(true);
        assert!(surface.is_shadows_enabled());
        assert!(!surface.is_ray_tracing_supported());
        surface.set_ray_tracing_enabled(true);
        assert!(!surface.is_ray_tracing_enabled());
    }

    #[test]
    fn test_metal_surface_detached_construction() {
        let surface = MetalSurface::new_detached(320, 240).unwrap();
        assert_eq!(surface.extent(), (320, 240));
        assert!(surface.is_pending_attach());
        assert!(MetalSurface::new_detached(0, 1).is_err());
        assert!(MetalSurface::new_detached(1, 0).is_err());
    }

    #[test]
    fn test_metal_canvas_handle_with_null_layer_is_detached() {
        // Mirrors the Renderer::new macOS path: null device/layer must not fail.
        let surface = MetalSurface::from_canvas_handle(MetalCanvasHandle {
            device: std::ptr::null(),
            layer: std::ptr::null_mut(),
            extent: (800, 600),
        })
        .unwrap();
        assert!(surface.is_pending_attach());
    }

    #[test]
    fn test_retain_metal_device_null_is_none() {
        assert!(unsafe { retain_metal_device(std::ptr::null_mut()) }.is_none());
        assert!(unsafe { retain_metal_layer(std::ptr::null_mut()) }.is_none());
    }

    #[test]
    fn test_metal_frame_uniform_layout_matches_msl() {
        // The CPU-side mirror of the MSL `FrameUniforms` struct is 4 matrices
        // (projection/view/lightSpace/cameraSpace, 256 bytes) + lightPos +
        // cameraPos (32 bytes) + reflectionParams + viewport (32 bytes) +
        // invViewProj (64 bytes) + lightParams (16) + probe{Position,BoxMin,BoxMax} (48) = 448.
        // Dynamic lights live in `buffer(7)` (B-141 parity).
        let expected_size = 4 * 64 + 32 + 16 + 16 + 64 + 16 + 48;
        assert_eq!(std::mem::size_of::<MetalFrameUniforms>(), expected_size);
        let uniforms = build_metal_frame_uniforms(
            &glam::Mat4::from_scale(glam::Vec3::splat(2.0)).to_cols_array_2d(),
            &[[0.0; 4]; 4],
            &[[0.0; 4]; 4],
            glam::Vec3::new(1.0, 2.0, 3.0),
            [4.0, 5.0, 6.0, 1.0],
        );
        let bytes = bytemuck::bytes_of(&uniforms);
        assert_eq!(bytes.len(), expected_size);
        // light_pos (field 4) starts at byte 192 (after the 3 matrices).
        let light_bytes: &[u8] = bytemuck::bytes_of(&[1.0f32, 2.0, 3.0, 1.0]);
        assert_eq!(&bytes[192..192 + light_bytes.len()], light_bytes);
        // camera_space_matrix keeps Y unflipped (+1.0, Metal NDC is Y-up) and remaps Z [-1,1]->[0,1].
        assert_eq!(uniforms.camera_space_matrix[1][1], 1.0);
        assert_eq!(uniforms.camera_space_matrix[2][2], 0.5);
        assert_eq!(uniforms.camera_space_matrix[3][2], 0.5);
        assert_eq!(uniforms.camera_space_matrix[3][3], 1.0);
        // The camera-space matrix is exactly the GLSL clip in vulkan.vert.
        let expected = metal_camera_space_matrix();
        assert_eq!(uniforms.camera_space_matrix, expected);
    }

    #[test]
    fn test_metal_draw_block_layout_and_normal_widening() {
        // model (64) + normalCols (64) + diffuse (16) = 144 bytes, no padding.
        assert_eq!(std::mem::size_of::<MetalDrawBlock>(), 144);
        let model = glam::Mat4::from_translation(glam::Vec3::new(1.0, 2.0, 3.0));
        let normal_cols = crate::renderer::compute_normal_matrix_cols_public(model);
        let block = MetalDrawBlock::from_parts(model, &normal_cols, [0.25, 0.5, 0.75, 1.0]);
        assert_eq!(block.model, model.to_cols_array_2d());
        // normalCols keeps the 3x3 inverse-transpose in the first 3 columns.
        assert_eq!(block.normal_cols[3][3], 1.0);
        for col in 0..3 {
            for row in 0..4 {
                assert_eq!(block.normal_cols[col][row], normal_cols[col][row]);
            }
        }
        assert_eq!(block.material_diffuse, [0.25, 0.5, 0.75, 1.0]);
        // Diffuse sits at byte offset 128 within the block (MSL buffer 6).
        let bytes = bytemuck::bytes_of(&block);
        assert_eq!(
            &bytes[MetalDrawBlock::DIFFUSE_OFFSET..MetalDrawBlock::DIFFUSE_OFFSET + 16],
            bytemuck::bytes_of(&[0.25f32, 0.5, 0.75, 1.0])
        );
    }

    #[test]
    fn test_metal_camera_world_pos_extraction() {
        let view = glam::Mat4::from_translation(glam::Vec3::new(1.0, 2.0, 3.0)).to_cols_array_2d();
        let pos = metal_extract_camera_world_pos(&view);
        assert_eq!(pos, [-1.0, -2.0, -3.0, 1.0]);
        // A singular view matrix falls back to the origin.
        let singular = [[0.0f32; 4]; 4];
        assert_eq!(
            metal_extract_camera_world_pos(&singular),
            [0.0, 0.0, 0.0, 1.0]
        );
    }

    #[test]
    fn test_metal_draw_list_orders_opaque_then_blended_back_to_front() {
        let info =
            |alive: bool, index_count: u32, alpha: crate::common::AlphaMode| MeshRenderInfo {
                first_index: 0,
                index_count,
                texture_index: 0,
                material_index: None,
                alpha_mode: alpha,
                double_sided: false,
                material_diffuse: [1.0; 4],
                alive,
                has_custom_buffers: false,
                lod_ranges: Vec::new(),
            };
        let mesh_infos = vec![
            info(true, 3, crate::common::AlphaMode::Opaque), // 0 near
            info(false, 3, crate::common::AlphaMode::Opaque), // 1 dead
            info(true, 0, crate::common::AlphaMode::Opaque), // 2 empty
            info(true, 3, crate::common::AlphaMode::Blend),  // 3 near blend
            info(true, 3, crate::common::AlphaMode::Blend),  // 4 far blend
        ];
        let alpha_modes = vec![
            crate::common::AlphaMode::Opaque,
            crate::common::AlphaMode::Opaque,
            crate::common::AlphaMode::Opaque,
            crate::common::AlphaMode::Blend,
            crate::common::AlphaMode::Blend,
        ];
        let cam = glam::Vec3::ZERO;
        let centers = vec![
            glam::Vec3::ZERO,
            glam::Vec3::ZERO,
            glam::Vec3::ZERO,
            glam::Vec3::new(0.0, 0.0, 1.0),  // near
            glam::Vec3::new(0.0, 0.0, 50.0), // far
        ];
        let (opaque, blended) = plan_metal_draw_list(
            &[0, 1, 2, 3, 4, 99],
            &mesh_infos,
            &alpha_modes,
            &centers,
            cam,
        );
        // Mesh 0 (opaque, alive) draws; explicitly dead (1) and empty (2) are
        // dropped. Out-of-range entries (99) are treated as alive by design
        // (the macOS Renderer path leaves `mesh_infos` empty), so they draw
        // with a default diffuse once their pipeline slot exists.
        assert_eq!(opaque, vec![0, 99]);
        // Blended draws go farthest-first.
        assert_eq!(blended, vec![4, 3]);
    }
}
#[cfg(all(test, target_os = "macos"))]
mod device_runtime_tests {
    use super::*;

    #[test]
    fn test_metal_device_and_queue_create_headlessly() {
        // B-035 feasibility probe: real MTLDevice + command queue creation must
        // succeed without any window/AppKit run loop on macOS hosts.
        let device = objc2_metal::MTLCreateSystemDefaultDevice();
        assert!(device.is_some(), "no Metal device available on this host");
    }

    #[test]
    fn test_metal_detached_surface_render_frame_is_headless_and_plausible() {
        // B-052: a detached (no CAMetalLayer) MetalSurface must render the
        // scene headlessly without a window and report plausible stats.
        let mut surface = MetalSurface::from_canvas_handle(MetalCanvasHandle {
            device: std::ptr::null(),
            layer: std::ptr::null_mut(),
            extent: (640, 480),
        })
        .unwrap();
        let shader = crate::shader::Shader::default_vulkan().unwrap();
        let camera = crate::camera::Camera::new(640.0, 480.0);
        let scene = crate::scene::Scene {
            materials: Vec::new(),
            meshes: Vec::new(),
            images: Vec::new(),
        };
        let mut graph = crate::scenegraph::SceneGraph::from_scene(&scene);
        let mut bvh = crate::scenegraph::CullBvh::build(&graph, 16);
        let mesh_infos: Vec<MeshRenderInfo> = Vec::new();
        let stats = surface
            .render_frame(
                640,
                480,
                &shader,
                &camera,
                &scene,
                &mut graph,
                &mut bvh,
                &mesh_infos,
            )
            .unwrap();
        assert_eq!(stats.total_objects, 0);
        assert_eq!(stats.visible_objects, 0);
        // The frame advanced the pipeline counter and staged a full uniform payload.
        assert_eq!(surface.pipeline().frame_index(), 1);
        assert_eq!(
            surface.pipeline().uniform_payload_len(),
            std::mem::size_of::<MetalFrameUniforms>()
        );
    }

    #[test]
    fn test_metal_render_frame_culls_out_of_frustum_mesh() {
        // B-053: with a real mesh in the scene and an empty `mesh_infos`
        // (the macOS Renderer path), RenderStats visible/culled counts must
        // reflect CullBvh frustum traversal.
        use crate::common::{AlphaMode, Mesh, Vertex8f32};
        let mut surface = MetalSurface::from_canvas_handle(MetalCanvasHandle {
            device: std::ptr::null(),
            layer: std::ptr::null_mut(),
            extent: (640, 480),
        })
        .unwrap();
        let shader = crate::shader::Shader::default_vulkan().unwrap();
        let vertices: Vec<Vertex8f32> = [
            [-1.0, -1.0, -5.0],
            [1.0, -1.0, -5.0],
            [1.0, 1.0, -5.0],
            [-1.0, 1.0, -5.0],
        ]
        .iter()
        .map(|p| {
            let position = [p[0], p[1], p[2]];
            Vertex8f32 {
                position,
                normal: [0.0, 0.0, 1.0],
                texcoord: [0.0, 0.0],
            }
        })
        .collect();
        let mesh = Mesh {
            name: "quad".to_string(),
            vertices,
            indices: vec![0, 1, 2, 0, 2, 3],
            lods: Vec::new(),
            material_index: 0,
            radius: 2.0,
            center: [0.0, 0.0, -5.0],
            matrix: std::cell::RefCell::new(glam::Mat4::IDENTITY),
        };
        let scene = crate::scene::Scene {
            materials: Vec::new(),
            meshes: vec![mesh],
            images: Vec::new(),
        };
        let mut graph = crate::scenegraph::SceneGraph::from_scene(&scene);
        let mut bvh = crate::scenegraph::CullBvh::build(&graph, 16);
        let mesh_infos: Vec<MeshRenderInfo> = Vec::new();

        // Camera looking at the quad from +Z toward -Z: the mesh is visible.
        let front = crate::camera::Camera::look_at(
            640.0,
            480.0,
            glam::Vec3::ZERO,
            glam::Vec3::new(0.0, 0.0, -5.0),
        );
        let stats = surface
            .render_frame(
                640,
                480,
                &shader,
                &front,
                &scene,
                &mut graph,
                &mut bvh,
                &mesh_infos,
            )
            .unwrap();
        assert_eq!(stats.total_objects, 1);
        assert_eq!(stats.visible_objects, 1);
        assert_eq!(stats.culled_objects, 0);
        assert_eq!(stats.draw_calls, 1);
        assert_eq!(stats.visible_triangles, 2);

        // Camera looking away from the quad: it is frustum-culled.
        let back = crate::camera::Camera::look_at(
            640.0,
            480.0,
            glam::Vec3::ZERO,
            glam::Vec3::new(0.0, 0.0, 5.0),
        );
        let stats = surface
            .render_frame(
                640,
                480,
                &shader,
                &back,
                &scene,
                &mut graph,
                &mut bvh,
                &mesh_infos,
            )
            .unwrap();
        assert_eq!(stats.total_objects, 1);
        assert_eq!(stats.visible_objects, 0);
        assert_eq!(stats.culled_objects, 1);
        assert_eq!(stats.draw_calls, 0);
        let _ = AlphaMode::Opaque;
    }

    #[test]
    fn test_metal_command_pipeline_device_queue_headless() {
        // B-035: full pipeline lifecycle (device + command queue) on a
        // headless host, plus real command-buffer commit/completion.
        let mut pipeline = MetalCommandPipeline::new_detached().unwrap();
        assert!(!pipeline.device().as_ptr().is_null());
        assert!(!pipeline.queue().as_ptr().is_null());
        pipeline.submit_empty_frame().unwrap();
        assert_eq!(pipeline.frame_index(), 0);
        pipeline.advance_frame();
        assert_eq!(pipeline.frame_index(), 1);
    }

    #[test]
    fn test_metal_shared_buffer_write_readback() {
        // B-035: shared-storage buffer creation + CPU write + blit copy-back.
        let pipeline = MetalCommandPipeline::new_detached().unwrap();
        pipeline.encode_buffer_copy().unwrap();
        // Zero-length buffers are rejected.
        assert!(pipeline.create_shared_buffer(0).is_err());
    }

    #[test]
    fn test_metal_texture_roundtrip_blit() {
        // B-035: CPU -> MTLTexture (replace) -> MTLBuffer (blit) -> CPU copy
        // exercises the real GPU texture pipeline headlessly.
        let pipeline = MetalCommandPipeline::new_detached().unwrap();
        let (w, h) = (8u32, 4u32);
        let src: Vec<u8> = (0..(w as usize * h as usize * 4))
            .map(|i| (i % 251) as u8)
            .collect();
        let out = pipeline.roundtrip_rgba(w, h, &src).unwrap();
        assert_eq!(out, src);
        // Bad dimensions/data length are rejected.
        assert!(pipeline.roundtrip_rgba(0, 4, &src).is_err());
        assert!(pipeline.roundtrip_rgba(8, 4, &[0u8; 3]).is_err());
    }

    #[test]
    fn test_metal_mesh_slot_buffer_accounting() {
        // B-035: mesh slot upsert/remove tracks vertex/index/instance bytes.
        let mut pipeline = MetalCommandPipeline::new_detached().unwrap();
        let vertices: Vec<crate::common::Vertex8f32> = (0..24)
            .map(|i| crate::common::Vertex8f32 {
                position: [i as f32; 3],
                normal: [0.0, 1.0, 0.0],
                texcoord: [0.0, 0.0],
            })
            .collect();
        let indices: Vec<u32> = (0..36u32).collect();
        let triangles = pipeline.upsert_mesh(0, &vertices, &indices).unwrap();
        assert_eq!(triangles as usize, indices.len() / 3);
        let slot = pipeline.mesh_slot(0).unwrap();
        assert_eq!(slot.vertex_bytes, 24 * std::mem::size_of::<VertexPbr>());
        assert_eq!(slot.index_bytes, 36 * std::mem::size_of::<u32>());
        assert_eq!(slot.index_count, 36);
        assert_eq!(pipeline.instance_count(0), 1);
        pipeline
            .set_instances(0, &[glam::Mat4::IDENTITY; 4])
            .unwrap();
        assert_eq!(pipeline.instance_count(0), 4);
        assert_eq!(pipeline.mesh_slot_count(), 1);
        pipeline.remove_mesh(0);
        assert_eq!(pipeline.mesh_slot_count(), 0);
    }

    #[test]
    fn test_metal_texture_slot_upload_validation() {
        // B-035: texture slot uploads validate the RGBA byte count.
        let mut pipeline = MetalCommandPipeline::new_detached().unwrap();
        let rgba = vec![0u8; 4 * 4 * 4];
        pipeline.upload_texture_slot(0, &rgba, 4, 4).unwrap();
        assert!(pipeline.upload_texture_slot(1, &rgba, 4, 5).is_err());
        pipeline.remove_texture_slot(0);
    }

    #[test]
    fn test_metal_render_pass_descriptor_and_depth_state() {
        // B-035: depth/stencil state + color/depth MSAA render pass
        // descriptor construction (headless; presentation is GUI-verified).
        let mut pipeline = MetalCommandPipeline::new_detached().unwrap();
        let _state = pipeline.depth_stencil_state().unwrap();
        let format = metal_base_pixel_format();
        let color_desc = unsafe {
            objc2_metal::MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                format,
                64,
                64,
                false,
            )
        };
        color_desc.setUsage(objc2_metal::MTLTextureUsage::RenderTarget);
        let color_tex = pipeline
            .device()
            .inner()
            .newTextureWithDescriptor(&color_desc)
            .expect("color texture allocation");
        let descriptor = pipeline
            .build_msaa_render_pass_descriptor(64, 64, 1, &color_tex, None)
            .unwrap();
        let slot0 = unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(0) };
        assert_eq!(slot0.clearColor().alpha, 1.0);
        assert_eq!(slot0.loadAction(), objc2_metal::MTLLoadAction::Clear);
        assert!(pipeline
            .build_msaa_render_pass_descriptor(0, 64, 1, &color_tex, None)
            .is_err());
        // Encode an empty render pass through the command queue.
        pipeline.encode_empty_render_pass(&descriptor).unwrap();
    }

    #[test]
    fn test_metal_real_mesh_draw_commits_headlessly() {
        // B-053: a real triangle mesh rasterizes through the MSL lit pipeline
        // headlessly. A detached surface (no CAMetalLayer) exercises the full
        // render_frame draw path: uniform staging, culling, draw-block upload,
        // and command-buffer commit.
        let mut surface = MetalSurface::from_canvas_handle(MetalCanvasHandle {
            device: std::ptr::null(),
            layer: std::ptr::null_mut(),
            extent: (640, 480),
        })
        .unwrap();
        let shader = crate::shader::Shader::default_vulkan().unwrap();
        let camera = crate::camera::Camera::look_at(
            640.0,
            480.0,
            glam::Vec3::ZERO,
            glam::Vec3::new(0.0, 0.0, -5.0),
        );
        let vertices: Vec<crate::common::Vertex8f32> = [
            ([-1.0, -1.0, -5.0], [0.0, 0.0, 1.0], [0.0, 0.0]),
            ([1.0, -1.0, -5.0], [0.0, 0.0, 1.0], [1.0, 0.0]),
            ([1.0, 1.0, -5.0], [0.0, 0.0, 1.0], [1.0, 1.0]),
            ([-1.0, 1.0, -5.0], [0.0, 0.0, 1.0], [0.0, 1.0]),
        ]
        .iter()
        .map(|(position, normal, texcoord)| crate::common::Vertex8f32 {
            position: *position,
            normal: *normal,
            texcoord: *texcoord,
        })
        .collect();
        let mesh = crate::common::Mesh {
            name: "quad".to_string(),
            vertices,
            indices: vec![0, 1, 2, 0, 2, 3],
            lods: Vec::new(),
            material_index: 0,
            radius: 2.0,
            center: [0.0, 0.0, -5.0],
            matrix: std::cell::RefCell::new(glam::Mat4::IDENTITY),
        };
        let scene = crate::scene::Scene {
            materials: Vec::new(),
            meshes: vec![mesh],
            images: Vec::new(),
        };
        let mut graph = crate::scenegraph::SceneGraph::from_scene(&scene);
        let mut bvh = crate::scenegraph::CullBvh::build(&graph, 16);
        let mesh_infos: Vec<MeshRenderInfo> = Vec::new();

        // Instanced draws: 4 instance transforms exercise the instance_id branch
        // of the MSL vertex shader + the instanceCount draw call.
        surface
            .set_mesh_instances(0, &[glam::Mat4::from_translation(glam::Vec3::X); 4])
            .unwrap();
        let stats = surface
            .render_frame(
                640,
                480,
                &shader,
                &camera,
                &scene,
                &mut graph,
                &mut bvh,
                &mesh_infos,
            )
            .unwrap();
        assert_eq!(stats.total_objects, 1);
        assert_eq!(stats.visible_objects, 1);
        assert_eq!(stats.draw_calls, 1);
        assert_eq!(stats.visible_triangles, 2);
        assert_eq!(surface.pipeline().frame_index(), 1);

        // Non-instanced draws.
        surface.set_mesh_instances(0, &[]).unwrap();
        let stats = surface
            .render_frame(
                640,
                480,
                &shader,
                &camera,
                &scene,
                &mut graph,
                &mut bvh,
                &mesh_infos,
            )
            .unwrap();
        assert_eq!(stats.visible_objects, 1);
        assert_eq!(surface.pipeline().frame_index(), 2);
    }

    #[test]
    fn test_msl_libraries_compile_headlessly() {
        // B-036: the framework MSL compiler accepts every quick3d library
        // headlessly (compile errors surface as Err, never a trap).
        let mut pipeline = MetalCommandPipeline::new_detached().unwrap();
        let count = pipeline.compile_all_msl_libraries().unwrap();
        assert_eq!(count, 6);
        assert_eq!(pipeline.compiled_library_count(), 6);
        // Each library exports its expected entry point(s).
        assert!(pipeline.function("quick3d_lit_vertex").is_some());
        assert!(pipeline.function("quick3d_lit_vertex_skinned").is_some());
        assert!(pipeline.function("quick3d_lit_fragment").is_some());
        assert!(pipeline.function("quick3d_shadow_depth_vertex").is_some());
        assert!(pipeline.function("quick3d_skybox_vertex").is_some());
        assert!(pipeline.function("quick3d_skybox_fragment").is_some());
        assert!(pipeline.function("quick3d_overlay_vertex").is_some());
        assert!(pipeline.function("quick3d_overlay_fragment").is_some());
        assert!(pipeline.function("quick3d_oit_fullscreen_vertex").is_some());
        assert!(pipeline.function("quick3d_oit_resolve_fragment").is_some());
        assert!(pipeline.function("quick3d_bloom_downsample").is_some());
        assert!(pipeline.function("quick3d_ssao_resolve").is_some());
        assert!(pipeline.function("no_such_function_xyz").is_none());
    }

    #[test]
    fn test_msl_compile_error_paths() {
        // B-036: invalid MSL and empty sources produce Err, not a panic.
        let pipeline = MetalCommandPipeline::new_detached().unwrap();
        assert!(pipeline
            .compile_msl_library("bad", "this is not MSL ~~~")
            .is_err());
        assert!(pipeline.compile_msl_library("empty", "   ").is_err());
    }

    #[test]
    fn test_lit_pipeline_state_object_creation() {
        // B-036: a real MTLPipelineState is created from the compiled MSL
        // library (1x and 4x MSAA sample counts).
        let mut pipeline = MetalCommandPipeline::new_detached().unwrap();
        pipeline.compile_all_msl_libraries().unwrap();
        let format = metal_base_pixel_format();
        let state_1x = pipeline.build_lit_pipeline(format, 1).unwrap();
        let state_4x = pipeline.build_lit_pipeline(format, 4).unwrap();
        assert!(!objc2::rc::Retained::as_ptr(&state_1x).is_null());
        assert!(!objc2::rc::Retained::as_ptr(&state_4x).is_null());
        // Without compiled libraries the builder errors instead of trapping.
        let fresh = MetalCommandPipeline::new_detached().unwrap();
        assert!(fresh.build_lit_pipeline(format, 1).is_err());
    }

    #[test]
    fn test_metal_offscreen_render_verifies_vertex_layout_depth_and_texture() {
        use crate::common::Vertex8f32;
        use objc2_metal::{MTLOrigin, MTLSize, MTLTextureDescriptor};

        let (w, h) = (64u32, 64u32);
        let mut pipeline = MetalCommandPipeline::new_detached().unwrap();
        pipeline.compile_all_msl_libraries().unwrap();

        let camera = crate::camera::Camera::look_at(
            w as f32,
            h as f32,
            glam::Vec3::ZERO,
            glam::Vec3::new(0.0, 0.0, -5.0),
        );
        let uniforms = build_metal_frame_uniforms(
            &camera.projection_matrix,
            &camera.modelview_matrix,
            &glam::Mat4::IDENTITY.to_cols_array_2d(),
            glam::Vec3::new(0.0, 10.0, 10.0),
            [0.0, 0.0, 0.0, 1.0],
        );
        pipeline.set_uniform_bytes(bytemuck::bytes_of(&uniforms));

        // Slot 0: near red quad in the upper-center (y in [0.2, 1.4], z = -4.0)
        // — verifies Y-up orientation (top half, not bottom) and depth occlusion.
        let near_verts = vec![
            Vertex8f32 {
                position: [-0.8, 0.2, -4.0],
                normal: [0.0, 0.0, 1.0],
                texcoord: [0.0, 0.0],
            },
            Vertex8f32 {
                position: [0.8, 0.2, -4.0],
                normal: [0.0, 0.0, 1.0],
                texcoord: [1.0, 0.0],
            },
            Vertex8f32 {
                position: [0.8, 1.4, -4.0],
                normal: [0.0, 0.0, 1.0],
                texcoord: [1.0, 1.0],
            },
            Vertex8f32 {
                position: [-0.8, 1.4, -4.0],
                normal: [0.0, 0.0, 1.0],
                texcoord: [0.0, 1.0],
            },
        ];
        pipeline
            .upsert_mesh(0, &near_verts, &[0, 1, 2, 0, 2, 3])
            .unwrap();

        // Slot 1: far green textured quad covering a wider area behind slot 0 (z = -6.0)
        // — drawn AFTER slot 0 so depth test must keep slot 0 red in front.
        let far_verts = vec![
            Vertex8f32 {
                position: [-1.5, -1.5, -6.0],
                normal: [0.0, 0.0, 1.0],
                texcoord: [0.0, 0.0],
            },
            Vertex8f32 {
                position: [1.5, -1.5, -6.0],
                normal: [0.0, 0.0, 1.0],
                texcoord: [1.0, 0.0],
            },
            Vertex8f32 {
                position: [1.5, 1.5, -6.0],
                normal: [0.0, 0.0, 1.0],
                texcoord: [1.0, 1.0],
            },
            Vertex8f32 {
                position: [-1.5, 1.5, -6.0],
                normal: [0.0, 0.0, 1.0],
                texcoord: [0.0, 1.0],
            },
        ];
        pipeline
            .upsert_mesh(1, &far_verts, &[0, 1, 2, 0, 2, 3])
            .unwrap();
        // Solid bright green 2x2 texture at slot 1
        let green_tex: Vec<u8> = [0u8, 255, 0, 255].repeat(4);
        pipeline.upload_texture_slot(1, &green_tex, 2, 2).unwrap();

        let color_desc = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                metal_base_pixel_format(),
                w as NSUInteger,
                h as NSUInteger,
                false,
            )
        };
        color_desc.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
        color_desc.setStorageMode(MTLStorageMode::Shared);
        let color_tex = pipeline
            .device()
            .inner()
            .newTextureWithDescriptor(&color_desc)
            .unwrap();
        let depth_tex = pipeline.ensure_depth_attachment_for_extent(w, h).unwrap();

        let rpd = MTLRenderPassDescriptor::renderPassDescriptor();
        let color_att = objc2_metal::MTLRenderPassColorAttachmentDescriptor::new();
        color_att.setTexture(Some(&color_tex));
        color_att.setLoadAction(objc2_metal::MTLLoadAction::Clear);
        color_att.setStoreAction(objc2_metal::MTLStoreAction::Store);
        color_att.setClearColor(objc2_metal::MTLClearColor {
            red: 0.0,
            green: 0.0,
            blue: 1.0,
            alpha: 1.0,
        });
        unsafe {
            rpd.colorAttachments()
                .setObject_atIndexedSubscript(Some(&color_att), 0);
        }
        let depth_att = rpd.depthAttachment();
        depth_att.setTexture(Some(&depth_tex));
        depth_att.setLoadAction(objc2_metal::MTLLoadAction::Clear);
        depth_att.setStoreAction(objc2_metal::MTLStoreAction::DontCare);
        depth_att.setClearDepth(1.0);

        let identity_cols =
            crate::renderer::compute_normal_matrix_cols_public(glam::Mat4::IDENTITY);
        let draws = vec![
            MetalFrameDraw::new(
                0,
                6,
                1,
                0,
                glam::Mat4::IDENTITY,
                identity_cols,
                [1.0, 0.0, 0.0, 0.0],
            ),
            MetalFrameDraw::new(
                1,
                6,
                1,
                1,
                glam::Mat4::IDENTITY,
                identity_cols,
                [1.0, 1.0, 1.0, 1.0],
            ),
        ];

        let cmd = pipeline.queue().inner().commandBuffer().unwrap();
        pipeline
            .encode_lit_pass_into_buffer(&cmd, &rpd, &draws)
            .unwrap();
        let readback = pipeline.create_shared_buffer((w * h * 4) as usize).unwrap();
        unsafe {
            let blit = cmd.blitCommandEncoder().unwrap();
            blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
                &color_tex,
                0,
                0,
                MTLOrigin { x: 0, y: 0, z: 0 },
                MTLSize { width: w as NSUInteger, height: h as NSUInteger, depth: 1 },
                &readback,
                0,
                (w * 4) as NSUInteger,
                (w * h * 4) as NSUInteger,
            );
            blit.endEncoding();
        }
        cmd.commit();
        cmd.waitUntilCompleted();
        assert_eq!(cmd.status(), objc2_metal::MTLCommandBufferStatus::Completed);

        let pixels = unsafe {
            std::slice::from_raw_parts(
                readback.contents().as_ptr().cast::<u8>(),
                (w * h * 4) as usize,
            )
        };
        let px = |x: u32, y: u32| -> [u8; 4] {
            let i = ((y * w + x) * 4) as usize;
            // BGRA8Unorm_sRGB -> [B, G, R, A]
            [pixels[i + 2], pixels[i + 1], pixels[i], pixels[i + 3]]
        };

        // Corner (0, 0) stays pure blue clear color (no exploded vertices).
        assert_eq!(px(0, 0), [0, 0, 255, 255], "corner should stay clear color");
        // Upper-center (32, 20) hits near red quad in front of far green quad (Y-up + depth test).
        // sRGB encoding lifts the tiny ~0.012 Fresnel specular floor from ~3 to ~28 in non-red channels.
        let upper = px(32, 20);
        assert!(
            upper[0] > 100 && upper[1] < 50 && upper[2] < 50,
            "expected red near quad at upper center, got {upper:?}"
        );
        // Lower-center (32, 44) hits far green textured quad (not occluded by upper red quad).
        let lower = px(32, 44);
        assert!(
            lower[1] > 100 && lower[0] < 50 && lower[2] < 50,
            "expected green textured quad at lower center, got {lower:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// B-035: Metal resource & command pipeline.
// ---------------------------------------------------------------------------

use objc2::{rc::Retained, runtime::ProtocolObject};
type NSUInteger = objc2::ffi::NSUInteger;
use objc2_metal::{
    MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue,
    MTLDepthStencilState, MTLDevice, MTLLibrary, MTLRenderCommandEncoder, MTLRenderPassDescriptor,
    MTLTexture,
};
use objc2_quartz_core::CAMetalDrawable;

use objc2_metal::{MTLStorageMode, MTLTextureUsage};
use std::collections::{HashMap, VecDeque};

/// Best-effort description of an `NSError` for error reporting.
#[cfg(target_os = "macos")]
fn ns_error_description(err: &objc2_foundation::NSError) -> String {
    err.localizedDescription().to_string()
}

/// Pixel format shared by quick3d Metal drawable/render-target attachments (8-bit BGRA, sRGB).
#[cfg(target_os = "macos")]
#[must_use]
pub fn metal_base_pixel_format() -> objc2_metal::MTLPixelFormat {
    objc2_metal::MTLPixelFormat::BGRA8Unorm_sRGB
}

/// Select the highest supported MSAA sample count on this Metal device (4x -> 2x -> 1x).
#[cfg(target_os = "macos")]
fn choose_metal_msaa_samples(device: &ProtocolObject<dyn MTLDevice>) -> u64 {
    if device.supportsTextureSampleCount(4) {
        4
    } else if device.supportsTextureSampleCount(2) {
        2
    } else {
        1
    }
}

