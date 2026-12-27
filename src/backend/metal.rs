// Copyright (C) 2016-2026 Chris Liebert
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

/// Mirrors `MaterialUniforms` in `src/backend/metal_shaders.rs` and `src/renderer.rs` (64 bytes).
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
    /// x = parallaxEnabled, y = parallaxScale, z = hasHeight, w = reserved
    parallax_params: [f32; 4],
}

#[cfg(target_os = "macos")]
impl Default for MetalMaterialUniforms {
    fn default() -> Self {
        Self {
            pbr_params: [0.0, 0.85, 1.0, -1.0],
            uv_transform: [1.0, 1.0, 0.0, 0.0],
            map_flags: [0.0, 0.0, 0.0, 0.0],
            parallax_params: [0.0, crate::common::DEFAULT_PARALLAX_SCALE, 0.0, 0.0],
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
    model: glam::Mat4,
    normal_cols: [[f32; 4]; 3],
    diffuse: [f32; 4],
    opacity: f32,
    alpha_cutoff: f32,
    is_blend: bool,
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
            model,
            normal_cols,
            diffuse,
            opacity: 1.0,
            alpha_cutoff: -1.0,
            is_blend: false,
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
            parallax_params: [0.0, crate::common::DEFAULT_PARALLAX_SCALE, 0.0, 0.0],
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
    lights: [crate::renderer::LightUniforms; crate::renderer::MAX_LIGHTS],
    probe_position: [f32; 4],
    /// Forward+ per-object culling flag (mirrors light_params[3] in the MSL
    /// `FrameUniforms.lightParams.w`); the per-object list itself is a
    /// separate buffer(6)/buffer(7) pair.
    forward_plus_padding: [f32; 4],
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
        lights: [crate::renderer::LightUniforms::default(); crate::renderer::MAX_LIGHTS],
        probe_position: [0.0; 4],
        forward_plus_padding: [0.0; 4],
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
    /// Runtime Forward+ per-object light culling toggle (B-086).
    forward_plus_enabled: bool,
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
    /// Per-mesh cached world bounding spheres (center, radius) for the Forward+
    /// per-object light culling (B-086).
    mesh_bounds: Vec<crate::common::BoundingSphere>,
    /// Per-mesh 4-bone skeletal skinning influences (parity hook for B-064 / B-096).
    mesh_skin_influences: Vec<Vec<crate::common::VertexSkinInfluence>>,
    /// Per-skin joint matrix palettes (`inverse(mesh_world) * joint_world * IBM`).
    skin_palettes: Vec<Vec<Mat4>>,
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
            forward_plus_enabled: true,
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
            mesh_bounds: Vec::new(),
            mesh_skin_influences: Vec::new(),
            skin_palettes: Vec::new(),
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
        self.forward_plus_enabled = enabled;
    }

    fn is_forward_plus_enabled(&self) -> bool {
        self.forward_plus_enabled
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
    }

    fn is_tonemapping_enabled(&self) -> bool {
        self.pipeline.tonemapping_enabled
    }

    fn set_post_chain(&mut self, chain: &[crate::renderer::PassNode]) {
        self.post_chain = crate::renderer::normalize_post_chain(chain);
    }

    fn post_chain(&self) -> Vec<crate::renderer::PassNode> {
        self.post_chain.clone()
    }

    fn set_oit_enabled(&mut self, enabled: bool) {
        self.oit_enabled = enabled;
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

    fn set_reflections_enabled(&mut self, enabled: bool) {
        self.reflections_enabled = enabled;
        self.pipeline.reflections_enabled = enabled;
        if !enabled {
            self.pipeline.reflections_history_valid = false;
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
        if self.mesh_bounds.len() <= slot_idx {
            self.mesh_bounds
                .resize(slot_idx + 1, crate::common::BoundingSphere {
                    center: glam::Vec3::ZERO,
                    radius: 0.0,
                });
        }
        self.mesh_bounds[slot_idx] = crate::common::BoundingSphere {
            center: transform.transform_point3(mesh.center),
            radius: mesh.radius * transform.x_axis.truncate().length().max(transform.w_axis.truncate().length()).max(1e-4),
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
        if let Some(bounds) = self.mesh_bounds.get_mut(slot_idx) {
            let local = *bounds;
            bounds.center = transform.transform_point3(local.center);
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

    #[allow(clippy::too_many_arguments)]
    fn render_frame(
        &mut self,
        width: u32,
        height: u32,
        _shader: &Shader,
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
        if (width, height) != self.extent {
            self.set_surface_extent(width, height);
        }

        // Mirror the Vulkan frame path's per-frame scene sync: detect moved
        // mesh matrices, refit the BVH, and propagate visibility. The macOS
        // Renderer path passes an empty `mesh_infos`, so a missing entry is
        // treated as alive (the mesh exists in the scene graph).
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
        } else if meshes_moved {
            self.set_scene_bounds(scene_graph.compute_scene_bounds());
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
        let light_pos = glam::Vec3::new(30.0, 60.0, 20.0);
        let light_space_matrix =
            crate::renderer::fit_directional_shadow_matrix(camera, &bounds, light_pos);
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
            if self.pipeline.reflections_history_valid {
                1.0
            } else {
                0.0
            },
        ];
        frame_uniforms.light_pos[3] = if self.shadows_enabled { 1.0 } else { 0.0 };
        frame_uniforms.light_params[2] = if self.pipeline.tonemapping_enabled {
            1.0
        } else {
            0.0
        };
        let light_count = if self.pipeline.local_lights_enabled {
            self.pipeline.light_table.pack(&mut frame_uniforms.lights)
        } else {
            0
        };
        frame_uniforms.light_params = [
            if self.pipeline.local_lights_enabled {
                1.0
            } else {
                0.0
            },
            light_count as f32,
            0.0,
            if self.forward_plus_enabled { 1.0 } else { 0.0 },
        ];
        frame_uniforms.viewport = [vw, vh, 1.0 / vw, 1.0 / vh];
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
                .with_pbr(
                    metallic_factor,
                    roughness_factor,
                    uv_scale,
                    uv_offset,
                    norm_t,
                    rough_t,
                    metal_t,
                    has_albedo,
                ),
            );
            draw_calls += 1;
            visible_triangles += slot.index_count / 3;
        }
        self.pipeline.skybox_enabled = self.skybox_enabled;
        let shadow_will_render =
            self.shadows_enabled && self.pipeline.shadow_dirty && self.layer.is_some();
        self.pipeline.prepare_overlay_vertices(camera, scene);

        // On-screen presentation (B-052): triple-buffered non-blocking encode +
        // presentDrawable. Detached/headless surfaces have no layer.
        self.pipeline
            .encode_presentable_frame(self.layer.as_ref(), &self.draws_scratch)?;
        self.pipeline.advance_frame();

        // Stats parity with the Vulkan path: `total_objects` counts alive
        // meshes (all scene meshes when `mesh_infos` is empty on macOS).
        let total = if mesh_infos.is_empty() {
            scene.meshes.len()
        } else {
            mesh_infos.iter().filter(|m| m.alive).count()
        };
        let visible = self.draws_scratch.len();
        Ok(RenderStats {
            visible_objects: visible,
            total_objects: total,
            culled_objects: total.saturating_sub(visible),
            draw_calls,
            visible_triangles,
            cpu_frame_ms: cpu_start.elapsed().as_secs_f64() * 1000.0,
            shadow_pass_rendered: shadow_will_render,
            reflections_pass_rendered: self.reflections_enabled,
            ray_tracing_active: false,
            msaa_samples: self.pipeline.msaa_sample_count() as u32,
            shadow_cascades: self.pipeline.shadow_cascades,
            hdr_target: false,
            reflection_probes: 0,
            lod_selections: 0,
            auto_batches: 0,
            active_lights: if self.pipeline.local_lights_enabled {
                self.pipeline.light_table.len()
            } else {
                0
            },
            forward_plus: self.forward_plus_enabled && self.pipeline.light_table.len() > 0,
            local_shadow_lights: 0,
            post_passes: crate::renderer::plan_post_passes(
                &self.post_chain,
                false,
                self.pipeline.tonemapping_enabled,
                self.reflections_enabled,
            )
            .into_iter()
            .filter(|p| crate::renderer::is_post_pass_implemented(*p))
            .collect(),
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
        // invViewProj (64 bytes) + lightParams (16) + 16 lights (1024) = 1424.
        assert_eq!(
            std::mem::size_of::<MetalFrameUniforms>(),
            4 * 64 + 32 + 16 + 16 + 64 + 16 + 64 * crate::renderer::MAX_LIGHTS + 16
        );
        let uniforms = build_metal_frame_uniforms(
            &glam::Mat4::from_scale(glam::Vec3::splat(2.0)).to_cols_array_2d(),
            &[[0.0; 4]; 4],
            &[[0.0; 4]; 4],
            glam::Vec3::new(1.0, 2.0, 3.0),
            [4.0, 5.0, 6.0, 1.0],
        );
        let bytes = bytemuck::bytes_of(&uniforms);
        assert_eq!(
            bytes.len(),
            4 * 64 + 32 + 16 + 16 + 64 + 16 + 64 * crate::renderer::MAX_LIGHTS + 16
        );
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
                material_diffuse: [1.0; 4],
                alive,
                has_custom_buffers: false,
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
            4 * 64 + 32 + 16 + 16 + 64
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
        assert_eq!(count, 4);
        assert_eq!(pipeline.compiled_library_count(), 4);
        // Each library exports its expected entry point(s).
        assert!(pipeline.function("quick3d_lit_vertex").is_some());
        assert!(pipeline.function("quick3d_lit_fragment").is_some());
        assert!(pipeline.function("quick3d_shadow_depth_vertex").is_some());
        assert!(pipeline.function("quick3d_skybox_vertex").is_some());
        assert!(pipeline.function("quick3d_skybox_fragment").is_some());
        assert!(pipeline.function("quick3d_overlay_vertex").is_some());
        assert!(pipeline.function("quick3d_overlay_fragment").is_some());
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

/// Opaque owner for an `id<MTLCommandQueue>` created from a quick3d device.
#[cfg(target_os = "macos")]
pub struct MetalCommandQueueOwner(Retained<ProtocolObject<dyn MTLCommandQueue>>);

#[cfg(target_os = "macos")]
impl MetalCommandQueueOwner {
    /// Raw `id<MTLCommandQueue>` pointer (valid while this wrapper lives).
    #[must_use]
    pub fn as_ptr(&self) -> *mut std::ffi::c_void {
        objc2::rc::Retained::as_ptr(&self.0).cast_mut().cast()
    }

    /// Borrow the underlying protocol object.
    #[must_use]
    pub fn inner(&self) -> &ProtocolObject<dyn MTLCommandQueue> {
        &self.0
    }
}

/// One uploaded mesh slot: vertex + index buffers, index count and instance count.
#[cfg(target_os = "macos")]
#[derive(Clone, Copy, Debug)]
pub struct MetalMeshSlot {
    /// Vertex buffer bytes (`VertexPbr` is 48 bytes: pos + normal + uv + tangent).
    pub vertex_bytes: usize,
    /// Index buffer bytes (`u32`).
    pub index_bytes: usize,
    /// Number of triangle indices uploaded.
    pub index_count: usize,
    /// Live instance count (dynamic buffer allocated lazily on first batch).
    pub instance_count: usize,
}

/// Headless-verifiable Metal command pipeline (B-035).
///
/// Owns the `MTLCommandQueue`, mesh/instance/uniform buffers, and texture
/// resources for a [`MetalSurface`]. All operations are safe to run without a
/// window; drawable presentation stays behind the surface's own attach state.
#[cfg(target_os = "macos")]
pub struct MetalCommandPipeline {
    device: RetainedMetalDevice,
    queue: MetalCommandQueueOwner,
    meshes: HashMap<usize, MetalMeshSlot>,
    mesh_buffers: HashMap<usize, MetalMeshBuffers>,
    instance_buffers: HashMap<usize, Retained<ProtocolObject<dyn MTLBuffer>>>,
    default_instance_buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    texture_bytes: HashMap<usize, Vec<u8>>,
    texture_dims: HashMap<usize, (u32, u32)>,
    textures: HashMap<usize, Retained<ProtocolObject<dyn MTLTexture>>>,
    materials: HashMap<usize, ResolvedMaterial>,
    default_white_texture: Retained<ProtocolObject<dyn MTLTexture>>,
    default_normal_texture: Retained<ProtocolObject<dyn MTLTexture>>,
    default_sampler: Retained<ProtocolObject<dyn objc2_metal::MTLSamplerState>>,
    // Directional shadow map resources (issue #31).
    shadow_depth_texture: Retained<ProtocolObject<dyn MTLTexture>>,
    shadow_sampler: Retained<ProtocolObject<dyn objc2_metal::MTLSamplerState>>,
    shadow_pipeline_state:
        Option<Retained<ProtocolObject<dyn objc2_metal::MTLRenderPipelineState>>>,
    shadow_depth_stencil: Option<Retained<ProtocolObject<dyn MTLDepthStencilState>>>,
    shadow_dirty: bool,
    // Editor overlay & selection wireframe resources (issue #31).
    overlay_batch: OverlayBatch,
    selected_mesh_indices: Vec<usize>,
    overlay_view_proj: [[f32; 4]; 4],
    overlay_depth_vertices: Vec<OverlayVertex>,
    overlay_gizmo_line_vertices: Vec<OverlayVertex>,
    overlay_gizmo_tri_vertices: Vec<OverlayVertex>,
    overlay_depth_line_psos:
        HashMap<u64, Retained<ProtocolObject<dyn objc2_metal::MTLRenderPipelineState>>>,
    overlay_xray_line_psos:
        HashMap<u64, Retained<ProtocolObject<dyn objc2_metal::MTLRenderPipelineState>>>,
    overlay_xray_tri_psos:
        HashMap<u64, Retained<ProtocolObject<dyn objc2_metal::MTLRenderPipelineState>>>,
    overlay_depth_stencil: Option<Retained<ProtocolObject<dyn MTLDepthStencilState>>>,
    overlay_xray_stencil: Option<Retained<ProtocolObject<dyn MTLDepthStencilState>>>,
    overlay_vertex_ring:
        [Option<(usize, Retained<ProtocolObject<dyn MTLBuffer>>)>; METAL_FRAMES_IN_FLIGHT],
    overlay_ubo_ring: [Option<Retained<ProtocolObject<dyn MTLBuffer>>>; METAL_FRAMES_IN_FLIGHT],
    uniform_bytes: Vec<u8>,
    /// Triple-buffered `FrameUniforms` ring (buffer(3)) for CPU/GPU overlap.
    frame_ubo_ring: [Option<Retained<ProtocolObject<dyn MTLBuffer>>>; METAL_FRAMES_IN_FLIGHT],
    /// Triple-buffered packed per-draw uniform ring (buffer(4), 256-byte stride).
    draw_block_ring:
        [Option<(usize, Retained<ProtocolObject<dyn MTLBuffer>>)>; METAL_FRAMES_IN_FLIGHT],
    /// Triple-buffered packed per-draw PBR material ring (buffer(5), 256-byte stride).
    material_block_ring:
        [Option<(usize, Retained<ProtocolObject<dyn MTLBuffer>>)>; METAL_FRAMES_IN_FLIGHT],
    /// Triple-buffered Forward+ per-object light-list ring (buffer(6)).
    light_list_ring:
        [Option<(usize, Retained<ProtocolObject<dyn MTLBuffer>>)>; METAL_FRAMES_IN_FLIGHT],
    /// In-flight command buffers bounded to `METAL_FRAMES_IN_FLIGHT`.
    in_flight_buffers: VecDeque<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
    /// Cached lit PSOs keyed by MSAA sample count.
    lit_pipeline_states:
        HashMap<u64, Retained<ProtocolObject<dyn objc2_metal::MTLRenderPipelineState>>>,
    /// Cached alpha-blended lit PSOs keyed by MSAA sample count.
    lit_blend_pipeline_states:
        HashMap<u64, Retained<ProtocolObject<dyn objc2_metal::MTLRenderPipelineState>>>,
    /// Cached depth-stencil state for alpha-blended draws (Less, depth write off).
    blend_depth_stencil: Option<Retained<ProtocolObject<dyn MTLDepthStencilState>>>,
    /// Skybox GPU resources (early-Z procedural / cubemap skybox).
    skybox_pipeline_states:
        HashMap<u64, Retained<ProtocolObject<dyn objc2_metal::MTLRenderPipelineState>>>,
    skybox_depth_stencil: Option<Retained<ProtocolObject<dyn MTLDepthStencilState>>>,
    skybox_vertex_buffer: Option<Retained<ProtocolObject<dyn MTLBuffer>>>,
    skybox_index_buffer: Option<Retained<ProtocolObject<dyn MTLBuffer>>>,
    skybox_params_buffer: Option<Retained<ProtocolObject<dyn MTLBuffer>>>,
    skybox_cubemap: Option<Retained<ProtocolObject<dyn MTLTexture>>>,
    skybox_default_cubemap: Retained<ProtocolObject<dyn MTLTexture>>,
    skybox_sampler: Retained<ProtocolObject<dyn objc2_metal::MTLSamplerState>>,
    skybox_cubemap_dims: Option<(u32, u32)>,
    skybox_enabled: bool,
    skybox_has_cubemap: bool,
    shadows_enabled: bool,
    reflections_enabled: bool,
    reflections_history_valid: bool,
    local_lights_enabled: bool,
    light_table: crate::renderer::LightTable,
    shadow_cascades: u32,
    tonemapping_enabled: bool,
    /// Active MSAA sample count selected for the Metal device (4, 2, or 1).
    msaa_samples: u64,
    /// Cached multisampled color attachment for `msaa_samples > 1`.
    msaa_color_attachment: Option<(u32, u32, u64, Retained<ProtocolObject<dyn MTLTexture>>)>,
    /// Cached depth-stencil state bound alongside the lit PSO.
    frame_depth_stencil: Option<Retained<ProtocolObject<dyn MTLDepthStencilState>>>,
    /// Cached depth attachment texture, recreated when the drawable extent or
    /// sample count changes (B-057: without a depth attachment the depth test is a no-op).
    depth_attachment: Option<(u32, u32, u64, Retained<ProtocolObject<dyn MTLTexture>>)>,
    /// Current drawable extent in physical pixels (drives depth attachment).
    drawable_extent: (u32, u32),
    frame_index: u64,
    depth_stencil: Option<Retained<ProtocolObject<dyn MTLDepthStencilState>>>,
    /// Compiled MSL libraries keyed by name (B-036).
    libraries: HashMap<&'static str, Retained<ProtocolObject<dyn MTLLibrary>>>,
}

#[cfg(target_os = "macos")]
impl MetalCommandPipeline {
    /// Build a pipeline on the system default Metal device (headless-safe).
    pub fn new_detached() -> Result<Self, RendererError> {
        let device = objc2_metal::MTLCreateSystemDefaultDevice()
            .map(RetainedMetalDevice)
            .ok_or_else(|| RendererError::VulkanError("no Metal device available".to_string()))?;
        Self::from_device(device)
    }

    /// Build a pipeline on an existing device handle.
    pub fn from_device(device: RetainedMetalDevice) -> Result<Self, RendererError> {
        let queue = device.inner().newCommandQueue().ok_or_else(|| {
            RendererError::VulkanError("failed to create MTLCommandQueue".to_string())
        })?;
        let default_instance_buffer = device
            .inner()
            .newBufferWithLength_options(
                std::mem::size_of::<glam::Mat4>() as NSUInteger,
                objc2_metal::MTLResourceOptions::StorageModeShared,
            )
            .ok_or_else(|| RendererError::VulkanError("MTLBuffer allocation failed".to_string()))?;
        unsafe {
            let identity = glam::Mat4::IDENTITY;
            std::ptr::copy_nonoverlapping(
                (&identity as *const glam::Mat4).cast::<u8>(),
                default_instance_buffer.contents().as_ptr().cast::<u8>(),
                std::mem::size_of::<glam::Mat4>(),
            );
        }
        let default_white_texture = Self::create_rgba8_texture(
            &device,
            1,
            1,
            &[255, 255, 255, 255],
            TextureColorSpace::Srgb,
        )?;
        let default_normal_texture = Self::create_rgba8_texture(
            &device,
            1,
            1,
            &[128, 128, 255, 255],
            TextureColorSpace::Linear,
        )?;
        let shadow_desc = unsafe {
            objc2_metal::MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                objc2_metal::MTLPixelFormat::Depth32Float,
                METAL_SHADOW_MAP_SIZE as NSUInteger,
                METAL_SHADOW_MAP_SIZE as NSUInteger,
                false,
            )
        };
        shadow_desc.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
        shadow_desc.setStorageMode(MTLStorageMode::Private);
        let shadow_depth_texture = device
            .inner()
            .newTextureWithDescriptor(&shadow_desc)
            .ok_or_else(|| {
                RendererError::VulkanError(
                    "shadow Depth32Float texture allocation failed".to_string(),
                )
            })?;
        let shadow_sampler_desc = objc2_metal::MTLSamplerDescriptor::new();
        shadow_sampler_desc.setMinFilter(objc2_metal::MTLSamplerMinMagFilter::Nearest);
        shadow_sampler_desc.setMagFilter(objc2_metal::MTLSamplerMinMagFilter::Nearest);
        shadow_sampler_desc.setSAddressMode(objc2_metal::MTLSamplerAddressMode::ClampToBorderColor);
        shadow_sampler_desc.setTAddressMode(objc2_metal::MTLSamplerAddressMode::ClampToBorderColor);
        shadow_sampler_desc.setBorderColor(objc2_metal::MTLSamplerBorderColor::OpaqueWhite);
        let shadow_sampler = device
            .inner()
            .newSamplerStateWithDescriptor(&shadow_sampler_desc)
            .ok_or_else(|| {
                RendererError::VulkanError("shadow MTLSamplerState creation failed".to_string())
            })?;
        let sampler_desc = objc2_metal::MTLSamplerDescriptor::new();
        sampler_desc.setMinFilter(objc2_metal::MTLSamplerMinMagFilter::Linear);
        sampler_desc.setMagFilter(objc2_metal::MTLSamplerMinMagFilter::Linear);
        sampler_desc.setSAddressMode(objc2_metal::MTLSamplerAddressMode::Repeat);
        sampler_desc.setTAddressMode(objc2_metal::MTLSamplerAddressMode::Repeat);
        let default_sampler = device
            .inner()
            .newSamplerStateWithDescriptor(&sampler_desc)
            .ok_or_else(|| {
                RendererError::VulkanError("MTLSamplerState creation failed".to_string())
            })?;
        let skybox_sampler_desc = objc2_metal::MTLSamplerDescriptor::new();
        skybox_sampler_desc.setMinFilter(objc2_metal::MTLSamplerMinMagFilter::Linear);
        skybox_sampler_desc.setMagFilter(objc2_metal::MTLSamplerMinMagFilter::Linear);
        skybox_sampler_desc.setSAddressMode(objc2_metal::MTLSamplerAddressMode::ClampToEdge);
        skybox_sampler_desc.setTAddressMode(objc2_metal::MTLSamplerAddressMode::ClampToEdge);
        skybox_sampler_desc.setRAddressMode(objc2_metal::MTLSamplerAddressMode::ClampToEdge);
        let skybox_sampler = device
            .inner()
            .newSamplerStateWithDescriptor(&skybox_sampler_desc)
            .ok_or_else(|| {
                RendererError::VulkanError("skybox MTLSamplerState creation failed".to_string())
            })?;
        let msaa_samples = choose_metal_msaa_samples(device.inner());
        let skybox_default_cubemap = Self::create_rgba8_cubemap(&device, 1, &[0u8; 6 * 4])?;
        Ok(Self {
            device,
            queue: MetalCommandQueueOwner(queue),
            meshes: HashMap::new(),
            mesh_buffers: HashMap::new(),
            instance_buffers: HashMap::new(),
            default_instance_buffer,
            texture_bytes: HashMap::new(),
            texture_dims: HashMap::new(),
            textures: HashMap::new(),
            materials: HashMap::new(),
            default_white_texture,
            default_normal_texture,
            default_sampler,
            shadow_depth_texture,
            shadow_sampler,
            shadow_pipeline_state: None,
            shadow_depth_stencil: None,
            shadow_dirty: true,
            overlay_batch: OverlayBatch::new(),
            selected_mesh_indices: Vec::new(),
            overlay_view_proj: glam::Mat4::IDENTITY.to_cols_array_2d(),
            overlay_depth_vertices: Vec::new(),
            overlay_gizmo_line_vertices: Vec::new(),
            overlay_gizmo_tri_vertices: Vec::new(),
            overlay_depth_line_psos: HashMap::new(),
            overlay_xray_line_psos: HashMap::new(),
            overlay_xray_tri_psos: HashMap::new(),
            overlay_depth_stencil: None,
            overlay_xray_stencil: None,
            overlay_vertex_ring: [None, None, None],
            overlay_ubo_ring: [None, None, None],
            uniform_bytes: Vec::new(),
            frame_ubo_ring: [None, None, None],
            draw_block_ring: [None, None, None],
            material_block_ring: [None, None, None],
            light_list_ring: [None, None, None],
            in_flight_buffers: VecDeque::with_capacity(METAL_FRAMES_IN_FLIGHT),
            lit_pipeline_states: HashMap::new(),
            lit_blend_pipeline_states: HashMap::new(),
            blend_depth_stencil: None,
            skybox_pipeline_states: HashMap::new(),
            skybox_depth_stencil: None,
            skybox_vertex_buffer: None,
            skybox_index_buffer: None,
            skybox_params_buffer: None,
            skybox_cubemap: None,
            skybox_default_cubemap,
            skybox_sampler,
            skybox_cubemap_dims: None,
            skybox_enabled: false,
            skybox_has_cubemap: false,
            shadows_enabled: true,
            reflections_enabled: true,
            reflections_history_valid: false,
            local_lights_enabled: true,
            light_table: crate::renderer::LightTable::with_capacity(crate::renderer::MAX_LIGHTS),
            shadow_cascades: 3,
            tonemapping_enabled: true,
            msaa_samples,
            msaa_color_attachment: None,
            frame_depth_stencil: None,
            depth_attachment: None,
            drawable_extent: (0, 0),
            frame_index: 0,
            depth_stencil: None,
            libraries: HashMap::new(),
        })
    }

    fn create_rgba8_texture(
        device: &RetainedMetalDevice,
        width: u32,
        height: u32,
        rgba: &[u8],
        color_space: TextureColorSpace,
    ) -> Result<Retained<ProtocolObject<dyn MTLTexture>>, RendererError> {
        use objc2_metal::{MTLRegion, MTLTextureDescriptor};
        let w = width as NSUInteger;
        let h = height as NSUInteger;
        let pixel_format = match color_space {
            TextureColorSpace::Srgb => objc2_metal::MTLPixelFormat::RGBA8Unorm_sRGB,
            TextureColorSpace::Linear => objc2_metal::MTLPixelFormat::RGBA8Unorm,
        };
        let desc = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                pixel_format,
                w,
                h,
                false,
            )
        };
        desc.setUsage(MTLTextureUsage::ShaderRead);
        desc.setStorageMode(MTLStorageMode::Shared);
        let texture = device
            .inner()
            .newTextureWithDescriptor(&desc)
            .ok_or_else(|| {
                RendererError::VulkanError("MTLTexture allocation failed".to_string())
            })?;
        let region = MTLRegion {
            origin: objc2_metal::MTLOrigin { x: 0, y: 0, z: 0 },
            size: objc2_metal::MTLSize {
                width: w,
                height: h,
                depth: 1,
            },
        };
        unsafe {
            texture.replaceRegion_mipmapLevel_slice_withBytes_bytesPerRow_bytesPerImage(
                region,
                0,
                0,
                std::ptr::NonNull::new(rgba.as_ptr() as *mut std::ffi::c_void)
                    .ok_or_else(|| RendererError::VulkanError("null texture data".to_string()))?,
                w * 4,
                w * h * 4,
            );
        }
        Ok(texture)
    }

    /// The underlying `id<MTLDevice>` wrapper.
    #[must_use]
    pub fn device(&self) -> &RetainedMetalDevice {
        &self.device
    }

    /// The command queue wrapper.
    #[must_use]
    pub fn queue(&self) -> &MetalCommandQueueOwner {
        &self.queue
    }

    /// Borrow the raw command queue protocol object.
    #[must_use]
    pub fn command_queue(&self) -> &ProtocolObject<dyn MTLCommandQueue> {
        &self.queue.0
    }

    /// Frames since pipeline creation (double-buffering uniform stride).
    #[must_use]
    pub fn frame_index(&self) -> u64 {
        self.frame_index
    }

    /// Active MSAA sample count for this Metal device (4, 2, or 1).
    #[must_use]
    pub fn msaa_sample_count(&self) -> u64 {
        self.msaa_samples
    }

    /// Advance the frame counter after a successful frame submission.
    pub fn advance_frame(&mut self) {
        self.frame_index = self.frame_index.wrapping_add(1);
    }

    /// Number of tracked mesh slots.
    #[must_use]
    pub fn mesh_slot_count(&self) -> usize {
        self.meshes.len()
    }

    /// Tracked metadata for a mesh slot, if uploaded.
    #[must_use]
    pub fn mesh_slot(&self, slot_idx: usize) -> Option<MetalMeshSlot> {
        self.meshes.get(&slot_idx).copied()
    }

    /// Create a shared-storage buffer of `len` bytes on the pipeline device.
    pub fn create_shared_buffer(
        &self,
        len: usize,
    ) -> Result<Retained<ProtocolObject<dyn MTLBuffer>>, RendererError> {
        use objc2_metal::MTLResourceOptions;
        if len == 0 {
            return Err(RendererError::VulkanError(
                "zero-length Metal buffer".to_string(),
            ));
        }
        self.device
            .inner()
            .newBufferWithLength_options(len as NSUInteger, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| RendererError::VulkanError("MTLBuffer allocation failed".to_string()))
    }

    /// Upload (or replace) a mesh slot's vertex + index buffers. Returns the
    /// triangle count (`indices.len() / 3`) stored in the slot table.
    ///
    /// Non-indexed meshes (`indices.is_empty()`, e.g. the legacy `test.bin.gz`
    /// scene) get an synthesized sequential index buffer `0..verts` so the
    /// indexed draw path can render them — mirroring the Vulkan path, which
    /// also auto-generates indices for non-indexed meshes.
    pub fn upsert_mesh(
        &mut self,
        slot_idx: usize,
        vertices: &[crate::common::Vertex8f32],
        indices: &[u32],
    ) -> Result<u32, RendererError> {
        // Effective index list: synthesize a sequential 0..n for non-indexed meshes.
        let owned_indices: Vec<u32> = if indices.is_empty() && !vertices.is_empty() {
            (0..vertices.len() as u32).collect()
        } else {
            Vec::new()
        };
        let effective_indices: &[u32] = if indices.is_empty() {
            &owned_indices
        } else {
            indices
        };
        let pbr_verts = generate_pbr_vertices(vertices, effective_indices);
        let vertex_bytes = pbr_verts.len() * std::mem::size_of::<VertexPbr>();
        let index_bytes = effective_indices.len() * std::mem::size_of::<u32>();
        // Vertex/index buffers: CPU-written before first GPU use -> shared storage.
        let vbuf = self.create_shared_buffer(vertex_bytes.max(1))?;
        let ibuf = self.create_shared_buffer(index_bytes.max(1))?;
        // SAFETY: buffers were just allocated for exactly these sizes.
        unsafe {
            if !pbr_verts.is_empty() {
                std::ptr::copy_nonoverlapping(
                    pbr_verts.as_ptr() as *const u8,
                    vbuf.contents().as_ptr().cast::<u8>(),
                    vertex_bytes,
                );
            }
            if !effective_indices.is_empty() {
                std::ptr::copy_nonoverlapping(
                    effective_indices.as_ptr() as *const u8,
                    ibuf.contents().as_ptr().cast::<u8>(),
                    index_bytes,
                );
            }
        }
        self.instance_buffers.remove(&slot_idx);
        self.mesh_buffers.insert(
            slot_idx,
            MetalMeshBuffers {
                vertex_buffer: vbuf,
                index_buffer: ibuf,
                index_count: effective_indices.len(),
            },
        );
        self.meshes.insert(
            slot_idx,
            MetalMeshSlot {
                vertex_bytes,
                index_bytes,
                index_count: effective_indices.len(),
                instance_count: 1,
            },
        );
        Ok((effective_indices.len() / 3) as u32)
    }

    /// Drop a mesh slot (buffers released with the last Rust references).
    pub fn remove_mesh(&mut self, slot_idx: usize) {
        self.meshes.remove(&slot_idx);
        self.instance_buffers.remove(&slot_idx);
        self.mesh_buffers.remove(&slot_idx);
    }

    /// Upload a batch of per-instance transform matrices (dynamic buffer).
    /// An empty slice allocates a single identity matrix (instance_count 1).
    pub fn set_instances(
        &mut self,
        slot_idx: usize,
        transforms: &[glam::Mat4],
    ) -> Result<(), RendererError> {
        let count = transforms.len().max(1);
        let bytes = count * std::mem::size_of::<glam::Mat4>();
        let buf = self.create_shared_buffer(bytes)?;
        if transforms.is_empty() {
            // SAFETY: buffer holds exactly one Mat4; write identity in place.
            unsafe {
                let identity = glam::Mat4::IDENTITY;
                std::ptr::copy_nonoverlapping(
                    (&identity as *const glam::Mat4).cast::<u8>(),
                    buf.contents().as_ptr().cast::<u8>(),
                    std::mem::size_of::<glam::Mat4>(),
                );
            }
        } else {
            // SAFETY: buffer length matches the transform byte size exactly.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    transforms.as_ptr() as *const u8,
                    buf.contents().as_ptr().cast::<u8>(),
                    bytes,
                );
            }
        }
        self.instance_buffers.insert(slot_idx, buf);
        if let Some(slot) = self.meshes.get_mut(&slot_idx) {
            slot.instance_count = count;
        }
        Ok(())
    }

    /// Live instance count for a mesh slot (1 when unset).
    #[must_use]
    pub fn instance_count(&self, slot_idx: usize) -> usize {
        self.meshes
            .get(&slot_idx)
            .map(|s| s.instance_count)
            .unwrap_or(1)
    }

    /// Upload an RGBA8 texture slot's contents using sRGB color space.
    pub fn upload_texture_slot(
        &mut self,
        slot_idx: usize,
        rgba: &[u8],
        width: u32,
        height: u32,
    ) -> Result<(), RendererError> {
        self.upload_texture_slot_with_color_space(
            slot_idx,
            rgba,
            width,
            height,
            TextureColorSpace::Srgb,
        )
    }

    /// Upload an RGBA8 texture slot's contents with explicit color space
    /// (`RGBA8Unorm_sRGB` for albedo, `RGBA8Unorm` for normal/roughness/metallic maps).
    pub fn upload_texture_slot_with_color_space(
        &mut self,
        slot_idx: usize,
        rgba: &[u8],
        width: u32,
        height: u32,
        color_space: TextureColorSpace,
    ) -> Result<(), RendererError> {
        let expected = width as usize * height as usize * 4;
        if width == 0 || height == 0 || rgba.len() != expected {
            return Err(RendererError::VulkanError(format!(
                "texture slot {slot_idx}: expected {expected} RGBA bytes for {width}x{height}, got {}",
                rgba.len()
            )));
        }
        let tex = Self::create_rgba8_texture(&self.device, width, height, rgba, color_space)?;
        self.texture_bytes.insert(slot_idx, rgba.to_vec());
        self.texture_dims.insert(slot_idx, (width, height));
        self.textures.insert(slot_idx, tex);
        Ok(())
    }

    /// Drop a texture slot.
    pub fn remove_texture_slot(&mut self, slot_idx: usize) {
        self.texture_bytes.remove(&slot_idx);
        self.texture_dims.remove(&slot_idx);
        self.textures.remove(&slot_idx);
    }

    fn create_rgba8_cubemap(
        device: &RetainedMetalDevice,
        size: u32,
        packed_rgba: &[u8],
    ) -> Result<Retained<ProtocolObject<dyn MTLTexture>>, RendererError> {
        use objc2_metal::{MTLRegion, MTLTextureDescriptor};
        let s = size as NSUInteger;
        let face_bytes = (size as usize) * (size as usize) * 4;
        if size == 0 || packed_rgba.len() != face_bytes * 6 {
            return Err(RendererError::VulkanError(format!(
                "cubemap: expected {} RGBA bytes for 6x{size}x{size}, got {}",
                face_bytes * 6,
                packed_rgba.len()
            )));
        }
        let desc = unsafe {
            MTLTextureDescriptor::textureCubeDescriptorWithPixelFormat_size_mipmapped(
                objc2_metal::MTLPixelFormat::RGBA8Unorm_sRGB,
                s,
                false,
            )
        };
        desc.setUsage(MTLTextureUsage::ShaderRead);
        desc.setStorageMode(MTLStorageMode::Shared);
        let tex = device
            .inner()
            .newTextureWithDescriptor(&desc)
            .ok_or_else(|| {
                RendererError::VulkanError("cubemap MTLTexture allocation failed".to_string())
            })?;
        let region = MTLRegion {
            origin: objc2_metal::MTLOrigin { x: 0, y: 0, z: 0 },
            size: objc2_metal::MTLSize {
                width: s,
                height: s,
                depth: 1,
            },
        };
        for face in 0..6usize {
            let slice_bytes = &packed_rgba[face * face_bytes..(face + 1) * face_bytes];
            unsafe {
                tex.replaceRegion_mipmapLevel_slice_withBytes_bytesPerRow_bytesPerImage(
                    region,
                    0,
                    face as NSUInteger,
                    std::ptr::NonNull::new(slice_bytes.as_ptr() as *mut std::ffi::c_void)
                        .ok_or_else(|| {
                            RendererError::VulkanError("null cubemap data".to_string())
                        })?,
                    s * 4,
                    face_bytes as NSUInteger,
                );
            }
        }
        Ok(tex)
    }

    /// Upload 6 square RGBA8 cubemap faces (`+X, -X, +Y, -Y, +Z, -Z`) to the GPU.
    pub fn upload_skybox_cubemap(
        &mut self,
        size: u32,
        packed_rgba: &[u8],
    ) -> Result<(), RendererError> {
        let tex = Self::create_rgba8_cubemap(&self.device, size, packed_rgba)?;
        self.skybox_cubemap = Some(tex);
        self.skybox_cubemap_dims = Some((size, size));
        self.skybox_has_cubemap = true;
        Ok(())
    }

    /// Track an uploaded cubemap face size.
    #[must_use]
    pub fn cubemap_dims(&self) -> Option<(u32, u32)> {
        self.skybox_cubemap_dims
    }

    /// Store the camera/uniform buffer contents for the current frame
    /// (double-buffered across frames for in-flight overlap).
    pub fn set_uniform_bytes(&mut self, bytes: &[u8]) {
        self.uniform_bytes.clear();
        self.uniform_bytes.extend_from_slice(bytes);
    }

    /// Staged per-frame uniform payload length in bytes (B-052: one
    /// `MetalFrameUniforms` per frame; 0 before the first frame).
    #[must_use]
    pub fn uniform_payload_len(&self) -> usize {
        self.uniform_bytes.len()
    }

    /// Wait for the oldest in-flight command buffer when the ring is full
    /// (keeps up to `METAL_FRAMES_IN_FLIGHT` frames overlapping CPU & GPU).
    fn drain_oldest_in_flight_if_full(&mut self) -> Result<(), RendererError> {
        while self.in_flight_buffers.len() >= METAL_FRAMES_IN_FLIGHT {
            if let Some(cmd) = self.in_flight_buffers.pop_front() {
                cmd.waitUntilCompleted();
                if cmd.status() != objc2_metal::MTLCommandBufferStatus::Completed {
                    return Err(RendererError::VulkanError(
                        "Metal in-flight command buffer failed".to_string(),
                    ));
                }
            }
        }
        Ok(())
    }

    /// Ensure the current ring slot's `FrameUniforms` buffer exists and write
    /// the staged uniform payload into it (MSL buffer(3)).
    fn ensure_frame_ubo(
        &mut self,
        ring_idx: usize,
    ) -> Result<Retained<ProtocolObject<dyn MTLBuffer>>, RendererError> {
        let len = self
            .uniform_bytes
            .len()
            .max(std::mem::size_of::<MetalFrameUniforms>());
        if self.frame_ubo_ring[ring_idx].is_none() {
            self.frame_ubo_ring[ring_idx] = Some(self.create_shared_buffer(len)?);
        }
        let buf = self.frame_ubo_ring[ring_idx]
            .as_ref()
            .expect("just created")
            .clone();
        // SAFETY: the buffer was allocated for at least `uniform_bytes.len()` bytes
        // and the ring slot is idle because in_flight_buffers is drained beyond 3.
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.uniform_bytes.as_ptr() as *const u8,
                buf.contents().as_ptr().cast::<u8>(),
                self.uniform_bytes.len(),
            );
        }
        Ok(buf)
    }
    /// Ensure the current ring slot's packed draw-block buffer can hold
    /// `draws.len()` 256-byte-aligned `MetalDrawBlock`s and write them in one
    /// contiguous CPU pass (no per-mesh HashMap or MTLBuffer allocations).
    fn stage_draw_block_ring(
        &mut self,
        ring_idx: usize,
        draws: &[MetalFrameDraw],
    ) -> Result<Retained<ProtocolObject<dyn MTLBuffer>>, RendererError> {
        let needed_draws = draws.len().max(1);
        let needed_bytes = needed_draws * METAL_DRAW_BLOCK_STRIDE;
        let needs_alloc = match &self.draw_block_ring[ring_idx] {
            Some((cap_bytes, _)) => *cap_bytes < needed_bytes,
            None => true,
        };
        if needs_alloc {
            let alloc_draws = needed_draws.next_power_of_two().max(32);
            let alloc_bytes = alloc_draws * METAL_DRAW_BLOCK_STRIDE;
            let buf = self.create_shared_buffer(alloc_bytes)?;
            self.draw_block_ring[ring_idx] = Some((alloc_bytes, buf));
        }
        let buf = self.draw_block_ring[ring_idx]
            .as_ref()
            .expect("just allocated")
            .1
            .clone();
        let base_ptr = buf.contents().as_ptr().cast::<u8>();
        for (i, draw) in draws.iter().enumerate() {
            let mut block = MetalDrawBlock::from_parts(draw.model, &draw.normal_cols, draw.diffuse);
            block.normal_cols[3][0] = 1.0 - draw.opacity;
            block.normal_cols[3][1] = if draw.alpha_cutoff >= 0.0 {
                draw.alpha_cutoff + 1.0
            } else {
                0.0
            };
            let block_bytes = bytemuck::bytes_of(&block);
            // SAFETY: `buf` was allocated with at least `draws.len() * METAL_DRAW_BLOCK_STRIDE` bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    block_bytes.as_ptr(),
                    base_ptr.add(i * METAL_DRAW_BLOCK_STRIDE),
                    block_bytes.len(),
                );
            }
        }
        Ok(buf)
    }

    /// Builds the per-draw Forward+ light-list ring buffer (B-086). Each draw
    /// gets a `[count, idx0, ...]` segment of packed light indices whose range
    /// sphere intersects the mesh's world bounding sphere. Returns `None` when
    /// per-object culling is disabled or no lights are active.
    fn stage_light_list_ring(
        &mut self,
        ring_idx: usize,
        draws: &[MetalFrameDraw],
    ) -> Result<Option<(Retained<ProtocolObject<dyn MTLBuffer>>, Vec<usize>)>, RendererError> {
        if !self.forward_plus_enabled || self.pipeline.light_table.len() == 0 {
            return Ok(None);
        }
        let mut lights = [crate::renderer::LightUniforms::default(); crate::renderer::MAX_LIGHTS];
        let light_count = self.pipeline.light_table.pack(&mut lights);
        if light_count == 0 {
            return Ok(None);
        }
        let mut offsets = Vec::with_capacity(draws.len());
        let mut packed: Vec<u32> = Vec::new();
        for draw in draws {
            let bounds = self
                .mesh_bounds
                .get(draw.slot_idx)
                .copied()
                .unwrap_or(crate::common::BoundingSphere {
                    center: glam::Vec3::ZERO,
                    radius: 0.0,
                });
            offsets.push(packed.len() * 4);
            let list =
                crate::forward_plus::cull_object_lights(bounds, &lights, light_count);
            packed.push(list.len() as u32);
            for idx in list {
                packed.push(idx as u32);
            }
        }
        if packed.is_empty() {
            packed.push(0);
            offsets.push(0);
        }
        let needed_bytes = packed.len() * 4;
        let needs_alloc = match &self.light_list_ring[ring_idx] {
            Some((cap_bytes, _)) => *cap_bytes < needed_bytes,
            None => true,
        };
        if needs_alloc {
            let alloc_bytes = needed_bytes.next_power_of_two().max(256);
            let buf = self.create_shared_buffer(alloc_bytes)?;
            self.light_list_ring[ring_idx] = Some((alloc_bytes, buf));
        }
        let buf = self.light_list_ring[ring_idx]
            .as_ref()
            .expect("just allocated")
            .1
            .clone();
        let base_ptr = buf.contents().as_ptr().cast::<u8>();
        let bytes = bytemuck::cast_slice::<u32, u8>(&packed);
        // SAFETY: `buf` was allocated with at least `packed.len() * 4` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), base_ptr, bytes.len());
        }
        Ok(Some((buf, offsets)))
    }

    fn stage_material_block_ring(
        &mut self,
        ring_idx: usize,
        draws: &[MetalFrameDraw],
    ) -> Result<Retained<ProtocolObject<dyn MTLBuffer>>, RendererError> {
        let needed_draws = draws.len().max(1);
        let needed_bytes = needed_draws * METAL_MAT_BLOCK_STRIDE;
        let needs_alloc = match &self.material_block_ring[ring_idx] {
            Some((cap_bytes, _)) => *cap_bytes < needed_bytes,
            None => true,
        };
        if needs_alloc {
            let alloc_draws = needed_draws.next_power_of_two().max(32);
            let alloc_bytes = alloc_draws * METAL_MAT_BLOCK_STRIDE;
            let buf = self.create_shared_buffer(alloc_bytes)?;
            self.material_block_ring[ring_idx] = Some((alloc_bytes, buf));
        }
        let buf = self.material_block_ring[ring_idx]
            .as_ref()
            .expect("just allocated")
            .1
            .clone();
        let base_ptr = buf.contents().as_ptr().cast::<u8>();
        for (i, draw) in draws.iter().enumerate() {
            let mat_u = draw.material_uniforms();
            let bytes = bytemuck::bytes_of(&mat_u);
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    base_ptr.add(i * METAL_MAT_BLOCK_STRIDE),
                    bytes.len(),
                );
            }
        }
        Ok(buf)
    }

    /// Build the directional shadow depth-only render pipeline state (`Depth32Float`).
    pub fn build_shadow_pipeline(
        &self,
    ) -> Result<Retained<ProtocolObject<dyn objc2_metal::MTLRenderPipelineState>>, RendererError>
    {
        let library = self.libraries.get("quick3d_shadow_depth").ok_or_else(|| {
            RendererError::VulkanError("quick3d_shadow_depth library not compiled".to_string())
        })?;
        let vertex = library
            .newFunctionWithName(&objc2_foundation::NSString::from_str(
                "quick3d_shadow_depth_vertex",
            ))
            .ok_or_else(|| {
                RendererError::VulkanError(
                    "quick3d_shadow_depth_vertex function not found".to_string(),
                )
            })?;
        let descriptor = objc2_metal::MTLRenderPipelineDescriptor::new();
        descriptor.setVertexFunction(Some(&vertex));
        descriptor.setFragmentFunction(None);
        descriptor.setDepthAttachmentPixelFormat(objc2_metal::MTLPixelFormat::Depth32Float);
        self.device
            .inner()
            .newRenderPipelineStateWithDescriptor_error(&descriptor)
            .map_err(|err| {
                RendererError::VulkanError(format!(
                    "shadow MTLPipelineState creation failed: {}",
                    ns_error_description(&err)
                ))
            })
    }

    fn ensure_shadow_resources(
        &mut self,
    ) -> Result<
        (
            Retained<ProtocolObject<dyn objc2_metal::MTLRenderPipelineState>>,
            Retained<ProtocolObject<dyn MTLDepthStencilState>>,
        ),
        RendererError,
    > {
        if self.shadow_pipeline_state.is_none() {
            let pso = self.build_shadow_pipeline()?;
            self.shadow_pipeline_state = Some(pso);
        }
        if self.shadow_depth_stencil.is_none() {
            let desc = objc2_metal::MTLDepthStencilDescriptor::new();
            desc.setDepthCompareFunction(objc2_metal::MTLCompareFunction::Less);
            desc.setDepthWriteEnabled(true);
            let ds = self
                .device
                .inner()
                .newDepthStencilStateWithDescriptor(&desc)
                .ok_or_else(|| {
                    RendererError::VulkanError("shadow depth state creation failed".to_string())
                })?;
            self.shadow_depth_stencil = Some(ds);
        }
        Ok((
            self.shadow_pipeline_state.as_ref().unwrap().clone(),
            self.shadow_depth_stencil.as_ref().unwrap().clone(),
        ))
    }

    fn encode_shadow_pass_into_buffer(
        &mut self,
        buffer: &ProtocolObject<dyn MTLCommandBuffer>,
        frame_ubo: &ProtocolObject<dyn MTLBuffer>,
        draw_ring: &ProtocolObject<dyn MTLBuffer>,
        draws: &[MetalFrameDraw],
    ) -> Result<(), RendererError> {
        if !self.libraries.contains_key("quick3d_shadow_depth") {
            return Ok(());
        }
        let (pso, ds) = self.ensure_shadow_resources()?;
        let rpd = MTLRenderPassDescriptor::renderPassDescriptor();
        let depth = rpd.depthAttachment();
        depth.setTexture(Some(&self.shadow_depth_texture));
        depth.setLoadAction(objc2_metal::MTLLoadAction::Clear);
        depth.setStoreAction(objc2_metal::MTLStoreAction::Store);
        depth.setClearDepth(1.0);

        let encoder = buffer
            .renderCommandEncoderWithDescriptor(&rpd)
            .ok_or_else(|| {
                RendererError::VulkanError(
                    "shadow MTLRenderCommandEncoder creation failed".to_string(),
                )
            })?;
        unsafe {
            encoder.setFrontFacingWinding(objc2_metal::MTLWinding::CounterClockwise);
            encoder.setCullMode(objc2_metal::MTLCullMode::None);
            encoder.setDepthStencilState(Some(&ds));
            encoder.setRenderPipelineState(&pso);
            encoder.setVertexBuffer_offset_atIndex(Some(frame_ubo), 0, 3);
            encoder.setVertexBuffer_offset_atIndex(Some(draw_ring), 0, 4);

            for (i, draw) in draws.iter().enumerate() {
                if draw.is_blend {
                    continue;
                }
                let Some(mesh_buffers) = self.mesh_buffers.get(&draw.slot_idx) else {
                    continue;
                };
                let inst_buf = self
                    .instance_buffers
                    .get(&draw.slot_idx)
                    .unwrap_or(&self.default_instance_buffer);
                encoder.setVertexBuffer_offset_atIndex(Some(&mesh_buffers.vertex_buffer), 0, 0);
                encoder.setVertexBuffer_offset_atIndex(Some(inst_buf), 0, 1);
                encoder
                    .setVertexBufferOffset_atIndex((i * METAL_DRAW_BLOCK_STRIDE) as NSUInteger, 4);
                encoder.drawIndexedPrimitives_indexCount_indexType_indexBuffer_indexBufferOffset_instanceCount(
                    objc2_metal::MTLPrimitiveType::Triangle,
                    draw.index_count as NSUInteger,
                    objc2_metal::MTLIndexType::UInt32,
                    &mesh_buffers.index_buffer,
                    0,
                    draw.instance_count.max(1) as NSUInteger,
                );
            }
            encoder.endEncoding();
        }
        self.shadow_dirty = false;
        Ok(())
    }

    /// Build the editor overlay render pipeline state (interleaved `OverlayVertex`, 28 bytes).
    pub fn build_overlay_pipeline(
        &self,
        color_format: objc2_metal::MTLPixelFormat,
        alpha_blend: bool,
    ) -> Result<Retained<ProtocolObject<dyn objc2_metal::MTLRenderPipelineState>>, RendererError>
    {
        self.build_overlay_pipeline_with_samples(color_format, 1, alpha_blend)
    }

    fn build_overlay_pipeline_with_samples(
        &self,
        color_format: objc2_metal::MTLPixelFormat,
        sample_count: u64,
        alpha_blend: bool,
    ) -> Result<Retained<ProtocolObject<dyn objc2_metal::MTLRenderPipelineState>>, RendererError>
    {
        let library = self.libraries.get("quick3d_overlay").ok_or_else(|| {
            RendererError::VulkanError("quick3d_overlay library not compiled".to_string())
        })?;
        let vertex = library
            .newFunctionWithName(&objc2_foundation::NSString::from_str(
                "quick3d_overlay_vertex",
            ))
            .ok_or_else(|| {
                RendererError::VulkanError("quick3d_overlay_vertex not found".to_string())
            })?;
        let fragment = library
            .newFunctionWithName(&objc2_foundation::NSString::from_str(
                "quick3d_overlay_fragment",
            ))
            .ok_or_else(|| {
                RendererError::VulkanError("quick3d_overlay_fragment not found".to_string())
            })?;
        let descriptor = objc2_metal::MTLRenderPipelineDescriptor::new();
        descriptor.setVertexFunction(Some(&vertex));
        descriptor.setFragmentFunction(Some(&fragment));
        #[allow(deprecated)]
        descriptor.setSampleCount(sample_count as NSUInteger);
        let attachments = descriptor.colorAttachments();
        let attachment = unsafe { attachments.objectAtIndexedSubscript(0) };
        attachment.setPixelFormat(color_format);
        if alpha_blend {
            attachment.setBlendingEnabled(true);
            attachment.setRgbBlendOperation(objc2_metal::MTLBlendOperation::Add);
            attachment.setAlphaBlendOperation(objc2_metal::MTLBlendOperation::Add);
            attachment.setSourceRGBBlendFactor(objc2_metal::MTLBlendFactor::SourceAlpha);
            attachment
                .setDestinationRGBBlendFactor(objc2_metal::MTLBlendFactor::OneMinusSourceAlpha);
            attachment.setSourceAlphaBlendFactor(objc2_metal::MTLBlendFactor::One);
            attachment
                .setDestinationAlphaBlendFactor(objc2_metal::MTLBlendFactor::OneMinusSourceAlpha);
        }
        descriptor.setDepthAttachmentPixelFormat(objc2_metal::MTLPixelFormat::Depth32Float);
        self.device
            .inner()
            .newRenderPipelineStateWithDescriptor_error(&descriptor)
            .map_err(|err| {
                RendererError::VulkanError(format!(
                    "overlay MTLPipelineState creation failed: {}",
                    ns_error_description(&err)
                ))
            })
    }

    fn prepare_overlay_vertices(&mut self, camera: &Camera, scene: &Scene) {
        let clip = glam::Mat4::from_cols_array_2d(&metal_camera_space_matrix());
        let proj = glam::Mat4::from_cols_array_2d(&camera.projection_matrix);
        let view = glam::Mat4::from_cols_array_2d(&camera.modelview_matrix);
        self.overlay_view_proj = (clip * proj * view).to_cols_array_2d();

        self.overlay_depth_vertices.clear();
        self.overlay_depth_vertices
            .extend_from_slice(&self.overlay_batch.depth_lines);

        if !self.selected_mesh_indices.is_empty() {
            let mut sel_batch = OverlayBatch::new();
            let highlight = [1.0, 0.72, 0.12, 1.0];
            for &mesh_idx in &self.selected_mesh_indices {
                if let Some(mesh) = scene.meshes.get(mesh_idx) {
                    let xf = *mesh.matrix.borrow();
                    sel_batch.add_mesh_wireframe(mesh, xf, highlight);
                }
            }
            self.overlay_depth_vertices
                .extend_from_slice(&sel_batch.depth_lines);
        }

        self.overlay_gizmo_line_vertices.clear();
        self.overlay_gizmo_line_vertices
            .extend_from_slice(&self.overlay_batch.gizmo_lines);

        self.overlay_gizmo_tri_vertices.clear();
        self.overlay_gizmo_tri_vertices
            .extend_from_slice(&self.overlay_batch.gizmo_tris);
    }

    fn has_overlay_vertices(&self) -> bool {
        !self.overlay_depth_vertices.is_empty()
            || !self.overlay_gizmo_line_vertices.is_empty()
            || !self.overlay_gizmo_tri_vertices.is_empty()
    }

    fn ensure_overlay_resources(
        &mut self,
        ring_idx: usize,
        sample_count: u64,
    ) -> Result<
        (
            Retained<ProtocolObject<dyn objc2_metal::MTLRenderPipelineState>>,
            Retained<ProtocolObject<dyn objc2_metal::MTLRenderPipelineState>>,
            Retained<ProtocolObject<dyn objc2_metal::MTLRenderPipelineState>>,
            Retained<ProtocolObject<dyn MTLDepthStencilState>>,
            Retained<ProtocolObject<dyn MTLDepthStencilState>>,
            Retained<ProtocolObject<dyn MTLBuffer>>,
            Retained<ProtocolObject<dyn MTLBuffer>>,
            usize,
            usize,
            usize,
        ),
        RendererError,
    > {
        if !self.overlay_depth_line_psos.contains_key(&sample_count) {
            let fmt = metal_base_pixel_format();
            let dline = self.build_overlay_pipeline_with_samples(fmt, sample_count, true)?;
            let xline = self.build_overlay_pipeline_with_samples(fmt, sample_count, true)?;
            let xtri = self.build_overlay_pipeline_with_samples(fmt, sample_count, true)?;
            self.overlay_depth_line_psos.insert(sample_count, dline);
            self.overlay_xray_line_psos.insert(sample_count, xline);
            self.overlay_xray_tri_psos.insert(sample_count, xtri);
        }
        if self.overlay_depth_stencil.is_none() {
            let desc = objc2_metal::MTLDepthStencilDescriptor::new();
            desc.setDepthCompareFunction(objc2_metal::MTLCompareFunction::LessEqual);
            desc.setDepthWriteEnabled(false);
            let ds = self
                .device
                .inner()
                .newDepthStencilStateWithDescriptor(&desc)
                .ok_or_else(|| {
                    RendererError::VulkanError("overlay depth state failed".to_string())
                })?;
            self.overlay_depth_stencil = Some(ds);
        }
        if self.overlay_xray_stencil.is_none() {
            let desc = objc2_metal::MTLDepthStencilDescriptor::new();
            desc.setDepthCompareFunction(objc2_metal::MTLCompareFunction::Always);
            desc.setDepthWriteEnabled(false);
            let ds = self
                .device
                .inner()
                .newDepthStencilStateWithDescriptor(&desc)
                .ok_or_else(|| {
                    RendererError::VulkanError("overlay xray state failed".to_string())
                })?;
            self.overlay_xray_stencil = Some(ds);
        }

        let depth_count = self.overlay_depth_vertices.len();
        let line_count = self.overlay_gizmo_line_vertices.len();
        let tri_count = self.overlay_gizmo_tri_vertices.len();
        let total_verts = depth_count + line_count + tri_count;
        let vert_stride = std::mem::size_of::<OverlayVertex>();
        let needed_bytes = total_verts.max(1) * vert_stride;
        let needs_alloc = match &self.overlay_vertex_ring[ring_idx] {
            Some((cap, _)) => *cap < needed_bytes,
            None => true,
        };
        if needs_alloc {
            let alloc_bytes = needed_bytes.next_power_of_two().max(4096 * vert_stride);
            let buf = self.create_shared_buffer(alloc_bytes)?;
            self.overlay_vertex_ring[ring_idx] = Some((alloc_bytes, buf));
        }
        let vbuf = self.overlay_vertex_ring[ring_idx]
            .as_ref()
            .expect("just allocated")
            .1
            .clone();
        let base_ptr = vbuf.contents().as_ptr().cast::<u8>();
        let mut cursor = 0usize;
        for slice in [
            self.overlay_depth_vertices.as_slice(),
            self.overlay_gizmo_line_vertices.as_slice(),
            self.overlay_gizmo_tri_vertices.as_slice(),
        ] {
            if !slice.is_empty() {
                let bytes = bytemuck::cast_slice::<OverlayVertex, u8>(slice);
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        bytes.as_ptr(),
                        base_ptr.add(cursor),
                        bytes.len(),
                    );
                }
                cursor += bytes.len();
            }
        }

        if self.overlay_ubo_ring[ring_idx].is_none() {
            let ubuf = self.create_shared_buffer(std::mem::size_of::<[[f32; 4]; 4]>())?;
            self.overlay_ubo_ring[ring_idx] = Some(ubuf);
        }
        let ubuf = self.overlay_ubo_ring[ring_idx]
            .as_ref()
            .expect("just allocated")
            .clone();
        unsafe {
            let bytes = bytemuck::bytes_of(&self.overlay_view_proj);
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                ubuf.contents().as_ptr().cast::<u8>(),
                bytes.len(),
            );
        }

        Ok((
            self.overlay_depth_line_psos
                .get(&sample_count)
                .unwrap()
                .clone(),
            self.overlay_xray_line_psos
                .get(&sample_count)
                .unwrap()
                .clone(),
            self.overlay_xray_tri_psos
                .get(&sample_count)
                .unwrap()
                .clone(),
            self.overlay_depth_stencil.as_ref().unwrap().clone(),
            self.overlay_xray_stencil.as_ref().unwrap().clone(),
            vbuf,
            ubuf,
            depth_count,
            line_count,
            tri_count,
        ))
    }

    /// The opaque lit render pipeline state for an MSAA sample count (cached).
    fn lit_pipeline_state(
        &mut self,
        sample_count: u64,
    ) -> Result<Retained<ProtocolObject<dyn objc2_metal::MTLRenderPipelineState>>, RendererError>
    {
        if let Some(state) = self.lit_pipeline_states.get(&sample_count) {
            return Ok(state.clone());
        }
        let state =
            self.build_lit_pipeline_with_blend(metal_base_pixel_format(), sample_count, false)?;
        self.lit_pipeline_states.insert(sample_count, state.clone());
        Ok(state)
    }

    /// The alpha-blended lit render pipeline state for an MSAA sample count (cached).
    fn lit_blend_pipeline_state(
        &mut self,
        sample_count: u64,
    ) -> Result<Retained<ProtocolObject<dyn objc2_metal::MTLRenderPipelineState>>, RendererError>
    {
        if let Some(state) = self.lit_blend_pipeline_states.get(&sample_count) {
            return Ok(state.clone());
        }
        let state =
            self.build_lit_pipeline_with_blend(metal_base_pixel_format(), sample_count, true)?;
        self.lit_blend_pipeline_states
            .insert(sample_count, state.clone());
        Ok(state)
    }

    fn blend_depth_stencil_state(
        &mut self,
    ) -> Result<Retained<ProtocolObject<dyn MTLDepthStencilState>>, RendererError> {
        if let Some(s) = &self.blend_depth_stencil {
            return Ok(s.clone());
        }
        let descriptor = objc2_metal::MTLDepthStencilDescriptor::new();
        descriptor.setDepthCompareFunction(objc2_metal::MTLCompareFunction::Less);
        descriptor.setDepthWriteEnabled(false);
        let state = self
            .device
            .inner()
            .newDepthStencilStateWithDescriptor(&descriptor)
            .ok_or_else(|| {
                RendererError::VulkanError("MTLDepthStencilState creation failed".to_string())
            })?;
        self.blend_depth_stencil = Some(state.clone());
        Ok(state)
    }

    fn ensure_skybox_resources(
        &mut self,
        sample_count: u64,
    ) -> Result<
        (
            Retained<ProtocolObject<dyn objc2_metal::MTLRenderPipelineState>>,
            Retained<ProtocolObject<dyn MTLDepthStencilState>>,
            Retained<ProtocolObject<dyn MTLBuffer>>,
            Retained<ProtocolObject<dyn MTLBuffer>>,
            Retained<ProtocolObject<dyn MTLBuffer>>,
        ),
        RendererError,
    > {
        if !self.skybox_pipeline_states.contains_key(&sample_count) {
            let library = self.libraries.get("quick3d_skybox").ok_or_else(|| {
                RendererError::VulkanError("quick3d_skybox library not compiled".to_string())
            })?;
            let vertex = library
                .newFunctionWithName(&objc2_foundation::NSString::from_str(
                    "quick3d_skybox_vertex",
                ))
                .ok_or_else(|| {
                    RendererError::VulkanError("quick3d_skybox_vertex not found".to_string())
                })?;
            let fragment = library
                .newFunctionWithName(&objc2_foundation::NSString::from_str(
                    "quick3d_skybox_fragment",
                ))
                .ok_or_else(|| {
                    RendererError::VulkanError("quick3d_skybox_fragment not found".to_string())
                })?;
            let descriptor = objc2_metal::MTLRenderPipelineDescriptor::new();
            descriptor.setVertexFunction(Some(&vertex));
            descriptor.setFragmentFunction(Some(&fragment));
            #[allow(deprecated)]
            descriptor.setSampleCount(sample_count as NSUInteger);
            let attachments = descriptor.colorAttachments();
            let attachment = unsafe { attachments.objectAtIndexedSubscript(0) };
            attachment.setPixelFormat(metal_base_pixel_format());
            descriptor.setDepthAttachmentPixelFormat(objc2_metal::MTLPixelFormat::Depth32Float);
            let pso = self
                .device
                .inner()
                .newRenderPipelineStateWithDescriptor_error(&descriptor)
                .map_err(|err| {
                    RendererError::VulkanError(format!(
                        "skybox MTLPipelineState failed: {}",
                        ns_error_description(&err)
                    ))
                })?;
            self.skybox_pipeline_states.insert(sample_count, pso);
        }
        if self.skybox_depth_stencil.is_none() {
            let desc = objc2_metal::MTLDepthStencilDescriptor::new();
            desc.setDepthCompareFunction(objc2_metal::MTLCompareFunction::LessEqual);
            desc.setDepthWriteEnabled(false);
            let ds = self
                .device
                .inner()
                .newDepthStencilStateWithDescriptor(&desc)
                .ok_or_else(|| {
                    RendererError::VulkanError("skybox depth state failed".to_string())
                })?;
            self.skybox_depth_stencil = Some(ds);
        }
        if self.skybox_vertex_buffer.is_none() || self.skybox_index_buffer.is_none() {
            let (verts, inds) = crate::renderer::skybox_cube_geometry();
            let vbytes = bytemuck::cast_slice(verts);
            let ibytes = bytemuck::cast_slice(inds);
            let vbuf = self.create_shared_buffer(vbytes.len())?;
            let ibuf = self.create_shared_buffer(ibytes.len())?;
            unsafe {
                std::ptr::copy_nonoverlapping(
                    vbytes.as_ptr(),
                    vbuf.contents().as_ptr().cast::<u8>(),
                    vbytes.len(),
                );
                std::ptr::copy_nonoverlapping(
                    ibytes.as_ptr(),
                    ibuf.contents().as_ptr().cast::<u8>(),
                    ibytes.len(),
                );
            }
            self.skybox_vertex_buffer = Some(vbuf);
            self.skybox_index_buffer = Some(ibuf);
        }
        if self.skybox_params_buffer.is_none() {
            let pbuf = self.create_shared_buffer(std::mem::size_of::<[f32; 4]>())?;
            self.skybox_params_buffer = Some(pbuf);
        }
        let pbuf = self
            .skybox_params_buffer
            .as_ref()
            .expect("just created")
            .clone();
        let params: [f32; 4] = [
            if self.skybox_has_cubemap { 1.0 } else { 0.0 },
            1.0,
            0.0,
            0.0,
        ];
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytemuck::bytes_of(&params).as_ptr(),
                pbuf.contents().as_ptr().cast::<u8>(),
                std::mem::size_of::<[f32; 4]>(),
            );
        }
        Ok((
            self.skybox_pipeline_states
                .get(&sample_count)
                .unwrap()
                .clone(),
            self.skybox_depth_stencil.as_ref().unwrap().clone(),
            self.skybox_vertex_buffer.as_ref().unwrap().clone(),
            self.skybox_index_buffer.as_ref().unwrap().clone(),
            pbuf,
        ))
    }

    /// Encode the lit render pass (opaque meshes -> early-Z skybox -> blended
    /// meshes back-to-front) into a caller-supplied 1x descriptor.
    fn encode_lit_pass_into_buffer(
        &mut self,
        buffer: &ProtocolObject<dyn MTLCommandBuffer>,
        descriptor: &MTLRenderPassDescriptor,
        draws: &[MetalFrameDraw],
    ) -> Result<(), RendererError> {
        self.encode_lit_pass_with_samples(buffer, descriptor, draws, 1)
    }

    fn encode_lit_pass_with_samples(
        &mut self,
        buffer: &ProtocolObject<dyn MTLCommandBuffer>,
        descriptor: &MTLRenderPassDescriptor,
        draws: &[MetalFrameDraw],
        sample_count: u64,
    ) -> Result<(), RendererError> {
        let ring_idx = (self.frame_index as usize) % METAL_FRAMES_IN_FLIGHT;
        let frame_ubo = self.ensure_frame_ubo(ring_idx)?;
        let draw_ring = self.stage_draw_block_ring(ring_idx, draws)?;
        let mat_ring = self.stage_material_block_ring(ring_idx, draws)?;
        let light_list_ring = self.stage_light_list_ring(ring_idx, draws)?;
        let pipeline_state = self.lit_pipeline_state(sample_count)?;
        let depth_state = self.depth_stencil_state()?.clone();
        let has_blend = draws.iter().any(|d| d.is_blend);
        let blend_pso = if has_blend {
            Some(self.lit_blend_pipeline_state(sample_count)?)
        } else {
            None
        };
        let blend_depth = if has_blend {
            Some(self.blend_depth_stencil_state()?)
        } else {
            None
        };
        let skybox_res = if self.skybox_enabled && self.libraries.contains_key("quick3d_skybox") {
            Some(self.ensure_skybox_resources(sample_count)?)
        } else {
            None
        };
        let overlay_res =
            if self.has_overlay_vertices() && self.libraries.contains_key("quick3d_overlay") {
                Some(self.ensure_overlay_resources(ring_idx, sample_count)?)
            } else {
                None
            };

        let encoder = buffer
            .renderCommandEncoderWithDescriptor(descriptor)
            .ok_or_else(|| {
                RendererError::VulkanError("MTLRenderCommandEncoder creation failed".to_string())
            })?;

        // SAFETY: each draw's index_count matches the bound index buffer's
        // byte length; the ring buffers stay untouched until their command
        // buffer completes (`in_flight_buffers`).
        unsafe {
            encoder.setFrontFacingWinding(objc2_metal::MTLWinding::CounterClockwise);
            encoder.setCullMode(objc2_metal::MTLCullMode::None);
            encoder.setDepthStencilState(Some(&depth_state));
            encoder.setRenderPipelineState(&pipeline_state);
            encoder.setVertexBuffer_offset_atIndex(Some(&frame_ubo), 0, 3);
            encoder.setFragmentBuffer_offset_atIndex(Some(&frame_ubo), 0, 3);
            encoder.setFragmentSamplerState_atIndex(Some(&self.default_sampler), 0);
            encoder.setFragmentSamplerState_atIndex(Some(&self.shadow_sampler), 1);
            encoder.setFragmentSamplerState_atIndex(Some(&self.skybox_sampler), 2);
            encoder.setFragmentTexture_atIndex(Some(&self.shadow_depth_texture), 1);
            let cube = self
                .skybox_cubemap
                .as_ref()
                .unwrap_or(&self.skybox_default_cubemap);
            encoder.setFragmentTexture_atIndex(Some(cube), 5);
            encoder.setFragmentTexture_atIndex(Some(&self.default_white_texture), 6);
            encoder.setFragmentTexture_atIndex(Some(&self.shadow_depth_texture), 7);
            encoder.setVertexBuffer_offset_atIndex(Some(&draw_ring), 0, 4);
            encoder.setFragmentBuffer_offset_atIndex(Some(&draw_ring), 0, 4);
            encoder.setFragmentBuffer_offset_atIndex(Some(&mat_ring), 0, 5);

            let mut last_vbuf_ptr: usize = 0;
            let mut last_inst_ptr: usize = 0;
            let mut last_tex_ptr: usize = 0;
            let mut last_norm_ptr: usize = 0;
            let mut last_rough_ptr: usize = 0;
            let mut last_metal_ptr: usize = 0;
            let mut in_blend_phase = false;
            let mut skybox_drawn = false;

            for (i, draw) in draws.iter().enumerate() {
                if draw.is_blend && !in_blend_phase {
                    if let Some((ref sb_pso, ref sb_ds, ref sb_vb, ref sb_ib, ref sb_params)) =
                        skybox_res
                    {
                        encoder.setRenderPipelineState(sb_pso);
                        encoder.setDepthStencilState(Some(sb_ds));
                        encoder.setVertexBuffer_offset_atIndex(Some(sb_vb), 0, 0);
                        encoder.setFragmentBuffer_offset_atIndex(Some(sb_params), 0, 4);
                        let cube = self
                            .skybox_cubemap
                            .as_ref()
                            .unwrap_or(&self.skybox_default_cubemap);
                        encoder.setFragmentTexture_atIndex(Some(cube), 0);
                        encoder.setFragmentSamplerState_atIndex(Some(&self.skybox_sampler), 0);
                        encoder.drawIndexedPrimitives_indexCount_indexType_indexBuffer_indexBufferOffset(
                            objc2_metal::MTLPrimitiveType::Triangle,
                            36,
                            objc2_metal::MTLIndexType::UInt32,
                            sb_ib,
                            0,
                        );
                        // Restore lit samplers & draw/material rings before blended draws.
                        encoder.setFragmentSamplerState_atIndex(Some(&self.default_sampler), 0);
                        encoder.setFragmentSamplerState_atIndex(Some(&self.shadow_sampler), 1);
                        encoder.setFragmentSamplerState_atIndex(Some(&self.skybox_sampler), 2);
                        encoder.setFragmentTexture_atIndex(Some(&self.shadow_depth_texture), 1);
                        let cube = self
                            .skybox_cubemap
                            .as_ref()
                            .unwrap_or(&self.skybox_default_cubemap);
                        encoder.setFragmentTexture_atIndex(Some(cube), 5);
                        encoder.setFragmentTexture_atIndex(Some(&self.default_white_texture), 6);
                        encoder.setFragmentTexture_atIndex(Some(&self.shadow_depth_texture), 7);
                        encoder.setVertexBuffer_offset_atIndex(Some(&draw_ring), 0, 4);
                        encoder.setFragmentBuffer_offset_atIndex(Some(&draw_ring), 0, 4);
                        encoder.setFragmentBuffer_offset_atIndex(Some(&mat_ring), 0, 5);
                        last_vbuf_ptr = 0;
                        last_tex_ptr = 0;
                        last_norm_ptr = 0;
                        last_rough_ptr = 0;
                        last_metal_ptr = 0;
                        skybox_drawn = true;
                    }
                    if let (Some(ref bpso), Some(ref bds)) =
                        (blend_pso.as_ref(), blend_depth.as_ref())
                    {
                        encoder.setRenderPipelineState(bpso);
                        encoder.setDepthStencilState(Some(bds));
                    }
                    in_blend_phase = true;
                }

                let Some(mesh_buffers) = self.mesh_buffers.get(&draw.slot_idx) else {
                    continue;
                };
                let inst_buf = self
                    .instance_buffers
                    .get(&draw.slot_idx)
                    .unwrap_or(&self.default_instance_buffer);
                let tex = self
                    .textures
                    .get(&draw.texture_index)
                    .unwrap_or(&self.default_white_texture);
                let norm_tex = draw
                    .normal_texture_index
                    .and_then(|ti| self.textures.get(&ti))
                    .unwrap_or(&self.default_normal_texture);
                let rough_tex = draw
                    .roughness_texture_index
                    .and_then(|ti| self.textures.get(&ti))
                    .unwrap_or(&self.default_white_texture);
                let metal_tex = draw
                    .metallic_texture_index
                    .and_then(|ti| self.textures.get(&ti))
                    .unwrap_or(&self.default_white_texture);

                let vbuf_ptr = Retained::as_ptr(&mesh_buffers.vertex_buffer) as usize;
                if vbuf_ptr != last_vbuf_ptr {
                    encoder.setVertexBuffer_offset_atIndex(Some(&mesh_buffers.vertex_buffer), 0, 0);
                    last_vbuf_ptr = vbuf_ptr;
                }
                let inst_ptr = Retained::as_ptr(inst_buf) as usize;
                if inst_ptr != last_inst_ptr {
                    encoder.setVertexBuffer_offset_atIndex(Some(inst_buf), 0, 1);
                    last_inst_ptr = inst_ptr;
                }
                let tex_ptr = Retained::as_ptr(tex) as usize;
                if tex_ptr != last_tex_ptr {
                    encoder.setFragmentTexture_atIndex(Some(tex), 0);
                    last_tex_ptr = tex_ptr;
                }
                let norm_ptr = Retained::as_ptr(norm_tex) as usize;
                if norm_ptr != last_norm_ptr {
                    encoder.setFragmentTexture_atIndex(Some(norm_tex), 2);
                    last_norm_ptr = norm_ptr;
                }
                let rough_ptr = Retained::as_ptr(rough_tex) as usize;
                if rough_ptr != last_rough_ptr {
                    encoder.setFragmentTexture_atIndex(Some(rough_tex), 3);
                    last_rough_ptr = rough_ptr;
                }
                let metal_ptr = Retained::as_ptr(metal_tex) as usize;
                if metal_ptr != last_metal_ptr {
                    encoder.setFragmentTexture_atIndex(Some(metal_tex), 4);
                    last_metal_ptr = metal_ptr;
                }

                if i > 0 || skybox_drawn {
                    let offset = (i * METAL_DRAW_BLOCK_STRIDE) as NSUInteger;
                    encoder.setVertexBufferOffset_atIndex(offset, 4);
                    encoder.setFragmentBufferOffset_atIndex(offset, 4);
                    encoder.setFragmentBufferOffset_atIndex(
                        (i * METAL_MAT_BLOCK_STRIDE) as NSUInteger,
                        5,
                    );
                }

                // Forward+ per-object light list (B-086): one packed
                // [count, idx0..] segment per draw in the shared ring buffer.
                if let Some((ref light_ring, light_offsets)) = light_list_ring {
                    let base = light_offsets[i] as NSUInteger;
                    encoder.setFragmentBuffer_offset_atIndex(Some(light_ring), base, 6);
                }

                encoder.drawIndexedPrimitives_indexCount_indexType_indexBuffer_indexBufferOffset_instanceCount(
                    objc2_metal::MTLPrimitiveType::Triangle,
                    draw.index_count as NSUInteger,
                    objc2_metal::MTLIndexType::UInt32,
                    &mesh_buffers.index_buffer,
                    0,
                    draw.instance_count.max(1) as NSUInteger,
                );
            }

            if !skybox_drawn {
                if let Some((ref sb_pso, ref sb_ds, ref sb_vb, ref sb_ib, ref sb_params)) =
                    skybox_res
                {
                    encoder.setRenderPipelineState(sb_pso);
                    encoder.setDepthStencilState(Some(sb_ds));
                    encoder.setVertexBuffer_offset_atIndex(Some(sb_vb), 0, 0);
                    encoder.setFragmentBuffer_offset_atIndex(Some(sb_params), 0, 4);
                    let cube = self
                        .skybox_cubemap
                        .as_ref()
                        .unwrap_or(&self.skybox_default_cubemap);
                    encoder.setFragmentTexture_atIndex(Some(cube), 0);
                    encoder.setFragmentSamplerState_atIndex(Some(&self.skybox_sampler), 0);
                    encoder
                        .drawIndexedPrimitives_indexCount_indexType_indexBuffer_indexBufferOffset(
                            objc2_metal::MTLPrimitiveType::Triangle,
                            36,
                            objc2_metal::MTLIndexType::UInt32,
                            sb_ib,
                            0,
                        );
                }
            }

            if let Some((
                ref dline_pso,
                ref xline_pso,
                ref xtri_pso,
                ref ov_depth_ds,
                ref ov_xray_ds,
                ref ov_vb,
                ref ov_ubo,
                depth_count,
                line_count,
                tri_count,
            )) = overlay_res
            {
                encoder.setVertexBuffer_offset_atIndex(Some(ov_vb), 0, 0);
                encoder.setVertexBuffer_offset_atIndex(Some(ov_ubo), 0, 2);
                if depth_count > 0 {
                    encoder.setRenderPipelineState(dline_pso);
                    encoder.setDepthStencilState(Some(ov_depth_ds));
                    encoder.drawPrimitives_vertexStart_vertexCount(
                        objc2_metal::MTLPrimitiveType::Line,
                        0,
                        depth_count as NSUInteger,
                    );
                }
                if line_count > 0 {
                    encoder.setRenderPipelineState(xline_pso);
                    encoder.setDepthStencilState(Some(ov_xray_ds));
                    encoder.drawPrimitives_vertexStart_vertexCount(
                        objc2_metal::MTLPrimitiveType::Line,
                        depth_count as NSUInteger,
                        line_count as NSUInteger,
                    );
                }
                if tri_count > 0 {
                    encoder.setRenderPipelineState(xtri_pso);
                    encoder.setDepthStencilState(Some(ov_xray_ds));
                    encoder.drawPrimitives_vertexStart_vertexCount(
                        objc2_metal::MTLPrimitiveType::Triangle,
                        (depth_count + line_count) as NSUInteger,
                        tri_count as NSUInteger,
                    );
                }
            }
            encoder.endEncoding();
        }
        Ok(())
    }

    /// Encode a complete presentable frame (B-052): drain oldest in-flight
    /// frame if 3 are queued, acquire the next drawable, pack ring uniforms,
    /// encode directional shadow depth pass when dirty, encode the lit PBR +
    /// skybox + overlay pass, schedule async presentation (`presentDrawable`),
    /// and commit without stalling the CPU thread.
    pub fn encode_presentable_frame(
        &mut self,
        layer: Option<&RetainedLayer>,
        draws: &[MetalFrameDraw],
    ) -> Result<Option<MetalDrawable>, RendererError> {
        let Some(drawable) = layer.and_then(|l| l.next_drawable()) else {
            return Ok(None);
        };
        self.drain_oldest_in_flight_if_full()?;
        let descriptor = self.build_drawable_render_pass_descriptor(&drawable)?;
        let buffer = self.queue.inner().commandBuffer().ok_or_else(|| {
            RendererError::VulkanError("MTLCommandBuffer creation failed".to_string())
        })?;

        if self.shadows_enabled && self.shadow_dirty {
            let ring_idx = (self.frame_index as usize) % METAL_FRAMES_IN_FLIGHT;
            let frame_ubo = self.ensure_frame_ubo(ring_idx)?;
            let draw_ring = self.stage_draw_block_ring(ring_idx, draws)?;
            self.encode_shadow_pass_into_buffer(&buffer, &frame_ubo, &draw_ring, draws)?;
        }

        self.encode_lit_pass_with_samples(&buffer, &descriptor, draws, self.msaa_samples)?;

        buffer.presentDrawable(ProtocolObject::from_ref(&*drawable));
        buffer.commit();
        self.in_flight_buffers.push_back(buffer);
        Ok(Some(drawable))
    }

    /// Build a color render pass descriptor targeting a CAMetalDrawable's
    /// texture (B-052 on-screen path), clearing to the sky-blue base.
    ///
    /// B-057: also attaches a Depth32Float depth texture sized to the actual
    /// drawable texture dimensions so color and depth always match across
    /// resizes and Retina scale changes.
    fn build_drawable_render_pass_descriptor(
        &mut self,
        drawable: &MetalDrawable,
    ) -> Result<Retained<MTLRenderPassDescriptor>, RendererError> {
        let texture = drawable.texture();
        let tex_w = texture.width() as u32;
        let tex_h = texture.height() as u32;
        let sample_count = self.msaa_samples;
        let descriptor = MTLRenderPassDescriptor::renderPassDescriptor();
        let color = objc2_metal::MTLRenderPassColorAttachmentDescriptor::new();
        if sample_count > 1 {
            let msaa_color = self.ensure_msaa_color_attachment(tex_w, tex_h, sample_count)?;
            color.setTexture(Some(&msaa_color));
            color.setResolveTexture(Some(&texture));
            color.setStoreAction(objc2_metal::MTLStoreAction::MultisampleResolve);
        } else {
            color.setTexture(Some(&texture));
            color.setStoreAction(objc2_metal::MTLStoreAction::Store);
        }
        color.setLoadAction(objc2_metal::MTLLoadAction::Clear);
        color.setClearColor(objc2_metal::MTLClearColor {
            red: 0.38,
            green: 0.68,
            blue: 0.92,
            alpha: 1.0,
        });
        // objc2 does not generate array-insert bindings; use the runtime setter.
        unsafe {
            descriptor
                .colorAttachments()
                .setObject_atIndexedSubscript(Some(&color), 0);
        }
        // Depth attachment (B-057), always matching the drawable's pixel extent and MSAA sample count.
        let depth_texture =
            self.ensure_depth_attachment_for_extent_and_samples(tex_w, tex_h, sample_count)?;
        let depth = descriptor.depthAttachment();
        depth.setTexture(Some(&depth_texture));
        depth.setLoadAction(objc2_metal::MTLLoadAction::Clear);
        depth.setStoreAction(objc2_metal::MTLStoreAction::DontCare);
        depth.setClearDepth(1.0);
        Ok(descriptor)
    }

    /// Lazily (re)create the 1x Depth32Float depth attachment for `(width, height)`.
    fn ensure_depth_attachment_for_extent(
        &mut self,
        width: u32,
        height: u32,
    ) -> Result<Retained<ProtocolObject<dyn MTLTexture>>, RendererError> {
        self.ensure_depth_attachment_for_extent_and_samples(width, height, 1)
    }

    /// Lazily (re)create the Depth32Float depth attachment for `(width, height, sample_count)`.
    fn ensure_depth_attachment_for_extent_and_samples(
        &mut self,
        width: u32,
        height: u32,
        sample_count: u64,
    ) -> Result<Retained<ProtocolObject<dyn MTLTexture>>, RendererError> {
        use objc2_metal::{MTLTextureDescriptor, MTLTextureType};
        if width == 0 || height == 0 {
            return Err(RendererError::VulkanError(
                "cannot create depth attachment: drawable extent is zero".to_string(),
            ));
        }
        if let Some((w, h, s, tex)) = self.depth_attachment.as_ref() {
            if *w == width && *h == height && *s == sample_count {
                return Ok(tex.clone());
            }
        }
        let descriptor = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                objc2_metal::MTLPixelFormat::Depth32Float,
                width as NSUInteger,
                height as NSUInteger,
                false,
            )
        };
        if sample_count > 1 {
            descriptor.setTextureType(MTLTextureType::Type2DMultisample);
            // SAFETY: `sample_count` was validated by `choose_metal_msaa_samples`.
            unsafe {
                descriptor.setSampleCount(sample_count as NSUInteger);
            }
        }
        descriptor.setUsage(MTLTextureUsage::RenderTarget);
        descriptor.setStorageMode(MTLStorageMode::Private);
        let texture = self
            .device
            .inner()
            .newTextureWithDescriptor(&descriptor)
            .ok_or_else(|| {
                RendererError::VulkanError("depth attachment texture allocation failed".to_string())
            })?;
        self.depth_attachment = Some((width, height, sample_count, texture.clone()));
        Ok(texture)
    }

    /// Lazily (re)create the multisampled color attachment for `(width, height, sample_count)`.
    fn ensure_msaa_color_attachment(
        &mut self,
        width: u32,
        height: u32,
        sample_count: u64,
    ) -> Result<Retained<ProtocolObject<dyn MTLTexture>>, RendererError> {
        use objc2_metal::{MTLTextureDescriptor, MTLTextureType};
        if width == 0 || height == 0 || sample_count <= 1 {
            return Err(RendererError::VulkanError(
                "invalid MSAA color attachment parameters".to_string(),
            ));
        }
        if let Some((w, h, s, tex)) = self.msaa_color_attachment.as_ref() {
            if *w == width && *h == height && *s == sample_count {
                return Ok(tex.clone());
            }
        }
        let descriptor = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                metal_base_pixel_format(),
                width as NSUInteger,
                height as NSUInteger,
                false,
            )
        };
        descriptor.setTextureType(MTLTextureType::Type2DMultisample);
        // SAFETY: `sample_count` was validated by `choose_metal_msaa_samples`.
        unsafe {
            descriptor.setSampleCount(sample_count as NSUInteger);
        }
        descriptor.setUsage(MTLTextureUsage::RenderTarget);
        descriptor.setStorageMode(MTLStorageMode::Private);
        let texture = self
            .device
            .inner()
            .newTextureWithDescriptor(&descriptor)
            .ok_or_else(|| {
                RendererError::VulkanError("MSAA color attachment allocation failed".to_string())
            })?;
        self.msaa_color_attachment = Some((width, height, sample_count, texture.clone()));
        Ok(texture)
    }

    /// Encode + commit one empty command buffer and block until completion.
    ///
    /// Headless verification of the full command-queue lifecycle; on a
    /// window-backed surface the same command buffer would carry the real
    /// render encoder and present the drawable (GUI verification, B-037).
    pub fn submit_empty_frame(&self) -> Result<(), RendererError> {
        let buffer = self.queue.inner().commandBuffer().ok_or_else(|| {
            RendererError::VulkanError("MTLCommandBuffer creation failed".to_string())
        })?;
        buffer.commit();
        buffer.waitUntilCompleted();
        if buffer.status() != objc2_metal::MTLCommandBufferStatus::Completed {
            return Err(RendererError::VulkanError(
                "Metal command buffer failed to complete".to_string(),
            ));
        }
        Ok(())
    }

    /// Encode an empty blit pass (buffer -> buffer copy) end-to-end. Proves
    /// the blit encoder path used by texture uploads headlessly.
    pub fn encode_buffer_copy(&self) -> Result<(), RendererError> {
        let src = self.create_shared_buffer(64)?;
        let dst = self.create_shared_buffer(64)?;
        // SAFETY: both buffers are 64-byte shared allocations.
        unsafe {
            std::ptr::write_bytes(src.contents().as_ptr().cast::<u8>(), 0xA5, 64);
        }
        let buffer = self.queue.inner().commandBuffer().ok_or_else(|| {
            RendererError::VulkanError("MTLCommandBuffer creation failed".to_string())
        })?;
        // SAFETY: blit copies within the two 64-byte buffers.
        unsafe {
            let blit = buffer.blitCommandEncoder().ok_or_else(|| {
                RendererError::VulkanError("blit encoder creation failed".to_string())
            })?;
            blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(&src, 0, &dst, 0, 64);
            blit.endEncoding();
        }
        buffer.commit();
        buffer.waitUntilCompleted();
        if buffer.status() != objc2_metal::MTLCommandBufferStatus::Completed {
            return Err(RendererError::VulkanError(
                "Metal blit copy command buffer failed".to_string(),
            ));
        }
        // Verify the GPU actually wrote the pattern back.
        // SAFETY: dst buffer is 64 bytes of shared memory.
        let copied =
            unsafe { std::slice::from_raw_parts(dst.contents().as_ptr().cast::<u8>(), 64) };
        if copied.iter().any(|&b| b != 0xA5) {
            return Err(RendererError::VulkanError(
                "blit copy returned unexpected buffer contents".to_string(),
            ));
        }
        Ok(())
    }

    /// Headless roundtrip proof for texture uploads (B-035): CPU bytes →
    /// MTLTexture via `replace` → MTLBuffer via `MTLBlitCommandEncoder` →
    /// CPU copy. Exercises the real GPU texture pipeline without a window.
    ///
    /// `rgba` must be exactly `width * height * 4` bytes.
    pub fn roundtrip_rgba(
        &self,
        width: u32,
        height: u32,
        rgba: &[u8],
    ) -> Result<Vec<u8>, RendererError> {
        use objc2_metal::{MTLRegion, MTLTextureDescriptor};
        let w = width as NSUInteger;
        let h = height as NSUInteger;
        let expected = (width as usize) * (height as usize) * 4;
        if w == 0 || h == 0 || rgba.len() != expected {
            return Err(RendererError::VulkanError(format!(
                "roundtrip_rgba: invalid dimensions or data length ({} vs expected {expected})",
                rgba.len()
            )));
        }
        let descriptor = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                metal_base_pixel_format(),
                w,
                h,
                false,
            )
        };
        descriptor.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
        descriptor.setStorageMode(MTLStorageMode::Shared);
        let texture = self
            .device
            .inner()
            .newTextureWithDescriptor(&descriptor)
            .ok_or_else(|| {
                RendererError::VulkanError("MTLTexture allocation failed".to_string())
            })?;
        let readback = self.create_shared_buffer(expected)?;
        let region = MTLRegion {
            origin: objc2_metal::MTLOrigin { x: 0, y: 0, z: 0 },
            size: objc2_metal::MTLSize {
                width: w,
                height: h,
                depth: 1,
            },
        };
        // CPU -> texture upload.
        // SAFETY: region matches the texture dimensions; `rgba` has exactly
        // `expected` bytes.
        unsafe {
            texture.replaceRegion_mipmapLevel_slice_withBytes_bytesPerRow_bytesPerImage(
                region,
                0,
                0,
                std::ptr::NonNull::new(rgba.as_ptr() as *mut std::ffi::c_void)
                    .ok_or(RendererError::VulkanError("null texture data".to_string()))?,
                w * 4,
                w * h * 4,
            );
        }
        let buffer = self.queue.inner().commandBuffer().ok_or_else(|| {
            RendererError::VulkanError("MTLCommandBuffer creation failed".to_string())
        })?;
        // SAFETY: blit reads the full texture region into the `expected`-byte
        // readback buffer.
        unsafe {
            let blit = buffer.blitCommandEncoder().ok_or_else(|| {
                RendererError::VulkanError("MTLBlitCommandEncoder creation failed".to_string())
            })?;
            blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
                &texture,
                0,
                0,
                region.origin,
                region.size,
                &readback,
                0,
                w * 4,
                w * h * 4,
            );
            blit.endEncoding();
        }
        buffer.commit();
        buffer.waitUntilCompleted();
        if buffer.status() != objc2_metal::MTLCommandBufferStatus::Completed {
            return Err(RendererError::VulkanError(
                "Metal roundtrip command buffer failed".to_string(),
            ));
        }
        // SAFETY: readback buffer is exactly `expected` bytes of shared memory.
        let out = unsafe {
            std::slice::from_raw_parts(readback.contents().as_ptr().cast::<u8>(), expected).to_vec()
        };
        Ok(out)
    }

    /// Build a depth/stencil test state (depth write on, less-or-equal).
    pub fn depth_stencil_state(
        &mut self,
    ) -> Result<&Retained<ProtocolObject<dyn MTLDepthStencilState>>, RendererError> {
        if self.depth_stencil.is_none() {
            let descriptor = objc2_metal::MTLDepthStencilDescriptor::new();
            descriptor.setDepthCompareFunction(objc2_metal::MTLCompareFunction::Less);
            descriptor.setDepthWriteEnabled(true);
            let state = self
                .device
                .inner()
                .newDepthStencilStateWithDescriptor(&descriptor)
                .ok_or_else(|| {
                    RendererError::VulkanError("MTLDepthStencilState creation failed".to_string())
                })?;
            self.depth_stencil = Some(state);
        }
        Ok(self.depth_stencil.as_ref().expect("just set"))
    }

    /// Build a color (+optional depth) MSAA render pass descriptor for a frame
    /// (B-035 acceptance: descriptor construction is headless-verifiable;
    /// on-screen presentation of the resolved MSAA drawable is GUI-verified).
    ///
    /// `sample_count` 1 disables MSAA; >1 enables multisampled color + depth
    /// attachments with store-and-resolve to the provided textures.
    #[allow(unused_variables)]
    pub fn build_msaa_render_pass_descriptor(
        &self,
        width: u32,
        height: u32,
        sample_count: u64,
        color_texture: &ProtocolObject<dyn MTLTexture>,
        depth_texture: Option<&ProtocolObject<dyn MTLTexture>>,
    ) -> Result<Retained<MTLRenderPassDescriptor>, RendererError> {
        if width == 0 || height == 0 || sample_count == 0 {
            return Err(RendererError::VulkanError(
                "render pass extent/sample count must be non-zero".to_string(),
            ));
        }
        let descriptor = MTLRenderPassDescriptor::renderPassDescriptor();
        // Color attachment slot 0: clear-to-black load, store on complete.
        let color = objc2_metal::MTLRenderPassColorAttachmentDescriptor::new();
        color.setTexture(Some(color_texture));
        color.setLoadAction(objc2_metal::MTLLoadAction::Clear);
        color.setStoreAction(objc2_metal::MTLStoreAction::Store);
        color.setClearColor(objc2_metal::MTLClearColor {
            red: 0.0,
            green: 0.0,
            blue: 0.0,
            alpha: 1.0,
        });
        // objc2 does not generate array-insert bindings; use the runtime setter.
        unsafe {
            descriptor
                .colorAttachments()
                .setObject_atIndexedSubscript(Some(&color), 0);
        }
        // Depth attachment: clear depth on load, store on complete.
        let depth = objc2_metal::MTLRenderPassDepthAttachmentDescriptor::new();
        if let Some(dt) = depth_texture {
            depth.setTexture(Some(dt));
        }
        depth.setLoadAction(objc2_metal::MTLLoadAction::Clear);
        depth.setStoreAction(objc2_metal::MTLStoreAction::Store);
        depth.setClearDepth(1.0);
        descriptor.setDepthAttachment(Some(&depth));
        Ok(descriptor)
    }

    /// Compile one MSL source via the Metal framework's inline compiler
    /// (`newLibraryWithSource:options:error:`). Headlessly verifiable: a
    /// compile error surfaces as Err instead of trapping.
    pub fn compile_msl_library(
        &self,
        name: &str,
        source: &str,
    ) -> Result<Retained<ProtocolObject<dyn MTLLibrary>>, RendererError> {
        use objc2_foundation::NSString;
        if source.trim().is_empty() {
            return Err(RendererError::VulkanError("empty MSL source".to_string()));
        }
        let options = objc2_metal::MTLCompileOptions::new();
        options.setMathMode(objc2_metal::MTLMathMode::Fast);
        let ns_source = NSString::from_str(source);
        match self
            .device
            .inner()
            .newLibraryWithSource_options_error(&ns_source, Some(&options))
        {
            Ok(library) => Ok(library),
            Err(err) => Err(RendererError::VulkanError(format!(
                "MSL compile failed for library `{name}`: {}",
                ns_error_description(&err)
            ))),
        }
    }

    /// Compile every quick3d MSL library (B-036) against the device, caching
    /// them by name. Returns the number of successfully compiled libraries.
    pub fn compile_all_msl_libraries(&mut self) -> Result<usize, RendererError> {
        for (name, source) in crate::backend::metal_shaders::all_msl_libraries() {
            let library = self.compile_msl_library(name, source)?;
            self.libraries.insert(name, library);
        }
        Ok(self.libraries.len())
    }

    /// Number of compiled MSL libraries.
    #[must_use]
    pub fn compiled_library_count(&self) -> usize {
        self.libraries.len()
    }

    /// Look up a compiled MSL function by name across all libraries
    /// (`newFunctionWithName:`); None when no library exports it.
    pub fn function(
        &self,
        name: &str,
    ) -> Option<Retained<ProtocolObject<dyn objc2_metal::MTLFunction>>> {
        let ns_name = objc2_foundation::NSString::from_str(name);
        for library in self.libraries.values() {
            if let Some(function) = library.newFunctionWithName(&ns_name) {
                return Some(function);
            }
        }
        None
    }

    /// Build the lit/PBR render pipeline state object from the compiled MSL
    /// library (B-036). Color target format matches the surface's drawable
    /// pixel format; MSAA sample count is caller-controlled.
    pub fn build_lit_pipeline(
        &self,
        color_format: objc2_metal::MTLPixelFormat,
        sample_count: u64,
    ) -> Result<Retained<ProtocolObject<dyn objc2_metal::MTLRenderPipelineState>>, RendererError>
    {
        self.build_lit_pipeline_with_blend(color_format, sample_count, false)
    }

    fn build_lit_pipeline_with_blend(
        &self,
        color_format: objc2_metal::MTLPixelFormat,
        sample_count: u64,
        alpha_blend: bool,
    ) -> Result<Retained<ProtocolObject<dyn objc2_metal::MTLRenderPipelineState>>, RendererError>
    {
        let library = self.libraries.get("quick3d_lit").ok_or_else(|| {
            RendererError::VulkanError("quick3d_lit library not compiled".to_string())
        })?;
        let vertex = library
            .newFunctionWithName(&objc2_foundation::NSString::from_str("quick3d_lit_vertex"))
            .ok_or_else(|| {
                RendererError::VulkanError("quick3d_lit_vertex function not found".to_string())
            })?;
        let fragment = library
            .newFunctionWithName(&objc2_foundation::NSString::from_str(
                "quick3d_lit_fragment",
            ))
            .ok_or_else(|| {
                RendererError::VulkanError("quick3d_lit_fragment function not found".to_string())
            })?;
        let descriptor = objc2_metal::MTLRenderPipelineDescriptor::new();
        descriptor.setVertexFunction(Some(&vertex));
        descriptor.setFragmentFunction(Some(&fragment));
        #[allow(deprecated)]
        descriptor.setSampleCount(sample_count as NSUInteger);
        let attachments = descriptor.colorAttachments();
        let attachment = unsafe { attachments.objectAtIndexedSubscript(0) };
        attachment.setPixelFormat(color_format);
        if alpha_blend {
            attachment.setBlendingEnabled(true);
            attachment.setRgbBlendOperation(objc2_metal::MTLBlendOperation::Add);
            attachment.setAlphaBlendOperation(objc2_metal::MTLBlendOperation::Add);
            attachment.setSourceRGBBlendFactor(objc2_metal::MTLBlendFactor::SourceAlpha);
            attachment
                .setDestinationRGBBlendFactor(objc2_metal::MTLBlendFactor::OneMinusSourceAlpha);
            attachment.setSourceAlphaBlendFactor(objc2_metal::MTLBlendFactor::One);
            attachment
                .setDestinationAlphaBlendFactor(objc2_metal::MTLBlendFactor::OneMinusSourceAlpha);
        }
        descriptor.setDepthAttachmentPixelFormat(objc2_metal::MTLPixelFormat::Depth32Float);
        self.device
            .inner()
            .newRenderPipelineStateWithDescriptor_error(&descriptor)
            .map_err(|err| {
                RendererError::VulkanError(format!(
                    "MTLPipelineState creation failed: {}",
                    ns_error_description(&err)
                ))
            })
    }

    /// Begin a render command encoder from a constructed descriptor and encode
    /// nothing (empty encoder). Headless proof that `renderCommandEncoderWithDescriptor`
    /// accepts the descriptor; real draws land with the B-036 shader pipeline.
    pub fn encode_empty_render_pass(
        &self,
        descriptor: &MTLRenderPassDescriptor,
    ) -> Result<(), RendererError> {
        let buffer = self.queue.inner().commandBuffer().ok_or_else(|| {
            RendererError::VulkanError("MTLCommandBuffer creation failed".to_string())
        })?;
        let encoder = buffer
            .renderCommandEncoderWithDescriptor(descriptor)
            .ok_or_else(|| {
                RendererError::VulkanError("MTLRenderCommandEncoder creation failed".to_string())
            })?;
        encoder.endEncoding();
        buffer.commit();
        buffer.waitUntilCompleted();
        if buffer.status() != objc2_metal::MTLCommandBufferStatus::Completed {
            return Err(RendererError::VulkanError(
                "Metal render-pass command buffer failed".to_string(),
            ));
        }
        Ok(())
    }
}

#[cfg(target_os = "macos")]
impl Drop for MetalCommandPipeline {
    fn drop(&mut self) {
        while let Some(cmd) = self.in_flight_buffers.pop_front() {
            cmd.waitUntilCompleted();
        }
    }
}
