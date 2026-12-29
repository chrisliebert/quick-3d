// Copyright (C) 2016-2026 Chris Liebert
//! WebGPU advanced GPU subsystems (`B-166`):
//! 1. 4-bone GPU LBS skinning & glTF morph target SSBO delta accumulation (`@group(3) @binding(0..4)`).
//! 2. `draw_indexed_indirect` (with `multi_draw_indirect` capability check), compute frustum culling
//!    (`gpu_frustum_cull.comp.wgsl`), and standard `[0,1]` MAX-reduction Hi-Z occlusion culling
//!    (`hiz_downsample.comp.wgsl`).
//! 3. GPU compute particle, billboard, and ribbon emitters (`particle_update.comp.wgsl`,
//!    `particle.vert.wgsl`, `particle.frag.wgsl`, indirect draw, Alpha/Additive/OIT blending).
//! 4. `Heightfield` chunked LOD + multi-layer `TerrainSplatMap` upload helpers.
//! 5. Non-RT SH L2 Global Illumination probe volume (`gi_probe_update.comp.wgsl` compute bake +
//!    trilinear fragment sampling at `@group(3) @binding(5..6)`); RT bounce explicitly unsupported.

use std::collections::HashMap;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};

use crate::backend::BackendCapabilities;
use crate::backend::webgpu::resources::{align_up, create_buffer_init, webgpu_clip_matrix};
use crate::backend::webgpu::shaders;
use crate::common::{Mesh, MorphTarget, VertexSkinInfluence};
use crate::gi::{GiProbeGridConfig, GpuGiUniforms};
use crate::heightfield::{Heightfield, TerrainQuadtree, TerrainSplatMap};
use crate::particles::{
    DEFAULT_PARTICLES_PER_EMITTER, GpuParticle, GpuParticleComputeUniforms, GpuParticleEmitter,
    MAX_PARTICLE_EMITTERS, MAX_TOTAL_PARTICLES, ParticleBlendMode, ParticleEmitterConfig,
    ParticleEmitterId, ParticleRenderMode,
};
#[cfg(not(target_arch = "wasm32"))]
use crate::renderer::RendererError;
#[cfg(target_arch = "wasm32")]
use crate::renderer_wasm::RendererError;

const SH_C0: f32 = 0.282_094_8;
const SH_C1: f32 = 0.488_602_5;
const SH_C2_0: f32 = 1.092_548_4;
const SH_C2_1: f32 = 0.315_391_57;
const SH_C2_2: f32 = 0.546_274_2;

/// std430-aligned SH L2 irradiance probe matching `shaders/wgsl/gi_probe_update.comp.wgsl` (144 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuGiProbe {
    pub coeffs: [[f32; 4]; 9],
}

/// Explicit status message reporting that RT bounce GI is unavailable on core WebGPU.
pub const RT_BOUNCE_UNSUPPORTED_MSG: &str =
    "Hardware ray-traced GI bounce is unsupported on WebGPU core; using non-RT SH L2 compute probe bake.";

/// Maximum number of indirect cull objects preallocated before dynamic growth.
const INITIAL_CULL_CAPACITY: usize = 64;

/// GPU-side `SkinInfluence` matching `shaders/wgsl/vulkan.vert.wgsl` (32 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct GpuSkinInfluence {
    pub joints: [u32; 4],
    pub weights: [f32; 4],
}

/// GPU-side `MorphDelta` matching `shaders/wgsl/vulkan.vert.wgsl` (48 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct GpuMorphDelta {
    pub pos_delta: [f32; 4],
    pub norm_delta: [f32; 4],
    pub tan_delta: [f32; 4],
}

/// GPU-side `MorphParams` matching `shaders/wgsl/vulkan.vert.wgsl` (32 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct GpuMorphParams {
    /// `x` = target_count, `y` = vertex_count, `z` = vertex_offset, `w` = delta_base.
    pub params: [u32; 4],
    /// `x` = weight_base.
    pub extra: [u32; 4],
}

/// Per-object culling record matching `CullObject` in `shaders/wgsl/gpu_frustum_cull.comp.wgsl` (80 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct GpuCullObject {
    /// `xyz` = world sphere center, `w` = radius (`<= 0` skips sphere test).
    pub sphere_center_radius: [f32; 4],
    pub aabb_min: [f32; 4],
    pub aabb_max: [f32; 4],
    /// `[index_count, instance_count, first_index, base_vertex]`.
    pub cmd0: [u32; 4],
    /// `[first_instance, pass_bucket, bucket_base_slot, flags (bit0 = force_visible)]`.
    pub cmd1: [u32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
struct CullUniforms {
    view_proj: [[f32; 4]; 4],
    frustum_planes: [[f32; 4]; 6],
    /// `x` = width, `y` = height, `z` = mip_count, `w` = hiz_enabled (0/1).
    hiz_params: [f32; 4],
    /// `x` = object_count, `y` = max_commands, `z` = compact_mode (0/1), `w` = reserved.
    object_params: [u32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
struct HizParams {
    /// `xy` = src_size, `zw` = dst_size.
    src_dst: [u32; 4],
    /// `x` = mip_index (`0` = depth copy, `>0` = 2x2 MAX downsample).
    params: [u32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
struct ParticleViewUniforms {
    view_proj: [[f32; 4]; 4],
    camera_right: [f32; 4],
    camera_up: [f32; 4],
    camera_pos: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
struct GiBakeParams {
    sun_dir: [f32; 4],
    sun_color: [f32; 4],
    sky_color: [f32; 4],
    ground_color: [f32; 4],
    counts: [u32; 4],
}

// ============================================================================
// 1. 4-bone GPU LBS skinning & glTF morph targets
// ============================================================================

/// GPU skinning matrix palettes, per-vertex influences, and morph target delta storage.
pub struct WebGpuSkinMorphSystem {
    skin_palettes: Vec<Vec<Mat4>>,
    mesh_skin_index: Vec<usize>,
    mesh_influences: Vec<Option<Vec<GpuSkinInfluence>>>,
    mesh_morph_deltas: Vec<Option<(u32, u32, Vec<GpuMorphDelta>)>>, // (target_count, vertex_count, deltas)
    mesh_morph_weights: Vec<Vec<f32>>,

    pub skin_matrices_buf: wgpu::Buffer,
    pub skin_influences_buf: wgpu::Buffer,
    pub morph_params_ring: wgpu::Buffer,
    pub morph_deltas_buf: wgpu::Buffer,
    pub morph_weights_buf: wgpu::Buffer,
    skin_matrices_cap: usize,
    skin_influences_cap: usize,
    morph_deltas_cap: usize,
    morph_weights_cap: usize,
    morph_params_stride: usize,
    morph_params_cap: usize,
    dirty_static: bool,

    packed_mats: Vec<[[f32; 4]; 4]>,
    packed_infs: Vec<GpuSkinInfluence>,
    packed_deltas: Vec<GpuMorphDelta>,
    packed_weights: Vec<f32>,
    palette_offsets: Vec<(u32, u32)>,
    inf_offsets: Vec<u32>,
    morph_offsets: Vec<(u32, u32, u32, u32)>, // (target_count, vert_count, delta_base, weight_base)
}

impl WebGpuSkinMorphSystem {
    /// Allocate dummy 1-element buffers so unskinned/unmorphed frames pay zero overhead.
    #[must_use]
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let min_align = (device.limits().min_uniform_buffer_offset_alignment as usize).max(256);
        let morph_params_stride = align_up(std::mem::size_of::<GpuMorphParams>(), min_align);
        let morph_params_cap = 64usize;
        let skin_matrices_buf = create_buffer_init(
            device,
            queue,
            "quick3d-webgpu-skin-mats",
            bytemuck::bytes_of(&Mat4::IDENTITY.to_cols_array_2d()),
            wgpu::BufferUsages::STORAGE,
        );
        let skin_influences_buf = create_buffer_init(
            device,
            queue,
            "quick3d-webgpu-skin-infs",
            bytemuck::bytes_of(&GpuSkinInfluence::default()),
            wgpu::BufferUsages::STORAGE,
        );
        let morph_params_ring = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("quick3d-webgpu-morph-params-ring"),
            size: (morph_params_stride * morph_params_cap) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let morph_deltas_buf = create_buffer_init(
            device,
            queue,
            "quick3d-webgpu-morph-deltas",
            bytemuck::bytes_of(&GpuMorphDelta::default()),
            wgpu::BufferUsages::STORAGE,
        );
        let morph_weights_buf = create_buffer_init(
            device,
            queue,
            "quick3d-webgpu-morph-weights",
            bytemuck::cast_slice(&[0.0f32; 4]),
            wgpu::BufferUsages::STORAGE,
        );
        Self {
            skin_palettes: Vec::new(),
            mesh_skin_index: Vec::new(),
            mesh_influences: Vec::new(),
            mesh_morph_deltas: Vec::new(),
            mesh_morph_weights: Vec::new(),
            skin_matrices_buf,
            skin_influences_buf,
            morph_params_ring,
            morph_deltas_buf,
            morph_weights_buf,
            skin_matrices_cap: 1,
            skin_influences_cap: 1,
            morph_deltas_cap: 1,
            morph_weights_cap: 4,
            morph_params_stride,
            morph_params_cap,
            dirty_static: false,
            packed_mats: Vec::new(),
            packed_infs: Vec::new(),
            packed_deltas: Vec::new(),
            packed_weights: Vec::new(),
            palette_offsets: Vec::new(),
            inf_offsets: Vec::new(),
            morph_offsets: Vec::new(),
        }
    }

    pub fn set_mesh_skin_influences(&mut self, slot_idx: usize, influences: &[VertexSkinInfluence]) {
        if slot_idx >= self.mesh_influences.len() {
            self.mesh_influences.resize_with(slot_idx + 1, || None);
        }
        if influences.is_empty() {
            self.mesh_influences[slot_idx] = None;
        } else {
            let gpu: Vec<GpuSkinInfluence> = influences
                .iter()
                .map(|inf| GpuSkinInfluence {
                    joints: inf.joints.map(u32::from),
                    weights: inf.weights,
                })
                .collect();
            self.mesh_influences[slot_idx] = Some(gpu);
        }
        self.dirty_static = true;
    }

    pub fn set_skin_palette(&mut self, skin_index: usize, matrices: &[Mat4]) {
        if skin_index >= self.skin_palettes.len() {
            self.skin_palettes.resize_with(skin_index + 1, Vec::new);
        }
        self.skin_palettes[skin_index].clear();
        self.skin_palettes[skin_index].extend_from_slice(matrices);
        self.dirty_static = true;
    }

    pub fn set_mesh_skin_index(&mut self, slot_idx: usize, skin_index: usize) {
        if slot_idx >= self.mesh_skin_index.len() {
            self.mesh_skin_index.resize(slot_idx + 1, 0);
        }
        self.mesh_skin_index[slot_idx] = skin_index;
    }

    pub fn set_mesh_morph_targets(&mut self, slot_idx: usize, targets: &[MorphTarget]) {
        if slot_idx >= self.mesh_morph_deltas.len() {
            self.mesh_morph_deltas.resize_with(slot_idx + 1, || None);
        }
        if slot_idx >= self.mesh_morph_weights.len() {
            self.mesh_morph_weights.resize_with(slot_idx + 1, Vec::new);
        }
        if targets.is_empty() {
            self.mesh_morph_deltas[slot_idx] = None;
            self.mesh_morph_weights[slot_idx].clear();
            self.dirty_static = true;
            return;
        }
        let vertex_count = targets.iter().map(|t| t.deltas.len()).max().unwrap_or(0);
        let mut deltas = Vec::with_capacity(targets.len().saturating_mul(vertex_count));
        for target in targets {
            for v in 0..vertex_count {
                let d = target.deltas.get(v).copied();
                let p = d.map(|x| x.position).unwrap_or([0.0; 3]);
                let n = d.map(|x| x.normal).unwrap_or([0.0; 3]);
                let t = d.map(|x| x.tangent).unwrap_or([0.0; 3]);
                deltas.push(GpuMorphDelta {
                    pos_delta: [p[0], p[1], p[2], 0.0],
                    norm_delta: [n[0], n[1], n[2], 0.0],
                    tan_delta: [t[0], t[1], t[2], 0.0],
                });
            }
        }
        self.mesh_morph_deltas[slot_idx] = Some((targets.len() as u32, vertex_count as u32, deltas));
        if self.mesh_morph_weights[slot_idx].len() != targets.len() {
            self.mesh_morph_weights[slot_idx].resize(targets.len(), 0.0);
        }
        self.dirty_static = true;
    }

    pub fn set_morph_weights(&mut self, slot_idx: usize, weights: &[f32]) {
        if slot_idx >= self.mesh_morph_weights.len() {
            self.mesh_morph_weights.resize_with(slot_idx + 1, Vec::new);
        }
        self.mesh_morph_weights[slot_idx].clear();
        self.mesh_morph_weights[slot_idx].extend_from_slice(weights);
        self.dirty_static = true;
    }

    pub fn remove_mesh_slot(&mut self, slot_idx: usize) {
        if let Some(s) = self.mesh_influences.get_mut(slot_idx) {
            *s = None;
        }
        if let Some(s) = self.mesh_morph_deltas.get_mut(slot_idx) {
            *s = None;
        }
        if let Some(s) = self.mesh_morph_weights.get_mut(slot_idx) {
            s.clear();
        }
        self.dirty_static = true;
    }

    /// Pack active skin/morph buffers and populate the dynamic `MorphParams` ring.
    /// Returns `(reallocated, per_draw_metadata)` where each entry is `(normal_col_w, morph_dyn_offset)`.
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        draw_mesh_indices: &[usize],
    ) -> (bool, Vec<([f32; 3], u32)>) {
        let mut reallocated = false;

        if self.dirty_static {
            self.packed_mats.clear();
            self.palette_offsets.clear();
            for pal in &self.skin_palettes {
                let base = self.packed_mats.len() as u32;
                for m in pal {
                    self.packed_mats.push(m.to_cols_array_2d());
                }
                self.palette_offsets.push((base, pal.len() as u32));
            }
            if self.packed_mats.is_empty() {
                self.packed_mats.push(Mat4::IDENTITY.to_cols_array_2d());
            }
            if self.packed_mats.len() <= self.skin_matrices_cap {
                queue.write_buffer(
                    &self.skin_matrices_buf,
                    0,
                    bytemuck::cast_slice(&self.packed_mats),
                );
            } else {
                self.skin_matrices_buf = create_buffer_init(
                    device,
                    queue,
                    "quick3d-webgpu-skin-mats",
                    bytemuck::cast_slice(&self.packed_mats),
                    wgpu::BufferUsages::STORAGE,
                );
                self.skin_matrices_cap = self.packed_mats.len();
                reallocated = true;
            }

            self.packed_infs.clear();
            self.inf_offsets.clear();
            self.inf_offsets.resize(self.mesh_influences.len(), 0);
            for (slot, entry) in self.mesh_influences.iter().enumerate() {
                if let Some(infs) = entry {
                    self.inf_offsets[slot] = self.packed_infs.len() as u32;
                    self.packed_infs.extend_from_slice(infs);
                }
            }
            if self.packed_infs.is_empty() {
                self.packed_infs.push(GpuSkinInfluence::default());
            }
            if self.packed_infs.len() <= self.skin_influences_cap {
                queue.write_buffer(
                    &self.skin_influences_buf,
                    0,
                    bytemuck::cast_slice(&self.packed_infs),
                );
            } else {
                self.skin_influences_buf = create_buffer_init(
                    device,
                    queue,
                    "quick3d-webgpu-skin-infs",
                    bytemuck::cast_slice(&self.packed_infs),
                    wgpu::BufferUsages::STORAGE,
                );
                self.skin_influences_cap = self.packed_infs.len();
                reallocated = true;
            }

            self.packed_deltas.clear();
            self.packed_weights.clear();
            self.morph_offsets.clear();
            self.morph_offsets
                .resize(self.mesh_morph_deltas.len(), (0, 0, 0, 0));
            for (slot, entry) in self.mesh_morph_deltas.iter().enumerate() {
                if let Some((target_count, vert_count, deltas)) = entry {
                    let delta_base = self.packed_deltas.len() as u32;
                    let weight_base = self.packed_weights.len() as u32;
                    self.packed_deltas.extend_from_slice(deltas);
                    if let Some(weights) = self.mesh_morph_weights.get(slot) {
                        for t in 0..(*target_count as usize) {
                            self.packed_weights
                                .push(weights.get(t).copied().unwrap_or(0.0));
                        }
                    } else {
                        self.packed_weights
                            .resize(self.packed_weights.len() + (*target_count as usize), 0.0);
                    }
                    self.morph_offsets[slot] = (*target_count, *vert_count, delta_base, weight_base);
                }
            }
            if self.packed_deltas.is_empty() {
                self.packed_deltas.push(GpuMorphDelta::default());
            }
            if self.packed_weights.len() < 4 {
                self.packed_weights.resize(4, 0.0);
            }
            if self.packed_deltas.len() <= self.morph_deltas_cap {
                queue.write_buffer(
                    &self.morph_deltas_buf,
                    0,
                    bytemuck::cast_slice(&self.packed_deltas),
                );
            } else {
                self.morph_deltas_buf = create_buffer_init(
                    device,
                    queue,
                    "quick3d-webgpu-morph-deltas",
                    bytemuck::cast_slice(&self.packed_deltas),
                    wgpu::BufferUsages::STORAGE,
                );
                self.morph_deltas_cap = self.packed_deltas.len();
                reallocated = true;
            }
            if self.packed_weights.len() <= self.morph_weights_cap {
                queue.write_buffer(
                    &self.morph_weights_buf,
                    0,
                    bytemuck::cast_slice(&self.packed_weights),
                );
            } else {
                self.morph_weights_buf = create_buffer_init(
                    device,
                    queue,
                    "quick3d-webgpu-morph-weights",
                    bytemuck::cast_slice(&self.packed_weights),
                    wgpu::BufferUsages::STORAGE,
                );
                self.morph_weights_cap = self.packed_weights.len();
                reallocated = true;
            }
            self.dirty_static = false;
        }

        let needed = draw_mesh_indices.len().max(1);
        if needed > self.morph_params_cap {
            let mut cap = self.morph_params_cap.max(16);
            while cap < needed {
                cap *= 2;
            }
            self.morph_params_ring = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("quick3d-webgpu-morph-params-ring"),
                size: (self.morph_params_stride * cap) as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.morph_params_cap = cap;
            reallocated = true;
        }

        let mut staging = vec![0u8; draw_mesh_indices.len().max(1) * self.morph_params_stride];
        let mut meta = Vec::with_capacity(draw_mesh_indices.len());
        let mp_size = std::mem::size_of::<GpuMorphParams>();

        for (i, &mesh_idx) in draw_mesh_indices.iter().enumerate() {
            let skin_w = self.skin_meta_for(mesh_idx);
            let mp = self.morph_params_for(mesh_idx);
            let offset = i * self.morph_params_stride;
            staging[offset..offset + mp_size].copy_from_slice(bytemuck::bytes_of(&mp));
            meta.push((skin_w, offset as u32));
        }
        queue.write_buffer(&self.morph_params_ring, 0, &staging);
        (reallocated, meta)
    }

    fn skin_meta_for(&self, mesh_idx: usize) -> [f32; 3] {
        let has_inf = self
            .mesh_influences
            .get(mesh_idx)
            .and_then(Option::as_ref)
            .is_some();
        if !has_inf {
            return [0.0, 0.0, 0.0];
        }
        let skin_idx = self.mesh_skin_index.get(mesh_idx).copied().unwrap_or(0);
        let Some(&(pal_base, joint_count)) = self.palette_offsets.get(skin_idx) else {
            return [0.0, 0.0, 0.0];
        };
        if joint_count == 0 {
            return [0.0, 0.0, 0.0];
        }
        let inf_base = self.inf_offsets.get(mesh_idx).copied().unwrap_or(0);
        [(pal_base + 1) as f32, inf_base as f32, joint_count as f32]
    }

    fn morph_params_for(&self, mesh_idx: usize) -> GpuMorphParams {
        let Some(&(target_count, vert_count, delta_base, weight_base)) =
            self.morph_offsets.get(mesh_idx)
        else {
            return GpuMorphParams::default();
        };
        GpuMorphParams {
            params: [target_count, vert_count, 0, delta_base],
            extra: [weight_base, 0, 0, 0],
        }
    }

    #[inline]
    #[must_use]
    pub fn skin_palette_count(&self) -> usize {
        self.skin_palettes.len()
    }

    #[inline]
    #[must_use]
    pub fn has_skinned_meshes(&self) -> bool {
        self.mesh_influences.iter().any(Option::is_some)
    }

    #[inline]
    #[must_use]
    pub fn has_morph_targets(&self) -> bool {
        self.mesh_morph_deltas.iter().any(Option::is_some)
    }
}

// ============================================================================
// 2. Indirect draw, compute frustum culling & Hi-Z occlusion culling
// ============================================================================

/// Extract 6 normalized Gribb-Hartmann frustum planes for WebGPU clip space (`z in [0, 1]`).
#[must_use]
pub fn extract_frustum_planes_webgpu(vp: Mat4) -> [[f32; 4]; 6] {
    let r0 = vp.row(0);
    let r1 = vp.row(1);
    let r2 = vp.row(2);
    let r3 = vp.row(3);
    let raw = [
        r3 + r0, // left
        r3 - r0, // right
        r3 + r1, // bottom
        r3 - r1, // top
        r2,      // near (z >= 0)
        r3 - r2, // far (z <= w)
    ];
    raw.map(|p| {
        let len = p.truncate().length();
        if len > 1e-8 {
            (p / len).to_array()
        } else {
            [0.0, 0.0, 0.0, 1.0]
        }
    })
}

/// GPU compute frustum culling, Hi-Z occlusion pyramid, and indirect draw command buffers.
pub struct WebGpuGpuCullSystem {
    pub gpu_culling_enabled: bool,
    pub hiz_culling_enabled: bool,
    pub multi_draw_indirect: bool,
    compute_supported: bool,

    cull_bgl: Option<wgpu::BindGroupLayout>,
    cull_pipe: Option<wgpu::ComputePipeline>,
    hiz_bgl: Option<wgpu::BindGroupLayout>,
    hiz_pipe: Option<wgpu::ComputePipeline>,
    cull_ubo: wgpu::Buffer,
    hiz_ubo: wgpu::Buffer,
    pub objects_buf: wgpu::Buffer,
    pub commands_buf: wgpu::Buffer,
    pub draw_counts_buf: wgpu::Buffer,
    object_cap: usize,

    hiz_sampler: wgpu::Sampler,
    hiz_tex: wgpu::Texture,
    hiz_full_view: wgpu::TextureView,
    hiz_mip_views: Vec<wgpu::TextureView>,
    hiz_width: u32,
    hiz_height: u32,
    hiz_mip_count: u32,
    pub hiz_valid: bool,
    prev_vp: Mat4,
    pub prev_vp_valid: bool,
}

impl WebGpuGpuCullSystem {
    #[must_use]
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, caps: &BackendCapabilities) -> Self {
        let compute_supported = caps.compute && caps.storage_buffers;
        let hiz_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("quick3d-webgpu-hiz-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        let (hiz_tex, hiz_full_view, hiz_mip_views, hiz_mip_count) =
            create_hiz_pyramid(device, 1, 1, compute_supported);

        let cull_ubo = create_buffer_init(
            device,
            queue,
            "quick3d-webgpu-cull-ubo",
            bytemuck::bytes_of(&CullUniforms::default()),
            wgpu::BufferUsages::UNIFORM,
        );
        let hiz_ubo = create_buffer_init(
            device,
            queue,
            "quick3d-webgpu-hiz-ubo",
            bytemuck::bytes_of(&HizParams::default()),
            wgpu::BufferUsages::UNIFORM,
        );
        let object_cap = INITIAL_CULL_CAPACITY;
        let objects_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("quick3d-webgpu-cull-objects"),
            size: (object_cap * std::mem::size_of::<GpuCullObject>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let commands_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("quick3d-webgpu-indirect-commands"),
            size: (object_cap * 20) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let draw_counts_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("quick3d-webgpu-indirect-counts"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let (cull_bgl, cull_pipe, hiz_bgl, hiz_pipe) = if compute_supported {
            let cbgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("quick3d-webgpu-frustum-cull-bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: false },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 5,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::NonFiltering),
                        count: None,
                    },
                ],
            });
            let cmod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("quick3d-webgpu-frustum-cull-mod"),
                source: wgpu::ShaderSource::Wgsl(
                    shaders::wgsl_shader_source("gpu_frustum_cull.comp")
                        .unwrap_or("")
                        .into(),
                ),
            });
            let clayout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("quick3d-webgpu-frustum-cull-layout"),
                bind_group_layouts: &[Some(&cbgl)],
                immediate_size: 0,
            });
            let cpipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("quick3d-webgpu-frustum-cull-pipe"),
                layout: Some(&clayout),
                module: &cmod,
                entry_point: Some("cs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });

            let hbgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("quick3d-webgpu-hiz-bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: false },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: wgpu::TextureFormat::R32Float,
                            view_dimension: wgpu::TextureViewDimension::D2,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });
            let hmod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("quick3d-webgpu-hiz-mod"),
                source: wgpu::ShaderSource::Wgsl(
                    shaders::wgsl_shader_source("hiz_downsample.comp")
                        .unwrap_or("")
                        .into(),
                ),
            });
            let hlayout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("quick3d-webgpu-hiz-layout"),
                bind_group_layouts: &[Some(&hbgl)],
                immediate_size: 0,
            });
            let hpipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("quick3d-webgpu-hiz-pipe"),
                layout: Some(&hlayout),
                module: &hmod,
                entry_point: Some("cs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
            (Some(cbgl), Some(cpipe), Some(hbgl), Some(hpipe))
        } else {
            (None, None, None, None)
        };

        Self {
            gpu_culling_enabled: false,
            hiz_culling_enabled: false,
            multi_draw_indirect: caps.multi_draw_indirect,
            compute_supported,
            cull_bgl,
            cull_pipe,
            hiz_bgl,
            hiz_pipe,
            cull_ubo,
            hiz_ubo,
            objects_buf,
            commands_buf,
            draw_counts_buf,
            object_cap,
            hiz_sampler,
            hiz_tex,
            hiz_full_view,
            hiz_mip_views,
            hiz_width: 1,
            hiz_height: 1,
            hiz_mip_count,
            hiz_valid: false,
            prev_vp: Mat4::IDENTITY,
            prev_vp_valid: false,
        }
    }

    /// Invalidate both the Hi-Z pyramid and its previous-frame view-projection matrix.
    #[inline]
    pub fn invalidate_hiz(&mut self) {
        self.hiz_valid = false;
        self.prev_vp_valid = false;
    }

    pub fn is_active(&self) -> bool {
        self.gpu_culling_enabled && self.compute_supported && self.cull_pipe.is_some()
    }

    pub fn ensure_hiz_size(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        let w = width.max(1);
        let h = height.max(1);
        if self.hiz_width != w || self.hiz_height != h {
            let (tex, full, mips, count) = create_hiz_pyramid(device, w, h, self.compute_supported);
            self.hiz_tex = tex;
            self.hiz_full_view = full;
            self.hiz_mip_views = mips;
            self.hiz_width = w;
            self.hiz_height = h;
            self.hiz_mip_count = count;
            self.invalidate_hiz();
        }
    }

    fn ensure_object_capacity(&mut self, device: &wgpu::Device, needed: usize) {
        if needed <= self.object_cap {
            return;
        }
        let mut cap = self.object_cap.max(INITIAL_CULL_CAPACITY);
        while cap < needed {
            cap *= 2;
        }
        self.objects_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("quick3d-webgpu-cull-objects"),
            size: (cap * std::mem::size_of::<GpuCullObject>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.commands_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("quick3d-webgpu-indirect-commands"),
            size: (cap * 20) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.object_cap = cap;
    }

    /// Upload cull objects and dispatch `gpu_frustum_cull.comp.wgsl` (non-compacted slot-per-draw
    /// mode so `draw_indexed_indirect` works cleanly on all core WebGPU adapters without requiring
    /// `multi_draw_indirect_count`).
    pub fn encode_cull(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        proj: Mat4,
        view: Mat4,
        objects: &[GpuCullObject],
    ) -> bool {
        if !self.is_active() || objects.is_empty() {
            return false;
        }
        if self.cull_bgl.is_none() || self.cull_pipe.is_none() {
            return false;
        }
        self.ensure_object_capacity(device, objects.len());
        let (Some(bgl), Some(pipe)) = (&self.cull_bgl, &self.cull_pipe) else {
            return false;
        };
        queue.write_buffer(&self.objects_buf, 0, bytemuck::cast_slice(objects));
        queue.write_buffer(&self.draw_counts_buf, 0, bytemuck::cast_slice(&[0u32; 4]));

        let vp = webgpu_clip_matrix() * proj * view;
        let use_hiz = self.hiz_culling_enabled && self.hiz_valid && self.prev_vp_valid;
        let hiz_vp = if self.prev_vp_valid {
            self.prev_vp
        } else {
            vp
        };
        let ubo = CullUniforms {
            view_proj: hiz_vp.to_cols_array_2d(),
            frustum_planes: extract_frustum_planes_webgpu(vp),
            hiz_params: [
                self.hiz_width as f32,
                self.hiz_height as f32,
                self.hiz_mip_count as f32,
                if use_hiz { 1.0 } else { 0.0 },
            ],
            object_params: [objects.len() as u32, self.object_cap as u32, 0, 0],
        };
        queue.write_buffer(&self.cull_ubo, 0, bytemuck::bytes_of(&ubo));

        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("quick3d-webgpu-frustum-cull-bg"),
            layout: bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.cull_ubo.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.objects_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.commands_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.draw_counts_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&self.hiz_full_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::Sampler(&self.hiz_sampler),
                },
            ],
        });
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("quick3d-webgpu-gpu-frustum-cull"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(pipe);
        cpass.set_bind_group(0, &bg, &[]);
        cpass.dispatch_workgroups((objects.len() as u32).div_ceil(64), 1, 1);
        true
    }

    /// Build the standard `[0,1]` MAX-reduction Hi-Z pyramid from the completed depth buffer.
    pub fn encode_hiz_downsample(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        depth_view: &wgpu::TextureView,
        width: u32,
        height: u32,
        proj: Mat4,
        view: Mat4,
    ) {
        if !self.hiz_culling_enabled || !self.compute_supported {
            self.invalidate_hiz();
            return;
        }
        if self.hiz_bgl.is_none() || self.hiz_pipe.is_none() {
            return;
        }
        self.ensure_hiz_size(device, width, height);
        let (Some(bgl), Some(pipe)) = (&self.hiz_bgl, &self.hiz_pipe) else {
            return;
        };
        let mut src_w = self.hiz_width;
        let mut src_h = self.hiz_height;
        for mip in 0..(self.hiz_mip_count as usize) {
            let dst_w = if mip == 0 {
                self.hiz_width
            } else {
                (src_w / 2).max(1)
            };
            let dst_h = if mip == 0 {
                self.hiz_height
            } else {
                (src_h / 2).max(1)
            };
            let src_view = if mip == 0 {
                depth_view
            } else {
                &self.hiz_mip_views[mip - 1]
            };
            let dst_view = &self.hiz_mip_views[mip];
            queue.write_buffer(
                &self.hiz_ubo,
                0,
                bytemuck::bytes_of(&HizParams {
                    src_dst: [src_w, src_h, dst_w, dst_h],
                    params: [mip as u32, 0, 0, 0],
                }),
            );
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("quick3d-webgpu-hiz-bg"),
                layout: bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(src_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(dst_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.hiz_ubo.as_entire_binding(),
                    },
                ],
            });
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("quick3d-webgpu-hiz-pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(pipe);
            cpass.set_bind_group(0, &bg, &[]);
            cpass.dispatch_workgroups(dst_w.div_ceil(8), dst_h.div_ceil(8), 1);
            src_w = dst_w;
            src_h = dst_h;
        }
        self.hiz_valid = true;
        self.prev_vp = webgpu_clip_matrix() * proj * view;
        self.prev_vp_valid = true;
    }

    #[inline]
    #[must_use]
    pub fn hiz_mip_count(&self) -> u32 {
        self.hiz_mip_count
    }

    #[inline]
    #[must_use]
    pub fn command_offset_bytes(draw_idx: usize) -> u64 {
        (draw_idx as u64) * 20
    }
}

fn create_hiz_pyramid(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    allow_storage: bool,
) -> (wgpu::Texture, wgpu::TextureView, Vec<wgpu::TextureView>, u32) {
    let w = width.max(1);
    let h = height.max(1);
    let mip_count = (w.max(h) as f32).log2().floor() as u32 + 1;
    let mut usage = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST;
    if allow_storage {
        usage |= wgpu::TextureUsages::STORAGE_BINDING;
    }
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("quick3d-webgpu-hiz-pyramid"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: mip_count,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R32Float,
        usage,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let full_view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    let mut mip_views = Vec::with_capacity(mip_count as usize);
    for mip in 0..mip_count {
        mip_views.push(tex.create_view(&wgpu::TextureViewDescriptor {
            base_mip_level: mip,
            mip_level_count: Some(1),
            ..Default::default()
        }));
    }
    (tex, full_view, mip_views, mip_count)
}

// ============================================================================
// 3. GPU compute particle, billboard & ribbon emitters
// ============================================================================

struct EmitterSlot {
    id: usize,
    config: ParticleEmitterConfig,
    spawn_acc: f32,
    spawn_cursor: u32,
}

/// GPU compute particle emitter manager with indirect billboard/ribbon rendering.
pub struct WebGpuParticleSystem {
    pub enabled: bool,
    compute_supported: bool,
    emitters: Vec<Option<EmitterSlot>>,
    frame_counter: u32,

    emitters_buf: wgpu::Buffer,
    particles_buf: wgpu::Buffer,
    indirect_buf: wgpu::Buffer,
    alive_buf: wgpu::Buffer,
    compute_ubo: wgpu::Buffer,
    view_ubo: wgpu::Buffer,
    particle_cap: u32,

    update_bgl: Option<wgpu::BindGroupLayout>,
    update_pipe: Option<wgpu::ComputePipeline>,
    draw_bgl: wgpu::BindGroupLayout,
    draw_layout: wgpu::PipelineLayout,
    vert_mod: wgpu::ShaderModule,
    frag_mod: wgpu::ShaderModule,
    draw_pipes: HashMap<(wgpu::TextureFormat, u32, ParticleBlendMode), wgpu::RenderPipeline>,
}

impl WebGpuParticleSystem {
    #[must_use]
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, caps: &BackendCapabilities) -> Self {
        let compute_supported = caps.compute && caps.storage_buffers;
        let particle_cap = DEFAULT_PARTICLES_PER_EMITTER;

        let emitters_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("quick3d-webgpu-particle-emitters"),
            size: (MAX_PARTICLE_EMITTERS * std::mem::size_of::<GpuParticleEmitter>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let particles_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("quick3d-webgpu-particles"),
            size: (particle_cap as usize * std::mem::size_of::<GpuParticle>()) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let indirect_buf = create_buffer_init(
            device,
            queue,
            "quick3d-webgpu-particle-indirect",
            bytemuck::cast_slice(&[6u32, 0, 0, 0]),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
        );
        let alive_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("quick3d-webgpu-particle-alive"),
            size: (particle_cap as usize * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let compute_ubo = create_buffer_init(
            device,
            queue,
            "quick3d-webgpu-particle-compute-ubo",
            bytemuck::bytes_of(&GpuParticleComputeUniforms::default()),
            wgpu::BufferUsages::UNIFORM,
        );
        let view_ubo = create_buffer_init(
            device,
            queue,
            "quick3d-webgpu-particle-view-ubo",
            bytemuck::bytes_of(&ParticleViewUniforms::default()),
            wgpu::BufferUsages::UNIFORM,
        );

        let (update_bgl, update_pipe) = if compute_supported {
            let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("quick3d-webgpu-particle-update-bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });
            let mod_ = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("quick3d-webgpu-particle-update-mod"),
                source: wgpu::ShaderSource::Wgsl(
                    shaders::wgsl_shader_source("particle_update.comp")
                        .unwrap_or("")
                        .into(),
                ),
            });
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("quick3d-webgpu-particle-update-layout"),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });
            let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("quick3d-webgpu-particle-update-pipe"),
                layout: Some(&layout),
                module: &mod_,
                entry_point: Some("cs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
            (Some(bgl), Some(pipe))
        } else {
            (None, None)
        };

        let draw_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("quick3d-webgpu-particle-draw-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let draw_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("quick3d-webgpu-particle-draw-layout"),
            bind_group_layouts: &[Some(&draw_bgl)],
            immediate_size: 0,
        });
        let vert_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("quick3d-webgpu-particle-vert"),
            source: wgpu::ShaderSource::Wgsl(
                shaders::wgsl_shader_source("particle.vert")
                    .unwrap_or("")
                    .into(),
            ),
        });
        let frag_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("quick3d-webgpu-particle-frag"),
            source: wgpu::ShaderSource::Wgsl(
                shaders::wgsl_shader_source("particle.frag")
                    .unwrap_or("")
                    .into(),
            ),
        });

        Self {
            enabled: true,
            compute_supported,
            emitters: Vec::new(),
            frame_counter: 0,
            emitters_buf,
            particles_buf,
            indirect_buf,
            alive_buf,
            compute_ubo,
            view_ubo,
            particle_cap,
            update_bgl,
            update_pipe,
            draw_bgl,
            draw_layout,
            vert_mod,
            frag_mod,
            draw_pipes: HashMap::new(),
        }
    }

    pub fn add_emitter(&mut self, config: ParticleEmitterConfig) -> Option<ParticleEmitterId> {
        let live = self.emitters.iter().filter(|e| e.is_some()).count();
        if live >= MAX_PARTICLE_EMITTERS {
            return None;
        }
        let clamped = config.clamped();
        if let Some(pos) = self.emitters.iter().position(Option::is_none) {
            self.emitters[pos] = Some(EmitterSlot {
                id: pos,
                config: clamped,
                spawn_acc: 0.0,
                spawn_cursor: 0,
            });
            return Some(ParticleEmitterId(pos));
        }
        let id = self.emitters.len();
        self.emitters.push(Some(EmitterSlot {
            id,
            config: clamped,
            spawn_acc: 0.0,
            spawn_cursor: 0,
        }));
        Some(ParticleEmitterId(id))
    }

    pub fn remove_emitter(&mut self, id: ParticleEmitterId) -> bool {
        if let Some(slot) = self.emitters.get_mut(id.0) {
            if slot.take().is_some() {
                return true;
            }
        }
        false
    }

    pub fn set_emitter_config(
        &mut self,
        id: ParticleEmitterId,
        config: ParticleEmitterConfig,
    ) -> bool {
        if let Some(Some(slot)) = self.emitters.get_mut(id.0) {
            slot.config = config.clamped();
            return true;
        }
        false
    }

    #[inline]
    #[must_use]
    pub fn emitter_count(&self) -> usize {
        self.emitters.iter().filter(|e| e.is_some()).count()
    }

    fn ensure_particle_capacity(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        needed: u32,
    ) {
        let clamped = needed.clamp(1, MAX_TOTAL_PARTICLES);
        if clamped <= self.particle_cap {
            return;
        }
        let mut cap = self.particle_cap.max(DEFAULT_PARTICLES_PER_EMITTER);
        while cap < clamped {
            cap = (cap * 2).min(MAX_TOTAL_PARTICLES);
        }
        let new_particles_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("quick3d-webgpu-particles"),
            size: (cap as usize * std::mem::size_of::<GpuParticle>()) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let new_alive_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("quick3d-webgpu-particle-alive"),
            size: (cap as usize * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let copy_particles_bytes =
            (self.particle_cap as u64) * (std::mem::size_of::<GpuParticle>() as u64);
        if copy_particles_bytes > 0 {
            encoder.copy_buffer_to_buffer(
                &self.particles_buf,
                0,
                &new_particles_buf,
                0,
                copy_particles_bytes,
            );
        }
        let copy_alive_bytes = (self.particle_cap as u64) * 4;
        if copy_alive_bytes > 0 {
            encoder.copy_buffer_to_buffer(
                &self.alive_buf,
                0,
                &new_alive_buf,
                0,
                copy_alive_bytes,
            );
        }
        self.particles_buf = new_particles_buf;
        self.alive_buf = new_alive_buf;
        self.particle_cap = cap;
    }

    /// Encode GPU particle compute update and return `(has_active_emitters, uses_ribbon, blend_mode)`.
    pub fn encode_update(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        dt: f32,
    ) -> Option<(bool, ParticleBlendMode)> {
        if !self.enabled || !self.compute_supported {
            return None;
        }
        if self.update_bgl.is_none() || self.update_pipe.is_none() {
            return None;
        }
        let mut packed = Vec::new();
        let mut base = 0u32;
        let mut any_ribbon = false;
        let mut blend = ParticleBlendMode::Alpha;
        let step_dt = dt.clamp(0.0, 0.1);

        for slot in self.emitters.iter_mut().flatten() {
            let count = slot.config.max_particles.min(MAX_TOTAL_PARTICLES.saturating_sub(base));
            if count == 0 {
                continue;
            }
            let cursor = slot.spawn_cursor % count;
            if slot.config.enabled {
                slot.spawn_acc += slot.config.emit_rate * step_dt;
            }
            let spawn_budget = (slot.spawn_acc.floor().max(0.0) as u32).min(count);
            slot.spawn_acc = (slot.spawn_acc - spawn_budget as f32).max(0.0);
            slot.spawn_cursor = (cursor + spawn_budget) % count;
            if matches!(slot.config.mode, ParticleRenderMode::Ribbon) {
                any_ribbon = true;
            }
            blend = slot.config.blend_mode;
            let _ = slot.id;
            let cfg = &slot.config;
            packed.push(GpuParticleEmitter {
                pos_rate: [cfg.position[0], cfg.position[1], cfg.position[2], cfg.emit_rate],
                dir_spread: [cfg.direction[0], cfg.direction[1], cfg.direction[2], cfg.spread],
                gravity_pad: [cfg.gravity[0], cfg.gravity[1], cfg.gravity[2], cursor as f32],
                color_start: cfg.color_start,
                color_end: cfg.color_end,
                speed_life: [
                    cfg.speed_min,
                    cfg.speed_max,
                    cfg.lifetime_min,
                    cfg.lifetime_max,
                ],
                size_range: [cfg.size_start, cfg.size_end, base as f32, count as f32],
                meta: [
                    cfg.mode as u32,
                    cfg.blend_mode as u32,
                    u32::from(cfg.enabled),
                    spawn_budget,
                ],
            });
            base = base.saturating_add(count);
        }
        if packed.is_empty() || base == 0 {
            return None;
        }
        self.ensure_particle_capacity(device, encoder, base);
        let (Some(bgl), Some(pipe)) = (&self.update_bgl, &self.update_pipe) else {
            return None;
        };
        self.frame_counter = self.frame_counter.wrapping_add(1);

        queue.write_buffer(&self.emitters_buf, 0, bytemuck::cast_slice(&packed));
        queue.write_buffer(
            &self.indirect_buf,
            0,
            bytemuck::cast_slice(&[6u32, base, 0, 0]),
        );
        queue.write_buffer(
            &self.compute_ubo,
            0,
            bytemuck::bytes_of(&GpuParticleComputeUniforms {
                sim_params: [step_dt, 0.0, packed.len() as f32, base as f32],
                flags: [self.frame_counter, 1, 0, 0],
            }),
        );

        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("quick3d-webgpu-particle-update-bg"),
            layout: bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.compute_ubo.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.emitters_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.particles_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.indirect_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.alive_buf.as_entire_binding(),
                },
            ],
        });
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("quick3d-webgpu-particle-update"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(pipe);
        cpass.set_bind_group(0, &bg, &[]);
        cpass.dispatch_workgroups(base.div_ceil(64), 1, 1);
        Some((any_ribbon, blend))
    }

    fn get_or_create_draw_pipe(
        &mut self,
        device: &wgpu::Device,
        color_format: wgpu::TextureFormat,
        sample_count: u32,
        blend_mode: ParticleBlendMode,
    ) -> &wgpu::RenderPipeline {
        let key = (color_format, sample_count.max(1), blend_mode);
        self.draw_pipes.entry(key).or_insert_with(|| {
            let blend = match blend_mode {
                ParticleBlendMode::Additive => wgpu::BlendState {
                    color: wgpu::BlendComponent {
                        src_factor: wgpu::BlendFactor::SrcAlpha,
                        dst_factor: wgpu::BlendFactor::One,
                        operation: wgpu::BlendOperation::Add,
                    },
                    alpha: wgpu::BlendComponent {
                        src_factor: wgpu::BlendFactor::One,
                        dst_factor: wgpu::BlendFactor::One,
                        operation: wgpu::BlendOperation::Add,
                    },
                },
                ParticleBlendMode::Alpha | ParticleBlendMode::Oit => wgpu::BlendState::ALPHA_BLENDING,
            };
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("quick3d-webgpu-particle-draw-pipe"),
                layout: Some(&self.draw_layout),
                vertex: wgpu::VertexState {
                    module: &self.vert_mod,
                    entry_point: Some("vs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(wgpu::CompareFunction::LessEqual),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: sample_count.max(1),
                    mask: !0,
                    alpha_to_coverage_enabled: false,
                },
                fragment: Some(wgpu::FragmentState {
                    module: &self.frag_mod,
                    entry_point: Some("fs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: color_format,
                        blend: Some(blend),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        })
    }

    /// Encode indirect particle billboard/ribbon draw pass into the active HDR color target.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_draw(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        color_view: &wgpu::TextureView,
        resolve_target: Option<&wgpu::TextureView>,
        depth_view: &wgpu::TextureView,
        color_format: wgpu::TextureFormat,
        sample_count: u32,
        proj: Mat4,
        view: Mat4,
        camera_right: Vec3,
        camera_up: Vec3,
        camera_pos: Vec3,
        use_ribbon: bool,
        blend_mode: ParticleBlendMode,
    ) {
        let vp = webgpu_clip_matrix() * proj * view;
        queue.write_buffer(
            &self.view_ubo,
            0,
            bytemuck::bytes_of(&ParticleViewUniforms {
                view_proj: vp.to_cols_array_2d(),
                camera_right: [
                    camera_right.x,
                    camera_right.y,
                    camera_right.z,
                    if use_ribbon { 1.0 } else { 0.0 },
                ],
                camera_up: [camera_up.x, camera_up.y, camera_up.z, 0.0],
                camera_pos: [camera_pos.x, camera_pos.y, camera_pos.z, 1.0],
            }),
        );
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("quick3d-webgpu-particle-draw-bg"),
            layout: &self.draw_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.view_ubo.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.particles_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.alive_buf.as_entire_binding(),
                },
            ],
        });
        let pipe = self.get_or_create_draw_pipe(device, color_format, sample_count, blend_mode);
        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("quick3d-webgpu-particle-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: color_view,
                depth_slice: None,
                resolve_target,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        rpass.set_pipeline(pipe);
        rpass.set_bind_group(0, &bg, &[]);
        rpass.draw_indirect(&self.indirect_buf, 0);
    }
}

// ============================================================================
// 4. Heightfield chunked LOD + multi-layer texture splatting helper
// ============================================================================

/// Pack a [`TerrainSplatMap`] (up to 4 layers) into an RGBA8 GPU texture buffer.
#[must_use]
pub fn pack_splat_map_rgba8(splat: &TerrainSplatMap) -> Vec<u8> {
    let px_count = splat.width.saturating_mul(splat.height);
    let mut out = Vec::with_capacity(px_count * 4);
    for row in 0..splat.height {
        for col in 0..splat.width {
            let base = (row * splat.width + col) * splat.layer_count;
            let mut rgba = [0u8; 4];
            for (ch, slot) in rgba.iter_mut().enumerate() {
                let w = if ch < splat.layer_count {
                    splat.weights.get(base + ch).copied().unwrap_or(0.0)
                } else {
                    0.0
                };
                *slot = (w.clamp(0.0, 1.0) * 255.0).round() as u8;
            }
            out.extend_from_slice(&rgba);
        }
    }
    out
}

/// Build LOD-selected [`Heightfield`] chunk meshes with blended multi-layer splat tinting
/// suitable for direct upload into the WebGPU PBR backend (reusing `TerrainQuadtree` skirts).
#[must_use]
pub fn build_splatted_terrain_chunks(
    heightfield: &Heightfield,
    quadtree: &mut TerrainQuadtree,
    camera_pos: Vec3,
    splat_map: Option<&TerrainSplatMap>,
    layer_colors: &[[f32; 3]],
) -> Vec<(Mesh, [f32; 3])> {
    let selections = quadtree.select_chunk_lods(camera_pos);
    let mut out = Vec::with_capacity(selections.len());
    let hf_w = (heightfield.columns().saturating_sub(1)).max(1) as f32;
    let hf_h = (heightfield.rows().saturating_sub(1)).max(1) as f32;

    for (key, lod) in selections {
        let Some(chunk_idx) = quadtree.chunk_index(key.chunk_x, key.chunk_z) else {
            continue;
        };
        let Some(chunk) = quadtree.chunks.get(chunk_idx) else {
            continue;
        };
        let center_u = ((chunk.col_start + chunk.col_end) as f32 * 0.5) / hf_w;
        let center_v = ((chunk.row_start + chunk.row_end) as f32 * 0.5) / hf_h;
        let Some(mesh) = quadtree.build_chunk_mesh(heightfield, chunk_idx, lod) else {
            continue;
        };
        let tint = if let (Some(splat), false) = (splat_map, layer_colors.is_empty()) {
            let ws = splat.sample_weights(center_u, center_v);
            let mut rgb = [0.0f32; 3];
            for (li, &w) in ws.iter().enumerate() {
                if let Some(lc) = layer_colors.get(li) {
                    rgb[0] += lc[0] * w;
                    rgb[1] += lc[1] * w;
                    rgb[2] += lc[2] * w;
                }
            }
            rgb
        } else {
            [0.65, 0.72, 0.58]
        };
        out.push((mesh, tint));
    }
    out
}

// ============================================================================
// 5. Non-RT SH L2 Global Illumination Probe Volume
// ============================================================================

/// Non-RT SH L2 irradiance probe volume (`gi_probe_update.comp.wgsl` + fragment trilinear sampling).
/// Hardware RT bounce GI is explicitly unsupported on WebGPU core.
pub struct WebGpuGiProbeSystem {
    pub config: GiProbeGridConfig,
    compute_supported: bool,
    pub gi_ubo: wgpu::Buffer,
    pub probes_buf: wgpu::Buffer,
    bake_ubo: wgpu::Buffer,
    bake_bgl: Option<wgpu::BindGroupLayout>,
    bake_pipe: Option<wgpu::ComputePipeline>,
    probe_capacity: usize,
    frame_counter: u32,
    baked_once: bool,
}

impl WebGpuGiProbeSystem {
    #[must_use]
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, caps: &BackendCapabilities) -> Self {
        let config = GiProbeGridConfig::default().clamp_and_validate();
        let compute_supported = caps.compute && caps.storage_buffers;
        let probe_capacity = config.probe_count().max(1);

        let gi_ubo = create_buffer_init(
            device,
            queue,
            "quick3d-webgpu-gi-ubo",
            bytemuck::bytes_of(&config.to_gpu_uniforms(0)),
            wgpu::BufferUsages::UNIFORM,
        );
        let initial_probes = vec![GpuGiProbe::default(); probe_capacity];
        let probes_buf = create_buffer_init(
            device,
            queue,
            "quick3d-webgpu-gi-probes",
            bytemuck::cast_slice(&initial_probes),
            wgpu::BufferUsages::STORAGE,
        );
        let bake_ubo = create_buffer_init(
            device,
            queue,
            "quick3d-webgpu-gi-bake-ubo",
            bytemuck::bytes_of(&GiBakeParams::default()),
            wgpu::BufferUsages::UNIFORM,
        );

        let (bake_bgl, bake_pipe) = if compute_supported {
            let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("quick3d-webgpu-gi-bake-bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });
            let mod_ = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("quick3d-webgpu-gi-bake-mod"),
                source: wgpu::ShaderSource::Wgsl(
                    shaders::wgsl_shader_source("gi_probe_update.comp")
                        .unwrap_or("")
                        .into(),
                ),
            });
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("quick3d-webgpu-gi-bake-layout"),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });
            let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("quick3d-webgpu-gi-bake-pipe"),
                layout: Some(&layout),
                module: &mod_,
                entry_point: Some("cs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
            (Some(bgl), Some(pipe))
        } else {
            (None, None)
        };

        Self {
            config,
            compute_supported,
            gi_ubo,
            probes_buf,
            bake_ubo,
            bake_bgl,
            bake_pipe,
            probe_capacity,
            frame_counter: 0,
            baked_once: false,
        }
    }

    /// Hardware ray-traced bounce GI is unsupported on core WebGPU.
    #[inline]
    #[must_use]
    pub const fn is_rt_bounce_supported(&self) -> bool {
        false
    }

    /// Human-readable status explaining the non-RT SH L2 GI mode.
    #[inline]
    #[must_use]
    pub const fn rt_bounce_report(&self) -> &'static str {
        RT_BOUNCE_UNSUPPORTED_MSG
    }

    /// Update GI grid configuration; returns `true` when `probes_buf` was reallocated.
    pub fn set_config(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, config: GiProbeGridConfig) -> bool {
        self.config = config.clamp_and_validate();
        let needed = self.config.probe_count().max(1);
        let mut reallocated = false;
        if needed != self.probe_capacity {
            let empty = vec![GpuGiProbe::default(); needed];
            self.probes_buf = create_buffer_init(
                device,
                queue,
                "quick3d-webgpu-gi-probes",
                bytemuck::cast_slice(&empty),
                wgpu::BufferUsages::STORAGE,
            );
            self.probe_capacity = needed;
            self.baked_once = false;
            reallocated = true;
        }
        queue.write_buffer(
            &self.gi_ubo,
            0,
            bytemuck::bytes_of(&self.config.to_gpu_uniforms(self.frame_counter)),
        );
        reallocated
    }

    pub fn sync_uniforms(&self, queue: &wgpu::Queue) {
        queue.write_buffer(
            &self.gi_ubo,
            0,
            bytemuck::bytes_of(&self.config.to_gpu_uniforms(self.frame_counter)),
        );
    }

    /// Bake/update SH L2 probes via `gi_probe_update.comp.wgsl`, falling back to CPU Fibonacci
    /// integration when `!caps.compute`.
    #[allow(clippy::too_many_arguments)]
    pub fn bake(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        lights_buf: &wgpu::Buffer,
        light_count: u32,
        sun_dir: Vec3,
        sun_color: Vec3,
        sun_intensity: f32,
    ) -> Result<(), RendererError> {
        let count = self.config.probe_count();
        if count == 0 {
            return Ok(());
        }
        self.frame_counter = self.frame_counter.wrapping_add(1);
        self.sync_uniforms(queue);

        if let (true, Some(bgl), Some(pipe)) =
            (self.compute_supported, &self.bake_bgl, &self.bake_pipe)
        {
            let sd = if sun_dir.length_squared() > 1e-12 {
                sun_dir.normalize()
            } else {
                Vec3::new(0.3, 0.8, 0.4).normalize()
            };
            queue.write_buffer(
                &self.bake_ubo,
                0,
                bytemuck::bytes_of(&GiBakeParams {
                    sun_dir: [sd.x, sd.y, sd.z, sun_intensity.max(0.0)],
                    sun_color: [sun_color.x, sun_color.y, sun_color.z, 1.0],
                    sky_color: [0.45, 0.62, 0.85, 1.0],
                    ground_color: [0.28, 0.25, 0.21, 1.0],
                    counts: [light_count, 0, u32::from(self.baked_once), 0],
                }),
            );
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("quick3d-webgpu-gi-bake-bg"),
                layout: bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.gi_ubo.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.probes_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: lights_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.bake_ubo.as_entire_binding(),
                    },
                ],
            });
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("quick3d-webgpu-gi-bake-encoder"),
            });
            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("quick3d-webgpu-gi-bake-pass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(pipe);
                cpass.set_bind_group(0, &bg, &[]);
                cpass.dispatch_workgroups((count as u32).div_ceil(64), 1, 1);
            }
            queue.submit(std::iter::once(encoder.finish()));
            self.baked_once = true;
            return Ok(());
        }

        // Non-compute CPU fallback: integrate analytical sky/ground/sun SH L2 radiance.
        let ray_count = self.config.ray_count.clamp(8, 256);
        let weight = 4.0 * std::f32::consts::PI / ray_count as f32;
        let sd = if sun_dir.length_squared() > 1e-12 {
            sun_dir.normalize()
        } else {
            Vec3::new(0.3, 0.8, 0.4).normalize()
        };
        let mut probe = GpuGiProbe::default();
        let golden = std::f32::consts::PI * (3.0 - 5.0f32.sqrt());
        for r in 0..ray_count {
            let y = 1.0 - ((r as f32 + 0.5) / ray_count as f32) * 2.0;
            let rad_xz = (1.0 - y * y).max(0.0).sqrt();
            let theta = golden * r as f32;
            let dir = Vec3::new(theta.cos() * rad_xz, y, theta.sin() * rad_xz);
            let up = dir.y * 0.5 + 0.5;
            let sky = Vec3::new(0.45, 0.62, 0.85);
            let ground = Vec3::new(0.28, 0.25, 0.21);
            let sun_dot = dir.dot(sd).max(0.0);
            let rad = ground.lerp(sky, up)
                + sun_color * (sun_dot.powi(4) * sun_intensity.max(0.0) * 0.25);
            let basis = [
                SH_C0,
                SH_C1 * dir.y,
                SH_C1 * dir.z,
                SH_C1 * dir.x,
                SH_C2_0 * dir.x * dir.y,
                SH_C2_0 * dir.y * dir.z,
                SH_C2_1 * (3.0 * dir.z * dir.z - 1.0),
                SH_C2_0 * dir.x * dir.z,
                SH_C2_2 * (dir.x * dir.x - dir.y * dir.y),
            ];
            for (coeff, &b) in probe.coeffs.iter_mut().zip(&basis) {
                coeff[0] += rad.x * b * weight;
                coeff[1] += rad.y * b * weight;
                coeff[2] += rad.z * b * weight;
                coeff[3] = 1.0;
            }
        }
        let all = vec![probe; count];
        queue.write_buffer(&self.probes_buf, 0, bytemuck::cast_slice(&all));
        self.baked_once = true;
        Ok(())
    }

    #[inline]
    #[must_use]
    pub fn probe_count(&self) -> usize {
        self.config.probe_count()
    }
}

/// Ensure helper type re-export check for tests without duplicating GI uniform definitions.
#[allow(dead_code)]
fn _assert_gi_uniforms_size() {
    let _ = std::mem::size_of::<GpuGiUniforms>();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_b166_struct_sizes_and_alignment() {
        assert_eq!(std::mem::size_of::<GpuSkinInfluence>(), 32);
        assert_eq!(std::mem::size_of::<GpuMorphDelta>(), 48);
        assert_eq!(std::mem::size_of::<GpuMorphParams>(), 32);
        assert_eq!(std::mem::size_of::<GpuCullObject>(), 80);
        assert_eq!(std::mem::size_of::<GpuGiProbe>(), 144);
        assert_eq!(std::mem::size_of::<GpuGiUniforms>(), 64);
    }

    #[test]
    fn test_frustum_planes_classify_origin_inside() {
        let proj = Mat4::perspective_rh_gl(std::f32::consts::FRAC_PI_3, 16.0 / 9.0, 0.1, 100.0);
        let view = Mat4::look_at_rh(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO, Vec3::Y);
        let planes = extract_frustum_planes_webgpu(webgpu_clip_matrix() * proj * view);
        for p in planes {
            let dist = p[0] * 0.0 + p[1] * 0.0 + p[2] * 0.0 + p[3];
            assert!(dist > 0.0, "origin should be inside frustum plane {p:?}: {dist}");
        }
        // Behind camera should fail near plane.
        let behind = Vec3::new(0.0, 0.0, 10.0);
        let inside = planes
            .iter()
            .all(|p| p[0] * behind.x + p[1] * behind.y + p[2] * behind.z + p[3] >= 0.0);
        assert!(!inside, "point behind camera must be outside frustum");
    }

    #[test]
    fn test_terrain_splat_pack_and_chunk_build() {
        let heights = vec![0.0f32; 9 * 9];
        let hf = Heightfield::new(9, 9, 1.0, 1.0, [0.0; 3], heights).expect("valid heightfield");
        let mut qt = TerrainQuadtree::build(
            &hf,
            crate::heightfield::TerrainLodConfig {
                chunk_size: 4,
                ..Default::default()
            },
        );
        let mut splat = TerrainSplatMap::uniform(9, 9, 3).expect("valid splat");
        splat.set_weights(4, 4, &[1.0, 0.0, 0.0]);
        let rgba = pack_splat_map_rgba8(&splat);
        assert_eq!(rgba.len(), 9 * 9 * 4);
        assert_eq!(rgba[(4 * 9 + 4) * 4], 255);
        let chunks = build_splatted_terrain_chunks(
            &hf,
            &mut qt,
            Vec3::new(4.0, 10.0, 4.0),
            Some(&splat),
            &[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        );
        assert!(!chunks.is_empty(), "expected terrain chunks");
        for (mesh, _tint) in &chunks {
            assert!(!mesh.vertices.is_empty() && !mesh.indices.is_empty());
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn test_headless_b166_features_zero_validation_errors() {
        use crate::backend::RendererBackend;
        use crate::backend::webgpu::{WebGpuBackend, WebGpuConfig};
        use crate::camera::Camera;
        use crate::common::{MorphTargetDelta, Vertex8f32};
        use crate::renderer::MeshRenderInfo;
        use crate::scene::Scene;
        use crate::scenegraph::{CullBvh, SceneGraph};

        let Ok(mut backend) = pollster::block_on(WebGpuBackend::new_headless(
            64,
            64,
            WebGpuConfig {
                force_fallback_adapter: true,
                ..Default::default()
            },
        )) else {
            return;
        };

        assert!(!backend.is_gi_rt_bounce_supported());
        assert!(backend.gi_rt_bounce_report().contains("SH L2"));

        let tri = Mesh {
            name: "b166_tri".to_string(),
            vertices: vec![
                Vertex8f32 {
                    position: [-0.5, -0.5, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    texcoord: [0.0, 0.0],
                },
                Vertex8f32 {
                    position: [0.5, -0.5, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    texcoord: [1.0, 0.0],
                },
                Vertex8f32 {
                    position: [0.0, 0.5, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    texcoord: [0.5, 1.0],
                },
            ],
            indices: vec![0, 1, 2],
            lods: Vec::new(),
            material_index: 0,
            radius: 1.0,
            center: [0.0, 0.0, 0.0],
            matrix: std::cell::RefCell::new(Mat4::IDENTITY),
        };
        let scene = Scene {
            materials: Vec::new(),
            meshes: vec![tri.clone()],
            images: Vec::new(),
        };
        let mut graph = SceneGraph::new();
        graph.add_mesh_node("b166_tri", 0, Vec3::ZERO, 1.0, Mat4::IDENTITY);
        let mut bvh = CullBvh::build(&graph, 8);
        let mut cam = Camera::new(64.0, 64.0);
        cam.position = Vec3::new(0.0, 0.0, 2.5);
        cam.modelview_matrix = Mat4::look_at_rh(cam.position, Vec3::ZERO, Vec3::Y).to_cols_array_2d();

        let normal_cols = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
        backend
            .upsert_mesh_slot(0, true, &tri, Mat4::IDENTITY, normal_cols)
            .expect("upload mesh");

        // 1. 4-bone GPU skinning + morph target delta accumulation.
        let infs = vec![
            VertexSkinInfluence {
                joints: [0, 0, 0, 0],
                weights: [1.0, 0.0, 0.0, 0.0],
            };
            3
        ];
        backend.set_mesh_skin_influences(0, &infs).expect("skin infs");
        backend.set_skin_palette(0, &[Mat4::IDENTITY]).expect("skin pal");
        backend.set_mesh_skin_index(0, 0);
        let morph = MorphTarget::new(
            "lift",
            vec![
                MorphTargetDelta {
                    position: [0.0, 0.1, 0.0],
                    normal: [0.0, 0.0, 0.0],
                    tangent: [0.0, 0.0, 0.0],
                };
                3
            ],
        );
        backend
            .set_mesh_morph_targets(0, &[morph])
            .expect("morph targets");
        backend.set_morph_weights(0, &[0.5]).expect("morph weights");

        // 2. GPU compute frustum culling + Hi-Z occlusion culling + indirect draw.
        backend.set_gpu_culling_enabled(true);
        backend.set_hiz_culling_enabled(true);

        // 3. GPU compute particle emitters (billboard + ribbon).
        let eid = backend.add_particle_emitter(ParticleEmitterConfig {
            mode: ParticleRenderMode::Billboard,
            blend_mode: ParticleBlendMode::Additive,
            max_particles: 32,
            ..Default::default()
        });
        assert!(eid.is_some());
        assert_eq!(backend.particle_emitter_count(), 1);
        backend.set_particles_enabled(true);

        // 4. Non-RT SH L2 GI probe volume compute bake + trilinear sampling.
        backend.set_gi_grid_config(GiProbeGridConfig {
            dimensions: [2, 2, 2],
            enabled: true,
            intensity: 0.75,
            ray_count: 16,
            ..Default::default()
        });
        backend.set_gi_enabled(true);
        backend.bake_gi_probes().expect("bake GI probes");
        assert_eq!(backend.gi_probe_count(), 8);

        let info = MeshRenderInfo {
            first_index: 0,
            index_count: 3,
            texture_index: 0,
            material_index: None,
            alpha_mode: crate::common::AlphaMode::Opaque,
            double_sided: true,
            material_diffuse: [0.8, 0.8, 0.8, 0.0],
            alive: true,
            has_custom_buffers: false,
            lod_ranges: Vec::new(),
        };
        for frame in 0..2 {
            let (rgba, _stats) = backend
                .render_to_rgba(64, 64, &cam, &scene, &mut graph, &mut bvh, &[info.clone()])
                .expect("render B-166 frame");
            assert_eq!(rgba.len(), 64 * 64 * 4);
            let err = backend.take_last_error();
            assert!(
                err.is_none(),
                "B-166 frame {frame} produced GPU validation error: {err:?}"
            );
        }
    }
}
