// Copyright (C) 2016-2026 Chris Liebert
//! WebGPU environment systems (`B-164`): procedural/cubemap skybox, reflection probes
//! with Parallax Corrected Cubemaps (PCC), previous-frame SSR history targets, weighted
//! blended OIT (`Rgba16Float` + `R16Float`), clustered screen-space decals, and
//! `OverlayBatch` rendering (world grid, selection wireframes, always-on-top gizmos).

use std::collections::HashMap;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};

use crate::backend::BackendCapabilities;
use crate::backend::webgpu::lighting::{DEFAULT_DECAL_CAPACITY, MAX_DECALS, WebGpuDecalUniforms};
use crate::backend::webgpu::resources::{WebGpuMaterialUniforms, create_buffer_init};
use crate::backend::webgpu::shaders;
use crate::camera::Camera;
use crate::common::{AlphaMode, VertexPbr};
#[cfg(not(target_arch = "wasm32"))]
use crate::renderer::{OverlayBatch, OverlayVertex};
#[cfg(target_arch = "wasm32")]
use crate::renderer_wasm::{OverlayBatch, OverlayVertex};
use crate::scene::Scene;

/// Resolution of each baked reflection probe cubemap face (clamped to adapter limits).
pub const PROBE_FACE_SIZE: u32 = 128;

/// Cube face directions matching WebGPU/Vulkan cubemap layer order (`+X,-X,+Y,-Y,+Z,-Z`).
pub const PROBE_FACE_DIRS: [(Vec3, Vec3); 6] = [
    (Vec3::X, Vec3::NEG_Y),
    (Vec3::NEG_X, Vec3::NEG_Y),
    (Vec3::Y, Vec3::Z),
    (Vec3::NEG_Y, Vec3::NEG_Z),
    (Vec3::Z, Vec3::NEG_Y),
    (Vec3::NEG_Z, Vec3::NEG_Y),
];

/// Inline WGSL fullscreen composite shader resolving weighted blended OIT buffers.
pub const OIT_RESOLVE_WGSL: &str = r#"
@group(0) @binding(0) var oit_accum: texture_2d<f32>;
@group(0) @binding(1) var oit_reveal: texture_2d<f32>;
@group(0) @binding(2) var oit_sampler: sampler;

struct FsOut {
    @location(0) color: vec4<f32>,
}

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    let x = f32((vid << 1u) & 2u);
    let y = f32(vid & 2u);
    var out: VsOut;
    out.clip_pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, y);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> FsOut {
    let accum = textureSampleLevel(oit_accum, oit_sampler, in.uv, 0.0);
    let reveal = clamp(textureSampleLevel(oit_reveal, oit_sampler, in.uv, 0.0).r, 0.0, 1.0);
    let avg = accum.rgb / max(accum.a, 1e-5);
    var out: FsOut;
    out.color = vec4<f32>(max(avg, vec3<f32>(0.0)), 1.0 - reveal);
    return out;
}
"#;

/// Unit cube vertices and indices for the skybox pass (8 verts, 36 indices).
#[must_use]
pub fn skybox_cube_geometry() -> ([[f32; 3]; 8], [u32; 36]) {
    let verts = [
        [-1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0],
        [1.0, 1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0],
    ];
    let indices = [
        0, 1, 2, 2, 3, 0, // -Z
        5, 4, 7, 7, 6, 5, // +Z
        4, 0, 3, 3, 7, 4, // -X
        1, 5, 6, 6, 2, 1, // +X
        3, 2, 6, 6, 7, 3, // +Y
        4, 5, 1, 1, 0, 4, // -Y
    ];
    (verts, indices)
}

/// Uniform payload for `skybox.frag.wgsl`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct SkyboxParamsUniform {
    /// `x` = use_cubemap (0/1), `y` = sun_intensity, `zw` = reserved.
    pub params: [f32; 4],
}

/// Uniform payload for `overlay.vert.wgsl`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct OverlayUniforms {
    pub view_proj: [[f32; 4]; 4],
}

/// Portable oriented-box decal record usable on both native and `wasm32`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct WebGpuDecalRecord {
    pub transform: Mat4,
    pub albedo: [f32; 4],
    pub roughness: f32,
    pub roughness_blend: f32,
    pub normal_strength: f32,
    pub blend_mode: f32,
    pub edge_fade: f32,
    pub enabled: bool,
}

impl Default for WebGpuDecalRecord {
    fn default() -> Self {
        Self {
            transform: Mat4::IDENTITY,
            albedo: [1.0, 1.0, 1.0, 1.0],
            roughness: 0.85,
            roughness_blend: 0.0,
            normal_strength: 0.0,
            blend_mode: 0.0,
            edge_fade: 0.1,
            enabled: true,
        }
    }
}

impl WebGpuDecalRecord {
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn from_renderer(desc: crate::renderer::DecalDesc) -> Self {
        Self {
            transform: desc.transform,
            albedo: desc.albedo,
            roughness: desc.roughness,
            roughness_blend: desc.roughness_blend,
            normal_strength: desc.normal_strength,
            blend_mode: desc.blend_mode.as_shader_id(),
            edge_fade: desc.edge_fade,
            enabled: desc.enabled,
        }
    }

    #[must_use]
    pub fn to_uniforms(&self) -> WebGpuDecalUniforms {
        let center = self.transform.w_axis.truncate();
        let ex = self.transform.x_axis.truncate().length_squared();
        let ey = self.transform.y_axis.truncate().length_squared();
        let ez = self.transform.z_axis.truncate().length_squared();
        let radius = 0.5 * (ex + ey + ez).sqrt();
        let det = self.transform.determinant();
        if !self.enabled || det.abs() <= 1e-10 || !radius.is_finite() || radius <= 1e-6 {
            return WebGpuDecalUniforms::default();
        }
        let inv = self.transform.inverse();
        WebGpuDecalUniforms {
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
                self.blend_mode,
            ],
            bounds: [center.x, center.y, center.z, radius],
            extra: [self.edge_fade.clamp(0.0, 0.5), 0.0, 0.0, 0.0],
        }
    }
}

/// CPU-side table tracking up to [`MAX_DECALS`] clustered screen-space decals.
#[derive(Clone, Debug)]
pub struct WebGpuDecalTable {
    decals: Vec<Option<WebGpuDecalRecord>>,
    live: usize,
    pub enabled: bool,
    packed_scratch: Vec<WebGpuDecalUniforms>,
}

impl Default for WebGpuDecalTable {
    fn default() -> Self {
        Self {
            decals: vec![None; MAX_DECALS],
            live: 0,
            enabled: true,
            packed_scratch: Vec::with_capacity(DEFAULT_DECAL_CAPACITY),
        }
    }
}

impl WebGpuDecalTable {
    /// Add a decal and return its slot index, or `None` when full.
    pub fn add(&mut self, record: WebGpuDecalRecord) -> Option<usize> {
        let slot = self.decals.iter().position(Option::is_none)?;
        self.decals[slot] = Some(record);
        self.live += 1;
        Some(slot)
    }

    /// Remove a decal by slot index.
    pub fn remove(&mut self, id: usize) -> bool {
        match self.decals.get_mut(id) {
            Some(entry @ Some(_)) => {
                *entry = None;
                self.live -= 1;
                true
            }
            _ => false,
        }
    }

    /// Update a live decal's world transform.
    pub fn set_transform(&mut self, id: usize, transform: Mat4) -> bool {
        match self.decals.get_mut(id) {
            Some(Some(d)) => {
                d.transform = transform;
                true
            }
            _ => false,
        }
    }

    /// Number of live decals.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.live
    }

    /// Returns `true` if no decals are active.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.live == 0
    }

    /// Pack active decals into `packed_scratch` and return the slice + count.
    pub fn pack(&mut self) -> &[WebGpuDecalUniforms] {
        self.packed_scratch.clear();
        for d in self.decals.iter().flatten() {
            if self.packed_scratch.len() >= MAX_DECALS {
                break;
            }
            self.packed_scratch.push(d.to_uniforms());
        }
        &self.packed_scratch
    }
}

/// Build a 90-degree cubemap face camera without pitch clamping.
#[must_use]
pub fn probe_face_camera(position: Vec3, forward: Vec3, up: Vec3) -> Camera {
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
        fov_rad: std::f32::consts::FRAC_PI_2,
        near_plane: 0.1,
        far_plane: 500.0,
        aspect: 1.0,
        target_distance: 1.0,
        ortho_bounds: [-1.0, 1.0, -1.0, 1.0],
        is_ortho: false,
    }
}

/// A local reflection probe with optional proxy AABB bounds for PCC.
pub struct WebGpuReflectionProbe {
    pub id: usize,
    pub position: Vec3,
    pub radius: f32,
    pub aabb_min: Vec3,
    pub aabb_max: Vec3,
    pub parallax_corrected: bool,
    pub baked: bool,
    pub texture: wgpu::Texture,
    pub cube_view: wgpu::TextureView,
    pub face_views: [wgpu::TextureView; 6],
}

/// Registry managing baked reflection probes and PCC parameters.
pub struct WebGpuProbeSystem {
    pub probes: Vec<WebGpuReflectionProbe>,
    next_id: usize,
    pub face_size: u32,
    pub fallback_texture: wgpu::Texture,
    pub fallback_view: wgpu::TextureView,
    pub probe_depth_view: wgpu::TextureView,
    _probe_depth_tex: wgpu::Texture,
    pub supported: bool,
}

impl WebGpuProbeSystem {
    /// Initialize probe registry respecting `max_texture_array_layers >= 6`.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, caps: &BackendCapabilities) -> Self {
        let supported = device.limits().max_texture_array_layers >= 6;
        let face_size = PROBE_FACE_SIZE.min(caps.max_texture_dimension_2d.max(16));
        let (fallback_texture, fallback_view, _) =
            crate::backend::webgpu::textures::create_default_cubemap(device, queue);
        let probe_depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("quick3d-webgpu-probe-depth"),
            size: wgpu::Extent3d {
                width: face_size,
                height: face_size,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let probe_depth_view = probe_depth_tex.create_view(&wgpu::TextureViewDescriptor::default());
        Self {
            probes: Vec::new(),
            next_id: 1,
            face_size,
            fallback_texture,
            fallback_view,
            probe_depth_view,
            _probe_depth_tex: probe_depth_tex,
            supported,
        }
    }

    /// Add a reflection probe and return its stable numeric ID.
    pub fn add_probe(
        &mut self,
        device: &wgpu::Device,
        position: Vec3,
        radius: f32,
    ) -> Result<usize, String> {
        if !self.supported {
            return Err("WebGPU adapter lacks cubemap array layer support (need >= 6)".to_string());
        }
        let id = self.next_id;
        self.next_id += 1;
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("quick3d-webgpu-reflection-probe"),
            size: wgpu::Extent3d {
                width: self.face_size,
                height: self.face_size,
                depth_or_array_layers: 6,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: Some(wgpu::TextureViewDimension::Cube),
        });
        let cube_view = texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("quick3d-webgpu-probe-cube-view"),
            dimension: Some(wgpu::TextureViewDimension::Cube),
            ..Default::default()
        });
        let face_views = std::array::from_fn(|face| {
            texture.create_view(&wgpu::TextureViewDescriptor {
                label: Some("quick3d-webgpu-probe-face-view"),
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_array_layer: face as u32,
                array_layer_count: Some(1),
                ..Default::default()
            })
        });
        self.probes.push(WebGpuReflectionProbe {
            id,
            position,
            radius: radius.max(0.1),
            aabb_min: Vec3::ZERO,
            aabb_max: Vec3::ZERO,
            parallax_corrected: false,
            baked: false,
            texture,
            cube_view,
            face_views,
        });
        Ok(id)
    }

    /// Remove a probe by ID.
    pub fn remove_probe(&mut self, id: usize) -> bool {
        if let Some(pos) = self.probes.iter().position(|p| p.id == id) {
            self.probes.remove(pos);
            true
        } else {
            false
        }
    }

    /// Set proxy AABB bounds enabling Parallax Corrected Cubemaps (PCC) on this probe.
    pub fn set_bounds(&mut self, id: usize, aabb_min: Vec3, aabb_max: Vec3) -> bool {
        let Some(p) = self.probes.iter_mut().find(|p| p.id == id) else {
            return false;
        };
        let valid =
            aabb_max.x > aabb_min.x && aabb_max.y > aabb_min.y && aabb_max.z > aabb_min.z;
        p.aabb_min = aabb_min;
        p.aabb_max = aabb_max;
        p.parallax_corrected = valid;
        true
    }

    /// Query proxy AABB bounds for a probe.
    #[must_use]
    pub fn bounds(&self, id: usize) -> Option<(Vec3, Vec3)> {
        self.probes
            .iter()
            .find(|p| p.id == id && p.parallax_corrected)
            .map(|p| (p.aabb_min, p.aabb_max))
    }

    /// Select the nearest baked reflection probe to `camera_pos`.
    #[must_use]
    pub fn nearest_baked(&self, camera_pos: Vec3) -> Option<&WebGpuReflectionProbe> {
        self.probes
            .iter()
            .filter(|p| p.baked)
            .min_by(|a, b| {
                a.position
                    .distance_squared(camera_pos)
                    .total_cmp(&b.position.distance_squared(camera_pos))
            })
    }

    /// Active cubemap view for `@group(2) @binding(9)`.
    #[must_use]
    pub fn active_view(&self, camera_pos: Vec3) -> &wgpu::TextureView {
        self.nearest_baked(camera_pos)
            .map(|p| &p.cube_view)
            .unwrap_or(&self.fallback_view)
    }
}

/// Previous-frame color and depth history targets for screen-space reflections (SSR).
pub struct SsrHistoryTargets {
    pub width: u32,
    pub height: u32,
    pub color_format: wgpu::TextureFormat,
    pub color_texture: wgpu::Texture,
    pub color_view: wgpu::TextureView,
    pub depth_texture: wgpu::Texture,
    pub depth_view: wgpu::TextureView,
    pub valid: bool,
}

impl SsrHistoryTargets {
    /// Allocate history color + `Depth32Float` depth textures.
    #[must_use]
    pub fn new(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        color_format: wgpu::TextureFormat,
    ) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let color_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("quick3d-webgpu-ssr-history-color"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: color_format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let color_view = color_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let depth_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("quick3d-webgpu-ssr-history-depth"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let depth_view = depth_texture.create_view(&wgpu::TextureViewDescriptor::default());
        Self {
            width: w,
            height: h,
            color_format,
            color_texture,
            color_view,
            depth_texture,
            depth_view,
            valid: false,
        }
    }

    /// Returns `true` when existing targets match size and color format.
    #[inline]
    #[must_use]
    pub fn matches(&self, width: u32, height: u32, color_format: wgpu::TextureFormat) -> bool {
        self.width == width.max(1)
            && self.height == height.max(1)
            && self.color_format == color_format
    }

    /// Record a copy from the completed non-MSAA color & depth attachments into history.
    pub fn record_copy(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        src_color: &wgpu::Texture,
        src_depth: &wgpu::Texture,
    ) {
        let extent = wgpu::Extent3d {
            width: self.width,
            height: self.height,
            depth_or_array_layers: 1,
        };
        encoder.copy_texture_to_texture(
            src_color.as_image_copy(),
            self.color_texture.as_image_copy(),
            extent,
        );
        encoder.copy_texture_to_texture(
            src_depth.as_image_copy(),
            self.depth_texture.as_image_copy(),
            extent,
        );
        self.valid = true;
    }
}

/// Skybox pipeline and unit-cube mesh resources.
pub struct SkyboxResources {
    pub bgl: wgpu::BindGroupLayout,
    pub params_buffer: wgpu::Buffer,
    pub vertex_buffer: wgpu::Buffer,
    pub index_buffer: wgpu::Buffer,
    pub index_count: u32,
    vert_module: wgpu::ShaderModule,
    frag_module: wgpu::ShaderModule,
    pipeline_layout: wgpu::PipelineLayout,
    pipelines: HashMap<(wgpu::TextureFormat, u32), wgpu::RenderPipeline>,
}

impl SkyboxResources {
    /// Allocate skybox cube buffers and compile `skybox.{vert,frag}.wgsl`.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let (verts, indices) = skybox_cube_geometry();
        let vertex_buffer = create_buffer_init(
            device,
            queue,
            "quick3d-webgpu-skybox-vb",
            bytemuck::cast_slice(&verts),
            wgpu::BufferUsages::VERTEX,
        );
        let index_buffer = create_buffer_init(
            device,
            queue,
            "quick3d-webgpu-skybox-ib",
            bytemuck::cast_slice(&indices),
            wgpu::BufferUsages::INDEX,
        );
        let params_buffer = create_buffer_init(
            device,
            queue,
            "quick3d-webgpu-skybox-params",
            bytemuck::bytes_of(&SkyboxParamsUniform {
                params: [0.0, 1.0, 0.0, 0.0],
            }),
            wgpu::BufferUsages::UNIFORM,
        );
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("quick3d-webgpu-skybox-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::Cube,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("quick3d-webgpu-skybox-layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let vert_src = shaders::wgsl_shader_source("skybox.vert")
            .unwrap_or(include_str!("../../../shaders/wgsl/skybox.vert.wgsl"));
        let frag_src = shaders::wgsl_shader_source("skybox.frag")
            .unwrap_or(include_str!("../../../shaders/wgsl/skybox.frag.wgsl"));
        let vert_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("quick3d-webgpu-skybox-vert"),
            source: wgpu::ShaderSource::Wgsl(vert_src.into()),
        });
        let frag_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("quick3d-webgpu-skybox-frag"),
            source: wgpu::ShaderSource::Wgsl(frag_src.into()),
        });
        Self {
            bgl,
            params_buffer,
            vertex_buffer,
            index_buffer,
            index_count: indices.len() as u32,
            vert_module,
            frag_module,
            pipeline_layout,
            pipelines: HashMap::new(),
        }
    }

    /// Build a bind group targeting `frame_ubo` and the active skybox cubemap.
    #[must_use]
    pub fn create_bind_group(
        &self,
        device: &wgpu::Device,
        frame_ubo: &wgpu::Buffer,
        skybox_view: &wgpu::TextureView,
        skybox_sampler: &wgpu::Sampler,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("quick3d-webgpu-skybox-bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: frame_ubo.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.params_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(skybox_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(skybox_sampler),
                },
            ],
        })
    }

    /// Fetch or compile the skybox render pipeline for `(color_format, sample_count)`.
    pub fn get_or_create(
        &mut self,
        device: &wgpu::Device,
        color_format: wgpu::TextureFormat,
        sample_count: u32,
    ) -> &wgpu::RenderPipeline {
        let key = (color_format, sample_count.max(1));
        self.pipelines.entry(key).or_insert_with(|| {
            const ATTRS: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![0 => Float32x3];
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("quick3d-webgpu-skybox-pipeline"),
                layout: Some(&self.pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &self.vert_module,
                    entry_point: Some("vs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: 12,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &ATTRS,
                    })],
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    front_face: wgpu::FrontFace::Ccw,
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
                    count: key.1,
                    mask: !0,
                    alpha_to_coverage_enabled: false,
                },
                fragment: Some(wgpu::FragmentState {
                    module: &self.frag_module,
                    entry_point: Some("fs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: key.0,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        })
    }
}

/// Weighted blended OIT targets (`Rgba16Float` accum + `R16Float` revealage) and pipelines.
pub struct OitResources {
    pub width: u32,
    pub height: u32,
    pub accum_view: wgpu::TextureView,
    _accum_tex: wgpu::Texture,
    pub reveal_view: wgpu::TextureView,
    _reveal_tex: wgpu::Texture,
    pub resolve_bgl: wgpu::BindGroupLayout,
    pub resolve_bg: wgpu::BindGroup,
    pub resolve_sampler: wgpu::Sampler,
    oit_pipeline: wgpu::RenderPipeline,
    resolve_layout: wgpu::PipelineLayout,
    resolve_module: wgpu::ShaderModule,
    resolve_pipelines: HashMap<wgpu::TextureFormat, wgpu::RenderPipeline>,
    pub enabled: bool,
}

impl OitResources {
    /// Allocate OIT accumulation/revealage targets and compile OIT + resolve pipelines.
    pub fn new(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        lit_layout: &wgpu::PipelineLayout,
    ) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let (accum_tex, accum_view, reveal_tex, reveal_view) = Self::create_targets(device, w, h);
        let resolve_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("quick3d-webgpu-oit-sampler"),
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });
        let resolve_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("quick3d-webgpu-oit-resolve-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let resolve_bg = Self::build_resolve_bg(
            device,
            &resolve_bgl,
            &accum_view,
            &reveal_view,
            &resolve_sampler,
        );

        let vert_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("quick3d-webgpu-oit-vert"),
            source: wgpu::ShaderSource::Wgsl(shaders::lit_vertex_wgsl().into()),
        });
        let oit_frag_src = shaders::wgsl_shader_source("vulkan_oit.frag")
            .unwrap_or(include_str!("../../../shaders/wgsl/vulkan_oit.frag.wgsl"));
        let frag_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("quick3d-webgpu-oit-frag"),
            source: wgpu::ShaderSource::Wgsl(oit_frag_src.into()),
        });

        const VERT_ATTRS: [wgpu::VertexAttribute; 4] = wgpu::vertex_attr_array![
            0 => Float32x3,
            1 => Float32x3,
            2 => Float32x2,
            3 => Float32x4,
        ];
        const INST_ATTRS: [wgpu::VertexAttribute; 4] = wgpu::vertex_attr_array![
            4 => Float32x4,
            5 => Float32x4,
            6 => Float32x4,
            7 => Float32x4,
        ];
        let oit_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("quick3d-webgpu-oit-pipeline"),
            layout: Some(lit_layout),
            vertex: wgpu::VertexState {
                module: &vert_mod,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[
                    Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<VertexPbr>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &VERT_ATTRS,
                    }),
                    Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<[[f32; 4]; 4]>() as u64,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &INST_ATTRS,
                    }),
                ],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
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
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &frag_mod,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba16Float,
                        blend: Some(wgpu::BlendState {
                            color: wgpu::BlendComponent {
                                src_factor: wgpu::BlendFactor::One,
                                dst_factor: wgpu::BlendFactor::One,
                                operation: wgpu::BlendOperation::Add,
                            },
                            alpha: wgpu::BlendComponent {
                                src_factor: wgpu::BlendFactor::One,
                                dst_factor: wgpu::BlendFactor::One,
                                operation: wgpu::BlendOperation::Add,
                            },
                        }),
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::R16Float,
                        blend: Some(wgpu::BlendState {
                            color: wgpu::BlendComponent {
                                src_factor: wgpu::BlendFactor::Zero,
                                dst_factor: wgpu::BlendFactor::OneMinusSrc,
                                operation: wgpu::BlendOperation::Add,
                            },
                            alpha: wgpu::BlendComponent {
                                src_factor: wgpu::BlendFactor::Zero,
                                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                                operation: wgpu::BlendOperation::Add,
                            },
                        }),
                        write_mask: wgpu::ColorWrites::RED,
                    }),
                ],
            }),
            multiview_mask: None,
            cache: None,
        });

        let resolve_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("quick3d-webgpu-oit-resolve-layout"),
            bind_group_layouts: &[Some(&resolve_bgl)],
            immediate_size: 0,
        });
        let resolve_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("quick3d-webgpu-oit-resolve-mod"),
            source: wgpu::ShaderSource::Wgsl(OIT_RESOLVE_WGSL.into()),
        });

        Self {
            width: w,
            height: h,
            accum_view,
            _accum_tex: accum_tex,
            reveal_view,
            _reveal_tex: reveal_tex,
            resolve_bgl,
            resolve_bg,
            resolve_sampler,
            oit_pipeline,
            resolve_layout,
            resolve_module,
            resolve_pipelines: HashMap::new(),
            enabled: false,
        }
    }

    fn create_targets(
        device: &wgpu::Device,
        w: u32,
        h: u32,
    ) -> (wgpu::Texture, wgpu::TextureView, wgpu::Texture, wgpu::TextureView) {
        let accum_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("quick3d-webgpu-oit-accum"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let accum_view = accum_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let reveal_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("quick3d-webgpu-oit-reveal"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let reveal_view = reveal_tex.create_view(&wgpu::TextureViewDescriptor::default());
        (accum_tex, accum_view, reveal_tex, reveal_view)
    }

    fn build_resolve_bg(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        accum_view: &wgpu::TextureView,
        reveal_view: &wgpu::TextureView,
        sampler: &wgpu::Sampler,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("quick3d-webgpu-oit-resolve-bg"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(accum_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(reveal_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
            ],
        })
    }

    /// Resize OIT render targets if viewport dimensions changed.
    pub fn ensure_size(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        let w = width.max(1);
        let h = height.max(1);
        if self.width == w && self.height == h {
            return;
        }
        let (accum_tex, accum_view, reveal_tex, reveal_view) = Self::create_targets(device, w, h);
        self.resolve_bg = Self::build_resolve_bg(
            device,
            &self.resolve_bgl,
            &accum_view,
            &reveal_view,
            &self.resolve_sampler,
        );
        self.width = w;
        self.height = h;
        self._accum_tex = accum_tex;
        self.accum_view = accum_view;
        self._reveal_tex = reveal_tex;
        self.reveal_view = reveal_view;
    }

    /// Pipeline used to accumulate transparent meshes into `(accum, reveal)`.
    #[inline]
    #[must_use]
    pub fn accumulate_pipeline(&self) -> &wgpu::RenderPipeline {
        &self.oit_pipeline
    }

    /// Fetch or build the fullscreen OIT resolve pipeline targeting `color_format`.
    pub fn resolve_pipeline(
        &mut self,
        device: &wgpu::Device,
        color_format: wgpu::TextureFormat,
    ) -> &wgpu::RenderPipeline {
        self.resolve_pipelines.entry(color_format).or_insert_with(|| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("quick3d-webgpu-oit-resolve-pipeline"),
                layout: Some(&self.resolve_layout),
                vertex: wgpu::VertexState {
                    module: &self.resolve_module,
                    entry_point: Some("vs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &self.resolve_module,
                    entry_point: Some("fs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: color_format,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        })
    }
}

/// Overlay rendering pipelines (grid, selection wireframes, always-on-top gizmos).
pub struct OverlayResources {
    ubo_buffer: wgpu::Buffer,
    bg: wgpu::BindGroup,
    pipeline_layout: wgpu::PipelineLayout,
    vert_module: wgpu::ShaderModule,
    frag_module: wgpu::ShaderModule,
    vertex_buffer: wgpu::Buffer,
    vertex_capacity: usize,
    scratch: Vec<OverlayVertex>,
    depth_line_pipelines: HashMap<(wgpu::TextureFormat, u32), wgpu::RenderPipeline>,
    xray_line_pipelines: HashMap<(wgpu::TextureFormat, u32), wgpu::RenderPipeline>,
    xray_tri_pipelines: HashMap<(wgpu::TextureFormat, u32), wgpu::RenderPipeline>,
}

impl OverlayResources {
    /// Allocate overlay uniform/vertex buffers and compile `overlay.{vert,frag}.wgsl`.
    pub fn new(device: &wgpu::Device) -> Self {
        let ubo_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("quick3d-webgpu-overlay-ubo"),
            size: std::mem::size_of::<OverlayUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("quick3d-webgpu-overlay-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("quick3d-webgpu-overlay-bg"),
            layout: &bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: ubo_buffer.as_entire_binding(),
            }],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("quick3d-webgpu-overlay-layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let vert_src = shaders::wgsl_shader_source("overlay.vert")
            .unwrap_or(include_str!("../../../shaders/wgsl/overlay.vert.wgsl"));
        let frag_src = shaders::wgsl_shader_source("overlay.frag")
            .unwrap_or(include_str!("../../../shaders/wgsl/overlay.frag.wgsl"));
        let vert_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("quick3d-webgpu-overlay-vert"),
            source: wgpu::ShaderSource::Wgsl(vert_src.into()),
        });
        let frag_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("quick3d-webgpu-overlay-frag"),
            source: wgpu::ShaderSource::Wgsl(frag_src.into()),
        });
        let vertex_capacity = 4096;
        let vertex_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("quick3d-webgpu-overlay-vb"),
            size: (vertex_capacity * std::mem::size_of::<OverlayVertex>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            ubo_buffer,
            bg,
            pipeline_layout,
            vert_module,
            frag_module,
            vertex_buffer,
            vertex_capacity,
            scratch: Vec::new(),
            depth_line_pipelines: HashMap::new(),
            xray_line_pipelines: HashMap::new(),
            xray_tri_pipelines: HashMap::new(),
        }
    }

    fn build_pipeline(
        &self,
        device: &wgpu::Device,
        label: &str,
        topology: wgpu::PrimitiveTopology,
        depth_compare: wgpu::CompareFunction,
        color_format: wgpu::TextureFormat,
        sample_count: u32,
    ) -> wgpu::RenderPipeline {
        const ATTRS: [wgpu::VertexAttribute; 2] = wgpu::vertex_attr_array![
            0 => Float32x3,
            1 => Float32x4,
        ];
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(&self.pipeline_layout),
            vertex: wgpu::VertexState {
                module: &self.vert_module,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<OverlayVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &ATTRS,
                })],
            },
            primitive: wgpu::PrimitiveState {
                topology,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(false),
                depth_compare: Some(depth_compare),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: sample_count,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            fragment: Some(wgpu::FragmentState {
                module: &self.frag_module,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        })
    }

    /// Build vertex payload `[depth_lines | selection_wireframes | gizmo_lines | gizmo_tris]`,
    /// upload it, and return `(depth_line_count, gizmo_line_start, gizmo_line_count, gizmo_tri_start, gizmo_tri_count)`.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: &Camera,
        batch: &OverlayBatch,
        selected_indices: &[usize],
        scene: &Scene,
        mesh_models: &[Option<Mat4>],
    ) -> Option<(u32, u32, u32, u32, u32)> {
        if batch.is_empty() && selected_indices.is_empty() {
            return None;
        }
        self.scratch.clear();
        self.scratch.extend_from_slice(&batch.depth_lines);
        if !selected_indices.is_empty() {
            let mut tmp = OverlayBatch::new();
            for &idx in selected_indices {
                if let (Some(mesh), Some(Some(model))) = (scene.meshes.get(idx), mesh_models.get(idx))
                {
                    tmp.add_mesh_wireframe(mesh, *model, [1.0, 0.72, 0.15, 0.95]);
                }
            }
            self.scratch.extend_from_slice(&tmp.depth_lines);
        }
        let depth_line_count = self.scratch.len() as u32;
        let gizmo_line_start = self.scratch.len() as u32;
        self.scratch.extend_from_slice(&batch.gizmo_lines);
        let gizmo_line_count = batch.gizmo_lines.len() as u32;
        let gizmo_tri_start = self.scratch.len() as u32;
        self.scratch.extend_from_slice(&batch.gizmo_tris);
        let gizmo_tri_count = batch.gizmo_tris.len() as u32;

        let total = self.scratch.len();
        if total == 0 {
            return None;
        }
        if total > self.vertex_capacity {
            let new_cap = total.next_power_of_two().max(4096);
            self.vertex_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("quick3d-webgpu-overlay-vb"),
                size: (new_cap * std::mem::size_of::<OverlayVertex>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.vertex_capacity = new_cap;
        }
        queue.write_buffer(
            &self.vertex_buffer,
            0,
            bytemuck::cast_slice(&self.scratch),
        );
        let vp = Mat4::from_cols_array_2d(&camera.projection_matrix)
            * Mat4::from_cols_array_2d(&camera.modelview_matrix);
        queue.write_buffer(
            &self.ubo_buffer,
            0,
            bytemuck::bytes_of(&OverlayUniforms {
                view_proj: vp.to_cols_array_2d(),
            }),
        );
        Some((
            depth_line_count,
            gizmo_line_start,
            gizmo_line_count,
            gizmo_tri_start,
            gizmo_tri_count,
        ))
    }

    /// Ensure pipelines for `(color_format, sample_count)` are cached before borrowing them in a pass.
    pub fn ensure_pipelines(
        &mut self,
        device: &wgpu::Device,
        color_format: wgpu::TextureFormat,
        sample_count: u32,
    ) {
        let key = (color_format, sample_count.max(1));
        if !self.depth_line_pipelines.contains_key(&key) {
            let p = self.build_pipeline(
                device,
                "quick3d-webgpu-overlay-depth-line",
                wgpu::PrimitiveTopology::LineList,
                wgpu::CompareFunction::LessEqual,
                key.0,
                key.1,
            );
            self.depth_line_pipelines.insert(key, p);
        }
        if !self.xray_line_pipelines.contains_key(&key) {
            let p = self.build_pipeline(
                device,
                "quick3d-webgpu-overlay-xray-line",
                wgpu::PrimitiveTopology::LineList,
                wgpu::CompareFunction::Always,
                key.0,
                key.1,
            );
            self.xray_line_pipelines.insert(key, p);
        }
        if !self.xray_tri_pipelines.contains_key(&key) {
            let p = self.build_pipeline(
                device,
                "quick3d-webgpu-overlay-xray-tri",
                wgpu::PrimitiveTopology::TriangleList,
                wgpu::CompareFunction::Always,
                key.0,
                key.1,
            );
            self.xray_tri_pipelines.insert(key, p);
        }
    }

    /// Record overlay draw commands into an active render pass.
    pub fn draw<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        color_format: wgpu::TextureFormat,
        sample_count: u32,
        counts: (u32, u32, u32, u32, u32),
    ) {
        let key = (color_format, sample_count.max(1));
        let (depth_n, gline_start, gline_n, gtri_start, gtri_n) = counts;
        pass.set_bind_group(0, &self.bg, &[]);
        pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
        if depth_n > 0 {
            if let Some(p) = self.depth_line_pipelines.get(&key) {
                pass.set_pipeline(p);
                pass.draw(0..depth_n, 0..1);
            }
        }
        if gtri_n > 0 {
            if let Some(p) = self.xray_tri_pipelines.get(&key) {
                pass.set_pipeline(p);
                pass.draw(gtri_start..gtri_start + gtri_n, 0..1);
            }
        }
        if gline_n > 0 {
            if let Some(p) = self.xray_line_pipelines.get(&key) {
                pass.set_pipeline(p);
                pass.draw(gline_start..gline_start + gline_n, 0..1);
            }
        }
    }
}

/// Helper matching `MaterialUniforms` size check (keeps import used cleanly across targets).
#[allow(dead_code)]
pub(crate) fn _check_material_ubo_size() -> usize {
    std::mem::size_of::<WebGpuMaterialUniforms>()
}

/// Helper computing whether a mesh uses alpha blending.
#[allow(dead_code)]
pub(crate) fn _is_alpha_blend(mode: AlphaMode) -> bool {
    matches!(mode, AlphaMode::Blend)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_oit_resolve_wgsl_validates_with_naga() {
        let info = shaders::validate_wgsl_module("oit_resolve.wgsl", OIT_RESOLVE_WGSL);
        assert!(info.is_ok(), "OIT resolve WGSL failed validation: {info:?}");
    }

    #[test]
    fn test_skybox_cube_geometry_valid() {
        let (verts, indices) = skybox_cube_geometry();
        assert_eq!(verts.len(), 8);
        assert_eq!(indices.len(), 36);
        assert!(indices.iter().all(|&i| (i as usize) < verts.len()));
    }

    #[test]
    fn test_decal_table_pack_and_bounds() {
        let mut table = WebGpuDecalTable::default();
        let id = table
            .add(WebGpuDecalRecord {
                transform: Mat4::from_scale_rotation_translation(
                    Vec3::new(2.0, 2.0, 2.0),
                    glam::Quat::IDENTITY,
                    Vec3::new(1.0, 2.0, 3.0),
                ),
                albedo: [0.8, 0.2, 0.1, 0.9],
                ..Default::default()
            })
            .expect("insert decal");
        assert_eq!(table.len(), 1);
        let packed = table.pack();
        assert_eq!(packed.len(), 1);
        assert!((packed[0].bounds[0] - 1.0).abs() < 1e-5);
        assert!((packed[0].bounds[3] - 3.0f32.sqrt()).abs() < 1e-5);
        assert!(table.remove(id));
        assert!(table.is_empty());
    }
}
