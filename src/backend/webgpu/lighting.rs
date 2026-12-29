// Copyright (C) 2016-2026 Chris Liebert
//! WebGPU lighting, cascaded directional shadows (CSM), local-light cube-array
//! shadows, dynamic light SSBO, Forward3D compute froxel culling, and area lights (`B-163`).

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3, Vec4};

use crate::backend::BackendCapabilities;
use crate::backend::webgpu::resources::{
    MAX_WEBGPU_DIRECTIONAL_LIGHTS, WebGpuDirectionalLightUniforms, WebGpuDrawUniforms,
    WebGpuFrameUniforms, create_buffer_init,
};
use crate::backend::webgpu::shaders;
use crate::camera::Camera;
use crate::common::BoundingSphere;

/// Maximum directional lights supported by `WebGpuFrameUniforms` and WGSL shaders.
pub const MAX_DIRECTIONAL_LIGHTS: usize = MAX_WEBGPU_DIRECTIONAL_LIGHTS;
/// Maximum directional shadow cascades (`texture_depth_2d_array`).
pub const MAX_SHADOW_CASCADES: usize = 3;
/// Preferred resolution per directional shadow cascade (clamped to adapter limits).
pub const DEFAULT_SHADOW_MAP_SIZE: u32 = 2048;
/// Preferred resolution per local-light cube-array shadow face (clamped to adapter limits).
pub const DEFAULT_LOCAL_SHADOW_MAP_SIZE: u32 = 512;
/// Maximum local lights tracked in `WebGpuFrameUniforms::local_shadows`.
pub const MAX_LOCAL_SHADOW_LIGHTS: usize = 16;
/// Default initial capacity of the dynamic local light SSBO.
pub const DEFAULT_LIGHT_CAPACITY: usize = 128;
/// Upper bound on dynamic point/spot/area lights in the light SSBO.
pub const MAX_LIGHTS: usize = 1024;
/// Forward3D screen tile edge size in pixels.
pub const TILE_SIZE: u32 = 16;
/// Forward3D logarithmic depth slices.
pub const Z_SLICES: u32 = 16;
/// Maximum light indices stored per Forward3D froxel.
pub const MAX_LIGHTS_PER_CLUSTER: usize = 128;
/// Capacity (in `u32` words) of the compact global cluster light index list
/// (`data[0]` is the atomic write cursor; light indices occupy `data[1..]`).
pub const DEFAULT_CLUSTER_INDEX_CAPACITY: usize = 1 << 18;
/// Maximum oriented-box decals tracked by the decal SSBO.
pub const MAX_DECALS: usize = 256;
/// Default initial capacity of the dynamic decal SSBO.
pub const DEFAULT_DECAL_CAPACITY: usize = 64;
/// Capacity (in `u32` words) of the compact global cluster decal index list.
pub const DEFAULT_DECAL_CLUSTER_INDEX_CAPACITY: usize = 1 << 15;
/// Workgroup edge dimension for `vulkan_light_cull.comp.wgsl` (`4x4x4 = 64`).
pub const CLUSTER_WORKGROUP_DIM: u32 = 4;
/// Default sun position when no explicit directional light is configured.
pub const DEFAULT_SUN_POSITION: Vec3 = Vec3::new(30.0, 60.0, 20.0);
/// Default linear sun radiance.
pub const DEFAULT_SUN_COLOR: [f32; 3] = [2.45, 2.38, 2.25];
/// Default near plane used for local shadow frustums.
pub const LOCAL_SHADOW_NEAR: f32 = 0.1;

/// Portable local-light kind matching `shaders/wgsl/vulkan.frag.wgsl`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum WebGpuLightKind {
    Point,
    Spot,
    Rect,
    Tube,
}

/// Portable local light record (usable on both native and `wasm32`).
#[derive(Copy, Clone, Debug)]
pub struct WebGpuLightRecord {
    pub kind: WebGpuLightKind,
    pub position: Vec3,
    pub color: [f32; 3],
    pub intensity: f32,
    pub range: f32,
    pub direction: Vec3,
    pub inner_cone: f32,
    pub outer_cone: f32,
    pub right: Vec3,
    pub half_width: f32,
    pub half_height: f32,
    pub half_length: f32,
    pub radius: f32,
}

impl Default for WebGpuLightRecord {
    fn default() -> Self {
        Self {
            kind: WebGpuLightKind::Point,
            position: Vec3::ZERO,
            color: [1.0, 1.0, 1.0],
            intensity: 1.0,
            range: 10.0,
            direction: Vec3::NEG_Y,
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

impl WebGpuLightRecord {
    /// Convert from native [`crate::renderer::Light`].
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn from_renderer_light(light: crate::renderer::Light) -> Self {
        let kind = match light.kind {
            crate::renderer::LightType::Point => WebGpuLightKind::Point,
            crate::renderer::LightType::Spot => WebGpuLightKind::Spot,
            crate::renderer::LightType::Rect => WebGpuLightKind::Rect,
            crate::renderer::LightType::Tube => WebGpuLightKind::Tube,
        };
        Self {
            kind,
            position: light.position,
            color: light.color,
            intensity: light.intensity,
            range: light.range,
            direction: light.direction,
            inner_cone: light.inner_cone,
            outer_cone: light.outer_cone,
            right: light.right,
            half_width: light.half_width,
            half_height: light.half_height,
            half_length: light.half_length,
            radius: light.radius,
        }
    }

    /// Encode this light into its 64-byte GPU SSBO payload.
    #[must_use]
    pub fn to_uniforms(&self) -> WebGpuLightUniforms {
        let dir = if self.direction.length_squared() > 1e-12 {
            self.direction.normalize()
        } else {
            Vec3::NEG_Y
        };
        let (type_id, spot) = match self.kind {
            WebGpuLightKind::Point => (0.0, [self.inner_cone.cos(), self.outer_cone.cos(), 0.0, 0.0]),
            WebGpuLightKind::Spot => (1.0, [self.inner_cone.cos(), self.outer_cone.cos(), 0.0, 0.0]),
            WebGpuLightKind::Rect => {
                let mut r = self.right - dir * self.right.dot(dir);
                if r.length_squared() <= 1e-12 {
                    let fb = if dir.x.abs() < 0.9 { Vec3::X } else { Vec3::Z };
                    r = fb - dir * fb.dot(dir);
                }
                let r = r.normalize_or_zero();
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
            WebGpuLightKind::Tube => (
                3.0,
                [self.half_length.max(0.0), self.radius.max(0.0), 0.0, 0.0],
            ),
        };
        WebGpuLightUniforms {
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

/// Portable directional light record (usable on both native and `wasm32`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct WebGpuDirectionalLightRecord {
    pub direction: Vec3,
    pub color: [f32; 3],
    pub intensity: f32,
    pub cast_shadows: bool,
}

impl Default for WebGpuDirectionalLightRecord {
    fn default() -> Self {
        Self::default_sun()
    }
}

impl WebGpuDirectionalLightRecord {
    /// Default sun seeded into slot 0 so scenes render identically out of the box.
    #[must_use]
    pub fn default_sun() -> Self {
        Self {
            direction: DEFAULT_SUN_POSITION.normalize(),
            color: DEFAULT_SUN_COLOR,
            intensity: 1.0,
            cast_shadows: true,
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn from_renderer(light: crate::renderer::DirectionalLight) -> Self {
        Self {
            direction: light.normalized_direction(),
            color: light.color,
            intensity: light.intensity.max(0.0),
            cast_shadows: light.cast_shadows,
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn to_renderer(self) -> crate::renderer::DirectionalLight {
        crate::renderer::DirectionalLight::new(
            self.direction,
            self.color,
            self.intensity,
            self.cast_shadows,
        )
    }

    #[must_use]
    pub fn normalized_direction(&self) -> Vec3 {
        if self.direction.is_finite() && self.direction.length_squared() > 1e-12 {
            self.direction.normalize()
        } else {
            DEFAULT_SUN_POSITION.normalize()
        }
    }

    #[must_use]
    pub fn to_uniforms(&self) -> WebGpuDirectionalLightUniforms {
        let d = self.normalized_direction();
        let intensity = if self.intensity.is_finite() {
            self.intensity.max(0.0)
        } else {
            0.0
        };
        WebGpuDirectionalLightUniforms {
            direction: [d.x, d.y, d.z, if self.cast_shadows { 1.0 } else { 0.0 }],
            color: [self.color[0], self.color[1], self.color[2], intensity],
        }
    }
}

/// Octahedral direction encoding into `[-1, 1]^2` matching `vulkan.frag.wgsl`.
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

/// One local light entry in the dynamic light storage buffer (64 bytes, std430).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct WebGpuLightUniforms {
    /// `xyz` = world position, `w` = range (`<= 0` disables slot).
    pub position: [f32; 4],
    /// `rgb` = linear color, `w` = intensity.
    pub color: [f32; 4],
    /// `xyz` = spot dir / rect normal / tube axis, `w` = type (0=point, 1=spot, 2=rect, 3=tube).
    pub direction: [f32; 4],
    /// Type-specific parameters.
    pub spot: [f32; 4],
}

/// One oriented-box decal entry in the dynamic decal storage buffer (192 bytes, std430).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct WebGpuDecalUniforms {
    pub inv_model: [[f32; 4]; 4],
    pub model: [[f32; 4]; 4],
    pub albedo: [f32; 4],
    pub params: [f32; 4],
    pub bounds: [f32; 4],
    pub extra: [f32; 4],
}

/// Per-local-light shadow metadata and light-space matrices (480 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct WebGpuLocalShadowUniforms {
    /// `xyz` = light position, `w` = far plane (range).
    pub position_far: [f32; 4],
    /// `x` = cube-array layer index, `y` = face count (6=point, 1=spot), `z` = near, `w` = enabled.
    pub params: [f32; 4],
    /// Spot light-space matrix (unused for point lights).
    pub spot_matrix: [[f32; 4]; 4],
    /// Six cube-face view-projection matrices (`+X,-X,+Y,-Y,+Z,-Z`; spot uses index 0).
    pub face_matrices: [[[f32; 4]; 4]; 6],
}

/// Uniform block for `shaders/wgsl/vulkan_light_cull.comp.wgsl` (192 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct WebGpuLightCullUniforms {
    pub projection: [[f32; 4]; 4],
    pub view: [[f32; 4]; 4],
    pub viewport: [f32; 4],
    pub light_params: [f32; 4],
    pub cluster_params: [f32; 4],
    pub decal_params: [f32; 4],
}

/// Compute Forward3D cluster grid dimensions `(grid_x, grid_y, z_slices)`.
#[inline]
#[must_use]
pub fn cluster_grid_dims(width: u32, height: u32) -> (u32, u32, u32) {
    let gx = width.max(1).div_ceil(TILE_SIZE);
    let gy = height.max(1).div_ceil(TILE_SIZE);
    (gx, gy, Z_SLICES)
}

/// Pack `FrameUniforms::cluster_params`: `[near, far, z_slices, z_slices / ln(far / near)]`.
#[inline]
#[must_use]
pub fn pack_cluster_params(near: f32, far: f32, enabled: bool) -> [f32; 4] {
    let n = near.max(1e-4);
    let f = far.max(n + 1e-3);
    let s = Z_SLICES as f32;
    [
        n,
        f,
        if enabled { s } else { 0.0 },
        s / (f / n).ln().max(1e-5),
    ]
}

/// Capability-scaled local-light cube shadow count (clamped to `max_texture_array_layers / 6`).
#[inline]
#[must_use]
pub fn compute_max_local_shadow_lights(max_texture_array_layers: u32) -> usize {
    let max_cubes = (max_texture_array_layers / 6) as usize;
    max_cubes.min(MAX_LOCAL_SHADOW_LIGHTS)
}

/// Capability-scaled maximum dynamic lights respecting `max_storage_buffer_binding_size`.
#[inline]
#[must_use]
pub fn compute_max_lights(max_storage_buffer_binding_size: u64) -> usize {
    let stride = std::mem::size_of::<WebGpuLightUniforms>() as u64;
    if stride == 0 || max_storage_buffer_binding_size == 0 {
        return 0;
    }
    let fit = (max_storage_buffer_binding_size / stride) as usize;
    fit.min(MAX_LIGHTS)
}

/// Capability-scaled CSM shadow resolution.
#[inline]
#[must_use]
pub fn compute_csm_resolution(max_texture_dimension_2d: u32) -> u32 {
    if max_texture_dimension_2d >= DEFAULT_SHADOW_MAP_SIZE {
        DEFAULT_SHADOW_MAP_SIZE
    } else if max_texture_dimension_2d >= 1024 {
        1024
    } else {
        max_texture_dimension_2d.clamp(256, 512)
    }
}

/// Capability-scaled local-light cube shadow resolution.
#[inline]
#[must_use]
pub fn compute_local_shadow_resolution(max_texture_dimension_2d: u32) -> u32 {
    if max_texture_dimension_2d >= DEFAULT_LOCAL_SHADOW_MAP_SIZE {
        DEFAULT_LOCAL_SHADOW_MAP_SIZE
    } else {
        max_texture_dimension_2d.clamp(128, 256)
    }
}

/// Vulkan/texture-UV clip matrix (`Y` flipped so `ndc.xy * 0.5 + 0.5` maps directly to top-left UV).
#[inline]
#[must_use]
pub fn shadow_uv_clip_matrix() -> Mat4 {
    Mat4::from_cols(
        Vec4::X,
        Vec4::NEG_Y,
        Vec4::new(0.0, 0.0, 0.5, 0.0),
        Vec4::new(0.0, 0.0, 0.5, 1.0),
    )
}

/// Compute practical split distances `(start, end)` for directional shadow cascades.
#[must_use]
pub fn shadow_cascade_splits(count: usize) -> [[f32; 2]; MAX_SHADOW_CASCADES] {
    let count = count.clamp(1, MAX_SHADOW_CASCADES);
    let near = 0.1f32;
    let far = 120.0f32;
    let mut out = [[0.0; 2]; MAX_SHADOW_CASCADES];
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

/// Fit a single scene-anchored (or camera-anchored for huge scenes) directional shadow matrix.
#[must_use]
pub fn fit_directional_shadow_matrix(
    camera: &Camera,
    scene_bounds: &BoundingSphere,
    light_pos: Vec3,
    map_size: u32,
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

    if camera_anchored && map_size > 0 {
        let light_right = light_up.cross(light_dir).normalize();
        let ortho_up = light_dir.cross(light_right).normalize();
        let texel_size = (2.0 * sphere_radius) / (map_size as f32);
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
    shadow_uv_clip_matrix() * light_proj * light_view
}

/// Fit one texel-snapped cascade orthographic matrix to a camera depth slice `[near_dist, far_dist]`.
#[must_use]
pub fn fit_cascade_shadow_matrix(
    camera: &Camera,
    near_dist: f32,
    far_dist: f32,
    light_pos: Vec3,
    map_size: u32,
) -> Mat4 {
    let p = camera.projection_matrix;
    let p11 = if p[1][1] != 0.0 { p[1][1] } else { 2.4142 };
    let p00 = if p[0][0] != 0.0 { p[0][0] } else { 1.358 };
    let mut corners = [Vec3::ZERO; 8];
    let mut n = 0usize;
    for d in [near_dist, far_dist] {
        let (w, h) = if camera.is_orthographic() {
            (1.0 / p00.abs(), 1.0 / p11.abs())
        } else {
            (d / p00, d / p11)
        };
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
    if map_size > 0 {
        let light_right = light_up.cross(light_dir).normalize();
        let ortho_up = light_dir.cross(light_right).normalize();
        let texel_size = (2.0 * radius) / (map_size as f32);
        if texel_size > 0.0 {
            let x = (center.dot(light_right) / texel_size).round() * texel_size;
            let y = (center.dot(ortho_up) / texel_size).round() * texel_size;
            let z = center.dot(light_dir);
            center = light_right * x + ortho_up * y + light_dir * z;
        }
    }

    let light_distance = radius + 50.0;
    let light_eye = center + light_dir * light_distance;
    let light_view = Mat4::look_at_rh(light_eye, center, light_up);
    let light_proj =
        Mat4::orthographic_rh_gl(-radius, radius, -radius, radius, 0.0, 2.0 * light_distance);
    shadow_uv_clip_matrix() * light_proj * light_view
}

/// Six cube-face view-projection matrices for a point-light shadow cube (`+X,-X,+Y,-Y,+Z,-Z`).
#[must_use]
pub fn compute_point_shadow_matrices(pos: Vec3, near: f32, far: f32) -> [[[f32; 4]; 4]; 6] {
    const DIRS: [(Vec3, Vec3); 6] = [
        (Vec3::X, Vec3::NEG_Y),
        (Vec3::NEG_X, Vec3::NEG_Y),
        (Vec3::Y, Vec3::Z),
        (Vec3::NEG_Y, Vec3::NEG_Z),
        (Vec3::Z, Vec3::NEG_Y),
        (Vec3::NEG_Z, Vec3::NEG_Y),
    ];
    let n = near.max(0.05);
    let f = far.max(n + 0.5);
    let proj = Mat4::perspective_rh_gl(std::f32::consts::FRAC_PI_2, 1.0, n, f);
    let clip = shadow_uv_clip_matrix();
    let mut out = [Mat4::IDENTITY.to_cols_array_2d(); 6];
    for (i, &(dir, up)) in DIRS.iter().enumerate() {
        let view = Mat4::look_at_rh(pos, pos + dir, up);
        out[i] = (clip * proj * view).to_cols_array_2d();
    }
    out
}

/// Single perspective view-projection matrix for a spot-light shadow face.
#[must_use]
pub fn compute_spot_shadow_matrix(
    pos: Vec3,
    dir: Vec3,
    outer_cone: f32,
    near: f32,
    far: f32,
) -> Mat4 {
    let d = if dir.length_squared() > 1e-12 {
        dir.normalize()
    } else {
        Vec3::NEG_Y
    };
    let up = if d.y.abs() > 0.99 { Vec3::Z } else { Vec3::Y };
    let fov = (outer_cone * 2.0).clamp(0.1, std::f32::consts::PI - 0.1);
    let n = near.max(0.05);
    let f = far.max(n + 0.5);
    let view = Mat4::look_at_rh(pos, pos + d, up);
    let proj = Mat4::perspective_rh_gl(fov, 1.0, n, f);
    shadow_uv_clip_matrix() * proj * view
}

/// Fixed-capacity table holding up to [`MAX_DIRECTIONAL_LIGHTS`] directional lights.
#[derive(Clone, Debug)]
pub struct WebGpuDirectionalLightTable {
    lights: [Option<WebGpuDirectionalLightRecord>; MAX_DIRECTIONAL_LIGHTS],
    live: usize,
}

impl Default for WebGpuDirectionalLightTable {
    fn default() -> Self {
        let mut lights = [None; MAX_DIRECTIONAL_LIGHTS];
        lights[0] = Some(WebGpuDirectionalLightRecord::default_sun());
        Self { lights, live: 1 }
    }
}

impl WebGpuDirectionalLightTable {
    /// Number of active directional lights.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.live
    }

    /// Returns `true` if no directional lights are registered.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.live == 0
    }

    /// Add a directional light, returning its slot index or `None` when full.
    pub fn add(&mut self, light: WebGpuDirectionalLightRecord) -> Option<usize> {
        let (slot, entry) = self
            .lights
            .iter_mut()
            .enumerate()
            .find(|(_, e)| e.is_none())?;
        *entry = Some(light);
        self.live += 1;
        Some(slot)
    }

    /// Remove a directional light by slot index.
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

    /// Update a live directional light.
    pub fn set(&mut self, id: usize, light: WebGpuDirectionalLightRecord) -> bool {
        match self.lights.get_mut(id) {
            Some(Some(slot)) => {
                *slot = light;
                true
            }
            _ => false,
        }
    }

    /// Return all active `(slot_id, record)` pairs.
    #[must_use]
    pub fn entries(&self) -> Vec<(usize, WebGpuDirectionalLightRecord)> {
        self.lights
            .iter()
            .enumerate()
            .filter_map(|(i, l)| l.map(|v| (i, v)))
            .collect()
    }

    /// Pack active directional lights densely and return `(count, primary_idx, primary_dir)`.
    pub fn pack(
        &self,
        out: &mut [WebGpuDirectionalLightUniforms; MAX_DIRECTIONAL_LIGHTS],
    ) -> (usize, usize, Vec3) {
        out.fill(WebGpuDirectionalLightUniforms::default());
        let mut n = 0usize;
        let mut primary_shadow: Option<(usize, Vec3)> = None;
        let mut first: Option<(usize, Vec3)> = None;
        for light in self.lights.iter().flatten() {
            if n >= MAX_DIRECTIONAL_LIGHTS {
                break;
            }
            let dir = light.normalized_direction();
            out[n] = light.to_uniforms();
            if first.is_none() {
                first = Some((n, dir));
            }
            if light.cast_shadows && primary_shadow.is_none() {
                primary_shadow = Some((n, dir));
            }
            n += 1;
        }
        let (primary_idx, primary_dir) = primary_shadow
            .or(first)
            .unwrap_or((0, DEFAULT_SUN_POSITION.normalize()));
        (n, primary_idx, primary_dir)
    }
}

/// CPU-side dynamic light table supporting `DEFAULT_LIGHT_CAPACITY`..`MAX_LIGHTS` entries.
#[derive(Clone, Debug)]
pub struct WebGpuLightTable {
    lights: Vec<Option<WebGpuLightRecord>>,
    live: usize,
    max_capacity: usize,
}

impl WebGpuLightTable {
    /// Create a light table capped to `max_capacity`.
    #[must_use]
    pub fn new(max_capacity: usize) -> Self {
        let cap = max_capacity.clamp(1, MAX_LIGHTS);
        Self {
            lights: vec![None; cap],
            live: 0,
            max_capacity: cap,
        }
    }

    /// Number of active local lights.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.live
    }

    /// Returns `true` when there are no active local lights.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.live == 0
    }

    /// Maximum number of lights accepted by this table.
    #[inline]
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.max_capacity
    }

    /// Insert a light and return its slot index, or `None` when full.
    pub fn add(&mut self, light: WebGpuLightRecord) -> Option<usize> {
        let slot = self.lights.iter().position(Option::is_none)?;
        self.lights[slot] = Some(light);
        self.live += 1;
        Some(slot)
    }

    /// Remove a light by slot index.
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

    /// Update position and direction of a live light.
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

    /// Pack live lights densely into `out`, returning `(packed_count, shadow_candidates)`
    /// where each candidate is `(packed_light_index, record)` for 1:1 shader indexing.
    pub fn pack(
        &self,
        out: &mut [WebGpuLightUniforms],
        max_shadow_lights: usize,
    ) -> (usize, Vec<(usize, WebGpuLightRecord)>) {
        out.fill(WebGpuLightUniforms::default());
        let mut n = 0usize;
        let max_idx = max_shadow_lights.min(MAX_LOCAL_SHADOW_LIGHTS);
        let mut shadows = Vec::with_capacity(max_idx);
        for light in self.lights.iter().flatten() {
            if n >= out.len() {
                break;
            }
            out[n] = light.to_uniforms();
            if n < max_idx
                && matches!(light.kind, WebGpuLightKind::Point | WebGpuLightKind::Spot)
                && light.range > 0.0
                && light.intensity > 0.0
            {
                shadows.push((n, *light));
            }
            n += 1;
        }
        (n, shadows)
    }
}

/// GPU lighting, shadow-map, and Forward3D compute culling state owned by [`super::WebGpuBackend`].
pub struct WebGpuLightingSystem {
    // Shadow resources
    pub csm_resolution: u32,
    pub csm_texture: wgpu::Texture,
    pub csm_array_view: wgpu::TextureView,
    pub csm_layer_views: [wgpu::TextureView; MAX_SHADOW_CASCADES],
    pub local_shadow_resolution: u32,
    pub local_shadow_capacity: usize,
    pub local_cube_texture: wgpu::Texture,
    pub local_cube_array_view: Option<wgpu::TextureView>,
    local_cube_fallback_view: Option<wgpu::TextureView>,
    pub local_face_views: Vec<wgpu::TextureView>,
    pub shadow_sampler: wgpu::Sampler,
    pub shadow_frame_bgl: wgpu::BindGroupLayout,
    pub shadow_skin_bgl: wgpu::BindGroupLayout,
    pub shadow_selector_ring: wgpu::Buffer,
    pub shadow_selector_stride: usize,
    pub shadow_frame_bg: wgpu::BindGroup,
    pub shadow_skin_bg: wgpu::BindGroup,
    pub shadow_pipeline: wgpu::RenderPipeline,
    _dummy_skin_mats: wgpu::Buffer,
    _dummy_skin_infs: wgpu::Buffer,
    _dummy_morph_params: wgpu::Buffer,
    _dummy_morph_deltas: wgpu::Buffer,
    _dummy_morph_weights: wgpu::Buffer,

    // Light & Forward3D cluster storage buffers
    pub max_lights: usize,
    pub lights_buffer: wgpu::Buffer,
    pub lights_capacity: usize,
    pub cluster_grid_buffer: wgpu::Buffer,
    pub cluster_grid_capacity: usize,
    pub cluster_indices_buffer: wgpu::Buffer,
    pub cluster_indices_capacity: usize,
    pub decal_buffer: wgpu::Buffer,
    pub decal_capacity: usize,
    pub decal_cluster_grid_buffer: wgpu::Buffer,
    pub decal_cluster_indices_buffer: wgpu::Buffer,

    // Forward3D compute culling pipeline (optional when !supports_forward_plus)
    pub cull_ubo_buffer: wgpu::Buffer,
    pub cull_bgl: Option<wgpu::BindGroupLayout>,
    pub cull_bg: Option<wgpu::BindGroup>,
    pub cull_pipeline: Option<wgpu::ComputePipeline>,
    pub forward_plus_supported: bool,

    // CPU light registries and configuration
    pub dir_lights: WebGpuDirectionalLightTable,
    pub lights: WebGpuLightTable,
    pub shadow_cascades: u32,
    pub shadows_enabled: bool,
    pub local_lights_enabled: bool,
    pub local_light_shadows_enabled: bool,
    pub forward_plus_enabled: bool,
    pub shadow_dirty: bool,
    packed_lights_scratch: Vec<WebGpuLightUniforms>,
}

impl WebGpuLightingSystem {
    /// Allocate CSM shadow array, local cube-array atlas, dynamic light SSBO,
    /// Forward3D cluster buffers, shadow depth pipeline, and optional compute culler.
    ///
    /// When `cube_array_supported` is `false` (downlevel/WebGL2 adapters missing
    /// `DownlevelFlags::CUBE_ARRAY_TEXTURES`) or `local_shadow_capacity == 0`, no
    /// `CubeArray` texture view is created and a minimal `1x1x6` `Cube` fallback view
    /// is allocated instead to prevent unconditional panics. Full UBO-only / non-`CubeArray`
    /// downlevel WebGL2 fragment shader support requires a separate follow-up task.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        caps: &BackendCapabilities,
        cube_array_supported: bool,
        frame_ubo: &wgpu::Buffer,
        draw_ring: &wgpu::Buffer,
    ) -> Self {
        let limits = device.limits();
        let csm_resolution = compute_csm_resolution(caps.max_texture_dimension_2d);
        let local_shadow_resolution = compute_local_shadow_resolution(caps.max_texture_dimension_2d);
        let raw_local_shadow_capacity =
            compute_max_local_shadow_lights(limits.max_texture_array_layers);
        let use_cube_array = cube_array_supported && raw_local_shadow_capacity > 0;
        let local_shadow_capacity = if use_cube_array {
            raw_local_shadow_capacity
        } else {
            0
        };
        let local_layers = (local_shadow_capacity.max(1) * 6) as u32;

        // 3-cascade CSM Depth32Float 2D array texture.
        let csm_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("quick3d-webgpu-csm-shadow"),
            size: wgpu::Extent3d {
                width: csm_resolution,
                height: csm_resolution,
                depth_or_array_layers: MAX_SHADOW_CASCADES as u32,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: Some(wgpu::TextureViewDimension::D2Array),
        });
        let csm_array_view = csm_texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("quick3d-webgpu-csm-array-view"),
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let csm_layer_views = std::array::from_fn(|layer| {
            csm_texture.create_view(&wgpu::TextureViewDescriptor {
                label: Some("quick3d-webgpu-csm-layer-view"),
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_array_layer: layer as u32,
                array_layer_count: Some(1),
                ..Default::default()
            })
        });

        // Local-light cube-array Depth32Float atlas (or 1x1x6 Cube fallback on downlevel).
        let (local_cube_texture, local_cube_array_view, local_cube_fallback_view, local_face_views) =
            if use_cube_array {
                let tex = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("quick3d-webgpu-local-shadow-cubes"),
                    size: wgpu::Extent3d {
                        width: local_shadow_resolution,
                        height: local_shadow_resolution,
                        depth_or_array_layers: local_layers,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Depth32Float,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                    texture_binding_view_dimension: Some(wgpu::TextureViewDimension::CubeArray),
                });
                let arr_view = tex.create_view(&wgpu::TextureViewDescriptor {
                    label: Some("quick3d-webgpu-local-shadow-cube-array-view"),
                    dimension: Some(wgpu::TextureViewDimension::CubeArray),
                    base_array_layer: 0,
                    array_layer_count: Some(local_layers),
                    ..Default::default()
                });
                let mut face_views = Vec::with_capacity(local_layers as usize);
                for layer in 0..local_layers {
                    face_views.push(tex.create_view(&wgpu::TextureViewDescriptor {
                        label: Some("quick3d-webgpu-local-shadow-face-view"),
                        dimension: Some(wgpu::TextureViewDimension::D2),
                        base_array_layer: layer,
                        array_layer_count: Some(1),
                        ..Default::default()
                    }));
                }
                (tex, Some(arr_view), None, face_views)
            } else {
                let tex = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("quick3d-webgpu-local-shadow-cube-fallback"),
                    size: wgpu::Extent3d {
                        width: 1,
                        height: 1,
                        depth_or_array_layers: 6,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Depth32Float,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                    texture_binding_view_dimension: Some(wgpu::TextureViewDimension::Cube),
                });
                let cube_view = tex.create_view(&wgpu::TextureViewDescriptor {
                    label: Some("quick3d-webgpu-local-shadow-cube-fallback-view"),
                    dimension: Some(wgpu::TextureViewDimension::Cube),
                    base_array_layer: 0,
                    array_layer_count: Some(6),
                    ..Default::default()
                });
                (tex, None, Some(cube_view), Vec::new())
            };

        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("quick3d-webgpu-shadow-cmp-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });

        // Shadow render pipeline matching `vulkan_shadow_depth.vert.wgsl`.
        let shadow_frame_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("quick3d-webgpu-shadow-frame-bgl"),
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
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let shadow_skin_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("quick3d-webgpu-shadow-skin-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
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
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: core::num::NonZeroU64::new(32),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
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

        let dummy_skin_mats = create_buffer_init(
            device,
            queue,
            "quick3d-webgpu-dummy-skin-mats",
            bytemuck::bytes_of(&Mat4::IDENTITY),
            wgpu::BufferUsages::STORAGE,
        );
        let dummy_skin_infs = create_buffer_init(
            device,
            queue,
            "quick3d-webgpu-dummy-skin-infs",
            &[0u8; 32],
            wgpu::BufferUsages::STORAGE,
        );
        let dummy_morph_params = create_buffer_init(
            device,
            queue,
            "quick3d-webgpu-dummy-morph-params",
            &[0u8; 32],
            wgpu::BufferUsages::UNIFORM,
        );
        let dummy_morph_deltas = create_buffer_init(
            device,
            queue,
            "quick3d-webgpu-dummy-morph-deltas",
            &[0u8; 48],
            wgpu::BufferUsages::STORAGE,
        );
        let dummy_morph_weights = create_buffer_init(
            device,
            queue,
            "quick3d-webgpu-dummy-morph-weights",
            &[0u8; 16],
            wgpu::BufferUsages::STORAGE,
        );

        let shadow_skin_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("quick3d-webgpu-shadow-skin-bg"),
            layout: &shadow_skin_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: dummy_skin_mats.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: dummy_skin_infs.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &dummy_morph_params,
                        offset: 0,
                        size: core::num::NonZeroU64::new(32),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: dummy_morph_deltas.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: dummy_morph_weights.as_entire_binding(),
                },
            ],
        });
        let min_align = (limits.min_uniform_buffer_offset_alignment as usize).max(256);
        let shadow_selector_stride = crate::backend::webgpu::resources::align_up(16, min_align);
        let max_shadow_passes = MAX_SHADOW_CASCADES + MAX_LOCAL_SHADOW_LIGHTS * 6;
        let shadow_selector_ring = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("quick3d-webgpu-shadow-selector-ring"),
            size: (shadow_selector_stride * max_shadow_passes) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let shadow_frame_bg = Self::build_shadow_frame_bg(
            device,
            &shadow_frame_bgl,
            frame_ubo,
            draw_ring,
            &shadow_selector_ring,
        );

        let shadow_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("quick3d-webgpu-shadow-layout"),
            bind_group_layouts: &[Some(&shadow_frame_bgl), Some(&shadow_skin_bgl)],
            immediate_size: 0,
        });
        let shadow_src = shaders::wgsl_shader_source("vulkan_shadow_depth.vert")
            .unwrap_or(include_str!("../../../shaders/wgsl/vulkan_shadow_depth.vert.wgsl"));
        let shadow_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("quick3d-webgpu-shadow-vert"),
            source: wgpu::ShaderSource::Wgsl(shadow_src.into()),
        });

        const SHADOW_VERT_ATTRS: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![
            0 => Float32x3,
        ];
        const SHADOW_INST_ATTRS: [wgpu::VertexAttribute; 4] = wgpu::vertex_attr_array![
            4 => Float32x4,
            5 => Float32x4,
            6 => Float32x4,
            7 => Float32x4,
        ];
        let shadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("quick3d-webgpu-shadow-pipeline"),
            layout: Some(&shadow_layout),
            vertex: wgpu::VertexState {
                module: &shadow_mod,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[
                    Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<crate::common::VertexPbr>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &SHADOW_VERT_ATTRS,
                    }),
                    Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<[[f32; 4]; 4]>() as u64,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &SHADOW_INST_ATTRS,
                    }),
                ],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState {
                    constant: 2,
                    slope_scale: 2.0,
                    clamp: 0.0,
                },
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: None,
            multiview_mask: None,
            cache: None,
        });

        // Storage buffers (clamped safely to WebGPU limits).
        let max_lights = compute_max_lights(caps.max_storage_buffer_binding_size).max(1);
        let lights_capacity = DEFAULT_LIGHT_CAPACITY.min(max_lights).max(1);
        let lights_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("quick3d-webgpu-lights-ssbo"),
            size: (lights_capacity * std::mem::size_of::<WebGpuLightUniforms>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let (gx, gy, gz) = cluster_grid_dims(1280, 720);
        let cluster_grid_capacity = (gx * gy * gz) as usize;
        let cluster_grid_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("quick3d-webgpu-cluster-grid"),
            size: (cluster_grid_capacity * 8) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let cluster_indices_capacity = DEFAULT_CLUSTER_INDEX_CAPACITY;
        let cluster_indices_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("quick3d-webgpu-cluster-indices"),
            size: (cluster_indices_capacity * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let decal_capacity = DEFAULT_DECAL_CAPACITY;
        let decal_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("quick3d-webgpu-decals-ssbo"),
            size: (decal_capacity * std::mem::size_of::<WebGpuDecalUniforms>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let decal_cluster_grid_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("quick3d-webgpu-decal-cluster-grid"),
            size: (cluster_grid_capacity * 8) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let decal_cluster_indices_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("quick3d-webgpu-decal-cluster-indices"),
            size: (DEFAULT_DECAL_CLUSTER_INDEX_CAPACITY * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let cull_ubo_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("quick3d-webgpu-light-cull-ubo"),
            size: std::mem::size_of::<WebGpuLightCullUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let forward_plus_supported =
            caps.supports_forward_plus() && caps.max_storage_buffers_per_shader_stage >= 6;
        let (cull_bgl, cull_bg, cull_pipeline) = if forward_plus_supported {
            let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("quick3d-webgpu-light-cull-bgl"),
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
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 5,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 6,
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
            let bg = Self::build_cull_bg(
                device,
                &bgl,
                &cull_ubo_buffer,
                &cluster_grid_buffer,
                &lights_buffer,
                &cluster_indices_buffer,
                &decal_buffer,
                &decal_cluster_grid_buffer,
                &decal_cluster_indices_buffer,
            );
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("quick3d-webgpu-light-cull-layout"),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });
            let src = shaders::wgsl_shader_source("vulkan_light_cull.comp")
                .unwrap_or(include_str!("../../../shaders/wgsl/vulkan_light_cull.comp.wgsl"));
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("quick3d-webgpu-light-cull-comp"),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            });
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("quick3d-webgpu-light-cull-pipeline"),
                layout: Some(&layout),
                module: &module,
                entry_point: Some("cs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
            (Some(bgl), Some(bg), Some(pipeline))
        } else {
            (None, None, None)
        };

        Self {
            csm_resolution,
            csm_texture,
            csm_array_view,
            csm_layer_views,
            local_shadow_resolution,
            local_shadow_capacity,
            local_cube_texture,
            local_cube_array_view,
            local_cube_fallback_view,
            local_face_views,
            shadow_sampler,
            shadow_frame_bgl,
            shadow_skin_bgl,
            shadow_selector_ring,
            shadow_selector_stride,
            shadow_frame_bg,
            shadow_skin_bg,
            shadow_pipeline,
            _dummy_skin_mats: dummy_skin_mats,
            _dummy_skin_infs: dummy_skin_infs,
            _dummy_morph_params: dummy_morph_params,
            _dummy_morph_deltas: dummy_morph_deltas,
            _dummy_morph_weights: dummy_morph_weights,
            max_lights,
            lights_buffer,
            lights_capacity,
            cluster_grid_buffer,
            cluster_grid_capacity,
            cluster_indices_buffer,
            cluster_indices_capacity,
            decal_buffer,
            decal_capacity,
            decal_cluster_grid_buffer,
            decal_cluster_indices_buffer,
            cull_ubo_buffer,
            cull_bgl,
            cull_bg,
            cull_pipeline,
            forward_plus_supported,
            dir_lights: WebGpuDirectionalLightTable::default(),
            lights: WebGpuLightTable::new(max_lights),
            shadow_cascades: MAX_SHADOW_CASCADES as u32,
            shadows_enabled: true,
            local_lights_enabled: true,
            local_light_shadows_enabled: local_shadow_capacity > 0,
            forward_plus_enabled: forward_plus_supported,
            shadow_dirty: true,
            packed_lights_scratch: Vec::with_capacity(lights_capacity),
        }
    }

    /// Texture view bound to `@group(2) @binding(8)` (cube-array atlas or `Cube` fallback).
    #[inline]
    #[must_use]
    pub fn local_shadow_binding_view(&self) -> &wgpu::TextureView {
        self.local_cube_array_view
            .as_ref()
            .or(self.local_cube_fallback_view.as_ref())
            .expect("local shadow binding view must exist")
    }

    fn build_shadow_frame_bg(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        frame_ubo: &wgpu::Buffer,
        draw_ring: &wgpu::Buffer,
        selector_ring: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        let draw_size =
            core::num::NonZeroU64::new(std::mem::size_of::<WebGpuDrawUniforms>() as u64);
        let sel_size = core::num::NonZeroU64::new(16);
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("quick3d-webgpu-shadow-frame-bg"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: frame_ubo.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: draw_ring,
                        offset: 0,
                        size: draw_size,
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: selector_ring,
                        offset: 0,
                        size: sel_size,
                    }),
                },
            ],
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn build_cull_bg(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        cull_ubo: &wgpu::Buffer,
        cluster_grid: &wgpu::Buffer,
        lights: &wgpu::Buffer,
        cluster_indices: &wgpu::Buffer,
        decals: &wgpu::Buffer,
        decal_cluster_grid: &wgpu::Buffer,
        decal_cluster_indices: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("quick3d-webgpu-light-cull-bg"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: cull_ubo.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: cluster_grid.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: lights.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: cluster_indices.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: decals.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: decal_cluster_grid.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: decal_cluster_indices.as_entire_binding(),
                },
            ],
        })
    }

    /// Rebuild `shadow_frame_bg` when the draw uniform ring reallocates.
    pub fn rebuild_shadow_frame_bg(
        &mut self,
        device: &wgpu::Device,
        frame_ubo: &wgpu::Buffer,
        draw_ring: &wgpu::Buffer,
    ) {
        self.shadow_frame_bg = Self::build_shadow_frame_bg(
            device,
            &self.shadow_frame_bgl,
            frame_ubo,
            draw_ring,
            &self.shadow_selector_ring,
        );
    }

    fn rebuild_cull_bg(&mut self, device: &wgpu::Device) {
        if let Some(bgl) = &self.cull_bgl {
            self.cull_bg = Some(Self::build_cull_bg(
                device,
                bgl,
                &self.cull_ubo_buffer,
                &self.cluster_grid_buffer,
                &self.lights_buffer,
                &self.cluster_indices_buffer,
                &self.decal_buffer,
                &self.decal_cluster_grid_buffer,
                &self.decal_cluster_indices_buffer,
            ));
        }
    }

    /// Ensure cluster grid buffers cover `(width, height)`. Returns `true` if reallocated.
    pub fn ensure_cluster_grid(&mut self, device: &wgpu::Device, width: u32, height: u32) -> bool {
        let (gx, gy, gz) = cluster_grid_dims(width, height);
        let needed = (gx * gy * gz) as usize;
        if needed <= self.cluster_grid_capacity {
            return false;
        }
        let new_cap = needed.next_power_of_two().max(self.cluster_grid_capacity);
        self.cluster_grid_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("quick3d-webgpu-cluster-grid"),
            size: (new_cap * 8) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.decal_cluster_grid_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("quick3d-webgpu-decal-cluster-grid"),
            size: (new_cap * 8) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.cluster_grid_capacity = new_cap;
        self.rebuild_cull_bg(device);
        true
    }

    /// Grow the dynamic decal SSBO if needed. Returns `true` if reallocated.
    pub fn ensure_decal_capacity(&mut self, device: &wgpu::Device, needed: usize) -> bool {
        let capped = needed.min(MAX_DECALS);
        if capped <= self.decal_capacity {
            return false;
        }
        let new_cap = capped.next_power_of_two().clamp(DEFAULT_DECAL_CAPACITY, MAX_DECALS);
        self.decal_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("quick3d-webgpu-decals-ssbo"),
            size: (new_cap * std::mem::size_of::<WebGpuDecalUniforms>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.decal_capacity = new_cap;
        self.rebuild_cull_bg(device);
        true
    }

    /// Pack live local lights, grow the light SSBO if needed, and upload to GPU.
    /// Returns `(active_light_count, shadow_candidates, buffers_reallocated)`.
    pub fn upload_lights(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> (usize, Vec<(usize, WebGpuLightRecord)>, bool) {
        let needed = self.lights.len().max(1).min(self.max_lights);
        let mut reallocated = false;
        if needed > self.lights_capacity {
            let new_cap = needed.next_power_of_two().min(self.max_lights).max(1);
            self.lights_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("quick3d-webgpu-lights-ssbo"),
                size: (new_cap * std::mem::size_of::<WebGpuLightUniforms>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.lights_capacity = new_cap;
            self.rebuild_cull_bg(device);
            reallocated = true;
        }

        let max_shadow = if self.local_light_shadows_enabled && self.shadows_enabled {
            self.local_shadow_capacity
        } else {
            0
        };
        self.packed_lights_scratch
            .resize(self.lights_capacity, WebGpuLightUniforms::default());
        let (count, candidates) = self.lights.pack(&mut self.packed_lights_scratch, max_shadow);
        if count > 0 {
            queue.write_buffer(
                &self.lights_buffer,
                0,
                bytemuck::cast_slice(&self.packed_lights_scratch[..count]),
            );
        }
        (count, candidates, reallocated)
    }

    /// Whether Forward3D compute froxel culling will run this frame.
    #[inline]
    #[must_use]
    pub fn is_forward_plus_active(&self) -> bool {
        self.forward_plus_supported && self.forward_plus_enabled && self.cull_pipeline.is_some()
    }

    /// Populate CSM matrices, local-shadow matrices, directional lights, and cluster params
    /// inside `frame_ubo`, returning the list of active local shadow slots to render.
    #[allow(clippy::too_many_arguments)]
    pub fn fill_frame_uniforms(
        &self,
        frame_ubo: &mut WebGpuFrameUniforms,
        camera: &Camera,
        scene_bounds: &BoundingSphere,
        active_local_lights: usize,
        shadow_candidates: &[(usize, WebGpuLightRecord)],
        active_decals: usize,
        decals_enabled: bool,
    ) -> Vec<(usize, WebGpuLightRecord)> {
        let (dir_count, primary_idx, primary_dir) = self.dir_lights.pack(&mut frame_ubo.dir_lights);
        let light_pos = primary_dir * 70.0;
        let cast_primary_shadow = self.shadows_enabled
            && dir_count > 0
            && frame_ubo.dir_lights[primary_idx].direction[3] > 0.5;

        frame_ubo.light_pos = [
            light_pos.x,
            light_pos.y,
            light_pos.z,
            if cast_primary_shadow { 1.0 } else { 0.0 },
        ];
        frame_ubo.dir_light_params = [dir_count as f32, primary_idx as f32, 0.0, 0.0];

        let cascades = self.shadow_cascades.clamp(1, MAX_SHADOW_CASCADES as u32) as usize;
        if cast_primary_shadow {
            if cascades == 1 {
                let m = fit_directional_shadow_matrix(
                    camera,
                    scene_bounds,
                    light_pos,
                    self.csm_resolution,
                )
                .to_cols_array_2d();
                frame_ubo.light_space_matrix = m;
                frame_ubo.cascade_light_space = [m; MAX_SHADOW_CASCADES];
                frame_ubo.cascade_splits = [120.0, 120.0, 120.0, 1.0];
            } else {
                let splits = shadow_cascade_splits(cascades);
                let mut split_ends = [120.0f32; 3];
                for i in 0..cascades {
                    let m = fit_cascade_shadow_matrix(
                        camera,
                        splits[i][0],
                        splits[i][1],
                        light_pos,
                        self.csm_resolution,
                    )
                    .to_cols_array_2d();
                    frame_ubo.cascade_light_space[i] = m;
                    split_ends[i] = splits[i][1];
                }
                frame_ubo.light_space_matrix = frame_ubo.cascade_light_space[0];
                frame_ubo.cascade_splits =
                    [split_ends[0], split_ends[1], split_ends[2], cascades as f32];
            }
        } else {
            frame_ubo.light_space_matrix = Mat4::IDENTITY.to_cols_array_2d();
            frame_ubo.cascade_light_space = [Mat4::IDENTITY.to_cols_array_2d(); MAX_SHADOW_CASCADES];
            frame_ubo.cascade_splits = [120.0, 120.0, 120.0, 1.0];
        }

        frame_ubo.light_params[0] = if self.local_lights_enabled { 1.0 } else { 0.0 };
        frame_ubo.light_params[1] = active_local_lights as f32;
        frame_ubo.cluster_params = pack_cluster_params(
            camera.near_plane,
            camera.far_plane,
            self.is_forward_plus_active(),
        );
        frame_ubo.decal_params = [
            active_decals as f32,
            32.0,
            if decals_enabled && active_decals > 0 {
                1.0
            } else {
                0.0
            },
            0.0,
        ];

        // Fill local-light shadow slots (1:1 indexed by packed light index).
        frame_ubo.local_shadows.fill(WebGpuLocalShadowUniforms::default());
        let mut active_shadow_slots = Vec::new();
        if self.shadows_enabled && self.local_light_shadows_enabled {
            for &(packed_idx, rec) in shadow_candidates {
                if packed_idx >= self.local_shadow_capacity || packed_idx >= MAX_LOCAL_SHADOW_LIGHTS
                {
                    continue;
                }
                let far = rec.range.max(LOCAL_SHADOW_NEAR + 0.5);
                let mut u = WebGpuLocalShadowUniforms {
                    position_far: [rec.position.x, rec.position.y, rec.position.z, far],
                    params: [
                        packed_idx as f32,
                        if matches!(rec.kind, WebGpuLightKind::Point) {
                            6.0
                        } else {
                            1.0
                        },
                        LOCAL_SHADOW_NEAR,
                        1.0,
                    ],
                    ..Default::default()
                };
                match rec.kind {
                    WebGpuLightKind::Point => {
                        u.face_matrices =
                            compute_point_shadow_matrices(rec.position, LOCAL_SHADOW_NEAR, far);
                    }
                    WebGpuLightKind::Spot => {
                        let m = compute_spot_shadow_matrix(
                            rec.position,
                            rec.direction,
                            rec.outer_cone,
                            LOCAL_SHADOW_NEAR,
                            far,
                        )
                        .to_cols_array_2d();
                        u.spot_matrix = m;
                        u.face_matrices[0] = m;
                    }
                    _ => continue,
                }
                frame_ubo.local_shadows[packed_idx] = u;
                active_shadow_slots.push((packed_idx, rec));
            }
        }
        active_shadow_slots
    }

    /// Encode the Forward3D compute culling dispatch if enabled and supported.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_light_cull(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        camera: &Camera,
        width: u32,
        height: u32,
        active_lights: usize,
        active_decals: usize,
        decals_enabled: bool,
    ) {
        if !self.is_forward_plus_active() {
            return;
        }
        let (Some(pipeline), Some(bg)) = (&self.cull_pipeline, &self.cull_bg) else {
            return;
        };
        let (gx, gy, gz) = cluster_grid_dims(width, height);
        let cull_ubo = WebGpuLightCullUniforms {
            projection: camera.projection_matrix,
            view: camera.modelview_matrix,
            viewport: [
                width.max(1) as f32,
                height.max(1) as f32,
                1.0 / width.max(1) as f32,
                1.0 / height.max(1) as f32,
            ],
            light_params: [
                if self.local_lights_enabled { 1.0 } else { 0.0 },
                active_lights as f32,
                0.0,
                0.0,
            ],
            cluster_params: pack_cluster_params(camera.near_plane, camera.far_plane, true),
            decal_params: [
                active_decals as f32,
                32.0,
                if decals_enabled && active_decals > 0 {
                    1.0
                } else {
                    0.0
                },
                0.0,
            ],
        };
        queue.write_buffer(&self.cull_ubo_buffer, 0, bytemuck::bytes_of(&cull_ubo));

        // Reset atomic write cursors (`data[0] = 0`) in GPU order before dispatch.
        encoder.clear_buffer(&self.cluster_indices_buffer, 0, Some(4));
        encoder.clear_buffer(&self.decal_cluster_indices_buffer, 0, Some(4));

        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("quick3d-webgpu-forward3d-cull"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(pipeline);
        cpass.set_bind_group(0, bg, &[]);
        cpass.dispatch_workgroups(
            gx.div_ceil(CLUSTER_WORKGROUP_DIM),
            gy.div_ceil(CLUSTER_WORKGROUP_DIM),
            gz.div_ceil(CLUSTER_WORKGROUP_DIM),
        );
    }

    /// Encode CSM directional shadow passes and local-light cube/spot shadow passes.
    ///
    /// `draw_fn` receives `(pass, selector_dyn_offset)` for each cascade or local face.
    pub fn encode_shadow_passes<F>(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        cast_primary_shadow: bool,
        local_shadow_slots: &[(usize, WebGpuLightRecord)],
        mut draw_fn: F,
    ) where
        F: FnMut(&mut wgpu::RenderPass<'_>, u32),
    {
        if !self.shadows_enabled {
            return;
        }
        let mut selectors: Vec<[f32; 4]> = Vec::new();
        let mut targets: Vec<(&wgpu::TextureView, &'static str)> = Vec::new();
        if cast_primary_shadow {
            let cascades = self.shadow_cascades.clamp(1, MAX_SHADOW_CASCADES as u32) as usize;
            for layer in 0..cascades {
                selectors.push([layer as f32, 0.0, 0.0, 0.0]);
                targets.push((&self.csm_layer_views[layer], "quick3d-webgpu-csm-pass"));
            }
        }
        if self.local_light_shadows_enabled && self.shadow_dirty {
            for &(slot, rec) in local_shadow_slots {
                let faces = if matches!(rec.kind, WebGpuLightKind::Point) {
                    6usize
                } else {
                    1usize
                };
                for face in 0..faces {
                    let view_idx = slot * 6 + face;
                    let Some(view) = self.local_face_views.get(view_idx) else {
                        break;
                    };
                    selectors.push([1000.0 + face as f32, slot as f32, 0.0, 0.0]);
                    targets.push((view, "quick3d-webgpu-local-shadow-pass"));
                }
            }
        }
        if targets.is_empty() {
            return;
        }
        let mut staging = vec![0u8; selectors.len() * self.shadow_selector_stride];
        for (i, sel) in selectors.iter().enumerate() {
            let off = i * self.shadow_selector_stride;
            staging[off..off + 16].copy_from_slice(bytemuck::bytes_of(sel));
        }
        queue.write_buffer(&self.shadow_selector_ring, 0, &staging);

        for (i, (view, label)) in targets.into_iter().enumerate() {
            let sel_offset = (i * self.shadow_selector_stride) as u32;
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(label),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.shadow_pipeline);
            draw_fn(&mut pass, sel_offset);
        }
    }

    /// Rebuild `shadow_skin_bg` to share live skinning/morph buffers with the lit pipeline.
    #[allow(clippy::too_many_arguments)]
    pub fn update_shadow_skin_bg(
        &mut self,
        device: &wgpu::Device,
        skin_matrices: &wgpu::Buffer,
        skin_influences: &wgpu::Buffer,
        morph_params_ring: &wgpu::Buffer,
        morph_deltas: &wgpu::Buffer,
        morph_weights: &wgpu::Buffer,
    ) {
        self.shadow_skin_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("quick3d-webgpu-shadow-skin-bg"),
            layout: &self.shadow_skin_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: skin_matrices.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: skin_influences.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: morph_params_ring,
                        offset: 0,
                        size: core::num::NonZeroU64::new(32),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: morph_deltas.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: morph_weights.as_entire_binding(),
                },
            ],
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lighting_struct_sizes_and_alignment() {
        assert_eq!(std::mem::size_of::<WebGpuLightUniforms>(), 64);
        assert_eq!(std::mem::size_of::<WebGpuDecalUniforms>(), 192);
        assert_eq!(std::mem::size_of::<WebGpuLocalShadowUniforms>(), 480);
        assert_eq!(std::mem::size_of::<WebGpuLightCullUniforms>(), 192);
        assert_eq!(std::mem::size_of::<WebGpuLightUniforms>() % 16, 0);
        assert_eq!(std::mem::size_of::<WebGpuLocalShadowUniforms>() % 16, 0);
    }

    #[test]
    fn test_capability_scaling_clamps_limits() {
        assert_eq!(compute_max_local_shadow_lights(0), 0);
        assert_eq!(compute_max_local_shadow_lights(12), 2);
        assert_eq!(compute_max_local_shadow_lights(256), MAX_LOCAL_SHADOW_LIGHTS);
        assert_eq!(compute_max_lights(64 * 100), 100);
        assert_eq!(compute_max_lights(128 * 1024 * 1024), MAX_LIGHTS);
        assert_eq!(compute_csm_resolution(512), 512);
        assert_eq!(compute_csm_resolution(4096), DEFAULT_SHADOW_MAP_SIZE);
    }

    #[test]
    fn test_rect_and_tube_light_encoding() {
        let rect = WebGpuLightRecord {
            kind: WebGpuLightKind::Rect,
            position: Vec3::new(0.0, 5.0, 0.0),
            direction: Vec3::NEG_Y,
            right: Vec3::X,
            half_width: 2.0,
            half_height: 1.0,
            range: 20.0,
            intensity: 4.0,
            ..Default::default()
        };
        let ru = rect.to_uniforms();
        assert!((ru.direction[3] - 2.0).abs() < 1e-6);
        assert!((ru.spot[0] - 2.0).abs() < 1e-6);
        assert!((ru.spot[1] - 1.0).abs() < 1e-6);

        let tube = WebGpuLightRecord {
            kind: WebGpuLightKind::Tube,
            position: Vec3::new(1.0, 2.0, 3.0),
            direction: Vec3::X,
            half_length: 1.5,
            radius: 0.25,
            range: 15.0,
            intensity: 3.0,
            ..Default::default()
        };
        let tu = tube.to_uniforms();
        assert!((tu.direction[3] - 3.0).abs() < 1e-6);
        assert!((tu.spot[0] - 1.5).abs() < 1e-6);
        assert!((tu.spot[1] - 0.25).abs() < 1e-6);
    }

    #[test]
    fn test_csm_splits_monotonic() {
        let splits = shadow_cascade_splits(3);
        assert!(splits[0][0] < splits[0][1]);
        assert!((splits[0][1] - splits[1][0]).abs() < 1e-5);
        assert!(splits[1][0] < splits[1][1]);
        assert!((splits[1][1] - splits[2][0]).abs() < 1e-5);
        assert!(splits[2][0] < splits[2][1]);
    }
}
