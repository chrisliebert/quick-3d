// Copyright (C) 2016-2026 Chris Liebert
// Portable SH L2 irradiance probe volume / DDGI-style Global Illumination grid (B-157).

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use serde::{Deserialize, Serialize};

/// Number of real spherical harmonic coefficients in band L0..=L2.
pub const SH_L2_COEFF_COUNT: usize = 9;

/// Default maximum probe count when clamping arbitrary grid configurations.
pub const MAX_GI_PROBES: usize = 4096;

/// Default grid dimensions `(x, y, z)`.
pub const DEFAULT_GI_DIMENSIONS: [u32; 3] = [4, 2, 4];

// Real spherical harmonic orthonormal basis constants:
//   Y_0,0  = 1/2 * sqrt(1/pi)       = 0.28209479
//   Y_1,m  = sqrt(3/(4*pi))         = 0.48860251
//   Y_2,-2 = 1/2 * sqrt(15/pi)      = 1.09254843
//   Y_2,-1 = 1/2 * sqrt(15/pi)      = 1.09254843
//   Y_2,0  = 1/4 * sqrt(5/pi)       = 0.31539157
//   Y_2,1  = 1/2 * sqrt(15/pi)      = 1.09254843
//   Y_2,2  = 1/4 * sqrt(15/pi)      = 0.54627422
const SH_C0: f32 = 0.282_094_8;
const SH_C1: f32 = 0.488_602_5;
const SH_C2_0: f32 = 1.092_548_4;
const SH_C2_1: f32 = 0.315_391_57;
const SH_C2_2: f32 = 0.546_274_2;

// Ramamoorthi-Hanrahan (2001) clamped-cosine irradiance convolution factors:
//   A_0 = pi          = 3.14159265
//   A_1 = 2*pi/3      = 2.09439510
//   A_2 = pi/4        = 0.78539816
const COSINE_A0: f32 = std::f32::consts::PI;
const COSINE_A1: f32 = 2.0 * std::f32::consts::PI / 3.0;
const COSINE_A2: f32 = std::f32::consts::FRAC_PI_4;

/// 9-band (L0, L1, L2) real RGB spherical harmonics representing diffuse irradiance
/// at a single probe location.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ShL2 {
    /// SH coefficients in order `[L0_0, L1_-1, L1_0, L1_1, L2_-2, L2_-1, L2_0, L2_1, L2_2]`.
    pub coeffs: [[f32; 3]; SH_L2_COEFF_COUNT],
}

impl Default for ShL2 {
    fn default() -> Self {
        Self::zero()
    }
}

impl ShL2 {
    /// All-zero SH coefficients.
    #[must_use]
    pub const fn zero() -> Self {
        Self {
            coeffs: [[0.0; 3]; SH_L2_COEFF_COUNT],
        }
    }

    /// Construct SH coefficients representing constant isotropic radiance from all directions.
    ///
    /// Evaluating irradiance on any unit normal returns `radiance * pi` (or `radiance` if
    /// pre-divided by `pi`).
    #[must_use]
    pub fn from_constant(radiance: [f32; 3]) -> Self {
        // Constant L0 radiance R projects to c0 = R / Y_0,0 * (4*pi) / (4*pi) = R / SH_C0.
        let mut sh = Self::zero();
        let inv_c0 = 1.0 / SH_C0;
        sh.coeffs[0] = [
            radiance[0] * inv_c0,
            radiance[1] * inv_c0,
            radiance[2] * inv_c0,
        ];
        sh
    }

    /// Evaluate the 9 real SH basis functions at direction `dir` (normalized internally).
    #[must_use]
    pub fn basis(dir: Vec3) -> [f32; SH_L2_COEFF_COUNT] {
        let len_sq = dir.length_squared();
        let d = if len_sq > 1e-12 {
            dir * len_sq.sqrt().recip()
        } else {
            Vec3::Y
        };
        let (x, y, z) = (d.x, d.y, d.z);
        [
            SH_C0,
            SH_C1 * y,
            SH_C1 * z,
            SH_C1 * x,
            SH_C2_0 * x * y,
            SH_C2_0 * y * z,
            SH_C2_1 * (3.0 * z * z - 1.0),
            SH_C2_0 * x * z,
            SH_C2_2 * (x * x - y * y),
        ]
    }

    /// Project a single directional radiance sample with solid-angle `weight`.
    #[must_use]
    pub fn project_direction(dir: Vec3, radiance: [f32; 3], weight: f32) -> Self {
        let mut sh = Self::zero();
        sh.accumulate(dir, radiance, weight);
        sh
    }

    /// Accumulate a directional radiance sample with solid-angle `weight` into `self`.
    pub fn accumulate(&mut self, dir: Vec3, radiance: [f32; 3], weight: f32) {
        if weight == 0.0 || !weight.is_finite() {
            return;
        }
        let b = Self::basis(dir);
        for (c, &bi) in self.coeffs.iter_mut().zip(b.iter()) {
            let w = bi * weight;
            c[0] += radiance[0] * w;
            c[1] += radiance[1] * w;
            c[2] += radiance[2] * w;
        }
    }

    /// Evaluate Lambertian diffuse irradiance (clamped non-negative) along surface `normal`.
    ///
    /// Returns the convolved irradiance divided by `pi` so callers can multiply directly
    /// by diffuse albedo (matching `sampleIrradiance` in `shaders/vulkan.frag`).
    #[must_use]
    pub fn evaluate_irradiance(&self, normal: Vec3) -> [f32; 3] {
        let b = Self::basis(normal);
        let conv = [
            COSINE_A0, COSINE_A1, COSINE_A1, COSINE_A1, COSINE_A2, COSINE_A2, COSINE_A2, COSINE_A2,
            COSINE_A2,
        ];
        let inv_pi = std::f32::consts::FRAC_1_PI;
        let mut out = [0.0f32; 3];
        for i in 0..SH_L2_COEFF_COUNT {
            let w = b[i] * conv[i] * inv_pi;
            out[0] += self.coeffs[i][0] * w;
            out[1] += self.coeffs[i][1] * w;
            out[2] += self.coeffs[i][2] * w;
        }
        [out[0].max(0.0), out[1].max(0.0), out[2].max(0.0)]
    }

    /// Multiply all coefficients by `factor`.
    pub fn scale(&mut self, factor: f32) {
        for c in &mut self.coeffs {
            c[0] *= factor;
            c[1] *= factor;
            c[2] *= factor;
        }
    }

    /// Linearly interpolate between two SH L2 sets.
    #[must_use]
    pub fn lerp(a: &Self, b: &Self, t: f32) -> Self {
        let t = t.clamp(0.0, 1.0);
        let s = 1.0 - t;
        let mut out = Self::zero();
        for i in 0..SH_L2_COEFF_COUNT {
            out.coeffs[i] = [
                a.coeffs[i][0] * s + b.coeffs[i][0] * t,
                a.coeffs[i][1] * s + b.coeffs[i][1] * t,
                a.coeffs[i][2] * s + b.coeffs[i][2] * t,
            ];
        }
        out
    }

    /// Exponentially blend a new sample into `self` using DDGI-style `hysteresis` in `[0, 1]`.
    /// `hysteresis = 0.0` replaces immediately; `0.9` retains 90% of history.
    pub fn blend_hysteresis(&mut self, new_sample: &Self, hysteresis: f32) {
        let h = hysteresis.clamp(0.0, 0.999);
        let w = 1.0 - h;
        for i in 0..SH_L2_COEFF_COUNT {
            self.coeffs[i][0] = self.coeffs[i][0] * h + new_sample.coeffs[i][0] * w;
            self.coeffs[i][1] = self.coeffs[i][1] * h + new_sample.coeffs[i][1] * w;
            self.coeffs[i][2] = self.coeffs[i][2] * h + new_sample.coeffs[i][2] * w;
        }
    }

    /// Pack into std430-aligned GPU representation.
    #[must_use]
    pub fn to_gpu(&self) -> GpuGiProbeData {
        let mut out = GpuGiProbeData::default();
        for i in 0..SH_L2_COEFF_COUNT {
            out.coeffs[i] = [self.coeffs[i][0], self.coeffs[i][1], self.coeffs[i][2], 1.0];
        }
        out
    }
}

/// std430-aligned GPU storage for a single GI probe (9 `vec4` = 144 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuGiProbeData {
    pub coeffs: [[f32; 4]; SH_L2_COEFF_COUNT],
}

/// std140-aligned GPU uniform block describing the GI probe grid (64 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuGiUniforms {
    /// `xyz` = grid world origin, `w` = spacing along X.
    pub origin_spacing_x: [f32; 4],
    /// `x` = spacing along Y, `y` = spacing along Z, `z` = normal bias, `w` = hysteresis.
    pub spacing_yz_bias_hyst: [f32; 4],
    /// `xyz` = grid probe dimensions, `w` = total probe count.
    pub dimensions: [u32; 4],
    /// `x` = enabled (0.0 or 1.0), `y` = intensity, `z` = ray_count, `w` = frame index.
    pub params: [f32; 4],
}

/// Configuration for a world-space axis-aligned GI irradiance probe grid.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GiProbeGridConfig {
    /// Minimum corner `(x, y, z)` of the probe volume in world space.
    pub origin: [f32; 3],
    /// Distance between adjacent probes along `(x, y, z)`.
    pub spacing: [f32; 3],
    /// Number of probes along `(x, y, z)`.
    pub dimensions: [u32; 3],
    /// Whether indirect GI irradiance is added in the main fragment shader.
    pub enabled: bool,
    /// Indirect irradiance multiplier.
    pub intensity: f32,
    /// World-space normal offset applied when sampling the probe grid to reduce self-shadowing/leaking.
    pub bias: f32,
    /// Temporal hysteresis in `[0.0, 0.999]` for dynamic bounce updates.
    pub hysteresis: f32,
    /// Rays traced/integrated per probe during bake/update passes.
    pub ray_count: u32,
}

impl Default for GiProbeGridConfig {
    fn default() -> Self {
        Self {
            origin: [-6.0, 0.5, -6.0],
            spacing: [4.0, 3.0, 4.0],
            dimensions: DEFAULT_GI_DIMENSIONS,
            enabled: false,
            intensity: 1.0,
            bias: 0.05,
            hysteresis: 0.9,
            ray_count: 32,
        }
    }
}

impl GiProbeGridConfig {
    /// Sanitize dimensions, spacing, intensity, bias, hysteresis, and ray count.
    #[must_use]
    pub fn clamp_and_validate(&self) -> Self {
        let mut dx = self.dimensions[0].max(1);
        let mut dy = self.dimensions[1].max(1);
        let mut dz = self.dimensions[2].max(1);
        while (dx as usize)
            .saturating_mul(dy as usize)
            .saturating_mul(dz as usize)
            > MAX_GI_PROBES
        {
            if dx >= dy && dx >= dz && dx > 1 {
                dx -= 1;
            } else if dz >= dy && dz > 1 {
                dz -= 1;
            } else if dy > 1 {
                dy -= 1;
            } else {
                break;
            }
        }
        let spacing = [
            if self.spacing[0].is_finite() {
                self.spacing[0].max(0.05)
            } else {
                1.0
            },
            if self.spacing[1].is_finite() {
                self.spacing[1].max(0.05)
            } else {
                1.0
            },
            if self.spacing[2].is_finite() {
                self.spacing[2].max(0.05)
            } else {
                1.0
            },
        ];
        Self {
            origin: [
                if self.origin[0].is_finite() {
                    self.origin[0]
                } else {
                    0.0
                },
                if self.origin[1].is_finite() {
                    self.origin[1]
                } else {
                    0.0
                },
                if self.origin[2].is_finite() {
                    self.origin[2]
                } else {
                    0.0
                },
            ],
            spacing,
            dimensions: [dx, dy, dz],
            enabled: self.enabled,
            intensity: if self.intensity.is_finite() {
                self.intensity.max(0.0)
            } else {
                1.0
            },
            bias: if self.bias.is_finite() {
                self.bias.max(0.0)
            } else {
                0.05
            },
            hysteresis: if self.hysteresis.is_finite() {
                self.hysteresis.clamp(0.0, 0.999)
            } else {
                0.9
            },
            ray_count: self.ray_count.clamp(8, 256),
        }
    }

    /// Total number of probes in this grid.
    #[must_use]
    pub fn probe_count(&self) -> usize {
        (self.dimensions[0] as usize)
            .saturating_mul(self.dimensions[1] as usize)
            .saturating_mul(self.dimensions[2] as usize)
    }

    /// World-space extent `(size_x, size_y, size_z)` spanned from first to last probe.
    #[must_use]
    pub fn grid_extent(&self) -> Vec3 {
        Vec3::new(
            self.spacing[0] * self.dimensions[0].saturating_sub(1) as f32,
            self.spacing[1] * self.dimensions[1].saturating_sub(1) as f32,
            self.spacing[2] * self.dimensions[2].saturating_sub(1) as f32,
        )
    }

    /// Pack into std140 GPU uniform block.
    #[must_use]
    pub fn to_gpu_uniforms(&self, frame_index: u32) -> GpuGiUniforms {
        let cfg = self.clamp_and_validate();
        GpuGiUniforms {
            origin_spacing_x: [cfg.origin[0], cfg.origin[1], cfg.origin[2], cfg.spacing[0]],
            spacing_yz_bias_hyst: [cfg.spacing[1], cfg.spacing[2], cfg.bias, cfg.hysteresis],
            dimensions: [
                cfg.dimensions[0],
                cfg.dimensions[1],
                cfg.dimensions[2],
                cfg.probe_count() as u32,
            ],
            params: [
                if cfg.enabled { 1.0 } else { 0.0 },
                cfg.intensity,
                cfg.ray_count as f32,
                frame_index as f32,
            ],
        }
    }
}

/// CPU-side SH L2 irradiance probe grid supporting trilinear lookup, analytical baking,
/// and GPU SSBO packing.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GiProbeGrid {
    pub config: GiProbeGridConfig,
    pub probes: Vec<ShL2>,
}

impl Default for GiProbeGrid {
    fn default() -> Self {
        Self::new(GiProbeGridConfig::default())
    }
}

impl GiProbeGrid {
    /// Allocate a new zero-initialized probe grid from `config`.
    #[must_use]
    pub fn new(config: GiProbeGridConfig) -> Self {
        let config = config.clamp_and_validate();
        let count = config.probe_count();
        Self {
            config,
            probes: vec![ShL2::zero(); count],
        }
    }

    /// Reconfigure the grid dimensions/placement, clearing probes if the dimensions changed.
    pub fn resize(&mut self, config: GiProbeGridConfig) {
        let config = config.clamp_and_validate();
        let dims_changed = config.dimensions != self.config.dimensions;
        self.config = config;
        if dims_changed {
            self.probes = vec![ShL2::zero(); self.config.probe_count()];
        }
    }

    /// Number of probes currently stored.
    #[must_use]
    pub fn probe_count(&self) -> usize {
        self.probes.len()
    }

    /// Convert 3D probe coordinates `(x, y, z)` to flat array index.
    #[must_use]
    pub fn flat_index(&self, x: u32, y: u32, z: u32) -> Option<usize> {
        let [dx, dy, dz] = self.config.dimensions;
        if x >= dx || y >= dy || z >= dz {
            return None;
        }
        Some(((z * dy + y) * dx + x) as usize)
    }

    /// World-space position of probe `(x, y, z)`.
    #[must_use]
    pub fn probe_world_position(&self, x: u32, y: u32, z: u32) -> Option<Vec3> {
        self.flat_index(x, y, z)?;
        Some(Vec3::new(
            self.config.origin[0] + x as f32 * self.config.spacing[0],
            self.config.origin[1] + y as f32 * self.config.spacing[1],
            self.config.origin[2] + z as f32 * self.config.spacing[2],
        ))
    }

    /// Borrow probe `(x, y, z)`.
    #[must_use]
    pub fn probe(&self, x: u32, y: u32, z: u32) -> Option<&ShL2> {
        let idx = self.flat_index(x, y, z)?;
        self.probes.get(idx)
    }

    /// Mutably borrow probe `(x, y, z)`.
    #[must_use]
    pub fn probe_mut(&mut self, x: u32, y: u32, z: u32) -> Option<&mut ShL2> {
        let idx = self.flat_index(x, y, z)?;
        self.probes.get_mut(idx)
    }

    /// Uniformly distributed direction on the unit sphere using a Fibonacci spiral.
    #[must_use]
    pub fn fibonacci_sphere_dir(index: u32, total: u32) -> Vec3 {
        let n = total.max(1) as f32;
        let golden_angle = std::f32::consts::PI * (3.0 - 5.0_f32.sqrt());
        let y = 1.0 - ((index as f32 + 0.5) / n) * 2.0;
        let radius = (1.0 - y * y).max(0.0).sqrt();
        let theta = golden_angle * index as f32;
        Vec3::new(theta.cos() * radius, y, theta.sin() * radius)
    }

    /// Sample trilinearly interpolated irradiance at `world_pos` along `normal`.
    /// Coordinates outside the grid are smoothly clamped to the boundary probes.
    #[must_use]
    pub fn sample_irradiance(&self, world_pos: Vec3, normal: Vec3) -> [f32; 3] {
        if self.probes.is_empty() || !world_pos.is_finite() {
            return [0.0; 3];
        }
        let n = if normal.is_finite() && normal.length_squared() > 1e-12 {
            normal.normalize()
        } else {
            Vec3::Y
        };
        let biased = world_pos + n * self.config.bias;
        if !biased.is_finite() {
            return [0.0; 3];
        }
        let [dx, dy, dz] = self.config.dimensions;
        let origin = Vec3::from_array(self.config.origin);
        let spacing = Vec3::from_array(self.config.spacing);

        let safe_coord = |v: f32, max: f32| if v.is_finite() { v.clamp(0.0, max) } else { 0.0 };
        let gx = safe_coord((biased.x - origin.x) / spacing.x, dx.saturating_sub(1) as f32);
        let gy = safe_coord((biased.y - origin.y) / spacing.y, dy.saturating_sub(1) as f32);
        let gz = safe_coord((biased.z - origin.z) / spacing.z, dz.saturating_sub(1) as f32);

        let x0 = (gx.floor() as u32).min(dx.saturating_sub(1));
        let y0 = (gy.floor() as u32).min(dy.saturating_sub(1));
        let z0 = (gz.floor() as u32).min(dz.saturating_sub(1));
        let x1 = (x0 + 1).min(dx.saturating_sub(1));
        let y1 = (y0 + 1).min(dy.saturating_sub(1));
        let z1 = (z0 + 1).min(dz.saturating_sub(1));

        let fx = (gx - x0 as f32).clamp(0.0, 1.0);
        let fy = (gy - y0 as f32).clamp(0.0, 1.0);
        let fz = (gz - z0 as f32).clamp(0.0, 1.0);

        let get_sh = |x: u32, y: u32, z: u32| -> &ShL2 {
            let idx = ((z * dy + y) * dx + x) as usize;
            &self.probes[idx.min(self.probes.len() - 1)]
        };

        let c00 = ShL2::lerp(get_sh(x0, y0, z0), get_sh(x1, y0, z0), fx);
        let c10 = ShL2::lerp(get_sh(x0, y1, z0), get_sh(x1, y1, z0), fx);
        let c01 = ShL2::lerp(get_sh(x0, y0, z1), get_sh(x1, y0, z1), fx);
        let c11 = ShL2::lerp(get_sh(x0, y1, z1), get_sh(x1, y1, z1), fx);
        let c0 = ShL2::lerp(&c00, &c10, fy);
        let c1 = ShL2::lerp(&c01, &c11, fy);
        let blended = ShL2::lerp(&c0, &c1, fz);

        let irr = blended.evaluate_irradiance(n);
        let s = self.config.intensity;
        [irr[0] * s, irr[1] * s, irr[2] * s]
    }

    /// Analytically bake sky/ground hemisphere, directional sun bounce, and attenuated local
    /// lights into every probe using Fibonacci-sphere quadrature.
    ///
    /// `local_lights` entries are `(position, color, intensity, range)`.
    #[allow(clippy::too_many_arguments)]
    pub fn bake_analytical(
        &mut self,
        sky_color: [f32; 3],
        ground_color: [f32; 3],
        sun_dir: Vec3,
        sun_color: [f32; 3],
        sun_intensity: f32,
        local_lights: &[(Vec3, [f32; 3], f32, f32)],
        hysteresis: f32,
    ) {
        let [dx, dy, dz] = self.config.dimensions;
        let ray_count = self.config.ray_count.max(8);
        let weight = 4.0 * std::f32::consts::PI / ray_count as f32;
        let sun = if sun_dir.length_squared() > 1e-12 {
            sun_dir.normalize()
        } else {
            Vec3::new(0.3, 0.8, 0.4).normalize()
        };

        // Precompute Fibonacci directions and SH L2 basis functions once outside the probe loop.
        let mut base_sample = ShL2::zero();
        for r in 0..ray_count {
            let dir = Self::fibonacci_sphere_dir(r, ray_count);
            let basis = ShL2::basis(dir);
            let up = dir.y * 0.5 + 0.5;
            let mut rad = [
                ground_color[0] * (1.0 - up) + sky_color[0] * up,
                ground_color[1] * (1.0 - up) + sky_color[1] * up,
                ground_color[2] * (1.0 - up) + sky_color[2] * up,
            ];
            // Soft directional sky/ground bounce contribution.
            let sun_lobe = dir.dot(sun).max(0.0).powi(4) * sun_intensity * 0.25;
            rad[0] += sun_color[0] * sun_lobe;
            rad[1] += sun_color[1] * sun_lobe;
            rad[2] += sun_color[2] * sun_lobe;
            for (c, &bi) in base_sample.coeffs.iter_mut().zip(basis.iter()) {
                let w = bi * weight;
                c[0] += rad[0] * w;
                c[1] += rad[1] * w;
                c[2] += rad[2] * w;
            }
        }

        for z in 0..dz {
            for y in 0..dy {
                for x in 0..dx {
                    let Some(idx) = self.flat_index(x, y, z) else {
                        continue;
                    };
                    let pos = Vec3::new(
                        self.config.origin[0] + x as f32 * self.config.spacing[0],
                        self.config.origin[1] + y as f32 * self.config.spacing[1],
                        self.config.origin[2] + z as f32 * self.config.spacing[2],
                    );

                    let mut sample = base_sample;

                    // Project nearby local lights directly for crisp SH L1/L2 bounce directionality.
                    for &(lpos, lcol, lintensity, lrange) in local_lights {
                        if lintensity <= 0.0 || lrange <= 0.0 {
                            continue;
                        }
                        let to_light = lpos - pos;
                        let dist = to_light.length();
                        if dist >= lrange {
                            continue;
                        }
                        let dir = if dist > 1e-4 { to_light / dist } else { Vec3::Y };
                        let norm_dist = (dist / lrange).clamp(0.0, 1.0);
                        let window = (1.0 - norm_dist * norm_dist).max(0.0);
                        let atten = (window * window) / (1.0 + dist * dist);
                        let strength = lintensity * atten;
                        sample.accumulate(
                            dir,
                            [lcol[0] * strength, lcol[1] * strength, lcol[2] * strength],
                            1.0,
                        );
                    }

                    if hysteresis <= 0.0 {
                        self.probes[idx] = sample;
                    } else {
                        self.probes[idx].blend_hysteresis(&sample, hysteresis);
                    }
                }
            }
        }
    }

    /// Pack all probes into a new `Vec<GpuGiProbeData>`.
    #[must_use]
    pub fn pack_gpu_probes(&self) -> Vec<GpuGiProbeData> {
        let mut out = Vec::with_capacity(self.probes.len());
        self.pack_gpu_probes_into(&mut out);
        out
    }

    /// Pack all probes into a reusable `Vec<GpuGiProbeData>`.
    pub fn pack_gpu_probes_into(&self, out: &mut Vec<GpuGiProbeData>) {
        out.clear();
        out.reserve(self.probes.len());
        for p in &self.probes {
            out.push(p.to_gpu());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sh_l2_constant_and_directional_irradiance() {
        let c = ShL2::from_constant([0.5, 0.25, 0.75]);
        let up = c.evaluate_irradiance(Vec3::Y);
        let down = c.evaluate_irradiance(Vec3::NEG_Y);
        for ch in 0..3 {
            assert!((up[ch] - down[ch]).abs() < 1e-4);
        }
        assert!((up[0] - 0.5).abs() < 1e-3);
        assert!((up[1] - 0.25).abs() < 1e-3);
        assert!((up[2] - 0.75).abs() < 1e-3);

        let mut dir_sh = ShL2::zero();
        dir_sh.accumulate(Vec3::Y, [1.0, 1.0, 1.0], 1.0);
        assert!(dir_sh.evaluate_irradiance(Vec3::Y)[0] > dir_sh.evaluate_irradiance(Vec3::NEG_Y)[0]);
    }

    #[test]
    fn test_gi_probe_grid_trilinear_and_bake() {
        let cfg = GiProbeGridConfig {
            origin: [0.0, 0.0, 0.0],
            spacing: [2.0, 2.0, 2.0],
            dimensions: [2, 2, 2],
            enabled: true,
            intensity: 1.0,
            bias: 0.0,
            hysteresis: 0.5,
            ray_count: 32,
        };
        let mut grid = GiProbeGrid::new(cfg);
        assert_eq!(grid.probe_count(), 8);
        *grid.probe_mut(0, 0, 0).unwrap() = ShL2::from_constant([0.0, 0.0, 0.0]);
        *grid.probe_mut(1, 0, 0).unwrap() = ShL2::from_constant([1.0, 0.0, 0.0]);
        let mid = grid.sample_irradiance(Vec3::new(1.0, 0.0, 0.0), Vec3::Y);
        assert!((mid[0] - 0.5).abs() < 1e-3, "got {mid:?}");

        grid.bake_analytical(
            [0.4, 0.6, 0.9],
            [0.2, 0.2, 0.15],
            Vec3::new(0.0, 1.0, 0.0),
            [1.0, 0.95, 0.85],
            2.0,
            &[],
            0.0,
        );
        let up = grid.sample_irradiance(Vec3::new(1.0, 1.0, 1.0), Vec3::Y);
        let down = grid.sample_irradiance(Vec3::new(1.0, 1.0, 1.0), Vec3::NEG_Y);
        assert!(up[2] > down[2], "sky should dominate +Y over -Y");
    }
}
