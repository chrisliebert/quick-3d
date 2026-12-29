// Copyright (C) 2016-2026 Chris Liebert
//! WebGPU HDR offscreen target and ordered `PassNode` post-processing compositor (`B-165`).
//!
//! Covers half-resolution SSAO compute, threshold/downsample/separable-Gaussian bloom,
//! linear-HDR distance/height exponential fog + aerial perspective, exposure and tonemapper
//! selection (ACES/AgX/Reinhard/None), FXAA compute, cubic 3D LUT color grading, Depth of
//! Field bokeh, camera Motion Blur, and a fullscreen blit/present pass.
//!
//! Capability fallbacks:
//! - When `!caps.float32_filterable`, depth sampling strictly uses non-filtering samplers /
//!   `textureLoad` (which is also required for core WebGPU `Depth32Float` textures).
//! - When `!caps.compute`, compute passes are skipped cleanly and the fullscreen blit shader
//!   applies exposure + tonemapping directly from the `Rgba16Float` HDR target.

use std::collections::HashMap;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};

use crate::backend::BackendCapabilities;
use crate::backend::webgpu::resources::{create_buffer_init, webgpu_clip_matrix};
use crate::backend::webgpu::shaders;
#[cfg(not(target_arch = "wasm32"))]
use crate::renderer::{
    BloomConfig, DepthOfFieldConfig, FogConfig, FxaaConfig, LutConfig, MotionBlurConfig,
    PassNode, PostPass, RendererError, SsaoConfig, TonemapMode,
};
#[cfg(target_arch = "wasm32")]
use crate::renderer_wasm::RendererError;

/// HDR offscreen color target format used across the WebGPU compositor.
pub const HDR_COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Maximum bloom downsample/blur mip levels (matches `shaders/wgsl/post_composite.comp.wgsl`).
pub const MAX_BLOOM_MIPS: usize = 5;

/// Number of hemisphere samples in `ssao.comp.wgsl`.
pub const SSAO_KERNEL_LEN: usize = 16;

/// Default cubic edge length for the identity 3D color-grading LUT.
pub const DEFAULT_LUT_EDGE: u32 = 16;

/// Inline WGSL fullscreen blit / fallback tonemap shader presenting the compositor output.
pub const HDR_BLIT_WGSL: &str = r#"
struct BlitParams {
    // x = inline_tonemap (0/1), y = exposure, z = tonemap_mode (0=none,1=aces,2=agx,3=reinhard), w = encode_srgb (0/1)
    params: vec4<f32>,
}

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_sampler: sampler;
@group(0) @binding(2) var<uniform> bp: BlitParams;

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

fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {
    return clamp((x * (2.51 * x + vec3<f32>(0.03))) / (x * (2.43 * x + vec3<f32>(0.59)) + vec3<f32>(0.14)), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn agx_tonemap(color_in: vec3<f32>) -> vec3<f32> {
    let agx_inset = mat3x3<f32>(
        vec3<f32>(0.84247906, 0.04232824, 0.04237565),
        vec3<f32>(0.07843360, 0.87846864, 0.07843360),
        vec3<f32>(0.07922375, 0.07916613, 0.87914297),
    );
    let agx_outset = mat3x3<f32>(
        vec3<f32>( 1.19687900, -0.05289685, -0.05297163),
        vec3<f32>(-0.09802088,  1.15190313, -0.09804345),
        vec3<f32>(-0.09902974, -0.09896118,  1.15107368),
    );
    var c = clamp(agx_inset * max(color_in, vec3<f32>(0.0)), vec3<f32>(1e-10), vec3<f32>(1e10));
    c = clamp((log2(c) - vec3<f32>(-12.47393)) / (4.026069 - (-12.47393)), vec3<f32>(0.0), vec3<f32>(1.0));
    let x2 = c * c;
    let x4 = x2 * x2;
    c = 15.5 * x4 * x2 - 40.14 * x4 * c + 31.96 * x4 - 6.868 * x2 * c + 0.4298 * x2 + 0.1191 * c - vec3<f32>(0.00232);
    c = agx_outset * max(c, vec3<f32>(0.0));
    return clamp(pow(max(c, vec3<f32>(0.0)), vec3<f32>(2.2)), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn reinhard_tonemap(x_in: vec3<f32>) -> vec3<f32> {
    let x = max(x_in, vec3<f32>(0.0));
    return x / (vec3<f32>(1.0) + x);
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let x = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    let lo = x * 12.92;
    let hi = 1.055 * pow(max(x, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055);
    return select(hi, lo, x <= vec3<f32>(0.0031308));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let src = textureSampleLevel(src_tex, src_sampler, in.uv, 0.0);
    var rgb = max(src.rgb, vec3<f32>(0.0));
    if (bp.params.x > 0.5) {
        rgb = rgb * max(bp.params.y, 0.0);
        let mode = i32(bp.params.z + 0.5);
        if (mode == 1) {
            rgb = aces_tonemap(rgb);
        } else if (mode == 2) {
            rgb = agx_tonemap(rgb);
        } else if (mode == 3) {
            rgb = reinhard_tonemap(rgb);
        }
    }
    if (bp.params.w > 0.5) {
        rgb = linear_to_srgb(rgb);
    }
    return vec4<f32>(rgb, clamp(src.a, 0.0, 1.0));
}
"#;

/// Portable tonemapping selector matching `renderer::post::TonemapMode`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum WebGpuTonemapMode {
    #[default]
    Aces,
    Agx,
    Reinhard,
    None,
}

impl WebGpuTonemapMode {
    #[inline]
    #[must_use]
    pub const fn as_shader_id(self) -> f32 {
        match self {
            WebGpuTonemapMode::None => 0.0,
            WebGpuTonemapMode::Aces => 1.0,
            WebGpuTonemapMode::Agx => 2.0,
            WebGpuTonemapMode::Reinhard => 3.0,
        }
    }
}

/// Portable compositor pass identifier matching `renderer::post::PostPass`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum WebGpuPostPass {
    Lit,
    Ssao,
    Ssr,
    Oit,
    Bloom,
    Tonemap,
    DepthOfField,
    MotionBlur,
    ColorGrading,
    Fxaa,
    Ui,
}

/// Portable compositor pass node matching `renderer::post::PassNode`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct WebGpuPassNode {
    pub pass: WebGpuPostPass,
    pub enabled: bool,
}

impl WebGpuPassNode {
    #[must_use]
    pub const fn new(pass: WebGpuPostPass, enabled: bool) -> Self {
        Self { pass, enabled }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl From<TonemapMode> for WebGpuTonemapMode {
    fn from(m: TonemapMode) -> Self {
        match m {
            TonemapMode::Aces => WebGpuTonemapMode::Aces,
            TonemapMode::Agx => WebGpuTonemapMode::Agx,
            TonemapMode::Reinhard => WebGpuTonemapMode::Reinhard,
            TonemapMode::None => WebGpuTonemapMode::None,
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl From<WebGpuTonemapMode> for TonemapMode {
    fn from(m: WebGpuTonemapMode) -> Self {
        match m {
            WebGpuTonemapMode::Aces => TonemapMode::Aces,
            WebGpuTonemapMode::Agx => TonemapMode::Agx,
            WebGpuTonemapMode::Reinhard => TonemapMode::Reinhard,
            WebGpuTonemapMode::None => TonemapMode::None,
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl From<PostPass> for WebGpuPostPass {
    fn from(p: PostPass) -> Self {
        match p {
            PostPass::Lit => WebGpuPostPass::Lit,
            PostPass::Ssao => WebGpuPostPass::Ssao,
            PostPass::Ssr => WebGpuPostPass::Ssr,
            PostPass::Oit => WebGpuPostPass::Oit,
            PostPass::Bloom => WebGpuPostPass::Bloom,
            PostPass::Tonemap => WebGpuPostPass::Tonemap,
            PostPass::DepthOfField => WebGpuPostPass::DepthOfField,
            PostPass::MotionBlur => WebGpuPostPass::MotionBlur,
            PostPass::ColorGrading => WebGpuPostPass::ColorGrading,
            PostPass::Fxaa => WebGpuPostPass::Fxaa,
            PostPass::Ui => WebGpuPostPass::Ui,
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl From<WebGpuPostPass> for PostPass {
    fn from(p: WebGpuPostPass) -> Self {
        match p {
            WebGpuPostPass::Lit => PostPass::Lit,
            WebGpuPostPass::Ssao => PostPass::Ssao,
            WebGpuPostPass::Ssr => PostPass::Ssr,
            WebGpuPostPass::Oit => PostPass::Oit,
            WebGpuPostPass::Bloom => PostPass::Bloom,
            WebGpuPostPass::Tonemap => PostPass::Tonemap,
            WebGpuPostPass::DepthOfField => PostPass::DepthOfField,
            WebGpuPostPass::MotionBlur => PostPass::MotionBlur,
            WebGpuPostPass::ColorGrading => PostPass::ColorGrading,
            WebGpuPostPass::Fxaa => PostPass::Fxaa,
            WebGpuPostPass::Ui => PostPass::Ui,
        }
    }
}

/// Portable runtime settings for the full WebGPU post-processing stack.
#[derive(Clone, Debug)]
pub struct WebGpuPostSettings {
    pub chain: Vec<WebGpuPassNode>,
    pub tonemap_enabled: bool,
    pub tonemap_mode: WebGpuTonemapMode,
    pub exposure: f32,
    pub bloom_threshold: f32,
    pub bloom_knee: f32,
    pub bloom_intensity: f32,
    pub bloom_mip_levels: usize,
    pub bloom_blur_sigma: f32,
    pub ssao_radius: f32,
    pub ssao_bias: f32,
    pub ssao_intensity: f32,
    pub ssao_power: f32,
    pub fog_enabled: bool,
    pub fog_color: [f32; 3],
    pub fog_density: f32,
    pub fog_start_distance: f32,
    pub fog_max_opacity: f32,
    pub fog_height_density: f32,
    pub fog_height_falloff: f32,
    pub fog_height_base: f32,
    pub fog_horizon_color: [f32; 3],
    pub fog_aerial_perspective: f32,
    pub fog_sun_color: [f32; 3],
    pub fog_sun_intensity: f32,
    pub fog_sun_exponent: f32,
    pub fxaa_enabled: bool,
    pub fxaa_edge_threshold: f32,
    pub fxaa_edge_threshold_min: f32,
    pub fxaa_subpix_quality: f32,
    pub fxaa_max_steps: u32,
    pub lut_enabled: bool,
    pub lut_intensity: f32,
    pub lut_size: u32,
    pub dof_enabled: bool,
    pub dof_focus_distance: f32,
    pub dof_focus_range: f32,
    pub dof_max_blur_radius: f32,
    pub dof_near_blur_scale: f32,
    pub dof_far_blur_scale: f32,
    pub motion_blur_enabled: bool,
    pub motion_blur_strength: f32,
    pub motion_blur_max_velocity_px: f32,
    pub motion_blur_sample_count: u32,
}

impl Default for WebGpuPostSettings {
    fn default() -> Self {
        Self {
            chain: vec![
                WebGpuPassNode::new(WebGpuPostPass::Lit, true),
                WebGpuPassNode::new(WebGpuPostPass::Ssao, true),
                WebGpuPassNode::new(WebGpuPostPass::Ssr, true),
                WebGpuPassNode::new(WebGpuPostPass::Bloom, true),
                WebGpuPassNode::new(WebGpuPostPass::Tonemap, true),
                WebGpuPassNode::new(WebGpuPostPass::Ui, true),
            ],
            tonemap_enabled: true,
            tonemap_mode: WebGpuTonemapMode::Aces,
            exposure: 1.0,
            bloom_threshold: 1.0,
            bloom_knee: 0.5,
            bloom_intensity: 0.25,
            bloom_mip_levels: MAX_BLOOM_MIPS,
            bloom_blur_sigma: 2.0,
            ssao_radius: 0.5,
            ssao_bias: 0.025,
            ssao_intensity: 0.85,
            ssao_power: 1.4,
            fog_enabled: false,
            fog_color: [0.55, 0.65, 0.78],
            fog_density: 0.015,
            fog_start_distance: 2.0,
            fog_max_opacity: 1.0,
            fog_height_density: 0.02,
            fog_height_falloff: 0.12,
            fog_height_base: 0.0,
            fog_horizon_color: [0.72, 0.80, 0.92],
            fog_aerial_perspective: 0.65,
            fog_sun_color: [1.0, 0.88, 0.68],
            fog_sun_intensity: 0.35,
            fog_sun_exponent: 12.0,
            fxaa_enabled: false,
            fxaa_edge_threshold: 0.166,
            fxaa_edge_threshold_min: 0.0625,
            fxaa_subpix_quality: 0.75,
            fxaa_max_steps: 8,
            lut_enabled: false,
            lut_intensity: 1.0,
            lut_size: DEFAULT_LUT_EDGE,
            dof_enabled: false,
            dof_focus_distance: 10.0,
            dof_focus_range: 5.0,
            dof_max_blur_radius: 8.0,
            dof_near_blur_scale: 1.0,
            dof_far_blur_scale: 1.0,
            motion_blur_enabled: false,
            motion_blur_strength: 0.5,
            motion_blur_max_velocity_px: 24.0,
            motion_blur_sample_count: 8,
        }
    }
}

impl WebGpuPostSettings {
    /// Returns `true` when `pass` is present and enabled in the normalized pass chain.
    #[inline]
    #[must_use]
    pub fn is_pass_enabled(&self, pass: WebGpuPostPass) -> bool {
        self.chain.iter().any(|n| n.pass == pass && n.enabled)
    }

    /// Enable or disable `pass` in the compositor chain, appending it if missing.
    pub fn set_pass_enabled(&mut self, pass: WebGpuPostPass, enabled: bool) {
        if let Some(node) = self.chain.iter_mut().find(|n| n.pass == pass) {
            node.enabled = enabled;
        } else {
            self.chain.push(WebGpuPassNode::new(pass, enabled));
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn set_chain(&mut self, chain: &[PassNode]) {
        let normalized = crate::renderer::normalize_post_chain(chain);
        self.chain = normalized
            .into_iter()
            .map(|n| WebGpuPassNode::new(n.pass.into(), n.enabled))
            .collect();
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn native_chain(&self) -> Vec<PassNode> {
        self.chain
            .iter()
            .map(|n| PassNode::new(n.pass.into()).with_enabled(n.enabled))
            .collect()
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn set_bloom_config(&mut self, cfg: BloomConfig) {
        self.bloom_threshold = cfg.threshold;
        self.bloom_knee = cfg.knee;
        self.bloom_intensity = cfg.intensity;
        self.bloom_mip_levels = cfg.mip_levels.clamp(1, MAX_BLOOM_MIPS);
        self.bloom_blur_sigma = cfg.blur_sigma;
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn bloom_config(&self) -> BloomConfig {
        BloomConfig {
            threshold: self.bloom_threshold,
            knee: self.bloom_knee,
            intensity: self.bloom_intensity,
            mip_levels: self.bloom_mip_levels,
            blur_sigma: self.bloom_blur_sigma,
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn set_ssao_config(&mut self, cfg: SsaoConfig) {
        self.ssao_radius = cfg.radius;
        self.ssao_bias = cfg.bias;
        self.ssao_intensity = cfg.intensity;
        self.ssao_power = cfg.power;
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn ssao_config(&self) -> SsaoConfig {
        SsaoConfig {
            radius: self.ssao_radius,
            bias: self.ssao_bias,
            intensity: self.ssao_intensity,
            power: self.ssao_power,
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn set_fog_config(&mut self, cfg: FogConfig) {
        self.fog_enabled = cfg.enabled;
        self.fog_color = cfg.color;
        self.fog_density = cfg.density;
        self.fog_start_distance = cfg.start_distance;
        self.fog_max_opacity = cfg.max_opacity;
        self.fog_height_density = cfg.height_density;
        self.fog_height_falloff = cfg.height_falloff;
        self.fog_height_base = cfg.height_base;
        self.fog_horizon_color = cfg.horizon_color;
        self.fog_aerial_perspective = cfg.aerial_perspective;
        self.fog_sun_color = cfg.sun_color;
        self.fog_sun_intensity = cfg.sun_intensity;
        self.fog_sun_exponent = cfg.sun_exponent;
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn fog_config(&self) -> FogConfig {
        FogConfig {
            enabled: self.fog_enabled,
            color: self.fog_color,
            density: self.fog_density,
            start_distance: self.fog_start_distance,
            max_opacity: self.fog_max_opacity,
            height_density: self.fog_height_density,
            height_falloff: self.fog_height_falloff,
            height_base: self.fog_height_base,
            horizon_color: self.fog_horizon_color,
            aerial_perspective: self.fog_aerial_perspective,
            sun_color: self.fog_sun_color,
            sun_intensity: self.fog_sun_intensity,
            sun_exponent: self.fog_sun_exponent,
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn set_fxaa_config(&mut self, cfg: FxaaConfig) {
        let (_, _, _, steps) = cfg.quality.params();
        self.fxaa_enabled = cfg.enabled;
        self.fxaa_edge_threshold = cfg.edge_threshold;
        self.fxaa_edge_threshold_min = cfg.edge_threshold_min;
        self.fxaa_subpix_quality = cfg.subpix_quality;
        self.fxaa_max_steps = steps;
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn fxaa_config(&self) -> FxaaConfig {
        let quality = match self.fxaa_max_steps {
            0..=4 => crate::renderer::FxaaQuality::Low,
            5..=8 => crate::renderer::FxaaQuality::Medium,
            9..=12 => crate::renderer::FxaaQuality::High,
            _ => crate::renderer::FxaaQuality::Extreme,
        };
        FxaaConfig {
            enabled: self.fxaa_enabled,
            quality,
            edge_threshold: self.fxaa_edge_threshold,
            edge_threshold_min: self.fxaa_edge_threshold_min,
            subpix_quality: self.fxaa_subpix_quality,
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn set_lut_config(&mut self, cfg: LutConfig) {
        self.lut_enabled = cfg.enabled;
        self.lut_intensity = cfg.intensity.clamp(0.0, 1.0);
        if cfg.size >= 2 {
            self.lut_size = cfg.size;
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn lut_config(&self) -> LutConfig {
        LutConfig {
            enabled: self.lut_enabled,
            intensity: self.lut_intensity,
            size: self.lut_size,
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn set_dof_config(&mut self, cfg: DepthOfFieldConfig) {
        self.dof_enabled = cfg.enabled;
        self.dof_focus_distance = cfg.focus_distance;
        self.dof_focus_range = cfg.focus_range;
        self.dof_max_blur_radius = cfg.max_blur_radius;
        self.dof_near_blur_scale = cfg.near_blur_scale;
        self.dof_far_blur_scale = cfg.far_blur_scale;
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn dof_config(&self) -> DepthOfFieldConfig {
        DepthOfFieldConfig {
            enabled: self.dof_enabled,
            focus_distance: self.dof_focus_distance,
            focus_range: self.dof_focus_range,
            max_blur_radius: self.dof_max_blur_radius,
            near_blur_scale: self.dof_near_blur_scale,
            far_blur_scale: self.dof_far_blur_scale,
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn set_motion_blur_config(&mut self, cfg: MotionBlurConfig) {
        self.motion_blur_enabled = cfg.enabled;
        self.motion_blur_strength = cfg.strength;
        self.motion_blur_max_velocity_px = cfg.max_velocity_px;
        self.motion_blur_sample_count = cfg.sample_count.clamp(1, 16);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn motion_blur_config(&self) -> MotionBlurConfig {
        MotionBlurConfig {
            enabled: self.motion_blur_enabled,
            strength: self.motion_blur_strength,
            max_velocity_px: self.motion_blur_max_velocity_px,
            sample_count: self.motion_blur_sample_count,
        }
    }
}

/// Summary of which post-processing passes executed in a frame.
#[derive(Copy, Clone, Debug, Default)]
pub struct PostFrameStats {
    pub ssao_ran: bool,
    pub bloom_ran: bool,
    pub composite_ran: bool,
    pub dof_ran: bool,
    pub motion_blur_ran: bool,
    pub lut_ran: bool,
    pub fxaa_ran: bool,
    pub used_compute_fallback: bool,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct SsaoUniforms {
    proj: [[f32; 4]; 4],
    inv_proj: [[f32; 4]; 4],
    params: [f32; 4],
    kernel: [[f32; 4]; SSAO_KERNEL_LEN],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct BloomDownsampleUniforms {
    params: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct BloomBlurUniforms {
    step_and_unused: [f32; 4],
    weights0: [f32; 4],
    weights1: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct FogUniforms {
    inv_view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 4],
    sun_dir_and_active: [f32; 4],
    color_and_density: [f32; 4],
    height_and_start: [f32; 4],
    height_base_and_aerial: [f32; 4],
    horizon_color: [f32; 4],
    sun_color: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct PostCompositeUniforms {
    params: [f32; 4],     // x=bloomIntensity, y=activeBloomMips, z=bloomActive, w=ssaoActive
    oit_params: [f32; 4], // x=oitActive, y=tonemapActive, z=exposure, w=tonemapMode
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct FxaaUniforms {
    params: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct LutUniforms {
    params: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct DofUniforms {
    params0: [f32; 4],
    params1: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct MotionBlurUniforms {
    inv_view_proj: [[f32; 4]; 4],
    prev_view_proj: [[f32; 4]; 4],
    params: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct BlitUniforms {
    params: [f32; 4],
}

/// Portable 9-tap separable Gaussian weights matching `renderer::post::gaussian_kernel_5_weights`.
#[must_use]
pub fn gaussian_weights_5(sigma: f32) -> [f32; 5] {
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

/// Portable Fibonacci hemisphere SSAO kernel (`z >= 0`, quadratically biased near origin).
#[must_use]
pub fn build_ssao_kernel() -> [[f32; 4]; SSAO_KERNEL_LEN] {
    let mut out = [[0.0f32; 4]; SSAO_KERNEL_LEN];
    const GOLDEN_ANGLE: f32 = 2.399_963_2;
    for (i, slot) in out.iter_mut().enumerate() {
        let t = (i as f32 + 0.5) / SSAO_KERNEL_LEN as f32;
        let z = 1.0 - t;
        let r = (1.0 - z * z).max(0.0).sqrt();
        let theta = i as f32 * GOLDEN_ANGLE;
        let raw = Vec3::new(r * theta.cos(), r * theta.sin(), z).normalize_or_zero();
        let dir = if raw.length_squared() > 0.0 {
            raw
        } else {
            Vec3::Z
        };
        let frac = i as f32 / SSAO_KERNEL_LEN as f32;
        let scale = 0.1 + 0.9 * (frac * frac);
        let s = dir * scale;
        *slot = [s.x, s.y, s.z, 0.0];
    }
    out
}

/// Generate a neutral identity cubic 3D LUT in RGBA8 (`r + g * s + b * s * s`).
#[must_use]
pub fn generate_identity_lut_rgba8(size: u32) -> Vec<u8> {
    let s = size.max(2);
    let inv = 1.0 / (s - 1) as f32;
    let mut out = Vec::with_capacity((s as usize).pow(3) * 4);
    for b in 0..s {
        for g in 0..s {
            for r in 0..s {
                out.push((r as f32 * inv * 255.0).round().clamp(0.0, 255.0) as u8);
                out.push((g as f32 * inv * 255.0).round().clamp(0.0, 255.0) as u8);
                out.push((b as f32 * inv * 255.0).round().clamp(0.0, 255.0) as u8);
                out.push(255);
            }
        }
    }
    out
}

/// Offscreen linear-HDR render target (`Rgba16Float`).
pub struct HdrRenderTarget {
    pub width: u32,
    pub height: u32,
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
}

impl HdrRenderTarget {
    #[must_use]
    pub fn new(device: &wgpu::Device, width: u32, height: u32) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("quick3d-webgpu-hdr-target"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: HDR_COLOR_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Self {
            width: w,
            height: h,
            texture,
            view,
        }
    }

    #[inline]
    #[must_use]
    pub fn matches(&self, width: u32, height: u32) -> bool {
        self.width == width.max(1) && self.height == height.max(1)
    }
}

struct PostTargets {
    width: u32,
    height: u32,
    ssao_view: wgpu::TextureView,
    bloom_mips: [(u32, u32, wgpu::TextureView); MAX_BLOOM_MIPS],
    bloom_scratch: [wgpu::TextureView; MAX_BLOOM_MIPS],
    ping_a_tex: wgpu::Texture,
    ping_a_view: wgpu::TextureView,
    ping_b_view: wgpu::TextureView,
}

fn create_hdr_rw_tex_and_view(
    device: &wgpu::Device,
    label: &str,
    w: u32,
    h: u32,
    allow_storage: bool,
) -> (wgpu::Texture, wgpu::TextureView) {
    let mut usage = wgpu::TextureUsages::TEXTURE_BINDING
        | wgpu::TextureUsages::COPY_DST
        | wgpu::TextureUsages::COPY_SRC;
    if allow_storage {
        usage |= wgpu::TextureUsages::STORAGE_BINDING;
    }
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: w.max(1),
            height: h.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: HDR_COLOR_FORMAT,
        usage,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

fn create_hdr_rw_view(
    device: &wgpu::Device,
    label: &str,
    w: u32,
    h: u32,
    allow_storage: bool,
) -> wgpu::TextureView {
    create_hdr_rw_tex_and_view(device, label, w, h, allow_storage).1
}

impl PostTargets {
    fn new(device: &wgpu::Device, width: u32, height: u32, compute_enabled: bool) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let ssao_w = w.div_ceil(2);
        let ssao_h = h.div_ceil(2);
        let ssao_view =
            create_hdr_rw_view(device, "quick3d-webgpu-ssao", ssao_w, ssao_h, compute_enabled);

        let mut mw = w;
        let mut mh = h;
        let bloom_mips = std::array::from_fn(|i| {
            mw = (mw / 2).max(1);
            mh = (mh / 2).max(1);
            let view = create_hdr_rw_view(
                device,
                &format!("quick3d-webgpu-bloom-mip-{i}"),
                mw,
                mh,
                compute_enabled,
            );
            (mw, mh, view)
        });
        let bloom_scratch = std::array::from_fn(|i| {
            let (bw, bh, _) = bloom_mips[i];
            create_hdr_rw_view(
                device,
                &format!("quick3d-webgpu-bloom-scratch-{i}"),
                bw,
                bh,
                compute_enabled,
            )
        });
        let (ping_a_tex, ping_a_view) =
            create_hdr_rw_tex_and_view(device, "quick3d-webgpu-post-ping-a", w, h, compute_enabled);
        let ping_b_view =
            create_hdr_rw_view(device, "quick3d-webgpu-post-ping-b", w, h, compute_enabled);
        Self {
            width: w,
            height: h,
            ssao_view,
            bloom_mips,
            bloom_scratch,
            ping_a_tex,
            ping_a_view,
            ping_b_view,
        }
    }
}

struct ComputePipelines {
    ssao_bgl: wgpu::BindGroupLayout,
    ssao_pipe: wgpu::ComputePipeline,
    ssao_ubo: wgpu::Buffer,
    bloom_down_bgl: wgpu::BindGroupLayout,
    bloom_down_pipe: wgpu::ComputePipeline,
    bloom_down_ubos: [wgpu::Buffer; MAX_BLOOM_MIPS],
    bloom_blur_bgl: wgpu::BindGroupLayout,
    bloom_blur_pipe: wgpu::ComputePipeline,
    bloom_blur_ubos: [[wgpu::Buffer; 2]; MAX_BLOOM_MIPS],
    composite_bgl: wgpu::BindGroupLayout,
    composite_pipe: wgpu::ComputePipeline,
    fog_ubo: wgpu::Buffer,
    composite_ubo: wgpu::Buffer,
    ssao_apply_fog_ubo: wgpu::Buffer,
    ssao_apply_composite_ubo: wgpu::Buffer,
    fxaa_bgl: wgpu::BindGroupLayout,
    fxaa_pipe: wgpu::ComputePipeline,
    fxaa_ubo: wgpu::Buffer,
    lut_bgl: wgpu::BindGroupLayout,
    lut_pipe: wgpu::ComputePipeline,
    lut_ubo: wgpu::Buffer,
    dof_bgl: wgpu::BindGroupLayout,
    dof_pipe: wgpu::ComputePipeline,
    dof_ubo: wgpu::Buffer,
    motion_blur_bgl: wgpu::BindGroupLayout,
    motion_blur_pipe: wgpu::ComputePipeline,
    motion_blur_ubo: wgpu::Buffer,
}

fn tex_2d_entry(binding: u32, filterable: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn storage_hdr_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format: HDR_COLOR_FORMAT,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    }
}

fn ubo_compute_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn sampler_compute_entry(binding: u32, filtering: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Sampler(if filtering {
            wgpu::SamplerBindingType::Filtering
        } else {
            wgpu::SamplerBindingType::NonFiltering
        }),
        count: None,
    }
}

impl ComputePipelines {
    fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let make_pipe = |label: &str, wgsl: &str, bgl: &wgpu::BindGroupLayout| {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(wgsl.into()),
            });
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(bgl)],
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                module: &module,
                entry_point: Some("cs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };

        // SSAO (depth texture is non-filtering for core WebGPU + !float32-filterable safety)
        let ssao_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("quick3d-webgpu-ssao-bgl"),
            entries: &[
                tex_2d_entry(0, false),
                sampler_compute_entry(1, false),
                storage_hdr_entry(2),
                ubo_compute_entry(3),
            ],
        });
        let ssao_pipe = make_pipe(
            "quick3d-webgpu-ssao-pipe",
            shaders::wgsl_shader_source("ssao.comp").unwrap_or(""),
            &ssao_bgl,
        );
        let ssao_ubo = create_buffer_init(
            device,
            queue,
            "quick3d-webgpu-ssao-ubo",
            bytemuck::bytes_of(&SsaoUniforms {
                proj: Mat4::IDENTITY.to_cols_array_2d(),
                inv_proj: Mat4::IDENTITY.to_cols_array_2d(),
                params: [0.5, 0.025, 0.85, 1.4],
                kernel: build_ssao_kernel(),
            }),
            wgpu::BufferUsages::UNIFORM,
        );

        // Bloom downsample
        let bloom_down_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("quick3d-webgpu-bloom-down-bgl"),
            entries: &[
                tex_2d_entry(0, true),
                sampler_compute_entry(1, true),
                storage_hdr_entry(2),
                ubo_compute_entry(3),
            ],
        });
        let bloom_down_pipe = make_pipe(
            "quick3d-webgpu-bloom-down-pipe",
            shaders::wgsl_shader_source("bloom_downsample.comp").unwrap_or(""),
            &bloom_down_bgl,
        );
        let bloom_down_ubos = std::array::from_fn(|i| {
            create_buffer_init(
                device,
                queue,
                &format!("quick3d-webgpu-bloom-down-ubo-{i}"),
                bytemuck::bytes_of(&BloomDownsampleUniforms { params: [0.0; 4] }),
                wgpu::BufferUsages::UNIFORM,
            )
        });

        // Bloom separable blur
        let bloom_blur_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("quick3d-webgpu-bloom-blur-bgl"),
            entries: &[
                tex_2d_entry(0, true),
                sampler_compute_entry(1, true),
                storage_hdr_entry(2),
                ubo_compute_entry(3),
            ],
        });
        let bloom_blur_pipe = make_pipe(
            "quick3d-webgpu-bloom-blur-pipe",
            shaders::wgsl_shader_source("bloom_blur.comp").unwrap_or(""),
            &bloom_blur_bgl,
        );
        let bloom_blur_ubos = std::array::from_fn(|i| {
            [
                create_buffer_init(
                    device,
                    queue,
                    &format!("quick3d-webgpu-bloom-blur-h-ubo-{i}"),
                    bytemuck::bytes_of(&BloomBlurUniforms {
                        step_and_unused: [0.0; 4],
                        weights0: [0.0; 4],
                        weights1: [0.0; 4],
                    }),
                    wgpu::BufferUsages::UNIFORM,
                ),
                create_buffer_init(
                    device,
                    queue,
                    &format!("quick3d-webgpu-bloom-blur-v-ubo-{i}"),
                    bytemuck::bytes_of(&BloomBlurUniforms {
                        step_and_unused: [0.0; 4],
                        weights0: [0.0; 4],
                        weights1: [0.0; 4],
                    }),
                    wgpu::BufferUsages::UNIFORM,
                ),
            ]
        });

        // Composite (SSAO + bloom + fog + exposure + tonemap)
        let composite_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("quick3d-webgpu-post-composite-bgl"),
            entries: &[
                tex_2d_entry(0, true),
                tex_2d_entry(1, true),
                tex_2d_entry(2, true),
                tex_2d_entry(3, true),
                tex_2d_entry(4, false), // depth read via textureLoad
                tex_2d_entry(5, true),
                tex_2d_entry(6, true),
                tex_2d_entry(7, true),
                tex_2d_entry(8, true),
                tex_2d_entry(9, true),
                sampler_compute_entry(10, true),
                storage_hdr_entry(11),
                ubo_compute_entry(12),
                ubo_compute_entry(13),
            ],
        });
        let composite_pipe = make_pipe(
            "quick3d-webgpu-post-composite-pipe",
            shaders::wgsl_shader_source("post_composite.comp").unwrap_or(""),
            &composite_bgl,
        );
        let fog_ubo = create_buffer_init(
            device,
            queue,
            "quick3d-webgpu-fog-ubo",
            bytemuck::bytes_of(&FogUniforms {
                inv_view_proj: Mat4::IDENTITY.to_cols_array_2d(),
                camera_pos: [0.0; 4],
                sun_dir_and_active: [0.0, 1.0, 0.0, 0.0],
                color_and_density: [0.0; 4],
                height_and_start: [0.0; 4],
                height_base_and_aerial: [0.0; 4],
                horizon_color: [0.0; 4],
                sun_color: [0.0; 4],
            }),
            wgpu::BufferUsages::UNIFORM,
        );
        let composite_ubo = create_buffer_init(
            device,
            queue,
            "quick3d-webgpu-post-composite-ubo",
            bytemuck::bytes_of(&PostCompositeUniforms {
                params: [0.0; 4],
                oit_params: [0.0, 1.0, 1.0, 1.0],
            }),
            wgpu::BufferUsages::UNIFORM,
        );
        // Constant UBOs used exclusively by `encode_pre_transparency_ssao` so it cannot race
        // with `queue.write_buffer` updates made later in the same frame by `encode`.
        let ssao_apply_fog_ubo = create_buffer_init(
            device,
            queue,
            "quick3d-webgpu-ssao-apply-fog-ubo",
            bytemuck::bytes_of(&FogUniforms {
                inv_view_proj: Mat4::IDENTITY.to_cols_array_2d(),
                camera_pos: [0.0; 4],
                sun_dir_and_active: [0.0, 1.0, 0.0, 0.0],
                color_and_density: [0.0; 4],
                height_and_start: [0.0; 4],
                height_base_and_aerial: [0.0; 4],
                horizon_color: [0.0; 4],
                sun_color: [0.0; 4],
            }),
            wgpu::BufferUsages::UNIFORM,
        );
        let ssao_apply_composite_ubo = create_buffer_init(
            device,
            queue,
            "quick3d-webgpu-ssao-apply-composite-ubo",
            bytemuck::bytes_of(&PostCompositeUniforms {
                params: [0.0, 1.0, 0.0, 1.0], // bloom off, SSAO on
                oit_params: [0.0, 0.0, 1.0, 0.0], // OIT off, tonemap off, exposure 1.0
            }),
            wgpu::BufferUsages::UNIFORM,
        );

        // FXAA
        let fxaa_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("quick3d-webgpu-fxaa-bgl"),
            entries: &[
                tex_2d_entry(0, true),
                sampler_compute_entry(1, true),
                storage_hdr_entry(2),
                ubo_compute_entry(3),
            ],
        });
        let fxaa_pipe = make_pipe(
            "quick3d-webgpu-fxaa-pipe",
            shaders::wgsl_shader_source("fxaa.comp").unwrap_or(""),
            &fxaa_bgl,
        );
        let fxaa_ubo = create_buffer_init(
            device,
            queue,
            "quick3d-webgpu-fxaa-ubo",
            bytemuck::bytes_of(&FxaaUniforms { params: [0.0; 4] }),
            wgpu::BufferUsages::UNIFORM,
        );

        // 3D LUT color grading
        let lut_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("quick3d-webgpu-lut-bgl"),
            entries: &[
                tex_2d_entry(0, true),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                sampler_compute_entry(2, true),
                storage_hdr_entry(3),
                ubo_compute_entry(4),
            ],
        });
        let lut_pipe = make_pipe(
            "quick3d-webgpu-lut-pipe",
            shaders::wgsl_shader_source("post_lut.comp").unwrap_or(""),
            &lut_bgl,
        );
        let lut_ubo = create_buffer_init(
            device,
            queue,
            "quick3d-webgpu-lut-ubo",
            bytemuck::bytes_of(&LutUniforms { params: [0.0; 4] }),
            wgpu::BufferUsages::UNIFORM,
        );

        // Depth of Field bokeh
        let dof_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("quick3d-webgpu-dof-bgl"),
            entries: &[
                tex_2d_entry(0, true),
                tex_2d_entry(1, false), // depth read via textureLoad
                sampler_compute_entry(2, true),
                storage_hdr_entry(3),
                ubo_compute_entry(4),
            ],
        });
        let dof_pipe = make_pipe(
            "quick3d-webgpu-dof-pipe",
            shaders::wgsl_shader_source("post_dof.comp").unwrap_or(""),
            &dof_bgl,
        );
        let dof_ubo = create_buffer_init(
            device,
            queue,
            "quick3d-webgpu-dof-ubo",
            bytemuck::bytes_of(&DofUniforms {
                params0: [0.0; 4],
                params1: [0.0; 4],
            }),
            wgpu::BufferUsages::UNIFORM,
        );

        // Motion blur
        let motion_blur_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("quick3d-webgpu-motion-blur-bgl"),
            entries: &[
                tex_2d_entry(0, true),
                tex_2d_entry(1, false), // depth read via textureLoad
                sampler_compute_entry(2, true),
                storage_hdr_entry(3),
                ubo_compute_entry(4),
            ],
        });
        let motion_blur_pipe = make_pipe(
            "quick3d-webgpu-motion-blur-pipe",
            shaders::wgsl_shader_source("post_motion_blur.comp").unwrap_or(""),
            &motion_blur_bgl,
        );
        let motion_blur_ubo = create_buffer_init(
            device,
            queue,
            "quick3d-webgpu-motion-blur-ubo",
            bytemuck::bytes_of(&MotionBlurUniforms {
                inv_view_proj: Mat4::IDENTITY.to_cols_array_2d(),
                prev_view_proj: Mat4::IDENTITY.to_cols_array_2d(),
                params: [0.0; 4],
            }),
            wgpu::BufferUsages::UNIFORM,
        );

        Self {
            ssao_bgl,
            ssao_pipe,
            ssao_ubo,
            bloom_down_bgl,
            bloom_down_pipe,
            bloom_down_ubos,
            bloom_blur_bgl,
            bloom_blur_pipe,
            bloom_blur_ubos,
            composite_bgl,
            composite_pipe,
            fog_ubo,
            composite_ubo,
            ssao_apply_fog_ubo,
            ssao_apply_composite_ubo,
            fxaa_bgl,
            fxaa_pipe,
            fxaa_ubo,
            lut_bgl,
            lut_pipe,
            lut_ubo,
            dof_bgl,
            dof_pipe,
            dof_ubo,
            motion_blur_bgl,
            motion_blur_pipe,
            motion_blur_ubo,
        }
    }
}

/// Complete WebGPU HDR compositor and post-processing subsystem.
pub struct WebGpuPostProcessor {
    pub settings: WebGpuPostSettings,
    pub hdr_target: HdrRenderTarget,
    targets: PostTargets,
    linear_sampler: wgpu::Sampler,
    nearest_sampler: wgpu::Sampler,
    ssao_kernel: [[f32; 4]; SSAO_KERNEL_LEN],
    dummy_white_view: wgpu::TextureView,
    dummy_black_view: wgpu::TextureView,
    dummy_depth_view: wgpu::TextureView,
    lut_view: wgpu::TextureView,
    lut_size: u32,
    compute: Option<ComputePipelines>,
    compute_supported: bool,
    float32_filterable: bool,
    blit_bgl: wgpu::BindGroupLayout,
    blit_layout: wgpu::PipelineLayout,
    blit_module: wgpu::ShaderModule,
    blit_ubo: wgpu::Buffer,
    blit_pipelines: HashMap<wgpu::TextureFormat, wgpu::RenderPipeline>,
    prev_view_proj: Mat4,
    prev_view_proj_valid: bool,
    ssao_applied_this_frame: bool,
}

impl WebGpuPostProcessor {
    /// Initialize the HDR offscreen target, post-processing targets, LUT, and pipelines.
    #[must_use]
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        caps: &BackendCapabilities,
        width: u32,
        height: u32,
    ) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let hdr_target = HdrRenderTarget::new(device, w, h);
        let compute_supported = caps.compute;
        let targets = PostTargets::new(device, w, h, compute_supported);

        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("quick3d-webgpu-post-linear"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        let nearest_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("quick3d-webgpu-post-nearest"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        let make_1x1_hdr = |label: &str, rgba: [f32; 4]| -> wgpu::TextureView {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: HDR_COLOR_FORMAT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let half: [u16; 4] = [
                f32_to_f16(rgba[0]),
                f32_to_f16(rgba[1]),
                f32_to_f16(rgba[2]),
                f32_to_f16(rgba[3]),
            ];
            queue.write_texture(
                tex.as_image_copy(),
                bytemuck::cast_slice(&half),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(8),
                    rows_per_image: Some(1),
                },
                wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
            );
            tex.create_view(&wgpu::TextureViewDescriptor::default())
        };

        let dummy_white_view = make_1x1_hdr("quick3d-webgpu-post-white", [1.0, 1.0, 1.0, 1.0]);
        let dummy_black_view = make_1x1_hdr("quick3d-webgpu-post-black", [0.0, 0.0, 0.0, 1.0]);
        let dummy_depth_view = make_1x1_hdr("quick3d-webgpu-post-depth-dummy", [1.0, 0.0, 0.0, 1.0]);

        let lut_view = upload_lut_3d_rgba8(
            device,
            queue,
            DEFAULT_LUT_EDGE,
            &generate_identity_lut_rgba8(DEFAULT_LUT_EDGE),
        );

        let compute = if compute_supported {
            Some(ComputePipelines::new(device, queue))
        } else {
            None
        };

        let blit_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("quick3d-webgpu-blit-bgl"),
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
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let blit_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("quick3d-webgpu-blit-layout"),
            bind_group_layouts: &[Some(&blit_bgl)],
            immediate_size: 0,
        });
        let blit_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("quick3d-webgpu-blit-shader"),
            source: wgpu::ShaderSource::Wgsl(HDR_BLIT_WGSL.into()),
        });
        let blit_ubo = create_buffer_init(
            device,
            queue,
            "quick3d-webgpu-blit-ubo",
            bytemuck::bytes_of(&BlitUniforms {
                params: [0.0, 1.0, 1.0, 0.0],
            }),
            wgpu::BufferUsages::UNIFORM,
        );

        Self {
            settings: WebGpuPostSettings::default(),
            hdr_target,
            targets,
            linear_sampler,
            nearest_sampler,
            ssao_kernel: build_ssao_kernel(),
            dummy_white_view,
            dummy_black_view,
            dummy_depth_view,
            lut_view,
            lut_size: DEFAULT_LUT_EDGE,
            compute,
            compute_supported,
            float32_filterable: caps.float32_filterable,
            blit_bgl,
            blit_layout,
            blit_module,
            blit_ubo,
            blit_pipelines: HashMap::new(),
            prev_view_proj: Mat4::IDENTITY,
            prev_view_proj_valid: false,
            ssao_applied_this_frame: false,
        }
    }

    /// Compute half-resolution SSAO from opaque depth and apply it directly to `hdr_target`
    /// **before** OIT transparencies and additive/emissive particles are composited (matching
    /// Vulkan's render order so transparent/emissive layers are never darkened by SSAO).
    ///
    /// Returns `true` if SSAO was computed and applied this frame; the subsequent `encode`
    /// call will skip re-applying SSAO while still reporting `stats.ssao_ran = true`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_pre_transparency_ssao(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        depth_view: &wgpu::TextureView,
        depth_is_single_sample: bool,
        proj: Mat4,
    ) -> bool {
        self.ssao_applied_this_frame = false;
        let want_ssao = self.settings.is_pass_enabled(WebGpuPostPass::Ssao)
            && depth_is_single_sample
            && self.settings.ssao_intensity > 1e-4;
        if !want_ssao {
            return false;
        }
        let Some(comp) = &self.compute else {
            return false;
        };
        let w = self.hdr_target.width;
        let h = self.hdr_target.height;
        let clip_proj = webgpu_clip_matrix() * proj;
        let inv_proj = clip_proj.inverse();
        let ssao_w = w.div_ceil(2);
        let ssao_h = h.div_ceil(2);
        queue.write_buffer(
            &comp.ssao_ubo,
            0,
            bytemuck::bytes_of(&SsaoUniforms {
                proj: clip_proj.to_cols_array_2d(),
                inv_proj: inv_proj.to_cols_array_2d(),
                params: [
                    self.settings.ssao_radius,
                    self.settings.ssao_bias,
                    self.settings.ssao_intensity,
                    self.settings.ssao_power,
                ],
                kernel: self.ssao_kernel,
            }),
        );
        let ssao_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("quick3d-webgpu-pre-ssao-bg"),
            layout: &comp.ssao_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.nearest_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&self.targets.ssao_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: comp.ssao_ubo.as_entire_binding(),
                },
            ],
        });
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("quick3d-webgpu-pre-ssao-pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&comp.ssao_pipe);
            cpass.set_bind_group(0, &ssao_bg, &[]);
            cpass.dispatch_workgroups(ssao_w.div_ceil(8), ssao_h.div_ceil(8), 1);
        }

        let apply_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("quick3d-webgpu-pre-ssao-apply-bg"),
            layout: &comp.composite_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&self.hdr_target.view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&self.targets.ssao_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&self.dummy_black_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&self.dummy_white_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&self.dummy_black_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(&self.dummy_black_view),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(&self.dummy_black_view),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(&self.dummy_black_view),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::TextureView(&self.dummy_black_view),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 11,
                    resource: wgpu::BindingResource::TextureView(&self.targets.ping_a_view),
                },
                wgpu::BindGroupEntry {
                    binding: 12,
                    resource: comp.ssao_apply_fog_ubo.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 13,
                    resource: comp.ssao_apply_composite_ubo.as_entire_binding(),
                },
            ],
        });
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("quick3d-webgpu-pre-ssao-apply-pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&comp.composite_pipe);
            cpass.set_bind_group(0, &apply_bg, &[]);
            cpass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
        }

        encoder.copy_texture_to_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.targets.ping_a_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyTextureInfo {
                texture: &self.hdr_target.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        self.ssao_applied_this_frame = true;
        true
    }

    /// Whether the adapter supports `float32-filterable` (depth passes always use non-filtering
    /// `Depth32Float` reads for core WebGPU compatibility).
    #[inline]
    #[must_use]
    pub fn has_float32_filterable(&self) -> bool {
        self.float32_filterable
    }

    /// Whether compute-driven post-processing passes are active (false on downlevel fallbacks).
    #[inline]
    #[must_use]
    pub fn compute_enabled(&self) -> bool {
        self.compute_supported && self.compute.is_some()
    }

    /// Returns `true` when the previous-frame view-projection matrix is valid for motion blur.
    #[inline]
    #[must_use]
    pub fn prev_view_proj_valid(&self) -> bool {
        self.prev_view_proj_valid
    }

    /// Clear temporal motion-blur history so subsequent canonical captures are order-independent.
    #[inline]
    pub fn reset_history(&mut self) {
        self.prev_view_proj_valid = false;
    }

    /// Ensure the HDR render target and post-processing targets match `(width, height)`.
    pub fn ensure_size(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        let w = width.max(1);
        let h = height.max(1);
        if !self.hdr_target.matches(w, h) {
            self.hdr_target = HdrRenderTarget::new(device, w, h);
            self.prev_view_proj_valid = false;
        }
        if self.targets.width != w || self.targets.height != h {
            self.targets = PostTargets::new(device, w, h, self.compute_supported);
            self.prev_view_proj_valid = false;
        }
    }

    /// Upload a custom cubic 3D LUT (`size * size * size` RGBA float texels).
    pub fn set_lut_data(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        size: u32,
        data: &[[f32; 4]],
    ) -> Result<(), RendererError> {
        if size < 2 {
            return Err(RendererError::VulkanError(
                "3D LUT dimension must be at least 2".to_string(),
            ));
        }
        let expected = (size as usize)
            .checked_mul(size as usize)
            .and_then(|v| v.checked_mul(size as usize))
            .ok_or_else(|| RendererError::VulkanError("3D LUT dimension overflow".to_string()))?;
        if data.len() != expected {
            return Err(RendererError::VulkanError(format!(
                "3D LUT data length {} does not match {size}^3 = {expected}",
                data.len()
            )));
        }
        let mut rgba8 = Vec::with_capacity(expected * 4);
        for px in data {
            rgba8.push((px[0].clamp(0.0, 1.0) * 255.0).round() as u8);
            rgba8.push((px[1].clamp(0.0, 1.0) * 255.0).round() as u8);
            rgba8.push((px[2].clamp(0.0, 1.0) * 255.0).round() as u8);
            rgba8.push((px[3].clamp(0.0, 1.0) * 255.0).round() as u8);
        }
        self.lut_view = upload_lut_3d_rgba8(device, queue, size, &rgba8);
        self.lut_size = size;
        self.settings.lut_size = size;
        Ok(())
    }

    fn blit_pipeline(
        &mut self,
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
    ) -> &wgpu::RenderPipeline {
        self.blit_pipelines.entry(format).or_insert_with(|| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("quick3d-webgpu-blit-pipeline"),
                layout: Some(&self.blit_layout),
                vertex: wgpu::VertexState {
                    module: &self.blit_module,
                    entry_point: Some("vs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &self.blit_module,
                    entry_point: Some("fs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        })
    }

    /// Execute the ordered `PassNode` post-processing chain from `hdr_target` to `target_view`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
        target_format: wgpu::TextureFormat,
        depth_view: &wgpu::TextureView,
        depth_is_single_sample: bool,
        proj: Mat4,
        view: Mat4,
        camera_pos: Vec3,
        sun_dir: Vec3,
        near_plane: f32,
        far_plane: f32,
    ) -> PostFrameStats {
        let w = self.targets.width;
        let h = self.targets.height;
        let mut stats = PostFrameStats::default();
        let clip_proj = webgpu_clip_matrix() * proj;
        let view_proj = clip_proj * view;
        let inv_view_proj = if view_proj.determinant().abs() > 1e-12 {
            view_proj.inverse()
        } else {
            Mat4::IDENTITY
        };
        let inv_proj = if clip_proj.determinant().abs() > 1e-12 {
            clip_proj.inverse()
        } else {
            Mat4::IDENTITY
        };

        let encode_srgb = if matches!(
            target_format,
            wgpu::TextureFormat::Rgba8UnormSrgb | wgpu::TextureFormat::Bgra8UnormSrgb
        ) {
            0.0
        } else {
            1.0
        };
        let tonemap_active =
            self.settings.tonemap_enabled && self.settings.is_pass_enabled(WebGpuPostPass::Tonemap);

        let Some(comp) = self.compute.as_ref() else {
            // Non-compute fallback: fullscreen blit with inline exposure + tonemapping.
            stats.used_compute_fallback = true;
            queue.write_buffer(
                &self.blit_ubo,
                0,
                bytemuck::bytes_of(&BlitUniforms {
                    params: [
                        if tonemap_active { 1.0 } else { 0.0 },
                        self.settings.exposure.max(0.0),
                        self.settings.tonemap_mode.as_shader_id(),
                        encode_srgb,
                    ],
                }),
            );
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("quick3d-webgpu-blit-bg"),
                layout: &self.blit_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&self.hdr_target.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.blit_ubo.as_entire_binding(),
                    },
                ],
            });
            let pipe = self.blit_pipeline(device, target_format);
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("quick3d-webgpu-hdr-blit-fallback"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.draw(0..3, 0..1);
            self.prev_view_proj = view_proj;
            self.prev_view_proj_valid = true;
            return stats;
        };

        let safe_depth_view = if depth_is_single_sample {
            depth_view
        } else {
            &self.dummy_depth_view
        };

        // 1. Half-resolution SSAO compute pass (skipped if already applied pre-transparency).
        let ssao_pre_applied = std::mem::take(&mut self.ssao_applied_this_frame);
        let want_ssao = !ssao_pre_applied
            && self.settings.is_pass_enabled(WebGpuPostPass::Ssao)
            && depth_is_single_sample
            && self.settings.ssao_intensity > 1e-4;
        if ssao_pre_applied {
            stats.ssao_ran = true;
        } else if want_ssao {
            let ssao_w = w.div_ceil(2);
            let ssao_h = h.div_ceil(2);
            queue.write_buffer(
                &comp.ssao_ubo,
                0,
                bytemuck::bytes_of(&SsaoUniforms {
                    proj: clip_proj.to_cols_array_2d(),
                    inv_proj: inv_proj.to_cols_array_2d(),
                    params: [
                        self.settings.ssao_radius,
                        self.settings.ssao_bias,
                        self.settings.ssao_intensity,
                        self.settings.ssao_power,
                    ],
                    kernel: self.ssao_kernel,
                }),
            );
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("quick3d-webgpu-ssao-bg"),
                layout: &comp.ssao_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(safe_depth_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.nearest_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&self.targets.ssao_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: comp.ssao_ubo.as_entire_binding(),
                    },
                ],
            });
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("quick3d-webgpu-ssao-pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&comp.ssao_pipe);
            cpass.set_bind_group(0, &bg, &[]);
            cpass.dispatch_workgroups(ssao_w.div_ceil(8), ssao_h.div_ceil(8), 1);
            stats.ssao_ran = true;
        }

        // 2. Bloom threshold + downsample + separable Gaussian blur chain.
        let active_bloom_mips = self.settings.bloom_mip_levels.clamp(1, MAX_BLOOM_MIPS);
        let want_bloom = self.settings.is_pass_enabled(WebGpuPostPass::Bloom)
            && self.settings.bloom_intensity > 1e-4;
        if want_bloom {
            let weights = gaussian_weights_5(self.settings.bloom_blur_sigma);
            for mip in 0..active_bloom_mips {
                let (mw, mh, ref dst_view) = self.targets.bloom_mips[mip];
                let src_view = if mip == 0 {
                    &self.hdr_target.view
                } else {
                    &self.targets.bloom_mips[mip - 1].2
                };
                queue.write_buffer(
                    &comp.bloom_down_ubos[mip],
                    0,
                    bytemuck::bytes_of(&BloomDownsampleUniforms {
                        params: [
                            self.settings.bloom_threshold,
                            self.settings.bloom_knee,
                            if mip == 0 { 1.0 } else { 0.0 },
                            0.0,
                        ],
                    }),
                );
                let down_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("quick3d-webgpu-bloom-down-bg"),
                    layout: &comp.bloom_down_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(src_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(dst_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: comp.bloom_down_ubos[mip].as_entire_binding(),
                        },
                    ],
                });
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("quick3d-webgpu-bloom-down-pass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&comp.bloom_down_pipe);
                cpass.set_bind_group(0, &down_bg, &[]);
                cpass.dispatch_workgroups(mw.div_ceil(8), mh.div_ceil(8), 1);
            }

            for mip in 0..active_bloom_mips {
                let (mw, mh, ref mip_view) = self.targets.bloom_mips[mip];
                let scratch_view = &self.targets.bloom_scratch[mip];
                let w0 = [weights[0], weights[1], weights[2], weights[3]];
                let w1 = [weights[4], 0.0, 0.0, 0.0];

                // Horizontal pass: mip -> scratch
                queue.write_buffer(
                    &comp.bloom_blur_ubos[mip][0],
                    0,
                    bytemuck::bytes_of(&BloomBlurUniforms {
                        step_and_unused: [1.0 / mw.max(1) as f32, 0.0, 0.0, 0.0],
                        weights0: w0,
                        weights1: w1,
                    }),
                );
                let bh_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("quick3d-webgpu-bloom-blur-h-bg"),
                    layout: &comp.bloom_blur_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(mip_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(scratch_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: comp.bloom_blur_ubos[mip][0].as_entire_binding(),
                        },
                    ],
                });
                {
                    let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("quick3d-webgpu-bloom-blur-h"),
                        timestamp_writes: None,
                    });
                    cpass.set_pipeline(&comp.bloom_blur_pipe);
                    cpass.set_bind_group(0, &bh_bg, &[]);
                    cpass.dispatch_workgroups(mw.div_ceil(8), mh.div_ceil(8), 1);
                }

                // Vertical pass: scratch -> mip
                queue.write_buffer(
                    &comp.bloom_blur_ubos[mip][1],
                    0,
                    bytemuck::bytes_of(&BloomBlurUniforms {
                        step_and_unused: [0.0, 1.0 / mh.max(1) as f32, 0.0, 0.0],
                        weights0: w0,
                        weights1: w1,
                    }),
                );
                let bv_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("quick3d-webgpu-bloom-blur-v-bg"),
                    layout: &comp.bloom_blur_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(scratch_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(mip_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: comp.bloom_blur_ubos[mip][1].as_entire_binding(),
                        },
                    ],
                });
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("quick3d-webgpu-bloom-blur-v"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&comp.bloom_blur_pipe);
                cpass.set_bind_group(0, &bv_bg, &[]);
                cpass.dispatch_workgroups(mw.div_ceil(8), mh.div_ceil(8), 1);
            }
            stats.bloom_ran = true;
        }

        // 3. Main composite pass (SSAO + bloom + fog + aerial perspective + exposure + tonemap).
        // `ping_a` receives the composited output.
        let bloom_view = |idx: usize| -> &wgpu::TextureView {
            if want_bloom && idx < active_bloom_mips {
                &self.targets.bloom_mips[idx].2
            } else {
                &self.dummy_black_view
            }
        };
        let sun_n = sun_dir.normalize_or_zero();
        let fog_active = self.settings.fog_enabled && depth_is_single_sample;
        queue.write_buffer(
            &comp.fog_ubo,
            0,
            bytemuck::bytes_of(&FogUniforms {
                inv_view_proj: inv_view_proj.to_cols_array_2d(),
                camera_pos: [camera_pos.x, camera_pos.y, camera_pos.z, 1.0],
                sun_dir_and_active: [sun_n.x, sun_n.y, sun_n.z, if fog_active { 1.0 } else { 0.0 }],
                color_and_density: [
                    self.settings.fog_color[0],
                    self.settings.fog_color[1],
                    self.settings.fog_color[2],
                    self.settings.fog_density,
                ],
                height_and_start: [
                    self.settings.fog_start_distance,
                    self.settings.fog_max_opacity,
                    self.settings.fog_height_density,
                    self.settings.fog_height_falloff,
                ],
                height_base_and_aerial: [
                    self.settings.fog_height_base,
                    self.settings.fog_aerial_perspective,
                    self.settings.fog_sun_intensity,
                    self.settings.fog_sun_exponent,
                ],
                horizon_color: [
                    self.settings.fog_horizon_color[0],
                    self.settings.fog_horizon_color[1],
                    self.settings.fog_horizon_color[2],
                    0.0,
                ],
                sun_color: [
                    self.settings.fog_sun_color[0],
                    self.settings.fog_sun_color[1],
                    self.settings.fog_sun_color[2],
                    0.0,
                ],
            }),
        );
        queue.write_buffer(
            &comp.composite_ubo,
            0,
            bytemuck::bytes_of(&PostCompositeUniforms {
                params: [
                    self.settings.bloom_intensity,
                    active_bloom_mips as f32,
                    if want_bloom { 1.0 } else { 0.0 },
                    if stats.ssao_ran && !ssao_pre_applied {
                        1.0
                    } else {
                        0.0
                    },
                ],
                oit_params: [
                    0.0, // OIT already resolved directly onto hdr_target
                    if tonemap_active { 1.0 } else { 0.0 },
                    self.settings.exposure.max(0.0),
                    self.settings.tonemap_mode.as_shader_id(),
                ],
            }),
        );
        let composite_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("quick3d-webgpu-post-composite-bg"),
            layout: &comp.composite_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&self.hdr_target.view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(
                        if stats.ssao_ran && !ssao_pre_applied {
                            &self.targets.ssao_view
                        } else {
                            &self.dummy_white_view
                        },
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&self.dummy_black_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&self.dummy_white_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(safe_depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(bloom_view(0)),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(bloom_view(1)),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(bloom_view(2)),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(bloom_view(3)),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::TextureView(bloom_view(4)),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 11,
                    resource: wgpu::BindingResource::TextureView(&self.targets.ping_a_view),
                },
                wgpu::BindGroupEntry {
                    binding: 12,
                    resource: comp.fog_ubo.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 13,
                    resource: comp.composite_ubo.as_entire_binding(),
                },
            ],
        });
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("quick3d-webgpu-post-composite-pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&comp.composite_pipe);
            cpass.set_bind_group(0, &composite_bg, &[]);
            cpass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
            stats.composite_ran = true;
        }

        // 4. Ordered screen-space ping-pong passes driven by `PassNode` chain order.
        let mut src_is_a = true;
        let chain_order: Vec<WebGpuPostPass> = self
            .settings
            .chain
            .iter()
            .filter(|n| n.enabled)
            .map(|n| n.pass)
            .collect();

        for pass_kind in chain_order {
            let (src_view, dst_view) = if src_is_a {
                (&self.targets.ping_a_view, &self.targets.ping_b_view)
            } else {
                (&self.targets.ping_b_view, &self.targets.ping_a_view)
            };
            match pass_kind {
                WebGpuPostPass::DepthOfField
                    if self.settings.dof_enabled && depth_is_single_sample =>
                {
                    queue.write_buffer(
                        &comp.dof_ubo,
                        0,
                        bytemuck::bytes_of(&DofUniforms {
                            params0: [
                                self.settings.dof_focus_distance,
                                self.settings.dof_focus_range,
                                self.settings.dof_max_blur_radius,
                                self.settings.dof_near_blur_scale,
                            ],
                            params1: [
                                self.settings.dof_far_blur_scale,
                                near_plane.max(1e-4),
                                far_plane.max(1.0),
                                0.0,
                            ],
                        }),
                    );
                    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("quick3d-webgpu-dof-bg"),
                        layout: &comp.dof_bgl,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: wgpu::BindingResource::TextureView(src_view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::TextureView(safe_depth_view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: wgpu::BindingResource::TextureView(dst_view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: comp.dof_ubo.as_entire_binding(),
                            },
                        ],
                    });
                    let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("quick3d-webgpu-dof-pass"),
                        timestamp_writes: None,
                    });
                    cpass.set_pipeline(&comp.dof_pipe);
                    cpass.set_bind_group(0, &bg, &[]);
                    cpass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
                    src_is_a = !src_is_a;
                    stats.dof_ran = true;
                }
                WebGpuPostPass::MotionBlur
                    if self.settings.motion_blur_enabled
                        && depth_is_single_sample
                        && self.prev_view_proj_valid =>
                {
                    queue.write_buffer(
                        &comp.motion_blur_ubo,
                        0,
                        bytemuck::bytes_of(&MotionBlurUniforms {
                            inv_view_proj: inv_view_proj.to_cols_array_2d(),
                            prev_view_proj: self.prev_view_proj.to_cols_array_2d(),
                            params: [
                                self.settings.motion_blur_strength,
                                self.settings.motion_blur_max_velocity_px,
                                self.settings.motion_blur_sample_count as f32,
                                1.0,
                            ],
                        }),
                    );
                    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("quick3d-webgpu-motion-blur-bg"),
                        layout: &comp.motion_blur_bgl,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: wgpu::BindingResource::TextureView(src_view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::TextureView(safe_depth_view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: wgpu::BindingResource::TextureView(dst_view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: comp.motion_blur_ubo.as_entire_binding(),
                            },
                        ],
                    });
                    let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("quick3d-webgpu-motion-blur-pass"),
                        timestamp_writes: None,
                    });
                    cpass.set_pipeline(&comp.motion_blur_pipe);
                    cpass.set_bind_group(0, &bg, &[]);
                    cpass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
                    src_is_a = !src_is_a;
                    stats.motion_blur_ran = true;
                }
                WebGpuPostPass::ColorGrading
                    if self.settings.lut_enabled && self.settings.lut_intensity > 1e-4 =>
                {
                    queue.write_buffer(
                        &comp.lut_ubo,
                        0,
                        bytemuck::bytes_of(&LutUniforms {
                            params: [self.settings.lut_intensity, self.lut_size as f32, 0.0, 0.0],
                        }),
                    );
                    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("quick3d-webgpu-lut-bg"),
                        layout: &comp.lut_bgl,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: wgpu::BindingResource::TextureView(src_view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::TextureView(&self.lut_view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: wgpu::BindingResource::TextureView(dst_view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: comp.lut_ubo.as_entire_binding(),
                            },
                        ],
                    });
                    let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("quick3d-webgpu-lut-pass"),
                        timestamp_writes: None,
                    });
                    cpass.set_pipeline(&comp.lut_pipe);
                    cpass.set_bind_group(0, &bg, &[]);
                    cpass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
                    src_is_a = !src_is_a;
                    stats.lut_ran = true;
                }
                WebGpuPostPass::Fxaa if self.settings.fxaa_enabled => {
                    queue.write_buffer(
                        &comp.fxaa_ubo,
                        0,
                        bytemuck::bytes_of(&FxaaUniforms {
                            params: [
                                self.settings.fxaa_edge_threshold,
                                self.settings.fxaa_edge_threshold_min,
                                self.settings.fxaa_subpix_quality,
                                self.settings.fxaa_max_steps as f32,
                            ],
                        }),
                    );
                    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("quick3d-webgpu-fxaa-bg"),
                        layout: &comp.fxaa_bgl,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: wgpu::BindingResource::TextureView(src_view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::TextureView(dst_view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: comp.fxaa_ubo.as_entire_binding(),
                            },
                        ],
                    });
                    let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("quick3d-webgpu-fxaa-pass"),
                        timestamp_writes: None,
                    });
                    cpass.set_pipeline(&comp.fxaa_pipe);
                    cpass.set_bind_group(0, &bg, &[]);
                    cpass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
                    src_is_a = !src_is_a;
                    stats.fxaa_ran = true;
                }
                _ => {}
            }
        }

        // 5. Final fullscreen blit/present to swapchain or offscreen target.
        let final_view = if src_is_a {
            &self.targets.ping_a_view
        } else {
            &self.targets.ping_b_view
        };
        queue.write_buffer(
            &self.blit_ubo,
            0,
            bytemuck::bytes_of(&BlitUniforms {
                params: [0.0, 1.0, 0.0, encode_srgb],
            }),
        );
        let blit_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("quick3d-webgpu-blit-bg"),
            layout: &self.blit_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(final_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.blit_ubo.as_entire_binding(),
                },
            ],
        });
        let pipe = self.blit_pipeline(device, target_format);
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("quick3d-webgpu-post-blit"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, &blit_bg, &[]);
            pass.draw(0..3, 0..1);
        }

        self.prev_view_proj = view_proj;
        self.prev_view_proj_valid = true;
        stats
    }
}

fn upload_lut_3d_rgba8(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    size: u32,
    rgba8: &[u8],
) -> wgpu::TextureView {
    let s = size.max(2);
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("quick3d-webgpu-lut-3d"),
        size: wgpu::Extent3d {
            width: s,
            height: s,
            depth_or_array_layers: s,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    queue.write_texture(
        tex.as_image_copy(),
        rgba8,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(s * 4),
            rows_per_image: Some(s),
        },
        wgpu::Extent3d {
            width: s,
            height: s,
            depth_or_array_layers: s,
        },
    );
    tex.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D3),
        ..Default::default()
    })
}

/// Pure-Rust IEEE 754 `f32 -> f16` bit conversion for 1x1 `Rgba16Float` dummy textures.
#[must_use]
fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mant = bits & 0x007f_ffff;
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - exp);
        return sign | ((m >> 13) as u16);
    } else if exp >= 31 {
        return sign | 0x7c00;
    }
    sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hdr_blit_wgsl_validates() {
        shaders::validate_wgsl_module("hdr_blit.inline", HDR_BLIT_WGSL)
            .expect("HDR_BLIT_WGSL must validate with naga");
    }

    #[test]
    fn test_gaussian_weights_and_ssao_kernel_properties() {
        let w = gaussian_weights_5(2.0);
        let sum = w[0] + 2.0 * (w[1] + w[2] + w[3] + w[4]);
        assert!((sum - 1.0).abs() < 1e-5, "weights sum={sum}");
        assert!(w[0] >= w[1] && w[1] >= w[2] && w[2] >= w[3] && w[3] >= w[4]);

        let kernel = build_ssao_kernel();
        assert_eq!(kernel.len(), SSAO_KERNEL_LEN);
        for s in kernel {
            assert!(s[2] >= 0.0, "hemisphere sample must have z >= 0");
            let len = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt();
            assert!(len > 0.0 && len <= 1.01, "len={len}");
        }
    }

    #[test]
    fn test_identity_lut_rgba8_and_f16_conversion() {
        let lut = generate_identity_lut_rgba8(4);
        assert_eq!(lut.len(), 4 * 4 * 4 * 4);
        assert_eq!(&lut[0..4], &[0, 0, 0, 255]);
        assert_eq!(&lut[lut.len() - 4..], &[255, 255, 255, 255]);
        assert_eq!(f32_to_f16(0.0), 0x0000);
        assert_eq!(f32_to_f16(1.0), 0x3c00);
    }

    #[test]
    fn test_post_settings_defaults_and_tonemap_ids() {
        let s = WebGpuPostSettings::default();
        assert!(s.tonemap_enabled);
        assert_eq!(s.tonemap_mode, WebGpuTonemapMode::Aces);
        assert!(s.is_pass_enabled(WebGpuPostPass::Lit));
        assert!(s.is_pass_enabled(WebGpuPostPass::Ssao));
        assert!(s.is_pass_enabled(WebGpuPostPass::Bloom));
        assert!(s.is_pass_enabled(WebGpuPostPass::Tonemap));
        assert_eq!(WebGpuTonemapMode::None.as_shader_id(), 0.0);
        assert_eq!(WebGpuTonemapMode::Aces.as_shader_id(), 1.0);
        assert_eq!(WebGpuTonemapMode::Agx.as_shader_id(), 2.0);
        assert_eq!(WebGpuTonemapMode::Reinhard.as_shader_id(), 3.0);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn test_headless_full_post_chain_zero_validation_errors() {
        use crate::backend::RendererBackend;
        use crate::backend::webgpu::{WebGpuBackend, WebGpuConfig};
        use crate::camera::Camera;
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

        assert!(backend.hdr_target_enabled());
        backend.set_post_chain(&[
            PassNode::new(PostPass::Lit),
            PassNode::new(PostPass::Ssao),
            PassNode::new(PostPass::Bloom),
            PassNode::new(PostPass::Tonemap),
            PassNode::new(PostPass::DepthOfField),
            PassNode::new(PostPass::MotionBlur),
            PassNode::new(PostPass::ColorGrading),
            PassNode::new(PostPass::Fxaa),
            PassNode::new(PostPass::Ui),
        ]);
        backend.set_fog_config(FogConfig {
            enabled: true,
            ..Default::default()
        });
        backend.set_fxaa_config(FxaaConfig {
            enabled: true,
            ..Default::default()
        });
        backend.set_lut_config(LutConfig {
            enabled: true,
            intensity: 0.75,
            size: 8,
        });
        let lut_data = crate::renderer::generate_identity_lut_3d(8);
        backend
            .set_lut_data(8, &lut_data)
            .expect("upload 8^3 3D LUT");
        backend.set_dof_config(DepthOfFieldConfig {
            enabled: true,
            ..Default::default()
        });
        backend.set_motion_blur_config(MotionBlurConfig {
            enabled: true,
            ..Default::default()
        });
        backend.set_exposure(1.1);

        let scene = Scene {
            materials: Vec::new(),
            meshes: Vec::new(),
            images: Vec::new(),
        };
        let mut graph = SceneGraph::new();
        let mut bvh = CullBvh::build(&graph, 8);
        let cam = Camera::new(64.0, 64.0);

        for (frame_idx, mode) in [
            TonemapMode::Aces,
            TonemapMode::Agx,
            TonemapMode::Reinhard,
            TonemapMode::None,
        ]
        .into_iter()
        .enumerate()
        {
            backend.set_tonemap_mode(mode);
            let (rgba, _stats) = backend
                .render_scene_to_rgba(64, 64, &cam, &scene, &mut graph, &mut bvh)
                .expect("headless render with full post chain");
            assert_eq!(rgba.len(), 64 * 64 * 4);
            let err = backend.take_last_error();
            assert!(
                err.is_none(),
                "frame {frame_idx} ({mode:?}) produced GPU error: {err:?}"
            );
            let ps = backend.last_post_stats();
            if backend.post_processor().compute_enabled() {
                assert!(ps.ssao_ran, "expected SSAO pass on frame {frame_idx}");
                assert!(ps.bloom_ran, "expected bloom pass on frame {frame_idx}");
                assert!(ps.composite_ran, "expected composite pass on frame {frame_idx}");
                assert!(ps.dof_ran, "expected DoF pass on frame {frame_idx}");
                assert!(ps.lut_ran, "expected LUT pass on frame {frame_idx}");
                assert!(ps.fxaa_ran, "expected FXAA pass on frame {frame_idx}");
                if frame_idx >= 1 {
                    assert!(
                        ps.motion_blur_ran,
                        "expected motion blur pass on frame {frame_idx}"
                    );
                }
            }
        }
    }
}
