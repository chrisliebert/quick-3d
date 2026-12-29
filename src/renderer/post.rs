// Copyright(C) 2016-2026 Chris Liebert
use glam::Vec3;

// Compositor pass chain, OIT weighting/resolve math, and bloom/SSAO config helpers.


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
    /// Depth of Field circle-of-confusion bokeh blur pass (B-144).
    DepthOfField,
    /// Camera motion blur pass driven by previous-frame view-projection reprojection (B-144).
    MotionBlur,
    /// 3D LUT color grading pass applied after tonemapping (B-144).
    ColorGrading,
    /// FXAA post-processing anti-aliasing pass (B-136).
    Fxaa,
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
            PostPass::DepthOfField => "depth_of_field",
            PostPass::MotionBlur => "motion_blur",
            PostPass::ColorGrading => "color_grading",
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
            "depth_of_field" | "dof" | "bokeh" => Some(PostPass::DepthOfField),
            "motion_blur" | "motion" => Some(PostPass::MotionBlur),
            "color_grading" | "lut" | "grading" => Some(PostPass::ColorGrading),
            "fxaa" | "aa" | "antialiasing" => Some(PostPass::Fxaa),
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
            PostPass::Bloom
            | PostPass::Ssao
            | PostPass::Oit
            | PostPass::DepthOfField
            | PostPass::MotionBlur
            | PostPass::ColorGrading
            | PostPass::Fxaa => hdr_target,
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
            | PostPass::DepthOfField
            | PostPass::MotionBlur
            | PostPass::ColorGrading
            | PostPass::Fxaa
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

/// HDR-to-LDR tonemapping curve applied at the end of the compositor pass.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum TonemapMode {
    /// Narkowicz ACES filmic approximation (default).
    #[default]
    Aces,
    /// AgX filmic approximation with smooth highlight desaturation.
    Agx,
    /// Simple Reinhard curve (`c / (1 + c)`).
    Reinhard,
    /// Pass linear HDR color straight through without tonemapping.
    None,
}

impl TonemapMode {
    /// Numeric shader identifier matching `shaders/post_composite.comp`.
    #[inline]
    #[must_use]
    pub fn as_shader_id(self) -> f32 {
        match self {
            TonemapMode::None => 0.0,
            TonemapMode::Aces => 1.0,
            TonemapMode::Agx => 2.0,
            TonemapMode::Reinhard => 3.0,
        }
    }
}

/// Apply a linear exposure multiplier and tonemapping curve to an RGB color.
/// Mirrors `shaders/post_composite.comp`.
#[must_use]
pub fn apply_tonemap_rgb(rgb: [f32; 3], exposure: f32, mode: TonemapMode) -> [f32; 3] {
    let e = if exposure.is_finite() {
        exposure.max(0.0)
    } else {
        1.0
    };
    let sanitize = |v: f32| {
        if v.is_finite() {
            let scaled = v.max(0.0) * e;
            if scaled.is_finite() {
                scaled
            } else {
                0.0
            }
        } else {
            0.0
        }
    };
    let c = [sanitize(rgb[0]), sanitize(rgb[1]), sanitize(rgb[2])];
    match mode {
        TonemapMode::None => c,
        TonemapMode::Aces => c.map(|v| {
            let out = (v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14);
            if out.is_finite() {
                out.clamp(0.0, 1.0)
            } else {
                1.0
            }
        }),
        TonemapMode::Reinhard => c.map(|v| {
            let out = v / (1.0 + v);
            if out.is_finite() {
                out.clamp(0.0, 1.0)
            } else {
                1.0
            }
        }),
        TonemapMode::Agx => {
            let r = (0.842_479_05 * c[0] + 0.078_433_6 * c[1] + 0.079_223_75 * c[2]).clamp(1e-10, 1e10);
            let g = (0.042_328_24 * c[0] + 0.878_468_63 * c[1] + 0.079_166_13 * c[2]).clamp(1e-10, 1e10);
            let b = (0.042_375_65 * c[0] + 0.078_433_6 * c[1] + 0.879_143 * c[2]).clamp(1e-10, 1e10);
            let eval = |v: f32| {
                let x = ((v.log2() + 12.47393) / (4.026069 + 12.47393)).clamp(0.0, 1.0);
                let x2 = x * x;
                let x4 = x2 * x2;
                15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2
                    + 0.1191 * x
                    - 0.00232
            };
            let pr = eval(r);
            let pg = eval(g);
            let pb = eval(b);
            let or = (1.196_879 * pr - 0.098_020_88 * pg - 0.099_029_74 * pb).max(0.0);
            let og = (-0.052_896_85 * pr + 1.151_903_1 * pg - 0.098_961_18 * pb).max(0.0);
            let ob = (-0.052_971_63 * pr - 0.098_043_45 * pg + 1.151_073_7 * pb).max(0.0);
            [
                or.powf(2.2).clamp(0.0, 1.0),
                og.powf(2.2).clamp(0.0, 1.0),
                ob.powf(2.2).clamp(0.0, 1.0),
            ]
        }
    }
}

/// Runtime parameters for linear-HDR distance and height exponential fog with
/// aerial perspective, horizon blending, and Mie-style sun tinting (B-134).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct FogConfig {
    /// Master runtime toggle (default `false` so existing scenes remain unchanged).
    pub enabled: bool,
    /// Linear RGB base fog color.
    pub color: [f32; 3],
    /// Global exponential distance fog density (`>= 0.0`).
    pub density: f32,
    /// Distance from the camera (world units) before fog begins accumulating.
    pub start_distance: f32,
    /// Maximum fog blend opacity in `[0.0, 1.0]`.
    pub max_opacity: f32,
    /// Exponential height fog density (`>= 0.0`; `0.0` disables the height term).
    pub height_density: f32,
    /// Height attenuation rate (higher values confine fog closer to `height_base`).
    pub height_falloff: f32,
    /// World-space Y elevation where height fog density is maximum.
    pub height_base: f32,
    /// Linear RGB horizon tint color blended by aerial perspective.
    pub horizon_color: [f32; 3],
    /// Strength of aerial perspective horizon blending in `[0.0, 1.0]`.
    pub aerial_perspective: f32,
    /// Linear RGB directional sun forward-scattering tint.
    pub sun_color: [f32; 3],
    /// Intensity of directional sun forward-scattering tint (`>= 0.0`).
    pub sun_intensity: f32,
    /// Exponent controlling the tightness of the sun scattering halo (`>= 1.0`).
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

/// Evaluate the exponential distance + height fog blend factor in `[0, max_opacity]`.
/// Mirrors `applyExponentialFog` in `shaders/post_composite.comp` (B-134).
#[must_use]
pub fn evaluate_fog_factor(camera_pos: Vec3, world_pos: Vec3, config: &FogConfig) -> f32 {
    if !config.enabled {
        return 0.0;
    }
    let to_pixel = world_pos - camera_pos;
    let dist = to_pixel.length();
    if !dist.is_finite() {
        return 0.0;
    }
    let density = config.density.max(0.0);
    let start_distance = config.start_distance.max(0.0);
    let max_opacity = config.max_opacity.clamp(0.0, 1.0);
    let height_density = config.height_density.max(0.0);
    let height_falloff = config.height_falloff.max(0.0);

    let effective_dist = (dist - start_distance).max(0.0);
    let mut optical_depth = effective_dist * density;
    if height_density > 0.0 && effective_dist > 0.0 {
        let y0 = camera_pos.y - config.height_base;
        let y1 = world_pos.y - config.height_base;
        let dy = y1 - y0;
        let avg_height_density = if height_falloff > 1e-5 && (height_falloff * dy).abs() > 1e-4 {
            let e0 = (-(height_falloff * y0).clamp(-20.0, 20.0)).exp();
            let e1 = (-(height_falloff * y1).clamp(-20.0, 20.0)).exp();
            (e0 - e1) / (height_falloff * dy)
        } else {
            (-(height_falloff * 0.5 * (y0 + y1)).clamp(-20.0, 20.0)).exp()
        };
        optical_depth += height_density * effective_dist * avg_height_density.max(0.0);
    }
    (1.0 - (-optical_depth.max(0.0)).exp()).clamp(0.0, max_opacity)
}

/// Apply distance + height exponential fog with aerial perspective and horizon/sun tinting
/// to a linear-HDR RGB color. Mirrors `applyExponentialFog` in `shaders/post_composite.comp`.
#[must_use]
pub fn apply_fog_rgb(
    scene_rgb: [f32; 3],
    camera_pos: Vec3,
    world_pos: Vec3,
    sun_dir: Vec3,
    config: &FogConfig,
) -> [f32; 3] {
    if !config.enabled {
        return scene_rgb;
    }
    let to_pixel = world_pos - camera_pos;
    let dist = to_pixel.length();
    let view_dir = if dist > 1e-6 {
        to_pixel / dist
    } else {
        Vec3::NEG_Z
    };
    let fog_amount = evaluate_fog_factor(camera_pos, world_pos, config);
    let aerial = config.aerial_perspective.clamp(0.0, 1.0);
    let horizon_mix = ((1.0 - view_dir.y.abs()).clamp(0.0, 1.0).powf(4.0) * aerial).clamp(0.0, 1.0);

    let mut fog_color = [
        config.color[0].max(0.0) * (1.0 - horizon_mix)
            + config.horizon_color[0].max(0.0) * horizon_mix,
        config.color[1].max(0.0) * (1.0 - horizon_mix)
            + config.horizon_color[1].max(0.0) * horizon_mix,
        config.color[2].max(0.0) * (1.0 - horizon_mix)
            + config.horizon_color[2].max(0.0) * horizon_mix,
    ];
    let sun_intensity = config.sun_intensity.max(0.0);
    if sun_intensity > 0.0 {
        let sdir = sun_dir.normalize_or_zero();
        let sun_cos = view_dir.dot(sdir).max(0.0);
        let sun_scatter = sun_cos.powf(config.sun_exponent.max(1.0)) * sun_intensity;
        fog_color[0] += config.sun_color[0].max(0.0) * sun_scatter;
        fog_color[1] += config.sun_color[1].max(0.0) * sun_scatter;
        fog_color[2] += config.sun_color[2].max(0.0) * sun_scatter;
    }
    [
        scene_rgb[0] * (1.0 - fog_amount) + fog_color[0] * fog_amount,
        scene_rgb[1] * (1.0 - fog_amount) + fog_color[1] * fog_amount,
        scene_rgb[2] * (1.0 - fog_amount) + fog_color[2] * fog_amount,
    ]
}

/// Quality preset for the FXAA anti-aliasing compute pass (B-136).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum FxaaQuality {
    /// Fast edge smoothing (4 search steps, looser edge threshold).
    Low,
    /// Balanced edge smoothing (8 search steps, default).
    #[default]
    Medium,
    /// High-quality edge smoothing (12 search steps, tighter edge threshold).
    High,
    /// Maximum edge span smoothing (16 search steps, finest sub-pixel blend).
    Extreme,
}

impl FxaaQuality {
    /// Returns `(edge_threshold, edge_threshold_min, subpix_quality, max_search_steps)`.
    #[must_use]
    pub fn params(self) -> (f32, f32, f32, u32) {
        match self {
            FxaaQuality::Low => (0.25, 0.0833, 0.5, 4),
            FxaaQuality::Medium => (0.166, 0.0625, 0.75, 8),
            FxaaQuality::High => (0.125, 0.0312, 0.85, 12),
            FxaaQuality::Extreme => (0.063, 0.0312, 1.0, 16),
        }
    }
}

/// Runtime parameters for the FXAA post-processing anti-aliasing pass (B-136).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct FxaaConfig {
    /// Master runtime toggle (default `false`).
    pub enabled: bool,
    /// Quality preset controlling edge search span and default thresholds.
    pub quality: FxaaQuality,
    /// Local contrast threshold required to trigger edge smoothing (`[0.01, 1.0]`).
    pub edge_threshold: f32,
    /// Minimum darkness threshold below which edges are ignored (`[0.0, 0.5]`).
    pub edge_threshold_min: f32,
    /// Sub-pixel aliasing removal blend factor (`[0.0, 1.0]`).
    pub subpix_quality: f32,
}

impl Default for FxaaConfig {
    fn default() -> Self {
        Self::from_quality(FxaaQuality::Medium, false)
    }
}

impl FxaaConfig {
    /// Build a configuration initialized with `quality`'s preset thresholds.
    #[must_use]
    pub fn from_quality(quality: FxaaQuality, enabled: bool) -> Self {
        let (edge_threshold, edge_threshold_min, subpix_quality, _) = quality.params();
        Self {
            enabled,
            quality,
            edge_threshold,
            edge_threshold_min,
            subpix_quality,
        }
    }
}

/// Rec. 709 relative luminance used by `shaders/fxaa.comp` (B-136).
#[must_use]
pub fn fxaa_luma(rgb: [f32; 3]) -> f32 {
    0.2126 * rgb[0].max(0.0) + 0.7152 * rgb[1].max(0.0) + 0.0722 * rgb[2].max(0.0)
}

/// Default cubic edge dimension for the identity 3D color-grading LUT (B-144).
pub const DEFAULT_LUT_SIZE: u32 = 16;

/// Runtime parameters for the 3D LUT color grading pass (B-144).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct LutConfig {
    /// Master runtime toggle (default `false`).
    pub enabled: bool,
    /// Blend intensity between original color (`0.0`) and graded LUT output (`1.0`).
    pub intensity: f32,
    /// Cubic edge dimension of the active 3D LUT texture (e.g. `16` or `32`).
    pub size: u32,
}

impl Default for LutConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            intensity: 1.0,
            size: DEFAULT_LUT_SIZE,
        }
    }
}

/// Generate a neutral identity `size × size × size` 3D LUT (`[r, g, b, 1.0]`),
/// indexed by `r + g * size + b * size * size`.
#[must_use]
pub fn generate_identity_lut_3d(size: u32) -> Vec<[f32; 4]> {
    let s = size.max(2);
    let inv = 1.0 / (s - 1) as f32;
    let Some(total) = (s as usize)
        .checked_mul(s as usize)
        .and_then(|v| v.checked_mul(s as usize))
    else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(total);
    for b in 0..s {
        for g in 0..s {
            for r in 0..s {
                out.push([r as f32 * inv, g as f32 * inv, b as f32 * inv, 1.0]);
            }
        }
    }
    out
}

/// Trilinearly sample a `size × size × size` 3D LUT in `[0, 1]^3`.
/// Mirrors `shaders/post_lut.comp`.
#[must_use]
pub fn sample_lut_3d(lut: &[[f32; 4]], size: u32, rgb: [f32; 3]) -> [f32; 3] {
    let s = size as usize;
    let expected = s.checked_mul(s).and_then(|v| v.checked_mul(s));
    if s < 2 || expected.map_or(true, |n| lut.len() < n) {
        return rgb;
    }
    let max_idx = (s - 1) as f32;
    let clamp01 = |v: f32| if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 };
    let fx = clamp01(rgb[0]) * max_idx;
    let fy = clamp01(rgb[1]) * max_idx;
    let fz = clamp01(rgb[2]) * max_idx;

    let x0 = (fx.floor() as usize).min(s - 1);
    let y0 = (fy.floor() as usize).min(s - 1);
    let z0 = (fz.floor() as usize).min(s - 1);
    let x1 = (x0 + 1).min(s - 1);
    let y1 = (y0 + 1).min(s - 1);
    let z1 = (z0 + 1).min(s - 1);

    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;
    let tz = fz - z0 as f32;

    let fetch = |x: usize, y: usize, z: usize| lut[x + y * s + z * s * s];
    let lerp3 = |a: [f32; 4], b: [f32; 4], t: f32| {
        [
            a[0] + (b[0] - a[0]) * t,
            a[1] + (b[1] - a[1]) * t,
            a[2] + (b[2] - a[2]) * t,
            1.0,
        ]
    };

    let c00 = lerp3(fetch(x0, y0, z0), fetch(x1, y0, z0), tx);
    let c10 = lerp3(fetch(x0, y1, z0), fetch(x1, y1, z0), tx);
    let c01 = lerp3(fetch(x0, y0, z1), fetch(x1, y0, z1), tx);
    let c11 = lerp3(fetch(x0, y1, z1), fetch(x1, y1, z1), tx);
    let c0 = lerp3(c00, c10, ty);
    let c1 = lerp3(c01, c11, ty);
    let c = lerp3(c0, c1, tz);
    [c[0], c[1], c[2]]
}

/// Runtime parameters for the Depth of Field circle-of-confusion bokeh blur pass (B-144).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct DepthOfFieldConfig {
    /// Master runtime toggle (default `false`).
    pub enabled: bool,
    /// Positive view-space distance at peak sharpness (world units).
    pub focus_distance: f32,
    /// Total depth band centered on `focus_distance` that remains sharply in focus.
    pub focus_range: f32,
    /// Maximum blur radius in pixels at `|CoC| == 1.0`.
    pub max_blur_radius: f32,
    /// Multiplier for foreground (closer than focus) blur amount (`>= 0.0`).
    pub near_blur_scale: f32,
    /// Multiplier for background (farther than focus) blur amount (`>= 0.0`).
    pub far_blur_scale: f32,
}

impl Default for DepthOfFieldConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            focus_distance: 10.0,
            focus_range: 5.0,
            max_blur_radius: 8.0,
            near_blur_scale: 1.0,
            far_blur_scale: 1.0,
        }
    }
}

/// Compute signed circle-of-confusion in `[-1.0, 1.0]` for a positive view-space depth.
/// Negative values denote near-field blur, positive values denote far-field blur, and
/// `0.0` denotes the sharp focus band. Mirrors `shaders/post_dof.comp`.
#[must_use]
pub fn evaluate_circle_of_confusion(view_depth: f32, config: &DepthOfFieldConfig) -> f32 {
    if !config.enabled || !view_depth.is_finite() {
        return 0.0;
    }
    let focus_dist = config.focus_distance.max(0.01);
    let half_range = (config.focus_range.max(0.0)) * 0.5;
    let d = view_depth.max(0.0);
    if d < focus_dist - half_range {
        let near_edge = (focus_dist - half_range).max(0.01);
        let t = ((near_edge - d) / near_edge).clamp(0.0, 1.0);
        -(t * config.near_blur_scale.max(0.0)).clamp(0.0, 1.0)
    } else if d > focus_dist + half_range {
        let far_edge = focus_dist + half_range;
        let denom = focus_dist.max(0.1);
        let t = ((d - far_edge) / denom).clamp(0.0, 1.0);
        (t * config.far_blur_scale.max(0.0)).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Runtime parameters for the camera motion blur compute pass (B-144).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct MotionBlurConfig {
    /// Master runtime toggle (default `false`).
    pub enabled: bool,
    /// Shutter/velocity scale multiplier (`[0.0, 2.0]`).
    pub strength: f32,
    /// Maximum blur streak length in pixels.
    pub max_velocity_px: f32,
    /// Directional tap count along the motion vector (`1..=16`).
    pub sample_count: u32,
}

impl Default for MotionBlurConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            strength: 0.5,
            max_velocity_px: 24.0,
            sample_count: 8,
        }
    }
}

/// Compute screen-space UV velocity `(prev_uv - uv)` from a pixel's depth, the current
/// inverse view-projection matrix, and the previous frame's view-projection matrix.
/// Mirrors `shaders/post_motion_blur.comp`.
#[must_use]
pub fn compute_camera_velocity_uv(
    uv: [f32; 2],
    depth: f32,
    inv_view_proj: &glam::Mat4,
    prev_view_proj: &glam::Mat4,
) -> [f32; 2] {
    let ndc = glam::Vec4::new(uv[0] * 2.0 - 1.0, uv[1] * 2.0 - 1.0, depth, 1.0);
    let world_h = *inv_view_proj * ndc;
    if world_h.w.abs() <= 1e-6 {
        return [0.0, 0.0];
    }
    let world = world_h.truncate() / world_h.w;
    let prev_clip = *prev_view_proj * world.extend(1.0);
    if prev_clip.w.abs() <= 1e-6 {
        return [0.0, 0.0];
    }
    let prev_uv = [
        (prev_clip.x / prev_clip.w) * 0.5 + 0.5,
        (prev_clip.y / prev_clip.w) * 0.5 + 0.5,
    ];
    let vx = prev_uv[0] - uv[0];
    let vy = prev_uv[1] - uv[1];
    if vx.is_finite() && vy.is_finite() {
        [vx, vy]
    } else {
        [0.0, 0.0]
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

