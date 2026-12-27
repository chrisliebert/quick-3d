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
            PostPass::Bloom | PostPass::Ssao | PostPass::Oit => hdr_target,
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

