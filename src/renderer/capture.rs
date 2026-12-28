// Copyright(C) 2016-2026 Chris Liebert
//! Headless offscreen capture configuration, deterministic readiness policies,
//! canonical RGBA8 hashing (pure-Rust SHA-256), and before/after image
//! regression comparison (GH #48).

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::camera::Camera;
#[cfg(not(target_arch = "wasm32"))]
use crate::renderer::{RenderStats, RendererError};
#[cfg(target_arch = "wasm32")]
use crate::renderer_wasm::{RenderStats, RendererError};

/// Adapter selection preference for headless rendering backends.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HeadlessAdapter {
    /// Automatically choose the best available adapter (preferring hardware).
    #[default]
    Auto,
    /// Prefer a physical GPU (discrete or integrated).
    Hardware,
    /// Prefer a software/CPU rasterizer (e.g., Lavapipe, SwiftShader, Basic Render Driver).
    Software,
}

/// Backend family preference for headless renderer construction.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HeadlessBackendKind {
    /// Default platform backend (Vulkan on Windows/Linux, Metal on macOS).
    #[default]
    Auto,
    /// Vulkan 1.2 surface-less offscreen backend.
    Vulkan,
    /// `wgpu`-backed WebGPU offscreen backend (requires `--features webgpu`).
    WebGpu,
    /// Native Apple Metal offscreen backend (macOS).
    Metal,
}

/// Canonical pixel layout returned by headless readback.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ReadbackFormat {
    /// Tightly packed 8-bit sRGB RGBA (`width * height * 4`). Matches swapchain output.
    #[default]
    Rgba8Srgb,
    /// Tightly packed 8-bit linear/UNORM RGBA (`width * height * 4`).
    Rgba8Unorm,
}

impl ReadbackFormat {
    #[inline]
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            ReadbackFormat::Rgba8Srgb => "rgba8_srgb",
            ReadbackFormat::Rgba8Unorm => "rgba8_unorm",
        }
    }
}

/// Configuration passed to headless `Renderer` constructors.
#[derive(Clone, Debug, PartialEq)]
pub struct HeadlessConfig {
    /// Preferred GPU or software adapter.
    pub adapter: HeadlessAdapter,
    /// Requested MSAA sample count (`1`, `2`, or `4`; clamped to device limits).
    pub msaa_samples: u32,
    /// Enable backend validation/debug error capture (e.g. `VK_LAYER_KHRONOS_validation`).
    pub validation: bool,
    /// Output pixel format for readback buffers.
    pub readback_format: ReadbackFormat,
    /// Optional fixed frame delta time in seconds for deterministic simulations (e.g., particles).
    pub fixed_dt: Option<f32>,
}

impl Default for HeadlessConfig {
    fn default() -> Self {
        Self {
            adapter: HeadlessAdapter::Auto,
            msaa_samples: 1,
            validation: false,
            readback_format: ReadbackFormat::Rgba8Srgb,
            fixed_dt: None,
        }
    }
}

/// Runtime readiness snapshot for multi-frame rendering passes.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct RenderReadiness {
    /// True when shadow maps are clean across all in-flight frame slots.
    pub shadows_ready: bool,
    /// True when previous-frame SSR reflection history is populated and valid.
    pub reflections_history_ready: bool,
    /// True when previous-frame view-projection matrix is valid for motion blur.
    pub prev_view_proj_ready: bool,
    /// True when the Hi-Z occlusion depth pyramid is populated and valid.
    pub hiz_ready: bool,
}

impl RenderReadiness {
    /// Returns `true` when every *enabled* multi-frame dependency is ready.
    #[inline]
    #[must_use]
    pub fn is_ready(
        self,
        shadows_enabled: bool,
        reflections_enabled: bool,
        motion_blur_enabled: bool,
        hiz_enabled: bool,
    ) -> bool {
        (!shadows_enabled || self.shadows_ready)
            && (!reflections_enabled || self.reflections_history_ready)
            && (!motion_blur_enabled || self.prev_view_proj_ready)
            && (!hiz_enabled || self.hiz_ready)
    }
}

/// Optional pixel-level content verification performed before accepting a settled capture.
#[derive(Clone, Debug, PartialEq)]
pub struct ContentCheck {
    /// Minimum fraction (`0.0..=1.0`) of pixels that must differ from `clear_color`.
    /// When `0.0`, clear-color rejection is disabled.
    pub min_non_clear_ratio: f32,
    /// Expected background/clear color (`[r, g, b, a]` in `0..=255`).
    pub clear_color: [u8; 4],
    /// Per-channel tolerance around `clear_color` for considering a pixel "clear".
    pub clear_tolerance: u8,
    /// Optional inter-frame mean absolute channel delta threshold (`0..=255`) for convergence.
    pub max_interframe_mean_diff: Option<f32>,
    /// Hard upper bound on rendered frames while waiting for content/convergence.
    pub max_frames: u32,
}

impl Default for ContentCheck {
    fn default() -> Self {
        Self {
            min_non_clear_ratio: 0.01,
            clear_color: [0, 0, 0, 255],
            clear_tolerance: 2,
            max_interframe_mean_diff: None,
            max_frames: 16,
        }
    }
}

/// Deterministic warm-up and readiness policy applied before reading back a frame.
#[derive(Clone, Debug, PartialEq)]
pub struct SettlePolicy {
    /// Minimum number of frames to render before evaluating readiness or capturing.
    pub warmup_frames: u32,
    /// Keep rendering until enabled multi-frame history buffers (shadows/SSR/motion/Hi-Z) are valid.
    pub wait_for_history: bool,
    /// Optional pixel content / convergence check before accepting the frame.
    pub wait_for_content: Option<ContentCheck>,
    /// Skip GPU→CPU readback during warm-up frames when no content check requires pixels.
    pub readback_only_on_last: bool,
    /// Reset temporal/history state before starting this capture (order-independent determinism).
    pub reset_temporal_state: bool,
    /// Optional fixed delta time override (seconds) for this capture.
    pub fixed_dt: Option<f32>,
    /// Safety cap on total frames rendered while waiting for history readiness.
    pub max_history_frames: u32,
}

impl Default for SettlePolicy {
    fn default() -> Self {
        Self {
            warmup_frames: 2,
            wait_for_history: true,
            wait_for_content: None,
            readback_only_on_last: true,
            reset_temporal_state: false,
            fixed_dt: None,
            max_history_frames: 8,
        }
    }
}

impl SettlePolicy {
    /// Fast single-frame capture without history wait (useful for rapid smoke checks).
    #[must_use]
    pub fn immediate() -> Self {
        Self {
            warmup_frames: 1,
            wait_for_history: false,
            wait_for_content: None,
            readback_only_on_last: true,
            reset_temporal_state: false,
            fixed_dt: None,
            max_history_frames: 1,
        }
    }

    /// Strict canonical capture policy: resets temporal state, uses a fixed dt,
    /// warms up shadows/SSR/Hi-Z, and optionally verifies non-blank content.
    #[must_use]
    pub fn deterministic(warmup_frames: u32, fixed_dt: f32) -> Self {
        Self {
            warmup_frames: warmup_frames.max(1),
            wait_for_history: true,
            wait_for_content: None,
            readback_only_on_last: true,
            reset_temporal_state: true,
            fixed_dt: Some(fixed_dt),
            max_history_frames: warmup_frames.max(8),
        }
    }
}

/// Options controlling a single frame capture or shot.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CaptureOptions {
    /// Warm-up and readiness policy.
    pub settle: SettlePolicy,
    /// Requested pixel format for the returned `CapturedImage`.
    pub readback_format: ReadbackFormat,
}

/// A tightly packed RGBA8 image returned from headless rendering or loaded from PNG.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CapturedImage {
    pub width: u32,
    pub height: u32,
    pub format: ReadbackFormat,
    /// Tightly packed row-major RGBA8 pixels (`width * height * 4` bytes).
    pub rgba: Vec<u8>,
}

impl CapturedImage {
    /// Create a new `CapturedImage`, validating the pixel buffer length.
    pub fn new(
        width: u32,
        height: u32,
        format: ReadbackFormat,
        rgba: Vec<u8>,
    ) -> Result<Self, RendererError> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|px| px.checked_mul(4))
            .ok_or_else(|| RendererError::VulkanError("image dimensions overflow".to_string()))?;
        if rgba.len() != expected {
            return Err(RendererError::VulkanError(format!(
                "CapturedImage buffer length mismatch: expected {expected} bytes for {width}x{height} RGBA8, got {}",
                rgba.len()
            )));
        }
        Ok(Self {
            width,
            height,
            format,
            rgba,
        })
    }

    /// Lowercase hex SHA-256 hash of the canonical raw RGBA8 pixel buffer
    /// (independent of PNG compression level or chunk metadata).
    #[must_use]
    pub fn pixel_sha256(&self) -> String {
        sha256_hex(&self.rgba)
    }

    /// Read a single RGBA pixel at `(x, y)`.
    #[inline]
    #[must_use]
    pub fn pixel(&self, x: u32, y: u32) -> [u8; 4] {
        let idx = ((y * self.width + x) * 4) as usize;
        [
            self.rgba[idx],
            self.rgba[idx + 1],
            self.rgba[idx + 2],
            self.rgba[idx + 3],
        ]
    }

    /// Fraction (`0.0..=1.0`) of pixels that differ from `clear_color` by more than `tolerance`.
    #[must_use]
    pub fn non_clear_ratio(&self, clear_color: [u8; 4], tolerance: u8) -> f32 {
        let total = (self.width as usize) * (self.height as usize);
        if total == 0 {
            return 0.0;
        }
        let mut non_clear = 0usize;
        for px in self.rgba.chunks_exact(4) {
            let dr = px[0].abs_diff(clear_color[0]);
            let dg = px[1].abs_diff(clear_color[1]);
            let db = px[2].abs_diff(clear_color[2]);
            if dr > tolerance || dg > tolerance || db > tolerance {
                non_clear += 1;
            }
        }
        non_clear as f32 / total as f32
    }

    /// Fraction (`0.0..=1.0`) of pixels that differ from the top-left corner pixel.
    #[must_use]
    pub fn non_uniform_ratio(&self, tolerance: u8) -> f32 {
        if self.rgba.len() < 4 {
            return 0.0;
        }
        let corner = [self.rgba[0], self.rgba[1], self.rgba[2], self.rgba[3]];
        self.non_clear_ratio(corner, tolerance)
    }

    /// Mean absolute per-channel difference (`0..=255`) between two same-sized images.
    #[must_use]
    pub fn mean_abs_diff(&self, other: &CapturedImage) -> f32 {
        if self.width != other.width || self.height != other.height || self.rgba.is_empty() {
            return 255.0;
        }
        let mut sum: u64 = 0;
        for (&a, &b) in self.rgba.iter().zip(other.rgba.iter()) {
            sum += a.abs_diff(b) as u64;
        }
        sum as f32 / self.rgba.len() as f32
    }

    /// Encode this image to a PNG file, creating parent directories if needed.
    pub fn save_png(&self, path: impl AsRef<Path>) -> Result<(), RendererError> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|e| {
                    RendererError::VulkanError(format!(
                        "failed to create output directory {}: {e}",
                        parent.display()
                    ))
                })?;
            }
        }
        let img = image::RgbaImage::from_raw(self.width, self.height, self.rgba.clone())
            .ok_or_else(|| {
                RendererError::VulkanError(format!(
                    "failed to wrap {}x{} RGBA8 buffer for PNG encoding",
                    self.width, self.height
                ))
            })?;
        img.save_with_format(path, image::ImageFormat::Png)
            .map_err(|e| {
                RendererError::VulkanError(format!(
                    "failed to write PNG {}: {e}",
                    path.display()
                ))
            })
    }

    /// Load a PNG (or any supported image) from disk and convert to canonical RGBA8.
    pub fn from_png_file(path: impl AsRef<Path>) -> Result<Self, RendererError> {
        let path = path.as_ref();
        let decoded = image::open(path).map_err(|e| {
            RendererError::VulkanError(format!("failed to load image {}: {e}", path.display()))
        })?;
        let rgba = decoded.to_rgba8();
        let (width, height) = rgba.dimensions();
        Self::new(width, height, ReadbackFormat::Rgba8Srgb, rgba.into_raw())
    }
}

/// Specification for a single named capture in `Renderer::capture_shots`.
pub struct ShotSpec {
    pub name: String,
    pub output_path: std::path::PathBuf,
    pub camera: Camera,
    pub options: CaptureOptions,
}

/// Result of one shot executed via `Renderer::capture_shots`.
#[derive(Clone, Debug)]
pub struct ShotResult {
    pub name: String,
    pub output_path: std::path::PathBuf,
    pub width: u32,
    pub height: u32,
    pub pixel_sha256: String,
    pub frames_rendered: u32,
    pub stats: RenderStats,
}

/// Comparison strictness tier for deterministic regression testing.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ImageCompareTier {
    /// Require identical `pixel_sha256` (or `max_channel_diff <= thresholds.max_channel_diff`).
    /// Recommended for same-GPU A/B checks and pinned CI software rasterizers (Lavapipe).
    #[default]
    Exact,
    /// Allow bounded perceptual/numeric drift (SSIM, RMSE, bad-pixel ratio, max channel diff).
    /// Recommended for cross-driver or cross-backend checks (Vulkan vs Metal vs WebGPU).
    Tolerant,
}

/// Pass/fail thresholds for `compare_images`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ImageCompareThresholds {
    pub tier: ImageCompareTier,
    /// Maximum allowed per-channel absolute difference (`0..=255`).
    pub max_channel_diff: u8,
    /// Maximum allowed root-mean-square error (`0..=255` scale).
    pub max_rmse: f64,
    /// Per-channel delta above which a pixel counts as a "bad pixel".
    pub bad_pixel_threshold: u8,
    /// Maximum fraction (`0.0..=1.0`) of bad pixels allowed.
    pub max_bad_pixel_ratio: f64,
    /// Minimum allowed luminance SSIM (`-1.0..=1.0`).
    pub min_ssim: f64,
}

impl Default for ImageCompareThresholds {
    fn default() -> Self {
        Self::exact()
    }
}

impl ImageCompareThresholds {
    /// Bit-exact comparison (`pixel_sha256` must match; `max_channel_diff == 0`).
    #[must_use]
    pub fn exact() -> Self {
        Self {
            tier: ImageCompareTier::Exact,
            max_channel_diff: 0,
            max_rmse: 0.0,
            bad_pixel_threshold: 0,
            max_bad_pixel_ratio: 0.0,
            min_ssim: 1.0,
        }
    }

    /// Tolerant cross-driver/cross-backend thresholds catching structural or seam regressions.
    #[must_use]
    pub fn tolerant() -> Self {
        Self {
            tier: ImageCompareTier::Tolerant,
            max_channel_diff: 12,
            max_rmse: 3.0,
            bad_pixel_threshold: 4,
            max_bad_pixel_ratio: 0.01,
            min_ssim: 0.985,
        }
    }
}

/// Structured result of comparing a `before` reference image against an `after` capture.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ImageCompareReport {
    pub passed: bool,
    pub tier: ImageCompareTier,
    pub pixel_sha256_match: bool,
    pub before_sha256: String,
    pub after_sha256: String,
    pub width: u32,
    pub height: u32,
    pub compared_pixels: usize,
    pub mae: f64,
    pub rmse: f64,
    pub psnr: f64,
    pub ssim: f64,
    pub max_channel_diff: u8,
    pub diff_pixel_count: usize,
    pub bad_pixel_count: usize,
    pub bad_pixel_ratio: f64,
    /// Bounding box `[min_x, min_y, max_x, max_y]` of differing pixels, if any.
    pub changed_bbox: Option<[u32; 4]>,
    pub reason: String,
}

impl ImageCompareReport {
    /// Serialize this report to compact JSON without requiring `serde_json`.
    #[must_use]
    pub fn to_json(&self) -> String {
        let bbox = match self.changed_bbox {
            Some([x0, y0, x1, y1]) => format!("[{x0}, {y0}, {x1}, {y1}]"),
            None => "null".to_string(),
        };
        let tier_str = match self.tier {
            ImageCompareTier::Exact => "exact",
            ImageCompareTier::Tolerant => "tolerant",
        };
        format!(
            "{{\n  \"passed\": {},\n  \"tier\": \"{tier_str}\",\n  \"pixel_sha256_match\": {},\n  \"before_sha256\": \"{}\",\n  \"after_sha256\": \"{}\",\n  \"width\": {},\n  \"height\": {},\n  \"compared_pixels\": {},\n  \"mae\": {:.6},\n  \"rmse\": {:.6},\n  \"psnr\": {:.4},\n  \"ssim\": {:.6},\n  \"max_channel_diff\": {},\n  \"diff_pixel_count\": {},\n  \"bad_pixel_count\": {},\n  \"bad_pixel_ratio\": {:.6},\n  \"changed_bbox\": {bbox},\n  \"reason\": \"{}\"\n}}\n",
            self.passed,
            self.pixel_sha256_match,
            escape_json(&self.before_sha256),
            escape_json(&self.after_sha256),
            self.width,
            self.height,
            self.compared_pixels,
            self.mae,
            self.rmse,
            self.psnr,
            self.ssim,
            self.max_channel_diff,
            self.diff_pixel_count,
            self.bad_pixel_count,
            self.bad_pixel_ratio,
            escape_json(&self.reason),
        )
    }
}

/// Sidecar provenance metadata stored alongside committed screenshots (`<name>.meta.json`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CaptureMetadata {
    pub pixel_sha256: String,
    pub width: u32,
    pub height: u32,
    pub backend: String,
    pub adapter_name: String,
    pub msaa_samples: u32,
    pub readback_format: String,
    pub scene_source: String,
    pub git_sha: String,
}

impl CaptureMetadata {
    #[must_use]
    pub fn to_json(&self) -> String {
        format!(
            "{{\n  \"pixel_sha256\": \"{}\",\n  \"width\": {},\n  \"height\": {},\n  \"backend\": \"{}\",\n  \"adapter_name\": \"{}\",\n  \"msaa_samples\": {},\n  \"readback_format\": \"{}\",\n  \"scene_source\": \"{}\",\n  \"git_sha\": \"{}\"\n}}\n",
            escape_json(&self.pixel_sha256),
            self.width,
            self.height,
            escape_json(&self.backend),
            escape_json(&self.adapter_name),
            self.msaa_samples,
            escape_json(&self.readback_format),
            escape_json(&self.scene_source),
            escape_json(&self.git_sha),
        )
    }

    /// Save metadata JSON next to the screenshot (`<stem>.meta.json`).
    pub fn save_json(&self, path: impl AsRef<Path>) -> Result<(), RendererError> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|e| {
                    RendererError::VulkanError(format!(
                        "failed to create metadata directory {}: {e}",
                        parent.display()
                    ))
                })?;
            }
        }
        std::fs::write(path, self.to_json()).map_err(|e| {
            RendererError::VulkanError(format!(
                "failed to write metadata {}: {e}",
                path.display()
            ))
        })
    }
}

fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

/// Compare `before` and `after` images deterministically using canonical RGBA8 pixels.
///
/// If `mask` is provided, pixels where `mask.rgba[i + 3] == 0` or `mask.rgba[i] == 0`
/// are excluded from error metrics and bounding-box calculation.
///
/// Returns `(report, heatmap, side_by_side)` where `heatmap` and `side_by_side` are
/// generated when `emit_diff_images` is true and dimensions match.
pub fn compare_images(
    before: &CapturedImage,
    after: &CapturedImage,
    mask: Option<&CapturedImage>,
    thresholds: &ImageCompareThresholds,
    emit_diff_images: bool,
) -> (ImageCompareReport, Option<CapturedImage>, Option<CapturedImage>) {
    let before_sha = before.pixel_sha256();
    let after_sha = after.pixel_sha256();
    let sha_match = before_sha == after_sha;

    if before.width != after.width || before.height != after.height {
        let report = ImageCompareReport {
            passed: false,
            tier: thresholds.tier,
            pixel_sha256_match: false,
            before_sha256: before_sha,
            after_sha256: after_sha,
            width: after.width,
            height: after.height,
            compared_pixels: 0,
            mae: 255.0,
            rmse: 255.0,
            psnr: 0.0,
            ssim: 0.0,
            max_channel_diff: 255,
            diff_pixel_count: (after.width as usize) * (after.height as usize),
            bad_pixel_count: (after.width as usize) * (after.height as usize),
            bad_pixel_ratio: 1.0,
            changed_bbox: None,
            reason: format!(
                "dimension mismatch: before={}x{}, after={}x{}",
                before.width, before.height, after.width, after.height
            ),
        };
        return (report, None, None);
    }

    let w = before.width;
    let h = before.height;
    let use_mask = mask
        .map(|m| m.width == w && m.height == h)
        .unwrap_or(false);

    let mut compared_pixels = 0usize;
    let mut sum_abs: f64 = 0.0;
    let mut sum_sq: f64 = 0.0;
    let mut max_diff: u8 = 0;
    let mut diff_pixel_count = 0usize;
    let mut bad_pixel_count = 0usize;
    let mut min_x = u32::MAX;
    let mut min_y = u32::MAX;
    let mut max_x = 0u32;
    let mut max_y = 0u32;

    let mut luma_a = Vec::with_capacity((w * h) as usize);
    let mut luma_b = Vec::with_capacity((w * h) as usize);
    let mut heatmap_rgba = if emit_diff_images {
        vec![0u8; (w * h * 4) as usize]
    } else {
        Vec::new()
    };

    for y in 0..h {
        for x in 0..w {
            let idx = ((y * w + x) * 4) as usize;
            let masked_out = if use_mask {
                let m = mask.unwrap();
                m.rgba[idx] == 0 || m.rgba[idx + 3] == 0
            } else {
                false
            };

            let la = 0.2126 * before.rgba[idx] as f64
                + 0.7152 * before.rgba[idx + 1] as f64
                + 0.0722 * before.rgba[idx + 2] as f64;
            let lb = 0.2126 * after.rgba[idx] as f64
                + 0.7152 * after.rgba[idx + 1] as f64
                + 0.0722 * after.rgba[idx + 2] as f64;
            luma_a.push(la);
            luma_b.push(if masked_out { la } else { lb });

            if masked_out {
                if emit_diff_images {
                    heatmap_rgba[idx..idx + 4].copy_from_slice(&[32, 32, 48, 255]);
                }
                continue;
            }

            compared_pixels += 1;
            let mut px_max = 0u8;
            for c in 0..4 {
                let d = before.rgba[idx + c].abs_diff(after.rgba[idx + c]);
                sum_abs += d as f64;
                sum_sq += (d as f64) * (d as f64);
                if d > px_max {
                    px_max = d;
                }
            }
            if px_max > max_diff {
                max_diff = px_max;
            }
            if px_max > 0 {
                diff_pixel_count += 1;
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
            }
            if px_max > thresholds.bad_pixel_threshold {
                bad_pixel_count += 1;
            }

            if emit_diff_images {
                if px_max == 0 {
                    // Dimmed grayscale context where images match.
                    let g = (la * 0.25) as u8;
                    heatmap_rgba[idx..idx + 4].copy_from_slice(&[g, g, g, 255]);
                } else {
                    // Amplify subtle diffs so 1-LSB shifts are clearly visible.
                    let v = (px_max as u32 * 8).min(255) as u8;
                    heatmap_rgba[idx] = 255;
                    heatmap_rgba[idx + 1] = 255u8.saturating_sub(v);
                    heatmap_rgba[idx + 2] = 0;
                    heatmap_rgba[idx + 3] = 255;
                }
            }
        }
    }

    let channel_samples = (compared_pixels * 4).max(1) as f64;
    let mae = sum_abs / channel_samples;
    let mse = sum_sq / channel_samples;
    let rmse = mse.sqrt();
    let psnr = if mse == 0.0 {
        f64::INFINITY
    } else {
        10.0 * ((255.0_f64 * 255.0_f64) / mse).log10()
    };
    let bad_pixel_ratio = if compared_pixels == 0 {
        0.0
    } else {
        bad_pixel_count as f64 / compared_pixels as f64
    };
    let ssim = compute_ssim(&luma_a, &luma_b, w as usize, h as usize);
    let changed_bbox = if diff_pixel_count > 0 {
        Some([min_x, min_y, max_x, max_y])
    } else {
        None
    };

    let (passed, reason) = match thresholds.tier {
        ImageCompareTier::Exact => {
            if (sha_match && !use_mask) || max_diff <= thresholds.max_channel_diff {
                (true, "exact match".to_string())
            } else {
                (
                    false,
                    format!(
                        "exact mismatch: max_channel_diff={max_diff} > {} (diff_pixels={diff_pixel_count})",
                        thresholds.max_channel_diff
                    ),
                )
            }
        }
        ImageCompareTier::Tolerant => {
            let mut failures = Vec::new();
            if max_diff > thresholds.max_channel_diff {
                failures.push(format!(
                    "max_channel_diff={max_diff} > {}",
                    thresholds.max_channel_diff
                ));
            }
            if rmse > thresholds.max_rmse {
                failures.push(format!("rmse={rmse:.3} > {:.3}", thresholds.max_rmse));
            }
            if bad_pixel_ratio > thresholds.max_bad_pixel_ratio {
                failures.push(format!(
                    "bad_pixel_ratio={bad_pixel_ratio:.5} > {:.5}",
                    thresholds.max_bad_pixel_ratio
                ));
            }
            if ssim < thresholds.min_ssim {
                failures.push(format!("ssim={ssim:.5} < {:.5}", thresholds.min_ssim));
            }
            if failures.is_empty() {
                (true, "within tolerant thresholds".to_string())
            } else {
                (false, failures.join("; "))
            }
        }
    };

    let (heatmap, side_by_side) = if emit_diff_images {
        let hm = CapturedImage {
            width: w,
            height: h,
            format: ReadbackFormat::Rgba8Srgb,
            rgba: heatmap_rgba,
        };
        let sbs_w = w * 3;
        let mut sbs = vec![0u8; (sbs_w * h * 4) as usize];
        for y in 0..h {
            let src_row = (y * w * 4) as usize;
            let row_len = (w * 4) as usize;
            let dst_row = (y * sbs_w * 4) as usize;
            sbs[dst_row..dst_row + row_len]
                .copy_from_slice(&before.rgba[src_row..src_row + row_len]);
            sbs[dst_row + row_len..dst_row + 2 * row_len]
                .copy_from_slice(&after.rgba[src_row..src_row + row_len]);
            sbs[dst_row + 2 * row_len..dst_row + 3 * row_len]
                .copy_from_slice(&hm.rgba[src_row..src_row + row_len]);
        }
        let sbs_img = CapturedImage {
            width: sbs_w,
            height: h,
            format: ReadbackFormat::Rgba8Srgb,
            rgba: sbs,
        };
        (Some(hm), Some(sbs_img))
    } else {
        (None, None)
    };

    let report = ImageCompareReport {
        passed,
        tier: thresholds.tier,
        pixel_sha256_match: sha_match,
        before_sha256: before_sha,
        after_sha256: after_sha,
        width: w,
        height: h,
        compared_pixels,
        mae,
        rmse,
        psnr,
        ssim,
        max_channel_diff: max_diff,
        diff_pixel_count,
        bad_pixel_count,
        bad_pixel_ratio,
        changed_bbox,
        reason,
    };
    (report, heatmap, side_by_side)
}

/// Windowed (8x8 non-overlapping) luminance SSIM matching standard Wang et al. constants.
fn compute_ssim(a: &[f64], b: &[f64], width: usize, height: usize) -> f64 {
    if width == 0 || height == 0 || a.len() != b.len() {
        return 0.0;
    }
    const C1: f64 = (0.01 * 255.0) * (0.01 * 255.0);
    const C2: f64 = (0.03 * 255.0) * (0.03 * 255.0);
    let win = 8usize.min(width).min(height);
    let mut ssim_sum = 0.0f64;
    let mut windows = 0usize;

    let mut y0 = 0usize;
    while y0 < height {
        let y1 = (y0 + win).min(height);
        let mut x0 = 0usize;
        while x0 < width {
            let x1 = (x0 + win).min(width);
            let mut n = 0.0f64;
            let mut mu_x = 0.0f64;
            let mut mu_y = 0.0f64;
            for y in y0..y1 {
                for x in x0..x1 {
                    let i = y * width + x;
                    mu_x += a[i];
                    mu_y += b[i];
                    n += 1.0;
                }
            }
            mu_x /= n;
            mu_y /= n;
            let mut var_x = 0.0f64;
            let mut var_y = 0.0f64;
            let mut cov_xy = 0.0f64;
            for y in y0..y1 {
                for x in x0..x1 {
                    let i = y * width + x;
                    let dx = a[i] - mu_x;
                    let dy = b[i] - mu_y;
                    var_x += dx * dx;
                    var_y += dy * dy;
                    cov_xy += dx * dy;
                }
            }
            var_x /= n;
            var_y /= n;
            cov_xy /= n;

            let num = (2.0 * mu_x * mu_y + C1) * (2.0 * cov_xy + C2);
            let den = (mu_x * mu_x + mu_y * mu_y + C1) * (var_x + var_y + C2);
            ssim_sum += if den > 0.0 { num / den } else { 1.0 };
            windows += 1;
            x0 += win;
        }
        y0 += win;
    }
    if windows == 0 {
        1.0
    } else {
        ssim_sum / windows as f64
    }
}

/// Convert a linear float channel `[0.0, 1.0]` to an 8-bit sRGB byte.
#[inline]
#[must_use]
pub fn linear_to_srgb_u8(linear: f32) -> u8 {
    let x = linear.clamp(0.0, 1.0);
    let srgb = if x <= 0.003_130_8 {
        x * 12.92
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    };
    (srgb * 255.0 + 0.5).clamp(0.0, 255.0) as u8
}

/// Convert an 8-bit sRGB byte to a linear float channel `[0.0, 1.0]`.
#[inline]
#[must_use]
pub fn srgb_to_linear_f32(srgb: u8) -> f32 {
    let x = srgb as f32 / 255.0;
    if x <= 0.040_45 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

/// Pure-Rust FIPS 180-4 SHA-256 returning lowercase 64-char hex (zero external dependencies).
#[must_use]
pub fn sha256_hex(data: &[u8]) -> String {
    let digest = sha256_bytes(data);
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// Pure-Rust FIPS 180-4 SHA-256 returning raw 32-byte digest.
#[must_use]
pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    let bit_len = (data.len() as u64) * 8;
    let mut msg = Vec::with_capacity(data.len() + 9 + 64);
    msg.extend_from_slice(data);
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    let mut w = [0u32; 64];
    for chunk in msg.chunks_exact(64) {
        for (i, word) in chunk.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes([word[0], word[1], word[2], word[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let mut a = h[0];
        let mut b = h[1];
        let mut c = h[2];
        let mut d = h[3];
        let mut e = h[4];
        let mut f = h[5];
        let mut g = h[6];
        let mut hh = h[7];

        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sha256_known_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn test_compare_images_exact_and_tolerant_with_mask() {
        let w = 16u32;
        let h = 16u32;
        let a = CapturedImage::new(
            w,
            h,
            ReadbackFormat::Rgba8Srgb,
            vec![100u8; (w * h * 4) as usize],
        )
        .unwrap();
        let (rep_eq, hm_eq, sbs_eq) =
            compare_images(&a, &a, None, &ImageCompareThresholds::exact(), false);
        assert!(rep_eq.passed);
        assert!(rep_eq.pixel_sha256_match);
        assert_eq!(rep_eq.ssim, 1.0);
        assert!(hm_eq.is_none() && sbs_eq.is_none());

        // Perturb a single pixel by +5 on red.
        let mut b_buf = a.rgba.clone();
        b_buf[0] = 105;
        let b = CapturedImage::new(w, h, ReadbackFormat::Rgba8Srgb, b_buf).unwrap();

        let (rep_exact_fail, hm, sbs) =
            compare_images(&a, &b, None, &ImageCompareThresholds::exact(), true);
        assert!(!rep_exact_fail.passed);
        assert_eq!(rep_exact_fail.max_channel_diff, 5);
        assert_eq!(rep_exact_fail.changed_bbox, Some([0, 0, 0, 0]));
        assert!(hm.is_some());
        assert_eq!(sbs.unwrap().width, w * 3);

        // Masking out pixel (0, 0) makes even exact compare pass.
        let mut mask_buf = vec![255u8; (w * h * 4) as usize];
        mask_buf[0] = 0;
        let mask = CapturedImage::new(w, h, ReadbackFormat::Rgba8Srgb, mask_buf).unwrap();
        let (rep_masked, _, _) =
            compare_images(&a, &b, Some(&mask), &ImageCompareThresholds::exact(), false);
        assert!(rep_masked.passed);

        let (rep_tol, _, _) =
            compare_images(&a, &b, None, &ImageCompareThresholds::tolerant(), false);
        assert!(rep_tol.passed);
        assert!(rep_tol.to_json().contains("\"passed\": true"));
    }

    #[test]
    fn test_readiness_and_srgb_roundtrip() {
        let r = RenderReadiness {
            shadows_ready: true,
            reflections_history_ready: false,
            prev_view_proj_ready: true,
            hiz_ready: true,
        };
        assert!(r.is_ready(true, false, true, true));
        assert!(!r.is_ready(true, true, true, true));

        for v in [0u8, 1, 32, 128, 200, 255] {
            let lin = srgb_to_linear_f32(v);
            let back = linear_to_srgb_u8(lin);
            assert!(back.abs_diff(v) <= 1, "roundtrip mismatch for {v}: {back}");
        }
    }
}
