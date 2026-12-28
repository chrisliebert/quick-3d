#![cfg(all(feature = "native-gpu", not(target_arch = "wasm32")))]
// Copyright(C) 2016-2026 Chris Liebert
//! Headless E2E regression suite for the Feature Gallery (GH #48).
//!
//! Runs EXCLUSIVELY against the committed, unlicensed procedural scene
//! (`test.bin.gz` -> `docs/screenshots/gallery/procedural/<id>.png`) so CI is
//! 100% self-contained, fast, and free of external asset dependencies.
//!
//! Each documented feature has its own dedicated `#[test]` that verifies:
//!   1. Non-blank rendered output (`non_uniform_ratio`)
//!   2. Deterministic repeat capture (`pixel_sha256_match`) — skipped only for
//!      GPU-atomic `particles` (`shaders/particle_update.comp`)
//!   3. Behavioral delta against a contrasting toggle state (when applicable)
//!   4. Golden-image regression comparison against
//!      `docs/screenshots/gallery/procedural/<id>.png` (writes heatmap,
//!      side-by-side, and JSON report under `target/e2e_diffs/gallery/procedural/<id>/`
//!      on failure).
//!
//! Set `Q3D_GALLERY_EXACT=1` to enforce bit-exact SHA-256 matching against the
//! committed golden PNGs (default uses the tolerant cross-driver profile).

#[path = "../examples/common/gallery.rs"]
mod gallery;

use std::path::PathBuf;
use std::sync::{Condvar, Mutex, OnceLock};

use quick3d::camera::Camera;
use quick3d::capture::{
    compare_images, CaptureOptions, CapturedImage, HeadlessAdapter, HeadlessConfig,
    ImageCompareThresholds, ReadbackFormat, SettlePolicy,
};
use quick3d::common::BoundingSphere;
use quick3d::renderer::Renderer;
use quick3d::shader::Shader;

use gallery::{GalleryFeature, DEFAULT_FIXED_DT, PROCEDURAL_PROFILE};

struct GpuSemaphore {
    state: Mutex<usize>,
    cvar: Condvar,
}

impl GpuSemaphore {
    fn acquire(&self) -> GpuPermit<'_> {
        let mut avail = self.state.lock().unwrap();
        while *avail == 0 {
            avail = self.cvar.wait(avail).unwrap();
        }
        *avail -= 1;
        GpuPermit(self)
    }
}

struct GpuPermit<'a>(&'a GpuSemaphore);
impl Drop for GpuPermit<'_> {
    fn drop(&mut self) {
        let mut avail = self.0.state.lock().unwrap();
        *avail += 1;
        self.0.cvar.notify_one();
    }
}

fn gpu_permit() -> GpuPermit<'static> {
    static SEM: OnceLock<GpuSemaphore> = OnceLock::new();
    let sem = SEM.get_or_init(|| {
        let jobs = std::env::var("Q3D_E2E_JOBS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or(1);
        GpuSemaphore {
            state: Mutex::new(jobs),
            cvar: Condvar::new(),
        }
    });
    sem.acquire()
}

fn golden_thresholds() -> ImageCompareThresholds {
    if matches!(
        std::env::var("Q3D_GALLERY_EXACT").as_deref(),
        Ok("1") | Ok("true") | Ok("TRUE")
    ) {
        ImageCompareThresholds::exact()
    } else {
        // Cross-driver / GPU-vs-CPU-rasterizer profile (e.g. RTX goldens vs Mesa Lavapipe CI):
        // keeps tight structural/error bounds while tolerating 1-2 silhouette edge pixels.
        // Observed Lavapipe vs RTX 3090 Ti across all 25 shots: min ssim=0.99897, max rmse=0.427,
        // max bad_ratio=0.00047, max single-pixel edge diff=107.
        ImageCompareThresholds {
            tier: quick3d::capture::ImageCompareTier::Tolerant,
            max_channel_diff: 128,
            max_rmse: 2.0,
            bad_pixel_threshold: 4,
            max_bad_pixel_ratio: 0.01,
            min_ssim: 0.995,
        }
    }
}

fn capture_once(
    feature: &GalleryFeature,
    apply: fn(&Renderer, &Shader, &Camera),
    prev_camera: Option<fn(u32, u32, BoundingSphere, bool) -> Camera>,
) -> Option<(CapturedImage, bool)> {
    let profile = &PROCEDURAL_PROFILE;
    let mut scene = gallery::try_load_scene(profile.scene_path)
        .unwrap_or_else(|e| panic!("failed to load '{}': {e}", profile.scene_path))
        .unwrap_or_else(|| panic!("committed procedural scene '{}' missing", profile.scene_path));
    if let Some(prep) = feature.prepare_scene {
        prep(&mut scene);
    }

    let cfg = HeadlessConfig {
        adapter: HeadlessAdapter::Auto,
        msaa_samples: feature.msaa_samples,
        validation: false,
        readback_format: ReadbackFormat::Rgba8Srgb,
        fixed_dt: Some(DEFAULT_FIXED_DT),
    };
    let renderer = match Renderer::new_headless_with_config(
        profile.width,
        profile.height,
        scene,
        cfg,
    ) {
        Ok(r) => r,
        Err(e) => {
            eprintln!(
                "skipping gallery '{}' (no headless Vulkan device): {e:?}",
                feature.id
            );
            return None;
        }
    };
    if feature.requires_rt && !renderer.is_ray_tracing_supported() {
        eprintln!(
            "skipping gallery '{}' (hardware ray tracing unsupported on '{}')",
            feature.id,
            renderer.adapter_name()
        );
        return None;
    }

    let shader = Shader::default_vulkan().expect("default Vulkan shader");
    let bounds = renderer.scene_bounds();
    let camera = (feature.camera)(profile.width, profile.height, bounds, profile.is_procedural);
    apply(&renderer, &shader, &camera);

    let (img, stats) = if let Some(prev_fn) = prev_camera {
        let prev_cam = prev_fn(profile.width, profile.height, bounds, profile.is_procedural);
        let warmup_opts = CaptureOptions {
            settle: SettlePolicy::deterministic(feature.warmup_frames.max(2), DEFAULT_FIXED_DT),
            readback_format: ReadbackFormat::Rgba8Srgb,
        };
        let _ = renderer
            .capture_frame(&shader, &prev_cam, &warmup_opts)
            .expect("prev_camera warmup failed");
        let final_opts = CaptureOptions {
            settle: SettlePolicy {
                warmup_frames: 1,
                wait_for_history: false,
                wait_for_content: None,
                readback_only_on_last: true,
                reset_temporal_state: false,
                fixed_dt: Some(DEFAULT_FIXED_DT),
                max_history_frames: 1,
            },
            readback_format: ReadbackFormat::Rgba8Srgb,
        };
        let (img, stats, _) = renderer
            .capture_frame(&shader, &camera, &final_opts)
            .expect("final motion-blur capture failed");
        (img, stats)
    } else {
        let opts = CaptureOptions {
            settle: SettlePolicy::deterministic(feature.warmup_frames, DEFAULT_FIXED_DT),
            readback_format: ReadbackFormat::Rgba8Srgb,
        };
        let (img, stats, _) = renderer
            .capture_frame(&shader, &camera, &opts)
            .expect("capture_frame failed");
        (img, stats)
    };
    assert!(stats.visible_objects > 0, "scene rendered 0 visible objects");
    Some((img, stats.ray_tracing_active))
}

fn run_gallery_test(feature_id: &str) {
    let _permit = gpu_permit();
    let feature = gallery::find_feature(feature_id)
        .unwrap_or_else(|| panic!("unknown gallery feature '{feature_id}'"));

    let Some((img1, rt_active)) = capture_once(feature, feature.apply, feature.prev_camera) else {
        return;
    };
    if feature.requires_rt {
        assert!(
            rt_active,
            "gallery '{feature_id}' requires ray tracing but stats.ray_tracing_active was false"
        );
    }

    // 1. Non-blank check
    assert!(
        img1.non_uniform_ratio(2) > 0.05,
        "gallery '{feature_id}' rendered a blank/uniform frame"
    );

    // 2. Determinism check (fresh render must reproduce bit-identical SHA-256;
    //    GPU-atomic particle spawns use tolerant similarity against golden).
    if feature.deterministic {
        let Some((img2, _)) = capture_once(feature, feature.apply, feature.prev_camera) else {
            return;
        };
        let (det_rep, _, _) =
            compare_images(&img1, &img2, None, &ImageCompareThresholds::exact(), false);
        assert!(
            det_rep.passed && det_rep.pixel_sha256_match,
            "gallery '{feature_id}' repeat capture was non-deterministic: {}",
            det_rep.reason
        );
    }

    // 3. Behavioral delta check against contrasting state
    if let Some(contrast) = feature.apply_contrast {
        if feature.min_max_delta > 0 || feature.min_mean_delta > 0.0 {
            if let Some((other, _)) = capture_once(feature, contrast, feature.prev_camera) {
                let (max_d, mean_d) = gallery::rgb_diff_stats(&img1.rgba, &other.rgba);
                let label = feature.delta_label.unwrap_or("contrast");
                assert!(
                    max_d >= feature.min_max_delta && mean_d >= feature.min_mean_delta,
                    "gallery '{feature_id}' did not produce expected delta vs '{label}' \
                     (max={max_d} < {}, mean={mean_d:.3} < {:.3})",
                    feature.min_max_delta,
                    feature.min_mean_delta
                );
            }
        }
    }

    // 4. Golden-image regression check against committed procedural PNG
    let golden_path =
        PathBuf::from(PROCEDURAL_PROFILE.golden_dir).join(format!("{feature_id}.png"));
    let golden = CapturedImage::from_png_file(&golden_path).unwrap_or_else(|e| {
        panic!(
            "missing golden image {} (run `cargo run --example feature_gallery -- bless --profile procedural --feature {feature_id}`): {e:?}",
            golden_path.display()
        )
    });
    let thresholds = if feature.deterministic {
        golden_thresholds()
    } else {
        ImageCompareThresholds {
            tier: quick3d::capture::ImageCompareTier::Tolerant,
            max_channel_diff: 200,
            max_rmse: 15.0,
            bad_pixel_threshold: 16,
            max_bad_pixel_ratio: 0.25,
            min_ssim: 0.90,
        }
    };
    let (rep, heatmap, sbs) = compare_images(&golden, &img1, None, &thresholds, true);
    if !rep.passed {
        let diff_dir = PathBuf::from("target")
            .join("e2e_diffs")
            .join("gallery")
            .join("procedural")
            .join(feature_id);
        let _ = std::fs::create_dir_all(&diff_dir);
        let _ = golden.save_png(diff_dir.join("before.png"));
        let _ = img1.save_png(diff_dir.join("after.png"));
        if let Some(hm) = heatmap {
            let _ = hm.save_png(diff_dir.join("diff_heatmap.png"));
        }
        if let Some(s) = sbs {
            let _ = s.save_png(diff_dir.join("side_by_side.png"));
        }
        let _ = std::fs::write(diff_dir.join("compare_report.json"), rep.to_json());
    }
    assert!(
        rep.passed,
        "gallery '{feature_id}' regressed vs {} (ssim={:.5}, rmse={:.3}, max_diff={}, bad_ratio={:.5}): {}",
        golden_path.display(),
        rep.ssim,
        rep.rmse,
        rep.max_channel_diff,
        rep.bad_pixel_ratio,
        rep.reason
    );
}

#[test] fn gallery_baseline() { run_gallery_test("baseline"); }
#[test] fn gallery_camera_ortho() { run_gallery_test("camera_ortho"); }
#[test] fn gallery_skybox_off() { run_gallery_test("skybox_off"); }
#[test] fn gallery_shadows() { run_gallery_test("shadows"); }
#[test] fn gallery_multi_directional() { run_gallery_test("multi_directional"); }
#[test] fn gallery_local_lights() { run_gallery_test("local_lights"); }
#[test] fn gallery_area_lights() { run_gallery_test("area_lights"); }
#[test] fn gallery_local_shadows() { run_gallery_test("local_shadows"); }
#[test] fn gallery_gi_probes() { run_gallery_test("gi_probes"); }
#[test] fn gallery_reflections_ssr() { run_gallery_test("reflections_ssr"); }
#[test] fn gallery_ray_tracing() { run_gallery_test("ray_tracing"); }
#[test] fn gallery_reflection_probe() { run_gallery_test("reflection_probe"); }
#[test] fn gallery_oit() { run_gallery_test("oit"); }
#[test] fn gallery_tonemap_exposure() { run_gallery_test("tonemap_exposure"); }
#[test] fn gallery_tonemap_agx() { run_gallery_test("tonemap_agx"); }
#[test] fn gallery_tonemap_reinhard() { run_gallery_test("tonemap_reinhard"); }
#[test] fn gallery_fog() { run_gallery_test("fog"); }
#[test] fn gallery_bloom_ssao() { run_gallery_test("bloom_ssao"); }
#[test] fn gallery_dof() { run_gallery_test("dof"); }
#[test] fn gallery_motion_blur() { run_gallery_test("motion_blur"); }
#[test] fn gallery_color_grading_lut() { run_gallery_test("color_grading_lut"); }
#[test] fn gallery_fxaa() { run_gallery_test("fxaa"); }
#[test] fn gallery_decals() { run_gallery_test("decals"); }
#[test] fn gallery_particles() { run_gallery_test("particles"); }
#[test] fn gallery_overlay_grid() { run_gallery_test("overlay_grid"); }
