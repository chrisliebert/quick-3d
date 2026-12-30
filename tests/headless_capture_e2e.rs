#![cfg(all(feature = "native-gpu", not(target_arch = "wasm32")))]
// Copyright(C) 2016-2026 Chris Liebert
//! Parallel headless E2E tests for Vulkan and WebGPU offscreen rendering,
//! deterministic `pixel_sha256` repeatability, `SettlePolicy`, multi-shot
//! capture, and before/after regression comparison (GH #48).
//!
//! Uses standard `#[test]` (no `winit`, no `harness = false` required).

use std::path::PathBuf;
use std::sync::{Condvar, Mutex, OnceLock};

use glam::Vec3;
use quick3d::camera::Camera;
use quick3d::capture::{
    compare_images, CaptureOptions, CapturedImage, ContentCheck, HeadlessAdapter, HeadlessConfig,
    ImageCompareThresholds, ReadbackFormat, SettlePolicy, ShotSpec,
};
use quick3d::renderer::Renderer;
use quick3d::scene::Scene;
use quick3d::shader::Shader;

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

fn load_test_scene() -> Scene {
    Scene::from_compressed_binary_file("test.bin.gz".to_string()).expect("load test.bin.gz")
}

fn test_camera(w: u32, h: u32) -> Camera {
    Camera::look_at(
        w as f32,
        h as f32,
        Vec3::new(7.2, 4.6, 11.2),
        Vec3::new(1.0, 1.2, 1.4),
    )
}

fn test_out_dir(name: &str) -> PathBuf {
    let dir = PathBuf::from("target").join("e2e_captures").join(name);
    let _ = std::fs::create_dir_all(&dir);
    dir
}

#[test]
fn vulkan_headless_deterministic_repeat_and_png_roundtrip() {
    let _permit = gpu_permit();
    let w = 320u32;
    let h = 180u32;
    let scene = load_test_scene();
    let cfg = HeadlessConfig {
        adapter: HeadlessAdapter::Auto,
        msaa_samples: 1,
        validation: false,
        readback_format: ReadbackFormat::Rgba8Srgb,
        fixed_dt: Some(1.0 / 60.0),
    };
    let renderer = match Renderer::new_headless_with_config(w, h, scene, cfg) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("skipping vulkan_headless_deterministic_repeat_and_png_roundtrip: {e:?}");
            return;
        }
    };
    let shader = Shader::default_vulkan().expect("default Vulkan shader");
    let camera = test_camera(w, h);
    let mut settle = SettlePolicy::deterministic(2, 1.0 / 60.0);
    settle.wait_for_content = Some(ContentCheck {
        min_non_clear_ratio: 0.05,
        clear_color: [0, 0, 0, 255],
        clear_tolerance: 2,
        max_interframe_mean_diff: None,
        max_frames: 8,
    });
    let opts = CaptureOptions {
        settle,
        readback_format: ReadbackFormat::Rgba8Srgb,
    };

    let (img1, stats1, frames1) = renderer
        .capture_frame(&shader, &camera, &opts)
        .expect("capture 1");
    let (img2, _stats2, _frames2) = renderer
        .capture_frame(&shader, &camera, &opts)
        .expect("capture 2");

    assert!(frames1 >= 2);
    assert!(stats1.visible_objects > 0);
    assert!(img1.non_uniform_ratio(2) > 0.05, "capture must not be blank");

    let (rep, _, _) =
        compare_images(&img1, &img2, None, &ImageCompareThresholds::exact(), false);
    assert!(
        rep.passed && rep.pixel_sha256_match,
        "repeated deterministic captures diverged: {}",
        rep.reason
    );

    let out_png = test_out_dir("vulkan_determinism").join("test_scene.png");
    img1.save_png(&out_png).expect("save png");
    let reloaded = CapturedImage::from_png_file(&out_png).expect("reload png");
    assert_eq!(img1.pixel_sha256(), reloaded.pixel_sha256());
}

#[test]
fn vulkan_headless_multi_shot_and_feature_toggle_diff() {
    let _permit = gpu_permit();
    let w = 256u32;
    let h = 144u32;
    let scene = load_test_scene();
    let renderer = match Renderer::new_headless(w, h, scene) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("skipping vulkan_headless_multi_shot_and_feature_toggle_diff: {e:?}");
            return;
        }
    };
    let shader = Shader::default_vulkan().expect("default Vulkan shader");
    let cam_a = test_camera(w, h);
    let cam_b = cam_a.clone().move_right(3.0).aim(-0.25, 0.05);

    let dir = test_out_dir("vulkan_multishot");
    let shots = vec![
        ShotSpec {
            name: "a".to_string(),
            output_path: dir.join("a.png"),
            camera: cam_a,
            options: CaptureOptions {
                settle: SettlePolicy::deterministic(2, 1.0 / 60.0),
                readback_format: ReadbackFormat::Rgba8Srgb,
            },
        },
        ShotSpec {
            name: "b".to_string(),
            output_path: dir.join("b.png"),
            camera: cam_b,
            options: CaptureOptions {
                settle: SettlePolicy::deterministic(2, 1.0 / 60.0),
                readback_format: ReadbackFormat::Rgba8Srgb,
            },
        },
    ];
    let results = renderer.capture_shots(&shader, &shots).expect("capture_shots");
    assert_eq!(results.len(), 2);
    assert_ne!(
        results[0].pixel_sha256, results[1].pixel_sha256,
        "distinct camera poses must produce different pixel hashes"
    );
    assert!(results[0].output_path.is_file());
    assert!(results[1].output_path.is_file());
}

#[cfg(feature = "webgpu")]
#[test]
fn webgpu_headless_capture_and_determinism() {
    let _permit = gpu_permit();
    let w = 256u32;
    let h = 144u32;
    let scene = load_test_scene();
    let cfg = HeadlessConfig {
        adapter: if cfg!(target_os = "macos") {
            HeadlessAdapter::Auto
        } else {
            HeadlessAdapter::Software
        },
        msaa_samples: 1,
        validation: false,
        readback_format: ReadbackFormat::Rgba8Srgb,
        fixed_dt: Some(1.0 / 60.0),
    };
    let renderer = match pollster::block_on(Renderer::new_webgpu_headless_with_config(
        w, h, scene, cfg,
    )) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("skipping webgpu_headless_capture_and_determinism: {e:?}");
            return;
        }
    };
    assert_eq!(renderer.backend_name(), "webgpu");
    let shader = Shader::default_vulkan().expect("default shader");
    let camera = test_camera(w, h);
    let opts = CaptureOptions {
        settle: SettlePolicy::deterministic(2, 1.0 / 60.0),
        readback_format: ReadbackFormat::Rgba8Srgb,
    };

    let (img1, stats1, _) = renderer
        .capture_frame(&shader, &camera, &opts)
        .expect("webgpu capture 1");
    let (img2, _, _) = renderer
        .capture_frame(&shader, &camera, &opts)
        .expect("webgpu capture 2");

    assert!(stats1.visible_objects > 0);
    assert!(img1.non_uniform_ratio(2) > 0.01);
    let (rep, _, _) =
        compare_images(&img1, &img2, None, &ImageCompareThresholds::exact(), false);
    assert!(
        rep.passed && rep.pixel_sha256_match,
        "WebGPU repeated captures diverged: {}",
        rep.reason
    );

    let out_png = test_out_dir("webgpu_determinism").join("test_scene.png");
    img1.save_png(&out_png).expect("save webgpu png");
    assert!(out_png.is_file());
}

#[cfg(feature = "webgpu")]
#[test]
fn vulkan_vs_webgpu_parity() {
    let _permit = gpu_permit();
    let w = 320u32;
    let h = 180u32;
    let shader = Shader::default_vulkan().expect("default shader");
    let camera = test_camera(w, h);
    let opts = CaptureOptions {
        settle: SettlePolicy::deterministic(2, 1.0 / 60.0),
        readback_format: ReadbackFormat::Rgba8Srgb,
    };

    let vk = match Renderer::new_headless_with_config(
        w,
        h,
        load_test_scene(),
        HeadlessConfig {
            adapter: HeadlessAdapter::Auto,
            msaa_samples: 1,
            validation: false,
            readback_format: ReadbackFormat::Rgba8Srgb,
            fixed_dt: Some(1.0 / 60.0),
        },
    ) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("skipping vulkan_vs_webgpu_parity (vulkan): {e:?}");
            return;
        }
    };
    let (vk_img, _, _) = vk
        .capture_frame(&shader, &camera, &opts)
        .expect("vulkan parity capture");
    drop(vk);

    let wg = match pollster::block_on(Renderer::new_webgpu_headless_with_config(
        w,
        h,
        load_test_scene(),
        HeadlessConfig {
            adapter: if cfg!(target_os = "macos") {
                HeadlessAdapter::Auto
            } else {
                HeadlessAdapter::Software
            },
            msaa_samples: 1,
            validation: false,
            readback_format: ReadbackFormat::Rgba8Srgb,
            fixed_dt: Some(1.0 / 60.0),
        },
    )) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("skipping vulkan_vs_webgpu_parity (webgpu): {e:?}");
            return;
        }
    };
    let (wg_img, _, _) = wg
        .capture_frame(&shader, &camera, &opts)
        .expect("webgpu parity capture");
    drop(wg);

    // Tolerant cross-backend/cross-driver profile catches shadow/projection/lighting
    // bugs (e.g. flipped shadow UVs: ssim=0.896, rmse=19.7, bad_ratio=0.256) while
    // tolerating single-pixel silhouette differences between GPU and CPU rasterizers.
    let thresholds = ImageCompareThresholds {
        tier: quick3d::capture::ImageCompareTier::Tolerant,
        max_channel_diff: 64,
        max_rmse: 3.0,
        bad_pixel_threshold: 4,
        max_bad_pixel_ratio: 0.06,
        min_ssim: 0.985,
    };
    let (report, heatmap, sbs) = compare_images(&vk_img, &wg_img, None, &thresholds, !false);
    if !report.passed {
        let dir = PathBuf::from("target")
            .join("e2e_diffs")
            .join("vulkan_vs_webgpu_parity");
        let _ = std::fs::create_dir_all(&dir);
        let _ = vk_img.save_png(dir.join("vulkan.png"));
        let _ = wg_img.save_png(dir.join("webgpu.png"));
        if let Some(hm) = heatmap {
            let _ = hm.save_png(dir.join("diff_heatmap.png"));
        }
        if let Some(s) = sbs {
            let _ = s.save_png(dir.join("side_by_side.png"));
        }
        let _ = std::fs::write(dir.join("compare_report.json"), report.to_json());
    }
    assert!(
        report.passed,
        "Vulkan vs WebGPU parity failed (ssim={:.5}, rmse={:.3}, max_diff={}, bad_ratio={:.5}): {}",
        report.ssim, report.rmse, report.max_channel_diff, report.bad_pixel_ratio, report.reason
    );
}

#[test]
fn vulkan_msaa_overlay_preserves_post_processing() {
    let _permit = gpu_permit();
    let w = 320u32;
    let h = 180u32;
    let shader = Shader::default_vulkan().expect("default vulkan shader");
    let camera = test_camera(w, h);
    let opts = CaptureOptions::default();

    let render_case = |msaa_samples: u32, with_overlay: bool, exposure: f32| {
        let cfg = HeadlessConfig {
            adapter: HeadlessAdapter::Auto,
            msaa_samples,
            validation: false,
            readback_format: ReadbackFormat::Rgba8Srgb,
            fixed_dt: Some(1.0 / 60.0),
        };
        let renderer = match Renderer::new_headless_with_config(w, h, load_test_scene(), cfg) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("skipping vulkan_msaa_overlay_preserves_post_processing: {e:?}");
                return None;
            }
        };
        renderer.set_tonemap_mode(quick3d::renderer::TonemapMode::Aces);
        renderer.set_exposure(exposure);
        if with_overlay {
            let mut batch = quick3d::renderer::OverlayBatch::new();
            batch.add_grid(6, 1.0, [0.35, 0.38, 0.44, 0.6]);
            renderer.set_overlay_batch(batch);
        }
        let (img, _, _) = renderer
            .capture_frame(&shader, &camera, &opts)
            .expect("msaa overlay capture");
        Some(img.rgba)
    };

    let diff_stats = |a: &[u8], b: &[u8]| -> (u8, f64) {
        let mut max_d = 0u8;
        let mut sum = 0u64;
        for (pa, pb) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
            let d = pa[0]
                .abs_diff(pb[0])
                .max(pa[1].abs_diff(pb[1]))
                .max(pa[2].abs_diff(pb[2]));
            max_d = max_d.max(d);
            sum += d as u64;
        }
        (max_d, sum as f64 / (a.len() / 4).max(1) as f64)
    };

    let (Some(no_ov_1), Some(no_ov_25)) = (
        render_case(4, false, 1.0),
        render_case(4, false, 2.5),
    ) else {
        return;
    };
    let (Some(ov4_1), Some(ov4_25)) = (
        render_case(4, true, 1.0),
        render_case(4, true, 2.5),
    ) else {
        return;
    };
    let (Some(ov1_1), Some(ov1_25)) = (
        render_case(1, true, 1.0),
        render_case(1, true, 2.5),
    ) else {
        return;
    };

    let (max_no_ov, mean_no_ov) = diff_stats(&no_ov_1, &no_ov_25);
    let (max_ov4, mean_ov4) = diff_stats(&ov4_1, &ov4_25);
    let (max_ov1, mean_ov1) = diff_stats(&ov1_1, &ov1_25);

    assert!(
        max_no_ov > 20 && mean_no_ov > 5.0,
        "baseline MSAA=4 without overlay should react to exposure (max={max_no_ov}, mean={mean_no_ov:.3})"
    );
    assert!(
        max_ov4 > 20 && mean_ov4 > 5.0,
        "MSAA=4 with overlay wiped post-processing exposure delta (max={max_ov4}, mean={mean_ov4:.3}); baseline=(max={max_no_ov}, mean={mean_no_ov:.3}), msaa1=(max={max_ov1}, mean={mean_ov1:.3})"
    );
    assert!(
        max_ov1 > 20 && mean_ov1 > 5.0,
        "MSAA=1 with overlay should react to exposure (max={max_ov1}, mean={mean_ov1:.3})"
    );
}

#[test]
fn vulkan_selection_wireframe_no_zfight() {
    use std::cell::RefCell;
    use glam::Mat4;
    use quick3d::common::{Material, Mesh, Vertex8f32};

    let _permit = gpu_permit();
    let unit_cube = || {
        let p = [
            [-0.5, -0.5, 0.5],
            [0.5, -0.5, 0.5],
            [0.5, 0.5, 0.5],
            [-0.5, 0.5, 0.5],
            [-0.5, -0.5, -0.5],
            [0.5, -0.5, -0.5],
            [0.5, 0.5, -0.5],
            [-0.5, 0.5, -0.5],
        ];
        let faces = [
            ([0, 1, 2, 3], [0.0, 0.0, 1.0]),
            ([5, 4, 7, 6], [0.0, 0.0, -1.0]),
            ([1, 5, 6, 2], [1.0, 0.0, 0.0]),
            ([4, 0, 3, 7], [-1.0, 0.0, 0.0]),
            ([3, 2, 6, 7], [0.0, 1.0, 0.0]),
            ([4, 5, 1, 0], [0.0, -1.0, 0.0]),
        ];
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        for (idx, normal) in faces {
            let base = vertices.len() as u32;
            for &vi in &idx {
                vertices.push(Vertex8f32 {
                    position: p[vi],
                    normal,
                    texcoord: [0.0, 0.0],
                });
            }
            indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
        Mesh {
            name: "Cube".to_owned(),
            vertices,
            indices,
            lods: Vec::new(),
            material_index: 0,
            radius: 1.0,
            center: [0.0; 3],
            matrix: RefCell::new(Mat4::IDENTITY),
        }
    };

    let mut counts = [0usize; 2];
    for (slot, msaa_samples) in [4u32, 1u32].into_iter().enumerate() {
        let scene = Scene {
            materials: vec![Material::new("Slate", [0.55, 0.60, 0.68], "")],
            meshes: vec![unit_cube()],
            images: Vec::new(),
        };
        let cfg = HeadlessConfig {
            adapter: HeadlessAdapter::Auto,
            msaa_samples,
            validation: false,
            readback_format: ReadbackFormat::Rgba8Srgb,
            fixed_dt: Some(1.0 / 60.0),
        };
        let renderer = match Renderer::new_headless_with_config(320, 240, scene, cfg) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("skipping vulkan_selection_wireframe_no_zfight: {e:?}");
                return;
            }
        };
        renderer.set_selected_meshes(&renderer.mesh_ids());
        let shader = Shader::default_vulkan().expect("shader");
        let cam = Camera::look_at(320.0, 240.0, Vec3::new(2.2, 1.8, 3.0), Vec3::ZERO);
        let (img, _, _) = renderer
            .capture_frame(&shader, &cam, &CaptureOptions::default())
            .expect("wireframe capture");
        let wire_px = img
            .rgba
            .chunks_exact(4)
            .filter(|px| px[0] > 200 && px[1] > 140 && px[2] < 130)
            .count();
        counts[slot] = wire_px;
        let out_png = test_out_dir("gh52_wireframe").join(format!("msaa_{msaa_samples}.png"));
        let _ = img.save_png(&out_png);
    }

    // Previously z-fighting dropped front edges/diagonals to ~450 (msaa=4) / ~488 (msaa=1).
    assert!(
        counts[0] >= 700 && counts[1] >= 700,
        "selection wireframe still z-fighting (msaa=4: {}, msaa=1: {})",
        counts[0],
        counts[1]
    );
    assert!(
        counts[0].abs_diff(counts[1]) <= 60,
        "msaa=4 ({}) and msaa=1 ({}) wireframe coverage diverged",
        counts[0],
        counts[1]
    );
}

#[test]
fn vulkan_ssr_metallic_slab_no_self_hit() {
    let _permit = gpu_permit();
    use glam::Mat4;
    use quick3d::common::{Material, Mesh, Vertex8f32};
    use quick3d::scene::Scene;
    use std::cell::RefCell;

    let (w, h) = (480u32, 300u32);
    let (hx, hy, hz) = (2.0f32, 0.2f32, 1.0f32);
    let p = [
        [-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz],
        [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
    ];
    let faces = [
        ([0, 1, 2, 3], [0.0, 0.0, 1.0]),
        ([5, 4, 7, 6], [0.0, 0.0, -1.0]),
        ([1, 5, 6, 2], [1.0, 0.0, 0.0]),
        ([4, 0, 3, 7], [-1.0, 0.0, 0.0]),
        ([3, 2, 6, 7], [0.0, 1.0, 0.0]),
        ([4, 5, 1, 0], [0.0, -1.0, 0.0]),
    ];
    let mut vertices = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);
    for (idx, normal) in faces {
        let base = vertices.len() as u32;
        for &vi in &idx {
            vertices.push(Vertex8f32 {
                position: p[vi],
                normal,
                texcoord: [0.0, 0.0],
            });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    let mut mat = Material::new("BrushedSteel", [0.263, 0.420, 0.692], "");
    mat.metallic_factor = 0.90;
    mat.roughness_factor = 0.25;
    mat.opacity = 1.0;

    let scene = Scene {
        materials: vec![mat],
        meshes: vec![Mesh {
            name: "Slab".to_owned(),
            vertices,
            indices,
            lods: Vec::new(),
            material_index: 0,
            radius: Vec3::new(hx, hy, hz).length(),
            center: [0.0, 0.0, 0.0],
            matrix: RefCell::new(Mat4::IDENTITY),
        }],
        images: Vec::new(),
    };

    let cfg = HeadlessConfig {
        adapter: HeadlessAdapter::Auto,
        msaa_samples: 4,
        validation: false,
        readback_format: ReadbackFormat::Rgba8Srgb,
        fixed_dt: Some(1.0 / 60.0),
    };
    let renderer = match Renderer::new_headless_with_config(w, h, scene, cfg) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("skipping vulkan_ssr_metallic_slab_no_self_hit: {e:?}");
            return;
        }
    };
    renderer.set_skybox_enabled(true);
    renderer.set_shadows_enabled(true);
    renderer.set_reflections_enabled(true);

    let shader = Shader::default_vulkan().expect("shader");
    let cam = Camera::look_at(w as f32, h as f32, Vec3::new(3.2, 2.2, 4.0), Vec3::ZERO);
    let opts = CaptureOptions::default();

    // Frame 1 has empty SSR history (no possible self-hit); frame 4 has populated history.
    let (frame1, _, _) = renderer.capture_frame(&shader, &cam, &opts).expect("frame1");
    let mut frame4 = frame1.clone();
    for _ in 0..3 {
        let (img, _, _) = renderer.capture_frame(&shader, &cam, &opts).expect("frameN");
        frame4 = img;
    }

    let mut max_diff = 0u8;
    let mut sum_diff = 0u64;
    let mut diff_px = 0usize;
    for (a, b) in frame1.rgba.chunks_exact(4).zip(frame4.rgba.chunks_exact(4)) {
        let d = a[0]
            .abs_diff(b[0])
            .max(a[1].abs_diff(b[1]))
            .max(a[2].abs_diff(b[2]));
        if d > 0 {
            diff_px += 1;
            max_diff = max_diff.max(d);
            sum_diff += d as u64;
        }
    }
    let mean_diff = sum_diff as f64 / (w * h) as f64;
    assert!(
        max_diff <= 2 && mean_diff < 0.05,
        "SSR self-intersected opaque metallic slab (frame1 vs frame4: max_diff={max_diff}, mean_diff={mean_diff:.4}, diff_px={diff_px})"
    );
}
