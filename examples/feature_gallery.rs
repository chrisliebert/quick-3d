// Copyright(C) 2016-2026 Chris Liebert
//! Feature Gallery CLI — capture, verify, and bless dual-scene golden reference
//! images for every documented `quick-3d` rendering feature (GH #48).
//!
//! Profiles:
//!   - `procedural`: committed unlicensed `test.bin.gz` (`480×270`) -> `docs/screenshots/gallery/procedural/` (used by CI E2E suite)
//!   - `beach`:      optional `models/scene.obj` diorama (`640×360`) -> `docs/screenshots/gallery/beach/` (showcase only)
//!   - `all`:        both profiles
//!
//! Usage:
//!   cargo run --example feature_gallery -- list
//!   cargo run --example feature_gallery -- capture [--profile procedural|beach|all] [--feature <id>] [--backend auto|vulkan|metal|webgpu]
//!   cargo run --example feature_gallery -- bless   [--profile procedural|beach|all] [--feature <id>] [--backend auto|vulkan|metal|webgpu]
//!   cargo run --example feature_gallery -- verify  [--profile procedural|beach|all] [--feature <id>] [--tier exact|tolerant]

#[path = "common/gallery.rs"]
mod gallery;

use std::env;
use std::path::PathBuf;

use quick3d::capture::{
    compare_images, CaptureMetadata, CaptureOptions, CapturedImage, HeadlessAdapter,
    HeadlessConfig, ImageCompareThresholds, ReadbackFormat, SettlePolicy,
};
use quick3d::renderer::Renderer;
use quick3d::shader::Shader;

use gallery::{GalleryFeature, GalleryProfile, BEACH_PROFILE, DEFAULT_FIXED_DT, FEATURES, PROCEDURAL_PROFILE};

fn parse_adapter(s: &str) -> HeadlessAdapter {
    match s.to_ascii_lowercase().as_str() {
        "hardware" | "gpu" => HeadlessAdapter::Hardware,
        "software" | "cpu" | "lavapipe" | "swiftshader" => HeadlessAdapter::Software,
        _ => HeadlessAdapter::Auto,
    }
}

fn git_sha_short() -> String {
    std::process::Command::new("git")
        .args(["rev-parse", "--short", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_else(|| "unknown".to_string())
}

fn create_renderer(
    scene_path: &str,
    backend: &str,
    width: u32,
    height: u32,
    cfg: HeadlessConfig,
    skip_if_missing: bool,
    prepare_scene: Option<fn(&mut quick3d::scene::Scene)>,
) -> Option<Renderer> {
    let mut scene = match gallery::try_load_scene(scene_path) {
        Ok(Some(s)) => s,
        Ok(None) if skip_if_missing => {
            eprintln!("SKIP   profile scene '{scene_path}' not present (see docs/beach-scene.md)");
            return None;
        }
        Ok(None) => panic!("required scene '{scene_path}' not found"),
        Err(e) => panic!("failed to load {scene_path}: {e}"),
    };
    if let Some(prep) = prepare_scene {
        prep(&mut scene);
    }
    let r = match backend.to_ascii_lowercase().as_str() {
        "auto" => Renderer::new_headless_with_config(width, height, scene, cfg)
            .expect("failed to create headless renderer"),
        #[cfg(not(target_os = "macos"))]
        "vulkan" => Renderer::new_headless_with_config(width, height, scene, cfg)
            .expect("failed to create headless Vulkan renderer"),
        #[cfg(target_os = "macos")]
        "vulkan" => panic!("native Vulkan backend is not supported on macOS; use `--backend metal` or `--backend webgpu`"),
        #[cfg(target_os = "macos")]
        "metal" => Renderer::new_headless_with_config(width, height, scene, cfg)
            .expect("failed to create headless Metal renderer"),
        #[cfg(not(target_os = "macos"))]
        "metal" => panic!("native Metal backend is only supported on macOS"),
        #[cfg(feature = "webgpu")]
        "webgpu" => pollster::block_on(Renderer::new_webgpu_headless_with_config(
            width, height, scene, cfg,
        ))
        .expect("failed to create headless WebGPU renderer"),
        #[cfg(not(feature = "webgpu"))]
        "webgpu" => panic!("WebGPU backend requires `--features webgpu`"),
        other => panic!("unsupported backend '{other}' (expected auto, vulkan, metal, or webgpu)"),
    };
    Some(r)
}

fn render_feature(
    feature: &GalleryFeature,
    profile: &GalleryProfile,
    backend: &str,
    adapter: HeadlessAdapter,
    width: u32,
    height: u32,
) -> Option<(CapturedImage, String, String, u32, bool)> {
    let cfg = HeadlessConfig {
        adapter,
        msaa_samples: feature.msaa_samples,
        validation: false,
        readback_format: ReadbackFormat::Rgba8Srgb,
        fixed_dt: Some(DEFAULT_FIXED_DT),
    };
    let renderer = create_renderer(
        profile.scene_path,
        backend,
        width,
        height,
        cfg,
        profile.skip_if_missing,
        feature.prepare_scene,
    )?;
    if feature.requires_rt && !renderer.is_ray_tracing_supported() {
        eprintln!(
            "SKIP   [{}] {:<18} hardware ray tracing unsupported on adapter '{}'",
            profile.name,
            feature.id,
            renderer.adapter_name()
        );
        return None;
    }

    let shader = Shader::default_vulkan().expect("default Vulkan shader");
    let bounds = renderer.scene_bounds();
    let camera = (feature.camera)(width, height, bounds, profile.is_procedural);
    (feature.apply)(&renderer, &shader, &camera);

    let (img, stats) = if let Some(prev_fn) = feature.prev_camera {
        let prev_cam = prev_fn(width, height, bounds, profile.is_procedural);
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
            .unwrap_or_else(|e| panic!("capture_frame failed for '{}': {e:?}", feature.id));
        (img, stats)
    } else {
        let opts = CaptureOptions {
            settle: SettlePolicy::deterministic(feature.warmup_frames, DEFAULT_FIXED_DT),
            readback_format: ReadbackFormat::Rgba8Srgb,
        };
        let (img, stats, _) = renderer
            .capture_frame(&shader, &camera, &opts)
            .unwrap_or_else(|e| panic!("capture_frame failed for '{}': {e:?}", feature.id));
        (img, stats)
    };

    Some((
        img,
        renderer.backend_name().to_string(),
        renderer.adapter_name(),
        stats.msaa_samples,
        stats.ray_tracing_active,
    ))
}

fn selected_features(filter: Option<&str>) -> Vec<&'static GalleryFeature> {
    match filter {
        Some(id) => {
            let f = gallery::find_feature(id)
                .unwrap_or_else(|| panic!("unknown feature '{id}'; run `list` to see valid ids"));
            vec![f]
        }
        None => FEATURES.iter().collect(),
    }
}

fn selected_profiles(name: &str) -> Vec<&'static GalleryProfile> {
    match name.to_ascii_lowercase().as_str() {
        "procedural" | "proc" => vec![&PROCEDURAL_PROFILE],
        "beach" => vec![&BEACH_PROFILE],
        "all" => vec![&PROCEDURAL_PROFILE, &BEACH_PROFILE],
        other => panic!("unknown --profile '{other}' (expected procedural, beach, or all)"),
    }
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let cmd = args.first().map(|s| s.as_str()).unwrap_or("list");

    if cmd == "list" {
        println!(
            "{:<18} {:<18} {:<5} {:<4} {}",
            "ID", "CATEGORY", "MSAA", "RT", "TITLE"
        );
        println!("{}", "-".repeat(82));
        for f in FEATURES {
            println!(
                "{:<18} {:<18} {:<5} {:<4} {}",
                f.id,
                f.category,
                f.msaa_samples,
                if f.requires_rt { "yes" } else { "-" },
                f.title
            );
        }
        return;
    }

    let mut feature_filter: Option<String> = None;
    let mut profile_name = if cmd == "verify" {
        "procedural".to_string()
    } else {
        "all".to_string()
    };
    let mut backend = "auto".to_string();
    let mut adapter = HeadlessAdapter::Auto;
    let mut diff_dir = PathBuf::from("target/e2e_diffs/gallery");
    let mut tier = "exact".to_string();

    let mut i = 1;
    while i < args.len() {
        let next = |idx: &mut usize| -> String {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .unwrap_or_else(|| panic!("missing value after {}", args[*idx - 1]))
        };
        match args[i].as_str() {
            "--feature" => feature_filter = Some(next(&mut i)),
            "--profile" => profile_name = next(&mut i),
            "--backend" => backend = next(&mut i),
            "--adapter" => adapter = parse_adapter(&next(&mut i)),
            "--diff-dir" => diff_dir = PathBuf::from(next(&mut i)),
            "--tier" => tier = next(&mut i),
            other => panic!("unexpected argument '{other}'"),
        }
        i += 1;
    }

    let profiles = selected_profiles(&profile_name);
    let list = selected_features(feature_filter.as_deref());
    let git_sha = git_sha_short();

    match cmd {
        "capture" | "bless" => {
            for profile in profiles {
                let out_dir = if cmd == "bless" {
                    PathBuf::from(profile.golden_dir)
                } else {
                    PathBuf::from("target/gallery").join(profile.name)
                };
                if profile.skip_if_missing && !std::path::Path::new(profile.scene_path).exists() {
                    eprintln!(
                        "SKIP   [{}] scene '{}' not present (see docs/beach-scene.md)",
                        profile.name, profile.scene_path
                    );
                    continue;
                }
                std::fs::create_dir_all(&out_dir).expect("create output directory");
                for f in &list {
                    let Some((img, backend_name, adapter_name, msaa, rt_active)) =
                        render_feature(f, profile, &backend, adapter, profile.width, profile.height)
                    else {
                        continue;
                    };
                    let sha = img.pixel_sha256();
                    let png_path = out_dir.join(format!("{}.png", f.id));
                    img.save_png(&png_path).expect("save gallery png");
                    let meta_path = out_dir.join(format!("{}.meta.json", f.id));
                    let meta = CaptureMetadata {
                        pixel_sha256: sha.clone(),
                        width: img.width,
                        height: img.height,
                        backend: backend_name.clone(),
                        adapter_name: adapter_name.clone(),
                        msaa_samples: msaa,
                        readback_format: img.format.as_str().to_string(),
                        scene_source: profile.scene_path.to_string(),
                        git_sha: git_sha.clone(),
                    };
                    meta.save_json(&meta_path).expect("save gallery metadata");
                    println!(
                        "{:<6} [{:<10}] {:<18} {}x{} msaa={} rt={} sha256={} -> {}",
                        cmd.to_ascii_uppercase(),
                        profile.name,
                        f.id,
                        img.width,
                        img.height,
                        msaa,
                        if rt_active { "on" } else { "off" },
                        &sha[..16],
                        png_path.display()
                    );
                }
            }
        }
        "verify" => {
            let thresholds = match tier.to_ascii_lowercase().as_str() {
                "exact" => ImageCompareThresholds::exact(),
                "tolerant" => ImageCompareThresholds::tolerant(),
                other => panic!("unknown tier '{other}' (expected exact or tolerant)"),
            };
            let mut failed = 0usize;
            for profile in profiles {
                if profile.skip_if_missing && !std::path::Path::new(profile.scene_path).exists() {
                    eprintln!(
                        "SKIP   [{}] scene '{}' not present (see docs/beach-scene.md)",
                        profile.name, profile.scene_path
                    );
                    continue;
                }
                let golden_dir = PathBuf::from(profile.golden_dir);
                for f in &list {
                    let golden_path = golden_dir.join(format!("{}.png", f.id));
                    let golden = CapturedImage::from_png_file(&golden_path).unwrap_or_else(|e| {
                        panic!("missing golden {}: {e:?}", golden_path.display())
                    });
                    let Some((actual, _, _, _, rt_active)) =
                        render_feature(f, profile, &backend, adapter, golden.width, golden.height)
                    else {
                        continue;
                    };
                    let case_thresholds = if f.deterministic {
                        thresholds.clone()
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
                    let (report, heatmap, sbs) =
                        compare_images(&golden, &actual, None, &case_thresholds, true);
                    if report.passed {
                        println!(
                            "PASS   [{:<10}] {:<18} rt={} ssim={:.5} rmse={:.3} sha256={}",
                            profile.name,
                            f.id,
                            if rt_active { "on" } else { "off" },
                            report.ssim,
                            report.rmse,
                            &actual.pixel_sha256()[..16]
                        );
                    } else {
                        failed += 1;
                        let case_dir = diff_dir.join(profile.name).join(f.id);
                        let _ = std::fs::create_dir_all(&case_dir);
                        let _ = golden.save_png(case_dir.join("before.png"));
                        let _ = actual.save_png(case_dir.join("after.png"));
                        if let Some(hm) = heatmap {
                            let _ = hm.save_png(case_dir.join("diff_heatmap.png"));
                        }
                        if let Some(s) = sbs {
                            let _ = s.save_png(case_dir.join("side_by_side.png"));
                        }
                        let _ =
                            std::fs::write(case_dir.join("compare_report.json"), report.to_json());
                        eprintln!(
                            "FAIL   [{:<10}] {:<18} {} (diffs in {})",
                            profile.name,
                            f.id,
                            report.reason,
                            case_dir.display()
                        );
                    }
                }
            }
            if failed > 0 {
                eprintln!("{failed} feature gallery check(s) failed.");
                std::process::exit(1);
            }
        }
        other => {
            eprintln!("unknown subcommand '{other}' (expected list, capture, bless, or verify)");
            std::process::exit(2);
        }
    }
}
