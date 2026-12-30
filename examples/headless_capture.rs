// Copyright(C) 2016-2026 Chris Liebert
//! Headless offscreen image capture, deterministic before/after regression
//! comparator, and scripted `/interactive-testing` driver (GH #48).
//!
//! Zero `winit` / OS window dependency — runs concurrently on Vulkan, Metal, or WebGPU.
//!
//! Usage:
//!   headless_capture shot --scene test.bin.gz --out out.png [--backend auto|vulkan|metal|webgpu] [--adapter auto|hardware|software] [--width 640] [--height 360] [--msaa 1] [--validation] [--warmup 2] [--fixed-dt 0.0166667] [--meta out.meta.json]
//!   headless_capture compare <before.png> <after.png> [--tier exact|tolerant] [--max-diff N] [--mask mask.png] [--diff-dir target/e2e_diffs/case]
//!   headless_capture parity --scene test.bin.gz [--diff-dir target/e2e_diffs/parity] [--width 640] [--height 360] [--warmup 2] [--fixed-dt 0.0166667] [--adapter auto|hardware|software] [--webgpu-adapter auto|hardware|software]
//!   headless_capture script --scene test.bin.gz --out-dir target/headless_script [--backend auto|vulkan|metal|webgpu] [--width 640] [--height 360]

use std::env;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

use glam::Vec3;
use quick3d::camera::Camera;
use quick3d::capture::{
    compare_images, CaptureMetadata, CaptureOptions, CapturedImage, ContentCheck, HeadlessAdapter,
    HeadlessConfig, ImageCompareThresholds, ImageCompareTier, ReadbackFormat, SettlePolicy,
};
use quick3d::renderer::{FogConfig, Renderer, TonemapMode};
use quick3d::scene::Scene;
use quick3d::shader::Shader;

fn load_scene(path: &str) -> Scene {
    if path.ends_with(".obj") {
        Scene::from_obj_file(path).unwrap_or_else(|e| panic!("failed to load {path}: {e:?}"))
    } else if path.ends_with(".bin.gz") {
        Scene::from_compressed_binary_file(path.to_string())
            .unwrap_or_else(|e| panic!("failed to load {path}: {e:?}"))
    } else if path.ends_with(".bin") {
        Scene::from_binary_file(path.to_string())
            .unwrap_or_else(|e| panic!("failed to load {path}: {e:?}"))
    } else {
        panic!("unsupported scene extension for {path} (expected .obj, .bin, or .bin.gz)");
    }
}

fn default_camera(renderer: &Renderer, width: u32, height: u32) -> Camera {
    let torus = renderer.get_mesh("Torus");
    let bounds = renderer.scene_bounds();
    if torus.is_ok() {
        Camera::look_at(
            width as f32,
            height as f32,
            Vec3::new(7.2, 4.6, 11.2),
            Vec3::new(1.0, 1.2, 1.4),
        )
    } else {
        let eye = bounds.center + Vec3::new(0.0, bounds.radius * 0.16, bounds.radius * 1.05);
        let target = bounds.center + Vec3::new(0.0, -bounds.radius * 0.03, 0.0);
        Camera::look_at(width as f32, height as f32, eye, target)
    }
}

fn parse_adapter(s: &str) -> HeadlessAdapter {
    match s.to_ascii_lowercase().as_str() {
        "hardware" | "gpu" => HeadlessAdapter::Hardware,
        "software" | "cpu" | "lavapipe" | "swiftshader" => HeadlessAdapter::Software,
        _ => HeadlessAdapter::Auto,
    }
}

fn parse_bool(s: &str) -> bool {
    matches!(s.to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes")
}

fn create_headless_renderer(
    backend: &str,
    width: u32,
    height: u32,
    scene: Scene,
    cfg: HeadlessConfig,
) -> Renderer {
    match backend.to_ascii_lowercase().as_str() {
        "auto" => {
            Renderer::new_headless_with_config(width, height, scene, cfg)
                .expect("failed to create headless renderer")
        }
        #[cfg(not(target_os = "macos"))]
        "vulkan" => {
            Renderer::new_headless_with_config(width, height, scene, cfg)
                .expect("failed to create headless Vulkan renderer")
        }
        #[cfg(target_os = "macos")]
        "vulkan" => {
            panic!("native Vulkan headless backend is not supported on macOS; use `--backend metal` or `--backend webgpu`");
        }
        #[cfg(target_os = "macos")]
        "metal" => {
            Renderer::new_headless_with_config(width, height, scene, cfg)
                .expect("failed to create headless Metal renderer")
        }
        #[cfg(not(target_os = "macos"))]
        "metal" => {
            panic!("native Metal backend is only supported on macOS");
        }
        #[cfg(feature = "webgpu")]
        "webgpu" => {
            pollster::block_on(Renderer::new_webgpu_headless_with_config(
                width, height, scene, cfg,
            ))
            .expect("failed to create headless WebGPU renderer")
        }
        #[cfg(not(feature = "webgpu"))]
        "webgpu" => {
            panic!("WebGPU backend requires rebuilding with `--features webgpu`");
        }
        other => panic!("unsupported backend '{other}' (expected auto, vulkan, metal, or webgpu)"),
    }
}

fn apply_feature_toggle(renderer: &Renderer, key: &str, value: &str) {
    match key.to_ascii_lowercase().as_str() {
        "shadows" => renderer.set_shadows_enabled(parse_bool(value)),
        "skybox" => renderer.set_skybox_enabled(parse_bool(value)),
        "reflections" | "refl" => renderer.set_reflections_enabled(parse_bool(value)),
        "rt" | "ray_tracing" => renderer.set_ray_tracing_enabled(parse_bool(value)),
        "oit" => renderer.set_oit_enabled(parse_bool(value)),
        "forward_plus" | "forward-plus" => renderer.set_forward_plus_enabled(parse_bool(value)),
        "local_shadows" | "local-shadows" => {
            renderer.set_local_light_shadows_enabled(parse_bool(value))
        }
        "local_lights" | "local-lights" => renderer.set_local_lights_enabled(parse_bool(value)),
        "fog" => {
            let mut fog = FogConfig::default();
            fog.enabled = parse_bool(value);
            renderer.set_fog_config(fog);
        }
        "exposure" => {
            if let Ok(v) = value.parse::<f32>() {
                renderer.set_exposure(v);
            }
        }
        "tonemap" => {
            let mode = match value.to_ascii_lowercase().as_str() {
                "aces" => TonemapMode::Aces,
                "agx" => TonemapMode::Agx,
                "reinhard" => TonemapMode::Reinhard,
                "none" | "off" => TonemapMode::None,
                other => panic!("unknown tonemap mode '{other}'"),
            };
            renderer.set_tonemap_mode(mode);
        }
        other => eprintln!("headless_capture: ignoring unknown feature '{other}'"),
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

fn cmd_shot(args: &[String]) {
    let mut scene_path = "test.bin.gz".to_string();
    let mut out_path = PathBuf::from("target/headless_capture/shot.png");
    let mut meta_path: Option<PathBuf> = None;
    let mut backend = "auto".to_string();
    let mut adapter = HeadlessAdapter::Auto;
    let mut width = 640u32;
    let mut height = 360u32;
    let mut msaa = 1u32;
    let mut validation = false;
    let mut warmup = 2u32;
    let mut fixed_dt = Some(1.0 / 60.0);
    let mut check_content = false;
    let mut toggles: Vec<(String, String)> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        let next = |idx: &mut usize| -> String {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .unwrap_or_else(|| panic!("missing value after {}", args[*idx - 1]))
        };
        match args[i].as_str() {
            "--scene" => scene_path = next(&mut i),
            "--out" => out_path = PathBuf::from(next(&mut i)),
            "--meta" => meta_path = Some(PathBuf::from(next(&mut i))),
            "--backend" => backend = next(&mut i),
            "--adapter" => adapter = parse_adapter(&next(&mut i)),
            "--width" => width = next(&mut i).parse().expect("invalid --width"),
            "--height" => height = next(&mut i).parse().expect("invalid --height"),
            "--msaa" => msaa = next(&mut i).parse().expect("invalid --msaa"),
            "--validation" => validation = true,
            "--warmup" => warmup = next(&mut i).parse().expect("invalid --warmup"),
            "--fixed-dt" => fixed_dt = Some(next(&mut i).parse().expect("invalid --fixed-dt")),
            "--check-content" => check_content = true,
            flag if flag.starts_with("--") => {
                let key = flag.trim_start_matches("--").to_string();
                let val = next(&mut i);
                toggles.push((key, val));
            }
            other => panic!("unexpected argument '{other}'"),
        }
        i += 1;
    }

    let scene = load_scene(&scene_path);
    let cfg = HeadlessConfig {
        adapter,
        msaa_samples: msaa,
        validation,
        readback_format: ReadbackFormat::Rgba8Srgb,
        fixed_dt,
    };
    let renderer = create_headless_renderer(&backend, width, height, scene, cfg);
    for (k, v) in toggles {
        apply_feature_toggle(&renderer, &k, &v);
    }

    let shader = Shader::default_vulkan().expect("default Vulkan shader");
    let camera = default_camera(&renderer, width, height);
    let mut settle = SettlePolicy::deterministic(warmup, fixed_dt.unwrap_or(1.0 / 60.0));
    if check_content {
        settle.wait_for_content = Some(ContentCheck::default());
    }
    let options = CaptureOptions {
        settle,
        readback_format: ReadbackFormat::Rgba8Srgb,
    };

    let (img, stats, frames) = renderer
        .capture_frame(&shader, &camera, &options)
        .expect("capture_frame failed");
    let sha = img.pixel_sha256();
    img.save_png(&out_path).expect("save_png failed");

    if let Some(mp) = meta_path {
        let meta = CaptureMetadata {
            pixel_sha256: sha.clone(),
            width: img.width,
            height: img.height,
            backend: renderer.backend_name().to_string(),
            adapter_name: renderer.adapter_name(),
            msaa_samples: stats.msaa_samples,
            readback_format: img.format.as_str().to_string(),
            scene_source: scene_path.clone(),
            git_sha: git_sha_short(),
        };
        meta.save_json(&mp).expect("save metadata failed");
    }

    println!(
        "SHOT out={} backend={} adapter=\"{}\" {}x{} frames={} sha256={} visible={}/{} tris={}",
        out_path.display(),
        renderer.backend_name(),
        renderer.adapter_name(),
        img.width,
        img.height,
        frames,
        sha,
        stats.visible_objects,
        stats.total_objects,
        stats.visible_triangles
    );
}

fn cmd_compare(args: &[String]) {
    if args.len() < 2 {
        panic!("usage: headless_capture compare <before.png> <after.png> [--tier exact|tolerant] [--max-diff N] [--mask path] [--diff-dir dir]");
    }
    let before_path = PathBuf::from(&args[0]);
    let after_path = PathBuf::from(&args[1]);
    let mut thresholds = ImageCompareThresholds::exact();
    let mut mask_path: Option<PathBuf> = None;
    let mut diff_dir: Option<PathBuf> = None;

    let mut i = 2;
    while i < args.len() {
        let next = |idx: &mut usize| -> String {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .unwrap_or_else(|| panic!("missing value after {}", args[*idx - 1]))
        };
        match args[i].as_str() {
            "--tier" => {
                let t = next(&mut i);
                thresholds = match t.to_ascii_lowercase().as_str() {
                    "exact" => ImageCompareThresholds::exact(),
                    "tolerant" => ImageCompareThresholds::tolerant(),
                    other => panic!("unknown tier '{other}' (expected exact or tolerant)"),
                };
            }
            "--max-diff" => {
                thresholds.max_channel_diff = next(&mut i).parse().expect("invalid --max-diff");
            }
            "--max-rmse" => {
                thresholds.max_rmse = next(&mut i).parse().expect("invalid --max-rmse");
            }
            "--min-ssim" => {
                thresholds.min_ssim = next(&mut i).parse().expect("invalid --min-ssim");
            }
            "--mask" => mask_path = Some(PathBuf::from(next(&mut i))),
            "--diff-dir" => diff_dir = Some(PathBuf::from(next(&mut i))),
            other => panic!("unexpected argument '{other}'"),
        }
        i += 1;
    }

    let before = CapturedImage::from_png_file(&before_path).expect("load before image");
    let after = CapturedImage::from_png_file(&after_path).expect("load after image");
    let mask = mask_path
        .as_ref()
        .map(|p| CapturedImage::from_png_file(p).expect("load mask image"));

    let emit_diffs = diff_dir.is_some();
    let (report, heatmap, sbs) =
        compare_images(&before, &after, mask.as_ref(), &thresholds, emit_diffs);

    if let Some(dir) = diff_dir {
        std::fs::create_dir_all(&dir).expect("create diff dir");
        before.save_png(dir.join("before.png")).expect("save before");
        after.save_png(dir.join("after.png")).expect("save after");
        if let Some(hm) = heatmap {
            hm.save_png(dir.join("diff_heatmap.png")).expect("save heatmap");
        }
        if let Some(s) = sbs {
            s.save_png(dir.join("side_by_side.png")).expect("save side_by_side");
        }
        std::fs::write(dir.join("compare_report.json"), report.to_json())
            .expect("save compare_report.json");
    }

    println!("{}", report.to_json());
    if !report.passed {
        eprintln!(
            "FAIL ({:?}): {} ({} vs {})",
            thresholds.tier,
            report.reason,
            before_path.display(),
            after_path.display()
        );
        std::process::exit(1);
    }
    let tier_label = match thresholds.tier {
        ImageCompareTier::Exact => "exact",
        ImageCompareTier::Tolerant => "tolerant",
    };
    println!("PASS ({tier_label}): {}", report.reason);
}

fn cmd_script(args: &[String]) {
    let mut scene_path = "test.bin.gz".to_string();
    let mut out_dir = PathBuf::from("target/headless_script");
    let mut backend = "auto".to_string();
    let mut adapter = HeadlessAdapter::Auto;
    let mut width = 640u32;
    let mut height = 360u32;
    let mut validation = false;
    let mut warmup = 2u32;
    let mut fixed_dt = Some(1.0 / 60.0);

    let mut i = 0;
    while i < args.len() {
        let next = |idx: &mut usize| -> String {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .unwrap_or_else(|| panic!("missing value after {}", args[*idx - 1]))
        };
        match args[i].as_str() {
            "--scene" => scene_path = next(&mut i),
            "--out-dir" => out_dir = PathBuf::from(next(&mut i)),
            "--backend" => backend = next(&mut i),
            "--adapter" => adapter = parse_adapter(&next(&mut i)),
            "--width" => width = next(&mut i).parse().expect("invalid --width"),
            "--height" => height = next(&mut i).parse().expect("invalid --height"),
            "--validation" => validation = true,
            "--warmup" => warmup = next(&mut i).parse().expect("invalid --warmup"),
            "--fixed-dt" => fixed_dt = Some(next(&mut i).parse().expect("invalid --fixed-dt")),
            other => panic!("unexpected argument '{other}'"),
        }
        i += 1;
    }

    std::fs::create_dir_all(&out_dir).expect("create out_dir");
    let scene = load_scene(&scene_path);
    let cfg = HeadlessConfig {
        adapter,
        msaa_samples: 1,
        validation,
        readback_format: ReadbackFormat::Rgba8Srgb,
        fixed_dt,
    };
    let renderer = create_headless_renderer(&backend, width, height, scene, cfg);
    let shader = Shader::default_vulkan().expect("default Vulkan shader");
    let mut camera = default_camera(&renderer, width, height);
    let torus = renderer.get_mesh("Torus").ok();

    println!(
        "READY backend={} adapter=\"{}\" {}x{} rt_supported={}",
        renderer.backend_name(),
        renderer.adapter_name(),
        width,
        height,
        renderer.is_ray_tracing_supported()
    );
    let _ = std::io::stdout().flush();

    let stdin = std::io::stdin();
    let mut shots = 0usize;
    for line in BufReader::new(stdin).lines() {
        let Ok(raw) = line else { break };
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        match parts[0].to_ascii_lowercase().as_str() {
            "quit" | "exit" => break,
            "move" if parts.len() >= 2 => {
                let d: f32 = parts[1].parse().unwrap_or(0.0);
                camera = camera.move_forward(d);
            }
            "strafe" if parts.len() >= 2 => {
                let d: f32 = parts[1].parse().unwrap_or(0.0);
                camera = camera.move_right(d);
            }
            "aim" if parts.len() >= 3 => {
                let dx: f64 = parts[1].parse().unwrap_or(0.0);
                let dy: f64 = parts[2].parse().unwrap_or(0.0);
                camera = camera.aim(dx, dy);
            }
            "torus" if parts.len() >= 3 => {
                let dx: f32 = parts[1].parse().unwrap_or(0.0);
                let dy: f32 = parts[2].parse().unwrap_or(0.0);
                if let Some(m) = torus {
                    let mut mat = *m.matrix.borrow();
                    mat.w_axis.x += dx;
                    mat.w_axis.y += dy;
                    *m.matrix.borrow_mut() = mat;
                }
            }
            "set" if parts.len() >= 3 => {
                apply_feature_toggle(&renderer, parts[1], parts[2]);
            }
            "resize" if parts.len() >= 3 => {
                width = parts[1].parse().unwrap_or(width);
                height = parts[2].parse().unwrap_or(height);
                let _ = renderer.resize(width, height);
                camera = camera.set_aspect(width as f32, height as f32);
            }
            "settle" if parts.len() >= 2 => {
                warmup = parts[1].parse().unwrap_or(warmup);
            }
            "shot" if parts.len() >= 2 => {
                let name = parts[1];
                let path = Path::new(&out_dir).join(format!("{name}.png"));
                let options = CaptureOptions {
                    settle: SettlePolicy {
                        warmup_frames: warmup.max(1),
                        wait_for_history: true,
                        wait_for_content: None,
                        readback_only_on_last: true,
                        reset_temporal_state: false,
                        fixed_dt,
                        max_history_frames: warmup.max(8),
                    },
                    readback_format: ReadbackFormat::Rgba8Srgb,
                };
                let (sha, stats, frames) = renderer
                    .capture_png(&shader, &camera, &path, &options)
                    .expect("script capture_png failed");
                shots += 1;
                println!(
                    "SHOT {name} path={} frames={frames} sha256={sha} visible={}/{} tris={}",
                    path.display(),
                    stats.visible_objects,
                    stats.total_objects,
                    stats.visible_triangles
                );
                let _ = std::io::stdout().flush();
            }
            _ => eprintln!("headless_capture script: unknown command '{line}'"),
        }
    }
    println!("DONE shots={shots}");
}

fn cmd_parity(args: &[String]) {
    let mut scene_path = "test.bin.gz".to_string();
    let primary_name = if cfg!(target_os = "macos") {
        "metal"
    } else {
        "vulkan"
    };
    let mut diff_dir = PathBuf::from(format!("target/e2e_diffs/{primary_name}_vs_webgpu"));
    let mut width = 640u32;
    let mut height = 360u32;
    let mut warmup = 2u32;
    let mut fixed_dt = Some(1.0 / 60.0);
    let mut vk_adapter = HeadlessAdapter::Auto;
    let mut wg_adapter = HeadlessAdapter::Auto;
    let mut max_diff: u8 = 64;
    let mut max_rmse: f64 = 3.0;
    let mut min_ssim: f64 = 0.985;
    let mut max_bad_ratio: f64 = 0.05;
    let mut toggles: Vec<(String, String)> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        let next = |idx: &mut usize| -> String {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .unwrap_or_else(|| panic!("missing value after {}", args[*idx - 1]))
        };
        match args[i].as_str() {
            "--scene" => scene_path = next(&mut i),
            "--diff-dir" => diff_dir = PathBuf::from(next(&mut i)),
            "--width" => width = next(&mut i).parse().expect("invalid --width"),
            "--height" => height = next(&mut i).parse().expect("invalid --height"),
            "--warmup" => warmup = next(&mut i).parse().expect("invalid --warmup"),
            "--fixed-dt" => fixed_dt = Some(next(&mut i).parse().expect("invalid --fixed-dt")),
            "--adapter" => {
                let a = parse_adapter(&next(&mut i));
                vk_adapter = a;
                wg_adapter = a;
            }
            "--vulkan-adapter" => vk_adapter = parse_adapter(&next(&mut i)),
            "--webgpu-adapter" => wg_adapter = parse_adapter(&next(&mut i)),
            "--max-diff" => max_diff = next(&mut i).parse().expect("invalid --max-diff"),
            "--max-rmse" => max_rmse = next(&mut i).parse().expect("invalid --max-rmse"),
            "--min-ssim" => min_ssim = next(&mut i).parse().expect("invalid --min-ssim"),
            "--max-bad-ratio" => {
                max_bad_ratio = next(&mut i).parse().expect("invalid --max-bad-ratio")
            }
            flag if flag.starts_with("--") => {
                let key = flag.trim_start_matches("--").to_string();
                let val = next(&mut i);
                toggles.push((key, val));
            }
            other => panic!("unexpected argument '{other}'"),
        }
        i += 1;
    }

    let shader = Shader::default_vulkan().expect("default Vulkan shader");
    let opts = CaptureOptions {
        settle: SettlePolicy::deterministic(warmup, fixed_dt.unwrap_or(1.0 / 60.0)),
        readback_format: ReadbackFormat::Rgba8Srgb,
    };

    let vk_renderer = create_headless_renderer(
        primary_name,
        width,
        height,
        load_scene(&scene_path),
        HeadlessConfig {
            adapter: vk_adapter,
            msaa_samples: 1,
            validation: false,
            readback_format: ReadbackFormat::Rgba8Srgb,
            fixed_dt,
        },
    );
    for (k, v) in &toggles {
        apply_feature_toggle(&vk_renderer, k, v);
    }
    let camera = default_camera(&vk_renderer, width, height);
    let (vk_img, _, _) = vk_renderer
        .capture_frame(&shader, &camera, &opts)
        .unwrap_or_else(|e| panic!("{primary_name} parity capture failed: {e:?}"));
    let vk_adapter_name = vk_renderer.adapter_name();
    drop(vk_renderer);

    let wg_renderer = create_headless_renderer(
        "webgpu",
        width,
        height,
        load_scene(&scene_path),
        HeadlessConfig {
            adapter: wg_adapter,
            msaa_samples: 1,
            validation: false,
            readback_format: ReadbackFormat::Rgba8Srgb,
            fixed_dt,
        },
    );
    for (k, v) in &toggles {
        apply_feature_toggle(&wg_renderer, k, v);
    }
    let (wg_img, _, _) = wg_renderer
        .capture_frame(&shader, &camera, &opts)
        .expect("WebGPU parity capture failed");
    let wg_adapter_name = wg_renderer.adapter_name();
    drop(wg_renderer);

    let thresholds = ImageCompareThresholds {
        tier: ImageCompareTier::Tolerant,
        max_channel_diff: max_diff,
        max_rmse,
        bad_pixel_threshold: 4,
        max_bad_pixel_ratio: max_bad_ratio,
        min_ssim,
    };
    let (report, heatmap, sbs) = compare_images(&vk_img, &wg_img, None, &thresholds, true);

    std::fs::create_dir_all(&diff_dir).expect("create diff_dir");
    vk_img
        .save_png(diff_dir.join(format!("{primary_name}.png")))
        .expect("save primary backend png");
    wg_img
        .save_png(diff_dir.join("webgpu.png"))
        .expect("save webgpu.png");
    if let Some(hm) = heatmap {
        hm.save_png(diff_dir.join("diff_heatmap.png"))
            .expect("save diff_heatmap.png");
    }
    if let Some(s) = sbs {
        s.save_png(diff_dir.join("side_by_side.png"))
            .expect("save side_by_side.png");
    }
    std::fs::write(diff_dir.join("compare_report.json"), report.to_json())
        .expect("save compare_report.json");

    println!(
        "PARITY scene={scene_path} {width}x{height} {primary_name}=\"{vk_adapter_name}\" webgpu=\"{wg_adapter_name}\" diff_dir={}",
        diff_dir.display()
    );
    println!("{}", report.to_json());
    if !report.passed {
        eprintln!("FAIL (parity): {}", report.reason);
        std::process::exit(1);
    }
    println!("PASS (parity): {}", report.reason);
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some(cmd) = args.first() else {
        eprintln!("usage: headless_capture <shot|compare|parity|script> [options]");
        std::process::exit(2);
    };
    match cmd.as_str() {
        "shot" => cmd_shot(&args[1..]),
        "compare" => cmd_compare(&args[1..]),
        "parity" => cmd_parity(&args[1..]),
        "script" => cmd_script(&args[1..]),
        other => {
            eprintln!("unknown subcommand '{other}' (expected shot, compare, parity, or script)");
            std::process::exit(2);
        }
    }
}
