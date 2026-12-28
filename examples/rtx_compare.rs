// Copyright(C) 2016-2026 Chris Liebert
//
// Interactive capture harness for the RTX ray tracing / reflections comparison
// requested for the interactive-testing session. Renders the bundled beach
// scene with the same interactive camera controls as `examples/basic.rs`
// (W/A/S/D or Arrow keys, Shift sprint, left-drag aim, Esc to quit); an
// external driver process can also toggle ray tracing / reflections / local
// shadows by sending "rt", "refl", "lshadows", "shot <name>", or "quit" over
// stdin (one command per line). Each accepted command is echoed on stdout
// prefixed with the current RenderStats so the driver can log the pipeline
// state alongside each PNG capture.

use std::env;
use std::io::{BufRead, BufReader, Write};
use std::sync::mpsc::{self, Sender};
use std::time::Instant;

mod common;

use common::FlyCameraController;
use glam::Vec3;
use quick3d::camera::Camera;
use quick3d::display::Display;
use quick3d::renderer::Renderer;
use quick3d::scene::Scene;
use quick3d::shader::Shader;
use winit::event::{ElementState, WindowEvent};
use winit::keyboard::{KeyCode, PhysicalKey};

fn load_scene(filename: String) -> Scene {
    if filename.ends_with(".obj") {
        Scene::from_obj_file(&filename)
            .unwrap_or_else(|e| panic!("Unable to load {}: {:?}", filename, e))
    } else if filename.ends_with(".bin.gz") {
        Scene::from_compressed_binary_file(filename.clone())
            .unwrap_or_else(|e| panic!("Unable to load {}: {:?}", filename, e))
    } else if filename.ends_with(".bin") {
        Scene::from_binary_file(filename.clone())
            .unwrap_or_else(|e| panic!("Unable to load {}: {:?}", filename, e))
    } else {
        panic!("Error: {} must end in .obj, .bin, or .bin.gz", filename);
    }
}

enum Cmd {
    Rt(bool),
    Refl(bool),
    LocalShadows(bool),
    Oit(bool),
    Shot(String),
    Quit,
}

fn stdin_reader(tx: Sender<Cmd>) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        let stdin = std::io::stdin();
        let lines = BufReader::new(stdin).lines();
        for line in lines {
            match line {
                Ok(line) => {
            let line = line.trim().to_ascii_lowercase();
            let cmd = match line.as_str() {
                "rt" | "rt on" | "rt true" => Some(Cmd::Rt(true)),
                "rt off" | "rt false" | "nort" => Some(Cmd::Rt(false)),
                "refl" | "refl on" | "refl true" => Some(Cmd::Refl(true)),
                "refl off" | "refl false" | "noref" => Some(Cmd::Refl(false)),
                "lshadows" | "lshadows on" | "lshadows true" => Some(Cmd::LocalShadows(true)),
                "lshadows off" | "lshadows false" | "nolshadows" => Some(Cmd::LocalShadows(false)),
                "oit" | "oit on" | "oit true" => Some(Cmd::Oit(true)),
                "oit off" | "oit false" | "nooit" => Some(Cmd::Oit(false)),
                "quit" | "exit" => Some(Cmd::Quit),
                _ if line.starts_with("shot ") => {
                    Some(Cmd::Shot(line["shot ".len()..].trim().to_string()))
                }
                _ => None,
            };
            match cmd {
                Some(c) => {
                    let is_quit = matches!(c, Cmd::Quit);
                    if tx.send(c).is_err() {
                        break;
                    }
                    if is_quit {
                        break;
                    }
                }
                None => eprintln!("rtx_compare: unknown command: {line}"),
            }
                }
                Err(_) => break,
            }
        }
    })
}

fn main() {
    let out_dir = env::args()
        .nth(1)
        .unwrap_or_else(|| String::from("artifacts/rtx_compare"));
    let scene_file = env::args()
        .nth(2)
        .unwrap_or_else(|| String::from("models/scene.obj"));
    std::fs::create_dir_all(&out_dir).expect("Unable to create output directory");

    let scene = load_scene(scene_file);
    let mut display =
        Display::new(1280, 720, "quick3d-rtx-compare", false).expect("Unable to create display");
    let renderer = Renderer::new(&display, scene).expect("Unable to create renderer");
    let shader = Shader::default_vulkan().expect("Unable to load default Vulkan shader");
    display.show();

    let (tx, rx) = mpsc::channel();
    let _reader = stdin_reader(tx);

    let bounds = renderer.scene_bounds();
    // Fixed overview camera: pulls back along +Z and looks at the scene centre,
    // so all captures use an identical viewpoint.
    let eye = bounds.center + Vec3::new(0.0, bounds.radius * 0.35, bounds.radius * 1.6);
    // Push the camera forward toward the scene centre so the capture
    // viewpoint sits inside the beach scene rather than a distant overview.
    let forward = (bounds.center - eye).normalize_or_zero();
    let eye = eye + forward * (bounds.radius * 0.85);
    let target = bounds.center;
    let mut camera = Camera::look_at(1280.0, 720.0, eye, target);
    let base_speed = (bounds.radius * 0.20).clamp(0.55, 2.5);

    // A warm point light over the beach so local-light shadows are visible:
    // placed low and close to the chairs so the umbrella/chairs cast clear shadows.
    let lamp_pos = bounds.center + Vec3::new(bounds.radius * 0.10, bounds.radius * 0.18, bounds.radius * 0.05);
    let intensity = std::env::var("Q3D_LAMP_INTENSITY").ok().and_then(|v| v.parse().ok()).unwrap_or(8.0f32);
    renderer
        .add_point_light(lamp_pos, [1.0, 0.85, 0.6], intensity, bounds.radius * 0.6)
        .expect("light table full");
    if std::env::var_os("Q3D_NO_LOCAL_SHADOWS").is_some() {
        renderer.set_local_light_shadows_enabled(false);
    }
    if std::env::var_os("Q3D_NO_FORWARD_PLUS").is_some() {
        renderer.set_forward_plus_enabled(false);
    }
    if std::env::var_os("Q3D_NO_LOCAL_LIGHTS").is_some() {
        renderer.set_local_lights_enabled(false);
    }
    println!(
        "READY rt_supported={} lights={} local_shadow_lights={:?}",
        renderer.is_ray_tracing_supported(),
        renderer.light_count(),
        renderer.stats().local_shadow_lights
    );
    std::io::stdout().flush().ok();

    let mut fly_cam = FlyCameraController::new(base_speed);
    let mut last_frame = Instant::now();
    let mut hud_frames: u32 = 0;
    let mut last_hud_update = Instant::now();

    let mut last_shot: Option<String> = None;
    'running: loop {
        let now = Instant::now();
        let dt = now
            .duration_since(last_frame)
            .as_secs_f32()
            .clamp(0.0001, 0.05);
        last_frame = now;

        // Pump the winit event loop so the OS can deliver input and paint/focus
        // messages (PrintWindow captures block until the window processes WM_PRINT).
        for event in display.poll_events() {
            fly_cam.handle_event(&event, &mut camera);
            match event {
                WindowEvent::CloseRequested | WindowEvent::Destroyed => break 'running,
                WindowEvent::KeyboardInput { event, .. }
                    if event.state == ElementState::Pressed =>
                {
                    if let PhysicalKey::Code(KeyCode::Escape) = event.physical_key {
                        break 'running;
                    }
                }
                _ => {}
            }
        }

        fly_cam.step(dt, &mut camera);

        renderer.render(&display, &shader, &camera).expect("render failed");

        hud_frames += 1;
        let hud_elapsed = now.duration_since(last_hud_update);
        if hud_elapsed.as_secs_f64() >= 0.25 {
            let fps = (hud_frames as f64) / hud_elapsed.as_secs_f64();
            let stats = renderer.stats();
            let title = format!(
                "quick3d-rtx-compare | {:.1} FPS ({:.2} ms) | RT: {} | Refl: {} | LShadows: {} | Visible: {}/{} | Tris: {}",
                fps,
                stats.cpu_frame_ms,
                if stats.ray_tracing_active { "ON" } else { "OFF" },
                if stats.reflections_pass_rendered { "ON" } else { "OFF" },
                stats.local_shadow_lights,
                stats.visible_objects,
                stats.total_objects,
                stats.visible_triangles,
            );
            display.set_title(&title);
            hud_frames = 0;
            last_hud_update = now;
        }

        while let Ok(cmd) = rx.try_recv() {
            match cmd {
                Cmd::Rt(on) => {
                    renderer.set_ray_tracing_enabled(on);
                    println!(
                        "CMD rt={} stats={:?}",
                        on,
                        renderer.stats()
                    );
                    std::io::stdout().flush().ok();
                }
                Cmd::Refl(on) => {
                    renderer.set_reflections_enabled(on);
                    println!(
                        "CMD refl={} stats={:?}",
                        on,
                        renderer.stats()
                    );
                    std::io::stdout().flush().ok();
                }
                Cmd::LocalShadows(on) => {
                    renderer.set_local_light_shadows_enabled(on);
                    println!(
                        "CMD lshadows={} local_shadow_lights={}",
                        on,
                        renderer.stats().local_shadow_lights
                    );
                    std::io::stdout().flush().ok();
                }
                Cmd::Oit(on) => {
                    renderer.set_oit_enabled(on);
                    println!(
                        "CMD oit={} active={} stats={:?}",
                        on,
                        renderer.is_oit_enabled(),
                        renderer.stats()
                    );
                    std::io::stdout().flush().ok();
                }
                Cmd::Shot(name) => {
                    // Render warmup frames until multi-frame histories (shadows, SSR, Hi-Z,
                    // motion blur) report ready instead of spinning for a blind 2s wall-clock sleep.
                    const MIN_SETTLE_FRAMES: u32 = 3;
                    const MAX_SETTLE_FRAMES: u32 = 16;
                    let mut frames = 0u32;
                    while frames < MAX_SETTLE_FRAMES {
                        renderer.render(&display, &shader, &camera).expect("render failed");
                        frames += 1;
                        let ready = renderer.readiness_state().is_ready(
                            renderer.is_shadows_enabled(),
                            renderer.is_reflections_enabled(),
                            false,
                            false,
                        );
                        if frames >= MIN_SETTLE_FRAMES && ready {
                            break;
                        }
                    }
                    let stats = renderer.stats();
                    let path = format!("{out_dir}/{name}.png");
                    last_shot = Some(path.clone());
                    println!(
                        "SHOT {name} frames={} stats={:?}",
                        frames, stats
                    );
                    std::io::stdout().flush().ok();
                }
                Cmd::Quit => break 'running,
            }
        }
    }

    println!("DONE shot={}", last_shot.unwrap_or_default());
    std::io::stdout().flush().ok();
}


