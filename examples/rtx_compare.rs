// Copyright(C) 2016-2026 Chris Liebert
//
// Interactive capture harness for the RTX ray tracing / reflections comparison
// requested for the interactive-testing session. Renders the bundled beach
// scene from a fixed camera; an external driver process toggles
// ray tracing / reflections by sending "rt", "refl", "shot <name>", or
// "quit" over stdin (one command per line). Each accepted command is echoed
// on stdout prefixed with the current RenderStats so the driver can log the
// pipeline state alongside each PNG capture.

use std::env;
use std::io::{BufRead, BufReader, Write};
use std::sync::mpsc::{self, Sender};
use std::time::{Duration, Instant};

use glam::Vec3;
use quick3d::camera::Camera;
use quick3d::display::Display;
use quick3d::renderer::Renderer;
use quick3d::scene::Scene;
use quick3d::shader::Shader;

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
    Shot(String),
    Quit,
}

fn stdin_reader(tx: Sender<Cmd>) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        let stdin = std::io::stdin();
        let mut lines = BufReader::new(stdin).lines();
        while let Some(line) = lines.next() {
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
    let camera = Camera::look_at(1280.0, 720.0, eye, target);

    // A warm point light over the beach so local-light shadows are visible:
    // placed low and close to the chairs so the umbrella/chairs cast clear shadows.
    let lamp_pos = bounds.center + Vec3::new(bounds.radius * 0.10, bounds.radius * 0.18, bounds.radius * 0.05);
    let intensity = std::env::var("Q3D_LAMP_INTENSITY").ok().and_then(|v| v.parse().ok()).unwrap_or(40.0f32);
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

    let mut last_shot: Option<String> = None;
    loop {
        renderer.render(&display, &shader, &camera).expect("render failed");
        // Pump the winit event loop so the OS can deliver paint/focus messages
        // (PrintWindow captures block until the window processes WM_PRINT).
        let mut closed = false;
        for event in display.poll_events() {
            if matches!(event, winit::event::WindowEvent::CloseRequested) {
                closed = true;
            }
        }
        if closed {
            break;
        }


        match rx.try_recv() {
            Ok(Cmd::Rt(on)) => {
                renderer.set_ray_tracing_enabled(on);
                println!(
                    "CMD rt={} stats={:?}",
                    on,
                    renderer.stats()
                );
                std::io::stdout().flush().ok();
            }
            Ok(Cmd::Refl(on)) => {
                renderer.set_reflections_enabled(on);
                println!(
                    "CMD refl={} stats={:?}",
                    on,
                    renderer.stats()
                );
                std::io::stdout().flush().ok();
            }
            Ok(Cmd::LocalShadows(on)) => {
                renderer.set_local_light_shadows_enabled(on);
                println!(
                    "CMD lshadows={} local_shadow_lights={}",
                    on,
                    renderer.stats().local_shadow_lights
                );
                std::io::stdout().flush().ok();
            }
            Ok(Cmd::Shot(name)) => {
                // Render several frames so SSR history and the RT accel
                // structure settle before the capture.
                let settle = Instant::now();
                let mut frames = 0u32;
                while settle.elapsed() < Duration::from_secs(2) {
                    renderer.render(&display, &shader, &camera).expect("render failed");
                    
                    frames += 1;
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
            Ok(Cmd::Quit) => break,
            // try_recv returns Empty/Disconnected; keep rendering.
            Err(_) => {}
        }
    }

    println!("DONE shot={}", last_shot.unwrap_or_default());
    std::io::stdout().flush().ok();
}


