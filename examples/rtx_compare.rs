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
use std::time::{Duration, Instant};

use glam::Vec3;
use quick3d::camera::Camera;
use quick3d::display::Display;
use quick3d::renderer::Renderer;
use quick3d::scene::Scene;
use quick3d::shader::Shader;
use winit::event::{ElementState, MouseButton, WindowEvent};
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

    let mut key_forward = false;
    let mut key_backward = false;
    let mut key_left = false;
    let mut key_right = false;
    let mut key_sprint = false;

    let mut left_button_pressed = false;
    let mut has_last_mouse = false;
    let mut mouse_last_x: f64 = 0.0;
    let mut mouse_last_y: f64 = 0.0;
    let mut pending_aim_x: f64 = 0.0;
    let mut pending_aim_y: f64 = 0.0;
    let mouse_sensitivity: f64 = 0.35;

    let mut vel_forward = 0.0f32;
    let mut vel_right = 0.0f32;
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
            match event {
                WindowEvent::CloseRequested | WindowEvent::Destroyed => break 'running,
                WindowEvent::Focused(false) => {
                    key_forward = false;
                    key_backward = false;
                    key_left = false;
                    key_right = false;
                    key_sprint = false;
                    left_button_pressed = false;
                    has_last_mouse = false;
                    pending_aim_x = 0.0;
                    pending_aim_y = 0.0;
                }
                WindowEvent::Resized(new_size) => {
                    if new_size.width > 0 && new_size.height > 0 {
                        camera = camera.set_aspect(new_size.width as f32, new_size.height as f32);
                    }
                }
                WindowEvent::KeyboardInput { event, .. } => {
                    let pressed = event.state == ElementState::Pressed;
                    if let PhysicalKey::Code(code) = event.physical_key {
                        match code {
                            KeyCode::Escape if pressed => break 'running,
                            KeyCode::KeyW | KeyCode::ArrowUp => key_forward = pressed,
                            KeyCode::KeyS | KeyCode::ArrowDown => key_backward = pressed,
                            KeyCode::KeyA | KeyCode::ArrowLeft => key_left = pressed,
                            KeyCode::KeyD | KeyCode::ArrowRight => key_right = pressed,
                            KeyCode::ShiftLeft | KeyCode::ShiftRight => key_sprint = pressed,
                            _ => {}
                        }
                    }
                }
                WindowEvent::MouseInput {
                    state,
                    button: MouseButton::Left,
                    ..
                } => {
                    left_button_pressed = state == ElementState::Pressed;
                    has_last_mouse = false;
                }
                WindowEvent::CursorLeft { .. } if !left_button_pressed => {
                    has_last_mouse = false;
                }
                WindowEvent::CursorMoved { position, .. } => {
                    if left_button_pressed && has_last_mouse {
                        let dx = mouse_last_x - position.x;
                        let dy = mouse_last_y - position.y;
                        pending_aim_x += dx * mouse_sensitivity;
                        pending_aim_y += dy * mouse_sensitivity;
                    }
                    mouse_last_x = position.x;
                    mouse_last_y = position.y;
                    has_last_mouse = true;
                }
                _ => {}
            }
        }

        let aim_alpha = (1.0 - (-35.0_f64 * dt as f64).exp()).clamp(0.0, 1.0);
        let step_x = pending_aim_x * aim_alpha;
        let step_y = pending_aim_y * aim_alpha;
        pending_aim_x -= step_x;
        pending_aim_y -= step_y;
        if step_x.abs() > 1e-6 || step_y.abs() > 1e-6 {
            camera = camera.aim(step_x, step_y);
        }

        let mut axis_forward = (key_forward as i32 - key_backward as i32) as f32;
        let mut axis_right = (key_right as i32 - key_left as i32) as f32;
        let axis_len = (axis_forward * axis_forward + axis_right * axis_right).sqrt();
        if axis_len > 1.0 {
            axis_forward /= axis_len;
            axis_right /= axis_len;
        }
        let speed = if key_sprint {
            base_speed * 2.5
        } else {
            base_speed
        };
        let target_forward = axis_forward * speed;
        let target_right = axis_right * speed;
        let accel_alpha = (1.0 - (-22.0_f32 * dt).exp()).clamp(0.0, 1.0);
        vel_forward += (target_forward - vel_forward) * accel_alpha;
        vel_right += (target_right - vel_right) * accel_alpha;
        if target_forward == 0.0 && vel_forward.abs() < 1e-4 {
            vel_forward = 0.0;
        }
        if target_right == 0.0 && vel_right.abs() < 1e-4 {
            vel_right = 0.0;
        }
        if vel_forward != 0.0 {
            camera = camera.move_forward(vel_forward * dt);
        }
        if vel_right != 0.0 {
            camera = camera.move_right(vel_right * dt);
        }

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
                Cmd::Shot(name) => {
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
                Cmd::Quit => break 'running,
            }
        }
    }

    println!("DONE shot={}", last_shot.unwrap_or_default());
    std::io::stdout().flush().ok();
}


