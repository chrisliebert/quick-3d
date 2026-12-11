// Copyright(C) 2016-2026 Chris Liebert

use std::env;
use std::time::Instant;

use glam::Vec3;
use quick3d::camera::Camera;
use quick3d::display::Display;
use quick3d::renderer::Renderer;
use quick3d::scene::Scene;
use quick3d::shader::Shader;
use winit::event::{ElementState, MouseButton, WindowEvent};
use winit::keyboard::{KeyCode, PhysicalKey};

fn load_scene_no_sqlite(filename: String) -> Scene {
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
        panic!(
            "Error: {} must end in .obj, .bin, or .bin.gz. If the sqlite feature is enabled, .db is also supported.",
            filename
        );
    }
}

#[cfg(feature = "sqlite")]
fn load_scene(filename: String) -> Scene {
    if filename.ends_with(".db") {
        use quick3d::dbloader::DBLoader;
        let db = DBLoader::new(&filename).unwrap_or_else(|e| panic!("Error: {:?}", e));
        db.load_scene()
            .unwrap_or_else(|e| panic!("Unable to load {:?}: {:?}", filename, e))
    } else {
        load_scene_no_sqlite(filename)
    }
}

#[cfg(not(feature = "sqlite"))]
fn load_scene(filename: String) -> Scene {
    load_scene_no_sqlite(filename)
}

#[cfg(feature = "sqlite")]
fn load_shader() -> Shader {
    use quick3d::dbloader::DBLoader;
    if let Ok(db) = DBLoader::new("shaders.db") {
        if let Ok(shader) = Shader::from_dbloader("default", &db) {
            return shader;
        }
    }
    Shader::default_vulkan().expect("Unable to load default Vulkan shader")
}

#[cfg(not(feature = "sqlite"))]
fn load_shader() -> Shader {
    Shader::default_vulkan().expect("Unable to load default Vulkan shader")
}

fn main() {
    let screen_width = 1280;
    let screen_height = 720;

    let filename = env::args()
        .nth(1)
        .unwrap_or_else(|| String::from("models/scene.obj"));

    let scene = load_scene(filename);

    let mut display = Display::new(screen_width, screen_height, "Rust Window", false)
        .expect("Unable to create Vulkan display window");

    let renderer = Renderer::new(&display, scene).expect("Unable to create Vulkan renderer");
    let shader_program = load_shader();

    let torus = renderer.get_mesh("Torus");
    let bounds = renderer.scene_bounds();
    let mut camera = if torus.is_ok() {
        Camera::look_at(
            screen_width as f32,
            screen_height as f32,
            Vec3::new(7.2, 4.6, 11.2),
            Vec3::new(1.0, 1.2, 1.4),
        )
    } else {
        let eye = bounds.center + Vec3::new(0.0, bounds.radius * 0.16, bounds.radius * 1.05);
        let target = bounds.center + Vec3::new(0.0, -bounds.radius * 0.03, 0.0);
        Camera::look_at(screen_width as f32, screen_height as f32, eye, target)
    };

    let base_speed = (bounds.radius * 0.20).clamp(0.55, 2.5);

    display.show();

    let mut torus_x = 0.0f32;
    let mut torus_y = 0.0f32;

    let mut key_forward = false;
    let mut key_backward = false;
    let mut key_left = false;
    let mut key_right = false;
    let mut key_sprint = false;
    let mut torus_up = false;
    let mut torus_down = false;
    let mut torus_left = false;
    let mut torus_right = false;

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

    'running: loop {
        let now = Instant::now();
        let dt = now.duration_since(last_frame).as_secs_f32().clamp(0.0001, 0.05);
        last_frame = now;

        for event in display.poll_events() {
            match event {
                WindowEvent::CloseRequested | WindowEvent::Destroyed => break 'running,
                WindowEvent::Focused(false) => {
                    key_forward = false;
                    key_backward = false;
                    key_left = false;
                    key_right = false;
                    key_sprint = false;
                    torus_up = false;
                    torus_down = false;
                    torus_left = false;
                    torus_right = false;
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
                            KeyCode::KeyI => torus_up = pressed,
                            KeyCode::KeyK => torus_down = pressed,
                            KeyCode::KeyJ => torus_left = pressed,
                            KeyCode::KeyL => torus_right = pressed,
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
                    if left_button_pressed {
                        if has_last_mouse {
                            let dx = mouse_last_x - position.x;
                            let dy = mouse_last_y - position.y;
                            pending_aim_x += dx * mouse_sensitivity;
                            pending_aim_y += dy * mouse_sensitivity;
                        }
                        mouse_last_x = position.x;
                        mouse_last_y = position.y;
                        has_last_mouse = true;
                    } else {
                        mouse_last_x = position.x;
                        mouse_last_y = position.y;
                        has_last_mouse = true;
                    }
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

        if let Ok(torus_mesh) = torus {
            let torus_h = (torus_right as i32 - torus_left as i32) as f32 * 0.20;
            let torus_v = (torus_up as i32 - torus_down as i32) as f32 * 0.20;
            if torus_h != 0.0 || torus_v != 0.0 {
                let mut matrix = *torus_mesh.matrix.borrow();
                torus_x += torus_h * dt;
                torus_y += torus_v * dt;
                matrix.w_axis.x = torus_x;
                matrix.w_axis.y = torus_y;
                *torus_mesh.matrix.borrow_mut() = matrix;
            }
        }

        renderer
            .render(&display, &shader_program, &camera)
            .expect("Vulkan render failed");

        hud_frames += 1;
        let hud_elapsed = now.duration_since(last_hud_update);
        if hud_elapsed.as_secs_f64() >= 0.25 {
            let fps = (hud_frames as f64) / hud_elapsed.as_secs_f64();
            let stats = renderer.stats();
            let title = format!(
                "Rust Window | {:.1} FPS ({:.2} ms) | Visible: {}/{} (Culled: {}) | Tris: {} | {}x MSAA",
                fps,
                stats.cpu_frame_ms,
                stats.visible_objects,
                stats.total_objects,
                stats.culled_objects,
                stats.visible_triangles,
                stats.msaa_samples,
            );
            display.set_title(&title);
            hud_frames = 0;
            last_hud_update = now;
        }
    }
}
