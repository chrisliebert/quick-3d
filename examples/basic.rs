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
        Camera::new(screen_width as f32, screen_height as f32).move_backward(11.0)
    } else {
        let eye = bounds.center + Vec3::new(0.0, bounds.radius * 0.16, bounds.radius * 1.05);
        let target = bounds.center + Vec3::new(0.0, -bounds.radius * 0.03, 0.0);
        Camera::look_at(screen_width as f32, screen_height as f32, eye, target)
    };

    let move_step = (bounds.radius * 0.06).clamp(0.15, 0.75);
    let forward_rate = (bounds.radius * 0.09).clamp(0.28, 1.2);

    display.show();

    let mut torus_x = 0.0f32;
    let mut torus_y = 0.0f32;
    let mut torus_vertical_speed = 0.0f32;
    let mut torus_horizontal_speed = 0.0f32;

    let mut left_button_pressed = false;
    let mut has_last_mouse = false;
    let mut mouse_last_x: f64 = 0.0;
    let mut mouse_last_y: f64 = 0.0;

    let mut camera_forward_speed = 0.0f32;
    let mut last_frame = Instant::now();

    'running: loop {
        let now = Instant::now();
        let dt = now.duration_since(last_frame).as_secs_f32().clamp(0.0001, 0.05);
        last_frame = now;

        renderer
            .render(&display, &shader_program, &camera)
            .expect("Vulkan render failed");

        for event in display.poll_events() {
            match event {
                WindowEvent::CloseRequested | WindowEvent::Destroyed => break 'running,
                WindowEvent::Resized(new_size) => {
                    if new_size.width > 0 && new_size.height > 0 {
                        camera = camera.set_aspect(new_size.width as f32, new_size.height as f32);
                    }
                }
                WindowEvent::KeyboardInput { event, .. } => {
                    if let PhysicalKey::Code(code) = event.physical_key {
                        match (event.state, code) {
                            (ElementState::Pressed, KeyCode::Escape) => break 'running,
                            (ElementState::Pressed, KeyCode::KeyW) => camera_forward_speed = 1.0,
                            (ElementState::Released, KeyCode::KeyW) => camera_forward_speed = 0.0,
                            (ElementState::Pressed, KeyCode::KeyA) => {
                                camera = camera.move_left(move_step);
                            }
                            (ElementState::Pressed, KeyCode::KeyS) => {
                                camera = camera.move_backward(move_step * 1.4);
                            }
                            (ElementState::Pressed, KeyCode::KeyD) => {
                                camera = camera.move_right(move_step);
                            }
                            (ElementState::Pressed, KeyCode::KeyI) => torus_vertical_speed = 0.20,
                            (ElementState::Released, KeyCode::KeyI) => torus_vertical_speed = 0.0,
                            (ElementState::Pressed, KeyCode::KeyJ) => torus_horizontal_speed = -0.20,
                            (ElementState::Released, KeyCode::KeyJ) => torus_horizontal_speed = 0.0,
                            (ElementState::Pressed, KeyCode::KeyK) => torus_vertical_speed = -0.20,
                            (ElementState::Released, KeyCode::KeyK) => torus_vertical_speed = 0.0,
                            (ElementState::Pressed, KeyCode::KeyL) => torus_horizontal_speed = 0.20,
                            (ElementState::Released, KeyCode::KeyL) => torus_horizontal_speed = 0.0,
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
                    if !left_button_pressed {
                        has_last_mouse = false;
                    }
                }
                WindowEvent::CursorMoved { position, .. } => {
                    if left_button_pressed {
                        if has_last_mouse {
                            let dx = mouse_last_x - position.x;
                            let dy = mouse_last_y - position.y;
                            camera = camera.aim(dx, dy);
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

        if camera_forward_speed != 0.0 {
            camera = camera.move_forward(camera_forward_speed * forward_rate * dt);
        }

        if let Ok(torus_mesh) = torus {
            if torus_horizontal_speed != 0.0 || torus_vertical_speed != 0.0 {
                let mut matrix = *torus_mesh.matrix.borrow();
                torus_x += torus_horizontal_speed * dt;
                torus_y += torus_vertical_speed * dt;
                matrix.w_axis.x = torus_x;
                matrix.w_axis.y = torus_y;
                *torus_mesh.matrix.borrow_mut() = matrix;
            }
        }
    }
}
