// Copyright(C) 2016-2026 Chris Liebert

use std::env;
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
    let mut fly_cam = FlyCameraController::new(base_speed);

    display.show();

    let mut torus_up = false;
    let mut torus_down = false;
    let mut torus_left = false;
    let mut torus_right = false;

    let mut last_frame = Instant::now();
    let mut hud_frames: u32 = 0;
    let mut last_hud_update = Instant::now();

    'running: loop {
        let now = Instant::now();
        let dt = now
            .duration_since(last_frame)
            .as_secs_f32()
            .clamp(0.0001, 0.05);
        last_frame = now;

        for event in display.poll_events() {
            fly_cam.handle_event(&event, &mut camera);
            match event {
                WindowEvent::CloseRequested | WindowEvent::Destroyed => break 'running,
                WindowEvent::Focused(false) => {
                    torus_up = false;
                    torus_down = false;
                    torus_left = false;
                    torus_right = false;
                }
                WindowEvent::KeyboardInput { event, .. } => {
                    let pressed = event.state == ElementState::Pressed;
                    if let PhysicalKey::Code(code) = event.physical_key {
                        match code {
                            KeyCode::Escape if pressed => break 'running,
                            KeyCode::KeyI => torus_up = pressed,
                            KeyCode::KeyK => torus_down = pressed,
                            KeyCode::KeyJ => torus_left = pressed,
                            KeyCode::KeyL => torus_right = pressed,
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
        }

        fly_cam.step(dt, &mut camera);

        if let Ok(torus_mesh) = torus {
            let torus_h = (torus_right as i32 - torus_left as i32) as f32 * 0.20;
            let torus_v = (torus_up as i32 - torus_down as i32) as f32 * 0.20;
            if torus_h != 0.0 || torus_v != 0.0 {
                let mut matrix = *torus_mesh.matrix.borrow();
                matrix.w_axis.x += torus_h * dt;
                matrix.w_axis.y += torus_v * dt;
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
