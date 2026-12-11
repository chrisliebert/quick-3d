// Copyright(C) 2016-2026 Chris Liebert

#![crate_type = "lib"]
#![crate_name = "quick3d"]
#![allow(dead_code)]

pub mod camera;
pub mod common;
pub mod dbloader;
pub mod display;
pub mod input;
pub mod objloader;
pub mod renderer;
pub mod scene;
pub mod scenegraph;
pub mod shader;

use std::ffi::CStr;
use std::time::Duration;

use display::Display;

#[cfg(feature = "sqlite")]
use dbloader::DBLoader;
#[cfg(feature = "sqlite")]
use scene::Scene;

#[cfg(feature = "sqlite")]
#[link(name = "tinyobjloader", kind = "static")]
#[link(name = "scenebuilder", kind = "static")]
#[link(name = "stdc++")]
extern "C" {
    fn wavefrontToSQLite(wavefront_file: *const libc::c_char, database_file: *const libc::c_char);
}

#[cfg(feature = "sqlite")]
#[no_mangle]
pub fn obj2sqlite(wavefront_file: *const libc::c_char, database_file: *const libc::c_char) {
    unsafe { wavefrontToSQLite(wavefront_file, database_file) };
}

#[cfg(not(feature = "sqlite"))]
#[no_mangle]
pub fn obj2sqlite(wavefront_file: *const libc::c_char, database_file: *const libc::c_char) {
    let filename1 = unsafe { CStr::from_ptr(wavefront_file).to_string_lossy().into_owned() };
    let filename2 = unsafe { CStr::from_ptr(database_file).to_string_lossy().into_owned() };
    panic!(
        "Unable to convert {} to {}, the SQLite feature is not enabled.",
        filename1, filename2
    );
}

#[cfg(feature = "sqlite")]
#[no_mangle]
pub fn obj2bin(wavefront_file: *const libc::c_char, binfile: *const libc::c_char) {
    use std::ffi::CString;
    let filename = unsafe { CStr::from_ptr(wavefront_file).to_string_lossy().into_owned() };
    let binfile_str = unsafe { CStr::from_ptr(binfile).to_string_lossy().into_owned() };
    let database_file = format!("{}.db", filename);
    let sqlite_file = CString::new(database_file).expect("unable to parse file name");
    obj2sqlite(wavefront_file, sqlite_file.as_ptr());
    let scene: Scene = DBLoader::new(sqlite_file.to_str().expect("Invalid UTF-8 path"))
        .expect("Unable to create database loader")
        .load_scene()
        .expect("Unable to load scene from SQLite");
    scene
        .to_binary_file(binfile_str.clone())
        .unwrap_or_else(|e| panic!("Unable to save binary file {}: {:?}", binfile_str, e));
    println!("Saved {}", binfile_str);
}

#[cfg(not(feature = "sqlite"))]
#[no_mangle]
pub fn obj2bin(wavefront_file: *const libc::c_char, database_file: *const libc::c_char) {
    let filename1 = unsafe { CStr::from_ptr(wavefront_file).to_string_lossy().into_owned() };
    let filename2 = unsafe { CStr::from_ptr(database_file).to_string_lossy().into_owned() };
    panic!(
        "Unable to convert {} to {}, the SQLite feature is not enabled.",
        filename1, filename2
    );
}

#[cfg(feature = "sqlite")]
#[no_mangle]
pub fn obj2compressed(wavefront_file: *const libc::c_char, binfile: *const libc::c_char) {
    use std::ffi::CString;
    let filename = unsafe { CStr::from_ptr(wavefront_file).to_string_lossy().into_owned() };
    let binfile_str = unsafe { CStr::from_ptr(binfile).to_string_lossy().into_owned() };
    let database_file = format!("{}.db", filename);
    let sqlite_file = CString::new(database_file).expect("unable to parse file name");
    obj2sqlite(wavefront_file, sqlite_file.as_ptr());
    let scene: Scene = DBLoader::new(sqlite_file.to_str().expect("Invalid UTF-8 path"))
        .expect("Unable to create database loader")
        .load_scene()
        .expect("Unable to load scene from SQLite");
    scene
        .to_compressed_binary_file(binfile_str.clone())
        .unwrap_or_else(|e| {
            panic!(
                "Unable to save compressed binary file {}: {:?}",
                binfile_str, e
            )
        });
    println!("Saved {}", binfile_str);
}

#[cfg(not(feature = "sqlite"))]
#[no_mangle]
pub fn obj2compressed(wavefront_file: *const libc::c_char, database_file: *const libc::c_char) {
    let filename1 = unsafe { CStr::from_ptr(wavefront_file).to_string_lossy().into_owned() };
    let filename2 = unsafe { CStr::from_ptr(database_file).to_string_lossy().into_owned() };
    panic!(
        "Unable to convert {} to {}, the SQLite feature is not enabled.",
        filename1, filename2
    );
}

#[no_mangle]
pub extern "C" fn create_display(
    screen_width: i32,
    screen_height: i32,
    title: *const libc::c_char,
) -> Box<Display> {
    let window_title = unsafe { CStr::from_ptr(title).to_string_lossy().into_owned() };
    let display = Display::new(
        screen_width.max(1) as u32,
        screen_height.max(1) as u32,
        &window_title,
        true,
    )
    .expect("Unable to create display");
    Box::new(display)
}

#[no_mangle]
pub extern "C" fn create_hidden_display(
    screen_width: i32,
    screen_height: i32,
    title: *const libc::c_char,
) -> Box<Display> {
    let window_title = unsafe { CStr::from_ptr(title).to_string_lossy().into_owned() };
    let display = Display::new(
        screen_width.max(1) as u32,
        screen_height.max(1) as u32,
        &window_title,
        false,
    )
    .expect("Unable to create display");
    Box::new(display)
}

#[no_mangle]
pub extern "C" fn free_display(ptr: *mut Display) {
    if !ptr.is_null() {
        let box_ptr: Box<Display> = unsafe { Box::from_raw(ptr) };
        drop(box_ptr);
    }
}

#[no_mangle]
pub extern "C" fn thread_sleep(ms: i32) {
    if ms > 0 {
        std::thread::sleep(Duration::from_millis(ms as u64));
    }
}

#[no_mangle]
pub extern "C" fn thread_yield() {
    std::thread::yield_now();
}

#[no_mangle]
pub extern "C" fn window_hide(display: &Display) {
    display.hide();
}

#[no_mangle]
pub extern "C" fn window_show(display: &Display) {
    display.show();
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use flate2::read::ZlibDecoder;
    use flate2::write::ZlibEncoder;
    use flate2::Compression;
    use frustum_query::frustum::Frustum;
    use glam::Vec3;
    use winit::event::{ElementState, MouseButton, WindowEvent};

    use crate::camera::Camera;
    use crate::common::calculate_bounding_sphere;
    use crate::input::EventBuffer;
    use crate::renderer::fit_directional_shadow_matrix;
    use crate::scene::Scene;
    use crate::scenegraph::{CullBvh, SceneGraph};
    use crate::shader::Shader;

    fn load_test_scene() -> Scene {
        Scene::from_compressed_binary_file(String::from("test.bin.gz"))
            .expect("Unable to load compressed binary file")
    }

    #[test]
    fn test_scene_not_empty() {
        let scene = load_test_scene();
        assert_eq!(scene.meshes.len(), 4);
        assert_eq!(scene.materials.len(), 4);
        assert_eq!(scene.images.len(), 2);
        assert!(scene.meshes.iter().any(|m| m.name == "Torus"));
        assert!(scene.meshes.iter().any(|m| m.name == "Suzanne"));
        assert!(scene.meshes.iter().any(|m| m.name == "Plane"));
    }

    #[test]
    fn test_scene_binary_and_compressed_roundtrip_headless() {
        let scene = load_test_scene();

        let mut raw_buf = Vec::new();
        scene
            .encode_to_writer(&mut raw_buf)
            .expect("binary encode failed");
        let decoded_raw = Scene::decode_from_reader(&mut Cursor::new(&raw_buf))
            .expect("binary decode failed");
        assert_eq!(scene, decoded_raw);

        let mut gz_buf = Vec::new();
        {
            let mut encoder = ZlibEncoder::new(&mut gz_buf, Compression::best());
            scene
                .encode_to_writer(&mut encoder)
                .expect("compressed encode failed");
        }
        let mut decoder = ZlibDecoder::new(Cursor::new(&gz_buf));
        let decoded_gz = Scene::decode_from_reader(&mut decoder).expect("compressed decode failed");
        assert_eq!(scene, decoded_gz);
    }

    #[test]
    fn test_camera_fov_and_pitch_clamping() {
        let cam = Camera::new(600.0, 400.0).move_backward(6.0);
        // 45-degree vertical FOV => projection[1][1] = 1 / tan(22.5 deg) ≈ 2.4142135
        let p11 = cam.projection_matrix[1][1];
        assert!(
            (p11 - 2.4142135).abs() < 1e-4,
            "expected 45 deg FOV p11 ~ 2.4142, got {}",
            p11
        );

        let up_cam = cam.aim(0.0, 1000.0);
        assert!(up_cam.pitch <= 1.55 + 1e-6);
        assert!(up_cam.direction.is_finite());

        let down_cam = cam.aim(0.0, -1000.0);
        assert!(down_cam.pitch >= -1.55 - 1e-6);
        assert!(down_cam.direction.is_finite());
    }

    #[test]
    fn test_scenegraph_welzl_and_simd_frustum_query() {
        let scene = load_test_scene();
        let torus = scene.meshes.iter().find(|m| m.name == "Torus").unwrap();
        let sphere = calculate_bounding_sphere(&torus.vertices);
        assert!(sphere.radius > 1.0 && sphere.radius < 2.0);

        let mut graph = SceneGraph::from_scene(&scene);
        let bounds_before = graph.compute_scene_bounds();
        assert!(bounds_before.radius > 10.0);

        let torus_node_id = graph.find_node("Torus").expect("Torus node missing");
        graph.set_local_translation(torus_node_id, Vec3::new(0.0, 5.0, 0.0));
        graph.refresh_all_transforms();
        let updated_sphere = graph.world_bounding_sphere(torus_node_id);
        assert!((updated_sphere.center.y - (torus.center[1] + 5.0)).abs() < 0.1);

        let graph = SceneGraph::from_scene(&scene);
        let bvh = CullBvh::build(&graph, 2);
        let camera = Camera::new(600.0, 400.0).move_backward(9.0);
        let frustum = Frustum::from_modelview_and_projection_2d(
            &camera.modelview_matrix,
            &camera.projection_matrix,
        );
        let visible = bvh.collect_visible(&graph, &frustum);
        assert_eq!(visible.len(), 4, "all 4 scene meshes should be visible from z=9");

        let mut scratch = crate::scenegraph::CullScratch::default();
        let mut visible_into = Vec::new();
        bvh.collect_visible_into(&frustum, &mut scratch, &mut visible_into);
        assert_eq!(visible, visible_into);
        bvh.collect_visible_into(&frustum, &mut scratch, &mut visible_into);
        assert_eq!(visible, visible_into);
    }

    #[test]
    fn test_directional_shadow_matrix_camera_invariance() {
        let scene = load_test_scene();
        let graph = SceneGraph::from_scene(&scene);
        let bounds = graph.compute_scene_bounds();
        let light_pos = Vec3::new(10.0, 22.0, 12.0);

        let cam_a = Camera::new(600.0, 400.0).move_backward(8.0);
        let cam_b = cam_a.aim(120.0, 35.0).move_left(3.0);

        let m_a = fit_directional_shadow_matrix(&cam_a, &bounds, light_pos);
        let m_b = fit_directional_shadow_matrix(&cam_b, &bounds, light_pos);
        for c in 0..4 {
            for r in 0..4 {
                assert!(
                    (m_a.col(c)[r] - m_b.col(c)[r]).abs() < 1e-5,
                    "scene-anchored lightSpaceMatrix changed on camera move"
                );
            }
        }
    }

    #[test]
    fn test_input_mouse_right_button_discrimination() {
        let left_only = EventBuffer::from_events(vec![WindowEvent::MouseInput {
            device_id: winit::event::DeviceId::dummy(),
            state: ElementState::Pressed,
            button: MouseButton::Left,
        }]);
        assert!(left_only.mouse_pressed_left());
        assert!(!left_only.mouse_pressed_right());
        assert!(!left_only.mouse_released_left());
        assert!(!left_only.mouse_released_right());

        let right_release = EventBuffer::from_events(vec![WindowEvent::MouseInput {
            device_id: winit::event::DeviceId::dummy(),
            state: ElementState::Released,
            button: MouseButton::Right,
        }]);
        assert!(right_release.mouse_released_right());
        assert!(!right_release.mouse_released_left());
        assert!(!right_release.mouse_pressed_right());
    }

    #[test]
    fn test_default_vulkan_spirv_shaders_valid() {
        let shader = Shader::default_vulkan().expect("default SPIR-V shader failed to load");
        assert_eq!(shader.vertex_spv.first().copied(), Some(0x0723_0203));
        assert_eq!(shader.fragment_spv.first().copied(), Some(0x0723_0203));
        assert_eq!(shader.shadow_vertex_spv.first().copied(), Some(0x0723_0203));
        assert_eq!(shader.skybox_vertex_spv.first().copied(), Some(0x0723_0203));
        assert_eq!(shader.skybox_fragment_spv.first().copied(), Some(0x0723_0203));
    }

    #[test]
    fn test_skybox_cube_geometry_valid() {
        let (verts, indices) = crate::renderer::skybox_cube_geometry();
        assert_eq!(verts.len(), 8);
        assert_eq!(indices.len(), 36);
        assert!(indices.iter().all(|&i| (i as usize) < verts.len()));
        assert!(verts
            .iter()
            .all(|v| v.iter().all(|&c| (c - 1.0).abs() < 1e-6 || (c + 1.0).abs() < 1e-6)));
    }

    #[test]
    fn test_load_sdlgl3_wavefront_beach_scene() {
        let scene = Scene::from_obj_file("models/scene.obj")
            .expect("Unable to load sdlgl3-wavefront sample scene");
        assert_eq!(scene.meshes.len(), 28);
        assert!(scene.images.len() >= 10);
        assert!(scene.meshes.iter().all(|m| !m.indices.is_empty()));
        assert!(scene
            .materials
            .iter()
            .any(|m| m.diffuse_texname == "water/top.jpg"));
        assert!(scene
            .materials
            .iter()
            .any(|m| m.diffuse_texname == "cloth_ball/Striped_cotton_01_diffuse_xtm.png"));
    }
}
