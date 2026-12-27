// Copyright(C) 2016-2026 Chris Liebert

#![crate_type = "lib"]
#![crate_name = "quick3d"]
#![allow(dead_code)]

pub mod assets;
pub(crate) mod backend;
pub mod ffi;
pub mod platform;
pub mod scene;

// Re-export legacy top-level module paths so external callers, examples, tests,
// and genbind continue working without breaking changes.
#[cfg(target_os = "macos")]
pub use backend::metal::{MetalCanvasHandle, MetalSurface};
pub use assets::{dbloader, export, formats, objloader};
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use ffi::handles as ffi_handles;
pub use platform::camera;
#[cfg(not(target_arch = "wasm32"))]
pub use platform::{display, input};
#[cfg(feature = "gamepad")]
pub use platform::gamepad;
#[cfg(not(target_arch = "wasm32"))]
#[path = "renderer/forward_plus.rs"]
pub mod forward_plus;
#[cfg(not(target_arch = "wasm32"))]
#[path = "renderer/raytracing.rs"]
mod raytracing;
#[cfg(not(target_arch = "wasm32"))]
pub mod renderer;
#[cfg(target_arch = "wasm32")]
#[path = "renderer/wasm.rs"]
pub mod renderer_wasm;
pub use scene::{common, graph as scenegraph, heightfield, lod};
#[path = "renderer/shader.rs"]
pub mod shader;

#[cfg(not(target_arch = "wasm32"))]
use std::ffi::CStr;
#[cfg(not(target_arch = "wasm32"))]
use std::time::Duration;

#[cfg(not(target_arch = "wasm32"))]
use display::Display;
#[cfg(not(target_arch = "wasm32"))]
use scene::{Scene, SceneError};

#[cfg(not(target_arch = "wasm32"))]
pub(crate) unsafe fn cstr_to_string(ptr: *const libc::c_char, label: &str) -> String {
    assert!(!ptr.is_null(), "{} pointer must not be null", label);
    CStr::from_ptr(ptr).to_string_lossy().into_owned()
}

#[cfg(target_arch = "wasm32")]
pub(crate) unsafe fn cstr_to_string(_ptr: *const std::os::raw::c_char, label: &str) -> String {
    let _ = label;
    panic!("quick-3d C-string FFI is unavailable on wasm32 targets")
}

#[cfg(all(feature = "sqlite", not(target_arch = "wasm32")))]
#[no_mangle]
/// # Safety
/// Both arguments must point to valid NUL-terminated C strings.
pub unsafe extern "C" fn obj2sqlite(
    wavefront_file: *const libc::c_char,
    database_file: *const libc::c_char,
) {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if wavefront_file.is_null() || database_file.is_null() {
            eprintln!("quick3d: obj2sqlite path pointer must not be null");
            return;
        }
        let filename1 = unsafe { cstr_to_string(wavefront_file, "wavefront_file") };
        let filename2 = unsafe { cstr_to_string(database_file, "database_file") };
        if let Err(e) = dbloader::obj_to_sqlite(&filename1, &filename2) {
            eprintln!(
                "quick3d: Unable to convert {} to {}: {:?}",
                filename1, filename2, e
            );
        }
    }));
    if result.is_err() {
        eprintln!("quick3d: panic caught in obj2sqlite");
    }
}

#[cfg(not(any(feature = "sqlite", target_arch = "wasm32")))]
#[no_mangle]
/// # Safety
/// Both arguments must point to valid NUL-terminated C strings.
pub unsafe extern "C" fn obj2sqlite(
    wavefront_file: *const libc::c_char,
    database_file: *const libc::c_char,
) {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if wavefront_file.is_null() || database_file.is_null() {
            eprintln!("quick3d: obj2sqlite path pointer must not be null");
            return;
        }
        let filename1 = unsafe { cstr_to_string(wavefront_file, "wavefront_file") };
        let filename2 = unsafe { cstr_to_string(database_file, "database_file") };
        eprintln!(
            "quick3d: Unable to convert {} to {}, the SQLite feature is not enabled.",
            filename1, filename2
        );
    }));
    if result.is_err() {
        eprintln!("quick3d: panic caught in obj2sqlite");
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn scene_with_unindexed_triangles(scene: Scene) -> Scene {
    // Legacy .bin/.bin.gz streams only encode vertex arrays without index buffers,
    // so expand indexed OBJ meshes into triangle lists before saving.
    let meshes = scene
        .meshes
        .into_iter()
        .map(|mut mesh| {
            if !mesh.indices.is_empty() {
                let mut expanded = Vec::with_capacity(mesh.indices.len());
                for &idx in &mesh.indices {
                    if let Some(&v) = mesh.vertices.get(idx as usize) {
                        expanded.push(v);
                    }
                }
                mesh.vertices = expanded;
                mesh.indices.clear();
            }
            mesh
        })
        .collect();
    Scene {
        materials: scene.materials,
        meshes,
        images: scene.images,
    }
}

#[cfg(not(target_arch = "wasm32"))]
unsafe fn convert_obj_file<F>(
    wavefront_file: *const libc::c_char,
    out_file: *const libc::c_char,
    kind: &str,
    save: F,
) where
    F: FnOnce(&Scene, String) -> Result<(), SceneError>,
{
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if wavefront_file.is_null() || out_file.is_null() {
            eprintln!("quick3d: {} path pointer must not be null", kind);
            return;
        }
        let filename = unsafe { cstr_to_string(wavefront_file, "wavefront_file") };
        let out_str = unsafe { cstr_to_string(out_file, "filename") };
        let scene = match Scene::from_obj_file(&filename) {
            Ok(scene) => scene,
            Err(e) => {
                eprintln!("quick3d: Unable to load OBJ file {}: {:?}", filename, e);
                return;
            }
        };
        let legacy_scene = scene_with_unindexed_triangles(scene);
        if let Err(e) = save(&legacy_scene, out_str.clone()) {
            eprintln!("quick3d: Unable to save {} {}: {:?}", kind, out_str, e);
            return;
        }
        println!("Saved {}", out_str);
    }));
    if result.is_err() {
        eprintln!("quick3d: panic caught in convert_obj_file ({})", kind);
    }
}

/// `extern void obj2bin(const char* wavefront, const char* filename);`
#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
/// # Safety
/// Both arguments must point to valid NUL-terminated C strings.
pub unsafe extern "C" fn obj2bin(
    wavefront_file: *const libc::c_char,
    binfile: *const libc::c_char,
) {
    unsafe {
        convert_obj_file(wavefront_file, binfile, "binary file", |scene, path| {
            scene.to_binary_file(path)
        });
    }
}

/// `extern void obj2compressed(const char* wavefront, const char* filename);`
#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
/// # Safety
/// Both arguments must point to valid NUL-terminated C strings.
pub unsafe extern "C" fn obj2compressed(
    wavefront_file: *const libc::c_char,
    binfile: *const libc::c_char,
) {
    unsafe {
        convert_obj_file(
            wavefront_file,
            binfile,
            "compressed binary file",
            |scene, path| scene.to_compressed_binary_file(path),
        );
    }
}

#[cfg(not(target_arch = "wasm32"))]
unsafe fn create_display_ffi(
    screen_width: i32,
    screen_height: i32,
    title: *const libc::c_char,
    visible: bool,
) -> u64 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if title.is_null() {
            eprintln!("quick3d: display title pointer must not be null");
            return 0;
        }
        let window_title = unsafe { cstr_to_string(title, "title") };
        let display = match Display::new(
            screen_width.max(1) as u32,
            screen_height.max(1) as u32,
            &window_title,
            visible,
        ) {
            Ok(display) => display,
            Err(e) => {
                eprintln!("quick3d: Unable to create display: {:?}", e);
                return 0;
            }
        };
        ffi_handles::insert(ffi_handles::DISPLAY, display)
    }))
    .unwrap_or_else(|_| {
        eprintln!("quick3d: panic caught in create_display");
        0
    })
}

#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
/// # Safety
/// `title` must point to a valid NUL-terminated C string.
pub unsafe extern "C" fn create_display(
    screen_width: i32,
    screen_height: i32,
    title: *const libc::c_char,
) -> u64 {
    unsafe { create_display_ffi(screen_width, screen_height, title, true) }
}

#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
/// # Safety
/// `title` must point to a valid NUL-terminated C string.
pub unsafe extern "C" fn create_hidden_display(
    screen_width: i32,
    screen_height: i32,
    title: *const libc::c_char,
) -> u64 {
    unsafe { create_display_ffi(screen_width, screen_height, title, false) }
}

#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
pub extern "C" fn free_display(handle: u64) {
    ffi_handles::remove::<Display>(handle, ffi_handles::DISPLAY);
}

#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
pub extern "C" fn thread_sleep(ms: i32) {
    if ms > 0 {
        std::thread::sleep(Duration::from_millis(ms as u64));
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
pub extern "C" fn thread_yield() {
    std::thread::yield_now();
}

#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
pub extern "C" fn window_hide(handle: u64) {
    ffi_handles::with::<Display, _>(handle, ffi_handles::DISPLAY, |d| {
        d.hide();
    });
}

#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
pub extern "C" fn window_show(handle: u64) {
    ffi_handles::with::<Display, _>(handle, ffi_handles::DISPLAY, |d| {
        d.show();
    });
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;
    use std::path::Path;

    use flate2::read::ZlibDecoder;
    use flate2::write::ZlibEncoder;
    use flate2::Compression;
    use frustum_query::frustum::Frustum;
    use glam::Vec3;
    use winit::event::{ElementState, MouseButton, WindowEvent};

    use crate::camera::Camera;
    use crate::common::calculate_bounding_sphere;
    use crate::input::EventBuffer;
    use crate::objloader::load_obj_scene;
    use crate::renderer::fit_directional_shadow_matrix;
    use crate::scene::{Scene, SceneError};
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
        let decoded_raw =
            Scene::decode_from_reader(&mut Cursor::new(&raw_buf)).expect("binary decode failed");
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
        assert_eq!(
            visible.len(),
            4,
            "all 4 scene meshes should be visible from z=9"
        );

        let mut scratch = crate::scenegraph::CullScratch::default();
        let mut visible_into = Vec::new();
        bvh.collect_visible_into(&graph, &frustum, &mut scratch, &mut visible_into);
        assert_eq!(visible, visible_into);
        bvh.collect_visible_into(&graph, &frustum, &mut scratch, &mut visible_into);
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
        assert_eq!(
            shader.skybox_fragment_spv.first().copied(),
            Some(0x0723_0203)
        );
    }

    #[test]
    fn test_skybox_cube_geometry_valid() {
        let (verts, indices) = crate::renderer::skybox_cube_geometry();
        assert_eq!(verts.len(), 8);
        assert_eq!(indices.len(), 36);
        assert!(indices.iter().all(|&i| (i as usize) < verts.len()));
        assert!(verts.iter().all(|v| v
            .iter()
            .all(|&c| (c - 1.0).abs() < 1e-6 || (c + 1.0).abs() < 1e-6)));
    }

    fn load_obj_if_present_with<'a, F>(path: &'a Path, loader: F) -> Option<Scene>
    where
        F: FnOnce(&'a Path) -> Result<Scene, SceneError>,
    {
        if !path.is_file() {
            return None;
        }
        Some(loader(path).unwrap_or_else(|e| panic!("Unable to load {}: {:?}", path.display(), e)))
    }

    fn load_obj_if_present(path: &Path) -> Option<Scene> {
        load_obj_if_present_with(path, Scene::from_obj_file)
    }

    #[test]
    fn test_load_sdlgl3_wavefront_beach_scene() {
        // models/scene.obj is gitignored and absent in fresh CI checkouts.
        let beach_obj = Path::new("models/scene.obj");
        let Some(scene) = load_obj_if_present(beach_obj) else {
            eprintln!(
                "skipping {} assertions: gitignored asset is absent",
                beach_obj.display()
            );
            return;
        };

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

    #[test]
    fn test_load_obj_if_present_missing_and_tracked_fixture() {
        let missing = Path::new("models/__nonexistent_ci_scene__.obj");
        assert!(load_obj_if_present(missing).is_none());
        assert!(load_obj_if_present_with(missing, |_| {
            unreachable!("loader must not run when OBJ file is absent")
        })
        .is_none());

        let tracked_obj = Path::new("ffi/Lua/models/test.obj");
        assert!(
            tracked_obj.is_file(),
            "expected tracked OBJ fixture at {}",
            tracked_obj.display()
        );
        let scene = load_obj_if_present_with(tracked_obj, load_obj_scene)
            .expect("tracked OBJ fixture should load via load_obj_if_present_with");
        assert_eq!(scene.meshes.len(), 4);
        assert!(scene.meshes.iter().all(|m| !m.indices.is_empty()));
        assert!(scene.meshes.iter().any(|m| m.name == "Torus"));
        assert!(scene.meshes.iter().any(|m| m.name == "Suzanne"));
        assert!(scene.meshes.iter().any(|m| m.name == "Plane"));
        assert!(scene.materials.iter().any(|m| m.name == "Material.001"));
    }

    #[test]
    fn test_ffi_invalid_handles_and_invalid_keycode_safety() {
        use std::ffi::CString;

        assert!(crate::input::display_closed(0));
        assert!(crate::input::events_empty(0));
        crate::input::print_events(0);
        assert!(!crate::input::key_pressed(0, 0));
        assert!(!crate::input::key_released(0, -1));
        assert!(!crate::input::mouse_pressed_left(0));
        assert!(!crate::input::mouse_pressed_right(0));
        assert!(!crate::input::mouse_released_left(0));
        assert!(!crate::input::mouse_released_right(0));
        assert_eq!(crate::input::mouse_moved(0), 0);
        assert!(crate::input::console_is_closed(0));
        assert!(crate::input::read_console_buffer(0).is_null());

        crate::window_hide(0);
        crate::window_show(0);
        let vertex = CString::new("void main() {}").unwrap();
        let fragment = CString::new("void main() {}").unwrap();
        assert!(!unsafe {
            crate::shader::shader_source_is_valid(vertex.as_ptr(), fragment.as_ptr(), 0)
        });

        assert!(crate::input::KeyCode::from_raw(-1).is_none());
        assert!(crate::input::KeyCode::from_raw(149).is_none());
        assert_eq!(
            crate::input::KeyCode::from_raw(crate::input::KeyCode::YEN as i32),
            Some(crate::input::KeyCode::YEN)
        );

        let raw = CString::new("hello").unwrap().into_raw();
        unsafe {
            crate::input::free_console_buffer(raw);
            crate::input::free_console_buffer(std::ptr::null_mut());
        }

        crate::renderer::renderer_set_skybox_enabled(0, true);
        assert!(!crate::renderer::renderer_is_skybox_enabled(0));
        crate::renderer::renderer_set_shadows_enabled(0, true);
        assert!(!crate::renderer::renderer_is_shadows_enabled(0));
        crate::renderer::renderer_set_reflections_enabled(0, true);
        assert!(!crate::renderer::renderer_is_reflections_enabled(0));
        crate::renderer::renderer_set_ray_tracing_enabled(0, true);
        assert!(!crate::renderer::renderer_is_ray_tracing_enabled(0));
        assert!(!crate::renderer::renderer_is_ray_tracing_supported(0));
        crate::renderer::free_renderer(0);
        crate::camera::free_camera(0);
        crate::free_display(0);
        crate::shader::free_shader(0);
        crate::input::free_events(0);
        crate::input::free_mouse(0);
        crate::input::wait_console_quit(0);
    }

    #[test]
    fn test_ffi_camera_look_at_and_set_aspect() {
        let camera = crate::camera::camera_look_at(1280.0, 720.0, 7.2, 4.6, 11.2, 1.0, 1.2, 1.4);
        let expected_dir = (Vec3::new(1.0, 1.2, 1.4) - Vec3::new(7.2, 4.6, 11.2)).normalize();
        let aspect_for = |handle| {
            crate::ffi_handles::with::<crate::camera::Camera, _>(
                handle,
                crate::ffi_handles::CAMERA,
                |camera| {
                    assert!(camera.direction.is_finite());
                    assert!((camera.position - Vec3::new(7.2, 4.6, 11.2)).length() < 1e-5);
                    assert!(camera.direction.dot(expected_dir) > 0.999);
                    camera.projection_matrix[1][1] / camera.projection_matrix[0][0]
                },
            )
            .expect("camera handle should remain valid")
        };

        assert!((aspect_for(camera) - (16.0 / 9.0)).abs() < 1e-4);
        assert_eq!(
            crate::camera::camera_set_aspect(camera, 800.0, 600.0),
            camera
        );
        assert!((aspect_for(camera) - (4.0 / 3.0)).abs() < 1e-4);

        assert_eq!(crate::camera::camera_set_aspect(camera, 0.0, -10.0), camera);
        assert!((aspect_for(camera) - (16.0 / 9.0)).abs() < 1e-4);
        crate::camera::free_camera(camera);
    }

    #[test]
    fn test_ffi_obj2bin_and_obj2compressed_headless() {
        use std::ffi::CString;
        use std::fs;
        use std::path::PathBuf;

        struct TempGuard(PathBuf);
        impl Drop for TempGuard {
            fn drop(&mut self) {
                let _ = fs::remove_file(&self.0);
            }
        }

        let tracked_obj = Path::new("ffi/Lua/models/test.obj");
        assert!(
            tracked_obj.is_file(),
            "expected tracked OBJ fixture at {}",
            tracked_obj.display()
        );

        let pid = std::process::id();
        let bin_guard =
            TempGuard(std::env::temp_dir().join(format!("quick3d_ffi_obj2bin_{}.bin", pid)));
        let gz_guard = TempGuard(
            std::env::temp_dir().join(format!("quick3d_ffi_obj2compressed_{}.bin.gz", pid)),
        );

        let obj_cstr = CString::new(tracked_obj.to_str().unwrap()).unwrap();
        let bin_cstr = CString::new(bin_guard.0.to_str().unwrap()).unwrap();
        let gz_cstr = CString::new(gz_guard.0.to_str().unwrap()).unwrap();

        unsafe {
            crate::obj2bin(obj_cstr.as_ptr(), bin_cstr.as_ptr());
            crate::obj2compressed(obj_cstr.as_ptr(), gz_cstr.as_ptr());
        }

        assert!(bin_guard.0.is_file());
        assert!(gz_guard.0.is_file());

        let decoded_bin = Scene::from_binary_file(bin_guard.0.to_string_lossy().into_owned())
            .expect("from_binary_file should decode obj2bin output");
        let decoded_gz =
            Scene::from_compressed_binary_file(gz_guard.0.to_string_lossy().into_owned())
                .expect("from_compressed_binary_file should decode obj2compressed output");

        assert_eq!(decoded_bin, decoded_gz);
        assert_eq!(decoded_bin.meshes.len(), 4);
        assert!(decoded_bin.meshes.iter().any(|m| m.name == "Torus"));
        assert!(decoded_bin.meshes.iter().any(|m| m.name == "Suzanne"));
        assert!(decoded_bin.meshes.iter().any(|m| m.name == "Plane"));
        assert!(decoded_bin
            .materials
            .iter()
            .any(|m| m.name == "Material.001"));
        assert!(decoded_bin
            .meshes
            .iter()
            .all(|m| !m.vertices.is_empty() && m.vertices.len() % 3 == 0 && m.indices.is_empty()));
    }

    #[test]
    #[should_panic(expected = "file pointer must not be null")]
    fn test_cstr_to_string_null_panics() {
        unsafe {
            let _ = crate::cstr_to_string(std::ptr::null(), "file");
        }
    }

    #[test]
    fn test_quick3d_header_matches_genbind() {
        let generated = include_str!(concat!(env!("OUT_DIR"), "/quick3d.h")).replace("\r\n", "\n");
        let checked_in = include_str!("../quick3d.h").replace("\r\n", "\n");
        assert_eq!(
            checked_in, generated,
            "quick3d.h is out of sync with genbind output in OUT_DIR/quick3d.h; regenerate and copy it to quick3d.h"
        );
    }
}
