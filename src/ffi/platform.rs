// Copyright (C) 2016-2026 Chris Liebert
// C ABI exports for scene format conversion, display lifecycle, window visibility, and thread helpers.

use std::time::Duration;

#[cfg(feature = "sqlite")]
use crate::dbloader;
use crate::display::Display;
use crate::scene::{Scene, SceneError};
use crate::{cstr_to_string, ffi_handles};

#[cfg(feature = "sqlite")]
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

#[cfg(not(feature = "sqlite"))]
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

#[no_mangle]
pub extern "C" fn free_display(handle: u64) {
    ffi_handles::remove::<Display>(handle, ffi_handles::DISPLAY);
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
pub extern "C" fn window_hide(handle: u64) {
    ffi_handles::with::<Display, _>(handle, ffi_handles::DISPLAY, |d| {
        d.hide();
    });
}

#[no_mangle]
pub extern "C" fn window_show(handle: u64) {
    ffi_handles::with::<Display, _>(handle, ffi_handles::DISPLAY, |d| {
        d.show();
    });
}
