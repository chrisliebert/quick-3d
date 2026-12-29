// Copyright(C) 2016-2026 Chris Liebert
// C ABI exports for Renderer creation, runtime controls, dynamic scene mutation, and picking.

use std::cell::Cell;

use glam::{Mat4, Vec3};

use crate::camera::Camera;
use crate::common::{AlphaMode, VertexSkinInfluence, MAX_SKIN_JOINTS, SKIN_INFLUENCES_PER_VERTEX};
#[cfg(feature = "sqlite")]
use crate::dbloader::DBLoader;
use crate::display::Display;
use crate::renderer::{
    MaterialDesc, MaterialId, MeshId, PassNode, PostPass, ReflectionProbeId, Renderer,
    RendererError, TextureColorSpace, TextureId,
};
use crate::scene::Scene;
use crate::shader::Shader;

const BACKEND_AUTO: libc::c_int = 0;
const BACKEND_VULKAN: libc::c_int = 1;
const BACKEND_METAL: libc::c_int = 2;
const BACKEND_WEBGPU: libc::c_int = 3;

thread_local! {
    static PREFERRED_BACKEND: Cell<libc::c_int> = const { Cell::new(BACKEND_AUTO) };
}

fn create_renderer_with_preferred_backend(
    display: &Display,
    scene: Scene,
) -> Result<Renderer, RendererError> {
    let preferred = PREFERRED_BACKEND.with(Cell::get);
    #[cfg(feature = "webgpu")]
    if preferred == BACKEND_WEBGPU {
        return pollster::block_on(Renderer::new_webgpu(display, scene));
    }
    let _ = preferred;
    Renderer::new(display, scene)
}

// ---------------------------------------------------------------------------
// C FFI exports
// ---------------------------------------------------------------------------

macro_rules! ffi_ref {
    ($ty:ty, $kind:expr, $handle:expr) => {
        crate::ffi_handles::get_ptr::<$ty>($handle, $kind).map(|ptr| unsafe { &*ptr })
    };
}

macro_rules! ffi_mut {
    ($ty:ty, $kind:expr, $handle:expr) => {
        crate::ffi_handles::get_mut_ptr::<$ty>($handle, $kind).map(|ptr| unsafe { &mut *ptr })
    };
}

#[cfg(feature = "sqlite")]
#[no_mangle]
pub extern "C" fn create_renderer_from_db_loader(dbloader: u64, display: u64) -> u64 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let (Some(dbloader), Some(display)) = (
            crate::ffi_handles::get_ptr::<DBLoader>(dbloader, crate::ffi_handles::DB_LOADER),
            crate::ffi_handles::get_ptr::<Display>(display, crate::ffi_handles::DISPLAY),
        ) else {
            return 0;
        };
        let dbloader = unsafe { &*dbloader };
        let display = unsafe { &*display };
        let scene = match dbloader.load_scene() {
            Ok(scene) => scene,
            Err(e) => {
                eprintln!("quick3d: Unable to load scene from SQLite: {:?}", e);
                return 0;
            }
        };
        let renderer = match create_renderer_with_preferred_backend(display, scene) {
            Ok(renderer) => renderer,
            Err(e) => {
                eprintln!("quick3d: Unable to create renderer: {:?}", e);
                return 0;
            }
        };
        crate::ffi_handles::insert(crate::ffi_handles::RENDERER, renderer)
    }))
    .unwrap_or_else(|_| {
        eprintln!("quick3d: panic caught in create_renderer_from_db_loader");
        0
    })
}

#[cfg(not(feature = "sqlite"))]
#[no_mangle]
pub extern "C" fn create_renderer_from_db_loader(_dbloader: u64, _display: u64) -> u64 {
    eprintln!("quick3d: The SQLite feature is not enabled");
    0
}

unsafe fn renderer_from_scene_file<F>(
    file: *const libc::c_char,
    display_handle: u64,
    kind: &str,
    load: F,
) -> u64
where
    F: FnOnce(String) -> Result<Scene, crate::scene::SceneError>,
{
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let Some(display) =
            crate::ffi_handles::get_ptr::<Display>(display_handle, crate::ffi_handles::DISPLAY)
        else {
            return 0;
        };
        if file.is_null() {
            eprintln!("quick3d: {} file pointer must not be null", kind);
            return 0;
        }
        let display = unsafe { &*display };
        let filename = unsafe { crate::cstr_to_string(file, "file") };
        let scene = match load(filename.clone()) {
            Ok(scene) => scene,
            Err(e) => {
                eprintln!("quick3d: Unable to load {} {}: {:?}", kind, filename, e);
                return 0;
            }
        };
        let renderer = match create_renderer_with_preferred_backend(display, scene) {
            Ok(renderer) => renderer,
            Err(e) => {
                eprintln!("quick3d: Unable to create renderer: {:?}", e);
                return 0;
            }
        };
        crate::ffi_handles::insert(crate::ffi_handles::RENDERER, renderer)
    }))
    .unwrap_or_else(|_| {
        eprintln!("quick3d: panic caught in renderer_from_scene_file ({})", kind);
        0
    })
}

#[no_mangle]
/// # Safety
/// `file` must point to a valid NUL-terminated C string.
pub unsafe extern "C" fn create_renderer_from_compressed_binary(
    file: *const libc::c_char,
    display: u64,
) -> u64 {
    unsafe {
        renderer_from_scene_file(
            file,
            display,
            "compressed binary file",
            Scene::from_compressed_binary_file,
        )
    }
}

#[no_mangle]
/// # Safety
/// `file` must point to a valid NUL-terminated C string.
pub unsafe extern "C" fn create_renderer_from_binary(
    file: *const libc::c_char,
    display: u64,
) -> u64 {
    unsafe { renderer_from_scene_file(file, display, "binary file", Scene::from_binary_file) }
}

/// `extern Renderer create_renderer_from_obj(const char* filename, Display display);`
#[no_mangle]
/// # Safety
/// `file` must point to a valid NUL-terminated C string.
pub unsafe extern "C" fn create_renderer_from_obj(file: *const libc::c_char, display: u64) -> u64 {
    unsafe { renderer_from_scene_file(file, display, "OBJ file", Scene::from_obj_file) }
}

/// `extern void renderer_set_skybox_enabled(Renderer renderer, bool enabled);`
#[no_mangle]
pub extern "C" fn renderer_set_skybox_enabled(renderer: u64, enabled: bool) {
    if let Some(renderer) = ffi_ref!(Renderer, crate::ffi_handles::RENDERER, renderer) {
        renderer.set_skybox_enabled(enabled);
    }
}

/// `extern bool renderer_is_skybox_enabled(Renderer renderer);`
#[no_mangle]
pub extern "C" fn renderer_is_skybox_enabled(renderer: u64) -> bool {
    crate::ffi_handles::with(
        renderer,
        crate::ffi_handles::RENDERER,
        Renderer::is_skybox_enabled,
    )
    .unwrap_or(false)
}

/// `extern void renderer_set_shadows_enabled(Renderer renderer, bool enabled);`
#[no_mangle]
pub extern "C" fn renderer_set_shadows_enabled(renderer: u64, enabled: bool) {
    if let Some(renderer) = ffi_ref!(Renderer, crate::ffi_handles::RENDERER, renderer) {
        renderer.set_shadows_enabled(enabled);
    }
}

/// `extern bool renderer_is_shadows_enabled(Renderer renderer);`
#[no_mangle]
pub extern "C" fn renderer_is_shadows_enabled(renderer: u64) -> bool {
    crate::ffi_handles::with(
        renderer,
        crate::ffi_handles::RENDERER,
        Renderer::is_shadows_enabled,
    )
    .unwrap_or(false)
}

/// `extern void renderer_set_reflections_enabled(Renderer renderer, bool enabled);`
#[no_mangle]
pub extern "C" fn renderer_set_reflections_enabled(renderer: u64, enabled: bool) {
    if let Some(renderer) = ffi_ref!(Renderer, crate::ffi_handles::RENDERER, renderer) {
        renderer.set_reflections_enabled(enabled);
    }
}

/// `extern bool renderer_is_reflections_enabled(Renderer renderer);`
#[no_mangle]
pub extern "C" fn renderer_is_reflections_enabled(renderer: u64) -> bool {
    crate::ffi_handles::with(
        renderer,
        crate::ffi_handles::RENDERER,
        Renderer::is_reflections_enabled,
    )
    .unwrap_or(false)
}

/// `extern void renderer_set_ray_tracing_enabled(Renderer renderer, bool enabled);`
#[no_mangle]
pub extern "C" fn renderer_set_ray_tracing_enabled(renderer: u64, enabled: bool) {
    if let Some(renderer) = ffi_ref!(Renderer, crate::ffi_handles::RENDERER, renderer) {
        renderer.set_ray_tracing_enabled(enabled);
    }
}

/// `extern bool renderer_is_ray_tracing_enabled(Renderer renderer);`
#[no_mangle]
pub extern "C" fn renderer_is_ray_tracing_enabled(renderer: u64) -> bool {
    crate::ffi_handles::with(
        renderer,
        crate::ffi_handles::RENDERER,
        Renderer::is_ray_tracing_enabled,
    )
    .unwrap_or(false)
}

/// `extern void renderer_set_local_lights_enabled(Renderer renderer, bool enabled);`
#[no_mangle]
pub extern "C" fn renderer_set_local_lights_enabled(renderer: u64, enabled: bool) {
    if let Some(renderer) = ffi_ref!(Renderer, crate::ffi_handles::RENDERER, renderer) {
        renderer.set_local_lights_enabled(enabled);
    }
}

/// `extern bool renderer_is_local_lights_enabled(Renderer renderer);`
#[no_mangle]
pub extern "C" fn renderer_is_local_lights_enabled(renderer: u64) -> bool {
    crate::ffi_handles::with(
        renderer,
        crate::ffi_handles::RENDERER,
        Renderer::is_local_lights_enabled,
    )
    .unwrap_or(false)
}

/// `extern int renderer_add_point_light(Renderer renderer, float x, float y, float z, float r, float g, float b, float intensity, float range);`
/// Returns the light id (>= 0) or -1 when the light array is full.
#[no_mangle]
pub extern "C" fn renderer_add_point_light(
    renderer: u64,
    x: libc::c_float,
    y: libc::c_float,
    z: libc::c_float,
    r: libc::c_float,
    g: libc::c_float,
    b: libc::c_float,
    intensity: libc::c_float,
    range: libc::c_float,
) -> libc::c_int {
    match ffi_ref!(Renderer, crate::ffi_handles::RENDERER, renderer) {
        Some(renderer) => renderer
            .add_point_light(Vec3::new(x, y, z), [r, g, b], intensity, range)
            .map_or(-1, |id| id as libc::c_int),
        None => -1,
    }
}

/// `extern int renderer_add_spot_light(Renderer renderer, float x, float y, float z, float r, float g, float b, float intensity, float range, float dx, float dy, float dz, float inner_cone, float outer_cone);`
/// Returns the light id (>= 0) or -1 when the light array is full.
#[no_mangle]
pub extern "C" fn renderer_add_spot_light(
    renderer: u64,
    x: libc::c_float,
    y: libc::c_float,
    z: libc::c_float,
    r: libc::c_float,
    g: libc::c_float,
    b: libc::c_float,
    intensity: libc::c_float,
    range: libc::c_float,
    dx: libc::c_float,
    dy: libc::c_float,
    dz: libc::c_float,
    inner_cone: libc::c_float,
    outer_cone: libc::c_float,
) -> libc::c_int {
    match ffi_ref!(Renderer, crate::ffi_handles::RENDERER, renderer) {
        Some(renderer) => renderer
            .add_spot_light(
                Vec3::new(x, y, z),
                [r, g, b],
                intensity,
                range,
                Vec3::new(dx, dy, dz),
                inner_cone,
                outer_cone,
            )
            .map_or(-1, |id| id as libc::c_int),
        None => -1,
    }
}

/// `extern bool renderer_remove_light(Renderer renderer, int light_id);`
#[no_mangle]
pub extern "C" fn renderer_remove_light(renderer: u64, light_id: libc::c_int) -> bool {
    match ffi_ref!(Renderer, crate::ffi_handles::RENDERER, renderer) {
        Some(renderer) if light_id >= 0 => renderer.remove_light(light_id as usize),
        _ => false,
    }
}

/// `extern bool renderer_set_light_transform(Renderer renderer, int light_id, float x, float y, float z, float dx, float dy, float dz);`
#[no_mangle]
pub extern "C" fn renderer_set_light_transform(
    renderer: u64,
    light_id: libc::c_int,
    x: libc::c_float,
    y: libc::c_float,
    z: libc::c_float,
    dx: libc::c_float,
    dy: libc::c_float,
    dz: libc::c_float,
) -> bool {
    match ffi_ref!(Renderer, crate::ffi_handles::RENDERER, renderer) {
        Some(renderer) if light_id >= 0 => renderer.set_light_transform(
            light_id as usize,
            Vec3::new(x, y, z),
            Vec3::new(dx, dy, dz),
        ),
        _ => false,
    }
}

/// `extern int renderer_light_count(Renderer renderer);`
#[no_mangle]
pub extern "C" fn renderer_light_count(renderer: u64) -> libc::c_int {
    match ffi_ref!(Renderer, crate::ffi_handles::RENDERER, renderer) {
        Some(renderer) => renderer.light_count() as libc::c_int,
        None => -1,
    }
}

/// `extern void renderer_set_shadow_cascades(Renderer renderer, int cascades);`
#[no_mangle]
pub extern "C" fn renderer_set_shadow_cascades(renderer: u64, cascades: libc::c_int) {
    if let Some(renderer) = ffi_ref!(Renderer, crate::ffi_handles::RENDERER, renderer) {
        renderer.set_shadow_cascades(cascades.max(1) as u32);
    }
}

/// `extern int renderer_shadow_cascade_count(Renderer renderer);`
#[no_mangle]
pub extern "C" fn renderer_shadow_cascade_count(renderer: u64) -> libc::c_int {
    match ffi_ref!(Renderer, crate::ffi_handles::RENDERER, renderer) {
        Some(renderer) => renderer.shadow_cascade_count() as libc::c_int,
        None => -1,
    }
}

/// `extern void renderer_set_tonemapping_enabled(Renderer renderer, bool enabled);`
#[no_mangle]
pub extern "C" fn renderer_set_tonemapping_enabled(renderer: u64, enabled: bool) {
    if let Some(renderer) = ffi_ref!(Renderer, crate::ffi_handles::RENDERER, renderer) {
        renderer.set_tonemapping_enabled(enabled);
    }
}

/// `extern bool renderer_is_tonemapping_enabled(Renderer renderer);`
#[no_mangle]
pub extern "C" fn renderer_is_tonemapping_enabled(renderer: u64) -> bool {
    crate::ffi_handles::with(
        renderer,
        crate::ffi_handles::RENDERER,
        Renderer::is_tonemapping_enabled,
    )
    .unwrap_or(false)
}

/// `extern void renderer_set_post_chain(Renderer renderer, const char* passes);`
///
/// `passes` is a comma-separated ordered list of pass names (`lit`, `ssr`,
/// `bloom`, `tonemap`, `ui`). Unknown names are ignored, `lit` is always
/// included, and an empty/NULL string restores the default chain (B-091).
#[no_mangle]
/// # Safety
/// `passes` must be NULL or point to a valid NUL-terminated C string.
pub unsafe extern "C" fn renderer_set_post_chain(
    renderer: u64,
    passes: *const libc::c_char,
) {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if let Some(renderer) = ffi_ref!(Renderer, crate::ffi_handles::RENDERER, renderer) {
            if passes.is_null() {
                renderer.set_post_chain(&[]);
                return;
            }
            let names = unsafe { crate::cstr_to_string(passes, "passes") };
            let chain: Vec<PassNode> = names
                .split(',')
                .filter_map(PostPass::from_name)
                .map(PassNode::new)
                .collect();
            renderer.set_post_chain(&chain);
        }
    }));
    if result.is_err() {
        eprintln!("quick3d: panic caught in renderer_set_post_chain");
    }
}

/// `extern bool renderer_set_post_pass_enabled(Renderer renderer, const char* pass, bool enabled);`
#[no_mangle]
/// # Safety
/// `pass` must point to a valid NUL-terminated C string.
pub unsafe extern "C" fn renderer_set_post_pass_enabled(
    renderer: u64,
    pass: *const libc::c_char,
    enabled: bool,
) -> bool {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if pass.is_null() {
            return false;
        }
        let Some(name) = PostPass::from_name(&unsafe { crate::cstr_to_string(pass, "pass") }) else {
            return false;
        };
        crate::ffi_handles::with(renderer, crate::ffi_handles::RENDERER, |r: &Renderer| {
            r.set_post_pass_enabled(name, enabled)
        })
        .unwrap_or(false)
    }))
    .unwrap_or_else(|_| {
        eprintln!("quick3d: panic caught in renderer_set_post_pass_enabled");
        false
    })
}

/// `extern bool renderer_is_post_pass_enabled(Renderer renderer, const char* pass);`
#[no_mangle]
/// # Safety
/// `pass` must point to a valid NUL-terminated C string.
pub unsafe extern "C" fn renderer_is_post_pass_enabled(
    renderer: u64,
    pass: *const libc::c_char,
) -> bool {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if pass.is_null() {
            return false;
        }
        let Some(name) = PostPass::from_name(&unsafe { crate::cstr_to_string(pass, "pass") }) else {
            return false;
        };
        crate::ffi_handles::with(renderer, crate::ffi_handles::RENDERER, |r: &Renderer| {
            r.is_post_pass_enabled(name)
        })
        .unwrap_or(false)
    }))
    .unwrap_or_else(|_| {
        eprintln!("quick3d: panic caught in renderer_is_post_pass_enabled");
        false
    })
}

/// `extern int renderer_post_pass_count(Renderer renderer);`
///
/// Number of compositor passes that ran in the last frame (B-091).
#[no_mangle]
pub extern "C" fn renderer_post_pass_count(renderer: u64) -> libc::c_int {
    crate::ffi_handles::with(renderer, crate::ffi_handles::RENDERER, |r: &Renderer| {
        r.stats().post_passes.len() as libc::c_int
    })
    .unwrap_or(0)
}

/// `extern int renderer_add_reflection_probe(Renderer renderer, float x, float y, float z, float radius);`
/// Returns the probe id (>= 0) or -1 on failure.
#[no_mangle]
pub extern "C" fn renderer_add_reflection_probe(
    renderer: u64,
    x: libc::c_float,
    y: libc::c_float,
    z: libc::c_float,
    radius: libc::c_float,
) -> libc::c_int {
    match ffi_ref!(Renderer, crate::ffi_handles::RENDERER, renderer) {
        Some(renderer) => renderer
            .add_reflection_probe(Vec3::new(x, y, z), radius)
            .map_or(-1, |id| id.index() as libc::c_int),
        None => -1,
    }
}

/// `extern bool renderer_remove_reflection_probe(Renderer renderer, int probe_id);`
#[no_mangle]
pub extern "C" fn renderer_remove_reflection_probe(renderer: u64, probe_id: libc::c_int) -> bool {
    match ffi_ref!(Renderer, crate::ffi_handles::RENDERER, renderer) {
        Some(renderer) if probe_id >= 0 => {
            renderer.remove_reflection_probe(ReflectionProbeId(probe_id as usize))
        }
        _ => false,
    }
}

/// `extern bool renderer_bake_reflection_probes(Renderer renderer, unsigned long long shader, unsigned long long camera);`
#[no_mangle]
pub extern "C" fn renderer_bake_reflection_probes(renderer: u64, shader: u64, camera: u64) -> bool {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let (Some(renderer), Some(shader), Some(camera)) = (
            ffi_ref!(Renderer, crate::ffi_handles::RENDERER, renderer),
            ffi_ref!(Shader, crate::ffi_handles::SHADER, shader),
            ffi_ref!(Camera, crate::ffi_handles::CAMERA, camera),
        ) else {
            return false;
        };
        renderer.bake_reflection_probes(shader, camera).is_ok()
    }))
    .unwrap_or_else(|_| {
        eprintln!("quick3d: panic caught in renderer_bake_reflection_probes");
        false
    })
}

/// `extern int renderer_reflection_probe_count(Renderer renderer);`
#[no_mangle]
pub extern "C" fn renderer_reflection_probe_count(renderer: u64) -> libc::c_int {
    match ffi_ref!(Renderer, crate::ffi_handles::RENDERER, renderer) {
        Some(renderer) => renderer.stats().reflection_probes as libc::c_int,
        None => -1,
    }
}

/// `extern void renderer_set_auto_instancing_enabled(Renderer renderer, bool enabled);`
#[no_mangle]
pub extern "C" fn renderer_set_auto_instancing_enabled(renderer: u64, enabled: bool) {
    if let Some(renderer) = ffi_ref!(Renderer, crate::ffi_handles::RENDERER, renderer) {
        renderer.set_auto_instancing_enabled(enabled);
    }
}

/// `extern bool renderer_is_auto_instancing_enabled(Renderer renderer);`
#[no_mangle]
pub extern "C" fn renderer_is_auto_instancing_enabled(renderer: u64) -> bool {
    crate::ffi_handles::with(
        renderer,
        crate::ffi_handles::RENDERER,
        Renderer::is_auto_instancing_enabled,
    )
    .unwrap_or(false)
}

/// `extern void renderer_set_forward_plus_enabled(Renderer renderer, bool enabled);`
#[no_mangle]
pub extern "C" fn renderer_set_forward_plus_enabled(renderer: u64, enabled: bool) {
    if let Some(renderer) = ffi_ref!(Renderer, crate::ffi_handles::RENDERER, renderer) {
        renderer.set_forward_plus_enabled(enabled);
    }
}

/// `extern bool renderer_is_forward_plus_enabled(Renderer renderer);`
#[no_mangle]
pub extern "C" fn renderer_is_forward_plus_enabled(renderer: u64) -> bool {
    crate::ffi_handles::with(
        renderer,
        crate::ffi_handles::RENDERER,
        Renderer::is_forward_plus_enabled,
    )
    .unwrap_or(false)
}

/// `extern void renderer_set_oit_enabled(unsigned long long renderer, bool enabled);`
#[no_mangle]
pub extern "C" fn renderer_set_oit_enabled(renderer: u64, enabled: bool) {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if let Some(renderer) = ffi_ref!(Renderer, crate::ffi_handles::RENDERER, renderer) {
            renderer.set_oit_enabled(enabled);
        }
    }));
    if result.is_err() {
        eprintln!("quick3d: panic caught in renderer_set_oit_enabled");
    }
}

/// `extern bool renderer_is_oit_enabled(unsigned long long renderer);`
#[no_mangle]
pub extern "C" fn renderer_is_oit_enabled(renderer: u64) -> bool {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        crate::ffi_handles::with(
            renderer,
            crate::ffi_handles::RENDERER,
            Renderer::is_oit_enabled,
        )
        .unwrap_or(false)
    }))
    .unwrap_or_else(|_| {
        eprintln!("quick3d: panic caught in renderer_is_oit_enabled");
        false
    })
}

/// `extern void renderer_set_local_light_shadows_enabled(unsigned long long renderer, bool enabled);`
#[no_mangle]
pub extern "C" fn renderer_set_local_light_shadows_enabled(renderer: u64, enabled: bool) {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if let Some(renderer) = ffi_ref!(Renderer, crate::ffi_handles::RENDERER, renderer) {
            renderer.set_local_light_shadows_enabled(enabled);
        }
    }));
    if result.is_err() {
        eprintln!("quick3d: panic caught in renderer_set_local_light_shadows_enabled");
    }
}

/// `extern bool renderer_is_local_light_shadows_enabled(unsigned long long renderer);`
#[no_mangle]
pub extern "C" fn renderer_is_local_light_shadows_enabled(renderer: u64) -> bool {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        crate::ffi_handles::with(
            renderer,
            crate::ffi_handles::RENDERER,
            Renderer::is_local_light_shadows_enabled,
        )
        .unwrap_or(false)
    }))
    .unwrap_or_else(|_| {
        eprintln!("quick3d: panic caught in renderer_is_local_light_shadows_enabled");
        false
    })
}

/// Writes `(cached_entries, hits, misses)` for the shader permutation cache to each non-null
/// output pointer. Returns `true` if `renderer` is a live handle.
#[no_mangle]
/// # Safety
/// Each non-null output pointer must point to a writable `unsigned long long`.
pub unsafe extern "C" fn renderer_shader_permutation_cache_stats(
    renderer: u64,
    out_entries: *mut u64,
    out_hits: *mut u64,
    out_misses: *mut u64,
) -> bool {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let Some(renderer) = (ffi_ref!(Renderer, crate::ffi_handles::RENDERER, renderer)) else {
            return false;
        };
        let (entries, hits, misses) = renderer.shader_permutation_cache_stats();
        if !out_entries.is_null() {
            unsafe { *out_entries = entries as u64 };
        }
        if !out_hits.is_null() {
            unsafe { *out_hits = hits };
        }
        if !out_misses.is_null() {
            unsafe { *out_misses = misses };
        }
        true
    }))
    .unwrap_or_else(|_| {
        eprintln!("quick3d: panic caught in renderer_shader_permutation_cache_stats");
        false
    })
}

/// `extern bool renderer_is_ray_tracing_supported(Renderer renderer);
#[no_mangle]
pub extern "C" fn renderer_is_ray_tracing_supported(renderer: u64) -> bool {
    crate::ffi_handles::with(
        renderer,
        crate::ffi_handles::RENDERER,
        Renderer::is_ray_tracing_supported,
    )
    .unwrap_or(false)
}

/// Returns `true` when this library build includes the optional `webgpu` backend (`B-170`).
///
/// `extern bool renderer_is_webgpu_available(void);`
#[no_mangle]
pub extern "C" fn renderer_is_webgpu_available() -> bool {
    std::panic::catch_unwind(|| cfg!(feature = "webgpu")).unwrap_or_else(|_| {
        eprintln!("quick3d: panic caught in renderer_is_webgpu_available");
        false
    })
}

/// Sets the thread-local preferred backend used by `create_renderer_from_*` constructors (`B-170`).
///
/// Values: `0 = Auto` (platform default), `1 = Vulkan`, `2 = Metal`, `3 = WebGPU`.
/// Returns `true` when `backend` is valid and compiled/supported on this platform;
/// otherwise returns `false` without changing the current preference.
#[no_mangle]
pub extern "C" fn renderer_set_preferred_backend(backend: libc::c_int) -> bool {
    std::panic::catch_unwind(|| {
        let supported = match backend {
            BACKEND_AUTO => true,
            BACKEND_VULKAN => cfg!(not(target_os = "macos")),
            BACKEND_METAL => cfg!(target_os = "macos"),
            BACKEND_WEBGPU => cfg!(feature = "webgpu"),
            _ => false,
        };
        if supported {
            PREFERRED_BACKEND.with(|p| p.set(backend));
        }
        supported
    })
    .unwrap_or_else(|_| {
        eprintln!("quick3d: panic caught in renderer_set_preferred_backend");
        false
    })
}

/// Returns the thread-local preferred backend (`0 = Auto`, `1 = Vulkan`, `2 = Metal`, `3 = WebGPU`).
#[no_mangle]
pub extern "C" fn renderer_preferred_backend() -> libc::c_int {
    std::panic::catch_unwind(|| PREFERRED_BACKEND.with(Cell::get)).unwrap_or_else(|_| {
        eprintln!("quick3d: panic caught in renderer_preferred_backend");
        BACKEND_AUTO
    })
}

/// Returns the active backend kind for a live renderer handle:
/// `0 = Unknown/Invalid`, `1 = Vulkan`, `2 = Metal`, `3 = WebGPU` (`B-170`).
#[no_mangle]
pub extern "C" fn renderer_backend_kind(renderer: u64) -> libc::c_int {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        crate::ffi_handles::with(renderer, crate::ffi_handles::RENDERER, |r: &Renderer| {
            match r.backend_name() {
                "vulkan" => BACKEND_VULKAN,
                "metal" => BACKEND_METAL,
                "webgpu" => BACKEND_WEBGPU,
                _ => BACKEND_AUTO,
            }
        })
        .unwrap_or(BACKEND_AUTO)
    }))
    .unwrap_or_else(|_| {
        eprintln!("quick3d: panic caught in renderer_backend_kind");
        BACKEND_AUTO
    })
}

/// Returns `true` when the live renderer is running on a downlevel adapter lacking compute or
/// storage buffers (`B-170`). Returns `false` if `renderer` is invalid.
#[no_mangle]
pub extern "C" fn renderer_is_downlevel(renderer: u64) -> bool {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        crate::ffi_handles::with(renderer, crate::ffi_handles::RENDERER, |r: &Renderer| {
            r.capabilities().is_downlevel()
        })
        .unwrap_or(false)
    }))
    .unwrap_or_else(|_| {
        eprintln!("quick3d: panic caught in renderer_is_downlevel");
        false
    })
}

/// Returns `true` when the underlying GPU device has been lost (`B-170`).
/// Returns `false` if `renderer` is invalid.
#[no_mangle]
pub extern "C" fn renderer_is_device_lost(renderer: u64) -> bool {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        crate::ffi_handles::with(
            renderer,
            crate::ffi_handles::RENDERER,
            Renderer::is_device_lost,
        )
        .unwrap_or(false)
    }))
    .unwrap_or_else(|_| {
        eprintln!("quick3d: panic caught in renderer_is_device_lost");
        false
    })
}

/// Writes portable `BackendCapabilities` fields to each non-null output pointer (`B-170`).
/// Returns `true` if `renderer` is a live handle, or `false` on invalid handle/panic.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
/// # Safety
/// Each non-null output pointer must point to a writable value of its declared type.
pub unsafe extern "C" fn renderer_get_capabilities(
    renderer: u64,
    out_compute: *mut bool,
    out_storage_buffers: *mut bool,
    out_float16: *mut bool,
    out_float32_filterable: *mut bool,
    out_multi_draw_indirect: *mut bool,
    out_draw_indirect_count: *mut bool,
    out_max_anisotropy: *mut libc::c_float,
    out_max_sample_count: *mut libc::c_int,
    out_max_storage_buffer_binding_size: *mut u64,
    out_max_storage_buffers_per_shader_stage: *mut libc::c_int,
    out_max_texture_dimension_2d: *mut libc::c_int,
    out_ray_tracing_supported: *mut bool,
    out_is_downlevel: *mut bool,
) -> bool {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let Some(renderer) = (ffi_ref!(Renderer, crate::ffi_handles::RENDERER, renderer)) else {
            return false;
        };
        let caps = renderer.capabilities();
        if !out_compute.is_null() {
            unsafe { *out_compute = caps.compute };
        }
        if !out_storage_buffers.is_null() {
            unsafe { *out_storage_buffers = caps.storage_buffers };
        }
        if !out_float16.is_null() {
            unsafe { *out_float16 = caps.float16 };
        }
        if !out_float32_filterable.is_null() {
            unsafe { *out_float32_filterable = caps.float32_filterable };
        }
        if !out_multi_draw_indirect.is_null() {
            unsafe { *out_multi_draw_indirect = caps.multi_draw_indirect };
        }
        if !out_draw_indirect_count.is_null() {
            unsafe { *out_draw_indirect_count = caps.draw_indirect_count };
        }
        if !out_max_anisotropy.is_null() {
            unsafe { *out_max_anisotropy = caps.max_anisotropy };
        }
        if !out_max_sample_count.is_null() {
            unsafe {
                *out_max_sample_count =
                    caps.max_sample_count.min(libc::c_int::MAX as u32) as libc::c_int
            };
        }
        if !out_max_storage_buffer_binding_size.is_null() {
            unsafe { *out_max_storage_buffer_binding_size = caps.max_storage_buffer_binding_size };
        }
        if !out_max_storage_buffers_per_shader_stage.is_null() {
            unsafe {
                *out_max_storage_buffers_per_shader_stage = caps
                    .max_storage_buffers_per_shader_stage
                    .min(libc::c_int::MAX as u32)
                    as libc::c_int
            };
        }
        if !out_max_texture_dimension_2d.is_null() {
            unsafe {
                *out_max_texture_dimension_2d =
                    caps.max_texture_dimension_2d.min(libc::c_int::MAX as u32) as libc::c_int
            };
        }
        if !out_ray_tracing_supported.is_null() {
            unsafe { *out_ray_tracing_supported = caps.ray_tracing_supported };
        }
        if !out_is_downlevel.is_null() {
            unsafe { *out_is_downlevel = caps.is_downlevel() };
        }
        true
    }))
    .unwrap_or_else(|_| {
        eprintln!("quick3d: panic caught in renderer_get_capabilities");
        false
    })
}

#[inline]
fn opt_texture_id(index: libc::c_int, generation: libc::c_int) -> Option<TextureId> {
    if index < 0 || generation < 0 {
        None
    } else {
        Some(TextureId {
            index: index as u32,
            generation: generation as u32,
        })
    }
}

#[inline]
fn opt_material_id(index: libc::c_int, generation: libc::c_int) -> Option<MaterialId> {
    if index < 0 || generation < 0 {
        None
    } else {
        Some(MaterialId {
            index: index as u32,
            generation: generation as u32,
        })
    }
}

#[inline]
fn opt_mesh_id(index: libc::c_int, generation: libc::c_int) -> Option<MeshId> {
    if index < 0 || generation < 0 {
        None
    } else {
        Some(MeshId {
            index: index as u32,
            generation: generation as u32,
        })
    }
}

#[inline]
fn decode_alpha_mode(alpha_mode: libc::c_int, alpha_cutoff: libc::c_float) -> AlphaMode {
    match alpha_mode {
        1 => AlphaMode::Mask(alpha_cutoff),
        2 => AlphaMode::Blend,
        _ => AlphaMode::Opaque,
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn build_material_desc_from_ffi(
    name: *const libc::c_char,
    diffuse_r: libc::c_float,
    diffuse_g: libc::c_float,
    diffuse_b: libc::c_float,
    metallic_factor: libc::c_float,
    roughness_factor: libc::c_float,
    opacity: libc::c_float,
    alpha_mode: libc::c_int,
    alpha_cutoff: libc::c_float,
    uv_scale_x: libc::c_float,
    uv_scale_y: libc::c_float,
    uv_offset_x: libc::c_float,
    uv_offset_y: libc::c_float,
    albedo_idx: libc::c_int,
    albedo_gen: libc::c_int,
    normal_idx: libc::c_int,
    normal_gen: libc::c_int,
    rough_idx: libc::c_int,
    rough_gen: libc::c_int,
    metal_idx: libc::c_int,
    metal_gen: libc::c_int,
) -> MaterialDesc {
    let name_str = if name.is_null() {
        String::new()
    } else {
        unsafe { crate::cstr_to_string(name, "name") }
    };
    MaterialDesc {
        name: name_str,
        diffuse: [diffuse_r, diffuse_g, diffuse_b],
        albedo_texture: opt_texture_id(albedo_idx, albedo_gen),
        normal_texture: opt_texture_id(normal_idx, normal_gen),
        roughness_texture: opt_texture_id(rough_idx, rough_gen),
        metallic_texture: opt_texture_id(metal_idx, metal_gen),
        height_texture: None,
        parallax_enabled: false,
        metallic_factor,
        roughness_factor,
        opacity,
        alpha_mode: decode_alpha_mode(alpha_mode, alpha_cutoff),
        double_sided: false,
        uv_scale: [uv_scale_x, uv_scale_y],
        uv_offset: [uv_offset_x, uv_offset_y],
        emissive_factor: [0.0, 0.0, 0.0],
        emissive_texture: None,
        ao_texture: None,
        unlit: false,
        clearcoat_factor: 0.0,
        clearcoat_roughness: 0.0,
        clearcoat_normal_texture: None,
        sheen_color: [0.0, 0.0, 0.0],
        sheen_roughness: 0.0,
        transmission_factor: 0.0,
        ior: crate::common::DEFAULT_IOR,
    }
}

/// Upload an RGBA8 GPU texture (`linear = false` for sRGB albedo, `linear = true` for
/// linear normal/roughness/metallic maps). Returns the texture slot index (`>= 0`) and
/// writes its generation to `out_generation` if non-null, or returns `-1` on error.
#[no_mangle]
/// # Safety
/// `name` must be a valid C string if non-null. `rgba` must reference `width * height * 4`
/// readable bytes. `out_generation` must be writable when non-null.
pub unsafe extern "C" fn renderer_upload_texture(
    renderer: u64,
    name: *const libc::c_char,
    rgba: *const libc::c_void,
    width: libc::c_int,
    height: libc::c_int,
    linear: bool,
    out_generation: *mut libc::c_int,
) -> libc::c_int {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let Some(renderer) = (ffi_mut!(Renderer, crate::ffi_handles::RENDERER, renderer)) else {
            return -1;
        };
        if rgba.is_null() || width <= 0 || height <= 0 {
            return -1;
        }
        let Some(byte_len) = (width as usize)
            .checked_mul(height as usize)
            .and_then(|px| px.checked_mul(4))
        else {
            return -1;
        };
        let name_str = if name.is_null() {
            String::new()
        } else {
            unsafe { crate::cstr_to_string(name, "name") }
        };
        let pixels = unsafe { std::slice::from_raw_parts(rgba.cast::<u8>(), byte_len) };
        let color_space = if linear {
            TextureColorSpace::Linear
        } else {
            TextureColorSpace::Srgb
        };
        match renderer.upload_texture_with_color_space(
            name_str,
            pixels,
            width as u32,
            height as u32,
            color_space,
        ) {
            Ok(id) => {
                if !out_generation.is_null() {
                    unsafe { *out_generation = id.generation() as libc::c_int };
                }
                id.index() as libc::c_int
            }
            Err(_) => -1,
        }
    }))
    .unwrap_or_else(|_| {
        eprintln!("quick3d: panic caught in renderer_upload_texture");
        -1
    })
}

/// Remove a dynamically uploaded texture by generational handle. Returns `true` on success.
#[no_mangle]
pub extern "C" fn renderer_remove_texture(
    renderer: u64,
    index: libc::c_int,
    generation: libc::c_int,
) -> bool {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let Some(renderer) = (ffi_mut!(Renderer, crate::ffi_handles::RENDERER, renderer)) else {
            return false;
        };
        let Some(id) = opt_texture_id(index, generation) else {
            return false;
        };
        renderer.remove_texture(id).is_ok()
    }))
    .unwrap_or_else(|_| {
        eprintln!("quick3d: panic caught in renderer_remove_texture");
        false
    })
}

/// Register a runtime PBR material. `alpha_mode`: `0 = Opaque`, `1 = Mask`, `2 = Blend`.
/// Texture indices `< 0` mean no texture bound for that slot.
/// Returns the material slot index (`>= 0`) and writes its generation to `out_generation`, or `-1` on error.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
/// # Safety
/// `name` must be a valid C string if non-null. `out_generation` must be writable when non-null.
pub unsafe extern "C" fn renderer_add_material(
    renderer: u64,
    name: *const libc::c_char,
    diffuse_r: libc::c_float,
    diffuse_g: libc::c_float,
    diffuse_b: libc::c_float,
    metallic_factor: libc::c_float,
    roughness_factor: libc::c_float,
    opacity: libc::c_float,
    alpha_mode: libc::c_int,
    alpha_cutoff: libc::c_float,
    uv_scale_x: libc::c_float,
    uv_scale_y: libc::c_float,
    uv_offset_x: libc::c_float,
    uv_offset_y: libc::c_float,
    albedo_idx: libc::c_int,
    albedo_gen: libc::c_int,
    normal_idx: libc::c_int,
    normal_gen: libc::c_int,
    rough_idx: libc::c_int,
    rough_gen: libc::c_int,
    metal_idx: libc::c_int,
    metal_gen: libc::c_int,
    out_generation: *mut libc::c_int,
) -> libc::c_int {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let Some(renderer) = (ffi_mut!(Renderer, crate::ffi_handles::RENDERER, renderer)) else {
            return -1;
        };
        let desc = unsafe {
            build_material_desc_from_ffi(
                name,
                diffuse_r,
                diffuse_g,
                diffuse_b,
                metallic_factor,
                roughness_factor,
                opacity,
                alpha_mode,
                alpha_cutoff,
                uv_scale_x,
                uv_scale_y,
                uv_offset_x,
                uv_offset_y,
                albedo_idx,
                albedo_gen,
                normal_idx,
                normal_gen,
                rough_idx,
                rough_gen,
                metal_idx,
                metal_gen,
            )
        };
        match renderer.add_material(desc) {
            Ok(id) => {
                if !out_generation.is_null() {
                    unsafe { *out_generation = id.generation() as libc::c_int };
                }
                id.index() as libc::c_int
            }
            Err(_) => -1,
        }
    }))
    .unwrap_or_else(|_| {
        eprintln!("quick3d: panic caught in renderer_add_material");
        -1
    })
}

/// Update an existing live PBR material in place. Returns `true` on success.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
/// # Safety
/// `name` must be a valid C string if non-null.
pub unsafe extern "C" fn renderer_update_material(
    renderer: u64,
    id_index: libc::c_int,
    id_generation: libc::c_int,
    name: *const libc::c_char,
    diffuse_r: libc::c_float,
    diffuse_g: libc::c_float,
    diffuse_b: libc::c_float,
    metallic_factor: libc::c_float,
    roughness_factor: libc::c_float,
    opacity: libc::c_float,
    alpha_mode: libc::c_int,
    alpha_cutoff: libc::c_float,
    uv_scale_x: libc::c_float,
    uv_scale_y: libc::c_float,
    uv_offset_x: libc::c_float,
    uv_offset_y: libc::c_float,
    albedo_idx: libc::c_int,
    albedo_gen: libc::c_int,
    normal_idx: libc::c_int,
    normal_gen: libc::c_int,
    rough_idx: libc::c_int,
    rough_gen: libc::c_int,
    metal_idx: libc::c_int,
    metal_gen: libc::c_int,
) -> bool {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let Some(renderer) = (ffi_mut!(Renderer, crate::ffi_handles::RENDERER, renderer)) else {
            return false;
        };
        let Some(id) = opt_material_id(id_index, id_generation) else {
            return false;
        };
        let desc = unsafe {
            build_material_desc_from_ffi(
                name,
                diffuse_r,
                diffuse_g,
                diffuse_b,
                metallic_factor,
                roughness_factor,
                opacity,
                alpha_mode,
                alpha_cutoff,
                uv_scale_x,
                uv_scale_y,
                uv_offset_x,
                uv_offset_y,
                albedo_idx,
                albedo_gen,
                normal_idx,
                normal_gen,
                rough_idx,
                rough_gen,
                metal_idx,
                metal_gen,
            )
        };
        renderer.update_material(id, desc).is_ok()
    }))
    .unwrap_or_else(|_| {
        eprintln!("quick3d: panic caught in renderer_update_material");
        false
    })
}

/// Remove a live PBR material by generational handle. Returns `true` on success.
#[no_mangle]
pub extern "C" fn renderer_remove_material(
    renderer: u64,
    index: libc::c_int,
    generation: libc::c_int,
) -> bool {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let Some(renderer) = (ffi_mut!(Renderer, crate::ffi_handles::RENDERER, renderer)) else {
            return false;
        };
        let Some(id) = opt_material_id(index, generation) else {
            return false;
        };
        renderer.remove_material(id).is_ok()
    }))
    .unwrap_or_else(|_| {
        eprintln!("quick3d: panic caught in renderer_remove_material");
        false
    })
}

/// Look up a live PBR material by name. Returns its slot index (`>= 0`) and writes
/// its generation to `out_generation` if non-null, or returns `-1` if not found.
#[no_mangle]
/// # Safety
/// `name` must be a valid C string when non-null. `out_generation` must be writable when non-null.
pub unsafe extern "C" fn renderer_material_id_by_name(
    renderer: u64,
    name: *const libc::c_char,
    out_generation: *mut libc::c_int,
) -> libc::c_int {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let Some(renderer) = (ffi_ref!(Renderer, crate::ffi_handles::RENDERER, renderer)) else {
            return -1;
        };
        if name.is_null() {
            return -1;
        }
        let name_str = unsafe { crate::cstr_to_string(name, "name") };
        match renderer.material_id_by_name(&name_str) {
            Some(id) => {
                if !out_generation.is_null() {
                    unsafe { *out_generation = id.generation() as libc::c_int };
                }
                id.index() as libc::c_int
            }
            None => -1,
        }
    }))
    .unwrap_or_else(|_| {
        eprintln!("quick3d: panic caught in renderer_material_id_by_name");
        -1
    })
}

/// Assign a runtime PBR material to a live mesh. Pass `mat_index < 0` to clear.
#[no_mangle]
pub extern "C" fn renderer_set_mesh_material(
    renderer: u64,
    mesh_index: libc::c_int,
    mesh_gen: libc::c_int,
    mat_index: libc::c_int,
    mat_gen: libc::c_int,
) -> bool {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let Some(renderer) = (ffi_mut!(Renderer, crate::ffi_handles::RENDERER, renderer)) else {
            return false;
        };
        let Some(mesh_id) = opt_mesh_id(mesh_index, mesh_gen) else {
            return false;
        };
        let mat_id = opt_material_id(mat_index, mat_gen);
        renderer.set_mesh_material(mesh_id, mat_id).is_ok()
    }))
    .unwrap_or_else(|_| {
        eprintln!("quick3d: panic caught in renderer_set_mesh_material");
        false
    })
}

/// Look up a live mesh by name. Returns its slot index (`>= 0`) and writes its
/// generation to `out_generation` if non-null, or returns `-1` if not found.
#[no_mangle]
/// # Safety
/// `name` must be a valid C string when non-null. `out_generation` must be writable when non-null.
pub unsafe extern "C" fn renderer_mesh_id_by_name(
    renderer: u64,
    name: *const libc::c_char,
    out_generation: *mut libc::c_int,
) -> libc::c_int {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let Some(renderer) = (ffi_ref!(Renderer, crate::ffi_handles::RENDERER, renderer)) else {
            return -1;
        };
        if name.is_null() {
            return -1;
        }
        let name_str = unsafe { crate::cstr_to_string(name, "name") };
        match renderer.mesh_id_by_name(&name_str) {
            Some(id) => {
                if !out_generation.is_null() {
                    unsafe { *out_generation = id.generation() as libc::c_int };
                }
                id.index() as libc::c_int
            }
            None => -1,
        }
    }))
    .unwrap_or_else(|_| {
        eprintln!("quick3d: panic caught in renderer_mesh_id_by_name");
        -1
    })
}

/// Update a live mesh's transform from 16 column-major floats. Returns `true` on success.
#[no_mangle]
/// # Safety
/// `matrix_col_major` must point to 16 readable floats.
pub unsafe extern "C" fn renderer_set_mesh_transform(
    renderer: u64,
    mesh_index: libc::c_int,
    mesh_gen: libc::c_int,
    matrix_col_major: *const libc::c_float,
) -> bool {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let Some(renderer) = (ffi_mut!(Renderer, crate::ffi_handles::RENDERER, renderer)) else {
            return false;
        };
        let Some(mesh_id) = opt_mesh_id(mesh_index, mesh_gen) else {
            return false;
        };
        if matrix_col_major.is_null() {
            return false;
        }
        let slice = unsafe { std::slice::from_raw_parts(matrix_col_major, 16) };
        let mat = Mat4::from_cols_slice(slice);
        renderer.set_mesh_transform(mesh_id, mat).is_ok()
    }))
    .unwrap_or_else(|_| {
        eprintln!("quick3d: panic caught in renderer_set_mesh_transform");
        false
    })
}

/// Remove a live mesh by generational handle. Returns `true` on success.
#[no_mangle]
pub extern "C" fn renderer_remove_mesh(
    renderer: u64,
    mesh_index: libc::c_int,
    mesh_gen: libc::c_int,
) -> bool {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let Some(renderer) = (ffi_mut!(Renderer, crate::ffi_handles::RENDERER, renderer)) else {
            return false;
        };
        let Some(mesh_id) = opt_mesh_id(mesh_index, mesh_gen) else {
            return false;
        };
        renderer.remove_mesh(mesh_id).is_ok()
    }))
    .unwrap_or_else(|_| {
        eprintln!("quick3d: panic caught in renderer_remove_mesh");
        false
    })
}

/// Set hardware instancing transforms (`instance_count` × 16 column-major floats).
/// Passing `instance_count == 0` clears custom instances. Returns `true` on success.
#[no_mangle]
/// # Safety
/// For positive `instance_count`, `matrices_col_major` must point to `instance_count * 16`
/// readable floats.
pub unsafe extern "C" fn renderer_set_mesh_instances(
    renderer: u64,
    mesh_index: libc::c_int,
    mesh_gen: libc::c_int,
    matrices_col_major: *const libc::c_float,
    instance_count: libc::c_int,
) -> bool {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let Some(renderer) = (ffi_mut!(Renderer, crate::ffi_handles::RENDERER, renderer)) else {
            return false;
        };
        let Some(mesh_id) = opt_mesh_id(mesh_index, mesh_gen) else {
            return false;
        };
        if instance_count < 0 {
            return false;
        }
        if instance_count == 0 {
            return renderer.clear_mesh_instances(mesh_id).is_ok();
        }
        if matrices_col_major.is_null() {
            return false;
        }
        let Some(total_floats) = (instance_count as usize).checked_mul(16) else {
            return false;
        };
        let raw = unsafe { std::slice::from_raw_parts(matrices_col_major, total_floats) };
        let transforms: Vec<Mat4> = raw.chunks_exact(16).map(Mat4::from_cols_slice).collect();
        renderer.set_mesh_instances(mesh_id, &transforms).is_ok()
    }))
    .unwrap_or_else(|_| {
        eprintln!("quick3d: panic caught in renderer_set_mesh_instances");
        false
    })
}

/// Clear custom hardware instances from a live mesh. Returns `true` on success.
#[no_mangle]
pub extern "C" fn renderer_clear_mesh_instances(
    renderer: u64,
    mesh_index: libc::c_int,
    mesh_gen: libc::c_int,
) -> bool {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let Some(renderer) = (ffi_mut!(Renderer, crate::ffi_handles::RENDERER, renderer)) else {
            return false;
        };
        let Some(mesh_id) = opt_mesh_id(mesh_index, mesh_gen) else {
            return false;
        };
        renderer.clear_mesh_instances(mesh_id).is_ok()
    }))
    .unwrap_or_else(|_| {
        eprintln!("quick3d: panic caught in renderer_clear_mesh_instances");
        false
    })
}

/// Return the active instance count for a live mesh (`1` if non-instanced, `-1` if stale).
#[no_mangle]
pub extern "C" fn renderer_mesh_instance_count(
    renderer: u64,
    mesh_index: libc::c_int,
    mesh_gen: libc::c_int,
) -> libc::c_int {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let Some(renderer) = (ffi_ref!(Renderer, crate::ffi_handles::RENDERER, renderer)) else {
            return -1;
        };
        let Some(mesh_id) = opt_mesh_id(mesh_index, mesh_gen) else {
            return -1;
        };
        renderer
            .mesh_instance_count(mesh_id)
            .map(|c| c as libc::c_int)
            .unwrap_or(-1)
    }))
    .unwrap_or_else(|_| {
        eprintln!("quick3d: panic caught in renderer_mesh_instance_count");
        -1
    })
}

/// Upload or replace per-vertex 4-bone skeletal skinning influences for a live mesh (`B-096`).
/// Parallel arrays hold `vertex_count * 4` joint indices (`unsigned short`) and weights (`float`).
/// Passing `vertex_count == 0` clears skinning (pointers may be NULL). Returns `true` on success.
#[no_mangle]
/// # Safety
/// For positive `vertex_count`, `joints_u16` must point to `vertex_count * 4` readable
/// `unsigned short` values and `weights_f32` must point to `vertex_count * 4` readable floats.
pub unsafe extern "C" fn renderer_set_mesh_skin_influences(
    renderer: u64,
    mesh_index: libc::c_int,
    mesh_gen: libc::c_int,
    joints_u16: *const libc::c_ushort,
    weights_f32: *const libc::c_float,
    vertex_count: libc::c_int,
) -> bool {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let Some(renderer) = (ffi_mut!(Renderer, crate::ffi_handles::RENDERER, renderer)) else {
            return false;
        };
        let Some(mesh_id) = opt_mesh_id(mesh_index, mesh_gen) else {
            return false;
        };
        if vertex_count < 0 {
            return false;
        }
        if vertex_count == 0 {
            return renderer.clear_mesh_skin_influences(mesh_id).is_ok();
        }
        if joints_u16.is_null() || weights_f32.is_null() {
            return false;
        }
        let Some(total_elems) = (vertex_count as usize).checked_mul(SKIN_INFLUENCES_PER_VERTEX)
        else {
            return false;
        };
        let joints_raw = unsafe { std::slice::from_raw_parts(joints_u16, total_elems) };
        let weights_raw = unsafe { std::slice::from_raw_parts(weights_f32, total_elems) };
        let influences: Vec<VertexSkinInfluence> = joints_raw
            .chunks_exact(SKIN_INFLUENCES_PER_VERTEX)
            .zip(weights_raw.chunks_exact(SKIN_INFLUENCES_PER_VERTEX))
            .map(|(j, w)| VertexSkinInfluence {
                joints: [j[0], j[1], j[2], j[3]],
                weights: [w[0], w[1], w[2], w[3]],
            })
            .collect();
        renderer
            .set_mesh_skin_influences(mesh_id, &influences)
            .is_ok()
    }))
    .unwrap_or_else(|_| {
        eprintln!("quick3d: panic caught in renderer_set_mesh_skin_influences");
        false
    })
}

/// Clear skeletal skinning influences from a live mesh. Returns `true` on success.
#[no_mangle]
pub extern "C" fn renderer_clear_mesh_skin_influences(
    renderer: u64,
    mesh_index: libc::c_int,
    mesh_gen: libc::c_int,
) -> bool {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let Some(renderer) = (ffi_mut!(Renderer, crate::ffi_handles::RENDERER, renderer)) else {
            return false;
        };
        let Some(mesh_id) = opt_mesh_id(mesh_index, mesh_gen) else {
            return false;
        };
        renderer.clear_mesh_skin_influences(mesh_id).is_ok()
    }))
    .unwrap_or_else(|_| {
        eprintln!("quick3d: panic caught in renderer_clear_mesh_skin_influences");
        false
    })
}

/// Select which skin palette slot (`0`, `1`, ...) a live skinned mesh reads from (`B-096`).
/// Returns `true` on success.
#[no_mangle]
pub extern "C" fn renderer_set_mesh_skin_index(
    renderer: u64,
    mesh_index: libc::c_int,
    mesh_gen: libc::c_int,
    skin_index: libc::c_int,
) -> bool {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let Some(renderer) = (ffi_mut!(Renderer, crate::ffi_handles::RENDERER, renderer)) else {
            return false;
        };
        let Some(mesh_id) = opt_mesh_id(mesh_index, mesh_gen) else {
            return false;
        };
        if skin_index < 0 {
            return false;
        }
        renderer
            .set_mesh_skin_index(mesh_id, skin_index as usize)
            .is_ok()
    }))
    .unwrap_or_else(|_| {
        eprintln!("quick3d: panic caught in renderer_set_mesh_skin_index");
        false
    })
}

/// Upload the joint matrix palette (`joint_count` × 16 column-major floats, max 128 joints)
/// for `skin_index`. Passing `joint_count == 0` clears the palette slot. Returns `true` on success.
#[no_mangle]
/// # Safety
/// For positive `joint_count`, `matrices_col_major` must point to `joint_count * 16`
/// readable floats.
pub unsafe extern "C" fn renderer_set_skin_palette(
    renderer: u64,
    skin_index: libc::c_int,
    matrices_col_major: *const libc::c_float,
    joint_count: libc::c_int,
) -> bool {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let Some(renderer) = (ffi_mut!(Renderer, crate::ffi_handles::RENDERER, renderer)) else {
            return false;
        };
        if skin_index < 0 || joint_count < 0 {
            return false;
        }
        if joint_count == 0 {
            return renderer.clear_skin_palette(skin_index as usize).is_ok();
        }
        if (joint_count as usize) > MAX_SKIN_JOINTS || matrices_col_major.is_null() {
            return false;
        }
        let Some(total_floats) = (joint_count as usize).checked_mul(16) else {
            return false;
        };
        let raw = unsafe { std::slice::from_raw_parts(matrices_col_major, total_floats) };
        let matrices: Vec<Mat4> = raw.chunks_exact(16).map(Mat4::from_cols_slice).collect();
        renderer
            .set_skin_palette(skin_index as usize, &matrices)
            .is_ok()
    }))
    .unwrap_or_else(|_| {
        eprintln!("quick3d: panic caught in renderer_set_skin_palette");
        false
    })
}

/// Clear a skin palette slot (reverts meshes referencing it to unskinned fallback).
/// Returns `true` on success.
#[no_mangle]
pub extern "C" fn renderer_clear_skin_palette(
    renderer: u64,
    skin_index: libc::c_int,
) -> bool {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let Some(renderer) = (ffi_mut!(Renderer, crate::ffi_handles::RENDERER, renderer)) else {
            return false;
        };
        if skin_index < 0 {
            return false;
        }
        renderer.clear_skin_palette(skin_index as usize).is_ok()
    }))
    .unwrap_or_else(|_| {
        eprintln!("quick3d: panic caught in renderer_clear_skin_palette");
        false
    })
}

/// Clear any active editor overlay batch.
#[no_mangle]
pub extern "C" fn renderer_clear_overlay(renderer: u64) {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if let Some(renderer) = ffi_ref!(Renderer, crate::ffi_handles::RENDERER, renderer) {
            renderer.clear_overlay();
        }
    }));
    if result.is_err() {
        eprintln!("quick3d: panic caught in renderer_clear_overlay");
    }
}

/// Cast a picking ray through normalized device coordinates `(ndc_x, ndc_y)` in `[-1, 1]`.
/// Returns the hit mesh slot index (`>= 0`) and writes generation/distance to the optional
/// out pointers, or returns `-1` on miss.
#[no_mangle]
/// # Safety
/// Each non-null output pointer must point to a writable value of its declared type.
pub unsafe extern "C" fn renderer_pick_ray(
    renderer: u64,
    camera: u64,
    ndc_x: libc::c_float,
    ndc_y: libc::c_float,
    out_mesh_gen: *mut libc::c_int,
    out_distance: *mut libc::c_float,
) -> libc::c_int {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let (Some(renderer), Some(camera)) = (
            ffi_ref!(Renderer, crate::ffi_handles::RENDERER, renderer),
            ffi_ref!(Camera, crate::ffi_handles::CAMERA, camera),
        ) else {
            return -1;
        };
        match renderer.pick_ray(camera, ndc_x, ndc_y) {
            Some((mesh_id, hit)) => {
                if !out_mesh_gen.is_null() {
                    unsafe { *out_mesh_gen = mesh_id.generation() as libc::c_int };
                }
                if !out_distance.is_null() {
                    unsafe { *out_distance = hit.distance };
                }
                mesh_id.index() as libc::c_int
            }
            None => -1,
        }
    }))
    .unwrap_or_else(|_| {
        eprintln!("quick3d: panic caught in renderer_pick_ray");
        -1
    })
}

/// Resize the renderer swapchain/surface to `(width, height)`. Returns `true` if resized.
#[no_mangle]
pub extern "C" fn renderer_resize(renderer: u64, width: libc::c_int, height: libc::c_int) -> bool {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let Some(renderer) = (ffi_ref!(Renderer, crate::ffi_handles::RENDERER, renderer)) else {
            return false;
        };
        if width <= 0 || height <= 0 {
            return false;
        }
        renderer
            .resize(width as u32, height as u32)
            .unwrap_or(false)
    }))
    .unwrap_or_else(|_| {
        eprintln!("quick3d: panic caught in renderer_resize");
        false
    })
}

/// Render a frame using an explicit pixel extent `(width, height)`. Returns `true` on success.
#[no_mangle]
pub extern "C" fn renderer_render_with_extent(
    renderer: u64,
    shader: u64,
    camera: u64,
    width: libc::c_int,
    height: libc::c_int,
) -> bool {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let (Some(renderer), Some(shader), Some(camera)) = (
            ffi_ref!(Renderer, crate::ffi_handles::RENDERER, renderer),
            ffi_ref!(Shader, crate::ffi_handles::SHADER, shader),
            ffi_ref!(Camera, crate::ffi_handles::CAMERA, camera),
        ) else {
            return false;
        };
        if width <= 0 || height <= 0 {
            return false;
        }
        renderer
            .render_with_extent(shader, camera, width as u32, height as u32)
            .is_ok()
    }))
    .unwrap_or_else(|_| {
        eprintln!("quick3d: panic caught in renderer_render_with_extent");
        false
    })
}

#[no_mangle]
pub extern "C" fn free_renderer(handle: u64) {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        crate::ffi_handles::remove::<Renderer>(handle, crate::ffi_handles::RENDERER);
    }));
    if result.is_err() {
        eprintln!("quick3d: panic caught in free_renderer");
    }
}

#[no_mangle]
pub extern "C" fn render(renderer: u64, shader: u64, camera: u64, display: u64) {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let (Some(renderer), Some(shader), Some(camera), Some(display)) = (
            ffi_ref!(Renderer, crate::ffi_handles::RENDERER, renderer),
            ffi_ref!(Shader, crate::ffi_handles::SHADER, shader),
            ffi_ref!(Camera, crate::ffi_handles::CAMERA, camera),
            ffi_ref!(Display, crate::ffi_handles::DISPLAY, display),
        ) else {
            return;
        };
        if let Err(e) = renderer.render(display, shader, camera) {
            eprintln!("quick3d: Vulkan render failed: {:?}", e);
        }
    }));
    if result.is_err() {
        eprintln!("quick3d: panic caught in render");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backend_preference_and_invalid_handle_queries() {
        assert_eq!(renderer_is_webgpu_available(), cfg!(feature = "webgpu"));

        let initial = renderer_preferred_backend();
        assert!(renderer_set_preferred_backend(BACKEND_AUTO));
        assert_eq!(renderer_preferred_backend(), BACKEND_AUTO);

        assert!(!renderer_set_preferred_backend(-1));
        assert!(!renderer_set_preferred_backend(99));
        assert_eq!(renderer_preferred_backend(), BACKEND_AUTO);

        assert_eq!(
            renderer_set_preferred_backend(BACKEND_WEBGPU),
            cfg!(feature = "webgpu")
        );
        if cfg!(feature = "webgpu") {
            assert_eq!(renderer_preferred_backend(), BACKEND_WEBGPU);
        } else {
            assert_eq!(renderer_preferred_backend(), BACKEND_AUTO);
        }

        let _ = renderer_set_preferred_backend(initial);

        for invalid in [0u64, 1, u64::MAX] {
            assert_eq!(renderer_backend_kind(invalid), BACKEND_AUTO);
            assert!(!renderer_is_downlevel(invalid));
            assert!(!renderer_is_device_lost(invalid));
            let mut compute = true;
            let mut downlevel = true;
            let mut max_tex = 1234;
            unsafe {
                assert!(!renderer_get_capabilities(
                    invalid,
                    &mut compute,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    &mut max_tex,
                    std::ptr::null_mut(),
                    &mut downlevel,
                ));
            }
            assert!(compute);
            assert!(downlevel);
            assert_eq!(max_tex, 1234);
        }
    }
}
