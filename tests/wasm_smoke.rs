//! Static (headless) smoke checks for the wasm32 export surface.
//!
//! These tests never invoke a browser or the wasm32 toolchain; they assert that
//! the wasm-facing contract in `examples-wasm`, `src/renderer_wasm.rs`, and the
//! root manifest stays aligned so regressions are caught by plain `cargo test`.
//! The optional live browser harness lives in `tests/wasm_browser_smoke.rs`.

use std::fs;
use std::path::{Path, PathBuf};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn read(rel: &str) -> String {
    let path = repo_root().join(rel);
    fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

#[test]
fn manifest_wires_wasm_triangle_example_and_feature() {
    let manifest = read("Cargo.toml");
    assert!(manifest.contains("[[example]]"), "missing example table");
    assert!(
        manifest.contains("name = \"wasm_triangle\""),
        "wasm_triangle example must be declared"
    );
    assert!(
        manifest.contains("path = \"examples-wasm/src/lib.rs\""),
        "wasm_triangle must point at examples-wasm/src/lib.rs"
    );
    assert!(
        manifest.contains("required-features = [\"wasm-export\"]"),
        "wasm_triangle must require the wasm-export feature"
    );
    let feature_line = manifest
        .lines()
        .find(|line| line.trim_start().starts_with("wasm-export ="))
        .expect("wasm-export feature definition");
    for dep in [
        "dep:wasm-bindgen",
        "dep:js-sys",
        "dep:web-sys",
        "dep:console_error_panic_hook",
    ] {
        assert!(
            feature_line.contains(dep),
            "wasm-export must include {dep}: {feature_line}"
        );
    }
}

#[test]
fn lib_gates_wasm_renderer_module_behind_wasm32() {
    let lib = read("src/lib.rs");
    let wasm_mod = lib
        .lines()
        .position(|line| line.trim() == "pub mod renderer_wasm;")
        .expect("pub mod renderer_wasm declaration");
    let lines: Vec<&str> = lib.lines().collect();
    let window = &lines[wasm_mod.saturating_sub(4)..wasm_mod];
    assert!(
        window
            .iter()
            .any(|line| line.contains("#[cfg(target_arch = \"wasm32\")]")),
        "renderer_wasm must be gated to wasm32 builds: {window:?}"
    );
}

#[test]
fn wasm_example_exports_bindgen_contract() {
    let wasm_src = read("examples-wasm/src/lib.rs");
    for needle in [
        "#[wasm_bindgen(js_name = describeScene)]",
        "pub fn describe_scene() -> String",
        "pub fn start(canvas_id: &str) -> Result<(), JsValue>",
        "console_error_panic_hook::set_once()",
        "web_sys::window()",
        "get_element_by_id(canvas_id)",
        "dyn_into::<web_sys::HtmlCanvasElement>()",
        "get_context(\"webgl2\")",
        "dyn_into::<web_sys::WebGl2RenderingContext>()",
        "draw_arrays(",
        "compile_shader(",
        "link_program(",
    ] {
        assert!(
            wasm_src.contains(needle),
            "examples-wasm/src/lib.rs missing contract item: {needle}"
        );
    }
    for err in [
        "no global window",
        "no document",
        "canvas element not found",
        "WebGL2 is not supported in this browser",
        "create_buffer failed",
        "create_program failed",
    ] {
        assert!(
            wasm_src.contains(err),
            "examples-wasm/src/lib.rs missing error path: {err}"
        );
    }
}

#[test]
fn wasm_web_page_imports_pkg_and_calls_entry_points() {
    let page = read("examples-wasm/web/index.html");
    assert!(page.contains("type=\"module\""));
    assert!(page.contains("init from \"./pkg/quick3d_wasm_example.js\""));
    assert!(page.contains("start(\"scene\")"));
    assert!(page.contains("window.describeScene()"));
    assert!(page.contains("<canvas id=\"scene\">"));
}

#[test]
fn renderer_wasm_exposes_wasm_safe_api_names() {
    let src = read("src/renderer/wasm.rs");
    for name in [
        "pub struct OverlayVertex",
        "pub struct OverlayBatch",
        "pub struct RenderStats",
        "pub reflections_pass_rendered: bool",
        "pub ray_tracing_active: bool",
        "pub enum RendererError",
        "pub fn fit_directional_shadow_matrix",
        "pub enum TextureColorSpace",
        "pub struct ResolvedMaterial",
    ] {
        assert!(
            src.contains(name),
            "src/renderer/wasm.rs missing wasm-safe API item: {name}"
        );
    }
}

#[test]
fn camera_public_api_is_available_to_wasm_builds() {
    let camera = read("src/platform/camera.rs");
    // Camera::new and Camera::set_aspect are inherent methods on the non-FFI
    // portion of the module and must not be compiled only for native targets.
    let new_pos = camera
        .lines()
        .position(|line| line.trim().starts_with("pub fn new("))
        .expect("Camera::new");
    let aspect_pos = camera
        .lines()
        .position(|line| line.trim().starts_with("pub fn set_aspect("))
        .expect("Camera::set_aspect");
    let lines: Vec<&str> = camera.lines().collect();
    for (label, idx) in [("Camera::new", new_pos), ("Camera::set_aspect", aspect_pos)] {
        let window = &lines[idx.saturating_sub(2)..idx];
        assert!(
            !window
                .iter()
                .any(|line| line.contains("not(target_arch = \"wasm32\")")),
            "{label} must stay available to wasm32 builds"
        );
    }
}

#[test]
fn wasm_workflow_builds_library_and_example_for_wasm32() {
    let workflow = read(".github/workflows/wasm.yml");
    assert!(workflow
        .contains("cargo check --lib --target wasm32-unknown-unknown --no-default-features"));
    assert!(workflow.contains(
        "cargo build --example wasm_triangle --release --target wasm32-unknown-unknown --features wasm-export --no-default-features"
    ));
    assert!(workflow.contains(
        "wasm-bindgen target/wasm32-unknown-unknown/release/examples/wasm_triangle.wasm"
    ));
}

#[test]
fn wasm_browser_harness_file_present() {
    let harness = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/wasm_browser_smoke.rs");
    assert!(
        harness.is_file(),
        "expected optional browser harness at {}",
        harness.display()
    );
    let text = fs::read_to_string(&harness).expect("read wasm_browser_smoke.rs");
    assert!(text.contains("QUICK3D_REQUIRE_WASM_BROWSER"));
    assert!(text.contains("--headless=new"));
}
