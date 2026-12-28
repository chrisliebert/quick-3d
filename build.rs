// Copyright (C) 2016-2026 Chris Liebert

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

enum ShaderCompiler {
    Glslc(PathBuf),
    GlslangValidator(PathBuf),
}

fn find_in_path_or_sdk(name: &str) -> Option<PathBuf> {
    if let Ok(sdk) = env::var("VULKAN_SDK") {
        let exe = if cfg!(windows) {
            format!("{name}.exe")
        } else {
            name.to_string()
        };
        let candidate = Path::new(&sdk).join("Bin").join(&exe);
        if candidate.is_file() {
            return Some(candidate);
        }
        let candidate = Path::new(&sdk).join("bin").join(&exe);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    if let Ok(status) = Command::new(name).arg("--version").output() {
        if status.status.success() {
            return Some(PathBuf::from(name));
        }
    }
    None
}

fn find_shader_compiler() -> ShaderCompiler {
    if let Some(path) = find_in_path_or_sdk("glslc") {
        return ShaderCompiler::Glslc(path);
    }
    if let Some(path) = find_in_path_or_sdk("glslangValidator") {
        return ShaderCompiler::GlslangValidator(path);
    }
    panic!(
        "No GLSL-to-SPIR-V compiler found. Install `glslc` (shaderc / Vulkan SDK) \
         or `glslangValidator` (glslang-tools) and ensure it is on PATH or VULKAN_SDK is set."
    );
}

fn compile_shaders() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let shaders_dir = manifest_dir.join("shaders");
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let out_shaders_dir = out_dir.join("shaders");
    fs::create_dir_all(&out_shaders_dir).expect("failed to create OUT_DIR/shaders");

    println!("cargo:rerun-if-changed={}", shaders_dir.display());
    println!("cargo:rerun-if-env-changed=VULKAN_SDK");
    println!("cargo:rerun-if-env-changed=Q3D_RELAXED_PRECISION");
    let relaxed_precision = env::var("Q3D_RELAXED_PRECISION")
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes"))
        .unwrap_or(false);

    let mut sources: Vec<PathBuf> = fs::read_dir(&shaders_dir)
        .expect("failed to read shaders/")
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|path| {
            matches!(
                path.extension().and_then(|e| e.to_str()),
                Some("vert" | "frag" | "comp")
            )
        })
        .collect();
    sources.sort();

    let compiler = find_shader_compiler();
    for src in sources {
        println!("cargo:rerun-if-changed={}", src.display());
        let file_name = src
            .file_name()
            .and_then(|n| n.to_str())
            .expect("non-UTF-8 shader filename");
        let dst = out_shaders_dir.join(format!("{file_name}.spv"));

        let output = match &compiler {
            ShaderCompiler::Glslc(exe) => {
                let mut cmd = Command::new(exe);
                cmd.arg("--target-env=vulkan1.2");
                if relaxed_precision {
                    cmd.arg("-DQ3D_RELAXED_PRECISION=1");
                }
                cmd.arg(&src).arg("-o").arg(&dst).output()
            }
            ShaderCompiler::GlslangValidator(exe) => {
                let mut cmd = Command::new(exe);
                cmd.arg("-V").arg("--target-env").arg("vulkan1.2");
                if relaxed_precision {
                    cmd.arg("-DQ3D_RELAXED_PRECISION=1");
                }
                cmd.arg(&src).arg("-o").arg(&dst).output()
            }
        }
        .unwrap_or_else(|err| panic!("failed to run shader compiler on {}: {err}", src.display()));

        if !output.status.success() {
            panic!(
                "shader compilation failed for {}:\nstdout:\n{}\nstderr:\n{}",
                src.display(),
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr),
            );
        }
    }
}

fn generate_quick3d_header() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let lib_rs = manifest_dir.join("src").join("lib.rs");
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let out_header = out_dir.join("quick3d.h");

    // Extract KeyCode verbatim from the full pass because key_pressed/key_released
    // intentionally accept libc::c_int in Rust to avoid UB on invalid enum values.
    let full_opts = genbind::HeaderOptions::new().raw(true).features(["sqlite"]);
    let (full_decls, deps) =
        genbind::try_get_c_declarations_with_options_and_deps(&lib_rs, &full_opts)
            .expect("genbind failed to parse src/lib.rs (full pass)");
    for dep in deps {
        println!("cargo:rerun-if-changed={}", dep.display());
    }

    let keycode_enum = full_decls
        .into_iter()
        .find(|d| d.starts_with("typedef enum KeyCode "))
        .expect("genbind did not emit KeyCode enum");

    let exported_opts = genbind::HeaderOptions::new()
        .raw(true)
        .exported_only(true)
        .features(["sqlite"]);
    let exported_decls = genbind::try_get_c_declarations_with_options(&lib_rs, &exported_opts)
        .expect("genbind failed to parse src/lib.rs (exported-only pass)");

    let mut content = String::from(
        "/* Copyright (C) 2016-2026 Chris Liebert */\n\
/*\n\
 * Generated by genbind v0.2.2 from src/lib.rs -- do not edit by hand.\n\
 * Regenerate via `cargo build` and copy target/.../out/quick3d.h to quick3d.h.\n\
 *\n\
 * Intentionally omits C preprocessor directives (#include, #ifndef, #ifdef)\n\
 * so LuaJIT's ffi.cdef() can parse this header directly. C/C++ callers must\n\
 * #include <stdbool.h> and <stdint.h> before \"quick3d.h\" (C++: wrap in extern \"C\").\n\
 *\n\
 * Object handles are nonzero 53-bit, type-tagged, generation-checked IDs, not pointers.\n\
 * They are thread-local and must only be used and released on the creating thread.\n\
 * Raw buffers and C strings remain pointer-based and follow their Rust # Safety contracts.\n\
 */\n\n",
    );

    let mut keycode_inserted = false;
    for decl in exported_decls {
        if !keycode_inserted && decl.starts_with("typedef struct Mouse ") {
            content.push_str(&keycode_enum);
            content.push('\n');
            keycode_inserted = true;
        }
        content.push_str(&decl);
        content.push('\n');
    }
    if !keycode_inserted {
        content.push_str(&keycode_enum);
        content.push('\n');
    }

    fs::write(&out_header, content).expect("failed to write OUT_DIR/quick3d.h");
    let _ = Path::new(&out_header);
}

fn main() {
    generate_quick3d_header();
    compile_shaders();
}
