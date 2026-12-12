// Copyright (C) 2016-2026 Chris Liebert

extern crate cmake;

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn cmake_path(path: &Path) -> String {
    let raw = path.to_string_lossy();
    let stripped = raw.strip_prefix(r"\\?\").unwrap_or(&raw);
    stripped.replace('\\', "/")
}

fn find_swig() -> Option<String> {
    if let Some(explicit) = env::var_os("SWIG_EXECUTABLE") {
        let candidate = explicit.to_string_lossy().into_owned();
        if !candidate.trim().is_empty()
            && Command::new(&candidate)
                .arg("-version")
                .output()
                .map(|o| o.status.success())
                .unwrap_or(false)
        {
            return Some(candidate);
        }
    }

    if Command::new("swig")
        .arg("-version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
    {
        return Some(String::from("swig"));
    }

    None
}

fn has_jni_headers(jdk_home: &Path) -> bool {
    jdk_home.join("include").join("jni.h").is_file()
}

fn find_java_home() -> Option<PathBuf> {
    if let Some(explicit) = env::var_os("JAVA_HOME") {
        let candidate = PathBuf::from(explicit);
        if has_jni_headers(&candidate) {
            return Some(candidate);
        }
    }

    let javac_name = if cfg!(target_os = "windows") {
        "javac.exe"
    } else {
        "javac"
    };

    if let Some(path_var) = env::var_os("PATH") {
        for dir in env::split_paths(&path_var) {
            let javac_path = dir.join(javac_name);
            if javac_path.is_file() {
                if let Ok(resolved) = javac_path.canonicalize() {
                    if let Some(jdk_home) = resolved.parent().and_then(Path::parent) {
                        if has_jni_headers(jdk_home) {
                            return Some(jdk_home.to_path_buf());
                        }
                    }
                }
                if let Some(jdk_home) = dir.parent() {
                    if has_jni_headers(jdk_home) {
                        return Some(jdk_home.to_path_buf());
                    }
                }
            }
        }
    }

    None
}

fn has_cmake() -> bool {
    Command::new("cmake")
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

fn main() {
    println!("cargo:rerun-if-changed=../../quick3d.h");
    println!("cargo:rerun-if-changed=../../quick3d.i");
    println!("cargo:rerun-if-changed=../../src/lib.rs");
    println!("cargo:rerun-if-changed=wrapper/CMakeLists.txt");
    println!("cargo:rerun-if-changed=build.gradle");
    println!("cargo:rerun-if-changed=src/main/java/Camera.java");
    println!("cargo:rerun-if-changed=src/main/java/Display.java");
    println!("cargo:rerun-if-changed=src/main/java/EventBuffer.java");
    println!("cargo:rerun-if-changed=src/main/java/Example.java");
    println!("cargo:rerun-if-changed=src/main/java/Quick3DNativeWrapper.java");
    println!("cargo:rerun-if-changed=src/main/java/Quick3DThread.java");
    println!("cargo:rerun-if-changed=src/main/java/Renderer.java");
    println!("cargo:rerun-if-changed=src/main/java/Shader.java");
    println!("cargo:rerun-if-changed=src/main/java/ShaderDebuggerFrame.java");
    println!("cargo:rerun-if-changed=src/test/java/Quick3DTests.java");
    println!("cargo:rerun-if-env-changed=SWIG_EXECUTABLE");
    println!("cargo:rerun-if-env-changed=JAVA_HOME");

    let profile = env::var("PROFILE").unwrap_or_else(|_| String::from("debug"));
    let is_release = profile == "release";
    let sqlite_enabled = env::var_os("CARGO_FEATURE_SQLITE").is_some();

    let manifest_dir = PathBuf::from(
        env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR must be set"),
    );
    let repo_root = manifest_dir
        .parent()
        .and_then(Path::parent)
        .expect("Unable to resolve quick3d repository root from CARGO_MANIFEST_DIR")
        .to_path_buf();

    let mut build_cmd = Command::new("cargo");
    build_cmd.arg("build").arg("--lib");
    if is_release {
        build_cmd.arg("--release");
    }
    if sqlite_enabled {
        build_cmd.arg("--features").arg("sqlite");
    }
    build_cmd.current_dir(&repo_root);

    let output = build_cmd
        .output()
        .expect("Unable to invoke cargo build --lib for quick3d");
    assert!(
        output.status.success(),
        "cargo build --lib failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );

    let lib_dir = repo_root
        .join("target")
        .join(if is_release { "release" } else { "debug" });

    let swig_exe = find_swig();
    let java_home = find_java_home();
    let cmake_available = has_cmake();

    println!("cargo:rustc-env=QUICK3D_LIB_DIR={}", lib_dir.display());
    println!("cargo:rustc-env=QUICK3D_REPO_ROOT={}", repo_root.display());
    println!(
        "cargo:rustc-env=QUICK3D_HAS_SWIG={}",
        if swig_exe.is_some() { "1" } else { "0" }
    );
    println!(
        "cargo:rustc-env=QUICK3D_HAS_JNI={}",
        if java_home.is_some() { "1" } else { "0" }
    );
    println!(
        "cargo:rustc-env=QUICK3D_JAVA_HOME={}",
        java_home
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_default()
    );
    println!("cargo:rustc-link-search=native={}", lib_dir.display());

    match (swig_exe, java_home, cmake_available) {
        (Some(swig), Some(jdk), true) => {
            let mut cfg = cmake::Config::new("wrapper");
            cfg.define("QUICK3D_INCLUDE_DIR", cmake_path(&repo_root))
                .define("QUICK3D_LIB_DIR", cmake_path(&lib_dir))
                .define("JAVA_HOME", cmake_path(&jdk))
                .env("JAVA_HOME", &jdk);
            if swig != "swig" {
                cfg.define("SWIG_EXECUTABLE", cmake_path(Path::new(&swig)));
            }
            if sqlite_enabled {
                cfg.define("QUICK3D_SQLITE", "ON");
            }

            let dst: PathBuf = cfg.build();
            println!("cargo:rustc-env=QUICK3D_JAVA_SWIG_BUILT=1");
            println!("cargo:rustc-env=QUICK3D_JAVA_SWIG_DIR={}", dst.display());
            println!("cargo:rustc-link-search=native={}", dst.display());
        }
        (swig_opt, jdk_opt, cmake_ok) => {
            let mut missing = Vec::new();
            if swig_opt.is_none() {
                missing.push("swig");
            }
            if jdk_opt.is_none() {
                missing.push("JNI (JAVA_HOME/include/jni.h)");
            }
            if !cmake_ok {
                missing.push("cmake");
            }
            println!(
                "cargo:warning={} not found; skipping native quick3dwrapper Java SWIG/JNI CMake build",
                missing.join(" and ")
            );
            println!("cargo:rustc-env=QUICK3D_JAVA_SWIG_BUILT=0");
            println!("cargo:rustc-env=QUICK3D_JAVA_SWIG_DIR=");
        }
    }
}
