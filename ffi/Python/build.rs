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

fn main() {
    println!("cargo:rerun-if-changed=../../quick3d.h");
    println!("cargo:rerun-if-changed=../../quick3d.i");
    println!("cargo:rerun-if-changed=../../src/lib.rs");
    println!("cargo:rerun-if-changed=wrapper/CMakeLists.txt");
    println!("cargo:rerun-if-changed=quick3dwrapper.py");
    println!("cargo:rerun-if-changed=example.py");
    println!("cargo:rerun-if-changed=test.py");
    println!("cargo:rerun-if-env-changed=SWIG_EXECUTABLE");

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

    println!("cargo:rustc-env=QUICK3D_LIB_DIR={}", lib_dir.display());
    println!("cargo:rustc-env=QUICK3D_REPO_ROOT={}", repo_root.display());
    println!("cargo:rustc-link-search=native={}", lib_dir.display());

    if let Some(swig_exe) = find_swig() {
        let mut cfg = cmake::Config::new("wrapper");
        cfg.define("QUICK3D_INCLUDE_DIR", cmake_path(&repo_root))
            .define("QUICK3D_LIB_DIR", cmake_path(&lib_dir));
        if swig_exe != "swig" {
            cfg.define("SWIG_EXECUTABLE", cmake_path(Path::new(&swig_exe)));
        }
        if sqlite_enabled {
            cfg.define("QUICK3D_SQLITE", "ON");
        }

        let dst: PathBuf = cfg.build();
        println!("cargo:rustc-env=QUICK3D_PYTHON_SWIG_BUILT=1");
        println!("cargo:rustc-env=QUICK3D_PYTHON_SWIG_DIR={}", dst.display());
        println!("cargo:rustc-link-search=native={}", dst.display());
    } else {
        println!(
            "cargo:warning=swig not found; skipping native _quick3dwrapper SWIG build (quick3dwrapper.py will use its ctypes backend)"
        );
        println!("cargo:rustc-env=QUICK3D_PYTHON_SWIG_BUILT=0");
        println!("cargo:rustc-env=QUICK3D_PYTHON_SWIG_DIR=");
    }
}
