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

fn main() {
    println!("cargo:rerun-if-changed=../../quick3d.h");
    println!("cargo:rerun-if-changed=../../src/lib.rs");
    println!("cargo:rerun-if-changed=src/CMakeLists.txt");
    println!("cargo:rerun-if-changed=src/example.c");
    println!("cargo:rerun-if-changed=src/test.c");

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

    let mut cfg = cmake::Config::new("src");
    cfg.define("QUICK3D_INCLUDE_DIR", cmake_path(&repo_root))
        .define("QUICK3D_LIB_DIR", cmake_path(&lib_dir));
    if sqlite_enabled {
        cfg.define("QUICK3D_SQLITE", "ON");
    }

    let dst: PathBuf = cfg.build();
    let bin_dir = dst.join("bin");
    let exe_suffix = if cfg!(target_os = "windows") { ".exe" } else { "" };
    let example_bin = bin_dir.join(format!("c_example{}", exe_suffix));
    let test_bin = bin_dir.join(format!("c_test{}", exe_suffix));

    println!("cargo:rustc-env=QUICK3D_C_EXAMPLE_BIN={}", example_bin.display());
    println!("cargo:rustc-env=QUICK3D_C_TEST_BIN={}", test_bin.display());
    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-search=native={}", dst.display());
}
