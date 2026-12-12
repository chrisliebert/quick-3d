// Copyright (C) 2016-2026 Chris Liebert

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::process::Command;

    fn find_python3() -> Option<&'static str> {
        for candidate in ["python3", "python", "py"] {
            let ok = Command::new(candidate)
                .args(["-c", "import sys; assert sys.version_info[0] == 3"])
                .output()
                .map(|o| o.status.success())
                .unwrap_or(false);
            if ok {
                return Some(candidate);
            }
        }
        None
    }

    #[test]
    fn python_ffi_files_and_smoke_test() {
        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        for filename in ["quick3dwrapper.py", "example.py", "test.py"] {
            let path = manifest_dir.join(filename);
            assert!(
                path.is_file(),
                "Expected Python FFI file at {}",
                path.display()
            );
        }

        let lib_dir = Path::new(env!("QUICK3D_LIB_DIR"));
        let lib_name = if cfg!(target_os = "windows") {
            "quick3d.dll"
        } else if cfg!(target_os = "macos") {
            "libquick3d.dylib"
        } else {
            "libquick3d.so"
        };
        let shared_lib = lib_dir.join(lib_name);
        assert!(
            shared_lib.is_file(),
            "Expected quick3d shared library at {}",
            shared_lib.display()
        );

        let python = find_python3().expect("Python 3 interpreter not found in PATH");

        let swig_built = option_env!("QUICK3D_PYTHON_SWIG_BUILT") == Some("1");
        let swig_dir = option_env!("QUICK3D_PYTHON_SWIG_DIR").unwrap_or("");

        let out_dir = Path::new(env!("OUT_DIR"));
        let mut compile_cmd = Command::new(python);
        compile_cmd
            .current_dir(manifest_dir)
            .env("PYTHONDONTWRITEBYTECODE", "1")
            .args([
                "-B",
                "-c",
                "import os, py_compile, sys; out=sys.argv[1]; [py_compile.compile(p, cfile=os.path.join(out, p + 'c'), doraise=True) for p in sys.argv[2:]]",
            ])
            .arg(out_dir)
            .args(["quick3dwrapper.py", "example.py", "test.py"]);
        let compile_out = compile_cmd
            .output()
            .expect("Unable to invoke python py_compile");
        assert!(
            compile_out.status.success(),
            "py_compile failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&compile_out.stdout),
            String::from_utf8_lossy(&compile_out.stderr)
        );

        let mut smoke_cmd = Command::new(python);
        smoke_cmd
            .current_dir(manifest_dir)
            .env("PYTHONDONTWRITEBYTECODE", "1")
            .env("QUICK3D_LIB_DIR", lib_dir)
            .args(["-B", "test.py", "--headless"]);
        if swig_built && !swig_dir.is_empty() {
            smoke_cmd.env("QUICK3D_PYTHON_SWIG_DIR", swig_dir);
        }
        let smoke_out = smoke_cmd
            .output()
            .expect("Unable to execute Python smoke test");
        assert!(
            smoke_out.status.success(),
            "Python headless smoke test failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&smoke_out.stdout),
            String::from_utf8_lossy(&smoke_out.stderr)
        );
    }
}
