// Copyright (C) 2016-2026 Chris Liebert

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::env;
    use std::fmt::Write as _;
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::process::Command;

    #[derive(Debug)]
    struct CFunctionDecl {
        ret_type: String,
        name: String,
        params: Vec<(String, String)>,
    }

    fn strip_c_block_comments(src: &str) -> String {
        let mut out = String::with_capacity(src.len());
        let mut rest = src;
        while let Some(start) = rest.find("/*") {
            out.push_str(&rest[..start]);
            let after_start = &rest[start + 2..];
            if let Some(end) = after_start.find("*/") {
                out.push(' ');
                rest = &after_start[end + 2..];
            } else {
                rest = "";
                break;
            }
        }
        out.push_str(rest);
        out
    }

    fn normalize_c_type(raw: &str) -> String {
        let mut tokens: Vec<&str> = raw.split_whitespace().collect();
        if tokens.is_empty() {
            return String::new();
        }
        let joined = tokens.join(" ").replace(" *", "*");
        tokens = joined.split_whitespace().collect();
        tokens.join(" ")
    }

    fn c_type_to_swig_java(c_type: &str) -> String {
        let norm = normalize_c_type(c_type);
        let stripped = norm.strip_prefix("const ").unwrap_or(&norm);
        match (norm.as_str(), stripped) {
            ("void", _) => String::from("void"),
            ("bool", _) => String::from("boolean"),
            ("int", _) => String::from("int"),
            ("float", _) => String::from("float"),
            ("double", _) => String::from("double"),
            ("unsigned long long", _) => String::from("long"),
            ("const char*", _) | ("char*", _) => String::from("String"),
            ("KeyCode", _) => String::from("KeyCode"),
            ("Mouse*", _) => String::from("Mouse"),
            (_, "Camera*") | ("Camera", _) => String::from("SWIGTYPE_p_Camera"),
            (_, "DBLoader*") | ("DBLoader", _) => String::from("SWIGTYPE_p_DBLoader"),
            (_, "Renderer*") | ("Renderer", _) => String::from("SWIGTYPE_p_Renderer"),
            (_, "Shader*") | ("Shader", _) => String::from("SWIGTYPE_p_Shader"),
            (_, "Display*") | ("Display", _) => String::from("SWIGTYPE_p_Display"),
            (_, "ConsoleInput*") | ("ConsoleInput", _) => String::from("SWIGTYPE_p_ConsoleInput"),
            (_, "EventBuffer*") | ("EventBuffer", _) => String::from("SWIGTYPE_p_EventBuffer"),
            (_, "int*") => String::from("SWIGTYPE_p_int"),
            (_, "float*") => String::from("SWIGTYPE_p_float"),
            (_, "void*") => String::from("SWIGTYPE_p_void"),
            _ => panic!("Unsupported C ABI type in quick3d.h for Java SWIG mapping: {}", norm),
        }
    }

    fn parse_c_declarations(header: &str) -> Vec<CFunctionDecl> {
        let cleaned = strip_c_block_comments(header);
        let mut decls = Vec::new();
        for stmt in cleaned.split(';') {
            let s = stmt.trim();
            if !s.starts_with("extern ") {
                continue;
            }
            let open_paren = s.find('(').expect("missing '(' in extern decl");
            let close_paren = s.rfind(')').expect("missing ')' in extern decl");
            let prefix = s["extern ".len()..open_paren].trim();
            let raw_params = s[open_paren + 1..close_paren].trim();

            let normalized_prefix = prefix.replace(" *", "* ");
            let mut parts: Vec<&str> = normalized_prefix.split_whitespace().collect();
            let raw_fn_name = parts.pop().expect("missing function name");
            let fn_name = raw_fn_name.trim_start_matches('*').to_string();
            let mut ret_type = parts.join(" ");
            if raw_fn_name.starts_with('*') {
                ret_type.push('*');
            }

            let mut params = Vec::new();
            if !raw_params.is_empty() && raw_params != "void" {
                for (idx, param) in raw_params.split(',').enumerate() {
                    let norm = param.trim().replace(" *", "* ");
                    let mut p_parts: Vec<&str> = norm.split_whitespace().collect();
                    let raw_pname = p_parts.pop().unwrap_or("");
                    let pname = raw_pname.trim_start_matches('*');
                    let mut ptype = p_parts.join(" ");
                    if raw_pname.starts_with('*') {
                        ptype.push('*');
                    }
                    let final_name = if pname.is_empty() {
                        format!("arg{}", idx)
                    } else {
                        pname.to_string()
                    };
                    params.push((ptype, final_name));
                }
            }

            decls.push(CFunctionDecl {
                ret_type,
                name: fn_name,
                params,
            });
        }
        decls
    }

    fn parse_keycode_variants(header: &str) -> Vec<String> {
        let cleaned = strip_c_block_comments(header);
        let start = cleaned
            .find("typedef enum KeyCode")
            .expect("KeyCode enum not found in quick3d.h");
        let after_brace = cleaned[start..]
            .find('{')
            .map(|i| start + i + 1)
            .expect("KeyCode opening brace missing");
        let end_brace = cleaned[after_brace..]
            .find('}')
            .map(|i| after_brace + i)
            .expect("KeyCode closing brace missing");
        cleaned[after_brace..end_brace]
            .split(',')
            .map(str::trim)
            .filter(|v| !v.is_empty())
            .map(|v| v.split('=').next().unwrap_or(v).trim().to_string())
            .collect()
    }

    #[cfg(target_os = "windows")]
    fn collect_pe_exports(dll_bytes: &[u8]) -> Result<HashSet<String>, String> {
        fn read_u16(b: &[u8], off: usize) -> Option<u16> {
            let slice = b.get(off..off + 2)?;
            Some(u16::from_le_bytes([slice[0], slice[1]]))
        }
        fn read_u32(b: &[u8], off: usize) -> Option<u32> {
            let slice = b.get(off..off + 4)?;
            Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
        }

        if dll_bytes.get(0..2) != Some(b"MZ") {
            return Err("missing MZ DOS header".to_string());
        }
        let pe_off = read_u32(dll_bytes, 0x3C).ok_or("missing e_lfanew")? as usize;
        if dll_bytes.get(pe_off..pe_off + 4) != Some(b"PE\0\0") {
            return Err("missing PE signature".to_string());
        }
        let coff = pe_off + 4;
        let num_sections = read_u16(dll_bytes, coff + 2).ok_or("missing NumberOfSections")? as usize;
        let opt_hdr_size =
            read_u16(dll_bytes, coff + 16).ok_or("missing SizeOfOptionalHeader")? as usize;
        let opt = coff + 20;
        let magic = read_u16(dll_bytes, opt).ok_or("missing optional header magic")?;
        let export_dir_rva_off = match magic {
            0x20B => opt + 112,
            0x10B => opt + 96,
            other => return Err(format!("unsupported PE optional header magic 0x{:X}", other)),
        };
        let export_rva = read_u32(dll_bytes, export_dir_rva_off).ok_or("missing export RVA")?;
        if export_rva == 0 {
            return Err("PE export table RVA is 0".to_string());
        }

        let sec_start = opt + opt_hdr_size;
        let mut sections = Vec::with_capacity(num_sections);
        for i in 0..num_sections {
            let s = sec_start + i * 40;
            let vsize = read_u32(dll_bytes, s + 8).ok_or("bad section vsize")?;
            let vaddr = read_u32(dll_bytes, s + 12).ok_or("bad section vaddr")?;
            let raw_size = read_u32(dll_bytes, s + 16).ok_or("bad section raw size")?;
            let raw_ptr = read_u32(dll_bytes, s + 20).ok_or("bad section raw ptr")?;
            sections.push((vaddr, vsize.max(raw_size), raw_ptr));
        }

        let rva_to_off = |rva: u32| -> Option<usize> {
            for &(vaddr, span, raw_ptr) in &sections {
                if rva >= vaddr && rva < vaddr.saturating_add(span) {
                    return Some((raw_ptr + (rva - vaddr)) as usize);
                }
            }
            None
        };

        let exp_off = rva_to_off(export_rva).ok_or("export directory RVA out of sections")?;
        let num_names = read_u32(dll_bytes, exp_off + 24).ok_or("missing NumberOfNames")? as usize;
        let names_rva = read_u32(dll_bytes, exp_off + 32).ok_or("missing AddressOfNames")?;
        let names_off = rva_to_off(names_rva).ok_or("AddressOfNames RVA out of sections")?;

        let mut exports = HashSet::with_capacity(num_names);
        for i in 0..num_names {
            let name_rva = read_u32(dll_bytes, names_off + i * 4).ok_or("bad name RVA")?;
            if let Some(str_off) = rva_to_off(name_rva) {
                if let Some(tail) = dll_bytes.get(str_off..) {
                    let nul = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
                    if let Ok(sym) = std::str::from_utf8(&tail[..nul]) {
                        exports.insert(sym.to_string());
                    }
                }
            }
        }
        Ok(exports)
    }

    fn find_jdk_tool(tool_name: &str) -> Option<PathBuf> {
        let exe_name = if cfg!(target_os = "windows") {
            format!("{}.exe", tool_name)
        } else {
            tool_name.to_string()
        };

        let java_home = env!("QUICK3D_JAVA_HOME");
        if !java_home.is_empty() {
            let candidate = Path::new(java_home).join("bin").join(&exe_name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }

        if Command::new(tool_name)
            .arg("-version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
        {
            return Some(PathBuf::from(tool_name));
        }
        None
    }

    fn has_tool(program: &str, version_arg: &str) -> bool {
        Command::new(program)
            .arg(version_arg)
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
    }

    fn write_swig_and_junit_stubs(
        stub_dir: &Path,
        decls: &[CFunctionDecl],
        keycodes: &[String],
    ) -> Vec<PathBuf> {
        let _ = fs::remove_dir_all(stub_dir);
        fs::create_dir_all(stub_dir.join("org").join("junit"))
            .expect("Unable to create JUnit stub directory");

        let mut stub_paths = Vec::new();
        for swig_class in [
            "SWIGTYPE_p_void",
            "SWIGTYPE_p_Camera",
            "SWIGTYPE_p_DBLoader",
            "SWIGTYPE_p_Renderer",
            "SWIGTYPE_p_Shader",
            "SWIGTYPE_p_Display",
            "SWIGTYPE_p_ConsoleInput",
            "SWIGTYPE_p_EventBuffer",
            "SWIGTYPE_p_int",
            "SWIGTYPE_p_float",
        ] {
            let swig_type_path = stub_dir.join(format!("{}.java", swig_class));
            fs::write(
                &swig_type_path,
                format!(
                    "public class {c} {{\n  private transient long swigCPtr;\n  protected {c}(long cPtr, boolean futureUse) {{ swigCPtr = cPtr; }}\n  protected {c}() {{ swigCPtr = 0; }}\n  protected static long getCPtr({c} obj) {{ return (obj == null) ? 0 : obj.swigCPtr; }}\n}}\n",
                    c = swig_class
                ),
            )
            .unwrap_or_else(|e| panic!("write {} stub: {}", swig_class, e));
            stub_paths.push(swig_type_path);
        }

        let mut kc_src = String::from("public final class KeyCode {\n");
        for (idx, name) in keycodes.iter().enumerate() {
            let _ = writeln!(
                kc_src,
                "  public static final KeyCode {} = new KeyCode(\"{}\", {});",
                name, name, idx
            );
        }
        kc_src.push_str(
            "  private final int swigValue;\n  private final String swigName;\n  private KeyCode(String swigName, int swigValue) { this.swigName = swigName; this.swigValue = swigValue; }\n  public final int swigValue() { return swigValue; }\n  @Override public String toString() { return swigName; }\n}\n",
        );
        let kc_path = stub_dir.join("KeyCode.java");
        fs::write(&kc_path, kc_src).expect("write KeyCode stub");

        let mouse_path = stub_dir.join("Mouse.java");
        fs::write(
            &mouse_path,
            "public class Mouse {\n  private int x;\n  private int y;\n  public Mouse() {}\n  public synchronized void delete() {}\n  public void setX(int value) { this.x = value; }\n  public int getX() { return x; }\n  public void setY(int value) { this.y = value; }\n  public int getY() { return y; }\n}\n",
        )
        .expect("write Mouse stub");

        let mut wrap_src = String::from("public class quick3dwrapper {\n");
        for decl in decls {
            let jret = c_type_to_swig_java(&decl.ret_type);
            let params_str: Vec<String> = decl
                .params
                .iter()
                .map(|(ptype, pname)| format!("{} {}", c_type_to_swig_java(ptype), pname))
                .collect();
            let default_ret = match jret.as_str() {
                "void" => "",
                "boolean" => " return false;",
                "int" => " return 0;",
                "float" => " return 0.0f;",
                "double" => " return 0.0;",
                "long" => " return 0L;",
                _ => " return null;",
            };
            let _ = writeln!(
                wrap_src,
                "  public static {} {}({}) {{{} }}",
                jret,
                decl.name,
                params_str.join(", "),
                default_ret
            );
        }
        wrap_src.push_str("}\n");
        let wrap_path = stub_dir.join("quick3dwrapper.java");
        fs::write(&wrap_path, wrap_src).expect("write quick3dwrapper stub");

        let junit_test_path = stub_dir.join("org").join("junit").join("Test.java");
        fs::write(
            &junit_test_path,
            "package org.junit;\nimport java.lang.annotation.*;\n@Retention(RetentionPolicy.RUNTIME)\n@Target(ElementType.METHOD)\npublic @interface Test {}\n",
        )
        .expect("write org.junit.Test stub");

        let junit_assert_path = stub_dir.join("org").join("junit").join("Assert.java");
        fs::write(
            &junit_assert_path,
            "package org.junit;\npublic class Assert {\n  public static void assertTrue(boolean cond) { if (!cond) throw new AssertionError(\"expected true\"); }\n  public static void assertFalse(boolean cond) { if (cond) throw new AssertionError(\"expected false\"); }\n  public static void assertNotNull(Object obj) { if (obj == null) throw new AssertionError(\"expected non-null\"); }\n  public static void assertNotNull(String msg, Object obj) { if (obj == null) throw new AssertionError(msg); }\n  public static void assertEquals(long expected, long actual) { if (expected != actual) throw new AssertionError(\"expected \" + expected + \" got \" + actual); }\n}\n",
        )
        .expect("write org.junit.Assert stub");

        stub_paths.extend([
            kc_path,
            mouse_path,
            wrap_path,
            junit_test_path,
            junit_assert_path,
        ]);
        stub_paths
    }

    #[test]
    fn java_ffi_files_exports_and_compiler_checks() {
        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let repo_root = Path::new(env!("QUICK3D_REPO_ROOT"));
        let lib_dir = Path::new(env!("QUICK3D_LIB_DIR"));

        let main_java_files = [
            "src/main/java/Quick3DNativeWrapper.java",
            "src/main/java/Display.java",
            "src/main/java/Camera.java",
            "src/main/java/Renderer.java",
            "src/main/java/Shader.java",
            "src/main/java/EventBuffer.java",
            "src/main/java/Example.java",
            "src/main/java/Quick3DThread.java",
            "src/main/java/ShaderDebuggerFrame.java",
        ];
        let test_java_file = "src/test/java/Quick3DTests.java";

        for rel in ["Cargo.toml", "build.rs", "build.gradle", "wrapper/CMakeLists.txt"]
            .into_iter()
            .chain(main_java_files.iter().copied())
            .chain(std::iter::once(test_java_file))
        {
            assert!(
                manifest_dir.join(rel).is_file(),
                "Expected Java FFI file at {}",
                rel
            );
        }

        let header_src =
            fs::read_to_string(repo_root.join("quick3d.h")).expect("Unable to read quick3d.h");
        let decls = parse_c_declarations(&header_src);
        assert_eq!(
            decls.len(),
            71,
            "Expected 71 C ABI declarations in quick3d.h, found {}",
            decls.len()
        );
        let keycodes = parse_keycode_variants(&header_src);
        assert_eq!(keycodes.len(), 149, "Expected 149 KeyCode variants");

        let swig_iface =
            fs::read_to_string(repo_root.join("quick3d.i")).expect("Unable to read quick3d.i");
        assert!(swig_iface.contains("%module quick3dwrapper"));
        assert!(swig_iface.contains("%include \"quick3d.h\""));
        assert!(swig_iface.contains("extern \"C\""));

        let build_gradle =
            fs::read_to_string(manifest_dir.join("build.gradle")).expect("read build.gradle");
        assert!(build_gradle.contains("id 'java'"));
        assert!(build_gradle.contains("id 'application'"));
        assert!(build_gradle.contains("'Example'"));
        assert!(build_gradle.contains("junit:junit:4.13.2"));
        assert!(!build_gradle.contains("SWIGTYPE_p_void.java.java"));
        assert!(!build_gradle.contains("sourceCompatibility = 1.7"));
        assert!(!build_gradle.contains("testCompile"));
        assert!(!build_gradle.contains("apply plugin:"));

        let cmake_src = fs::read_to_string(manifest_dir.join("wrapper/CMakeLists.txt"))
            .expect("read wrapper/CMakeLists.txt");
        assert!(cmake_src.contains("cmake_minimum_required(VERSION 3.16)"));
        assert!(cmake_src.contains("find_package(JNI QUIET)"));
        assert!(cmake_src.contains("find_package(SWIG QUIET)"));
        assert!(cmake_src.contains("MultiThreadedDLL"));
        assert!(!cmake_src.contains("opengl32"));

        let native_wrapper_src =
            fs::read_to_string(manifest_dir.join("src/main/java/Quick3DNativeWrapper.java"))
                .expect("read Quick3DNativeWrapper.java");
        assert!(native_wrapper_src.contains("implements AutoCloseable"));
        assert!(!native_wrapper_src.contains("finalize()"));
        assert!(!native_wrapper_src.contains("System.exit("));

        let example_src = fs::read_to_string(manifest_dir.join("src/main/java/Example.java"))
            .expect("read Example.java");
        assert!(example_src.contains("Display.createHidden"));
        assert!(example_src.contains("Shader.createDefault"));
        assert!(example_src.contains("test.bin.gz"));
        assert!(example_src.contains("EventBuffer"));

        let shared_lib = lib_dir.join(if cfg!(target_os = "windows") {
            "quick3d.dll"
        } else if cfg!(target_os = "macos") {
            "libquick3d.dylib"
        } else {
            "libquick3d.so"
        });
        assert!(
            shared_lib.is_file(),
            "Expected built quick3d shared library at {}",
            shared_lib.display()
        );

        #[cfg(target_os = "windows")]
        {
            let dll_bytes = fs::read(&shared_lib).expect("Unable to read quick3d.dll");
            let exports =
                collect_pe_exports(&dll_bytes).expect("Failed to parse quick3d.dll exports");
            let missing: Vec<&str> = decls
                .iter()
                .map(|d| d.name.as_str())
                .filter(|sym| !exports.contains(*sym))
                .collect();
            assert!(
                missing.is_empty(),
                "quick3d.dll is missing exports declared in quick3d.h: {:?}",
                missing
            );
        }

        let has_cmake = has_tool("cmake", "--version");
        let has_swig = env!("QUICK3D_HAS_SWIG") == "1";
        let has_jni = env!("QUICK3D_HAS_JNI") == "1";
        let javac_bin = find_jdk_tool("javac");
        let java_bin = find_jdk_tool("java");
        let has_gradle = has_tool("gradle", "--version");

        eprintln!(
            "Java FFI host tools: cmake={} swig={} jni={} javac={} java={} gradle={}",
            has_cmake,
            has_swig,
            has_jni,
            javac_bin.is_some(),
            java_bin.is_some(),
            has_gradle
        );

        let out_dir = Path::new(env!("OUT_DIR"));
        let classes_dir = out_dir.join("java_classes");
        let _ = fs::remove_dir_all(&classes_dir);
        fs::create_dir_all(&classes_dir).expect("create java_classes dir");

        let swig_built = option_env!("QUICK3D_JAVA_SWIG_BUILT") == Some("1");
        let swig_dir = option_env!("QUICK3D_JAVA_SWIG_DIR").unwrap_or("");

        if swig_built {
            let swig_path = Path::new(swig_dir);
            let wrapper_lib = swig_path.join(if cfg!(target_os = "windows") {
                "quick3dwrapper.dll"
            } else if cfg!(target_os = "macos") {
                "libquick3dwrapper.dylib"
            } else {
                "libquick3dwrapper.so"
            });
            assert!(
                wrapper_lib.is_file(),
                "Expected SWIG JNI library at {}",
                wrapper_lib.display()
            );

            let swig_java_dir = swig_path.join("java");
            for gen in [
                "quick3dwrapper.java",
                "quick3dwrapperJNI.java",
                "SWIGTYPE_p_void.java",
                "KeyCode.java",
                "Mouse.java",
            ] {
                assert!(
                    swig_java_dir.join(gen).is_file(),
                    "Expected SWIG-generated Java file at {}",
                    swig_java_dir.join(gen).display()
                );
            }

            if let Some(javac) = &javac_bin {
                let mut cmd = Command::new(javac);
                cmd.arg("-Xlint:deprecation")
                    .arg("-Xlint:unchecked")
                    .arg("-Werror")
                    .arg("-d")
                    .arg(&classes_dir);
                for rel in main_java_files {
                    cmd.arg(manifest_dir.join(rel));
                }
                for entry in fs::read_dir(&swig_java_dir).expect("read swig java dir") {
                    let path = entry.expect("dir entry").path();
                    if path.extension().and_then(|e| e.to_str()) == Some("java") {
                        cmd.arg(path);
                    }
                }
                let out = cmd.output().expect("Failed to run javac on SWIG Java sources");
                assert!(
                    out.status.success(),
                    "javac failed:\nstdout:\n{}\nstderr:\n{}",
                    String::from_utf8_lossy(&out.stdout),
                    String::from_utf8_lossy(&out.stderr)
                );

                if let Some(java) = &java_bin {
                    let smoke = Command::new(java)
                        .current_dir(manifest_dir)
                        .arg(format!("-Djava.library.path={}", swig_path.display()))
                        .arg("-cp")
                        .arg(&classes_dir)
                        .arg("Example")
                        .arg("--smoke")
                        .output()
                        .expect("Failed to run Example --smoke");
                    assert!(
                        smoke.status.success(),
                        "Example --smoke failed:\nstdout:\n{}\nstderr:\n{}",
                        String::from_utf8_lossy(&smoke.stdout),
                        String::from_utf8_lossy(&smoke.stderr)
                    );
                }
            }
        } else if let Some(javac) = &javac_bin {
            let stub_dir = out_dir.join("java_stubs");
            let stub_files = write_swig_and_junit_stubs(&stub_dir, &decls, &keycodes);

            let mut cmd = Command::new(javac);
            cmd.arg("-Xlint:deprecation")
                .arg("-Xlint:unchecked")
                .arg("-Werror")
                .arg("-d")
                .arg(&classes_dir);
            for rel in main_java_files {
                cmd.arg(manifest_dir.join(rel));
            }
            cmd.arg(manifest_dir.join(test_java_file));
            for stub in stub_files {
                cmd.arg(stub);
            }

            let out = cmd
                .output()
                .expect("Failed to run javac with SWIG contract stubs");
            assert!(
                out.status.success(),
                "javac verification failed:\nstdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );

            if let Some(java) = &java_bin {
                let help_out = Command::new(java)
                    .current_dir(manifest_dir)
                    .arg("-cp")
                    .arg(&classes_dir)
                    .arg("Example")
                    .arg("--help")
                    .output()
                    .expect("Failed to run compiled Example --help");
                assert!(
                    help_out.status.success(),
                    "Example --help failed:\nstdout:\n{}\nstderr:\n{}",
                    String::from_utf8_lossy(&help_out.stdout),
                    String::from_utf8_lossy(&help_out.stderr)
                );
                let stdout_str = String::from_utf8_lossy(&help_out.stdout);
                assert!(
                    stdout_str.contains("Usage: Example"),
                    "Unexpected Example --help output: {}",
                    stdout_str
                );
            }
        }
    }
}
