// Copyright (C) 2016-2026 Chris Liebert

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::env;
    use std::fs;
    use std::path::Path;
    use std::process::Command;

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

    fn parse_declared_c_exports(header: &str) -> Vec<String> {
        let cleaned = strip_c_block_comments(header);
        let mut names = Vec::new();
        for stmt in cleaned.split(';') {
            let s = stmt.trim();
            if !s.starts_with("extern ") {
                continue;
            }
            if let Some(paren_idx) = s.find('(') {
                let prefix = s[..paren_idx].trim();
                if let Some(fn_name) = prefix.split_whitespace().last() {
                    let clean_name = fn_name.trim_start_matches('*');
                    if !clean_name.is_empty() {
                        names.push(clean_name.to_string());
                    }
                }
            }
        }
        names
    }

    fn parse_keycode_count(header: &str) -> usize {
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
            .count()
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
            0x20B => opt + 112, // PE32+
            0x10B => opt + 96,  // PE32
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

    fn find_lua_interpreter() -> Option<String> {
        if let Some(explicit) = env::var_os("LUA_EXECUTABLE") {
            let s = explicit.to_string_lossy().into_owned();
            if !s.trim().is_empty()
                && Command::new(&s)
                    .arg("-v")
                    .output()
                    .map(|o| o.status.success())
                    .unwrap_or(false)
            {
                return Some(s);
            }
        }
        for candidate in ["luajit", "lua", "lua54", "lua53", "lua51"] {
            if Command::new(candidate)
                .arg("-v")
                .output()
                .map(|o| o.status.success())
                .unwrap_or(false)
            {
                return Some(candidate.to_string());
            }
        }
        None
    }

    #[test]
    fn lua_ffi_header_exports_scripts_and_optional_runtime() {
        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let repo_root = Path::new(env!("QUICK3D_REPO_ROOT"));
        let lib_dir = Path::new(env!("QUICK3D_LIB_DIR"));

        for rel in ["quick3d.lua", "example.lua", "test.lua", "wrapper/CMakeLists.txt"] {
            assert!(
                manifest_dir.join(rel).is_file(),
                "Expected Lua FFI file {}",
                rel
            );
        }

        let header_path = repo_root.join("quick3d.h");
        let header_src = fs::read_to_string(&header_path).expect("Unable to read quick3d.h");
        // LuaJIT ffi.cdef() rejects C preprocessor directives (#include/#define/#ifdef).
        let header_no_comments = strip_c_block_comments(&header_src);
        for (idx, line) in header_no_comments.lines().enumerate() {
            let trimmed = line.trim_start();
            assert!(
                !trimmed.starts_with('#'),
                "quick3d.h line {} contains preprocessor directive disallowed by LuaJIT ffi.cdef(): {}",
                idx + 1,
                trimmed
            );
        }

        let declared = parse_declared_c_exports(&header_src);
        assert_eq!(
            declared.len(),
            75,
            "Expected 75 C ABI declarations in quick3d.h, found {}: {:?}",
            declared.len(),
            declared
        );
        assert_eq!(parse_keycode_count(&header_src), 149);

        let quick3d_lua =
            fs::read_to_string(manifest_dir.join("quick3d.lua")).expect("read quick3d.lua");
        for expected in [
            "camera.struct = wrapper.create_camera",
            "display.struct = wrapper.create_display",
            "display.struct = wrapper.create_hidden_display",
            "renderer.struct = wrapper.create_renderer_from_binary",
            "renderer.struct = wrapper.create_renderer_from_compressed_binary",
            "renderer.struct = wrapper.create_renderer_from_db_loader",
            "shader.struct = wrapper.get_shader_from_dbloader",
            "shader.struct = wrapper.shader_default",
            "events.struct = wrapper.get_events",
        ] {
            assert!(
                quick3d_lua.contains(expected),
                "quick3d.lua missing per-instance constructor assignment `{}`",
                expected
            );
        }
        assert!(
            !quick3d_lua.contains("not make_result == 0")
                && !quick3d_lua.contains("not result == nil"),
            "quick3d.lua must not contain broken Lua `not x == y` precedence"
        );
        assert!(quick3d_lua.contains("function EventBuffer.key_released"));
        assert!(quick3d_lua.contains("free_console_buffer"));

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
            let exports = collect_pe_exports(&dll_bytes).expect("Failed to parse quick3d.dll exports");
            let missing: Vec<&str> = declared
                .iter()
                .map(String::as_str)
                .filter(|sym| !exports.contains(*sym))
                .collect();
            assert!(
                missing.is_empty(),
                "quick3d.dll is missing exports declared in quick3d.h: {:?}",
                missing
            );
        }

        if let Some(lua_bin) = find_lua_interpreter() {
            let test_lua_ok = Command::new(&lua_bin)
                .current_dir(manifest_dir)
                .arg("test.lua")
                .output()
                .expect("Failed to launch Lua interpreter");
            assert!(
                test_lua_ok.status.success(),
                "{} test.lua failed:\nstdout:\n{}\nstderr:\n{}",
                lua_bin,
                String::from_utf8_lossy(&test_lua_ok.stdout),
                String::from_utf8_lossy(&test_lua_ok.stderr)
            );
        } else {
            eprintln!("Skipping live Lua script execution: no lua/luajit interpreter found on PATH");
        }
    }
}
