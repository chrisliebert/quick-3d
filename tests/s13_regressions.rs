// Copyright (C) 2016-2026 Chris Liebert
// This software is available under the "MIT License" see LICENSE
//
// B-114: Sprint S13 regression coverage for:
//   1. Non-panicking FFI behavior on invalid, zero, stale, wrong-kind, and null
//      arguments across `renderer_*`, `camera_*`, `display_*` / window, input,
//      shader, and console C ABI exports.
//   2. Recursive source-contract check under `src/backend/vulkan/` that
//      `destroy_local_shadow_resources` destroys all local-shadow Vulkan
//      objects and is invoked from `impl Drop for VulkanState` alongside
//      `local_shadow_sampler` cleanup (preventing VUID teardown leaks even as
//      `src/backend/vulkan/` is split into submodules).
//   3. CI workflow build-gate checks verifying shader compilers are installed
//      in `.github/workflows/ci.yml` and `.github/workflows/wasm.yml`, and that
//      `wasm.yml` gates `cargo check --lib --target wasm32-unknown-unknown
//      --no-default-features` without `continue-on-error`.

#![cfg(not(target_arch = "wasm32"))]

use std::ffi::CString;
use std::fs;
use std::path::{Path, PathBuf};

use quick3d::camera::{
    camera_aim, camera_move_backward, camera_move_forward, camera_move_left, camera_move_right,
    camera_set_aspect, create_camera, free_camera,
};
use quick3d::input::{
    console_is_closed, display_closed, events_empty, free_console_buffer, free_events, free_mouse,
    get_events, key_pressed, key_released, mouse_moved, mouse_pressed_left, mouse_pressed_right,
    mouse_released_left, mouse_released_right, mouse_x, mouse_y, print_events, read_console_buffer,
    wait_console_quit,
};
use quick3d::renderer::{
    create_renderer_from_binary, create_renderer_from_compressed_binary, create_renderer_from_obj,
    free_renderer, render, renderer_add_material, renderer_add_point_light,
    renderer_add_reflection_probe, renderer_add_spot_light, renderer_bake_reflection_probes,
    renderer_clear_mesh_instances, renderer_clear_mesh_skin_influences, renderer_clear_overlay,
    renderer_clear_skin_palette, renderer_is_auto_instancing_enabled,
    renderer_is_forward_plus_enabled, renderer_is_local_light_shadows_enabled,
    renderer_is_local_lights_enabled, renderer_is_oit_enabled, renderer_is_post_pass_enabled,
    renderer_is_ray_tracing_enabled, renderer_is_ray_tracing_supported,
    renderer_is_reflections_enabled, renderer_is_shadows_enabled, renderer_is_skybox_enabled,
    renderer_is_tonemapping_enabled, renderer_light_count, renderer_material_id_by_name,
    renderer_mesh_id_by_name, renderer_mesh_instance_count, renderer_pick_ray,
    renderer_post_pass_count, renderer_reflection_probe_count, renderer_remove_light,
    renderer_remove_material, renderer_remove_mesh, renderer_remove_reflection_probe,
    renderer_remove_texture, renderer_render_with_extent, renderer_resize,
    renderer_set_auto_instancing_enabled, renderer_set_forward_plus_enabled,
    renderer_set_light_transform, renderer_set_local_light_shadows_enabled,
    renderer_set_local_lights_enabled, renderer_set_mesh_instances, renderer_set_mesh_material,
    renderer_set_mesh_skin_index, renderer_set_mesh_skin_influences, renderer_set_mesh_transform,
    renderer_set_oit_enabled, renderer_set_post_chain, renderer_set_post_pass_enabled,
    renderer_set_ray_tracing_enabled, renderer_set_reflections_enabled,
    renderer_set_shadow_cascades, renderer_set_shadows_enabled, renderer_set_skin_palette,
    renderer_set_skybox_enabled, renderer_set_tonemapping_enabled,
    renderer_shader_permutation_cache_stats, renderer_shadow_cascade_count,
    renderer_update_material, renderer_upload_texture,
};
use quick3d::shader::{free_shader, shader_default, shader_source_is_valid};
use quick3d::{free_display, window_hide, window_show};

const INVALID_HANDLES: [u64; 5] = [0, 1, u64::MAX, 0xDEAD_BEEF, (1u64 << 53) | 7];

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn read_repo_file(rel: &str) -> String {
    let path = repo_root().join(rel);
    fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).unwrap_or_else(|e| panic!("read_dir {}: {e}", dir.display())) {
        let path = entry.expect("dir entry").path();
        if path.is_dir() {
            collect_rs_files(&path, out);
        } else if path.extension().and_then(|ext| ext.to_str()) == Some("rs") {
            out.push(path);
        }
    }
}

/// Extract the brace-delimited body starting at the first `{` at or after `start`.
fn extract_brace_block(src: &str, start: usize) -> Option<&str> {
    let bytes = src.as_bytes();
    let open = src[start..].find('{')? + start;
    let mut depth = 0usize;
    let mut i = open;
    while i < bytes.len() {
        match bytes[i] {
            b'/' if i + 1 < bytes.len() && bytes[i + 1] == b'/' => {
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
            }
            b'/' if i + 1 < bytes.len() && bytes[i + 1] == b'*' => {
                i += 2;
                while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                    i += 1;
                }
                i += 1;
            }
            b'"' => {
                i += 1;
                while i < bytes.len() {
                    if bytes[i] == b'\\' {
                        i += 1;
                    } else if bytes[i] == b'"' {
                        break;
                    }
                    i += 1;
                }
            }
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(&src[open..=i]);
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

// ---------------------------------------------------------------------------
// 1. Runtime FFI invalid / zero / null / wrong-kind handle safety
// ---------------------------------------------------------------------------

fn assert_renderer_handle_rejected_safely(handle: u64) {
    // Creation entry points validate the display handle before reading paths.
    let fake_path = CString::new("nonexistent_scene.obj").expect("CString");
    unsafe {
        assert_eq!(create_renderer_from_obj(fake_path.as_ptr(), handle), 0);
        assert_eq!(create_renderer_from_obj(std::ptr::null(), handle), 0);
        assert_eq!(create_renderer_from_binary(fake_path.as_ptr(), handle), 0);
        assert_eq!(create_renderer_from_binary(std::ptr::null(), handle), 0);
        assert_eq!(
            create_renderer_from_compressed_binary(fake_path.as_ptr(), handle),
            0
        );
        assert_eq!(
            create_renderer_from_compressed_binary(std::ptr::null(), handle),
            0
        );
    }

    // Boolean feature toggles.
    renderer_set_skybox_enabled(handle, true);
    assert!(!renderer_is_skybox_enabled(handle));
    renderer_set_shadows_enabled(handle, true);
    assert!(!renderer_is_shadows_enabled(handle));
    renderer_set_reflections_enabled(handle, true);
    assert!(!renderer_is_reflections_enabled(handle));
    renderer_set_ray_tracing_enabled(handle, true);
    assert!(!renderer_is_ray_tracing_enabled(handle));
    assert!(!renderer_is_ray_tracing_supported(handle));
    renderer_set_local_lights_enabled(handle, true);
    assert!(!renderer_is_local_lights_enabled(handle));
    renderer_set_tonemapping_enabled(handle, true);
    assert!(!renderer_is_tonemapping_enabled(handle));
    renderer_set_auto_instancing_enabled(handle, true);
    assert!(!renderer_is_auto_instancing_enabled(handle));
    renderer_set_forward_plus_enabled(handle, true);
    assert!(!renderer_is_forward_plus_enabled(handle));
    renderer_set_oit_enabled(handle, true);
    assert!(!renderer_is_oit_enabled(handle));
    renderer_set_local_light_shadows_enabled(handle, true);
    assert!(!renderer_is_local_light_shadows_enabled(handle));

    // Shader permutation cache telemetry (B-115).
    let mut entries_sentinel = 111u64;
    let mut hits_sentinel = 222u64;
    let mut misses_sentinel = 333u64;
    unsafe {
        assert!(!renderer_shader_permutation_cache_stats(
            handle,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        ));
        assert!(!renderer_shader_permutation_cache_stats(
            handle,
            &mut entries_sentinel,
            &mut hits_sentinel,
            &mut misses_sentinel,
        ));
    }
    assert_eq!(entries_sentinel, 111);
    assert_eq!(hits_sentinel, 222);
    assert_eq!(misses_sentinel, 333);

    // Local lights and shadow cascades.
    assert_eq!(
        renderer_add_point_light(handle, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 5.0),
        -1
    );
    assert_eq!(
        renderer_add_spot_light(
            handle, 0.0, 2.0, 0.0, 1.0, 1.0, 1.0, 1.0, 5.0, 0.0, -1.0, 0.0, 0.2, 0.4,
        ),
        -1
    );
    assert!(!renderer_remove_light(handle, 0));
    assert!(!renderer_remove_light(handle, -1));
    assert!(!renderer_set_light_transform(
        handle, 0, 1.0, 2.0, 3.0, 0.0, -1.0, 0.0
    ));
    assert!(!renderer_set_light_transform(
        handle, -1, 1.0, 2.0, 3.0, 0.0, -1.0, 0.0
    ));
    assert_eq!(renderer_light_count(handle), -1);
    renderer_set_shadow_cascades(handle, 0);
    renderer_set_shadow_cascades(handle, -5);
    renderer_set_shadow_cascades(handle, i32::MAX);
    assert_eq!(renderer_shadow_cascade_count(handle), -1);

    // Compositor post passes (including bloom, ssao, oit, tonemap, unknown, null).
    let chain = CString::new("lit,bloom,ssao,oit,tonemap,unknown").expect("CString");
    unsafe {
        renderer_set_post_chain(handle, std::ptr::null());
        renderer_set_post_chain(handle, chain.as_ptr());
        assert!(!renderer_set_post_pass_enabled(handle, std::ptr::null(), true));
        assert!(!renderer_is_post_pass_enabled(handle, std::ptr::null()));
        for pass_name in ["lit", "ssr", "bloom", "ssao", "oit", "tonemap", "ui", "nope"] {
            let pass = CString::new(pass_name).expect("CString");
            assert!(!renderer_set_post_pass_enabled(handle, pass.as_ptr(), true));
            assert!(!renderer_is_post_pass_enabled(handle, pass.as_ptr()));
        }
    }
    assert_eq!(renderer_post_pass_count(handle), 0);

    // Reflection probes.
    assert_eq!(renderer_add_reflection_probe(handle, 0.0, 1.0, 0.0, 5.0), -1);
    assert!(!renderer_remove_reflection_probe(handle, 0));
    assert!(!renderer_remove_reflection_probe(handle, -1));
    assert!(!renderer_bake_reflection_probes(handle, handle, handle));
    assert_eq!(renderer_reflection_probe_count(handle), -1);

    // Dynamic textures, materials, meshes, instances, overlay.
    let rgba = [255u8; 4];
    let name = CString::new("missing").expect("CString");
    let mut gen_sentinel = -77i32;
    let identity = [
        1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];
    unsafe {
        assert_eq!(
            renderer_upload_texture(
                handle,
                std::ptr::null(),
                std::ptr::null(),
                0,
                0,
                false,
                std::ptr::null_mut(),
            ),
            -1
        );
        assert_eq!(
            renderer_upload_texture(
                handle,
                name.as_ptr(),
                rgba.as_ptr().cast(),
                1,
                1,
                true,
                &mut gen_sentinel,
            ),
            -1
        );
        assert_eq!(gen_sentinel, -77);
    }
    assert!(!renderer_remove_texture(handle, 0, 1));
    assert!(!renderer_remove_texture(handle, -1, 1));

    unsafe {
        assert_eq!(
            renderer_add_material(
                handle,
                std::ptr::null(),
                1.0,
                1.0,
                1.0,
                0.0,
                0.5,
                1.0,
                0,
                0.5,
                1.0,
                1.0,
                0.0,
                0.0,
                -1,
                -1,
                -1,
                -1,
                -1,
                -1,
                -1,
                -1,
                &mut gen_sentinel,
            ),
            -1
        );
        assert!(!renderer_update_material(
            handle,
            0,
            1,
            name.as_ptr(),
            1.0,
            1.0,
            1.0,
            0.0,
            0.5,
            1.0,
            0,
            0.5,
            1.0,
            1.0,
            0.0,
            0.0,
            -1,
            -1,
            -1,
            -1,
            -1,
            -1,
            -1,
            -1,
        ));
        assert_eq!(
            renderer_material_id_by_name(handle, std::ptr::null(), std::ptr::null_mut()),
            -1
        );
        assert_eq!(
            renderer_material_id_by_name(handle, name.as_ptr(), &mut gen_sentinel),
            -1
        );
        assert_eq!(
            renderer_mesh_id_by_name(handle, std::ptr::null(), std::ptr::null_mut()),
            -1
        );
        assert_eq!(
            renderer_mesh_id_by_name(handle, name.as_ptr(), &mut gen_sentinel),
            -1
        );
        assert!(!renderer_set_mesh_transform(handle, 0, 1, std::ptr::null()));
        assert!(!renderer_set_mesh_transform(
            handle,
            0,
            1,
            identity.as_ptr()
        ));
        assert!(!renderer_set_mesh_instances(
            handle,
            0,
            1,
            std::ptr::null(),
            -1
        ));
        assert!(!renderer_set_mesh_instances(
            handle,
            0,
            1,
            std::ptr::null(),
            0
        ));
        assert!(!renderer_set_mesh_instances(
            handle,
            0,
            1,
            std::ptr::null(),
            2
        ));
        assert!(!renderer_set_mesh_instances(
            handle,
            0,
            1,
            identity.as_ptr(),
            1
        ));
        assert_eq!(gen_sentinel, -77);
    }
    assert!(!renderer_remove_material(handle, 0, 1));
    assert!(!renderer_set_mesh_material(handle, 0, 1, -1, -1));
    assert!(!renderer_remove_mesh(handle, 0, 1));
    assert!(!renderer_clear_mesh_instances(handle, 0, 1));
    assert_eq!(renderer_mesh_instance_count(handle, 0, 1), -1);

    // GPU skeletal skinning exports (B-115).
    let joints = [0u16, 1, 2, 3];
    let weights = [1.0f32, 0.0, 0.0, 0.0];
    unsafe {
        assert!(!renderer_set_mesh_skin_influences(
            handle,
            0,
            1,
            std::ptr::null(),
            std::ptr::null(),
            -1,
        ));
        assert!(!renderer_set_mesh_skin_influences(
            handle,
            0,
            1,
            std::ptr::null(),
            std::ptr::null(),
            0,
        ));
        assert!(!renderer_set_mesh_skin_influences(
            handle,
            0,
            1,
            std::ptr::null(),
            weights.as_ptr(),
            1,
        ));
        assert!(!renderer_set_mesh_skin_influences(
            handle,
            0,
            1,
            joints.as_ptr(),
            std::ptr::null(),
            1,
        ));
        assert!(!renderer_set_mesh_skin_influences(
            handle,
            0,
            1,
            joints.as_ptr(),
            weights.as_ptr(),
            1,
        ));
        assert!(!renderer_set_mesh_skin_influences(
            handle,
            -1,
            1,
            joints.as_ptr(),
            weights.as_ptr(),
            1,
        ));
        assert!(!renderer_set_skin_palette(
            handle,
            -1,
            identity.as_ptr(),
            1,
        ));
        assert!(!renderer_set_skin_palette(handle, 0, std::ptr::null(), -1));
        assert!(!renderer_set_skin_palette(handle, 0, std::ptr::null(), 0));
        assert!(!renderer_set_skin_palette(handle, 0, std::ptr::null(), 1));
        assert!(!renderer_set_skin_palette(
            handle,
            0,
            identity.as_ptr(),
            129,
        ));
        assert!(!renderer_set_skin_palette(handle, 0, identity.as_ptr(), 1));
    }
    assert!(!renderer_clear_mesh_skin_influences(handle, 0, 1));
    assert!(!renderer_clear_mesh_skin_influences(handle, -1, 1));
    assert!(!renderer_set_mesh_skin_index(handle, 0, 1, -1));
    assert!(!renderer_set_mesh_skin_index(handle, 0, 1, 0));
    assert!(!renderer_set_mesh_skin_index(handle, -1, 1, 0));
    assert!(!renderer_clear_skin_palette(handle, -1));
    assert!(!renderer_clear_skin_palette(handle, 0));

    renderer_clear_overlay(handle);

    // Picking, resize, render, and free.
    let mut dist_sentinel = -12.5f32;
    unsafe {
        assert_eq!(
            renderer_pick_ray(
                handle,
                handle,
                0.0,
                0.0,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            ),
            -1
        );
        assert_eq!(
            renderer_pick_ray(handle, handle, 0.0, 0.0, &mut gen_sentinel, &mut dist_sentinel),
            -1
        );
    }
    assert_eq!(gen_sentinel, -77);
    assert_eq!(dist_sentinel, -12.5);

    assert!(!renderer_resize(handle, 0, 0));
    assert!(!renderer_resize(handle, -640, 480));
    assert!(!renderer_resize(handle, 800, 600));
    assert!(!renderer_render_with_extent(handle, handle, handle, 0, 0));
    assert!(!renderer_render_with_extent(handle, handle, handle, -1, 480));
    assert!(!renderer_render_with_extent(
        handle, handle, handle, 800, 600
    ));
    render(handle, handle, handle, handle);
    free_renderer(handle);
}

#[test]
fn ffi_renderer_invalid_zero_and_null_handles_do_not_panic() {
    for invalid in INVALID_HANDLES {
        assert_renderer_handle_rejected_safely(invalid);
    }
}

#[test]
fn ffi_camera_and_display_invalid_handles_do_not_panic() {
    let vert = CString::new("void main() {}").expect("CString");
    let frag = CString::new("void main() {}").expect("CString");

    for invalid in INVALID_HANDLES {
        assert_eq!(camera_set_aspect(invalid, 800.0, 600.0), 0);
        assert_eq!(camera_aim(invalid, 1.0, -1.0), 0);
        assert_eq!(camera_move_forward(invalid, 1.0), 0);
        assert_eq!(camera_move_backward(invalid, 1.0), 0);
        assert_eq!(camera_move_left(invalid, 1.0), 0);
        assert_eq!(camera_move_right(invalid, 1.0), 0);
        free_camera(invalid);

        window_hide(invalid);
        window_show(invalid);
        assert_eq!(get_events(invalid), 0);
        assert!(display_closed(invalid));
        assert!(events_empty(invalid));
        print_events(invalid);
        assert!(!key_pressed(invalid, 0));
        assert!(!key_released(invalid, -1));
        assert_eq!(mouse_moved(invalid), 0);
        assert!(!mouse_pressed_left(invalid));
        assert!(!mouse_pressed_right(invalid));
        assert!(!mouse_released_left(invalid));
        assert!(!mouse_released_right(invalid));
        assert_eq!(mouse_x(invalid), 0);
        assert_eq!(mouse_y(invalid), 0);
        assert!(console_is_closed(invalid));
        assert!(read_console_buffer(invalid).is_null());
        wait_console_quit(invalid);

        assert_eq!(shader_default(invalid), 0);
        unsafe {
            assert!(!shader_source_is_valid(
                std::ptr::null(),
                std::ptr::null(),
                invalid,
            ));
            assert!(!shader_source_is_valid(vert.as_ptr(), frag.as_ptr(), invalid));
        }

        free_display(invalid);
        free_shader(invalid);
        free_events(invalid);
        free_mouse(invalid);
    }

    unsafe {
        free_console_buffer(std::ptr::null_mut());
    }
}

#[test]
fn ffi_wrong_kind_handle_is_rejected_without_corrupting_camera() {
    let cam = create_camera(800.0, 600.0);
    assert_ne!(cam, 0);

    // Passing a live CAMERA handle to renderer/display/shader/input exports must
    // fail safely and leave the camera entry alive.
    assert_renderer_handle_rejected_safely(cam);
    window_hide(cam);
    window_show(cam);
    assert_eq!(get_events(cam), 0);
    assert!(display_closed(cam));
    assert!(events_empty(cam));
    assert_eq!(shader_default(cam), 0);
    free_display(cam);
    free_shader(cam);
    free_events(cam);
    free_mouse(cam);

    assert_eq!(camera_aim(cam, 2.0, 3.0), cam);
    assert_eq!(camera_set_aspect(cam, 1280.0, 720.0), cam);
    free_camera(cam);
    assert_eq!(camera_aim(cam, 0.0, 0.0), 0);
}

// ---------------------------------------------------------------------------
// 2. Recursive Vulkan local-shadow Drop teardown contract
// ---------------------------------------------------------------------------

#[test]
fn vulkan_local_shadow_resources_are_destroyed_in_drop() {
    let vulkan_dir = repo_root().join("src").join("backend").join("vulkan");
    let mut files = Vec::new();
    collect_rs_files(&vulkan_dir, &mut files);
    files.sort();
    assert!(
        !files.is_empty(),
        "expected Rust source files under {}",
        vulkan_dir.display()
    );

    let mut helper_body: Option<(PathBuf, String)> = None;
    let mut drop_body: Option<(PathBuf, String)> = None;

    for path in &files {
        let src = fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        if helper_body.is_none() {
            if let Some(pos) = src.find("fn destroy_local_shadow_resources(&mut self)") {
                let block = extract_brace_block(&src, pos)
                    .unwrap_or_else(|| panic!("unbalanced destroy_local_shadow_resources in {}", path.display()));
                helper_body = Some((path.clone(), block.to_string()));
            }
        }
        if drop_body.is_none() {
            if let Some(pos) = src.find("impl Drop for VulkanState") {
                let block = extract_brace_block(&src, pos)
                    .unwrap_or_else(|| panic!("unbalanced impl Drop for VulkanState in {}", path.display()));
                drop_body = Some((path.clone(), block.to_string()));
            }
        }
    }

    let (helper_path, helper) = helper_body.expect(
        "fn destroy_local_shadow_resources(&mut self) must be defined under src/backend/vulkan/",
    );
    for (field, destroy_call) in [
        ("local_shadow_framebuffers", "destroy_framebuffer"),
        ("local_shadow_layer_views", "destroy_image_view"),
        ("local_shadow_cube_view", "destroy_image_view"),
        ("local_shadow_image", "destroy_image"),
        ("local_shadow_memory", "free_memory"),
    ] {
        assert!(
            helper.contains(field) && helper.contains(destroy_call),
            "{}: destroy_local_shadow_resources must clean up `{field}` via `{destroy_call}`",
            helper_path.display()
        );
    }

    let (drop_path, drop_impl) = drop_body
        .expect("impl Drop for VulkanState must be defined under src/backend/vulkan/");
    let wait_pos = drop_impl
        .find("device_wait_idle")
        .unwrap_or_else(|| panic!("{}: Drop must wait for device idle before teardown", drop_path.display()));
    let helper_call_pos = drop_impl
        .find("self.destroy_local_shadow_resources()")
        .unwrap_or_else(|| {
            panic!(
                "{}: Drop for VulkanState must invoke self.destroy_local_shadow_resources()",
                drop_path.display()
            )
        });
    assert!(
        wait_pos < helper_call_pos,
        "{}: device_wait_idle must run before destroy_local_shadow_resources()",
        drop_path.display()
    );
    assert!(
        drop_impl.contains("local_shadow_sampler") && drop_impl.contains("destroy_sampler"),
        "{}: Drop for VulkanState must destroy local_shadow_sampler",
        drop_path.display()
    );
}

// ---------------------------------------------------------------------------
// 3. CI workflow build-gate checks (shader compilers + wasm32 no-default-features)
// ---------------------------------------------------------------------------

fn find_step_block<'a>(workflow: &'a str, needle: &str) -> (usize, &'a str) {
    let lines: Vec<&str> = workflow.lines().collect();
    let hit = lines
        .iter()
        .position(|line| line.contains(needle))
        .unwrap_or_else(|| panic!("workflow missing `{needle}`"));

    // Walk backward to the enclosing `- name:` step header.
    let mut start = hit;
    while start > 0 {
        let trimmed = lines[start].trim_start();
        if trimmed.starts_with("- name:") || trimmed.starts_with("- ") {
            break;
        }
        start -= 1;
    }
    let step_indent = lines[start].len() - lines[start].trim_start().len();

    // Walk forward until the next line at <= step_indent (ignoring blank/comment lines).
    let mut end = start + 1;
    while end < lines.len() {
        let trimmed = lines[end].trim();
        if !trimmed.is_empty() && !trimmed.starts_with('#') {
            let indent = lines[end].len() - lines[end].trim_start().len();
            if indent <= step_indent {
                break;
            }
        }
        end += 1;
    }

    let start_byte: usize = workflow
        .split_inclusive('\n')
        .take(start)
        .map(str::len)
        .sum();
    let end_byte: usize = workflow
        .split_inclusive('\n')
        .take(end)
        .map(str::len)
        .sum();
    (step_indent, &workflow[start_byte..end_byte])
}

#[test]
fn ci_workflows_install_shader_compilers_and_gate_wasm32_build() {
    let ci = read_repo_file(".github/workflows/ci.yml");
    assert!(
        ci.contains("glslang-tools"),
        "ci.yml must install glslang-tools on Linux jobs"
    );
    assert!(
        ci.contains("glslang") && ci.contains("windows-x86_64-release.zip"),
        "ci.yml must install glslang on Windows"
    );
    assert!(
        ci.contains("brew install shaderc"),
        "ci.yml must install shaderc on macOS"
    );
    for job_marker in [
        "build-and-test:",
        "build-and-test-macos:",
        "sqlite:",
        "asset-format-e2e:",
    ] {
        assert!(ci.contains(job_marker), "ci.yml missing job {job_marker}");
    }

    let wasm = read_repo_file(".github/workflows/wasm.yml");
    assert!(
        wasm.contains("glslang-tools") || wasm.contains("shaderc") || wasm.contains("glslang"),
        "wasm.yml must install a shader compiler"
    );
    assert!(
        !wasm.contains("continue-on-error: true"),
        "wasm.yml must not silence build failures with continue-on-error: true"
    );

    let lib_cmd = "cargo check --lib --target wasm32-unknown-unknown --no-default-features";
    let (_, lib_step) = find_step_block(&wasm, lib_cmd);
    assert!(
        !lib_step.contains("continue-on-error"),
        "wasm32 library check step must be a hard gate (no continue-on-error):\n{lib_step}"
    );

    let example_cmd = "cargo build --example wasm_triangle";
    let (_, example_step) = find_step_block(&wasm, example_cmd);
    assert!(
        example_step.contains("--target wasm32-unknown-unknown")
            && example_step.contains("--no-default-features"),
        "wasm_triangle step must build for wasm32-unknown-unknown with --no-default-features:\n{example_step}"
    );
    assert!(
        !example_step.contains("continue-on-error"),
        "wasm_triangle build step must not use continue-on-error:\n{example_step}"
    );
}
