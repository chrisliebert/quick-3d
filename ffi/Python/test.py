#!/usr/bin/env python3
# Copyright (C) 2016-2026 Chris Liebert
"""Smoke test for quick-3d Python FFI bindings (headless + hidden-display Vulkan)."""

from __future__ import annotations

import argparse
from pathlib import Path
import struct
import sys
import tempfile
from typing import Optional

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import quick3dwrapper as q3d

EXPECTED_EXPORTS = (
    "create_display",
    "create_hidden_display",
    "window_hide",
    "window_show",
    "free_display",
    "thread_sleep",
    "thread_yield",
    "create_camera",
    "camera_look_at",
    "camera_set_aspect",
    "camera_aim",
    "camera_move_forward",
    "camera_move_backward",
    "camera_move_left",
    "camera_move_right",
    "free_camera",
    "create_renderer_from_obj",
    "create_renderer_from_binary",
    "create_renderer_from_compressed_binary",
    "create_renderer_from_db_loader",
    "renderer_set_skybox_enabled",
    "renderer_is_skybox_enabled",
    "renderer_set_shadows_enabled",
    "renderer_is_shadows_enabled",
    "renderer_set_reflections_enabled",
    "renderer_is_reflections_enabled",
    "renderer_set_ray_tracing_enabled",
    "renderer_is_ray_tracing_enabled",
    "renderer_is_ray_tracing_supported",
    "renderer_is_webgpu_available",
    "renderer_set_preferred_backend",
    "renderer_preferred_backend",
    "renderer_backend_kind",
    "renderer_is_downlevel",
    "renderer_is_device_lost",
    "renderer_get_capabilities",
    "renderer_set_local_lights_enabled",
    "renderer_is_local_lights_enabled",
    "renderer_add_point_light",
    "renderer_add_spot_light",
    "renderer_remove_light",
    "renderer_set_light_transform",
    "renderer_light_count",
    "renderer_set_shadow_cascades",
    "renderer_shadow_cascade_count",
    "renderer_set_tonemapping_enabled",
    "renderer_is_tonemapping_enabled",
    "renderer_set_post_chain",
    "renderer_set_post_pass_enabled",
    "renderer_is_post_pass_enabled",
    "renderer_post_pass_count",
    "renderer_add_reflection_probe",
    "renderer_remove_reflection_probe",
    "renderer_bake_reflection_probes",
    "renderer_reflection_probe_count",
    "renderer_set_auto_instancing_enabled",
    "renderer_is_auto_instancing_enabled",
    "renderer_set_forward_plus_enabled",
    "renderer_is_forward_plus_enabled",
    "renderer_set_oit_enabled",
    "renderer_is_oit_enabled",
    "renderer_set_local_light_shadows_enabled",
    "renderer_is_local_light_shadows_enabled",
    "renderer_shader_permutation_cache_stats",
    "renderer_upload_texture",
    "renderer_remove_texture",
    "renderer_add_material",
    "renderer_update_material",
    "renderer_remove_material",
    "renderer_material_id_by_name",
    "renderer_set_mesh_material",
    "renderer_mesh_id_by_name",
    "renderer_set_mesh_transform",
    "renderer_remove_mesh",
    "renderer_set_mesh_instances",
    "renderer_clear_mesh_instances",
    "renderer_mesh_instance_count",
    "renderer_set_mesh_skin_influences",
    "renderer_clear_mesh_skin_influences",
    "renderer_set_mesh_skin_index",
    "renderer_set_skin_palette",
    "renderer_clear_skin_palette",
    "renderer_clear_overlay",
    "renderer_pick_ray",
    "renderer_resize",
    "renderer_render_with_extent",
    "render",
    "free_renderer",
    "shader_default",
    "get_shader_from_dbloader",
    "get_shader_from_source",
    "shader_source_is_valid",
    "free_shader",
    "get_events",
    "display_closed",
    "events_empty",
    "print_events",
    "key_pressed",
    "key_released",
    "mouse_pressed_left",
    "mouse_pressed_right",
    "mouse_released_left",
    "mouse_released_right",
    "mouse_moved",
    "free_mouse",
    "mouse_x",
    "mouse_y",
    "free_events",
    "create_console_reader",
    "console_is_closed",
    "read_console_buffer",
    "free_console_buffer",
    "wait_console_quit",
    "create_db_loader",
    "free_db_loader",
    "obj2sqlite",
    "obj2bin",
    "obj2compressed",
)


def find_test_scene(explicit: Optional[str] = None) -> Optional[Path]:
    if explicit:
        return Path(explicit)
    repo_root = _SCRIPT_DIR.parents[1]
    for candidate in (
        Path("test.bin.gz"),
        Path("../../test.bin.gz"),
        Path("../../../test.bin.gz"),
        repo_root / "test.bin.gz",
    ):
        if candidate.is_file():
            return candidate
    return None


def verify_headless() -> None:
    for symbol in EXPECTED_EXPORTS:
        attr = getattr(q3d, symbol, None)
        assert callable(attr), f"Missing or non-callable FFI export: {symbol}"
        assert symbol in q3d.__all__, f"Export missing from __all__: {symbol}"

    assert q3d.KEY1 == 0
    assert q3d.A == 10
    assert q3d.Z == 35
    assert q3d.ESCAPE == 36
    assert q3d.LEFT == 61
    assert q3d.UP == 62
    assert q3d.RIGHT == 63
    assert q3d.DOWN == 64
    assert q3d.YEN == 148
    assert hasattr(q3d, "KeyCode")
    assert q3d.KeyCode.ESCAPE == q3d.ESCAPE
    assert q3d.KeyCode.W == q3d.W

    sample_mouse = q3d.Mouse()
    assert hasattr(sample_mouse, "x") and hasattr(sample_mouse, "y")

    camera = q3d.create_camera(640.0, 480.0)
    assert camera
    try:
        camera = q3d.camera_set_aspect(camera, 800.0, 600.0)
        camera = q3d.camera_move_backward(camera, 8.0)
        assert camera
        camera = q3d.camera_move_forward(camera, 1.0)
        assert camera
        camera = q3d.camera_move_left(camera, 0.5)
        assert camera
        camera = q3d.camera_move_right(camera, 0.5)
        assert camera
        camera = q3d.camera_aim(camera, 15.0, -10.0)
        assert camera
    finally:
        q3d.free_camera(camera)

    look_cam = q3d.camera_look_at(800.0, 600.0, 7.2, 4.6, 11.2, 1.0, 1.2, 1.4)
    assert look_cam
    q3d.free_camera(look_cam)

    stale_camera = q3d.create_camera(320.0, 240.0)
    q3d.free_camera(stale_camera)
    replacement_camera = q3d.create_camera(320.0, 240.0)
    try:
        assert replacement_camera != stale_camera
        assert q3d.camera_aim(stale_camera, 1.0, 1.0) == 0
        assert q3d.camera_aim(replacement_camera, 1.0, 1.0) == replacement_camera
    finally:
        q3d.free_camera(replacement_camera)

    repo_root = _SCRIPT_DIR.parents[1]
    tracked_obj = repo_root / "ffi" / "Lua" / "models" / "test.obj"
    if tracked_obj.is_file():
        with tempfile.TemporaryDirectory(prefix="q3d_py_obj_") as tmpdir:
            out_bin = Path(tmpdir) / "out.bin"
            out_gz = Path(tmpdir) / "out.bin.gz"
            q3d.obj2bin(tracked_obj, out_bin)
            q3d.obj2compressed(tracked_obj, out_gz)
            assert out_bin.is_file() and out_bin.stat().st_size > 0
            assert out_gz.is_file() and out_gz.stat().st_size > 0

    q3d.free_console_buffer(None)
    q3d.thread_sleep(10)
    q3d.thread_yield()

    # Backend selection & capability queries (B-170)
    assert isinstance(q3d.renderer_is_webgpu_available(), bool)
    prev_backend = q3d.renderer_preferred_backend()
    assert q3d.renderer_set_preferred_backend(q3d.BACKEND_AUTO) is True
    assert q3d.renderer_preferred_backend() == q3d.BACKEND_AUTO
    assert q3d.renderer_set_preferred_backend(99) is False
    assert q3d.renderer_set_preferred_backend(q3d.BACKEND_WEBGPU) == q3d.renderer_is_webgpu_available()
    assert q3d.renderer_set_preferred_backend(prev_backend) is True
    assert q3d.renderer_backend_kind(0) == q3d.BACKEND_AUTO
    assert q3d.renderer_is_downlevel(0) is False
    assert q3d.renderer_is_device_lost(0) is False
    assert q3d.renderer_get_capabilities(0) is None


def _write_minimal_q3d2_scene(path: Path) -> None:
    """Write a minimal single-triangle Q3D2 binary file for create_renderer_from_binary."""
    def pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<I", len(b)) + b

    buf = bytearray(b"Q3D2")
    buf += struct.pack("<I", 1)
    buf += pack_str("q3d2_mat")
    buf += struct.pack("<3f", 0.9, 0.85, 0.8)
    buf += pack_str("")
    buf += struct.pack("<I", 1)
    buf += pack_str("q3d2_tri")
    buf += struct.pack("<I", 0)
    buf += struct.pack("<f", 1.0)
    buf += struct.pack("<3f", 0.0, 0.0, 0.0)
    buf += struct.pack(
        "<16f",
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    )
    verts = (
        (0.0, 0.5, 0.0, 0.0, 0.0, 1.0, 0.5, 1.0),
        (-0.5, -0.5, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0),
        (0.5, -0.5, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0),
    )
    buf += struct.pack("<Q", len(verts))
    for v in verts:
        buf += struct.pack("<8f", *v)
    buf += struct.pack("<Q", 3)
    buf += struct.pack("<3I", 0, 1, 2)
    buf += struct.pack("<I", 0)
    path.write_bytes(bytes(buf))


def verify_hidden_display_vulkan(scene_path: Path) -> None:
    assert scene_path.is_file(), f"Test scene not found: {scene_path}"

    width, height = 640, 480
    display = None
    camera = None
    shader = None
    custom_shader = None
    renderer = None
    q3d2_renderer = None

    try:
        display = q3d.create_hidden_display(width, height, "Quick3D Python FFI Test")
        assert display
        q3d.window_hide(display)

        camera = q3d.create_camera(float(width), float(height))
        assert camera
        camera = q3d.camera_move_backward(camera, 8.0)
        camera = q3d.camera_move_forward(camera, 1.0)
        camera = q3d.camera_move_left(camera, 0.5)
        camera = q3d.camera_move_right(camera, 0.5)
        camera = q3d.camera_aim(camera, 15.0, -10.0)
        assert camera

        shader = q3d.shader_default(display)
        assert shader
        assert q3d.shader_source_is_valid("void main(){}", "void main(){}", display) is True
        assert q3d.shader_source_is_valid("", "", display) is False
        assert q3d.shader_source_is_valid(None, None, display) is False
        custom_shader = q3d.get_shader_from_source("void main(){}", "void main(){}", display)
        assert custom_shader
        try:
            q3d.key_pressed(None, q3d.ESCAPE)
            raise AssertionError("expected ValueError for null event handle")
        except ValueError:
            pass

        events = q3d.get_events(display)
        assert events
        try:
            assert isinstance(q3d.events_empty(events), bool)
            assert q3d.display_closed(events) is False
            assert q3d.key_pressed(events, q3d.ESCAPE) is False
            assert q3d.key_released(events, q3d.W) is False
            assert q3d.key_pressed(events, 999) is False
            assert q3d.key_released(events, -1) is False
            assert q3d.mouse_pressed_left(events) is False
            assert q3d.mouse_pressed_right(events) is False
            assert q3d.mouse_released_left(events) is False
            assert q3d.mouse_released_right(events) is False
            mouse = q3d.mouse_moved(events)
            assert mouse is not None
            try:
                assert isinstance(mouse.x, int)
                assert isinstance(mouse.y, int)
            finally:
                q3d.free_mouse(mouse)
        finally:
            q3d.free_events(events)

        renderer = q3d.create_renderer_from_compressed_binary(str(scene_path), display)
        assert renderer
        assert q3d.renderer_is_skybox_enabled(renderer) is True
        q3d.renderer_set_skybox_enabled(renderer, False)
        assert q3d.renderer_is_skybox_enabled(renderer) is False
        q3d.renderer_set_skybox_enabled(renderer, True)
        assert q3d.renderer_is_shadows_enabled(renderer) is True
        q3d.renderer_set_shadows_enabled(renderer, False)
        assert q3d.renderer_is_shadows_enabled(renderer) is False
        q3d.render(renderer, shader, camera, display)
        q3d.renderer_set_shadows_enabled(renderer, True)
        q3d.render(renderer, shader, camera, display)
        assert q3d.renderer_is_reflections_enabled(renderer) is True
        q3d.renderer_set_reflections_enabled(renderer, False)
        assert q3d.renderer_is_reflections_enabled(renderer) is False
        q3d.renderer_set_reflections_enabled(renderer, True)
        assert q3d.renderer_is_ray_tracing_enabled(renderer) is False
        q3d.renderer_set_ray_tracing_enabled(renderer, True)
        if q3d.renderer_is_ray_tracing_supported(renderer):
            assert q3d.renderer_is_ray_tracing_enabled(renderer) is True
            q3d.renderer_set_ray_tracing_enabled(renderer, False)
            assert q3d.renderer_is_ray_tracing_enabled(renderer) is False
        else:
            assert q3d.renderer_is_ray_tracing_enabled(renderer) is False

        # Exercise new v0.2.0+ C ABI: linear/sRGB textures, runtime PBR materials,
        # mesh lookup, instancing, ray picking, overlay clear, and render_with_extent.
        albedo = q3d.renderer_upload_texture(renderer, "py_albedo", b"\xff\x80\x40\xff", 1, 1, linear=False)
        normal = q3d.renderer_upload_texture(renderer, "py_normal", b"\x80\x80\xff\xff", 1, 1, linear=True)
        assert albedo is not None and normal is not None
        mat = q3d.renderer_add_material(
            renderer,
            "py_pbr",
            diffuse=(0.9, 0.5, 0.2),
            metallic_factor=1.0,
            roughness_factor=0.35,
            opacity=1.0,
            alpha_mode=0,
            albedo_tex=albedo,
            normal_tex=normal,
        )
        assert mat is not None
        assert q3d.renderer_material_id_by_name(renderer, "py_pbr") == mat
        assert q3d.renderer_update_material(
            renderer, mat, "py_pbr", diffuse=(0.5, 0.8, 0.9), metallic_factor=0.5, roughness_factor=0.5,
            albedo_tex=albedo, normal_tex=normal,
        )
        mesh = q3d.renderer_mesh_id_by_name(renderer, "Torus")
        if mesh is not None:
            assert q3d.renderer_set_mesh_material(renderer, mesh, mat)
            assert q3d.renderer_mesh_instance_count(renderer, mesh[0], mesh[1]) == 1
            ident = [1.0, 0.0, 0.0, 0.0,  0.0, 1.0, 0.0, 0.0,  0.0, 0.0, 1.0, 0.0,  0.0, 0.0, 0.0, 1.0]
            assert q3d.renderer_set_mesh_instances(renderer, mesh, ident + ident)
            assert q3d.renderer_mesh_instance_count(renderer, mesh[0], mesh[1]) == 2
            assert q3d.renderer_clear_mesh_instances(renderer, mesh[0], mesh[1])
            assert q3d.renderer_mesh_instance_count(renderer, mesh[0], mesh[1]) == 1
        q3d.renderer_clear_overlay(renderer)
        _ = q3d.renderer_pick_ray(renderer, camera, 0.0, 0.0)
        assert q3d.renderer_render_with_extent(renderer, shader, camera, width, height)
        assert q3d.renderer_remove_material(renderer, mat[0], mat[1])
        assert not q3d.renderer_remove_material(renderer, mat[0], mat[1])
        assert q3d.renderer_remove_texture(renderer, normal[0], normal[1])
        assert q3d.renderer_remove_texture(renderer, albedo[0], albedo[1])

        q3d.render(renderer, shader, camera, display)
        q3d.render(renderer, custom_shader, camera, display)
        q3d.free_renderer(renderer)
        renderer = None

        tracked_obj = _SCRIPT_DIR.parents[1] / "ffi" / "Lua" / "models" / "test.obj"
        if tracked_obj.is_file():
            obj_renderer = q3d.create_renderer_from_obj(str(tracked_obj), display)
            assert obj_renderer
            try:
                q3d.render(obj_renderer, shader, camera, display)
            finally:
                q3d.free_renderer(obj_renderer)

        with tempfile.TemporaryDirectory(prefix="q3d_py_ffi_") as tmpdir:
            q3d2_path = Path(tmpdir) / "tri.q3d2.bin"
            _write_minimal_q3d2_scene(q3d2_path)
            q3d2_renderer = q3d.create_renderer_from_binary(str(q3d2_path), display)
            assert q3d2_renderer
            q3d.render(q3d2_renderer, shader, camera, display)
    finally:
        if q3d2_renderer is not None:
            q3d.free_renderer(q3d2_renderer)
        if renderer is not None:
            q3d.free_renderer(renderer)
        if custom_shader is not None:
            q3d.free_shader(custom_shader)
        if shader is not None:
            q3d.free_shader(shader)
        if camera is not None:
            q3d.free_camera(camera)
        if display is not None:
            q3d.free_display(display)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Smoke test for quick-3d Python bindings.")
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run only pure-headless checks without creating a hidden display or Vulkan renderer.",
    )
    parser.add_argument(
        "--scene",
        default=None,
        help="Path to compressed binary test scene (defaults to test.bin.gz).",
    )
    args = parser.parse_args(argv)

    verify_headless()
    backend = getattr(q3d, "_BACKEND", "unknown")

    if args.headless:
        print(f"PASS: Python FFI smoke test (headless, backend={backend})")
        return 0

    scene_path = find_test_scene(args.scene)
    if scene_path is None:
        raise FileNotFoundError("Unable to locate test.bin.gz for hidden-display render smoke test")
    verify_hidden_display_vulkan(scene_path)
    print(f"PASS: Python FFI smoke test (hidden Vulkan display + render, backend={backend})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
