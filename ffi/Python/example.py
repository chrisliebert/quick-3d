#!/usr/bin/env python3
# Copyright (C) 2016-2026 Chris Liebert
"""Interactive Python FFI example for quick-3d (ash/Vulkan + winit 0.30)."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Optional

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import quick3dwrapper as q3d


def find_default_scene() -> Optional[Path]:
    repo_root = _SCRIPT_DIR.parents[1]
    candidates = (
        Path("test.bin.gz"),
        Path("../../test.bin.gz"),
        Path("../../../test.bin.gz"),
        repo_root / "test.bin.gz",
        Path("cache/scene.obj.q3d2.bin"),
        Path("../../cache/scene.obj.q3d2.bin"),
        Path("../../../cache/scene.obj.q3d2.bin"),
        repo_root / "cache" / "scene.obj.q3d2.bin",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    screen_width = 1280
    screen_height = 720

    scene_path = Path(args[0]) if args else find_default_scene()
    if scene_path is None:
        prog = sys.argv[0] if sys.argv else "example.py"
        print(
            f"Usage: {prog} <scene.bin.gz | scene.bin | scene.q3d2.bin>\n"
            "Unable to locate default test.bin.gz or cache/scene.obj.q3d2.bin.",
            file=sys.stderr,
        )
        return 1

    scene_str = str(scene_path)
    is_compressed = scene_str.endswith(".bin.gz")
    is_binary = not is_compressed and scene_str.endswith(".bin")
    if not is_compressed and not is_binary:
        print(
            f"Unsupported scene extension for Python FFI: {scene_str!r}\n"
            "Pass a .bin.gz or .bin / .q3d2.bin file (see quick3d.h for C FFI exports).",
            file=sys.stderr,
        )
        return 1

    if not scene_path.is_file():
        print(f"Scene file not found: {scene_str}", file=sys.stderr)
        return 1

    display = None
    shader = None
    renderer = None
    camera = None

    try:
        # Create hidden display during Vulkan & scene initialization, then reveal.
        display = q3d.create_hidden_display(
            screen_width, screen_height, "Quick3D Python Example (Vulkan)"
        )
        shader = q3d.shader_default(display)
        renderer = (
            q3d.create_renderer_from_compressed_binary(scene_str, display)
            if is_compressed
            else q3d.create_renderer_from_binary(scene_str, display)
        )

        # Position camera in an elevated 3/4 view matching the modernized C/Rust examples.
        camera = q3d.create_camera(float(screen_width), float(screen_height))
        camera = q3d.camera_aim(camera, 50.0, -28.0)
        camera = q3d.camera_move_backward(camera, 12.5)

        q3d.window_show(display)

        running = True
        key_forward = False
        key_backward = False
        key_left = False
        key_right = False
        key_sprint = False

        dragging = False
        has_last_mouse = False
        last_mouse_x = 0
        last_mouse_y = 0

        base_speed = 0.08
        mouse_sensitivity = 0.35

        while running:
            q3d.render(renderer, shader, camera, display)

            events = q3d.get_events(display)
            try:
                if q3d.display_closed(events) or q3d.key_pressed(events, q3d.ESCAPE):
                    running = False

                if q3d.key_pressed(events, q3d.W) or q3d.key_pressed(events, q3d.UP):
                    key_forward = True
                if q3d.key_released(events, q3d.W) or q3d.key_released(events, q3d.UP):
                    key_forward = False

                if q3d.key_pressed(events, q3d.S) or q3d.key_pressed(events, q3d.DOWN):
                    key_backward = True
                if q3d.key_released(events, q3d.S) or q3d.key_released(events, q3d.DOWN):
                    key_backward = False

                if q3d.key_pressed(events, q3d.A) or q3d.key_pressed(events, q3d.LEFT):
                    key_left = True
                if q3d.key_released(events, q3d.A) or q3d.key_released(events, q3d.LEFT):
                    key_left = False

                if q3d.key_pressed(events, q3d.D) or q3d.key_pressed(events, q3d.RIGHT):
                    key_right = True
                if q3d.key_released(events, q3d.D) or q3d.key_released(events, q3d.RIGHT):
                    key_right = False

                if q3d.key_pressed(events, q3d.LSHIFT) or q3d.key_pressed(events, q3d.RSHIFT):
                    key_sprint = True
                if q3d.key_released(events, q3d.LSHIFT) or q3d.key_released(events, q3d.RSHIFT):
                    key_sprint = False

                if q3d.mouse_pressed_left(events):
                    dragging = True
                    has_last_mouse = False
                if q3d.mouse_released_left(events):
                    dragging = False
                    has_last_mouse = False

                mouse = q3d.mouse_moved(events)
                try:
                    if mouse is not None and (mouse.x != 0 or mouse.y != 0):
                        if dragging:
                            if has_last_mouse:
                                dx = float(last_mouse_x - mouse.x) * mouse_sensitivity
                                dy = float(last_mouse_y - mouse.y) * mouse_sensitivity
                                camera = q3d.camera_aim(camera, dx, dy)
                            has_last_mouse = True
                        last_mouse_x = mouse.x
                        last_mouse_y = mouse.y
                finally:
                    q3d.free_mouse(mouse)
            finally:
                q3d.free_events(events)

            speed = base_speed * 2.5 if key_sprint else base_speed
            if key_forward:
                camera = q3d.camera_move_forward(camera, speed)
            if key_backward:
                camera = q3d.camera_move_backward(camera, speed)
            if key_left:
                camera = q3d.camera_move_left(camera, speed)
            if key_right:
                camera = q3d.camera_move_right(camera, speed)

            q3d.thread_sleep(1)
    finally:
        if shader is not None:
            q3d.free_shader(shader)
        if renderer is not None:
            q3d.free_renderer(renderer)
        if camera is not None:
            q3d.free_camera(camera)
        if display is not None:
            q3d.free_display(display)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
