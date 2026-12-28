# Copyright (C) 2016-2026 Chris Liebert
"""Python bindings for quick-3d (SWIG extension with automatic ctypes fallback).

When the compiled SWIG extension ``_quick3dwrapper`` is present on ``sys.path``
(or in ``QUICK3D_PYTHON_SWIG_DIR``), this module delegates to the SWIG wrapper.
Otherwise it loads the ``quick3d`` shared library via ``ctypes`` and exposes the
exact C ABI surface declared in ``quick3d.h``.
"""

from __future__ import annotations

import ctypes
import ctypes.util
from enum import IntEnum
import importlib
import importlib.util
import os
from pathlib import Path
import sys
from typing import Any, Optional, Union

_KEYCODE_NAMES = (
    "KEY1", "KEY2", "KEY3", "KEY4", "KEY5", "KEY6", "KEY7", "KEY8", "KEY9", "KEY0",
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M",
    "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z",
    "ESCAPE",
    "F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9", "F10", "F11", "F12", "F13", "F14", "F15",
    "SNAPSHOT", "SCROLL", "PAUSE", "INSERT", "HOME", "DELETE", "END", "PAGEDOWN", "PAGEUP",
    "LEFT", "UP", "RIGHT", "DOWN", "BACK", "RETURN", "SPACE", "NUMLOCK",
    "NUMPAD0", "NUMPAD1", "NUMPAD2", "NUMPAD3", "NUMPAD4", "NUMPAD5", "NUMPAD6", "NUMPAD7", "NUMPAD8", "NUMPAD9",
    "ABNTC1", "ABNTC2", "ADD", "APOSTROPHE", "APPS", "AT", "AX", "BACKSLASH", "CALCULATOR", "CAPITAL", "COLON", "COMMA",
    "CONVERT", "DECIMAL", "DIVIDE", "EQUALS", "GRAVE", "KANA", "KANJI", "LALT", "LBRACKET", "LCONTROL", "LMENU", "LSHIFT", "LWIN",
    "MAIL", "MEDIASELECT", "MEDIASTOP", "MINUS", "MULTIPLY", "MUTE", "MYCOMPUTER", "NAVIGATEFORWARD", "NAVIGATEBACKWARD", "NEXTTRACK",
    "NOCONVERT", "NUMPADCOMMA", "NUMPADENTER", "NUMPADEQUALS", "OEM102", "PERIOD", "PLAYPAUSE", "POWER", "PREVTRACK", "RALT", "RBRACKET",
    "RCONTROL", "RMENU", "RSHIFT", "RWIN", "SEMICOLON", "SLASH", "SLEEP", "STOP", "SUBTRACT", "SYSRQ", "TAB", "UNDERLINE", "UNLABELED",
    "VOLUMEDOWN", "VOLUMEUP", "WAKE", "WEBBACK", "WEBFAVORITES", "WEBFORWARD", "WEBHOME", "WEBREFRESH", "WEBSEARCH", "WEBSTOP", "YEN",
)

KeyCode = IntEnum("KeyCode", {name: idx for idx, name in enumerate(_KEYCODE_NAMES)})

for _key_member in KeyCode:
    globals()[_key_member.name] = _key_member.value

_FUNCTION_NAMES = (
    # Display & thread lifecycle
    "create_display",
    "create_hidden_display",
    "window_hide",
    "window_show",
    "free_display",
    "thread_sleep",
    "thread_yield",
    # Camera
    "create_camera",
    "camera_look_at",
    "camera_set_aspect",
    "camera_aim",
    "camera_move_forward",
    "camera_move_backward",
    "camera_move_left",
    "camera_move_right",
    "free_camera",
    # Renderer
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
    # Shader
    "shader_default",
    "get_shader_from_dbloader",
    "get_shader_from_source",
    "shader_source_is_valid",
    "free_shader",
    # Input & window events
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
    # Asynchronous stdin console reader
    "create_console_reader",
    "console_is_closed",
    "read_console_buffer",
    "free_console_buffer",
    "wait_console_quit",
    # Optional SQLite loader & OBJ conversion helpers
    "create_db_loader",
    "free_db_loader",
    "obj2sqlite",
    "obj2bin",
    "obj2compressed",
)

# Canonical compositor pass names accepted by renderer_set_post_chain /
# renderer_set_post_pass_enabled / renderer_is_post_pass_enabled (case-insensitive).
# See ffi/c-abi-coverage.md for accepted aliases and the OIT backend-flag caveat.
POST_PASS_LIT = "lit"
POST_PASS_SSAO = "ssao"
POST_PASS_SSR = "ssr"
POST_PASS_OIT = "oit"
POST_PASS_BLOOM = "bloom"
POST_PASS_TONEMAP = "tonemap"
POST_PASS_UI = "ui"
POST_PASS_NAMES = (
    POST_PASS_LIT,
    POST_PASS_SSAO,
    POST_PASS_SSR,
    POST_PASS_OIT,
    POST_PASS_BLOOM,
    POST_PASS_TONEMAP,
    POST_PASS_UI,
)
DEFAULT_POST_CHAIN_PASSES = (
    POST_PASS_LIT,
    POST_PASS_SSAO,
    POST_PASS_SSR,
    POST_PASS_BLOOM,
    POST_PASS_TONEMAP,
    POST_PASS_UI,
)

# Backend preference / kind constants accepted by renderer_set_preferred_backend
# and returned by renderer_preferred_backend / renderer_backend_kind (B-170).
BACKEND_AUTO = 0
BACKEND_VULKAN = 1
BACKEND_METAL = 2
BACKEND_WEBGPU = 3

__all__ = [
    "KeyCode",
    "Mouse",
    "BACKEND_AUTO",
    "BACKEND_VULKAN",
    "BACKEND_METAL",
    "BACKEND_WEBGPU",
    "POST_PASS_LIT",
    "POST_PASS_SSAO",
    "POST_PASS_SSR",
    "POST_PASS_OIT",
    "POST_PASS_BLOOM",
    "POST_PASS_TONEMAP",
    "POST_PASS_UI",
    "POST_PASS_NAMES",
    "DEFAULT_POST_CHAIN_PASSES",
    *_KEYCODE_NAMES,
    *_FUNCTION_NAMES,
]


def _load_swig_module_from_dir(swig_dir: Path) -> Optional[Any]:
    proxy_py = swig_dir / "quick3dwrapper.py"
    this_file = Path(__file__).resolve()
    if not proxy_py.is_file() or proxy_py.resolve() == this_file:
        return None
    dir_str = str(swig_dir)
    if dir_str not in sys.path:
        sys.path.insert(0, dir_str)
    spec = importlib.util.spec_from_file_location("_quick3dwrapper_swig_proxy", str(proxy_py))
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _try_load_swig_backend() -> bool:
    if os.environ.get("QUICK3D_BACKEND", "").strip().lower() == "ctypes":
        return False

    swig_dir_env = os.environ.get("QUICK3D_PYTHON_SWIG_DIR", "").strip()
    if swig_dir_env:
        swig_mod = _load_swig_module_from_dir(Path(swig_dir_env))
        if swig_mod is not None:
            for attr in dir(swig_mod):
                if not attr.startswith("_"):
                    globals()[attr] = getattr(swig_mod, attr)
            globals()["_BACKEND"] = "swig"
            return True

    try:
        native_mod = importlib.import_module("_quick3dwrapper")
    except ImportError:
        return False

    native_file = getattr(native_mod, "__file__", None)
    if native_file:
        swig_mod = _load_swig_module_from_dir(Path(native_file).resolve().parent)
        if swig_mod is not None:
            for attr in dir(swig_mod):
                if not attr.startswith("_"):
                    globals()[attr] = getattr(swig_mod, attr)
            globals()["_BACKEND"] = "swig"
            return True

    for attr in dir(native_mod):
        if not attr.startswith("_"):
            globals()[attr] = getattr(native_mod, attr)
    globals()["_BACKEND"] = "swig"
    return True


if not _try_load_swig_backend():
    _BACKEND = "ctypes"
    _THIS_DIR = Path(__file__).resolve().parent
    _REPO_ROOT = _THIS_DIR.parents[1]

    class Mouse:
        """Python value copied from a generation-checked native mouse handle."""

        def __init__(self, x: int = 0, y: int = 0, _ptr: Optional[int] = None) -> None:
            self._ptr: Optional[int] = _ptr
            if _ptr:
                self.x: int = int(_c_mouse_x(_ptr))
                self.y: int = int(_c_mouse_y(_ptr))
            else:
                self.x = int(x)
                self.y = int(y)

        def __repr__(self) -> str:
            return f"Mouse(x={self.x}, y={self.y})"

    def _platform_lib_name() -> str:
        if sys.platform == "win32":
            return "quick3d.dll"
        if sys.platform == "darwin":
            return "libquick3d.dylib"
        return "libquick3d.so"

    def _resolve_library_path() -> str:
        lib_name = _platform_lib_name()

        explicit_path = os.environ.get("QUICK3D_LIB_PATH", "").strip()
        if explicit_path:
            candidate = Path(explicit_path)
            if candidate.is_dir():
                candidate = candidate / lib_name
            if candidate.is_file():
                return str(candidate.resolve())
            raise FileNotFoundError(
                f"QUICK3D_LIB_PATH={explicit_path!r} does not point to an existing {lib_name}"
            )

        candidates: list[Path] = []
        lib_dir_env = os.environ.get("QUICK3D_LIB_DIR", "").strip()
        if lib_dir_env:
            candidates.append(Path(lib_dir_env) / lib_name)

        candidates.extend([
            _THIS_DIR / lib_name,
            Path.cwd() / lib_name,
            _REPO_ROOT / "target" / "debug" / lib_name,
            _REPO_ROOT / "target" / "release" / lib_name,
            Path.cwd() / "target" / "debug" / lib_name,
            Path.cwd() / "target" / "release" / lib_name,
        ])

        for candidate in candidates:
            if candidate.is_file():
                return str(candidate.resolve())

        system_lib = ctypes.util.find_library("quick3d")
        if system_lib:
            return system_lib

        searched = ", ".join(str(p) for p in candidates)
        raise FileNotFoundError(
            f"Unable to locate {lib_name}. Build quick3d first with `cargo build --lib` "
            f"(or set QUICK3D_LIB_PATH). Searched: {searched}"
        )

    def _load_cdll(lib_path: str) -> ctypes.CDLL:
        path_obj = Path(lib_path)
        if sys.platform == "win32" and path_obj.is_file() and hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(path_obj.parent))
        return ctypes.CDLL(lib_path)

    _LIB_PATH = _resolve_library_path()
    _lib = _load_cdll(_LIB_PATH)

    def _bind(name: str, argtypes: list[Any], restype: Any) -> Any:
        fn = getattr(_lib, name)
        fn.argtypes = argtypes
        fn.restype = restype
        return fn

    # Display & thread lifecycle
    _c_create_display = _bind("create_display", [ctypes.c_int, ctypes.c_int, ctypes.c_char_p], ctypes.c_uint64)
    _c_create_hidden_display = _bind("create_hidden_display", [ctypes.c_int, ctypes.c_int, ctypes.c_char_p], ctypes.c_uint64)
    _c_window_hide = _bind("window_hide", [ctypes.c_uint64], None)
    _c_window_show = _bind("window_show", [ctypes.c_uint64], None)
    _c_free_display = _bind("free_display", [ctypes.c_uint64], None)
    _c_thread_sleep = _bind("thread_sleep", [ctypes.c_int], None)
    _c_thread_yield = _bind("thread_yield", [], None)

    # Camera
    _c_create_camera = _bind("create_camera", [ctypes.c_float, ctypes.c_float], ctypes.c_uint64)
    _c_camera_look_at = _bind("camera_look_at", [ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float], ctypes.c_uint64)
    _c_camera_set_aspect = _bind("camera_set_aspect", [ctypes.c_uint64, ctypes.c_float, ctypes.c_float], ctypes.c_uint64)
    _c_camera_aim = _bind("camera_aim", [ctypes.c_uint64, ctypes.c_double, ctypes.c_double], ctypes.c_uint64)
    _c_camera_move_forward = _bind("camera_move_forward", [ctypes.c_uint64, ctypes.c_float], ctypes.c_uint64)
    _c_camera_move_backward = _bind("camera_move_backward", [ctypes.c_uint64, ctypes.c_float], ctypes.c_uint64)
    _c_camera_move_left = _bind("camera_move_left", [ctypes.c_uint64, ctypes.c_float], ctypes.c_uint64)
    _c_camera_move_right = _bind("camera_move_right", [ctypes.c_uint64, ctypes.c_float], ctypes.c_uint64)
    _c_free_camera = _bind("free_camera", [ctypes.c_uint64], None)

    # Renderer
    _c_create_renderer_from_obj = _bind("create_renderer_from_obj", [ctypes.c_char_p, ctypes.c_uint64], ctypes.c_uint64)
    _c_create_renderer_from_binary = _bind("create_renderer_from_binary", [ctypes.c_char_p, ctypes.c_uint64], ctypes.c_uint64)
    _c_create_renderer_from_compressed_binary = _bind("create_renderer_from_compressed_binary", [ctypes.c_char_p, ctypes.c_uint64], ctypes.c_uint64)
    _c_create_renderer_from_db_loader = _bind("create_renderer_from_db_loader", [ctypes.c_uint64, ctypes.c_uint64], ctypes.c_uint64)
    _c_renderer_set_skybox_enabled = _bind("renderer_set_skybox_enabled", [ctypes.c_uint64, ctypes.c_bool], None)
    _c_renderer_is_skybox_enabled = _bind("renderer_is_skybox_enabled", [ctypes.c_uint64], ctypes.c_bool)
    _c_renderer_set_shadows_enabled = _bind("renderer_set_shadows_enabled", [ctypes.c_uint64, ctypes.c_bool], None)
    _c_renderer_is_shadows_enabled = _bind("renderer_is_shadows_enabled", [ctypes.c_uint64], ctypes.c_bool)
    _c_renderer_set_reflections_enabled = _bind("renderer_set_reflections_enabled", [ctypes.c_uint64, ctypes.c_bool], None)
    _c_renderer_is_reflections_enabled = _bind("renderer_is_reflections_enabled", [ctypes.c_uint64], ctypes.c_bool)
    _c_renderer_set_ray_tracing_enabled = _bind("renderer_set_ray_tracing_enabled", [ctypes.c_uint64, ctypes.c_bool], None)
    _c_renderer_is_ray_tracing_enabled = _bind("renderer_is_ray_tracing_enabled", [ctypes.c_uint64], ctypes.c_bool)
    _c_renderer_is_ray_tracing_supported = _bind("renderer_is_ray_tracing_supported", [ctypes.c_uint64], ctypes.c_bool)
    _c_renderer_is_webgpu_available = _bind("renderer_is_webgpu_available", [], ctypes.c_bool)
    _c_renderer_set_preferred_backend = _bind("renderer_set_preferred_backend", [ctypes.c_int], ctypes.c_bool)
    _c_renderer_preferred_backend = _bind("renderer_preferred_backend", [], ctypes.c_int)
    _c_renderer_backend_kind = _bind("renderer_backend_kind", [ctypes.c_uint64], ctypes.c_int)
    _c_renderer_is_downlevel = _bind("renderer_is_downlevel", [ctypes.c_uint64], ctypes.c_bool)
    _c_renderer_is_device_lost = _bind("renderer_is_device_lost", [ctypes.c_uint64], ctypes.c_bool)
    _c_renderer_get_capabilities = _bind(
        "renderer_get_capabilities",
        [
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_bool),
            ctypes.POINTER(ctypes.c_bool),
            ctypes.POINTER(ctypes.c_bool),
            ctypes.POINTER(ctypes.c_bool),
            ctypes.POINTER(ctypes.c_bool),
            ctypes.POINTER(ctypes.c_bool),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_ulonglong),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_bool),
            ctypes.POINTER(ctypes.c_bool),
        ],
        ctypes.c_bool,
    )
    _c_renderer_set_local_lights_enabled = _bind("renderer_set_local_lights_enabled", [ctypes.c_uint64, ctypes.c_bool], None)
    _c_renderer_is_local_lights_enabled = _bind("renderer_is_local_lights_enabled", [ctypes.c_uint64], ctypes.c_bool)
    _c_renderer_add_point_light = _bind("renderer_add_point_light", [ctypes.c_uint64] + [ctypes.c_float] * 8, ctypes.c_int)
    _c_renderer_add_spot_light = _bind("renderer_add_spot_light", [ctypes.c_uint64] + [ctypes.c_float] * 14, ctypes.c_int)
    _c_renderer_remove_light = _bind("renderer_remove_light", [ctypes.c_uint64, ctypes.c_int], ctypes.c_bool)
    _c_renderer_set_light_transform = _bind("renderer_set_light_transform", [ctypes.c_uint64, ctypes.c_int] + [ctypes.c_float] * 6, ctypes.c_bool)
    _c_renderer_light_count = _bind("renderer_light_count", [ctypes.c_uint64], ctypes.c_int)
    _c_renderer_set_shadow_cascades = _bind("renderer_set_shadow_cascades", [ctypes.c_uint64, ctypes.c_int], None)
    _c_renderer_shadow_cascade_count = _bind("renderer_shadow_cascade_count", [ctypes.c_uint64], ctypes.c_int)
    _c_renderer_set_tonemapping_enabled = _bind("renderer_set_tonemapping_enabled", [ctypes.c_uint64, ctypes.c_bool], None)
    _c_renderer_is_tonemapping_enabled = _bind("renderer_is_tonemapping_enabled", [ctypes.c_uint64], ctypes.c_bool)
    _c_renderer_set_post_chain = _bind("renderer_set_post_chain", [ctypes.c_uint64, ctypes.c_char_p], None)
    _c_renderer_set_post_pass_enabled = _bind("renderer_set_post_pass_enabled", [ctypes.c_uint64, ctypes.c_char_p, ctypes.c_bool], ctypes.c_bool)
    _c_renderer_is_post_pass_enabled = _bind("renderer_is_post_pass_enabled", [ctypes.c_uint64, ctypes.c_char_p], ctypes.c_bool)
    _c_renderer_post_pass_count = _bind("renderer_post_pass_count", [ctypes.c_uint64], ctypes.c_int)
    _c_renderer_add_reflection_probe = _bind("renderer_add_reflection_probe", [ctypes.c_uint64] + [ctypes.c_float] * 4, ctypes.c_int)
    _c_renderer_remove_reflection_probe = _bind("renderer_remove_reflection_probe", [ctypes.c_uint64, ctypes.c_int], ctypes.c_bool)
    _c_renderer_bake_reflection_probes = _bind("renderer_bake_reflection_probes", [ctypes.c_uint64] * 3, ctypes.c_bool)
    _c_renderer_reflection_probe_count = _bind("renderer_reflection_probe_count", [ctypes.c_uint64], ctypes.c_int)
    _c_renderer_set_auto_instancing_enabled = _bind("renderer_set_auto_instancing_enabled", [ctypes.c_uint64, ctypes.c_bool], None)
    _c_renderer_is_auto_instancing_enabled = _bind("renderer_is_auto_instancing_enabled", [ctypes.c_uint64], ctypes.c_bool)
    _c_renderer_set_forward_plus_enabled = _bind("renderer_set_forward_plus_enabled", [ctypes.c_uint64, ctypes.c_bool], None)
    _c_renderer_is_forward_plus_enabled = _bind("renderer_is_forward_plus_enabled", [ctypes.c_uint64], ctypes.c_bool)
    _c_renderer_set_oit_enabled = _bind("renderer_set_oit_enabled", [ctypes.c_uint64, ctypes.c_bool], None)
    _c_renderer_is_oit_enabled = _bind("renderer_is_oit_enabled", [ctypes.c_uint64], ctypes.c_bool)
    _c_renderer_set_local_light_shadows_enabled = _bind("renderer_set_local_light_shadows_enabled", [ctypes.c_uint64, ctypes.c_bool], None)
    _c_renderer_is_local_light_shadows_enabled = _bind("renderer_is_local_light_shadows_enabled", [ctypes.c_uint64], ctypes.c_bool)
    _c_renderer_shader_permutation_cache_stats = _bind(
        "renderer_shader_permutation_cache_stats",
        [
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_ulonglong),
            ctypes.POINTER(ctypes.c_ulonglong),
            ctypes.POINTER(ctypes.c_ulonglong),
        ],
        ctypes.c_bool,
    )
    _c_renderer_upload_texture = _bind("renderer_upload_texture", [ctypes.c_uint64, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_bool, ctypes.POINTER(ctypes.c_int)], ctypes.c_int)
    _c_renderer_remove_texture = _bind("renderer_remove_texture", [ctypes.c_uint64, ctypes.c_int, ctypes.c_int], ctypes.c_bool)
    _c_renderer_add_material = _bind(
        "renderer_add_material",
        [
            ctypes.c_uint64, ctypes.c_char_p,
            ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_int, ctypes.c_float,
            ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
        ],
        ctypes.c_int,
    )
    _c_renderer_update_material = _bind(
        "renderer_update_material",
        [
            ctypes.c_uint64, ctypes.c_int, ctypes.c_int, ctypes.c_char_p,
            ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_int, ctypes.c_float,
            ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ],
        ctypes.c_bool,
    )
    _c_renderer_remove_material = _bind("renderer_remove_material", [ctypes.c_uint64, ctypes.c_int, ctypes.c_int], ctypes.c_bool)
    _c_renderer_material_id_by_name = _bind("renderer_material_id_by_name", [ctypes.c_uint64, ctypes.c_char_p, ctypes.POINTER(ctypes.c_int)], ctypes.c_int)
    _c_renderer_set_mesh_material = _bind("renderer_set_mesh_material", [ctypes.c_uint64, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int], ctypes.c_bool)
    _c_renderer_mesh_id_by_name = _bind("renderer_mesh_id_by_name", [ctypes.c_uint64, ctypes.c_char_p, ctypes.POINTER(ctypes.c_int)], ctypes.c_int)
    _c_renderer_set_mesh_transform = _bind("renderer_set_mesh_transform", [ctypes.c_uint64, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_float)], ctypes.c_bool)
    _c_renderer_remove_mesh = _bind("renderer_remove_mesh", [ctypes.c_uint64, ctypes.c_int, ctypes.c_int], ctypes.c_bool)
    _c_renderer_set_mesh_instances = _bind("renderer_set_mesh_instances", [ctypes.c_uint64, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_float), ctypes.c_int], ctypes.c_bool)
    _c_renderer_clear_mesh_instances = _bind("renderer_clear_mesh_instances", [ctypes.c_uint64, ctypes.c_int, ctypes.c_int], ctypes.c_bool)
    _c_renderer_mesh_instance_count = _bind("renderer_mesh_instance_count", [ctypes.c_uint64, ctypes.c_int, ctypes.c_int], ctypes.c_int)
    _c_renderer_set_mesh_skin_influences = _bind(
        "renderer_set_mesh_skin_influences",
        [
            ctypes.c_uint64,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_ushort),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
        ],
        ctypes.c_bool,
    )
    _c_renderer_clear_mesh_skin_influences = _bind("renderer_clear_mesh_skin_influences", [ctypes.c_uint64, ctypes.c_int, ctypes.c_int], ctypes.c_bool)
    _c_renderer_set_mesh_skin_index = _bind("renderer_set_mesh_skin_index", [ctypes.c_uint64, ctypes.c_int, ctypes.c_int, ctypes.c_int], ctypes.c_bool)
    _c_renderer_set_skin_palette = _bind(
        "renderer_set_skin_palette",
        [ctypes.c_uint64, ctypes.c_int, ctypes.POINTER(ctypes.c_float), ctypes.c_int],
        ctypes.c_bool,
    )
    _c_renderer_clear_skin_palette = _bind("renderer_clear_skin_palette", [ctypes.c_uint64, ctypes.c_int], ctypes.c_bool)
    _c_renderer_clear_overlay = _bind("renderer_clear_overlay", [ctypes.c_uint64], None)
    _c_renderer_pick_ray = _bind("renderer_pick_ray", [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_float, ctypes.c_float, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_float)], ctypes.c_int)
    _c_renderer_resize = _bind("renderer_resize", [ctypes.c_uint64, ctypes.c_int, ctypes.c_int], ctypes.c_bool)
    _c_renderer_render_with_extent = _bind("renderer_render_with_extent", [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int, ctypes.c_int], ctypes.c_bool)
    _c_render = _bind("render", [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64], None)
    _c_free_renderer = _bind("free_renderer", [ctypes.c_uint64], None)

    # Shader
    _c_shader_default = _bind("shader_default", [ctypes.c_uint64], ctypes.c_uint64)
    _c_get_shader_from_dbloader = _bind("get_shader_from_dbloader", [ctypes.c_char_p, ctypes.c_uint64, ctypes.c_uint64], ctypes.c_uint64)
    _c_get_shader_from_source = _bind("get_shader_from_source", [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint64], ctypes.c_uint64)
    _c_shader_source_is_valid = _bind("shader_source_is_valid", [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint64], ctypes.c_bool)
    _c_free_shader = _bind("free_shader", [ctypes.c_uint64], None)

    # Input & window events
    _c_get_events = _bind("get_events", [ctypes.c_uint64], ctypes.c_uint64)
    _c_display_closed = _bind("display_closed", [ctypes.c_uint64], ctypes.c_bool)
    _c_events_empty = _bind("events_empty", [ctypes.c_uint64], ctypes.c_bool)
    _c_print_events = _bind("print_events", [ctypes.c_uint64], None)
    _c_key_pressed = _bind("key_pressed", [ctypes.c_uint64, ctypes.c_int], ctypes.c_bool)
    _c_key_released = _bind("key_released", [ctypes.c_uint64, ctypes.c_int], ctypes.c_bool)
    _c_mouse_pressed_left = _bind("mouse_pressed_left", [ctypes.c_uint64], ctypes.c_bool)
    _c_mouse_pressed_right = _bind("mouse_pressed_right", [ctypes.c_uint64], ctypes.c_bool)
    _c_mouse_released_left = _bind("mouse_released_left", [ctypes.c_uint64], ctypes.c_bool)
    _c_mouse_released_right = _bind("mouse_released_right", [ctypes.c_uint64], ctypes.c_bool)
    _c_mouse_moved = _bind("mouse_moved", [ctypes.c_uint64], ctypes.c_uint64)
    _c_free_mouse = _bind("free_mouse", [ctypes.c_uint64], None)
    _c_mouse_x = _bind("mouse_x", [ctypes.c_uint64], ctypes.c_int)
    _c_mouse_y = _bind("mouse_y", [ctypes.c_uint64], ctypes.c_int)
    _c_free_events = _bind("free_events", [ctypes.c_uint64], None)

    # Asynchronous stdin console reader
    _c_create_console_reader = _bind("create_console_reader", [], ctypes.c_uint64)
    _c_console_is_closed = _bind("console_is_closed", [ctypes.c_uint64], ctypes.c_bool)
    _c_read_console_buffer = _bind("read_console_buffer", [ctypes.c_uint64], ctypes.c_void_p)
    _c_free_console_buffer = _bind("free_console_buffer", [ctypes.c_void_p], None)
    _c_wait_console_quit = _bind("wait_console_quit", [ctypes.c_uint64], None)

    # Optional SQLite loader & OBJ conversion helpers
    _c_create_db_loader = _bind("create_db_loader", [ctypes.c_char_p], ctypes.c_uint64)
    _c_free_db_loader = _bind("free_db_loader", [ctypes.c_uint64], None)
    _c_obj2sqlite = _bind("obj2sqlite", [ctypes.c_char_p, ctypes.c_char_p], None)
    _c_obj2bin = _bind("obj2bin", [ctypes.c_char_p, ctypes.c_char_p], None)
    _c_obj2compressed = _bind("obj2compressed", [ctypes.c_char_p, ctypes.c_char_p], None)

    def _cstr(value: Union[str, bytes, os.PathLike[str], None]) -> Optional[bytes]:
        if value is None:
            return None
        if isinstance(value, bytes):
            return value
        if isinstance(value, os.PathLike):
            fs_val = os.fspath(value)
            return fs_val if isinstance(fs_val, bytes) else str(fs_val).encode("utf-8")
        if isinstance(value, str):
            return value.encode("utf-8")
        raise TypeError(f"Expected str, bytes, or PathLike, got {type(value).__name__}")

    def _require_handle(handle: Optional[int], name: str) -> int:
        if not handle:
            raise ValueError(f"{name} handle must not be null")
        return int(handle)

    def create_display(screen_width: int, screen_height: int, title: Union[str, bytes]) -> int:
        return _c_create_display(int(screen_width), int(screen_height), _cstr(title))

    def create_hidden_display(screen_width: int, screen_height: int, title: Union[str, bytes]) -> int:
        return _c_create_hidden_display(int(screen_width), int(screen_height), _cstr(title))

    def window_hide(display: int) -> None:
        _c_window_hide(_require_handle(display, "display"))

    def window_show(display: int) -> None:
        _c_window_show(_require_handle(display, "display"))

    def free_display(memory: Optional[int]) -> None:
        _c_free_display(memory)

    def thread_sleep(ms: int) -> None:
        _c_thread_sleep(int(ms))

    def thread_yield() -> None:
        _c_thread_yield()

    def create_camera(screen_width: float, screen_height: float) -> int:
        return _c_create_camera(float(screen_width), float(screen_height))

    def camera_look_at(
        screen_width: float,
        screen_height: float,
        px: float,
        py: float,
        pz: float,
        tx: float,
        ty: float,
        tz: float,
    ) -> int:
        return _c_camera_look_at(
            float(screen_width),
            float(screen_height),
            float(px),
            float(py),
            float(pz),
            float(tx),
            float(ty),
            float(tz),
        )

    def camera_set_aspect(camera: int, screen_width: float, screen_height: float) -> int:
        """Consumes ``camera`` and returns a newly allocated Camera handle."""
        return _c_camera_set_aspect(
            _require_handle(camera, "camera"),
            float(screen_width),
            float(screen_height),
        )

    def camera_aim(camera: int, x: float, y: float) -> int:
        """Consumes ``camera`` and returns a newly allocated Camera handle."""
        return _c_camera_aim(_require_handle(camera, "camera"), float(x), float(y))

    def camera_move_forward(camera: int, amount: float) -> int:
        """Consumes ``camera`` and returns a newly allocated Camera handle."""
        return _c_camera_move_forward(_require_handle(camera, "camera"), float(amount))

    def camera_move_backward(camera: int, amount: float) -> int:
        """Consumes ``camera`` and returns a newly allocated Camera handle."""
        return _c_camera_move_backward(_require_handle(camera, "camera"), float(amount))

    def camera_move_left(camera: int, amount: float) -> int:
        """Consumes ``camera`` and returns a newly allocated Camera handle."""
        return _c_camera_move_left(_require_handle(camera, "camera"), float(amount))

    def camera_move_right(camera: int, amount: float) -> int:
        """Consumes ``camera`` and returns a newly allocated Camera handle."""
        return _c_camera_move_right(_require_handle(camera, "camera"), float(amount))

    def free_camera(camera: Optional[int]) -> None:
        _c_free_camera(camera)

    def create_renderer_from_obj(filename: Union[str, bytes, os.PathLike[str]], display: int) -> int:
        return _c_create_renderer_from_obj(_cstr(filename), _require_handle(display, "display"))

    def create_renderer_from_binary(filename: Union[str, bytes, os.PathLike[str]], display: int) -> int:
        return _c_create_renderer_from_binary(_cstr(filename), _require_handle(display, "display"))

    def create_renderer_from_compressed_binary(filename: Union[str, bytes, os.PathLike[str]], display: int) -> int:
        return _c_create_renderer_from_compressed_binary(_cstr(filename), _require_handle(display, "display"))

    def create_renderer_from_db_loader(loader: int, display: int) -> int:
        return _c_create_renderer_from_db_loader(
            _require_handle(loader, "loader"),
            _require_handle(display, "display"),
        )

    def renderer_set_skybox_enabled(renderer: int, enabled: bool) -> None:
        _c_renderer_set_skybox_enabled(_require_handle(renderer, "renderer"), bool(enabled))

    def renderer_is_skybox_enabled(renderer: int) -> bool:
        return bool(_c_renderer_is_skybox_enabled(_require_handle(renderer, "renderer")))

    def renderer_set_shadows_enabled(renderer: int, enabled: bool) -> None:
        _c_renderer_set_shadows_enabled(_require_handle(renderer, "renderer"), bool(enabled))

    def renderer_is_shadows_enabled(renderer: int) -> bool:
        return bool(_c_renderer_is_shadows_enabled(_require_handle(renderer, "renderer")))

    def renderer_set_reflections_enabled(renderer: int, enabled: bool) -> None:
        _c_renderer_set_reflections_enabled(_require_handle(renderer, "renderer"), bool(enabled))

    def renderer_is_reflections_enabled(renderer: int) -> bool:
        return bool(_c_renderer_is_reflections_enabled(_require_handle(renderer, "renderer")))

    def renderer_set_ray_tracing_enabled(renderer: int, enabled: bool) -> None:
        _c_renderer_set_ray_tracing_enabled(_require_handle(renderer, "renderer"), bool(enabled))

    def renderer_is_ray_tracing_enabled(renderer: int) -> bool:
        return bool(_c_renderer_is_ray_tracing_enabled(_require_handle(renderer, "renderer")))

    def renderer_is_ray_tracing_supported(renderer: int) -> bool:
        return bool(_c_renderer_is_ray_tracing_supported(_require_handle(renderer, "renderer")))

    def renderer_is_webgpu_available() -> bool:
        """Return ``True`` when the native library was built with ``--features webgpu``."""
        return bool(_c_renderer_is_webgpu_available())

    def renderer_set_preferred_backend(backend: int) -> bool:
        """Set the thread-local preferred backend (``BACKEND_AUTO``..``BACKEND_WEBGPU``)."""
        return bool(_c_renderer_set_preferred_backend(int(backend)))

    def renderer_preferred_backend() -> int:
        """Return the thread-local preferred backend code (``BACKEND_AUTO``..``BACKEND_WEBGPU``)."""
        return int(_c_renderer_preferred_backend())

    def renderer_backend_kind(renderer: int) -> int:
        """Return the active backend kind code (``0`` if invalid/unknown, ``1`` Vulkan, ``2`` Metal, ``3`` WebGPU)."""
        return int(_c_renderer_backend_kind(int(renderer) if renderer is not None else 0))

    def renderer_is_downlevel(renderer: int) -> bool:
        """Return ``True`` if ``renderer`` runs on a downlevel adapter lacking compute/storage buffers."""
        return bool(_c_renderer_is_downlevel(int(renderer) if renderer is not None else 0))

    def renderer_is_device_lost(renderer: int) -> bool:
        """Return ``True`` if the underlying GPU device has been lost."""
        return bool(_c_renderer_is_device_lost(int(renderer) if renderer is not None else 0))

    def renderer_get_capabilities(renderer: int) -> Optional[dict[str, Any]]:
        """Query portable ``BackendCapabilities`` fields for a live renderer handle."""
        out_compute = ctypes.c_bool(False)
        out_storage_buffers = ctypes.c_bool(False)
        out_float16 = ctypes.c_bool(False)
        out_float32_filterable = ctypes.c_bool(False)
        out_multi_draw_indirect = ctypes.c_bool(False)
        out_draw_indirect_count = ctypes.c_bool(False)
        out_max_anisotropy = ctypes.c_float(1.0)
        out_max_sample_count = ctypes.c_int(1)
        out_max_storage_buffer_binding_size = ctypes.c_ulonglong(0)
        out_max_storage_buffers_per_shader_stage = ctypes.c_int(0)
        out_max_texture_dimension_2d = ctypes.c_int(0)
        out_ray_tracing_supported = ctypes.c_bool(False)
        out_is_downlevel = ctypes.c_bool(False)
        ok = _c_renderer_get_capabilities(
            int(renderer) if renderer is not None else 0,
            ctypes.byref(out_compute),
            ctypes.byref(out_storage_buffers),
            ctypes.byref(out_float16),
            ctypes.byref(out_float32_filterable),
            ctypes.byref(out_multi_draw_indirect),
            ctypes.byref(out_draw_indirect_count),
            ctypes.byref(out_max_anisotropy),
            ctypes.byref(out_max_sample_count),
            ctypes.byref(out_max_storage_buffer_binding_size),
            ctypes.byref(out_max_storage_buffers_per_shader_stage),
            ctypes.byref(out_max_texture_dimension_2d),
            ctypes.byref(out_ray_tracing_supported),
            ctypes.byref(out_is_downlevel),
        )
        if not ok:
            return None
        return {
            "compute": bool(out_compute.value),
            "storage_buffers": bool(out_storage_buffers.value),
            "float16": bool(out_float16.value),
            "float32_filterable": bool(out_float32_filterable.value),
            "multi_draw_indirect": bool(out_multi_draw_indirect.value),
            "draw_indirect_count": bool(out_draw_indirect_count.value),
            "max_anisotropy": float(out_max_anisotropy.value),
            "max_sample_count": int(out_max_sample_count.value),
            "max_storage_buffer_binding_size": int(out_max_storage_buffer_binding_size.value),
            "max_storage_buffers_per_shader_stage": int(out_max_storage_buffers_per_shader_stage.value),
            "max_texture_dimension_2d": int(out_max_texture_dimension_2d.value),
            "ray_tracing_supported": bool(out_ray_tracing_supported.value),
            "is_downlevel": bool(out_is_downlevel.value),
        }

    def renderer_set_local_lights_enabled(renderer: int, enabled: bool) -> None:
        _c_renderer_set_local_lights_enabled(_require_handle(renderer, "renderer"), bool(enabled))

    def renderer_is_local_lights_enabled(renderer: int) -> bool:
        return bool(_c_renderer_is_local_lights_enabled(_require_handle(renderer, "renderer")))

    def renderer_add_point_light(renderer: int, x: float, y: float, z: float, r: float, g: float, b: float, intensity: float, range: float) -> int:
        return _c_renderer_add_point_light(_require_handle(renderer, "renderer"), x, y, z, r, g, b, intensity, range)

    def renderer_add_spot_light(renderer: int, x: float, y: float, z: float, r: float, g: float, b: float, intensity: float, range: float, dx: float, dy: float, dz: float, inner_cone: float, outer_cone: float) -> int:
        return _c_renderer_add_spot_light(_require_handle(renderer, "renderer"), x, y, z, r, g, b, intensity, range, dx, dy, dz, inner_cone, outer_cone)

    def renderer_remove_light(renderer: int, light_id: int) -> bool:
        return bool(_c_renderer_remove_light(_require_handle(renderer, "renderer"), light_id))

    def renderer_set_light_transform(renderer: int, light_id: int, x: float, y: float, z: float, dx: float, dy: float, dz: float) -> bool:
        return bool(_c_renderer_set_light_transform(_require_handle(renderer, "renderer"), light_id, x, y, z, dx, dy, dz))

    def renderer_light_count(renderer: int) -> int:
        return _c_renderer_light_count(_require_handle(renderer, "renderer"))

    def renderer_set_shadow_cascades(renderer: int, cascades: int) -> None:
        _c_renderer_set_shadow_cascades(_require_handle(renderer, "renderer"), int(cascades))

    def renderer_shadow_cascade_count(renderer: int) -> int:
        return _c_renderer_shadow_cascade_count(_require_handle(renderer, "renderer"))

    def renderer_set_tonemapping_enabled(renderer: int, enabled: bool) -> None:
        _c_renderer_set_tonemapping_enabled(_require_handle(renderer, "renderer"), bool(enabled))

    def renderer_is_tonemapping_enabled(renderer: int) -> bool:
        return bool(_c_renderer_is_tonemapping_enabled(_require_handle(renderer, "renderer")))

    def renderer_set_post_chain(renderer: int, passes: Union[str, bytes, None]) -> None:
        """Replace the ordered compositor pass chain.

        ``passes`` is a comma-separated list of pass names (canonical: ``"lit"``,
        ``"ssao"``, ``"ssr"``, ``"oit"``, ``"bloom"``, ``"tonemap"``, ``"ui"``).
        Pass ``""`` or ``None`` to restore the default chain
        (``"lit,ssao,ssr,bloom,tonemap,ui"``). Unknown names are ignored and
        ``"lit"`` is always forced first and enabled.
        """
        _c_renderer_set_post_chain(_require_handle(renderer, "renderer"), _cstr(passes))

    def renderer_set_post_pass_enabled(renderer: int, pass_name: Union[str, bytes], enabled: bool) -> bool:
        """Enable or disable a compositor pass without reordering the chain.

        Use canonical names such as ``"bloom"`` (aliases: none), ``"ssao"``
        (aliases: ``"ao"``, ``"ambient_occlusion"``), ``"ssr"``
        (``"reflections"``), ``"tonemap"``, ``"ui"``, or ``"oit"``
        (``"transparency"``). Returns ``False`` if the pass is unknown or not
        present in the active chain. Note: ``"oit"`` is not in the default chain
        and is separate from :func:`renderer_set_oit_enabled`.
        """
        return bool(_c_renderer_set_post_pass_enabled(_require_handle(renderer, "renderer"), _cstr(pass_name), bool(enabled)))

    def renderer_is_post_pass_enabled(renderer: int, pass_name: Union[str, bytes]) -> bool:
        """Return whether a compositor pass would execute under current device state.

        Accepts the same pass names as :func:`renderer_set_post_pass_enabled`
        (e.g. ``POST_PASS_BLOOM``, ``POST_PASS_SSAO``, ``POST_PASS_OIT``).
        """
        return bool(_c_renderer_is_post_pass_enabled(_require_handle(renderer, "renderer"), _cstr(pass_name)))

    def renderer_post_pass_count(renderer: int) -> int:
        return _c_renderer_post_pass_count(_require_handle(renderer, "renderer"))

    def renderer_add_reflection_probe(renderer: int, x: float, y: float, z: float, radius: float) -> int:
        return _c_renderer_add_reflection_probe(_require_handle(renderer, "renderer"), x, y, z, radius)

    def renderer_remove_reflection_probe(renderer: int, probe_id: int) -> bool:
        return bool(_c_renderer_remove_reflection_probe(_require_handle(renderer, "renderer"), probe_id))

    def renderer_bake_reflection_probes(renderer: int, shader: int, camera: int) -> bool:
        return bool(_c_renderer_bake_reflection_probes(_require_handle(renderer, "renderer"), _require_handle(shader, "shader"), _require_handle(camera, "camera")))

    def renderer_reflection_probe_count(renderer: int) -> int:
        return _c_renderer_reflection_probe_count(_require_handle(renderer, "renderer"))

    def renderer_set_auto_instancing_enabled(renderer: int, enabled: bool) -> None:
        _c_renderer_set_auto_instancing_enabled(_require_handle(renderer, "renderer"), bool(enabled))

    def renderer_is_auto_instancing_enabled(renderer: int) -> bool:
        return bool(_c_renderer_is_auto_instancing_enabled(_require_handle(renderer, "renderer")))

    def renderer_set_forward_plus_enabled(renderer: int, enabled: bool) -> None:
        _c_renderer_set_forward_plus_enabled(_require_handle(renderer, "renderer"), bool(enabled))

    def renderer_is_forward_plus_enabled(renderer: int) -> bool:
        return bool(_c_renderer_is_forward_plus_enabled(_require_handle(renderer, "renderer")))

    def renderer_set_oit_enabled(renderer: int, enabled: bool) -> None:
        _c_renderer_set_oit_enabled(_require_handle(renderer, "renderer"), bool(enabled))

    def renderer_is_oit_enabled(renderer: int) -> bool:
        return bool(_c_renderer_is_oit_enabled(_require_handle(renderer, "renderer")))

    def renderer_set_local_light_shadows_enabled(renderer: int, enabled: bool) -> None:
        _c_renderer_set_local_light_shadows_enabled(_require_handle(renderer, "renderer"), bool(enabled))

    def renderer_is_local_light_shadows_enabled(renderer: int) -> bool:
        return bool(_c_renderer_is_local_light_shadows_enabled(_require_handle(renderer, "renderer")))

    def renderer_shader_permutation_cache_stats(renderer: int) -> Optional[tuple[int, int, int]]:
        """Return ``(cached_entries, hits, misses)`` or ``None`` if ``renderer`` is invalid."""
        out_entries = ctypes.c_ulonglong(0)
        out_hits = ctypes.c_ulonglong(0)
        out_misses = ctypes.c_ulonglong(0)
        ok = _c_renderer_shader_permutation_cache_stats(
            _require_handle(renderer, "renderer"),
            ctypes.byref(out_entries),
            ctypes.byref(out_hits),
            ctypes.byref(out_misses),
        )
        return None if not ok else (int(out_entries.value), int(out_hits.value), int(out_misses.value))

    def renderer_upload_texture(
        renderer: int,
        name: Union[str, bytes],
        rgba: Union[bytes, bytearray, memoryview],
        width: int,
        height: int,
        linear: bool = False,
    ) -> Optional[tuple[int, int]]:
        raw = bytes(rgba)
        buf = ctypes.create_string_buffer(raw, len(raw))
        out_gen = ctypes.c_int(0)
        idx = _c_renderer_upload_texture(
            _require_handle(renderer, "renderer"),
            _cstr(name),
            ctypes.cast(buf, ctypes.c_void_p),
            int(width),
            int(height),
            bool(linear),
            ctypes.byref(out_gen),
        )
        return None if idx < 0 else (int(idx), int(out_gen.value))

    def renderer_remove_texture(renderer: int, index: int, generation: int) -> bool:
        return bool(_c_renderer_remove_texture(_require_handle(renderer, "renderer"), int(index), int(generation)))

    def renderer_add_material(
        renderer: int,
        name: Union[str, bytes],
        diffuse: tuple[float, float, float] = (0.8, 0.8, 0.8),
        metallic_factor: float = 0.0,
        roughness_factor: float = 0.85,
        opacity: float = 1.0,
        alpha_mode: int = 0,
        alpha_cutoff: float = 0.5,
        uv_scale: tuple[float, float] = (1.0, 1.0),
        uv_offset: tuple[float, float] = (0.0, 0.0),
        albedo_tex: Optional[tuple[int, int]] = None,
        normal_tex: Optional[tuple[int, int]] = None,
        roughness_tex: Optional[tuple[int, int]] = None,
        metallic_tex: Optional[tuple[int, int]] = None,
    ) -> Optional[tuple[int, int]]:
        a_i, a_g = albedo_tex if albedo_tex is not None else (-1, -1)
        n_i, n_g = normal_tex if normal_tex is not None else (-1, -1)
        r_i, r_g = roughness_tex if roughness_tex is not None else (-1, -1)
        m_i, m_g = metallic_tex if metallic_tex is not None else (-1, -1)
        out_gen = ctypes.c_int(0)
        idx = _c_renderer_add_material(
            _require_handle(renderer, "renderer"),
            _cstr(name),
            float(diffuse[0]), float(diffuse[1]), float(diffuse[2]),
            float(metallic_factor), float(roughness_factor), float(opacity),
            int(alpha_mode), float(alpha_cutoff),
            float(uv_scale[0]), float(uv_scale[1]),
            float(uv_offset[0]), float(uv_offset[1]),
            int(a_i), int(a_g), int(n_i), int(n_g),
            int(r_i), int(r_g), int(m_i), int(m_g),
            ctypes.byref(out_gen),
        )
        return None if idx < 0 else (int(idx), int(out_gen.value))

    def renderer_update_material(
        renderer: int,
        material_id: tuple[int, int],
        name: Union[str, bytes],
        diffuse: tuple[float, float, float] = (0.8, 0.8, 0.8),
        metallic_factor: float = 0.0,
        roughness_factor: float = 0.85,
        opacity: float = 1.0,
        alpha_mode: int = 0,
        alpha_cutoff: float = 0.5,
        uv_scale: tuple[float, float] = (1.0, 1.0),
        uv_offset: tuple[float, float] = (0.0, 0.0),
        albedo_tex: Optional[tuple[int, int]] = None,
        normal_tex: Optional[tuple[int, int]] = None,
        roughness_tex: Optional[tuple[int, int]] = None,
        metallic_tex: Optional[tuple[int, int]] = None,
    ) -> bool:
        a_i, a_g = albedo_tex if albedo_tex is not None else (-1, -1)
        n_i, n_g = normal_tex if normal_tex is not None else (-1, -1)
        r_i, r_g = roughness_tex if roughness_tex is not None else (-1, -1)
        m_i, m_g = metallic_tex if metallic_tex is not None else (-1, -1)
        return bool(_c_renderer_update_material(
            _require_handle(renderer, "renderer"),
            int(material_id[0]), int(material_id[1]),
            _cstr(name),
            float(diffuse[0]), float(diffuse[1]), float(diffuse[2]),
            float(metallic_factor), float(roughness_factor), float(opacity),
            int(alpha_mode), float(alpha_cutoff),
            float(uv_scale[0]), float(uv_scale[1]),
            float(uv_offset[0]), float(uv_offset[1]),
            int(a_i), int(a_g), int(n_i), int(n_g),
            int(r_i), int(r_g), int(m_i), int(m_g),
        ))

    def renderer_remove_material(renderer: int, index: int, generation: int) -> bool:
        return bool(_c_renderer_remove_material(_require_handle(renderer, "renderer"), int(index), int(generation)))

    def renderer_material_id_by_name(renderer: int, name: Union[str, bytes]) -> Optional[tuple[int, int]]:
        out_gen = ctypes.c_int(0)
        idx = _c_renderer_material_id_by_name(_require_handle(renderer, "renderer"), _cstr(name), ctypes.byref(out_gen))
        return None if idx < 0 else (int(idx), int(out_gen.value))

    def renderer_set_mesh_material(
        renderer: int,
        mesh_id: tuple[int, int],
        material_id: Optional[tuple[int, int]],
    ) -> bool:
        mat_i, mat_g = material_id if material_id is not None else (-1, -1)
        return bool(_c_renderer_set_mesh_material(
            _require_handle(renderer, "renderer"),
            int(mesh_id[0]), int(mesh_id[1]),
            int(mat_i), int(mat_g),
        ))

    def renderer_mesh_id_by_name(renderer: int, name: Union[str, bytes]) -> Optional[tuple[int, int]]:
        out_gen = ctypes.c_int(0)
        idx = _c_renderer_mesh_id_by_name(_require_handle(renderer, "renderer"), _cstr(name), ctypes.byref(out_gen))
        return None if idx < 0 else (int(idx), int(out_gen.value))

    def renderer_set_mesh_transform(
        renderer: int,
        mesh_id: tuple[int, int],
        matrix_col_major: list[float] | tuple[float, ...],
    ) -> bool:
        if len(matrix_col_major) != 16:
            raise ValueError("matrix_col_major must contain exactly 16 floats")
        arr = (ctypes.c_float * 16)(*(float(x) for x in matrix_col_major))
        return bool(_c_renderer_set_mesh_transform(
            _require_handle(renderer, "renderer"),
            int(mesh_id[0]), int(mesh_id[1]),
            arr,
        ))

    def renderer_remove_mesh(renderer: int, index: int, generation: int) -> bool:
        return bool(_c_renderer_remove_mesh(_require_handle(renderer, "renderer"), int(index), int(generation)))

    def renderer_set_mesh_instances(
        renderer: int,
        mesh_id: tuple[int, int],
        matrices_col_major: list[float] | tuple[float, ...],
    ) -> bool:
        count = len(matrices_col_major) // 16
        if len(matrices_col_major) % 16 != 0:
            raise ValueError("matrices_col_major length must be a multiple of 16")
        if count == 0:
            return bool(_c_renderer_set_mesh_instances(
                _require_handle(renderer, "renderer"),
                int(mesh_id[0]), int(mesh_id[1]),
                None, 0,
            ))
        arr = (ctypes.c_float * len(matrices_col_major))(*(float(x) for x in matrices_col_major))
        return bool(_c_renderer_set_mesh_instances(
            _require_handle(renderer, "renderer"),
            int(mesh_id[0]), int(mesh_id[1]),
            arr, count,
        ))

    def renderer_clear_mesh_instances(renderer: int, index: int, generation: int) -> bool:
        return bool(_c_renderer_clear_mesh_instances(_require_handle(renderer, "renderer"), int(index), int(generation)))

    def renderer_mesh_instance_count(renderer: int, index: int, generation: int) -> int:
        return int(_c_renderer_mesh_instance_count(_require_handle(renderer, "renderer"), int(index), int(generation)))

    def renderer_set_mesh_skin_influences(
        renderer: int,
        mesh_id: tuple[int, int],
        joints_u16: list[int] | tuple[int, ...],
        weights_f32: list[float] | tuple[float, ...],
    ) -> bool:
        if len(joints_u16) != len(weights_f32):
            raise ValueError("joints_u16 and weights_f32 must have the same length")
        if len(joints_u16) % 4 != 0:
            raise ValueError("joints_u16 and weights_f32 length must be a multiple of 4")
        vertex_count = len(joints_u16) // 4
        if vertex_count == 0:
            return bool(_c_renderer_set_mesh_skin_influences(
                _require_handle(renderer, "renderer"),
                int(mesh_id[0]), int(mesh_id[1]),
                None, None, 0,
            ))
        joints_arr = (ctypes.c_ushort * len(joints_u16))(*(int(j) for j in joints_u16))
        weights_arr = (ctypes.c_float * len(weights_f32))(*(float(w) for w in weights_f32))
        return bool(_c_renderer_set_mesh_skin_influences(
            _require_handle(renderer, "renderer"),
            int(mesh_id[0]), int(mesh_id[1]),
            joints_arr, weights_arr, vertex_count,
        ))

    def renderer_clear_mesh_skin_influences(renderer: int, index: int, generation: int) -> bool:
        return bool(_c_renderer_clear_mesh_skin_influences(_require_handle(renderer, "renderer"), int(index), int(generation)))

    def renderer_set_mesh_skin_index(renderer: int, mesh_id: tuple[int, int], skin_index: int) -> bool:
        return bool(_c_renderer_set_mesh_skin_index(
            _require_handle(renderer, "renderer"),
            int(mesh_id[0]), int(mesh_id[1]),
            int(skin_index),
        ))

    def renderer_set_skin_palette(
        renderer: int,
        skin_index: int,
        matrices_col_major: list[float] | tuple[float, ...],
    ) -> bool:
        if len(matrices_col_major) % 16 != 0:
            raise ValueError("matrices_col_major length must be a multiple of 16")
        joint_count = len(matrices_col_major) // 16
        if joint_count == 0:
            return bool(_c_renderer_set_skin_palette(
                _require_handle(renderer, "renderer"),
                int(skin_index),
                None, 0,
            ))
        arr = (ctypes.c_float * len(matrices_col_major))(*(float(x) for x in matrices_col_major))
        return bool(_c_renderer_set_skin_palette(
            _require_handle(renderer, "renderer"),
            int(skin_index),
            arr, joint_count,
        ))

    def renderer_clear_skin_palette(renderer: int, skin_index: int) -> bool:
        return bool(_c_renderer_clear_skin_palette(_require_handle(renderer, "renderer"), int(skin_index)))

    def renderer_clear_overlay(renderer: int) -> None:
        _c_renderer_clear_overlay(_require_handle(renderer, "renderer"))

    def renderer_pick_ray(
        renderer: int,
        camera: int,
        ndc_x: float,
        ndc_y: float,
    ) -> Optional[tuple[int, int, float]]:
        out_gen = ctypes.c_int(0)
        out_dist = ctypes.c_float(0.0)
        idx = _c_renderer_pick_ray(
            _require_handle(renderer, "renderer"),
            _require_handle(camera, "camera"),
            float(ndc_x),
            float(ndc_y),
            ctypes.byref(out_gen),
            ctypes.byref(out_dist),
        )
        return None if idx < 0 else (int(idx), int(out_gen.value), float(out_dist.value))

    def renderer_resize(renderer: int, width: int, height: int) -> bool:
        return bool(_c_renderer_resize(_require_handle(renderer, "renderer"), int(width), int(height)))

    def renderer_render_with_extent(
        renderer: int,
        shader: int,
        camera: int,
        width: int,
        height: int,
    ) -> bool:
        return bool(_c_renderer_render_with_extent(
            _require_handle(renderer, "renderer"),
            _require_handle(shader, "shader"),
            _require_handle(camera, "camera"),
            int(width),
            int(height),
        ))

    def render(renderer: int, shader: int, camera: int, display: int) -> None:
        _c_render(
            _require_handle(renderer, "renderer"),
            _require_handle(shader, "shader"),
            _require_handle(camera, "camera"),
            _require_handle(display, "display"),
        )

    def free_renderer(renderer: Optional[int]) -> None:
        _c_free_renderer(renderer)

    def shader_default(display: Optional[int] = None) -> int:
        return _c_shader_default(display)

    def get_shader_from_dbloader(
        name: Union[str, bytes],
        dbloader: int,
        display: Optional[int] = None,
    ) -> int:
        return _c_get_shader_from_dbloader(_cstr(name), _require_handle(dbloader, "dbloader"), display)

    def get_shader_from_source(
        vertex: Union[str, bytes],
        fragment: Union[str, bytes],
        display: Optional[int] = None,
    ) -> int:
        return _c_get_shader_from_source(_cstr(vertex), _cstr(fragment), display)

    def shader_source_is_valid(
        vertex: Union[str, bytes],
        fragment: Union[str, bytes],
        display: Optional[int] = None,
    ) -> bool:
        return bool(_c_shader_source_is_valid(_cstr(vertex), _cstr(fragment), display))

    def free_shader(shader: Optional[int]) -> None:
        _c_free_shader(shader)

    def get_events(display: int) -> int:
        return _c_get_events(_require_handle(display, "display"))

    def display_closed(event: int) -> bool:
        return bool(_c_display_closed(_require_handle(event, "event")))

    def events_empty(events: int) -> bool:
        return bool(_c_events_empty(_require_handle(events, "events")))

    def print_events(events: int) -> None:
        _c_print_events(_require_handle(events, "events"))

    def key_pressed(event: int, keycode: Union[int, KeyCode]) -> bool:
        return bool(_c_key_pressed(_require_handle(event, "event"), int(keycode)))

    def key_released(event: int, keycode: Union[int, KeyCode]) -> bool:
        return bool(_c_key_released(_require_handle(event, "event"), int(keycode)))

    def mouse_pressed_left(event: int) -> bool:
        return bool(_c_mouse_pressed_left(_require_handle(event, "event")))

    def mouse_pressed_right(event: int) -> bool:
        return bool(_c_mouse_pressed_right(_require_handle(event, "event")))

    def mouse_released_left(event: int) -> bool:
        return bool(_c_mouse_released_left(_require_handle(event, "event")))

    def mouse_released_right(event: int) -> bool:
        return bool(_c_mouse_released_right(_require_handle(event, "event")))

    def mouse_moved(event: int) -> Optional[Mouse]:
        ptr = _c_mouse_moved(_require_handle(event, "event"))
        if not ptr:
            return None
        return Mouse(_ptr=ptr)

    def mouse_x(mouse: Union[Mouse, int]) -> int:
        handle = mouse._ptr if isinstance(mouse, Mouse) else mouse
        return int(_c_mouse_x(_require_handle(handle, "mouse")))

    def mouse_y(mouse: Union[Mouse, int]) -> int:
        handle = mouse._ptr if isinstance(mouse, Mouse) else mouse
        return int(_c_mouse_y(_require_handle(handle, "mouse")))

    def free_mouse(mouse: Optional[Union[Mouse, int]]) -> None:
        if mouse is None:
            return
        if isinstance(mouse, Mouse):
            if mouse._ptr:
                _c_free_mouse(mouse._ptr)
                mouse._ptr = None
        else:
            _c_free_mouse(mouse)

    def free_events(events: Optional[int]) -> None:
        _c_free_events(events)

    def create_console_reader() -> int:
        return _c_create_console_reader()

    def console_is_closed(console: int) -> bool:
        return bool(_c_console_is_closed(_require_handle(console, "console")))

    def read_console_buffer(console: int) -> str:
        ptr = _c_read_console_buffer(_require_handle(console, "console"))
        if not ptr:
            return ""
        try:
            raw = ctypes.string_at(ptr)
            return raw.decode("utf-8", errors="replace")
        finally:
            _c_free_console_buffer(ptr)

    def free_console_buffer(buffer: Optional[int]) -> None:
        _c_free_console_buffer(buffer)

    def wait_console_quit(console: Optional[int]) -> None:
        _c_wait_console_quit(console)

    def create_db_loader(filename: Union[str, bytes, os.PathLike[str]]) -> int:
        return _c_create_db_loader(_cstr(filename))

    def free_db_loader(dbloader: Optional[int]) -> None:
        _c_free_db_loader(dbloader)

    def obj2sqlite(
        wavefront: Union[str, bytes, os.PathLike[str]],
        database: Union[str, bytes, os.PathLike[str]],
    ) -> None:
        _c_obj2sqlite(_cstr(wavefront), _cstr(database))

    def obj2bin(
        wavefront: Union[str, bytes, os.PathLike[str]],
        filename: Union[str, bytes, os.PathLike[str]],
    ) -> None:
        _c_obj2bin(_cstr(wavefront), _cstr(filename))

    def obj2compressed(
        wavefront: Union[str, bytes, os.PathLike[str]],
        filename: Union[str, bytes, os.PathLike[str]],
    ) -> None:
        _c_obj2compressed(_cstr(wavefront), _cstr(filename))
