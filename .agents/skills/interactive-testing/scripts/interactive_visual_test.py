#!/usr/bin/env python3
"""
Interactive Visual Testing Framework for quick-3d
==================================================
Executes an automated visual testing session on the quick-3d Rust example.
Builds the project (unless --no-build), launches the renderer with the bundled
test scene, drives the camera via keyboard (W/A/S/D) and mouse-drag aim, nudges
the movable Torus mesh to exercise the mesh-transform pipeline, captures visual
frames over an extended duration (>=30 seconds), evaluates images for visual
defects, computes inter-frame motion metrics, and produces a structured report.
"""

import argparse
import ctypes
from ctypes import wintypes
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

user32 = ctypes.windll.user32
gdi32 = ctypes.windll.gdi32

WM_KEYDOWN = 0x0100
WM_KEYUP = 0x0101
WM_LBUTTONDOWN = 0x0201
WM_LBUTTONUP = 0x0202
WM_MOUSEMOVE = 0x0200
VK_ESCAPE = 0x1B
VK_W = 0x57
VK_A = 0x41
VK_S = 0x53
VK_D = 0x44
VK_I = 0x49

class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ('biSize', wintypes.DWORD),
        ('biWidth', wintypes.LONG),
        ('biHeight', wintypes.LONG),
        ('biPlanes', wintypes.WORD),
        ('biBitCount', wintypes.WORD),
        ('biCompression', wintypes.DWORD),
        ('biSizeImage', wintypes.DWORD),
        ('biXPelsPerMeter', wintypes.LONG),
        ('biYPelsPerMeter', wintypes.LONG),
        ('biClrUsed', wintypes.DWORD),
        ('biClrImportant', wintypes.DWORD)
    ]


def find_app_window(pid: int, timeout: float = 20.0) -> wintypes.HWND:
    """Find the quick-3d example window ('Rust Window') for the given pid."""
    start = time.time()
    found_hwnd = None

    WNDENUMPROC = ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)

    def enum_cb(hwnd, lparam):
        nonlocal found_hwnd
        p = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(p))
        if p.value == pid:
            length = user32.GetWindowTextLengthW(hwnd)
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            title = buf.value.lower()
            if 'rust window' in title or 'quick3d' in title or 'quick-3d' in title:
                found_hwnd = hwnd
                return False
        return True

    cb = WNDENUMPROC(enum_cb)
    while time.time() - start < timeout:
        user32.EnumWindows(cb, 0)
        if found_hwnd and user32.IsWindowVisible(found_hwnd):
            return found_hwnd
        time.sleep(0.3)
    return None


def capture_window(hwnd: wintypes.HWND, output_path: Path) -> bool:
    rect = wintypes.RECT()
    user32.GetClientRect(hwnd, ctypes.byref(rect))
    w = rect.right - rect.left
    h = rect.bottom - rect.top
    if w <= 0 or h <= 0:
        return False

    hdc_window = user32.GetDC(hwnd)
    hdc_mem = gdi32.CreateCompatibleDC(hdc_window)
    hbm = gdi32.CreateCompatibleBitmap(hdc_window, w, h)
    gdi32.SelectObject(hdc_mem, hbm)

    # PrintWindow with PW_RENDERFULLCONTENT (2) to capture hardware-rendered GL content
    user32.PrintWindow(hwnd, hdc_mem, 2)

    bi = BITMAPINFOHEADER()
    bi.biSize = ctypes.sizeof(BITMAPINFOHEADER)
    bi.biWidth = w
    bi.biHeight = -h  # top-down
    bi.biPlanes = 1
    bi.biBitCount = 32
    bi.biCompression = 0

    buf_size = w * h * 4
    buf = (ctypes.c_char * buf_size)()
    gdi32.GetDIBits(hdc_mem, hbm, 0, h, buf, ctypes.byref(bi), 0)

    gdi32.DeleteObject(hbm)
    gdi32.DeleteDC(hdc_mem)
    user32.ReleaseDC(hwnd, hdc_window)

    try:
        import numpy as np
        from PIL import Image
        arr = np.frombuffer(buf, dtype=np.uint8).reshape((h, w, 4))
        rgb = arr[:, :, [2, 1, 0]]  # BGRA -> RGB
        Image.fromarray(rgb).save(output_path)
        return True
    except Exception as e:
        print(f"capture_window: failed to encode frame: {e}")
        return False


def _key_lparam(scancode: int, extended: bool, is_up: bool) -> int:
    extended_flag = (1 << 24) if extended else 0
    if is_up:
        return 1 | (scancode << 16) | extended_flag | (1 << 30) | (1 << 31)
    return 1 | (scancode << 16) | extended_flag


def send_key_down(hwnd: wintypes.HWND, vk_code: int):
    scancode = user32.MapVirtualKeyW(vk_code, 0)
    user32.PostMessageW(hwnd, WM_KEYDOWN, vk_code, _key_lparam(scancode, False, False))


def send_key_up(hwnd: wintypes.HWND, vk_code: int):
    scancode = user32.MapVirtualKeyW(vk_code, 0)
    user32.PostMessageW(hwnd, WM_KEYUP, vk_code, _key_lparam(scancode, False, True))


def send_key(hwnd: wintypes.HWND, vk_code: int, hold: float = 0.05):
    send_key_down(hwnd, vk_code)
    time.sleep(hold)
    send_key_up(hwnd, vk_code)


def send_mouse_down(hwnd: wintypes.HWND, x: int, y: int):
    lparam = ((y & 0xFFFF) << 16) | (x & 0xFFFF)
    user32.PostMessageW(hwnd, WM_LBUTTONDOWN, 0x0001, lparam)


def send_mouse_up(hwnd: wintypes.HWND, x: int, y: int):
    lparam = ((y & 0xFFFF) << 16) | (x & 0xFFFF)
    user32.PostMessageW(hwnd, WM_LBUTTONUP, 0, lparam)


def send_mouse_move(hwnd: wintypes.HWND, x: int, y: int):
    lparam = ((y & 0xFFFF) << 16) | (x & 0xFFFF)
    user32.PostMessageW(hwnd, WM_MOUSEMOVE, 0x0001, lparam)


def mouse_drag_aim(hwnd: wintypes.HWND, start_x: int, start_y: int,
                   dx: int, dy: int, steps: int = 8):
    """Simulate a left-button mouse drag to drive Camera::aim."""
    send_mouse_down(hwnd, start_x, start_y)
    time.sleep(0.02)
    for i in range(1, steps + 1):
        nx = start_x + int(dx * i / steps)
        ny = start_y + int(dy * i / steps)
        send_mouse_move(hwnd, nx, ny)
        time.sleep(0.015)
    send_mouse_up(hwnd, start_x + dx, start_y + dy)
    time.sleep(0.05)


def build_project(project_root: Path, features_sqlite: bool) -> bool:
    cmd = ["cargo", "build", "--examples"]
    if features_sqlite:
        cmd.append("--features")
        cmd.append("sqlite")
    print(f"Building quick-3d: {' '.join(cmd)} ...")
    proc = subprocess.run(cmd, cwd=str(project_root),
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, errors="ignore")
    tail = "\n".join((proc.stdout or "").splitlines()[-15:])
    if proc.returncode != 0:
        print("Build failed:\n" + tail)
        return False
    print("Build OK.\n" + "\n".join(tail.splitlines()[-3:]))
    return True


def find_example_exe(project_root: Path) -> Path:
    candidates = [
        project_root / "target" / "debug" / "examples" / "example.exe",
        project_root / "target" / "release" / "examples" / "example.exe",
    ]
    for c in candidates:
        if c.exists():
            return c
    # newer cargo may hash the name for examples with the same base name
    examples_dir = project_root / "target" / "debug" / "examples"
    if examples_dir.exists():
        for f in examples_dir.iterdir():
            if f.name.startswith("example") and f.name.endswith(".exe"):
                return f
    return None


def parse_panic_count(log_path: Path) -> int:
    if not log_path.exists():
        return 0
    count = 0
    with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if "panicked at" in line or "thread '" in line and 'panicked' in line:
                count += 1
    return count


def main():
    parser = argparse.ArgumentParser(
        description="Automated Interactive Visual Testing for quick-3d")
    parser.add_argument("--scene-file", default="models/scene.obj",
                        help="Scene file to load (models/scene.obj, test.bin.gz, .bin, or .db)")
    parser.add_argument("--duration", type=float, default=35.0,
                        help="Test duration in seconds")
    parser.add_argument("--interval", type=float, default=2.5,
                        help="Frame capture interval")
    parser.add_argument("--output-dir", default=None, help="Output directory")
    parser.add_argument("--no-build", action="store_true",
                        help="Skip cargo build step")
    parser.add_argument("--features-sqlite", action="store_true",
                        help="Build/run with the sqlite feature (enables .db scenes)")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[4]
    if args.output_dir:
        out_dir = Path(args.output_dir)
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = project_root / "artifacts" / f"visual_test_{timestamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.no_build:
        if not build_project(project_root, args.features_sqlite):
            sys.exit(1)

    exe_path = find_example_exe(project_root)
    if exe_path is None:
        print("Error: example.exe not found. Run 'cargo build --examples' first.")
        sys.exit(1)

    scene_arg = args.scene_file
    scene_abs = (project_root / scene_arg).resolve()
    if not scene_abs.exists():
        print(f"Warning: scene file {scene_abs} not found (falling back to CWD-relative lookup).")

    cmd = [str(exe_path), scene_arg]
    print(f"Launching quick-3d example: {' '.join(cmd)}")
    stdout_log_path = out_dir / "app_stdout.log"
    stdout_file = open(stdout_log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, cwd=str(project_root),
                            stdout=stdout_file, stderr=subprocess.STDOUT)

    try:
        hwnd = find_app_window(proc.pid, timeout=45.0)
        if not hwnd:
            print("Failed to locate 'Rust Window' application window.")
            proc.terminate()
            stdout_file.close()
            sys.exit(1)

        print(f"Found quick-3d window (HWND: {hwnd}). Running {args.duration}s trajectory test...")
        user32.SetForegroundWindow(hwnd)
        user32.SetFocus(hwnd)
        time.sleep(0.3)

        rect = wintypes.RECT()
        user32.GetClientRect(hwnd, ctypes.byref(rect))
        win_w = rect.right - rect.left
        win_h = rect.bottom - rect.top
        center_x = max(200, win_w // 2)
        center_y = max(150, win_h // 2)

        start_time = time.time()
        last_capture = 0.0
        last_nav = -1.0
        frame_idx = 0

        while time.time() - start_time < args.duration:
            elapsed = time.time() - start_time
            if elapsed - last_capture >= args.interval:
                frame_path = out_dir / f"frame_{frame_idx:03d}_{elapsed:.1f}s.png"
                if capture_window(hwnd, frame_path):
                    print(f"Captured frame {frame_idx:03d} at {elapsed:.1f}s -> {frame_path.name}")
                    frame_idx += 1
                last_capture = elapsed

            # ---- 5-phase 35s calibrated camera trajectory for quick-3d test.bin.gz ----
            # Phase 1 (0.0-5.0s):  scene load & initial framing (passive)
            # Phase 2 (5.0-12.0s): hold W to move camera forward (Camera::move_forward)
            # Phase 3 (12.0-20.0s): mouse-drag aim left then right (Camera::aim yaw/pitch)
            # Phase 4 (20.0-27.0s): strafe A then D (Camera::move_left/right)
            # Phase 5 (27.0-35.0s): hold I to drive Torus vertical, then S to pull back
            if elapsed - last_nav >= 0.45:
                last_nav = elapsed
                if 5.0 <= elapsed < 12.0:
                    # Hold W forward for a brief beat per tick (release resets speed)
                    send_key_down(hwnd, VK_W)
                    time.sleep(0.35)
                    send_key_up(hwnd, VK_W)
                elif 12.0 <= elapsed < 20.0:
                    if 12.0 <= elapsed < 16.0:
                        mouse_drag_aim(hwnd, center_x, center_y, dx=-120, dy=0, steps=10)
                    else:
                        mouse_drag_aim(hwnd, center_x, center_y, dx=120, dy=0, steps=10)
                elif 20.0 <= elapsed < 27.0:
                    if 20.0 <= elapsed < 23.5:
                        send_key(hwnd, VK_A, hold=0.10)
                        time.sleep(0.15)
                        send_key(hwnd, VK_A, hold=0.10)
                    else:
                        send_key(hwnd, VK_D, hold=0.10)
                        time.sleep(0.15)
                        send_key(hwnd, VK_D, hold=0.10)
                elif 27.0 <= elapsed < 33.0:
                    # Hold I (drives Torus if present) and gentle yaw oscillation to keep scene framed
                    send_key_down(hwnd, VK_I)
                    time.sleep(0.15)
                    dx = -20 if elapsed < 30.0 else 20
                    mouse_drag_aim(hwnd, center_x, center_y, dx=dx, dy=0, steps=5)
                    send_key_up(hwnd, VK_I)
                elif 33.0 <= elapsed <= 35.0:
                    # Pull back for a full-scene overview
                    send_key(hwnd, VK_S, hold=0.15)

            time.sleep(0.05)

        print("Testing complete. Sending Escape to close...")
        send_key(hwnd, VK_ESCAPE, 0.1)
        time.sleep(1.0)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        stdout_file.close()

    panic_count = parse_panic_count(stdout_log_path)
    print(f"Rust panic check: {'PASS (0 panics)' if panic_count == 0 else f'FAIL ({panic_count} panic lines)'}")

    # Analyze captured frames
    from analyze_captures import analyze_directory
    report = analyze_directory(out_dir, panic_count=panic_count)
    print(f"Output directory: {out_dir}")
    print(f"Overall verdict: {report.get('overall_verdict', 'UNKNOWN')}")
    print("Interactive visual testing session finished.")
    if report.get("overall_verdict") == "FAIL":
        sys.exit(1)


if __name__ == "__main__":
    main()
