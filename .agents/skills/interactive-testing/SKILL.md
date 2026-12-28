---
name: interactive-testing
description: >-
  Build, run, and visually test quick-3d rendered scenes interactively.
  Launches the Rust example renderer (ash/Vulkan 1.2), drives the camera via
  keyboard (W/A/S/D) and mouse-drag aim, nudges the Torus mesh to verify the
  mesh-matrix update pipeline, captures high-fidelity visual frames over
  extended sessions (30s+), and runs automated computer vision analysis for
  visual artifacts (blank frames, clipping, texture faults, frozen scene).
---

# Interactive Visual Testing Skill for quick-3d

This skill provides an automated, agentic framework for verifying the visual rendering quality of the `quick3d` Rust library. It runs the bundled `example` binary for 30+ seconds, drives the camera across diverse viewpoints, nudges the movable `Torus` mesh to exercise the mesh-transform pipeline, captures time-series visual frames, and inspects them for rendering defects.

## Overview & Capabilities

- **Automated Build**: Runs `cargo build --examples` (optionally with `--features sqlite`) before launching, unless `--no-build` is set.
- **Scene Loading**: Loads the bundled `models/scene.obj` (`sdlgl3-wavefront` beach scene) by default (override with `--scene-file`); `.bin.gz`, `.bin`, and `.db` (sqlite feature) also supported.
- **Camera Navigation**: Drives the camera via `W` (forward), `A`/`D` (strafe), `S` (backward), and mouse-drag left-button aim (`Camera::aim`), across a 5-phase trajectory.
- **Mesh Transform Verification**: Holds the `I` key to drive `Torus` vertical motion, exercising the `mesh.matrix` uniform update path.
- **Time-Series Captures**: Samples high-resolution frames every 2.5 seconds over 30+ seconds.
- **Automated Defect Diagnostics**: Analyzes luminance, contrast dynamic range, banding frequency, and inter-frame temporal motion to flag rendering defects.

---

## Running an Interactive Test

To run a 35-second visual test session (defaults to `models/scene.obj`, or pass `--scene-file test.bin.gz`):

```powershell
python .agents/skills/interactive-testing/scripts/interactive_visual_test.py --duration 35.0 --interval 2.5
```

### Script Arguments

| Flag | Default | Description |
|------|---------|-------------|
| `--mode` | `window` | Capture mode: `window` (GUI `PrintWindow`/`screencapture`) or `headless` (surface-less offscreen via `headless_capture script`) |
| `--backend` | `vulkan` | Backend for `--mode headless` (`vulkan` or `webgpu`) |
| `--adapter` | `auto` | Adapter preference for `--mode headless` (`auto`, `hardware`, or `software`) |
| `--scene-file` | `models/scene.obj` | Scene file (`.obj`, `.bin.gz`, `.bin`, or `.db`) to load |
| `--duration` | `35.0` | Test run duration in seconds (must be ≥ 30s) |
| `--interval` | `2.5` | Sampling period in seconds between frame captures |
| `--output-dir` | Auto-generated | Path to directory where PNG frames and reports are saved |
| `--no-build` | False | Skips `cargo build --examples` before launching |
| `--features-sqlite` | False | Passes `--features sqlite` to the build/run command (enables `.db` scene/shader loading) |

---

## Camera Trajectory Phases (35s Session)

1. **Phase 1 (0s - 5s)**: Scene load (Wavefront `.obj`/`.mtl` or `Q3D2`/`.bin.gz` decode, mesh/texture/skybox upload), initial camera framing, first rendered frames.
2. **Phase 2 (5s - 12s)**: Hold `W` to move the camera forward toward the scene geometry (`Camera::move_forward`).
3. **Phase 3 (12s - 20s)**: Mouse-drag aim left, then right, to exercise `Camera::aim` yaw/pitch across the full arc (verifies frustum culling and view-matrix stability).
4. **Phase 4 (20s - 27s)**: Strafe left (`A`) then right (`D`) to verify `Camera::move_left`/`move_right`.
5. **Phase 5 (27s - 35s)**: Hold `I` to drive `Torus` vertical mesh-matrix motion, then press `S` to pull back for a full-scene overview frame.

---

## Output Artifacts & Diagnostics

Every test session produces:
- `frame_XXX_YY.Ys.png`: High-resolution visual snapshots at each time step.
- `app_stdout.log`: Combined stdout/stderr from the renderer process (panics render as a FAIL signal).
- `visual_test_report.json`: Machine-readable metrics for each frame.
- `test_report.md`: Human-readable summary table with verdict (`PASS`, `WARN`, `FAIL`).

Refer to the [Visual Defect Catalog](./references/defect_catalog.md) for full descriptions of defect classifications and thresholds.

---

## Headless E2E & Cross-Backend Parity (Preferred When Possible)

When testing rendering, shaders, lighting, shadows, or post-processing without requiring OS window/input/swapchain verification, prefer the surface-less headless E2E pipeline (`examples/headless_capture.rs`, `tests/headless_capture_e2e.rs`):

- **Parallel E2E test suite (Vulkan + WebGPU + cross-backend parity):**
  ```powershell
  cargo test --test headless_capture_e2e --features webgpu -- --nocapture
  ```
- **Cross-backend parity check (OS-aware):**
  - **Windows / Linux (WebGPU vs Vulkan):**
    ```powershell
    cargo run --example headless_capture --features webgpu -- parity --scene test.bin.gz --webgpu-adapter software --diff-dir target\e2e_diffs\parity
    ```
  - **macOS (WebGPU vs Metal):** compare WebGPU headless captures against Apple Metal (`cargo test --test metal_visual_parity` + `Renderer::new_webgpu_headless`, and `headless_capture parity` once Metal `render_and_readback` lands).
- **Deterministic before/after regression compare:**
  ```powershell
  cargo run --example headless_capture --features webgpu -- shot --scene test.bin.gz --out target\e2e_captures\before.png --meta target\e2e_captures\before.meta.json
  # ... make changes ...
  cargo run --example headless_capture --features webgpu -- shot --scene test.bin.gz --out target\e2e_captures\after.png
  cargo run --example headless_capture --features webgpu -- compare target\e2e_captures\before.png target\e2e_captures\after.png --tier exact --diff-dir target\e2e_diffs\regression
  ```
  Use `--tier exact` for same-GPU/driver A/B checks and `--tier tolerant` for cross-backend or cross-driver comparisons.
- **Scripted stdin capture mode (no OS window required):**
  `headless_capture script --scene test.bin.gz --out-dir target\headless_script` accepts `move`, `strafe`, `aim`, `torus`, `set <feature> <val>`, `resize <w> <h>`, `settle <n>`, `shot <name>`, and `quit`.
