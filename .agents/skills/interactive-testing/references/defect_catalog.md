# Visual Defect Catalog & Rubric for quick-3d

This catalog outlines the primary visual and rendering defects expected in a quick-3d session (Rust + ash/Vulkan 1.2 + winit 0.30, scene data from `models/scene.obj` / `cache/*.q3d2.bin`, `test.bin.gz` via bincode/flate2, or `.db` via optional `sqlite` feature), along with diagnostic signatures and automated detection criteria.

Unlike droidgfxsim, quick-3d has **no physics simulation** — motion comes from the driven camera trajectory and the `Torus` mesh-matrix update. The "dynamic action" requirement therefore certifies that the camera/mesh pipeline is actively changing the frame, not that a simulation is running.

---

## 1. Blank / Black / White Screen (Pipeline Stalls or Clear-Only)
- **Visual Appearance**: Window displays a solid black, gray, or white frame with no geometry visible.
- **Root Cause**: SPIR-V shader/pipeline failure in `Shader::default` / `Shader::from_source` / `Renderer::new`; `FrameUniforms` UBO (`set 0, binding 2`) or shadow depth pass not bound cleanly in `src/renderer.rs`; near/far projection matrix in `src/camera.rs` discarding all vertices; swapchain acquire/present or surface resize error in `src/renderer.rs` / `examples/basic.rs`.
- **Metric Signature**: `max_luminance < 0.05` (Black) or `min_luminance > 0.95` (White).

---

## 2. Frustum Culling Pop-in / Disappearing Geometry
- **Visual Appearance**: Torus or other meshes suddenly disappear when the camera strafes or aims away from the world origin.
- **Root Cause**: `frustum_query` culling with an un-transformed bounding volume or inaccurate Welzl bounding sphere / BVH leaf data in `src/scenegraph.rs`; incorrect frustum plane extraction; stale model or view matrix after `Camera::move_*` / `Camera::aim`.
- **Metric Signature**: Sudden drop in mean luminance or frame delta > 0.40 during smooth camera movement.

---

## 3. Corrupted / Truncated Scene Data (Serialization Faults)
- **Visual Appearance**: Exploding polygons, spikes shooting to infinity, or a partial mesh — geometry that is present but geometrically broken.
- **Root Cause**: Truncated or corrupt `test.bin.gz` or `Q3D2` binary cache (`flate2`/`bincode` decode error in `src/scene.rs`); `src/objloader.rs` / `Scene::from_obj_file` producing degenerate vertex/index data; mismatched index/vertex buffers in `src/renderer.rs`.
- **Metric Signature**: Extreme variance in luminance between adjacent frames, or crash (`panicked at`) during rendering.

---

## 4. Frozen Camera / Input Pipeline Stall
- **Visual Appearance**: Scene renders correctly but never changes across the entire session despite keyboard/mouse input.
- **Root Cause**: Key events mis-mapped in `src/input.rs` (`winit` `KeyCode` conversion), so `W`/`A`/`S`/`D` and `Escape` never fire; `camera.aim` not applied or jumping after `MouseMoved` because `left_button_pressed` or cursor-delta state desyncs in `examples/basic.rs`; `display.poll_events()` draining before frame handling.
- **Metric Signature**: Temporal delta collapses to 0 across all frames (`STATIC_SETTLED` on > 95% of frames) with no Rust panic in the log.

---

## 5. Missing / Corrupted Texture Mapping
- **Visual Appearance**: Meshes render as untextured flat-shaded surfaces or with corrupted memory patterns instead of the diffuse texture map.
- **Root Cause**: `image` crate (v0.25) / `dbloader::decode_image_bytes` failing to decode PNG/JPEG/TGA/BMP texture bytes (or duplicate PNG `iCCP` chunks in `src/objloader.rs`); texture uploaded with wrong format or mip layout in `src/renderer.rs`; `BaseColor` or material texture binding skipped on draw calls.
- **Metric Signature**: Contrast dynamic range < 0.10 in textured scenes, or banding score > 0.12 with otherwise uniform lighting.

---

## 6. Rust Panic / Undefined Behavior
- **Visual Appearance**: Window vanishes abruptly mid-session; no final overview frame captured.
- **Root Cause**: `panic!` in `examples/basic.rs` or `src/renderer.rs`, null pointer or invalid handle at the C FFI boundary (`quick3d.h` exports in `src/lib.rs`, `src/camera.rs`, `src/renderer.rs`), or unhandled Vulkan error on draw/resize.
- **Metric Signature**: `panicked at` present in `app_stdout.log`; `rust_panic_events > 0` forces a FAIL verdict regardless of frame metrics.
