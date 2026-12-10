# Visual Defect Catalog & Rubric for quick-3d

This catalog outlines the primary visual and rendering defects expected in a quick-3d session (Rust + glium/OpenGL, scene data from `test.bin.gz` via bincode/flate2 or `shaders.db` via SQLite), along with diagnostic signatures and automated detection criteria.

Unlike droidgfxsim, quick-3d has **no physics simulation** — motion comes from the driven camera trajectory and the `Torus` mesh-matrix update. The "dynamic action" requirement therefore certifies that the camera/mesh pipeline is actively changing the frame, not that a simulation is running.

---

## 1. Blank / Black / White Screen (Pipeline Stalls or Clear-Only)
- **Visual Appearance**: Window displays a solid black, gray, or white frame with no geometry visible.
- **Root Cause**: Shader compile failure in `Shader::default`/`Shader::from_dbloader` (GLSL version mismatch in `shaders.db`); uniform not bound in `renderer.rs`; near/far clipping plane discarding all vertices (`PerspectiveMatrix3::new(aspect, 45.0, 0.1, 1000.0)`); glium draw call error swallowed by `Err(_) => ()` in the example loop.
- **Metric Signature**: `max_luminance < 0.05` (Black) or `min_luminance > 0.95` (White).

---

## 2. Frustum Culling Pop-in / Disappearing Geometry
- **Visual Appearance**: Torus or other meshes suddenly disappear when the camera strafes or aims away from the world origin.
- **Root Cause**: `frustum_query` culling with an un-transformed bounding volume (object-space AABB tested against a world-space frustum); incorrect plane extraction from the inverse view-projection matrix; stale mesh matrix after `Camera::move_*` rebuilds the modelview matrix.
- **Metric Signature**: Sudden drop in mean luminance or frame delta > 0.40 during smooth camera movement.

---

## 3. Corrupted / Truncated Scene Data (Serialization Faults)
- **Visual Appearance**: Exploding polygons, spikes shooting to infinity, or a partial mesh — geometry that is present but geometrically broken.
- **Root Cause**: Truncated or corrupt `test.bin.gz` (flate2 `Err` path, bincode version skew); `obj2sqlite`/`SceneBuilder` producing degenerate vertex data; mismatched index/vertex counts in `Mesh` after `Scene::from_compressed_binary_file`.
- **Metric Signature**: Extreme variance in luminance between adjacent frames, or crash (`panicked at`) during rendering.

---

## 4. Frozen Camera / Input Pipeline Stall
- **Visual Appearance**: Scene renders correctly but never changes across the entire session despite keyboard/mouse input.
- **Root Cause**: Key events matched against `VirtualKeyCode` that the glium/glutin version renamed (e.g. `Escape` vs `Esc`), so `W`/`A`/`S`/`D` and `Escape` never fire; `camera.aim` not applied after `MouseMoved` because `left_button_pressed` state desyncs; `display.poll_events()` draining before `renderer.render`.
- **Metric Signature**: Temporal delta collapses to 0 across all frames (`STATIC_SETTLED` on > 95% of frames) with no Rust panic in the log.

---

## 5. Missing / Corrupted Texture Mapping
- **Visual Appearance**: Meshes render as untextured flat-shaded surfaces or with corrupted memory patterns instead of the diffuse texture map.
- **Root Cause**: `image` crate (v0.10) failing to decode the texture blob stored in the SQLite DB or binary scene; texture uploaded with wrong channel count; `frustum_query`/`Mesh` texture binding skipped when texture name lookup fails.
- **Metric Signature**: Contrast dynamic range < 0.10 in textured scenes, or banding score > 0.12 with otherwise uniform lighting.

---

## 6. Rust Panic / Undefined Behavior
- **Visual Appearance**: Window vanishes abruptly mid-session; no final overview frame captured.
- **Root Cause**: `panic!` in `examples/basic.rs` (e.g. `Err(e) => panic!("{:?}", e)` in the render loop), null pointer in the C FFI boundary (`camera_aim`/`free_camera` Box transmutation in `src/camera.rs`), glium `Error` on draw.
- **Metric Signature**: `panicked at` present in `app_stdout.log`; `rust_panic_events > 0` forces a FAIL verdict regardless of frame metrics.
