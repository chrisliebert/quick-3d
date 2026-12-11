# quick-3d Backlog

Shared coordination log for all agents working in this repository.

**Status:** `open` → `claimed` → `done`
**Priority:** P0 (critical path) · P1 (committed) · P2 (sprint candidate) · P3 (nice to have)
**Streams:** disjoint development lanes — one lane owns one stream's files at a time.

| ID | Priority | Sprint | Stream | Item | Source | Status | Claimed by | Plan | Notes / Result |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| B-001 | P0 | S1 | core | Migrate glium/OpenGL rendering to ash/Vulkan so the crate builds on a modern toolchain | lib.rs / renderer.rs / shader.rs | done | coordinator @ 2026-12-11T08:02Z | Verify landed ash/Vulkan migration from commit 29378a5 | 2026-12-11: Verified ash 0.38 / winit 0.30 migration landed in 29378a5 (cargo check --examples ok; cargo test 8/8 passed); unblocks B-003 |
| B-002 | P0 | S1 | core | Make `cargo test` pass on the current Rust toolchain (tests currently open a window and depend on glium) | lib.rs tests | done | antigravity @ 2026-12-10T08:31Z | Replace glium/glutin with ash/winit and make headless cargo test pass without opening a window | 2026-12-10: Migrated lib/tests to ash/winit headless tests; cargo test passes 7/7 without opening a window |
| B-003 | P1 | S1 | ffi | Update SWIG wrappers (`quick3d.i`) and C example to the modernized API | quick3d.i, ffi/C | open |  |  | depends on B-001 |
| B-004 | P1 | S1 | ffi | Refresh Python bindings example and smoke test against the new API | ffi/Python | open |  |  | depends on B-003 |
| B-005 | P1 | S1 | docs | Rewrite build/usage section of README for the current toolchain and drop stale wercker/travis badges | README.md | done | antigravity @ 2026-12-11T23:19Z | Update README.md for ash/Vulkan toolchain, drop stale Travis/Wercker badges, embed updated skybox screenshots in docs/, and cite all sources for bundled example data | 2026-12-11: Updated README.md for ash/Vulkan toolchain, dropped stale Travis/Wercker badges, added skybox screenshots in docs/screenshots/, and cited all example data sources |
| B-006 | P1 | S1 | build | Replace wercker.yml with GitHub Actions (windows + ubuntu, cargo check/test) | .github/workflows | open |  |  |  |
| B-007 | P2 | S1 | tests | Add scene round-trip regression test: binary and compressed-binary equality without a display | scene.rs | open |  |  |  |
| B-008 | P2 | S1 | core | Replace rustc-serialize/bincode with serde and derive Encodable/Decodable in common.rs | common.rs, scene.rs | open |  |  |  |
| B-009 | P2 | S2 | core | Use uniform buffer objects for camera/matrices on supported hardware | renderer.rs | done | antigravity @ 2026-12-10T08:31Z | Bind FrameUniforms UBO (projection, view, lightSpaceMatrix, lightPos) in Vulkan descriptor set 0 binding 2 | 2026-12-10: Implemented FrameUniforms UBO at Vulkan set 0 binding 2 for projection, view, lightSpaceMatrix, lightPos |
| B-010 | P2 | S2 | ffi | Refresh Java wrapper example (build.gradle, Example.java) to the modernized API | ffi/Java | open |  |  | depends on B-004 |
| B-011 | P3 | S2 | docs | Add an Android example (nice-to-have per README) | examples/ | open |  |  |  |
| B-012 | P3 | S2 | core | Detect image format from file extension in dbloader instead of hard-coding | dbloader.rs | open |  |  |  |
| B-013 | P0 | S1 | core | Add hierarchical SceneGraph, Welzl bounding-sphere BVH, and frustum_query 0.1.4 SIMD culling | src/scenegraph.rs, src/renderer.rs, Cargo.toml | done | antigravity @ 2026-12-10T08:31Z | Port SceneGraph + Welzl BVH from sdlgl3-wavefront and integrate frustum_query 0.1.4 SoA SIMD | 2026-12-10: Added src/scenegraph.rs with SceneGraph, Welzl bounding spheres, CullBvh, and frustum_query 0.1.4 execute_simd |
| B-014 | P0 | S1 | core | Implement Vulkan directional shadow mapping (D32 depth pass, scene-anchored ortho matrix, 16-sample Poisson PCF) | src/renderer.rs, shaders/ | done | antigravity @ 2026-12-10T08:31Z | Implement Vulkan shadow depth pass and 16-sample Poisson PCF fragment shader compiled to SPIR-V | 2026-12-10: Added D32_SFLOAT directional shadow pass, scene-anchored ortho matrix, and 16-sample Poisson PCF SPIR-V shaders |
| B-015 | P0 | S1 | core | Fix camera FOV/aim clamping, input released/right-mouse, mouse jump, and shader lighting bugs; verify with interactive-testing | src/camera.rs, src/input.rs, src/shader.rs, examples/basic.rs | done | antigravity @ 2026-12-10T08:31Z | Fix camera radians FOV, pitch/yaw/clamp, input released/right button, mouse jump, and shader lighting; verify via interactive_visual_test.py | 2026-12-10: Fixed camera 45deg radians FOV & pitch clamp, input released/right-mouse bugs, mouse jump, shader lighting; verified PASS via interactive_visual_test.py (11/13 dynamic, 0 panics) |
| B-016 | P0 | S1 | core | Add Wavefront OBJ/MTL loader with PBR BaseColor/heuristic texture resolution, Q3D2 binary cache, and use sdlgl3-wavefront beach scene by default | src/objloader.rs, src/scene.rs, src/renderer.rs, examples/basic.rs | done | antigravity @ 2026-12-10T08:38Z | Port sdlgl3-wavefront OBJ/MTL material+texture resolution and beach scene (models/scene.obj) into quick-3d with indexed Vulkan draws and binary caching | 2026-12-10: Added src/objloader.rs (tobj + BaseColor/heuristic mapping + PNG iCCP sanitizer + Q3D2 cache), copied sdlgl3-wavefront beach assets (models/scene.obj + textures), indexed Vulkan draw path, and verified PASS (8/8 unit tests + 35s interactive visual test) |
| B-017 | P1 | S1 | core | Add Vulkan cubemap/procedural skybox pipeline and shaders (skybox.vert/frag) with sun alignment and optional cubemap faces | src/renderer.rs, src/shader.rs, shaders/ | done | antigravity @ 2026-12-11T23:17Z | Add Vulkan skybox pipeline, shaders/skybox.vert+frag compiled to SPIR-V, and optional cubemap API; verify with cargo test and interactive_visual_test.py | 2026-12-11: Added Vulkan skybox pipeline (shaders/skybox.vert+frag with 2D simplex clouds, sun alignment, optional cubemap faces), fixed mouse-press delta jump in examples/basic.rs; verified PASS (9/9 cargo test, 35s interactive visual test 11/13 dynamic, 0 panics) |
| B-018 | P1 | S1 | core | Optimize startup texture decode/upload batching, zero-alloc BVH culling, draw texture sorting, early-Z skybox, and CPU normal matrix | src/renderer.rs, src/scenegraph.rs, shaders/ | done | antigravity @ 2026-12-11T23:25Z | Parallelize texture decoding + batch GPU mip uploads, add zero-alloc CullBvh::collect_visible_into, texture-sort draws, early-Z post-opaque skybox, and CPU normal matrix | 2026-12-11: Parallel texture decode + single-batch GPU mip upload (startup 3.022s -> 2.226s), zero-alloc CullBvh::collect_visible_into with cached leaf FrustumQuery SoA, cached scene_bounds, texture-sorted draw batching, early-Z post-opaque skybox, and CPU precomputed normal matrix; verified PASS (10/10 cargo test, 35s interactive visual test 11/13 dynamic, 0 panics) |
| B-019 | P0 | S1 | core | Fix skybox triangular lattice seam on Adreno Vulkan by replacing floor/fract noise with C-infinity domain-warped clouds and directional sun shading | shaders/skybox.frag | done | antigravity @ 2026-12-11T23:30Z | Replace floor/fract simplex lattice noise in shaders/skybox.frag with C-infinity domain-warped FBM and directional sun cloud lighting; verify upward-sky and beach views | 2026-12-11: Replaced floor/fract simplex noise in shaders/skybox.frag with C-infinity domain-warped wave FBM + 2-tap sun cloud lighting, eliminating triangular lattice seams on Adreno Vulkan; verified upward/sun/overview captures (max dx/dy 3..4), 35s visual test PASS (11/13 dynamic, 0 panics) |
| B-020 | P2 | S1 | core | Adjust default camera framing for Torus/test.bin.gz scenes to an elevated 3/4 view showing all shapes, shadows, and skybox clearly | examples/basic.rs | done | antigravity @ 2026-12-11T23:33Z | Use elevated 3/4 Camera::look_at framing for Torus/test.bin.gz scenes in examples/basic.rs; verify with cargo test and 32s interactive visual test | 2026-12-11: Updated default Torus/test.bin.gz camera in examples/basic.rs to elevated front-right 3/4 view (7.2, 4.6, 11.2) -> (1.0, 1.2, 1.4); verified PASS (10/10 cargo test, 32s visual test 6/7 dynamic, 0 panics) |

## Streams and scopes

- **core** — `src/**`, `shaders/**`, `examples/**`, `build.rs`, `Cargo.toml`, `shaders.db`
- **ffi** — `quick3d.i`, `ffi/**`
- **docs** — `README.md`, `docs/**`
- **build** — `.github/**`, `wercker.yml`
- **tests** — `tests/**`

Note: Integration tests under `tests/**` run concurrently with `core`. If a `tests` row must modify `#[cfg(test)]` inside `src/lib.rs`, reserve `--scope src/lib.rs` explicitly and serialize against `core` lanes touching `src/lib.rs`.

## Sprint plans

Sprint definitions, capacities, committed items, and computed concurrent wave plans live in `docs/sprints/` (managed via `scripts/backlog.py sprint`, `sprints`, `sprint-sync`, and `wave`).

- [Sprint S1](sprints/sprint-s1.md) — Active toolchain, FFI, CI, and regression test sprint
- [Sprint S2](sprints/sprint-s2.md) — Planned Java FFI, loader, and Android example sprint

## Concurrency rules

- Only mutate the backlog through `scripts/backlog.py` — concurrent hand-edits of this table lose updates.
- One lane owns one stream at a time; the ownership record lives in `docs/.backlog/reservations.json` with disjoint file scopes.
- Reserve your stream (`reserve --stream ... --lane ... --scope ... --agent ...`) before claiming a row (`claim ID --agent ... --lane ...`).
- Close each row with verified command output before claiming the next row, and release your stream reservation when the lane finishes.
- Validate table hygiene, dependencies, reservations, and sprint sync anytime with `python scripts/backlog.py check`.
- See [AGENTS.md](../AGENTS.md) for the worker protocol and [dispatch-wave skill](../.agents/skills/dispatch-wave/SKILL.md) for multi-agent sprint wave orchestration.
