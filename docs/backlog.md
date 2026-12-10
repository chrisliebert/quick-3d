# quick-3d Backlog

Shared coordination log for all agents working in this repository.

**Status:** `open` → `claimed` → `done`
**Priority:** P0 (critical path) · P1 (committed) · P2 (sprint candidate) · P3 (nice to have)
**Streams:** disjoint development lanes — one lane owns one stream's files at a time.

| ID | Priority | Sprint | Stream | Item | Source | Status | Claimed by | Plan | Notes / Result |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| B-001 | P0 | S1 | core | Migrate glium/OpenGL rendering to ash/Vulkan so the crate builds on a modern toolchain | lib.rs / renderer.rs / shader.rs | claimed | lane-A @ 2026-12-10T06:18Z | test claim |  |
| B-002 | P0 | S1 | core | Make `cargo test` pass on the current Rust toolchain (tests currently open a window and depend on glium) | lib.rs tests | done | antigravity @ 2026-12-10T08:31Z | Replace glium/glutin with ash/winit and make headless cargo test pass without opening a window | 2026-12-10: Migrated lib/tests to ash/winit headless tests; cargo test passes 7/7 without opening a window |
| B-003 | P1 | S1 | ffi | Update SWIG wrappers (`quick3d.i`) and C example to the modernized API | quick3d.i, ffi/C | open |  |  | depends on B-001 |
| B-004 | P1 | S1 | ffi | Refresh Python bindings example and smoke test against the new API | ffi/Python | open |  |  | depends on B-003 |
| B-005 | P1 | S1 | docs | Rewrite build/usage section of README for the current toolchain and drop stale wercker/travis badges | README.md | open |  |  |  |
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

## Streams and scopes

- **core** — `src/**`, `build.rs`, `Cargo.toml`, `shaders.db`
- **ffi** — `quick3d.i`, `ffi/**`
- **docs** — `README.md`, `docs/**`
- **build** — `.github/**`, `wercker.yml`
- **tests** — `tests/**`, `src/lib.rs` test module

## Concurrency rules

- Only mutate the backlog through `scripts/backlog.py` — concurrent hand-edits of this table lose updates.
- One lane owns one stream at a time; the ownership record lives in `docs/.backlog/reservations.json`.
- Claim a row before touching any file; close it with a verification note before starting the next row.
- See [AGENTS.md](/AGENTS.md) for the full protocol.
