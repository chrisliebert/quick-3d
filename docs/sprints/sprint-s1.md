# Sprint S1 — Modernize toolchain, FFI wrappers, CI, and core tests

| Field | Value |
| :--- | :---- |
| Goal | Modernize toolchain, FFI wrappers, CI, and core tests |
| Dates | 2026-12-10..2026-12-24 |
| Capacity | 5 concurrent lanes |
| Status | completed |
| Updated | 2026-12-12T01:16Z |

## Progress

- **Items:** 17 total — 17 done (100%), 0 claimed, 0 open (0 ready, 0 blocked)

## Committed items

| ID | Priority | Stream | Status | Claimed by | Blockers | Item |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| B-001 | P0 | core | done | coordinator @ 2026-12-11T08:02Z | - | Migrate glium/OpenGL rendering to ash/Vulkan so the crate builds on a modern toolchain |
| B-002 | P0 | core | done | antigravity @ 2026-12-10T08:31Z | - | Make `cargo test` pass on the current Rust toolchain (tests currently open a window and depend on glium) |
| B-013 | P0 | core | done | antigravity @ 2026-12-10T08:31Z | - | Add hierarchical SceneGraph, Welzl bounding-sphere BVH, and frustum_query 0.1.4 SIMD culling |
| B-014 | P0 | core | done | antigravity @ 2026-12-10T08:31Z | - | Implement Vulkan directional shadow mapping (D32 depth pass, scene-anchored ortho matrix, 16-sample Poisson PCF) |
| B-015 | P0 | core | done | antigravity @ 2026-12-10T08:31Z | - | Fix camera FOV/aim clamping, input released/right-mouse, mouse jump, and shader lighting bugs; verify with interactive-testing |
| B-016 | P0 | core | done | antigravity @ 2026-12-10T08:38Z | - | Add Wavefront OBJ/MTL loader with PBR BaseColor/heuristic texture resolution, Q3D2 binary cache, and use sdlgl3-wavefront beach scene by default |
| B-019 | P0 | core | done | antigravity @ 2026-12-11T23:30Z | - | Fix skybox triangular lattice seam on Adreno Vulkan by replacing floor/fract noise with C-infinity domain-warped clouds and directional sun shading |
| B-003 | P1 | ffi | done | lane-l1 @ 2026-12-11T23:44Z | - | Update SWIG wrappers (`quick3d.i`) and C example to the modernized API |
| B-004 | P1 | ffi | done | lane-l1b @ 2026-12-11T23:49Z | - | Refresh Python bindings example and smoke test against the new API |
| B-005 | P1 | docs | done | antigravity @ 2026-12-11T23:19Z | - | Rewrite build/usage section of README for the current toolchain and drop stale wercker/travis badges |
| B-006 | P1 | build | done | lane-l2 @ 2026-12-11T23:37Z | - | Replace wercker.yml with GitHub Actions (windows + ubuntu, cargo check/test) |
| B-017 | P1 | core | done | antigravity @ 2026-12-11T23:17Z | - | Add Vulkan cubemap/procedural skybox pipeline and shaders (skybox.vert/frag) with sun alignment and optional cubemap faces |
| B-018 | P1 | core | done | antigravity @ 2026-12-11T23:25Z | - | Optimize startup texture decode/upload batching, zero-alloc BVH culling, draw texture sorting, early-Z skybox, and CPU normal matrix |
| B-021 | P1 | core | done | lane-l4b @ 2026-12-11T23:42Z | - | Guard test_load_sdlgl3_wavefront_beach_scene in src/lib.rs when gitignored models/scene.obj is absent so GitHub Actions CI passes |
| B-007 | P2 | tests | done | lane-l3 @ 2026-12-11T23:37Z | - | Add scene round-trip regression test: binary and compressed-binary equality without a display |
| B-008 | P2 | core | done | lane-l4 @ 2026-12-11T23:38Z | - | Replace rustc-serialize/bincode with serde and derive Encodable/Decodable in common.rs |
| B-020 | P2 | core | done | antigravity @ 2026-12-11T23:33Z | - | Adjust default camera framing for Torus/test.bin.gz scenes to an elevated 3/4 view showing all shapes, shadows, and skybox clearly |

## Streams

- **build** (1 items: 1 done, 0 claimed, 0 open / 0 ready) — scope: `.github/**`, `wercker.yml`
- **core** (12 items: 12 done, 0 claimed, 0 open / 0 ready) — scope: `src/**`, `shaders/**`, `examples/**`, `build.rs`, `Cargo.toml`, `shaders.db`
- **docs** (1 items: 1 done, 0 claimed, 0 open / 0 ready) — scope: `README.md`, `docs/**`
- **ffi** (2 items: 2 done, 0 claimed, 0 open / 0 ready) — scope: `quick3d.i`, `ffi/**`
- **tests** (1 items: 1 done, 0 claimed, 0 open / 0 ready) — scope: `tests/**`

## Concurrent Wave Plan

- **Capacity:** 5 max lanes (0 active reservation(s), 0 dispatchable lane(s))

## Notes

Active sprint covering core serialization cleanup (B-008), SWIG/C/Python FFI updates (B-003 -> B-004), GitHub Actions CI (B-006), README refresh (B-005), and headless round-trip tests (B-007).
