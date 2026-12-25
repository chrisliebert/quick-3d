# Sprint S3 — Quick3D Studio embedding (#19-#22), transparency (#6), instancing (#8), benchmarks (#4), texture tests (#7), and FFI codegen evaluation (#13)

| Field | Value |
| :--- | :---- |
| Goal | Quick3D Studio embedding (#19-#22), transparency (#6), instancing (#8), benchmarks (#4), texture tests (#7), and FFI codegen evaluation (#13) |
| Dates | 2026-12-19..2027-01-02 |
| Capacity | 4 concurrent lanes |
| Status | completed |
| Updated | 2026-12-25T05:02Z |

## Progress

- **Items:** 10 total — 10 done (100%), 0 claimed, 0 open (0 ready, 0 blocked)

## Committed items

| ID | Priority | Stream | Status | Claimed by | Blockers | Item |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| B-023 | P0 | core | done | lane-s3-l1 @ 2026-12-19T22:30Z | - | Decouple Renderer from winit::Display for external window embedding (raw-window-handle 0.6, optional guard, resize/render_with_extent) |
| B-024 | P1 | core | done | lane-s3-l1 @ 2026-12-19T22:37Z | - | Support empty scenes, dynamic mesh/texture mutations with stable IDs, deferred GPU retirement, and incremental CullBvh refits |
| B-025 | P1 | core | done | lane-s3-l1 @ 2026-12-19T23:04Z | - | Add editor overlay render pass (grid, wireframe/selection outline, gizmos) and CPU BVH ray-casting object picking |
| B-026 | P1 | core | done | lane-s3-l1 @ 2026-12-19T23:09Z | - | Add PBR material pipeline (tangent vertex layout, Albedo/Normal/Roughness/Metallic, Cook-Torrance + IBL) and alpha/transparency modes |
| B-027 | P2 | core | done | lane-s3-l1 @ 2026-12-19T23:20Z | - | Add hardware instancing support (instance transform buffer and batched cmd_draw_indexed) |
| B-028 | P2 | tests | done | lane-s3-l2 @ 2026-12-19T22:38Z | - | Add headless criterion benchmarks for OBJ/Q3D2/.bin.gz loading, CullBvh, SceneGraph, and image decode |
| B-031 | P2 | core | done | lane-s3-l1 @ 2026-12-19T23:22Z | - | Design and extract internal RendererBackend trait in preparation for native Apple Metal backend |
| B-032 | P2 | core | done | lane-s3-l1 @ 2026-12-19T22:33Z | - | Bump cmake_minimum_required in dependencies/CMakeLists.txt (and check build.rs) so --features sqlite builds on CMake 4+ |
| B-029 | P3 | tests | done | lane-s3-l2 @ 2026-12-19T22:31Z | - | Add integration tests for RGB vs RGBA texture decoding and optional --features sqlite BLOB fixture loading |
| B-030 | P3 | ffi | done | lane-s3-l3 @ 2026-12-19T22:31Z | - | Evaluate cbindgen to auto-generate quick3d.h from src/*.rs exports with CI drift check |

## Streams

- **core** (7 items: 7 done, 0 claimed, 0 open / 0 ready) — scope: `src/**`, `shaders/**`, `examples/**`, `build.rs`, `Cargo.toml`, `shaders.db`
- **ffi** (1 items: 1 done, 0 claimed, 0 open / 0 ready) — scope: `quick3d.i`, `ffi/**`
- **tests** (2 items: 2 done, 0 claimed, 0 open / 0 ready) — scope: `tests/**`

## Concurrent Wave Plan

- **Capacity:** 4 max lanes (0 active reservation(s), 0 dispatchable lane(s))

## Notes

Issue #23 (Apple Metal backend) sequenced after #19-#22 stabilize the Renderer API.
