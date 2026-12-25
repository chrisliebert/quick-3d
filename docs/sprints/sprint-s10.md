# Sprint S10 — Heightfield terrain with sampling and CPU deformation

| Field | Value |
| :--- | :---- |
| Goal | Heightfield terrain with sampling and CPU deformation |
| Dates | unscheduled |
| Capacity | 1 concurrent lanes |
| Status | completed |
| Updated | 2026-12-25T04:10Z |

## Progress

- **Items:** 11 total — 11 done (100%), 0 claimed, 0 open (0 ready, 0 blocked)
| Status | planned |
| Updated | 2026-12-24T00:18Z |

## Progress

- **Items:** 10 total — 1 done (10%), 0 claimed, 9 open (7 ready, 2 blocked)

## Committed items

| ID | Priority | Stream | Status | Claimed by | Blockers | Item |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| B-065 | P1 | core | done | Copilot @ 2026-12-24T00:18Z | - | Add a CPU-backed Heightfield type with validated dimensions, spacing, and row-major samples; generate an indexed terrain mesh and provide height, normal, and ray queries that match the rendered cell triangulation. |
| B-066 | P1 | core | done | copilot-s10-core @ 2026-12-24T03:00Z | - | Add CPU brush-based heightfield deformation; update affected samples, mesh positions and normals, and terrain bounds, then integrate the changed mesh through Renderer::update_mesh. Keep physics and partial GPU buffer uploads out of scope. |
| B-067 | P1 | tests | done | copilot-sqlite-ci @ 2026-12-25T02:32Z | - | Add focused tests for heightfield validation, mesh topology, height/normal/ray query agreement with rendered triangles, brush falloff, and updated bounds after deformation. |
| B-070 | P1 | tests | done | copilot-sqlite-ci @ 2026-12-25T02:31Z | - | Add --features sqlite CI coverage for SQLite scene/shader/BLOB round-trips, missing database handling, corrupt rows, and CMake/build.rs compatibility. |
| B-071 | P1 | tests | done | copilot-asset-tests @ 2026-12-25T02:19Z | - | Add negative and malformed-fixture coverage across every optional model/image format feature, including unsupported extensions, corrupt headers, truncated data, and feature-disabled behavior. |
| B-076 | P1 | tests | done | copilot-asset-tests @ 2026-12-25T02:23Z | - | Harden Scene exporter tests for STL, PLY, and 3MF: empty scene, zero-triangle mesh, unindexed mesh export, non-finite transforms, writer failure propagation, byte-for-byte determinism, degenerate triangles, and OBJ->export->reimport geometry chains. |
| B-068 | P2 | docs | done | copilot-heightfield-docs @ 2026-12-25T02:45Z | - | Document the Heightfield API, coordinate and sample conventions, query behavior, brush deformation, bounds updates, and performance limits; note that physics, image-file decoding, and partial GPU uploads are deferred. |
| B-072 | P2 | tests | done | copilot-sqlite-ci @ 2026-12-25T02:36Z | - | Add headless gamepad FFI tests for enum bounds, init/shutdown/update lifecycle, disconnected-device return values, trigger/stick normalization, button edge states, and rumble argument forwarding. |
| B-073 | P2 | tests | done | copilot-sqlite-ci @ 2026-12-25T02:40Z | - | Strengthen camera/input ABI tests across aspect changes, look-at singular/parallel directions, pitch/yaw extremes, mouse left/right press/release edge cases, invalid handles, and cross-thread event handling. |
| B-074 | P2 | tests | done | copilot-ffi-wasm-tests @ 2026-12-25T04:09Z | - | Add wasm32 browser smoke tests for the no-default-features library and wasm_triangle example: bindgen output, WebGL2 context/canvas lifecycle, panic-hook setup, and resize/render entry points. |
| B-075 | P2 | tests | done | copilot-ffi-wasm-tests @ 2026-12-25T04:09Z | - | Add cross-language FFI ABI smoke tests for C, Python, Java, and Lua wrappers covering return/error signatures, stale/double-free handles, and key enums against quick3d.h/genbind output. |

## Streams

- **core** (2 items: 2 done, 0 claimed, 0 open / 0 ready) — scope: `src/**`, `shaders/**`, `examples/**`, `build.rs`, `Cargo.toml`, `shaders.db`
- **docs** (1 items: 1 done, 0 claimed, 0 open / 0 ready) — scope: `README.md`, `docs/**`
- **tests** (8 items: 8 done, 0 claimed, 0 open / 0 ready) — scope: `tests/**`

## Concurrent Wave Plan

- **Capacity:** 1 max lanes (0 active reservation(s), 0 dispatchable lane(s))
| B-066 | P1 | core | open | - | ready | Add CPU brush-based heightfield deformation; update affected samples, mesh positions and normals, and terrain bounds, then integrate the changed mesh through Renderer::update_mesh. Keep physics and partial GPU buffer uploads out of scope. |
| B-067 | P1 | tests | open | - | depends on B-066 (open) | Add focused tests for heightfield validation, mesh topology, height/normal/ray query agreement with rendered triangles, brush falloff, and updated bounds after deformation. |
| B-070 | P1 | tests | open | - | ready | Add --features sqlite CI coverage for SQLite scene/shader/BLOB round-trips, missing database handling, corrupt rows, and CMake/build.rs compatibility. |
| B-071 | P1 | tests | open | - | ready | Add negative and malformed-fixture coverage across every optional model/image format feature, including unsupported extensions, corrupt headers, truncated data, and feature-disabled behavior. |
| B-068 | P2 | docs | open | - | depends on B-066 (open) | Document the Heightfield API, coordinate and sample conventions, query behavior, brush deformation, bounds updates, and performance limits; note that physics, image-file decoding, and partial GPU uploads are deferred. |
| B-072 | P2 | tests | open | - | ready | Add headless gamepad FFI tests for enum bounds, init/shutdown/update lifecycle, disconnected-device return values, trigger/stick normalization, button edge states, and rumble argument forwarding. |
| B-073 | P2 | tests | open | - | ready | Strengthen camera/input ABI tests across aspect changes, look-at singular/parallel directions, pitch/yaw extremes, mouse left/right press/release edge cases, invalid handles, and cross-thread event handling. |
| B-074 | P2 | tests | open | - | ready | Add wasm32 browser smoke tests for the no-default-features library and wasm_triangle example: bindgen output, WebGL2 context/canvas lifecycle, panic-hook setup, and resize/render entry points. |
| B-075 | P2 | tests | open | - | ready | Add cross-language FFI ABI smoke tests for C, Python, Java, and Lua wrappers covering return/error signatures, stale/double-free handles, and key enums against quick3d.h/genbind output. |

## Streams

- **core** (2 items: 1 done, 0 claimed, 1 open / 1 ready) — scope: `src/**`, `shaders/**`, `examples/**`, `build.rs`, `Cargo.toml`, `shaders.db`
- **docs** (1 items: 0 done, 0 claimed, 1 open / 0 ready) — scope: `README.md`, `docs/**`
- **tests** (7 items: 0 done, 0 claimed, 7 open / 6 ready) — scope: `tests/**`

## Concurrent Wave Plan

- **Capacity:** 1 max lanes (3 active reservation(s), 0 dispatchable lane(s))
- **Blocked:** B-067 (tests) — depends on B-066 (open)
- **Blocked:** B-068 (docs) — depends on B-066 (open)

## Notes

CPU height samples are authoritative; support generated grid mesh, terrain height/normal/ray queries, and brush edits. Defer physics and optimized GPU partial uploads; image-file import can follow separately.
