# Sprint S2 — Java FFI bindings, image loader polish, and Android example

| Field | Value |
| :--- | :---- |
| Goal | Java FFI bindings, image loader polish, and Android example |
| Dates | 2026-12-25..2027-01-08 |
| Capacity | 3 concurrent lanes |
| Status | completed |
| Updated | 2026-12-12T01:16Z |

## Progress

- **Items:** 5 total — 5 done (100%), 0 claimed, 0 open (0 ready, 0 blocked)

## Committed items

| ID | Priority | Stream | Status | Claimed by | Blockers | Item |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| B-009 | P2 | core | done | antigravity @ 2026-12-10T08:31Z | - | Use uniform buffer objects for camera/matrices on supported hardware |
| B-010 | P2 | ffi | done | lane-s2-l1 @ 2026-12-12T01:14Z | - | Refresh Java wrapper example (build.gradle, Example.java) to the modernized API |
| B-022 | P2 | core | done | lane-s2-l2 @ 2026-12-12T01:12Z | - | Expose missing C FFI exports in src/lib.rs (extern C on obj2*, free_console_buffer, create_renderer_from_obj, and Camera/Renderer helpers) |
| B-011 | P3 | docs | done | lane-s2-l3 @ 2026-12-12T01:14Z | - | Add an Android example (nice-to-have per README) |
| B-012 | P3 | core | done | lane-s2-l2 @ 2026-12-12T01:14Z | - | Detect image format from file extension in dbloader instead of hard-coding |

## Streams

- **core** (3 items: 3 done, 0 claimed, 0 open / 0 ready) — scope: `src/**`, `shaders/**`, `examples/**`, `build.rs`, `Cargo.toml`, `shaders.db`
- **docs** (1 items: 1 done, 0 claimed, 0 open / 0 ready) — scope: `README.md`, `docs/**`
- **ffi** (1 items: 1 done, 0 claimed, 0 open / 0 ready) — scope: `quick3d.i`, `ffi/**`

## Concurrent Wave Plan

- **Capacity:** 3 max lanes (0 active reservation(s), 0 dispatchable lane(s))

## Notes

Follow-on sprint: Java bindings (B-010, depends on B-004), dbloader image format detection (B-012), and Android example docs (B-011).
