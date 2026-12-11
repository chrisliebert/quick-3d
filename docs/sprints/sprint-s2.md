# Sprint S2 — Java FFI bindings, image loader polish, and Android example

| Field | Value |
| :--- | :---- |
| Goal | Java FFI bindings, image loader polish, and Android example |
| Dates | 2026-12-25..2027-01-08 |
| Capacity | 3 concurrent lanes |
| Status | planned |
| Updated | 2026-12-11T08:02Z |

## Progress

- **Items:** 4 total — 1 done (25%), 0 claimed, 3 open (2 ready, 1 blocked)

## Committed items

| ID | Priority | Stream | Status | Claimed by | Blockers | Item |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| B-009 | P2 | core | done | antigravity @ 2026-12-10T08:31Z | - | Use uniform buffer objects for camera/matrices on supported hardware |
| B-010 | P2 | ffi | open | - | depends on B-004 (open) | Refresh Java wrapper example (build.gradle, Example.java) to the modernized API |
| B-011 | P3 | docs | open | - | ready | Add an Android example (nice-to-have per README) |
| B-012 | P3 | core | open | - | ready | Detect image format from file extension in dbloader instead of hard-coding |

## Streams

- **core** (2 items: 1 done, 0 claimed, 1 open / 1 ready) — scope: `src/**`, `shaders/**`, `examples/**`, `build.rs`, `Cargo.toml`, `shaders.db`
- **docs** (1 items: 0 done, 0 claimed, 1 open / 1 ready) — scope: `README.md`, `docs/**`
- **ffi** (1 items: 0 done, 0 claimed, 1 open / 0 ready) — scope: `quick3d.i`, `ffi/**`

## Concurrent Wave Plan

- **Capacity:** 3 max lanes (0 active reservation(s), 2 dispatchable lane(s))
- **L1 (docs)**: B-011 — scope: `README.md, docs/**`
- **L2 (core)**: B-012 — scope: `src/**, shaders/**, examples/**, build.rs, Cargo.toml, shaders.db`
- **Blocked:** B-010 (ffi) — depends on B-004 (open)

## Notes

Follow-on sprint: Java bindings (B-010, depends on B-004), dbloader image format detection (B-012), and Android example docs (B-011).
