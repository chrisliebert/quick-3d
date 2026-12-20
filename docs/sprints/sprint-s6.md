# Sprint S6 — Metal on-screen visual correctness: depth attachment, texture sampling, draw ordering

| Field | Value |
| :--- | :---- |
| Goal | Metal on-screen visual correctness: depth attachment, texture sampling, draw ordering |
| Dates | 2026-12-19..2027-01-30 |
| Capacity | 4 concurrent lanes |
| Status | active |
| Updated | 2026-12-20T06:12Z |

## Progress

- **Items:** 4 total — 0 done (0%), 0 claimed, 4 open (1 ready, 3 blocked)

## Committed items

| ID | Priority | Stream | Status | Claimed by | Blockers | Item |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| B-057 | P0 | core | open | - | ready | Metal depth attachment: build_drawable_render_pass_descriptor sets no depthAttachment — depth test/write are no-ops, meshes overlap arbitrarily (visual smear/z-fighting). Add cached depth texture per extent, enable depth attachment + StoreAction::DontCare, verify on screen. |
| B-058 | P1 | core | open | - | depends on B-056 (open) | Metal texture sampling: lit fragment ignores UVs and renders flat diffuse; wire texture upload + sample in quick3d_lit_fragment so textured meshes (water, bar, umbrellas) render correctly |
| B-060 | P1 | tests | open | - | depends on B-057 (open), B-058 (open) | Metal on-screen visual correctness sweep: depth attachment (B-057), texture sampling (B-058), winding/cull and draw-order verification against the Vulkan path on Apple Silicon |
| B-059 | P3 | docs | open | - | depends on B-057 (open) | placeholder |

## Streams

- **core** (2 items: 0 done, 0 claimed, 2 open / 1 ready) — scope: `src/**`, `shaders/**`, `examples/**`, `build.rs`, `Cargo.toml`, `shaders.db`
- **docs** (1 items: 0 done, 0 claimed, 1 open / 0 ready) — scope: `README.md`, `docs/**`
- **tests** (1 items: 0 done, 0 claimed, 1 open / 0 ready) — scope: `tests/**`

## Concurrent Wave Plan

- **Capacity:** 4 max lanes (1 active reservation(s), 0 dispatchable lane(s))
- **Blocked:** B-058 (core) — depends on B-056 (open)
- **Blocked:** B-060 (tests) — depends on B-057 (open), B-058 (open)
- **Blocked:** B-059 (docs) — depends on B-057 (open)

## Notes

- (none)
