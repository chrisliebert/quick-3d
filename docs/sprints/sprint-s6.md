# Sprint S6 — Metal on-screen visual correctness: depth attachment, texture sampling, draw ordering

| Field | Value |
| :--- | :---- |
| Goal | Metal on-screen visual correctness: depth attachment, texture sampling, draw ordering |
| Dates | 2026-12-19..2027-01-30 |
| Capacity | 4 concurrent lanes |
| Status | active |
| Updated | 2026-12-20T07:15Z |

## Progress

- **Items:** 4 total — 2 done (50%), 2 claimed, 0 open (0 ready, 0 blocked)

## Committed items

| ID | Priority | Stream | Status | Claimed by | Blockers | Item |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| B-057 | P0 | core | done | coordinator @ 2026-12-20T07:15Z | - | Metal depth attachment: build_drawable_render_pass_descriptor sets no depthAttachment — depth test/write are no-ops, meshes overlap arbitrarily (visual smear/z-fighting). Add cached depth texture per extent, enable depth attachment + StoreAction::DontCare, verify on screen. |
| B-058 | P1 | core | done | coordinator @ 2026-12-20T07:15Z | - | Metal texture sampling: lit fragment ignores UVs and renders flat diffuse; wire texture upload + sample in quick3d_lit_fragment so textured meshes (water, bar, umbrellas) render correctly |
| B-060 | P1 | tests | claimed | tests-worker @ 2026-12-20T07:15Z | - | Metal on-screen visual correctness sweep: depth attachment (B-057), texture sampling (B-058), winding/cull and draw-order verification against the Vulkan path on Apple Silicon |
| B-059 | P3 | docs | claimed | docs-worker @ 2026-12-20T07:15Z | - | placeholder |

## Streams

- **core** (2 items: 2 done, 0 claimed, 0 open / 0 ready) — scope: `src/**`, `shaders/**`, `examples/**`, `build.rs`, `Cargo.toml`, `shaders.db`
- **docs** (1 items: 0 done, 1 claimed, 0 open / 0 ready) — scope: `README.md`, `docs/**`
- **tests** (1 items: 0 done, 1 claimed, 0 open / 0 ready) — scope: `tests/**`

## Concurrent Wave Plan

- **Capacity:** 4 max lanes (2 active reservation(s), 0 dispatchable lane(s))

## Notes

- (none)
