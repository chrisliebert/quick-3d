# Sprint S5 — On-screen Metal drawable presentation and real draw pipeline (epic #23 next milestone), with interactive visual verification

| Field | Value |
| :--- | :---- |
| Goal | On-screen Metal drawable presentation and real draw pipeline (epic #23 next milestone), with interactive visual verification |
| Dates | 2026-12-19..2027-01-16 |
| Capacity | 4 concurrent lanes |
| Status | completed |
| Updated | 2026-12-20T05:36Z |

## Progress

- **Items:** 3 total — 3 done (100%), 0 claimed, 0 open (0 ready, 0 blocked)

## Committed items

| ID | Priority | Stream | Status | Claimed by | Blockers | Item |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| B-052 | P0 | core | done | core-worker @ 2026-12-20T05:14Z | - | Metal on-screen presentation: replace MetalSurface::render_frame empty-frame stub with real next-drawable acquisition, MTLRenderCommandEncoder draws using MetalCommandPipeline buffers, and drawable presentable() (src/backend/metal.rs, src/backend/metal_shaders.rs, src/renderer.rs wiring) |
| B-053 | P1 | core | done | core-worker @ 2026-12-20T05:30Z | - | Metal draw parity: wire shader uniform/vertex buffers into render_frame so the lit pass actually rasterizes scene meshes; verify culling (CullBvh) visible/culled counts in RenderStats HUD |
| B-055 | P1 | tests | done | tests-worker @ 2026-12-20T05:28Z | - | tests: Metal on-screen draw regression coverage (RenderStats visible/culled counts, uniform payload correctness) once B-052 lands |

## Streams

- **core** (2 items: 2 done, 0 claimed, 0 open / 0 ready) — scope: `src/**`, `shaders/**`, `examples/**`, `build.rs`, `Cargo.toml`, `shaders.db`
- **tests** (1 items: 1 done, 0 claimed, 0 open / 0 ready) — scope: `tests/**`

## Concurrent Wave Plan

- **Capacity:** 4 max lanes (0 active reservation(s), 0 dispatchable lane(s))

## Notes

All S5 rows done: B-052 on-screen presentation, B-053 draw parity + culling stats, B-055 regression tests. Interactive verification PASS: real Metal rasterization on screen at ~60 FPS (Visible 4/4, 2134 tris). Coordinator fixed two runtime bugs found only in GUI sessions: MSL libraries never compiled on window attach; inline setVertexBytes AGX abort beyond 4KiB cap. Remaining epic #23 work: shadow depth pass, skybox pass, MSAA>1 on Metal.
