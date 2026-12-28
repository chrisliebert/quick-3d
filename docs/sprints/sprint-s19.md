# Sprint S19 — Issue #48: Headless Vulkan/WebGPU rendering backend with deterministic image capture, comparator, and parallel E2E testing

| Field | Value |
| :--- | :---- |
| Goal | Issue #48: Headless Vulkan/WebGPU rendering backend with deterministic image capture, comparator, and parallel E2E testing |
| Dates | unscheduled |
| Capacity | 2 concurrent lanes |
| Status | active |
| Updated | 2026-12-28T19:04Z |

## Progress

- **Items:** 10 total — 10 done (100%), 0 claimed, 0 open (0 ready, 0 blocked)

## Committed items

| ID | Priority | Stream | Status | Claimed by | Blockers | Item |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| B-173 | P0 | core | done | antigravity @ 2026-12-28T07:04Z | - | Add headless capture API, SettlePolicy, determinism controls, pure-Rust SHA-256/image comparator, and WebGPU headless trait wiring |
| B-174 | P0 | core | done | antigravity @ 2026-12-28T07:04Z | - | Implement surface-less Vulkan PresentationTarget::Headless with sRGB readback, fixed_dt, readiness_state, and validation capture |
| B-177 | P0 | core | done | antigravity @ 2026-12-28T07:07Z | - | Fix WebGPU directional shadow UV Y-flip bug caught by headless Vulkan-vs-WebGPU diff and add parity subcommand + E2E regression test |
| B-175 | P1 | core | done | antigravity @ 2026-12-28T07:05Z | - | Add examples/headless_capture.rs CLI (verify, bless, compare, and stdin scripted mode for /interactive-testing) |
| B-176 | P1 | tests | done | antigravity @ 2026-12-28T07:05Z | - | Add tests/common/headless.rs concurrency limiter and parallel Vulkan+WebGPU headless E2E + determinism tests |
| B-178 | P1 | core | done | antigravity @ 2026-12-28T18:46Z | - | Add examples/common/gallery.rs feature catalog and examples/feature_gallery.rs headless gallery CLI (list/capture/verify/bless) |
| B-179 | P1 | tests | done | antigravity @ 2026-12-28T18:47Z | - | Add tests/feature_gallery_e2e.rs headless E2E regression suite with per-feature determinism, delta checks, and golden image comparison |
| B-180 | P1 | docs | done | antigravity @ 2026-12-28T18:48Z | - | Add docs/feature-gallery.md with golden thumbnails, simple Rust examples, CLI commands, and index links |
| B-181 | P1 | core | done | antigravity @ 2026-12-28T18:56Z | - | Upgrade feature gallery to coastal beach diorama (models/scene.obj, 640x360) and expand from 10 to 24 features including ray tracing, SSR, PCC probes, GI, decals, particles, area lights, local shadows, DoF, motion blur, LUT grading, FXAA, and multi-directional lights |
| B-182 | P1 | core | done | antigravity @ 2026-12-28T19:04Z | - | Dual-scene feature gallery: committed procedural test.bin.gz goldens (used by CI E2E suite) alongside beach diorama showcase goldens, shown side-by-side in docs/feature-gallery.md |

## Streams

- **core** (7 items: 7 done, 0 claimed, 0 open / 0 ready) — scope: `src/**`, `shaders/**`, `examples/**`, `build.rs`, `Cargo.toml`, `shaders.db`
- **docs** (1 items: 1 done, 0 claimed, 0 open / 0 ready) — scope: `README.md`, `docs/**`
- **tests** (2 items: 2 done, 0 claimed, 0 open / 0 ready) — scope: `tests/**`

## Concurrent Wave Plan

- **Capacity:** 2 max lanes (1 active reservation(s), 0 dispatchable lane(s))

## Notes

Phase 1-4 on Windows; Metal headless deferred to macOS follow-on.
