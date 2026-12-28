# Sprint S19 — Issue #48: Headless Vulkan/WebGPU rendering backend with deterministic image capture, comparator, and parallel E2E testing

| Field | Value |
| :--- | :---- |
| Goal | Issue #48: Headless Vulkan/WebGPU rendering backend with deterministic image capture, comparator, and parallel E2E testing |
| Dates | unscheduled |
| Capacity | 2 concurrent lanes |
| Status | active |
| Updated | 2026-12-28T07:07Z |

## Progress

- **Items:** 5 total — 5 done (100%), 0 claimed, 0 open (0 ready, 0 blocked)

## Committed items

| ID | Priority | Stream | Status | Claimed by | Blockers | Item |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| B-173 | P0 | core | done | antigravity @ 2026-12-28T07:04Z | - | Add headless capture API, SettlePolicy, determinism controls, pure-Rust SHA-256/image comparator, and WebGPU headless trait wiring |
| B-174 | P0 | core | done | antigravity @ 2026-12-28T07:04Z | - | Implement surface-less Vulkan PresentationTarget::Headless with sRGB readback, fixed_dt, readiness_state, and validation capture |
| B-177 | P0 | core | done | antigravity @ 2026-12-28T07:07Z | - | Fix WebGPU directional shadow UV Y-flip bug caught by headless Vulkan-vs-WebGPU diff and add parity subcommand + E2E regression test |
| B-175 | P1 | core | done | antigravity @ 2026-12-28T07:05Z | - | Add examples/headless_capture.rs CLI (verify, bless, compare, and stdin scripted mode for /interactive-testing) |
| B-176 | P1 | tests | done | antigravity @ 2026-12-28T07:05Z | - | Add tests/common/headless.rs concurrency limiter and parallel Vulkan+WebGPU headless E2E + determinism tests |

## Streams

- **core** (4 items: 4 done, 0 claimed, 0 open / 0 ready) — scope: `src/**`, `shaders/**`, `examples/**`, `build.rs`, `Cargo.toml`, `shaders.db`
- **tests** (1 items: 1 done, 0 claimed, 0 open / 0 ready) — scope: `tests/**`

## Concurrent Wave Plan

- **Capacity:** 2 max lanes (1 active reservation(s), 0 dispatchable lane(s))

## Notes

Phase 1-4 on Windows; Metal headless deferred to macOS follow-on.
