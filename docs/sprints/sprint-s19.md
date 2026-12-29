# Sprint S19 — Issue #48: Headless Vulkan/WebGPU rendering backend with deterministic image capture, comparator, and parallel E2E testing

| Field | Value |
| :--- | :---- |
| Goal | Issue #48: Headless Vulkan/WebGPU rendering backend with deterministic image capture, comparator, and parallel E2E testing |
| Dates | unscheduled |
| Capacity | 2 concurrent lanes |
| Status | completed |
| Updated | 2026-12-29T00:25Z |

## Progress

- **Items:** 21 total — 21 done (100%), 0 claimed, 0 open (0 ready, 0 blocked)

## Committed items

| ID | Priority | Stream | Status | Claimed by | Blockers | Item |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| B-173 | P0 | core | done | antigravity @ 2026-12-28T07:04Z | - | Add headless capture API, SettlePolicy, determinism controls, pure-Rust SHA-256/image comparator, and WebGPU headless trait wiring |
| B-174 | P0 | core | done | antigravity @ 2026-12-28T07:04Z | - | Implement surface-less Vulkan PresentationTarget::Headless with sRGB readback, fixed_dt, readiness_state, and validation capture |
| B-177 | P0 | core | done | antigravity @ 2026-12-28T07:07Z | - | Fix WebGPU directional shadow UV Y-flip bug caught by headless Vulkan-vs-WebGPU diff and add parity subcommand + E2E regression test |
| B-183 | P0 | core | done | antigravity @ 2026-12-28T19:12Z | - | GH #53: Fix inverted vulkan_clip_matrix() multiplication order in local point/spot shadow matrices |
| B-190 | P0 | tests | done | antigravity @ 2026-12-28T21:38Z | - | PR #57 CI: Use cross-driver tolerant profile (ssim>=0.995, rmse<=2.0, bad_ratio<=0.01, max_diff<=128) in feature_gallery_e2e so Mesa Lavapipe matches RTX 3090 Ti goldens without false single-pixel silhouette failures |
| B-175 | P1 | core | done | antigravity @ 2026-12-28T07:05Z | - | Add examples/headless_capture.rs CLI (verify, bless, compare, and stdin scripted mode for /interactive-testing) |
| B-176 | P1 | tests | done | antigravity @ 2026-12-28T07:05Z | - | Add tests/common/headless.rs concurrency limiter and parallel Vulkan+WebGPU headless E2E + determinism tests |
| B-178 | P1 | core | done | antigravity @ 2026-12-28T18:46Z | - | Add examples/common/gallery.rs feature catalog and examples/feature_gallery.rs headless gallery CLI (list/capture/verify/bless) |
| B-179 | P1 | tests | done | antigravity @ 2026-12-28T18:47Z | - | Add tests/feature_gallery_e2e.rs headless E2E regression suite with per-feature determinism, delta checks, and golden image comparison |
| B-180 | P1 | docs | done | antigravity @ 2026-12-28T18:48Z | - | Add docs/feature-gallery.md with golden thumbnails, simple Rust examples, CLI commands, and index links |
| B-181 | P1 | core | done | antigravity @ 2026-12-28T18:56Z | - | Upgrade feature gallery to coastal beach diorama (models/scene.obj, 640x360) and expand from 10 to 24 features including ray tracing, SSR, PCC probes, GI, decals, particles, area lights, local shadows, DoF, motion blur, LUT grading, FXAA, and multi-directional lights |
| B-182 | P1 | core | done | antigravity @ 2026-12-28T19:04Z | - | Dual-scene feature gallery: committed procedural test.bin.gz goldens (used by CI E2E suite) alongside beach diorama showcase goldens, shown side-by-side in docs/feature-gallery.md |
| B-184 | P1 | core | done | antigravity @ 2026-12-28T19:18Z | - | GH #54: Fix orthographic camera frustum sizing in fit_cascade_shadow_matrix and fit_directional_shadow_matrix |
| B-185 | P1 | core | done | antigravity @ 2026-12-28T19:19Z | - | GH #55: Use CullModeFlags::NONE in raster shadow pipeline to match RT double-sided occlusion on thin geometry |
| B-186 | P1 | core | done | antigravity @ 2026-12-28T19:20Z | - | GH #52: Add negative depth bias on depth-tested overlay line pipeline to eliminate selection wireframe z-fighting |
| B-188 | P1 | core | done | antigravity @ 2026-12-28T20:43Z | - | GH #48 Phase 4: Add --mode headless and --backend flags to interactive_visual_test.py reusing examples/headless_capture.rs script and analyze_captures.py |
| B-189 | P1 | build | done | antigravity @ 2026-12-28T20:43Z | - | GH #48 Phase 6: Add Linux headless software-rasterizer CI job (Lavapipe + WebGPU) in .github/workflows/ci.yml and update docs/backends.md + SKILL.md |
| B-191 | P1 | core | done | antigravity @ 2026-12-28T21:41Z | - | Make GPU particle simulation/draw order 100% deterministic (FIFO spawn cursor + direct slot draw, zero atomic races) so gallery_particles passes Q3D_GALLERY_EXACT=1 |
| B-187 | P2 | core | done | antigravity @ 2026-12-28T19:23Z | - | GH #56: Fix inverted DirectionalLight directions, procedural fog scale, and beach area_lights exposure in feature gallery |
| B-192 | P2 | core | done | antigravity @ 2026-12-28T21:42Z | - | Add overlapping translucent glass panes to gallery OIT preset with real delta guard over baseline |
| B-193 | P2 | core | done | antigravity @ 2026-12-28T21:43Z | - | Migrate examples/rtx_compare.rs Shot command off blind 2s wall-clock sleep to readiness-driven deterministic settle frames |

## Streams

- **build** (1 items: 1 done, 0 claimed, 0 open / 0 ready) — scope: `.github/**`, `wercker.yml`
- **core** (16 items: 16 done, 0 claimed, 0 open / 0 ready) — scope: `src/**`, `shaders/**`, `examples/**`, `build.rs`, `Cargo.toml`, `shaders.db`
- **docs** (1 items: 1 done, 0 claimed, 0 open / 0 ready) — scope: `README.md`, `docs/**`
- **tests** (3 items: 3 done, 0 claimed, 0 open / 0 ready) — scope: `tests/**`

## Concurrent Wave Plan

- **Capacity:** 2 max lanes (0 active reservation(s), 0 dispatchable lane(s))

## Notes

Phase 1-4 on Windows; Metal headless deferred to macOS follow-on.
