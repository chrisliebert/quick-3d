# Sprint S13 — Post-refactor critical review remediations: Vulkan teardown leak, FFI panic safety, vulkan/mod.rs decomposition, Metal/WASM verification, legacy SPV cleanup, clippy warnings, and docs path sync

| Field | Value |
| :--- | :---- |
| Goal | Post-refactor critical review remediations: Vulkan teardown leak, FFI panic safety, vulkan/mod.rs decomposition, Metal/WASM verification, legacy SPV cleanup, clippy warnings, and docs path sync |
| Dates | 2026-12-27..2027-01-17 |
| Capacity | 4 concurrent lanes |
| Status | planned |
| Updated | 2026-12-27T07:49Z |

## Progress

- **Items:** 12 total — 0 done (0%), 0 claimed, 12 open (12 ready, 0 blocked)

## Committed items

| ID | Priority | Stream | Status | Claimed by | Blockers | Item |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| B-103 | P0 | core | open | - | ready | Call destroy_local_shadow_resources() inside Drop for VulkanState to fix the 22 leaked objects reported by VUID-vkDestroyDevice-device-05137 on shutdown; verify 0 teardown VUIDs with rtx_compare under VK_LAYER_KHRONOS_validation. |
| B-104 | P1 | core | open | - | ready | Eliminate panic/expect unwinding across extern C FFI boundaries in src/ffi/renderer.rs (create_renderer_from_db_loader, renderer_from_scene_file, render) and src/lib.rs (obj2*, create_display, create_hidden_display) using catch_unwind and error-returning fallbacks (0/false). |
| B-105 | P1 | core | open | - | ready | Compile-verify split src/backend/metal/{mod,pipeline,shaders}.rs on macOS CI and document/close remaining Metal backend parity gaps (OIT, bloom/SSAO, reflection probes, local-light shadows, GPU skinning shaders). |
| B-106 | P1 | build | open | - | ready | Untrack the 8 legacy shaders/*.spv files from Git (git rm --cached) and verify Linux/macOS/Windows CI builds all shaders strictly from GLSL via build.rs into OUT_DIR/shaders/*.spv. |
| B-107 | P2 | core | open | - | ready | Further decompose src/backend/vulkan/mod.rs (9,854 lines, 216 unsafe hits) into swapchain, pipelines, shadows, textures, draw, and tests submodules, and remove duplicate cube_face_dir_up/spot_up_for_direction helpers (lines 2874/2886 vs renderer/types.rs:476/489). |
| B-108 | P2 | core | open | - | ready | Move Vulkan-only structs (GpuMeshBuffer, GpuInstanceBuffer, Retired*, VulkanMaterial, VulkanTexture, VulkanCubemap) out of src/renderer/types.rs into src/backend/vulkan/resources.rs and break the DecodedRgba upward cycle from backend::vulkan back into renderer::types. |
| B-109 | P2 | core | open | - | ready | Resolve the 26 cargo clippy --lib warnings and the unused variable other_thread warning in src/ffi/handles.rs:184 so default builds and tests stay warning-free. |
| B-110 | P2 | core | open | - | ready | Audit the 24 non-test unwrap()/expect() call sites in src/backend/vulkan/mod.rs and propagate RendererError instead of panicking on recoverable Vulkan/device/image failures. |
| B-111 | P2 | ffi | open | - | ready | Expose or explicitly document S12 runtime APIs missing from the C ABI (bloom/SSAO/OIT toggles, shader_permutation_cache_stats, GPU skinning APIs), keeping quick3d.h (genbind) and Python/Java wrappers synchronized. |
| B-112 | P2 | docs | open | - | ready | Update the 61 stale flat src/*.rs path references in README.md and docs/*.md to the new src/{assets,backend/{vulkan,metal},ffi,platform,renderer,scene}/ folder layout. |
| B-113 | P3 | core | open | - | ready | Move remaining top-level C ABI exports (obj2*, create_display, create_hidden_display, free_display, thread_*, window_*) out of src/lib.rs into src/ffi/ and regenerate quick3d.h via genbind. |
| B-114 | P3 | tests | open | - | ready | Add regression coverage for FFI invalid/null-handle non-panicking behavior, Vulkan local-shadow teardown (0 VUIDs), and wasm32 --no-default-features build gate in CI. |

## Streams

- **build** (1 items: 0 done, 0 claimed, 1 open / 1 ready) — scope: `.github/**`, `wercker.yml`
- **core** (8 items: 0 done, 0 claimed, 8 open / 8 ready) — scope: `src/**`, `shaders/**`, `examples/**`, `build.rs`, `Cargo.toml`, `shaders.db`
- **docs** (1 items: 0 done, 0 claimed, 1 open / 1 ready) — scope: `README.md`, `docs/**`
- **ffi** (1 items: 0 done, 0 claimed, 1 open / 1 ready) — scope: `quick3d.i`, `ffi/**`
- **tests** (1 items: 0 done, 0 claimed, 1 open / 1 ready) — scope: `tests/**`

## Concurrent Wave Plan

- **Capacity:** 4 max lanes (0 active reservation(s), 4 dispatchable lane(s))
- **L1 (core)**: B-103, B-104, B-105, B-107, B-108, B-109, B-110, B-113 — scope: `src/**, shaders/**, examples/**, build.rs, Cargo.toml, shaders.db`
- **L2 (build)**: B-106 — scope: `.github/**, wercker.yml`
- **L3 (ffi)**: B-111 — scope: `quick3d.i, ffi/**`
- **L4 (docs)**: B-112 — scope: `README.md, docs/**`

## Notes

- (none)
