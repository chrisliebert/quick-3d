# Sprint S14 — Post-S13 critical review remediations: fix broken all-formats/bench builds, OIT descriptor & HDR/RT shader parity, Cargo.toml include, SPV untracking + gitignore, CI blind spots, FFI wrapper/test drift, safety/decompression limits, clippy/doc warnings, and shared camera controller

| Field | Value |
| :--- | :---- |
| Goal | Post-S13 critical review remediations: fix broken all-formats/bench builds, OIT descriptor & HDR/RT shader parity, Cargo.toml include, SPV untracking + gitignore, CI blind spots, FFI wrapper/test drift, safety/decompression limits, clippy/doc warnings, and shared camera controller |
| Dates | 2026-12-27..2027-01-24 |
| Capacity | 4 concurrent lanes |
| Status | completed |
| Updated | 2026-12-27T23:46Z |

## Progress

- **Items:** 13 total — 13 done (100%), 0 claimed, 0 open (0 ready, 0 blocked)

## Committed items

| ID | Priority | Stream | Status | Claimed by | Blockers | Item |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| B-116 | P0 | tests | done | tests-worker-s14-L1 @ 2026-12-27T23:37Z | - | Fix broken compilation in benches/core_bench.rs (missing Mesh::lods + wrong arg count at line 124), tests/asset_export.rs (lines 11, 232), and tests/asset_roundtrip.rs (lines 173, 245) caused by Mesh::lods addition; verify cargo check --all-targets --features all-formats and cargo test --features all-formats. |
| B-117 | P1 | core | done | core-worker-s14-L2 @ 2026-12-27T23:40Z | - | Fix OIT pipeline bugs: change TileLightLists in shaders/vulkan_oit.frag from set=1,binding=4 to set=2,binding=0 to match lit_pipeline_layout, bind forward_plus (set=2) and skinning (set=3) descriptor sets in the OIT draw loop, verify OIT depth attachment matches TYPE_1 samples under MSAA, and validate live with a transparent-mesh scene under VK_LAYER_KHRONOS_validation. |
| B-118 | P1 | core | done | core-worker-s14-L2 @ 2026-12-27T23:41Z | - | Move ACES tonemapping from shaders/vulkan.frag to the end of shaders/post_composite.comp so bloom and OIT composite strictly in linear HDR space (fixing post-tonemap bloom clipping and linear-over-tonemapped OIT blending); add matching localLights, acesTonemap, parallaxOcclusionMap, reflectionProbe, and full FrameUniforms struct parity to shaders/vulkan_rt.frag. |
| B-119 | P1 | core | done | core-worker-s14-L2 @ 2026-12-27T23:41Z | - | Update Cargo.toml [package] include list from deleted flat src/*.rs paths to the new modular src/{assets,backend/{vulkan,metal},ffi,platform,renderer,scene}/** layout, add build.rs and shaders/*.comp, drop shaders/*.spv, and verify with cargo package --list --allow-dirty. |
| B-120 | P1 | build | done | build-worker-s14-L3 @ 2026-12-27T23:36Z | - | Untrack all 8 legacy shaders/*.spv files (re-committed in history), add shaders/*.spv to .gitignore (coordinate or update .gitignore), add build.rs + shaders/** to wasm.yml paths filters, and add CI jobs/steps for cargo test --features all-formats, cargo check --benches, cargo clippy --all-targets, and cargo doc --no-deps. |
| B-121 | P1 | ffi | done | ffi-worker-s14-L4 @ 2026-12-27T23:39Z | - | Update drifted cross-language FFI bindings and tests for the 111-export quick3d.h: update ffi/Python/test.py EXPECTED_EXPORTS (frozen at 78), update ffi/DotNet/Quick3D/NativeMethods.cs + Quick3D.Tests/Program.cs:78 assertion (78 -> 111), and add missing S12/S13 wrappers in ffi/Java. |
| B-122 | P2 | core | done | core-worker-s14-L2 @ 2026-12-27T23:42Z | - | Bound ZlibDecoder decompression in Scene::from_compressed_binary_file with Read::take(MAX_DECOMPRESSED_BYTES) to prevent zip-bomb memory exhaustion, and audit other decompressors/format parsers (Q3D2/Q3D3, KTX2, OBJ/MTL) for equivalent allocation caps with a unit test. |
| B-123 | P2 | core | done | core-worker-s14-L2 @ 2026-12-27T23:42Z | - | Replace non-test unwrap()/expect() calls in src/renderer/raytracing.rs (9 hits), src/backend/metal/pipeline.rs (19 hits), src/platform/input.rs (4 lock expects), and src/scene/mod.rs (8 slice try_into unwraps) with structured error propagation or safe helpers. |
| B-124 | P2 | core | done | core-worker-s14-L2 @ 2026-12-27T23:43Z | - | Restore true MAX_FRAMES_IN_FLIGHT=2 overlap by double-buffering shared Vulkan render/post targets (or cleanly document and simplify to single-frame-in-flight with measured frame-time comparison) instead of waiting on all in_flight_fences every frame. |
| B-125 | P2 | core | done | core-worker-s14-L2 @ 2026-12-27T23:44Z | - | Continue modularizing remaining large files: split src/assets/formats.rs into src/assets/gltf/ (hierarchy, animation, skinning) + per-format modules, and split src/backend/vulkan/mod.rs (5,801 lines) init/draw/descriptor setup into focused submodules. |
| B-126 | P2 | core | done | core-worker-s14-L2 @ 2026-12-27T23:45Z | - | Fix the 2 cargo doc --no-deps warnings (unresolved GltfModel link in src/assets/formats.rs:9, private compute_normal_matrix_cols link in src/renderer/types.rs:522) and the 10 clippy warnings across examples/rtx_compare.rs, src/backend/vulkan/tests.rs, src/backend/mod.rs, src/scene/lod.rs, tests/texture_loading.rs, and tests/s12_features.rs. |
| B-127 | P2 | core | done | core-worker-s14-L2 @ 2026-12-27T23:46Z | - | Extract duplicated fly-camera movement/aim/damping loop (~120 identical lines across examples/basic.rs and examples/rtx_compare.rs) into a shared helper (e.g. examples/common/mod.rs or FlyCameraController in platform::camera). |
| B-128 | P3 | docs | done | docs-worker-s14-L5 @ 2026-12-27T23:37Z | - | Document post-S13 architecture/module tree in README.md and docs/rendering-features.md (including build.rs shader compilation and B-115 C ABI updates); note Sprint S10 (11/11) and archive older done rows if backlog grows large. |

## Streams

- **build** (1 items: 1 done, 0 claimed, 0 open / 0 ready) — scope: `.github/**`, `wercker.yml`
- **core** (9 items: 9 done, 0 claimed, 0 open / 0 ready) — scope: `src/**`, `shaders/**`, `examples/**`, `build.rs`, `Cargo.toml`, `shaders.db`
- **docs** (1 items: 1 done, 0 claimed, 0 open / 0 ready) — scope: `README.md`, `docs/**`
- **ffi** (1 items: 1 done, 0 claimed, 0 open / 0 ready) — scope: `quick3d.i`, `ffi/**`
- **tests** (1 items: 1 done, 0 claimed, 0 open / 0 ready) — scope: `tests/**`

## Concurrent Wave Plan

- **Capacity:** 4 max lanes (0 active reservation(s), 0 dispatchable lane(s))

## Notes

All 13/13 Sprint S14 rows completed and verified (0 open, 0 claimed, 0 blocked).
