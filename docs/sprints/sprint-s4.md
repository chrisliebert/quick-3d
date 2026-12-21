# Sprint S4 — Metal backend epic, scene graph, PBR lighting, and WASM export

| Field | Value |
| :--- | :---- |
| Goal | Metal backend epic, scene graph, PBR lighting, and WASM export |
| Dates | 2026-12-19..2027-01-02 |
| Capacity | 5 concurrent lanes |
| Status | completed |
| Updated | 2026-12-20T07:14Z |

## Progress

- **Items:** 19 total — 19 done (100%), 0 claimed, 0 open (0 ready, 0 blocked)

## Committed items

| ID | Priority | Stream | Status | Claimed by | Blockers | Item |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| B-033 | P0 | core | done | core-worker @ 2026-12-20T01:17Z | - | Renderer backend abstraction: decouple Renderer public API (Scene, Camera, Shader, RenderStats, SceneGraph, CullBvh) from VulkanState behind an internal RendererBackend trait (issue #23) |
| B-034 | P0 | core | done | core-worker @ 2026-12-20T03:10Z | - | Metal window & surface integration: winit CAMetalLayer (Display) standalone + external embedding via MetalCanvasHandle NSView/CAMetalLayer/MTLDevice (issue #23) |
| B-035 | P0 | core | done | core-worker @ 2026-12-20T02:51Z | - | Metal resource & command pipeline: MTLDevice, command queue, CAMetalDrawable presentation, MSAA+depth render passes, vertex/index/uniform buffers, texture & cubemap uploads (issue #23) |
| B-036 | P1 | core | done | core-worker @ 2026-12-20T02:55Z | - | Metal shader pipeline: MSL (or naga/spirv-cross SPIR-V->MSL) for lit/PBR pass, directional shadow depth, procedural/cubemap skybox, editor overlays (issue #23) |
| B-037 | P1 | build | done | build-worker @ 2026-12-20T03:52Z | - | Metal parity & CI verification: RenderStats, CullBvh culling, shadows, skybox, MSAA, resize handling verified on Apple Silicon; CI macOS Metal job (issue #23) |
| B-038 | P1 | core | done | core-worker @ 2026-12-20T02:09Z | - | Scene graph: hierarchical node transforms, parent-child culling propagation, per-frame dirty flags (sprint goal: scene graph) |
| B-046 | P1 | core | done | core-worker @ 2026-12-20T01:45Z | - | Bug: SceneGraph::add_child sets child.world_transform_dirty=false without composing parent world matrix, so world_transform stays IDENTITY for any child attached under a non-identity parent (from_scene world bounds, sync_mesh_matrix, and ray picking all return wrong centers). Fix: remove the flag clear in add_child (or compose parent_world * local_matrix there). Repro: tests/metal_parity.rs tests world_transform_composition_and_propagation, from_scene_populates_nodes_and_bounds_from_mesh_transforms, sync_mesh_matrix_updates_world_sphere_incrementally, pick_scene_ray_hits_nearest_mesh_and_transforms_normals (marked #[ignore] by lane L4) |
| B-047 | P1 | tests | done | tests-worker @ 2026-12-20T02:24Z | - | tests: un-ignore and correct metal_parity.rs expectations after B-046 scene-graph fix |
| B-048 | P1 | docs | done | copilot-session @ 2026-12-20T03:53Z | - | Document how to obtain the gitignored beach demo data (models/scene.obj, scene.mtl, textures/) for fresh clones: sdlgl3-wavefront repo no longer ships the assets, so README must point at the CGTrader purchase/original source instead of ../sdlgl3-wavefront |
| B-050 | P1 | docs | done | copilot-session @ 2026-12-20T03:59Z | - | README beach-data retrieval docs done and verified; B-048 should be closed done (was accidentally released back to open) |
| B-054 | P1 | docs | done | coordinator @ 2026-12-20T05:36Z | - | Document in README that the gitignored beach demo data may be re-acquired by asking a coding agent to download the CGTrader model and export/place the OBJ/MTL+textures (this is how the assets were originally obtained on 2026-12-10); record where it came from each time |
| B-056 | P1 | docs | done | coordinator @ 2026-12-20T07:14Z | - | Record provenance of restored beach demo data in README asset table (placeholder stand-in generated 2026-12-19, original purchasable CGTrader asset still needed for fidelity) |
| B-039 | P2 | core | done | core-worker @ 2026-12-20T01:50Z | - | PBR lighting: metallic-roughness shading model, IBL/roughness approximation for the main lit pass |
| B-040 | P2 | build | done | build-worker @ 2026-12-20T01:21Z | - | WASM export: web rendering backend target and example page so quick-3d builds to wasm32 |
| B-043 | P2 | core | done | core-worker @ 2026-12-20T02:00Z | - | WASM export lib support: gate src/** Vulkan backends (ash, ash-window, winit display) behind native-only cfg so cargo check --lib --target wasm32-unknown-unknown succeeds; add optional wasm-bindgen deps and cdylib crate-type for wasm target |
| B-044 | P2 | core | done | core-worker @ 2026-12-20T02:03Z | - | WASM export example: add wasm-bindgen + web-sys deps to Cargo.toml and register examples-wasm/example.rs as a [[example]] or wasm bin target once core lane gates native backends (tracked with B-040 follow-on) |
| B-045 | P2 | core | done | core-worker @ 2026-12-20T02:04Z | - | examples-wasm crate: add [patch.crates-io] wasm-bindgen shim for ash 0.38 (ash targets wasm-bindgen >=0.2.93 with LIB_PATH const it does not define; patch to a vendored 0.2.x shim) and wire examples-wasm/web build into .github/workflows/wasm.yml once B-043 gates native backends |
| B-041 | P3 | docs | done | docs-worker @ 2026-12-20T01:15Z | - | Docs: document Metal backend usage, feature parity matrix vs Vulkan, and WASM quickstart |
| B-042 | P3 | tests | done | tests-worker @ 2026-12-20T01:33Z | - | Tests: regression tests for Metal parity features gated behind cfg(target_os=macos) |

## Streams

- **build** (2 items: 2 done, 0 claimed, 0 open / 0 ready) — scope: `.github/**`, `wercker.yml`
- **core** (10 items: 10 done, 0 claimed, 0 open / 0 ready) — scope: `src/**`, `shaders/**`, `examples/**`, `build.rs`, `Cargo.toml`, `shaders.db`
- **docs** (5 items: 5 done, 0 claimed, 0 open / 0 ready) — scope: `README.md`, `docs/**`
- **tests** (2 items: 2 done, 0 claimed, 0 open / 0 ready) — scope: `tests/**`

## Concurrent Wave Plan

- **Capacity:** 5 max lanes (0 active reservation(s), 0 dispatchable lane(s))

## Notes

All S4 rows done: Metal backend (abstraction, surface, command pipeline, MSL shaders, CI parity), scene graph fixes (B-046 world-transform bug), PBR, WASM export (wasm32 lib green), docs + tests. Deferred follow-on: B-049 visual on-screen Metal parity (needs interactive GUI session).
