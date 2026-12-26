# Sprint S12 — Tier 1-3 rendering features from the OGRE/Unity/Godot deep dive: point/spot lights, cascaded shadows, HDR tonemapping, reflection probes, compositor, IBL, local-light shadows, bloom/SSAO, POM, mesh LOD, auto-instancing, skinning, OIT, shader permutation cache

| Field | Value |
| :--- | :---- |
| Goal | Tier 1-3 rendering features from the OGRE/Unity/Godot deep dive: point/spot lights, cascaded shadows, HDR tonemapping, reflection probes, compositor, IBL, local-light shadows, bloom/SSAO, POM, mesh LOD, auto-instancing, skinning, OIT, shader permutation cache |
| Dates | 2026-12-26..2026-01-15 |
| Capacity | 4 concurrent lanes |
| Status | active |
| Updated | 2026-12-26T20:42Z |

## Progress

- **Items:** 17 total — 9 done (53%), 0 claimed, 8 open (5 ready, 3 blocked)

## Committed items

| ID | Priority | Stream | Status | Claimed by | Blockers | Item |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| B-084 | P1 | core | done | core-worker-L1 @ 2026-12-26T03:46Z | - | Core: add point and spot lights with a fixed-capacity light array in FrameUniforms, lit-shader light loop, Renderer add/remove/set_transform APIs, RenderStats::active_lights, and runtime toggle with C ABI exports |
| B-085 | P1 | core | done | core-worker-L1 @ 2026-12-26T04:05Z | - | Core: add cascaded shadow maps (3 splits) rendered into a Vulkan 2D array texture with per-cascade PCF selection, Renderer::set_shadow_cascades, and RenderStats::shadow_cascades |
| B-088 | P1 | core | done | core-worker-L1 @ 2026-12-26T04:13Z | - | Core: render the lit pass into an R16G16B16A16_SFLOAT HDR target with linear-space lighting and an ACES tonemap toggle (Renderer::set_tonemapping_enabled) |
| B-086 | P2 | core | done | core-worker-L1 @ 2026-12-26T05:47Z | - | Core: add Forward+ clustered light culling with a 16x16 tile light-list compute pass on Vulkan and per-object light lists on Metal |
| B-087 | P2 | core | done | core-worker-L1 @ 2026-12-26T04:18Z | - | Core: add baked reflection probes (add_reflection_probe, bake_reflection_probes) capturing cubemaps and blending with SSR by roughness |
| B-089 | P2 | core | done | coordinator @ 2026-12-26T20:42Z | - | Core: add point and spot light shadow maps rendered into a single VK_IMAGE_CUBE_ARRAY atlas (6 faces per point light, 1024²) with per-light PCF sampling and RenderStats::local_shadow_lights |
| B-090 | P2 | core | open | - | ready | Core: add prefiltered IBL — generate roughness-filtered mip chain for the skybox cubemap at upload, sample by material roughness, and blend with reflection probes |
| B-091 | P2 | core | open | - | ready | Core: add a compositor framework (ordered Vec<PassNode>: lit, SSR, bloom, tonemap, UI) with Renderer::set_post_chain and RenderStats::post_passes |
| B-092 | P2 | core | open | - | depends on B-091 (open) | Core: add bloom (separable Gaussian, threshold + downsample chain) and SSAO (depth-based, half-res) as compositor passes with runtime toggles |
| B-094 | P2 | core | done | core-worker-L1 @ 2026-12-26T04:31Z | - | Core: add mesh LOD generation (quadric edge collapse offline into the Q3D2 cache) with runtime selection by screen-space size and RenderStats::lod_selections |
| B-096 | P2 | core | open | - | depends on B-064 (open) | Core: add 4-bone GPU skeletal skinning in the vertex shader, reusing the glTF animation player, with skinning matrices uploaded per frame |
| B-099 | P2 | docs | done | docs-worker-L2 @ 2026-12-26T07:45Z | - | Docs: document the new runtime rendering features (point/spot lights via add_point_light/add_spot_light, set_shadow_cascades, set_tonemapping_enabled/HDR, reflection probes add_reflection_probe/bake_reflection_probes, auto-instancing set_auto_instancing_enabled, mesh LOD/Q3D3 cache, Forward+ set_forward_plus_enabled) in README feature table and a new docs/rendering-features.md with Rust + C ABI + Python examples |
| B-100 | P2 | tests | open | - | ready | Tests: integration coverage for the new rendering features — lights toggle round-trip and light_count bookkeeping, shadow cascade count clamping (1..=3), tonemap/HDR stats flag, Q3D3 cache with LODs round-trip (write/read + truncated-stream rejection), auto-batch planning grouping, and Forward+ tile culling unit tests against brute force |
| B-093 | P3 | core | open | - | ready | Core: add parallax occlusion mapping via a new Material::height_texname, with tangent-space ray marching in the lit shader and a Material::parallax_enabled flag |
| B-095 | P3 | core | done | core-worker-L1 @ 2026-12-26T04:35Z | - | Core: add automatic GPU instancing — batch meshes sharing a material when instance count >= N by writing per-instance transforms to a storage buffer, with RenderStats::auto_batches |
| B-097 | P3 | core | open | - | depends on B-091 (open) | Core: add weighted blended order-independent transparency (two render targets: weight sum + color, resolved in the compositor) with Renderer::set_oit_enabled |
| B-098 | P3 | core | open | - | ready | Core: add shader permutation caching keyed on (light count, shadow cascade count, ray tracing on/off, tonemap on/off) to avoid SPIR-V reload on runtime toggles |

## Streams

- **core** (15 items: 8 done, 0 claimed, 7 open / 4 ready) — scope: `src/**`, `shaders/**`, `examples/**`, `build.rs`, `Cargo.toml`, `shaders.db`
- **docs** (1 items: 1 done, 0 claimed, 0 open / 0 ready) — scope: `README.md`, `docs/**`
- **tests** (1 items: 0 done, 0 claimed, 1 open / 1 ready) — scope: `tests/**`

## Concurrent Wave Plan

- **Capacity:** 4 max lanes (1 active reservation(s), 0 dispatchable lane(s))
- **Deferred (scope conflict):** tests (overlaps core (tests/** <-> tests/**))
- **Blocked:** B-092 (core) — depends on B-091 (open)
- **Blocked:** B-096 (core) — depends on B-064 (open)
- **Blocked:** B-097 (core) — depends on B-091 (open)

## Notes

- (none)
