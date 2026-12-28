# Sprint S12 — Tier 1-3 rendering features from the OGRE/Unity/Godot deep dive: point/spot lights, cascaded shadows, HDR tonemapping, reflection probes, compositor, IBL, local-light shadows, bloom/SSAO, POM, mesh LOD, auto-instancing, skinning, OIT, shader permutation cache

| Field | Value |
| :--- | :---- |
| Goal | Tier 1-3 rendering features from the OGRE/Unity/Godot deep dive: point/spot lights, cascaded shadows, HDR tonemapping, reflection probes, compositor, IBL, local-light shadows, bloom/SSAO, POM, mesh LOD, auto-instancing, skinning, OIT, shader permutation cache |
| Dates | 2026-12-26..2026-01-15 |
| Capacity | 4 concurrent lanes |
| Status | completed |
| Updated | 2026-12-27T07:43Z |

## Progress

- **Items:** 19 total — 19 done (100%), 0 claimed, 0 open (0 ready, 0 blocked)

## Committed items

| ID | Priority | Stream | Status | Claimed by | Blockers | Item |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| B-084 | P1 | core | done | core-worker-L1 @ 2026-12-26T03:46Z | - | Core: add point and spot lights with a fixed-capacity light array in FrameUniforms, lit-shader light loop, Renderer add/remove/set_transform APIs, RenderStats::active_lights, and runtime toggle with C ABI exports |
| B-085 | P1 | core | done | core-worker-L1 @ 2026-12-26T04:05Z | - | Core: add cascaded shadow maps (3 splits) rendered into a Vulkan 2D array texture with per-cascade PCF selection, Renderer::set_shadow_cascades, and RenderStats::shadow_cascades |
| B-088 | P1 | core | done | core-worker-L1 @ 2026-12-26T04:13Z | - | Core: render the lit pass into an R16G16B16A16_SFLOAT HDR target with linear-space lighting and an ACES tonemap toggle (Renderer::set_tonemapping_enabled) |
| B-102 | P1 | core | done | core-worker-s12-L1 @ 2026-12-27T07:16Z | - | Core: fix Forward+ tile frustum Y-plane construction in src/forward_plus.rs tile_frustum_planes (~line 88-95) and shaders/vulkan_light_cull.comp (~line 74-79): the bottom/top planes are built as (r1 - r3*y0) and (r3*y1 - r1) where y0 is the tile's top NDC y and y1 its bottom, so y0 > y1 makes the pair contradictory (requires y_ndc >= y0 AND y_ndc <= y1). Every 16x16 tile frustum is therefore empty on Y, and a light only survives via the conservative -radius bias: a range-0.2 light at a tile centre is culled out of all 20x15 tiles, while a range-5000 light lands in all 300 (defeating culling). Swap to (r1 - r3*y1) for top boundary and (r3*y0 - r1) for bottom, and mirror the sign change in the compute shader. Verify: cargo test --test s12_features -- --ignored forward_plus_tile_culling_matches_brute_force passes (it fails today). |
| B-086 | P2 | core | done | core-worker-L1 @ 2026-12-26T05:47Z | - | Core: add Forward+ clustered light culling with a 16x16 tile light-list compute pass on Vulkan and per-object light lists on Metal |
| B-087 | P2 | core | done | core-worker-L1 @ 2026-12-26T04:18Z | - | Core: add baked reflection probes (add_reflection_probe, bake_reflection_probes) capturing cubemaps and blending with SSR by roughness |
| B-089 | P2 | core | done | coordinator @ 2026-12-26T20:42Z | - | Core: add point and spot light shadow maps rendered into a single VK_IMAGE_CUBE_ARRAY atlas (6 faces per point light, 1024²) with per-light PCF sampling and RenderStats::local_shadow_lights |
| B-090 | P2 | core | done | core-worker-L4 @ 2026-12-27T00:52Z | - | Core: add prefiltered IBL — generate roughness-filtered mip chain for the skybox cubemap at upload, sample by material roughness, and blend with reflection probes |
| B-091 | P2 | core | done | coordinator @ 2026-12-27T07:07Z | - | Core: add a compositor framework (ordered Vec<PassNode>: lit, SSR, bloom, tonemap, UI) with Renderer::set_post_chain and RenderStats::post_passes |
| B-092 | P2 | core | done | core-worker-s12-L1 @ 2026-12-27T07:21Z | - | Core: add bloom (separable Gaussian, threshold + downsample chain) and SSAO (depth-based, half-res) as compositor passes with runtime toggles |
| B-094 | P2 | core | done | core-worker-L1 @ 2026-12-26T04:31Z | - | Core: add mesh LOD generation (quadric edge collapse offline into the Q3D2 cache) with runtime selection by screen-space size and RenderStats::lod_selections |
| B-096 | P2 | core | done | core-worker-s12c-L1 @ 2026-12-27T07:43Z | - | Core: add 4-bone GPU skeletal skinning in the vertex shader, reusing the glTF animation player, with skinning matrices uploaded per frame |
| B-099 | P2 | docs | done | docs-worker-L2 @ 2026-12-26T07:45Z | - | Docs: document the new runtime rendering features (point/spot lights via add_point_light/add_spot_light, set_shadow_cascades, set_tonemapping_enabled/HDR, reflection probes add_reflection_probe/bake_reflection_probes, auto-instancing set_auto_instancing_enabled, mesh LOD/Q3D3 cache, Forward+ set_forward_plus_enabled) in README feature table and a new docs/rendering-features.md with Rust + C ABI + Python examples |
| B-100 | P2 | tests | done | tests-worker @ 2026-12-27T01:00Z | - | Tests: integration coverage for the new rendering features — lights toggle round-trip and light_count bookkeeping, shadow cascade count clamping (1..=3), tonemap/HDR stats flag, Q3D3 cache with LODs round-trip (write/read + truncated-stream rejection), auto-batch planning grouping, and Forward+ tile culling unit tests against brute force |
| B-101 | P2 | core | done | core-worker-s12-L1 @ 2026-12-27T07:24Z | - | Core: fix swapchain image layout barriers in blit_hdr_to_swapchain (src/renderer.rs:8025) — it transitions the swapchain image from VK_IMAGE_LAYOUT_UNDEFINED (line ~8049) and back to PRESENT_SRC_KHR (line ~8117), which discards the tracked layout. On frames after the first the image is actually in PRESENT_SRC_KHR, so validation reports VUID-VkImageMemoryBarrier-oldLayout-01197 + VUID-vkCmdCopyImage-srcImage-01548 + VUID-vkCmdPipelineBarrier-pImageMemoryBarriers-02820 (~2498x per run, one per frame). Track the swapchain image's current layout per image index (init UNDEFINED, then PRESENT_SRC_KHR after present) and use that as oldLayout in both barriers; also verify acquire/present semaphore stage masks. Pre-existing from B-088 HDR blit path; reproduces with zero lights so it is independent of B-089. Verify: run the rtx_compare example with VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation for 10s and confirm no oldLayout-01197/01548/02820 VUIDs; cargo test. |
| B-093 | P3 | core | done | core-worker-s12b-L1 @ 2026-12-27T07:27Z | - | Core: add parallax occlusion mapping via a new Material::height_texname, with tangent-space ray marching in the lit shader and a Material::parallax_enabled flag |
| B-095 | P3 | core | done | core-worker-L1 @ 2026-12-26T04:35Z | - | Core: add automatic GPU instancing — batch meshes sharing a material when instance count >= N by writing per-instance transforms to a storage buffer, with RenderStats::auto_batches |
| B-097 | P3 | core | done | core-worker-s12b-L1 @ 2026-12-27T07:31Z | - | Core: add weighted blended order-independent transparency (two render targets: weight sum + color, resolved in the compositor) with Renderer::set_oit_enabled |
| B-098 | P3 | core | done | core-worker-s12b-L1 @ 2026-12-27T07:33Z | - | Core: add shader permutation caching keyed on (light count, shadow cascade count, ray tracing on/off, tonemap on/off) to avoid SPIR-V reload on runtime toggles |

## Streams

- **core** (17 items: 17 done, 0 claimed, 0 open / 0 ready) — scope: `src/**`, `shaders/**`, `examples/**`, `build.rs`, `Cargo.toml`, `shaders.db`
- **docs** (1 items: 1 done, 0 claimed, 0 open / 0 ready) — scope: `README.md`, `docs/**`
- **tests** (1 items: 1 done, 0 claimed, 0 open / 0 ready) — scope: `tests/**`

## Concurrent Wave Plan

- **Capacity:** 4 max lanes (0 active reservation(s), 0 dispatchable lane(s))

## Notes

All 19/19 Sprint S12 rows completed and verified (0 open, 0 claimed, 0 blocked).
