# Sprint S15 — High-ROI OGRE/OGRE-Next quick wins & lighting foundations: backface culling, anisotropy, multi-directional lights, full Camera API, exposure/tonemapper/post configs, fog, emissive/AO/unlit, FXAA, PCC probes, relaxed precision

| Field | Value |
| :--- | :---- |
| Goal | High-ROI OGRE/OGRE-Next quick wins & lighting foundations: backface culling, anisotropy, multi-directional lights, full Camera API, exposure/tonemapper/post configs, fog, emissive/AO/unlit, FXAA, PCC probes, relaxed precision |
| Dates | 2026-12-28..2027-01-18 |
| Capacity | 4 concurrent lanes |
| Status | completed |
| Updated | 2026-12-28T00:30Z |

## Progress

- **Items:** 12 total — 12 done (100%), 0 claimed, 0 open (0 ready, 0 blocked)

## Committed items

| ID | Priority | Stream | Status | Claimed by | Blockers | Item |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| B-129 | P0 | core | done | core-worker-s15-L1 @ 2026-12-28T00:12Z | - | Enable backface culling by default (vk::CullModeFlags::BACK) with a NONE pipeline variant for cutout/transparent/double_sided meshes, and add serde-defaulted Material::double_sided across scene, OBJ/glTF loaders, Vulkan, and Metal. |
| B-130 | P0 | core | done | core-worker-s15-L1 @ 2026-12-28T00:14Z | - | Enable texture anisotropic filtering by default using queried device sampler_anisotropy/max_anisotropy (currently hardcoded false/1.0) and expose configurable sampler anisotropy and mip LOD bias. |
| B-131 | P0 | core | done | core-worker-s15-L1 @ 2026-12-28T00:15Z | - | Support multiple dynamic directional lights (MAX_DIRECTIONAL_LIGHTS=4: direction, color, intensity, shadow-casting flag, add/remove/update APIs) replacing hardcoded light_pos/sunRadiance across FrameUniforms, vulkan.frag, vulkan_rt.frag, vulkan_oit.frag, skybox.frag sun alignment, and Metal parity. |
| B-132 | P1 | core | done | core-worker-s15-L1 @ 2026-12-28T00:16Z | - | Expand to full Camera API: orthographic projection constructor/mode, set_fov, set_clip_planes (near/far), move_up/move_down, getters (position, forward, right, up, target, fov, near, far, is_orthographic), keeping frustum_query extraction exact and C ABI/WASM safe. |
| B-133 | P1 | core | done | core-worker-s15-L1 @ 2026-12-28T00:20Z | - | Add exposure control, tonemapper curve selector (ACES, AgX, Reinhard, None), and public Renderer::set_bloom_config/bloom_config and set_ssao_config/ssao_config runtime setters wired into shaders/post_composite.comp. |
| B-134 | P1 | core | done | core-worker-s15b-L1 @ 2026-12-28T00:22Z | - | Add distance and height exponential fog with aerial perspective in linear HDR inside shaders/post_composite.comp (reconstructing view/world depth from depthTex + invProj), with FogConfig runtime toggle/setter and horizon/sun tinting. |
| B-135 | P1 | core | done | core-worker-s15b-L1 @ 2026-12-28T00:24Z | - | Add serde-defaulted Material::emissive_factor, emissive_texname, ao_texname (glTF occlusion map), and unlit flag (preserving legacy .bin/.bin.gz/Q3D2/Q3D3 compat), parse them in OBJ/MTL and glTF loaders, and shade them across vulkan.frag, vulkan_rt.frag, vulkan_oit.frag, and Metal parity (default 1x1 fallback descriptors). |
| B-136 | P1 | core | done | core-worker-s15b-L1 @ 2026-12-28T00:26Z | - | Add FXAA post-processing anti-aliasing pass (PostPass::Fxaa compute shader in the compositor chain, runtime toggle/quality config) for MSAA 1x and alpha-cutout edge smoothing. |
| B-137 | P2 | core | done | core-worker-s15b-L1 @ 2026-12-28T00:26Z | - | Add Parallax Corrected Cubemaps (PCC) on ReflectionProbe: store proxy AABB min/max bounds per probe and apply ray-box parallax correction when sampling probe cubemaps in vulkan.frag and vulkan_rt.frag. |
| B-138 | P2 | core | done | core-worker-s15b-L1 @ 2026-12-28T00:28Z | - | Add relaxed shader precision (mediump / 16-bit where safe, guarded cleanly via specialization/define toggle) across vulkan.frag, vulkan_oit.frag, bloom_*.comp, ssao.comp, and post_composite.comp for desktop/mobile bandwidth parity. |
| B-139 | P2 | docs | done | docs-worker-s15-L2 @ 2026-12-28T00:11Z | - | Update docs/research/alt-framework-feature-deep-dive.md with post-S14 OGRE 14.6 and OGRE-Next 2.3/3.0 comparison matrix, completed S12-S14 status, and the S15-S17 roadmap. |
| B-140 | P2 | tests | done | tests-worker-s15-L2 @ 2026-12-28T00:29Z | - | Add focused tests for S15 quick wins: Camera ortho/FOV/clip/getters math, Material serde backward compat (double_sided, emissive, ao, unlit), multi-directional light table, exposure/tonemapper/fog/FXAA/PCC math helpers. |

## Streams

- **core** (10 items: 10 done, 0 claimed, 0 open / 0 ready) — scope: `src/**`, `shaders/**`, `examples/**`, `build.rs`, `Cargo.toml`, `shaders.db`
- **docs** (1 items: 1 done, 0 claimed, 0 open / 0 ready) — scope: `README.md`, `docs/**`
- **tests** (1 items: 1 done, 0 claimed, 0 open / 0 ready) — scope: `tests/**`

## Concurrent Wave Plan

- **Capacity:** 4 max lanes (0 active reservation(s), 0 dispatchable lane(s))

## Notes

All 12/12 Sprint S15 rows completed and verified (0 clippy/doc warnings, 0 Vulkan validation errors, wasm32 green; Metal edits uncompiled on Windows host).
