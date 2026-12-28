# Sprint S16 — Clustered Forward3D (128+ lights), rect/tube area lights, clearcoat/sheen/transmission/decals, multi-draw indirect & GPU/Hi-Z occlusion culling, LUT color grading/DoF/motion blur, true MAX_FRAMES_IN_FLIGHT=2 overlap

| Field | Value |
| :--- | :---- |
| Goal | Clustered Forward3D (128+ lights), rect/tube area lights, clearcoat/sheen/transmission/decals, multi-draw indirect & GPU/Hi-Z occlusion culling, LUT color grading/DoF/motion blur, true MAX_FRAMES_IN_FLIGHT=2 overlap |
| Dates | 2027-01-19..2027-02-15 |
| Capacity | 4 concurrent lanes |
| Status | planned |
| Updated | 2026-12-28T00:07Z |

## Progress

- **Items:** 11 total — 0 done (0%), 0 claimed, 11 open (3 ready, 8 blocked)

## Committed items

| ID | Priority | Stream | Status | Claimed by | Blockers | Item |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| B-141 | P0 | core | open | - | depends on B-131 (open) | Replace the fixed 16-slot FrameUniforms::lights array with a dynamic storage buffer supporting at least 128 point and spot lights (scalable to 1,024) across LightTable, Vulkan GLSL shaders, and Metal parity. |
| B-147 | P0 | core | open | - | depends on B-141 (open) | Upgrade Forward+ to 3D depth-sliced clustered culling (Forward3D: 16x16 tiles x logarithmic Z slices = froxel grid) feeding vulkan.frag, vulkan_oit.frag, and vulkan_rt.frag for 128-1,024+ dynamic point/spot lights. |
| B-142 | P1 | core | open | - | depends on B-135 (open) | Add PBR clear coat (factor/roughness/normal), sheen (color/roughness), and transmission/refraction (factor/IOR + background color sample) on Material (serde-defaulted) across glTF loader, vulkan.frag, vulkan_rt.frag, and Metal parity. |
| B-143 | P1 | core | open | - | ready | Upgrade manual and automatic GPU instancing with multi-draw indirect and GPU frustum culling (compute frustum cull emitting VkDrawIndexedIndirectCommand + count buffer, cmd_draw_indexed_indirect_count where supported with fallback). |
| B-155 | P1 | core | open | - | depends on B-147 (open) | Add rect and tube area lights (LightType::Rect, LightType::Tube with LTC or representative-point analytical shading) integrated into the dynamic light SSBO and Forward3D clustered culling loop. |
| B-156 | P1 | core | open | - | depends on B-147 (open) | Add deferred/clustered screen-space decals (oriented box projection, albedo/normal/roughness blending, runtime add/remove/set_transform API) fed by the Forward3D cluster grid. |
| B-144 | P2 | core | open | - | depends on B-133 (open), B-134 (open) | Add 3D LUT color grading, Depth of Field (circle-of-confusion bokeh blur), and camera/per-object Motion Blur as optional compositor PostPass stages with runtime configs. |
| B-145 | P2 | core | open | - | ready | Restore true MAX_FRAMES_IN_FLIGHT=2 CPU/GPU overlap by double-buffering per-frame render/post targets (HDR color, depth, SSAO, bloom, scratch) instead of waiting on all in_flight_fences every frame, with measured frame-time comparison. |
| B-146 | P2 | ffi | open | - | ready | Audit and document S15-S16 runtime APIs for C ABI exposure in ffi/c-abi-coverage.md (multi-directional lights, Camera extensions, fog/exposure/tonemap/FXAA/PCC configs, 128+ lights, decals, clearcoat/sheen/transmission) and note wrapper sync gaps. |
| B-148 | P2 | core | open | - | depends on B-143 (open) | Add Hierarchical-Z (Hi-Z) occlusion culling: generate previous-frame depth pyramid mip chain and run GPU Hi-Z visibility test feeding multi-draw indirect and CullBvh fallback. |
| B-149 | P2 | tests | open | - | depends on B-141 (open), B-142 (open), B-143 (open), B-144 (open) | Add S16 integration tests: 128+ dynamic light table & Forward3D froxel culling vs brute force, clearcoat/sheen/transmission serde compat, indirect draw command packing, Hi-Z pyramid math, and LUT/DoF/motion-blur helpers. |

## Streams

- **core** (9 items: 0 done, 0 claimed, 9 open / 2 ready) — scope: `src/**`, `shaders/**`, `examples/**`, `build.rs`, `Cargo.toml`, `shaders.db`
- **ffi** (1 items: 0 done, 0 claimed, 1 open / 1 ready) — scope: `quick3d.i`, `ffi/**`
- **tests** (1 items: 0 done, 0 claimed, 1 open / 0 ready) — scope: `tests/**`

## Concurrent Wave Plan

- **Capacity:** 4 max lanes (0 active reservation(s), 2 dispatchable lane(s))
- **L1 (core)**: B-143, B-145 — scope: `src/**, shaders/**, examples/**, build.rs, Cargo.toml, shaders.db`
- **L2 (ffi)**: B-146 — scope: `quick3d.i, ffi/**`
- **Blocked:** B-141 (core) — depends on B-131 (open)
- **Blocked:** B-147 (core) — depends on B-141 (open)
- **Blocked:** B-142 (core) — depends on B-135 (open)
- **Blocked:** B-155 (core) — depends on B-147 (open)
- **Blocked:** B-156 (core) — depends on B-147 (open)
- **Blocked:** B-144 (core) — depends on B-133 (open), B-134 (open)
- **Blocked:** B-148 (core) — depends on B-143 (open)
- **Blocked:** B-149 (tests) — depends on B-141 (open), B-142 (open), B-143 (open), B-144 (open)

## Notes

- (none)
