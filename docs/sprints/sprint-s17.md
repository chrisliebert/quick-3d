# Sprint S17 — Baked/realtime GI, animation blending/crossfade & glTF morph targets, terrain LOD & splatting, GPU particles, Metal parity sweep, and docs

| Field | Value |
| :--- | :---- |
| Goal | Baked/realtime GI, animation blending/crossfade & glTF morph targets, terrain LOD & splatting, GPU particles, Metal parity sweep, and docs |
| Dates | 2027-02-16..2027-03-15 |
| Capacity | 4 concurrent lanes |
| Status | planned |
| Updated | 2026-12-28T00:07Z |

## Progress

- **Items:** 8 total — 0 done (0%), 0 claimed, 8 open (5 ready, 3 blocked)

## Committed items

| ID | Priority | Stream | Status | Claimed by | Blockers | Item |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| B-150 | P1 | core | open | - | ready | Add animation blending, weighted dual-clip layers, additive layer masks, and timed crossfade transitions on GltfAnimationPlayer (normalized slerp/nlerp rotations and TRS blending). |
| B-151 | P1 | core | open | - | ready | Upgrade Heightfield terrain with chunked LOD (quadtree/geomipmap with skirt crack prevention) and multi-layer texture splatting (splat weight map + albedo/normal/roughness blending) integrated with CullBvh and brush deformation. |
| B-157 | P1 | core | open | - | depends on B-137 (open), B-147 (open) | Add baked and real-time Global Illumination (GI): SH L2 irradiance probe volume / DDGI-style probe grid with trilinear interpolation, offline/runtime bake pass, and optional Vulkan ray-query dynamic bounce updates when RT is supported. |
| B-158 | P1 | core | open | - | depends on B-150 (open) | Add glTF morph targets / blend shapes: parse position/normal/tangent deltas and weight animation channels, add runtime set_morph_weights API, and accumulate deltas via GPU SSBO in vulkan.vert and shadow depth vertex shader. |
| B-152 | P2 | core | open | - | ready | Add GPU compute particle, billboard, and ribbon emitter system (emit/update compute pass, indirect draw, alpha/OIT blending, runtime emitter API). |
| B-153 | P2 | core | open | - | ready | Metal backend parity sweep & macOS CI verification: wire S12-S17 features into src/backend/metal/ (GPU skinning shader, OIT, bloom/SSAO, reflection probes, local-light shadows, Forward3D) and verify macos-latest CI builds and passes tests cleanly. |
| B-159 | P2 | tests | open | - | depends on B-150 (open), B-151 (open), B-152 (open) | Add S17 integration tests: GI SH projection/interpolation, animation blending/crossfade, glTF morph target import/evaluation, terrain chunk LOD/splat blending, and GPU particle emitter bounds. |
| B-154 | P3 | docs | open | - | ready | Update docs/rendering-features.md, docs/backends.md, docs/heightfield.md, and README.md for S15-S17 APIs and updated OGRE/OGRE-Next parity matrix. |

## Streams

- **core** (6 items: 0 done, 0 claimed, 6 open / 4 ready) — scope: `src/**`, `shaders/**`, `examples/**`, `build.rs`, `Cargo.toml`, `shaders.db`
- **docs** (1 items: 0 done, 0 claimed, 1 open / 1 ready) — scope: `README.md`, `docs/**`
- **tests** (1 items: 0 done, 0 claimed, 1 open / 0 ready) — scope: `tests/**`

## Concurrent Wave Plan

- **Capacity:** 4 max lanes (0 active reservation(s), 2 dispatchable lane(s))
- **L1 (core)**: B-150, B-151, B-152, B-153 — scope: `src/**, shaders/**, examples/**, build.rs, Cargo.toml, shaders.db`
- **L2 (docs)**: B-154 — scope: `README.md, docs/**`
- **Blocked:** B-157 (core) — depends on B-137 (open), B-147 (open)
- **Blocked:** B-158 (core) — depends on B-150 (open)
- **Blocked:** B-159 (tests) — depends on B-150 (open), B-151 (open), B-152 (open)

## Notes

- (none)
