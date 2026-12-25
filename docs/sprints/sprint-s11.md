# Sprint S11 — glTF model animation: node hierarchies, transform clips, playback, skeletal skinning

| Field | Value |
| :--- | :---- |
| Goal | glTF model animation: node hierarchies, transform clips, playback, skeletal skinning |
| Dates | unscheduled |
| Capacity | 3 concurrent lanes |
| Status | active |
| Updated | 2026-12-25T06:45Z |

## Progress

- **Items:** 8 total — 7 done (88%), 0 claimed, 1 open (1 ready, 0 blocked)

## Committed items

| ID | Priority | Stream | Status | Claimed by | Blockers | Item |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| B-077 | P1 | core | done | copilot-s11-core @ 2026-12-25T06:09Z | - | Import glTF node hierarchies: build the node tree with local transforms from glTF files, expose it on the loaded scene, and add fixture-based tests. |
| B-078 | P1 | tests | done | copilot-s11-tests @ 2026-12-25T06:02Z | - | Review, finish and verify the import-export-import round-trip suite in tests/asset_roundtrip.rs (STL, PLY, 3MF, Q3D2, legacy bin); document expected lossy behavior per format. |
| B-079 | P1 | core | done | copilot-s11-core-2 @ 2026-12-25T06:20Z | - | Import glTF animation clips: parse transform channels and samplers, expose clips on the scene, and add fixture-based tests. |
| B-064 | P2 | core | open | - | ready | Add glTF model animation support: import node hierarchies and transform clips with playback controls, then skeletal skinning across Vulkan and Metal; preserve animation data and add fixture-based tests. |
| B-080 | P2 | core | done | copilot-s11-core-3 @ 2026-12-25T06:38Z | - | Add animation playback controls: clip selection, time update, loop and speed, applying evaluated transforms to the node hierarchy; add tests. |
| B-081 | P2 | docs | done | copilot-s11-docs @ 2026-12-25T06:14Z | - | Document glTF node hierarchy and animation playback APIs, supported clip types, and deferred features (no skeletal skinning yet). |
| B-082 | P2 | core | done | copilot-s11-core-3 @ 2026-12-25T06:30Z | - | Specify and test cubic-spline (CUBICSPLINE) glTF animation sampler output layout: the loader keeps component_count 3/4 and the test expects one key's worth of values per key, whereas glTF stores in-tangent, value and out-tangent (3x components per key); document the layout in docs/asset-formats.md once fixed |
| B-083 | P2 | docs | done | copilot-s11-docs-2 @ 2026-12-25T06:45Z | - | Update glTF documentation for playback: replace the 'treat only linear and step clips as usable' sentence with the cubic-spline sampler layout (in-tangent, value, out-tangent per key) and Hermite evaluation; document GltfAnimationPlayer (select_clip, select_clip_index, speed/set_speed with no reverse playback, looping, seek, update, apply, is_finished) and that apply needs a refresh pass. |

## Streams

- **core** (5 items: 4 done, 0 claimed, 1 open / 1 ready) — scope: `src/**`, `shaders/**`, `examples/**`, `build.rs`, `Cargo.toml`, `shaders.db`
- **docs** (2 items: 2 done, 0 claimed, 0 open / 0 ready) — scope: `README.md`, `docs/**`
- **tests** (1 items: 1 done, 0 claimed, 0 open / 0 ready) — scope: `tests/**`

## Concurrent Wave Plan

- **Capacity:** 3 max lanes (1 active reservation(s), 1 dispatchable lane(s))
- **L2 (core)**: B-064 — scope: `src/**, shaders/**, examples/**, build.rs, Cargo.toml, shaders.db`

## Notes

- (none)
