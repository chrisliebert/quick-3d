# Runtime Rendering Features

Runtime toggles and resources added in Sprint S12 and exposed through the C ABI in
Sprint S13 (`B-115`), motivated and benchmarked against other engines in the
[feature deep dive](research/alt-framework-feature-deep-dive.md). For the full
111-export C ABI audit and per-language wrapper parity matrix, see
[`ffi/c-abi-coverage.md`](../ffi/c-abi-coverage.md). Every name below is taken
from the current implementation:
[`src/renderer/mod.rs`](../src/renderer/mod.rs), [`src/backend/vulkan/`](../src/backend/vulkan/), [`src/renderer/forward_plus.rs`](../src/renderer/forward_plus.rs),
[`src/scene/lod.rs`](../src/scene/lod.rs), [`src/scene/common.rs`](../src/scene/common.rs), [`src/scene/mod.rs`](../src/scene/mod.rs),
[`quick3d.h`](../quick3d.h), and [`ffi/Python/quick3dwrapper.py`](../ffi/Python/quick3dwrapper.py).

Vulkan GLSL sources (`shaders/*.{vert,frag,comp}`) are compiled automatically at
build time by [`build.rs`](../build.rs) into `$OUT_DIR/shaders/*.spv` via `glslc`
or `glslangValidator` (`--target-env=vulkan1.2`), with no committed `.spv` files
required.

Rust examples assume `use glam::Vec3;` and an existing `renderer: Renderer`,
`shader: Shader`, `camera: Camera`. C ABI examples use the handle-based
[`quick3d.h`](../quick3d.h) signatures. Python examples use
[`ffi/Python/quick3dwrapper.py`](../ffi/Python/quick3dwrapper.py) (SWIG extension
or ctypes fallback). All toggles are runtime-only; none recreate the renderer or
re-upload the scene.

---

## Point & Spot Lights (Local Lights)

Renders up to `MAX_LIGHTS = 16` point and spot lights alongside the fixed
directional light in the lit pass. Lights live in a fixed-capacity
`LightTable`; `add_point_light` / `add_spot_light` return the light id, or
`None`/`-1` when all 16 slots are in use. Spot cones are specified as
half-angles in radians (`inner_cone` fully lit, `outer_cone` falloff edge).
Point/spot contribution to the lit pass can be toggled with
`set_local_lights_enabled` (default enabled).

Defaults: 0 lights, local lights enabled.

**Rust**

```rust
let lamp = renderer
    .add_point_light(Vec3::new(2.0, 3.0, 1.0), [1.0, 0.9, 0.8], 4.0, 15.0)
    .expect("light table full");
let spot = renderer.add_spot_light(
    Vec3::new(0.0, 6.0, 0.0), [1.0, 1.0, 1.0], 8.0, 25.0,
    Vec3::new(0.0, -1.0, 0.0), 0.6, 0.9,
);
renderer.set_light_transform(lamp, Vec3::new(3.0, 3.0, 1.0), Vec3::ZERO);
assert_eq!(renderer.light_count(), 2);
let _removed = renderer.remove_light(lamp);
renderer.set_local_lights_enabled(false);
assert!(!renderer.is_local_lights_enabled());
```

**C ABI**

```c
int lamp = renderer_add_point_light(renderer, 2.0f, 3.0f, 1.0f, 1.0f, 0.9f, 0.8f, 4.0f, 15.0f);
int spot = renderer_add_spot_light(renderer, 0.0f, 6.0f, 0.0f, 1.0f, 1.0f, 1.0f, 8.0f, 25.0f,
                                   0.0f, -1.0f, 0.0f, 0.6f, 0.9f);
renderer_set_light_transform(renderer, lamp, 3.0f, 3.0f, 1.0f, 0.0f, -1.0f, 0.0f);
int n = renderer_light_count(renderer);
renderer_set_local_lights_enabled(renderer, false);
bool off = renderer_is_local_lights_enabled(renderer);
renderer_remove_light(renderer, lamp);
```

**Python**

```python
import quick3dwrapper as q3d

lamp = q3d.renderer_add_point_light(renderer, 2.0, 3.0, 1.0, 1.0, 0.9, 0.8, 4.0, 15.0)
spot = q3d.renderer_add_spot_light(renderer, 0.0, 6.0, 0.0, 1.0, 1.0, 1.0, 8.0, 25.0,
                                   0.0, -1.0, 0.0, 0.6, 0.9)
q3d.renderer_set_light_transform(renderer, lamp, 3.0, 3.0, 1.0, 0.0, -1.0, 0.0)
count = q3d.renderer_light_count(renderer)
q3d.renderer_set_local_lights_enabled(renderer, False)
q3d.renderer_remove_light(renderer, lamp)
```

**RenderStats:** `active_lights` (0 when local lights are disabled).

---

## Cascaded Shadow Maps

The directional shadow depth pass renders into a `VK_IMAGE_2D_ARRAY`
(`D32_SFLOAT`, `2048×2048`) with 1–3 cascades. Each cascade gets a
frustum-slice-fitted, texel-snapped orthographic matrix; the lit shader picks
the cascade by view depth and runs 16-sample Poisson PCF on that layer. Split
distances blend linear and logarithmic spacing between 0.1 and 120 world units
(`shadow_cascade_splits` in `src/backend/vulkan/`).

Defaults: 3 cascades. `set_shadow_cascades` clamps to `1..=MAX_SHADOW_CASCADES` (3).

**Rust**

```rust
renderer.set_shadow_cascades(2);
assert_eq!(renderer.shadow_cascade_count(), 2);
```

**C ABI**

```c
renderer_set_shadow_cascades(renderer, 2);
int cascades = renderer_shadow_cascade_count(renderer);
```

**Python**

```python
q3d.renderer_set_shadow_cascades(renderer, 2)
cascades = q3d.renderer_shadow_cascade_count(renderer)
```

**RenderStats:** `shadow_cascades`; the shadow pass itself reports
`shadow_pass_rendered`. Runtime on/off toggle: `set_shadows_enabled` (see the
[README](../README.md#directional-shadows)).

---

## Linear HDR + ACES Tonemapping

The Vulkan lit pass renders into an offscreen `R16G16B16A16_SFLOAT` color
target when the device supports it (`pick_hdr_color_format` in
`src/backend/vulkan/`), with lighting computed in linear space, then blits to the
swapchain. A Narkowicz ACES tonemap closes the lit shader and can be toggled at
runtime with `set_tonemapping_enabled` (default enabled). When the device
cannot render to a 16-bit float attachment, the swapchain remains the direct
render target and `hdr_target` is `false`.

Defaults: tonemapping enabled; `hdr_target` depends on device support.

**Rust**

```rust
renderer.set_tonemapping_enabled(false);
assert!(!renderer.is_tonemapping_enabled());
renderer.set_tonemapping_enabled(true);
assert!(renderer.stats().hdr_target || true); // device-dependent
```

**C ABI**

```c
renderer_set_tonemapping_enabled(renderer, false);
bool off = renderer_is_tonemapping_enabled(renderer);
```

**Python**

```python
q3d.renderer_set_tonemapping_enabled(renderer, False)
off = q3d.renderer_is_tonemapping_enabled(renderer)
```

**RenderStats:** `hdr_target` (`true` when the HDR color attachment is active).

---

## Reflection Probes

Baked cubemap reflection probes supplement skybox + SSR reflections. A probe
captures the scene rendered from its position into a per-probe cubemap
(6 faces, 128², HDR format) at bake time; the lit shader samples the nearest
baked probe and blends it with SSR/environment by material roughness and
radius falloff. Probes fall back to the skybox cubemap until a bake exists.

Defaults: no probes registered.

**Rust**

```rust
let probe = renderer.add_reflection_probe(Vec3::new(0.0, 2.0, 0.0), 8.0)?;
renderer.bake_reflection_probes(&shader, &camera)?;
assert!(renderer.stats().reflection_probes >= 1);
renderer.remove_reflection_probe(probe);
```

**C ABI**

```c
int probe = renderer_add_reflection_probe(renderer, 0.0f, 2.0f, 0.0f, 8.0f);
renderer_bake_reflection_probes(renderer, shader, camera);
int baked = renderer_reflection_probe_count(renderer);
renderer_remove_reflection_probe(renderer, probe);
```

**Python**

```python
probe = q3d.renderer_add_reflection_probe(renderer, 0.0, 2.0, 0.0, 8.0)
q3d.renderer_bake_reflection_probes(renderer, shader, camera)
baked = q3d.renderer_reflection_probe_count(renderer)
q3d.renderer_remove_reflection_probe(renderer, probe)
```

**RenderStats:** `reflection_probes` (number of baked probes).

---

## Mesh LOD + Q3D3 Cache

`crate::lod` (`src/scene/lod.rs`) generates index-only LOD levels per mesh via
quadric-error-metric edge collapse: each level roughly halves the triangle
count and reuses the base vertex buffer, so the renderer uploads one shared
vertex buffer and switches index ranges per draw. `LOD_LEVELS = 2` extra levels
are generated by `generate_default_lods` (meshes with fewer than 12 triangles
return none). The renderer selects a level per mesh per frame by projected
bounding-sphere screen size — `LOD0_MAX_SCREEN_PX = 96.0`,
`LOD1_MAX_SCREEN_PX = 32.0` (`select_lod_range` in `src/backend/vulkan/`).

The binary cache extends Q3D2 to Q3D3: `Scene::write_q3d2` now emits the
`Q3D3` magic and stores per-mesh LOD index buffers. Legacy Q3D2 caches still
load (without LODs) via `Scene::read_q3d2_body`; `Scene::read_q3d3_body` reads
the Q3D3 layout, and `Scene::from_binary_bytes` / `from_binary_file` dispatch
on the 4-byte magic. Cache filenames under `cache/` keep the `.q3d2.bin`
suffix. LODs are generated when loading OBJ scenes (`Scene::from_obj_file`
calls `generate_default_lods` before caching).

Defaults: LODs generated on OBJ load; selection is automatic, no user toggle.

**Rust**

```rust
use quick3d::lod;

let mut mesh = /* ... */;
mesh.lods = lod::generate_default_lods(&mesh);
for (level, l) in mesh.lods.iter().enumerate() {
    println!("LOD {}: ratio {:.2}", level, l.ratio);
}

// Q3D3 round trip (legacy Q3D2 files still load, without LODs)
scene.write_q3d2(&mut writer)?;
let reloaded = Scene::from_binary_file(cache_path.into_owned())?;
```

**C ABI**

No dedicated exports: Q3D3 is used transparently by
`create_renderer_from_obj` (OBJ load + cache) and `create_renderer_from_binary`
(cache load). LOD selection runs per frame during `renderer_render_with_extent`.

**Python**

```python
renderer = q3d.create_renderer_from_obj("models/scene.obj", display)  # Q3D3 cache on load
```

**RenderStats:** `lod_selections` (meshes drawn at a generated LOD level in
the last frame). Cache format: `Q3D3` magic (Q3D2 + per-mesh LOD index
buffers); legacy `Q3D2` remains readable.

---

## Automatic GPU Instancing

Visible opaque meshes that share a material and are drawn from the shared
vertex buffer are grouped into instanced batches when the group has at least
`AUTO_BATCH_MIN_COUNT = 8` members (`plan_auto_batches` in `src/backend/vulkan/`).
Per-instance transforms are written to a host-visible per-frame
instance/storage buffer, and each geometry group is drawn with one
`vkCmdDrawIndexed` instanced call; allocation failure falls back to individual
draws.

Defaults: enabled.

**Rust**

```rust
renderer.set_auto_instancing_enabled(false);
assert!(!renderer.is_auto_instancing_enabled());
renderer.set_auto_instancing_enabled(true);
```

**C ABI**

```c
renderer_set_auto_instancing_enabled(renderer, false);
bool off = renderer_is_auto_instancing_enabled(renderer);
```

**Python**

```python
q3d.renderer_set_auto_instancing_enabled(renderer, False)
off = q3d.renderer_is_auto_instancing_enabled(renderer)
```

**RenderStats:** `auto_batches` (material batches drawn instanced in the last
frame). Manual per-mesh instancing (`renderer_set_mesh_instances`) remains
available and independent.

---

## Forward+ Tile Light Culling

A Vulkan compute pass (`shaders/vulkan_light_cull.comp`) builds per-tile light
lists over a 16×16 screen-tile grid (`TILE_SIZE = 16`,
`TILE_LIST_STRIDE = 32` u32 words per tile in `src/renderer/forward_plus.rs`); the lit
fragment shader iterates only its tile's lights instead of all 16. CPU
reference helpers (`cull_tile_lights`, `build_tile_light_lists`) match the
compute shader exactly and are unit tested. The Metal backend uses per-object
light lists (`cull_object_lights`) as the parity path. Forward+ is inactive
when there are no local lights or during the ray-tracing lit path.

Defaults: enabled. Has no effect when no local lights are active.

**Rust**

```rust
renderer.set_forward_plus_enabled(false);
assert!(!renderer.is_forward_plus_enabled());
renderer.set_forward_plus_enabled(true);
```

**C ABI**

```c
renderer_set_forward_plus_enabled(renderer, false);
bool off = renderer_is_forward_plus_enabled(renderer);
```

**Python**

```python
q3d.renderer_set_forward_plus_enabled(renderer, False)
off = q3d.renderer_is_forward_plus_enabled(renderer)
```

**RenderStats:** `forward_plus` (`true` when tile culling was active in the
last frame — Vulkan path with local lights).

---

## Weighted Blended OIT (`B-115` C ABI)

Toggles the backend weighted blended order-independent transparency flag
(`shaders/vulkan_oit.frag` on Vulkan). This flag is separate from enabling or
reordering the `"oit"` pass inside `post_chain`.

Defaults: disabled (`false`).

**Rust**

```rust
renderer.set_oit_enabled(true);
assert!(renderer.is_oit_enabled());
```

**C ABI**

```c
renderer_set_oit_enabled(renderer, true);
bool on = renderer_is_oit_enabled(renderer);
```

**Python**

```python
q3d.renderer_set_oit_enabled(renderer, True)
on = q3d.renderer_is_oit_enabled(renderer)
```

---

## Local-Light Shadows (`B-115` C ABI)

Toggles shadow mapping for registered point and spot lights independently of
directional cascaded shadows.

Defaults: enabled (`true`).

**Rust**

```rust
renderer.set_local_light_shadows_enabled(false);
assert!(!renderer.is_local_light_shadows_enabled());
```

**C ABI**

```c
renderer_set_local_light_shadows_enabled(renderer, false);
bool off = renderer_is_local_light_shadows_enabled(renderer);
```

**Python**

```python
q3d.renderer_set_local_light_shadows_enabled(renderer, False)
off = q3d.renderer_is_local_light_shadows_enabled(renderer)
```

**RenderStats:** `local_shadow_lights` (number of local lights that rendered
shadow faces in the last frame).

---

## Shader Permutation Cache Stats (`B-115` C ABI)

Queries `(entries, hits, misses)` from the backend shader permutation cache.
In C ABI, the `out_*` parameters are `unsigned long long*` and the function
returns `true` when `renderer` is a live handle. In Python, it returns
`(entries, hits, misses)` or `None` for an invalid handle.

**Rust**

```rust
let (entries, hits, misses) = renderer.shader_permutation_cache_stats();
```

**C ABI**

```c
unsigned long long entries = 0, hits = 0, misses = 0;
bool ok = renderer_shader_permutation_cache_stats(renderer, &entries, &hits, &misses);
```

**Python**

```python
stats = q3d.renderer_shader_permutation_cache_stats(renderer)  # (entries, hits, misses) or None
```

---

## GPU Skeletal Skinning (`B-115` C ABI)

Configures 4-bone linear-blend skinning (`SKIN_INFLUENCES_PER_VERTEX = 4`,
`MAX_SKIN_JOINTS = 128` in [`src/scene/common.rs`](../src/scene/common.rs)).
To keep [`quick3d.h`](../quick3d.h) free of packed C structs (preserving
LuaJIT `ffi.cdef()` compatibility), the C ABI accepts parallel
`joints_u16` (`vertex_count * 4` indices) and `weights_f32`
(`vertex_count * 4` weights) arrays, plus column-major `Mat4` joint palettes
(`joint_count * 16` floats).

**Rust**

```rust
renderer.set_mesh_skin_influences(mesh_id, &influences)?;
renderer.set_mesh_skin_index(mesh_id, 0)?;
renderer.set_skin_palette(0, &joint_matrices)?;
renderer.clear_mesh_skin_influences(mesh_id)?;
renderer.clear_skin_palette(0)?;
```

**C ABI**

```c
renderer_set_mesh_skin_influences(renderer, mesh_index, mesh_gen, joints_u16, weights_f32, vertex_count);
renderer_set_mesh_skin_index(renderer, mesh_index, mesh_gen, 0);
renderer_set_skin_palette(renderer, 0, matrices_col_major, joint_count);
renderer_clear_mesh_skin_influences(renderer, mesh_index, mesh_gen);
renderer_clear_skin_palette(renderer, 0);
```

**Python**

```python
q3d.renderer_set_mesh_skin_influences(renderer, (mesh_index, mesh_gen), joints_u16, weights_f32)
q3d.renderer_set_mesh_skin_index(renderer, (mesh_index, mesh_gen), 0)
q3d.renderer_set_skin_palette(renderer, 0, matrices_col_major)
q3d.renderer_clear_mesh_skin_influences(renderer, mesh_index, mesh_gen)
q3d.renderer_clear_skin_palette(renderer, 0)
```

---

## Summary of `B-115` C ABI Exports

All 10 exports added in Sprint S13 (`B-115`) are declared in
[`quick3d.h`](../quick3d.h) and audited in
[`ffi/c-abi-coverage.md`](../ffi/c-abi-coverage.md):

| Feature | C ABI Export (`quick3d.h`) |
| --- | --- |
| Weighted blended OIT | `renderer_set_oit_enabled`, `renderer_is_oit_enabled` |
| Local-light shadows | `renderer_set_local_light_shadows_enabled`, `renderer_is_local_light_shadows_enabled` |
| Shader permutation cache stats | `renderer_shader_permutation_cache_stats` |
| GPU skeletal skinning | `renderer_set_mesh_skin_influences`, `renderer_clear_mesh_skin_influences`, `renderer_set_mesh_skin_index`, `renderer_set_skin_palette`, `renderer_clear_skin_palette` |

---

## Backend Support

These features are implemented on the Vulkan backend; the Metal backend
exposes the same runtime API surface and reflects the toggles in its
`RenderStats` (see the [backends guide](backends.md) for the parity matrix and
current Metal status). WASM builds carry the API and stats as no-ops.
