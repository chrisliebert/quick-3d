# Runtime Rendering Features

Runtime toggles and resources added across Sprints S12–S18 (with the S13/S18
C ABI audits in `B-115` and `B-170`), motivated and benchmarked against OGRE 14.6,
OGRE-Next 2.3/3.0, OpenSceneGraph, and VulkanSceneGraph in the
[feature deep dive](research/alt-framework-feature-deep-dive.md). For the full
118-export C ABI audit and per-language wrapper parity matrix (including the 7
new S18 WebGPU/`BackendCapabilities` exports and S15–S16 wrapper sync gaps), see
[`ffi/c-abi-coverage.md`](../ffi/c-abi-coverage.md); for browser TypeScript
definitions, see [`ffi/TypeScript/quick3d.d.ts`](../ffi/TypeScript/quick3d.d.ts).
Every name below is taken from the current implementation:
[`src/renderer/mod.rs`](../src/renderer/mod.rs),
[`src/renderer/post.rs`](../src/renderer/post.rs),
[`src/renderer/types.rs`](../src/renderer/types.rs),
[`src/renderer/forward_plus.rs`](../src/renderer/forward_plus.rs),
[`src/renderer/culling.rs`](../src/renderer/culling.rs),
[`src/renderer/gi.rs`](../src/renderer/gi.rs),
[`src/renderer/particles.rs`](../src/renderer/particles.rs),
[`src/renderer/shader.rs`](../src/renderer/shader.rs),
[`src/backend/vulkan/`](../src/backend/vulkan/),
[`src/platform/camera.rs`](../src/platform/camera.rs),
[`src/assets/gltf/animation.rs`](../src/assets/gltf/animation.rs),
[`src/scene/lod.rs`](../src/scene/lod.rs),
[`src/scene/common.rs`](../src/scene/common.rs),
[`src/scene/graph.rs`](../src/scene/graph.rs),
[`src/scene/mod.rs`](../src/scene/mod.rs),
[`quick3d.h`](../quick3d.h), and
[`ffi/Python/quick3dwrapper.py`](../ffi/Python/quick3dwrapper.py).

Vulkan GLSL sources (25 `shaders/*.{vert,frag,comp}` files) are compiled
automatically at build time by [`build.rs`](../build.rs) into
`$OUT_DIR/shaders/*.spv` via `glslc` or `glslangValidator`
(`--target-env=vulkan1.2`), with no committed `.spv` files required. The opt-in
WebGPU backend (`--features webgpu`) bundles 23/23 matching non-RT WGSL shaders
under `shaders/wgsl/*.wgsl`, validated with `naga` (`ValidationFlags::all()`,
`Capabilities::default()`).

Rust examples assume `use glam::Vec3;` and an existing `renderer: Renderer`,
`shader: Shader`, `camera: Camera`. C ABI examples use the handle-based
[`quick3d.h`](../quick3d.h) signatures. Python examples use
[`ffi/Python/quick3dwrapper.py`](../ffi/Python/quick3dwrapper.py) (SWIG extension
or ctypes fallback). All toggles are runtime-only; none recreate the renderer or
re-upload the scene.

---

## Point, Spot & Area Lights (Dynamic Light SSBO)

Renders dynamic point, spot, rect, and tube lights (`LightType::{Point, Spot, Rect, Tube}`
in [`src/renderer/types.rs`](../src/renderer/types.rs)) alongside up to
`MAX_DIRECTIONAL_LIGHTS = 4` directional lights. As of Sprint S16 (`B-141`,
`B-155`), local lights live in a dynamic GPU storage buffer backed by
`LightTable`, with `DEFAULT_LIGHT_CAPACITY = 128` scalable up to
`MAX_LIGHTS = 1024` (replacing the earlier 16-slot fixed UBO array).
`add_point_light`, `add_spot_light`, `add_rect_light`, and `add_tube_light`
return the light id, or `None`/`-1` when capacity is exhausted. Spot cones are
specified as half-angles in radians (`inner_cone` fully lit, `outer_cone`
falloff edge). Point/spot/area contribution to the lit pass can be toggled with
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

## Forward3D Clustered Light Culling

Sprint S16 (`B-147`) upgraded Forward+ from 2D screen tiles to 3D depth-sliced
clustered (froxel) culling in `shaders/vulkan_light_cull.comp`: a `16×16`
pixel tile grid (`TILE_SIZE = 16`) × `Z_SLICES = 16` logarithmic depth slices
(`MAX_LIGHTS_PER_CLUSTER = 128`, `MAX_LIGHTS = 1024` in
[`src/renderer/forward_plus.rs`](../src/renderer/forward_plus.rs)). The
cluster lists feed `vulkan.frag`, `vulkan_oit.frag`, and `vulkan_rt.frag` for
local point, spot, rect, and tube lights as well as clustered decals. CPU
reference helpers live alongside the compute pass for exact unit testing.
The Metal backend uses per-object light lists (`cull_object_lights`) as its
parity path. Forward3D is inactive when there are no local lights.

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

## Sprint S15 Additions (Quick Wins & Lighting Foundations)

All 12/12 Sprint S15 features landed across Vulkan, shared CPU modules, and Metal parity stubs:

| Feature | Key APIs / Types | Details |
| :--- | :--- | :--- |
| **Backface culling & double-sided** (`B-129`) | `Material::double_sided` | Default `vk::CullModeFlags::BACK` with a `NONE` pipeline variant for cutout, transparent, and `double_sided` meshes across OBJ/glTF loaders, Vulkan, and Metal. |
| **Anisotropic filtering** (`B-130`) | `SamplerConfig`, `Renderer::set_sampler_anisotropy`, `set_sampler_mip_lod_bias`, `set_sampler_config` | Queries device `sampler_anisotropy`/`max_anisotropy` (default `anisotropy: 16.0`, clamped safely to device limits) and exposes configurable mip LOD bias. |
| **Multi-directional lights** (`B-131`) | `MAX_DIRECTIONAL_LIGHTS = 4`, `DirectionalLight`, `DirectionalLightTable`, `Renderer::add_directional_light` | Up to 4 dynamic directional lights with direction, color, intensity, and shadow-casting flag across `FrameUniforms`, `vulkan.frag`, `vulkan_rt.frag`, `vulkan_oit.frag`, and `skybox.frag` sun alignment. |
| **Full `Camera` API** (`B-132`) | `Camera::orthographic`, `orthographic_size`, `set_fov`, `set_clip_planes`, `move_up`, `move_down`, `position`, `forward`, `right`, `up`, `target`, `fov`, `near`, `far`, `is_orthographic` | Exact `frustum_query` extraction, C ABI/WASM safe (`src/platform/camera.rs`). |
| **Exposure, tonemapper & post configs** (`B-133`) | `TonemapMode::{Aces, Agx, Reinhard, None}`, `Renderer::set_tonemap_mode`, `set_exposure`, `BloomConfig`, `Renderer::set_bloom_config`, `SsaoConfig`, `Renderer::set_ssao_config` | Wired directly into `shaders/post_composite.comp`, `bloom_*.comp`, and `ssao.comp`. |
| **Linear HDR distance & height fog** (`B-134`) | `FogConfig`, `Renderer::set_fog_config`, `set_fog_enabled` | Exponential distance + height fog with aerial perspective reconstructed from `depthTex` + inverse projection inside `shaders/post_composite.comp`, with horizon/sun tinting. |
| **Emissive, AO & unlit materials** (`B-135`) | `Material::{emissive_factor, emissive_texname, ao_texname, unlit}` | Serde-defaulted for backward compatibility with legacy `.bin`/`.bin.gz`/`Q3D2`/`Q3D3` caches; parsed from OBJ/MTL and glTF and shaded across `vulkan.frag`, `vulkan_rt.frag`, and `vulkan_oit.frag` with 1×1 fallback textures. |
| **FXAA anti-aliasing** (`B-136`) | `PostPass::Fxaa`, `FxaaConfig`, `FxaaQuality`, `Renderer::set_fxaa_config`, `set_fxaa_enabled` | Compute pass (`shaders/fxaa.comp`) in the compositor chain for MSAA 1x and alpha-cutout edge smoothing. |
| **Parallax Corrected Cubemaps (PCC)** (`B-137`) | `Renderer::add_reflection_probe_with_bounds` | Stores proxy AABB min/max bounds per `ReflectionProbe` and performs ray-box parallax correction when sampling probe cubemaps in `vulkan.frag` and `vulkan_rt.frag`. |
| **Relaxed shader precision** (`B-138`) | `ShaderPrecision`, `Q3D_RELAXED_PRECISION` | Guards `mediump` / 16-bit paths via `Q3D_RELAXED_PRECISION=1` across `vulkan.frag`, `vulkan_oit.frag`, `bloom_*.comp`, `ssao.comp`, and `post_composite.comp`. |

---

## Sprint S16 Additions (Forward3D, Area Lights, PBR Extensions, AZDO & Post)

All 11/11 Sprint S16 features landed:

| Feature | Key APIs / Types | Details |
| :--- | :--- | :--- |
| **Dynamic light SSBO** (`B-141`) | `DEFAULT_LIGHT_CAPACITY = 128`, `MAX_LIGHTS = 1024`, `LightTable` | Replaces the legacy 16-slot UBO array with a scalable GPU storage buffer across Vulkan GLSL shaders and Metal parity hooks. |
| **Forward3D clustered culling** (`B-147`) | `TILE_SIZE = 16`, `Z_SLICES = 16`, `MAX_LIGHTS_PER_CLUSTER = 128` | `16×16` tiles × `16` logarithmic Z slices (froxel grid) computed in `shaders/vulkan_light_cull.comp`, feeding `vulkan.frag`, `vulkan_oit.frag`, and `vulkan_rt.frag`. |
| **PBR clear coat, sheen & transmission** (`B-142`) | `Material::{clearcoat_factor, clearcoat_roughness, clearcoat_normal_texname, sheen_color, sheen_roughness, transmission_factor, ior}` | Serde-defaulted glTF PBR extensions shaded in `vulkan.frag` and `vulkan_rt.frag` (with background color sampling for refraction). |
| **Multi-draw indirect & GPU frustum culling** (`B-143`) | [`src/renderer/culling.rs`](../src/renderer/culling.rs), `DrawIndexedIndirectCommand`, `GpuCullObject`, `GpuCullUniforms`, `Renderer::set_gpu_culling_enabled`, `draw_indirect_count_supported` | `shaders/gpu_frustum_cull.comp` emits `VkDrawIndexedIndirectCommand` + atomic count buffer; uses `cmd_draw_indexed_indirect_count` when supported with fallback. |
| **Hi-Z occlusion culling** (`B-148`) | `Renderer::set_hiz_culling_enabled`, `CullBvh::collect_visible_with_hiz`, `hiz_build_pyramid_cpu`, `hiz_cull_aabb` | `shaders/hiz_downsample.comp` builds the previous-frame depth pyramid mip chain feeding GPU Hi-Z culling and `CullBvh` fallback. |
| **True `MAX_FRAMES_IN_FLIGHT = 2` overlap** (`B-145`) | Double-buffered per-frame render/post targets | Eliminates full `in_flight_fences` serialization by double-buffering HDR color, depth, SSAO, bloom, and scratch resources. Measured on `rtx_compare.exe`: **440.0 → 470.0 FPS (+6.8%)**. |
| **Rect & tube area lights** (`B-155`) | `LightType::{Rect, Tube}`, `Renderer::add_rect_light`, `add_tube_light` | Analytical representative-point/LTC shading integrated directly into the dynamic light SSBO and Forward3D cluster loop. |
| **Clustered screen-space decals** (`B-156`) | `DecalTable`, `DecalDesc`, `DecalBlendMode::{Alpha, Multiply, Additive}`, `Renderer::add_decal`, `remove_decal`, `set_decal_transform`, `set_decals_enabled` | Oriented box projection (`DEFAULT_DECAL_CAPACITY = 64`, `MAX_DECALS = 256`) for albedo/normal/roughness blending fed by the Forward3D cluster grid. |
| **3D LUT color grading, DoF & Motion Blur** (`B-144`) | `PostPass::{ColorGrading, DepthOfField, MotionBlur}`, `LutConfig`, `DepthOfFieldConfig`, `MotionBlurConfig`, `Renderer::set_lut_config`, `set_lut_data`, `set_dof_config`, `set_motion_blur_config` | Optional compute passes (`shaders/post_lut.comp`, `shaders/post_dof.comp`, `shaders/post_motion_blur.comp`) integrated into the compositor chain. |

---

## Sprint S17 Additions (Animation Blending, Morph Targets, GI & Particles)

Core S17 features landed in [`src/assets/gltf/animation.rs`](../src/assets/gltf/animation.rs), [`src/scene/common.rs`](../src/scene/common.rs), [`src/renderer/gi.rs`](../src/renderer/gi.rs), and [`src/renderer/particles.rs`](../src/renderer/particles.rs) (see [heightfield guide](heightfield.md) for S17 terrain LOD and splatting):

| Feature | Key APIs / Types | Details |
| :--- | :--- | :--- |
| **Animation blending & crossfade** (`B-150`) | `GltfAnimationPlayer`, `AnimationLayer`, `RotationBlendMode`, `AnimationBlendMode` | Weighted dual-clip layers, additive layer masks, normalized slerp/nlerp rotation blending, TRS blending, and timed crossfade transitions. |
| **glTF morph targets / blend shapes** (`B-158`) | `MorphTarget`, `MorphTargetDelta`, `Renderer::set_mesh_morph_targets`, `set_morph_weights`, `GltfAnimationPlayer::set_morph_weights` | Parses position/normal/tangent deltas and weight animation channels; accumulates deltas via GPU SSBO in both `shaders/vulkan.vert` and `shaders/vulkan_shadow_depth.vert`. |
| **Baked & real-time GI probe volume** (`B-157`) | `quick3d::gi`, `GiProbeGrid`, `GiProbeGridConfig`, `ShL2`, `Renderer::set_gi_grid_config`, `set_gi_enabled`, `set_gi_intensity` | SH L2 irradiance probe grid (up to `MAX_GI_PROBES = 4096`, default `4×2×4`) with trilinear interpolation, `shaders/gi_probe_update.comp` compute updates, and optional `shaders/gi_probe_update_rt.comp` ray-query dynamic bounce updates when RT is supported. |
| **GPU compute particles, billboards & ribbons** (`B-152`) | `quick3d::particles`, `ParticleSystem`, `ParticleEmitterConfig`, `ParticleRenderMode`, `ParticleBlendMode`, `Renderer::add_particle_emitter`, `set_particle_emitter_config`, `set_particles_enabled` | Compute emit/update pass (`shaders/particle_update.comp`, up to `MAX_PARTICLE_EMITTERS = 64` and `MAX_TOTAL_PARTICLES = 65_536`), indirect draw (`ParticleDrawIndirectCommand`), and `shaders/particle.vert`/`particle.frag` alpha/OIT rendering. |

---

## Sprint S18 Additions (WebGPU Backend, Capabilities & Browser Viewer)

All 12 implementation/build/FFI/test items in Sprint S18 landed behind the opt-in `webgpu` Cargo feature (`wgpu = "31"` with `features = ["webgl"]`, `naga = "31"` with `wgsl-in`, `pollster = "1.0"`; `default = ["native-gpu"]` unchanged):

| Feature | Key APIs / Exports | Details |
| :--- | :--- | :--- |
| **WebGPU backend (`src/backend/webgpu/`)** (`B-160`–`B-166`) | `WebGpuBackend`, `WebGpuConfig`, `WebGpuBackendPreference::{Auto, WebGpuOnly, WebGl2}`, `is_gi_rt_bounce_supported()` | Full S12–S17 rendering parity **minus hardware ray tracing** (`is_gi_rt_bounce_supported() == false`): PBR extensions, 4 directional lights, 3-cascade CSM, local cube-array shadows, 128–1,024 light SSBO, Forward3D froxels, rect/tube lights, skybox + FBM clouds, 6-mip IBL, PCC probes, SSR, OIT, decals, `OverlayBatch`, `Rgba16Float` HDR compositor, GPU skinning, morph targets, indirect/Hi-Z culling, compute particles, `Heightfield` LOD/splatting, and non-RT SH L2 GI probes. |
| **WGSL / `naga` pipeline** (`B-161`) | `shaders/wgsl/*.wgsl`, [`src/backend/webgpu/shaders.rs`](../src/backend/webgpu/shaders.rs) | 23/23 non-RT shaders validated via `naga::valid::Validator` (`@group(0..=3)`, 4/8 vertex SSBOs, 7/8 fragment SSBOs, push constants converted to uniform buffers, WebGPU `+Y` / `[0,1]` depth clip). |
| **Capabilities & WebGL2 downlevel model** (`B-169`) | `BackendCapabilities` (`downlevel_webgl2`, `is_downlevel`, `supports_compute_pass`, `supports_forward_plus`, `supports_bloom`, `supports_ssao`, `supports_fxaa`, `supports_hiz`, `supports_gpu_particles`, `active_feature_report`) | Uses `Limits::downlevel_webgl2_defaults()` on downlevel adapters and disables compute-only passes safely. Core lit WGSL shaders still bind read-only SSBOs, so strict GL-only contexts (`max_storage_buffers_per_shader_stage == 0`) require a future UBO-only variant. |
| **Device-loss & error hooks** (`B-160`) | `set_device_lost_callback`, `set_uncaptured_error_callback`, `is_device_lost` | Surfaces GPU device loss and uncaptured validation errors at runtime and in `wasm_scene` HUD stats. |
| **Browser viewer & TypeScript** (`B-167`, `B-170`) | [`examples-wasm/src/scene.rs`](../examples-wasm/src/scene.rs) (`wasm_scene`), `examples-wasm/web/viewer.html`, [`ffi/TypeScript/quick3d.d.ts`](../ffi/TypeScript/quick3d.d.ts) | Interactive browser viewer with `FlyCameraController`, HUD, runtime toggles, and `?backend=webgl2` / `?scene=test.bin.gz` params; `wasm_triangle` / `index.html` preserved. |
| **S18 C ABI exports** (`B-170`) | `renderer_is_webgpu_available`, `renderer_set_preferred_backend`, `renderer_preferred_backend`, `renderer_backend_kind`, `renderer_is_downlevel`, `renderer_is_device_lost`, `renderer_get_capabilities` | Brings [`quick3d.h`](../quick3d.h) to **118 exports** (Python 118/118, .NET `NativeMethods.cs` 118/118 / `Wrappers.cs` 85/118, Java 83/118 `main`, 84/118 incl. tests). |
| **Parity tests & CI** (`B-168`, `B-171`) | [`tests/webgpu_parity.rs`](../tests/webgpu_parity.rs), `ci.yml` (`wgsl-validation`, `webgpu-check`), `wasm.yml` (`wasm_scene`, 25 MiB cap, `webgpu-browser-smoke`) | 6/6 default tests, 12/12 under `--features webgpu` and `--features native-gpu,webgpu` (offscreen RGBA render verified on DX12 CPU adapter `Microsoft Basic Render Driver`). |

---

## Backend Support

* **Vulkan 1.2** (default on Linux/Windows/Android): full S12–S17 pipeline plus optional hardware ray tracing (`VK_KHR_ray_query`).
* **WebGPU** (opt-in `--features webgpu`, native and browser `wasm32`): full S12–S17 parity **minus hardware ray tracing** (`is_gi_rt_bounce_supported() == false`), with compute passes gated by `BackendCapabilities` on WebGL2 downlevel adapters (note: core lit WGSL shaders still require read-only SSBOs).
* **Apple Metal** (default on macOS): exposes the same runtime API surface, **6 MSL libraries**, and S12–S17 `RendererBackend` hooks; macOS `rustc` compilation and `macos-latest` CI remain unverified on Windows.
* **WASM** (`wasm32-unknown-unknown`): interactive WebGPU `wasm_scene` viewer (`--no-default-features --features webgpu,wasm-export`) plus minimal `wasm_triangle` WebGL2 smoke demo (`--features wasm-export`).

See the [backends guide](backends.md) for the full Vulkan vs Metal vs WebGPU parity matrix, browser matrix, and quickstarts.
