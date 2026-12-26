# Feature Deep Dive: OGRE 14 vs quick-3d, Unity 6, Godot 4, Bevy

> Status: research document. Evidence drawn from the OGRE 14 / 13 release notes, the Unity 6
> "Render pipeline feature comparison", the Godot 4 features page, and the Bevy homepage.
> quick-3d column reflects `master` at the time of writing (post ray-tracing #45).

## 1. Why OGRE is the right benchmark for quick-3d

OGRE and quick-3d occupy the same niche: a **renderer library**, not a game engine. Neither ships
physics, audio, gameplay scripting, or an editor. Both expose a scene graph + renderer + material
system through a C++/Rust core with scripting bindings (OGRE: Python/Java/C#; quick-3d: C
ABI with Python/Lua/Java/.NET). That makes OGRE's 20+ years of feature decisions directly
transferable, in a way Unity/Godot (full engines) and Bevy (ECS-centric) are not.

Key structural similarities:

| Concern | OGRE | quick-3d |
|---|---|---|
| Core language | C++ | Rust |
| Primary API | Scene-oriented C++ classes | `Renderer` / `SceneGraph` / `Camera` structs + 69-export C ABI |
| Scripting | Python (HighPy), Java, C# (SWIG) | Python, Lua, Java, .NET (ctypes/SWIG/P-Invoke) |
| Backends | Vulkan, D3D11, GL3+, GLES2, Metal (MoltenVK) | Vulkan 1.2, native Metal, WASM stub |
| Asset pipeline | `.mesh` serializer + Blender exporter | OBJ/MTL, glTF, Q3D2 binary cache, SQLite |
| Shader authoring | RTSS (runtime shader synthesis) + material scripts | Hand-written GLSL/MSL SPIR-V |

The important difference: **OGRE's "shader generator" (RTSS) is its crown jewel.** Most of the
features below are things RTSS gives you for free by toggling a sub-render-state in a material
script, without writing a shader. quick-3d currently requires hand-written shaders for every
lighting variation, which is the single biggest structural gap.

## 2. Feature matrix

Legend: ✅ supported · ◐ partial / backend-limited · ⬜ not supported · n/a out of scope

### 2.1 Rendering backends & platforms

| Feature | OGRE 14 | quick-3d | Unity 6 (URP/HDRP) | Godot 4 | Bevy 0.16 |
|---|:---:|:---:|:---:|:---:|:---:|
| Vulkan | ✅ | ✅ | ✅ | ✅ | ◐ (wgpu) |
| Direct3D 11/12 | ✅ | ⬜ | ✅ | ✅ (12) | ◐ (wgpu) |
| OpenGL / GLES | ✅ | ⬜ | ⬜ | ✅ | ◐ (wgpu GL) |
| Native Metal | ◐ (MoltenVK) | ✅ | ✅ | ✅ | ◐ (wgpu) |
| Web / WASM | ✅ (Emscripten, WebGL2) | ◐ (compiles, no GPU path) | ✅ WebGPU | ✅ | ✅ (WebGL2/WebGPU) |
| Android | ✅ (F-Droid sample) | ✅ (NativeActivity) | ✅ | ✅ | ✅ |
| HDR display output (scRGB / FP16 swapchain) | ✅ (14.6) | ⬜ | ✅ HDRP | ◐ | ◐ |
| Wayland | ✅ (14.3) | ✅ (winit) | ⬜ | ✅ | ✅ (winit) |

### 2.2 Lighting

| Feature | OGRE 14 | quick-3d | Unity 6 URP | Unity 6 HDRP | Godot 4 | Bevy |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Directional light | ✅ | ✅ (single, fixed) | ✅ | ✅ | ✅ | ✅ |
| Point lights | ✅ | ⬜ | ✅ | ✅ | ✅ | ✅ |
| Spot lights (cone) | ✅ | ⬜ | ✅ | ✅ | ✅ | ✅ |
| Rect / tube area lights | ✅ (14.1) | ⬜ | ◐ baked | ✅ real-time | ◐ | ⬜ |
| Multiple dynamic lights per object | ✅ | ⬜ (1 total) | ◐ 8 per object fwd | ✅ | ✅ | ✅ |
| Clustered / Forward+ light culling | ✅ (14.6) | n/a | ✅ Forward+ | ✅ hybrid | ✅ | ◐ |
| IBL from cubemap | ✅ (13.6) | ◐ skybox-only | ✅ | ✅ | ✅ | ✅ |
| Light cookies / IES profiles | ✅ | ⬜ | ✅ | ✅ | ◐ | ⬜ |
| Physical light units | ◐ | ⬜ | ⬜ | ✅ | ✅ | ⬜ |
| Baked / realtime GI | ◐ (via addons) | ⬜ | ✅ (APV) | ✅ (DDGI) | ✅ (SDFGI) | ⬜ |

### 2.3 Shadows

| Feature | OGRE 14 | quick-3d | Unity 6 URP | Unity 6 HDRP | Godot 4 | Bevy |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Directional shadow map | ✅ | ✅ 2048² D32 | ✅ | ✅ | ✅ | ✅ |
| PCF filtering | ✅ | ✅ 16-tap Poisson | ✅ | ✅ | ✅ | ✅ |
| Cascaded shadow maps (PSSM/CSM) | ✅ (PSSM3) | ⬜ | ✅ 1-4 | ✅ 1-4 | ✅ | ◐ |
| Point-light (cube) shadows | ✅ (14.4 cubemap layers) | ⬜ | ✅ | ✅ | ✅ | ◐ |
| Spot-light shadows | ✅ | ⬜ | ✅ | ✅ | ✅ | ✅ |
| Ray-traced shadows | ⬜ | ✅ (ray query) | ⬜ | ✅ (HDRP RT) | ✅ (4.4+) | ⬜ |
| Shadow pancaking / stable cascades | ✅ (13.6) | ⬜ | ✅ | ✅ | ✅ | ◐ |
| Runtime shadow toggle | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |

### 2.4 Materials & shading

| Feature | OGRE 14 | quick-3d | Unity 6 | Godot 4 | Bevy |
|---|:---:|:---:|:---:|:---:|:---:|
| PBR metallic/roughness | ✅ RTSS (13.3) | ✅ (Filament-style factors + maps) | ✅ | ✅ | ✅ |
| Runtime shader generation (RTSS / Shader Graph) | ✅ RTSS | ⬜ hand-written | ✅ Shader Graph | ✅ Visual Shader | ⬜ |
| Normal mapping | ✅ | ✅ | ✅ | ✅ | ✅ |
| Parallax / relief mapping | ✅ (14 POM) | ⬜ | ✅ | ✅ | ⬜ |
| Triplanar texturing | ✅ | ⬜ | ✅ | ✅ | ◐ |
| Clear coat / sheen / anisotropy | ◐ | ⬜ | ✅ HDRP | ◐ | ⬜ |
| Transmission / refraction | ◐ | ⬜ | ✅ HDRP | ✅ | ⬜ |
| Decals | ◐ (addon) | ⬜ | ✅ | ✅ | ⬜ |
| Order-independent transparency | ✅ (13 weighted blended) | ⬜ | ◐ | ◐ | ⬜ |
| Material LOD (one shader, multiple LODs) | ✅ (14.1) | ⬜ | ⬜ | ⬜ | ⬜ |

### 2.5 Geometry, culling & instancing

| Feature | OGRE 14 | quick-3d | Unity 6 | Godot 4 | Bevy |
|---|:---:|:---:|:---:|:---:|:---:|
| Scene graph with hierarchical transforms | ✅ | ✅ | ✅ | ✅ | ◐ (ECS parenting) |
| Frustum culling | ✅ | ✅ SIMD (`frustum_query`) | ✅ | ✅ | ✅ |
| BVH / spatial acceleration | ◐ | ✅ (`CullBvh`) | ◐ | ◐ | ⬜ |
| Hardware instancing | ✅ (13.5 automatic) | ✅ `set_mesh_instances` (manual) | ✅ GPU instancing | ✅ | ✅ |
| Automatic batching | ✅ | ⬜ | ✅ SRP Batcher | ◐ | ◐ |
| Mesh LOD generation | ✅ MeshLodGenerator | ⬜ | ✅ | ✅ importer | ⬜ |
| Impostors / billboard LOD | ◐ | ⬜ | ✅ | ◐ | ⬜ |
| Occlusion culling | ◐ (addon) | ⬜ | ✅ Umbra | ✅ | ⬜ |
| Mesh shaders (NV) | ✅ (14.3) | ⬜ | ⬜ | ⬜ | ⬜ |

### 2.6 Ray tracing & reflections

| Feature | OGRE 14 | quick-3d | Unity 6 HDRP | Godot 4 | Bevy |
|---|:---:|:---:|:---:|:---:|:---:|
| Hardware ray tracing (RT) | ⬜ | ✅ Vulkan ray-query | ✅ | ✅ (4.4+) | ⬜ |
| Runtime RT toggle | n/a | ✅ | ✅ | ✅ | n/a |
| RT reflections | ⬜ | ✅ | ✅ | ✅ | ⬜ |
| RT shadows / AO | ⬜ | ✅ shadows | ✅ | ✅ | ⬜ |
| RT GI | ⬜ | ⬜ | ◐ (probe-based) | ◐ (4.5) | ⬜ |
| Screen-space reflections (SSR) | ◐ (compositor sample) | ✅ | ◐ URP / ✅ HDRP | ✅ | ✅ |
| Planar reflections | ✅ (compositor) | ⬜ | ✅ | ✅ | ✅ |
| Screen-space AO / GI | ◐ | ⬜ | ✅ | ✅ | ◐ SSAO |
| Reflection probes (baked cubemaps) | ✅ | ⬜ | ✅ | ✅ | ◐ |

### 2.7 Post-processing & compositor

| Feature | OGRE 14 | quick-3d | Unity 6 | Godot 4 | Bevy |
|---|:---:|:---:|:---:|:---:|:---:|
| Compositor / render graph | ✅ Compositor | ⬜ | ✅ Render Graph | ✅ | ✅ Render Graph |
| Bloom | ✅ | ⬜ | ✅ | ✅ | ✅ |
| Tone mapping (ACES etc.) | ✅ | ◐ (in shader) | ✅ | ✅ | ✅ |
| HDR pipeline (FP16 intermediates) | ✅ | ⬜ | ✅ | ✅ | ✅ |
| Depth of field | ◐ | ⬜ | ✅ | ✅ | ◐ |
| Motion blur / TAA | ◐ / ⬜ | ⬜ | ✅ | ✅ | ◐ / ⬜ |
| FXAA / SMAA | ✅ | ⬜ | ✅ | ✅ | ✅ |
| MSAA | ✅ | ✅ 4x/2x/1x | ✅ | ✅ | ✅ |
| Volumetric fog / CSG volumes | ✅ | ⬜ | ✅ HDRP | ✅ | ◐ |
| Custom user post-effects | ✅ scripts | ⬜ | ✅ Renderer features | ✅ | ✅ |

### 2.8 Scene content, animation & tooling

| Feature | OGRE 14 | quick-3d | Unity 6 | Godot 4 | Bevy |
|---|:---:|:---:|:---:|:---:|:---:|
| Skeletal animation (HW + SW skinning) | ✅ | ⬜ (glTF anim only, no skinning) | ✅ | ✅ | ✅ |
| Morph targets / blend shapes | ◐ | ⬜ | ✅ | ✅ | ✅ |
| Particle systems | ✅ | ⬜ | ✅ | ✅ | ◐ |
| Terrain with LOD + splatting | ✅ | ◐ heightfield (no splatting/LOD) | ✅ | ✅ | ⬜ |
| Skybox / procedural sky | ✅ | ✅ (procedural Rayleigh/Mie + clouds) | ✅ | ✅ | ◐ |
| Overlay text / 2D UI | ✅ Overlay + ImGui | ◐ overlay batch | ✅ | ✅ | ✅ |
| Editor gizmos (grid, axes, wireframe) | ✅ (14.6) | ✅ `add_grid` / `add_axis_gizmo` / `add_mesh_wireframe` | ✅ | ✅ | ◐ |
| Zero-copy buffers in bindings | ✅ (14.6.4) | ◐ | n/a | n/a | n/a |
| Hot-reload of assets | ◐ | ⬜ | ✅ | ✅ | ✅ |

## 3. Where quick-3d already matches or beats OGRE

These are worth protecting as differentiators:

1. **Hardware ray tracing with a runtime toggle** — OGRE 14 has **no** ray-tracing path at all.
   quick-3d's `set_ray_tracing_enabled` + `is_ray_tracing_supported` + BLAS/TLAS rebuild is
   ahead of OGRE and on par with Godot 4.4+ / Unity HDRP.
2. **Native Metal backend** — OGRE reaches Metal only via MoltenVK; quick-3d has a first-class
   `objc2-metal` path with `CAMetalLayer` and triple-buffered rings.
3. **SIMD BVH frustum culling** — `CullBvh` + `frustum_query` is more aggressive than OGRE's
   per-MovableObject culling.
4. **Procedural sky with domain-warped cumulus clouds** — OGRE ships a static sky dome; the
   cloud layer is a real visual win for the beach scene.
5. **Memory safety + FFI** — a 69-export C ABI from Rust with no UB surface is a cleaner
   embedding story than OGRE's C++ ABI (which OGRE itself documents as breaking across minors).

## 4. Recommended features to adopt, ranked

Ranked by (visual impact for Studio look-dev) × (fit with existing architecture) ÷ effort.

### Tier 1 — high impact, builds directly on what exists

| # | Feature | Why | Approach |
|---|---|---|---|
| 1 | **Point & spot lights** (OGRE: unlimited per object; Unity URP: 8 fwd) | The single biggest lighting gap. Studio look-dev needs practical lights. | Add a `lights: Vec<Light>` to `FrameUniforms` with a fixed max (e.g. 16). Loop in the lit fragment shader. Add `Renderer::add_light / remove_light / set_light_transform`. Shadow support for these lands in Tier 2. |
| 2 | **Cascade shadow maps (CSM, 3 splits)** | Removes shadow aliasing in the beach scene's near field; OGRE's PSSM3, Unity's 1–4 cascades. | Extend the shadow pass to 3 orthographic matrices; pack into a `texture2DArray`. 14.4's "layered shadow samplers" idea maps directly onto a Vulkan `VK_IMAGE_2D_ARRAY`. |
| 3 | **Clustered light culling (Forward+)** | Without it, 16 lights × every fragment is wasteful. OGRE 14.6 added `SRS_CLUSTERED_LIGHT_CULLING`. | Compute a 16×16 tile light list in a compute pass (Vulkan already has compute via ray query infrastructure). Metal can start with per-object light lists. |
| 4 | **Reflection probes** | SSR alone breaks off-screen and on rough surfaces. OGRE, Unity, Godot all ship baked cubemap probes. | Reuse `set_skybox_cubemap_faces` plumbing: capture 6 faces into a `VkCubeMap` once per probe, blend with SSR by roughness. |
| 5 | **Tone mapping + sRGB-correct HDR intermediates** | Cheap, immediately improves the beach scene's blown-out water highlights. OGRE 13 moved lighting to linear space via `setTargetLinearColours`. | Add an ACES/AgX tonemap at the end of the lit shader; switch the color attachment to `R16G16B16A16_SFLOAT` when supported. |

### Tier 2 — studio-grade rendering

| # | Feature | Why | Approach |
|---|---|---|---|
| 6 | **Point/spot shadow maps (cube arrays)** | Completes #1. OGRE 14.4 renders point-light shadows into cubemap faces. | Single `VK_IMAGE_CUBE_ARRAY` atlas, 6 faces per light, 1024² each. |
| 7 | **IBL with prefiltered mips (Filament-style)** | OGRE 13.6 uses the Filament `cmgen` workflow; quick-3d already uses Filament lighting equations. | Generate roughness mips for the skybox cubemap at upload; sample by `roughness`. Removes the hard skybox/SSR split. |
| 8 | **Compositor framework (render graph)** | Prerequisite for bloom, DOF, SSAO, and any user post-FX. OGRE's Compositor scripts are the model. | Start with a `Vec<PassNode>` executed in order: lit → SSR → bloom → tonemap → UI. Expose `Renderer::set_post_chain(&[PostEffect])`. |
| 9 | **Bloom + SSAO** | The two most requested look-dev effects once a compositor exists. Standard separable Gaussian bloom; SSAO from the existing depth buffer. |
| 10 | **Parallax occlusion mapping** | OGRE 14 added `parallax_occlusion` to the terrain and RTSS. | Heights from the existing roughness/metallic textures or a new `height_texname`. |

### Tier 3 — content pipeline & scalability

| # | Feature | Why | Approach |
|---|---|---|---|
| 11 | **Mesh LOD generation** | OGRE's `MeshLodGenerator` with `-optvtxcache`. Quick-3d renders 1.46 M triangles for the beach scene; LOD would halve that. | Quadric-edge-collapse offline into the Q3D2 cache; runtime selects by screen-space size. |
| 12 | **Automatic instancing / batching** | OGRE 13.5 batches visible SubEntities with zero user code. quick-3d has manual `set_mesh_instances`. | Auto-batch meshes sharing a material when `count ≥ N` by writing per-instance transforms into a storage buffer. |
| 13 | **Skeletal skinning** | glTF animations load but there is no skinning; characters can't be posed. OGRE 13.5 moved bones to GPU ("object space bones"). | 4-bones-per-vertex skinning in the vertex shader; reuse the existing animation player. |
| 14 | **Weighted blended OIT** | OGRE 13 ships it as an RTSS stage. The beach scene's water and glass would benefit. | Two render targets (weight + color), resolve in the compositor. |
| 15 | **Shader permutation caching** | OGRE 14.1 `ACT_MATERIAL_LOD_INDEX`. Reduces shader variants. | Cache SPIR-V per (light count, shadow count, RT on/off) permutation; the RT toggle already implies this need. |

### Explicitly not recommended

- **D3D11/GL backends**: OGRE carries four render systems; the maintenance cost is high and
  quick-3d's Vulkan+Metal+WASM story already covers its target platforms. Only add D3D12 if
  a Windows-on-integrated-GPU target appears where Vulkan drivers are weak.
- **Full game-engine features** (audio, physics, GDScript-like language): out of scope for a
  renderer library; let Studio own these.
- **Rect/tube area lights** before point/spot: area lights are expensive and only matter after
  the basic light types exist.

## 5. Backlog rows

Each row is independently shippable with a runtime toggle (matching the existing
shadows / reflections / ray-tracing pattern, including `RenderStats` flags and C ABI exports).
Added to `docs/backlog.md` via `scripts/backlog.py` (stream `core`, source = this document).

| Tier | Row | Delivers | Depends on |
|---|---|---|---|
| 1 | B-084 | Point + spot lights, `RenderStats::active_lights` | — |
| 1 | B-085 | 3-cascade CSM, `set_shadow_cascades(n)` | — |
| 1 | B-086 | Forward+ tile light lists | B-084 |
| 1 | B-087 | Reflection probes (`add_reflection_probe`, `bake_reflection_probes`) | — |
| 1 | B-088 | Linear HDR + ACES tonemap toggle | — |
| 2 | B-089 | Point/spot shadow cube arrays | B-084, B-085 |
| 2 | B-090 | Prefiltered IBL | B-087 |
| 2 | B-091 | Compositor v1 | B-088 |
| 2 | B-092 | Bloom + SSAO | B-091 |
| 2 | B-093 | Parallax occlusion mapping | B-088 |
| 3 | B-094 | Mesh LOD generation | — |
| 3 | B-095 | Automatic GPU instancing | — |
| 3 | B-096 | GPU skeletal skinning | B-064 (glTF animation, open) |
| 3 | B-097 | Weighted-blended OIT | B-091 |
| 3 | B-098 | Shader permutation caching | B-084, B-085, B-088 |

B-084, B-085, B-087, B-088, B-094, and B-095 have no dependencies and can start immediately
in parallel streams; everything else unblocks as its prerequisites close.

## Sources

- OGRE 14 — New and Noteworthy: <https://github.com/OGRECave/ogre/blob/master/Docs/14-Notes.md>
- OGRE 13 — New and Noteworthy: <https://github.com/OGRECave/ogre/blob/master/Docs/13-Notes.md>
- OGRE README (features, backends, users): <https://github.com/OGRECave/ogre>
- Unity 6 — Render pipeline feature comparison: <https://docs.unity.com/en-us/engine/6000.0/manual/render-pipelines/choose-a-render-pipeline/feature-comparison>
- Godot 4 — Features: <https://godotengine.org/features/>
- Bevy — Homepage: <https://bevy.org/>
