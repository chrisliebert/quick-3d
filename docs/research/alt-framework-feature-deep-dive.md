# Feature Deep Dive: OGRE 14 vs quick-3d, Unity 6, Godot 4, Bevy

> Status: research document. Evidence drawn from the OGRE 14 / 13 release notes, the Unity 6
> "Render pipeline feature comparison", the Godot 4 features page, and the Bevy homepage.
> quick-3d column reflects `master` after sprint S12's Tier-1/2/3 wave (point/spot lights,
> Forward+ culling, cascaded shadows, local-light shadows, HDR + ACES tonemapping, reflection
> probes, mesh LOD + Q3D3 cache, automatic instancing) and #45/#46 ray tracing.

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
| Primary API | Scene-oriented C++ classes | `Renderer` / `SceneGraph` / `Camera` structs + 97-export C ABI (genbind-generated [quick3d.h](../../quick3d.h)) |
| Scripting | Python (HighPy), Java, C# (SWIG) | Python, Lua, Java, .NET (ctypes/SWIG/P-Invoke) |
| Backends | Vulkan, D3D11, GL3+, GLES2, Metal (MoltenVK) | Vulkan 1.2, native Metal, WASM stub |
| Asset pipeline | `.mesh` serializer + Blender exporter | OBJ/MTL, glTF, Q3D3 binary cache (with LODs), SQLite |
| Shader authoring | RTSS (runtime shader synthesis) + material scripts | Hand-written GLSL/MSL SPIR-V (glslc recompiled in-tree) |

The important difference: **OGRE's "shader generator" (RTSS) is its crown jewel.** Most of the
features below are things RTSS gives you for free by toggling a sub-render-state in a material
script. quick-3d's hand-written shaders now cover most of what RTSS offers for lighting, shadows
and HDR — the remaining structural gap is per-user shader generation, not fixed features.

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
| HDR display output (scRGB / FP16 swapchain) | ✅ (14.6) | ◐ (FP16 offscreen + ACES tonemap; swapchain still LDR) | ✅ HDRP | ◐ | ◐ |
| Wayland | ✅ (14.3) | ✅ (winit) | ⬜ | ✅ | ✅ (winit) |

### 2.2 Lighting

| Feature | OGRE 14 | quick-3d | Unity 6 URP | Unity 6 HDRP | Godot 4 | Bevy |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Directional light | ✅ | ✅ (single, fixed) | ✅ | ✅ | ✅ | ✅ |
| Point lights | ✅ | ✅ (16 slots, B-084) | ✅ | ✅ | ✅ | ✅ |
| Spot lights (cone) | ✅ | ✅ (16-slot shared array, B-084) | ✅ | ✅ | ✅ | ✅ |
| Rect / tube area lights | ✅ (14.1) | ⬜ | ◐ baked | ✅ real-time | ✅ real-time | ⬜ |
| Multiple dynamic lights per object | ✅ | ✅ (16 global; Forward+ tiles per fragment) | ◐ 8 per object fwd | ✅ | ✅ | ✅ |
| Clustered / Forward+ light culling | ✅ (14.6) | ✅ (Vulkan 16×16 tile lists; Metal per-object lists, B-086) | ✅ Forward+ | ✅ hybrid | ✅ | ◐ |
| IBL from cubemap | ✅ (13.6) | ◐ skybox-only (prefiltered probes pending, B-090) | ✅ | ✅ | ✅ | ✅ |
| Light cookies / IES profiles | ✅ | ⬜ | ✅ | ✅ | ◐ | ⬜ |
| Physical light units | ◐ | ⬜ | ⬜ | ✅ | ✅ | ⬜ |
| Baked / realtime GI | ◐ (via addons) | ⬜ | ✅ (APV) | ✅ (DDGI) | ✅ (SDFGI) | ⬜ |

### 2.3 Shadows

| Feature | OGRE 14 | quick-3d | Unity 6 URP | Unity 6 HDRP | Godot 4 | Bevy |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Directional shadow map | ✅ | ✅ 2048² D32 | ✅ | ✅ | ✅ | ✅ |
| PCF filtering | ✅ | ✅ 16-tap Poisson | ✅ | ✅ | ✅ | ✅ |
| Cascaded shadow maps (PSSM/CSM) | ✅ (PSSM3) | ✅ 3 cascades in a 2D-array texture, runtime 1–3 (B-085) | ✅ 1-4 | ✅ 1-4 | ✅ | ◐ |
| Point-light (cube) shadows | ✅ (14.4 cubemap layers) | ✅ cube-array atlas, 1024²/face (B-089) | ✅ | ✅ | ✅ | ◐ |
| Spot-light shadows | ✅ | ✅ (1 cube-array face per light) | ✅ | ✅ | ✅ | ✅ |
| Ray-traced shadows | ⬜ | ✅ (ray query) | ⬜ | ✅ (HDRP RT) | ✅ (4.4+) | ⬜ |
| Shadow pancaking / stable cascades | ✅ (13.6) | ◐ (texel-snapped ortho cascades, no pancaking) | ✅ | ✅ | ✅ | ◐ |
| Runtime shadow toggle | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |

### 2.4 Materials & shading

| Feature | OGRE 14 | quick-3d | Unity 6 | Godot 4 | Bevy |
|---|:---:|:---:|:---:|:---:|:---:|
| PBR metallic/roughness | ✅ RTSS (13.3) | ✅ (Filament-style factors + maps) | ✅ | ✅ | ✅ |
| Runtime shader generation (RTSS / Shader Graph) | ✅ RTSS | ⬜ hand-written | ✅ Shader Graph | ✅ Visual Shader | ⬜ |
| Normal mapping | ✅ | ✅ | ✅ | ✅ | ✅ |
| Parallax / relief mapping | ✅ (14 POM) | ⬜ (planned, B-093) | ✅ | ✅ | ⬜ |
| Triplanar texturing | ✅ | ⬜ | ✅ | ✅ | ◐ |
| Clear coat / sheen / anisotropy | ◐ | ⬜ | ✅ HDRP | ◐ | ⬜ |
| Transmission / refraction | ◐ | ⬜ | ✅ HDRP | ✅ | ⬜ |
| Decals | ◐ (addon) | ⬜ | ✅ | ✅ | ⬜ |
| Order-independent transparency | ✅ (13 weighted blended) | ⬜ (planned, B-097) | ◐ | ◐ | ⬜ |
| Material LOD (one shader, multiple LODs) | ✅ (14.1) | ◐ (geometry LODs via Q3D3; no shader-level LOD) | ⬜ | ⬜ | ⬜ |

### 2.5 Geometry, culling & instancing

| Feature | OGRE 14 | quick-3d | Unity 6 | Godot 4 | Bevy |
|---|:---:|:---:|:---:|:---:|:---:|
| Scene graph with hierarchical transforms | ✅ | ✅ | ✅ | ✅ | ◐ (ECS parenting) |
| Frustum culling | ✅ | ✅ SIMD (`frustum_query`) | ✅ | ✅ | ✅ |
| BVH / spatial acceleration | ◐ | ✅ (`CullBvh`) | ◐ | ◐ | ⬜ |
| Hardware instancing | ✅ (13.5 automatic) | ✅ manual `set_mesh_instances` + ✅ automatic per-material batching ≥8 (B-095) | ✅ GPU instancing | ✅ | ✅ |
| Automatic batching | ✅ | ✅ material-grouped auto-batches into a storage buffer, runtime toggle | ✅ SRP Batcher | ◐ | ◐ |
| Mesh LOD generation | ✅ MeshLodGenerator | ✅ QEM edge collapse → 2 levels per mesh in the Q3D3 cache, screen-size selection (B-094) | ✅ | ✅ importer | ⬜ |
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
| Screen-space AO / GI | ◐ | ⬜ (planned, B-092) | ✅ | ✅ | ◐ SSAO |
| Reflection probes (baked cubemaps) | ✅ | ✅ baked cube probes, roughness-blended with SSR (B-087); prefiltered IBL pending (B-090) | ✅ | ✅ | ◐ |

### 2.7 Post-processing & compositor

| Feature | OGRE 14 | quick-3d | Unity 6 | Godot 4 | Bevy |
|---|:---:|:---:|:---:|:---:|:---:|
| Compositor / render graph | ✅ Compositor | ⬜ (planned, B-091) | ✅ Render Graph | ✅ | ✅ Render Graph |
| Bloom | ✅ | ⬜ (planned, B-092) | ✅ | ✅ | ✅ |
| Tone mapping (ACES etc.) | ✅ | ✅ Narkowicz ACES, runtime toggle, default on (B-088) | ✅ | ✅ | ✅ |
| HDR pipeline (FP16 intermediates) | ✅ | ✅ offscreen R16G16B16A16_SFLOAT target (B-088) | ✅ | ✅ | ✅ |
| Depth of field | ◐ | ⬜ | ✅ | ✅ | ◐ |
| Motion blur / TAA | ◐ / ⬜ | ⬜ | ✅ | ✅ | ◐ / ⬜ |
| FXAA / SMAA | ✅ | ⬜ | ✅ | ✅ | ✅ |
| MSAA | ✅ | ✅ 4x/2x/1x | ✅ | ✅ | ✅ |
| Volumetric fog / CSG volumes | ✅ | ⬜ | ✅ HDRP | ✅ | ◐ |
| Custom user post-effects | ✅ scripts | ⬜ | ✅ Renderer features | ✅ | ✅ |

### 2.8 Scene content, animation & tooling

| Feature | OGRE 14 | quick-3d | Unity 6 | Godot 4 | Bevy |
|---|:---:|:---:|:---:|:---:|:---:|
| Skeletal animation (HW + SW skinning) | ✅ | ⬜ (glTF clips import; playback + skinning pending, B-064/B-096) | ✅ | ✅ | ✅ |
| Morph targets / blend shapes | ◐ | ⬜ | ✅ | ✅ | ✅ |
| Particle systems | ✅ | ⬜ | ✅ | ✅ | ◐ |
| Terrain with LOD + splatting | ✅ | ◐ heightfield (CPU deformation; no splatting/LOD) | ✅ | ✅ | ⬜ |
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
5. **Memory safety + FFI** — a 97-export C ABI from Rust with no UB surface (generated by
   genbind, so the header can never drift from the Rust surface) is a cleaner embedding story
   than OGRE's C++ ABI (which OGRE itself documents as breaking across minors).
6. **Cascaded shadows ahead of OGRE's PSSM** — B-085's 3 cascades live in a single
   `VK_IMAGE_2D_ARRAY` with per-cascade texel-snapped, frustum-slice-fitted ortho matrices and a
   runtime 1–3 toggle; a cleaner implementation than OGRE's layered shadow samplers.
7. **Local-light shadows with validation-tested correctness** — B-089 renders point/spot shadows
   into a cube-array atlas with 9-tap PCF, and the verification pass surfaced (and fixed) six
   latent backend bugs — a level of rigor OGRE's release notes don't offer.

## 4. Remaining gaps and roadmap

### Delivered in the S12 wave (from this document's original tiers)

| Row | Feature | Shipped |
|---|---|---|
| B-084 | Point + spot lights (16-slot uniform array, Cook-Torrance loop, runtime toggle) | ✅ Vulkan GLSL + Metal MSL |
| B-085 | 3-cascade CSM in a 2D-array texture, `set_shadow_cascades(1..=3)` | ✅ |
| B-086 | Forward+ clustered light culling (Vulkan compute tile lists, Metal per-object) | ✅ |
| B-087 | Baked reflection probes, blended with SSR by roughness | ✅ (prefiltered mips still open) |
| B-088 | FP16 HDR target + Narkowicz ACES tonemap toggle (default on) | ✅ |
| B-089 | Point/spot shadow cube-array atlas (1024²/face, 9-tap PCF) | ✅ |
| B-094 | Mesh LOD generation (QEM edge collapse → Q3D3 cache, screen-size selection) | ✅ |
| B-095 | Automatic GPU instancing (per-material batches ≥ 8, runtime toggle) | ✅ |

### Still open

| Row | Feature | Status | Notes |
|---|---|---|---|
| B-064 | glTF animation playback + skinning | open | S11's last row; gates B-096 |
| B-090 | Prefiltered IBL (roughness mip chain for the skybox cubemap) | open | Builds on B-087 probes |
| B-091 | Compositor v1 (ordered pass chain) | open | Prerequisite for B-092/B-097 |
| B-092 | Bloom + SSAO | open | Blocked on B-091 |
| B-093 | Parallax occlusion mapping | open | Blocked on B-088 ✅ (ready) |
| B-096 | GPU skeletal skinning (4 bones/vertex) | open | Blocked on B-064 |
| B-097 | Weighted-blended OIT | open | Blocked on B-091 |
| B-098 | Shader permutation caching | open | Blocked on B-084/B-085 ✅ + B-088 ✅ → ready |
| B-100 | Integration tests for the S12 feature set | open | tests stream |

### Explicitly not recommended

- **D3D11/GL backends**: OGRE carries four render systems; the maintenance cost is high and
  quick-3d's Vulkan+Metal+WASM story already covers its target platforms. Only add D3D12 if
  a Windows-on-integrated-GPU target appears where Vulkan drivers are weak.
- **Full game-engine features** (audio, physics, GDScript-like language): out of scope for a
  renderer library; let Studio own these.
- **Rect/tube area lights**: the point/spot foundation (B-084) and Forward+ culling (B-086)
  now exist, so area lights are a viable *future* extension rather than a blocker-shaped gap;
  they remain the lowest-priority lighting addition.

## Sources

- OGRE 14 — New and Noteworthy: <https://github.com/OGRECave/ogre/blob/master/Docs/14-Notes.md>
- OGRE 13 — New and Noteworthy: <https://github.com/OGRECave/ogre/blob/master/Docs/13-Notes.md>
- OGRE README (features, backends, users): <https://github.com/OGRECave/ogre>
- Unity 6 — Render pipeline feature comparison: <https://docs.unity.com/en-us/engine/6000.0/manual/render-pipelines/choose-a-render-pipeline/feature-comparison>
- Godot 4 — Features: <https://godotengine.org/features/>
- Bevy — Homepage: <https://bevy.org/>