# Feature Deep Dive: OGRE 14 / OGRE-Next, OpenSceneGraph & VulkanSceneGraph vs quick-3d, Unity 6, Godot 4, Bevy

> Status: research document. Evidence drawn from the OGRE 14 (up to 14.6) / 13 release notes,
> OGRE-Next 2.3 (*Daedalus*) and 3.0 (*Eris*) release notes and docs, OpenSceneGraph (OSG) 3.6.5
> docs/source, VulkanSceneGraph (VSG) 1.1.x docs/releases and companion ecosystem (`vsgXchange`,
> `vsgImGui`, `vsgGIS`/`vsgCs`), the Unity 6 "Render pipeline feature comparison", the Godot 4
> features page, and the Bevy homepage.
> The **quick-3d** column below reflects the **`master` post-Sprint S14** baseline, updated for
> shipped **Sprint S18 WebGPU/WGSL** backend, **118-export C ABI**, and **25 GLSL / 6 MSL / 23 WGSL**
> shader counts (see [`docs/rendering-features.md`](../rendering-features.md) and
> [`docs/backends.md`](../backends.md) for complete S15–S18 API details).

## 1. Why OGRE, OGRE-Next, OpenSceneGraph, and VulkanSceneGraph are the right benchmarks for quick-3d

OGRE 14, OGRE-Next (2.3/3.0), OpenSceneGraph (OSG 3.6.5), VulkanSceneGraph (VSG 1.1.x), and
quick-3d occupy the same niche: a **renderer / scene-graph library**, not a game engine. None
ships physics, audio, gameplay scripting, or a full editor. Each exposes a scene graph + renderer +
material/state system through a C++/Rust core (with scripting bindings in OGRE 14, legacy OSG
wrappers, and quick-3d). That makes their rendering and architecture decisions directly transferable
in a way Unity/Godot (full engines) and Bevy (ECS-centric) are not.

Key structural comparison:

| Concern | OGRE 14 (≤14.6) | OGRE-Next 2.3 / 3.0 | OpenSceneGraph 3.6.5 | VulkanSceneGraph 1.1.x | quick-3d (post-S18) |
|---|---|---|---|---|---|
| Core language | C++ | C++ (data-oriented / SoA) | C++ (C++98/11; maintenance mode) | C++17 (custom `IntrusiveAllocator`, built-in GLSL math) | Rust (modular `src/{assets,backend/{vulkan,metal,webgpu},ffi,platform,renderer,scene}/`) |
| Primary API | Scene-oriented C++ classes | `OgreNext` (`SceneManager`, `Item`, `Hlms`, `AbiCookie` check in 3.0) | Scene-graph C++ (`osg::Group`, `StateSet`, `NodeVisitor`, `OpenThreads`) | Explicit Vulkan scene graph (`vsg::Node`, `RecordTraversal`, `RenderGraph`, `ViewDependentState`) | `Renderer` / `SceneGraph` / `Camera` + 118-export C ABI (`genbind`-generated [`quick3d.h`](../../quick3d.h), `catch_unwind` guarded) |
| Scripting | Python (HighPy), Java, C# (SWIG) | C++ primarily | Legacy community SWIG bindings | C++ primarily | Python, Lua, Java, .NET, TypeScript `.d.ts` (ctypes/SWIG/P-Invoke/`wasm-bindgen`) — see [`ffi/c-abi-coverage.md`](../../ffi/c-abi-coverage.md) |
| Backends | Vulkan (incl. MoltenVK on macOS, 14.6), D3D11, GL3+, GLES2/3 | Vulkan (2.3+), D3D11, GL3+, native Metal (UMA in 3.0) | OpenGL (≤4.6) / GLES 2.0–3.0 (Vulkan/Metal/WebGPU via 3rd-party `osgVerse` only) | Vulkan (incl. MoltenVK on Apple platforms) | Vulkan 1.2 (ray-query), native Metal (`objc2-metal`), opt-in WebGPU (`wgpu 31` + `naga 31`, native & browser `wasm32`) |
| Asset pipeline | `.mesh` serializer + Blender exporter (legacy disabled by default in 14.6) | v2 `.mesh` + `MeshManager::createByImportingV1` | `osgDB` plugins (`.osgb`/`.osgt`/`.ive`, OBJ, FBX, DAE, OpenFlight) | Native `.vsgb`/`.vsgt` + `vsgXchange` (glTF 2.0, Assimp, `meshoptimizer`, HTTP) | OBJ/MTL, glTF (hierarchy, clips, playback, skinning), Q3D2/Q3D3 cache (with LODs), SQLite, STL/PLY/3MF export |
| Shader authoring | RTSS (runtime shader synthesis) + material scripts | HLMS (High-Level Material System: PBS / Unlit) | Custom GLSL via `osg::Program`/`StateSet` + `osgUtil::ShaderGen` | Embedded `glslang` runtime compile + `#pragma(tic)` `vsg::ShaderSet` composition | Hand-written 25 GLSL (`build.rs` → `$OUT_DIR/shaders/*.spv`), 6 MSL, and 23/23 `naga`-validated non-RT WGSL (`shaders/wgsl/*.wgsl`) |

The important architectural difference: **OGRE's RTSS, OGRE-Next's HLMS, and VSG's `#pragma(tic)`
`ShaderSet` synthesize or compose shaders per material/feature state.** quick-3d's hand-written
GLSL shaders (25 sources post-S18, cached via a bounded LRU permutation cache) now cover most fixed
lighting, shadow, post-process, and RT features — the remaining structural gap is general per-user
shader synthesis, not individual lighting features. OSG 3.6.5 sits at the opposite end: deeply
battle-tested for simulation/GIS (`PagedLOD`, `osgTerrain`, `osgEarth`) but frozen on OpenGL without
a built-in PBR pipeline, while VSG replaces it with a lean, explicit Vulkan graph designed for
multi-core recording and massive paged databases.

## 2. Feature matrix

Legend: ✅ supported · ◐ partial / backend-limited · ⬜ not supported · n/a out of scope

### 2.1 Rendering backends & platforms

| Feature | OGRE 14 (≤14.6) | OGRE-Next 2.3/3.0 | OSG 3.6.5 | VSG 1.1.x | quick-3d (post-S14) | Unity 6 (URP/HDRP) | Godot 4 | Bevy 0.16 |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Vulkan | ✅ (14.6 incl. MoltenVK) | ✅ (2.3+) | ⬜ (3rd-party `osgVerse`) | ✅ (incl. MoltenVK) | ✅ (1.2 + ray-query) | ✅ | ✅ | ◐ (wgpu) |
| Direct3D 11/12 | ✅ (11) | ✅ (11) | ⬜ | ⬜ | ◐ (via opt-in `wgpu`) | ✅ | ✅ (12) | ◐ (wgpu) |
| OpenGL / GLES | ✅ (GL3+/GLES2/3) | ✅ (GL3+) | ✅ (GL ≤4.6 / GLES 2–3) | ⬜ | ◐ (WebGL2 downlevel model; SSBO caveat) | ⬜ | ✅ | ◐ (wgpu GL) |
| Native Metal | ◐ (MoltenVK) | ✅ (UMA in 3.0) | ⬜ | ◐ (MoltenVK) | ✅ (`objc2-metal`; parity sweep S17, macOS unverified on Windows) | ✅ | ✅ | ◐ (wgpu) |
| Web / WASM | ✅ (Emscripten, WebGL2) | ⬜ | ◐ (Emscripten WebGL2) | ⬜ (Vulkan-only) | ✅ (opt-in `webgpu` + `wasm_scene` viewer; `wasm_triangle` smoke demo) | ✅ WebGPU | ✅ | ✅ (WebGL2/WebGPU) |
| Android | ✅ (F-Droid sample) | ◐ | ✅ (GLES2/3) | ✅ | ✅ (NativeActivity) | ✅ | ✅ | ✅ |
| HDR display output (scRGB / FP16 swapchain) | ✅ (14.6) | ◐ (FP16 RT) | ◐ (FP16 FBOs) | ◐ (Vulkan swapchain/FBO) | ◐ (FP16 offscreen + ACES; LDR swapchain) | ✅ HDRP | ◐ | ◐ |
| Wayland | ✅ (14.3) | ◐ | ◐ (GLFW/Qt/SDL) | ✅ (native/XCB/`vsgQt`) | ✅ (winit) | ⬜ | ✅ | ✅ (winit) |
| Device-loss recovery | ◐ | ✅ (2.3) | ⬜ | ⬜ | ◐ (WebGPU hooks + `is_device_lost`) | ◐ | ◐ | ⬜ |

### 2.2 Lighting

| Feature | OGRE 14 (≤14.6) | OGRE-Next 2.3/3.0 | OSG 3.6.5 | VSG 1.1.x | quick-3d (post-S14) | Unity 6 URP | Unity 6 HDRP | Godot 4 | Bevy |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Directional light | ✅ (multiple) | ✅ (multiple) | ✅ (multiple) | ✅ (multiple) | ◐ (single, fixed; multi-dir S15 `B-131`) | ✅ | ✅ | ✅ | ✅ |
| Point lights | ✅ | ✅ | ✅ | ✅ (`PointLight`) | ✅ (16 slots, `B-084`; 128+ SSBO S16 `B-141`) | ✅ | ✅ | ✅ | ✅ |
| Spot lights (cone) | ✅ | ✅ | ✅ | ✅ (`SpotLight`) | ✅ (16-slot array, `B-084`; 128+ SSBO S16 `B-141`) | ✅ | ✅ | ✅ | ✅ |
| Rect / tube area lights | ✅ (14.1) | ✅ (LTC rect/tube) | ⬜ | ⬜ | ⬜ (planned S16 `B-155`) | ◐ baked | ✅ real-time | ✅ real-time | ⬜ |
| Multiple dynamic lights per object | ✅ | ✅ | ✅ | ✅ (`ViewDependentState`) | ✅ (16 global; Forward+ tiles per fragment) | ◐ 8/obj fwd | ✅ | ✅ | ✅ |
| Clustered / Forward+ light culling | ✅ (14.6 froxel) | ✅ (Forward3D) | ⬜ | ⬜ (forward list) | ✅ (Vulkan 16×16 tiles, `B-086`/`B-102`; Metal per-obj; 3D froxels S16 `B-147`) | ✅ Forward+ | ✅ hybrid | ✅ | ◐ |
| IBL from cubemap | ✅ (13.6) | ✅ (HLMS PBS + PCC) | ⬜ (manual GLSL) | ◐ (PBR `ShaderSet` env map) | ✅ (6-mip cosine-cone prefiltered cubemap + probe blend, `B-090`) | ✅ | ✅ | ✅ | ✅ |
| Light cookies / IES profiles | ✅ | ◐ | ⬜ | ⬜ | ⬜ | ✅ | ✅ | ◐ | ⬜ |
| Physical light units | ◐ | ◐ | ⬜ | ⬜ | ⬜ | ⬜ | ✅ | ✅ | ⬜ |
| Baked / realtime GI | ◐ (via addons) | ✅ (VCT/ICVCT, 2.3+) | ⬜ | ⬜ | ⬜ (planned S17 `B-157`) | ✅ (APV) | ✅ (DDGI) | ✅ (SDFGI) | ⬜ |

### 2.3 Shadows

| Feature | OGRE 14 (≤14.6) | OGRE-Next 2.3/3.0 | OSG 3.6.5 | VSG 1.1.x | quick-3d (post-S14) | Unity 6 URP | Unity 6 HDRP | Godot 4 | Bevy |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Directional shadow map | ✅ | ✅ | ✅ (`osgShadow`) | ✅ (`ShadowSettings`) | ✅ (2048² D32) | ✅ | ✅ | ✅ | ✅ |
| PCF filtering | ✅ | ✅ | ◐ (soft tech / GLSL) | ✅ (`SoftShadows` / PCSS) | ✅ (16-tap Poisson) | ✅ | ✅ | ✅ | ✅ |
| Cascaded shadow maps (PSSM/CSM) | ✅ (PSSM3) | ✅ (PSSM) | ✅ (PSSM) | ✅ (CSM + `ShadowMapBias`) | ✅ (3 cascades in 2D-array texture, runtime 1–3, `B-085`) | ✅ 1–4 | ✅ 1–4 | ✅ | ◐ |
| Point-light (cube) shadows | ✅ (14.4 cubemap layers) | ✅ | ⬜ (custom RTT) | ◐ (custom RTT) | ✅ (cube-array atlas, 1024²/face, 9-tap PCF, `B-089`) | ✅ | ✅ | ✅ | ◐ |
| Spot-light shadows | ✅ | ✅ | ◐ (`osgShadow`) | ✅ (`SpotLight` + `ShadowSettings`) | ✅ (1 cube-array face per light, `B-089`) | ✅ | ✅ | ✅ | ✅ |
| Ray-traced shadows | ⬜ | ⬜ | ⬜ | ◐ (`VK_KHR_ray_tracing` custom) | ✅ (Vulkan ray-query, incl. local lights in `vulkan_rt.frag`) | ⬜ | ✅ (HDRP RT) | ✅ (4.4+) | ⬜ |
| Shadow pancaking / stable cascades | ✅ (13.6) | ✅ (2.3 pancaking + depth clamp) | ⬜ | ◐ (`ShadowMapBias` normal/slope) | ◐ (texel-snapped ortho cascades, no pancaking) | ✅ | ✅ | ✅ | ◐ |
| Runtime shadow toggle | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |

### 2.4 Materials & shading

| Feature | OGRE 14 (≤14.6) | OGRE-Next 2.3/3.0 | OSG 3.6.5 | VSG 1.1.x | quick-3d (post-S14) | Unity 6 | Godot 4 | Bevy |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| PBR metallic/roughness | ✅ RTSS (13.3) | ✅ HLMS PBS | ⬜ (manual GLSL) | ✅ (PBR `ShaderSet`) | ✅ (Filament-style factors + maps; emissive/AO/unlit S15 `B-135`) | ✅ | ✅ | ✅ |
| Linear color workflow | ✅ (14.5 auto-linear) | ✅ | ◐ (opt-in sRGB) | ✅ | ✅ (linear HDR shading + `post_composite.comp` tonemap, `B-118`) | ✅ | ✅ | ✅ |
| Relaxed shader precision (`mediump` / 16-bit) | ✅ (14.5 default) | ✅ (3.0 `half` opt-in) | ◐ (GLES `mediump`) | ◐ (custom GLSL) | ⬜ (planned S15 `B-138`) | ◐ | ◐ | ⬜ |
| Runtime shader generation | ✅ RTSS | ✅ HLMS | ◐ (`ShaderGen` fixed-func) | ✅ (`#pragma(tic)` `ShaderSet` + `glslang`) | ◐ (LRU permutation cache `B-098`; hand-written GLSL/MSL) | ✅ Shader Graph | ✅ Visual Shader | ⬜ |
| Normal mapping | ✅ | ✅ | ◐ (`osgFX` / GLSL) | ✅ (PBR `ShaderSet`) | ✅ | ✅ | ✅ | ✅ |
| Parallax / relief mapping | ✅ (14 POM) | ✅ (POM) | ⬜ (custom GLSL) | ◐ (custom `ShaderSet`) | ✅ (tangent-space POM ray march, `B-093`, raster + RT) | ✅ | ✅ | ⬜ |
| Triplanar texturing | ✅ | ◐ | ⬜ | ⬜ | ⬜ | ✅ | ✅ | ◐ |
| Anisotropic texture filtering | ✅ | ✅ | ✅ (`setMaxAnisotropy`) | ✅ (`vsg::Sampler`) | ⬜ (hardcoded off; planned S15 `B-130`) | ✅ | ✅ | ✅ |
| Backface culling / double-sided materials | ✅ | ✅ | ✅ (`osg::CullFace`) | ✅ (`RasterizationState`) | ⬜ (planned S15 `B-129`) | ✅ | ✅ | ✅ |
| Clear coat / sheen / anisotropy | ◐ | ✅ (clearcoat) | ⬜ | ⬜ (custom `ShaderSet`) | ⬜ (planned S16 `B-142`) | ✅ HDRP | ◐ | ⬜ |
| Transmission / refraction | ◐ | ◐ | ⬜ | ⬜ (custom) | ⬜ (planned S16 `B-142`) | ✅ HDRP | ✅ | ⬜ |
| Decals | ◐ (addon) | ✅ (clustered decals) | ⬜ (addon/`osgEarth`) | ⬜ | ⬜ (planned S16 `B-156`) | ✅ | ✅ | ⬜ |
| Order-independent transparency | ✅ (13 weighted blended) | ◐ | ⬜ (custom multi-pass) | ⬜ (custom multi-pass) | ✅ (weighted blended OIT, RGBA16F+R16F, `B-097`/`B-117`) | ◐ | ◐ | ⬜ |
| Material LOD | ✅ (14.1) | ◐ | ◐ (`LOD`/`PagedLOD`) | ◐ (`Lod`/`PagedLOD`) | ◐ (geometry LODs via Q3D3; no shader-level LOD) | ⬜ | ⬜ | ⬜ |

### 2.5 Geometry, culling & instancing

| Feature | OGRE 14 (≤14.6) | OGRE-Next 2.3/3.0 | OSG 3.6.5 | VSG 1.1.x | quick-3d (post-S14) | Unity 6 | Godot 4 | Bevy |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Scene graph with hierarchical transforms | ✅ | ✅ (SoA `NodeMemoryManager`) | ✅ (`MatrixTransform`) | ✅ (`MatrixTransform`, fp64-friendly) | ✅ | ✅ | ✅ | ◐ (ECS parenting) |
| Frustum culling | ✅ | ✅ (SIMD SoA) | ✅ (`CullVisitor`) | ✅ (explicit `CullNode`/`CullGroup`) | ✅ (SIMD `frustum_query`) | ✅ | ✅ | ✅ |
| BVH / spatial acceleration | ◐ | ◐ | ◐ (`KdTree` raycast) | ◐ (`Intersector` / manual `CullGroup`) | ✅ (`CullBvh`) | ◐ | ◐ | ⬜ |
| Hardware instancing | ✅ (13.5 automatic) | ✅ (automatic AZDO) | ✅ (`DrawArraysInstanced`) | ✅ (`VertexDraw` instance buffers) | ✅ (manual `set_mesh_instances` + auto batches ≥8, `B-095`) | ✅ GPU instancing | ✅ | ✅ |
| Automatic batching | ✅ | ✅ (AZDO) | ◐ (RenderBin + `Optimizer`) | ◐ (`StateGroup` + `meshoptimizer`) | ✅ (material-grouped SSBO auto-batches; indirect S16 `B-143`) | ✅ SRP Batcher | ◐ | ◐ |
| Multi-draw indirect / GPU culling | ⬜ | ◐ (indirect command buffers) | ⬜ | ◐ (explicit Vulkan indirect) | ⬜ (planned S16 `B-143`) | ✅ | ◐ | ◐ |
| Mesh LOD generation | ✅ MeshLodGenerator | ◐ (v1 import / manual) | ◐ (`Simplifier` + `PagedLOD`) | ◐ (`PagedLOD`; `meshoptimizer` in `vsgXchange`) | ✅ (QEM edge collapse → 2 levels in Q3D3 cache, `B-094`) | ✅ | ✅ importer | ⬜ |
| Impostors / billboard LOD | ◐ | ◐ | ✅ (`osgSim::Impostor`) | ◐ (custom) | ⬜ | ✅ | ◐ | ⬜ |
| Occlusion culling | ◐ (addon) | ◐ (Hi-Z / portals) | ◐ (`OcclusionQueryNode`) | ⬜ | ⬜ (Hi-Z planned S16 `B-148`) | ✅ Umbra | ✅ | ⬜ |
| Mesh shaders (NV/EXT) | ✅ (14.3) | ⬜ | ⬜ | ✅ (`VK_EXT_mesh_shader`) | ⬜ | ⬜ | ⬜ | ⬜ |
| Multi-frame CPU/GPU overlap | ◐ | ✅ (AZDO) | ✅ (draw/cull threads) | ✅ (explicit cmd graphs + `OperationThreads`) | ◐ (serialized targets `B-124`; true 2-in-flight S16 `B-145`) | ✅ | ✅ | ✅ |

### 2.6 Ray tracing & reflections

| Feature | OGRE 14 (≤14.6) | OGRE-Next 2.3/3.0 | OSG 3.6.5 | VSG 1.1.x | quick-3d (post-S14) | Unity 6 HDRP | Godot 4 | Bevy |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Hardware ray tracing (RT) | ⬜ | ⬜ | ⬜ | ✅ (`VK_KHR_ray_tracing` wrappers) | ✅ (Vulkan ray-query; `vulkan_rt.frag` parity `B-118`) | ✅ | ✅ (4.4+) | ⬜ |
| Runtime RT toggle | n/a | n/a | n/a | ◐ (user `Switch`/pipeline) | ✅ | ✅ | ✅ | n/a |
| RT reflections | ⬜ | ⬜ | ⬜ | ◐ (custom RT shaders) | ✅ | ✅ | ✅ | ⬜ |
| RT shadows / AO | ⬜ | ⬜ | ⬜ | ◐ (custom RT shaders) | ✅ (shadows, incl. local lights) | ✅ | ✅ | ⬜ |
| RT GI | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ (dynamic RT bounce option S17 `B-157`) | ◐ (probe-based) | ◐ (4.5) | ⬜ |
| Screen-space reflections (SSR) | ◐ (compositor sample) | ◐ | ⬜ | ⬜ | ✅ | ◐ URP / ✅ HDRP | ✅ | ✅ |
| Planar reflections | ✅ (compositor) | ✅ | ◐ (custom RTT / `ClipNode`) | ◐ (custom `RenderGraph`) | ⬜ | ✅ | ✅ | ✅ |
| Screen-space AO (SSAO) | ◐ | ◐ (compositor) | ◐ (`osgPPU` / custom) | ⬜ (custom `RenderGraph`) | ✅ (half-res depth-based compute pass, `B-092`) | ✅ | ✅ | ◐ SSAO |
| Reflection probes (baked cubemaps) | ✅ | ✅ (PCC) | ⬜ | ⬜ (custom cubemap RTT) | ✅ (baked cube probes + prefiltered IBL, `B-087`/`B-090`; PCC S15 `B-137`) | ✅ | ✅ | ◐ |

### 2.7 Post-processing & compositor

| Feature | OGRE 14 (≤14.6) | OGRE-Next 2.3/3.0 | OSG 3.6.5 | VSG 1.1.x | quick-3d (post-S14) | Unity 6 | Godot 4 | Bevy |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Compositor / render graph | ✅ Compositor | ✅ Compositor2 | ◐ (RTT `Camera` / `osgPPU`) | ✅ (`vsg::RenderGraph`) | ✅ (ordered `PassNode` chain: Lit, SSAO, OIT, SSR, Bloom, Tonemap, UI, `B-091`) | ✅ Render Graph | ✅ | ✅ Render Graph |
| Bloom | ✅ | ✅ (HDR compositor) | ◐ (`osgPPU` / custom) | ⬜ (custom `RenderGraph`) | ✅ (threshold + downsample + separable 9-tap Gaussian, `B-092`; config S15 `B-133`) | ✅ | ✅ | ✅ |
| Tone mapping (ACES etc.) | ✅ | ✅ (ACES / Reinhard) | ◐ (custom / `osgPPU`) | ◐ (custom / PBR shader) | ✅ (Narkowicz ACES in `post_composite.comp`, `B-088`/`B-118`; AgX/Reinhard/exposure S15 `B-133`) | ✅ | ✅ | ✅ |
| HDR pipeline (FP16 intermediates) | ✅ | ✅ | ◐ (FP16 `Texture` RTT) | ◐ (explicit Vulkan FP16) | ✅ (offscreen `R16G16B16A16_SFLOAT`, `B-088`/`B-118`) | ✅ | ✅ | ✅ |
| Color grading (3D LUT) | ◐ | ◐ | ⬜ | ⬜ | ⬜ (planned S16 `B-144`) | ✅ | ✅ | ◐ |
| Depth of field | ◐ | ◐ | ◐ (`osgPPU`) | ⬜ | ⬜ (planned S16 `B-144`) | ✅ | ✅ | ◐ |
| Motion blur / TAA | ◐ / ⬜ | ◐ / ⬜ | ◐ / ⬜ (`osgPPU`) | ⬜ / ⬜ | ⬜ (motion blur planned S16 `B-144`) | ✅ | ✅ | ◐ / ⬜ |
| FXAA / SMAA | ✅ | ✅ | ◐ (custom / `osgPPU`) | ⬜ | ⬜ (FXAA planned S15 `B-136`) | ✅ | ✅ | ✅ |
| MSAA | ✅ | ✅ | ✅ | ✅ | ✅ (4x/2x/1x) | ✅ | ✅ | ✅ |
| Distance / height fog & aerial perspective | ✅ | ✅ (3.0 atmosphere + fog) | ✅ (`osg::Fog`) | ⬜ (custom shader) | ⬜ (planned S15 `B-134`) | ✅ | ✅ | ◐ |
| Volumetric fog / CSG volumes | ✅ | ◐ | ◐ (`osgVolume`) | ◐ (`vsgvolume` example) | ⬜ | ✅ HDRP | ✅ | ◐ |
| Custom user post-effects | ✅ scripts | ✅ Compositor2 | ✅ (RTT / `osgPPU`) | ✅ (`vsg::RenderGraph`) | ◐ (fixed `PassNode` ordering) | ✅ Renderer features | ✅ | ✅ |

### 2.8 Scene content, animation & tooling

| Feature | OGRE 14 (≤14.6) | OGRE-Next 2.3/3.0 | OSG 3.6.5 | VSG 1.1.x | quick-3d (post-S14) | Unity 6 | Godot 4 | Bevy |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Skeletal animation (HW + SW skinning) | ✅ (root motion 14.6) | ✅ | ✅ (`osgAnimation`) | ✅ (`Joint` / skinning) | ✅ (glTF clips, playback & 4-bone GPU LBS skinning, `B-064`/`B-096`; blending S17 `B-150`) | ✅ | ✅ | ✅ |
| Morph targets / blend shapes | ◐ | ◐ | ✅ (`MorphGeometry`) | ⬜ (custom shader) | ⬜ (planned S17 `B-158`) | ✅ | ✅ | ✅ |
| Particle systems | ✅ | ◐ (ParticleFX / ParticleFX2) | ✅ (`osgParticle`) | ⬜ (custom) | ⬜ (GPU compute particles S17 `B-152`) | ✅ | ✅ | ◐ |
| Terrain with LOD + splatting | ✅ | ✅ (Terra) | ✅ (`osgTerrain` / `osgEarth`) | ◐ (`PagedLOD` + `vsgGIS`/`vsgCs`) | ◐ (CPU heightfield + brush deform, `B-065`/`B-066`; LOD + splatting S17 `B-151`) | ✅ | ✅ | ⬜ |
| Skybox / procedural sky | ✅ | ✅ (3.0 atmosphere) | ◐ (manual / `osgEarth`) | ◐ (env map / examples) | ✅ (procedural Rayleigh/Mie + domain-warped clouds) | ✅ | ✅ | ◐ |
| Overlay text / 2D UI | ✅ Overlay + ImGui | ✅ Overlay | ✅ (`osgText` / `osgWidget`) | ✅ (`vsg::Text` + `vsgImGui`/`vsgQt`) | ◐ (overlay batch) | ✅ | ✅ | ✅ |
| Editor gizmos (grid, axes, wireframe) | ✅ (14.6 OgreBites) | ◐ | ◐ (`osgManipulator`) | ◐ (custom / `vsgImGui`) | ✅ (`add_grid` / `add_axis_gizmo` / `add_mesh_wireframe`) | ✅ | ✅ | ◐ |
| Zero-copy buffers in bindings | ✅ (14.6.4) | n/a | n/a | n/a | ◐ | n/a | n/a | n/a |
| Hot-reload of assets | ◐ | ◐ (HLMS) | ⬜ | ⬜ | ⬜ | ✅ | ✅ | ✅ |

## 3. Where quick-3d already matches or beats OGRE 14 / OGRE-Next, OSG & VSG

These are differentiators worth protecting:

1. **Hardware ray tracing with full shader parity and runtime toggle** — neither OGRE 14,
   OGRE-Next, nor OSG 3.6.5 ships a hardware RT path (VSG wraps `VK_KHR_ray_tracing` but expects
   custom RT shaders). quick-3d combines `set_ray_tracing_enabled`, `is_ray_tracing_supported`,
   BLAS/TLAS rebuild, and `vulkan_rt.frag` parity (`B-118`: local lights with RT occlusion,
   `sampler2DArray` CSM, POM, prefiltered IBL, reflection probes, and linear HDR output).
2. **Native Metal backend** — OGRE 14 and VSG reach Metal only through MoltenVK, and OSG 3.6.5
   has no Metal path; quick-3d has a first-class `objc2-metal` path alongside OGRE-Next (with
   remaining S12–S17 feature parity scheduled in S17 `B-153`).
3. **SIMD BVH frustum culling + CPU ray picking** — `CullBvh` + `frustum_query` delivers SoA
   SIMD frustum culling, incremental refits, and BVH ray-casting picking.
4. **Procedural sky with domain-warped cumulus clouds** — out-of-the-box Rayleigh/Mie sky and
   clouds without authoring external dome textures.
5. **Memory safety, panic-safe C ABI, and zero-drift codegen** — a 118-export C ABI generated by
   `genbind` with `catch_unwind` guards (`B-104`, `B-113`, `B-115`, `B-170`), verified against Python,
   .NET, Java, and Lua wrappers (plus typed [`ffi/TypeScript/quick3d.d.ts`](../../ffi/TypeScript/quick3d.d.ts)),
   avoids OGRE 14 / OSG C++ ABI breaks across minor versions and is checked automatically by
   `cargo test --test ffi_abi_smoke`.
6. **Clean build-time shader pipeline & validation discipline** — [`build.rs`](../../build.rs)
   compiles all 25 GLSL sources (`shaders/*.{vert,frag,comp}`) into `$OUT_DIR/shaders/*.spv` with
   zero tracked `.spv` files (`B-106`, `B-120`), 6 MSL libraries compile natively on macOS, and all
   23/23 non-RT WGSL shaders (`shaders/wgsl/*.wgsl`) are validated with `naga` (`ValidationFlags::all()`,
   `Capabilities::default()`), alongside 0 Vulkan validation runtime/teardown VUIDs
   (`B-101`, `B-103`, `B-117`, `B-118`) and 0 `clippy` / `cargo doc --no-deps` warnings (`B-109`,
   `B-126`).
7. **QEM mesh LODs baked into Q3D3** — automatic offline quadric edge collapse produces 2
   screen-size-selected LOD levels per mesh inside the binary cache (`B-094`).
8. **Batteries-included rendering stack vs VSG** — while VSG excels at explicit low-level control,
   `PagedLOD` streaming, `#pragma(tic)` `ShaderSet` composition, and mesh shaders, quick-3d ships
   Forward3D, local-light cube-array shadows, prefiltered IBL, reflection probes, weighted blended
   OIT, bloom, SSAO, ACES/AgX/Reinhard HDR tonemapping, and an opt-in WebGPU/WASM backend (S18,
   `--features webgpu`, minus hardware ray tracing) out of the box.

### What to borrow from OSG & VSG

- **From VSG**: `#pragma(tic)`-style composable shader snippets (reducing manual GLSL/MSL/WGSL
  duplication), `PercentageCloserSoftShadows` (PCSS) contact-hardening penumbras, explicit
  `ShadowMapBias` (normal/slope offset controls), and native binary graph serialization.
- **From OSG / VSG**: asynchronous `PagedLOD` streaming and double-precision camera-relative origin
  support if quick-3d ever targets large geospatial / CAD worlds.

## 4. Delivered in Sprints S11–S14

See [`docs/rendering-features.md`](../rendering-features.md), [`docs/asset-formats.md`](../asset-formats.md),
[`docs/backends.md`](../backends.md), and [`docs/heightfield.md`](../heightfield.md) for API usage.

| Sprint | Key deliverables |
|---|---|
| **S11** (8/8) | glTF node hierarchies (`GltfModel`, `B-077`), animation clips (`B-079`), cubic-spline/Hermite playback (`GltfAnimationPlayer`, `B-080`, `B-082`), skeletal skinning data (`B-064`), and lossy-export round-trip suite (`B-078`). |
| **S12** (19/19) | Point/spot lights (`B-084`), 3-cascade CSM (`B-085`), Forward+ 16×16 compute tile culling + Y-plane fix (`B-086`, `B-102`), reflection probes (`B-087`), FP16 HDR + ACES (`B-088`), local-light cube-array shadows (`B-089`), prefiltered 6-mip IBL (`B-090`), compositor `PassNode` chain (`B-091`), bloom + half-res SSAO (`B-092`), POM (`B-093`), QEM LOD + Q3D3 (`B-094`), auto-instancing ≥8 (`B-095`), 4-bone GPU LBS skinning (`B-096`), weighted blended OIT (`B-097`), shader permutation LRU cache (`B-098`), swapchain layout barrier fix (`B-101`). |
| **S13** (13/13) | Local-shadow teardown leak fix (`B-103`, 0 VUIDs), FFI `catch_unwind` panic safety (`B-104`), Metal split static audit (`B-105`), legacy `.spv` untracked (`B-106`), `src/backend/vulkan/` & resource modularization (`B-107`, `B-108`), `unwrap()` cleanup (`B-110`), 111-export `genbind` C ABI (`B-113`, `B-115`), 0 `clippy --lib` warnings (`B-109`), docs path sync (`B-112`), regression tests (`B-114`). |
| **S14** (13/13) | Broken `all-formats`/bench builds fixed (`B-116`), OIT `TileLightLists` descriptor fix (`B-117`), linear-HDR ACES moved to `post_composite.comp` + `vulkan_rt.frag` parity (`B-118`), `Cargo.toml` modular `include` (`B-119`), `.gitignore` + CI hard gates (`B-120`), Python/.NET/Java wrapper sync (`B-121`), decompression limits (`B-122`), 40 non-test `unwrap()`/`expect()` removed (`B-123`), `MAX_FRAMES_IN_FLIGHT` serialization documented/simplified (`B-124`), glTF + Vulkan further split (`B-125`), 0 `cargo doc --no-deps` & 0 `clippy` warnings (`B-126`), shared `FlyCameraController` (`B-127`). |

## 5. Planned Roadmap: Sprints S15–S17 (`B-129`–`B-159`)

### Sprint S15 — Active (`B-129`–`B-140`) — High-ROI quick wins & lighting foundations

See [`sprint-s15.md`](../sprints/sprint-s15.md).

| Row | Priority | Feature |
|---|:---:|---|
| B-129 | P0 | Backface culling by default (`CullModeFlags::BACK`) + `Material::double_sided` / `NONE` variant |
| B-130 | P0 | Texture anisotropic filtering by default (`sampler_anisotropy` / `max_anisotropy` + mip LOD bias) |
| B-131 | P0 | Multiple dynamic directional lights (`MAX_DIRECTIONAL_LIGHTS=4`) replacing fixed sun |
| B-132 | P1 | Full `Camera` API (orthographic mode, `set_fov`, clip planes, vertical move, getters) |
| B-133 | P1 | Exposure control, tonemapper selector (ACES/AgX/Reinhard/None), public bloom/SSAO configs |
| B-134 | P1 | Linear HDR distance & height exponential fog + aerial perspective in `post_composite.comp` |
| B-135 | P1 | `Material` emissive factor/map, glTF AO map, and `unlit` flag (legacy/Q3D3 compatible) |
| B-136 | P1 | FXAA compute anti-aliasing pass (`PostPass::Fxaa`) with runtime toggle/quality config |
| B-137 | P2 | Parallax Corrected Cubemaps (PCC) on `ReflectionProbe` via proxy AABB ray-box correction |
| B-138 | P2 | Relaxed shader precision (`mediump` / 16-bit toggle) across lit/OIT/post shaders |
| B-139 | P2 | This document: post-S14 deep dive, OGRE 14.6 + OGRE-Next 2.3/3.0 matrix, S15–S17 roadmap |
| B-140 | P2 | Focused S15 tests (Camera, Material serde, multi-dir lights, fog/tonemap/FXAA/PCC math) |

### Sprint S16 — Planned (`B-141`–`B-149`, `B-155`, `B-156`) — Clustered Forward3D, area lights, advanced PBR, AZDO

See [`sprint-s16.md`](../sprints/sprint-s16.md).

| Row | Priority | Feature |
|---|:---:|---|
| B-141 | P0 | Dynamic storage buffer for 128–1,024+ point/spot lights (depends on `B-131`) |
| B-147 | P0 | Clustered **Forward3D** froxel light culling (16×16 tiles × log Z slices, depends on `B-141`) |
| B-142 | P1 | PBR clear coat, sheen, and transmission/refraction on `Material` (depends on `B-135`) |
| B-143 | P1 | Multi-draw indirect + GPU compute frustum culling for manual & auto instancing |
| B-155 | P1 | Rect & tube area lights (`LightType::Rect`/`Tube`, LTC/representative-point, depends on `B-147`) |
| B-156 | P1 | Clustered screen-space decals fed by Forward3D grid (depends on `B-147`) |
| B-144 | P2 | 3D LUT color grading, Depth of Field bokeh, and Motion Blur compositor passes (depends on `B-133`, `B-134`) |
| B-145 | P2 | Restore true `MAX_FRAMES_IN_FLIGHT=2` overlap via double-buffered render/post targets |
| B-146 | P2 | Audit & document S15–S16 C ABI exposure in `ffi/c-abi-coverage.md` |
| B-148 | P2 | Hierarchical-Z (Hi-Z) GPU occlusion culling feeding multi-draw indirect (depends on `B-143`) |
| B-149 | P2 | S16 integration tests (Forward3D, PBR extensions, indirect, Hi-Z, LUT/DoF/motion blur) |

### Sprint S17 — Planned (`B-150`–`B-154`, `B-157`–`B-159`) — GI, animation blending/morphs, terrain, particles, Metal parity

See [`sprint-s17.md`](../sprints/sprint-s17.md).

| Row | Priority | Feature |
|---|:---:|---|
| B-150 | P1 | Animation blending, dual-clip layers, additive masks, and crossfades on `GltfAnimationPlayer` |
| B-151 | P1 | `Heightfield` chunked LOD (quadtree/geomipmap + skirts) and multi-layer texture splatting |
| B-157 | P1 | Baked/real-time GI (SH L2 irradiance probe volume / DDGI + optional RT bounce, depends on `B-137`, `B-147`) |
| B-158 | P1 | glTF morph targets / blend shapes with GPU SSBO delta accumulation (depends on `B-150`) |
| B-152 | P2 | GPU compute particle, billboard, and ribbon emitter system with indirect draw |
| B-153 | P2 | Metal backend parity sweep & `macos-latest` CI verification (S12–S17 features) |
| B-159 | P2 | S17 integration tests (GI SH, animation blending, morph targets, terrain LOD, particles) |
| B-154 | P3 | Docs sync across `rendering-features.md`, `backends.md`, `heightfield.md`, and `README.md` |

### Sprint S18 — WebGPU Backend (Shipped, `B-160`–`B-172`)

See [`sprint-s18.md`](../sprints/sprint-s18.md) and [`docs/backends.md`](../backends.md#webgpu-backend-supported--opt-in---features-webgpu).

| Area | Rows | Shipped outcome |
|---|---|---|
| Opt-in `wgpu 31` backend & modules | `B-160`, `B-162`–`B-166` | `src/backend/webgpu/` (9 modules), full S12–S17 parity minus hardware RT (`is_gi_rt_bounce_supported() == false`), device-loss hooks |
| WGSL / `naga 31` shader pipeline | `B-161` | 23/23 non-RT shaders in `shaders/wgsl/*.wgsl`, validated with `ValidationFlags::all()` / `Capabilities::default()`, `@group(0..=3)` |
| WebGL2 downlevel model & viewer | `B-167`, `B-169` | `BackendCapabilities`, `WebGpuBackendPreference`, `examples-wasm/src/scene.rs` (`wasm_scene`) + `viewer.html` (`wasm_triangle` preserved) |
| CI, FFI/TypeScript & tests | `B-168`, `B-170`, `B-171` | `ci.yml` (`wgsl-validation`, `webgpu-check`), `wasm.yml` (`wasm_scene`, 25 MiB cap, `webgpu-browser-smoke`), 118 C ABI exports, `ffi/TypeScript/quick3d.d.ts`, `tests/webgpu_parity.rs` (6/6 default, 12/12 `webgpu`) |

### Explicitly not recommended

- **D3D11/GL backends**: OGRE carries four render systems; the maintenance cost is high and
  quick-3d's Vulkan + native Metal + opt-in WebGPU/WASM stack (Sprint S18, `wgpu 31`) already covers
  its target platforms without maintaining separate native D3D11/OpenGL backends.
- **Full game-engine features** (audio, physics, scripting VM): out of scope for a renderer
  library; let Studio or host applications own these.

## Sources

- OGRE 14 — New and Noteworthy (through 14.6): <https://github.com/OGRECave/ogre/blob/master/Docs/14-Notes.md>
- OGRE 13 — New and Noteworthy: <https://github.com/OGRECave/ogre/blob/master/Docs/13-Notes.md>
- OGRE-Next (`OGRECave/ogre-next`) 2.3 *Daedalus* / 3.0 *Eris* releases & docs: <https://github.com/OGRECave/ogre-next/releases>
- OGRE README (features, backends, users): <https://github.com/OGRECave/ogre>
- OpenSceneGraph (`openscenegraph/OpenSceneGraph`) 3.6.5 release & docs: <https://github.com/openscenegraph/OpenSceneGraph>
- VulkanSceneGraph (`vsg-dev/VulkanSceneGraph`) 1.1.x releases & docs: <https://github.com/vsg-dev/VulkanSceneGraph>
- VulkanSceneGraph ecosystem (`vsgXchange`, `vsgImGui`, `vsgExamples`, `vsgGIS`, `vsgCs`): <https://github.com/vsg-dev>
- Unity 6 — Render pipeline feature comparison: <https://docs.unity.com/en-us/engine/6000.0/manual/render-pipelines/choose-a-render-pipeline/feature-comparison>
- Godot 4 — Features: <https://godotengine.org/features/>
- Bevy — Homepage: <https://bevy.org/>
