# Feature Deep Dive: OGRE 14 / OGRE-Next vs quick-3d, Unity 6, Godot 4, Bevy

> Status: research document. Evidence drawn from the OGRE 14 (up to 14.6) / 13 release notes,
> OGRE-Next 2.3 (*Daedalus*) and 3.0 (*Eris*) release notes and docs, the Unity 6 "Render pipeline
> feature comparison", the Godot 4 features page, and the Bevy homepage.
> The **quick-3d** column reflects `master` **post-Sprint S14** (after S11 glTF hierarchy,
> animation playback, and skeletal skinning; S12 Forward+, CSM, local-light cube-array shadows,
> prefiltered IBL, reflection probes, compositor, bloom/SSAO, POM, OIT, QEM LOD + Q3D3,
> auto-instancing, and shader permutation cache; S13 teardown/FFI/modularization/111-export C ABI;
> and S14 OIT descriptor & `post_composite` HDR ACES / `vulkan_rt.frag` parity, decompression
> limits, CI gates, and 0 clippy/doc warnings).

## 1. Why OGRE and OGRE-Next are the right benchmarks for quick-3d

OGRE 14, OGRE-Next (2.3/3.0), and quick-3d occupy the same niche: a **renderer library**, not a
game engine. None ships physics, audio, gameplay scripting, or a full editor. Each exposes a scene
graph + renderer + material system through a C++/Rust core (with scripting bindings in OGRE 14 and
quick-3d). That makes their 20+ years of rendering decisions directly transferable in a way
Unity/Godot (full engines) and Bevy (ECS-centric) are not.

Key structural comparison:

| Concern | OGRE 14 (≤14.6) | OGRE-Next 2.3 / 3.0 | quick-3d (post-S14) |
|---|---|---|---|
| Core language | C++ | C++ (data-oriented / SoA) | Rust (modular `src/{assets,backend/{vulkan,metal},ffi,platform,renderer,scene}/`) |
| Primary API | Scene-oriented C++ classes | `OgreNext` (`SceneManager`, `Item`, `Hlms`, `AbiCookie` check in 3.0) | `Renderer` / `SceneGraph` / `Camera` + 111-export C ABI (`genbind`-generated [`quick3d.h`](../../quick3d.h), `catch_unwind` guarded) |
| Scripting | Python (HighPy), Java, C# (SWIG) | C++ primarily | Python, Lua, Java, .NET (ctypes/SWIG/P-Invoke) — see [`ffi/c-abi-coverage.md`](../../ffi/c-abi-coverage.md) |
| Backends | Vulkan (incl. MoltenVK on macOS, 14.6), D3D11, GL3+, GLES2/3 | Vulkan (2.3+), D3D11, GL3+, native Metal (UMA in 3.0) | Vulkan 1.2 (ray-query), native Metal (`objc2-metal`), WASM stub (`wasm_triangle` WebGL2 demo) |
| Asset pipeline | `.mesh` serializer + Blender exporter (legacy disabled by default in 14.6) | v2 `.mesh` + `MeshManager::createByImportingV1` | OBJ/MTL, glTF (hierarchy, clips, playback, skinning), Q3D2/Q3D3 cache (with LODs), SQLite, STL/PLY/3MF export |
| Shader authoring | RTSS (runtime shader synthesis) + material scripts | HLMS (High-Level Material System: PBS / Unlit) | Hand-written GLSL/MSL; [`build.rs`](../../build.rs) compiles `shaders/*.{vert,frag,comp}` → `$OUT_DIR/shaders/*.spv` at build time (zero tracked `.spv`) |

The important architectural difference: **OGRE's RTSS and OGRE-Next's HLMS synthesize shaders per
material/feature state.** quick-3d's hand-written GLSL shaders (14 sources, cached via a bounded
LRU permutation cache) now cover most fixed lighting, shadow, post-process, and RT features — the
remaining structural gap is general per-user shader synthesis, not individual lighting features.

## 2. Feature matrix

Legend: ✅ supported · ◐ partial / backend-limited · ⬜ not supported · n/a out of scope

### 2.1 Rendering backends & platforms

| Feature | OGRE 14 (≤14.6) | OGRE-Next 2.3/3.0 | quick-3d (post-S14) | Unity 6 (URP/HDRP) | Godot 4 | Bevy 0.16 |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Vulkan | ✅ (14.6 incl. MoltenVK) | ✅ (2.3+) | ✅ (1.2 + ray-query) | ✅ | ✅ | ◐ (wgpu) |
| Direct3D 11/12 | ✅ (11) | ✅ (11) | ⬜ | ✅ | ✅ (12) | ◐ (wgpu) |
| OpenGL / GLES | ✅ (GL3+/GLES2/3) | ✅ (GL3+) | ⬜ | ⬜ | ✅ | ◐ (wgpu GL) |
| Native Metal | ◐ (MoltenVK) | ✅ (UMA in 3.0) | ✅ (`objc2-metal`; parity sweep S17) | ✅ | ✅ | ◐ (wgpu) |
| Web / WASM | ✅ (Emscripten, WebGL2) | ⬜ | ◐ (lib compiles; WebGL2 triangle demo) | ✅ WebGPU | ✅ | ✅ (WebGL2/WebGPU) |
| Android | ✅ (F-Droid sample) | ◐ | ✅ (NativeActivity) | ✅ | ✅ | ✅ |
| HDR display output (scRGB / FP16 swapchain) | ✅ (14.6) | ◐ (FP16 RT) | ◐ (FP16 offscreen + ACES; LDR swapchain) | ✅ HDRP | ◐ | ◐ |
| Wayland | ✅ (14.3) | ◐ | ✅ (winit) | ⬜ | ✅ | ✅ (winit) |
| Device-loss recovery | ◐ | ✅ (2.3) | ⬜ | ◐ | ◐ | ⬜ |

### 2.2 Lighting

| Feature | OGRE 14 (≤14.6) | OGRE-Next 2.3/3.0 | quick-3d (post-S14) | Unity 6 URP | Unity 6 HDRP | Godot 4 | Bevy |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Directional light | ✅ (multiple) | ✅ (multiple) | ◐ (single, fixed; multi-dir S15 `B-131`) | ✅ | ✅ | ✅ | ✅ |
| Point lights | ✅ | ✅ | ✅ (16 slots, `B-084`; 128+ SSBO S16 `B-141`) | ✅ | ✅ | ✅ | ✅ |
| Spot lights (cone) | ✅ | ✅ | ✅ (16-slot array, `B-084`; 128+ SSBO S16 `B-141`) | ✅ | ✅ | ✅ | ✅ |
| Rect / tube area lights | ✅ (14.1) | ✅ (LTC rect/tube) | ⬜ (planned S16 `B-155`) | ◐ baked | ✅ real-time | ✅ real-time | ⬜ |
| Multiple dynamic lights per object | ✅ | ✅ | ✅ (16 global; Forward+ tiles per fragment) | ◐ 8/obj fwd | ✅ | ✅ | ✅ |
| Clustered / Forward+ light culling | ✅ (14.6 froxel) | ✅ (Forward3D) | ✅ (Vulkan 16×16 tiles, `B-086`/`B-102`; Metal per-obj; 3D froxels S16 `B-147`) | ✅ Forward+ | ✅ hybrid | ✅ | ◐ |
| IBL from cubemap | ✅ (13.6) | ✅ (HLMS PBS + PCC) | ✅ (6-mip cosine-cone prefiltered cubemap + probe blend, `B-090`) | ✅ | ✅ | ✅ | ✅ |
| Light cookies / IES profiles | ✅ | ◐ | ⬜ | ✅ | ✅ | ◐ | ⬜ |
| Physical light units | ◐ | ◐ | ⬜ | ⬜ | ✅ | ✅ | ⬜ |
| Baked / realtime GI | ◐ (via addons) | ✅ (VCT/ICVCT, 2.3+) | ⬜ (planned S17 `B-157`) | ✅ (APV) | ✅ (DDGI) | ✅ (SDFGI) | ⬜ |

### 2.3 Shadows

| Feature | OGRE 14 (≤14.6) | OGRE-Next 2.3/3.0 | quick-3d (post-S14) | Unity 6 URP | Unity 6 HDRP | Godot 4 | Bevy |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Directional shadow map | ✅ | ✅ | ✅ (2048² D32) | ✅ | ✅ | ✅ | ✅ |
| PCF filtering | ✅ | ✅ | ✅ (16-tap Poisson) | ✅ | ✅ | ✅ | ✅ |
| Cascaded shadow maps (PSSM/CSM) | ✅ (PSSM3) | ✅ (PSSM) | ✅ (3 cascades in 2D-array texture, runtime 1–3, `B-085`) | ✅ 1–4 | ✅ 1–4 | ✅ | ◐ |
| Point-light (cube) shadows | ✅ (14.4 cubemap layers) | ✅ | ✅ (cube-array atlas, 1024²/face, 9-tap PCF, `B-089`) | ✅ | ✅ | ✅ | ◐ |
| Spot-light shadows | ✅ | ✅ | ✅ (1 cube-array face per light, `B-089`) | ✅ | ✅ | ✅ | ✅ |
| Ray-traced shadows | ⬜ | ⬜ | ✅ (Vulkan ray-query, incl. local lights in `vulkan_rt.frag`) | ⬜ | ✅ (HDRP RT) | ✅ (4.4+) | ⬜ |
| Shadow pancaking / stable cascades | ✅ (13.6) | ✅ (2.3 pancaking + depth clamp) | ◐ (texel-snapped ortho cascades, no pancaking) | ✅ | ✅ | ✅ | ◐ |
| Runtime shadow toggle | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |

### 2.4 Materials & shading

| Feature | OGRE 14 (≤14.6) | OGRE-Next 2.3/3.0 | quick-3d (post-S14) | Unity 6 | Godot 4 | Bevy |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| PBR metallic/roughness | ✅ RTSS (13.3) | ✅ HLMS PBS | ✅ (Filament-style factors + maps; emissive/AO/unlit S15 `B-135`) | ✅ | ✅ | ✅ |
| Linear color workflow | ✅ (14.5 auto-linear) | ✅ | ✅ (linear HDR shading + `post_composite.comp` tonemap, `B-118`) | ✅ | ✅ | ✅ |
| Relaxed shader precision (`mediump` / 16-bit) | ✅ (14.5 default) | ✅ (3.0 `half` opt-in) | ⬜ (planned S15 `B-138`) | ◐ | ◐ | ⬜ |
| Runtime shader generation | ✅ RTSS | ✅ HLMS | ◐ (LRU permutation cache `B-098`; hand-written GLSL/MSL) | ✅ Shader Graph | ✅ Visual Shader | ⬜ |
| Normal mapping | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Parallax / relief mapping | ✅ (14 POM) | ✅ (POM) | ✅ (tangent-space POM ray march, `B-093`, raster + RT) | ✅ | ✅ | ⬜ |
| Triplanar texturing | ✅ | ◐ | ⬜ | ✅ | ✅ | ◐ |
| Anisotropic texture filtering | ✅ | ✅ | ⬜ (hardcoded off; planned S15 `B-130`) | ✅ | ✅ | ✅ |
| Backface culling / double-sided materials | ✅ | ✅ | ⬜ (planned S15 `B-129`) | ✅ | ✅ | ✅ |
| Clear coat / sheen / anisotropy | ◐ | ✅ (clearcoat) | ⬜ (planned S16 `B-142`) | ✅ HDRP | ◐ | ⬜ |
| Transmission / refraction | ◐ | ◐ | ⬜ (planned S16 `B-142`) | ✅ HDRP | ✅ | ⬜ |
| Decals | ◐ (addon) | ✅ (clustered decals) | ⬜ (planned S16 `B-156`) | ✅ | ✅ | ⬜ |
| Order-independent transparency | ✅ (13 weighted blended) | ◐ | ✅ (weighted blended OIT, RGBA16F+R16F, `B-097`/`B-117`) | ◐ | ◐ | ⬜ |
| Material LOD | ✅ (14.1) | ◐ | ◐ (geometry LODs via Q3D3; no shader-level LOD) | ⬜ | ⬜ | ⬜ |

### 2.5 Geometry, culling & instancing

| Feature | OGRE 14 (≤14.6) | OGRE-Next 2.3/3.0 | quick-3d (post-S14) | Unity 6 | Godot 4 | Bevy |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Scene graph with hierarchical transforms | ✅ | ✅ (SoA `NodeMemoryManager`) | ✅ | ✅ | ✅ | ◐ (ECS parenting) |
| Frustum culling | ✅ | ✅ (SIMD SoA) | ✅ (SIMD `frustum_query`) | ✅ | ✅ | ✅ |
| BVH / spatial acceleration | ◐ | ◐ | ✅ (`CullBvh`) | ◐ | ◐ | ⬜ |
| Hardware instancing | ✅ (13.5 automatic) | ✅ (automatic AZDO) | ✅ (manual `set_mesh_instances` + auto batches ≥8, `B-095`) | ✅ GPU instancing | ✅ | ✅ |
| Automatic batching | ✅ | ✅ (AZDO) | ✅ (material-grouped SSBO auto-batches; indirect S16 `B-143`) | ✅ SRP Batcher | ◐ | ◐ |
| Multi-draw indirect / GPU culling | ⬜ | ◐ (indirect command buffers) | ⬜ (planned S16 `B-143`) | ✅ | ◐ | ◐ |
| Mesh LOD generation | ✅ MeshLodGenerator | ◐ (v1 import / manual) | ✅ (QEM edge collapse → 2 levels in Q3D3 cache, `B-094`) | ✅ | ✅ importer | ⬜ |
| Impostors / billboard LOD | ◐ | ◐ | ⬜ | ✅ | ◐ | ⬜ |
| Occlusion culling | ◐ (addon) | ◐ (Hi-Z / portals) | ⬜ (Hi-Z planned S16 `B-148`) | ✅ Umbra | ✅ | ⬜ |
| Mesh shaders (NV) | ✅ (14.3) | ⬜ | ⬜ | ⬜ | ⬜ | ⬜ |
| Multi-frame CPU/GPU overlap | ◐ | ✅ (AZDO) | ◐ (serialized targets `B-124`; true 2-in-flight S16 `B-145`) | ✅ | ✅ | ✅ |

### 2.6 Ray tracing & reflections

| Feature | OGRE 14 (≤14.6) | OGRE-Next 2.3/3.0 | quick-3d (post-S14) | Unity 6 HDRP | Godot 4 | Bevy |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Hardware ray tracing (RT) | ⬜ | ⬜ | ✅ (Vulkan ray-query; `vulkan_rt.frag` parity `B-118`) | ✅ | ✅ (4.4+) | ⬜ |
| Runtime RT toggle | n/a | n/a | ✅ | ✅ | ✅ | n/a |
| RT reflections | ⬜ | ⬜ | ✅ | ✅ | ✅ | ⬜ |
| RT shadows / AO | ⬜ | ⬜ | ✅ (shadows, incl. local lights) | ✅ | ✅ | ⬜ |
| RT GI | ⬜ | ⬜ | ⬜ (dynamic RT bounce option S17 `B-157`) | ◐ (probe-based) | ◐ (4.5) | ⬜ |
| Screen-space reflections (SSR) | ◐ (compositor sample) | ◐ | ✅ | ◐ URP / ✅ HDRP | ✅ | ✅ |
| Planar reflections | ✅ (compositor) | ✅ | ⬜ | ✅ | ✅ | ✅ |
| Screen-space AO (SSAO) | ◐ | ◐ (compositor) | ✅ (half-res depth-based compute pass, `B-092`) | ✅ | ✅ | ◐ SSAO |
| Reflection probes (baked cubemaps) | ✅ | ✅ (PCC) | ✅ (baked cube probes + prefiltered IBL, `B-087`/`B-090`; PCC S15 `B-137`) | ✅ | ✅ | ◐ |

### 2.7 Post-processing & compositor

| Feature | OGRE 14 (≤14.6) | OGRE-Next 2.3/3.0 | quick-3d (post-S14) | Unity 6 | Godot 4 | Bevy |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Compositor / render graph | ✅ Compositor | ✅ Compositor2 | ✅ (ordered `PassNode` chain: Lit, SSAO, OIT, SSR, Bloom, Tonemap, UI, `B-091`) | ✅ Render Graph | ✅ | ✅ Render Graph |
| Bloom | ✅ | ✅ (HDR compositor) | ✅ (threshold + downsample + separable 9-tap Gaussian, `B-092`; config S15 `B-133`) | ✅ | ✅ | ✅ |
| Tone mapping (ACES etc.) | ✅ | ✅ (ACES / Reinhard) | ✅ (Narkowicz ACES in `post_composite.comp`, `B-088`/`B-118`; AgX/Reinhard/exposure S15 `B-133`) | ✅ | ✅ | ✅ |
| HDR pipeline (FP16 intermediates) | ✅ | ✅ | ✅ (offscreen `R16G16B16A16_SFLOAT`, `B-088`/`B-118`) | ✅ | ✅ | ✅ |
| Color grading (3D LUT) | ◐ | ◐ | ⬜ (planned S16 `B-144`) | ✅ | ✅ | ◐ |
| Depth of field | ◐ | ◐ | ⬜ (planned S16 `B-144`) | ✅ | ✅ | ◐ |
| Motion blur / TAA | ◐ / ⬜ | ◐ / ⬜ | ⬜ (motion blur planned S16 `B-144`) | ✅ | ✅ | ◐ / ⬜ |
| FXAA / SMAA | ✅ | ✅ | ⬜ (FXAA planned S15 `B-136`) | ✅ | ✅ | ✅ |
| MSAA | ✅ | ✅ | ✅ (4x/2x/1x) | ✅ | ✅ | ✅ |
| Distance / height fog & aerial perspective | ✅ | ✅ (3.0 atmosphere + fog) | ⬜ (planned S15 `B-134`) | ✅ | ✅ | ◐ |
| Volumetric fog / CSG volumes | ✅ | ◐ | ⬜ | ✅ HDRP | ✅ | ◐ |
| Custom user post-effects | ✅ scripts | ✅ Compositor2 | ◐ (fixed `PassNode` ordering) | ✅ Renderer features | ✅ | ✅ |

### 2.8 Scene content, animation & tooling

| Feature | OGRE 14 (≤14.6) | OGRE-Next 2.3/3.0 | quick-3d (post-S14) | Unity 6 | Godot 4 | Bevy |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Skeletal animation (HW + SW skinning) | ✅ (root motion 14.6) | ✅ | ✅ (glTF clips, playback & 4-bone GPU LBS skinning, `B-064`/`B-096`; blending S17 `B-150`) | ✅ | ✅ | ✅ |
| Morph targets / blend shapes | ◐ | ◐ | ⬜ (planned S17 `B-158`) | ✅ | ✅ | ✅ |
| Particle systems | ✅ | ◐ (ParticleFX / ParticleFX2) | ⬜ (GPU compute particles S17 `B-152`) | ✅ | ✅ | ◐ |
| Terrain with LOD + splatting | ✅ | ✅ (Terra) | ◐ (CPU heightfield + brush deform, `B-065`/`B-066`; LOD + splatting S17 `B-151`) | ✅ | ✅ | ⬜ |
| Skybox / procedural sky | ✅ | ✅ (3.0 atmosphere) | ✅ (procedural Rayleigh/Mie + domain-warped clouds) | ✅ | ✅ | ◐ |
| Overlay text / 2D UI | ✅ Overlay + ImGui | ✅ Overlay | ◐ (overlay batch) | ✅ | ✅ | ✅ |
| Editor gizmos (grid, axes, wireframe) | ✅ (14.6 OgreBites) | ◐ | ✅ (`add_grid` / `add_axis_gizmo` / `add_mesh_wireframe`) | ✅ | ✅ | ◐ |
| Zero-copy buffers in bindings | ✅ (14.6.4) | n/a | ◐ | n/a | n/a | n/a |
| Hot-reload of assets | ◐ | ◐ (HLMS) | ⬜ | ✅ | ✅ | ✅ |

## 3. Where quick-3d already matches or beats OGRE 14 / OGRE-Next

These are differentiators worth protecting:

1. **Hardware ray tracing with full shader parity and runtime toggle** — neither OGRE 14 nor
   OGRE-Next ships a hardware RT path. quick-3d combines `set_ray_tracing_enabled`,
   `is_ray_tracing_supported`, BLAS/TLAS rebuild, and `vulkan_rt.frag` parity (`B-118`: local
   lights with RT occlusion, `sampler2DArray` CSM, POM, prefiltered IBL, reflection probes, and
   linear HDR output).
2. **Native Metal backend** — OGRE 14 reaches Metal only through MoltenVK; quick-3d has a
   first-class `objc2-metal` path alongside OGRE-Next (with remaining S12–S17 feature parity
   scheduled in S17 `B-153`).
3. **SIMD BVH frustum culling + CPU ray picking** — `CullBvh` + `frustum_query` delivers SoA
   SIMD frustum culling, incremental refits, and BVH ray-casting picking.
4. **Procedural sky with domain-warped cumulus clouds** — out-of-the-box Rayleigh/Mie sky and
   clouds without authoring external dome textures.
5. **Memory safety, panic-safe C ABI, and zero-drift codegen** — a 111-export C ABI generated by
   `genbind` with `catch_unwind` guards (`B-104`, `B-113`, `B-115`), verified against Python,
   .NET, Java, and Lua wrappers, avoids OGRE 14's C++ ABI breaks across minor versions and is
   checked automatically by `cargo test --test ffi_abi_smoke`.
6. **Clean build-time shader pipeline & validation discipline** — [`build.rs`](../../build.rs)
   compiles all 14 GLSL sources (`shaders/*.{vert,frag,comp}`) into `$OUT_DIR/shaders/*.spv` with
   zero tracked `.spv` files (`B-106`, `B-120`), 0 Vulkan validation runtime/teardown VUIDs
   (`B-101`, `B-103`, `B-117`, `B-118`), and 0 `clippy` / `cargo doc --no-deps` warnings (`B-109`,
   `B-126`).
7. **QEM mesh LODs baked into Q3D3** — automatic offline quadric edge collapse produces 2
   screen-size-selected LOD levels per mesh inside the binary cache (`B-094`).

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

### Explicitly not recommended

- **D3D11/GL backends**: OGRE carries four render systems; the maintenance cost is high and
  quick-3d's Vulkan + native Metal + WASM story already covers its target platforms. Revisit D3D12
  only if a Windows-on-integrated-GPU target emerges where Vulkan drivers are inadequate.
- **Full game-engine features** (audio, physics, scripting VM): out of scope for a renderer
  library; let Studio or host applications own these.

## Sources

- OGRE 14 — New and Noteworthy (through 14.6): <https://github.com/OGRECave/ogre/blob/master/Docs/14-Notes.md>
- OGRE 13 — New and Noteworthy: <https://github.com/OGRECave/ogre/blob/master/Docs/13-Notes.md>
- OGRE-Next (`OGRECave/ogre-next`) 2.3 *Daedalus* / 3.0 *Eris* releases & docs: <https://github.com/OGRECave/ogre-next/releases>
- OGRE README (features, backends, users): <https://github.com/OGRECave/ogre>
- Unity 6 — Render pipeline feature comparison: <https://docs.unity.com/en-us/engine/6000.0/manual/render-pipelines/choose-a-render-pipeline/feature-comparison>
- Godot 4 — Features: <https://godotengine.org/features/>
- Bevy — Homepage: <https://bevy.org/>
