# quick-3d

Copyright (C) 2016–2026 Chris Liebert

A hardware-accelerated 3D rendering framework written in Rust, powered by **Vulkan 1.2** (`ash 0.38`) on Linux/Windows/Android, **native Apple Metal** (`objc2-metal 0.3`) on macOS, and an opt-in **WebGPU** backend (`wgpu 31` + `naga 31`) for browser `wasm32` and native desktop, with `winit 0.30`, `glam 0.25`, `frustum_query 0.1.4` SIMD culling, and `tobj 4.0` Wavefront OBJ loading.

| Windows — Vulkan 1.2 (`ash 0.38`) | macOS — Native Apple Metal (`objc2-metal`) |
| :---: | :---: |
| ![Beach Scene Overview on Windows (Vulkan 1.2)](docs/screenshots/beach_overview.png) | ![Beach Scene Overview on macOS (Apple Metal)](docs/screenshots/beach_overview_macos.png) |
| *Vulkan 4x MSAA, directional Poisson PCF shadows, SIMD BVH culling, and procedural skybox* | *Native Apple Metal (`CAMetalLayer`), 4x MSAA, directional Poisson PCF shadows, SIMD BVH culling, and procedural skybox* |

---

## Screenshots

Runtime rendering features (S12–S17: dynamic 128–1,024 light SSBO, Forward3D clustered culling, rect/tube area lights, clustered decals, cascaded & local shadows, HDR + ACES/AgX/Reinhard tonemapping, fog, FXAA, 3D LUT color grading, DoF, motion blur, PCC reflection probes, multi-draw indirect + Hi-Z occlusion culling, animation blending & morph targets, SH L2 GI probes, GPU compute particles, terrain LOD/splatting, mesh LOD + Q3D3, and automatic instancing) are documented with API details in the [rendering features guide](docs/rendering-features.md). For an up-to-date parity comparison against **OGRE 14.6** and **OGRE-Next 2.3/3.0** (plus OpenSceneGraph and VulkanSceneGraph), see the [feature deep dive](docs/research/alt-framework-feature-deep-dive.md).

| Beach Scene — Shadows & Materials | Bundled `test.bin.gz` Scene |
| :---: | :---: |
| ![Beach Scene Close-up with Directional Shadows](docs/screenshots/beach_shadows.png) | ![Bundled Test Scene with Skybox](docs/screenshots/test_scene.png) |
| *16-sample Poisson PCF directional shadows and PBR BaseColor textures* | *`test.bin.gz` (`Suzanne`, `Torus`, `Cube.001`, `Plane`) with skybox & shadows* |

### Hardware Ray Tracing & Reflections — On vs Off

Same beach scene and camera in all four frames (Vulkan 1.2, 4x MSAA, `models/scene.obj`). Toggled at runtime with `renderer.set_ray_tracing_enabled(..)` and `renderer.set_reflections_enabled(..)`.

| | Reflections Off | Reflections On |
| :--- | :---: | :---: |
| **Ray Tracing Off** | ![Ray tracing off, reflections off](docs/screenshots/rtx_off.png) | ![Ray tracing off, reflections on](docs/screenshots/reflections_on.png) |
| **Ray Tracing On** | ![Ray tracing on, reflections off](docs/screenshots/rtx_on.png) | ![Ray tracing on, reflections on](docs/screenshots/rtx_on_reflections_on.png) |

Ray tracing adds hardware ray-query lighting with contact shadows along geometric edges (fence rails, roofline, boat and chair outlines) — compare the top-left and bottom-left frames. Reflections add screen-space reflections across the water surface and reflective materials — compare the top-left and top-right frames. The bottom-right frame combines both.

---

## Features

| Feature | Status | Details |
| :--- | :---: | :--- |
| **Vulkan 1.2 Renderer (`ash 0.38`)** | Supported | Indexed vertex/index buffers, double-buffered `MAX_FRAMES_IN_FLIGHT = 2` render/post overlap (**440.0 → 470.0 FPS, +6.8%**), triple-buffered swapchain, MSAA (`4x`/`2x`/`1x`), default backface culling (`Material::double_sided`), anisotropic filtering (`SamplerConfig`), 25 build-time GLSL shaders, and `FrameUniforms` UBO (`set 0, binding 2`). |
| **Skyboxes (Procedural & Cubemap)** | Supported | Built-in procedural Rayleigh/Mie daytime sky & smooth domain-warped cumulus clouds aligned with the sun direction, plus automatic cubemap loading from `textures/skybox/` or runtime upload via `Renderer::set_skybox_cubemap_faces`. |
| **Directional Shadow Mapping** | Supported | Up to `MAX_DIRECTIONAL_LIGHTS = 4` dynamic directional lights with `D32_SFLOAT` (`2048×2048`) 1–3 cascade shadow depth pass (`VK_IMAGE_2D_ARRAY`, 16-sample Poisson disk PCF). Runtime toggle: `Renderer::set_shadows_enabled` / `set_shadow_cascades`. |
| **Local & Area Lights + Decals** | Supported | Dynamic GPU light SSBO (`DEFAULT_LIGHT_CAPACITY = 128`, up to `MAX_LIGHTS = 1024`) supporting `LightType::{Point, Spot, Rect, Tube}` area lights and clustered screen-space decals (`DecalTable`, `DecalDesc`, `DecalBlendMode`). |
| **Forward3D Clustered Light Culling** | Supported | `16×16` tiles × `Z_SLICES = 16` logarithmic depth slices (froxel grid) compute pass (`vulkan_light_cull.comp`) feeding `vulkan.frag`, `vulkan_oit.frag`, and `vulkan_rt.frag` (`Renderer::set_forward_plus_enabled`, default enabled). Metal uses per-object light lists. |
| **GPU Culling, Indirect & Hi-Z** | Supported | Multi-draw indirect + GPU compute frustum culling (`src/renderer/culling.rs`, `gpu_frustum_cull.comp`) and Hi-Z depth pyramid occlusion culling (`hiz_downsample.comp`, `CullBvh::collect_visible_with_hiz`). |
| **Scene Reflections & GI Probes** | Supported | Skybox + SSR + baked PCC reflection probes (`add_reflection_probe_with_bounds`), plus baked/real-time SH L2 GI irradiance probe volume (`quick3d::gi`, `GiProbeGrid`, `gi_probe_update.comp` + optional RT bounce `gi_probe_update_rt.comp`). |
| **Hardware Ray Tracing** | Supported (Vulkan RTX) | Runtime toggle: `Renderer::set_ray_tracing_enabled` / `is_ray_tracing_enabled` / `is_ray_tracing_supported` (default disabled). On Vulkan devices with `VK_KHR_acceleration_structure` + `VK_KHR_ray_query`, traces directional/local shadow, reflection, and optional GI bounce rays against scene BLAS/TLAS. WebGPU and Metal report unsupported. |
| **PBR Materials, Animation & Morphs** | Supported | Clearcoat/sheen/transmission/IOR, emissive/AO/unlit, `GltfAnimationPlayer` blending/layers/additive masks/crossfade, glTF morph targets (`MorphTarget`, GPU SSBO in `vulkan.vert` & shadow depth), and GPU compute particle/billboard/ribbon emitters (`quick3d::particles`, `ParticleSystem`). |
| **Post-Processing Compositor** | Supported | Linear FP16 HDR with exposure & `TonemapMode` (`Aces`/`Agx`/`Reinhard`/`None`), `BloomConfig`, `SsaoConfig`, distance/height `FogConfig`, `PostPass::Fxaa`, 3D LUT `ColorGrading`, `DepthOfField`, camera `MotionBlur`, and optional `Q3D_RELAXED_PRECISION`. |
| **Scene Graph & SIMD Frustum Culling** | Supported | Hierarchical `SceneGraph`, Welzl minimal enclosing bounding spheres, BVH (`CullBvh`), and `frustum_query 0.1.4` SIMD culling. |
| **Wavefront OBJ/MTL & Binary Cache** | Supported | `tobj 4.0` `.obj`/`.mtl` loader with `BaseColor`/heuristic texture mapping, PNG/JPEG/TGA/BMP decoding (`dbloader`), duplicate PNG `iCCP` sanitizer, `Q3D2`/`Q3D3` binary cache (`cache/*.q3d2.bin`; Q3D3 adds per-mesh LOD index buffers, legacy Q3D2 still loads), and legacy zlib-compressed `.bin.gz` scenes. |
| **Mesh LOD & Automatic Instancing** | Supported | Quadric-error-metric LOD generation (`quick3d::lod`, 2 index-only levels per mesh, screen-space selection) and automatic GPU instancing of shared-material meshes (`Renderer::set_auto_instancing_enabled`, default enabled, batches of ≥ 8). |
| **SQLite Scene/Shader Loader (Optional)** | `--features sqlite` | Optional `rusqlite` loader (`DBLoader`) for `.db` scenes and legacy `shaders.db` metadata. |
| **Asset format support** | Built-in + opt-in Cargo features | Format-by-format loader capability, limitations, sample sources, and end-to-end test instructions are documented in the [asset format matrix](docs/asset-formats.md); the glTF loader's node hierarchy and animation playback, its lack of skinning, and per-format export losses are detailed there. |
| **Language Bindings (`ffi/`)** | Supported (C, Python, Lua, Java, .NET, TypeScript) | 118-export C11 ABI ([`quick3d.h`](quick3d.h), [`quick3d.i`](quick3d.i), [coverage matrix](ffi/c-abi-coverage.md)) with [`ffi/C`](ffi/C), [`ffi/Python`](ffi/Python) (118/118), [`ffi/Lua`](ffi/Lua/README.md), [`ffi/Java`](ffi/Java) (83/118 `main`, 84/118 incl. tests), [`ffi/DotNet`](ffi/DotNet/README.md) (`NativeMethods.cs` 118/118, `Wrappers.cs` 85/118), and typed [`ffi/TypeScript/quick3d.d.ts`](ffi/TypeScript/quick3d.d.ts) declarations ([FFI guide](docs/ffi.md)). |
| **Android Vulkan Example** | Supported | `winit 0.30` + `ash 0.38` NativeActivity/GameActivity project under [`docs/examples/android/`](docs/examples/android/README.md) ([Android guide](docs/android.md)). |
| **Cross-Platform CI** | Supported | GitHub Actions workflows ([`.github/workflows/ci.yml`](.github/workflows/ci.yml), [`.github/workflows/wasm.yml`](.github/workflows/wasm.yml)) running `cargo check --examples`, headless `cargo test`, `wgsl-validation` (`naga`), `webgpu-check` matrix (Linux/Windows/macOS), downloaded asset format end-to-end coverage, and `wasm32` builds (`wasm_scene` + 25 MiB cap + `webgpu-browser-smoke`). |
| **Apple Metal Backend** | Active (S12–S17 parity sweep; macOS unverified on Windows) | Native macOS Metal backend (`MetalSurface`, default on macOS): `CAMetalLayer`, triple-buffered rings, `Depth32Float`, `RGBA8Unorm` textures, procedural & cubemap skybox, `AlphaMode::Mask`/`Blend`, **6 MSL libraries** (incl. `quick3d_lit_vertex_skinned`, `OIT_RESOLVE_MSL`, `POST_EFFECTS_MSL`), and S12–S17 `RendererBackend` hooks. macOS `rustc` build & `macos-latest` CI remain unverified on Windows. See the [backends guide](docs/backends.md#metal-backend-active-on-macos--github-23). |
| **WebGPU Backend (Opt-in)** | Supported (`--features webgpu`) | `wgpu 31` + `naga 31` + `pollster 1.0` backend (`src/backend/webgpu/`, `default = ["native-gpu"]` unchanged): 23/23 validated WGSL shaders (`shaders/wgsl/*.wgsl`), full S12–S17 parity minus hardware RT (`is_gi_rt_bounce_supported() == false`), `BackendCapabilities`, WebGL2 downlevel model, device-loss hooks, and `tests/webgpu_parity.rs` (6/6 default, 12/12 `webgpu`). See the [backends guide](docs/backends.md#webgpu-backend-supported--opt-in---features-webgpu). |
| **Heightfield Terrain** | Supported (CPU + Quadtree LOD + Splatting) | Validated row-major height grid, indexed grid mesh (`to_mesh`/`mesh`), height/normal/ray queries, brush deformation (`deform_brush_tracking`/`set_sample_tracking`), chunked quadtree/geomipmap LOD with crack-preventing skirts (`TerrainQuadtree`, `TerrainLodConfig`, `CullBvh`), and multi-layer texture splatting (`TerrainSplatMap`, `TerrainSplatLayer`). See the [Heightfield guide](docs/heightfield.md). |
| **WASM Export (`wasm32`)** | Supported (`wasm_scene` + `wasm_triangle`) | Interactive WebGPU browser viewer (`--no-default-features --features webgpu,wasm-export`, [`examples-wasm/src/scene.rs`](examples-wasm/src/scene.rs) + `examples-wasm/web/viewer.html`) plus minimal `wasm_triangle` WebGL2 smoke demo (`--features wasm-export`). See the [backends guide](docs/backends.md#wasm-export-wasm32-unknown-unknown). |

## Language Bindings (`ffi/`)

`quick-3d` exposes 118 C FFI entry points (including 7 Sprint S18 WebGPU/`BackendCapabilities` exports) and 149 `KeyCode` constants in [`quick3d.h`](quick3d.h) for non-Rust consumers (see [`docs/ffi.md`](docs/ffi.md) for build flags, SWIG details, and interactive examples, and [`ffi/c-abi-coverage.md`](ffi/c-abi-coverage.md) for the per-binding parity audit):

- **C11 ([`ffi/C`](ffi/C)):** CMake (`>= 3.16`) static or shared linking; verify with `cargo test --manifest-path ffi/C/Cargo.toml`.
- **Python 3 ([`ffi/Python`](ffi/Python)):** SWIG wrapper with automatic `ctypes` fallback (118/118); verify with `python -B ffi/Python/test.py --headless` or `cargo test --manifest-path ffi/Python/Cargo.toml`.
- **Lua / LuaJIT ([`ffi/Lua`](ffi/Lua/README.md)):** LuaJIT `ffi.cdef` or SWIG module; verify with `cargo test --manifest-path ffi/Lua/Cargo.toml`.
- **Java 25 ([`ffi/Java`](ffi/Java)):** Gradle + `AutoCloseable` wrappers + SWIG JNI (83/118 `main`, 84/118 incl. tests); verify with `cargo test --manifest-path ffi/Java/Cargo.toml`.
- **.NET 11 / C# ([`ffi/DotNet`](ffi/DotNet/README.md)):** Zero-SWIG source-generated `[LibraryImport]` P/Invoke (`NativeMethods.cs` 118/118) + `IDisposable` wrappers (`Wrappers.cs` 85/118); verify with `dotnet run --project ffi/DotNet/Quick3D.Tests`.
- **TypeScript / Browser WASM ([`ffi/TypeScript`](ffi/TypeScript/README.md)):** Typed `wasm-bindgen` declarations ([`quick3d.d.ts`](ffi/TypeScript/quick3d.d.ts)) for `WasmSceneViewer`, `BackendCapabilities`, `RenderStats`, and `WebGpuConfig`.

---

## Architecture & Module Layout

Following the post-S13 modularization, the crate is organized into focused subdirectories under `src/`, with build-time header and shader generation handled by [`build.rs`](build.rs):

```text
src/
├── lib.rs                 # Crate root: public re-exports and FFI entry points
├── assets/                # OBJ/MTL loader, optional SQLite (dbloader), multi-format importers, exporters
├── backend/
│   ├── vulkan/            # Vulkan 1.2 backend (pipelines, post, probes, shadows, swapchain, resources, textures)
│   ├── metal/             # Native macOS Metal backend (pipelines, runtime MSL shaders)
│   └── webgpu/            # Opt-in wgpu 31 backend (23 WGSL shaders, lighting, environment, post, compute)
├── ffi/                   # Generation-checked handle table and C ABI exports (platform, renderer)
├── platform/              # Camera, display/windowing, input, optional gamepad support
├── renderer/              # Renderer API, Forward+ culling, IBL, post compositor, ray tracing, types, WASM stub
└── scene/                 # Common scene/skinning types, SceneGraph, Heightfield terrain, mesh LOD, Q3D2/Q3D3 cache
```

### Build-Time Code & Shader Generation (`build.rs`)

- **SPIR-V Shaders:** [`build.rs`](build.rs) automatically discovers every `shaders/*.{vert,frag,comp}` source and compiles it targeting Vulkan 1.2 (`--target-env=vulkan1.2`) into `$OUT_DIR/shaders/*.spv`, using `glslc` (from `VULKAN_SDK` or `PATH`) with `glslangValidator` (`-V --target-env vulkan1.2`) as fallback. Pre-compiled `.spv` files do not need to be committed; the Vulkan backend embeds them via `include_bytes!(concat!(env!("OUT_DIR"), "/shaders/<name>.spv"))`.
- **WGSL Shaders (WebGPU):** All 23 non-RT shaders under `shaders/wgsl/*.wgsl` are embedded by [`src/backend/webgpu/shaders.rs`](src/backend/webgpu/shaders.rs) and validated with `naga::valid::Validator` (`cargo test --lib --features webgpu wgsl`).
- **C ABI Header:** [`build.rs`](build.rs) invokes `genbind v0.2.2` against `src/lib.rs` to write `$OUT_DIR/quick3d.h` (including `KeyCode`). After changing C exports, copy the generated header to [`quick3d.h`](quick3d.h).

*Documentation hub:* See [`docs/README.md`](docs/README.md) for the organized guide index across rendering, backends, asset formats, terrain, FFI/TypeScript bindings, and research comparisons. *Recent milestone:* Sprints `S1`–`S18` (`172/172` backlog rows) are complete, including the opt-in WebGPU/`naga` backend ([`sprint-s18.md`](docs/sprints/sprint-s18.md)) and live Vulkan E2E validation (`tests/vulkan_features_e2e.rs`, 0 validation errors).

---

## Prerequisites & Build

### Requirements

* **Rust toolchain** (Edition 2021 — tested on modern `cargo` / `rustc`)
* **macOS (Apple Metal):** macOS system Metal framework (no MoltenVK or Vulkan SDK required; MSL shaders compile at runtime via [`src/backend/metal/shaders.rs`](src/backend/metal/shaders.rs))
* **Linux / Windows / Android (Vulkan 1.2):** Vulkan 1.2 capable GPU or software ICD for running examples
* **GLSL-to-SPIR-V compiler (`glslc` or `glslangValidator`)** *(required at build time by [`build.rs`](build.rs) — installs with the Vulkan SDK, `shaderc`, or `glslang-tools`; ensure it is on `PATH` or set `VULKAN_SDK`)*
* **SQLite3 library** *(optional — only required when enabling `--features sqlite` for `rusqlite`)*

### Building and Running Tests

```bash
# Check library and example target
cargo check --examples

# Run headless unit test suite (no window required; on macOS add MTL_DEBUG_LAYER=1 to enable Metal validation)
cargo test
```

*(If building with optional features: `cargo check --features sqlite`, `cargo check --features webgpu`, or `cargo test --test webgpu_parity --features webgpu`.)*

### Headless & Agentic Visual Testing Pipeline

`quick-3d` includes a surface-less, `winit`-free rendering and visual regression pipeline ([`src/renderer/capture.rs`](src/renderer/capture.rs), [`examples/headless_capture.rs`](examples/headless_capture.rs), [`tests/headless_capture_e2e.rs`](tests/headless_capture_e2e.rs)) built for parallel E2E testing, deterministic before/after regression checks, cross-backend parity verification, and autonomous agent workflows:

1. **Offscreen Headless Backends (`Renderer::new_headless`, `Renderer::new_webgpu_headless_with_config`)**
   - **Vulkan:** Surface-less `HeadlessTarget` (`R8G8B8A8_SRGB` / `B8G8R8A8_SRGB` blit target + persistent host-visible readback staging buffer), hardware or software adapter selection (`HeadlessAdapter::{Auto, Hardware, Software}`), optional `VK_EXT_debug_utils` validation error capture, and `fixed_dt` determinism.
   - **WebGPU (`--features webgpu`):** Reuses cached offscreen `Rgba8UnormSrgb` color + readback staging buffers with `HeadlessAdapter::Software` mapping to `force_fallback_adapter`.
   - **Apple Metal (macOS):** Headless unit/visual parity runs via [`tests/metal_visual_parity.rs`](tests/metal_visual_parity.rs) (`Renderer::capture_frame` integration tracked as Phase 5 of [#48](https://github.com/chrisliebert/quick-3d/issues/48)).
2. **Deterministic Settling & Canonical Hashing (`SettlePolicy`, `CaptureOptions`)**
   - Waits on GPU fences and multi-frame readiness (`RenderReadiness`: shadow maps, SSR history, motion-blur `prev_view_proj`, and Hi-Z pyramid) rather than fixed wall-clock sleeps, skipping CPU readback during warm-up frames.
   - Enforces determinism via `fixed_dt` and `reset_temporal_state()`, and hashes decoded raw RGBA8 pixels with pure-Rust SHA-256 (`pixel_sha256` + sidecar `*.meta.json`) independent of PNG compression metadata.
3. **Two-Tier Before/After Image Comparator (`compare_images`)**
   - **`exact` tier:** Requires identical `pixel_sha256` (for same-GPU A/B regression checks and pinned software rasterizers).
   - **`tolerant` tier:** Evaluates `SSIM`, `RMSE`, `MAE`, `PSNR`, `max_channel_diff`, and `bad_pixel_ratio` (with optional mask PNGs) for cross-driver or cross-backend comparisons, emitting `diff_heatmap.png`, `side_by_side.png`, and `compare_report.json` on diff.
4. **OS-Aware Cross-Backend Parity & Agent Skills**
   - **Windows / Linux:** Agents verify **WebGPU against Vulkan** via `headless_capture parity` and `tests/headless_capture_e2e.rs`.
   - **macOS:** Agents verify **WebGPU against Apple Metal** via `tests/metal_visual_parity.rs` and WebGPU headless captures.
   - **Windowed GUI fallback ([`.agents/skills/interactive-testing/SKILL.md`](.agents/skills/interactive-testing/SKILL.md)):** Reserved exclusively for testing `winit` lifecycle, swapchain resize, focus, or OS input routing (or driving `headless_capture script` over stdin without opening a window).

```bash
# Run parallel headless E2E tests (Vulkan + WebGPU determinism, multi-shot, and Vulkan-vs-WebGPU parity)
cargo test --test headless_capture_e2e --features webgpu

# Capture a deterministic PNG + metadata sidecar on Vulkan or WebGPU
cargo run --example headless_capture --features webgpu -- shot --scene test.bin.gz --out target/e2e_captures/shot.png --meta target/e2e_captures/shot.meta.json --backend vulkan

# Compare before/after images (use --tier exact for same-GPU, --tier tolerant for cross-backend)
cargo run --example headless_capture --features webgpu -- compare before.png after.png --tier exact --diff-dir target/e2e_diffs/case

# Run single-command Vulkan vs WebGPU cross-backend parity with diff heatmap & JSON report
cargo run --example headless_capture --features webgpu -- parity --scene test.bin.gz --webgpu-adapter software --diff-dir target/e2e_diffs/parity
```

### Android (`NativeActivity` + Vulkan)

See [docs/android.md](docs/android.md) and the reference project under [docs/examples/android/](docs/examples/android/) for `cargo-ndk` setup, `winit 0.30` `AndroidApp` lifecycle integration, Vulkan validation layers, APK asset packaging (`test.bin.gz` / `.spv`), and `surface_alpha` notes.

### Rendering Backends (Vulkan / Metal / WebGPU / WASM)

See [docs/backends.md](docs/backends.md) for the rendering backend overview: Vulkan 1.2 (Linux/Windows/Android), native macOS Metal (`MetalSurface`, 6 MSL libraries, S12–S17 hooks), the opt-in **WebGPU** backend (`--features webgpu`, 23/23 `naga`-validated WGSL shaders, full S12–S17 parity minus hardware RT, WebGL2 downlevel model, device-loss callbacks), the Vulkan-vs-Metal-vs-WebGPU feature-parity matrix, browser support matrix, and static-server/Vite quickstarts for `wasm_scene` (`examples-wasm/web/viewer.html`).

### Heightfield Terrain

See [docs/heightfield.md](docs/heightfield.md) for the `quick3d::heightfield` API: construction and validation (`Heightfield::new`, `from_samples`, `HeightfieldError`), row-major sample and X/Z-plane coordinate conventions, `to_mesh`/`mesh` grid topology, `height_at`/`normal_at`/`ray_hit`/`raycast` queries that match the rendered triangulation, brush deformation (`deform_brush`, `apply_brush`, `deform_brush_with_falloff`, `HeightfieldBrushFalloff`), live `bounds`, performance limits, and the deferred physics, image-file decoding, and partial GPU upload features.

---

## Running the Example

The bundled Rust example (`examples/basic.rs`) loads `models/scene.obj` by default (or a scene path passed via CLI):

```bash
# Default beach scene (loads models/scene.obj and caches to cache/scene.obj.q3d2.bin)
cargo run --example example

# Bundled compressed binary test scene (no external models/ folder required)
cargo run --example example test.bin.gz

# Uncompressed binary or Q3D2 scene
cargo run --example example path/to/scene.bin

# SQLite database scene (requires --features sqlite)
cargo run --features sqlite --example example path/to/scene.db
```

### Interactive Controls

* **`W` / `A` / `S` / `D`** or **Arrow Keys**: Move camera forward, left, backward, right
* **`Shift`**: Sprint (2.5× camera movement speed)
* **Left Mouse Drag**: Look around (`Camera::aim`, pitch clamped to `[-1.55, 1.55]` radians)
* **`I` / `J` / `K` / `L`**: Translate the `Torus` mesh (in scenes containing `Torus`, such as `test.bin.gz`)
* **`Esc`**: Exit

### Custom Cubemap Skybox

By default, `Renderer` renders the built-in procedural daytime coastal skybox (`shaders/skybox.vert` and `shaders/skybox.frag` on Vulkan; `quick3d_skybox` in [`src/backend/metal/shaders.rs`](src/backend/metal/shaders.rs) on macOS Metal). To supply a custom cubemap instead:

1. Place six square `.png`, `.jpg`/`.jpeg`, `.tga`, or `.bmp` face textures inside `textures/skybox/` using one of the supported naming conventions:
   * `px`, `nx`, `py`, `ny`, `pz`, `nz`
   * `right`, `left`, `top`, `bottom`, `front`, `back`
   * `posx`, `negx`, `posy`, `negy`, `posz`, `negz`
2. Or upload faces programmatically in Rust via `Renderer::set_skybox_cubemap_faces(&[&px, &nx, &py, &ny, &pz, &nz], size)` (and toggle with `Renderer::set_skybox_enabled` / `Renderer::use_procedural_skybox`).

### Directional Shadows

Toggle the shadow depth pass and lit-shader shadowing at runtime without recreating the renderer:

```rust
renderer.set_shadows_enabled(false);
assert!(!renderer.is_shadows_enabled());
renderer.set_shadows_enabled(true);
```

C ABI: `renderer_set_shadows_enabled` / `renderer_is_shadows_enabled`. `RenderStats::shadow_pass_rendered` is `false` while shadows are disabled.

### Scene Reflections

Reflective materials sample the active skybox along the reflection vector and, on Vulkan, previous-frame screen-space hits. Toggle at runtime without recreating the renderer:

```rust
renderer.set_reflections_enabled(false);
assert!(!renderer.is_reflections_enabled());
renderer.set_reflections_enabled(true);
```

C ABI: `renderer_set_reflections_enabled` / `renderer_is_reflections_enabled`. `RenderStats::reflections_pass_rendered` reports whether the reflection path ran on the last frame. See [Hardware Ray Tracing & Reflections — On vs Off](#hardware-ray-tracing--reflections--on-vs-off) for a side-by-side comparison.

### Hardware Ray Tracing

Toggle Vulkan hardware ray tracing at runtime without recreating the renderer. Default is disabled. Unsupported devices and non-Vulkan backends treat enable as a no-op:

```rust
assert!(!renderer.is_ray_tracing_enabled());
if renderer.is_ray_tracing_supported() {
    renderer.set_ray_tracing_enabled(true);
    assert!(renderer.is_ray_tracing_enabled());
}
```

C ABI: `renderer_set_ray_tracing_enabled` / `renderer_is_ray_tracing_enabled` / `renderer_is_ray_tracing_supported`. `RenderStats::ray_tracing_active` is `true` when the last frame used the ray-query lit path. See [Hardware Ray Tracing & Reflections — On vs Off](#hardware-ray-tracing--reflections--on-vs-off) for a side-by-side comparison.

If modifying Vulkan GLSL shaders (`*.vert`, `*.frag`, `*.comp`) under `shaders/`, just re-run `cargo check` or `cargo build` — [`build.rs`](build.rs) tracks `shaders/` via `cargo:rerun-if-changed` and automatically recompiles every shader into `$OUT_DIR/shaders/*.spv` (using `glslc` from `VULKAN_SDK`/`PATH`, or `glslangValidator` as fallback). No committed `.spv` files are required.

---

## Example Data & Asset Sources

All example models, textures, shaders, and bundled third-party data in this repository come from the following sources:

> **Note (beach demo data):** These assets are gitignored and are **not** stored in `quick-3d` or `sdlgl3-wavefront`. See [docs/beach-scene.md](docs/beach-scene.md) and [`scripts/setup_beach_scene.py`](scripts/setup_beach_scene.py) for exact download URLs, Blender export flags, and checksum verification.

| Asset / File(s) | Description | Source & Attribution |
| :--- | :--- | :--- |
| `models/scene.obj`, `models/scene.mtl`, `textures/{bar,cloth_ball,water}/` | Coastal beach house diorama (`bar`, `ground`, `tree`, `pier`, `water`, `boat_back`, `boat_waves`, `umbrella`, `towel1`, `towel2`, `chair1`, `chair2`, `football`, `ball` + 72 PBR/diffuse textures) — **gitignored, see [docs/beach-scene.md](docs/beach-scene.md)** | Exported from `scene.blend` using **Blender 5.2.0 LTS** ([blender.org](https://www.blender.org/)). Model: **"Holiday Beach Cartoon Scene"** / **"Beach Scene Cartoon Style"** — [Open3DModel #476601](https://open3dmodel.com/3d-models/beach-scene-cartoon-style_476601.html), [Free3D #431138](https://free3d.com/3d-model/holiday-beach-cartoon-scene-431138.html), [CGTrader](https://www.cgtrader.com/3d-models/architectural/engineering/beach-house-9bcb27c9-5c45-41e1-963e-f7ab77eae1ea). *(Note: the source `scene.blend` also references [`san_giuseppe_bridge_4k.hdr`](https://polyhaven.com/a/san_giuseppe_bridge) by Greg Zaal & Rico Cilliers on Poly Haven, CC0, which is not bundled in `textures/`.)* |
| `test.bin.gz`, `ffi/Lua/models/test.obj`, `ffi/Lua/models/test.mtl` | Legacy test scene (`Plane`, `Cube.001`, `Suzanne`, `Torus` with 4 materials) | Created by Chris Liebert in **Blender v2.76** (`test.blend`, [blender.org](https://www.blender.org/)), incorporating Blender's built-in **Suzanne** monkey mesh and primitive meshes. |
| `ffi/Lua/textures/debug.png`, `ffi/Lua/textures/DEFAULT_BLANK_TEXTURE.png` | `128×128` grayscale checkerboard debug texture and `8×8` white placeholder texture | Created by Chris Liebert for `quick-3d` (`test.bin.gz` / `ffi/Lua` example assets). |
| `shaders.db` | Legacy SQLite GLSL shader table (`110`–`450`, `300 es`) | Authored by Chris Liebert (`Copyright (C) 2016 Chris Liebert` in `shaders.db` `info` table). |
| `shaders/skybox.vert`, `shaders/skybox.frag` | Procedural daytime atmospheric skybox & cloud shader | Authored for `quick-3d` using continuous domain-warped wave FBM and 2-tap directional sun cloud shading (no lattice cells or external textures required). |

### Beach Demo Data (gitignored — not in the repo)

`models/`, `textures/`, `cache/`, and `artifacts/` are listed in `.gitignore`, so `models/scene.obj`, `models/scene.mtl`, and the beach textures are **not** included when you clone this repo. Full reproducible instructions live in **[docs/beach-scene.md](docs/beach-scene.md)** and are automated by **[scripts/setup_beach_scene.py](scripts/setup_beach_scene.py)**:

```bash
# No-setup fallback (tracked, always available — no external files required)
cargo run --example example test.bin.gz

# Print exact upstream URLs (Open3DModel #476601, Free3D #431138, CGTrader)
python scripts/setup_beach_scene.py --print-sources

# Copy from an existing local checkout (e.g. sdlgl3-wavefront)
python scripts/setup_beach_scene.py --from-dir ../sdlgl3-wavefront

# Or extract a browser-downloaded archive & export its .blend via Blender
python scripts/setup_beach_scene.py --from-archive path/to/downloaded.zip

# Verify installed files, texture references, and reference SHA-256 hashes
python scripts/setup_beach_scene.py --verify
```

Once `models/scene.obj` exists, the loader caches it to `cache/scene.obj.q3d2.bin` for instant subsequent startup; deleting `cache/` is safe but forces a re-parse.

---

## License

This software is available under the **MIT License** — see [LICENSE](LICENSE).
