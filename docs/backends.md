# Rendering Backends: Vulkan, Metal, and WebAssembly

`quick-3d` renders through the internal `RendererBackend` trait
([`src/backend/mod.rs`](../src/backend/mod.rs)) so the public `Renderer` API
(`Scene`, `Camera`, `Shader`, `RenderStats`, `SceneGraph`, `CullBvh`) can target
multiple GPU backends without changing user code.

**Status at a glance:**

| Backend | Target Platforms | Status |
| :--- | :--- | :--- |
| **Vulkan 1.2** (`ash 0.38`) | Linux, Windows, Android | **Supported** (default on Linux, Windows, Android) |
| **Apple Metal** (`objc2-metal 0.3`) | macOS (Apple Silicon / Cocoa) | **Active (Lit + Skybox + Alpha)** — default backend in `Renderer::new`, `Renderer::from_window_handle`, and `Renderer::from_raw_handles` on macOS (`CAMetalLayer`, triple-buffered rings, `Depth32Float`, `RGBA8Unorm` textures, procedural/cubemap skybox, `AlphaMode::Mask`/`Blend`, MSL shaders, `CullBvh`/`RenderStats`); shadows, MSAA > 1 resolve targets, and overlays remain in progress |
| **WASM** (`wasm32-unknown-unknown`) | Web browsers | **Supported (lib + demo)** — `quick3d` lib builds with `--no-default-features`, plus `wasm_triangle` WebGL2 example (`--features wasm-export`); full `Renderer` web backend parity is **Planned** |

> Items marked **In progress** or **Planned** below are not yet wired into the
> active render pass; do not depend on them until the corresponding parity work lands.

---

## Vulkan Backend (Supported)

The default backend on Linux, Windows, and Android. It powers the full-featured
PBR, shadow-mapping, skybox, MSAA, overlay, and FFI paths in this repository:

```bash
# Default beach scene (loads models/scene.obj, caches to cache/scene.obj.q3d2.bin)
cargo run --example example

# Bundled compressed test scene (no external models/ folder required)
cargo run --example example test.bin.gz
```

Key implementation details (all working today):

* Triple-buffered swapchain, MSAA (`4x`/`2x`/`1x`), `D32_SFLOAT` shadow depth pass, toggled with `Renderer::set_shadows_enabled` (default enabled).
* `FrameUniforms` UBO at `set 0, binding 2`; GLSL SPIR-V shaders under `shaders/`.
* Procedural Rayleigh/Mie skybox plus cubemap skybox loading (`textures/skybox/`).
* Scene reflections: skybox/environment sampling plus previous-frame SSR, toggled with `Renderer::set_reflections_enabled` (default enabled).
* Hardware ray tracing: Vulkan BLAS/TLAS + ray-query shadows/reflections, toggled with `Renderer::set_ray_tracing_enabled` (default disabled). Requires `VK_KHR_acceleration_structure` and `VK_KHR_ray_query`.
* SIMD BVH frustum culling (`frustum_query 0.1.4` via `CullBvh`).

Local lights, cascaded shadows, HDR + ACES tonemapping, reflection probes, mesh LOD, automatic instancing, and Forward+ tile light culling are documented in the [rendering features guide](rendering-features.md).

See the [README](../README.md) for controls, asset formats, and shader recompilation.

---

## Metal Backend (Active on macOS — GitHub #23)

The native Apple Metal backend gives macOS first-class rendering via
`objc2-metal` / `objc2-quartz-core` / `raw-window-metal` instead of MoltenVK,
and supports external view embedding via `MetalCanvasHandle`
([`src/backend/metal/mod.rs`](../src/backend/metal/mod.rs)).

### Current repository state

`Renderer::new`, `Renderer::from_window_handle`, and `Renderer::from_raw_handles`
([`src/renderer/mod.rs`](../src/renderer/mod.rs)) automatically select `MetalSurface` on
`#[cfg(target_os = "macos")]` (via `Renderer::build_with_metal_surface`), so
`Renderer::backend_name()` returns `"metal"` on macOS and `"vulkan"` on other
native targets. `src/lib.rs` also re-exports `MetalSurface` on macOS.

What is implemented and running on screen today:

* **Window & external surface integration (`MetalSurface`)**:
  * Standalone `winit` windows (`Renderer::new`) and external window handles
    (`Renderer::from_window_handle` / `Renderer::from_raw_handles`) attach a
    `CAMetalLayer` to the AppKit `NSView` via `raw_window_metal::Layer::from_ns_view`
    and bind `MTLCreateSystemDefaultDevice()` (`MetalSurface::from_window` /
    `attach_from_window`).
  * External Metal layer embedding via `MetalSurface::from_canvas_handle` and
    `MetalCanvasHandle { device, layer, extent }` (`id<MTLDevice>`,
    `CAMetalLayer`), plus headless/detached creation via
    `MetalSurface::new_detached`.
* **Triple-buffered command & ring pipeline (`MetalCommandPipeline`)**:
  * `MTLCommandQueue` with `METAL_FRAMES_IN_FLIGHT = 3` (`frame_ubo_ring` and
    256-byte aligned per-draw `draw_block_ring`), bounded by `in_flight_buffers`
    so the CPU only drains the oldest queued command buffer when all 3 slots
    are in flight.
  * Non-blocking presentation (`buffer.presentDrawable` + `buffer.commit`)
    paired with `CAMetalLayer::nextDrawable`.
  * Shared-storage `Vertex8f32` (32-byte stride: `packed_float3`
    position/normal, `packed_float2` texcoord) and `u32` index buffers
    (synthesizing sequential `0..n` indices for non-indexed meshes), plus
    per-instance `Mat4` buffers (`set_instances` / `buffer(1)`).
  * 384-byte `MetalFrameUniforms` (`buffer(3)`: `projection`, `view`,
    `lightSpaceMatrix`, `lightPos`, `cameraPos`, `cameraSpaceMatrix` keeping
    Y-up and remapping Z from `[-1, 1]` to `[0, 1]`, plus reflection params,
    viewport, and inverse view-projection) and `MetalDrawBlock`
    (`buffer(4)`: `model`, `normalCols`, `diffuse`, plus packed alpha/cutout
    parameters in `normalCols[3]`).
* **Zero-allocation frame planning & state deduplication**:
  * `MetalSurface::render_frame` reuses per-surface scratch buffers
    (`CullScratch`, visible/opaque/blended/draw lists), sorts opaque draws by
    `texture_index`, and skips redundant `MTLRenderCommandEncoder` vertex,
    instance, and fragment texture bindings.
* **Depth attachment**:
  * `ensure_depth_attachment_for_extent` caches a `MTLPixelFormat::Depth32Float`
    `MTLTexture` (`MTLStorageMode::Private`) matched to the `CAMetalDrawable`
    pixel dimensions (recreated on resize / Retina scale changes), bound with
    `MTLDepthStencilState` (`Less`, depth write enabled) and
    `StoreAction::DontCare` (`build_msaa_render_pass_descriptor` also binds
    the depth attachment when constructing MSAA pass descriptors).
* **Texture sampling**:
  * `Renderer::build_with_metal_surface` decodes scene images in parallel and
    uploads `MTLPixelFormat::RGBA8Unorm` textures via `upload_texture_slot`
    (plus a `1×1` white fallback texture and linear-repeat `MTLSamplerState`),
    sampled in `quick3d_lit_fragment` using FP16 (`half4`) math.
* **Transparency (`AlphaMode::Mask` & `AlphaMode::Blend`)**:
  * `AlphaMode::Mask` performs fragment alpha cutout (`discard_fragment()`).
  * `AlphaMode::Blend` draws back-to-front after opaque meshes and the skybox
    using `lit_blend_pipeline_states` and `blend_depth_stencil` (`Less`,
    depth write disabled).
* **Skybox pass (Procedural & Cubemap)**:
  * `Renderer::build_with_metal_surface` loads cubemap faces from
    `textures/skybox/` (`set_skybox_cubemap`) or activates the procedural
    atmospheric skybox (`use_procedural_skybox`), and respects
    `Renderer::set_skybox_cubemap_faces` and `Renderer::set_skybox_enabled`.
  * `quick3d_skybox` renders after opaque meshes and before blended draws with
    `LessEqual` depth test (`depthWrite = false`) and `clipPos.xyww` early-Z
    rejection, matching Vulkan's Rayleigh/Mie sky, domain-warped FBM clouds,
    and `texturecube<half>` cubemap sampling.
* **MSL shader pipeline ([`src/backend/metal/shaders.rs`](../src/backend/metal/shaders.rs))**:
  * Compiled at runtime by the Metal framework via
    `MTLDevice::newLibraryWithSource:options:error:` (`compile_all_msl_libraries`),
    avoiding MoltenVK or external SPIR-V transpiler dependencies.
  * `all_msl_libraries()` compiles 4 libraries: `quick3d_lit` and
    `quick3d_skybox` (both active in `render_frame`), plus
    `quick3d_shadow_depth` and `quick3d_overlay` (compiled and unit-tested,
    not yet wired into `render_frame`).
* **Scene graph, `CullBvh`, and `RenderStats` parity**:
  * `MetalSurface::render_frame` syncs moved mesh matrices, refits `CullBvh`,
    performs SIMD frustum culling (`frustum_query`), and populates `RenderStats`
    (`visible_objects`, `total_objects`, `culled_objects`, `draw_calls`,
    `visible_triangles`, `cpu_frame_ms`).
* **macOS validation, tests & CI**:
  * Headless GPU and offscreen visual-parity tests run via `cargo test`
    (`src/backend/metal/mod.rs`, [`tests/metal_parity.rs`](../tests/metal_parity.rs),
    [`tests/metal_culling_stats.rs`](../tests/metal_culling_stats.rs), and
    [`tests/metal_visual_parity.rs`](../tests/metal_visual_parity.rs)).
  * Enable Apple's Metal API validation layer locally with
    `MTL_DEBUG_LAYER=1 cargo test` or `MTL_DEBUG_LAYER=1 cargo run --example example`.
  * [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) runs a
    `build-and-test-macos` job (`macos-latest`) executing `cargo check --examples`
    and headless `cargo test`.

### Remaining parity work (In progress / Planned)

* **Directional shadow depth pass**: `quick3d_shadow_depth` MSL compiles, but no
  shadow depth pass is encoded yet (`shadow_pass_rendered: false`,
  `mark_shadow_dirty()` is a no-op, and `quick3d_lit_fragment` does not sample a
  shadow map).
* **MSAA (`4x` / `2x`)**: `build_lit_pipeline` and
  `build_msaa_render_pass_descriptor` support multisample descriptors, but
  `render_frame` currently runs at `msaa_samples: 1` without multisample resolve
  textures.
* **Editor overlays**: `quick3d_overlay` MSL compiles (`packed_float3`,
  column-major `viewProj`), but `set_overlay_batch`, `clear_overlay`, and
  `set_selected_mesh_indices` on `MetalSurface` are stubs.
* **Full PBR maps**: Metal's lit pass uses `Vertex8f32` with diffuse
  texture/color, opacity/cutout, and directional + hemisphere lighting rather
  than Vulkan's `VertexPbr` Cook-Torrance GGX + normal/roughness/metallic maps.

### Feature-parity matrix: Vulkan vs Metal

| Feature | Vulkan | Metal | Notes |
| :--- | :---: | :---: | :--- |
| Indexed vertex/index buffers | Supported | Supported | Metal synthesizes sequential `0..n` indices for non-indexed meshes |
| Swapchain presentation | Supported | Supported | Triple-buffered rings + `CAMetalLayer::nextDrawable` + `presentDrawable` |
| Depth buffer (`Depth32Float` / `D32_SFLOAT`) | Supported | Supported | Drawable-sized `Depth32Float` attachment, recreated on resize |
| Diffuse texture sampling (`RGBA8Unorm`) | Supported | Supported | `upload_texture_slot` + `diffuseTex`/`diffuseSampler` + `1×1` white fallback |
| Transparency (`AlphaMode::Mask` / `Blend`) | Supported | Supported | `discard_fragment()` cutout + back-to-front `lit_blend_pipeline_states` |
| Procedural skybox | Supported | Supported | Rayleigh/Mie + domain-warped clouds (`quick3d_skybox`) with early-Z depth |
| Cubemap skybox | Supported | Supported | Loads `textures/skybox/` or `Renderer::set_skybox_cubemap_faces` via `texturecube<half>` |
| Scene reflections (skybox + SSR) | Supported | Partial | Vulkan: skybox/cubemap sampling + previous-frame SSR. Metal: skybox/environment sampling and the same runtime toggle; SSR history capture is still in progress. WASM: API/stats only |
| Hardware ray tracing (ray query) | Supported | Unsupported | Vulkan RTX path with runtime toggle (`set_ray_tracing_enabled`, default off). Metal/WASM report unsupported and keep raster rendering |
| Instanced draws | Supported | Supported | Per-instance `Mat4` buffer at `buffer(1)` + identity fallback |
| SIMD BVH frustum culling (`CullBvh`) | Supported | Supported | Shared `SceneGraph` + `CullBvh` + `frustum_query` traversal |
| `RenderStats` telemetry | Supported | Supported | `visible_objects`, `total_objects`, `culled_objects`, `draw_calls`, `visible_triangles`, `cpu_frame_ms` |
| Standalone `winit` window | Supported | Supported | `Renderer::new` selects `MetalSurface::from_window` on macOS |
| Embedded surface (external handle) | Supported (`Renderer::from_window_handle`) | Supported (`Renderer::from_window_handle` / `from_raw_handles` / `MetalSurface::from_canvas_handle`) | `Renderer::from_window_handle`/`from_raw_handles` share `build_with_metal_surface`; `MetalCanvasHandle` wraps `id<MTLDevice>` + `CAMetalLayer` |
| Resize handling | Supported | Supported | Syncs `CAMetalLayer::setDrawableSize` and recreates depth attachment |
| PBR maps (normal / roughness / metallic, Cook-Torrance GGX) | Supported | *Planned* | Metal uses `Vertex8f32` diffuse + directional/hemisphere shading today |
| MSAA (`4x`/`2x`/`1x`) | Supported | *In progress* | Runs at `1x` (`msaa_samples: 1`); `4x`/`2x` resolve targets not yet wired in `render_frame` |
| Directional shadow mapping (Poisson PCF) | Supported | *Planned* | `quick3d_shadow_depth` MSL compiles; pass not yet encoded (`shadow_pass_rendered: false`) |
| Editor overlays (`OverlayBatch`) | Supported | *Planned* | `quick3d_overlay` MSL compiles; `set_overlay_batch` / selection stubs |
| CI job | Supported (Ubuntu, Windows) | Supported (`macos-latest`) | Headless `cargo check --examples` + `cargo test` in `.github/workflows/ci.yml` |

---

## WASM Export (`wasm32-unknown-unknown`)

`quick-3d` builds for `wasm32-unknown-unknown` and ships a working browser
example (`wasm_triangle` under [`examples-wasm/`](../examples-wasm/Cargo.toml)),
built and verified by [`.github/workflows/wasm.yml`](../.github/workflows/wasm.yml).

### How `wasm32` feature gating works

* [`Cargo.toml`](../Cargo.toml) gates the native Vulkan/windowing stack
  (`ash`, `ash-window`, `winit`, `raw-window-handle`) behind the default
  `native-gpu` feature. Passing `--no-default-features` excludes them from the
  `wasm32` dependency graph.
* Portable CPU-side modules (`camera`, `common`, `dbloader`, `objloader`,
  `scene`, `scenegraph`, `shader`) compile on `wasm32`, and
  [`src/renderer/wasm.rs`](../src/renderer/wasm.rs) exposes the WASM-safe
  `renderer` types (`OverlayBatch`, `RenderStats`, `RendererError`,
  `fit_directional_shadow_matrix`).
* Enabling `--features wasm-export` pulls in `wasm-bindgen`, `js-sys`,
  `web-sys`, and `console_error_panic_hook` for the `wasm_triangle` `cdylib`
  example ([`examples-wasm/src/lib.rs`](../examples-wasm/src/lib.rs)).

### Quickstart

```bash
# Install the Rust wasm32 target and wasm-bindgen CLI (once)
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version "^0.2" --locked

# 1. Check the portable quick-3d library for wasm32
cargo check --lib --target wasm32-unknown-unknown --no-default-features

# 2. Build the wasm_triangle example and generate JS/WASM bindings
cargo build --example wasm_triangle --release --target wasm32-unknown-unknown --features wasm-export --no-default-features
mkdir -p examples-wasm/web/pkg
wasm-bindgen target/wasm32-unknown-unknown/release/examples/wasm_triangle.wasm --target web --out-dir examples-wasm/web/pkg

# 3. Serve examples-wasm/web/ over any static HTTP server and open index.html
python3 -m http.server --directory examples-wasm/web 8080
```

Alternatively, `examples-wasm/` can be built as a standalone crate:
`cd examples-wasm && cargo build --release --target wasm32-unknown-unknown`.

### Planned WASM work

[`examples-wasm/src/lib.rs`](../examples-wasm/src/lib.rs) currently exercises
`quick3d::camera::Camera` and `glam` while drawing a triangle with
`WebGl2RenderingContext`, and `display` / `input` / `renderer` / C FFI symbols
are `#[cfg(not(target_arch = "wasm32"))]`. Full `Renderer` WebGPU/WebGL2 backend
parity remains **Planned**.

---

## Platform Support Summary

| Platform | Working backend today | Notes / Roadmap |
| :--- | :--- | :--- |
| Linux | Vulkan 1.2 | Full feature set |
| Windows | Vulkan 1.2 | Full feature set |
| Android | Vulkan 1.2 ([guide](android.md)) | Full feature set |
| macOS | Native Metal (`MetalSurface`, default in `Renderer::new` / `from_window_handle` / `from_raw_handles`) | Lit pass, triple-buffered rings, `Depth32Float`, `RGBA8Unorm` textures, procedural/cubemap skybox, `AlphaMode::Mask`/`Blend`, `CullBvh`, `RenderStats` active; shadows, MSAA > 1, overlays in progress |
| Web (`wasm32`) | Portable lib (`--no-default-features`) + `wasm_triangle` WebGL2 example | Full `Renderer` web backend parity **Planned** |