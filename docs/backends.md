# Rendering Backends: Vulkan, Metal, and WebAssembly

`quick-3d` renders through the internal `RendererBackend` trait
([`src/backend/mod.rs`](../src/backend/mod.rs)) so the public `Renderer` API
(`Scene`, `Camera`, `Shader`, `RenderStats`, `SceneGraph`, `CullBvh`) can target
multiple GPU backends without changing user code.

**Status at a glance:**

| Backend | Target Platforms | Status |
| :--- | :--- | :--- |
| **Vulkan 1.2** (`ash 0.38`) | Linux, Windows, Android | **Supported** (default on Linux, Windows, Android) |
| **Apple Metal** (`objc2-metal 0.3`) | macOS (Apple Silicon / Cocoa) | **Active (Lit pass)** — default `Renderer::new` backend on macOS (`CAMetalLayer`, `Depth32Float`, `RGBA8Unorm` textures, MSL shaders, `CullBvh`/`RenderStats`); shadows, skybox, MSAA > 1, and overlays remain in progress |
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

* Triple-buffered swapchain, MSAA (`4x`/`2x`/`1x`), `D32_SFLOAT` shadow depth pass.
* `FrameUniforms` UBO at `set 0, binding 2`; GLSL SPIR-V shaders under `shaders/`.
* Procedural Rayleigh/Mie skybox plus cubemap skybox loading (`textures/skybox/`).
* SIMD BVH frustum culling (`frustum_query 0.1.4` via `CullBvh`).

See the [README](../README.md) for controls, asset formats, and shader recompilation.

---

## Metal Backend (Active on macOS — GitHub #23)

The native Apple Metal backend gives macOS first-class rendering via
`objc2-metal` / `objc2-quartz-core` / `raw-window-metal` instead of MoltenVK,
and supports external view embedding via `MetalCanvasHandle`
([`src/backend/metal.rs`](../src/backend/metal.rs)).

### Current repository state

`Renderer::new` ([`src/renderer.rs`](../src/renderer.rs)) automatically selects
`MetalSurface` on `#[cfg(target_os = "macos")]`, so `Renderer::backend_name()`
returns `"metal"` on macOS and `"vulkan"` on other native targets.
`src/lib.rs` also re-exports `MetalSurface` on macOS.

What is implemented and running on screen today:

* **Window & external surface integration (`MetalSurface`)**:
  * Standalone `winit` windows attach a `CAMetalLayer` to the AppKit `NSView`
    via `raw_window_metal::Layer::from_ns_view` and bind
    `MTLCreateSystemDefaultDevice()` (`MetalSurface::from_window` /
    `attach_from_window`).
  * External embedding via `MetalSurface::from_canvas_handle` and
    `MetalCanvasHandle { device, layer, extent }` (`id<MTLDevice>`,
    `CAMetalLayer`), plus headless/detached creation via
    `MetalSurface::new_detached`. *(Note: `Renderer::from_window_handle` /
    `Renderer::from_raw_handles` still routes to `VulkanState::new_from_raw_handles`.)*
* **Resource & command pipeline (`MetalCommandPipeline`)**:
  * `MTLCommandQueue`, shared-storage `Vertex8f32` (32-byte stride:
    `packed_float3` position/normal, `packed_float2` texcoord) and `u32` index
    buffers (synthesizing sequential indices for non-indexed meshes), plus
    per-instance `Mat4` buffers (`set_instances`).
  * Shared 288-byte `MetalFrameUniforms` buffer (`buffer(3)`: `projection`,
    `view`, `lightSpaceMatrix`, `lightPos`, `cameraPos`, and
    `cameraSpaceMatrix` keeping Y-up and remapping Z from `[-1, 1]` to `[0, 1]`)
    and per-draw `MetalDrawBlock` (`buffer(4)`: `model`, `normalCols`, `diffuse`).
  * **Depth attachment (B-057)**: `ensure_depth_attachment_for_extent` caches a
    `MTLPixelFormat::Depth32Float` `MTLTexture` (`MTLStorageMode::Private`)
    matched to the `CAMetalDrawable` pixel dimensions (recreated on resize /
    Retina scale changes), bound with `MTLDepthStencilState` (`Less`, depth
    write enabled) and `StoreAction::DontCare`.
  * **Texture sampling (B-058)**: `Renderer::new` on macOS decodes scene images
    and uploads `MTLPixelFormat::RGBA8Unorm` textures via
    `upload_texture_slot` (plus a `1×1` white fallback texture and linear-repeat
    `MTLSamplerState`), and `quick3d_lit_fragment` samples `diffuseTex`
    (`[[texture(0)]]`, `diffuseSampler [[sampler(0)]]`).
  * **`CAMetalDrawable` presentation**: `encode_presentable_frame` acquires
    `nextDrawable()`, encodes indexed lit draws, commits/waits on the
    `MTLCommandBuffer`, and calls `drawable.present()`.
* **MSL shader pipeline ([`src/backend/metal_shaders.rs`](../src/backend/metal_shaders.rs))**:
  * Compiled at runtime by the Metal framework via
    `MTLDevice::newLibraryWithSource:options:error:` (`compile_all_msl_libraries`),
    avoiding an external SPIR-V transpiler dependency.
  * `all_msl_libraries()` compiles 4 libraries: `quick3d_lit` (active in
    `render_frame`, providing textured/diffuse directional + hemisphere
    lighting), plus `quick3d_shadow_depth`, `quick3d_skybox`, and
    `quick3d_overlay` (compiled and unit-tested, not yet wired into
    `render_frame`).
* **Scene graph, `CullBvh`, and `RenderStats` parity**:
  * `MetalSurface::render_frame` syncs moved mesh transforms, refits `CullBvh`,
    performs SIMD frustum culling (`frustum_query`), plans opaque-then-blended
    draw order (`plan_metal_draw_list`), and populates `RenderStats`
    (`visible_objects`, `total_objects`, `culled_objects`, `draw_calls`,
    `visible_triangles`, `cpu_frame_ms`).
* **macOS CI**:
  * [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) runs a
    `build-and-test-macos` job (`macos-latest`) executing `cargo check --examples`
    and headless `cargo test` (including `src/backend/metal.rs` device/GPU
    tests, [`tests/metal_parity.rs`](../tests/metal_parity.rs), and
    [`tests/metal_culling_stats.rs`](../tests/metal_culling_stats.rs)).

### Remaining parity work (In progress / Planned)

* **Directional shadow depth pass**: `quick3d_shadow_depth` MSL compiles, but no
  shadow depth pass is encoded yet (`shadow_pass_rendered: false`,
  `mark_shadow_dirty()` is a no-op, and `quick3d_lit_fragment` does not sample a
  shadow map).
* **Skybox pass**: `quick3d_skybox` MSL is a gradient placeholder and is not
  encoded in `render_frame`; `set_skybox_cubemap` stores bytes on `MetalSurface`
  without binding a cubemap `MTLTexture` yet (`cubemap_dims()` returns `None`),
  and the viewport clears to a sky-blue base color (`0.38, 0.68, 0.92, 1.0`).
* **MSAA (`4x` / `2x`)**: `build_lit_pipeline` accepts a `sample_count` and
  `build_msaa_render_pass_descriptor` exists, but `render_frame` currently runs
  with `msaa_samples: 1` and renders directly to the drawable without
  multisample resolve textures.
* **Editor overlays**: `quick3d_overlay` MSL compiles, but `set_overlay_batch`,
  `clear_overlay`, and `set_selected_mesh_indices` on `MetalSurface` are stubs.
* **Full PBR & alpha-blend PSO state**: Metal's lit pass uses `Vertex8f32`
  with diffuse texture/color and directional + hemisphere lighting (rather than
  Vulkan's `VertexPbr` Cook-Torrance GGX + normal/roughness/metallic maps), and
  `plan_metal_draw_list` sorts `AlphaMode::Blend` meshes back-to-front without
  alpha-blend attachment state configured on `build_lit_pipeline` yet.

### Feature-parity matrix: Vulkan vs Metal

| Feature | Vulkan | Metal | Notes |
| :--- | :---: | :---: | :--- |
| Indexed vertex/index buffers | Supported | Supported | Metal synthesizes sequential `0..n` indices for non-indexed meshes |
| Swapchain presentation | Supported | Supported | `CAMetalLayer::nextDrawable` + `drawable.present()` |
| Depth buffer (`Depth32Float` / `D32_SFLOAT`) | Supported | Supported | B-057: drawable-sized `Depth32Float` attachment, recreated on resize |
| Diffuse texture sampling (`RGBA8Unorm`) | Supported | Supported | B-058: `upload_texture_slot` + `diffuseTex`/`diffuseSampler` + `1×1` white fallback |
| Instanced draws | Supported | Supported | Per-instance `Mat4` buffer at `buffer(1)` + identity fallback |
| SIMD BVH frustum culling (`CullBvh`) | Supported | Supported | Shared `SceneGraph` + `CullBvh` + `frustum_query` traversal |
| `RenderStats` telemetry | Supported | Supported | `visible_objects`, `total_objects`, `culled_objects`, `draw_calls`, `visible_triangles`, `cpu_frame_ms` |
| Standalone `winit` window | Supported | Supported | `Renderer::new` selects `MetalSurface::from_window` on macOS |
| Resize handling | Supported | Supported | Syncs `CAMetalLayer::setDrawableSize` and recreates depth attachment |
| PBR maps (normal / roughness / metallic, Cook-Torrance GGX) | Supported | *Planned* | Metal uses `Vertex8f32` diffuse + directional/hemisphere shading today |
| Transparency (`AlphaMode::Blend` / cutout) | Supported | *In progress* | Back-to-front draw sorting wired (`plan_metal_draw_list`); PSO blend/cutout state planned |
| MSAA (`4x`/`2x`/`1x`) | Supported | *In progress* | Runs at `1x` (`msaa_samples: 1`); `4x`/`2x` resolve targets not yet wired in `render_frame` |
| Directional shadow mapping (Poisson PCF) | Supported | *Planned* | `quick3d_shadow_depth` MSL compiles; pass not yet encoded (`shadow_pass_rendered: false`) |
| Procedural skybox | Supported | *Planned* | `quick3d_skybox` MSL placeholder compiles; pass not yet encoded |
| Cubemap skybox | Supported | *Planned* | `set_skybox_cubemap` buffers RGBA bytes; cubemap `MTLTexture` pass not yet encoded |
| Editor overlays (`OverlayBatch`) | Supported | *Planned* | `quick3d_overlay` MSL compiles; `set_overlay_batch` / selection stubs |
| Embedded surface (external handle) | Supported (`Renderer::from_window_handle`) | Supported (`MetalSurface::from_canvas_handle`) | `MetalCanvasHandle` wraps `id<MTLDevice>` + `CAMetalLayer`; `Renderer::from_window_handle` remains Vulkan |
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
  [`src/renderer_wasm.rs`](../src/renderer_wasm.rs) exposes the WASM-safe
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
| macOS | Native Metal (`MetalSurface`, default in `Renderer::new`) | Lit pass, `Depth32Float`, `RGBA8Unorm` textures, `CullBvh`, `RenderStats` active; shadows, skybox, MSAA > 1, overlays in progress |
| Web (`wasm32`) | Portable lib (`--no-default-features`) + `wasm_triangle` WebGL2 example | Full `Renderer` web backend parity **Planned** |