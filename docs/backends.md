# Rendering Backends: Vulkan, Metal, and WebAssembly

`quick-3d` renders through a backend abstraction so the same public `Renderer` API
(`Scene`, `Camera`, `Shader`, `RenderStats`, `SceneGraph`, `CullBvh`) can target
multiple GPU backends without changing user code.

**Status at a glance:**

| Backend | Target Platforms | Status |
| :--- | :--- | :--- |
| **Vulkan 1.2** (`ash 0.38`) | Linux, Windows, Android | **Supported (today)** |
| **Apple Metal** | macOS (Apple Silicon / Cocoa) | **Planned** — in-flight Sprint S4 epic (GitHub #23), not yet usable |
| **WASM export** (`wasm32`) | Web browsers | **Planned** — Sprint S4 (B-040), no build target published yet |

> Anything marked **Planned** below is roadmap, not shipped functionality. Do not
> document or depend on it as working until the corresponding backlog rows close.

---

## Vulkan Backend (Supported)

The default and only currently functional backend. It powers every example,
benchmark, and FFI binding in this repository:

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

## Metal Backend (Planned — GitHub #23 epic)

The native Apple Metal backend is being designed to give macOS first-class
support with native performance instead of relying on MoltenVK, and to enable
embedding into `native-gui-rs` (`WidgetKind::MetalCanvas` /
`MetalCanvasHandle { ns_view, ca_metal_layer, mtl_device }`).

### Current repository state

The groundwork has landed: [`src/backend/mod.rs`](../src/backend/mod.rs)
defines the internal `RendererBackend` trait and a `BackendKind::{Vulkan, Metal}`
enum, and `Renderer::backend_name()` reports the active backend
(`"vulkan"` today; `"metal"` once implemented). **No Metal pipeline, surface,
or shader code exists yet** — every item below is planned.

### Planned milestones (Sprint S4)

Tracked as backlog rows B-033…B-037; check [docs/backlog.md](backlog.md) for live status.

1. **Renderer backend abstraction** (B-033) — decouple `Renderer`'s public API
   from `VulkanState` behind the internal `RendererBackend` trait. *(Trait and
   stub shipped; Vulkan is the first implementation.)*
2. **Window & surface integration** (B-034) — standalone `winit` macOS
   `CAMetalLayer` creation via `Display`, plus external embedding through
   `MetalCanvasHandle` (`NSView` / `CAMetalLayer` / `MTLDevice`). *(Planned)*
3. **Resource & command pipeline** (B-035) — `MTLDevice`, `MTLCommandQueue`,
   `CAMetalDrawable` presentation, MSAA + depth render passes, vertex/index/
   uniform buffers, texture and cubemap uploads. *(Planned)*
4. **Shader pipeline** (B-036) — MSL shaders, or automated SPIR-V → MSL
   compilation via `naga` / `spirv-cross`, covering the lit/PBR pass, directional
   shadow depth, procedural/cubemap skybox, and editor overlays. *(Planned)*
5. **Parity & CI verification** (B-037) — `RenderStats`, `CullBvh` culling,
   shadows, skybox, MSAA, and resize handling verified on Apple Silicon, with a
   macOS Metal CI job. *(Planned)*

### Feature-parity matrix: Vulkan vs Metal

| Feature | Vulkan (today) | Metal (planned) | Planned parity vehicle |
| :--- | :---: | :---: | :--- |
| Indexed vertex/index buffers | Supported | Planned | B-035 |
| Swapchain presentation | Supported | Planned | B-035 (`CAMetalDrawable`) |
| MSAA (`4x`/`2x`/`1x`) | Supported | Planned | B-035 / B-037 |
| Directional shadow mapping (Poisson PCF) | Supported | Planned | B-036 / B-037 |
| Procedural skybox | Supported | Planned | B-036 |
| Cubemap skybox | Supported | Planned | B-035 / B-036 |
| PBR textures (BaseColor / metallic-roughness) | Supported | Planned | B-036 |
| Transparency & instancing | Supported | Planned | B-035 / B-037 |
| SIMD BVH frustum culling (`CullBvh`) | Supported | Planned | B-037 |
| `RenderStats` telemetry | Supported | Planned | B-037 |
| Editor overlays (`OverlayBatch`) | Supported | Planned | B-036 |
| Standalone `winit` window | Supported | Planned | B-034 |
| Embedded surface (external handle) | Supported (Vulkan; `Renderer::from_window_handle`) | Planned (`MetalCanvasHandle`) | B-034 |
| macOS Metal CI job | — | Planned | B-037 |

Once the parity rows close, this matrix will be updated to reflect verified
behavior; until then, treat the Metal column as roadmap only.

---

## WASM Export (Planned — B-040)

A `wasm32` web build target and example page are planned for Sprint S4
(backlog row B-040). **No WASM target is published yet** — attempting to build
the crate for `wasm32` today is not supported.

### Planned quickstart (will become accurate when B-040 lands)

The planned workflow, to be filled in when the export target exists:

```bash
# PLANNED — not yet available
# rustup target add wasm32-unknown-unknown
# wasm-pack build ...
```

Planned scope: a web rendering backend target (e.g. WebGPU/WebGL via
`wasm-bindgen`) plus an example page demonstrating scene loading, the WASM
quickstart will document exact tooling versions, build commands, and asset
packaging once B-040 is implemented. Watch [docs/backlog.md](backlog.md) for
status changes.

---

## Platform Support Summary

| Platform | Working backend today | Roadmap |
| :--- | :--- | :--- |
| Linux | Vulkan 1.2 | — |
| Windows | Vulkan 1.2 | — |
| Android | Vulkan 1.2 ([guide](android.md)) | — |
| macOS | Vulkan via MoltenVK (unofficial) | Native Metal backend (GH #23) |
| Web | Not supported | WASM export (B-040) |