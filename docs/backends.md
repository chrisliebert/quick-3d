# Rendering Backends: Vulkan, Metal, WebGPU, and WebAssembly

`quick-3d` renders through the internal `RendererBackend` trait
([`src/backend/mod.rs`](../src/backend/mod.rs)) so the public `Renderer` API
(`Scene`, `Camera`, `Shader`, `RenderStats`, `SceneGraph`, `CullBvh`) can target
multiple GPU backends without changing user code.

**Status at a glance:**

| Backend | Target Platforms | Status |
| :--- | :--- | :--- |
| **Vulkan 1.2** (`ash 0.38`) | Linux, Windows, Android | **Supported** (default on Linux, Windows, Android) — full S12–S17 pipeline incl. Forward3D, indirect/Hi-Z culling, `MAX_FRAMES_IN_FLIGHT = 2` overlap, GI probes, morph targets, GPU particles, and optional hardware ray tracing (`VK_KHR_ray_query`) |
| **Apple Metal** (`objc2-metal 0.3`) | macOS (Apple Silicon / Cocoa) | **Active (S12–S17 parity sweep landed; macOS unverified on Windows)** — default backend on macOS (`CAMetalLayer`, triple-buffered rings, `Depth32Float`, `RGBA8Unorm` textures, procedural/cubemap skybox, `AlphaMode::Mask`/`Blend`, 6 MSL libraries incl. `quick3d_lit_vertex_skinned`, `OIT_RESOLVE_MSL`, `POST_EFFECTS_MSL`, and `RendererBackend` hooks for S12–S17 configs); **macOS `rustc` compilation & `macos-latest` CI execution remain unverified on Windows** |
| **WebGPU** (`wgpu 31`, `naga 31`) | Web browsers (`wasm32`) & native (Vulkan/DX12/Metal via `wgpu`) | **Supported (opt-in `--features webgpu`)** — full S12–S17 parity **minus hardware ray tracing** (`is_gi_rt_bounce_supported() == false`), 23/23 `naga`-validated WGSL shaders, WebGL2 downlevel capability model, device-loss hooks, interactive `wasm_scene` browser viewer, and `tests/webgpu_parity.rs` |
| **WASM** (`wasm32-unknown-unknown`) | Web browsers | **Supported (lib + `wasm_scene` WebGPU viewer + `wasm_triangle` smoke demo)** — portable lib builds with `--no-default-features`; interactive WebGPU viewer builds with `--no-default-features --features webgpu,wasm-export`; minimal `wasm_triangle` WebGL2 smoke demo stays intact (`--features wasm-export`) |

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

* **True double-buffered frame overlap (`MAX_FRAMES_IN_FLIGHT = 2`, `B-145`)**: per-frame render and post targets (HDR color, depth, SSAO, bloom, and scratch buffers) are double-buffered instead of draining all `in_flight_fences` every frame (**440.0 → 470.0 FPS**, **+6.8%** measured on `rtx_compare.exe`).
* Triple-buffered swapchain, MSAA (`4x`/`2x`/`1x`), `D32_SFLOAT` cascaded shadow depth pass (1–3 cascades) plus local-light cube-array shadows, toggled with `Renderer::set_shadows_enabled` and `Renderer::set_local_light_shadows_enabled`.
* Default backface culling (`vk::CullModeFlags::BACK`, with `NONE` pipeline variant for cutout/transparent/`Material::double_sided` meshes) and configurable anisotropic filtering (`SamplerConfig`, queried `max_anisotropy` + mip LOD bias).
* `FrameUniforms` UBO (`set 0, binding 2`) supporting up to `MAX_DIRECTIONAL_LIGHTS = 4` dynamic directional lights; **25 GLSL SPIR-V shaders** under `shaders/` compiled at build time by [`build.rs`](../build.rs).
* **Forward3D clustered culling & dynamic SSBOs (`B-141`, `B-147`, `B-155`, `B-156`)**: dynamic light storage buffer (`DEFAULT_LIGHT_CAPACITY = 128`, scalable to `MAX_LIGHTS = 1024`) supporting point, spot, rect, and tube area lights (`LightType`), plus clustered screen-space decals (`DecalTable`, `DecalDesc`, `DecalBlendMode`). `shaders/vulkan_light_cull.comp` culls into `16×16` tiles × `Z_SLICES = 16` logarithmic depth slices feeding `vulkan.frag`, `vulkan_oit.frag`, and `vulkan_rt.frag`.
* **Multi-draw indirect & Hi-Z occlusion culling (`B-143`, `B-148`)**: [`src/renderer/culling.rs`](../src/renderer/culling.rs) + `shaders/gpu_frustum_cull.comp` emit `VkDrawIndexedIndirectCommand` + atomic draw count (`cmd_draw_indexed_indirect_count` where supported with fallback), paired with previous-frame depth pyramid mip generation in `shaders/hiz_downsample.comp` and `CullBvh::collect_visible_with_hiz`.
* **Morph targets (`B-158`)**: GPU SSBO delta accumulation in both `shaders/vulkan.vert` and `shaders/vulkan_shadow_depth.vert` (`set_mesh_morph_targets`, `set_morph_weights`).
* **GI probe volume (`B-157`)**: SH L2 irradiance grid ([`src/renderer/gi.rs`](../src/renderer/gi.rs), `GiProbeGrid`) updated by `shaders/gi_probe_update.comp`, with optional `shaders/gi_probe_update_rt.comp` ray-query dynamic bounce updates when RT is supported.
* **GPU compute particles (`B-152`)**: emit/update compute pass ([`src/renderer/particles.rs`](../src/renderer/particles.rs), `shaders/particle_update.comp`), indirect draw, and `shaders/particle.vert`/`particle.frag` billboard/ribbon rendering with alpha/OIT blending.
* **Compositor & post-processing (`B-133`, `B-134`, `B-136`, `B-138`, `B-144`)**: FP16 linear HDR target, exposure & `TonemapMode` (`Aces`/`Agx`/`Reinhard`/`None`), `BloomConfig`, `SsaoConfig`, linear HDR distance/height `FogConfig`, `PostPass::Fxaa` (`fxaa.comp`), `PostPass::ColorGrading` (`post_lut.comp`), `PostPass::DepthOfField` (`post_dof.comp`), `PostPass::MotionBlur` (`post_motion_blur.comp`), and optional `Q3D_RELAXED_PRECISION` (`ShaderPrecision::Relaxed`).
* Procedural Rayleigh/Mie skybox plus cubemap skybox loading (`textures/skybox/`), baked PCC reflection probes (`add_reflection_probe_with_bounds`), and SSR reflections.
* Hardware ray tracing: Vulkan BLAS/TLAS + ray-query shadows/reflections/RT bounce GI, toggled with `Renderer::set_ray_tracing_enabled` (default disabled). Requires `VK_KHR_acceleration_structure` and `VK_KHR_ray_query`.
* SIMD BVH frustum culling (`frustum_query 0.1.4` via `CullBvh`).

All S12–S17 runtime APIs are documented in the [rendering features guide](rendering-features.md).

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
  * Following the Sprint S17 parity sweep (`B-153`), `all_msl_libraries()` compiles **6 MSL libraries**:
    `quick3d_lit` (including `quick3d_lit_vertex_skinned` for 4-bone GPU skeletal skinning),
    `quick3d_shadow_depth`, `quick3d_skybox`, `quick3d_overlay`,
    `quick3d_oit` (`OIT_RESOLVE_MSL`), and `quick3d_post_effects` (`POST_EFFECTS_MSL` for bloom/SSAO/post compute).
* **S12–S17 `RendererBackend` parity hooks ([`src/backend/metal/mod.rs`](../src/backend/metal/mod.rs))**:
  * `MetalSurface` implements the runtime configuration hooks for Forward+/Forward3D (`set_forward_plus_enabled`), local-light shadows (`set_local_light_shadows_enabled`), OIT (`set_oit_enabled`), tonemapping/exposure (`set_tonemapping_enabled`, `set_tonemap_mode`, `set_exposure`), post configs (`set_bloom_config`, `set_ssao_config`, `set_fog_config`, `set_fxaa_config`, `set_lut_config`, `set_dof_config`, `set_motion_blur_config`), multi-directional lights (`add_directional_light`), reflection probes (`add_reflection_probe`), decals (`add_decal`), GPU skinning (`set_skin_palette`), morph targets (`set_mesh_morph_targets`, `set_morph_weights`), GI probes (`set_gi_grid_config`, `set_gi_enabled`, `set_gi_intensity`), and particles (`set_particle_emitter_config`, `set_particles_enabled`).
  * **Verification caveat:** Because Sprint S15–S17 development ran on a Windows host, **macOS `rustc` compilation of `src/backend/metal/` and `macos-latest` GitHub Actions CI execution remain unverified on Windows.** Re-verify with `MTL_DEBUG_LAYER=1 cargo test` on macOS or check the `build-and-test-macos` CI job before releasing macOS changes.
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

### Feature-parity matrix: Vulkan vs Metal vs WebGPU

| Feature | Vulkan | Metal | WebGPU (`--features webgpu`) | Notes |
| :--- | :---: | :---: | :---: | :--- |
| Indexed vertex/index buffers | Supported | Supported | Supported | Metal synthesizes sequential `0..n` indices for non-indexed meshes |
| Swapchain / canvas presentation | Supported | Supported | Supported | Vulkan: triple-buffered swapchain. Metal: `CAMetalLayer::nextDrawable`. WebGPU: `wgpu::Surface` (`HtmlCanvasElement` or native window) |
| Depth buffer (`Depth32Float` / `D32_SFLOAT`) | Supported | Supported | Supported | Drawable/surface-sized depth attachment, recreated on resize |
| Diffuse & PBR texture sampling | Supported | Supported (diffuse `RGBA8Unorm`) | Supported | WebGPU uploads mipmapped textures with `SamplerConfig` / anisotropy (clamped to adapter limits) |
| Transparency (`AlphaMode::Mask` / `Blend`) | Supported | Supported | Supported | Cutout discard + back-to-front blending across all three backends |
| Procedural skybox | Supported | Supported | Supported | Rayleigh/Mie + domain-warped FBM clouds with early-Z depth |
| Cubemap skybox | Supported | Supported | Supported | Loads `textures/skybox/` or `Renderer::set_skybox_cubemap_faces` |
| Scene reflections (skybox + SSR + PCC probes) | Supported | Partial | Supported | WebGPU includes 6-mip prefiltered IBL, PCC reflection probes, and previous-frame SSR. Metal SSR history capture remains in progress |
| Hardware ray tracing (ray query) | Supported | Unsupported | Unsupported | Vulkan RTX path (`VK_KHR_ray_query`, default off). Metal/WebGPU report unsupported (`is_gi_rt_bounce_supported() == false`) and keep raster rendering |
| Instanced draws & auto-batching | Supported | Supported (manual) | Supported | Vulkan/WebGPU support manual `set_instances` and automatic material batching |
| SIMD BVH frustum culling (`CullBvh`) | Supported | Supported | Supported | Shared `SceneGraph` + `CullBvh` + `frustum_query` traversal |
| `RenderStats` telemetry | Supported | Supported | Supported | `visible_objects`, `total_objects`, `culled_objects`, `draw_calls`, `visible_triangles`, `cpu_frame_ms`, plus pass flags |
| Standalone `winit` / native handle | Supported | Supported | Supported | Native `wgpu` supports `from_window_handle` / `from_raw_handles` (Vulkan/DX12/Metal) |
| Browser canvas (`HtmlCanvasElement`) | n/a | n/a | Supported | Async `wasm_scene` viewer (`examples-wasm/src/scene.rs`) + `viewer.html` |
| Resize / DPR handling | Supported | Supported | Supported | Recreates depth/post targets and syncs `devicePixelRatio` in browser viewer |
| Full PBR maps & extensions | Supported | *Planned* | Supported | Clearcoat, sheen, transmission/refraction, emissive, AO, unlit, POM. Metal currently uses `Vertex8f32` diffuse + directional/hemisphere shading |
| MSAA (`4x`/`2x`/`1x`) | Supported | *In progress* | Supported | WebGPU clamps to `BackendCapabilities::max_sample_count`. Metal currently runs at `1x` |
| Directional shadow mapping (CSM + PCF) | Supported | *Planned* | Supported | Vulkan/WebGPU: up to 4 directional lights, 3-cascade CSM + Poisson PCF. Metal `quick3d_shadow_depth` MSL compiles; pass not yet encoded |
| Local-light shadows (cube-array atlas) | Supported | Partial (hook) | Supported | Capability-scaled cube-array shadow atlas on WebGPU |
| Editor overlays (`OverlayBatch`) | Supported | *Planned* | Supported | Grid, wireframes, and always-on-top gizmos on Vulkan/WebGPU; Metal stubs |
| Forward3D / dynamic lights (128–1,024) | Supported | Partial (config hook) | Supported | `16×16×16` froxel compute culling + `Point`/`Spot`/`Rect`/`Tube` area lights + clustered decals. Metal uses per-object light lists (unverified on macOS) |
| GPU skinning / morph targets | Supported | Partial (MSL + hooks) | Supported | 4-bone GPU LBS skinning + morph target SSBO delta accumulation (Metal unverified on macOS) |
| OIT, bloom, SSAO, fog, FXAA, LUT, DoF, motion blur | Supported | Partial (MSL + hooks) | Supported | Full `Rgba16Float` HDR compositor chain on Vulkan/WebGPU (compute passes gated by `BackendCapabilities`; Metal unverified on macOS) |
| GI SH L2 probes & GPU particles | Supported | Partial (config hooks) | Supported (non-RT GI) | Vulkan has optional RT bounce GI (`gi_probe_update_rt.comp`); WebGPU uses non-RT `gi_probe_update.comp` (`is_gi_rt_bounce_supported() == false`) + GPU compute particles |
| Multi-draw indirect & Hi-Z occlusion culling | Supported | *Planned* | Supported | `draw_indexed_indirect` (capability-gated) + `gpu_frustum_cull.comp` + `hiz_downsample.comp` |
| `Heightfield` chunked LOD + splatting | Supported | Partial | Supported | Shared CPU quadtree LOD/splatting + WebGPU rendering path |
| Device-loss & uncaptured error callbacks | *Planned* | *Planned* | Supported | `set_device_lost_callback`, `set_uncaptured_error_callback`, `is_device_lost` |
| `MAX_FRAMES_IN_FLIGHT` overlap | Supported (`2`) | Supported (`3` rings) | Managed by `wgpu` | Vulkan: double-buffered targets (+6.8% FPS: 440.0 → 470.0 FPS). Metal: `METAL_FRAMES_IN_FLIGHT = 3` rings |
| CI job | Supported (Ubuntu, Windows) | *Unverified on Windows* (`macos-latest`) | Supported (`wgsl-validation`, `webgpu-check`, `wasm.yml`) | See `.github/workflows/ci.yml` and `.github/workflows/wasm.yml`; S15–S17 Metal edits not yet compiled on macOS |

---

## WebGPU Backend (Supported — Opt-in `--features webgpu`)

Sprint S18 added a full `wgpu`-based WebGPU backend under
[`src/backend/webgpu/`](../src/backend/webgpu/) covering both **browser
`wasm32`** and **native desktop** (`wgpu` Vulkan/DX12/Metal). The default
`native-gpu` Vulkan path remains unchanged.

### Cargo Feature Flags & Dependencies

Defined in [`Cargo.toml`](../Cargo.toml):

* `default = ["native-gpu"]` — unchanged; `wgpu` is strictly opt-in.
* `webgpu` — enables `wgpu = "31"` (with `features = ["webgl"]` for WebGL2 downlevel support), `naga = "31"` (with `features = ["wgsl-in"]`), `pollster = "1.0"`, `raw-window-handle`, and `web-sys`.
* `wasm-export` — enables `wasm-bindgen`, `wasm-bindgen-futures`, `js-sys`, `web-sys`, and `console_error_panic_hook`.

```bash
# Native WebGPU backend (standalone or alongside Vulkan)
cargo check --features webgpu
cargo check --features native-gpu,webgpu

# Browser wasm32 WebGPU library check
cargo check --lib --target wasm32-unknown-unknown --no-default-features --features webgpu,wasm-export
```

### Module Layout (`src/backend/webgpu/`)

| Module | Responsibility |
| :--- | :--- |
| [`mod.rs`](../src/backend/webgpu/mod.rs) | `WebGpuBackend`, `WebGpuBackendPreference`, `WebGpuConfig`, device-loss/error hooks, `RendererBackend` implementation |
| [`shaders.rs`](../src/backend/webgpu/shaders.rs) | Registry of all 23 non-RT WGSL shaders (`WGSL_SHADERS`) and `naga` validation helpers (`validate_all_wgsl`) |
| [`resources.rs`](../src/backend/webgpu/resources.rs) | GPU mesh buffers (`VertexPbr`), per-instance buffers, `DrawUniformRing`, `WebGpuFrameUniforms`, material uniforms |
| [`textures.rs`](../src/backend/webgpu/textures.rs) | Mipmapped texture uploads, `SamplerConfig`/anisotropy, sRGB/linear views, cubemap helpers |
| [`pipeline.rs`](../src/backend/webgpu/pipeline.rs) | `LitPipelineCache`, `FrameAttachments`, `Depth32Float`, MSAA (`1x`/`2x`/`4x` resolve), backface culling/`double_sided`, alpha modes |
| [`lighting.rs`](../src/backend/webgpu/lighting.rs) | Multi-directional lights (4), 3-cascade CSM (`texture_depth_2d_array`), capability-scaled local shadow cube-array atlas, 128–1,024 light SSBO, Forward3D froxel culling, rect/tube area lights |
| [`environment.rs`](../src/backend/webgpu/environment.rs) | Procedural Rayleigh/Mie + FBM clouds skybox, cubemap skybox, 6-mip IBL, PCC reflection probes, SSR history, weighted blended OIT (`rgba16float` + `r16float`), clustered decals, `OverlayBatch` |
| [`post.rs`](../src/backend/webgpu/post.rs) | `Rgba16Float` HDR compositor chain: half-res SSAO, bloom, linear-HDR fog, ACES/AgX/Reinhard/None + exposure, FXAA, 3D LUT color grading, DoF, Motion Blur |
| [`compute_features.rs`](../src/backend/webgpu/compute_features.rs) | 4-bone GPU skinning, morph target SSBO deltas, `draw_indexed_indirect` + GPU frustum/Hi-Z culling, GPU compute particles, non-RT SH L2 GI probe volume (`is_gi_rt_bounce_supported() == false`) |

### WGSL / `naga` Shader Pipeline

All **23/23** non-ray-tracing shaders live under `shaders/wgsl/*.wgsl` (excluding
only the Vulkan ray-query shaders `vulkan_rt.frag` and
`gi_probe_update_rt.comp`):

* Validated by `naga::valid::Validator` with `ValidationFlags::all()` and core WebGPU `Capabilities::default()` (run locally via `cargo test --lib --features webgpu wgsl` and gated in CI by `wgsl-validation`).
* Fits strictly within core WebGPU binding limits: **`@group(0..=3)`** (4/4 bind groups), **4/8** vertex SSBOs, and **7/8** fragment SSBOs.
* Push constants are converted to uniform buffers for WebGPU portability.
* Targets WebGPU's **`+Y` up / `[0, 1]` depth clip** convention.
* Hardware ray tracing is explicitly unsupported on WebGPU (`is_gi_rt_bounce_supported() == false`, `BackendCapabilities::ray_tracing_supported == false`).

### WebGL2 Downlevel Fallback & Capability Negotiation

[`src/backend/mod.rs`](../src/backend/mod.rs) defines `BackendCapabilities` and
[`src/backend/webgpu/mod.rs`](../src/backend/webgpu/mod.rs) exposes
`WebGpuBackendPreference::{Auto, WebGpuOnly, WebGl2}`:

* `Auto` selects `BROWSER_WEBGPU | GL` on `wasm32` (preferring WebGPU and falling back to WebGL2) and `wgpu::Backends::PRIMARY` on native.
* `WebGpuOnly` requires WebGPU without GL fallback; `WebGl2` forces `wgpu::Backends::GL` for testing fallback behavior.
* Downlevel/WebGL2 adapters use `Limits::downlevel_webgl2_defaults()`.
* Query helpers on `BackendCapabilities`: `downlevel_webgl2()`, `is_downlevel()`, `supports_compute_pass()`, `supports_forward_plus()`, `supports_bloom()`, `supports_ssao()`, `supports_fxaa()`, `supports_hiz()`, `supports_gpu_particles()`, and `active_feature_report()`.
* Compute-only passes (Forward3D, SSAO, bloom, FXAA, Hi-Z, GPU particles) degrade gracefully without panicking when `compute` or `storage_buffers` is absent, and MSAA clamps to `max_sample_count`.
* **Current WebGL2 shader caveat:** The core WGSL lit pipeline (`vulkan.vert.wgsl` / `vulkan.frag.wgsl`) currently still binds read-only SSBOs (`storage_buffers`). Strict GL-only contexts reporting `max_storage_buffers_per_shader_stage == 0` require a future UBO-only forward shader variant to render lit meshes; until then, `examples-wasm/web/index.html` (`wasm_triangle`) remains available as the pure WebGL2 smoke demo.

### Device-Loss & Uncaptured Error Handling

The WebGPU backend registers `wgpu::Device` loss and uncaptured error hooks:

* `set_device_lost_callback` — notified when the GPU device is lost or reset.
* `set_uncaptured_error_callback` — notified on uncaptured validation/out-of-memory GPU errors.
* `is_device_lost()` — polled per frame (also surfaced via C ABI `renderer_is_device_lost` and `WasmFrameStatsJson.device_lost` in `viewer.html`).

### FFI, TypeScript & CI Coverage

* **C ABI:** [`quick3d.h`](../quick3d.h) exposes **118** exports (including 7 new S18 WebGPU/capabilities exports; see [`ffi/c-abi-coverage.md`](../ffi/c-abi-coverage.md)): Python **118/118**, .NET `NativeMethods.cs` **118/118** (`Wrappers.cs` **85/118**), Java **83/118** `main` (**84/118** incl. tests).
* **TypeScript:** Typed browser declarations live in [`ffi/TypeScript/quick3d.d.ts`](../ffi/TypeScript/quick3d.d.ts) (see [`ffi/TypeScript/README.md`](../ffi/TypeScript/README.md)).
* **CI workflows:**
  * [`.github/workflows/ci.yml`](../.github/workflows/ci.yml): `wgsl-validation` (`cargo test --lib --features webgpu wgsl`) and `webgpu-check` matrix (`ubuntu-latest`, `windows-latest`, `macos-latest`: `cargo check --features webgpu`).
  * [`.github/workflows/wasm.yml`](../.github/workflows/wasm.yml): builds `wasm_triangle` + `wasm_scene`, enforces a **25 MiB** release size cap on `wasm_scene_bg.wasm`, and runs `webgpu-browser-smoke` (headless Chromium with SwiftShader when available).
* **Tests:** [`tests/webgpu_parity.rs`](../tests/webgpu_parity.rs) — **6/6** under default features, **12/12** under `--features webgpu` and `--features native-gpu,webgpu`, including offscreen RGBA render verification on the `Microsoft Basic Render Driver` DX12 CPU adapter and `naga` struct-span cross-checks against Rust `bytemuck` layouts.

---

## WASM Export (`wasm32-unknown-unknown`)

`quick-3d` builds for `wasm32-unknown-unknown` and ships two browser examples:

* **`wasm_scene` (interactive WebGPU viewer):** [`examples-wasm/src/scene.rs`](../examples-wasm/src/scene.rs) + [`examples-wasm/web/viewer.html`](../examples-wasm/web/viewer.html) — async WebGPU renderer with `FlyCameraController`, keyboard/pointer/wheel/resize/DPR handling, live `RenderStats` HUD, runtime toggles (shadows, skybox, Forward3D, OIT, fog, bloom, SSAO, FXAA, tonemapper, exposure, MSAA), file loader (`.bin.gz`, `.bin`, `.q3d`; `.gltf`/`.glb` requires `--features format-gltf`), `?backend=webgl2` and `?scene=test.bin.gz` query params, and friendly fallback UI.
* **`wasm_triangle` (minimal WebGL2 smoke demo):** [`examples-wasm/src/lib.rs`](../examples-wasm/src/lib.rs) + `examples-wasm/web/index.html` — kept intact for minimal WebGL2 sanity checks.

Both are built and verified by [`.github/workflows/wasm.yml`](../.github/workflows/wasm.yml).

### How `wasm32` feature gating works

* [`Cargo.toml`](../Cargo.toml) gates the native Vulkan/windowing stack
  (`ash`, `ash-window`, `winit`, `raw-window-handle`) behind the default
  `native-gpu` feature. Passing `--no-default-features` excludes them from the
  `wasm32` dependency graph.
* Portable CPU-side modules (`camera`, `common`, `culling`, `dbloader`, `gi`,
  `objloader`, `particles`, `scene`, `scenegraph`, `shader`) compile on `wasm32`,
  and [`src/renderer/wasm.rs`](../src/renderer/wasm.rs) exposes the WASM-safe
  `renderer` types (`WebGpuRenderer`, `BackendCapabilities`, `OverlayBatch`,
  `RenderStats`, `RendererError`, `TonemapMode`, `BloomConfig`, `SsaoConfig`,
  `FxaaConfig`, `FogConfig`, `PostPass`, `fit_directional_shadow_matrix`).
* Enabling `--features webgpu,wasm-export` adds the full `wgpu` browser backend
  plus `wasm-bindgen`, `wasm-bindgen-futures`, `js-sys`, `web-sys`, and
  `console_error_panic_hook`.

### Browser Quickstart (Static Server)

```bash
# Install the Rust wasm32 target and wasm-bindgen CLI (once)
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version "^0.2" --locked

# 1. Build the interactive WebGPU viewer (wasm_scene)
cargo build --example wasm_scene --release --target wasm32-unknown-unknown --no-default-features --features webgpu,wasm-export
mkdir -p examples-wasm/web/pkg-scene
wasm-bindgen target/wasm32-unknown-unknown/release/examples/wasm_scene.wasm --target web --out-dir examples-wasm/web/pkg-scene

# (Optional) Copy test.bin.gz so ?scene=test.bin.gz or "Load test.bin.gz" works
cp test.bin.gz examples-wasm/web/

# 2. Serve examples-wasm/web/ over HTTP and open viewer.html
python -m http.server --directory examples-wasm/web 8080
# Open http://127.0.0.1:8080/viewer.html
# Add ?scene=test.bin.gz to auto-load test.bin.gz, or ?backend=webgl2 to test fallback mode.
```

To build the minimal `wasm_triangle` WebGL2 smoke demo instead:

```bash
cargo build --example wasm_triangle --release --target wasm32-unknown-unknown --features wasm-export --no-default-features
mkdir -p examples-wasm/web/pkg
wasm-bindgen target/wasm32-unknown-unknown/release/examples/wasm_triangle.wasm --target web --out-dir examples-wasm/web/pkg
# Open http://127.0.0.1:8080/index.html
```

### Vite Quickstart

When bundling `wasm_scene` inside a Vite + TypeScript app:

1. Generate bindings into `src/pkg-scene/` (or `public/pkg-scene/` for runtime `fetch`):
   `wasm-bindgen target/wasm32-unknown-unknown/release/examples/wasm_scene.wasm --target web --out-dir public/pkg-scene`
2. Copy [`ffi/TypeScript/quick3d.d.ts`](../ffi/TypeScript/quick3d.d.ts) into your project's types directory (e.g., `src/types/quick3d.d.ts`).
3. If importing from `src/pkg-scene`, exclude the generated folder from Vite's pre-bundler in `vite.config.ts`:
   ```ts
   import { defineConfig } from "vite";

   export default defineConfig({
     optimizeDeps: { exclude: ["./src/pkg-scene/wasm_scene.js"] },
     build: { target: "esnext" },
   });
   ```
4. Initialize from a secure context (`http://localhost` or `https://`, required for `navigator.gpu`):
   ```ts
   import init, { WasmSceneViewer } from "/pkg-scene/wasm_scene.js";

   await init();
   const viewer = await WasmSceneViewer.create(canvas, false);
   ```

### Browser Support Matrix

| Browser | WebGPU Status | Notes |
| :--- | :---: | :--- |
| **Chrome / Edge** (Chromium 113+ desktop, Android 121+) | **Supported** | Recommended target; full compute, Forward3D, and HDR post-processing |
| **Firefox** (Nightly / WebGPU-enabled releases) | **Supported** | Enable WebGPU where still gated behind release flags; behavior varies by OS driver |
| **Safari** (Safari 26+ / Technology Preview) | **Supported** | Requires WebGPU-enabled macOS/iOS build; Metal-backed via browser |
| **WebGL2 fallback** (older browsers / `?backend=webgl2`) | **Partial (downlevel)** | `BackendCapabilities::downlevel_webgl2()` disables compute passes safely; core lit WGSL shaders still bind read-only SSBOs (UBO-only variant planned). Use `index.html` (`wasm_triangle`) for strict GL-only smoke checks |

*(WebGPU requires a secure context: `https://` or `http://localhost` / `http://127.0.0.1`.)*

---

## Platform Support Summary

| Platform | Working backend today | Notes / Roadmap |
| :--- | :--- | :--- |
| Linux | Vulkan 1.2 (default), WebGPU (opt-in `--features webgpu`) | Full feature set on Vulkan; WebGPU full parity minus hardware RT |
| Windows | Vulkan 1.2 (default), WebGPU (opt-in `--features webgpu`) | Full feature set on Vulkan; `tests/webgpu_parity.rs` verified on DX12 CPU adapter |
| Android | Vulkan 1.2 ([guide](android.md)) | Full feature set |
| macOS | Native Metal (`MetalSurface`, default), WebGPU (opt-in `--features webgpu`) | Metal: lit pass, triple-buffered rings, `Depth32Float`, `RGBA8Unorm`, skybox, `AlphaMode::Mask`/`Blend`, 6 MSL libraries, S12–S17 hooks (macOS compilation unverified on Windows) |
| Web (`wasm32`) | WebGPU (`--features webgpu,wasm-export`, `wasm_scene` / `viewer.html`) + WebGL2 (`wasm_triangle` / `index.html`) | Full S12–S17 parity minus hardware RT; UBO-only forward shader for strict GL-only contexts remains future work |

---

## Headless Capture & Feature Gallery (GH #48)

Both **Vulkan** (`Renderer::new_headless*`) and **WebGPU** (`Renderer::new_webgpu_headless*`, `--features webgpu`) implement the surface-less `render_and_readback` / `capture_frame` contract with deterministic `fixed_dt`, `SettlePolicy`, pure-Rust SHA-256 hashing, and `exact`/`tolerant` image comparison:

```bash
# Headless E2E + Vulkan-vs-WebGPU cross-backend parity (plus GH #51/#52 guards)
cargo test --test headless_capture_e2e --features webgpu

# 25-feature procedural E2E regression suite (see docs/feature-gallery.md)
cargo test --test feature_gallery_e2e

# CLI shot / compare / parity / scripted driver
cargo run --example headless_capture --features webgpu -- parity --scene test.bin.gz --webgpu-adapter software
cargo run --example feature_gallery -- verify --profile procedural --tier exact
```

**Metal headless backend (Phase 5):** deferred as a macOS follow-on since `rustc` / Apple Metal SDK verification requires macOS hardware or `macos-latest` CI.