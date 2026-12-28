# Sprint S18 — Full WebGPU support (wasm32 browser + optional native wgpu): wgpu backend, WGSL/naga shader pipeline, full S12-S17 parity (minus Vulkan ray-query RT), WebGL2 downlevel fallback, interactive browser viewer, CI, FFI/TS bindings, tests, and docs

| Field | Value |
| :--- | :---- |
| Goal | Full WebGPU support (wasm32 browser + optional native wgpu): wgpu backend, WGSL/naga shader pipeline, full S12-S17 parity (minus Vulkan ray-query RT), WebGL2 downlevel fallback, interactive browser viewer, CI, FFI/TS bindings, tests, and docs |
| Dates | 2027-03-16..2027-04-12 |
| Capacity | 4 concurrent lanes |
| Status | planned |
| Updated | 2026-12-28T04:51Z |

## Progress

- **Items:** 13 total — 0 done (0%), 0 claimed, 13 open (1 ready, 12 blocked)

## Committed items

| ID | Priority | Stream | Status | Claimed by | Blockers | Item |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| B-160 | P0 | core | open | - | ready | WebGPU backend foundation: add opt-in `webgpu` Cargo feature (`wgpu` for wasm32 browser + native wgpu), implement `BackendKind::WebGpu` and `src/backend/webgpu/` behind `RendererBackend`, reconcile `src/renderer/wasm.rs` portable API types with `src/renderer/mod.rs`, add async `Renderer::new_webgpu` / `from_canvas` (`HtmlCanvasElement`) and native `from_window_handle` / `from_raw_handles`, surface configure/resize, capability/limit detection, and graceful adapter/device-loss handling (`on_uncaptured_error` / `set_device_lost_callback`). |
| B-161 | P0 | core | open | - | depends on B-160 (open) | GLSL/SPIR-V to WGSL shader compilation and validation pipeline: translate/author all non-RT shaders (`shaders/*.{vert,frag,comp}`, excluding `vulkan_rt.frag` and `gi_probe_update_rt.comp`) to WGSL via `naga` (handling WebGPU [0,1] depth, Y/clip conventions, bind-group remapping, push-constant-to-uniform conversion, and optional `f16` enable) and validate every module with `naga::valid::Validator` in `build.rs` or build test. |
| B-162 | P0 | core | open | - | depends on B-160 (open), B-161 (open) | WebGPU core scene resources, textures, PBR lit pass, and swapchain presentation: GPU mesh buffers (`VertexPbr`), per-instance transform buffers, mipmapped texture uploads (anisotropy, `SamplerConfig`, sRGB/linear), `FrameUniforms`/material bind groups, `Depth32Float` attachment, MSAA (`1x`/`2x`/`4x` resolve), backface culling + `double_sided`, `AlphaMode::Opaque`/`Mask`/`Blend`, full Cook-Torrance GGX PBR (normal, roughness, metallic, emissive, AO, unlit, POM, clear coat, sheen, transmission/refraction), `CullBvh` culling, `RenderStats`, and `render_frame` presentation. |
| B-163 | P1 | core | open | - | depends on B-162 (open) | WebGPU lighting, shadows, Forward3D clustering, and area lights: `MAX_DIRECTIONAL_LIGHTS=4`, 3-cascade CSM (`texture_depth_2d_array` + Poisson PCF), local-light cube-array shadow atlas (capability-scaled), dynamic light storage buffer (`128+` point/spot lights), `vulkan_light_cull.comp` WGSL 16x16xlog-Z Forward3D compute froxel culling, and rect/tube area lights (`LightType::Rect`/`Tube`), respecting WebGPU storage-buffer limits. |
| B-164 | P1 | core | open | - | depends on B-162 (open) | WebGPU skybox, IBL, reflection probes (PCC), SSR, OIT, decals, and overlays: procedural Rayleigh/Mie skybox with domain-warped FBM clouds + cubemap skybox, 6-mip prefiltered IBL cubemap generation, `ReflectionProbe` baking with Parallax Corrected Cubemaps (PCC), previous-frame SSR, weighted blended OIT (`rgba16float` + `r16float`), clustered screen-space decals, and `OverlayBatch` (grid, selection wireframes, always-on-top gizmos). |
| B-165 | P1 | core | open | - | depends on B-162 (open) | WebGPU HDR compositor and full post-processing stack: `rgba16float` HDR offscreen target and ordered `PassNode` compositor chain covering half-res SSAO compute, bloom threshold/downsample/separable-blur, linear-HDR distance/height fog + aerial perspective, exposure + tonemapping selector (ACES/AgX/Reinhard/None), FXAA compute, 3D LUT color grading, Depth of Field bokeh, and Motion Blur, with capability fallbacks when optional WebGPU features (e.g. `float32-filterable`) are absent. |
| B-166 | P1 | core | open | - | depends on B-162 (open), B-163 (open) | WebGPU GPU skinning, morph targets, indirect culling/Hi-Z, particles, terrain splatting, and SH L2 GI: 4-bone GPU LBS skinning, glTF morph target SSBO delta accumulation, `draw_indexed_indirect` (with `multi_draw_indirect` capability check) + GPU compute frustum culling + Hi-Z occlusion culling, GPU compute particle/billboard/ribbon emitters, `Heightfield` chunked LOD + multi-layer texture splatting, and non-RT SH L2 GI probe volume (`gi_probe_update.comp` bake + trilinear sampling; report RT bounce unsupported). |
| B-167 | P1 | core | open | - | depends on B-162 (open), B-164 (open), B-165 (open) | WebGPU interactive browser example replacing `wasm_triangle`: add `wasm_scene` / upgrade `examples-wasm/` to an async browser viewer loading `test.bin.gz` / glTF scenes with `FlyCameraController`, keyboard/pointer/resize/DPR handling, live `RenderStats` HUD, runtime toggles (shadows, skybox, Forward3D, OIT, bloom, SSAO, FXAA, fog, tonemapper, MSAA), and friendly fallback messaging when WebGPU is unavailable. |
| B-168 | P1 | build | open | - | depends on B-161 (open), B-162 (open), B-167 (open) | CI workflow for WebGPU: extend `.github/workflows/wasm.yml` and `.github/workflows/ci.yml` to hard-gate `naga` WGSL validation of all non-RT shaders, native `cargo check --features webgpu` (Linux/Windows/macOS), `cargo build --target wasm32-unknown-unknown --no-default-features --features webgpu,wasm-export`, `wasm-bindgen` bundle build + size check, and headless browser WebGPU smoke test when available (e.g. Chromium SwiftShader). |
| B-169 | P2 | core | open | - | depends on B-162 (open), B-165 (open) | WebGL2 downlevel fallback and capability negotiation in `wgpu`: verify `wgpu` WebGL2 backend on `wasm32` for browsers lacking WebGPU, expose a `BackendCapabilities` struct (compute, storage buffers, float16/filterable, anisotropy, MSAA max, RT unsupported), and gracefully degrade compute-only passes (Forward3D, SSAO, bloom, Hi-Z, GPU particles) to forward shading without panicking. |
| B-170 | P2 | ffi | open | - | depends on B-162 (open), B-169 (open) | Expose WebGPU backend selection, `BackendCapabilities` queries, and WASM JS/TS bindings: update `src/ffi/`, regenerate `quick3d.h` via `genbind`, sync `ffi/c-abi-coverage.md`, and emit typed `wasm-bindgen` JS/TS wrapper definitions (`.d.ts`) for browser hosts embedding `quick-3d`. |
| B-171 | P2 | tests | open | - | depends on B-162 (open), B-163 (open), B-164 (open), B-165 (open), B-166 (open), B-169 (open) | WebGPU integration and shader-validation tests: add `tests/webgpu_parity.rs` verifying `naga` parse/validate of all WGSL shaders, bind-group layout / Rust `bytemuck` struct size & alignment parity, offscreen render sanity checks on available/software `wgpu` adapters, downlevel capability fallback paths, device-loss hook invocation, and `wasm32` WebGPU bundle smoke checks. |
| B-172 | P3 | docs | open | - | depends on B-167 (open), B-168 (open), B-170 (open), B-171 (open) | Document WebGPU backend, browser quickstart, and parity matrix: update `docs/backends.md` (Vulkan vs Metal vs WebGPU parity matrix, feature flags, browser matrix, device-loss/downlevel guidance, static-server/Vite quickstart), `README.md`, `docs/rendering-features.md`, and `docs/research/alt-framework-feature-deep-dive.md` with shipped WebGPU status and WGSL pipeline. |

## Streams

- **build** (1 items: 0 done, 0 claimed, 1 open / 0 ready) — scope: `.github/**`, `wercker.yml`
- **core** (9 items: 0 done, 0 claimed, 9 open / 1 ready) — scope: `src/**`, `shaders/**`, `examples/**`, `build.rs`, `Cargo.toml`, `shaders.db`
- **docs** (1 items: 0 done, 0 claimed, 1 open / 0 ready) — scope: `README.md`, `docs/**`
- **ffi** (1 items: 0 done, 0 claimed, 1 open / 0 ready) — scope: `quick3d.i`, `ffi/**`
- **tests** (1 items: 0 done, 0 claimed, 1 open / 0 ready) — scope: `tests/**`

## Concurrent Wave Plan

- **Capacity:** 4 max lanes (2 active reservation(s), 1 dispatchable lane(s))
- **L3 (core)**: B-160 — scope: `src/**, shaders/**, examples/**, build.rs, Cargo.toml, shaders.db`
- **Blocked:** B-161 (core) — depends on B-160 (open)
- **Blocked:** B-162 (core) — depends on B-160 (open), B-161 (open)
- **Blocked:** B-163 (core) — depends on B-162 (open)
- **Blocked:** B-164 (core) — depends on B-162 (open)
- **Blocked:** B-165 (core) — depends on B-162 (open)
- **Blocked:** B-166 (core) — depends on B-162 (open), B-163 (open)
- **Blocked:** B-167 (core) — depends on B-162 (open), B-164 (open), B-165 (open)
- **Blocked:** B-168 (build) — depends on B-161 (open), B-162 (open), B-167 (open)
- **Blocked:** B-169 (core) — depends on B-162 (open), B-165 (open)
- **Blocked:** B-170 (ffi) — depends on B-162 (open), B-169 (open)
- **Blocked:** B-171 (tests) — depends on B-162 (open), B-163 (open), B-164 (open), B-165 (open), B-166 (open), B-169 (open)
- **Blocked:** B-172 (docs) — depends on B-167 (open), B-168 (open), B-170 (open), B-171 (open)

## Notes

Created to ensure full WebGPU support across quick-3d; hardware ray tracing (VK_KHR_ray_query) gracefully reports unsupported on WebGPU.
