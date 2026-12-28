# Changelog

All notable changes to `quick3d` are documented in this file.

## [0.2.0] - Unreleased

### Added
- **Vulkan rendering engine rewrite & embedding API (PR #25):**
  - External window embedding via `raw-window-handle 0.6` (`Renderer::from_window_handle`, `Renderer::from_raw_handles`, `resize`, `render_with_extent`).
  - Dynamic scene mutations with generational `MeshId` and `TextureId` handles, empty-scene support, deferred GPU resource retirement, and incremental `CullBvh` refits.
  - Cook-Torrance GGX PBR material pipeline (`VertexPbr` with tangents, albedo/normal/roughness/metallic maps, UV scale/offset, hemisphere IBL) and `AlphaMode::{Opaque, Mask, Blend}` transparency.
  - Editor overlay pass (grid, selection wireframes, depth-tested and always-on-top gizmos) and CPU BVH ray-casting object picking (`pick_scene_ray`, `Renderer::pick_ray`).
  - Hardware instancing via per-instance `Mat4` vertex buffers (`set_mesh_instances`, `clear_mesh_instances`, `mesh_instance_count`).
  - Internal `RendererBackend` trait decoupling `Renderer` from `VulkanState`.
  - Automated C header generation via `genbind v0.2.2` (`quick3d.h`), refreshed C/Python/Java/Lua/.NET/TypeScript FFI bindings, headless benchmarks (`benches/core_bench.rs`), and texture loading tests (`tests/texture_loading.rs`).
- **Gamepad support (PR #15):**
  - Optional `gamepad` feature and `src/platform/gamepad.rs` integration with `libgamepad`.
- **Native Apple Metal backend & WASM renderer (PR #27, S12–S17):**
  - macOS Metal backend (`src/backend/metal/`) using `objc2-metal 0.3` and `raw-window-metal 1.1` with `CAMetalLayer`, `Depth32Float` depth attachment, texture sampling, skybox, `CullBvh` culling, and `RenderStats` parity.
  - S17 Metal parity sweep: 6 MSL shader libraries (`quick3d_lit_vertex_skinned`, `OIT_RESOLVE_MSL`, `POST_EFFECTS_MSL`) and S12–S17 `RendererBackend` hooks *(macOS `rustc` compilation and `macos-latest` CI unverified on Windows host)*.
  - WASM-safe crate build (`--no-default-features`) and `src/renderer/wasm.rs` plus `examples-wasm/` demos.
  - macOS Metal and WASM CI workflows (`.github/workflows/ci.yml`, `.github/workflows/wasm.yml`) and backend documentation (`docs/backends.md`).
- **Runtime PBR material mutation & texture color-space APIs (#28, #30):**
  - Generational `MaterialId`, `MaterialDesc`, and `Renderer::{add_material, update_material, remove_material, set_mesh_material, add_mesh_with_material, update_mesh_with_material, material_id_by_name}`.
  - `TextureColorSpace::{Srgb, Linear}` and `Renderer::upload_texture_with_color_space` (keeping `Renderer::upload_texture` backward-compatible with `Srgb`).
- **Heightfield terrain, LOD & splatting (S10, S17):**
  - CPU `Heightfield` sampling, ray casting, and linear/smooth brush deformation (`src/scene/heightfield.rs`, `docs/heightfield.md`).
  - Chunked quadtree/geomipmap LOD (`TerrainLodConfig`, `TerrainQuadtree`, `TerrainChunk`), crack-preventing edge skirts, `CullBvh` / dirty-chunk tracking (`deform_brush_tracking`, `set_sample_tracking`), and multi-layer texture splatting (`TerrainSplatLayer`, `TerrainSplatMap`, `sample_splat_blend`, `blend_splat_at`).
- **glTF 2.0 animations, skinning & morph targets (S11, S12, S17):**
  - Node hierarchies, transform clips, `GltfAnimationPlayer`, weighted dual-clip layers, additive layer masks, and timed crossfade transitions (`src/assets/gltf/animation.rs`).
  - 4-bone GPU LBS skeletal skinning (`src/assets/gltf/skin.rs`, `set_mesh_skin_influences`, `set_skin_palette`).
  - glTF morph targets / blend shapes with `MorphTargetWeights` animation channels and double-buffered GPU SSBO delta accumulation in `shaders/vulkan.vert` and `shaders/vulkan_shadow_depth.vert`.
- **Advanced rendering stack (S12, S15, S16, S17):**
  - Lighting & shadows: multi-directional lights (`MAX_DIRECTIONAL_LIGHTS = 4`), 3-cascade CSM, local-light cube-array shadow atlas, dynamic light SSBO (`DEFAULT_LIGHT_CAPACITY = 128`, `MAX_LIGHTS = 1024`), Forward3D clustered froxel culling (`16×16` tiles × `Z_SLICES = 16`), and rect/tube area lights (`LightType::{Rect, Tube}`).
  - Materials & surface effects: default backface culling + `Material::double_sided`, `SamplerConfig` anisotropy/mip LOD bias, `emissive_factor`/`emissive_texname`/`ao_texname`/`unlit`, parallax occlusion mapping (POM), PBR clearcoat/sheen/transmission/IOR, clustered screen-space decals (`DecalTable`, `DecalDesc`, `DecalBlendMode`), and weighted blended OIT.
  - Sky, reflections & GI: procedural Rayleigh/Mie skybox with domain-warped FBM clouds, 6-mip prefiltered IBL, `ReflectionProbe` baking with Parallax Corrected Cubemaps (PCC), SSR, and SH L2 GI probe volume (`src/renderer/gi.rs`, analytical + optional `GL_EXT_ray_query` bounce updates).
  - HDR compositor & post-processing: `Rgba16Float` HDR target, `PassNode` compositor chain, exposure & `TonemapMode::{Aces, Agx, Reinhard, None}`, `BloomConfig`, `SsaoConfig`, linear-HDR distance/height fog (`FogConfig`), FXAA (`PostPass::Fxaa`, `FxaaConfig`), 3D LUT color grading, Depth of Field bokeh, and camera Motion Blur.
  - Culling, batching & particles: QEM mesh LODs baked into `Q3D3`, auto-instancing, multi-draw indirect + GPU frustum culling (`src/renderer/culling.rs`), Hi-Z occlusion culling (`shaders/hiz_downsample.comp`), true `MAX_FRAMES_IN_FLIGHT = 2` double-buffered frame overlap (+6.8% FPS measured on `rtx_compare.exe`), relaxed shader precision toggle (`Q3D_RELAXED_PRECISION`), and GPU compute particle/billboard/ribbon emitters (`src/renderer/particles.rs`).
- **Full WebGPU backend & browser viewer (S18):**
  - Opt-in `webgpu` Cargo feature (`wgpu = "31"` with `webgl`, `naga = "31"` with `wgsl-in`, `pollster = "1.0"`), modular `src/backend/webgpu/`, `BackendKind::WebGpu`, `BackendCapabilities`, async `Renderer::new_webgpu` / `from_canvas` / native handles, and device-loss/uncaptured-error callbacks.
  - **23/23** non-RT WGSL shaders in `shaders/wgsl/*.wgsl` validated with `naga::valid::Validator` (`ValidationFlags::all()`, `Capabilities::default()`).
  - Full S12–S17 parity (minus hardware ray tracing `VK_KHR_ray_query`, which explicitly reports unsupported), WebGL2 downlevel capability negotiation (`WebGpuBackendPreference`), interactive browser viewer (`wasm_scene`, `examples-wasm/web/viewer.html`), CI gates (`wgsl-validation`, `webgpu-check`, `webgpu-browser-smoke`), `tests/webgpu_parity.rs`, typed `ffi/TypeScript/quick3d.d.ts`, and 7 new C ABI exports (`quick3d.h`: **118** total).
- **Modular codebase & build-time shader pipeline (S13, S14):**
  - Reorganized flat `src/*.rs` into `src/{assets,backend/{vulkan,metal,webgpu},ffi,platform,renderer,scene}/` with top-level `pub use` re-exports preserving `quick3d::*` paths.
  - Compiled `shaders/*.{vert,frag,comp}` into `$OUT_DIR/shaders/*.spv` inside `build.rs` (via `glslc` or `glslangValidator`); removed tracked legacy `.spv` files.
  - Bounded `ZlibDecoder` decompression to 512 MiB and expanded `catch_unwind` FFI panic guards.

### Fixed
- **Forward3D culling matrix & Y-flip (post-S18):** Fixed `shaders/vulkan_light_cull.comp` computing `inverse(ubo.invViewProj) * ubo.view` (`C*P*V*V`) and inverting a 4×4 matrix on every froxel, plus flipped `y0`/`y1` mapping in `vulkan_light_cull.comp`, `src/renderer/forward_plus.rs`, and `tests/s12_features.rs` (eliminated rectangular light-cutoff seam: bit-exact vs brute force, **5.6×** speedup on `rtx_compare.exe`).
- **Live Vulkan E2E validation sweep (`tests/vulkan_features_e2e.rs`, post-S18):** Implemented `VulkanState::capabilities()`, transitioned newly created/resized `local_shadow_image` layers to `SHADER_READ_ONLY_OPTIMAL`, reordered `apply_sampler_config()` and `remove_reflection_probe()` waits/descriptor rebinds before destroying samplers/views, destroyed unused pipelines in `ensure_probe_resources()`, and deduplicated `probe_framebuffers` in `Drop` (`45,469,142` bytes → **`0`** validation errors across 17 live GPU feature checks).
- **Linear sampling for non-color PBR textures (#28):** Upload `normal_texname`, `roughness_texname`, and `metallic_texname` as `R8G8B8A8_UNORM` (`RGBA8Unorm` on Metal) instead of sRGB, while keeping albedo maps sRGB.
- **`metallic_factor` default with `map_Pm` (#29):** Default `metallic_factor` to `1.0` in `objloader` when `map_Pm` is present without an explicit `Pm` value.
- **Package completeness (#32, S14, S18):** Updated `Cargo.toml` `include` for modular `src/**/*.rs`, `shaders/*.{vert,frag,comp}`, `shaders/wgsl/*.wgsl`, and `CHANGELOG.md`.

## [0.1.7]
- Previous tagged release prior to the v2 Vulkan/Metal/WebGPU/WASM engine rewrite.
