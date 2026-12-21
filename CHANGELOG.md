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
  - Automated C header generation via `genbind v0.2.2` (`quick3d.h`), refreshed C/Python/Java/Lua FFI bindings, headless benchmarks (`benches/core_bench.rs`), and texture loading tests (`tests/texture_loading.rs`).
- **Gamepad support (PR #15):**
  - Optional `gamepad` feature and `src/gamepad.rs` integration with `libgamepad`.
- **Native Apple Metal backend & WASM renderer (PR #27):**
  - macOS Metal backend (`src/backend/metal.rs`, `src/backend/metal_shaders.rs`) using `objc2-metal 0.3` and `raw-window-metal 1.1` with `CAMetalLayer`, `Depth32Float` depth attachment, texture sampling, skybox, `CullBvh` culling, and `RenderStats` parity.
  - WASM-safe crate build (`--no-default-features`) and `src/renderer_wasm.rs` plus `examples-wasm/` WebGL2 demo.
  - macOS Metal and WASM CI workflows (`.github/workflows/ci.yml`, `.github/workflows/wasm.yml`) and backend documentation (`docs/backends.md`).
- **Runtime PBR material mutation APIs (#30):**
  - Generational `MaterialId`, `MaterialDesc`, and `Renderer::{add_material, update_material, remove_material, set_mesh_material, add_mesh_with_material, update_mesh_with_material, material_id_by_name}`.
  - Deferred GPU retirement of replaced/removed material UBOs and descriptor sets.
  - Automatic fallback on live materials when a referenced `TextureId` is removed.
- **Explicit texture color-space API (#28):**
  - `TextureColorSpace::{Srgb, Linear}` and `Renderer::upload_texture_with_color_space` (keeping `Renderer::upload_texture` backward-compatible with `Srgb`).
- **Metal backend parity enhancements (#31):**
  - Upgraded Metal lit shader to `VertexPbr` (48-byte stride) with Cook-Torrance GGX PBR, tangent-space normal mapping, roughness/metallic maps, `uv_scale`/`uv_offset`, and linear `RGBA8Unorm` sampling for non-color maps.
  - Wired `SHADOW_DEPTH_MSL` directional shadow pass and 16-sample Poisson PCF shadow sampling (`mark_shadow_dirty` supported).
  - Wired `OVERLAY_MSL` editor overlay pass (`set_overlay_batch`, `clear_overlay`, `set_selected_mesh_indices`) using interleaved `OverlayVertex` (28-byte stride).
  - Exposed `Renderer::from_metal_canvas_handle` and re-exported `MetalCanvasHandle` on macOS.
  - Extended `tests/metal_visual_parity.rs` for PBR, shadow, overlay, and `from_metal_canvas_handle` coverage.

### Fixed
- **Linear sampling for non-color PBR textures (#28):** Upload `normal_texname`, `roughness_texname`, and `metallic_texname` as `R8G8B8A8_UNORM` (`RGBA8Unorm` on Metal) instead of sRGB, while keeping albedo maps sRGB; duplicate dual-use textures across distinct color-space slots.
- **`metallic_factor` default with `map_Pm` (#29):** Default `metallic_factor` to `1.0` in `objloader` when `map_Pm` is present without an explicit `Pm` value (preserving explicit `Pm 0.0`), and document multiplier semantics on `Material`.
- **Package completeness (#32):** Added `src/backend/*.rs`, `src/gamepad.rs`, `src/renderer_wasm.rs`, and `CHANGELOG.md` to `Cargo.toml` `include`.

## [0.1.7]
- Previous tagged release prior to the v2 Vulkan/Metal/WASM engine rewrite.
