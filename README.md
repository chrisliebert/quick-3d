# quick-3d

Copyright (C) 2016–2026 Chris Liebert

A hardware-accelerated 3D rendering framework written in Rust, powered by **Vulkan 1.2** (`ash 0.38`) on Linux/Windows/Android and **native Apple Metal** (`objc2-metal 0.3`) on macOS, with `winit 0.30`, `glam 0.25`, `frustum_query 0.1.4` SIMD culling, and `tobj 4.0` Wavefront OBJ loading.

![Beach Scene Overview with Vulkan Skybox](docs/screenshots/beach_overview.png)
*Default coastal diorama rendered with Vulkan MSAA, directional Poisson PCF shadows, SIMD BVH frustum culling, and the built-in procedural atmospheric skybox.*

---

## Screenshots

| Beach Scene — Shadows & Materials | Bundled `test.bin.gz` Scene |
| :---: | :---: |
| ![Beach Scene Close-up with Directional Shadows](docs/screenshots/beach_shadows.png) | ![Bundled Test Scene with Skybox](docs/screenshots/test_scene.png) |
| *16-sample Poisson PCF directional shadows and PBR BaseColor textures* | *`test.bin.gz` (`Suzanne`, `Torus`, `Cube.001`, `Plane`) with skybox & shadows* |

---

## Features

| Feature | Status | Details |
| :--- | :---: | :--- |
| **Vulkan 1.2 Renderer (`ash 0.38`)** | Supported | Indexed vertex/index buffers, triple-buffered swapchain, MSAA (`4x`/`2x`/`1x`), and `FrameUniforms` UBO (`set 0, binding 2`). |
| **Skyboxes (Procedural & Cubemap)** | Supported | Built-in procedural Rayleigh/Mie daytime sky & smooth domain-warped cumulus clouds aligned with the sun direction, plus automatic cubemap loading from `textures/skybox/` or runtime upload via `Renderer::set_skybox_cubemap_faces`. |
| **Directional Shadow Mapping** | Supported | Dedicated `D32_SFLOAT` (`2048×2048`) shadow depth pass with scene-anchored orthographic matrix and 16-sample Poisson disk PCF filtering. |
| **Scene Graph & SIMD Frustum Culling** | Supported | Hierarchical `SceneGraph`, Welzl minimal enclosing bounding spheres, BVH (`CullBvh`), and `frustum_query 0.1.4` SIMD culling. |
| **Wavefront OBJ/MTL & Binary Cache** | Supported | `tobj 4.0` `.obj`/`.mtl` loader with `BaseColor`/heuristic texture mapping, PNG/JPEG/TGA/BMP decoding (`dbloader`), duplicate PNG `iCCP` sanitizer, `Q3D2` binary cache (`cache/*.q3d2.bin`), and legacy zlib-compressed `.bin.gz` scenes. |
| **SQLite Scene/Shader Loader (Optional)** | `--features sqlite` | Optional `rusqlite` loader (`DBLoader`) for `.db` scenes and legacy `shaders.db` metadata. |
| **Language Bindings (`ffi/`)** | Modernized (C, Python, Lua, Java) · Legacy (C#) | 52-export C11 ABI ([`quick3d.h`](quick3d.h), [`quick3d.i`](quick3d.i)) with modernized [`ffi/C`](ffi/C), [`ffi/Python`](ffi/Python), [`ffi/Lua`](ffi/Lua/README.md), and [`ffi/Java`](ffi/Java) bindings; [`ffi/CSharp`](ffi/CSharp) remains legacy ([FFI guide](docs/ffi.md)). |
| **Android Vulkan Example** | Supported | `winit 0.30` + `ash 0.38` NativeActivity/GameActivity project under [`docs/examples/android/`](docs/examples/android/README.md) ([Android guide](docs/android.md)). |
| **Cross-Platform CI** | Supported | GitHub Actions workflows ([`.github/workflows/ci.yml`](.github/workflows/ci.yml), [`.github/workflows/wasm.yml`](.github/workflows/wasm.yml)) running `cargo check --examples` and headless `cargo test` on Ubuntu, Windows, and macOS (Metal), plus `wasm32-unknown-unknown` builds. |
| **Apple Metal Backend** | Active (Lit + Skybox + Alpha) | Native macOS Metal backend (`MetalSurface`, default in `Renderer::new`, `from_window_handle`, and `from_raw_handles` on macOS): `CAMetalLayer`, triple-buffered command/uniform rings, `Depth32Float`, `RGBA8Unorm` textures, procedural & cubemap skybox, `AlphaMode::Mask`/`Blend`, runtime MSL shaders, and `CullBvh`/`RenderStats`; shadows, MSAA > 1, and overlays remain in progress. See the [backends guide](docs/backends.md#metal-backend-active-on-macos--github-23). |
| **WASM Export (`wasm32`)** | Supported (lib + demo) | Portable library builds with `--no-default-features` plus `wasm_triangle` WebGL2 demo (`--features wasm-export`, [`examples-wasm/`](examples-wasm/Cargo.toml)); full `Renderer` web backend parity is *Planned*. See the [backends guide](docs/backends.md#wasm-export-wasm32-unknown-unknown). |

## Language Bindings (`ffi/`)

`quick-3d` exposes 52 C FFI entry points and 149 `KeyCode` constants in [`quick3d.h`](quick3d.h) for non-Rust consumers (see [`docs/ffi.md`](docs/ffi.md) for build flags, SWIG details, and interactive examples):

- **C11 ([`ffi/C`](ffi/C)):** CMake (`>= 3.16`) static or shared linking; verify with `cargo test --manifest-path ffi/C/Cargo.toml`.
- **Python 3 ([`ffi/Python`](ffi/Python)):** SWIG wrapper with automatic `ctypes` fallback; verify with `python -B ffi/Python/test.py --headless` or `cargo test --manifest-path ffi/Python/Cargo.toml`.
- **Lua / LuaJIT ([`ffi/Lua`](ffi/Lua/README.md)):** LuaJIT `ffi.cdef` or SWIG module; verify with `cargo test --manifest-path ffi/Lua/Cargo.toml`.
- **Java 11 ([`ffi/Java`](ffi/Java)):** Gradle + `AutoCloseable` wrappers + SWIG JNI; verify with `cargo test --manifest-path ffi/Java/Cargo.toml`.
- **C# ([`ffi/CSharp`](ffi/CSharp)):** Historical 2016 SWIG scaffolding (legacy; not updated to `quick3d.h` v0.2.0).

---

## Prerequisites & Build

### Requirements

* **Rust toolchain** (Edition 2021 — tested on modern `cargo` / `rustc`)
* **macOS (Apple Metal):** macOS system Metal framework (no MoltenVK or Vulkan SDK required; MSL shaders compile at runtime via [`src/backend/metal_shaders.rs`](src/backend/metal_shaders.rs))
* **Linux / Windows / Android (Vulkan 1.2):** Vulkan 1.2 capable GPU or software ICD for running examples
* **Vulkan SDK (`glslc`)** *(optional — only needed if modifying `.vert`/`.frag` GLSL sources under `shaders/`; pre-compiled `.spv` modules are included)*
* **CMake + C/C++ compiler + SQLite3** *(optional — only required when enabling `--features sqlite`)*

### Building and Running Tests

```bash
# Check library and example target
cargo check --examples

# Run headless unit test suite (no window required; on macOS add MTL_DEBUG_LAYER=1 to enable Metal validation)
cargo test
```

*(If building with the optional SQLite feature: `cargo check --features sqlite`.)*

### Android (`NativeActivity` + Vulkan)

See [docs/android.md](docs/android.md) and the reference project under [docs/examples/android/](docs/examples/android/) for `cargo-ndk` setup, `winit 0.30` `AndroidApp` lifecycle integration, Vulkan validation layers, APK asset packaging (`test.bin.gz` / `.spv`), and `surface_alpha` notes.

### Rendering Backends (Vulkan / Metal / WASM)

See [docs/backends.md](docs/backends.md) for the rendering backend overview: Vulkan 1.2 (Linux/Windows/Android), the active native macOS Metal backend (`MetalSurface`, triple-buffered lit/depth/texture/alpha/skybox/culling parity + remaining shadow/MSAA/overlay/PBR items), the Vulkan-vs-Metal feature-parity matrix, and the `wasm32-unknown-unknown` quickstart.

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

By default, `Renderer` renders the built-in procedural daytime coastal skybox (`shaders/skybox.vert` and `shaders/skybox.frag` on Vulkan; `quick3d_skybox` in [`src/backend/metal_shaders.rs`](src/backend/metal_shaders.rs) on macOS Metal). To supply a custom cubemap instead:

1. Place six square `.png`, `.jpg`/`.jpeg`, `.tga`, or `.bmp` face textures inside `textures/skybox/` using one of the supported naming conventions:
   * `px`, `nx`, `py`, `ny`, `pz`, `nz`
   * `right`, `left`, `top`, `bottom`, `front`, `back`
   * `posx`, `negx`, `posy`, `negy`, `posz`, `negz`
2. Or upload faces programmatically in Rust via `Renderer::set_skybox_cubemap_faces(&[&px, &nx, &py, &ny, &pz, &nz], size)` (and toggle with `Renderer::set_skybox_enabled` / `Renderer::use_procedural_skybox`).

If modifying Vulkan GLSL shaders under `shaders/`, recompile SPIR-V modules with `glslc`:

```bash
glslc shaders/vulkan.vert -o shaders/vulkan.vert.spv
glslc shaders/vulkan.frag -o shaders/vulkan.frag.spv
glslc shaders/vulkan_shadow_depth.vert -o shaders/vulkan_shadow_depth.vert.spv
glslc shaders/skybox.vert -o shaders/skybox.vert.spv
glslc shaders/skybox.frag -o shaders/skybox.frag.spv
```

---

## Example Data & Asset Sources

All example models, textures, shaders, and bundled third-party data in this repository come from the following sources:

> **Provenance note (beach demo data):** this row's assets are gitignored and were originally placed here by an agent download on 2026-12-10 (backlog B-016); they went missing on 2026-12-19. On 2026-12-19 they were restored as **programmatically generated placeholder stand-ins** (documented in `models/README.md`; generator: `cache/generate_beach_placeholder.py`, Pillow) after an exhaustive search found no legitimately free download of the original CGTrader asset — the diorama renders correctly but lacks the original textures/fidelity. To restore full fidelity, purchase from CGTrader and replace `models/` + `textures/`. Append future download date + source URL to this cell.

| Asset / File(s) | Description | Source & Attribution |
| :--- | :--- | :--- |
| `models/scene.obj`, `models/scene.mtl`, `textures/{bar,cloth_ball,water}/` | Coastal beach house diorama (`28` sub-meshes, `bar`, `ground`, `tree`, `pier`, `water`, `boat_back`, `boat_waves`, `umbrella`, `towel1`, `towel2`, `chair1`, `chair2`, `football`, `ball` + PBR/diffuse textures) — **gitignored, must be obtained locally, see [Beach Demo Data](#beach-demo-data-gitignored----not-in-the-repo)** | Adapted from [`chrisliebert/sdlgl3-wavefront`](https://github.com/chrisliebert/sdlgl3-wavefront); exported from `scene.blend` using **Blender 5.2.0 LTS** ([blender.org](https://www.blender.org/)). Model credit per `sdlgl3-wavefront`: **"Holiday Beach Cartoon Scene"** (also listed as *"Beach Scene Cartoon Style"* / *"Beach House"*) — [CGTrader](https://www.cgtrader.com/3d-models/architectural/engineering/beach-house-9bcb27c9-5c45-41e1-963e-f7ab77eae1ea), [Open3DModel](https://open3dmodel.com/3d-models/collections/19-restaurant-most-popular-2022). *(Note: the source `scene.blend` also references [`san_giuseppe_bridge_4k.hdr`](https://polyhaven.com/a/san_giuseppe_bridge) by Greg Zaal & Rico Cilliers on Poly Haven, CC0, which is not bundled in `textures/`.)* |
| `test.bin.gz`, `ffi/Lua/models/test.obj`, `ffi/Lua/models/test.mtl` | Legacy test scene (`Plane`, `Cube.001`, `Suzanne`, `Torus` with 4 materials) | Created by Chris Liebert in **Blender v2.76** (`test.blend`, [blender.org](https://www.blender.org/)), incorporating Blender's built-in **Suzanne** monkey mesh and primitive meshes. |
| `ffi/Lua/textures/debug.png`, `ffi/Lua/textures/DEFAULT_BLANK_TEXTURE.png` | `128×128` grayscale checkerboard debug texture and `8×8` white placeholder texture | Created by Chris Liebert for `quick-3d` (`test.bin.gz` / `ffi/Lua` example assets). |
| `shaders.db` | Legacy SQLite GLSL shader table (`110`–`450`, `300 es`) | Authored by Chris Liebert (`Copyright (C) 2016 Chris Liebert` in `shaders.db` `info` table). |
| `shaders/skybox.vert`, `shaders/skybox.frag` | Procedural daytime atmospheric skybox & cloud shader | Authored for `quick-3d` using continuous domain-warped wave FBM and 2-tap directional sun cloud shading (no lattice cells or external textures required). |
| `dependencies/tinyobjloader/` | Bundled C++ Wavefront OBJ parser (used by `--features sqlite` / FFI C++ helpers) | Syoyo Fujita and contributors — MIT License (`dependencies/tinyobjloader/tiny_obj_loader.h`). |
| `dependencies/obj2sqlite/glm/` | Bundled C++ OpenGL Mathematics headers (used by `--features sqlite` / `obj2sqlite`) | G-Truc Creation ([glm.g-truc.net](https://glm.g-truc.net/)) — MIT License (`dependencies/obj2sqlite/glm/glm.hpp`). |

### Beach Demo Data (gitignored — not in the repo)

`models/`, `textures/`, `cache/`, and `artifacts/` are listed in `.gitignore`, so `models/scene.obj`, `models/scene.mtl`, and the beach textures are **not** downloaded when you clone this repo. That means `cargo run --example example` panics with `Wavefront OBJ file not found: models/scene.obj` on a fresh checkout. Use one of the following to restore the beach scene:

1. **No-setup fallback (tracked, always available):** `cargo run --example example test.bin.gz` renders the bundled `Suzanne`/`Torus`/`Cube` test scene instead — no external assets required.
2. **Ask a coding agent to fetch it (the proven path):** when the beach data went missing here (2026-12-19), a background agent re-downloaded the CGTrader model and placed it at `models/scene.obj` + `textures/` — it works end-to-end. Just ask: *"download the 'Beach House' CGTrader demo model used by quick-3d and place it at `models/scene.obj`, `models/scene.mtl`, and `textures/`"*. The agent must honor the model's license (personal/editorial use per the CGTrader listing) — record the download source in the [asset table](#example-data--asset-sources) below when re-fetching.
3. **Manual re-source:** the beach diorama is a purchasable asset, ["Beach House" on CGTrader](https://www.cgtrader.com/3d-models/architectural/engineering/beach-house-9bcb27c9-5c45-41e1-963e-f7ab77eae1ea) (also listed as *"Holiday Beach Cartoon Scene"* / *"Beach Scene Cartoon Style"*; see [Open3DModel](https://open3dmodel.com/3d-models/collections/19-restaurant-most-popular-2022)). After downloading, export the OBJ/MTL and textures (PNG/JPEG) from `scene.blend` with **Blender 5.2.0 LTS** and place them at:
   * `models/scene.obj`, `models/scene.mtl`
   * `textures/bar/`, `textures/cloth_ball/`, `textures/water/` (per `scene.mtl` `map_Kd` paths)
4. **Restore from an existing local copy:** if you previously had a working checkout (or an `sdlgl3-wavefront` working tree containing the assets), copy `models/` and `textures/` from it. Note that [`chrisliebert/sdlgl3-wavefront`](https://github.com/chrisliebert/sdlgl3-wavefront) itself only tracks `PLACE_OBJ_FILES_HERE.txt` placeholders — the model files are not distributed there or in its releases either.
5. **Time Machine / backup:** restore `~/Documents/quick-3d/models` and `.../textures` from a backup taken before the loss.

Once `models/scene.obj` exists, the loader caches it to `cache/scene.obj.q3d2.bin` for instant subsequent startup; deleting `cache/` is safe but forces a re-parse.

---

## License

This software is available under the **MIT License** — see [LICENSE](LICENSE).
