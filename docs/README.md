# quick-3d Documentation Index

Central map of documentation for **`quick-3d`** (`0.2.0`).

---

## Getting Started & Demos

| Document | Description |
| :--- | :--- |
| [`README.md`](../README.md) | Project overview, architecture layout, prerequisites, build commands, and rendering highlights |
| [`CHANGELOG.md`](../CHANGELOG.md) | Release history and `0.2.0` changes through Sprint S18 and post-S18 validation fixes |
| [`beach-scene.md`](beach-scene.md) | Setting up the coastal beach diorama (`models/scene.obj` + PBR textures) via `scripts/setup_beach_scene.py` |
| [`android.md`](android.md) | Android Vulkan 1.2 integration guide (`cargo-ndk`, `winit 0.30`, validation layers, APK packaging) |
| [`examples/android/README.md`](examples/android/README.md) | Quick build instructions for the reference Android `NativeActivity` project |

## Rendering, Backends & Terrain

| Document | Description |
| :--- | :--- |
| [`backends.md`](backends.md) | Vulkan 1.2 vs Apple Metal vs WebGPU (`wgpu 31` / WGSL) parity matrix, feature flags, browser viewer quickstart, and device-loss/downlevel guidance |
| [`rendering-features.md`](rendering-features.md) | Complete runtime API reference for S12–S18 rendering features (lighting, CSM, Forward3D, PBR, IBL/PCC, OIT, decals, HDR post stack, culling, GI, particles, skinning, morph targets, WebGPU) |
| [`feature-gallery.md`](feature-gallery.md) | Visual feature gallery with golden reference screenshots, copy-paste Rust examples, headless CLI commands, and per-feature E2E regression tests (GH #48) |
| [`heightfield.md`](heightfield.md) | CPU `Heightfield` terrain, sampling, ray casting, brush deformation, chunked quadtree/geomipmap LOD with skirts, and multi-layer texture splatting |

## Assets & Formats

| Document | Description |
| :--- | :--- |
| [`asset-formats.md`](asset-formats.md) | Importer/exporter support matrix (OBJ/MTL, glTF 2.0 animations/skinning/morph targets, Q3D2/Q3D3, SQLite, STL/3MF, inspection-only formats) |

## FFI & Web Bindings

| Document | Description |
| :--- | :--- |
| [`ffi.md`](ffi.md) | C11 ABI overview (`quick3d.h`, 118 exports), handle safety contract, and per-language wrapper guide (C, Python, Lua/LuaJIT, Java, .NET, TypeScript/WASM) |
| [`ffi/c-abi-coverage.md`](../ffi/c-abi-coverage.md) | Detailed export-by-export parity audit, S15–S18 API coverage, `catch_unwind` status, and proposed future C ABI signatures |
| [`ffi-codegen-eval.md`](ffi-codegen-eval.md) | Historical evaluation of `rust-genbind` vs `cbindgen` (GH #13) and `build.rs` header drift check |
| [`ffi/DotNet/README.md`](../ffi/DotNet/README.md) | .NET 11 (`net11.0`) `[LibraryImport]` P/Invoke bindings and test runner |
| [`ffi/Lua/README.md`](../ffi/Lua/README.md) | LuaJIT `ffi.cdef` and standard Lua + SWIG bindings |
| [`ffi/TypeScript/README.md`](../ffi/TypeScript/README.md) | Typed TypeScript `.d.ts` declarations for `wasm_scene` / WebGPU browser hosts |

## Research & Comparisons

| Document | Description |
| :--- | :--- |
| [`research/alt-framework-feature-deep-dive.md`](research/alt-framework-feature-deep-dive.md) | Architectural and feature comparison against OGRE 14, OGRE-Next 2.3/3.0, OpenSceneGraph 3.6.5, and VulkanSceneGraph 1.1.x |

## Planning & Backlog (Tool-Managed)

| Path | Description |
| :--- | :--- |
| [`backlog.md`](backlog.md) | Active backlog ledger (`172/172` done) — mutate **only** via `scripts/backlog.py`, never by hand |
| [`sprints/`](sprints/) | Generated per-sprint status reports (`sprint-s1.md` – `sprint-s18.md`) |
| [`AGENTS.md`](../AGENTS.md) | Contributor / autonomous agent coordination protocol and verification rules |
