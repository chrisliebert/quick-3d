# FFI Header Codegen Evaluation (`genbind`) — GH #13

## Recommendation

**Use [`chrisliebert/rust-genbind`](https://github.com/chrisliebert/rust-genbind) (latest release: [`v0.2.1`](https://github.com/chrisliebert/rust-genbind/releases/tag/v0.2.1), commit `488b75c`) — do *not* adopt `cbindgen`.**

The earlier draft `cbindgen.toml` has been removed. `genbind` fits `quick-3d` directly:
- `--raw` omits `#include`, include guards, and `extern "C"` wrappers out of the box for LuaJIT `ffi.cdef()`, Python `cffi`, and SWIG.
- Zero-config syntax walk via `syn` (no `cbindgen.toml`, no `rustc`/macro expansion step).
- Provides `try_write_c_header_with_deps` for `build.rs` with `cargo:rerun-if-changed=...` support.
- `quick-3d` does not use `#[repr(C, packed)]` or `#[repr(C, align(N))]`, avoiding the `__attribute__` MSVC/SWIG limitation.

## Test Run Against `quick-3d` (`genbind` `v0.2.1`)

Command run locally (`rustc 1.94.1`, `genbind` `v0.2.1` / `488b75c`):

```sh
genbind --raw src/lib.rs quick3d_genbind_raw.h
```

Output summary compared against hand-maintained [`quick3d.h`](../quick3d.h):
- **`extern` functions:** `57` total emitted, **`52` unique** — exact match with all `52` exports in `quick3d.h` (0 missing, 0 extra).
- **`KeyCode` enum:** **`149` variants** — exact match with `quick3d.h`.
- **Opaque forward declarations emitted:** `DBLoader`, `EventBuffer`, `Display`, `ConsoleInput`, `Renderer`, `Shader`.
- **Duplicates emitted (blocker):** `free_db_loader`, `create_db_loader`, `create_renderer_from_db_loader`, `get_shader_from_dbloader`, and `obj2sqlite` each appear **twice** (both `#[cfg(feature = "sqlite")]` and `#[cfg(not(feature = "sqlite"))]` arms).
- **ABI bug in `Camera` struct:** `glam::Vec3` fields (`position`, `direction`, `right`, `up`) were emitted as `void*` instead of making `Camera` opaque or skipping it.
- **Extra internal structs emitted:** 8 internal Vulkan/shader `#[repr(C)]` structs (`VertexPbr`, `Vertex8f32`, `OverlayVertex`, `OverlayPushConstants`, `FrameUniforms`, `MaterialUniforms`, `PushConstants`, `SkyboxPushConstants`) not referenced by any `extern "C"` function.
- **Signature differences vs hand-written `quick3d.h`:**
  - `genbind` emits typed opaque pointers (`const Display*`, `Renderer*`, `Camera*`, etc.) rather than `typedef void* T;`.
  - `key_pressed` / `key_released` take `int keycode` (matching `libc::c_int` in `src/input.rs:373,383`) rather than `KeyCode`.
  - `shader_default` / `get_shader_*` emit `const void* _display` (matching the unused `_display` parameter type).

## Issues Filed on `chrisliebert/rust-genbind`

| Issue | Type | Summary |
| :--- | :--- | :--- |
| [rust-genbind#12](https://github.com/chrisliebert/rust-genbind/issues/12) | enhancement | Evaluate `#[cfg(feature = ...)]` (`--features` / `HeaderOptions`) so duplicate `sqlite`/`not(sqlite)` declarations aren't emitted (main blocker) |
| [rust-genbind#9](https://github.com/chrisliebert/rust-genbind/issues/9) | bug | Do not substitute `void*` for unknown/external by-value fields (`glam::Vec3`) inside `#[repr(C)]` structs (`Camera`) |
| [rust-genbind#10](https://github.com/chrisliebert/rust-genbind/issues/10) | enhancement | Add opt-in `--exported-only` / `HeaderOptions::exported_only(true)` to omit internal `#[repr(C)]` structs |
| [rust-genbind#11](https://github.com/chrisliebert/rust-genbind/issues/11) | bug | Bump `Cargo.toml` `version` from `0.2.0` to match the `v0.2.1` release tag |

*(Existing [rust-genbind#2](https://github.com/chrisliebert/rust-genbind/issues/2) also tracks publishing `genbind` to crates.io — until then, `Cargo.toml` must reference the Git repo/tag.)*

## Integration Status in `quick-3d`

`Cargo.toml` and `build.rs` are **not modified yet** because:
1. Stream `core` (`src/**,shaders/**,examples/**,build.rs,Cargo.toml`) is currently reserved by `lane-s3-l1` (`B-027`).
2. `genbind` `v0.2.1` cannot yet replace `quick3d.h` directly without hitting [rust-genbind#12](https://github.com/chrisliebert/rust-genbind/issues/12) (5 duplicate `sqlite` declarations) and [rust-genbind#9](https://github.com/chrisliebert/rust-genbind/issues/9) (corrupted `Camera` struct layout).

## Next Steps (Once `core` Is Released & Upstream Issues Land)

1. Add `genbind` to `[build-dependencies]` in `Cargo.toml` via git tag (or crates.io once [rust-genbind#2](https://github.com/chrisliebert/rust-genbind/issues/2) lands):
   ```toml
   [build-dependencies]
   genbind = { git = "https://github.com/chrisliebert/rust-genbind", tag = "v0.2.x" }
   ```
   *(Note: `genbind` requires Rust `>= 1.85`; this host runs `rustc 1.94.1`.)*
2. Wire `genbind::try_write_c_header_with_deps` in `build.rs` with `HeaderOptions::new().raw(true)` (and active features / `exported_only(true)` once #12 and #10 ship), or run `genbind --raw` as a CI drift check in `.github/workflows/ci.yml`.
3. Update `ffi/Lua/quick3d.lua`, `ffi/Python/quick3dwrapper.py`, and `quick3d.i` for opaque struct pointer typedefs (`typedef struct Camera Camera;`) if replacing `typedef void* T;`.
4. Note: `key_pressed` / `key_released` in `src/input.rs` take `libc::c_int` while `quick3d.h` declares `KeyCode` — decide whether to change the Rust parameter type to `KeyCode` or keep `int`.
