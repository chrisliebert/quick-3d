# FFI Header Codegen Evaluation (`genbind`) — GH #13

> **Historical evaluation snapshot:** Measurements below (`52/52` exports) were recorded when integrating `genbind` `v0.2.2`. The checked-in [`quick3d.h`](../quick3d.h) now exports **118** `extern` functions (see [`ffi.md`](ffi.md) and [`ffi/c-abi-coverage.md`](../ffi/c-abi-coverage.md)).

## Recommendation

**Use [`chrisliebert/rust-genbind`](https://github.com/chrisliebert/rust-genbind) (latest release: [`v0.2.2`](https://github.com/chrisliebert/rust-genbind/releases/tag/v0.2.2), commit `f4a8e9b`) — do *not* adopt `cbindgen`.**

The earlier draft `cbindgen.toml` has been removed. `genbind` fits `quick-3d` directly:
- `--raw` omits `#include`, include guards, and `extern "C"` wrappers out of the box for LuaJIT `ffi.cdef()`, Python `cffi`, and SWIG.
- Zero-config syntax walk via `syn` (no `cbindgen.toml`, no `rustc`/macro expansion step).
- Provides `try_write_c_header_with_deps` for `build.rs` with `cargo:rerun-if-changed=...` support.
- `quick-3d` does not use `#[repr(C, packed)]` or `#[repr(C, align(N))]`, avoiding the `__attribute__` MSVC/SWIG limitation.

## Test Run Against `quick-3d` (`genbind` `v0.2.2`)

Command run locally (`genbind` `v0.2.2` / `f4a8e9b` via `C:\Users\cbert\Projects\rust-genbind`):

```sh
genbind --raw --exported-only src/lib.rs <out.h>
genbind --raw --exported-only --features sqlite src/lib.rs <out_sqlite.h>
```

Output summary compared against hand-maintained [`quick3d.h`](../quick3d.h):
- **`extern` functions:** **`52/52`** unique exports for **both** default and `--features sqlite` (exit code `0`, `0` missing, `0` extra, **`0` duplicates**).
- **LuaJIT `ffi.cdef()` clean:** `--raw` emitted zero `#include`, `#ifndef`, `#ifdef`, `extern "C"`, or `__attribute__` directives.
- **Strict by-value handling (`#9` resolved):** `Camera` contains external `Vec3` and was cleanly emitted as `typedef struct Camera Camera;` with a diagnostic warning instead of substituting `void*`.
- **Reachability filtering (`#10` resolved):** `--exported-only` omitted all 8 internal Vulkan/shader `#[repr(C)]` structs (`VertexPbr`, `Vertex8f32`, `OverlayVertex`, `OverlayPushConstants`, `FrameUniforms`, `MaterialUniforms`, `PushConstants`, `SkyboxPushConstants`). Emitted only `EventBuffer`, `Display`, `ConsoleInput`, `Renderer`, `Shader`, `Camera`, and `Mouse` (plus `DBLoader` under `--features sqlite`).
- **Default vs `--features sqlite` diff (`#12` resolved):** Only `typedef struct DBLoader DBLoader;` and 4 signatures (`free_db_loader`, `create_db_loader`, `create_renderer_from_db_loader`, `get_shader_from_dbloader`) differed (`void*` vs `DBLoader*`).
- **Remaining differences vs hand-written `quick3d.h`:**
  - `genbind` emits typed opaque pointers (`const Display*`, `Renderer*`, `Camera*`, etc.) rather than `typedef void* T;`.
  - `key_pressed` / `key_released` in `src/platform/input.rs` take `libc::c_int` instead of `KeyCode`, so `--exported-only` treats `KeyCode` as unreachable and omits the `149`-variant enum (changing those two parameter types to `KeyCode` causes `--exported-only` to emit it).
  - `shader_default` / `get_shader_*` emit `const void* _display` (matching the unused `_display` parameter type).

## Upstream Issues on `chrisliebert/rust-genbind`

| Issue | Type | Status | Summary |
| :--- | :--- | :---: | :--- |
| [rust-genbind#12](https://github.com/chrisliebert/rust-genbind/issues/12) | enhancement | **Fixed in `v0.2.2`** | Evaluate `#[cfg(feature = ...)]` (`--features` / `HeaderOptions`) so duplicate `sqlite`/`not(sqlite)` declarations aren't emitted |
| [rust-genbind#9](https://github.com/chrisliebert/rust-genbind/issues/9) | bug | **Fixed in `v0.2.2`** | Do not substitute `void*` for unknown/external by-value fields (`glam::Vec3`) inside `#[repr(C)]` structs (`Camera`) |
| [rust-genbind#10](https://github.com/chrisliebert/rust-genbind/issues/10) | enhancement | **Fixed in `v0.2.2`** | Add opt-in `--exported-only` / `HeaderOptions::exported_only(true)` to omit internal `#[repr(C)]` structs |
| [rust-genbind#11](https://github.com/chrisliebert/rust-genbind/issues/11) | bug | **Fixed in `v0.2.2`** | Bump `Cargo.toml` `version` to `0.2.2` |

*(Existing [rust-genbind#2](https://github.com/chrisliebert/rust-genbind/issues/2) tracks publishing `genbind` to crates.io — until then, `Cargo.toml` must reference the Git repo tag `v0.2.2`.)*

## Integration Status in `quick-3d`

**Integrated (`genbind` `v0.2.2`, tag `ea8df4a2`).**

- [Cargo.toml](../Cargo.toml) adds `genbind = { git = "https://github.com/chrisliebert/rust-genbind", tag = "v0.2.2" }` under `[build-dependencies]`.
- [build.rs](../build.rs) runs `genbind` to emit `OUT_DIR/quick3d.h` (`--raw`, `--exported-only`, `features = ["sqlite"]`, plus the `KeyCode` enum verbatim from the full pass so `key_pressed`/`key_released` keep safe `libc::c_int` parameters without UB).
- [src/lib.rs](../src/lib.rs) includes `test_quick3d_header_matches_genbind`, enforcing zero drift between `OUT_DIR/quick3d.h` and checked-in [quick3d.h](../quick3d.h) on every `cargo test` run (local and CI).
- Updated callers to typed opaque pointers (`Display*`, `Camera*`, `Renderer*`, `Shader*`, `EventBuffer*`, `DBLoader*`, `ConsoleInput*`) in `ffi/C/src/{example,test}.c`, `ffi/Java/src/main/java/{Quick3DNativeWrapper,Camera,Display,Renderer,Shader,EventBuffer}.java`, and `ffi/Java/test.rs`.
- `ffi/Lua/quick3d.lua` (LuaJIT `ffi.cdef`) and `ffi/Python/quick3dwrapper.py` (`ctypes`) pass unchanged against the generated header.
