# Quick3D Lua Bindings

Lua and LuaJIT bindings for `quick-3d` built on [`quick3d.h`](../../quick3d.h) and [`quick3d.i`](../../quick3d.i).

See [`docs/ffi.md`](../../docs/ffi.md) for an overview of all language wrappers.

## Modes

- **LuaJIT FFI (default under `luajit`):** `quick3d_init_luajitffi` parses [`quick3d.h`](../../quick3d.h) via `ffi.cdef` and loads the `quick3d` shared library directly — no SWIG or C compiler is needed at runtime.
- **SWIG C module (standard `lua` or `--noluajitffi`):** builds `quick3dwrapper.so` / `quick3dwrapper.dll` via CMake (`>= 3.16`), SWIG, and your local Lua development headers (`LUA_INCLUDE_DIR` and `LUA_LIBRARIES`).

## Building

From the repository root, build the `quick3d` shared library first (or let `quick3d.lua` invoke `cargo build --lib` if missing):

```sh
cargo build --lib
# Optional release / sqlite feature builds:
cargo build --lib --release
cargo build --lib --features sqlite
```

Run the Cargo wrapper check & test crate:

```sh
cargo test --manifest-path ffi/Lua/Cargo.toml
```

## Running the Example and Smoke Test

From `ffi/Lua`:

```sh
luajit test.lua
luajit example.lua
```

With standard Lua (requires the SWIG wrapper built via CMake):

```sh
lua test.lua
lua example.lua
```

Both `example.lua` and `test.lua` accept optional arguments:

- `--noluajitffi` — force loading the SWIG `quick3dwrapper` module even under LuaJIT
- `release` — look under `target/release` instead of `target/debug`
- `sqlite` — build with `--features sqlite` when auto-building the library

In the interactive example (`example.lua`), move with `W`/`A`/`S`/`D`, aim with left-mouse drag, and press `Escape` (or type `quit` in stdin) to exit.
