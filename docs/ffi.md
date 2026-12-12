# Language Bindings (`ffi/`)

`quick-3d` exports a C11 ABI declared in [`quick3d.h`](../quick3d.h) (52 `extern` functions and 149 `KeyCode` variants) together with a SWIG interface definition in [`quick3d.i`](../quick3d.i).

The core shared/static library is built from the repository root:

```sh
cargo build --lib
# Optional: enable SQLite scene/shader loader support
cargo build --lib --features sqlite
```

## Binding Status

| Language | Directory | Backend | Status | Verification |
| :--- | :--- | :--- | :---: | :--- |
| **C (C11)** | [`ffi/C`](../ffi/C) | CMake `>= 3.16` linking static or shared `quick3d` | Modernized | `cargo test --manifest-path ffi/C/Cargo.toml` |
| **Python 3** | [`ffi/Python`](../ffi/Python) | SWIG `_quick3dwrapper` with automatic `ctypes` fallback | Modernized | `python -B ffi/Python/test.py --headless` / `cargo test --manifest-path ffi/Python/Cargo.toml` |
| **Lua / LuaJIT** | [`ffi/Lua`](../ffi/Lua) | LuaJIT `ffi.cdef` or SWIG `quick3dwrapper` ([details](../ffi/Lua/README.md)) | Modernized | `luajit test.lua` / `cargo test --manifest-path ffi/Lua/Cargo.toml` |
| **Java 11** | [`ffi/Java`](../ffi/Java) | `AutoCloseable` wrappers + Gradle + SWIG JNI | Modernized | `cargo test --manifest-path ffi/Java/Cargo.toml` |
| **C#** | [`ffi/CSharp`](../ffi/CSharp) | Historical SWIG wrapper scaffolding | Legacy | Not updated to `quick3d.h` v0.2.0 |

## Per-Language Notes

### C ([`ffi/C`](../ffi/C))

- CMake (`>= 3.16`) target definitions live in [`ffi/C/src/CMakeLists.txt`](../ffi/C/src/CMakeLists.txt).
- Supports static linking by default and shared linking via `-DQUICK3D_SHARED=ON`, plus `-DQUICK3D_SQLITE=ON` when `quick3d` is built with `--features sqlite`.
- Includes an interactive viewer ([`ffi/C/src/example.c`](../ffi/C/src/example.c)) and an automated hidden-display smoke test ([`ffi/C/src/test.c`](../ffi/C/src/test.c)).

### Python ([`ffi/Python`](../ffi/Python))

- [`ffi/Python/quick3dwrapper.py`](../ffi/Python/quick3dwrapper.py) loads the compiled SWIG extension (`_quick3dwrapper` on `sys.path` or in `QUICK3D_PYTHON_SWIG_DIR`) when available and automatically falls back to `ctypes` against the `quick3d` shared library.
- Run [`ffi/Python/test.py`](../ffi/Python/test.py):
  - `python -B ffi/Python/test.py --headless` — verifies `KeyCode`, struct wrappers, and all 52 `quick3d.h` exports without opening a GPU/window context.
  - `python -B ffi/Python/test.py` — exercises hidden-display Vulkan initialization, shader validation, custom shader rendering, OBJ/Q3D2/`test.bin.gz` loading, and skybox toggles.
- Run `python -B ffi/Python/example.py` for the interactive window demo.

### Lua ([`ffi/Lua`](../ffi/Lua))

- Supports both LuaJIT FFI (`quick3d_init_luajitffi`, parsing [`quick3d.h`](../quick3d.h) directly) and standard Lua + SWIG (`quick3d_init` / `--noluajitffi`).
- See [`ffi/Lua/README.md`](../ffi/Lua/README.md) for full build and usage commands.

### Java ([`ffi/Java`](../ffi/Java))

- Provides `AutoCloseable` resource wrappers (`Display`, `Camera`, `Renderer`, `Shader`, `EventBuffer`) in [`ffi/Java/src/main/java/`](../ffi/Java/src/main/java/) targeting Java 11 with a Gradle build ([`ffi/Java/build.gradle`](../ffi/Java/build.gradle)).
- [`ffi/Java/src/main/java/Example.java`](../ffi/Java/src/main/java/Example.java) supports `--smoke` for headless/hidden-window verification as well as interactive controls (`W`/`A`/`S`/`D`, `Shift`, left-drag aim, `Esc`).
- `cargo test --manifest-path ffi/Java/Cargo.toml` validates shared-library ABI exports, compiles all Java sources + `quick3d.h` SWIG stubs with `javac -Xlint:deprecation,unchecked -Werror`, and exercises `Example --help` (and full native SWIG execution when SWIG/JNI are present).
