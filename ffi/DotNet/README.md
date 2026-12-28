# Quick3D .NET Bindings (`ffi/DotNet`)

Modern P/Invoke bindings for the `quick-3d` C11 ABI (`quick3d.h` v0.2.0), targeting **.NET 11** (`net11.0`) with zero NuGet or SWIG dependencies. Object resources use generation-checked 64-bit handles, not native pointers; handles are thread-local and must be disposed on their creating thread. Raw texture buffers and console string allocations remain pointer-based.

## Layout

- `Quick3D/` — class library using source-generated `[LibraryImport("quick3d")]` declarations covering all **118** `extern` functions and **149** `KeyCode` variants, `NativeLibrary.SetDllImportResolver`, and `IDisposable` wrappers (`Display`, `Camera`, `Renderer`, `Shader`, `EventBuffer`, `ConsoleReader`, `DbLoader`, `Quick3DUtil`, plus `BackendKind` / `BackendCapabilities` helpers; **85 / 118** high-level managed wrapper methods).
- `Example/` — interactive viewer with `--smoke` and `--help` support.
- `Quick3D.Tests/` — standalone offline test runner (`--headless` and full hidden-display GPU mode) including live `quick3d.h` ABI drift checks.

## Prerequisites

1. Build the native `quick3d` shared library from the repository root:
   ```sh
   cargo build --lib
   ```
   The resolver automatically searches `QUICK3D_LIB_DIR`, the app base directory, and parent `target/{debug,release}` folders for `quick3d.dll` / `libquick3d.so` / `libquick3d.dylib`.
2. .NET SDK 11 (`net11.0`).

> **Windows note:** `winit 0.30` calls `OleInitialize()` when creating a display, so the entry-point thread must be STA (`[STAThread]` on `Main`).

## Commands

```sh
# Build everything
dotnet build ffi/DotNet/Quick3D/Quick3D.csproj
dotnet build ffi/DotNet/Example/Example.csproj
dotnet build ffi/DotNet/Quick3D.Tests/Quick3D.Tests.csproj

# Headless ABI drift & OBJ conversion tests (no GPU/window)
dotnet run --project ffi/DotNet/Quick3D.Tests -- --headless

# Full smoke test (hidden Vulkan/Metal display + shaders + render)
dotnet run --project ffi/DotNet/Quick3D.Tests

# Example smoke render / interactive viewer
dotnet run --project ffi/DotNet/Example -- --smoke
dotnet run --project ffi/DotNet/Example
```
