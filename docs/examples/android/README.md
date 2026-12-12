# quick-3d Android Vulkan Example

Reference Android `NativeActivity` + `cargo-ndk` project for `quick-3d` (`0.2.0`).

See [docs/android.md](../../android.md) for full NDK setup, `winit 0.30` `AndroidApp` lifecycle notes, Vulkan validation layer configuration, asset packaging (`test.bin.gz` and `.spv`), and `surface_alpha` details.

## Quick Build

```bash
rustup target add aarch64-linux-android armv7-linux-androideabi x86_64-linux-android
cargo install cargo-ndk
./gradlew assembleDebug
```
