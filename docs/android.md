# Android Vulkan Integration Guide (`quick-3d` 0.2.0)

This guide covers building and packaging **`quick-3d`** (`0.2.0`) for Android using **Vulkan 1.2** (`ash 0.38` + `ash-window 0.13`), **`winit 0.30`** (`android-activity 0.6`), and **`cargo-ndk`**, using the complete reference project in [`docs/examples/android/`](examples/android/).

---

## Example Project Layout

| Path | Purpose |
| :--- | :--- |
| [`docs/examples/android/settings.gradle.kts`](examples/android/settings.gradle.kts) | Gradle repositories and `:app` module registration |
| [`docs/examples/android/build.gradle.kts`](examples/android/build.gradle.kts) | Root Android Gradle Plugin (`8.7.3`) & Kotlin (`2.0.21`) declarations |
| [`docs/examples/android/gradle.properties`](examples/android/gradle.properties) | Gradle JVM and AndroidX defaults |
| [`docs/examples/android/app/build.gradle.kts`](examples/android/app/build.gradle.kts) | ABI filters, `cargoNdkBuild` task, `jniLibs`, and APK asset sync (`test.bin.gz`, `*.spv`) |
| [`docs/examples/android/app/proguard-rules.pro`](examples/android/app/proguard-rules.pro) | R8/ProGuard keep rules for `NativeActivity` |
| [`docs/examples/android/app/src/main/AndroidManifest.xml`](examples/android/app/src/main/AndroidManifest.xml) | Vulkan 1.2 feature requirements and `android.app.lib_name` metadata |
| [`docs/examples/android/app/src/main/java/com/quick3d/android/Quick3dActivity.kt`](examples/android/app/src/main/java/com/quick3d/android/Quick3dActivity.kt) | Optional `NativeActivity` subclass enabling sticky immersive fullscreen |
| [`docs/examples/android/app/src/main/res/values/strings.xml`](examples/android/app/src/main/res/values/strings.xml) | App title string resource |
| [`docs/examples/android/app/src/main/res/values/themes.xml`](examples/android/app/src/main/res/values/themes.xml) | Non-translucent fullscreen theme (`windowIsTranslucent=false`) |
| [`docs/examples/android/rust/Cargo.toml`](examples/android/rust/Cargo.toml) | `cdylib` (`libquick3d_android.so`) depending on `quick3d` and `winit` (`android-native-activity`) |
| [`docs/examples/android/rust/src/lib.rs`](examples/android/rust/src/lib.rs) | `android_main(app: AndroidApp)` entrypoint, asset extraction, touch camera, and Vulkan loop |

---

## 1. NDK Toolchain Setup (`cargo-ndk`)

### Prerequisites

1. **Android SDK & NDK** (via Android Studio SDK Manager or `sdkmanager`):
   - Android SDK Platform **API 35** (`compileSdk = 35`, `minSdk = 26` for standard Vulkan support)
   - Android NDK **r27** (`27.2.12479018`) with `ANDROID_HOME` and `ANDROID_NDK_HOME` set
2. **Rust Android targets & `cargo-ndk`**:
   ```bash
   rustup target add aarch64-linux-android armv7-linux-androideabi x86_64-linux-android
   cargo install cargo-ndk
   ```

### Building the Native Shared Library

From [`docs/examples/android/rust/`](examples/android/rust/):

```bash
cargo ndk \
  -t arm64-v8a \
  -t armeabi-v7a \
  -t x86_64 \
  -p 26 \
  -o ../app/src/main/jniLibs \
  build --release
```

This writes `libquick3d_android.so` into `app/src/main/jniLibs/<abi>/`, matching `<meta-data android:name="android.app.lib_name" android:value="quick3d_android" />` in [`AndroidManifest.xml`](examples/android/app/src/main/AndroidManifest.xml).

The Gradle script [`app/build.gradle.kts`](examples/android/app/build.gradle.kts) automates both `cargoNdkBuild` and `syncQuick3dAssets` before `preBuild`, so a standard Android Studio or CLI Gradle build compiles the Rust `.so` and packages the APK:

```bash
cd docs/examples/android
./gradlew assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

> **Feature flag note:** Keep `quick3d`'s default features (`default = []`) on Android. Enabling `--features sqlite` causes `quick3d`'s `build.rs` to invoke `cmake` for the C++ `dependencies/` helpers and `rusqlite`, which requires configuring an Android NDK CMake toolchain and packaging `libc++_shared.so`.

---

## 2. `NativeActivity` vs. `GameActivity` (`winit 0.30`)

`winit 0.30` delegates Android lifecycle and input handling to `android-activity 0.6` and re-exports it at `winit::platform::android::activity::*`.

- **Do not** add a separate `android-activity` dependency in your app's `Cargo.toml`; duplicate glue crates produce linker conflicts on `android_main`.
- Choose exactly one `winit` backend feature:
  - **`android-native-activity`** *(used in [`rust/Cargo.toml`](examples/android/rust/Cargo.toml))*: works directly with `android.app.NativeActivity`. You can even omit [`Quick3dActivity.kt`](examples/android/app/src/main/java/com/quick3d/android/Quick3dActivity.kt) entirely by setting `android:hasCode="false"` and `android:name="android.app.NativeActivity"` in [`AndroidManifest.xml`](examples/android/app/src/main/AndroidManifest.xml).
  - **`android-game-activity`**: derives from `AppCompatActivity` for soft-keyboard (`GameTextInput`) and controller compatibility; requires adding the `androidx.games:games-activity` Jetpack dependency in `app/build.gradle.kts`.

---

## 3. Asset Packaging (`test.bin.gz` & SPIR-V `.spv`)

### Built-in vs. External Shaders

`Shader::default_vulkan()` embeds all five compiled Vulkan 1.2 SPIR-V modules directly into the Rust binary via `include_bytes!`:

- `shaders/vulkan.vert.spv` & `shaders/vulkan.frag.spv`
- `shaders/vulkan_shadow_depth.vert.spv`
- `shaders/skybox.vert.spv` & `shaders/skybox.frag.spv`

No runtime shader files are required on Android unless you want to hot-swap or override the main vertex/fragment stages with `Shader::from_spv_files(vert_spv, frag_spv)` (reusing the built-in shadow depth and skybox modules).

### Bundling `test.bin.gz` in APK `assets/`

In [`app/build.gradle.kts`](examples/android/app/build.gradle.kts):

1. `syncQuick3dAssets` copies `../../../../test.bin.gz` (and optional pre-compiled override `.spv` files from `target/` if desired) into `build/generated/quick3dAssets/` so binary files are never duplicated in git. Note that `build.rs` compiles `shaders/*.{vert,frag,comp}` into `$OUT_DIR/shaders/*.spv` automatically; default shaders are embedded into the binary and do not need to be copied from `shaders/`.
2. `androidResources { noCompress += listOf("spv", "gz", "bin") }` keeps assets uncompressed in the APK (allowing `AAssetManager` file-descriptor access if desired).

Because Android APK assets live inside the ZIP archive rather than on the POSIX filesystem, [`rust/src/lib.rs`](examples/android/rust/src/lib.rs) provides two options:

1. **Extract to internal storage (`Scene::from_compressed_binary_file`)**: copy `test.bin.gz` from `app.asset_manager().open(...)` into `app.internal_data_path()` (`filesDir`) on first run and pass that path string to `Scene::from_compressed_binary_file(...)`.
2. **Stream directly from `AAsset` (`Scene::decode_from_reader`)**: wrap `app.asset_manager().open(...)` in `flate2::read::ZlibDecoder` and pass it straight to `Scene::decode_from_reader(&mut decoder)` without writing to `filesDir`.

> **Wavefront `.obj` cache note:** `Scene::from_obj_file` (`src/scene/mod.rs`) writes `Q3D2` caches to relative `cache/<name>_<hash>.q3d2.bin` under the process working directory. On Android, `/` is read-only — either call `std::env::set_current_dir(&internal_data_path)` before loading `.obj` assets or pre-convert scenes on desktop to `.bin.gz` / `.q3d2.bin`.

---

## 4. Vulkan Validation Layers on Android

`quick3d`'s `VulkanState::new` (`src/backend/vulkan/`) initializes Vulkan 1.2 (`vk::make_api_version(0, 1, 2, 0)`), queries platform surface extensions with `ash_window::enumerate_required_extensions` (`VK_KHR_surface` + `VK_KHR_android_surface` on Android), and leaves `enabled_layer_names` empty by default.

### Option A — Dynamic Injection via `adb` (Recommended for Debug APKs)

On Android 10+ (`API 29+`) with a debuggable APK, you can inject `VK_LAYER_KHRONOS_validation` without bundling `.so` layers into your Gradle `jniLibs/`:

1. Push `libVkLayer_khronos_validation.so` (matching your device ABI from the [Khronos Vulkan-ValidationLayers Android releases](https://github.com/KhronosGroup/Vulkan-ValidationLayers/releases)) to `/data/local/debug/vulkan/` or package it in `app/src/debug/jniLibs/<abi>/`.
2. Enable GPU debug layers for the app:
   ```bash
   adb shell settings put global enable_gpu_debug_layers 1
   adb shell settings put global gpu_debug_app com.quick3d.android
   adb shell settings put global gpu_debug_layers VK_LAYER_KHRONOS_validation
   ```
3. Run the app and filter logcat:
   ```bash
   adb logcat -s quick3d:V Vulkan:V Validation:V
   ```
4. Disable when finished:
   ```bash
   adb shell settings delete global enable_gpu_debug_layers
   adb shell settings delete global gpu_debug_app
   adb shell settings delete global gpu_debug_layers
   ```

### Option B — Bundling Validation Layers in `debug` `jniLibs`

Place `libVkLayer_khronos_validation.so` under `app/src/debug/jniLibs/<abi>/` (kept out of `release` builds) and pass `c"VK_LAYER_KHRONOS_validation"` in `vk::InstanceCreateInfo::enabled_layer_names` (plus `ash::ext::debug_utils::NAME` if routing validation callbacks to `log::warn!`/`logcat`).

---

## 5. `surface_alpha` (`VkCompositeAlphaFlagsKHR`) & Lifecycle Notes

### `surface_alpha` / `composite_alpha`

In `src/backend/vulkan/` (`create_swapchain`), `quick3d` selects the first supported swapchain composite alpha mode in this order:

```rust
[
    vk::CompositeAlphaFlagsKHR::OPAQUE,
    vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
    vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED,
    vk::CompositeAlphaFlagsKHR::INHERIT,
]
```

Desktop Vulkan drivers almost always support `OPAQUE`, whereas many Android SurfaceFlinger drivers (Adreno, Mali, PowerVR) advertise **`INHERIT`** (and sometimes `POST_MULTIPLIED` or `PRE_MULTIPLIED`) instead of `OPAQUE`. When `INHERIT` is selected:

- Compositing transparency is controlled by the Android window theme and the alpha values written into the swapchain color attachment.
- [`themes.xml`](examples/android/app/src/main/res/values/themes.xml) sets `<item name="android:windowIsTranslucent">false</item>` and a solid `windowBackground` so SurfaceFlinger treats the window as opaque.
- In `quick3d`'s default shaders:
  - `shaders/vulkan.frag` outputs `alpha = (texColor.a < 0.01) ? 1.0 : texColor.a`.
  - `shaders/skybox.frag` outputs `1.0` alpha for the built-in procedural skybox, and samples `texture(skyboxCubemap, dir)` verbatim when custom cubemap faces are uploaded via `Renderer::set_skybox_cubemap_faces`.
  - If you supply translucent RGBA textures or a custom cubemap with `< 1.0` alpha on a translucent Android activity, background UI can bleed through unless you force `1.0` alpha or keep `windowIsTranslucent = false`.

### Surface Lifecycle (`Resumed` / `Suspended`) & `quick3d 0.2.0` `Display` Bridge

Android's `ANativeWindow` (and therefore `RawWindowHandle::AndroidNdk` used by `ash_window::create_surface`) is **only valid between `Event::Resumed` (`MainEvent::InitWindow`) and `Event::Suspended` (`MainEvent::TerminateWindow`)**:

1. **`resumed(&mut self, event_loop: &ActiveEventLoop)`**: create the `winit::window::Window` and initialize Vulkan (`VkSurfaceKHR`, `VkSwapchainKHR`, `Renderer::new`).
2. **`suspended(&mut self, _event_loop: &ActiveEventLoop)`**: drop `Renderer` (destroying the swapchain and surface via `device_wait_idle`) **before** dropping `Window` and returning from `TerminateWindow`, otherwise Vulkan surface destruction races with Android destroying `ANativeWindow`.
3. **Orientation / `VK_SUBOPTIMAL_KHR` & `pre_transform`**: `src/backend/vulkan/` sets `pre_transform(caps.current_transform)` during swapchain creation and handles `suboptimal` / `ERROR_OUT_OF_DATE_KHR` in `render_frame` by flagging `swapchain_dirty = true` and recreating the swapchain. Match `WindowEvent::Resized(new_size)` with `camera = camera.set_aspect(new_size.width as f32, new_size.height as f32)`, and note `render_frame` already skips rendering cleanly when `inner_size()` is `(0, 0)` while backgrounded.

**Important `quick3d 0.2.0` `Display` note:**
In `quick3d 0.2.0`, `quick3d::display::Display::new` (`src/platform/display.rs`) calls desktop `EventLoop::new()`, which panics on Android because `winit 0.30` requires `EventLoop::builder().with_android_app(app).build()` inside `android_main(app: AndroidApp)`. To run `Renderer::new(&display, scene)` and `renderer.render(&display, &shader, &camera)` directly inside [`android_main`](examples/android/rust/src/lib.rs), expose an Android-friendly window wrapper on `Display` in `src/platform/display.rs` (for example, storing `event_loop: Option<EventLoop<()>>` and adding `Display::from_window(window: Window) -> Self` alongside `Display::new`). The same requirement applies if invoking the C FFI (`quick3d.h` `create_display` / `create_renderer_from_compressed_binary`) from JNI.

### Touch Input Mapping

Desktop [`examples/basic.rs`](../examples/basic.rs) uses `CursorMoved` + `KeyboardInput`. On Android, `winit 0.30` translates `MotionEvent` into `WindowEvent::Touch(Touch { id, phase, location, .. })`. [`TouchCameraController`](examples/android/rust/src/lib.rs) maps:

- **Single-finger drag (`TouchPhase::Moved`)** → `Camera::aim(dx, dy)` (pitch clamped to `[-1.55, 1.55]` radians)
- **Two or more simultaneous touches** → `Camera::move_forward(speed * dt)`
