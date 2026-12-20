//! Reference Android `NativeActivity` integration for `quick-3d` (0.2.0).
//!
//! Architecture & `quick3d 0.2.0` lifecycle notes:
//! - On Android, `winit 0.30` requires passing `AndroidApp` from `android_main(app: AndroidApp)`
//!   into `EventLoop::builder().with_android_app(app).build()`.
//! - Android's `ANativeWindow` (and thus `VkSurfaceKHR` via `ash-window 0.13`) is only valid
//!   between `ApplicationHandler::resumed` (`MainEvent::InitWindow`) and
//!   `ApplicationHandler::suspended` (`MainEvent::TerminateWindow`).
//! - In `quick3d 0.2.0`, `quick3d::display::Display::new` (`src/display.rs`) creates its own
//!   desktop `EventLoop::new()`. To run `Renderer::new(&display, scene)` inside an Android
//!   `ApplicationHandler`, add a small Android constructor on `Display` (e.g.
//!   `Display::from_android_window(window)`) as documented in `docs/android.md`.

use std::collections::HashMap;
use std::io::Read;
use std::path::Path;

use flate2::read::ZlibDecoder;
use glam::Vec3;
use quick3d::camera::Camera;
use quick3d::common::BoundingSphere;
use quick3d::display::Display;
use quick3d::renderer::Renderer;
use quick3d::scene::{Scene, SceneError};
use quick3d::shader::{Shader, ShaderError};

/// Load a compressed binary scene (such as `test.bin.gz`) from a filesystem path.
///
/// On Android, extract `assets/test.bin.gz` into `app.internal_data_path()` on startup
/// so `Scene::from_compressed_binary_file` can read it with standard file I/O.
pub fn load_scene_from_path(path: &Path) -> Result<Scene, SceneError> {
    Scene::from_compressed_binary_file(path.to_string_lossy().into_owned())
}

/// Decode a zlib-compressed legacy binary scene (e.g. `test.bin.gz`) directly from
/// any `Read` stream such as an Android `AAsset` without writing a temp file.
pub fn decode_compressed_scene_reader<R: Read>(reader: R) -> Result<Scene, SceneError> {
    let mut decoder = ZlibDecoder::new(reader);
    Scene::decode_from_reader(&mut decoder)
}

/// Load the built-in Vulkan 1.2 SPIR-V shader bundle (`shaders/*.spv` embedded via
/// `include_bytes!`), or load custom `.spv` overrides extracted from APK assets.
pub fn load_shader(custom_vert_spv: Option<&Path>, custom_frag_spv: Option<&Path>) -> Result<Shader, ShaderError> {
    match (custom_vert_spv, custom_frag_spv) {
        (Some(vert), Some(frag)) if vert.is_file() && frag.is_file() => {
            Shader::from_spv_files(vert, frag)
        }
        _ => Shader::default_vulkan(),
    }
}

/// Compute initial `Camera::look_at` framing matching `examples/basic.rs`:
/// an elevated 3/4 view for `test.bin.gz` (which contains `Torus`), or a
/// bounding-sphere-derived framing for arbitrary scenes.
pub fn initial_camera_for_scene(
    width: u32,
    height: u32,
    has_torus: bool,
    bounds: BoundingSphere,
) -> Camera {
    let w = width.max(1) as f32;
    let h = height.max(1) as f32;
    if has_torus {
        Camera::look_at(
            w,
            h,
            Vec3::new(7.2, 4.6, 11.2),
            Vec3::new(1.0, 1.2, 1.4),
        )
    } else {
        let eye = bounds.center + Vec3::new(0.0, bounds.radius * 0.16, bounds.radius * 1.05);
        let target = bounds.center + Vec3::new(0.0, -bounds.radius * 0.03, 0.0);
        Camera::look_at(w, h, eye, target)
    }
}

/// Multi-touch camera controller:
/// - 1 finger drag: aim camera (`Camera::aim`, pitch clamped to `[-1.55, 1.55]` rad)
/// - 2+ fingers active: glide forward (`Camera::move_forward`)
#[derive(Default)]
pub struct TouchCameraController {
    active_touches: HashMap<u64, (f64, f64)>,
    primary_id: Option<u64>,
    aim_sensitivity: f64,
}

impl TouchCameraController {
    pub fn new(aim_sensitivity: f64) -> Self {
        Self {
            active_touches: HashMap::new(),
            primary_id: None,
            aim_sensitivity,
        }
    }

    pub fn on_touch_start(&mut self, id: u64, x: f64, y: f64) {
        self.active_touches.insert(id, (x, y));
        if self.primary_id.is_none() {
            self.primary_id = Some(id);
        }
    }

    pub fn on_touch_move(&mut self, id: u64, x: f64, y: f64, camera: Camera) -> Camera {
        let Some(prev) = self.active_touches.insert(id, (x, y)) else {
            return camera;
        };
        if self.primary_id == Some(id) && self.active_touches.len() == 1 {
            let dx = (prev.0 - x) * self.aim_sensitivity;
            let dy = (prev.1 - y) * self.aim_sensitivity;
            camera.aim(dx, dy)
        } else {
            camera
        }
    }

    pub fn on_touch_end(&mut self, id: u64) {
        self.active_touches.remove(&id);
        if self.primary_id == Some(id) {
            self.primary_id = self.active_touches.keys().next().copied();
        }
    }

    pub fn clear(&mut self) {
        self.active_touches.clear();
        self.primary_id = None;
    }

    pub fn step_motion(&self, camera: Camera, base_speed: f32, dt: f32) -> Camera {
        if self.active_touches.len() >= 2 {
            camera.move_forward(base_speed * dt)
        } else {
            camera
        }
    }
}

/// Render a frame using `quick3d::renderer::Renderer` and `quick3d::display::Display`.
pub fn render_scene_frame(
    renderer: &Renderer,
    display: &Display,
    shader: &Shader,
    camera: &Camera,
) -> Result<(), quick3d::renderer::RendererError> {
    renderer.render(display, shader, camera)
}

#[cfg(target_os = "android")]
mod android_entry {
    use std::ffi::CString;
    use std::fs;
    use std::io;
    use std::path::{Path, PathBuf};
    use std::time::Instant;

    use winit::application::ApplicationHandler;
    use winit::event::{TouchPhase, WindowEvent};
    use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
    use winit::platform::android::activity::AndroidApp;
    use winit::platform::android::EventLoopBuilderExtAndroid;
    use winit::window::{Window, WindowAttributes, WindowId};

    use super::*;

    /// Extract a file from APK `assets/` into `internal_data_path()` so file-based
    /// loaders like `Scene::from_compressed_binary_file` and `Shader::from_spv_files`
    /// can read it directly via `std::fs`.
    fn extract_asset_to_internal(
        app: &AndroidApp,
        asset_name: &str,
        dest_dir: &Path,
    ) -> io::Result<PathBuf> {
        let dest = dest_dir.join(asset_name);
        if dest.is_file() {
            return Ok(dest);
        }
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent)?;
        }
        let c_name = CString::new(asset_name)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
        let mut asset = app.asset_manager().open(&c_name).ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, format!("missing APK asset {asset_name}"))
        })?;
        let mut out = fs::File::create(&dest)?;
        io::copy(&mut asset, &mut out)?;
        Ok(dest)
    }

    struct AndroidQuick3dApp {
        app: AndroidApp,
        scene_path: PathBuf,
        shader: Shader,
        window: Option<Window>,
        // Once `Display::from_android_window(window)` is added to `src/display.rs`
        // (see docs/android.md), hold `Option<Display>` and `Option<Renderer>` here
        // and drop both in `suspended()` before `ANativeWindow` is destroyed.
        camera: Camera,
        touch: TouchCameraController,
        last_frame: Instant,
    }

    impl AndroidQuick3dApp {
        fn new(app: AndroidApp, scene_path: PathBuf, shader: Shader) -> Self {
            Self {
                app,
                scene_path,
                shader,
                window: None,
                camera: Camera::new(1280.0, 720.0),
                touch: TouchCameraController::new(0.25),
                last_frame: Instant::now(),
            }
        }

        fn init_surface_and_renderer(&mut self, window: Window) {
            let size = window.inner_size();
            let _scene = load_scene_from_path(&self.scene_path)
                .expect("Failed to load test.bin.gz from internal storage");

            // Bridge point for `quick3d 0.2.0` (`docs/android.md` § "Display & Lifecycle Bridge"):
            //   let display = Display::from_android_window(window);
            //   let renderer = Renderer::new(&display, scene).expect("Vulkan Renderer::new failed");
            //   let has_torus = renderer.get_mesh("Torus").is_ok();
            //   self.camera = initial_camera_for_scene(size.width, size.height, has_torus, renderer.scene_bounds());
            self.camera = initial_camera_for_scene(
                size.width,
                size.height,
                true,
                BoundingSphere {
                    center: Vec3::ZERO,
                    radius: 8.0,
                },
            );
            self.window = Some(window);
        }
    }

    impl ApplicationHandler for AndroidQuick3dApp {
        fn resumed(&mut self, event_loop: &ActiveEventLoop) {
            // Android emits `Resumed` on `MainEvent::InitWindow`; only now is
            // `RawWindowHandle::AndroidNdk` (`ANativeWindow`) valid for Vulkan surface creation.
            if self.window.is_none() {
                match event_loop.create_window(WindowAttributes::default().with_title("quick-3d")) {
                    Ok(window) => {
                        window.request_redraw();
                        self.init_surface_and_renderer(window);
                    }
                    Err(err) => log::error!("Failed to create Android winit Window: {err}"),
                }
            }
        }

        fn suspended(&mut self, _event_loop: &ActiveEventLoop) {
            // Android emits `Suspended` on `MainEvent::TerminateWindow`.
            // Drop `Renderer` (destroying `VkSwapchainKHR` and `VkSurfaceKHR`) BEFORE
            // dropping `Window` / returning from `MainEvent::TerminateWindow`.
            self.touch.clear();
            self.window = None;
        }

        fn window_event(
            &mut self,
            event_loop: &ActiveEventLoop,
            _window_id: WindowId,
            event: WindowEvent,
        ) {
            match event {
                WindowEvent::CloseRequested | WindowEvent::Destroyed => {
                    event_loop.exit();
                }
                WindowEvent::Resized(new_size) => {
                    if new_size.width > 0 && new_size.height > 0 {
                        self.camera = self
                            .camera
                            .set_aspect(new_size.width as f32, new_size.height as f32);
                    }
                }
                WindowEvent::Touch(touch) => match touch.phase {
                    TouchPhase::Started => {
                        self.touch
                            .on_touch_start(touch.id, touch.location.x, touch.location.y);
                    }
                    TouchPhase::Moved => {
                        self.camera = self.touch.on_touch_move(
                            touch.id,
                            touch.location.x,
                            touch.location.y,
                            self.camera.clone(),
                        );
                    }
                    TouchPhase::Ended | TouchPhase::Cancelled => {
                        self.touch.on_touch_end(touch.id);
                    }
                },
                WindowEvent::RedrawRequested => {
                    let now = Instant::now();
                    let dt = now
                        .duration_since(self.last_frame)
                        .as_secs_f32()
                        .clamp(0.0001, 0.05);
                    self.last_frame = now;

                    self.camera = self.touch.step_motion(self.camera.clone(), 2.0, dt);

                    // With `Display::from_android_window` + `Renderer` stored on `self`:
                    //   if let (Some(renderer), Some(display)) = (&self.renderer, &self.display) {
                    //       let _ = render_scene_frame(renderer, display, &self.shader, &self.camera);
                    //   }
                    let _ = (&self.app, &self.shader);

                    if let Some(window) = &self.window {
                        window.request_redraw();
                    }
                }
                _ => {}
            }
        }

        fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
            if let Some(window) = &self.window {
                window.request_redraw();
            }
        }
    }

    #[no_mangle]
    pub extern "C" fn android_main(app: AndroidApp) {
        let data_dir = app
            .internal_data_path()
            .expect("Android internal_data_path unavailable");

        // Ensure `test.bin.gz` from `app/src/main/assets/` is extracted for `Scene::from_compressed_binary_file`.
        let scene_path = extract_asset_to_internal(&app, "test.bin.gz", &data_dir)
            .expect("Failed to extract test.bin.gz from APK assets");

        // Optional custom SPIR-V overrides (falls back to built-in `Shader::default_vulkan()`).
        let vert_override = extract_asset_to_internal(&app, "shaders/vulkan.vert.spv", &data_dir).ok();
        let frag_override = extract_asset_to_internal(&app, "shaders/vulkan.frag.spv", &data_dir).ok();
        let shader = load_shader(vert_override.as_deref(), frag_override.as_deref())
            .expect("Failed to load Vulkan SPIR-V shader bundle");

        let mut builder = EventLoop::builder();
        builder.with_android_app(app.clone());
        let event_loop = builder.build().expect("Failed to build Android EventLoop");
        event_loop.set_control_flow(ControlFlow::Poll);

        let mut handler = AndroidQuick3dApp::new(app, scene_path, shader);
        let _ = event_loop.run_app(&mut handler);
    }
}
