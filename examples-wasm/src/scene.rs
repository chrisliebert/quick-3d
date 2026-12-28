// Copyright (C) 2016-2026 Chris Liebert
// This software is available under the "MIT License" see LICENSE

//! Interactive WebGPU browser viewer example (`wasm_scene`, B-167).
//!
//! Build for browsers:
//! ```text
//! cargo build --example wasm_scene --release --target wasm32-unknown-unknown \
//!     --no-default-features --features webgpu,wasm-export
//! wasm-bindgen target/wasm32-unknown-unknown/release/examples/wasm_scene.wasm \
//!     --target web --out-dir examples-wasm/web/pkg-scene
//! ```
//! Then serve `examples-wasm/web/` and open `viewer.html`.

use std::cell::RefCell;
use std::f32::consts::{PI, TAU};
use std::io::Read;

use flate2::read::{GzDecoder, ZlibDecoder};
use glam::{Mat4, Vec3};
use quick3d::camera::Camera;
use quick3d::renderer_wasm::{
    TonemapMode, WebGpuBackendPreference, WebGpuConfig, WebGpuRenderer,
};
use quick3d::common::{AlphaMode, Material, Mesh, Vertex8f32};
use quick3d::scene::Scene;
use quick3d::shader::Shader;
use wasm_bindgen::prelude::*;

/// Maximum decompressed scene payload accepted in the browser (128 MiB).
const MAX_DECOMPRESSED_BYTES: u64 = 128 * 1024 * 1024;

/// Smoothed fly-camera controller matching `examples/common/mod.rs` (`FlyCameraController`),
/// adapted for browser keyboard/pointer/wheel inputs without `winit`.
struct BrowserFlyCamera {
    base_speed: f32,
    mouse_sensitivity: f64,
    key_forward: bool,
    key_backward: bool,
    key_left: bool,
    key_right: bool,
    key_up: bool,
    key_down: bool,
    key_sprint: bool,
    pending_aim_x: f64,
    pending_aim_y: f64,
    vel_forward: f32,
    vel_right: f32,
    vel_up: f32,
}

impl BrowserFlyCamera {
    fn new(base_speed: f32) -> Self {
        Self {
            base_speed,
            mouse_sensitivity: 0.35,
            key_forward: false,
            key_backward: false,
            key_left: false,
            key_right: false,
            key_up: false,
            key_down: false,
            key_sprint: false,
            pending_aim_x: 0.0,
            pending_aim_y: 0.0,
            vel_forward: 0.0,
            vel_right: 0.0,
            vel_up: 0.0,
        }
    }

    fn reset_inputs(&mut self) {
        self.key_forward = false;
        self.key_backward = false;
        self.key_left = false;
        self.key_right = false;
        self.key_up = false;
        self.key_down = false;
        self.key_sprint = false;
        self.pending_aim_x = 0.0;
        self.pending_aim_y = 0.0;
        self.vel_forward = 0.0;
        self.vel_right = 0.0;
        self.vel_up = 0.0;
    }

    fn set_key(&mut self, key: &str, pressed: bool) {
        match key {
            "KeyW" | "ArrowUp" | "w" | "W" => self.key_forward = pressed,
            "KeyS" | "ArrowDown" | "s" | "S" => self.key_backward = pressed,
            "KeyA" | "ArrowLeft" | "a" | "A" => self.key_left = pressed,
            "KeyD" | "ArrowRight" | "d" | "D" => self.key_right = pressed,
            "KeyE" | "e" | "E" => self.key_up = pressed,
            "KeyQ" | "q" | "Q" => self.key_down = pressed,
            "ShiftLeft" | "ShiftRight" | "Shift" => self.key_sprint = pressed,
            _ => {}
        }
    }

    fn add_look_delta(&mut self, dx: f32, dy: f32) {
        self.pending_aim_x -= dx as f64 * self.mouse_sensitivity;
        self.pending_aim_y -= dy as f64 * self.mouse_sensitivity;
    }

    fn apply_zoom(&mut self, delta_y: f32, camera: &mut Camera) {
        let step = (-delta_y * 0.015).clamp(-3.0, 3.0);
        *camera = camera.move_forward(step);
    }

    fn step(&mut self, dt_raw: f32, camera: &mut Camera) {
        let dt = dt_raw.clamp(0.0, 0.1);
        let aim_alpha = (1.0 - (-35.0_f64 * dt as f64).exp()).clamp(0.0, 1.0);
        let step_x = self.pending_aim_x * aim_alpha;
        let step_y = self.pending_aim_y * aim_alpha;
        self.pending_aim_x -= step_x;
        self.pending_aim_y -= step_y;
        if step_x.abs() > 1e-6 || step_y.abs() > 1e-6 {
            *camera = camera.aim(step_x, step_y);
        }

        let mut fwd = (self.key_forward as i32 - self.key_backward as i32) as f32;
        let mut right = (self.key_right as i32 - self.key_left as i32) as f32;
        let mut up = (self.key_up as i32 - self.key_down as i32) as f32;
        let len = (fwd * fwd + right * right + up * up).sqrt();
        if len > 1.0 {
            fwd /= len;
            right /= len;
            up /= len;
        }

        let speed = if self.key_sprint {
            self.base_speed * 2.5
        } else {
            self.base_speed
        };
        let alpha = (1.0 - (-22.0_f32 * dt).exp()).clamp(0.0, 1.0);
        self.vel_forward += (fwd * speed - self.vel_forward) * alpha;
        self.vel_right += (right * speed - self.vel_right) * alpha;
        self.vel_up += (up * speed - self.vel_up) * alpha;

        if self.vel_forward.abs() > 1e-4 {
            *camera = camera.move_forward(self.vel_forward * dt);
        } else if fwd == 0.0 {
            self.vel_forward = 0.0;
        }
        if self.vel_right.abs() > 1e-4 {
            *camera = camera.move_right(self.vel_right * dt);
        } else if right == 0.0 {
            self.vel_right = 0.0;
        }
        if self.vel_up.abs() > 1e-4 {
            *camera = camera.move_up(self.vel_up * dt);
        } else if up == 0.0 {
            self.vel_up = 0.0;
        }
    }
}

/// Interactive WebGPU scene viewer exposed to JavaScript via `wasm-bindgen`.
#[wasm_bindgen]
pub struct WasmSceneViewer {
    renderer: WebGpuRenderer,
    camera: Camera,
    controller: BrowserFlyCamera,
    dummy_shader: Shader,
    extent: (u32, u32),
    scene_label: String,
    frame_index: u64,
}

#[wasm_bindgen]
impl WasmSceneViewer {
    /// Async constructor creating a viewer attached to an `HtmlCanvasElement`.
    ///
    /// When `prefer_webgl2` is `false` (default), `wgpu` tries WebGPU first and
    /// automatically falls back to WebGL2 if unavailable. When `true`, forces WebGL2.
    pub async fn create(
        canvas: web_sys::HtmlCanvasElement,
        prefer_webgl2: bool,
    ) -> Result<WasmSceneViewer, JsValue> {
        console_error_panic_hook::set_once();

        let width = canvas.width().max(1);
        let height = canvas.height().max(1);

        let demo_scene = build_demo_scene();
        let config = WebGpuConfig {
            backend_preference: if prefer_webgl2 {
                WebGpuBackendPreference::WebGl2
            } else {
                WebGpuBackendPreference::Auto
            },
            msaa_samples: 1,
            vsync: true,
            ..Default::default()
        };

        let renderer = WebGpuRenderer::from_canvas_with_config(canvas, demo_scene, config)
            .await
            .map_err(|e| JsValue::from_str(&format_renderer_error(&e)))?;
        renderer
            .upload_scene()
            .map_err(|e| JsValue::from_str(&format_renderer_error(&e)))?;

        // Seed three colored point lights around the showcase stage.
        renderer.add_point_light(Vec3::new(-4.0, 3.2, 3.5), [1.0, 0.82, 0.58], 18.0, 14.0);
        renderer.add_point_light(Vec3::new(4.2, 2.8, 2.5), [0.48, 0.72, 1.0], 16.0, 14.0);
        renderer.add_point_light(Vec3::new(0.0, 3.5, -4.5), [0.95, 0.48, 0.62], 14.0, 14.0);

        let camera = default_camera(width as f32, height as f32);
        let dummy_shader = Shader {
            name: "webgpu-viewer".to_string(),
            vertex_spv: Vec::new(),
            fragment_spv: Vec::new(),
            shadow_vertex_spv: Vec::new(),
            skybox_vertex_spv: Vec::new(),
            skybox_fragment_spv: Vec::new(),
            vertex_source: String::new(),
            fragment_source: String::new(),
        };

        Ok(Self {
            renderer,
            camera,
            controller: BrowserFlyCamera::new(6.0),
            dummy_shader,
            extent: (width, height),
            scene_label: "Procedural PBR Showcase".to_string(),
            frame_index: 0,
        })
    }

    /// Update the viewport pixel dimensions (already scaled by `devicePixelRatio` by the caller).
    pub fn resize(&mut self, width: u32, height: u32) {
        let w = width.max(1);
        let h = height.max(1);
        self.extent = (w, h);
        self.camera = self.camera.set_aspect(w as f32, h as f32);
    }

    /// Reset the viewer to the built-in procedural PBR demo scene.
    #[wasm_bindgen(js_name = loadDemoScene)]
    pub fn load_demo_scene(&mut self) -> Result<String, JsValue> {
        let scene = build_demo_scene();
        let mesh_count = scene.meshes.len();
        self.renderer
            .replace_scene(scene)
            .map_err(|e| JsValue::from_str(&format_renderer_error(&e)))?;
        self.scene_label = "Procedural PBR Showcase".to_string();
        self.reset_camera();
        Ok(format!("{} ({mesh_count} meshes)", self.scene_label))
    }

    /// Decode and upload scene bytes (supports `test.bin.gz` gzip/zlib, Q3D2/Q3D3, or legacy `.bin`).
    #[wasm_bindgen(js_name = loadSceneBytes)]
    pub fn load_scene_bytes(&mut self, bytes: &[u8], file_name: &str) -> Result<String, JsValue> {
        if bytes.is_empty() {
            return Err(JsValue::from_str("scene payload is empty"));
        }
        let lower = file_name.to_ascii_lowercase();
        let scene = if lower.ends_with(".gltf") || lower.ends_with(".glb") {
            return Err(JsValue::from_str(
                "glTF/GLB binary upload requires building quick3d with `--features format-gltf`; use `test.bin.gz` or Q3D3 `.bin` in the default WASM build.",
            ));
        } else {
            decode_binary_or_compressed(bytes)?
        };
        if scene.meshes.is_empty() {
            return Err(JsValue::from_str("decoded scene contains no meshes"));
        }
        let mesh_count = scene.meshes.len();
        let mat_count = scene.materials.len();
        self.renderer
            .replace_scene(scene)
            .map_err(|e| JsValue::from_str(&format_renderer_error(&e)))?;
        self.scene_label = file_name.to_string();
        self.frame_to_scene();
        Ok(format!(
            "{} ({mesh_count} meshes, {mat_count} materials)",
            self.scene_label
        ))
    }

    /// Forward keyboard state changes to the fly camera (`WASD`, arrows, `Q`/`E`, `Shift`).
    #[wasm_bindgen(js_name = setKeyState)]
    pub fn set_key_state(&mut self, key: &str, pressed: bool) {
        self.controller.set_key(key, pressed);
    }

    /// Clear all held camera keys (for blur/visibility loss).
    #[wasm_bindgen(js_name = resetInputs)]
    pub fn reset_inputs(&mut self) {
        self.controller.reset_inputs();
    }

    /// Apply pointer drag delta in CSS pixels to smooth yaw/pitch look.
    #[wasm_bindgen(js_name = applyMouseLook)]
    pub fn apply_mouse_look(&mut self, dx: f32, dy: f32) {
        self.controller.add_look_delta(dx, dy);
    }

    /// Dolly the camera along its forward vector from mouse wheel delta.
    #[wasm_bindgen(js_name = applyZoom)]
    pub fn apply_zoom(&mut self, delta_y: f32) {
        self.controller.apply_zoom(delta_y, &mut self.camera);
    }

    /// Reset the camera to the default vantage point.
    #[wasm_bindgen(js_name = resetCamera)]
    pub fn reset_camera(&mut self) {
        self.camera = default_camera(self.extent.0 as f32, self.extent.1 as f32);
        self.controller.reset_inputs();
    }

    /// Advance the fly camera and render one frame; returns JSON `RenderStats` for the HUD.
    #[wasm_bindgen(js_name = renderFrame)]
    pub fn render_frame(&mut self, dt_seconds: f32) -> Result<String, JsValue> {
        self.controller.step(dt_seconds, &mut self.camera);
        let stats = self
            .renderer
            .render_with_extent(&self.dummy_shader, &self.camera, self.extent.0, self.extent.1)
            .map_err(|e| JsValue::from_str(&format_renderer_error(&e)))?;
        self.frame_index = self.frame_index.wrapping_add(1);

        let caps = self.renderer.capabilities();
        let pos = self.camera.position;
        Ok(format!(
            "{{\"frame\":{},\"visible_objects\":{},\"total_objects\":{},\"culled_objects\":{},\"draw_calls\":{},\"visible_triangles\":{},\"active_lights\":{},\"msaa_samples\":{},\"shadow_pass\":{},\"forward_plus\":{},\"downlevel\":{},\"device_lost\":{},\"backend\":\"{}\",\"adapter\":\"{}\",\"scene\":\"{}\",\"camera\":[{:.2},{:.2},{:.2}],\"max_msaa\":{}}}",
            self.frame_index,
            stats.visible_objects,
            stats.total_objects,
            stats.culled_objects,
            stats.draw_calls,
            stats.visible_triangles,
            stats.active_lights,
            stats.msaa_samples,
            stats.shadow_pass_rendered,
            stats.forward_plus,
            caps.is_downlevel(),
            self.renderer.is_device_lost(),
            json_escape(self.renderer.adapter_backend_name()),
            json_escape(&self.renderer.adapter_name()),
            json_escape(&self.scene_label),
            pos.x,
            pos.y,
            pos.z,
            caps.max_sample_count,
        ))
    }

    /// Runtime toggle: directional/local shadows.
    #[wasm_bindgen(js_name = setShadows)]
    pub fn set_shadows(&self, enabled: bool) {
        self.renderer.set_shadows_enabled(enabled);
    }

    /// Runtime toggle: procedural skybox.
    #[wasm_bindgen(js_name = setSkybox)]
    pub fn set_skybox(&self, enabled: bool) {
        self.renderer.set_skybox_enabled(enabled);
    }

    /// Runtime toggle: Forward3D clustered light culling (no-op on downlevel).
    #[wasm_bindgen(js_name = setForwardPlus)]
    pub fn set_forward_plus(&self, enabled: bool) {
        self.renderer.set_forward_plus_enabled(enabled);
    }

    /// Runtime toggle: weighted blended order-independent transparency.
    #[wasm_bindgen(js_name = setOit)]
    pub fn set_oit(&self, enabled: bool) {
        self.renderer.set_oit_enabled(enabled);
    }

    /// Runtime toggle: HDR bloom compute pass (no-op on downlevel).
    #[wasm_bindgen(js_name = setBloom)]
    pub fn set_bloom(&self, enabled: bool) {
        self.renderer.set_bloom_enabled(enabled);
    }

    /// Runtime toggle: half-resolution SSAO compute pass (no-op on downlevel).
    #[wasm_bindgen(js_name = setSsao)]
    pub fn set_ssao(&self, enabled: bool) {
        self.renderer.set_ssao_enabled(enabled);
    }

    /// Runtime toggle: FXAA post-processing pass (no-op on downlevel).
    #[wasm_bindgen(js_name = setFxaa)]
    pub fn set_fxaa(&self, enabled: bool) {
        self.renderer.set_fxaa_enabled(enabled);
    }

    /// Runtime toggle: linear-HDR exponential fog.
    #[wasm_bindgen(js_name = setFog)]
    pub fn set_fog(&self, enabled: bool) {
        self.renderer.set_fog_enabled(enabled);
    }

    /// Select HDR tonemapper: `"aces"`, `"agx"`, `"reinhard"`, or `"none"`.
    #[wasm_bindgen(js_name = setTonemapper)]
    pub fn set_tonemapper(&self, mode: &str) {
        let parsed = match mode.trim().to_ascii_lowercase().as_str() {
            "agx" => TonemapMode::Agx,
            "reinhard" => TonemapMode::Reinhard,
            "none" | "off" => TonemapMode::None,
            _ => TonemapMode::Aces,
        };
        self.renderer.set_tonemapping_enabled(!matches!(parsed, TonemapMode::None));
        self.renderer.set_tonemap_mode(parsed);
    }

    /// Linear exposure multiplier applied before tonemapping.
    #[wasm_bindgen(js_name = setExposure)]
    pub fn set_exposure(&self, exposure: f32) {
        if exposure.is_finite() {
            self.renderer.set_exposure(exposure.clamp(0.05, 8.0));
        }
    }

    /// Update MSAA sample count (`1`, `2`, or `4`; clamped to adapter limits).
    #[wasm_bindgen(js_name = setMsaa)]
    pub fn set_msaa(&self, samples: u32) {
        self.renderer.set_msaa_samples(samples);
    }

    /// Active graphics backend name (`"webgpu"`, `"webgl2"`, etc.).
    #[wasm_bindgen(js_name = backendName)]
    pub fn backend_name(&self) -> String {
        self.renderer.adapter_backend_name().to_string()
    }

    /// Active adapter name reported by `wgpu`.
    #[wasm_bindgen(js_name = adapterName)]
    pub fn adapter_name(&self) -> String {
        self.renderer.adapter_name()
    }

    /// Returns `true` if running on a WebGL2/downlevel fallback adapter.
    #[wasm_bindgen(js_name = isDownlevel)]
    pub fn is_downlevel(&self) -> bool {
        self.renderer.is_downlevel()
    }

    /// Human-readable capability report detailing active vs degraded features.
    #[wasm_bindgen(js_name = featureReport)]
    pub fn feature_report(&self) -> String {
        self.renderer.active_feature_report()
    }

    /// JSON object of all boolean/numeric backend capabilities for UI gating.
    #[wasm_bindgen(js_name = capabilitiesJson)]
    pub fn capabilities_json(&self) -> String {
        let c = self.renderer.capabilities();
        format!(
            "{{\"downlevel\":{},\"compute\":{},\"storage_buffers\":{},\"forward_plus\":{},\"bloom\":{},\"ssao\":{},\"fxaa\":{},\"hiz\":{},\"gpu_particles\":{},\"float16\":{},\"float32_filterable\":{},\"max_anisotropy\":{:.1},\"max_sample_count\":{},\"max_texture_dimension_2d\":{},\"ray_tracing_supported\":{}}}",
            c.is_downlevel(),
            c.compute,
            c.storage_buffers,
            c.supports_forward_plus(),
            c.supports_bloom(),
            c.supports_ssao(),
            c.supports_fxaa(),
            c.supports_hiz(),
            c.supports_gpu_particles(),
            c.float16,
            c.float32_filterable,
            c.max_anisotropy,
            c.max_sample_count,
            c.max_texture_dimension_2d,
            c.ray_tracing_supported,
        )
    }

    fn frame_to_scene(&mut self) {
        let mut min_p = Vec3::splat(f32::INFINITY);
        let mut max_p = Vec3::splat(f32::NEG_INFINITY);
        for mesh in &self.renderer.scene.meshes {
            let m = *mesh.matrix.borrow();
            let c = m.transform_point3(Vec3::from(mesh.center));
            let r = mesh.radius.max(0.5);
            min_p = min_p.min(c - Vec3::splat(r));
            max_p = max_p.max(c + Vec3::splat(r));
        }
        if min_p.is_finite() && max_p.is_finite() {
            let center = (min_p + max_p) * 0.5;
            let radius = ((max_p - min_p).length() * 0.5).max(2.0);
            self.camera = Camera::look_at(
                self.extent.0 as f32,
                self.extent.1 as f32,
                center + Vec3::new(0.0, radius * 0.55, radius * 1.9),
                center,
            );
        } else {
            self.reset_camera();
        }
    }
}

fn default_camera(width: f32, height: f32) -> Camera {
    Camera::look_at(
        width.max(1.0),
        height.max(1.0),
        Vec3::new(0.0, 3.6, 10.5),
        Vec3::new(0.0, 1.2, 0.0),
    )
}

fn format_renderer_error(err: &quick3d::renderer_wasm::RendererError) -> String {
    match err {
        quick3d::renderer_wasm::RendererError::EmptySceneError => "scene is empty".to_string(),
        quick3d::renderer_wasm::RendererError::ImageLoadingError(e) => format!("image error: {e}"),
        quick3d::renderer_wasm::RendererError::ShaderError(e) => format!("shader error: {e:?}"),
        quick3d::renderer_wasm::RendererError::VulkanError(msg) => msg.clone(),
    }
}

fn json_escape(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => {}
            c => out.push(c),
        }
    }
    out
}

fn decode_binary_or_compressed(bytes: &[u8]) -> Result<Scene, JsValue> {
    if bytes.len() >= 2 && bytes[0] == 0x1f && bytes[1] == 0x8b {
        let mut decoder = GzDecoder::new(bytes).take(MAX_DECOMPRESSED_BYTES.saturating_add(1));
        let mut out = Vec::new();
        decoder
            .read_to_end(&mut out)
            .map_err(|e| JsValue::from_str(&format!("gzip decode failed: {e}")))?;
        if out.len() as u64 > MAX_DECOMPRESSED_BYTES {
            return Err(JsValue::from_str("decompressed scene exceeds 128 MiB limit"));
        }
        return Scene::from_binary_bytes(&out)
            .map_err(|e| JsValue::from_str(&format!("scene parse failed: {e}")));
    }

    // Legacy `test.bin.gz` files in quick-3d are zlib-compressed.
    let mut zdec = ZlibDecoder::new(bytes).take(MAX_DECOMPRESSED_BYTES.saturating_add(1));
    let mut zout = Vec::new();
    if zdec.read_to_end(&mut zout).is_ok() && zout.len() as u64 <= MAX_DECOMPRESSED_BYTES {
        if let Ok(scene) = Scene::from_binary_bytes(&zout) {
            return Ok(scene);
        }
    }

    Scene::from_binary_bytes(bytes)
        .map_err(|e| JsValue::from_str(&format!("scene parse failed: {e}")))
}

/// Build an out-of-the-box PBR demo stage showcasing shadows, metals, roughness,
/// clearcoat, emissive bloom, translucent OIT glass, and multi-light illumination.
fn build_demo_scene() -> Scene {
    let mut ground_mat = Material::new("ground", [0.28, 0.31, 0.36], "");
    ground_mat.roughness_factor = 0.88;
    ground_mat.metallic_factor = 0.0;

    let mut gold_mat = Material::new("gold", [0.95, 0.74, 0.28], "");
    gold_mat.metallic_factor = 0.96;
    gold_mat.roughness_factor = 0.18;

    let mut ceramic_mat = Material::new("terracotta", [0.78, 0.36, 0.26], "");
    ceramic_mat.metallic_factor = 0.0;
    ceramic_mat.roughness_factor = 0.78;

    let mut clearcoat_mat = Material::new("cobalt_coat", [0.16, 0.38, 0.86], "");
    clearcoat_mat.metallic_factor = 0.75;
    clearcoat_mat.roughness_factor = 0.28;
    clearcoat_mat.clearcoat_factor = 1.0;
    clearcoat_mat.clearcoat_roughness = 0.08;

    let mut emissive_mat = Material::new("beacon", [1.0, 0.72, 0.35], "");
    emissive_mat.emissive_factor = [4.0, 2.2, 0.7];
    emissive_mat.roughness_factor = 0.3;

    let mut glass_mat = Material::new("glass", [0.55, 0.85, 0.98], "");
    glass_mat.alpha_mode = AlphaMode::Blend;
    glass_mat.opacity = 0.38;
    glass_mat.roughness_factor = 0.06;
    glass_mat.transmission_factor = 0.65;
    glass_mat.ior = 1.5;

    let mut pillar_mat = Material::new("pillar", [0.62, 0.64, 0.68], "");
    pillar_mat.roughness_factor = 0.72;

    let materials = vec![
        ground_mat,
        gold_mat,
        ceramic_mat,
        clearcoat_mat,
        emissive_mat,
        glass_mat,
        pillar_mat,
    ];

    let meshes = vec![
        make_box("ground_slab", [18.0, 0.4, 18.0], Mat4::from_translation(Vec3::new(0.0, -0.2, 0.0)), 0),
        make_uv_sphere("gold_sphere", 1.15, 32, 20, Mat4::from_translation(Vec3::new(0.0, 1.55, 0.0)), 1),
        make_box("center_plinth", [2.6, 0.4, 2.6], Mat4::from_translation(Vec3::new(0.0, 0.2, 0.0)), 6),
        make_uv_sphere("ceramic_sphere", 0.85, 28, 18, Mat4::from_translation(Vec3::new(-3.0, 0.85, 0.5)), 2),
        make_uv_sphere("cobalt_sphere", 0.85, 28, 18, Mat4::from_translation(Vec3::new(3.0, 0.85, 0.5)), 3),
        make_box("emissive_beacon", [0.85, 0.85, 0.85], Mat4::from_translation(Vec3::new(0.0, 1.2, -3.2)) * Mat4::from_rotation_y(PI * 0.25), 4),
        make_box("glass_panel", [1.5, 2.0, 0.18], Mat4::from_translation(Vec3::new(-1.2, 1.0, 2.8)) * Mat4::from_rotation_y(0.28), 5),
        make_box("pillar_left", [0.7, 3.6, 0.7], Mat4::from_translation(Vec3::new(-4.8, 1.8, -2.5)), 6),
        make_box("pillar_right", [0.7, 3.6, 0.7], Mat4::from_translation(Vec3::new(4.8, 1.8, -2.5)), 6),
    ];

    Scene {
        materials,
        meshes,
        images: Vec::new(),
    }
}

fn make_box(name: &str, size: [f32; 3], transform: Mat4, material_index: usize) -> Mesh {
    let hx = size[0] * 0.5;
    let hy = size[1] * 0.5;
    let hz = size[2] * 0.5;
    let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
        ([0.0, 0.0, 1.0], [[-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]]),
        ([0.0, 0.0, -1.0], [[hx, -hy, -hz], [-hx, -hy, -hz], [-hx, hy, -hz], [hx, hy, -hz]]),
        ([1.0, 0.0, 0.0], [[hx, -hy, hz], [hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz]]),
        ([-1.0, 0.0, 0.0], [[-hx, -hy, -hz], [-hx, -hy, hz], [-hx, hy, hz], [-hx, hy, -hz]]),
        ([0.0, 1.0, 0.0], [[-hx, hy, hz], [hx, hy, hz], [hx, hy, -hz], [-hx, hy, -hz]]),
        ([0.0, -1.0, 0.0], [[-hx, -hy, -hz], [hx, -hy, -hz], [hx, -hy, hz], [-hx, -hy, hz]]),
    ];
    let mut vertices = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);
    for (fi, (n, corners)) in faces.iter().enumerate() {
        let base = (fi * 4) as u32;
        let uvs = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
        for (p, uv) in corners.iter().zip(uvs.iter()) {
            vertices.push(Vertex8f32 {
                position: *p,
                normal: *n,
                texcoord: *uv,
            });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    let radius = (hx * hx + hy * hy + hz * hz).sqrt();
    Mesh {
        name: name.to_string(),
        vertices,
        indices,
        lods: Vec::new(),
        material_index,
        radius,
        center: [0.0, 0.0, 0.0],
        matrix: RefCell::new(transform),
    }
}

fn make_uv_sphere(
    name: &str,
    radius: f32,
    segments: u32,
    rings: u32,
    transform: Mat4,
    material_index: usize,
) -> Mesh {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    for r in 0..=rings {
        let v = r as f32 / rings as f32;
        let phi = v * PI;
        for s in 0..=segments {
            let u = s as f32 / segments as f32;
            let theta = u * TAU;
            let nx = phi.sin() * theta.cos();
            let ny = phi.cos();
            let nz = phi.sin() * theta.sin();
            vertices.push(Vertex8f32 {
                position: [nx * radius, ny * radius, nz * radius],
                normal: [nx, ny, nz],
                texcoord: [u, v],
            });
        }
    }
    let row = segments + 1;
    for r in 0..rings {
        for s in 0..segments {
            let a = r * row + s;
            let b = a + row;
            indices.extend_from_slice(&[a, b, a + 1, b, b + 1, a + 1]);
        }
    }
    Mesh {
        name: name.to_string(),
        vertices,
        indices,
        lods: Vec::new(),
        material_index,
        radius,
        center: [0.0, 0.0, 0.0],
        matrix: RefCell::new(transform),
    }
}
