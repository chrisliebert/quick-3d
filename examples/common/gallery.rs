// Copyright(C) 2016-2026 Chris Liebert
//! Shared feature-gallery catalog for `examples/feature_gallery.rs` and
//! `tests/feature_gallery_e2e.rs` (GH #48).
//!
//! Uses the detailed coastal beach diorama (`models/scene.obj`, cached as
//! `cache/scene.obj.q3d2.bin` — see `docs/beach-scene.md`) at `640×360` so
//! lighting, shadows, reflections, hardware ray tracing, GI, decals,
//! particles, and post-processing effects read clearly at a glance.

use std::cell::RefCell;
use std::path::Path;

use glam::{Mat4, Vec3};
use quick3d::camera::Camera;
use quick3d::common::{AlphaMode, BoundingSphere, Material, Mesh, Vertex8f32};
use quick3d::renderer::{
    BloomConfig, DecalBlendMode, DecalDesc, DepthOfFieldConfig, DirectionalLight, FogConfig,
    FxaaConfig, FxaaQuality, GiProbeGridConfig, LutConfig, MotionBlurConfig, OverlayBatch,
    ParticleBlendMode, ParticleEmitterConfig, ParticleRenderMode, PassNode, PostPass, Renderer,
    SsaoConfig, TonemapMode, DEFAULT_LUT_SIZE,
};
use quick3d::scene::Scene;
use quick3d::shader::Shader;

/// Committed unlicensed procedural test scene (used by E2E regression tests).
pub const PROCEDURAL_SCENE: &str = "test.bin.gz";
/// Optional rich coastal beach diorama showcase scene (see `docs/beach-scene.md`).
pub const BEACH_SCENE: &str = "models/scene.obj";
/// Default directory for committed procedural golden reference PNGs and metadata JSON.
pub const PROCEDURAL_GOLDEN_DIR: &str = "docs/screenshots/gallery/procedural";
/// Default directory for beach-diorama showcase PNGs and metadata JSON.
pub const BEACH_GOLDEN_DIR: &str = "docs/screenshots/gallery/beach";
/// Default fixed timestep for deterministic headless captures.
pub const DEFAULT_FIXED_DT: f32 = 1.0 / 60.0;
/// Default warmup frame count for deterministic captures.
pub const DEFAULT_WARMUP_FRAMES: u32 = 2;

/// Scene/output profile for a gallery capture run.
#[derive(Copy, Clone)]
#[allow(dead_code)]
pub struct GalleryProfile {
    pub name: &'static str,
    pub scene_path: &'static str,
    pub golden_dir: &'static str,
    pub width: u32,
    pub height: u32,
    pub is_procedural: bool,
    pub skip_if_missing: bool,
}

/// Self-contained unlicensed procedural scene used by CI E2E regression tests.
#[allow(dead_code)]
pub const PROCEDURAL_PROFILE: GalleryProfile = GalleryProfile {
    name: "procedural",
    scene_path: PROCEDURAL_SCENE,
    golden_dir: PROCEDURAL_GOLDEN_DIR,
    width: 480,
    height: 270,
    is_procedural: true,
    skip_if_missing: false,
};

/// High-detail coastal beach diorama used for documentation showcase images.
#[allow(dead_code)]
pub const BEACH_PROFILE: GalleryProfile = GalleryProfile {
    name: "beach",
    scene_path: BEACH_SCENE,
    golden_dir: BEACH_GOLDEN_DIR,
    width: 640,
    height: 360,
    is_procedural: false,
    skip_if_missing: true,
};

/// Declarative definition of one Feature Gallery entry.
#[derive(Copy, Clone)]
#[allow(dead_code)]
pub struct GalleryFeature {
    /// Stable slug used for CLI `--feature`, golden filename, and test name.
    pub id: &'static str,
    /// Human-readable title displayed in documentation.
    pub title: &'static str,
    /// Short grouping category (e.g., `Lighting`, `Reflections & RT`).
    pub category: &'static str,
    /// One-line summary of what the feature demonstrates.
    pub summary: &'static str,
    /// MSAA sample count requested for the headless renderer.
    pub msaa_samples: u32,
    /// Number of warmup frames rendered with `fixed_dt` before capture.
    pub warmup_frames: u32,
    /// True when the feature requires hardware ray-tracing (`VK_KHR_ray_query`).
    pub requires_rt: bool,
    /// True when repeat captures must match bit-for-bit (`pixel_sha256_match`).
    /// False only for GPU-atomic particle spawns (`shaders/particle_update.comp`).
    pub deterministic: bool,
    /// Optional label for the contrasting state checked by E2E regression tests.
    pub delta_label: Option<&'static str>,
    /// Minimum mean per-pixel RGB delta required when `apply_contrast` is present.
    pub min_mean_delta: f64,
    /// Minimum max per-pixel RGB delta required when `apply_contrast` is present.
    pub min_max_delta: u8,
    /// Optional scene mutation run before creating the headless `Renderer`
    /// (e.g., adding overlapping translucent panes for the OIT gallery shot).
    pub prepare_scene: Option<fn(&mut Scene)>,
    /// Configures the feature on a freshly created headless `Renderer`.
    pub apply: fn(&Renderer, &Shader, &Camera),
    /// Optional contrasting configuration used by E2E tests to verify the
    /// feature produces a visible pixel change (prevents silent no-op passes).
    pub apply_contrast: Option<fn(&Renderer, &Shader, &Camera)>,
    /// Builds the primary camera for this feature shot from scene bounds.
    pub camera: fn(u32, u32, BoundingSphere, bool) -> Camera,
    /// Optional previous-frame camera (e.g. for camera motion blur velocity).
    pub prev_camera: Option<fn(u32, u32, BoundingSphere, bool) -> Camera>,
}

/// Resolve the scene path (`Q3D_GALLERY_SCENE` override or `models/scene.obj`).
#[allow(dead_code)]
pub fn resolve_scene_path(cli_override: Option<&str>) -> String {
    if let Some(p) = cli_override {
        return p.to_string();
    }
    if let Ok(env_p) = std::env::var("Q3D_GALLERY_SCENE") {
        if !env_p.trim().is_empty() {
            return env_p;
        }
    }
    PROCEDURAL_SCENE.to_string()
}

/// Load a gallery scene from `.obj`, `.bin`, or `.bin.gz` (returns `None` when
/// `models/scene.obj` has not been set up locally yet).
#[allow(dead_code)]
pub fn try_load_scene(path: &str) -> Result<Option<Scene>, String> {
    if !Path::new(path).exists() {
        return Ok(None);
    }
    let res = if path.ends_with(".obj") {
        Scene::from_obj_file(path).map_err(|e| format!("{e:?}"))
    } else if path.ends_with(".bin.gz") {
        Scene::from_compressed_binary_file(path.to_string()).map_err(|e| format!("{e:?}"))
    } else if path.ends_with(".bin") {
        Scene::from_binary_file(path.to_string()).map_err(|e| format!("{e:?}"))
    } else {
        Err(format!(
            "unsupported scene extension for {path} (expected .obj, .bin, or .bin.gz)"
        ))
    };
    res.map(Some)
}

// ---------------------------------------------------------------------------
// Camera presets (derived from scene bounds so framing works across scales)
// ---------------------------------------------------------------------------

/// Iconic overview framing for either the procedural test scene or the beach diorama.
pub fn overview_camera(width: u32, height: u32, b: BoundingSphere, is_procedural: bool) -> Camera {
    if is_procedural {
        return Camera::look_at(
            width as f32,
            height as f32,
            Vec3::new(7.2, 4.6, 11.2),
            Vec3::new(1.0, 1.2, 1.4),
        );
    }
    let eye = b.center + Vec3::new(-b.radius * 0.03, b.radius * 0.17, b.radius * 0.60);
    let target = b.center + Vec3::new(-b.radius * 0.01, b.radius * 0.04, -b.radius * 0.02);
    Camera::look_at(width as f32, height as f32, eye, target)
}

/// Lower angle highlighting floor/water/window reflections & RT shadows.
pub fn reflections_camera(
    width: u32,
    height: u32,
    b: BoundingSphere,
    is_procedural: bool,
) -> Camera {
    if is_procedural {
        return Camera::look_at(
            width as f32,
            height as f32,
            Vec3::new(5.8, 2.9, 9.6),
            Vec3::new(0.8, 1.0, 1.0),
        );
    }
    let eye = b.center + Vec3::new(-b.radius * 0.10, b.radius * 0.12, b.radius * 0.52);
    let target = b.center + Vec3::new(b.radius * 0.02, b.radius * 0.04, -b.radius * 0.08);
    Camera::look_at(width as f32, height as f32, eye, target)
}

/// Closer angle on hero foreground objects (torus/Suzanne/cube or umbrella/chairs).
pub fn beach_closeup_camera(
    width: u32,
    height: u32,
    b: BoundingSphere,
    is_procedural: bool,
) -> Camera {
    if is_procedural {
        return Camera::look_at(
            width as f32,
            height as f32,
            Vec3::new(5.2, 3.8, 8.2),
            Vec3::new(0.8, 1.1, 1.2),
        );
    }
    let eye = b.center + Vec3::new(b.radius * 0.09, b.radius * 0.19, b.radius * 0.40);
    let target = b.center + Vec3::new(-b.radius * 0.03, b.radius * 0.01, b.radius * 0.02);
    Camera::look_at(width as f32, height as f32, eye, target)
}

/// Lateral-offset previous-frame camera used to generate visible motion blur streaks.
pub fn motion_blur_prev_camera(
    width: u32,
    height: u32,
    b: BoundingSphere,
    is_procedural: bool,
) -> Camera {
    if is_procedural {
        return Camera::look_at(
            width as f32,
            height as f32,
            Vec3::new(9.0, 4.6, 11.2),
            Vec3::new(2.6, 1.2, 1.4),
        );
    }
    let eye = b.center + Vec3::new(b.radius * 0.12, b.radius * 0.17, b.radius * 0.60);
    let target = b.center + Vec3::new(b.radius * 0.08, b.radius * 0.04, -b.radius * 0.02);
    Camera::look_at(width as f32, height as f32, eye, target)
}

/// Parallel orthographic camera framing the scene.
pub fn ortho_camera(width: u32, height: u32, b: BoundingSphere, is_procedural: bool) -> Camera {
    if is_procedural {
        let eye = Vec3::new(7.2, 4.6, 11.2);
        let target = Vec3::new(1.0, 1.2, 1.4);
        let mut cam = Camera::orthographic_size(width as f32, height as f32, 6.2, 0.1, 100.0);
        cam.position = eye;
        cam.direction = (target - eye).normalize_or_zero();
        cam.modelview_matrix = Mat4::look_at_rh(eye, target, Vec3::Y).to_cols_array_2d();
        return cam;
    }
    let eye = b.center + Vec3::new(b.radius * 0.28, b.radius * 0.34, b.radius * 1.15);
    let target = b.center + Vec3::new(0.0, b.radius * 0.02, 0.0);
    let mut cam = Camera::orthographic_size(
        width as f32,
        height as f32,
        b.radius * 0.78,
        0.1,
        (b.radius * 6.0).max(100.0),
    );
    cam.position = eye;
    cam.direction = (target - eye).normalize_or_zero();
    cam.modelview_matrix = Mat4::look_at_rh(eye, target, Vec3::Y).to_cols_array_2d();
    cam
}

// ---------------------------------------------------------------------------
// Feature setup helpers
// ---------------------------------------------------------------------------

fn full_post_chain() -> Vec<PassNode> {
    vec![
        PassNode::new(PostPass::Lit),
        PassNode::new(PostPass::Ssao),
        PassNode::new(PostPass::Ssr),
        PassNode::new(PostPass::Bloom),
        PassNode::new(PostPass::Tonemap),
        PassNode::new(PostPass::DepthOfField),
        PassNode::new(PostPass::MotionBlur),
        PassNode::new(PostPass::ColorGrading),
        PassNode::new(PostPass::Fxaa),
        PassNode::new(PostPass::Ui),
    ]
}

fn apply_baseline(renderer: &Renderer, _shader: &Shader, _camera: &Camera) {
    renderer.set_shadows_enabled(true);
    renderer.set_skybox_enabled(true);
    renderer.set_tonemap_mode(TonemapMode::Aces);
    renderer.set_exposure(1.0);
}

fn apply_skybox_off(renderer: &Renderer, _shader: &Shader, _camera: &Camera) {
    renderer.set_skybox_enabled(false);
}

fn apply_skybox_on(renderer: &Renderer, _shader: &Shader, _camera: &Camera) {
    renderer.set_skybox_enabled(true);
}

fn apply_shadows_on(renderer: &Renderer, _shader: &Shader, _camera: &Camera) {
    renderer.set_shadows_enabled(true);
    renderer.set_shadow_cascades(3);
}

fn apply_shadows_off(renderer: &Renderer, _shader: &Shader, _camera: &Camera) {
    renderer.set_shadows_enabled(false);
}

fn apply_multi_directional(renderer: &Renderer, _shader: &Shader, _camera: &Camera) {
    // Warm low sunset key + cool opposite sky fill + crisp silhouette rim.
    // DirectionalLight::new expects direction *toward* the light (positive Y = above ground).
    renderer.set_directional_light(
        0,
        DirectionalLight::new(
            Vec3::new(0.85, 0.35, 0.40).normalize(),
            [1.0, 0.62, 0.30],
            2.1,
            true,
        ),
    );
    renderer.add_directional_light(DirectionalLight::new(
        Vec3::new(-0.75, 0.45, -0.50).normalize(),
        [0.35, 0.58, 1.0],
        0.95,
        false,
    ));
    renderer.add_directional_light(DirectionalLight::new(
        Vec3::new(-0.10, 0.25, -0.92).normalize(),
        [1.0, 0.48, 0.25],
        0.75,
        false,
    ));
    renderer.set_exposure(1.1);
}

fn apply_local_lights_on(renderer: &Renderer, _shader: &Shader, _camera: &Camera) {
    let b = renderer.scene_bounds();
    let r = b.radius;
    // Dim the sun slightly so the colored beach lamps pop clearly.
    renderer.set_directional_light(
        0,
        DirectionalLight::new(
            Vec3::new(0.4, 0.8, 0.3).normalize(),
            [0.55, 0.62, 0.78],
            0.35,
            true,
        ),
    );
    renderer.set_local_lights_enabled(true);
    renderer.set_forward_plus_enabled(true);
    // Warm orange lantern near the pier
    renderer.add_point_light(
        b.center + Vec3::new(-r * 0.34, r * 0.14, r * 0.18),
        [1.0, 0.42, 0.10],
        14.0 * r * 0.15,
        r * 0.9,
    );
    // Cool cyan light near the boats / surf
    renderer.add_point_light(
        b.center + Vec3::new(r * 0.28, r * 0.14, r * 0.20),
        [0.10, 0.72, 1.0],
        14.0 * r * 0.15,
        r * 0.9,
    );
    // Focused golden spotlight over the umbrella & chairs
    let spot_pos = b.center + Vec3::new(0.0, r * 0.42, r * 0.18);
    let spot_dir = (b.center - spot_pos).normalize();
    renderer.add_spot_light(
        spot_pos,
        [1.0, 0.92, 0.68],
        20.0 * r * 0.18,
        r * 1.4,
        spot_dir,
        0.38,
        0.65,
    );
    renderer.set_exposure(1.15);
}

fn apply_local_lights_off(renderer: &Renderer, _shader: &Shader, _camera: &Camera) {
    renderer.set_directional_light(
        0,
        DirectionalLight::new(
            Vec3::new(0.4, 0.8, 0.3).normalize(),
            [0.55, 0.62, 0.78],
            0.35,
            true,
        ),
    );
    renderer.set_local_lights_enabled(false);
    renderer.set_exposure(1.15);
}

fn apply_area_lights_on(renderer: &Renderer, _shader: &Shader, _camera: &Camera) {
    let b = renderer.scene_bounds();
    let r = b.radius;
    let is_proc = renderer.get_mesh("Torus").is_ok();
    renderer.set_directional_light(
        0,
        DirectionalLight::new(
            Vec3::new(0.4, 0.8, 0.3).normalize(),
            [0.45, 0.52, 0.68],
            0.30,
            true,
        ),
    );
    renderer.set_local_lights_enabled(true);
    let (rect_intensity, tube_intensity) = if is_proc { (10.0, 9.0) } else { (3.2, 2.8) };
    // Warm storefront rect light under the beach-bar awning
    renderer.add_rect_light(
        b.center + Vec3::new(r * 0.12, r * 0.24, -r * 0.04),
        [1.0, 0.68, 0.28],
        rect_intensity,
        r * 1.2,
        Vec3::new(0.0, -0.45, 0.89).normalize(),
        Vec3::X,
        r * 0.26,
        r * 0.08,
    );
    // Cool teal neon tube light spanning the foreground beach edge
    renderer.add_tube_light(
        b.center + Vec3::new(-r * 0.05, r * 0.16, r * 0.22),
        [0.18, 0.88, 1.0],
        tube_intensity,
        r * 1.0,
        Vec3::X,
        r * 0.34,
        r * 0.03,
    );
    renderer.set_exposure(1.15);
}

fn apply_area_lights_off(renderer: &Renderer, _shader: &Shader, _camera: &Camera) {
    renderer.set_directional_light(
        0,
        DirectionalLight::new(
            Vec3::new(0.4, 0.8, 0.3).normalize(),
            [0.45, 0.52, 0.68],
            0.30,
            true,
        ),
    );
    renderer.set_local_lights_enabled(false);
    renderer.set_exposure(1.15);
}

fn setup_local_shadow_lamp(renderer: &Renderer) {
    let b = renderer.scene_bounds();
    let r = b.radius;
    let is_proc = renderer.get_mesh("Torus").is_ok();
    renderer.set_directional_light(
        0,
        DirectionalLight::new(
            Vec3::new(0.3, 0.9, 0.2).normalize(),
            [0.45, 0.52, 0.68],
            0.25,
            false,
        ),
    );
    renderer.set_local_lights_enabled(true);
    let (lamp_pos, intensity, range) = if is_proc {
        (Vec3::new(0.8, 3.6, 2.2), 18.0, 18.0)
    } else {
        (b.center + Vec3::new(r * 0.10, r * 0.18, r * 0.06), 12.0, r * 0.9)
    };
    renderer.add_point_light(lamp_pos, [1.0, 0.82, 0.52], intensity, range);
    renderer.set_exposure(1.15);
}

fn apply_local_shadows_on(renderer: &Renderer, _shader: &Shader, _camera: &Camera) {
    setup_local_shadow_lamp(renderer);
    renderer.set_local_light_shadows_enabled(true);
}

fn apply_local_shadows_off(renderer: &Renderer, _shader: &Shader, _camera: &Camera) {
    setup_local_shadow_lamp(renderer);
    renderer.set_local_light_shadows_enabled(false);
}

fn apply_gi_probes_on(renderer: &Renderer, _shader: &Shader, _camera: &Camera) {
    let b = renderer.scene_bounds();
    let r = b.radius;
    let cfg = GiProbeGridConfig {
        origin: [b.center.x - r * 0.6, b.center.y - r * 0.1, b.center.z - r * 0.4],
        spacing: [r * 0.4, r * 0.3, r * 0.35],
        dimensions: [4, 2, 3],
        enabled: true,
        intensity: 1.4,
        ..GiProbeGridConfig::default()
    };
    renderer.set_gi_grid_config(cfg);
    let _ = renderer.bake_gi_probes();
    renderer.set_gi_enabled(true);
    renderer.set_gi_intensity(1.4);
}

fn apply_gi_probes_off(renderer: &Renderer, _shader: &Shader, _camera: &Camera) {
    renderer.set_gi_enabled(false);
}

fn apply_reflections_ssr_on(renderer: &Renderer, _shader: &Shader, _camera: &Camera) {
    renderer.set_shadows_enabled(true);
    renderer.set_reflections_enabled(true);
    renderer.set_ray_tracing_enabled(false);
}

fn apply_reflections_ssr_off(renderer: &Renderer, _shader: &Shader, _camera: &Camera) {
    renderer.set_shadows_enabled(true);
    renderer.set_reflections_enabled(false);
    renderer.set_ray_tracing_enabled(false);
}

fn apply_ray_tracing_on(renderer: &Renderer, _shader: &Shader, _camera: &Camera) {
    renderer.set_shadows_enabled(true);
    renderer.set_reflections_enabled(true);
    renderer.set_ray_tracing_enabled(true);
}

fn apply_ray_tracing_off(renderer: &Renderer, _shader: &Shader, _camera: &Camera) {
    renderer.set_shadows_enabled(true);
    renderer.set_reflections_enabled(true);
    renderer.set_ray_tracing_enabled(false);
}

fn apply_reflection_probe_on(renderer: &Renderer, shader: &Shader, camera: &Camera) {
    let b = renderer.scene_bounds();
    let r = b.radius;
    renderer.set_reflections_enabled(true);
    if renderer
        .add_reflection_probe_with_bounds(
            b.center + Vec3::new(0.0, r * 0.12, r * 0.08),
            r * 1.4,
            b.center - Vec3::splat(r * 1.2),
            b.center + Vec3::splat(r * 1.2),
        )
        .is_ok()
    {
        let _ = renderer.bake_reflection_probes(shader, camera);
    }
}

fn apply_reflection_probe_off(renderer: &Renderer, _shader: &Shader, _camera: &Camera) {
    renderer.set_reflections_enabled(false);
}

fn make_glass_pane(name: &str, center: Vec3, half_w: f32, half_h: f32, mat_idx: usize) -> Mesh {
    let vertices = vec![
        Vertex8f32 { position: [-half_w, -half_h, 0.0], normal: [0.0, 0.0, 1.0], texcoord: [0.0, 0.0] },
        Vertex8f32 { position: [ half_w, -half_h, 0.0], normal: [0.0, 0.0, 1.0], texcoord: [1.0, 0.0] },
        Vertex8f32 { position: [ half_w,  half_h, 0.0], normal: [0.0, 0.0, 1.0], texcoord: [1.0, 1.0] },
        Vertex8f32 { position: [-half_w,  half_h, 0.0], normal: [0.0, 0.0, 1.0], texcoord: [0.0, 1.0] },
    ];
    let indices = vec![0, 1, 2, 0, 2, 3];
    Mesh {
        name: name.to_owned(),
        vertices,
        indices,
        lods: Vec::new(),
        material_index: mat_idx,
        radius: (half_w * half_w + half_h * half_h).sqrt(),
        center: [0.0; 3],
        matrix: RefCell::new(Mat4::from_translation(center)),
    }
}

fn prepare_oit_scene(scene: &mut Scene) {
    let is_proc = scene.meshes.iter().any(|m| m.name == "Torus");
    let (p_back, p_front, hw, hh) = if is_proc {
        (Vec3::new(0.2, 1.4, 3.8), Vec3::new(1.1, 1.2, 4.8), 1.45, 1.15)
    } else {
        let mut min_p = Vec3::splat(f32::INFINITY);
        let mut max_p = Vec3::splat(f32::NEG_INFINITY);
        for m in &scene.meshes {
            let t = m.matrix.borrow().w_axis.truncate() + Vec3::from_array(m.center);
            min_p = min_p.min(t);
            max_p = max_p.max(t);
        }
        let center = (min_p + max_p) * 0.5;
        let span = (max_p - min_p).length().max(1.0);
        (
            center + Vec3::new(-span * 0.08, span * 0.06, span * 0.14),
            center + Vec3::new(span * 0.04, span * 0.04, span * 0.22),
            span * 0.10,
            span * 0.08,
        )
    };

    let mut mat_red = Material::new("GalleryOitRedGlass", [0.95, 0.22, 0.16], "");
    mat_red.opacity = 0.52;
    mat_red.alpha_mode = AlphaMode::Blend;
    mat_red.double_sided = true;
    mat_red.roughness_factor = 0.12;
    let red_idx = scene.materials.len();
    scene.materials.push(mat_red);

    let mut mat_cyan = Material::new("GalleryOitCyanGlass", [0.14, 0.72, 0.98], "");
    mat_cyan.opacity = 0.52;
    mat_cyan.alpha_mode = AlphaMode::Blend;
    mat_cyan.double_sided = true;
    mat_cyan.roughness_factor = 0.12;
    let cyan_idx = scene.materials.len();
    scene.materials.push(mat_cyan);

    scene
        .meshes
        .push(make_glass_pane("GalleryOitPaneBack", p_back, hw, hh, red_idx));
    scene
        .meshes
        .push(make_glass_pane("GalleryOitPaneFront", p_front, hw, hh, cyan_idx));
}

fn apply_oit_on(renderer: &Renderer, _shader: &Shader, _camera: &Camera) {
    renderer.set_oit_enabled(true);
    renderer.set_post_pass_enabled(PostPass::Oit, true);
}

fn apply_oit_off(renderer: &Renderer, _shader: &Shader, _camera: &Camera) {
    renderer.set_oit_enabled(false);
}

fn apply_tonemap_exposure_boost(renderer: &Renderer, _shader: &Shader, _camera: &Camera) {
    renderer.set_tonemap_mode(TonemapMode::Aces);
    renderer.set_exposure(2.0);
}

fn apply_tonemap_exposure_default(renderer: &Renderer, _shader: &Shader, _camera: &Camera) {
    renderer.set_tonemap_mode(TonemapMode::Aces);
    renderer.set_exposure(1.0);
}

fn apply_tonemap_agx(renderer: &Renderer, _shader: &Shader, _camera: &Camera) {
    renderer.set_tonemap_mode(TonemapMode::Agx);
    renderer.set_exposure(1.3);
}

fn apply_tonemap_none(renderer: &Renderer, _shader: &Shader, _camera: &Camera) {
    renderer.set_tonemap_mode(TonemapMode::None);
    renderer.set_exposure(1.0);
}

fn apply_tonemap_reinhard(renderer: &Renderer, _shader: &Shader, _camera: &Camera) {
    renderer.set_tonemap_mode(TonemapMode::Reinhard);
    renderer.set_exposure(1.2);
}

fn apply_fog_on(renderer: &Renderer, _shader: &Shader, _camera: &Camera) {
    let r = renderer.scene_bounds().radius;
    let is_proc = renderer.get_mesh("Torus").is_ok();
    let mut fog = FogConfig::default();
    fog.enabled = true;
    fog.color = [0.64, 0.74, 0.86];
    if is_proc {
        fog.density = 0.085;
        fog.start_distance = 1.5;
        fog.height_density = 0.04;
        fog.max_opacity = 0.85;
    } else {
        fog.density = 0.65 / r.max(1.0);
        fog.start_distance = r * 0.40;
        fog.height_density = 0.35 / r.max(1.0);
        fog.max_opacity = 0.72;
    }
    renderer.set_fog_config(fog);
}

fn apply_fog_off(renderer: &Renderer, _shader: &Shader, _camera: &Camera) {
    let mut fog = FogConfig::default();
    fog.enabled = false;
    renderer.set_fog_config(fog);
}

fn apply_bloom_ssao_on(renderer: &Renderer, _shader: &Shader, _camera: &Camera) {
    let mut bloom = BloomConfig::default();
    bloom.threshold = 0.45;
    bloom.knee = 0.35;
    bloom.intensity = 0.9;
    renderer.set_bloom_config(bloom);

    let mut ssao = SsaoConfig::default();
    ssao.radius = 0.85;
    ssao.intensity = 1.8;
    ssao.power = 1.5;
    renderer.set_ssao_config(ssao);
    renderer.set_exposure(1.15);
}

fn apply_bloom_ssao_off(renderer: &Renderer, _shader: &Shader, _camera: &Camera) {
    let mut bloom = BloomConfig::default();
    bloom.intensity = 0.0;
    renderer.set_bloom_config(bloom);

    let mut ssao = SsaoConfig::default();
    ssao.intensity = 0.0;
    renderer.set_ssao_config(ssao);
    renderer.set_exposure(1.15);
}

fn apply_dof_on(renderer: &Renderer, _shader: &Shader, _camera: &Camera) {
    let r = renderer.scene_bounds().radius;
    renderer.set_post_chain(&full_post_chain());
    let mut dof = DepthOfFieldConfig::default();
    dof.enabled = true;
    dof.focus_distance = r * 0.50;
    dof.focus_range = r * 0.14;
    dof.max_blur_radius = 10.0;
    dof.near_blur_scale = 1.2;
    renderer.set_dof_config(dof);
}

fn apply_dof_off(renderer: &Renderer, _shader: &Shader, _camera: &Camera) {
    let mut dof = DepthOfFieldConfig::default();
    dof.enabled = false;
    renderer.set_dof_config(dof);
}

fn apply_motion_blur_on(renderer: &Renderer, _shader: &Shader, _camera: &Camera) {
    renderer.set_post_chain(&full_post_chain());
    let mut mb = MotionBlurConfig::default();
    mb.enabled = true;
    mb.strength = 1.4;
    mb.max_velocity_px = 28.0;
    mb.sample_count = 12;
    renderer.set_motion_blur_config(mb);
}

fn apply_motion_blur_off(renderer: &Renderer, _shader: &Shader, _camera: &Camera) {
    let mut mb = MotionBlurConfig::default();
    mb.enabled = false;
    renderer.set_motion_blur_config(mb);
}

fn golden_hour_lut(size: u32) -> Vec<[f32; 4]> {
    let mut data = Vec::with_capacity((size * size * size) as usize);
    let denom = (size.saturating_sub(1)).max(1) as f32;
    for b in 0..size {
        for g in 0..size {
            for r in 0..size {
                let rf = r as f32 / denom;
                let gf = g as f32 / denom;
                let bf = b as f32 / denom;
                // Warm golden highlights + cool teal shadows (classic film split-tone).
                let luma = 0.2126 * rf + 0.7152 * gf + 0.0722 * bf;
                let warm = (luma * 1.1).clamp(0.0, 1.0);
                let cool = (1.0 - luma).clamp(0.0, 1.0);
                let ro = (rf * 1.10 + warm * 0.08 - cool * 0.06).clamp(0.0, 1.0);
                let go = (gf * 0.99 + warm * 0.02 + cool * 0.02).clamp(0.0, 1.0);
                let bo = (bf * 0.80 - warm * 0.08 + cool * 0.14).clamp(0.0, 1.0);
                data.push([ro, go, bo, 1.0]);
            }
        }
    }
    data
}

fn apply_lut_on(renderer: &Renderer, _shader: &Shader, _camera: &Camera) {
    renderer.set_post_chain(&full_post_chain());
    let data = golden_hour_lut(DEFAULT_LUT_SIZE);
    let _ = renderer.set_lut_data(DEFAULT_LUT_SIZE, &data);
    renderer.set_lut_config(LutConfig {
        enabled: true,
        intensity: 1.0,
        size: DEFAULT_LUT_SIZE,
    });
}

fn apply_lut_off(renderer: &Renderer, _shader: &Shader, _camera: &Camera) {
    renderer.set_lut_config(LutConfig {
        enabled: false,
        intensity: 0.0,
        size: DEFAULT_LUT_SIZE,
    });
}

fn apply_fxaa_on(renderer: &Renderer, _shader: &Shader, _camera: &Camera) {
    renderer.set_post_chain(&full_post_chain());
    renderer.set_fxaa_config(FxaaConfig::from_quality(FxaaQuality::High, true));
}

fn apply_fxaa_off(renderer: &Renderer, _shader: &Shader, _camera: &Camera) {
    renderer.set_fxaa_config(FxaaConfig::from_quality(FxaaQuality::High, false));
}

fn apply_decals_on(renderer: &Renderer, _shader: &Shader, _camera: &Camera) {
    let b = renderer.scene_bounds();
    let r = b.radius;
    renderer.set_decals_enabled(true);
    let specs = [
        (Vec3::new(-r * 0.05, r * 0.02, r * 0.08), [0.95, 0.18, 0.18, 0.85], DecalBlendMode::Alpha),
        (Vec3::new(r * 0.08, r * 0.02, r * 0.10), [0.15, 0.65, 1.0, 0.80], DecalBlendMode::Alpha),
        (Vec3::new(-r * 0.24, r * 0.05, r * 0.06), [1.0, 0.85, 0.20, 0.85], DecalBlendMode::Additive),
    ];
    for (offset, color, mode) in specs {
        let transform =
            Mat4::from_scale_rotation_translation(Vec3::splat(r * 0.16), glam::Quat::IDENTITY, b.center + offset);
        let mut desc = DecalDesc::new(transform, color);
        desc.blend_mode = mode;
        desc.roughness = 0.25;
        desc.roughness_blend = 0.7;
        renderer.add_decal(desc);
    }
}

fn apply_decals_off(renderer: &Renderer, _shader: &Shader, _camera: &Camera) {
    renderer.set_decals_enabled(false);
}

fn apply_particles_on(renderer: &Renderer, _shader: &Shader, _camera: &Camera) {
    let b = renderer.scene_bounds();
    let r = b.radius;
    let is_proc = renderer.get_mesh("Torus").is_ok();
    renderer.set_particles_enabled(true);
    let (spark_pos, spray_pos, scale) = if is_proc {
        (Vec3::new(0.5, 0.4, 2.2), Vec3::new(2.2, 0.2, 3.0), 4.0)
    } else {
        (
            b.center + Vec3::new(-r * 0.08, r * 0.04, r * 0.14),
            b.center + Vec3::new(r * 0.06, r * 0.01, r * 0.24),
            r,
        )
    };
    // Warm rising campfire sparks
    let sparks = ParticleEmitterConfig {
        position: spark_pos.to_array(),
        direction: [0.0, 1.0, 0.0],
        spread: 0.55,
        speed_min: scale * 0.25,
        speed_max: scale * 0.55,
        lifetime_min: 0.4,
        lifetime_max: 1.0,
        size_start: scale * 0.032,
        size_end: scale * 0.008,
        color_start: [1.0, 0.72, 0.16, 1.0],
        color_end: [1.0, 0.18, 0.04, 0.0],
        gravity: [0.0, -scale * 0.15, 0.0],
        emit_rate: 180.0,
        max_particles: 512,
        mode: ParticleRenderMode::Billboard,
        blend_mode: ParticleBlendMode::Additive,
        enabled: true,
        ..ParticleEmitterConfig::default()
    };
    renderer.add_particle_emitter(sparks);
    // Cool sea-spray mist
    let spray = ParticleEmitterConfig {
        position: spray_pos.to_array(),
        direction: [0.0, 0.9, -0.3],
        spread: 0.85,
        speed_min: scale * 0.12,
        speed_max: scale * 0.30,
        lifetime_min: 0.6,
        lifetime_max: 1.4,
        size_start: scale * 0.042,
        size_end: scale * 0.085,
        color_start: [0.85, 0.95, 1.0, 0.42],
        color_end: [0.85, 0.95, 1.0, 0.0],
        gravity: [0.0, -scale * 0.08, 0.0],
        emit_rate: 120.0,
        max_particles: 384,
        mode: ParticleRenderMode::Billboard,
        blend_mode: ParticleBlendMode::Alpha,
        enabled: true,
        ..ParticleEmitterConfig::default()
    };
    renderer.add_particle_emitter(spray);
}

fn apply_particles_off(renderer: &Renderer, _shader: &Shader, _camera: &Camera) {
    renderer.set_particles_enabled(false);
}

fn apply_overlay_grid_on(renderer: &Renderer, _shader: &Shader, _camera: &Camera) {
    let b = renderer.scene_bounds();
    let step = (b.radius * 0.12).max(0.5);
    renderer.set_tonemap_mode(TonemapMode::Aces);
    renderer.set_exposure(1.05);
    let mut batch = OverlayBatch::new();
    batch.add_grid(10, step, [0.42, 0.56, 0.72, 0.80]);
    batch.add_axis_gizmo(b.center + Vec3::new(0.0, step * 0.1, 0.0), step * 3.0);
    renderer.set_overlay_batch(batch);
}

fn apply_overlay_grid_off(renderer: &Renderer, _shader: &Shader, _camera: &Camera) {
    renderer.set_tonemap_mode(TonemapMode::Aces);
    renderer.set_exposure(1.05);
    renderer.set_overlay_batch(OverlayBatch::new());
}

// ---------------------------------------------------------------------------
// Complete ordered gallery catalog (24 features)
// ---------------------------------------------------------------------------

pub const FEATURES: &[GalleryFeature] = &[
    // --- Core & Camera ---
    GalleryFeature {
        id: "baseline",
        title: "Default PBR Beach Diorama",
        category: "Core",
        summary: "Default PBR lit diorama with directional sun, procedural skybox, 3-cascade shadows, and ACES tonemapping.",
        msaa_samples: 1,
        warmup_frames: DEFAULT_WARMUP_FRAMES,
        requires_rt: false,
        deterministic: true,
        delta_label: None,
        min_mean_delta: 0.0,
        min_max_delta: 0,
        prepare_scene: None,
        apply: apply_baseline,
        apply_contrast: None,
        camera: overview_camera,
        prev_camera: None,
    },
    GalleryFeature {
        id: "camera_ortho",
        title: "Orthographic Camera",
        category: "Camera",
        summary: "Parallel orthographic projection via Camera::orthographic_size for isometric diorama framing.",
        msaa_samples: 1,
        warmup_frames: DEFAULT_WARMUP_FRAMES,
        requires_rt: false,
        deterministic: true,
        delta_label: None,
        min_mean_delta: 0.0,
        min_max_delta: 0,
        prepare_scene: None,
        apply: apply_baseline,
        apply_contrast: None,
        camera: ortho_camera,
        prev_camera: None,
    },
    GalleryFeature {
        id: "skybox_off",
        title: "Skybox Disabled",
        category: "Atmosphere",
        summary: "Renders geometry cleanly against the clear color with procedural skybox toggled off.",
        msaa_samples: 1,
        warmup_frames: DEFAULT_WARMUP_FRAMES,
        requires_rt: false,
        deterministic: true,
        delta_label: Some("skybox enabled"),
        min_mean_delta: 2.0,
        min_max_delta: 20,
        prepare_scene: None,
        apply: apply_skybox_off,
        apply_contrast: Some(apply_skybox_on),
        camera: overview_camera,
        prev_camera: None,
    },
    // --- Lighting & Shadows ---
    GalleryFeature {
        id: "shadows",
        title: "Cascaded Directional Shadows",
        category: "Lighting",
        summary: "3-cascade PCF directional shadow mapping compared against shadows disabled.",
        msaa_samples: 1,
        warmup_frames: DEFAULT_WARMUP_FRAMES,
        requires_rt: false,
        deterministic: true,
        delta_label: Some("shadows off"),
        min_mean_delta: 0.5,
        min_max_delta: 16,
        prepare_scene: None,
        apply: apply_shadows_on,
        apply_contrast: Some(apply_shadows_off),
        camera: overview_camera,
        prev_camera: None,
    },
    GalleryFeature {
        id: "multi_directional",
        title: "Multi-Directional Lights",
        category: "Lighting",
        summary: "3-point lighting with warm sunset key, cool sky fill, and rim directional lights (up to MAX_DIRECTIONAL_LIGHTS = 4).",
        msaa_samples: 1,
        warmup_frames: DEFAULT_WARMUP_FRAMES,
        requires_rt: false,
        deterministic: true,
        delta_label: Some("default single sun"),
        min_mean_delta: 3.0,
        min_max_delta: 24,
        prepare_scene: None,
        apply: apply_multi_directional,
        apply_contrast: Some(apply_baseline),
        camera: overview_camera,
        prev_camera: None,
    },
    GalleryFeature {
        id: "local_lights",
        title: "Dynamic Point & Spot Lights",
        category: "Lighting",
        summary: "Warm pier lantern, cool surf fill, and golden umbrella spotlight via the Forward3D light SSBO.",
        msaa_samples: 1,
        warmup_frames: DEFAULT_WARMUP_FRAMES,
        requires_rt: false,
        deterministic: true,
        delta_label: Some("local lights disabled"),
        min_mean_delta: 0.5,
        min_max_delta: 16,
        prepare_scene: None,
        apply: apply_local_lights_on,
        apply_contrast: Some(apply_local_lights_off),
        camera: overview_camera,
        prev_camera: None,
    },
    GalleryFeature {
        id: "area_lights",
        title: "Rect & Tube Area Lights",
        category: "Lighting",
        summary: "Warm storefront rect light and cool teal neon tube light shaded via representative-point LTC approximation.",
        msaa_samples: 1,
        warmup_frames: DEFAULT_WARMUP_FRAMES,
        requires_rt: false,
        deterministic: true,
        delta_label: Some("area lights disabled"),
        min_mean_delta: 0.4,
        min_max_delta: 8,
        prepare_scene: None,
        apply: apply_area_lights_on,
        apply_contrast: Some(apply_area_lights_off),
        camera: overview_camera,
        prev_camera: None,
    },
    GalleryFeature {
        id: "local_shadows",
        title: "Local-Light Cube Shadows",
        category: "Lighting",
        summary: "Point light positioned low over the beach chairs casting omnidirectional shadows via the cube-array atlas.",
        msaa_samples: 1,
        warmup_frames: DEFAULT_WARMUP_FRAMES,
        requires_rt: false,
        deterministic: true,
        delta_label: Some("local shadows off"),
        min_mean_delta: 0.15,
        min_max_delta: 10,
        prepare_scene: None,
        apply: apply_local_shadows_on,
        apply_contrast: Some(apply_local_shadows_off),
        camera: beach_closeup_camera,
        prev_camera: None,
    },
    GalleryFeature {
        id: "gi_probes",
        title: "SH L2 GI Probe Volume",
        category: "Lighting",
        summary: "Spherical-harmonics L2 irradiance probe grid baked over the diorama for indirect bounce lighting.",
        msaa_samples: 1,
        warmup_frames: DEFAULT_WARMUP_FRAMES,
        requires_rt: false,
        deterministic: true,
        delta_label: Some("GI disabled"),
        min_mean_delta: 0.1,
        min_max_delta: 5,
        prepare_scene: None,
        apply: apply_gi_probes_on,
        apply_contrast: Some(apply_gi_probes_off),
        camera: beach_closeup_camera,
        prev_camera: None,
    },
    // --- Reflections & Ray Tracing ---
    GalleryFeature {
        id: "reflections_ssr",
        title: "Screen-Space Reflections",
        category: "Reflections & RT",
        summary: "Full-resolution SSR history resolve across water, surf, and beach-house windows.",
        msaa_samples: 1,
        warmup_frames: 4,
        requires_rt: false,
        deterministic: true,
        delta_label: Some("reflections disabled"),
        min_mean_delta: 0.1,
        min_max_delta: 8,
        prepare_scene: None,
        apply: apply_reflections_ssr_on,
        apply_contrast: Some(apply_reflections_ssr_off),
        camera: reflections_camera,
        prev_camera: None,
    },
    GalleryFeature {
        id: "ray_tracing",
        title: "Hardware Ray Tracing",
        category: "Reflections & RT",
        summary: "VK_KHR_ray_query ray-traced occlusion shadows and reflections toggled on live hardware (skips when RT is unsupported).",
        msaa_samples: 1,
        warmup_frames: 4,
        requires_rt: true,
        deterministic: true,
        delta_label: Some("RT off (raster/SSR)"),
        min_mean_delta: 0.01,
        min_max_delta: 2,
        prepare_scene: None,
        apply: apply_ray_tracing_on,
        apply_contrast: Some(apply_ray_tracing_off),
        camera: reflections_camera,
        prev_camera: None,
    },
    GalleryFeature {
        id: "reflection_probe",
        title: "Baked Reflection Probe (PCC)",
        category: "Reflections & RT",
        summary: "Cubemap reflection probe with parallax-corrected proxy bounds baked from the diorama center.",
        msaa_samples: 1,
        warmup_frames: 3,
        requires_rt: false,
        deterministic: true,
        delta_label: Some("reflections disabled"),
        min_mean_delta: 0.1,
        min_max_delta: 8,
        prepare_scene: None,
        apply: apply_reflection_probe_on,
        apply_contrast: Some(apply_reflection_probe_off),
        camera: reflections_camera,
        prev_camera: None,
    },
    GalleryFeature {
        id: "oit",
        title: "Weighted Blended OIT",
        category: "Reflections & RT",
        summary: "Order-independent transparency pass for overlapping glass windows and translucent geometry.",
        msaa_samples: 1,
        warmup_frames: DEFAULT_WARMUP_FRAMES,
        requires_rt: false,
        deterministic: true,
        delta_label: Some("OIT disabled"),
        min_mean_delta: 0.05,
        min_max_delta: 2,
        prepare_scene: Some(prepare_oit_scene),
        apply: apply_oit_on,
        apply_contrast: Some(apply_oit_off),
        camera: overview_camera,
        prev_camera: None,
    },
    // --- Post-Processing & Atmosphere ---
    GalleryFeature {
        id: "tonemap_exposure",
        title: "HDR Exposure (ACES)",
        category: "Post-Processing",
        summary: "Linear HDR pipeline with ACES tonemapping and exposure boosted to 2.0.",
        msaa_samples: 1,
        warmup_frames: DEFAULT_WARMUP_FRAMES,
        requires_rt: false,
        deterministic: true,
        delta_label: Some("exposure 1.0"),
        min_mean_delta: 4.0,
        min_max_delta: 24,
        prepare_scene: None,
        apply: apply_tonemap_exposure_boost,
        apply_contrast: Some(apply_tonemap_exposure_default),
        camera: overview_camera,
        prev_camera: None,
    },
    GalleryFeature {
        id: "tonemap_agx",
        title: "AgX Tonemapper",
        category: "Post-Processing",
        summary: "Highlight-preserving AgX tonemapping mode compared against un-tonemapped output.",
        msaa_samples: 1,
        warmup_frames: DEFAULT_WARMUP_FRAMES,
        requires_rt: false,
        deterministic: true,
        delta_label: Some("tonemap none"),
        min_mean_delta: 2.0,
        min_max_delta: 20,
        prepare_scene: None,
        apply: apply_tonemap_agx,
        apply_contrast: Some(apply_tonemap_none),
        camera: overview_camera,
        prev_camera: None,
    },
    GalleryFeature {
        id: "tonemap_reinhard",
        title: "Reinhard Tonemapper",
        category: "Post-Processing",
        summary: "Classic Reinhard tone curve compared against ACES filmic tonemapping.",
        msaa_samples: 1,
        warmup_frames: DEFAULT_WARMUP_FRAMES,
        requires_rt: false,
        deterministic: true,
        delta_label: Some("tonemap ACES"),
        min_mean_delta: 1.0,
        min_max_delta: 12,
        prepare_scene: None,
        apply: apply_tonemap_reinhard,
        apply_contrast: Some(apply_tonemap_exposure_default),
        camera: overview_camera,
        prev_camera: None,
    },
    GalleryFeature {
        id: "fog",
        title: "Linear HDR Distance & Height Fog",
        category: "Atmosphere",
        summary: "Exponential distance and height coastal mist reconstructed from the scene depth buffer.",
        msaa_samples: 1,
        warmup_frames: DEFAULT_WARMUP_FRAMES,
        requires_rt: false,
        deterministic: true,
        delta_label: Some("fog disabled"),
        min_mean_delta: 2.0,
        min_max_delta: 20,
        prepare_scene: None,
        apply: apply_fog_on,
        apply_contrast: Some(apply_fog_off),
        camera: overview_camera,
        prev_camera: None,
    },
    GalleryFeature {
        id: "bloom_ssao",
        title: "Bloom & SSAO Compositor",
        category: "Post-Processing",
        summary: "HDR bloom glow combined with screen-space ambient occlusion in the compute compositor.",
        msaa_samples: 1,
        warmup_frames: DEFAULT_WARMUP_FRAMES,
        requires_rt: false,
        deterministic: true,
        delta_label: Some("bloom & SSAO zeroed"),
        min_mean_delta: 0.4,
        min_max_delta: 12,
        prepare_scene: None,
        apply: apply_bloom_ssao_on,
        apply_contrast: Some(apply_bloom_ssao_off),
        camera: overview_camera,
        prev_camera: None,
    },
    GalleryFeature {
        id: "dof",
        title: "Depth of Field Bokeh",
        category: "Post-Processing",
        summary: "Circle-of-confusion depth-of-field blur focused tightly on the beach chairs and umbrella.",
        msaa_samples: 1,
        warmup_frames: DEFAULT_WARMUP_FRAMES,
        requires_rt: false,
        deterministic: true,
        delta_label: Some("DoF disabled"),
        min_mean_delta: 0.5,
        min_max_delta: 16,
        prepare_scene: None,
        apply: apply_dof_on,
        apply_contrast: Some(apply_dof_off),
        camera: beach_closeup_camera,
        prev_camera: None,
    },
    GalleryFeature {
        id: "motion_blur",
        title: "Camera Motion Blur",
        category: "Post-Processing",
        summary: "Velocity-driven directional streak blur using previous-frame view-projection reprojection.",
        msaa_samples: 1,
        warmup_frames: 2,
        requires_rt: false,
        deterministic: true,
        delta_label: Some("motion blur disabled"),
        min_mean_delta: 0.5,
        min_max_delta: 16,
        prepare_scene: None,
        apply: apply_motion_blur_on,
        apply_contrast: Some(apply_motion_blur_off),
        camera: overview_camera,
        prev_camera: Some(motion_blur_prev_camera),
    },
    GalleryFeature {
        id: "color_grading_lut",
        title: "3D LUT Color Grading",
        category: "Post-Processing",
        summary: "Warm golden-hour highlights and cool teal shadow split-toning via a 16³ 3D color LUT.",
        msaa_samples: 1,
        warmup_frames: DEFAULT_WARMUP_FRAMES,
        requires_rt: false,
        deterministic: true,
        delta_label: Some("LUT disabled"),
        min_mean_delta: 2.0,
        min_max_delta: 20,
        prepare_scene: None,
        apply: apply_lut_on,
        apply_contrast: Some(apply_lut_off),
        camera: overview_camera,
        prev_camera: None,
    },
    GalleryFeature {
        id: "fxaa",
        title: "FXAA Anti-Aliasing",
        category: "Post-Processing",
        summary: "Compute-pass Fast Approximate Anti-Aliasing (High preset) smoothing pier, railing, and roof edges.",
        msaa_samples: 1,
        warmup_frames: DEFAULT_WARMUP_FRAMES,
        requires_rt: false,
        deterministic: true,
        delta_label: Some("FXAA disabled"),
        min_mean_delta: 0.05,
        min_max_delta: 8,
        prepare_scene: None,
        apply: apply_fxaa_on,
        apply_contrast: Some(apply_fxaa_off),
        camera: overview_camera,
        prev_camera: None,
    },
    // --- World Effects & Tools ---
    GalleryFeature {
        id: "decals",
        title: "Clustered Screen-Space Decals",
        category: "World Effects",
        summary: "Oriented box decals (Alpha & Additive) projected onto the beach sand and pier via the Forward3D cluster grid.",
        msaa_samples: 1,
        warmup_frames: DEFAULT_WARMUP_FRAMES,
        requires_rt: false,
        deterministic: true,
        delta_label: Some("decals disabled"),
        min_mean_delta: 0.1,
        min_max_delta: 10,
        prepare_scene: None,
        apply: apply_decals_on,
        apply_contrast: Some(apply_decals_off),
        camera: beach_closeup_camera,
        prev_camera: None,
    },
    GalleryFeature {
        id: "particles",
        title: "GPU Compute Particles",
        category: "World Effects",
        summary: "Additive campfire sparks and alpha-blended sea-spray mist simulated on the GPU with fixed_dt determinism.",
        msaa_samples: 1,
        warmup_frames: 24,
        requires_rt: false,
        deterministic: true,
        delta_label: Some("particles disabled"),
        min_mean_delta: 0.05,
        min_max_delta: 12,
        prepare_scene: None,
        apply: apply_particles_on,
        apply_contrast: Some(apply_particles_off),
        camera: beach_closeup_camera,
        prev_camera: None,
    },
    GalleryFeature {
        id: "overlay_grid",
        title: "MSAA Overlay Grid & Axes",
        category: "Tools & Debug",
        summary: "World grid and XYZ axis gizmo drawn over an MSAA=4 post-processed scene (regression guard for GH #51).",
        msaa_samples: 4,
        warmup_frames: DEFAULT_WARMUP_FRAMES,
        requires_rt: false,
        deterministic: true,
        delta_label: Some("empty overlay"),
        min_mean_delta: 0.2,
        min_max_delta: 20,
        prepare_scene: None,
        apply: apply_overlay_grid_on,
        apply_contrast: Some(apply_overlay_grid_off),
        camera: overview_camera,
        prev_camera: None,
    },
];

/// Look up a feature by its slug id.
#[allow(dead_code)]
pub fn find_feature(id: &str) -> Option<&'static GalleryFeature> {
    FEATURES.iter().find(|f| f.id == id)
}

/// Compute `(max_channel_diff, mean_channel_diff)` across RGB channels.
#[allow(dead_code)]
pub fn rgb_diff_stats(a: &[u8], b: &[u8]) -> (u8, f64) {
    let mut max_d = 0u8;
    let mut sum = 0u64;
    let pixels = a.len().min(b.len()) / 4;
    for (pa, pb) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
        let d = pa[0]
            .abs_diff(pb[0])
            .max(pa[1].abs_diff(pb[1]))
            .max(pa[2].abs_diff(pb[2]));
        max_d = max_d.max(d);
        sum += d as u64;
    }
    (max_d, sum as f64 / pixels.max(1) as f64)
}
