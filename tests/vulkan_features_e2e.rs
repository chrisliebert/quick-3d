#![cfg(all(feature = "native-gpu", not(target_arch = "wasm32")))]
// End-to-end Vulkan GPU test exercising every major S12-S18 rendering feature
// on a live hardware device (best run with VK_LAYER_KHRONOS_validation enabled):
// - Multi-directional lights (up to MAX_DIRECTIONAL_LIGHTS = 4)
// - 200 dynamic local lights (Point, Spot, Rect, Tube) + Forward3D toggle
// - Shadow cascades (1..=3), local-light shadows, shadow toggle
// - Full Camera API (perspective, ortho, FOV, clip planes, vertical move)
// - SamplerConfig (anisotropy, mip LOD bias)
// - Exposure, all 4 TonemapModes (Aces, Agx, Reinhard, None)
// - BloomConfig, SsaoConfig, FogConfig, FxaaConfig, LutConfig + custom LUT data
// - DepthOfFieldConfig, MotionBlurConfig, custom PostPass chains
// - ReflectionProbe + PCC bounds + bake_reflection_probes
// - Clustered screen-space Decals (Alpha, Multiply, Additive)
// - OIT, SSR, Ray Tracing (when supported)
// - GPU frustum culling, Hi-Z occlusion culling, auto-instancing
// - OverlayBatch (grid, wireframes, always-on-top gizmos)
// - GPU morph targets + weights + clear
// - SH L2 GI probe volume (config, bake, enable, intensity)
// - GPU compute particle emitters (Billboard & Ribbon, Alpha/Additive/Oit)
// - Material updates (double_sided, emissive, ao, unlit, clearcoat, sheen, transmission)
// - Dynamic resize + ray picking

use glam::{Mat4, Vec3};
use quick3d::common::{AlphaMode, MorphTarget, MorphTargetDelta};
use quick3d::camera::Camera;
use quick3d::display::Display;
use quick3d::renderer::{
    generate_identity_lut_3d, BloomConfig, DecalBlendMode, DecalDesc,
    DepthOfFieldConfig, DirectionalLight, FogConfig, FxaaConfig, FxaaQuality, GiProbeGridConfig,
    LutConfig, MaterialDesc, MotionBlurConfig, OverlayBatch, ParticleBlendMode,
    ParticleEmitterConfig, ParticleRenderMode, PassNode, PostPass, Renderer, SamplerConfig,
    SsaoConfig, TonemapMode, DEFAULT_LUT_SIZE, MAX_DIRECTIONAL_LIGHTS,
};
use quick3d::scene::Scene;
use quick3d::shader::Shader;

fn skip(reason: impl std::fmt::Display) {
    eprintln!("skipping vulkan_features_e2e GPU test: {reason}");
}

fn render_frames(renderer: &Renderer, display: &Display, shader: &Shader, camera: &Camera, n: usize, label: &str) {
    for i in 0..n {
        renderer
            .render(display, shader, camera)
            .unwrap_or_else(|e| panic!("{label} frame {i} failed: {e:?}"));
    }
}

fn main() {
    let w = 640u32;
    let h = 360u32;
    let display = match Display::new(w, h, "quick3d-vulkan-features-e2e", false) {
        Ok(d) => d,
        Err(e) => {
            skip(e);
            return;
        }
    };
    let scene = match Scene::from_obj_file("models/scene.obj") {
        Ok(s) => s,
        Err(e) => {
            skip(format!("{e:?}"));
            return;
        }
    };
    let mut renderer = match Renderer::new(&display, scene) {
        Ok(r) => r,
        Err(e) => {
            skip(format!("{e:?}"));
            return;
        }
    };
    let shader = Shader::default_vulkan().expect("default Vulkan shader");
    let bounds = renderer.scene_bounds();
    let eye = bounds.center + Vec3::new(0.0, bounds.radius * 0.35, bounds.radius * 1.3);
    let mut camera = Camera::look_at(w as f32, h as f32, eye, bounds.center);

    let mut checks = 0usize;

    // 1. Baseline & BackendCapabilities
    let caps = renderer.capabilities();
    assert!(caps.compute, "Vulkan backend must report compute support");
    assert!(caps.storage_buffers, "Vulkan backend must report SSBO support");
    assert!(!renderer.is_device_lost());
    render_frames(&renderer, &display, &shader, &camera, 4, "baseline");
    let s0 = renderer.stats();
    assert!(s0.total_objects > 0 && s0.hdr_target);
    println!("[OK] baseline: backend={} objects={} tris={} msaa={}x rt_supported={} draw_indirect_count={}",
        renderer.backend_name(), s0.total_objects, s0.visible_triangles, s0.msaa_samples,
        renderer.is_ray_tracing_supported(), renderer.draw_indirect_count_supported());
    checks += 1;

    // 2. Full Camera API (FOV, clip planes, vertical move, ortho)
    camera.set_fov(std::f32::consts::FRAC_PI_3);
    camera.set_clip_planes(0.2, 250.0);
    camera.move_up(0.5);
    camera.move_down(0.5);
    assert!(!camera.is_orthographic());
    render_frames(&renderer, &display, &shader, &camera, 2, "camera-persp");
    let mut ortho_cam =
        Camera::orthographic_size(w as f32, h as f32, bounds.radius * 1.5, 0.1, 200.0);
    ortho_cam.position = eye;
    ortho_cam.direction = (bounds.center - eye).normalize_or_zero();
    ortho_cam.modelview_matrix = Mat4::look_at_rh(eye, bounds.center, Vec3::Y).to_cols_array_2d();
    assert!(ortho_cam.is_orthographic());
    render_frames(&renderer, &display, &shader, &ortho_cam, 2, "camera-ortho");
    camera.set_fov(std::f32::consts::FRAC_PI_4);
    camera.set_clip_planes(0.1, 1000.0);
    println!("[OK] camera: perspective/FOV/clip/vertical + orthographic");
    checks += 1;

    // 3. Multi-directional lights (up to MAX_DIRECTIONAL_LIGHTS = 4)
    let mut d_ids = Vec::new();
    while renderer.directional_light_count() < MAX_DIRECTIONAL_LIGHTS {
        let idx = renderer.directional_light_count();
        let id = renderer
            .add_directional_light(DirectionalLight::new(
                Vec3::new((idx as f32) - 1.5, -1.0, -0.5).normalize(),
                [1.0, 0.9 - 0.1 * idx as f32, 0.8],
                1.0,
                idx == 0,
            ))
            .expect("add directional light");
        d_ids.push(id);
    }
    assert_eq!(renderer.directional_light_count(), MAX_DIRECTIONAL_LIGHTS);
    assert!(renderer.add_directional_light(DirectionalLight::default_sun()).is_none());
    render_frames(&renderer, &display, &shader, &camera, 2, "multi-dir-lights");
    for id in d_ids {
        assert!(renderer.remove_directional_light(id));
    }
    println!("[OK] multi-directional lights (filled to {MAX_DIRECTIONAL_LIGHTS}, cap enforced, restored)");
    checks += 1;

    // 4. 200 dynamic local lights (Point, Spot, Rect, Tube) + Forward3D toggle
    let mut l_ids = Vec::with_capacity(200);
    for i in 0..200usize {
        let angle = (i as f32) * 0.618_034 * std::f32::consts::TAU;
        let rad = bounds.radius * (0.2 + 0.6 * ((i % 7) as f32 / 6.0));
        let pos = bounds.center + Vec3::new(angle.cos() * rad, bounds.radius * 0.25, angle.sin() * rad);
        let col = [
            0.5 + 0.5 * (angle).sin(),
            0.5 + 0.5 * (angle + 2.0).sin(),
            0.5 + 0.5 * (angle + 4.0).sin(),
        ];
        let id = match i % 4 {
            0 => renderer.add_point_light(pos, col, 2.0, bounds.radius * 0.4),
            1 => renderer.add_spot_light(pos, col, bounds.radius * 0.5, 2.5, (bounds.center - pos).normalize_or_zero(), 0.35, 0.6),
            2 => renderer.add_rect_light(pos, col, 2.0, bounds.radius * 0.5, Vec3::NEG_Y, Vec3::X, 0.5, 0.3),
            _ => renderer.add_tube_light(pos, col, 2.0, bounds.radius * 0.5, Vec3::X, 0.6, 0.1),
        }
        .expect("dynamic light slot available");
        l_ids.push(id);
    }
    assert_eq!(renderer.light_count(), 200);
    renderer.set_forward_plus_enabled(true);
    render_frames(&renderer, &display, &shader, &camera, 2, "200-lights-forward3d");
    assert!(renderer.stats().forward_plus && renderer.stats().active_lights == 200);
    renderer.set_forward_plus_enabled(false);
    render_frames(&renderer, &display, &shader, &camera, 2, "200-lights-forward-loop");
    assert!(!renderer.stats().forward_plus);
    renderer.set_forward_plus_enabled(true);
    // Keep 4 diverse lights for subsequent checks
    for id in l_ids.drain(4..) {
        assert!(renderer.remove_light(id));
    }
    println!("[OK] 200 dynamic local lights (Point/Spot/Rect/Tube) + Forward3D on/off");
    checks += 1;

    // 5. Shadow cascades (1..=3), local-light shadows, shadow toggle
    for cascades in [1u32, 2, 3] {
        renderer.set_shadow_cascades(cascades);
        assert_eq!(renderer.shadow_cascade_count(), cascades);
        render_frames(&renderer, &display, &shader, &camera, 2, "csm");
        assert_eq!(renderer.stats().shadow_cascades, cascades);
    }
    renderer.set_local_light_shadows_enabled(false);
    render_frames(&renderer, &display, &shader, &camera, 1, "local-shadows-off");
    renderer.set_local_light_shadows_enabled(true);
    render_frames(&renderer, &display, &shader, &camera, 2, "local-shadows-on");
    println!("[OK] CSM cascades 1/2/3 + local shadow atlas toggle");
    checks += 1;

    // 6. SamplerConfig (anisotropy + mip LOD bias)
    renderer.set_sampler_config(SamplerConfig { anisotropy: 8.0, mip_lod_bias: -0.25 }).expect("sampler config");
    render_frames(&renderer, &display, &shader, &camera, 2, "sampler-config");
    renderer.set_sampler_config(SamplerConfig::default()).expect("restore sampler config");
    println!("[OK] SamplerConfig anisotropy + mip LOD bias");
    checks += 1;

    // 7. Exposure + all 4 TonemapModes + Bloom + SSAO + Fog + FXAA + 3D LUT + DoF + Motion Blur
    for mode in [TonemapMode::Aces, TonemapMode::Agx, TonemapMode::Reinhard, TonemapMode::None] {
        renderer.set_tonemap_mode(mode);
        renderer.set_exposure(1.2);
        render_frames(&renderer, &display, &shader, &camera, 2, "tonemap");
        assert_eq!(renderer.tonemap_mode(), mode);
    }
    renderer.set_tonemap_mode(TonemapMode::Aces);
    renderer.set_exposure(1.0);
    renderer.set_bloom_config(BloomConfig::default());
    renderer.set_ssao_config(SsaoConfig::default());
    renderer.set_fog_config(FogConfig { enabled: true, density: 0.08, height_density: 0.05, ..FogConfig::default() });
    renderer.set_fxaa_config(FxaaConfig::from_quality(FxaaQuality::High, true));
    let lut_data = generate_identity_lut_3d(DEFAULT_LUT_SIZE);
    renderer.set_lut_data(DEFAULT_LUT_SIZE, &lut_data).expect("upload 3D LUT");
    renderer.set_lut_config(LutConfig { enabled: true, intensity: 0.75, size: DEFAULT_LUT_SIZE });
    renderer.set_dof_config(DepthOfFieldConfig { enabled: true, focus_distance: bounds.radius * 1.3, ..DepthOfFieldConfig::default() });
    renderer.set_motion_blur_config(MotionBlurConfig { enabled: true, ..MotionBlurConfig::default() });
    renderer.set_post_chain(&[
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
    ]);
    // Move camera slightly between frames to exercise motion blur prev_view_proj.
    render_frames(&renderer, &display, &shader, &camera, 2, "full-post-chain-1");
    camera.move_right(0.15);
    render_frames(&renderer, &display, &shader, &camera, 2, "full-post-chain-2");
    camera.move_left(0.15);
    println!("[OK] full post chain (SSAO + SSR + Bloom + Fog + ACES/AgX/Reinhard/None + DoF + MotionBlur + 3D LUT + FXAA)");
    checks += 1;

    // 8. ReflectionProbe + PCC bounds + bake
    let p_id = renderer
        .add_reflection_probe_with_bounds(
            bounds.center + Vec3::new(0.0, 0.5, 0.0),
            bounds.radius,
            bounds.center - Vec3::splat(bounds.radius),
            bounds.center + Vec3::splat(bounds.radius),
        )
        .expect("add PCC reflection probe");
    assert!(renderer.set_reflection_probe_bounds(
        p_id,
        bounds.center - Vec3::splat(bounds.radius * 0.9),
        bounds.center + Vec3::splat(bounds.radius * 0.9),
    ));
    assert!(renderer.reflection_probe_bounds(p_id).is_some());
    renderer.bake_reflection_probes(&shader, &camera).expect("bake reflection probes");
    render_frames(&renderer, &display, &shader, &camera, 2, "pcc-probe");
    assert!(renderer.remove_reflection_probe(p_id));
    println!("[OK] ReflectionProbe + PCC bounds + bake");
    checks += 1;

    // 9. Clustered screen-space Decals (Alpha, Multiply, Additive)
    let mut d_handles = Vec::new();
    for (i, mode) in [DecalBlendMode::Alpha, DecalBlendMode::Multiply, DecalBlendMode::Additive].into_iter().enumerate() {
        let pos = bounds.center + Vec3::new((i as f32 - 1.0) * 0.6, 0.2, 0.0);
        let mut desc = DecalDesc::new(Mat4::from_translation(pos), [0.9, 0.2, 0.2, 0.7]);
        desc.blend_mode = mode;
        d_handles.push(renderer.add_decal(desc).expect("add decal"));
    }
    assert_eq!(renderer.decal_count(), 3);
    render_frames(&renderer, &display, &shader, &camera, 2, "decals");
    assert!(renderer.set_decal_transform(d_handles[0], Mat4::from_translation(bounds.center)));
    render_frames(&renderer, &display, &shader, &camera, 1, "decal-moved");
    for dh in d_handles {
        assert!(renderer.remove_decal(dh));
    }
    println!("[OK] clustered decals (Alpha/Multiply/Additive, add/move/remove)");
    checks += 1;

    // 10. OIT + SSR + Ray Tracing toggle
    renderer.set_oit_enabled(true);
    render_frames(&renderer, &display, &shader, &camera, 2, "oit-on");
    if renderer.is_ray_tracing_supported() {
        renderer.set_ray_tracing_enabled(true);
        render_frames(&renderer, &display, &shader, &camera, 2, "rt-oit-on");
        assert!(renderer.stats().ray_tracing_active);
        renderer.set_ray_tracing_enabled(false);
    }
    renderer.set_oit_enabled(false);
    println!("[OK] OIT + SSR + RT toggle (rt_supported={})", renderer.is_ray_tracing_supported());
    checks += 1;

    // 11. GPU frustum culling + Hi-Z occlusion culling + auto-instancing
    renderer.set_auto_instancing_enabled(true);
    renderer.set_gpu_culling_enabled(true);
    renderer.set_hiz_culling_enabled(true);
    render_frames(&renderer, &display, &shader, &camera, 4, "gpu-cull-hiz-instancing");
    renderer.set_hiz_culling_enabled(false);
    renderer.set_gpu_culling_enabled(false);
    renderer.set_auto_instancing_enabled(false);
    println!("[OK] GPU frustum culling + Hi-Z occlusion culling + auto-instancing");
    checks += 1;

    // 12. OverlayBatch (grid + wireframe + gizmo)
    let mut overlay = OverlayBatch::default();
    overlay.add_grid(10, 1.0, [0.4, 0.4, 0.4, 0.8]);
    overlay.push_depth_line(bounds.center, bounds.center + Vec3::Y * 2.0, [0.0, 1.0, 0.0, 1.0]);
    renderer.set_overlay_batch(overlay);
    render_frames(&renderer, &display, &shader, &camera, 2, "overlay");
    renderer.clear_overlay();
    println!("[OK] OverlayBatch grid + gizmo line");
    checks += 1;

    // 13. GPU morph targets + weights
    if let Some(first_mesh) = renderer.mesh_ids().into_iter().next() {
        let m_name = renderer.get_mesh("ground").ok().map(|_| "ground");
        let target_id = m_name.and_then(|n| renderer.mesh_id_by_name(n)).unwrap_or(first_mesh);
        let target = MorphTarget::new(
            "lift",
            vec![MorphTargetDelta {
                position: [0.0, 0.05, 0.0],
                normal: [0.0, 0.0, 0.0],
                tangent: [0.0, 0.0, 0.0],
            }],
        );
        renderer.set_mesh_morph_targets(target_id, &[target]).expect("set morph targets");
        renderer.set_morph_weights(target_id, &[0.5]).expect("set morph weights");
        render_frames(&renderer, &display, &shader, &camera, 2, "morph-targets");
        renderer.clear_mesh_morph_targets(target_id).expect("clear morph targets");
        println!("[OK] GPU morph targets upload/weights/clear");
        checks += 1;
    }

    // 14. SH L2 GI probe volume
    let gi_cfg = GiProbeGridConfig {
        origin: [bounds.center.x - 2.0, bounds.center.y, bounds.center.z - 2.0],
        spacing: [1.5, 1.5, 1.5],
        dimensions: [3, 2, 3],
        enabled: true,
        intensity: 0.8,
        ..GiProbeGridConfig::default()
    };
    renderer.set_gi_grid_config(gi_cfg);
    renderer.bake_gi_probes().expect("bake GI probes");
    renderer.set_gi_enabled(true);
    renderer.set_gi_intensity(0.6);
    assert_eq!(renderer.gi_probe_count(), 18);
    render_frames(&renderer, &display, &shader, &camera, 2, "gi-probes");
    renderer.set_gi_enabled(false);
    println!("[OK] SH L2 GI probe grid (bake + sample + toggle)");
    checks += 1;

    // 15. GPU compute particle emitters (Billboard & Ribbon, Alpha/Additive/Oit)
    let mut e_ids = Vec::new();
    for (mode, blend) in [
        (ParticleRenderMode::Billboard, ParticleBlendMode::Alpha),
        (ParticleRenderMode::Billboard, ParticleBlendMode::Additive),
        (ParticleRenderMode::Ribbon, ParticleBlendMode::Oit),
    ] {
        let cfg = ParticleEmitterConfig {
            position: bounds.center.to_array(),
            mode,
            blend_mode: blend,
            max_particles: 64,
            emit_rate: 40.0,
            enabled: true,
            ..ParticleEmitterConfig::default()
        };
        e_ids.push(renderer.add_particle_emitter(cfg).expect("add particle emitter"));
    }
    assert_eq!(renderer.particle_emitter_count(), 3);
    renderer.set_particles_enabled(true);
    render_frames(&renderer, &display, &shader, &camera, 4, "particles");
    renderer.set_particles_enabled(false);
    for eid in e_ids {
        assert!(renderer.remove_particle_emitter(eid));
    }
    println!("[OK] GPU compute particle emitters (Billboard/Ribbon, Alpha/Additive/Oit)");
    checks += 1;

    // 16. Custom PBR Material (clearcoat, sheen, transmission, emissive, double_sided, unlit)
    let mat_id = renderer
        .add_material(MaterialDesc {
            name: "e2e_clearcoat".to_string(),
            diffuse: [0.8, 0.2, 0.2],
            metallic_factor: 0.1,
            roughness_factor: 0.25,
            alpha_mode: AlphaMode::Opaque,
            double_sided: true,
            emissive_factor: [0.1, 0.05, 0.0],
            unlit: false,
            clearcoat_factor: 1.0,
            clearcoat_roughness: 0.08,
            sheen_color: [0.2, 0.2, 0.4],
            sheen_roughness: 0.5,
            transmission_factor: 0.2,
            ior: 1.5,
            ..MaterialDesc::default()
        })
        .expect("add material");
    assert!(renderer.material_id_by_name("e2e_clearcoat").is_some());
    renderer.remove_material(mat_id).expect("remove material");
    println!("[OK] MaterialDesc clearcoat/sheen/transmission/emissive/double_sided lifecycle");
    checks += 1;

    // 17. Dynamic resize + ray picking
    assert!(renderer.resize(800, 450).is_ok());
    camera = camera.set_aspect(800.0, 450.0);
    render_frames(&renderer, &display, &shader, &camera, 2, "resized-800x450");
    let _hit = renderer.pick_ray(&camera, 0.0, 0.0);
    println!("[OK] resize (800x450) + pick_ray");
    checks += 1;

    // Clean up remaining test lights
    for id in l_ids {
        let _ = renderer.remove_light(id);
    }

    println!("PASS: vulkan_features_e2e completed {checks} live GPU feature checks");
}
