// Copyright (C) 2016-2026 Chris Liebert
// This software is available under the "MIT License" see LICENSE
//
// B-171: Integration and shader-validation tests for the WebGPU backend.
//
// Non-gated checks (downlevel capability fallbacks, WGSL disk inventory, and
// wasm32 WebGPU bundle/viewer/TypeScript contracts) always run under default
// `cargo test --test webgpu_parity`. WebGPU/naga/headless-adapter checks run
// under `--features webgpu` and `--features native-gpu,webgpu`.

use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;

use quick3d::BackendCapabilities;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn read_repo_file(rel: &str) -> String {
    let path = repo_root().join(rel);
    fs::read_to_string(&path).unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()))
}

// ---------------------------------------------------------------------------
// Downlevel capability fallback paths (always enabled, no GPU required)
// ---------------------------------------------------------------------------

#[test]
fn downlevel_webgl2_capabilities_disable_compute_and_clamp_msaa() {
    let caps = BackendCapabilities::downlevel_webgl2();
    assert!(caps.is_downlevel(), "WebGL2 profile must report downlevel");
    assert!(!caps.compute);
    assert!(!caps.storage_buffers);
    assert!(!caps.float16);
    assert!(!caps.float32_filterable);
    assert!(!caps.multi_draw_indirect);
    assert!(!caps.draw_indirect_count);
    assert!(!caps.ray_tracing_supported);
    assert!(!caps.supports_compute_pass());
    assert!(!caps.supports_forward_plus());
    assert!(!caps.supports_bloom());
    assert!(!caps.supports_ssao());
    assert!(!caps.supports_fxaa());
    assert!(!caps.supports_hiz());
    assert!(!caps.supports_gpu_particles());
    assert!((caps.max_anisotropy - 1.0).abs() < 1e-6);
    assert_eq!(caps.max_sample_count, 1);
    assert_eq!(caps.clamp_msaa_samples(4), 1);
    assert_eq!(caps.clamp_msaa_samples(2), 1);
    assert_eq!(caps.clamp_msaa_samples(1), 1);
    assert_eq!(caps.clamp_msaa_samples(0), 1);

    let report = caps.active_feature_report();
    assert!(
        report.contains("downlevel"),
        "expected downlevel marker in report: {report}"
    );
    assert!(report.contains("compute=false"), "unexpected report: {report}");
    assert!(report.contains("forward_plus=false"), "unexpected report: {report}");
    assert!(report.contains("rt=false"), "unexpected report: {report}");
}

#[test]
fn full_compute_capabilities_enable_all_paths_and_clamp_msaa() {
    let caps = BackendCapabilities {
        compute: true,
        storage_buffers: true,
        float16: true,
        float32_filterable: true,
        multi_draw_indirect: true,
        draw_indirect_count: true,
        max_anisotropy: 16.0,
        max_sample_count: 4,
        max_storage_buffer_binding_size: 128 * 1024 * 1024,
        max_storage_buffers_per_shader_stage: 8,
        max_texture_dimension_2d: 8192,
        ray_tracing_supported: false,
    };

    assert!(!caps.is_downlevel());
    assert!(caps.supports_compute_pass());
    assert!(caps.supports_forward_plus());
    assert!(caps.supports_bloom());
    assert!(caps.supports_ssao());
    assert!(caps.supports_fxaa());
    assert!(caps.supports_hiz());
    assert!(caps.supports_gpu_particles());
    assert_eq!(caps.clamp_msaa_samples(8), 4);
    assert_eq!(caps.clamp_msaa_samples(4), 4);
    assert_eq!(caps.clamp_msaa_samples(3), 2);
    assert_eq!(caps.clamp_msaa_samples(2), 2);
    assert_eq!(caps.clamp_msaa_samples(1), 1);
    assert_eq!(caps.clamp_msaa_samples(0), 1);

    let report = caps.active_feature_report();
    assert!(
        report.contains("full compute"),
        "expected full compute marker in report: {report}"
    );
    assert!(report.contains("forward_plus=true"), "unexpected report: {report}");
    assert!(report.contains("max_msaa=4x"), "unexpected report: {report}");
}

#[test]
fn partial_capabilities_gate_forward_plus_and_ssbo_paths() {
    let no_ssbo = BackendCapabilities {
        compute: true,
        storage_buffers: false,
        max_sample_count: 2,
        ..BackendCapabilities::downlevel_webgl2()
    };
    assert!(no_ssbo.is_downlevel());
    assert!(!no_ssbo.supports_compute_pass());
    assert!(!no_ssbo.supports_forward_plus());
    assert!(!no_ssbo.supports_hiz());
    assert!(!no_ssbo.supports_gpu_particles());
    assert!(no_ssbo.supports_bloom());
    assert!(no_ssbo.supports_ssao());
    assert!(no_ssbo.supports_fxaa());
    assert_eq!(no_ssbo.clamp_msaa_samples(4), 2);

    let few_ssbos = BackendCapabilities {
        compute: true,
        storage_buffers: true,
        max_storage_buffers_per_shader_stage: 3,
        ..BackendCapabilities::downlevel_webgl2()
    };
    assert!(!few_ssbos.is_downlevel());
    assert!(few_ssbos.supports_compute_pass());
    assert!(
        !few_ssbos.supports_forward_plus(),
        "Forward3D requires at least 4 storage buffers per shader stage"
    );
}

// ---------------------------------------------------------------------------
// Static WGSL disk inventory & wasm32 WebGPU bundle/viewer contracts
// ---------------------------------------------------------------------------

#[test]
fn wgsl_disk_inventory_matches_non_rt_glsl_shaders() {
    let root = repo_root();
    let shaders_dir = root.join("shaders");
    let wgsl_dir = shaders_dir.join("wgsl");
    let excluded: BTreeSet<&str> = ["vulkan_rt.frag", "gi_probe_update_rt.comp"]
        .into_iter()
        .collect();

    let mut glsl_non_rt = BTreeSet::new();
    for entry in fs::read_dir(&shaders_dir).expect("read shaders/") {
        let path = entry.expect("dir entry").path();
        if !path.is_file() {
            continue;
        }
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
        if matches!(ext, "vert" | "frag" | "comp") {
            let name = path.file_name().and_then(|n| n.to_str()).unwrap();
            if !excluded.contains(name) {
                glsl_non_rt.insert(name.to_string());
            }
        }
    }

    let mut wgsl_names = BTreeSet::new();
    for entry in fs::read_dir(&wgsl_dir).expect("read shaders/wgsl/") {
        let path = entry.expect("dir entry").path();
        if !path.is_file() {
            continue;
        }
        let name = path.file_name().and_then(|n| n.to_str()).unwrap();
        let base = name
            .strip_suffix(".wgsl")
            .unwrap_or_else(|| panic!("unexpected non-.wgsl file in shaders/wgsl/: {name}"));
        wgsl_names.insert(base.to_string());
    }

    assert_eq!(wgsl_names.len(), 23, "expected 23 non-RT WGSL shaders");
    assert_eq!(
        wgsl_names, glsl_non_rt,
        "shaders/wgsl/*.wgsl must match every non-RT shader in shaders/"
    );
    assert!(!wgsl_names.contains("vulkan_rt.frag"));
    assert!(!wgsl_names.contains("gi_probe_update_rt.comp"));
}

#[test]
fn wasm32_webgpu_manifest_and_workflow_contract() {
    let manifest = read_repo_file("Cargo.toml");
    assert!(
        manifest.contains("name = \"wasm_scene\""),
        "Cargo.toml must declare wasm_scene example"
    );
    assert!(
        manifest.contains("path = \"examples-wasm/src/scene.rs\""),
        "wasm_scene must point to examples-wasm/src/scene.rs"
    );
    assert!(
        manifest.contains("required-features = [\"webgpu\", \"wasm-export\"]"),
        "wasm_scene must require webgpu and wasm-export features"
    );
    let wgpu_line = manifest
        .lines()
        .find(|l| l.trim_start().starts_with("wgpu ="))
        .expect("wgpu dependency line in Cargo.toml");
    assert!(
        wgpu_line.contains("\"webgl\""),
        "wgpu dependency must enable \"webgl\" downlevel feature: {wgpu_line}"
    );
    let naga_line = manifest
        .lines()
        .find(|l| l.trim_start().starts_with("naga ="))
        .expect("naga dependency line in Cargo.toml");
    assert!(
        naga_line.contains("\"wgsl-in\""),
        "naga dependency must enable \"wgsl-in\": {naga_line}"
    );

    let workflow = read_repo_file(".github/workflows/wasm.yml");
    for needle in [
        "cargo build --example wasm_scene --release --target wasm32-unknown-unknown --no-default-features --features webgpu,wasm-export",
        "examples-wasm/web/pkg-scene",
        "wasm_scene.wasm",
        "MAX_SCENE_WASM_BYTES",
        "wasm_scene_bg.wasm",
        "webgpu-browser-smoke",
        "viewer.html",
    ] {
        assert!(
            workflow.contains(needle),
            ".github/workflows/wasm.yml missing WebGPU CI contract item: {needle}"
        );
    }
}

#[test]
fn wasm32_webgpu_viewer_and_typescript_contract() {
    let scene_rs = read_repo_file("examples-wasm/src/scene.rs");
    for needle in [
        "pub struct WasmSceneViewer",
        "WebGpuBackendPreference",
        "WebGpuConfig",
        "WebGpuRenderer",
        "#[wasm_bindgen(js_name = loadDemoScene)]",
        "#[wasm_bindgen(js_name = loadSceneBytes)]",
        "#[wasm_bindgen(js_name = renderFrame)]",
        "caps.is_downlevel()",
        "self.renderer.is_device_lost()",
    ] {
        assert!(
            scene_rs.contains(needle),
            "examples-wasm/src/scene.rs missing contract item: {needle}"
        );
    }

    let viewer_html = read_repo_file("examples-wasm/web/viewer.html");
    for needle in [
        "./pkg-scene/wasm_scene.js",
        "id=\"backend-badge\"",
        "id=\"hud-adapter\"",
        "id=\"hud-draws\"",
        "id=\"fallback-reason\"",
        "viewer.adapterName()",
    ] {
        assert!(
            viewer_html.contains(needle),
            "examples-wasm/web/viewer.html missing contract item: {needle}"
        );
    }

    let dts = read_repo_file("ffi/TypeScript/quick3d.d.ts");
    for needle in [
        "export type BackendKind",
        "export type WebGpuBackendPreference",
        "export interface WebGpuConfig",
        "export interface BackendCapabilities",
        "export interface BackendCapabilitiesJson",
        "export interface RenderStats",
        "export interface WasmFrameStatsJson",
        "export interface WebGpuRendererContract",
        "export class WasmSceneViewer",
        "capabilitiesJson(): string",
    ] {
        assert!(
            dts.contains(needle),
            "ffi/TypeScript/quick3d.d.ts missing contract item: {needle}"
        );
    }
}

// ---------------------------------------------------------------------------
// Feature-gated WebGPU shader validation, struct parity & adapter checks
// ---------------------------------------------------------------------------

#[cfg(feature = "webgpu")]
mod webgpu_checks {
    use std::collections::BTreeSet;
    use std::mem::{align_of, size_of};

    use glam::{Mat4, Vec3, Vec4};
    use quick3d::common::VertexPbr;
    use quick3d::gi::GpuGiUniforms;
    use quick3d::webgpu::compute_features::{
        GpuCullObject, GpuGiProbe, GpuMorphDelta, GpuMorphParams, GpuSkinInfluence,
        RT_BOUNCE_UNSUPPORTED_MSG,
    };
    use quick3d::webgpu::environment::{OIT_RESOLVE_WGSL, OverlayUniforms, SkyboxParamsUniform, WebGpuDecalRecord};
    use quick3d::webgpu::lighting::{
        WebGpuDecalUniforms, WebGpuLightCullUniforms, WebGpuLightKind, WebGpuLightRecord,
        WebGpuLightUniforms, WebGpuLocalShadowUniforms,
    };
    use quick3d::webgpu::post::{HDR_BLIT_WGSL, WebGpuTonemapMode};
    use quick3d::webgpu::resources::{
        WebGpuDirectionalLightUniforms, WebGpuDrawUniforms, WebGpuFrameUniforms,
        WebGpuMaterialUniforms, build_frame_uniforms, webgpu_clip_matrix,
    };
    use quick3d::webgpu::shaders::{
        WGSL_SHADERS, lit_fragment_wgsl, lit_vertex_wgsl, validate_all_wgsl, validate_wgsl_module,
        wgsl_shader_source,
    };
    use quick3d::webgpu::{WebGpuBackendPreference, WebGpuConfig};

    fn wgsl_struct_span(module: &naga::Module, struct_name: &str) -> u32 {
        for (_, ty) in module.types.iter() {
            if ty.name.as_deref() == Some(struct_name) {
                if let naga::TypeInner::Struct { span, .. } = ty.inner {
                    return span;
                }
            }
        }
        panic!("WGSL struct '{struct_name}' not found in module");
    }

    #[test]
    fn all_wgsl_shaders_validate_with_naga_and_respect_group_limit() {
        let count =
            validate_all_wgsl().unwrap_or_else(|e| panic!("WGSL validation failed:\n{e}"));
        assert_eq!(count, 23, "expected all 23 non-RT WGSL shaders to validate");

        let names: BTreeSet<&str> = WGSL_SHADERS.iter().map(|(n, _)| *n).collect();
        assert_eq!(names.len(), 23, "WGSL_SHADERS must not contain duplicates");
        assert!(!names.contains("vulkan_rt.frag"));
        assert!(!names.contains("gi_probe_update_rt.comp"));
        assert_eq!(wgsl_shader_source("vulkan.vert"), Some(lit_vertex_wgsl()));
        assert_eq!(wgsl_shader_source("vulkan.frag"), Some(lit_fragment_wgsl()));
        assert_eq!(wgsl_shader_source("vulkan_rt.frag"), None);

        for &(name, src) in WGSL_SHADERS {
            let module = naga::front::wgsl::parse_str(src)
                .unwrap_or_else(|e| panic!("parse {name}: {}", e.emit_to_string(src)));
            for (_, var) in module.global_variables.iter() {
                if let Some(binding) = &var.binding {
                    assert!(
                        binding.group < 4,
                        "{name} uses @group({}) outside WebGPU core @group(0..=3)",
                        binding.group
                    );
                }
            }
        }

        // Inline composite/blit WGSL shaders must also validate under core WebGPU rules.
        validate_wgsl_module("oit_resolve.inline", OIT_RESOLVE_WGSL)
            .expect("OIT_RESOLVE_WGSL must validate");
        validate_wgsl_module("hdr_blit.inline", HDR_BLIT_WGSL)
            .expect("HDR_BLIT_WGSL must validate");
    }

    #[test]
    fn struct_sizes_alignment_bytemuck_and_wgsl_span_parity() {
        // Core frame / draw / material / light uniform blocks.
        assert_eq!(size_of::<WebGpuDirectionalLightUniforms>(), 32);
        assert_eq!(size_of::<WebGpuFrameUniforms>(), 8448);
        assert_eq!(size_of::<WebGpuDrawUniforms>(), 128);
        assert_eq!(size_of::<WebGpuMaterialUniforms>(), 144);
        assert_eq!(size_of::<VertexPbr>(), 48);

        assert_eq!(size_of::<WebGpuLightUniforms>(), 64);
        assert_eq!(size_of::<WebGpuDecalUniforms>(), 192);
        assert_eq!(size_of::<WebGpuLocalShadowUniforms>(), 480);
        assert_eq!(size_of::<WebGpuLightCullUniforms>(), 192);

        // Compute / skinning / morph / culling / GI structs.
        assert_eq!(size_of::<GpuSkinInfluence>(), 32);
        assert_eq!(size_of::<GpuMorphDelta>(), 48);
        assert_eq!(size_of::<GpuMorphParams>(), 32);
        assert_eq!(size_of::<GpuCullObject>(), 80);
        assert_eq!(size_of::<GpuGiProbe>(), 144);
        assert_eq!(size_of::<GpuGiUniforms>(), 64);

        // Environment / overlay helper structs.
        assert_eq!(size_of::<SkyboxParamsUniform>(), 16);
        assert_eq!(size_of::<OverlayUniforms>(), 64);

        // 16-byte uniform/storage buffer size multiples.
        for (name, sz) in [
            ("WebGpuDirectionalLightUniforms", size_of::<WebGpuDirectionalLightUniforms>()),
            ("WebGpuFrameUniforms", size_of::<WebGpuFrameUniforms>()),
            ("WebGpuDrawUniforms", size_of::<WebGpuDrawUniforms>()),
            ("WebGpuMaterialUniforms", size_of::<WebGpuMaterialUniforms>()),
            ("WebGpuLightUniforms", size_of::<WebGpuLightUniforms>()),
            ("WebGpuDecalUniforms", size_of::<WebGpuDecalUniforms>()),
            ("WebGpuLocalShadowUniforms", size_of::<WebGpuLocalShadowUniforms>()),
            ("WebGpuLightCullUniforms", size_of::<WebGpuLightCullUniforms>()),
            ("GpuSkinInfluence", size_of::<GpuSkinInfluence>()),
            ("GpuMorphDelta", size_of::<GpuMorphDelta>()),
            ("GpuMorphParams", size_of::<GpuMorphParams>()),
            ("GpuCullObject", size_of::<GpuCullObject>()),
            ("GpuGiProbe", size_of::<GpuGiProbe>()),
            ("GpuGiUniforms", size_of::<GpuGiUniforms>()),
            ("SkyboxParamsUniform", size_of::<SkyboxParamsUniform>()),
            ("OverlayUniforms", size_of::<OverlayUniforms>()),
        ] {
            assert_eq!(sz % 16, 0, "{name} size {sz} must be 16-byte aligned");
        }

        // Basic Rust alignment check (4-byte f32/u32 fields, no hidden padding).
        assert_eq!(align_of::<WebGpuFrameUniforms>(), 4);
        assert_eq!(align_of::<WebGpuDrawUniforms>(), 4);
        assert_eq!(align_of::<WebGpuMaterialUniforms>(), 4);

        // bytemuck byte-slice sanity checks.
        let dir = WebGpuDirectionalLightUniforms::default();
        assert_eq!(bytemuck::bytes_of(&dir).len(), 32);
        let frame = WebGpuFrameUniforms::default();
        assert_eq!(bytemuck::bytes_of(&frame).len(), 8448);
        let draw = WebGpuDrawUniforms::default();
        assert_eq!(bytemuck::bytes_of(&draw).len(), 128);
        let mat = WebGpuMaterialUniforms::default();
        assert_eq!(bytemuck::bytes_of(&mat).len(), 144);
        let gi = GpuGiProbe::default();
        assert_eq!(bytemuck::bytes_of(&gi).len(), 144);
        let cull = GpuCullObject::default();
        assert_eq!(bytemuck::bytes_of(&cull).len(), 80);

        // Cross-check naga-computed WGSL struct spans against Rust sizes.
        let vert_src = lit_vertex_wgsl();
        let vert = naga::front::wgsl::parse_str(vert_src).expect("parse vulkan.vert.wgsl");
        assert_eq!(
            wgsl_struct_span(&vert, "DirectionalLightUniforms") as usize,
            size_of::<WebGpuDirectionalLightUniforms>()
        );
        assert_eq!(
            wgsl_struct_span(&vert, "LocalShadowUniforms") as usize,
            size_of::<WebGpuLocalShadowUniforms>()
        );
        assert_eq!(
            wgsl_struct_span(&vert, "FrameUniforms") as usize,
            size_of::<WebGpuFrameUniforms>()
        );
        assert_eq!(
            wgsl_struct_span(&vert, "DrawUniforms") as usize,
            size_of::<WebGpuDrawUniforms>()
        );
        assert_eq!(
            wgsl_struct_span(&vert, "SkinInfluence") as usize,
            size_of::<GpuSkinInfluence>()
        );
        assert_eq!(
            wgsl_struct_span(&vert, "MorphDelta") as usize,
            size_of::<GpuMorphDelta>()
        );
        assert_eq!(
            wgsl_struct_span(&vert, "MorphParams") as usize,
            size_of::<GpuMorphParams>()
        );

        let frag_src = lit_fragment_wgsl();
        let frag = naga::front::wgsl::parse_str(frag_src).expect("parse vulkan.frag.wgsl");
        assert_eq!(
            wgsl_struct_span(&frag, "FrameUniforms") as usize,
            size_of::<WebGpuFrameUniforms>()
        );
        assert_eq!(
            wgsl_struct_span(&frag, "DrawUniforms") as usize,
            size_of::<WebGpuDrawUniforms>()
        );
        assert_eq!(
            wgsl_struct_span(&frag, "MaterialUniforms") as usize,
            size_of::<WebGpuMaterialUniforms>()
        );
        assert_eq!(
            wgsl_struct_span(&frag, "LightUniforms") as usize,
            size_of::<WebGpuLightUniforms>()
        );
        assert_eq!(
            wgsl_struct_span(&frag, "DecalUniforms") as usize,
            size_of::<WebGpuDecalUniforms>()
        );
        assert_eq!(
            wgsl_struct_span(&frag, "GiUniforms") as usize,
            size_of::<GpuGiUniforms>()
        );
        assert_eq!(
            wgsl_struct_span(&frag, "GiProbe") as usize,
            size_of::<GpuGiProbe>()
        );

        let cull_src = wgsl_shader_source("gpu_frustum_cull.comp").expect("cull shader");
        let cull_mod = naga::front::wgsl::parse_str(cull_src).expect("parse gpu_frustum_cull.comp");
        assert_eq!(
            wgsl_struct_span(&cull_mod, "CullObject") as usize,
            size_of::<GpuCullObject>()
        );

        let gi_src = wgsl_shader_source("gi_probe_update.comp").expect("gi shader");
        let gi_mod = naga::front::wgsl::parse_str(gi_src).expect("parse gi_probe_update.comp");
        assert_eq!(
            wgsl_struct_span(&gi_mod, "GiProbe") as usize,
            size_of::<GpuGiProbe>()
        );
        assert_eq!(
            wgsl_struct_span(&gi_mod, "GiUniforms") as usize,
            size_of::<GpuGiUniforms>()
        );
    }

    #[test]
    fn webgpu_preference_config_and_encoding_helpers() {
        let cfg = WebGpuConfig::default();
        assert_eq!(cfg.backend_preference, WebGpuBackendPreference::Auto);
        assert!(cfg.backends.is_none());
        assert_eq!(cfg.msaa_samples, 1);
        assert_eq!(
            WebGpuBackendPreference::WebGl2.to_backends(),
            wgpu::Backends::GL
        );
        #[cfg(not(target_arch = "wasm32"))]
        {
            assert_eq!(
                WebGpuBackendPreference::Auto.to_backends(),
                wgpu::Backends::PRIMARY
            );
            assert_eq!(
                WebGpuBackendPreference::WebGpuOnly.to_backends(),
                wgpu::Backends::PRIMARY
            );
        }

        let clip = webgpu_clip_matrix();
        let near = clip * Vec4::new(0.0, 1.0, -1.0, 1.0);
        let far = clip * Vec4::new(0.0, -1.0, 1.0, 1.0);
        assert!((near.y - 1.0).abs() < 1e-6);
        assert!((far.y + 1.0).abs() < 1e-6);
        assert!(near.z.abs() < 1e-6);
        assert!((far.z - 1.0).abs() < 1e-6);

        let frame = build_frame_uniforms(
            Mat4::IDENTITY.to_cols_array_2d(),
            Mat4::IDENTITY.to_cols_array_2d(),
            Mat4::IDENTITY.to_cols_array_2d(),
            Vec3::new(30.0, 60.0, 20.0),
            640,
            480,
            true,
            true,
            false,
            0,
            true,
        );
        assert!((frame.viewport[0] - 640.0).abs() < 1e-6);
        assert!((frame.viewport[1] - 480.0).abs() < 1e-6);
        assert!((frame.dir_light_params[0] - 1.0).abs() < 1e-6);
        assert!((frame.light_params[2] - 1.0).abs() < 1e-6);

        let rect = WebGpuLightRecord {
            kind: WebGpuLightKind::Rect,
            half_width: 2.5,
            half_height: 1.25,
            ..Default::default()
        }
        .to_uniforms();
        assert!((rect.direction[3] - 2.0).abs() < 1e-6);

        let tube = WebGpuLightRecord {
            kind: WebGpuLightKind::Tube,
            half_length: 3.0,
            radius: 0.5,
            ..Default::default()
        }
        .to_uniforms();
        assert!((tube.direction[3] - 3.0).abs() < 1e-6);

        let decal = WebGpuDecalRecord::default().to_uniforms();
        assert!(decal.bounds[3] > 0.0);

        assert!((WebGpuTonemapMode::None.as_shader_id() - 0.0).abs() < 1e-6);
        assert!((WebGpuTonemapMode::Aces.as_shader_id() - 1.0).abs() < 1e-6);
        assert!((WebGpuTonemapMode::Agx.as_shader_id() - 2.0).abs() < 1e-6);
        assert!((WebGpuTonemapMode::Reinhard.as_shader_id() - 3.0).abs() < 1e-6);
    }

    #[test]
    fn gi_rt_bounce_unsupported_contract_constant() {
        assert!(!RT_BOUNCE_UNSUPPORTED_MSG.is_empty());
        assert!(RT_BOUNCE_UNSUPPORTED_MSG.contains("unsupported"));
        assert!(RT_BOUNCE_UNSUPPORTED_MSG.contains("SH L2"));
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn headless_webgpu_render_rgba_and_backend_contracts() {
        use std::cell::RefCell;

        use quick3d::camera::Camera;
        use quick3d::common::{Material, Mesh, Vertex8f32};
        use quick3d::scene::Scene;
        use quick3d::scenegraph::{CullBvh, SceneGraph};
        use quick3d::webgpu::WebGpuBackend;

        let fallback_cfg = WebGpuConfig {
            force_fallback_adapter: true,
            ..Default::default()
        };
        let backend_res = pollster::block_on(WebGpuBackend::new_headless(64, 64, fallback_cfg))
            .or_else(|_| {
                pollster::block_on(WebGpuBackend::new_headless(64, 64, WebGpuConfig::default()))
            });

        let Ok(mut backend) = backend_res else {
            eprintln!("skipping headless_webgpu_render_rgba_and_backend_contracts: no wgpu adapter available");
            return;
        };

        let info = backend.adapter_info();
        eprintln!(
            "headless WebGPU adapter: name='{}' backend={:?} type={:?} label='{}' downlevel={}",
            info.name,
            info.backend,
            info.device_type,
            backend.backend_label(),
            backend.is_downlevel()
        );

        let caps = backend.backend_capabilities();
        assert!(!caps.ray_tracing_supported);
        assert!(matches!(caps.max_sample_count, 1 | 2 | 4));
        assert_eq!(caps.is_downlevel(), backend.is_downlevel());
        assert!(backend.active_feature_report().contains(backend.backend_label()));
        assert!(backend.hdr_target_enabled());

        // RT bounce GI must explicitly report unsupported on core WebGPU.
        assert!(!backend.is_gi_rt_bounce_supported());
        assert!(!backend.gi_rt_bounce_report().is_empty());
        assert_eq!(backend.gi_rt_bounce_report(), RT_BOUNCE_UNSUPPORTED_MSG);

        // MSAA clamping contract.
        backend.set_msaa_samples(8);
        assert_eq!(backend.msaa_samples(), caps.clamp_msaa_samples(8));
        backend.set_msaa_samples(1);
        assert_eq!(backend.msaa_samples(), 1);

        // Build a minimal scene and perform an offscreen RGBA render.
        let tri = Mesh {
            name: "parity_tri".to_string(),
            vertices: vec![
                Vertex8f32::from_f64(-0.6, -0.5, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0),
                Vertex8f32::from_f64(0.6, -0.5, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0),
                Vertex8f32::from_f64(0.0, 0.6, 0.0, 0.0, 0.0, 1.0, 0.5, 1.0),
            ],
            indices: vec![0, 1, 2],
            lods: Vec::new(),
            material_index: 0,
            radius: 1.0,
            center: [0.0, 0.0, 0.0],
            matrix: RefCell::new(Mat4::IDENTITY),
        };
        let scene = Scene {
            materials: vec![Material::new("parity_mat", [0.8, 0.4, 0.2], "")],
            meshes: vec![tri],
            images: Vec::new(),
        };
        let mut graph = SceneGraph::from_scene(&scene);
        let mut bvh = CullBvh::build(&graph, 8);
        let cam = Camera::look_at(64.0, 64.0, Vec3::new(0.0, 0.0, 2.5), Vec3::ZERO);

        let (rgba, stats) = backend
            .render_scene_to_rgba(64, 64, &cam, &scene, &mut graph, &mut bvh)
            .expect("render_scene_to_rgba must succeed on available adapter");

        assert_eq!(rgba.len(), 64 * 64 * 4);
        assert_eq!(stats.msaa_samples, 1);
        let non_zero_alpha = rgba.chunks_exact(4).any(|px| px[3] > 0);
        let non_zero_rgb = rgba.chunks_exact(4).any(|px| px[0] > 0 || px[1] > 0 || px[2] > 0);
        assert!(non_zero_alpha, "offscreen RGBA buffer had all-zero alpha");
        assert!(non_zero_rgb, "offscreen RGBA buffer was completely black");

        // Exercise synthetic hook entrypoints cleanly. Note: WebGpuBackend's
        // `is_device_lost`, `take_last_error`, `set_device_lost_callback`, and
        // `set_uncaptured_error_callback` are currently on `pub(crate) trait RendererBackend`,
        // so callback assertion is covered at the Renderer surface below.
        backend.notify_uncaptured_error("parity smoke uncaptured error");
        backend.notify_device_lost("parity smoke simulated loss");
    }

    #[cfg(all(feature = "native-gpu", not(target_arch = "wasm32")))]
    #[test]
    fn headless_renderer_webgpu_device_loss_hook_registration() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};

        use quick3d::renderer::Renderer;
        use quick3d::scene::Scene;

        let empty_scene = Scene {
            materials: Vec::new(),
            meshes: Vec::new(),
            images: Vec::new(),
        };
        let Ok(renderer) = pollster::block_on(Renderer::new_webgpu_headless(64, 64, empty_scene))
        else {
            eprintln!("skipping headless_renderer_webgpu_device_loss_hook_registration: no wgpu adapter available");
            return;
        };

        assert_eq!(renderer.backend_name(), "webgpu");
        assert!(!renderer.is_device_lost());
        assert!(!renderer.capabilities().ray_tracing_supported);

        let lost_called = Arc::new(AtomicBool::new(false));
        let err_called = Arc::new(AtomicBool::new(false));
        let lost_flag = Arc::clone(&lost_called);
        let err_flag = Arc::clone(&err_called);
        renderer.set_device_lost_callback(Box::new(move |_msg| {
            lost_flag.store(true, Ordering::SeqCst);
        }));
        renderer.set_uncaptured_error_callback(Box::new(move |_msg| {
            err_flag.store(true, Ordering::SeqCst);
        }));
        // Callbacks start untriggered on a healthy headless device.
        assert!(!lost_called.load(Ordering::SeqCst));
        assert!(!err_called.load(Ordering::SeqCst));
    }
}
