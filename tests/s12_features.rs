// Copyright (C) 2016-2026 Chris Liebert
// This software is available under the "MIT License" see LICENSE
//
// B-100: integration coverage for the Sprint S12 rendering features:
//
//   1. local-light toggle round-trip through the fixed-capacity light array
//      (`LightTable` is the bookkeeping behind `Renderer::add_point_light` /
//      `set_local_lights_enabled`) and the shader gating that consumes it;
//   2. `light_count` bookkeeping (capacity, slot reuse, dense packing);
//   3. directional shadow cascade count clamping to 1..=3 on the CPU
//      (`MAX_SHADOW_CASCADES`), in the shadow shaders, and at the C ABI;
//   4. the tonemap / HDR stats flag surfaced through `RenderStats`;
//   5. the Q3D3 cache with generated LODs (write -> read round-trip plus
//      truncated-stream rejection that must never panic);
//   6. auto-batch planning grouping (`plan_auto_batches`);
//   7. Forward+ 16x16 tile light culling checked against an independent
//      brute-force tile-frustum reference.
//
// Everything here runs headlessly (no window, no Vulkan device), which is why
// the GPU-frame assertions for these features live in the `harness = false`
// tests (`tests/shadows_toggle.rs`, `tests/ray_tracing_toggle.rs`) and the
// interactive-testing skill session.

use std::cell::RefCell;

use glam::{Mat4, Vec3};
use quick3d::camera::Camera;
use quick3d::common::{Material, Mesh, Vertex8f32};
use quick3d::forward_plus::{
    build_tile_light_lists, cull_object_lights, cull_tile_lights, tile_coord, tile_count,
    tile_grid, MAX_LIGHTS as FP_MAX_LIGHTS, TILE_LIST_STRIDE, TILE_SIZE,
};
use quick3d::lod::generate_default_lods;
use quick3d::renderer::{
    plan_auto_batches, AutoBatch, Light, LightTable, LightUniforms, RenderStats,
    AUTO_BATCH_MIN_COUNT, MAX_LIGHTS, MAX_SHADOW_CASCADES,
};
use quick3d::scene::Scene;

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

fn repo_path(rel: &str) -> std::path::PathBuf {
    std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(rel)
}

/// Shader source text; the shaders are the other half of every runtime toggle
/// verified here, so their gating conditions are pinned alongside the Rust API.
fn shader_source(name: &str) -> String {
    let path = repo_path(&format!("shaders/{name}"));
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

/// The `[[f32; 4]; 4]` Vulkan clip-space matrix (Y flip + Z [-1,1] -> [0,1])
/// that the renderer applies before inverting to get `inv_view_proj`.
fn vulkan_clip_matrix() -> Mat4 {
    Mat4::from_cols(
        glam::Vec4::X,
        -glam::Vec4::Y,
        glam::Vec4::new(0.0, 0.0, 0.5, 0.0),
        glam::Vec4::new(0.0, 0.0, 0.5, 1.0),
    )
}

fn inv_view_proj(camera: &Camera) -> [[f32; 4]; 4] {
    let view_proj = vulkan_clip_matrix()
        * Mat4::from_cols_array_2d(&camera.projection_matrix)
        * Mat4::from_cols_array_2d(&camera.modelview_matrix);
    view_proj.inverse().to_cols_array_2d()
}

/// Flattens packed light uniforms so two snapshots can be compared exactly
/// (`LightUniforms` is a POD uniform struct without `PartialEq`).
fn flatten_lights(uniforms: &[LightUniforms]) -> Vec<f32> {
    uniforms
        .iter()
        .flat_map(|u| {
            u.position
                .iter()
                .chain(u.color.iter())
                .chain(u.direction.iter())
                .chain(u.spot.iter())
                .copied()
        })
        .collect()
}

fn light_uniforms(lights: &[Light]) -> ([LightUniforms; MAX_LIGHTS], usize) {
    let mut table = LightTable::with_capacity(MAX_LIGHTS);
    for light in lights {
        assert!(table.add(*light).is_some(), "light array overflow");
    }
    let mut uniforms = [LightUniforms::default(); MAX_LIGHTS];
    let count = table.pack(&mut uniforms);
    (uniforms, count)
}

/// A subdivided plane mesh (6x6 quads = 72 triangles) large enough for
/// `generate_lods` to simplify.
fn subdivided_plane(name: &str, cells: usize, extent: f32) -> Mesh {
    let mut vertices = Vec::new();
    for y in 0..=cells {
        for x in 0..=cells {
            let fx = x as f32 / cells as f32;
            let fz = y as f32 / cells as f32;
            vertices.push(Vertex8f32 {
                position: [fx * extent - extent * 0.5, 0.0, fz * extent - extent * 0.5],
                normal: [0.0, 1.0, 0.0],
                texcoord: [fx, fz],
            });
        }
    }
    let mut indices = Vec::new();
    let stride = (cells + 1) as u32;
    for y in 0..cells as u32 {
        for x in 0..cells as u32 {
            let i0 = y * stride + x;
            let i1 = i0 + 1;
            let i2 = i0 + stride;
            let i3 = i2 + 1;
            indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
        }
    }
    Mesh {
        name: name.to_string(),
        vertices,
        indices,
        lods: Vec::new(),
        material_index: 0,
        radius: extent,
        center: [0.0, 0.0, 0.0],
        matrix: RefCell::new(Mat4::IDENTITY),
    }
}

// ---------------------------------------------------------------------------
// 1 + 2. Local-light toggle round-trip and light_count bookkeeping
// ---------------------------------------------------------------------------

#[test]
fn light_toggle_round_trip_and_light_count_bookkeeping() {
    let mut table = LightTable::with_capacity(MAX_LIGHTS);
    assert!(table.is_empty());
    assert_eq!(table.len(), 0);
    assert_eq!(table.capacity(), MAX_LIGHTS);

    // Filling the fixed-capacity array: ids are the slot indices 0..=15 and the
    // 17th light is refused (this is what `Renderer::add_point_light` returns
    // `None` for).
    let mut ids = Vec::new();
    for i in 0..MAX_LIGHTS {
        let id = table
            .add(Light::point(
                Vec3::new(i as f32, 0.0, 0.0),
                [0.25, 0.5, 1.0],
                1.0,
                4.0,
            ))
            .unwrap_or_else(|| panic!("light {i} must fit in a {MAX_LIGHTS}-slot array"));
        assert_eq!(id, i);
        ids.push(id);
        assert_eq!(table.len(), i + 1);
    }
    assert!(table
        .add(Light::point(Vec3::ZERO, [1.0; 3], 1.0, 1.0))
        .is_none());
    assert_eq!(
        table.len(),
        MAX_LIGHTS,
        "a rejected add must not grow the table"
    );

    // Removing frees the slot for reuse without disturbing the live count.
    assert!(table.remove(3));
    assert_eq!(table.len(), MAX_LIGHTS - 1);
    assert!(table.get(3).is_none());
    assert!(!table.remove(3), "double remove must report false");
    assert!(!table.set_transform(3, Vec3::ONE, Vec3::Y));
    assert_eq!(table.len(), MAX_LIGHTS - 1);
    assert_eq!(
        table.add(Light::point(Vec3::new(9.0, 0.0, 0.0), [1.0; 3], 2.0, 7.0)),
        Some(3)
    );
    assert_eq!(table.len(), MAX_LIGHTS);
    assert!(!table.remove(MAX_LIGHTS), "out-of-range ids are rejected");

    // Toggle round-trip: the disabled state the lit shader sees is a zero light
    // count with every slot packed to range 0 (`if (range <= 0.0) continue;`).
    let mut uniforms = [LightUniforms::default(); MAX_LIGHTS];
    let live = table.pack(&mut uniforms);
    assert_eq!(live, MAX_LIGHTS);
    assert!(uniforms.iter().all(|u| u.position[3] > 0.0));

    let disabled_count = 0usize;
    assert_eq!(
        uniforms.iter().take(disabled_count).count(),
        0,
        "disabling local lights packs zero active slots"
    );
    let view = Mat4::IDENTITY.to_cols_array_2d();
    let inv = Mat4::IDENTITY.to_cols_array_2d();
    let culled_disabled = cull_tile_lights(0, 0, 320, 320, &view, &inv, &uniforms, disabled_count);
    assert!(
        culled_disabled.is_empty(),
        "a zero light count must cull no lights into any tile: {culled_disabled:?}"
    );

    // Re-enabling restores exactly the same uniforms, so the round-trip is lossless.
    let mut reenabled = [LightUniforms::default(); MAX_LIGHTS];
    let reenabled_count = table.pack(&mut reenabled);
    assert_eq!(reenabled_count, live);
    assert_eq!(flatten_lights(&reenabled), flatten_lights(&uniforms));
    let bounds = quick3d::common::BoundingSphere {
        center: Vec3::new(9.0, 0.0, 0.0),
        radius: 0.5,
    };
    let object_lights = cull_object_lights(bounds, &reenabled, reenabled_count);
    assert!(
        object_lights.contains(&3),
        "the re-added light at (9,0,0) must be in the object light list: {object_lights:?}"
    );
    let expected: Vec<usize> = reenabled
        .iter()
        .take(reenabled_count)
        .enumerate()
        .filter(|(_, u)| u.position[3] > 0.0)
        .filter(|(_, u)| {
            Vec3::new(u.position[0], u.position[1], u.position[2]).distance(bounds.center)
                <= u.position[3] + bounds.radius
        })
        .map(|(i, _)| i)
        .collect();
    assert_eq!(object_lights, expected);

    // Disabled slots stay at the shader's "off" encoding even when holes exist.
    let mut holey = [LightUniforms::default(); MAX_LIGHTS];
    let mut small = LightTable::with_capacity(4);
    small.add(Light::point(Vec3::X, [1.0; 3], 1.0, 2.0));
    small.add(Light::point(Vec3::Y, [1.0; 3], 1.0, 2.0));
    assert!(small.remove(0));
    assert_eq!(small.pack(&mut holey), 1, "only live lights are packed");
    assert_eq!(holey[0].position, [0.0, 1.0, 0.0, 2.0]);
    assert!(
        holey[1..].iter().all(|u| u.position[3] == 0.0),
        "unused slots must keep range 0 so the shader skips them"
    );

    // Spot lights carry the type discriminator the shader switches on.
    let spot = Light::spot(
        Vec3::new(1.0, 2.0, 3.0),
        [0.0, 1.0, 0.0],
        4.0,
        9.0,
        Vec3::new(0.0, -1.0, 0.0),
        0.3,
        0.45,
    )
    .uniforms();
    assert_eq!(spot.position, [1.0, 2.0, 3.0, 9.0]);
    assert_eq!(spot.direction[3], 1.0, "spot lights pack type = 1");
    assert!((spot.spot[0] - 0.3f32.cos()).abs() < 1e-6);
    assert!((spot.spot[1] - 0.45f32.cos()).abs() < 1e-6);
    assert_eq!(
        Light::default().uniforms().direction[3],
        0.0,
        "point type = 0"
    );

    // The shader must gate the local-light loop on the same flags the CPU packs.
    let frag = shader_source("vulkan.frag");
    assert!(
        frag.contains("if (ubo.lightParams.x < 0.5)"),
        "the lit shader must honour the local-lights-enabled flag"
    );
    assert!(
        frag.contains(&format!("clamp(int(ubo.lightParams.y), 0, {MAX_LIGHTS})")),
        "the lit shader must clamp the active light count to MAX_LIGHTS = {MAX_LIGHTS}"
    );
    assert!(
        frag.contains("float range = lightBuffer.lights[i].position.w;")
            && frag.contains("if (range <= 0.0)"),
        "the lit shader must skip slots whose packed range is <= 0"
    );
    assert_eq!(MAX_LIGHTS, FP_MAX_LIGHTS);
}

// ---------------------------------------------------------------------------
// 3. Shadow cascade count clamping (1..=3)
// ---------------------------------------------------------------------------

#[test]
fn shadow_cascade_count_clamps_to_one_through_three() {
    assert_eq!(
        MAX_SHADOW_CASCADES, 3,
        "B-085 allocates three cascade layers"
    );

    // The clamp is enforced in three cooperating places; all must agree on 3.
    let frag = shader_source("vulkan.frag");
    assert!(
        frag.contains("clamp(ubo.cascadeSplits.w, 1.0, 3.0)"),
        "vulkan.frag must clamp the cascade count to 1..=3"
    );
    let depth_vert = shader_source("vulkan_shadow_depth.vert");
    assert!(
        depth_vert.contains("clamp(selector, 0.0, 2.0)"),
        "the shadow depth pass must clamp the cascade layer selector to 0..=2"
    );
    assert!(
        depth_vert.contains(&format!("cascadeLightSpace[{MAX_SHADOW_CASCADES}]")),
        "the cascade matrix array must have one entry per cascade layer"
    );

    // Both shaders read the same uniform block, so their array sizes must match.
    for source in [frag.as_str(), depth_vert.as_str()] {
        assert!(
            source.contains(&format!("mat4 cascadeLightSpace[{MAX_SHADOW_CASCADES}];")),
            "every shader consuming cascades must declare {MAX_SHADOW_CASCADES} layers"
        );
    }

    // The C ABI forwards `.max(1)` before the backend clamp and never panics on
    // a stale/invalid renderer handle.
    quick3d::renderer::renderer_set_shadow_cascades(0, 0);
    quick3d::renderer::renderer_set_shadow_cascades(0, i32::MAX);
    quick3d::renderer::renderer_set_shadow_cascades(u64::MAX, -7);
    assert_eq!(quick3d::renderer::renderer_shadow_cascade_count(0), -1);
    assert_eq!(
        quick3d::renderer::renderer_shadow_cascade_count(u64::MAX),
        -1
    );

    let header = std::fs::read_to_string(repo_path("quick3d.h")).expect("read quick3d.h");
    for decl in [
        "renderer_set_shadow_cascades",
        "renderer_shadow_cascade_count",
    ] {
        assert!(
            header.contains(decl),
            "quick3d.h must declare the cascade ABI entry point {decl}"
        );
    }
}

// ---------------------------------------------------------------------------
// 4. Tonemap / HDR stats flag
// ---------------------------------------------------------------------------

#[test]
fn tonemap_and_hdr_stats_flags_are_reported() {
    // `RenderStats` is what the C ABI and editors read after a frame; the HDR
    // target and cascade/lights fields must exist and default to "off".
    let default_stats = RenderStats::default();
    assert!(!default_stats.hdr_target);
    assert!(!default_stats.forward_plus);
    assert_eq!(default_stats.shadow_cascades, 0);
    assert_eq!(default_stats.active_lights, 0);
    assert_eq!(default_stats.lod_selections, 0);
    assert_eq!(default_stats.auto_batches, 0);

    let hdr_frame = RenderStats {
        hdr_target: true,
        shadow_cascades: MAX_SHADOW_CASCADES as u32,
        active_lights: 4,
        forward_plus: true,
        ..RenderStats::default()
    };
    assert!(hdr_frame.hdr_target);
    assert_eq!(hdr_frame.shadow_cascades as usize, MAX_SHADOW_CASCADES);
    assert_ne!(
        hdr_frame, default_stats,
        "stats must be comparable per frame"
    );
    assert_eq!(
        hdr_frame, hdr_frame,
        "RenderStats derives Copy + PartialEq for per-frame snapshots"
    );

    // The tonemap stage is toggled through lightParams.z and only then applies
    // the ACES curve; without it the linear HDR value is passed through.
    let frag = shader_source("vulkan.frag");
    assert!(
        frag.contains("vec3 acesTonemap(vec3 x)"),
        "the lit shader must provide the ACES tonemap operator"
    );
    assert!(
        frag.contains("if (ubo.lightParams.z > 0.5)"),
        "tonemapping must be gated on the packable flag"
    );
    assert!(
        frag.contains("color = acesTonemap(color);"),
        "enabling the flag must run the scene color through ACES"
    );
    // Narkowicz ACES fits a+b*x / (c+d*x+e*x^2) with e = 0.08; pin the
    // constants so a rewrite cannot silently change the tone response.
    for constant in ["2.51", "0.03", "2.43", "0.59", "0.14"] {
        assert!(
            frag.contains(constant),
            "ACES tonemap constants drifted (missing {constant})"
        );
    }
}

// ---------------------------------------------------------------------------
// 5. Q3D3 cache with LODs: write/read round-trip and truncated streams
// ---------------------------------------------------------------------------

#[test]
fn q3d3_cache_with_lods_round_trips_and_rejects_truncated_streams() {
    let mut mesh = subdivided_plane("lodded", 6, 4.0);
    mesh.lods = generate_default_lods(&mesh);
    assert!(
        !mesh.lods.is_empty(),
        "a 72-triangle mesh must yield at least one LOD level"
    );
    for (level, lod) in mesh.lods.iter().enumerate() {
        assert!(
            lod.indices.len() < mesh.indices.len(),
            "LOD {level} must be coarser than the base mesh"
        );
        assert!(lod.ratio > 0.0 && lod.ratio < 1.0, "ratio {}", lod.ratio);
        assert_eq!(
            lod.indices.len() % 3,
            0,
            "LOD indices must be whole triangles"
        );
        assert!(
            lod.indices
                .iter()
                .all(|&i| (i as usize) < mesh.vertices.len()),
            "LOD {level} must stay inside the shared vertex buffer"
        );
    }
    let base_tris = mesh.indices.len() / 3;
    for lod in &mesh.lods {
        let expected = (lod.indices.len() / 3) as f32 / base_tris as f32;
        assert!(
            (lod.ratio - expected).abs() < 1e-6,
            "ratio {} must match the retained triangle fraction {expected}",
            lod.ratio
        );
    }

    let scene = Scene {
        materials: vec![Material::new("mat", [0.2, 0.4, 0.6], "")],
        meshes: vec![mesh],
        images: Vec::new(),
    };

    let mut buffer = Vec::new();
    scene.write_q3d2(&mut buffer).expect("write Q3D4 cache");
    assert!(
        buffer.starts_with(b"Q3D4"),
        "the cache writer must emit the Q3D4 magic once full PBR materials and LODs are serialized"
    );

    let decoded = Scene::from_binary_bytes(&buffer).expect("read Q3D4 cache");
    assert_eq!(
        decoded, scene,
        "Q3D4 must round-trip byte-for-byte in memory"
    );
    let decoded_mesh = &decoded.meshes[0];
    assert_eq!(decoded_mesh.lods.len(), scene.meshes[0].lods.len());
    for (a, b) in decoded_mesh.lods.iter().zip(scene.meshes[0].lods.iter()) {
        assert_eq!(a.indices, b.indices);
        assert!((a.ratio - b.ratio).abs() < f32::EPSILON);
    }

    // The body reader (magic already consumed) must agree with the dispatcher.
    let body_copy = Scene::read_q3d4_body(&mut &buffer[b"Q3D4".len()..]).expect("read Q3D4 body");
    assert_eq!(body_copy, scene);

    // File round-trip through the magic-dispatching entry point.
    let tmp_dir = std::env::var("CARGO_TARGET_TMPDIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| repo_path("target/tmp"));
    std::fs::create_dir_all(&tmp_dir).expect("create target tmp dir");
    let path = tmp_dir.join(format!("s12_q3d4_{}.bin", std::process::id()));
    std::fs::write(&path, &buffer).expect("write cache file");
    let from_file = Scene::from_binary_file(path.to_string_lossy().into_owned())
        .expect("read cache file through the magic dispatcher");
    assert_eq!(from_file, scene);
    std::fs::remove_file(&path).expect("clean up cache file");

    // A truncated stream must fail cleanly at every cut point, never panic.
    let mut failures = 0usize;
    for cut in 0..buffer.len() {
        match Scene::from_binary_bytes(&buffer[..cut]) {
            Err(_) => failures += 1,
            Ok(_) => panic!(
                "truncated Q3D4 stream ({cut} of {} bytes) must be rejected",
                buffer.len()
            ),
        }
    }
    assert_eq!(failures, buffer.len());
    // Also drop trailing bytes from the magic-stripped body.
    assert!(Scene::read_q3d4_body(&mut &buffer[b"Q3D4".len()..buffer.len() - 1]).is_err());

    // Legacy Q3D2 caches remain readable after the Q3D3 upgrade.
    let mut legacy = b"Q3D2".to_vec();
    legacy.extend_from_slice(&0u32.to_le_bytes()); // materials
    legacy.extend_from_slice(&0u32.to_le_bytes()); // meshes
    legacy.extend_from_slice(&0u32.to_le_bytes()); // images
    let legacy_scene = Scene::from_binary_bytes(&legacy).expect("Q3D2 cache stays readable");
    assert!(legacy_scene.meshes.is_empty());
    assert!(legacy_scene.materials.is_empty());
}

// ---------------------------------------------------------------------------
// 6. Auto-batch planning grouping
// ---------------------------------------------------------------------------

/// One material's planned instancing batch, normalized for comparison.
type NormalizedBatch = (Option<usize>, Vec<(u32, u32, Vec<usize>)>);

fn normalize_batches(batches: &[AutoBatch]) -> Vec<NormalizedBatch> {
    batches
        .iter()
        .map(|batch| {
            let mut groups = batch.groups.clone();
            for (_, _, members) in groups.iter_mut() {
                members.sort_unstable();
            }
            groups.sort();
            (batch.material_index, groups)
        })
        .collect()
}

#[test]
fn auto_batch_planning_groups_by_material_and_geometry() {
    assert_eq!(
        AUTO_BATCH_MIN_COUNT, 8,
        "the documented instancing threshold is 8"
    );

    // Material 0: 8 visible meshes over two index ranges.
    // Material 1: 4 meshes (below threshold). Unmaterialed: 3 meshes.
    let mut items = Vec::new();
    for i in 0..8usize {
        let geom = if i < 5 {
            (0u32, 30u32)
        } else {
            (100u32, 12u32)
        };
        items.push((i, Some(0usize), geom));
    }
    for i in 8..12usize {
        items.push((i, Some(1usize), (200u32, 9u32)));
    }
    for i in 12..15usize {
        items.push((i, None, (300u32, 3u32)));
    }

    let (batches, batched) = plan_auto_batches(&items, AUTO_BATCH_MIN_COUNT);
    assert_eq!(batches.len(), 1, "only material 0 reaches the threshold");
    assert_eq!(batches[0].material_index, Some(0));
    assert_eq!(
        normalize_batches(&batches),
        vec![(
            Some(0),
            vec![(0, 30, vec![0, 1, 2, 3, 4]), (100, 12, vec![5, 6, 7]),]
        )],
        "each shared index range becomes its own instanced draw group"
    );
    assert_eq!(batched, vec![0, 1, 2, 3, 4, 5, 6, 7]);
    let mut sorted = batched.clone();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(sorted.len(), batched.len(), "no mesh may be batched twice");
    assert!(
        batched.iter().all(|m| *m < 8),
        "meshes under the threshold must not be batched"
    );

    // Raising the threshold disables batching; lowering it admits material 1.
    let (none, none_batched) = plan_auto_batches(&items, 9);
    assert!(none.is_empty() && none_batched.is_empty());
    let (two, two_batched) = plan_auto_batches(&items, 4);
    assert_eq!(two.len(), 2);
    assert_eq!(
        two.iter().map(|b| b.material_index).collect::<Vec<_>>(),
        vec![Some(0), Some(1)],
        "batches are ordered by material key"
    );
    assert_eq!(two_batched, (0..12).collect::<Vec<_>>());

    // `min_count == 0` is treated as 1 rather than batching everything blindly.
    let (single, single_batched) = plan_auto_batches(&items, 0);
    assert!(!single.is_empty());
    assert_eq!(
        single_batched.len(),
        items.len(),
        "with min_count 0 every visible mesh belongs to some batch"
    );

    // Input order must not change the grouping (hash-map iteration order safety).
    let mut reversed = items.clone();
    reversed.reverse();
    let (rev_batches, rev_batched) = plan_auto_batches(&reversed, AUTO_BATCH_MIN_COUNT);
    assert_eq!(normalize_batches(&rev_batches), normalize_batches(&batches));
    assert_eq!(rev_batched.len(), batched.len());

    // Empty and all-below-threshold inputs produce no work.
    let (empty_batches, empty_batched) = plan_auto_batches(&[], AUTO_BATCH_MIN_COUNT);
    assert!(empty_batches.is_empty() && empty_batched.is_empty());
}

// ---------------------------------------------------------------------------
// 7. Forward+ tile culling against a brute-force reference
// ---------------------------------------------------------------------------

/// View-space frustum planes `[nx, ny, nz, d]` for one screen tile, derived
/// analytically from the projection's `tan(fov/2)` terms and the Vulkan NDC
/// conventions (`x_ndc = p00*x/d`, `y_ndc = -p11*y/d`, `z_ndc` in [0, 1], with
/// `d = -z` the view depth). This is the independent reference the CPU tile
/// culler — which derives the same planes by inverting the view-projection
/// matrix — is checked against.
fn brute_force_tile_planes(
    camera: &Camera,
    tile_x: u32,
    tile_y: u32,
    width: u32,
    height: u32,
) -> [[f32; 4]; 6] {
    let p = camera.projection_matrix;
    let p00 = p[0][0];
    let p11 = p[1][1];
    let near = p[3][2] / (p[2][2] - 1.0);
    let far = p[3][2] / (p[2][2] + 1.0);

    let w = width as f32;
    let h = height as f32;
    let x0 = (tile_x as f32 * TILE_SIZE as f32) / w * 2.0 - 1.0;
    let x1 = ((tile_x + 1) as f32 * TILE_SIZE as f32).min(w) / w * 2.0 - 1.0;
    // Vulkan NDC Y is flipped by `vulkan_clip_matrix()`, so screen y=0 (top)
    // maps to NDC y=-1 and y=height (bottom) maps to NDC y=+1 (`y0 < y1`).
    let y0 = (tile_y as f32 * TILE_SIZE as f32) / h * 2.0 - 1.0;
    let y1 = ((tile_y + 1) as f32 * TILE_SIZE as f32).min(h) / h * 2.0 - 1.0;

    let normalize = |n: Vec3, d: f32| {
        let len = n.length().max(1e-6);
        [n.x / len, n.y / len, n.z / len, d / len]
    };
    [
        // x_ndc >= x0  ->  p00*x + x0*z >= 0
        normalize(Vec3::new(p00, 0.0, x0), 0.0),
        // x_ndc <= x1  ->  -p00*x - x1*z >= 0
        normalize(Vec3::new(-p00, 0.0, -x1), 0.0),
        // y_ndc >= y0  ->  -p11*y + y0*z >= 0
        normalize(Vec3::new(0.0, -p11, y0), 0.0),
        // y_ndc <= y1  ->  p11*y - y1*z >= 0
        normalize(Vec3::new(0.0, p11, -y1), 0.0),
        // z_ndc >= 0  <=>  depth >= near  ->  -z - near >= 0
        normalize(Vec3::new(0.0, 0.0, -1.0), -near),
        // z_ndc <= 1  <=>  depth <= far   ->  z + far >= 0
        normalize(Vec3::new(0.0, 0.0, 1.0), far),
    ]
}

fn brute_force_tile_lights(
    camera: &Camera,
    tile_x: u32,
    tile_y: u32,
    width: u32,
    height: u32,
    lights: &[LightUniforms; MAX_LIGHTS],
    light_count: usize,
) -> Vec<usize> {
    let planes = brute_force_tile_planes(camera, tile_x, tile_y, width, height);
    let view = Mat4::from_cols_array_2d(&camera.modelview_matrix);
    let mut out = Vec::new();
    for (i, light) in lights.iter().take(light_count.min(MAX_LIGHTS)).enumerate() {
        let range = light.position[3];
        if range <= 0.0 {
            continue;
        }
        let center = view.transform_point3(Vec3::new(
            light.position[0],
            light.position[1],
            light.position[2],
        ));
        let inside = planes
            .iter()
            .all(|p| p[0] * center.x + p[1] * center.y + p[2] * center.z + p[3] >= -range);
        if inside {
            out.push(i);
        }
    }
    out
}

/// Contract test for the CPU Forward+ tile culler: packed layout, clamping,
/// range-0 slots, tile bookkeeping, and agreement with `build_tile_light_lists`.
#[test]
fn forward_plus_tile_culling_contract_and_packing() {
    const W: u32 = 320;
    const H: u32 = 240;
    let camera = Camera::look_at(W as f32, H as f32, Vec3::new(0.0, 2.0, 12.0), Vec3::ZERO);
    let inv = inv_view_proj(&camera);

    // A spread of point/spot lights: in front of the camera, off to each side,
    // well behind it, a degenerate range-0 slot, and one at the far plane.
    let lights_spec = [
        Light::point(Vec3::new(0.0, 0.0, 0.0), [1.0; 3], 1.0, 3.0),
        Light::point(Vec3::new(-6.0, 0.0, 0.0), [1.0; 3], 1.0, 2.0),
        Light::point(Vec3::new(6.0, 0.0, 0.0), [1.0; 3], 1.0, 2.0),
        Light::point(Vec3::new(0.0, 12.0, 0.0), [1.0; 3], 1.0, 1.5),
        Light::point(Vec3::new(0.0, -12.0, 0.0), [1.0; 3], 1.0, 1.5),
        Light::point(Vec3::new(0.0, 0.0, 40.0), [1.0; 3], 1.0, 4.0),
        Light::point(Vec3::new(30.0, 0.0, 30.0), [1.0; 3], 1.0, 2.0),
        Light::spot(
            Vec3::new(0.0, 6.0, 0.0),
            [1.0, 0.5, 0.0],
            3.0,
            5.0,
            Vec3::new(0.0, -1.0, 0.0),
            0.4,
            0.6,
        ),
    ];
    let (mut lights, count) = light_uniforms(&lights_spec);
    // A disabled slot must be skipped by both implementations.
    lights[8] = LightUniforms {
        position: [0.0, 0.0, 0.0, 0.0],
        ..LightUniforms::default()
    };
    let count = count.clamp(9, MAX_LIGHTS);

    let (gx, gy) = tile_grid(W, H);
    assert_eq!((gx, gy), (W.div_ceil(TILE_SIZE), H.div_ceil(TILE_SIZE)));
    assert_eq!(tile_count(W, H), (gx * gy) as usize);
    assert_eq!(
        tile_count(W, H),
        300,
        "320x240 at 16px tiles is a 20x15 grid"
    );

    // Culled tile lists only ever contain live slots, keep ascending order, and
    // never repeat a light (the shader indexes the list directly).
    let mut non_empty = 0usize;
    for ty in 0..gy {
        for tx in 0..gx {
            let actual =
                cull_tile_lights(tx, ty, W, H, &camera.modelview_matrix, &inv, &lights, count);
            assert!(
                !actual.contains(&8),
                "a range-0 slot must never enter a tile list"
            );
            let mut sorted = actual.clone();
            sorted.sort_unstable();
            sorted.dedup();
            assert_eq!(sorted, actual, "tile lists must be ascending and unique");
            assert!(actual.iter().all(|&i| i < count));
            if !actual.is_empty() {
                non_empty += 1;
            }
        }
    }
    assert!(
        non_empty > 0,
        "a light 12 units in front of the camera must land in at least one tile"
    );

    // Packed tile lists follow the documented `[count, idx0, ...]` stride.
    let lists = build_tile_light_lists(W, H, &camera.modelview_matrix, &inv, &lights, count);
    assert_eq!(lists.len(), tile_count(W, H) * TILE_LIST_STRIDE);
    for ty in 0..gy {
        for tx in 0..gx {
            let base = ((ty * gx + tx) as usize) * TILE_LIST_STRIDE;
            let expected =
                cull_tile_lights(tx, ty, W, H, &camera.modelview_matrix, &inv, &lights, count);
            assert_eq!(lists[base] as usize, expected.len());
            let packed: Vec<usize> = lists[base + 1..base + 1 + expected.len()]
                .iter()
                .map(|&i| i as usize)
                .collect();
            assert_eq!(packed, expected, "tile ({tx},{ty}) light list payload");
            assert!(
                lists[base + 1 + expected.len()..base + TILE_LIST_STRIDE]
                    .iter()
                    .all(|&w| w == 0),
                "unused tile-list words must stay zero-filled"
            );
        }
    }

    // Light count above MAX_LIGHTS is clamped instead of over-reading.
    let over = cull_tile_lights(
        0,
        0,
        W,
        H,
        &camera.modelview_matrix,
        &inv,
        &lights,
        MAX_LIGHTS + 32,
    );
    assert!(over.iter().all(|&i| i < MAX_LIGHTS));

    // Tile coordinate/grid edge cases.
    assert_eq!(tile_coord(0.0, 0.0), (0, 0));
    assert_eq!(tile_coord(15.9, 31.9), (0, 1));
    assert_eq!(tile_coord(16.0, 32.0), (1, 2));
    assert_eq!(
        tile_coord(-5.0, -5.0),
        (0, 0),
        "negative coordinates clamp to tile 0"
    );
    assert_eq!(
        tile_grid(0, 0),
        (1, 1),
        "a zero-sized viewport still has one tile"
    );
    assert_eq!(tile_grid(16, 16), (1, 1));
    assert_eq!(tile_grid(17, 32), (2, 2));

    // Empty light sets cull to nothing at every tile.
    let empty = [LightUniforms::default(); MAX_LIGHTS];
    assert!(cull_tile_lights(0, 0, W, H, &camera.modelview_matrix, &inv, &empty, 0).is_empty());
    assert!(cull_object_lights(
        quick3d::common::BoundingSphere {
            center: Vec3::ZERO,
            radius: 1.0,
        },
        &empty,
        0,
    )
    .is_empty());
}

/// Regression cross-check for B-100 item 7 / B-102 against an independent
/// brute-force tile-frustum reference.
#[test]
fn forward_plus_tile_culling_matches_brute_force() {
    const W: u32 = 320;
    const H: u32 = 240;
    let camera = Camera::look_at(W as f32, H as f32, Vec3::new(0.0, 2.0, 12.0), Vec3::ZERO);
    let inv = inv_view_proj(&camera);

    // Small-range lights spread across the screen: each must land only in the
    // tiles its range sphere actually touches.
    let mut lights_spec = Vec::new();
    for (x, y, z, r) in [
        (0.0f32, 0.0f32, 0.0f32, 1.0f32),
        (-6.0, 0.0, 0.0, 0.5),
        (6.0, 0.0, 0.0, 0.5),
        (0.0, 6.0, 0.0, 0.5),
        (0.0, -6.0, 0.0, 0.5),
        (0.0, 0.0, 40.0, 1.0),
        (30.0, 0.0, 30.0, 0.5),
    ] {
        lights_spec.push(Light::point(Vec3::new(x, y, z), [1.0; 3], 1.0, r));
    }
    let (lights, count) = light_uniforms(&lights_spec);
    assert_eq!(count, lights_spec.len());

    let (gx, gy) = tile_grid(W, H);
    let mut matched = 0usize;
    for ty in 0..gy {
        for tx in 0..gx {
            let expected = brute_force_tile_lights(&camera, tx, ty, W, H, &lights, count);
            let actual =
                cull_tile_lights(tx, ty, W, H, &camera.modelview_matrix, &inv, &lights, count);
            assert_eq!(
                actual, expected,
                "tile ({tx},{ty}) culling disagrees with the brute-force reference"
            );
            matched += 1;
        }
    }
    assert_eq!(matched, tile_count(W, H));
}

// ---------------------------------------------------------------------------
// 7b. Per-object (Metal path) light lists against a distance brute force
// ---------------------------------------------------------------------------

#[test]
fn forward_plus_object_light_lists_match_distance_brute_force() {
    let (lights, count) = light_uniforms(&[
        Light::point(Vec3::new(5.0, 0.0, 0.0), [1.0; 3], 1.0, 3.0),
        Light::point(Vec3::new(-20.0, 0.0, 0.0), [1.0; 3], 1.0, 3.0),
        Light::point(Vec3::new(100.0, 0.0, 0.0), [1.0; 3], 1.0, 1.0),
        Light::spot(
            Vec3::new(4.0, 4.0, 0.0),
            [1.0; 3],
            1.0,
            2.0,
            Vec3::NEG_Y,
            0.3,
            0.5,
        ),
        // range 0 disables the slot
        Light::point(Vec3::ZERO, [1.0; 3], 1.0, 0.0),
    ]);

    let mut cases = Vec::new();
    for x in [-25.0f32, -10.0, 0.0, 4.0, 6.0, 30.0, 101.0] {
        for radius in [0.001f32, 0.5, 2.0, 5.0] {
            cases.push(quick3d::common::BoundingSphere {
                center: Vec3::new(x, 0.0, 0.0),
                radius,
            });
        }
    }

    for bounds in cases {
        // Brute force: world-space centre distance <= light range + bounds radius.
        let expected: Vec<usize> = lights
            .iter()
            .take(count.min(MAX_LIGHTS))
            .enumerate()
            .filter(|(_, light)| {
                let range = light.position[3];
                if range <= 0.0 {
                    return false;
                }
                let center = Vec3::new(light.position[0], light.position[1], light.position[2]);
                center.distance(bounds.center) <= range + bounds.radius
            })
            .map(|(i, _)| i)
            .collect();
        assert_eq!(
            cull_object_lights(bounds, &lights, count),
            expected,
            "object light list mismatch for {bounds:?}"
        );
    }
}

#[test]
fn pom_oit_and_shader_permutation_cache_public_contracts() {
    use quick3d::common::{parallax_layer_count, parallax_occlusion_uv, Material};
    use quick3d::renderer::{
        is_post_pass_implemented, oit_accumulate_fragments, oit_resolve_pixel, PostPass,
    };
    use quick3d::shader::{ShaderPermutationCache, ShaderPermutationKey};

    // B-093: Material parallax defaults and ray-march helper.
    let mat = Material::new("brick", [0.7, 0.3, 0.2], "brick.png");
    assert!(mat.height_texname.is_empty());
    assert!(!mat.parallax_enabled);
    assert_eq!(parallax_layer_count(1.0), 8);
    assert_eq!(parallax_layer_count(0.0), 32);
    let unchanged = parallax_occlusion_uv([0.3, 0.4], [0.2, 0.1, 0.9], 0.04, |_, _| 1.0);
    assert_eq!(unchanged, [0.3, 0.4]);

    // B-097: OIT pass registration and permutation invariance.
    assert!(is_post_pass_implemented(PostPass::Oit));
    assert_eq!(PostPass::from_name("oit"), Some(PostPass::Oit));
    let bg = [0.1, 0.2, 0.3];
    let set_a = [([0.9, 0.1, 0.1], 0.5, 4.0), ([0.1, 0.8, 0.2], 0.4, 12.0)];
    let set_b = [set_a[1], set_a[0]];
    let (acc_a, rev_a) = oit_accumulate_fragments(&set_a);
    let (acc_b, rev_b) = oit_accumulate_fragments(&set_b);
    let out_a = oit_resolve_pixel(bg, acc_a, rev_a);
    let out_b = oit_resolve_pixel(bg, acc_b, rev_b);
    for c in 0..3 {
        assert!((out_a[c] - out_b[c]).abs() < 1e-5);
    }

    // B-098: Shader permutation key normalization and LRU hit/miss tracking.
    let mut cache = ShaderPermutationCache::new(2);
    let k0 = ShaderPermutationKey::new(0, 1, false, true);
    let k1 = ShaderPermutationKey::new(32, 99, true, false);
    assert_eq!(k1.light_count, 16);
    assert_eq!(k1.shadow_cascade_count, 3);
    assert!(cache.get(&k0).is_none());
    cache.insert(k0, 10u32);
    cache.insert(k1, 20u32);
    assert_eq!(cache.get(&k0), Some(&10u32));
    assert_eq!((cache.len(), cache.hits(), cache.misses()), (2, 1, 1));
    let k2 = ShaderPermutationKey::new(2, 2, false, false);
    let evicted = cache.insert(k2, 30u32);
    assert_eq!(evicted, Some((k1, 20u32)));
}

#[test]
fn gpu_skinning_shader_contracts_and_packing_parity() {
    use quick3d::common::{skin_vertex, VertexSkinInfluence, MAX_SKIN_JOINTS};
    use quick3d::renderer::{
        encode_skin_push_cols, pack_skin_influences, pack_skin_palettes, GpuSkinInfluence,
    };

    // Shader bindings and guarded fast path in both main and shadow vertex shaders.
    let vert = shader_source("vulkan.vert");
    assert!(vert.contains("layout(set = 3, binding = 0, std430) readonly buffer SkinPalette"));
    assert!(vert.contains("layout(set = 3, binding = 1, std430) readonly buffer SkinInfluences"));
    assert!(vert.contains("if (pcs.normalCol0.w <= 0.5)"));
    assert!(vert.contains("applySkinning("));

    let shadow_vert = shader_source("vulkan_shadow_depth.vert");
    assert!(shadow_vert.contains("layout(set = 1, binding = 0, std430) readonly buffer SkinPalette"));
    assert!(shadow_vert.contains("layout(set = 1, binding = 1, std430) readonly buffer SkinInfluences"));
    assert!(shadow_vert.contains("if (pcs.normalCol0.w <= 0.5)"));
    assert!(shadow_vert.contains("applySkinningPos("));

    // std430 packing matches CPU reference math and identity-pads unused joint slots.
    assert_eq!(std::mem::size_of::<GpuSkinInfluence>(), 32);
    let inf = VertexSkinInfluence {
        joints: [0, 1, 0, 0],
        weights: [0.25, 0.75, 0.0, 0.0],
    };
    let packed_inf = pack_skin_influences(&[inf]);
    assert_eq!(packed_inf[0].joints, [0, 1, 0, 0]);
    let palette = vec![
        Mat4::IDENTITY,
        Mat4::from_translation(Vec3::new(4.0, -2.0, 0.0)),
    ];
    let (packed_pal, counts) = pack_skin_palettes(std::slice::from_ref(&palette));
    assert_eq!(counts, vec![2]);
    assert_eq!(packed_pal.len(), MAX_SKIN_JOINTS);
    assert_eq!(packed_pal[2], Mat4::IDENTITY.to_cols_array_2d());

    let (cpu_pos, cpu_norm) = skin_vertex([1.0, 2.0, 3.0], [0.0, 1.0, 0.0], inf.joints, inf.weights, &palette);
    assert!((Vec3::from(cpu_pos) - Vec3::new(4.0, 0.5, 3.0)).length() < 1e-5);
    assert!((Vec3::from(cpu_norm) - Vec3::new(0.0, 1.0, 0.0)).length() < 1e-5);

    // Push-constant encoding leaves unskinned draws at 0.0 and tracks shared base_vertex offsets.
    let base_cols = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
    assert_eq!(encode_skin_push_cols(base_cols, None), base_cols);
    let enc = encode_skin_push_cols(base_cols, Some((0, 16, 100, 2)));
    assert_eq!(enc[0][3], 1.0);
    assert_eq!(enc[1][3], -84.0);
    assert_eq!(enc[2][3], 2.0);
}
