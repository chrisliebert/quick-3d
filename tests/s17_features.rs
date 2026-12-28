// Copyright (C) 2016-2026 Chris Liebert
// This software is available under the "MIT License" see LICENSE
//
// B-159: headless integration tests for Sprint S17 features:
//   1. GI SH L2 probe volume (B-157): constant recovery, directional projection,
//      trilinear interpolation + boundary clamping, analytical bake, hysteresis,
//      and GPU packing.
//   2. Animation blending, layers, masks & crossfade (B-150, format-gltf):
//      shortest-path antipodal slerp/nlerp, TRS override/additive blending,
//      masked layers, timed crossfade, and blend_two_clips.
//   3. Morph targets / blend shapes (B-158): CPU superposition, zero-weight
//      identity, normal/tangent renormalization, GPU delta packing, and
//      glTF morph target import/evaluation (format-gltf).
//   4. Terrain chunked LOD, skirts & multi-layer splatting (B-151): quadtree
//      chunking, LOD selection, skirt generation, BVH/quadtree frustum culling,
//      dirty-chunk tracking, procedural splat generation, and PBR blending.
//   5. GPU particle emitter system (B-152): struct layouts, lifecycle/caps,
//      config clamping, emitter/system bounds, GPU packing, and CPU stepping.

use std::mem::size_of;

use frustum_query::frustum::Frustum;
use glam::Vec3;
use quick3d::camera::Camera;
use quick3d::common::{
    apply_morph_targets_cpu, apply_morph_targets_pbr_cpu, MorphTarget, MorphTargetDelta,
    MorphWeights, Vertex8f32, VertexPbr,
};
use quick3d::gi::{
    GiProbeGrid, GiProbeGridConfig, GpuGiProbeData, GpuGiUniforms, ShL2, MAX_GI_PROBES,
    SH_L2_COEFF_COUNT,
};
use quick3d::heightfield::{
    blend_splat_at, sample_splat_blend, Heightfield, HeightfieldBrushFalloff, HeightfieldError,
    TerrainChunkKey, TerrainLodConfig, TerrainQuadtree, TerrainSplatLayer, TerrainSplatMap,
};
use quick3d::particles::{
    GpuParticle, GpuParticleEmitter, ParticleBlendMode, ParticleDrawIndirectCommand,
    ParticleEmitterConfig, ParticleRenderMode, ParticleSystem, DEFAULT_PARTICLES_PER_EMITTER,
    MAX_PARTICLE_EMITTERS, MAX_TOTAL_PARTICLES,
};
use quick3d::renderer::{pack_morph_deltas, GpuMorphDelta, GpuMorphParams};

fn approx_eq(a: f32, b: f32, eps: f32) -> bool {
    (a - b).abs() <= eps
}

// ---------------------------------------------------------------------------
// 1. GI SH L2 Probe Volume (B-157)
// ---------------------------------------------------------------------------

#[test]
fn gi_struct_sizes_and_constants() {
    assert_eq!(SH_L2_COEFF_COUNT, 9);
    assert_eq!(MAX_GI_PROBES, 4096);
    assert_eq!(size_of::<GpuGiProbeData>(), 144);
    assert_eq!(size_of::<GpuGiUniforms>(), 64);
}

#[test]
fn gi_sh_l2_constant_recovery_and_basis_safety() {
    let radiance = [0.6, 0.35, 0.85];
    let sh = ShL2::from_constant(radiance);
    let dirs = [
        Vec3::X,
        Vec3::NEG_X,
        Vec3::Y,
        Vec3::NEG_Y,
        Vec3::Z,
        Vec3::NEG_Z,
        Vec3::new(1.0, 2.0, -3.0).normalize(),
    ];
    for dir in dirs {
        let irr = sh.evaluate_irradiance(dir);
        for ch in 0..3 {
            assert!(
                approx_eq(irr[ch], radiance[ch], 1e-3),
                "dir {dir:?} ch {ch}: expected {}, got {}",
                radiance[ch],
                irr[ch]
            );
        }
    }

    // Zero direction falls back to +Y basis safely and stays finite.
    let zero_basis = ShL2::basis(Vec3::ZERO);
    let up_basis = ShL2::basis(Vec3::Y);
    for i in 0..SH_L2_COEFF_COUNT {
        assert!(zero_basis[i].is_finite());
        assert!(approx_eq(zero_basis[i], up_basis[i], 1e-6));
    }

    let gpu = sh.to_gpu();
    for i in 0..SH_L2_COEFF_COUNT {
        assert_eq!(gpu.coeffs[i][0], sh.coeffs[i][0]);
        assert_eq!(gpu.coeffs[i][1], sh.coeffs[i][1]);
        assert_eq!(gpu.coeffs[i][2], sh.coeffs[i][2]);
        assert_eq!(gpu.coeffs[i][3], 1.0);
    }
}

#[test]
fn gi_sh_l2_directional_projection_alignment_and_non_negativity() {
    let light_dir = Vec3::new(0.4, 0.8, 0.3).normalize();
    let sh = ShL2::project_direction(light_dir, [1.0, 0.5, 0.25], 2.0);

    let aligned = sh.evaluate_irradiance(light_dir);
    let opposite = sh.evaluate_irradiance(-light_dir);
    let ortho = sh.evaluate_irradiance(light_dir.cross(Vec3::X).normalize());

    for ch in 0..3 {
        assert!(aligned[ch] >= 0.0);
        assert!(opposite[ch] >= 0.0);
        assert!(ortho[ch] >= 0.0);
    }
    assert!(aligned[0] > ortho[0]);
    assert!(ortho[0] > opposite[0]);

    // Check max alignment across Fibonacci sphere directions.
    let mut best_dot = -1.0f32;
    let mut best_val = -1.0f32;
    for i in 0..64 {
        let d = GiProbeGrid::fibonacci_sphere_dir(i, 64);
        let v = sh.evaluate_irradiance(d)[0];
        if v > best_val {
            best_val = v;
            best_dot = d.dot(light_dir);
        }
    }
    assert!(
        best_dot > 0.9,
        "peak irradiance should align near light_dir, got dot={best_dot}"
    );

    // Zero and non-finite weights must be ignored.
    let mut accum = ShL2::zero();
    accum.accumulate(Vec3::Y, [10.0; 3], 0.0);
    accum.accumulate(Vec3::Y, [10.0; 3], f32::NAN);
    accum.accumulate(Vec3::Y, [10.0; 3], f32::INFINITY);
    assert_eq!(accum, ShL2::zero());
}

#[test]
fn gi_sh_l2_scale_lerp_and_hysteresis() {
    let mut a = ShL2::from_constant([0.2, 0.4, 0.6]);
    let b = ShL2::from_constant([1.0, 0.0, 0.2]);

    let mid = ShL2::lerp(&a, &b, 0.5);
    let mid_irr = mid.evaluate_irradiance(Vec3::Y);
    assert!(approx_eq(mid_irr[0], 0.6, 1e-3));
    assert!(approx_eq(mid_irr[1], 0.2, 1e-3));
    assert!(approx_eq(mid_irr[2], 0.4, 1e-3));

    // Out-of-range lerp factors clamp to endpoints.
    assert_eq!(ShL2::lerp(&a, &b, -2.0), a);
    assert_eq!(ShL2::lerp(&a, &b, 3.0), b);

    // Scale doubles irradiance.
    a.scale(2.0);
    let scaled_irr = a.evaluate_irradiance(Vec3::Y);
    assert!(approx_eq(scaled_irr[0], 0.4, 1e-3));
    assert!(approx_eq(scaled_irr[1], 0.8, 1e-3));

    // Hysteresis: 0.9 keeps 90% history, 0.0 replaces immediately.
    let mut hist = ShL2::from_constant([1.0, 0.0, 0.0]);
    let sample = ShL2::from_constant([0.0, 1.0, 0.0]);
    hist.blend_hysteresis(&sample, 0.9);
    let irr_h = hist.evaluate_irradiance(Vec3::Y);
    assert!(approx_eq(irr_h[0], 0.9, 1e-3));
    assert!(approx_eq(irr_h[1], 0.1, 1e-3));

    hist.blend_hysteresis(&sample, 0.0);
    let irr_replace = hist.evaluate_irradiance(Vec3::Y);
    assert!(approx_eq(irr_replace[0], 0.0, 1e-3));
    assert!(approx_eq(irr_replace[1], 1.0, 1e-3));

    // Hysteresis clamps above 0.999 and below 0.0.
    let mut clamped_hi = ShL2::from_constant([1.0, 0.0, 0.0]);
    clamped_hi.blend_hysteresis(&sample, 2.0);
    assert!(approx_eq(clamped_hi.evaluate_irradiance(Vec3::Y)[0], 0.999, 1e-3));
    clamped_hi.blend_hysteresis(&sample, -1.0);
    assert!(approx_eq(clamped_hi.evaluate_irradiance(Vec3::Y)[1], 1.0, 1e-3));
}

#[test]
fn gi_probe_grid_trilinear_clamping_resize_and_gpu_pack() {
    let cfg = GiProbeGridConfig {
        origin: [0.0, 0.0, 0.0],
        spacing: [2.0, 2.0, 2.0],
        dimensions: [2, 2, 2],
        enabled: true,
        intensity: 1.5,
        bias: 0.0,
        hysteresis: 0.85,
        ray_count: 24,
    };
    let u = cfg.to_gpu_uniforms(7);
    assert_eq!(u.origin_spacing_x, [0.0, 0.0, 0.0, 2.0]);
    assert_eq!(u.spacing_yz_bias_hyst, [2.0, 2.0, 0.0, 0.85]);
    assert_eq!(u.dimensions, [2, 2, 2, 8]);
    assert_eq!(u.params, [1.0, 1.5, 24.0, 7.0]);

    let mut grid = GiProbeGrid::new(cfg.clone());
    assert_eq!(grid.probe_count(), 8);
    assert_eq!(grid.flat_index(1, 1, 1), Some(7));
    assert_eq!(grid.flat_index(2, 0, 0), None);
    assert_eq!(
        grid.probe_world_position(1, 1, 1),
        Some(Vec3::new(2.0, 2.0, 2.0))
    );
    assert_eq!(grid.probe_world_position(0, 2, 0), None);

    // Corner colors encode normalized (x, y, z) axes for exact trilinear check.
    for z in 0..2u32 {
        for y in 0..2u32 {
            for x in 0..2u32 {
                *grid.probe_mut(x, y, z).unwrap() =
                    ShL2::from_constant([x as f32, y as f32, z as f32]);
            }
        }
    }

    let center = grid.sample_irradiance(Vec3::new(1.0, 1.0, 1.0), Vec3::Y);
    for ch in 0..3 {
        assert!(approx_eq(center[ch], 0.5 * 1.5, 1e-3), "got {center:?}");
    }

    let quarter = grid.sample_irradiance(Vec3::new(0.5, 1.5, 1.0), Vec3::Y);
    assert!(approx_eq(quarter[0], 0.25 * 1.5, 1e-3));
    assert!(approx_eq(quarter[1], 0.75 * 1.5, 1e-3));
    assert!(approx_eq(quarter[2], 0.5 * 1.5, 1e-3));

    // Out-of-bounds positions clamp smoothly to boundary probes.
    let neg_oob = grid.sample_irradiance(Vec3::new(-10.0, -10.0, -10.0), Vec3::Y);
    assert!(neg_oob.iter().all(|&v| approx_eq(v, 0.0, 1e-4)));
    let pos_oob = grid.sample_irradiance(Vec3::new(100.0, 100.0, 100.0), Vec3::Y);
    assert!(pos_oob.iter().all(|&v| approx_eq(v, 1.5, 1e-3)));

    // Packing produces matching GPU structs.
    let packed = grid.pack_gpu_probes();
    assert_eq!(packed.len(), 8);
    assert_eq!(packed[7], grid.probe(1, 1, 1).unwrap().to_gpu());

    // Resize with same dimensions keeps probes; changed dimensions clears them.
    let mut same_dims = cfg.clone();
    same_dims.spacing = [4.0, 4.0, 4.0];
    grid.resize(same_dims);
    assert_eq!(grid.probe_count(), 8);
    assert!(approx_eq(
        grid.probe(1, 1, 1).unwrap().evaluate_irradiance(Vec3::Y)[0],
        1.0,
        1e-3
    ));

    let mut bigger = cfg;
    bigger.dimensions = [3, 2, 2];
    grid.resize(bigger);
    assert_eq!(grid.probe_count(), 12);
    assert_eq!(*grid.probe(1, 1, 1).unwrap(), ShL2::zero());

    // Oversized configuration clamps down to MAX_GI_PROBES.
    let huge = GiProbeGridConfig {
        dimensions: [32, 32, 32],
        spacing: [0.0, -1.0, f32::NAN],
        hysteresis: 5.0,
        ray_count: 1,
        ..Default::default()
    }
    .clamp_and_validate();
    assert!(huge.probe_count() <= MAX_GI_PROBES);
    assert!(huge.spacing.iter().all(|&s| s >= 0.05 && s.is_finite()));
    assert!(approx_eq(huge.hysteresis, 0.999, 1e-6));
    assert_eq!(huge.ray_count, 8);
}

#[test]
fn gi_probe_grid_analytical_bake_and_local_lights() {
    let cfg = GiProbeGridConfig {
        origin: [0.0, 0.0, 0.0],
        spacing: [4.0, 2.0, 4.0],
        dimensions: [3, 1, 1],
        enabled: true,
        intensity: 1.0,
        bias: 0.0,
        hysteresis: 0.0,
        ray_count: 64,
    };
    let mut grid = GiProbeGrid::new(cfg);

    // Local bright red light right next to probe (0, 0, 0) with range 3.0.
    // Probes (1, 0, 0) at x=4 and (2, 0, 0) at x=8 are outside its range.
    let local_lights = [(Vec3::new(0.0, 1.0, 0.0), [1.0, 0.0, 0.0], 8.0, 3.0)];
    grid.bake_analytical(
        [0.2, 0.4, 0.9],
        [0.15, 0.12, 0.1],
        Vec3::new(0.0, 1.0, 0.0),
        [1.0, 0.95, 0.85],
        2.0,
        &local_lights,
        0.0,
    );

    let sky_up = grid.sample_irradiance(Vec3::new(8.0, 0.0, 0.0), Vec3::Y);
    let ground_down = grid.sample_irradiance(Vec3::new(8.0, 0.0, 0.0), Vec3::NEG_Y);
    assert!(sky_up[2] > ground_down[2], "sky blue should dominate +Y");

    let near_light = grid.sample_irradiance(Vec3::new(0.0, 0.0, 0.0), Vec3::Y);
    let far_light = grid.sample_irradiance(Vec3::new(8.0, 0.0, 0.0), Vec3::Y);
    assert!(
        near_light[0] > far_light[0] + 0.5,
        "local light should boost red near probe 0: near={near_light:?}, far={far_light:?}"
    );

    // Second bake with hysteresis blends instead of snapping immediately.
    let before = grid.probe(2, 0, 0).unwrap().evaluate_irradiance(Vec3::Y);
    grid.bake_analytical(
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        Vec3::Y,
        [0.0, 0.0, 0.0],
        0.0,
        &[],
        0.75,
    );
    let after = grid.probe(2, 0, 0).unwrap().evaluate_irradiance(Vec3::Y);
    for ch in 0..3 {
        assert!(
            approx_eq(after[ch], before[ch] * 0.75, 1e-3),
            "hysteresis 0.75 should retain 75% on ch {ch}: before={} after={}",
            before[ch],
            after[ch]
        );
    }
}

// ---------------------------------------------------------------------------
// 2. Morph targets / blend shapes — common & GPU packing (B-158)
// ---------------------------------------------------------------------------

#[test]
fn morph_gpu_struct_sizes_and_delta_packing() {
    assert_eq!(size_of::<GpuMorphDelta>(), 48);
    assert_eq!(size_of::<GpuMorphParams>(), 32);

    let (empty, tc, vc) = pack_morph_deltas(&[]);
    assert!(empty.is_empty());
    assert_eq!((tc, vc), (0, 0));

    let t0 = MorphTarget::new(
        "smile",
        vec![
            MorphTargetDelta {
                position: [1.0, 2.0, 3.0],
                normal: [0.1, 0.2, 0.3],
                tangent: [0.4, 0.5, 0.6],
            },
            MorphTargetDelta {
                position: [4.0, 5.0, 6.0],
                normal: [0.0, 1.0, 0.0],
                tangent: [1.0, 0.0, 0.0],
            },
        ],
    );
    assert_eq!(t0.default_weight, 0.0);
    assert!(MorphWeights::default().weights.is_empty());

    // Shorter second target is zero-padded to match vertex_count from first target.
    let t1 = MorphTarget::new(
        "blink",
        vec![MorphTargetDelta {
            position: [0.0, -1.0, 0.0],
            normal: [0.0, 0.0, 1.0],
            tangent: [0.0, 0.0, 0.0],
        }],
    );

    let (packed, target_count, vertex_count) = pack_morph_deltas(&[t0, t1]);
    assert_eq!(target_count, 2);
    assert_eq!(vertex_count, 2);
    assert_eq!(packed.len(), 4);
    assert_eq!(packed[0].position, [1.0, 2.0, 3.0, 0.0]);
    assert_eq!(packed[0].normal, [0.1, 0.2, 0.3, 0.0]);
    assert_eq!(packed[0].tangent, [0.4, 0.5, 0.6, 0.0]);
    assert_eq!(packed[1].position, [4.0, 5.0, 6.0, 0.0]);
    assert_eq!(packed[2].position, [0.0, -1.0, 0.0, 0.0]);
    assert_eq!(packed[3], GpuMorphDelta::default());
}

#[test]
fn morph_cpu_identity_superposition_and_renormalization() {
    let base = vec![Vertex8f32 {
        position: [0.0, 0.0, 0.0],
        normal: [0.0, 1.0, 0.0],
        texcoord: [0.5, 0.5],
    }];
    let targets = vec![
        MorphTarget::new(
            "t_x",
            vec![MorphTargetDelta {
                position: [2.0, 0.0, 0.0],
                normal: [1.0, 0.0, 0.0],
                tangent: [0.0, 1.0, 0.0],
            }],
        ),
        MorphTarget::new(
            "t_z",
            vec![MorphTargetDelta {
                position: [0.0, 1.0, 4.0],
                normal: [0.0, 0.0, 1.0],
                tangent: [0.0, 0.0, 1.0],
            }],
        ),
    ];

    // Zero, tiny, and non-finite weights leave geometry untouched.
    assert_eq!(apply_morph_targets_cpu(&base, &targets, &[0.0, 0.0]), base);
    assert_eq!(
        apply_morph_targets_cpu(&base, &targets, &[1e-7, f32::NAN]),
        base
    );

    // Linear superposition with normal renormalization.
    let morphed = apply_morph_targets_cpu(&base, &targets, &[0.5, 0.25]);
    assert!(approx_eq(morphed[0].position[0], 1.0, 1e-6));
    assert!(approx_eq(morphed[0].position[1], 0.25, 1e-6));
    assert!(approx_eq(morphed[0].position[2], 1.0, 1e-6));
    let expected_n = Vec3::new(0.5, 1.0, 0.25).normalize();
    let got_n = Vec3::from(morphed[0].normal);
    assert!(approx_eq(got_n.length(), 1.0, 1e-5));
    assert!((got_n - expected_n).length() < 1e-5);

    // PBR variant also renormalizes tangent while preserving handedness w.
    let base_pbr = vec![VertexPbr {
        position: [0.0, 0.0, 0.0],
        normal: [0.0, 1.0, 0.0],
        texcoord: [0.0, 0.0],
        tangent: [1.0, 0.0, 0.0, -1.0],
    }];
    assert_eq!(
        apply_morph_targets_pbr_cpu(&base_pbr, &targets, &[0.0, 0.0]),
        base_pbr
    );
    let morphed_pbr = apply_morph_targets_pbr_cpu(&base_pbr, &targets, &[0.5, 0.5]);
    let got_t = Vec3::new(
        morphed_pbr[0].tangent[0],
        morphed_pbr[0].tangent[1],
        morphed_pbr[0].tangent[2],
    );
    let expected_t = Vec3::new(1.0, 0.5, 0.5).normalize();
    assert!(approx_eq(got_t.length(), 1.0, 1e-5));
    assert!((got_t - expected_t).length() < 1e-5);
    assert_eq!(morphed_pbr[0].tangent[3], -1.0);
}

// ---------------------------------------------------------------------------
// 3. Terrain chunked LOD, skirts & multi-layer splatting (B-151)
// ---------------------------------------------------------------------------

fn sample_hill_heightfield(cols: usize, rows: usize, spacing: f32) -> Heightfield {
    let mut samples = Vec::with_capacity(cols * rows);
    for r in 0..rows {
        for c in 0..cols {
            let x = c as f32 * 0.25;
            let z = r as f32 * 0.25;
            samples.push((x.sin() * z.cos()) * 3.0 + 3.0);
        }
    }
    Heightfield::new(cols, rows, spacing, spacing, [0.0, 0.0, 0.0], samples).unwrap()
}

#[test]
fn terrain_lod_selection_and_skirt_mesh_generation() {
    let hf = sample_hill_heightfield(17, 17, 2.0);
    let cfg_skirt = TerrainLodConfig {
        chunk_size: 8,
        max_lod: 2,
        distance_thresholds: vec![10.0, 25.0],
        skirt_depth: 2.5,
    };
    assert_eq!(cfg_skirt.lod_for_distance(-5.0), 0);
    assert_eq!(cfg_skirt.lod_for_distance(f32::NAN), 0);
    assert_eq!(cfg_skirt.lod_for_distance(0.0), 0);
    assert_eq!(cfg_skirt.lod_for_distance(9.99), 0);
    assert_eq!(cfg_skirt.lod_for_distance(10.0), 1);
    assert_eq!(cfg_skirt.lod_for_distance(25.0), 2);
    assert_eq!(cfg_skirt.lod_for_distance(500.0), 2);

    let mut qt_skirt = TerrainQuadtree::build(&hf, cfg_skirt.clone());
    assert_eq!((qt_skirt.chunks_x, qt_skirt.chunks_z), (2, 2));
    assert_eq!(qt_skirt.chunks.len(), 4);

    let lods = qt_skirt.select_chunk_lods(Vec3::new(0.0, 5.0, 0.0));
    assert_eq!(lods.len(), 4);
    assert_eq!(qt_skirt.chunk(0, 0).unwrap().lod, 0);
    assert!(qt_skirt.chunk(1, 1).unwrap().lod >= 1);

    // Compare mesh with skirts enabled vs disabled on chunk 0 (8x8 cells => 9x9 grid at LOD 0).
    let cfg_no_skirt = TerrainLodConfig {
        skirt_depth: 0.0,
        ..cfg_skirt
    };
    let qt_no_skirt = TerrainQuadtree::build(&hf, cfg_no_skirt);
    let mesh_no_skirt = qt_no_skirt.build_chunk_mesh(&hf, 0, 0).unwrap();
    let mesh_skirt = qt_skirt.build_chunk_mesh(&hf, 0, 0).unwrap();

    let gw = 9usize;
    let gh = 9usize;
    assert_eq!(mesh_no_skirt.vertices.len(), gw * gh);
    assert_eq!(mesh_no_skirt.indices.len(), (gw - 1) * (gh - 1) * 6);

    // Skirts add 4 perimeter vertex strips and 4*(len-1)*6 triangle indices.
    assert_eq!(mesh_skirt.vertices.len(), gw * gh + 2 * (gw + gh));
    assert_eq!(
        mesh_skirt.indices.len(),
        mesh_no_skirt.indices.len() + 2 * ((gw - 1) + (gh - 1)) * 6
    );
    assert!(mesh_skirt
        .indices
        .iter()
        .all(|&i| (i as usize) < mesh_skirt.vertices.len()));

    let min_no_skirt = mesh_no_skirt
        .vertices
        .iter()
        .map(|v| v.position[1])
        .fold(f32::INFINITY, f32::min);
    let min_skirt = mesh_skirt
        .vertices
        .iter()
        .map(|v| v.position[1])
        .fold(f32::INFINITY, f32::min);
    assert!(approx_eq(min_skirt, min_no_skirt - 2.5, 1e-4));

    // Higher LOD reduces vertex count cleanly.
    let mesh_lod1 = qt_no_skirt.build_chunk_mesh(&hf, 0, 1).unwrap();
    assert!(mesh_lod1.vertices.len() < mesh_no_skirt.vertices.len());
    assert!(mesh_lod1.indices.len() < mesh_no_skirt.indices.len());
}

#[test]
fn terrain_cull_bvh_quadtree_and_dirty_chunk_tracking() {
    let mut hf = Heightfield::new(17, 17, 2.0, 2.0, [0.0, 0.0, 0.0], vec![0.0; 17 * 17]).unwrap();
    let cfg = TerrainLodConfig {
        chunk_size: 8,
        max_lod: 2,
        distance_thresholds: vec![32.0, 64.0],
        skirt_depth: 1.0,
    };
    let mut qt = TerrainQuadtree::build(&hf, cfg);
    let (mut graph, chunk_nodes, bvh) = qt.build_cull_bvh();
    assert_eq!(chunk_nodes.len(), 4);

    // Camera positioned at (16, 10, 48) looking toward (16, 0, 16) sees terrain.
    let cam_facing = Camera::look_at(
        800.0,
        600.0,
        Vec3::new(16.0, 10.0, 48.0),
        Vec3::new(16.0, 0.0, 16.0),
    );
    let frustum_facing = Frustum::from_modelview_and_projection_2d(
        &cam_facing.modelview_matrix,
        &cam_facing.projection_matrix,
    );
    let vis_qt = qt.collect_visible_chunks(&frustum_facing);
    let vis_bvh = bvh.collect_visible(&graph, &frustum_facing);
    assert!(!vis_qt.is_empty());
    assert_eq!(vis_qt.len(), vis_bvh.len());

    // Camera looking away culls all chunks.
    let cam_away = Camera::look_at(
        800.0,
        600.0,
        Vec3::new(16.0, 10.0, 48.0),
        Vec3::new(16.0, 10.0, 100.0),
    );
    let frustum_away = Frustum::from_modelview_and_projection_2d(
        &cam_away.modelview_matrix,
        &cam_away.projection_matrix,
    );
    assert!(qt.collect_visible_chunks(&frustum_away).is_empty());
    assert!(bvh.collect_visible(&graph, &frustum_away).is_empty());

    // Single sample edit inside chunk (0, 0) refreshes only chunk (0, 0).
    assert!(hf.set_sample_tracking(2, 2, 12.0, &mut qt));
    assert!(qt.dirty_chunks().is_empty());
    assert!(approx_eq(qt.chunk(0, 0).unwrap().max_bounds.y, 12.0, 1e-5));
    assert!(approx_eq(qt.chunk(1, 1).unwrap().max_bounds.y, 0.0, 1e-5));
    assert!(approx_eq(qt.root.as_ref().unwrap().max_bounds.y, 12.0, 1e-5));

    // Brush edit strictly inside chunk (1, 1) refreshes chunk (1, 1) only.
    let (affected, refreshed) = hf.deform_brush_tracking(
        [28.0, 28.0],
        2.5,
        5.0,
        HeightfieldBrushFalloff::Smooth,
        &mut qt,
    );
    assert!(affected > 0);
    assert_eq!(
        refreshed,
        vec![TerrainChunkKey {
            chunk_x: 1,
            chunk_z: 1,
        }]
    );
    assert!(qt.chunk(1, 1).unwrap().max_bounds.y >= 4.0);
    assert_eq!(qt.sync_to_scene_graph(&mut graph, &chunk_nodes), 4);
}

#[test]
fn terrain_splat_map_generation_and_pbr_blending() {
    assert_eq!(
        TerrainSplatMap::uniform(0, 4, 2),
        Err(HeightfieldError::InvalidDimensions)
    );
    assert_eq!(
        TerrainSplatMap::new(2, 2, 2, vec![0.5; 7]),
        Err(HeightfieldError::SampleCount {
            expected: 8,
            actual: 7,
        })
    );

    let mut splat = TerrainSplatMap::uniform(2, 2, 2).unwrap();
    let w_uniform = splat.sample_weights(0.5, 0.5);
    assert!(approx_eq(w_uniform[0], 0.5, 1e-5));
    assert!(approx_eq(w_uniform[1], 0.5, 1e-5));

    assert!(splat.set_weights(0, 0, &[3.0, 1.0]));
    assert!(splat.set_weights(0, 1, &[0.0, 2.0]));
    splat.normalize();
    let w_corner = splat.sample_weights(0.0, 0.0);
    assert!(approx_eq(w_corner[0], 0.75, 1e-5));
    assert!(approx_eq(w_corner[1], 0.25, 1e-5));

    let w_edge_mid = splat.sample_weights(0.5, 0.0);
    assert!(approx_eq(w_edge_mid[0], 0.375, 1e-5));
    assert!(approx_eq(w_edge_mid[1], 0.625, 1e-5));

    // Layer roughness clamping and procedural height/slope splat generation.
    let layers = [
        TerrainSplatLayer::new("grass", [0.1, 0.6, 0.1], 0.9),
        TerrainSplatLayer::new("snow", [0.9, 0.95, 1.0], f32::NAN),
    ];
    assert!(approx_eq(layers[1].roughness, 0.85, 1e-6));

    let mut ramp_samples = Vec::new();
    for _r in 0..5 {
        for c in 0..5 {
            ramp_samples.push(c as f32 * 2.5); // 0.0 ..= 10.0
        }
    }
    let ramp = Heightfield::new(5, 5, 2.0, 2.0, [0.0; 3], ramp_samples).unwrap();
    let proc_splat = TerrainSplatMap::generate_from_height_slope(
        &ramp,
        2,
        &[(-2.0, 6.0), (4.0, 12.0)],
        &[0.8, 0.8],
    )
    .unwrap();
    for texel in proc_splat.weights.chunks_exact(2) {
        assert!(approx_eq(texel[0] + texel[1], 1.0, 1e-5));
    }
    let low_sample = blend_splat_at(&proc_splat, &layers, 0.25, 0.5);
    let high_sample = blend_splat_at(&proc_splat, &layers, 0.75, 0.5);
    assert!(low_sample.albedo[1] > low_sample.albedo[0]);
    assert!(high_sample.albedo[0] > low_sample.albedo[0]);

    // Direct sample_splat_blend normalizes normal and handles empty fallback safely.
    let blended = sample_splat_blend(
        &[1.0, 1.0],
        &[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        &[Vec3::X, Vec3::Y],
        &[0.2, 0.8],
    );
    assert!(approx_eq(blended.albedo[0], 0.5, 1e-5));
    assert!(approx_eq(blended.albedo[1], 0.5, 1e-5));
    assert!(approx_eq(blended.roughness, 0.5, 1e-5));
    assert!(approx_eq(blended.normal.length(), 1.0, 1e-5));

    let fallback = sample_splat_blend(&[], &[], &[], &[]);
    assert_eq!(fallback.normal, Vec3::Y);
}

// ---------------------------------------------------------------------------
// 4. GPU particle emitter system (B-152)
// ---------------------------------------------------------------------------

#[test]
fn particle_struct_sizes_constants_and_enums() {
    assert_eq!(MAX_PARTICLE_EMITTERS, 64);
    assert_eq!(DEFAULT_PARTICLES_PER_EMITTER, 256);
    assert_eq!(MAX_TOTAL_PARTICLES, 65_536);
    assert_eq!(size_of::<GpuParticle>(), 64);
    assert_eq!(size_of::<GpuParticleEmitter>(), 128);
    assert_eq!(size_of::<ParticleDrawIndirectCommand>(), 16);

    assert_eq!(ParticleRenderMode::Billboard as u32, 0);
    assert_eq!(ParticleRenderMode::Ribbon as u32, 1);
    assert_eq!(ParticleBlendMode::Alpha as u32, 0);
    assert_eq!(ParticleBlendMode::Additive as u32, 1);
    assert_eq!(ParticleBlendMode::Oit as u32, 2);
}

#[test]
fn particle_config_clamping_and_bounds() {
    let clamped = ParticleEmitterConfig {
        direction: [0.0, 0.0, 0.0],
        spread: 10.0,
        speed_min: -3.0,
        speed_max: -1.0,
        lifetime_min: 0.0,
        lifetime_max: 0.001,
        size_start: -1.0,
        size_end: -2.0,
        emit_rate: -5.0,
        max_particles: 0,
        ..Default::default()
    }
    .clamped();
    assert_eq!(clamped.direction, [0.0, 1.0, 0.0]);
    assert!(approx_eq(clamped.spread, std::f32::consts::PI, 1e-6));
    assert_eq!(clamped.speed_min, 0.0);
    assert_eq!(clamped.speed_max, 0.0);
    assert!(clamped.lifetime_min >= 0.01);
    assert!(clamped.lifetime_max >= clamped.lifetime_min);
    assert!(clamped.size_start >= 0.001);
    assert_eq!(clamped.size_end, 0.0);
    assert_eq!(clamped.emit_rate, 0.0);
    assert_eq!(clamped.max_particles, 1);

    let mut sys = ParticleSystem::new();
    assert_eq!(sys.emitter_count(), 0);
    assert_eq!(sys.total_capacity(), 0);
    assert!(sys.compute_bounds().is_none());

    let id_a = sys
        .add_emitter(ParticleEmitterConfig {
            position: [0.0, 0.0, 0.0],
            speed_min: 1.0,
            speed_max: 2.0,
            lifetime_min: 1.0,
            lifetime_max: 2.0,
            gravity: [0.0, -2.0, 0.0],
            size_start: 0.5,
            size_end: 0.1,
            max_particles: 16,
            ..Default::default()
        })
        .unwrap();
    let (bmin, bmax) = sys.compute_bounds().unwrap();
    // grav_end = (0, -4, 0), reach = 2*2 + 0.5 = 4.5
    assert!(approx_eq(bmin[1], -8.5, 1e-4));
    assert!(approx_eq(bmax[1], 4.5, 1e-4));
    assert!(approx_eq(bmin[0], -4.5, 1e-4));
    assert!(approx_eq(bmax[0], 4.5, 1e-4));

    // Adding a second disabled emitter does not widen active bounds.
    let id_b = sys
        .add_emitter(ParticleEmitterConfig {
            position: [500.0, 500.0, 500.0],
            enabled: false,
            max_particles: 16,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(sys.compute_bounds().unwrap(), (bmin, bmax));
    assert_eq!(sys.emitter_count(), 2);
    assert_eq!(sys.total_capacity(), 32);

    assert!(sys.remove_emitter(id_a));
    assert!(!sys.remove_emitter(id_a));
    assert!(sys.compute_bounds().is_none());
    assert!(sys.remove_emitter(id_b));
}

#[test]
fn particle_system_caps_packing_and_cpu_step() {
    let mut sys = ParticleSystem::new();
    let mut ids = Vec::new();
    for i in 0..MAX_PARTICLE_EMITTERS {
        let id = sys.add_emitter(ParticleEmitterConfig {
            position: [i as f32, 0.0, 0.0],
            max_particles: 16,
            mode: if i % 2 == 0 {
                ParticleRenderMode::Billboard
            } else {
                ParticleRenderMode::Ribbon
            },
            blend_mode: ParticleBlendMode::Additive,
            emit_rate: 20.0,
            ..Default::default()
        });
        assert!(id.is_some(), "slot {i} should allocate");
        ids.push(id.unwrap());
    }
    assert_eq!(sys.emitter_count(), MAX_PARTICLE_EMITTERS);
    assert!(sys.add_emitter(ParticleEmitterConfig::default()).is_none());

    // Pack GPU emitters and verify base_index layout and meta fields.
    let mut packed = Vec::new();
    sys.pack_gpu_emitters(0.1, &mut packed);
    assert_eq!(packed.len(), MAX_PARTICLE_EMITTERS);
    assert_eq!(packed[0].size_range[2], 0.0);
    assert_eq!(packed[1].size_range[2], 16.0);
    assert_eq!(packed[0].meta[0], ParticleRenderMode::Billboard as u32);
    assert_eq!(packed[1].meta[0], ParticleRenderMode::Ribbon as u32);
    assert_eq!(packed[0].meta[1], ParticleBlendMode::Additive as u32);
    assert_eq!(packed[0].meta[2], 1);
    assert_eq!(packed[0].meta[3], 2);

    // Globally disabled system emits zero spawn budget.
    sys.set_enabled(false);
    sys.pack_gpu_emitters(1.0, &mut packed);
    assert!(packed.iter().all(|e| e.meta[3] == 0));

    // CPU simulation spawns, integrates gravity, and expires particles.
    let mut sim = ParticleSystem::new();
    let eid = sim
        .add_emitter(ParticleEmitterConfig {
            position: [1.0, 2.0, 3.0],
            emit_rate: 100.0,
            max_particles: 16,
            lifetime_min: 0.4,
            lifetime_max: 0.4,
            gravity: [0.0, -5.0, 0.0],
            ..Default::default()
        })
        .unwrap();
    let mut pool = vec![GpuParticle::default(); 16];
    let spawned = sim.step_cpu(0.05, &mut pool);
    assert_eq!(spawned, 5);
    let y0 = pool[0].pos_age[1];
    let alive_mid = sim.step_cpu(0.1, &mut pool);
    assert!(alive_mid >= 5);
    assert!(pool[0].pos_age[3] > 0.0);
    assert!(pool[0].pos_age[1] != y0);

    let mut cfg = sim.emitter_config(eid).unwrap().clone();
    cfg.enabled = false;
    assert!(sim.set_emitter_config(eid, cfg));
    assert_eq!(sim.step_cpu(1.0, &mut pool), 0);
}

// ---------------------------------------------------------------------------
// 5. glTF animation blending, layers, masks, crossfade & morph import (B-150, B-158)
// ---------------------------------------------------------------------------

#[cfg(feature = "format-gltf")]
mod gltf_s17 {
    use super::*;
    use glam::Quat;
    use quick3d::formats::{
        blend_trs, blend_trs_additive, blend_trs_with_mode, load_gltf_slice, nlerp_quat,
        slerp_quat, AnimationBlendMode, AnimationCrossfade, AnimationLayer, GltfAnimationChannel,
        GltfAnimationClip, GltfAnimationPath, GltfAnimationPlayer, GltfAnimationSampler,
        GltfInterpolation, RotationBlendMode, TrsTransform,
    };
    use quick3d::scenegraph::{SceneGraph, SceneGraphNode};

    fn make_clip(
        name: &str,
        node: usize,
        translation: [f32; 3],
        rotation: Quat,
        scale: [f32; 3],
        end_time: f32,
    ) -> GltfAnimationClip {
        GltfAnimationClip {
            name: name.to_string(),
            channels: vec![
                GltfAnimationChannel {
                    sampler: 0,
                    node: Some(node),
                    path: GltfAnimationPath::Translation,
                },
                GltfAnimationChannel {
                    sampler: 1,
                    node: Some(node),
                    path: GltfAnimationPath::Rotation,
                },
                GltfAnimationChannel {
                    sampler: 2,
                    node: Some(node),
                    path: GltfAnimationPath::Scale,
                },
            ],
            samplers: vec![
                GltfAnimationSampler {
                    times: vec![0.0, end_time],
                    values: vec![
                        translation[0],
                        translation[1],
                        translation[2],
                        translation[0],
                        translation[1],
                        translation[2],
                    ],
                    component_count: 3,
                    interpolation: GltfInterpolation::Linear,
                },
                GltfAnimationSampler {
                    times: vec![0.0, end_time],
                    values: vec![
                        rotation.x, rotation.y, rotation.z, rotation.w, rotation.x, rotation.y,
                        rotation.z, rotation.w,
                    ],
                    component_count: 4,
                    interpolation: GltfInterpolation::Linear,
                },
                GltfAnimationSampler {
                    times: vec![0.0, end_time],
                    values: vec![
                        scale[0], scale[1], scale[2], scale[0], scale[1], scale[2],
                    ],
                    component_count: 3,
                    interpolation: GltfInterpolation::Linear,
                },
            ],
        }
    }

    fn base64_encode(bytes: &[u8]) -> String {
        const TABLE: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
        for chunk in bytes.chunks(3) {
            let b0 = chunk[0] as u32;
            let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
            let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
            let triple = (b0 << 16) | (b1 << 8) | b2;
            out.push(TABLE[((triple >> 18) & 0x3F) as usize] as char);
            out.push(TABLE[((triple >> 12) & 0x3F) as usize] as char);
            if chunk.len() > 1 {
                out.push(TABLE[((triple >> 6) & 0x3F) as usize] as char);
            } else {
                out.push('=');
            }
            if chunk.len() > 2 {
                out.push(TABLE[(triple & 0x3F) as usize] as char);
            } else {
                out.push('=');
            }
        }
        out
    }

    #[test]
    fn anim_quat_shortest_path_and_trs_blending() {
        let a = Quat::from_rotation_y(0.2);
        let b = -Quat::from_rotation_y(0.6); // antipodal hemisphere

        assert!(a.dot(b) < 0.0);
        let mid_slerp = slerp_quat(a, b, 0.5);
        let mid_nlerp = nlerp_quat(a, b, 0.5);
        let expected = Quat::from_rotation_y(0.4);
        assert!(mid_slerp.dot(expected).abs() > 0.9999);
        assert!(mid_nlerp.dot(expected).abs() > 0.9999);

        let ta = TrsTransform::new(Vec3::ZERO, a, Vec3::ONE);
        let tb = TrsTransform::new(Vec3::new(10.0, 0.0, 0.0), b, Vec3::splat(3.0));
        let blended = blend_trs(ta, tb, 0.5);
        assert!((blended.translation - Vec3::new(5.0, 0.0, 0.0)).length() < 1e-5);
        assert!((blended.scale - Vec3::splat(2.0)).length() < 1e-5);
        assert!(blended.rotation.dot(expected).abs() > 0.9999);

        let blended_nlerp = blend_trs_with_mode(ta, tb, 0.5, RotationBlendMode::Nlerp);
        assert!(blended_nlerp.rotation.dot(expected).abs() > 0.9999);

        // Additive blending with zero weight or delta == ref preserves base pose.
        let ref_pose = TrsTransform::new(Vec3::ZERO, Quat::IDENTITY, Vec3::ONE);
        let delta_pose = TrsTransform::new(
            Vec3::new(2.0, 4.0, 0.0),
            Quat::from_rotation_y(0.4),
            Vec3::new(1.5, 1.0, 1.0),
        );
        assert_eq!(blend_trs_additive(ta, delta_pose, ref_pose, 0.0), ta);
        assert_eq!(blend_trs_additive(ta, ref_pose, ref_pose, 1.0), ta);
        let added = blend_trs_additive(ta, delta_pose, ref_pose, 0.5);
        assert!((added.translation - Vec3::new(1.0, 2.0, 0.0)).length() < 1e-5);
        assert!((added.scale - Vec3::new(1.25, 1.0, 1.0)).length() < 1e-5);
        assert!(added.rotation.dot(Quat::from_rotation_y(0.4)).abs() > 0.999);
    }

    #[test]
    fn anim_crossfade_layers_masks_and_blend_two_clips() {
        let mut graph = SceneGraph::new();
        let root = graph.add_root(SceneGraphNode::new("root"));
        let upper = graph.add_child(root, SceneGraphNode::new("upper"));
        let lower = graph.add_child(root, SceneGraphNode::new("lower"));

        let clip_a = make_clip("idle", upper, [0.0, 0.0, 0.0], Quat::IDENTITY, [1.0; 3], 2.0);
        let clip_b = make_clip(
            "run",
            upper,
            [10.0, 0.0, 0.0],
            Quat::from_rotation_y(0.8),
            [2.0; 3],
            2.0,
        );
        // Layer clip moves both upper and lower nodes, but we'll mask it to `upper` only.
        let mut clip_layer =
            make_clip("wave", upper, [0.0, 6.0, 0.0], Quat::IDENTITY, [1.0; 3], 2.0);
        clip_layer.channels.push(GltfAnimationChannel {
            sampler: 3,
            node: Some(lower),
            path: GltfAnimationPath::Translation,
        });
        clip_layer.samplers.push(GltfAnimationSampler {
            times: vec![0.0, 2.0],
            values: vec![99.0, 99.0, 99.0, 99.0, 99.0, 99.0],
            component_count: 3,
            interpolation: GltfInterpolation::Linear,
        });

        let mut player = GltfAnimationPlayer::from_clips(vec![clip_a, clip_b, clip_layer]);
        assert!(!player.crossfade_to(99, 1.0, true));
        assert!(!player.crossfade_to(1, f32::NAN, true));

        let cf_zero = AnimationCrossfade {
            from_clip: 0,
            from_time: 0.0,
            from_looping: true,
            from_speed: 1.0,
            to_clip: 1,
            to_time: 0.0,
            to_looping: true,
            duration: 0.0,
            elapsed: 0.0,
        };
        assert_eq!(cf_zero.progress(), 1.0);

        // Timed crossfade halfway from idle -> run.
        assert!(player.crossfade_to(1, 1.0, true));
        assert!(player.is_crossfading());
        player.update(0.5);
        assert!(approx_eq(player.crossfade_progress(), 0.5, 1e-5));
        player.apply(&mut graph);
        assert!(approx_eq(
            graph.node(upper).unwrap().local_translation.x,
            5.0,
            1e-4
        ));
        // Finish crossfade -> switches to clip 1.
        player.update(0.5);
        assert!(!player.is_crossfading());
        assert_eq!(player.current_clip(), Some("run"));

        // Masked override layer affects `upper` only; `lower` stays at origin.
        let layer = AnimationLayer::new(2, 0.5, AnimationBlendMode::Override)
            .with_mask([upper])
            .with_looping(true)
            .with_speed(1.0);
        assert!(layer.allows_node(upper));
        assert!(!layer.allows_node(lower));
        let idx = player.add_layer(layer);
        player.apply(&mut graph);
        assert!(approx_eq(
            graph.node(upper).unwrap().local_translation.y,
            3.0,
            1e-4
        ));
        assert!(approx_eq(
            graph.node(lower).unwrap().local_translation.x,
            0.0,
            1e-4
        ));

        assert!(player.set_layer_weight(idx, 1.0));
        player.apply(&mut graph);
        assert!(approx_eq(
            graph.node(upper).unwrap().local_translation.y,
            6.0,
            1e-4
        ));

        // Direct blend_two_clips call on arbitrary graph.
        player.clear_layers();
        assert_eq!(player.blend_two_clips(0, 0.0, 1, 0.0, 0.25, &mut graph), 1);
        assert!(approx_eq(
            graph.node(upper).unwrap().local_translation.x,
            2.5,
            1e-4
        ));

        // Bool slice mask helper.
        let sliced = AnimationLayer::new(2, 1.0, AnimationBlendMode::Additive)
            .with_mask_slice(&[false, true, false])
            .with_reference_time(0.5);
        assert!(sliced.allows_node(1));
        assert!(!sliced.allows_node(0));
        assert!(approx_eq(sliced.reference_time, 0.5, 1e-6));
    }

    #[test]
    fn gltf_morph_target_import_evaluation_and_weight_animation() {
        let mut bin = Vec::<u8>::new();
        let push_f32s = |buf: &mut Vec<u8>, vals: &[f32]| -> (usize, usize) {
            let offset = buf.len();
            for &v in vals {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            (offset, buf.len() - offset)
        };

        // Base triangle positions & normals (3 vertices).
        let (pos_off, pos_len) = push_f32s(
            &mut bin,
            &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        );
        let (norm_off, norm_len) = push_f32s(
            &mut bin,
            &[0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
        );
        // Morph target 0: +X shift on all vertices, tilt normal +X.
        let (mt0_pos_off, mt0_pos_len) = push_f32s(
            &mut bin,
            &[1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        );
        let (mt0_norm_off, mt0_norm_len) = push_f32s(
            &mut bin,
            &[1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        );
        // Morph target 1: +Y shift on vertex 2 only.
        let (mt1_pos_off, mt1_pos_len) = push_f32s(
            &mut bin,
            &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0],
        );
        // Morph weight animation: 2 keys at t=0 and t=1, 2 weights per key (scalar accessor).
        let (t_off, t_len) = push_f32s(&mut bin, &[0.0, 1.0]);
        let (w_off, w_len) = push_f32s(&mut bin, &[0.0, 1.0, 1.0, 0.0]);

        let uri = format!("data:application/octet-stream;base64,{}", base64_encode(&bin));
        let json = format!(
            r#"{{
                "asset": {{ "version": "2.0" }},
                "buffers": [{{ "uri": "{uri}", "byteLength": {total} }}],
                "bufferViews": [
                    {{ "buffer": 0, "byteOffset": {pos_off}, "byteLength": {pos_len} }},
                    {{ "buffer": 0, "byteOffset": {norm_off}, "byteLength": {norm_len} }},
                    {{ "buffer": 0, "byteOffset": {mt0_pos_off}, "byteLength": {mt0_pos_len} }},
                    {{ "buffer": 0, "byteOffset": {mt0_norm_off}, "byteLength": {mt0_norm_len} }},
                    {{ "buffer": 0, "byteOffset": {mt1_pos_off}, "byteLength": {mt1_pos_len} }},
                    {{ "buffer": 0, "byteOffset": {t_off}, "byteLength": {t_len} }},
                    {{ "buffer": 0, "byteOffset": {w_off}, "byteLength": {w_len} }}
                ],
                "accessors": [
                    {{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0] }},
                    {{ "bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3" }},
                    {{ "bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC3" }},
                    {{ "bufferView": 3, "componentType": 5126, "count": 3, "type": "VEC3" }},
                    {{ "bufferView": 4, "componentType": 5126, "count": 3, "type": "VEC3" }},
                    {{ "bufferView": 5, "componentType": 5126, "count": 2, "type": "SCALAR", "min": [0.0], "max": [1.0] }},
                    {{ "bufferView": 6, "componentType": 5126, "count": 4, "type": "SCALAR" }}
                ],
                "meshes": [{{
                    "weights": [0.25, 0.5],
                    "primitives": [{{
                        "attributes": {{ "POSITION": 0, "NORMAL": 1 }},
                        "targets": [
                            {{ "POSITION": 2, "NORMAL": 3 }},
                            {{ "POSITION": 4 }}
                        ]
                    }}]
                }}],
                "nodes": [{{ "name": "morph_node", "mesh": 0 }}],
                "scenes": [{{ "nodes": [0] }}],
                "scene": 0,
                "animations": [{{
                    "name": "blend_anim",
                    "samplers": [{{ "input": 5, "output": 6, "interpolation": "LINEAR" }}],
                    "channels": [{{ "sampler": 0, "target": {{ "node": 0, "path": "weights" }} }}]
                }}]
            }}"#,
            total = bin.len()
        );

        let model = load_gltf_slice(json.as_bytes()).expect("morph glTF should import");
        let targets = model.mesh_morph_targets(0);
        assert_eq!(targets.len(), 2);
        assert_eq!(targets[0].name, "morph_target_0");
        assert_eq!(targets[1].name, "morph_target_1");
        assert_eq!(model.mesh_morph_weights(0), &[0.25, 0.5]);

        // Zero weights recover base mesh.
        let base_eval = model.evaluate_morph_mesh(0, &[0.0, 0.0]).unwrap();
        assert_eq!(base_eval, model.scene.meshes[0].vertices);

        // Evaluate default weights and verify superposition + normal renormalization.
        let default_eval = model.evaluate_morph_mesh(0, model.mesh_morph_weights(0)).unwrap();
        assert!(approx_eq(default_eval[2].position[0], 0.25, 1e-5));
        assert!(approx_eq(default_eval[2].position[1], 2.0, 1e-5));
        let expected_n = Vec3::new(0.25, 0.0, 1.0).normalize();
        assert!((Vec3::from(default_eval[0].normal) - expected_n).length() < 1e-5);

        // Animation player evaluates weight channel at midpoint t=0.5 -> [0.5, 0.5].
        let node_id = model.nodes[0].expect("morph_node id");
        let mut player = GltfAnimationPlayer::new(&model);
        player.seek(0.5);
        let animated = player.evaluate_morph_weights();
        let w_mid = animated.get(&node_id).expect("node morph weights");
        assert_eq!(w_mid.len(), 2);
        assert!(approx_eq(w_mid[0], 0.5, 1e-5));
        assert!(approx_eq(w_mid[1], 0.5, 1e-5));

        // Manual override getter/setter/clear.
        player.set_morph_weights(node_id, vec![0.8, 0.2]);
        assert_eq!(player.morph_weights(node_id), Some([0.8, 0.2].as_slice()));
        player.clear_morph_weights();
        assert_eq!(player.morph_weights(node_id), None);
    }
}
