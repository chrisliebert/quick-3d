// Copyright(C) 2016-2026 Chris Liebert

use super::*;
use std::cell::RefCell;
use glam::Mat3;
use crate::common::{Material, Vertex8f32};

#[test]
fn test_push_constants_within_vulkan_128_byte_guarantee() {
    assert_eq!(std::mem::size_of::<PushConstants>(), 128);
    let non_uniform = Mat4::from_scale(Vec3::new(2.0, 4.0, 0.5));
    let cols = compute_normal_matrix_cols(non_uniform);
    assert!((cols[0][0] - 0.5).abs() < 1e-6);
    assert!((cols[1][1] - 0.25).abs() < 1e-6);
    assert!((cols[2][2] - 2.0).abs() < 1e-6);
    assert_ne!(
        hash_spirv_words(&[0x0723_0203, 1, 2, 3]),
        hash_spirv_words(&[0x0723_0203, 1, 2, 4])
    );
}

#[test]
fn test_gpu_skin_influence_layout_and_packing() {
    use crate::common::{skin_vertex, VertexSkinInfluence, MAX_SKIN_JOINTS};

    assert_eq!(std::mem::size_of::<GpuSkinInfluence>(), 32);
    assert_eq!(std::mem::align_of::<GpuSkinInfluence>(), 4);

    let src = [
        VertexSkinInfluence {
            joints: [0, 2, 1, 3],
            weights: [0.5, 0.25, 0.25, 0.0],
        },
        VertexSkinInfluence::default(),
    ];
    let packed = pack_skin_influences(&src);
    assert_eq!(packed.len(), 2);
    assert_eq!(packed[0].joints, [0, 2, 1, 3]);
    assert_eq!(packed[0].weights, [0.5, 0.25, 0.25, 0.0]);
    assert_eq!(packed[1].joints, [0, 0, 0, 0]);
    assert_eq!(packed[1].weights, [1.0, 0.0, 0.0, 0.0]);

    // Empty palette produces one identity-padded MAX_SKIN_JOINTS block.
    let (empty_pal, empty_counts) = pack_skin_palettes(&[]);
    assert_eq!(empty_pal.len(), MAX_SKIN_JOINTS);
    assert!(empty_counts.is_empty());
    assert_eq!(empty_pal[0], Mat4::IDENTITY.to_cols_array_2d());
    assert_eq!(empty_pal[MAX_SKIN_JOINTS - 1], Mat4::IDENTITY.to_cols_array_2d());

    // Non-empty palette packs matrices and pads trailing entries with identity.
    let j0 = Mat4::from_translation(Vec3::new(1.0, 2.0, 3.0));
    let j1 = Mat4::from_rotation_z(std::f32::consts::FRAC_PI_2);
    let (pal, counts) = pack_skin_palettes(&[vec![j0, j1]]);
    assert_eq!(counts, vec![2]);
    assert_eq!(pal.len(), MAX_SKIN_JOINTS);
    assert_eq!(pal[0], j0.to_cols_array_2d());
    assert_eq!(pal[1], j1.to_cols_array_2d());
    assert_eq!(pal[2], Mat4::IDENTITY.to_cols_array_2d());

    // Packed layout agrees identically with CPU reference skinning math.
    let palette = [j0, j1];
    let (ref_pos, ref_norm) = skin_vertex(
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        src[0].joints,
        src[0].weights,
        &palette,
    );
    let mut blended = Mat4::ZERO;
    let mut wsum = 0.0f32;
    for i in 0..4 {
        let w = packed[0].weights[i];
        let j = packed[0].joints[i] as usize;
        if w > 0.0 && j < counts[0] as usize {
            blended += Mat4::from_cols_array_2d(&pal[j]) * w;
            wsum += w;
        }
    }
    let skin_mat = blended * (1.0 / wsum);
    let gpu_pos = (skin_mat * glam::Vec4::new(0.0, 1.0, 0.0, 1.0)).truncate();
    let gpu_norm = (Mat3::from_mat4(skin_mat) * Vec3::new(1.0, 0.0, 0.0)).normalize();
    assert!((gpu_pos - Vec3::from(ref_pos)).length() < 1e-5);
    assert!((gpu_norm - Vec3::from(ref_norm)).length() < 1e-5);
}

#[test]
fn test_encode_skin_push_cols_fallback_and_offsets() {
    let base = compute_normal_matrix_cols(Mat4::IDENTITY);
    let unskinned = encode_skin_push_cols(base, None);
    assert_eq!(unskinned[0][3], 0.0);
    assert_eq!(unskinned[1][3], 0.0);
    assert_eq!(unskinned[2][3], 0.0);

    // Shared buffer mesh starting at vertex 1234 with influences at offset 500.
    let shared = encode_skin_push_cols(base, Some((128, 500, 1234, 24)));
    assert_eq!(shared[0][3], 129.0);
    assert_eq!(shared[1][3], -734.0);
    assert_eq!(shared[2][3], 24.0);
    // Simulate shader index math for local vertex 7:
    let gl_vertex_index = 1234i32 + 7;
    assert_eq!(shared[1][3] as i32 + gl_vertex_index, 507);
    // Normal xyz columns remain untouched.
    assert_eq!(shared[0][0], 1.0);
    assert_eq!(shared[1][1], 1.0);
    assert_eq!(shared[2][2], 1.0);
}

#[test]
fn test_classify_swapchain_extent() {
    let ext = vk::Extent2D {
        width: 1280,
        height: 720,
    };
    assert_eq!(
        classify_swapchain_extent(false, ext, 0, 720),
        SwapchainExtentAction::SkipZero
    );
    assert_eq!(
        classify_swapchain_extent(true, ext, 1280, 0),
        SwapchainExtentAction::SkipZero
    );
    assert_eq!(
        classify_swapchain_extent(false, ext, 0, 0),
        SwapchainExtentAction::SkipZero
    );
    assert_eq!(
        classify_swapchain_extent(false, ext, 1280, 720),
        SwapchainExtentAction::Keep
    );
    assert_eq!(
        classify_swapchain_extent(true, ext, 1280, 720),
        SwapchainExtentAction::Recreate(1280, 720)
    );
    assert_eq!(
        classify_swapchain_extent(false, ext, 800, 600),
        SwapchainExtentAction::Recreate(800, 600)
    );
}

#[test]
fn test_slot_table_generations_and_mesh_index_validation() {
    let mut slots = SlotTable::new(2);
    assert_eq!(slots.alive_count(), 2);
    assert_eq!(slots.validate(0, 0), Some(0));
    assert_eq!(slots.validate(0, 1), None);

    assert_eq!(slots.free_slot(0, 0), Some(0));
    assert_eq!(slots.alive_count(), 1);
    assert_eq!(slots.validate(0, 0), None);
    assert_eq!(slots.free_slot(0, 0), None);

    let (idx, gen, reused) = slots.alloc();
    assert!(reused);
    assert_eq!(idx, 0);
    assert_eq!(gen, 1);
    assert_eq!(slots.validate(0, 1), Some(0));
    assert_eq!(slots.validate(0, 0), None);

    let good_mesh = Mesh {
        name: "tri".to_string(),
        vertices: vec![
            Vertex8f32::from_f64(0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
            Vertex8f32::from_f64(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0),
            Vertex8f32::from_f64(0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0),
        ],
        indices: vec![0, 1, 2],
        lods: Vec::new(),
        material_index: 0,
        radius: 1.0,
        center: [0.0, 0.0, 0.0],
        matrix: RefCell::new(Mat4::IDENTITY),
    };
    assert!(validate_mesh_indices(&good_mesh).is_ok());

    let mut bad_mesh = good_mesh;
    bad_mesh.indices.push(3);
    assert!(validate_mesh_indices(&bad_mesh).is_err());
}

#[test]
fn test_overlay_batch_and_spirv_valid() {
    let vert_words = bytes_to_spirv_words(OVERLAY_VERT_SPV).expect("overlay.vert.spv");
    let frag_words = bytes_to_spirv_words(OVERLAY_FRAG_SPV).expect("overlay.frag.spv");
    assert_eq!(vert_words.first().copied(), Some(0x0723_0203));
    assert_eq!(frag_words.first().copied(), Some(0x0723_0203));

    let mut batch = OverlayBatch::new();
    assert!(batch.is_empty());
    batch.add_grid(2, 1.0, [0.5, 0.5, 0.5, 1.0]);
    assert_eq!(batch.depth_lines.len(), 20);
    batch.add_axis_gizmo(Vec3::ZERO, 1.5);
    assert_eq!(batch.gizmo_lines.len(), 6);
    let tri_mesh = Mesh {
        name: "tri".to_string(),
        vertices: vec![
            Vertex8f32::from_f64(0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
            Vertex8f32::from_f64(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0),
            Vertex8f32::from_f64(0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0),
        ],
        indices: vec![0, 1, 2],
        lods: Vec::new(),
        material_index: 0,
        radius: 1.0,
        center: [0.0, 0.0, 0.0],
        matrix: RefCell::new(Mat4::IDENTITY),
    };
    batch.add_mesh_wireframe(&tri_mesh, Mat4::IDENTITY, [1.0, 0.7, 0.1, 1.0]);
    assert_eq!(batch.depth_lines.len(), 26);
    assert_eq!(std::mem::size_of::<OverlayVertex>(), 28);
    batch.push_gizmo_tri(Vec3::ZERO, Vec3::X, Vec3::Y, [1.0, 0.0, 0.0, 0.8]);
    assert_eq!(batch.total_vertices(), 35);
}

#[test]
fn test_pbr_uniforms_and_camera_pos_extraction() {
    assert_eq!(std::mem::size_of::<MaterialUniforms>(), 144);
    assert_eq!(std::mem::size_of::<LightUniforms>(), 64);
    assert_eq!(
        std::mem::size_of::<LocalShadowUniforms>(),
        32 + 64 + 6 * 64
    );
    assert_eq!(
        std::mem::size_of::<DirectionalLightUniforms>(),
        32
    );
    assert_eq!(
        std::mem::size_of::<FrameUniforms>(),
        336 + 64 * MAX_SHADOW_CASCADES + 16 + 16
            + (32 + 64 + 6 * 64) * MAX_LOCAL_SHADOW_LIGHTS
            + 16 + 32 * MAX_DIRECTIONAL_LIGHTS
            + 32 + 16 + 16
    );
    assert!(
        std::mem::size_of::<FrameUniforms>() < 16384,
        "FrameUniforms must remain under Vulkan's 16 KiB minimum maxUniformBufferRange"
    );
    let camera =
        crate::camera::Camera::look_at(1280.0, 720.0, Vec3::new(0.0, 2.0, 6.0), Vec3::ZERO);
    let inv = reflection_inv_view_proj(&camera.projection_matrix, &camera.modelview_matrix);
    let view_proj = vulkan_clip_matrix()
        * Mat4::from_cols_array_2d(&camera.projection_matrix)
        * Mat4::from_cols_array_2d(&camera.modelview_matrix);
    let reconstructed = view_proj * inv;
    assert!((reconstructed.w_axis.w - 1.0).abs() < 1e-3);
    let view = Mat4::look_at_rh(Vec3::new(3.0, 4.0, 5.0), Vec3::ZERO, Vec3::Y);
    let cam_pos = extract_camera_world_pos(&view.to_cols_array_2d());
    assert!((cam_pos[0] - 3.0).abs() < 1e-4);
    assert!((cam_pos[1] - 4.0).abs() < 1e-4);
    assert!((cam_pos[2] - 5.0).abs() < 1e-4);
}

#[test]
fn test_directional_light_table_and_primary_selection() {
    let mut table = DirectionalLightTable::with_default_sun();
    assert_eq!(table.len(), 1);
    assert!(!table.is_empty());

    let mut packed = [DirectionalLightUniforms::default(); MAX_DIRECTIONAL_LIGHTS];
    let (count, primary, dir) = table.pack(&mut packed);
    assert_eq!(count, 1);
    assert_eq!(primary, 0);
    assert!((dir - DEFAULT_SUN_POSITION.normalize()).length() < 1e-5);
    assert_eq!(packed[0].color[0..3], DEFAULT_SUN_COLOR);
    assert_eq!(packed[0].color[3], DEFAULT_SUN_INTENSITY);

    // Fill to MAX_DIRECTIONAL_LIGHTS and verify overflow returns None.
    let fill = DirectionalLight::new(Vec3::new(-1.0, 0.5, 0.0), [0.4, 0.6, 1.0], 0.5, false);
    assert_eq!(table.add(fill), Some(1));
    assert_eq!(table.add(fill), Some(2));
    assert_eq!(table.add(fill), Some(3));
    assert_eq!(table.add(fill), None);
    assert_eq!(table.len(), MAX_DIRECTIONAL_LIGHTS);

    // Remove the default sun (slot 0) and promote slot 2 to shadow caster.
    assert!(table.remove(0));
    assert!(!table.remove(0));
    let moon = DirectionalLight::new(Vec3::new(0.0, 1.0, -1.0), [0.7, 0.8, 1.0], 0.8, true);
    assert!(table.set(2, moon));
    let (count2, primary2, dir2) = table.pack(&mut packed);
    assert_eq!(count2, 3);
    assert_eq!(primary2, 1); // packed index for slot 2 (slots 1, 2, 3)
    assert!((dir2 - Vec3::new(0.0, 1.0, -1.0).normalize()).length() < 1e-5);
}

#[test]
fn test_light_table_bookkeeping_and_uniform_layout() {
    let mut table = LightTable::with_capacity(MAX_LIGHTS);
    assert!(table.is_empty());
    assert!(!table.remove(0));

    let a = table
        .add(Light::point(
            Vec3::new(1.0, 2.0, 3.0),
            [1.0, 0.5, 0.25],
            8.0,
            12.0,
        ))
        .unwrap();
    let b = table
        .add(Light::spot(
            Vec3::new(0.0, 5.0, 0.0),
            [0.2, 0.4, 1.0],
            20.0,
            25.0,
            Vec3::new(0.0, -1.0, 0.0),
            0.5,
            0.8,
        ))
        .unwrap();
    assert_ne!(a, b);
    assert_eq!(table.len(), 2);

    // Removing a light frees its slot for reuse; ids remain stable.
    assert!(table.remove(a));
    assert_eq!(table.len(), 1);
    assert!(!table.remove(a));
    let c = table
        .add(Light::point(Vec3::new(-1.0, 0.0, 0.0), [1.0; 3], 1.0, 5.0))
        .unwrap();
    assert_eq!(c, a);
    assert_eq!(table.len(), 2);

    assert!(table.set_transform(c, Vec3::new(4.0, 5.0, 6.0), Vec3::Z));
    let moved = table.get(c).unwrap();
    assert_eq!(moved.position, Vec3::new(4.0, 5.0, 6.0));

    // Fill to capacity; the next light beyond MAX_LIGHTS is rejected.
    while table.len() < MAX_LIGHTS {
        assert!(table.add(Light::default()).is_some());
    }
    assert!(table.add(Light::default()).is_none());
    assert_eq!(table.len(), MAX_LIGHTS);

    // Packing writes live lights densely and zero-fills the rest.
    let mut out = vec![LightUniforms::default(); MAX_LIGHTS];
    assert_eq!(table.pack(&mut out), MAX_LIGHTS);
    assert!(out.iter().all(|l| l.position[3] > 0.0));
    table.remove(b);
    table.remove(c);
    out[0].position[3] = 99.0;
    assert_eq!(table.pack(&mut out), MAX_LIGHTS - 2);
    assert_eq!(out[MAX_LIGHTS - 1].position[3], 0.0);
    assert!(out[..MAX_LIGHTS - 2].iter().all(|l| l.position[3] > 0.0));

    // Spot lights carry normalized direction, type flag and cone cosines.
    let spot = Light::spot(
        Vec3::ZERO,
        [1.0; 3],
        1.0,
        10.0,
        Vec3::new(0.0, -2.0, 0.0),
        0.5,
        0.8,
    )
    .uniforms();
    assert_eq!(spot.direction, [0.0, -1.0, 0.0, 1.0]);
    assert!((spot.spot[0] - 0.5f32.cos()).abs() < 1e-6);
    assert!((spot.spot[1] - 0.8f32.cos()).abs() < 1e-6);
    let point = Light::point(Vec3::ZERO, [1.0; 3], 1.0, 10.0).uniforms();
    assert_eq!(point.direction[3], 0.0);
}

#[test]
fn test_area_lights_rect_tube_encoding_and_culling() {
    // Octahedral direction round-trip across cardinal and diagonal axes.
    for v in [
        Vec3::X,
        Vec3::NEG_X,
        Vec3::Y,
        Vec3::NEG_Y,
        Vec3::Z,
        Vec3::NEG_Z,
        Vec3::new(1.0, 2.0, -3.0).normalize(),
        Vec3::new(-0.5, -0.7, -0.2).normalize(),
    ] {
        let enc = encode_octahedral_dir(v);
        let dec = decode_octahedral_dir(enc);
        assert!((dec - v).length() < 1e-5, "oct round-trip failed for {v:?}: {dec:?}");
    }

    // Rect area light packing & culling radius expansion.
    let rect = Light::rect(
        Vec3::new(0.0, 4.0, 0.0),
        [1.0, 0.9, 0.8],
        6.0,
        10.0,
        Vec3::NEG_Y,
        Vec3::X,
        4.0,
        2.0,
    );
    assert_eq!(rect.kind, LightType::Rect);
    let ru = rect.uniforms();
    assert_eq!(ru.direction[3], 2.0);
    assert!((ru.spot[0] - 2.0).abs() < 1e-6);
    assert!((ru.spot[1] - 1.0).abs() < 1e-6);
    let decoded_r = decode_octahedral_dir([ru.spot[2], ru.spot[3]]);
    assert!((decoded_r - Vec3::X).length() < 1e-5);
    assert!((light_culling_radius(&ru) - (10.0 + 2.0f32.hypot(1.0))).abs() < 1e-5);

    let (diff_pt, spec_pt) = rect_light_representative_points(
        Vec3::new(0.0, 4.0, 0.0),
        Vec3::NEG_Y,
        Vec3::X,
        2.0,
        1.0,
        Vec3::new(1.0, 0.0, 0.5),
        Vec3::Y,
    );
    assert!((diff_pt - Vec3::new(1.0, 4.0, 0.5)).length() < 1e-5);
    assert!((spec_pt - Vec3::new(1.0, 4.0, 0.5)).length() < 1e-5);

    // Tube area light packing & culling radius expansion.
    let tube = Light::tube(
        Vec3::new(0.0, 2.0, 0.0),
        [0.4, 0.8, 1.0],
        5.0,
        8.0,
        Vec3::X,
        6.0,
        0.25,
    );
    assert_eq!(tube.kind, LightType::Tube);
    let tu = tube.uniforms();
    assert_eq!(tu.direction[3], 3.0);
    assert!((tu.spot[0] - 3.0).abs() < 1e-6);
    assert!((tu.spot[1] - 0.25).abs() < 1e-6);
    assert!((light_culling_radius(&tu) - (8.0 + 3.0 + 0.25)).abs() < 1e-5);

    let (t_diff, t_spec_exact) = tube_light_representative_points(
        Vec3::new(0.0, 2.0, 0.0),
        Vec3::X,
        3.0,
        0.25,
        Vec3::new(1.5, 0.0, 0.0),
        Vec3::Y,
    );
    assert!((t_diff - Vec3::new(1.5, 2.0, 0.0)).length() < 1e-5);
    assert!((t_spec_exact - Vec3::new(1.5, 2.0, 0.0)).length() < 1e-5);
    let (_, t_spec_off) = tube_light_representative_points(
        Vec3::new(0.0, 2.0, 0.0),
        Vec3::X,
        3.0,
        0.25,
        Vec3::new(1.5, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.5).normalize(),
    );
    assert!(t_spec_off.z > 0.0 && (t_spec_off - Vec3::new(1.5, 2.0, 0.0)).length() <= 0.25 + 1e-4);
}

#[test]
fn test_decals_table_projection_blending_and_froxel_culling() {
    assert_eq!(std::mem::size_of::<DecalUniforms>(), 192);

    let mut table = DecalTable::with_capacity(MAX_DECALS);
    assert!(table.is_empty());

    let xform = Mat4::from_translation(Vec3::new(0.0, 0.0, -5.0))
        * Mat4::from_scale(Vec3::new(2.0, 2.0, 1.0));
    let desc = DecalDesc {
        transform: xform,
        albedo: [1.0, 0.0, 0.0, 0.8],
        roughness: 0.2,
        roughness_blend: 1.0,
        normal_strength: 0.5,
        blend_mode: DecalBlendMode::Alpha,
        edge_fade: 0.1,
        enabled: true,
    };
    let id = table.add(desc).expect("add decal");
    assert_eq!(table.len(), 1);

    let u = desc.uniforms();
    assert!((u.bounds[2] + 5.0).abs() < 1e-5);
    assert!(u.bounds[3] > 1.0);

    // Center projects to UV (0.5, 0.5); point outside unit cube returns None.
    let inv = Mat4::from_cols_array_2d(&u.inv_model);
    assert_eq!(
        project_point_to_decal(Vec3::new(0.0, 0.0, -5.0), &inv),
        Some([0.5, 0.5])
    );
    assert_eq!(
        project_point_to_decal(Vec3::new(5.0, 0.0, -5.0), &inv),
        None
    );

    // Alpha blend pulls surface toward decal red and target roughness.
    let (alb, rgh, w) = evaluate_decal_blend(
        [0.0, 1.0, 0.0],
        0.9,
        &desc,
        Vec3::new(0.0, 0.0, -5.0),
        Vec3::Z,
    );
    assert!((w - 0.8).abs() < 1e-4);
    assert!((alb[0] - 0.8).abs() < 1e-4);
    assert!((alb[1] - 0.2).abs() < 1e-4);
    assert!((rgh - (0.9 * 0.2 + 0.2 * 0.8)).abs() < 1e-4);

    // Back-facing surface receives zero weight.
    let (_, _, w_back) = evaluate_decal_blend(
        [0.0, 1.0, 0.0],
        0.9,
        &desc,
        Vec3::new(0.0, 0.0, -5.0),
        Vec3::NEG_Z,
    );
    assert_eq!(w_back, 0.0);

    // Froxel culling places the decal only in its depth slice.
    let camera = crate::camera::Camera::look_at(320.0, 180.0, Vec3::ZERO, Vec3::NEG_Z);
    let inv_vp = reflection_inv_view_proj(&camera.projection_matrix, &camera.modelview_matrix)
        .to_cols_array_2d();
    let mut packed = vec![DecalUniforms::default(); 1];
    let count = table.pack(&mut packed);
    assert_eq!(count, 1);
    let s_hit = crate::forward_plus::depth_to_cluster_slice(5.0, 0.1, 100.0, crate::forward_plus::Z_SLICES);
    let s_miss = crate::forward_plus::depth_to_cluster_slice(60.0, 0.1, 100.0, crate::forward_plus::Z_SLICES);
    let (cx, cy) = crate::forward_plus::tile_coord(160.0, 90.0);
    assert_eq!(
        crate::forward_plus::cull_froxel_decals(
            cx, cy, s_hit, 320, 180, 0.1, 100.0, &camera.modelview_matrix, &inv_vp, &packed, count
        ),
        vec![0]
    );
    assert!(
        crate::forward_plus::cull_froxel_decals(
            cx, cy, s_miss, 320, 180, 0.1, 100.0, &camera.modelview_matrix, &inv_vp, &packed, count
        )
        .is_empty()
    );

    // Transform update and removal work cleanly.
    let moved = Mat4::from_translation(Vec3::new(1.0, 2.0, -5.0));
    assert!(table.set_transform(id, moved));
    assert_eq!(table.get(id).unwrap().transform, moved);
    assert!(table.remove(id));
    assert!(!table.remove(id));
    assert!(table.is_empty());
}

#[test]
fn test_shadow_cascade_splits_and_matrices() {
    for count in 1..=MAX_SHADOW_CASCADES {
        let splits = shadow_cascade_splits(count);
        for i in 0..count {
            assert!(
                splits[i][1] > splits[i][0],
                "cascade {i} must have positive depth range"
            );
            if i > 0 {
                assert!((splits[i][0] - splits[i - 1][1]).abs() < 1e-4);
            }
        }
        assert!((splits[count - 1][1] - 120.0).abs() < 1e-3);
        for split in &splits[count..MAX_SHADOW_CASCADES] {
            assert_eq!(*split, [0.0, 0.0]);
        }
    }
    let camera =
        crate::camera::Camera::look_at(1280.0, 720.0, Vec3::new(0.0, 2.0, 6.0), Vec3::ZERO);
    let light_pos = Vec3::new(30.0, 60.0, 20.0);
    let m0 = fit_cascade_shadow_matrix(&camera, 0.1, 20.0, light_pos);
    let m1 = fit_cascade_shadow_matrix(&camera, 20.0, 60.0, light_pos);
    let m2 = fit_cascade_shadow_matrix(&camera, 60.0, 120.0, light_pos);
    assert_ne!(m0, m1);
    assert_ne!(m1, m2);
    // Each cascade is an invertible light-space transform; the near slice
    // resolves a smaller world radius per texel than the far slice.
    for m in [m0, m1, m2] {
        assert!(m.determinant().abs() > 1e-10);
    }
    let scale = |m: &Mat4| Vec3::new(m.col(0).length(), m.col(1).length(), m.col(2).length());
    assert!(scale(&m0).x > scale(&m2).x);
}

#[test]
fn test_fit_cascade_shadow_matrix_orthographic_stays_tight() {
    let mut camera = crate::camera::Camera::orthographic_size(480.0, 270.0, 6.2, 0.1, 100.0);
    camera.position = Vec3::new(7.2, 4.6, 11.2);
    camera.direction = (Vec3::new(1.0, 1.2, 1.4) - camera.position).normalize();
    let light_pos = Vec3::new(30.0, 60.0, 20.0);
    let m0 = fit_cascade_shadow_matrix(&camera, 0.1, 10.0, light_pos);
    let m2 = fit_cascade_shadow_matrix(&camera, 40.0, 120.0, light_pos);
    let scale_x = |m: &Mat4| m.col(0).length();
    // With ortho half-height 6.2, even a far cascade slice stays tight (radius ~40-50, not ~1500).
    assert!(scale_x(&m0) > 0.01 && scale_x(&m2) > 0.01);
    assert!(m2.determinant().abs() > 1e-10);
}

#[test]
fn test_reflection_probe_face_cameras_cover_all_axes() {
    let center = Vec3::new(1.0, 2.0, 3.0);
    let mut dirs = Vec::new();
    for (forward, up) in PROBE_FACE_DIRS {
        let cam = probe_face_camera(center, forward, up);
        assert!((cam.position - center).length() < 1e-6);
        assert!((cam.direction - forward).length() < 1e-6);
        // Right-handed basis: right = forward x up, all unit length.
        assert!((cam.right.length() - 1.0).abs() < 1e-4);
        assert!(cam.right.dot(cam.up).abs() < 1e-4);
        // View matrix maps the probe center to the origin.
        let view = Mat4::from_cols_array_2d(&cam.modelview_matrix);
        let origin = view.transform_point3(center);
        assert!(origin.length() < 1e-4);
        dirs.push(forward);
    }
    for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
        assert!(
            dirs.contains(&axis) && dirs.contains(&-axis),
            "missing {axis:?}"
        );
    }
    let id = ReflectionProbeId(7);
    assert_eq!(id.index(), 7);
}

#[test]
fn test_lod_selection_by_projected_size() {
    let base = (0u32, 300u32);
    let lods = vec![(300u32, 150u32), (450u32, 75u32)];
    // Near / large on screen: full resolution.
    assert_eq!(select_lod_range(base, &lods, 400.0), base);
    assert_eq!(select_lod_range(base, &lods, LOD0_MAX_SCREEN_PX), base);
    // Medium: first generated level.
    assert_eq!(select_lod_range(base, &lods, 50.0), lods[0]);
    // Tiny: coarsest level.
    assert_eq!(select_lod_range(base, &lods, 8.0), lods[1]);
    // No LODs or invalid input: base range.
    assert_eq!(select_lod_range(base, &[], 1.0), base);
    assert_eq!(select_lod_range(base, &lods, f32::NAN), base);
    // A single generated level is used for both thresholds.
    assert_eq!(select_lod_range(base, &lods[..1], 8.0), lods[0]);
    // Projection: a unit sphere at unit distance with a 90-degree FOV spans the viewport height.
    let px = projected_screen_diameter(1.0, 1.0, std::f32::consts::FRAC_PI_2, 720.0);
    assert!((px - 720.0).abs() < 1e-3);
    // Halving the distance roughly doubles the projected size.
    let far = projected_screen_diameter(0.25, 2.0, std::f32::consts::FRAC_PI_2, 720.0);
    let near = projected_screen_diameter(0.25, 1.0, std::f32::consts::FRAC_PI_2, 720.0);
    assert!(near > far * 1.9);
    // Distance never drops below the radius, so a point inside the sphere stays finite.
    assert!(projected_screen_diameter(1.0, 0.0, 1.0, 100.0).is_finite());
}

#[test]
fn test_plan_auto_batches_by_material_and_geometry() {
    // 8 meshes share material 0 (two geometry groups), 3 share material 1, 2 untextured.
    let mut items = Vec::new();
    for i in 0..8 {
        let geom = if i < 5 {
            (0u32, 30u32)
        } else {
            (100u32, 12u32)
        };
        items.push((i, Some(0), geom));
    }
    for i in 8..11 {
        items.push((i, Some(1), (200u32, 9u32)));
    }
    for i in 11..13 {
        items.push((i, None, (300u32, 3u32)));
    }
    let (batches, batched) = plan_auto_batches(&items, AUTO_BATCH_MIN_COUNT);
    assert_eq!(batches.len(), 1, "only material 0 reaches the minimum");
    assert_eq!(batches[0].material_index, Some(0));
    assert_eq!(batches[0].groups.len(), 2);
    assert_eq!(batches[0].groups[0], (0, 30, vec![0, 1, 2, 3, 4]));
    assert_eq!(batches[0].groups[1], (100, 12, vec![5, 6, 7]));
    assert_eq!(batched, vec![0, 1, 2, 3, 4, 5, 6, 7]);
    // Raising the threshold disables batching entirely.
    let (none, none_batched) = plan_auto_batches(&items, 9);
    assert!(none.is_empty() && none_batched.is_empty());
    // Lowering it batches material 1 as well, never untextured meshes by accident.
    let (two, _) = plan_auto_batches(&items, 3);
    assert_eq!(two.len(), 2);
    assert_eq!(two[1].material_index, Some(1));
}

#[test]
fn test_instance_data_layout() {
    assert_eq!(std::mem::size_of::<InstanceData>(), 64);
    let t = Mat4::from_translation(Vec3::new(1.0, 2.0, 3.0));
    let inst = InstanceData::from_mat4(t);
    assert_eq!(inst.model[3], [1.0, 2.0, 3.0, 1.0]);
}

#[test]
fn test_texture_color_space_formats_and_scene_planning() {
    assert_eq!(
        TextureColorSpace::Srgb.vk_format(),
        vk::Format::R8G8B8A8_SRGB
    );
    assert_eq!(
        TextureColorSpace::Linear.vk_format(),
        vk::Format::R8G8B8A8_UNORM
    );

    let mut mat = Material::new("pbr", [1.0, 1.0, 1.0], "albedo.png");
    mat.normal_texname = "normal.png".to_string();
    mat.roughness_texname = "rough.png".to_string();
    mat.metallic_texname = "metal.png".to_string();

    // Dual-use texture referenced as both albedo (sRGB) and roughness (Linear).
    let mut mat_dual = Material::new("dual", [1.0, 1.0, 1.0], "shared.png");
    mat_dual.roughness_texname = "shared.png".to_string();

    let mk_img = |name: &str| crate::common::ImageBlob {
        name: name.to_string(),
        image: Vec::new(),
    };
    let scene = Scene {
        materials: vec![mat, mat_dual],
        meshes: Vec::new(),
        images: vec![
            mk_img("albedo.png"),
            mk_img("normal.png"),
            mk_img("rough.png"),
            mk_img("metal.png"),
            mk_img("shared.png"),
            mk_img("unused.png"),
        ],
    };
    let decoded = vec![
        Some(DecodedRgba {
            width: 1,
            height: 1,
            pixels: vec![200, 100, 50, 255],
        }),
        Some(DecodedRgba {
            width: 1,
            height: 1,
            pixels: vec![128, 128, 255, 255],
        }),
        Some(DecodedRgba {
            width: 1,
            height: 1,
            pixels: vec![0, 128, 0, 255],
        }),
        Some(DecodedRgba {
            width: 1,
            height: 1,
            pixels: vec![0, 0, 255, 255],
        }),
        Some(DecodedRgba {
            width: 1,
            height: 1,
            pixels: vec![128, 128, 128, 255],
        }),
        Some(DecodedRgba {
            width: 1,
            height: 1,
            pixels: vec![10, 20, 30, 255],
        }),
    ];

    let (inputs, color_spaces, by_key, names) = plan_scene_texture_uploads(&scene, decoded);
    // slot 0 = white fallback, then albedo(1), normal(2), rough(3), metal(4), shared sRGB(5), shared Linear(6), unused sRGB(7)
    assert_eq!(inputs.len(), 8);
    assert_eq!(color_spaces.len(), 8);
    assert_eq!(names.len(), 8);
    assert_eq!(color_spaces[0], TextureColorSpace::Srgb);
    assert_eq!(
        color_spaces[by_key[&("albedo.png".to_string(), TextureColorSpace::Srgb)]],
        TextureColorSpace::Srgb
    );
    assert_eq!(
        color_spaces[by_key[&("normal.png".to_string(), TextureColorSpace::Linear)]],
        TextureColorSpace::Linear
    );
    assert_eq!(
        color_spaces[by_key[&("rough.png".to_string(), TextureColorSpace::Linear)]],
        TextureColorSpace::Linear
    );
    assert_eq!(
        color_spaces[by_key[&("metal.png".to_string(), TextureColorSpace::Linear)]],
        TextureColorSpace::Linear
    );
    let shared_srgb = by_key[&("shared.png".to_string(), TextureColorSpace::Srgb)];
    let shared_lin = by_key[&("shared.png".to_string(), TextureColorSpace::Linear)];
    assert_ne!(shared_srgb, shared_lin);
    assert_eq!(color_spaces[shared_srgb], TextureColorSpace::Srgb);
    assert_eq!(color_spaces[shared_lin], TextureColorSpace::Linear);
    assert_eq!(
        color_spaces[by_key[&("unused.png".to_string(), TextureColorSpace::Srgb)]],
        TextureColorSpace::Srgb
    );

    // Verify neutral normal map (128, 128, 255) decodes linearly to ~ (0, 0, 1).
    let nx = (128.0f32 / 255.0) * 2.0 - 1.0;
    let ny = (128.0f32 / 255.0) * 2.0 - 1.0;
    let nz = (255.0f32 / 255.0) * 2.0 - 1.0;
    assert!(nx.abs() < 0.01 && ny.abs() < 0.01 && (nz - 1.0).abs() < 0.01);
    // Contrast with sRGB-decoded value (~0.214 -> ~ -0.57 skew).
    let srgb_mid = ((0.50196f32 + 0.055) / 1.055).powf(2.4);
    assert!((srgb_mid * 2.0 - 1.0).abs() > 0.5);
}

#[test]
fn test_material_table_lifecycle_and_texture_fallback() {
    let tid_albedo = TextureId {
        index: 1,
        generation: 0,
    };
    let tid_normal = TextureId {
        index: 2,
        generation: 0,
    };
    let tid_rough = TextureId {
        index: 3,
        generation: 0,
    };
    let tid_metal = TextureId {
        index: 4,
        generation: 0,
    };

    let mut table = MaterialTable::from_initial(Vec::new());
    let desc = MaterialDesc {
        name: "hero".to_string(),
        diffuse: [0.9, 0.2, 0.1],
        albedo_texture: Some(tid_albedo),
        normal_texture: Some(tid_normal),
        roughness_texture: Some(tid_rough),
        metallic_texture: Some(tid_metal),
        height_texture: None,
        parallax_enabled: false,
        metallic_factor: 1.0,
        roughness_factor: 0.4,
        opacity: 0.8,
        alpha_mode: AlphaMode::Mask(0.5),
        double_sided: false,
        uv_scale: [2.0, 3.0],
        uv_offset: [0.1, 0.2],
        emissive_factor: [0.0, 0.0, 0.0],
        emissive_texture: None,
        ao_texture: None,
        unlit: false,
        clearcoat_factor: 0.0,
        clearcoat_roughness: 0.0,
        clearcoat_normal_texture: None,
        sheen_color: [0.0, 0.0, 0.0],
        sheen_roughness: 0.0,
        transmission_factor: 0.0,
        ior: crate::common::DEFAULT_IOR,
    };
    let (idx, gen, reused) = table.alloc(desc.clone());
    assert_eq!((idx, gen, reused), (0, 0, false));
    let mid = MaterialId {
        index: idx as u32,
        generation: gen,
    };
    assert_eq!(table.find_by_name("hero"), Some(mid));
    assert_eq!(table.validate(mid), Some(0));

    // Update in place.
    let mut updated = desc.clone();
    updated.metallic_factor = 0.75;
    updated.alpha_mode = AlphaMode::Blend;
    assert_eq!(table.update(mid, updated.clone()), Some(0));
    assert_eq!(table.get(0).unwrap().metallic_factor, 0.75);
    assert_eq!(table.get(0).unwrap().alpha_mode, AlphaMode::Blend);

    // Removing albedo marks cleared_albedo = true and leaves other maps intact.
    let touched = table.strip_texture(tid_albedo);
    assert_eq!(touched, vec![(0, true)]);
    let after_albedo = table.get(0).unwrap();
    assert_eq!(after_albedo.albedo_texture, None);
    assert_eq!(after_albedo.normal_texture, Some(tid_normal));

    // Removing non-albedo map marks cleared_albedo = false.
    let touched_n = table.strip_texture(tid_normal);
    assert_eq!(touched_n, vec![(0, false)]);
    assert_eq!(table.get(0).unwrap().normal_texture, None);
    assert_eq!(table.get(0).unwrap().metallic_texture, Some(tid_metal));

    // Remove and verify stale handle rejection + slot reuse with bumped generation.
    assert_eq!(table.remove(mid), Some(0));
    assert_eq!(table.validate(mid), None);
    assert_eq!(table.update(mid, desc.clone()), None);
    assert_eq!(table.remove(mid), None);
    assert_eq!(table.find_by_name("hero"), None);

    let (idx2, gen2, reused2) = table.alloc(MaterialDesc {
        name: "replacement".to_string(),
        ..Default::default()
    });
    assert_eq!((idx2, gen2, reused2), (0, 1, true));
    assert_eq!(table.validate(mid), None);

    // Verify ResolvedMaterial::to_uniforms packs PBR factors, UV transform, and flags.
    let resolved = ResolvedMaterial {
        diffuse: [0.5, 0.6, 0.7],
        albedo_slot: None,
        normal_slot: Some(2),
        roughness_slot: Some(3),
        metallic_slot: Some(4),
        height_slot: Some(5),
        emissive_slot: None,
        ao_slot: None,
        clearcoat_normal_slot: None,
        parallax_enabled: true,
        metallic_factor: 1.0,
        roughness_factor: 0.35,
        opacity: 0.9,
        alpha_mode: AlphaMode::Mask(0.45),
        double_sided: false,
        uv_scale: [2.0, 4.0],
        uv_offset: [0.25, -0.5],
        emissive_factor: [0.0, 0.0, 0.0],
        unlit: false,
        clearcoat_factor: 0.75,
        clearcoat_roughness: 0.12,
        sheen_color: [0.5, 0.25, 0.1],
        sheen_roughness: 0.6,
        transmission_factor: 0.4,
        ior: 1.52,
    };
    let u = resolved.to_uniforms();
    assert_eq!(u.pbr_params, [1.0, 0.35, 0.9, 0.45]);
    assert_eq!(u.uv_transform, [2.0, 4.0, 0.25, -0.5]);
    assert_eq!(u.map_flags, [0.0, 1.0, 1.0, 1.0]);
    assert_eq!(
        u.parallax_params,
        [1.0, crate::common::DEFAULT_PARALLAX_SCALE, 1.0, 0.0]
    );
    assert_eq!(u.clearcoat_params, [0.75, 0.12, 0.0, 0.0]);
    assert_eq!(u.sheen_params, [0.5, 0.25, 0.1, 0.6]);
    assert_eq!(u.transmission_params, [0.4, 1.52, 0.0, 0.0]);
    assert_eq!(resolved.to_material_diffuse(), [0.5, 0.6, 0.7, 0.0]);
}

#[test]
fn test_sampler_config_clamps_to_device_limits() {
    let default_cfg = SamplerConfig::default();
    assert_eq!(default_cfg.anisotropy, 16.0);
    assert_eq!(default_cfg.mip_lod_bias, 0.0);

    let clamped = SamplerConfig {
        anisotropy: 64.0,
        mip_lod_bias: -5.0,
    }
    .clamp_to_limits(true, 8.0, 2.0);
    assert_eq!(clamped.anisotropy, 8.0);
    assert_eq!(clamped.mip_lod_bias, -2.0);

    let unsupported = SamplerConfig {
        anisotropy: 16.0,
        mip_lod_bias: f32::NAN,
    }
    .clamp_to_limits(false, 16.0, 4.0);
    assert_eq!(unsupported.anisotropy, 1.0);
    assert_eq!(unsupported.mip_lod_bias, 0.0);

    let nan_aniso = SamplerConfig {
        anisotropy: f32::INFINITY,
        mip_lod_bias: 3.5,
    }
    .clamp_to_limits(true, 16.0, 2.0);
    assert_eq!(nan_aniso.anisotropy, 1.0);
    assert_eq!(nan_aniso.mip_lod_bias, 2.0);
}

#[test]
fn test_tonemap_modes_and_exposure() {
    assert_eq!(TonemapMode::None.as_shader_id(), 0.0);
    assert_eq!(TonemapMode::Aces.as_shader_id(), 1.0);
    assert_eq!(TonemapMode::Agx.as_shader_id(), 2.0);
    assert_eq!(TonemapMode::Reinhard.as_shader_id(), 3.0);

    let hdr = [2.0, 1.0, 0.5];
    let passthrough = apply_tonemap_rgb(hdr, 2.0, TonemapMode::None);
    assert_eq!(passthrough, [4.0, 2.0, 1.0]);

    for mode in [TonemapMode::Aces, TonemapMode::Agx, TonemapMode::Reinhard] {
        let mapped = apply_tonemap_rgb(hdr, 1.0, mode);
        let brighter = apply_tonemap_rgb(hdr, 2.0, mode);
        for c in 0..3 {
            assert!((0.0..=1.0).contains(&mapped[c]));
            assert!((0.0..=1.0).contains(&brighter[c]));
            assert!(brighter[c] >= mapped[c]);
        }
    }

    let reinhard_one = apply_tonemap_rgb([1.0, 1.0, 1.0], 1.0, TonemapMode::Reinhard);
    assert!((reinhard_one[0] - 0.5).abs() < 1e-6);
}

#[test]
fn test_compositor_chain_normalization_and_planning() {
    // Default chain runs lit → ssao → ssr → bloom → tonemap → ui in order.
    let chain = default_post_chain();
    assert_eq!(
        chain.iter().map(|n| n.pass).collect::<Vec<_>>(),
        vec![
            PostPass::Lit,
            PostPass::Ssao,
            PostPass::Ssr,
            PostPass::Bloom,
            PostPass::Tonemap,
            PostPass::Ui
        ]
    );
    assert!(chain.iter().all(|n| n.enabled));

    // `Lit` is mandatory: a disabled Lit node is re-enabled by normalization.
    let lit_off = vec![
        PassNode::new(PostPass::Lit).with_enabled(false),
        PassNode::new(PostPass::Ui),
    ];
    let norm_lit = normalize_post_chain(&lit_off);
    assert_eq!(norm_lit[0].pass, PostPass::Lit);
    assert!(norm_lit[0].enabled);

    // Normalization drops duplicates and prepends Lit when it is missing.
    let dup = vec![
        PassNode::new(PostPass::Tonemap),
        PassNode::new(PostPass::Tonemap),
        PassNode::new(PostPass::Ui),
    ];
    let norm = normalize_post_chain(&dup);
    assert_eq!(
        norm.iter().map(|n| n.pass).collect::<Vec<_>>(),
        vec![PostPass::Lit, PostPass::Tonemap, PostPass::Ui]
    );

    // Planning honours enabled flags and device state.
    let mut chain = default_post_chain();
    let plan = plan_post_passes(&chain, true, true, true);
    assert_eq!(
        plan,
        vec![
            PostPass::Lit,
            PostPass::Ssao,
            PostPass::Ssr,
            PostPass::Bloom,
            PostPass::Tonemap,
            PostPass::Ui
        ]
    );
    // Tonemap, Bloom, and SSAO require an HDR target; SSR requires reflections.
    let plan_no_hdr = plan_post_passes(&chain, false, true, true);
    assert!(!plan_no_hdr.contains(&PostPass::Tonemap));
    assert!(!plan_no_hdr.contains(&PostPass::Bloom));
    assert!(!plan_no_hdr.contains(&PostPass::Ssao));
    let plan_no_refl = plan_post_passes(&chain, true, true, false);
    assert!(!plan_no_refl.contains(&PostPass::Ssr));
    // Disabling a node keeps its position but removes it from the plan.
    chain[2] = chain[2].with_enabled(false); // Ssr
    let plan_disabled = plan_post_passes(&chain, true, true, true);
    assert_eq!(
        plan_disabled,
        vec![
            PostPass::Lit,
            PostPass::Ssao,
            PostPass::Bloom,
            PostPass::Tonemap,
            PostPass::Ui
        ]
    );

    // Name round-trip and unknown names.
    for pass in [
        PostPass::Lit,
        PostPass::Ssao,
        PostPass::Ssr,
        PostPass::Bloom,
        PostPass::Tonemap,
        PostPass::Ui,
    ] {
        assert_eq!(PostPass::from_name(pass.as_str()), Some(pass));
        assert!(
            is_post_pass_implemented(pass),
            "{pass:?} must be implemented after B-092"
        );
    }
    assert_eq!(PostPass::from_name("ao"), Some(PostPass::Ssao));
    assert_eq!(PostPass::from_name("nope"), None);
}

#[test]
fn test_bloom_config_mip_chain_and_threshold_math() {
    let cfg = BloomConfig::default();
    assert!(cfg.threshold > 0.0);
    assert!(cfg.intensity >= 0.0);
    assert_eq!(cfg.mip_levels, BLOOM_MIP_LEVELS);

    // Half-res level 0, halving per level, clamped to 1x1.
    assert_eq!(
        bloom_mip_chain(1280, 720, 5),
        vec![(640, 360), (320, 180), (160, 90), (80, 45), (40, 22)]
    );
    assert_eq!(bloom_mip_chain(0, 0, 0), vec![(1, 1)]);
    assert_eq!(bloom_mip_chain(4, 4, 99).len(), BLOOM_MIP_LEVELS);
    assert!(bloom_mip_chain(4, 4, 99).iter().all(|&(w, h)| w >= 1 && h >= 1));

    // Soft-knee luminance threshold: zero well below knee, monotonic above.
    assert_eq!(bloom_threshold_weight(0.0, 1.0, 0.5), 0.0);
    assert_eq!(bloom_threshold_weight(0.4, 1.0, 0.5), 0.0);
    assert_eq!(bloom_threshold_weight(f32::NAN, 1.0, 0.5), 0.0);
    let w_knee = bloom_threshold_weight(1.0, 1.0, 0.5);
    let w_mid = bloom_threshold_weight(1.5, 1.0, 0.5);
    let w_hi = bloom_threshold_weight(4.0, 1.0, 0.5);
    assert!(w_knee > 0.0 && w_knee < w_mid && w_mid < w_hi && w_hi <= 1.0);
}

#[test]
fn test_gaussian_kernel_weights_normalized_and_symmetric() {
    let w = gaussian_kernel_5_weights(2.0);
    let total = w[0] + 2.0 * (w[1] + w[2] + w[3] + w[4]);
    assert!((total - 1.0).abs() < 1e-5, "kernel sum was {total}");
    assert!(w[0] > w[1] && w[1] > w[2] && w[2] > w[3] && w[3] > w[4] && w[4] > 0.0);

    // Smaller sigma concentrates more energy at the center tap.
    let sharp = gaussian_kernel_5_weights(0.5);
    assert!(sharp[0] > w[0]);
    let sharp_total = sharp[0] + 2.0 * (sharp[1] + sharp[2] + sharp[3] + sharp[4]);
    assert!((sharp_total - 1.0).abs() < 1e-5);
}

#[test]
fn test_ssao_extent_and_hemisphere_kernel() {
    assert_eq!(ssao_extent(1280, 720), (640, 360));
    assert_eq!(ssao_extent(1281, 721), (641, 361));
    assert_eq!(ssao_extent(0, 0), (1, 1));

    let k = ssao_hemisphere_kernel(SSAO_KERNEL_SIZE);
    assert_eq!(k.len(), SSAO_KERNEL_SIZE);
    for s in &k {
        let v = Vec3::from_array(*s);
        assert!(v.z >= 0.0, "sample must lie in +Z hemisphere: {s:?}");
        let len = v.length();
        assert!(len > 0.0 && len <= 1.0001, "sample len out of range: {len}");
    }
    // Determinism + quadratic bias toward origin.
    assert_eq!(k, ssao_hemisphere_kernel(SSAO_KERNEL_SIZE));
    let first_len = Vec3::from_array(k[0]).length();
    let last_len = Vec3::from_array(k[SSAO_KERNEL_SIZE - 1]).length();
    assert!(first_len < last_len);
}

#[test]
fn test_gpu_cull_layouts_and_indirect_command_packing() {
    use crate::culling::*;

    assert_eq!(std::mem::size_of::<DrawIndexedIndirectCommand>(), 20);
    assert_eq!(std::mem::size_of::<GpuCullObject>(), 80);
    assert_eq!(std::mem::size_of::<GpuCullUniforms>(), 192);

    let cam = crate::camera::Camera::look_at(
        1280.0,
        720.0,
        Vec3::new(0.0, 0.0, 5.0),
        Vec3::ZERO,
    );
    let vp_gl = Mat4::from_cols_array_2d(&cam.projection_matrix)
        * Mat4::from_cols_array_2d(&cam.modelview_matrix);
    let planes = extract_frustum_planes_gl(&vp_gl);

    let (min_in, max_in, c_in, r_in) =
        compute_world_aabb_from_local_sphere(&Mat4::IDENTITY, Vec3::ZERO, 1.0);
    let (min_out, max_out, c_out, r_out) = compute_world_aabb_from_local_sphere(
        &Mat4::from_translation(Vec3::new(0.0, 0.0, 50.0)),
        Vec3::ZERO,
        1.0,
    );
    let objs = [
        GpuCullObject {
            sphere_center_radius: [c_in.x, c_in.y, c_in.z, r_in],
            aabb_min: [min_in.x, min_in.y, min_in.z, 0.0],
            aabb_max: [max_in.x, max_in.y, max_in.z, 0.0],
            draw_cmd: pack_indirect_command(36, 1, 0, 0, 0),
            batch_id: 0,
            batch_offset: 0,
            flags: 0,
        },
        GpuCullObject {
            sphere_center_radius: [c_out.x, c_out.y, c_out.z, r_out],
            aabb_min: [min_out.x, min_out.y, min_out.z, 0.0],
            aabb_max: [max_out.x, max_out.y, max_out.z, 0.0],
            draw_cmd: pack_indirect_command(36, 2, 36, 0, 1),
            batch_id: 0,
            batch_offset: 0,
            flags: 0,
        },
    ];
    let compacted = build_indirect_draw_commands(&objs, &planes);
    assert_eq!(compacted.len(), 1);
    assert_eq!(compacted[0], objs[0].draw_cmd);
    let inplace = build_indirect_draw_commands_inplace(&objs, &planes);
    assert_eq!(inplace.len(), 2);
    assert_eq!(inplace[0].instance_count, 1);
    assert_eq!(inplace[1].instance_count, 0);
}

#[test]
fn test_hiz_pyramid_math_and_occlusion() {
    use crate::culling::*;

    // Non-power-of-two odd dimensions
    assert_eq!(hiz_mip_dimensions(1280, 720, 0), (1280, 720));
    assert_eq!(hiz_mip_dimensions(1280, 720, 1), (640, 360));
    assert_eq!(hiz_mip_dimensions(5, 3, 1), (2, 1));
    assert_eq!(hiz_mip_dimensions(5, 3, 2), (1, 1));
    assert_eq!(hiz_mip_count(1, 1), 1);
    assert_eq!(hiz_mip_count(5, 3), 3);
    assert_eq!(hiz_mip_chain(5, 3), vec![(5, 3), (2, 1), (1, 1)]);

    // Odd 3x3 depth buffer: MAX must include rightmost column (0.95) and bottom row (0.98)
    let depth = vec![
        0.1, 0.2, 0.95,
        0.3, 0.4, 0.5,
        0.6, 0.98, 0.7,
    ];
    let pyr = hiz_build_pyramid_cpu(&depth, 3, 3);
    assert_eq!(pyr.len(), 2);
    assert!((pyr[1][0] - 0.98).abs() < 1e-6);

    // Occlusion test with standard Vulkan [0, 1] depth
    let cam = crate::camera::Camera::look_at(
        1280.0,
        720.0,
        Vec3::new(0.0, 0.0, 5.0),
        Vec3::ZERO,
    );
    let vp_vk = vulkan_clip_matrix()
        * Mat4::from_cols_array_2d(&cam.projection_matrix)
        * Mat4::from_cols_array_2d(&cam.modelview_matrix);
    let wall_pyr = hiz_build_pyramid_cpu(&vec![0.5; 16 * 16], 16, 16);
    assert!(hiz_is_occluded(0.8, 0.5, HIZ_DEFAULT_DEPTH_BIAS));
    assert!(!hiz_is_occluded(0.2, 0.5, HIZ_DEFAULT_DEPTH_BIAS));
    assert!(!hiz_is_occluded(0.5, 0.5, HIZ_DEFAULT_DEPTH_BIAS));

    // Far object behind depth 0.5 wall is culled; near object in front survives
    let far_occluded = hiz_cull_aabb(
        &vp_vk,
        &wall_pyr,
        16,
        16,
        Vec3::new(-0.5, -0.5, -5.0),
        Vec3::new(0.5, 0.5, -4.0),
        HIZ_DEFAULT_DEPTH_BIAS,
    );
    assert!(far_occluded);
    let empty_pyr: Vec<Vec<f32>> = Vec::new();
    assert!(!hiz_cull_aabb(
        &vp_vk,
        &empty_pyr,
        16,
        16,
        Vec3::new(-0.5, -0.5, -5.0),
        Vec3::new(0.5, 0.5, -4.0),
        HIZ_DEFAULT_DEPTH_BIAS,
    ));
}

#[test]
fn test_post_shaders_spirv_valid() {
    for (name, bytes) in [
        ("bloom_downsample.comp", BLOOM_DOWNSAMPLE_SPV),
        ("bloom_blur.comp", BLOOM_BLUR_SPV),
        ("ssao.comp", SSAO_SPV),
        ("post_composite.comp", POST_COMPOSITE_SPV),
        ("post_dof.comp", POST_DOF_SPV),
        ("post_motion_blur.comp", POST_MOTION_BLUR_SPV),
        ("post_lut.comp", POST_LUT_SPV),
        ("fxaa.comp", FXAA_SPV),
        ("gpu_frustum_cull.comp", cull::GPU_FRUSTUM_CULL_SPV),
        ("hiz_downsample.comp", cull::HIZ_DOWNSAMPLE_SPV),
        ("gi_probe_update.comp", gi::GI_PROBE_UPDATE_SPV),
        ("gi_probe_update_rt.comp", gi::GI_PROBE_UPDATE_RT_SPV),
        ("particle_update.comp", particles::PARTICLE_UPDATE_SPV),
        ("particle.vert", particles::PARTICLE_VERT_SPV),
        ("particle.frag", particles::PARTICLE_FRAG_SPV),
        ("vulkan_oit.frag", VULKAN_OIT_FRAG_SPV),
    ] {
        assert!(!bytes.is_empty() && bytes.len() % 4 == 0, "{name} invalid size");
        let magic = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        assert_eq!(magic, 0x0723_0203, "{name} missing SPIR-V magic");
    }
}

#[test]
fn test_lut_dof_and_motion_blur_math() {
    // PostPass parsing and planning (kept out of default_post_chain).
    assert_eq!(PostPass::from_name("lut"), Some(PostPass::ColorGrading));
    assert_eq!(PostPass::from_name("dof"), Some(PostPass::DepthOfField));
    assert_eq!(
        PostPass::from_name("motion_blur"),
        Some(PostPass::MotionBlur)
    );
    assert!(is_post_pass_implemented(PostPass::ColorGrading));
    assert!(is_post_pass_implemented(PostPass::DepthOfField));
    assert!(is_post_pass_implemented(PostPass::MotionBlur));
    assert!(!default_post_chain()
        .iter()
        .any(|n| matches!(
            n.pass,
            PostPass::ColorGrading | PostPass::DepthOfField | PostPass::MotionBlur
        )));

    let custom_chain = vec![
        PassNode::new(PostPass::Lit),
        PassNode::new(PostPass::DepthOfField),
        PassNode::new(PostPass::MotionBlur),
        PassNode::new(PostPass::ColorGrading),
    ];
    let hdr_plan = plan_post_passes(&custom_chain, true, true, true);
    assert_eq!(
        hdr_plan,
        vec![
            PostPass::Lit,
            PostPass::DepthOfField,
            PostPass::MotionBlur,
            PostPass::ColorGrading
        ]
    );
    let ldr_plan = plan_post_passes(&custom_chain, false, true, true);
    assert_eq!(ldr_plan, vec![PostPass::Lit]);

    // Identity 3D LUT preserves arbitrary RGB values accurately via trilinear interpolation.
    let lut = generate_identity_lut_3d(8);
    assert_eq!(lut.len(), 512);
    for sample in [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.33, 0.67, 0.12]] {
        let out = sample_lut_3d(&lut, 8, sample);
        assert!((out[0] - sample[0]).abs() < 1e-4);
        assert!((out[1] - sample[1]).abs() < 1e-4);
        assert!((out[2] - sample[2]).abs() < 1e-4);
    }

    // DoF circle of confusion is 0 inside focus band, negative near, positive far.
    let dof = DepthOfFieldConfig {
        enabled: true,
        focus_distance: 10.0,
        focus_range: 4.0,
        max_blur_radius: 10.0,
        near_blur_scale: 1.0,
        far_blur_scale: 1.0,
    };
    assert_eq!(evaluate_circle_of_confusion(10.0, &dof), 0.0);
    assert_eq!(evaluate_circle_of_confusion(8.5, &dof), 0.0);
    assert_eq!(evaluate_circle_of_confusion(11.5, &dof), 0.0);
    assert!(evaluate_circle_of_confusion(2.0, &dof) < -0.5);
    assert!(evaluate_circle_of_confusion(25.0, &dof) > 0.5);
    let mut dof_off = dof;
    dof_off.enabled = false;
    assert_eq!(evaluate_circle_of_confusion(2.0, &dof_off), 0.0);

    // Camera motion blur velocity is zero for static camera and non-zero after translation.
    let cam_a = crate::camera::Camera::look_at(320.0, 180.0, Vec3::ZERO, Vec3::NEG_Z);
    let cam_b = crate::camera::Camera::look_at(
        320.0,
        180.0,
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(1.0, 0.0, -1.0),
    );
    let vp_a = vulkan_clip_matrix()
        * Mat4::from_cols_array_2d(&cam_a.projection_matrix)
        * Mat4::from_cols_array_2d(&cam_a.modelview_matrix);
    let vp_b = vulkan_clip_matrix()
        * Mat4::from_cols_array_2d(&cam_b.projection_matrix)
        * Mat4::from_cols_array_2d(&cam_b.modelview_matrix);
    let inv_a = vp_a.inverse();
    let v_zero = compute_camera_velocity_uv([0.5, 0.5], 0.5, &inv_a, &vp_a);
    assert!(v_zero[0].abs() < 1e-4 && v_zero[1].abs() < 1e-4);
    let v_move = compute_camera_velocity_uv([0.5, 0.5], 0.5, &inv_a, &vp_b);
    assert!(v_move[0].abs() > 1e-3);
}

#[test]
fn test_oit_weight_order_independence_and_resolve() {
    let bg = [0.2, 0.4, 0.6];
    // Empty buffers preserve background exactly.
    assert_eq!(oit_resolve_pixel(bg, [0.0; 4], 1.0), bg);

    // Single fragment matches standard Porter-Duff over.
    let (acc1, rev1) = oit_accumulate_fragments(&[([1.0, 0.0, 0.0], 0.5, 5.0)]);
    assert!((rev1 - 0.5).abs() < 1e-6);
    let out1 = oit_resolve_pixel(bg, acc1, rev1);
    assert!((out1[0] - 0.6).abs() < 1e-5);
    assert!((out1[1] - 0.2).abs() < 1e-5);
    assert!((out1[2] - 0.3).abs() < 1e-5);

    // Opaque fragment fully replaces background.
    let (acc_op, rev_op) = oit_accumulate_fragments(&[([0.1, 0.9, 0.2], 1.0, 2.0)]);
    assert!(rev_op.abs() < 1e-6);
    let out_op = oit_resolve_pixel(bg, acc_op, rev_op);
    for c in 0..3 {
        assert!((out_op[c] - [0.1, 0.9, 0.2][c]).abs() < 1e-5);
    }

    // Order independence: reversing/permuting fragments produces the same result.
    let fwd = [
        ([1.0, 0.2, 0.1], 0.4, 2.0),
        ([0.1, 0.9, 0.3], 0.6, 8.0),
        ([0.2, 0.3, 1.0], 0.3, 25.0),
    ];
    let rev = [fwd[2], fwd[0], fwd[1]];
    let (af, rf) = oit_accumulate_fragments(&fwd);
    let (ar, rr) = oit_accumulate_fragments(&rev);
    let of = oit_resolve_pixel(bg, af, rf);
    let or = oit_resolve_pixel(bg, ar, rr);
    assert!((rf - rr).abs() < 1e-6);
    for c in 0..3 {
        assert!((of[c] - or[c]).abs() < 1e-5, "channel {c}: {of:?} vs {or:?}");
    }

    // Nearer fragments carry higher weight than farther fragments of equal alpha.
    let w_near = oit_weight(1.0, 0.5);
    let w_far = oit_weight(40.0, 0.5);
    assert!(w_near > w_far);
    assert!(w_near.is_finite() && w_far.is_finite());
    assert!(oit_weight(0.0, 1.0) <= 3000.0);
    assert!(oit_weight(1e6, 1.0) >= 1e-2);
}

#[test]
fn test_ibl_mip_dimensions_and_count() {
    // Count is clamped to the 6-level budget and never zero.
    assert_eq!(ibl_mip_count(1), 1);
    assert_eq!(ibl_mip_count(2), 2);
    assert_eq!(ibl_mip_count(32), 6);
    assert_eq!(ibl_mip_count(1024), IBL_MAX_MIP_LEVELS);
    // Levels halve per mip and stop at 1x1.
    assert_eq!(ibl_mip_dim(32, 0), 32);
    assert_eq!(ibl_mip_dim(32, 3), 4);
    assert_eq!(ibl_mip_dim(32, 5), 1);
    assert_eq!(ibl_mip_dim(1, 3), 1);
}

#[test]
fn test_cube_face_dir_uv_roundtrip() {
    for face in 0..6 {
        // Interior texel centers only: exact cube edges are ambiguous by design.
        for (u, v) in [(0.5f32, 0.5f32), (0.25, 0.75), (0.125, 0.875)] {
            let dir = cube_face_dir(face, u, v);
            let (rt_face, rt_u, rt_v) = cube_dir_to_face_uv(dir).expect("non-zero direction");
            assert_eq!(rt_face, face, "face {face} at ({u}, {v})");
            assert!((rt_u - u).abs() < 1e-4 && (rt_v - v).abs() < 1e-4);
        }
    }
    assert!(cube_dir_to_face_uv(Vec3::ZERO).is_none());
}

#[test]
fn test_ibl_mip_chain_level_lengths_and_blur() {
    // 4x4 faces so the chain fits the 6-level budget.
    let size = 4u32;
    let face_texels = (size * size) as usize;
    // Base level: a checkerboard of black/white so blurring is measurable.
    let mut packed = vec![0u8; face_texels * 4 * 6];
    for face in 0..6usize {
        for y in 0..size {
            for x in 0..size {
                let i = (face * face_texels + (y * size + x) as usize) * 4;
                let on = (x + y) % 2 == 0;
                let v = if on { 255u8 } else { 0u8 };
                packed[i] = v;
                packed[i + 1] = v;
                packed[i + 2] = v;
                packed[i + 3] = 255;
            }
        }
    }
    let chain = build_ibl_mip_chain(size, &packed, ibl_mip_count(size));
    assert_eq!(chain.len(), ibl_mip_count(size) as usize);
    for (level, bytes) in chain.iter().enumerate() {
        let dim = ibl_mip_dim(size, level as u32);
        assert_eq!(bytes.len(), (dim * dim * 4 * 6) as usize, "level {level}");
    }
    // Base level is the untouched source (linear round-trip within rounding).
    assert!(chain[0]
        .chunks_exact(4)
        .zip(packed.chunks_exact(4))
        .all(|(a, b)| (a[0] as i16 - b[0] as i16).abs() <= 1));
    // The coarsest level is a wide-cone average: the checkerboard contrast
    // must collapse toward mid grey rather than stay black/white. Because
    // the blur runs in linear light, sRGB(0.5) ≈ 188 is the expected center.
    let coarsest = chain.last().unwrap();
    let mean: f32 = coarsest.chunks_exact(4).map(|p| p[0] as f32).sum::<f32>()
        / coarsest.chunks_exact(4).count() as f32;
    assert!((mean - 188.0).abs() < 12.0, "coarsest mean {mean}");
    assert!(coarsest.chunks_exact(4).all(|p| p[0] > 120 && p[0] < 235));
}

#[test]
fn test_ibl_prefilter_of_uniform_cubemap_is_preserved() {
    let size = 4u32;
    let face_texels = (size * size) as usize;
    let mut packed = vec![0u8; face_texels * 4 * 6];
    for px in packed.chunks_exact_mut(4) {
        px.copy_from_slice(&[128, 128, 128, 255]);
    }
    let chain = build_ibl_mip_chain(size, &packed, ibl_mip_count(size));
    // A constant environment must survive prefiltering unchanged at every mip.
    for (level, bytes) in chain.iter().enumerate() {
        for px in bytes.chunks_exact(4) {
            assert!(
                (px[0] as i16 - 128).abs() <= 2,
                "level {level} drifted to {}",
                px[0]
            );
        }
    }
}
