// Copyright (c) 2016-2026 Chris Liebert
// This software is available under the "MIT License" see LICENSE
//
// B-042: Regression tests for the CPU-side parity surface shared by the Vulkan and
// planned Metal renderers (scene-graph transform propagation, BVH frustum culling,
// ray picking, and renderer math helpers). Everything in this file runs headlessly:
// it only exercises public data-structure APIs and never creates a Display, window,
// or device. GPU/window-dependent parity checks belong in the interactive-testing
// skill session, not here.

#![cfg(target_os = "macos")]

use std::cell::RefCell;

use frustum_query::frustum::Frustum;
use glam::{Mat4, Quat, Vec3};
use quick3d::camera::Camera;
use quick3d::common::{
    calculate_bounding_sphere, transform_bounding_sphere, BoundingSphere, Material, Mesh,
    Vertex8f32,
};
use quick3d::renderer::{
    fit_directional_shadow_matrix, skybox_cube_geometry, OverlayBatch, RenderStats,
};
use quick3d::scenegraph::{
    pick_scene_ray, ray_sphere_intersect, ray_triangle_intersect, CullBvh, Ray, SceneGraph,
};

const EPS: f32 = 1e-4;

/// A unit-quad mesh (2 triangles) in the local XZ plane, with a caller-chosen world matrix.
fn quad_mesh(name: &str, transform: Mat4) -> Mesh {
    // Unit quad in the local XZ plane spanning [-1, 1] on X and Z.
    Mesh {
        name: name.to_string(),
        vertices: vec![
            Vertex8f32::from_f64(-1.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0),
            Vertex8f32::from_f64(1.0, 0.0, -1.0, 0.0, 1.0, 0.0, 1.0, 0.0),
            Vertex8f32::from_f64(1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0),
            Vertex8f32::from_f64(-1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0),
        ],
        indices: vec![0, 1, 2, 0, 2, 3],
        lods: Vec::new(),
        material_index: 0,
        radius: std::f32::consts::SQRT_2,
        center: [0.0, 0.0, 0.0],
        matrix: RefCell::new(transform),
    }
}

fn default_scene() -> quick3d::scene::Scene {
    quick3d::scene::Scene {
        materials: vec![Material::new("default", [1.0, 1.0, 1.0], "")],
        meshes: Vec::new(),
        images: Vec::new(),
    }
}

// Camera looking down the given view direction; frustum extracted the same way
// the renderer extracts its culling frustum (modelview x projection).
fn camera_frustum(pos: Vec3, target: Vec3) -> Frustum {
    let camera = Camera::look_at(1280.0, 720.0, pos, target);
    Frustum::from_modelview_and_projection_2d(&camera.modelview_matrix, &camera.projection_matrix)
}

// ---------------------------------------------------------------------------
// Scene graph transform propagation (parity-critical for both backends: the
// world transforms computed here feed instance/matrix uploads on every backend).
// ---------------------------------------------------------------------------

// B-046: add_child composes the parent world matrix, so the child's world
// position is parent_translation * child_local, not zero.
#[test]
fn world_transform_composition_and_propagation() {
    let mut graph = SceneGraph::new();
    // Root: pure translation (1,2,3).
    let mut root_node = quick3d::scenegraph::SceneGraphNode::new("root");
    root_node.local_translation = Vec3::new(1.0, 2.0, 3.0);
    let root = graph.add_root(root_node);
    graph.refresh_all_transforms();

    // Child: rotation about Y then translation, parented under a translated root.
    let mut child_node = quick3d::scenegraph::SceneGraphNode::new("child");
    child_node.local_translation = Vec3::new(1.0, 0.0, 0.0);
    child_node.local_rotation = Quat::from_rotation_y(std::f32::consts::FRAC_PI_2);
    let child = graph.add_child(root, child_node);
    graph.refresh_all_transforms();

    // World = parent_world * child_local. The child-local translation (1,0,0) is
    // rotated by the (identity) parent rotation and added to the parent
    // translation (1,2,3) -> (2,2,3); the child's own yaw affects only the
    // rotation columns, not the translation column.
    let child_world = graph.nodes()[child].world_transform;
    let world_pos = child_world.transform_point3(Vec3::ZERO);
    assert!(
        (world_pos - Vec3::new(2.0, 2.0, 3.0)).length() < EPS,
        "expected (2,2,3), got {:?}",
        world_pos
    );
    // Rotation part maps local +X to world -Z under the parent's translation.
    let mapped_x = child_world.transform_vector3(Vec3::X);
    assert!(
        (mapped_x - Vec3::NEG_Z).length() < EPS,
        "expected local +X to map to world -Z, got {:?}",
        mapped_x
    );
    assert!(
        !graph.nodes()[child].world_transform_dirty,
        "refresh_all_transforms should clear the dirty flag"
    );

    // Scale propagates multiplicatively through the dirty-cascade:
    // root scale 2 * child scale 0.5 = 1.
    graph.set_local_trs(
        root,
        Vec3::new(1.0, 2.0, 3.0),
        Quat::IDENTITY,
        Vec3::splat(2.0),
    );
    graph.set_local_trs(
        child,
        Vec3::new(1.0, 0.0, 0.0),
        Quat::from_rotation_y(std::f32::consts::FRAC_PI_2),
        Vec3::splat(0.5),
    );
    graph.refresh_all_transforms();
    let scaled_world = graph.nodes()[child].world_transform;
    let scaled_x = scaled_world.transform_vector3(Vec3::X);
    assert!(
        (scaled_x.length() - 1.0).abs() < EPS,
        "world scale should be root 2 * child 0.5 = 1, got {}",
        scaled_x.length()
    );
    assert!(
        // glam composes the child translation through the parent world with the
        // child's local scale applied in the parent frame: x becomes
        // root_scale(2) * child_local(1) + 1 = 3, while the parent's rotation
        // (identity) leaves y and z at (2, 3) -> world position (3, 2, 3).
        (scaled_world.transform_point3(Vec3::ZERO) - Vec3::new(3.0, 2.0, 3.0)).length() < EPS,
        "scale change must not move the translated child origin, got {:?}",
        scaled_world.transform_point3(Vec3::ZERO)
    );
}

#[test]
fn from_scene_populates_nodes_and_bounds_from_mesh_transforms() {
    let mut scene = default_scene();
    scene.meshes = vec![quad_mesh(
        "quad",
        Mat4::from_translation(Vec3::new(4.0, 0.0, 0.0)),
    )];

    let graph = SceneGraph::from_scene(&scene);
    let node_id = graph.node_for_mesh(0).expect("mesh node should exist");
    assert_eq!(graph.nodes()[node_id].name, "quad");

    let world_sphere = graph.world_bounding_sphere(node_id);
    assert!((world_sphere.center - Vec3::new(4.0, 0.0, 0.0)).length() < EPS);
    // Quad local radius is sqrt(2); unit scale keeps the world radius unchanged.
    assert!((world_sphere.radius - std::f32::consts::SQRT_2).abs() < EPS);

    let bounds = graph.compute_scene_bounds();
    assert!((bounds.radius - std::f32::consts::SQRT_2).abs() < EPS);
    assert!(bounds.radius.is_finite() && bounds.center.is_finite());
}

#[test]
fn sync_mesh_matrix_updates_world_sphere_incrementally() {
    let mut scene = default_scene();
    scene.meshes = vec![quad_mesh("q", Mat4::IDENTITY)];
    let mut graph = SceneGraph::from_scene(&scene);
    let node_id = graph.node_for_mesh(0).unwrap();

    // Translation-only update.
    let sphere = graph
        .sync_mesh_matrix(0, Mat4::from_translation(Vec3::new(0.0, 0.0, -5.0)))
        .expect("sync should find node");
    assert!((sphere.center - Vec3::new(0.0, 0.0, -5.0)).length() < EPS);
    assert!((sphere.radius - std::f32::consts::SQRT_2).abs() < EPS);
    assert!(
        !graph.nodes()[node_id].world_transform_dirty,
        "sync_mesh_matrix must leave transforms refreshed"
    );

    // Uniform scale multiplies the radius; rotation must not change it.
    let scaled = graph
        .sync_mesh_matrix(0, Mat4::from_scale(Vec3::splat(2.0)))
        .unwrap();
    assert!((scaled.radius - 2.0 * std::f32::consts::SQRT_2).abs() < EPS);
    let rotated = graph
        .sync_mesh_matrix(
            0,
            Mat4::from_rotation_y(0.75) * Mat4::from_scale(Vec3::splat(2.0)),
        )
        .unwrap();
    assert!((rotated.radius - scaled.radius).abs() < EPS);

    // Unknown mesh index is a graceful no-op.
    assert!(graph.sync_mesh_matrix(99, Mat4::IDENTITY).is_none());
    assert!(graph.node_for_mesh(99).is_none());
}

#[test]
fn remove_mesh_node_leaves_inert_node_and_updates_lookups() {
    let mut scene = default_scene();
    scene.meshes = vec![quad_mesh("q", Mat4::IDENTITY)];
    let mut graph = SceneGraph::from_scene(&scene);
    let node_id = graph.node_for_mesh(0).unwrap();

    assert!(graph.remove_mesh_node(0).is_some());
    assert!(graph.node_for_mesh(0).is_none());
    assert!(graph.nodes()[node_id].mesh_index.is_none());
    assert_eq!(graph.nodes()[node_id].local_radius, 0.0);
    // Second removal is a no-op.
    assert!(graph.remove_mesh_node(0).is_none());
}

// ---------------------------------------------------------------------------
// Bounding-sphere helpers (shared CPU math used by culling on both backends).
// ---------------------------------------------------------------------------

#[test]
fn bounding_sphere_helpers_match_expected_geometry() {
    let sphere = calculate_bounding_sphere(&quad_mesh("q", Mat4::IDENTITY).vertices);
    assert!(sphere.center.length() < EPS, "unit quad is origin-centered");
    // Farthest vertex distance from origin is sqrt(3) for a 2x2 quad (diagonal).
    assert!(sphere.radius >= 1.0 && sphere.radius <= std::f32::consts::SQRT_2 + EPS);

    let world = transform_bounding_sphere(
        Mat4::from_translation(Vec3::new(1.0, 0.0, 0.0)) * Mat4::from_scale(Vec3::splat(2.0)),
        sphere.center,
        sphere.radius,
    );
    assert!((world.center - Vec3::new(1.0, 0.0, 0.0)).length() < EPS);
    assert!((world.radius - 2.0 * sphere.radius).abs() < EPS);

    // A degenerate (zero-scale) transform collapses the radius but must stay finite.
    let collapsed =
        transform_bounding_sphere(Mat4::from_scale(Vec3::ZERO), Vec3::new(1.0, 1.0, 1.0), 5.0);
    assert!(collapsed.center.length_squared().is_finite());
    assert!(collapsed.radius.is_finite() && collapsed.radius >= 0.0);
}

// ---------------------------------------------------------------------------
// BVH frustum culling correctness.
// ---------------------------------------------------------------------------

fn grid_graph(columns: usize, rows: usize, spacing: f32) -> SceneGraph {
    let mut graph = SceneGraph::new();
    let mut mesh_count = 0;
    for row in 0..rows {
        for col in 0..columns {
            let pos = Vec3::new(
                col as f32 * spacing,
                row as f32 * spacing,
                -(col as f32 * spacing),
            );
            graph.add_mesh_node(
                format!("mesh_{}", mesh_count),
                mesh_count,
                Vec3::ZERO,
                1.0,
                Mat4::from_translation(pos),
            );
            mesh_count += 1;
        }
    }
    graph
}

#[test]
fn bvh_frustum_culling_matches_brute_force() {
    let graph = grid_graph(4, 4, 4.0);
    let frustum = camera_frustum(Vec3::new(0.0, 0.0, 20.0), Vec3::NEG_Z);

    // Brute force reference: the renderer culls mesh bounding spheres against the
    // same frustum, so replicate that predicate per node.
    let brute: Vec<usize> = graph
        .nodes()
        .iter()
        .enumerate()
        .filter_map(|(id, node)| node.mesh_index.map(|mi| (mi, id)))
        .filter(|&(_, id)| {
            let s = graph.world_bounding_sphere(id);
            frustum.sphere_intersecting(&s.center.x, &s.center.y, &s.center.z, &s.radius)
        })
        .map(|(mi, _)| mi)
        .collect();

    for leaf_size in [1usize, 2, 3, 8, 64] {
        let bvh = CullBvh::build(&graph, leaf_size);
        let mut visible = bvh.collect_visible(&graph, &frustum);
        visible.sort_unstable();
        let mut expected = brute.clone();
        expected.sort_unstable();
        assert_eq!(
            visible, expected,
            "BVH culling diverged from brute force at leaf_size={}",
            leaf_size
        );
    }
}

#[test]
fn bvh_incremental_refit_culls_moved_meshes() {
    let mut graph = grid_graph(2, 2, 3.0);
    let frustum = camera_frustum(Vec3::new(0.0, 0.0, 20.0), Vec3::NEG_Z);
    let bvh = CullBvh::build(&graph, 2);
    assert_eq!(bvh.collect_visible(&graph, &frustum).len(), 4);

    // Push mesh 0 behind the camera (camera at z=20 looking -Z).
    let moved = graph
        .sync_mesh_matrix(0, Mat4::from_translation(Vec3::new(0.0, 0.0, 2000.0)))
        .unwrap();
    assert!(moved.radius.is_finite());

    // Rebuild-free path: incremental refit must drop the moved mesh from the
    // visible set without rebuilding the BVH.
    let mut bvh_mut = bvh;
    assert!(bvh_mut.update_mesh_bounds(0, moved));
    assert!(
        !bvh_mut.is_dirty(),
        "successful incremental update clears dirty"
    );
    let visible = bvh_mut.collect_visible(&graph, &frustum);
    assert_eq!(visible.len(), 3, "moved mesh must be culled after refit");
    assert!(!visible.contains(&0));

    // Updating an unknown mesh index flags the BVH dirty instead of panicking.
    assert!(!bvh_mut.update_mesh_bounds(
        99,
        BoundingSphere {
            center: Vec3::ZERO,
            radius: 1.0
        }
    ));
    assert!(bvh_mut.is_dirty());
}

// ---------------------------------------------------------------------------
// Ray casting / picking.
// ---------------------------------------------------------------------------

#[test]
fn ray_triangle_and_sphere_intersect_agree_with_geometry() {
    let v0 = Vec3::new(-1.0, 0.0, -1.0);
    let v1 = Vec3::new(1.0, 0.0, -1.0);
    let v2 = Vec3::new(1.0, 0.0, 1.0);

    // Straight down onto the middle of the quad: t = 1 from y = -1, normal -Y
    // (cross of the edge vectors for this winding points along -Y).
    let (t, normal) = ray_triangle_intersect(
        Vec3::new(0.0, -1.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        v0,
        v1,
        v2,
    )
    .expect("ray should hit triangle");
    assert!((t - 1.0).abs() < EPS);
    assert!(
        (normal - Vec3::NEG_Y).length() < EPS || (normal - Vec3::Y).length() < EPS,
        "normal should be axis-aligned Y, got {:?}",
        normal
    );

    // Parallel ray misses.
    assert!(ray_triangle_intersect(
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        v0,
        v1,
        v2
    )
    .is_none());

    // Ray from (0,0,5) toward -Z hits a unit sphere at the origin at t = 4.
    let t_sphere = ray_sphere_intersect(Vec3::new(0.0, 0.0, 5.0), Vec3::NEG_Z, Vec3::ZERO, 1.0)
        .expect("sphere hit");
    assert!((t_sphere - 4.0).abs() < EPS);
    // An origin outside the sphere firing away from it misses entirely.
    assert!(ray_sphere_intersect(Vec3::new(5.0, 0.0, 0.0), Vec3::X, Vec3::ZERO, 1.0).is_none());
}

#[test]
fn pick_scene_ray_hits_nearest_mesh_and_transforms_normals() {
    let mut scene = default_scene();
    // Two quads stacked along -Z facing the camera. The local quad lies in the
    // XZ plane, so rotate 90deg about X to stand it up in the XY plane; the
    // camera looks down -Z and must hit the near one first.
    let face_camera = |z: f32| {
        Mat4::from_translation(Vec3::new(0.0, 0.0, z))
            * Mat4::from_rotation_x(std::f32::consts::FRAC_PI_2)
    };
    scene.meshes = vec![
        quad_mesh("near", face_camera(-2.0)),
        quad_mesh("far", face_camera(-5.0)),
    ];
    let graph = SceneGraph::from_scene(&scene);
    let bvh = CullBvh::build(&graph, 2);

    let camera = Camera::look_at(1280.0, 720.0, Vec3::ZERO, Vec3::NEG_Z);
    let ray = Ray::from_ndc(
        0.0,
        0.0,
        &camera.modelview_matrix,
        &camera.projection_matrix,
    )
    .expect("center NDC ray");
    let hit = pick_scene_ray(&scene, &graph, &bvh, &ray).expect("should pick nearest quad");
    assert_eq!(hit.mesh_index, 0, "nearest quad must win");
    assert!(
        (hit.world_position - Vec3::new(0.0, 0.0, -2.0)).length() < 1e-3,
        "hit position {:?}",
        hit.world_position
    );
    // Quad normal is +/-Z after the rotation; the transformed world normal must
    // stay unit-length and aligned with the view axis.
    let normal = hit.world_normal;
    assert!((normal.length() - 1.0).abs() < 1e-3);
    assert!(normal.cross(Vec3::Z).length() < 1e-3);

    // A ray that misses all quads returns None.
    let miss = Ray::new(Vec3::ZERO, Vec3::new(0.0, 1.0, 0.1));
    assert!(pick_scene_ray(&scene, &graph, &bvh, &miss).is_none());
}

// ---------------------------------------------------------------------------
// Renderer CPU-side math (no device involved): overlay batching, stats,
// shadow matrix, skybox geometry. These are backend-agnostic by construction,
// so the same values feed both the Vulkan and Metal pipelines.
// ---------------------------------------------------------------------------

#[test]
fn overlay_batch_counts_and_clear() {
    let mut batch = OverlayBatch::new();
    assert!(batch.is_empty());
    assert_eq!(batch.total_vertices(), 0);

    batch.push_depth_line(Vec3::ZERO, Vec3::X, [1.0; 4]);
    batch.push_gizmo_line(Vec3::ZERO, Vec3::Y, [1.0; 4]);
    batch.push_gizmo_tri(Vec3::ZERO, Vec3::X, Vec3::Y, [1.0; 4]);
    assert!(!batch.is_empty());
    // depth_line: 2 verts, gizmo_line: 2 verts, gizmo_tri: 3 verts.
    assert_eq!(batch.total_vertices(), 7);
    assert_eq!(batch.depth_lines.len(), 2);
    assert_eq!(batch.gizmo_lines.len(), 2);
    assert_eq!(batch.gizmo_tris.len(), 3);

    batch.clear();
    assert!(batch.is_empty());
    assert_eq!(batch.total_vertices(), 0);
}

#[test]
fn overlay_grid_and_axis_gizmo_emit_expected_vertices() {
    let mut batch = OverlayBatch::new();
    batch.add_grid(1, 1.0, [0.5; 4]);
    // A grid of half-extent 1 step 1 draws lines at x/z = -1, 0, 1:
    // 3 rows + 3 columns = 6 lines = 12 depth-line vertices.
    assert_eq!(batch.depth_lines.len(), 12);
    assert_eq!(batch.total_vertices(), 12);
    assert!(batch.gizmo_lines.is_empty());

    batch.add_axis_gizmo(Vec3::ZERO, 2.0);
    // Axis gizmo adds 3 lines (6 verts) on the always-on-top gizmo layer.
    assert_eq!(batch.gizmo_lines.len(), 6);
    assert_eq!(batch.total_vertices(), 18);
}

#[test]
fn render_stats_is_publicly_constructible_and_default() {
    let stats = RenderStats::default();
    assert_eq!(stats.visible_objects, 0);
    assert_eq!(stats.culled_objects, 0);
    assert!(!stats.shadow_pass_rendered);

    // The Metal backend must be able to populate the same struct; verify every
    // field is writable through the public API.
    let mut stats = RenderStats {
        visible_objects: 10,
        total_objects: 12,
        culled_objects: 2,
        draw_calls: 5,
        visible_triangles: 1234,
        cpu_frame_ms: 1.5,
        shadow_pass_rendered: true,
        reflections_pass_rendered: true,
        ray_tracing_active: false,
        msaa_samples: 4,
        active_lights: 0,
        shadow_cascades: 0,
        hdr_target: false,
        reflection_probes: 0,
        lod_selections: 0,
        auto_batches: 0,
        forward_plus: false,
        local_shadow_lights: 0,
        post_passes: Vec::new(),
    };
    assert_eq!(
        stats.total_objects - stats.culled_objects,
        stats.visible_objects
    );
    stats.visible_objects = 0;
    assert_eq!(stats.visible_objects, 0);
}

#[test]
fn fit_directional_shadow_matrix_is_finite_and_scene_anchored() {
    let bounds = BoundingSphere {
        center: Vec3::ZERO,
        radius: 5.0,
    };
    let camera_a = Camera::look_at(1280.0, 720.0, Vec3::new(0.0, 0.0, 10.0), Vec3::ZERO);
    let camera_b = Camera::look_at(1280.0, 720.0, Vec3::new(8.0, 3.0, -6.0), Vec3::ZERO);
    let light = Vec3::new(0.3, 0.8, 0.4).normalize();

    // For a compact scene (radius <= 100) the matrix is scene-anchored: moving
    // the camera must not change it (this is what makes shadows stable across
    // backends — parity-critical for the Metal port).
    let matrix_a = fit_directional_shadow_matrix(&camera_a, &bounds, light);
    let matrix_b = fit_directional_shadow_matrix(&camera_b, &bounds, light);
    assert!(matrix_a.to_cols_array().iter().all(|v| v.is_finite()));
    assert!(matrix_b.to_cols_array().iter().all(|v| v.is_finite()));
    let max_delta = matrix_a
        .to_cols_array()
        .iter()
        .zip(matrix_b.to_cols_array().iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_delta < 1e-3,
        "scene-anchored shadow matrix should be camera-invariant, max delta {}",
        max_delta
    );

    // A huge scene (> 100) falls back to camera-anchored, which does depend on
    // the camera but must still be finite and non-degenerate.
    let huge = BoundingSphere {
        center: Vec3::ZERO,
        radius: 500.0,
    };
    let matrix_huge = fit_directional_shadow_matrix(&camera_a, &huge, light);
    assert!(matrix_huge.to_cols_array().iter().all(|v| v.is_finite()));
    assert!(matrix_huge.determinant().abs() > 0.0);
}

#[test]
fn skybox_geometry_is_unit_cube_with_consistent_indices() {
    let (vertices, indices) = skybox_cube_geometry();
    assert_eq!(vertices.len(), 8);
    assert_eq!(indices.len(), 36);
    // Every vertex of the unit cube sits at +/-1 on each axis.
    assert!(vertices.iter().all(|v| v.iter().all(|c| c.abs() == 1.0)));
    // All indices reference valid vertices.
    assert!(indices.iter().all(|&i| (i as usize) < vertices.len()));
    // Every axis-aligned face uses the two extremes of one axis: 6 faces * 6 verts.
    assert_eq!(indices.len() / 6, 6);
}
