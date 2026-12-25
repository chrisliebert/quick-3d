// Temporary diagnostic: replicate MetalSurface::render_frame's exact culling sequence.
fn main() {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "test.bin.gz".into());
    let scene = quick3d::scene::Scene::from_compressed_binary_file(path.clone())
        .unwrap_or_else(|e| panic!("load {path}: {e:?}"));
    let mut graph = quick3d::scenegraph::SceneGraph::from_scene(&scene);
    let mut bvh = quick3d::scenegraph::CullBvh::build(&graph, 16);

    let cam = quick3d::camera::Camera::look_at(
        1280.0,
        720.0,
        glam::Vec3::new(7.2, 4.6, 11.2),
        glam::Vec3::new(1.0, 1.2, 1.4),
    );

    let mut last_mesh_matrices: Vec<glam::Mat4> = Vec::new();
    for (idx, mesh) in scene.meshes.iter().enumerate() {
        let current = *mesh.matrix.borrow();
        if last_mesh_matrices.get(idx).copied() != Some(current) {
            if last_mesh_matrices.len() <= idx {
                last_mesh_matrices.resize(scene.meshes.len(), glam::Mat4::ZERO);
            }
            last_mesh_matrices[idx] = current;
            if let Some(sphere) = graph.sync_mesh_matrix(idx, current) {
                let ok = bvh.update_mesh_bounds(idx, sphere);
                if idx < 2 {
                    println!(
                        "mesh {idx}: sphere center={:?} r={:.2} update_ok={}",
                        sphere.center, sphere.radius, ok
                    );
                }
            } else {
                bvh.mark_dirty();
            }
        }
    }
    graph.refresh_dirty_transforms();
    graph.propagate_visibility();
    bvh.set_node_visibility(&graph);
    if bvh.is_dirty() {
        bvh = quick3d::scenegraph::CullBvh::build(&graph, 16);
    }

    let frustum = frustum_query::frustum::Frustum::from_modelview_and_projection_2d(
        &cam.modelview_matrix,
        &cam.projection_matrix,
    );
    let mut visible: Vec<usize> = Vec::new();
    let mut scratch = quick3d::scenegraph::CullScratch::default();
    bvh.collect_visible_into(&graph, &frustum, &mut scratch, &mut visible);
    println!(
        "after frame sequence: visible {} / {}",
        visible.len(),
        scene.meshes.len()
    );

    graph.refresh_dirty_transforms();
    graph.propagate_visibility();
    bvh.set_node_visibility(&graph);
    visible.clear();
    bvh.collect_visible_into(&graph, &frustum, &mut scratch, &mut visible);
    println!(
        "steady state: visible {} / {}",
        visible.len(),
        scene.meshes.len()
    );

    // probe point tests
    for (name, p) in [
        ("torus", (0.0, 1.87, 5.5)),
        ("plane_center", (0.0, 0.0, 0.0)),
        ("suzanne", (0.0, 2.0, 0.0)),
        ("cube", (5.66, 2.23, 0.0)),
    ] {
        let inside = frustum.sphere_intersecting(&(p.0 as f32), &(p.1 as f32), &(p.2 as f32), &0.5);
        println!("point {name} inside frustum: {inside}");
    }
}
