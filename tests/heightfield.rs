use glam::Vec3;
use quick3d::heightfield::{Heightfield, HeightfieldBrushFalloff, HeightfieldError};

fn grid_3x3(samples: Vec<f32>) -> Heightfield {
    Heightfield::new(3, 3, 1.0, 1.0, [0.0, 0.0, 0.0], samples).unwrap()
}

#[test]
fn construction_validation_errors() {
    assert_eq!(
        Heightfield::new(0, 3, 1.0, 1.0, [0.0; 3], vec![]),
        Err(HeightfieldError::InvalidDimensions)
    );
    assert_eq!(
        Heightfield::new(1, 3, 1.0, 1.0, [0.0; 3], vec![0.0; 3]),
        Err(HeightfieldError::InvalidDimensions)
    );
    assert_eq!(
        Heightfield::new(3, 1, 1.0, 1.0, [0.0; 3], vec![0.0; 3]),
        Err(HeightfieldError::InvalidDimensions)
    );
    assert_eq!(
        Heightfield::new(2, 2, 0.0, 1.0, [0.0; 3], vec![0.0; 4]),
        Err(HeightfieldError::InvalidSpacing)
    );
    assert_eq!(
        Heightfield::new(2, 2, 1.0, -0.5, [0.0; 3], vec![0.0; 4]),
        Err(HeightfieldError::InvalidSpacing)
    );
    assert_eq!(
        Heightfield::new(2, 2, f32::NAN, 1.0, [0.0; 3], vec![0.0; 4]),
        Err(HeightfieldError::InvalidSpacing)
    );
    assert_eq!(
        Heightfield::new(2, 2, f32::INFINITY, 1.0, [0.0; 3], vec![0.0; 4]),
        Err(HeightfieldError::InvalidSpacing)
    );
    assert_eq!(
        Heightfield::new(2, 2, 1.0, 1.0, [f32::NAN, 0.0, 0.0], vec![0.0; 4]),
        Err(HeightfieldError::InvalidOrigin)
    );
    assert_eq!(
        Heightfield::new(2, 2, 1.0, 1.0, [0.0, f32::INFINITY, 0.0], vec![0.0; 4]),
        Err(HeightfieldError::InvalidOrigin)
    );
    assert_eq!(
        Heightfield::new(3, 3, 1.0, 1.0, [0.0; 3], vec![0.0; 8]),
        Err(HeightfieldError::SampleCount {
            expected: 9,
            actual: 8
        })
    );
    assert_eq!(
        Heightfield::from_samples(2, 2, [1.0, 1.0], [0.0; 3], vec![0.0; 5]),
        Err(HeightfieldError::SampleCount {
            expected: 4,
            actual: 5
        })
    );
    let mut with_nan = vec![0.0; 9];
    with_nan[4] = f32::NAN;
    assert_eq!(
        Heightfield::new(3, 3, 1.0, 1.0, [0.0; 3], with_nan),
        Err(HeightfieldError::InvalidSamples)
    );
    let mut with_inf = vec![0.0; 9];
    with_inf[0] = f32::NEG_INFINITY;
    assert_eq!(
        Heightfield::new(3, 3, 1.0, 1.0, [0.0; 3], with_inf),
        Err(HeightfieldError::InvalidSamples)
    );
}

#[test]
fn accessors_reflect_constructor_arguments() {
    let hf = Heightfield::new(4, 3, 0.5, 2.0, [1.0, -1.0, 3.0], vec![0.0; 12]).unwrap();
    assert_eq!(hf.columns(), 4);
    assert_eq!(hf.rows(), 3);
    assert_eq!(hf.dimensions(), (4, 3));
    assert_eq!(hf.spacing().x, 0.5);
    assert_eq!(hf.spacing().y, 2.0);
    assert_eq!(hf.x_spacing(), 0.5);
    assert_eq!(hf.z_spacing(), 2.0);
    assert_eq!(hf.origin(), Vec3::new(1.0, -1.0, 3.0));
    assert_eq!(hf.samples().len(), 12);
    assert_eq!(hf.position(0, 0), Some(Vec3::new(1.0, -1.0, 3.0)));
    assert_eq!(hf.position(2, 3), Some(Vec3::new(1.0 + 1.5, -1.0, 3.0 + 4.0)));
}

#[test]
fn samples_and_position_out_of_range() {
    let mut hf = grid_3x3(vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    assert_eq!(hf.sample(0, 0), Some(0.0));
    assert_eq!(hf.sample(2, 2), Some(8.0));
    assert_eq!(hf.sample(3, 0), None);
    assert_eq!(hf.sample(0, 3), None);
    assert_eq!(hf.position(3, 0), None);
    assert_eq!(hf.position(0, 3), None);
    assert!(hf.set_sample(2, 2, 9.5));
    assert_eq!(hf.sample(2, 2), Some(9.5));
    assert!(!hf.set_sample(3, 0, 1.0));
    assert!(!hf.set_sample(0, 3, 1.0));
    assert!(!hf.set_sample(1, 1, f32::NAN));
    assert_eq!(hf.sample(1, 1), Some(4.0));
}

#[test]
fn mesh_topology_matches_grid() {
    let hf = Heightfield::new(4, 3, 0.5, 2.0, [1.0, -1.0, 3.0], vec![0.3; 12]).unwrap();
    let mesh = hf.to_mesh();
    let expected_verts = 4 * 3;
    let expected_indices = (4 - 1) * (3 - 1) * 6;
    assert_eq!(mesh.vertices.len(), expected_verts);
    assert_eq!(mesh.indices.len(), expected_indices);
    assert_eq!(mesh.indices.len() % 3, 0);
    assert!(mesh.indices.iter().all(|&i| (i as usize) < expected_verts));
    assert_eq!(mesh.material_index, 0);
    assert_eq!(mesh.name, "Heightfield");

    let mesh2 = hf.mesh();
    assert_eq!(mesh2.vertices.len(), mesh.vertices.len());
    assert_eq!(mesh2.indices, mesh.indices);

    for vertex in &mesh.vertices {
        let normal = Vec3::from_array(vertex.normal);
        assert!((normal.length() - 1.0).abs() < 1e-4, "normal length {}", normal.length());
        assert!(normal.y > 0.0, "normal should point upward, got {}", normal);
    }

    // Vertex order matches row-major samples.
    for row in 0..3 {
        for col in 0..4 {
            let idx = row * 4 + col;
            let pos = hf.position(row, col).unwrap();
            assert_eq!(mesh.vertices[idx].position, pos.to_array());
        }
    }
}

#[test]
fn ray_and_queries_agree_with_rendered_triangles() {
    // Deterministic non-planar surface so triangle splitting is exercised.
    let samples: Vec<f32> = (0..16)
        .map(|i| {
            let row = i / 4;
            let col = i % 4;
            (col as f32 * 0.7).sin() + (row as f32 * 0.4).cos() * 0.5
        })
        .collect();
    let hf = Heightfield::new(4, 4, 1.0, 1.0, [0.0, 0.0, 0.0], samples).unwrap();
    let mesh = hf.to_mesh();

    // Helper: height on the rendered mesh triangle plane at (x, z).
    let mesh_height = |x: f32, z: f32| -> Option<f32> {
        for tri in mesh.indices.chunks_exact(3) {
            let p0 = Vec3::from_array(mesh.vertices[tri[0] as usize].position);
            let p1 = Vec3::from_array(mesh.vertices[tri[1] as usize].position);
            let p2 = Vec3::from_array(mesh.vertices[tri[2] as usize].position);
            let v0 = glam::Vec2::new(p1.x - p0.x, p1.z - p0.z);
            let v1 = glam::Vec2::new(p2.x - p0.x, p2.z - p0.z);
            let v2 = glam::Vec2::new(x - p0.x, z - p0.z);
            let d00 = v0.dot(v0);
            let d01 = v0.dot(v1);
            let d11 = v1.dot(v1);
            let d20 = v2.dot(v0);
            let d21 = v2.dot(v1);
            let denom = d00 * d11 - d01 * d01;
            if denom.abs() <= f32::EPSILON {
                continue;
            }
            let v = (d11 * d20 - d01 * d21) / denom;
            let w = (d00 * d21 - d01 * d20) / denom;
            let u = 1.0 - v - w;
            if u >= -1e-5 && v >= -1e-5 && w >= -1e-5 {
                return Some(u * p0.y + v * p1.y + w * p2.y);
            }
        }
        None
    };

    let mut probe_points = Vec::new();
    for row in 0..3 {
        for col in 0..3 {
            // interior point on lower triangle side
            probe_points.push((col as f32 + 0.25, row as f32 + 0.25));
            // interior point on upper triangle side
            probe_points.push((col as f32 + 0.75, row as f32 + 0.75));
            // point virtually on the diagonal (fx + fz == 1)
            probe_points.push((col as f32 + 0.5, row as f32 + 0.5));
        }
    }
    let n = 3.0_f32;
    for i in 0..=3 {
        let t = i as f32;
        probe_points.push((t, 0.0));
        probe_points.push((0.0, t));
        probe_points.push((t, n));
        probe_points.push((n, t));
    }

    for &(x, z) in &probe_points {
        let expected = mesh_height(x, z).expect("rendered mesh should cover probe point");
        let h = hf.height_at(x, z).expect("height_at should succeed in bounds");
        assert!(
            (h - expected).abs() < 1e-4,
            "height mismatch at ({x}, {z}): hf={h} mesh={expected}"
        );
        assert_eq!(hf.height(x, z), Some(h));

        // Normal agreement with the rendered triangle the probe lies in.
        let normal = hf.normal_at(x, z).expect("normal_at should succeed");
        assert!((normal.length() - 1.0).abs() < 1e-4);
        assert!(normal.y > 0.0);
        assert_eq!(hf.normal(x, z), Some(normal));

        // Vertical ray from above should hit the same surface height.
        let origin = Vec3::new(x, expected + 5.0, z);
        let hit = hf.ray_hit(origin, Vec3::new(0.0, -1.0, 0.0), 100.0).expect("vertical ray hit");
        assert!((hit.position.y - expected).abs() < 1e-3, "ray hit y mismatch at ({x}, {z})");
        assert!((hit.position.x - x).abs() < 1e-3);
        assert!((hit.position.z - z).abs() < 1e-3);
        assert!((hit.distance - 5.0).abs() < 1e-3);
        assert!(hit.normal.y > 0.0);
        assert_eq!(hf.raycast(origin, Vec3::new(0.0, -1.0, 0.0), 100.0).map(|h| h.position), Some(hit.position));
    }

    // Out-of-bounds queries return None.
    assert_eq!(hf.height_at(-0.1, 0.0), None);
    assert_eq!(hf.height_at(0.0, -0.1), None);
    assert_eq!(hf.height_at(3.1, 0.0), None);
    assert_eq!(hf.height_at(0.0, 3.1), None);
    assert_eq!(hf.height_at(f32::NAN, 0.5), None);
    assert_eq!(hf.height_at(f32::INFINITY, 0.5), None);
    assert_eq!(hf.normal_at(-0.1, 0.0), None);
    assert_eq!(hf.normal_at(4.0, 4.0), None);
}

#[test]
fn ray_hit_handles_misses_and_invalid_inputs() {
    let hf = grid_3x3(vec![0.0; 9]);
    // Ray above the surface pointing up -> misses.
    assert!(hf
        .ray_hit(Vec3::new(1.0, 1.0, 1.0), Vec3::new(0.0, 1.0, 0.0), 100.0)
        .is_none());
    // Ray with max_distance too short -> misses.
    assert!(hf
        .ray_hit(Vec3::new(1.0, 2.0, 1.0), Vec3::new(0.0, -1.0, 0.0), 1.0)
        .is_none());
    // Zero direction -> None, no panic.
    assert!(hf
        .ray_hit(Vec3::new(1.0, 2.0, 1.0), Vec3::ZERO, 100.0)
        .is_none());
    // Non-finite origin/direction/distance -> None.
    assert!(hf
        .ray_hit(Vec3::new(f32::NAN, 2.0, 1.0), Vec3::new(0.0, -1.0, 0.0), 100.0)
        .is_none());
    assert!(hf
        .ray_hit(Vec3::new(1.0, 2.0, 1.0), Vec3::new(0.0, f32::NAN, 0.0), 100.0)
        .is_none());
    assert!(hf
        .ray_hit(Vec3::new(1.0, 2.0, 1.0), Vec3::new(0.0, -1.0, 0.0), f32::NAN)
        .is_none());
    // Negative distance -> None.
    assert!(hf
        .ray_hit(Vec3::new(1.0, 2.0, 1.0), Vec3::new(0.0, -1.0, 0.0), -1.0)
        .is_none());
}

#[test]
fn deform_brush_smooth_and_linear_falloff() {
    let flat = vec![0.0; 25];

    let mut smooth = Heightfield::new(5, 5, 1.0, 1.0, [0.0; 3], flat.clone()).unwrap();
    let affected = smooth.deform_brush([2.0, 2.0], 1.0, 1.0);
    // Center plus 4 cardinal neighbours at distance 1 (inclusive radius).
    assert_eq!(affected, 5);
    assert!((smooth.sample(2, 2).unwrap() - 1.0).abs() < 1e-6);
    for (row, col) in [(1, 2), (3, 2), (2, 1), (2, 3)] {
        assert!(smooth.sample(row, col).unwrap().abs() < 1e-6, "edge sample should get zero smooth weight");
    }
    // Far sample untouched.
    assert_eq!(smooth.sample(0, 0), Some(0.0));

    // A larger radius makes edge weight non-zero and monotonic with distance.
    let mut smooth_large = Heightfield::new(5, 5, 1.0, 1.0, [0.0; 3], flat.clone()).unwrap();
    let affected = smooth_large.deform_brush([2.0, 2.0], 2.0, 1.0);
    assert_eq!(affected, 13); // diamond (Manhattan distance <= 2) in 5x5 grid
    let center = smooth_large.sample(2, 2).unwrap();
    let near = smooth_large.sample(2, 1).unwrap();
    let diag = smooth_large.sample(1, 1).unwrap();
    let far = smooth_large.sample(2, 0).unwrap();
    assert!((center - 1.0).abs() < 1e-6);
    assert!(near > 0.0 && near < center);
    assert!(diag > 0.0 && diag < near);
    assert!(far.abs() < 1e-6); // at distance 2 -> normalized 1 -> weight 0

    let mut linear = Heightfield::new(5, 5, 1.0, 1.0, [0.0; 3], flat.clone()).unwrap();
    let affected = linear.deform_brush_with_falloff([2.0, 2.0], 2.0, 2.0, HeightfieldBrushFalloff::Linear);
    assert_eq!(affected, 13);
    assert!((linear.sample(2, 2).unwrap() - 2.0).abs() < 1e-6);
    assert!((linear.sample(2, 1).unwrap() - 1.0).abs() < 1e-6);
    assert!(linear.sample(1, 1).unwrap() > 0.0);
    assert!(linear.sample(1, 1).unwrap() < linear.sample(2, 1).unwrap());
    // Linear weight at halfway distance > smooth weight at same distance.
    assert!(linear.sample(2, 1).unwrap() > smooth_large.sample(2, 1).unwrap());
}

#[test]
fn apply_brush_matches_deform_brush() {
    let mut a = Heightfield::new(5, 5, 1.0, 1.0, [0.0; 3], vec![0.0; 25]).unwrap();
    let mut b = a.clone();
    let ca = a.deform_brush([1.5, 2.5], 1.5, -0.75);
    let cb = b.apply_brush([1.5, 2.5], 1.5, -0.75);
    assert_eq!(ca, cb);
    assert_eq!(a.samples(), b.samples());
    assert!(b.samples().iter().any(|&h| h < 0.0));
}

#[test]
fn brush_clips_at_grid_boundary_and_rejects_bad_arguments() {
    let mut hf = Heightfield::new(3, 3, 1.0, 1.0, [0.0; 3], vec![0.0; 9]).unwrap();
    // Center on the corner (0,0) with radius 5: includes whole grid of 9 samples.
    let affected = hf.deform_brush([0.0, 0.0], 5.0, 1.0);
    assert_eq!(affected, 9);
    // Center sample receives full delta.
    assert!((hf.sample(0, 0).unwrap() - 1.0).abs() < 1e-6);
    // Furthest sample gets a smaller weight, never exceeds delta.
    let far = hf.sample(2, 2).unwrap();
    assert!(far > 0.0 && far < 1.0);

    // Brush wholly outside grid affects nothing.
    let mut outside = Heightfield::new(3, 3, 1.0, 1.0, [0.0; 3], vec![0.0; 9]).unwrap();
    assert_eq!(outside.deform_brush([10.0, 10.0], 0.5, 1.0), 0);
    assert!(outside.samples().iter().all(|&h| h == 0.0));

    // Invalid arguments return 0 with no mutation.
    assert_eq!(outside.deform_brush([0.0, 0.0], 0.0, 1.0), 0);
    assert_eq!(outside.deform_brush([0.0, 0.0], -1.0, 1.0), 0);
    assert_eq!(outside.deform_brush([0.0, 0.0], f32::NAN, 1.0), 0);
    assert_eq!(outside.deform_brush([f32::NAN, 0.0], 1.0, 1.0), 0);
    assert_eq!(outside.deform_brush([0.0, 0.0], 1.0, f32::INFINITY), 0);
    assert!(outside.samples().iter().all(|&h| h == 0.0));
}

#[test]
fn bounds_update_after_deformation() {
    let mut hf = Heightfield::new(3, 3, 1.0, 1.0, [5.0, 1.0, -2.0], vec![0.0; 9]).unwrap();
    assert_eq!(hf.min_bounds(), Vec3::new(5.0, 1.0, -2.0));
    assert_eq!(hf.max_bounds(), Vec3::new(7.0, 1.0, 0.0));
    assert_eq!(hf.bounds(), (hf.min_bounds(), hf.max_bounds()));

    hf.deform_brush([5.0, -2.0], 1.0, 3.0);
    assert_eq!(hf.max_bounds(), Vec3::new(7.0, 4.0, 0.0));
    assert_eq!(hf.min_bounds(), Vec3::new(5.0, 1.0, -2.0));

    // Push a sample down to create a new minimum.
    assert!(hf.set_sample(2, 2, -2.5));
    assert_eq!(hf.min_bounds(), Vec3::new(5.0, -1.5, -2.0));
    assert_eq!(hf.max_bounds(), Vec3::new(7.0, 4.0, 0.0));

    // Brush with negative delta updating max back down after manual reset.
    let mut hf2 = grid_3x3(vec![0.0; 9]);
    hf2.deform_brush_with_falloff([1.0, 1.0], 2.0, -1.0, HeightfieldBrushFalloff::Linear);
    assert_eq!(hf2.min_bounds(), Vec3::new(0.0, -1.0, 0.0));
    // Corner samples sit at distance sqrt(2) < 2 so they receive a negative delta too.
    assert!(hf2.max_bounds().y < 0.0);
    assert_eq!(hf2.max_bounds().x, 2.0);
    assert_eq!(hf2.max_bounds().z, 2.0);
    assert!((hf2.sample(2, 2).unwrap() - (-(1.0 - 2.0_f32.sqrt() / 2.0))).abs() < 1e-6);
}
