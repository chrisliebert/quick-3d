#![cfg(any(feature = "format-stl", feature = "format-ply", feature = "format-3mf"))]

use std::cell::RefCell;

use glam::{Mat4, Vec3};

use quick3d::common::{Material, Mesh, Vertex8f32};
use quick3d::scene::Scene;

fn mesh(name: &str, positions: [[f32; 3]; 3], normal: [f32; 3], translation: Vec3) -> Mesh {
    Mesh {
        name: name.to_string(),
        vertices: positions
            .into_iter()
            .map(|position| Vertex8f32 {
                position,
                normal,
                texcoord: [0.0, 0.0],
            })
            .collect(),
        indices: vec![0, 1, 2],
        material_index: 0,
        radius: 1.0,
        center: [0.0, 0.0, 0.0],
        matrix: RefCell::new(Mat4::from_translation(translation)),
    }
}

fn translated_mesh_scene() -> Scene {
    Scene {
        materials: vec![Material::new("test", [1.0, 1.0, 1.0], "")],
        meshes: vec![
            mesh(
                "triangle",
                [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                [0.0, 0.0, 1.0],
                Vec3::new(2.0, 3.0, 4.0),
            ),
            mesh(
                "vertical",
                [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]],
                [-1.0, 0.0, 0.0],
                Vec3::new(-1.0, 2.0, 0.0),
            ),
        ],
        images: Vec::new(),
    }
}

fn expected_triangles() -> Vec<[[f32; 3]; 3]> {
    vec![
        [[2.0, 3.0, 4.0], [3.0, 3.0, 4.0], [2.0, 4.0, 4.0]],
        [[-1.0, 2.0, 0.0], [-1.0, 2.0, 1.0], [-1.0, 3.0, 0.0]],
    ]
}

#[cfg(feature = "format-stl")]
#[test]
fn stl_export_roundtrips_transformed_scene_geometry() {
    let scene = translated_mesh_scene();
    let mut bytes = Vec::new();
    quick3d::export::export_stl(&scene, &mut bytes).unwrap();

    let mut input = std::io::Cursor::new(bytes);
    let loaded = quick3d::formats::load_stl_scene(&mut input, "roundtrip").unwrap();
    assert_eq!(loaded.meshes.len(), 1);
    let mesh = &loaded.meshes[0];
    let actual = mesh
        .indices
        .chunks_exact(3)
        .map(|face| {
            [
                mesh.vertices[face[0] as usize].position,
                mesh.vertices[face[1] as usize].position,
                mesh.vertices[face[2] as usize].position,
            ]
        })
        .collect::<Vec<_>>();
    assert_eq!(actual, expected_triangles());
    assert_eq!(
        mesh.vertices
            .iter()
            .map(|vertex| vertex.normal)
            .collect::<Vec<_>>(),
        vec![
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
        ]
    );
}

#[cfg(feature = "format-ply")]
#[test]
fn ply_export_roundtrips_transformed_scene_geometry() {
    use ply_rs_bw::parser::Parser;
    use ply_rs_bw::ply::{DefaultElement, Property};

    let scene = translated_mesh_scene();
    let mut bytes = Vec::new();
    quick3d::export::export_ply(&scene, &mut bytes).unwrap();

    let parsed = Parser::<DefaultElement>::new()
        .read_ply(&mut std::io::Cursor::new(bytes))
        .unwrap();
    let actual_positions = parsed.payload["vertex"]
        .iter()
        .map(|vertex| {
            ["x", "y", "z"].map(|axis| match vertex.get(axis) {
                Some(Property::Float(value)) => *value,
                property => panic!("unexpected PLY position property: {property:?}"),
            })
        })
        .collect::<Vec<_>>();
    assert_eq!(
        actual_positions,
        expected_triangles()
            .into_iter()
            .flatten()
            .collect::<Vec<_>>()
    );
    let actual_normals = parsed.payload["vertex"]
        .iter()
        .map(|vertex| {
            ["nx", "ny", "nz"].map(|axis| match vertex.get(axis) {
                Some(Property::Float(value)) => *value,
                property => panic!("unexpected PLY normal property: {property:?}"),
            })
        })
        .collect::<Vec<_>>();
    assert_eq!(
        actual_normals,
        vec![
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
        ]
    );
    assert_eq!(parsed.payload["face"].len(), 2);
    assert_eq!(
        parsed.payload["face"][0].get("vertex_indices"),
        Some(&Property::ListInt(vec![0, 1, 2]))
    );
    assert_eq!(
        parsed.payload["face"][1].get("vertex_indices"),
        Some(&Property::ListInt(vec![3, 4, 5]))
    );
}

#[cfg(feature = "format-3mf")]
#[test]
fn three_mf_export_roundtrips_transformed_scene_geometry() {
    let scene = translated_mesh_scene();
    let mut bytes = std::io::Cursor::new(Vec::new());
    quick3d::export::export_3mf(&scene, &mut bytes).unwrap();

    let loaded =
        quick3d::formats::load_3mf_scene(std::io::Cursor::new(bytes.into_inner())).unwrap();
    assert_eq!(
        loaded
            .meshes
            .iter()
            .map(|mesh| mesh.name.as_str())
            .collect::<Vec<_>>(),
        vec!["triangle", "vertical"]
    );
    let actual = loaded
        .meshes
        .iter()
        .flat_map(|mesh| {
            mesh.indices.chunks_exact(3).map(|face| {
                [
                    mesh.vertices[face[0] as usize].position,
                    mesh.vertices[face[1] as usize].position,
                    mesh.vertices[face[2] as usize].position,
                ]
            })
        })
        .collect::<Vec<_>>();
    assert_eq!(actual, expected_triangles());
    assert!(loaded.meshes.iter().all(|mesh| mesh.indices == [0, 1, 2]));
    let actual_normals = loaded
        .meshes
        .iter()
        .flat_map(|mesh| mesh.vertices.iter().map(|vertex| vertex.normal))
        .collect::<Vec<_>>();
    assert_eq!(
        actual_normals,
        vec![
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
        ]
    );
}

#[cfg(feature = "format-stl")]
#[test]
fn stl_export_rejects_invalid_triangle_indices() {
    let mut scene = translated_mesh_scene();
    scene.meshes[0].indices = vec![0, 1, 3];
    let mut bytes = Vec::new();

    assert!(quick3d::export::export_stl(&scene, &mut bytes).is_err());
}

// ---------------------------------------------------------------------------
// Shared hardening coverage for STL, PLY, and 3MF exporters
// ---------------------------------------------------------------------------

#[allow(dead_code)]
fn empty_scene() -> Scene {
    Scene {
        materials: Vec::new(),
        meshes: Vec::new(),
        images: Vec::new(),
    }
}

#[allow(dead_code)]
fn mesh_with(name: &str, positions: Vec<[f32; 3]>, indices: Vec<u32>, matrix: Mat4) -> Mesh {
    let count = positions.len() as f32;
    Mesh {
        name: name.to_string(),
        vertices: positions
            .into_iter()
            .map(|position| Vertex8f32 {
                position,
                normal: [0.0, 0.0, 1.0],
                texcoord: [0.0, 0.0],
            })
            .collect(),
        indices,
        material_index: 0,
        radius: count,
        center: [0.0, 0.0, 0.0],
        matrix: RefCell::new(matrix),
    }
}

#[allow(dead_code)]
fn scene_with(meshes: Vec<Mesh>) -> Scene {
    Scene {
        materials: vec![Material::new("test", [1.0, 1.0, 1.0], "")],
        meshes,
        images: Vec::new(),
    }
}

#[allow(dead_code)]
fn zero_triangle_scene() -> Scene {
    scene_with(vec![mesh_with("empty", Vec::new(), Vec::new(), Mat4::IDENTITY)])
}

#[allow(dead_code)]
fn unindexed_scene() -> Scene {
    scene_with(vec![mesh_with(
        "unindexed",
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        Vec::new(),
        Mat4::IDENTITY,
    )])
}

#[allow(dead_code)]
fn degenerate_scene() -> Scene {
    scene_with(vec![mesh_with(
        "degenerate",
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        vec![0, 1, 2],
        Mat4::IDENTITY,
    )])
}

#[allow(dead_code)]
struct FailingWriter {
    fail_after: usize,
    written: usize,
}

#[allow(dead_code)]
impl FailingWriter {
    fn new(fail_after: usize) -> Self {
        Self {
            fail_after,
            written: 0,
        }
    }
}

impl std::io::Write for FailingWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        if self.written >= self.fail_after {
            return Err(std::io::Error::new(
                std::io::ErrorKind::Other,
                "simulated writer failure",
            ));
        }
        let allowed = (self.fail_after - self.written).min(buf.len());
        self.written += allowed;
        Ok(allowed)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl std::io::Seek for FailingWriter {
    fn seek(&mut self, _pos: std::io::SeekFrom) -> std::io::Result<u64> {
        Ok(self.written as u64)
    }
}

#[allow(dead_code)]
fn scene_triangle_positions(scene: &Scene) -> Vec<[[f32; 3]; 3]> {
    let mut triangles = Vec::new();
    for mesh in &scene.meshes {
        let matrix = *mesh.matrix.borrow();
        let index_count = if mesh.indices.is_empty() {
            mesh.vertices.len()
        } else {
            mesh.indices.len()
        };
        for face in (0..index_count).step_by(3) {
            let mut triangle = [[0.0f32; 3]; 3];
            for (corner, slot) in triangle.iter_mut().enumerate() {
                let index = if mesh.indices.is_empty() {
                    face + corner
                } else {
                    mesh.indices[face + corner] as usize
                };
                let position = mesh.vertices[index].position;
                *slot = matrix
                    .transform_point3(Vec3::from_array(position))
                    .to_array();
            }
            triangles.push(triangle);
        }
    }
    triangles
}

#[allow(dead_code)]
fn canonical_triangles(triangles: &[[[f32; 3]; 3]]) -> Vec<[[i64; 3]; 3]> {
    let quantize = |v: f32| (f64::from(v) * 1000.0).round() as i64;
    let mut canonical: Vec<[[i64; 3]; 3]> = triangles
        .iter()
        .map(|triangle| {
            let mut tri = triangle.map(|p| [quantize(p[0]), quantize(p[1]), quantize(p[2])]);
            tri.sort();
            tri
        })
        .collect();
    canonical.sort();
    canonical
}

#[allow(dead_code)]
fn assert_geometry_matches(expected: &Scene, actual: &Scene) {
    let expected = scene_triangle_positions(expected);
    let actual = scene_triangle_positions(actual);
    assert_eq!(
        canonical_triangles(&actual),
        canonical_triangles(&expected),
        "triangle geometry mismatch"
    );
}

#[allow(dead_code)]
fn obj_cube_scene() -> Scene {
    let fixture = std::path::Path::new("models")
        .join("formats")
        .join("cube.obj");
    if fixture.is_file() {
        if let Ok(scene) = quick3d::objloader::load_obj_scene(&fixture) {
            return scene;
        }
    }
    static NEXT_OBJ_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let id = NEXT_OBJ_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "quick3d_export_chain_{}_{}.obj",
        std::process::id(),
        id
    ));
    let obj = "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 2 3\nf 1 4 2\n";
    std::fs::write(&path, obj).expect("write inline OBJ");
    let scene = quick3d::objloader::load_obj_scene(&path).expect("inline OBJ should load");
    let _ = std::fs::remove_file(&path);
    scene
}

// --- Empty scene -----------------------------------------------------------

#[cfg(feature = "format-stl")]
#[test]
fn stl_export_rejects_empty_scene() {
    let scene = empty_scene();
    let mut bytes = Vec::new();
    assert!(quick3d::export::export_stl(&scene, &mut bytes).is_err());
    assert!(bytes.is_empty());
}

#[cfg(feature = "format-ply")]
#[test]
fn ply_export_rejects_empty_scene() {
    let scene = empty_scene();
    let mut bytes = Vec::new();
    assert!(quick3d::export::export_ply(&scene, &mut bytes).is_err());
    assert!(bytes.is_empty());
}

#[cfg(feature = "format-3mf")]
#[test]
fn three_mf_export_rejects_empty_scene() {
    let scene = empty_scene();
    let mut cursor = std::io::Cursor::new(Vec::new());
    assert!(quick3d::export::export_3mf(&scene, &mut cursor).is_err());
    assert!(cursor.into_inner().is_empty());
}

// --- Zero-triangle mesh ----------------------------------------------------

#[cfg(feature = "format-stl")]
#[test]
fn stl_export_rejects_zero_triangle_mesh() {
    let scene = zero_triangle_scene();
    let mut bytes = Vec::new();
    assert!(quick3d::export::export_stl(&scene, &mut bytes).is_err());
}

#[cfg(feature = "format-ply")]
#[test]
fn ply_export_rejects_zero_triangle_mesh() {
    let scene = zero_triangle_scene();
    let mut bytes = Vec::new();
    assert!(quick3d::export::export_ply(&scene, &mut bytes).is_err());
}

#[cfg(feature = "format-3mf")]
#[test]
fn three_mf_export_rejects_zero_triangle_mesh() {
    let scene = zero_triangle_scene();
    let mut cursor = std::io::Cursor::new(Vec::new());
    assert!(quick3d::export::export_3mf(&scene, &mut cursor).is_err());
}

// --- Unindexed mesh (indices empty, sequential vertices) -------------------

#[cfg(feature = "format-stl")]
#[test]
fn stl_export_accepts_unindexed_mesh() {
    let scene = unindexed_scene();
    let mut bytes = Vec::new();
    quick3d::export::export_stl(&scene, &mut bytes).unwrap();
    let loaded = quick3d::formats::load_stl_scene(&mut std::io::Cursor::new(bytes), "unindexed")
        .expect("reimport unindexed STL");
    assert_geometry_matches(&scene, &loaded);
}

#[cfg(feature = "format-ply")]
#[test]
fn ply_export_accepts_unindexed_mesh() {
    use ply_rs_bw::parser::Parser;
    use ply_rs_bw::ply::{DefaultElement, Property};

    let scene = unindexed_scene();
    let mut bytes = Vec::new();
    quick3d::export::export_ply(&scene, &mut bytes).unwrap();
    let parsed = Parser::<DefaultElement>::new()
        .read_ply(&mut std::io::Cursor::new(bytes))
        .unwrap();
    let positions = parsed.payload["vertex"]
        .iter()
        .map(|vertex| {
            ["x", "y", "z"].map(|axis| match vertex.get(axis) {
                Some(Property::Float(value)) => *value,
                property => panic!("unexpected PLY position property: {property:?}"),
            })
        })
        .collect::<Vec<_>>();
    assert_eq!(
        positions,
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    );
    assert_eq!(parsed.payload["face"].len(), 1);
}

#[cfg(feature = "format-3mf")]
#[test]
fn three_mf_export_accepts_unindexed_mesh() {
    let scene = unindexed_scene();
    let mut cursor = std::io::Cursor::new(Vec::new());
    quick3d::export::export_3mf(&scene, &mut cursor).unwrap();
    let loaded = quick3d::formats::load_3mf_scene(std::io::Cursor::new(cursor.into_inner()))
        .expect("reimport unindexed 3MF");
    assert_geometry_matches(&scene, &loaded);
}

// --- Non-finite transforms / positions --------------------------------------

#[allow(dead_code)]
fn non_finite_scene() -> Scene {
    let base = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    scene_with(vec![
        mesh_with(
            "nan-transform",
            base.to_vec(),
            vec![0, 1, 2],
            Mat4::from_translation(Vec3::new(f32::NAN, 0.0, 0.0)),
        ),
        mesh_with(
            "inf-position",
            vec![
                [0.0, 0.0, 0.0],
                [f32::INFINITY, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            vec![0, 1, 2],
            Mat4::IDENTITY,
        ),
        mesh_with(
            "nan-position",
            vec![[0.0, 0.0, 0.0], [0.0, f32::NAN, 0.0], [0.0, 1.0, 0.0]],
            vec![0, 1, 2],
            Mat4::IDENTITY,
        ),
        mesh_with(
            "inf-matrix",
            base.to_vec(),
            vec![0, 1, 2],
            Mat4::from_scale(Vec3::new(f32::INFINITY, 1.0, 1.0)),
        ),
    ])
}

#[cfg(feature = "format-stl")]
#[test]
fn stl_export_rejects_non_finite_geometry() {
    for mesh in non_finite_scene().meshes {
        let scene = scene_with(vec![mesh]);
        let mut bytes = Vec::new();
        assert!(
            quick3d::export::export_stl(&scene, &mut bytes).is_err(),
            "STL export should reject non-finite geometry"
        );
    }
}

#[cfg(feature = "format-ply")]
#[test]
fn ply_export_rejects_non_finite_geometry() {
    for mesh in non_finite_scene().meshes {
        let scene = scene_with(vec![mesh]);
        let mut bytes = Vec::new();
        assert!(
            quick3d::export::export_ply(&scene, &mut bytes).is_err(),
            "PLY export should reject non-finite geometry"
        );
    }
}

#[cfg(feature = "format-3mf")]
#[test]
fn three_mf_export_rejects_non_finite_geometry() {
    for mesh in non_finite_scene().meshes {
        let scene = scene_with(vec![mesh]);
        let mut cursor = std::io::Cursor::new(Vec::new());
        assert!(
            quick3d::export::export_3mf(&scene, &mut cursor).is_err(),
            "3MF export should reject non-finite geometry"
        );
    }
}

// --- Writer failure propagation ---------------------------------------------

#[cfg(feature = "format-stl")]
#[test]
fn stl_export_propagates_writer_failure() {
    let scene = translated_mesh_scene();
    for fail_after in [0usize, 16, 64] {
        let mut writer = FailingWriter::new(fail_after);
        assert!(
            quick3d::export::export_stl(&scene, &mut writer).is_err(),
            "STL export should propagate writer failure after {fail_after} bytes"
        );
    }
}

#[cfg(feature = "format-ply")]
#[test]
fn ply_export_propagates_writer_failure() {
    let scene = translated_mesh_scene();
    for fail_after in [0usize, 16, 64] {
        let mut writer = FailingWriter::new(fail_after);
        assert!(
            quick3d::export::export_ply(&scene, &mut writer).is_err(),
            "PLY export should propagate writer failure after {fail_after} bytes"
        );
    }
}

#[cfg(feature = "format-3mf")]
#[test]
fn three_mf_export_propagates_writer_failure() {
    let scene = translated_mesh_scene();
    for fail_after in [0usize, 16, 64] {
        let mut writer = FailingWriter::new(fail_after);
        assert!(
            quick3d::export::export_3mf(&scene, &mut writer).is_err(),
            "3MF export should propagate writer failure after {fail_after} bytes"
        );
    }
}

// --- Byte-for-byte determinism ---------------------------------------------

#[cfg(feature = "format-stl")]
#[test]
fn stl_export_is_byte_deterministic() {
    let scene = translated_mesh_scene();
    let mut first = Vec::new();
    let mut second = Vec::new();
    quick3d::export::export_stl(&scene, &mut first).unwrap();
    quick3d::export::export_stl(&scene, &mut second).unwrap();
    assert_eq!(first, second);
    assert!(!first.is_empty());
}

#[cfg(feature = "format-ply")]
#[test]
fn ply_export_is_byte_deterministic() {
    let scene = translated_mesh_scene();
    let mut first = Vec::new();
    let mut second = Vec::new();
    quick3d::export::export_ply(&scene, &mut first).unwrap();
    quick3d::export::export_ply(&scene, &mut second).unwrap();
    assert_eq!(first, second);
    assert!(!first.is_empty());
}

#[cfg(feature = "format-3mf")]
#[test]
fn three_mf_export_is_byte_deterministic() {
    let scene = translated_mesh_scene();
    let mut first = std::io::Cursor::new(Vec::new());
    let mut second = std::io::Cursor::new(Vec::new());
    quick3d::export::export_3mf(&scene, &mut first).unwrap();
    quick3d::export::export_3mf(&scene, &mut second).unwrap();
    assert_eq!(first.into_inner(), second.into_inner());
}

// --- Degenerate triangles --------------------------------------------------

#[cfg(feature = "format-stl")]
#[test]
fn stl_export_handles_degenerate_triangles() {
    let scene = degenerate_scene();
    let mut bytes = Vec::new();
    quick3d::export::export_stl(&scene, &mut bytes).unwrap();
    let loaded = quick3d::formats::load_stl_scene(&mut std::io::Cursor::new(bytes), "degenerate")
        .expect("reimport degenerate STL");
    assert_geometry_matches(&scene, &loaded);
    let normal = loaded.meshes[0].vertices[0].normal;
    assert!(
        normal.iter().all(|component| component.is_finite()),
        "degenerate normal should be finite: {normal:?}"
    );
}

#[cfg(feature = "format-ply")]
#[test]
fn ply_export_handles_degenerate_triangles() {
    use ply_rs_bw::parser::Parser;
    use ply_rs_bw::ply::{DefaultElement, Property};

    let scene = degenerate_scene();
    let mut bytes = Vec::new();
    quick3d::export::export_ply(&scene, &mut bytes).unwrap();
    let parsed = Parser::<DefaultElement>::new()
        .read_ply(&mut std::io::Cursor::new(bytes))
        .unwrap();
    for vertex in &parsed.payload["vertex"] {
        let normal = ["nx", "ny", "nz"].map(|axis| match vertex.get(axis) {
            Some(Property::Float(value)) => *value,
            property => panic!("unexpected PLY normal property: {property:?}"),
        });
        assert_eq!(normal, [0.0, 0.0, 0.0]);
    }
}

#[cfg(feature = "format-3mf")]
#[test]
fn three_mf_export_handles_degenerate_triangles() {
    let scene = degenerate_scene();
    let mut cursor = std::io::Cursor::new(Vec::new());
    quick3d::export::export_3mf(&scene, &mut cursor).unwrap();
    let loaded = quick3d::formats::load_3mf_scene(std::io::Cursor::new(cursor.into_inner()))
        .expect("reimport degenerate 3MF");
    assert_geometry_matches(&scene, &loaded);
}

// --- OBJ -> export -> reimport chains --------------------------------------

#[cfg(feature = "format-stl")]
#[test]
fn obj_export_reimport_chain_stl() {
    let source = obj_cube_scene();
    assert!(!source.meshes.is_empty());
    let mut bytes = Vec::new();
    quick3d::export::export_stl(&source, &mut bytes).unwrap();
    let reimported =
        quick3d::formats::load_stl_scene(&mut std::io::Cursor::new(bytes), "cube-chain")
            .expect("reimport OBJ-derived STL");
    assert_geometry_matches(&source, &reimported);
}

#[cfg(feature = "format-3mf")]
#[test]
fn obj_export_reimport_chain_3mf() {
    let source = obj_cube_scene();
    assert!(!source.meshes.is_empty());
    let mut cursor = std::io::Cursor::new(Vec::new());
    quick3d::export::export_3mf(&source, &mut cursor).unwrap();
    let reimported = quick3d::formats::load_3mf_scene(std::io::Cursor::new(cursor.into_inner()))
        .expect("reimport OBJ-derived 3MF");
    assert_geometry_matches(&source, &reimported);
}

#[cfg(feature = "format-ply")]
#[test]
fn obj_export_reimport_chain_ply() {
    use ply_rs_bw::parser::Parser;
    use ply_rs_bw::ply::{DefaultElement, Property};

    let source = obj_cube_scene();
    let expected = scene_triangle_positions(&source);
    assert!(!expected.is_empty());
    let mut bytes = Vec::new();
    quick3d::export::export_ply(&source, &mut bytes).unwrap();
    let parsed = Parser::<DefaultElement>::new()
        .read_ply(&mut std::io::Cursor::new(bytes))
        .expect("parse OBJ-derived PLY");
    let positions: Vec<[f32; 3]> = parsed.payload["vertex"]
        .iter()
        .map(|vertex| {
            ["x", "y", "z"].map(|axis| match vertex.get(axis) {
                Some(Property::Float(value)) => *value,
                property => panic!("unexpected PLY position property: {property:?}"),
            })
        })
        .collect();
    let faces: Vec<[[f32; 3]; 3]> = parsed.payload["face"]
        .iter()
        .map(|face| match face.get("vertex_indices") {
            Some(Property::ListInt(indices)) if indices.len() == 3 => [
                positions[indices[0] as usize],
                positions[indices[1] as usize],
                positions[indices[2] as usize],
            ],
            property => panic!("unexpected PLY face property: {property:?}"),
        })
        .collect();
    assert_eq!(canonical_triangles(&faces), canonical_triangles(&expected));
}
