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
