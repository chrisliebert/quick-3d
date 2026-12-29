//! Import -> export -> import round-trip coverage.
//!
//! Every scene that can be imported (OBJ, STL, 3MF) is exported to each
//! enabled mesh format and re-imported; triangle geometry (positions *and*
//! winding) must survive each hop. Exportable formats are also chained
//! through one another to prove fidelity holds across multiple hops.
//!
//! # What is compared
//!
//! [`assert_geometry_matches`] compares world-space triangles: mesh matrices
//! are applied, positions are quantised to 1e-3, corners of a triangle are
//! sorted and the triangle list is sorted, so mesh boundaries, vertex order,
//! indexing and vertex duplication are ignored. A parity bit tied to the
//! stored vertex order makes the comparison winding-sensitive.
//!
//! Triangle *winding* is checked, but stored vertex *normals* are not: an
//! adapter that wrote a normal contradicting its winding would not be caught
//! here.
//!
//! # Expected lossy behaviour per format
//!
//! | Hop | Keeps | Loses / changes |
//! |-----|-------|-----------------|
//! | STL | triangles, winding, flat face normals | materials, UVs, stored vertex normals, mesh boundaries (one mesh per file), empty meshes, transforms (baked into positions) |
//! | PLY | triangles, winding, flat face normals | materials, UVs, stored vertex normals, vertex sharing (duplicated per triangle), mesh boundaries (one mesh), empty meshes, transforms (baked) |
//! | 3MF | triangles, winding, mesh count and names, flat face normals | materials, UVs, stored vertex normals, empty meshes (skipped on export), transforms (baked) |
//! | Q3D2 (`write_q3d2`) | vertices (positions, normals, UVs), indices, mesh names, material index, basic material fields | modern PBR/alpha material fields |
//! | Legacy binary (`encode_to_writer`) | vertices, mesh names, material index, basic material fields | indices (re-imported as empty), modern PBR/alpha material fields |
//!
//! The mesh formats are lossy by design: they are interchange formats for
//! triangle soup, so these tests assert that geometry survives and nothing
//! else. The native formats are where the rest of the scene is expected to
//! survive, so that is where the non-geometric fields are asserted.
//!
//! Feature gates: the STL, PLY and 3MF hops need `format-stl`, `format-ply`
//! and `format-3mf` respectively; with none of them enabled only the native
//! binary test runs.
//!
//! The `downloaded_*` tests need fixtures from `models/formats` (ignored by
//! git; fetched by `python scripts/test_format_assets.py`). When a fixture is
//! absent they print a skip line and pass, so plain `cargo test` stays green
//! in CI; the `asset-format-e2e` job exercises the fixture-backed path.

#[cfg(any(feature = "format-stl", feature = "format-ply", feature = "format-3mf"))]
use glam::Mat4;
use glam::Vec3;
use quick3d::common::Mesh;
#[cfg(any(feature = "format-stl", feature = "format-ply", feature = "format-3mf"))]
use quick3d::common::{Material, Vertex8f32};
use quick3d::scene::Scene;
#[cfg(any(feature = "format-stl", feature = "format-ply", feature = "format-3mf"))]
use std::cell::RefCell;
use std::path::{Path, PathBuf};

type Tri = [[f32; 3]; 3];

// --- geometry helpers -------------------------------------------------------

fn quantize(value: f32) -> i64 {
    (f64::from(value) * 1000.0).round() as i64
}

fn mesh_triangles(mesh: &Mesh) -> Vec<Tri> {
    let matrix = *mesh.matrix.borrow();
    let index_count = if mesh.indices.is_empty() {
        mesh.vertices.len()
    } else {
        mesh.indices.len()
    };
    let mut triangles = Vec::new();
    for first in (0..index_count).step_by(3) {
        let mut triangle = [[0.0; 3]; 3];
        for (corner, slot) in triangle.iter_mut().enumerate() {
            let index = if mesh.indices.is_empty() {
                first + corner
            } else {
                mesh.indices[first + corner] as usize
            };
            let position = matrix.transform_point3(Vec3::from_array(mesh.vertices[index].position));
            *slot = position.to_array();
        }
        triangles.push(triangle);
    }
    triangles
}

fn scene_triangles(scene: &Scene) -> Vec<Tri> {
    scene.meshes.iter().flat_map(mesh_triangles).collect()
}

/// Order-independent, winding-sensitive triangle comparison at 1e-3 tolerance.
///
/// Each triangle is keyed by its three corners (quantised, sorted so vertex
/// order does not matter) plus a parity bit recording whether the sorted order
/// is an even or an odd permutation of the stored vertex order. Two triangles
/// therefore compare equal only if they span the same corners *and* wind the
/// same way, so a triangle whose winding was reversed on one hop is reported
/// as a mismatch.
fn canonical_triangles(triangles: &[Tri]) -> Vec<([[i64; 3]; 3], bool)> {
    let mut canonical: Vec<([[i64; 3]; 3], bool)> = triangles
        .iter()
        .map(|triangle| {
            let mut tri = triangle.map(|p| p.map(quantize));
            let parity = sort_parity(&mut tri);
            (tri, parity)
        })
        .collect();
    canonical.sort();
    canonical
}

/// Sort three corners with an exchange sort and return the parity of the
/// swaps applied (false = even permutation, true = odd).
fn sort_parity(tri: &mut [[i64; 3]; 3]) -> bool {
    let mut odd = false;
    for _ in 0..3 {
        if tri[0] > tri[1] {
            tri.swap(0, 1);
            odd = !odd;
        }
        if tri[1] > tri[2] {
            tri.swap(1, 2);
            odd = !odd;
        }
    }
    odd
}

fn assert_geometry_matches(expected: &Scene, actual: &Scene) {
    assert_eq!(
        canonical_triangles(&scene_triangles(actual)),
        canonical_triangles(&scene_triangles(expected)),
        "triangle geometry mismatch (position or winding)"
    );
}

/// Return the path to a downloaded fixture, or `None` when the fixture has
/// not been fetched (`python scripts/test_format_assets.py` downloads them;
/// CI only fetches fixtures for the dedicated e2e job).
fn optional_fixture(name: &str) -> Option<PathBuf> {
    let path = Path::new("models").join("formats").join(name);
    path.is_file().then_some(path)
}

#[cfg(any(feature = "format-stl", feature = "format-ply", feature = "format-3mf"))]
fn transformed_multi_mesh_scene() -> Vec<Mesh> {
    vec![
        mesh_with(
            "translated",
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            vec![0, 1, 2],
            Mat4::from_translation(Vec3::new(5.0, -2.0, 3.0)),
        ),
        mesh_with(
            "rotated_scaled",
            vec![
                [0.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [0.0, 2.0, 0.0],
                [0.0, 0.0, 2.0],
            ],
            vec![0, 2, 1, 0, 3, 2],
            Mat4::from_scale(Vec3::new(1.5, 1.5, 1.5))
                * Mat4::from_rotation_y(0.7)
                * Mat4::from_translation(Vec3::new(-4.0, 1.0, 0.5)),
        ),
        mesh_with("empty", Vec::new(), Vec::new(), Mat4::IDENTITY),
    ]
}

#[cfg(any(feature = "format-stl", feature = "format-ply", feature = "format-3mf"))]
fn mesh_with(name: &str, positions: Vec<[f32; 3]>, indices: Vec<u32>, matrix: Mat4) -> Mesh {
    Mesh {
        name: name.to_string(),
        vertices: positions
            .into_iter()
            .map(|position| Vertex8f32 {
                position,
                normal: [0.0, 0.0, 1.0],
                texcoord: [0.25, 0.75],
            })
            .collect(),
        indices,
        material_index: 0,
        radius: 1.0,
        center: [0.0, 0.0, 0.0],
        matrix: RefCell::new(matrix),
        lods: Vec::new(),
    }
}

#[cfg(any(feature = "format-stl", feature = "format-ply", feature = "format-3mf"))]
fn scene_with(meshes: Vec<Mesh>) -> Scene {
    Scene {
        materials: vec![Material::new("test", [1.0, 1.0, 1.0], "")],
        meshes,
        images: Vec::new(),
    }
}

// --- per-format encode/decode adapters (need the matching import feature) --- --------------------------------------

#[cfg(feature = "format-stl")]
fn stl_roundtrip(scene: &Scene) -> Scene {
    let mut bytes = Vec::new();
    quick3d::export::export_stl(scene, &mut bytes).expect("export STL");
    quick3d::formats::load_stl_scene(&mut std::io::Cursor::new(bytes), "stl_hop")
        .expect("import STL")
}

#[cfg(feature = "format-ply")]
fn ply_roundtrip(scene: &Scene) -> Scene {
    use ply_rs_bw::parser::Parser;
    use ply_rs_bw::ply::{DefaultElement, Property};

    let mut bytes = Vec::new();
    quick3d::export::export_ply(scene, &mut bytes).expect("export PLY");
    let parsed = Parser::<DefaultElement>::new()
        .read_ply(&mut std::io::Cursor::new(bytes))
        .expect("import PLY");
    let positions: Vec<[f32; 3]> = parsed.payload["vertex"]
        .iter()
        .map(|vertex| {
            ["x", "y", "z"].map(|axis| match vertex.get(axis) {
                Some(Property::Float(value)) => *value,
                property => panic!("unexpected PLY position property: {property:?}"),
            })
        })
        .collect();
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    for face in &parsed.payload["face"] {
        let Property::ListInt(corners) = face.get("vertex_indices").expect("face indices") else {
            panic!("unexpected PLY face property");
        };
        assert_eq!(corners.len(), 3);
        for &corner in corners {
            indices.push(vertices.len() as u32);
            vertices.push(Vertex8f32 {
                position: positions[corner as usize],
                normal: [0.0; 3],
                texcoord: [0.0; 2],
            });
        }
    }
    scene_with(vec![Mesh {
        name: "ply_hop".to_string(),
        vertices,
        indices,
        material_index: 0,
        radius: 1.0,
        center: [0.0; 3],
        matrix: RefCell::new(Mat4::IDENTITY),
        lods: Vec::new(),
    }])
}

#[cfg(feature = "format-3mf")]
fn three_mf_roundtrip(scene: &Scene) -> Scene {
    let mut cursor = std::io::Cursor::new(Vec::new());
    quick3d::export::export_3mf(scene, &mut cursor).expect("export 3MF");
    quick3d::formats::load_3mf_scene(cursor).expect("import 3MF")
}

/// Export `scene` to `format` and import it back.
#[cfg(any(feature = "format-stl", feature = "format-ply", feature = "format-3mf"))]
#[allow(dead_code)]
fn hop(scene: &Scene, format: Format) -> Scene {
    match format {
        #[cfg(feature = "format-stl")]
        Format::Stl => stl_roundtrip(scene),
        #[cfg(feature = "format-ply")]
        Format::Ply => ply_roundtrip(scene),
        #[cfg(feature = "format-3mf")]
        Format::ThreeMf => three_mf_roundtrip(scene),
    }
}

#[allow(dead_code)]
#[derive(Clone, Copy)]
enum Format {
    #[cfg(feature = "format-stl")]
    Stl,
    #[cfg(feature = "format-ply")]
    Ply,
    #[cfg(feature = "format-3mf")]
    ThreeMf,
}

#[cfg(any(feature = "format-stl", feature = "format-ply", feature = "format-3mf"))]
#[allow(dead_code, clippy::vec_init_then_push)]
fn all_formats() -> Vec<Format> {
    let mut formats = Vec::new();
    #[cfg(feature = "format-stl")]
    formats.push(Format::Stl);
    #[cfg(feature = "format-ply")]
    formats.push(Format::Ply);
    #[cfg(feature = "format-3mf")]
    formats.push(Format::ThreeMf);
    formats
}

// --- synthetic scene: every export -> import hop ---------------------------

#[cfg(any(feature = "format-stl", feature = "format-ply", feature = "format-3mf"))]
#[test]
fn synthetic_scene_survives_every_export_import_hop() {
    let source = scene_with(transformed_multi_mesh_scene());
    for format in all_formats() {
        let roundtripped = hop(&source, format);
        assert_geometry_matches(&source, &roundtripped);
    }
}

/// Repeated passes through the same format must not accumulate drift.
#[cfg(any(feature = "format-stl", feature = "format-ply", feature = "format-3mf"))]
#[test]
fn synthetic_scene_survives_repeated_hops_in_each_format() {
    let source = scene_with(transformed_multi_mesh_scene());
    for format in all_formats() {
        let mut current = hop(&source, format);
        for _ in 0..4 {
            current = hop(&current, format);
        }
        assert_geometry_matches(&source, &current);
    }
}

/// Every ordered pair of distinct formats, chained.
#[cfg(any(
    all(feature = "format-stl", feature = "format-ply"),
    all(feature = "format-ply", feature = "format-3mf"),
    all(feature = "format-stl", feature = "format-3mf")
))]
#[test]
fn synthetic_scene_survives_two_hop_chains() {
    let source = scene_with(transformed_multi_mesh_scene());
    for first in all_formats() {
        for second in all_formats() {
            let chain = hop(&hop(&source, first), second);
            assert_geometry_matches(&source, &chain);
        }
    }
}

/// STL -> PLY -> 3MF -> STL, and the reverse order.
#[cfg(all(feature = "format-stl", feature = "format-ply", feature = "format-3mf"))]
#[test]
fn synthetic_scene_survives_full_three_format_chain() {
    let source = scene_with(transformed_multi_mesh_scene());
    let forward = hop(
        &hop(&hop(&source, Format::Stl), Format::Ply),
        Format::ThreeMf,
    );
    let reverse = hop(
        &hop(&hop(&source, Format::ThreeMf), Format::Ply),
        Format::Stl,
    );
    assert_geometry_matches(&source, &forward);
    assert_geometry_matches(&source, &reverse);
}

#[cfg(feature = "format-3mf")]
#[test]
fn three_mf_roundtrip_preserves_mesh_count_and_names() {
    let source = scene_with(transformed_multi_mesh_scene());
    let names: Vec<String> = source
        .meshes
        .iter()
        .filter(|mesh| !mesh_triangles(mesh).is_empty())
        .map(|mesh| mesh.name.clone())
        .collect();
    let roundtripped = three_mf_roundtrip(&source);
    assert_eq!(
        roundtripped
            .meshes
            .iter()
            .map(|mesh| mesh.name.as_str())
            .collect::<Vec<_>>(),
        names
    );
}

// --- OBJ -> every export -> import -----------------------------------------

#[cfg(any(feature = "format-stl", feature = "format-ply", feature = "format-3mf"))]
#[test]
fn downloaded_obj_survives_every_export_import_hop() {
    let Some(source) = optional_fixture("cube.obj")
        .map(|path| quick3d::objloader::load_obj_scene(&path).expect("OBJ should load"))
    else {
        eprintln!("skipping: models/formats fixtures not downloaded");
        return;
    };
    for format in all_formats() {
        let roundtripped = hop(&source, format);
        assert_geometry_matches(&source, &roundtripped);
    }
}

// --- downloaded STL / 3MF fixtures: import -> export -> import --------------

#[cfg(feature = "format-stl")]
#[test]
fn downloaded_stl_survives_every_export_import_hop() {
    let Some(source) = optional_fixture("pr2_head_pan.stl")
        .map(|path| quick3d::formats::load_stl_file(&path).expect("STL load"))
    else {
        eprintln!("skipping: models/formats fixtures not downloaded");
        return;
    };
    for format in all_formats() {
        let roundtripped = hop(&source, format);
        assert_geometry_matches(&source, &roundtripped);
    }
}

#[cfg(all(feature = "format-stl", feature = "format-3mf"))]
#[test]
fn downloaded_3mf_survives_every_export_import_hop() {
    let Some(source) = optional_fixture("cube_gears.3mf")
        .map(|path| quick3d::formats::load_3mf_file(&path).expect("3MF load"))
    else {
        eprintln!("skipping: models/formats fixtures not downloaded");
        return;
    };
    for format in all_formats() {
        let roundtripped = hop(&source, format);
        assert_geometry_matches(&source, &roundtripped);
    }
}

// --- native binary formats vs. mesh formats ---------------------------------

#[test]
fn native_binary_formats_preserve_what_their_wire_format_allows() {
    // Skip quietly when the downloaded fixtures are absent (plain `cargo
    // test` in CI does not fetch them); the dedicated e2e job covers the
    // fixture-backed path.
    let Some(source) = optional_fixture("cube.obj")
        .map(|path| quick3d::objloader::load_obj_scene(&path).expect("OBJ should load"))
    else {
        eprintln!("skipping: models/formats fixtures not downloaded");
        return;
    };

    // Legacy big-endian `.bin`/`.bin.gz`: stores vertices but not indices, so
    // only the vertex stream is guaranteed to survive.
    let mut bin = Vec::new();
    source.encode_to_writer(&mut bin).expect("encode binary");
    let decoded = Scene::decode_from_reader(&mut bin.as_slice()).expect("decode binary");
    assert_eq!(decoded.materials, source.materials);
    assert_eq!(decoded.images, source.images);
    assert_eq!(decoded.meshes.len(), source.meshes.len());
    for (expected, actual) in source.meshes.iter().zip(&decoded.meshes) {
        assert_eq!(actual.name, expected.name);
        assert_eq!(actual.vertices, expected.vertices);
        assert_eq!(actual.material_index, expected.material_index);
        assert_eq!(actual.radius, expected.radius);
        assert_eq!(actual.center, expected.center);
        assert_eq!(*actual.matrix.borrow(), *expected.matrix.borrow());
        assert!(actual.indices.is_empty());
    }

    // Q3D4 cache (written by `write_q3d2`): stores full PBR materials, indices,
    // and LOD buffers, so triangles and material fields survive exactly.
    let mut q3d4 = Vec::new();
    source.write_q3d2(&mut q3d4).expect("write Q3D4");
    assert!(q3d4.starts_with(b"Q3D4"));
    let cached = Scene::read_q3d4_body(&mut &q3d4[4..]).expect("read Q3D4");
    assert_geometry_matches(&source, &cached);
    for (expected, actual) in source.meshes.iter().zip(&cached.meshes) {
        assert_eq!(actual.name, expected.name);
        assert_eq!(actual.vertices, expected.vertices);
        assert_eq!(actual.indices, expected.indices);
        assert_eq!(actual.material_index, expected.material_index);
    }
}
