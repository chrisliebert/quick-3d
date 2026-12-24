use std::fs;
use std::path::{Path, PathBuf};

use quick3d::objloader::load_obj_scene;

fn fixture(name: &str) -> PathBuf {
    let path = Path::new("models").join("formats").join(name);
    assert!(
        path.is_file(),
        "missing downloaded fixture {} (run python scripts/test_format_assets.py)",
        path.display()
    );
    path
}

fn assert_decodes_image(name: &str) {
    let path = fixture(name);
    let bytes = fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let image = quick3d::dbloader::decode_image_bytes(name, &bytes)
        .unwrap_or_else(|e| panic!("decode {}: {e}", path.display()));
    assert!(
        image.width() > 0 && image.height() > 0,
        "empty image: {name}"
    );
}

fn assert_scene_geometry_preserved(
    expected: &quick3d::scene::Scene,
    actual: &quick3d::scene::Scene,
) {
    assert_eq!(actual.materials, expected.materials);
    assert_eq!(actual.images, expected.images);
    assert_eq!(actual.meshes.len(), expected.meshes.len());
    for (expected_mesh, actual_mesh) in expected.meshes.iter().zip(&actual.meshes) {
        assert_eq!(actual_mesh.name, expected_mesh.name);
        assert_eq!(actual_mesh.material_index, expected_mesh.material_index);
        assert_eq!(actual_mesh.radius, expected_mesh.radius);
        assert_eq!(actual_mesh.center, expected_mesh.center);
        assert_eq!(*actual_mesh.matrix.borrow(), *expected_mesh.matrix.borrow());
        assert_eq!(actual_mesh.vertices, expected_mesh.vertices);
    }
}

#[test]
fn downloaded_obj_and_mtl_load_into_scene() {
    let scene = load_obj_scene(fixture("cube.obj")).expect("downloaded OBJ/MTL should load");
    assert!(!scene.meshes.is_empty());
    assert!(scene
        .materials
        .iter()
        .any(|material| material.name == "red"));
}

#[cfg(feature = "format-gltf")]
#[test]
fn downloaded_gltf_is_inspected() {
    let summary = quick3d::formats::inspect_gltf_file(fixture("Triangle.gltf"))
        .expect("downloaded glTF should parse");
    assert_eq!(summary.meshes, 1);
    assert!(summary.nodes > 0);
}

#[cfg(feature = "format-gltf")]
#[test]
fn downloaded_glb_is_inspected() {
    let summary = quick3d::formats::inspect_gltf_file(fixture("Box.glb"))
        .expect("downloaded GLB should parse");
    assert_eq!(summary.meshes, 1);
    assert!(summary.materials > 0);
}

#[cfg(feature = "format-fbx")]
#[test]
fn downloaded_binary_fbx_is_inspected() {
    let summary = quick3d::formats::inspect_fbx_file(fixture("vCube.fbx"))
        .expect("downloaded FBX should parse");
    assert!((summary.major, summary.minor) >= (7, 4));
    assert!(summary.total_nodes > 0);
}

#[cfg(feature = "format-dae")]
#[test]
fn downloaded_collada_is_inspected() {
    let summary = quick3d::formats::inspect_dae_file(fixture("stormtrooper.dae"))
        .expect("downloaded COLLADA should parse");
    assert!(summary.geometries > 0);
}

#[cfg(feature = "format-usd")]
#[test]
fn downloaded_usda_is_inspected() {
    let summary = quick3d::formats::inspect_usda_file(fixture("HelloWorld.usda"))
        .expect("downloaded USDA should parse");
    assert!(summary.has_root_prim);
}

#[cfg(feature = "format-stl")]
#[test]
fn downloaded_stl_loads_into_scene() {
    let scene = quick3d::formats::load_stl_file(fixture("pr2_head_pan.stl"))
        .expect("downloaded STL should load");
    assert!(!scene.meshes.is_empty());
    assert!(!scene.meshes[0].indices.is_empty());
}

#[cfg(feature = "format-ply")]
#[test]
fn downloaded_ply_is_inspected() {
    let summary = quick3d::formats::inspect_ply_file(fixture("dolphins.ply"))
        .expect("downloaded PLY should parse");
    assert!(summary.vertices > 0 && summary.faces > 0);
}

#[cfg(feature = "format-blend")]
#[test]
fn downloaded_blend_is_inspected() {
    let summary = quick3d::formats::inspect_blend_file(fixture("4_2.blend"))
        .expect("downloaded Blender file should parse");
    assert!(summary.objects > 0);
}

#[cfg(feature = "format-3mf")]
#[test]
fn downloaded_3mf_loads_into_scene() {
    let scene = quick3d::formats::load_3mf_file(fixture("cube_gears.3mf"))
        .expect("downloaded 3MF should load");
    assert!(!scene.meshes.is_empty());
    assert!(scene.meshes.iter().all(|mesh| !mesh.indices.is_empty()));
}

#[cfg(feature = "format-ktx2")]
#[test]
fn downloaded_ktx2_is_inspected() {
    let summary = quick3d::formats::inspect_ktx2_file(fixture("test_tex.ktx2"))
        .expect("downloaded KTX2 should parse");
    assert!(summary.width > 0 && summary.height > 0);
    assert!(summary.level_count > 0);
}

#[test]
fn downloaded_png_decodes() {
    assert_decodes_image("acid2.png");
}

#[test]
fn downloaded_jpeg_decodes() {
    assert_decodes_image("test.jpg");
}

#[test]
fn downloaded_tga_decodes() {
    assert_decodes_image("b5-attrib.tga");
}

#[test]
fn downloaded_bmp_decodes() {
    assert_decodes_image("Info_R8_G8_B8.bmp");
}

#[cfg(feature = "image-webp")]
#[test]
fn downloaded_webp_decodes() {
    assert_decodes_image("1.webp");
}

#[cfg(feature = "image-hdr")]
#[test]
fn downloaded_hdr_decodes() {
    assert_decodes_image("blouberg_sunrise_2_1k.hdr");
}

#[cfg(feature = "image-tiff")]
#[test]
fn downloaded_tiff_decodes() {
    assert_decodes_image("minisblack-1c-8b.tiff");
}

#[cfg(feature = "image-exr")]
#[test]
fn downloaded_exr_decodes() {
    assert_decodes_image("piz_compressed.exr");
}

#[cfg(feature = "image-dds")]
#[test]
fn downloaded_dds_decodes() {
    assert_decodes_image("disturb_dxt1_nomip.dds");
}

#[cfg(feature = "image-qoi")]
#[test]
fn downloaded_qoi_decodes() {
    assert_decodes_image("basic-test.qoi");
}

#[test]
fn downloaded_obj_scene_roundtrips_all_binary_scene_formats() {
    let scene = load_obj_scene(fixture("cube.obj")).expect("downloaded OBJ should load");
    let bin = TempFile::new("bin");
    let gzip = TempFile::new("bin.gz");
    let q3d2 = TempFile::new("q3d2.bin");

    scene
        .to_binary_file(bin.path.to_string_lossy().into_owned())
        .expect("write binary scene");
    scene
        .to_compressed_binary_file(gzip.path.to_string_lossy().into_owned())
        .expect("write compressed scene");
    {
        let file = fs::File::create(&q3d2.path).expect("create Q3D2 scene");
        let mut writer = std::io::BufWriter::new(file);
        scene.write_q3d2(&mut writer).expect("write Q3D2 scene");
    }

    let binary = quick3d::scene::Scene::from_binary_file(bin.path.to_string_lossy().into_owned())
        .expect("load binary scene");
    let compressed = quick3d::scene::Scene::from_compressed_binary_file(
        gzip.path.to_string_lossy().into_owned(),
    )
    .expect("load compressed scene");
    let cached = quick3d::scene::Scene::from_binary_file(q3d2.path.to_string_lossy().into_owned())
        .expect("load Q3D2 scene");
    assert_scene_geometry_preserved(&scene, &binary);
    assert_scene_geometry_preserved(&scene, &compressed);
    assert_scene_geometry_preserved(&scene, &cached);
    assert_eq!(binary, compressed);
}

#[cfg(feature = "sqlite")]
#[test]
fn downloaded_obj_scene_roundtrips_quick3d_sqlite() {
    let scene = load_obj_scene(fixture("cube.obj")).expect("downloaded OBJ should load");
    let db = TempFile::new("db");
    quick3d::dbloader::save_scene_to_sqlite(&scene, &db.path).expect("write Quick3D SQLite scene");
    let loaded =
        quick3d::dbloader::DBLoader::new(db.path.to_str().expect("temporary path should be UTF-8"))
            .expect("open Quick3D SQLite scene")
            .load_scene()
            .expect("load Quick3D SQLite scene");
    assert_eq!(loaded.meshes.len(), scene.meshes.len());
    assert_eq!(loaded.materials.len(), scene.materials.len());
    assert!(loaded.meshes.iter().all(|mesh| !mesh.vertices.is_empty()));
}

struct TempFile {
    path: PathBuf,
}

impl TempFile {
    fn new(extension: &str) -> Self {
        static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let id = NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let filename = format!(
            "quick3d_asset_formats_{}_{}.{}",
            std::process::id(),
            id,
            extension
        );
        Self {
            path: std::env::temp_dir().join(filename),
        }
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}
