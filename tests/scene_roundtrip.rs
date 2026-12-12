use std::cell::RefCell;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use glam::{Mat4, Vec3};
use quick3d::common::{ImageBlob, Material, Mesh, Vertex8f32};
use quick3d::objloader::load_obj_scene;
use quick3d::scene::{Scene, SceneError};

static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(0);

/// RAII guard that removes a temporary file when dropped so tests leave no artifacts behind.
struct TempFileGuard {
    path: PathBuf,
}

impl TempFileGuard {
    fn new(prefix: &str, ext: &str) -> Self {
        let id = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let filename = format!("quick3d_{}_{}_{}.{}", prefix, pid, id, ext);
        Self {
            path: std::env::temp_dir().join(filename),
        }
    }

    fn path_string(&self) -> String {
        self.path.to_string_lossy().into_owned()
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

fn assert_scenes_match_geometry_and_materials(expected: &Scene, actual: &Scene, context: &str) {
    assert_eq!(
        expected.materials.len(),
        actual.materials.len(),
        "{}: material count mismatch",
        context
    );
    assert_eq!(
        expected.materials, actual.materials,
        "{}: materials mismatch",
        context
    );

    assert_eq!(
        expected.images.len(),
        actual.images.len(),
        "{}: image count mismatch",
        context
    );
    assert_eq!(
        expected.images, actual.images,
        "{}: images mismatch",
        context
    );

    assert_eq!(
        expected.meshes.len(),
        actual.meshes.len(),
        "{}: mesh count mismatch",
        context
    );
    for (idx, (exp_mesh, act_mesh)) in expected.meshes.iter().zip(&actual.meshes).enumerate() {
        assert_eq!(
            exp_mesh.name, act_mesh.name,
            "{}: mesh[{}] name mismatch",
            context, idx
        );
        assert_eq!(
            exp_mesh.material_index, act_mesh.material_index,
            "{}: mesh[{}] material_index mismatch",
            context, idx
        );
        assert_eq!(
            exp_mesh.radius, act_mesh.radius,
            "{}: mesh[{}] radius mismatch",
            context, idx
        );
        assert_eq!(
            exp_mesh.center, act_mesh.center,
            "{}: mesh[{}] center mismatch",
            context, idx
        );
        assert_eq!(
            *exp_mesh.matrix.borrow(),
            *act_mesh.matrix.borrow(),
            "{}: mesh[{}] matrix mismatch",
            context,
            idx
        );
        assert_eq!(
            exp_mesh.vertices, act_mesh.vertices,
            "{}: mesh[{}] vertices mismatch",
            context, idx
        );
    }
}

fn assert_scenes_equal(expected: &Scene, actual: &Scene, context: &str) {
    assert_scenes_match_geometry_and_materials(expected, actual, context);
    for (idx, (exp_mesh, act_mesh)) in expected.meshes.iter().zip(&actual.meshes).enumerate() {
        assert_eq!(
            exp_mesh.indices, act_mesh.indices,
            "{}: mesh[{}] indices mismatch",
            context, idx
        );
    }
    assert_eq!(expected, actual, "{}: Scene PartialEq mismatch", context);
}

fn roundtrip_binary_and_compressed(scene: &Scene, label: &str) -> (Scene, Scene) {
    let bin_guard = TempFileGuard::new(label, "bin");
    let gz_guard = TempFileGuard::new(label, "bin.gz");

    scene
        .to_binary_file(bin_guard.path_string())
        .unwrap_or_else(|e| panic!("{}: to_binary_file failed: {:?}", label, e));
    scene
        .to_compressed_binary_file(gz_guard.path_string())
        .unwrap_or_else(|e| panic!("{}: to_compressed_binary_file failed: {:?}", label, e));

    let from_bin = Scene::from_binary_file(bin_guard.path_string())
        .unwrap_or_else(|e| panic!("{}: from_binary_file failed: {:?}", label, e));
    let from_gz = Scene::from_compressed_binary_file(gz_guard.path_string())
        .unwrap_or_else(|e| panic!("{}: from_compressed_binary_file failed: {:?}", label, e));

    assert_scenes_equal(
        &from_bin,
        &from_gz,
        &format!("{} binary vs compressed", label),
    );
    (from_bin, from_gz)
}

fn roundtrip_q3d2(scene: &Scene, label: &str) -> Scene {
    let q3d2_guard = TempFileGuard::new(label, "q3d2.bin");
    {
        let file = File::create(&q3d2_guard.path)
            .unwrap_or_else(|e| panic!("{}: failed to create q3d2 file: {:?}", label, e));
        let mut writer = BufWriter::new(file);
        scene
            .write_q3d2(&mut writer)
            .unwrap_or_else(|e| panic!("{}: write_q3d2 failed: {:?}", label, e));
    }
    let decoded = Scene::from_binary_file(q3d2_guard.path_string())
        .unwrap_or_else(|e| panic!("{}: from_binary_file(q3d2) failed: {:?}", label, e));
    assert_scenes_equal(scene, &decoded, &format!("{} q3d2 round-trip", label));
    decoded
}

fn build_synthetic_scene(indices: Vec<u32>) -> Scene {
    let transform = Mat4::from_translation(Vec3::new(3.25, -1.5, 7.75))
        * Mat4::from_rotation_y(0.75)
        * Mat4::from_scale(Vec3::new(1.2, 0.85, 2.0));

    let materials = vec![
        Material {
            name: "CheckerMat".to_string(),
            diffuse: [0.25, 0.5, 0.75],
            diffuse_texname: "checker.png".to_string(),
        },
        Material {
            name: "PlainMat".to_string(),
            diffuse: [0.9, 0.1, 0.2],
            diffuse_texname: String::new(),
        },
    ];

    let meshes = vec![
        Mesh {
            name: "QuadMesh".to_string(),
            vertices: vec![
                Vertex8f32::from_f64(-1.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0),
                Vertex8f32::from_f64(1.0, 0.0, -1.0, 0.0, 1.0, 0.0, 1.0, 0.0),
                Vertex8f32::from_f64(1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0),
                Vertex8f32::from_f64(-1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0),
            ],
            indices,
            material_index: 0,
            radius: std::f32::consts::SQRT_2,
            center: [0.0, 0.0, 0.0],
            matrix: RefCell::new(transform),
        },
        Mesh {
            name: "SingleTriangle".to_string(),
            vertices: vec![
                Vertex8f32 {
                    position: [0.0, 1.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    texcoord: [0.5, 1.0],
                },
                Vertex8f32 {
                    position: [-1.0, -1.0, 0.5],
                    normal: [0.0, 0.0, 1.0],
                    texcoord: [0.0, 0.0],
                },
                Vertex8f32 {
                    position: [1.0, -1.0, 0.5],
                    normal: [0.0, 0.0, 1.0],
                    texcoord: [1.0, 0.0],
                },
            ],
            indices: Vec::new(),
            material_index: 1,
            radius: 1.5,
            center: [0.0, -0.25, 0.25],
            matrix: RefCell::new(Mat4::IDENTITY),
        },
    ];

    let images = vec![ImageBlob {
        name: "checker.png".to_string(),
        image: vec![0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 1, 2, 3, 4],
    }];

    Scene {
        materials,
        meshes,
        images,
    }
}

#[test]
fn test_bin_gz_binary_and_compressed_roundtrip_equality() {
    let original = Scene::from_compressed_binary_file("test.bin.gz".to_string())
        .expect("failed to load test.bin.gz without display");

    assert_eq!(original.meshes.len(), 4);
    assert_eq!(original.materials.len(), 4);
    assert_eq!(original.images.len(), 2);
    assert!(original.meshes.iter().any(|m| m.name == "Torus"));
    assert!(original.meshes.iter().any(|m| m.name == "Suzanne"));
    assert!(original.meshes.iter().any(|m| m.name == "Plane"));

    let (from_bin, from_gz) = roundtrip_binary_and_compressed(&original, "test_bin_gz");
    assert_scenes_equal(&original, &from_bin, "test.bin.gz uncompressed round-trip");
    assert_scenes_equal(&original, &from_gz, "test.bin.gz compressed round-trip");

    let from_q3d2 = roundtrip_q3d2(&original, "test_bin_gz");
    assert_scenes_equal(&from_q3d2, &from_gz, "test.bin.gz q3d2 vs compressed");
}

#[test]
fn synthetic_scene_binary_and_compressed_roundtrip_equality() {
    let scene = build_synthetic_scene(Vec::new());
    let (from_bin, from_gz) = roundtrip_binary_and_compressed(&scene, "synthetic_unindexed");
    assert_scenes_equal(&scene, &from_bin, "synthetic uncompressed round-trip");
    assert_scenes_equal(&scene, &from_gz, "synthetic compressed round-trip");

    let indexed_scene = build_synthetic_scene(vec![0, 1, 2, 0, 2, 3]);
    let _ = roundtrip_q3d2(&indexed_scene, "synthetic_indexed");
}

fn verify_obj_scene_roundtrips(obj_scene: &Scene, label: &str) {
    // Q3D2 preserves indexed geometry as well as materials, vertices, and images.
    let _ = roundtrip_q3d2(obj_scene, label);

    // Binary and compressed-binary streams must agree identically with each other and match
    // all geometry, vertex, material, image, and transform fields of the OBJ scene.
    let (from_bin, from_gz) = roundtrip_binary_and_compressed(obj_scene, label);
    assert_scenes_match_geometry_and_materials(
        obj_scene,
        &from_bin,
        &format!("{} obj vs binary", label),
    );
    assert_scenes_match_geometry_and_materials(
        obj_scene,
        &from_gz,
        &format!("{} obj vs compressed", label),
    );
}

#[test]
fn temp_cube_obj_cross_format_roundtrip_equality() {
    let mtl_guard = TempFileGuard::new("cube", "mtl");
    let obj_guard = TempFileGuard::new("cube", "obj");
    let mtl_name = mtl_guard
        .path
        .file_name()
        .expect("temp mtl filename")
        .to_string_lossy()
        .into_owned();

    let mtl_contents = "\
newmtl CubeMat
Kd 0.2 0.6 0.8
";
    let obj_contents = format!(
        "\
mtllib {mtl_name}
o Cube
v -1.0 -1.0  1.0
v  1.0 -1.0  1.0
v  1.0  1.0  1.0
v -1.0  1.0  1.0
v -1.0 -1.0 -1.0
v  1.0 -1.0 -1.0
v  1.0  1.0 -1.0
v -1.0  1.0 -1.0
vt 0.0 0.0
vt 1.0 0.0
vt 1.0 1.0
vt 0.0 1.0
vn 0.0 0.0 1.0
vn 0.0 0.0 -1.0
usemtl CubeMat
f 1/1/1 2/2/1 3/3/1
f 1/1/1 3/3/1 4/4/1
f 5/1/2 7/3/2 6/2/2
f 5/1/2 8/4/2 7/3/2
"
    );

    File::create(&mtl_guard.path)
        .expect("create temp mtl")
        .write_all(mtl_contents.as_bytes())
        .expect("write temp mtl");
    File::create(&obj_guard.path)
        .expect("create temp obj")
        .write_all(obj_contents.as_bytes())
        .expect("write temp obj");

    let obj_scene = load_obj_scene(&obj_guard.path).expect("load temp cube obj");
    assert_eq!(obj_scene.meshes.len(), 1);
    assert_eq!(obj_scene.meshes[0].name, "Cube");
    assert_eq!(obj_scene.meshes[0].indices.len(), 12);
    assert!(obj_scene.materials.iter().any(|m| m.name == "CubeMat"));

    verify_obj_scene_roundtrips(&obj_scene, "temp_cube_obj");
}

#[test]
fn repo_obj_assets_roundtrip_equality() {
    let lua_obj = Path::new("ffi/Lua/models/test.obj");
    assert!(
        lua_obj.is_file(),
        "expected tracked asset {}",
        lua_obj.display()
    );
    let lua_scene = load_obj_scene(lua_obj).expect("load ffi/Lua/models/test.obj");
    assert_eq!(lua_scene.meshes.len(), 4);
    assert!(lua_scene.meshes.iter().all(|m| !m.indices.is_empty()));
    assert!(lua_scene.meshes.iter().any(|m| m.name == "Torus"));
    assert!(lua_scene.meshes.iter().any(|m| m.name == "Suzanne"));
    assert!(lua_scene.meshes.iter().any(|m| m.name == "Plane"));
    verify_obj_scene_roundtrips(&lua_scene, "lua_test_obj");

    let cube_obj = Path::new("models/cube.obj");
    if cube_obj.is_file() {
        let cube_scene = load_obj_scene(cube_obj).expect("load models/cube.obj");
        verify_obj_scene_roundtrips(&cube_scene, "repo_cube_obj");
    }
}

#[test]
fn missing_and_corrupt_files_return_errors() {
    let missing = TempFileGuard::new("missing", "bin");
    assert!(matches!(
        Scene::from_binary_file(missing.path_string()),
        Err(SceneError::Io(_))
    ));
    assert!(matches!(
        Scene::from_compressed_binary_file(missing.path_string()),
        Err(SceneError::Io(_))
    ));

    let corrupt = TempFileGuard::new("corrupt", "bin");
    File::create(&corrupt.path)
        .expect("create corrupt file")
        .write_all(b"not-a-valid-scene")
        .expect("write corrupt file");
    assert!(Scene::from_binary_file(corrupt.path_string()).is_err());
    assert!(Scene::from_compressed_binary_file(corrupt.path_string()).is_err());
}
