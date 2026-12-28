#![cfg(feature = "sqlite")]

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use glam::Mat4;
use quick3d::common::{ImageBlob, Material, Mesh, Vertex8f32};
use quick3d::dbloader::{obj_to_sqlite, save_scene_to_sqlite, DBLoader, DBLoaderError};
use quick3d::scene::Scene;

static COUNTER: AtomicUsize = AtomicUsize::new(0);

struct TempDb {
    path: PathBuf,
}

impl TempDb {
    fn new(tag: &str) -> Self {
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let path = std::env::temp_dir().join(format!(
            "quick3d_sqlite_{}_{}_{}.db",
            tag,
            std::process::id(),
            n
        ));
        let _ = std::fs::remove_file(&path);
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn str_path(&self) -> String {
        self.path.to_string_lossy().into_owned()
    }
}

impl Drop for TempDb {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
        let _ = std::fs::remove_file(self.path.with_extension("db-wal"));
        let _ = std::fs::remove_file(self.path.with_extension("db-shm"));
    }
}

fn vertex(pos: [f32; 3], normal: [f32; 3], texcoord: [f32; 2]) -> Vertex8f32 {
    Vertex8f32 {
        position: pos,
        normal,
        texcoord,
    }
}

fn synthetic_scene() -> Scene {
    let mat_a = Material::new("material_a", [0.1, 0.2, 0.3], "albedo_a.png");
    let mat_b = Material::new("material_b", [0.9, 0.8, 0.7], "albedo_b.png");

    let base = [
        vertex([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0]),
        vertex([1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0]),
        vertex([0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0]),
        vertex([1.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0]),
    ];

    let mesh_a = Mesh {
        name: "indexed_quad".to_string(),
        vertices: base.to_vec(),
        indices: vec![0, 1, 2, 2, 1, 3],
        lods: Vec::new(),
        material_index: 0,
        radius: 1.25,
        center: [0.5, 0.5, 0.0],
        matrix: RefCell::new(Mat4::from_translation(glam::Vec3::new(10.0, 20.0, 30.0))),
    };

    let mesh_b = Mesh {
        name: "unindexed_tri".to_string(),
        vertices: vec![
            vertex([2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.25, 0.5]),
            vertex([3.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.75, 0.5]),
            vertex([2.5, 0.0, 1.0], [0.0, 1.0, 0.0], [0.5, 1.0]),
        ],
        indices: Vec::new(),
        lods: Vec::new(),
        material_index: 1,
        radius: 0.5,
        center: [2.5, 0.0, 0.5],
        matrix: RefCell::new(Mat4::IDENTITY),
    };

    Scene {
        materials: vec![mat_a, mat_b],
        meshes: vec![mesh_a, mesh_b],
        images: vec![
            ImageBlob {
                name: "albedo_a.png".to_string(),
                image: vec![0x89, b'P', b'N', b'G', 1, 2, 3, 4],
            },
            ImageBlob {
                name: "albedo_b.png".to_string(),
                image: vec![0xFF, 0xD8, 0xFF, 0xE0, 5, 6, 7, 8],
            },
        ],
    }
}

#[test]
fn scene_round_trip_preserves_counts_and_identifiers() {
    let db = TempDb::new("roundtrip");
    let scene = synthetic_scene();
    save_scene_to_sqlite(&scene, db.path()).expect("save scene");

    let loader = DBLoader::new(&db.str_path()).expect("open written db");
    let loaded = loader.load_scene().expect("load scene");

    assert_eq!(loaded.materials.len(), 2);
    assert_eq!(loaded.materials[0].name, "material_a");
    assert_eq!(loaded.materials[0].diffuse, [0.1, 0.2, 0.3]);
    assert_eq!(loaded.materials[0].diffuse_texname, "albedo_a.png");
    assert_eq!(loaded.materials[1].name, "material_b");
    assert_eq!(loaded.materials[1].diffuse, [0.9, 0.8, 0.7]);
    assert_eq!(loaded.materials[1].diffuse_texname, "albedo_b.png");

    assert_eq!(loaded.meshes.len(), 2);
    assert_eq!(loaded.meshes[0].name, "indexed_quad");
    assert_eq!(loaded.meshes[0].material_index, 0);
    assert_eq!(loaded.meshes[0].radius, 1.25);
    assert_eq!(loaded.meshes[0].center, [0.5, 0.5, 0.0]);

    assert_eq!(loaded.meshes[1].name, "unindexed_tri");
    assert_eq!(loaded.meshes[1].material_index, 1);
    assert_eq!(loaded.meshes[1].radius, 0.5);
    assert_eq!(loaded.meshes[1].center, [2.5, 0.0, 0.5]);

    assert_eq!(loaded.images.len(), 2);
    assert_eq!(loaded.images[0].name, "albedo_a.png");
    assert_eq!(
        loaded.images[0].image,
        vec![0x89, b'P', b'N', b'G', 1, 2, 3, 4]
    );
    assert_eq!(loaded.images[1].name, "albedo_b.png");
    assert_eq!(
        loaded.images[1].image,
        vec![0xFF, 0xD8, 0xFF, 0xE0, 5, 6, 7, 8]
    );
}

#[test]
fn scene_round_trip_documented_fidelity_limits() {
    let db = TempDb::new("fidelity");
    let scene = synthetic_scene();
    save_scene_to_sqlite(&scene, db.path()).expect("save scene");
    let loaded = DBLoader::new(&db.str_path())
        .expect("open written db")
        .load_scene()
        .expect("load scene");

    // Indexed mesh vertices are expanded into unindexed vertex rows and indices are not stored.
    assert_eq!(loaded.meshes[0].vertices.len(), 6);
    assert!(loaded.meshes[0].indices.is_empty());
    assert!(loaded.meshes[1].indices.is_empty());
    assert_eq!(loaded.meshes[0].vertices[0].position, [0.0, 0.0, 0.0]);
    assert_eq!(loaded.meshes[0].vertices[1].position, [1.0, 0.0, 0.0]);
    assert_eq!(loaded.meshes[0].vertices[2].position, [0.0, 1.0, 0.0]);
    assert_eq!(loaded.meshes[0].vertices[3].position, [0.0, 1.0, 0.0]);
    assert_eq!(loaded.meshes[0].vertices[4].position, [1.0, 0.0, 0.0]);
    assert_eq!(loaded.meshes[0].vertices[5].position, [1.0, 1.0, 0.0]);

    // Mesh transforms are not stored; loaded meshes always get identity matrices.
    assert_eq!(*loaded.meshes[0].matrix.borrow(), Mat4::IDENTITY);
    assert_eq!(*loaded.meshes[1].matrix.borrow(), Mat4::IDENTITY);
}

#[test]
fn scene_round_trip_vertex_attributes_survive() {
    let db = TempDb::new("attrs");
    let scene = synthetic_scene();
    save_scene_to_sqlite(&scene, db.path()).expect("save scene");
    let loaded = DBLoader::new(&db.str_path())
        .expect("open written db")
        .load_scene()
        .expect("load scene");

    let v = loaded.meshes[1].vertices[2];
    assert_eq!(v.position, [2.5, 0.0, 1.0]);
    assert_eq!(v.normal, [0.0, 1.0, 0.0]);
    assert_eq!(v.texcoord, [0.5, 1.0]);
}

#[test]
fn db_loader_new_missing_path_returns_err() {
    let db = TempDb::new("missing");
    let result = DBLoader::new(&db.str_path());
    match result {
        Err(DBLoaderError::IoError(err)) => assert_eq!(err.kind(), std::io::ErrorKind::NotFound),
        Ok(_) => panic!("missing path should not open"),
        Err(other) => panic!("unexpected error variant: {other:?}"),
    }
}

#[test]
fn db_loader_new_corrupt_file_succeeds_then_load_errors() {
    let db = TempDb::new("corrupt");
    std::fs::write(db.path(), b"this is definitely not a sqlite database file").unwrap();

    // new() only checks existence; schema errors surface from load operations.
    let loader = DBLoader::new(&db.str_path()).expect("new only checks path existence");
    assert!(matches!(loader.load_scene(), Err(DBLoaderError::DBError(_))));
    assert!(matches!(
        loader.load_shader_sources("basic", "330"),
        Err(DBLoaderError::DBError(_))
    ));
}

#[test]
fn load_scene_errors_on_corrupt_rows() {
    let db = TempDb::new("corrupt_rows");
    let conn = rusqlite::Connection::open(db.path()).unwrap();
    conn.execute_batch(
        "CREATE TABLE vertex(id INTEGER PRIMARY KEY, px REAL, py REAL, pz REAL,
             nx REAL, ny REAL, nz REAL, tu REAL, tv REAL);
         CREATE TABLE scene_node(id INTEGER PRIMARY KEY, name TEXT, material_id INTEGER,
             start_position INTEGER, end_position INTEGER, radius REAL,
             center_x REAL, center_y REAL, center_z REAL);
         CREATE TABLE material(id INTEGER PRIMARY KEY, name TEXT, normal_texname TEXT,
             dissolve REAL, diffuse_r REAL, diffuse_g REAL, diffuse_b REAL,
             shininess REAL, specular_texname TEXT,
             diffuse_texname TEXT, ambient_texname TEXT, illum INTEGER);
         CREATE TABLE texture(name TEXT PRIMARY KEY, image BLOB);
         INSERT INTO vertex(px, py, pz, nx, ny, nz, tu, tv) VALUES (0,0,0,0,0,1,0,0);
         INSERT INTO material(name, diffuse_r, diffuse_g, diffuse_b, diffuse_texname)
             VALUES ('m', 1, 1, 1, '');",
    )
    .unwrap();
    drop(conn);

    // Empty scene_node -> loads with zero meshes.
    let loader = DBLoader::new(&db.str_path()).unwrap();
    let scene = loader.load_scene().expect("valid schema without nodes loads");
    assert_eq!(scene.materials.len(), 1);
    assert!(scene.meshes.is_empty());

    // Out-of-bounds material id yields InvalidData.
    let conn = rusqlite::Connection::open(db.path()).unwrap();
    conn.execute(
        "INSERT INTO scene_node(name, material_id, start_position, end_position, radius,
             center_x, center_y, center_z) VALUES ('bad', 7, 0, 1, 1, 0, 0, 0)",
        [],
    )
    .unwrap();
    assert!(matches!(
        loader.load_scene(),
        Err(DBLoaderError::InvalidData(_))
    ));
    conn.execute("DELETE FROM scene_node", []).unwrap();

    // Invalid vertex slice yields InvalidData.
    conn.execute(
        "INSERT INTO scene_node(name, material_id, start_position, end_position, radius,
             center_x, center_y, center_z) VALUES ('bad', 1, 0, 5, 1, 0, 0, 0)",
        [],
    )
    .unwrap();
    assert!(matches!(
        loader.load_scene(),
        Err(DBLoaderError::InvalidData(_))
    ));
    conn.execute("DELETE FROM scene_node", []).unwrap();

    // Corrupt texture BLOB payload: load_scene keeps opaque bytes, decoding rejects them.
    conn.execute(
        "INSERT INTO texture(name, image) VALUES ('garbage.png', ?1)",
        rusqlite::params![b"not-a-valid-gzip-or-json-payload".as_slice()],
    )
    .unwrap();
    let scene = loader.load_scene().expect("opaque BLOB bytes load");
    assert_eq!(scene.images.len(), 1);
    assert_eq!(scene.images[0].image, b"not-a-valid-gzip-or-json-payload");
    assert!(quick3d::dbloader::decode_image_blob(&scene.images[0]).is_err());

    // A TEXT value in the BLOB column is a type mismatch -> Err.
    conn.execute("DELETE FROM texture", []).unwrap();
    conn.execute(
        "INSERT INTO texture(name, image) VALUES ('wrong_type.png', 'text')",
        [],
    )
    .unwrap();
    assert!(matches!(
        loader.load_scene(),
        Err(DBLoaderError::DBError(_))
    ));
}

#[test]
fn load_scene_empty_vertices_returns_invalid_data() {
    let db = TempDb::new("empty_vertices");
    let conn = rusqlite::Connection::open(db.path()).unwrap();
    conn.execute_batch(
        "CREATE TABLE vertex(id INTEGER PRIMARY KEY, px REAL, py REAL, pz REAL,
             nx REAL, ny REAL, nz REAL, tu REAL, tv REAL);
         CREATE TABLE scene_node(id INTEGER PRIMARY KEY, name TEXT, material_id INTEGER,
             start_position INTEGER, end_position INTEGER, radius REAL,
             center_x REAL, center_y REAL, center_z REAL);
         CREATE TABLE material(id INTEGER PRIMARY KEY, name TEXT, normal_texname TEXT,
             dissolve REAL, diffuse_r REAL, diffuse_g REAL, diffuse_b REAL,
             shininess REAL, specular_texname TEXT,
             diffuse_texname TEXT, ambient_texname TEXT, illum INTEGER);
         CREATE TABLE texture(name TEXT PRIMARY KEY, image BLOB);",
    )
    .unwrap();
    drop(conn);
    let loader = DBLoader::new(&db.str_path()).unwrap();
    assert!(matches!(
        loader.load_scene(),
        Err(DBLoaderError::InvalidData(_))
    ));
}

#[test]
fn shader_sources_round_trip_and_missing_table() {
    let db = TempDb::new("shaders");
    let conn = rusqlite::Connection::open(db.path()).unwrap();
    conn.execute_batch(
        "CREATE TABLE shader(id INTEGER PRIMARY KEY, name TEXT);
         CREATE TABLE shader_version(shader_id INTEGER, version TEXT, type TEXT, source TEXT);
         INSERT INTO shader(id, name) VALUES (1, 'basic');
         INSERT INTO shader_version VALUES (1, '330', 'vertex', 'VERTEX_330');
         INSERT INTO shader_version VALUES (1, '330', 'fragment', 'FRAGMENT_330');
         INSERT INTO shader_version VALUES (1, '450', 'vertex', 'VERTEX_450');
         INSERT INTO shader_version VALUES (1, '450', 'fragment', 'FRAGMENT_450');",
    )
    .unwrap();
    drop(conn);

    let loader = DBLoader::new(&db.str_path()).unwrap();
    let (vs, fs) = loader
        .load_shader_sources("basic", "330")
        .expect("load 330 shaders");
    assert_eq!(vs, "VERTEX_330");
    assert_eq!(fs, "FRAGMENT_330");
    let (vs, fs) = loader
        .load_shader_sources("basic", "450")
        .expect("load 450 shaders");
    assert_eq!(vs, "VERTEX_450");
    assert_eq!(fs, "FRAGMENT_450");
    assert!(matches!(
        loader.load_shader_sources("missing", "330"),
        Err(DBLoaderError::DBError(_))
    ));
    assert!(matches!(
        loader.load_shader_sources("basic", "999"),
        Err(DBLoaderError::DBError(_))
    ));

    // No shader tables at all -> DBError, not a panic.
    let empty = TempDb::new("no_shader_tables");
    let conn = rusqlite::Connection::open(empty.path()).unwrap();
    conn.execute_batch("CREATE TABLE unrelated(x INTEGER);").unwrap();
    drop(conn);
    let loader = DBLoader::new(&empty.str_path()).unwrap();
    assert!(matches!(
        loader.load_shader_sources("basic", "330"),
        Err(DBLoaderError::DBError(_))
    ));
}

#[test]
fn save_scene_overwrites_existing_database() {
    let db = TempDb::new("overwrite");
    let scene = synthetic_scene();
    save_scene_to_sqlite(&scene, db.path()).expect("first save");
    // Saving the same scene again replaces tables rather than duplicating rows.
    save_scene_to_sqlite(&scene, db.path()).expect("second save");

    let loader = DBLoader::new(&db.str_path()).unwrap();
    let loaded = loader.load_scene().expect("load after overwrite");
    assert_eq!(loaded.materials.len(), 2);
    assert_eq!(loaded.meshes.len(), 2);
    assert_eq!(loaded.images.len(), 2);

    // A smaller scene completely replaces the previous contents.
    let smaller = Scene {
        materials: vec![Material::new("only", [1.0, 0.0, 0.0], "")],
        meshes: vec![Mesh {
            name: "single".to_string(),
            vertices: vec![vertex([1.0, 2.0, 3.0], [0.0, 0.0, 1.0], [0.0, 0.0])],
            indices: Vec::new(),
            lods: Vec::new(),
            material_index: 0,
            radius: 0.1,
            center: [1.0, 2.0, 3.0],
            matrix: RefCell::new(Mat4::IDENTITY),
        }],
        images: Vec::new(),
    };
    save_scene_to_sqlite(&smaller, db.path()).expect("overwrite with smaller scene");
    let loaded = loader.load_scene().expect("load smaller scene");
    assert_eq!(loaded.materials.len(), 1);
    assert_eq!(loaded.materials[0].name, "only");
    assert_eq!(loaded.meshes.len(), 1);
    assert_eq!(loaded.meshes[0].name, "single");
    assert_eq!(loaded.meshes[0].vertices.len(), 1);
    assert!(loaded.images.is_empty());
}

#[test]
fn save_scene_rejects_empty_and_bad_material_index() {
    let db = TempDb::new("bad_scene");

    let empty = Scene {
        materials: Vec::new(),
        meshes: Vec::new(),
        images: Vec::new(),
    };
    assert!(matches!(
        save_scene_to_sqlite(&empty, db.path()),
        Err(DBLoaderError::InvalidData(_))
    ));

    let mut bad = synthetic_scene();
    bad.meshes[0].material_index = 99;
    assert!(matches!(
        save_scene_to_sqlite(&bad, db.path()),
        Err(DBLoaderError::InvalidData(_))
    ));

    let mut bad_index = synthetic_scene();
    bad_index.meshes[0].indices = vec![0, 1, 42];
    assert!(matches!(
        save_scene_to_sqlite(&bad_index, db.path()),
        Err(DBLoaderError::InvalidData(_))
    ));
}

#[test]
fn obj_to_sqlite_missing_obj_returns_err() {
    let db = TempDb::new("missing_obj");
    let missing_obj =
        std::env::temp_dir().join(format!("quick3d_sqlite_missing_{}.obj", std::process::id()));
    let _ = std::fs::remove_file(&missing_obj);
    let result = obj_to_sqlite(&missing_obj.to_string_lossy(), &db.str_path());
    assert!(matches!(result, Err(DBLoaderError::InvalidData(_))));
    assert!(!db.path().exists());
}
