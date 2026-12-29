// Copyright(C) 2016-2026 Chris Liebert

#[cfg(feature = "sqlite")]
use std::ffi::CStr;
#[cfg(feature = "sqlite")]
use std::io::{Error, ErrorKind};
use std::path::Path;

#[cfg(feature = "sqlite")]
use glam::Mat4;
use image::{DynamicImage, ImageFormat, ImageResult};
#[cfg(feature = "sqlite")]
use rusqlite::{params, Connection};
#[cfg(feature = "sqlite")]
use std::cell::RefCell;

use crate::common::ImageBlob;
#[cfg(feature = "sqlite")]
use crate::common::{Material, Mesh, Vertex8f32};
use crate::objloader::sanitize_png_bytes;
#[cfg(feature = "sqlite")]
use crate::scene::Scene;

/// Detect an [`image::ImageFormat`] from a texture name or file path extension
/// (case-insensitive, supporting both `/` and `\` separators).
///
/// Returns `None` when the name has no recognized extension. The decoder can
/// then try content-based format detection.
pub fn detect_image_format(name_or_path: &str) -> Option<ImageFormat> {
    let file_name = name_or_path.rsplit(['/', '\\']).next()?;
    let ext = Path::new(file_name).extension()?;
    ImageFormat::from_extension(ext)
}

fn decode_with_png_sanitize(
    bytes: &[u8],
    format: Option<ImageFormat>,
) -> ImageResult<DynamicImage> {
    let try_decode = |buf: &[u8]| match format {
        Some(fmt) => image::load_from_memory_with_format(buf, fmt),
        None => image::load_from_memory(buf),
    };
    try_decode(bytes).or_else(|orig_err| {
        if matches!(format, None | Some(ImageFormat::Png)) {
            if let Some(clean) = sanitize_png_bytes(bytes) {
                return try_decode(&clean);
            }
        }
        Err(orig_err)
    })
}

/// Decode raw texture bytes into an [`image::DynamicImage`].
///
/// Uses a recognized extension first, then retries content-based detection if
/// the extension is absent, unknown, or mismatched. Supply a filename
/// extension for formats such as TGA that do not have reliably detectable
/// magic bytes. PNG decoding retries after stripping duplicate `iCCP` chunks
/// when the initial decode fails.
pub fn decode_image_bytes(name_or_path: &str, bytes: &[u8]) -> ImageResult<DynamicImage> {
    if let Some(fmt) = detect_image_format(name_or_path) {
        match decode_with_png_sanitize(bytes, Some(fmt)) {
            Ok(img) => return Ok(img),
            Err(ext_err) => {
                if let Ok(img) = decode_with_png_sanitize(bytes, None) {
                    return Ok(img);
                }
                return Err(ext_err);
            }
        }
    }
    decode_with_png_sanitize(bytes, None)
}

/// Decode an [`ImageBlob`] using its `name` extension, falling back to content
/// sniffing.
///
/// This returns decoded CPU pixels; it does not perform a GPU upload.
pub fn decode_image_blob(blob: &ImageBlob) -> ImageResult<DynamicImage> {
    decode_image_bytes(&blob.name, &blob.image)
}

/// Optional SQLite database reader for Quick3D scenes and legacy shader tables.
///
/// Available scene/shader methods require the crate's `sqlite` feature. This
/// is Quick3D's schema, not a general-purpose 3D asset database reader.
pub struct DBLoader {
    #[allow(dead_code)]
    filename: String,
}

#[cfg(feature = "sqlite")]
#[derive(Debug)]
pub enum DBLoaderError {
    IoError(Error),
    DBError(rusqlite::Error),
    InvalidData(String),
}

pub struct SceneNodeTableRow {
    pub name: String,
    pub material_index: usize,
    pub start_position: i32,
    pub end_position: i32,
    pub radius: f64,
    pub center_x: f64,
    pub center_y: f64,
    pub center_z: f64,
}

#[cfg(feature = "sqlite")]
impl DBLoader {
    /// Create a reader for an existing Quick3D SQLite database file.
    ///
    /// Requires the `sqlite` feature. This checks that the path exists; schema
    /// errors are reported by the subsequent load operation.
    pub fn new(filename: &str) -> Result<DBLoader, DBLoaderError> {
        if !Path::new(filename).exists() {
            return Err(DBLoaderError::IoError(Error::new(
                ErrorKind::NotFound,
                format!("Unable to load {}", filename),
            )));
        }
        Ok(DBLoader {
            filename: String::from(filename),
        })
    }

    /// Load a scene from Quick3D's legacy SQLite scene tables.
    ///
    /// The schema stores unindexed mesh vertices and a limited material
    /// subset; it does not restore mesh transforms or modern PBR fields.
    pub fn load_scene(&self) -> Result<Scene, DBLoaderError> {
        let conn = Connection::open(Path::new(&self.filename)).map_err(DBLoaderError::DBError)?;

        let mut vertex_stmt = conn
            .prepare("SELECT px, py, pz, nx, ny, nz, tu, tv FROM vertex")
            .map_err(DBLoaderError::DBError)?;
        let vertex_iter = vertex_stmt
            .query_map(params![], |row| {
                Ok(Vertex8f32::from_f64(
                    row.get(0)?,
                    row.get(1)?,
                    row.get(2)?,
                    row.get(3)?,
                    row.get(4)?,
                    row.get(5)?,
                    row.get(6)?,
                    row.get(7)?,
                ))
            })
            .map_err(DBLoaderError::DBError)?;

        let mut vertices = Vec::new();
        for vertex in vertex_iter {
            vertices.push(vertex.map_err(DBLoaderError::DBError)?);
        }
        if vertices.is_empty() {
            return Err(DBLoaderError::InvalidData(
                "No vertices defined in database".to_string(),
            ));
        }

        let mut material_stmt = conn
            .prepare("SELECT name, diffuse_r, diffuse_g, diffuse_b, diffuse_texname FROM material")
            .map_err(DBLoaderError::DBError)?;
        let material_iter = material_stmt
            .query_map(params![], |row| {
                let diffuse_r: f64 = row.get(1)?;
                let diffuse_g: f64 = row.get(2)?;
                let diffuse_b: f64 = row.get(3)?;
                Ok(Material::new(
                    row.get::<_, String>(0)?,
                    [diffuse_r as f32, diffuse_g as f32, diffuse_b as f32],
                    row.get::<_, String>(4)?,
                ))
            })
            .map_err(DBLoaderError::DBError)?;

        let mut materials = Vec::new();
        for material in material_iter {
            materials.push(material.map_err(DBLoaderError::DBError)?);
        }

        let mut meshes = Vec::new();
        let mut scene_node_stmt = conn
            .prepare(
                "SELECT name, material_id, start_position, end_position, radius, center_x, center_y, center_z FROM scene_node",
            )
            .map_err(DBLoaderError::DBError)?;
        let scene_node_iter = scene_node_stmt
            .query_map(params![], |row| {
                let material_id: i32 = row.get(1)?;
                Ok((
                    material_id,
                    SceneNodeTableRow {
                        name: row.get(0)?,
                        material_index: material_id.saturating_sub(1) as usize,
                        start_position: row.get(2)?,
                        end_position: row.get(3)?,
                        radius: row.get(4)?,
                        center_x: row.get(5)?,
                        center_y: row.get(6)?,
                        center_z: row.get(7)?,
                    },
                ))
            })
            .map_err(DBLoaderError::DBError)?;

        for scene_node in scene_node_iter {
            let (raw_mat_id, sn) = scene_node.map_err(DBLoaderError::DBError)?;
            if raw_mat_id <= 0 || sn.material_index >= materials.len() {
                return Err(DBLoaderError::InvalidData(format!(
                    "Material id {} out of bounds",
                    raw_mat_id
                )));
            }
            if sn.start_position < 0
                || sn.end_position < sn.start_position
                || (sn.end_position as usize) > vertices.len()
            {
                return Err(DBLoaderError::InvalidData(format!(
                    "Invalid vertex slice {}..{} for mesh '{}' (vertices: {})",
                    sn.start_position,
                    sn.end_position,
                    sn.name,
                    vertices.len()
                )));
            }
            let slice = &vertices[sn.start_position as usize..sn.end_position as usize];
            meshes.push(Mesh {
                name: sn.name,
                vertices: slice.to_vec(),
                indices: Vec::new(),
                lods: Vec::new(),
                material_index: sn.material_index,
                radius: sn.radius as f32,
                center: [sn.center_x as f32, sn.center_y as f32, sn.center_z as f32],
                matrix: RefCell::new(Mat4::IDENTITY),
            });
        }

        let mut texture_stmt = conn
            .prepare("SELECT name, image FROM texture")
            .map_err(DBLoaderError::DBError)?;
        let texture_iter = texture_stmt
            .query_map(params![], |row| {
                Ok(ImageBlob {
                    name: row.get(0)?,
                    image: row.get(1)?,
                })
            })
            .map_err(DBLoaderError::DBError)?;

        let mut textures = Vec::new();
        for texture in texture_iter {
            textures.push(texture.map_err(DBLoaderError::DBError)?);
        }

        Ok(Scene {
            materials,
            meshes,
            images: textures,
        })
    }

    /// Load vertex and fragment shader text for a name and GLSL version.
    ///
    /// Reads the legacy `shader` and `shader_version` tables; this is unrelated
    /// to model/texture import.
    pub fn load_shader_sources(
        &self,
        name: &str,
        glsl_version_string: &str,
    ) -> Result<(String, String), DBLoaderError> {
        let conn = Connection::open(Path::new(&self.filename)).map_err(DBLoaderError::DBError)?;
        let shader_id: i32 = conn
            .query_row(
                "SELECT id FROM shader WHERE name = ?1",
                params![name],
                |row| row.get(0),
            )
            .map_err(DBLoaderError::DBError)?;

        let vertex_source: String = conn
            .query_row(
                "SELECT source FROM shader_version WHERE shader_id = ?1 AND version = ?2 AND type = 'vertex'",
                params![shader_id, glsl_version_string],
                |row| row.get(0),
            )
            .map_err(DBLoaderError::DBError)?;

        let fragment_source: String = conn
            .query_row(
                "SELECT source FROM shader_version WHERE shader_id = ?1 AND version = ?2 AND type = 'fragment'",
                params![shader_id, glsl_version_string],
                |row| row.get(0),
            )
            .map_err(DBLoaderError::DBError)?;

        Ok((vertex_source, fragment_source))
    }
}

/// Save a [`Scene`] into the SQLite database format consumed by [`DBLoader::load_scene`].
///
/// The legacy schema is lossy for current scenes: indexed meshes are expanded
/// into vertices, mesh transforms are not saved, and modern PBR/alpha material
/// fields are not represented.
#[cfg(feature = "sqlite")]
pub fn save_scene_to_sqlite(scene: &Scene, db_path: &Path) -> Result<(), DBLoaderError> {
    if scene.meshes.is_empty() {
        return Err(DBLoaderError::InvalidData(
            "Cannot save empty scene with no meshes to SQLite".to_string(),
        ));
    }

    let mut conn = Connection::open(db_path).map_err(DBLoaderError::DBError)?;
    let tx = conn.transaction().map_err(DBLoaderError::DBError)?;

    tx.execute_batch(
        "DROP TABLE IF EXISTS vertex;
         DROP TABLE IF EXISTS scene_node;
         DROP TABLE IF EXISTS material;
         DROP TABLE IF EXISTS texture;
         CREATE TABLE vertex(
             id INTEGER PRIMARY KEY AUTOINCREMENT,
             px REAL NOT NULL,
             py REAL NOT NULL,
             pz REAL NOT NULL,
             nx REAL NOT NULL,
             ny REAL NOT NULL,
             nz REAL NOT NULL,
             tu REAL NOT NULL,
             tv REAL NOT NULL
         );
         CREATE TABLE scene_node(
             id INTEGER PRIMARY KEY AUTOINCREMENT,
             name TEXT,
             material_id INTEGER,
             start_position INTEGER NOT NULL,
             end_position INTEGER NOT NULL,
             radius REAL NOT NULL,
             center_x REAL NOT NULL,
             center_y REAL NOT NULL,
             center_z REAL NOT NULL
         );
         CREATE TABLE material(
             id INTEGER PRIMARY KEY AUTOINCREMENT,
             name TEXT,
             normal_texname TEXT,
             dissolve REAL,
             diffuse_r REAL,
             diffuse_g REAL,
             diffuse_b REAL,
             transmittance_r REAL,
             transmittance_g REAL,
             transmittance_b REAL,
             emission_r REAL,
             emission_g REAL,
             emission_b REAL,
             shininess REAL,
             specular_texname TEXT,
             specular_r REAL,
             specular_g REAL,
             specular_b REAL,
             diffuse_texname TEXT,
             ambient_r REAL,
             ambient_g REAL,
             ambient_b REAL,
             ior REAL,
             ambient_texname TEXT,
             illum INTEGER
         );
         CREATE TABLE texture(
             name TEXT PRIMARY KEY NOT NULL,
             image BLOB NOT NULL
         );",
    )
    .map_err(DBLoaderError::DBError)?;

    {
        let mut mat_stmt = tx
            .prepare(
                "INSERT INTO material(
                     name, normal_texname, dissolve,
                     diffuse_r, diffuse_g, diffuse_b,
                     transmittance_r, transmittance_g, transmittance_b,
                     emission_r, emission_g, emission_b,
                     shininess, specular_texname,
                     specular_r, specular_g, specular_b,
                     diffuse_texname,
                     ambient_r, ambient_g, ambient_b,
                     ior, ambient_texname, illum
                 ) VALUES (
                     ?1, ?2, ?3,
                     ?4, ?5, ?6,
                     0.0, 0.0, 0.0,
                     0.0, 0.0, 0.0,
                     ?7, '',
                     0.0, 0.0, 0.0,
                     ?8,
                     0.0, 0.0, 0.0,
                     1.0, '', 0
                 )",
            )
            .map_err(DBLoaderError::DBError)?;

        for mat in &scene.materials {
            let shininess = ((1.0 - mat.roughness_factor.clamp(0.0, 1.0)) * 128.0) as f64;
            mat_stmt
                .execute(params![
                    mat.name,
                    mat.normal_texname,
                    mat.opacity as f64,
                    mat.diffuse[0] as f64,
                    mat.diffuse[1] as f64,
                    mat.diffuse[2] as f64,
                    shininess,
                    mat.diffuse_texname,
                ])
                .map_err(DBLoaderError::DBError)?;
        }
    }

    {
        let mut vert_stmt = tx
            .prepare(
                "INSERT INTO vertex(px, py, pz, nx, ny, nz, tu, tv) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            )
            .map_err(DBLoaderError::DBError)?;
        let mut node_stmt = tx
            .prepare(
                "INSERT INTO scene_node(\
                     name, material_id, start_position, end_position, \
                     radius, center_x, center_y, center_z\
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            )
            .map_err(DBLoaderError::DBError)?;

        let mut cursor: usize = 0;
        for mesh in &scene.meshes {
            if mesh.material_index >= scene.materials.len() {
                return Err(DBLoaderError::InvalidData(format!(
                    "Mesh '{}' references out-of-bounds material index {} (materials: {})",
                    mesh.name,
                    mesh.material_index,
                    scene.materials.len()
                )));
            }

            let start_pos = i32::try_from(cursor).map_err(|_| {
                DBLoaderError::InvalidData("Vertex count exceeds i32 maximum".to_string())
            })?;

            let mut mesh_vert_count: usize = 0;
            if mesh.indices.is_empty() {
                for v in &mesh.vertices {
                    vert_stmt
                        .execute(params![
                            v.position[0] as f64,
                            v.position[1] as f64,
                            v.position[2] as f64,
                            v.normal[0] as f64,
                            v.normal[1] as f64,
                            v.normal[2] as f64,
                            v.texcoord[0] as f64,
                            v.texcoord[1] as f64,
                        ])
                        .map_err(DBLoaderError::DBError)?;
                    mesh_vert_count += 1;
                }
            } else {
                for &idx in &mesh.indices {
                    let v = mesh.vertices.get(idx as usize).ok_or_else(|| {
                        DBLoaderError::InvalidData(format!(
                            "Mesh '{}' index {} out of bounds (vertices: {})",
                            mesh.name,
                            idx,
                            mesh.vertices.len()
                        ))
                    })?;
                    vert_stmt
                        .execute(params![
                            v.position[0] as f64,
                            v.position[1] as f64,
                            v.position[2] as f64,
                            v.normal[0] as f64,
                            v.normal[1] as f64,
                            v.normal[2] as f64,
                            v.texcoord[0] as f64,
                            v.texcoord[1] as f64,
                        ])
                        .map_err(DBLoaderError::DBError)?;
                    mesh_vert_count += 1;
                }
            }

            cursor = cursor
                .checked_add(mesh_vert_count)
                .ok_or_else(|| DBLoaderError::InvalidData("Vertex count overflow".to_string()))?;
            let end_pos = i32::try_from(cursor).map_err(|_| {
                DBLoaderError::InvalidData("Vertex count exceeds i32 maximum".to_string())
            })?;
            let material_id = i32::try_from(mesh.material_index + 1).map_err(|_| {
                DBLoaderError::InvalidData("Material id exceeds i32 maximum".to_string())
            })?;

            node_stmt
                .execute(params![
                    mesh.name,
                    material_id,
                    start_pos,
                    end_pos,
                    mesh.radius as f64,
                    mesh.center[0] as f64,
                    mesh.center[1] as f64,
                    mesh.center[2] as f64,
                ])
                .map_err(DBLoaderError::DBError)?;
        }

        if cursor == 0 {
            return Err(DBLoaderError::InvalidData(
                "Cannot save scene with no vertices to SQLite".to_string(),
            ));
        }
    }

    {
        let mut tex_stmt = tx
            .prepare("INSERT OR REPLACE INTO texture(name, image) VALUES (?1, ?2)")
            .map_err(DBLoaderError::DBError)?;
        for blob in &scene.images {
            tex_stmt
                .execute(params![blob.name, blob.image])
                .map_err(DBLoaderError::DBError)?;
        }
    }

    tx.commit().map_err(DBLoaderError::DBError)?;
    Ok(())
}

/// Convert a Wavefront `.obj` file into Quick3D's SQLite scene database.
///
/// The OBJ is parsed with `tobj`; SQLite access is provided by `rusqlite`.
/// The output follows the legacy schema limitations documented by
/// [`save_scene_to_sqlite`].
#[cfg(feature = "sqlite")]
pub fn obj_to_sqlite(wavefront_path: &str, database_path: &str) -> Result<(), DBLoaderError> {
    let scene = Scene::from_obj_file(wavefront_path).map_err(|e| {
        DBLoaderError::InvalidData(format!("Failed to load OBJ '{}': {}", wavefront_path, e))
    })?;
    save_scene_to_sqlite(&scene, Path::new(database_path))
}

#[cfg(feature = "sqlite")]
#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
pub extern "C" fn free_db_loader(handle: u64) {
    crate::ffi_handles::remove::<DBLoader>(handle, crate::ffi_handles::DB_LOADER);
}

#[cfg(not(feature = "sqlite"))]
#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
pub extern "C" fn free_db_loader(_handle: u64) {}

#[cfg(feature = "sqlite")]
#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
/// # Safety
/// `filename_cstr` must point to a valid NUL-terminated C string.
pub unsafe extern "C" fn create_db_loader(filename_cstr: *const libc::c_char) -> u64 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if filename_cstr.is_null() {
            eprintln!("quick3d: create_db_loader filename pointer must not be null");
            return 0;
        }
        let filename = unsafe { CStr::from_ptr(filename_cstr).to_string_lossy().into_owned() };
        match DBLoader::new(&filename) {
            Ok(dbloader) => {
                println!("Loaded {}", &filename);
                crate::ffi_handles::insert(crate::ffi_handles::DB_LOADER, dbloader)
            }
            Err(e) => {
                eprintln!("quick3d: Unable to create database loader for {}: {:?}", filename, e);
                0
            }
        }
    }))
    .unwrap_or_else(|_| {
        eprintln!("quick3d: panic caught in create_db_loader");
        0
    })
}

#[cfg(not(feature = "sqlite"))]
#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
/// # Safety
/// `filename_cstr` must point to a valid NUL-terminated C string.
pub unsafe extern "C" fn create_db_loader(_filename_cstr: *const libc::c_char) -> u64 {
    eprintln!("quick3d: The SQLite feature is not enabled");
    0
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use image::{DynamicImage, ImageFormat, Rgba, RgbaImage};

    use super::*;

    fn encode_test_rgba(format: ImageFormat) -> (RgbaImage, Vec<u8>) {
        let mut rgba = RgbaImage::new(2, 2);
        rgba.put_pixel(0, 0, Rgba([255, 0, 0, 255]));
        rgba.put_pixel(1, 0, Rgba([0, 255, 0, 255]));
        rgba.put_pixel(0, 1, Rgba([0, 0, 255, 255]));
        rgba.put_pixel(1, 1, Rgba([255, 255, 0, 255]));

        let mut buf = Vec::new();
        let img = if format == ImageFormat::Jpeg {
            DynamicImage::ImageRgb8(DynamicImage::ImageRgba8(rgba.clone()).to_rgb8())
        } else {
            DynamicImage::ImageRgba8(rgba.clone())
        };
        img.write_to(&mut Cursor::new(&mut buf), format)
            .unwrap_or_else(|e| panic!("failed to encode {:?} test fixture: {:?}", format, e));
        (rgba, buf)
    }

    #[test]
    fn test_detect_image_format_extensions_and_case() {
        assert_eq!(detect_image_format("albedo.png"), Some(ImageFormat::Png));
        assert_eq!(detect_image_format("TEXTURE.PNG"), Some(ImageFormat::Png));
        assert_eq!(detect_image_format("wood.jpg"), Some(ImageFormat::Jpeg));
        assert_eq!(
            detect_image_format("DIR/SUB/PHOTO.JPG"),
            Some(ImageFormat::Jpeg)
        );
        assert_eq!(
            detect_image_format("textures\\chair\\Wood.JPEG"),
            Some(ImageFormat::Jpeg)
        );
        assert_eq!(detect_image_format("decal.tga"), Some(ImageFormat::Tga));
        assert_eq!(
            detect_image_format("models\\Mask.TGA"),
            Some(ImageFormat::Tga)
        );
        assert_eq!(detect_image_format("ui.bmp"), Some(ImageFormat::Bmp));
        assert_eq!(detect_image_format("Hud.BmP"), Some(ImageFormat::Bmp));

        assert_eq!(detect_image_format(""), None);
        assert_eq!(detect_image_format("no_extension"), None);
        assert_eq!(detect_image_format("dir.png/no_ext"), None);
        assert_eq!(detect_image_format("dir.jpg\\no_ext"), None);
        assert_eq!(detect_image_format("trailing_dot."), None);
        assert_eq!(detect_image_format("texture.unknown_ext"), None);
        assert_eq!(detect_image_format(".png"), None);
    }

    #[test]
    fn test_decode_image_bytes_formats_and_tga_extension() {
        for (ext_name, fmt, lossless) in [
            ("textures/diffuse.PNG", ImageFormat::Png, true),
            ("textures\\albedo.JPG", ImageFormat::Jpeg, false),
            ("textures/albedo.jpeg", ImageFormat::Jpeg, false),
            ("textures/mask.TGA", ImageFormat::Tga, true),
            ("textures\\hud.BmP", ImageFormat::Bmp, true),
        ] {
            let (expected_rgba, encoded) = encode_test_rgba(fmt);
            if fmt == ImageFormat::Tga {
                // TGA lacks magic bytes, so extensionless guessing fails while extension detection works.
                assert!(
                    image::load_from_memory(&encoded).is_err(),
                    "expected TGA magic-byte guessing to fail without extension"
                );
            }
            let blob = ImageBlob {
                name: ext_name.to_string(),
                image: encoded,
            };
            let decoded = decode_image_blob(&blob)
                .unwrap_or_else(|e| panic!("decode_image_blob({}) failed: {:?}", ext_name, e));
            let decoded_rgba = decoded.to_rgba8();
            assert_eq!(decoded_rgba.dimensions(), (2, 2));
            if lossless {
                assert_eq!(decoded_rgba.as_raw(), expected_rgba.as_raw());
            }
        }
    }

    #[test]
    fn test_decode_image_bytes_fallbacks_and_malformed_inputs() {
        let (expected_rgba, png_bytes) = encode_test_rgba(ImageFormat::Png);
        let (_jpg_rgba, jpg_bytes) = encode_test_rgba(ImageFormat::Jpeg);

        // Missing or unknown extensions fall back to content sniffing.
        let no_ext = decode_image_bytes("no_extension", &png_bytes)
            .expect("missing extension should fall back to magic bytes");
        assert_eq!(no_ext.to_rgba8().as_raw(), expected_rgba.as_raw());

        let unknown_ext = decode_image_bytes("blob.custom_tex", &png_bytes)
            .expect("unknown extension should fall back to magic bytes");
        assert_eq!(unknown_ext.to_rgba8().as_raw(), expected_rgba.as_raw());

        // Mismatched extension (JPEG payload named .png) falls back to content sniffing.
        let mismatched = decode_image_bytes("mislabeled.png", &jpg_bytes)
            .expect("mismatched extension should fall back to magic bytes");
        assert_eq!(mismatched.to_rgba8().dimensions(), (2, 2));

        // Corrupt or empty buffers fail cleanly without panicking.
        assert!(decode_image_bytes("bad.png", b"not-a-png").is_err());
        assert!(decode_image_bytes("bad.tga", b"12").is_err());
        assert!(decode_image_bytes("empty.jpg", &[]).is_err());
        assert!(decode_image_bytes("empty_unknown", &[]).is_err());
    }

    fn png_crc32(data: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &b in data {
            crc ^= b as u32;
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            }
        }
        !crc
    }

    fn build_png_chunk(chunk_type: &[u8; 4], payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(12 + payload.len());
        out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        out.extend_from_slice(chunk_type);
        out.extend_from_slice(payload);
        let crc = png_crc32(&out[4..]);
        out.extend_from_slice(&crc.to_be_bytes());
        out
    }

    #[test]
    fn test_decode_image_bytes_sanitizes_duplicate_iccp_png() {
        let (expected_rgba, png_bytes) = encode_test_rgba(ImageFormat::Png);
        // PNG header (8) + IHDR chunk (4 len + 4 type + 13 data + 4 crc = 25) = 33 bytes
        assert!(png_bytes.len() > 33);
        let iccp_payload = b"icc\0\0\x78\x9c\x03\x00\x00\x00\x00\x01";
        let iccp_chunk = build_png_chunk(b"iCCP", iccp_payload);
        let bad_second_iccp = build_png_chunk(b"iCCP", b"bad");

        let mut dup_png =
            Vec::with_capacity(png_bytes.len() + iccp_chunk.len() + bad_second_iccp.len());
        dup_png.extend_from_slice(&png_bytes[..33]);
        dup_png.extend_from_slice(&iccp_chunk);
        dup_png.extend_from_slice(&bad_second_iccp);
        dup_png.extend_from_slice(&png_bytes[33..]);

        let sanitized = sanitize_png_bytes(&dup_png)
            .expect("sanitize_png_bytes should strip duplicate iCCP chunks");
        assert_eq!(sanitized.len(), png_bytes.len() + iccp_chunk.len());

        let decoded = decode_image_bytes("textures/dup_iccp.PNG", &dup_png)
            .expect("decode_image_bytes should decode PNG with duplicate iCCP chunks");
        assert_eq!(decoded.to_rgba8().as_raw(), expected_rgba.as_raw());
    }

    #[cfg(feature = "sqlite")]
    #[test]
    fn test_save_and_load_scene_sqlite_roundtrip() {
        let (_rgba, png_bytes) = encode_test_rgba(ImageFormat::Png);
        let scene = Scene {
            materials: vec![Material::new("mat'0", [0.25, 0.5, 0.75], "albedo.png")],
            meshes: vec![Mesh {
                name: "tri'mesh".to_string(),
                vertices: vec![
                    Vertex8f32 {
                        position: [0.0, 0.0, 0.0],
                        normal: [0.0, 0.0, 1.0],
                        texcoord: [0.0, 0.0],
                    },
                    Vertex8f32 {
                        position: [1.0, 0.0, 0.0],
                        normal: [0.0, 0.0, 1.0],
                        texcoord: [1.0, 0.0],
                    },
                    Vertex8f32 {
                        position: [0.0, 1.0, 0.0],
                        normal: [0.0, 0.0, 1.0],
                        texcoord: [0.0, 1.0],
                    },
                ],
                indices: vec![0, 1, 2],
                material_index: 0,
                radius: 1.0,
                center: [0.25, 0.25, 0.0],
                matrix: RefCell::new(Mat4::IDENTITY),
                lods: Vec::new(),
            }],
            images: vec![ImageBlob {
                name: "albedo.png".to_string(),
                image: png_bytes.clone(),
            }],
        };

        let db_path =
            std::env::temp_dir().join(format!("quick3d_roundtrip_{}.db", std::process::id()));
        save_scene_to_sqlite(&scene, &db_path).expect("save_scene_to_sqlite should succeed");
        let loaded = DBLoader::new(db_path.to_str().unwrap())
            .expect("DBLoader::new should open written DB")
            .load_scene()
            .expect("DBLoader::load_scene should read written DB");
        let _ = std::fs::remove_file(&db_path);

        assert_eq!(loaded.materials.len(), 1);
        assert_eq!(loaded.materials[0].name, "mat'0");
        assert_eq!(loaded.materials[0].diffuse, [0.25, 0.5, 0.75]);
        assert_eq!(loaded.materials[0].diffuse_texname, "albedo.png");
        assert_eq!(loaded.meshes.len(), 1);
        assert_eq!(loaded.meshes[0].name, "tri'mesh");
        assert_eq!(loaded.meshes[0].vertices.len(), 3);
        assert_eq!(loaded.meshes[0].material_index, 0);
        assert_eq!(loaded.images.len(), 1);
        assert_eq!(loaded.images[0].image, png_bytes);
    }
}
