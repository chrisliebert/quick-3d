// Copyright(C) 2016-2026 Chris Liebert

#[cfg(feature = "sqlite")]
use std::ffi::CStr;
#[cfg(feature = "sqlite")]
use std::io::{Error, ErrorKind};
#[cfg(feature = "sqlite")]
use std::path::Path;

#[cfg(feature = "sqlite")]
use glam::Mat4;
#[cfg(feature = "sqlite")]
use rusqlite::{params, Connection};
#[cfg(feature = "sqlite")]
use std::cell::RefCell;

#[cfg(feature = "sqlite")]
use crate::common::{ImageBlob, Material, Mesh, Vertex8f32};
#[cfg(feature = "sqlite")]
use crate::scene::Scene;

/// SQLite database loader for scenes and shaders.
pub struct DBLoader {
    #[allow(dead_code)]
    filename: String,
}

#[cfg(feature = "sqlite")]
#[derive(Debug)]
pub enum DBLoaderError {
    IoError(Error),
    DBError(rusqlite::Error),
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
            panic!("No vertices defined in database");
        }

        let mut material_stmt = conn
            .prepare("SELECT name, diffuse_r, diffuse_g, diffuse_b, diffuse_texname FROM material")
            .map_err(DBLoaderError::DBError)?;
        let material_iter = material_stmt
            .query_map(params![], |row| {
                let diffuse_r: f64 = row.get(1)?;
                let diffuse_g: f64 = row.get(2)?;
                let diffuse_b: f64 = row.get(3)?;
                Ok(Material {
                    name: row.get(0)?,
                    diffuse: [diffuse_r as f32, diffuse_g as f32, diffuse_b as f32],
                    diffuse_texname: row.get(4)?,
                })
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
                Ok(SceneNodeTableRow {
                    name: row.get(0)?,
                    material_index: material_id as usize - 1,
                    start_position: row.get(2)?,
                    end_position: row.get(3)?,
                    radius: row.get(4)?,
                    center_x: row.get(5)?,
                    center_y: row.get(6)?,
                    center_z: row.get(7)?,
                })
            })
            .map_err(DBLoaderError::DBError)?;

        for scene_node in scene_node_iter {
            let sn = scene_node.map_err(DBLoaderError::DBError)?;
            let slice = &vertices[sn.start_position as usize..sn.end_position as usize];
            if sn.material_index >= materials.len() {
                panic!("Material index {} out of bounds", sn.material_index);
            }
            meshes.push(Mesh {
                name: sn.name,
                material_index: sn.material_index,
                vertices: slice.to_vec(),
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

#[cfg(feature = "sqlite")]
#[no_mangle]
pub extern "C" fn free_db_loader(ptr: *mut DBLoader) {
    if !ptr.is_null() {
        let box_ptr: Box<DBLoader> = unsafe { Box::from_raw(ptr) };
        drop(box_ptr);
    }
}

#[cfg(not(feature = "sqlite"))]
#[no_mangle]
pub extern "C" fn free_db_loader(_ptr: *mut libc::c_void) {
    panic!("The SQLite feature is not enabled");
}

#[cfg(feature = "sqlite")]
#[no_mangle]
pub extern "C" fn create_db_loader(filename_cstr: *const libc::c_char) -> Box<DBLoader> {
    let filename = unsafe { CStr::from_ptr(filename_cstr).to_string_lossy().into_owned() };
    let dbloader = DBLoader::new(&filename).expect("Unable to create database loader");
    println!("Loaded {}", &filename);
    Box::new(dbloader)
}

#[cfg(not(feature = "sqlite"))]
#[no_mangle]
pub extern "C" fn create_db_loader(_filename_cstr: *const libc::c_char) -> Box<libc::c_void> {
    panic!("The SQLite feature is not enabled");
}
