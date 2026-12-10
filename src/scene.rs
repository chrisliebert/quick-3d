// Copyright 2016 (C) Chris Liebert

use std::cell::RefCell;
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;
use flate2::Compression;
use glam::Mat4;

use crate::common::{ImageBlob, Material, Mesh, Vertex8f32};
use crate::objloader::{load_obj_scene, resolve_model_path};

const Q3D2_MAGIC: &[u8; 4] = b"Q3D2";

/// Errors produced when encoding or decoding scene files.
#[derive(Debug)]
pub enum SceneError {
    Io(io::Error),
    Format(String),
}

impl From<io::Error> for SceneError {
    fn from(err: io::Error) -> Self {
        SceneError::Io(err)
    }
}

/// Geometry and material information that can be rendered.
///
/// A `Scene` contains geometry (`meshes`), `materials`, and embedded texture `images`.
#[derive(Debug, PartialEq)]
pub struct Scene {
    pub materials: Vec<Material>,
    pub meshes: Vec<Mesh>,
    pub images: Vec<ImageBlob>,
}

fn read_u32_le<R: Read>(r: &mut R) -> Result<u32, SceneError> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)?;
    Ok(u32::from_le_bytes(buf))
}

fn write_u32_le<W: Write>(w: &mut W, v: u32) -> Result<(), SceneError> {
    w.write_all(&v.to_le_bytes())?;
    Ok(())
}

fn read_u64_le<R: Read>(r: &mut R) -> Result<u64, SceneError> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf)?;
    Ok(u64::from_le_bytes(buf))
}

fn write_u64_le<W: Write>(w: &mut W, v: u64) -> Result<(), SceneError> {
    w.write_all(&v.to_le_bytes())?;
    Ok(())
}

fn read_u64_be<R: Read>(r: &mut R) -> Result<u64, SceneError> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf)?;
    Ok(u64::from_be_bytes(buf))
}

fn write_u64_be<W: Write>(w: &mut W, v: u64) -> Result<(), SceneError> {
    w.write_all(&v.to_be_bytes())?;
    Ok(())
}

fn read_f32_be<R: Read>(r: &mut R) -> Result<f32, SceneError> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)?;
    Ok(f32::from_be_bytes(buf))
}

fn write_f32_be<W: Write>(w: &mut W, v: f32) -> Result<(), SceneError> {
    w.write_all(&v.to_be_bytes())?;
    Ok(())
}

fn read_string_be<R: Read>(r: &mut R) -> Result<String, SceneError> {
    let len = read_u64_be(r)? as usize;
    if len > 64 * 1024 * 1024 {
        return Err(SceneError::Format(format!("string length {} too large", len)));
    }
    let mut bytes = vec![0u8; len];
    r.read_exact(&mut bytes)?;
    String::from_utf8(bytes).map_err(|e| SceneError::Format(format!("invalid UTF-8 string: {}", e)))
}

fn write_string_be<W: Write>(w: &mut W, s: &str) -> Result<(), SceneError> {
    write_u64_be(w, s.len() as u64)?;
    w.write_all(s.as_bytes())?;
    Ok(())
}

fn read_bytes_be<R: Read>(r: &mut R) -> Result<Vec<u8>, SceneError> {
    let len = read_u64_be(r)? as usize;
    if len > 256 * 1024 * 1024 {
        return Err(SceneError::Format(format!("byte buffer length {} too large", len)));
    }
    let mut bytes = vec![0u8; len];
    r.read_exact(&mut bytes)?;
    Ok(bytes)
}

fn write_bytes_be<W: Write>(w: &mut W, b: &[u8]) -> Result<(), SceneError> {
    write_u64_be(w, b.len() as u64)?;
    w.write_all(b)?;
    Ok(())
}

fn read_f32_seq<R: Read, const N: usize>(r: &mut R) -> Result<[f32; N], SceneError> {
    let len = read_u64_be(r)? as usize;
    if len != N {
        return Err(SceneError::Format(format!(
            "expected sequence of length {}, got {}",
            N, len
        )));
    }
    let mut out = [0.0f32; N];
    for item in &mut out {
        *item = read_f32_be(r)?;
    }
    Ok(out)
}

fn write_f32_seq<W: Write, const N: usize>(w: &mut W, vals: &[f32; N]) -> Result<(), SceneError> {
    write_u64_be(w, N as u64)?;
    for &v in vals {
        write_f32_be(w, v)?;
    }
    Ok(())
}

fn read_string_le<R: Read>(r: &mut R) -> Result<String, SceneError> {
    let len = read_u32_le(r)? as usize;
    let mut bytes = vec![0u8; len];
    r.read_exact(&mut bytes)?;
    String::from_utf8(bytes).map_err(|e| SceneError::Format(format!("invalid UTF-8: {}", e)))
}

fn write_string_le<W: Write>(w: &mut W, s: &str) -> Result<(), SceneError> {
    write_u32_le(w, s.len() as u32)?;
    w.write_all(s.as_bytes())?;
    Ok(())
}

impl Scene {
    /// Decode a `Scene` from the legacy `bincode 0.5.9` + `rustc-serialize` big-endian stream.
    pub fn decode_from_reader<R: Read>(r: &mut R) -> Result<Scene, SceneError> {
        let num_materials = read_u64_be(r)? as usize;
        if num_materials > 1_000_000 {
            return Err(SceneError::Format(format!("too many materials: {}", num_materials)));
        }
        let mut materials = Vec::with_capacity(num_materials);
        for _ in 0..num_materials {
            let name = read_string_be(r)?;
            let diffuse = read_f32_seq::<R, 3>(r)?;
            let diffuse_texname = read_string_be(r)?;
            materials.push(Material {
                name,
                diffuse,
                diffuse_texname,
            });
        }

        let num_meshes = read_u64_be(r)? as usize;
        if num_meshes > 1_000_000 {
            return Err(SceneError::Format(format!("too many meshes: {}", num_meshes)));
        }
        let mut meshes = Vec::with_capacity(num_meshes);
        for _ in 0..num_meshes {
            let name = read_string_be(r)?;
            let num_vertices = read_u64_be(r)? as usize;
            if num_vertices > 50_000_000 {
                return Err(SceneError::Format(format!("too many vertices: {}", num_vertices)));
            }
            let mut vertices = Vec::with_capacity(num_vertices);
            for _ in 0..num_vertices {
                let position = read_f32_seq::<R, 3>(r)?;
                let normal = read_f32_seq::<R, 3>(r)?;
                let texcoord = read_f32_seq::<R, 2>(r)?;
                vertices.push(Vertex8f32 {
                    position,
                    normal,
                    texcoord,
                });
            }
            let material_index = read_u64_be(r)? as usize;
            let radius = read_f32_be(r)?;
            let center = read_f32_seq::<R, 3>(r)?;
            let mut m = [0.0f32; 16];
            for item in &mut m {
                *item = read_f32_be(r)?;
            }
            let matrix = Mat4::from_cols_array(&[
                m[0], m[4], m[8], m[12],
                m[1], m[5], m[9], m[13],
                m[2], m[6], m[10], m[14],
                m[3], m[7], m[11], m[15],
            ]);
            meshes.push(Mesh {
                name,
                vertices,
                indices: Vec::new(),
                material_index,
                radius,
                center,
                matrix: RefCell::new(matrix),
            });
        }

        let num_images = read_u64_be(r)? as usize;
        if num_images > 1_000_000 {
            return Err(SceneError::Format(format!("too many images: {}", num_images)));
        }
        let mut images = Vec::with_capacity(num_images);
        for _ in 0..num_images {
            let name = read_string_be(r)?;
            let image = read_bytes_be(r)?;
            images.push(ImageBlob { name, image });
        }

        Ok(Scene {
            materials,
            meshes,
            images,
        })
    }

    /// Encode a `Scene` into the `bincode 0.5.9`-compatible big-endian wire format.
    pub fn encode_to_writer<W: Write>(&self, w: &mut W) -> Result<(), SceneError> {
        write_u64_be(w, self.materials.len() as u64)?;
        for mat in &self.materials {
            write_string_be(w, &mat.name)?;
            write_f32_seq(w, &mat.diffuse)?;
            write_string_be(w, &mat.diffuse_texname)?;
        }

        write_u64_be(w, self.meshes.len() as u64)?;
        for mesh in &self.meshes {
            write_string_be(w, &mesh.name)?;
            write_u64_be(w, mesh.vertices.len() as u64)?;
            for v in &mesh.vertices {
                write_f32_seq(w, &v.position)?;
                write_f32_seq(w, &v.normal)?;
                write_f32_seq(w, &v.texcoord)?;
            }
            write_u64_be(w, mesh.material_index as u64)?;
            write_f32_be(w, mesh.radius)?;
            write_f32_seq(w, &mesh.center)?;
            let cols = mesh.matrix.borrow().to_cols_array();
            let row_major = [
                cols[0], cols[4], cols[8], cols[12],
                cols[1], cols[5], cols[9], cols[13],
                cols[2], cols[6], cols[10], cols[14],
                cols[3], cols[7], cols[11], cols[15],
            ];
            for val in row_major {
                write_f32_be(w, val)?;
            }
        }

        write_u64_be(w, self.images.len() as u64)?;
        for img in &self.images {
            write_string_be(w, &img.name)?;
            write_bytes_be(w, &img.image)?;
        }

        w.flush()?;
        Ok(())
    }

    /// Write fast native Q3D2 binary cache (supports indexed meshes + bulk slice I/O).
    pub fn write_q3d2<W: Write>(&self, w: &mut W) -> Result<(), SceneError> {
        w.write_all(Q3D2_MAGIC)?;
        write_u32_le(w, self.materials.len() as u32)?;
        for mat in &self.materials {
            write_string_le(w, &mat.name)?;
            for c in mat.diffuse {
                w.write_all(&c.to_le_bytes())?;
            }
            write_string_le(w, &mat.diffuse_texname)?;
        }

        write_u32_le(w, self.meshes.len() as u32)?;
        for mesh in &self.meshes {
            write_string_le(w, &mesh.name)?;
            write_u32_le(w, mesh.material_index as u32)?;
            w.write_all(&mesh.radius.to_le_bytes())?;
            for c in mesh.center {
                w.write_all(&c.to_le_bytes())?;
            }
            for f in mesh.matrix.borrow().to_cols_array() {
                w.write_all(&f.to_le_bytes())?;
            }
            write_u64_le(w, mesh.vertices.len() as u64)?;
            w.write_all(bytemuck::cast_slice(&mesh.vertices))?;
            write_u64_le(w, mesh.indices.len() as u64)?;
            w.write_all(bytemuck::cast_slice(&mesh.indices))?;
        }

        write_u32_le(w, self.images.len() as u32)?;
        for img in &self.images {
            write_string_le(w, &img.name)?;
            write_u64_le(w, img.image.len() as u64)?;
            w.write_all(&img.image)?;
        }

        w.flush()?;
        Ok(())
    }

    /// Read fast native Q3D2 binary cache (after the 4-byte magic header).
    pub fn read_q3d2_body<R: Read>(r: &mut R) -> Result<Scene, SceneError> {
        let num_materials = read_u32_le(r)? as usize;
        let mut materials = Vec::with_capacity(num_materials);
        for _ in 0..num_materials {
            let name = read_string_le(r)?;
            let mut dbuf = [0u8; 12];
            r.read_exact(&mut dbuf)?;
            let diffuse = [
                f32::from_le_bytes(dbuf[0..4].try_into().unwrap()),
                f32::from_le_bytes(dbuf[4..8].try_into().unwrap()),
                f32::from_le_bytes(dbuf[8..12].try_into().unwrap()),
            ];
            let diffuse_texname = read_string_le(r)?;
            materials.push(Material {
                name,
                diffuse,
                diffuse_texname,
            });
        }

        let num_meshes = read_u32_le(r)? as usize;
        let mut meshes = Vec::with_capacity(num_meshes);
        for _ in 0..num_meshes {
            let name = read_string_le(r)?;
            let material_index = read_u32_le(r)? as usize;
            let mut fbuf = [0u8; 16 + 64];
            r.read_exact(&mut fbuf)?;
            let radius = f32::from_le_bytes(fbuf[0..4].try_into().unwrap());
            let center = [
                f32::from_le_bytes(fbuf[4..8].try_into().unwrap()),
                f32::from_le_bytes(fbuf[8..12].try_into().unwrap()),
                f32::from_le_bytes(fbuf[12..16].try_into().unwrap()),
            ];
            let mut cols = [0.0f32; 16];
            for (i, c) in cols.iter_mut().enumerate() {
                let s = 16 + i * 4;
                *c = f32::from_le_bytes(fbuf[s..s + 4].try_into().unwrap());
            }
            let num_verts = read_u64_le(r)? as usize;
            let mut vertices = vec![
                Vertex8f32 {
                    position: [0.0; 3],
                    normal: [0.0; 3],
                    texcoord: [0.0; 2],
                };
                num_verts
            ];
            r.read_exact(bytemuck::cast_slice_mut(&mut vertices))?;

            let num_indices = read_u64_le(r)? as usize;
            let mut indices = vec![0u32; num_indices];
            r.read_exact(bytemuck::cast_slice_mut(&mut indices))?;

            meshes.push(Mesh {
                name,
                vertices,
                indices,
                material_index,
                radius,
                center,
                matrix: RefCell::new(Mat4::from_cols_array(&cols)),
            });
        }

        let num_images = read_u32_le(r)? as usize;
        let mut images = Vec::with_capacity(num_images);
        for _ in 0..num_images {
            let name = read_string_le(r)?;
            let len = read_u64_le(r)? as usize;
            let mut image = vec![0u8; len];
            r.read_exact(&mut image)?;
            images.push(ImageBlob { name, image });
        }

        Ok(Scene {
            materials,
            meshes,
            images,
        })
    }

    pub fn from_binary_file(filename: String) -> Result<Scene, SceneError> {
        let file = File::open(filename)?;
        let mut reader = BufReader::new(file);
        let mut magic = [0u8; 4];
        if reader.read_exact(&mut magic).is_ok() && &magic == Q3D2_MAGIC {
            return Self::read_q3d2_body(&mut reader);
        }
        reader.seek(SeekFrom::Start(0))?;
        Self::decode_from_reader(&mut reader)
    }

    pub fn to_binary_file(&self, filename: String) -> Result<(), SceneError> {
        let file = File::create(filename)?;
        let mut writer = BufWriter::new(file);
        self.encode_to_writer(&mut writer)
    }

    pub fn from_compressed_binary_file(filename: String) -> Result<Scene, SceneError> {
        let file = File::open(filename)?;
        let reader = BufReader::new(file);
        let mut decoder = ZlibDecoder::new(reader);
        Self::decode_from_reader(&mut decoder)
    }

    pub fn to_compressed_binary_file(&self, filename: String) -> Result<(), SceneError> {
        let file = File::create(filename)?;
        let writer = BufWriter::new(file);
        let mut encoder = ZlibEncoder::new(writer, Compression::best());
        self.encode_to_writer(&mut encoder)
    }

    /// Load a Wavefront `.obj` file, automatically reading/writing a fast `Q3D2` binary cache
    /// under `cache/<filename>.q3d2.bin` when up-to-date.
    pub fn from_obj_file(filename: impl AsRef<Path>) -> Result<Scene, SceneError> {
        let requested = filename.as_ref();
        let resolved = resolve_model_path(requested).unwrap_or_else(|| requested.to_path_buf());
        let cache_name = resolved
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("scene.obj");
        let cache_path = PathBuf::from("cache").join(format!("{}.q3d2.bin", cache_name));

        let cache_fresh = if let (Ok(obj_meta), Ok(cache_meta)) =
            (fs::metadata(&resolved), fs::metadata(&cache_path))
        {
            match (obj_meta.modified(), cache_meta.modified()) {
                (Ok(obj_t), Ok(cache_t)) => cache_t >= obj_t,
                _ => cache_path.is_file(),
            }
        } else {
            false
        };

        if cache_fresh {
            if let Ok(scene) = Self::from_binary_file(cache_path.to_string_lossy().into_owned()) {
                return Ok(scene);
            }
        }

        let scene = load_obj_scene(&resolved)?;
        if let Some(parent) = cache_path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        if let Ok(f) = File::create(&cache_path) {
            let mut writer = BufWriter::new(f);
            let _ = scene.write_q3d2(&mut writer);
        }
        Ok(scene)
    }
}
