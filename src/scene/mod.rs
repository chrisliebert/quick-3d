// Copyright 2016 (C) Chris Liebert

pub mod common;
pub mod graph;
pub mod heightfield;
pub mod lod;

use std::cell::RefCell;
use std::fmt;
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Cursor, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;
use flate2::Compression;
use glam::Mat4;
use serde::{Deserialize, Serialize};

use crate::common::{AlphaMode, ImageBlob, Material, Mesh, Vertex8f32};
use crate::objloader::{load_obj_scene, resolve_model_path};

const Q3D2_MAGIC: &[u8; 4] = b"Q3D2";
/// Q3D3 = Q3D2 + per-mesh LOD index buffers (B-094). Q3D2 caches remain readable.
const Q3D3_MAGIC: &[u8; 4] = b"Q3D3";
/// Q3D4 = Q3D3 + full PBR/alpha/emissive/clearcoat/sheen/transmission `Material` fields (B-204).
/// Q3D2 and Q3D3 caches remain readable for backward compatibility.
const Q3D4_MAGIC: &[u8; 4] = b"Q3D4";
const MAX_STRING_BYTES: usize = 64 * 1024 * 1024;
const MAX_BLOB_BYTES: usize = 256 * 1024 * 1024;
const MAX_SCENE_ITEMS: usize = 1_000_000;
const MAX_VERTICES: usize = 50_000_000;
const MAX_INDICES: usize = 150_000_000;
/// Cap total decompressed payload bytes when reading zlib-compressed `.bin.gz` scenes.
const MAX_DECOMPRESSED_BYTES: u64 = 512 * 1024 * 1024;
/// Bound eager `Vec::with_capacity` reservations before validating stream contents.
const MAX_INITIAL_CAPACITY: usize = 4_096;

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

impl fmt::Display for SceneError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SceneError::Io(err) => write!(f, "scene I/O error: {}", err),
            SceneError::Format(msg) => write!(f, "scene format error: {}", msg),
        }
    }
}

impl std::error::Error for SceneError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            SceneError::Io(err) => Some(err),
            SceneError::Format(_) => None,
        }
    }
}

/// Geometry and material information that can be rendered.
///
/// A `Scene` contains geometry (`meshes`), `materials`, and embedded texture `images`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Scene {
    pub materials: Vec<Material>,
    pub meshes: Vec<Mesh>,
    pub images: Vec<ImageBlob>,
}

fn check_len(raw: u64, max: usize, label: &str) -> Result<usize, SceneError> {
    if raw > max as u64 {
        return Err(SceneError::Format(format!("{} {} too large", label, raw)));
    }
    Ok(raw as usize)
}

fn to_u32_len(len: usize, label: &str) -> Result<u32, SceneError> {
    u32::try_from(len)
        .map_err(|_| SceneError::Format(format!("{} {} exceeds u32 maximum", label, len)))
}

fn read_f32_le_at(buf: &[u8], offset: usize) -> f32 {
    f32::from_le_bytes([
        buf[offset],
        buf[offset + 1],
        buf[offset + 2],
        buf[offset + 3],
    ])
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
    let len = check_len(read_u64_be(r)?, MAX_STRING_BYTES, "string length")?;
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
    let len = check_len(read_u64_be(r)?, MAX_BLOB_BYTES, "byte buffer length")?;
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
    let len = read_u64_be(r)?;
    if len != N as u64 {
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

fn read_u8<R: Read>(r: &mut R) -> Result<u8, SceneError> {
    let mut buf = [0u8; 1];
    r.read_exact(&mut buf)?;
    Ok(buf[0])
}

fn write_u8<W: Write>(w: &mut W, v: u8) -> Result<(), SceneError> {
    w.write_all(&[v])?;
    Ok(())
}

fn read_bool<R: Read>(r: &mut R) -> Result<bool, SceneError> {
    match read_u8(r)? {
        0 => Ok(false),
        1 => Ok(true),
        other => Err(SceneError::Format(format!(
            "invalid bool byte {} in scene cache",
            other
        ))),
    }
}

fn write_bool<W: Write>(w: &mut W, v: bool) -> Result<(), SceneError> {
    write_u8(w, if v { 1 } else { 0 })
}

fn read_f32_le<R: Read>(r: &mut R) -> Result<f32, SceneError> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)?;
    Ok(f32::from_le_bytes(buf))
}

fn write_f32_le<W: Write>(w: &mut W, v: f32) -> Result<(), SceneError> {
    w.write_all(&v.to_le_bytes())?;
    Ok(())
}

fn read_exact_vec_bytes<R: Read>(r: &mut R, total_bytes: usize) -> Result<Vec<u8>, SceneError> {
    const INITIAL_CAP: usize = 64 * 1024;
    let mut out = Vec::with_capacity(total_bytes.min(INITIAL_CAP));
    let mut scratch = [0u8; 8192];
    let mut remaining = total_bytes;
    while remaining > 0 {
        let to_read = remaining.min(scratch.len());
        r.read_exact(&mut scratch[..to_read])?;
        out.extend_from_slice(&scratch[..to_read]);
        remaining -= to_read;
    }
    Ok(out)
}

fn read_exact_pod_vec<R: Read, T: bytemuck::Pod>(
    r: &mut R,
    count: usize,
    label: &str,
) -> Result<Vec<T>, SceneError> {
    let elem_size = std::mem::size_of::<T>();
    let _total_bytes = count
        .checked_mul(elem_size)
        .ok_or_else(|| SceneError::Format(format!("{} byte size overflow", label)))?;
    let mut out = Vec::with_capacity(count.min(MAX_INITIAL_CAPACITY));
    if count == 0 {
        return Ok(out);
    }
    let mut chunk = vec![T::zeroed(); count.min(MAX_INITIAL_CAPACITY)];
    let mut remaining = count;
    while remaining > 0 {
        let batch = remaining.min(chunk.len());
        r.read_exact(bytemuck::cast_slice_mut(&mut chunk[..batch]))?;
        out.extend_from_slice(&chunk[..batch]);
        remaining -= batch;
    }
    Ok(out)
}

fn read_string_le<R: Read>(r: &mut R) -> Result<String, SceneError> {
    let len = check_len(read_u32_le(r)? as u64, MAX_STRING_BYTES, "string length")?;
    let bytes = read_exact_vec_bytes(r, len)?;
    String::from_utf8(bytes).map_err(|e| SceneError::Format(format!("invalid UTF-8: {}", e)))
}

fn write_string_le<W: Write>(w: &mut W, s: &str) -> Result<(), SceneError> {
    write_u32_le(w, to_u32_len(s.len(), "string length")?)?;
    w.write_all(s.as_bytes())?;
    Ok(())
}

fn obj_cache_path(resolved: &Path) -> PathBuf {
    let file_name = resolved
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("scene.obj");
    let norm = resolved.to_string_lossy().replace('\\', "/");
    if norm == "models/scene.obj" || norm == "scene.obj" {
        return PathBuf::from("cache").join(format!("{}.q3d2.bin", file_name));
    }
    let canonical_hint = fs::canonicalize(resolved)
        .unwrap_or_else(|_| resolved.to_path_buf())
        .to_string_lossy()
        .replace('\\', "/");
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for b in canonical_hint.as_bytes() {
        hash ^= *b as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    PathBuf::from("cache").join(format!("{}_{:016x}.q3d2.bin", file_name, hash))
}

fn collect_referenced_mtl_paths(obj_path: &Path) -> Vec<PathBuf> {
    let Ok(text) = fs::read_to_string(obj_path) else {
        return Vec::new();
    };
    let parent = obj_path.parent().unwrap_or_else(|| Path::new("."));
    let mut paths = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("mtllib") {
            if rest.starts_with(char::is_whitespace) {
                let mtl_rel = rest.trim();
                if !mtl_rel.is_empty() {
                    paths.push(parent.join(mtl_rel));
                }
            }
        }
    }
    paths
}

impl Scene {
    /// Decode a `Scene` from the legacy big-endian binary stream format
    /// (wire-compatible with `test.bin.gz`).
    ///
    /// This compatibility format contains unindexed vertices and only the
    /// material name, diffuse color, and diffuse texture name. It cannot
    /// restore newer PBR/alpha material fields or mesh indices.
    pub fn decode_from_reader<R: Read>(r: &mut R) -> Result<Scene, SceneError> {
        let num_materials = check_len(read_u64_be(r)?, MAX_SCENE_ITEMS, "material count")?;
        let mut materials = Vec::with_capacity(num_materials.min(MAX_INITIAL_CAPACITY));
        for _ in 0..num_materials {
            let name = read_string_be(r)?;
            let diffuse = read_f32_seq::<R, 3>(r)?;
            let diffuse_texname = read_string_be(r)?;
            materials.push(Material::new(name, diffuse, diffuse_texname));
        }

        let num_meshes = check_len(read_u64_be(r)?, MAX_SCENE_ITEMS, "mesh count")?;
        let mut meshes = Vec::with_capacity(num_meshes.min(MAX_INITIAL_CAPACITY));
        for _ in 0..num_meshes {
            let name = read_string_be(r)?;
            let num_vertices = check_len(read_u64_be(r)?, MAX_VERTICES, "vertex count")?;
            let mut vertices = Vec::with_capacity(num_vertices.min(MAX_INITIAL_CAPACITY));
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
            let raw_mat_idx = read_u64_be(r)?;
            let material_index = usize::try_from(raw_mat_idx).map_err(|_| {
                SceneError::Format(format!("material index {} exceeds usize", raw_mat_idx))
            })?;
            let radius = read_f32_be(r)?;
            let center = read_f32_seq::<R, 3>(r)?;
            let mut m = [0.0f32; 16];
            for item in &mut m {
                *item = read_f32_be(r)?;
            }
            let matrix = Mat4::from_cols_array(&[
                m[0], m[4], m[8], m[12], m[1], m[5], m[9], m[13], m[2], m[6], m[10], m[14], m[3],
                m[7], m[11], m[15],
            ]);
            meshes.push(Mesh {
                name,
                vertices,
                indices: Vec::new(),
                lods: Vec::new(),
                material_index,
                radius,
                center,
                matrix: RefCell::new(matrix),
            });
        }

        let num_images = check_len(read_u64_be(r)?, MAX_SCENE_ITEMS, "image count")?;
        let mut images = Vec::with_capacity(num_images.min(MAX_INITIAL_CAPACITY));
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

    /// Encode a `Scene` into the legacy big-endian binary stream format
    /// (wire-compatible with `test.bin.gz`).
    ///
    /// This format omits mesh indices and modern PBR/alpha material fields.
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
                cols[0], cols[4], cols[8], cols[12], cols[1], cols[5], cols[9], cols[13], cols[2],
                cols[6], cols[10], cols[14], cols[3], cols[7], cols[11], cols[15],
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

    /// Write fast native Q3D4 binary cache (supports indexed meshes, LODs, full PBR `Material` fields, and bulk slice I/O).
    pub fn write_q3d2<W: Write>(&self, w: &mut W) -> Result<(), SceneError> {
        w.write_all(Q3D4_MAGIC)?;
        write_u32_le(w, to_u32_len(self.materials.len(), "material count")?)?;
        for mat in &self.materials {
            write_string_le(w, &mat.name)?;
            for c in mat.diffuse {
                write_f32_le(w, c)?;
            }
            write_string_le(w, &mat.diffuse_texname)?;
            write_string_le(w, &mat.normal_texname)?;
            write_string_le(w, &mat.roughness_texname)?;
            write_string_le(w, &mat.metallic_texname)?;
            write_f32_le(w, mat.metallic_factor)?;
            write_f32_le(w, mat.roughness_factor)?;
            write_f32_le(w, mat.opacity)?;
            match mat.alpha_mode {
                AlphaMode::Opaque => write_u8(w, 0)?,
                AlphaMode::Mask(cutoff) => {
                    write_u8(w, 1)?;
                    write_f32_le(w, cutoff)?;
                }
                AlphaMode::Blend => write_u8(w, 2)?,
            }
            write_f32_le(w, mat.uv_scale[0])?;
            write_f32_le(w, mat.uv_scale[1])?;
            write_f32_le(w, mat.uv_offset[0])?;
            write_f32_le(w, mat.uv_offset[1])?;
            write_string_le(w, &mat.height_texname)?;
            write_bool(w, mat.parallax_enabled)?;
            write_bool(w, mat.double_sided)?;
            for c in mat.emissive_factor {
                write_f32_le(w, c)?;
            }
            write_string_le(w, &mat.emissive_texname)?;
            write_string_le(w, &mat.ao_texname)?;
            write_bool(w, mat.unlit)?;
            write_f32_le(w, mat.clearcoat_factor)?;
            write_f32_le(w, mat.clearcoat_roughness)?;
            write_string_le(w, &mat.clearcoat_normal_texname)?;
            for c in mat.sheen_color {
                write_f32_le(w, c)?;
            }
            write_f32_le(w, mat.sheen_roughness)?;
            write_f32_le(w, mat.transmission_factor)?;
            write_f32_le(w, mat.ior)?;
        }

        write_u32_le(w, to_u32_len(self.meshes.len(), "mesh count")?)?;
        for mesh in &self.meshes {
            write_string_le(w, &mesh.name)?;
            write_u32_le(w, to_u32_len(mesh.material_index, "material index")?)?;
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
            write_u32_le(w, to_u32_len(mesh.lods.len(), "lod count")?)?;
            for lod in &mesh.lods {
                write_u64_le(w, lod.indices.len() as u64)?;
                w.write_all(bytemuck::cast_slice(&lod.indices))?;
                w.write_all(&lod.ratio.to_le_bytes())?;
            }
        }

        write_u32_le(w, to_u32_len(self.images.len(), "image count")?)?;
        for img in &self.images {
            write_string_le(w, &img.name)?;
            write_u64_le(w, img.image.len() as u64)?;
            w.write_all(&img.image)?;
        }

        w.flush()?;
        Ok(())
    }

    /// Read fast native Q3D2 binary cache body (after the 4-byte magic header).
    /// Legacy Q3D2 caches load without LODs or extended PBR material fields.
    pub fn read_q3d2_body<R: Read>(r: &mut R) -> Result<Scene, SceneError> {
        Self::read_q3d_body(r, false, false)
    }

    /// Read a Q3D3 body (Q3D2 layout plus per-mesh LOD index buffers).
    pub fn read_q3d3_body<R: Read>(r: &mut R) -> Result<Scene, SceneError> {
        Self::read_q3d_body(r, true, false)
    }

    /// Read a Q3D4 body (Q3D3 layout plus all PBR/alpha/emissive/clearcoat/sheen/transmission `Material` fields).
    pub fn read_q3d4_body<R: Read>(r: &mut R) -> Result<Scene, SceneError> {
        Self::read_q3d_body(r, true, true)
    }

    fn read_q3d_body<R: Read>(
        r: &mut R,
        with_lods: bool,
        full_materials: bool,
    ) -> Result<Scene, SceneError> {
        let num_materials = check_len(read_u32_le(r)? as u64, MAX_SCENE_ITEMS, "material count")?;
        let mut materials = Vec::with_capacity(num_materials.min(MAX_INITIAL_CAPACITY));
        for _ in 0..num_materials {
            let name = read_string_le(r)?;
            let mut dbuf = [0u8; 12];
            r.read_exact(&mut dbuf)?;
            let diffuse = [
                read_f32_le_at(&dbuf, 0),
                read_f32_le_at(&dbuf, 4),
                read_f32_le_at(&dbuf, 8),
            ];
            let diffuse_texname = read_string_le(r)?;
            let mut mat = Material::new(name, diffuse, diffuse_texname);
            if full_materials {
                mat.normal_texname = read_string_le(r)?;
                mat.roughness_texname = read_string_le(r)?;
                mat.metallic_texname = read_string_le(r)?;
                mat.metallic_factor = read_f32_le(r)?;
                mat.roughness_factor = read_f32_le(r)?;
                mat.opacity = read_f32_le(r)?;
                mat.alpha_mode = match read_u8(r)? {
                    0 => AlphaMode::Opaque,
                    1 => AlphaMode::Mask(read_f32_le(r)?),
                    2 => AlphaMode::Blend,
                    other => {
                        return Err(SceneError::Format(format!(
                            "invalid AlphaMode tag {} in Q3D4 material",
                            other
                        )));
                    }
                };
                mat.uv_scale = [read_f32_le(r)?, read_f32_le(r)?];
                mat.uv_offset = [read_f32_le(r)?, read_f32_le(r)?];
                mat.height_texname = read_string_le(r)?;
                mat.parallax_enabled = read_bool(r)?;
                mat.double_sided = read_bool(r)?;
                mat.emissive_factor = [read_f32_le(r)?, read_f32_le(r)?, read_f32_le(r)?];
                mat.emissive_texname = read_string_le(r)?;
                mat.ao_texname = read_string_le(r)?;
                mat.unlit = read_bool(r)?;
                mat.clearcoat_factor = read_f32_le(r)?;
                mat.clearcoat_roughness = read_f32_le(r)?;
                mat.clearcoat_normal_texname = read_string_le(r)?;
                mat.sheen_color = [read_f32_le(r)?, read_f32_le(r)?, read_f32_le(r)?];
                mat.sheen_roughness = read_f32_le(r)?;
                mat.transmission_factor = read_f32_le(r)?;
                mat.ior = read_f32_le(r)?;
            }
            materials.push(mat);
        }

        let num_meshes = check_len(read_u32_le(r)? as u64, MAX_SCENE_ITEMS, "mesh count")?;
        let mut meshes = Vec::with_capacity(num_meshes.min(MAX_INITIAL_CAPACITY));
        for _ in 0..num_meshes {
            let name = read_string_le(r)?;
            let material_index = read_u32_le(r)? as usize;
            let mut fbuf = [0u8; 16 + 64];
            r.read_exact(&mut fbuf)?;
            let radius = read_f32_le_at(&fbuf, 0);
            let center = [
                read_f32_le_at(&fbuf, 4),
                read_f32_le_at(&fbuf, 8),
                read_f32_le_at(&fbuf, 12),
            ];
            let mut cols = [0.0f32; 16];
            for (i, c) in cols.iter_mut().enumerate() {
                *c = read_f32_le_at(&fbuf, 16 + i * 4);
            }
            let num_verts = check_len(read_u64_le(r)?, MAX_VERTICES, "vertex count")?;
            let vertices: Vec<Vertex8f32> = read_exact_pod_vec(r, num_verts, "vertices")?;

            let num_indices = check_len(read_u64_le(r)?, MAX_INDICES, "index count")?;
            let indices: Vec<u32> = read_exact_pod_vec(r, num_indices, "indices")?;
            let mut lods = Vec::new();
            if with_lods {
                let num_lods = check_len(read_u32_le(r)? as u64, MAX_SCENE_ITEMS, "lod count")?;
                lods.reserve(num_lods.min(MAX_INITIAL_CAPACITY));
                for _ in 0..num_lods {
                    let n = check_len(read_u64_le(r)?, MAX_INDICES, "lod index count")?;
                    let lod_indices: Vec<u32> = read_exact_pod_vec(r, n, "lod indices")?;
                    let ratio = read_f32_le(r)?;
                    lods.push(crate::lod::MeshLod {
                        indices: lod_indices,
                        ratio,
                    });
                }
            }

            meshes.push(Mesh {
                name,
                vertices,
                indices,
                lods,
                material_index,
                radius,
                center,
                matrix: RefCell::new(Mat4::from_cols_array(&cols)),
            });
        }

        let num_images = check_len(read_u32_le(r)? as u64, MAX_SCENE_ITEMS, "image count")?;
        let mut images = Vec::with_capacity(num_images.min(MAX_INITIAL_CAPACITY));
        for _ in 0..num_images {
            let name = read_string_le(r)?;
            let len = check_len(read_u64_le(r)?, MAX_BLOB_BYTES, "image byte length")?;
            let image = read_exact_vec_bytes(r, len)?;
            images.push(ImageBlob { name, image });
        }

        Ok(Scene {
            materials,
            meshes,
            images,
        })
    }

    /// Decode a binary scene from an in-memory buffer (magic-dispatched).
    pub fn from_binary_bytes(bytes: &[u8]) -> Result<Scene, SceneError> {
        let mut reader = Cursor::new(bytes);
        let mut magic = [0u8; 4];
        if reader.read_exact(&mut magic).is_ok() {
            if &magic == Q3D4_MAGIC {
                return Self::read_q3d4_body(&mut reader);
            }
            if &magic == Q3D3_MAGIC {
                return Self::read_q3d3_body(&mut reader);
            }
            if &magic == Q3D2_MAGIC {
                return Self::read_q3d2_body(&mut reader);
            }
        }
        reader.seek(SeekFrom::Start(0))?;
        Self::decode_from_reader(&mut reader)
    }

    pub fn from_binary_file(filename: String) -> Result<Scene, SceneError> {
        let file = File::open(filename)?;
        let mut reader = BufReader::new(file);
        let mut magic = [0u8; 4];
        if reader.read_exact(&mut magic).is_ok() {
            if &magic == Q3D4_MAGIC {
                return Self::read_q3d4_body(&mut reader);
            }
            if &magic == Q3D3_MAGIC {
                return Self::read_q3d3_body(&mut reader);
            }
            if &magic == Q3D2_MAGIC {
                return Self::read_q3d2_body(&mut reader);
            }
        }
        reader.seek(SeekFrom::Start(0))?;
        Self::decode_from_reader(&mut reader)
    }

    pub fn to_binary_file(&self, filename: String) -> Result<(), SceneError> {
        let file = File::create(filename)?;
        let mut writer = BufWriter::new(file);
        self.encode_to_writer(&mut writer)
    }

    fn decode_compressed_reader_with_limit<R: Read>(
        reader: R,
        max_bytes: u64,
    ) -> Result<Scene, SceneError> {
        let mut limited = ZlibDecoder::new(reader).take(max_bytes.saturating_add(1));
        let scene = match Self::decode_from_reader(&mut limited) {
            Ok(scene) => scene,
            Err(err) => {
                if limited.limit() == 0 {
                    return Err(SceneError::Format(format!(
                        "compressed scene exceeds maximum decompressed size of {} bytes",
                        max_bytes
                    )));
                }
                return Err(err);
            }
        };
        if limited.limit() == 0 {
            return Err(SceneError::Format(format!(
                "compressed scene exceeds maximum decompressed size of {} bytes",
                max_bytes
            )));
        }
        // Reject trailing uncompressed data beyond the decoded scene or limit.
        let mut trailing = [0u8; 1];
        if limited.read(&mut trailing)? > 0 {
            return Err(SceneError::Format(
                "compressed scene contains unexpected trailing data".to_string(),
            ));
        }
        Ok(scene)
    }

    pub fn from_compressed_binary_file(filename: String) -> Result<Scene, SceneError> {
        let file = File::open(filename)?;
        let reader = BufReader::new(file);
        Self::decode_compressed_reader_with_limit(reader, MAX_DECOMPRESSED_BYTES)
    }

    pub fn to_compressed_binary_file(&self, filename: String) -> Result<(), SceneError> {
        let file = File::create(filename)?;
        let writer = BufWriter::new(file);
        let mut encoder = ZlibEncoder::new(writer, Compression::best());
        self.encode_to_writer(&mut encoder)?;
        let mut writer = encoder.finish()?;
        writer.flush()?;
        Ok(())
    }

    /// Load a Wavefront `.obj` file, automatically reading/writing a fast `Q3D4` binary cache
    /// under `cache/` when the `.obj` and referenced `.mtl` modification times
    /// indicate the cache is fresh.
    ///
    /// Missing or unreadable `.mtl` metadata is treated as stale.
    /// The cache check does not track referenced image texture changes.
    /// Cache read/write failures are best-effort: a stale/unreadable cache
    /// triggers an OBJ reparse, and inability to write the cache does not fail
    /// the scene load.
    pub fn from_obj_file(filename: impl AsRef<Path>) -> Result<Scene, SceneError> {
        let requested = filename.as_ref();
        let resolved = resolve_model_path(requested).unwrap_or_else(|| requested.to_path_buf());
        let cache_path = obj_cache_path(&resolved);

        let cache_fresh = if let (Ok(obj_meta), Ok(cache_meta)) =
            (fs::metadata(&resolved), fs::metadata(&cache_path))
        {
            match (obj_meta.modified(), cache_meta.modified()) {
                (Ok(obj_t), Ok(cache_t)) => {
                    let mtls_fresh =
                        collect_referenced_mtl_paths(&resolved)
                            .into_iter()
                            .all(|mtl| {
                                fs::metadata(&mtl)
                                    .and_then(|m| m.modified())
                                    .map(|mtl_t| cache_t >= mtl_t)
                                    .unwrap_or(false)
                            });
                    cache_t >= obj_t && mtls_fresh
                }
                _ => false,
            }
        } else {
            false
        };

        if cache_fresh {
            if let Ok(scene) = Self::from_binary_file(cache_path.to_string_lossy().into_owned()) {
                return Ok(scene);
            }
        }

        let mut scene = load_obj_scene(&resolved)?;
        for mesh in &mut scene.meshes {
            mesh.lods = crate::lod::generate_default_lods(mesh);
        }
        if let Some(parent) = cache_path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let tmp_name = format!(
            "{}.tmp.{}",
            cache_path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("scene.q3d"),
            std::process::id()
        );
        let tmp_path = cache_path.with_file_name(tmp_name);
        if let Ok(f) = File::create(&tmp_path) {
            let mut writer = BufWriter::new(f);
            let write_ok = scene.write_q3d2(&mut writer).is_ok() && writer.flush().is_ok();
            drop(writer);
            if write_ok {
                if fs::rename(&tmp_path, &cache_path).is_err() {
                    let _ = fs::remove_file(&tmp_path);
                }
            } else {
                let _ = fs::remove_file(&tmp_path);
            }
        }
        Ok(scene)
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use glam::Vec3;

    use super::*;
    use crate::common::test_serde::{from_value, to_value};

    struct TempFileGuard(PathBuf);

    impl Drop for TempFileGuard {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }

    fn temp_test_path(suffix: &str) -> TempFileGuard {
        let path = std::env::temp_dir().join(format!(
            "quick3d_scene_test_{}_{}",
            std::process::id(),
            suffix
        ));
        TempFileGuard(path)
    }

    fn sample_indexed_scene() -> Scene {
        Scene {
            materials: vec![Material::new("checker", [0.9, 0.75, 0.5], "checker.png")],
            meshes: vec![Mesh {
                name: "triangle".to_string(),
                vertices: vec![
                    Vertex8f32::from_f64(0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0),
                    Vertex8f32::from_f64(1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0),
                    Vertex8f32::from_f64(0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0),
                ],
                indices: vec![0, 1, 2],
                lods: Vec::new(),
                material_index: 0,
                radius: 1.0,
                center: [0.5, 0.5, 0.0],
                matrix: RefCell::new(Mat4::from_translation(Vec3::new(2.0, -3.0, 4.0))),
            }],
            images: vec![ImageBlob {
                name: "checker.png".to_string(),
                image: vec![0x89, 0x50, 0x4E, 0x47, 0x01, 0x02, 0x03],
            }],
        }
    }

    #[test]
    fn test_scene_serde_roundtrip() {
        let indexed = sample_indexed_scene();
        let decoded: Scene = from_value(to_value(&indexed).unwrap()).unwrap();
        assert_eq!(indexed, decoded);

        let legacy_scene = Scene::from_compressed_binary_file("test.bin.gz".to_string())
            .expect("failed to load test.bin.gz");
        let decoded_legacy: Scene = from_value(to_value(&legacy_scene).unwrap()).unwrap();
        assert_eq!(legacy_scene, decoded_legacy);
    }

    #[test]
    fn test_scene_legacy_bincode_byte_exact_with_test_bin_gz() {
        let compressed = fs::read("test.bin.gz").expect("failed to read test.bin.gz");
        let mut raw_bytes = Vec::new();
        ZlibDecoder::new(Cursor::new(&compressed))
            .read_to_end(&mut raw_bytes)
            .expect("failed to decompress test.bin.gz");

        let decoded = Scene::decode_from_reader(&mut Cursor::new(&raw_bytes))
            .expect("failed to decode test.bin.gz payload");
        let mut reencoded = Vec::new();
        decoded
            .encode_to_writer(&mut reencoded)
            .expect("failed to re-encode test.bin.gz payload");
        assert_eq!(raw_bytes, reencoded);
    }

    #[test]
    fn test_scene_q3d2_and_file_roundtrip() {
        let indexed = sample_indexed_scene();
        let mut q3d2_buf = Vec::new();
        indexed
            .write_q3d2(&mut q3d2_buf)
            .expect("write_q3d2 failed");
        assert!(q3d2_buf.starts_with(Q3D4_MAGIC));

        let decoded_q3d2 = Scene::read_q3d4_body(&mut Cursor::new(&q3d2_buf[Q3D4_MAGIC.len()..]))
            .expect("read_q3d4_body failed");
        assert_eq!(indexed, decoded_q3d2);

        let q3d2_file = temp_test_path("q3d2.bin");
        fs::write(&q3d2_file.0, &q3d2_buf).expect("failed to write temp q3d2 file");
        let from_q3d2_file = Scene::from_binary_file(q3d2_file.0.to_string_lossy().into_owned())
            .expect("from_binary_file failed on q3d2");
        assert_eq!(indexed, from_q3d2_file);

        let legacy_scene = Scene::from_compressed_binary_file("test.bin.gz".to_string())
            .expect("failed to load test.bin.gz");
        let bin_file = temp_test_path("legacy.bin");
        let gz_file = temp_test_path("legacy.bin.gz");
        legacy_scene
            .to_binary_file(bin_file.0.to_string_lossy().into_owned())
            .expect("to_binary_file failed");
        legacy_scene
            .to_compressed_binary_file(gz_file.0.to_string_lossy().into_owned())
            .expect("to_compressed_binary_file failed");

        let decoded_bin = Scene::from_binary_file(bin_file.0.to_string_lossy().into_owned())
            .expect("from_binary_file failed");
        let decoded_gz =
            Scene::from_compressed_binary_file(gz_file.0.to_string_lossy().into_owned())
                .expect("from_compressed_binary_file failed");
        assert_eq!(legacy_scene, decoded_bin);
        assert_eq!(legacy_scene, decoded_gz);
    }

    #[test]
    fn test_scene_error_display_and_bounds_check() {
        let fmt_err = SceneError::Format("bad header".to_string());
        assert!(fmt_err.to_string().contains("bad header"));
        assert!(std::error::Error::source(&fmt_err).is_none());

        let io_err = SceneError::from(io::Error::new(io::ErrorKind::NotFound, "missing"));
        assert!(io_err.to_string().contains("missing"));
        assert!(std::error::Error::source(&io_err).is_some());

        let oversized_q3d2 = u32::MAX.to_le_bytes();
        assert!(matches!(
            Scene::read_q3d2_body(&mut Cursor::new(&oversized_q3d2)),
            Err(SceneError::Format(_))
        ));
    }

    #[test]
    fn test_q3d3_lod_roundtrip_and_q3d2_dispatch() {
        let mut scene = Scene {
            materials: Vec::new(),
            meshes: Vec::new(),
            images: Vec::new(),
        };
        let verts: Vec<crate::common::Vertex8f32> = (0..24)
            .map(|i| crate::common::Vertex8f32 {
                position: [i as f32, 0.0, (i % 3) as f32],
                normal: [0.0, 1.0, 0.0],
                texcoord: [0.0, 0.0],
            })
            .collect();
        let indices: Vec<u32> = (0..72u32).map(|i| i % 24).collect();
        scene.meshes.push(Mesh {
            name: "lodded".to_string(),
            vertices: verts,
            indices,
            lods: vec![
                crate::lod::MeshLod {
                    indices: vec![0, 1, 2, 3, 4, 5],
                    ratio: 0.5,
                },
                crate::lod::MeshLod {
                    indices: vec![6, 7, 8],
                    ratio: 0.25,
                },
            ],
            material_index: 0,
            radius: 1.0,
            center: [0.0; 3],
            matrix: RefCell::new(Mat4::IDENTITY),
        });
        let mut buf = Vec::new();
        scene.write_q3d2(&mut buf).expect("write");
        assert!(buf.starts_with(Q3D4_MAGIC));
        let decoded = Scene::from_binary_bytes(&buf).expect("read");
        assert_eq!(decoded.meshes[0].lods.len(), 2);
        assert_eq!(decoded.meshes[0].lods[0].indices, vec![0, 1, 2, 3, 4, 5]);
        assert!((decoded.meshes[0].lods[1].ratio - 0.25).abs() < 1e-6);
        // A truncated Q3D4 stream must fail rather than panic.
        let mut truncated = buf.clone();
        truncated.truncate(truncated.len() - 1);
        assert!(Scene::from_binary_bytes(&truncated).is_err());
        // Q3D2 and Q3D3 dispatch stay wired: empty legacy scenes decode.
        let mut legacy = Q3D2_MAGIC.to_vec();
        legacy.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        assert!(Scene::from_binary_bytes(&legacy).is_ok());
        let mut legacy3 = Q3D3_MAGIC.to_vec();
        legacy3.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        assert!(Scene::from_binary_bytes(&legacy3).is_ok());
    }

    #[test]
    fn test_q3d4_full_material_roundtrip() {
        let mut mat = Material::new("pbr_glass", [0.8, 0.9, 1.0], "albedo.png");
        mat.normal_texname = "normal.png".to_string();
        mat.roughness_texname = "roughness.png".to_string();
        mat.metallic_texname = "metallic.png".to_string();
        mat.metallic_factor = 0.75;
        mat.roughness_factor = 0.22;
        mat.opacity = 0.45;
        mat.alpha_mode = AlphaMode::Mask(0.33);
        mat.uv_scale = [2.5, 3.0];
        mat.uv_offset = [-0.25, 0.5];
        mat.height_texname = "height.png".to_string();
        mat.parallax_enabled = true;
        mat.double_sided = true;
        mat.emissive_factor = [1.5, 0.5, 0.1];
        mat.emissive_texname = "emissive.png".to_string();
        mat.ao_texname = "ao.png".to_string();
        mat.unlit = true;
        mat.clearcoat_factor = 0.9;
        mat.clearcoat_roughness = 0.12;
        mat.clearcoat_normal_texname = "cc_normal.png".to_string();
        mat.sheen_color = [0.6, 0.4, 0.8];
        mat.sheen_roughness = 0.55;
        mat.transmission_factor = 0.85;
        mat.ior = 1.52;

        let scene = Scene {
            materials: vec![mat.clone()],
            meshes: Vec::new(),
            images: Vec::new(),
        };
        let mut buf = Vec::new();
        scene.write_q3d2(&mut buf).expect("write Q3D4");
        assert!(buf.starts_with(Q3D4_MAGIC));
        let decoded = Scene::from_binary_bytes(&buf).expect("read Q3D4");
        assert_eq!(decoded.materials, vec![mat]);
    }

    #[test]
    fn test_obj_cache_path_isolation_and_mtl_discovery() {
        assert_eq!(
            obj_cache_path(Path::new("models/scene.obj")),
            PathBuf::from("cache").join("scene.obj.q3d2.bin")
        );
        let a = obj_cache_path(Path::new("dir_a/cube.obj"));
        let b = obj_cache_path(Path::new("dir_b/cube.obj"));
        assert_ne!(a, b);
        let scene_a = obj_cache_path(Path::new("dir_a/models/scene.obj"));
        let scene_b = obj_cache_path(Path::new("dir_b/models/scene.obj"));
        assert_ne!(scene_a, scene_b);
        assert_ne!(scene_a, PathBuf::from("cache").join("scene.obj.q3d2.bin"));

        let guard = temp_test_path("mtl_probe.obj");
        fs::write(&guard.0, "mtllib custom.mtl\nv 0 0 0\n").unwrap();
        let mtls = collect_referenced_mtl_paths(&guard.0);
        assert_eq!(mtls.len(), 1);
        assert!(mtls[0].ends_with("custom.mtl"));
    }

    #[test]
    fn test_compressed_scene_decompression_limit_and_trailing_data() {
        let mut scene = sample_indexed_scene();
        // Legacy compressed binary format omits mesh indices.
        scene.meshes[0].indices.clear();
        let mut raw = Vec::new();
        scene.encode_to_writer(&mut raw).expect("encode scene");

        let mut enc = ZlibEncoder::new(Vec::new(), Compression::fast());
        enc.write_all(&raw).expect("compress scene");
        let gz = enc.finish().expect("finish zlib");

        // Exact limit succeeds.
        let decoded = Scene::decode_compressed_reader_with_limit(Cursor::new(&gz), raw.len() as u64)
            .expect("exact limit should succeed");
        assert_eq!(decoded, scene);

        // One byte under limit fails with SceneError::Format (not silent truncation).
        let under = Scene::decode_compressed_reader_with_limit(
            Cursor::new(&gz),
            (raw.len() - 1) as u64,
        );
        assert!(matches!(under, Err(SceneError::Format(ref m)) if m.contains("maximum decompressed size")));

        // Trailing uncompressed data after the scene is rejected.
        let mut raw_trailing = raw.clone();
        raw_trailing.extend_from_slice(&[1, 2, 3, 4]);
        let mut enc_t = ZlibEncoder::new(Vec::new(), Compression::fast());
        enc_t.write_all(&raw_trailing).expect("compress trailing");
        let gz_t = enc_t.finish().expect("finish trailing zlib");
        let trailing_err =
            Scene::decode_compressed_reader_with_limit(Cursor::new(&gz_t), MAX_DECOMPRESSED_BYTES);
        assert!(matches!(trailing_err, Err(SceneError::Format(ref m)) if m.contains("trailing")));

        // Oversized header count in Q3D2 fails cleanly without pre-allocating MAX_SCENE_ITEMS.
        let mut bogus_q3d = Vec::new();
        bogus_q3d.extend_from_slice(&1_000_000u32.to_le_bytes()); // materials cap boundary, immediate EOF
        assert!(Scene::read_q3d2_body(&mut Cursor::new(&bogus_q3d)).is_err());
    }
}
