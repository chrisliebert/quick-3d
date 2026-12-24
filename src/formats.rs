// Copyright (C) 2016-2026 Chris Liebert
//! Optional pure-Rust model-format parsers, limited scene importers, and
//! texture-container inspection.
//!
//! Each loader is gated behind an opt-in Cargo feature flag so default builds
//! stay lean and free of unused dependencies. All enabled crates use permissive
//! licenses compatible with `deny.toml` (`MIT`, `Apache-2.0`, `0BSD`).
//! Most model-format APIs inspect metadata only. STL and 3MF create a
//! [`crate::scene::Scene`]; see the API descriptions below and the asset-format
//! support matrix for the precise coverage and known gaps.
//!
//! | Feature Flag | Crate | License | Format(s) |
//! | :--- | :--- | :--- | :--- |
//! | `format-gltf` | `gltf` | `MIT OR Apache-2.0` | glTF 2.0 (`.gltf`, `.glb`) |
//! | `format-fbx` | `fbxcel` | `MIT OR Apache-2.0` | Binary FBX 7.4+ (`.fbx`) |
//! | `format-dae` | `dae-parser` | `MIT OR Apache-2.0` | COLLADA 1.4.1 (`.dae`) |
//! | `format-usd` | `openusd` | `MIT` | USDA text (`.usda`) |
//! | `format-stl` | `stl_io` | `MIT` | STL ASCII/binary (`.stl`) |
//! | `format-ply` | `ply-rs-bw` | `MIT` | PLY ASCII/binary (`.ply`) |
//! | `format-blend` | `blend` | `MIT` | Blender (`.blend`, uncompressed) |
//! | `format-3mf` | `threemf` | `0BSD` | 3MF (`.3mf`) |
//! | `format-ktx2` | `ktx2` | `Apache-2.0` | KTX2 GPU textures (`.ktx2`) |
//! | `image-webp` | `image/webp` | `MIT OR Apache-2.0` | WebP (`.webp`) |
//! | `image-hdr` | `image/hdr` | `MIT OR Apache-2.0` | Radiance HDR (`.hdr`) |
//! | `image-tiff` | `image/tiff` | `MIT OR Apache-2.0` | TIFF (`.tiff`, `.tif`) |
//! | `image-exr` | `image/exr` | `MIT OR Apache-2.0` | OpenEXR (`.exr`) |
//! | `image-dds` | `image/dds` | `MIT OR Apache-2.0` | DirectDraw Surface (`.dds`) |
//! | `image-qoi` | `image/qoi` | `MIT OR Apache-2.0` | QOI (`.qoi`) |

#[cfg(any(
    feature = "format-gltf",
    feature = "format-fbx",
    feature = "format-dae",
    feature = "format-usd",
    feature = "format-stl",
    feature = "format-ply",
    feature = "format-blend",
    feature = "format-3mf",
    feature = "format-ktx2",
))]
use std::path::Path;

/// Return optional format names compiled into this build.
///
/// This lists the optional features declared in this module, not built-in OBJ
/// or raster decoders, and does not include the optional SQLite loader.
pub fn enabled_formats() -> Vec<&'static str> {
    #[allow(unused_mut)]
    let mut out = Vec::new();
    #[cfg(feature = "format-gltf")]
    out.push("gltf");
    #[cfg(feature = "format-fbx")]
    out.push("fbx");
    #[cfg(feature = "format-dae")]
    out.push("dae");
    #[cfg(feature = "format-usd")]
    out.push("usd");
    #[cfg(feature = "format-stl")]
    out.push("stl");
    #[cfg(feature = "format-ply")]
    out.push("ply");
    #[cfg(feature = "format-blend")]
    out.push("blend");
    #[cfg(feature = "format-3mf")]
    out.push("3mf");
    #[cfg(feature = "format-ktx2")]
    out.push("ktx2");
    #[cfg(feature = "image-webp")]
    out.push("webp");
    #[cfg(feature = "image-hdr")]
    out.push("hdr");
    #[cfg(feature = "image-tiff")]
    out.push("tiff");
    #[cfg(feature = "image-exr")]
    out.push("exr");
    #[cfg(feature = "image-dds")]
    out.push("dds");
    #[cfg(feature = "image-qoi")]
    out.push("qoi");
    out
}

/// Summary metadata extracted from a glTF 2.0 (`.gltf` / `.glb`) asset.
///
/// These are document-level counts only. Parsing does not resolve external
/// resources or create a renderable [`crate::scene::Scene`].
#[cfg(feature = "format-gltf")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GltfSummary {
    pub scenes: usize,
    pub nodes: usize,
    pub meshes: usize,
    pub materials: usize,
    pub images: usize,
    pub buffers: usize,
}

#[cfg(feature = "format-gltf")]
impl GltfSummary {
    fn from_doc(doc: &gltf::Gltf) -> Self {
        Self {
            scenes: doc.scenes().count(),
            nodes: doc.nodes().count(),
            meshes: doc.meshes().count(),
            materials: doc.materials().count(),
            images: doc.images().count(),
            buffers: doc.buffers().count(),
        }
    }
}

/// Parse glTF 2.0 JSON or GLB bytes into a [`GltfSummary`].
///
/// This reports the document structure; it does not import geometry, buffers,
/// or images into Quick3D.
#[cfg(feature = "format-gltf")]
pub fn inspect_gltf_slice(bytes: &[u8]) -> Result<GltfSummary, String> {
    let doc = gltf::Gltf::from_slice(bytes).map_err(|e| format!("glTF parse error: {}", e))?;
    Ok(GltfSummary::from_doc(&doc))
}

/// Open a `.gltf` or `.glb` file from disk and inspect its structure.
///
/// This does not create a Quick3D scene or decode image payloads.
#[cfg(feature = "format-gltf")]
pub fn inspect_gltf_file(path: impl AsRef<Path>) -> Result<GltfSummary, String> {
    let doc = gltf::Gltf::open(path.as_ref()).map_err(|e| format!("glTF open error: {}", e))?;
    Ok(GltfSummary::from_doc(&doc))
}

/// Summary metadata extracted from a binary FBX 7.4+ asset.
#[cfg(feature = "format-fbx")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FbxSummary {
    pub major: u32,
    pub minor: u32,
    pub top_level_nodes: usize,
    pub total_nodes: usize,
}

/// Parse supported binary FBX 7.4 bytes via `fbxcel`'s pull parser.
///
/// Returns version and node counts only; no FBX objects are converted to a
/// Quick3D scene. Unsupported parser variants return an error.
#[cfg(feature = "format-fbx")]
pub fn inspect_fbx_slice(bytes: &[u8]) -> Result<FbxSummary, String> {
    use fbxcel::pull_parser::any::AnyParser;
    use fbxcel::pull_parser::v7400::Event;
    use std::io::Cursor;

    let parser = AnyParser::from_seekable_reader(Cursor::new(bytes))
        .map_err(|e| format!("FBX parse error: {}", e))?;
    match parser {
        AnyParser::V7400(mut p) => {
            let (major, minor) = p.fbx_version().major_minor();
            let mut depth: usize = 0;
            let mut top_level_nodes: usize = 0;
            let mut total_nodes: usize = 0;
            loop {
                match p.next_event() {
                    Ok(Event::StartNode(_)) => {
                        if depth == 0 {
                            top_level_nodes += 1;
                        }
                        depth += 1;
                        total_nodes += 1;
                    }
                    Ok(Event::EndNode) => {
                        depth = depth.saturating_sub(1);
                    }
                    Ok(Event::EndFbx(_)) => break,
                    Err(e) => return Err(format!("FBX event error: {}", e)),
                }
            }
            Ok(FbxSummary {
                major,
                minor,
                top_level_nodes,
                total_nodes,
            })
        }
        other => Err(format!(
            "Unsupported FBX version: {:?}",
            other.fbx_version()
        )),
    }
}

/// Read a binary `.fbx` file from disk and summarize its node counts.
///
/// This is an inspection API, not a scene importer.
#[cfg(feature = "format-fbx")]
pub fn inspect_fbx_file(path: impl AsRef<Path>) -> Result<FbxSummary, String> {
    let bytes = std::fs::read(path.as_ref()).map_err(|e| format!("FBX read error: {}", e))?;
    inspect_fbx_slice(&bytes)
}

/// Summary metadata extracted from a COLLADA 1.4.1 (`.dae`) document.
#[cfg(feature = "format-dae")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DaeSummary {
    pub geometries: usize,
    pub materials: usize,
    pub visual_scenes: usize,
}

#[cfg(feature = "format-dae")]
impl DaeSummary {
    fn from_doc(doc: &dae_parser::Document) -> Self {
        let mut geometries = 0usize;
        let mut materials = 0usize;
        let mut visual_scenes = 0usize;
        for lib in &doc.library {
            match lib {
                dae_parser::LibraryElement::Geometries(g) => geometries += g.items.len(),
                dae_parser::LibraryElement::Materials(m) => materials += m.items.len(),
                dae_parser::LibraryElement::VisualScenes(v) => visual_scenes += v.items.len(),
                _ => {}
            }
        }
        Self {
            geometries,
            materials,
            visual_scenes,
        }
    }
}

/// Parse COLLADA XML text into a [`DaeSummary`].
///
/// This counts selected libraries but does not resolve external files or
/// convert geometry/materials into a Quick3D scene.
#[cfg(feature = "format-dae")]
pub fn inspect_dae_str(xml: &str) -> Result<DaeSummary, String> {
    use std::str::FromStr;
    let doc =
        dae_parser::Document::from_str(xml).map_err(|e| format!("COLLADA parse error: {:?}", e))?;
    Ok(DaeSummary::from_doc(&doc))
}

/// Load a `.dae` file from disk and summarize its libraries.
///
/// This is an inspection API, not a scene importer.
#[cfg(feature = "format-dae")]
pub fn inspect_dae_file(path: impl AsRef<Path>) -> Result<DaeSummary, String> {
    let doc = dae_parser::Document::from_file(path.as_ref())
        .map_err(|e| format!("COLLADA open error: {:?}", e))?;
    Ok(DaeSummary::from_doc(&doc))
}

/// Summary metadata extracted from a USD text layer (`.usda`).
#[cfg(feature = "format-usd")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UsdSummary {
    pub has_root_prim: bool,
    pub default_prim: Option<String>,
}

/// Parse a USDA text layer using pure-Rust `openusd`.
///
/// Only root/default-prim metadata is returned; this does not compose layers or
/// import prims into a Quick3D scene.
#[cfg(feature = "format-usd")]
pub fn inspect_usda_str(text: &str) -> Result<UsdSummary, String> {
    use openusd::sdf::{self, AbstractData};
    let data = openusd::usda::parse(text).map_err(|e| format!("USDA parse error: {}", e))?;
    let pseudo_root = sdf::path("/").map_err(|e| format!("USDA root path error: {}", e))?;
    let has_root_prim = data.spec_type(&pseudo_root).is_some();
    let default_prim = data
        .get_field(&pseudo_root, "defaultPrim")
        .ok()
        .and_then(|v| match v.into_owned() {
            sdf::Value::Token(t) => Some(t.to_string()),
            sdf::Value::String(s) => Some(s),
            _ => None,
        });
    Ok(UsdSummary {
        has_root_prim,
        default_prim,
    })
}

/// Read a `.usda` file from disk using pure-Rust `openusd`.
///
/// Binary USD, USDZ packages, external references, and scene conversion are
/// not handled by this helper.
#[cfg(feature = "format-usd")]
pub fn inspect_usda_file(path: impl AsRef<Path>) -> Result<UsdSummary, String> {
    let text =
        std::fs::read_to_string(path.as_ref()).map_err(|e| format!("USDA read error: {}", e))?;
    inspect_usda_str(&text)
}

/// Load an ASCII or binary STL stream into a [`crate::scene::Scene`].
///
/// Each triangle corner becomes a separate vertex, the file's facet normal is
/// copied to all three corners, UVs are zero, and a single default material is
/// assigned. STL color/material extensions are not imported.
#[cfg(feature = "format-stl")]
pub fn load_stl_scene<R: std::io::Read + std::io::Seek>(
    reader: &mut R,
    name: impl Into<String>,
) -> Result<crate::scene::Scene, String> {
    use std::cell::RefCell;
    let indexed = stl_io::read_stl(reader).map_err(|e| format!("STL parse error: {}", e))?;
    if indexed.faces.is_empty() {
        return Err("STL contains no triangles".to_string());
    }

    let mut vertices = Vec::with_capacity(indexed.faces.len() * 3);
    let mut indices = Vec::with_capacity(indexed.faces.len() * 3);
    for face in &indexed.faces {
        let n = face.normal.0;
        for &vi in &face.vertices {
            let p = indexed.vertices[vi].0;
            indices.push(vertices.len() as u32);
            vertices.push(crate::common::Vertex8f32 {
                position: p,
                normal: n,
                texcoord: [0.0, 0.0],
            });
        }
    }

    let bounds = crate::common::calculate_bounding_sphere(&vertices);
    let material = crate::common::Material::new("stl_default", [0.8, 0.8, 0.8], "");
    let mesh = crate::common::Mesh {
        name: name.into(),
        vertices,
        indices,
        material_index: 0,
        radius: bounds.radius,
        center: bounds.center.to_array(),
        matrix: RefCell::new(glam::Mat4::IDENTITY),
    };
    Ok(crate::scene::Scene {
        materials: vec![material],
        meshes: vec![mesh],
        images: Vec::new(),
    })
}

/// Load an ASCII or binary `.stl` file from disk into a [`crate::scene::Scene`].
///
/// The mesh name is taken from the file stem. See [`load_stl_scene`] for the
/// imported fields and omitted STL data.
#[cfg(feature = "format-stl")]
pub fn load_stl_file(path: impl AsRef<Path>) -> Result<crate::scene::Scene, String> {
    let p = path.as_ref();
    let mut file = std::fs::File::open(p).map_err(|e| format!("STL open error: {}", e))?;
    let name = p
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("stl_mesh")
        .to_string();
    load_stl_scene(&mut file, name)
}

/// Summary metadata extracted from a PLY file.
#[cfg(feature = "format-ply")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlySummary {
    pub vertices: usize,
    pub faces: usize,
    pub encoding: String,
}

/// Parse an ASCII or binary PLY byte slice via `ply-rs-bw`.
///
/// Returns counts and encoding only. PLY payload properties and topology are
/// not converted into a Quick3D scene.
#[cfg(feature = "format-ply")]
pub fn inspect_ply_slice(bytes: &[u8]) -> Result<PlySummary, String> {
    use ply_rs_bw::parser::Parser;
    use ply_rs_bw::ply::DefaultElement;
    use std::io::Cursor;

    let parser = Parser::<DefaultElement>::new();
    let ply = parser
        .read_ply(&mut Cursor::new(bytes))
        .map_err(|e| format!("PLY parse error: {}", e))?;
    let vertices = ply.payload.get("vertex").map(|v| v.len()).unwrap_or(0);
    let faces = ply.payload.get("face").map(|f| f.len()).unwrap_or(0);
    Ok(PlySummary {
        vertices,
        faces,
        encoding: format!("{:?}", ply.header.encoding),
    })
}

/// Load a `.ply` file from disk and summarize its element counts.
///
/// This is an inspection API, not a scene importer.
#[cfg(feature = "format-ply")]
pub fn inspect_ply_file(path: impl AsRef<Path>) -> Result<PlySummary, String> {
    let bytes = std::fs::read(path.as_ref()).map_err(|e| format!("PLY read error: {}", e))?;
    inspect_ply_slice(&bytes)
}

/// Summary metadata extracted from an uncompressed Blender `.blend` file.
#[cfg(feature = "format-blend")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlendSummary {
    pub objects: usize,
    pub meshes: usize,
    pub materials: usize,
}

/// Inspect a `.blend` file from disk via `blend`.
///
/// Counts OB/ME/MA datablocks in the file; it does not convert the active
/// Blender scene, geometry, materials, textures, or animation.
#[cfg(feature = "format-blend")]
pub fn inspect_blend_file(path: impl AsRef<Path>) -> Result<BlendSummary, String> {
    let p = path.as_ref();
    if !p.is_file() {
        return Err(format!("Blend file not found: {}", p.display()));
    }
    let b = blend::Blend::from_path(p).map_err(|e| format!("Blend parse error: {:?}", e))?;
    Ok(BlendSummary {
        objects: b.instances_with_code(*b"OB").count(),
        meshes: b.instances_with_code(*b"ME").count(),
        materials: b.instances_with_code(*b"MA").count(),
    })
}

/// Load a 3MF (`.3mf`) reader into a [`crate::scene::Scene`].
///
/// Mesh resources and triangles are imported with generated flat-per-triangle
/// normals and a single default material. Build/component transforms, units,
/// colors, texture/material resources, and other metadata are not applied.
#[cfg(feature = "format-3mf")]
pub fn load_3mf_scene<R: std::io::Read + std::io::Seek>(
    reader: R,
) -> Result<crate::scene::Scene, String> {
    use std::cell::RefCell;

    let models = threemf::read(reader).map_err(|e| format!("3MF parse error: {:?}", e))?;
    let mut meshes = Vec::new();
    for (mi, model) in models.into_iter().enumerate() {
        for obj in model.resources.object {
            let Some(m) = obj.mesh else { continue };
            let verts_src = &m.vertices.vertex;
            let mut vertices = Vec::with_capacity(m.triangles.triangle.len() * 3);
            let mut indices = Vec::with_capacity(m.triangles.triangle.len() * 3);
            for tri in &m.triangles.triangle {
                let (Some(v0), Some(v1), Some(v2)) = (
                    verts_src.get(tri.v1),
                    verts_src.get(tri.v2),
                    verts_src.get(tri.v3),
                ) else {
                    return Err("3MF triangle vertex index out of bounds".to_string());
                };
                let p0 = glam::Vec3::new(v0.x as f32, v0.y as f32, v0.z as f32);
                let p1 = glam::Vec3::new(v1.x as f32, v1.y as f32, v1.z as f32);
                let p2 = glam::Vec3::new(v2.x as f32, v2.y as f32, v2.z as f32);
                let normal = (p1 - p0).cross(p2 - p0).normalize_or_zero().to_array();
                for p in [p0, p1, p2] {
                    indices.push(vertices.len() as u32);
                    vertices.push(crate::common::Vertex8f32 {
                        position: p.to_array(),
                        normal,
                        texcoord: [0.0, 0.0],
                    });
                }
            }
            if vertices.is_empty() {
                continue;
            }
            let bounds = crate::common::calculate_bounding_sphere(&vertices);
            let name = obj
                .name
                .unwrap_or_else(|| format!("3mf_model{}_obj{}", mi, obj.id));
            meshes.push(crate::common::Mesh {
                name,
                vertices,
                indices,
                material_index: 0,
                radius: bounds.radius,
                center: bounds.center.to_array(),
                matrix: RefCell::new(glam::Mat4::IDENTITY),
            });
        }
    }
    if meshes.is_empty() {
        return Err("3MF archive contains no mesh geometry".to_string());
    }
    Ok(crate::scene::Scene {
        materials: vec![crate::common::Material::new(
            "3mf_default",
            [0.8, 0.8, 0.8],
            "",
        )],
        meshes,
        images: Vec::new(),
    })
}

/// Load a `.3mf` file from disk into a [`crate::scene::Scene`].
///
/// See [`load_3mf_scene`] for the subset of 3MF data imported.
#[cfg(feature = "format-3mf")]
pub fn load_3mf_file(path: impl AsRef<Path>) -> Result<crate::scene::Scene, String> {
    let file = std::fs::File::open(path.as_ref()).map_err(|e| format!("3MF open error: {}", e))?;
    load_3mf_scene(file)
}

/// Summary metadata extracted from a KTX2 GPU texture container.
#[cfg(feature = "format-ktx2")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ktx2Summary {
    pub width: u32,
    pub height: u32,
    pub level_count: usize,
    pub vk_format: Option<u32>,
}

/// Parse and validate KTX2 container bytes via `ktx2`.
///
/// Reports header/mip metadata only; it does not decode, transcode, or upload
/// any texture level.
#[cfg(feature = "format-ktx2")]
pub fn inspect_ktx2_slice(bytes: &[u8]) -> Result<Ktx2Summary, String> {
    let reader = ktx2::Reader::new(bytes).map_err(|e| format!("KTX2 parse error: {:?}", e))?;
    let h = reader.header();
    let level_count = reader.levels().len();
    Ok(Ktx2Summary {
        width: h.pixel_width,
        height: h.pixel_height,
        level_count,
        vk_format: h.format.map(|f| f.value()),
    })
}

/// Read a `.ktx2` file from disk and inspect its header and mip levels.
///
/// This does not provide texture decoding or GPU upload.
#[cfg(feature = "format-ktx2")]
pub fn inspect_ktx2_file(path: impl AsRef<Path>) -> Result<Ktx2Summary, String> {
    let bytes = std::fs::read(path.as_ref()).map_err(|e| format!("KTX2 read error: {}", e))?;
    inspect_ktx2_slice(&bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[allow(dead_code)]
    fn sample_asset(filename: &str) -> Option<std::path::PathBuf> {
        let p = std::path::Path::new("models/formats").join(filename);
        p.is_file().then_some(p)
    }

    #[test]
    fn test_enabled_formats_callable() {
        let list = enabled_formats();
        assert!(list.len() <= 15);
    }

    #[cfg(feature = "format-gltf")]
    #[test]
    fn test_gltf_embedded_and_optional_assets() {
        let tri_json = br#"{
            "asset": { "version": "2.0" },
            "buffers": [{
                "uri": "data:application/octet-stream;base64,AAAAAAAAAAAAAIA/AAAAAAAAAAAAAIA/AAAAAAAAAAAAAAAA",
                "byteLength": 36
            }],
            "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": 36 }],
            "accessors": [{
                "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                "max": [1.0, 1.0, 0.0], "min": [0.0, 0.0, 0.0]
            }],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 } }] }],
            "nodes": [{ "mesh": 0 }],
            "scenes": [{ "nodes": [0] }],
            "scene": 0
        }"#;
        let summary = inspect_gltf_slice(tri_json).expect("embedded glTF should parse");
        assert_eq!(summary.scenes, 1);
        assert_eq!(summary.nodes, 1);
        assert_eq!(summary.meshes, 1);
        assert_eq!(summary.buffers, 1);

        if let Some(path) = sample_asset("Triangle.gltf") {
            let s = inspect_gltf_file(path).expect("Triangle.gltf should parse");
            assert_eq!(s.meshes, 1);
        }
        if let Some(path) = sample_asset("Box.glb") {
            let s = inspect_gltf_file(path).expect("Box.glb should parse");
            assert_eq!(s.meshes, 1);
            assert_eq!(s.materials, 1);
        }
    }

    #[cfg(feature = "format-fbx")]
    #[test]
    fn test_fbx_invalid_and_optional_asset() {
        assert!(inspect_fbx_slice(b"not an fbx file").is_err());
        if let Some(path) = sample_asset("vCube.fbx") {
            let s = inspect_fbx_file(path).expect("vCube.fbx should parse");
            assert!((s.major, s.minor) >= (7, 4));
            assert!(s.top_level_nodes > 0);
            assert!(s.total_nodes >= s.top_level_nodes);
        }
    }

    #[cfg(feature = "format-dae")]
    #[test]
    fn test_dae_inline_and_optional_asset() {
        let dae = r##"<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
  <asset>
    <created>2026-01-01T00:00:00Z</created>
    <modified>2026-01-01T00:00:00Z</modified>
  </asset>
  <library_geometries>
    <geometry id="Tri-mesh" name="Tri">
      <mesh>
        <source id="Tri-pos">
          <float_array id="Tri-pos-arr" count="9">0 0 0 1 0 0 0 1 0</float_array>
          <technique_common>
            <accessor source="#Tri-pos-arr" count="3" stride="3">
              <param name="X" type="float"/>
              <param name="Y" type="float"/>
              <param name="Z" type="float"/>
            </accessor>
          </technique_common>
        </source>
        <vertices id="Tri-verts">
          <input semantic="POSITION" source="#Tri-pos"/>
        </vertices>
        <triangles count="1">
          <input semantic="VERTEX" source="#Tri-verts" offset="0"/>
          <p>0 1 2</p>
        </triangles>
      </mesh>
    </geometry>
  </library_geometries>
</COLLADA>"##;
        let summary = inspect_dae_str(dae).expect("inline COLLADA should parse");
        assert_eq!(summary.geometries, 1);

        if let Some(path) = sample_asset("stormtrooper.dae") {
            let s = inspect_dae_file(path).expect("stormtrooper.dae should parse");
            assert!(s.geometries > 0);
        }
    }

    #[cfg(feature = "format-usd")]
    #[test]
    fn test_usda_inline_and_optional_asset() {
        let usda = r#"#usda 1.0
(
    defaultPrim = "World"
)
def Xform "World"
{
    def Sphere "Ball"
    {
        double radius = 1.5
    }
}
"#;
        let summary = inspect_usda_str(usda).expect("inline USDA should parse");
        assert!(summary.has_root_prim);
        assert_eq!(summary.default_prim.as_deref(), Some("World"));

        if let Some(path) = sample_asset("HelloWorld.usda") {
            let s = inspect_usda_file(path).expect("HelloWorld.usda should parse");
            assert!(s.has_root_prim);
        }
    }

    #[cfg(feature = "format-stl")]
    #[test]
    fn test_stl_ascii_binary_roundtrip_and_optional_asset() {
        let ascii = b"solid tri
facet normal 0 0 1
  outer loop
    vertex 0 0 0
    vertex 1 0 0
    vertex 0 1 0
  endloop
endfacet
endsolid tri";
        let scene = load_stl_scene(&mut std::io::Cursor::new(&ascii[..]), "tri")
            .expect("ASCII STL should load");
        assert_eq!(scene.meshes.len(), 1);
        assert_eq!(scene.meshes[0].indices.len(), 3);

        // Write binary STL via stl_io and read back.
        let mut bin = Vec::new();
        let tris = [stl_io::Triangle {
            normal: stl_io::Normal::new([0.0, 0.0, 1.0]),
            vertices: [
                stl_io::Vertex::new([0.0, 0.0, 0.0]),
                stl_io::Vertex::new([1.0, 0.0, 0.0]),
                stl_io::Vertex::new([0.0, 1.0, 0.0]),
            ],
        }];
        stl_io::write_stl(&mut bin, tris.iter()).expect("write binary STL");
        let bin_scene = load_stl_scene(&mut std::io::Cursor::new(&bin), "tri_bin")
            .expect("binary STL should load");
        assert_eq!(bin_scene.meshes[0].vertices.len(), 3);

        if let Some(path) = sample_asset("pr2_head_pan.stl") {
            let s = load_stl_file(path).expect("pr2_head_pan.stl should load");
            assert!(s.meshes[0].indices.len() >= 3);
        }
    }

    #[cfg(feature = "format-ply")]
    #[test]
    fn test_ply_ascii_and_optional_asset() {
        let ply = b"ply\n\
format ascii 1.0\n\
element vertex 3\n\
property float x\n\
property float y\n\
property float z\n\
element face 1\n\
property list uchar int vertex_indices\n\
end_header\n\
0 0 0\n\
1 0 0\n\
0 1 0\n\
3 0 1 2\n";
        let summary = inspect_ply_slice(ply).expect("inline PLY should parse");
        assert_eq!(summary.vertices, 3);
        assert_eq!(summary.faces, 1);

        if let Some(path) = sample_asset("dolphins.ply") {
            let s = inspect_ply_file(path).expect("dolphins.ply should parse");
            assert!(s.vertices > 0);
            assert!(s.faces > 0);
        }
    }

    #[cfg(feature = "format-blend")]
    #[test]
    fn test_blend_invalid_and_optional_asset() {
        assert!(inspect_blend_file("nonexistent_quick3d_test.blend").is_err());
        if let Some(path) = sample_asset("4_2.blend") {
            let s = inspect_blend_file(path).expect("4_2.blend should parse");
            assert!(s.objects > 0);
        }
    }

    #[cfg(feature = "format-3mf")]
    #[test]
    fn test_3mf_roundtrip_and_optional_asset() {
        let mut buf = std::io::Cursor::new(Vec::new());
        let mesh = threemf::model::Mesh {
            vertices: threemf::model::Vertices {
                vertex: vec![
                    threemf::model::Vertex {
                        x: 0.0,
                        y: 0.0,
                        z: 0.0,
                    },
                    threemf::model::Vertex {
                        x: 1.0,
                        y: 0.0,
                        z: 0.0,
                    },
                    threemf::model::Vertex {
                        x: 0.0,
                        y: 1.0,
                        z: 0.0,
                    },
                ],
            },
            triangles: threemf::model::Triangles {
                triangle: vec![threemf::model::Triangle {
                    v1: 0,
                    v2: 1,
                    v3: 2,
                }],
            },
        };
        threemf::write(&mut buf, mesh).expect("write synthetic 3MF");
        buf.set_position(0);
        let scene = load_3mf_scene(buf).expect("synthetic 3MF should load");
        assert_eq!(scene.meshes.len(), 1);
        assert_eq!(scene.meshes[0].indices.len(), 3);

        if let Some(path) = sample_asset("cube_gears.3mf") {
            let s = load_3mf_file(path).expect("cube_gears.3mf should load");
            assert!(!s.meshes.is_empty());
        }
    }

    #[cfg(feature = "format-ktx2")]
    #[test]
    fn test_ktx2_invalid_and_optional_asset() {
        assert!(inspect_ktx2_slice(b"not-a-ktx2").is_err());
        if let Some(path) = sample_asset("test_tex.ktx2") {
            let s = inspect_ktx2_file(path).expect("test_tex.ktx2 should parse");
            assert!(s.width > 0 && s.height > 0);
            assert!(s.level_count > 0);
        }
    }

    #[cfg(any(
        feature = "image-webp",
        feature = "image-hdr",
        feature = "image-tiff",
        feature = "image-exr",
        feature = "image-dds",
        feature = "image-qoi",
    ))]
    fn assert_decode_optional_image(filename: &str) {
        if let Some(path) = sample_asset(filename) {
            let bytes = std::fs::read(&path).expect("read sample image");
            let img = crate::dbloader::decode_image_bytes(filename, &bytes)
                .unwrap_or_else(|e| panic!("failed to decode {}: {}", filename, e));
            assert!(img.width() > 0 && img.height() > 0);
        }
    }

    #[cfg(feature = "image-webp")]
    #[test]
    fn test_image_webp_format() {
        assert_decode_optional_image("1.webp");
        let mut buf = Vec::new();
        let img = image::RgbaImage::from_pixel(2, 2, image::Rgba([10, 20, 30, 255]));
        image::DynamicImage::ImageRgba8(img)
            .write_to(
                &mut std::io::Cursor::new(&mut buf),
                image::ImageFormat::WebP,
            )
            .expect("encode WebP");
        let decoded = crate::dbloader::decode_image_bytes("test.webp", &buf).expect("decode WebP");
        assert_eq!((decoded.width(), decoded.height()), (2, 2));
    }

    #[cfg(feature = "image-hdr")]
    #[test]
    fn test_image_hdr_format() {
        assert_decode_optional_image("blouberg_sunrise_2_1k.hdr");
        let mut buf = Vec::new();
        let img = image::Rgb32FImage::from_pixel(2, 2, image::Rgb([1.0, 0.5, 0.25]));
        image::DynamicImage::ImageRgb32F(img)
            .write_to(&mut std::io::Cursor::new(&mut buf), image::ImageFormat::Hdr)
            .expect("encode HDR");
        let decoded = crate::dbloader::decode_image_bytes("test.hdr", &buf).expect("decode HDR");
        assert_eq!((decoded.width(), decoded.height()), (2, 2));
    }

    #[cfg(feature = "image-tiff")]
    #[test]
    fn test_image_tiff_format() {
        assert_decode_optional_image("minisblack-1c-8b.tiff");
        let mut buf = Vec::new();
        let img = image::RgbaImage::from_pixel(2, 2, image::Rgba([200, 100, 50, 255]));
        image::DynamicImage::ImageRgba8(img)
            .write_to(
                &mut std::io::Cursor::new(&mut buf),
                image::ImageFormat::Tiff,
            )
            .expect("encode TIFF");
        let decoded = crate::dbloader::decode_image_bytes("test.tiff", &buf).expect("decode TIFF");
        assert_eq!((decoded.width(), decoded.height()), (2, 2));
    }

    #[cfg(feature = "image-exr")]
    #[test]
    fn test_image_exr_format() {
        assert_decode_optional_image("piz_compressed.exr");
        let mut buf = Vec::new();
        let img = image::Rgb32FImage::from_pixel(2, 2, image::Rgb([0.2, 0.4, 0.8]));
        image::DynamicImage::ImageRgb32F(img)
            .write_to(
                &mut std::io::Cursor::new(&mut buf),
                image::ImageFormat::OpenExr,
            )
            .expect("encode EXR");
        let decoded = crate::dbloader::decode_image_bytes("test.exr", &buf).expect("decode EXR");
        assert_eq!((decoded.width(), decoded.height()), (2, 2));
    }

    #[cfg(feature = "image-dds")]
    #[test]
    fn test_image_dds_format() {
        assert_decode_optional_image("disturb_dxt1_nomip.dds");
        assert_eq!(
            crate::dbloader::detect_image_format("tex.dds"),
            Some(image::ImageFormat::Dds)
        );
        assert!(crate::dbloader::decode_image_bytes("bad.dds", b"DDS bad").is_err());
    }

    #[cfg(feature = "image-qoi")]
    #[test]
    fn test_image_qoi_format() {
        assert_decode_optional_image("basic-test.qoi");
        let mut buf = Vec::new();
        let img = image::RgbaImage::from_pixel(2, 2, image::Rgba([12, 34, 56, 255]));
        image::DynamicImage::ImageRgba8(img)
            .write_to(&mut std::io::Cursor::new(&mut buf), image::ImageFormat::Qoi)
            .expect("encode QOI");
        let decoded = crate::dbloader::decode_image_bytes("test.qoi", &buf).expect("decode QOI");
        assert_eq!((decoded.width(), decoded.height()), (2, 2));
    }
}
