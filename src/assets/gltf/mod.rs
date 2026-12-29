// Copyright (C) 2016-2026 Chris Liebert
// glTF 2.0 loader, node hierarchy import, and submodules.

use std::path::Path;

pub mod animation;
pub mod skin;

pub use self::animation::{
    blend_trs, blend_trs_additive, blend_trs_with_mode, nlerp_quat, slerp_quat,
    AnimationBlendMode, AnimationCrossfade, AnimationLayer, GltfAnimationChannel,
    GltfAnimationClip, GltfAnimationPath, GltfAnimationPlayer, GltfAnimationSampler,
    GltfInterpolation, RotationBlendMode, TrsTransform,
};
pub use self::skin::{GltfMeshSkin, GltfSkin};

use self::animation::read_gltf_animations;
use self::skin::read_gltf_skins;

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

/// Imported glTF 2.0 asset: geometry plus the node tree it was attached to.
///
/// `scene` flattens every mesh primitive into one `Mesh` with an identity
/// `matrix`. `graph` holds the nodes under a `gltf_root` parent with their
/// local translation, rotation, and scale; a node with a mesh gets one child node
/// per primitive, so the mesh is placed by walking from `gltf_root`.
/// `nodes[i]` is the graph node id of glTF node `i`, or `None` when the node
/// is not part of the imported scene.
#[cfg(feature = "format-gltf")]
#[derive(Clone, Debug)]
pub struct GltfModel {
    pub scene: crate::scene::Scene,
    pub graph: crate::scenegraph::SceneGraph,
    pub nodes: Vec<Option<usize>>,
    /// Animation clips in asset order.
    pub animations: Vec<GltfAnimationClip>,
    /// Skeletal skins in asset order.
    pub skins: Vec<GltfSkin>,
    /// Per-mesh skinning data parallel to `scene.meshes`.
    /// `Some(...)` when the mesh primitive has `JOINTS_0`/`WEIGHTS_0` bound to a skin.
    pub mesh_skins: Vec<Option<GltfMeshSkin>>,
    /// Per-mesh morph targets (blend shapes) parallel to `scene.meshes` (`B-158`).
    pub mesh_morph_targets: Vec<Vec<crate::common::MorphTarget>>,
    /// Default morph target weights per mesh parallel to `scene.meshes` (`B-158`).
    pub mesh_morph_weights: Vec<Vec<f32>>,
}

#[cfg(feature = "format-gltf")]
impl GltfModel {
    /// Compute the joint matrix palette for `skins[skin_index]` from `graph`.
    ///
    /// Returns `None` if `skin_index` is out of range.
    pub fn compute_skin_matrices(
        &self,
        skin_index: usize,
        graph: &crate::scenegraph::SceneGraph,
        mesh_node: Option<usize>,
    ) -> Option<Vec<glam::Mat4>> {
        self.skins
            .get(skin_index)
            .map(|skin| skin.compute_skin_matrices(graph, mesh_node))
    }

    /// Evaluate the world-space joint matrix palette for `skins[skin_index]`
    /// (equivalent to [`Self::compute_skin_matrices`] with `mesh_node = None`).
    pub fn evaluate_skin_palette(
        &self,
        skin_index: usize,
        graph: &crate::scenegraph::SceneGraph,
    ) -> Option<Vec<glam::Mat4>> {
        self.compute_skin_matrices(skin_index, graph, None)
    }

    /// Compute the joint matrix palette for `mesh_skins[mesh_index]` using its
    /// recorded `skin_index` and `mesh_node`.
    pub fn mesh_skin_palette(
        &self,
        mesh_index: usize,
        graph: &crate::scenegraph::SceneGraph,
    ) -> Option<Vec<glam::Mat4>> {
        let mesh_skin = self.mesh_skins.get(mesh_index)?.as_ref()?;
        self.compute_skin_matrices(mesh_skin.skin_index, graph, mesh_skin.mesh_node)
    }

    /// Return the morph targets for `scene.meshes[mesh_index]`, if any (`B-158`).
    pub fn mesh_morph_targets(&self, mesh_index: usize) -> &[crate::common::MorphTarget] {
        self.mesh_morph_targets
            .get(mesh_index)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    /// Return the default morph target weights for `scene.meshes[mesh_index]`, if any (`B-158`).
    pub fn mesh_morph_weights(&self, mesh_index: usize) -> &[f32] {
        self.mesh_morph_weights
            .get(mesh_index)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    /// Evaluate CPU-morphed vertices for `scene.meshes[mesh_index]` using explicit `weights` (`B-158`).
    pub fn evaluate_morph_mesh(
        &self,
        mesh_index: usize,
        weights: &[f32],
    ) -> Option<Vec<crate::common::Vertex8f32>> {
        let mesh = self.scene.meshes.get(mesh_index)?;
        let targets = self.mesh_morph_targets(mesh_index);
        Some(crate::common::apply_morph_targets_cpu(
            &mesh.vertices,
            targets,
            weights,
        ))
    }
}
#[cfg(feature = "format-gltf")]
fn gltf_node_name(node: &gltf::Node) -> String {
    node.name()
        .map(str::to_string)
        .unwrap_or_else(|| format!("gltf_node_{}", node.index()))
}

#[cfg(feature = "format-gltf")]
fn gltf_node_transform(node: &gltf::Node, out: &mut crate::scenegraph::SceneGraphNode) {
    use crate::scenegraph::decompose_trs_safe;
    use glam::{Mat4, Quat, Vec3};
    match node.transform() {
        gltf::scene::Transform::Matrix { matrix } => {
            let (scale, rotation, translation) =
                decompose_trs_safe(Mat4::from_cols_array_2d(&matrix));
            out.local_translation = translation;
            out.local_rotation = rotation;
            out.local_scale = scale;
        }
        gltf::scene::Transform::Decomposed {
            translation,
            rotation,
            scale,
        } => {
            out.local_translation = Vec3::from(translation);
            out.local_rotation =
                Quat::from_xyzw(rotation[0], rotation[1], rotation[2], rotation[3]);
            out.local_scale = Vec3::from(scale);
        }
    }
}

/// Buffer contents for every buffer in the asset, in index order.
///
/// Only GLB `BIN` chunks and embedded `data:` URIs are resolved; external
/// buffers, images, and other resources are not loaded.
#[cfg(feature = "format-gltf")]
fn gltf_buffer_data(doc: &gltf::Gltf) -> Result<Vec<Vec<u8>>, String> {
    let mut out = Vec::new();
    for buffer in doc.buffers() {
        let data = match buffer.source() {
            gltf::buffer::Source::Bin => doc.blob.as_ref().map(|b| b.to_vec()),
            gltf::buffer::Source::Uri(uri) => {
                if let Some(rest) = uri.strip_prefix("data:") {
                    decode_gltf_data_uri(rest)
                } else {
                    None
                }
            }
        }
        .ok_or_else(|| format!("glTF buffer {} is not embedded", buffer.index()))?;
        if data.len() < buffer.length() {
            return Err(format!(
                "glTF buffer {} is shorter than byteLength",
                buffer.index()
            ));
        }
        out.push(data);
    }
    Ok(out)
}

#[cfg(feature = "format-gltf")]
fn decode_gltf_data_uri(uri: &str) -> Option<Vec<u8>> {
    let (header, payload) = uri.split_once(',')?;
    let stripped: Vec<u8>;
    let payload_bytes: &[u8] = if payload.bytes().any(|b| b.is_ascii_whitespace()) {
        stripped = payload
            .bytes()
            .filter(|b| !b.is_ascii_whitespace())
            .collect();
        &stripped
    } else {
        payload.as_bytes()
    };
    let alphabet = |c: u8| match c {
        b'A'..=b'Z' => Some(c - b'A'),
        b'a'..=b'z' => Some(c - b'a' + 26),
        b'0'..=b'9' => Some(c - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    };
    if header.ends_with(";base64") {
        let mut out = Vec::with_capacity(payload_bytes.len() / 4 * 3);
        let mut chunk = [0u8; 4];
        for group in payload_bytes.chunks(4) {
            let mut padding = 0;
            for (i, c) in group.iter().enumerate() {
                if *c == b'=' {
                    padding += 1;
                    chunk[i] = 0;
                } else {
                    chunk[i] = alphabet(*c)?;
                }
            }
            // A final group holds 6, 12, or 18 payload bits, so up to two of
            // its four characters are padding.
            let bytes_out = match (group.len(), padding) {
                (4, 0) => 3,
                (4, 1) => 2,
                (4, 2) | (3, 1) | (2, 0) => 1,
                _ => return None,
            };
            out.push((chunk[0] << 2) | (chunk[1] >> 4));
            if bytes_out > 1 {
                out.push((chunk[1] << 4) | (chunk[2] >> 2));
            }
            if bytes_out > 2 {
                out.push((chunk[2] << 6) | chunk[3]);
            }
        }
        Some(out)
    } else {
        let bytes = payload_bytes;
        let mut out = Vec::with_capacity(bytes.len());
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == b'%' && i + 2 < bytes.len() {
                let hex = |c: u8| (c as char).to_digit(16).map(|d| d as u8);
                out.push((hex(bytes[i + 1])? << 4) | hex(bytes[i + 2])?);
                i += 3;
            } else {
                out.push(bytes[i]);
                i += 1;
            }
        }
        Some(out)
    }
}

#[cfg(feature = "format-gltf")]
fn read_gltf_morph_targets(
    primitive: &gltf::Primitive,
    buffers: &[Vec<u8>],
    vertex_count: usize,
    target_names: &[String],
    default_weights: &[f32],
) -> Result<(Vec<crate::common::MorphTarget>, Vec<f32>), String> {
    use crate::common::{MorphTarget, MorphTargetDelta};
    let reader = primitive.reader(|buffer| buffers.get(buffer.index()).map(Vec::as_slice));
    let mut targets = Vec::new();
    let mut weights = Vec::new();
    for (t_idx, (pos_opt, norm_opt, tan_opt)) in reader.read_morph_targets().enumerate() {
        let pos_deltas: Vec<[f32; 3]> = pos_opt
            .map(|it| it.collect())
            .unwrap_or_else(|| vec![[0.0; 3]; vertex_count]);
        let norm_deltas: Vec<[f32; 3]> = norm_opt
            .map(|it| it.collect())
            .unwrap_or_else(|| vec![[0.0; 3]; vertex_count]);
        let tan_deltas: Vec<[f32; 3]> = tan_opt
            .map(|it| it.collect())
            .unwrap_or_else(|| vec![[0.0; 3]; vertex_count]);
        if pos_deltas.len() != vertex_count
            || norm_deltas.len() != vertex_count
            || tan_deltas.len() != vertex_count
        {
            return Err(format!(
                "glTF morph target {} delta count mismatch (expected {}, got pos={}, norm={}, tan={})",
                t_idx,
                vertex_count,
                pos_deltas.len(),
                norm_deltas.len(),
                tan_deltas.len()
            ));
        }
        let mut deltas = Vec::with_capacity(vertex_count);
        for i in 0..vertex_count {
            deltas.push(MorphTargetDelta {
                position: pos_deltas[i],
                normal: norm_deltas[i],
                tangent: tan_deltas[i],
            });
        }
        let name = target_names
            .get(t_idx)
            .cloned()
            .unwrap_or_else(|| format!("morph_target_{}", t_idx));
        let default_weight = default_weights.get(t_idx).copied().unwrap_or(0.0);
        targets.push(MorphTarget {
            name,
            deltas,
            default_weight: if default_weight.is_finite() {
                default_weight
            } else {
                0.0
            },
        });
        weights.push(if default_weight.is_finite() {
            default_weight
        } else {
            0.0
        });
    }
    Ok((targets, weights))
}

#[cfg(feature = "format-gltf")]
fn extract_gltf_target_names(_mesh: &gltf::Mesh) -> Vec<String> {
    // glTF `extras` parsing requires the optional `gltf/extras` + `serde_json` features;
    // return empty so targets receive deterministic `morph_target_{index}` names.
    Vec::new()
}

#[cfg(feature = "format-gltf")]
type ImportedGltfPrimitive = (
    Vec<crate::common::Vertex8f32>,
    Vec<u32>,
    Option<GltfMeshSkin>,
    Vec<crate::common::MorphTarget>,
    Vec<f32>,
);

#[cfg(feature = "format-gltf")]
fn read_gltf_primitive(
    primitive: &gltf::Primitive,
    buffers: &[Vec<u8>],
    skin_info: Option<(usize, usize)>,
    mesh_node: Option<usize>,
    target_names: &[String],
    default_weights: &[f32],
) -> Result<Option<ImportedGltfPrimitive>, String> {
    use crate::common::Vertex8f32;

    if primitive.mode() != gltf::mesh::Mode::Triangles {
        return Ok(None);
    }
    let owned = primitive.clone();
    let reader = owned.reader(|buffer| buffers.get(buffer.index()).map(Vec::as_slice));
    let Some(pos_iter) = reader.read_positions() else {
        return Ok(None);
    };
    let positions: Vec<[f32; 3]> = pos_iter.collect();
    let texcoords: Vec<[f32; 2]> = match reader.read_tex_coords(0) {
        Some(coords) => coords.into_f32().collect(),
        None => vec![[0.0; 2]; positions.len()],
    };
    let normals: Vec<[f32; 3]> = reader
        .read_normals()
        .map(|normals| normals.collect())
        .unwrap_or_else(|| vec![[0.0, 0.0, 1.0]; positions.len()]);
    let indices: Vec<u32> = match reader.read_indices() {
        Some(indices) => indices.into_u32().collect(),
        None => (0..positions.len() as u32).collect(),
    };

    let has_joints = primitive.get(&gltf::Semantic::Joints(0)).is_some();
    let has_weights = primitive.get(&gltf::Semantic::Weights(0)).is_some();
    let mesh_skin = match (has_joints, has_weights) {
        (false, false) => None,
        (true, false) => {
            return Err("glTF primitive has JOINTS_0 without WEIGHTS_0".to_string());
        }
        (false, true) => {
            return Err("glTF primitive has WEIGHTS_0 without JOINTS_0".to_string());
        }
        (true, true) => {
            let (skin_index, joint_count) = skin_info.ok_or_else(|| {
                "glTF primitive has JOINTS_0/WEIGHTS_0 but its node has no skin".to_string()
            })?;
            let joints: Vec<[u16; 4]> = reader
                .read_joints(0)
                .ok_or_else(|| "glTF primitive JOINTS_0 accessor is not readable".to_string())?
                .into_u16()
                .collect();
            let raw_weights: Vec<[f32; 4]> = reader
                .read_weights(0)
                .ok_or_else(|| "glTF primitive WEIGHTS_0 accessor is not readable".to_string())?
                .into_f32()
                .collect();
            if joints.len() != positions.len() || raw_weights.len() != positions.len() {
                return Err(format!(
                    "glTF primitive skin attributes count mismatch (positions={}, joints={}, weights={})",
                    positions.len(),
                    joints.len(),
                    raw_weights.len()
                ));
            }
            let mut weights = Vec::with_capacity(raw_weights.len());
            for (v_idx, (&j, &w)) in joints.iter().zip(raw_weights.iter()).enumerate() {
                if w.iter().any(|c| !c.is_finite()) {
                    return Err(format!(
                        "glTF primitive vertex {} has a non-finite skin weight",
                        v_idx
                    ));
                }
                if j.iter().any(|&ji| (ji as usize) >= joint_count) {
                    return Err(format!(
                        "glTF primitive vertex {} references out-of-bounds joint index for skin {} ({} joints)",
                        v_idx, skin_index, joint_count
                    ));
                }
                weights.push(crate::common::normalize_skin_weights(w));
            }
            Some(GltfMeshSkin {
                skin_index,
                mesh_node,
                joints,
                weights,
            })
        }
    };

    let (morph_targets, morph_weights) = read_gltf_morph_targets(
        primitive,
        buffers,
        positions.len(),
        target_names,
        default_weights,
    )?;

    let mut vertices = Vec::with_capacity(positions.len());
    for i in 0..positions.len() {
        vertices.push(Vertex8f32 {
            position: positions[i],
            normal: normals[i],
            texcoord: texcoords[i],
        });
    }
    Ok(Some((
        vertices,
        indices,
        mesh_skin,
        morph_targets,
        morph_weights,
    )))
}

/// Material properties taken from a glTF PBR metallic-roughness material.
#[cfg(feature = "format-gltf")]
fn gltf_material(material: gltf::Material) -> crate::common::Material {
    use crate::common::AlphaMode;

    let pbr = material.pbr_metallic_roughness();
    let color = pbr.base_color_factor();
    let name = material
        .name()
        .map(str::to_string)
        .unwrap_or_else(|| format!("gltf_material_{}", material.index().unwrap_or(0)));
    let mut out = crate::common::Material::new(name, [color[0], color[1], color[2]], "");
    out.opacity = color[3];
    out.metallic_factor = pbr.metallic_factor();
    out.roughness_factor = pbr.roughness_factor();
    out.alpha_mode = match material.alpha_mode() {
        gltf::material::AlphaMode::Opaque => AlphaMode::Opaque,
        gltf::material::AlphaMode::Mask => AlphaMode::Mask(material.alpha_cutoff().unwrap_or(0.5)),
        gltf::material::AlphaMode::Blend => AlphaMode::Blend,
    };
    out.double_sided = material.double_sided();
    let emissive_strength = material.emissive_strength().unwrap_or(1.0).max(0.0);
    let ef = material.emissive_factor();
    out.emissive_factor = [
        ef[0] * emissive_strength,
        ef[1] * emissive_strength,
        ef[2] * emissive_strength,
    ];
    if let Some(info) = material.emissive_texture() {
        let src = info.texture().source();
        out.emissive_texname = match src.source() {
            gltf::image::Source::Uri { uri, .. } => uri.to_string(),
            gltf::image::Source::View { .. } => {
                src.name().map(str::to_string).unwrap_or_else(|| format!("gltf_image_{}", src.index()))
            }
        };
    }
    if let Some(info) = material.occlusion_texture() {
        let src = info.texture().source();
        out.ao_texname = match src.source() {
            gltf::image::Source::Uri { uri, .. } => uri.to_string(),
            gltf::image::Source::View { .. } => {
                src.name().map(str::to_string).unwrap_or_else(|| format!("gltf_image_{}", src.index()))
            }
        };
    }
    out.unlit = material.unlit();
    if let Some(transmission) = material.transmission() {
        out.transmission_factor = transmission.transmission_factor().clamp(0.0, 1.0);
    }
    if let Some(ior) = material.ior() {
        if ior.is_finite() && ior > 0.0 {
            out.ior = ior.clamp(1.0, 3.0);
        }
    }
    if let Some(cc) = material.extension_value("KHR_materials_clearcoat") {
        if let Some(f) = cc.get("clearcoatFactor").and_then(|v| v.as_f64()) {
            out.clearcoat_factor = (f as f32).clamp(0.0, 1.0);
        }
        if let Some(r) = cc.get("clearcoatRoughnessFactor").and_then(|v| v.as_f64()) {
            out.clearcoat_roughness = (r as f32).clamp(0.0, 1.0);
        }
    }
    if let Some(sh) = material.extension_value("KHR_materials_sheen") {
        if let Some(arr) = sh.get("sheenColorFactor").and_then(|v| v.as_array()) {
            if arr.len() >= 3 {
                out.sheen_color = [
                    arr[0].as_f64().unwrap_or(0.0).max(0.0) as f32,
                    arr[1].as_f64().unwrap_or(0.0).max(0.0) as f32,
                    arr[2].as_f64().unwrap_or(0.0).max(0.0) as f32,
                ];
            }
        }
        if let Some(r) = sh.get("sheenRoughnessFactor").and_then(|v| v.as_f64()) {
            out.sheen_roughness = (r as f32).clamp(0.0, 1.0);
        }
    }
    out
}

#[cfg(feature = "format-gltf")]
fn build_gltf_model(doc: &gltf::Gltf, buffers: &[Vec<u8>]) -> Result<GltfModel, String> {
    use crate::common::Mesh;
    use crate::scenegraph::{SceneGraph, SceneGraphNode};
    use std::cell::RefCell;

    let mut materials: Vec<Option<usize>> = Vec::new();
    let mut scene_materials = Vec::new();
    let mut scene_meshes = Vec::new();
    let mut mesh_skins: Vec<Option<GltfMeshSkin>> = Vec::new();
    let mut mesh_morph_targets: Vec<Vec<crate::common::MorphTarget>> = Vec::new();
    let mut mesh_morph_weights: Vec<Vec<f32>> = Vec::new();
    let skin_joint_counts: Vec<usize> = doc.skins().map(|s| s.joints().count()).collect();
    let mut nodes = vec![None; doc.nodes().count()];
    let mut graph = SceneGraph::new();
    let root_id = graph.add_root(SceneGraphNode::new("gltf_root"));

    #[allow(clippy::too_many_arguments)]
    fn import_node(
        node: gltf::Node,
        parent_id: usize,
        graph: &mut SceneGraph,
        nodes: &mut Vec<Option<usize>>,
        buffers: &[Vec<u8>],
        materials: &mut Vec<Option<usize>>,
        scene_materials: &mut Vec<crate::common::Material>,
        scene_meshes: &mut Vec<crate::common::Mesh>,
        mesh_skins: &mut Vec<Option<GltfMeshSkin>>,
        mesh_morph_targets: &mut Vec<Vec<crate::common::MorphTarget>>,
        mesh_morph_weights: &mut Vec<Vec<f32>>,
        skin_joint_counts: &[usize],
    ) -> Result<(), String> {
        let mut out = SceneGraphNode::new(gltf_node_name(&node));
        gltf_node_transform(&node, &mut out);
        let node_id = graph.add_child(parent_id, out);
        if let Some(slot) = nodes.get_mut(node.index()) {
            *slot = Some(node_id);
        }
        let skin_info = node.skin().and_then(|s| {
            let idx = s.index();
            skin_joint_counts.get(idx).map(|&count| (idx, count))
        });
        let (target_names, default_weights) = match node.mesh() {
            Some(ref m) => (
                extract_gltf_target_names(m),
                m.weights().unwrap_or(&[]).to_vec(),
            ),
            None => (Vec::new(), Vec::new()),
        };
        for primitive in node.mesh().into_iter().flat_map(|mesh| mesh.primitives()) {
            let Some((vertices, indices, mesh_skin, morph_targets, morph_weights)) =
                read_gltf_primitive(
                    &primitive,
                    buffers,
                    skin_info,
                    Some(node_id),
                    &target_names,
                    &default_weights,
                )?
            else {
                continue;
            };
            let material_slot = primitive.material().index().unwrap_or(usize::MAX);
            let material_index = match material_slot {
                usize::MAX => 0,
                _ => {
                    if materials.len() <= material_slot {
                        materials.resize(material_slot + 1, None);
                    }
                    let slot = &mut materials[material_slot];
                    *slot.get_or_insert_with(|| {
                        let index = scene_materials.len();
                        scene_materials.push(gltf_material(primitive.material()));
                        index
                    })
                }
            };
            if scene_materials.is_empty() {
                scene_materials.push(crate::common::Material::new(
                    "gltf_default",
                    [0.8, 0.8, 0.8],
                    "",
                ));
            }
            let bounds = crate::common::calculate_bounding_sphere(&vertices);
            let mesh_index = scene_meshes.len();
            let name = format!("{}_{}", graph.nodes()[node_id].name, mesh_index);
            scene_meshes.push(Mesh {
                name: name.clone(),
                vertices,
                indices,
                lods: Vec::new(),
                material_index,
                radius: bounds.radius,
                center: bounds.center.to_array(),
                matrix: RefCell::new(glam::Mat4::IDENTITY),
            });
            mesh_skins.push(mesh_skin);
            mesh_morph_targets.push(morph_targets);
            mesh_morph_weights.push(morph_weights);
            let mut mesh_node = SceneGraphNode::new(name);
            mesh_node.mesh_index = Some(mesh_index);
            mesh_node.local_center = bounds.center;
            mesh_node.local_radius = bounds.radius.max(0.1);
            graph.add_child(node_id, mesh_node);
        }
        for child in node.children() {
            import_node(
                child,
                node_id,
                graph,
                nodes,
                buffers,
                materials,
                scene_materials,
                scene_meshes,
                mesh_skins,
                mesh_morph_targets,
                mesh_morph_weights,
                skin_joint_counts,
            )?;
        }
        Ok(())
    }

    let scene_roots: Vec<gltf::Node> = match doc.default_scene() {
        Some(scene) => scene.nodes().collect(),
        None => {
            let has_parent: Vec<bool> = {
                let mut flags = vec![false; doc.nodes().count()];
                for node in doc.nodes() {
                    for child in node.children() {
                        if let Some(flag) = flags.get_mut(child.index()) {
                            *flag = true;
                        }
                    }
                }
                flags
            };
            doc.nodes()
                .filter(|n| !has_parent.get(n.index()).copied().unwrap_or(false))
                .collect()
        }
    };
    for node in scene_roots {
        import_node(
            node,
            root_id,
            &mut graph,
            &mut nodes,
            buffers,
            &mut materials,
            &mut scene_materials,
            &mut scene_meshes,
            &mut mesh_skins,
            &mut mesh_morph_targets,
            &mut mesh_morph_weights,
            &skin_joint_counts,
        )?;
    }
    graph.refresh_all_transforms();
    let animations = read_gltf_animations(doc, buffers, &nodes)?;
    let skins = read_gltf_skins(doc, buffers, &nodes)?;

    Ok(GltfModel {
        animations,
        skins,
        mesh_skins,
        mesh_morph_targets,
        mesh_morph_weights,
        scene: crate::scene::Scene {
            materials: scene_materials,
            meshes: scene_meshes,
            images: Vec::new(),
        },
        graph,
        nodes,
    })
}

/// Import a glTF 2.0 (`.gltf` / `.glb`) asset from bytes into a [`GltfModel`].
///
/// Builds the node tree of the default scene (or all root nodes when no scene
/// is declared) with each node's local translation, rotation, and scale. Only
/// triangle geometry, PBR factors, embedded buffer data, animation clips, and
/// skeletal skins (`JOINTS_0`, `WEIGHTS_0`, `inverseBindMatrices`) are imported;
/// textures are not. Clips keep raw keyframes on [`GltfModel::animations`] and
/// skins keep joint mappings on [`GltfModel::skins`] / [`GltfModel::mesh_skins`].
#[cfg(feature = "format-gltf")]
pub fn load_gltf_slice(bytes: &[u8]) -> Result<GltfModel, String> {
    let doc = gltf::Gltf::from_slice(bytes).map_err(|e| format!("glTF parse error: {}", e))?;
    let buffers = gltf_buffer_data(&doc)?;
    build_gltf_model(&doc, &buffers)
}

/// Open a `.gltf` or `.glb` file from disk into a [`GltfModel`].
///
/// Buffer data must be embedded in the file. See [`load_gltf_slice`] for the
/// subset of glTF data imported.
#[cfg(feature = "format-gltf")]
pub fn load_gltf_file(path: impl AsRef<Path>) -> Result<GltfModel, String> {
    let doc = gltf::Gltf::open(path.as_ref()).map_err(|e| format!("glTF open error: {}", e))?;
    let buffers = gltf_buffer_data(&doc)?;
    build_gltf_model(&doc, &buffers)
}

