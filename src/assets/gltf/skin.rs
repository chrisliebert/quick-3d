// Copyright (C) 2016-2026 Chris Liebert
// glTF 2.0 skeletal skinning import and matrix palette evaluation.

#[allow(unused_imports)]
use super::animation::GltfAnimationPlayer;
#[allow(unused_imports)]
use super::GltfModel;

/// Imported glTF 2.0 skeletal skin.
///
/// `joints[i]` is the [`crate::scenegraph::SceneGraph`] node id of glTF joint `i`.
/// `inverse_bind_matrices` has the same length as `joints` (defaulting to
/// identity matrices when the glTF asset omits `inverseBindMatrices`).
/// `skeleton` is the optional graph node id of the skeleton root node.
#[cfg(feature = "format-gltf")]
#[derive(Clone, Debug, PartialEq)]
pub struct GltfSkin {
    pub name: String,
    pub joints: Vec<usize>,
    pub inverse_bind_matrices: Vec<glam::Mat4>,
    pub skeleton: Option<usize>,
}

#[cfg(feature = "format-gltf")]
impl GltfSkin {
    /// Compute the joint matrix palette from `graph`.
    ///
    /// Each entry is `mesh_world_inverse * joint_world * inverse_bind_matrix`,
    /// where `mesh_world_inverse` is the inverse of `mesh_node`'s world
    /// transform when `mesh_node` is `Some` and invertible, or
    /// [`glam::Mat4::IDENTITY`] otherwise.
    ///
    /// Call [`crate::scenegraph::SceneGraph::refresh_all_transforms`] (or
    /// `refresh_dirty_transforms`) after [`GltfAnimationPlayer::apply`] before
    /// computing the palette so joint world transforms reflect the latest pose.
    pub fn compute_skin_matrices(
        &self,
        graph: &crate::scenegraph::SceneGraph,
        mesh_node: Option<usize>,
    ) -> Vec<glam::Mat4> {
        let mesh_world_inverse = mesh_node
            .and_then(|id| graph.node(id))
            .map(|n| n.world_transform)
            .filter(|m| m.is_finite() && m.determinant().abs() > 1e-12)
            .map(|m| m.inverse())
            .unwrap_or(glam::Mat4::IDENTITY);
        self.joints
            .iter()
            .zip(self.inverse_bind_matrices.iter())
            .map(|(&joint_node, &ibm)| {
                let joint_world = graph
                    .node(joint_node)
                    .map(|n| n.world_transform)
                    .unwrap_or(glam::Mat4::IDENTITY);
                crate::common::compute_skin_matrix(mesh_world_inverse, joint_world, ibm)
            })
            .collect()
    }

    /// Evaluate the joint matrix palette from `graph` using an identity mesh
    /// reference frame (`mesh_node = None`).
    pub fn evaluate_skin_palette(&self, graph: &crate::scenegraph::SceneGraph) -> Vec<glam::Mat4> {
        self.compute_skin_matrices(graph, None)
    }
}

/// Per-vertex skeletal skinning influences for one mesh in [`GltfModel::scene`].
///
/// `skin_index` indexes [`GltfModel::skins`]. `mesh_node` is the optional
/// [`crate::scenegraph::SceneGraph`] node id of the skinned mesh node.
/// `joints[v]` holds 4 joint indices into `skin.joints` and `weights[v]` holds
/// the corresponding normalized weights summing to 1.0.
#[cfg(feature = "format-gltf")]
#[derive(Clone, Debug, PartialEq)]
pub struct GltfMeshSkin {
    pub skin_index: usize,
    pub mesh_node: Option<usize>,
    pub joints: Vec<[u16; 4]>,
    pub weights: Vec<[f32; 4]>,
}

#[cfg(feature = "format-gltf")]
impl GltfMeshSkin {
    /// Pack per-vertex joints and weights into portable [`crate::common::VertexSkinInfluence`] entries.
    pub fn influences(&self) -> Vec<crate::common::VertexSkinInfluence> {
        self.joints
            .iter()
            .zip(self.weights.iter())
            .map(|(&joints, &weights)| crate::common::VertexSkinInfluence { joints, weights })
            .collect()
    }

    /// CPU reference skinning for `vertices` using `palette`.
    pub fn skin_vertices(
        &self,
        vertices: &[crate::common::Vertex8f32],
        palette: &[glam::Mat4],
    ) -> Vec<crate::common::Vertex8f32> {
        crate::common::skin_mesh_vertices(vertices, &self.joints, &self.weights, palette)
    }
}
#[cfg(feature = "format-gltf")]
pub(super) fn read_gltf_skins(
    doc: &gltf::Gltf,
    buffers: &[Vec<u8>],
    nodes: &[Option<usize>],
) -> Result<Vec<GltfSkin>, String> {
    let get_buffer_data = |buffer: gltf::Buffer| buffers.get(buffer.index()).map(Vec::as_slice);
    let mut out = Vec::new();
    for skin in doc.skins() {
        let skin_idx = skin.index();
        let name = skin
            .name()
            .map(str::to_string)
            .unwrap_or_else(|| format!("gltf_skin_{}", skin_idx));
        let mut joints = Vec::new();
        for joint in skin.joints() {
            let node_id = nodes
                .get(joint.index())
                .copied()
                .flatten()
                .ok_or_else(|| {
                    format!(
                        "glTF skin {} references joint node {} outside the imported scene",
                        skin_idx,
                        joint.index()
                    )
                })?;
            joints.push(node_id);
        }
        let inverse_bind_matrices = if let Some(accessor) = skin.inverse_bind_matrices() {
            if accessor.data_type() != gltf::accessor::DataType::F32
                || accessor.dimensions() != gltf::accessor::Dimensions::Mat4
                || accessor.sparse().is_some()
            {
                return Err(format!(
                    "glTF skin {} has an unsupported inverseBindMatrices accessor",
                    skin_idx
                ));
            }
            if accessor.count() != joints.len() {
                return Err(format!(
                    "glTF skin {} has mismatched inverseBindMatrices count ({} vs {} joints)",
                    skin_idx,
                    accessor.count(),
                    joints.len()
                ));
            }
            let raw = skin
                .reader(get_buffer_data)
                .read_inverse_bind_matrices()
                .ok_or_else(|| {
                    format!(
                        "glTF skin {} inverseBindMatrices accessor is not readable",
                        skin_idx
                    )
                })?;
            let mut matrices = Vec::with_capacity(joints.len());
            for m in raw {
                let mat = glam::Mat4::from_cols_array_2d(&m);
                if !mat.is_finite() {
                    return Err(format!(
                        "glTF skin {} contains a non-finite inverse bind matrix",
                        skin_idx
                    ));
                }
                matrices.push(mat);
            }
            if matrices.len() != joints.len() {
                return Err(format!(
                    "glTF skin {} has mismatched inverseBindMatrices count ({} vs {} joints)",
                    skin_idx,
                    matrices.len(),
                    joints.len()
                ));
            }
            matrices
        } else {
            vec![glam::Mat4::IDENTITY; joints.len()]
        };
        let skeleton = skin
            .skeleton()
            .and_then(|s| nodes.get(s.index()).copied().flatten());
        out.push(GltfSkin {
            name,
            joints,
            inverse_bind_matrices,
            skeleton,
        });
    }
    Ok(out)
}

