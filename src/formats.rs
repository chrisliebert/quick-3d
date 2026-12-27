// Copyright (C) 2016-2026 Chris Liebert
//! Optional pure-Rust model-format parsers, limited scene importers, and
//! texture-container inspection.
//!
//! Each loader is gated behind an opt-in Cargo feature flag so default builds
//! stay lean and free of unused dependencies. All enabled crates use permissive
//! licenses compatible with `deny.toml` (`MIT`, `Apache-2.0`, `0BSD`).
//! Most model-format APIs inspect metadata only. STL and 3MF create a
//! [`crate::scene::Scene`], glTF creates a [`GltfModel`] with its node tree, and see the API descriptions below and the asset-format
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
}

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

/// Node property driven by a glTF animation channel.
#[cfg(feature = "format-gltf")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GltfAnimationPath {
    Translation,
    Rotation,
    Scale,
    Weights,
}

/// Keyframe interpolation mode of a glTF animation sampler.
#[cfg(feature = "format-gltf")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GltfInterpolation {
    Linear,
    Step,
    CubicSpline,
}

/// One glTF animation channel: which sampler drives which node property.
///
/// `node` is the graph node id resolved through [`GltfModel::nodes`], or
/// `None` when the target node is not part of the imported scene.
#[cfg(feature = "format-gltf")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GltfAnimationChannel {
    pub sampler: usize,
    pub node: Option<usize>,
    pub path: GltfAnimationPath,
}

/// Keyframes of one glTF animation sampler.
///
/// `times` holds one keyframe time per key. For `Linear` and `Step`
/// interpolation `values` holds one output per key, flattened, so it is
/// `times.len() * component_count` long. For `CubicSpline` interpolation it is
/// `times.len() * 3 * component_count` long and holds, per key, the in-tangent,
/// the value, and the out-tangent, each with `component_count` components;
/// `component_count` is always the component count of the channel path (3 for
/// translation and scale, 4 for rotation). Cubic-spline components are stored
/// as authored and rotation values are not normalised.
#[cfg(feature = "format-gltf")]
#[derive(Clone, Debug, PartialEq)]
pub struct GltfAnimationSampler {
    pub times: Vec<f32>,
    pub values: Vec<f32>,
    pub component_count: usize,
    pub interpolation: GltfInterpolation,
}

/// A glTF animation clip with its channels and samplers.
#[cfg(feature = "format-gltf")]
#[derive(Clone, Debug, PartialEq)]
pub struct GltfAnimationClip {
    pub name: String,
    pub channels: Vec<GltfAnimationChannel>,
    pub samplers: Vec<GltfAnimationSampler>,
}

#[cfg(feature = "format-gltf")]
fn gltf_animation_path(path: gltf::animation::Property) -> GltfAnimationPath {
    use gltf::animation::Property;
    match path {
        Property::Translation => GltfAnimationPath::Translation,
        Property::Rotation => GltfAnimationPath::Rotation,
        Property::Scale => GltfAnimationPath::Scale,
        Property::MorphTargetWeights => GltfAnimationPath::Weights,
    }
}

#[cfg(feature = "format-gltf")]
fn read_gltf_animations(
    doc: &gltf::Gltf,
    buffers: &[Vec<u8>],
    nodes: &[Option<usize>],
) -> Result<Vec<GltfAnimationClip>, String> {
    use gltf::animation::util::ReadOutputs;

    let get_buffer_data = |buffer: gltf::Buffer| buffers.get(buffer.index()).map(Vec::as_slice);
    let mut out = Vec::new();
    for animation in doc.animations() {
        let mut samplers: Vec<Option<GltfAnimationSampler>> = Vec::new();
        let mut channels = Vec::new();
        for channel in animation.channels() {
            let sampler = channel.sampler();
            let index = sampler.index();
            if samplers.len() <= index {
                samplers.resize(index + 1, None);
            }
            if samplers[index].is_none() {
                let interpolation = match sampler.interpolation() {
                    gltf::animation::Interpolation::Linear => GltfInterpolation::Linear,
                    gltf::animation::Interpolation::Step => GltfInterpolation::Step,
                    gltf::animation::Interpolation::CubicSpline => GltfInterpolation::CubicSpline,
                };
                let reader = channel.reader(get_buffer_data);
                let times: Vec<f32> = reader
                    .read_inputs()
                    .ok_or_else(|| format!("glTF animation sampler {} is not readable", index))?
                    .collect();
                let output = reader
                    .read_outputs()
                    .ok_or_else(|| format!("glTF animation sampler {} is not readable", index))?;
                let values_per_key = match output {
                    ReadOutputs::Translations(_) | ReadOutputs::Scales(_) => 3,
                    ReadOutputs::Rotations(_) => 4,
                    ReadOutputs::MorphTargetWeights(_) => {
                        return Err(format!(
                            "glTF animation sampler {} drives morph weights, which are not supported",
                            index
                        ));
                    }
                };
                let mut values = Vec::new();
                let cubic = interpolation == GltfInterpolation::CubicSpline;
                if cubic {
                    if sampler.output().data_type() != gltf::accessor::DataType::F32
                        || sampler.output().sparse().is_some()
                    {
                        return Err(format!(
                            "glTF animation sampler {} has an unsupported cubic spline output",
                            index
                        ));
                    }
                    if let Some(raw) = gltf_accessor_f32s(sampler.output(), buffers) {
                        values = raw;
                    } else {
                        return Err(format!("glTF animation sampler {} is not readable", index));
                    }
                } else {
                    match output {
                        ReadOutputs::Translations(it) => {
                            for v in it {
                                values.extend_from_slice(&v);
                            }
                        }
                        ReadOutputs::Scales(it) => {
                            for v in it {
                                values.extend_from_slice(&v);
                            }
                        }
                        ReadOutputs::Rotations(rotations) => {
                            for q in rotations.into_f32() {
                                values.extend_from_slice(&q);
                            }
                        }
                        ReadOutputs::MorphTargetWeights(_) => unreachable!("handled above"),
                    }
                }
                let stride = values_per_key * if cubic { 3 } else { 1 };
                if values.len() != times.len() * stride {
                    return Err(format!(
                        "glTF animation sampler {} has mismatched input and output counts",
                        index
                    ));
                }
                samplers[index] = Some(GltfAnimationSampler {
                    times,
                    values,
                    component_count: values_per_key,
                    interpolation,
                });
            }
            let target = channel.target();
            channels.push(GltfAnimationChannel {
                sampler: index,
                node: nodes[target.node().index()],
                path: gltf_animation_path(target.property()),
            });
        }
        // Samplers that no channel references are dropped and channel indices
        // are remapped to the compacted list.
        let mut samplers_out = Vec::new();
        let mut remap = vec![usize::MAX; samplers.len()];
        for (slot, sampler) in samplers.into_iter().enumerate() {
            if let Some(sampler) = sampler {
                remap[slot] = samplers_out.len();
                samplers_out.push(sampler);
            }
        }
        for channel in &mut channels {
            channel.sampler = remap[channel.sampler];
        }
        let name = animation
            .name()
            .map(str::to_string)
            .unwrap_or_else(|| format!("gltf_animation_{}", animation.index()));
        out.push(GltfAnimationClip {
            name,
            channels,
            samplers: samplers_out,
        });
    }
    Ok(out)
}

#[cfg(feature = "format-gltf")]
fn gltf_accessor_f32s(accessor: gltf::Accessor<'_>, buffers: &[Vec<u8>]) -> Option<Vec<f32>> {
    let view = accessor.view()?;
    let data = buffers.get(view.buffer().index())?;
    let item = accessor.size();
    let start = view.offset() + accessor.offset();
    let end = start.checked_add(accessor.count().checked_mul(item)?)?;
    let bytes = data.get(start..end)?;
    Some(
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
    )
}

/// Samples the output of one glTF animation sampler at a keyframe time.
///
/// Returns `None` for a sampler with no keys, non-finite times, or a
/// `values` length that disagrees with `times`.
#[cfg(feature = "format-gltf")]
fn gltf_sample_sampler(
    sampler: &GltfAnimationSampler,
    time: f32,
    interpolation: GltfInterpolation,
) -> Option<Vec<f32>> {
    let n = sampler.times.len();
    if n == 0 || !time.is_finite() || sampler.times.iter().any(|t| !t.is_finite()) {
        return None;
    }
    let stride = match interpolation {
        GltfInterpolation::CubicSpline => 3 * sampler.component_count,
        _ => sampler.component_count,
    };
    let values = &sampler.values;
    if sampler.component_count == 0
        || values.len() != n * stride
        || values.iter().any(|v| !v.is_finite())
    {
        return None;
    }
    let key = |i: usize| -> &[f32] {
        let start = i * stride;
        &values[start..start + stride]
    };
    let value_of = |k: &[f32]| k[stride - sampler.component_count..].to_vec();
    if n == 1 || time <= sampler.times[0] {
        return Some(value_of(key(0)));
    }
    if time >= sampler.times[n - 1] {
        return Some(value_of(key(n - 1)));
    }
    let upper = sampler.times.partition_point(|&t| t < time);
    let (a, b) = (upper - 1, upper);
    if interpolation == GltfInterpolation::Step {
        return Some(value_of(key(a)));
    }
    let span = sampler.times[b] - sampler.times[a];
    if !(span > 0.0) {
        return Some(value_of(key(a)));
    }
    let t = ((time - sampler.times[a]) / span).clamp(0.0, 1.0);
    let ka = key(a);
    let kb = key(b);
    if interpolation == GltfInterpolation::CubicSpline {
        let c = sampler.component_count;
        let mut out = Vec::with_capacity(c);
        for j in 0..c {
            let v0 = ka[c + j];
            let v1 = kb[c + j];
            let m0 = ka[2 * c + j] * span;
            let m1 = kb[j] * span;
            let t2 = t * t;
            let t3 = t2 * t;
            out.push(
                (2.0 * t3 - 3.0 * t2 + 1.0) * v0
                    + (t3 - 2.0 * t2 + t) * m0
                    + (-2.0 * t3 + 3.0 * t2) * v1
                    + (t3 - t2) * m1,
            );
        }
        return Some(out);
    }
    let mut out = Vec::with_capacity(sampler.component_count);
    for j in 0..sampler.component_count {
        let v0 = ka[j];
        let v1 = kb[j];
        out.push(v0 + (v1 - v0) * t);
    }
    Some(out)
}

/// Plays back the animation clips of an imported glTF asset.
///
/// The player samples one clip at a time and writes the evaluated local
/// translation, rotation, and scale into the [`crate::scenegraph::SceneGraph`]
/// nodes the channels target. Channels whose target node is `None`, or whose
/// sampler is malformed, are skipped. Cubic-spline channels are evaluated with
/// Hermite interpolation; morph-weight channels are never present.
#[cfg(feature = "format-gltf")]
#[derive(Clone, Debug)]
pub struct GltfAnimationPlayer {
    clips: Vec<GltfAnimationClip>,
    selected: Option<usize>,
    time: f32,
    speed: f32,
    looping: bool,
    finished: bool,
}

#[cfg(feature = "format-gltf")]
impl GltfAnimationPlayer {
    /// Create a player over `model.animations`, starting on the first clip.
    pub fn new(model: &GltfModel) -> Self {
        Self::from_clips(model.animations.clone())
    }

    /// Create a player over the given clips, starting on the first clip.
    pub fn from_clips(clips: Vec<GltfAnimationClip>) -> Self {
        let selected = if clips.is_empty() { None } else { Some(0) };
        Self {
            clips,
            selected,
            time: 0.0,
            speed: 1.0,
            looping: true,
            finished: false,
        }
    }

    /// Names of the available clips, in asset order.
    pub fn clip_names(&self) -> Vec<&str> {
        self.clips.iter().map(|c| c.name.as_str()).collect()
    }

    /// Name of the selected clip, or `None` when the asset has no clips.
    pub fn current_clip(&self) -> Option<&str> {
        self.selected.map(|i| self.clips[i].name.as_str())
    }

    /// Select the clip with the given name and rewind to its start.
    ///
    /// Returns `false` and keeps the current selection when there is no such
    /// clip.
    pub fn select_clip(&mut self, name: &str) -> bool {
        match self.clips.iter().position(|c| c.name == name) {
            Some(i) => {
                self.selected = Some(i);
                self.time = 0.0;
                self.finished = false;
                true
            }
            None => false,
        }
    }

    /// Select the clip at `index` and rewind to its start.
    ///
    /// Returns `false` and keeps the current selection when `index` is out of
    /// range.
    pub fn select_clip_index(&mut self, index: usize) -> bool {
        if index < self.clips.len() {
            self.selected = Some(index);
            self.time = 0.0;
            self.finished = false;
            true
        } else {
            false
        }
    }

    /// Playback speed multiplier. Negative values are accepted but rewind to the
    /// start and finish the clip; reverse playback is not supported.
    pub fn speed(&self) -> f32 {
        self.speed
    }

    /// Set the playback speed multiplier. Non-finite or zero values are ignored.
    /// Negative values do not play the clip in reverse; see [`Self::speed`].
    pub fn set_speed(&mut self, speed: f32) {
        if speed.is_finite() && speed != 0.0 {
            self.speed = speed;
        }
    }

    /// Whether playback wraps to the start at the end of the clip.
    pub fn looping(&self) -> bool {
        self.looping
    }

    /// Set whether playback wraps to the start at the end of the clip.
    pub fn set_looping(&mut self, looping: bool) {
        self.looping = looping;
    }

    /// Current playback time within the selected clip, in seconds.
    pub fn time(&self) -> f32 {
        self.time
    }

    /// Jump to `time` within the selected clip, clamped to its duration.
    /// Non-finite values are ignored.
    pub fn seek(&mut self, time: f32) {
        if !time.is_finite() {
            return;
        }
        let end = self.clip_end().unwrap_or(0.0);
        self.time = time.clamp(0.0, end);
        self.finished = self.time >= end;
    }

    /// Whether a non-looping clip has reached its end.
    pub fn is_finished(&self) -> bool {
        self.finished
    }

    /// Duration of the selected clip in seconds: the latest keyframe time
    /// across its samplers, or `None` when no clip is selected.
    pub fn duration(&self) -> Option<f32> {
        let clip = self.clips.get(self.selected?)?;
        clip.samplers
            .iter()
            .flat_map(|s| s.times.last())
            .copied()
            .filter(|t| t.is_finite())
            .fold(None, |acc: Option<f32>, t| {
                Some(acc.map_or(t, |a| a.max(t)))
            })
    }

    fn clip_end(&self) -> Option<f32> {
        self.duration()
    }

    /// Advance playback by `delta` seconds scaled by the speed.
    ///
    /// A looping clip wraps around; a non-looping clip stops at its end and
    /// `is_finished` becomes true. Non-finite `delta` is ignored. Nothing
    /// happens when no clip is selected.
    pub fn update(&mut self, delta: f32) {
        if !delta.is_finite() || self.selected.is_none() || self.finished {
            return;
        }
        let end = self.clip_end().unwrap_or(0.0);
        self.time += delta * self.speed;
        if self.time > end || self.time < 0.0 {
            if self.looping && end > 0.0 {
                self.time = self.time.rem_euclid(end);
            } else {
                self.time = self.time.clamp(0.0, end);
                self.finished = true;
            }
        }
    }

    /// Apply the evaluated transforms of the selected clip at the current
    /// time to the node hierarchy.
    ///
    /// Returns the number of channels applied. A channel is skipped when its
    /// target node is absent from the graph or its sampler cannot be sampled.
    pub fn apply(&self, graph: &mut crate::scenegraph::SceneGraph) -> usize {
        let Some(clip) = self.clips.get(self.selected.unwrap_or(usize::MAX)) else {
            return 0;
        };
        let mut applied = 0;
        for channel in &clip.channels {
            let Some(node_id) = channel.node else {
                continue;
            };
            let Some(sampler) = clip.samplers.get(channel.sampler) else {
                continue;
            };
            if graph.node(node_id).is_none() {
                continue;
            }
            let path = match channel.path {
                GltfAnimationPath::Translation => 0,
                GltfAnimationPath::Rotation => 1,
                GltfAnimationPath::Scale => 2,
                GltfAnimationPath::Weights => continue,
            };
            let expected = if path == 1 { 4 } else { 3 };
            if sampler.component_count != expected {
                continue;
            }
            let Some(v) = gltf_sample_sampler(sampler, self.time, sampler.interpolation) else {
                continue;
            };
            let current = graph.node(node_id).expect("checked above");
            let mut translation = current.local_translation;
            let mut rotation = current.local_rotation;
            let mut scale = current.local_scale;
            match path {
                0 => translation = glam::Vec3::new(v[0], v[1], v[2]),
                1 => {
                    rotation = normalize_quat(glam::Quat::from_xyzw(v[0], v[1], v[2], v[3]));
                }
                _ => scale = glam::Vec3::new(v[0], v[1], v[2]),
            }
            graph.set_local_trs(node_id, translation, rotation, scale);
            applied += 1;
        }
        applied
    }
}

#[cfg(feature = "format-gltf")]
fn normalize_quat(q: glam::Quat) -> glam::Quat {
    let len = q.length();
    if len.is_finite() && len > 1e-6 {
        q / len
    } else {
        glam::Quat::IDENTITY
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
    let payload: String = payload.chars().filter(|c| !c.is_whitespace()).collect();
    let alphabet = |c: u8| match c {
        b'A'..=b'Z' => Some(c - b'A'),
        b'a'..=b'z' => Some(c - b'a' + 26),
        b'0'..=b'9' => Some(c - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    };
    if header.ends_with(";base64") {
        let mut out = Vec::with_capacity(payload.len() / 4 * 3);
        let mut chunk = [0u8; 4];
        for group in payload.as_bytes().chunks(4) {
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
        let bytes = payload.as_bytes();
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
fn read_gltf_skins(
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

#[cfg(feature = "format-gltf")]
fn read_gltf_primitive(
    primitive: &gltf::Primitive,
    buffers: &[Vec<u8>],
    skin_info: Option<(usize, usize)>,
    mesh_node: Option<usize>,
) -> Result<Option<(Vec<crate::common::Vertex8f32>, Vec<u32>, Option<GltfMeshSkin>)>, String> {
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
        Some(gltf::mesh::util::ReadTexCoords::F32(coords)) => coords.collect(),
        _ => vec![[0.0; 2]; positions.len()],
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

    let mut vertices = Vec::with_capacity(positions.len());
    for i in 0..positions.len() {
        vertices.push(Vertex8f32 {
            position: positions[i],
            normal: normals[i],
            texcoord: texcoords[i],
        });
    }
    Ok(Some((vertices, indices, mesh_skin)))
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
        skin_joint_counts: &[usize],
    ) -> Result<(), String> {
        let mut out = SceneGraphNode::new(gltf_node_name(&node));
        gltf_node_transform(&node, &mut out);
        let node_id = graph.add_child(parent_id, out);
        nodes[node.index()] = Some(node_id);
        let skin_info = node.skin().and_then(|s| {
            let idx = s.index();
            skin_joint_counts.get(idx).map(|&count| (idx, count))
        });
        for primitive in node.mesh().into_iter().flat_map(|mesh| mesh.primitives()) {
            let Some((vertices, indices, mesh_skin)) =
                read_gltf_primitive(&primitive, buffers, skin_info, Some(node_id))?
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
                        flags[child.index()] = true;
                    }
                }
                flags
            };
            doc.nodes().filter(|n| !has_parent[n.index()]).collect()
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

/// Summary metadata extracted from a binary FBX 7.4+ asset.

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
        lods: Vec::new(),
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
                lods: Vec::new(),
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
