// Copyright (C) 2016-2026 Chris Liebert
// glTF 2.0 animation clip import, keyframe sampling, blending, layers, crossfades, and playback.

use std::collections::{BTreeMap, BTreeSet};

use super::GltfModel;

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
pub(super) fn gltf_animation_path(path: gltf::animation::Property) -> GltfAnimationPath {
    use gltf::animation::Property;
    match path {
        Property::Translation => GltfAnimationPath::Translation,
        Property::Rotation => GltfAnimationPath::Rotation,
        Property::Scale => GltfAnimationPath::Scale,
        Property::MorphTargetWeights => GltfAnimationPath::Weights,
    }
}

#[cfg(feature = "format-gltf")]
pub(super) fn read_gltf_animations(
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
                if times.windows(2).any(|w| !(w[0] <= w[1])) {
                    return Err(format!(
                        "glTF animation sampler {} has non-monotonic keyframe times",
                        index
                    ));
                }
                let output = reader
                    .read_outputs()
                    .ok_or_else(|| format!("glTF animation sampler {} is not readable", index))?;
                let cubic = interpolation == GltfInterpolation::CubicSpline;
                let values_per_key = match output {
                    ReadOutputs::Translations(_) | ReadOutputs::Scales(_) => 3,
                    ReadOutputs::Rotations(_) => 4,
                    ReadOutputs::MorphTargetWeights(_) => {
                        let total = sampler.output().count();
                        let denom = times.len().checked_mul(if cubic { 3 } else { 1 }).unwrap_or(0);
                        if denom == 0 || total == 0 || total % denom != 0 {
                            return Err(format!(
                                "glTF animation sampler {} has invalid morph weight output count ({} for {} keys)",
                                index,
                                total,
                                times.len()
                            ));
                        }
                        total / denom
                    }
                };
                let mut values = Vec::new();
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
                        ReadOutputs::MorphTargetWeights(weights) => {
                            for w in weights.into_f32() {
                                values.push(w);
                            }
                        }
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
            let node = nodes.get(target.node().index()).copied().flatten();
            channels.push(GltfAnimationChannel {
                sampler: index,
                node,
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
    let count = accessor.count();
    let start = view.offset().checked_add(accessor.offset())?;
    if count == 0 {
        return Some(Vec::new());
    }
    let stride = view.stride().unwrap_or(item);
    if stride < item {
        return None;
    }
    let end = start
        .checked_add((count - 1).checked_mul(stride)?)?
        .checked_add(item)?;
    let bytes = data.get(start..end)?;
    let mut out = Vec::with_capacity(count.checked_mul(item / 4)?);
    for i in 0..count {
        let base = i * stride;
        let elem = bytes.get(base..base + item)?;
        for c in elem.chunks_exact(4) {
            out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        }
    }
    Some(out)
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
    if n == 0 || !time.is_finite() {
        return None;
    }
    let stride = match interpolation {
        GltfInterpolation::CubicSpline => 3 * sampler.component_count,
        _ => sampler.component_count,
    };
    let values = &sampler.values;
    if sampler.component_count == 0 || values.len() != n * stride {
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
    if upper == 0 {
        return Some(value_of(key(0)));
    }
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

/// Quaternion interpolation mode used when blending animation poses.
#[cfg(feature = "format-gltf")]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RotationBlendMode {
    /// Shortest-path normalized spherical linear interpolation.
    #[default]
    Slerp,
    /// Shortest-path normalized linear interpolation.
    Nlerp,
}

/// How an [`AnimationLayer`] combines its pose with lower layers.
#[cfg(feature = "format-gltf")]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AnimationBlendMode {
    /// Interpolates from the accumulated pose toward the layer pose by `weight`.
    #[default]
    Override,
    /// Adds the delta relative to `reference_time` onto the accumulated pose scaled by `weight`.
    Additive,
}

/// Local translation, rotation, and scale tuple used by animation blending helpers.
#[cfg(feature = "format-gltf")]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrsTransform {
    pub translation: glam::Vec3,
    pub rotation: glam::Quat,
    pub scale: glam::Vec3,
}

#[cfg(feature = "format-gltf")]
impl Default for TrsTransform {
    fn default() -> Self {
        Self {
            translation: glam::Vec3::ZERO,
            rotation: glam::Quat::IDENTITY,
            scale: glam::Vec3::ONE,
        }
    }
}

#[cfg(feature = "format-gltf")]
impl TrsTransform {
    /// Create a TRS transform from components, normalizing `rotation`.
    pub fn new(translation: glam::Vec3, rotation: glam::Quat, scale: glam::Vec3) -> Self {
        Self {
            translation,
            rotation: normalize_quat(rotation),
            scale,
        }
    }

    /// Snapshot the local TRS of a [`crate::scenegraph::SceneGraphNode`].
    pub fn from_node(node: &crate::scenegraph::SceneGraphNode) -> Self {
        Self::new(node.local_translation, node.local_rotation, node.local_scale)
    }
}

/// Shortest-path normalized linear interpolation between two quaternions.
///
/// Flips `b` when `a.dot(b) < 0.0` so antipodal quaternions take the shortest
/// arc instead of spinning 360 degrees.
#[cfg(feature = "format-gltf")]
pub fn nlerp_quat(a: glam::Quat, b: glam::Quat, t: f32) -> glam::Quat {
    let w = if t.is_finite() {
        t.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let qa = normalize_quat(a);
    let mut qb = normalize_quat(b);
    if qa.dot(qb) < 0.0 {
        qb = -qb;
    }
    normalize_quat(glam::Quat::from_xyzw(
        qa.x + (qb.x - qa.x) * w,
        qa.y + (qb.y - qa.y) * w,
        qa.z + (qb.z - qa.z) * w,
        qa.w + (qb.w - qa.w) * w,
    ))
}

/// Shortest-path normalized spherical linear interpolation between two quaternions.
///
/// Falls back to [`nlerp_quat`] when the inputs are nearly collinear.
#[cfg(feature = "format-gltf")]
pub fn slerp_quat(a: glam::Quat, b: glam::Quat, t: f32) -> glam::Quat {
    let w = if t.is_finite() {
        t.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let qa = normalize_quat(a);
    let mut qb = normalize_quat(b);
    let mut dot = qa.dot(qb);
    if dot < 0.0 {
        qb = -qb;
        dot = -dot;
    }
    dot = dot.clamp(0.0, 1.0);
    if dot > 0.9995 {
        return nlerp_quat(qa, qb, w);
    }
    let theta_0 = dot.acos();
    let theta = theta_0 * w;
    let sin_theta = theta.sin();
    let sin_theta_0 = theta_0.sin();
    if sin_theta_0.abs() < 1e-6 {
        return nlerp_quat(qa, qb, w);
    }
    let s0 = (theta_0 - theta).sin() / sin_theta_0;
    let s1 = sin_theta / sin_theta_0;
    normalize_quat(glam::Quat::from_xyzw(
        qa.x * s0 + qb.x * s1,
        qa.y * s0 + qb.y * s1,
        qa.z * s0 + qb.z * s1,
        qa.w * s0 + qb.w * s1,
    ))
}

/// Blend two [`TrsTransform`] poses with `weight` in `[0.0, 1.0]` using shortest-path slerp.
#[cfg(feature = "format-gltf")]
pub fn blend_trs(a: TrsTransform, b: TrsTransform, weight: f32) -> TrsTransform {
    blend_trs_with_mode(a, b, weight, RotationBlendMode::Slerp)
}

/// Blend two [`TrsTransform`] poses using the specified [`RotationBlendMode`].
#[cfg(feature = "format-gltf")]
pub fn blend_trs_with_mode(
    a: TrsTransform,
    b: TrsTransform,
    weight: f32,
    rotation_mode: RotationBlendMode,
) -> TrsTransform {
    let w = if weight.is_finite() {
        weight.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let rotation = match rotation_mode {
        RotationBlendMode::Slerp => slerp_quat(a.rotation, b.rotation, w),
        RotationBlendMode::Nlerp => nlerp_quat(a.rotation, b.rotation, w),
    };
    TrsTransform {
        translation: a.translation.lerp(b.translation, w),
        rotation,
        scale: a.scale.lerp(b.scale, w),
    }
}

/// Apply an additive TRS pose delta (measured relative to `ref_pose`) onto `base`.
#[cfg(feature = "format-gltf")]
pub fn blend_trs_additive(
    base: TrsTransform,
    delta: TrsTransform,
    ref_pose: TrsTransform,
    weight: f32,
) -> TrsTransform {
    let w = if weight.is_finite() {
        weight.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let translation = base.translation + (delta.translation - ref_pose.translation) * w;
    let delta_rot = normalize_quat(delta.rotation * normalize_quat(ref_pose.rotation).conjugate());
    let scaled_rot = slerp_quat(glam::Quat::IDENTITY, delta_rot, w);
    let rotation = normalize_quat(scaled_rot * normalize_quat(base.rotation));
    let scale = base.scale + (delta.scale - ref_pose.scale) * w;
    TrsTransform {
        translation,
        rotation,
        scale,
    }
}

/// Additional weighted or additive animation layer evaluated after the base clip/crossfade.
#[cfg(feature = "format-gltf")]
#[derive(Clone, Debug, PartialEq)]
pub struct AnimationLayer {
    pub clip_index: usize,
    pub weight: f32,
    pub time: f32,
    pub speed: f32,
    pub looping: bool,
    pub finished: bool,
    pub mode: AnimationBlendMode,
    /// Reference clip time used when `mode == AnimationBlendMode::Additive`.
    pub reference_time: f32,
    /// Optional set of `SceneGraph` node ids this layer is allowed to affect.
    /// `None` affects all nodes targeted by the clip.
    pub mask: Option<BTreeSet<usize>>,
}

#[cfg(feature = "format-gltf")]
impl AnimationLayer {
    /// Create a new animation layer with default looping, speed 1.0, and no mask.
    pub fn new(clip_index: usize, weight: f32, mode: AnimationBlendMode) -> Self {
        let clamped_w = if weight.is_finite() {
            weight.clamp(0.0, 1.0)
        } else {
            0.0
        };
        Self {
            clip_index,
            weight: clamped_w,
            time: 0.0,
            speed: 1.0,
            looping: true,
            finished: false,
            mode,
            reference_time: 0.0,
            mask: None,
        }
    }

    /// Restrict this layer to the given `SceneGraph` node ids.
    pub fn with_mask(mut self, nodes: impl IntoIterator<Item = usize>) -> Self {
        self.mask = Some(nodes.into_iter().collect());
        self
    }

    /// Restrict this layer using a dense boolean slice indexed by `SceneGraph` node id.
    pub fn with_mask_slice(mut self, bool_mask: &[bool]) -> Self {
        self.mask = Some(
            bool_mask
                .iter()
                .enumerate()
                .filter_map(|(id, &enabled)| enabled.then_some(id))
                .collect(),
        );
        self
    }

    /// Set the reference clip time for additive layers.
    pub fn with_reference_time(mut self, reference_time: f32) -> Self {
        if reference_time.is_finite() && reference_time >= 0.0 {
            self.reference_time = reference_time;
        }
        self
    }

    /// Set whether this layer loops at the end of its clip.
    pub fn with_looping(mut self, looping: bool) -> Self {
        self.looping = looping;
        self
    }

    /// Set the playback speed multiplier for this layer.
    pub fn with_speed(mut self, speed: f32) -> Self {
        if speed.is_finite() && speed != 0.0 {
            self.speed = speed;
        }
        self
    }

    /// Returns true if this layer is allowed to affect `node_id`.
    pub fn allows_node(&self, node_id: usize) -> bool {
        self.mask.as_ref().is_none_or(|m| m.contains(&node_id))
    }
}

/// Active timed crossfade transition between two animation clips.
#[cfg(feature = "format-gltf")]
#[derive(Clone, Debug, PartialEq)]
pub struct AnimationCrossfade {
    pub from_clip: usize,
    pub from_time: f32,
    pub from_looping: bool,
    pub from_speed: f32,
    pub to_clip: usize,
    pub to_time: f32,
    pub to_looping: bool,
    pub duration: f32,
    pub elapsed: f32,
}

#[cfg(feature = "format-gltf")]
impl AnimationCrossfade {
    /// Normalized transition progress in `[0.0, 1.0]`.
    pub fn progress(&self) -> f32 {
        if self.duration > 0.0 && self.duration.is_finite() {
            (self.elapsed / self.duration).clamp(0.0, 1.0)
        } else {
            1.0
        }
    }
}

#[cfg(feature = "format-gltf")]
fn clip_duration(clip: &GltfAnimationClip) -> Option<f32> {
    clip.samplers
        .iter()
        .flat_map(|s| s.times.last())
        .copied()
        .filter(|t| t.is_finite())
        .fold(None, |acc: Option<f32>, t| {
            Some(acc.map_or(t, |a| a.max(t)))
        })
}

#[cfg(feature = "format-gltf")]
fn advance_clip_time(time: f32, delta: f32, speed: f32, looping: bool, end: f32) -> (f32, bool) {
    let mut next = time + delta * speed;
    if next > end || next < 0.0 {
        if looping && end > 0.0 {
            next = next.rem_euclid(end);
            (next, false)
        } else {
            (next.clamp(0.0, end), true)
        }
    } else {
        (next, false)
    }
}

#[cfg(feature = "format-gltf")]
fn sample_clip_into_map(
    clip: &GltfAnimationClip,
    time: f32,
    graph: &crate::scenegraph::SceneGraph,
    mask: Option<&BTreeSet<usize>>,
    out: &mut BTreeMap<usize, TrsTransform>,
) -> usize {
    let mut sampled_channels = 0;
    for channel in &clip.channels {
        let Some(node_id) = channel.node else {
            continue;
        };
        if mask.is_some_and(|m| !m.contains(&node_id)) {
            continue;
        }
        let Some(sampler) = clip.samplers.get(channel.sampler) else {
            continue;
        };
        let Some(node) = graph.node(node_id) else {
            continue;
        };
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
        let Some(v) = gltf_sample_sampler(sampler, time, sampler.interpolation) else {
            continue;
        };
        let entry = out
            .entry(node_id)
            .or_insert_with(|| TrsTransform::from_node(node));
        match path {
            0 => entry.translation = glam::Vec3::new(v[0], v[1], v[2]),
            1 => entry.rotation = normalize_quat(glam::Quat::from_xyzw(v[0], v[1], v[2], v[3])),
            _ => entry.scale = glam::Vec3::new(v[0], v[1], v[2]),
        }
        sampled_channels += 1;
    }
    sampled_channels
}

#[cfg(feature = "format-gltf")]
fn sample_morph_weights_into_map(
    clip: &GltfAnimationClip,
    time: f32,
    mask: Option<&BTreeSet<usize>>,
    out: &mut BTreeMap<usize, Vec<f32>>,
) {
    for channel in &clip.channels {
        if channel.path != GltfAnimationPath::Weights {
            continue;
        }
        let Some(node_id) = channel.node else {
            continue;
        };
        if mask.is_some_and(|m| !m.contains(&node_id)) {
            continue;
        }
        let Some(sampler) = clip.samplers.get(channel.sampler) else {
            continue;
        };
        if let Some(w) = gltf_sample_sampler(sampler, time, sampler.interpolation) {
            out.insert(node_id, w);
        }
    }
}

/// Plays back the animation clips of an imported glTF asset.
///
/// The player samples one primary clip (with optional timed crossfade and
/// additional weighted/additive masked layers) and writes the evaluated local
/// translation, rotation, and scale into the [`crate::scenegraph::SceneGraph`]
/// nodes the channels target. Morph target weight channels can be queried via
/// [`Self::evaluate_morph_weights`] or overridden via [`Self::set_morph_weights`].
/// Channels whose target node is `None`, or whose sampler is malformed, are
/// skipped. Cubic-spline channels are evaluated with Hermite interpolation.
#[cfg(feature = "format-gltf")]
#[derive(Clone, Debug)]
pub struct GltfAnimationPlayer {
    clips: Vec<GltfAnimationClip>,
    selected: Option<usize>,
    time: f32,
    speed: f32,
    looping: bool,
    finished: bool,
    crossfade: Option<AnimationCrossfade>,
    layers: Vec<AnimationLayer>,
    rotation_blend_mode: RotationBlendMode,
    morph_weights: BTreeMap<usize, Vec<f32>>,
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
            crossfade: None,
            layers: Vec::new(),
            rotation_blend_mode: RotationBlendMode::Slerp,
            morph_weights: BTreeMap::new(),
        }
    }

    /// Override runtime morph target weights for a `SceneGraph` node (`B-158`).
    pub fn set_morph_weights(&mut self, node_id: usize, weights: Vec<f32>) {
        self.morph_weights.insert(node_id, weights);
    }

    /// Return manual morph target weights set for `node_id`, if any (`B-158`).
    pub fn morph_weights(&self, node_id: usize) -> Option<&[f32]> {
        self.morph_weights.get(&node_id).map(Vec::as_slice)
    }

    /// Clear all manual morph target weight overrides (`B-158`).
    pub fn clear_morph_weights(&mut self) {
        self.morph_weights.clear();
    }

    /// Evaluate morph target weight channels across the active clip, crossfade,
    /// and layers, overlaid with any manual overrides set via [`Self::set_morph_weights`] (`B-158`).
    pub fn evaluate_morph_weights(&self) -> BTreeMap<usize, Vec<f32>> {
        let mut accumulated: BTreeMap<usize, Vec<f32>> = self.morph_weights.clone();
        if let Some(ref cf) = self.crossfade {
            let mut from_w = BTreeMap::new();
            let mut to_w = BTreeMap::new();
            if let Some(c_from) = self.clips.get(cf.from_clip) {
                sample_morph_weights_into_map(c_from, cf.from_time, None, &mut from_w);
            }
            if let Some(c_to) = self.clips.get(cf.to_clip) {
                sample_morph_weights_into_map(c_to, cf.to_time, None, &mut to_w);
            }
            let alpha = cf.progress();
            let nodes: BTreeSet<usize> = from_w.keys().chain(to_w.keys()).copied().collect();
            for node_id in nodes {
                let len = from_w
                    .get(&node_id)
                    .map(Vec::len)
                    .unwrap_or(0)
                    .max(to_w.get(&node_id).map(Vec::len).unwrap_or(0));
                let mut blended = Vec::with_capacity(len);
                let a = from_w.get(&node_id);
                let b = to_w.get(&node_id);
                for i in 0..len {
                    let va = a.and_then(|v| v.get(i)).copied().unwrap_or(0.0);
                    let vb = b.and_then(|v| v.get(i)).copied().unwrap_or(0.0);
                    blended.push(va + (vb - va) * alpha);
                }
                accumulated.insert(node_id, blended);
            }
        } else if let Some(clip) = self.clips.get(self.selected.unwrap_or(usize::MAX)) {
            sample_morph_weights_into_map(clip, self.time, None, &mut accumulated);
        }

        for layer in &self.layers {
            if layer.weight <= 0.0 {
                continue;
            }
            let Some(clip) = self.clips.get(layer.clip_index) else {
                continue;
            };
            let mut layer_w = BTreeMap::new();
            sample_morph_weights_into_map(clip, layer.time, layer.mask.as_ref(), &mut layer_w);
            match layer.mode {
                AnimationBlendMode::Override => {
                    for (node_id, target) in layer_w {
                        let base = accumulated.entry(node_id).or_default();
                        if base.len() < target.len() {
                            base.resize(target.len(), 0.0);
                        }
                        for (b, &t) in base.iter_mut().zip(target.iter()) {
                            *b += (t - *b) * layer.weight;
                        }
                    }
                }
                AnimationBlendMode::Additive => {
                    let mut ref_w = BTreeMap::new();
                    sample_morph_weights_into_map(
                        clip,
                        layer.reference_time,
                        layer.mask.as_ref(),
                        &mut ref_w,
                    );
                    for (node_id, delta) in layer_w {
                        let base = accumulated.entry(node_id).or_default();
                        if base.len() < delta.len() {
                            base.resize(delta.len(), 0.0);
                        }
                        let ref_vals = ref_w.get(&node_id);
                        for (i, (b, &d)) in base.iter_mut().zip(delta.iter()).enumerate() {
                            let r = ref_vals.and_then(|v| v.get(i)).copied().unwrap_or(0.0);
                            *b += (d - r) * layer.weight;
                        }
                    }
                }
            }
        }
        accumulated
    }

    /// Names of the available clips, in asset order.
    pub fn clip_names(&self) -> Vec<&str> {
        self.clips.iter().map(|c| c.name.as_str()).collect()
    }

    /// Name of the selected clip, or `None` when the asset has no clips.
    pub fn current_clip(&self) -> Option<&str> {
        self.selected.map(|i| self.clips[i].name.as_str())
    }

    /// Index of the selected clip, or `None` when no clip is selected.
    pub fn current_clip_index(&self) -> Option<usize> {
        self.selected
    }

    /// Select the clip with the given name and rewind to its start.
    ///
    /// Cancels any active crossfade. Returns `false` and keeps the current
    /// selection when there is no such clip.
    pub fn select_clip(&mut self, name: &str) -> bool {
        match self.clips.iter().position(|c| c.name == name) {
            Some(i) => {
                self.selected = Some(i);
                self.time = 0.0;
                self.finished = false;
                self.crossfade = None;
                true
            }
            None => false,
        }
    }

    /// Select the clip at `index` and rewind to its start.
    ///
    /// Cancels any active crossfade. Returns `false` and keeps the current
    /// selection when `index` is out of range.
    pub fn select_clip_index(&mut self, index: usize) -> bool {
        if index < self.clips.len() {
            self.selected = Some(index);
            self.time = 0.0;
            self.finished = false;
            self.crossfade = None;
            true
        } else {
            false
        }
    }

    /// Quaternion interpolation mode used when blending clips or layers.
    pub fn rotation_blend_mode(&self) -> RotationBlendMode {
        self.rotation_blend_mode
    }

    /// Set the quaternion interpolation mode used when blending clips or layers.
    pub fn set_rotation_blend_mode(&mut self, mode: RotationBlendMode) {
        self.rotation_blend_mode = mode;
    }

    /// Start a timed crossfade transition from the current clip to `clip_index`.
    ///
    /// If `duration <= 0.0` or no clip is currently selected, switches
    /// immediately. Returns `false` when `clip_index` is out of range or
    /// `duration` is non-finite.
    pub fn crossfade_to(&mut self, clip_index: usize, duration: f32, looping: bool) -> bool {
        if clip_index >= self.clips.len() || !duration.is_finite() {
            return false;
        }
        let Some(from_clip) = self.selected else {
            self.selected = Some(clip_index);
            self.time = 0.0;
            self.looping = looping;
            self.finished = false;
            self.crossfade = None;
            return true;
        };
        if duration <= 0.0 {
            self.selected = Some(clip_index);
            self.time = 0.0;
            self.looping = looping;
            self.finished = false;
            self.crossfade = None;
            return true;
        }
        self.crossfade = Some(AnimationCrossfade {
            from_clip,
            from_time: self.time,
            from_looping: self.looping,
            from_speed: self.speed,
            to_clip: clip_index,
            to_time: 0.0,
            to_looping: looping,
            duration,
            elapsed: 0.0,
        });
        true
    }

    /// Start a timed crossfade transition to the named clip.
    pub fn crossfade_to_name(&mut self, name: &str, duration: f32, looping: bool) -> bool {
        match self.clips.iter().position(|c| c.name == name) {
            Some(i) => self.crossfade_to(i, duration, looping),
            None => false,
        }
    }

    /// Returns true while a crossfade transition is in progress.
    pub fn is_crossfading(&self) -> bool {
        self.crossfade.is_some()
    }

    /// Returns the normalized progress `[0.0, 1.0]` of the active crossfade, or `0.0` if none.
    pub fn crossfade_progress(&self) -> f32 {
        self.crossfade
            .as_ref()
            .map(AnimationCrossfade::progress)
            .unwrap_or(0.0)
    }

    /// Cancel any active crossfade, keeping the current selected clip.
    pub fn cancel_crossfade(&mut self) {
        self.crossfade = None;
    }

    /// Add an animation layer evaluated after the primary clip/crossfade.
    ///
    /// Returns the index of the newly added layer.
    pub fn add_layer(&mut self, layer: AnimationLayer) -> usize {
        let idx = self.layers.len();
        self.layers.push(layer);
        idx
    }

    /// Set the blend weight (clamped to `[0.0, 1.0]`) of `layer_index`.
    pub fn set_layer_weight(&mut self, layer_index: usize, weight: f32) -> bool {
        if !weight.is_finite() {
            return false;
        }
        let Some(layer) = self.layers.get_mut(layer_index) else {
            return false;
        };
        layer.weight = weight.clamp(0.0, 1.0);
        true
    }

    /// Immutable slice of all animation layers.
    pub fn layers(&self) -> &[AnimationLayer] {
        &self.layers
    }

    /// Get a layer by index.
    pub fn layer(&self, layer_index: usize) -> Option<&AnimationLayer> {
        self.layers.get(layer_index)
    }

    /// Get a mutable reference to a layer by index.
    pub fn layer_mut(&mut self, layer_index: usize) -> Option<&mut AnimationLayer> {
        self.layers.get_mut(layer_index)
    }

    /// Remove and return the layer at `layer_index`.
    pub fn remove_layer(&mut self, layer_index: usize) -> Option<AnimationLayer> {
        if layer_index < self.layers.len() {
            Some(self.layers.remove(layer_index))
        } else {
            None
        }
    }

    /// Remove all animation layers.
    pub fn clear_layers(&mut self) {
        self.layers.clear();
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
        clip_duration(self.clips.get(self.selected?)?)
    }

    fn clip_end(&self) -> Option<f32> {
        self.duration()
    }

    /// Advance playback (primary clip, active crossfade, and all layers) by
    /// `delta` seconds scaled by speed.
    ///
    /// A looping clip wraps around; a non-looping clip stops at its end and
    /// `is_finished` becomes true. Non-finite `delta` is ignored.
    pub fn update(&mut self, delta: f32) {
        if !delta.is_finite() {
            return;
        }
        let mut completed_cf = None;
        if let Some(ref mut cf) = self.crossfade {
            let from_end = self
                .clips
                .get(cf.from_clip)
                .and_then(clip_duration)
                .unwrap_or(0.0);
            let to_end = self
                .clips
                .get(cf.to_clip)
                .and_then(clip_duration)
                .unwrap_or(0.0);
            cf.from_time =
                advance_clip_time(cf.from_time, delta, cf.from_speed, cf.from_looping, from_end).0;
            let (next_to, to_finished) =
                advance_clip_time(cf.to_time, delta, self.speed, cf.to_looping, to_end);
            cf.to_time = next_to;
            cf.elapsed += delta.max(0.0);
            self.time = cf.to_time;
            if cf.elapsed >= cf.duration {
                completed_cf = Some((cf.to_clip, cf.to_time, cf.to_looping, to_finished));
            }
        } else if self.selected.is_some() && !self.finished {
            let end = self.clip_end().unwrap_or(0.0);
            let (next_time, finished) =
                advance_clip_time(self.time, delta, self.speed, self.looping, end);
            self.time = next_time;
            self.finished = finished;
        }
        if let Some((to_clip, to_time, to_looping, to_finished)) = completed_cf {
            self.selected = Some(to_clip);
            self.time = to_time;
            self.looping = to_looping;
            self.finished = to_finished;
            self.crossfade = None;
        }
        for layer in &mut self.layers {
            if layer.finished {
                continue;
            }
            let Some(clip) = self.clips.get(layer.clip_index) else {
                continue;
            };
            let end = clip_duration(clip).unwrap_or(0.0);
            let (next_time, finished) =
                advance_clip_time(layer.time, delta, layer.speed, layer.looping, end);
            layer.time = next_time;
            layer.finished = finished;
        }
    }

    /// Evaluate and blend two clips at explicit times directly onto `graph`.
    ///
    /// Returns the number of graph nodes updated.
    pub fn blend_two_clips(
        &self,
        clip_a: usize,
        time_a: f32,
        clip_b: usize,
        time_b: f32,
        weight: f32,
        graph: &mut crate::scenegraph::SceneGraph,
    ) -> usize {
        let mut pose_a = BTreeMap::new();
        let mut pose_b = BTreeMap::new();
        if let Some(ca) = self.clips.get(clip_a) {
            sample_clip_into_map(ca, time_a, graph, None, &mut pose_a);
        }
        if let Some(cb) = self.clips.get(clip_b) {
            sample_clip_into_map(cb, time_b, graph, None, &mut pose_b);
        }
        let all_nodes: BTreeSet<usize> = pose_a.keys().chain(pose_b.keys()).copied().collect();
        let mut updated = 0;
        for node_id in all_nodes {
            let Some(node) = graph.node(node_id) else {
                continue;
            };
            let base = TrsTransform::from_node(node);
            let ta = pose_a.get(&node_id).copied().unwrap_or(base);
            let tb = pose_b.get(&node_id).copied().unwrap_or(base);
            let blended = blend_trs_with_mode(ta, tb, weight, self.rotation_blend_mode);
            graph.set_local_trs(node_id, blended.translation, blended.rotation, blended.scale);
            updated += 1;
        }
        updated
    }

    /// Apply the evaluated transforms of the selected clip (plus any active
    /// crossfade and animation layers) to the node hierarchy.
    ///
    /// Returns the number of channels/nodes applied. A channel is skipped when
    /// its target node is absent from the graph or its sampler cannot be sampled.
    pub fn apply(&self, graph: &mut crate::scenegraph::SceneGraph) -> usize {
        if self.crossfade.is_none() && self.layers.is_empty() {
            let Some(clip) = self.clips.get(self.selected.unwrap_or(usize::MAX)) else {
                return 0;
            };
            let mut pose = BTreeMap::new();
            let applied = sample_clip_into_map(clip, self.time, graph, None, &mut pose);
            for (node_id, trs) in pose {
                graph.set_local_trs(node_id, trs.translation, trs.rotation, trs.scale);
            }
            return applied;
        }

        let mut accumulated: BTreeMap<usize, TrsTransform> = BTreeMap::new();
        if let Some(ref cf) = self.crossfade {
            let mut pose_from = BTreeMap::new();
            let mut pose_to = BTreeMap::new();
            if let Some(c_from) = self.clips.get(cf.from_clip) {
                sample_clip_into_map(c_from, cf.from_time, graph, None, &mut pose_from);
            }
            if let Some(c_to) = self.clips.get(cf.to_clip) {
                sample_clip_into_map(c_to, cf.to_time, graph, None, &mut pose_to);
            }
            let w = cf.progress();
            let all_nodes: BTreeSet<usize> = pose_from
                .keys()
                .chain(pose_to.keys())
                .copied()
                .collect();
            for node_id in all_nodes {
                let Some(node) = graph.node(node_id) else {
                    continue;
                };
                let base = TrsTransform::from_node(node);
                let ta = pose_from.get(&node_id).copied().unwrap_or(base);
                let tb = pose_to.get(&node_id).copied().unwrap_or(base);
                accumulated.insert(
                    node_id,
                    blend_trs_with_mode(ta, tb, w, self.rotation_blend_mode),
                );
            }
        } else if let Some(clip) = self.clips.get(self.selected.unwrap_or(usize::MAX)) {
            sample_clip_into_map(clip, self.time, graph, None, &mut accumulated);
        }

        for layer in &self.layers {
            if layer.weight <= 0.0 {
                continue;
            }
            let Some(clip) = self.clips.get(layer.clip_index) else {
                continue;
            };
            let mut layer_pose = BTreeMap::new();
            sample_clip_into_map(clip, layer.time, graph, layer.mask.as_ref(), &mut layer_pose);
            match layer.mode {
                AnimationBlendMode::Override => {
                    for (node_id, target) in layer_pose {
                        let base = accumulated
                            .get(&node_id)
                            .copied()
                            .or_else(|| graph.node(node_id).map(TrsTransform::from_node))
                            .unwrap_or_default();
                        accumulated.insert(
                            node_id,
                            blend_trs_with_mode(base, target, layer.weight, self.rotation_blend_mode),
                        );
                    }
                }
                AnimationBlendMode::Additive => {
                    let mut ref_pose = BTreeMap::new();
                    sample_clip_into_map(
                        clip,
                        layer.reference_time,
                        graph,
                        layer.mask.as_ref(),
                        &mut ref_pose,
                    );
                    for (node_id, delta) in layer_pose {
                        let base = accumulated
                            .get(&node_id)
                            .copied()
                            .or_else(|| graph.node(node_id).map(TrsTransform::from_node))
                            .unwrap_or_default();
                        let reference = ref_pose.get(&node_id).copied().unwrap_or(base);
                        accumulated.insert(
                            node_id,
                            blend_trs_additive(base, delta, reference, layer.weight),
                        );
                    }
                }
            }
        }

        let applied = accumulated.len();
        for (node_id, trs) in accumulated {
            graph.set_local_trs(node_id, trs.translation, trs.rotation, trs.scale);
        }
        applied
    }
}

#[cfg(feature = "format-gltf")]
pub(super) fn normalize_quat(q: glam::Quat) -> glam::Quat {
    let len = q.length();
    if len.is_finite() && len > 1e-6 {
        q / len
    } else {
        glam::Quat::IDENTITY
    }
}

