// Copyright (C) 2016-2026 Chris Liebert
// glTF 2.0 animation clip import, keyframe sampling, and playback.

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
pub(super) fn normalize_quat(q: glam::Quat) -> glam::Quat {
    let len = q.length();
    if len.is_finite() && len > 1e-6 {
        q / len
    } else {
        glam::Quat::IDENTITY
    }
}

