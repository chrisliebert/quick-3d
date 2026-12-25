//! glTF node hierarchy import (`format-gltf` feature).
#![cfg(feature = "format-gltf")]

use glam::{Quat, Vec3};
use quick3d::formats::{
    load_gltf_file, load_gltf_slice, GltfAnimationChannel, GltfAnimationClip, GltfAnimationPath,
    GltfAnimationPlayer, GltfInterpolation, GltfModel,
};
use std::path::{Path, PathBuf};

/// Embedded data URI holding 9 f32 values (a unit triangle, z = 0).
const TRIANGLE_BUFFER: &str =
    "data:application/octet-stream;base64,AAAAAAAAAAAAAIA/AAAAAAAAAAAAAIA/AAAAAAAAAAAAAAAA";

/// Build a `.gltf` JSON document with one triangle mesh and the given nodes.
fn gltf_json(nodes: &str) -> String {
    format!(
        r#"{{
            "asset": {{ "version": "2.0" }},
            "buffers": [{{ "uri": "{}", "byteLength": 36 }}],
            "bufferViews": [{{ "buffer": 0, "byteOffset": 0, "byteLength": 36 }}],
            "accessors": [{{
                "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                "max": [1.0, 1.0, 0.0], "min": [0.0, 0.0, 0.0]
            }}],
            "meshes": [{{ "primitives": [{{ "attributes": {{ "POSITION": 0 }} }}] }}],
            "nodes": {},
            "scenes": [{{ "nodes": [0] }}],
            "scene": 0
        }}"#,
        TRIANGLE_BUFFER, nodes
    )
}

fn optional_fixture(name: &str) -> Option<PathBuf> {
    let path = Path::new("models").join("formats").join(name);
    path.is_file().then_some(path)
}

fn mesh_child_id(model: &GltfModel, node_id: usize) -> usize {
    let child = model.graph.node(node_id).unwrap().children[0];
    assert!(model.graph.node(child).unwrap().mesh_index.is_some());
    child
}

fn node(model: &GltfModel, name: &str) -> quick3d::scenegraph::SceneGraphNode {
    let id = model.graph.find_node(name).expect("named node");
    model.graph.node(id).expect("node").clone()
}

#[test]
fn decomposed_trs_nodes_form_a_parent_child_tree() {
    let json = gltf_json(
        r#"[
            { "name": "parent", "translation": [1.0, 2.0, 3.0], "children": [1, 2] },
            { "name": "child", "translation": [10.0, 0.0, 0.0], "rotation": [0.0, 0.0, 1.0, 0.0], "scale": [2.0, 2.0, 2.0], "mesh": 0 },
            { "name": "empty", "scale": [0.5, 1.0, 1.5] }
        ]"#,
    );
    let model = load_gltf_slice(json.as_bytes()).expect("hierarchy should import");

    let root = model.graph.find_node("gltf_root").expect("gltf_root");
    let parent = model.graph.find_node("parent").expect("parent");
    let child = model.graph.find_node("child").expect("child");
    let empty = model.graph.find_node("empty").expect("empty");
    assert_eq!(model.graph.roots(), &[root]);
    // glTF node order maps to graph ids in depth-first creation order
    assert_eq!(model.nodes, vec![Some(parent), Some(child), Some(empty)]);

    assert_eq!(model.graph.node(root).unwrap().children, vec![parent]);
    assert_eq!(model.graph.node(parent).unwrap().parent, Some(root));
    assert_eq!(model.graph.node(child).unwrap().parent, Some(parent));
    assert_eq!(model.graph.node(empty).unwrap().parent, Some(parent));
    assert_eq!(
        model.graph.node(parent).unwrap().children,
        vec![child, empty]
    );
    assert_eq!(
        model.graph.node(child).unwrap().children,
        vec![mesh_child_id(&model, child)]
    );

    assert_eq!(
        node(&model, "parent").local_translation,
        Vec3::new(1.0, 2.0, 3.0)
    );
    let child_node = node(&model, "child");
    assert_eq!(child_node.local_translation, Vec3::new(10.0, 0.0, 0.0));
    assert_eq!(
        child_node.local_rotation,
        Quat::from_xyzw(0.0, 0.0, 1.0, 0.0)
    );
    assert_eq!(child_node.local_scale, Vec3::splat(2.0));
    let empty_node = node(&model, "empty");
    assert_eq!(empty_node.local_scale, Vec3::new(0.5, 1.0, 1.5));
    assert_eq!(empty_node.local_translation, Vec3::ZERO);
    assert_eq!(empty_node.local_rotation, Quat::IDENTITY);

    // A mesh node keeps its transform and gets one mesh-bearing child per primitive.
    assert!(child_node.mesh_index.is_none());
    assert_eq!(child_node.children.len(), 1);
    let mesh_id = child_node.children[0];
    assert_eq!(model.graph.node(mesh_id).unwrap().mesh_index, Some(0));
    assert_eq!(model.scene.meshes.len(), 1);

    // World transforms compose down the tree: the mesh child sits at the
    // child's origin, which is the parent offset plus the child's translation.
    let world = model.graph.node(mesh_id).unwrap().world_transform;
    assert!(
        (world.w_axis.truncate() - Vec3::new(11.0, 2.0, 3.0)).length() < 1e-5,
        "{:?}",
        world
    );
}

#[test]
fn matrix_nodes_decompose_into_local_trs() {
    let json = gltf_json(
        r#"[{ "name": "scaled", "matrix": [
        3.0, 0.0, 0.0, 0.0,
        0.0, 3.0, 0.0, 0.0,
        0.0, 0.0, 3.0, 0.0,
        5.0, 6.0, 7.0, 1.0
    ] }]"#,
    );
    let model = load_gltf_slice(json.as_bytes()).expect("matrix node should import");
    let node = node(&model, "scaled");
    assert!(
        (node.local_translation - Vec3::new(5.0, 6.0, 7.0)).length() < 1e-6,
        "{:?}",
        node
    );
    assert!(
        (node.local_scale - Vec3::splat(3.0)).length() < 1e-6,
        "{:?}",
        node
    );
    assert!(node.local_rotation.dot(Quat::IDENTITY).abs() > 1.0 - 1e-4);
}

#[test]
fn nodes_outside_the_default_scene_are_skipped() {
    let json = r#"{
        "asset": { "version": "2.0" },
        "nodes": [{ "name": "in_scene" }, { "name": "orphan" }],
        "scenes": [{ "nodes": [0] }],
        "scene": 0
    }"#;
    let model = load_gltf_slice(json.as_bytes()).expect("empty hierarchy should import");
    assert!(model.graph.find_node("in_scene").is_some());
    assert!(model.graph.find_node("orphan").is_none());
    assert!(model.nodes[0].is_some());
    assert!(model.nodes[1].is_none());
}

#[test]
fn unnamed_nodes_get_generated_names() {
    let json = gltf_json("[{}]");
    let model = load_gltf_slice(json.as_bytes()).expect("unnamed node should import");
    assert!(model.graph.find_node("gltf_node_0").is_some());
}

#[test]
fn missing_default_scene_falls_back_to_all_root_nodes() {
    let json = r#"{
        "asset": { "version": "2.0" },
        "nodes": [
            { "name": "a", "translation": [1.0, 0.0, 0.0] },
            { "name": "b", "translation": [0.0, 5.0, 0.0], "children": [2] },
            { "name": "c" }
        ]
    }"#;
    let model = load_gltf_slice(json.as_bytes()).expect("root fallback should import");
    let root = model.graph.find_node("gltf_root").unwrap();
    assert_eq!(model.graph.node(root).unwrap().children.len(), 2);
    assert_eq!(
        node(&model, "a").local_translation,
        Vec3::new(1.0, 0.0, 0.0)
    );
    assert_eq!(
        node(&model, "b").local_translation,
        Vec3::new(0.0, 5.0, 0.0)
    );
    let b = model.graph.find_node("b").unwrap();
    assert_eq!(model.graph.node(b).unwrap().children.len(), 1);
}

#[test]
fn external_buffer_is_rejected_from_bytes() {
    let json = r#"{
        "asset": { "version": "2.0" },
        "buffers": [{ "uri": "mesh.bin", "byteLength": 36 }],
        "nodes": [{}],
        "scenes": [{ "nodes": [0] }],
        "scene": 0
    }"#;
    let err = load_gltf_slice(json.as_bytes()).expect_err("external buffer must fail");
    assert!(err.contains("not embedded"), "{}", err);
}

#[test]
fn glb_fixture_imports_hierarchy_and_geometry() {
    let Some(path) = optional_fixture("Box.glb") else {
        return;
    };
    let model = load_gltf_file(&path).expect("Box.glb should import");
    // Box.glb: a rotated root with one mesh child named after its node.
    assert_eq!(model.nodes.len(), 2);
    assert_eq!(model.scene.meshes.len(), 1);
    assert_eq!(model.scene.meshes[0].vertices.len(), 24);
    assert_eq!(model.scene.meshes[0].indices.len(), 36);
    assert_eq!(model.scene.materials.len(), 1);
    assert_eq!(model.scene.materials[0].name, "Red");
    let mesh_id = model.nodes[1].expect("mesh node imported");
    assert_eq!(model.graph.node(mesh_id).unwrap().children.len(), 1);
    let root = model.graph.find_node("gltf_root").unwrap();
    assert_eq!(model.graph.node(root).unwrap().children.len(), 1);
}

/// Raw keyframe buffer for `animation_json`: input accessor 0 holds two
/// times (0, 1); outputs hold two keys each, except accessor 4 which holds
/// three keys (used for the key count mismatch case) and accessor 5 which holds
/// two cubic-spline keys of three VEC3 keys each.
fn animation_buffer() -> Vec<u8> {
    let mut f32s: Vec<f32> = Vec::new();
    f32s.extend([0.0f32, 1.0]);
    f32s.extend([1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]);
    f32s.extend([0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0]);
    f32s.extend([1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]);
    f32s.extend((0..9).map(|i| i as f32));
    f32s.extend([0.0f32, 0.0, 0.0, 1.0, 2.0, 3.0, 0.1, 0.2, 0.3]);
    f32s.extend([0.4f32, 0.5, 0.6, 4.0, 5.0, 6.0, 0.0, 0.0, 0.0]);
    f32s.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Build a `.gltf` document with one clip named `clip` whose `samplers` and
/// `channels` index accessors 0..5 defined over `animation_buffer`.
fn animation_json(samplers: &str, channels: &str, nodes: &str) -> String {
    let uri = format!(
        "data:application/octet-stream;base64,{}",
        animation_buffer()
            .chunks(3)
            .map(|c| {
                const A: &[u8; 64] =
                    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
                let b = [c[0], *c.get(1).unwrap_or(&0), *c.get(2).unwrap_or(&0)];
                format!(
                    "{}{}{}{}",
                    A[(b[0] >> 2) as usize] as char,
                    A[(((b[0] & 3) << 4) | (b[1] >> 4)) as usize] as char,
                    if c.len() > 1 {
                        A[(((b[1] & 15) << 2) | (b[2] >> 6)) as usize] as char
                    } else {
                        '='
                    },
                    if c.len() > 2 {
                        A[(b[2] & 63) as usize] as char
                    } else {
                        '='
                    }
                )
            })
            .collect::<String>()
    );
    let count = animation_buffer().len();
    format!(
        r#"{{
            "asset": {{ "version": "2.0" }},
            "buffers": [{{ "uri": "{}", "byteLength": {} }}],
            "bufferViews": [{{ "buffer": 0, "byteOffset": 0, "byteLength": {} }}],
            "accessors": [
                {{ "bufferView": 0, "byteOffset": 0, "componentType": 5126, "count": 2, "type": "SCALAR" }},
                {{ "bufferView": 0, "byteOffset": 8, "componentType": 5126, "count": 2, "type": "VEC3" }},
                {{ "bufferView": 0, "byteOffset": 32, "componentType": 5126, "count": 2, "type": "VEC4" }},
                {{ "bufferView": 0, "byteOffset": 64, "componentType": 5126, "count": 2, "type": "VEC3" }},
                {{ "bufferView": 0, "byteOffset": 88, "componentType": 5126, "count": 3, "type": "VEC3" }},
                {{ "bufferView": 0, "byteOffset": 124, "componentType": 5126, "count": 6, "type": "VEC3" }}
            ],
            "animations": [{{
                "name": "clip",
                "samplers": {},
                "channels": {}
            }}],
            "nodes": {},
            "scenes": [{{ "nodes": [0] }}],
            "scene": 0
        }}"#,
        uri, count, count, samplers, channels, nodes
    )
}

fn channel(sampler: usize, node: Option<usize>, path: GltfAnimationPath) -> GltfAnimationChannel {
    GltfAnimationChannel {
        sampler,
        node,
        path,
    }
}

#[test]
fn animation_clip_exposes_channels_samplers_and_node_targets() {
    let samplers = r#"[
        { "input": 0, "interpolation": "LINEAR", "output": 1 },
        { "input": 0, "interpolation": "STEP", "output": 2 },
        { "input": 0, "interpolation": "CUBICSPLINE", "output": 5 }
    ]"#;
    let channels = r#"[
        { "sampler": 0, "target": { "node": 0, "path": "translation" } },
        { "sampler": 1, "target": { "node": 1, "path": "rotation" } },
        { "sampler": 2, "target": { "node": 1, "path": "scale" } },
        { "sampler": 0, "target": { "node": 2, "path": "scale" } }
    ]"#;
    // Nodes 1 and 2 hang off the scene root so all three are imported.
    let nodes = r#"[
        { "name": "mover", "children": [1, 2] },
        { "name": "spinner" },
        { "name": "scaled" }
    ]"#;
    let json = animation_json(samplers, channels, nodes);
    let model = load_gltf_slice(json.as_bytes()).expect("animation clip should import");
    assert_eq!(model.animations.len(), 1);
    let clip = &model.animations[0];
    assert_eq!(clip.name, "clip");
    assert_eq!(clip.samplers.len(), 3);
    let mover = model.graph.find_node("mover").unwrap();
    let spinner = model.graph.find_node("spinner").unwrap();
    let scaled = model.graph.find_node("scaled").unwrap();
    assert_eq!(
        clip.channels,
        vec![
            channel(0, Some(mover), GltfAnimationPath::Translation),
            channel(1, Some(spinner), GltfAnimationPath::Rotation),
            channel(2, Some(spinner), GltfAnimationPath::Scale),
            channel(0, Some(scaled), GltfAnimationPath::Scale),
        ]
    );
    let times = vec![0.0, 1.0];
    assert_eq!(clip.samplers[0].interpolation, GltfInterpolation::Linear);
    assert_eq!(clip.samplers[0].times, times);
    assert_eq!(clip.samplers[0].component_count, 3);
    assert_eq!(clip.samplers[0].values, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    assert_eq!(clip.samplers[1].interpolation, GltfInterpolation::Step);
    assert_eq!(clip.samplers[1].times, times);
    assert_eq!(clip.samplers[1].component_count, 4);
    assert_eq!(
        clip.samplers[1].values,
        vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0]
    );
    // Cubic spline outputs hold in-tangent, value, and out-tangent per key.
    assert_eq!(
        clip.samplers[2].interpolation,
        GltfInterpolation::CubicSpline
    );
    assert_eq!(clip.samplers[2].component_count, 3);
    assert_eq!(clip.samplers[2].times, times);
    assert_eq!(clip.samplers[2].values.len(), 18);
    assert_eq!(
        clip.samplers[2].values,
        vec![
            0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 4.0, 5.0, 6.0, 0.0, 0.0,
            0.0
        ]
    );

    // Node transforms are left untouched by the import.
    assert_eq!(node(&model, "mover").local_translation, Vec3::ZERO);
}

#[test]
fn unnamed_clip_gets_generated_name() {
    let json = animation_json(
        r#"[{ "input": 0, "output": 1, "interpolation": "LINEAR" }]"#,
        r#"[{ "sampler": 0, "target": { "node": 0, "path": "translation" } }]"#,
        r#"[{ "name": "mover" }]"#,
    )
    .replace(r#" "name": "clip","#, "");
    let model = load_gltf_slice(json.as_bytes()).expect("animation should import");
    assert_eq!(model.animations.len(), 1);
    assert_eq!(model.animations[0].name, "gltf_animation_0");
}

#[test]
fn channel_target_outside_the_imported_scene_is_none() {
    let json = animation_json(
        r#"[{ "input": 0, "output": 1, "interpolation": "LINEAR" }]"#,
        r#"[{ "sampler": 0, "target": { "node": 1, "path": "translation" } }]"#,
        r#"[{ "name": "in_scene" }, { "name": "orphan" }]"#,
    );
    let model = load_gltf_slice(json.as_bytes()).expect("animation should import");
    assert_eq!(model.nodes[1], None);
    assert_eq!(model.animations[0].channels.len(), 1);
    assert_eq!(model.animations[0].channels[0].node, None);
}

#[test]
fn sampler_with_mismatched_key_counts_is_rejected() {
    // Accessor 4 holds three keys while the input accessor holds two.
    let json = animation_json(
        r#"[{ "input": 0, "output": 4, "interpolation": "LINEAR" }]"#,
        r#"[{ "sampler": 0, "target": { "node": 0, "path": "translation" } }]"#,
        r#"[{ "name": "mover" }]"#,
    );
    let err = load_gltf_slice(json.as_bytes()).expect_err("mismatched sampler must fail");
    assert!(err.contains("mismatched"), "{}", err);
}

#[test]
fn cubic_spline_sampler_stores_tangent_value_tangent_per_key() {
    // Two rotation keys, so each key holds three unnormalised quaternions.
    let mut f32s: Vec<f32> = vec![0.0, 2.0];
    f32s.extend([
        0.5f32, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 2.0, 0.0,
    ]);
    f32s.extend([
        1.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 3.0, 0.0,
    ]);
    let bytes: Vec<u8> = f32s.iter().flat_map(|v| v.to_le_bytes()).collect();
    let uri = format!(
        "data:application/octet-stream;base64,{}",
        bytes
            .chunks(3)
            .map(|c| {
                const A: &[u8; 64] =
                    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
                let b = [c[0], *c.get(1).unwrap_or(&0), *c.get(2).unwrap_or(&0)];
                format!(
                    "{}{}{}{}",
                    A[(b[0] >> 2) as usize] as char,
                    A[(((b[0] & 3) << 4) | (b[1] >> 4)) as usize] as char,
                    if c.len() > 1 {
                        A[(((b[1] & 15) << 2) | (b[2] >> 6)) as usize] as char
                    } else {
                        '='
                    },
                    if c.len() > 2 {
                        A[(b[2] & 63) as usize] as char
                    } else {
                        '='
                    },
                )
            })
            .collect::<String>()
    );
    let json = format!(
        r#"{{
            "asset": {{ "version": "2.0" }},
            "buffers": [{{ "uri": "{}", "byteLength": {} }}],
            "bufferViews": [{{ "buffer": 0, "byteOffset": 0, "byteLength": {} }}],
            "accessors": [
                {{ "bufferView": 0, "byteOffset": 0, "componentType": 5126, "count": 2, "type": "SCALAR" }},
                {{ "bufferView": 0, "byteOffset": 8, "componentType": 5126, "count": 6, "type": "VEC4" }}
            ],
            "animations": [{{
                "samplers": [{{ "input": 0, "interpolation": "CUBICSPLINE", "output": 1 }}],
                "channels": [{{ "sampler": 0, "target": {{ "node": 0, "path": "rotation" }} }}]
            }}],
            "nodes": [{{ "name": "spinner" }}],
            "scenes": [{{ "nodes": [0] }}],
            "scene": 0
        }}"#,
        uri,
        bytes.len(),
        bytes.len()
    );
    let model = load_gltf_slice(json.as_bytes()).expect("cubic spline clip should import");
    let sampler = &model.animations[0].samplers[0];
    assert_eq!(sampler.interpolation, GltfInterpolation::CubicSpline);
    assert_eq!(sampler.component_count, 4);
    assert_eq!(sampler.times, vec![0.0, 2.0]);
    // Key 0: in-tangent (0.5, 0, 0, 0), value (0, 0, 1, 0), out-tangent (0, 0, 2, 0).
    assert_eq!(
        sampler.values,
        vec![
            0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 2.0, 0.0, 0.0, 3.0, 0.0
        ]
    );
}

#[test]
fn cubic_spline_sampler_with_one_value_per_key_is_rejected() {
    // Accessor 3 holds two plain VEC3 keys, not two in/value/out triples.
    let json = animation_json(
        r#"[{ "input": 0, "interpolation": "CUBICSPLINE", "output": 1 }]"#,
        r#"[{ "sampler": 0, "target": { "node": 0, "path": "translation" } }]"#,
        r#"[{ "name": "mover" }]"#,
    );
    let err = load_gltf_slice(json.as_bytes()).expect_err("mis-sized spline must fail");
    assert!(err.contains("mismatched"), "{}", err);
}

#[test]
fn asset_without_animations_has_no_clips() {
    let model = load_gltf_slice(gltf_json(r#"[{ "name": "still" }]"#).as_bytes())
        .expect("static asset should import");
    assert!(model.animations.is_empty());
}

#[test]
fn external_animation_buffer_is_rejected() {
    let json = r#"{
        "asset": { "version": "2.0" },
        "buffers": [{ "uri": "clip.bin", "byteLength": 4 }],
        "accessors": [{ "bufferView": 0, "componentType": 5126, "count": 1, "type": "SCALAR" }],
        "bufferViews": [{ "buffer": 0, "byteLength": 4 }],
        "animations": [{
            "samplers": [{ "input": 0, "output": 0 }],
            "channels": [{ "sampler": 0, "target": { "node": 0, "path": "translation" } }]
        }],
        "nodes": [{ "name": "mover" }],
        "scenes": [{ "nodes": [0] }],
        "scene": 0
    }"#;
    let err = load_gltf_slice(json.as_bytes()).expect_err("external buffer must fail");
    assert!(err.contains("not embedded"), "{}", err);
}
#[test]
fn gltf_fixture_imports_hierarchy_and_geometry() {
    let Some(path) = optional_fixture("Triangle.gltf") else {
        return;
    };
    let model = load_gltf_file(&path).expect("Triangle.gltf should import");
    assert_eq!(model.nodes.len(), 1);
    assert_eq!(model.scene.meshes.len(), 1);
    assert_eq!(model.scene.meshes[0].vertices.len(), 3);
    assert_eq!(model.scene.meshes[0].indices.len(), 3);
}

#[test]
fn non_triangular_primitives_are_skipped() {
    let json = r#"{
        "asset": { "version": "2.0" },
        "buffers": [{ "uri": "data:application/octet-stream;base64,AAAAAAAAAAAAAIA/AAAAAAAAAAAAAIA/AAAAAAAAAAAAAAAA", "byteLength": 36 }],
        "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": 36 }],
        "accessors": [{
            "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
            "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0]
        }],
        "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 }, "mode": 1 }] }],
        "nodes": [{ "name": "lines", "mesh": 0 }],
        "scenes": [{ "nodes": [0] }],
        "scene": 0
    }"#;
    let model = load_gltf_slice(json.as_bytes()).expect("line primitive should import");
    assert!(model.scene.meshes.is_empty());
    assert_eq!(model.nodes[0].is_some(), true);
    assert!(model
        .graph
        .node(model.nodes[0].unwrap())
        .unwrap()
        .children
        .is_empty());
}

/// Base64-encode raw bytes as a glTF data URI.
fn data_uri(bytes: &[u8]) -> String {
    const A: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::from("data:application/octet-stream;base64,");
    for c in bytes.chunks(3) {
        let b = [c[0], *c.get(1).unwrap_or(&0), *c.get(2).unwrap_or(&0)];
        out.push(A[(b[0] >> 2) as usize] as char);
        out.push(A[(((b[0] & 3) << 4) | (b[1] >> 4)) as usize] as char);
        out.push(if c.len() > 1 {
            A[(((b[1] & 15) << 2) | (b[2] >> 6)) as usize] as char
        } else {
            '='
        });
        out.push(if c.len() > 2 {
            A[(b[2] & 63) as usize] as char
        } else {
            '='
        });
    }
    out
}

/// Build a `.gltf` document with two clips. `walk` drives `mover`
/// (translation, LINEAR) over times 0..2; `alt` is a second clip that only
/// targets `mover` with a 1 s translation.
fn playback_json(rotation: &str, scale: &str) -> String {
    let mut f32s: Vec<f32> = vec![
        0.0, 1.0, 2.0, // 0: times
        1.0, 0.0, 0.0, 3.0, 0.0, 0.0, 9.0, 0.0, 0.0, // 1: translation
        0.0, 0.0, 0.0, 1.0, 0.0, 0.70710677, 0.0, 0.70710677, 0.0, 1.0, 0.0,
        0.0, // 2: rotation
        0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 2.0, 2.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 4.0, 4.0, 4.0, 0.0, 0.0, 0.0, // 3: scale, cubic spline
        0.0, 1.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, // 4/5: alt clip
    ];
    f32s.extend([0.0f32, 1.0]); // 6: single-key times for the degenerate sampler
    f32s.extend([2.0f32, 2.0, 2.0]); // 7: single-key scale
    let bytes: Vec<u8> = f32s.iter().flat_map(|v| v.to_le_bytes()).collect();
    let off = |n: usize| n * 4;
    format!(
        r#"{{
            "asset": {{ "version": "2.0" }},
            "buffers": [{{ "uri": "{}", "byteLength": {} }}],
            "bufferViews": [{{ "buffer": 0, "byteOffset": 0, "byteLength": {} }}],
            "accessors": [
                {{ "bufferView": 0, "byteOffset": {}, "componentType": 5126, "count": 3, "type": "SCALAR" }},
                {{ "bufferView": 0, "byteOffset": {}, "componentType": 5126, "count": 3, "type": "VEC3" }},
                {{ "bufferView": 0, "byteOffset": {}, "componentType": 5126, "count": 3, "type": "VEC4" }},
                {{ "bufferView": 0, "byteOffset": {}, "componentType": 5126, "count": 9, "type": "VEC3" }},
                {{ "bufferView": 0, "byteOffset": {}, "componentType": 5126, "count": 2, "type": "SCALAR" }},
                {{ "bufferView": 0, "byteOffset": {}, "componentType": 5126, "count": 2, "type": "VEC3" }},
                {{ "bufferView": 0, "byteOffset": {}, "componentType": 5126, "count": 1, "type": "SCALAR" }},
                {{ "bufferView": 0, "byteOffset": {}, "componentType": 5126, "count": 1, "type": "VEC3" }}
            ],
            "animations": [
                {{
                    "name": "walk",
                    "samplers": [
                        {{ "input": 0, "interpolation": "LINEAR", "output": 1 }},
                        {{ "input": 0, "interpolation": "{}", "output": 2 }},
                        {{ "input": 0, "interpolation": "{}", "output": 3 }}
                    ],
                    "channels": [
                        {{ "sampler": 0, "target": {{ "node": 0, "path": "translation" }} }},
                        {{ "sampler": 1, "target": {{ "node": 1, "path": "rotation" }} }},
                        {{ "sampler": 2, "target": {{ "node": 2, "path": "scale" }} }}
                    ]
                }},
                {{
                    "name": "alt",
                    "samplers": [{{ "input": 4, "interpolation": "LINEAR", "output": 5 }}],
                    "channels": [{{ "sampler": 0, "target": {{ "node": 0, "path": "translation" }} }}]
                }}
            ],
            "nodes": [
                {{ "name": "mover" }},
                {{ "name": "spinner" }},
                {{ "name": "squeezer" }}
            ],
            "scenes": [{{ "nodes": [0, 1, 2] }}],
            "scene": 0
        }}"#,
        data_uri(&bytes),
        bytes.len(),
        bytes.len(),
        off(0),
        off(3),
        off(12),
        off(24),
        off(51),
        off(53),
        off(59),
        off(60),
        rotation,
        scale,
    )
}

fn playback_model(json: &str) -> GltfModel {
    load_gltf_slice(json.as_bytes()).expect("playback asset should import")
}

#[test]
fn player_applies_linear_step_and_cubic_spline_channels() {
    let model = playback_model(&playback_json("STEP", "CUBICSPLINE"));
    let mut player = GltfAnimationPlayer::new(&model);
    assert_eq!(player.current_clip(), Some("walk"));
    assert_eq!(player.duration(), Some(2.0));
    let mut graph = model.graph.clone();
    player.seek(0.5);
    assert_eq!(player.apply(&mut graph), 3);
    assert_eq!(node_from(&graph, "mover").local_translation.x, 2.0);
    // Step holds the first key before t = 1.
    assert_eq!(node_from(&graph, "spinner").local_rotation, Quat::IDENTITY);
    // Zero tangents ease the Hermite segment to its midpoint value.
    assert!((node_from(&graph, "squeezer").local_scale.x - 1.5).abs() < 1e-5);
    player.seek(1.5);
    player.apply(&mut graph);
    let angle = node_from(&graph, "spinner").local_rotation;
    assert!((angle.w - 0.70710677).abs() < 1e-5);
    assert!((node_from(&graph, "squeezer").local_scale.x - 3.0).abs() < 1e-5);
}

fn node_from(
    graph: &quick3d::scenegraph::SceneGraph,
    name: &str,
) -> quick3d::scenegraph::SceneGraphNode {
    graph
        .node(graph.find_node(name).expect("named node"))
        .expect("node")
        .clone()
}

#[test]
fn player_selects_clips_and_marks_dirty() {
    let model = playback_model(&playback_json("STEP", "CUBICSPLINE"));
    let mut player = GltfAnimationPlayer::new(&model);
    assert_eq!(player.clip_names(), vec!["walk", "alt"]);
    assert_eq!(player.select_clip("alt"), true);
    assert_eq!(player.current_clip(), Some("alt"));
    assert_eq!(player.duration(), Some(1.0));
    assert_eq!(player.select_clip("nope"), false);
    assert_eq!(player.current_clip(), Some("alt"));
    let mut graph = model.graph.clone();
    player.seek(1.0);
    player.apply(&mut graph);
    assert_eq!(node_from(&graph, "mover").local_translation.x, 5.0);
    assert!(graph.dirty_count() > 0);
}

#[test]
fn player_advances_with_speed_and_loops_or_clamps() {
    let model = playback_model(&playback_json("STEP", "CUBICSPLINE"));
    let mut player = GltfAnimationPlayer::new(&model);
    player.set_speed(2.0);
    player.update(0.5);
    assert!((player.time() - 1.0).abs() < 1e-6);
    // 2.5 s at 2x reaches 5.0, which wraps modulo the 2 s duration.
    player.update(2.0);
    assert!((player.time() - 1.0).abs() < 1e-5, "{}", player.time());
    assert_eq!(player.is_finished(), false);
    player.set_looping(false);
    player.update(10.0);
    assert!((player.time() - 2.0).abs() < 1e-6);
    assert_eq!(player.is_finished(), true);
    player.update(1.0);
    assert!((player.time() - 2.0).abs() < 1e-6);
    player.seek(0.25);
    assert!((player.time() - 0.25).abs() < 1e-6);
    assert_eq!(player.is_finished(), false);
}

#[test]
fn player_tolerates_degenerate_and_malformed_input() {
    let model = playback_model(&playback_json("STEP", "CUBICSPLINE"));
    // A single-key sampler yields its only value at any time.
    let mut player = GltfAnimationPlayer::new(&model);
    let mut graph = model.graph.clone();
    player.seek(0.25);
    assert_eq!(player.apply(&mut graph), 3);
    // Zero tangents ease the Hermite segment: 1.15625 at t = 0.25, where a
    // linear segment would be 1.25.
    let squeak = node_from(&graph, "squeezer").local_scale.x;
    assert!((squeak - 1.15625).abs() < 1e-5, "{}", squeak);
    // Empty times, one key, non-finite time, and a values/times length
    // mismatch are all skipped rather than applied.
    let mut empty = model.animations[0].samplers[0].clone();
    empty.times.clear();
    empty.values.clear();
    let mut one = model.animations[0].samplers[0].clone();
    one.times = vec![0.5];
    one.values = vec![7.0, 0.0, 0.0];
    let mut mismatch = model.animations[0].samplers[0].clone();
    mismatch.values.push(1.0);
    let clip = GltfAnimationClip {
        name: "bad".to_string(),
        samplers: vec![empty, one, mismatch],
        channels: vec![
            channel(
                0,
                Some(model.graph.find_node("mover").unwrap()),
                GltfAnimationPath::Translation,
            ),
            channel(
                1,
                Some(model.graph.find_node("spinner").unwrap()),
                GltfAnimationPath::Translation,
            ),
            channel(
                2,
                Some(model.graph.find_node("squeezer").unwrap()),
                GltfAnimationPath::Translation,
            ),
        ],
    };
    let mut rigged = GltfAnimationPlayer::new(&model);
    rigged.select_clip("alt");
    rigged.seek(f32::NAN);
    assert_eq!(rigged.time(), 0.0);
    rigged.update(f32::NAN);
    rigged.update(f32::INFINITY);
    assert_eq!(rigged.time(), 0.0);
    let mut graph = model.graph.clone();
    // Only the single-key sampler is well formed, so one channel applies;
    // the node driven by the empty sampler is left untouched.
    assert_eq!(
        GltfAnimationPlayer::from_clips(vec![clip.clone()]).apply(&mut graph),
        1
    );
    assert_eq!(node_from(&graph, "mover").local_translation.x, 0.0);
    assert_eq!(node_from(&graph, "spinner").local_translation.x, 7.0);
    let mut graph = model.graph.clone();
    let mut p = GltfAnimationPlayer::from_clips(vec![clip]);
    p.seek(f32::NAN);
    p.apply(&mut graph);
    assert_eq!(node_from(&graph, "spinner").local_translation.x, 7.0);
    let mut graph = model.graph.clone();
    let q = GltfAnimationPlayer::from_clips(vec![GltfAnimationClip {
        name: "bad".to_string(),
        samplers: vec![],
        channels: vec![channel(0, None, GltfAnimationPath::Translation)],
    }]);
    q.apply(&mut graph);
}

#[test]
fn player_skips_channels_with_missing_nodes_or_samplers() {
    let model = playback_model(&playback_json("STEP", "CUBICSPLINE"));
    let player = GltfAnimationPlayer::new(&model);
    let mut graph = model.graph.clone();
    player.apply(&mut graph);
    assert_eq!(node_from(&graph, "mover").local_translation.x, 1.0);
    let mut clip = model.animations[0].clone();
    clip.channels[0].node = None;
    clip.channels[1].sampler = 99;
    let p = GltfAnimationPlayer::from_clips(vec![clip]);
    let mut graph = model.graph.clone();
    assert_eq!(p.apply(&mut graph), 1);
    let mut p = GltfAnimationPlayer::from_clips(vec![]);
    assert_eq!(p.current_clip(), None);
    assert_eq!(p.duration(), None);
    p.update(1.0);
    assert_eq!(p.apply(&mut graph), 0);
}
