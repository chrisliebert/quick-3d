// Copyright (C) 2016-2026 Chris Liebert
// WebGPU port of `shaders/skybox.vert` (B-161).

struct FrameUniforms {
    projection: mat4x4<f32>,
    view: mat4x4<f32>,
    light_space_matrix: mat4x4<f32>,
    light_pos: vec4<f32>,
}

@group(0) @binding(0) var<uniform> ubo: FrameUniforms;

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) frag_dir: vec3<f32>,
}

@vertex
fn vs_main(@location(0) in_position: vec3<f32>) -> VertexOutput {
    let rot_view = mat4x4<f32>(
        vec4<f32>(ubo.view[0].xyz, 0.0),
        vec4<f32>(ubo.view[1].xyz, 0.0),
        vec4<f32>(ubo.view[2].xyz, 0.0),
        vec4<f32>(0.0, 0.0, 0.0, 1.0),
    );
    let clip = mat4x4<f32>(
        vec4<f32>(1.0, 0.0, 0.0, 0.0),
        vec4<f32>(0.0, 1.0, 0.0, 0.0),
        vec4<f32>(0.0, 0.0, 0.5, 0.0),
        vec4<f32>(0.0, 0.0, 0.5, 1.0),
    );
    let clip_pos = clip * ubo.projection * rot_view * vec4<f32>(in_position, 1.0);
    var out: VertexOutput;
    out.clip_position = clip_pos.xyww;
    out.frag_dir = in_position;
    return out;
}
