// Copyright (C) 2016-2026 Chris Liebert
// WebGPU port of `shaders/overlay.vert` (B-161).

struct OverlayUniforms {
    view_proj: mat4x4<f32>,
}

@group(0) @binding(0) var<uniform> pcs: OverlayUniforms;

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) color: vec4<f32>,
}

@vertex
fn vs_main(
    @location(0) position: vec3<f32>,
    @location(1) color: vec4<f32>,
) -> VertexOutput {
    let clip = mat4x4<f32>(
        vec4<f32>(1.0, 0.0, 0.0, 0.0),
        vec4<f32>(0.0, 1.0, 0.0, 0.0),
        vec4<f32>(0.0, 0.0, 0.5, 0.0),
        vec4<f32>(0.0, 0.0, 0.5, 1.0),
    );
    var out: VertexOutput;
    out.clip_position = clip * pcs.view_proj * vec4<f32>(position, 1.0);
    out.color = color;
    return out;
}
