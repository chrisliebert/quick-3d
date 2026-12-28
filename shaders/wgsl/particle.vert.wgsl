// Copyright (C) 2016-2026 Chris Liebert
// WebGPU port of `shaders/particle.vert` (B-161).

struct GpuParticle {
    pos_age: vec4<f32>,
    vel_life: vec4<f32>,
    color: vec4<f32>,
    params: vec4<f32>,
}

struct ParticleViewUniforms {
    view_proj: mat4x4<f32>,
    camera_right: vec4<f32>,
    camera_up: vec4<f32>,
    camera_pos: vec4<f32>,
}

@group(0) @binding(0) var<uniform> view_ubo: ParticleViewUniforms;
@group(0) @binding(1) var<storage, read> particles: array<GpuParticle>;
@group(0) @binding(2) var<storage, read> alive_indices: array<u32>;

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
}

fn quad_offset(idx: u32) -> vec2<f32> {
    switch (idx) {
        case 0u: { return vec2<f32>(-0.5, -0.5); }
        case 1u: { return vec2<f32>( 0.5, -0.5); }
        case 2u: { return vec2<f32>( 0.5,  0.5); }
        case 3u: { return vec2<f32>(-0.5, -0.5); }
        case 4u: { return vec2<f32>( 0.5,  0.5); }
        default: { return vec2<f32>(-0.5,  0.5); }
    }
}

@vertex
fn vs_main(
    @builtin(vertex_index) vertex_index: u32,
    @builtin(instance_index) instance_index: u32,
) -> VertexOutput {
    var out: VertexOutput;
    if (instance_index >= arrayLength(&alive_indices)) {
        out.clip_position = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        out.uv = vec2<f32>(0.0);
        out.color = vec4<f32>(0.0);
        return out;
    }
    let p_idx = alive_indices[instance_index];
    if (p_idx >= arrayLength(&particles)) {
        out.clip_position = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        out.uv = vec2<f32>(0.0);
        out.color = vec4<f32>(0.0);
        return out;
    }
    let p = particles[p_idx];
    if (p.params.w < 0.5) {
        out.clip_position = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        out.uv = vec2<f32>(0.0);
        out.color = vec4<f32>(0.0);
        return out;
    }
    let base_corner = quad_offset(vertex_index % 6u);
    var corner = base_corner;
    let size = max(p.params.x, 0.001);

    var right = normalize(view_ubo.camera_right.xyz);
    var up = normalize(view_ubo.camera_up.xyz);
    let vel_len = length(p.vel_life.xyz);
    if (view_ubo.camera_right.w > 0.5 && vel_len > 1e-3) {
        let vel_dir = p.vel_life.xyz / vel_len;
        let to_cam = normalize(view_ubo.camera_pos.xyz - p.pos_age.xyz);
        let side = cross(to_cam, vel_dir);
        if (dot(side, side) > 1e-6) {
            right = normalize(side);
            up = vel_dir * clamp(vel_len * 0.25, 1.0, 4.0);
        }
    } else {
        let c = cos(p.params.y);
        let s = sin(p.params.y);
        corner = vec2<f32>(corner.x * c - corner.y * s, corner.x * s + corner.y * c);
    }

    let world_pos = p.pos_age.xyz + (right * corner.x + up * corner.y) * size;
    out.clip_position = view_ubo.view_proj * vec4<f32>(world_pos, 1.0);
    out.uv = base_corner + vec2<f32>(0.5);
    out.color = p.color;
    return out;
}
