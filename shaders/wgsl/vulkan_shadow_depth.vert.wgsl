// Copyright (C) 2016-2026 Chris Liebert
// WebGPU port of `shaders/vulkan_shadow_depth.vert` (B-161).

struct LocalShadowUniforms {
    position_far: vec4<f32>,
    params: vec4<f32>,
    spot_matrix: mat4x4<f32>,
    face_matrices: array<mat4x4<f32>, 6>,
}

struct FrameUniforms {
    projection: mat4x4<f32>,
    view: mat4x4<f32>,
    light_space_matrix: mat4x4<f32>,
    light_pos: vec4<f32>,
    camera_pos: vec4<f32>,
    reflection_params: vec4<f32>,
    viewport: vec4<f32>,
    inv_view_proj: mat4x4<f32>,
    light_params: vec4<f32>,
    cascade_light_space: array<mat4x4<f32>, 3>,
    cascade_splits: vec4<f32>,
    probe_position: vec4<f32>,
    local_shadows: array<LocalShadowUniforms, 16>,
    dir_light_params: vec4<f32>,
    dir_lights: array<DirectionalLightUniforms, 4>,
    probe_box_min: vec4<f32>,
    probe_box_max: vec4<f32>,
    cluster_params: vec4<f32>,
    decal_params: vec4<f32>,
}

struct DirectionalLightUniforms {
    direction: vec4<f32>,
    color: vec4<f32>,
}

struct ShadowPassParams {
    selector: vec4<f32>, // x = cascade index or 1000+face, y = local shadow slot
}

struct DrawUniforms {
    model: mat4x4<f32>,
    normal_col0: vec4<f32>,
    normal_col1: vec4<f32>,
    normal_col2: vec4<f32>,
    material_diffuse: vec4<f32>,
}

struct SkinInfluence {
    joints: vec4<u32>,
    weights: vec4<f32>,
}

struct MorphDelta {
    pos_delta: vec4<f32>,
    norm_delta: vec4<f32>,
    tan_delta: vec4<f32>,
}

struct MorphParams {
    params: vec4<u32>,
    extra: vec4<u32>,
}

@group(0) @binding(0) var<uniform> ubo: FrameUniforms;
@group(0) @binding(1) var<uniform> draw_pcs: DrawUniforms;
@group(0) @binding(2) var<uniform> shadow_pass: ShadowPassParams;

@group(1) @binding(0) var<storage, read> skin_matrices: array<mat4x4<f32>>;
@group(1) @binding(1) var<storage, read> skin_influences: array<SkinInfluence>;
@group(1) @binding(2) var<uniform> morph_params: MorphParams;
@group(1) @binding(3) var<storage, read> morph_deltas: array<MorphDelta>;
@group(1) @binding(4) var<storage, read> morph_weights: array<f32>;

struct VertexInput {
    @builtin(vertex_index) vertex_index: u32,
    @location(0) position: vec3<f32>,
    @location(4) inst_col0: vec4<f32>,
    @location(5) inst_col1: vec4<f32>,
    @location(6) inst_col2: vec4<f32>,
    @location(7) inst_col3: vec4<f32>,
}

fn apply_morph_pos(in_pos: vec3<f32>, vid: u32) -> vec3<f32> {
    let target_count = morph_params.params.x;
    if (target_count == 0u) {
        return in_pos;
    }
    let vertex_count = morph_params.params.y;
    let local_signed = i32(vid) - i32(morph_params.params.z);
    if (local_signed < 0 || u32(local_signed) >= vertex_count) {
        return in_pos;
    }
    let local_vert = u32(local_signed);
    let delta_base = morph_params.params.w;
    let weight_base = morph_params.extra.x;
    var d_pos = vec3<f32>(0.0);
    for (var t: u32 = 0u; t < target_count; t = t + 1u) {
        let w = morph_weights[weight_base + t];
        if (abs(w) <= 1e-6) {
            continue;
        }
        d_pos = d_pos + morph_deltas[delta_base + t * vertex_count + local_vert].pos_delta.xyz * w;
    }
    return in_pos + d_pos;
}

fn apply_skin_pos(in_pos: vec3<f32>, vid: u32) -> vec3<f32> {
    if (draw_pcs.normal_col0.w <= 0.5) {
        return in_pos;
    }
    let palette_base = u32(draw_pcs.normal_col0.w + 0.5) - 1u;
    let inf_idx_signed = i32(draw_pcs.normal_col1.w) + i32(vid);
    if (inf_idx_signed < 0) {
        return in_pos;
    }
    let joint_count = u32(max(draw_pcs.normal_col2.w + 0.5, 0.0));
    if (joint_count == 0u) {
        return in_pos;
    }
    let inf = skin_influences[u32(inf_idx_signed)];
    var blended = mat4x4<f32>();
    var weight_sum = 0.0;
    for (var i: i32 = 0; i < 4; i = i + 1) {
        let w = inf.weights[i];
        let j = inf.joints[i];
        if (w > 0.0 && j < joint_count) {
            let m = skin_matrices[palette_base + j];
            blended[0] = blended[0] + m[0] * w;
            blended[1] = blended[1] + m[1] * w;
            blended[2] = blended[2] + m[2] * w;
            blended[3] = blended[3] + m[3] * w;
            weight_sum = weight_sum + w;
        }
    }
    if (weight_sum <= 1e-6) {
        return in_pos;
    }
    let inv_w = 1.0 / weight_sum;
    let skin_mat = mat4x4<f32>(
        blended[0] * inv_w,
        blended[1] * inv_w,
        blended[2] * inv_w,
        blended[3] * inv_w,
    );
    return (skin_mat * vec4<f32>(in_pos, 1.0)).xyz;
}

@vertex
fn vs_main(in: VertexInput) -> @builtin(position) vec4<f32> {
    let morphed = apply_morph_pos(in.position, in.vertex_index);
    let local_pos = apply_skin_pos(morphed, in.vertex_index);
    let inst_model = mat4x4<f32>(in.inst_col0, in.inst_col1, in.inst_col2, in.inst_col3);

    let selector = shadow_pass.selector.x;
    var light_space: mat4x4<f32>;
    if (selector >= 1000.0) {
        let face = clamp(i32(selector) - 1000, 0, 5);
        let slot = clamp(i32(shadow_pass.selector.y), 0, 15);
        light_space = ubo.local_shadows[slot].face_matrices[face];
    } else {
        let cascade = clamp(i32(selector), 0, 2);
        if (ubo.cascade_splits.w > 1.5) {
            light_space = ubo.cascade_light_space[cascade];
        } else {
            light_space = ubo.light_space_matrix;
        }
    }
    return light_space * draw_pcs.model * inst_model * vec4<f32>(local_pos, 1.0);
}
