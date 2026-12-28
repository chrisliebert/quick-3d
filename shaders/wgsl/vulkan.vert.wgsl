// Copyright (C) 2016-2026 Chris Liebert
// WebGPU port of `shaders/vulkan.vert` (B-161).
// Uses WebGPU clip-space convention (+Y up, Z remapped [-1, 1] -> [0, 1]).
// Push constants are replaced with a uniform buffer at @group(0) @binding(1).

struct DirectionalLightUniforms {
    direction: vec4<f32>,
    color: vec4<f32>,
}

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
    params: vec4<u32>, // x=target_count, y=vertex_count, z=vertex_offset, w=delta_base
    extra: vec4<u32>,  // x=weight_base
}

@group(0) @binding(0) var<uniform> ubo: FrameUniforms;
@group(0) @binding(1) var<uniform> draw_pcs: DrawUniforms;

@group(3) @binding(0) var<storage, read> skin_matrices: array<mat4x4<f32>>;
@group(3) @binding(1) var<storage, read> skin_influences: array<SkinInfluence>;
@group(3) @binding(2) var<uniform> morph_params: MorphParams;
@group(3) @binding(3) var<storage, read> morph_deltas: array<MorphDelta>;
@group(3) @binding(4) var<storage, read> morph_weights: array<f32>;

struct VertexInput {
    @builtin(vertex_index) vertex_index: u32,
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) tex_coord: vec2<f32>,
    @location(3) tangent: vec4<f32>,
    @location(4) inst_col0: vec4<f32>,
    @location(5) inst_col1: vec4<f32>,
    @location(6) inst_col2: vec4<f32>,
    @location(7) inst_col3: vec4<f32>,
}

struct MorphedVertex {
    position: vec3<f32>,
    normal: vec3<f32>,
    tangent: vec3<f32>,
}

fn apply_morph_target(in_pos: vec3<f32>, in_norm: vec3<f32>, in_tan: vec3<f32>, vid: u32) -> MorphedVertex {
    var out: MorphedVertex;
    out.position = in_pos;
    out.normal = in_norm;
    out.tangent = in_tan;

    let target_count = morph_params.params.x;
    if (target_count == 0u) {
        return out;
    }
    let vertex_count = morph_params.params.y;
    let local_signed = i32(vid) - i32(morph_params.params.z);
    if (local_signed < 0 || u32(local_signed) >= vertex_count) {
        return out;
    }
    let local_vert = u32(local_signed);
    let delta_base = morph_params.params.w;
    let weight_base = morph_params.extra.x;
    var d_pos = vec3<f32>(0.0);
    var d_norm = vec3<f32>(0.0);
    var d_tan = vec3<f32>(0.0);
    for (var t: u32 = 0u; t < target_count; t = t + 1u) {
        let w = morph_weights[weight_base + t];
        if (abs(w) <= 1e-6) {
            continue;
        }
        let d = morph_deltas[delta_base + t * vertex_count + local_vert];
        d_pos = d_pos + d.pos_delta.xyz * w;
        d_norm = d_norm + d.norm_delta.xyz * w;
        d_tan = d_tan + d.tan_delta.xyz * w;
    }
    out.position = in_pos + d_pos;
    let n_sum = in_norm + d_norm;
    out.normal = select(in_norm, normalize(n_sum), dot(n_sum, n_sum) > 1e-8);
    let t_sum = in_tan + d_tan;
    out.tangent = select(in_tan, normalize(t_sum), dot(t_sum, t_sum) > 1e-8);
    return out;
}

fn apply_skinning(v: MorphedVertex, vid: u32) -> MorphedVertex {
    if (draw_pcs.normal_col0.w <= 0.5) {
        return v;
    }
    let palette_base = u32(draw_pcs.normal_col0.w + 0.5) - 1u;
    let inf_idx_signed = i32(draw_pcs.normal_col1.w) + i32(vid);
    if (inf_idx_signed < 0) {
        return v;
    }
    let joint_count = u32(max(draw_pcs.normal_col2.w + 0.5, 0.0));
    if (joint_count == 0u) {
        return v;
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
        return v;
    }
    let inv_w = 1.0 / weight_sum;
    let skin_mat = mat4x4<f32>(
        blended[0] * inv_w,
        blended[1] * inv_w,
        blended[2] * inv_w,
        blended[3] * inv_w,
    );
    let skin_mat3 = mat3x3<f32>(skin_mat[0].xyz, skin_mat[1].xyz, skin_mat[2].xyz);
    var out: MorphedVertex;
    out.position = (skin_mat * vec4<f32>(v.position, 1.0)).xyz;
    let sn = skin_mat3 * v.normal;
    out.normal = select(v.normal, normalize(sn), dot(sn, sn) > 1e-8);
    let st = skin_mat3 * v.tangent;
    out.tangent = select(v.tangent, normalize(st), dot(st, st) > 1e-8);
    return out;
}

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) tex_coord: vec2<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) world_pos: vec3<f32>,
    @location(3) light_space_pos: vec4<f32>,
    @location(4) world_tangent: vec4<f32>,
}

fn webgpu_clip_matrix() -> mat4x4<f32> {
    return mat4x4<f32>(
        vec4<f32>(1.0, 0.0, 0.0, 0.0),
        vec4<f32>(0.0, 1.0, 0.0, 0.0),
        vec4<f32>(0.0, 0.0, 0.5, 0.0),
        vec4<f32>(0.0, 0.0, 0.5, 1.0),
    );
}

@vertex
fn vs_main(in: VertexInput) -> VertexOutput {
    let morphed = apply_morph_target(in.position, in.normal, in.tangent.xyz, in.vertex_index);
    let deformed = apply_skinning(morphed, in.vertex_index);
    let inst_model = mat4x4<f32>(
        in.inst_col0,
        in.inst_col1,
        in.inst_col2,
        in.inst_col3,
    );
    let world_mat = draw_pcs.model * inst_model;
    let world_pos = world_mat * vec4<f32>(deformed.position, 1.0);
    let view_pos = ubo.view * world_pos;

    var out: VertexOutput;
    out.clip_position = webgpu_clip_matrix() * ubo.projection * view_pos;
    out.tex_coord = vec2<f32>(in.tex_coord.x, 1.0 - in.tex_coord.y);

    let normal_mat = mat3x3<f32>(
        draw_pcs.normal_col0.xyz,
        draw_pcs.normal_col1.xyz,
        draw_pcs.normal_col2.xyz,
    );
    let inst_mat3 = mat3x3<f32>(
        inst_model[0].xyz,
        inst_model[1].xyz,
        inst_model[2].xyz,
    );
    let world_mat3 = mat3x3<f32>(
        world_mat[0].xyz,
        world_mat[1].xyz,
        world_mat[2].xyz,
    );

    out.world_normal = normal_mat * (inst_mat3 * deformed.normal);
    out.world_tangent = vec4<f32>(world_mat3 * deformed.tangent, in.tangent.w);
    out.world_pos = world_pos.xyz;
    out.light_space_pos = ubo.light_space_matrix * world_pos;
    return out;
}
