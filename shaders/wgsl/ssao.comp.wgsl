// Copyright (C) 2016-2026 Chris Liebert
// WebGPU port of `shaders/ssao.comp` (B-161).

struct SsaoUniforms {
    proj: mat4x4<f32>,
    inv_proj: mat4x4<f32>,
    params: vec4<f32>, // x=radius, y=bias, z=intensity, w=power
    kernel: array<vec4<f32>, 16>,
}

@group(0) @binding(0) var depth_tex: texture_2d<f32>;
@group(0) @binding(1) var depth_sampler: sampler;
@group(0) @binding(2) var ao_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(3) var<uniform> ubo: SsaoUniforms;

fn view_pos_from_depth(uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    let view_pos = ubo.inv_proj * ndc;
    return view_pos.xyz / max(abs(view_pos.w), 1e-6);
}

fn interleaved_gradient_noise(pixel: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(pixel, vec2<f32>(0.06711056, 0.00583715))));
}

@compute @workgroup_size(8, 8, 1)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dst_size = textureDimensions(ao_out);
    if (gid.x >= dst_size.x || gid.y >= dst_size.y) {
        return;
    }
    let inv_dst = vec2<f32>(1.0) / vec2<f32>(dst_size);
    let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) * inv_dst;
    let center_depth = textureSampleLevel(depth_tex, depth_sampler, uv, 0.0).r;
    if (center_depth >= 0.9999) {
        textureStore(ao_out, vec2<i32>(gid.xy), vec4<f32>(1.0));
        return;
    }
    let pos = view_pos_from_depth(uv, center_depth);
    let dx = vec2<f32>(inv_dst.x, 0.0);
    let dy = vec2<f32>(0.0, inv_dst.y);
    let uv_r = clamp(uv + dx, vec2<f32>(0.0), vec2<f32>(1.0));
    let uv_l = clamp(uv - dx, vec2<f32>(0.0), vec2<f32>(1.0));
    let uv_u = clamp(uv + dy, vec2<f32>(0.0), vec2<f32>(1.0));
    let uv_d = clamp(uv - dy, vec2<f32>(0.0), vec2<f32>(1.0));

    let d_r = textureSampleLevel(depth_tex, depth_sampler, uv_r, 0.0).r;
    let d_l = textureSampleLevel(depth_tex, depth_sampler, uv_l, 0.0).r;
    let d_u = textureSampleLevel(depth_tex, depth_sampler, uv_u, 0.0).r;
    let d_d = textureSampleLevel(depth_tex, depth_sampler, uv_d, 0.0).r;

    let p_r = view_pos_from_depth(uv_r, d_r);
    let p_l = view_pos_from_depth(uv_l, d_l);
    let p_u = view_pos_from_depth(uv_u, d_u);
    let p_d = view_pos_from_depth(uv_d, d_d);

    let dp_dx = select(pos - p_l, p_r - pos, abs(d_r - center_depth) < abs(center_depth - d_l));
    let dp_dy = select(pos - p_d, p_u - pos, abs(d_u - center_depth) < abs(center_depth - d_d));
    var normal = cross(dp_dx, dp_dy);
    let n_len_sq = dot(normal, normal);
    if (n_len_sq < 1e-12) {
        textureStore(ao_out, vec2<i32>(gid.xy), vec4<f32>(1.0));
        return;
    }
    normal = normal * inverseSqrt(n_len_sq);
    if (dot(normal, -pos) < 0.0) {
        normal = -normal;
    }

    let angle = interleaved_gradient_noise(vec2<f32>(gid.xy)) * 6.28318530718;
    let random_vec = normalize(vec3<f32>(cos(angle), sin(angle), 0.0));
    let tangent = normalize(random_vec - normal * dot(random_vec, normal));
    let bitangent = cross(normal, tangent);
    let tbn = mat3x3<f32>(tangent, bitangent, normal);

    let radius = max(ubo.params.x, 0.01);
    let bias = ubo.params.y;
    let intensity = max(ubo.params.z, 0.0);
    let power = max(ubo.params.w, 0.01);

    var occlusion = 0.0;
    for (var i: i32 = 0; i < 16; i = i + 1) {
        let sample_pos = pos + (tbn * ubo.kernel[i].xyz) * radius;
        let offset = ubo.proj * vec4<f32>(sample_pos, 1.0);
        if (offset.w <= 1e-5) {
            continue;
        }
        let ndc_xy = offset.xy / offset.w;
        let sample_uv = vec2<f32>(ndc_xy.x * 0.5 + 0.5, 0.5 - ndc_xy.y * 0.5);
        if (sample_uv.x < 0.0 || sample_uv.x > 1.0 || sample_uv.y < 0.0 || sample_uv.y > 1.0) {
            continue;
        }
        let scene_depth = textureSampleLevel(depth_tex, depth_sampler, sample_uv, 0.0).r;
        if (scene_depth >= 0.9999) {
            continue;
        }
        let scene_pos = view_pos_from_depth(sample_uv, scene_depth);
        let range_check = smoothstep(0.0, 1.0, radius / max(abs(pos.z - scene_pos.z), 1e-4));
        occlusion = occlusion + select(0.0, 1.0, scene_pos.z >= sample_pos.z + bias) * range_check;
    }

    let ao = pow(clamp(1.0 - (occlusion / 16.0) * intensity, 0.0, 1.0), power);
    textureStore(ao_out, vec2<i32>(gid.xy), vec4<f32>(ao, ao, ao, 1.0));
}
