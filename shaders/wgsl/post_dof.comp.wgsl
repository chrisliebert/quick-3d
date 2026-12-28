// Copyright (C) 2016-2026 Chris Liebert
// WebGPU port of `shaders/post_dof.comp` (B-161).

struct DofParams {
    params0: vec4<f32>, // x=focusDistance, y=focusRange, z=maxBlurRadius, w=nearBlurScale
    params1: vec4<f32>, // x=farBlurScale, y=nearPlane, z=farPlane
}

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var depth_tex: texture_2d<f32>;
@group(0) @binding(2) var post_sampler: sampler;
@group(0) @binding(3) var dst_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var<uniform> pc: DofParams;

fn linearize_depth(ndc_depth: f32, near_p: f32, far_p: f32) -> f32 {
    let z = clamp(ndc_depth, 0.0, 1.0);
    return (near_p * far_p) / max(far_p - z * (far_p - near_p), 1e-4);
}

fn eval_coc(view_depth: f32) -> f32 {
    let focus_dist = max(pc.params0.x, 0.01);
    let half_range = max(pc.params0.y, 0.0) * 0.5;
    if (view_depth < focus_dist - half_range) {
        let near_edge = max(focus_dist - half_range, 0.01);
        return -clamp(((near_edge - view_depth) / near_edge) * max(pc.params0.w, 0.0), 0.0, 1.0);
    } else if (view_depth > focus_dist + half_range) {
        let far_edge = focus_dist + half_range;
        return clamp(((view_depth - far_edge) / max(focus_dist, 0.1)) * max(pc.params1.x, 0.0), 0.0, 1.0);
    }
    return 0.0;
}

@compute @workgroup_size(8, 8, 1)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dst_size = textureDimensions(dst_tex);
    if (gid.x >= dst_size.x || gid.y >= dst_size.y) {
        return;
    }
    let inv_size = vec2<f32>(1.0) / max(vec2<f32>(dst_size), vec2<f32>(1.0));
    let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) * inv_size;
    let center = textureLoad(src_tex, vec2<i32>(gid.xy), 0);
    let near_p = max(pc.params1.y, 1e-4);
    let far_p = max(pc.params1.z, 1.0);
    let coc = abs(eval_coc(linearize_depth(textureLoad(depth_tex, vec2<i32>(gid.xy), 0).r, near_p, far_p)));
    let radius_px = coc * max(pc.params0.z, 0.0);

    if (radius_px < 0.25) {
        textureStore(dst_tex, vec2<i32>(gid.xy), center);
        return;
    }

    let depth_dims = vec2<f32>(textureDimensions(depth_tex));
    let depth_max = vec2<i32>(textureDimensions(depth_tex)) - vec2<i32>(1);
    var acc = center.rgb;
    var weight_sum = 1.0;
    for (var i: i32 = 0; i < 12; i = i + 1) {
        let r = sqrt((f32(i) + 0.5) / 12.0) * radius_px;
        let theta = f32(i) * 2.39996323;
        let sample_uv = clamp(uv + vec2<f32>(cos(theta), sin(theta)) * r * inv_size, vec2<f32>(0.0), vec2<f32>(1.0));
        let d_coord = clamp(vec2<i32>(sample_uv * depth_dims), vec2<i32>(0), depth_max);
        let s_coc = abs(eval_coc(linearize_depth(textureLoad(depth_tex, d_coord, 0).r, near_p, far_p)));
        let w = mix(0.25, 1.0, max(coc, s_coc));
        acc = acc + max(textureSampleLevel(src_tex, post_sampler, sample_uv, 0.0).rgb, vec3<f32>(0.0)) * w;
        weight_sum = weight_sum + w;
    }
    textureStore(dst_tex, vec2<i32>(gid.xy), vec4<f32>(acc / max(weight_sum, 1e-5), center.a));
}
