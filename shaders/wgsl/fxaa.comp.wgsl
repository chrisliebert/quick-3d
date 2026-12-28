// Copyright (C) 2016-2026 Chris Liebert
// WebGPU port of `shaders/fxaa.comp` (B-161).

struct FxaaParams {
    params: vec4<f32>, // x=edgeThreshold, y=edgeThresholdMin, z=subpixQuality, w=maxSearchSteps
}

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_sampler: sampler;
@group(0) @binding(2) var dst_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(3) var<uniform> pc: FxaaParams;

fn fxaa_luma(rgb: vec3<f32>) -> f32 {
    return dot(max(rgb, vec3<f32>(0.0)), vec3<f32>(0.2126, 0.7152, 0.0722));
}

@compute @workgroup_size(8, 8, 1)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dst_size = textureDimensions(dst_tex);
    if (gid.x >= dst_size.x || gid.y >= dst_size.y) {
        return;
    }
    let inv_size = vec2<f32>(1.0) / max(vec2<f32>(dst_size), vec2<f32>(1.0));
    let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) * inv_size;

    let edge_threshold = max(pc.params.x, 0.01);
    let edge_threshold_min = max(pc.params.y, 0.0);
    let subpix_quality = clamp(pc.params.z, 0.0, 1.0);
    let max_steps = clamp(i32(pc.params.w + 0.5), 1, 16);

    let center = textureLoad(src_tex, vec2<i32>(gid.xy), 0);
    let luma_m = fxaa_luma(center.rgb);
    let luma_n = fxaa_luma(textureSampleLevel(src_tex, src_sampler, uv + vec2<f32>(0.0, -inv_size.y), 0.0).rgb);
    let luma_s = fxaa_luma(textureSampleLevel(src_tex, src_sampler, uv + vec2<f32>(0.0,  inv_size.y), 0.0).rgb);
    let luma_w = fxaa_luma(textureSampleLevel(src_tex, src_sampler, uv + vec2<f32>(-inv_size.x, 0.0), 0.0).rgb);
    let luma_e = fxaa_luma(textureSampleLevel(src_tex, src_sampler, uv + vec2<f32>( inv_size.x, 0.0), 0.0).rgb);

    let luma_min = min(luma_m, min(min(luma_n, luma_s), min(luma_w, luma_e)));
    let luma_max = max(luma_m, max(max(luma_n, luma_s), max(luma_w, luma_e)));
    let luma_range = luma_max - luma_min;
    if (luma_range < max(edge_threshold_min, luma_max * edge_threshold)) {
        textureStore(dst_tex, vec2<i32>(gid.xy), center);
        return;
    }

    let luma_nw = fxaa_luma(textureSampleLevel(src_tex, src_sampler, uv + vec2<f32>(-inv_size.x, -inv_size.y), 0.0).rgb);
    let luma_ne = fxaa_luma(textureSampleLevel(src_tex, src_sampler, uv + vec2<f32>( inv_size.x, -inv_size.y), 0.0).rgb);
    let luma_sw = fxaa_luma(textureSampleLevel(src_tex, src_sampler, uv + vec2<f32>(-inv_size.x,  inv_size.y), 0.0).rgb);
    let luma_se = fxaa_luma(textureSampleLevel(src_tex, src_sampler, uv + vec2<f32>( inv_size.x,  inv_size.y), 0.0).rgb);

    let luma_ns = luma_n + luma_s;
    let luma_we = luma_w + luma_e;
    let luma_nwsw = luma_nw + luma_sw;
    let luma_nene = luma_ne + luma_se;
    let edge_horz = abs(-2.0 * luma_w + luma_nwsw) + abs(-2.0 * luma_m + luma_ns) * 2.0 + abs(-2.0 * luma_e + luma_nene);
    let edge_vert = abs(-2.0 * luma_n + (luma_nw + luma_ne)) + abs(-2.0 * luma_m + luma_we) * 2.0 + abs(-2.0 * luma_s + (luma_sw + luma_se));
    let is_horizontal = edge_horz >= edge_vert;

    let luma1 = select(luma_w, luma_n, is_horizontal);
    let luma2 = select(luma_e, luma_s, is_horizontal);
    let is1_steepest = abs(luma1 - luma_m) >= abs(luma2 - luma_m);
    let gradient_scaled = 0.25 * max(abs(luma1 - luma_m), abs(luma2 - luma_m));

    var step_length = select(inv_size.x, inv_size.y, is_horizontal);
    var luma_local_avg = 0.5 * (luma2 + luma_m);
    if (is1_steepest) {
        step_length = -step_length;
        luma_local_avg = 0.5 * (luma1 + luma_m);
    }

    var current_uv = uv;
    if (is_horizontal) {
        current_uv.y = current_uv.y + step_length * 0.5;
    } else {
        current_uv.x = current_uv.x + step_length * 0.5;
    }
    let offset = select(vec2<f32>(0.0, inv_size.y), vec2<f32>(inv_size.x, 0.0), is_horizontal);
    var uv1 = current_uv - offset;
    var uv2 = current_uv + offset;
    var luma_end1 = fxaa_luma(textureSampleLevel(src_tex, src_sampler, uv1, 0.0).rgb) - luma_local_avg;
    var luma_end2 = fxaa_luma(textureSampleLevel(src_tex, src_sampler, uv2, 0.0).rgb) - luma_local_avg;
    var reached1 = abs(luma_end1) >= gradient_scaled;
    var reached2 = abs(luma_end2) >= gradient_scaled;

    for (var i: i32 = 0; i < 16; i = i + 1) {
        if (i >= max_steps || (reached1 && reached2)) {
            break;
        }
        if (!reached1) {
            uv1 = uv1 - offset;
            luma_end1 = fxaa_luma(textureSampleLevel(src_tex, src_sampler, uv1, 0.0).rgb) - luma_local_avg;
            reached1 = abs(luma_end1) >= gradient_scaled;
        }
        if (!reached2) {
            uv2 = uv2 + offset;
            luma_end2 = fxaa_luma(textureSampleLevel(src_tex, src_sampler, uv2, 0.0).rgb) - luma_local_avg;
            reached2 = abs(luma_end2) >= gradient_scaled;
        }
    }

    let dist1 = select(uv.y - uv1.y, uv.x - uv1.x, is_horizontal);
    let dist2 = select(uv2.y - uv.y, uv2.x - uv.x, is_horizontal);
    let is_dir1 = dist1 < dist2;
    let pixel_offset = -min(dist1, dist2) / max(dist1 + dist2, 1e-6) + 0.5;
    let correct_variation = (select(luma_end2, luma_end1, is_dir1) < 0.0) != (luma_m < luma_local_avg);
    var final_offset = select(0.0, pixel_offset, correct_variation);

    let luma_avg = (2.0 * (luma_ns + luma_we) + (luma_nwsw + luma_nene)) * (1.0 / 12.0);
    let subpix1 = clamp(abs(luma_avg - luma_m) / max(luma_range, 1e-5), 0.0, 1.0);
    let subpix2 = (-2.0 * subpix1 + 3.0) * subpix1 * subpix1;
    final_offset = max(final_offset, subpix2 * subpix2 * subpix_quality);

    var final_uv = uv;
    if (is_horizontal) {
        final_uv.y = final_uv.y + final_offset * step_length;
    } else {
        final_uv.x = final_uv.x + final_offset * step_length;
    }
    let out_rgb = max(textureSampleLevel(src_tex, src_sampler, final_uv, 0.0).rgb, vec3<f32>(0.0));
    textureStore(dst_tex, vec2<i32>(gid.xy), vec4<f32>(out_rgb, center.a));
}
