// Copyright (C) 2016-2026 Chris Liebert
// WebGPU port of `shaders/post_motion_blur.comp` (B-161).

struct MotionBlurUniforms {
    inv_view_proj: mat4x4<f32>,
    prev_view_proj: mat4x4<f32>,
    params: vec4<f32>, // x=strength, y=maxVelocityPx, z=sampleCount, w=historyValid
}

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var depth_tex: texture_2d<f32>;
@group(0) @binding(2) var post_sampler: sampler;
@group(0) @binding(3) var dst_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var<uniform> mb: MotionBlurUniforms;

@compute @workgroup_size(8, 8, 1)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dst_size = textureDimensions(dst_tex);
    if (gid.x >= dst_size.x || gid.y >= dst_size.y) {
        return;
    }
    let center = textureLoad(src_tex, vec2<i32>(gid.xy), 0);
    if (mb.params.w < 0.5 || mb.params.x <= 1e-4) {
        textureStore(dst_tex, vec2<i32>(gid.xy), center);
        return;
    }
    let f_size = max(vec2<f32>(dst_size), vec2<f32>(1.0));
    let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / f_size;
    let depth = textureLoad(depth_tex, vec2<i32>(gid.xy), 0).r;

    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    let world_h = mb.inv_view_proj * ndc;
    if (abs(world_h.w) <= 1e-6) {
        textureStore(dst_tex, vec2<i32>(gid.xy), center);
        return;
    }
    let prev_clip = mb.prev_view_proj * vec4<f32>(world_h.xyz / world_h.w, 1.0);
    if (abs(prev_clip.w) <= 1e-6) {
        textureStore(dst_tex, vec2<i32>(gid.xy), center);
        return;
    }
    let prev_ndc = prev_clip.xy / prev_clip.w;
    let prev_uv = vec2<f32>(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
    var velocity = (prev_uv - uv) * clamp(mb.params.x, 0.0, 2.0);
    let speed_px = length(velocity * f_size);
    if (speed_px < 0.25) {
        textureStore(dst_tex, vec2<i32>(gid.xy), center);
        return;
    }
    let max_px = max(mb.params.y, 1.0);
    if (speed_px > max_px) {
        velocity = velocity * (max_px / speed_px);
    }

    let samples = clamp(i32(mb.params.z + 0.5), 1, 16);
    var acc = center.rgb;
    for (var i: i32 = 1; i < 16; i = i + 1) {
        if (i >= samples) {
            break;
        }
        let t = (f32(i) / f32(max(samples - 1, 1))) - 0.5;
        let sample_uv = clamp(uv + velocity * t, vec2<f32>(0.0), vec2<f32>(1.0));
        acc = acc + max(textureSampleLevel(src_tex, post_sampler, sample_uv, 0.0).rgb, vec3<f32>(0.0));
    }
    textureStore(dst_tex, vec2<i32>(gid.xy), vec4<f32>(acc / f32(samples), center.a));
}
