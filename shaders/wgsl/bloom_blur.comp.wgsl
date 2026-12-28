// Copyright (C) 2016-2026 Chris Liebert
// WebGPU port of `shaders/bloom_blur.comp` (B-161).

struct BloomBlurParams {
    step_and_unused: vec4<f32>,
    weights0: vec4<f32>,
    weights1: vec4<f32>,
}

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_sampler: sampler;
@group(0) @binding(2) var dst_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(3) var<uniform> pc: BloomBlurParams;

@compute @workgroup_size(8, 8, 1)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dst_size = textureDimensions(dst_tex);
    if (gid.x >= dst_size.x || gid.y >= dst_size.y) {
        return;
    }
    let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / vec2<f32>(dst_size);
    let step_uv = pc.step_and_unused.xy;

    var sum = textureSampleLevel(src_tex, src_sampler, uv, 0.0).rgb * pc.weights0.x;
    sum += (textureSampleLevel(src_tex, src_sampler, uv + step_uv * 1.0, 0.0).rgb
          + textureSampleLevel(src_tex, src_sampler, uv - step_uv * 1.0, 0.0).rgb) * pc.weights0.y;
    sum += (textureSampleLevel(src_tex, src_sampler, uv + step_uv * 2.0, 0.0).rgb
          + textureSampleLevel(src_tex, src_sampler, uv - step_uv * 2.0, 0.0).rgb) * pc.weights0.z;
    sum += (textureSampleLevel(src_tex, src_sampler, uv + step_uv * 3.0, 0.0).rgb
          + textureSampleLevel(src_tex, src_sampler, uv - step_uv * 3.0, 0.0).rgb) * pc.weights0.w;
    sum += (textureSampleLevel(src_tex, src_sampler, uv + step_uv * 4.0, 0.0).rgb
          + textureSampleLevel(src_tex, src_sampler, uv - step_uv * 4.0, 0.0).rgb) * pc.weights1.x;

    textureStore(dst_tex, vec2<i32>(gid.xy), vec4<f32>(max(sum, vec3<f32>(0.0)), 1.0));
}
