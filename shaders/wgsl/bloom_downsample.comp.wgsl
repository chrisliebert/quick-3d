// Copyright (C) 2016-2026 Chris Liebert
// WebGPU port of `shaders/bloom_downsample.comp` (B-161).

struct BloomDownsampleParams {
    params: vec4<f32>, // x = threshold, y = knee, z = applyThreshold
}

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_sampler: sampler;
@group(0) @binding(2) var dst_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(3) var<uniform> pc: BloomDownsampleParams;

fn apply_soft_threshold(color: vec3<f32>, threshold: f32, knee: f32) -> vec3<f32> {
    let lum = dot(color, vec3<f32>(0.2126, 0.7152, 0.0722));
    let k = max(knee, 1e-4);
    var soft = clamp(lum - threshold + k, 0.0, 2.0 * k);
    soft = (soft * soft) / (4.0 * k);
    let contrib = max(soft, lum - threshold) / max(lum, 1e-4);
    return color * max(contrib, 0.0);
}

@compute @workgroup_size(8, 8, 1)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dst_size = textureDimensions(dst_tex);
    if (gid.x >= dst_size.x || gid.y >= dst_size.y) {
        return;
    }
    let inv_dst = vec2<f32>(1.0) / vec2<f32>(dst_size);
    let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) * inv_dst;
    let off = 0.25 * inv_dst;

    var c = 0.25 * (
        textureSampleLevel(src_tex, src_sampler, uv + vec2<f32>(-off.x, -off.y), 0.0).rgb +
        textureSampleLevel(src_tex, src_sampler, uv + vec2<f32>( off.x, -off.y), 0.0).rgb +
        textureSampleLevel(src_tex, src_sampler, uv + vec2<f32>(-off.x,  off.y), 0.0).rgb +
        textureSampleLevel(src_tex, src_sampler, uv + vec2<f32>( off.x,  off.y), 0.0).rgb
    );
    c = max(c, vec3<f32>(0.0));
    if (pc.params.z > 0.5) {
        c = apply_soft_threshold(c, pc.params.x, pc.params.y);
    }
    textureStore(dst_tex, vec2<i32>(gid.xy), vec4<f32>(c, 1.0));
}
