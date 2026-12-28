// Copyright (C) 2016-2026 Chris Liebert
// WebGPU port of `shaders/post_lut.comp` (B-161).

struct LutParams {
    params: vec4<f32>, // x = intensity, y = lutSize
}

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var lut_tex: texture_3d<f32>;
@group(0) @binding(2) var lut_sampler: sampler;
@group(0) @binding(3) var dst_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var<uniform> pc: LutParams;

@compute @workgroup_size(8, 8, 1)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dst_size = textureDimensions(dst_tex);
    if (gid.x >= dst_size.x || gid.y >= dst_size.y) {
        return;
    }
    let src = textureLoad(src_tex, vec2<i32>(gid.xy), 0);
    let intensity = clamp(pc.params.x, 0.0, 1.0);
    if (intensity <= 1e-4) {
        textureStore(dst_tex, vec2<i32>(gid.xy), src);
        return;
    }
    let lut_size = max(pc.params.y, 2.0);
    let scale = (lut_size - 1.0) / lut_size;
    let offset = 0.5 / lut_size;
    let uvw = clamp(src.rgb, vec3<f32>(0.0), vec3<f32>(1.0)) * scale + vec3<f32>(offset);
    let graded = textureSampleLevel(lut_tex, lut_sampler, uvw, 0.0).rgb;
    textureStore(dst_tex, vec2<i32>(gid.xy), vec4<f32>(max(mix(src.rgb, graded, intensity), vec3<f32>(0.0)), src.a));
}
