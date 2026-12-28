// Copyright (C) 2016-2026 Chris Liebert
// WebGPU port of `shaders/post_composite.comp` (B-161).
// Note: WGSL core binds each bloom mip individually instead of a texture array.

struct FogUniforms {
    inv_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    sun_dir_and_active: vec4<f32>,
    color_and_density: vec4<f32>,
    height_and_start: vec4<f32>,
    height_base_and_aerial: vec4<f32>,
    horizon_color: vec4<f32>,
    sun_color: vec4<f32>,
}

struct PostCompositeParams {
    params: vec4<f32>,     // x=bloomIntensity, y=activeBloomMips, z=bloomActive, w=ssaoActive
    oit_params: vec4<f32>, // x=oitActive, y=tonemapActive, z=exposure, w=tonemapMode
}

@group(0) @binding(0) var hdr_tex: texture_2d<f32>;
@group(0) @binding(1) var ssao_tex: texture_2d<f32>;
@group(0) @binding(2) var oit_accum_tex: texture_2d<f32>;
@group(0) @binding(3) var oit_reveal_tex: texture_2d<f32>;
@group(0) @binding(4) var depth_tex: texture_2d<f32>;
@group(0) @binding(5) var bloom_mip0: texture_2d<f32>;
@group(0) @binding(6) var bloom_mip1: texture_2d<f32>;
@group(0) @binding(7) var bloom_mip2: texture_2d<f32>;
@group(0) @binding(8) var bloom_mip3: texture_2d<f32>;
@group(0) @binding(9) var bloom_mip4: texture_2d<f32>;
@group(0) @binding(10) var post_sampler: sampler;
@group(0) @binding(11) var out_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(12) var<uniform> fog_ubo: FogUniforms;
@group(0) @binding(13) var<uniform> pc: PostCompositeParams;

fn apply_exponential_fog(scene_color: vec3<f32>, uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    let world_h = fog_ubo.inv_view_proj * ndc;
    let inv_w = 1.0 / max(abs(world_h.w), 1e-6);
    let world_pos = world_h.xyz * inv_w;
    let to_pixel = world_pos - fog_ubo.camera_pos.xyz;
    let dist = length(to_pixel);
    let view_dir = to_pixel / max(dist, 1e-6);

    let density = max(fog_ubo.color_and_density.w, 0.0);
    let start_distance = max(fog_ubo.height_and_start.x, 0.0);
    let max_opacity = clamp(fog_ubo.height_and_start.y, 0.0, 1.0);
    let height_density = max(fog_ubo.height_and_start.z, 0.0);
    let height_falloff = max(fog_ubo.height_and_start.w, 0.0);
    let height_base = fog_ubo.height_base_and_aerial.x;
    let aerial = clamp(fog_ubo.height_base_and_aerial.y, 0.0, 1.0);
    let sun_intensity = max(fog_ubo.height_base_and_aerial.z, 0.0);
    let sun_exponent = max(fog_ubo.height_base_and_aerial.w, 1.0);

    let horizon_mix = pow(clamp(1.0 - abs(view_dir.y), 0.0, 1.0), 4.0) * aerial;
    var fog_amount = 0.0;
    if (depth >= 0.99999) {
        fog_amount = clamp(horizon_mix * (1.0 - clamp(view_dir.y, 0.0, 1.0)), 0.0, max_opacity * aerial);
    } else {
        let effective_dist = max(dist - start_distance, 0.0);
        var optical_depth = effective_dist * density;
        if (height_density > 0.0 && effective_dist > 0.0) {
            let y0 = fog_ubo.camera_pos.y - height_base;
            let y1 = world_pos.y - height_base;
            let dy = y1 - y0;
            var avg_hd: f32;
            if (height_falloff > 1e-5 && abs(height_falloff * dy) > 1e-4) {
                let e0 = exp(-clamp(height_falloff * y0, -20.0, 20.0));
                let e1 = exp(-clamp(height_falloff * y1, -20.0, 20.0));
                avg_hd = (e0 - e1) / (height_falloff * dy);
            } else {
                avg_hd = exp(-clamp(height_falloff * 0.5 * (y0 + y1), -20.0, 20.0));
            }
            optical_depth = optical_depth + height_density * effective_dist * max(avg_hd, 0.0);
        }
        fog_amount = clamp(1.0 - exp(-max(optical_depth, 0.0)), 0.0, max_opacity);
    }

    var fog_color = mix(
        max(fog_ubo.color_and_density.rgb, vec3<f32>(0.0)),
        max(fog_ubo.horizon_color.rgb, vec3<f32>(0.0)),
        clamp(horizon_mix, 0.0, 1.0),
    );
    if (sun_intensity > 0.0) {
        let sun_dir = normalize(fog_ubo.sun_dir_and_active.xyz);
        fog_color = fog_color + max(fog_ubo.sun_color.rgb, vec3<f32>(0.0)) * (pow(max(dot(view_dir, sun_dir), 0.0), sun_exponent) * sun_intensity);
    }
    return mix(scene_color, fog_color, fog_amount);
}

fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {
    return clamp((x * (2.51 * x + vec3<f32>(0.03))) / (x * (2.43 * x + vec3<f32>(0.59)) + vec3<f32>(0.14)), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn agx_tonemap(color_in: vec3<f32>) -> vec3<f32> {
    let agx_inset = mat3x3<f32>(
        vec3<f32>(0.84247906, 0.04232824, 0.04237565),
        vec3<f32>(0.07843360, 0.87846864, 0.07843360),
        vec3<f32>(0.07922375, 0.07916613, 0.87914297),
    );
    let agx_outset = mat3x3<f32>(
        vec3<f32>( 1.19687900, -0.05289685, -0.05297163),
        vec3<f32>(-0.09802088,  1.15190313, -0.09804345),
        vec3<f32>(-0.09902974, -0.09896118,  1.15107368),
    );
    var c = clamp(agx_inset * max(color_in, vec3<f32>(0.0)), vec3<f32>(1e-10), vec3<f32>(1e10));
    c = clamp((log2(c) - vec3<f32>(-12.47393)) / (4.026069 - (-12.47393)), vec3<f32>(0.0), vec3<f32>(1.0));
    let x2 = c * c;
    let x4 = x2 * x2;
    c = 15.5 * x4 * x2 - 40.14 * x4 * c + 31.96 * x4 - 6.868 * x2 * c + 0.4298 * x2 + 0.1191 * c - vec3<f32>(0.00232);
    c = agx_outset * max(c, vec3<f32>(0.0));
    return clamp(pow(max(c, vec3<f32>(0.0)), vec3<f32>(2.2)), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn reinhard_tonemap(x_in: vec3<f32>) -> vec3<f32> {
    let x = max(x_in, vec3<f32>(0.0));
    return x / (vec3<f32>(1.0) + x);
}

@compute @workgroup_size(8, 8, 1)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dst_size = textureDimensions(out_tex);
    if (gid.x >= dst_size.x || gid.y >= dst_size.y) {
        return;
    }
    let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / vec2<f32>(dst_size);
    let src = textureLoad(hdr_tex, vec2<i32>(gid.xy), 0);
    var color = max(src.rgb, vec3<f32>(0.0));

    if (pc.params.w > 0.5) {
        let ao_texel = vec2<f32>(1.0) / max(vec2<f32>(textureDimensions(ssao_tex)), vec2<f32>(1.0));
        let ao =
            textureSampleLevel(ssao_tex, post_sampler, uv + vec2<f32>(-ao_texel.x, -ao_texel.y), 0.0).r * 1.0 +
            textureSampleLevel(ssao_tex, post_sampler, uv + vec2<f32>(0.0,         -ao_texel.y), 0.0).r * 2.0 +
            textureSampleLevel(ssao_tex, post_sampler, uv + vec2<f32>( ao_texel.x, -ao_texel.y), 0.0).r * 1.0 +
            textureSampleLevel(ssao_tex, post_sampler, uv + vec2<f32>(-ao_texel.x,  0.0), 0.0).r * 2.0 +
            textureSampleLevel(ssao_tex, post_sampler, uv, 0.0).r * 4.0 +
            textureSampleLevel(ssao_tex, post_sampler, uv + vec2<f32>( ao_texel.x,  0.0), 0.0).r * 2.0 +
            textureSampleLevel(ssao_tex, post_sampler, uv + vec2<f32>(-ao_texel.x,  ao_texel.y), 0.0).r * 1.0 +
            textureSampleLevel(ssao_tex, post_sampler, uv + vec2<f32>(0.0,          ao_texel.y), 0.0).r * 2.0 +
            textureSampleLevel(ssao_tex, post_sampler, uv + vec2<f32>( ao_texel.x,  ao_texel.y), 0.0).r * 1.0;
        color = color * clamp(ao / 16.0, 0.0, 1.0);
    }

    if (pc.oit_params.x > 0.5) {
        let reveal = clamp(textureLoad(oit_reveal_tex, vec2<i32>(gid.xy), 0).r, 0.0, 1.0);
        if (reveal < 0.9999) {
            let accum = textureLoad(oit_accum_tex, vec2<i32>(gid.xy), 0);
            let avg_color = max(accum.rgb, vec3<f32>(0.0)) / max(accum.a, 1e-5);
            color = mix(avg_color, color, reveal);
        }
    }

    if (pc.params.z > 0.5) {
        let mip_count = clamp(i32(pc.params.y), 1, 5);
        var bloom = max(textureSampleLevel(bloom_mip0, post_sampler, uv, 0.0).rgb, vec3<f32>(0.0));
        if (mip_count > 1) { bloom = bloom + max(textureSampleLevel(bloom_mip1, post_sampler, uv, 0.0).rgb, vec3<f32>(0.0)); }
        if (mip_count > 2) { bloom = bloom + max(textureSampleLevel(bloom_mip2, post_sampler, uv, 0.0).rgb, vec3<f32>(0.0)); }
        if (mip_count > 3) { bloom = bloom + max(textureSampleLevel(bloom_mip3, post_sampler, uv, 0.0).rgb, vec3<f32>(0.0)); }
        if (mip_count > 4) { bloom = bloom + max(textureSampleLevel(bloom_mip4, post_sampler, uv, 0.0).rgb, vec3<f32>(0.0)); }
        color = color + (bloom / f32(mip_count)) * max(pc.params.x, 0.0);
    }

    if (fog_ubo.sun_dir_and_active.w > 0.5) {
        let depth = textureLoad(depth_tex, vec2<i32>(gid.xy), 0).r;
        color = apply_exponential_fog(color, uv, depth);
    }

    color = color * max(pc.oit_params.z, 0.0);
    if (pc.oit_params.y > 0.5) {
        let mode = i32(pc.oit_params.w + 0.5);
        if (mode == 1) {
            color = aces_tonemap(color);
        } else if (mode == 2) {
            color = agx_tonemap(color);
        } else if (mode == 3) {
            color = reinhard_tonemap(color);
        }
    }
    textureStore(out_tex, vec2<i32>(gid.xy), vec4<f32>(max(color, vec3<f32>(0.0)), src.a));
}
