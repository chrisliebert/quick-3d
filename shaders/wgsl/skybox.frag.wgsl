// Copyright (C) 2016-2026 Chris Liebert
// WebGPU port of `shaders/skybox.frag` (B-161).

struct FrameUniforms {
    projection: mat4x4<f32>,
    view: mat4x4<f32>,
    light_space_matrix: mat4x4<f32>,
    light_pos: vec4<f32>,
}

struct SkyboxParams {
    params: vec4<f32>, // x = use_cubemap (0/1), y = sun_intensity
}

@group(0) @binding(0) var<uniform> ubo: FrameUniforms;
@group(0) @binding(1) var<uniform> pcs: SkyboxParams;
@group(0) @binding(2) var skybox_cubemap: texture_cube<f32>;
@group(0) @binding(3) var skybox_sampler: sampler;

fn wave_basis(p: vec2<f32>) -> f32 {
    let warp = vec2<f32>(sin(p.y * 1.13 + 0.71), cos(p.x * 1.27 - 0.53));
    let q = p + 0.42 * warp;
    let a = sin(q.x * 1.07 + cos(q.y * 0.93 + 0.41));
    let b = sin(q.y * 1.19 - sin(q.x * 0.89 - 1.13));
    let c = cos((q.x + q.y) * 0.77 + sin((q.x - q.y) * 0.71 + 0.29));
    return (a + b + c) * (1.0 / 3.0);
}

fn fbm_smooth(p_in: vec2<f32>) -> f32 {
    let rot = mat2x2<f32>(vec2<f32>(0.80, 0.60), vec2<f32>(-0.60, 0.80));
    var p = p_in;
    var sum = 0.0;
    var amp = 0.50;
    var norm = 0.0;
    for (var i: i32 = 0; i < 6; i = i + 1) {
        sum = sum + amp * (0.5 + 0.5 * wave_basis(p));
        norm = norm + amp;
        p = rot * p * 1.97 + vec2<f32>(11.3, 19.7);
        amp = amp * 0.50;
    }
    return sum / norm;
}

fn cloud_density(uv: vec2<f32>) -> f32 {
    let q = uv * 1.45 + vec2<f32>(0.8, -1.2);
    let warp = vec2<f32>(
        fbm_smooth(q * 0.55 + vec2<f32>(2.3, -1.7)),
        fbm_smooth(q * 0.55 + vec2<f32>(-4.1, 3.5)),
    );
    let base = fbm_smooth(q + 1.40 * (warp - vec2<f32>(0.5)));
    let detail = fbm_smooth(q * 2.65 + 0.90 * (warp - vec2<f32>(0.5)) + vec2<f32>(7.4, -5.1));
    return smoothstep(0.50, 0.69, mix(base, detail, 0.42));
}

fn screen_dither(coord: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(coord, vec2<f32>(0.06711056, 0.00583715))));
}

fn procedural_sky(dir: vec3<f32>, sun_dir: vec3<f32>, frag_xy: vec2<f32>) -> vec3<f32> {
    let elev = clamp(dir.y, -1.0, 1.0);
    let up = max(elev, 0.0);
    let zenith_color = vec3<f32>(0.015, 0.120, 0.520);
    let mid_sky_color = vec3<f32>(0.095, 0.365, 0.830);
    let horizon_color = vec3<f32>(0.450, 0.735, 0.945);
    let sea_haze_color = vec3<f32>(0.220, 0.440, 0.630);
    let deep_sea_color = vec3<f32>(0.025, 0.095, 0.190);

    var sky = mix(horizon_color, mid_sky_color, select(0.0, pow(up, 0.38), up > 0.0));
    sky = mix(sky, zenith_color, smoothstep(0.14, 0.90, up));
    if (elev < 0.0) {
        let down = clamp(-elev, 0.0, 1.0);
        var below = mix(horizon_color, sea_haze_color, smoothstep(0.0, 0.14, down));
        below = mix(below, deep_sea_color, smoothstep(0.08, 0.65, down));
        sky = below;
    }

    let sun_dot = max(dot(dir, sun_dir), 0.0);
    let above_horizon_fade = smoothstep(-0.08, 0.12, elev);
    let one_minus_elev = max(1.0 - abs(elev), 0.0);
    let ome2 = one_minus_elev * one_minus_elev;
    let sd3 = sun_dot * sun_dot * sun_dot;
    sky += vec3<f32>(0.30, 0.20, 0.09) * (ome2 * ome2 * one_minus_elev) * sd3;

    let mie_halo = select(0.0, pow(sun_dot, 10.0) * 0.18 + pow(sun_dot, 96.0) * 0.50, sun_dot > 0.0);
    let sun_disc = smoothstep(0.9988, 0.99965, sun_dot) * 2.4;
    sky += vec3<f32>(1.0, 0.92, 0.76) * (mie_halo + sun_disc) * above_horizon_fade * pcs.params.y;

    if (elev > 0.005) {
        let cloud_uv = dir.xz / (elev + 0.18);
        let density = cloud_density(cloud_uv);
        let cloud_alpha = density * smoothstep(0.005, 0.17, elev) * 0.92;
        if (cloud_alpha > 0.001) {
            let sun_step = sun_dir.xz / max(abs(sun_dir.y) + 0.25, 0.25);
            let density_sun = cloud_density(cloud_uv + sun_step * 0.12);
            let shadow_factor = clamp(0.55 + 1.65 * (density - density_sun), 0.0, 1.0);
            let sd2 = sun_dot * sun_dot;
            let forward_scatter = (sd2 * sd2 * sun_dot) * 0.28;
            let cloud_shadow = mix(vec3<f32>(0.40, 0.51, 0.67), horizon_color * 0.95, 0.25);
            let cloud_lit = vec3<f32>(1.06, 1.04, 1.00) + vec3<f32>(0.18, 0.13, 0.05) * forward_scatter;
            sky = mix(sky, mix(cloud_shadow, cloud_lit, shadow_factor), cloud_alpha);
        }
    }

    sky = sky / (vec3<f32>(1.0) + sky * 0.35);
    let dither = (screen_dither(frag_xy) - 0.5) / 255.0;
    return max(sky + vec3<f32>(dither), vec3<f32>(0.0));
}

@fragment
fn fs_main(
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) frag_dir: vec3<f32>,
) -> @location(0) vec4<f32> {
    let dir = normalize(frag_dir);
    let cube_col = textureSample(skybox_cubemap, skybox_sampler, dir);
    if (pcs.params.x > 0.5) {
        return cube_col;
    }
    let s_len_sq = dot(ubo.light_pos.xyz, ubo.light_pos.xyz);
    let sun_dir = select(normalize(vec3<f32>(0.4, 0.8, 0.3)), ubo.light_pos.xyz * inverseSqrt(s_len_sq), s_len_sq > 1e-6);
    return vec4<f32>(procedural_sky(dir, sun_dir, clip_pos.xy), 1.0);
}
