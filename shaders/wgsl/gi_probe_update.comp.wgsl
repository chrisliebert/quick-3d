// Copyright (C) 2016-2026 Chris Liebert
// WebGPU port of `shaders/gi_probe_update.comp` (B-161).

const PI: f32 = 3.14159265359;
const SH_C0: f32 = 0.28209479;
const SH_C1: f32 = 0.48860251;
const SH_C2_0: f32 = 1.09254843;
const SH_C2_1: f32 = 0.31539157;
const SH_C2_2: f32 = 0.54627422;

struct GiProbe {
    coeffs: array<vec4<f32>, 9>,
}

struct LightUniforms {
    position: vec4<f32>,
    color: vec4<f32>,
    direction: vec4<f32>,
    spot: vec4<f32>,
}

struct GiUniforms {
    origin_spacing_x: vec4<f32>,
    spacing_yz_bias_hyst: vec4<f32>,
    dimensions: vec4<u32>,
    params: vec4<f32>,
}

struct GiPushUniforms {
    sun_dir: vec4<f32>,
    sun_color: vec4<f32>,
    sky_color: vec4<f32>,
    ground_color: vec4<f32>,
    counts: vec4<u32>,
}

@group(0) @binding(0) var<uniform> gi: GiUniforms;
@group(0) @binding(1) var<storage, read_write> gi_probes: array<GiProbe>;
@group(0) @binding(2) var<storage, read> lights: array<LightUniforms>;
@group(0) @binding(3) var<uniform> pcs: GiPushUniforms;

fn fibonacci_sphere_dir(index: u32, total: u32) -> vec3<f32> {
    let n = max(f32(total), 1.0);
    let golden_angle = PI * (3.0 - sqrt(5.0));
    let y = 1.0 - ((f32(index) + 0.5) / n) * 2.0;
    let radius = sqrt(max(1.0 - y * y, 0.0));
    let theta = golden_angle * f32(index);
    return vec3<f32>(cos(theta) * radius, y, sin(theta) * radius);
}

@compute @workgroup_size(64, 1, 1)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= gi.dimensions.w || idx >= arrayLength(&gi_probes)) {
        return;
    }
    let dx = max(gi.dimensions.x, 1u);
    let dy = max(gi.dimensions.y, 1u);
    let x = idx % dx;
    let y = (idx / dx) % dy;
    let z = idx / (dx * dy);

    let spacing = vec3<f32>(gi.origin_spacing_x.w, gi.spacing_yz_bias_hyst.x, gi.spacing_yz_bias_hyst.y);
    let probe_pos = gi.origin_spacing_x.xyz + vec3<f32>(f32(x), f32(y), f32(z)) * spacing;

    let s_len_sq = dot(pcs.sun_dir.xyz, pcs.sun_dir.xyz);
    let sun_d = select(normalize(vec3<f32>(0.3, 0.8, 0.4)), pcs.sun_dir.xyz * inverseSqrt(s_len_sq), s_len_sq > 1e-12);
    let sun_intensity = max(pcs.sun_dir.w, 0.0);

    let ray_count = u32(clamp(gi.params.z, 8.0, 256.0));
    let weight = 4.0 * PI / f32(ray_count);
    var acc: array<vec3<f32>, 9>;

    for (var r: u32 = 0u; r < ray_count; r = r + 1u) {
        let dir = fibonacci_sphere_dir(r, ray_count);
        let up = dir.y * 0.5 + 0.5;
        var rad = mix(pcs.ground_color.rgb, pcs.sky_color.rgb, up);
        let sun_dot = max(dot(dir, sun_d), 0.0);
        rad = rad + pcs.sun_color.rgb * (sun_dot * sun_dot * sun_dot * sun_dot * sun_intensity * 0.25);

        acc[0] = acc[0] + rad * (SH_C0 * weight);
        acc[1] = acc[1] + rad * (SH_C1 * dir.y * weight);
        acc[2] = acc[2] + rad * (SH_C1 * dir.z * weight);
        acc[3] = acc[3] + rad * (SH_C1 * dir.x * weight);
        acc[4] = acc[4] + rad * (SH_C2_0 * dir.x * dir.y * weight);
        acc[5] = acc[5] + rad * (SH_C2_0 * dir.y * dir.z * weight);
        acc[6] = acc[6] + rad * (SH_C2_1 * (3.0 * dir.z * dir.z - 1.0) * weight);
        acc[7] = acc[7] + rad * (SH_C2_0 * dir.x * dir.z * weight);
        acc[8] = acc[8] + rad * (SH_C2_2 * (dir.x * dir.x - dir.y * dir.y) * weight);
    }

    let light_count = min(pcs.counts.x, arrayLength(&lights));
    for (var i: u32 = 0u; i < light_count; i = i + 1u) {
        let lt = lights[i];
        let range = lt.position.w;
        let intensity = lt.color.w;
        if (range <= 0.0 || intensity <= 0.0) {
            continue;
        }
        let to_l = lt.position.xyz - probe_pos;
        let dist = length(to_l);
        if (dist >= range) {
            continue;
        }
        let dir = select(vec3<f32>(0.0, 1.0, 0.0), to_l / dist, dist > 1e-4);
        let nd = clamp(dist / range, 0.0, 1.0);
        let win = max(1.0 - nd * nd, 0.0);
        let rad = lt.color.rgb * (intensity * win * win / (1.0 + dist * dist));

        acc[0] = acc[0] + rad * SH_C0;
        acc[1] = acc[1] + rad * (SH_C1 * dir.y);
        acc[2] = acc[2] + rad * (SH_C1 * dir.z);
        acc[3] = acc[3] + rad * (SH_C1 * dir.x);
        acc[4] = acc[4] + rad * (SH_C2_0 * dir.x * dir.y);
        acc[5] = acc[5] + rad * (SH_C2_0 * dir.y * dir.z);
        acc[6] = acc[6] + rad * (SH_C2_1 * (3.0 * dir.z * dir.z - 1.0));
        acc[7] = acc[7] + rad * (SH_C2_0 * dir.x * dir.z);
        acc[8] = acc[8] + rad * (SH_C2_2 * (dir.x * dir.x - dir.y * dir.y));
    }

    let hyst = select(0.0, clamp(gi.spacing_yz_bias_hyst.w, 0.0, 0.999), pcs.counts.z != 0u);
    let w_new = 1.0 - hyst;
    for (var i: i32 = 0; i < 9; i = i + 1) {
        let prev = gi_probes[idx].coeffs[i].rgb;
        gi_probes[idx].coeffs[i] = vec4<f32>(prev * hyst + acc[i] * w_new, 1.0);
    }
}
