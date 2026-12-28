// Copyright (C) 2016-2026 Chris Liebert
// WebGPU port of `shaders/vulkan_oit.frag` (B-161).
// Weighted Blended Order-Independent Transparency (McGuire & Bavoil 2013).

const PI: f32 = 3.14159265359;

struct DirectionalLightUniforms {
    direction: vec4<f32>,
    color: vec4<f32>,
}

struct LightUniforms {
    position: vec4<f32>,
    color: vec4<f32>,
    direction: vec4<f32>,
    spot: vec4<f32>,
}

struct LocalShadowUniforms {
    position_far: vec4<f32>,
    params: vec4<f32>,
    spot_matrix: mat4x4<f32>,
    face_matrices: array<mat4x4<f32>, 6>,
}

struct FrameUniforms {
    projection: mat4x4<f32>,
    view: mat4x4<f32>,
    light_space_matrix: mat4x4<f32>,
    light_pos: vec4<f32>,
    camera_pos: vec4<f32>,
    reflection_params: vec4<f32>,
    viewport: vec4<f32>,
    inv_view_proj: mat4x4<f32>,
    light_params: vec4<f32>,
    cascade_light_space: array<mat4x4<f32>, 3>,
    cascade_splits: vec4<f32>,
    probe_position: vec4<f32>,
    local_shadows: array<LocalShadowUniforms, 16>,
    dir_light_params: vec4<f32>,
    dir_lights: array<DirectionalLightUniforms, 4>,
    probe_box_min: vec4<f32>,
    probe_box_max: vec4<f32>,
    cluster_params: vec4<f32>,
    decal_params: vec4<f32>,
}

struct DrawUniforms {
    model: mat4x4<f32>,
    normal_col0: vec4<f32>,
    normal_col1: vec4<f32>,
    normal_col2: vec4<f32>,
    material_diffuse: vec4<f32>,
}

struct MaterialUniforms {
    pbr_params: vec4<f32>,
    uv_transform: vec4<f32>,
    map_flags: vec4<f32>,
    parallax_params: vec4<f32>,
    emissive_params: vec4<f32>,
    ao_params: vec4<f32>,
    clearcoat_params: vec4<f32>,
    sheen_params: vec4<f32>,
    transmission_params: vec4<f32>,
}

@group(0) @binding(0) var<uniform> ubo: FrameUniforms;
@group(0) @binding(1) var<uniform> draw_pcs: DrawUniforms;

@group(1) @binding(0) var<uniform> mat_ubo: MaterialUniforms;
@group(1) @binding(1) var diffuse_tex: texture_2d<f32>;
@group(1) @binding(2) var normal_tex: texture_2d<f32>;
@group(1) @binding(3) var roughness_tex: texture_2d<f32>;
@group(1) @binding(4) var metallic_tex: texture_2d<f32>;
@group(1) @binding(5) var height_tex: texture_2d<f32>;
@group(1) @binding(6) var emissive_tex: texture_2d<f32>;
@group(1) @binding(7) var ao_tex: texture_2d<f32>;
@group(1) @binding(8) var clearcoat_normal_tex: texture_2d<f32>;
@group(1) @binding(9) var mat_sampler: sampler;

@group(2) @binding(0) var<storage, read> lights: array<LightUniforms>;

struct FragmentInput {
    @location(0) tex_coord: vec2<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) world_pos: vec3<f32>,
    @location(3) light_space_pos: vec4<f32>,
    @location(4) world_tangent: vec4<f32>,
}

struct OitOutput {
    @location(0) accum: vec4<f32>,
    @location(1) reveal: f32,
}

fn distribution_ggx(n: vec3<f32>, h: vec3<f32>, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let n_dot_h = max(dot(n, h), 0.0);
    let denom = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-6);
}

fn geometry_schlick_ggx(n_dot_v: f32, roughness: f32) -> f32 {
    let r = roughness + 1.0;
    let k = (r * r) / 8.0;
    return n_dot_v / max(n_dot_v * (1.0 - k) + k, 1e-6);
}

fn geometry_smith(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, roughness: f32) -> f32 {
    return geometry_schlick_ggx(max(dot(n, v), 0.0), roughness)
        * geometry_schlick_ggx(max(dot(n, l), 0.0), roughness);
}

fn fresnel_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    return f0 + (vec3<f32>(1.0) - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

fn oit_weight(view_depth: f32, alpha: f32) -> f32 {
    let z = max(abs(view_depth), 0.0);
    let z2 = z / 5.0;
    let z6 = z / 200.0;
    let denom = 1e-5 + z2 * z2 + z6 * z6 * z6 * z6 * z6 * z6;
    return clamp(alpha, 0.0, 1.0) * clamp(10.0 / denom, 1e-2, 3e3);
}

@fragment
fn fs_main(in: FragmentInput) -> OitOutput {
    let n_len_sq = dot(in.world_normal, in.world_normal);
    let geom_n = select(vec3<f32>(0.0, 1.0, 0.0), in.world_normal * inverseSqrt(n_len_sq), n_len_sq > 1e-12);
    let v = normalize(ubo.camera_pos.xyz - in.world_pos);
    let uv = in.tex_coord * mat_ubo.uv_transform.xy + mat_ubo.uv_transform.zw;

    let has_tex = max(draw_pcs.material_diffuse.a, mat_ubo.map_flags.x);
    let tex_color = textureSample(diffuse_tex, mat_sampler, uv);
    let normal_sample = textureSample(normal_tex, mat_sampler, uv).xyz;
    let rough_sample = textureSample(roughness_tex, mat_sampler, uv).g;
    let metal_sample = textureSample(metallic_tex, mat_sampler, uv).b;
    let emissive_sample = textureSample(emissive_tex, mat_sampler, uv).rgb;
    let ao_sample = textureSample(ao_tex, mat_sampler, uv).r;

    var albedo = select(draw_pcs.material_diffuse.rgb, tex_color.rgb, has_tex > 0.5);
    if (dot(albedo, albedo) < 1e-6) {
        albedo = vec3<f32>(0.75, 0.75, 0.75);
    }
    let out_alpha = clamp(select(1.0, tex_color.a, has_tex > 0.5) * mat_ubo.pbr_params.z, 0.0, 1.0);
    if (out_alpha <= 1e-5 || (mat_ubo.pbr_params.w >= 0.0 && out_alpha < mat_ubo.pbr_params.w)) {
        discard;
    }

    var emissive = max(mat_ubo.emissive_params.rgb, vec3<f32>(0.0));
    if (mat_ubo.parallax_params.w > 0.5) {
        emissive = emissive * max(emissive_sample, vec3<f32>(0.0));
    }
    let view_depth = max(abs((ubo.view * vec4<f32>(in.world_pos, 1.0)).z), 1e-4);
    let w = oit_weight(view_depth, out_alpha);

    var out: OitOutput;
    if (mat_ubo.emissive_params.w > 0.5) {
        let unlit = max(albedo + emissive, vec3<f32>(0.0));
        out.accum = vec4<f32>(unlit * out_alpha * w, out_alpha * w);
        out.reveal = out_alpha;
        return out;
    }

    var n = geom_n;
    let t_len_sq = dot(in.world_tangent.xyz, in.world_tangent.xyz);
    if (t_len_sq > 1e-8 && mat_ubo.map_flags.y > 0.5) {
        let t = normalize(in.world_tangent.xyz - geom_n * dot(geom_n, in.world_tangent.xyz));
        let b = cross(geom_n, t) * select(1.0, -1.0, in.world_tangent.w < 0.0);
        let mn = normal_sample * 2.0 - vec3<f32>(1.0);
        n = normalize(t * mn.x + b * mn.y + geom_n * mn.z);
    }

    var ao = 1.0;
    if (mat_ubo.ao_params.x > 0.5) {
        ao = mix(1.0, clamp(ao_sample, 0.0, 1.0), clamp(mat_ubo.ao_params.y, 0.0, 1.0));
    }
    var roughness = clamp(mat_ubo.pbr_params.y, 0.04, 1.0);
    if (mat_ubo.map_flags.z > 0.5) {
        roughness = clamp(roughness * rough_sample, 0.04, 1.0);
    }
    var metallic = clamp(mat_ubo.pbr_params.x, 0.0, 1.0);
    if (mat_ubo.map_flags.w > 0.5) {
        metallic = clamp(metallic * metal_sample, 0.0, 1.0);
    }

    let f0 = mix(vec3<f32>(0.04), albedo, metallic);
    var lo = vec3<f32>(0.0);
    let dir_count = i32(clamp(ubo.dir_light_params.x, 0.0, 4.0));
    for (var i: i32 = 0; i < 4; i = i + 1) {
        if (i >= dir_count) {
            break;
        }
        let dl_col = ubo.dir_lights[i].color;
        if (dl_col.w <= 0.0) {
            continue;
        }
        let li = normalize(ubo.dir_lights[i].direction.xyz);
        let hi = normalize(v + li);
        let spec = (distribution_ggx(n, hi, roughness) * geometry_smith(n, v, li, roughness) * fresnel_schlick(max(dot(hi, v), 0.0), f0))
            / (4.0 * max(dot(n, v), 0.0) * max(dot(n, li), 0.0) + 0.0001);
        let kd = (vec3<f32>(1.0) - fresnel_schlick(max(dot(hi, v), 0.0), f0)) * (1.0 - metallic);
        lo += (kd * albedo / PI + spec) * dl_col.rgb * dl_col.w * max(dot(n, li), 0.0);
    }

    if (ubo.light_params.x > 0.5) {
        let count = min(u32(clamp(ubo.light_params.y, 0.0, 1024.0)), arrayLength(&lights));
        for (var i: u32 = 0u; i < count; i = i + 1u) {
            let lt = lights[i];
            let range = lt.position.w;
            if (range <= 0.0) {
                continue;
            }
            let to_l = lt.position.xyz - in.world_pos;
            let dist = max(length(to_l), 1e-4);
            let l = to_l / dist;
            let cutoff = clamp(1.0 - pow(dist / range, 4.0), 0.0, 1.0);
            let atten = cutoff * cutoff / max(dist * dist, 1e-4);
            let h = normalize(v + l);
            let f = fresnel_schlick(max(dot(h, v), 0.0), f0);
            let spec = (distribution_ggx(n, h, roughness) * geometry_smith(n, v, l, roughness) * f)
                / (4.0 * max(dot(n, v), 0.0) * max(dot(n, l), 0.0) + 0.0001);
            let kd = (vec3<f32>(1.0) - f) * (1.0 - metallic);
            lo += (kd * albedo / PI + spec) * lt.color.rgb * lt.color.w * atten * max(dot(n, l), 0.0);
        }
    }

    let irradiance = mix(vec3<f32>(0.28, 0.25, 0.21), vec3<f32>(0.45, 0.62, 0.85), n.y * 0.5 + 0.5);
    let f_ibl = fresnel_schlick(max(dot(n, v), 0.0), f0);
    let diffuse_ibl = (vec3<f32>(1.0) - f_ibl) * (1.0 - metallic) * albedo * irradiance;
    let color = max(diffuse_ibl * ao + lo + emissive, vec3<f32>(0.0));
    out.accum = vec4<f32>(color * out_alpha * w, out_alpha * w);
    out.reveal = out_alpha;
    return out;
}
