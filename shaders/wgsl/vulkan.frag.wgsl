// Copyright (C) 2016-2026 Chris Liebert
// WebGPU port of `shaders/vulkan.frag` (B-161 / B-162).
// Full Cook-Torrance GGX PBR shader supporting albedo, normal, roughness, metallic,
// height (POM), emissive, AO, unlit, clear coat, sheen, transmission/refraction,
// multiple directional lights, hemisphere/cubemap IBL, alpha mask, and ACES tonemapping.

const PI: f32 = 3.14159265359;

struct DirectionalLightUniforms {
    direction: vec4<f32>,
    color: vec4<f32>,
}

struct LocalShadowUniforms {
    position_far: vec4<f32>,
    params: vec4<f32>,
    spot_matrix: mat4x4<f32>,
    face_matrices: array<mat4x4<f32>, 6>,
}

struct LightUniforms {
    position: vec4<f32>,
    color: vec4<f32>,
    direction: vec4<f32>,
    spot: vec4<f32>,
}

struct DecalUniforms {
    inv_model: mat4x4<f32>,
    model: mat4x4<f32>,
    albedo: vec4<f32>,
    params: vec4<f32>,
    bounds: vec4<f32>,
    extra: vec4<f32>,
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
    pbr_params: vec4<f32>,          // x=metallic, y=roughness, z=opacity, w=alphaCutoff (<0 disables)
    uv_transform: vec4<f32>,        // xy=uvScale, zw=uvOffset
    map_flags: vec4<f32>,           // x=hasAlbedo, y=hasNormal, z=hasRoughness, w=hasMetallic
    parallax_params: vec4<f32>,     // x=parallaxEnabled, y=parallaxScale, z=hasHeight, w=hasEmissive
    emissive_params: vec4<f32>,     // rgb=emissiveFactor, w=unlit
    ao_params: vec4<f32>,           // x=hasAo, y=aoStrength, zw=reserved
    clearcoat_params: vec4<f32>,    // x=clearcoatFactor, y=clearcoatRoughness, z=hasClearcoatNormal
    sheen_params: vec4<f32>,        // rgb=sheenColor, w=sheenRoughness
    transmission_params: vec4<f32>, // x=transmissionFactor, y=ior
}

@group(0) @binding(0) var<uniform> ubo: FrameUniforms;
@group(0) @binding(1) var<uniform> draw_pcs: DrawUniforms;
@group(0) @binding(2) var skybox_cubemap: texture_cube<f32>;
@group(0) @binding(3) var skybox_sampler: sampler;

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
@group(2) @binding(1) var<storage, read> cluster_grid: array<vec2<u32>>;
@group(2) @binding(2) var<storage, read> cluster_indices: array<u32>;
@group(2) @binding(3) var<storage, read> decals: array<DecalUniforms>;
@group(2) @binding(4) var<storage, read> decal_cluster_grid: array<vec2<u32>>;
@group(2) @binding(5) var<storage, read> decal_cluster_indices: array<u32>;
@group(2) @binding(6) var shadow_map: texture_depth_2d_array;
@group(2) @binding(7) var shadow_sampler: sampler_comparison;
@group(2) @binding(8) var local_shadow_cubes: texture_depth_cube_array;
@group(2) @binding(9) var reflection_probe: texture_cube<f32>;
@group(2) @binding(10) var scene_history_color: texture_2d<f32>;
@group(2) @binding(11) var scene_history_depth: texture_depth_2d;

struct GiUniforms {
    origin_spacing_x: vec4<f32>,     // xyz=origin, w=spacing.x
    spacing_yz_bias_hyst: vec4<f32>, // x=spacing.y, y=spacing.z, z=bias, w=hysteresis
    dimensions: vec4<u32>,           // xyz=dims, w=probe_count
    params: vec4<f32>,               // x=enabled, y=intensity, z=ray_count, w=frame
}

struct GiProbe {
    coeffs: array<vec4<f32>, 9>,
}

@group(3) @binding(5) var<uniform> gi_ubo: GiUniforms;
@group(3) @binding(6) var<storage, read> gi_probes: array<GiProbe>;

fn eval_sh_l2_irradiance(probe: GiProbe, n: vec3<f32>) -> vec3<f32> {
    let c0 = 0.28209479 * 3.14159265;
    let c1 = 0.48860251 * 2.09439510;
    let c2_0 = 1.09254843 * 0.78539816;
    let c2_1 = 0.31539157 * 0.78539816;
    let c2_2 = 0.54627422 * 0.78539816;
    var irr = probe.coeffs[0].rgb * c0;
    irr = irr + probe.coeffs[1].rgb * (c1 * n.y);
    irr = irr + probe.coeffs[2].rgb * (c1 * n.z);
    irr = irr + probe.coeffs[3].rgb * (c1 * n.x);
    irr = irr + probe.coeffs[4].rgb * (c2_0 * n.x * n.y);
    irr = irr + probe.coeffs[5].rgb * (c2_0 * n.y * n.z);
    irr = irr + probe.coeffs[6].rgb * (c2_1 * (3.0 * n.z * n.z - 1.0));
    irr = irr + probe.coeffs[7].rgb * (c2_0 * n.x * n.z);
    irr = irr + probe.coeffs[8].rgb * (c2_2 * (n.x * n.x - n.y * n.y));
    return max(irr, vec3<f32>(0.0));
}

fn load_gi_probe_clamped(ix: i32, iy: i32, iz: i32, dx: i32, dy: i32, dz: i32) -> GiProbe {
    let cx = clamp(ix, 0, dx - 1);
    let cy = clamp(iy, 0, dy - 1);
    let cz = clamp(iz, 0, dz - 1);
    let idx = u32(cx + cy * dx + cz * dx * dy);
    let max_idx = max(arrayLength(&gi_probes), 1u) - 1u;
    return gi_probes[min(idx, max_idx)];
}

fn sample_gi_irradiance(world_pos: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    if (gi_ubo.params.x < 0.5 || gi_ubo.dimensions.w == 0u) {
        return vec3<f32>(0.0);
    }
    let dx = max(i32(gi_ubo.dimensions.x), 1);
    let dy = max(i32(gi_ubo.dimensions.y), 1);
    let dz = max(i32(gi_ubo.dimensions.z), 1);
    let spacing = max(
        vec3<f32>(gi_ubo.origin_spacing_x.w, gi_ubo.spacing_yz_bias_hyst.x, gi_ubo.spacing_yz_bias_hyst.y),
        vec3<f32>(0.05),
    );
    let biased = world_pos + n * max(gi_ubo.spacing_yz_bias_hyst.z, 0.0);
    let grid_p = (biased - gi_ubo.origin_spacing_x.xyz) / spacing;
    let max_coord = vec3<f32>(f32(dx - 1), f32(dy - 1), f32(dz - 1));
    let clamped = clamp(grid_p, vec3<f32>(0.0), max_coord);
    let i0 = vec3<i32>(floor(clamped));
    let f = clamped - vec3<f32>(i0);

    let p000 = eval_sh_l2_irradiance(load_gi_probe_clamped(i0.x,     i0.y,     i0.z,     dx, dy, dz), n);
    let p100 = eval_sh_l2_irradiance(load_gi_probe_clamped(i0.x + 1, i0.y,     i0.z,     dx, dy, dz), n);
    let p010 = eval_sh_l2_irradiance(load_gi_probe_clamped(i0.x,     i0.y + 1, i0.z,     dx, dy, dz), n);
    let p110 = eval_sh_l2_irradiance(load_gi_probe_clamped(i0.x + 1, i0.y + 1, i0.z,     dx, dy, dz), n);
    let p001 = eval_sh_l2_irradiance(load_gi_probe_clamped(i0.x,     i0.y,     i0.z + 1, dx, dy, dz), n);
    let p101 = eval_sh_l2_irradiance(load_gi_probe_clamped(i0.x + 1, i0.y,     i0.z + 1, dx, dy, dz), n);
    let p011 = eval_sh_l2_irradiance(load_gi_probe_clamped(i0.x,     i0.y + 1, i0.z + 1, dx, dy, dz), n);
    let p111 = eval_sh_l2_irradiance(load_gi_probe_clamped(i0.x + 1, i0.y + 1, i0.z + 1, dx, dy, dz), n);

    let c00 = mix(p000, p100, f.x);
    let c10 = mix(p010, p110, f.x);
    let c01 = mix(p001, p101, f.x);
    let c11 = mix(p011, p111, f.x);
    let c0 = mix(c00, c10, f.y);
    let c1 = mix(c01, c11, f.y);
    return mix(c0, c1, f.z) * max(gi_ubo.params.y, 0.0) * (1.0 / PI);
}

const POISSON_DISK: array<vec2<f32>, 16> = array<vec2<f32>, 16>(
    vec2<f32>(-0.94201624, -0.39906216),
    vec2<f32>( 0.94558609, -0.76890725),
    vec2<f32>(-0.09418410, -0.92938870),
    vec2<f32>( 0.34495938,  0.29387760),
    vec2<f32>(-0.91588581,  0.45771432),
    vec2<f32>(-0.81544232, -0.87912464),
    vec2<f32>(-0.38277543,  0.27676845),
    vec2<f32>( 0.97484398,  0.75648379),
    vec2<f32>( 0.44323325, -0.97511554),
    vec2<f32>( 0.53742981, -0.47373420),
    vec2<f32>(-0.26496911, -0.41893023),
    vec2<f32>( 0.79197514,  0.19090188),
    vec2<f32>(-0.24188840,  0.99706507),
    vec2<f32>(-0.81409955,  0.91437590),
    vec2<f32>( 0.19984126,  0.78641367),
    vec2<f32>( 0.14383161, -0.14100790),
);

struct FragmentInput {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) tex_coord: vec2<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) world_pos: vec3<f32>,
    @location(3) light_space_pos: vec4<f32>,
    @location(4) world_tangent: vec4<f32>,
}

fn distribution_ggx(n: vec3<f32>, h: vec3<f32>, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let n_dot_h = max(dot(n, h), 0.0);
    let n_dot_h2 = n_dot_h * n_dot_h;
    let denom = n_dot_h2 * (a2 - 1.0) + 1.0;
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

fn distribution_charlie(roughness: f32, n_dot_h: f32) -> f32 {
    let r = max(roughness, 0.04);
    let inv_r = 1.0 / (r * r);
    let cos2h = n_dot_h * n_dot_h;
    let sin2h = max(1.0 - cos2h, 0.0078125);
    return (2.0 + inv_r) * pow(sin2h, inv_r * 0.5) / (2.0 * PI);
}

fn visibility_ashikhmin(n_dot_v: f32, n_dot_l: f32) -> f32 {
    return 1.0 / max(4.0 * (n_dot_l + n_dot_v - n_dot_l * n_dot_v), 1e-4);
}

fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + vec3<f32>(b))) / (x * (c * x + vec3<f32>(d)) + vec3<f32>(e)), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn shadow_calculation_layer(light_space_pos: vec4<f32>, normal: vec3<f32>, light_dir: vec3<f32>, layer: i32) -> f32 {
    let proj_coords = light_space_pos.xyz / max(light_space_pos.w, 0.0001);
    // WebGPU NDC is +Y up while texture UV v=0 is at the top of the depth attachment.
    let uv = vec2<f32>(proj_coords.x * 0.5 + 0.5, 0.5 - proj_coords.y * 0.5);
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || proj_coords.z < 0.0 || proj_coords.z > 1.0) {
        return 0.0;
    }
    let bias = max(0.0015 * (1.0 - max(dot(normal, light_dir), 0.0)), 0.00035);
    let ref_depth = clamp(proj_coords.z - bias, 0.0, 1.0);
    let dims = vec2<f32>(max(textureDimensions(shadow_map, 0), vec2<u32>(1u)));
    let texel_size = vec2<f32>(1.0) / dims;
    let filter_radius = 2.0;
    var lit = 0.0;
    for (var i: i32 = 0; i < 16; i = i + 1) {
        lit = lit + textureSampleCompareLevel(
            shadow_map,
            shadow_sampler,
            uv + POISSON_DISK[i] * texel_size * filter_radius,
            layer,
            ref_depth,
        );
    }
    return 1.0 - (lit / 16.0);
}

fn shadow_calculation(frag_light_space_pos: vec4<f32>, normal: vec3<f32>, light_dir: vec3<f32>, world_pos: vec3<f32>) -> f32 {
    let cascade_count = i32(clamp(ubo.cascade_splits.w, 1.0, 3.0));
    if (cascade_count <= 1) {
        return shadow_calculation_layer(frag_light_space_pos, normal, light_dir, 0);
    }
    let dist = abs((ubo.view * vec4<f32>(world_pos, 1.0)).z);
    var layer = cascade_count - 1;
    for (var i: i32 = 0; i < 3; i = i + 1) {
        if (i >= cascade_count) {
            break;
        }
        if (dist <= ubo.cascade_splits[i]) {
            layer = i;
            break;
        }
    }
    let ls_pos = ubo.cascade_light_space[layer] * vec4<f32>(world_pos, 1.0);
    return shadow_calculation_layer(ls_pos, normal, light_dir, layer);
}

fn local_shadow_depth_ref(dist: f32, near_p: f32, far_p: f32) -> f32 {
    let n = max(near_p, 1e-4);
    let f = max(far_p, n + 1e-3);
    let d = clamp(dist, n, f);
    return clamp(f / (f - n) - (f * n) / ((f - n) * d), 0.0, 1.0);
}

fn point_local_shadow(slot: i32, world_pos: vec3<f32>) -> f32 {
    let ls = ubo.local_shadows[slot];
    let to_light = ls.position_far.xyz - world_pos;
    let dist = max(length(to_light), 1e-4);
    let dir = -to_light / dist;
    let layer = i32(ls.params.x + 0.5);
    let near_p = ls.params.z;
    let far_p = max(ls.position_far.w, near_p + 0.5);
    let major = max(abs(to_light.x), max(abs(to_light.y), abs(to_light.z)));
    let bias = max(0.008 * far_p, 0.04);
    let ref_depth = local_shadow_depth_ref(max(major - bias, near_p), near_p, far_p);
    let up_ref = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(dir.y) < 0.99);
    let tangent = normalize(cross(dir, up_ref));
    let bitangent = cross(dir, tangent);
    let dims = max(f32(textureDimensions(local_shadow_cubes, 0).x), 1.0);
    let radius = 1.5 / dims;
    var lit = 0.0;
    for (var k: i32 = 0; k < 9; k = k + 1) {
        let o = POISSON_DISK[k] * radius;
        let sample_dir = normalize(dir + tangent * o.x + bitangent * o.y);
        lit = lit + textureSampleCompareLevel(local_shadow_cubes, shadow_sampler, sample_dir, layer, ref_depth);
    }
    return 1.0 - (lit / 9.0);
}

fn spot_local_shadow(slot: i32, world_pos: vec3<f32>) -> f32 {
    let ls = ubo.local_shadows[slot];
    let clip = ls.spot_matrix * vec4<f32>(world_pos, 1.0);
    let ndc = clip.xyz / max(clip.w, 1e-6);
    if (abs(ndc.x) > 1.0 || abs(ndc.y) > 1.0 || ndc.z < 0.0 || ndc.z > 1.0) {
        return 0.0;
    }
    let s = ndc.x * 0.5 + 0.5;
    // WebGPU NDC is +Y up while texture UV v=0 is at the top of the depth attachment.
    let t = 0.5 - ndc.y * 0.5;
    let layer = i32(ls.params.x + 0.5);
    let ref_depth = clamp(ndc.z - 0.002, 0.0, 1.0);
    let dims = max(f32(textureDimensions(local_shadow_cubes, 0).x), 1.0);
    let radius = 1.5 / dims;
    var lit = 0.0;
    for (var k: i32 = 0; k < 9; k = k + 1) {
        let o = POISSON_DISK[k] * radius;
        let sample_dir = vec3<f32>(1.0, -(2.0 * (t + o.y) - 1.0), -(2.0 * (s + o.x) - 1.0));
        lit = lit + textureSampleCompareLevel(local_shadow_cubes, shadow_sampler, sample_dir, layer, ref_depth);
    }
    return 1.0 - (lit / 9.0);
}

fn local_shadow(idx: i32, world_pos: vec3<f32>) -> f32 {
    if (idx < 0 || idx >= 16 || ubo.local_shadows[idx].params.w < 0.5) {
        return 0.0;
    }
    let ltype = lights[u32(idx)].direction.w;
    if (ltype > 1.5) {
        return 0.0;
    }
    if (ltype > 0.5) {
        return spot_local_shadow(idx, world_pos);
    }
    return point_local_shadow(idx, world_pos);
}

fn decode_octahedral_dir(oct: vec2<f32>) -> vec3<f32> {
    var p = oct;
    let z = 1.0 - abs(p.x) - abs(p.y);
    if (z < 0.0) {
        let old_p = p;
        p.x = (1.0 - abs(old_p.y)) * select(-1.0, 1.0, old_p.x >= 0.0);
        p.y = (1.0 - abs(old_p.x)) * select(-1.0, 1.0, old_p.y >= 0.0);
    }
    let v = vec3<f32>(p, z);
    let len_sq = dot(v, v);
    return select(vec3<f32>(1.0, 0.0, 0.0), v * inverseSqrt(len_sq), len_sq > 1e-12);
}

fn evaluate_area_light(
    lt: LightUniforms,
    n: vec3<f32>,
    v: vec3<f32>,
    albedo: vec3<f32>,
    roughness: f32,
    metallic: f32,
    world_pos: vec3<f32>,
    f0: vec3<f32>,
    range: f32,
    ltype: f32,
) -> vec3<f32> {
    let center = lt.position.xyz;
    let a_len_sq = dot(lt.direction.xyz, lt.direction.xyz);
    let axis = select(vec3<f32>(0.0, -1.0, 0.0), lt.direction.xyz * inverseSqrt(a_len_sq), a_len_sq > 1e-12);
    let r_vec = reflect(-v, n);
    let alpha = max(roughness * roughness, 0.0016);
    var diffuse_pt = center;
    var spec_pt = center;
    var eff_radius = 0.1;
    var facing = 1.0;

    if (ltype < 2.5) {
        let hw = max(lt.spot.x, 0.0);
        let hh = max(lt.spot.y, 0.0);
        var right = decode_octahedral_dir(lt.spot.zw);
        right = right - axis * dot(right, axis);
        var r_len_sq = dot(right, right);
        if (r_len_sq <= 1e-12) {
            let fb = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(axis.x) < 0.9);
            right = fb - axis * dot(fb, axis);
            r_len_sq = dot(right, right);
        }
        right = right * inverseSqrt(max(r_len_sq, 1e-12));
        let up = normalize(cross(axis, right));

        let d = world_pos - center;
        let du = clamp(dot(d, right), -hw, hw);
        let dv = clamp(dot(d, up), -hh, hh);
        diffuse_pt = center + right * du + up * dv;

        let r_dot_n = dot(r_vec, axis);
        if (abs(r_dot_n) > 1e-4) {
            let t = dot(center - world_pos, axis) / r_dot_n;
            if (t > 0.0) {
                let hit = world_pos + r_vec * t - center;
                spec_pt = center
                    + right * clamp(dot(hit, right), -hw, hw)
                    + up * clamp(dot(hit, up), -hh, hh);
            } else {
                spec_pt = diffuse_pt;
            }
        } else {
            spec_pt = diffuse_pt;
        }
        let to_diff = diffuse_pt - world_pos;
        let diff_len = max(length(to_diff), 1e-4);
        facing = smoothstep(0.0, 0.08, dot(axis, -to_diff / diff_len));
        eff_radius = sqrt(max(hw * hh, 1e-6));
    } else {
        let hl = max(lt.spot.x, 0.0);
        let rad = max(lt.spot.y, 0.0);
        let p0 = center - axis * hl;
        let p1 = center + axis * hl;
        let seg = p1 - p0;
        let seg_len_sq = dot(seg, seg);
        let t_diff = select(0.5, clamp(dot(world_pos - p0, seg) / max(seg_len_sq, 1e-12), 0.0, 1.0), seg_len_sq > 1e-12);
        diffuse_pt = p0 + seg * t_diff;

        let l0 = p0 - world_pos;
        let r_dot_l0 = dot(r_vec, l0);
        let r_dot_ld = dot(r_vec, seg);
        let l0_dot_ld = dot(l0, seg);
        let denom = max(seg_len_sq - r_dot_ld * r_dot_ld, 1e-6);
        let t_spec = clamp((r_dot_l0 * r_dot_ld - l0_dot_ld) / denom, 0.0, 1.0);
        let closest_on_seg = l0 + seg * t_spec;
        let center_to_ray = dot(closest_on_seg, r_vec) * r_vec - closest_on_seg;
        let c2r_len = length(center_to_ray);
        spec_pt = world_pos + closest_on_seg + center_to_ray * clamp(rad / max(c2r_len, 1e-4), 0.0, 1.0);
        eff_radius = rad + 0.25 * hl;
    }

    let to_diff = diffuse_pt - world_pos;
    let dist_diff = max(length(to_diff), 1e-4);
    let ld = to_diff / dist_diff;
    let cutoff = clamp(1.0 - pow(dist_diff / range, 4.0), 0.0, 1.0);
    let atten = cutoff * cutoff / max(dist_diff * dist_diff, 1e-4);
    if (atten <= 0.0 || facing <= 0.0) {
        return vec3<f32>(0.0);
    }
    let to_spec = spec_pt - world_pos;
    let dist_spec = max(length(to_spec), 1e-4);
    let ls = to_spec / dist_spec;
    let alpha_prime = clamp(alpha + eff_radius / (2.0 * dist_spec), 0.0, 1.0);
    let norm_ratio = alpha / max(alpha_prime, 1e-4);
    let norm_factor = norm_ratio * norm_ratio;

    let hs = normalize(v + ls);
    let n_dot_ld = max(dot(n, ld), 0.0);
    let n_dot_ls = max(dot(n, ls), 0.0);
    let n_dot_v = max(dot(n, v), 0.0);
    let ndf = distribution_ggx(n, hs, roughness) * norm_factor;
    let g = geometry_smith(n, v, ls, roughness);
    let f = fresnel_schlick(max(dot(hs, v), 0.0), f0);
    let kd = (vec3<f32>(1.0) - f) * (1.0 - metallic);
    let spec = (ndf * g * f) / (4.0 * n_dot_v * n_dot_ls + 0.0001);
    let radiance = lt.color.rgb * lt.color.w * atten * facing;
    return (kd * albedo / PI * n_dot_ld + spec * n_dot_ls) * radiance;
}

fn local_light_contribution(
    idx: i32,
    n: vec3<f32>,
    v: vec3<f32>,
    albedo: vec3<f32>,
    roughness: f32,
    metallic: f32,
    world_pos: vec3<f32>,
    f0: vec3<f32>,
) -> vec3<f32> {
    let lt = lights[u32(idx)];
    let range = lt.position.w;
    if (range <= 0.0) {
        return vec3<f32>(0.0);
    }
    let ltype = lt.direction.w;
    if (ltype > 1.5) {
        return evaluate_area_light(lt, n, v, albedo, roughness, metallic, world_pos, f0, range, ltype);
    }
    let to_l = lt.position.xyz - world_pos;
    let dist = max(length(to_l), 1e-4);
    let l = to_l / dist;
    let cutoff = clamp(1.0 - pow(dist / range, 4.0), 0.0, 1.0);
    let atten = cutoff * cutoff / max(dist * dist, 1e-4);
    var spot_atten = 1.0;
    if (ltype > 0.5) {
        let cos_angle = dot(-l, lt.direction.xyz);
        spot_atten = smoothstep(lt.spot.y, lt.spot.x, cos_angle);
    }
    let h = normalize(v + l);
    let n_dot_l = max(dot(n, l), 0.0);
    let f = fresnel_schlick(max(dot(h, v), 0.0), f0);
    let spec = (distribution_ggx(n, h, roughness) * geometry_smith(n, v, l, roughness) * f)
        / (4.0 * max(dot(n, v), 0.0) * n_dot_l + 0.0001);
    let kd = (vec3<f32>(1.0) - f) * (1.0 - metallic);
    let shadow = 1.0 - local_shadow(idx, world_pos);
    return (kd * albedo / PI + spec) * lt.color.rgb * lt.color.w * atten * spot_atten * n_dot_l * shadow;
}

fn evaluate_local_lights(
    frag_xy: vec2<f32>,
    n: vec3<f32>,
    v: vec3<f32>,
    albedo: vec3<f32>,
    roughness: f32,
    metallic: f32,
    world_pos: vec3<f32>,
    f0: vec3<f32>,
) -> vec3<f32> {
    var acc = vec3<f32>(0.0);
    if (ubo.light_params.x < 0.5) {
        return acc;
    }
    let count = i32(min(u32(clamp(ubo.light_params.y, 0.0, 1024.0)), arrayLength(&lights)));
    if (count <= 0) {
        return acc;
    }
    if (arrayLength(&cluster_grid) > 0u && ubo.cluster_params.z > 0.5) {
        let tile_x = u32(max(frag_xy.x, 0.0)) / 16u;
        let tile_y = u32(max(frag_xy.y, 0.0)) / 16u;
        let grid_x = (u32(max(ubo.viewport.x, 1.0)) + 15u) / 16u;
        let grid_y = (u32(max(ubo.viewport.y, 1.0)) + 15u) / 16u;
        let near_p = max(ubo.cluster_params.x, 1e-4);
        let view_depth = max(-(ubo.view * vec4<f32>(world_pos, 1.0)).z, near_p);
        let tile_z = u32(clamp(log(view_depth / near_p) * ubo.cluster_params.w, 0.0, ubo.cluster_params.z - 1.0));
        let froxel_idx = (tile_z * grid_y + tile_y) * grid_x + tile_x;
        if (froxel_idx < arrayLength(&cluster_grid)) {
            let cell = cluster_grid[froxel_idx];
            let c_count = min(cell.y, 128u);
            let len = arrayLength(&cluster_indices);
            let max_idx = select(0u, len - 1u, len > 1u);
            for (var t: u32 = 0u; t < c_count; t = t + 1u) {
                let slot = cell.x + t;
                if (slot >= max_idx) {
                    break;
                }
                let li = i32(cluster_indices[1u + slot]);
                if (li < 0 || li >= count) {
                    continue;
                }
                acc = acc + local_light_contribution(li, n, v, albedo, roughness, metallic, world_pos, f0);
            }
            return acc;
        }
    }
    for (var i: i32 = 0; i < count; i = i + 1) {
        acc = acc + local_light_contribution(i, n, v, albedo, roughness, metallic, world_pos, f0);
    }
    return acc;
}

fn procedural_sky(dir: vec3<f32>, sun_dir: vec3<f32>) -> vec3<f32> {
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
    let mie_halo = select(0.0, pow(sun_dot, 10.0) * 0.18 + pow(sun_dot, 96.0) * 0.50, sun_dot > 0.0);
    let sun_disc = smoothstep(0.9988, 0.99965, sun_dot) * 2.4;
    sky += vec3<f32>(1.0, 0.92, 0.76) * (mie_halo + sun_disc) * above_horizon_fade;
    sky = sky / (vec3<f32>(1.0) + sky * 0.35);
    return max(sky, vec3<f32>(0.0));
}

fn sample_environment_lod(r: vec3<f32>, sun_dir: vec3<f32>, lod: f32) -> vec3<f32> {
    if (ubo.reflection_params.y > 0.5 && ubo.reflection_params.z > 0.5) {
        return textureSampleLevel(skybox_cubemap, skybox_sampler, r, lod).rgb;
    }
    if (ubo.reflection_params.y > 0.5) {
        return procedural_sky(r, sun_dir);
    }
    let sky_r = clamp(r.y * 0.5 + 0.5, 0.0, 1.0);
    return mix(vec3<f32>(0.28, 0.25, 0.21), vec3<f32>(0.65, 0.80, 0.98), sky_r);
}

fn webgpu_clip_matrix() -> mat4x4<f32> {
    return mat4x4<f32>(
        vec4<f32>(1.0, 0.0, 0.0, 0.0),
        vec4<f32>(0.0, 1.0, 0.0, 0.0),
        vec4<f32>(0.0, 0.0, 0.5, 0.0),
        vec4<f32>(0.0, 0.0, 0.5, 1.0),
    );
}

fn project_world_to_uv(world_pos: vec3<f32>) -> vec4<f32> {
    let vp = webgpu_clip_matrix() * ubo.projection * ubo.view;
    let clip = vp * vec4<f32>(world_pos, 1.0);
    if (clip.w <= 1e-5) {
        return vec4<f32>(-1.0, -1.0, -1.0, 0.0);
    }
    let ndc = clip.xyz / clip.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    let valid = uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0 && ndc.z >= 0.0 && ndc.z <= 1.0;
    return vec4<f32>(uv, ndc.z, select(0.0, 1.0, valid));
}

fn reconstruct_world_from_uv(uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let ndc_xy = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let world = ubo.inv_view_proj * vec4<f32>(ndc_xy, depth, 1.0);
    return world.xyz / max(world.w, 1e-5);
}

fn trace_screen_space_reflection(origin: vec3<f32>, n_dir: vec3<f32>, r_dir: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    if (ubo.reflection_params.w < 0.5) {
        return fallback;
    }
    let dims = textureDimensions(scene_history_depth, 0);
    if (dims.x == 0u || dims.y == 0u) {
        return fallback;
    }
    let dims_f = vec2<f32>(dims);
    let max_coord = vec2<i32>(i32(dims.x) - 1, i32(dims.y) - 1);
    let origin_proj = project_world_to_uv(origin);
    let has_origin_uv = origin_proj.w >= 0.5;
    let origin_uv = origin_proj.xy;

    // Offset ray origin along the surface normal so grazing rays clear the originating plane.
    let cam_dist = length(origin - ubo.camera_pos.xyz);
    let normal_bias = max(0.02, cam_dist * 0.004);
    var pos = origin + n_dir * normal_bias + r_dir * max(0.05, normal_bias);
    var prev_pos = pos;

    var step_len = 0.18;
    let depth_bias = 0.0005;
    let min_uv_dist = 0.012;
    var hit_color = fallback;
    var hit_weight = 0.0;
    for (var i: i32 = 0; i < 24; i = i + 1) {
        prev_pos = pos;
        pos = pos + r_dir * step_len;
        step_len = step_len * 1.12;
        let proj = project_world_to_uv(pos);
        if (proj.w < 0.5) {
            break;
        }
        let uv = proj.xy;
        let ray_depth = proj.z;
        if (i < 2 && has_origin_uv && length(uv - origin_uv) < min_uv_dist) {
            continue;
        }
        let px = clamp(vec2<i32>(uv * dims_f), vec2<i32>(0), max_coord);
        let scene_depth = textureLoad(scene_history_depth, px, 0);
        // In WebGPU [0=near, 1=far], a ray is behind a surface when ray_depth > scene_depth.
        if (scene_depth >= 0.9995 || ray_depth < scene_depth + depth_bias) {
            continue;
        }

        // Binary refinement between prev_pos (in front) and pos (behind).
        var lo = prev_pos;
        var hi = pos;
        var hit_uv = uv;
        var hit_ray_depth = ray_depth;
        var hit_scene_depth = scene_depth;
        for (var b: i32 = 0; b < 4; b = b + 1) {
            let mid = 0.5 * (lo + hi);
            let mid_proj = project_world_to_uv(mid);
            if (mid_proj.w < 0.5) {
                break;
            }
            let mid_px = clamp(vec2<i32>(mid_proj.xy * dims_f), vec2<i32>(0), max_coord);
            let mid_scene_depth = textureLoad(scene_history_depth, mid_px, 0);
            if (mid_scene_depth < 0.9995 && mid_proj.z >= mid_scene_depth + depth_bias) {
                hi = mid;
                hit_uv = mid_proj.xy;
                hit_ray_depth = mid_proj.z;
                hit_scene_depth = mid_scene_depth;
            } else {
                lo = mid;
            }
        }

        if (has_origin_uv && length(hit_uv - origin_uv) < min_uv_dist) {
            continue;
        }

        let scene_pos = reconstruct_world_from_uv(hit_uv, hit_scene_depth);
        let max_thickness = clamp(step_len * 0.75, 0.04, 0.35);
        if (length(hi - scene_pos) < max_thickness && hit_ray_depth >= hit_scene_depth + depth_bias) {
            let edge = min(hit_uv, vec2<f32>(1.0) - hit_uv);
            hit_weight = smoothstep(0.0, 0.08, min(edge.x, edge.y));
            hit_color = textureSampleLevel(scene_history_color, skybox_sampler, hit_uv, 0.0).rgb;
            break;
        }
    }
    return mix(fallback, hit_color, hit_weight);
}

fn parallax_correct_dir(world_pos: vec3<f32>, r_dir: vec3<f32>, probe_pos: vec3<f32>, box_min: vec3<f32>, box_max: vec3<f32>) -> vec3<f32> {
    let sx = select(select(-1e-6, 1e-6, r_dir.x >= 0.0), r_dir.x, abs(r_dir.x) > 1e-6);
    let sy = select(select(-1e-6, 1e-6, r_dir.y >= 0.0), r_dir.y, abs(r_dir.y) > 1e-6);
    let sz = select(select(-1e-6, 1e-6, r_dir.z >= 0.0), r_dir.z, abs(r_dir.z) > 1e-6);
    let safe_r = vec3<f32>(sx, sy, sz);
    let first_plane = (box_max - world_pos) / safe_r;
    let second_plane = (box_min - world_pos) / safe_r;
    let furthest = max(first_plane, second_plane);
    let dist = min(min(furthest.x, furthest.y), furthest.z);
    if (dist <= 0.0) {
        return r_dir;
    }
    let hit_pos = world_pos + r_dir * dist;
    let corrected = hit_pos - probe_pos;
    let len_sq = dot(corrected, corrected);
    return select(r_dir, corrected * inverseSqrt(len_sq), len_sq > 1e-12);
}

struct DecalResult {
    albedo: vec3<f32>,
    normal: vec3<f32>,
    roughness: f32,
}

fn apply_single_decal(idx: u32, world_pos: vec3<f32>, state: DecalResult) -> DecalResult {
    var out = state;
    let d = decals[idx];
    if (d.bounds.w <= 0.0) {
        return out;
    }
    let local_pos = (d.inv_model * vec4<f32>(world_pos, 1.0)).xyz;
    if (abs(local_pos.x) > 0.5 || abs(local_pos.y) > 0.5 || abs(local_pos.z) > 0.5) {
        return out;
    }
    let max_coord = max(abs(local_pos.x), max(abs(local_pos.y), abs(local_pos.z)));
    let edge_dist = max(0.5 - max_coord, 0.0);
    let fade_w = clamp(d.extra.x, 0.0, 0.5);
    let edge_alpha = select(1.0, smoothstep(0.0, fade_w, edge_dist), fade_w > 1e-5);
    let fwd_raw = d.model[2].xyz;
    let fwd_len_sq = dot(fwd_raw, fwd_raw);
    let decal_fwd = select(vec3<f32>(0.0, 0.0, 1.0), fwd_raw * inverseSqrt(fwd_len_sq), fwd_len_sq > 1e-12);
    let angle_fade = smoothstep(0.0, 0.25, dot(out.normal, decal_fwd));
    let w = clamp(d.albedo.a * edge_alpha * angle_fade, 0.0, 1.0);
    if (w <= 1e-4) {
        return out;
    }
    let d_col = max(d.albedo.rgb, vec3<f32>(0.0));
    if (d.params.w > 1.5) {
        out.albedo = out.albedo + d_col * w;
    } else if (d.params.w > 0.5) {
        out.albedo = out.albedo * (vec3<f32>(1.0) - vec3<f32>(w) + d_col * w);
    } else {
        out.albedo = mix(out.albedo, d_col, w);
    }
    let rw = clamp(d.params.y * w, 0.0, 1.0);
    out.roughness = clamp(mix(out.roughness, clamp(d.params.x, 0.04, 1.0), rw), 0.04, 1.0);
    let nw = clamp(d.params.z * w, 0.0, 1.0);
    if (nw > 1e-4) {
        out.normal = normalize(mix(out.normal, decal_fwd, nw));
    }
    return out;
}

fn apply_decals(frag_xy: vec2<f32>, world_pos: vec3<f32>, albedo: vec3<f32>, normal: vec3<f32>, roughness: f32) -> DecalResult {
    var state: DecalResult;
    state.albedo = albedo;
    state.normal = normal;
    state.roughness = roughness;
    if (ubo.decal_params.z < 0.5) {
        return state;
    }
    let count = min(u32(clamp(ubo.decal_params.x, 0.0, 256.0)), arrayLength(&decals));
    if (count == 0u) {
        return state;
    }
    if (arrayLength(&decal_cluster_grid) > 0u && ubo.cluster_params.z > 0.5) {
        let tile_x = u32(max(frag_xy.x, 0.0)) / 16u;
        let tile_y = u32(max(frag_xy.y, 0.0)) / 16u;
        let grid_x = (u32(max(ubo.viewport.x, 1.0)) + 15u) / 16u;
        let grid_y = (u32(max(ubo.viewport.y, 1.0)) + 15u) / 16u;
        let near_p = max(ubo.cluster_params.x, 1e-4);
        let view_depth = max(-(ubo.view * vec4<f32>(world_pos, 1.0)).z, near_p);
        let tile_z = u32(clamp(log(view_depth / near_p) * ubo.cluster_params.w, 0.0, ubo.cluster_params.z - 1.0));
        let froxel_idx = (tile_z * grid_y + tile_y) * grid_x + tile_x;
        if (froxel_idx < arrayLength(&decal_cluster_grid)) {
            let cell = decal_cluster_grid[froxel_idx];
            let d_count = min(cell.y, 32u);
            let len = arrayLength(&decal_cluster_indices);
            let max_idx = select(0u, len - 1u, len > 1u);
            for (var t: u32 = 0u; t < d_count; t = t + 1u) {
                let slot = cell.x + t;
                if (slot >= max_idx) {
                    break;
                }
                let di = decal_cluster_indices[1u + slot];
                if (di < count) {
                    state = apply_single_decal(di, world_pos, state);
                }
            }
            return state;
        }
    }
    for (var i: u32 = 0u; i < count; i = i + 1u) {
        state = apply_single_decal(i, world_pos, state);
    }
    return state;
}

fn parallax_occlusion_map(tex_coords: vec2<f32>, view_dir_ts: vec3<f32>, height_scale: f32) -> vec2<f32> {
    let vz = abs(view_dir_ts.z);
    if (height_scale <= 0.0 || vz < 1e-4) {
        return tex_coords;
    }
    let num_layers = mix(32.0, 8.0, clamp(vz, 0.0, 1.0));
    let layer_depth = 1.0 / num_layers;
    var current_layer_depth = 0.0;
    let p = (view_dir_ts.xy / max(vz, 0.1)) * height_scale;
    let delta_uv = p / num_layers;

    var current_uv = tex_coords;
    var current_depth = 1.0 - textureSampleLevel(height_tex, mat_sampler, current_uv, 0.0).r;
    for (var i: i32 = 0; i < 32; i = i + 1) {
        if (current_layer_depth >= current_depth || f32(i) >= num_layers) {
            break;
        }
        current_uv = current_uv - delta_uv;
        current_depth = 1.0 - textureSampleLevel(height_tex, mat_sampler, current_uv, 0.0).r;
        current_layer_depth = current_layer_depth + layer_depth;
    }

    let prev_uv = current_uv + delta_uv;
    let after_depth = current_depth - current_layer_depth;
    let before_depth =
        (1.0 - textureSampleLevel(height_tex, mat_sampler, prev_uv, 0.0).r)
        - (current_layer_depth - layer_depth);
    let denom = after_depth - before_depth;
    let weight = select(0.0, clamp(after_depth / denom, 0.0, 1.0), abs(denom) > 1e-6);
    return mix(current_uv, prev_uv, weight);
}

@fragment
fn fs_main(in: FragmentInput) -> @location(0) vec4<f32> {
    let n_len_sq = dot(in.world_normal, in.world_normal);
    let geom_n = select(vec3<f32>(0.0, 1.0, 0.0), in.world_normal * inverseSqrt(n_len_sq), n_len_sq > 1e-12);
    let v_raw = ubo.camera_pos.xyz - in.world_pos;
    let v_len_sq = dot(v_raw, v_raw);
    let v = select(vec3<f32>(0.0, 0.0, 1.0), v_raw * inverseSqrt(v_len_sq), v_len_sq > 1e-12);

    var t_vec = vec3<f32>(1.0, 0.0, 0.0);
    var b_vec = vec3<f32>(0.0, 1.0, 0.0);
    var has_tangent = false;
    let t_len_sq = dot(in.world_tangent.xyz, in.world_tangent.xyz);
    if (t_len_sq > 1e-8) {
        let t_norm = in.world_tangent.xyz * inverseSqrt(t_len_sq);
        let t_ortho = t_norm - geom_n * dot(geom_n, t_norm);
        let to_len_sq = dot(t_ortho, t_ortho);
        if (to_len_sq > 1e-8) {
            t_vec = t_ortho * inverseSqrt(to_len_sq);
            b_vec = cross(geom_n, t_vec) * select(1.0, -1.0, in.world_tangent.w < 0.0);
            has_tangent = true;
        }
    }

    var uv = in.tex_coord * mat_ubo.uv_transform.xy + mat_ubo.uv_transform.zw;
    if (has_tangent && mat_ubo.parallax_params.x > 0.5 && mat_ubo.parallax_params.z > 0.5) {
        let view_dir_ts = vec3<f32>(dot(v, t_vec), dot(v, b_vec), dot(v, geom_n));
        uv = parallax_occlusion_map(uv, view_dir_ts, mat_ubo.parallax_params.y);
    }

    let mat_color = draw_pcs.material_diffuse.rgb;
    let has_custom_tex = max(draw_pcs.material_diffuse.a, mat_ubo.map_flags.x);
    let tex_color = textureSample(diffuse_tex, mat_sampler, uv);
    var albedo = select(mat_color, tex_color.rgb, has_custom_tex > 0.5);
    if (dot(albedo, albedo) < 1e-6) {
        albedo = vec3<f32>(0.75, 0.75, 0.75);
    }

    let base_alpha = select(1.0, tex_color.a, has_custom_tex > 0.5);
    let out_alpha = clamp(base_alpha * mat_ubo.pbr_params.z, 0.0, 1.0);
    if (mat_ubo.pbr_params.w >= 0.0 && out_alpha < mat_ubo.pbr_params.w) {
        discard;
    }

    var emissive = max(mat_ubo.emissive_params.rgb, vec3<f32>(0.0));
    let emissive_sample = textureSample(emissive_tex, mat_sampler, uv).rgb;
    if (mat_ubo.parallax_params.w > 0.5) {
        emissive = emissive * max(emissive_sample, vec3<f32>(0.0));
    }

    let ao_sample = textureSample(ao_tex, mat_sampler, uv).r;
    let normal_sample = textureSample(normal_tex, mat_sampler, uv).xyz;
    let roughness_sample = textureSample(roughness_tex, mat_sampler, uv).g;
    let metallic_sample = textureSample(metallic_tex, mat_sampler, uv).b;
    let cc_normal_sample = textureSample(clearcoat_normal_tex, mat_sampler, uv).xyz;

    if (mat_ubo.emissive_params.w > 0.5) {
        var unlit_color = albedo + emissive;
        if (ubo.light_params.z > 0.5) {
            unlit_color = aces_tonemap(unlit_color);
        }
        return vec4<f32>(max(unlit_color, vec3<f32>(0.0)), out_alpha);
    }

    var ao = 1.0;
    if (mat_ubo.ao_params.x > 0.5) {
        ao = mix(1.0, clamp(ao_sample, 0.0, 1.0), clamp(mat_ubo.ao_params.y, 0.0, 1.0));
    }

    var n = geom_n;
    if (has_tangent && mat_ubo.map_flags.y > 0.5) {
        let map_n = normal_sample * 2.0 - vec3<f32>(1.0);
        n = normalize(t_vec * map_n.x + b_vec * map_n.y + geom_n * map_n.z);
    }

    var roughness = clamp(mat_ubo.pbr_params.y, 0.04, 1.0);
    if (mat_ubo.map_flags.z > 0.5) {
        roughness = clamp(roughness * roughness_sample, 0.04, 1.0);
    }

    var metallic = clamp(mat_ubo.pbr_params.x, 0.0, 1.0);
    if (mat_ubo.map_flags.w > 0.5) {
        metallic = clamp(metallic * metallic_sample, 0.0, 1.0);
    }

    let decal_state = apply_decals(in.clip_pos.xy, in.world_pos, albedo, n, roughness);
    albedo = decal_state.albedo;
    n = decal_state.normal;
    roughness = decal_state.roughness;

    let clearcoat = clamp(mat_ubo.clearcoat_params.x, 0.0, 1.0);
    let clearcoat_roughness = clamp(mat_ubo.clearcoat_params.y, 0.04, 1.0);
    var nc = geom_n;
    if (clearcoat > 0.0 && has_tangent && mat_ubo.clearcoat_params.z > 0.5) {
        let cc_map_n = cc_normal_sample * 2.0 - vec3<f32>(1.0);
        nc = normalize(t_vec * cc_map_n.x + b_vec * cc_map_n.y + geom_n * cc_map_n.z);
    }

    let sheen_color = max(mat_ubo.sheen_params.rgb, vec3<f32>(0.0));
    let sheen_roughness = clamp(mat_ubo.sheen_params.w, 0.04, 1.0);
    let has_sheen = max(sheen_color.r, max(sheen_color.g, sheen_color.b)) > 1e-4;
    let transmission = clamp(mat_ubo.transmission_params.x, 0.0, 1.0);
    let ior = clamp(mat_ubo.transmission_params.y, 1.0, 3.0);
    let ior_f0 = pow((ior - 1.0) / (ior + 1.0), 2.0);

    let l_len_sq = dot(ubo.light_pos.xyz, ubo.light_pos.xyz);
    let fallback_l = select(normalize(vec3<f32>(0.3, 0.8, 0.4)), ubo.light_pos.xyz * inverseSqrt(l_len_sq), l_len_sq > 1e-12);

    let f0 = mix(vec3<f32>(ior_f0), albedo, metallic);
    let dir_count = i32(clamp(ubo.dir_light_params.x, 0.0, 4.0));
    let primary_idx = i32(ubo.dir_light_params.y + 0.5);
    var lo = vec3<f32>(0.0);
    var clearcoat_lo = vec3<f32>(0.0);
    var sheen_lo = vec3<f32>(0.0);

    if (dir_count == 0) {
        let h = normalize(v + fallback_l);
        let ndf = distribution_ggx(n, h, roughness);
        let g = geometry_smith(n, v, fallback_l, roughness);
        let f = fresnel_schlick(max(dot(h, v), 0.0), f0);
        let spec = (ndf * g * f) / (4.0 * max(dot(n, v), 0.0) * max(dot(n, fallback_l), 0.0) + 0.0001);
        let kd = (vec3<f32>(1.0) - f) * (1.0 - metallic) * (1.0 - transmission);
        let n_dot_l = max(dot(n, fallback_l), 0.0);
        lo += (kd * albedo / PI + spec) * vec3<f32>(2.45, 2.38, 2.25) * n_dot_l;
    } else {
        for (var i: i32 = 0; i < 4; i = i + 1) {
            if (i >= dir_count) {
                break;
            }
            let dl_dir = ubo.dir_lights[i].direction;
            let dl_col = ubo.dir_lights[i].color;
            if (dl_col.w <= 0.0) {
                continue;
            }
            let d_len_sq = dot(dl_dir.xyz, dl_dir.xyz);
            let li = select(fallback_l, dl_dir.xyz * inverseSqrt(d_len_sq), d_len_sq > 1e-12);
            let hi = normalize(v + li);
            let ndf = distribution_ggx(n, hi, roughness);
            let g = geometry_smith(n, v, li, roughness);
            let f = fresnel_schlick(max(dot(hi, v), 0.0), f0);
            let spec = (ndf * g * f) / (4.0 * max(dot(n, v), 0.0) * max(dot(n, li), 0.0) + 0.0001);
            let kd = (vec3<f32>(1.0) - f) * (1.0 - metallic) * (1.0 - transmission);
            let n_dot_l = max(dot(n, li), 0.0);
            let shadow = select(
                0.0,
                shadow_calculation(in.light_space_pos, n, li, in.world_pos),
                i == primary_idx && dl_dir.w > 0.5 && ubo.light_pos.w > 0.5,
            );
            let radiance = dl_col.rgb * dl_col.w;
            lo += (1.0 - shadow) * (kd * albedo / PI + spec) * radiance * n_dot_l;

            if (clearcoat > 0.0) {
                let cc_n_dot_l = max(dot(nc, li), 0.0);
                let cc_ndf = distribution_ggx(nc, hi, clearcoat_roughness);
                let cc_g = geometry_smith(nc, v, li, clearcoat_roughness);
                let cc_f = fresnel_schlick(max(dot(hi, v), 0.0), vec3<f32>(0.04)).x;
                let cc_spec = (cc_ndf * cc_g * cc_f) / (4.0 * max(dot(nc, v), 0.0) * cc_n_dot_l + 0.0001);
                clearcoat_lo += (1.0 - shadow) * vec3<f32>(cc_spec) * radiance * cc_n_dot_l * clearcoat;
            }
            if (has_sheen) {
                let sh_d = distribution_charlie(sheen_roughness, max(dot(n, hi), 0.0));
                let sh_v = visibility_ashikhmin(max(dot(n, v), 0.0), n_dot_l);
                sheen_lo += (1.0 - shadow) * sheen_color * (sh_d * sh_v) * radiance * n_dot_l;
            }
        }
    }
    lo += evaluate_local_lights(in.clip_pos.xy, n, v, albedo, roughness, metallic, in.world_pos, f0);

    let up = n.y * 0.5 + 0.5;
    let sky_color = vec3<f32>(0.45, 0.62, 0.85);
    let ground_color = vec3<f32>(0.28, 0.25, 0.21);
    var irradiance = mix(ground_color, sky_color, up);
    let max_ibl_lod = max(ubo.light_params.w - 1.0, 0.0);
    if (ubo.reflection_params.y > 0.5 && ubo.reflection_params.z > 0.5 && ubo.light_params.w > 0.5) {
        let e = textureSampleLevel(skybox_cubemap, skybox_sampler, n, ubo.light_params.w).rgb;
        irradiance = max(e, vec3<f32>(0.0)) * 0.85 + irradiance * 0.15;
    }
    if (gi_ubo.params.x > 0.5) {
        irradiance = irradiance + sample_gi_irradiance(in.world_pos, n);
    }

    let r = reflect(-v, n);
    let f_ibl = fresnel_schlick(max(dot(n, v), 0.0), f0);
    let diffuse_ibl = (vec3<f32>(1.0) - f_ibl) * (1.0 - metallic) * (1.0 - transmission) * albedo * irradiance;

    var spec_ibl = vec3<f32>(0.0);
    if (ubo.reflection_params.x > 0.5) {
        let env = sample_environment_lod(r, fallback_l, roughness * max_ibl_lod);
        var reflected = env;
        let ssr_weight = (1.0 - roughness) * (1.0 - roughness);
        if (ssr_weight > 0.02) {
            reflected = mix(env, trace_screen_space_reflection(in.world_pos, n, r, env), ssr_weight);
        }
        if (ubo.probe_position.w > 0.0) {
            let probe_dist = length(in.world_pos - ubo.probe_position.xyz);
            let inside = 1.0 - smoothstep(ubo.probe_position.w * 0.6, ubo.probe_position.w, probe_dist);
            let probe_r = select(
                r,
                parallax_correct_dir(in.world_pos, r, ubo.probe_position.xyz, ubo.probe_box_min.xyz, ubo.probe_box_max.xyz),
                ubo.probe_box_min.w > 0.5,
            );
            let probe_col = textureSampleLevel(reflection_probe, skybox_sampler, probe_r, roughness * 4.0).rgb;
            reflected = mix(reflected, probe_col, smoothstep(0.15, 0.75, roughness) * inside);
        }
        reflected = mix(irradiance, reflected, 1.0 - roughness * 0.85);
        spec_ibl = f_ibl * reflected * (1.0 - roughness * 0.85);
    }

    var transmitted = vec3<f32>(0.0);
    if (transmission > 0.0) {
        let eta = 1.0 / ior;
        var refract_dir = refract(-v, n, eta);
        if (dot(refract_dir, refract_dir) < 1e-6) {
            refract_dir = -v;
        }
        var bg_sample = sample_environment_lod(refract_dir, fallback_l, roughness * max_ibl_lod);
        if (ubo.reflection_params.w > 0.5) {
            let refr_proj = project_world_to_uv(in.world_pos + refract_dir * 0.5);
            if (refr_proj.w > 0.5) {
                bg_sample = textureSampleLevel(scene_history_color, skybox_sampler, refr_proj.xy, 0.0).rgb;
            }
        }
        transmitted = bg_sample * albedo * (vec3<f32>(1.0) - f_ibl) * (1.0 - metallic) * transmission;
    }

    var cc_f_ibl = 0.0;
    var cc_spec_ibl = vec3<f32>(0.0);
    if (clearcoat > 0.0) {
        cc_f_ibl = fresnel_schlick(max(dot(nc, v), 0.0), vec3<f32>(0.04)).x * clearcoat;
        if (ubo.reflection_params.x > 0.5) {
            let rc = reflect(-v, nc);
            let cc_env = sample_environment_lod(rc, fallback_l, clearcoat_roughness * max_ibl_lod);
            cc_spec_ibl = cc_env * cc_f_ibl * (1.0 - clearcoat_roughness * 0.65);
        }
    }

    var sheen_ibl = vec3<f32>(0.0);
    if (has_sheen) {
        let grazing = pow(clamp(1.0 - max(dot(n, v), 0.0), 0.0, 1.0), 3.0);
        sheen_ibl = sheen_color * irradiance * grazing * 0.5;
    }

    let base_layer = ((diffuse_ibl + spec_ibl) * ao + lo + transmitted + sheen_lo + sheen_ibl) * (1.0 - cc_f_ibl);
    var color = base_layer + clearcoat_lo + cc_spec_ibl + emissive;
    if (ubo.light_params.z > 0.5) {
        color = aces_tonemap(color);
    }
    return vec4<f32>(max(color, vec3<f32>(0.0)), out_alpha);
}
