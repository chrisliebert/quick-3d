// Copyright (C) 2016-2026 Chris Liebert
// WebGPU port of `shaders/gpu_frustum_cull.comp` (B-161).

struct CullObject {
    sphere_center_radius: vec4<f32>,
    aabb_min: vec4<f32>,
    aabb_max: vec4<f32>,
    cmd0: vec4<u32>,
    cmd1: vec4<u32>,
}

struct CullUniforms {
    view_proj: mat4x4<f32>,
    frustum_planes: array<vec4<f32>, 6>,
    hiz_params: vec4<f32>,
    object_params: vec4<u32>,
}

@group(0) @binding(0) var<uniform> ubo: CullUniforms;
@group(0) @binding(1) var<storage, read> objects: array<CullObject>;
@group(0) @binding(2) var<storage, read_write> commands: array<u32>;
@group(0) @binding(3) var<storage, read_write> draw_counts: array<atomic<u32>>;
@group(0) @binding(4) var hiz_pyramid: texture_2d<f32>;
@group(0) @binding(5) var hiz_sampler: sampler;

fn sphere_in_frustum(center: vec3<f32>, radius: f32) -> bool {
    for (var i: i32 = 0; i < 6; i = i + 1) {
        let p = ubo.frustum_planes[i];
        if (dot(p.xyz, center) + p.w < -radius) {
            return false;
        }
    }
    return true;
}

fn aabb_in_frustum(aabb_min: vec3<f32>, aabb_max: vec3<f32>) -> bool {
    for (var i: i32 = 0; i < 6; i = i + 1) {
        let p = ubo.frustum_planes[i];
        let positive = vec3<f32>(
            select(aabb_min.x, aabb_max.x, p.x >= 0.0),
            select(aabb_min.y, aabb_max.y, p.y >= 0.0),
            select(aabb_min.z, aabb_max.z, p.z >= 0.0),
        );
        if (dot(p.xyz, positive) + p.w < 0.0) {
            return false;
        }
    }
    return true;
}

fn hiz_occluded(aabb_min: vec3<f32>, aabb_max: vec3<f32>) -> bool {
    var corners: array<vec3<f32>, 8>;
    corners[0] = vec3<f32>(aabb_min.x, aabb_min.y, aabb_min.z);
    corners[1] = vec3<f32>(aabb_max.x, aabb_min.y, aabb_min.z);
    corners[2] = vec3<f32>(aabb_min.x, aabb_max.y, aabb_min.z);
    corners[3] = vec3<f32>(aabb_max.x, aabb_max.y, aabb_min.z);
    corners[4] = vec3<f32>(aabb_min.x, aabb_min.y, aabb_max.z);
    corners[5] = vec3<f32>(aabb_max.x, aabb_min.y, aabb_max.z);
    corners[6] = vec3<f32>(aabb_min.x, aabb_max.y, aabb_max.z);
    corners[7] = vec3<f32>(aabb_max.x, aabb_max.y, aabb_max.z);

    var min_u = 1e9;
    var min_v = 1e9;
    var max_u = -1e9;
    var max_v = -1e9;
    var min_z = 1e9;
    for (var i: i32 = 0; i < 8; i = i + 1) {
        let clip = ubo.view_proj * vec4<f32>(corners[i], 1.0);
        if (clip.w <= 1e-5) {
            return false;
        }
        let ndc = clip.xyz / clip.w;
        let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
        min_u = min(min_u, uv.x);
        min_v = min(min_v, uv.y);
        max_u = max(max_u, uv.x);
        max_v = max(max_v, uv.y);
        min_z = min(min_z, ndc.z);
    }

    let uv_min = clamp(vec2<f32>(min_u, min_v), vec2<f32>(0.0), vec2<f32>(1.0));
    let uv_max = clamp(vec2<f32>(max_u, max_v), vec2<f32>(0.0), vec2<f32>(1.0));
    let z_min = clamp(min_z, 0.0, 1.0);
    let span = max(max((uv_max.x - uv_min.x) * max(ubo.hiz_params.x, 1.0),
                       (uv_max.y - uv_min.y) * max(ubo.hiz_params.y, 1.0)), 1.0);
    let mip = clamp(ceil(log2(span)), 0.0, max(ubo.hiz_params.z - 1.0, 0.0));

    let d00 = textureSampleLevel(hiz_pyramid, hiz_sampler, vec2<f32>(uv_min.x, uv_min.y), mip).r;
    let d10 = textureSampleLevel(hiz_pyramid, hiz_sampler, vec2<f32>(uv_max.x, uv_min.y), mip).r;
    let d01 = textureSampleLevel(hiz_pyramid, hiz_sampler, vec2<f32>(uv_min.x, uv_max.y), mip).r;
    let d11 = textureSampleLevel(hiz_pyramid, hiz_sampler, vec2<f32>(uv_max.x, uv_max.y), mip).r;
    let occ_depth = max(max(d00, d10), max(d01, d11));
    return z_min > (occ_depth + 1e-4);
}

fn write_command(slot: u32, cmd0: vec4<u32>, first_instance: u32, instance_count: u32) {
    let base = slot * 5u;
    commands[base + 0u] = cmd0.x;
    commands[base + 1u] = instance_count;
    commands[base + 2u] = cmd0.z;
    commands[base + 3u] = cmd0.w;
    commands[base + 4u] = first_instance;
}

@compute @workgroup_size(64, 1, 1)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= ubo.object_params.x) {
        return;
    }
    let obj = objects[idx];
    let force_visible = (obj.cmd1.w & 1u) != 0u;
    var visible = obj.cmd0.x > 0u && obj.cmd0.y > 0u;

    if (visible && !force_visible) {
        if (obj.sphere_center_radius.w > 0.0) {
            visible = sphere_in_frustum(obj.sphere_center_radius.xyz, obj.sphere_center_radius.w);
        }
        if (visible) {
            visible = aabb_in_frustum(obj.aabb_min.xyz, obj.aabb_max.xyz);
        }
        if (visible && ubo.hiz_params.w > 0.5) {
            visible = !hiz_occluded(obj.aabb_min.xyz, obj.aabb_max.xyz);
        }
    }

    if (ubo.object_params.z != 0u) {
        if (visible) {
            let local_slot = atomicAdd(&draw_counts[obj.cmd1.y], 1u);
            let out_slot = obj.cmd1.z + local_slot;
            if (out_slot < ubo.object_params.y) {
                write_command(out_slot, obj.cmd0, obj.cmd1.x, obj.cmd0.y);
            }
        }
    } else if (idx < ubo.object_params.y) {
        write_command(idx, obj.cmd0, obj.cmd1.x, select(0u, obj.cmd0.y, visible));
    }
}
