// Copyright (C) 2016-2026 Chris Liebert
// WebGPU port of `shaders/vulkan_light_cull.comp` (B-161).
// Forward3D 16x16x16 logarithmic froxel light & decal culling compute shader.

const TILE_SIZE: u32 = 16u;
const MAX_LIGHTS: u32 = 1024u;
const MAX_LIGHTS_PER_CLUSTER: u32 = 128u;
const MAX_DECALS: u32 = 256u;
const MAX_DECALS_PER_CLUSTER: u32 = 32u;
const BATCH_SIZE: u32 = 256u;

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

struct LightCullUniforms {
    projection: mat4x4<f32>,
    view: mat4x4<f32>,
    viewport: vec4<f32>,
    light_params: vec4<f32>,
    cluster_params: vec4<f32>,
    decal_params: vec4<f32>,
}

@group(0) @binding(0) var<uniform> ubo: LightCullUniforms;
@group(0) @binding(1) var<storage, read_write> cluster_grid: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> lights: array<LightUniforms>;
@group(0) @binding(3) var<storage, read_write> cluster_indices: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read> decals: array<DecalUniforms>;
@group(0) @binding(5) var<storage, read_write> decal_cluster_grid: array<vec2<u32>>;
@group(0) @binding(6) var<storage, read_write> decal_cluster_indices: array<atomic<u32>>;

var<workgroup> shared_light_positions: array<vec4<f32>, 256>;
var<workgroup> shared_decal_bounds: array<vec4<f32>, 256>;

@compute @workgroup_size(4, 4, 4)
fn cs_main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) local_idx: u32,
) {
    let tile_x = gid.x;
    let tile_y = gid.y;
    let tile_z = gid.z;
    let grid_x = (u32(ubo.viewport.x) + TILE_SIZE - 1u) / TILE_SIZE;
    let grid_y = (u32(ubo.viewport.y) + TILE_SIZE - 1u) / TILE_SIZE;
    let z_slices = max(u32(ubo.cluster_params.z + 0.5), 1u);
    let valid_froxel = tile_x < grid_x && tile_y < grid_y && tile_z < z_slices;

    var planes: array<vec4<f32>, 6>;
    if (valid_froxel) {
        let m = transpose(ubo.projection);
        let width = max(ubo.viewport.x, 1.0);
        let height = max(ubo.viewport.y, 1.0);
        let x0 = (f32(tile_x) * f32(TILE_SIZE)) / width * 2.0 - 1.0;
        let x1 = min(f32(tile_x + 1u) * f32(TILE_SIZE), width) / width * 2.0 - 1.0;
        let y0 = 1.0 - (f32(tile_y) * f32(TILE_SIZE)) / height * 2.0;
        let y1 = 1.0 - min(f32(tile_y + 1u) * f32(TILE_SIZE), height) / height * 2.0;

        planes[0] = m[0] - m[3] * x0;
        planes[1] = m[3] * x1 - m[0];
        planes[2] = m[1] - m[3] * y1;
        planes[3] = m[3] * y0 - m[1];
        for (var j: i32 = 0; j < 4; j = j + 1) {
            planes[j] = planes[j] / max(length(planes[j].xyz), 1e-6);
        }

        let near_p = max(ubo.cluster_params.x, 1e-4);
        let far_p = max(ubo.cluster_params.y, near_p + 1e-3);
        let ratio = far_p / near_p;
        let slice_near = near_p * pow(ratio, f32(tile_z) / f32(z_slices));
        let slice_far = near_p * pow(ratio, f32(tile_z + 1u) / f32(z_slices));
        planes[4] = vec4<f32>(0.0, 0.0, -1.0, -slice_near);
        planes[5] = vec4<f32>(0.0, 0.0,  1.0,  slice_far);
    }

    let light_count = min(u32(clamp(ubo.light_params.y, 0.0, f32(MAX_LIGHTS))), arrayLength(&lights));
    var local_count: u32 = 0u;
    var local_indices: array<u32, 128>;

    for (var batch_start: u32 = 0u; batch_start < light_count; batch_start = batch_start + BATCH_SIZE) {
        let batch_count = min(BATCH_SIZE, light_count - batch_start);
        for (var li: u32 = local_idx; li < batch_count; li = li + 64u) {
            let lt = lights[batch_start + li];
            var cull_radius = lt.position.w;
            if (cull_radius > 0.0) {
                if (lt.direction.w > 2.5) {
                    cull_radius = cull_radius + max(lt.spot.x, 0.0) + max(lt.spot.y, 0.0);
                } else if (lt.direction.w > 1.5) {
                    cull_radius = cull_radius + length(max(lt.spot.xy, vec2<f32>(0.0)));
                }
            }
            shared_light_positions[li] = vec4<f32>(lt.position.xyz, cull_radius);
        }
        workgroupBarrier();

        if (valid_froxel) {
            for (var k: u32 = 0u; k < batch_count && local_count < MAX_LIGHTS_PER_CLUSTER; k = k + 1u) {
                let p = shared_light_positions[k];
                if (p.w <= 0.0) {
                    continue;
                }
                let center = ubo.view * vec4<f32>(p.xyz, 1.0);
                var inside = true;
                for (var j: i32 = 0; j < 6; j = j + 1) {
                    if (dot(planes[j].xyz, center.xyz) + planes[j].w < -p.w) {
                        inside = false;
                        break;
                    }
                }
                if (inside) {
                    local_indices[local_count] = batch_start + k;
                    local_count = local_count + 1u;
                }
            }
        }
        workgroupBarrier();
    }

    if (valid_froxel) {
        let froxel_idx = (tile_z * grid_y + tile_y) * grid_x + tile_x;
        if (froxel_idx < arrayLength(&cluster_grid)) {
            if (local_count == 0u) {
                cluster_grid[froxel_idx] = vec2<u32>(0u, 0u);
            } else {
                let len = arrayLength(&cluster_indices);
                let max_idx = select(0u, len - 1u, len > 1u);
                let base_offset = atomicAdd(&cluster_indices[0], local_count);
                if (base_offset >= max_idx) {
                    cluster_grid[froxel_idx] = vec2<u32>(0u, 0u);
                } else {
                    let write_count = min(local_count, max_idx - base_offset);
                    for (var i: u32 = 0u; i < write_count; i = i + 1u) {
                        atomicStore(&cluster_indices[1u + base_offset + i], local_indices[i]);
                    }
                    cluster_grid[froxel_idx] = vec2<u32>(base_offset, write_count);
                }
            }
        }
    }

    let decal_count = min(u32(clamp(ubo.decal_params.x, 0.0, f32(MAX_DECALS))), arrayLength(&decals));
    var local_decal_count: u32 = 0u;
    var local_decal_indices: array<u32, 32>;

    for (var batch_start: u32 = 0u; batch_start < decal_count; batch_start = batch_start + BATCH_SIZE) {
        let batch_count = min(BATCH_SIZE, decal_count - batch_start);
        for (var di: u32 = local_idx; di < batch_count; di = di + 64u) {
            shared_decal_bounds[di] = decals[batch_start + di].bounds;
        }
        workgroupBarrier();

        if (valid_froxel) {
            for (var k: u32 = 0u; k < batch_count && local_decal_count < MAX_DECALS_PER_CLUSTER; k = k + 1u) {
                let b = shared_decal_bounds[k];
                if (b.w <= 0.0) {
                    continue;
                }
                let center = ubo.view * vec4<f32>(b.xyz, 1.0);
                var inside = true;
                for (var j: i32 = 0; j < 6; j = j + 1) {
                    if (dot(planes[j].xyz, center.xyz) + planes[j].w < -b.w) {
                        inside = false;
                        break;
                    }
                }
                if (inside) {
                    local_decal_indices[local_decal_count] = batch_start + k;
                    local_decal_count = local_decal_count + 1u;
                }
            }
        }
        workgroupBarrier();
    }

    if (valid_froxel) {
        let froxel_idx = (tile_z * grid_y + tile_y) * grid_x + tile_x;
        if (froxel_idx < arrayLength(&decal_cluster_grid)) {
            if (local_decal_count == 0u) {
                decal_cluster_grid[froxel_idx] = vec2<u32>(0u, 0u);
            } else {
                let len = arrayLength(&decal_cluster_indices);
                let max_idx = select(0u, len - 1u, len > 1u);
                let base_offset = atomicAdd(&decal_cluster_indices[0], local_decal_count);
                if (base_offset >= max_idx) {
                    decal_cluster_grid[froxel_idx] = vec2<u32>(0u, 0u);
                } else {
                    let write_count = min(local_decal_count, max_idx - base_offset);
                    for (var i: u32 = 0u; i < write_count; i = i + 1u) {
                        atomicStore(&decal_cluster_indices[1u + base_offset + i], local_decal_indices[i]);
                    }
                    decal_cluster_grid[froxel_idx] = vec2<u32>(base_offset, write_count);
                }
            }
        }
    }
}
