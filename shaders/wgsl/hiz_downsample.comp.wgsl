// Copyright (C) 2016-2026 Chris Liebert
// WebGPU port of `shaders/hiz_downsample.comp` (B-161).

struct HizParams {
    src_dst: vec4<u32>,
    params: vec4<u32>,
}

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var dst_mip: texture_storage_2d<r32float, write>;
@group(0) @binding(2) var<uniform> pcs: HizParams;

fn fetch_depth(p: vec2<i32>, max_coord: vec2<i32>) -> f32 {
    return textureLoad(src_tex, clamp(p, vec2<i32>(0), max_coord), 0).r;
}

@compute @workgroup_size(8, 8, 1)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dst_coord = vec2<i32>(gid.xy);
    let dst_size = vec2<i32>(pcs.src_dst.zw);
    if (dst_coord.x >= dst_size.x || dst_coord.y >= dst_size.y) {
        return;
    }
    let src_size = vec2<i32>(pcs.src_dst.xy);
    let max_coord = max(src_size - vec2<i32>(1), vec2<i32>(0));

    var d: f32;
    if (pcs.params.x == 0u) {
        d = fetch_depth(dst_coord, max_coord);
    } else {
        let s = dst_coord * 2;
        d = fetch_depth(s, max_coord);
        d = max(d, fetch_depth(s + vec2<i32>(1, 0), max_coord));
        d = max(d, fetch_depth(s + vec2<i32>(0, 1), max_coord));
        d = max(d, fetch_depth(s + vec2<i32>(1, 1), max_coord));

        let extra_x = src_size.x > 1 && (src_size.x & 1) != 0 && dst_coord.x == dst_size.x - 1;
        let extra_y = src_size.y > 1 && (src_size.y & 1) != 0 && dst_coord.y == dst_size.y - 1;
        if (extra_x) {
            d = max(d, fetch_depth(s + vec2<i32>(2, 0), max_coord));
            d = max(d, fetch_depth(s + vec2<i32>(2, 1), max_coord));
        }
        if (extra_y) {
            d = max(d, fetch_depth(s + vec2<i32>(0, 2), max_coord));
            d = max(d, fetch_depth(s + vec2<i32>(1, 2), max_coord));
        }
        if (extra_x && extra_y) {
            d = max(d, fetch_depth(s + vec2<i32>(2, 2), max_coord));
        }
    }
    textureStore(dst_mip, dst_coord, vec4<f32>(d, 0.0, 0.0, 0.0));
}
