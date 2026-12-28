// Copyright (C) 2016-2026 Chris Liebert
// WebGPU port of `shaders/overlay.frag` (B-161).

@fragment
fn fs_main(@location(0) color: vec4<f32>) -> @location(0) vec4<f32> {
    return color;
}
