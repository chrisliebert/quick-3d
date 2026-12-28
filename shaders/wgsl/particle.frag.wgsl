// Copyright (C) 2016-2026 Chris Liebert
// WebGPU port of `shaders/particle.frag` (B-161).

@fragment
fn fs_main(
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
) -> @location(0) vec4<f32> {
    let centered = uv * 2.0 - vec2<f32>(1.0);
    let r2 = dot(centered, centered);
    if (r2 > 1.0) {
        discard;
    }
    let falloff = (1.0 - r2) * (1.0 - r2);
    let alpha = clamp(color.a * falloff, 0.0, 1.0);
    if (alpha < 0.004) {
        discard;
    }
    return vec4<f32>(max(color.rgb, vec3<f32>(0.0)), alpha);
}
