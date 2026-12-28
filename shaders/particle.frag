#version 450

// Soft radial billboard/ribbon particle fragment shader (B-152).

layout(location = 0) in vec2 fragUv;
layout(location = 1) in vec4 fragColor;

layout(location = 0) out vec4 outColor;

void main() {
    vec2 centered = fragUv * 2.0 - 1.0;
    float r2 = dot(centered, centered);
    if (r2 > 1.0) {
        discard;
    }
    float falloff = (1.0 - r2) * (1.0 - r2);
    float alpha = clamp(fragColor.a * falloff, 0.0, 1.0);
    if (alpha < 0.004) {
        discard;
    }
    outColor = vec4(max(fragColor.rgb, vec3(0.0)), alpha);
}
