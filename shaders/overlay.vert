#version 450

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec4 inColor;

layout(location = 0) out vec4 fragColor;

layout(push_constant) uniform OverlayPushConstants {
    mat4 viewProj;
} pcs;

void main() {
    mat4 clip = mat4(
        1.0,  0.0, 0.0, 0.0,
        0.0, -1.0, 0.0, 0.0,
        0.0,  0.0, 0.5, 0.0,
        0.0,  0.0, 0.5, 1.0
    );
    gl_Position = clip * pcs.viewProj * vec4(inPosition, 1.0);
    fragColor = inColor;
}
