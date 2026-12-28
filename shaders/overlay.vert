#version 450

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec4 inColor;

layout(location = 0) out vec4 fragColor;

layout(push_constant) uniform OverlayPushConstants {
    mat4 viewProj;
    vec4 params; // x = relative depth bias (perspective), y = constant NDC bias (ortho)
} pcs;

void main() {
    mat4 clip = mat4(
        1.0,  0.0, 0.0, 0.0,
        0.0, -1.0, 0.0, 0.0,
        0.0,  0.0, 0.5, 0.0,
        0.0,  0.0, 0.5, 1.0
    );
    vec4 pos = clip * pcs.viewProj * vec4(inPosition, 1.0);
    // Pull depth-tested selection wireframes slightly toward the camera so coplanar
    // edges never z-fight against the resolved depth buffer (GH #52).
    float bias = pcs.params.x * max(pos.w - pos.z, 0.0) + pcs.params.y * pos.w;
    pos.z = max(0.0, pos.z - bias);
    gl_Position = pos;
    fragColor = inColor;
}
