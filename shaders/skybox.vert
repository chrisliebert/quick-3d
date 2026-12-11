#version 450

layout(location = 0) in vec3 inPosition;

layout(location = 0) out vec3 fragDir;

layout(set = 0, binding = 2) uniform FrameUniforms {
    mat4 projection;
    mat4 view;
    mat4 lightSpaceMatrix;
    vec4 lightPos;
} ubo;

void main() {
    fragDir = inPosition;

    mat4 rotView = mat4(mat3(ubo.view));
    mat4 clip = mat4(
        1.0,  0.0, 0.0, 0.0,
        0.0, -1.0, 0.0, 0.0,
        0.0,  0.0, 0.5, 0.0,
        0.0,  0.0, 0.5, 1.0
    );

    vec4 clipPos = clip * ubo.projection * rotView * vec4(inPosition, 1.0);
    gl_Position = clipPos.xyww;
}
