#version 450

layout(location = 0) in vec3 inPosition;

layout(location = 4) in vec4 inInstCol0;
layout(location = 5) in vec4 inInstCol1;
layout(location = 6) in vec4 inInstCol2;
layout(location = 7) in vec4 inInstCol3;

layout(set = 0, binding = 2) uniform FrameUniforms {
    mat4 projection;
    mat4 view;
    mat4 lightSpaceMatrix;
    vec4 lightPos;
    vec4 cameraPos;
} ubo;

layout(push_constant) uniform PushConstants {
    mat4 model;
    vec4 normalCol0;
    vec4 normalCol1;
    vec4 normalCol2;
    vec4 materialDiffuse;
} pcs;

void main() {
    mat4 instModel = mat4(inInstCol0, inInstCol1, inInstCol2, inInstCol3);
    gl_Position = ubo.lightSpaceMatrix * pcs.model * instModel * vec4(inPosition, 1.0);
}
