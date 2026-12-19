#version 450

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inTexCoord;
layout(location = 3) in vec4 inTangent;

// Per-instance model matrix (binding 1, VertexInputRate::INSTANCE).
// Defaults to identity when a mesh has no custom instance buffer.
layout(location = 4) in vec4 inInstCol0;
layout(location = 5) in vec4 inInstCol1;
layout(location = 6) in vec4 inInstCol2;
layout(location = 7) in vec4 inInstCol3;

layout(location = 0) out vec2 fragTexCoord;
layout(location = 1) out vec3 fragNormal;
layout(location = 2) out vec3 fragWorldPos;
layout(location = 3) out vec4 fragPosLightSpace;
layout(location = 4) out vec4 fragTangent;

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
    mat4 worldMat = pcs.model * instModel;
    vec4 worldPos = worldMat * vec4(inPosition, 1.0);
    vec4 viewPos = ubo.view * worldPos;

    mat4 clip = mat4(
        1.0,  0.0, 0.0, 0.0,
        0.0, -1.0, 0.0, 0.0,
        0.0,  0.0, 0.5, 0.0,
        0.0,  0.0, 0.5, 1.0
    );

    gl_Position = clip * ubo.projection * viewPos;
    fragTexCoord = vec2(inTexCoord.x, 1.0 - inTexCoord.y);
    mat3 normalMat = mat3(pcs.normalCol0.xyz, pcs.normalCol1.xyz, pcs.normalCol2.xyz);
    fragNormal = normalMat * mat3(instModel) * inNormal;
    fragTangent = vec4(mat3(worldMat) * inTangent.xyz, inTangent.w);
    fragWorldPos = worldPos.xyz;
    fragPosLightSpace = ubo.lightSpaceMatrix * worldPos;
}
