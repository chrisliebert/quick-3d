#version 450

layout(location = 0) in vec3 inPosition;

layout(location = 4) in vec4 inInstCol0;
layout(location = 5) in vec4 inInstCol1;
layout(location = 6) in vec4 inInstCol2;
layout(location = 7) in vec4 inInstCol3;

struct LocalShadowUniforms {
    vec4 positionFar;
    vec4 params;
    mat4 spotMatrix;
    mat4 faceMatrices[6];
};

layout(set = 0, binding = 2) uniform FrameUniforms {
    mat4 projection;
    mat4 view;
    mat4 lightSpaceMatrix;
    vec4 lightPos;
    vec4 cameraPos;
    vec4 reflectionParams;
    vec4 viewport;
    mat4 invViewProj;
    vec4 lightParams;
    vec4 lights[16 * 4];
    mat4 cascadeLightSpace[3];
    vec4 cascadeSplits;
    vec4 probePosition;
    LocalShadowUniforms localShadows[16];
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
    // pcs.materialDiffuse.x selects the cascade layer being rendered (0 when single-cascade);
    // values >= 1000 address local-light shadow face (x - 1000) of light slot materialDiffuse.y.
    float selector = pcs.materialDiffuse.x;
    mat4 lightSpace;
    if (selector >= 1000.0) {
        int face = int(selector) - 1000;
        int slot = int(pcs.materialDiffuse.y);
        lightSpace = ubo.localShadows[slot].faceMatrices[face];
    } else {
        int cascade = int(clamp(selector, 0.0, 2.0));
        lightSpace = (ubo.cascadeSplits.w > 1.5) ? ubo.cascadeLightSpace[cascade] : ubo.lightSpaceMatrix;
    }
    gl_Position = lightSpace * pcs.model * instModel * vec4(inPosition, 1.0);
}
