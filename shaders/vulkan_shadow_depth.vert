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

// 4-bone linear-blend skeletal skinning buffers (B-096), bound at set 1 in the shadow pipeline.
struct SkinInfluence {
    uvec4 joints;
    vec4 weights;
};

layout(set = 1, binding = 0, std430) readonly buffer SkinPalette {
    mat4 skinMatrices[];
};

layout(set = 1, binding = 1, std430) readonly buffer SkinInfluences {
    SkinInfluence skinInfluences[];
};

// Morph target / blend shape buffers (B-158), bound alongside skinning at set 1 in shadow pipeline.
struct MorphDelta {
    vec4 posDelta;
    vec4 normDelta;
    vec4 tanDelta;
};

layout(set = 1, binding = 2, std140) uniform MorphParams {
    uvec4 params; // x = targetCount, y = vertexCount, z = baseVertex, w = deltaBase
    uvec4 extra;  // x = weightBase
} morphParams;

layout(set = 1, binding = 3, std430) readonly buffer MorphDeltas {
    MorphDelta morphDeltas[];
};

layout(set = 1, binding = 4, std430) readonly buffer MorphWeights {
    float morphWeights[];
};

vec3 applyMorphTargetsPos(vec3 inPos) {
    uint targetCount = morphParams.params.x;
    if (targetCount == 0u) {
        return inPos;
    }
    uint vertexCount = morphParams.params.y;
    int localVertSigned = int(gl_VertexIndex) - int(morphParams.params.z);
    if (localVertSigned < 0 || uint(localVertSigned) >= vertexCount) {
        return inPos;
    }
    uint localVert = uint(localVertSigned);
    uint deltaBase = morphParams.params.w;
    uint weightBase = morphParams.extra.x;
    vec3 dPos = vec3(0.0);
    for (uint t = 0u; t < targetCount; ++t) {
        float w = morphWeights[weightBase + t];
        if (abs(w) <= 1e-6) {
            continue;
        }
        dPos += morphDeltas[deltaBase + t * vertexCount + localVert].posDelta.xyz * w;
    }
    return inPos + dPos;
}

vec3 applySkinningPos(vec3 inPos) {
    if (pcs.normalCol0.w <= 0.5) {
        return inPos;
    }
    uint paletteBase = uint(pcs.normalCol0.w + 0.5) - 1u;
    int infIdxSigned = int(pcs.normalCol1.w) + int(gl_VertexIndex);
    if (infIdxSigned < 0) {
        return inPos;
    }
    uint jointCount = uint(max(pcs.normalCol2.w + 0.5, 0.0));
    if (jointCount == 0u) {
        return inPos;
    }
    SkinInfluence inf = skinInfluences[uint(infIdxSigned)];
    mat4 blended = mat4(0.0);
    float weightSum = 0.0;
    for (int i = 0; i < 4; ++i) {
        float w = inf.weights[i];
        uint j = inf.joints[i];
        if (w > 0.0 && j < jointCount) {
            blended += skinMatrices[paletteBase + j] * w;
            weightSum += w;
        }
    }
    if (weightSum <= 1e-6) {
        return inPos;
    }
    mat4 skinMat = blended * (1.0 / weightSum);
    return (skinMat * vec4(inPos, 1.0)).xyz;
}

void main() {
    vec3 morphedPos = applyMorphTargetsPos(inPosition);
    vec3 localPos = applySkinningPos(morphedPos);
    mat4 instModel = mat4(inInstCol0, inInstCol1, inInstCol2, inInstCol3);
    // pcs.materialDiffuse.x selects the cascade layer being rendered (0 when single-cascade);
    // values >= 1000 address local-light shadow face (x - 1000) of light slot materialDiffuse.y.
    float selector = pcs.materialDiffuse.x;
    mat4 lightSpace;
    if (selector >= 1000.0) {
        int face = clamp(int(selector - 1000.0 + 0.5), 0, 5);
        int slot = clamp(int(pcs.materialDiffuse.y + 0.5), 0, 15);
        lightSpace = ubo.localShadows[slot].faceMatrices[face];
    } else {
        int cascade = int(clamp(selector, 0.0, 2.0));
        lightSpace = (ubo.cascadeSplits.w > 1.5) ? ubo.cascadeLightSpace[cascade] : ubo.lightSpaceMatrix;
    }
    gl_Position = lightSpace * pcs.model * instModel * vec4(localPos, 1.0);
}
