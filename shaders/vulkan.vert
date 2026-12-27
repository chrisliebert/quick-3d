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

// 4-bone linear-blend skeletal skinning buffers (B-096).
// Bound at set 3 for both main and RT graphics pipelines.
// Push-constant encoding in normalCol{0,1,2}.w keeps PushConstants at 128 bytes:
//   normalCol0.w == 0.0 -> unskinned fast path (default for all non-skinned meshes)
//   normalCol0.w >  0.5 -> paletteBase = uint(normalCol0.w + 0.5) - 1u
//   normalCol1.w        -> signed influence index offset relative to gl_VertexIndex
//   normalCol2.w        -> active joint count in the selected skin palette
struct SkinInfluence {
    uvec4 joints;
    vec4 weights;
};

layout(set = 3, binding = 0, std430) readonly buffer SkinPalette {
    mat4 skinMatrices[];
};

layout(set = 3, binding = 1, std430) readonly buffer SkinInfluences {
    SkinInfluence skinInfluences[];
};

void applySkinning(
    vec3 inPos,
    vec3 inNorm,
    vec3 inTan,
    out vec3 outPos,
    out vec3 outNorm,
    out vec3 outTan
) {
    outPos = inPos;
    outNorm = inNorm;
    outTan = inTan;
    if (pcs.normalCol0.w <= 0.5) {
        return;
    }
    uint paletteBase = uint(pcs.normalCol0.w + 0.5) - 1u;
    int infIdxSigned = int(pcs.normalCol1.w) + int(gl_VertexIndex);
    if (infIdxSigned < 0) {
        return;
    }
    uint jointCount = uint(max(pcs.normalCol2.w + 0.5, 0.0));
    if (jointCount == 0u) {
        return;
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
        return;
    }
    mat4 skinMat = blended * (1.0 / weightSum);
    outPos = (skinMat * vec4(inPos, 1.0)).xyz;
    vec3 nRaw = mat3(skinMat) * inNorm;
    float nLenSq = dot(nRaw, nRaw);
    outNorm = (nLenSq > 1e-12) ? normalize(nRaw) : inNorm;
    vec3 tRaw = mat3(skinMat) * inTan;
    float tLenSq = dot(tRaw, tRaw);
    outTan = (tLenSq > 1e-12) ? normalize(tRaw) : inTan;
}

void main() {
    vec3 localPos;
    vec3 localNormal;
    vec3 localTangent;
    applySkinning(inPosition, inNormal, inTangent.xyz, localPos, localNormal, localTangent);

    mat4 instModel = mat4(inInstCol0, inInstCol1, inInstCol2, inInstCol3);
    mat4 worldMat = pcs.model * instModel;
    vec4 worldPos = worldMat * vec4(localPos, 1.0);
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
    fragNormal = normalMat * mat3(instModel) * localNormal;
    fragTangent = vec4(mat3(worldMat) * localTangent, inTangent.w);
    fragWorldPos = worldPos.xyz;
    fragPosLightSpace = ubo.lightSpaceMatrix * worldPos;
}
