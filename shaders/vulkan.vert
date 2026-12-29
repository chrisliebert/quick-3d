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

// Morph target / blend shape buffers (B-158), bound alongside skinning at set 3.
// Binding 2 is a dynamic UBO whose offset selects the active mesh's morph parameters;
// offset 0 holds targetCount == 0 (fast-path no-op for non-morphed meshes).
struct MorphDelta {
    vec4 posDelta;
    vec4 normDelta;
    vec4 tanDelta;
};

layout(set = 3, binding = 2, std140) uniform MorphParams {
    uvec4 params; // x = targetCount, y = vertexCount, z = baseVertex, w = deltaBase
    uvec4 extra;  // x = weightBase
} morphParams;

layout(set = 3, binding = 3, std430) readonly buffer MorphDeltas {
    MorphDelta morphDeltas[];
};

layout(set = 3, binding = 4, std430) readonly buffer MorphWeights {
    float morphWeights[];
};

void applyMorphTargets(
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
    uint targetCount = morphParams.params.x;
    if (targetCount == 0u) {
        return;
    }
    uint vertexCount = morphParams.params.y;
    int localVertSigned = int(gl_VertexIndex) - int(morphParams.params.z);
    if (localVertSigned < 0 || uint(localVertSigned) >= vertexCount) {
        return;
    }
    uint localVert = uint(localVertSigned);
    uint deltaBase = morphParams.params.w;
    uint weightBase = morphParams.extra.x;
    vec3 dPos = vec3(0.0);
    vec3 dNorm = vec3(0.0);
    vec3 dTan = vec3(0.0);
    bool touchedNorm = false;
    bool touchedTan = false;
    for (uint t = 0u; t < targetCount; ++t) {
        float w = morphWeights[weightBase + t];
        if (abs(w) <= 1e-6) {
            continue;
        }
        MorphDelta d = morphDeltas[deltaBase + t * vertexCount + localVert];
        dPos += d.posDelta.xyz * w;
        if (dot(d.normDelta.xyz, d.normDelta.xyz) > 0.0) {
            dNorm += d.normDelta.xyz * w;
            touchedNorm = true;
        }
        if (dot(d.tanDelta.xyz, d.tanDelta.xyz) > 0.0) {
            dTan += d.tanDelta.xyz * w;
            touchedTan = true;
        }
    }
    outPos = inPos + dPos;
    if (touchedNorm) {
        vec3 n = inNorm + dNorm;
        float nl = dot(n, n);
        outNorm = (nl > 1e-12) ? normalize(n) : inNorm;
    }
    if (touchedTan) {
        vec3 tg = inTan + dTan;
        float tl = dot(tg, tg);
        outTan = (tl > 1e-12) ? normalize(tg) : inTan;
    }
}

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
    vec3 morphPos;
    vec3 morphNorm;
    vec3 morphTan;
    applyMorphTargets(inPosition, inNormal, inTangent.xyz, morphPos, morphNorm, morphTan);

    vec3 localPos;
    vec3 localNormal;
    vec3 localTangent;
    applySkinning(morphPos, morphNorm, morphTan, localPos, localNormal, localTangent);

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
    mat3 instMat3 = mat3(instModel);
    float c0LenSq = dot(instMat3[0], instMat3[0]);
    float c1LenSq = dot(instMat3[1], instMat3[1]);
    float c2LenSq = dot(instMat3[2], instMat3[2]);
    mat3 instNormalMat = instMat3;
    float det = determinant(instMat3);
    if (abs(det) > 1e-8 &&
        (abs(c0LenSq - c1LenSq) > 1e-4 || abs(c0LenSq - c2LenSq) > 1e-4 ||
         abs(dot(instMat3[0], instMat3[1])) > 1e-4 ||
         abs(dot(instMat3[0], instMat3[2])) > 1e-4 ||
         abs(dot(instMat3[1], instMat3[2])) > 1e-4)) {
        instNormalMat = transpose(inverse(instMat3));
    }
    mat3 normalMat = mat3(pcs.normalCol0.xyz, pcs.normalCol1.xyz, pcs.normalCol2.xyz);
    fragNormal = normalMat * instNormalMat * localNormal;
    fragTangent = vec4(mat3(worldMat) * localTangent, inTangent.w);
    fragWorldPos = worldPos.xyz;
    fragPosLightSpace = ubo.lightSpaceMatrix * worldPos;
}
