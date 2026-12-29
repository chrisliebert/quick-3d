#version 450

// Relaxed precision guard (B-138): compile with -DQ3D_RELAXED_PRECISION=1 to
// emit SPIR-V RelaxedPrecision decorations on safe color/BRDF intermediates.
#ifdef Q3D_RELAXED_PRECISION
#define Q3D_MP mediump
#else
#define Q3D_MP highp
#endif

layout(location = 0) in vec2 fragTexCoord;
layout(location = 1) in vec3 fragNormal;
layout(location = 2) in vec3 fragWorldPos;
layout(location = 3) in vec4 fragPosLightSpace;
layout(location = 4) in vec4 fragTangent;

layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 0) uniform sampler2D diffuseTex;
layout(set = 0, binding = 1) uniform sampler2DArray shadowMap;

struct LightUniforms {
    // xyz = world position, w = range (<= 0 disables the slot)
    vec4 position;
    // rgb = color, w = intensity
    vec4 color;
    // xyz = spot direction, w = type (0 = point, 1 = spot)
    vec4 direction;
    // x = cos(inner cone), y = cos(outer cone)
    vec4 spot;
};

struct LocalShadowUniforms {
    // xyz = light position, w = far plane (light range)
    vec4 positionFar;
    // x = base cube-array layer, y = face count (6 point / 1 spot), z = near plane, w = shadows enabled
    vec4 params;
    // spot light-space matrix (spot only)
    mat4 spotMatrix;
    // cube-face view-projection matrices (GL face convention, point lights only)
    mat4 faceMatrices[6];
};

struct DirectionalLightUniforms {
    // xyz = normalized direction toward light, w = cast_shadows (0/1)
    vec4 direction;
    // rgb = linear color, w = intensity (0 disables slot)
    vec4 color;
};

layout(set = 0, binding = 2) uniform FrameUniforms {
    mat4 projection;
    mat4 view;
    mat4 lightSpaceMatrix;
    vec4 lightPos;
    vec4 cameraPos;
    // x = reflections enabled, y = skybox enabled, z = cubemap skybox, w = SSR history valid
    vec4 reflectionParams;
    // xy = viewport size, zw = inverse viewport size
    vec4 viewport;
    mat4 invViewProj;
    // x = local lights enabled, y = active light count
    vec4 lightParams;
    mat4 cascadeLightSpace[3];
    // xyz = cascade split end distances from the camera, w = cascade count
    vec4 cascadeSplits;
    // xyz = probe position, w = probe radius (0 disables probe blending)
    vec4 probePosition;
    LocalShadowUniforms localShadows[16];
    // x = active directional light count, y = primary shadow-casting index, zw = reserved
    vec4 dirLightParams;
    DirectionalLightUniforms dirLights[4];
    // xyz = active probe proxy AABB min, w = PCC enabled (0/1) (B-137)
    vec4 probeBoxMin;
    // xyz = active probe proxy AABB max, w = reserved (B-137)
    vec4 probeBoxMax;
    // Forward3D logarithmic Z slice params (B-147): x=near, y=far, z=Z_SLICES, w=Z_SLICES/ln(far/near)
    vec4 clusterParams;
    // Clustered screen-space decal params (B-156): x=count, y=maxPerCluster, z=enabled, w=reserved
    vec4 decalParams;
} ubo;

// Local-light shadow depth atlas (one cube per point light, one face per spot light)
layout(set = 0, binding = 7) uniform samplerCubeArray localShadowCube;


layout(set = 0, binding = 3) uniform sampler2D normalTex;
layout(set = 0, binding = 4) uniform sampler2D roughnessTex;
layout(set = 0, binding = 5) uniform sampler2D metallicTex;
layout(set = 0, binding = 8) uniform sampler2D heightTex;
layout(set = 0, binding = 9) uniform sampler2D emissiveTex;
layout(set = 0, binding = 10) uniform sampler2D aoTex;
layout(set = 0, binding = 11) uniform sampler2D clearcoatNormalTex;

layout(set = 0, binding = 6) uniform MaterialUniforms {
    // x = metallicFactor, y = roughnessFactor, z = opacity, w = alphaCutoff (< 0 disables cutout)
    vec4 pbrParams;
    // xy = uvScale, zw = uvOffset
    vec4 uvTransform;
    // x = hasAlbedo, y = hasNormal, z = hasRoughness, w = hasMetallic
    vec4 mapFlags;
    // x = parallaxEnabled, y = parallaxScale, z = hasHeight, w = hasEmissive
    vec4 parallaxParams;
    // rgb = linear emissiveFactor, w = unlit (0.0 or 1.0)
    vec4 emissiveParams;
    // x = hasAo, y = aoStrength, zw = reserved
    vec4 aoParams;
    // x = clearcoatFactor, y = clearcoatRoughness, z = hasClearcoatNormal, w = reserved (B-142)
    vec4 clearcoatParams;
    // rgb = sheenColor, w = sheenRoughness (B-142)
    vec4 sheenParams;
    // x = transmissionFactor, y = ior (default 1.5), zw = reserved (B-142)
    vec4 transmissionParams;
} matUbo;

layout(set = 1, binding = 0) uniform samplerCube skyboxCubemap;
layout(set = 1, binding = 1) uniform sampler2D sceneHistoryColor;
layout(set = 1, binding = 2) uniform sampler2D sceneHistoryDepth;
layout(set = 1, binding = 3) uniform samplerCube reflectionProbe;
layout(std430, set = 1, binding = 4) readonly buffer LightBuffer {
    LightUniforms lights[];
} lightBuffer;
layout(std430, set = 1, binding = 5) readonly buffer ClusterGrid {
    uvec2 cells[];
} clusterGrid;
struct DecalUniforms {
    mat4 invModel;
    mat4 model;
    vec4 albedo;
    vec4 params; // x=roughness, y=roughnessBlend, z=normalStrength, w=blendMode
    vec4 bounds; // xyz=center, w=radius
    vec4 extra;  // x=edgeFade, yzw=reserved
};

layout(std430, set = 1, binding = 6) readonly buffer ClusterIndices {
    uint data[];
} clusterIndices;
layout(std430, set = 1, binding = 7) readonly buffer DecalBuffer {
    DecalUniforms decals[];
} decalBuffer;
layout(std430, set = 1, binding = 8) readonly buffer DecalClusterGrid {
    uvec2 cells[];
} decalClusterGrid;
layout(std430, set = 1, binding = 9) readonly buffer DecalClusterIndices {
    uint data[];
} decalClusterIndices;
struct GiProbe {
    vec4 coeffs[9];
};
layout(std140, set = 1, binding = 10) uniform GiUniforms {
    vec4 originSpacingX;
    vec4 spacingYzBiasHyst;
    uvec4 dimensions;
    vec4 params; // x = enabled, y = intensity, z = rayCount, w = frameIndex
} giUniforms;
layout(std430, set = 1, binding = 11) readonly buffer GiProbeBuffer {
    GiProbe probes[];
} giProbes;

// Legacy set 2 binding kept for pipeline layout compatibility.
layout(std430, set = 2, binding = 1) readonly buffer TileLightLists {
    uint lists[];
} tileLists;

layout(push_constant) uniform PushConstants {
    mat4 model;
    vec4 normalCol0;
    vec4 normalCol1;
    vec4 normalCol2;
    vec4 materialDiffuse;
} pcs;

const float PI = 3.14159265359;

vec3 evaluateGiProbeSh(int probeIdx, vec3 normal) {
    float x = normal.x;
    float y = normal.y;
    float z = normal.z;
    const float c0 = 0.28209479;
    const float c1 = 0.48860251;
    const float c2_0 = 1.09254843;
    const float c2_1 = 0.31539157;
    const float c2_2 = 0.54627422;
    const float a0 = 3.14159265;
    const float a1 = 2.09439510;
    const float a2 = 0.78539816;
    float invPi = 1.0 / PI;
    vec3 res = vec3(0.0);
    res += giProbes.probes[probeIdx].coeffs[0].rgb * (c0 * a0 * invPi);
    res += giProbes.probes[probeIdx].coeffs[1].rgb * (c1 * y * a1 * invPi);
    res += giProbes.probes[probeIdx].coeffs[2].rgb * (c1 * z * a1 * invPi);
    res += giProbes.probes[probeIdx].coeffs[3].rgb * (c1 * x * a1 * invPi);
    res += giProbes.probes[probeIdx].coeffs[4].rgb * (c2_0 * x * y * a2 * invPi);
    res += giProbes.probes[probeIdx].coeffs[5].rgb * (c2_0 * y * z * a2 * invPi);
    res += giProbes.probes[probeIdx].coeffs[6].rgb * (c2_1 * (3.0 * z * z - 1.0) * a2 * invPi);
    res += giProbes.probes[probeIdx].coeffs[7].rgb * (c2_0 * x * z * a2 * invPi);
    res += giProbes.probes[probeIdx].coeffs[8].rgb * (c2_2 * (x * x - y * y) * a2 * invPi);
    return max(res, vec3(0.0));
}

vec3 evaluateGiIrradiance(vec3 worldPos, vec3 normal) {
    int count = giProbes.probes.length();
    if (giUniforms.params.x < 0.5 || count <= 0 || giUniforms.dimensions.w == 0u) {
        return vec3(0.0);
    }
    vec3 biased = worldPos + normal * max(giUniforms.spacingYzBiasHyst.z, 0.0);
    vec3 origin = giUniforms.originSpacingX.xyz;
    vec3 spacing = max(vec3(giUniforms.originSpacingX.w, giUniforms.spacingYzBiasHyst.x, giUniforms.spacingYzBiasHyst.y), vec3(0.05));
    int dx = int(max(giUniforms.dimensions.x, 1u));
    int dy = int(max(giUniforms.dimensions.y, 1u));
    int dz = int(max(giUniforms.dimensions.z, 1u));
    vec3 g = clamp((biased - origin) / spacing, vec3(0.0), vec3(float(dx - 1), float(dy - 1), float(dz - 1)));
    ivec3 p0 = ivec3(floor(g));
    ivec3 p1 = min(p0 + ivec3(1), ivec3(dx - 1, dy - 1, dz - 1));
    vec3 f = clamp(g - vec3(p0), vec3(0.0), vec3(1.0));
    int i000 = min((p0.z * dy + p0.y) * dx + p0.x, count - 1);
    int i100 = min((p0.z * dy + p0.y) * dx + p1.x, count - 1);
    int i010 = min((p0.z * dy + p1.y) * dx + p0.x, count - 1);
    int i110 = min((p0.z * dy + p1.y) * dx + p1.x, count - 1);
    int i001 = min((p1.z * dy + p0.y) * dx + p0.x, count - 1);
    int i101 = min((p1.z * dy + p0.y) * dx + p1.x, count - 1);
    int i011 = min((p1.z * dy + p1.y) * dx + p0.x, count - 1);
    int i111 = min((p1.z * dy + p1.y) * dx + p1.x, count - 1);
    vec3 c00 = mix(evaluateGiProbeSh(i000, normal), evaluateGiProbeSh(i100, normal), f.x);
    vec3 c10 = mix(evaluateGiProbeSh(i010, normal), evaluateGiProbeSh(i110, normal), f.x);
    vec3 c01 = mix(evaluateGiProbeSh(i001, normal), evaluateGiProbeSh(i101, normal), f.x);
    vec3 c11 = mix(evaluateGiProbeSh(i011, normal), evaluateGiProbeSh(i111, normal), f.x);
    vec3 c0 = mix(c00, c10, f.y);
    vec3 c1 = mix(c01, c11, f.y);
    return mix(c0, c1, f.z) * max(giUniforms.params.y, 0.0);
}

const vec2 poissonDisk[16] = vec2[](
    vec2(-0.94201624, -0.39906216),
    vec2( 0.94558609, -0.76890725),
    vec2(-0.09418410, -0.92938870),
    vec2( 0.34495938,  0.29387760),
    vec2(-0.91588581,  0.45771432),
    vec2(-0.81544232, -0.87912464),
    vec2(-0.38277543,  0.27676845),
    vec2( 0.97484398,  0.75648379),
    vec2( 0.44323325, -0.97511554),
    vec2( 0.53742981, -0.47373420),
    vec2(-0.26496911, -0.41893023),
    vec2( 0.79197514,  0.19090188),
    vec2(-0.24188840,  0.99706507),
    vec2(-0.81409955,  0.91437590),
    vec2( 0.19984126,  0.78641367),
    vec2( 0.14383161, -0.14100790)
);

float shadowCalculationLayer(vec4 fragLightSpacePos, vec3 normal, vec3 lightDir, int layer) {
    vec3 projCoords = fragLightSpacePos.xyz / max(fragLightSpacePos.w, 0.0001);
    projCoords.xy = projCoords.xy * 0.5 + 0.5;

    if (projCoords.x < 0.0 || projCoords.x > 1.0 ||
        projCoords.y < 0.0 || projCoords.y > 1.0 ||
        projCoords.z < 0.0 || projCoords.z > 1.0) {
        return 0.0;
    }

    float currentDepth = projCoords.z;
    float bias = max(0.0015 * (1.0 - dot(normal, lightDir)), 0.00035);

    vec2 texelSize = 1.0 / vec2(textureSize(shadowMap, 0).xy);
    float shadow = 0.0;
    float filterRadius = 2.0;
    for (int i = 0; i < 16; ++i) {
        float pcfDepth = texture(shadowMap, vec3(projCoords.xy + poissonDisk[i] * texelSize * filterRadius, float(layer))).r;
        shadow += (currentDepth - bias) > pcfDepth ? 1.0 : 0.0;
    }
    return shadow / 16.0;
}

// Selects the cascade covering the fragment's view depth and runs PCF on that layer.
// With a single cascade this is the original light-space lookup.
float shadowCalculation(vec4 fragLightSpacePos, vec3 normal, vec3 lightDir, vec3 worldPos) {
    int cascadeCount = int(clamp(ubo.cascadeSplits.w, 1.0, 3.0));
    if (cascadeCount <= 1) {
        return shadowCalculationLayer(fragLightSpacePos, normal, lightDir, 0);
    }
    float dist = abs((ubo.view * vec4(worldPos, 1.0)).z);
    int layer = cascadeCount - 1;
    for (int i = 0; i < cascadeCount; ++i) {
        if (dist <= ubo.cascadeSplits[i]) {
            layer = i;
            break;
        }
    }
    vec4 lightPos = ubo.cascadeLightSpace[layer] * vec4(worldPos, 1.0);
    return shadowCalculationLayer(lightPos, normal, lightDir, layer);
}

// Recovers the linear view-space distance from a depth-attachment sample written with
// perspective_rh_gl * vulkan_clip (near/far per light).
float localShadowLinearDepth(float ndc, float near, float far) {
    float z = 2.0 * ndc - 1.0;
    return 2.0 * near * far / (z * (near - far) + far + near);
}

// Point-light shadow: 3x3 PCF around the light-to-fragment direction in the light's cube.
// Compares planar view-space depth (L-inf norm of `fromLight`) against the linearized cube sample.
float pointLocalShadow(int i, vec3 worldPos) {
    vec3 fromLight = worldPos - ubo.localShadows[i].positionFar.xyz;
    vec3 absFrom = abs(fromLight);
    float dist = max(absFrom.x, max(absFrom.y, absFrom.z));
    float radial = length(fromLight);
    vec3 dir = fromLight / max(radial, 1e-4);
    float layer = ubo.localShadows[i].params.x;
    float near = ubo.localShadows[i].params.z;
    float far = ubo.localShadows[i].params.w > 0.5 ? ubo.localShadows[i].positionFar.w : 1.0;
    float bias = max(0.008 * far, 0.04);
    float shadow = 0.0;
    // Offset the sampling direction on a small tangent disc.
    vec3 tangent = normalize(cross(dir, abs(dir.y) < 0.99 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0)));
    vec3 bitangent = cross(dir, tangent);
    float radius = 1.5 / float(textureSize(localShadowCube, 0).x);
    for (int k = 0; k < 9; ++k) {
        vec2 o = poissonDisk[k] * radius;
        vec3 sampleDir = normalize(dir + tangent * o.x + bitangent * o.y);
        float ndc = texture(localShadowCube, vec4(sampleDir, layer)).r;
        float occluder = localShadowLinearDepth(ndc, near, far);
        shadow += (dist - bias) > occluder ? 1.0 : 0.0;
    }
    return shadow / 9.0;
}

// Spot-light shadow: the spot's single face is addressed by synthesizing the +X cube-face
// direction from the light-space UV so any cone angle works.
float spotLocalShadow(int i, vec3 worldPos) {
    vec4 ls = ubo.localShadows[i].spotMatrix * vec4(worldPos, 1.0);
    vec3 ndc = ls.xyz / max(ls.w, 1e-6);
    if (abs(ndc.x) > 1.0 || abs(ndc.y) > 1.0 || ndc.z < 0.0 || ndc.z > 1.0) {
        return 0.0;
    }
    float s = ndc.x * 0.5 + 0.5;
    float t = ndc.y * 0.5 + 0.5;
    vec3 dir = vec3(1.0, -(2.0 * t - 1.0), -(2.0 * s - 1.0));
    float layer = ubo.localShadows[i].params.x;
    float near = ubo.localShadows[i].params.z;
    float far = ubo.localShadows[i].positionFar.w;
    float dist = localShadowLinearDepth(ndc.z, near, far);
    float bias = max(0.008 * far, 0.04);
    float shadow = 0.0;
    float radius = 1.5 / float(textureSize(localShadowCube, 0).x);
    for (int k = 0; k < 9; ++k) {
        vec2 o = poissonDisk[k] * radius;
        vec3 sampleDir = vec3(1.0, -(2.0 * (t + o.y) - 1.0), -(2.0 * (s + o.x) - 1.0));
        float ndcDepth = texture(localShadowCube, vec4(sampleDir, layer)).r;
        float occluder = localShadowLinearDepth(ndcDepth, near, far);
        shadow += (dist - bias) > occluder ? 1.0 : 0.0;
    }
    return shadow / 9.0;
}

// 1.0 = fully shadowed, 0.0 = lit.
float localShadow(int i, vec3 worldPos) {
    if (i < 0 || i >= 16 || ubo.localShadows[i].params.w < 0.5) {
        return 0.0;
    }
    float ltype = lightBuffer.lights[i].direction.w;
    if (ltype > 1.5) {
        return 0.0;
    }
    if (ltype > 0.5) {
        return spotLocalShadow(i, worldPos);
    }
    return pointLocalShadow(i, worldPos);
}

float distributionGGX(vec3 N, vec3 H, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float NdotH = max(dot(N, H), 0.0);
    float NdotH2 = NdotH * NdotH;
    float denom = (NdotH2 * (a2 - 1.0) + 1.0);
    return a2 / max(PI * denom * denom, 1e-6);
}

float geometrySchlickGGX(float NdotV, float roughness) {
    float r = roughness + 1.0;
    float k = (r * r) / 8.0;
    return NdotV / max(NdotV * (1.0 - k) + k, 1e-6);
}

float geometrySmith(vec3 N, vec3 V, vec3 L, float roughness) {
    return geometrySchlickGGX(max(dot(N, V), 0.0), roughness) *
           geometrySchlickGGX(max(dot(N, L), 0.0), roughness);
}

vec3 fresnelSchlick(float cosTheta, vec3 F0) {
    return F0 + (1.0 - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

// Charlie microfiber NDF for velvet/fabric sheen (Estevez & Kulla 2017, B-142).
float distributionCharlie(float roughness, float NdotH) {
    float r = max(roughness, 0.04);
    float invR = 1.0 / (r * r);
    float cos2h = NdotH * NdotH;
    float sin2h = max(1.0 - cos2h, 0.0078125);
    return (2.0 + invR) * pow(sin2h, invR * 0.5) / (2.0 * PI);
}

float visibilityAshikhmin(float NdotV, float NdotL) {
    return 1.0 / max(4.0 * (NdotL + NdotV - NdotL * NdotV), 1e-4);
}

// Direct point/spot light radiance using the same Cook-Torrance BRDF as the sun.
// Attenuation is inverse-square with a smooth range cutoff.
vec3 localLightContribution(int i, vec3 N, vec3 V, vec3 albedo, float roughness,
                            float metallic, vec3 worldPos, vec3 F0, float transmission);

vec3 localLights(vec3 N, vec3 V, vec3 albedo, float roughness, float metallic,
                 vec3 worldPos, vec3 F0, float transmission) {
    vec3 acc = vec3(0.0);
    if (ubo.lightParams.x < 0.5) {
        return acc;
    }
    int count = min(clamp(int(ubo.lightParams.y), 0, 1024), lightBuffer.lights.length());

    // Forward3D clustered froxel lookup (16x16 screen tiles x logarithmic Z slices).
    if (clusterGrid.cells.length() > 0u && clusterGrid.cells[0].y != 0xFFFFFFFFu && ubo.clusterParams.z > 0.5) {
        uint tileX = uint(gl_FragCoord.x) / 16u;
        uint tileY = uint(gl_FragCoord.y) / 16u;
        uint gridX = (uint(ubo.viewport.x) + 15u) / 16u;
        uint gridY = (uint(ubo.viewport.y) + 15u) / 16u;
        float nearP = max(ubo.clusterParams.x, 1e-4);
        float viewDepth = max(-(ubo.view * vec4(worldPos, 1.0)).z, nearP);
        uint tileZ = uint(clamp(log(viewDepth / nearP) * ubo.clusterParams.w, 0.0, ubo.clusterParams.z - 1.0));
        uint froxelIdx = (tileZ * gridY + tileY) * gridX + tileX;
        if (froxelIdx < uint(clusterGrid.cells.length())) {
            uvec2 cell = clusterGrid.cells[froxelIdx];
            uint cCount = min(cell.y, 128u);
            uint maxIdx = (clusterIndices.data.length() > 1) ? (uint(clusterIndices.data.length()) - 1u) : 0u;
            for (uint t = 0u; t < cCount; ++t) {
                uint slot = cell.x + t;
                if (slot >= maxIdx) { break; }
                int i = int(clusterIndices.data[1u + slot]);
                if (i < 0 || i >= count) { continue; }
                acc += localLightContribution(i, N, V, albedo, roughness, metallic, worldPos, F0, transmission);
            }
        }
        return acc;
    }

    for (int i = 0; i < count; ++i) {
        acc += localLightContribution(i, N, V, albedo, roughness, metallic, worldPos, F0, transmission);
    }
    return acc;
}

vec3 decodeOctahedralDir(vec2 oct) {
    vec2 p = oct;
    float z = 1.0 - abs(p.x) - abs(p.y);
    if (z < 0.0) {
        vec2 oldP = p;
        p.x = (1.0 - abs(oldP.y)) * (oldP.x >= 0.0 ? 1.0 : -1.0);
        p.y = (1.0 - abs(oldP.x)) * (oldP.y >= 0.0 ? 1.0 : -1.0);
    }
    vec3 v = vec3(p, z);
    float lenSq = dot(v, v);
    return (lenSq > 1e-12) ? (v * inversesqrt(lenSq)) : vec3(1.0, 0.0, 0.0);
}

// Analytical Karis (2013) representative-point shading for Rect & Tube area lights (B-155).
vec3 evaluateAreaLight(int i, vec3 N, vec3 V, vec3 albedo, float roughness,
                       float metallic, vec3 worldPos, vec3 F0, float transmission,
                       float range, float ltype) {
    vec3 center = lightBuffer.lights[i].position.xyz;
    vec3 axis = lightBuffer.lights[i].direction.xyz;
    float aLenSq = dot(axis, axis);
    axis = (aLenSq > 1e-12) ? (axis * inversesqrt(aLenSq)) : vec3(0.0, -1.0, 0.0);
    vec3 R = reflect(-V, N);
    float alpha = max(roughness * roughness, 0.0016);
    vec3 diffusePt;
    vec3 specPt;
    float effRadius;
    float facing = 1.0;

    if (ltype < 2.5) {
        // Rect area light: spot = (halfWidth, halfHeight, octRight.x, octRight.y).
        float hw = max(lightBuffer.lights[i].spot.x, 0.0);
        float hh = max(lightBuffer.lights[i].spot.y, 0.0);
        vec3 right = decodeOctahedralDir(lightBuffer.lights[i].spot.zw);
        right = right - axis * dot(right, axis);
        float rLenSq = dot(right, right);
        if (rLenSq <= 1e-12) {
            vec3 fb = (abs(axis.x) < 0.9) ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 0.0, 1.0);
            right = fb - axis * dot(fb, axis);
            rLenSq = dot(right, right);
        }
        right *= inversesqrt(max(rLenSq, 1e-12));
        vec3 up = normalize(cross(axis, right));

        vec3 d = worldPos - center;
        float du = clamp(dot(d, right), -hw, hw);
        float dv = clamp(dot(d, up), -hh, hh);
        diffusePt = center + right * du + up * dv;

        float rDotN = dot(R, axis);
        if (abs(rDotN) > 1e-4) {
            float t = dot(center - worldPos, axis) / rDotN;
            if (t > 0.0) {
                vec3 hit = worldPos + R * t - center;
                specPt = center + right * clamp(dot(hit, right), -hw, hw)
                                + up * clamp(dot(hit, up), -hh, hh);
            } else {
                specPt = diffusePt;
            }
        } else {
            specPt = diffusePt;
        }
        vec3 toDiff = diffusePt - worldPos;
        float diffLen = max(length(toDiff), 1e-4);
        facing = smoothstep(0.0, 0.08, dot(axis, -toDiff / diffLen));
        effRadius = sqrt(max(hw * hh, 1e-6));
    } else {
        // Tube area light: spot = (halfLength, radius, 0, 0).
        float hl = max(lightBuffer.lights[i].spot.x, 0.0);
        float rad = max(lightBuffer.lights[i].spot.y, 0.0);
        vec3 p0 = center - axis * hl;
        vec3 p1 = center + axis * hl;
        vec3 seg = p1 - p0;
        float segLenSq = dot(seg, seg);
        float tDiff = (segLenSq > 1e-12) ? clamp(dot(worldPos - p0, seg) / segLenSq, 0.0, 1.0) : 0.5;
        diffusePt = p0 + seg * tDiff;

        vec3 L0 = p0 - worldPos;
        float rDotL0 = dot(R, L0);
        float rDotLd = dot(R, seg);
        float l0DotLd = dot(L0, seg);
        float denom = max(segLenSq - rDotLd * rDotLd, 1e-6);
        float tSpec = clamp((rDotL0 * rDotLd - l0DotLd) / denom, 0.0, 1.0);
        vec3 closestOnSeg = L0 + seg * tSpec;
        vec3 centerToRay = dot(closestOnSeg, R) * R - closestOnSeg;
        float c2rLen = length(centerToRay);
        specPt = worldPos + closestOnSeg + centerToRay * clamp(rad / max(c2rLen, 1e-4), 0.0, 1.0);
        effRadius = rad + 0.25 * hl;
    }

    vec3 toDiff = diffusePt - worldPos;
    float distDiff = max(length(toDiff), 1e-4);
    vec3 Ld = toDiff / distDiff;
    float cutoff = clamp(1.0 - pow(distDiff / range, 4.0), 0.0, 1.0);
    float attenuation = cutoff * cutoff / max(distDiff * distDiff, 1e-4);
    if (attenuation <= 0.0 || facing <= 0.0) {
        return vec3(0.0);
    }

    vec3 toSpec = specPt - worldPos;
    float distSpec = max(length(toSpec), 1e-4);
    vec3 Ls = toSpec / distSpec;
    float alphaPrime = clamp(alpha + effRadius / (2.0 * distSpec), 0.0, 1.0);
    float normFactor = alpha / max(alphaPrime, 1e-4);
    normFactor *= normFactor;

    vec3 Hs = normalize(V + Ls);
    float NdotLd = max(dot(N, Ld), 0.0);
    float NdotLs = max(dot(N, Ls), 0.0);
    float NdotV = max(dot(N, V), 0.0);
    float NDF = distributionGGX(N, Hs, roughness) * normFactor;
    float G = geometrySmith(N, V, Ls, roughness);
    vec3 F = fresnelSchlick(max(dot(Hs, V), 0.0), F0);
    vec3 kD = (vec3(1.0) - F) * (1.0 - metallic) * (1.0 - transmission);
    vec3 specular = (NDF * G * F) / (4.0 * NdotV * NdotLs + 0.0001);
    vec3 radiance = lightBuffer.lights[i].color.rgb * lightBuffer.lights[i].color.w * attenuation * facing;
    return (kD * albedo / PI * NdotLd + specular * NdotLs) * radiance;
}

vec3 localLightContribution(int i, vec3 N, vec3 V, vec3 albedo, float roughness,
                            float metallic, vec3 worldPos, vec3 F0, float transmission) {
        float range = lightBuffer.lights[i].position.w;
        if (range <= 0.0) {
            return vec3(0.0);
        }
        float ltype = lightBuffer.lights[i].direction.w;
        if (ltype > 1.5) {
            return evaluateAreaLight(i, N, V, albedo, roughness, metallic, worldPos, F0, transmission, range, ltype);
        }
        vec3 toLight = lightBuffer.lights[i].position.xyz - worldPos;
        float dist = max(length(toLight), 1e-4);
        vec3 L = toLight / dist;
        float cutoff = clamp(1.0 - pow(dist / range, 4.0), 0.0, 1.0);
        float attenuation = cutoff * cutoff / max(dist * dist, 1e-4);

        float spotAtten = 1.0;
        if (ltype > 0.5) {
            float cosAngle = dot(-L, lightBuffer.lights[i].direction.xyz);
            spotAtten = smoothstep(lightBuffer.lights[i].spot.y, lightBuffer.lights[i].spot.x, cosAngle);
        }

        vec3 H = normalize(V + L);
        float NdotL = max(dot(N, L), 0.0);
        float NDF = distributionGGX(N, H, roughness);
        float G = geometrySmith(N, V, L, roughness);
        vec3 F = fresnelSchlick(max(dot(H, V), 0.0), F0);
        vec3 kD = (vec3(1.0) - F) * (1.0 - metallic) * (1.0 - transmission);
        vec3 specular = (NDF * G * F) / (4.0 * max(dot(N, V), 0.0) * NdotL + 0.0001);
        float shadow = 1.0 - localShadow(i, worldPos);
        return (kD * albedo / PI + specular) * lightBuffer.lights[i].color.rgb * lightBuffer.lights[i].color.w
             * attenuation * spotAtten * NdotL * shadow;
}

mat4 vulkanClipMatrix() {
    return mat4(
        1.0,  0.0, 0.0, 0.0,
        0.0, -1.0, 0.0, 0.0,
        0.0,  0.0, 0.5, 0.0,
        0.0,  0.0, 0.5, 1.0
    );
}

vec3 proceduralSky(vec3 dir, vec3 sunDir) {
    float elev = clamp(dir.y, -1.0, 1.0);
    float up = max(elev, 0.0);
    vec3 zenithColor  = vec3(0.015, 0.120, 0.520);
    vec3 midSkyColor  = vec3(0.095, 0.365, 0.830);
    vec3 horizonColor = vec3(0.450, 0.735, 0.945);
    vec3 seaHazeColor = vec3(0.220, 0.440, 0.630);
    vec3 deepSeaColor = vec3(0.025, 0.095, 0.190);

    vec3 sky = mix(horizonColor, midSkyColor, (up > 0.0) ? pow(up, 0.38) : 0.0);
    sky = mix(sky, zenithColor, smoothstep(0.14, 0.90, up));
    if (elev < 0.0) {
        float down = clamp(-elev, 0.0, 1.0);
        vec3 below = mix(horizonColor, seaHazeColor, smoothstep(0.0, 0.14, down));
        below = mix(below, deepSeaColor, smoothstep(0.08, 0.65, down));
        sky = below;
    }

    float sunDot = max(dot(dir, sunDir), 0.0);
    float aboveHorizonFade = smoothstep(-0.08, 0.12, elev);
    float mieHalo = (sunDot > 0.0) ? (pow(sunDot, 10.0) * 0.18 + pow(sunDot, 96.0) * 0.50) : 0.0;
    float sunDisc = smoothstep(0.9988, 0.99965, sunDot) * 2.4;
    sky += vec3(1.0, 0.92, 0.76) * (mieHalo + sunDisc) * aboveHorizonFade;
    sky = sky / (vec3(1.0) + sky * 0.35);
    return max(sky, vec3(0.0));
}

vec3 sampleEnvironmentLod(vec3 R, vec3 sunDir, float lod) {
    if (ubo.reflectionParams.y > 0.5 && ubo.reflectionParams.z > 0.5) {
        return textureLod(skyboxCubemap, R, lod).rgb;
    }
    if (ubo.reflectionParams.y > 0.5) {
        return proceduralSky(R, sunDir);
    }
    float skyR = clamp(R.y * 0.5 + 0.5, 0.0, 1.0);
    return mix(vec3(0.28, 0.25, 0.21), vec3(0.65, 0.80, 0.98), skyR);
}

vec3 sampleEnvironment(vec3 R, vec3 sunDir) {
    return sampleEnvironmentLod(R, sunDir, 0.0);
}

/// Diffuse irradiance from the prefiltered IBL chain: the coarsest mip is a
/// wide-cone average of the environment, which stands in for the irradiance
/// convolution on this CPU-prefiltered path (B-090).
vec3 sampleIrradiance(vec3 N, vec3 sunDir, vec3 fallback) {
    if (ubo.reflectionParams.y > 0.5 && ubo.reflectionParams.z > 0.5 && ubo.lightParams.w > 0.5) {
        vec3 e = textureLod(skyboxCubemap, N, ubo.lightParams.w).rgb;
        // Irradiance is ~PI-scaled radiance for a cosine lobe; the coarsest mip
        // already carries the cosine weighting, so only a mild gain is applied.
        return max(e, vec3(0.0)) * 0.85 + fallback * 0.15;
    }
    return fallback;
}

bool projectWorldToUv(vec3 worldPos, mat4 viewProj, out vec2 uv, out float depth) {
    vec4 clip = viewProj * vec4(worldPos, 1.0);
    if (clip.w <= 1e-5) {
        return false;
    }
    vec3 ndc = clip.xyz / clip.w;
    uv = ndc.xy * 0.5 + 0.5;
    depth = ndc.z;
    return uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0 && depth >= 0.0 && depth <= 1.0;
}

bool projectWorldToUv(vec3 worldPos, out vec2 uv, out float depth) {
    mat4 viewProj = vulkanClipMatrix() * ubo.projection * ubo.view;
    return projectWorldToUv(worldPos, viewProj, uv, depth);
}

vec3 reconstructWorld(vec2 uv, float depth) {
    vec4 clip = vec4(uv * 2.0 - 1.0, depth, 1.0);
    vec4 world = ubo.invViewProj * clip;
    return world.xyz / max(world.w, 1e-5);
}

vec3 traceScreenSpaceReflection(vec3 origin, vec3 N, vec3 R, vec3 fallback) {
    if (ubo.reflectionParams.w < 0.5) {
        return fallback;
    }

    mat4 viewProj = vulkanClipMatrix() * ubo.projection * ubo.view;
    vec2 originUv = vec2(0.0);
    float originDepth = 0.0;
    bool hasOriginUv = projectWorldToUv(origin, viewProj, originUv, originDepth);

    // Offset ray origin along the surface normal so grazing rays clear the originating plane.
    float camDist = length(origin - ubo.cameraPos.xyz);
    float normalBias = max(0.02, camDist * 0.004);
    vec3 pos = origin + N * normalBias + R * max(0.05, normalBias);
    vec3 prevPos = pos;

    float stepLen = 0.18;
    const float depthBias = 0.0005;
    const float minUvDist = 0.012;
    vec3 hitColor = fallback;
    float hitWeight = 0.0;

    for (int i = 0; i < 24; ++i) {
        prevPos = pos;
        pos += R * stepLen;
        stepLen *= 1.12;

        vec2 uv;
        float rayDepth;
        if (!projectWorldToUv(pos, viewProj, uv, rayDepth)) {
            break;
        }

        if (i < 2 && hasOriginUv && length(uv - originUv) < minUvDist) {
            continue;
        }

        float sceneDepth = texture(sceneHistoryDepth, uv).r;
        if (sceneDepth >= 0.9995) {
            continue;
        }
        // In Vulkan [0=near, 1=far], a ray is behind a surface when rayDepth > sceneDepth.
        if (rayDepth < sceneDepth + depthBias) {
            continue;
        }

        // Binary refinement between prevPos (in front) and pos (behind).
        vec3 lo = prevPos;
        vec3 hi = pos;
        vec2 hitUv = uv;
        float hitRayDepth = rayDepth;
        float hitSceneDepth = sceneDepth;
        for (int b = 0; b < 4; ++b) {
            vec3 mid = 0.5 * (lo + hi);
            vec2 midUv;
            float midRayDepth;
            if (!projectWorldToUv(mid, viewProj, midUv, midRayDepth)) {
                break;
            }
            float midSceneDepth = texture(sceneHistoryDepth, midUv).r;
            if (midSceneDepth < 0.9995 && midRayDepth >= midSceneDepth + depthBias) {
                hi = mid;
                hitUv = midUv;
                hitRayDepth = midRayDepth;
                hitSceneDepth = midSceneDepth;
            } else {
                lo = mid;
            }
        }

        if (hasOriginUv && length(hitUv - originUv) < minUvDist) {
            continue;
        }

        vec3 scenePos = reconstructWorld(hitUv, hitSceneDepth);
        float delta = length(hi - scenePos);
        float maxThickness = clamp(stepLen * 0.75, 0.04, 0.35);
        if (delta < maxThickness && hitRayDepth >= hitSceneDepth + depthBias) {
            vec2 edge = min(hitUv, 1.0 - hitUv);
            float edgeFade = smoothstep(0.0, 0.08, min(edge.x, edge.y));
            hitColor = texture(sceneHistoryColor, hitUv).rgb;
            hitWeight = edgeFade;
            break;
        }
    }
    return mix(fallback, hitColor, hitWeight);
}

// Narkowicz ACES filmic approximation (linear input, linear output in [0, 1]).
vec3 acesTonemap(vec3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

// Ray-AABB parallax correction for local reflection probes (B-137).
vec3 parallaxCorrectDir(vec3 worldPos, vec3 R, vec3 probePos, vec3 boxMin, vec3 boxMax) {
    vec3 safeR = vec3(
        abs(R.x) > 1e-6 ? R.x : (R.x >= 0.0 ? 1e-6 : -1e-6),
        abs(R.y) > 1e-6 ? R.y : (R.y >= 0.0 ? 1e-6 : -1e-6),
        abs(R.z) > 1e-6 ? R.z : (R.z >= 0.0 ? 1e-6 : -1e-6)
    );
    vec3 firstPlane = (boxMax - worldPos) / safeR;
    vec3 secondPlane = (boxMin - worldPos) / safeR;
    vec3 furthestPlane = max(firstPlane, secondPlane);
    float dist = min(min(furthestPlane.x, furthestPlane.y), furthestPlane.z);
    if (dist <= 0.0) {
        return R;
    }
    vec3 hitPos = worldPos + R * dist;
    vec3 corrected = hitPos - probePos;
    float cLenSq = dot(corrected, corrected);
    return (cLenSq > 1e-12) ? (corrected * inversesqrt(cLenSq)) : R;
}

// Tangent-space parallax occlusion mapping with adaptive layer count and
// linear interpolation between the final two depth layers.
// Height map convention: 1.0 = surface top, 0.0 = deepest recess.
vec2 parallaxOcclusionMap(vec2 texCoords, vec3 viewDirTS, float heightScale) {
    float vz = abs(viewDirTS.z);
    if (heightScale <= 0.0 || vz < 1e-4) {
        return texCoords;
    }
    const float minLayers = 8.0;
    const float maxLayers = 32.0;
    float numLayers = mix(maxLayers, minLayers, clamp(vz, 0.0, 1.0));
    float layerDepth = 1.0 / numLayers;
    float currentLayerDepth = 0.0;
    vec2 p = viewDirTS.xy / max(vz, 0.1) * heightScale;
    vec2 deltaTexCoords = p / numLayers;

    vec2 currentTexCoords = texCoords;
    float currentDepthMapValue = 1.0 - textureLod(heightTex, currentTexCoords, 0.0).r;

    int hitLayer = 0;
    for (int i = 0; i < 32; ++i) {
        if (currentLayerDepth >= currentDepthMapValue || float(i) >= numLayers) {
            break;
        }
        currentTexCoords -= deltaTexCoords;
        currentDepthMapValue = 1.0 - textureLod(heightTex, currentTexCoords, 0.0).r;
        currentLayerDepth += layerDepth;
        hitLayer = i + 1;
    }
    if (hitLayer == 0) {
        return texCoords;
    }

    vec2 prevTexCoords = currentTexCoords + deltaTexCoords;
    float afterDepth = currentDepthMapValue - currentLayerDepth;
    float beforeDepth =
        (1.0 - textureLod(heightTex, prevTexCoords, 0.0).r) - (currentLayerDepth - layerDepth);
    float denom = afterDepth - beforeDepth;
    float weight = (abs(denom) > 1e-6) ? clamp(afterDepth / denom, 0.0, 1.0) : 0.0;
    return mix(currentTexCoords, prevTexCoords, weight);
}

void applySingleDecal(int idx, vec3 worldPos, inout vec3 albedo, inout vec3 N, inout float roughness) {
    DecalUniforms d = decalBuffer.decals[idx];
    if (d.bounds.w <= 0.0) {
        return;
    }
    vec4 localPos = d.invModel * vec4(worldPos, 1.0);
    if (abs(localPos.x) > 0.5 || abs(localPos.y) > 0.5 || abs(localPos.z) > 0.5) {
        return;
    }
    float maxCoord = max(abs(localPos.x), max(abs(localPos.y), abs(localPos.z)));
    float edgeDist = max(0.5 - maxCoord, 0.0);
    float fadeW = clamp(d.extra.x, 0.0, 0.5);
    float edgeAlpha = (fadeW > 1e-5) ? smoothstep(0.0, fadeW, edgeDist) : 1.0;
    vec3 decalFwd = d.model[2].xyz;
    float fLenSq = dot(decalFwd, decalFwd);
    decalFwd = (fLenSq > 1e-12) ? (decalFwd * inversesqrt(fLenSq)) : vec3(0.0, 0.0, 1.0);
    float angleFade = smoothstep(0.0, 0.25, dot(N, decalFwd));
    float w = clamp(d.albedo.a * edgeAlpha * angleFade, 0.0, 1.0);
    if (w <= 1e-4) {
        return;
    }
    vec3 dCol = max(d.albedo.rgb, vec3(0.0));
    float mode = d.params.w;
    if (mode > 1.5) {
        albedo = albedo + dCol * w;
    } else if (mode > 0.5) {
        albedo = albedo * (vec3(1.0) - vec3(w) + dCol * w);
    } else {
        albedo = mix(albedo, dCol, w);
    }
    float rw = clamp(d.params.y * w, 0.0, 1.0);
    roughness = clamp(mix(roughness, clamp(d.params.x, 0.04, 1.0), rw), 0.04, 1.0);
    float nw = clamp(d.params.z * w, 0.0, 1.0);
    if (nw > 1e-4) {
        N = normalize(mix(N, decalFwd, nw));
    }
}

void applyDecals(vec3 worldPos, inout vec3 albedo, inout vec3 N, inout float roughness) {
    if (ubo.decalParams.z < 0.5) {
        return;
    }
    int count = min(clamp(int(ubo.decalParams.x), 0, 256), decalBuffer.decals.length());
    if (count <= 0) {
        return;
    }
    if (decalClusterGrid.cells.length() > 0u && decalClusterGrid.cells[0].y != 0xFFFFFFFFu && ubo.clusterParams.z > 0.5) {
        uint tileX = uint(gl_FragCoord.x) / 16u;
        uint tileY = uint(gl_FragCoord.y) / 16u;
        uint gridX = (uint(ubo.viewport.x) + 15u) / 16u;
        uint gridY = (uint(ubo.viewport.y) + 15u) / 16u;
        float nearP = max(ubo.clusterParams.x, 1e-4);
        float viewDepth = max(-(ubo.view * vec4(worldPos, 1.0)).z, nearP);
        uint tileZ = uint(clamp(log(viewDepth / nearP) * ubo.clusterParams.w, 0.0, ubo.clusterParams.z - 1.0));
        uint froxelIdx = (tileZ * gridY + tileY) * gridX + tileX;
        if (froxelIdx < uint(decalClusterGrid.cells.length())) {
            uvec2 cell = decalClusterGrid.cells[froxelIdx];
            uint dCount = min(cell.y, 32u);
            uint maxIdx = (decalClusterIndices.data.length() > 1) ? (uint(decalClusterIndices.data.length()) - 1u) : 0u;
            for (uint t = 0u; t < dCount; ++t) {
                uint slot = cell.x + t;
                if (slot >= maxIdx) { break; }
                int i = int(decalClusterIndices.data[1u + slot]);
                if (i < 0 || i >= count) { continue; }
                applySingleDecal(i, worldPos, albedo, N, roughness);
            }
        }
        return;
    }
    for (int i = 0; i < count; ++i) {
        applySingleDecal(i, worldPos, albedo, N, roughness);
    }
}

void main() {
    float nLenSq = dot(fragNormal, fragNormal);
    vec3 geomN = (nLenSq > 1e-12) ? (fragNormal * inversesqrt(nLenSq)) : vec3(0.0, 1.0, 0.0);
    vec3 V = normalize(ubo.cameraPos.xyz - fragWorldPos);

    vec3 T = vec3(1.0, 0.0, 0.0);
    vec3 B = vec3(0.0, 1.0, 0.0);
    bool hasTangent = false;
    float tLenSq = dot(fragTangent.xyz, fragTangent.xyz);
    if (tLenSq > 1e-8) {
        T = fragTangent.xyz * inversesqrt(tLenSq);
        T = normalize(T - geomN * dot(geomN, T));
        B = cross(geomN, T) * (fragTangent.w < 0.0 ? -1.0 : 1.0);
        hasTangent = true;
    }

    vec2 uv = fragTexCoord * matUbo.uvTransform.xy + matUbo.uvTransform.zw;
    if (hasTangent && matUbo.parallaxParams.x > 0.5 && matUbo.parallaxParams.z > 0.5) {
        vec3 viewDirTS = vec3(dot(V, T), dot(V, B), dot(V, geomN));
        uv = parallaxOcclusionMap(uv, viewDirTS, matUbo.parallaxParams.y);
    }

    vec3 matColor = pcs.materialDiffuse.rgb;
    float hasCustomTexture = max(pcs.materialDiffuse.a, matUbo.mapFlags.x);
    vec4 texColor = (hasCustomTexture > 0.5)
        ? texture(diffuseTex, uv)
        : vec4(1.0);

    Q3D_MP vec3 albedo = (hasCustomTexture > 0.5) ? texColor.rgb : matColor;
    if (dot(albedo, albedo) < 1e-6) {
        albedo = vec3(0.75, 0.75, 0.75);
    }

    Q3D_MP float baseAlpha = (hasCustomTexture > 0.5) ? texColor.a : 1.0;
    Q3D_MP float outAlpha = clamp(baseAlpha * matUbo.pbrParams.z, 0.0, 1.0);
    if (matUbo.pbrParams.w >= 0.0 && outAlpha < matUbo.pbrParams.w) {
        discard;
    }

    Q3D_MP vec3 emissive = max(matUbo.emissiveParams.rgb, vec3(0.0));
    if (matUbo.parallaxParams.w > 0.5) {
        emissive *= max(texture(emissiveTex, uv).rgb, vec3(0.0));
    }

    if (matUbo.emissiveParams.w > 0.5) {
        Q3D_MP vec3 unlitColor = albedo + emissive;
        if (ubo.lightParams.z > 0.5) {
            unlitColor = acesTonemap(unlitColor);
        }
        outColor = vec4(max(unlitColor, vec3(0.0)), outAlpha);
        return;
    }

    Q3D_MP float ao = 1.0;
    if (matUbo.aoParams.x > 0.5) {
        ao = mix(1.0, clamp(texture(aoTex, uv).r, 0.0, 1.0), clamp(matUbo.aoParams.y, 0.0, 1.0));
    }

    vec3 N = geomN;
    if (hasTangent && matUbo.mapFlags.y > 0.5) {
        Q3D_MP vec3 mapN = texture(normalTex, uv).xyz * 2.0 - 1.0;
        N = normalize(T * mapN.x + B * mapN.y + geomN * mapN.z);
    }

    Q3D_MP float roughness = clamp(matUbo.pbrParams.y, 0.04, 1.0);
    if (matUbo.mapFlags.z > 0.5) {
        roughness = clamp(roughness * texture(roughnessTex, uv).g, 0.04, 1.0);
    }

    Q3D_MP float metallic = clamp(matUbo.pbrParams.x, 0.0, 1.0);
    if (matUbo.mapFlags.w > 0.5) {
        metallic = clamp(metallic * texture(metallicTex, uv).b, 0.0, 1.0);
    }

    // Apply clustered oriented-box decals (B-156) in world space before lighting.
    applyDecals(fragWorldPos, albedo, N, roughness);

    Q3D_MP float clearcoat = clamp(matUbo.clearcoatParams.x, 0.0, 1.0);
    Q3D_MP float clearcoatRoughness = clamp(matUbo.clearcoatParams.y, 0.04, 1.0);
    vec3 Nc = geomN;
    if (clearcoat > 0.0 && hasTangent && matUbo.clearcoatParams.z > 0.5) {
        Q3D_MP vec3 ccMapN = texture(clearcoatNormalTex, uv).xyz * 2.0 - 1.0;
        Nc = normalize(T * ccMapN.x + B * ccMapN.y + geomN * ccMapN.z);
    }
    Q3D_MP vec3 sheenColor = max(matUbo.sheenParams.rgb, vec3(0.0));
    Q3D_MP float sheenRoughness = clamp(matUbo.sheenParams.w, 0.04, 1.0);
    bool hasSheen = max(sheenColor.r, max(sheenColor.g, sheenColor.b)) > 1e-4;
    Q3D_MP float transmission = clamp(matUbo.transmissionParams.x, 0.0, 1.0);
    Q3D_MP float ior = clamp(matUbo.transmissionParams.y, 1.0, 3.0);
    Q3D_MP float iorF0 = pow((ior - 1.0) / (ior + 1.0), 2.0);

    float lLenSq = dot(ubo.lightPos.xyz, ubo.lightPos.xyz);
    vec3 L = (lLenSq > 1e-12)
        ? (ubo.lightPos.xyz * inversesqrt(lLenSq))
        : normalize(vec3(0.3, 0.8, 0.4));

    vec3 F0 = mix(vec3(iorF0), albedo, metallic);
    int dirCount = int(clamp(ubo.dirLightParams.x, 0.0, 4.0));
    int primaryIdx = int(ubo.dirLightParams.y + 0.5);
    vec3 Lo = vec3(0.0);
    vec3 clearcoatLo = vec3(0.0);
    vec3 sheenLo = vec3(0.0);
    for (int i = 0; i < 4; ++i) {
        if (i >= dirCount) {
            break;
        }
        vec4 dlDir = ubo.dirLights[i].direction;
        vec4 dlCol = ubo.dirLights[i].color;
        if (dlCol.w <= 0.0) {
            continue;
        }
        float dLenSq = dot(dlDir.xyz, dlDir.xyz);
        vec3 Li = (dLenSq > 1e-12) ? (dlDir.xyz * inversesqrt(dLenSq)) : L;
        vec3 Hi = normalize(V + Li);
        float NDF = distributionGGX(N, Hi, roughness);
        float G = geometrySmith(N, V, Li, roughness);
        vec3 F = fresnelSchlick(max(dot(Hi, V), 0.0), F0);
        vec3 numerator = NDF * G * F;
        float denominator = 4.0 * max(dot(N, V), 0.0) * max(dot(N, Li), 0.0) + 0.0001;
        vec3 specular = numerator / denominator;
        vec3 kD = (vec3(1.0) - F) * (1.0 - metallic) * (1.0 - transmission);
        float NdotL = max(dot(N, Li), 0.0);
        float shadow = (i == primaryIdx && dlDir.w > 0.5 && ubo.lightPos.w > 0.5)
            ? shadowCalculation(fragPosLightSpace, N, Li, fragWorldPos)
            : 0.0;
        vec3 radiance = dlCol.rgb * dlCol.w;
        Lo += (1.0 - shadow) * (kD * albedo / PI + specular) * radiance * NdotL;
        if (clearcoat > 0.0) {
            float ccNdotL = max(dot(Nc, Li), 0.0);
            float ccNDF = distributionGGX(Nc, Hi, clearcoatRoughness);
            float ccG = geometrySmith(Nc, V, Li, clearcoatRoughness);
            float ccF = fresnelSchlick(max(dot(Hi, V), 0.0), vec3(0.04)).x;
            float ccSpec = (ccNDF * ccG * ccF) / (4.0 * max(dot(Nc, V), 0.0) * ccNdotL + 0.0001);
            clearcoatLo += (1.0 - shadow) * vec3(ccSpec) * radiance * ccNdotL * clearcoat;
        }
        if (hasSheen) {
            float shNdotH = max(dot(N, Hi), 0.0);
            float shNdotV = max(dot(N, V), 0.0);
            float shD = distributionCharlie(sheenRoughness, shNdotH);
            float shV = visibilityAshikhmin(shNdotV, NdotL);
            sheenLo += (1.0 - shadow) * sheenColor * (shD * shV) * radiance * NdotL;
        }
    }
    Lo += localLights(N, V, albedo, roughness, metallic, fragWorldPos, F0, transmission);

    // Sky/ground hemisphere irradiance, refined by the prefiltered IBL chain.
    Q3D_MP float up = N.y * 0.5 + 0.5;
    Q3D_MP vec3 skyColor = vec3(0.45, 0.62, 0.85);
    Q3D_MP vec3 groundColor = vec3(0.28, 0.25, 0.21);
    Q3D_MP vec3 irradiance = mix(groundColor, skyColor, up);
    irradiance = sampleIrradiance(N, L, irradiance);
    vec3 R = reflect(-V, N);
    Q3D_MP vec3 F_ibl = fresnelSchlick(max(dot(N, V), 0.0), F0);
    Q3D_MP vec3 diffuseIBL = (1.0 - F_ibl) * (1.0 - metallic) * (1.0 - transmission) * albedo * irradiance;
    if (giUniforms.params.x > 0.5) {
        vec3 giIrr = evaluateGiIrradiance(fragWorldPos, N);
        diffuseIBL += (1.0 - F_ibl) * (1.0 - metallic) * (1.0 - transmission) * albedo * giIrr;
    }

    // Roughness selects the prefiltered mip: level 0 is mirror-sharp, the
    // coarsest level is a wide-cone average (diffuse-like) radiance.
    float maxIblLod = max(ubo.lightParams.w - 1.0, 0.0);
    float iblLod = roughness * maxIblLod;

    vec3 specIBL = vec3(0.0);
    if (ubo.reflectionParams.x > 0.5) {
        vec3 env = sampleEnvironmentLod(R, L, iblLod);
        vec3 reflected = env;
        // Screen-space scene hits replace the environment on smooth surfaces.
        float ssrWeight = (1.0 - roughness) * (1.0 - roughness);
        if (ssrWeight > 0.02) {
            reflected = mix(env, traceScreenSpaceReflection(fragWorldPos, N, R, env), ssrWeight);
        }
        // Baked probe radiance takes over from SSR as roughness rises.
        if (ubo.probePosition.w > 0.0) {
            float probeDist = length(fragWorldPos - ubo.probePosition.xyz);
            float inside = 1.0 - smoothstep(ubo.probePosition.w * 0.6, ubo.probePosition.w, probeDist);
            vec3 probeR = (ubo.probeBoxMin.w > 0.5)
                ? parallaxCorrectDir(fragWorldPos, R, ubo.probePosition.xyz, ubo.probeBoxMin.xyz, ubo.probeBoxMax.xyz)
                : R;
            vec3 probeColor = textureLod(reflectionProbe, probeR, roughness * 4.0).rgb;
            reflected = mix(reflected, probeColor, smoothstep(0.15, 0.75, roughness) * inside);
        }
        // Roughness widens the reflection toward the diffuse irradiance.
        reflected = mix(irradiance, reflected, 1.0 - roughness * 0.85);
        specIBL = F_ibl * reflected * (1.0 - roughness * 0.85);
    }

    // Transmission / refraction (B-142): sample background history or environment
    // along Snell's refracted ray, tinted by base albedo. Uses sceneHistoryColor
    // (never an active render-pass attachment) so MSAA/render-pass barriers stay clean.
    vec3 transmitted = vec3(0.0);
    if (transmission > 0.0) {
        float eta = 1.0 / ior;
        vec3 refractDir = refract(-V, N, eta);
        if (dot(refractDir, refractDir) < 1e-6) {
            refractDir = -V;
        }
        vec3 bgSample = sampleEnvironmentLod(refractDir, L, roughness * maxIblLod);
        if (ubo.reflectionParams.w > 0.5) {
            vec2 refrUv;
            float refrDepth;
            if (projectWorldToUv(fragWorldPos + refractDir * 0.5, refrUv, refrDepth)) {
                bgSample = texture(sceneHistoryColor, refrUv).rgb;
            }
        }
        transmitted = bgSample * albedo * (1.0 - F_ibl) * (1.0 - metallic) * transmission;
    }

    // Clearcoat energy conservation + top-layer specular IBL (B-142).
    float ccF_ibl = 0.0;
    vec3 ccSpecIBL = vec3(0.0);
    if (clearcoat > 0.0) {
        ccF_ibl = fresnelSchlick(max(dot(Nc, V), 0.0), vec3(0.04)).x * clearcoat;
        if (ubo.reflectionParams.x > 0.5) {
            vec3 Rc = reflect(-V, Nc);
            vec3 ccEnv = sampleEnvironmentLod(Rc, L, clearcoatRoughness * maxIblLod);
            ccSpecIBL = ccEnv * ccF_ibl * (1.0 - clearcoatRoughness * 0.65);
        }
    }

    // Subtle grazing sheen ambient term (B-142).
    vec3 sheenIBL = vec3(0.0);
    if (hasSheen) {
        float grazing = pow(clamp(1.0 - max(dot(N, V), 0.0), 0.0, 1.0), 3.0);
        sheenIBL = sheenColor * irradiance * grazing * 0.5;
    }

    vec3 baseLayer = ((diffuseIBL + specIBL) * ao + Lo + transmitted + sheenLo + sheenIBL) * (1.0 - ccF_ibl);
    vec3 color = baseLayer + clearcoatLo + ccSpecIBL + emissive;
    // Lighting above is linear HDR. On HDR targets `lightParams.z` is 0 and ACES
    // runs at the end of `post_composite.comp` after SSAO/OIT/bloom; on the
    // direct-to-swapchain fallback `lightParams.z` is 1 so tonemapping runs here.
    if (ubo.lightParams.z > 0.5) {
        color = acesTonemap(color);
    }
    outColor = vec4(max(color, vec3(0.0)), outAlpha);
}

