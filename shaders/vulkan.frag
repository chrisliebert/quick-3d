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
    LightUniforms lights[16];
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
} ubo;

// Local-light shadow depth atlas (one cube per point light, one face per spot light)
layout(set = 0, binding = 7) uniform samplerCubeArray localShadowCube;


layout(set = 0, binding = 3) uniform sampler2D normalTex;
layout(set = 0, binding = 4) uniform sampler2D roughnessTex;
layout(set = 0, binding = 5) uniform sampler2D metallicTex;
layout(set = 0, binding = 8) uniform sampler2D heightTex;
layout(set = 0, binding = 9) uniform sampler2D emissiveTex;
layout(set = 0, binding = 10) uniform sampler2D aoTex;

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
} matUbo;

layout(set = 1, binding = 0) uniform samplerCube skyboxCubemap;
layout(set = 1, binding = 1) uniform sampler2D sceneHistoryColor;
layout(set = 1, binding = 2) uniform sampler2D sceneHistoryDepth;
layout(set = 1, binding = 3) uniform samplerCube reflectionProbe;

// Forward+ per-tile light lists ([count, idx0, ...] per 16x16 tile), filled by
// the compute pass in vulkan_light_cull.comp. Unbound (length 0) when
// Forward+ culling is disabled.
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

// Point-light shadow: 3x3 PCF around the fragment-to-light direction in the light's cube.
float pointLocalShadow(int i, vec3 worldPos) {
    vec3 toLight = ubo.localShadows[i].positionFar.xyz - worldPos;
    float dist = length(toLight);
    vec3 dir = toLight / max(dist, 1e-4);
    float layer = ubo.localShadows[i].params.x;
    float near = ubo.localShadows[i].params.z;
    float far = ubo.localShadows[i].params.w > 0.5 ? ubo.localShadows[i].positionFar.w : 1.0;
    float bias = 0.02 * far;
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
    if (abs(ndc.x) > 1.0 || abs(ndc.y) > 1.0 || ndc.z > 1.0) {
        return 0.0;
    }
    float s = ndc.x * 0.5 + 0.5;
    float t = ndc.y * 0.5 + 0.5;
    vec3 dir = vec3(1.0, -(2.0 * t - 1.0), -(2.0 * s - 1.0));
    float layer = ubo.localShadows[i].params.x;
    float near = ubo.localShadows[i].params.z;
    float far = ubo.localShadows[i].positionFar.w;
    vec3 toLight = ubo.localShadows[i].positionFar.xyz - worldPos;
    float dist = length(toLight);
    float bias = 0.02 * far;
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
    if (ubo.localShadows[i].params.w < 0.5) {
        return 0.0;
    }
    if (ubo.lights[i].direction.w > 0.5) {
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

// Direct point/spot light radiance using the same Cook-Torrance BRDF as the sun.
// Attenuation is inverse-square with a smooth range cutoff.
vec3 localLightContribution(int i, vec3 N, vec3 V, vec3 albedo, float roughness,
                            float metallic, vec3 worldPos, vec3 F0);

vec3 localLights(vec3 N, vec3 V, vec3 albedo, float roughness, float metallic, vec3 worldPos) {
    vec3 acc = vec3(0.0);
    if (ubo.lightParams.x < 0.5) {
        return acc;
    }
    int count = clamp(int(ubo.lightParams.y), 0, 16);
    vec3 F0 = mix(vec3(0.04), albedo, metallic);

    // Forward+ tile light list: iterate only indices whose light range sphere
    // intersects this 16x16 tile's frustum.
    if (tileLists.lists.length() > 0u && tileLists.lists[0] != 0xFFFFFFFFu) {
        uint tileX = uint(gl_FragCoord.x) / 16u;
        uint tileY = uint(gl_FragCoord.y) / 16u;
        uint gridX = (uint(ubo.viewport.x) + 15u) / 16u;
        uint base = (tileY * gridX + tileX) * 32u;
        uint tileCount = min(tileLists.lists[base], 16u);
        for (uint t = 0u; t < tileCount; ++t) {
            int i = int(tileLists.lists[base + 1u + t]);
            if (i >= count) { continue; }
            acc += localLightContribution(i, N, V, albedo, roughness, metallic, worldPos, F0);
        }
        return acc;
    }

    for (int i = 0; i < count; ++i) {
        acc += localLightContribution(i, N, V, albedo, roughness, metallic, worldPos, F0);
    }
    return acc;
}

vec3 localLightContribution(int i, vec3 N, vec3 V, vec3 albedo, float roughness,
                            float metallic, vec3 worldPos, vec3 F0) {
        float range = ubo.lights[i].position.w;
        if (range <= 0.0) {
            return vec3(0.0);
        }
        vec3 toLight = ubo.lights[i].position.xyz - worldPos;
        float dist = max(length(toLight), 1e-4);
        vec3 L = toLight / dist;
        float cutoff = clamp(1.0 - pow(dist / range, 4.0), 0.0, 1.0);
        float attenuation = cutoff * cutoff / max(dist * dist, 1e-4);

        float spotAtten = 1.0;
        if (ubo.lights[i].direction.w > 0.5) {
            float cosAngle = dot(-L, ubo.lights[i].direction.xyz);
            spotAtten = smoothstep(ubo.lights[i].spot.y, ubo.lights[i].spot.x, cosAngle);
        }

        vec3 H = normalize(V + L);
        float NdotL = max(dot(N, L), 0.0);
        float NDF = distributionGGX(N, H, roughness);
        float G = geometrySmith(N, V, L, roughness);
        vec3 F = fresnelSchlick(max(dot(H, V), 0.0), F0);
        vec3 kD = (vec3(1.0) - F) * (1.0 - metallic);
        vec3 specular = (NDF * G * F) / (4.0 * max(dot(N, V), 0.0) * NdotL + 0.0001);
        float shadow = 1.0 - localShadow(i, worldPos);
        return (kD * albedo / PI + specular) * ubo.lights[i].color.rgb * ubo.lights[i].color.w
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

bool projectWorldToUv(vec3 worldPos, out vec2 uv, out float depth) {
    mat4 viewProj = vulkanClipMatrix() * ubo.projection * ubo.view;
    vec4 clip = viewProj * vec4(worldPos, 1.0);
    if (clip.w <= 1e-5) {
        return false;
    }
    vec3 ndc = clip.xyz / clip.w;
    uv = ndc.xy * 0.5 + 0.5;
    depth = ndc.z;
    return uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0 && depth >= 0.0 && depth <= 1.0;
}

vec3 reconstructWorld(vec2 uv, float depth) {
    vec4 clip = vec4(uv * 2.0 - 1.0, depth, 1.0);
    vec4 world = ubo.invViewProj * clip;
    return world.xyz / max(world.w, 1e-5);
}

vec3 traceScreenSpaceReflection(vec3 origin, vec3 R, vec3 fallback) {
    if (ubo.reflectionParams.w < 0.5) {
        return fallback;
    }

    float stepLen = 0.18;
    vec3 pos = origin + R * 0.08;
    vec3 hitColor = fallback;
    float hitWeight = 0.0;

    for (int i = 0; i < 24; ++i) {
        pos += R * stepLen;
        stepLen *= 1.12;

        vec2 uv;
        float rayDepth;
        if (!projectWorldToUv(pos, uv, rayDepth)) {
            break;
        }

        float sceneDepth = texture(sceneHistoryDepth, uv).r;
        if (sceneDepth >= 0.9995) {
            continue;
        }
        if (rayDepth + 0.0015 < sceneDepth) {
            continue;
        }

        vec3 scenePos = reconstructWorld(uv, sceneDepth);
        float delta = length(pos - scenePos);
        if (delta < 0.65 + float(i) * 0.04) {
            vec2 edge = min(uv, 1.0 - uv);
            float edgeFade = smoothstep(0.0, 0.08, min(edge.x, edge.y));
            hitColor = texture(sceneHistoryColor, uv).rgb;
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

    for (int i = 0; i < 32; ++i) {
        if (currentLayerDepth >= currentDepthMapValue || float(i) >= numLayers) {
            break;
        }
        currentTexCoords -= deltaTexCoords;
        currentDepthMapValue = 1.0 - textureLod(heightTex, currentTexCoords, 0.0).r;
        currentLayerDepth += layerDepth;
    }

    vec2 prevTexCoords = currentTexCoords + deltaTexCoords;
    float afterDepth = currentDepthMapValue - currentLayerDepth;
    float beforeDepth =
        (1.0 - textureLod(heightTex, prevTexCoords, 0.0).r) - (currentLayerDepth - layerDepth);
    float denom = afterDepth - beforeDepth;
    float weight = (abs(denom) > 1e-6) ? clamp(afterDepth / denom, 0.0, 1.0) : 0.0;
    return mix(currentTexCoords, prevTexCoords, weight);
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

    float lLenSq = dot(ubo.lightPos.xyz, ubo.lightPos.xyz);
    vec3 L = (lLenSq > 1e-12)
        ? (ubo.lightPos.xyz * inversesqrt(lLenSq))
        : normalize(vec3(0.3, 0.8, 0.4));

    vec3 F0 = mix(vec3(0.04), albedo, metallic);
    int dirCount = int(clamp(ubo.dirLightParams.x, 0.0, 4.0));
    int primaryIdx = int(ubo.dirLightParams.y + 0.5);
    vec3 Lo = vec3(0.0);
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
        vec3 kD = (vec3(1.0) - F) * (1.0 - metallic);
        float NdotL = max(dot(N, Li), 0.0);
        float shadow = (i == primaryIdx && dlDir.w > 0.5 && ubo.lightPos.w > 0.5)
            ? shadowCalculation(fragPosLightSpace, N, Li, fragWorldPos)
            : 0.0;
        vec3 radiance = dlCol.rgb * dlCol.w;
        Lo += (1.0 - shadow) * (kD * albedo / PI + specular) * radiance * NdotL;
    }
    Lo += localLights(N, V, albedo, roughness, metallic, fragWorldPos);

    // Sky/ground hemisphere irradiance, refined by the prefiltered IBL chain.
    Q3D_MP float up = N.y * 0.5 + 0.5;
    Q3D_MP vec3 skyColor = vec3(0.45, 0.62, 0.85);
    Q3D_MP vec3 groundColor = vec3(0.28, 0.25, 0.21);
    Q3D_MP vec3 irradiance = mix(groundColor, skyColor, up);
    irradiance = sampleIrradiance(N, L, irradiance);
    vec3 R = reflect(-V, N);
    Q3D_MP vec3 F_ibl = fresnelSchlick(max(dot(N, V), 0.0), F0);
    Q3D_MP vec3 diffuseIBL = (1.0 - F_ibl) * (1.0 - metallic) * albedo * irradiance;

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
            reflected = mix(env, traceScreenSpaceReflection(fragWorldPos, R, env), ssrWeight);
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

    vec3 color = (diffuseIBL + specIBL) * ao + Lo + emissive;
    // Lighting above is linear HDR. On HDR targets `lightParams.z` is 0 and ACES
    // runs at the end of `post_composite.comp` after SSAO/OIT/bloom; on the
    // direct-to-swapchain fallback `lightParams.z` is 1 so tonemapping runs here.
    if (ubo.lightParams.z > 0.5) {
        color = acesTonemap(color);
    }
    outColor = vec4(max(color, vec3(0.0)), outAlpha);
}

