// Copyright (C) 2016-2026 Chris Liebert
// MSL (Metal Shading Language) sources for the native Metal backend (GH #23, B-036).
//
// These sources are compiled at runtime by the Metal framework itself
// (`newLibraryWithSource:options:error:`), which is headlessly verifiable on
// macOS: a compile error surfaces as an NSError instead of crashing. The
// GLSL sources in `shaders/` remain the Vulkan path; the MSL equivalents
// mirror their vertex layouts and uniform buffers.

/// Lit/PBR vertex+fragment pass (mirrors `shaders/vulkan.vert` + `vulkan.frag`).
#[cfg(target_os = "macos")]
pub const LIT_PIPELINE_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

// Mirrors renderer.rs `FrameUniforms` (projection, view, lightSpaceMatrix,
// lightPos, cameraPos) plus the Metal-specific camera-space clip conversion
// matrix and reflection uniforms. MSL matrices are column-major, matching
// `Mat4::to_cols_array_2d`.
//
// `VertexPbr` uses packed vectors (stride 48 bytes) to match Rust's
// `#[repr(C)] VertexPbr` ([f32; 3], [f32; 3], [f32; 2], [f32; 4]) 1:1.
struct VertexPbr {
    packed_float3 position;
    packed_float3 normal;
    packed_float2 texcoord;
    packed_float4 tangent;
};

// Mirrors Rust `#[repr(C)] common::VertexSkinInfluence` (24 bytes, 4-byte aligned)
// and `common::MAX_SKIN_JOINTS` for 4-bone linear blend skinning (B-064 / B-096).
constant uint MAX_SKIN_JOINTS = 128u;
struct VertexSkinInfluence {
    ushort joints[4];
    float weights[4];
};

// Mirrors Rust `#[repr(C)] renderer::types::GpuMorphDelta` (48 bytes).
struct MorphDelta {
    float4 position;
    float4 normal;
    float4 tangent;
};

// Mirrors Rust `#[repr(C)] renderer::types::GpuMorphParams` (32 bytes).
struct MorphParams {
    uint4 params; // x = target_count, y = vertex_count, z = base_vertex, w = delta_base
    uint4 extra;  // x = weight_base, yzw = reserved
};

struct SkinParams {
    uint4 params; // x = has_skinning (0/1), y = joint_count, z = base_vertex, w = palette_base
};

// Mirrors Rust `#[repr(C)] gi::GpuGiUniforms` (64 bytes, B-157).
struct GiUniforms {
    float4 originSpacingX;
    float4 spacingYzBiasHyst;
    uint4 dimensions;
    float4 params; // x = enabled, y = intensity, z = rayCount, w = frameIndex
};

// Mirrors Rust `#[repr(C)] gi::GpuGiProbeData` (144 bytes, B-157).
struct GiProbeData {
    float4 coeffs[9];
};

struct LightUniforms {
    float4 position;   // xyz = world position, w = range
    float4 color;      // rgb = color, w = intensity
    float4 direction;  // xyz = spot direction, w = type (0 point, 1 spot)
    float4 spot;       // x = cos(inner), y = cos(outer)
};

// Mirrors Rust `DirectionalLightUniforms` (32 bytes).
struct DirectionalLightUniforms {
    float4 direction;  // xyz = normalized direction toward light, w = cast_shadows (0/1)
    float4 color;      // rgb = linear color, w = intensity
};

// Bound at fragment [[buffer(8)]] (144 bytes).
struct DirectionalLightBlock {
    float4 dirLightParams; // x = active count, y = primary shadow-casting packed index
    DirectionalLightUniforms dirLights[4];
};

// Mirrors Rust `renderer::types::DecalUniforms` (192 bytes, B-156).
struct DecalUniforms {
    float4x4 invModel;
    float4x4 model;
    float4 albedo;
    float4 params; // x = target roughness, y = roughness blend, z = normal strength, w = blend mode
    float4 bounds; // xyz = center, w = radius (<= 0 disables)
    float4 extra;  // x = edge fade width
};

// Bound at fragment [[buffer(11)]] (16 bytes).
struct DecalBlock {
    float4 params; // x = active count, y = enabled (0/1)
};

// Mirrors Rust `renderer::types::LocalShadowUniforms` (480 bytes).
struct LocalShadowUniforms {
    float4 positionFar;      // xyz = light pos, w = far plane
    float4 params;           // x = base slice, y = face count (6 point / 1 spot), z = near, w = enabled
    float4x4 spotMatrix;
    float4x4 faceMatrices[6];
};

// Bound at fragment [[buffer(13)]].
struct LocalShadowBlock {
    float4 params; // x = enabled (0/1), y = count (<= 16)
    LocalShadowUniforms shadows[16];
};

// Bound at fragment [[buffer(14)]] (208 bytes, matches Vulkan CSM layout).
struct CascadeShadowBlock {
    float4x4 cascadeLightSpace[3];
    float4 cascadeSplits; // xyz = split end distances from camera, w = cascade count
};

struct FrameUniforms {
    float4x4 projection;
    float4x4 view;
    float4x4 lightSpaceMatrix;
    float4 lightPos;
    float4 cameraPos;
    float4x4 cameraSpaceMatrix;
    float4 reflectionParams;
    float4 viewport;
    float4x4 invViewProj;
    // x = local lights enabled, y = active light count
    float4 lightParams;
    // xyz = probe position, w = probe radius (0 disables probe blending;
    // the Metal backend has no probe capture yet and always uploads 0)
    float4 probePosition;
    float4 probeBoxMin;
    float4 probeBoxMax;
};

struct DrawBlock {
    float4x4 model;       // offset 0
    float4x4 normalCols;  // offset 64
    float4 diffuse;       // offset 128 (rgb = diffuse, a = hasCustomTexture)
};

// Mirrors renderer.rs `MaterialUniforms` (144 bytes).
struct MaterialUniforms {
    // x = metallicFactor, y = roughnessFactor, z = opacity, w = alphaCutoff (< 0 disables cutout)
    float4 pbrParams;
    // xy = uvScale, zw = uvOffset
    float4 uvTransform;
    // x = hasAlbedo, y = hasNormal, z = hasRoughness, w = hasMetallic
    float4 mapFlags;
    // x = parallaxEnabled, y = parallaxScale, z = hasHeight, w = hasEmissive
    float4 parallaxParams;
    // rgb = linear emissiveFactor, w = unlit (0.0 or 1.0)
    float4 emissiveParams;
    // x = hasAo, y = aoStrength, zw = reserved
    float4 aoParams;
    // x = clearcoatFactor, y = clearcoatRoughness, z = hasClearcoatNormal, w = reserved (B-142)
    float4 clearcoatParams;
    // rgb = sheenColor, w = sheenRoughness (B-142)
    float4 sheenParams;
    // x = transmissionFactor, y = ior (default 1.5), zw = reserved (B-142)
    float4 transmissionParams;
};

struct VertexOut {
    float4 position [[position]];
    float3 worldNormal;
    float3 worldPos;
    float4 lightSpacePos;
    float4 worldTangent;
    float2 uv;
};

constant float PI = 3.14159265359;

constant float2 poissonDisk[16] = {
    float2(-0.94201624, -0.39906216),
    float2( 0.94558609, -0.76890725),
    float2(-0.09418410, -0.92938870),
    float2( 0.34495938,  0.29387760),
    float2(-0.91588581,  0.45771432),
    float2(-0.81544232, -0.87912464),
    float2(-0.38277543,  0.27676845),
    float2( 0.97484398,  0.75648379),
    float2( 0.44323325, -0.97511554),
    float2( 0.53742981, -0.47373420),
    float2(-0.26496911, -0.41893023),
    float2( 0.79197514,  0.19090188),
    float2(-0.24188840,  0.99706507),
    float2(-0.81409955,  0.91437590),
    float2( 0.19984126,  0.78641367),
    float2( 0.14383161, -0.14100790)
};

static float shadowCalculationLayer(
    float4 fragLightSpacePos,
    float3 normal,
    float3 lightDir,
    int layer,
    texture2d_array<float> shadowMap,
    sampler shadowSampler)
{
    float3 projCoords = fragLightSpacePos.xyz / max(fragLightSpacePos.w, 0.0001);
    float2 uv = float2(projCoords.x * 0.5 + 0.5, 0.5 - projCoords.y * 0.5);

    if (uv.x < 0.0 || uv.x > 1.0 ||
        uv.y < 0.0 || uv.y > 1.0 ||
        projCoords.z < 0.0 || projCoords.z > 1.0) {
        return 0.0;
    }

    float currentDepth = projCoords.z;
    float bias = max(0.0015 * (1.0 - dot(normal, lightDir)), 0.00035);
    float2 texelSize = 1.0 / float2(shadowMap.get_width(), shadowMap.get_height());
    float shadow = 0.0;
    float filterRadius = 2.0;
    for (int i = 0; i < 16; ++i) {
        float pcfDepth = shadowMap.sample(shadowSampler, uv + poissonDisk[i] * texelSize * filterRadius, layer).r;
        shadow += (currentDepth - bias) > pcfDepth ? 1.0 : 0.0;
    }
    return shadow / 16.0;
}

static float shadowCalculation(
    float4 fragLightSpacePos,
    float3 normal,
    float3 lightDir,
    float3 worldPos,
    constant FrameUniforms& uniforms,
    constant CascadeShadowBlock& cascades,
    texture2d_array<float> shadowMap,
    sampler shadowSampler)
{
    int cascadeCount = int(clamp(cascades.cascadeSplits.w, 1.0, 3.0));
    if (cascadeCount <= 1) {
        return shadowCalculationLayer(fragLightSpacePos, normal, lightDir, 0, shadowMap, shadowSampler);
    }
    float dist = abs((uniforms.view * float4(worldPos, 1.0)).z);
    int layer = cascadeCount - 1;
    for (int i = 0; i < cascadeCount; ++i) {
        if (dist <= cascades.cascadeSplits[i]) {
            layer = i;
            break;
        }
    }
    float4 lsPos = cascades.cascadeLightSpace[layer] * float4(worldPos, 1.0);
    return shadowCalculationLayer(lsPos, normal, lightDir, layer, shadowMap, shadowSampler);
}

static float distributionCharlie(float roughness, float NdotH) {
    float r = max(roughness, 0.04);
    float invR = 1.0 / (r * r);
    float cos2h = NdotH * NdotH;
    float sin2h = max(1.0 - cos2h, 0.0078125);
    return (2.0 + invR) * pow(sin2h, invR * 0.5) / (2.0 * PI);
}

static float visibilityAshikhmin(float NdotV, float NdotL) {
    return 1.0 / max(4.0 * (NdotL + NdotV - NdotL * NdotV), 1e-4);
}

static float3 proceduralSkyMetal(float3 dir, float3 sunDir) {
    float elev = clamp(dir.y, -1.0, 1.0);
    float up = max(elev, 0.0);
    float3 zenithColor  = float3(0.015, 0.120, 0.520);
    float3 midSkyColor  = float3(0.095, 0.365, 0.830);
    float3 horizonColor = float3(0.450, 0.735, 0.945);
    float3 seaHazeColor = float3(0.220, 0.440, 0.630);
    float3 deepSeaColor = float3(0.025, 0.095, 0.190);

    float3 sky = mix(horizonColor, midSkyColor, (up > 0.0) ? pow(up, 0.38) : 0.0);
    sky = mix(sky, zenithColor, smoothstep(0.14, 0.90, up));
    if (elev < 0.0) {
        float down = clamp(-elev, 0.0, 1.0);
        float3 below = mix(horizonColor, seaHazeColor, smoothstep(0.0, 0.14, down));
        below = mix(below, deepSeaColor, smoothstep(0.08, 0.65, down));
        sky = below;
    }

    float sunDot = max(dot(dir, sunDir), 0.0);
    float aboveHorizonFade = smoothstep(-0.08, 0.12, elev);
    float mieHalo = (sunDot > 0.0) ? (pow(sunDot, 10.0) * 0.18 + pow(sunDot, 96.0) * 0.50) : 0.0;
    float sunDisc = smoothstep(0.9988, 0.99965, sunDot) * 2.4;
    sky += float3(1.0, 0.92, 0.76) * (mieHalo + sunDisc) * aboveHorizonFade;
    sky = sky / (float3(1.0) + sky * 0.35);
    return max(sky, float3(0.0));
}

static float distributionGGX(float3 N, float3 H, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float NdotH = max(dot(N, H), 0.0);
    float NdotH2 = NdotH * NdotH;
    float denom = (NdotH2 * (a2 - 1.0) + 1.0);
    return a2 / max(PI * denom * denom, 1e-6);
}

static float geometrySchlickGGX(float NdotV, float roughness) {
    float r = roughness + 1.0;
    float k = (r * r) / 8.0;
    return NdotV / max(NdotV * (1.0 - k) + k, 1e-6);
}

static float geometrySmith(float3 N, float3 V, float3 L, float roughness) {
    return geometrySchlickGGX(max(dot(N, V), 0.0), roughness) *
           geometrySchlickGGX(max(dot(N, L), 0.0), roughness);
}

static float3 fresnelSchlick(float cosTheta, float3 F0) {
    return F0 + (1.0 - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

// Accumulates direct point/spot light radiance using the same Cook-Torrance BRDF
// as the sun. Attenuation is inverse-square with a smooth range cutoff.
// When Forward+ per-object culling is active (lightParams.w > 0.5) the shader
// iterates only the light indices listed in the per-draw `lightList` buffer.
static float3 decodeOctahedralDir(float2 oct) {
    float2 p = oct;
    float z = 1.0 - abs(p.x) - abs(p.y);
    if (z < 0.0) {
        float2 oldP = p;
        p.x = (1.0 - abs(oldP.y)) * (oldP.x >= 0.0 ? 1.0 : -1.0);
        p.y = (1.0 - abs(oldP.x)) * (oldP.y >= 0.0 ? 1.0 : -1.0);
    }
    float3 v = float3(p, z);
    float lenSq = dot(v, v);
    return (lenSq > 1e-12) ? (v * rsqrt(lenSq)) : float3(1.0, 0.0, 0.0);
}

static float3 evaluateAreaLight(
    device const LightUniforms& light, float3 N, float3 V, float3 albedo,
    float roughness, float metallic, float3 worldPos, float3 F0, float range, float ltype)
{
    float3 center = light.position.xyz;
    float3 axis = light.direction.xyz;
    float aLenSq = dot(axis, axis);
    axis = (aLenSq > 1e-12) ? (axis * rsqrt(aLenSq)) : float3(0.0, -1.0, 0.0);
    float3 R = reflect(-V, N);
    float alpha = max(roughness * roughness, 0.0016);
    float3 diffusePt;
    float3 specPt;
    float effRadius;
    float facing = 1.0;

    if (ltype < 2.5) {
        float hw = max(light.spot.x, 0.0);
        float hh = max(light.spot.y, 0.0);
        float3 right = decodeOctahedralDir(light.spot.zw);
        right = right - axis * dot(right, axis);
        float rLenSq = dot(right, right);
        if (rLenSq <= 1e-12) {
            float3 fb = (abs(axis.x) < 0.9) ? float3(1.0, 0.0, 0.0) : float3(0.0, 0.0, 1.0);
            right = fb - axis * dot(fb, axis);
            rLenSq = dot(right, right);
        }
        right *= rsqrt(max(rLenSq, 1e-12));
        float3 up = normalize(cross(axis, right));
        float3 d = worldPos - center;
        diffusePt = center + right * clamp(dot(d, right), -hw, hw) + up * clamp(dot(d, up), -hh, hh);
        float rDotN = dot(R, axis);
        if (abs(rDotN) > 1e-4) {
            float t = dot(center - worldPos, axis) / rDotN;
            if (t > 0.0) {
                float3 hit = worldPos + R * t - center;
                specPt = center + right * clamp(dot(hit, right), -hw, hw) + up * clamp(dot(hit, up), -hh, hh);
            } else {
                specPt = diffusePt;
            }
        } else {
            specPt = diffusePt;
        }
        float3 toDiff = diffusePt - worldPos;
        facing = smoothstep(0.0, 0.08, dot(axis, -toDiff / max(length(toDiff), 1e-4)));
        effRadius = sqrt(max(hw * hh, 1e-6));
    } else {
        float hl = max(light.spot.x, 0.0);
        float rad = max(light.spot.y, 0.0);
        float3 p0 = center - axis * hl;
        float3 seg = axis * (2.0 * hl);
        float segLenSq = dot(seg, seg);
        float tDiff = (segLenSq > 1e-12) ? clamp(dot(worldPos - p0, seg) / segLenSq, 0.0, 1.0) : 0.5;
        diffusePt = p0 + seg * tDiff;
        float3 L0 = p0 - worldPos;
        float rDotLd = dot(R, seg);
        float tSpec = clamp((dot(R, L0) * rDotLd - dot(L0, seg)) / max(segLenSq - rDotLd * rDotLd, 1e-6), 0.0, 1.0);
        float3 closestOnSeg = L0 + seg * tSpec;
        float3 centerToRay = dot(closestOnSeg, R) * R - closestOnSeg;
        specPt = worldPos + closestOnSeg + centerToRay * clamp(rad / max(length(centerToRay), 1e-4), 0.0, 1.0);
        effRadius = rad + 0.25 * hl;
    }

    float3 toDiff = diffusePt - worldPos;
    float distDiff = max(length(toDiff), 1e-4);
    float3 Ld = toDiff / distDiff;
    float cutoff = saturate(1.0 - pow(distDiff / range, 4.0));
    float attenuation = cutoff * cutoff / max(distDiff * distDiff, 1e-4);
    if (attenuation <= 0.0 || facing <= 0.0) { return float3(0.0); }
    float3 toSpec = specPt - worldPos;
    float distSpec = max(length(toSpec), 1e-4);
    float3 Ls = toSpec / distSpec;
    float alphaPrime = clamp(alpha + effRadius / (2.0 * distSpec), 0.0, 1.0);
    float normFactor = alpha / max(alphaPrime, 1e-4);
    normFactor *= normFactor;
    float3 Hs = normalize(V + Ls);
    float NdotLd = max(dot(N, Ld), 0.0);
    float NdotLs = max(dot(N, Ls), 0.0);
    float NdotV = max(dot(N, V), 0.0);
    float NDF = distributionGGX(N, Hs, roughness) * normFactor;
    float G = geometrySmith(N, V, Ls, roughness);
    float3 F = fresnelSchlick(max(dot(Hs, V), 0.0), F0);
    float3 kD = (float3(1.0) - F) * (1.0 - metallic);
    float3 specular = (NDF * G * F) / (4.0 * NdotV * NdotLs + 0.0001);
    float3 radiance = light.color.rgb * light.color.w * attenuation * facing;
    return (kD * albedo / PI * NdotLd + specular * NdotLs) * radiance;
}

static float localShadowLinearDepthMetal(float ndc, float nearP, float farP) {
    float z = 2.0 * ndc - 1.0;
    return 2.0 * nearP * farP / (z * (nearP - farP) + farP + nearP);
}

static float localShadowMetal(
    int i,
    float3 worldPos,
    float ltype,
    constant LocalShadowBlock& lsBlock,
    texture2d_array<float> localShadowMap,
    sampler shadowSampler)
{
    if (lsBlock.params.x < 0.5 || i < 0 || i >= 16 || ltype > 1.5) {
        return 0.0;
    }
    constant LocalShadowUniforms& ls = lsBlock.shadows[i];
    if (ls.params.w < 0.5) {
        return 0.0;
    }
    uint slice = uint(ls.params.x + 0.5);
    float4x4 mat = ls.spotMatrix;
    if (ltype < 0.5) {
        float3 d = worldPos - ls.positionFar.xyz;
        float3 ad = abs(d);
        int face = 0;
        if (ad.x >= ad.y && ad.x >= ad.z) {
            face = (d.x >= 0.0) ? 0 : 1;
        } else if (ad.y >= ad.x && ad.y >= ad.z) {
            face = (d.y >= 0.0) ? 2 : 3;
        } else {
            face = (d.z >= 0.0) ? 4 : 5;
        }
        slice += uint(face);
        mat = ls.faceMatrices[face];
    }
    float4 clip = mat * float4(worldPos, 1.0);
    if (clip.w <= 1e-5) {
        return 0.0;
    }
    float3 ndc = clip.xyz / clip.w;
    if (abs(ndc.x) > 1.0 || abs(ndc.y) > 1.0 || ndc.z < 0.0 || ndc.z > 1.0) {
        return 0.0;
    }
    float2 uv = float2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    float nearP = max(ls.params.z, 0.01);
    float farP = max(ls.positionFar.w, nearP + 0.01);
    float dist = localShadowLinearDepthMetal(ndc.z, nearP, farP);
    float bias = max(0.008 * farP, 0.04);
    float2 texel = 1.0 / max(float2(localShadowMap.get_width(), localShadowMap.get_height()), float2(1.0));
    float shadow = 0.0;
    for (int k = 0; k < 9; ++k) {
        float2 suv = clamp(uv + poissonDisk[k] * texel * 1.5, float2(0.0), float2(1.0));
        float ndcDepth = localShadowMap.sample(shadowSampler, suv, slice).r;
        float occluder = localShadowLinearDepthMetal(ndcDepth, nearP, farP);
        shadow += (dist - bias) > occluder ? 1.0 : 0.0;
    }
    return shadow / 9.0;
}

static float3 localLights(
    float3 N, float3 V, float3 albedo, float roughness, float metallic,
    constant FrameUniforms& uniforms, float3 fragWorldPos,
    device const uint* lightList,
    device const LightUniforms* lights,
    constant LocalShadowBlock& lsBlock,
    texture2d_array<float> localShadowMap,
    sampler shadowSampler)
{
    float3 acc = float3(0.0);
    if (uniforms.lightParams.x < 0.5 || lights == nullptr) { return acc; }
    int count = min(int(uniforms.lightParams.y), 1024);
    float3 F0 = mix(float3(0.04), albedo, metallic);
    // Forward+ per-object culling (B-086; Vulkan uses Forward3D clustered froxels, B-147):
    // when lightParams.w > 0.5 and a light list is bound, iterate only that list
    // ([count, idx0, idx1, ...]); otherwise iterate every packed light slot.
    uint limit = (uniforms.lightParams.w > 0.5 && lightList != nullptr)
        ? min(lightList[0], (uint)128)
        : (uint)count;
    for (uint t = 0u; t < limit; ++t) {
        int i = (uniforms.lightParams.w > 0.5 && lightList != nullptr)
            ? (int)lightList[1 + t]
            : (int)t;
        if (i < 0 || i >= count) { continue; }
        device const LightUniforms& light = lights[i];
        float range = light.position.w;
        if (range <= 0.0) { continue; }
        float ltype = light.direction.w;
        if (ltype > 1.5) {
            acc += evaluateAreaLight(light, N, V, albedo, roughness, metallic, fragWorldPos, F0, range, ltype);
            continue;
        }
        float3 toLight = light.position.xyz - fragWorldPos;
        float dist = max(length(toLight), 1e-4);
        float3 L = toLight / dist;
        float cutoff = saturate(1.0 - pow(dist / range, 4.0));
        float attenuation = cutoff * cutoff / max(dist * dist, 1e-4);
        float spotAtten = 1.0;
        if (ltype > 0.5) {
            float cosAngle = dot(-L, light.direction.xyz);
            spotAtten = smoothstep(light.spot.y, light.spot.x, cosAngle);
        }
        float shadow = localShadowMetal(i, fragWorldPos, ltype, lsBlock, localShadowMap, shadowSampler);
        float3 H = normalize(V + L);
        float NdotL = max(dot(N, L), 0.0);
        float NDF = distributionGGX(N, H, roughness);
        float G = geometrySmith(N, V, L, roughness);
        float3 F = fresnelSchlick(max(dot(H, V), 0.0), F0);
        float3 kD = (float3(1.0) - F) * (1.0 - metallic);
        float3 specular = (NDF * G * F) / (4.0 * max(dot(N, V), 0.0) * NdotL + 0.0001);
        acc += (1.0 - shadow) * (kD * albedo / PI + specular) * light.color.rgb * light.color.w
             * attenuation * spotAtten * NdotL;
    }
    return acc;
}

// Narkowicz ACES filmic approximation (linear input, linear output in [0, 1]).
static float3 acesTonemap(float3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

// Apply target-major morph targets (B-158) before skeletal skinning.
static void applyMorphTargets(
    thread float3& pos,
    thread float3& norm,
    thread float3& tan,
    uint vid,
    constant MorphParams& mp,
    device const MorphDelta* deltas,
    device const float* weights)
{
    uint targetCount = mp.params.x;
    uint vertexCount = mp.params.y;
    uint baseVertex = mp.params.z;
    if (targetCount == 0u || vertexCount == 0u || deltas == nullptr || weights == nullptr) {
        return;
    }
    if (vid < baseVertex) {
        return;
    }
    uint localVid = vid - baseVertex;
    if (localVid >= vertexCount) {
        return;
    }
    uint deltaBase = mp.params.w;
    uint weightBase = mp.extra.x;
    for (uint t = 0u; t < targetCount; ++t) {
        float w = weights[weightBase + t];
        if (abs(w) < 1e-6) {
            continue;
        }
        device const MorphDelta& d = deltas[deltaBase + t * vertexCount + localVid];
        pos += d.position.xyz * w;
        norm += d.normal.xyz * w;
        tan += d.tangent.xyz * w;
    }
}

// 4-bone linear blend skinning matching `shaders/vulkan.vert` (B-064 / B-096).
static void applySkinning(
    thread float3& pos,
    thread float3& norm,
    thread float3& tan,
    uint vid,
    constant SkinParams& sp,
    device const VertexSkinInfluence* influences,
    device const float4x4* palette)
{
    if (sp.params.x == 0u || sp.params.y == 0u || influences == nullptr || palette == nullptr) {
        return;
    }
    uint infIdx = (vid >= sp.params.z) ? (vid - sp.params.z) : 0u;
    VertexSkinInfluence inf = influences[infIdx];
    float wSum = inf.weights[0] + inf.weights[1] + inf.weights[2] + inf.weights[3];
    if (wSum <= 1e-6) {
        return;
    }
    float4x4 skinMat = float4x4(0.0);
    uint jointCount = min(sp.params.y, MAX_SKIN_JOINTS);
    uint palBase = sp.params.w;
    for (uint k = 0u; k < 4u; ++k) {
        float w = inf.weights[k] / wSum;
        if (w <= 0.0) {
            continue;
        }
        uint j = min((uint)inf.joints[k], jointCount - 1u);
        skinMat += palette[palBase + j] * w;
    }
    float3x3 skin3 = float3x3(skinMat[0].xyz, skinMat[1].xyz, skinMat[2].xyz);
    pos = (skinMat * float4(pos, 1.0)).xyz;
    norm = skin3 * norm;
    tan = skin3 * tan;
}

// Evaluate SH L2 diffuse irradiance for a single probe (B-157 parity with vulkan.frag).
static float3 evaluateGiProbeSh(device const GiProbeData& probe, float3 normal) {
    const float c0 = 0.28209479;
    const float c1 = 0.48860251;
    const float c2_0 = 1.09254843;
    const float c2_1 = 0.31539157;
    const float c2_2 = 0.54627422;
    const float a0 = 3.14159265;
    const float a1 = 2.09439510;
    const float a2 = 0.78539816;
    float invPi = 1.0 / PI;
    float x = normal.x;
    float y = normal.y;
    float z = normal.z;
    float3 res = float3(0.0);
    res += probe.coeffs[0].rgb * (c0 * a0 * invPi);
    res += probe.coeffs[1].rgb * (c1 * y * a1 * invPi);
    res += probe.coeffs[2].rgb * (c1 * z * a1 * invPi);
    res += probe.coeffs[3].rgb * (c1 * x * a1 * invPi);
    res += probe.coeffs[4].rgb * (c2_0 * x * y * a2 * invPi);
    res += probe.coeffs[5].rgb * (c2_0 * y * z * a2 * invPi);
    res += probe.coeffs[6].rgb * (c2_1 * (3.0 * z * z - 1.0) * a2 * invPi);
    res += probe.coeffs[7].rgb * (c2_0 * x * z * a2 * invPi);
    res += probe.coeffs[8].rgb * (c2_2 * (x * x - y * y) * a2 * invPi);
    return max(res, float3(0.0));
}

// Trilinear SH L2 GI probe grid lookup (exact port of shaders/vulkan.frag:201-231).
static float3 evaluateGiIrradiance(
    float3 worldPos,
    float3 normal,
    constant GiUniforms& giUniforms,
    device const GiProbeData* giProbes)
{
    int count = int(giUniforms.dimensions.w);
    if (giUniforms.params.x < 0.5 || count <= 0 || giProbes == nullptr) {
        return float3(0.0);
    }
    float3 biased = worldPos + normal * max(giUniforms.spacingYzBiasHyst.z, 0.0);
    float3 origin = giUniforms.originSpacingX.xyz;
    float3 spacing = max(float3(giUniforms.originSpacingX.w, giUniforms.spacingYzBiasHyst.x, giUniforms.spacingYzBiasHyst.y), float3(0.05));
    int dx = int(max(giUniforms.dimensions.x, 1u));
    int dy = int(max(giUniforms.dimensions.y, 1u));
    int dz = int(max(giUniforms.dimensions.z, 1u));
    float3 g = clamp((biased - origin) / spacing, float3(0.0), float3(float(dx - 1), float(dy - 1), float(dz - 1)));
    int3 p0 = int3(floor(g));
    int3 p1 = min(p0 + int3(1), int3(dx - 1, dy - 1, dz - 1));
    float3 f = clamp(g - float3(p0), float3(0.0), float3(1.0));
    int i000 = min((p0.z * dy + p0.y) * dx + p0.x, count - 1);
    int i100 = min((p0.z * dy + p0.y) * dx + p1.x, count - 1);
    int i010 = min((p0.z * dy + p1.y) * dx + p0.x, count - 1);
    int i110 = min((p0.z * dy + p1.y) * dx + p1.x, count - 1);
    int i001 = min((p1.z * dy + p0.y) * dx + p0.x, count - 1);
    int i101 = min((p1.z * dy + p0.y) * dx + p1.x, count - 1);
    int i011 = min((p1.z * dy + p1.y) * dx + p0.x, count - 1);
    int i111 = min((p1.z * dy + p1.y) * dx + p1.x, count - 1);
    float3 c00 = mix(evaluateGiProbeSh(giProbes[i000], normal), evaluateGiProbeSh(giProbes[i100], normal), f.x);
    float3 c10 = mix(evaluateGiProbeSh(giProbes[i010], normal), evaluateGiProbeSh(giProbes[i110], normal), f.x);
    float3 c01 = mix(evaluateGiProbeSh(giProbes[i001], normal), evaluateGiProbeSh(giProbes[i101], normal), f.x);
    float3 c11 = mix(evaluateGiProbeSh(giProbes[i011], normal), evaluateGiProbeSh(giProbes[i111], normal), f.x);
    float3 c0 = mix(c00, c10, f.y);
    float3 c1 = mix(c01, c11, f.y);
    return mix(c0, c1, f.z) * max(giUniforms.params.y, 0.0);
}

// Oriented-box decal projection (exact port of shaders/vulkan.frag:850-895, B-156).
static void applyDecals(
    float3 worldPos,
    thread float3& albedo,
    thread float3& N,
    thread float& roughness,
    constant DecalBlock& decalBlock,
    device const DecalUniforms* decals)
{
    if (decalBlock.params.y < 0.5 || decals == nullptr) {
        return;
    }
    int count = clamp(int(decalBlock.params.x), 0, 256);
    for (int i = 0; i < count; ++i) {
        device const DecalUniforms& d = decals[i];
        if (d.bounds.w <= 0.0) {
            continue;
        }
        float4 localPos = d.invModel * float4(worldPos, 1.0);
        if (abs(localPos.x) > 0.5 || abs(localPos.y) > 0.5 || abs(localPos.z) > 0.5) {
            continue;
        }
        float maxCoord = max(abs(localPos.x), max(abs(localPos.y), abs(localPos.z)));
        float edgeDist = max(0.5 - maxCoord, 0.0);
        float fadeW = clamp(d.extra.x, 0.0, 0.5);
        float edgeAlpha = (fadeW > 1e-5) ? smoothstep(0.0, fadeW, edgeDist) : 1.0;
        float3 decalFwd = d.model[2].xyz;
        float fLenSq = dot(decalFwd, decalFwd);
        decalFwd = (fLenSq > 1e-12) ? (decalFwd * rsqrt(fLenSq)) : float3(0.0, 0.0, 1.0);
        float angleFade = smoothstep(0.0, 0.25, dot(N, decalFwd));
        float w = clamp(d.albedo.a * edgeAlpha * angleFade, 0.0, 1.0);
        if (w <= 1e-4) {
            continue;
        }
        float3 dCol = max(d.albedo.rgb, float3(0.0));
        float mode = d.params.w;
        if (mode > 1.5) {
            albedo = albedo + dCol * w;
        } else if (mode > 0.5) {
            albedo = albedo * (float3(1.0) - float3(w) + dCol * w);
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
}

vertex VertexOut quick3d_lit_vertex(
    device const VertexPbr* vertices [[buffer(0)]],
    device const float4x4* instance_models [[buffer(1)]],
    constant FrameUniforms& uniforms [[buffer(3)]],
    constant DrawBlock& draw [[buffer(4)]],
    uint vid [[vertex_id]],
    uint instance_id [[instance_id]])
{
    VertexOut out;
    float4x4 instModel = instance_models[instance_id];
    float4x4 worldMat = draw.model * instModel;
    float3 pos = float3(vertices[vid].position);
    float3 norm = float3(vertices[vid].normal);
    float2 tc = float2(vertices[vid].texcoord);
    float4 tan = float4(vertices[vid].tangent);
    float4 world = worldMat * float4(pos, 1.0);
    float4 viewPos = uniforms.view * world;
    // OpenGL-style clip space -> Metal clip space (Y-up, z [-1,1] -> [0,1]).
    out.position = uniforms.cameraSpaceMatrix * uniforms.projection * viewPos;
    out.worldPos = world.xyz;
    out.lightSpacePos = uniforms.lightSpaceMatrix * world;
    float3x3 normalMat = float3x3(
        draw.normalCols[0].xyz,
        draw.normalCols[1].xyz,
        draw.normalCols[2].xyz
    );
    float3x3 instMat3 = float3x3(
        instModel[0].xyz,
        instModel[1].xyz,
        instModel[2].xyz
    );
    out.worldNormal = normalMat * (instMat3 * norm);
    float3x3 worldMat3 = float3x3(worldMat[0].xyz, worldMat[1].xyz, worldMat[2].xyz);
    out.worldTangent = float4(worldMat3 * tan.xyz, tan.w);
    out.uv = float2(tc.x, 1.0 - tc.y);
    return out;
}

// Skinned + morph-target lit vertex entry point (B-096 / B-158 / B-153 parity).
// Kept separate from `quick3d_lit_vertex` so existing Metal draw encoders do not
// bind unused skin/morph buffer slots.
vertex VertexOut quick3d_lit_vertex_skinned(
    device const VertexPbr* vertices [[buffer(0)]],
    device const float4x4* instance_models [[buffer(1)]],
    constant FrameUniforms& uniforms [[buffer(3)]],
    constant DrawBlock& draw [[buffer(4)]],
    device const VertexSkinInfluence* skin_influences [[buffer(8)]],
    device const float4x4* skin_palette [[buffer(9)]],
    constant SkinParams& skin_params [[buffer(10)]],
    constant MorphParams& morph_params [[buffer(11)]],
    device const MorphDelta* morph_deltas [[buffer(12)]],
    device const float* morph_weights [[buffer(13)]],
    uint vid [[vertex_id]],
    uint instance_id [[instance_id]])
{
    VertexOut out;
    float4x4 instModel = instance_models[instance_id];
    float4x4 worldMat = draw.model * instModel;
    float3 pos = float3(vertices[vid].position);
    float3 norm = float3(vertices[vid].normal);
    float2 tc = float2(vertices[vid].texcoord);
    float4 tan = float4(vertices[vid].tangent);
    float3 tan3 = tan.xyz;
    applyMorphTargets(pos, norm, tan3, vid, morph_params, morph_deltas, morph_weights);
    applySkinning(pos, norm, tan3, vid, skin_params, skin_influences, skin_palette);
    float4 world = worldMat * float4(pos, 1.0);
    float4 viewPos = uniforms.view * world;
    out.position = uniforms.cameraSpaceMatrix * uniforms.projection * viewPos;
    out.worldPos = world.xyz;
    out.lightSpacePos = uniforms.lightSpaceMatrix * world;
    float3x3 normalMat = float3x3(
        draw.normalCols[0].xyz,
        draw.normalCols[1].xyz,
        draw.normalCols[2].xyz
    );
    float3x3 instMat3 = float3x3(
        instModel[0].xyz,
        instModel[1].xyz,
        instModel[2].xyz
    );
    out.worldNormal = normalMat * (instMat3 * norm);
    float3x3 worldMat3 = float3x3(worldMat[0].xyz, worldMat[1].xyz, worldMat[2].xyz);
    out.worldTangent = float4(worldMat3 * tan3, tan.w);
    out.uv = float2(tc.x, 1.0 - tc.y);
    return out;
}

static bool projectWorldToUvMetal(float3 worldPos, float4x4 viewProj, thread float2& uv, thread float& rayDepth) {
    float4 clip = viewProj * float4(worldPos, 1.0);
    if (clip.w <= 1e-5) {
        return false;
    }
    float3 ndc = clip.xyz / clip.w;
    uv = float2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    rayDepth = ndc.z;
    return uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0 && rayDepth >= 0.0 && rayDepth <= 1.0;
}

static float3 reconstructWorldMetal(float2 uv, float depth, float4x4 invViewProj) {
    float4 world = invViewProj * float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    return world.xyz / max(world.w, 1e-5);
}

fragment float4 quick3d_lit_fragment(
    VertexOut in [[stage_in]],
    constant FrameUniforms& uniforms [[buffer(3)]],
    constant DrawBlock& draw [[buffer(4)]],
    constant MaterialUniforms& matUbo [[buffer(5)]],
    texture2d<float> diffuseTex [[texture(0)]],
    texture2d_array<float> shadowMap [[texture(1)]],
    texture2d<float> normalTex [[texture(2)]],
    texture2d<float> roughnessTex [[texture(3)]],
    texture2d<float> metallicTex [[texture(4)]],
    texturecube<float> skyboxCubemap [[texture(5)]],
    texture2d<float> sceneHistoryColor [[texture(6)]],
    texture2d<float> sceneHistoryDepth [[texture(7)]],
    texture2d<float> emissiveTex [[texture(8)]],
    texture2d<float> aoTex [[texture(9)]],
    texture2d<float> clearcoatNormalTex [[texture(10)]],
    texture2d_array<float> localShadowMap [[texture(11)]],
    sampler diffuseSampler [[sampler(0)]],
    sampler shadowSampler [[sampler(1)]],
    sampler skyboxSampler [[sampler(2)]],
    device const uint* lightList [[buffer(6)]],
    device const LightUniforms* lights [[buffer(7)]],
    constant DirectionalLightBlock& dirBlock [[buffer(8)]],
    constant GiUniforms& giUniforms [[buffer(9)]],
    device const GiProbeData* giProbes [[buffer(10)]],
    constant DecalBlock& decalBlock [[buffer(11)]],
    device const DecalUniforms* decals [[buffer(12)]],
    constant LocalShadowBlock& localShadowBlock [[buffer(13)]],
    constant CascadeShadowBlock& cascadeBlock [[buffer(14)]])
{
    float2 uv = in.uv * matUbo.uvTransform.xy + matUbo.uvTransform.zw;
    float3 matColor = draw.diffuse.rgb;
    float hasCustomTexture = max(draw.diffuse.a, matUbo.mapFlags.x);
    float4 texColor = (hasCustomTexture > 0.5)
        ? diffuseTex.sample(diffuseSampler, uv)
        : float4(1.0);

    float3 albedo = (hasCustomTexture > 0.5) ? texColor.rgb : matColor;
    if (dot(albedo, albedo) < 1e-6) {
        albedo = float3(0.75, 0.75, 0.75);
    }

    float baseAlpha = (hasCustomTexture > 0.5) ? texColor.a : 1.0;
    float outAlpha = clamp(baseAlpha * matUbo.pbrParams.z, 0.0, 1.0);
    if (matUbo.pbrParams.w >= 0.0 && outAlpha < matUbo.pbrParams.w) {
        discard_fragment();
    }

    float3 emissive = max(matUbo.emissiveParams.rgb, float3(0.0));
    if (matUbo.parallaxParams.w > 0.5) {
        emissive *= max(emissiveTex.sample(diffuseSampler, uv).rgb, float3(0.0));
    }

    if (matUbo.emissiveParams.w > 0.5) {
        float3 unlitColor = albedo + emissive;
        if (uniforms.lightParams.z > 0.5) {
            unlitColor = acesTonemap(unlitColor);
        }
        return float4(max(unlitColor, float3(0.0)), outAlpha);
    }

    float ao = 1.0;
    if (matUbo.aoParams.x > 0.5) {
        ao = mix(1.0, clamp(aoTex.sample(diffuseSampler, uv).r, 0.0, 1.0), clamp(matUbo.aoParams.y, 0.0, 1.0));
    }

    float nLenSq = dot(in.worldNormal, in.worldNormal);
    float3 N = (nLenSq > 1e-12) ? (in.worldNormal * rsqrt(nLenSq)) : float3(0.0, 1.0, 0.0);

    if (matUbo.mapFlags.y > 0.5) {
        float tLenSq = dot(in.worldTangent.xyz, in.worldTangent.xyz);
        if (tLenSq > 1e-8) {
            float3 T = in.worldTangent.xyz * rsqrt(tLenSq);
            T = normalize(T - N * dot(N, T));
            float3 B = cross(N, T) * (in.worldTangent.w < 0.0 ? -1.0 : 1.0);
            float3 mapN = normalTex.sample(diffuseSampler, uv).xyz * 2.0 - 1.0;
            N = normalize(T * mapN.x + B * mapN.y + N * mapN.z);
        }
    }

    float roughness = clamp(matUbo.pbrParams.y, 0.04, 1.0);
    if (matUbo.mapFlags.z > 0.5) {
        roughness = clamp(roughness * roughnessTex.sample(diffuseSampler, uv).g, 0.04, 1.0);
    }

    float metallic = clamp(matUbo.pbrParams.x, 0.0, 1.0);
    if (matUbo.mapFlags.w > 0.5) {
        metallic = clamp(metallic * metallicTex.sample(diffuseSampler, uv).b, 0.0, 1.0);
    }

    // Apply oriented-box decals before lighting (B-156 parity).
    applyDecals(in.worldPos, albedo, N, roughness, decalBlock, decals);

    float3 lLenSqVec = uniforms.lightPos.xyz;
    float lLenSq = dot(lLenSqVec, lLenSqVec);
    float3 L = (lLenSq > 1e-12)
        ? (lLenSqVec * rsqrt(lLenSq))
        : normalize(float3(0.3, 0.8, 0.4));
    float3 V = normalize(uniforms.cameraPos.xyz - in.worldPos);
    float3 sheenColor = max(matUbo.sheenParams.rgb, float3(0.0));
    float sheenRoughness = clamp(matUbo.sheenParams.w, 0.04, 1.0);
    bool hasSheen = max(sheenColor.r, max(sheenColor.g, sheenColor.b)) > 1e-4;
    float transmission = clamp(matUbo.transmissionParams.x, 0.0, 1.0);
    float ior = clamp(matUbo.transmissionParams.y, 1.0, 3.0);
    float iorF0 = pow((ior - 1.0) / (ior + 1.0), 2.0);
    float3 F0 = mix(float3(iorF0), albedo, metallic);

    float clearcoat = clamp(matUbo.clearcoatParams.x, 0.0, 1.0);
    float clearcoatRoughness = clamp(matUbo.clearcoatParams.y, 0.04, 1.0);
    float3 Nc = (nLenSq > 1e-12) ? (in.worldNormal * rsqrt(nLenSq)) : float3(0.0, 1.0, 0.0);
    if (clearcoat > 0.0 && matUbo.clearcoatParams.z > 0.5) {
        float tLenSq = dot(in.worldTangent.xyz, in.worldTangent.xyz);
        if (tLenSq > 1e-8) {
            float3 T = normalize(in.worldTangent.xyz * rsqrt(tLenSq) - Nc * dot(Nc, in.worldTangent.xyz * rsqrt(tLenSq)));
            float3 B = cross(Nc, T) * (in.worldTangent.w < 0.0 ? -1.0 : 1.0);
            float3 ccMapN = clearcoatNormalTex.sample(diffuseSampler, uv).xyz * 2.0 - 1.0;
            Nc = normalize(T * ccMapN.x + B * ccMapN.y + Nc * ccMapN.z);
        }
    }

    int dirCount = int(clamp(dirBlock.dirLightParams.x, 0.0, 4.0));
    int primaryIdx = int(dirBlock.dirLightParams.y + 0.5);
    float3 Lo = float3(0.0);
    float3 clearcoatLo = float3(0.0);
    float3 sheenLo = float3(0.0);
    float primaryShadow = 0.0;
    if (dirCount > 0) {
        for (int i = 0; i < 4; ++i) {
            if (i >= dirCount) {
                break;
            }
            float4 dlDir = dirBlock.dirLights[i].direction;
            float4 dlCol = dirBlock.dirLights[i].color;
            if (dlCol.w <= 0.0) {
                continue;
            }
            float dLenSq = dot(dlDir.xyz, dlDir.xyz);
            float3 Li = (dLenSq > 1e-12) ? (dlDir.xyz * rsqrt(dLenSq)) : L;
            float3 Hi = normalize(V + Li);
            float NDF = distributionGGX(N, Hi, roughness);
            float G = geometrySmith(N, V, Li, roughness);
            float3 F = fresnelSchlick(max(dot(Hi, V), 0.0), F0);
            float3 specular = (NDF * G * F) / (4.0 * max(dot(N, V), 0.0) * max(dot(N, Li), 0.0) + 0.0001);
            float3 kD = (float3(1.0) - F) * (1.0 - metallic) * (1.0 - transmission);
            float NdotL = max(dot(N, Li), 0.0);
            float shadow = (i == primaryIdx && dlDir.w > 0.5 && uniforms.lightPos.w > 0.5)
                ? shadowCalculation(in.lightSpacePos, N, Li, in.worldPos, uniforms, cascadeBlock, shadowMap, shadowSampler)
                : 0.0;
            if (i == primaryIdx) {
                primaryShadow = shadow;
            }
            float3 radiance = dlCol.rgb * dlCol.w;
            Lo += (1.0 - shadow) * (kD * albedo / PI + specular) * radiance * NdotL;
            if (clearcoat > 0.0) {
                float ccNdotL = max(dot(Nc, Li), 0.0);
                float ccSpec = (distributionGGX(Nc, Hi, clearcoatRoughness) * geometrySmith(Nc, V, Li, clearcoatRoughness) * fresnelSchlick(max(dot(Hi, V), 0.0), float3(0.04)).x)
                    / (4.0 * max(dot(Nc, V), 0.0) * ccNdotL + 0.0001);
                clearcoatLo += (1.0 - shadow) * float3(ccSpec) * radiance * ccNdotL * clearcoat;
            }
            if (hasSheen) {
                float shD = distributionCharlie(sheenRoughness, max(dot(N, Hi), 0.0));
                float shV = visibilityAshikhmin(max(dot(N, V), 0.0), NdotL);
                sheenLo += (1.0 - shadow) * sheenColor * (shD * shV) * radiance * NdotL;
            }
        }
    } else {
        // Fallback when no directional light block entries are populated.
        float3 H = normalize(V + L);
        float NDF = distributionGGX(N, H, roughness);
        float G = geometrySmith(N, V, L, roughness);
        float3 F = fresnelSchlick(max(dot(H, V), 0.0), F0);
        float3 specular = (NDF * G * F) / (4.0 * max(dot(N, V), 0.0) * max(dot(N, L), 0.0) + 0.0001);
        float3 kD = (float3(1.0) - F) * (1.0 - metallic) * (1.0 - transmission);
        float NdotL = max(dot(N, L), 0.0);
        primaryShadow = (uniforms.lightPos.w > 0.5)
            ? shadowCalculation(in.lightSpacePos, N, L, in.worldPos, uniforms, cascadeBlock, shadowMap, shadowSampler)
            : 0.0;
        float3 sunRadiance = float3(2.45, 2.38, 2.25);
        Lo = (1.0 - primaryShadow) * (kD * albedo / PI + specular) * sunRadiance * NdotL;
        if (clearcoat > 0.0) {
            float ccNdotL = max(dot(Nc, L), 0.0);
            float ccSpec = (distributionGGX(Nc, H, clearcoatRoughness) * geometrySmith(Nc, V, L, clearcoatRoughness) * fresnelSchlick(max(dot(H, V), 0.0), float3(0.04)).x)
                / (4.0 * max(dot(Nc, V), 0.0) * ccNdotL + 0.0001);
            clearcoatLo = (1.0 - primaryShadow) * float3(ccSpec) * sunRadiance * ccNdotL * clearcoat;
        }
    }
    Lo += localLights(N, V, albedo, roughness, metallic, uniforms, in.worldPos, lightList, lights, localShadowBlock, localShadowMap, shadowSampler);
    float up = N.y * 0.5 + 0.5;
    float3 skyColor = float3(0.45, 0.62, 0.85);
    float3 groundColor = float3(0.28, 0.25, 0.21);
    float3 irradiance = mix(groundColor, skyColor, up);
    float3 R = reflect(-V, N);
    float3 F_ibl = fresnelSchlick(max(dot(N, V), 0.0), F0);
    float3 diffuseIBL = (1.0 - F_ibl) * (1.0 - metallic) * (1.0 - transmission) * albedo * irradiance;
    if (giUniforms.params.x > 0.5) {
        float3 giIrr = evaluateGiIrradiance(in.worldPos, N, giUniforms, giProbes);
        diffuseIBL += (1.0 - F_ibl) * (1.0 - metallic) * (1.0 - transmission) * albedo * giIrr;
    }
    float3 specIBL = float3(0.0);
    if (uniforms.reflectionParams.x > 0.5) {
        float3 env;
        if (uniforms.reflectionParams.y > 0.5 && uniforms.reflectionParams.z > 0.5) {
            env = skyboxCubemap.sample(skyboxSampler, R).rgb;
        } else if (uniforms.reflectionParams.y > 0.5) {
            env = proceduralSkyMetal(R, L);
        } else {
            float skyR = clamp(R.y * 0.5 + 0.5, 0.0, 1.0);
            env = mix(groundColor, float3(0.65, 0.80, 0.98), skyR);
        }
        float3 reflected = env;
        float ssrWeight = (1.0 - roughness) * (1.0 - roughness);
        if (ssrWeight > 0.02 && uniforms.reflectionParams.w > 0.5) {
            float4x4 viewProj = uniforms.cameraSpaceMatrix * uniforms.projection * uniforms.view;
            float2 originUv = float2(0.0);
            float originDepth = 0.0;
            bool hasOriginUv = projectWorldToUvMetal(in.worldPos, viewProj, originUv, originDepth);

            // Offset ray origin along surface normal so grazing rays clear the originating plane (GH #59).
            float camDist = length(in.worldPos - uniforms.cameraPos.xyz);
            float normalBias = max(0.02, camDist * 0.004);
            float3 pos = in.worldPos + N * normalBias + R * max(0.05, normalBias);
            float3 prevPos = pos;

            float stepLen = 0.18;
            const float depthBias = 0.0005;
            const float minUvDist = 0.012;
            float hitWeight = 0.0;
            float3 hitColor = env;
            constexpr sampler historySampler(coord::normalized, filter::linear, address::clamp_to_edge);
            constexpr sampler depthHistorySampler(coord::normalized, filter::nearest, address::clamp_to_edge);

            for (int i = 0; i < 24; ++i) {
                prevPos = pos;
                pos += R * stepLen;
                stepLen *= 1.12;
                float2 hitUv = float2(0.0);
                float rayDepth = 0.0;
                if (!projectWorldToUvMetal(pos, viewProj, hitUv, rayDepth)) {
                    break;
                }
                if (i < 2 && hasOriginUv && length(hitUv - originUv) < minUvDist) {
                    continue;
                }
                float sceneDepth = sceneHistoryDepth.sample(depthHistorySampler, hitUv).r;
                if (sceneDepth >= 0.9995) {
                    continue;
                }
                // In Metal [0=near, 1=far], a ray is behind a surface when rayDepth > sceneDepth.
                if (rayDepth < sceneDepth + depthBias) {
                    continue;
                }
                // Binary refinement between prevPos (in front) and pos (behind).
                float3 lo = prevPos;
                float3 hi = pos;
                float hitRayDepth = rayDepth;
                float hitSceneDepth = sceneDepth;
                for (int b = 0; b < 4; ++b) {
                    float3 mid = 0.5 * (lo + hi);
                    float2 midUv;
                    float midRayDepth;
                    if (!projectWorldToUvMetal(mid, viewProj, midUv, midRayDepth)) {
                        break;
                    }
                    float midSceneDepth = sceneHistoryDepth.sample(depthHistorySampler, midUv).r;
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
                float3 scenePos = reconstructWorldMetal(hitUv, hitSceneDepth, uniforms.invViewProj);
                float delta = length(hi - scenePos);
                float maxThickness = clamp(stepLen * 0.75, 0.04, 0.35);
                if (delta < maxThickness && hitRayDepth >= hitSceneDepth + depthBias) {
                    float2 edge = min(hitUv, 1.0 - hitUv);
                    hitWeight = smoothstep(0.0, 0.08, min(edge.x, edge.y));
                    hitColor = sceneHistoryColor.sample(historySampler, hitUv).rgb;
                    break;
                }
            }
            reflected = mix(env, mix(env, hitColor, hitWeight), ssrWeight);
        }
        // Baked probe radiance would blend in here by roughness (see vulkan.frag);
        // probePosition.w is always 0 on Metal until probe capture lands.
        reflected = mix(irradiance, reflected, 1.0 - roughness * 0.85);
        specIBL = F_ibl * reflected * (1.0 - roughness * 0.85);
    }
    float3 transmitted = float3(0.0);
    if (transmission > 0.0) {
        float3 refrDir = refract(-V, N, 1.0 / ior);
        if (dot(refrDir, refrDir) < 1e-6) { refrDir = -V; }
        float3 bgSample;
        if (uniforms.reflectionParams.y > 0.5 && uniforms.reflectionParams.z > 0.5) {
            bgSample = skyboxCubemap.sample(skyboxSampler, refrDir).rgb;
        } else if (uniforms.reflectionParams.y > 0.5) {
            bgSample = proceduralSkyMetal(refrDir, L);
        } else {
            bgSample = mix(groundColor, float3(0.65, 0.80, 0.98), clamp(refrDir.y * 0.5 + 0.5, 0.0, 1.0));
        }
        if (uniforms.reflectionParams.w > 0.5) {
            float4x4 viewProj = uniforms.cameraSpaceMatrix * uniforms.projection * uniforms.view;
            float2 refrUv;
            float refrDepth;
            if (projectWorldToUvMetal(in.worldPos + refrDir * 0.5, viewProj, refrUv, refrDepth)) {
                constexpr sampler refrS(coord::normalized, filter::linear, address::clamp_to_edge);
                bgSample = sceneHistoryColor.sample(refrS, refrUv).rgb;
            }
        }
        transmitted = bgSample * albedo * (1.0 - F_ibl) * (1.0 - metallic) * transmission;
    }
    float3 sheenIBL = float3(0.0);
    if (hasSheen) {
        float grazing = pow(clamp(1.0 - max(dot(N, V), 0.0), 0.0, 1.0), 3.0);
        sheenIBL = sheenColor * irradiance * grazing * 0.5;
    }
    float ccF_ibl = 0.0;
    float3 ccSpecIBL = float3(0.0);
    if (clearcoat > 0.0) {
        ccF_ibl = fresnelSchlick(max(dot(Nc, V), 0.0), float3(0.04)).x * clearcoat;
        if (uniforms.reflectionParams.x > 0.5) {
            float3 ccR = reflect(-V, Nc);
            float3 ccEnv;
            if (uniforms.reflectionParams.y > 0.5 && uniforms.reflectionParams.z > 0.5) {
                ccEnv = skyboxCubemap.sample(skyboxSampler, ccR).rgb;
            } else if (uniforms.reflectionParams.y > 0.5) {
                ccEnv = proceduralSkyMetal(ccR, L);
            } else {
                float skyR = clamp(ccR.y * 0.5 + 0.5, 0.0, 1.0);
                ccEnv = mix(groundColor, float3(0.65, 0.80, 0.98), skyR);
            }
            ccSpecIBL = ccEnv * ccF_ibl * (1.0 - clearcoatRoughness * 0.65);
        }
    }
    float3 baseLayer = ((diffuseIBL + specIBL) * ao + Lo + transmitted + sheenLo + sheenIBL) * (1.0 - ccF_ibl);
    float3 color = baseLayer + clearcoatLo + ccSpecIBL + emissive;
    if (uniforms.lightParams.z > 0.5) {
        color = acesTonemap(color);
    }

    return float4(max(color, float3(0.0)), outAlpha);
}
"#;

/// Directional shadow depth pass (mirrors `shaders/vulkan_shadow_depth.vert`).
#[cfg(target_os = "macos")]
pub const SHADOW_DEPTH_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct VertexPbr {
    packed_float3 position;
    packed_float3 normal;
    packed_float2 texcoord;
    packed_float4 tangent;
};

// Mirrors Rust `#[repr(C)] common::VertexSkinInfluence` (24 bytes, 4-byte aligned)
// and `common::MAX_SKIN_JOINTS` for 4-bone linear blend skinning (B-064 / B-096).
constant uint MAX_SKIN_JOINTS = 128u;
struct VertexSkinInfluence {
    ushort joints[4];
    float weights[4];
};

struct FrameUniforms {
    float4x4 projection;
    float4x4 view;
    float4x4 lightSpaceMatrix;
    float4 lightPos;
    float4 cameraPos;
    float4x4 cameraSpaceMatrix;
};

struct DrawBlock {
    float4x4 model;
    float4x4 normalCols;
    float4 diffuse;
};

vertex float4 quick3d_shadow_depth_vertex(
    device const VertexPbr* vertices [[buffer(0)]],
    device const float4x4* instance_models [[buffer(1)]],
    constant FrameUniforms& uniforms [[buffer(3)]],
    constant DrawBlock& draw [[buffer(4)]],
    constant float4x4& cascadeLightSpace [[buffer(5)]],
    uint vid [[vertex_id]],
    uint instance_id [[instance_id]])
{
    (void)uniforms;
    float4x4 instModel = instance_models[instance_id];
    float4 world = draw.model * instModel * float4(float3(vertices[vid].position), 1.0);
    return cascadeLightSpace * world;
}
"#;

/// Procedural/cubemap skybox pass (mirrors `shaders/skybox.vert` + `skybox.frag`).
#[cfg(target_os = "macos")]
pub const SKYBOX_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct FrameUniforms {
    float4x4 projection;
    float4x4 view;
    float4x4 lightSpaceMatrix;
    float4 lightPos;
    float4 cameraPos;
    float4x4 cameraSpaceMatrix;
};

struct SkyboxParams {
    // x > 0.5 => sample cubemap; x <= 0.5 => procedural atmospheric sky
    // y => sun intensity multiplier
    float4 params;
};

struct SkyboxVertexOut {
    float4 position [[position]];
    float3 dir;
};

vertex SkyboxVertexOut quick3d_skybox_vertex(
    device const packed_float3* positions [[buffer(0)]],
    constant FrameUniforms& uniforms [[buffer(3)]],
    uint vid [[vertex_id]])
{
    SkyboxVertexOut out;
    float3 pos = float3(positions[vid]);
    out.dir = pos;
    float4x4 rotView = float4x4(
        float4(uniforms.view[0].xyz, 0.0),
        float4(uniforms.view[1].xyz, 0.0),
        float4(uniforms.view[2].xyz, 0.0),
        float4(0.0, 0.0, 0.0, 1.0)
    );
    float4 clipPos = uniforms.cameraSpaceMatrix * uniforms.projection * rotView * float4(pos, 1.0);
    out.position = clipPos.xyww;
    return out;
}

static float waveBasis(float2 p) {
    float2 warp = float2(sin(p.y * 1.13 + 0.71), cos(p.x * 1.27 - 0.53));
    float2 q = p + 0.42 * warp;
    float a = sin(q.x * 1.07 + cos(q.y * 0.93 + 0.41));
    float b = sin(q.y * 1.19 - sin(q.x * 0.89 - 1.13));
    float c = cos((q.x + q.y) * 0.77 + sin((q.x - q.y) * 0.71 + 0.29));
    return (a + b + c) * (1.0 / 3.0);
}

static float fbmSmooth(float2 p) {
    const float2x2 rot = float2x2(float2(0.80, -0.60), float2(0.60, 0.80));
    float sum = 0.0;
    float amp = 0.50;
    float norm = 0.0;
    for (int i = 0; i < 6; ++i) {
        sum += amp * (0.5 + 0.5 * waveBasis(p));
        norm += amp;
        p = rot * p * 1.97 + float2(11.3, 19.7);
        amp *= 0.50;
    }
    return sum / norm;
}

static float cloudDensity(float2 uv) {
    float2 q = uv * 1.45 + float2(0.8, -1.2);
    float2 warp = float2(
        fbmSmooth(q * 0.55 + float2(2.3, -1.7)),
        fbmSmooth(q * 0.55 + float2(-4.1, 3.5))
    );
    float base = fbmSmooth(q + 1.40 * (warp - 0.5));
    float detail = fbmSmooth(q * 2.65 + 0.90 * (warp - 0.5) + float2(7.4, -5.1));
    float raw = mix(base, detail, 0.42);
    return smoothstep(0.50, 0.69, raw);
}

static float screenDither(float2 coord) {
    return fract(52.9829189 * fract(dot(coord, float2(0.06711056, 0.00583715))));
}

fragment float4 quick3d_skybox_fragment(
    SkyboxVertexOut in [[stage_in]],
    constant FrameUniforms& uniforms [[buffer(3)]],
    constant SkyboxParams& skyParams [[buffer(4)]],
    texturecube<float> skyboxCubemap [[texture(0)]],
    sampler skyboxSampler [[sampler(0)]])
{
    float3 dir = normalize(in.dir);
    if (skyParams.params.x > 0.5) {
        return skyboxCubemap.sample(skyboxSampler, dir);
    }

    float lLenSq = dot(uniforms.lightPos.xyz, uniforms.lightPos.xyz);
    float3 sunDir = (lLenSq > 1e-6)
        ? (uniforms.lightPos.xyz * rsqrt(lLenSq))
        : normalize(float3(0.4, 0.8, 0.3));

    float elev = clamp(dir.y, -1.0, 1.0);
    float up = max(elev, 0.0);

    // Linear-space coastal daytime palette (matches shaders/skybox.frag; target is BGRA8Unorm_sRGB).
    float3 zenithColor  = float3(0.015, 0.120, 0.520);
    float3 midSkyColor  = float3(0.095, 0.365, 0.830);
    float3 horizonColor = float3(0.450, 0.735, 0.945);
    float3 seaHazeColor = float3(0.220, 0.440, 0.630);
    float3 deepSeaColor = float3(0.025, 0.095, 0.190);

    float3 sky = mix(horizonColor, midSkyColor, (up > 0.0) ? pow(up, 0.38) : 0.0);
    sky = mix(sky, zenithColor, smoothstep(0.14, 0.90, up));
    if (elev < 0.0) {
        float down = clamp(-elev, 0.0, 1.0);
        float3 below = mix(horizonColor, seaHazeColor, smoothstep(0.0, 0.14, down));
        below = mix(below, deepSeaColor, smoothstep(0.08, 0.65, down));
        sky = below;
    }

    float sunDot = max(dot(dir, sunDir), 0.0);
    float aboveHorizonFade = smoothstep(-0.08, 0.12, elev);
    float oneMinusElev = max(1.0 - abs(elev), 0.0);
    float oneMinusElev2 = oneMinusElev * oneMinusElev;
    float horizonWarmth = (oneMinusElev2 * oneMinusElev2 * oneMinusElev) * (sunDot * sunDot * sunDot);
    sky += float3(0.30, 0.20, 0.09) * horizonWarmth;

    float mieHalo = (sunDot > 0.0) ? (pow(sunDot, 10.0) * 0.18 + pow(sunDot, 96.0) * 0.50) : 0.0;
    float sunDisc = smoothstep(0.9988, 0.99965, sunDot) * 2.4;
    sky += float3(1.0, 0.92, 0.76) * (mieHalo + sunDisc) * aboveHorizonFade * skyParams.params.y;

    if (elev > 0.005) {
        float2 cloudUv = dir.xz / (elev + 0.18);
        float density = cloudDensity(cloudUv);
        float horizonFade = smoothstep(0.005, 0.17, elev);
        float cloudAlpha = density * horizonFade * 0.92;
        if (cloudAlpha > 0.001) {
            float2 sunStep = sunDir.xz / max(abs(sunDir.y) + 0.25, 0.25);
            float densityTowardSun = cloudDensity(cloudUv + sunStep * 0.12);
            float shadowFactor = clamp(0.55 + 1.65 * (density - densityTowardSun), 0.0, 1.0);
            float sunDot2 = sunDot * sunDot;
            float forwardScatter = (sunDot2 * sunDot2 * sunDot) * 0.28;

            float3 cloudShadow = mix(float3(0.40, 0.51, 0.67), horizonColor * 0.95, 0.25);
            float3 cloudLit = float3(1.06, 1.04, 1.00) + float3(0.18, 0.13, 0.05) * forwardScatter;
            float3 cloudColor = mix(cloudShadow, cloudLit, shadowFactor);
            sky = mix(sky, cloudColor, cloudAlpha);
        }
    }

    sky = sky / (float3(1.0) + sky * 0.35);
    float dither = (screenDither(in.position.xy) - 0.5) / 255.0;
    sky = max(sky + float3(dither), float3(0.0));
    return float4(sky, 1.0);
}
"#;

/// Editor overlay pass (mirrors `shaders/overlay.vert` + `overlay.frag`).
#[cfg(target_os = "macos")]
pub const OVERLAY_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

// Interleaved vertex format matching Rust `#[repr(C)] OverlayVertex` (28 bytes).
struct OverlayVertex {
    packed_float3 position;
    packed_float4 color;
};

struct OverlayUniforms {
    float4x4 viewProj;
    float4 params; // x = relative depth bias (perspective), y = constant NDC bias (ortho)
};

struct OverlayVertexOut {
    float4 position [[position]];
    float4 color;
};

vertex OverlayVertexOut quick3d_overlay_vertex(
    device const OverlayVertex* vertices [[buffer(0)]],
    constant OverlayUniforms& uniforms [[buffer(2)]],
    uint vid [[vertex_id]])
{
    OverlayVertexOut out;
    float4 pos = uniforms.viewProj * float4(float3(vertices[vid].position), 1.0);
    // Pull depth-tested selection wireframes slightly toward the camera so coplanar
    // edges never z-fight against the resolved depth buffer (GH #52).
    float bias = uniforms.params.x * max(pos.w - pos.z, 0.0) + uniforms.params.y * pos.w;
    pos.z = max(0.0, pos.z - bias);
    out.position = pos;
    out.color = float4(vertices[vid].color);
    return out;
}

fragment float4 quick3d_overlay_fragment(OverlayVertexOut in [[stage_in]])
{
    return in.color;
}
"#;

/// Weighted-blended Order-Independent Transparency accumulation and resolve pass
/// (mirrors `shaders/vulkan_oit.frag`, B-097 / B-153).
#[cfg(target_os = "macos")]
pub const OIT_RESOLVE_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct OitOut {
    float4 accum [[color(0)]];
    float reveal [[color(1)]];
};

struct OitVertexOut {
    float4 position [[position]];
    float2 uv;
};

struct OitVertexIn {
    packed_float3 position;
    packed_float3 normal;
    packed_float2 texcoord;
    packed_float4 tangent;
};

struct OitLightUniforms {
    float4 position;
    float4 color;
    float4 direction;
    float4 spot;
};

struct OitDirectionalLightUniforms {
    float4 direction;
    float4 color;
};

struct OitDirectionalLightBlock {
    float4 dirLightParams;
    OitDirectionalLightUniforms dirLights[4];
};

struct OitFrameUniforms {
    float4x4 projection;
    float4x4 view;
    float4x4 lightSpaceMatrix;
    float4 lightPos;
    float4 cameraPos;
    float4x4 cameraSpaceMatrix;
    float4 reflectionParams;
    float4 viewport;
    float4x4 invViewProj;
    float4 lightParams;
    float4 probePosition;
    float4 probeBoxMin;
    float4 probeBoxMax;
};

struct OitDrawBlock {
    float4x4 model;
    float4x4 normalCols;
    float4 diffuse;
};

struct OitMaterialUniforms {
    float4 pbrParams;
    float4 uvTransform;
    float4 mapFlags;
    float4 parallaxParams;
    float4 emissiveParams;
    float4 aoParams;
    float4 clearcoatParams;
    float4 sheenParams;
    float4 transmissionParams;
};

struct OitGeoOut {
    float4 position [[position]];
    float3 worldNormal;
    float3 worldPos;
    float4 worldTangent;
    float viewDepth;
    float2 uv;
};

constant float OIT_PI = 3.14159265359;

static float oitDistributionGGX(float3 N, float3 H, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float NdotH = max(dot(N, H), 0.0);
    float denom = (NdotH * NdotH * (a2 - 1.0) + 1.0);
    return a2 / max(OIT_PI * denom * denom, 1e-6);
}

static float oitGeometrySchlickGGX(float NdotV, float roughness) {
    float r = roughness + 1.0;
    float k = (r * r) / 8.0;
    return NdotV / max(NdotV * (1.0 - k) + k, 1e-6);
}

static float oitGeometrySmith(float3 N, float3 V, float3 L, float roughness) {
    return oitGeometrySchlickGGX(max(dot(N, V), 0.0), roughness)
         * oitGeometrySchlickGGX(max(dot(N, L), 0.0), roughness);
}

static float3 oitFresnelSchlick(float cosTheta, float3 F0) {
    return F0 + (1.0 - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

static float oitWeight(float viewDepth, float alpha) {
    float z = max(abs(viewDepth), 0.0);
    float z2 = z / 5.0;
    float z6 = z / 200.0;
    float denom = 1e-5 + z2 * z2 + z6 * z6 * z6 * z6 * z6 * z6;
    float w = clamp(10.0 / denom, 1e-2, 3e3);
    return clamp(alpha, 0.0, 1.0) * w;
}

vertex OitGeoOut quick3d_oit_vertex(
    device const OitVertexIn* vertices [[buffer(0)]],
    device const float4x4* instance_models [[buffer(1)]],
    constant OitFrameUniforms& uniforms [[buffer(3)]],
    constant OitDrawBlock& draw [[buffer(4)]],
    uint vid [[vertex_id]],
    uint instance_id [[instance_id]])
{
    OitGeoOut out;
    float4x4 instModel = instance_models[instance_id];
    float4x4 worldMat = draw.model * instModel;
    float4 world = worldMat * float4(float3(vertices[vid].position), 1.0);
    float4 viewPos = uniforms.view * world;
    out.position = uniforms.cameraSpaceMatrix * uniforms.projection * viewPos;
    out.worldPos = world.xyz;
    float3x3 normalMat = float3x3(draw.normalCols[0].xyz, draw.normalCols[1].xyz, draw.normalCols[2].xyz);
    float3x3 instMat3 = float3x3(instModel[0].xyz, instModel[1].xyz, instModel[2].xyz);
    out.worldNormal = normalMat * (instMat3 * float3(vertices[vid].normal));
    float3x3 worldMat3 = float3x3(worldMat[0].xyz, worldMat[1].xyz, worldMat[2].xyz);
    float4 tan = float4(vertices[vid].tangent);
    out.worldTangent = float4(worldMat3 * tan.xyz, tan.w);
    out.viewDepth = max(abs(viewPos.z), 1e-4);
    float2 tc = float2(vertices[vid].texcoord);
    out.uv = float2(tc.x, 1.0 - tc.y);
    return out;
}

fragment OitOut quick3d_oit_fragment(
    OitGeoOut in [[stage_in]],
    constant OitFrameUniforms& uniforms [[buffer(3)]],
    constant OitDrawBlock& draw [[buffer(4)]],
    constant OitMaterialUniforms& matUbo [[buffer(5)]],
    device const OitLightUniforms* lights [[buffer(7)]],
    constant OitDirectionalLightBlock& dirBlock [[buffer(8)]],
    texture2d<float> diffuseTex [[texture(0)]],
    texture2d<float> normalTex [[texture(2)]],
    texture2d<float> roughnessTex [[texture(3)]],
    texture2d<float> metallicTex [[texture(4)]],
    texture2d<float> emissiveTex [[texture(8)]],
    texture2d<float> aoTex [[texture(9)]],
    sampler diffuseSampler [[sampler(0)]])
{
    float nLenSq = dot(in.worldNormal, in.worldNormal);
    float3 geomN = (nLenSq > 1e-12) ? (in.worldNormal * rsqrt(nLenSq)) : float3(0.0, 1.0, 0.0);
    float3 V = normalize(uniforms.cameraPos.xyz - in.worldPos);
    float3 T = float3(1.0, 0.0, 0.0);
    float3 B = float3(0.0, 1.0, 0.0);
    bool hasTangent = false;
    float tLenSq = dot(in.worldTangent.xyz, in.worldTangent.xyz);
    if (tLenSq > 1e-8) {
        T = normalize(in.worldTangent.xyz * rsqrt(tLenSq) - geomN * dot(geomN, in.worldTangent.xyz * rsqrt(tLenSq)));
        B = cross(geomN, T) * (in.worldTangent.w < 0.0 ? -1.0 : 1.0);
        hasTangent = true;
    }

    float2 uv = in.uv * matUbo.uvTransform.xy + matUbo.uvTransform.zw;
    float hasTex = max(draw.diffuse.a, matUbo.mapFlags.x);
    float4 texColor = (hasTex > 0.5) ? diffuseTex.sample(diffuseSampler, uv) : float4(1.0);
    float3 albedo = (hasTex > 0.5) ? texColor.rgb : draw.diffuse.rgb;
    if (dot(albedo, albedo) < 1e-6) {
        albedo = float3(0.75, 0.75, 0.75);
    }
    float outAlpha = clamp(((hasTex > 0.5) ? texColor.a : 1.0) * matUbo.pbrParams.z, 0.0, 1.0);
    if (outAlpha <= 1e-5) {
        discard_fragment();
    }
    if (matUbo.pbrParams.w >= 0.0 && outAlpha < matUbo.pbrParams.w) {
        discard_fragment();
    }

    float3 emissive = max(matUbo.emissiveParams.rgb, float3(0.0));
    if (matUbo.parallaxParams.w > 0.5) {
        emissive *= max(emissiveTex.sample(diffuseSampler, uv).rgb, float3(0.0));
    }
    OitOut out;
    if (matUbo.emissiveParams.w > 0.5) {
        float3 unlitColor = max(albedo + emissive, float3(0.0));
        float w = oitWeight(in.viewDepth, outAlpha);
        out.accum = float4(unlitColor * outAlpha * w, outAlpha * w);
        out.reveal = outAlpha;
        return out;
    }

    float ao = 1.0;
    if (matUbo.aoParams.x > 0.5) {
        ao = mix(1.0, clamp(aoTex.sample(diffuseSampler, uv).r, 0.0, 1.0), clamp(matUbo.aoParams.y, 0.0, 1.0));
    }
    float3 N = geomN;
    if (hasTangent && matUbo.mapFlags.y > 0.5) {
        float3 mapN = normalTex.sample(diffuseSampler, uv).xyz * 2.0 - 1.0;
        N = normalize(T * mapN.x + B * mapN.y + geomN * mapN.z);
    }
    float roughness = clamp(matUbo.pbrParams.y, 0.04, 1.0);
    if (matUbo.mapFlags.z > 0.5) {
        roughness = clamp(roughness * roughnessTex.sample(diffuseSampler, uv).g, 0.04, 1.0);
    }
    float metallic = clamp(matUbo.pbrParams.x, 0.0, 1.0);
    if (matUbo.mapFlags.w > 0.5) {
        metallic = clamp(metallic * metallicTex.sample(diffuseSampler, uv).b, 0.0, 1.0);
    }

    float lLenSq = dot(uniforms.lightPos.xyz, uniforms.lightPos.xyz);
    float3 L = (lLenSq > 1e-12)
        ? (uniforms.lightPos.xyz * rsqrt(lLenSq))
        : normalize(float3(0.3, 0.8, 0.4));
    float transmission = clamp(matUbo.transmissionParams.x, 0.0, 1.0);
    float ior = clamp(matUbo.transmissionParams.y, 1.0, 3.0);
    float iorF0 = pow((ior - 1.0) / (ior + 1.0), 2.0);
    float3 F0 = mix(float3(iorF0), albedo, metallic);

    int dirCount = int(clamp(dirBlock.dirLightParams.x, 0.0, 4.0));
    float3 Lo = float3(0.0);
    for (int i = 0; i < 4; ++i) {
        if (i >= dirCount) {
            break;
        }
        float4 dlDir = dirBlock.dirLights[i].direction;
        float4 dlCol = dirBlock.dirLights[i].color;
        if (dlCol.w <= 0.0) {
            continue;
        }
        float dLenSq = dot(dlDir.xyz, dlDir.xyz);
        float3 Li = (dLenSq > 1e-12) ? (dlDir.xyz * rsqrt(dLenSq)) : L;
        float3 Hi = normalize(V + Li);
        float NDF = oitDistributionGGX(N, Hi, roughness);
        float G = oitGeometrySmith(N, V, Li, roughness);
        float3 F = oitFresnelSchlick(max(dot(Hi, V), 0.0), F0);
        float NdotL = max(dot(N, Li), 0.0);
        float3 spec = (NDF * G * F) / (4.0 * max(dot(N, V), 0.0) * NdotL + 0.0001);
        float3 kD = (float3(1.0) - F) * (1.0 - metallic) * (1.0 - transmission);
        Lo += (kD * albedo / OIT_PI + spec) * (dlCol.rgb * dlCol.w) * NdotL;
    }

    if (uniforms.lightParams.x > 0.5 && lights != nullptr) {
        int lcount = clamp(int(uniforms.lightParams.y), 0, 1024);
        for (int i = 0; i < lcount; ++i) {
            float range = lights[i].position.w;
            if (range <= 0.0) {
                continue;
            }
            float3 toLight = lights[i].position.xyz - in.worldPos;
            float dist = max(length(toLight), 1e-4);
            float3 Li = toLight / dist;
            float cutoff = clamp(1.0 - pow(dist / range, 4.0), 0.0, 1.0);
            float atten = cutoff * cutoff / max(dist * dist, 1e-4);
            float spotAtten = 1.0;
            if (lights[i].direction.w > 0.5 && lights[i].direction.w < 1.5) {
                float cosAngle = dot(-Li, lights[i].direction.xyz);
                spotAtten = smoothstep(lights[i].spot.y, lights[i].spot.x, cosAngle);
            }
            float3 Hi = normalize(V + Li);
            float NdotL = max(dot(N, Li), 0.0);
            float NDF = oitDistributionGGX(N, Hi, roughness);
            float G = oitGeometrySmith(N, V, Li, roughness);
            float3 F = oitFresnelSchlick(max(dot(Hi, V), 0.0), F0);
            float3 kD = (float3(1.0) - F) * (1.0 - metallic) * (1.0 - transmission);
            float3 spec = (NDF * G * F) / (4.0 * max(dot(N, V), 0.0) * NdotL + 0.0001);
            Lo += (kD * albedo / OIT_PI + spec) * lights[i].color.rgb * lights[i].color.w
                * atten * spotAtten * NdotL;
        }
    }

    float up = N.y * 0.5 + 0.5;
    float3 irradiance = mix(float3(0.28, 0.25, 0.21), float3(0.45, 0.62, 0.85), up);
    float3 F_ibl = oitFresnelSchlick(max(dot(N, V), 0.0), F0);
    float3 diffuseIBL = (1.0 - F_ibl) * (1.0 - metallic) * albedo * irradiance;
    float3 color = max(diffuseIBL * ao + Lo + emissive, float3(0.0));
    float w = oitWeight(in.viewDepth, outAlpha);
    out.accum = float4(color * outAlpha * w, outAlpha * w);
    out.reveal = outAlpha;
    return out;
}

vertex OitVertexOut quick3d_oit_fullscreen_vertex(uint vid [[vertex_id]]) {
    float2 pos = float2((vid == 1u) ? 3.0 : -1.0, (vid == 2u) ? 3.0 : -1.0);
    OitVertexOut out;
    out.position = float4(pos, 0.0, 1.0);
    out.uv = float2(pos.x * 0.5 + 0.5, 0.5 - pos.y * 0.5);
    return out;
}

fragment float4 quick3d_oit_resolve_fragment(
    OitVertexOut in [[stage_in]],
    texture2d<float> accumTex [[texture(0)]],
    texture2d<float> revealTex [[texture(1)]],
    sampler linearSampler [[sampler(0)]])
{
    float4 accum = accumTex.sample(linearSampler, in.uv);
    float reveal = clamp(revealTex.sample(linearSampler, in.uv).r, 0.0, 1.0);
    float denom = max(accum.a, 1e-4);
    float3 avgColor = accum.rgb / denom;
    return float4(max(avgColor, float3(0.0)), 1.0 - reveal);
}
"#;

/// HDR post-processing compute kernels + linear-to-target fullscreen blit
/// (mirrors `shaders/bloom_*.comp`, `ssao.comp`, `post_composite.comp`,
/// `post_dof.comp`, `post_motion_blur.comp`, `post_lut.comp`, and `fxaa.comp`).
#[cfg(target_os = "macos")]
pub const POST_EFFECTS_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct BloomParams {
    float4 params; // x = threshold, y = knee, z = applyThreshold, w = blurDirX (0=vert, 1=horiz)
    float4 weights0;
    float4 weights1;
};

struct SsaoUniforms {
    float4x4 proj;
    float4x4 invProj;
    float4 params; // x = radius, y = bias, z = intensity, w = power
    float4 hemiKernel[16];
};

struct FogUniforms {
    float4x4 invViewProj;
    float4 cameraPos;
    float4 sunDirAndActive;
    float4 colorAndDensity;
    float4 heightAndStart;
    float4 heightBaseAndAerial;
    float4 horizonColor;
    float4 sunColor;
};

struct PostCompositeParams {
    // x = bloomIntensity, y = activeBloomMips, z = ssaoActive, w = tonemapActive
    float4 params;
    // x = exposure, y = tonemapMode (0=None, 1=Aces, 2=Agx, 3=Reinhard), z = fogActive, w = oitActive
    float4 tonemapParams;
};

struct DofParams {
    float4 params0; // x = focusDistance, y = focusRange, z = maxBlurRadius, w = nearBlurScale
    float4 params1; // x = farBlurScale, y = nearPlane, z = farPlane, w = unused
};

struct MotionBlurUniforms {
    float4x4 invViewProj;
    float4x4 prevViewProj;
    float4 params; // x = strength, y = maxVelocityPx, z = sampleCount, w = historyValid
};

struct LutParams {
    float4 params; // x = intensity, y = lutSize, zw = unused
};

struct FxaaParams {
    float4 params; // x = edgeThreshold, y = edgeThresholdMin, z = subpixQuality, w = maxSearchSteps
};

static float3 acesTonemap(float3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

static float3 agxTonemap(float3 color) {
    const float3x3 agxInset = float3x3(
        float3(0.84247906, 0.04232824, 0.04237565),
        float3(0.07843360, 0.87846864, 0.07843360),
        float3(0.07922375, 0.07916613, 0.87914297)
    );
    const float3x3 agxOutset = float3x3(
        float3( 1.19687900, -0.05289685, -0.05297163),
        float3(-0.09802088,  1.15190313, -0.09804345),
        float3(-0.09902974, -0.09896118,  1.15107368)
    );
    color = agxInset * max(color, float3(0.0));
    color = clamp(color, 1e-10, 1e10);
    color = clamp((log2(color) - (-12.47393)) / (4.026069 - (-12.47393)), 0.0, 1.0);
    float3 x2 = color * color;
    float3 x4 = x2 * x2;
    color =
         15.5     * x4 * x2
        - 40.14   * x4 * color
        + 31.96   * x4
        -  6.868  * x2 * color
        +  0.4298 * x2
        +  0.1191 * color
        -  0.00232;
    color = agxOutset * max(color, float3(0.0));
    return clamp(pow(max(color, float3(0.0)), float3(2.2)), 0.0, 1.0);
}

static float3 reinhardTonemap(float3 x) {
    x = max(x, float3(0.0));
    return x / (float3(1.0) + x);
}

static float3 applyExponentialFogMetal(float3 sceneColor, float2 uv, float depth, constant FogUniforms& fogUbo) {
    // Metal NDC has +Y up while texture uv=(0,0) is top-left.
    float4 ndc = float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    float4 worldH = fogUbo.invViewProj * ndc;
    float invW = 1.0 / max(abs(worldH.w), 1e-6);
    float3 worldPos = worldH.xyz * invW;
    float3 toPixel = worldPos - fogUbo.cameraPos.xyz;
    float dist = length(toPixel);
    float3 viewDir = toPixel / max(dist, 1e-6);

    float density = max(fogUbo.colorAndDensity.w, 0.0);
    float startDistance = max(fogUbo.heightAndStart.x, 0.0);
    float maxOpacity = clamp(fogUbo.heightAndStart.y, 0.0, 1.0);
    float heightDensity = max(fogUbo.heightAndStart.z, 0.0);
    float heightFalloff = max(fogUbo.heightAndStart.w, 0.0);
    float heightBase = fogUbo.heightBaseAndAerial.x;
    float aerial = clamp(fogUbo.heightBaseAndAerial.y, 0.0, 1.0);
    float sunIntensity = max(fogUbo.heightBaseAndAerial.z, 0.0);
    float sunExponent = max(fogUbo.heightBaseAndAerial.w, 1.0);

    bool isSky = depth >= 0.99999;
    float fogAmount = 0.0;
    float horizonMix = pow(clamp(1.0 - abs(viewDir.y), 0.0, 1.0), 4.0) * aerial;
    if (isSky) {
        fogAmount = clamp(horizonMix * (1.0 - clamp(viewDir.y, 0.0, 1.0)), 0.0, maxOpacity * aerial);
    } else {
        float effectiveDist = max(dist - startDistance, 0.0);
        float opticalDepth = effectiveDist * density;
        if (heightDensity > 0.0 && effectiveDist > 0.0) {
            float y0 = fogUbo.cameraPos.y - heightBase;
            float y1 = worldPos.y - heightBase;
            float dy = y1 - y0;
            float avgHeightDensity;
            if (heightFalloff > 1e-5 && abs(heightFalloff * dy) > 1e-4) {
                float e0 = exp(-clamp(heightFalloff * y0, -20.0, 20.0));
                float e1 = exp(-clamp(heightFalloff * y1, -20.0, 20.0));
                avgHeightDensity = (e0 - e1) / (heightFalloff * dy);
            } else {
                avgHeightDensity = exp(-clamp(heightFalloff * 0.5 * (y0 + y1), -20.0, 20.0));
            }
            opticalDepth += heightDensity * effectiveDist * max(avgHeightDensity, 0.0);
        }
        fogAmount = clamp(1.0 - exp(-max(opticalDepth, 0.0)), 0.0, maxOpacity);
    }

    float3 fogColor = mix(
        max(fogUbo.colorAndDensity.rgb, float3(0.0)),
        max(fogUbo.horizonColor.rgb, float3(0.0)),
        clamp(horizonMix, 0.0, 1.0)
    );
    if (sunIntensity > 0.0) {
        float3 sunDir = normalize(fogUbo.sunDirAndActive.xyz);
        float sunCos = max(dot(viewDir, sunDir), 0.0);
        fogColor += max(fogUbo.sunColor.rgb, float3(0.0)) * (pow(sunCos, sunExponent) * sunIntensity);
    }
    return mix(sceneColor, fogColor, fogAmount);
}

kernel void quick3d_bloom_downsample(
    texture2d<float, access::sample> srcTex [[texture(0)]],
    texture2d<float, access::write> dstTex [[texture(1)]],
    constant BloomParams& bp [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint w = dstTex.get_width();
    uint h = dstTex.get_height();
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 invDst = 1.0 / max(float2(w, h), float2(1.0));
    float2 uv = (float2(gid) + 0.5) * invDst;
    float2 off = 0.25 * invDst;
    float3 c = 0.25 * (
        srcTex.sample(s, uv + float2(-off.x, -off.y)).rgb +
        srcTex.sample(s, uv + float2( off.x, -off.y)).rgb +
        srcTex.sample(s, uv + float2(-off.x,  off.y)).rgb +
        srcTex.sample(s, uv + float2( off.x,  off.y)).rgb
    );
    c = max(c, float3(0.0));
    if (bp.params.z > 0.5) {
        float lum = dot(c, float3(0.2126, 0.7152, 0.0722));
        float threshold = max(bp.params.x, 0.0);
        float k = max(bp.params.y, 1e-4);
        float soft = clamp(lum - threshold + k, 0.0, 2.0 * k);
        soft = (soft * soft) / (4.0 * k);
        float contrib = max(soft, lum - threshold) / max(lum, 1e-4);
        c *= max(contrib, 0.0);
    }
    dstTex.write(float4(c, 1.0), gid);
}

kernel void quick3d_bloom_blur(
    texture2d<float, access::sample> srcTex [[texture(0)]],
    texture2d<float, access::write> dstTex [[texture(1)]],
    constant BloomParams& bp [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint w = dstTex.get_width();
    uint h = dstTex.get_height();
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 invSize = 1.0 / float2(max(w, 1u), max(h, 1u));
    float2 uv = (float2(gid) + 0.5) * invSize;
    float2 dir = (bp.params.w > 0.5) ? float2(invSize.x, 0.0) : float2(0.0, invSize.y);
    float3 acc = srcTex.sample(s, uv).rgb * bp.weights0.x;
    acc += (srcTex.sample(s, uv + dir * 1.0).rgb + srcTex.sample(s, uv - dir * 1.0).rgb) * bp.weights0.y;
    acc += (srcTex.sample(s, uv + dir * 2.0).rgb + srcTex.sample(s, uv - dir * 2.0).rgb) * bp.weights0.z;
    acc += (srcTex.sample(s, uv + dir * 3.0).rgb + srcTex.sample(s, uv - dir * 3.0).rgb) * bp.weights0.w;
    acc += (srcTex.sample(s, uv + dir * 4.0).rgb + srcTex.sample(s, uv - dir * 4.0).rgb) * bp.weights1.x;
    dstTex.write(float4(max(acc, float3(0.0)), 1.0), gid);
}

static float3 viewPosFromDepthMetal(float2 uv, float depth, float4x4 invProj) {
    float4 ndc = float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    float4 viewPos = invProj * ndc;
    return viewPos.xyz / max(abs(viewPos.w), 1e-6);
}

static float interleavedGradientNoiseMetal(float2 pixel) {
    return fract(52.9829189 * fract(dot(pixel, float2(0.06711056, 0.00583715))));
}

// Half-res view-space 16-sample hemisphere SSAO (exact port of shaders/ssao.comp).
kernel void quick3d_ssao_resolve(
    texture2d<float, access::sample> depthTex [[texture(0)]],
    texture2d<float, access::write> aoTex [[texture(1)]],
    constant SsaoUniforms& ubo [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint w = aoTex.get_width();
    uint h = aoTex.get_height();
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 invDst = 1.0 / max(float2(w, h), float2(1.0));
    float2 uv = (float2(gid) + 0.5) * invDst;
    float centerDepth = depthTex.sample(s, uv).r;
    if (centerDepth >= 0.9999) {
        aoTex.write(float4(1.0), gid);
        return;
    }
    float3 pos = viewPosFromDepthMetal(uv, centerDepth, ubo.invProj);
    float2 dx = float2(invDst.x, 0.0);
    float2 dy = float2(0.0, invDst.y);
    float dR = depthTex.sample(s, clamp(uv + dx, 0.0, 1.0)).r;
    float dL = depthTex.sample(s, clamp(uv - dx, 0.0, 1.0)).r;
    float dU = depthTex.sample(s, clamp(uv + dy, 0.0, 1.0)).r;
    float dD = depthTex.sample(s, clamp(uv - dy, 0.0, 1.0)).r;
    float3 pR = viewPosFromDepthMetal(clamp(uv + dx, 0.0, 1.0), dR, ubo.invProj);
    float3 pL = viewPosFromDepthMetal(clamp(uv - dx, 0.0, 1.0), dL, ubo.invProj);
    float3 pU = viewPosFromDepthMetal(clamp(uv + dy, 0.0, 1.0), dU, ubo.invProj);
    float3 pD = viewPosFromDepthMetal(clamp(uv - dy, 0.0, 1.0), dD, ubo.invProj);
    float3 dPdx = (abs(dR - centerDepth) < abs(centerDepth - dL)) ? (pR - pos) : (pos - pL);
    float3 dPdy = (abs(dU - centerDepth) < abs(centerDepth - dD)) ? (pU - pos) : (pos - pD);
    float3 normal = cross(dPdx, dPdy);
    float nLenSq = dot(normal, normal);
    if (nLenSq < 1e-12) {
        aoTex.write(float4(1.0), gid);
        return;
    }
    normal *= rsqrt(nLenSq);
    if (dot(normal, -pos) < 0.0) {
        normal = -normal;
    }
    float angle = interleavedGradientNoiseMetal(float2(gid)) * 6.28318530718;
    float3 randomVec = normalize(float3(cos(angle), sin(angle), 0.0));
    float3 tangent = normalize(randomVec - normal * dot(randomVec, normal));
    float3 bitangent = cross(normal, tangent);
    float3x3 tbn = float3x3(tangent, bitangent, normal);

    float radius = max(ubo.params.x, 0.01);
    float bias = ubo.params.y;
    float intensity = max(ubo.params.z, 0.0);
    float power = max(ubo.params.w, 0.01);
    float occlusion = 0.0;
    for (int i = 0; i < 16; ++i) {
        float3 samplePos = pos + (tbn * ubo.hemiKernel[i].xyz) * radius;
        float4 offset = ubo.proj * float4(samplePos, 1.0);
        if (offset.w <= 1e-5) {
            continue;
        }
        float2 ndc = offset.xy / offset.w;
        float2 sampleUv = float2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
        if (sampleUv.x < 0.0 || sampleUv.x > 1.0 || sampleUv.y < 0.0 || sampleUv.y > 1.0) {
            continue;
        }
        float sceneDepth = depthTex.sample(s, sampleUv).r;
        if (sceneDepth >= 0.9999) {
            continue;
        }
        float3 scenePos = viewPosFromDepthMetal(sampleUv, sceneDepth, ubo.invProj);
        float rangeCheck = smoothstep(0.0, 1.0, radius / max(abs(pos.z - scenePos.z), 1e-4));
        occlusion += (scenePos.z >= samplePos.z + bias ? 1.0 : 0.0) * rangeCheck;
    }
    float ao = pow(clamp(1.0 - (occlusion / 16.0) * intensity, 0.0, 1.0), power);
    aoTex.write(float4(ao, ao, ao, 1.0), gid);
}

kernel void quick3d_post_composite(
    texture2d<float, access::read> hdrTex [[texture(0)]],
    texture2d<float, access::sample> bloom0 [[texture(1)]],
    texture2d<float, access::sample> ssaoTex [[texture(2)]],
    texture2d<float, access::read> depthTex [[texture(3)]],
    texture2d<float, access::write> outTex [[texture(4)]],
    texture2d<float, access::sample> bloom1 [[texture(5)]],
    texture2d<float, access::sample> bloom2 [[texture(6)]],
    texture2d<float, access::sample> bloom3 [[texture(7)]],
    texture2d<float, access::sample> bloom4 [[texture(8)]],
    texture2d<float, access::read> oitAccumTex [[texture(9)]],
    texture2d<float, access::read> oitRevealTex [[texture(10)]],
    constant PostCompositeParams& pc [[buffer(0)]],
    constant FogUniforms& fogUbo [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint w = outTex.get_width();
    uint h = outTex.get_height();
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    constexpr sampler linearS(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 uv = (float2(gid) + 0.5) / float2(w, h);
    float4 src = hdrTex.read(gid);
    float3 color = max(src.rgb, float3(0.0));

    if (pc.params.z > 0.5) {
        float2 aoTexel = 1.0 / max(float2(ssaoTex.get_width(), ssaoTex.get_height()), float2(1.0));
        float ao =
            ssaoTex.sample(linearS, uv + float2(-aoTexel.x, -aoTexel.y)).r * 1.0 +
            ssaoTex.sample(linearS, uv + float2(       0.0, -aoTexel.y)).r * 2.0 +
            ssaoTex.sample(linearS, uv + float2( aoTexel.x, -aoTexel.y)).r * 1.0 +
            ssaoTex.sample(linearS, uv + float2(-aoTexel.x,        0.0)).r * 2.0 +
            ssaoTex.sample(linearS, uv).r                                  * 4.0 +
            ssaoTex.sample(linearS, uv + float2( aoTexel.x,        0.0)).r * 2.0 +
            ssaoTex.sample(linearS, uv + float2(-aoTexel.x,  aoTexel.y)).r * 1.0 +
            ssaoTex.sample(linearS, uv + float2(       0.0,  aoTexel.y)).r * 2.0 +
            ssaoTex.sample(linearS, uv + float2( aoTexel.x,  aoTexel.y)).r * 1.0;
        color *= clamp(ao / 16.0, 0.0, 1.0);
    }

    if (pc.tonemapParams.w > 0.5) {
        float reveal = clamp(oitRevealTex.read(gid).r, 0.0, 1.0);
        if (reveal < 0.9999) {
            float4 accum = oitAccumTex.read(gid);
            float3 avgColor = max(accum.rgb, float3(0.0)) / max(accum.a, 1e-5);
            color = mix(avgColor, color, reveal);
        }
    }

    int mipCount = clamp(int(pc.params.y + 0.5), 0, 5);
    if (mipCount > 0) {
        float3 bloom = float3(0.0);
        if (mipCount > 0) bloom += max(bloom0.sample(linearS, uv).rgb, float3(0.0));
        if (mipCount > 1) bloom += max(bloom1.sample(linearS, uv).rgb, float3(0.0));
        if (mipCount > 2) bloom += max(bloom2.sample(linearS, uv).rgb, float3(0.0));
        if (mipCount > 3) bloom += max(bloom3.sample(linearS, uv).rgb, float3(0.0));
        if (mipCount > 4) bloom += max(bloom4.sample(linearS, uv).rgb, float3(0.0));
        color += (bloom / float(mipCount)) * max(pc.params.x, 0.0);
    }

    if (pc.tonemapParams.z > 0.5) {
        float depth = depthTex.read(gid).r;
        color = applyExponentialFogMetal(color, uv, depth, fogUbo);
    }

    color *= max(pc.tonemapParams.x, 0.0);

    if (pc.params.w > 0.5) {
        int mode = int(pc.tonemapParams.y + 0.5);
        if (mode == 1) {
            color = acesTonemap(color);
        } else if (mode == 2) {
            color = agxTonemap(color);
        } else if (mode == 3) {
            color = reinhardTonemap(color);
        }
    }

    outTex.write(float4(max(color, float3(0.0)), src.a), gid);
}

static float linearizeDepthMetal(float ndcDepth, float nearP, float farP) {
    float z = clamp(ndcDepth, 0.0, 1.0);
    return (nearP * farP) / max(farP - z * (farP - nearP), 1e-4);
}

static float evalCocMetal(float viewDepth, constant DofParams& pc) {
    float focusDist = max(pc.params0.x, 0.01);
    float halfRange = max(pc.params0.y, 0.0) * 0.5;
    if (viewDepth < focusDist - halfRange) {
        float nearEdge = max(focusDist - halfRange, 0.01);
        float t = clamp((nearEdge - viewDepth) / nearEdge, 0.0, 1.0);
        return -clamp(t * max(pc.params0.w, 0.0), 0.0, 1.0);
    } else if (viewDepth > focusDist + halfRange) {
        float farEdge = focusDist + halfRange;
        float t = clamp((viewDepth - farEdge) / max(focusDist, 0.1), 0.0, 1.0);
        return clamp(t * max(pc.params1.x, 0.0), 0.0, 1.0);
    }
    return 0.0;
}

kernel void quick3d_dof(
    texture2d<float, access::sample> srcTex [[texture(0)]],
    texture2d<float, access::sample> depthTex [[texture(1)]],
    texture2d<float, access::write> dstTex [[texture(2)]],
    constant DofParams& pc [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint w = dstTex.get_width();
    uint h = dstTex.get_height();
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    constexpr sampler linearS(coord::normalized, filter::linear, address::clamp_to_edge);
    constexpr sampler nearestS(coord::normalized, filter::nearest, address::clamp_to_edge);
    float2 invSize = 1.0 / max(float2(w, h), float2(1.0));
    float2 uv = (float2(gid) + 0.5) * invSize;
    float4 center = srcTex.sample(nearestS, uv);
    float rawDepth = depthTex.sample(nearestS, uv).r;
    float viewDepth = linearizeDepthMetal(rawDepth, max(pc.params1.y, 1e-4), max(pc.params1.z, 1.0));
    float coc = abs(evalCocMetal(viewDepth, pc));
    float radiusPx = coc * max(pc.params0.z, 0.0);
    if (radiusPx < 0.25) {
        dstTex.write(center, gid);
        return;
    }
    const int SAMPLES = 12;
    const float GOLDEN_ANGLE = 2.39996323;
    float3 acc = center.rgb;
    float weightSum = 1.0;
    for (int i = 0; i < SAMPLES; ++i) {
        float r = sqrt((float(i) + 0.5) / float(SAMPLES)) * radiusPx;
        float theta = float(i) * GOLDEN_ANGLE;
        float2 sampleUv = clamp(uv + float2(cos(theta), sin(theta)) * r * invSize, float2(0.0), float2(1.0));
        float sDepth = linearizeDepthMetal(depthTex.sample(nearestS, sampleUv).r, max(pc.params1.y, 1e-4), max(pc.params1.z, 1.0));
        float sCoc = abs(evalCocMetal(sDepth, pc));
        float wt = mix(0.25, 1.0, max(coc, sCoc));
        acc += max(srcTex.sample(linearS, sampleUv).rgb, float3(0.0)) * wt;
        weightSum += wt;
    }
    dstTex.write(float4(acc / max(weightSum, 1e-5), center.a), gid);
}

kernel void quick3d_motion_blur(
    texture2d<float, access::sample> srcTex [[texture(0)]],
    texture2d<float, access::read> depthTex [[texture(1)]],
    texture2d<float, access::write> dstTex [[texture(2)]],
    constant MotionBlurUniforms& mb [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint w = dstTex.get_width();
    uint h = dstTex.get_height();
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    constexpr sampler linearS(coord::normalized, filter::linear, address::clamp_to_edge);
    constexpr sampler nearestS(coord::normalized, filter::nearest, address::clamp_to_edge);
    float2 fSize = max(float2(w, h), float2(1.0));
    float2 invSize = 1.0 / fSize;
    float2 uv = (float2(gid) + 0.5) * invSize;
    float4 center = srcTex.sample(nearestS, uv);
    if (mb.params.w < 0.5 || mb.params.x <= 1e-4) {
        dstTex.write(center, gid);
        return;
    }
    float depth = depthTex.read(gid).r;
    float4 ndc = float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    float4 worldH = mb.invViewProj * ndc;
    if (abs(worldH.w) <= 1e-6) {
        dstTex.write(center, gid);
        return;
    }
    float3 worldPos = worldH.xyz / worldH.w;
    float4 prevClip = mb.prevViewProj * float4(worldPos, 1.0);
    if (abs(prevClip.w) <= 1e-6) {
        dstTex.write(center, gid);
        return;
    }
    float2 prevNdc = prevClip.xy / prevClip.w;
    float2 prevUv = float2(prevNdc.x * 0.5 + 0.5, 0.5 - prevNdc.y * 0.5);
    float2 velocity = (prevUv - uv) * clamp(mb.params.x, 0.0, 2.0);
    float speedPx = length(velocity * fSize);
    if (speedPx < 0.25) {
        dstTex.write(center, gid);
        return;
    }
    float maxPx = max(mb.params.y, 1.0);
    if (speedPx > maxPx) {
        velocity *= maxPx / speedPx;
    }
    int samples = clamp(int(mb.params.z + 0.5), 1, 16);
    float3 acc = float3(0.0);
    for (int i = 0; i < 16; ++i) {
        if (i >= samples) {
            break;
        }
        float t = (samples == 1) ? 0.0 : (float(i) / float(samples - 1)) - 0.5;
        float2 sampleUv = clamp(uv + velocity * t, float2(0.0), float2(1.0));
        acc += max(srcTex.sample(linearS, sampleUv).rgb, float3(0.0));
    }
    dstTex.write(float4(acc / float(samples), center.a), gid);
}

kernel void quick3d_lut(
    texture2d<float, access::read> srcTex [[texture(0)]],
    texture3d<float, access::sample> lutTex [[texture(1)]],
    texture2d<float, access::write> dstTex [[texture(2)]],
    constant LutParams& pc [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint w = dstTex.get_width();
    uint h = dstTex.get_height();
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    float4 src = srcTex.read(gid);
    float intensity = clamp(pc.params.x, 0.0, 1.0);
    if (intensity <= 1e-4) {
        dstTex.write(src, gid);
        return;
    }
    constexpr sampler linearS(coord::normalized, filter::linear, address::clamp_to_edge);
    float lutSize = max(pc.params.y, 2.0);
    float scale = (lutSize - 1.0) / lutSize;
    float offset = 0.5 / lutSize;
    float3 uvw = clamp(src.rgb, float3(0.0), float3(1.0)) * scale + float3(offset);
    float3 graded = lutTex.sample(linearS, uvw).rgb;
    dstTex.write(float4(max(mix(src.rgb, graded, intensity), float3(0.0)), src.a), gid);
}

static float fxaaLumaMetal(float3 rgb) {
    return dot(max(rgb, float3(0.0)), float3(0.2126, 0.7152, 0.0722));
}

kernel void quick3d_fxaa(
    texture2d<float, access::sample> srcTex [[texture(0)]],
    texture2d<float, access::write> dstTex [[texture(1)]],
    constant FxaaParams& pc [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint w = dstTex.get_width();
    uint h = dstTex.get_height();
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    constexpr sampler linearS(coord::normalized, filter::linear, address::clamp_to_edge);
    constexpr sampler nearestS(coord::normalized, filter::nearest, address::clamp_to_edge);
    float2 invSize = 1.0 / max(float2(w, h), float2(1.0));
    float2 uv = (float2(gid) + 0.5) * invSize;
    float edgeThreshold = max(pc.params.x, 0.01);
    float edgeThresholdMin = max(pc.params.y, 0.0);
    float subpixQuality = clamp(pc.params.z, 0.0, 1.0);
    int maxSteps = clamp(int(pc.params.w + 0.5), 1, 16);

    float4 center = srcTex.sample(nearestS, uv);
    float lumaM = fxaaLumaMetal(center.rgb);
    float lumaN = fxaaLumaMetal(srcTex.sample(linearS, uv + float2(0.0, -invSize.y)).rgb);
    float lumaS = fxaaLumaMetal(srcTex.sample(linearS, uv + float2(0.0,  invSize.y)).rgb);
    float lumaW = fxaaLumaMetal(srcTex.sample(linearS, uv + float2(-invSize.x, 0.0)).rgb);
    float lumaE = fxaaLumaMetal(srcTex.sample(linearS, uv + float2( invSize.x, 0.0)).rgb);
    float lumaMin = min(lumaM, min(min(lumaN, lumaS), min(lumaW, lumaE)));
    float lumaMax = max(lumaM, max(max(lumaN, lumaS), max(lumaW, lumaE)));
    float lumaRange = lumaMax - lumaMin;
    if (lumaRange < max(edgeThresholdMin, lumaMax * edgeThreshold)) {
        dstTex.write(center, gid);
        return;
    }
    float lumaNW = fxaaLumaMetal(srcTex.sample(linearS, uv + float2(-invSize.x, -invSize.y)).rgb);
    float lumaNE = fxaaLumaMetal(srcTex.sample(linearS, uv + float2( invSize.x, -invSize.y)).rgb);
    float lumaSW = fxaaLumaMetal(srcTex.sample(linearS, uv + float2(-invSize.x,  invSize.y)).rgb);
    float lumaSE = fxaaLumaMetal(srcTex.sample(linearS, uv + float2( invSize.x,  invSize.y)).rgb);
    float lumaNS = lumaN + lumaS;
    float lumaWE = lumaW + lumaE;
    float lumaNWSW = lumaNW + lumaSW;
    float lumaNENE = lumaNE + lumaSE;
    float lumaNWNE = lumaNW + lumaNE;
    float lumaSWSE = lumaSW + lumaSE;
    float edgeHorz = abs(-2.0 * lumaW + lumaNWSW) + abs(-2.0 * lumaM + lumaNS) * 2.0 + abs(-2.0 * lumaE + lumaNENE);
    float edgeVert = abs(-2.0 * lumaN + lumaNWNE) + abs(-2.0 * lumaM + lumaWE) * 2.0 + abs(-2.0 * lumaS + lumaSWSE);
    bool isHorizontal = (edgeHorz >= edgeVert);
    float luma1 = isHorizontal ? lumaN : lumaW;
    float luma2 = isHorizontal ? lumaS : lumaE;
    float gradient1 = luma1 - lumaM;
    float gradient2 = luma2 - lumaM;
    bool is1Steepest = abs(gradient1) >= abs(gradient2);
    float gradientScaled = 0.25 * max(abs(gradient1), abs(gradient2));
    float stepLength = isHorizontal ? invSize.y : invSize.x;
    float lumaLocalAvg = is1Steepest ? 0.5 * (luma1 + lumaM) : 0.5 * (luma2 + lumaM);
    if (is1Steepest) { stepLength = -stepLength; }
    float2 currentUv = uv + (isHorizontal ? float2(0.0, stepLength * 0.5) : float2(stepLength * 0.5, 0.0));
    float2 offset = isHorizontal ? float2(invSize.x, 0.0) : float2(0.0, invSize.y);
    float2 uv1 = currentUv - offset;
    float2 uv2 = currentUv + offset;
    float lumaEnd1 = fxaaLumaMetal(srcTex.sample(linearS, uv1).rgb) - lumaLocalAvg;
    float lumaEnd2 = fxaaLumaMetal(srcTex.sample(linearS, uv2).rgb) - lumaLocalAvg;
    bool reached1 = abs(lumaEnd1) >= gradientScaled;
    bool reached2 = abs(lumaEnd2) >= gradientScaled;
    for (int i = 0; i < 16; ++i) {
        if (i >= maxSteps || (reached1 && reached2)) { break; }
        if (!reached1) {
            uv1 -= offset;
            lumaEnd1 = fxaaLumaMetal(srcTex.sample(linearS, uv1).rgb) - lumaLocalAvg;
            reached1 = abs(lumaEnd1) >= gradientScaled;
        }
        if (!reached2) {
            uv2 += offset;
            lumaEnd2 = fxaaLumaMetal(srcTex.sample(linearS, uv2).rgb) - lumaLocalAvg;
            reached2 = abs(lumaEnd2) >= gradientScaled;
        }
    }
    float dist1 = isHorizontal ? (uv.x - uv1.x) : (uv.y - uv1.y);
    float dist2 = isHorizontal ? (uv2.x - uv.x) : (uv2.y - uv.y);
    bool isDir1 = dist1 < dist2;
    float distFinal = min(dist1, dist2);
    float edgeLength = max(dist1 + dist2, 1e-6);
    float pixelOffset = -distFinal / edgeLength + 0.5;
    bool isLumaCenterSmaller = lumaM < lumaLocalAvg;
    bool correctVariation = ((isDir1 ? lumaEnd1 : lumaEnd2) < 0.0) != isLumaCenterSmaller;
    float finalOffset = correctVariation ? pixelOffset : 0.0;
    float lumaAvg = (2.0 * (lumaNS + lumaWE) + (lumaNWSW + lumaNENE)) * (1.0 / 12.0);
    float subpixOffset1 = clamp(abs(lumaAvg - lumaM) / max(lumaRange, 1e-5), 0.0, 1.0);
    float subpixOffset2 = (-2.0 * subpixOffset1 + 3.0) * subpixOffset1 * subpixOffset1;
    finalOffset = max(finalOffset, subpixOffset2 * subpixOffset2 * subpixQuality);
    float2 finalUv = uv + (isHorizontal ? float2(0.0, finalOffset * stepLength) : float2(finalOffset * stepLength, 0.0));
    dstTex.write(float4(max(srcTex.sample(linearS, finalUv).rgb, float3(0.0)), center.a), gid);
}

struct BlitOut {
    float4 position [[position]];
    float2 uv;
};

vertex BlitOut quick3d_blit_vertex(uint vid [[vertex_id]]) {
    float2 pos = float2((vid == 1u) ? 3.0 : -1.0, (vid == 2u) ? 3.0 : -1.0);
    BlitOut out;
    out.position = float4(pos, 0.0, 1.0);
    out.uv = float2(pos.x * 0.5 + 0.5, 0.5 - pos.y * 0.5);
    return out;
}

fragment float4 quick3d_blit_fragment(
    BlitOut in [[stage_in]],
    texture2d<float> srcTex [[texture(0)]])
{
    constexpr sampler s(coord::normalized, filter::nearest, address::clamp_to_edge);
    return srcTex.sample(s, in.uv);
}

struct ParticleGpu {
    float4 posAge;
    float4 velLife;
    float4 color;
    float4 params; // x = size, y = rotation, z = emitter id, w = alive
};

struct ParticleViewUniforms {
    float4x4 viewProj;
    float4 camRight;
    float4 camUp;
};

struct ParticleOut {
    float4 position [[position]];
    float2 uv;
    float4 color;
};

vertex ParticleOut quick3d_particle_vertex(
    device const ParticleGpu* particles [[buffer(0)]],
    constant ParticleViewUniforms& ubo [[buffer(1)]],
    uint vid [[vertex_id]],
    uint iid [[instance_id]])
{
    const float2 corners[6] = {
        float2(-0.5, -0.5), float2( 0.5, -0.5), float2( 0.5,  0.5),
        float2(-0.5, -0.5), float2( 0.5,  0.5), float2(-0.5,  0.5)
    };
    ParticleGpu p = particles[iid];
    ParticleOut out;
    if (p.params.w <= 0.5) {
        out.position = float4(2.0, 2.0, 2.0, 1.0);
        out.uv = float2(0.0);
        out.color = float4(0.0);
        return out;
    }
    float2 c = corners[vid];
    float size = max(p.params.x, 0.001);
    float3 world = p.posAge.xyz + ubo.camRight.xyz * (c.x * size) + ubo.camUp.xyz * (c.y * size);
    out.position = ubo.viewProj * float4(world, 1.0);
    out.uv = c + float2(0.5);
    out.color = p.color;
    return out;
}

fragment float4 quick3d_particle_fragment(ParticleOut in [[stage_in]]) {
    float2 d = in.uv * 2.0 - 1.0;
    float r2 = dot(d, d);
    if (r2 > 1.0) {
        discard_fragment();
    }
    float falloff = (1.0 - r2);
    falloff = falloff * falloff;
    float alpha = clamp(in.color.a * falloff, 0.0, 1.0);
    if (alpha < 0.004) {
        discard_fragment();
    }
    return float4(max(in.color.rgb, float3(0.0)), alpha);
}
"#;

/// Every quick3d MSL library source, in compile order. Each entry is a
/// self-contained MSL translation unit compiled via
/// `MTLCompileOptions` + `newLibraryWithSource:options:error:`.
#[cfg(target_os = "macos")]
#[must_use]
pub fn all_msl_libraries() -> Vec<(&'static str, &'static str)> {
    vec![
        ("quick3d_lit", LIT_PIPELINE_MSL),
        ("quick3d_shadow_depth", SHADOW_DEPTH_MSL),
        ("quick3d_skybox", SKYBOX_MSL),
        ("quick3d_overlay", OVERLAY_MSL),
        ("quick3d_oit", OIT_RESOLVE_MSL),
        ("quick3d_post_effects", POST_EFFECTS_MSL),
    ]
}
