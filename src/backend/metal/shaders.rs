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

static float shadowCalculation(
    float4 fragLightSpacePos,
    float3 normal,
    float3 lightDir,
    texture2d<float> shadowMap,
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
        float pcfDepth = shadowMap.sample(shadowSampler, uv + poissonDisk[i] * texelSize * filterRadius).r;
        shadow += (currentDepth - bias) > pcfDepth ? 1.0 : 0.0;
    }
    return shadow / 16.0;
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

static float3 localLights(
    float3 N, float3 V, float3 albedo, float roughness, float metallic,
    constant FrameUniforms& uniforms, float3 fragWorldPos,
    device const uint* lightList,
    device const LightUniforms* lights)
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
        float3 H = normalize(V + L);
        float NdotL = max(dot(N, L), 0.0);
        float NDF = distributionGGX(N, H, roughness);
        float G = geometrySmith(N, V, L, roughness);
        float3 F = fresnelSchlick(max(dot(H, V), 0.0), F0);
        float3 kD = (float3(1.0) - F) * (1.0 - metallic);
        float3 specular = (NDF * G * F) / (4.0 * max(dot(N, V), 0.0) * NdotL + 0.0001);
        acc += (kD * albedo / PI + specular) * light.color.rgb * light.color.w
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

fragment half4 quick3d_lit_fragment(
    VertexOut in [[stage_in]],
    constant FrameUniforms& uniforms [[buffer(3)]],
    constant DrawBlock& draw [[buffer(4)]],
    constant MaterialUniforms& matUbo [[buffer(5)]],
    texture2d<float> diffuseTex [[texture(0)]],
    texture2d<float> shadowMap [[texture(1)]],
    texture2d<float> normalTex [[texture(2)]],
    texture2d<float> roughnessTex [[texture(3)]],
    texture2d<float> metallicTex [[texture(4)]],
    texturecube<float> skyboxCubemap [[texture(5)]],
    texture2d<float> sceneHistoryColor [[texture(6)]],
    texture2d<float> sceneHistoryDepth [[texture(7)]],
    texture2d<float> emissiveTex [[texture(8)]],
    texture2d<float> aoTex [[texture(9)]],
    texture2d<float> clearcoatNormalTex [[texture(10)]],
    sampler diffuseSampler [[sampler(0)]],
    sampler shadowSampler [[sampler(1)]],
    sampler skyboxSampler [[sampler(2)]],
    device const uint* lightList [[buffer(6)]],
    device const LightUniforms* lights [[buffer(7)]])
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
        return half4(half3(max(unlitColor, float3(0.0))), half(outAlpha));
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

    float lLenSq = dot(uniforms.lightPos.xyz, uniforms.lightPos.xyz);
    float3 L = (lLenSq > 1e-12)
        ? (uniforms.lightPos.xyz * rsqrt(lLenSq))
        : normalize(float3(0.3, 0.8, 0.4));
    float3 V = normalize(uniforms.cameraPos.xyz - in.worldPos);
    float3 H = normalize(V + L);

    float3 F0 = mix(float3(0.04), albedo, metallic);
    float NDF = distributionGGX(N, H, roughness);
    float G = geometrySmith(N, V, L, roughness);
    float3 F = fresnelSchlick(max(dot(H, V), 0.0), F0);

    float3 numerator = NDF * G * F;
    float denominator = 4.0 * max(dot(N, V), 0.0) * max(dot(N, L), 0.0) + 0.0001;
    float3 specular = numerator / denominator;

    float3 kD = (float3(1.0) - F) * (1.0 - metallic);
    float NdotL = max(dot(N, L), 0.0);
    float shadow = (uniforms.lightPos.w > 0.5)
        ? shadowCalculation(in.lightSpacePos, N, L, shadowMap, shadowSampler)
        : 0.0;

    float3 sunRadiance = float3(2.45, 2.38, 2.25);
    float3 Lo = (1.0 - shadow) * (kD * albedo / PI + specular) * sunRadiance * NdotL;
    Lo += localLights(N, V, albedo, roughness, metallic, uniforms, in.worldPos, lightList, lights);
    float up = N.y * 0.5 + 0.5;
    float3 skyColor = float3(0.45, 0.62, 0.85);
    float3 groundColor = float3(0.28, 0.25, 0.21);
    float3 irradiance = mix(groundColor, skyColor, up);
    float3 R = reflect(-V, N);
    float3 F_ibl = fresnelSchlick(max(dot(N, V), 0.0), F0);
    float3 diffuseIBL = (1.0 - F_ibl) * (1.0 - metallic) * albedo * irradiance;
    float3 specIBL = float3(0.0);
    if (uniforms.reflectionParams.x > 0.5) {
        float3 env;
        if (uniforms.reflectionParams.y > 0.5 && uniforms.reflectionParams.z > 0.5) {
            env = skyboxCubemap.sample(skyboxSampler, R).rgb;
        } else if (uniforms.reflectionParams.y > 0.5) {
            float elev = clamp(R.y, -1.0, 1.0);
            float upR = max(elev, 0.0);
            env = mix(float3(0.450, 0.735, 0.945), float3(0.095, 0.365, 0.830), pow(upR, 0.38));
            env = mix(env, float3(0.015, 0.120, 0.520), smoothstep(0.14, 0.90, upR));
            if (elev < 0.0) {
                env = mix(float3(0.450, 0.735, 0.945), float3(0.025, 0.095, 0.190), clamp(-elev, 0.0, 1.0));
            }
        } else {
            float skyR = clamp(R.y * 0.5 + 0.5, 0.0, 1.0);
            env = mix(groundColor, float3(0.65, 0.80, 0.98), skyR);
        }
        float3 reflected = env;
        float ssrWeight = (1.0 - roughness) * (1.0 - roughness);
        if (ssrWeight > 0.02 && uniforms.reflectionParams.w > 0.5) {
            float stepLen = 0.18;
            float3 pos = in.worldPos + R * 0.08;
            float hitWeight = 0.0;
            float3 hitColor = env;
            float4x4 viewProj = uniforms.cameraSpaceMatrix * uniforms.projection * uniforms.view;
            for (int i = 0; i < 24; ++i) {
                pos += R * stepLen;
                stepLen *= 1.12;
                float4 clip = viewProj * float4(pos, 1.0);
                if (clip.w <= 1e-5) { break; }
                float3 ndc = clip.xyz / clip.w;
                float2 uv = float2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
                if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) { break; }
                float sceneDepth = sceneHistoryDepth.sample(diffuseSampler, uv).r;
                if (sceneDepth >= 0.9995 || ndc.z + 0.0015 < sceneDepth) { continue; }
                float4 world = uniforms.invViewProj * float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, sceneDepth, 1.0);
                float3 scenePos = world.xyz / max(world.w, 1e-5);
                if (length(pos - scenePos) < 0.65 + float(i) * 0.04) {
                    float2 edge = min(uv, 1.0 - uv);
                    hitWeight = smoothstep(0.0, 0.08, min(edge.x, edge.y));
                    hitColor = sceneHistoryColor.sample(diffuseSampler, uv).rgb;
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
    float3 color = (diffuseIBL + specIBL) * ao + Lo + emissive;
    float clearcoat = clamp(matUbo.clearcoatParams.x, 0.0, 1.0);
    float clearcoatRoughness = clamp(matUbo.clearcoatParams.y, 0.04, 1.0);
    float3 sheenColor = max(matUbo.sheenParams.rgb, float3(0.0));
    float transmission = clamp(matUbo.transmissionParams.x, 0.0, 1.0);
    float ior = clamp(matUbo.transmissionParams.y, 1.0, 3.0);
    if (transmission > 0.0) {
        float3 refrDir = refract(-V, N, 1.0 / ior);
        if (dot(refrDir, refrDir) < 1e-6) { refrDir = -V; }
        float3 bgSample = (uniforms.reflectionParams.y > 0.5 && uniforms.reflectionParams.z > 0.5)
            ? skyboxCubemap.sample(skyboxSampler, refrDir).rgb
            : mix(groundColor, float3(0.65, 0.80, 0.98), clamp(refrDir.y * 0.5 + 0.5, 0.0, 1.0));
        float3 transmitted = bgSample * albedo * (1.0 - F_ibl) * (1.0 - metallic) * transmission;
        color = color * (1.0 - transmission) + transmitted;
    }
    if (max(sheenColor.r, max(sheenColor.g, sheenColor.b)) > 1e-4) {
        float grazing = pow(clamp(1.0 - max(dot(N, V), 0.0), 0.0, 1.0), 3.0);
        color += sheenColor * irradiance * grazing * 0.5;
    }
    if (clearcoat > 0.0) {
        float3 Nc = (nLenSq > 1e-12) ? (in.worldNormal * rsqrt(nLenSq)) : float3(0.0, 1.0, 0.0);
        if (matUbo.clearcoatParams.z > 0.5) {
            float tLenSq = dot(in.worldTangent.xyz, in.worldTangent.xyz);
            if (tLenSq > 1e-8) {
                float3 T = normalize(in.worldTangent.xyz * rsqrt(tLenSq) - Nc * dot(Nc, in.worldTangent.xyz * rsqrt(tLenSq)));
                float3 B = cross(Nc, T) * (in.worldTangent.w < 0.0 ? -1.0 : 1.0);
                float3 ccMapN = clearcoatNormalTex.sample(diffuseSampler, uv).xyz * 2.0 - 1.0;
                Nc = normalize(T * ccMapN.x + B * ccMapN.y + Nc * ccMapN.z);
            }
        }
        float ccF = fresnelSchlick(max(dot(Nc, V), 0.0), float3(0.04)).x * clearcoat;
        float ccNdotL = max(dot(Nc, L), 0.0);
        float ccSpec = (distributionGGX(Nc, H, clearcoatRoughness) * geometrySmith(Nc, V, L, clearcoatRoughness) * fresnelSchlick(max(dot(H, V), 0.0), float3(0.04)).x)
            / (4.0 * max(dot(Nc, V), 0.0) * ccNdotL + 0.0001);
        float3 ccEnv = skyboxCubemap.sample(skyboxSampler, reflect(-V, Nc)).rgb;
        color = color * (1.0 - ccF) + float3(ccSpec) * sunRadiance * ccNdotL * clearcoat * (1.0 - shadow) + ccEnv * ccF * (1.0 - clearcoatRoughness * 0.65);
    }
    if (uniforms.lightParams.z > 0.5) {
        color = acesTonemap(color);
    }

    return half4(half3(max(color, float3(0.0))), half(outAlpha));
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
    uint vid [[vertex_id]],
    uint instance_id [[instance_id]])
{
    float4x4 instModel = instance_models[instance_id];
    float4 world = draw.model * instModel * float4(float3(vertices[vid].position), 1.0);
    return uniforms.lightSpaceMatrix * world;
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

fragment half4 quick3d_skybox_fragment(
    SkyboxVertexOut in [[stage_in]],
    constant FrameUniforms& uniforms [[buffer(3)]],
    constant SkyboxParams& skyParams [[buffer(4)]],
    texturecube<float> skyboxCubemap [[texture(0)]],
    sampler skyboxSampler [[sampler(0)]])
{
    float3 dir = normalize(in.dir);
    if (skyParams.params.x > 0.5) {
        return half4(skyboxCubemap.sample(skyboxSampler, dir));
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
    return half4(half3(sky), half(1.0));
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
    out.position = uniforms.viewProj * float4(float3(vertices[vid].position), 1.0);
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

/// HDR bloom downsample and SSAO post-processing compute kernels
/// (mirrors `shaders/bloom_downsample.comp` and `shaders/ssao.comp`, B-092 / B-153).
#[cfg(target_os = "macos")]
pub const POST_EFFECTS_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct BloomParams {
    float4 params; // x = threshold, y = intensity, z = softKnee, w = mipLevel
};

struct SsaoParams {
    float4 params; // x = radius, y = bias, z = strength, w = enabled
};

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
    float2 uv = (float2(gid) + 0.5) / float2(w, h);
    float3 c = srcTex.sample(s, uv).rgb;
    float lum = max(c.r, max(c.g, c.b));
    float threshold = max(bp.params.x, 0.0);
    float contrib = (lum > threshold && lum > 1e-5) ? (lum - threshold) / lum : 0.0;
    dstTex.write(float4(c * contrib, 1.0), gid);
}

kernel void quick3d_ssao_resolve(
    texture2d<float, access::sample> depthTex [[texture(0)]],
    texture2d<float, access::write> aoTex [[texture(1)]],
    constant SsaoParams& sp [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint w = aoTex.get_width();
    uint h = aoTex.get_height();
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    if (sp.params.w < 0.5) {
        aoTex.write(float4(1.0), gid);
        return;
    }
    constexpr sampler s(coord::normalized, filter::nearest, address::clamp_to_edge);
    float2 uv = (float2(gid) + 0.5) / float2(w, h);
    float2 texel = 1.0 / float2(max(w, 1u), max(h, 1u));
    float centerDepth = depthTex.sample(s, uv).r;
    if (centerDepth >= 0.9999) {
        aoTex.write(float4(1.0), gid);
        return;
    }
    float radiusPx = clamp(sp.params.x * 4.0, 1.0, 8.0);
    float bias = max(sp.params.y, 0.0005);
    float occ = 0.0;
    const float2 offsets[8] = {
        float2( 1,  0), float2(-1,  0), float2( 0,  1), float2( 0, -1),
        float2( 1,  1), float2(-1,  1), float2( 1, -1), float2(-1, -1)
    };
    for (int i = 0; i < 8; ++i) {
        float d = depthTex.sample(s, uv + offsets[i] * texel * radiusPx).r;
        occ += (d + bias < centerDepth) ? 1.0 : 0.0;
    }
    float ao = clamp(1.0 - (occ / 8.0) * clamp(sp.params.z, 0.0, 2.0), 0.0, 1.0);
    aoTex.write(float4(ao, ao, ao, 1.0), gid);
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
