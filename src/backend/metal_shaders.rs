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
// matrix. The Vulkan path bakes its Y-flip/Z-remap clip matrix inline in the
// vertex shader; here the same matrix is `cameraSpaceMatrix`.
//
// MSL matrices are column-major, matching `Mat4::to_cols_array_2d` CPU layout.
// Note: `Vertex8f32` uses `packed_float3` / `packed_float2` (stride 32 bytes)
// to match Rust's `#[repr(C)] Vertex8f32` ([f32; 3], [f32; 3], [f32; 2])
// 1:1. Unpacked MSL `float3` has 16-byte size/alignment (48-byte stride),
// which scrambles vertex reads into exploded geometry.
struct Vertex8f32 {
    packed_float3 position;
    packed_float3 normal;
    packed_float2 texcoord;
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
    float4x4 model;       // offset 0
    float4x4 normalCols;  // offset 64
    float4 diffuse;       // offset 128 (rgb = diffuse, a = hasCustomTexture)
};

struct VertexOut {
    float4 position [[position]];
    float3 worldNormal;
    float2 uv;
};

vertex VertexOut quick3d_lit_vertex(
    // Interleaved `Vertex8f32` vertex buffer (pos | normal | uv, stride 32),
    // indexed by the mesh's index buffer; the per-instance model matrix buffer
    // (buffer 1, bound to an identity buffer for non-instanced draws); then
    // the shared FrameUniforms (buffer 3) and the per-draw block (buffer 4).
    device const Vertex8f32* vertices [[buffer(0)]],
    device const float4x4* instance_models [[buffer(1)]],
    constant FrameUniforms& uniforms [[buffer(3)]],
    constant DrawBlock& draw [[buffer(4)]],
    uint vid [[vertex_id]],
    uint instance_id [[instance_id]])
{
    VertexOut out;
    // Mirrors the Vulkan path: worldMat = push-constant model * instance model.
    float4x4 instModel = instance_models[instance_id];
    float4x4 worldMat = draw.model * instModel;
    float3 pos = float3(vertices[vid].position);
    float3 norm = float3(vertices[vid].normal);
    float2 tc = float2(vertices[vid].texcoord);
    float4 world = worldMat * float4(pos, 1.0);
    float4 viewPos = uniforms.view * world;
    // OpenGL-style clip space -> Metal clip space: Metal NDC is Y-up (no Y
    // flip needed), z [-1,1] -> [0,1].
    out.position = uniforms.cameraSpaceMatrix * uniforms.projection * viewPos;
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
    out.uv = float2(tc.x, 1.0 - tc.y);
    return out;
}

fragment half4 quick3d_lit_fragment(
    VertexOut in [[stage_in]],
    constant FrameUniforms& uniforms [[buffer(3)]],
    constant DrawBlock& draw [[buffer(4)]],
    texture2d<half> diffuseTex [[texture(0)]],
    sampler diffuseSampler [[sampler(0)]])
{
    half4 texColor = diffuseTex.sample(diffuseSampler, in.uv);
    half hasTex = half(draw.diffuse.a);
    half3 albedo = (hasTex > half(0.5)) ? texColor.rgb : half3(draw.diffuse.rgb);
    if (dot(albedo, albedo) < half(1e-5)) {
        albedo = half3(0.75h, 0.75h, 0.75h);
    }
    // normalCols[3].x encodes (1.0 - opacity), normalCols[3].y encodes (alphaCutoff + 1.0)
    // so default [0, 0, 0, 1] yields opacity=1.0 and cutout disabled.
    half opacity = clamp(half(1.0) - half(draw.normalCols[3].x), half(0.0), half(1.0));
    half baseAlpha = (hasTex > half(0.5)) ? texColor.a : half(1.0);
    half outAlpha = clamp(baseAlpha * opacity, half(0.0), half(1.0));
    if (draw.normalCols[3].y > 0.0) {
        half cutoff = half(draw.normalCols[3].y - 1.0);
        if (outAlpha < cutoff) {
            discard_fragment();
        }
    }
    float nLenSq = dot(in.worldNormal, in.worldNormal);
    half3 n = half3((nLenSq > 1e-12) ? (in.worldNormal * rsqrt(nLenSq)) : float3(0.0, 1.0, 0.0));
    float lLenSq = dot(uniforms.lightPos.xyz, uniforms.lightPos.xyz);
    half3 l = half3((lLenSq > 1e-12) ? (uniforms.lightPos.xyz * rsqrt(lLenSq)) : normalize(float3(0.3, 0.8, 0.4)));
    half ndl = max(dot(n, l), half(0.0));
    half up = n.y * half(0.5) + half(0.5);
    half3 ambient = mix(half3(0.18h, 0.16h, 0.14h), half3(0.28h, 0.38h, 0.50h), up);
    half3 color = albedo * (ambient + half3(0.72h, 0.70h, 0.64h) * ndl);
    return half4(color, outAlpha);
}
"#;

/// Directional shadow depth pass (mirrors `shaders/vulkan_shadow_depth.vert`).
#[cfg(target_os = "macos")]
pub const SHADOW_DEPTH_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

vertex float4 quick3d_shadow_depth_vertex(
    device const packed_float3* positions [[buffer(0)]],
    constant float4x4& lightSpaceMatrix [[buffer(1)]],
    uint vid [[vertex_id]])
{
    return lightSpaceMatrix * float4(float3(positions[vid]), 1.0);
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
    const float2x2 rot = float2x2(float2(0.80, 0.60), float2(-0.60, 0.80));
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

fragment half4 quick3d_skybox_fragment(
    SkyboxVertexOut in [[stage_in]],
    constant FrameUniforms& uniforms [[buffer(3)]],
    constant SkyboxParams& skyParams [[buffer(4)]],
    texturecube<half> skyboxCubemap [[texture(0)]],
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

    // Coastal daytime sky palette (BGRA8Unorm swapchain-ready).
    float3 zenithColor  = float3(0.12, 0.38, 0.78);
    float3 midSkyColor  = float3(0.28, 0.58, 0.90);
    float3 horizonColor = float3(0.66, 0.84, 0.96);
    float3 seaHazeColor = float3(0.42, 0.64, 0.82);
    float3 deepSeaColor = float3(0.14, 0.31, 0.48);

    float3 sky = mix(horizonColor, midSkyColor, (up > 0.0) ? pow(up, 0.45) : 0.0);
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
    sky += float3(0.25, 0.17, 0.08) * horizonWarmth;

    float mieHalo = (sunDot > 0.0) ? (pow(sunDot, 10.0) * 0.16 + pow(sunDot, 96.0) * 0.45) : 0.0;
    float sunDisc = smoothstep(0.9988, 0.99965, sunDot) * 2.0;
    sky += float3(1.0, 0.93, 0.78) * (mieHalo + sunDisc) * aboveHorizonFade * skyParams.params.y;

    if (elev > 0.005) {
        float2 cloudUv = dir.xz / (elev + 0.18);
        float density = cloudDensity(cloudUv);
        float horizonFade = smoothstep(0.005, 0.17, elev);
        float cloudAlpha = density * horizonFade * 0.90;
        if (cloudAlpha > 0.001) {
            float2 sunStep = sunDir.xz / max(abs(sunDir.y) + 0.25, 0.25);
            float densityTowardSun = cloudDensity(cloudUv + sunStep * 0.12);
            float shadowFactor = clamp(0.55 + 1.65 * (density - densityTowardSun), 0.0, 1.0);
            float3 cloudShadow = mix(float3(0.58, 0.68, 0.80), horizonColor * 0.95, 0.25);
            float3 cloudLit = float3(0.99, 0.98, 0.96);
            float3 cloudColor = mix(cloudShadow, cloudLit, shadowFactor);
            sky = mix(sky, cloudColor, cloudAlpha);
        }
    }

    sky = sky / (float3(1.0) + sky * 0.15);
    return half4(half3(clamp(sky, 0.0, 1.0)), half(1.0));
}
"#;

/// Editor overlay pass (mirrors `shaders/overlay.vert` + `overlay.frag`).
#[cfg(target_os = "macos")]
pub const OVERLAY_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct OverlayUniforms {
    float4x4 viewProj;
};

struct OverlayVertexOut {
    float4 position [[position]];
    float4 color;
};

vertex OverlayVertexOut quick3d_overlay_vertex(
    device const packed_float3* positions [[buffer(0)]],
    device const float4* colors [[buffer(1)]],
    constant OverlayUniforms& uniforms [[buffer(2)]],
    uint vid [[vertex_id]])
{
    OverlayVertexOut out;
    out.position = uniforms.viewProj * float4(float3(positions[vid]), 1.0);
    out.color = colors[vid];
    return out;
}

fragment float4 quick3d_overlay_fragment(OverlayVertexOut in [[stage_in]])
{
    return in.color;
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
    ]
}
