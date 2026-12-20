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

struct FrameUniforms {
    float4x4 projection;
    float4x4 view;
    float4x4 lightSpaceMatrix;
    float4 lightPos;
};

struct VertexOut {
    float4 position [[position]];
    float3 worldNormal;
    float2 uv;
};

vertex VertexOut quick3d_lit_vertex(
    device const float3* positions [[buffer(0)]],
    device const float3* normals [[buffer(1)]],
    device const float2* uvs [[buffer(2)]],
    constant FrameUniforms& uniforms [[buffer(3)]],
    uint vid [[vertex_id]])
{
    VertexOut out;
    float4 world = float4(positions[vid], 1.0);
    out.position = uniforms.projection * uniforms.view * world;
    out.worldNormal = normals[vid];
    out.uv = uvs[vid];
    return out;
}

fragment float4 quick3d_lit_fragment(
    VertexOut in [[stage_in]],
    constant FrameUniforms& uniforms [[buffer(3)]])
{
    // Simple lit shading placeholder; the full PBR pass lands with B-037.
    float3 n = normalize(in.worldNormal);
    float3 l = normalize(-uniforms.lightPos.xyz);
    float ndl = max(dot(n, l), 0.0);
    return float4(float3(0.2 + 0.8 * ndl), 1.0);
}
"#;

/// Directional shadow depth pass (mirrors `shaders/vulkan_shadow_depth.vert`).
#[cfg(target_os = "macos")]
pub const SHADOW_DEPTH_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

vertex float4 quick3d_shadow_depth_vertex(
    device const float3* positions [[buffer(0)]],
    constant float4x4& lightSpaceMatrix [[buffer(1)]],
    uint vid [[vertex_id]])
{
    return lightSpaceMatrix * float4(positions[vid], 1.0);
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
};

struct SkyboxVertexOut {
    float4 position [[position]];
    float3 dir;
};

vertex SkyboxVertexOut quick3d_skybox_vertex(
    device const float3* positions [[buffer(0)]],
    constant FrameUniforms& uniforms [[buffer(1)]],
    uint vid [[vertex_id]])
{
    SkyboxVertexOut out;
    out.dir = positions[vid];
    out.position = uniforms.projection * uniforms.view * float4(positions[vid], 1.0);
    return out;
}

fragment float4 quick3d_skybox_fragment(SkyboxVertexOut in [[stage_in]])
{
    // Procedural gradient sky placeholder; cubemap sampling lands with B-037.
    float t = clamp(in.dir.z * 0.5 + 0.5, 0.0, 1.0);
    return float4(mix(float3(0.05, 0.07, 0.12), float3(0.35, 0.55, 0.85), t), 1.0);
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
    device const float3* positions [[buffer(0)]],
    device const float4* colors [[buffer(1)]],
    constant OverlayUniforms& uniforms [[buffer(2)]],
    uint vid [[vertex_id]])
{
    OverlayVertexOut out;
    out.position = float4(positions[vid], 1.0) * uniforms.viewProj;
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
