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
    float nLenSq = dot(in.worldNormal, in.worldNormal);
    half3 n = half3((nLenSq > 1e-12) ? (in.worldNormal * rsqrt(nLenSq)) : float3(0.0, 1.0, 0.0));
    float lLenSq = dot(uniforms.lightPos.xyz, uniforms.lightPos.xyz);
    half3 l = half3((lLenSq > 1e-12) ? (uniforms.lightPos.xyz * rsqrt(lLenSq)) : normalize(float3(0.3, 0.8, 0.4)));
    half ndl = max(dot(n, l), half(0.0));
    half up = n.y * half(0.5) + half(0.5);
    half3 ambient = mix(half3(0.18h, 0.16h, 0.14h), half3(0.28h, 0.38h, 0.50h), up);
    half3 color = albedo * (ambient + half3(0.72h, 0.70h, 0.64h) * ndl);
    return half4(color, half(1.0));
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
