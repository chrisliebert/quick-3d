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
struct Vertex8f32 {
    float3 position;
    float3 normal;
    float2 texcoord;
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
    float4x4 model;       // buffer(4)
    float4x4 normalCols;  // buffer(5)
    float4 diffuse;        // buffer(6)
};

struct VertexOut {
    float4 position [[position]];
    float3 worldNormal;
    float2 uv;
};

vertex VertexOut quick3d_lit_vertex(
    // Interleaved `Vertex8f32` vertex buffer (pos | normal | uv, stride 32),
    // indexed by the mesh's index buffer; the per-instance model matrix buffer
    // (buffer 1, bound only for instanced draws); then the shared
    // FrameUniforms (buffer 3) and the per-draw block (buffers 4-6).
    device const Vertex8f32* vertices [[buffer(0)]],
    device const float4x4* instance_models [[buffer(1)]],
    constant FrameUniforms& uniforms [[buffer(3)]],
    constant DrawBlock& draw [[buffer(4)]],
    uint vid [[vertex_id]],
    uint instance_id [[instance_id]])
{
    VertexOut out;
    // Mirrors the Vulkan path: worldMat = push-constant model * instance model.
    // Buffer 1 is only bound for instanced draws, where instance_id < instanceCount.
    float4x4 model = draw.model;
    float4 world = model * float4(vertices[vid].position, 1.0);
    if (instance_id > 0u) {
        world = instance_models[instance_id - 1u] * world;
    }
    float4 viewPos = uniforms.view * world;
    // OpenGL-style camera space -> Metal clip space: flip Y, map z [-1,1] -> [0,1]
    // (camera-space w = -z_cam > 0 for visible geometry). Same matrix as the
    // GLSL clip in shaders/vulkan.vert.
    out.position = uniforms.cameraSpaceMatrix * uniforms.projection * viewPos;
    out.worldNormal = (draw.normalCols * float4(vertices[vid].normal, 0.0)).xyz;
    out.uv = float2(vertices[vid].texcoord.x, 1.0 - vertices[vid].texcoord.y);
    return out;
}

fragment float4 quick3d_lit_fragment(
    VertexOut in [[stage_in]],
    constant FrameUniforms& uniforms [[buffer(3)]],
    constant DrawBlock& draw [[buffer(4)]])
{
    // Simple lit shading placeholder; the full PBR pass lands with B-053.
    float3 n = normalize(in.worldNormal);
    float3 l = normalize(uniforms.lightPos.xyz);
    float ndl = max(dot(n, l), 0.0);
    return float4(draw.diffuse.rgb * (0.2 + 0.8 * ndl), draw.diffuse.a);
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
