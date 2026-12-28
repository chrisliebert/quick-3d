#version 450

// Billboard / velocity-aligned ribbon vertex shader (B-152).

layout(location = 0) out vec2 fragUv;
layout(location = 1) out vec4 fragColor;

struct GpuParticle {
    vec4 posAge;
    vec4 velLife;
    vec4 color;
    vec4 params; // x = size, y = rotation, z = emitterId, w = alive
};

layout(std140, set = 0, binding = 0) uniform ParticleViewUniforms {
    mat4 viewProj;
    vec4 cameraRight; // xyz = camera right, w = ribbonStretch
    vec4 cameraUp;    // xyz = camera up, w = reserved
    vec4 cameraPos;
} viewUbo;

layout(std430, set = 0, binding = 1) readonly buffer ParticleBuffer {
    GpuParticle particles[];
} particleBuf;

layout(std430, set = 0, binding = 2) readonly buffer AliveIndexBuffer {
    uint indices[];
} aliveBuf;

const vec2 QUAD_OFFSETS[6] = vec2[](
    vec2(-0.5, -0.5),
    vec2( 0.5, -0.5),
    vec2( 0.5,  0.5),
    vec2(-0.5, -0.5),
    vec2( 0.5,  0.5),
    vec2(-0.5,  0.5)
);

void main() {
    uint inst = gl_InstanceIndex;
    if (inst >= uint(aliveBuf.indices.length())) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        fragUv = vec2(0.0);
        fragColor = vec4(0.0);
        return;
    }
    uint pIdx = aliveBuf.indices[inst];
    if (pIdx >= uint(particleBuf.particles.length())) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        fragUv = vec2(0.0);
        fragColor = vec4(0.0);
        return;
    }
    GpuParticle p = particleBuf.particles[pIdx];
    if (p.params.w < 0.5) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        fragUv = vec2(0.0);
        fragColor = vec4(0.0);
        return;
    }
    vec2 corner = QUAD_OFFSETS[gl_VertexIndex % 6];
    float size = max(p.params.x, 0.001);

    vec3 right = normalize(viewUbo.cameraRight.xyz);
    vec3 up = normalize(viewUbo.cameraUp.xyz);
    float velLen = length(p.velLife.xyz);
    if (viewUbo.cameraRight.w > 0.5 && velLen > 1e-3) {
        vec3 velDir = p.velLife.xyz / velLen;
        vec3 toCam = normalize(viewUbo.cameraPos.xyz - p.posAge.xyz);
        vec3 side = cross(toCam, velDir);
        if (dot(side, side) > 1e-6) {
            right = normalize(side);
            up = velDir * clamp(velLen * 0.25, 1.0, 4.0);
        }
    } else {
        float c = cos(p.params.y);
        float s = sin(p.params.y);
        vec2 rot = vec2(corner.x * c - corner.y * s, corner.x * s + corner.y * c);
        corner = rot;
    }

    vec3 worldPos = p.posAge.xyz + (right * corner.x + up * corner.y) * size;
    gl_Position = viewUbo.viewProj * vec4(worldPos, 1.0);
    fragUv = QUAD_OFFSETS[gl_VertexIndex % 6] + vec2(0.5);
    fragColor = p.color;
}
