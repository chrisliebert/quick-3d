#version 450

layout(location = 0) in vec3 fragDir;

layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 0) uniform samplerCube skyboxCubemap;

layout(set = 0, binding = 2) uniform FrameUniforms {
    mat4 projection;
    mat4 view;
    mat4 lightSpaceMatrix;
    vec4 lightPos;
} ubo;

layout(push_constant) uniform SkyboxPushConstants {
    // x: 1.0 = sample cubemap texture, 0.0 = procedural atmospheric sky
    // y: sun intensity multiplier
    vec4 params;
} pcs;

// C-infinity smooth, lattice-free basis function in [-1, 1] (zero floor/fract cell seams).
float waveBasis(vec2 p) {
    vec2 warp = vec2(sin(p.y * 1.13 + 0.71), cos(p.x * 1.27 - 0.53));
    vec2 q = p + 0.42 * warp;
    float a = sin(q.x * 1.07 + cos(q.y * 0.93 + 0.41));
    float b = sin(q.y * 1.19 - sin(q.x * 0.89 - 1.13));
    float c = cos((q.x + q.y) * 0.77 + sin((q.x - q.y) * 0.71 + 0.29));
    return (a + b + c) * (1.0 / 3.0);
}

// Multi-octave rotated FBM without any grid lattice.
float fbmSmooth(vec2 p) {
    const mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
    float sum = 0.0;
    float amp = 0.50;
    float norm = 0.0;
    for (int i = 0; i < 6; ++i) {
        sum += amp * (0.5 + 0.5 * waveBasis(p));
        norm += amp;
        p = rot * p * 1.97 + vec2(11.3, 19.7);
        amp *= 0.50;
    }
    return sum / norm;
}

// Domain-warped organic cloud density in [0, 1].
float cloudDensity(vec2 uv) {
    vec2 q = uv * 1.45 + vec2(0.8, -1.2);
    vec2 warp = vec2(
        fbmSmooth(q * 0.55 + vec2(2.3, -1.7)),
        fbmSmooth(q * 0.55 + vec2(-4.1, 3.5))
    );
    float base = fbmSmooth(q + 1.40 * (warp - 0.5));
    float detail = fbmSmooth(q * 2.65 + 0.90 * (warp - 0.5) + vec2(7.4, -5.1));
    float raw = mix(base, detail, 0.42);
    return smoothstep(0.50, 0.69, raw);
}

float screenDither(vec2 coord) {
    return fract(52.9829189 * fract(dot(coord, vec2(0.06711056, 0.00583715))));
}

vec3 proceduralSky(vec3 dir, vec3 sunDir) {
    float elev = clamp(dir.y, -1.0, 1.0);
    float up = max(elev, 0.0);

    // Linear-space coastal daytime palette (swapchain uses B8G8R8A8_SRGB encoding).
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

    // Rayleigh/Mie solar glow aligned with directional light (avoid pow(0.0, y) driver NaNs).
    float sunDot = max(dot(dir, sunDir), 0.0);
    float aboveHorizonFade = smoothstep(-0.08, 0.12, elev);
    float oneMinusElev = max(1.0 - abs(elev), 0.0);
    float oneMinusElev2 = oneMinusElev * oneMinusElev;
    float sunDotPow3 = sunDot * sunDot * sunDot;
    float horizonWarmth = (oneMinusElev2 * oneMinusElev2 * oneMinusElev) * sunDotPow3;
    sky += vec3(0.30, 0.20, 0.09) * horizonWarmth;

    float mieHalo = (sunDot > 0.0)
        ? (pow(sunDot, 10.0) * 0.18 + pow(sunDot, 96.0) * 0.50)
        : 0.0;
    float sunDisc = smoothstep(0.9988, 0.99965, sunDot) * 2.4;
    sky += vec3(1.0, 0.92, 0.76) * (mieHalo + sunDisc) * aboveHorizonFade * pcs.params.y;

    // Perspective-projected cumulus clouds with 2-tap directional sun lighting.
    if (elev > 0.005) {
        vec2 cloudUv = dir.xz / (elev + 0.18);
        float density = cloudDensity(cloudUv);
        float horizonFade = smoothstep(0.005, 0.17, elev);
        float cloudAlpha = density * horizonFade * 0.92;

        if (cloudAlpha > 0.001) {
            vec2 sunStep = sunDir.xz / max(abs(sunDir.y) + 0.25, 0.25);
            float densityTowardSun = cloudDensity(cloudUv + sunStep * 0.12);
            float shadowFactor = clamp(0.55 + 1.65 * (density - densityTowardSun), 0.0, 1.0);
            float sunDot2 = sunDot * sunDot;
            float forwardScatter = (sunDot2 * sunDot2 * sunDot) * 0.28;

            vec3 cloudShadow = mix(vec3(0.40, 0.51, 0.67), horizonColor * 0.95, 0.25);
            vec3 cloudLit = vec3(1.06, 1.04, 1.00) + vec3(0.18, 0.13, 0.05) * forwardScatter;
            vec3 cloudColor = mix(cloudShadow, cloudLit, shadowFactor);

            sky = mix(sky, cloudColor, cloudAlpha);
        }
    }

    // Soft Reinhard tone mapping + subtle 8-bit dither.
    sky = sky / (vec3(1.0) + sky * 0.35);
    float dither = (screenDither(gl_FragCoord.xy) - 0.5) / 255.0;
    return max(sky + vec3(dither), vec3(0.0));
}

void main() {
    vec3 dir = normalize(fragDir);
    if (pcs.params.x > 0.5) {
        outColor = texture(skyboxCubemap, dir);
        return;
    }

    vec3 sunDir = normalize(ubo.lightPos.xyz);
    if (dot(sunDir, sunDir) < 1e-6) {
        sunDir = normalize(vec3(0.4, 0.8, 0.3));
    }
    outColor = vec4(proceduralSky(dir, sunDir), 1.0);
}
