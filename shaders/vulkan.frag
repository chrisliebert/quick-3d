#version 450

layout(location = 0) in vec2 fragTexCoord;
layout(location = 1) in vec3 fragNormal;
layout(location = 2) in vec3 fragWorldPos;
layout(location = 3) in vec4 fragPosLightSpace;
layout(location = 4) in vec4 fragTangent;

layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 0) uniform sampler2D diffuseTex;
layout(set = 0, binding = 1) uniform sampler2D shadowMap;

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
} ubo;

layout(set = 0, binding = 3) uniform sampler2D normalTex;
layout(set = 0, binding = 4) uniform sampler2D roughnessTex;
layout(set = 0, binding = 5) uniform sampler2D metallicTex;

layout(set = 0, binding = 6) uniform MaterialUniforms {
    // x = metallicFactor, y = roughnessFactor, z = opacity, w = alphaCutoff (< 0 disables cutout)
    vec4 pbrParams;
    // xy = uvScale, zw = uvOffset
    vec4 uvTransform;
    // x = hasAlbedo, y = hasNormal, z = hasRoughness, w = hasMetallic
    vec4 mapFlags;
} matUbo;

layout(set = 1, binding = 0) uniform samplerCube skyboxCubemap;
layout(set = 1, binding = 1) uniform sampler2D sceneHistoryColor;
layout(set = 1, binding = 2) uniform sampler2D sceneHistoryDepth;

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

float shadowCalculation(vec4 fragLightSpacePos, vec3 normal, vec3 lightDir) {
    vec3 projCoords = fragLightSpacePos.xyz / max(fragLightSpacePos.w, 0.0001);
    projCoords.xy = projCoords.xy * 0.5 + 0.5;

    if (projCoords.x < 0.0 || projCoords.x > 1.0 ||
        projCoords.y < 0.0 || projCoords.y > 1.0 ||
        projCoords.z < 0.0 || projCoords.z > 1.0) {
        return 0.0;
    }

    float currentDepth = projCoords.z;
    float bias = max(0.0015 * (1.0 - dot(normal, lightDir)), 0.00035);

    vec2 texelSize = 1.0 / vec2(textureSize(shadowMap, 0));
    float shadow = 0.0;
    float filterRadius = 2.0;
    for (int i = 0; i < 16; ++i) {
        float pcfDepth = texture(shadowMap, projCoords.xy + poissonDisk[i] * texelSize * filterRadius).r;
        shadow += (currentDepth - bias) > pcfDepth ? 1.0 : 0.0;
    }
    return shadow / 16.0;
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

vec3 sampleEnvironment(vec3 R, vec3 sunDir) {
    if (ubo.reflectionParams.y > 0.5 && ubo.reflectionParams.z > 0.5) {
        return texture(skyboxCubemap, R).rgb;
    }
    if (ubo.reflectionParams.y > 0.5) {
        return proceduralSky(R, sunDir);
    }
    float skyR = clamp(R.y * 0.5 + 0.5, 0.0, 1.0);
    return mix(vec3(0.28, 0.25, 0.21), vec3(0.65, 0.80, 0.98), skyR);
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

void main() {
    vec2 uv = fragTexCoord * matUbo.uvTransform.xy + matUbo.uvTransform.zw;
    vec3 matColor = pcs.materialDiffuse.rgb;
    float hasCustomTexture = max(pcs.materialDiffuse.a, matUbo.mapFlags.x);
    vec4 texColor = (hasCustomTexture > 0.5)
        ? texture(diffuseTex, uv)
        : vec4(1.0);

    vec3 albedo = (hasCustomTexture > 0.5) ? texColor.rgb : matColor;
    if (dot(albedo, albedo) < 1e-6) {
        albedo = vec3(0.75, 0.75, 0.75);
    }

    float baseAlpha = (hasCustomTexture > 0.5) ? texColor.a : 1.0;
    float outAlpha = clamp(baseAlpha * matUbo.pbrParams.z, 0.0, 1.0);
    if (matUbo.pbrParams.w >= 0.0 && outAlpha < matUbo.pbrParams.w) {
        discard;
    }

    float nLenSq = dot(fragNormal, fragNormal);
    vec3 N = (nLenSq > 1e-12) ? (fragNormal * inversesqrt(nLenSq)) : vec3(0.0, 1.0, 0.0);

    if (matUbo.mapFlags.y > 0.5) {
        float tLenSq = dot(fragTangent.xyz, fragTangent.xyz);
        if (tLenSq > 1e-8) {
            vec3 T = fragTangent.xyz * inversesqrt(tLenSq);
            T = normalize(T - N * dot(N, T));
            vec3 B = cross(N, T) * (fragTangent.w < 0.0 ? -1.0 : 1.0);
            vec3 mapN = texture(normalTex, uv).xyz * 2.0 - 1.0;
            N = normalize(T * mapN.x + B * mapN.y + N * mapN.z);
        }
    }

    float roughness = clamp(matUbo.pbrParams.y, 0.04, 1.0);
    if (matUbo.mapFlags.z > 0.5) {
        roughness = clamp(roughness * texture(roughnessTex, uv).g, 0.04, 1.0);
    }

    float metallic = clamp(matUbo.pbrParams.x, 0.0, 1.0);
    if (matUbo.mapFlags.w > 0.5) {
        metallic = clamp(metallic * texture(metallicTex, uv).b, 0.0, 1.0);
    }

    float lLenSq = dot(ubo.lightPos.xyz, ubo.lightPos.xyz);
    vec3 L = (lLenSq > 1e-12)
        ? (ubo.lightPos.xyz * inversesqrt(lLenSq))
        : normalize(vec3(0.3, 0.8, 0.4));
    vec3 V = normalize(ubo.cameraPos.xyz - fragWorldPos);
    vec3 H = normalize(V + L);

    vec3 F0 = mix(vec3(0.04), albedo, metallic);
    float NDF = distributionGGX(N, H, roughness);
    float G = geometrySmith(N, V, L, roughness);
    vec3 F = fresnelSchlick(max(dot(H, V), 0.0), F0);

    vec3 numerator = NDF * G * F;
    float denominator = 4.0 * max(dot(N, V), 0.0) * max(dot(N, L), 0.0) + 0.0001;
    vec3 specular = numerator / denominator;

    vec3 kD = (vec3(1.0) - F) * (1.0 - metallic);
    float NdotL = max(dot(N, L), 0.0);
    float shadow = (ubo.lightPos.w > 0.5) ? shadowCalculation(fragPosLightSpace, N, L) : 0.0;

    // Direct sun radiance
    vec3 sunRadiance = vec3(2.45, 2.38, 2.25);
    vec3 Lo = (1.0 - shadow) * (kD * albedo / PI + specular) * sunRadiance * NdotL;

    // Procedural sky/ground hemisphere IBL (matches daytime procedural skybox)
    float up = N.y * 0.5 + 0.5;
    vec3 skyColor = vec3(0.45, 0.62, 0.85);
    vec3 groundColor = vec3(0.28, 0.25, 0.21);
    vec3 irradiance = mix(groundColor, skyColor, up);
    vec3 R = reflect(-V, N);
    vec3 F_ibl = fresnelSchlick(max(dot(N, V), 0.0), F0);
    vec3 diffuseIBL = (1.0 - F_ibl) * (1.0 - metallic) * albedo * irradiance;

    vec3 specIBL = vec3(0.0);
    if (ubo.reflectionParams.x > 0.5) {
        vec3 env = sampleEnvironment(R, L);
        vec3 reflected = env;
        // Screen-space scene hits replace the environment on smooth surfaces.
        float ssrWeight = (1.0 - roughness) * (1.0 - roughness);
        if (ssrWeight > 0.02) {
            reflected = mix(env, traceScreenSpaceReflection(fragWorldPos, R, env), ssrWeight);
        }
        // Roughness widens the reflection toward the diffuse irradiance.
        reflected = mix(irradiance, reflected, 1.0 - roughness * 0.85);
        specIBL = F_ibl * reflected * (1.0 - roughness * 0.85);
    }

    vec3 color = diffuseIBL + specIBL + Lo;
    outColor = vec4(color, outAlpha);
}
