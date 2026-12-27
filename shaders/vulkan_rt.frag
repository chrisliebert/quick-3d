#version 460
#extension GL_EXT_ray_query : require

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
    vec4 reflectionParams;
    vec4 viewport;
    mat4 invViewProj;
    // x = local lights enabled, y = active light count, z = tonemap,
    // w = prefiltered skybox IBL mip count (B-090)
    vec4 lightParams;
} ubo;

layout(set = 0, binding = 3) uniform sampler2D normalTex;
layout(set = 0, binding = 4) uniform sampler2D roughnessTex;
layout(set = 0, binding = 5) uniform sampler2D metallicTex;

layout(set = 0, binding = 6) uniform MaterialUniforms {
    vec4 pbrParams;
    vec4 uvTransform;
    vec4 mapFlags;
    vec4 parallaxParams;
} matUbo;

layout(set = 1, binding = 0) uniform samplerCube skyboxCubemap;
layout(set = 1, binding = 1) uniform sampler2D sceneHistoryColor;
layout(set = 1, binding = 2) uniform sampler2D sceneHistoryDepth;

layout(set = 2, binding = 0) uniform accelerationStructureEXT topLevelAS;
layout(set = 2, binding = 1, std430) readonly buffer RtPositions {
    vec4 positions[];
};
layout(set = 2, binding = 2, std430) readonly buffer RtIndices {
    uint indices[];
};
layout(set = 2, binding = 3, std430) readonly buffer RtMeshes {
    uvec4 meshes[]; // x = firstIndex, y = indexCount, z = firstVertex, w = unused
};
layout(set = 2, binding = 4, std430) readonly buffer RtInstances {
    vec4 instanceDiffuse[];
};
layout(set = 2, binding = 5, std430) readonly buffer RtTransforms {
    mat4 instanceTransforms[];
};

layout(push_constant) uniform PushConstants {
    mat4 model;
    vec4 normalCol0;
    vec4 normalCol1;
    vec4 normalCol2;
    vec4 materialDiffuse;
} pcs;

const float PI = 3.14159265359;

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

// Diffuse irradiance from the coarsest prefiltered IBL mip (B-090).
vec3 sampleIrradiance(vec3 N, vec3 sunDir, vec3 fallback) {
    if (ubo.reflectionParams.y > 0.5 && ubo.reflectionParams.z > 0.5 && ubo.lightParams.w > 0.5) {
        vec3 e = textureLod(skyboxCubemap, N, ubo.lightParams.w).rgb;
        return max(e, vec3(0.0)) * 0.85 + fallback * 0.15;
    }
    return fallback;
}

bool traceOcclusion(vec3 origin, vec3 direction, float tMax) {
    rayQueryEXT query;
    rayQueryInitializeEXT(
        query,
        topLevelAS,
        gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsOpaqueEXT,
        0xFF,
        origin,
        0.002,
        direction,
        tMax
    );
    rayQueryProceedEXT(query);
    return rayQueryGetIntersectionTypeEXT(query, true) != gl_RayQueryCommittedIntersectionNoneEXT;
}

vec3 shadeRayHit(uint instanceId, uint primitiveId, vec3 origin, vec3 direction, float tHit, vec3 lightDir) {
    uvec4 mesh = meshes[instanceId];
    uint i0 = indices[mesh.x + primitiveId * 3u + 0u] + mesh.z;
    uint i1 = indices[mesh.x + primitiveId * 3u + 1u] + mesh.z;
    uint i2 = indices[mesh.x + primitiveId * 3u + 2u] + mesh.z;
    mat4 model = instanceTransforms[instanceId];
    vec3 p0 = (model * vec4(positions[i0].xyz, 1.0)).xyz;
    vec3 p1 = (model * vec4(positions[i1].xyz, 1.0)).xyz;
    vec3 p2 = (model * vec4(positions[i2].xyz, 1.0)).xyz;
    vec3 hitN = normalize(cross(p1 - p0, p2 - p0));
    if (dot(hitN, -direction) < 0.0) {
        hitN = -hitN;
    }
    vec3 albedo = instanceDiffuse[instanceId].rgb;
    if (dot(albedo, albedo) < 1e-6) {
        albedo = vec3(0.75);
    }
    float nDotL = max(dot(hitN, lightDir), 0.0);
    float shadow = 0.0;
    if (ubo.lightPos.w > 0.5) {
        vec3 hitPos = origin + direction * tHit;
        shadow = traceOcclusion(hitPos + hitN * 0.01, lightDir, 10000.0) ? 1.0 : 0.0;
    }
    vec3 lit = albedo * (0.18 + (1.0 - shadow) * nDotL * 0.82);
    return lit;
}

vec3 traceReflection(vec3 origin, vec3 direction, vec3 lightDir, vec3 fallback) {
    rayQueryEXT query;
    rayQueryInitializeEXT(
        query,
        topLevelAS,
        gl_RayFlagsOpaqueEXT,
        0xFF,
        origin,
        0.002,
        direction,
        10000.0
    );
    rayQueryProceedEXT(query);
    if (rayQueryGetIntersectionTypeEXT(query, true) == gl_RayQueryCommittedIntersectionNoneEXT) {
        return fallback;
    }
    uint instanceId = uint(rayQueryGetIntersectionInstanceCustomIndexEXT(query, true));
    uint primitiveId = uint(rayQueryGetIntersectionPrimitiveIndexEXT(query, true));
    float tHit = rayQueryGetIntersectionTEXT(query, true);
    return shadeRayHit(instanceId, primitiveId, origin, direction, tHit, lightDir);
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
    vec3 numerator = NDF * G * fresnelSchlick(max(dot(H, V), 0.0), F0);
    float denominator = 4.0 * max(dot(N, V), 0.0) * max(dot(N, L), 0.0) + 0.0001;
    vec3 specular = numerator / denominator;

    vec3 kD = (vec3(1.0) - fresnelSchlick(max(dot(H, V), 0.0), F0)) * (1.0 - metallic);
    float NdotL = max(dot(N, L), 0.0);
    float shadow = 0.0;
    if (ubo.lightPos.w > 0.5) {
        shadow = traceOcclusion(fragWorldPos + N * 0.01, L, 10000.0) ? 1.0 : 0.0;
    }

    vec3 sunRadiance = vec3(2.45, 2.38, 2.25);
    vec3 Lo = (1.0 - shadow) * (kD * albedo / PI + specular) * sunRadiance * NdotL;

    float up = N.y * 0.5 + 0.5;
    vec3 skyColor = vec3(0.45, 0.62, 0.85);
    vec3 groundColor = vec3(0.28, 0.25, 0.21);
    vec3 irradiance = mix(groundColor, skyColor, up);
    irradiance = sampleIrradiance(N, L, irradiance);
    vec3 R = reflect(-V, N);
    vec3 F_ibl = fresnelSchlick(max(dot(N, V), 0.0), F0);
    vec3 diffuseIBL = (1.0 - F_ibl) * (1.0 - metallic) * albedo * irradiance;

    float maxIblLod = max(ubo.lightParams.w - 1.0, 0.0);
    vec3 specIBL = vec3(0.0);
    if (ubo.reflectionParams.x > 0.5) {
        vec3 env = sampleEnvironmentLod(R, L, roughness * maxIblLod);
        vec3 reflected = traceReflection(fragWorldPos + N * 0.01, R, L, env);
        reflected = mix(irradiance, reflected, 1.0 - roughness * 0.85);
        specIBL = F_ibl * reflected * (1.0 - roughness * 0.85);
    }

    vec3 color = diffuseIBL + specIBL + Lo;
    outColor = vec4(color, outAlpha);
}
