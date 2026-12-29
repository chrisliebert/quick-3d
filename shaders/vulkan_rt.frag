#version 460
#extension GL_EXT_ray_query : require

layout(location = 0) in vec2 fragTexCoord;
layout(location = 1) in vec3 fragNormal;
layout(location = 2) in vec3 fragWorldPos;
layout(location = 3) in vec4 fragPosLightSpace;
layout(location = 4) in vec4 fragTangent;

layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 0) uniform sampler2D diffuseTex;
layout(set = 0, binding = 1) uniform sampler2DArray shadowMap;

struct LightUniforms {
    // xyz = world position, w = range (<= 0 disables the slot)
    vec4 position;
    // rgb = color, w = intensity
    vec4 color;
    // xyz = spot direction, w = type (0 = point, 1 = spot)
    vec4 direction;
    // x = cos(inner cone), y = cos(outer cone)
    vec4 spot;
};

struct LocalShadowUniforms {
    // xyz = light position, w = far plane (light range)
    vec4 positionFar;
    // x = base cube-array layer, y = face count (6 point / 1 spot), z = near plane, w = shadows enabled
    vec4 params;
    // spot light-space matrix (spot only)
    mat4 spotMatrix;
    // cube-face view-projection matrices (GL face convention, point lights only)
    mat4 faceMatrices[6];
};

struct DirectionalLightUniforms {
    vec4 direction;
    vec4 color;
};

layout(set = 0, binding = 2) uniform FrameUniforms {
    mat4 projection;
    mat4 view;
    mat4 lightSpaceMatrix;
    vec4 lightPos;
    vec4 cameraPos;
    vec4 reflectionParams;
    vec4 viewport;
    mat4 invViewProj;
    // x = local lights enabled, y = active light count, z = tonemap (fallback only),
    // w = prefiltered skybox IBL mip count (B-090)
    vec4 lightParams;
    mat4 cascadeLightSpace[3];
    // xyz = cascade split end distances from the camera, w = cascade count
    vec4 cascadeSplits;
    // xyz = probe position, w = probe radius (0 disables probe blending)
    vec4 probePosition;
    LocalShadowUniforms localShadows[16];
    vec4 dirLightParams;
    DirectionalLightUniforms dirLights[4];
    vec4 probeBoxMin;
    vec4 probeBoxMax;
    vec4 clusterParams;
    vec4 decalParams;
} ubo;

layout(set = 0, binding = 3) uniform sampler2D normalTex;
layout(set = 0, binding = 4) uniform sampler2D roughnessTex;
layout(set = 0, binding = 5) uniform sampler2D metallicTex;
layout(set = 0, binding = 7) uniform samplerCubeArray localShadowCube;
layout(set = 0, binding = 8) uniform sampler2D heightTex;
layout(set = 0, binding = 9) uniform sampler2D emissiveTex;
layout(set = 0, binding = 10) uniform sampler2D aoTex;
layout(set = 0, binding = 11) uniform sampler2D clearcoatNormalTex;

layout(set = 0, binding = 6) uniform MaterialUniforms {
    vec4 pbrParams;
    vec4 uvTransform;
    vec4 mapFlags;
    vec4 parallaxParams;
    vec4 emissiveParams;
    vec4 aoParams;
    vec4 clearcoatParams;
    vec4 sheenParams;
    vec4 transmissionParams;
} matUbo;

layout(set = 1, binding = 0) uniform samplerCube skyboxCubemap;
layout(set = 1, binding = 1) uniform sampler2D sceneHistoryColor;
layout(set = 1, binding = 2) uniform sampler2D sceneHistoryDepth;
layout(set = 1, binding = 3) uniform samplerCube reflectionProbe;
layout(std430, set = 1, binding = 4) readonly buffer LightBuffer {
    LightUniforms lights[];
} lightBuffer;
layout(std430, set = 1, binding = 5) readonly buffer ClusterGrid {
    uvec2 cells[];
} clusterGrid;
layout(std430, set = 1, binding = 6) readonly buffer ClusterIndices {
    uint data[];
} clusterIndices;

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

float distributionCharlie(float roughness, float NdotH) {
    float r = max(roughness, 0.04);
    float invR = 1.0 / (r * r);
    float cos2h = NdotH * NdotH;
    float sin2h = max(1.0 - cos2h, 0.0078125);
    return (2.0 + invR) * pow(sin2h, invR * 0.5) / (2.0 * PI);
}

float visibilityAshikhmin(float NdotV, float NdotL) {
    return 1.0 / max(4.0 * (NdotL + NdotV - NdotL * NdotV), 1e-4);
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

// Narkowicz ACES filmic approximation (linear input, linear output in [0, 1]).
vec3 acesTonemap(vec3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

vec3 decodeOctahedralDir(vec2 oct) {
    vec2 p = oct;
    float z = 1.0 - abs(p.x) - abs(p.y);
    if (z < 0.0) {
        vec2 oldP = p;
        p.x = (1.0 - abs(oldP.y)) * (oldP.x >= 0.0 ? 1.0 : -1.0);
        p.y = (1.0 - abs(oldP.x)) * (oldP.y >= 0.0 ? 1.0 : -1.0);
    }
    vec3 v = vec3(p, z);
    float lenSq = dot(v, v);
    return (lenSq > 1e-12) ? (v * inversesqrt(lenSq)) : vec3(1.0, 0.0, 0.0);
}

vec3 evaluateAreaLight(int i, vec3 N, vec3 V, vec3 albedo, float roughness,
                       float metallic, vec3 worldPos, vec3 F0, float transmission,
                       float range, float ltype) {
    vec3 center = lightBuffer.lights[i].position.xyz;
    vec3 axis = lightBuffer.lights[i].direction.xyz;
    float aLenSq = dot(axis, axis);
    axis = (aLenSq > 1e-12) ? (axis * inversesqrt(aLenSq)) : vec3(0.0, -1.0, 0.0);
    vec3 R = reflect(-V, N);
    float alpha = max(roughness * roughness, 0.0016);
    vec3 diffusePt;
    vec3 specPt;
    float effRadius;
    float facing = 1.0;

    if (ltype < 2.5) {
        float hw = max(lightBuffer.lights[i].spot.x, 0.0);
        float hh = max(lightBuffer.lights[i].spot.y, 0.0);
        vec3 right = decodeOctahedralDir(lightBuffer.lights[i].spot.zw);
        right = right - axis * dot(right, axis);
        float rLenSq = dot(right, right);
        if (rLenSq <= 1e-12) {
            vec3 fb = (abs(axis.x) < 0.9) ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 0.0, 1.0);
            right = fb - axis * dot(fb, axis);
            rLenSq = dot(right, right);
        }
        right *= inversesqrt(max(rLenSq, 1e-12));
        vec3 up = normalize(cross(axis, right));

        vec3 d = worldPos - center;
        diffusePt = center + right * clamp(dot(d, right), -hw, hw) + up * clamp(dot(d, up), -hh, hh);
        float rDotN = dot(R, axis);
        if (abs(rDotN) > 1e-4) {
            float t = dot(center - worldPos, axis) / rDotN;
            if (t > 0.0) {
                vec3 hit = worldPos + R * t - center;
                specPt = center + right * clamp(dot(hit, right), -hw, hw) + up * clamp(dot(hit, up), -hh, hh);
            } else {
                specPt = diffusePt;
            }
        } else {
            specPt = diffusePt;
        }
        vec3 toDiff = diffusePt - worldPos;
        facing = smoothstep(0.0, 0.08, dot(axis, -toDiff / max(length(toDiff), 1e-4)));
        effRadius = sqrt(max(hw * hh, 1e-6));
    } else {
        float hl = max(lightBuffer.lights[i].spot.x, 0.0);
        float rad = max(lightBuffer.lights[i].spot.y, 0.0);
        vec3 p0 = center - axis * hl;
        vec3 seg = axis * (2.0 * hl);
        float segLenSq = dot(seg, seg);
        float tDiff = (segLenSq > 1e-12) ? clamp(dot(worldPos - p0, seg) / segLenSq, 0.0, 1.0) : 0.5;
        diffusePt = p0 + seg * tDiff;
        vec3 L0 = p0 - worldPos;
        float rDotLd = dot(R, seg);
        float tSpec = clamp((dot(R, L0) * rDotLd - dot(L0, seg)) / max(segLenSq - rDotLd * rDotLd, 1e-6), 0.0, 1.0);
        vec3 closestOnSeg = L0 + seg * tSpec;
        vec3 centerToRay = dot(closestOnSeg, R) * R - closestOnSeg;
        specPt = worldPos + closestOnSeg + centerToRay * clamp(rad / max(length(centerToRay), 1e-4), 0.0, 1.0);
        effRadius = rad + 0.25 * hl;
    }

    vec3 toDiff = diffusePt - worldPos;
    float distDiff = max(length(toDiff), 1e-4);
    vec3 Ld = toDiff / distDiff;
    float cutoff = clamp(1.0 - pow(distDiff / range, 4.0), 0.0, 1.0);
    float attenuation = cutoff * cutoff / max(distDiff * distDiff, 1e-4);
    if (attenuation <= 0.0 || facing <= 0.0) {
        return vec3(0.0);
    }

    vec3 toSpec = specPt - worldPos;
    float distSpec = max(length(toSpec), 1e-4);
    vec3 Ls = toSpec / distSpec;
    float alphaPrime = clamp(alpha + effRadius / (2.0 * distSpec), 0.0, 1.0);
    float normFactor = alpha / max(alphaPrime, 1e-4);
    normFactor *= normFactor;

    vec3 Hs = normalize(V + Ls);
    float NdotLd = max(dot(N, Ld), 0.0);
    float NdotLs = max(dot(N, Ls), 0.0);
    float NdotV = max(dot(N, V), 0.0);
    float NDF = distributionGGX(N, Hs, roughness) * normFactor;
    float G = geometrySmith(N, V, Ls, roughness);
    vec3 F = fresnelSchlick(max(dot(Hs, V), 0.0), F0);
    vec3 kD = (vec3(1.0) - F) * (1.0 - metallic) * (1.0 - transmission);
    vec3 specular = (NDF * G * F) / (4.0 * NdotV * NdotLs + 0.0001);
    float shadow = 0.0;
    if (i < 16 && ubo.localShadows[i].params.w > 0.5) {
        shadow = traceOcclusion(worldPos + N * 0.01, Ld, distDiff) ? 1.0 : 0.0;
    }
    vec3 radiance = lightBuffer.lights[i].color.rgb * lightBuffer.lights[i].color.w * attenuation * facing;
    return (1.0 - shadow) * (kD * albedo / PI * NdotLd + specular * NdotLs) * radiance;
}

vec3 localLightContribution(int i, vec3 N, vec3 V, vec3 albedo, float roughness,
                            float metallic, vec3 worldPos, vec3 F0, float transmission) {
    float range = lightBuffer.lights[i].position.w;
    if (range <= 0.0) {
        return vec3(0.0);
    }
    float ltype = lightBuffer.lights[i].direction.w;
    if (ltype > 1.5) {
        return evaluateAreaLight(i, N, V, albedo, roughness, metallic, worldPos, F0, transmission, range, ltype);
    }
    vec3 toLight = lightBuffer.lights[i].position.xyz - worldPos;
    float dist = max(length(toLight), 1e-4);
    vec3 L = toLight / dist;
    float cutoff = clamp(1.0 - pow(dist / range, 4.0), 0.0, 1.0);
    float attenuation = cutoff * cutoff / max(dist * dist, 1e-4);

    float spotAtten = 1.0;
    if (ltype > 0.5) {
        float cosAngle = dot(-L, lightBuffer.lights[i].direction.xyz);
        spotAtten = smoothstep(lightBuffer.lights[i].spot.y, lightBuffer.lights[i].spot.x, cosAngle);
    }

    vec3 H = normalize(V + L);
    float NdotL = max(dot(N, L), 0.0);
    float NDF = distributionGGX(N, H, roughness);
    float G = geometrySmith(N, V, L, roughness);
    vec3 F = fresnelSchlick(max(dot(H, V), 0.0), F0);
    vec3 kD = (vec3(1.0) - F) * (1.0 - metallic) * (1.0 - transmission);
    vec3 specular = (NDF * G * F) / (4.0 * max(dot(N, V), 0.0) * NdotL + 0.0001);
    float shadow = 0.0;
    if (i < 16 && ubo.localShadows[i].params.w > 0.5) {
        shadow = traceOcclusion(worldPos + N * 0.01, L, dist) ? 1.0 : 0.0;
    }
    return (1.0 - shadow) * (kD * albedo / PI + specular) * lightBuffer.lights[i].color.rgb
         * lightBuffer.lights[i].color.w * attenuation * spotAtten * NdotL;
}

vec3 localLights(vec3 N, vec3 V, vec3 albedo, float roughness, float metallic,
                 vec3 worldPos, vec3 F0, float transmission) {
    vec3 acc = vec3(0.0);
    if (ubo.lightParams.x < 0.5) {
        return acc;
    }
    int count = min(clamp(int(ubo.lightParams.y), 0, 1024), lightBuffer.lights.length());
    // Forward3D clustered froxel lookup (B-147), shared via set=1 bindings 5 & 6.
    if (clusterGrid.cells.length() > 0u && clusterGrid.cells[0].y != 0xFFFFFFFFu && ubo.clusterParams.z > 0.5) {
        uint tileX = uint(gl_FragCoord.x) / 16u;
        uint tileY = uint(gl_FragCoord.y) / 16u;
        uint gridX = (uint(ubo.viewport.x) + 15u) / 16u;
        uint gridY = (uint(ubo.viewport.y) + 15u) / 16u;
        float nearP = max(ubo.clusterParams.x, 1e-4);
        float viewDepth = max(-(ubo.view * vec4(worldPos, 1.0)).z, nearP);
        uint tileZ = uint(clamp(log(viewDepth / nearP) * ubo.clusterParams.w, 0.0, ubo.clusterParams.z - 1.0));
        uint froxelIdx = (tileZ * gridY + tileY) * gridX + tileX;
        if (froxelIdx < uint(clusterGrid.cells.length())) {
            uvec2 cell = clusterGrid.cells[froxelIdx];
            uint cCount = min(cell.y, 128u);
            uint maxIdx = (clusterIndices.data.length() > 1) ? (uint(clusterIndices.data.length()) - 1u) : 0u;
            for (uint t = 0u; t < cCount; ++t) {
                uint slot = cell.x + t;
                if (slot >= maxIdx) { break; }
                int i = int(clusterIndices.data[1u + slot]);
                if (i < 0 || i >= count) { continue; }
                acc += localLightContribution(i, N, V, albedo, roughness, metallic, worldPos, F0, transmission);
            }
        }
        return acc;
    }
    for (int i = 0; i < count; ++i) {
        acc += localLightContribution(i, N, V, albedo, roughness, metallic, worldPos, F0, transmission);
    }
    return acc;
}

// Ray-AABB parallax correction for local reflection probes (B-137).
vec3 parallaxCorrectDir(vec3 worldPos, vec3 R, vec3 probePos, vec3 boxMin, vec3 boxMax) {
    vec3 safeR = vec3(
        abs(R.x) > 1e-6 ? R.x : (R.x >= 0.0 ? 1e-6 : -1e-6),
        abs(R.y) > 1e-6 ? R.y : (R.y >= 0.0 ? 1e-6 : -1e-6),
        abs(R.z) > 1e-6 ? R.z : (R.z >= 0.0 ? 1e-6 : -1e-6)
    );
    vec3 firstPlane = (boxMax - worldPos) / safeR;
    vec3 secondPlane = (boxMin - worldPos) / safeR;
    vec3 furthestPlane = max(firstPlane, secondPlane);
    float dist = min(min(furthestPlane.x, furthestPlane.y), furthestPlane.z);
    if (dist <= 0.0) {
        return R;
    }
    vec3 hitPos = worldPos + R * dist;
    vec3 corrected = hitPos - probePos;
    float cLenSq = dot(corrected, corrected);
    return (cLenSq > 1e-12) ? (corrected * inversesqrt(cLenSq)) : R;
}

vec2 parallaxOcclusionMap(vec2 texCoords, vec3 viewDirTS, float heightScale) {
    float vz = abs(viewDirTS.z);
    if (heightScale <= 0.0 || vz < 1e-4) {
        return texCoords;
    }
    const float minLayers = 8.0;
    const float maxLayers = 32.0;
    float numLayers = mix(maxLayers, minLayers, clamp(vz, 0.0, 1.0));
    float layerDepth = 1.0 / numLayers;
    float currentLayerDepth = 0.0;
    vec2 p = viewDirTS.xy / max(vz, 0.1) * heightScale;
    vec2 deltaTexCoords = p / numLayers;

    vec2 currentTexCoords = texCoords;
    float currentDepthMapValue = 1.0 - textureLod(heightTex, currentTexCoords, 0.0).r;
    int hitLayer = 0;
    for (int i = 0; i < 32; ++i) {
        if (currentLayerDepth >= currentDepthMapValue || float(i) >= numLayers) {
            break;
        }
        currentTexCoords -= deltaTexCoords;
        currentDepthMapValue = 1.0 - textureLod(heightTex, currentTexCoords, 0.0).r;
        currentLayerDepth += layerDepth;
        hitLayer = i + 1;
    }
    if (hitLayer == 0) {
        return texCoords;
    }

    vec2 prevTexCoords = currentTexCoords + deltaTexCoords;
    float afterDepth = currentDepthMapValue - currentLayerDepth;
    float beforeDepth =
        (1.0 - textureLod(heightTex, prevTexCoords, 0.0).r) - (currentLayerDepth - layerDepth);
    float denom = afterDepth - beforeDepth;
    float weight = (abs(denom) > 1e-6) ? clamp(afterDepth / denom, 0.0, 1.0) : 0.0;
    return mix(currentTexCoords, prevTexCoords, weight);
}

void main() {
    float nLenSq = dot(fragNormal, fragNormal);
    vec3 geomN = (nLenSq > 1e-12) ? (fragNormal * inversesqrt(nLenSq)) : vec3(0.0, 1.0, 0.0);
    vec3 V = normalize(ubo.cameraPos.xyz - fragWorldPos);

    vec3 T = vec3(1.0, 0.0, 0.0);
    vec3 B = vec3(0.0, 1.0, 0.0);
    bool hasTangent = false;
    float tLenSq = dot(fragTangent.xyz, fragTangent.xyz);
    if (tLenSq > 1e-8) {
        T = fragTangent.xyz * inversesqrt(tLenSq);
        T = normalize(T - geomN * dot(geomN, T));
        B = cross(geomN, T) * (fragTangent.w < 0.0 ? -1.0 : 1.0);
        hasTangent = true;
    }

    vec2 uv = fragTexCoord * matUbo.uvTransform.xy + matUbo.uvTransform.zw;
    if (hasTangent && matUbo.parallaxParams.x > 0.5 && matUbo.parallaxParams.z > 0.5) {
        vec3 viewDirTS = vec3(dot(V, T), dot(V, B), dot(V, geomN));
        uv = parallaxOcclusionMap(uv, viewDirTS, matUbo.parallaxParams.y);
    }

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

    vec3 emissive = max(matUbo.emissiveParams.rgb, vec3(0.0));
    if (matUbo.parallaxParams.w > 0.5) {
        emissive *= max(texture(emissiveTex, uv).rgb, vec3(0.0));
    }

    if (matUbo.emissiveParams.w > 0.5) {
        vec3 unlitColor = albedo + emissive;
        if (ubo.lightParams.z > 0.5) {
            unlitColor = acesTonemap(unlitColor);
        }
        outColor = vec4(max(unlitColor, vec3(0.0)), outAlpha);
        return;
    }

    float ao = 1.0;
    if (matUbo.aoParams.x > 0.5) {
        ao = mix(1.0, clamp(texture(aoTex, uv).r, 0.0, 1.0), clamp(matUbo.aoParams.y, 0.0, 1.0));
    }

    vec3 N = geomN;
    if (hasTangent && matUbo.mapFlags.y > 0.5) {
        vec3 mapN = texture(normalTex, uv).xyz * 2.0 - 1.0;
        N = normalize(T * mapN.x + B * mapN.y + geomN * mapN.z);
    }

    float roughness = clamp(matUbo.pbrParams.y, 0.04, 1.0);
    if (matUbo.mapFlags.z > 0.5) {
        roughness = clamp(roughness * texture(roughnessTex, uv).g, 0.04, 1.0);
    }

    float metallic = clamp(matUbo.pbrParams.x, 0.0, 1.0);
    if (matUbo.mapFlags.w > 0.5) {
        metallic = clamp(metallic * texture(metallicTex, uv).b, 0.0, 1.0);
    }

    float clearcoat = clamp(matUbo.clearcoatParams.x, 0.0, 1.0);
    float clearcoatRoughness = clamp(matUbo.clearcoatParams.y, 0.04, 1.0);
    vec3 Nc = geomN;
    if (clearcoat > 0.0 && hasTangent && matUbo.clearcoatParams.z > 0.5) {
        vec3 ccMapN = texture(clearcoatNormalTex, uv).xyz * 2.0 - 1.0;
        Nc = normalize(T * ccMapN.x + B * ccMapN.y + geomN * ccMapN.z);
    }
    vec3 sheenColor = max(matUbo.sheenParams.rgb, vec3(0.0));
    float sheenRoughness = clamp(matUbo.sheenParams.w, 0.04, 1.0);
    bool hasSheen = max(sheenColor.r, max(sheenColor.g, sheenColor.b)) > 1e-4;
    float transmission = clamp(matUbo.transmissionParams.x, 0.0, 1.0);
    float ior = clamp(matUbo.transmissionParams.y, 1.0, 3.0);
    float iorF0 = pow((ior - 1.0) / (ior + 1.0), 2.0);

    float lLenSq = dot(ubo.lightPos.xyz, ubo.lightPos.xyz);
    vec3 L = (lLenSq > 1e-12)
        ? (ubo.lightPos.xyz * inversesqrt(lLenSq))
        : normalize(vec3(0.3, 0.8, 0.4));
    vec3 F0 = mix(vec3(iorF0), albedo, metallic);
    int dirCount = int(clamp(ubo.dirLightParams.x, 0.0, 4.0));
    int primaryIdx = int(ubo.dirLightParams.y + 0.5);
    vec3 Lo = vec3(0.0);
    vec3 clearcoatLo = vec3(0.0);
    vec3 sheenLo = vec3(0.0);
    for (int i = 0; i < 4; ++i) {
        if (i >= dirCount) {
            break;
        }
        vec4 dlDir = ubo.dirLights[i].direction;
        vec4 dlCol = ubo.dirLights[i].color;
        if (dlCol.w <= 0.0) {
            continue;
        }
        float dLenSq = dot(dlDir.xyz, dlDir.xyz);
        vec3 Li = (dLenSq > 1e-12) ? (dlDir.xyz * inversesqrt(dLenSq)) : L;
        vec3 Hi = normalize(V + Li);
        float NDF = distributionGGX(N, Hi, roughness);
        float G = geometrySmith(N, V, Li, roughness);
        vec3 F = fresnelSchlick(max(dot(Hi, V), 0.0), F0);
        vec3 numerator = NDF * G * F;
        float denominator = 4.0 * max(dot(N, V), 0.0) * max(dot(N, Li), 0.0) + 0.0001;
        vec3 specular = numerator / denominator;
        vec3 kD = (vec3(1.0) - F) * (1.0 - metallic) * (1.0 - transmission);
        float NdotL = max(dot(N, Li), 0.0);
        float shadow = 0.0;
        if (i == primaryIdx && dlDir.w > 0.5 && ubo.lightPos.w > 0.5) {
            shadow = traceOcclusion(fragWorldPos + N * 0.01, Li, 10000.0) ? 1.0 : 0.0;
        }
        vec3 radiance = dlCol.rgb * dlCol.w;
        Lo += (1.0 - shadow) * (kD * albedo / PI + specular) * radiance * NdotL;
        if (clearcoat > 0.0) {
            float ccNdotL = max(dot(Nc, Li), 0.0);
            float ccNDF = distributionGGX(Nc, Hi, clearcoatRoughness);
            float ccG = geometrySmith(Nc, V, Li, clearcoatRoughness);
            float ccF = fresnelSchlick(max(dot(Hi, V), 0.0), vec3(0.04)).x;
            float ccSpec = (ccNDF * ccG * ccF) / (4.0 * max(dot(Nc, V), 0.0) * ccNdotL + 0.0001);
            clearcoatLo += (1.0 - shadow) * vec3(ccSpec) * radiance * ccNdotL * clearcoat;
        }
        if (hasSheen) {
            float shNdotH = max(dot(N, Hi), 0.0);
            float shNdotV = max(dot(N, V), 0.0);
            float shD = distributionCharlie(sheenRoughness, shNdotH);
            float shV = visibilityAshikhmin(shNdotV, NdotL);
            sheenLo += (1.0 - shadow) * sheenColor * (shD * shV) * radiance * NdotL;
        }
    }
    Lo += localLights(N, V, albedo, roughness, metallic, fragWorldPos, F0, transmission);

    float up = N.y * 0.5 + 0.5;
    vec3 skyColor = vec3(0.45, 0.62, 0.85);
    vec3 groundColor = vec3(0.28, 0.25, 0.21);
    vec3 irradiance = mix(groundColor, skyColor, up);
    irradiance = sampleIrradiance(N, L, irradiance);
    vec3 R = reflect(-V, N);
    vec3 F_ibl = fresnelSchlick(max(dot(N, V), 0.0), F0);
    vec3 diffuseIBL = (1.0 - F_ibl) * (1.0 - metallic) * (1.0 - transmission) * albedo * irradiance;

    float maxIblLod = max(ubo.lightParams.w - 1.0, 0.0);
    vec3 specIBL = vec3(0.0);
    if (ubo.reflectionParams.x > 0.5) {
        vec3 env = sampleEnvironmentLod(R, L, roughness * maxIblLod);
        vec3 reflected = traceReflection(fragWorldPos + N * 0.01, R, L, env);
        // Baked probe radiance takes over as roughness rises.
        if (ubo.probePosition.w > 0.0) {
            float probeDist = length(fragWorldPos - ubo.probePosition.xyz);
            float inside = 1.0 - smoothstep(ubo.probePosition.w * 0.6, ubo.probePosition.w, probeDist);
            vec3 probeR = (ubo.probeBoxMin.w > 0.5)
                ? parallaxCorrectDir(fragWorldPos, R, ubo.probePosition.xyz, ubo.probeBoxMin.xyz, ubo.probeBoxMax.xyz)
                : R;
            vec3 probeColor = textureLod(reflectionProbe, probeR, roughness * 4.0).rgb;
            reflected = mix(reflected, probeColor, smoothstep(0.15, 0.75, roughness) * inside);
        }
        reflected = mix(irradiance, reflected, 1.0 - roughness * 0.85);
        specIBL = F_ibl * reflected * (1.0 - roughness * 0.85);
    }

    vec3 transmitted = vec3(0.0);
    if (transmission > 0.0) {
        float eta = 1.0 / ior;
        vec3 refractDir = refract(-V, N, eta);
        if (dot(refractDir, refractDir) < 1e-6) {
            refractDir = -V;
        }
        vec3 refrFallback = sampleEnvironmentLod(refractDir, L, roughness * maxIblLod);
        vec3 bgSample = traceReflection(fragWorldPos - N * 0.01, refractDir, L, refrFallback);
        transmitted = bgSample * albedo * (1.0 - F_ibl) * (1.0 - metallic) * transmission;
    }

    float ccF_ibl = 0.0;
    vec3 ccSpecIBL = vec3(0.0);
    if (clearcoat > 0.0) {
        ccF_ibl = fresnelSchlick(max(dot(Nc, V), 0.0), vec3(0.04)).x * clearcoat;
        if (ubo.reflectionParams.x > 0.5) {
            vec3 Rc = reflect(-V, Nc);
            vec3 ccEnv = sampleEnvironmentLod(Rc, L, clearcoatRoughness * maxIblLod);
            ccSpecIBL = ccEnv * ccF_ibl * (1.0 - clearcoatRoughness * 0.65);
        }
    }

    vec3 sheenIBL = vec3(0.0);
    if (hasSheen) {
        float grazing = pow(clamp(1.0 - max(dot(N, V), 0.0), 0.0, 1.0), 3.0);
        sheenIBL = sheenColor * irradiance * grazing * 0.5;
    }

    vec3 baseLayer = ((diffuseIBL + specIBL) * ao + Lo + transmitted + sheenLo + sheenIBL) * (1.0 - ccF_ibl);
    vec3 color = baseLayer + clearcoatLo + ccSpecIBL + emissive;
    // On HDR targets `lightParams.z` is 0 and ACES runs at the end of `post_composite.comp`.
    if (ubo.lightParams.z > 0.5) {
        color = acesTonemap(color);
    }
    outColor = vec4(max(color, vec3(0.0)), outAlpha);
}
