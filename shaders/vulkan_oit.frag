#version 450

// Relaxed precision guard (B-138): compile with -DQ3D_RELAXED_PRECISION=1 to
// emit SPIR-V RelaxedPrecision decorations on safe color/BRDF intermediates.
#ifdef Q3D_RELAXED_PRECISION
#define Q3D_MP mediump
#else
#define Q3D_MP highp
#endif

// Weighted Blended Order-Independent Transparency accumulation shader (B-097).
// Implements McGuire & Bavoil (2013):
//   location 0 (RGBA16F): additive sum of (color * alpha * w, alpha * w)
//   location 1 (R16F):    multiplicative revealage prod(1 - alpha)

layout(location = 0) in vec2 fragTexCoord;
layout(location = 1) in vec3 fragNormal;
layout(location = 2) in vec3 fragWorldPos;
layout(location = 3) in vec4 fragPosLightSpace;
layout(location = 4) in vec4 fragTangent;

layout(location = 0) out vec4 outAccum;
layout(location = 1) out float outReveal;

layout(set = 0, binding = 0) uniform sampler2D diffuseTex;
layout(set = 0, binding = 1) uniform sampler2DArray shadowMap;

struct LightUniforms {
    vec4 position;
    vec4 color;
    vec4 direction;
    vec4 spot;
};

struct LocalShadowUniforms {
    vec4 positionFar;
    vec4 params;
    mat4 spotMatrix;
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
    vec4 lightParams;
    mat4 cascadeLightSpace[3];
    vec4 cascadeSplits;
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

layout(std430, set = 2, binding = 1) readonly buffer TileLightLists {
    uint lists[];
} tileLists;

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
    vec3 radiance = lightBuffer.lights[i].color.rgb * lightBuffer.lights[i].color.w * attenuation * facing;
    return (kD * albedo / PI * NdotLd + specular * NdotLs) * radiance;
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
    return (kD * albedo / PI + specular) * lightBuffer.lights[i].color.rgb * lightBuffer.lights[i].color.w
         * attenuation * spotAtten * NdotL;
}

vec3 localLights(vec3 N, vec3 V, vec3 albedo, float roughness, float metallic,
                 vec3 worldPos, vec3 F0, float transmission) {
    vec3 acc = vec3(0.0);
    if (ubo.lightParams.x < 0.5) {
        return acc;
    }
    int count = min(clamp(int(ubo.lightParams.y), 0, 1024), lightBuffer.lights.length());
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

// Mirrors `oit_weight` in src/renderer.rs (McGuire & Bavoil depth-weighted alpha).
float oitWeight(float viewDepth, float alpha) {
    float z = max(abs(viewDepth), 0.0);
    float z2 = (z / 5.0);
    float z6 = (z / 200.0);
    float denom = 1e-5 + z2 * z2 + z6 * z6 * z6 * z6 * z6 * z6;
    float w = clamp(10.0 / denom, 1e-2, 3e3);
    return clamp(alpha, 0.0, 1.0) * w;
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
    vec4 texColor = (hasCustomTexture > 0.5) ? texture(diffuseTex, uv) : vec4(1.0);
    Q3D_MP vec3 albedo = (hasCustomTexture > 0.5) ? texColor.rgb : matColor;
    if (dot(albedo, albedo) < 1e-6) {
        albedo = vec3(0.75, 0.75, 0.75);
    }

    Q3D_MP float baseAlpha = (hasCustomTexture > 0.5) ? texColor.a : 1.0;
    Q3D_MP float outAlpha = clamp(baseAlpha * matUbo.pbrParams.z, 0.0, 1.0);
    if (outAlpha <= 1e-5) {
        discard;
    }
    if (matUbo.pbrParams.w >= 0.0 && outAlpha < matUbo.pbrParams.w) {
        discard;
    }

    Q3D_MP vec3 emissive = max(matUbo.emissiveParams.rgb, vec3(0.0));
    if (matUbo.parallaxParams.w > 0.5) {
        emissive *= max(texture(emissiveTex, uv).rgb, vec3(0.0));
    }

    if (matUbo.emissiveParams.w > 0.5) {
        Q3D_MP vec3 unlitColor = max(albedo + emissive, vec3(0.0));
        float viewDepth = max(abs((ubo.view * vec4(fragWorldPos, 1.0)).z), 1e-4);
        float w = oitWeight(viewDepth, outAlpha);
        outAccum = vec4(unlitColor * outAlpha * w, outAlpha * w);
        outReveal = outAlpha;
        return;
    }

    Q3D_MP float ao = 1.0;
    if (matUbo.aoParams.x > 0.5) {
        ao = mix(1.0, clamp(texture(aoTex, uv).r, 0.0, 1.0), clamp(matUbo.aoParams.y, 0.0, 1.0));
    }

    vec3 N = geomN;
    if (hasTangent && matUbo.mapFlags.y > 0.5) {
        Q3D_MP vec3 mapN = texture(normalTex, uv).xyz * 2.0 - 1.0;
        N = normalize(T * mapN.x + B * mapN.y + geomN * mapN.z);
    }

    Q3D_MP float roughness = clamp(matUbo.pbrParams.y, 0.04, 1.0);
    if (matUbo.mapFlags.z > 0.5) {
        roughness = clamp(roughness * texture(roughnessTex, uv).g, 0.04, 1.0);
    }
    Q3D_MP float metallic = clamp(matUbo.pbrParams.x, 0.0, 1.0);
    if (matUbo.mapFlags.w > 0.5) {
        metallic = clamp(metallic * texture(metallicTex, uv).b, 0.0, 1.0);
    }

    float lLenSq = dot(ubo.lightPos.xyz, ubo.lightPos.xyz);
    vec3 L = (lLenSq > 1e-12)
        ? (ubo.lightPos.xyz * inversesqrt(lLenSq))
        : normalize(vec3(0.3, 0.8, 0.4));
    Q3D_MP float transmission = clamp(matUbo.transmissionParams.x, 0.0, 1.0);
    Q3D_MP float ior = clamp(matUbo.transmissionParams.y, 1.0, 3.0);
    Q3D_MP float iorF0 = pow((ior - 1.0) / (ior + 1.0), 2.0);
    vec3 F0 = mix(vec3(iorF0), albedo, metallic);
    int dirCount = int(clamp(ubo.dirLightParams.x, 0.0, 4.0));
    vec3 Lo = vec3(0.0);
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
        vec3 specular = (NDF * G * F) / (4.0 * max(dot(N, V), 0.0) * max(dot(N, Li), 0.0) + 0.0001);
        vec3 kD = (vec3(1.0) - F) * (1.0 - metallic) * (1.0 - transmission);
        float NdotL = max(dot(N, Li), 0.0);
        vec3 radiance = dlCol.rgb * dlCol.w;
        Lo += (kD * albedo / PI + specular) * radiance * NdotL;
    }
    Lo += localLights(N, V, albedo, roughness, metallic, fragWorldPos, F0, transmission);

    float up = N.y * 0.5 + 0.5;
    vec3 irradiance = mix(vec3(0.28, 0.25, 0.21), vec3(0.45, 0.62, 0.85), up);
    vec3 F_ibl = fresnelSchlick(max(dot(N, V), 0.0), F0);
    vec3 diffuseIBL = (1.0 - F_ibl) * (1.0 - metallic) * albedo * irradiance;

    // Linear HDR color; tonemapping runs after the compositor resolve.
    vec3 color = max(diffuseIBL * ao + Lo + emissive, vec3(0.0));
    float viewDepth = max(abs((ubo.view * vec4(fragWorldPos, 1.0)).z), 1e-4);
    float w = oitWeight(viewDepth, outAlpha);
    outAccum = vec4(color * outAlpha * w, outAlpha * w);
    outReveal = outAlpha;
}
