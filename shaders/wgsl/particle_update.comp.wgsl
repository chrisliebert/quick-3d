// Copyright (C) 2016-2026 Chris Liebert
// WebGPU port of `shaders/particle_update.comp` (B-161).

struct GpuParticle {
    pos_age: vec4<f32>,
    vel_life: vec4<f32>,
    color: vec4<f32>,
    params: vec4<f32>,
}

struct GpuParticleEmitter {
    pos_rate: vec4<f32>,
    dir_spread: vec4<f32>,
    gravity_pad: vec4<f32>,
    color_start: vec4<f32>,
    color_end: vec4<f32>,
    speed_life: vec4<f32>,
    size_range: vec4<f32>,
    meta_mode_blend_en: vec3<u32>,
    spawn_budget: atomic<u32>,
}

struct ParticleComputeUniforms {
    sim_params: vec4<f32>,
    flags: vec4<u32>,
}

struct IndirectDrawBuffer {
    vertex_count: u32,
    instance_count: atomic<u32>,
    first_vertex: u32,
    first_instance: u32,
}

@group(0) @binding(0) var<uniform> ubo: ParticleComputeUniforms;
@group(0) @binding(1) var<storage, read_write> emitters: array<GpuParticleEmitter>;
@group(0) @binding(2) var<storage, read_write> particles: array<GpuParticle>;
@group(0) @binding(3) var<storage, read_write> indirect_cmd: IndirectDrawBuffer;
@group(0) @binding(4) var<storage, read_write> alive_indices: array<u32>;

fn hash_uint(x_in: u32) -> u32 {
    var x = x_in;
    x = x ^ (x >> 16u);
    x = x * 0x7feb352du;
    x = x ^ (x >> 15u);
    x = x * 0x846ca68bu;
    x = x ^ (x >> 16u);
    return x;
}

fn rand01(seed: u32) -> f32 {
    return f32(hash_uint(seed)) / 4294967295.0;
}

@compute @workgroup_size(64, 1, 1)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = u32(ubo.sim_params.w);
    if (idx >= total || ubo.flags.y == 0u || idx >= arrayLength(&particles)) {
        return;
    }

    let emitter_count = u32(ubo.sim_params.z);
    var found: i32 = -1;
    for (var e: u32 = 0u; e < emitter_count; e = e + 1u) {
        let base = u32(emitters[e].size_range.z);
        let count = u32(emitters[e].size_range.w);
        if (idx >= base && idx < base + count) {
            found = i32(e);
            break;
        }
    }
    if (found < 0) {
        return;
    }
    let e_idx = u32(found);
    var p = particles[idx];
    let dt = max(ubo.sim_params.x, 0.0);
    var alive = p.params.w > 0.5;

    let base = u32(emitters[e_idx].size_range.z);
    let max_particles = max(u32(emitters[e_idx].size_range.w), 1u);
    let local_idx = idx - base;
    let cursor = u32(emitters[e_idx].gravity_pad.w) % max_particles;
    let offset = (local_idx + max_particles - cursor) % max_particles;
    let spawn_budget = atomicLoad(&emitters[e_idx].spawn_budget);
    let should_spawn = (emitters[e_idx].meta_mode_blend_en.z != 0u) && (offset < spawn_budget);

    if (should_spawn) {
        let seed = ubo.flags.x ^ (idx * 747796405u + 2891336453u);
        let r1 = rand01(seed + 1u);
        let r2 = rand01(seed + 2u);
        let r3 = rand01(seed + 3u);
        let r4 = rand01(seed + 4u);

        let speed = mix(emitters[e_idx].speed_life.x, emitters[e_idx].speed_life.y, r1);
        let life = max(mix(emitters[e_idx].speed_life.z, emitters[e_idx].speed_life.w, r2), 0.01);
        let phi = r3 * 6.2831853;
        let cos_theta = mix(1.0, cos(emitters[e_idx].dir_spread.w), r4);
        let sin_theta = sqrt(max(1.0 - cos_theta * cos_theta, 0.0));
        let dir = normalize(emitters[e_idx].dir_spread.xyz);
        let ref_v = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(dir.y) < 0.99);
        let tangent = normalize(cross(dir, ref_v));
        let bitangent = cross(dir, tangent);
        let emit_dir = normalize(
            tangent * (cos(phi) * sin_theta) +
            bitangent * (sin(phi) * sin_theta) +
            dir * cos_theta
        );
        p.pos_age = vec4<f32>(emitters[e_idx].pos_rate.xyz, 0.0);
        p.vel_life = vec4<f32>(emit_dir * speed, life);
        p.color = emitters[e_idx].color_start;
        p.params = vec4<f32>(emitters[e_idx].size_range.x, phi, f32(found), 1.0);
        alive = true;
    } else if (alive) {
        let age = p.pos_age.w + dt;
        let life = max(p.vel_life.w, 0.01);
        if (age >= life) {
            p.params.w = 0.0;
            alive = false;
        } else {
            let vel = p.vel_life.xyz + emitters[e_idx].gravity_pad.xyz * dt;
            let pos = p.pos_age.xyz + vel * dt;
            let t = clamp(age / life, 0.0, 1.0);
            p.pos_age = vec4<f32>(pos, age);
            p.vel_life = vec4<f32>(vel, life);
            p.color = mix(emitters[e_idx].color_start, emitters[e_idx].color_end, t);
            p.params.x = mix(emitters[e_idx].size_range.x, emitters[e_idx].size_range.y, t);
        }
    }

    particles[idx] = p;
    if (idx < arrayLength(&alive_indices)) {
        alive_indices[idx] = idx;
    }
    if (idx == 0u) {
        atomicStore(&indirect_cmd.instance_count, total);
    }
}
