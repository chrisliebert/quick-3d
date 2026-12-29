// Copyright (C) 2016-2026 Chris Liebert
// Portable GPU compute particle, billboard, and ribbon emitter system (B-152).

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use serde::{Deserialize, Serialize};

/// Maximum simultaneous live particle emitters.
pub const MAX_PARTICLE_EMITTERS: usize = 64;

/// Default particle pool size per emitter.
pub const DEFAULT_PARTICLES_PER_EMITTER: u32 = 256;

/// Hard ceiling on total GPU particles across all emitters.
pub const MAX_TOTAL_PARTICLES: u32 = 65_536;

/// Stable handle for a registered particle emitter.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ParticleEmitterId(pub usize);

/// Geometry expansion mode for rendered particles.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u32)]
pub enum ParticleRenderMode {
    /// Camera-facing square billboard quad.
    #[default]
    Billboard = 0,
    /// Velocity-aligned stretched ribbon segment.
    Ribbon = 1,
}

/// Blending mode hint for particle rendering.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u32)]
pub enum ParticleBlendMode {
    /// Standard src-alpha / one-minus-src-alpha blending.
    #[default]
    Alpha = 0,
    /// Additive glow blending (src-alpha / one).
    Additive = 1,
    /// Weighted-blended OIT-friendly output.
    Oit = 2,
}

/// Configuration for a particle emitter.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ParticleEmitterConfig {
    pub position: [f32; 3],
    pub direction: [f32; 3],
    /// Emission cone half-angle in radians (`0.0` = beam, `pi` = sphere).
    pub spread: f32,
    pub speed_min: f32,
    pub speed_max: f32,
    pub lifetime_min: f32,
    pub lifetime_max: f32,
    pub size_start: f32,
    pub size_end: f32,
    pub color_start: [f32; 4],
    pub color_end: [f32; 4],
    pub gravity: [f32; 3],
    /// Particles emitted per second.
    pub emit_rate: f32,
    pub max_particles: u32,
    pub mode: ParticleRenderMode,
    pub blend_mode: ParticleBlendMode,
    pub enabled: bool,
}

impl Default for ParticleEmitterConfig {
    fn default() -> Self {
        Self {
            position: [0.0, 0.5, 0.0],
            direction: [0.0, 1.0, 0.0],
            spread: 0.35,
            speed_min: 1.0,
            speed_max: 3.0,
            lifetime_min: 0.8,
            lifetime_max: 2.0,
            size_start: 0.15,
            size_end: 0.02,
            color_start: [1.0, 0.85, 0.5, 1.0],
            color_end: [1.0, 0.25, 0.05, 0.0],
            gravity: [0.0, -2.5, 0.0],
            emit_rate: 48.0,
            max_particles: DEFAULT_PARTICLES_PER_EMITTER,
            mode: ParticleRenderMode::Billboard,
            blend_mode: ParticleBlendMode::Alpha,
            enabled: true,
        }
    }
}

impl ParticleEmitterConfig {
    /// Clamp numeric ranges so shaders and CPU reference simulation stay well-defined.
    #[must_use]
    pub fn clamped(&self) -> Self {
        let def = Self::default();
        let finite_or = |v: f32, fallback: f32| if v.is_finite() { v } else { fallback };
        let speed_min = finite_or(self.speed_min, 0.0).max(0.0);
        let speed_max = finite_or(self.speed_max, speed_min).max(speed_min);
        let life_min = finite_or(self.lifetime_min, 0.01).max(0.01);
        let life_max = finite_or(self.lifetime_max, life_min).max(life_min);
        let dir = Vec3::from_array(self.direction);
        let norm_dir = if dir.is_finite() && dir.length_squared() > 1e-12 {
            dir.normalize().to_array()
        } else {
            [0.0, 1.0, 0.0]
        };
        Self {
            position: self.position.map(|c| finite_or(c, 0.0)),
            direction: norm_dir,
            spread: finite_or(self.spread, def.spread).clamp(0.0, std::f32::consts::PI),
            speed_min,
            speed_max,
            lifetime_min: life_min,
            lifetime_max: life_max,
            size_start: finite_or(self.size_start, 0.001).max(0.001),
            size_end: finite_or(self.size_end, 0.0).max(0.0),
            color_start: self.color_start.map(|c| finite_or(c, 0.0)),
            color_end: self.color_end.map(|c| finite_or(c, 0.0)),
            gravity: self.gravity.map(|c| finite_or(c, 0.0)),
            emit_rate: finite_or(self.emit_rate, 0.0).max(0.0),
            max_particles: self.max_particles.clamp(1, MAX_TOTAL_PARTICLES),
            mode: self.mode,
            blend_mode: self.blend_mode,
            enabled: self.enabled,
        }
    }
}

/// std430-aligned GPU particle record (64 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuParticle {
    /// `xyz` = world position, `w` = age (seconds).
    pub pos_age: [f32; 4],
    /// `xyz` = world velocity, `w` = total lifetime (seconds).
    pub vel_life: [f32; 4],
    /// Linear RGBA color.
    pub color: [f32; 4],
    /// `x` = size, `y` = rotation (radians), `z` = emitter id, `w` = alive (`1.0` / `0.0`).
    pub params: [f32; 4],
}

/// std430-aligned GPU emitter descriptor (128 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuParticleEmitter {
    /// `xyz` = origin, `w` = emit rate.
    pub pos_rate: [f32; 4],
    /// `xyz` = normalized direction, `w` = spread (radians).
    pub dir_spread: [f32; 4],
    /// `xyz` = gravity acceleration, `w` = reserved.
    pub gravity_pad: [f32; 4],
    pub color_start: [f32; 4],
    pub color_end: [f32; 4],
    /// `x` = speed_min, `y` = speed_max, `z` = lifetime_min, `w` = lifetime_max.
    pub speed_life: [f32; 4],
    /// `x` = size_start, `y` = size_end, `z` = base_index, `w` = max_particles.
    pub size_range: [f32; 4],
    /// `x` = mode, `y` = blend_mode, `z` = enabled (0/1), `w` = spawn_budget this frame.
    pub meta: [u32; 4],
}

/// std140/indirect command struct matching `VkDrawIndirectCommand` (16 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct ParticleDrawIndirectCommand {
    pub vertex_count: u32,
    pub instance_count: u32,
    pub first_vertex: u32,
    pub first_instance: u32,
}

/// Compute pass uniforms matching `shaders/particle_update.comp`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuParticleComputeUniforms {
    /// `x` = dt, `y` = elapsed time, `z` = emitter count, `w` = total particle count.
    pub sim_params: [f32; 4],
    /// `x` = frame seed, `y` = global enabled (0/1), `zw` = reserved.
    pub flags: [u32; 4],
}

/// Graphics pass uniforms matching `shaders/particle.vert`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuParticleViewUniforms {
    pub view_proj: [[f32; 4]; 4],
    pub camera_right: [f32; 4],
    pub camera_up: [f32; 4],
    pub camera_pos: [f32; 4],
}

/// Runtime state for a single registered emitter.
#[derive(Clone, Debug)]
pub struct ParticleEmitterState {
    pub config: ParticleEmitterConfig,
    pub base_index: u32,
    pub emit_accumulator: f32,
    /// Deterministic FIFO ring-buffer cursor for race-free GPU spawning.
    pub spawn_cursor: u32,
}

impl ParticleEmitterState {
    /// Conservative world-space AABB `(min, max)` covering the emitter's maximum particle reach.
    #[must_use]
    pub fn estimate_bounds(&self) -> ([f32; 3], [f32; 3]) {
        let cfg = &self.config;
        let p = Vec3::from_array(cfg.position);
        let g = Vec3::from_array(cfg.gravity);
        let t = cfg.lifetime_max;
        let max_size = cfg.size_start.max(cfg.size_end);
        let speed_reach = cfg.speed_max * t;
        let grav_end = p + g * (0.5 * t * t);
        let reach = Vec3::splat(speed_reach + max_size);
        let bmin = p.min(grav_end) - reach;
        let bmax = p.max(grav_end) + reach;
        (bmin.to_array(), bmax.to_array())
    }
}

/// Portable emitter registry and CPU reference simulation helper.
#[derive(Clone, Debug)]
pub struct ParticleSystem {
    emitters: Vec<Option<ParticleEmitterState>>,
    enabled: bool,
    total_capacity: u32,
    rng_state: u32,
}

impl Default for ParticleSystem {
    fn default() -> Self {
        Self::new()
    }
}

impl ParticleSystem {
    /// Create an empty particle system (enabled by default; draws nothing until emitters are added).
    #[must_use]
    pub fn new() -> Self {
        Self {
            emitters: Vec::new(),
            enabled: true,
            total_capacity: 0,
            rng_state: 0x9E37_79B9,
        }
    }

    fn recompute_layout(&mut self) {
        let mut cursor = 0u32;
        for state in self.emitters.iter_mut().flatten() {
            let max_p = state
                .config
                .max_particles
                .min(MAX_TOTAL_PARTICLES.saturating_sub(cursor));
            state.config.max_particles = max_p;
            state.base_index = cursor;
            cursor = cursor.saturating_add(max_p);
        }
        self.total_capacity = cursor;
    }

    /// Add an emitter. Returns `None` if at capacity or total particle budget is exhausted.
    pub fn add_emitter(&mut self, config: ParticleEmitterConfig) -> Option<ParticleEmitterId> {
        let cfg = config.clamped();
        let remaining = MAX_TOTAL_PARTICLES.saturating_sub(self.total_capacity);
        if remaining == 0 {
            return None;
        }
        let mut adjusted = cfg;
        adjusted.max_particles = adjusted.max_particles.min(remaining);

        let slot = if let Some(idx) = self.emitters.iter().position(|e| e.is_none()) {
            idx
        } else if self.emitters.len() < MAX_PARTICLE_EMITTERS {
            self.emitters.push(None);
            self.emitters.len() - 1
        } else {
            return None;
        };

        self.emitters[slot] = Some(ParticleEmitterState {
            config: adjusted,
            base_index: 0,
            emit_accumulator: 0.0,
            spawn_cursor: 0,
        });
        self.recompute_layout();
        Some(ParticleEmitterId(slot))
    }

    /// Remove an emitter by id. Returns `true` if a live emitter was removed.
    pub fn remove_emitter(&mut self, id: ParticleEmitterId) -> bool {
        let Some(slot) = self.emitters.get_mut(id.0) else {
            return false;
        };
        if slot.take().is_some() {
            self.recompute_layout();
            true
        } else {
            false
        }
    }

    /// Replace a live emitter's configuration. Returns `true` if updated.
    pub fn set_emitter_config(
        &mut self,
        id: ParticleEmitterId,
        config: ParticleEmitterConfig,
    ) -> bool {
        let Some(Some(state)) = self.emitters.get_mut(id.0) else {
            return false;
        };
        state.config = config.clamped();
        self.recompute_layout();
        true
    }

    /// Query a live emitter's configuration.
    #[must_use]
    pub fn emitter_config(&self, id: ParticleEmitterId) -> Option<&ParticleEmitterConfig> {
        self.emitters.get(id.0)?.as_ref().map(|s| &s.config)
    }

    /// Number of live emitters.
    #[must_use]
    pub fn emitter_count(&self) -> usize {
        self.emitters.iter().filter(|e| e.is_some()).count()
    }

    /// Total GPU particle buffer slots allocated across all live emitters.
    #[must_use]
    pub fn total_capacity(&self) -> u32 {
        self.total_capacity
    }

    /// Enable or disable global particle simulation and rendering.
    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    /// Returns whether global particle simulation and rendering are enabled.
    #[must_use]
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Returns the union world-space bounding box across all live enabled emitters.
    #[must_use]
    pub fn compute_bounds(&self) -> Option<([f32; 3], [f32; 3])> {
        let mut bmin = Vec3::splat(f32::INFINITY);
        let mut bmax = Vec3::splat(f32::NEG_INFINITY);
        let mut any = false;
        for state in self.emitters.iter().flatten() {
            if !state.config.enabled {
                continue;
            }
            let (emin, emax) = state.estimate_bounds();
            bmin = bmin.min(Vec3::from_array(emin));
            bmax = bmax.max(Vec3::from_array(emax));
            any = true;
        }
        any.then_some((bmin.to_array(), bmax.to_array()))
    }

    /// Pack live emitters for the compute update pass, updating per-emitter spawn accumulators.
    pub fn pack_gpu_emitters(&mut self, dt: f32, out: &mut Vec<GpuParticleEmitter>) {
        out.clear();
        let clamped_dt = if dt.is_finite() { dt.max(0.0) } else { 0.0 };
        for state in self.emitters.iter_mut().flatten() {
            let mut spawn_budget = 0u32;
            let cursor = if state.config.max_particles > 0 {
                state.spawn_cursor % state.config.max_particles
            } else {
                0
            };
            if self.enabled && state.config.enabled {
                state.emit_accumulator += state.config.emit_rate * clamped_dt;
                if !state.emit_accumulator.is_finite() {
                    state.emit_accumulator = 0.0;
                }
                let n = state.emit_accumulator.floor();
                if n >= 1.0 && n.is_finite() {
                    spawn_budget = (n as u32).min(state.config.max_particles);
                    state.emit_accumulator -= n;
                    if state.config.max_particles > 0 {
                        state.spawn_cursor =
                            (cursor + spawn_budget) % state.config.max_particles;
                    }
                }
            }
            let c = &state.config;
            out.push(GpuParticleEmitter {
                pos_rate: [c.position[0], c.position[1], c.position[2], c.emit_rate],
                dir_spread: [c.direction[0], c.direction[1], c.direction[2], c.spread],
                gravity_pad: [c.gravity[0], c.gravity[1], c.gravity[2], cursor as f32],
                color_start: c.color_start,
                color_end: c.color_end,
                speed_life: [c.speed_min, c.speed_max, c.lifetime_min, c.lifetime_max],
                size_range: [
                    c.size_start,
                    c.size_end,
                    state.base_index as f32,
                    c.max_particles as f32,
                ],
                meta: [
                    c.mode as u32,
                    c.blend_mode as u32,
                    if c.enabled { 1 } else { 0 },
                    spawn_budget,
                ],
            });
        }
    }

    fn next_rand(&mut self) -> f32 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.rng_state = x;
        (x as f32) / (u32::MAX as f32)
    }

    /// Headless CPU reference simulation step matching `shaders/particle_update.comp`.
    /// Returns the number of alive particles after advancing by `dt` seconds.
    pub fn step_cpu(&mut self, dt: f32, particles: &mut [GpuParticle]) -> usize {
        if !self.enabled || !dt.is_finite() || dt <= 0.0 {
            return particles.iter().filter(|p| p.params[3] > 0.5).count();
        }
        let mut packed = Vec::new();
        self.pack_gpu_emitters(dt, &mut packed);

        let mut alive_total = 0usize;
        for (ei, em) in packed.iter().enumerate() {
            let base = em.size_range[2] as usize;
            let count = em.size_range[3] as usize;
            let mut to_spawn = em.meta[3];
            let grav = Vec3::new(em.gravity_pad[0], em.gravity_pad[1], em.gravity_pad[2]);
            let origin = Vec3::new(em.pos_rate[0], em.pos_rate[1], em.pos_rate[2]);
            let dir = Vec3::new(em.dir_spread[0], em.dir_spread[1], em.dir_spread[2]);

            for offset in 0..count {
                let idx = base + offset;
                if idx >= particles.len() {
                    break;
                }
                let p = &mut particles[idx];
                let alive = p.params[3] > 0.5;
                if alive {
                    let age = p.pos_age[3] + dt;
                    let life = p.vel_life[3].max(0.01);
                    if age >= life {
                        p.params[3] = 0.0;
                    } else {
                        let vel = Vec3::new(p.vel_life[0], p.vel_life[1], p.vel_life[2]) + grav * dt;
                        let pos = Vec3::new(p.pos_age[0], p.pos_age[1], p.pos_age[2]) + vel * dt;
                        let t = (age / life).clamp(0.0, 1.0);
                        p.pos_age = [pos.x, pos.y, pos.z, age];
                        p.vel_life = [vel.x, vel.y, vel.z, life];
                        p.color = [
                            em.color_start[0] + (em.color_end[0] - em.color_start[0]) * t,
                            em.color_start[1] + (em.color_end[1] - em.color_start[1]) * t,
                            em.color_start[2] + (em.color_end[2] - em.color_start[2]) * t,
                            em.color_start[3] + (em.color_end[3] - em.color_start[3]) * t,
                        ];
                        p.params[0] =
                            em.size_range[0] + (em.size_range[1] - em.size_range[0]) * t;
                        alive_total += 1;
                    }
                } else if to_spawn > 0 && em.meta[2] != 0 {
                    let r1 = self.next_rand();
                    let r2 = self.next_rand();
                    let r3 = self.next_rand();
                    let speed = em.speed_life[0] + (em.speed_life[1] - em.speed_life[0]) * r1;
                    let life = em.speed_life[2] + (em.speed_life[3] - em.speed_life[2]) * r2;
                    let angle = (r3 * 2.0 - 1.0) * em.dir_spread[3];
                    let spawn_dir = (dir + Vec3::new(angle.sin(), 0.0, angle.cos() * 0.25)).normalize_or_zero();
                    let vel = spawn_dir * speed;
                    p.pos_age = [origin.x, origin.y, origin.z, 0.0];
                    p.vel_life = [vel.x, vel.y, vel.z, life.max(0.01)];
                    p.color = em.color_start;
                    p.params = [em.size_range[0], r3 * std::f32::consts::TAU, ei as f32, 1.0];
                    to_spawn -= 1;
                    alive_total += 1;
                }
            }
        }
        alive_total
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_particle_system_lifecycle_bounds_and_cpu_step() {
        let mut sys = ParticleSystem::new();
        assert_eq!(sys.emitter_count(), 0);
        assert!(sys.compute_bounds().is_none());

        let id = sys
            .add_emitter(ParticleEmitterConfig {
                emit_rate: 100.0,
                max_particles: 32,
                lifetime_min: 0.5,
                lifetime_max: 0.5,
                ..Default::default()
            })
            .expect("should allocate emitter");
        assert_eq!(sys.emitter_count(), 1);
        assert_eq!(sys.total_capacity(), 32);
        assert!(sys.compute_bounds().is_some());

        let mut pool = vec![GpuParticle::default(); 32];
        let alive_after_spawn = sys.step_cpu(0.1, &mut pool);
        assert!(alive_after_spawn >= 9 && alive_after_spawn <= 11);

        // Advance past lifetime with emission disabled -> all expire.
        let mut cfg = sys.emitter_config(id).unwrap().clone();
        cfg.enabled = false;
        assert!(sys.set_emitter_config(id, cfg));
        let alive_after_expire = sys.step_cpu(1.0, &mut pool);
        assert_eq!(alive_after_expire, 0);

        assert!(sys.remove_emitter(id));
        assert_eq!(sys.emitter_count(), 0);
    }
}
