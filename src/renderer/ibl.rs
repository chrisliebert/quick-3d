// Copyright(C) 2016-2026 Chris Liebert
// Prefiltered IBL cubemap mip-chain generation (CPU cosine-weighted cone prefilter).

use glam::Vec3;

/// Number of mip levels in the prefiltered skybox IBL chain (B-090).
///
/// Six levels of roughness quantization are enough for `roughness * maxLod`
/// lookups while keeping the CPU-side prefilter cost bounded on large skyboxes.
pub const IBL_MAX_MIP_LEVELS: u32 = 6;

/// Roughness-filtered mip count for a cubemap of edge `size` (1..=6 levels).
#[must_use]
pub fn ibl_mip_count(size: u32) -> u32 {
    let size = size.max(1);
    (u32::BITS - size.leading_zeros()).clamp(1, IBL_MAX_MIP_LEVELS)
}

/// Ray-AABB parallax correction for local reflection probes (B-137).
///
/// Intersects `(world_pos, reflect_dir)` against the proxy AABB `[box_min, box_max]`
/// and returns the normalized direction from `probe_pos` to the exit intersection.
/// Mirrors `parallaxCorrectDir` in `shaders/vulkan.frag` and `shaders/vulkan_rt.frag`.
#[must_use]
pub fn parallax_correct_cubemap_dir(
    world_pos: Vec3,
    reflect_dir: Vec3,
    probe_pos: Vec3,
    box_min: Vec3,
    box_max: Vec3,
) -> Vec3 {
    let r = reflect_dir.normalize_or_zero();
    if r.length_squared() < 1e-12
        || box_max.x <= box_min.x
        || box_max.y <= box_min.y
        || box_max.z <= box_min.z
    {
        return reflect_dir;
    }
    let safe_r = Vec3::new(
        if r.x.abs() > 1e-6 { r.x } else { if r.x >= 0.0 { 1e-6 } else { -1e-6 } },
        if r.y.abs() > 1e-6 { r.y } else { if r.y >= 0.0 { 1e-6 } else { -1e-6 } },
        if r.z.abs() > 1e-6 { r.z } else { if r.z >= 0.0 { 1e-6 } else { -1e-6 } },
    );
    let first_plane = (box_max - world_pos) / safe_r;
    let second_plane = (box_min - world_pos) / safe_r;
    let furthest_plane = first_plane.max(second_plane);
    let dist = furthest_plane.x.min(furthest_plane.y.min(furthest_plane.z));
    if !dist.is_finite() || dist <= 0.0 {
        return r;
    }
    let hit_pos = world_pos + r * dist;
    let corrected = hit_pos - probe_pos;
    if corrected.length_squared() > 1e-12 {
        corrected.normalize()
    } else {
        r
    }
}

/// Edge length of mip `level` in a cubemap of edge `size`.
#[must_use]
pub fn ibl_mip_dim(size: u32, level: u32) -> u32 {
    (size.max(1) >> level).max(1)
}

/// Direction of the texel center `(u, v)` on cube `face` (Vulkan face order
/// `+X, -X, +Y, -Y, +Z, -Z`).
pub(crate) fn cube_face_dir(face: usize, u: f32, v: f32) -> Vec3 {
    let sc = 2.0 * u - 1.0;
    let tc = 2.0 * v - 1.0;
    let dir = match face {
        0 => Vec3::new(1.0, -tc, -sc),
        1 => Vec3::new(-1.0, -tc, sc),
        2 => Vec3::new(sc, 1.0, tc),
        3 => Vec3::new(sc, -1.0, -tc),
        4 => Vec3::new(sc, -tc, 1.0),
        _ => Vec3::new(-sc, -tc, -1.0),
    };
    dir.normalize()
}

/// Inverse of [`cube_face_dir`]: cube face index plus face-local `(u, v)` for a
/// direction. `None` for a degenerate (zero-length) direction.
pub(crate) fn cube_dir_to_face_uv(dir: Vec3) -> Option<(usize, f32, f32)> {
    let (ax, ay, az) = (dir.x.abs(), dir.y.abs(), dir.z.abs());
    let (face, sc, tc, m) = if ax >= ay && ax >= az {
        if dir.x > 0.0 {
            (0, -dir.z, -dir.y, ax)
        } else {
            (1, dir.z, -dir.y, ax)
        }
    } else if ay >= az {
        if dir.y > 0.0 {
            (2, dir.x, dir.z, ay)
        } else {
            (3, dir.x, -dir.z, ay)
        }
    } else if dir.z > 0.0 {
        (4, dir.x, -dir.y, az)
    } else {
        (5, -dir.x, -dir.y, az)
    };
    if m <= 1e-12 || !m.is_finite() {
        return None;
    }
    Some((face, 0.5 * (sc / m + 1.0), 0.5 * (tc / m + 1.0)))
}

/// One RGBA8 cube face layer of the IBL chain (always `size * size * 4` bytes).
pub(crate) struct IblLevel {
    pub(crate) size: u32,
    /// Six faces of linear-light RGB triples (no sRGB transfer applied yet).
    pub(crate) faces: Vec<Vec<[f32; 3]>>,
}

impl IblLevel {
    pub(crate) fn new(size: u32) -> Self {
        let texels = (size * size) as usize;
        Self {
            size,
            faces: (0..6).map(|_| vec![[0.0; 3]; texels]).collect(),
        }
    }

    /// Bilinear sample in linear space with cube-face edge clamping.
    pub(crate) fn sample(&self, dir: Vec3) -> [f32; 3] {
        let Some((face, u, v)) = cube_dir_to_face_uv(dir) else {
            return [0.0; 3];
        };
        let n = self.size as f32;
        let x = (u * n - 0.5).clamp(0.0, n - 1.0);
        let y = (v * n - 0.5).clamp(0.0, n - 1.0);
        let x0 = x.floor() as u32;
        let y0 = y.floor() as u32;
        let x1 = (x0 + 1).min(self.size - 1);
        let y1 = (y0 + 1).min(self.size - 1);
        let tx = x - x0 as f32;
        let ty = y - y0 as f32;
        let texels = &self.faces[face];
        let at = |ix: u32, iy: u32| texels[(iy * self.size + ix) as usize];
        let c00 = at(x0, y0);
        let c10 = at(x1, y0);
        let c01 = at(x0, y1);
        let c11 = at(x1, y1);
        let mut out = [0.0f32; 3];
        for c in 0..3 {
            let top = c00[c] * (1.0 - tx) + c10[c] * tx;
            let bottom = c01[c] * (1.0 - tx) + c11[c] * tx;
            out[c] = top * (1.0 - ty) + bottom * ty;
        }
        out
    }
}

pub(crate) fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

pub(crate) fn linear_to_srgb(c: f32) -> f32 {
    let c = c.max(0.0);
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// Decodes one packed RGBA8 cube face set (base level) into linear-light texels.
pub(crate) fn decode_cubemap_base(size: u32, packed: &[u8]) -> IblLevel {
    let mut level = IblLevel::new(size);
    let face_texels = (size * size) as usize;
    for (face, out) in level.faces.iter_mut().enumerate() {
        let base = face * face_texels * 4;
        for (i, texel) in out.iter_mut().enumerate() {
            let idx = base + i * 4;
            if idx + 3 >= packed.len() {
                continue;
            }
            *texel = [
                srgb_to_linear(packed[idx] as f32 / 255.0),
                srgb_to_linear(packed[idx + 1] as f32 / 255.0),
                srgb_to_linear(packed[idx + 2] as f32 / 255.0),
            ];
        }
    }
    level
}

/// Prefilters `source` into `out` with a cosine-weighted cone of half-angle
/// `cone` (radians), ramping the tap count with the mip index.
pub(crate) fn prefilter_level(source: &IblLevel, out: &mut IblLevel, cone: f32, level: u32) {
    let out_size = out.size;
    let taps = (6 + 6 * level as usize).min(42);
    let tan_cone = cone.tan();
    for (face, texels) in out.faces.iter_mut().enumerate() {
        for (i, texel) in texels.iter_mut().enumerate() {
            let tx = (i as u32) % out_size;
            let ty = (i as u32) / out_size;
            let u = (tx as f32 + 0.5) / out_size as f32;
            let v = (ty as f32 + 0.5) / out_size as f32;
            let dir = cube_face_dir(face, u, v);
            if cone <= 1e-4 {
                *texel = source.sample(dir);
                continue;
            }
            let up = if dir.y.abs() > 0.99 {
                Vec3::new(0.0, 0.0, 1.0)
            } else {
                Vec3::Y
            };
            let tangent = dir.cross(up).normalize();
            let bitangent = tangent.cross(dir);
            let mut sum = [0.0f32; 3];
            let mut weight_sum = 0.0f32;
            for t in 0..taps {
                // Golden-angle spiral keeps the disc evenly covered per tap count.
                let ang = t as f32 * 2.399_963_1;
                let radius = (((t as f32 + 0.5) / taps as f32).sqrt()) * tan_cone;
                let offset = tangent * (radius * ang.cos()) + bitangent * (radius * ang.sin());
                let sample_dir = (dir + offset).normalize();
                // Cosine-weighted weight relative to the center direction.
                let w = sample_dir.dot(dir).max(0.0);
                let s = source.sample(sample_dir);
                for c in 0..3 {
                    sum[c] += s[c] * w;
                }
                weight_sum += w;
            }
            if weight_sum > 1e-6 {
                *texel = [
                    sum[0] / weight_sum,
                    sum[1] / weight_sum,
                    sum[2] / weight_sum,
                ];
            } else {
                *texel = source.sample(dir);
            }
        }
    }
}

/// Builds the roughness-filtered mip chain for `packed` (6 × `size`² RGBA8
/// faces, sRGB encoded), returning one sRGB-encoded RGBA8 buffer per level.
#[must_use]
pub fn build_ibl_mip_chain(size: u32, packed: &[u8], levels: u32) -> Vec<Vec<u8>> {
    let levels = levels.clamp(1, ibl_mip_count(size));
    let mut chain: Vec<Vec<u8>> = Vec::with_capacity(levels as usize);
    let base = decode_cubemap_base(size, packed);
    let mut current = base;
    for level in 0..levels {
        if level > 0 {
            let out_size = ibl_mip_dim(size, level);
            let mut next = IblLevel::new(out_size);
            // Roughness for this level maps to the cone half-angle of the blur.
            let roughness = (level as f32 / (levels.saturating_sub(1)).max(1) as f32).sqrt();
            let cone = roughness * 0.55;
            prefilter_level(&current, &mut next, cone, level);
            current = next;
        }
        let mut bytes = Vec::with_capacity((current.size * current.size * 4 * 6) as usize);
        for face in &current.faces {
            for texel in face {
                bytes.push((linear_to_srgb(texel[0]) * 255.0 + 0.5).clamp(0.0, 255.0) as u8);
                bytes.push((linear_to_srgb(texel[1]) * 255.0 + 0.5).clamp(0.0, 255.0) as u8);
                bytes.push((linear_to_srgb(texel[2]) * 255.0 + 0.5).clamp(0.0, 255.0) as u8);
                bytes.push(255);
            }
        }
        chain.push(bytes);
    }
    chain
}
