// Copyright(C) 2016 Chris Liebert

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3, Vec4};
use serde::{Deserialize, Serialize};
use std::cell::RefCell;

/// A representation of a binary image and its name.
///
/// An `ImageBlob` represents a row in the `texture` table of an SQL database
/// or an embedded texture inside a binary scene file.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ImageBlob {
    pub name: String,
    pub image: Vec<u8>,
}

/// A representation of a piece of geometry and its material.
///
/// A `Mesh` contains vertices that share the same material, a bounding sphere
/// `(center, radius)`, and a mutable model matrix tracking position and
/// orientation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Mesh {
    pub name: String,
    pub vertices: Vec<Vertex8f32>,
    #[serde(default)]
    pub indices: Vec<u32>,
    pub material_index: usize,
    pub radius: f32,
    pub center: [f32; 3],
    pub matrix: RefCell<Mat4>,
}

/// Material properties passed to shader programs.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Material {
    pub name: String,
    pub diffuse: [f32; 3],
    pub diffuse_texname: String,
}

/// Default vertex format buffered to the GPU.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize, Pod, Zeroable)]
pub struct Vertex8f32 {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub texcoord: [f32; 2],
}

impl Vertex8f32 {
    /// Create a `Vertex8f32` from `f64` values.
    pub fn from_f64(
        px: f64,
        py: f64,
        pz: f64,
        nx: f64,
        ny: f64,
        nz: f64,
        tu: f64,
        tv: f64,
    ) -> Vertex8f32 {
        Vertex8f32 {
            position: [px as f32, py as f32, pz as f32],
            normal: [nx as f32, ny as f32, nz as f32],
            texcoord: [tu as f32, tv as f32],
        }
    }
}

/// Bounding sphere in 3D space.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct BoundingSphere {
    pub center: Vec3,
    pub radius: f32,
}

impl BoundingSphere {
    #[inline]
    fn contains(&self, p: Vec3) -> bool {
        let tol = (self.radius * 1e-5).max(1e-5);
        let r_tol = self.radius + tol;
        p.distance_squared(self.center) <= r_tol * r_tol
    }
}

fn sphere_from_2(a: Vec3, b: Vec3) -> BoundingSphere {
    BoundingSphere {
        center: (a + b) * 0.5,
        radius: a.distance(b) * 0.5,
    }
}

fn sphere_from_3(a: Vec3, b: Vec3, c: Vec3) -> BoundingSphere {
    let v1 = a - c;
    let v2 = b - c;
    let n = v1.cross(v2);
    let n_len_sq = n.length_squared();
    if n_len_sq < 1e-12 {
        let d_ab = a.distance_squared(b);
        let d_bc = b.distance_squared(c);
        let d_ca = c.distance_squared(a);
        if d_ab >= d_bc && d_ab >= d_ca {
            return sphere_from_2(a, b);
        }
        if d_bc >= d_ab && d_bc >= d_ca {
            return sphere_from_2(b, c);
        }
        return sphere_from_2(c, a);
    }

    let offset = (v1.length_squared() * v2 - v2.length_squared() * v1).cross(n) / (2.0 * n_len_sq);
    let mut s = BoundingSphere {
        center: c + offset,
        radius: offset.length(),
    };

    for (p, q, r) in [(a, b, c), (b, c, a), (c, a, b)] {
        let cand = sphere_from_2(p, q);
        if cand.radius < s.radius && cand.contains(r) {
            s = cand;
        }
    }
    s
}

fn sphere_from_4(p1: Vec3, p2: Vec3, p3: Vec3, p4: Vec3) -> BoundingSphere {
    let v1 = p1 - p4;
    let v2 = p2 - p4;
    let v3 = p3 - p4;
    let c23 = v2.cross(v3);
    let c31 = v3.cross(v1);
    let c12 = v1.cross(v2);
    let det = v1.dot(c23);

    let mut best = BoundingSphere {
        center: Vec3::ZERO,
        radius: f32::INFINITY,
    };

    if det.abs() >= 1e-10 {
        let offset = (v1.length_squared() * c23 + v2.length_squared() * c31 + v3.length_squared() * c12)
            / (2.0 * det);
        if offset.is_finite() {
            best = BoundingSphere {
                center: p4 + offset,
                radius: offset.length(),
            };
        }
    }

    let pts = [p1, p2, p3, p4];
    for i in 0..4 {
        for j in (i + 1)..4 {
            for k in (j + 1)..4 {
                let s = sphere_from_3(pts[i], pts[j], pts[k]);
                if s.radius < best.radius && pts.iter().all(|&p| s.contains(p)) {
                    best = s;
                }
            }
        }
    }

    if !best.radius.is_finite() {
        for i in 0..4 {
            for j in (i + 1)..4 {
                let s = sphere_from_2(pts[i], pts[j]);
                if s.radius < best.radius && pts.iter().all(|&p| s.contains(p)) {
                    best = s;
                }
            }
        }
    }

    best
}

fn welzl_3(pts: &[Vec3], n: usize, p1: Vec3, p2: Vec3, p3: Vec3) -> BoundingSphere {
    let mut s = sphere_from_3(p1, p2, p3);
    for &p in &pts[..n] {
        if !s.contains(p) {
            s = sphere_from_4(p1, p2, p3, p);
        }
    }
    s
}

fn welzl_2(pts: &[Vec3], n: usize, p1: Vec3, p2: Vec3) -> BoundingSphere {
    let mut s = sphere_from_2(p1, p2);
    for (i, &p) in pts[..n].iter().enumerate() {
        if !s.contains(p) {
            s = welzl_3(pts, i, p1, p2, p);
        }
    }
    s
}

fn welzl_1(pts: &[Vec3], n: usize, p1: Vec3) -> BoundingSphere {
    let mut s = BoundingSphere {
        center: p1,
        radius: 0.0,
    };
    for (i, &p) in pts[..n].iter().enumerate() {
        if !s.contains(p) {
            s = welzl_2(pts, i, p1, p);
        }
    }
    s
}

/// Compute a minimal enclosing bounding sphere using Welzl's algorithm
/// with deterministic point shuffling and a safety containment pass.
pub fn calculate_bounding_sphere(vertices: &[Vertex8f32]) -> BoundingSphere {
    if vertices.is_empty() {
        return BoundingSphere {
            center: Vec3::ZERO,
            radius: 0.0,
        };
    }
    if vertices.len() == 1 {
        return BoundingSphere {
            center: Vec3::from(vertices[0].position),
            radius: 0.0,
        };
    }
    if vertices.len() == 2 {
        return sphere_from_2(
            Vec3::from(vertices[0].position),
            Vec3::from(vertices[1].position),
        );
    }

    let mut pts: Vec<Vec3> = vertices.iter().map(|v| Vec3::from(v.position)).collect();
    // Deterministic Fisher-Yates shuffle (matching sdlgl3-wavefront MathUtil.cpp)
    let mut state: u32 = 1337;
    for i in (1..pts.len()).rev() {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        let j = (state as usize) % (i + 1);
        pts.swap(i, j);
    }

    let mut s = sphere_from_2(pts[0], pts[1]);
    for i in 2..pts.len() {
        if !s.contains(pts[i]) {
            s = welzl_1(&pts, i, pts[i]);
        }
    }

    let mut max_dist_sq = 0.0f32;
    for v in vertices {
        let d_sq = Vec3::from(v.position).distance_squared(s.center);
        if d_sq > max_dist_sq {
            max_dist_sq = d_sq;
        }
    }
    let actual_radius = max_dist_sq.sqrt();
    if actual_radius > s.radius {
        s.radius = actual_radius;
    }
    s
}

/// Transform a local bounding sphere by a 4x4 model matrix, accounting for non-uniform scale.
pub fn transform_bounding_sphere(transform: Mat4, center: Vec3, radius: f32) -> BoundingSphere {
    let world_center = (transform * Vec4::new(center.x, center.y, center.z, 1.0)).truncate();
    let max_axis_scale = transform
        .x_axis
        .truncate()
        .length()
        .max(transform.y_axis.truncate().length())
        .max(transform.z_axis.truncate().length());

    BoundingSphere {
        center: world_center,
        radius: radius * max_axis_scale.max(1.0),
    }
}
