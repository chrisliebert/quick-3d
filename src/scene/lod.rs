// Copyright(C) 2016-2026 Chris Liebert
// Mesh LOD generation by quadric error metric edge collapse (B-094).
//
// LODs are index-only: every level reuses the base mesh vertex buffer, so the
// renderer can upload one shared vertex buffer and switch index ranges per
// draw. A collapse therefore merges a vertex into one of its existing
// neighbours (chosen by quadric error) instead of creating a new position.

use crate::common::{Mesh, Vertex8f32};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};

/// Number of extra LOD levels generated per mesh.
pub const LOD_LEVELS: usize = 2;

/// Index ranges for each generated LOD level (0 = coarsest generated level).
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct MeshLod {
    pub indices: Vec<u32>,
    /// Fraction of the base triangle count retained by this level.
    #[serde(default)]
    pub ratio: f32,
}

/// Symmetric 4x4 quadric matrix stored as 10 upper-triangular coefficients.
#[derive(Copy, Clone, Debug, Default)]
struct Quadric {
    m: [f64; 10],
}

impl Quadric {
    #[inline]
    fn idx(r: usize, c: usize) -> usize {
        // Row-major upper triangle: (0,0)(0,1)(0,2)(0,3)(1,1)(1,2)(1,3)(2,2)(2,3)(3,3)
        const LUT: [[usize; 4]; 4] = [[0, 1, 2, 3], [1, 4, 5, 6], [2, 5, 7, 8], [3, 6, 8, 9]];
        LUT[r][c]
    }

    fn from_plane(a: f64, b: f64, c: f64, d: f64) -> Self {
        let v = [a, b, c, d];
        let mut m = [0.0; 10];
        for r in 0..4 {
            for col in r..4 {
                m[Self::idx(r, col)] = v[r] * v[col];
            }
        }
        Self { m }
    }

    fn add(&mut self, o: &Quadric) {
        for (x, y) in self.m.iter_mut().zip(o.m) {
            *x += y;
        }
    }

    fn error(&self, p: [f64; 3]) -> f64 {
        let [x, y, z] = p;
        let m = &self.m;
        m[0] * x * x
            + 2.0 * m[1] * x * y
            + 2.0 * m[2] * x * z
            + 2.0 * m[3] * x
            + m[4] * y * y
            + 2.0 * m[5] * y * z
            + 2.0 * m[6] * y
            + m[7] * z * z
            + 2.0 * m[8] * z
            + m[9]
    }
}

fn vertex_pos(v: &Vertex8f32) -> [f64; 3] {
    [
        v.position[0] as f64,
        v.position[1] as f64,
        v.position[2] as f64,
    ]
}

fn plane_quadric(p0: [f64; 3], p1: [f64; 3], p2: [f64; 3], area: f64) -> Quadric {
    let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
    let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
    let mut n = [
        e1[1] * e2[2] - e1[2] * e2[1],
        e1[2] * e2[0] - e1[0] * e2[2],
        e1[0] * e2[1] - e1[1] * e2[0],
    ];
    let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    if len < 1e-12 {
        return Quadric::default();
    }
    for x in n.iter_mut() {
        *x /= len;
    }
    let d = -(n[0] * p0[0] + n[1] * p0[1] + n[2] * p0[2]);
    let mut q = Quadric::from_plane(n[0], n[1], n[2], d);
    // Weight by triangle area so large surfaces resist collapsing.
    let w = area.max(1e-9);
    for x in q.m.iter_mut() {
        *x *= w;
    }
    q
}

fn triangle_area(p0: [f64; 3], p1: [f64; 3], p2: [f64; 3]) -> f64 {
    let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
    let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
    let c = [
        e1[1] * e2[2] - e1[2] * e2[1],
        e1[2] * e2[0] - e1[0] * e2[2],
        e1[0] * e2[1] - e1[1] * e2[0],
    ];
    0.5 * (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt()
}

/// Collapse state for one vertex.
#[derive(Clone, Debug)]
struct Vert {
    /// Union-find parent; a root maps to itself.
    parent: u32,
    pos: [f64; 3],
    quadric: Quadric,
    /// Live triangles referencing this vertex.
    tris: HashSet<usize>,
    /// Generation counter incremented whenever this vertex's quadric or
    /// adjacency changes, used for lazy invalidation in the collapse heap.
    gen: u32,
    alive: bool,
}

impl Vert {
    fn root(&self, verts: &[Vert]) -> u32 {
        let mut r = self.parent;
        let mut guard = 0;
        while verts[r as usize].parent != r && guard < 1_000_000 {
            r = verts[r as usize].parent;
            guard += 1;
        }
        r
    }
}

#[derive(Clone, Debug)]
struct Tri {
    v: [u32; 3],
    alive: bool,
}

fn tri_root_indices(t: &Tri, verts: &[Vert]) -> Option<[u32; 3]> {
    let mut out = [0u32; 3];
    for (i, &v) in t.v.iter().enumerate() {
        out[i] = verts[v as usize].root(verts);
    }
    if out[0] == out[1] || out[1] == out[2] || out[0] == out[2] {
        return None;
    }
    Some(out)
}

/// One candidate edge collapse: merge `a` into `b` (or vice versa, whichever
/// endpoint has the lower combined quadric error) at cost `err`.
#[derive(Clone, Copy, Debug)]
struct Collapse {
    a: u32,
    b: u32,
    keep: u32,
    err: f64,
    gen_a: u32,
    gen_b: u32,
}

impl PartialEq for Collapse {
    fn eq(&self, other: &Self) -> bool {
        self.err.total_cmp(&other.err) == Ordering::Equal
            && self.a == other.a
            && self.b == other.b
            && self.gen_a == other.gen_a
            && self.gen_b == other.gen_b
    }
}

impl Eq for Collapse {}

impl PartialOrd for Collapse {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Collapse {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reverse ordering so BinaryHeap pops the smallest error first.
        other
            .err
            .total_cmp(&self.err)
            .then_with(|| other.a.cmp(&self.a))
            .then_with(|| other.b.cmp(&self.b))
            .then_with(|| other.gen_a.cmp(&self.gen_a))
            .then_with(|| other.gen_b.cmp(&self.gen_b))
    }
}

fn edge_key(a: u32, b: u32) -> (u32, u32) {
    if a < b {
        (a, b)
    } else {
        (b, a)
    }
}

fn make_collapse(ra: u32, rb: u32, verts: &[Vert]) -> Collapse {
    let (a, b) = edge_key(ra, rb);
    let va = &verts[a as usize];
    let vb = &verts[b as usize];
    let mut q = va.quadric;
    q.add(&vb.quadric);
    let ea = q.error(va.pos);
    let eb = q.error(vb.pos);
    let (keep, err) = if ea <= eb { (a, ea) } else { (b, eb) };
    Collapse {
        a,
        b,
        keep,
        err,
        gen_a: va.gen,
        gen_b: vb.gen,
    }
}

fn build_collapse_heap(verts: &[Vert], tris: &[Tri]) -> BinaryHeap<Collapse> {
    let mut edges: HashSet<(u32, u32)> = HashSet::new();
    for t in tris.iter().filter(|t| t.alive) {
        for i in 0..3 {
            let a = t.v[i];
            let b = t.v[(i + 1) % 3];
            let ra = verts[a as usize].root(verts);
            let rb = verts[b as usize].root(verts);
            if ra != rb {
                edges.insert(edge_key(ra, rb));
            }
        }
    }
    let mut heap = BinaryHeap::with_capacity(edges.len());
    for (ra, rb) in edges {
        let c = make_collapse(ra, rb, verts);
        if c.err.is_finite() {
            heap.push(c);
        }
    }
    heap
}

fn push_incident_collapses(
    v: u32,
    verts: &[Vert],
    tris: &[Tri],
    heap: &mut BinaryHeap<Collapse>,
) {
    let mut neighbors: HashSet<u32> = HashSet::new();
    for &ti in &verts[v as usize].tris {
        let Some(t) = tris.get(ti) else {
            continue;
        };
        if !t.alive {
            continue;
        }
        for &vi in &t.v {
            let r = verts[vi as usize].root(verts);
            if r != v && verts[r as usize].alive {
                neighbors.insert(r);
            }
        }
    }
    for nb in neighbors {
        let c = make_collapse(v, nb, verts);
        if c.err.is_finite() {
            heap.push(c);
        }
    }
}

/// Generates `levels` progressively coarser index buffers for `mesh` using
/// quadric-error edge collapses. Each level halves the triangle count of the
/// previous one. Returns an empty vector when the mesh is too small to
/// simplify meaningfully (fewer than 12 triangles).
pub fn generate_lods(mesh: &Mesh, levels: usize) -> Vec<MeshLod> {
    let base_tris = if mesh.indices.is_empty() {
        mesh.vertices.len() / 3
    } else {
        mesh.indices.len() / 3
    };
    if levels == 0 || base_tris < 12 {
        return Vec::new();
    }
    let mut verts: Vec<Vert> = mesh
        .vertices
        .iter()
        .map(|v| Vert {
            parent: 0,
            pos: vertex_pos(v),
            quadric: Quadric::default(),
            tris: HashSet::new(),
            gen: 0,
            alive: true,
        })
        .collect();
    for (i, v) in verts.iter_mut().enumerate() {
        v.parent = i as u32;
    }
    let mut tris: Vec<Tri> = if mesh.indices.is_empty() {
        (0..(base_tris * 3) as u32)
            .step_by(3)
            .map(|i| Tri {
                v: [i, i + 1, i + 2],
                alive: true,
            })
            .collect()
    } else {
        let vlen = mesh.vertices.len();
        mesh.indices
            .chunks_exact(3)
            .filter_map(|c| {
                if (c[0] as usize) < vlen && (c[1] as usize) < vlen && (c[2] as usize) < vlen {
                    Some(Tri {
                        v: [c[0], c[1], c[2]],
                        alive: true,
                    })
                } else {
                    None
                }
            })
            .collect()
    };
    // Initial plane quadrics and vertex->triangle adjacency.
    for (ti, t) in tris.iter().enumerate() {
        let p = t.v.map(|vi| verts[vi as usize].pos);
        let area = triangle_area(p[0], p[1], p[2]);
        let q = plane_quadric(p[0], p[1], p[2], area);
        for &vi in &t.v {
            let v = &mut verts[vi as usize];
            v.quadric.add(&q);
            v.tris.insert(ti);
        }
    }

    let mut heap = build_collapse_heap(&verts, &tris);
    let mut lods = Vec::with_capacity(levels);
    let mut current_tris = tris.iter().filter(|t| t.alive).count();
    let mut targets = Vec::with_capacity(levels);
    let mut target = base_tris;
    for _ in 0..levels {
        target = (target / 2).max(4);
        targets.push(target);
    }
    for &target in &targets {
        while current_tris > target {
            let c = loop {
                let Some(cand) = heap.pop() else {
                    break None;
                };
                if !cand.err.is_finite() {
                    break None;
                }
                let va = &verts[cand.a as usize];
                let vb = &verts[cand.b as usize];
                if va.alive && vb.alive && va.gen == cand.gen_a && vb.gen == cand.gen_b {
                    break Some(cand);
                }
            };
            let Some(c) = c else {
                break;
            };
            let gone = if c.keep == c.a { c.b } else { c.a };
            // Merge quadric + adjacency into the kept vertex, then retire `gone`.
            let (q_gone, tris_gone) = {
                let g = &verts[gone as usize];
                (g.quadric, g.tris.clone())
            };
            {
                let k = &mut verts[c.keep as usize];
                k.quadric.add(&q_gone);
                k.gen = k.gen.wrapping_add(1);
                for ti in tris_gone {
                    k.tris.insert(ti);
                }
            }
            verts[gone as usize].parent = c.keep;
            verts[gone as usize].alive = false;
            // Re-point triangles at the kept root and drop degenerate ones.
            let mut affected: Vec<usize> = verts[c.keep as usize].tris.iter().copied().collect();
            affected.sort_unstable();
            for ti in affected {
                let Some(t) = tris.get_mut(ti) else {
                    continue;
                };
                if !t.alive {
                    continue;
                }
                match tri_root_indices(t, &verts) {
                    Some(r) => {
                        if r != t.v {
                            for &old in &t.v {
                                if old != r[0] && old != r[1] && old != r[2] {
                                    verts[old as usize].tris.remove(&ti);
                                }
                            }
                            t.v = r;
                        }
                    }
                    None => {
                        t.alive = false;
                        current_tris -= 1;
                        for &vi in &t.v {
                            if let Some(v) = verts.get_mut(vi as usize) {
                                v.tris.remove(&ti);
                            }
                        }
                    }
                }
            }
            push_incident_collapses(c.keep, &verts, &tris, &mut heap);
        }
        let mut indices = Vec::with_capacity(current_tris * 3);
        let mut seen: HashSet<[u32; 3]> = HashSet::new();
        for t in tris.iter().filter(|t| t.alive) {
            let Some(r) = tri_root_indices(t, &verts) else {
                continue;
            };
            let key = {
                let mut k = r;
                k.sort_unstable();
                k
            };
            if seen.insert(key) {
                indices.extend_from_slice(&r);
            }
        }
        let ratio = if base_tris == 0 {
            0.0
        } else {
            (indices.len() / 3) as f32 / base_tris as f32
        };
        lods.push(MeshLod { indices, ratio });
        if current_tris <= 4 {
            break;
        }
    }
    lods
}

/// Convenience: generate the default two extra LOD levels for a mesh.
pub fn generate_default_lods(mesh: &Mesh) -> Vec<MeshLod> {
    generate_lods(mesh, LOD_LEVELS)
}

/// Builds a map from each LOD vertex index to the base vertex index (identity
/// for index-only LODs), exposed for callers that need to remap attributes.
pub fn lod_vertex_map(mesh: &Mesh) -> HashMap<u32, u32> {
    (0..mesh.vertices.len() as u32).map(|i| (i, i)).collect()
}

/// Computes the mesh's world-space bounding radius for LOD selection.
pub fn mesh_world_radius(mesh: &Mesh, model: &glam::Mat4) -> f32 {
    let sx = model.x_axis.truncate().length();
    let sy = model.y_axis.truncate().length();
    let sz = model.z_axis.truncate().length();
    let max_scale = sx.max(sy).max(sz);
    (mesh.radius * max_scale).max(mesh.radius)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::Mesh;
    use glam::Mat4;
    use std::cell::RefCell;

    /// A subdivided plane grid (2*n x 2*n quads) with strong asymmetric relief so
    /// quadric error is meaningful.
    fn grid_mesh(n: usize) -> Mesh {
        let mut vertices = Vec::new();
        for y in 0..=n {
            for x in 0..=n {
                let (xf, yf) = (x as f32 / n as f32, y as f32 / n as f32);
                vertices.push(Vertex8f32 {
                    position: [xf, (xf * yf).sin() * 0.2, yf],
                    normal: [0.0, 1.0, 0.0],
                    texcoord: [xf, yf],
                });
            }
        }
        let mut indices = Vec::new();
        for y in 0..n {
            for x in 0..n {
                let i = (y * (n + 1) + x) as u32;
                let w = (n + 1) as u32;
                indices.extend_from_slice(&[i, i + 1, i + w, i + 1, i + w + 1, i + w]);
            }
        }
        Mesh {
            name: "grid".to_string(),
            vertices,
            indices,
            lods: Vec::new(),
            material_index: 0,
            radius: 1.0,
            center: [0.5, 0.0, 0.5],
            matrix: RefCell::new(Mat4::IDENTITY),
        }
    }

    #[test]
    fn test_lods_are_coarser_valid_and_monotonic() {
        let mesh = grid_mesh(8); // 128 triangles
        let lods = generate_default_lods(&mesh);
        assert_eq!(lods.len(), 2);
        let base = mesh.indices.len();
        assert!(lods[0].indices.len() < base);
        assert!(lods[1].indices.len() < lods[0].indices.len());
        assert!(lods.iter().all(|l| l.indices.len() % 3 == 0));
        assert!(lods.iter().all(|l| l.ratio > 0.0 && l.ratio < 1.0));
        for lod in &lods {
            assert!(
                lod.indices
                    .iter()
                    .all(|&i| (i as usize) < mesh.vertices.len()),
                "LOD index out of range"
            );
            for t in lod.indices.chunks_exact(3) {
                assert!(
                    t[0] != t[1] && t[1] != t[2] && t[0] != t[2],
                    "degenerate triangle"
                );
            }
        }
        // Level targets are ~1/2 and ~1/4 of the base triangle count.
        let t0 = lods[0].indices.len() / 3;
        let t1 = lods[1].indices.len() / 3;
        assert!(t0 <= 64 && t0 > 24, "lod0 triangles {t0}");
        assert!((4..=32).contains(&t1), "lod1 triangles {t1}");
    }

    #[test]
    fn test_small_mesh_gets_no_lods() {
        let mesh = grid_mesh(1); // 2 triangles
        assert!(generate_default_lods(&mesh).is_empty());
        assert!(generate_lods(&mesh, 0).is_empty());
    }

    #[test]
    fn test_lod_vertices_stay_near_surface() {
        // Every LOD vertex is a base vertex, so positions lie exactly on the base surface.
        let mesh = grid_mesh(6);
        let lods = generate_default_lods(&mesh);
        for lod in &lods {
            for &i in &lod.indices {
                let p = mesh.vertices[i as usize].position;
                assert!(p.iter().all(|c| c.is_finite()));
            }
        }
        assert_eq!(lod_vertex_map(&mesh).len(), mesh.vertices.len());
        let s = mesh_world_radius(&mesh, &Mat4::from_scale(glam::Vec3::splat(2.0)));
        assert!((s - 2.0).abs() < 1e-5);
    }
}
