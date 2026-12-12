// Copyright (C) 2016-2026 Chris Liebert

use std::collections::HashMap;

use frustum_query::frustum::Frustum;
use frustum_query::query::{FrustumQuery, FrustumQueryObject};
use glam::{Mat4, Quat, Vec3};

use crate::common::{calculate_bounding_sphere, transform_bounding_sphere, BoundingSphere};
use crate::scene::Scene;

#[inline]
fn decompose_trs_safe(m: Mat4) -> (Vec3, Quat, Vec3) {
    let sx = m.x_axis.truncate().length();
    let sy = m.y_axis.truncate().length();
    let sz = m.z_axis.truncate().length();
    if sx > 1e-6 && sy > 1e-6 && sz > 1e-6 && m.determinant().abs() > 1e-12 && m.is_finite() {
        m.to_scale_rotation_translation()
    } else {
        (Vec3::new(sx, sy, sz), Quat::IDENTITY, m.w_axis.truncate())
    }
}

/// Hierarchical node in the scene graph with local TRS transform and cached world transform.
///
/// Modeled after `SceneGraphNode` in `sdlgl3-wavefront`.
#[derive(Clone, Debug)]
pub struct SceneGraphNode {
    pub name: String,
    pub local_translation: Vec3,
    pub local_rotation: Quat,
    pub local_scale: Vec3,
    pub world_transform: Mat4,
    pub world_transform_dirty: bool,
    pub parent: Option<usize>,
    pub children: Vec<usize>,
    pub mesh_index: Option<usize>,
    pub local_center: Vec3,
    pub local_radius: f32,
}

impl SceneGraphNode {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            local_translation: Vec3::ZERO,
            local_rotation: Quat::IDENTITY,
            local_scale: Vec3::ONE,
            world_transform: Mat4::IDENTITY,
            world_transform_dirty: true,
            parent: None,
            children: Vec::new(),
            mesh_index: None,
            local_center: Vec3::ZERO,
            local_radius: 0.0,
        }
    }

    #[inline]
    pub fn local_matrix(&self) -> Mat4 {
        Mat4::from_scale_rotation_translation(
            self.local_scale,
            self.local_rotation,
            self.local_translation,
        )
    }
}

/// Hierarchical scene graph container with parent-to-child transform propagation
/// and Welzl bounding-sphere aggregation.
#[derive(Clone, Debug, Default)]
pub struct SceneGraph {
    nodes: Vec<SceneGraphNode>,
    roots: Vec<usize>,
    node_by_name: HashMap<String, usize>,
    mesh_to_node: HashMap<usize, usize>,
}

impl SceneGraph {
    pub fn new() -> Self {
        Self::default()
    }

    /// Build a scene graph populated from a loaded `Scene`.
    /// Each `Mesh` gets a node under a shared `"scene_root"` node so hierarchical
    /// transforms and scene-wide bounding sphere queries work uniformly.
    pub fn from_scene(scene: &Scene) -> Self {
        let mut graph = Self::new();
        let root_id = graph.add_root(SceneGraphNode::new("scene_root"));

        for (mesh_index, mesh) in scene.meshes.iter().enumerate() {
            let mut node = SceneGraphNode::new(mesh.name.clone());
            node.mesh_index = Some(mesh_index);

            let sphere = if mesh.radius > 0.0 {
                BoundingSphere {
                    center: Vec3::from(mesh.center),
                    radius: mesh.radius,
                }
            } else {
                calculate_bounding_sphere(&mesh.vertices)
            };
            node.local_center = sphere.center;
            node.local_radius = sphere.radius.max(0.1);

            let initial_matrix = *mesh.matrix.borrow();
            let (scale, rotation, translation) = decompose_trs_safe(initial_matrix);
            node.local_scale = scale;
            node.local_rotation = rotation;
            node.local_translation = translation;

            let node_id = graph.add_child(root_id, node);
            graph.mesh_to_node.insert(mesh_index, node_id);
        }

        graph.refresh_all_transforms();
        graph
    }

    pub fn add_root(&mut self, mut node: SceneGraphNode) -> usize {
        node.parent = None;
        let id = self.nodes.len();
        if !node.name.is_empty() {
            self.node_by_name.insert(node.name.clone(), id);
        }
        self.nodes.push(node);
        self.roots.push(id);
        id
    }

    pub fn add_child(&mut self, parent_id: usize, mut child: SceneGraphNode) -> usize {
        child.parent = Some(parent_id);
        let child_id = self.nodes.len();
        if !child.name.is_empty() {
            self.node_by_name.insert(child.name.clone(), child_id);
        }
        self.nodes.push(child);
        self.nodes[parent_id].children.push(child_id);
        self.mark_dirty(child_id);
        child_id
    }

    pub fn find_node(&self, name: &str) -> Option<usize> {
        self.node_by_name.get(name).copied()
    }

    pub fn node_for_mesh(&self, mesh_index: usize) -> Option<usize> {
        self.mesh_to_node.get(&mesh_index).copied()
    }

    pub fn node(&self, id: usize) -> Option<&SceneGraphNode> {
        self.nodes.get(id)
    }

    pub fn roots(&self) -> &[usize] {
        &self.roots
    }

    pub fn nodes(&self) -> &[SceneGraphNode] {
        &self.nodes
    }

    pub fn mark_dirty(&mut self, node_id: usize) {
        let mut stack = vec![node_id];
        while let Some(id) = stack.pop() {
            if let Some(n) = self.nodes.get_mut(id) {
                n.world_transform_dirty = true;
                stack.extend(n.children.iter().copied());
            }
        }
    }

    pub fn set_local_translation(&mut self, node_id: usize, translation: Vec3) {
        if let Some(n) = self.nodes.get_mut(node_id) {
            n.local_translation = translation;
        }
        self.mark_dirty(node_id);
    }

    pub fn set_local_trs(&mut self, node_id: usize, translation: Vec3, rotation: Quat, scale: Vec3) {
        if let Some(n) = self.nodes.get_mut(node_id) {
            n.local_translation = translation;
            n.local_rotation = rotation;
            n.local_scale = scale;
        }
        self.mark_dirty(node_id);
    }

    /// Synchronize each mesh's `RefCell<Mat4>` overrides into the scene graph.
    pub fn sync_from_scene(&mut self, scene: &Scene) {
        for (mesh_index, mesh) in scene.meshes.iter().enumerate() {
            if let Some(&node_id) = self.mesh_to_node.get(&mesh_index) {
                let m = *mesh.matrix.borrow();
                let (scale, rotation, translation) = decompose_trs_safe(m);
                let node = &mut self.nodes[node_id];
                if (node.local_translation - translation).length_squared() > 1e-10
                    || (node.local_scale - scale).length_squared() > 1e-10
                    || node.local_rotation.dot(rotation).abs() < 0.999999
                {
                    node.local_translation = translation;
                    node.local_rotation = rotation;
                    node.local_scale = scale;
                    self.mark_dirty(node_id);
                }
            }
        }
        self.refresh_all_transforms();
    }

    pub fn refresh_node_transform(&mut self, node_id: usize) {
        if !self.nodes[node_id].world_transform_dirty {
            return;
        }
        let parent_id = self.nodes[node_id].parent;
        let parent_world = if let Some(pid) = parent_id {
            self.refresh_node_transform(pid);
            self.nodes[pid].world_transform
        } else {
            Mat4::IDENTITY
        };
        let local = self.nodes[node_id].local_matrix();
        self.nodes[node_id].world_transform = parent_world * local;
        self.nodes[node_id].world_transform_dirty = false;
    }

    pub fn refresh_all_transforms(&mut self) {
        for id in 0..self.nodes.len() {
            self.refresh_node_transform(id);
        }
    }

    /// World-space bounding sphere for a single node.
    pub fn world_bounding_sphere(&self, node_id: usize) -> BoundingSphere {
        let node = &self.nodes[node_id];
        transform_bounding_sphere(node.world_transform, node.local_center, node.local_radius)
    }

    /// Compute the aggregate bounding sphere covering all mesh nodes in the graph.
    pub fn compute_scene_bounds(&self) -> BoundingSphere {
        let mut min_p = Vec3::splat(f32::MAX);
        let mut max_p = Vec3::splat(f32::MIN);
        let mut any = false;

        for (id, node) in self.nodes.iter().enumerate() {
            if node.mesh_index.is_none() {
                continue;
            }
            let s = self.world_bounding_sphere(id);
            if s.radius <= 0.0 {
                continue;
            }
            min_p = min_p.min(s.center - Vec3::splat(s.radius));
            max_p = max_p.max(s.center + Vec3::splat(s.radius));
            any = true;
        }

        if !any {
            return BoundingSphere {
                center: Vec3::ZERO,
                radius: 0.0,
            };
        }

        let center = (min_p + max_p) * 0.5;
        let radius = (max_p - center).length();
        BoundingSphere { center, radius }
    }
}

/// Reusable scratch buffers for zero-allocation per-frame BVH frustum culling.
#[derive(Default, Debug)]
pub struct CullScratch {
    stack: Vec<usize>,
    results: Vec<bool>,
}

/// BVH node for hierarchical bounding-sphere culling (ported from `sdlgl3-wavefront`).
#[derive(Clone, Debug)]
pub struct CullNode {
    pub center: Vec3,
    pub radius: f32,
    pub left_child: Option<usize>,
    pub right_child: Option<usize>,
    pub first_leaf: usize,
    pub leaf_count: usize,
    leaf_query_index: Option<usize>,
}

/// Spatial BVH + pre-built SoA SIMD frustum query cache over mesh instances.
pub struct CullBvh {
    cull_nodes: Vec<CullNode>,
    leaf_mesh_indices: Vec<usize>,
    leaf_queries: Vec<FrustumQuery>,
    leaf_size: usize,
}

impl CullBvh {
    pub fn build(graph: &SceneGraph, leaf_size: usize) -> Self {
        let mut bvh = Self {
            cull_nodes: Vec::new(),
            leaf_mesh_indices: Vec::new(),
            leaf_queries: Vec::new(),
            leaf_size: leaf_size.max(1),
        };

        let mut items: Vec<(usize, BoundingSphere)> = graph
            .nodes()
            .iter()
            .enumerate()
            .filter_map(|(node_id, node)| {
                node.mesh_index
                    .map(|mesh_idx| (mesh_idx, graph.world_bounding_sphere(node_id)))
            })
            .collect();

        if !items.is_empty() {
            bvh.leaf_mesh_indices.reserve(items.len());
            let len = items.len();
            bvh.build_node(&mut items, 0, len);
        }
        bvh
    }

    fn build_node(
        &mut self,
        items: &mut [(usize, BoundingSphere)],
        start: usize,
        end: usize,
    ) -> usize {
        let count = end - start;
        let mut min_p = Vec3::splat(f32::MAX);
        let mut max_p = Vec3::splat(f32::MIN);
        let mut sum = Vec3::ZERO;

        for &(_, sphere) in &items[start..end] {
            sum += sphere.center;
            min_p = min_p.min(sphere.center);
            max_p = max_p.max(sphere.center);
        }

        let center = sum / (count as f32);
        let mut radius = 0.0f32;
        for &(_, sphere) in &items[start..end] {
            let d = sphere.center.distance(center) + sphere.radius;
            if d > radius {
                radius = d;
            }
        }

        let node_idx = self.cull_nodes.len();
        self.cull_nodes.push(CullNode {
            center,
            radius,
            left_child: None,
            right_child: None,
            first_leaf: 0,
            leaf_count: count,
            leaf_query_index: None,
        });

        if count <= self.leaf_size {
            let first_leaf = self.leaf_mesh_indices.len();
            let mut objects = Vec::with_capacity(count);
            for &(mesh_idx, sphere) in &items[start..end] {
                self.leaf_mesh_indices.push(mesh_idx);
                objects.push(FrustumQueryObject {
                    x: sphere.center.x,
                    y: sphere.center.y,
                    z: sphere.center.z,
                    r: sphere.radius,
                });
            }
            let query_idx = self.leaf_queries.len();
            self.leaf_queries.push(FrustumQuery::new(objects));
            self.cull_nodes[node_idx].first_leaf = first_leaf;
            self.cull_nodes[node_idx].leaf_query_index = Some(query_idx);
            return node_idx;
        }

        let extent = max_p - min_p;
        let split_axis = if extent.y > extent.x && extent.y > extent.z {
            1
        } else if extent.z > extent.x && extent.z > extent.y {
            2
        } else {
            0
        };

        items[start..end].sort_by(|a, b| {
            let va = match split_axis {
                0 => a.1.center.x,
                1 => a.1.center.y,
                _ => a.1.center.z,
            };
            let vb = match split_axis {
                0 => b.1.center.x,
                1 => b.1.center.y,
                _ => b.1.center.z,
            };
            va.total_cmp(&vb)
        });

        let mid = start + count / 2;
        let left = self.build_node(items, start, mid);
        let right = self.build_node(items, mid, end);
        self.cull_nodes[node_idx].left_child = Some(left);
        self.cull_nodes[node_idx].right_child = Some(right);
        node_idx
    }

    /// Traverse the BVH and filter candidate leaves using `frustum_query 0.1.4` SoA SIMD (`execute_simd`).
    pub fn collect_visible(&self, _graph: &SceneGraph, frustum: &Frustum) -> Vec<usize> {
        let mut scratch = CullScratch::default();
        let mut visible = Vec::new();
        self.collect_visible_into(frustum, &mut scratch, &mut visible);
        visible
    }

    /// Zero-allocation BVH traversal and SIMD frustum culling reusing caller-owned `scratch` and `out_visible`.
    pub fn collect_visible_into(
        &self,
        frustum: &Frustum,
        scratch: &mut CullScratch,
        out_visible: &mut Vec<usize>,
    ) {
        out_visible.clear();
        if self.cull_nodes.is_empty() {
            return;
        }

        scratch.stack.clear();
        scratch.stack.push(0usize);

        while let Some(idx) = scratch.stack.pop() {
            let node = &self.cull_nodes[idx];
            if !frustum.sphere_intersecting(
                &node.center.x,
                &node.center.y,
                &node.center.z,
                &node.radius,
            ) {
                continue;
            }

            if let Some(q_idx) = node.leaf_query_index {
                let query = &self.leaf_queries[q_idx];
                scratch.results.resize(query.len(), false);
                query.execute_simd(frustum, &mut scratch.results);
                for (offset, &vis) in scratch.results.iter().enumerate() {
                    if vis {
                        out_visible.push(self.leaf_mesh_indices[node.first_leaf + offset]);
                    }
                }
            } else {
                if let Some(l) = node.left_child {
                    scratch.stack.push(l);
                }
                if let Some(r) = node.right_child {
                    scratch.stack.push(r);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use super::*;
    use crate::common::{Material, Mesh, Vertex8f32};

    #[test]
    fn test_scene_graph_handles_singular_mesh_matrix_without_panicking() {
        let scene = Scene {
            materials: vec![Material {
                name: "default".to_string(),
                diffuse: [1.0, 1.0, 1.0],
                diffuse_texname: String::new(),
            }],
            meshes: vec![Mesh {
                name: "flat".to_string(),
                vertices: vec![Vertex8f32::from_f64(0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)],
                indices: vec![0, 0, 0],
                material_index: 0,
                radius: 1.0,
                center: [0.0, 0.0, 0.0],
                matrix: RefCell::new(Mat4::from_scale(Vec3::new(1.0, 0.0, 1.0))),
            }],
            images: Vec::new(),
        };

        let mut graph = SceneGraph::from_scene(&scene);
        *scene.meshes[0].matrix.borrow_mut() = Mat4::from_scale(Vec3::ZERO) * Mat4::from_translation(Vec3::X);
        graph.sync_from_scene(&scene);
        let id = graph.node_for_mesh(0).unwrap();
        assert!(graph.world_bounding_sphere(id).radius.is_finite());
    }
}
