// Copyright (C) 2016-2026 Chris Liebert

use std::collections::HashMap;

use frustum_query::frustum::Frustum;
use frustum_query::query::{FrustumQuery, FrustumQueryObject};
use glam::{Mat4, Quat, Vec3};

use crate::common::{calculate_bounding_sphere, transform_bounding_sphere, BoundingSphere};
use crate::scene::Scene;

/// 3D ray with origin and unit direction (used for CPU BVH object picking).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Ray {
    pub origin: Vec3,
    pub direction: Vec3,
}

impl Ray {
    pub fn new(origin: Vec3, direction: Vec3) -> Self {
        let len_sq = direction.length_squared();
        let dir = if len_sq > 1e-12 {
            direction / len_sq.sqrt()
        } else {
            Vec3::NEG_Z
        };
        Self {
            origin,
            direction: dir,
        }
    }

    /// Construct a world-space pick ray from normalized device coordinates `[-1, 1]`
    /// (OpenGL-style clip convention matching `Camera::modelview_matrix` / `projection_matrix`).
    pub fn from_ndc(
        ndc_x: f32,
        ndc_y: f32,
        view: &[[f32; 4]; 4],
        projection: &[[f32; 4]; 4],
    ) -> Option<Self> {
        let vp = Mat4::from_cols_array_2d(projection) * Mat4::from_cols_array_2d(view);
        if vp.determinant().abs() < 1e-12 {
            return None;
        }
        let inv_vp = vp.inverse();
        let near_h = inv_vp * glam::Vec4::new(ndc_x, ndc_y, -1.0, 1.0);
        let far_h = inv_vp * glam::Vec4::new(ndc_x, ndc_y, 1.0, 1.0);
        if near_h.w.abs() < 1e-8 || far_h.w.abs() < 1e-8 {
            return None;
        }
        let near = near_h.truncate() / near_h.w;
        let far = far_h.truncate() / far_h.w;
        Some(Self::new(near, far - near))
    }
}

/// Closest ray-mesh hit returned by `pick_scene_ray`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct RayHit {
    pub node_id: usize,
    pub mesh_index: usize,
    pub distance: f32,
    pub world_position: Vec3,
    pub world_normal: Vec3,
}

#[inline]
pub fn ray_sphere_intersect(origin: Vec3, dir: Vec3, center: Vec3, radius: f32) -> Option<f32> {
    let oc = origin - center;
    let b = oc.dot(dir);
    let c = oc.length_squared() - radius * radius;
    if c <= 0.0 {
        return Some(0.0);
    }
    if b > 0.0 {
        return None;
    }
    let disc = b * b - c;
    if disc < 0.0 {
        return None;
    }
    let t = -b - disc.sqrt();
    Some(t.max(0.0))
}

/// Möller–Trumbore ray-triangle intersection (double-sided for editor picking).
#[inline]
pub fn ray_triangle_intersect(
    origin: Vec3,
    dir: Vec3,
    v0: Vec3,
    v1: Vec3,
    v2: Vec3,
) -> Option<(f32, Vec3)> {
    const EPS: f32 = 1e-7;
    let edge1 = v1 - v0;
    let edge2 = v2 - v0;
    let h = dir.cross(edge2);
    let a = edge1.dot(h);
    if a.abs() < EPS {
        return None;
    }
    let f = 1.0 / a;
    let s = origin - v0;
    let u = f * s.dot(h);
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = s.cross(edge1);
    let v = f * dir.dot(q);
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = f * edge2.dot(q);
    if t > EPS {
        let normal = edge1.cross(edge2).normalize_or_zero();
        Some((t, normal))
    } else {
        None
    }
}

#[inline]
pub(crate) fn decompose_trs_safe(m: Mat4) -> (Vec3, Quat, Vec3) {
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
    /// Hierarchical visibility flag; hidden nodes propagate to their whole subtree
    /// so `CullBvh` can skip them without extra traversal cost.
    pub visible: bool,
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
            visible: true,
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
    local_visibility: Vec<bool>,
    /// Nodes marked dirty since the last `refresh_dirty_transforms` call.
    dirty_nodes: Vec<usize>,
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
            // Preserve the mesh's declared radius exactly; only degenerate (<=0) meshes
            // fall back to a computed or unit sphere.
            node.local_radius = if mesh.radius > 0.0 {
                mesh.radius
            } else {
                sphere.radius.max(0.1)
            };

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
        node.world_transform_dirty = true;
        let id = self.nodes.len();
        if !node.name.is_empty() {
            self.node_by_name.insert(node.name.clone(), id);
        }
        if let Some(mesh_index) = node.mesh_index {
            self.mesh_to_node.insert(mesh_index, id);
        }
        self.local_visibility.push(node.visible);
        self.nodes.push(node);
        self.roots.push(id);
        id
    }

    pub fn mark_dirty(&mut self, node_id: usize) {
        let mut stack = vec![node_id];
        while let Some(id) = stack.pop() {
            if let Some(n) = self.nodes.get_mut(id) {
                n.world_transform_dirty = true;
                stack.extend(n.children.iter().copied());
            }
        }
        self.dirty_nodes.push(node_id);
    }

    /// Attach an external node as a child, composing the parent world matrix and queuing
    /// the hierarchy for the next `refresh_dirty_transforms`.
    pub fn add_child(&mut self, parent_id: usize, mut child: SceneGraphNode) -> usize {
        child.parent = Some(parent_id);
        let child_id = self.nodes.len();
        if !child.name.is_empty() {
            self.node_by_name.insert(child.name.clone(), child_id);
        }
        if let Some(mesh_index) = child.mesh_index {
            self.mesh_to_node.insert(mesh_index, child_id);
        }
        // Compose the parent's world matrix so the child's world transform is correct
        // immediately (B-046: previously left at IDENTITY for non-identity parents).
        child.world_transform = self.nodes[parent_id].world_transform * child.local_matrix();
        self.local_visibility.push(child.visible);
        self.nodes.push(child);
        self.nodes[parent_id].children.push(child_id);
        self.mark_dirty(child_id);
        child_id
    }

    pub fn find_node(&self, name: &str) -> Option<usize> {
        self.node_by_name.get(name).copied()
    }

    /// Add (or attach under the first root / `"scene_root"`) a node for a dynamically inserted mesh.
    pub fn add_mesh_node(
        &mut self,
        name: impl Into<String>,
        mesh_index: usize,
        local_center: Vec3,
        local_radius: f32,
        transform: Mat4,
    ) -> usize {
        let mut node = SceneGraphNode::new(name);
        node.mesh_index = Some(mesh_index);
        node.local_center = local_center;
        node.local_radius = local_radius;
        let (scale, rotation, translation) = decompose_trs_safe(transform);
        node.local_translation = translation;
        node.local_rotation = rotation;
        node.local_scale = scale;

        let root_id = self
            .find_node("scene_root")
            .or_else(|| self.roots.first().copied())
            .unwrap_or_else(|| self.add_root(SceneGraphNode::new("scene_root")));
        let node_id = self.add_child(root_id, node);
        self.refresh_subtree_transforms(node_id);
        node_id
    }

    /// Update the local bounding sphere and transform for an existing mesh's node.
    pub fn update_mesh_node(
        &mut self,
        mesh_index: usize,
        local_center: Vec3,
        local_radius: f32,
        transform: Mat4,
    ) -> Option<BoundingSphere> {
        let &node_id = self.mesh_to_node.get(&mesh_index)?;
        let (scale, rotation, translation) = decompose_trs_safe(transform);
        {
            let node = &mut self.nodes[node_id];
            node.local_center = local_center;
            node.local_radius = local_radius;
            node.local_translation = translation;
            node.local_rotation = rotation;
            node.local_scale = scale;
        }
        self.mark_dirty(node_id);
        self.refresh_subtree_transforms(node_id);
        let ws = self.world_bounding_sphere(node_id);
        Some(ws)
    }

    /// Detach a mesh index from its scene graph node (leaving the node inert for stable indices).
    pub fn remove_mesh_node(&mut self, mesh_index: usize) -> Option<usize> {
        let node_id = self.mesh_to_node.remove(&mesh_index)?;
        if let Some(node) = self.nodes.get_mut(node_id) {
            node.mesh_index = None;
            node.local_radius = 0.0;
        }
        Some(node_id)
    }

    /// Synchronize a single mesh's transform matrix into its scene graph node and return its new world sphere.
    pub fn sync_mesh_matrix(
        &mut self,
        mesh_index: usize,
        transform: Mat4,
    ) -> Option<BoundingSphere> {
        let &node_id = self.mesh_to_node.get(&mesh_index)?;
        let (scale, rotation, translation) = decompose_trs_safe(transform);
        {
            let node = &mut self.nodes[node_id];
            node.local_translation = translation;
            node.local_rotation = rotation;
            node.local_scale = scale;
        }
        self.mark_dirty(node_id);
        self.refresh_subtree_transforms(node_id);
        let ws = self.world_bounding_sphere(node_id);
        Some(ws)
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

    /// Whether the subtree rooted at `node_id` currently carries unrefreshed transform changes.
    pub fn is_dirty(&self, node_id: usize) -> bool {
        self.nodes
            .get(node_id)
            .map(|n| n.world_transform_dirty)
            .unwrap_or(false)
    }

    /// Number of nodes with unrefreshed local transforms since the last refresh.
    pub fn dirty_count(&self) -> usize {
        self.dirty_nodes.len()
    }

    /// Resolve pending per-frame transform changes, refreshing world matrices from the
    /// dirty set downward and clearing the queue. Returns how many roots were refreshed.
    ///
    /// A node becomes dirty when its local TRS changes or it is re-parented; refreshing a
    /// dirty node propagates the new parent world matrix through its whole subtree, so
    /// descendants with locally-clean flags still recompose correctly.
    pub fn refresh_dirty_transforms(&mut self) -> usize {
        if self.dirty_nodes.is_empty() {
            return 0;
        }
        let mut pending = std::mem::take(&mut self.dirty_nodes);
        pending.sort_unstable();
        pending.dedup();

        for &id in &pending {
            if id < self.nodes.len() {
                self.refresh_subtree_transforms(id);
            }
        }
        pending.len()
    }

    /// Set hierarchical visibility for a node. Hidden nodes propagate to their entire
    /// subtree on the next `propagate_visibility` call, which the frame loop runs before
    /// culling so `CullBvh` can skip hidden geometry. Returns `false` for unknown ids.
    pub fn set_node_visible(&mut self, node_id: usize, visible: bool) -> bool {
        let Some(local_visible) = self.local_visibility.get_mut(node_id) else {
            return false;
        };
        *local_visible = visible;
        true
    }

    /// Apply hierarchical visibility: a node's effective `visible` flag becomes `false`
    /// when it or any ancestor is hidden. Flags are restored when ancestors become visible
    /// again. Returns the count of nodes whose effective visibility changed this call.
    /// Call once per frame before culling.
    pub fn propagate_visibility(&mut self) -> usize {
        let n = self.nodes.len();
        let mut effective_visible = vec![true; n];
        let mut stack: Vec<(usize, bool)> = self.roots.iter().map(|&root| (root, false)).collect();
        while let Some((id, parent_hidden)) = stack.pop() {
            let Some(node) = self.nodes.get(id) else {
                continue;
            };
            let hidden = parent_hidden || !self.local_visibility[id];
            effective_visible[id] = !hidden;
            stack.extend(node.children.iter().map(|&child| (child, hidden)));
        }

        let mut changes = 0usize;
        for (id, node) in self.nodes.iter_mut().enumerate() {
            let want_visible = effective_visible[id];
            if node.visible != want_visible {
                node.visible = want_visible;
                changes += 1;
            }
        }
        changes
    }

    pub fn set_local_translation(&mut self, node_id: usize, translation: Vec3) {
        if let Some(n) = self.nodes.get_mut(node_id) {
            n.local_translation = translation;
            self.mark_dirty(node_id);
        }
    }

    pub fn set_local_trs(
        &mut self,
        node_id: usize,
        translation: Vec3,
        rotation: Quat,
        scale: Vec3,
    ) {
        if let Some(n) = self.nodes.get_mut(node_id) {
            n.local_translation = translation;
            n.local_rotation = rotation;
            n.local_scale = scale;
            self.mark_dirty(node_id);
        }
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

    /// Propagate world matrices from `node_id` downward through its subtree.
    /// Used after a node's local transform changes so descendants (which may be
    /// locally clean) recompose against the updated parent world matrix.
    pub fn refresh_subtree_transforms(&mut self, node_id: usize) {
        // Ensure any dirty ancestors above `node_id` are clean first (cycle-guarded).
        let mut ancestors = Vec::new();
        let mut cur = self.nodes.get(node_id).and_then(|n| n.parent);
        let limit = self.nodes.len();
        while let Some(pid) = cur {
            if ancestors.len() >= limit || ancestors.contains(&pid) || pid == node_id {
                break;
            }
            let Some(p) = self.nodes.get(pid) else {
                break;
            };
            if p.world_transform_dirty {
                ancestors.push(pid);
            }
            cur = p.parent;
        }
        for aid in ancestors.into_iter().rev() {
            if let Some(n) = self.nodes.get(aid) {
                let parent_world = n
                    .parent
                    .and_then(|pid| self.nodes.get(pid))
                    .map(|p| p.world_transform)
                    .unwrap_or(Mat4::IDENTITY);
                let world = parent_world * n.local_matrix();
                if let Some(n) = self.nodes.get_mut(aid) {
                    n.world_transform = world;
                    n.world_transform_dirty = false;
                }
            }
        }

        let mut stack = vec![node_id];
        while let Some(id) = stack.pop() {
            if let Some(n) = self.nodes.get(id) {
                let parent_world = n
                    .parent
                    .and_then(|pid| self.nodes.get(pid))
                    .map(|p| p.world_transform)
                    .unwrap_or(Mat4::IDENTITY);
                let world = parent_world * n.local_matrix();
                if let Some(n) = self.nodes.get_mut(id) {
                    n.world_transform = world;
                    n.world_transform_dirty = false;
                    stack.extend(n.children.iter().copied());
                }
            }
        }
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
        let mut sphere_center = Vec3::ZERO;
        let mut sphere_radius = 0.0f32;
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
            sphere_center = s.center;
            sphere_radius = s.radius;
            any = true;
        }

        if !any {
            return BoundingSphere {
                center: Vec3::ZERO,
                radius: 0.0,
            };
        }

        // With a single mesh node, report its world sphere exactly; multi-mesh scenes get
        // the AABB-enclosing sphere so bounds never under-cover the geometry.
        let mesh_count = self.nodes.iter().filter(|n| n.mesh_index.is_some()).count();
        let center = if mesh_count == 1 {
            sphere_center
        } else {
            (min_p + max_p) * 0.5
        };
        let radius = if mesh_count == 1 {
            sphere_radius
        } else {
            (max_p - center).length()
        };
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
    pub parent: Option<usize>,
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
    leaf_objects: Vec<Vec<FrustumQueryObject>>,
    mesh_to_leaf: HashMap<usize, (usize, usize)>,
    leaf_size: usize,
    dirty: bool,
    /// Per-node hierarchical visibility mask mirroring `SceneGraphNode::visible`;
    /// hidden nodes (and thus their leaf objects) are skipped during traversal.
    node_visible: Vec<bool>,
}

impl CullBvh {
    pub fn build(graph: &SceneGraph, leaf_size: usize) -> Self {
        let mut bvh = Self {
            cull_nodes: Vec::new(),
            leaf_mesh_indices: Vec::new(),
            leaf_queries: Vec::new(),
            leaf_objects: Vec::new(),
            mesh_to_leaf: HashMap::new(),
            leaf_size: leaf_size.max(1),
            dirty: false,
            node_visible: Vec::new(),
        };
        bvh.node_visible = graph.nodes().iter().map(|n| n.visible).collect();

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
            bvh.mesh_to_leaf.reserve(items.len());
            let len = items.len();
            bvh.build_node(&mut items, 0, len, None);
        }
        bvh
    }

    pub fn mark_dirty(&mut self) {
        self.dirty = true;
    }

    pub fn is_dirty(&self) -> bool {
        self.dirty
    }

    /// Incrementally update a single mesh's world bounding sphere and refit ancestor BVH nodes.
    /// Returns `false` if `mesh_index` is not present (caller should mark dirty / rebuild).
    pub fn update_mesh_bounds(&mut self, mesh_index: usize, sphere: BoundingSphere) -> bool {
        let Some(&(node_idx, offset)) = self.mesh_to_leaf.get(&mesh_index) else {
            self.dirty = true;
            return false;
        };
        let Some(q_idx) = self.cull_nodes[node_idx].leaf_query_index else {
            self.dirty = true;
            return false;
        };

        let objs = &mut self.leaf_objects[q_idx];
        if offset >= objs.len() {
            self.dirty = true;
            return false;
        }
        objs[offset] = FrustumQueryObject {
            x: sphere.center.x,
            y: sphere.center.y,
            z: sphere.center.z,
            r: sphere.radius,
        };
        self.leaf_queries[q_idx] = FrustumQuery::new(objs.clone());

        // Recompute leaf sphere, then walk parents up to the root.
        let mut sum = Vec3::ZERO;
        for o in objs.iter() {
            sum += Vec3::new(o.x, o.y, o.z);
        }
        let center = sum / (objs.len() as f32);
        let mut radius = 0.0f32;
        for o in objs.iter() {
            let d = Vec3::new(o.x, o.y, o.z).distance(center) + o.r;
            if d > radius {
                radius = d;
            }
        }
        self.cull_nodes[node_idx].center = center;
        self.cull_nodes[node_idx].radius = radius;

        let mut parent = self.cull_nodes[node_idx].parent;
        while let Some(p_idx) = parent {
            let left = self.cull_nodes[p_idx].left_child;
            let right = self.cull_nodes[p_idx].right_child;
            let (new_center, new_radius) = match (left, right) {
                (Some(l), Some(r)) => {
                    let nl = &self.cull_nodes[l];
                    let nr = &self.cull_nodes[r];
                    let c = (nl.center + nr.center) * 0.5;
                    let rad =
                        (nl.center.distance(c) + nl.radius).max(nr.center.distance(c) + nr.radius);
                    (c, rad)
                }
                (Some(only), None) | (None, Some(only)) => {
                    (self.cull_nodes[only].center, self.cull_nodes[only].radius)
                }
                (None, None) => (self.cull_nodes[p_idx].center, self.cull_nodes[p_idx].radius),
            };
            self.cull_nodes[p_idx].center = new_center;
            self.cull_nodes[p_idx].radius = new_radius;
            parent = self.cull_nodes[p_idx].parent;
        }
        true
    }

    fn build_node(
        &mut self,
        items: &mut [(usize, BoundingSphere)],
        start: usize,
        end: usize,
        parent: Option<usize>,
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
            parent,
            left_child: None,
            right_child: None,
            first_leaf: 0,
            leaf_count: count,
            leaf_query_index: None,
        });

        if count <= self.leaf_size {
            let first_leaf = self.leaf_mesh_indices.len();
            let query_idx = self.leaf_queries.len();
            let mut objects = Vec::with_capacity(count);
            for (offset, &(mesh_idx, sphere)) in items[start..end].iter().enumerate() {
                self.leaf_mesh_indices.push(mesh_idx);
                self.mesh_to_leaf.insert(mesh_idx, (node_idx, offset));
                objects.push(FrustumQueryObject {
                    x: sphere.center.x,
                    y: sphere.center.y,
                    z: sphere.center.z,
                    r: sphere.radius,
                });
            }
            self.leaf_queries.push(FrustumQuery::new(objects.clone()));
            self.leaf_objects.push(objects);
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
        let left = self.build_node(items, start, mid, Some(node_idx));
        let right = self.build_node(items, mid, end, Some(node_idx));
        self.cull_nodes[node_idx].left_child = Some(left);
        self.cull_nodes[node_idx].right_child = Some(right);
        node_idx
    }

    /// Traverse the BVH and filter candidate leaves using `frustum_query 0.1.4` SoA SIMD (`execute_simd`).
    /// Per-node hierarchical visibility mask mirroring the scene graph. Call after
    /// `SceneGraph::propagate_visibility` so hidden subtree nodes are skipped by
    /// traversal; the mask is indexed by scene-graph node id.
    pub fn set_node_visibility(&mut self, graph: &SceneGraph) {
        self.node_visible = graph.nodes().iter().map(|n| n.visible).collect();
    }

    pub fn collect_visible(&self, graph: &SceneGraph, frustum: &Frustum) -> Vec<usize> {
        let mut scratch = CullScratch::default();
        let mut visible = Vec::new();
        self.collect_visible_into(graph, frustum, &mut scratch, &mut visible);
        visible
    }

    /// Zero-allocation BVH traversal and SIMD frustum culling reusing caller-owned `scratch` and `out_visible`.
    pub fn collect_visible_into(
        &self,
        graph: &SceneGraph,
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
                    if !vis {
                        continue;
                    }
                    let mesh_idx = self.leaf_mesh_indices[node.first_leaf + offset];
                    if let Some(node_id) = graph.node_for_mesh(mesh_idx) {
                        if !self.node_visible.get(node_id).copied().unwrap_or(true) {
                            continue;
                        }
                    }
                    out_visible.push(mesh_idx);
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

    /// Frustum-culls via [`Self::collect_visible_into`] and then applies an
    /// optional CPU Hierarchical-Z (Hi-Z) occlusion filter using standard
    /// Vulkan `[0, 1]` depth (B-148 fallback).
    #[allow(clippy::too_many_arguments)]
    pub fn collect_visible_with_hiz(
        &self,
        graph: &SceneGraph,
        frustum: &Frustum,
        view_proj_vk: &Mat4,
        pyramid: &[Vec<f32>],
        width: u32,
        height: u32,
        bias: f32,
        scratch: &mut CullScratch,
        out_visible: &mut Vec<usize>,
    ) {
        self.collect_visible_into(graph, frustum, scratch, out_visible);
        if pyramid.is_empty() || width == 0 || height == 0 {
            return;
        }
        out_visible.retain(|&mesh_idx| {
            let Some(node_id) = graph.node_for_mesh(mesh_idx) else {
                return true;
            };
            let sphere = graph.world_bounding_sphere(node_id);
            let (aabb_min, aabb_max) =
                crate::culling::compute_world_aabb_from_sphere(sphere.center, sphere.radius);
            !crate::culling::hiz_cull_aabb(
                view_proj_vk,
                pyramid,
                width,
                height,
                aabb_min,
                aabb_max,
                bias,
            )
        });
    }

    /// Collect candidate mesh indices whose bounding spheres intersect `ray` closer than `max_distance`.
    pub fn collect_ray_candidates_into(
        &self,
        graph: &SceneGraph,
        ray: &Ray,
        max_distance: f32,
        scratch: &mut CullScratch,
        out_candidates: &mut Vec<usize>,
    ) {
        out_candidates.clear();
        if self.cull_nodes.is_empty() {
            return;
        }
        scratch.stack.clear();
        scratch.stack.push(0usize);

        while let Some(idx) = scratch.stack.pop() {
            let node = &self.cull_nodes[idx];
            match ray_sphere_intersect(ray.origin, ray.direction, node.center, node.radius) {
                Some(t) if t <= max_distance => {}
                _ => continue,
            }
            if let Some(q_idx) = node.leaf_query_index {
                let objs = &self.leaf_objects[q_idx];
                for (offset, obj) in objs.iter().enumerate() {
                    if let Some(t) = ray_sphere_intersect(
                        ray.origin,
                        ray.direction,
                        Vec3::new(obj.x, obj.y, obj.z),
                        obj.r,
                    ) {
                        if t <= max_distance {
                            let mesh_idx = self.leaf_mesh_indices[node.first_leaf + offset];
                            if let Some(node_id) = graph.node_for_mesh(mesh_idx) {
                                if !self.node_visible.get(node_id).copied().unwrap_or(true) {
                                    continue;
                                }
                            }
                            out_candidates.push(mesh_idx);
                        }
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

/// BVH-accelerated CPU ray-triangle object picking against `scene`, `graph`, and `bvh`.
pub fn pick_scene_ray(
    scene: &Scene,
    graph: &SceneGraph,
    bvh: &CullBvh,
    ray: &Ray,
) -> Option<RayHit> {
    let mut scratch = CullScratch::default();
    let mut candidates = Vec::new();
    bvh.collect_ray_candidates_into(graph, ray, f32::INFINITY, &mut scratch, &mut candidates);

    let mut best: Option<RayHit> = None;
    let mut best_dist = f32::INFINITY;

    for mesh_idx in candidates {
        let Some(mesh) = scene.meshes.get(mesh_idx) else {
            continue;
        };
        if mesh.vertices.len() < 3 {
            continue;
        }
        let Some(node_id) = graph.node_for_mesh(mesh_idx) else {
            continue;
        };
        // Hierarchical transforms come from the scene graph (parent chains), not the mesh's
        // own local matrix, so nested nodes pick correctly.
        let world = graph
            .node(node_id)
            .map(|n| n.world_transform)
            .unwrap_or_else(|| *mesh.matrix.borrow());
        if world.determinant().abs() < 1e-12 {
            continue;
        }
        let inv_world = world.inverse();
        let local_origin = inv_world.transform_point3(ray.origin);
        let local_dir = inv_world.transform_vector3(ray.direction);
        let local_dir_len = local_dir.length();
        if local_dir_len < 1e-8 {
            continue;
        }
        let local_dir_norm = local_dir / local_dir_len;

        let tri_count = if mesh.indices.is_empty() {
            mesh.vertices.len() / 3
        } else {
            mesh.indices.len() / 3
        };
        for t_idx in 0..tri_count {
            let (i0, i1, i2) = if mesh.indices.is_empty() {
                (t_idx * 3, t_idx * 3 + 1, t_idx * 3 + 2)
            } else {
                (
                    mesh.indices[t_idx * 3] as usize,
                    mesh.indices[t_idx * 3 + 1] as usize,
                    mesh.indices[t_idx * 3 + 2] as usize,
                )
            };
            let (Some(v0), Some(v1), Some(v2)) = (
                mesh.vertices.get(i0),
                mesh.vertices.get(i1),
                mesh.vertices.get(i2),
            ) else {
                continue;
            };
            if let Some((local_t, local_n)) = ray_triangle_intersect(
                local_origin,
                local_dir_norm,
                Vec3::from(v0.position),
                Vec3::from(v1.position),
                Vec3::from(v2.position),
            ) {
                let local_hit = local_origin + local_dir_norm * local_t;
                let world_hit = world.transform_point3(local_hit);
                let world_dist = world_hit.distance(ray.origin);
                if world_dist < best_dist && world_dist > 1e-6 {
                    let normal_mat = glam::Mat3::from_mat4(inv_world).transpose();
                    let world_n = (normal_mat * local_n).normalize_or_zero();
                    best_dist = world_dist;
                    best = Some(RayHit {
                        node_id,
                        mesh_index: mesh_idx,
                        distance: world_dist,
                        world_position: world_hit,
                        world_normal: world_n,
                    });
                }
            }
        }
    }

    best
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use super::*;
    use crate::common::{Material, Mesh, Vertex8f32};

    #[test]
    fn test_scene_graph_handles_singular_mesh_matrix_without_panicking() {
        let scene = Scene {
            materials: vec![Material::new("default", [1.0, 1.0, 1.0], "")],
            meshes: vec![Mesh {
                name: "flat".to_string(),
                vertices: vec![Vertex8f32::from_f64(0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)],
                indices: vec![0, 0, 0],
                lods: Vec::new(),
                material_index: 0,
                radius: 1.0,
                center: [0.0, 0.0, 0.0],
                matrix: RefCell::new(Mat4::from_scale(Vec3::new(1.0, 0.0, 1.0))),
            }],
            images: Vec::new(),
        };

        let mut graph = SceneGraph::from_scene(&scene);
        *scene.meshes[0].matrix.borrow_mut() =
            Mat4::from_scale(Vec3::ZERO) * Mat4::from_translation(Vec3::X);
        graph.sync_from_scene(&scene);
        let id = graph.node_for_mesh(0).unwrap();
        assert!(graph.world_bounding_sphere(id).radius.is_finite());
    }

    #[test]
    fn test_cull_bvh_empty_and_incremental_refit() {
        let empty = SceneGraph::new();
        let empty_bvh = CullBvh::build(&empty, 4);
        let view = Mat4::look_at_rh(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO, Vec3::Y);
        let proj = Mat4::perspective_rh_gl(45f32.to_radians(), 16.0 / 9.0, 0.1, 100.0);
        let frustum = Frustum::from_modelview_and_projection_2d(
            &view.to_cols_array_2d(),
            &proj.to_cols_array_2d(),
        );
        assert!(empty_bvh.collect_visible(&empty, &frustum).is_empty());

        let mut graph = SceneGraph::new();
        graph.add_mesh_node("a", 0, Vec3::ZERO, 1.0, Mat4::IDENTITY);
        graph.add_mesh_node(
            "b",
            1,
            Vec3::ZERO,
            1.0,
            Mat4::from_translation(Vec3::new(2.0, 0.0, 0.0)),
        );
        let mut bvh = CullBvh::build(&graph, 1);
        assert_eq!(bvh.collect_visible(&graph, &frustum).len(), 2);

        // Move mesh 0 far behind the camera; incremental refit should cull it without rebuild.
        let far = graph
            .sync_mesh_matrix(0, Mat4::from_translation(Vec3::new(0.0, 0.0, 50.0)))
            .unwrap();
        assert!(bvh.update_mesh_bounds(0, far));
        assert!(!bvh.is_dirty());
        let vis = bvh.collect_visible(&graph, &frustum);
        assert_eq!(vis, vec![1]);

        // Removing marks topology dirty; updating unknown mesh returns false and marks dirty.
        assert!(graph.remove_mesh_node(1).is_some());
        bvh.mark_dirty();
        assert!(bvh.is_dirty());
        let rebuilt = CullBvh::build(&graph, 1);
        assert!(!rebuilt.is_dirty());
        assert!(rebuilt.collect_visible(&graph, &frustum).is_empty());
    }

    #[test]
    fn test_scene_graph_per_frame_dirty_flags() {
        let mut graph = SceneGraph::new();
        let root = graph.add_root(SceneGraphNode::new("root"));
        let child = graph.add_child(root, SceneGraphNode::new("child"));
        let grandchild = graph.add_child(child, SceneGraphNode::new("grandchild"));

        // Attaching children under a root queues the hierarchy for the first frame.
        assert_eq!(graph.dirty_count(), 2);
        assert_eq!(graph.refresh_dirty_transforms(), 2);
        assert_eq!(graph.dirty_count(), 0);
        graph.set_local_translation(root, Vec3::new(1.0, 0.0, 0.0));
        assert_eq!(graph.dirty_count(), 1);
        assert!(graph.is_dirty(child) && graph.is_dirty(grandchild));

        // Refresh resolves the dirty subtree and clears the queue; the queue is
        // de-duplicated per mutated node, so only the queued root counts.
        assert_eq!(graph.refresh_dirty_transforms(), 1);
        assert_eq!(graph.dirty_count(), 0);
        assert!(!graph.is_dirty(root) && !graph.is_dirty(child));
        assert_eq!(graph.refresh_dirty_transforms(), 0);
        assert_eq!(
            graph.node(root).unwrap().world_transform.w_axis.truncate(),
            Vec3::new(1.0, 0.0, 0.0)
        );

        // Parent move propagates through the hierarchy to the grandchild's world matrix.
        graph.set_local_translation(child, Vec3::new(0.0, 2.0, 0.0));
        graph.refresh_dirty_transforms();
        let g_node = graph.node(grandchild).unwrap();
        assert_eq!(
            g_node.world_transform.w_axis.truncate(),
            Vec3::new(1.0, 2.0, 0.0)
        );

        // Hierarchy-level world sphere follows parented local bounds.
        graph.set_local_translation(grandchild, Vec3::new(0.0, 1.0, 0.0));
        graph.refresh_dirty_transforms();
        let sphere = graph.world_bounding_sphere(grandchild);
        assert!((sphere.center - Vec3::new(1.0, 3.0, 0.0)).length() < 1e-4);
    }

    #[test]
    fn test_hierarchy_visibility_propagation_culls_subtree() {
        let mut graph = SceneGraph::new();
        let root = graph.add_root(SceneGraphNode::new("root"));
        let branch = graph.add_child(root, SceneGraphNode::new("branch"));
        let leaf_a = graph.add_child(branch, SceneGraphNode::new("leaf_a"));
        let leaf_b = graph.add_child(branch, SceneGraphNode::new("leaf_b"));

        assert_eq!(graph.propagate_visibility(), 0);

        // Deep branch under the root for 3-level propagation.
        let deep_branch = graph.add_child(root, SceneGraphNode::new("deep_branch"));
        let deep_leaf = graph.add_child(deep_branch, SceneGraphNode::new("deep_leaf"));
        assert_eq!(graph.propagate_visibility(), 0);

        // Hiding the branch flips branch + its two leaves (3 nodes); root stays visible.
        graph.set_node_visible(branch, false);
        assert_eq!(graph.propagate_visibility(), 3);
        assert!(!graph.node(branch).unwrap().visible);
        assert!(!graph.node(leaf_a).unwrap().visible);
        assert!(!graph.node(leaf_b).unwrap().visible);
        assert!(graph.node(root).unwrap().visible);

        // Re-showing the branch restores branch + its two leaves.
        graph.set_node_visible(branch, true);
        assert_eq!(graph.propagate_visibility(), 3);
        assert!(graph.node(branch).unwrap().visible);
        assert!(graph.node(leaf_a).unwrap().visible);
        assert!(graph.node(leaf_b).unwrap().visible);

        // Hiding the root hides the entire hierarchy.
        graph.set_node_visible(root, false);
        assert_eq!(graph.propagate_visibility(), 6);
        assert!(!graph.node(branch).unwrap().visible);
        assert!(!graph.node(leaf_a).unwrap().visible);
        assert!(!graph.node(leaf_b).unwrap().visible);
        assert!(!graph.node(deep_branch).unwrap().visible);
        assert!(!graph.node(deep_leaf).unwrap().visible);
        assert!(!graph.node(root).unwrap().visible);

        graph.set_node_visible(root, true);
        assert_eq!(graph.propagate_visibility(), 6);
        assert!(graph.nodes().iter().all(|node| node.visible));
    }

    #[test]
    fn test_visibility_preserves_local_hidden_state() {
        let mut graph = SceneGraph::new();
        let root = graph.add_root(SceneGraphNode::new("root"));
        let mut initially_hidden_root = SceneGraphNode::new("initially_hidden_root");
        initially_hidden_root.visible = false;
        let initially_hidden_root = graph.add_root(initially_hidden_root);

        let mut mesh_node = SceneGraphNode::new("mesh");
        mesh_node.mesh_index = Some(0);
        let mesh = graph.add_child(root, mesh_node);

        let mut hidden_node = SceneGraphNode::new("locally_hidden");
        hidden_node.mesh_index = Some(1);
        hidden_node.visible = false;
        let locally_hidden = graph.add_child(root, hidden_node);

        graph.propagate_visibility();
        assert!(!graph.node(initially_hidden_root).unwrap().visible);
        assert!(graph.node(mesh).unwrap().visible);
        assert!(!graph.node(locally_hidden).unwrap().visible);

        graph.set_node_visible(root, false);
        graph.propagate_visibility();
        assert!(!graph.node(mesh).unwrap().visible);
        assert!(!graph.node(locally_hidden).unwrap().visible);

        graph.set_node_visible(root, true);
        graph.propagate_visibility();
        assert!(!graph.node(initially_hidden_root).unwrap().visible);
        assert!(graph.node(mesh).unwrap().visible);
        assert!(!graph.node(locally_hidden).unwrap().visible);
    }

    #[test]
    fn test_raycast_object_picking() {
        let make_quad = |name: &str, z: f32| Mesh {
            name: name.to_string(),
            vertices: vec![
                Vertex8f32::from_f64(-1.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0),
                Vertex8f32::from_f64(1.0, -1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0),
                Vertex8f32::from_f64(1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0),
                Vertex8f32::from_f64(-1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0),
            ],
            indices: vec![0, 1, 2, 0, 2, 3],
            material_index: 0,
            lods: Vec::new(),
            radius: 1.5,
            center: [0.0, 0.0, 0.0],
            matrix: RefCell::new(Mat4::from_translation(Vec3::new(0.0, 0.0, z))),
        };
        let scene = Scene {
            materials: vec![Material::new("default", [1.0, 1.0, 1.0], "")],
            meshes: vec![
                make_quad("far", -5.0),
                make_quad("near", -2.0),
                make_quad("behind", 5.0),
            ],
            images: Vec::new(),
        };
        let graph = SceneGraph::from_scene(&scene);
        let bvh = CullBvh::build(&graph, 2);

        let view = Mat4::look_at_rh(Vec3::ZERO, Vec3::NEG_Z, Vec3::Y);
        let proj = Mat4::perspective_rh_gl(45f32.to_radians(), 16.0 / 9.0, 0.1, 100.0);
        let center_ray =
            Ray::from_ndc(0.0, 0.0, &view.to_cols_array_2d(), &proj.to_cols_array_2d())
                .expect("center ray");
        let hit = pick_scene_ray(&scene, &graph, &bvh, &center_ray).expect("should hit near quad");
        assert_eq!(hit.mesh_index, 1);
        assert!((hit.world_position.z - (-2.0)).abs() < 1e-3);
        // Ray origin lies on the camera near plane (z = -0.1), so distance to z = -2.0 is 1.9.
        assert!((hit.distance - 1.9).abs() < 1e-3);

        let miss_ray = Ray::new(Vec3::ZERO, Vec3::new(0.0, 1.0, -0.1));
        assert!(pick_scene_ray(&scene, &graph, &bvh, &miss_ray).is_none());
    }
}
