// Copyright(C) 2026 Chris Liebert

use std::fmt;

use glam::{Mat4, Vec2, Vec3};

use crate::common::{calculate_bounding_sphere, Mesh, Vertex8f32};

#[derive(Clone, Debug, PartialEq)]
pub enum HeightfieldError {
    InvalidDimensions,
    InvalidSpacing,
    InvalidOrigin,
    InvalidSamples,
    SampleCount { expected: usize, actual: usize },
}

impl fmt::Display for HeightfieldError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDimensions => {
                write!(f, "heightfield requires at least 2 columns and 2 rows")
            }
            Self::InvalidSpacing => write!(f, "heightfield spacing must be finite and positive"),
            Self::InvalidOrigin => write!(f, "heightfield origin must be finite"),
            Self::InvalidSamples => write!(f, "heightfield samples must be finite"),
            Self::SampleCount { expected, actual } => {
                write!(
                    f,
                    "heightfield sample count is {actual}; expected {expected}"
                )
            }
        }
    }
}

impl std::error::Error for HeightfieldError {}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct HeightfieldRayHit {
    pub distance: f32,
    pub position: Vec3,
    pub normal: Vec3,
    pub column: usize,
    pub row: usize,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum HeightfieldBrushFalloff {
    Linear,
    Smooth,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Heightfield {
    columns: usize,
    rows: usize,
    x_spacing: f32,
    z_spacing: f32,
    origin: Vec3,
    samples: Vec<f32>,
}

impl Heightfield {
    pub fn new(
        columns: usize,
        rows: usize,
        x_spacing: f32,
        z_spacing: f32,
        origin: [f32; 3],
        samples: Vec<f32>,
    ) -> Result<Self, HeightfieldError> {
        if columns < 2 || rows < 2 {
            return Err(HeightfieldError::InvalidDimensions);
        }
        if !x_spacing.is_finite() || !z_spacing.is_finite() || x_spacing <= 0.0 || z_spacing <= 0.0
        {
            return Err(HeightfieldError::InvalidSpacing);
        }
        let origin = Vec3::from(origin);
        if !origin.is_finite() {
            return Err(HeightfieldError::InvalidOrigin);
        }
        let expected = columns
            .checked_mul(rows)
            .ok_or(HeightfieldError::InvalidDimensions)?;
        if samples.len() != expected {
            return Err(HeightfieldError::SampleCount {
                expected,
                actual: samples.len(),
            });
        }
        if samples.iter().any(|v| !v.is_finite()) {
            return Err(HeightfieldError::InvalidSamples);
        }
        Ok(Self {
            columns,
            rows,
            x_spacing,
            z_spacing,
            origin,
            samples,
        })
    }

    pub fn from_samples(
        columns: usize,
        rows: usize,
        spacing: [f32; 2],
        origin: [f32; 3],
        samples: Vec<f32>,
    ) -> Result<Self, HeightfieldError> {
        Self::new(columns, rows, spacing[0], spacing[1], origin, samples)
    }

    #[inline]
    pub fn columns(&self) -> usize {
        self.columns
    }

    #[inline]
    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn dimensions(&self) -> (usize, usize) {
        (self.columns, self.rows)
    }

    #[inline]
    pub fn spacing(&self) -> Vec2 {
        Vec2::new(self.x_spacing, self.z_spacing)
    }

    pub fn x_spacing(&self) -> f32 {
        self.x_spacing
    }

    pub fn z_spacing(&self) -> f32 {
        self.z_spacing
    }

    #[inline]
    pub fn origin(&self) -> Vec3 {
        self.origin
    }

    #[inline]
    pub fn samples(&self) -> &[f32] {
        &self.samples
    }

    pub fn sample(&self, row: usize, column: usize) -> Option<f32> {
        if row >= self.rows || column >= self.columns {
            return None;
        }
        Some(self.samples[row * self.columns + column])
    }

    pub fn set_sample(&mut self, row: usize, column: usize, height: f32) -> bool {
        if row >= self.rows || column >= self.columns || !height.is_finite() {
            return false;
        }
        self.samples[row * self.columns + column] = height;
        true
    }

    /// Apply a circular brush to samples around a world-space X/Z position.
    /// The default smooth falloff is `1 - smoothstep(0, 1, distance / radius)`.
    pub fn deform_brush(&mut self, center: [f32; 2], radius: f32, delta: f32) -> usize {
        self.deform_brush_with_falloff(center, radius, delta, HeightfieldBrushFalloff::Smooth)
    }

    pub fn apply_brush(&mut self, center: [f32; 2], radius: f32, delta: f32) -> usize {
        self.deform_brush(center, radius, delta)
    }

    pub fn deform_brush_with_falloff(
        &mut self,
        center: [f32; 2],
        radius: f32,
        delta: f32,
        falloff: HeightfieldBrushFalloff,
    ) -> usize {
        if !center[0].is_finite()
            || !center[1].is_finite()
            || !radius.is_finite()
            || radius <= 0.0
            || !delta.is_finite()
        {
            return 0;
        }

        let center_x = center[0];
        let center_z = center[1];
        let max_col_idx = self.columns - 1;
        let max_row_idx = self.rows - 1;
        let min_col_f = ((center_x - radius - self.origin.x) / self.x_spacing).floor();
        let max_col_f = ((center_x + radius - self.origin.x) / self.x_spacing).ceil();
        let min_row_f = ((center_z - radius - self.origin.z) / self.z_spacing).floor();
        let max_row_f = ((center_z + radius - self.origin.z) / self.z_spacing).ceil();
        if max_col_f < 0.0
            || max_row_f < 0.0
            || min_col_f > max_col_idx as f32
            || min_row_f > max_row_idx as f32
        {
            return 0;
        }
        let min_col = min_col_f.max(0.0).min(max_col_idx as f32) as usize;
        let max_col = max_col_f.max(0.0).min(max_col_idx as f32) as usize;
        let min_row = min_row_f.max(0.0).min(max_row_idx as f32) as usize;
        let max_row = max_row_f.max(0.0).min(max_row_idx as f32) as usize;
        let radius_sq = radius * radius;
        let mut affected = 0usize;

        for row in min_row..=max_row {
            let z = self.origin.z + row as f32 * self.z_spacing;
            let dz = z - center_z;
            let dz_sq = dz * dz;
            for column in min_col..=max_col {
                let x = self.origin.x + column as f32 * self.x_spacing;
                let dx = x - center_x;
                let dist_sq = dx * dx + dz_sq;
                if dist_sq > radius_sq {
                    continue;
                }
                let distance = dist_sq.sqrt();

                let normalized = if radius > f32::EPSILON {
                    (distance / radius).clamp(0.0, 1.0)
                } else {
                    1.0
                };
                let weight = match falloff {
                    HeightfieldBrushFalloff::Linear => 1.0 - normalized,
                    HeightfieldBrushFalloff::Smooth => {
                        let t = 1.0 - normalized;
                        t * t * (3.0 - 2.0 * t)
                    }
                };
                let index = row * self.columns + column;
                let new_height = self.samples[index] + delta * weight;
                if new_height.is_finite() {
                    self.samples[index] = new_height;
                    affected += 1;
                }
            }
        }
        affected
    }

    #[inline]
    pub fn position(&self, row: usize, column: usize) -> Option<Vec3> {
        self.sample(row, column).map(|height| {
            self.origin
                + Vec3::new(
                    column as f32 * self.x_spacing,
                    height,
                    row as f32 * self.z_spacing,
                )
        })
    }

    fn world_x_to_column(&self, x: f32) -> Option<(usize, f32)> {
        let local_x = (x - self.origin.x) / self.x_spacing;
        if !local_x.is_finite() || local_x < 0.0 || local_x > (self.columns - 1) as f32 {
            return None;
        }
        let column = local_x.floor().min((self.columns - 2) as f32) as usize;
        Some((column, local_x - column as f32))
    }

    fn world_z_to_row(&self, z: f32) -> Option<(usize, f32)> {
        let local_z = (z - self.origin.z) / self.z_spacing;
        if !local_z.is_finite() || local_z < 0.0 || local_z > (self.rows - 1) as f32 {
            return None;
        }
        let row = local_z.floor().min((self.rows - 2) as f32) as usize;
        Some((row, local_z - row as f32))
    }

    fn triangle_points(&self, row: usize, column: usize, split: usize) -> [Vec3; 3] {
        let tl = self.position(row, column).unwrap();
        let bl = self.position(row + 1, column).unwrap();
        let tr = self.position(row, column + 1).unwrap();
        let br = self.position(row + 1, column + 1).unwrap();
        if split == 0 {
            [tl, bl, tr]
        } else {
            [tr, bl, br]
        }
    }

    fn triangle_normal(points: [Vec3; 3]) -> Vec3 {
        (points[1] - points[0])
            .cross(points[2] - points[0])
            .normalize_or_zero()
    }

    fn barycentric_height(points: [Vec3; 3], x: f32, z: f32) -> Option<f32> {
        let p0 = Vec2::new(points[0].x, points[0].z);
        let p1 = Vec2::new(points[1].x, points[1].z);
        let p2 = Vec2::new(points[2].x, points[2].z);
        let p = Vec2::new(x, z);
        let v0 = p1 - p0;
        let v1 = p2 - p0;
        let v2 = p - p0;
        let d00 = v0.dot(v0);
        let d01 = v0.dot(v1);
        let d11 = v1.dot(v1);
        let d20 = v2.dot(v0);
        let d21 = v2.dot(v1);
        let denominator = d00 * d11 - d01 * d01;
        if denominator.abs() <= f32::EPSILON {
            return None;
        }
        let v = (d11 * d20 - d01 * d21) / denominator;
        let w = (d00 * d21 - d01 * d20) / denominator;
        let u = 1.0 - v - w;
        const EPS: f32 = 1e-5;
        if u >= -EPS && v >= -EPS && w >= -EPS {
            Some(u * points[0].y + v * points[1].y + w * points[2].y)
        } else {
            None
        }
    }

    pub fn height_at(&self, x: f32, z: f32) -> Option<f32> {
        let (column, fx) = self.world_x_to_column(x)?;
        let (row, fz) = self.world_z_to_row(z)?;
        let split = if fx + fz <= 1.0 { 0 } else { 1 };
        let points = self.triangle_points(row, column, split);
        Self::barycentric_height(points, x, z)
    }

    pub fn normal_at(&self, x: f32, z: f32) -> Option<Vec3> {
        let (column, fx) = self.world_x_to_column(x)?;
        let (row, fz) = self.world_z_to_row(z)?;
        let split = if fx + fz <= 1.0 { 0 } else { 1 };
        let points = self.triangle_points(row, column, split);
        Self::barycentric_height(points, x, z)?;
        Some(Self::triangle_normal(points))
    }

    pub fn height(&self, x: f32, z: f32) -> Option<f32> {
        self.height_at(x, z)
    }

    pub fn normal(&self, x: f32, z: f32) -> Option<Vec3> {
        self.normal_at(x, z)
    }

    pub fn bounds(&self) -> (Vec3, Vec3) {
        let mut min_y = f32::INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for &height in &self.samples {
            min_y = min_y.min(height);
            max_y = max_y.max(height);
        }
        (
            Vec3::new(self.origin.x, min_y + self.origin.y, self.origin.z),
            Vec3::new(
                self.origin.x + (self.columns - 1) as f32 * self.x_spacing,
                max_y + self.origin.y,
                self.origin.z + (self.rows - 1) as f32 * self.z_spacing,
            ),
        )
    }

    pub fn min_bounds(&self) -> Vec3 {
        self.bounds().0
    }

    pub fn max_bounds(&self) -> Vec3 {
        self.bounds().1
    }

    pub fn ray_hit(
        &self,
        ray_origin: Vec3,
        ray_direction: Vec3,
        max_distance: f32,
    ) -> Option<HeightfieldRayHit> {
        if !ray_origin.is_finite()
            || !ray_direction.is_finite()
            || ray_direction.length_squared() <= f32::EPSILON
            || !max_distance.is_finite()
            || max_distance < 0.0
        {
            return None;
        }
        let direction = ray_direction.normalize();
        let (min_b, max_b) = self.bounds();
        let pad = Vec3::splat(1e-5);
        if !ray_aabb_intersect(ray_origin, direction, min_b - pad, max_b + pad, max_distance) {
            return None;
        }
        let mut best: Option<HeightfieldRayHit> = None;
        for row in 0..self.rows - 1 {
            for column in 0..self.columns - 1 {
                for split in 0..2 {
                    let points = self.triangle_points(row, column, split);
                    if let Some((distance, normal)) =
                        ray_triangle_intersect(ray_origin, direction, points, max_distance)
                    {
                        let replace = best
                            .as_ref()
                            .map(|hit| distance < hit.distance)
                            .unwrap_or(true);
                        if replace {
                            best = Some(HeightfieldRayHit {
                                distance,
                                position: ray_origin + direction * distance,
                                normal,
                                column,
                                row,
                            });
                        }
                    }
                }
            }
        }
        best
    }

    pub fn raycast(
        &self,
        ray_origin: Vec3,
        ray_direction: Vec3,
        max_distance: f32,
    ) -> Option<HeightfieldRayHit> {
        self.ray_hit(ray_origin, ray_direction, max_distance)
    }

    pub fn to_mesh(&self) -> Mesh {
        let vertex_count = self.columns * self.rows;
        let mut vertices = Vec::with_capacity(vertex_count);
        let mut normals = vec![Vec3::ZERO; vertex_count];

        let mut indices = Vec::with_capacity((self.columns - 1) * (self.rows - 1) * 6);
        for row in 0..self.rows - 1 {
            for column in 0..self.columns - 1 {
                let tl = row * self.columns + column;
                let bl = (row + 1) * self.columns + column;
                let tr = row * self.columns + column + 1;
                let br = (row + 1) * self.columns + column + 1;
                indices.extend_from_slice(&[
                    tl as u32, bl as u32, tr as u32, tr as u32, bl as u32, br as u32,
                ]);
            }
        }

        for triangle in indices.chunks_exact(3) {
            let i0 = triangle[0] as usize;
            let i1 = triangle[1] as usize;
            let i2 = triangle[2] as usize;
            let p0 = self.position(i0 / self.columns, i0 % self.columns).unwrap();
            let p1 = self.position(i1 / self.columns, i1 % self.columns).unwrap();
            let p2 = self.position(i2 / self.columns, i2 % self.columns).unwrap();
            let normal = (p1 - p0).cross(p2 - p0);
            normals[i0] += normal;
            normals[i1] += normal;
            normals[i2] += normal;
        }

        for row in 0..self.rows {
            for column in 0..self.columns {
                let index = row * self.columns + column;
                let normal = normals[index].normalize_or_zero();
                vertices.push(Vertex8f32 {
                    position: self.position(row, column).unwrap().to_array(),
                    normal: if normal == Vec3::ZERO {
                        [0.0, 1.0, 0.0]
                    } else {
                        normal.to_array()
                    },
                    texcoord: [
                        column as f32 / (self.columns - 1) as f32,
                        row as f32 / (self.rows - 1) as f32,
                    ],
                });
            }
        }

        let sphere = calculate_bounding_sphere(&vertices);
        Mesh {
            name: "Heightfield".to_string(),
            vertices,
            indices,
            lods: Vec::new(),
            material_index: 0,
            radius: sphere.radius,
            center: sphere.center.to_array(),
            matrix: std::cell::RefCell::new(Mat4::IDENTITY),
        }
    }

    pub fn mesh(&self) -> Mesh {
        self.to_mesh()
    }

    /// Deform heights with a brush and immediately mark & refresh affected chunks in `quadtree` (`B-151`).
    pub fn deform_brush_tracking(
        &mut self,
        center: [f32; 2],
        radius: f32,
        delta: f32,
        falloff: HeightfieldBrushFalloff,
        quadtree: &mut TerrainQuadtree,
    ) -> (usize, Vec<TerrainChunkKey>) {
        let affected = self.deform_brush_with_falloff(center, radius, delta, falloff);
        if affected == 0 {
            return (0, Vec::new());
        }
        quadtree.mark_dirty_world_circle(self, center, radius);
        let refreshed = quadtree.refresh_dirty_chunks(self);
        (affected, refreshed)
    }

    /// Update a single sample and mark & refresh its containing chunk(s) in `quadtree` (`B-151`).
    pub fn set_sample_tracking(
        &mut self,
        row: usize,
        column: usize,
        height: f32,
        quadtree: &mut TerrainQuadtree,
    ) -> bool {
        if !self.set_sample(row, column, height) {
            return false;
        }
        quadtree.mark_dirty_rect(row, row, column, column);
        quadtree.refresh_dirty_chunks(self);
        true
    }
}

/// Configuration for quadtree/geomipmap terrain chunked LOD (`B-151`).
#[derive(Clone, Debug, PartialEq)]
pub struct TerrainLodConfig {
    /// Number of grid cells along each chunk edge (minimum 1).
    pub chunk_size: usize,
    /// Maximum LOD index (`0` = full resolution, `k` = step `1 << k`).
    pub max_lod: usize,
    /// World-space distance thresholds where LOD increases (`0->1`, `1->2`, ...).
    pub distance_thresholds: Vec<f32>,
    /// Vertical skirt depth appended below chunk edges to prevent T-junction cracks (`0.0` disables).
    pub skirt_depth: f32,
}

impl Default for TerrainLodConfig {
    fn default() -> Self {
        Self {
            chunk_size: 16,
            max_lod: 3,
            distance_thresholds: vec![64.0, 128.0, 256.0],
            skirt_depth: 2.0,
        }
    }
}

impl TerrainLodConfig {
    /// Select the LOD index for a chunk at world-space `distance` from the camera.
    pub fn lod_for_distance(&self, distance: f32) -> usize {
        if !distance.is_finite() || distance <= 0.0 || self.max_lod == 0 {
            return 0;
        }
        let mut lod = 0usize;
        for &threshold in &self.distance_thresholds {
            if distance >= threshold && lod < self.max_lod {
                lod += 1;
            } else {
                break;
            }
        }
        lod.min(self.max_lod)
    }

    fn effective_chunk_size(&self) -> usize {
        self.chunk_size.max(1)
    }
}

/// Grid coordinates identifying a terrain chunk (`B-151`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TerrainChunkKey {
    pub chunk_x: usize,
    pub chunk_z: usize,
}

/// Metadata and cached spatial bounds for one terrain LOD chunk (`B-151`).
#[derive(Clone, Debug, PartialEq)]
pub struct TerrainChunk {
    pub key: TerrainChunkKey,
    pub col_start: usize,
    pub col_end: usize,
    pub row_start: usize,
    pub row_end: usize,
    pub min_bounds: Vec3,
    pub max_bounds: Vec3,
    pub center: Vec3,
    pub radius: f32,
    pub lod: usize,
    pub dirty: bool,
}

impl TerrainChunk {
    /// Returns `true` if sample `(row, col)` belongs to this chunk (inclusive borders).
    pub fn contains_sample(&self, row: usize, col: usize) -> bool {
        row >= self.row_start
            && row <= self.row_end
            && col >= self.col_start
            && col <= self.col_end
    }

    /// Returns `true` if this chunk overlaps the inclusive sample rectangle.
    pub fn overlaps_rect(
        &self,
        min_row: usize,
        max_row: usize,
        min_col: usize,
        max_col: usize,
    ) -> bool {
        !(max_row < self.row_start
            || min_row > self.row_end
            || max_col < self.col_start
            || min_col > self.col_end)
    }

    /// Shortest distance from `point` to this chunk's axis-aligned bounding box.
    pub fn distance_to_point(&self, point: Vec3) -> f32 {
        let clamped = point.clamp(self.min_bounds, self.max_bounds);
        point.distance(clamped)
    }

    fn recompute_bounds(&mut self, heightfield: &Heightfield) {
        let mut min_y = f32::INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for row in self.row_start..=self.row_end {
            for col in self.col_start..=self.col_end {
                if let Some(h) = heightfield.sample(row, col) {
                    min_y = min_y.min(h);
                    max_y = max_y.max(h);
                }
            }
        }
        if !min_y.is_finite() {
            min_y = 0.0;
            max_y = 0.0;
        }
        let origin = heightfield.origin();
        self.min_bounds = Vec3::new(
            origin.x + self.col_start as f32 * heightfield.x_spacing(),
            origin.y + min_y,
            origin.z + self.row_start as f32 * heightfield.z_spacing(),
        );
        self.max_bounds = Vec3::new(
            origin.x + self.col_end as f32 * heightfield.x_spacing(),
            origin.y + max_y,
            origin.z + self.row_end as f32 * heightfield.z_spacing(),
        );
        self.center = (self.min_bounds + self.max_bounds) * 0.5;
        self.radius = ((self.max_bounds - self.min_bounds) * 0.5).length();
    }
}

/// Quadtree spatial node aggregating terrain chunk bounds (`B-151`).
#[derive(Clone, Debug, PartialEq)]
pub struct TerrainQuadtreeNode {
    pub min_bounds: Vec3,
    pub max_bounds: Vec3,
    pub chunk_indices: Vec<usize>,
    pub children: Option<Box<[TerrainQuadtreeNode; 4]>>,
}

/// Chunked terrain LOD quadtree with skirt crack prevention and `CullBvh` integration (`B-151`).
#[derive(Clone, Debug, PartialEq)]
pub struct TerrainQuadtree {
    pub config: TerrainLodConfig,
    pub chunks_x: usize,
    pub chunks_z: usize,
    pub chunks: Vec<TerrainChunk>,
    pub root: Option<TerrainQuadtreeNode>,
}

impl TerrainQuadtree {
    /// Partition `heightfield` into chunks according to `config` and build the quadtree.
    pub fn build(heightfield: &Heightfield, config: TerrainLodConfig) -> Self {
        let size = config.effective_chunk_size();
        let cells_x = heightfield.columns() - 1;
        let cells_z = heightfield.rows() - 1;
        let chunks_x = cells_x.div_ceil(size);
        let chunks_z = cells_z.div_ceil(size);

        let mut chunks = Vec::with_capacity(chunks_x * chunks_z);
        for cz in 0..chunks_z {
            let row_start = cz * size;
            let row_end = ((cz + 1) * size).min(cells_z);
            for cx in 0..chunks_x {
                let col_start = cx * size;
                let col_end = ((cx + 1) * size).min(cells_x);
                let mut chunk = TerrainChunk {
                    key: TerrainChunkKey {
                        chunk_x: cx,
                        chunk_z: cz,
                    },
                    col_start,
                    col_end,
                    row_start,
                    row_end,
                    min_bounds: Vec3::ZERO,
                    max_bounds: Vec3::ZERO,
                    center: Vec3::ZERO,
                    radius: 0.0,
                    lod: 0,
                    dirty: false,
                };
                chunk.recompute_bounds(heightfield);
                chunks.push(chunk);
            }
        }

        let root = if chunks.is_empty() {
            None
        } else {
            let indices: Vec<usize> = (0..chunks.len()).collect();
            Some(build_quadtree_node(&chunks, indices, 0, chunks_x, 0, chunks_z))
        };

        Self {
            config,
            chunks_x,
            chunks_z,
            chunks,
            root,
        }
    }

    /// Look up the chunk index for `(chunk_x, chunk_z)`.
    pub fn chunk_index(&self, chunk_x: usize, chunk_z: usize) -> Option<usize> {
        if chunk_x < self.chunks_x && chunk_z < self.chunks_z {
            Some(chunk_z * self.chunks_x + chunk_x)
        } else {
            None
        }
    }

    /// Borrow chunk `(chunk_x, chunk_z)`.
    pub fn chunk(&self, chunk_x: usize, chunk_z: usize) -> Option<&TerrainChunk> {
        self.chunks.get(self.chunk_index(chunk_x, chunk_z)?)
    }

    /// Update each chunk's active LOD based on distance from `camera_pos`.
    pub fn select_chunk_lods(&mut self, camera_pos: Vec3) -> Vec<(TerrainChunkKey, usize)> {
        let mut out = Vec::with_capacity(self.chunks.len());
        for chunk in &mut self.chunks {
            let dist = chunk.distance_to_point(camera_pos);
            let lod = self.config.lod_for_distance(dist);
            chunk.lod = lod;
            out.push((chunk.key, lod));
        }
        out
    }

    /// Mark all chunks overlapping the inclusive sample rectangle as dirty.
    pub fn mark_dirty_rect(
        &mut self,
        min_row: usize,
        max_row: usize,
        min_col: usize,
        max_col: usize,
    ) -> usize {
        let mut count = 0usize;
        for chunk in &mut self.chunks {
            if chunk.overlaps_rect(min_row, max_row, min_col, max_col) {
                chunk.dirty = true;
                count += 1;
            }
        }
        count
    }

    /// Mark all chunks overlapping a world-space X/Z brush circle as dirty.
    pub fn mark_dirty_world_circle(
        &mut self,
        heightfield: &Heightfield,
        center: [f32; 2],
        radius: f32,
    ) -> usize {
        if !center[0].is_finite() || !center[1].is_finite() || !radius.is_finite() || radius < 0.0 {
            return 0;
        }
        let origin = heightfield.origin();
        let max_col_idx = heightfield.columns() - 1;
        let max_row_idx = heightfield.rows() - 1;
        let min_col_f = ((center[0] - radius - origin.x) / heightfield.x_spacing()).floor();
        let max_col_f = ((center[0] + radius - origin.x) / heightfield.x_spacing()).ceil();
        let min_row_f = ((center[1] - radius - origin.z) / heightfield.z_spacing()).floor();
        let max_row_f = ((center[1] + radius - origin.z) / heightfield.z_spacing()).ceil();
        if max_col_f < 0.0
            || max_row_f < 0.0
            || min_col_f > max_col_idx as f32
            || min_row_f > max_row_idx as f32
        {
            return 0;
        }
        let min_col = min_col_f.max(0.0).min(max_col_idx as f32) as usize;
        let max_col = max_col_f.max(0.0).min(max_col_idx as f32) as usize;
        let min_row = min_row_f.max(0.0).min(max_row_idx as f32) as usize;
        let max_row = max_row_f.max(0.0).min(max_row_idx as f32) as usize;
        self.mark_dirty_rect(min_row, max_row, min_col, max_col)
    }

    /// Keys of chunks currently marked dirty.
    pub fn dirty_chunks(&self) -> Vec<TerrainChunkKey> {
        self.chunks
            .iter()
            .filter(|c| c.dirty)
            .map(|c| c.key)
            .collect()
    }

    /// Recompute bounds for dirty chunks, refresh quadtree node bounds, and clear dirty flags.
    pub fn refresh_dirty_chunks(&mut self, heightfield: &Heightfield) -> Vec<TerrainChunkKey> {
        let mut refreshed = Vec::new();
        for chunk in &mut self.chunks {
            if chunk.dirty {
                chunk.recompute_bounds(heightfield);
                chunk.dirty = false;
                refreshed.push(chunk.key);
            }
        }
        if !refreshed.is_empty() {
            if let Some(root) = self.root.as_mut() {
                refit_quadtree_node(root, &self.chunks);
            }
        }
        refreshed
    }

    /// Generate an indexed chunk mesh at `lod` with optional crack-preventing edge skirts.
    ///
    /// Chunk perimeter vertices are always preserved so adjacent chunks at
    /// differing LODs meet cleanly behind vertical drop skirts.
    pub fn build_chunk_mesh(
        &self,
        heightfield: &Heightfield,
        chunk_index: usize,
        lod: usize,
    ) -> Option<Mesh> {
        let chunk = self.chunks.get(chunk_index)?;
        let clamped_lod = lod.min(self.config.max_lod);
        let step = 1usize.checked_shl(clamped_lod.min(16) as u32).unwrap_or(1);

        let cols = sample_axis_coords(chunk.col_start, chunk.col_end, step);
        let rows = sample_axis_coords(chunk.row_start, chunk.row_end, step);
        let gw = cols.len();
        let gh = rows.len();
        if gw < 2 || gh < 2 {
            return None;
        }

        let inv_full_w = 1.0 / (heightfield.columns() - 1) as f32;
        let inv_full_h = 1.0 / (heightfield.rows() - 1) as f32;
        let base_vert_count = gw * gh;
        let mut vertices = Vec::with_capacity(base_vert_count + (gw + gh) * 2);
        let mut indices = Vec::with_capacity((gw - 1) * (gh - 1) * 6 + (gw + gh) * 12);

        for &r in &rows {
            for &c in &cols {
                let pos = heightfield.position(r, c).unwrap_or(Vec3::ZERO);
                let normal = estimate_sample_normal(heightfield, r, c);
                vertices.push(Vertex8f32 {
                    position: pos.to_array(),
                    normal: normal.to_array(),
                    texcoord: [c as f32 * inv_full_w, r as f32 * inv_full_h],
                });
            }
        }

        for r in 0..(gh - 1) {
            for c in 0..(gw - 1) {
                let tl = (r * gw + c) as u32;
                let bl = ((r + 1) * gw + c) as u32;
                let tr = (r * gw + c + 1) as u32;
                let br = ((r + 1) * gw + c + 1) as u32;
                indices.extend_from_slice(&[tl, bl, tr, tr, bl, br]);
            }
        }

        let skirt_depth = if self.config.skirt_depth.is_finite() {
            self.config.skirt_depth.max(0.0)
        } else {
            0.0
        };
        if skirt_depth > 0.0 {
            let append_skirt = |edge_indices: &[u32],
                                flip: bool,
                                verts: &mut Vec<Vertex8f32>,
                                idxs: &mut Vec<u32>| {
                if edge_indices.len() < 2 {
                    return;
                }
                let start = verts.len() as u32;
                for &vi in edge_indices {
                    let mut v = verts[vi as usize];
                    v.position[1] -= skirt_depth;
                    verts.push(v);
                }
                for i in 0..(edge_indices.len() - 1) {
                    let top0 = edge_indices[i];
                    let top1 = edge_indices[i + 1];
                    let bot0 = start + i as u32;
                    let bot1 = start + i as u32 + 1;
                    if flip {
                        idxs.extend_from_slice(&[top0, top1, bot0, top1, bot1, bot0]);
                    } else {
                        idxs.extend_from_slice(&[top0, bot0, top1, top1, bot0, bot1]);
                    }
                }
            };

            let top_edge: Vec<u32> = (0..gw).map(|c| c as u32).collect();
            let bottom_edge: Vec<u32> = (0..gw).map(|c| ((gh - 1) * gw + c) as u32).collect();
            let left_edge: Vec<u32> = (0..gh).map(|r| (r * gw) as u32).collect();
            let right_edge: Vec<u32> = (0..gh).map(|r| (r * gw + (gw - 1)) as u32).collect();

            append_skirt(&top_edge, true, &mut vertices, &mut indices);
            append_skirt(&bottom_edge, false, &mut vertices, &mut indices);
            append_skirt(&left_edge, false, &mut vertices, &mut indices);
            append_skirt(&right_edge, true, &mut vertices, &mut indices);
        }

        let sphere = calculate_bounding_sphere(&vertices);
        Some(Mesh {
            name: format!("TerrainChunk_{}_{}_L{}", chunk.key.chunk_x, chunk.key.chunk_z, clamped_lod),
            vertices,
            indices,
            lods: Vec::new(),
            material_index: 0,
            radius: sphere.radius,
            center: sphere.center.to_array(),
            matrix: std::cell::RefCell::new(Mat4::IDENTITY),
        })
    }

    /// Build a [`crate::scenegraph::SceneGraph`] + [`crate::scenegraph::CullBvh`]
    /// with one node per terrain chunk for frustum culling (`B-151`).
    pub fn build_cull_bvh(&self) -> (crate::scenegraph::SceneGraph, Vec<usize>, crate::scenegraph::CullBvh) {
        let mut graph = crate::scenegraph::SceneGraph::new();
        let root_id = graph.add_root(crate::scenegraph::SceneGraphNode::new("terrain_root"));
        let mut chunk_nodes = Vec::with_capacity(self.chunks.len());
        for (idx, chunk) in self.chunks.iter().enumerate() {
            let mut node = crate::scenegraph::SceneGraphNode::new(format!(
                "terrain_chunk_{}_{}",
                chunk.key.chunk_x, chunk.key.chunk_z
            ));
            node.mesh_index = Some(idx);
            node.local_center = chunk.center;
            node.local_radius = chunk.radius.max(0.01);
            chunk_nodes.push(graph.add_child(root_id, node));
        }
        graph.refresh_all_transforms();
        let bvh = crate::scenegraph::CullBvh::build(&graph, 2);
        (graph, chunk_nodes, bvh)
    }

    /// Synchronize updated chunk bounding spheres into an existing [`crate::scenegraph::SceneGraph`]
    /// (call after [`Self::refresh_dirty_chunks`] following brush deformation).
    pub fn sync_to_scene_graph(
        &self,
        graph: &mut crate::scenegraph::SceneGraph,
        chunk_nodes: &[usize],
    ) -> usize {
        let mut updated = 0usize;
        for (chunk_idx, chunk) in self.chunks.iter().enumerate() {
            let mesh_idx = chunk_nodes
                .get(chunk_idx)
                .and_then(|&node_id| graph.node(node_id))
                .and_then(|n| n.mesh_index)
                .unwrap_or(chunk_idx);
            let local_transform = graph
                .node_for_mesh(mesh_idx)
                .and_then(|id| graph.node(id))
                .map(|n| n.local_matrix())
                .unwrap_or(Mat4::IDENTITY);
            if graph
                .update_mesh_node(
                    mesh_idx,
                    chunk.center,
                    chunk.radius.max(0.01),
                    local_transform,
                )
                .is_some()
            {
                updated += 1;
            }
        }
        updated
    }

    /// Collect indices of chunks intersecting `frustum` using the quadtree hierarchy.
    pub fn collect_visible_chunks(
        &self,
        frustum: &frustum_query::frustum::Frustum,
    ) -> Vec<usize> {
        let mut out = Vec::new();
        if let Some(root) = self.root.as_ref() {
            collect_visible_quadtree_node(root, &self.chunks, frustum, &mut out);
        }
        out
    }
}

fn ray_aabb_intersect(
    origin: Vec3,
    direction: Vec3,
    min_b: Vec3,
    max_b: Vec3,
    max_distance: f32,
) -> bool {
    let mut tmin = 0.0f32;
    let mut tmax = max_distance;
    for axis in 0..3 {
        let o = origin[axis];
        let d = direction[axis];
        let lo = min_b[axis];
        let hi = max_b[axis];
        if d.abs() <= f32::EPSILON {
            if o < lo || o > hi {
                return false;
            }
        } else {
            let inv_d = 1.0 / d;
            let mut t0 = (lo - o) * inv_d;
            let mut t1 = (hi - o) * inv_d;
            if t0 > t1 {
                std::mem::swap(&mut t0, &mut t1);
            }
            tmin = tmin.max(t0);
            tmax = tmax.min(t1);
            if tmin > tmax {
                return false;
            }
        }
    }
    true
}

fn sample_axis_coords(start: usize, end: usize, step: usize) -> Vec<usize> {
    let mut coords = Vec::new();
    let s = step.max(1);
    let mut v = start;
    while v < end {
        coords.push(v);
        v = v.saturating_add(s);
    }
    coords.push(end);
    coords
}

fn estimate_sample_normal(heightfield: &Heightfield, row: usize, col: usize) -> Vec3 {
    let h_l = heightfield
        .sample(row, col.saturating_sub(1))
        .unwrap_or_else(|| heightfield.sample(row, col).unwrap_or(0.0));
    let h_r = heightfield
        .sample(row, (col + 1).min(heightfield.columns() - 1))
        .unwrap_or_else(|| heightfield.sample(row, col).unwrap_or(0.0));
    let h_d = heightfield
        .sample(row.saturating_sub(1), col)
        .unwrap_or_else(|| heightfield.sample(row, col).unwrap_or(0.0));
    let h_u = heightfield
        .sample((row + 1).min(heightfield.rows() - 1), col)
        .unwrap_or_else(|| heightfield.sample(row, col).unwrap_or(0.0));
    let dx = if col == 0 || col + 1 == heightfield.columns() {
        heightfield.x_spacing()
    } else {
        2.0 * heightfield.x_spacing()
    };
    let dz = if row == 0 || row + 1 == heightfield.rows() {
        heightfield.z_spacing()
    } else {
        2.0 * heightfield.z_spacing()
    };
    let n = Vec3::new((h_l - h_r) / dx, 1.0, (h_d - h_u) / dz);
    let norm = n.normalize_or_zero();
    if norm == Vec3::ZERO {
        Vec3::Y
    } else {
        norm
    }
}

fn compute_group_aabb(chunks: &[TerrainChunk], indices: &[usize]) -> (Vec3, Vec3) {
    let mut min_b = Vec3::splat(f32::INFINITY);
    let mut max_b = Vec3::splat(f32::NEG_INFINITY);
    for &i in indices {
        min_b = min_b.min(chunks[i].min_bounds);
        max_b = max_b.max(chunks[i].max_bounds);
    }
    (min_b, max_b)
}

fn build_quadtree_node(
    chunks: &[TerrainChunk],
    indices: Vec<usize>,
    x0: usize,
    x1: usize,
    z0: usize,
    z1: usize,
) -> TerrainQuadtreeNode {
    let (min_bounds, max_bounds) = compute_group_aabb(chunks, &indices);
    if indices.len() <= 1 || (x1 - x0 <= 1 && z1 - z0 <= 1) {
        return TerrainQuadtreeNode {
            min_bounds,
            max_bounds,
            chunk_indices: indices,
            children: None,
        };
    }
    let xm = x0 + (x1 - x0) / 2;
    let zm = z0 + (z1 - z0) / 2;
    let mut buckets: [Vec<usize>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    for idx in indices {
        let key = chunks[idx].key;
        let qx = usize::from(x1 - x0 > 1 && key.chunk_x >= xm);
        let qz = usize::from(z1 - z0 > 1 && key.chunk_z >= zm);
        buckets[qz * 2 + qx].push(idx);
    }
    let [b0, b1, b2, b3] = buckets;
    let bounds = [
        (x0, if x1 - x0 > 1 { xm } else { x1 }, z0, if z1 - z0 > 1 { zm } else { z1 }),
        (if x1 - x0 > 1 { xm } else { x0 }, x1, z0, if z1 - z0 > 1 { zm } else { z1 }),
        (x0, if x1 - x0 > 1 { xm } else { x1 }, if z1 - z0 > 1 { zm } else { z0 }, z1),
        (if x1 - x0 > 1 { xm } else { x0 }, x1, if z1 - z0 > 1 { zm } else { z0 }, z1),
    ];
    let make_child = |list: Vec<usize>, (cx0, cx1, cz0, cz1)| {
        if list.is_empty() {
            TerrainQuadtreeNode {
                min_bounds,
                max_bounds,
                chunk_indices: Vec::new(),
                children: None,
            }
        } else {
            build_quadtree_node(chunks, list, cx0, cx1, cz0, cz1)
        }
    };
    let children = Box::new([
        make_child(b0, bounds[0]),
        make_child(b1, bounds[1]),
        make_child(b2, bounds[2]),
        make_child(b3, bounds[3]),
    ]);
    TerrainQuadtreeNode {
        min_bounds,
        max_bounds,
        chunk_indices: Vec::new(),
        children: Some(children),
    }
}

fn refit_quadtree_node(node: &mut TerrainQuadtreeNode, chunks: &[TerrainChunk]) {
    if let Some(children) = node.children.as_mut() {
        let mut min_b = Vec3::splat(f32::INFINITY);
        let mut max_b = Vec3::splat(f32::NEG_INFINITY);
        for child in children.iter_mut() {
            if child.chunk_indices.is_empty() && child.children.is_none() {
                continue;
            }
            refit_quadtree_node(child, chunks);
            min_b = min_b.min(child.min_bounds);
            max_b = max_b.max(child.max_bounds);
        }
        if min_b.is_finite() {
            node.min_bounds = min_b;
            node.max_bounds = max_b;
        }
    } else if !node.chunk_indices.is_empty() {
        let (min_b, max_b) = compute_group_aabb(chunks, &node.chunk_indices);
        node.min_bounds = min_b;
        node.max_bounds = max_b;
    }
}

fn collect_visible_quadtree_node(
    node: &TerrainQuadtreeNode,
    chunks: &[TerrainChunk],
    frustum: &frustum_query::frustum::Frustum,
    out: &mut Vec<usize>,
) {
    if node.chunk_indices.is_empty() && node.children.is_none() {
        return;
    }
    let center = (node.min_bounds + node.max_bounds) * 0.5;
    let radius = ((node.max_bounds - node.min_bounds) * 0.5).length();
    if !frustum.sphere_intersecting(&center.x, &center.y, &center.z, &radius) {
        return;
    }
    if let Some(children) = node.children.as_ref() {
        for child in children.iter() {
            collect_visible_quadtree_node(child, chunks, frustum, out);
        }
    } else {
        for &idx in &node.chunk_indices {
            let chunk = &chunks[idx];
            if frustum.sphere_intersecting(
                &chunk.center.x,
                &chunk.center.y,
                &chunk.center.z,
                &chunk.radius,
            ) {
                out.push(idx);
            }
        }
    }
}

/// One material layer in a multi-layer terrain texture splat (`B-151`).
#[derive(Clone, Debug, PartialEq)]
pub struct TerrainSplatLayer {
    pub name: String,
    pub albedo_texname: String,
    pub normal_texname: String,
    pub roughness_texname: String,
    /// Linear RGB albedo fallback/tint when sampling on CPU or without textures.
    pub albedo: [f32; 3],
    /// Roughness fallback/multiplier in `[0.04, 1.0]`.
    pub roughness: f32,
    pub uv_scale: [f32; 2],
}

impl TerrainSplatLayer {
    /// Construct a splat layer with solid albedo/roughness fallbacks.
    pub fn new(name: impl Into<String>, albedo: [f32; 3], roughness: f32) -> Self {
        Self {
            name: name.into(),
            albedo_texname: String::new(),
            normal_texname: String::new(),
            roughness_texname: String::new(),
            albedo,
            roughness: if roughness.is_finite() {
                roughness.clamp(0.04, 1.0)
            } else {
                0.85
            },
            uv_scale: [1.0, 1.0],
        }
    }
}

/// Blended PBR surface attributes evaluated from a terrain splat (`B-151`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TerrainSplatSample {
    pub albedo: [f32; 3],
    pub normal: Vec3,
    pub roughness: f32,
}

/// Per-texel multi-layer texture splat weight map (`B-151`).
///
/// Stores `width * height * layer_count` row-major weights normalized per texel.
#[derive(Clone, Debug, PartialEq)]
pub struct TerrainSplatMap {
    pub width: usize,
    pub height: usize,
    pub layer_count: usize,
    pub weights: Vec<f32>,
}

impl TerrainSplatMap {
    /// Create and validate a splat weight map, normalizing every texel.
    pub fn new(
        width: usize,
        height: usize,
        layer_count: usize,
        mut weights: Vec<f32>,
    ) -> Result<Self, HeightfieldError> {
        if width == 0 || height == 0 || layer_count == 0 {
            return Err(HeightfieldError::InvalidDimensions);
        }
        let expected = width
            .checked_mul(height)
            .and_then(|v| v.checked_mul(layer_count))
            .ok_or(HeightfieldError::InvalidDimensions)?;
        if weights.len() != expected {
            return Err(HeightfieldError::SampleCount {
                expected,
                actual: weights.len(),
            });
        }
        if weights.iter().any(|w| !w.is_finite()) {
            return Err(HeightfieldError::InvalidSamples);
        }
        normalize_splat_buffer(&mut weights, layer_count);
        Ok(Self {
            width,
            height,
            layer_count,
            weights,
        })
    }

    /// Create a splat map initialized with uniform equal weights across layers.
    pub fn uniform(
        width: usize,
        height: usize,
        layer_count: usize,
    ) -> Result<Self, HeightfieldError> {
        if width == 0 || height == 0 || layer_count == 0 {
            return Err(HeightfieldError::InvalidDimensions);
        }
        let total = width
            .checked_mul(height)
            .and_then(|v| v.checked_mul(layer_count))
            .ok_or(HeightfieldError::InvalidDimensions)?;
        let w = 1.0 / layer_count as f32;
        Ok(Self {
            width,
            height,
            layer_count,
            weights: vec![w; total],
        })
    }

    /// Normalize all texels so each texel's layer weights sum to `1.0`.
    pub fn normalize(&mut self) {
        normalize_splat_buffer(&mut self.weights, self.layer_count);
    }

    /// Set and normalize the layer weights at texel `(row, col)`.
    pub fn set_weights(&mut self, row: usize, col: usize, layer_weights: &[f32]) -> bool {
        if row >= self.height || col >= self.width || layer_weights.len() != self.layer_count {
            return false;
        }
        let start = (row * self.width + col) * self.layer_count;
        let dst = &mut self.weights[start..start + self.layer_count];
        for (d, &w) in dst.iter_mut().zip(layer_weights.iter()) {
            *d = if w.is_finite() && w > 0.0 { w } else { 0.0 };
        }
        normalize_splat_slice(dst);
        true
    }

    /// Bilinearly sample normalized layer weights at UV coordinates in `[0.0, 1.0]`.
    pub fn sample_weights(&self, u: f32, v: f32) -> Vec<f32> {
        let cu = if u.is_finite() { u.clamp(0.0, 1.0) } else { 0.0 };
        let cv = if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 };
        let fx = cu * (self.width - 1) as f32;
        let fy = cv * (self.height - 1) as f32;
        let x0 = fx.floor() as usize;
        let y0 = fy.floor() as usize;
        let x1 = (x0 + 1).min(self.width - 1);
        let y1 = (y0 + 1).min(self.height - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;

        let texel = |r: usize, c: usize| -> &[f32] {
            let start = (r * self.width + c) * self.layer_count;
            &self.weights[start..start + self.layer_count]
        };
        let w00 = texel(y0, x0);
        let w10 = texel(y0, x1);
        let w01 = texel(y1, x0);
        let w11 = texel(y1, x1);

        let mut out = vec![0.0f32; self.layer_count];
        for l in 0..self.layer_count {
            let top = w00[l] + (w10[l] - w00[l]) * tx;
            let bot = w01[l] + (w11[l] - w01[l]) * tx;
            out[l] = top + (bot - top) * ty;
        }
        normalize_splat_slice(&mut out);
        out
    }

    /// Procedurally generate a normalized splat map from height bands and slope limits.
    pub fn generate_from_height_slope(
        heightfield: &Heightfield,
        layer_count: usize,
        height_ranges: &[(f32, f32)],
        slope_max: &[f32],
    ) -> Result<Self, HeightfieldError> {
        if layer_count == 0 {
            return Err(HeightfieldError::InvalidDimensions);
        }
        let width = heightfield.columns();
        let height = heightfield.rows();
        let total = width
            .checked_mul(height)
            .and_then(|n| n.checked_mul(layer_count))
            .ok_or(HeightfieldError::InvalidDimensions)?;
        let mut weights = vec![0.0f32; total];
        for row in 0..height {
            for col in 0..width {
                let h = heightfield.sample(row, col).unwrap_or(0.0);
                let n = estimate_sample_normal(heightfield, row, col);
                let slope = 1.0 - n.y.clamp(0.0, 1.0);
                let base = (row * width + col) * layer_count;
                for l in 0..layer_count {
                    let h_w = if let Some(&(lo, hi)) = height_ranges.get(l) {
                        let span = (hi - lo).max(1e-4);
                        let mid = (lo + hi) * 0.5;
                        let dist = (h - mid).abs() / (span * 0.5);
                        (1.0 - dist).clamp(0.0, 1.0)
                    } else {
                        1.0
                    };
                    let s_w = if let Some(&max_s) = slope_max.get(l) {
                        let limit = max_s.max(1e-4);
                        if slope <= limit {
                            1.0
                        } else {
                            (1.0 - (slope - limit) / limit).clamp(0.0, 1.0)
                        }
                    } else {
                        1.0
                    };
                    weights[base + l] = h_w * s_w;
                }
                normalize_splat_slice(&mut weights[base..base + layer_count]);
            }
        }
        Ok(Self {
            width,
            height,
            layer_count,
            weights,
        })
    }
}

fn normalize_splat_slice(slice: &mut [f32]) {
    let mut sum = 0.0f32;
    for w in slice.iter_mut() {
        if !w.is_finite() || *w < 0.0 {
            *w = 0.0;
        }
        sum += *w;
    }
    if sum > 1e-6 && sum.is_finite() {
        let inv = 1.0 / sum;
        for w in slice.iter_mut() {
            *w *= inv;
        }
    } else if let Some(first) = slice.first_mut() {
        *first = 1.0;
    }
}

fn normalize_splat_buffer(weights: &mut [f32], layer_count: usize) {
    if layer_count == 0 {
        return;
    }
    for slice in weights.chunks_exact_mut(layer_count) {
        normalize_splat_slice(slice);
    }
}

/// Pure CPU multi-layer terrain splat blender for albedo, normal, and roughness (`B-151`).
pub fn sample_splat_blend(
    weights: &[f32],
    layer_albedos: &[[f32; 3]],
    layer_normals: &[Vec3],
    layer_roughnesses: &[f32],
) -> TerrainSplatSample {
    let n = weights
        .len()
        .min(layer_albedos.len())
        .min(layer_normals.len())
        .min(layer_roughnesses.len());
    if n == 0 {
        return TerrainSplatSample {
            albedo: [0.5, 0.5, 0.5],
            normal: Vec3::Y,
            roughness: 0.85,
        };
    }
    let mut norm_w: Vec<f32> = weights[..n].to_vec();
    normalize_splat_slice(&mut norm_w);

    let mut albedo = [0.0f32; 3];
    let mut normal = Vec3::ZERO;
    let mut roughness = 0.0f32;
    for i in 0..n {
        let w = norm_w[i];
        albedo[0] += layer_albedos[i][0] * w;
        albedo[1] += layer_albedos[i][1] * w;
        albedo[2] += layer_albedos[i][2] * w;
        normal += layer_normals[i] * w;
        roughness += layer_roughnesses[i] * w;
    }
    let norm = normal.normalize_or_zero();
    TerrainSplatSample {
        albedo,
        normal: if norm == Vec3::ZERO { Vec3::Y } else { norm },
        roughness: if roughness.is_finite() {
            roughness.clamp(0.04, 1.0)
        } else {
            0.85
        },
    }
}

/// Convenience helper sampling `splat` at UV `(u, v)` and blending `layers`' fallback PBR values.
pub fn blend_splat_at(
    splat: &TerrainSplatMap,
    layers: &[TerrainSplatLayer],
    u: f32,
    v: f32,
) -> TerrainSplatSample {
    let weights = splat.sample_weights(u, v);
    let albedos: Vec<[f32; 3]> = layers.iter().map(|l| l.albedo).collect();
    let normals: Vec<Vec3> = vec![Vec3::Y; layers.len()];
    let roughnesses: Vec<f32> = layers.iter().map(|l| l.roughness).collect();
    sample_splat_blend(&weights, &albedos, &normals, &roughnesses)
}

fn ray_triangle_intersect(
    origin: Vec3,
    direction: Vec3,
    points: [Vec3; 3],
    max_distance: f32,
) -> Option<(f32, Vec3)> {
    const EPS: f32 = 1e-7;
    let edge1 = points[1] - points[0];
    let edge2 = points[2] - points[0];
    let h = direction.cross(edge2);
    let determinant = edge1.dot(h);
    if determinant.abs() < EPS {
        return None;
    }
    let inverse = 1.0 / determinant;
    let s = origin - points[0];
    let u = inverse * s.dot(h);
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = s.cross(edge1);
    let v = inverse * direction.dot(q);
    if v < -EPS || u + v > 1.0 + EPS {
        return None;
    }
    let distance = inverse * edge2.dot(q);
    if distance < 0.0 || distance > max_distance {
        return None;
    }
    let normal = Heightfield::triangle_normal(points);
    Some((distance, normal))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plane(samples: Vec<f32>) -> Heightfield {
        Heightfield::new(3, 3, 1.0, 1.0, [0.0, 0.0, 0.0], samples).unwrap()
    }

    #[test]
    fn validates_dimensions_spacing_origin_and_samples() {
        assert_eq!(
            Heightfield::new(1, 3, 1.0, 1.0, [0.0; 3], vec![0.0; 3]),
            Err(HeightfieldError::InvalidDimensions)
        );
        assert_eq!(
            Heightfield::new(3, 3, 0.0, 1.0, [0.0; 3], vec![0.0; 9]),
            Err(HeightfieldError::InvalidSpacing)
        );
        assert_eq!(
            Heightfield::new(3, 3, 1.0, 1.0, [f32::NAN; 3], vec![0.0; 9]),
            Err(HeightfieldError::InvalidOrigin)
        );
        assert_eq!(
            Heightfield::new(3, 3, 1.0, 1.0, [0.0; 3], vec![0.0; 8]),
            Err(HeightfieldError::SampleCount {
                expected: 9,
                actual: 8
            })
        );
    }

    #[test]
    fn generates_indexed_grid_and_bounds() {
        let heightfield = plane(vec![0.0, 1.0, 0.0, 1.0, 2.0, 1.0, 0.0, 1.0, 0.0]);
        let mesh = heightfield.mesh();
        assert_eq!(mesh.vertices.len(), 9);
        assert_eq!(mesh.indices.len(), 24);
        assert!(mesh.indices.iter().all(|&index| index < 9));
        let (min, max) = heightfield.bounds();
        assert_eq!(min, Vec3::new(0.0, 0.0, 0.0));
        assert_eq!(max, Vec3::new(2.0, 2.0, 2.0));
    }

    #[test]
    fn samples_positions_and_height_queries_match_triangles() {
        let heightfield = plane(vec![0.0, 1.0, 2.0, 1.0, 2.0, 3.0, 2.0, 3.0, 4.0]);
        assert_eq!(heightfield.sample(1, 1), Some(2.0));
        assert_eq!(heightfield.position(1, 1), Some(Vec3::new(1.0, 2.0, 1.0)));
        assert_eq!(heightfield.height_at(0.5, 0.5), Some(1.0));
        assert_eq!(heightfield.height_at(-0.1, 0.5), None);
        assert!(heightfield.normal_at(0.5, 0.5).unwrap().y > 0.0);
    }

    #[test]
    fn ray_hits_rendered_terrain_triangle() {
        let heightfield = plane(vec![0.0; 9]);
        let hit = heightfield
            .ray_hit(Vec3::new(0.5, 5.0, 0.5), Vec3::NEG_Y, 10.0)
            .unwrap();
        assert!((hit.distance - 5.0).abs() < 1e-5);
        assert_eq!(hit.position, Vec3::new(0.5, 0.0, 0.5));
        assert_eq!(hit.normal, Vec3::Y);
        assert_eq!((hit.row, hit.column), (0, 0));
    }

    #[test]
    fn smooth_brush_updates_samples_mesh_and_bounds() {
        let mut heightfield = plane(vec![0.0; 9]);
        let affected = heightfield.deform_brush([1.0, 1.0], 1.0, 2.0);

        assert_eq!(affected, 5);
        assert_eq!(heightfield.sample(1, 1), Some(2.0));
        assert_eq!(heightfield.sample(0, 1), Some(0.0));
        assert_eq!(heightfield.sample(0, 0), Some(0.0));

        let (min, max) = heightfield.bounds();
        assert_eq!(min, Vec3::new(0.0, 0.0, 0.0));
        assert_eq!(max, Vec3::new(2.0, 2.0, 2.0));

        let mesh = heightfield.mesh();
        assert_eq!(mesh.vertices.len(), 9);
        assert_eq!(mesh.indices.len(), 24);
        assert_eq!(mesh.vertices[4].position[1], 2.0);
        assert!(mesh.vertices[1].normal[1] > 0.0);
    }

    #[test]
    fn linear_brush_has_zero_outside_radius_and_accepts_negative_delta() {
        let mut heightfield = plane(vec![1.0; 9]);
        let affected = heightfield.deform_brush_with_falloff(
            [0.0, 0.0],
            1.0,
            -0.5,
            HeightfieldBrushFalloff::Linear,
        );

        assert_eq!(affected, 3);
        assert_eq!(heightfield.sample(0, 0), Some(0.5));
        assert_eq!(heightfield.sample(0, 1), Some(1.0));
        assert_eq!(heightfield.sample(1, 0), Some(1.0));
        assert_eq!(heightfield.sample(1, 1), Some(1.0));
        assert_eq!(heightfield.sample(0, 2), Some(1.0));

        let (min, max) = heightfield.bounds();
        assert_eq!(min, Vec3::new(0.0, 0.5, 0.0));
        assert_eq!(max, Vec3::new(2.0, 1.0, 2.0));
    }
}
