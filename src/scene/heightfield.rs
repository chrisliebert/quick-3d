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
        let mut affected = 0usize;

        for row in 0..self.rows {
            let z = self.origin.z + row as f32 * self.z_spacing;
            for column in 0..self.columns {
                let x = self.origin.x + column as f32 * self.x_spacing;
                let dx = x - center_x;
                let dz = z - center_z;
                let distance = (dx * dx + dz * dz).sqrt();
                if distance > radius {
                    continue;
                }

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
        if Self::barycentric_height(points, x, z).is_none() {
            return None;
        }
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
