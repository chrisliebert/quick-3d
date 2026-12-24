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

/// Alpha/transparency mode for a `Material` (GH #6 / #22).
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize, Default)]
pub enum AlphaMode {
    #[default]
    Opaque,
    /// Alpha cutout test: discard fragments with alpha below the cutoff threshold.
    Mask(f32),
    /// Alpha blended transparent geometry drawn back-to-front after opaque geometry.
    Blend,
}

fn default_roughness_factor() -> f32 {
    0.85
}

fn default_opacity() -> f32 {
    1.0
}

fn default_uv_scale() -> [f32; 2] {
    [1.0, 1.0]
}

/// Material properties passed to shader programs (supports legacy diffuse and PBR + transparency).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Material {
    pub name: String,
    pub diffuse: [f32; 3],
    pub diffuse_texname: String,
    #[serde(default)]
    pub normal_texname: String,
    #[serde(default)]
    pub roughness_texname: String,
    #[serde(default)]
    pub metallic_texname: String,
    /// Scalar metallic factor in `[0.0, 1.0]`. Acts as a **multiplier** on the
    /// blue channel of `metallic_texname` when a metallic map is bound (so set
    /// this to `1.0` to use the texture values unattenuated). The OBJ/MTL
    /// loader defaults this to `1.0` when `map_Pm` is present without an
    /// explicit `Pm` value, and `0.0` otherwise.
    #[serde(default)]
    pub metallic_factor: f32,
    /// Scalar roughness factor in `[0.04, 1.0]`. Acts as a **multiplier** on the
    /// green channel of `roughness_texname` when a roughness map is bound.
    #[serde(default = "default_roughness_factor")]
    pub roughness_factor: f32,
    #[serde(default = "default_opacity")]
    pub opacity: f32,
    #[serde(default)]
    pub alpha_mode: AlphaMode,
    #[serde(default = "default_uv_scale")]
    pub uv_scale: [f32; 2],
    #[serde(default)]
    pub uv_offset: [f32; 2],
}

impl Material {
    /// Construct a material with legacy diffuse fields and sensible PBR/opaque defaults.
    pub fn new(
        name: impl Into<String>,
        diffuse: [f32; 3],
        diffuse_texname: impl Into<String>,
    ) -> Self {
        Self {
            name: name.into(),
            diffuse,
            diffuse_texname: diffuse_texname.into(),
            normal_texname: String::new(),
            roughness_texname: String::new(),
            metallic_texname: String::new(),
            metallic_factor: 0.0,
            roughness_factor: default_roughness_factor(),
            opacity: default_opacity(),
            alpha_mode: AlphaMode::Opaque,
            uv_scale: default_uv_scale(),
            uv_offset: [0.0, 0.0],
        }
    }
}

/// Tangent-enabled PBR vertex format uploaded to the GPU (`position`, `normal`, `texcoord`, `tangent`).
/// `tangent.xyz` is the unit tangent vector; `tangent.w` is bitangent handedness (`+1.0` or `-1.0`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize, Pod, Zeroable)]
pub struct VertexPbr {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub texcoord: [f32; 2],
    pub tangent: [f32; 4],
}

/// Generate orthogonalized tangent-space `VertexPbr` vertices from legacy `Vertex8f32` geometry.
pub fn generate_pbr_vertices(vertices: &[Vertex8f32], indices: &[u32]) -> Vec<VertexPbr> {
    let n = vertices.len();
    let mut tan1 = vec![Vec3::ZERO; n];
    let mut tan2 = vec![Vec3::ZERO; n];

    let tri_count = if indices.is_empty() {
        n / 3
    } else {
        indices.len() / 3
    };
    for t in 0..tri_count {
        let (i0, i1, i2) = if indices.is_empty() {
            (t * 3, t * 3 + 1, t * 3 + 2)
        } else {
            (
                indices[t * 3] as usize,
                indices[t * 3 + 1] as usize,
                indices[t * 3 + 2] as usize,
            )
        };
        if i0 >= n || i1 >= n || i2 >= n {
            continue;
        }
        let v0 = Vec3::from(vertices[i0].position);
        let v1 = Vec3::from(vertices[i1].position);
        let v2 = Vec3::from(vertices[i2].position);
        let w0 = vertices[i0].texcoord;
        let w1 = vertices[i1].texcoord;
        let w2 = vertices[i2].texcoord;

        let e1 = v1 - v0;
        let e2 = v2 - v0;
        let s1 = w1[0] - w0[0];
        let t1 = w1[1] - w0[1];
        let s2 = w2[0] - w0[0];
        let t2 = w2[1] - w0[1];

        let denom = s1 * t2 - s2 * t1;
        if denom.abs() < 1e-8 {
            continue;
        }
        let r = 1.0 / denom;
        let sdir = (e1 * t2 - e2 * t1) * r;
        let tdir = (e2 * s1 - e1 * s2) * r;
        if sdir.is_finite() && tdir.is_finite() {
            tan1[i0] += sdir;
            tan1[i1] += sdir;
            tan1[i2] += sdir;
            tan2[i0] += tdir;
            tan2[i1] += tdir;
            tan2[i2] += tdir;
        }
    }

    let mut out = Vec::with_capacity(n);
    for (i, v) in vertices.iter().enumerate() {
        let normal = Vec3::from(v.normal).normalize_or_zero();
        let norm_ref = if normal.length_squared() > 0.5 {
            normal
        } else {
            Vec3::Y
        };
        let t = tan1[i];
        let orth = t - norm_ref * norm_ref.dot(t);
        let (tangent_xyz, handedness) = if orth.length_squared() > 1e-8 {
            let dir = orth.normalize();
            let h = if norm_ref.cross(dir).dot(tan2[i]) < 0.0 {
                -1.0
            } else {
                1.0
            };
            (dir, h)
        } else {
            // Deterministic fallback perpendicular tangent when UVs are absent or degenerate.
            let axis = if norm_ref.y.abs() < 0.99 {
                Vec3::Y
            } else {
                Vec3::X
            };
            (axis.cross(norm_ref).normalize_or_zero(), 1.0)
        };
        out.push(VertexPbr {
            position: v.position,
            normal: v.normal,
            texcoord: v.texcoord,
            tangent: [tangent_xyz.x, tangent_xyz.y, tangent_xyz.z, handedness],
        });
    }
    out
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
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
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
        let offset =
            (v1.length_squared() * c23 + v2.length_squared() * c31 + v3.length_squared() * c12)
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
    let mut pts: Vec<Vec3> = vertices
        .iter()
        .filter(|v| v.position.iter().all(|c| c.is_finite()))
        .map(|v| Vec3::from(v.position))
        .collect();
    if pts.is_empty() {
        return BoundingSphere {
            center: Vec3::ZERO,
            radius: 0.0,
        };
    }
    if pts.len() == 1 {
        return BoundingSphere {
            center: pts[0],
            radius: 0.0,
        };
    }
    if pts.len() == 2 {
        return sphere_from_2(pts[0], pts[1]);
    }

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
    for &p in &pts {
        let d_sq = p.distance_squared(s.center);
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
        radius: (radius * max_axis_scale).max(0.0),
    }
}

#[cfg(test)]
pub(crate) mod test_serde {
    use std::fmt;

    use serde::de::{self, DeserializeSeed, IntoDeserializer, MapAccess, SeqAccess, Visitor};
    use serde::ser::{
        self, SerializeMap, SerializeSeq, SerializeStruct, SerializeTuple, SerializeTupleStruct,
    };
    use serde::{Deserialize, Serialize};

    #[derive(Clone, Debug, PartialEq)]
    pub enum Value {
        Bool(bool),
        I64(i64),
        U64(u64),
        F32(f32),
        F64(f64),
        Str(String),
        Bytes(Vec<u8>),
        Unit,
        Seq(Vec<Value>),
        Map(Vec<(String, Value)>),
    }

    #[derive(Clone, Debug)]
    pub struct CodecError(String);

    impl fmt::Display for CodecError {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str(&self.0)
        }
    }

    impl std::error::Error for CodecError {}

    impl ser::Error for CodecError {
        fn custom<T: fmt::Display>(msg: T) -> Self {
            CodecError(msg.to_string())
        }
    }

    impl de::Error for CodecError {
        fn custom<T: fmt::Display>(msg: T) -> Self {
            CodecError(msg.to_string())
        }
    }

    pub fn to_value<T: Serialize>(value: &T) -> Result<Value, CodecError> {
        value.serialize(ValueSerializer)
    }

    pub fn from_value<'de, T: Deserialize<'de>>(value: Value) -> Result<T, CodecError> {
        T::deserialize(value)
    }

    struct ValueSerializer;

    struct SeqBuilder(Vec<Value>);

    impl SerializeSeq for SeqBuilder {
        type Ok = Value;
        type Error = CodecError;

        fn serialize_element<T: ?Sized + Serialize>(
            &mut self,
            value: &T,
        ) -> Result<(), CodecError> {
            self.0.push(value.serialize(ValueSerializer)?);
            Ok(())
        }

        fn end(self) -> Result<Value, CodecError> {
            Ok(Value::Seq(self.0))
        }
    }

    impl SerializeTuple for SeqBuilder {
        type Ok = Value;
        type Error = CodecError;

        fn serialize_element<T: ?Sized + Serialize>(
            &mut self,
            value: &T,
        ) -> Result<(), CodecError> {
            self.0.push(value.serialize(ValueSerializer)?);
            Ok(())
        }

        fn end(self) -> Result<Value, CodecError> {
            Ok(Value::Seq(self.0))
        }
    }

    impl SerializeTupleStruct for SeqBuilder {
        type Ok = Value;
        type Error = CodecError;

        fn serialize_field<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), CodecError> {
            self.0.push(value.serialize(ValueSerializer)?);
            Ok(())
        }

        fn end(self) -> Result<Value, CodecError> {
            Ok(Value::Seq(self.0))
        }
    }

    struct StructBuilder(Vec<(String, Value)>);

    impl SerializeStruct for StructBuilder {
        type Ok = Value;
        type Error = CodecError;

        fn serialize_field<T: ?Sized + Serialize>(
            &mut self,
            key: &'static str,
            value: &T,
        ) -> Result<(), CodecError> {
            self.0
                .push((key.to_string(), value.serialize(ValueSerializer)?));
            Ok(())
        }

        fn end(self) -> Result<Value, CodecError> {
            Ok(Value::Map(self.0))
        }
    }

    struct MapBuilder {
        entries: Vec<(String, Value)>,
        pending_key: Option<String>,
    }

    impl SerializeMap for MapBuilder {
        type Ok = Value;
        type Error = CodecError;

        fn serialize_key<T: ?Sized + Serialize>(&mut self, key: &T) -> Result<(), CodecError> {
            match key.serialize(ValueSerializer)? {
                Value::Str(s) => {
                    self.pending_key = Some(s);
                    Ok(())
                }
                other => Err(ser::Error::custom(format!(
                    "expected string map key, got {:?}",
                    other
                ))),
            }
        }

        fn serialize_value<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), CodecError> {
            let key = self
                .pending_key
                .take()
                .ok_or_else(|| ser::Error::custom("serialize_value called before serialize_key"))?;
            self.entries.push((key, value.serialize(ValueSerializer)?));
            Ok(())
        }

        fn end(self) -> Result<Value, CodecError> {
            Ok(Value::Map(self.entries))
        }
    }

    impl ser::Serializer for ValueSerializer {
        type Ok = Value;
        type Error = CodecError;
        type SerializeSeq = SeqBuilder;
        type SerializeTuple = SeqBuilder;
        type SerializeTupleStruct = SeqBuilder;
        type SerializeTupleVariant = ser::Impossible<Value, CodecError>;
        type SerializeMap = MapBuilder;
        type SerializeStruct = StructBuilder;
        type SerializeStructVariant = ser::Impossible<Value, CodecError>;

        fn serialize_bool(self, v: bool) -> Result<Value, CodecError> {
            Ok(Value::Bool(v))
        }

        fn serialize_i8(self, v: i8) -> Result<Value, CodecError> {
            Ok(Value::I64(v as i64))
        }

        fn serialize_i16(self, v: i16) -> Result<Value, CodecError> {
            Ok(Value::I64(v as i64))
        }

        fn serialize_i32(self, v: i32) -> Result<Value, CodecError> {
            Ok(Value::I64(v as i64))
        }

        fn serialize_i64(self, v: i64) -> Result<Value, CodecError> {
            Ok(Value::I64(v))
        }

        fn serialize_u8(self, v: u8) -> Result<Value, CodecError> {
            Ok(Value::U64(v as u64))
        }

        fn serialize_u16(self, v: u16) -> Result<Value, CodecError> {
            Ok(Value::U64(v as u64))
        }

        fn serialize_u32(self, v: u32) -> Result<Value, CodecError> {
            Ok(Value::U64(v as u64))
        }

        fn serialize_u64(self, v: u64) -> Result<Value, CodecError> {
            Ok(Value::U64(v))
        }

        fn serialize_f32(self, v: f32) -> Result<Value, CodecError> {
            Ok(Value::F32(v))
        }

        fn serialize_f64(self, v: f64) -> Result<Value, CodecError> {
            Ok(Value::F64(v))
        }

        fn serialize_char(self, v: char) -> Result<Value, CodecError> {
            Ok(Value::Str(v.to_string()))
        }

        fn serialize_str(self, v: &str) -> Result<Value, CodecError> {
            Ok(Value::Str(v.to_string()))
        }

        fn serialize_bytes(self, v: &[u8]) -> Result<Value, CodecError> {
            Ok(Value::Bytes(v.to_vec()))
        }

        fn serialize_none(self) -> Result<Value, CodecError> {
            Ok(Value::Unit)
        }

        fn serialize_some<T: ?Sized + Serialize>(self, value: &T) -> Result<Value, CodecError> {
            value.serialize(self)
        }

        fn serialize_unit(self) -> Result<Value, CodecError> {
            Ok(Value::Unit)
        }

        fn serialize_unit_struct(self, _name: &'static str) -> Result<Value, CodecError> {
            Ok(Value::Unit)
        }

        fn serialize_unit_variant(
            self,
            _name: &'static str,
            _variant_index: u32,
            variant: &'static str,
        ) -> Result<Value, CodecError> {
            Ok(Value::Str(variant.to_string()))
        }

        fn serialize_newtype_struct<T: ?Sized + Serialize>(
            self,
            _name: &'static str,
            value: &T,
        ) -> Result<Value, CodecError> {
            value.serialize(self)
        }

        fn serialize_newtype_variant<T: ?Sized + Serialize>(
            self,
            _name: &'static str,
            _variant_index: u32,
            _variant: &'static str,
            _value: &T,
        ) -> Result<Value, CodecError> {
            Err(ser::Error::custom(
                "newtype variants unsupported in test codec",
            ))
        }

        fn serialize_seq(self, len: Option<usize>) -> Result<SeqBuilder, CodecError> {
            Ok(SeqBuilder(Vec::with_capacity(len.unwrap_or(0))))
        }

        fn serialize_tuple(self, len: usize) -> Result<SeqBuilder, CodecError> {
            Ok(SeqBuilder(Vec::with_capacity(len)))
        }

        fn serialize_tuple_struct(
            self,
            _name: &'static str,
            len: usize,
        ) -> Result<SeqBuilder, CodecError> {
            Ok(SeqBuilder(Vec::with_capacity(len)))
        }

        fn serialize_tuple_variant(
            self,
            _name: &'static str,
            _variant_index: u32,
            _variant: &'static str,
            _len: usize,
        ) -> Result<Self::SerializeTupleVariant, CodecError> {
            Err(ser::Error::custom(
                "tuple variants unsupported in test codec",
            ))
        }

        fn serialize_map(self, len: Option<usize>) -> Result<MapBuilder, CodecError> {
            Ok(MapBuilder {
                entries: Vec::with_capacity(len.unwrap_or(0)),
                pending_key: None,
            })
        }

        fn serialize_struct(
            self,
            _name: &'static str,
            len: usize,
        ) -> Result<StructBuilder, CodecError> {
            Ok(StructBuilder(Vec::with_capacity(len)))
        }

        fn serialize_struct_variant(
            self,
            _name: &'static str,
            _variant_index: u32,
            _variant: &'static str,
            _len: usize,
        ) -> Result<Self::SerializeStructVariant, CodecError> {
            Err(ser::Error::custom(
                "struct variants unsupported in test codec",
            ))
        }
    }

    struct VecSeqAccess {
        iter: std::vec::IntoIter<Value>,
    }

    impl<'de> SeqAccess<'de> for VecSeqAccess {
        type Error = CodecError;

        fn next_element_seed<T: DeserializeSeed<'de>>(
            &mut self,
            seed: T,
        ) -> Result<Option<T::Value>, CodecError> {
            match self.iter.next() {
                Some(v) => seed.deserialize(v).map(Some),
                None => Ok(None),
            }
        }

        fn size_hint(&self) -> Option<usize> {
            Some(self.iter.len())
        }
    }

    struct VecMapAccess {
        iter: std::vec::IntoIter<(String, Value)>,
        pending_value: Option<Value>,
    }

    impl<'de> MapAccess<'de> for VecMapAccess {
        type Error = CodecError;

        fn next_key_seed<K: DeserializeSeed<'de>>(
            &mut self,
            seed: K,
        ) -> Result<Option<K::Value>, CodecError> {
            match self.iter.next() {
                Some((k, v)) => {
                    self.pending_value = Some(v);
                    seed.deserialize(k.into_deserializer()).map(Some)
                }
                None => Ok(None),
            }
        }

        fn next_value_seed<V: DeserializeSeed<'de>>(
            &mut self,
            seed: V,
        ) -> Result<V::Value, CodecError> {
            let v = self
                .pending_value
                .take()
                .ok_or_else(|| de::Error::custom("next_value_seed called before next_key_seed"))?;
            seed.deserialize(v)
        }
    }

    impl<'de> de::Deserializer<'de> for Value {
        type Error = CodecError;

        fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, CodecError> {
            match self {
                Value::Bool(v) => visitor.visit_bool(v),
                Value::I64(v) => visitor.visit_i64(v),
                Value::U64(v) => visitor.visit_u64(v),
                Value::F32(v) => visitor.visit_f32(v),
                Value::F64(v) => visitor.visit_f64(v),
                Value::Str(v) => visitor.visit_string(v),
                Value::Bytes(v) => visitor.visit_byte_buf(v),
                Value::Unit => visitor.visit_unit(),
                Value::Seq(items) => visitor.visit_seq(VecSeqAccess {
                    iter: items.into_iter(),
                }),
                Value::Map(entries) => visitor.visit_map(VecMapAccess {
                    iter: entries.into_iter(),
                    pending_value: None,
                }),
            }
        }

        fn deserialize_option<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, CodecError> {
            match self {
                Value::Unit => visitor.visit_none(),
                other => visitor.visit_some(other),
            }
        }

        fn deserialize_newtype_struct<V: Visitor<'de>>(
            self,
            _name: &'static str,
            visitor: V,
        ) -> Result<V::Value, CodecError> {
            visitor.visit_newtype_struct(self)
        }

        fn deserialize_enum<V: Visitor<'de>>(
            self,
            _name: &'static str,
            _variants: &'static [&'static str],
            visitor: V,
        ) -> Result<V::Value, CodecError> {
            struct ValueEnumAccess {
                variant: String,
                value: Option<Value>,
            }
            impl<'de> de::EnumAccess<'de> for ValueEnumAccess {
                type Error = CodecError;
                type Variant = ValueVariantAccess;
                fn variant_seed<V2: DeserializeSeed<'de>>(
                    self,
                    seed: V2,
                ) -> Result<(V2::Value, Self::Variant), CodecError> {
                    let v = seed.deserialize(self.variant.into_deserializer())?;
                    Ok((v, ValueVariantAccess(self.value)))
                }
            }
            struct ValueVariantAccess(Option<Value>);
            impl<'de> de::VariantAccess<'de> for ValueVariantAccess {
                type Error = CodecError;
                fn unit_variant(self) -> Result<(), CodecError> {
                    Ok(())
                }
                fn newtype_variant_seed<T: DeserializeSeed<'de>>(
                    self,
                    seed: T,
                ) -> Result<T::Value, CodecError> {
                    let v = self
                        .0
                        .ok_or_else(|| de::Error::custom("missing newtype variant payload"))?;
                    seed.deserialize(v)
                }
                fn tuple_variant<V2: Visitor<'de>>(
                    self,
                    _len: usize,
                    _visitor: V2,
                ) -> Result<V2::Value, CodecError> {
                    Err(de::Error::custom(
                        "tuple variants unsupported in test codec",
                    ))
                }
                fn struct_variant<V2: Visitor<'de>>(
                    self,
                    _fields: &'static [&'static str],
                    _visitor: V2,
                ) -> Result<V2::Value, CodecError> {
                    Err(de::Error::custom(
                        "struct variants unsupported in test codec",
                    ))
                }
            }
            match self {
                Value::Str(s) => visitor.visit_enum(ValueEnumAccess {
                    variant: s,
                    value: None,
                }),
                Value::Map(mut entries) if entries.len() == 1 => {
                    let (k, v) = entries.pop().unwrap();
                    visitor.visit_enum(ValueEnumAccess {
                        variant: k,
                        value: Some(v),
                    })
                }
                other => Err(de::Error::custom(format!(
                    "expected string or single-entry map for enum, got {:?}",
                    other
                ))),
            }
        }

        serde::forward_to_deserialize_any! {
            bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
            bytes byte_buf unit unit_struct seq tuple tuple_struct map struct
            identifier ignored_any
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_serde::{from_value, to_value, Value};

    #[test]
    fn test_common_types_serde_roundtrip() {
        let vertex = Vertex8f32::from_f64(1.0, 2.0, 3.0, 0.0, 1.0, 0.0, 0.25, 0.75);
        let decoded_vertex: Vertex8f32 = from_value(to_value(&vertex).unwrap()).unwrap();
        assert_eq!(vertex, decoded_vertex);

        let material = Material::new("wood", [0.8, 0.5, 0.2], "wood.png");
        let decoded_material: Material = from_value(to_value(&material).unwrap()).unwrap();
        assert_eq!(material, decoded_material);
        assert_eq!(decoded_material.alpha_mode, AlphaMode::Opaque);
        assert!((decoded_material.opacity - 1.0).abs() < 1e-6);

        let verts = vec![
            Vertex8f32::from_f64(0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0),
            Vertex8f32::from_f64(1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0),
            Vertex8f32::from_f64(0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0),
        ];
        let pbr_verts = generate_pbr_vertices(&verts, &[0, 1, 2]);
        assert_eq!(pbr_verts.len(), 3);
        assert_eq!(std::mem::size_of::<VertexPbr>(), 48);
        assert!((pbr_verts[0].tangent[0] - 1.0).abs() < 1e-4);
        assert!(pbr_verts[0].tangent[3].abs() > 0.5);

        let image = ImageBlob {
            name: "wood.png".to_string(),
            image: vec![137, 80, 78, 71, 13, 10, 26, 10],
        };
        let decoded_image: ImageBlob = from_value(to_value(&image).unwrap()).unwrap();
        assert_eq!(image, decoded_image);

        let mesh = Mesh {
            name: "quad".to_string(),
            vertices: vec![vertex],
            indices: vec![0, 0, 0],
            material_index: 2,
            radius: 3.5,
            center: [1.0, 2.0, 3.0],
            matrix: RefCell::new(Mat4::from_translation(Vec3::new(4.0, 5.0, 6.0))),
        };
        let decoded_mesh: Mesh = from_value(to_value(&mesh).unwrap()).unwrap();
        assert_eq!(mesh, decoded_mesh);

        let sphere = BoundingSphere {
            center: Vec3::new(-1.5, 2.25, 3.75),
            radius: 4.5,
        };
        let decoded_sphere: BoundingSphere = from_value(to_value(&sphere).unwrap()).unwrap();
        assert_eq!(sphere, decoded_sphere);
    }

    #[test]
    fn test_mesh_serde_defaults_omitted_indices() {
        let mut mesh = Mesh {
            name: "legacy".to_string(),
            vertices: vec![Vertex8f32::from_f64(0.0, 1.0, 2.0, 0.0, 1.0, 0.0, 0.5, 0.5)],
            indices: vec![0],
            material_index: 0,
            radius: 1.0,
            center: [0.0, 1.0, 2.0],
            matrix: RefCell::new(Mat4::IDENTITY),
        };
        let Value::Map(mut entries) = to_value(&mesh).unwrap() else {
            panic!("expected struct map value");
        };
        entries.retain(|(k, _)| k != "indices");
        let decoded: Mesh = from_value(Value::Map(entries)).unwrap();
        mesh.indices.clear();
        assert_eq!(decoded, mesh);
    }

    #[test]
    fn test_calculate_bounding_sphere_ignores_non_finite_and_downscales() {
        let verts = [
            Vertex8f32::from_f64(-1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
            Vertex8f32::from_f64(f64::NAN, 100.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
            Vertex8f32::from_f64(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0),
            Vertex8f32::from_f64(0.0, f64::INFINITY, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
        ];
        let sphere = calculate_bounding_sphere(&verts);
        assert!(sphere.center.is_finite() && sphere.radius.is_finite());
        assert!((sphere.radius - 1.0).abs() < 1e-5);

        let scaled =
            transform_bounding_sphere(Mat4::from_scale(Vec3::splat(0.25)), Vec3::ZERO, 4.0);
        assert!((scaled.radius - 1.0).abs() < 1e-5);
    }
}
