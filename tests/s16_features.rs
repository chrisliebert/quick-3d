// Copyright (C) 2016-2026 Chris Liebert
// This software is available under the "MIT License" see LICENSE
//
// B-149: headless integration tests for Sprint S16 features:
//   1. Dynamic light storage buffer (B-141): 128+ lights up to MAX_LIGHTS = 1024,
//      local shadow cap, and shader lightBuffer consistency.
//   2. Forward3D froxel culling (B-147): logarithmic Z slicing round-trip,
//      cluster indexing, cluster params, and froxel culling vs brute force on 128+ lights.
//   3. Clearcoat / Sheen / Transmission PBR material fields (B-142): defaults,
//      serde backward compatibility when omitted, and full round-trip.
//   4. Indirect draw command packing & GPU frustum culling (B-143): struct sizes,
//      validation, plane extraction, AABB derivation, compact vs in-place outputs.
//   5. Hi-Z occlusion culling (B-148): standard [0, 1] Vulkan MAX reduction,
//      odd-dimension edge coverage, occluder vs visible depth, safe fallbacks,
//      and CullBvh::collect_visible_with_hiz.
//   6. Rect / Tube area lights (B-155): octahedral round-trip, basis orthonormality,
//      culling radius expansion, and representative points on surface.
//   7. Clustered decals (B-156): struct layout, table lifecycle, projection,
//      alpha/multiply/additive blending, angle/edge fades, and froxel decal culling.
//   8. 3D LUT / Depth of Field / Motion Blur post-pass helpers (B-144): aliases,
//      HDR gating, identity LUT sampling, signed CoC, and camera velocity reprojection.

use std::fmt;
use std::mem::size_of;

use frustum_query::frustum::Frustum;
use glam::{Mat4, Quat, Vec3, Vec4};
use quick3d::camera::Camera;
use quick3d::common::{AlphaMode, Material, DEFAULT_IOR};
use quick3d::culling::{
    aabb_in_frustum_planes, build_indirect_draw_commands, build_indirect_draw_commands_inplace,
    compute_world_aabb_from_local_sphere, compute_world_aabb_from_sphere, cull_object_frustum,
    extract_frustum_planes_gl, hiz_build_pyramid_cpu, hiz_cull_aabb, hiz_is_occluded,
    hiz_mip_chain, hiz_mip_count, hiz_mip_dimensions, hiz_project_aabb_uv_z, hiz_sample_max,
    hiz_select_mip, pack_indirect_command, sphere_in_frustum_planes, validate_indirect_command,
    DrawIndexedIndirectCommand, GpuCullObject, GpuCullUniforms, GPU_CULL_FLAG_FORCE_VISIBLE,
    GPU_CULL_WORKGROUP_SIZE, HIZ_DEFAULT_DEPTH_BIAS,
};
use quick3d::forward_plus::{
    build_cluster_light_lists, cluster_count, cluster_grid_dims, cluster_index, cluster_params,
    cluster_z_bounds, cull_froxel_decals, cull_froxel_lights, depth_to_cluster_slice,
    froxel_frustum_planes, tile_coord, CLUSTER_WORKGROUP_DIM, MAX_CLUSTER_INDICES,
    MAX_DECALS_PER_CLUSTER, MAX_LIGHTS_PER_CLUSTER, Z_SLICES,
};
use quick3d::renderer::{
    compute_camera_velocity_uv, decode_octahedral_dir, encode_octahedral_dir,
    evaluate_circle_of_confusion, evaluate_decal_blend, generate_identity_lut_3d,
    is_post_pass_implemented, light_culling_radius, plan_post_passes, project_point_to_decal,
    rect_light_basis, rect_light_representative_points, sample_lut_3d,
    tube_light_representative_points, DecalBlendMode, DecalDesc, DecalId, DecalTable,
    DecalUniforms, DepthOfFieldConfig, Light, LightTable, LightType, LightUniforms, LutConfig,
    MotionBlurConfig, PassNode, PostPass, DEFAULT_DECAL_CAPACITY, DEFAULT_LIGHT_CAPACITY,
    DEFAULT_LUT_SIZE, MAX_DECALS, MAX_LIGHTS, MAX_LOCAL_SHADOW_LIGHTS,
};
use quick3d::scene::Scene;
use quick3d::scenegraph::{CullBvh, CullScratch, SceneGraph};
use serde::de::{self, DeserializeSeed, IntoDeserializer, MapAccess, SeqAccess, Visitor};
use serde::ser::{
    self, SerializeMap, SerializeSeq, SerializeStruct, SerializeTuple, SerializeTupleStruct,
};
use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------
// Minimal in-memory serde value codec (mirrors tests/s15_features.rs)
// ---------------------------------------------------------------------------

mod serde_value {
    use super::*;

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
        fn serialize_element<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<(), CodecError> {
            self.0.push(v.serialize(ValueSerializer)?);
            Ok(())
        }
        fn end(self) -> Result<Value, CodecError> {
            Ok(Value::Seq(self.0))
        }
    }

    impl SerializeTuple for SeqBuilder {
        type Ok = Value;
        type Error = CodecError;
        fn serialize_element<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<(), CodecError> {
            self.0.push(v.serialize(ValueSerializer)?);
            Ok(())
        }
        fn end(self) -> Result<Value, CodecError> {
            Ok(Value::Seq(self.0))
        }
    }

    impl SerializeTupleStruct for SeqBuilder {
        type Ok = Value;
        type Error = CodecError;
        fn serialize_field<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<(), CodecError> {
            self.0.push(v.serialize(ValueSerializer)?);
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
                    "expected string map key, got {other:?}"
                ))),
            }
        }
        fn serialize_value<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), CodecError> {
            let key = self
                .pending_key
                .take()
                .ok_or_else(|| ser::Error::custom("serialize_value before serialize_key"))?;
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
        fn serialize_some<T: ?Sized + Serialize>(self, v: &T) -> Result<Value, CodecError> {
            v.serialize(self)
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
            v: &T,
        ) -> Result<Value, CodecError> {
            v.serialize(self)
        }
        fn serialize_newtype_variant<T: ?Sized + Serialize>(
            self,
            _name: &'static str,
            _variant_index: u32,
            _variant: &'static str,
            _value: &T,
        ) -> Result<Value, CodecError> {
            Err(ser::Error::custom("newtype variants unsupported"))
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
            Err(ser::Error::custom("tuple variants unsupported"))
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
            Err(ser::Error::custom("struct variants unsupported"))
        }
    }

    struct VecSeqAccess(std::vec::IntoIter<Value>);
    impl<'de> SeqAccess<'de> for VecSeqAccess {
        type Error = CodecError;
        fn next_element_seed<T: DeserializeSeed<'de>>(
            &mut self,
            seed: T,
        ) -> Result<Option<T::Value>, CodecError> {
            self.0.next().map(|v| seed.deserialize(v)).transpose()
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
                .ok_or_else(|| de::Error::custom("next_value_seed before next_key_seed"))?;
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
                Value::Seq(items) => visitor.visit_seq(VecSeqAccess(items.into_iter())),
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
            struct EnumAccessImpl {
                variant: String,
                value: Option<Value>,
            }
            impl<'de> de::EnumAccess<'de> for EnumAccessImpl {
                type Error = CodecError;
                type Variant = VariantAccessImpl;
                fn variant_seed<V2: DeserializeSeed<'de>>(
                    self,
                    seed: V2,
                ) -> Result<(V2::Value, Self::Variant), CodecError> {
                    let v = seed.deserialize(self.variant.into_deserializer())?;
                    Ok((v, VariantAccessImpl(self.value)))
                }
            }
            struct VariantAccessImpl(Option<Value>);
            impl<'de> de::VariantAccess<'de> for VariantAccessImpl {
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
                    Err(de::Error::custom("tuple variants unsupported"))
                }
                fn struct_variant<V2: Visitor<'de>>(
                    self,
                    _fields: &'static [&'static str],
                    _visitor: V2,
                ) -> Result<V2::Value, CodecError> {
                    Err(de::Error::custom("struct variants unsupported"))
                }
            }
            match self {
                Value::Str(s) => visitor.visit_enum(EnumAccessImpl {
                    variant: s,
                    value: None,
                }),
                Value::Map(mut entries) if entries.len() == 1 => {
                    let (k, v) = entries.pop().unwrap();
                    visitor.visit_enum(EnumAccessImpl {
                        variant: k,
                        value: Some(v),
                    })
                }
                other => Err(de::Error::custom(format!(
                    "expected string or single-entry map for enum, got {other:?}"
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

// ---------------------------------------------------------------------------
// Shared math helpers
// ---------------------------------------------------------------------------

fn vulkan_clip_matrix() -> Mat4 {
    Mat4::from_cols(
        Vec4::X,
        -Vec4::Y,
        Vec4::new(0.0, 0.0, 0.5, 0.0),
        Vec4::new(0.0, 0.0, 0.5, 1.0),
    )
}

fn view_proj_vk(camera: &Camera) -> Mat4 {
    vulkan_clip_matrix()
        * Mat4::from_cols_array_2d(&camera.projection_matrix)
        * Mat4::from_cols_array_2d(&camera.modelview_matrix)
}

fn inv_view_proj(camera: &Camera) -> [[f32; 4]; 4] {
    view_proj_vk(camera).inverse().to_cols_array_2d()
}

fn assert_vec3_close(actual: Vec3, expected: Vec3, eps: f32) {
    assert!(
        (actual - expected).length() <= eps,
        "expected {expected:?}, got {actual:?} (eps={eps})"
    );
}

fn shader_source(name: &str) -> String {
    let path = format!("{}/shaders/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("failed to read {path}: {e}"))
}

// ---------------------------------------------------------------------------
// 1. Dynamic lights storage buffer (B-141)
// ---------------------------------------------------------------------------

#[test]
fn dynamic_light_table_supports_128_plus_up_to_max_lights() {
    assert_eq!(DEFAULT_LIGHT_CAPACITY, 128);
    assert_eq!(MAX_LIGHTS, 1024);
    assert_eq!(MAX_LOCAL_SHADOW_LIGHTS, 16);
    assert_eq!(size_of::<LightUniforms>(), 64);

    // Table initialized above default capacity holds 200 lights cleanly.
    let mut table = LightTable::with_capacity(200);
    assert_eq!(table.capacity(), 200);
    for i in 0..200 {
        let light = Light::point(Vec3::new(i as f32, 1.0, -5.0), [1.0, 0.8, 0.6], 2.0, 4.0);
        assert_eq!(table.add(light), Some(i));
    }
    assert_eq!(table.len(), 200);
    assert!(table.add(Light::default()).is_none());

    // Removing and re-adding reuses the freed slot deterministically.
    assert!(table.remove(137));
    assert_eq!(table.len(), 199);
    assert_eq!(
        table.add(Light::point(Vec3::new(-9.0, 0.0, 0.0), [0.2; 3], 1.5, 6.0)),
        Some(137)
    );
    assert!(table.set_transform(137, Vec3::new(3.0, 4.0, 5.0), Vec3::NEG_Y));
    assert_eq!(table.get(137).unwrap().position, Vec3::new(3.0, 4.0, 5.0));

    // Packing into a smaller buffer truncates cleanly without panicking.
    let mut small_out = vec![LightUniforms::default(); 128];
    assert_eq!(table.pack(&mut small_out), 128);

    // Full 1,024-light capacity pack check.
    let mut full = LightTable::with_capacity(MAX_LIGHTS);
    for i in 0..MAX_LIGHTS {
        assert_eq!(
            full.add(Light::point(
                Vec3::new((i % 32) as f32, 0.0, -((i / 32) as f32)),
                [1.0; 3],
                1.0,
                5.0,
            )),
            Some(i)
        );
    }
    assert!(full.add(Light::default()).is_none());
    let mut packed = vec![LightUniforms::default(); MAX_LIGHTS];
    assert_eq!(full.pack(&mut packed), MAX_LIGHTS);
    assert!(packed.iter().all(|u| u.position[3] == 5.0));

    // Shader reads from the dynamic lightBuffer SSBO and clamps to MAX_LIGHTS.
    let frag = shader_source("vulkan.frag");
    assert!(frag.contains("float range = lightBuffer.lights[i].position.w;"));
    assert!(frag.contains(&format!("clamp(int(ubo.lightParams.y), 0, {MAX_LIGHTS})")));
}

// ---------------------------------------------------------------------------
// 2. Forward3D froxel culling vs brute force (B-147)
// ---------------------------------------------------------------------------

#[test]
fn forward3d_froxel_slicing_and_culling_matches_brute_force() {
    assert_eq!(Z_SLICES, 16);
    assert_eq!(MAX_LIGHTS_PER_CLUSTER, 128);
    assert_eq!(MAX_CLUSTER_INDICES, 1 << 20);
    assert_eq!(CLUSTER_WORKGROUP_DIM, 4);

    let width = 320u32;
    let height = 192u32;
    let near = 0.1f32;
    let far = 120.0f32;

    let (gx, gy, gz) = cluster_grid_dims(width, height);
    assert_eq!((gx, gy, gz), (20, 12, Z_SLICES));
    assert_eq!(cluster_count(width, height), (gx * gy * gz) as usize);

    // Bijection check on flattened cluster index.
    let mut seen = vec![false; cluster_count(width, height)];
    for tz in 0..gz {
        for ty in 0..gy {
            for tx in 0..gx {
                let idx = cluster_index(tx, ty, tz, gx, gy);
                assert!(!seen[idx], "duplicate cluster index {idx}");
                seen[idx] = true;
            }
        }
    }
    assert!(seen.into_iter().all(|v| v));

    // Logarithmic Z slicing continuity, monotonicity, and geometric-midpoint round-trip.
    let params = cluster_params(near, far);
    assert!((params[0] - near).abs() < 1e-6);
    assert!((params[1] - far).abs() < 1e-5);
    assert_eq!(params[2], Z_SLICES as f32);
    assert!((params[3] - (Z_SLICES as f32 / (far / near).ln())).abs() < 1e-5);

    let mut prev_far = near;
    for s in 0..Z_SLICES {
        let (zn, zf) = cluster_z_bounds(s, near, far, Z_SLICES);
        assert!((zn - prev_far).abs() < 1e-4);
        assert!(zf > zn);
        let geo_mid = (zn * zf).sqrt();
        assert_eq!(depth_to_cluster_slice(geo_mid, near, far, Z_SLICES), s);
        prev_far = zf;
    }
    assert!((prev_far - far).abs() < 1e-3);
    assert_eq!(depth_to_cluster_slice(-5.0, near, far, Z_SLICES), 0);
    assert_eq!(
        depth_to_cluster_slice(far * 4.0, near, far, Z_SLICES),
        Z_SLICES - 1
    );

    // Camera looking down -Z from origin.
    let camera = Camera::look_at(width as f32, height as f32, Vec3::ZERO, Vec3::NEG_Z);
    let view = camera.modelview_matrix;
    let inv = inv_view_proj(&camera);
    let view_mat = Mat4::from_cols_array_2d(&view);

    // Populate 150 mixed lights (point, spot, rect, tube, behind-camera, zero-range).
    let mut table = LightTable::with_capacity(200);
    for i in 0..146 {
        let x = ((i % 10) as f32 - 4.5) * 3.0;
        let y = (((i / 10) % 5) as f32 - 2.0) * 2.5;
        let z = -1.5 - ((i as f32 * 0.7) % 85.0);
        let light = match i % 4 {
            0 => Light::point(Vec3::new(x, y, z), [1.0; 3], 1.0, 2.5),
            1 => Light::spot(
                Vec3::new(x, y, z),
                [1.0, 0.8, 0.5],
                2.0,
                3.0,
                Vec3::NEG_Y,
                0.3,
                0.6,
            ),
            2 => Light::rect(
                Vec3::new(x, y, z),
                [0.9; 3],
                1.5,
                2.0,
                Vec3::NEG_Z,
                Vec3::X,
                1.2,
                0.8,
            ),
            _ => Light::tube(
                Vec3::new(x, y, z),
                [0.7, 0.9, 1.0],
                1.5,
                2.0,
                Vec3::X,
                1.4,
                0.25,
            ),
        };
        table.add(light).unwrap();
    }
    // Behind camera and disabled lights must never appear in any froxel.
    let behind_idx = table
        .add(Light::point(Vec3::new(0.0, 0.0, 30.0), [1.0; 3], 1.0, 2.0))
        .unwrap();
    let zero_range_idx = table
        .add(Light::point(Vec3::new(0.0, 0.0, -10.0), [1.0; 3], 1.0, 0.0))
        .unwrap();
    let mut lights = vec![LightUniforms::default(); table.len()];
    let count = table.pack(&mut lights);
    assert_eq!(count, 148);

    // Compare froxel culling against independent brute-force plane-sphere test across sampled cells.
    let mut total_hits = 0usize;
    for tz in [0, 2, 5, 9, 12, 15] {
        let (slice_near, slice_far) = cluster_z_bounds(tz, near, far, Z_SLICES);
        for ty in [0, 5, 11] {
            for tx in [0, 10, 19] {
                let planes =
                    froxel_frustum_planes(tx, ty, tz, width, height, near, far, &view, &inv);
                assert_eq!(planes[4], [0.0, 0.0, -1.0, -slice_near]);
                assert_eq!(planes[5], [0.0, 0.0, 1.0, slice_far]);
                for p in &planes {
                    let nlen = Vec3::new(p[0], p[1], p[2]).length();
                    assert!((nlen - 1.0).abs() < 1e-4, "non-unit plane normal {p:?}");
                }

                let got = cull_froxel_lights(
                    tx, ty, tz, width, height, near, far, &view, &inv, &lights, count,
                );
                let mut expected = Vec::new();
                for (i, l) in lights.iter().take(count).enumerate() {
                    let r = light_culling_radius(l);
                    if r <= 0.0 {
                        continue;
                    }
                    let c = view_mat.transform_point3(Vec3::new(
                        l.position[0],
                        l.position[1],
                        l.position[2],
                    ));
                    if planes
                        .iter()
                        .all(|p| p[0] * c.x + p[1] * c.y + p[2] * c.z + p[3] >= -r)
                    {
                        expected.push(i);
                        if expected.len() >= MAX_LIGHTS_PER_CLUSTER {
                            break;
                        }
                    }
                }
                assert_eq!(got, expected, "mismatch at froxel ({tx}, {ty}, {tz})");
                assert!(!got.contains(&behind_idx));
                assert!(!got.contains(&zero_range_idx));
                total_hits += got.len();
            }
        }
    }
    assert!(total_hits > 0, "expected non-empty froxel light coverage");

    // Compact list packing matches per-froxel queries.
    let (grid, indices) =
        build_cluster_light_lists(width, height, near, far, &view, &inv, &lights, count);
    assert_eq!(grid.len(), cluster_count(width, height));
    assert_eq!(indices[0] as usize, indices.len() - 1);
    let (cx, cy) = tile_coord(width as f32 * 0.5, height as f32 * 0.5);
    let cz = depth_to_cluster_slice(10.0, near, far, Z_SLICES);
    let expected_center =
        cull_froxel_lights(cx, cy, cz, width, height, near, far, &view, &inv, &lights, count);
    let [offset, len] = grid[cluster_index(cx, cy, cz, gx, gy)];
    let packed_slice: Vec<usize> = indices[(1 + offset as usize)..(1 + offset as usize + len as usize)]
        .iter()
        .map(|&v| v as usize)
        .collect();
    assert_eq!(packed_slice, expected_center);

    // Per-cluster cap: 150 overlapping lights must clamp at MAX_LIGHTS_PER_CLUSTER (128).
    let overlapping = vec![
        Light::point(Vec3::new(0.0, 0.0, -10.0), [1.0; 3], 1.0, 5.0).uniforms();
        150
    ];
    let capped = cull_froxel_lights(
        cx,
        cy,
        cz,
        width,
        height,
        near,
        far,
        &view,
        &inv,
        &overlapping,
        overlapping.len(),
    );
    assert_eq!(capped.len(), MAX_LIGHTS_PER_CLUSTER);
    assert_eq!(capped, (0..MAX_LIGHTS_PER_CLUSTER).collect::<Vec<_>>());
}

// ---------------------------------------------------------------------------
// 3. Clearcoat / Sheen / Transmission serde compat & round-trip (B-142)
// ---------------------------------------------------------------------------

#[test]
fn material_clearcoat_sheen_transmission_serde_compat_and_roundtrip() {
    assert_eq!(DEFAULT_IOR, 1.5);

    let defaults = Material::new("Legacy", [0.8, 0.7, 0.6], "albedo.png");
    assert_eq!(defaults.clearcoat_factor, 0.0);
    assert_eq!(defaults.clearcoat_roughness, 0.0);
    assert!(defaults.clearcoat_normal_texname.is_empty());
    assert_eq!(defaults.sheen_color, [0.0, 0.0, 0.0]);
    assert_eq!(defaults.sheen_roughness, 0.0);
    assert_eq!(defaults.transmission_factor, 0.0);
    assert_eq!(defaults.ior, DEFAULT_IOR);

    // Omit all S16 fields to simulate pre-S16 serialized scenes.
    let encoded = serde_value::to_value(&defaults).expect("serialize default material");
    let serde_value::Value::Map(entries) = encoded else {
        panic!("expected map value for Material");
    };
    let s16_keys = [
        "clearcoat_factor",
        "clearcoat_roughness",
        "clearcoat_normal_texname",
        "sheen_color",
        "sheen_roughness",
        "transmission_factor",
        "ior",
    ];
    let stripped: Vec<_> = entries
        .into_iter()
        .filter(|(k, _)| !s16_keys.contains(&k.as_str()))
        .collect();
    let decoded_legacy: Material =
        serde_value::from_value(serde_value::Value::Map(stripped)).expect("deserialize legacy");
    assert_eq!(decoded_legacy, defaults);
    assert_eq!(decoded_legacy.ior, 1.5);

    // Full round-trip with non-default values.
    let mut rich = Material::new("CarPaintGlass", [0.1, 0.3, 0.9], "base.png");
    rich.alpha_mode = AlphaMode::Blend;
    rich.clearcoat_factor = 0.85;
    rich.clearcoat_roughness = 0.08;
    rich.clearcoat_normal_texname = "cc_normal.png".to_string();
    rich.sheen_color = [0.6, 0.4, 0.2];
    rich.sheen_roughness = 0.55;
    rich.transmission_factor = 0.72;
    rich.ior = 1.33;

    let rich_val = serde_value::to_value(&rich).expect("serialize rich material");
    let roundtrip: Material = serde_value::from_value(rich_val).expect("deserialize rich");
    assert_eq!(roundtrip, rich);
}

// ---------------------------------------------------------------------------
// 4. Indirect draw command packing & GPU frustum culling (B-143)
// ---------------------------------------------------------------------------

#[test]
fn indirect_draw_command_packing_and_frustum_culling() {
    assert_eq!(GPU_CULL_WORKGROUP_SIZE, 64);
    assert_eq!(size_of::<DrawIndexedIndirectCommand>(), 20);
    assert_eq!(size_of::<GpuCullObject>(), 80);
    assert_eq!(size_of::<GpuCullUniforms>(), 192);

    let valid = pack_indirect_command(36, 2, 12, -4, 7);
    assert!(validate_indirect_command(&valid));
    assert_eq!(
        valid,
        DrawIndexedIndirectCommand {
            index_count: 36,
            instance_count: 2,
            first_index: 12,
            vertex_offset: -4,
            first_instance: 7,
        }
    );
    assert!(!validate_indirect_command(&pack_indirect_command(0, 1, 0, 0, 0)));
    assert!(!validate_indirect_command(&pack_indirect_command(36, 0, 0, 0, 0)));

    let camera = Camera::look_at(800.0, 600.0, Vec3::new(0.0, 0.0, 10.0), Vec3::ZERO);
    let vp_gl = Mat4::from_cols_array_2d(&camera.projection_matrix)
        * Mat4::from_cols_array_2d(&camera.modelview_matrix);
    let planes = extract_frustum_planes_gl(&vp_gl);
    for p in &planes {
        let len = Vec3::new(p[0], p[1], p[2]).length();
        assert!((len - 1.0).abs() < 1e-4, "plane normal not unit length: {p:?}");
    }

    assert!(sphere_in_frustum_planes(&planes, Vec3::ZERO, 1.0));
    assert!(!sphere_in_frustum_planes(&planes, Vec3::new(0.0, 0.0, 50.0), 1.0));
    assert!(!sphere_in_frustum_planes(&planes, Vec3::new(100.0, 0.0, 0.0), 1.0));

    let (bmin, bmax) = compute_world_aabb_from_sphere(Vec3::new(1.0, 2.0, 3.0), -2.0);
    assert_eq!(bmin, Vec3::new(1.0, 2.0, 3.0));
    assert_eq!(bmax, Vec3::new(1.0, 2.0, 3.0));

    let model = Mat4::from_scale_rotation_translation(
        Vec3::new(2.0, 5.0, 3.0),
        Quat::IDENTITY,
        Vec3::new(10.0, -4.0, 0.0),
    );
    let (wmin, wmax, wcenter, wradius) =
        compute_world_aabb_from_local_sphere(&model, Vec3::new(1.0, 0.0, 0.0), 2.0);
    assert_vec3_close(wcenter, Vec3::new(12.0, -4.0, 0.0), 1e-5);
    assert!((wradius - 10.0).abs() < 1e-5, "max scale 5 * radius 2 = 10");
    assert_vec3_close(wmin, wcenter - Vec3::splat(10.0), 1e-5);
    assert_vec3_close(wmax, wcenter + Vec3::splat(10.0), 1e-5);
    assert!(aabb_in_frustum_planes(&planes, Vec3::splat(-1.0), Vec3::splat(1.0)));
    assert!(!aabb_in_frustum_planes(
        &planes,
        Vec3::new(-1.0, -1.0, 30.0),
        Vec3::new(1.0, 1.0, 32.0)
    ));

    let make_obj = |center: Vec3, radius: f32, cmd: DrawIndexedIndirectCommand, flags: u32| {
        let (amin, amax) = compute_world_aabb_from_sphere(center, radius);
        GpuCullObject {
            sphere_center_radius: [center.x, center.y, center.z, radius],
            aabb_min: [amin.x, amin.y, amin.z, 0.0],
            aabb_max: [amax.x, amax.y, amax.z, 0.0],
            draw_cmd: cmd,
            batch_id: 0,
            batch_offset: 0,
            flags,
        }
    };

    let objs = [
        make_obj(Vec3::ZERO, 1.5, pack_indirect_command(12, 1, 0, 0, 0), 0),
        make_obj(
            Vec3::new(0.0, 0.0, 100.0),
            1.0,
            pack_indirect_command(24, 1, 12, 0, 1),
            0,
        ),
        make_obj(
            Vec3::new(0.0, 0.0, 100.0),
            1.0,
            pack_indirect_command(36, 3, 36, 0, 2),
            GPU_CULL_FLAG_FORCE_VISIBLE,
        ),
        make_obj(Vec3::ZERO, 1.0, pack_indirect_command(0, 1, 0, 0, 3), 0),
    ];

    assert!(cull_object_frustum(&objs[0], &planes));
    assert!(!cull_object_frustum(&objs[1], &planes));
    assert!(cull_object_frustum(&objs[2], &planes));

    let compact = build_indirect_draw_commands(&objs, &planes);
    assert_eq!(compact, vec![objs[0].draw_cmd, objs[2].draw_cmd]);

    let inplace = build_indirect_draw_commands_inplace(&objs, &planes);
    assert_eq!(inplace.len(), objs.len());
    assert_eq!(inplace[0].instance_count, 1);
    assert_eq!(inplace[1].instance_count, 0);
    assert_eq!(inplace[2].instance_count, 3);
    assert_eq!(inplace[3].index_count, 0);
}

// ---------------------------------------------------------------------------
// 5. Hi-Z occlusion culling (B-148)
// ---------------------------------------------------------------------------

#[test]
fn hiz_pyramid_max_reduction_odd_edges_and_bvh_culling() {
    assert_eq!(hiz_mip_count(1, 1), 1);
    assert_eq!(hiz_mip_count(0, 0), 1);
    assert_eq!(hiz_mip_dimensions(5, 3, 0), (5, 3));
    assert_eq!(hiz_mip_dimensions(5, 3, 1), (2, 1));
    assert_eq!(hiz_mip_dimensions(5, 3, 2), (1, 1));
    assert_eq!(hiz_mip_chain(5, 3), vec![(5, 3), (2, 1), (1, 1)]);
    assert_eq!(hiz_mip_chain(8, 4), vec![(8, 4), (4, 2), (2, 1), (1, 1)]);

    // Undersized depth buffer returns empty pyramid safely.
    assert!(hiz_build_pyramid_cpu(&[0.5; 4], 4, 4).is_empty());

    // Odd-dimension MAX reduction must not miss far-right column or bottom row texels.
    let mut odd_depth = vec![0.2f32; 5 * 3];
    odd_depth[2 * 5 + 4] = 0.91; // bottom-right corner texel (x=4, y=2)
    let odd_pyr = hiz_build_pyramid_cpu(&odd_depth, 5, 3);
    assert_eq!(odd_pyr.len(), 3);
    assert!((odd_pyr[1][1] - 0.91).abs() < 1e-6);
    assert!((odd_pyr[2][0] - 0.91).abs() < 1e-6);

    // Standard Vulkan [0, 1] depth occlusion predicate & edge safety.
    assert!(hiz_is_occluded(0.6, 0.3, HIZ_DEFAULT_DEPTH_BIAS));
    assert!(!hiz_is_occluded(0.3, 0.6, HIZ_DEFAULT_DEPTH_BIAS));
    assert!(!hiz_is_occluded(0.3, 0.3, HIZ_DEFAULT_DEPTH_BIAS));
    assert!(!hiz_is_occluded(f32::NAN, 0.3, HIZ_DEFAULT_DEPTH_BIAS));
    assert!(!hiz_is_occluded(0.5, f32::INFINITY, HIZ_DEFAULT_DEPTH_BIAS));
    assert!(hiz_is_occluded(0.3001, 0.3, -1.0)); // negative bias clamped to 0

    // Close occluder vs visible foreground vs hole (MAX keeps 1.0 -> visible).
    let w = 16u32;
    let h = 16u32;
    let camera = Camera::look_at(w as f32, h as f32, Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO);
    let vp_vk = view_proj_vk(&camera);

    let (uv_min, uv_max, z_mid) =
        hiz_project_aabb_uv_z(&vp_vk, Vec3::splat(-0.5), Vec3::splat(0.5))
            .expect("in-front AABB should project");
    assert!(uv_min[0] >= 0.0 && uv_max[0] <= 1.0);
    assert!(uv_min[1] >= 0.0 && uv_max[1] <= 1.0);
    assert!(z_mid > 0.0 && z_mid < 1.0);

    // AABB behind the camera conservatively returns None / false (never culled).
    assert!(
        hiz_project_aabb_uv_z(&vp_vk, Vec3::new(-1.0, -1.0, 8.0), Vec3::new(1.0, 1.0, 12.0))
            .is_none()
    );

    let mip = hiz_select_mip(uv_min, uv_max, w, h, hiz_mip_count(w, h));
    assert!(mip < hiz_mip_count(w, h));

    // Solid close wall at depth z_mid * 0.5 occludes the AABB at z_mid.
    let close_pyr = hiz_build_pyramid_cpu(&vec![(z_mid * 0.5).max(0.05); (w * h) as usize], w, h);
    assert!(hiz_sample_max(&close_pyr, w, h, uv_min, uv_max, mip) < z_mid);
    assert!(hiz_cull_aabb(
        &vp_vk,
        &close_pyr,
        w,
        h,
        Vec3::splat(-0.5),
        Vec3::splat(0.5),
        HIZ_DEFAULT_DEPTH_BIAS
    ));

    // Far clear depth (1.0) leaves the AABB visible.
    let far_pyr = hiz_build_pyramid_cpu(&vec![1.0; (w * h) as usize], w, h);
    assert!(!hiz_cull_aabb(
        &vp_vk,
        &far_pyr,
        w,
        h,
        Vec3::splat(-0.5),
        Vec3::splat(0.5),
        HIZ_DEFAULT_DEPTH_BIAS
    ));
    // Empty pyramid or zero dimensions safely keep object visible.
    assert!(!hiz_cull_aabb(&vp_vk, &[], w, h, Vec3::splat(-0.5), Vec3::splat(0.5), 1e-4));
    assert!(!hiz_cull_aabb(&vp_vk, &close_pyr, 0, h, Vec3::splat(-0.5), Vec3::splat(0.5), 1e-4));
    assert!(!hiz_cull_aabb(
        &vp_vk,
        &close_pyr,
        w,
        h,
        Vec3::new(-1.0, -1.0, 8.0),
        Vec3::new(1.0, 1.0, 12.0),
        1e-4
    ));

    // CullBvh integration on the tracked test.bin.gz fixture.
    let scene = Scene::from_compressed_binary_file(String::from("test.bin.gz"))
        .expect("Unable to load test.bin.gz");
    let graph = SceneGraph::from_scene(&scene);
    let bvh = CullBvh::build(&graph, 2);
    let scene_cam = Camera::new(600.0, 400.0).move_backward(9.0);
    let frustum = Frustum::from_modelview_and_projection_2d(
        &scene_cam.modelview_matrix,
        &scene_cam.projection_matrix,
    );
    let scene_vp_vk = view_proj_vk(&scene_cam);
    let base_visible = bvh.collect_visible(&graph, &frustum);
    assert_eq!(base_visible.len(), 4);

    let mut scratch = CullScratch::default();
    let mut vis = Vec::new();
    bvh.collect_visible_with_hiz(&graph, &frustum, &scene_vp_vk, &[], 16, 16, 1e-4, &mut scratch, &mut vis);
    assert_eq!(vis, base_visible);

    let wall_pyr = hiz_build_pyramid_cpu(&vec![0.01f32; 16 * 16], 16, 16);
    bvh.collect_visible_with_hiz(
        &graph,
        &frustum,
        &scene_vp_vk,
        &wall_pyr,
        16,
        16,
        1e-4,
        &mut scratch,
        &mut vis,
    );
    assert!(
        vis.len() < base_visible.len(),
        "close opaque wall must occlude meshes strictly in front of the camera (got {vis:?})"
    );

    // From a farther camera where every mesh AABB sits strictly in front of the
    // near plane, the close wall occludes all meshes and the far pyramid keeps them.
    let far_cam = Camera::new(600.0, 400.0).move_backward(40.0);
    let far_frustum = Frustum::from_modelview_and_projection_2d(
        &far_cam.modelview_matrix,
        &far_cam.projection_matrix,
    );
    let far_vp_vk = view_proj_vk(&far_cam);
    let far_base = bvh.collect_visible(&graph, &far_frustum);
    assert_eq!(far_base.len(), 4);

    bvh.collect_visible_with_hiz(
        &graph,
        &far_frustum,
        &far_vp_vk,
        &wall_pyr,
        16,
        16,
        1e-4,
        &mut scratch,
        &mut vis,
    );
    assert!(
        vis.is_empty(),
        "close opaque wall must occlude all meshes when strictly beyond the near plane (got {vis:?})"
    );

    bvh.collect_visible_with_hiz(
        &graph,
        &far_frustum,
        &far_vp_vk,
        &far_pyr,
        16,
        16,
        1e-4,
        &mut scratch,
        &mut vis,
    );
    assert_eq!(vis, far_base);
}

// ---------------------------------------------------------------------------
// 6. Rect / Tube area lights (B-155)
// ---------------------------------------------------------------------------

#[test]
fn area_lights_octahedral_basis_radius_and_representative_points() {
    // Octahedral encode/decode round-trip over both hemispheres.
    let dirs = [
        Vec3::X,
        Vec3::NEG_X,
        Vec3::Y,
        Vec3::NEG_Y,
        Vec3::Z,
        Vec3::NEG_Z,
        Vec3::new(1.0, 2.0, 3.0).normalize(),
        Vec3::new(-2.0, 1.0, -3.0).normalize(),
        Vec3::new(-0.3, -0.7, -0.6).normalize(),
    ];
    for d in dirs {
        let oct = encode_octahedral_dir(d);
        assert!(oct[0].abs() <= 1.0 + 1e-6 && oct[1].abs() <= 1.0 + 1e-6);
        let decoded = decode_octahedral_dir(oct);
        assert!((decoded.length() - 1.0).abs() < 1e-5);
        assert!(decoded.dot(d) > 0.9999, "round-trip mismatch for {d:?}: {decoded:?}");
    }
    assert!(decode_octahedral_dir(encode_octahedral_dir(Vec3::ZERO)).length() > 0.99);

    // Rect basis orthonormality including collinear hint fallback.
    for (n, r_hint) in [
        (Vec3::NEG_Y, Vec3::X),
        (Vec3::new(1.0, 1.0, 0.0), Vec3::new(1.0, 1.0, 0.0)),
        (Vec3::X, Vec3::X),
    ] {
        let (bn, br, bu) = rect_light_basis(n, r_hint);
        assert!((bn.length() - 1.0).abs() < 1e-5);
        assert!((br.length() - 1.0).abs() < 1e-5);
        assert!((bu.length() - 1.0).abs() < 1e-5);
        assert!(bn.dot(br).abs() < 1e-5);
        assert!(bn.dot(bu).abs() < 1e-5);
        assert!(br.dot(bu).abs() < 1e-5);
        assert_vec3_close(bn.cross(br), bu, 1e-5);
    }

    // Rect light uniform packing & culling radius expansion.
    let rect = Light::rect(
        Vec3::new(0.0, 4.0, 0.0),
        [1.0, 0.9, 0.8],
        3.0,
        10.0,
        Vec3::NEG_Y,
        Vec3::X,
        6.0,
        8.0,
    );
    assert_eq!(rect.kind, LightType::Rect);
    let ru = rect.uniforms();
    assert_eq!(ru.direction[3], 2.0);
    assert_eq!(ru.spot[0], 3.0);
    assert_eq!(ru.spot[1], 4.0);
    let (_, expected_r, _) = rect_light_basis(Vec3::NEG_Y, Vec3::X);
    assert_vec3_close(decode_octahedral_dir([ru.spot[2], ru.spot[3]]), expected_r, 1e-5);
    assert!((light_culling_radius(&ru) - (10.0 + 5.0)).abs() < 1e-5); // hypot(3, 4) = 5

    // Tube light uniform packing & culling radius expansion.
    let tube = Light::tube(
        Vec3::new(0.0, 2.0, -3.0),
        [0.5, 0.8, 1.0],
        4.0,
        8.0,
        Vec3::X,
        6.0,
        0.5,
    );
    assert_eq!(tube.kind, LightType::Tube);
    let tu = tube.uniforms();
    assert_eq!(tu.direction[3], 3.0);
    assert_eq!(tu.spot[0], 3.0);
    assert_eq!(tu.spot[1], 0.5);
    assert!((light_culling_radius(&tu) - (8.0 + 3.0 + 0.5)).abs() < 1e-5);

    let disabled = Light::point(Vec3::ZERO, [1.0; 3], 1.0, 0.0).uniforms();
    assert_eq!(light_culling_radius(&disabled), 0.0);

    // Representative points lie on the rect surface.
    let (rdiff, rspec) = rect_light_representative_points(
        Vec3::new(0.0, 4.0, 0.0),
        Vec3::NEG_Y,
        Vec3::X,
        3.0,
        4.0,
        Vec3::new(10.0, 0.0, -2.0),
        Vec3::new(0.0, 1.0, 0.0),
    );
    assert!((rdiff.x - 3.0).abs() < 1e-5);
    assert!((rdiff.y - 4.0).abs() < 1e-5);
    assert!((rdiff.z - (-2.0)).abs() < 1e-5);
    assert!((rspec.y - 4.0).abs() < 1e-5);
    assert!(rspec.x.abs() <= 3.0 + 1e-5 && rspec.z.abs() <= 4.0 + 1e-5);

    // Representative points for tube light stay within segment / capsule bounds.
    let (tdiff, tspec) = tube_light_representative_points(
        Vec3::new(0.0, 2.0, 0.0),
        Vec3::X,
        3.0,
        0.5,
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
    );
    assert_vec3_close(tdiff, Vec3::new(1.0, 2.0, 0.0), 1e-5);
    assert!(tspec.x.abs() <= 3.0 + 0.5 + 1e-4);
    assert!((tspec.y - 2.0).abs() <= 0.5 + 1e-4);
}

// ---------------------------------------------------------------------------
// 7. Clustered decals (B-156)
// ---------------------------------------------------------------------------

#[test]
fn clustered_decals_layout_table_projection_blend_and_cull() {
    assert_eq!(DEFAULT_DECAL_CAPACITY, 64);
    assert_eq!(MAX_DECALS, 256);
    assert_eq!(size_of::<DecalUniforms>(), 192);
    assert_eq!(DecalId(7).index(), 7);
    assert_eq!(DecalBlendMode::Alpha.as_shader_id(), 0.0);
    assert_eq!(DecalBlendMode::Multiply.as_shader_id(), 1.0);
    assert_eq!(DecalBlendMode::Additive.as_shader_id(), 2.0);

    // Table lifecycle including minimum capacity clamping and hole reuse.
    let mut tiny = DecalTable::with_capacity(0);
    assert_eq!(tiny.capacity(), 1);
    let d0 = DecalDesc::new(
        Mat4::from_scale_rotation_translation(Vec3::splat(2.0), Quat::IDENTITY, Vec3::new(0.0, 0.0, -5.0)),
        [1.0, 0.0, 0.0, 1.0],
    );
    let id0 = tiny.add(d0).unwrap();
    assert!(tiny.add(d0).is_none());
    assert!(tiny.set_transform(id0, Mat4::from_translation(Vec3::new(1.0, 0.0, -5.0))));
    assert!(tiny.get(id0).is_some());
    assert!(tiny.remove(id0));
    assert!(tiny.is_empty());

    // Disabled and singular decals pack with bounds[3] == 0.0.
    let mut disabled = d0;
    disabled.enabled = false;
    assert_eq!(disabled.uniforms().bounds[3], 0.0);
    let singular = DecalDesc::new(Mat4::from_scale(Vec3::ZERO), [1.0; 4]);
    assert_eq!(singular.uniforms().bounds[3], 0.0);

    // Projection maps unit cube [-0.5, 0.5]^3 into [0, 1]^2 and rejects outside points.
    let xform = Mat4::from_scale_rotation_translation(
        Vec3::new(4.0, 2.0, 1.0),
        Quat::IDENTITY,
        Vec3::new(2.0, 1.0, -3.0),
    );
    let inv_model = xform.inverse();
    let uv_center = project_point_to_decal(Vec3::new(2.0, 1.0, -3.0), &inv_model).unwrap();
    assert!((uv_center[0] - 0.5).abs() < 1e-5 && (uv_center[1] - 0.5).abs() < 1e-5);
    assert!(project_point_to_decal(Vec3::new(4.5, 1.0, -3.0), &inv_model).is_none());

    // Blend modes, roughness override, edge fade, and back-face rejection.
    let mut alpha_d = DecalDesc::new(Mat4::IDENTITY, [1.0, 0.0, 0.0, 0.5]);
    alpha_d.roughness = 0.2;
    alpha_d.roughness_blend = 1.0;
    alpha_d.edge_fade = 0.0;
    let (alb_a, rough_a, w_a) = evaluate_decal_blend([0.0, 0.0, 1.0], 0.8, &alpha_d, Vec3::ZERO, Vec3::Z);
    assert!((w_a - 0.5).abs() < 1e-5);
    assert_vec3_close(Vec3::from(alb_a), Vec3::new(0.5, 0.0, 0.5), 1e-5);
    assert!((rough_a - 0.5).abs() < 1e-5);

    let mut mul_d = alpha_d;
    mul_d.blend_mode = DecalBlendMode::Multiply;
    mul_d.albedo = [0.5, 0.2, 1.0, 1.0];
    let (alb_m, _, _) = evaluate_decal_blend([0.8, 1.0, 0.5], 0.8, &mul_d, Vec3::ZERO, Vec3::Z);
    assert_vec3_close(Vec3::from(alb_m), Vec3::new(0.4, 0.2, 0.5), 1e-5);

    let mut add_d = alpha_d;
    add_d.blend_mode = DecalBlendMode::Additive;
    add_d.albedo = [0.2, 0.3, 0.4, 0.5];
    let (alb_add, _, _) = evaluate_decal_blend([0.5, 0.5, 0.5], 0.8, &add_d, Vec3::ZERO, Vec3::Z);
    assert_vec3_close(Vec3::from(alb_add), Vec3::new(0.6, 0.65, 0.7), 1e-5);

    // Back-facing normal and outside box produce weight 0.
    let (_, _, w_back) = evaluate_decal_blend([0.5; 3], 0.5, &alpha_d, Vec3::ZERO, Vec3::NEG_Z);
    assert_eq!(w_back, 0.0);
    let (_, _, w_out) = evaluate_decal_blend([0.5; 3], 0.5, &alpha_d, Vec3::new(2.0, 0.0, 0.0), Vec3::Z);
    assert_eq!(w_out, 0.0);

    // Froxel decal culling respects bounds, behind-camera, disabled slots, and cluster cap.
    let width = 320u32;
    let height = 192u32;
    let near = 0.1f32;
    let far = 100.0f32;
    let camera = Camera::look_at(width as f32, height as f32, Vec3::ZERO, Vec3::NEG_Z);
    let inv = inv_view_proj(&camera);
    let mut table = DecalTable::with_capacity(64);
    let d_front = DecalDesc::new(Mat4::from_translation(Vec3::new(0.0, 0.0, -4.0)), [1.0; 4]);
    let d_far = DecalDesc::new(Mat4::from_translation(Vec3::new(0.0, 0.0, -40.0)), [1.0; 4]);
    let d_behind = DecalDesc::new(Mat4::from_translation(Vec3::new(0.0, 0.0, 20.0)), [1.0; 4]);
    table.add(d_front).unwrap();
    table.add(d_far).unwrap();
    table.add(d_behind).unwrap();
    table.add(disabled).unwrap();
    let mut packed = vec![DecalUniforms::default(); table.len()];
    let count = table.pack(&mut packed);

    let (cx, cy) = tile_coord(width as f32 * 0.5, height as f32 * 0.5);
    let s_front = depth_to_cluster_slice(4.0, near, far, Z_SLICES);
    let s_far = depth_to_cluster_slice(40.0, near, far, Z_SLICES);
    assert_eq!(
        cull_froxel_decals(
            cx,
            cy,
            s_front,
            width,
            height,
            near,
            far,
            &camera.modelview_matrix,
            &inv,
            &packed,
            count
        ),
        vec![0]
    );
    assert_eq!(
        cull_froxel_decals(
            cx,
            cy,
            s_far,
            width,
            height,
            near,
            far,
            &camera.modelview_matrix,
            &inv,
            &packed,
            count
        ),
        vec![1]
    );

    let crowded = vec![d_front.uniforms(); MAX_DECALS_PER_CLUSTER + 10];
    let capped = cull_froxel_decals(
        cx,
        cy,
        s_front,
        width,
        height,
        near,
        far,
        &camera.modelview_matrix,
        &inv,
        &crowded,
        crowded.len(),
    );
    assert_eq!(capped.len(), MAX_DECALS_PER_CLUSTER);
}

// ---------------------------------------------------------------------------
// 8. 3D LUT / Depth of Field / Motion Blur helpers (B-144)
// ---------------------------------------------------------------------------

#[test]
fn lut_dof_and_motion_blur_helpers() {
    // PostPass aliases, implementation flags, and HDR gating.
    assert_eq!(PostPass::from_name("depth_of_field"), Some(PostPass::DepthOfField));
    assert_eq!(PostPass::from_name(" DoF "), Some(PostPass::DepthOfField));
    assert_eq!(PostPass::from_name("bokeh"), Some(PostPass::DepthOfField));
    assert_eq!(PostPass::from_name("motion_blur"), Some(PostPass::MotionBlur));
    assert_eq!(PostPass::from_name("motion"), Some(PostPass::MotionBlur));
    assert_eq!(PostPass::from_name("color_grading"), Some(PostPass::ColorGrading));
    assert_eq!(PostPass::from_name("LUT"), Some(PostPass::ColorGrading));
    assert_eq!(PostPass::from_name("grading"), Some(PostPass::ColorGrading));

    for pass in [
        PostPass::DepthOfField,
        PostPass::MotionBlur,
        PostPass::ColorGrading,
    ] {
        assert!(is_post_pass_implemented(pass));
    }
    let chain = [
        PassNode::new(PostPass::Lit),
        PassNode::new(PostPass::DepthOfField),
        PassNode::new(PostPass::MotionBlur),
        PassNode::new(PostPass::ColorGrading),
    ];
    assert_eq!(
        plan_post_passes(&chain, true, true, true),
        vec![
            PostPass::Lit,
            PostPass::DepthOfField,
            PostPass::MotionBlur,
            PostPass::ColorGrading,
        ]
    );
    assert_eq!(plan_post_passes(&chain, false, true, true), vec![PostPass::Lit]);

    // 3D identity LUT generation & trilinear sampling.
    assert_eq!(DEFAULT_LUT_SIZE, 16);
    assert_eq!(
        LutConfig::default(),
        LutConfig {
            enabled: false,
            intensity: 1.0,
            size: DEFAULT_LUT_SIZE,
        }
    );
    assert_eq!(generate_identity_lut_3d(1).len(), 8); // clamps to 2x2x2
    let lut = generate_identity_lut_3d(DEFAULT_LUT_SIZE);
    assert_eq!(lut.len(), (DEFAULT_LUT_SIZE as usize).pow(3));
    assert_eq!(lut[0], [0.0, 0.0, 0.0, 1.0]);
    assert_eq!(*lut.last().unwrap(), [1.0, 1.0, 1.0, 1.0]);
    for rgb in [
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
        [0.25, 0.5, 0.75],
        [0.13, 0.42, 0.89],
    ] {
        let out = sample_lut_3d(&lut, DEFAULT_LUT_SIZE, rgb);
        assert_vec3_close(Vec3::from(out), Vec3::from(rgb), 1e-5);
    }
    assert_vec3_close(
        Vec3::from(sample_lut_3d(&lut, DEFAULT_LUT_SIZE, [-0.5, 1.5, 0.5])),
        Vec3::new(0.0, 1.0, 0.5),
        1e-5,
    );
    assert_eq!(sample_lut_3d(&[], 16, [0.3, 0.4, 0.5]), [0.3, 0.4, 0.5]);

    // Depth of Field signed circle-of-confusion.
    let mut dof = DepthOfFieldConfig::default();
    assert!(!dof.enabled);
    assert_eq!(evaluate_circle_of_confusion(2.0, &dof), 0.0);
    dof.enabled = true;
    dof.focus_distance = 10.0;
    dof.focus_range = 4.0; // sharp band: [8.0, 12.0]
    assert_eq!(evaluate_circle_of_confusion(10.0, &dof), 0.0);
    assert_eq!(evaluate_circle_of_confusion(8.0, &dof), 0.0);
    assert_eq!(evaluate_circle_of_confusion(12.0, &dof), 0.0);
    let coc_near = evaluate_circle_of_confusion(4.0, &dof);
    let coc_far = evaluate_circle_of_confusion(17.0, &dof);
    assert!((-1.0..0.0).contains(&coc_near));
    assert!(coc_far > 0.0 && coc_far <= 1.0);
    assert!((coc_near - (-0.5)).abs() < 1e-5);
    assert!((coc_far - 0.5).abs() < 1e-5);
    assert_eq!(evaluate_circle_of_confusion(f32::NAN, &dof), 0.0);

    // Motion blur camera velocity reprojection.
    let mb = MotionBlurConfig::default();
    assert!(!mb.enabled);
    assert_eq!(mb.sample_count, 8);
    let cam_curr = Camera::look_at(800.0, 600.0, Vec3::new(0.0, 0.0, 10.0), Vec3::ZERO);
    let cam_prev = Camera::look_at(800.0, 600.0, Vec3::new(0.5, 0.0, 10.0), Vec3::new(0.5, 0.0, 0.0));
    let vp_curr = view_proj_vk(&cam_curr);
    let inv_curr = vp_curr.inverse();
    let vp_prev = view_proj_vk(&cam_prev);

    let vel_zero = compute_camera_velocity_uv([0.5, 0.5], 0.5, &inv_curr, &vp_curr);
    assert!(vel_zero[0].abs() < 1e-5 && vel_zero[1].abs() < 1e-5);

    let vel_shifted = compute_camera_velocity_uv([0.5, 0.5], 0.5, &inv_curr, &vp_prev);
    assert!(
        vel_shifted[0] < -0.01 && vel_shifted[1].abs() < 1e-4,
        "camera shifted +X should project world center to -X in previous frame: {vel_shifted:?}"
    );

    let vel_singular = compute_camera_velocity_uv([0.5, 0.5], 0.5, &Mat4::ZERO, &vp_prev);
    assert_eq!(vel_singular, [0.0, 0.0]);
}
