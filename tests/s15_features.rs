// Copyright (C) 2016-2026 Chris Liebert
// This software is available under the "MIT License" see LICENSE
//
// B-140: focused headless tests for Sprint S15 quick wins:
//   1. Camera orthographic constructors, FOV/clip validation, vertical movement,
//      getters, ortho-aware `set_aspect`, and `frustum_query` extraction.
//   2. Material serde backward compatibility for S15 fields (`double_sided`,
//      `emissive_factor`, `emissive_texname`, `ao_texname`, `unlit`) and
//      round-trip with non-default values.
//   3. Multi-directional light table (`MAX_DIRECTIONAL_LIGHTS = 4`), defaults,
//      add/remove/set/get/pack, max-limit enforcement, and primary shadow index.
//   4. `SamplerConfig` defaults and `clamp_to_limits` edge cases.
//   5. Exposure / `TonemapMode` / `apply_tonemap_rgb`, plus `BloomConfig` and
//      `SsaoConfig` defaults.
//   6. Linear-HDR exponential distance + height fog (`FogConfig`,
//      `evaluate_fog_factor`, `apply_fog_rgb`).
//   7. FXAA post pass registration, quality presets, config builder, and luma.
//   8. Parallax Corrected Cubemap (`parallax_correct_cubemap_dir`) math and
//      degenerate/outside-box safety.
//   9. `ShaderPrecision` defaults and `compiler_define()`.

use std::fmt;

use frustum_query::frustum::Frustum;
use glam::Vec3;
use quick3d::camera::Camera;
use quick3d::common::{AlphaMode, Material};
use quick3d::renderer::{
    apply_fog_rgb, apply_tonemap_rgb, evaluate_fog_factor, fxaa_luma, is_post_pass_implemented,
    parallax_correct_cubemap_dir, plan_post_passes, BloomConfig, DirectionalLight,
    DirectionalLightTable, DirectionalLightUniforms, FogConfig, FxaaConfig, FxaaQuality, PassNode,
    PostPass, SamplerConfig, SsaoConfig, TonemapMode, DEFAULT_SUN_COLOR, DEFAULT_SUN_INTENSITY,
    DEFAULT_SUN_POSITION, MAX_DIRECTIONAL_LIGHTS,
};
use quick3d::shader::ShaderPrecision;
use serde::de::{self, DeserializeSeed, IntoDeserializer, MapAccess, SeqAccess, Visitor};
use serde::ser::{
    self, SerializeMap, SerializeSeq, SerializeStruct, SerializeTuple, SerializeTupleStruct,
};
use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------
// Minimal in-memory serde value codec (no external dev-dependency needed)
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
            self.0
                .next()
                .map(|v| seed.deserialize(v))
                .transpose()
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

fn assert_vec3_close(actual: Vec3, expected: Vec3, eps: f32) {
    assert!(
        (actual - expected).length() <= eps,
        "expected {expected:?}, got {actual:?} (eps={eps})"
    );
}

fn assert_rgb_close(actual: [f32; 3], expected: [f32; 3], eps: f32) {
    for c in 0..3 {
        assert!(
            (actual[c] - expected[c]).abs() <= eps,
            "channel {c}: expected {}, got {} (eps={eps})",
            expected[c],
            actual[c]
        );
    }
}

// ---------------------------------------------------------------------------
// 1. Camera ortho, FOV, clip planes, vertical movement, getters, frustum
// ---------------------------------------------------------------------------

#[test]
fn camera_getters_and_vertical_movement() {
    let pos = Vec3::new(2.0, 3.0, 8.0);
    let target = Vec3::new(2.0, 3.0, 0.0);
    let cam = Camera::look_at(1280.0, 720.0, pos, target);

    assert_vec3_close(cam.position(), pos, 1e-4);
    assert_vec3_close(cam.forward(), Vec3::NEG_Z, 1e-4);
    assert_vec3_close(cam.right(), Vec3::X, 1e-4);
    assert_vec3_close(cam.up(), Vec3::Y, 1e-4);
    assert_vec3_close(cam.target(), target, 1e-4);
    assert!((cam.fov() - std::f32::consts::FRAC_PI_4).abs() < 1e-5);
    assert!((cam.near() - 0.1).abs() < 1e-5);
    assert!((cam.far() - 1000.0).abs() < 1e-5);
    assert!(!cam.is_orthographic());

    let raised = cam.move_up(4.5);
    assert_vec3_close(raised.position(), pos + Vec3::Y * 4.5, 1e-4);
    let lowered = raised.move_down(6.0);
    assert_vec3_close(lowered.position(), pos - Vec3::Y * 1.5, 1e-4);
    // Original camera remains immutable.
    assert_vec3_close(cam.position(), pos, 1e-5);
}

#[test]
fn camera_fov_and_clip_plane_validation_and_frustum() {
    let cam = Camera::new(1600.0, 900.0);

    let too_narrow = cam.set_fov(-0.5);
    assert!((too_narrow.fov() - 0.01).abs() < 1e-6);
    assert!(!too_narrow.is_orthographic());

    let too_wide = cam.set_fov(5.0);
    assert!((too_wide.fov() - (std::f32::consts::PI - 0.01)).abs() < 1e-5);

    let nan_fov = cam.set_fov(f32::NAN);
    assert!((nan_fov.fov() - std::f32::consts::FRAC_PI_4).abs() < 1e-5);

    let sixty_deg = cam.set_fov(std::f32::consts::FRAC_PI_3);
    assert!((sixty_deg.fov() - std::f32::consts::FRAC_PI_3).abs() < 1e-6);
    let expected_p11 = 1.0 / (std::f32::consts::FRAC_PI_3 * 0.5).tan();
    assert!((sixty_deg.projection_matrix[1][1] - expected_p11).abs() < 1e-4);

    let clipped = sixty_deg.set_clip_planes(1.5, 200.0);
    assert!((clipped.near() - 1.5).abs() < 1e-6);
    assert!((clipped.far() - 200.0).abs() < 1e-6);

    let invalid = cam.set_clip_planes(-10.0, 0.01);
    assert!(invalid.near() > 0.0 && invalid.near().is_finite());
    assert!(invalid.far() > invalid.near() && invalid.far().is_finite());

    let non_finite = cam.set_clip_planes(f32::INFINITY, f32::NAN);
    assert!(non_finite.near() > 0.0 && non_finite.near().is_finite());
    assert!(non_finite.far() > non_finite.near() && non_finite.far().is_finite());

    let frustum = Frustum::from_modelview_and_projection_2d(
        &clipped.modelview_matrix,
        &clipped.projection_matrix,
    );
    // Camera starts at (0, 1, 0) looking down -Z with near=1.5, far=200.
    assert!(frustum.sphere_intersecting(&0.0, &1.0, &-10.0, &0.5));
    assert!(!frustum.sphere_intersecting(&0.0, &1.0, &-0.2, &0.1));
    assert!(!frustum.sphere_intersecting(&0.0, &1.0, &-250.0, &1.0));
}

#[test]
fn camera_orthographic_set_aspect_and_frustum() {
    let ortho = Camera::orthographic_size(1280.0, 720.0, 10.0, 0.5, 100.0);
    assert!(ortho.is_orthographic());
    assert!((ortho.near() - 0.5).abs() < 1e-5);
    assert!((ortho.far() - 100.0).abs() < 1e-5);
    assert!((ortho.projection_matrix[3][3] - 1.0).abs() < 1e-5);
    assert!(ortho.projection_matrix[2][3].abs() < 1e-5);
    // Vertical extent = 10 -> half_h = 5 -> p11 = 1 / 5 = 0.2.
    assert!((ortho.projection_matrix[1][1] - 0.2).abs() < 1e-5);

    // Same aspect ratio keeps p00/p11 unchanged; wider aspect shrinks p00.
    let same_aspect = ortho.set_aspect(1920.0, 1080.0);
    assert!(same_aspect.is_orthographic());
    assert!((same_aspect.projection_matrix[0][0] - ortho.projection_matrix[0][0]).abs() < 1e-5);

    let wider = ortho.set_aspect(2000.0, 500.0); // aspect = 4.0, half_w = 20.0 -> p00 = 0.05
    assert!(wider.is_orthographic());
    assert!((wider.projection_matrix[0][0] - 0.05).abs() < 1e-5);
    assert!((wider.projection_matrix[1][1] - 0.2).abs() < 1e-5);

    // Updating clip planes in ortho mode preserves ortho mode.
    let ortho_clipped = wider.set_clip_planes(2.0, 50.0);
    assert!(ortho_clipped.is_orthographic());
    assert!((ortho_clipped.near() - 2.0).abs() < 1e-5);
    assert!((ortho_clipped.far() - 50.0).abs() < 1e-5);

    // Asymmetric bounds constructor keeps center X when aspect changes.
    let asym = Camera::orthographic(800.0, 600.0, -4.0, 8.0, -3.0, 7.0, 0.2, 40.0);
    assert!(asym.is_orthographic());
    let asym_frustum = Frustum::from_modelview_and_projection_2d(
        &asym.modelview_matrix,
        &asym.projection_matrix,
    );
    // Center X is +2.0, Y is 1.0 + 2.0 = 3.0; at z = -10 it must be inside.
    assert!(asym_frustum.sphere_intersecting(&2.0, &3.0, &-10.0, &0.5));
    // Behind near plane (z = +5) and beyond far plane (z = -60) are outside.
    assert!(!asym_frustum.sphere_intersecting(&2.0, &3.0, &5.0, &0.5));
    assert!(!asym_frustum.sphere_intersecting(&2.0, &3.0, &-60.0, &0.5));

    // set_fov exits orthographic mode back to perspective.
    let persp = asym.set_fov(1.0);
    assert!(!persp.is_orthographic());
    assert!((persp.projection_matrix[2][3] + 1.0).abs() < 1e-5);
}

// ---------------------------------------------------------------------------
// 2. Material serde backward compatibility for S15 fields
// ---------------------------------------------------------------------------

#[test]
fn material_s15_serde_backward_compat_and_round_trip() {
    let base = Material::new("panel", [0.4, 0.6, 0.8], "panel_albedo.png");
    assert!(!base.double_sided);
    assert_eq!(base.emissive_factor, [0.0, 0.0, 0.0]);
    assert!(base.emissive_texname.is_empty());
    assert!(base.ao_texname.is_empty());
    assert!(!base.unlit);

    // Strip all five S15 fields to simulate a legacy serialized payload.
    let mut legacy = serde_value::to_value(&base).expect("serialize material");
    let omitted = [
        "double_sided",
        "emissive_factor",
        "emissive_texname",
        "ao_texname",
        "unlit",
    ];
    if let serde_value::Value::Map(ref mut entries) = legacy {
        entries.retain(|(k, _)| !omitted.contains(&k.as_str()));
    } else {
        panic!("expected map representation for Material");
    }

    let decoded_legacy: Material =
        serde_value::from_value(legacy).expect("deserialize legacy material");
    assert_eq!(decoded_legacy.name, "panel");
    assert_eq!(decoded_legacy.diffuse, [0.4, 0.6, 0.8]);
    assert_eq!(decoded_legacy.diffuse_texname, "panel_albedo.png");
    assert!(!decoded_legacy.double_sided);
    assert_eq!(decoded_legacy.emissive_factor, [0.0, 0.0, 0.0]);
    assert!(decoded_legacy.emissive_texname.is_empty());
    assert!(decoded_legacy.ao_texname.is_empty());
    assert!(!decoded_legacy.unlit);
    assert_eq!(decoded_legacy.alpha_mode, AlphaMode::Opaque);

    // Round-trip with non-default S15 values.
    let mut rich = base;
    rich.double_sided = true;
    rich.emissive_factor = [1.5, 0.4, 0.1];
    rich.emissive_texname = "panel_emissive.png".to_string();
    rich.ao_texname = "panel_ao.png".to_string();
    rich.unlit = true;

    let encoded = serde_value::to_value(&rich).expect("serialize rich material");
    let decoded: Material = serde_value::from_value(encoded).expect("deserialize rich material");
    assert_eq!(decoded, rich);
    assert!(decoded.double_sided);
    assert_eq!(decoded.emissive_factor, [1.5, 0.4, 0.1]);
    assert_eq!(decoded.emissive_texname, "panel_emissive.png");
    assert_eq!(decoded.ao_texname, "panel_ao.png");
    assert!(decoded.unlit);
}

// ---------------------------------------------------------------------------
// 3. Multi-directional light table (MAX_DIRECTIONAL_LIGHTS = 4)
// ---------------------------------------------------------------------------

#[test]
fn directional_light_table_lifecycle_limits_and_packing() {
    assert_eq!(MAX_DIRECTIONAL_LIGHTS, 4);
    assert_eq!(std::mem::size_of::<DirectionalLightUniforms>(), 32);

    // Empty table falls back to default sun direction when packed.
    let empty = DirectionalLightTable::empty();
    assert!(empty.is_empty());
    assert_eq!(empty.len(), 0);
    let mut packed = [DirectionalLightUniforms::default(); MAX_DIRECTIONAL_LIGHTS];
    let (count, primary_idx, primary_dir) = empty.pack(&mut packed);
    assert_eq!(count, 0);
    assert_eq!(primary_idx, 0);
    assert_vec3_close(primary_dir, DEFAULT_SUN_POSITION.normalize(), 1e-5);
    assert!(packed.iter().all(|u| u.color[3] == 0.0));

    // Default table is seeded with the sun in slot 0.
    let mut table = DirectionalLightTable::with_default_sun();
    assert_eq!(table.len(), 1);
    assert!(!table.is_empty());
    let sun = table.get(0).expect("slot 0 sun");
    assert_vec3_close(sun.direction, DEFAULT_SUN_POSITION.normalize(), 1e-5);
    assert_eq!(sun.color, DEFAULT_SUN_COLOR);
    assert_eq!(sun.intensity, DEFAULT_SUN_INTENSITY);
    assert!(sun.cast_shadows);

    // Fill remaining 3 slots; 5th light is rejected.
    let fill = DirectionalLight::new(Vec3::new(-1.0, 2.0, -3.0), [0.2, 0.4, 0.8], 0.5, false);
    let moon = DirectionalLight::new(Vec3::new(0.0, 1.0, -1.0), [0.5, 0.6, 1.0], 0.3, true);
    let rim = DirectionalLight::new(Vec3::new(2.0, 0.5, -1.0), [1.0, 0.8, 0.6], 0.4, false);
    assert_eq!(table.add(fill), Some(1));
    assert_eq!(table.add(moon), Some(2));
    assert_eq!(table.add(rim), Some(3));
    assert_eq!(table.len(), MAX_DIRECTIONAL_LIGHTS);
    assert_eq!(table.add(fill), None);
    assert_eq!(table.len(), MAX_DIRECTIONAL_LIGHTS);

    // Removing slot 0 frees it and promotes slot 2 (next shadow caster) as primary.
    assert!(table.remove(0));
    assert!(!table.remove(0));
    assert!(!table.remove(MAX_DIRECTIONAL_LIGHTS));
    assert_eq!(table.len(), 3);
    assert!(table.get(0).is_none());

    let (count, primary_idx, primary_dir) = table.pack(&mut packed);
    assert_eq!(count, 3);
    // Packed densely: fill -> 0, moon -> 1 (cast_shadows=true), rim -> 2.
    assert_eq!(primary_idx, 1);
    assert_vec3_close(primary_dir, moon.normalized_direction(), 1e-5);
    assert_eq!(packed[0].direction[3], 0.0);
    assert_eq!(packed[1].direction[3], 1.0);
    assert_eq!(packed[2].direction[3], 0.0);
    assert_eq!(packed[3].color[3], 0.0, "unused slot must stay disabled");

    // Updating a missing slot fails; updating a live slot succeeds and reuses slot 0 on add.
    assert!(!table.set(0, rim));
    assert!(!table.set(99, rim));
    let updated_rim = DirectionalLight::new(Vec3::ZERO, [0.9, 0.9, 0.9], -3.0, false);
    assert!(table.set(3, updated_rim));
    assert_eq!(table.get(3).unwrap().intensity, 0.0);
    assert_vec3_close(
        table.get(3).unwrap().normalized_direction(),
        DEFAULT_SUN_POSITION.normalize(),
        1e-5,
    );
    assert_eq!(table.add(sun_non_shadow()), Some(0));
    assert_eq!(table.entries().len(), MAX_DIRECTIONAL_LIGHTS);

    // Non-finite inputs are sanitized safely in `uniforms()`.
    let nan_light = DirectionalLight::new(Vec3::NAN, [1.0; 3], f32::NAN, true);
    let u = nan_light.uniforms();
    assert!(u.direction.iter().all(|v| v.is_finite()));
    assert_eq!(u.color[3], 0.0);
}

fn sun_non_shadow() -> DirectionalLight {
    DirectionalLight::new(Vec3::Y, [1.0, 1.0, 1.0], 1.0, false)
}

// ---------------------------------------------------------------------------
// 4. SamplerConfig defaults and device-limit clamping
// ---------------------------------------------------------------------------

#[test]
fn sampler_config_defaults_and_clamping() {
    let default = SamplerConfig::default();
    assert_eq!(default.anisotropy, 16.0);
    assert_eq!(default.mip_lod_bias, 0.0);

    // Supported device with lower max anisotropy and LOD bias.
    let clamped = SamplerConfig {
        anisotropy: 16.0,
        mip_lod_bias: -5.0,
    }
    .clamp_to_limits(true, 8.0, 2.5);
    assert_eq!(clamped.anisotropy, 8.0);
    assert_eq!(clamped.mip_lod_bias, -2.5);

    // Unsupported anisotropy collapses to 1.0.
    let no_aniso = SamplerConfig {
        anisotropy: 8.0,
        mip_lod_bias: 1.25,
    }
    .clamp_to_limits(false, 16.0, 4.0);
    assert_eq!(no_aniso.anisotropy, 1.0);
    assert_eq!(no_aniso.mip_lod_bias, 1.25);

    // Non-finite fields and limits fall back safely.
    let sanitized = SamplerConfig {
        anisotropy: f32::NAN,
        mip_lod_bias: f32::INFINITY,
    }
    .clamp_to_limits(true, f32::NAN, f32::NEG_INFINITY);
    assert_eq!(sanitized.anisotropy, 1.0);
    assert_eq!(sanitized.mip_lod_bias, 0.0);
}

// ---------------------------------------------------------------------------
// 5. Exposure, TonemapMode, BloomConfig, SsaoConfig
// ---------------------------------------------------------------------------

#[test]
fn tonemap_modes_exposure_and_post_config_defaults() {
    assert_eq!(TonemapMode::default(), TonemapMode::Aces);
    assert_eq!(TonemapMode::None.as_shader_id(), 0.0);
    assert_eq!(TonemapMode::Aces.as_shader_id(), 1.0);
    assert_eq!(TonemapMode::Agx.as_shader_id(), 2.0);
    assert_eq!(TonemapMode::Reinhard.as_shader_id(), 3.0);

    // None passes linear HDR through scaled by exposure (negative inputs clamped to 0).
    assert_rgb_close(
        apply_tonemap_rgb([2.0, 0.5, -1.0], 2.0, TonemapMode::None),
        [4.0, 1.0, 0.0],
        1e-6,
    );
    // Negative exposure clamps to 0; non-finite exposure falls back to 1.0.
    assert_eq!(
        apply_tonemap_rgb([1.0, 2.0, 3.0], -5.0, TonemapMode::None),
        [0.0, 0.0, 0.0]
    );
    assert_rgb_close(
        apply_tonemap_rgb([1.0, 2.0, 3.0], f32::NAN, TonemapMode::None),
        [1.0, 2.0, 3.0],
        1e-6,
    );

    // Reinhard exact formula: c / (1 + c).
    assert_rgb_close(
        apply_tonemap_rgb([0.0, 1.0, 3.0], 1.0, TonemapMode::Reinhard),
        [0.0, 0.5, 0.75],
        1e-6,
    );

    // ACES and AgX stay within [0, 1], map black near 0, and are monotonically non-decreasing.
    for mode in [TonemapMode::Aces, TonemapMode::Agx, TonemapMode::Reinhard] {
        let mut prev = 0.0f32;
        for &hdr in &[0.0f32, 0.1, 0.5, 1.0, 4.0, 16.0] {
            let mapped = apply_tonemap_rgb([hdr, hdr, hdr], 1.0, mode);
            for &ch in &mapped {
                assert!(ch.is_finite() && (0.0..=1.0).contains(&ch), "{mode:?} -> {ch}");
            }
            assert!(
                mapped[0] + 1e-6 >= prev,
                "{mode:?} non-monotonic at hdr={hdr}: prev={prev}, curr={}",
                mapped[0]
            );
            prev = mapped[0];
        }
        assert!(prev > 0.8, "{mode:?} bright HDR should approach white, got {prev}");
    }

    // Higher exposure raises midtone output.
    let dim = apply_tonemap_rgb([0.5, 0.5, 0.5], 0.5, TonemapMode::Aces);
    let bright = apply_tonemap_rgb([0.5, 0.5, 0.5], 2.0, TonemapMode::Aces);
    assert!(bright[0] > dim[0]);

    // Default Bloom and SSAO configs have sensible positive values.
    let bloom = BloomConfig::default();
    assert!(bloom.threshold > 0.0 && bloom.knee >= 0.0 && bloom.intensity > 0.0);
    assert!(bloom.mip_levels >= 1 && bloom.blur_sigma > 0.0);

    let ssao = SsaoConfig::default();
    assert!(ssao.radius > 0.0 && ssao.bias >= 0.0 && ssao.intensity > 0.0 && ssao.power > 0.0);
}

// ---------------------------------------------------------------------------
// 6. Linear-HDR exponential distance + height fog
// ---------------------------------------------------------------------------

#[test]
fn fog_math_disabled_clamping_monotonicity_and_tinting() {
    let default_cfg = FogConfig::default();
    assert!(!default_cfg.enabled, "fog must default to disabled");

    let cam = Vec3::ZERO;
    let far = Vec3::new(0.0, 0.0, -100.0);
    let scene_hdr = [2.5, 1.2, 0.4];
    assert_eq!(evaluate_fog_factor(cam, far, &default_cfg), 0.0);
    assert_eq!(
        apply_fog_rgb(scene_hdr, cam, far, Vec3::NEG_Z, &default_cfg),
        scene_hdr
    );

    // Enabled fog respects start_distance and max_opacity.
    let cfg = FogConfig {
        enabled: true,
        color: [0.2, 0.3, 0.5],
        density: 0.05,
        start_distance: 10.0,
        max_opacity: 0.8,
        height_density: 0.0,
        height_falloff: 0.1,
        height_base: 0.0,
        horizon_color: [0.8, 0.7, 0.6],
        aerial_perspective: 0.5,
        sun_color: [1.0, 0.9, 0.5],
        sun_intensity: 0.6,
        sun_exponent: 8.0,
    };
    assert_eq!(evaluate_fog_factor(cam, Vec3::new(0.0, 0.0, -5.0), &cfg), 0.0);
    assert_eq!(evaluate_fog_factor(cam, Vec3::new(0.0, 0.0, -10.0), &cfg), 0.0);

    let f_near = evaluate_fog_factor(cam, Vec3::new(0.0, 0.0, -20.0), &cfg);
    let f_mid = evaluate_fog_factor(cam, Vec3::new(0.0, 0.0, -40.0), &cfg);
    let f_very_far = evaluate_fog_factor(cam, Vec3::new(0.0, 0.0, -500.0), &cfg);
    assert!(f_near > 0.0 && f_near < f_mid && f_mid < f_very_far);
    assert!((f_very_far - 0.8).abs() < 1e-5, "clamped to max_opacity");

    // Non-finite world position yields 0 without NaN.
    assert_eq!(evaluate_fog_factor(cam, Vec3::new(f32::NAN, 0.0, 0.0), &cfg), 0.0);

    // Height attenuation: higher elevation yields less fog than base elevation.
    let height_cfg = FogConfig {
        enabled: true,
        density: 0.0,
        start_distance: 0.0,
        max_opacity: 1.0,
        height_density: 0.08,
        height_falloff: 0.25,
        height_base: 0.0,
        ..cfg
    };
    let f_low = evaluate_fog_factor(Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, -20.0), &height_cfg);
    let f_high = evaluate_fog_factor(Vec3::new(0.0, 20.0, 0.0), Vec3::new(0.0, 20.0, -20.0), &height_cfg);
    let f_sloped = evaluate_fog_factor(Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 20.0, -20.0), &height_cfg);
    assert!(f_low > f_sloped && f_sloped > f_high && f_high > 0.0);

    // Horizon tinting shifts fog color more toward horizon_color on horizontal rays than zenith rays.
    let horiz = apply_fog_rgb([0.0; 3], cam, Vec3::new(0.0, 0.0, -200.0), Vec3::Z, &cfg);
    let zenith = apply_fog_rgb([0.0; 3], cam, Vec3::new(0.0, 200.0, 0.0), Vec3::Z, &cfg);
    assert!(
        horiz[0] > zenith[0],
        "horizontal ray should blend more warm horizon_color: horiz={horiz:?}, zenith={zenith:?}"
    );

    // Sun forward-scattering boosts radiance when looking toward the sun and preserves HDR (> 1.0).
    let toward_sun = apply_fog_rgb([0.0; 3], cam, Vec3::new(0.0, 0.0, -200.0), Vec3::NEG_Z, &cfg);
    let away_sun = apply_fog_rgb([0.0; 3], cam, Vec3::new(0.0, 0.0, -200.0), Vec3::Z, &cfg);
    assert!(toward_sun[0] > away_sun[0] && toward_sun[1] > away_sun[1]);

    let bright_cfg = FogConfig {
        sun_intensity: 3.0,
        ..cfg
    };
    let hdr_out = apply_fog_rgb([4.0, 3.0, 2.0], cam, Vec3::new(0.0, 0.0, -40.0), Vec3::NEG_Z, &bright_cfg);
    assert!(hdr_out[0] > 1.0, "fog must remain linear HDR without clamping: {hdr_out:?}");
}

// ---------------------------------------------------------------------------
// 7. FXAA post pass, quality presets, config, and Rec. 709 luma
// ---------------------------------------------------------------------------

#[test]
fn fxaa_pass_presets_config_and_luma() {
    assert_eq!(PostPass::Fxaa.as_str(), "fxaa");
    assert!(is_post_pass_implemented(PostPass::Fxaa));
    for alias in ["fxaa", "FXAA", " aa ", "antialiasing", "AntiAliasing"] {
        assert_eq!(PostPass::from_name(alias), Some(PostPass::Fxaa), "alias={alias}");
    }

    // FXAA requires HDR target in the compositor planner.
    let chain = [PassNode::new(PostPass::Lit), PassNode::new(PostPass::Fxaa)];
    assert_eq!(
        plan_post_passes(&chain, true, true, false),
        vec![PostPass::Lit, PostPass::Fxaa]
    );
    assert_eq!(
        plan_post_passes(&chain, false, true, false),
        vec![PostPass::Lit]
    );

    // Quality presets tighten thresholds and grow search steps monotonically.
    let presets = [
        FxaaQuality::Low,
        FxaaQuality::Medium,
        FxaaQuality::High,
        FxaaQuality::Extreme,
    ];
    let mut prev_thresh = f32::INFINITY;
    let mut prev_subpix = -1.0f32;
    let mut prev_steps = 0u32;
    for q in presets {
        let (et, et_min, subpix, steps) = q.params();
        assert!(et < prev_thresh, "{q:?} edge_threshold should tighten");
        assert!(et_min > 0.0 && et_min <= et);
        assert!(subpix > prev_subpix, "{q:?} subpix_quality should grow");
        assert!(steps > prev_steps, "{q:?} max_search_steps should grow");
        prev_thresh = et;
        prev_subpix = subpix;
        prev_steps = steps;

        let cfg = FxaaConfig::from_quality(q, true);
        assert!(cfg.enabled);
        assert_eq!(cfg.quality, q);
        assert_eq!(cfg.edge_threshold, et);
        assert_eq!(cfg.edge_threshold_min, et_min);
        assert_eq!(cfg.subpix_quality, subpix);
    }

    let def = FxaaConfig::default();
    assert!(!def.enabled);
    assert_eq!(def.quality, FxaaQuality::Medium);

    // Rec. 709 relative luminance.
    assert_eq!(fxaa_luma([0.0, 0.0, 0.0]), 0.0);
    assert!((fxaa_luma([1.0, 1.0, 1.0]) - 1.0).abs() < 1e-6);
    assert!((fxaa_luma([1.0, 0.0, 0.0]) - 0.2126).abs() < 1e-6);
    assert!((fxaa_luma([0.0, 1.0, 0.0]) - 0.7152).abs() < 1e-6);
    assert!((fxaa_luma([0.0, 0.0, 1.0]) - 0.0722).abs() < 1e-6);
    assert_eq!(fxaa_luma([-1.0, -2.0, -3.0]), 0.0);
}

// ---------------------------------------------------------------------------
// 8. Parallax Corrected Cubemaps (PCC)
// ---------------------------------------------------------------------------

#[test]
fn parallax_correct_cubemap_dir_math_and_safety() {
    let box_min = Vec3::new(-10.0, -5.0, -10.0);
    let box_max = Vec3::new(10.0, 5.0, 10.0);
    let center = Vec3::ZERO;

    // Reflection from probe center returns the normalized direction unchanged.
    for dir in [Vec3::X, Vec3::NEG_Y, Vec3::new(1.0, 2.0, -3.0)] {
        let out = parallax_correct_cubemap_dir(center, dir, center, box_min, box_max);
        assert_vec3_close(out, dir.normalize(), 1e-5);
    }

    // Axis-aligned bounce from offset world position hits the +X wall at x=10.
    let world_pos = Vec3::new(2.0, 3.0, 0.0);
    let out = parallax_correct_cubemap_dir(world_pos, Vec3::X, center, box_min, box_max);
    assert_vec3_close(out, Vec3::new(10.0, 3.0, 0.0).normalize(), 1e-5);

    // Offset probe shifts the lookup direction relative to an un-offset probe.
    let probe_pos = Vec3::new(0.0, -2.0, 0.0);
    let offset_out = parallax_correct_cubemap_dir(world_pos, Vec3::X, probe_pos, box_min, box_max);
    assert_vec3_close(
        offset_out,
        (Vec3::new(10.0, 3.0, 0.0) - probe_pos).normalize(),
        1e-5,
    );
    assert!((offset_out - out).length() > 0.1);

    // Degenerate inputs never produce NaN.
    let zero_dir = parallax_correct_cubemap_dir(world_pos, Vec3::ZERO, center, box_min, box_max);
    assert_eq!(zero_dir, Vec3::ZERO);

    let bad_box = parallax_correct_cubemap_dir(world_pos, Vec3::X, center, box_max, box_min);
    assert_eq!(bad_box, Vec3::X);

    let outside = parallax_correct_cubemap_dir(
        Vec3::new(20.0, 0.0, 0.0),
        Vec3::X,
        center,
        box_min,
        box_max,
    );
    assert!(outside.is_finite());
    assert_vec3_close(outside, Vec3::X, 1e-5);
}

// ---------------------------------------------------------------------------
// 9. ShaderPrecision enum
// ---------------------------------------------------------------------------

#[test]
fn shader_precision_defines() {
    assert_eq!(ShaderPrecision::default(), ShaderPrecision::Full);
    assert_eq!(ShaderPrecision::Full.compiler_define(), None);
    assert_eq!(
        ShaderPrecision::Relaxed.compiler_define(),
        Some("Q3D_RELAXED_PRECISION=1")
    );
}
