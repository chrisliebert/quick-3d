//! Negative-input coverage for optional model/texture format features.
//!
//! Every test here runs entirely from in-memory bytes or tiny temp files and
//! asserts that malformed, corrupt, truncated, or mis-extensioned inputs are
//! rejected with `Err` rather than panicking. Feature-disabled builds verify
//! that `enabled_formats()` omits the corresponding format name.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

const ALL_FORMAT_NAMES: [&str; 15] = [
    "gltf", "fbx", "dae", "usd", "stl", "ply", "blend", "3mf", "ktx2", "webp", "hdr", "tiff",
    "exr", "dds", "qoi",
];

#[allow(dead_code)]
static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(0);

#[allow(dead_code)]
struct TempAsset {
    path: PathBuf,
}

#[allow(dead_code)]
impl TempAsset {
    fn new(extension: &str, bytes: &[u8]) -> Self {
        let id = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
        let filename = format!(
            "quick3d_negative_{}_{}.{}",
            std::process::id(),
            id,
            extension
        );
        let path = std::env::temp_dir().join(filename);
        fs::write(&path, bytes).expect("write temp asset");
        Self { path }
    }

    fn missing(extension: &str) -> Self {
        let id = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
        let filename = format!(
            "quick3d_negative_missing_{}_{}.{}",
            std::process::id(),
            id,
            extension
        );
        let path = std::env::temp_dir().join(filename);
        let _ = fs::remove_file(&path);
        Self { path }
    }
}

impl Drop for TempAsset {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

#[allow(dead_code)]
const GARBAGE: &[u8] = b"this is definitely not a valid 3d or image asset";
#[allow(dead_code)]
const EMPTY: &[u8] = b"";

#[test]
fn enabled_formats_lists_only_known_unique_names() {
    let formats = quick3d::formats::enabled_formats();
    for name in &formats {
        assert!(
            ALL_FORMAT_NAMES.contains(name),
            "unexpected format name: {name}"
        );
    }
    let mut sorted = formats.clone();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(sorted.len(), formats.len(), "duplicate format names");
}

#[test]
fn enabled_formats_feature_disabled_flags_are_consistent() {
    let formats = quick3d::formats::enabled_formats();
    macro_rules! check_flag {
        ($feature:literal, $name:literal) => {
            #[cfg(feature = $feature)]
            assert!(
                formats.contains(&$name),
                concat!($feature, " enabled but ", $name, " missing")
            );
            #[cfg(not(feature = $feature))]
            assert!(
                !formats.contains(&$name),
                concat!($feature, " disabled but ", $name, " present")
            );
        };
    }
    check_flag!("format-gltf", "gltf");
    check_flag!("format-fbx", "fbx");
    check_flag!("format-dae", "dae");
    check_flag!("format-usd", "usd");
    check_flag!("format-stl", "stl");
    check_flag!("format-ply", "ply");
    check_flag!("format-blend", "blend");
    check_flag!("format-3mf", "3mf");
    check_flag!("format-ktx2", "ktx2");
    check_flag!("image-webp", "webp");
    check_flag!("image-hdr", "hdr");
    check_flag!("image-tiff", "tiff");
    check_flag!("image-exr", "exr");
    check_flag!("image-dds", "dds");
    check_flag!("image-qoi", "qoi");
}

// ---------------------------------------------------------------------------
// glTF
// ---------------------------------------------------------------------------

#[cfg(feature = "format-gltf")]
#[test]
fn gltf_rejects_malformed_corrupt_and_truncated_inputs() {
    assert!(quick3d::formats::inspect_gltf_slice(EMPTY).is_err());
    assert!(quick3d::formats::inspect_gltf_slice(GARBAGE).is_err());
    assert!(quick3d::formats::inspect_gltf_slice(b"{not json").is_err());
    assert!(quick3d::formats::inspect_gltf_slice(b"{}").is_err());
    assert!(quick3d::formats::inspect_gltf_slice(br#"{"asset":{"version":"2.0"},"meshes":"bad"}"#).is_err());
    assert!(quick3d::formats::inspect_gltf_slice(br#"{"asset":"not-an-object"}"#).is_err());
    assert!(quick3d::formats::inspect_gltf_slice(b"glTF").is_err());
    assert!(quick3d::formats::inspect_gltf_slice(b"glTF\x02\x00\x00\x00").is_err());
    let mut truncated_glb = Vec::new();
    truncated_glb.extend_from_slice(b"glTF");
    truncated_glb.extend_from_slice(&2u32.to_le_bytes());
    truncated_glb.extend_from_slice(&12u32.to_le_bytes());
    assert!(quick3d::formats::inspect_gltf_slice(&truncated_glb).is_err());

    let missing = TempAsset::missing("gltf");
    assert!(quick3d::formats::inspect_gltf_file(&missing.path).is_err());
    let wrong_ext = TempAsset::new("txt", GARBAGE);
    assert!(quick3d::formats::inspect_gltf_file(&wrong_ext.path).is_err());
    let corrupt = TempAsset::new("glb", GARBAGE);
    assert!(quick3d::formats::inspect_gltf_file(&corrupt.path).is_err());
}

// ---------------------------------------------------------------------------
// FBX
// ---------------------------------------------------------------------------

#[cfg(feature = "format-fbx")]
#[test]
fn fbx_rejects_malformed_corrupt_and_truncated_inputs() {
    assert!(quick3d::formats::inspect_fbx_slice(EMPTY).is_err());
    assert!(quick3d::formats::inspect_fbx_slice(GARBAGE).is_err());
    assert!(quick3d::formats::inspect_fbx_slice(b"Kaydara FBX Binary  \x00").is_err());
    let mut truncated = Vec::new();
    truncated.extend_from_slice(b"Kaydara FBX Binary  \x00");
    truncated.extend_from_slice(&[0x1a, 0x00]);
    truncated.extend_from_slice(&7400u32.to_le_bytes());
    assert!(quick3d::formats::inspect_fbx_slice(&truncated).is_err());
    let mut wrong_version = Vec::new();
    wrong_version.extend_from_slice(b"Kaydara FBX Binary  \x00");
    wrong_version.extend_from_slice(&[0x1a, 0x00]);
    wrong_version.extend_from_slice(&6100u32.to_le_bytes());
    wrong_version.extend_from_slice(&[0u8; 128]);
    assert!(quick3d::formats::inspect_fbx_slice(&wrong_version).is_err());

    let missing = TempAsset::missing("fbx");
    assert!(quick3d::formats::inspect_fbx_file(&missing.path).is_err());
    let wrong_ext = TempAsset::new("bin", GARBAGE);
    assert!(quick3d::formats::inspect_fbx_file(&wrong_ext.path).is_err());
}

// ---------------------------------------------------------------------------
// COLLADA
// ---------------------------------------------------------------------------

#[cfg(feature = "format-dae")]
#[test]
fn dae_rejects_malformed_corrupt_and_truncated_inputs() {
    assert!(quick3d::formats::inspect_dae_str("").is_err());
    assert!(quick3d::formats::inspect_dae_str("not xml at all").is_err());
    assert!(quick3d::formats::inspect_dae_str("<COLLADA>").is_err());
    assert!(quick3d::formats::inspect_dae_str("<root><child></root>").is_err());
    assert!(quick3d::formats::inspect_dae_str("<?xml version=\"1.0\"?>").is_err());

    let missing = TempAsset::missing("dae");
    assert!(quick3d::formats::inspect_dae_file(&missing.path).is_err());
    let truncated = TempAsset::new(
        "dae",
        b"<?xml version=\"1.0\"?><COLLADA xmlns=\"http://www.collada.org/2005/11/COLLADASchema\"",
    );
    assert!(quick3d::formats::inspect_dae_file(&truncated.path).is_err());
    let wrong_ext = TempAsset::new("xml", b"<COLLADA></COLLADA>");
    assert!(quick3d::formats::inspect_dae_file(&wrong_ext.path).is_err());
}

// ---------------------------------------------------------------------------
// USD (USDA text)
// ---------------------------------------------------------------------------

#[cfg(feature = "format-usd")]
#[test]
fn usda_rejects_malformed_corrupt_and_truncated_inputs() {
    assert!(quick3d::formats::inspect_usda_str("").is_err());
    assert!(quick3d::formats::inspect_usda_str("not usda").is_err());
    assert!(quick3d::formats::inspect_usda_str("#usda 1.0\ndef Xform \"Unclosed\"").is_err());
    assert!(quick3d::formats::inspect_usda_str("#usda 1.0\n(((").is_err());
    assert!(quick3d::formats::inspect_usda_str("#usda 2.0\n( )").is_err());
    // PXR-USDC binary header is currently unsupported by the text parser.
    assert!(quick3d::formats::inspect_usda_str("PXR-USDC\x00\x00\x08").is_err());

    let missing = TempAsset::missing("usda");
    assert!(quick3d::formats::inspect_usda_file(&missing.path).is_err());
    let wrong_ext = TempAsset::new("txt", b"this is not usda");
    assert!(quick3d::formats::inspect_usda_file(&wrong_ext.path).is_err());
    // Non-UTF8 bytes should surface as a read error.
    let binary = TempAsset::new("usda", &[0xff, 0xfe, 0xfd]);
    assert!(quick3d::formats::inspect_usda_file(&binary.path).is_err());
}

// ---------------------------------------------------------------------------
// STL
// ---------------------------------------------------------------------------

#[cfg(feature = "format-stl")]
#[test]
fn stl_rejects_malformed_corrupt_and_truncated_inputs() {
    let load = |bytes: &[u8]| {
        quick3d::formats::load_stl_scene(&mut std::io::Cursor::new(bytes), "negative").is_err()
    };
    assert!(load(EMPTY));
    assert!(load(GARBAGE));
    assert!(load(b"solid empty\nendsolid empty"));
    assert!(load(b"solid bad\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\n"));
    let mut truncated_binary = Vec::new();
    truncated_binary.extend_from_slice(&[0u8; 80]);
    truncated_binary.extend_from_slice(&1u32.to_le_bytes());
    // Claims one triangle but has no facet payload.
    assert!(load(&truncated_binary));
    // Binary STL declaring zero triangles.
    let mut zero_triangles = Vec::new();
    zero_triangles.extend_from_slice(&[0u8; 80]);
    zero_triangles.extend_from_slice(&0u32.to_le_bytes());
    assert!(load(&zero_triangles));

    let missing = TempAsset::missing("stl");
    assert!(quick3d::formats::load_stl_file(&missing.path).is_err());
    let corrupt = TempAsset::new("stl", GARBAGE);
    assert!(quick3d::formats::load_stl_file(&corrupt.path).is_err());
}

// ---------------------------------------------------------------------------
// PLY
// ---------------------------------------------------------------------------

#[cfg(feature = "format-ply")]
#[test]
fn ply_rejects_malformed_corrupt_and_truncated_inputs() {
    assert!(quick3d::formats::inspect_ply_slice(EMPTY).is_err());
    assert!(quick3d::formats::inspect_ply_slice(GARBAGE).is_err());
    assert!(quick3d::formats::inspect_ply_slice(b"ply\nformat ascii 1.0\n").is_err());
    assert!(quick3d::formats::inspect_ply_slice(
        b"ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nend_header\n0 0 0\n"
    )
    .is_err());
    assert!(quick3d::formats::inspect_ply_slice(
        b"ply\nformat binary_little_endian 1.0\nelement vertex 3\nproperty float x\nend_header\n\x00"
    )
    .is_err());

    let missing = TempAsset::missing("ply");
    assert!(quick3d::formats::inspect_ply_file(&missing.path).is_err());
    let corrupt = TempAsset::new("ply", GARBAGE);
    assert!(quick3d::formats::inspect_ply_file(&corrupt.path).is_err());
}

// ---------------------------------------------------------------------------
// Blender .blend
// ---------------------------------------------------------------------------

#[cfg(feature = "format-blend")]
#[test]
fn blend_rejects_malformed_corrupt_and_truncated_inputs() {
    let missing = TempAsset::missing("blend");
    assert!(quick3d::formats::inspect_blend_file(&missing.path).is_err());

    let empty = TempAsset::new("blend", EMPTY);
    assert!(quick3d::formats::inspect_blend_file(&empty.path).is_err());

    let garbage = TempAsset::new("blend", GARBAGE);
    assert!(quick3d::formats::inspect_blend_file(&garbage.path).is_err());

    let truncated_header = TempAsset::new("blend", b"BLENDER-v402");
    assert!(quick3d::formats::inspect_blend_file(&truncated_header.path).is_err());

    let wrong_ext = TempAsset::new("txt", b"BLENDER-v402");
    assert!(quick3d::formats::inspect_blend_file(&wrong_ext.path).is_err());
}

// ---------------------------------------------------------------------------
// 3MF
// ---------------------------------------------------------------------------

#[cfg(feature = "format-3mf")]
#[test]
fn three_mf_rejects_malformed_corrupt_and_truncated_inputs() {
    let load = |bytes: &[u8]| {
        quick3d::formats::load_3mf_scene(std::io::Cursor::new(bytes.to_vec())).is_err()
    };
    assert!(load(EMPTY));
    assert!(load(GARBAGE));
    // Truncated ZIP end-of-central-directory record.
    assert!(load(b"PK\x03\x04"));
    let mut truncated_zip = Vec::new();
    truncated_zip.extend_from_slice(b"PK\x05\x06");
    truncated_zip.extend_from_slice(&[0u8; 8]);
    assert!(load(&truncated_zip));
    // ZIP local file header with no payload.
    let mut empty_entry = Vec::new();
    empty_entry.extend_from_slice(b"PK\x03\x04");
    empty_entry.extend_from_slice(&[0u8; 26]);
    assert!(load(&empty_entry));

    let missing = TempAsset::missing("3mf");
    assert!(quick3d::formats::load_3mf_file(&missing.path).is_err());
    let corrupt = TempAsset::new("3mf", GARBAGE);
    assert!(quick3d::formats::load_3mf_file(&corrupt.path).is_err());
}

// ---------------------------------------------------------------------------
// KTX2
// ---------------------------------------------------------------------------

#[cfg(feature = "format-ktx2")]
#[test]
fn ktx2_rejects_malformed_corrupt_and_truncated_inputs() {
    assert!(quick3d::formats::inspect_ktx2_slice(EMPTY).is_err());
    assert!(quick3d::formats::inspect_ktx2_slice(GARBAGE).is_err());
    assert!(quick3d::formats::inspect_ktx2_slice(b"\xabKTX 20\xbb\r\n\x1a\n").is_err());
    let mut truncated = Vec::new();
    truncated.extend_from_slice(b"\xabKTX 20\xbb\r\n\x1a\n");
    truncated.extend_from_slice(&[0u8; 12]);
    assert!(quick3d::formats::inspect_ktx2_slice(&truncated).is_err());
    // KTX1 magic should be rejected by the KTX2 container parser.
    let mut ktx1 = Vec::new();
    ktx1.extend_from_slice(b"\xabKTX 11\xbb\r\n\x1a\n");
    ktx1.extend_from_slice(&[0u8; 64]);
    assert!(quick3d::formats::inspect_ktx2_slice(&ktx1).is_err());

    let missing = TempAsset::missing("ktx2");
    assert!(quick3d::formats::inspect_ktx2_file(&missing.path).is_err());
    let corrupt = TempAsset::new("ktx2", GARBAGE);
    assert!(quick3d::formats::inspect_ktx2_file(&corrupt.path).is_err());
}

// ---------------------------------------------------------------------------
// Optional image decoders
// ---------------------------------------------------------------------------

#[cfg(feature = "image-webp")]
#[test]
fn webp_rejects_malformed_corrupt_and_truncated_inputs() {
    assert!(quick3d::dbloader::decode_image_bytes("bad.webp", EMPTY).is_err());
    assert!(quick3d::dbloader::decode_image_bytes("bad.webp", GARBAGE).is_err());
    // RIFF header declaring a WebP chunk with no payload.
    assert!(quick3d::dbloader::decode_image_bytes(
        "truncated.webp",
        b"RIFF\x24\x00\x00\x00WEBPVP8 "
    )
    .is_err());
    assert!(quick3d::dbloader::decode_image_bytes("bad.unknownext", GARBAGE).is_err());
}

#[cfg(feature = "image-hdr")]
#[test]
fn hdr_rejects_malformed_corrupt_and_truncated_inputs() {
    assert!(quick3d::dbloader::decode_image_bytes("bad.hdr", EMPTY).is_err());
    assert!(quick3d::dbloader::decode_image_bytes("bad.hdr", GARBAGE).is_err());
    assert!(quick3d::dbloader::decode_image_bytes("truncated.hdr", b"#?RADIANCE\n").is_err());
    assert!(quick3d::dbloader::decode_image_bytes(
        "truncated.hdr",
        b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 4 +X 4\n"
    )
    .is_err());
    assert!(quick3d::dbloader::decode_image_bytes("bad.unknownext", GARBAGE).is_err());
}

#[cfg(feature = "image-tiff")]
#[test]
fn tiff_rejects_malformed_corrupt_and_truncated_inputs() {
    assert!(quick3d::dbloader::decode_image_bytes("bad.tiff", EMPTY).is_err());
    assert!(quick3d::dbloader::decode_image_bytes("bad.tiff", GARBAGE).is_err());
    assert!(quick3d::dbloader::decode_image_bytes("truncated.tiff", b"II*\x00").is_err());
    assert!(quick3d::dbloader::decode_image_bytes("truncated.tif", b"MM\x00*\x00\x00\x00\x08").is_err());
    assert!(quick3d::dbloader::decode_image_bytes("bad.unknownext", GARBAGE).is_err());
}

#[cfg(feature = "image-exr")]
#[test]
fn exr_rejects_malformed_corrupt_and_truncated_inputs() {
    assert!(quick3d::dbloader::decode_image_bytes("bad.exr", EMPTY).is_err());
    assert!(quick3d::dbloader::decode_image_bytes("bad.exr", GARBAGE).is_err());
    assert!(quick3d::dbloader::decode_image_bytes("truncated.exr", b"v/1\x01\x00\x00\x00").is_err());
    let mut truncated_header = Vec::new();
    truncated_header.extend_from_slice(&[0x76, 0x2f, 0x31, 0x01]);
    truncated_header.extend_from_slice(&2u32.to_le_bytes());
    truncated_header.extend_from_slice(&[0u8; 8]);
    assert!(quick3d::dbloader::decode_image_bytes("truncated.exr", &truncated_header).is_err());
    assert!(quick3d::dbloader::decode_image_bytes("bad.unknownext", GARBAGE).is_err());
}

#[cfg(feature = "image-dds")]
#[test]
fn dds_rejects_malformed_corrupt_and_truncated_inputs() {
    assert!(quick3d::dbloader::decode_image_bytes("bad.dds", EMPTY).is_err());
    assert!(quick3d::dbloader::decode_image_bytes("bad.dds", GARBAGE).is_err());
    assert!(quick3d::dbloader::decode_image_bytes("bad.dds", b"DDS bad").is_err());
    let mut truncated = Vec::new();
    truncated.extend_from_slice(b"DDS ");
    truncated.extend_from_slice(&[0u8; 20]);
    assert!(quick3d::dbloader::decode_image_bytes("truncated.dds", &truncated).is_err());
    assert!(quick3d::dbloader::decode_image_bytes("bad.unknownext", GARBAGE).is_err());
}

#[cfg(feature = "image-qoi")]
#[test]
fn qoi_rejects_malformed_corrupt_and_truncated_inputs() {
    assert!(quick3d::dbloader::decode_image_bytes("bad.qoi", EMPTY).is_err());
    assert!(quick3d::dbloader::decode_image_bytes("bad.qoi", GARBAGE).is_err());
    assert!(quick3d::dbloader::decode_image_bytes("truncated.qoi", b"qoif").is_err());
    let mut truncated = Vec::new();
    truncated.extend_from_slice(b"qoif");
    truncated.extend_from_slice(&2u32.to_be_bytes());
    truncated.extend_from_slice(&2u32.to_be_bytes());
    truncated.extend_from_slice(&[4, 0]);
    assert!(quick3d::dbloader::decode_image_bytes("truncated.qoi", &truncated).is_err());
    assert!(quick3d::dbloader::decode_image_bytes("bad.unknownext", GARBAGE).is_err());
}
