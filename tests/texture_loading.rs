// Copyright (C) 2016-2026 Chris Liebert
// Integration tests for texture decoding (RGB vs RGBA, formats, errors, and optional sqlite BLOBs).

use std::fs;
use std::path::Path;

use quick3d::common::ImageBlob;
use quick3d::dbloader::{decode_image_blob, decode_image_bytes, detect_image_format};

fn crc32(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &byte in data {
        crc ^= byte as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

fn adler32(data: &[u8]) -> u32 {
    let mut s1: u32 = 1;
    let mut s2: u32 = 0;
    for &byte in data {
        s1 = (s1 + byte as u32) % 65521;
        s2 = (s2 + s1) % 65521;
    }
    (s2 << 16) | s1
}

fn zlib_stored(raw: &[u8]) -> Vec<u8> {
    assert!(raw.len() <= u16::MAX as usize);
    let len = raw.len() as u16;
    let mut out = Vec::with_capacity(raw.len() + 11);
    out.push(0x78); // CMF: deflate, 32K window
    out.push(0x01); // FLG: no dict, fastest, FCHECK passes for 0x7801
    out.push(0x01); // BFINAL=1, BTYPE=00 (uncompressed stored block)
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(&(!len).to_le_bytes());
    out.extend_from_slice(raw);
    out.extend_from_slice(&adler32(raw).to_be_bytes());
    out
}

fn push_png_chunk(out: &mut Vec<u8>, chunk_type: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    let mut crc_buf = Vec::with_capacity(4 + data.len());
    crc_buf.extend_from_slice(chunk_type);
    crc_buf.extend_from_slice(data);
    out.extend_from_slice(&crc_buf);
    out.extend_from_slice(&crc32(&crc_buf).to_be_bytes());
}

/// Encode a minimal valid PNG using color_type 2 (RGB, 3 bytes/px) or 6 (RGBA, 4 bytes/px).
fn encode_png(width: u32, height: u32, color_type: u8, pixels: &[u8]) -> Vec<u8> {
    let bpp = match color_type {
        2 => 3usize,
        6 => 4usize,
        _ => panic!("unsupported color_type {color_type}"),
    };
    let row_bytes = width as usize * bpp;
    assert_eq!(pixels.len(), row_bytes * height as usize);

    let mut raw_scanlines = Vec::with_capacity((row_bytes + 1) * height as usize);
    for y in 0..height as usize {
        raw_scanlines.push(0); // filter type 0 (None)
        raw_scanlines.extend_from_slice(&pixels[y * row_bytes..(y + 1) * row_bytes]);
    }

    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.push(8); // bit depth
    ihdr.push(color_type);
    ihdr.push(0); // compression
    ihdr.push(0); // filter
    ihdr.push(0); // interlace

    let mut out = Vec::new();
    out.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    push_png_chunk(&mut out, b"IHDR", &ihdr);
    push_png_chunk(&mut out, b"IDAT", &zlib_stored(&raw_scanlines));
    push_png_chunk(&mut out, b"IEND", &[]);
    out
}

/// Encode an uncompressed bottom-up 24-bit BGR (`BITMAPINFOHEADER`) or 32-bit BGRA (`BITMAPV4HEADER` with alpha mask) BMP.
fn encode_bmp(width: u32, height: u32, bpp: u16, rgba_top_down: &[[u8; 4]]) -> Vec<u8> {
    assert!(bpp == 24 || bpp == 32);
    assert_eq!(rgba_top_down.len(), (width * height) as usize);

    let use_v4_alpha = bpp == 32;
    let header_size: u32 = if use_v4_alpha { 108 } else { 40 };
    let pixel_offset: u32 = 14 + header_size;
    let bytes_per_pixel = (bpp / 8) as usize;
    let raw_row = width as usize * bytes_per_pixel;
    let padded_row = (raw_row + 3) & !3;
    let pixel_data_size = padded_row * height as usize;
    let file_size = pixel_offset as usize + pixel_data_size;

    let mut out = Vec::with_capacity(file_size);
    // BITMAPFILEHEADER (14 bytes)
    out.extend_from_slice(b"BM");
    out.extend_from_slice(&(file_size as u32).to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&pixel_offset.to_le_bytes());
    // BITMAPINFOHEADER / BITMAPV4HEADER
    out.extend_from_slice(&header_size.to_le_bytes());
    out.extend_from_slice(&(width as i32).to_le_bytes());
    out.extend_from_slice(&(height as i32).to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // planes
    out.extend_from_slice(&bpp.to_le_bytes());
    out.extend_from_slice(&(if use_v4_alpha { 3u32 } else { 0u32 }).to_le_bytes()); // BI_BITFIELDS vs BI_RGB
    out.extend_from_slice(&(pixel_data_size as u32).to_le_bytes());
    out.extend_from_slice(&2835i32.to_le_bytes());
    out.extend_from_slice(&2835i32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    if use_v4_alpha {
        out.extend_from_slice(&0x00FF_0000u32.to_le_bytes()); // red mask
        out.extend_from_slice(&0x0000_FF00u32.to_le_bytes()); // green mask
        out.extend_from_slice(&0x0000_00FFu32.to_le_bytes()); // blue mask
        out.extend_from_slice(&0xFF00_0000u32.to_le_bytes()); // alpha mask
        out.extend_from_slice(&0x7352_4742u32.to_le_bytes()); // LCS_sRGB
        out.extend_from_slice(&[0u8; 48]); // endpoints + gamma
    }

    for y in (0..height as usize).rev() {
        for x in 0..width as usize {
            let [r, g, b, a] = rgba_top_down[y * width as usize + x];
            out.push(b);
            out.push(g);
            out.push(r);
            if bpp == 32 {
                out.push(a);
            }
        }
        for _ in raw_row..padded_row {
            out.push(0);
        }
    }
    out
}

/// Encode an uncompressed top-left origin 24-bit or 32-bit TGA.
fn encode_tga(width: u16, height: u16, bpp: u8, rgba_top_down: &[[u8; 4]]) -> Vec<u8> {
    assert!(bpp == 24 || bpp == 32);
    assert_eq!(rgba_top_down.len(), width as usize * height as usize);

    let mut out = Vec::with_capacity(18 + rgba_top_down.len() * (bpp / 8) as usize);
    out.push(0); // id length
    out.push(0); // color map type
    out.push(2); // uncompressed true-color
    out.extend_from_slice(&[0; 5]); // color map spec
    out.extend_from_slice(&0u16.to_le_bytes()); // x origin
    out.extend_from_slice(&0u16.to_le_bytes()); // y origin
    out.extend_from_slice(&width.to_le_bytes());
    out.extend_from_slice(&height.to_le_bytes());
    out.push(bpp);
    // Bit 5 = top-left origin; low 4 bits = attribute (alpha) bit count
    out.push(0x20 | if bpp == 32 { 8 } else { 0 });

    for &[r, g, b, a] in rgba_top_down {
        out.push(b);
        out.push(g);
        out.push(r);
        if bpp == 32 {
            out.push(a);
        }
    }
    out
}

#[test]
fn png_rgb_and_rgba_preserve_channels_and_alpha() {
    let rgb_pixels = [
        255, 0, 0,   // red
        0, 255, 0,   // green
        0, 0, 255,   // blue
        128, 64, 32, // brown
    ];
    let rgb_png = encode_png(2, 2, 2, &rgb_pixels);
    let rgb_img = decode_image_bytes("albedo_rgb.png", &rgb_png).expect("decode RGB PNG");
    assert_eq!(rgb_img.color().has_alpha(), false);
    assert_eq!(rgb_img.to_rgba8().as_raw(), &[
        255, 0, 0, 255,
        0, 255, 0, 255,
        0, 0, 255, 255,
        128, 64, 32, 255,
    ]);

    let rgba_pixels = [
        255, 0, 0, 0,     // fully transparent
        0, 255, 0, 64,    // semi-transparent
        0, 0, 255, 192,   // mostly opaque
        128, 64, 32, 255, // fully opaque
    ];
    let rgba_png = encode_png(2, 2, 6, &rgba_pixels);
    let blob = ImageBlob {
        name: "foliage_rgba.PNG".to_string(),
        image: rgba_png,
    };
    let rgba_img = decode_image_blob(&blob).expect("decode RGBA PNG blob");
    assert!(rgba_img.color().has_alpha());
    assert_eq!(rgba_img.to_rgba8().as_raw(), &rgba_pixels);
}

#[test]
fn bmp_24_and_32_bit_decode_correctly() {
    let pixels = [
        [200, 50, 10, 0],
        [10, 200, 50, 127],
        [50, 10, 200, 200],
        [255, 255, 255, 255],
    ];

    let bmp24 = encode_bmp(2, 2, 24, &pixels);
    let decoded24 = decode_image_bytes("tile_rgb.bmp", &bmp24).expect("decode 24-bit BMP");
    assert_eq!(decoded24.to_rgba8().as_raw(), &[
        200, 50, 10, 255,
        10, 200, 50, 255,
        50, 10, 200, 255,
        255, 255, 255, 255,
    ]);

    let bmp32 = encode_bmp(2, 2, 32, &pixels);
    let decoded32 = decode_image_bytes("tile_rgba.BMP", &bmp32).expect("decode 32-bit BMP");
    assert_eq!(decoded32.to_rgba8().as_raw(), &[
        200, 50, 10, 0,
        10, 200, 50, 127,
        50, 10, 200, 200,
        255, 255, 255, 255,
    ]);
}

#[test]
fn tga_24_and_32_bit_decode_via_extension() {
    let pixels = [
        [255, 16, 32, 0],
        [16, 255, 64, 128],
        [32, 64, 255, 240],
        [0, 0, 0, 255],
    ];

    let tga24 = encode_tga(2, 2, 24, &pixels);
    let decoded24 = decode_image_bytes("decal_rgb.tga", &tga24).expect("decode 24-bit TGA");
    assert_eq!(decoded24.to_rgba8().as_raw(), &[
        255, 16, 32, 255,
        16, 255, 64, 255,
        32, 64, 255, 255,
        0, 0, 0, 255,
    ]);

    let tga32 = encode_tga(2, 2, 32, &pixels);
    let decoded32 = decode_image_bytes("decal_rgba.TGA", &tga32).expect("decode 32-bit TGA");
    assert_eq!(decoded32.to_rgba8().as_raw(), &[
        255, 16, 32, 0,
        16, 255, 64, 128,
        32, 64, 255, 240,
        0, 0, 0, 255,
    ]);
}

#[test]
fn repo_tracked_png_textures_decode() {
    for rel in [
        "ffi/Lua/textures/debug.png",
        "ffi/Lua/textures/DEFAULT_BLANK_TEXTURE.png",
    ] {
        let path = Path::new(rel);
        assert!(path.is_file(), "expected tracked texture {rel} to exist");
        let bytes = fs::read(path).expect("read tracked PNG");
        let img = decode_image_bytes(rel, &bytes).expect("decode tracked PNG");
        let rgba = img.to_rgba8();
        assert!(rgba.width() > 0 && rgba.height() > 0);
    }
}

#[test]
fn unsupported_and_corrupt_texture_blobs_return_errors() {
    // Unknown extensions return None from detect_image_format; known-but-disabled
    // image crate formats (dds, exr, webp) return Some(...) and fail during decode.
    assert_eq!(detect_image_format("material.unknown_fmt"), None);
    assert!(detect_image_format("material.dds").is_some());

    for (name, bytes) in [
        ("empty.png", &[][..]),
        ("corrupt.png", &b"\x89PNG\r\n\x1a\nbad"[..]),
        ("unsupported.dds", &b"DDS \x7c\x00\x00\x00"[..]),
        ("unsupported.exr", &b"\x76\x2f\x31\x01"[..]),
        ("unsupported.webp", &b"RIFF\x00\x00\x00\x00WEBP"[..]),
        ("unknown.bin", &b"not an image"[..]),
    ] {
        let blob = ImageBlob {
            name: name.to_string(),
            image: bytes.to_vec(),
        };
        assert!(
            decode_image_blob(&blob).is_err(),
            "expected decode error for {name}"
        );
    }
}

#[cfg(feature = "sqlite")]
#[test]
fn sqlite_dbloader_missing_or_invalid_db_errors_and_optional_fixture() {
    use quick3d::dbloader::DBLoader;

    let loader = DBLoader::new("nonexistent_texture_fixture.db");
    if let Ok(db) = loader {
        assert!(db.load_scene().is_err());
    }

    // Check optional local test database if present (never hard-fails in CI without a DB fixture).
    let candidate = Path::new("models/test_textures.db");
    if candidate.is_file() {
        let db = DBLoader::new(candidate.to_str().unwrap()).expect("open test_textures.db");
        let scene = db.load_scene().expect("load scene from test_textures.db");
        assert!(!scene.images.is_empty());
        for blob in &scene.images {
            let decoded = decode_image_blob(blob)
                .unwrap_or_else(|e| panic!("failed to decode sqlite blob '{}': {e}", blob.name));
            let rgba = decoded.to_rgba8();
            assert!(rgba.width() > 0 && rgba.height() > 0);
        }
    }
}
