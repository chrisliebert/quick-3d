# Asset format support

This matrix describes what Quick3D can actually read today. “Scene load” means
the importer creates Quick3D mesh/material/image data; “inspection” means it
parses the file and returns summary metadata without producing a renderable
scene. Formats that are feature-gated are not compiled unless their feature is
enabled.

## Model and scene inputs

| Format | Extensions | Cargo feature | Current support |
| :--- | :--- | :--- | :--- |
| Wavefront | `.obj`, `.mtl` | Built in (`tobj`) | Scene load: triangulated geometry, normals/UVs, diffuse material values, and supported material texture references. Missing normals are generated. |
| glTF 2.0 | `.gltf`, `.glb` | `format-gltf` | Inspection only: parses the document/container and reports scene, node, mesh, material, image, and buffer counts. Does not create a Quick3D `Scene`. |
| FBX | Binary `.fbx` | `format-fbx` | Inspection only: binary FBX 7.4+ event parsing and node/version counts. ASCII FBX and scene conversion are not supported. |
| COLLADA | `.dae` | `format-dae` | Inspection only: parses XML and reports geometry, material, and visual-scene counts. Does not create a Quick3D `Scene`. |
| OpenUSD | `.usda` | `format-usd` | Inspection only: parses USDA text and reports root/default-prim metadata. USDC/USDZ and scene conversion are not supported. |
| STL | ASCII/binary `.stl` | `format-stl` | Scene load: triangle geometry, normals, bounds, and a default material. STL colors/material extensions are not imported. |
| PLY | ASCII/binary `.ply` | `format-ply` | Inspection only: reports vertex/face counts and encoding. Does not create a Quick3D `Scene`. |
| Blender | Uncompressed `.blend` | `format-blend` | Inspection only: reports object, mesh, and material counts. Compressed files and scene conversion are not supported. |
| 3D Manufacturing Format | `.3mf` | `format-3mf` | Scene load: triangle geometry and a default material. 3MF colors, textures, component/build transforms, and other metadata are not imported. |
| Khronos Texture 2 | `.ktx2` | `format-ktx2` | Container inspection only: validates the header and reports dimensions, mip-level count, and Vulkan format. It does not decode/upload texture payloads. |

## Raster images

All listed image formats decode to `image::DynamicImage` through
`dbloader::decode_image_bytes`; PNG decoding also retains the existing duplicate
`iCCP` chunk sanitization fallback.

| Format | Extensions | Cargo feature | Current support |
| :--- | :--- | :--- | :--- |
| PNG | `.png` | Built in (`image/png`) | Decode. |
| JPEG | `.jpg`, `.jpeg` | Built in (`image/jpeg`) | Decode. |
| TGA | `.tga` | Built in (`image/tga`) | Decode. |
| BMP | `.bmp` | Built in (`image/bmp`) | Decode. |
| WebP | `.webp` | `image-webp` | Decode. |
| Radiance HDR | `.hdr` | `image-hdr` | Decode. |
| TIFF | `.tif`, `.tiff` | `image-tiff` | Decode. |
| OpenEXR | `.exr` | `image-exr` | Decode. |
| DirectDraw Surface | `.dds` | `image-dds` | Decode through the `image` crate; renderer/GPU upload of compressed DDS blocks is not provided. |
| Quite OK Image | `.qoi` | `image-qoi` | Decode. |

## Quick3D scene storage

These are Quick3D serialization formats, not general-purpose model importers.
They are read/write and exercised using a downloaded OBJ scene by the end-to-end
test.

| Format | Extension | Cargo feature | Current support |
| :--- | :--- | :--- | :--- |
| Quick3D binary scene | `.bin` | Built in | Read/write scene data. |
| Legacy compressed Quick3D scene | `.bin.gz` | Built in | Read/write zlib-compressed scene data. |
| Quick3D Q3D2 cache | `.q3d2.bin` | Built in | Read/write cached scene data. |
| Quick3D SQLite scene | `.db` | `sqlite` | Read/write Quick3D's own SQLite scene schema. This is not a generic SQLite asset importer. |

## Feature bundles and end-to-end checks

- `all-model-formats` enables the optional glTF, FBX, COLLADA, USDA, STL, PLY,
  Blender, and 3MF features.
- `all-image-formats` enables KTX2 inspection and the optional WebP, HDR, TIFF,
  EXR, DDS, and QOI decoders. PNG, JPEG, TGA, and BMP are enabled by default.
- `all-formats` combines those two bundles; it does not enable `sqlite`.
- `asset-format-e2e` opts into the integration target that requires downloaded
  fixtures; ordinary `cargo test` remains offline and fixture-independent.

Run the end-to-end suite with:

```powershell
python scripts\test_format_assets.py
```

The runner downloads public sample files listed by
`python scripts\setup_format_test_assets.py --list` into the gitignored
`models/formats/` directory, then runs integration tests with `all-formats` and
`asset-format-e2e`.
The tests require every downloaded fixture and exercise the relevant decode,
inspection, scene-load, or scene-storage path. Existing unit tests also retain
small generated fixtures for parser edge cases. The fixture list records the
upstream source and license for each downloaded file.

The SQLite scene round-trip test is feature-gated because `rusqlite` uses the
system SQLite library in this project. On a host with SQLite development
libraries installed, run
`cargo test --features "sqlite asset-format-e2e" --test asset_formats_e2e downloaded_obj_scene_roundtrips_quick3d_sqlite`.
