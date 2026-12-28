# Asset format support

This matrix describes what Quick3D can actually import today. “Scene load”
means the importer creates Quick3D mesh/material/image data; “inspection”
means it parses the file and returns summary metadata without producing a
renderable scene. Export support and the underlying dependency writers are
listed separately below. Formats that are feature-gated are not compiled
unless their feature is enabled. The implementation is in
[formats.rs](../src/assets/formats.rs), [export.rs](../src/assets/export.rs),
[objloader.rs](../src/assets/objloader.rs), [dbloader.rs](../src/assets/dbloader.rs), and
[scene/mod.rs](../src/scene/mod.rs); renderer texture conversion is in
[renderer/mod.rs](../src/renderer/mod.rs).

## Model, scene, and texture-container formats

| Format | Extensions | Cargo feature | Public API | Current support |
| :--- | :--- | :--- | :--- | :--- |
| Wavefront | `.obj`, `.mtl` | Built in (`tobj`) | `objloader::load_obj_scene`; cached `scene::Scene::from_obj_file` | Scene load: triangulated, single-index geometry; positions, normals, UVs, diffuse values, partial PBR MTL values/maps, and resolved texture blobs. Missing normals are generated. No vertex colors, animation, or object hierarchy. |
| glTF 2.0 | `.gltf`, `.glb` | `format-gltf` | `formats::inspect_gltf_file`, `inspect_gltf_slice`; `load_gltf_file`, `load_gltf_slice` (return `GltfModel`) | Inspection: reports scene, node, mesh, material, image, and buffer counts. Scene load: default scene's node tree with local transforms, triangle primitives, PBR factors (`emissive`, `unlit`, `clearcoat`, `sheen`, `transmission`, `ior`), animation clips + blending/crossfade (`GltfAnimationPlayer`), skeletal skinning (`skins`), and morph targets / blend shapes (`mesh_morph_targets`). Embedded buffer data only; embedded image blobs are not yet decoded into `scene.images` (`emissive_texname`/`ao_texname` record URIs/names). See [glTF import](#gltf-import). |
| FBX | Binary `.fbx` | `format-fbx` | `formats::inspect_fbx_file`, `inspect_fbx_slice` | Binary FBX 7.4 event parsing and node/version counts only. Other parser variants, ASCII FBX, scene conversion, animation, and material extraction are unsupported. |
| COLLADA | `.dae` | `format-dae` | `formats::inspect_dae_file`, `inspect_dae_str` | XML document parsing and geometry/material/visual-scene counts only. No external resource resolution or Quick3D `Scene` conversion. |
| OpenUSD | `.usda` | `format-usd` | `formats::inspect_usda_file`, `inspect_usda_str` | USDA text parsing and root/default-prim metadata only. USDC/USDZ, layer composition, external references, and scene conversion are unsupported. |
| STL | ASCII/binary `.stl` | `format-stl` | `formats::load_stl_file`, `load_stl_scene` | Scene load: triangle geometry, input facet normals, computed bounds, and one default material. Vertices are duplicated per face corner; UVs are zero. STL colors/material extensions are not imported. |
| PLY | ASCII/binary `.ply` | `format-ply` | `formats::inspect_ply_file`, `inspect_ply_slice` | Reports vertex/face counts and encoding only. Vertex properties, face indices, colors, normals, and topology are not converted to a `Scene`. |
| Blender | Uncompressed `.blend` | `format-blend` | `formats::inspect_blend_file` | Reports counts of OB/ME/MA datablocks. Compressed files are not supported by the underlying crate. Does not traverse scene reachability or convert geometry, materials, textures, or animation. |
| 3D Manufacturing Format | `.3mf` | `format-3mf` | `formats::load_3mf_file`, `load_3mf_scene` | Scene load from mesh resources and triangle indices with generated flat-per-triangle normals and one default material. Object/build transforms, units, colors, materials, textures, and other metadata are not applied/imported. |
| Khronos Texture 2 | `.ktx2` | `format-ktx2` | `formats::inspect_ktx2_file`, `inspect_ktx2_slice` | Container/header inspection only: reports dimensions, mip-level count, and optional Vulkan format. No KTX2 image decode, transcoding, or GPU upload. |

## glTF import

With `format-gltf` enabled, `formats::load_gltf_file(path)` and
`formats::load_gltf_slice(bytes)` return a `formats::GltfModel`:

| Field | Type | Contents |
| :--- | :--- | :--- |
| `scene` | `scene::Scene` | One `Mesh` per triangle primitive, each with an identity matrix. Materials come from PBR base color, metallic, and roughness factors and the alpha mode; `images` is always empty. |
| `graph` | `scenegraph::SceneGraph` | The node tree of the default scene. World transforms are refreshed before the model is returned. |
| `nodes` | `Vec<Option<usize>>` | `nodes[i]` is the graph node id of glTF node `i`, or `None` when that node is outside the imported scene. |
| `animations` | `Vec<GltfAnimationClip>` | Animation clips in asset order. See [Animation clips](#animation-clips). |

The tree is rooted at a node named `gltf_root`. Each glTF node becomes a
`scenegraph::SceneGraphNode` with its local translation, rotation, and scale
(from either TRS or a matrix transform) and its parent/child links. Each
triangle primitive attached to a node becomes a child node named
`<node name>_<mesh index>` whose `mesh_index` refers to `scene.meshes`. A node
with several primitives gets several children, and a mesh instanced by two
nodes gets a separate `Mesh` per instance. To place a mesh, walk from
`gltf_root` to its node and multiply the local matrices, or read the node's
`world_transform`. Nodes are named from the glTF `name` or `gltf_node_<index>`
when unnamed.

When the file declares no scene, every root node is imported. Only embedded
buffer data is read (a GLB `BIN` chunk or a `data:` URI); any external `.bin`
buffer makes the load fail with an error. Primitives whose mode is not
triangles are skipped. Missing normals become `(0, 0, 1)` and missing texture
coordinates become zero.

### Animation clips

The loader imports every glTF animation into `GltfModel::animations`. Clips
are stored as keyframes; `GltfAnimationPlayer` evaluates and applies them.
See [Playing clips](#playing-clips) below.

| Type | Fields | Meaning |
| :--- | :--- | :--- |
| `GltfAnimationClip` | `name`, `channels`, `samplers` | One glTF animation. Unnamed clips are called `gltf_animation_<index>`. |
| `GltfAnimationChannel` | `sampler`, `node`, `path` | Links one sampler to one node property. `sampler` indexes the clip's `samplers`. `node` is the target's graph node id, or `None` when the target is outside the imported scene. |
| `GltfAnimationSampler` | `times`, `values`, `component_count`, `interpolation` | `times` holds one keyframe time per key. `values` holds the flattened output. It is `times.len() * component_count` long for `Linear` and `Step`, and `times.len() * 3 * component_count` long for `CubicSpline`. |
| `GltfAnimationPath` | `Translation`, `Rotation`, `Scale`, `Weights` | Node property a channel drives. |
| `GltfInterpolation` | `Linear`, `Step`, `CubicSpline` | Keyframe interpolation mode, stored as declared. |

Supported clip types are node translation (3 values per key), rotation (4,
quaternion xyzw), and scale (3), each with linear, step, or cubic-spline
interpolation.

For linear and step samplers, each key contributes one value of
`component_count` floats. For a cubic-spline sampler, each key contributes
three blocks of `component_count` floats, in this order:

1. the in-tangent,
2. the value,
3. the out-tangent.

So key `i` occupies
`values[3 * i * component_count .. 3 * (i + 1) * component_count]`,
with the in-tangent first, the value second, and the out-tangent third.
`component_count` is 3 for translation and scale and 4 for rotation.
Cubic-spline components are stored exactly as authored, and rotation values
are not normalised at load time.

A sampler that drives morph target weights makes the whole load
fail with an error, so `GltfAnimationPath::Weights` never appears in a
successfully loaded clip and there are no morph targets.

### Playing clips

`formats::GltfAnimationPlayer` plays one clip at a time. Create it with
`GltfAnimationPlayer::new(&model)`, which copies `GltfModel::animations` and
selects the first clip, or with `GltfAnimationPlayer::from_clips(clips)`.
Playback starts at speed `1.0` with looping on.

| Method | Meaning |
| :--- | :--- |
| `clip_names` | Names of the available clips, in asset order. |
| `current_clip` | Name of the selected clip, or `None` when there is none. |
| `select_clip(name)` | Select the clip with that name and rewind to its start. Returns `false` and keeps the current selection when no clip has that name. |
| `select_clip_index(index)` | Select the clip at that index and rewind to its start. Returns `false` and keeps the current selection when the index is out of range. |
| `speed`, `set_speed(speed)` | Playback speed multiplier. `set_speed` ignores non-finite and zero values. Negative values are accepted but do not play the clip in reverse: the next `update` puts the clip back at its start and marks it finished. |
| `looping`, `set_looping(looping)` | Whether playback wraps to the start at the end of the clip. |
| `time`, `seek(time)` | Current playback time within the selected clip, in seconds. `seek` clamps to the clip duration and ignores non-finite values. |
| `duration` | Duration of the selected clip in seconds, which is the latest keyframe time across its samplers, or `None` when no clip is selected. |
| `is_finished` | Whether a non-looping clip has reached its end. |
| `update(delta)` | Advance playback by `delta` seconds, scaled by the speed. A looping clip wraps around; a non-looping clip stops at its end and `is_finished` becomes `true`. Non-finite `delta` is ignored, and a finished clip does not advance. |
| `apply(graph)` | Write the evaluated local translation, rotation, and scale into the `SceneGraph` nodes the channels target. Returns the number of channels applied. |

`apply` interpolates between keys with linear interpolation for `Linear`,
holds the previous key's value for `Step`, and uses Hermite interpolation
with the key tangents for `CubicSpline`. It normalises each rotation it
writes. A channel is skipped when its target node is `None` or missing from
the graph, when its `component_count` does not match its path (4 for
rotation, 3 otherwise), or when its sampler has no keys, non-finite times
or values, or a `values` length that does not match `times`.

`apply` writes local transforms only. It does not refresh world transforms,
so call `SceneGraph::refresh_dirty_transforms` after it and before reading
`world_transform` or rendering:

```rust,no_run
let mut player = quick3d::formats::GltfAnimationPlayer::new(&model);
player.select_clip_index(0);
player.set_looping(true);
player.update(delta_seconds);
let applied = player.apply(&mut graph);
graph.refresh_dirty_transforms();
```

### Deferred glTF features

- **Skeletal skinning** is not implemented (backlog row B-064).
- **External `.bin` buffers** are not loaded; embed buffer data in the file.
- **Textures and images** are not imported; only material factors are.
- **Non-triangle primitives** (lines, points, triangle strips, fans) are skipped.
- **Cameras and lights** are not imported.

## 3D export and dependency writer support

The first Quick3D mesh exporters are in `quick3d::export`. They write triangle
geometry and bake each `Mesh.matrix` into vertex positions. They do not export
materials, textures, UVs, or scene hierarchy. The `format-*` feature for each
format must be enabled.

Per-format output:

- **STL** (`export::export_stl`) writes binary STL. It writes positions only
  plus a normal recomputed per facet; source vertex normals, UVs, and
  materials are dropped.
- **PLY** (`export::export_ply`) writes ASCII with positions, the same
  per-facet normal on every vertex, and triangle indices. Vertices are
  duplicated per triangle, so shared vertices are not preserved.
- **3MF** (`export::export_3mf`) writes one object per mesh, with vertices
  duplicated per triangle, no transform on the build items (mesh matrices are
  already baked into positions), and no material assignment. Empty meshes are
  skipped; a scene with no triangle geometry is an error.

All three reject meshes whose index count is not a multiple of three and
positions that are not finite after the mesh matrix is applied.

| Format | Existing dependency writer | Quick3D Scene export |
| :--- | :--- | :--- |
| Wavefront OBJ/MTL | `tobj` has no writer API. | Not implemented. |
| glTF/GLB | `gltf::json::Root` can serialize glTF JSON; the crate does not provide a complete scene exporter or GLB packager. | Not implemented. |
| FBX | `fbxcel` writes low-level binary FBX 7.4+; it does not provide a high-level Quick3D scene converter. | Not implemented. |
| COLLADA | `dae-parser::Document::write_to` serializes a COLLADA document. | Not implemented. |
| OpenUSD | `openusd` writes USDA text, USDC binary layers, and USDZ archives. | Not implemented. |
| STL | `stl_io::write_stl` writes binary STL. | `export::export_stl` writes triangle facets and recomputed facet normals. |
| PLY | `ply-rs-bw::writer::Writer::write_ply` writes ASCII or binary PLY. | `export::export_ply` writes ASCII positions, flat face normals, and triangle indices; vertices are duplicated per triangle. |
| Blender | `blend` is read-only. | Not implemented. |
| 3MF | `threemf::write` writes a 3MF ZIP package. | `export::export_3mf` writes one object per non-empty mesh, using millimeters. |
| KTX2 | `ktx2` provides a reader/parser, not a file writer. | Not implemented. |

The dependency writer APIs above are not themselves Quick3D exporters: formats
without a Quick3D API still need a conversion from `Scene` into each crate's
data model. OBJ writing would need a new serializer or another dependency.
Although glTF JSON can be serialized, producing a complete `.gltf`/`.glb`
requires generating valid accessors/buffers and packaging the buffer resources.
FBX, COLLADA, and USD need format-specific scene/document construction and
fidelity tests before they can be advertised as Quick3D exports.

The OBJ loader asks `tobj` to triangulate and unify face indices. It imports
`Kd`, dissolve (`d`), diffuse maps, and selected PBR conventions:
`Pr`/`map_Pr`, `Pm`/`map_Pm`, and normal/bump map references. `Tr` and dissolve
(`map_d`) textures are not imported. If a roughness map exists, the loader may
derive a BaseColor texture name using its naming heuristic. Dissolve below
`0.999` selects blend mode. Missing normals are generated; missing UVs become
zero. Texture references are resolved from `textures/`, the sibling
`../sdlgl3-wavefront/textures/`, the OBJ's directory, `models/`, and the
sibling model directory; a case-insensitive basename search is also tried in
the texture roots. Unresolved files are omitted rather than failing the import.
This is a convenience loader for OBJ/MTL, not a complete MTL implementation.

## Raster-image formats

All listed image formats decode to `image::DynamicImage` through
`dbloader::decode_image_bytes` / `decode_image_blob`. The decoder selects by a
recognized filename extension, then retries content detection if that fails.
This matters for formats such as TGA that do not have reliably detectable
magic bytes: pass a name ending in `.tga`. PNG decoding retains the duplicate
`iCCP` chunk sanitization fallback.

| Format | Extensions | Cargo feature | Public API | Current support |
| :--- | :--- | :--- | :--- | :--- |
| PNG | `.png` | Built in (`image/png`) | `dbloader::decode_image_bytes`, `decode_image_blob` | Decode to `DynamicImage`; duplicate iCCP chunks are sanitized on decode failure. |
| JPEG | `.jpg`, `.jpeg` | Built in (`image/jpeg`) | Same `dbloader` functions | Decode to `DynamicImage`; lossy source data stays lossy. |
| TGA | `.tga` | Built in (`image/tga`) | Same `dbloader` functions | Decode to `DynamicImage`; provide the extension because magic-byte guessing may not identify TGA. |
| BMP | `.bmp` | Built in (`image/bmp`) | Same `dbloader` functions | Decode to `DynamicImage`. |
| WebP | `.webp` | `image-webp` | Same `dbloader` functions | Decode to `DynamicImage`. |
| Radiance HDR | `.hdr` | `image-hdr` | Same `dbloader` functions | Decode to `DynamicImage`; renderer converts decoded images to 8-bit RGBA, so HDR precision is not retained for GPU textures. |
| TIFF | `.tif`, `.tiff` | `image-tiff` | Same `dbloader` functions | Decode to `DynamicImage`; multi-page TIFF selection is not exposed by Quick3D's helper. |
| OpenEXR | `.exr` | `image-exr` | Same `dbloader` functions | Decode to `DynamicImage`; high-dynamic-range precision is not retained by the renderer's 8-bit RGBA upload path. |
| DirectDraw Surface | `.dds` | `image-dds` | Same `dbloader` functions | Decode to `DynamicImage`; no direct compressed-block GPU upload or mip-chain preservation API. |
| Quite OK Image | `.qoi` | `image-qoi` | Same `dbloader` functions | Decode to `DynamicImage`. |

Image decoder features enable decoding; they do not guarantee that every
decoded pixel representation, HDR range, channel layout, or container mip level
is preserved by the renderer. Scene image blobs are decoded to RGBA8 for
standard scene texture uploads.

`image::DynamicImage::write_to` can encode PNG, JPEG, TGA, BMP, WebP, HDR,
TIFF, EXR, and QOI when the corresponding `image` features are enabled.
Quick3D does not yet expose a helper that writes its `ImageBlob`s as image
files; callers can decode pixels with `dbloader`, then use the image crate's
encoder. The DDS feature is decode-only, and KTX2 has no writer.

## Public API examples

Enable only the decoders/importers needed by an application:

```toml
[dependencies]
quick3d = { version = "0.2", default-features = false, features = [
    "format-stl",
    "image-webp",
] }
```

Then use the explicit API for each input family:

```rust,ignore
// OBJ/MTL loads a Quick3D Scene. from_obj_file uses the Q3D2 disk cache.
let obj_scene = quick3d::scene::Scene::from_obj_file("models/cube.obj")?;

// STL loads geometry into a Quick3D Scene when `format-stl` is enabled.
let stl_scene = quick3d::formats::load_stl_file("models/part.stl")?;

// glTF inspection (enable `format-gltf`) returns counts, not a Scene.
let gltf_summary = quick3d::formats::inspect_gltf_file("models/asset.glb")?;

// glTF loading returns geometry plus the node tree. nodes[i] maps glTF node i
// to its graph node id; clips hold keyframes that GltfAnimationPlayer plays back.
let model = quick3d::formats::load_gltf_file("models/asset.glb")?;
let root_id = model.graph.roots()[0];
let world = model.graph.node(root_id).unwrap().world_transform;
let clip = &model.animations[0];
let channel = &clip.channels[0];
let key_times = &clip.samplers[channel.sampler].times;

// Image helpers return decoded pixels; callers can process or upload them.
let bytes = std::fs::read("textures/albedo.webp")?;
let image = quick3d::dbloader::decode_image_bytes("albedo.webp", &bytes)?;

// Mesh export (enable the matching format feature); mesh transforms are baked
// into output positions and materials/textures are not exported.
let mut stl = std::io::BufWriter::new(std::fs::File::create("out.stl")?);
quick3d::export::export_stl(&obj_scene, &mut stl)?;
```

The byte-slice APIs accept already-read data. `inspect_dae_str` and
`inspect_usda_str` accept text; `load_stl_scene` takes a mutable `Read + Seek`
reader and a caller-provided mesh name; `load_3mf_scene` takes a `Read + Seek`
reader by value. File helpers open/read the named file. Errors from format
inspection and STL/3MF loading are currently `String`s, unlike `SceneError`
and `image::ImageError`.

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

The legacy `.bin` and `.bin.gz` formats are compatibility formats: they store
unindexed vertices (big-endian) and only material name, diffuse color, and
diffuse texture name. They do not preserve mesh indices or newer PBR/alpha
material fields, so an indexed mesh comes back with its vertices but an empty
index buffer. Mesh name, matrix, radius, center, and images are stored. Q3D2
(little-endian) preserves indexed meshes, mesh matrices, and images, but its
current material record also
stores only name, diffuse color, and diffuse texture name; it does not preserve
the full modern material fields. SQLite uses the legacy schema: indexed meshes
are expanded into per-index vertices, transforms and modern material fields
are not stored, and scene matrix values do not roundtrip.
Use these formats with those fidelity limits in mind. SQLite additionally
requires the native SQLite library/toolchain setup needed by `rusqlite`.

`Scene::from_binary_file` detects Q3D2 by its `Q3D2` magic and otherwise reads
the legacy stream. `from_compressed_binary_file` reads the zlib-compressed
legacy stream. `Scene::from_obj_file` resolves OBJ inputs and uses a best-effort
Q3D2 cache under `cache/`; it checks the OBJ and referenced MTL modification
times, but not texture modification times. `Scene::write_q3d2` and the
`to_binary_file` / `to_compressed_binary_file` methods write the corresponding
formats. Q3D2 can be read through `from_binary_file`; writing it requires a
writer passed to `write_q3d2`.

When `sqlite` is enabled, `dbloader::obj_to_sqlite` imports an OBJ and writes
Quick3D's SQLite schema; `save_scene_to_sqlite` writes an existing scene, and
`DBLoader::load_scene` reads one. `DBLoader::load_shader_sources` reads the
legacy shader tables; it is separate from asset importing.

## Feature bundles and end-to-end checks

- `all-model-formats` enables the optional glTF, FBX, COLLADA, USDA, STL, PLY,
  Blender, and 3MF features.
- `all-image-formats` enables KTX2 inspection and the optional WebP, HDR, TIFF,
  EXR, DDS, and QOI decoders/encoders. PNG, JPEG, TGA, and BMP are enabled by
  default; DDS is decode-only.
- `all-formats` combines those two bundles; it does not enable `sqlite`.
- `asset-format-e2e` opts into the integration target that requires downloaded
  fixtures; ordinary `cargo test` remains offline and fixture-independent.

Run the end-to-end suite with the downloader in
[setup_format_test_assets.py](../scripts/setup_format_test_assets.py) and the
runner in [test_format_assets.py](../scripts/test_format_assets.py):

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
Generated-mesh export round trips are offline and run with
`cargo test --features all-formats --test asset_export`.

The SQLite scene round-trip test is feature-gated because `rusqlite` uses the
system SQLite library in this project. On a host with SQLite development
libraries installed, run
`cargo test --features "sqlite asset-format-e2e" --test asset_formats_e2e downloaded_obj_scene_roundtrips_quick3d_sqlite`.

## Known functionality gaps

These are implementation gaps, not format guarantees. They are ordered by how
much they limit applications that need to load or write real assets:

1. **No general model-import API.** Most optional 3D packages currently expose
inspection and loading. Most optional 3D packages currently expose
   metadata inspection only (FBX, COLLADA, USDA, PLY, Blender); glTF loads
   geometry, its node tree, and animation clips, and
   `GltfAnimationPlayer` plays back node transforms, but there is no
   skinning. A
   common `load_asset` dispatcher is absent. OBJ, STL, 3MF, and glTF currently
   create renderable scenes;
   OBJ is the only importer with an MTL path.
2. **Partial geometry imports.** 3MF ignores build/component transforms, units,
   and material/color resources. STL does not import colors/materials or UVs.
   PLY does not yet convert vertex/face payloads to a `Scene`.
3. **Texture-container path is incomplete.** KTX2 only reports container
   metadata; it does not decode, transcode, or upload levels. Raster HDR/EXR
   decode works, but renderer uploads quantize them to RGBA8. DDS has no
   direct compressed GPU/mipmap path.
4. **OBJ texture/cache correctness.** Missing or unresolved MTL texture files
   are silently omitted from the `Scene`; the OBJ cache freshness check ignores
   texture-file changes. Cache read/write failures are best-effort and do not
   fail the OBJ load.
5. **Scene storage is not full-fidelity.** The legacy and Q3D2 material records
   do not persist modern PBR/alpha material fields. Legacy binary also loses
   index buffers; SQLite loses indices, transforms, and modern material fields.
   There is no general versioned serialization migration for all current
   `Scene` fields.
6. **Importer-wide behavior gaps.** Units and coordinate-system conversion,
Skeletal skinning, morph targets, instancing,
cameras/lights, and material
   extensions are not represented by the current importer APIs. Format-specific
   support should be added only alongside fixtures and explicit fidelity tests.
7. **Limited model export.** Quick3D currently exports geometry only to STL,
   PLY, and 3MF. Other dependency writers are not wrapped in Scene exporters;
   OBJ, glTF/GLB, FBX, COLLADA, and USD exports remain unavailable. The current
   exporters omit materials, textures, UVs, and hierarchy. Raster encoders
   exist in `image`, but Quick3D has no image-blob export helper; DDS/KTX2 have
   no enabled writer path.
8. **API ergonomics and reporting.** There is no shared typed format error or
   extension dispatcher. Importer failures use inconsistent error types;
   OBJ missing-texture diagnostics are especially limited.

This list is an audit snapshot, not a promise that every capability is planned.
The downloaded end-to-end fixtures demonstrate that each advertised
decoder/parser entry point accepts at least one real upstream file; they do not
imply broader specification compliance or asset fidelity.
