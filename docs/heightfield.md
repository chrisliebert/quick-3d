# Heightfield terrain

`quick3d::heightfield` provides a CPU-backed heightfield that stores a
row-major grid of `f32` heights, generates an indexed terrain `Mesh`, answers
height / normal / ray queries against the exact triangles it renders, and
supports circular brush deformation that updates the samples, mesh, and bounds.

The implementation is in [src/scene/heightfield.rs](../src/scene/heightfield.rs), with
integration coverage in [tests/heightfield.rs](../tests/heightfield.rs) and
renderer upload support in `Renderer::update_heightfield_mesh`
([src/renderer/mod.rs](../src/renderer/mod.rs)).

## Construction and validation

```rust
pub fn new(
    columns: usize,
    rows: usize,
    x_spacing: f32,
    z_spacing: f32,
    origin: [f32; 3],
    samples: Vec<f32>,
) -> Result<Heightfield, HeightfieldError>

pub fn from_samples(
    columns: usize,
    rows: usize,
    spacing: [f32; 2],
    origin: [f32; 3],
    samples: Vec<f32>,
) -> Result<Heightfield, HeightfieldError>
```

`from_samples` is a convenience wrapper that forwards `spacing[0]` as
`x_spacing` and `spacing[1]` as `z_spacing`.

| Check | Failure variant | Rule |
| :--- | :--- | :--- |
| Dimensions | `HeightfieldError::InvalidDimensions` | `columns >= 2` and `rows >= 2`; also returned if `columns * rows` overflows `usize`. |
| Spacing | `HeightfieldError::InvalidSpacing` | `x_spacing` and `z_spacing` must be finite and strictly positive. |
| Origin | `HeightfieldError::InvalidOrigin` | All three origin components must be finite. |
| Sample count | `HeightfieldError::SampleCount { expected, actual }` | `samples.len()` must equal `columns * rows`. |
| Sample values | `HeightfieldError::InvalidSamples` | Every sample must be finite (no `NaN` / `±inf`). |

Checks run in the order listed above. `HeightfieldError` implements `Display`
and `std::error::Error`.

### Coordinate and sample conventions

- **Grid layout:** samples are stored row-major, so sample `(row, column)` is at
  `samples[row * columns + column]`.
- **Axes:** the grid lies on the world **X/Z plane** with **+Y up**. `column`
  advances along **+X** by `x_spacing`; `row` advances along **+Z** by
  `z_spacing`.
- **Origin:** `origin` is the world position of sample `(row = 0, column = 0)`
  at height 0. A sample's world position is
  `origin + (column * x_spacing, height, row * z_spacing)`, so the sample's
  height is added to `origin.y`.
- **Extent:** X spans `[origin.x, origin.x + (columns - 1) * x_spacing]` and Z
  spans `[origin.z, origin.z + (rows - 1) * z_spacing]`. The heightfield does
  not extend half a cell beyond the outer samples.

```
row = 0  (z = origin.z)       (0,0) --- (0,1) --- (0,2) ...   -> +X (columns)
                               |         |         |
row = 1  (z = origin.z + dz)  (1,0) --- (1,1) --- (1,2) ...
                               |
                               v +Z (rows)
```

### Accessors

| Method | Returns | Notes |
| :--- | :--- | :--- |
| `columns()` / `rows()` | `usize` | Sample counts along X / Z. |
| `dimensions()` | `(usize, usize)` | `(columns, rows)`. |
| `spacing()` | `Vec2` | `Vec2::new(x_spacing, z_spacing)` (`.x` = X spacing, `.y` = Z spacing). |
| `x_spacing()` / `z_spacing()` | `f32` | Individual spacings. |
| `origin()` | `Vec3` | Origin passed to the constructor. |
| `samples()` | `&[f32]` | Raw row-major slice. |
| `sample(row, column)` | `Option<f32>` | `None` when `row >= rows` or `column >= columns`. |
| `set_sample(row, column, height)` | `bool` | Returns `false` and leaves the grid unchanged when out of range or when `height` is not finite; otherwise writes and returns `true`. |
| `position(row, column)` | `Option<Vec3>` | World position of the sample; `None` when out of range. |

## Mesh generation

`to_mesh()` (and its alias `mesh()`) returns a fresh `Mesh` with:

- **Vertices:** `columns * rows`, in row-major order (vertex index
  `row * columns + column` matches the sample index). Each vertex stores its
  world position, an averaged normal, and `texcoord =
  [column / (columns - 1), row / (rows - 1)]`.
- **Indices:** `(columns - 1) * (rows - 1) * 6` `u32` indices. Each grid cell
  emits two triangles:
  - `[tl, bl, tr]`
  - `[tr, bl, br]`

  where `tl = row * columns + column`, `bl = (row + 1) * columns + column`,
  `tr = row * columns + column + 1`, and `br = (row + 1) * columns + column + 1`.
- **Diagonal split:** every cell is split along the `tl`–`br` diagonal. The
  first triangle covers the half where the in-cell fractions satisfy
  `fx + fz <= 1`, the second covers `fx + fz > 1`.
- **Winding:** triangles are counter-clockwise when viewed from +Y, so the
  geometric face normal points up for a flat heightfield.
- **Normals:** area-weighted vertex normals accumulated from the adjacent
  triangle cross products, then normalized; a degenerate zero normal falls back
  to `[0, 1, 0]`.
- **Mesh metadata:** `name = "Heightfield"`, `material_index = 0`, bounding
  `radius`/`center` computed from the vertices, and an identity `matrix`.

## Height, normal, and ray queries

`height_at(x, z)` and `normal_at(x, z)` (aliases `height` and `normal`) take
world-space X/Z and evaluate the same cell triangulation used by `to_mesh()`:

1. Convert to local grid coordinates
   `local_x = (x - origin.x) / x_spacing`, `local_z = (z - origin.z) / z_spacing`.
   Values outside `[0, columns - 1]` / `[0, rows - 1]`, or non-finite inputs,
   return `None`.
2. Pick cell `(row, column)` with `column = floor(local_x).min(columns - 2)` and
   `row = floor(local_z).min(rows - 2)`, keeping fractional `fx`, `fz`.
3. Choose the `fx + fz <= 1` triangle (`[tl, bl, tr]`) or the other triangle
   (`[tr, bl, br]`).
4. `height_at` returns the barycentric-interpolated height on that triangle.
   `normal_at` returns the unit geometric normal of that triangle (flat per
   triangle, matching the rendered face), or `None` if the point is not inside
   the triangle.

`ray_hit(ray_origin, ray_direction, max_distance)` (alias `raycast`) tests the
ray against every cell triangle and returns the nearest
`HeightfieldRayHit { distance, position, normal, column, row }` within
`max_distance`. The direction is normalized internally, `position` is
`ray_origin + direction * distance`, `normal` is the hit triangle's geometric
normal, and `column`/`row` identify the hit cell. Non-finite inputs, a zero
direction, or a negative/non-finite `max_distance` return `None`. Because the
query uses the same `tl`–`br` split as `to_mesh()`, ray hits, height lookups,
and rendered geometry agree on every interior point, cell edge, and diagonal.

## Brush deformation

```rust
pub fn deform_brush(&mut self, center: [f32; 2], radius: f32, delta: f32) -> usize
pub fn apply_brush(&mut self, center: [f32; 2], radius: f32, delta: f32) -> usize
pub fn deform_brush_with_falloff(
    &mut self,
    center: [f32; 2],
    radius: f32,
    delta: f32,
    falloff: HeightfieldBrushFalloff,
) -> usize
```

- `center` is a **world-space X/Z** position (`[x, z]`), not a row/column index.
- `radius` is the world-space brush radius in the X/Z plane; `delta` is the
  height change at the brush centre (negative values carve).
- `deform_brush` and `apply_brush` use `HeightfieldBrushFalloff::Smooth`;
  `apply_brush` is an alias for `deform_brush`.
- `deform_brush_with_falloff` selects the falloff explicitly.

| Falloff | Weight at distance `d` (normalized `t = 1 - d / radius`) |
| :--- | :--- |
| `HeightfieldBrushFalloff::Linear` | `1 - d / radius` (i.e. `t`) |
| `HeightfieldBrushFalloff::Smooth` | `t * t * (3 - 2 * t)` (smoothstep, default) |

Semantics:

- Every in-grid sample whose X/Z distance to `center` is **less than or equal
  to** `radius` is considered. Its new height is `height + delta * weight`, so
  the centre sample (`d = 0`, `weight = 1`) receives the full `delta`.
- The return value is the number of samples written (in-grid samples within the
  radius whose new height is finite). Samples at exactly `d = radius` have
  weight `0` but are still counted because they are inside the inclusive
  radius.
- **Boundary clipping:** only samples that already exist in the grid are
  modified. A brush that extends past the grid edge is clipped; no samples are
  added or resized. A brush wholly outside the grid affects nothing and returns
  `0`.
- Invalid arguments (non-finite `center`/`radius`/`delta`, or `radius <= 0`)
  return `0` without mutating any sample. A sample whose updated value would
  overflow to non-finite is skipped and not counted.

## Bounds updates

`bounds()` returns `(min, max)` as world-space `Vec3`s, and `min_bounds()` /
`max_bounds()` return the individual corners:

- `min = (origin.x, origin.y + min(samples), origin.z)`
- `max = (origin.x + (columns - 1) * x_spacing, origin.y + max(samples), origin.z + (rows - 1) * z_spacing)`

Bounds are recomputed from the current samples on every call, so they reflect
`deform_brush*`, `apply_brush`, and `set_sample` immediately with no explicit
invalidation step. The X/Z extents are fixed by the grid; only the Y range
changes as heights change.

## Rendering integration and performance limits

- `Renderer::update_heightfield_mesh(id, &heightfield, texture_id, material_diffuse)`
  regenerates the full mesh via `heightfield.mesh()` and forwards it to
  `Renderer::update_mesh`, replacing the live mesh's geometry and GPU buffers.
  The renderer keeps a `MeshId` for a live mesh; the heightfield itself is
  renderer-agnostic CPU data and can be queried and deformed without a
  `Renderer`.
- `height_at` / `normal_at` are O(1) (one cell lookup).
- `ray_hit` / `raycast` are O((columns - 1) * (rows - 1)) — a brute-force test
  of both triangles in every cell with no acceleration structure.
- `deform_brush*` scans all `columns * rows` samples, O(columns * rows).
- `bounds()` is O(columns * rows); `to_mesh()` rebuilds all vertices, normals,
  and indices in O(columns * rows) and allocates new buffers on each call.
- Each brush stroke followed by a renderer update therefore rebuilds and
  re-uploads the whole mesh.

### Sprint S17: Chunked Quadtree / Geomipmap LOD (`B-151`)

[`src/scene/heightfield.rs`](../src/scene/heightfield.rs) adds a chunked
quadtree terrain LOD system integrated with `CullBvh` and dirty-chunk tracking
for incremental brush deformation:

| Type / Method | Purpose |
| :--- | :--- |
| `TerrainLodConfig` | Configures `chunk_size` (default `16`), `max_lod` (default `3`, step `1 << k`), `distance_thresholds` (`[64.0, 128.0, 256.0]`), and `skirt_depth` (default `2.0`, `0.0` disables skirts). |
| `TerrainChunkKey`, `TerrainChunk` | Identifies each chunk in the grid and stores its mesh bounds, active LOD, and dirty flag. |
| `TerrainQuadtree`, `TerrainQuadtreeNode` | Spatial quadtree constructed with `TerrainQuadtree::build(&heightfield, config)`. |
| `TerrainQuadtree::select_chunk_lods(camera_pos)` | Selects per-chunk LOD indices by distance threshold and returns `(TerrainChunkKey, usize)` pairs. |
| `TerrainQuadtree::build_chunk_mesh(...)` | Builds a chunk `Mesh` at the selected LOD with vertical **crack-preventing edge skirts** around chunk perimeters to eliminate T-junction gaps between neighboring LOD levels. |
| `TerrainQuadtree::build_cull_bvh()` | Produces a `(SceneGraph, Vec<usize>, CullBvh)` for SIMD frustum culling over terrain chunks. |
| `Heightfield::deform_brush_tracking(...)` / `Heightfield::set_sample_tracking(...)` | Deforms samples while reporting the modified grid rect so `mark_dirty_rect` / `mark_dirty_world_circle` and `refresh_dirty_chunks(&heightfield)` rebuild only affected chunks instead of the full heightfield. |

### Sprint S17: Multi-Layer Texture Splatting (`B-151`)

Multi-layer terrain blending is supported directly on CPU with normalized layer weights:

| Type / Method | Purpose |
| :--- | :--- |
| `TerrainSplatLayer` | Describes one layer (`name`, `albedo_texname`, `normal_texname`, `roughness_texname`, fallback linear `albedo`, `roughness`, `uv_scale`). |
| `TerrainSplatMap` | Row-major per-sample layer weight map matching heightfield dimensions (`TerrainSplatMap::new(...)`, `set_weights(row, col, layer_weights)`). |
| `TerrainSplatSample` | Blended output (albedo, normal/roughness weighting) evaluated at a surface point. |
| `sample_splat_blend` / `blend_splat_at` | Samples and blends active splat layers cleanly across normalized weights for CPU evaluation or GPU material upload. |

### Deferred / out of scope

- **Physics and collision:** no rigid-body, character-controller, or physics
  engine integration; queries are geometric only.
- **Image-file heightmap decoding:** no loader converts PNG/JPEG/etc. images
  into height samples; callers supply `Vec<f32>` samples directly.
- **GPU sub-buffer streaming:** `TerrainQuadtree` tracks dirty chunks on the
  CPU, while renderer uploads currently use the full-mesh `Renderer::update_mesh`
  API per chunk mesh.

## Usage example

```rust
use glam::Vec3;
use quick3d::heightfield::{Heightfield, HeightfieldBrushFalloff};

fn build_terrain() -> Result<Heightfield, quick3d::heightfield::HeightfieldError> {
    // 5x5 samples, 1 unit apart on X and Z, origin at the world origin.
    let columns = 5;
    let rows = 5;
    let samples: Vec<f32> = (0..columns * rows).map(|i| (i % columns) as f32 * 0.1).collect();

    let mut terrain = Heightfield::new(
        columns,
        rows,
        1.0,            // x_spacing
        1.0,            // z_spacing
        [0.0, 0.0, 0.0], // origin (world position of sample row 0, column 0)
        samples,
    )?;

    // Raise a smooth mound around world X/Z (2.0, 2.0).
    let affected = terrain.deform_brush([2.0, 2.0], 1.5, 2.0);

    // Carve with linear falloff at another spot.
    let carved = terrain.deform_brush_with_falloff(
        [0.5, 3.5],
        1.0,
        -0.5,
        HeightfieldBrushFalloff::Linear,
    );
    assert!(affected > 0 && carved > 0);

    // Query the surface the mesh renders.
    let height = terrain.height_at(2.0, 2.0).unwrap();
    let normal = terrain.normal_at(2.0, 2.0).unwrap();
    assert!(normal.y > 0.0);

    let hit = terrain
        .ray_hit(Vec3::new(2.0, height + 5.0, 2.0), Vec3::NEG_Y, 10.0)
        .unwrap();
    assert!((hit.position.y - height).abs() < 1e-3);

    // Bounds reflect the deformation.
    let (min, max) = terrain.bounds();
    assert!(max.y > min.y);

    Ok(terrain)
}

fn upload(renderer: &mut quick3d::renderer::Renderer, id: quick3d::renderer::MeshId, terrain: &Heightfield) {
    // Replaces the live mesh with the current generated grid geometry.
    renderer
        .update_heightfield_mesh(id, terrain, None, [0.8, 0.8, 0.8])
        .expect("heightfield mesh update");
}
```
