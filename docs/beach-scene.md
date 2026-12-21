# Beach Demo Scene Setup

The default example (`cargo run --example example`) loads `models/scene.obj`, `models/scene.mtl`, and `textures/{bar,cloth_ball,water}/`. All three directories are **gitignored** and are not committed to either `quick-3d` or `chrisliebert/sdlgl3-wavefront`.

> If you only need to run the renderer without downloading anything, use the tracked test scene instead:
> ```bash
> cargo run --example example test.bin.gz
> ```

---

## Where the scene comes from

The diorama is **"Holiday Beach Cartoon Scene"** (also listed as **"Beach Scene Cartoon Style"** / **"Beach House"**).

| Source | Direct URL | Notes |
| :--- | :--- | :--- |
| **Open3DModel** (free `.blend`, ID `476601`) | https://open3dmodel.com/3d-models/beach-scene-cartoon-style_476601.html | Download link on page: `https://open3dmodel.com/download.php?id=476601` (contains `106958.blend`). |
| **Free3D** (free `.blend` + `.jpg` + `.png`, ID `431138`) | https://free3d.com/3d-model/holiday-beach-cartoon-scene-431138.html | Open in a browser (blocks `curl` with HTTP 403). |
| **CGTrader** (original listing) | https://www.cgtrader.com/3d-models/architectural/engineering/beach-house-9bcb27c9-5c45-41e1-963e-f7ab77eae1ea | Open in a browser (returns bot challenge to `curl`). |

> **Why automated `curl`/`wget` fails:** These marketplaces use browser download flows / bot protection. Download the archive in a normal browser (honoring the listing's personal/non-commercial license), then run [scripts/setup_beach_scene.py](../scripts/setup_beach_scene.py) to install, export, and verify it.

### Reference provenance on the original dev machine

The files used in the README screenshots came from:
- Original Blender file: `sdlgl3-wavefront/textures/scene.blend` (`120,975,096` bytes, dated `2020-03-24`).
- Exported on `2026-08-11` using **Blender 5.2.0 LTS** (`bpy.ops.wm.obj_export`, `forward_axis='NEGATIVE_Z'`, `up_axis='Y'`, `path_mode='RELATIVE'`, quads preserved).
- Copied identically from `sdlgl3-wavefront/models/` and `sdlgl3-wavefront/textures/{bar,cloth_ball,water}/` into `quick-3d/`.

---

## Option A — Copy from another local checkout (fastest)

If you already have `sdlgl3-wavefront` or another `quick-3d` checkout containing the scene:

```bash
python scripts/setup_beach_scene.py --from-dir ../sdlgl3-wavefront
```

This copies `models/scene.obj`, `models/scene.mtl`, and all 72 texture files in `textures/{bar,cloth_ball,water}/`, then runs `--verify`.

---

## Option B — Install from a browser-downloaded archive

1. Download the `.zip` archive in a web browser from one of the links above.
2. Make sure [Blender](https://www.blender.org/) is installed (`blender` on `PATH`, or pass `--blender /path/to/blender`).
3. Run:

```bash
python scripts/setup_beach_scene.py --from-archive path/to/downloaded_beach_scene.zip
```

The script automatically:
- extracts the archive to a temporary directory,
- copies the `bar/`, `cloth_ball/`, and `water/` texture folders into `textures/`,
- exports the `.blend` file to `models/scene.obj` and `models/scene.mtl` via headless Blender (with the exact axes/UV/normal/material flags used for the reference export),
- normalizes any `map_*` paths in `models/scene.mtl` to be relative to `textures/` (e.g. `bar/bar_Concrete_Roughness.png`),
- runs full verification.

If you already extracted the archive and have a `.blend` file on disk:

```bash
python scripts/setup_beach_scene.py --from-blend path/to/scene.blend
```

---

## Option C — Exact manual Blender export command

If you prefer to export without the Python wrapper:

```bash
blender --background path/to/scene.blend --python-expr "import bpy; bpy.ops.wm.obj_export(filepath='models/scene.obj', export_uv=True, export_normals=True, export_materials=True, export_triangulated_mesh=False, forward_axis='NEGATIVE_Z', up_axis='Y', path_mode='RELATIVE')"
```

Place the texture subdirectories directly under `textures/`:

```text
models/
  scene.obj
  scene.mtl
textures/
  bar/         # 45 PNG files (Concrete, Paint White, ground, leafs, metal, plastic warm, plastic white, windows, wood)
  cloth_ball/  # 16 files (Carpet10, Striped_cotton_01, cracked_wood_plank, football_ball)
  water/       # 11 files (top.jpg, water_wood boat_*, water_wood pier_*)
```

Then run:

```bash
python scripts/setup_beach_scene.py --verify
```

---

## Expected checksums & verification

| File | Size | SHA-256 |
| :--- | ---: | :--- |
| `models/scene.obj` | `111,832,414` bytes | `ac9edcf882a8d51af03883ad9f2683b39ce5b28cfc8e469dbc35e65fe261d631` |
| `models/scene.mtl` | `4,384` bytes | `1bc0d16cf2456e0e5543955199594104f870f90eaeaef7e32c3884dfab54706a` |
| `textures/{bar,cloth_ball,water}/` | `72` files (`169,730,077` bytes) | Checked by `--verify` |

Expected OBJ object names (`14`): `bar`, `ground`, `tree`, `pier`, `water`, `boat_back`, `boat_waves`, `umbrella`, `towel1`, `towel2`, `chair1`, `chair2`, `football`, `ball`.

> Note: Exporting the same `.blend` with a different Blender version may change float formatting (different SHA-256) while still passing object and texture checks and rendering identically.

Once verified, run the example (the first run caches parsed geometry to `cache/scene.obj.q3d2.bin`):

```bash
cargo run --example example
```
