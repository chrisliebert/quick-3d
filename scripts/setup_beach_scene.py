#!/usr/bin/env python3
"""Set up and verify the gitignored `quick-3d` beach demo scene.

The beach diorama (`models/scene.obj`, `models/scene.mtl`, and
`textures/{bar,cloth_ball,water}/`) is gitignored and NOT distributed inside
either `quick-3d` or `sdlgl3-wavefront` git repositories.

Usage:
    # 1. Print exact upstream source URLs and manual download instructions
    python scripts/setup_beach_scene.py --print-sources

    # 2. Copy from an existing local checkout (e.g. sdlgl3-wavefront or quick-3d)
    python scripts/setup_beach_scene.py --from-dir ../sdlgl3-wavefront

    # 3. Install from a browser-downloaded .zip archive (requires Blender on PATH)
    python scripts/setup_beach_scene.py --from-archive path/to/holiday_beach.zip

    # 4. Export directly from a local .blend file (requires Blender on PATH)
    python scripts/setup_beach_scene.py --from-blend path/to/scene.blend

    # 5. Verify an installed beach scene
    python scripts/setup_beach_scene.py --verify
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "models"
TEXTURES_DIR = REPO_ROOT / "textures"

REFERENCE_SCENE_OBJ_SHA256 = (
    "ac9edcf882a8d51af03883ad9f2683b39ce5b28cfc8e469dbc35e65fe261d631"
)
REFERENCE_SCENE_MTL_SHA256 = (
    "1bc0d16cf2456e0e5543955199594104f870f90eaeaef7e32c3884dfab54706a"
)

TEXTURE_SUBDIRS = ("bar", "cloth_ball", "water")

EXPECTED_OBJECTS = (
    "bar",
    "ground",
    "tree",
    "pier",
    "water",
    "boat_back",
    "boat_waves",
    "umbrella",
    "towel1",
    "towel2",
    "chair1",
    "chair2",
    "football",
    "ball",
)

EXPECTED_TEXTURES = (
    "bar/bar_Concrete_AO.png",
    "bar/bar_Concrete_BaseColor.png",
    "bar/bar_Concrete_Height.png",
    "bar/bar_Concrete_Normal.png",
    "bar/bar_Concrete_Roughness.png",
    "bar/bar_Paint White_AO.png",
    "bar/bar_Paint White_BaseColor.png",
    "bar/bar_Paint White_Height.png",
    "bar/bar_Paint White_Normal.png",
    "bar/bar_Paint White_Roughness.png",
    "bar/bar_ground_AO.png",
    "bar/bar_ground_BaseColor.png",
    "bar/bar_ground_Height.png",
    "bar/bar_ground_Normal.png",
    "bar/bar_ground_Roughness.png",
    "bar/bar_leafs_AO.png",
    "bar/bar_leafs_BaseColor.png",
    "bar/bar_leafs_Height.png",
    "bar/bar_leafs_Normal.png",
    "bar/bar_leafs_Roughness.png",
    "bar/bar_metal_BaseColor.png",
    "bar/bar_metal_Height.png",
    "bar/bar_metal_Metallic.png",
    "bar/bar_metal_Normal.png",
    "bar/bar_metal_Roughness.png",
    "bar/bar_plastic warm_AO.png",
    "bar/bar_plastic warm_BaseColor.png",
    "bar/bar_plastic warm_Height.png",
    "bar/bar_plastic warm_Normal.png",
    "bar/bar_plastic warm_Roughness.png",
    "bar/bar_plastic white_AO.png",
    "bar/bar_plastic white_BaseColor.png",
    "bar/bar_plastic white_Height.png",
    "bar/bar_plastic white_Normal.png",
    "bar/bar_plastic white_Roughness.png",
    "bar/bar_windows_AO.png",
    "bar/bar_windows_BaseColor.png",
    "bar/bar_windows_Height.png",
    "bar/bar_windows_Normal.png",
    "bar/bar_windows_Roughness.png",
    "bar/bar_wood_AO.png",
    "bar/bar_wood_BaseColor.png",
    "bar/bar_wood_Height.png",
    "bar/bar_wood_Normal.png",
    "bar/bar_wood_Roughness.png",
    "cloth_ball/Carpet10_diffuse_xtm.jpg",
    "cloth_ball/Carpet10_normal_xtm.jpg",
    "cloth_ball/Carpet10_occlusion_xtm.jpg",
    "cloth_ball/Carpet10_roughness_xtm.jpg",
    "cloth_ball/Striped_cotton_01_diffuse_xtm.png",
    "cloth_ball/Striped_cotton_01_normal_xtm.png",
    "cloth_ball/Striped_cotton_01_occlusion_xtm.png",
    "cloth_ball/Striped_cotton_01_roughness_xtm.png",
    "cloth_ball/cracked_wood_plank_diffuse_xtm.jpg",
    "cloth_ball/cracked_wood_plank_normal_xtm.jpg",
    "cloth_ball/cracked_wood_plank_occlusion_xtm.jpg",
    "cloth_ball/cracked_wood_plank_specular_xtm.jpg",
    "cloth_ball/football_ball_BaseColor.png",
    "cloth_ball/football_ball_Height.png",
    "cloth_ball/football_ball_Normal.png",
    "cloth_ball/football_ball_Roughness.png",
    "water/top.jpg",
    "water/water_wood boat_AO.png",
    "water/water_wood boat_BaseColor.png",
    "water/water_wood boat_Height.png",
    "water/water_wood boat_Normal.png",
    "water/water_wood boat_Roughness.png",
    "water/water_wood pier_AO.png",
    "water/water_wood pier_BaseColor.png",
    "water/water_wood pier_Height.png",
    "water/water_wood pier_Normal.png",
    "water/water_wood pier_Roughness.png",
)

SOURCE_URLS = (
    (
        "Open3DModel (free .blend, ID 476601 — contains 106958.blend)",
        "https://open3dmodel.com/3d-models/beach-scene-cartoon-style_476601.html",
        "https://open3dmodel.com/download.php?id=476601",
    ),
    (
        "Free3D (free .blend + .jpg + .png, ID 431138)",
        "https://free3d.com/3d-model/holiday-beach-cartoon-scene-431138.html",
        None,
    ),
    (
        "CGTrader (listing referenced by sdlgl3-wavefront)",
        "https://www.cgtrader.com/3d-models/architectural/engineering/beach-house-9bcb27c9-5c45-41e1-963e-f7ab77eae1ea",
        None,
    ),
)

BLENDER_EXPORT_SCRIPT = r"""
import os
import sys
import bpy

argv = sys.argv
out_obj = argv[argv.index("--") + 1]
os.makedirs(os.path.dirname(out_obj), exist_ok=True)

if hasattr(bpy.ops.wm, "obj_export"):
    # Blender 3.2+ (including Blender 5.2.0 LTS used for the reference export)
    bpy.ops.wm.obj_export(
        filepath=out_obj,
        export_selected_objects=False,
        export_uv=True,
        export_normals=True,
        export_materials=True,
        export_triangulated_mesh=False,
        forward_axis="NEGATIVE_Z",
        up_axis="Y",
        path_mode="RELATIVE",
    )
else:
    # Legacy Blender 2.7x - 3.x fallback
    bpy.ops.export_scene.obj(
        filepath=out_obj,
        use_selection=False,
        use_normals=True,
        use_uvs=True,
        use_materials=True,
        axis_forward="-Z",
        axis_up="Y",
        path_mode="RELATIVE",
    )
print(f"Exported Wavefront OBJ to {out_obj}")
"""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def print_sources() -> None:
    print("Upstream sources for the quick-3d beach scene ('Holiday Beach Cartoon Scene'):")
    print()
    for label, page_url, download_url in SOURCE_URLS:
        print(f"  * {label}")
        print(f"    Page:     {page_url}")
        if download_url:
            print(f"    Download: {download_url}")
    print()
    print("NOTE: These sites use browser download flows / bot protection, so automated")
    print("      curl/wget requests are often blocked (403/202). Download the archive in")
    print("      a normal web browser (honoring the listing's license), then run:")
    print()
    print("        python scripts/setup_beach_scene.py --from-archive <downloaded.zip>")
    print()
    print("      Or, if you already have another checkout (e.g. sdlgl3-wavefront):")
    print()
    print("        python scripts/setup_beach_scene.py --from-dir ../sdlgl3-wavefront")


def find_texture_subdir(root: Path, name: str) -> Path | None:
    direct = root / name
    if direct.is_dir():
        return direct
    for candidate in root.rglob(name):
        if candidate.is_dir():
            return candidate
    return None


def copy_texture_dirs(search_root: Path, dest_textures: Path) -> int:
    dest_textures.mkdir(parents=True, exist_ok=True)
    copied = 0
    for subdir in TEXTURE_SUBDIRS:
        src = find_texture_subdir(search_root, subdir)
        if src is None:
            continue
        dst = dest_textures / subdir
        dst.mkdir(parents=True, exist_ok=True)
        for item in src.iterdir():
            if item.is_file() and item.name != ".DS_Store":
                shutil.copy2(item, dst / item.name)
                copied += 1
    return copied


def normalize_mtl_paths(mtl_path: Path) -> int:
    """Rewrite map_* paths so they are relative to `textures/` (e.g. `bar/...`)."""
    if not mtl_path.is_file():
        return 0
    text = mtl_path.read_text(encoding="utf-8", errors="replace")
    rewrites = 0
    out_lines: list[str] = []
    tex_pat = re.compile(r"^(\s*(?:map_\w+|norm|bump)\s+)(.+?)\s*$", re.IGNORECASE)
    subdir_pat = re.compile(r"(?:^|[/\\])(bar|cloth_ball|water)[/\\](.+)$", re.IGNORECASE)
    for line in text.splitlines():
        m = tex_pat.match(line)
        if m:
            prefix, raw_path = m.group(1), m.group(2).replace("\\", "/")
            sm = subdir_pat.search(raw_path)
            if sm:
                normalized = f"{sm.group(1).lower()}/{sm.group(2)}"
                if normalized != raw_path:
                    rewrites += 1
                out_lines.append(f"{prefix}{normalized}")
                continue
        out_lines.append(line)
    if rewrites:
        mtl_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return rewrites


def find_blender(explicit: str | None) -> str:
    if explicit:
        if not Path(explicit).is_file():
            raise SystemExit(f"ERROR: --blender path does not exist: {explicit}")
        return explicit
    found = shutil.which("blender")
    if found:
        return found
    # Common install locations on Windows and macOS
    candidates = [
        "/Applications/Blender.app/Contents/MacOS/Blender",
    ]
    if os.name == "nt":
        for base in (
            Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Blender Foundation",
            Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Blender Foundation",
        ):
            if base.is_dir():
                for exe in sorted(base.rglob("blender.exe"), reverse=True):
                    candidates.append(str(exe))
    for cand in candidates:
        if Path(cand).is_file():
            return cand
    raise SystemExit(
        "ERROR: Blender was not found on PATH.\n"
        "       Install Blender (reference export used Blender 5.2.0 LTS from https://www.blender.org/)\n"
        "       or pass --blender /path/to/blender."
    )


def export_blend_to_obj(blend_path: Path, blender_bin: str) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    out_obj = MODELS_DIR / "scene.obj"
    with tempfile.NamedTemporaryFile(
        mode="w", suffix="_export_obj.py", delete=False, encoding="utf-8"
    ) as tf:
        tf.write(BLENDER_EXPORT_SCRIPT)
        script_path = Path(tf.name)
    try:
        cmd = [
            blender_bin,
            "--background",
            str(blend_path.resolve()),
            "--python-exit-code",
            "1",
            "--python",
            str(script_path),
            "--",
            str(out_obj.resolve()),
        ]
        print("Running:", " ".join(cmd))
        res = subprocess.run(cmd, check=False)
        if res.returncode != 0:
            raise SystemExit(f"ERROR: Blender export failed with exit code {res.returncode}")
    finally:
        script_path.unlink(missing_ok=True)

    mtl_path = MODELS_DIR / "scene.mtl"
    rewrites = normalize_mtl_paths(mtl_path)
    if rewrites:
        print(f"Normalized {rewrites} texture path(s) in {mtl_path}")


def install_from_dir(src_dir: Path) -> None:
    src_dir = src_dir.resolve()
    if not src_dir.is_dir():
        raise SystemExit(f"ERROR: --from-dir does not exist: {src_dir}")

    src_obj = src_dir / "models" / "scene.obj"
    src_mtl = src_dir / "models" / "scene.mtl"
    if not src_obj.is_file() or not src_mtl.is_file():
        raise SystemExit(
            f"ERROR: Expected {src_obj} and {src_mtl} to exist.\n"
            "       If you only have a .blend file, use --from-blend instead."
        )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Copying {src_obj} -> {MODELS_DIR / 'scene.obj'}")
    shutil.copy2(src_obj, MODELS_DIR / "scene.obj")
    print(f"Copying {src_mtl} -> {MODELS_DIR / 'scene.mtl'}")
    shutil.copy2(src_mtl, MODELS_DIR / "scene.mtl")

    tex_root = src_dir / "textures" if (src_dir / "textures").is_dir() else src_dir
    copied = copy_texture_dirs(tex_root, TEXTURES_DIR)
    print(f"Copied {copied} texture file(s) into {TEXTURES_DIR}")


def install_from_archive(archive_path: Path, blender_explicit: str | None) -> None:
    archive_path = archive_path.resolve()
    if not archive_path.is_file():
        raise SystemExit(f"ERROR: --from-archive does not exist: {archive_path}")

    with tempfile.TemporaryDirectory(prefix="quick3d_beach_") as tmp:
        tmp_path = Path(tmp)
        print(f"Extracting {archive_path} ...")
        if zipfile.is_zipfile(archive_path):
            with zipfile.ZipFile(archive_path, "r") as zf:
                zf.extractall(tmp_path)
        else:
            # Try shutil.unpack_archive (handles tar/gz/bz2/xz)
            try:
                shutil.unpack_archive(str(archive_path), str(tmp_path))
            except shutil.ReadError as exc:
                raise SystemExit(
                    f"ERROR: Unsupported archive format ({exc}). Extract it manually and pass --from-blend."
                ) from exc

        copied = copy_texture_dirs(tmp_path, TEXTURES_DIR)
        print(f"Copied {copied} texture file(s) into {TEXTURES_DIR}")

        blend_files = sorted(tmp_path.rglob("*.blend"))
        if not blend_files:
            # Check if the archive already ships scene.obj / scene.mtl
            objs = list(tmp_path.rglob("scene.obj"))
            mtls = list(tmp_path.rglob("scene.mtl"))
            if objs and mtls:
                MODELS_DIR.mkdir(parents=True, exist_ok=True)
                shutil.copy2(objs[0], MODELS_DIR / "scene.obj")
                shutil.copy2(mtls[0], MODELS_DIR / "scene.mtl")
                normalize_mtl_paths(MODELS_DIR / "scene.mtl")
                print(f"Installed pre-exported {objs[0].name} and {mtls[0].name}")
                return
            raise SystemExit(
                "ERROR: No .blend file (or scene.obj + scene.mtl) found inside archive."
            )

        blend = blend_files[0]
        print(f"Found Blender scene: {blend.relative_to(tmp_path)}")
        blender_bin = find_blender(blender_explicit)
        export_blend_to_obj(blend, blender_bin)


def install_from_blend(blend_path: Path, blender_explicit: str | None) -> None:
    blend_path = blend_path.resolve()
    if not blend_path.is_file():
        raise SystemExit(f"ERROR: --from-blend does not exist: {blend_path}")

    copied = copy_texture_dirs(blend_path.parent, TEXTURES_DIR)
    if copied:
        print(f"Copied {copied} sibling texture file(s) into {TEXTURES_DIR}")
    blender_bin = find_blender(blender_explicit)
    export_blend_to_obj(blend_path, blender_bin)


def verify() -> int:
    errors: list[str] = []
    warnings: list[str] = []

    obj_path = MODELS_DIR / "scene.obj"
    mtl_path = MODELS_DIR / "scene.mtl"

    if not obj_path.is_file():
        errors.append(f"Missing {obj_path}")
    if not mtl_path.is_file():
        errors.append(f"Missing {mtl_path}")

    if obj_path.is_file():
        size = obj_path.stat().st_size
        digest = sha256_file(obj_path)
        print(f"models/scene.obj: {size:,} bytes  sha256={digest}")
        if digest != REFERENCE_SCENE_OBJ_SHA256:
            warnings.append(
                "models/scene.obj SHA-256 differs from the Blender 5.2.0 LTS reference export "
                "(expected if exported with a different Blender version)."
            )
        found_objects: set[str] = set()
        with obj_path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.startswith("o "):
                    found_objects.add(line[2:].strip())
        missing_objs = [o for o in EXPECTED_OBJECTS if o not in found_objects]
        if missing_objs:
            warnings.append(f"Missing expected OBJ object(s): {', '.join(missing_objs)}")
        else:
            print(f"OBJ objects: {len(EXPECTED_OBJECTS)}/{len(EXPECTED_OBJECTS)} present")

    if mtl_path.is_file():
        size = mtl_path.stat().st_size
        digest = sha256_file(mtl_path)
        print(f"models/scene.mtl: {size:,} bytes  sha256={digest}")
        if digest != REFERENCE_SCENE_MTL_SHA256:
            warnings.append(
                "models/scene.mtl SHA-256 differs from the Blender 5.2.0 LTS reference export."
            )
        tex_pat = re.compile(r"^\s*(?:map_\w+|norm|bump)\s+(.+?)\s*$", re.IGNORECASE)
        for line in mtl_path.read_text(encoding="utf-8", errors="replace").splitlines():
            m = tex_pat.match(line)
            if m:
                rel = m.group(1).replace("\\", "/")
                if not (TEXTURES_DIR / rel).is_file():
                    errors.append(f"scene.mtl references missing texture: textures/{rel}")

    missing_tex = [t for t in EXPECTED_TEXTURES if not (TEXTURES_DIR / t).is_file()]
    present_count = len(EXPECTED_TEXTURES) - len(missing_tex)
    print(f"textures/: {present_count}/{len(EXPECTED_TEXTURES)} expected files present")
    if missing_tex:
        preview = ", ".join(missing_tex[:8])
        suffix = f" (+{len(missing_tex) - 8} more)" if len(missing_tex) > 8 else ""
        warnings.append(f"Missing texture file(s): {preview}{suffix}")

    for w in warnings:
        print(f"WARN: {w}")
    for e in errors:
        print(f"ERROR: {e}")

    if errors:
        print("\nBeach scene verification FAILED.")
        return 1
    print("\nBeach scene verification OK. Run: cargo run --example example")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--print-sources", action="store_true", help="print upstream download URLs and instructions")
    mode.add_argument("--from-dir", type=Path, help="copy models/ and textures/ from an existing local checkout")
    mode.add_argument("--from-archive", type=Path, help="extract a downloaded archive and export its .blend via Blender")
    mode.add_argument("--from-blend", type=Path, help="export a local .blend file to models/scene.obj via Blender")
    mode.add_argument("--verify", action="store_true", help="verify installed beach scene files and hashes")
    parser.add_argument("--blender", default=None, help="explicit path to Blender executable")
    args = parser.parse_args()

    if args.print_sources:
        print_sources()
        return 0
    if args.from_dir is not None:
        install_from_dir(args.from_dir)
        return verify()
    if args.from_archive is not None:
        install_from_archive(args.from_archive, args.blender)
        return verify()
    if args.from_blend is not None:
        install_from_blend(args.from_blend, args.blender)
        return verify()
    return verify()


if __name__ == "__main__":
    raise SystemExit(main())
