#!/usr/bin/env python3
"""Download and verify optional permissive test assets for quick-3d format loaders.

Assets are saved under `models/formats/` (which is gitignored via `models/`).
All unit tests in `src/formats.rs` also run self-contained synthetic fixtures
when these files are absent; when present, tests exercise the real assets too.

Usage:
    python scripts/setup_format_test_assets.py --list
    python scripts/setup_format_test_assets.py
    python scripts/setup_format_test_assets.py --only gltf glb ktx2
    python scripts/setup_format_test_assets.py --verify
    python scripts/test_format_assets.py
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DEST = REPO_ROOT / "models" / "formats"
DOWNLOAD_ATTEMPTS = 5
RETRYABLE_HTTP_STATUS = {408, 425, 429, 500, 502, 503, 504}


@dataclass(frozen=True)
class FormatAsset:
    key: str
    filename: str
    feature: str
    url: str
    source: str


ASSETS: tuple[FormatAsset, ...] = (
    FormatAsset(
        key="obj",
        filename="cube.obj",
        feature="built-in (tobj)",
        url="https://raw.githubusercontent.com/tinyobjloader/tinyobjloader/release/models/cube.obj",
        source="tinyobjloader models (MIT)",
    ),
    FormatAsset(
        key="mtl",
        filename="cube.mtl",
        feature="built-in (tobj)",
        url="https://raw.githubusercontent.com/tinyobjloader/tinyobjloader/release/models/cube.mtl",
        source="tinyobjloader models (MIT)",
    ),
    FormatAsset(
        key="gltf",
        filename="Triangle.gltf",
        feature="format-gltf",
        url="https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/main/Models/Triangle/glTF-Embedded/Triangle.gltf",
        source="KhronosGroup/glTF-Sample-Assets (CC0)",
    ),
    FormatAsset(
        key="glb",
        filename="Box.glb",
        feature="format-gltf",
        url="https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/main/Models/Box/glTF-Binary/Box.glb",
        source="KhronosGroup/glTF-Sample-Assets (CC0)",
    ),
    FormatAsset(
        key="fbx",
        filename="vCube.fbx",
        feature="format-fbx",
        url="https://raw.githubusercontent.com/mrdoob/three.js/dev/examples/models/fbx/vCube.fbx",
        source="mrdoob/three.js examples (MIT)",
    ),
    FormatAsset(
        key="dae",
        filename="stormtrooper.dae",
        feature="format-dae",
        url="https://raw.githubusercontent.com/mrdoob/three.js/dev/examples/models/collada/stormtrooper/stormtrooper.dae",
        source="mrdoob/three.js examples (MIT)",
    ),
    FormatAsset(
        key="usda",
        filename="HelloWorld.usda",
        feature="format-usd",
        url="https://raw.githubusercontent.com/PixarAnimationStudios/OpenUSD/release/extras/usd/tutorials/referencingLayers/HelloWorld.usda",
        source="PixarAnimationStudios/OpenUSD tutorials (Apache-2.0 / TOST-1.0)",
    ),
    FormatAsset(
        key="stl",
        filename="pr2_head_pan.stl",
        feature="format-stl",
        url="https://raw.githubusercontent.com/mrdoob/three.js/dev/examples/models/stl/binary/pr2_head_pan.stl",
        source="mrdoob/three.js examples (MIT)",
    ),
    FormatAsset(
        key="ply",
        filename="dolphins.ply",
        feature="format-ply",
        url="https://raw.githubusercontent.com/mrdoob/three.js/dev/examples/models/ply/ascii/dolphins.ply",
        source="mrdoob/three.js examples (MIT)",
    ),
    FormatAsset(
        key="blend",
        filename="4_2.blend",
        feature="format-blend",
        url="https://raw.githubusercontent.com/lukebitts/blend/master/examples/blend_files/4_2.blend",
        source="lukebitts/blend examples (MIT)",
    ),
    FormatAsset(
        key="3mf",
        filename="cube_gears.3mf",
        feature="format-3mf",
        url="https://raw.githubusercontent.com/mrdoob/three.js/dev/examples/models/3mf/cube_gears.3mf",
        source="mrdoob/three.js examples (MIT)",
    ),
    FormatAsset(
        key="ktx2",
        filename="test_tex.ktx2",
        feature="format-ktx2",
        url="https://raw.githubusercontent.com/BVE-Reborn/ktx2/master/data/test_tex.ktx2",
        source="BVE-Reborn/ktx2 test data (Apache-2.0)",
    ),
    FormatAsset(
        key="webp",
        filename="1.webp",
        feature="image-webp",
        url="https://raw.githubusercontent.com/image-rs/image-webp/main/tests/images/gallery1/1.webp",
        source="image-rs/image-webp test images (MIT OR Apache-2.0)",
    ),
    FormatAsset(
        key="hdr",
        filename="blouberg_sunrise_2_1k.hdr",
        feature="image-hdr",
        url="https://raw.githubusercontent.com/mrdoob/three.js/dev/examples/textures/equirectangular/blouberg_sunrise_2_1k.hdr",
        source="mrdoob/three.js examples (MIT)",
    ),
    FormatAsset(
        key="tiff",
        filename="minisblack-1c-8b.tiff",
        feature="image-tiff",
        url="https://raw.githubusercontent.com/image-rs/image-tiff/main/tests/images/minisblack-1c-8b.tiff",
        source="image-rs/image-tiff test images (MIT)",
    ),
    FormatAsset(
        key="exr",
        filename="piz_compressed.exr",
        feature="image-exr",
        url="https://raw.githubusercontent.com/mrdoob/three.js/dev/examples/textures/piz_compressed.exr",
        source="mrdoob/three.js examples (MIT)",
    ),
    FormatAsset(
        key="dds",
        filename="disturb_dxt1_nomip.dds",
        feature="image-dds",
        url="https://raw.githubusercontent.com/mrdoob/three.js/dev/examples/textures/compressed/disturb_dxt1_nomip.dds",
        source="mrdoob/three.js examples (MIT)",
    ),
    FormatAsset(
        key="qoi",
        filename="basic-test.qoi",
        feature="image-qoi",
        url="https://raw.githubusercontent.com/image-rs/image/main/tests/images/qoi/basic-test.qoi",
        source="image-rs/image test images (MIT OR Apache-2.0)",
    ),
    FormatAsset(
        key="png",
        filename="acid2.png",
        feature="built-in (image/png)",
        url="https://raw.githubusercontent.com/image-rs/image/main/tests/images/png/transparency/acid2.png",
        source="image-rs/image test images (MIT OR Apache-2.0)",
    ),
    FormatAsset(
        key="jpeg",
        filename="test.jpg",
        feature="built-in (image/jpeg)",
        url="https://raw.githubusercontent.com/image-rs/image/main/tests/images/jpg/progressive/test.jpg",
        source="image-rs/image test images (MIT OR Apache-2.0)",
    ),
    FormatAsset(
        key="tga",
        filename="b5-attrib.tga",
        feature="built-in (image/tga)",
        url="https://raw.githubusercontent.com/image-rs/image/main/tests/images/tga/testsuite/b5-attrib.tga",
        source="image-rs/image test images (MIT OR Apache-2.0)",
    ),
    FormatAsset(
        key="bmp",
        filename="Info_R8_G8_B8.bmp",
        feature="built-in (image/bmp)",
        url="https://raw.githubusercontent.com/image-rs/image/main/tests/images/bmp/images/Info_R8_G8_B8.bmp",
        source="image-rs/image test images (MIT OR Apache-2.0)",
    ),
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def download_asset(asset: FormatAsset, dest: Path, force: bool) -> bool:
    target = dest / asset.filename
    if target.is_file() and target.stat().st_size > 0 and not force:
        print(f"SKIP {asset.key:<6} {target} (already exists, {target.stat().st_size} bytes)")
        return True

    data = b""
    last_error = "unknown download error"
    for attempt in range(1, DOWNLOAD_ATTEMPTS + 1):
        req = urllib.request.Request(asset.url, headers={"User-Agent": "quick-3d-asset-setup"})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = resp.read()
            if data:
                break
            last_error = "empty download"
        except urllib.error.HTTPError as exc:
            last_error = f"HTTP {exc.code}"
            if exc.code not in RETRYABLE_HTTP_STATUS:
                print(f"FAIL {asset.key:<6} {last_error}: {asset.url}", file=sys.stderr)
                return False
        except urllib.error.URLError as exc:
            last_error = str(exc.reason)

        if attempt == DOWNLOAD_ATTEMPTS:
            print(f"FAIL {asset.key:<6} {last_error}: {asset.url}", file=sys.stderr)
            return False
        delay = 2 ** (attempt - 1)
        print(
            f"RETRY {asset.key:<6} {last_error} (attempt {attempt}/{DOWNLOAD_ATTEMPTS}, wait {delay}s)",
            file=sys.stderr,
        )
        time.sleep(delay)

    if not data:
        print(f"FAIL {asset.key:<6} empty download: {asset.url}", file=sys.stderr)
        return False

    tmp = target.with_suffix(target.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(target)
    print(f"OK   {asset.key:<6} {target} ({len(data)} bytes)")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST, help="Output directory")
    parser.add_argument("--only", nargs="+", help="Download/verify only specified asset keys")
    parser.add_argument("--list", action="store_true", help="List available test assets")
    parser.add_argument("--verify", action="store_true", help="Verify files already exist")
    parser.add_argument("--force", action="store_true", help="Re-download existing files")
    args = parser.parse_args()

    by_key = {a.key: a for a in ASSETS}
    if args.only:
        unknown = [k for k in args.only if k not in by_key]
        if unknown:
            print(f"Unknown asset key(s): {', '.join(unknown)}", file=sys.stderr)
            print(f"Valid keys: {', '.join(by_key)}", file=sys.stderr)
            return 2
        selected = [by_key[k] for k in args.only]
    else:
        selected = list(ASSETS)

    if args.list:
        for a in selected:
            print(f"{a.key:<6} [{a.feature:<12}] {a.filename:<28} {a.source}")
            print(f"       {a.url}")
        return 0

    if args.verify:
        missing = 0
        for a in selected:
            path = args.dest / a.filename
            if path.is_file() and path.stat().st_size > 0:
                print(f"OK   {a.key:<6} {path.name:<28} {path.stat().st_size:>10} B  sha256={sha256_file(path)[:16]}...")
            else:
                print(f"MISS {a.key:<6} {path}")
                missing += 1
        return 1 if missing else 0

    args.dest.mkdir(parents=True, exist_ok=True)
    failures = 0
    for asset in selected:
        if not download_asset(asset, args.dest, args.force):
            failures += 1
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
