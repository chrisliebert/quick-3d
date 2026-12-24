#!/usr/bin/env python3
"""Download public sample assets and run their end-to-end loader tests."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def run(command: list[str]) -> None:
    print("$ " + subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, cwd=REPO_ROOT, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force",
        action="store_true",
        help="re-download existing sample assets before testing",
    )
    args = parser.parse_args()

    setup = [sys.executable, str(REPO_ROOT / "scripts" / "setup_format_test_assets.py")]
    if args.force:
        setup.append("--force")
    run(setup)
    run(
        [
            "cargo",
            "test",
            "--features",
            "all-formats asset-format-e2e",
            "--test",
            "asset_formats_e2e",
        ]
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
