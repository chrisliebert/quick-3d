"""Locate the quick-3d planning directory (backlog, sprints, state).

Set QUICK3D_PLANNING_DIR to override the location. The default is the
``docs`` folder inside this repository, which keeps the backlog next to the
docs it describes.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def planning_dir() -> Path:
    override = os.environ.get("QUICK3D_PLANNING_DIR")
    if override:
        return Path(override).expanduser().resolve()
    return (REPO_ROOT / "docs").resolve()


def backlog_path() -> Path:
    return planning_dir() / "backlog.md"


def archive_path() -> Path:
    return planning_dir() / "backlog-archive.md"


def sprints_dir() -> Path:
    return planning_dir() / "sprints"


def sprint_path(sprint_id: str) -> Path:
    return sprints_dir() / f"sprint-{sprint_id.strip().lower()}.md"


def state_dir() -> Path:
    """Mutable coordination state (locks, reservations, event log)."""
    return planning_dir() / ".backlog"


def reservations_path() -> Path:
    return state_dir() / "reservations.json"


def events_path() -> Path:
    return state_dir() / "events.jsonl"
