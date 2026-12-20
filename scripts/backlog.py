#!/usr/bin/env python3
"""Concurrency-safe backlog, stream reservation, and sprint planner for quick-3d.

The backlog is a single markdown table, but it is edited by many agents at
once. Hand-editing the file is unsafe: two agents that read the file, change
one row each, and write it back will silently lose one of the two updates.
This module therefore owns *all* mutations of the backlog, reservations,
event log, archive, and sprint plans, performing them under an inter-process
file lock with atomic replacement so concurrent agents either see the update
or receive an explicit conflict error.

Commands
--------

  list                 [--status open] [--sprint S1] [--stream core] [--ready] [--blocked] [--json]
  ready                [--sprint S1] [--stream core] [--json]
  next                 [--stream X] [--sprint S1] [--json]
  claim                ID --agent NAME [--lane LANE] [--plan TEXT]
  plan                 ID --agent NAME [--lane LANE] --plan TEXT
  close                ID --agent NAME [--lane LANE] --notes TEXT [--force]
  release              ID --agent NAME [--lane LANE] [--force]
  add                  --item TEXT [--priority P1] [--stream core] [--sprint S1]
                       [--source TEXT] [--depends-on ID[,ID...]]
  assign               ID --sprint S1
  reserve              --stream NAME --lane LANE [--scope TEXT] [--agent NAME] [--allow-overlap]
  release-reservation  --stream NAME --lane LANE [--force]
  reservations         [--json]
  status               [--sprint S1] [--json]
  watch                [--interval 2] [--from-start] [--tail N] [--once] [--json]
  sprint               --id S1 [--goal TEXT] [--capacity N] [--dates TEXT]
                       [--status planned|active|completed] [--notes TEXT]
  sprints              [--id S1] [--json]
  sprint-sync          [--id S1]
  wave                 [--sprint S1] [--max-lanes N] [--json]
  check                [--strict] [--json]
  archive              [--keep-recent 25] [--dry-run] [--json]

Exit codes: 0 success, 1 validation/lookup failure, 2 usage or I/O error,
3 conflict (row already claimed, stream/scope already reserved).
"""

from __future__ import annotations

import argparse
import errno
import json
import os
import re
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from planning_dir import (
    archive_path,
    backlog_path,
    events_path,
    reservations_path,
    sprint_path,
    sprints_dir,
    state_dir,
)

COLUMNS = [
    "ID",
    "Priority",
    "Sprint",
    "Stream",
    "Item",
    "Source",
    "Status",
    "Claimed by",
    "Plan",
    "Notes / Result",
]
EXPECTED_CELLS = len(COLUMNS)
PRIORITIES = ("P0", "P1", "P2", "P3")
STATUSES = ("open", "claimed", "done")
SPRINT_STATUSES = ("planned", "active", "completed")
ARCHIVE_STATUSES = ("done", "gated")
ROW_RE = re.compile(r"^\|\s*(B-\d+)\s*\|", re.IGNORECASE)
ID_RE = re.compile(r"\bB-\d+\b", re.IGNORECASE)
DEPENDS_RE = re.compile(r"depends\s+on\s+([^.;|]+)", re.IGNORECASE)
CLAIM_STAMP_RE = re.compile(r"@\s*(\d{4}-\d{2}-\d{2})[T ](\d{2}:\d{2})Z?")
STREAM_DEF_RE = re.compile(r"^\s*-\s*\*\*([A-Za-z0-9_-]+)\*\*\s*[—-]\s*(.+)$")
BACKTICK_RE = re.compile(r"`([^`]+)`")
STALE_CLAIM_HOURS = 24
LOCK_TIMEOUT_SECONDS = 30.0
LOCK_STALE_SECONDS = 120.0
DEFAULT_CAPACITY = 4


class BacklogError(Exception):
    """User-facing error; reported without a traceback."""


class ConflictError(BacklogError):
    """Another agent owns the row, stream, or overlapping file scope."""


# --------------------------------------------------------------------------
# markdown table and metadata parsing
# --------------------------------------------------------------------------


def split_cells(line: str) -> list[str]:
    """Split a table row into cells, honoring backslash-escaped pipes."""
    cells: list[str] = []
    buf: list[str] = []
    escaped = False
    for ch in line.strip():
        if escaped:
            buf.append(ch)
            escaped = False
            continue
        if ch == "\\":
            buf.append(ch)
            escaped = True
            continue
        if ch == "|":
            cells.append("".join(buf).strip())
            buf = []
            continue
        buf.append(ch)
    cells.append("".join(buf).strip())
    if cells and cells[0] == "":
        cells.pop(0)
    if cells and cells[-1] == "":
        cells.pop()
    return cells


def escape_cell(text: str) -> str:
    """Make a value safe to place in a markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ").strip()


def render_row(cells: list[str]) -> str:
    return "| " + " | ".join(escape_cell(c) for c in cells) + " |"


def parse_table(text: str) -> tuple[list[list[str]], int, int]:
    """Return (data rows as cell lists, first line index, last line index)."""
    lines = text.splitlines()
    rows: list[list[str]] = []
    start = -1
    end = -1
    for index, line in enumerate(lines):
        if ROW_RE.match(line):
            if start == -1:
                start = index
            end = index
            rows.append(split_cells(line))
    return rows, start, end


def parse_stream_scopes(text: str) -> dict[str, list[str]]:
    """Extract stream -> default file globs from '## Streams and scopes'."""
    scopes: dict[str, list[str]] = {}
    in_section = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("## "):
            in_section = stripped.lower().startswith("## streams")
            continue
        if not in_section:
            continue
        match = STREAM_DEF_RE.match(line)
        if not match:
            continue
        stream_name = match.group(1).strip()
        rest = match.group(2)
        tokens = [t.strip() for t in BACKTICK_RE.findall(rest) if t.strip()]
        if not tokens:
            tokens = [t.strip() for t in rest.split(",") if t.strip()]
        scopes[stream_name] = tokens
    return scopes


def now_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")


def parse_stamp(text: str) -> datetime | None:
    match = CLAIM_STAMP_RE.search(text or "")
    if not match:
        return None
    try:
        return datetime.strptime(
            f"{match.group(1)} {match.group(2)}", "%Y-%m-%d %H:%M"
        ).replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def claim_age_hours(text: str, now: datetime | None = None) -> float | None:
    stamp = parse_stamp(text)
    if stamp is None:
        return None
    ref = now or datetime.now(timezone.utc)
    return (ref - stamp).total_seconds() / 3600.0


def extract_dependencies(row: dict) -> list[str]:
    """Extract all B-nnn dependency IDs from a row's Notes / Result cell."""
    notes = row.get("Notes / Result", "")
    deps: list[str] = []
    seen: set[str] = set()
    for match in DEPENDS_RE.finditer(notes):
        for dep_id in ID_RE.findall(match.group(1)):
            norm = dep_id.upper()
            if norm not in seen:
                seen.add(norm)
                deps.append(norm)
    return deps


# --------------------------------------------------------------------------
# scope overlap helpers
# --------------------------------------------------------------------------


def normalize_scope_tokens(scope: str | list[str]) -> list[str]:
    if isinstance(scope, str):
        raw = [part.strip() for part in re.split(r"[,;]+", scope)]
    else:
        raw = [str(part).strip() for part in scope]
    tokens: list[str] = []
    for item in raw:
        cleaned = item.strip("` ").replace("\\", "/")
        if cleaned.startswith("./"):
            cleaned = cleaned[2:]
        if cleaned:
            tokens.append(cleaned)
    return tokens


def _pattern_root(pattern: str) -> tuple[str, bool]:
    """Return (prefix, is_wildcard_subtree) for a path/glob pattern."""
    norm = pattern.rstrip("/")
    if norm in {"*", "**"}:
        return ("", True)
    if norm.endswith("/**"):
        return (norm[:-3].rstrip("/"), True)
    if norm.endswith("/*"):
        return (norm[:-2].rstrip("/"), True)
    if "*" in norm or "?" in norm:
        prefix = re.split(r"[*?]", norm, maxsplit=1)[0].rstrip("/")
        return (prefix, True)
    return (norm, False)


def patterns_overlap(pat_a: str, pat_b: str) -> bool:
    """Conservative overlap check between two file/glob scope patterns."""
    pref_a, glob_a = _pattern_root(pat_a)
    pref_b, glob_b = _pattern_root(pat_b)
    if glob_a and pref_a == "":
        return True
    if glob_b and pref_b == "":
        return True
    if pref_a == pref_b:
        return True
    if glob_a and pref_b.startswith(pref_a + "/"):
        return True
    if glob_b and pref_a.startswith(pref_b + "/"):
        return True
    return False


def scopes_overlap(scope_a: str | list[str], scope_b: str | list[str]) -> list[tuple[str, str]]:
    """Return overlapping pattern pairs between two scopes."""
    tokens_a = normalize_scope_tokens(scope_a)
    tokens_b = normalize_scope_tokens(scope_b)
    if not tokens_a or not tokens_b:
        return []
    overlaps: list[tuple[str, str]] = []
    for pa in tokens_a:
        for pb in tokens_b:
            if patterns_overlap(pa, pb):
                overlaps.append((pa, pb))
    return overlaps


# --------------------------------------------------------------------------
# locking and atomic writes
# --------------------------------------------------------------------------


class FileLock:
    """Cross-platform advisory lock based on exclusive file creation."""

    def __init__(self, path: Path, timeout: float = LOCK_TIMEOUT_SECONDS) -> None:
        self.path = path
        self.timeout = timeout

    def _try_create(self) -> bool:
        try:
            fd = os.open(str(self.path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            try:
                os.write(fd, f"{os.getpid()}\n".encode("utf-8"))
            finally:
                os.close(fd)
            return True
        except OSError as exc:
            if exc.errno != errno.EEXIST:
                raise
            return False

    def _break_if_stale(self) -> None:
        try:
            age = time.time() - self.path.stat().st_mtime
        except OSError:
            return
        if age > LOCK_STALE_SECONDS:
            try:
                self.path.unlink()
            except OSError:
                pass

    def __enter__(self) -> "FileLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + self.timeout
        delay = 0.015
        while True:
            if self._try_create():
                return self
            self._break_if_stale()
            if time.monotonic() >= deadline:
                raise BacklogError(
                    f"timed out after {self.timeout:.0f}s waiting for the backlog lock "
                    f"({self.path}); another agent may be stuck"
                )
            time.sleep(delay)
            delay = min(delay * 1.4, 0.2)

    def __exit__(self, *exc_info) -> None:
        try:
            self.path.unlink()
        except OSError:
            pass


def atomic_write(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` via a unique staging file + atomic replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        for attempt in range(20):
            try:
                os.replace(str(tmp), str(path))
                return
            except PermissionError:
                if attempt == 19:
                    raise
                time.sleep(0.025 * (attempt + 1))
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


# --------------------------------------------------------------------------
# sprint markdown rendering & metadata parsing
# --------------------------------------------------------------------------


SPRINT_TEMPLATE = """# Sprint {sprint_id} — {goal}

| Field | Value |
| :--- | :---- |
| Goal | {goal} |
| Dates | {dates} |
| Capacity | {capacity} concurrent lanes |
| Status | {status} |
| Updated | {updated} |

## Progress

{progress}

## Committed items

{items_table}

## Streams

{streams}

## Concurrent Wave Plan

{wave_plan}

## Notes

{notes}
"""


def parse_sprint_meta(text: str, sprint_id: str) -> dict:
    """Parse structured metadata and notes from an existing sprint markdown file."""
    meta: dict = {
        "id": sprint_id,
        "goal": "",
        "dates": "unscheduled",
        "capacity": DEFAULT_CAPACITY,
        "status": "planned",
        "updated": "",
        "notes": "",
    }
    lines = text.splitlines()
    for line in lines:
        if line.startswith("# Sprint ") and not meta["goal"]:
            if "—" in line:
                meta["goal"] = line.split("—", 1)[1].strip()
            elif "-" in line:
                meta["goal"] = line.split("-", 1)[1].strip()
        if line.startswith("|"):
            cells = split_cells(line)
            if len(cells) >= 2:
                key = cells[0].strip().lower()
                val = cells[1].strip()
                if key == "goal" and val:
                    meta["goal"] = val
                elif key == "dates" and val:
                    meta["dates"] = val
                elif key == "capacity":
                    m = re.search(r"\d+", val)
                    if m:
                        meta["capacity"] = max(1, int(m.group(0)))
                elif key == "status" and val.lower() in SPRINT_STATUSES:
                    meta["status"] = val.lower()
                elif key == "updated":
                    meta["updated"] = val

    notes_lines: list[str] = []
    in_notes = False
    for line in lines:
        if line.strip().startswith("## "):
            in_notes = line.strip().lower() == "## notes"
            continue
        if in_notes:
            notes_lines.append(line)
    notes_text = "\n".join(notes_lines).strip()
    if notes_text and notes_text != "- (none)":
        meta["notes"] = notes_text
    return meta


# --------------------------------------------------------------------------
# store
# --------------------------------------------------------------------------


class Backlog:
    def __init__(self, path: Path | None = None) -> None:
        if path is None:
            self.path = backlog_path()
            self._state_dir = state_dir()
            self.reservations_file = reservations_path()
            self.events_file = events_path()
            self.archive_file = archive_path()
            self.sprints_folder = sprints_dir()
        else:
            self.path = Path(path).resolve()
            base = self.path.parent
            self._state_dir = base / ".backlog"
            self.reservations_file = self._state_dir / "reservations.json"
            self.events_file = self._state_dir / "events.jsonl"
            self.archive_file = base / "backlog-archive.md"
            self.sprints_folder = base / "sprints"
        self.lock_path = self._state_dir / "backlog.lock"

    def _sprint_file(self, sprint_id: str) -> Path:
        if self.path == backlog_path():
            return sprint_path(sprint_id)
        return self.sprints_folder / f"sprint-{sprint_id.strip().lower()}.md"

    # -- raw file access ---------------------------------------------------

    def read_text(self) -> str:
        if not self.path.is_file():
            raise BacklogError(f"backlog not found at {self.path}")
        return self.path.read_text(encoding="utf-8")

    def _rows_from_text(self, text: str) -> list[dict]:
        raw, _, _ = parse_table(text)
        result = []
        for cells in raw:
            if len(cells) != EXPECTED_CELLS:
                continue
            result.append(dict(zip(COLUMNS, cells)))
        return result

    def rows(self) -> list[dict]:
        """Parsed rows as dictionaries keyed by column name."""
        return self._rows_from_text(self.read_text())

    def archived_rows(self) -> list[dict]:
        """Parsed rows from backlog-archive.md if present."""
        if not self.archive_file.is_file():
            return []
        return self._rows_from_text(self.archive_file.read_text(encoding="utf-8"))

    def status_index(self, rows: list[dict] | None = None) -> dict[str, dict]:
        """Combined ID -> row lookup across archive and active backlog."""
        index: dict[str, dict] = {}
        for row in self.archived_rows():
            index[row["ID"].upper()] = row
        active = rows if rows is not None else self.rows()
        for row in active:
            index[row["ID"].upper()] = row
        return index

    def stream_scopes(self) -> dict[str, list[str]]:
        if not self.path.is_file():
            return {}
        return parse_stream_scopes(self.read_text())

    def row(self, issue_id: str) -> dict:
        for row in self.rows():
            if row["ID"].upper() == issue_id.upper():
                return row
        raise BacklogError(f"no backlog row with id {issue_id}")

    def sprint_meta_map(self) -> dict[str, dict]:
        """Return sprint_id -> parsed metadata for all existing sprint files."""
        metas: dict[str, dict] = {}
        if not self.sprints_folder.is_dir():
            return metas
        for entry in sorted(self.sprints_folder.glob("sprint-*.md")):
            sid = entry.stem[len("sprint-"):].upper()
            text = entry.read_text(encoding="utf-8")
            metas[sid] = parse_sprint_meta(text, sid)
        return metas

    # -- mutation ----------------------------------------------------------

    def _with_locked_text(self, mutate) -> dict:
        """Read, mutate and write the backlog under the lock.

        ``mutate`` receives (lines, rows) and returns (new_text, result_dict).
        """
        self._state_dir.mkdir(parents=True, exist_ok=True)
        with FileLock(self.lock_path):
            text = self.read_text()
            lines = text.splitlines()
            raw, start, _ = parse_table(text)
            if start == -1:
                raise BacklogError(f"no backlog table found in {self.path}")
            rows = []
            for cells in raw:
                if len(cells) != EXPECTED_CELLS:
                    continue
                rows.append(dict(zip(COLUMNS, cells)))
            new_text, result = mutate(lines, rows)
            atomic_write(self.path, new_text)
            self._record_event(result)
            # Refresh any affected sprint docs that already exist on disk.
            touched_sprints = {
                s.strip().upper()
                for s in result.get("sprints_touched", [])
                if s and s.strip()
            }
            if touched_sprints:
                updated_rows = self._rows_from_text(new_text)
                stream_scopes = parse_stream_scopes(new_text)
                for sid in sorted(touched_sprints):
                    sp = self._sprint_file(sid)
                    if sp.is_file():
                        self._sync_sprint_file_unlocked(
                            sid,
                            rows=updated_rows,
                            stream_scopes=stream_scopes,
                        )
            return result

    def _record_event(self, result: dict) -> None:
        if not result:
            return
        event = {
            "ts": now_stamp(),
            "action": result.get("action", "update"),
            "id": result.get("id"),
            "agent": result.get("agent"),
            "lane": result.get("lane"),
            "stream": result.get("stream"),
            "status": result.get("status"),
            "detail": result.get("detail", ""),
        }
        self.events_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.events_file, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False) + "\n")

    def _replace_row(self, lines: list[str], issue_id: str, cells: list[str]) -> None:
        for index, line in enumerate(lines):
            if ROW_RE.match(line) and split_cells(line)[0].upper() == issue_id.upper():
                lines[index] = render_row(cells)
                return
        raise BacklogError(f"no backlog row with id {issue_id}")

    def _check_stream_ownership(
        self, stream: str, agent: str, lane: str | None
    ) -> str | None:
        """Verify stream reservation allows this agent/lane to mutate a row.

        Returns the active reservation lane when one matches.
        """
        if not stream:
            return lane
        res = self.reservations().get(stream)
        if not res:
            return lane
        res_lane = res.get("lane", "")
        res_agent = res.get("agent", "")
        if lane is not None:
            if lane != res_lane:
                raise ConflictError(
                    f"stream {stream!r} is reserved by lane {res_lane!r} "
                    f"(agent {res_agent or '-'!r}); cannot operate from lane {lane!r}"
                )
            return res_lane
        # No explicit --lane provided: allow matching reserved agent or lane name.
        if (res_agent and agent == res_agent) or (res_lane and agent == res_lane):
            return res_lane
        raise ConflictError(
            f"stream {stream!r} is reserved by lane {res_lane!r} "
            f"(agent {res_agent or '-'!r}); pass --lane {res_lane} or work an unreserved stream"
        )

    def claim(
        self,
        issue_id: str,
        agent: str,
        plan: str | None = None,
        lane: str | None = None,
    ) -> dict:
        """Atomically move an open row to claimed.

        Raises ConflictError when another agent holds a fresh claim or when
        the row's stream is reserved by a different lane/agent.
        """

        def mutate(lines, rows):
            target = None
            for row in rows:
                if row["ID"].upper() == issue_id.upper():
                    target = row
                    break
            if target is None:
                raise BacklogError(f"no backlog row with id {issue_id}")
            if target["Status"] == "done":
                raise ConflictError(f"{target['ID']} is already done")

            stream = target["Stream"].strip()
            resolved_lane = self._check_stream_ownership(stream, agent, lane)

            holder = target["Claimed by"].split("@")[0].strip()
            result_detail = ""
            if target["Status"] == "claimed" and holder:
                same_agent = holder == agent
                age = claim_age_hours(target["Claimed by"])
                if not same_agent and (age is None or age < STALE_CLAIM_HOURS):
                    raise ConflictError(
                        f"{target['ID']} is claimed by {holder!r}; "
                        f"claims become reclaimable after {STALE_CLAIM_HOURS}h"
                    )
                if not same_agent:
                    result_detail = f"taken over from {holder}"

            cells = [target[c] for c in COLUMNS]
            cells[COLUMNS.index("Status")] = "claimed"
            cells[COLUMNS.index("Claimed by")] = f"{agent} @ {now_stamp()}"
            if plan:
                cells[COLUMNS.index("Plan")] = plan
            self._replace_row(lines, target["ID"], cells)
            return (
                "\n".join(lines) + "\n",
                {
                    "action": "claim",
                    "id": target["ID"],
                    "agent": agent,
                    "lane": resolved_lane,
                    "stream": stream or None,
                    "status": "claimed",
                    "detail": result_detail,
                    "sprints_touched": [target["Sprint"]],
                },
            )

        return self._with_locked_text(mutate)

    def set_plan(
        self, issue_id: str, agent: str, plan: str, lane: str | None = None
    ) -> dict:
        def mutate(lines, rows):
            target = None
            for row in rows:
                if row["ID"].upper() == issue_id.upper():
                    target = row
                    break
            if target is None:
                raise BacklogError(f"no backlog row with id {issue_id}")
            if target["Status"] == "done":
                raise ConflictError(f"{target['ID']} is already done")
            holder = target["Claimed by"].split("@")[0].strip()
            if target["Status"] == "claimed" and holder and holder != agent:
                raise ConflictError(f"{target['ID']} is claimed by {holder!r}")
            stream = target["Stream"].strip()
            resolved_lane = lane or (self.reservations().get(stream, {}) or {}).get("lane")
            cells = [target[c] for c in COLUMNS]
            cells[COLUMNS.index("Plan")] = plan
            self._replace_row(lines, target["ID"], cells)
            return (
                "\n".join(lines) + "\n",
                {
                    "action": "plan",
                    "id": target["ID"],
                    "agent": agent,
                    "lane": resolved_lane,
                    "stream": stream or None,
                    "status": target["Status"],
                    "detail": plan,
                    "sprints_touched": [target["Sprint"]],
                },
            )

        return self._with_locked_text(mutate)

    def close(
        self,
        issue_id: str,
        agent: str,
        notes: str,
        force: bool = False,
        lane: str | None = None,
    ) -> dict:
        def mutate(lines, rows):
            target = None
            for row in rows:
                if row["ID"].upper() == issue_id.upper():
                    target = row
                    break
            if target is None:
                raise BacklogError(f"no backlog row with id {issue_id}")
            holder = target["Claimed by"].split("@")[0].strip()
            if target["Status"] == "claimed" and holder != agent and not force:
                raise ConflictError(
                    f"{target['ID']} is claimed by {holder!r}; use --force to close it anyway"
                )
            stream = target["Stream"].strip()
            resolved_lane = lane or (self.reservations().get(stream, {}) or {}).get("lane")
            cells = [target[c] for c in COLUMNS]
            cells[COLUMNS.index("Status")] = "done"
            cells[COLUMNS.index("Claimed by")] = f"{agent} @ {now_stamp()}"
            stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            existing = cells[COLUMNS.index("Notes / Result")]
            note = notes.strip()
            cells[COLUMNS.index("Notes / Result")] = (
                f"{existing} | {stamp}: {note}" if existing else f"{stamp}: {note}"
            )
            self._replace_row(lines, target["ID"], cells)
            return (
                "\n".join(lines) + "\n",
                {
                    "action": "close",
                    "id": target["ID"],
                    "agent": agent,
                    "lane": resolved_lane,
                    "stream": stream or None,
                    "status": "done",
                    "detail": note,
                    "sprints_touched": [target["Sprint"]],
                },
            )

        return self._with_locked_text(mutate)

    def release(
        self,
        issue_id: str,
        agent: str,
        force: bool = False,
        lane: str | None = None,
    ) -> dict:
        def mutate(lines, rows):
            target = None
            for row in rows:
                if row["ID"].upper() == issue_id.upper():
                    target = row
                    break
            if target is None:
                raise BacklogError(f"no backlog row with id {issue_id}")
            holder = target["Claimed by"].split("@")[0].strip()
            if target["Status"] == "claimed" and holder != agent and not force:
                raise ConflictError(f"{target['ID']} is claimed by {holder!r}")
            stream = target["Stream"].strip()
            resolved_lane = lane or (self.reservations().get(stream, {}) or {}).get("lane")
            cells = [target[c] for c in COLUMNS]
            cells[COLUMNS.index("Status")] = "open"
            cells[COLUMNS.index("Claimed by")] = ""
            self._replace_row(lines, target["ID"], cells)
            return (
                "\n".join(lines) + "\n",
                {
                    "action": "release",
                    "id": target["ID"],
                    "agent": agent,
                    "lane": resolved_lane,
                    "stream": stream or None,
                    "status": "open",
                    "detail": "released",
                    "sprints_touched": [target["Sprint"]],
                },
            )

        return self._with_locked_text(mutate)

    def add(
        self,
        item: str,
        priority: str = "P1",
        stream: str = "core",
        sprint: str = "",
        source: str = "",
        depends_on: str = "",
    ) -> dict:
        def mutate(lines, rows):
            if priority not in PRIORITIES:
                raise BacklogError(f"invalid priority {priority!r}")
            known_ids = {r["ID"].upper() for r in rows} | {
                r["ID"].upper() for r in self.archived_rows()
            }
            used = []
            for row in list(rows) + self.archived_rows():
                match = ID_RE.search(row["ID"])
                if match:
                    used.append(int(match.group(0).split("-")[1]))
            new_id = f"B-{(max(used) + 1) if used else 1:03d}"

            note = ""
            if depends_on:
                dep_ids = [
                    d.strip().upper()
                    for d in re.split(r"[\s,]+", depends_on)
                    if d.strip()
                ]
                for dep in dep_ids:
                    if not re.fullmatch(r"B-\d+", dep):
                        raise BacklogError(f"invalid dependency id {dep!r}")
                    if dep not in known_ids:
                        raise BacklogError(f"dependency {dep} does not exist")
                note = f"depends on {', '.join(dep_ids)}"

            cells = [new_id, priority, sprint, stream, item, source, "open", "", "", note]
            insert_at = None
            for index in range(len(lines) - 1, -1, -1):
                if ROW_RE.match(lines[index]):
                    insert_at = index + 1
                    break
            if insert_at is None:
                raise BacklogError("no backlog table found")
            lines.insert(insert_at, render_row(cells))
            return (
                "\n".join(lines) + "\n",
                {
                    "action": "add",
                    "id": new_id,
                    "agent": "coordinator",
                    "stream": stream or None,
                    "status": "open",
                    "detail": item,
                    "sprints_touched": [sprint] if sprint else [],
                },
            )

        return self._with_locked_text(mutate)

    def assign(self, issue_id: str, sprint: str) -> dict:
        def mutate(lines, rows):
            target = None
            for row in rows:
                if row["ID"].upper() == issue_id.upper():
                    target = row
                    break
            if target is None:
                raise BacklogError(f"no backlog row with id {issue_id}")
            old_sprint = target["Sprint"]
            cells = [target[c] for c in COLUMNS]
            cells[COLUMNS.index("Sprint")] = sprint
            self._replace_row(lines, target["ID"], cells)
            return (
                "\n".join(lines) + "\n",
                {
                    "action": "assign",
                    "id": target["ID"],
                    "agent": "coordinator",
                    "stream": target["Stream"].strip() or None,
                    "status": target["Status"],
                    "detail": sprint,
                    "sprints_touched": [old_sprint, sprint],
                },
            )

        return self._with_locked_text(mutate)

    # -- reservations ------------------------------------------------------

    def reservations(self) -> dict:
        path = self.reservations_file
        if not path.is_file():
            return {}
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}

    def reserve(
        self,
        stream: str,
        lane: str,
        scope: str = "",
        agent: str = "",
        allow_overlap: bool = False,
    ) -> dict:
        self._state_dir.mkdir(parents=True, exist_ok=True)
        with FileLock(self.lock_path):
            current = self.reservations()
            entry = current.get(stream)
            if entry and entry.get("lane") != lane:
                raise ConflictError(
                    f"stream {stream!r} is reserved by lane {entry.get('lane')!r} "
                    f"(scope: {entry.get('scope', '')})"
                )

            effective_scope = scope.strip()
            if not effective_scope and self.path.is_file():
                default_globs = self.stream_scopes().get(stream, [])
                effective_scope = ", ".join(default_globs)

            if effective_scope and not allow_overlap:
                for other_stream, other in current.items():
                    if other_stream == stream or other.get("lane") == lane:
                        continue
                    other_scope = other.get("scope", "")
                    overlaps = scopes_overlap(effective_scope, other_scope)
                    if overlaps:
                        pair = f"{overlaps[0][0]} <-> {overlaps[0][1]}"
                        raise ConflictError(
                            f"scope overlaps with stream {other_stream!r} "
                            f"(lane {other.get('lane')!r}: {pair}); narrow --scope or wait"
                        )

            current[stream] = {
                "lane": lane,
                "agent": agent,
                "scope": effective_scope,
                "since": now_stamp(),
            }
            atomic_write(self.reservations_file, json.dumps(current, indent=2) + "\n")
            self._record_event(
                {
                    "action": "reserve",
                    "id": None,
                    "agent": agent,
                    "lane": lane,
                    "stream": stream,
                    "status": "reserved",
                    "detail": effective_scope,
                }
            )
            return current[stream]

    def release_reservation(
        self, stream: str, lane: str, force: bool = False
    ) -> dict:
        self._state_dir.mkdir(parents=True, exist_ok=True)
        with FileLock(self.lock_path):
            current = self.reservations()
            entry = current.get(stream)
            if entry and entry.get("lane") != lane and not force:
                raise ConflictError(
                    f"stream {stream!r} is reserved by lane {entry.get('lane')!r}"
                )
            removed = current.pop(stream, None)
            atomic_write(self.reservations_file, json.dumps(current, indent=2) + "\n")
            self._record_event(
                {
                    "action": "release-reservation",
                    "id": None,
                    "agent": (removed or {}).get("agent", ""),
                    "lane": lane if not force else (removed or {}).get("lane", lane),
                    "stream": stream,
                    "status": "released",
                    "detail": "forced" if force else "",
                }
            )
            return current

    # -- sprint management -------------------------------------------------

    def _sync_sprint_file_unlocked(
        self,
        sprint_id: str,
        *,
        goal: str | None = None,
        capacity: int | None = None,
        dates: str | None = None,
        status: str | None = None,
        notes: str | None = None,
        rows: list[dict] | None = None,
        stream_scopes: dict[str, list[str]] | None = None,
    ) -> Path:
        sid = sprint_id.strip().upper()
        path = self._sprint_file(sid)
        existing_meta: dict = {}
        if path.is_file():
            existing_meta = parse_sprint_meta(path.read_text(encoding="utf-8"), sid)

        eff_goal = (goal if goal is not None else existing_meta.get("goal")) or f"Sprint {sid}"
        eff_dates = (dates if dates is not None else existing_meta.get("dates")) or "unscheduled"
        eff_capacity = (
            capacity if capacity is not None else existing_meta.get("capacity")
        ) or DEFAULT_CAPACITY
        eff_status = (status if status is not None else existing_meta.get("status")) or "planned"
        eff_notes = (
            notes if notes is not None else existing_meta.get("notes")
        ) or "- (none)"

        all_rows = rows if rows is not None else self.rows()
        scopes = stream_scopes if stream_scopes is not None else self.stream_scopes()
        status_map = self.status_index(all_rows)
        sprint_rows = sorted(
            [r for r in all_rows if r["Sprint"].strip().upper() == sid],
            key=lambda r: sort_key(r),
        )

        counts = {s: 0 for s in STATUSES}
        for r in sprint_rows:
            counts[r["Status"]] = counts.get(r["Status"], 0) + 1
        ready = ready_rows(sprint_rows, status_map=status_map)
        ready_ids = {r["ID"].upper() for r in ready}
        blocked_count = counts["open"] - len(ready)
        total = len(sprint_rows)
        pct = int(round((counts["done"] / total) * 100)) if total else 0
        progress = (
            f"- **Items:** {total} total — {counts['done']} done ({pct}%), "
            f"{counts['claimed']} claimed, {counts['open']} open "
            f"({len(ready)} ready, {blocked_count} blocked)"
        )

        if sprint_rows:
            table_lines = [
                "| ID | Priority | Stream | Status | Claimed by | Blockers | Item |",
                "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
            ]
            for r in sprint_rows:
                blocker = blocked_reason(r, status_map) or ("ready" if r["ID"].upper() in ready_ids else "-")
                table_lines.append(
                    render_row([
                        r["ID"],
                        r["Priority"],
                        r["Stream"] or "-",
                        r["Status"],
                        r["Claimed by"] or "-",
                        blocker,
                        r["Item"],
                    ])
                )
            items_table = "\n".join(table_lines)
        else:
            items_table = "- (no items assigned yet)"

        by_stream: dict[str, list[dict]] = {}
        for r in sprint_rows:
            by_stream.setdefault(r["Stream"].strip() or "unassigned", []).append(r)

        stream_lines = []
        for sname in sorted(by_stream):
            srows = by_stream[sname]
            s_open = sum(1 for r in srows if r["Status"] == "open")
            s_claimed = sum(1 for r in srows if r["Status"] == "claimed")
            s_done = sum(1 for r in srows if r["Status"] == "done")
            s_ready = sum(1 for r in srows if r["ID"].upper() in ready_ids)
            scope_str = ", ".join(f"`{g}`" for g in scopes.get(sname, [])) or "unspecified"
            stream_lines.append(
                f"- **{sname}** ({len(srows)} items: {s_done} done, {s_claimed} claimed, "
                f"{s_open} open / {s_ready} ready) — scope: {scope_str}"
            )
        streams_block = "\n".join(stream_lines) if stream_lines else "- (none yet)"

        wave = plan_wave(
            all_rows,
            reservations=self.reservations(),
            stream_scopes=scopes,
            sprint=sid,
            max_lanes=eff_capacity,
            status_map=status_map,
            sprint_meta={sid: {"status": eff_status, "capacity": eff_capacity}},
        )
        wave_lines = [
            f"- **Capacity:** {eff_capacity} max lanes "
            f"({len(wave['active_reservations'])} active reservation(s), "
            f"{len(wave['lanes'])} dispatchable lane(s))"
        ]
        for lane in wave["lanes"]:
            ids = ", ".join(item["id"] for item in lane["items"])
            wave_lines.append(
                f"- **{lane['lane_id']} ({lane['stream']})**: {ids} — scope: `{lane['scope'] or 'unscoped'}`"
            )
        for skipped in wave["deferred_by_scope"]:
            wave_lines.append(
                f"- **Deferred (scope conflict):** {skipped['stream']} ({skipped['reason']})"
            )
        for blk in wave["blocked"]:
            wave_lines.append(f"- **Blocked:** {blk['id']} ({blk['stream']}) — {blk['reason']}")
        wave_plan = "\n".join(wave_lines)

        body = SPRINT_TEMPLATE.format(
            sprint_id=sid,
            goal=eff_goal,
            dates=eff_dates,
            capacity=eff_capacity,
            status=eff_status,
            updated=now_stamp(),
            progress=progress,
            items_table=items_table,
            streams=streams_block,
            wave_plan=wave_plan,
            notes=eff_notes,
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(path, body)
        return path

    def write_sprint_plan(
        self,
        sprint_id: str,
        goal: str | None = None,
        capacity: int | None = None,
        dates: str | None = None,
        status: str | None = None,
        notes: str | None = None,
    ) -> Path:
        sid = sprint_id.strip().upper()
        if status is not None and status not in SPRINT_STATUSES:
            raise BacklogError(
                f"invalid sprint status {status!r}; expected one of {', '.join(SPRINT_STATUSES)}"
            )
        self._state_dir.mkdir(parents=True, exist_ok=True)
        with FileLock(self.lock_path):
            sp = self._sprint_file(sid)
            if not sp.is_file() and not goal:
                raise BacklogError(f"--goal is required when creating new sprint {sid}")
            path = self._sync_sprint_file_unlocked(
                sid,
                goal=goal,
                capacity=capacity,
                dates=dates,
                status=status,
                notes=notes,
            )
            self._record_event(
                {
                    "action": "sprint",
                    "id": sid,
                    "agent": "coordinator",
                    "status": status or parse_sprint_meta(path.read_text(encoding="utf-8"), sid)["status"],
                    "detail": goal or str(path.name),
                }
            )
            return path

    def sync_sprints(self, sprint_id: str | None = None) -> list[Path]:
        self._state_dir.mkdir(parents=True, exist_ok=True)
        with FileLock(self.lock_path):
            metas = self.sprint_meta_map()
            if sprint_id:
                sid = sprint_id.strip().upper()
                if sid not in metas:
                    raise BacklogError(f"no sprint file found for {sid}")
                targets = [sid]
            else:
                targets = sorted(metas.keys())
            written: list[Path] = []
            rows = self.rows()
            scopes = self.stream_scopes()
            for sid in targets:
                written.append(
                    self._sync_sprint_file_unlocked(sid, rows=rows, stream_scopes=scopes)
                )
            return written

    def sprint_summaries(self, sprint_id: str | None = None) -> list[dict]:
        rows = self.rows()
        status_map = self.status_index(rows)
        metas = self.sprint_meta_map()
        reservations = self.reservations()
        all_ids = sorted(
            set(metas.keys())
            | {r["Sprint"].strip().upper() for r in rows if r["Sprint"].strip()}
        )
        if sprint_id:
            target = sprint_id.strip().upper()
            if target not in all_ids:
                raise BacklogError(f"unknown sprint {sprint_id}")
            all_ids = [target]

        summaries: list[dict] = []
        for sid in all_ids:
            meta = metas.get(sid, {"goal": "", "dates": "unscheduled", "capacity": DEFAULT_CAPACITY, "status": "unplanned"})
            srows = [r for r in rows if r["Sprint"].strip().upper() == sid]
            counts = {s: 0 for s in STATUSES}
            for r in srows:
                counts[r["Status"]] = counts.get(r["Status"], 0) + 1
            ready = ready_rows(srows, status_map=status_map)
            blocked = counts["open"] - len(ready)
            total = len(srows)
            pct = round((counts["done"] / total) * 100.0, 1) if total else 0.0
            streams: dict[str, dict] = {}
            for r in srows:
                st = r["Stream"].strip() or "unassigned"
                entry = streams.setdefault(st, {"open": 0, "claimed": 0, "done": 0})
                entry[r["Status"]] = entry.get(r["Status"], 0) + 1
            active_streams = [st for st in streams if st in reservations]
            summaries.append({
                "id": sid,
                "status": meta.get("status", "planned"),
                "goal": meta.get("goal", ""),
                "dates": meta.get("dates", "unscheduled"),
                "capacity": meta.get("capacity", DEFAULT_CAPACITY),
                "total": total,
                "counts": counts,
                "ready": len(ready),
                "blocked": blocked,
                "percent_done": pct,
                "streams": streams,
                "active_reserved_streams": active_streams,
                "file": str(self._sprint_file(sid)) if self._sprint_file(sid).is_file() else None,
            })
        return summaries

    # -- archive & hygiene checks ------------------------------------------

    def check(self) -> dict:
        """Run structural, dependency, reservation, and sprint consistency checks."""
        text = self.read_text()
        lines = text.splitlines()
        issues: list[str] = []
        warnings: list[str] = []

        raw_rows: list[tuple[int, str, list[str]]] = []
        row_line_numbers: list[int] = []
        seen_ids: dict[str, int] = {}
        rows: list[dict] = []

        for line_no, line in enumerate(lines, start=1):
            match = ROW_RE.match(line)
            if not match:
                continue
            row_id = match.group(1).upper()
            row_line_numbers.append(line_no)
            cells = split_cells(line)
            raw_rows.append((line_no, row_id, cells))
            if len(cells) != EXPECTED_CELLS:
                issues.append(
                    f"line {line_no} ({row_id}): expected {EXPECTED_CELLS} cells, found {len(cells)}"
                )
                seen_ids.setdefault(row_id, line_no)
                continue
            if row_id in seen_ids:
                issues.append(
                    f"line {line_no} ({row_id}): duplicate id (first seen on line {seen_ids[row_id]})"
                )
            seen_ids[row_id] = line_no
            row = dict(zip(COLUMNS, cells))
            rows.append(row)

            if row["Priority"] not in PRIORITIES:
                issues.append(f"line {line_no} ({row_id}): invalid priority {row['Priority']!r}")
            if row["Status"] not in STATUSES:
                issues.append(f"line {line_no} ({row_id}): invalid status {row['Status']!r}")
            if not row["Item"]:
                issues.append(f"line {line_no} ({row_id}): empty Item cell")
            if not row["Stream"]:
                warnings.append(f"line {line_no} ({row_id}): empty Stream cell")
            if row["Status"] == "claimed":
                if not row["Claimed by"]:
                    issues.append(f"line {line_no} ({row_id}): claimed row without a claimant")
                else:
                    age = claim_age_hours(row["Claimed by"])
                    if age is not None and age >= STALE_CLAIM_HOURS:
                        warnings.append(
                            f"line {line_no} ({row_id}): claim by {row['Claimed by']!r} is {age:.1f}h old (>= {STALE_CLAIM_HOURS}h)"
                        )
            elif row["Status"] == "open" and row["Claimed by"]:
                warnings.append(
                    f"line {line_no} ({row_id}): open row still has text in Claimed by ({row['Claimed by']!r})"
                )
            elif row["Status"] == "done" and not row["Notes / Result"]:
                warnings.append(f"line {line_no} ({row_id}): done row has no Notes / Result")

        if not raw_rows:
            issues.append("no backlog table rows found")
        elif row_line_numbers:
            first, last = row_line_numbers[0], row_line_numbers[-1]
            for num in range(first, last + 1):
                if not ROW_RE.match(lines[num - 1]):
                    issues.append(
                        f"line {num}: non-row line splits the contiguous backlog table"
                    )
                    break

        archived = self.archived_rows()
        archived_ids = {r["ID"].upper() for r in archived}
        overlap_ids = sorted(set(seen_ids.keys()) & archived_ids)
        for oid in overlap_ids:
            issues.append(f"{oid}: present in both active backlog and backlog-archive.md")

        if self.archive_file.is_file():
            arch_text = self.archive_file.read_text(encoding="utf-8")
            for idx, line in enumerate(arch_text.splitlines(), start=1):
                m = ROW_RE.match(line)
                if not m:
                    continue
                cells = split_cells(line)
                rid = m.group(1).upper()
                if len(cells) != EXPECTED_CELLS:
                    issues.append(
                        f"archive line {idx} ({rid}): expected {EXPECTED_CELLS} cells, found {len(cells)}"
                    )
                    continue
                arow = dict(zip(COLUMNS, cells))
                if arow["Status"] not in ARCHIVE_STATUSES:
                    issues.append(
                        f"archive line {idx} ({rid}): invalid archived status {arow['Status']!r}"
                    )
                if arow["Status"] == "gated" and "closing lane" not in arow["Notes / Result"].lower():
                    issues.append(
                        f"archive line {idx} ({rid}): gated archived row must note its 'closing lane'"
                    )

        # Dependency reference & cycle checks
        status_map = self.status_index(rows)
        graph: dict[str, list[str]] = {}
        for r in rows:
            rid = r["ID"].upper()
            deps = extract_dependencies(r)
            graph[rid] = deps
            for dep in deps:
                if dep == rid:
                    issues.append(f"{rid}: self-dependency")
                elif dep not in status_map:
                    issues.append(f"{rid}: depends on {dep}, which does not exist")

        visiting: set[str] = set()
        visited: set[str] = set()

        def dfs(node: str, trail: list[str]) -> None:
            if node in visited:
                return
            if node in visiting:
                cycle = " -> ".join(trail[trail.index(node):] + [node])
                issues.append(f"dependency cycle detected: {cycle}")
                return
            visiting.add(node)
            for nxt in graph.get(node, []):
                if nxt in graph:
                    dfs(nxt, trail + [nxt])
            visiting.remove(node)
            visited.add(node)

        for nid in graph:
            dfs(nid, [nid])

        # Reservation overlap & age warnings
        reservations = self.reservations()
        res_items = list(reservations.items())
        for i, (s_a, e_a) in enumerate(res_items):
            for s_b, e_b in res_items[i + 1:]:
                if e_a.get("lane") == e_b.get("lane"):
                    continue
                overlaps = scopes_overlap(e_a.get("scope", ""), e_b.get("scope", ""))
                if overlaps:
                    issues.append(
                        f"active reservations {s_a!r} (lane {e_a.get('lane')}) and "
                        f"{s_b!r} (lane {e_b.get('lane')}) have overlapping scopes: "
                        f"{overlaps[0][0]} <-> {overlaps[0][1]}"
                    )

        # Sprint file consistency checks
        for sid, meta in self.sprint_meta_map().items():
            sp = self._sprint_file(sid)
            sp_text = sp.read_text(encoding="utf-8")
            sprint_table_ids = {
                split_cells(line)[0].upper()
                for line in sp_text.splitlines()
                if ROW_RE.match(line)
            }
            actual_ids = {r["ID"].upper() for r in rows if r["Sprint"].strip().upper() == sid}
            if sprint_table_ids != actual_ids:
                warnings.append(
                    f"sprint-{sid.lower()}.md is out of sync with backlog.md (run `sprint-sync --id {sid}`)"
                )

        return {
            "rows": len(rows),
            "archived_rows": len(archived),
            "issues": issues,
            "warnings": warnings,
            "ok": len(issues) == 0,
        }

    def archive_done(self, keep_recent: int = 25, dry_run: bool = False) -> dict:
        """Move older done rows from backlog.md into backlog-archive.md."""
        self._state_dir.mkdir(parents=True, exist_ok=True)
        with FileLock(self.lock_path):
            text = self.read_text()
            lines = text.splitlines()
            rows = self._rows_from_text(text)
            done = [r for r in rows if r["Status"] == "done"]
            if not done:
                return {"moved": [], "kept_done": 0, "dry_run": dry_run}

            def id_num(row: dict) -> int:
                m = re.search(r"(\d+)", row["ID"])
                return int(m.group(1)) if m else 0

            done_sorted = sorted(done, key=id_num)
            keep_ids = (
                {r["ID"].upper() for r in done_sorted[-keep_recent:]}
                if keep_recent > 0
                else set()
            )
            moved_rows = [
                r for r in rows if r["Status"] == "done" and r["ID"].upper() not in keep_ids
            ]
            if not moved_rows:
                return {"moved": [], "kept_done": len(done), "dry_run": dry_run}

            moved_ids = {r["ID"].upper() for r in moved_rows}
            moved_lines = [render_row([r[c] for c in COLUMNS]) for r in moved_rows]
            kept_lines = [
                line
                for line in lines
                if not (ROW_RE.match(line) and split_cells(line)[0].upper() in moved_ids)
            ]

            if not dry_run:
                atomic_write(self.path, "\n".join(kept_lines) + "\n")
                existing_arch = (
                    self.archive_file.read_text(encoding="utf-8")
                    if self.archive_file.is_file()
                    else "# quick-3d Backlog Archive\n\nCompleted rows moved from `docs/backlog.md`.\n"
                )
                if not existing_arch.endswith("\n"):
                    existing_arch += "\n"
                stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d")
                header = "| " + " | ".join(COLUMNS) + " |\n"
                sep = "| " + " | ".join(":---" for _ in COLUMNS) + " |\n"
                section = (
                    f"\n## Archived ({stamp}): {moved_rows[0]['ID']}..{moved_rows[-1]['ID']}\n\n"
                    + header
                    + sep
                    + "\n".join(moved_lines)
                    + "\n"
                )
                atomic_write(self.archive_file, existing_arch + section)
                self._record_event(
                    {
                        "action": "archive",
                        "id": f"{moved_rows[0]['ID']}..{moved_rows[-1]['ID']}",
                        "agent": "coordinator",
                        "status": "archived",
                        "detail": f"archived {len(moved_rows)} done row(s)",
                    }
                )

            return {
                "moved": [r["ID"] for r in moved_rows],
                "kept_done": len(done) - len(moved_rows),
                "dry_run": dry_run,
            }


# --------------------------------------------------------------------------
# selection, dependency, and concurrent wave planning helpers
# --------------------------------------------------------------------------


def priority_rank(priority: str) -> int:
    try:
        return PRIORITIES.index(priority.strip())
    except ValueError:
        return len(PRIORITIES)


def blocked_reason(row: dict, status_map: dict[str, dict]) -> str | None:
    """Return a human-readable blocker string if ``row`` has unmet dependencies."""
    if row["Status"] != "open":
        return None
    unmet: list[str] = []
    for dep_id in extract_dependencies(row):
        dep = status_map.get(dep_id)
        if dep is None:
            unmet.append(f"{dep_id} (missing)")
        elif dep["Status"] != "done":
            unmet.append(f"{dep_id} ({dep['Status']})")
    if unmet:
        return "depends on " + ", ".join(unmet)
    return None


def ready_rows(
    rows: list[dict],
    status_map: dict[str, dict] | None = None,
) -> list[dict]:
    """Open rows that are not blocked by an unfinished or missing dependency."""
    lookup = status_map if status_map is not None else {r["ID"].upper(): r for r in rows}
    ready = []
    for row in rows:
        if row["Status"] != "open":
            continue
        if blocked_reason(row, lookup) is not None:
            continue
        ready.append(row)
    return ready


def sort_key(row: dict, sprint_meta: dict[str, dict] | None = None) -> tuple:
    sprint = row["Sprint"].strip().upper()
    sprint_tier = 1
    if sprint_meta and sprint in sprint_meta:
        st = sprint_meta[sprint].get("status", "planned")
        if st == "active":
            sprint_tier = 0
        elif st == "completed":
            sprint_tier = 2
    return (
        priority_rank(row["Priority"]),
        sprint_tier,
        sprint or "zzz",
        row["ID"],
    )


def plan_wave(
    rows: list[dict],
    *,
    reservations: dict | None = None,
    stream_scopes: dict[str, list[str]] | None = None,
    sprint: str | None = None,
    max_lanes: int | None = None,
    status_map: dict[str, dict] | None = None,
    sprint_meta: dict[str, dict] | None = None,
) -> dict:
    """Partition ready work into conflict-free concurrent lanes up to capacity."""
    reservations = reservations or {}
    stream_scopes = stream_scopes or {}
    lookup = status_map if status_map is not None else {r["ID"].upper(): r for r in rows}

    # Resolve lane capacity ceiling.
    capacity = max_lanes
    if capacity is None and sprint and sprint_meta:
        meta = sprint_meta.get(sprint.strip().upper())
        if meta and meta.get("capacity"):
            capacity = int(meta["capacity"])
    if capacity is None and sprint_meta:
        active_caps = [
            int(m["capacity"])
            for m in sprint_meta.values()
            if m.get("status") == "active" and m.get("capacity")
        ]
        if active_caps:
            capacity = active_caps[0]
    if capacity is None:
        capacity = DEFAULT_CAPACITY

    filtered = rows
    if sprint:
        target_s = sprint.strip().upper()
        filtered = [r for r in rows if r["Sprint"].strip().upper() == target_s]

    ready = sorted(ready_rows(filtered, status_map=lookup), key=lambda r: sort_key(r, sprint_meta))
    blocked = [
        {
            "id": r["ID"],
            "priority": r["Priority"],
            "sprint": r["Sprint"],
            "stream": r["Stream"],
            "item": r["Item"],
            "reason": blocked_reason(r, lookup),
        }
        for r in sorted(filtered, key=lambda r: sort_key(r, sprint_meta))
        if r["Status"] == "open" and blocked_reason(r, lookup) is not None
    ]
    in_progress = [
        {
            "id": r["ID"],
            "priority": r["Priority"],
            "sprint": r["Sprint"],
            "stream": r["Stream"],
            "claimed_by": r["Claimed by"],
            "item": r["Item"],
        }
        for r in filtered
        if r["Status"] == "claimed"
    ]

    # Group ready rows by stream in priority order.
    by_stream: dict[str, list[dict]] = {}
    stream_order: list[str] = []
    for r in ready:
        st = r["Stream"].strip() or "unassigned"
        if st not in by_stream:
            by_stream[st] = []
            stream_order.append(st)
        by_stream[st].append(r)

    occupied_scopes: list[tuple[str, str]] = [
        (sname, entry.get("scope", ""))
        for sname, entry in reservations.items()
        if entry.get("scope")
    ]
    free_slots = max(0, capacity - len(reservations))

    lanes: list[dict] = []
    deferred_by_reserved: list[dict] = []
    deferred_by_scope: list[dict] = []
    deferred_by_capacity: list[dict] = []

    for idx, st in enumerate(stream_order, start=1):
        items_summary = [
            {
                "id": r["ID"],
                "priority": r["Priority"],
                "sprint": r["Sprint"],
                "item": r["Item"],
                "source": r["Source"],
            }
            for r in by_stream[st]
        ]
        scope_str = ", ".join(stream_scopes.get(st, []))
        if st in reservations:
            deferred_by_reserved.append(
                {
                    "stream": st,
                    "lane": reservations[st].get("lane"),
                    "agent": reservations[st].get("agent"),
                    "items": items_summary,
                }
            )
            continue

        conflict = None
        if scope_str:
            for other_stream, other_scope in occupied_scopes:
                overlaps = scopes_overlap(scope_str, other_scope)
                if overlaps:
                    conflict = f"overlaps {other_stream} ({overlaps[0][0]} <-> {overlaps[0][1]})"
                    break
        if conflict:
            deferred_by_scope.append(
                {
                    "stream": st,
                    "scope": scope_str,
                    "reason": conflict,
                    "items": items_summary,
                }
            )
            continue

        if len(lanes) >= free_slots:
            deferred_by_capacity.append(
                {
                    "stream": st,
                    "scope": scope_str,
                    "reason": f"capacity ceiling ({capacity} lanes)",
                    "items": items_summary,
                }
            )
            continue

        lane_num = len(reservations) + len(lanes) + 1
        lanes.append(
            {
                "lane_id": f"L{lane_num}",
                "stream": st,
                "scope": scope_str,
                "items": items_summary,
            }
        )
        if scope_str:
            occupied_scopes.append((st, scope_str))

    return {
        "sprint": sprint.strip().upper() if sprint else None,
        "capacity": capacity,
        "active_reservations": reservations,
        "in_progress": in_progress,
        "lanes": lanes,
        "deferred_by_reserved": deferred_by_reserved,
        "deferred_by_scope": deferred_by_scope,
        "deferred_by_capacity": deferred_by_capacity,
        "blocked": blocked,
    }


def write_sprint(
    sprint_id: str,
    goal: str,
    capacity: int = DEFAULT_CAPACITY,
    dates: str = "",
    items: list[str] | None = None,
    streams: list[str] | None = None,
    notes: str = "",
    status: str = "planned",
) -> Path:
    """Backwards-compatible helper to create/update a sprint markdown file."""
    return Backlog().write_sprint_plan(
        sprint_id=sprint_id,
        goal=goal,
        capacity=capacity,
        dates=dates or None,
        status=status,
        notes=notes or None,
    )


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def _row_summary(row: dict, status_map: dict[str, dict] | None = None) -> dict:
    reason = blocked_reason(row, status_map) if status_map is not None else None
    return {
        "id": row["ID"],
        "priority": row["Priority"],
        "sprint": row["Sprint"],
        "stream": row["Stream"],
        "item": row["Item"],
        "source": row["Source"],
        "status": row["Status"],
        "claimed_by": row["Claimed by"],
        "plan": row["Plan"],
        "notes": row["Notes / Result"],
        "depends_on": extract_dependencies(row),
        "blocked_by": reason,
    }


def cmd_list(args) -> int:
    store = Backlog()
    rows = store.rows()
    status_map = store.status_index(rows)
    sprint_meta = store.sprint_meta_map()
    if args.status:
        rows = [r for r in rows if r["Status"] == args.status]
    if args.sprint:
        target_s = args.sprint.strip().upper()
        rows = [r for r in rows if r["Sprint"].strip().upper() == target_s]
    if args.stream:
        rows = [r for r in rows if r["Stream"].strip() == args.stream]
    if args.ready:
        rows = [r for r in rows if r["Status"] == "open" and blocked_reason(r, status_map) is None]
    if args.blocked:
        rows = [r for r in rows if r["Status"] == "open" and blocked_reason(r, status_map) is not None]
    rows.sort(key=lambda r: sort_key(r, sprint_meta))
    if args.json:
        print(json.dumps([_row_summary(r, status_map) for r in rows], indent=2))
        return 0
    if not rows:
        print("(no matching rows)")
        return 0
    for row in rows:
        reason = blocked_reason(row, status_map)
        suffix = f"  [{reason}]" if reason else ""
        print(
            f"{row['ID']}  {row['Priority']}  {row['Sprint'] or '-':4}  "
            f"{row['Stream'] or '-':12}  {row['Status']:8}  {row['Item']}{suffix}"
        )
    return 0


def cmd_ready(args) -> int:
    store = Backlog()
    rows = store.rows()
    status_map = store.status_index(rows)
    sprint_meta = store.sprint_meta_map()
    if args.sprint:
        target_s = args.sprint.strip().upper()
        rows = [r for r in rows if r["Sprint"].strip().upper() == target_s]
    if args.stream:
        rows = [r for r in rows if r["Stream"].strip() == args.stream]

    ready = sorted(ready_rows(rows, status_map=status_map), key=lambda r: sort_key(r, sprint_meta))
    blocked = sorted(
        [r for r in rows if r["Status"] == "open" and blocked_reason(r, status_map) is not None],
        key=lambda r: sort_key(r, sprint_meta),
    )
    if args.json:
        print(
            json.dumps(
                {
                    "ready": [_row_summary(r, status_map) for r in ready],
                    "blocked": [_row_summary(r, status_map) for r in blocked],
                },
                indent=2,
            )
        )
        return 0
    print(f"Ready ({len(ready)}):")
    if not ready:
        print("  (none)")
    for r in ready:
        print(f"  {r['ID']}  {r['Priority']}  {r['Sprint'] or '-':4}  {r['Stream'] or '-':12}  {r['Item']}")
    if blocked:
        print(f"Blocked ({len(blocked)}):")
        for r in blocked:
            print(
                f"  {r['ID']}  {r['Priority']}  {r['Sprint'] or '-':4}  "
                f"{r['Stream'] or '-':12}  {blocked_reason(r, status_map)}  |  {r['Item']}"
            )
    return 0


def cmd_next(args) -> int:
    store = Backlog()
    rows = store.rows()
    status_map = store.status_index(rows)
    sprint_meta = store.sprint_meta_map()
    candidates = ready_rows(rows, status_map=status_map)
    if args.sprint:
        target_s = args.sprint.strip().upper()
        candidates = [r for r in candidates if r["Sprint"].strip().upper() == target_s]
    if args.stream:
        candidates = [r for r in candidates if r["Stream"].strip() == args.stream]
    if not candidates:
        print("(no ready rows)")
        return 0
    candidates.sort(key=lambda r: sort_key(r, sprint_meta))
    row = candidates[0]
    if args.json:
        print(json.dumps(_row_summary(row, status_map), indent=2))
    else:
        print(f"{row['ID']}  {row['Priority']}  {row['Sprint'] or '-':4}  {row['Stream']}  {row['Item']}")
    return 0


def cmd_claim(args) -> int:
    result = Backlog().claim(args.id, args.agent, args.plan, lane=args.lane)
    detail = f" ({result['detail']})" if result.get("detail") else ""
    print(f"claimed {result['id']} by {result['agent']}{detail}")
    return 0


def cmd_plan(args) -> int:
    result = Backlog().set_plan(args.id, args.agent, args.plan, lane=args.lane)
    print(f"plan recorded for {result['id']}")
    return 0


def cmd_close(args) -> int:
    result = Backlog().close(args.id, args.agent, args.notes, force=args.force, lane=args.lane)
    print(f"closed {result['id']}")
    return 0


def cmd_release(args) -> int:
    result = Backlog().release(args.id, args.agent, force=args.force, lane=args.lane)
    print(f"released {result['id']}")
    return 0


def cmd_add(args) -> int:
    result = Backlog().add(
        item=args.item,
        priority=args.priority,
        stream=args.stream,
        sprint=args.sprint,
        source=args.source,
        depends_on=args.depends_on or "",
    )
    print(f"added {result['id']}")
    return 0


def cmd_assign(args) -> int:
    result = Backlog().assign(args.id, args.sprint)
    print(f"assigned {result['id']} to sprint {result['detail'] or '(unassigned)'}")
    return 0


def cmd_reserve(args) -> int:
    entry = Backlog().reserve(
        args.stream,
        args.lane,
        args.scope,
        args.agent,
        allow_overlap=args.allow_overlap,
    )
    print(f"reserved stream {args.stream} for lane {args.lane} ({entry['scope']})")
    return 0


def cmd_release_reservation(args) -> int:
    Backlog().release_reservation(args.stream, args.lane, force=args.force)
    print(f"released stream {args.stream}")
    return 0


def cmd_reservations(args) -> int:
    current = Backlog().reservations()
    if args.json:
        print(json.dumps(current, indent=2))
        return 0
    if not current:
        print("(no active reservations)")
        return 0
    for stream, entry in sorted(current.items()):
        print(
            f"{stream:14} lane={entry.get('lane', '-'):12} "
            f"agent={entry.get('agent') or '-':14} since={entry.get('since', '-')}"
        )
        if entry.get("scope"):
            print(f"{'':14} scope: {entry['scope']}")
    return 0


def cmd_status(args) -> int:
    store = Backlog()
    rows = store.rows()
    if args.sprint:
        target_s = args.sprint.strip().upper()
        rows = [r for r in rows if r["Sprint"].strip().upper() == target_s]
    status_map = store.status_index()
    counts = {status: 0 for status in STATUSES}
    for row in rows:
        counts[row["Status"]] = counts.get(row["Status"], 0) + 1
    ready = ready_rows(rows, status_map=status_map)
    streams: dict[str, dict] = {}
    for row in rows:
        entry = streams.setdefault(
            row["Stream"] or "unassigned", {"open": 0, "claimed": 0, "done": 0}
        )
        entry[row["Status"]] = entry.get(row["Status"], 0) + 1
    payload = {
        "sprint": args.sprint.strip().upper() if args.sprint else None,
        "total": len(rows),
        "counts": counts,
        "ready": len(ready),
        "blocked": counts["open"] - len(ready),
        "streams": streams,
        "reservations": store.reservations(),
    }
    if args.json:
        print(json.dumps(payload, indent=2))
        return 0
    prefix = f"[{payload['sprint']}] " if payload["sprint"] else ""
    print(
        f"{prefix}{payload['total']} rows: "
        f"{counts['open']} open, {counts['claimed']} claimed, {counts['done']} done "
        f"({payload['ready']} ready, {payload['blocked']} blocked)"
    )
    for stream, entry in sorted(streams.items()):
        print(
            f"  {stream:14} open={entry['open']} claimed={entry['claimed']} done={entry['done']}"
        )
    for stream, entry in payload["reservations"].items():
        print(f"  reserved: {stream} -> lane {entry.get('lane')} (agent={entry.get('agent') or '-'})")
    return 0


def _print_event(event: dict, as_json: bool) -> None:
    if as_json:
        print(json.dumps(event), flush=True)
        return
    who = event.get("agent") or event.get("lane") or "-"
    lane = f"[{event['lane']}]" if event.get("lane") else ""
    stream = event.get("stream") or "-"
    print(
        f"{event.get('ts')}  {event.get('action', ''):20} "
        f"{str(event.get('id') or '-'):8} {stream:10} {who:14} {lane:12} "
        f"{event.get('status') or ''}",
        flush=True,
    )


def cmd_watch(args) -> int:
    """Stream backlog events (follow mode or --once snapshot)."""
    path = Backlog().events_file
    lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    if args.tail is not None and args.tail > 0:
        start_idx = max(0, len(lines) - args.tail)
    elif args.from_start or args.once:
        start_idx = 0
    else:
        start_idx = len(lines)

    seen = start_idx
    if seen < len(lines):
        for line in lines[seen:]:
            try:
                _print_event(json.loads(line), args.json)
            except json.JSONDecodeError:
                continue
        seen = len(lines)

    if args.once:
        return 0

    try:
        while True:
            if path.is_file():
                lines = path.read_text(encoding="utf-8").splitlines()
                for line in lines[seen:]:
                    try:
                        _print_event(json.loads(line), args.json)
                    except json.JSONDecodeError:
                        continue
                seen = len(lines)
            time.sleep(max(0.2, args.interval))
    except KeyboardInterrupt:
        return 0


def cmd_sprint(args) -> int:
    path = Backlog().write_sprint_plan(
        sprint_id=args.id,
        goal=args.goal,
        capacity=args.capacity,
        dates=args.dates,
        status=args.status,
        notes=args.notes,
    )
    print(f"wrote {path}")
    return 0


def cmd_sprints(args) -> int:
    summaries = Backlog().sprint_summaries(sprint_id=args.id)
    if args.json:
        print(json.dumps(summaries, indent=2))
        return 0
    if not summaries:
        print("(no sprints defined)")
        return 0
    for s in summaries:
        c = s["counts"]
        print(
            f"{s['id']:6}  {s['status']:10}  cap={s['capacity']}  "
            f"{c['done']}/{s['total']} done ({s['percent_done']}%)  "
            f"open={c['open']} (ready={s['ready']}, blocked={s['blocked']})  "
            f"claimed={c['claimed']}  |  {s['goal'] or '(no sprint doc)'}"
        )
    return 0


def cmd_sprint_sync(args) -> int:
    written = Backlog().sync_sprints(sprint_id=args.id)
    if not written:
        print("(no sprint files to sync)")
        return 0
    for p in written:
        print(f"synced {p}")
    return 0


def cmd_wave(args) -> int:
    store = Backlog()
    rows = store.rows()
    wave = plan_wave(
        rows,
        reservations=store.reservations(),
        stream_scopes=store.stream_scopes(),
        sprint=args.sprint,
        max_lanes=args.max_lanes,
        status_map=store.status_index(rows),
        sprint_meta=store.sprint_meta_map(),
    )
    if args.json:
        print(json.dumps(wave, indent=2))
        return 0
    label = f"sprint {wave['sprint']}" if wave["sprint"] else "all sprints"
    print(
        f"Wave plan ({label}, capacity={wave['capacity']}, "
        f"active_reservations={len(wave['active_reservations'])}, "
        f"dispatchable_lanes={len(wave['lanes'])}):"
    )
    if wave["in_progress"]:
        print("  In progress:")
        for item in wave["in_progress"]:
            print(f"    {item['id']}  [{item['stream']}]  {item['claimed_by']}  {item['item']}")
    if wave["lanes"]:
        print("  Dispatchable conflict-free lanes:")
        for lane in wave["lanes"]:
            ids = ", ".join(f"{it['id']} ({it['priority']})" for it in lane["items"])
            print(f"    {lane['lane_id']}  stream={lane['stream']:10}  scope={lane['scope'] or '-'}")
            print(f"        queue: {ids}")
    else:
        print("  (no free conflict-free lanes ready to dispatch)")
    if wave["deferred_by_reserved"]:
        print("  Deferred (stream already reserved):")
        for d in wave["deferred_by_reserved"]:
            ids = ", ".join(it["id"] for it in d["items"])
            print(f"    {d['stream']} (held by {d['lane']}): {ids}")
    if wave["deferred_by_scope"]:
        print("  Deferred (scope overlap):")
        for d in wave["deferred_by_scope"]:
            print(f"    {d['stream']}: {d['reason']}")
    if wave["deferred_by_capacity"]:
        print("  Deferred (capacity limit):")
        for d in wave["deferred_by_capacity"]:
            ids = ", ".join(it["id"] for it in d["items"])
            print(f"    {d['stream']}: {ids}")
    if wave["blocked"]:
        print("  Blocked on dependencies:")
        for b in wave["blocked"]:
            print(f"    {b['id']}  [{b['stream']}]  {b['reason']}")
    return 0


def cmd_check(args) -> int:
    report = Backlog().check()
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(
            f"checked {report['rows']} active row(s), "
            f"{report['archived_rows']} archived row(s): "
            f"{len(report['issues'])} issue(s), {len(report['warnings'])} warning(s)"
        )
        for issue in report["issues"]:
            print(f"  ISSUE: {issue}")
        for warning in report["warnings"]:
            print(f"  WARN:  {warning}")
    if report["issues"] or (args.strict and report["warnings"]):
        return 1
    return 0


def cmd_archive(args) -> int:
    result = Backlog().archive_done(keep_recent=args.keep_recent, dry_run=args.dry_run)
    if args.json:
        print(json.dumps(result, indent=2))
        return 0
    if not result["moved"]:
        print(f"nothing to archive (keeping {result['kept_done']} done row(s) active)")
    else:
        prefix = "[dry-run] would archive" if result["dry_run"] else "archived"
        print(
            f"{prefix} {len(result['moved'])} done row(s): "
            f"{', '.join(result['moved'])} (kept {result['kept_done']} recent)"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("list", help="list backlog rows")
    p.add_argument("--status", choices=STATUSES)
    p.add_argument("--sprint")
    p.add_argument("--stream")
    p.add_argument("--ready", action="store_true")
    p.add_argument("--blocked", action="store_true")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("ready", help="show ready and dependency-blocked open rows")
    p.add_argument("--sprint")
    p.add_argument("--stream")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_ready)

    p = sub.add_parser("next", help="show the highest-priority ready row")
    p.add_argument("--stream")
    p.add_argument("--sprint")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_next)

    p = sub.add_parser("claim", help="atomically claim a row")
    p.add_argument("id")
    p.add_argument("--agent", required=True)
    p.add_argument("--lane")
    p.add_argument("--plan")
    p.set_defaults(func=cmd_claim)

    p = sub.add_parser("plan", help="record the plan for a claimed row")
    p.add_argument("id")
    p.add_argument("--agent", required=True)
    p.add_argument("--lane")
    p.add_argument("--plan", required=True)
    p.set_defaults(func=cmd_plan)

    p = sub.add_parser("close", help="mark a row done")
    p.add_argument("id")
    p.add_argument("--agent", required=True)
    p.add_argument("--lane")
    p.add_argument("--notes", required=True)
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_close)

    p = sub.add_parser("release", help="release a claimed row back to open")
    p.add_argument("id")
    p.add_argument("--agent", required=True)
    p.add_argument("--lane")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_release)

    p = sub.add_parser("add", help="add a backlog row")
    p.add_argument("--item", required=True)
    p.add_argument("--priority", default="P1", choices=PRIORITIES)
    p.add_argument("--stream", default="core")
    p.add_argument("--sprint", default="")
    p.add_argument("--source", default="")
    p.add_argument("--depends-on", dest="depends_on")
    p.set_defaults(func=cmd_add)

    p = sub.add_parser("assign", help="assign a row to a sprint")
    p.add_argument("id")
    p.add_argument("--sprint", required=True)
    p.set_defaults(func=cmd_assign)

    p = sub.add_parser("reserve", help="reserve a stream for a lane")
    p.add_argument("--stream", required=True)
    p.add_argument("--lane", required=True)
    p.add_argument("--scope", default="")
    p.add_argument("--agent", default="")
    p.add_argument("--allow-overlap", action="store_true")
    p.set_defaults(func=cmd_reserve)

    p = sub.add_parser("release-reservation", help="release a stream reservation")
    p.add_argument("--stream", required=True)
    p.add_argument("--lane", required=True)
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_release_reservation)

    p = sub.add_parser("reservations", help="show stream reservations")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_reservations)

    p = sub.add_parser("status", help="summary of backlog state")
    p.add_argument("--sprint")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("watch", help="stream backlog events")
    p.add_argument("--interval", type=float, default=2.0)
    p.add_argument("--from-start", action="store_true")
    p.add_argument("--tail", type=int)
    p.add_argument("--once", action="store_true")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_watch)

    p = sub.add_parser("sprint", help="create or update a sprint plan file")
    p.add_argument("--id", required=True)
    p.add_argument("--goal", default=None)
    p.add_argument("--capacity", type=int, default=None)
    p.add_argument("--dates", default=None)
    p.add_argument("--status", choices=SPRINT_STATUSES, default=None)
    p.add_argument("--notes", default=None)
    p.set_defaults(func=cmd_sprint)

    for alias in ("sprints", "sprint-status"):
        p = sub.add_parser(alias, help="show sprint status and capacity summaries")
        p.add_argument("--id")
        p.add_argument("--json", action="store_true")
        p.set_defaults(func=cmd_sprints)

    p = sub.add_parser("sprint-sync", help="refresh sprint markdown files from backlog.md")
    p.add_argument("--id")
    p.set_defaults(func=cmd_sprint_sync)

    p = sub.add_parser("wave", help="plan conflict-free concurrent lanes from ready work")
    p.add_argument("--sprint")
    p.add_argument("--max-lanes", type=int)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_wave)

    p = sub.add_parser("check", help="validate backlog, dependencies, reservations, and sprints")
    p.add_argument("--strict", action="store_true")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("archive", help="archive older done rows into docs/backlog-archive.md")
    p.add_argument("--keep-recent", type=int, default=25)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_archive)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except ConflictError as exc:
        print(f"conflict: {exc}", file=sys.stderr)
        return 3
    except BacklogError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
