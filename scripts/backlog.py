#!/usr/bin/env python3
"""Concurrency-safe backlog store for quick-3d.

The backlog is a single markdown table, but it is edited by many agents at
once. Hand-editing the file is unsafe: two agents that read the file, change
one row each, and write it back will silently lose one of the two updates.
This module therefore owns *all* mutations of the backlog file and performs
them under an inter-process lock with an atomic replace, so a concurrent
agent either sees the update or blocks until it lands.

Commands
--------

  list    [--status open] [--sprint S1] [--stream core] [--json]
  next    [--stream X] [--json]
  claim   ID --agent NAME [--plan TEXT]
  plan    ID --agent NAME --plan TEXT
  close   ID --agent NAME --notes TEXT
  release ID --agent NAME
  add     --item TEXT [--priority P1] [--stream core] [--sprint S1]
          [--source TEXT] [--depends-on ID]
  assign  ID --sprint S1
  reserve --stream NAME --lane LANE [--scope TEXT] [--agent NAME]
  release-reservation --stream NAME --lane LANE
  reservations [--json]
  status  [--json]
  watch   [--interval 2] [--json]
  sprint  --id S2 --goal TEXT [--capacity N] [--dates TEXT]

Exit codes: 0 success, 1 validation/lookup failure, 2 usage or I/O error,
3 conflict (row already claimed, stream already reserved).
"""

from __future__ import annotations

import argparse
import errno
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from planning_dir import (
    backlog_path,
    events_path,
    reservations_path,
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
ROW_RE = re.compile(r"^\|\s*(B-\d+)\s*\|")
ID_RE = re.compile(r"B-\d+")
CLAIM_STAMP_RE = re.compile(r"@\s*(\d{4}-\d{2}-\d{2})[T ](\d{2}:\d{2})Z?")
STALE_CLAIM_HOURS = 24
LOCK_TIMEOUT_SECONDS = 30.0
LOCK_STALE_SECONDS = 120.0


class BacklogError(Exception):
    """User-facing error; reported without a traceback."""


class ConflictError(BacklogError):
    """Another agent owns the row or the stream."""


# --------------------------------------------------------------------------
# markdown table handling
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


def claim_age_hours(text: str) -> float | None:
    stamp = parse_stamp(text)
    if stamp is None:
        return None
    return (datetime.now(timezone.utc) - stamp).total_seconds() / 3600.0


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
            os.write(fd, f"{os.getpid()}\n".encode())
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
        delay = 0.02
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
            delay = min(delay * 1.5, 0.25)

    def __exit__(self, *exc_info) -> None:
        try:
            self.path.unlink()
        except OSError:
            pass


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    os.replace(str(tmp), str(path))


# --------------------------------------------------------------------------
# store
# --------------------------------------------------------------------------


class Backlog:
    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path) if path else backlog_path()
        self.lock_path = state_dir() / "backlog.lock"

    # -- raw file access ---------------------------------------------------

    def read_text(self) -> str:
        if not self.path.is_file():
            raise BacklogError(f"backlog not found at {self.path}")
        return self.path.read_text(encoding="utf-8")

    def rows(self) -> list[dict]:
        """Parsed rows as dictionaries keyed by column name."""
        text = self.read_text()
        raw, _, _ = parse_table(text)
        result = []
        for cells in raw:
            if len(cells) != EXPECTED_CELLS:
                continue
            result.append(dict(zip(COLUMNS, cells)))
        return result

    def row(self, issue_id: str) -> dict:
        for row in self.rows():
            if row["ID"].upper() == issue_id.upper():
                return row
        raise BacklogError(f"no backlog row with id {issue_id}")

    # -- mutation ----------------------------------------------------------

    def _with_locked_text(self, mutate) -> dict:
        """Read, mutate and write the backlog under the lock.

        ``mutate`` receives (lines, rows) and returns (new_text, result_dict).
        """
        state_dir().mkdir(parents=True, exist_ok=True)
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
        path = events_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False) + "\n")

    def _replace_row(self, lines: list[str], issue_id: str, cells: list[str]) -> None:
        for index, line in enumerate(lines):
            if ROW_RE.match(line) and split_cells(line)[0].upper() == issue_id.upper():
                lines[index] = render_row(cells)
                return
        raise BacklogError(f"no backlog row with id {issue_id}")

    def claim(self, issue_id: str, agent: str, plan: str | None = None) -> dict:
        """Atomically move an open row to claimed.

        Raises ConflictError when another agent holds a fresh claim.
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
                    "status": "claimed",
                    "detail": result_detail,
                },
            )

        return self._with_locked_text(mutate)

    def set_plan(self, issue_id: str, agent: str, plan: str) -> dict:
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
            cells = [target[c] for c in COLUMNS]
            cells[COLUMNS.index("Plan")] = plan
            self._replace_row(lines, target["ID"], cells)
            return (
                "\n".join(lines) + "\n",
                {
                    "action": "plan",
                    "id": target["ID"],
                    "agent": agent,
                    "status": target["Status"],
                    "detail": plan,
                },
            )

        return self._with_locked_text(mutate)

    def close(self, issue_id: str, agent: str, notes: str, force: bool = False) -> dict:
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
                    "status": "done",
                    "detail": note,
                },
            )

        return self._with_locked_text(mutate)

    def release(self, issue_id: str, agent: str) -> dict:
        def mutate(lines, rows):
            target = None
            for row in rows:
                if row["ID"].upper() == issue_id.upper():
                    target = row
                    break
            if target is None:
                raise BacklogError(f"no backlog row with id {issue_id}")
            holder = target["Claimed by"].split("@")[0].strip()
            if target["Status"] == "claimed" and holder != agent:
                raise ConflictError(f"{target['ID']} is claimed by {holder!r}")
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
                    "status": "open",
                    "detail": "released",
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
            used = []
            for row in rows:
                match = ID_RE.search(row["ID"])
                if match:
                    used.append(int(match.group(0).split("-")[1]))
            new_id = f"B-{(max(used) + 1) if used else 1:03d}"
            note = f"depends on {depends_on}" if depends_on else ""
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
                    "status": "open",
                    "detail": item,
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
            cells = [target[c] for c in COLUMNS]
            cells[COLUMNS.index("Sprint")] = sprint
            self._replace_row(lines, target["ID"], cells)
            return (
                "\n".join(lines) + "\n",
                {
                    "action": "assign",
                    "id": target["ID"],
                    "agent": "coordinator",
                    "status": target["Status"],
                    "detail": sprint,
                },
            )

        return self._with_locked_text(mutate)

    # -- reservations ------------------------------------------------------

    def reservations(self) -> dict:
        path = reservations_path()
        if not path.is_file():
            return {}
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}

    def reserve(self, stream: str, lane: str, scope: str = "", agent: str = "") -> dict:
        with FileLock(state_dir() / "backlog.lock"):
            current = self.reservations()
            entry = current.get(stream)
            if entry and entry.get("lane") != lane:
                raise ConflictError(
                    f"stream {stream!r} is reserved by lane {entry.get('lane')!r} "
                    f"(scope: {entry.get('scope', '')})"
                )
            current[stream] = {
                "lane": lane,
                "agent": agent,
                "scope": scope,
                "since": now_stamp(),
            }
            atomic_write(reservations_path(), json.dumps(current, indent=2) + "\n")
            self._record_event(
                {
                    "action": "reserve",
                    "id": None,
                    "agent": agent,
                    "lane": lane,
                    "stream": stream,
                    "status": "reserved",
                    "detail": scope,
                }
            )
            return current[stream]

    def release_reservation(self, stream: str, lane: str) -> dict:
        with FileLock(state_dir() / "backlog.lock"):
            current = self.reservations()
            entry = current.get(stream)
            if entry and entry.get("lane") != lane:
                raise ConflictError(
                    f"stream {stream!r} is reserved by lane {entry.get('lane')!r}"
                )
            current.pop(stream, None)
            atomic_write(reservations_path(), json.dumps(current, indent=2) + "\n")
            self._record_event(
                {
                    "action": "release-reservation",
                    "id": None,
                    "agent": "",
                    "lane": lane,
                    "stream": stream,
                    "status": "released",
                    "detail": "",
                }
            )
            return current


# --------------------------------------------------------------------------
# selection helpers
# --------------------------------------------------------------------------


def priority_rank(priority: str) -> int:
    try:
        return PRIORITIES.index(priority.strip())
    except ValueError:
        return len(PRIORITIES)


def ready_rows(rows: list[dict]) -> list[dict]:
    """Open rows that are not blocked by an unfinished dependency."""
    by_id = {row["ID"].upper(): row for row in rows}
    ready = []
    for row in rows:
        if row["Status"] != "open":
            continue
        match = re.search(r"depends on (B-\d+)", row.get("Notes / Result", ""))
        if match:
            dep = by_id.get(match.group(1).upper())
            if dep and dep["Status"] != "done":
                continue
        ready.append(row)
    return ready


def sort_key(row: dict) -> tuple:
    return (
        priority_rank(row["Priority"]),
        row["Sprint"].strip() or "zzz",
        row["ID"],
    )


# --------------------------------------------------------------------------
# sprint files
# --------------------------------------------------------------------------


SPRINT_TEMPLATE = """# Sprint {sprint_id} — {goal}

| Field | Value |
| :--- | :---- |
| Goal | {goal} |
| Dates | {dates} |
| Capacity | {capacity} concurrent lanes |
| Status | planned |

## Committed items

{items}

## Streams

{streams}

## Notes

{notes}
"""


def write_sprint(
    sprint_id: str,
    goal: str,
    capacity: int = 4,
    dates: str = "",
    items: list[str] | None = None,
    streams: list[str] | None = None,
    notes: str = "",
) -> Path:
    sprints_dir().mkdir(parents=True, exist_ok=True)
    path = sprints_dir() / f"sprint-{sprint_id.lower()}.md"
    body = SPRINT_TEMPLATE.format(
        sprint_id=sprint_id,
        goal=goal,
        dates=dates or "unscheduled",
        capacity=capacity,
        items="\n".join(f"- {item}" for item in (items or [])) or "- (none yet)",
        streams="\n".join(f"- {item}" for item in (streams or [])) or "- (none yet)",
        notes=notes or "- (none)",
    )
    atomic_write(path, body)
    return path


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def _row_summary(row: dict) -> dict:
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
    }


def cmd_list(args) -> int:
    rows = Backlog().rows()
    if args.status:
        rows = [r for r in rows if r["Status"] == args.status]
    if args.sprint:
        rows = [r for r in rows if r["Sprint"].strip() == args.sprint]
    if args.stream:
        rows = [r for r in rows if r["Stream"].strip() == args.stream]
    rows.sort(key=sort_key)
    if args.json:
        print(json.dumps([_row_summary(r) for r in rows], indent=2))
        return 0
    if not rows:
        print("(no matching rows)")
        return 0
    for row in rows:
        print(
            f"{row['ID']}  {row['Priority']}  {row['Sprint'] or '-':4}  "
            f"{row['Stream'] or '-':12}  {row['Status']:8}  {row['Item']}"
        )
    return 0


def cmd_next(args) -> int:
    rows = Backlog().rows()
    candidates = ready_rows(rows)
    if args.stream:
        candidates = [r for r in candidates if r["Stream"].strip() == args.stream]
    if not candidates:
        print("(no ready rows)")
        return 0
    candidates.sort(key=sort_key)
    row = candidates[0]
    if args.json:
        print(json.dumps(_row_summary(row), indent=2))
    else:
        print(f"{row['ID']}  {row['Priority']}  {row['Stream']}  {row['Item']}")
    return 0


def cmd_claim(args) -> int:
    result = Backlog().claim(args.id, args.agent, args.plan)
    detail = f" ({result['detail']})" if result.get("detail") else ""
    print(f"claimed {result['id']} by {result['agent']}{detail}")
    return 0


def cmd_plan(args) -> int:
    result = Backlog().set_plan(args.id, args.agent, args.plan)
    print(f"plan recorded for {result['id']}")
    return 0


def cmd_close(args) -> int:
    result = Backlog().close(args.id, args.agent, args.notes, force=args.force)
    print(f"closed {result['id']}")
    return 0


def cmd_release(args) -> int:
    result = Backlog().release(args.id, args.agent)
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
    print(f"assigned {result['id']} to sprint {result['detail']}")
    return 0


def cmd_reserve(args) -> int:
    entry = Backlog().reserve(args.stream, args.lane, args.scope, args.agent)
    print(f"reserved stream {args.stream} for lane {args.lane} ({entry['scope']})")
    return 0


def cmd_release_reservation(args) -> int:
    Backlog().release_reservation(args.stream, args.lane)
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
        print(f"{stream:14} lane={entry.get('lane', '-'):6} since={entry.get('since', '-')}")
        if entry.get("scope"):
            print(f"{'':14} scope: {entry['scope']}")
    return 0


def cmd_status(args) -> int:
    rows = Backlog().rows()
    counts = {status: 0 for status in STATUSES}
    for row in rows:
        counts[row["Status"]] = counts.get(row["Status"], 0) + 1
    ready = ready_rows(rows)
    streams: dict[str, dict] = {}
    for row in rows:
        entry = streams.setdefault(
            row["Stream"] or "unassigned", {"open": 0, "claimed": 0, "done": 0}
        )
        entry[row["Status"]] = entry.get(row["Status"], 0) + 1
    payload = {
        "total": len(rows),
        "counts": counts,
        "ready": len(ready),
        "streams": streams,
        "reservations": Backlog().reservations(),
    }
    if args.json:
        print(json.dumps(payload, indent=2))
        return 0
    print(
        f"{payload['total']} rows: "
        f"{counts['open']} open, {counts['claimed']} claimed, {counts['done']} done "
        f"({payload['ready']} ready)"
    )
    for stream, entry in sorted(streams.items()):
        print(
            f"  {stream:14} open={entry['open']} claimed={entry['claimed']} done={entry['done']}"
        )
    for stream, entry in payload["reservations"].items():
        print(f"  reserved: {stream} -> lane {entry.get('lane')}")
    return 0


def cmd_watch(args) -> int:
    """Stream backlog events as they happen (follow mode)."""
    path = events_path()
    seen = 0
    if path.is_file():
        seen = len(path.read_text(encoding="utf-8").splitlines())
    try:
        while True:
            if path.is_file():
                lines = path.read_text(encoding="utf-8").splitlines()
                for line in lines[seen:]:
                    seen = len(lines)
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if args.json:
                        print(json.dumps(event), flush=True)
                    else:
                        who = event.get("agent") or event.get("lane") or "-"
                        print(
                            f"{event.get('ts')}  {event.get('action', ''):20} "
                            f"{str(event.get('id') or '-'):8} {who:18} "
                            f"{event.get('status') or ''}",
                            flush=True,
                        )
            time.sleep(max(0.2, args.interval))
    except KeyboardInterrupt:
        return 0


def cmd_sprint(args) -> int:
    rows = Backlog().rows()
    items = [f"{r['ID']} — {r['Item']}" for r in rows if r["Sprint"] == args.id]
    streams = sorted({r["Stream"] for r in rows if r["Sprint"] == args.id and r["Stream"]})
    path = write_sprint(
        args.id,
        args.goal,
        capacity=args.capacity,
        dates=args.dates,
        items=items,
        streams=streams,
        notes=args.notes,
    )
    print(f"wrote {path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("list", help="list backlog rows")
    p.add_argument("--status", choices=STATUSES)
    p.add_argument("--sprint")
    p.add_argument("--stream")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("next", help="show the highest-priority ready row")
    p.add_argument("--stream")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_next)

    p = sub.add_parser("claim", help="atomically claim a row")
    p.add_argument("id")
    p.add_argument("--agent", required=True)
    p.add_argument("--plan")
    p.set_defaults(func=cmd_claim)

    p = sub.add_parser("plan", help="record the plan for a claimed row")
    p.add_argument("id")
    p.add_argument("--agent", required=True)
    p.add_argument("--plan", required=True)
    p.set_defaults(func=cmd_plan)

    p = sub.add_parser("close", help="mark a row done")
    p.add_argument("id")
    p.add_argument("--agent", required=True)
    p.add_argument("--notes", required=True)
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_close)

    p = sub.add_parser("release", help="release a claimed row back to open")
    p.add_argument("id")
    p.add_argument("--agent", required=True)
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
    p.set_defaults(func=cmd_reserve)

    p = sub.add_parser("release-reservation", help="release a stream reservation")
    p.add_argument("--stream", required=True)
    p.add_argument("--lane", required=True)
    p.set_defaults(func=cmd_release_reservation)

    p = sub.add_parser("reservations", help="show stream reservations")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_reservations)

    p = sub.add_parser("status", help="summary of backlog state")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("watch", help="stream backlog events")
    p.add_argument("--interval", type=float, default=2.0)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_watch)

    p = sub.add_parser("sprint", help="write a sprint plan file")
    p.add_argument("--id", required=True)
    p.add_argument("--goal", required=True)
    p.add_argument("--capacity", type=int, default=4)
    p.add_argument("--dates", default="")
    p.add_argument("--notes", default="")
    p.set_defaults(func=cmd_sprint)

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
