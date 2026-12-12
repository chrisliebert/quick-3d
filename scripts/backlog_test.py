#!/usr/bin/env python3
"""Automated test suite for quick-3d backlog, sprint planning, and concurrency.

Runs all unit tests and multi-process race tests inside isolated temporary
planning directories via QUICK3D_PLANNING_DIR so the repository's live docs/
files are never modified.

Usage:
    python scripts/backlog_test.py
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True

SCRIPTS_DIR = Path(__file__).resolve().parent
BACKLOG_SCRIPT = SCRIPTS_DIR / "backlog.py"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import backlog as bl  # noqa: E402


SEED_HEADER = """# quick-3d Backlog

| ID | Priority | Sprint | Stream | Item | Source | Status | Claimed by | Plan | Notes / Result |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
"""

SEED_FOOTER = """
## Streams and scopes

- **core** — `src/**`, `Cargo.toml`
- **ffi** — `quick3d.i`, `ffi/**`
- **docs** — `README.md`, `docs/**`
- **build** — `.github/**`
- **tests** — `tests/**`
"""


def make_row(
    rid: str,
    *,
    priority: str = "P1",
    sprint: str = "S1",
    stream: str = "core",
    item: str = "Sample item",
    source: str = "src/lib.rs",
    status: str = "open",
    claimed_by: str = "",
    plan: str = "",
    notes: str = "",
) -> str:
    return bl.render_row([
        rid,
        priority,
        sprint,
        stream,
        item,
        source,
        status,
        claimed_by,
        plan,
        notes,
    ])


def run_cli(planning_dir: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["QUICK3D_PLANNING_DIR"] = str(planning_dir)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run(
        [sys.executable, str(BACKLOG_SCRIPT), *args],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


class BacklogTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.plan_dir = Path(self._tmp.name)
        self.backlog_file = self.plan_dir / "backlog.md"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _write_backlog(self, rows: list[str], footer: str = SEED_FOOTER) -> bl.Backlog:
        self.plan_dir.mkdir(parents=True, exist_ok=True)
        content = SEED_HEADER + "\n".join(rows) + "\n" + footer
        self.backlog_file.write_text(content, encoding="utf-8")
        return bl.Backlog(self.backlog_file)

    # ------------------------------------------------------------------
    # table formatting, pipe escaping, and conflict guarantees
    # ------------------------------------------------------------------

    def test_pipe_and_backslash_escaping_roundtrip(self) -> None:
        store = self._write_backlog([
            make_row("B-001", item="Handle a | b and C:\\path cleanly"),
        ])
        row = store.row("B-001")
        self.assertEqual(row["Item"], r"Handle a \| b and C:\\path cleanly")
        store.claim("B-001", agent="worker-1", plan="check a | b")
        store.close("B-001", agent="worker-1", notes="verified x | y")
        report = store.check()
        self.assertTrue(report["ok"], report)

    def test_claim_conflict_stale_takeover_and_release(self) -> None:
        store = self._write_backlog([
            make_row("B-001", stream="core"),
            make_row(
                "B-002",
                stream="docs",
                status="claimed",
                claimed_by="ghost @ 2020-01-01T00:00Z",
            ),
            make_row("B-003", stream="build", status="done", notes="2026-12-10: finished"),
        ])
        store.claim("B-001", agent="alice", plan="first claim")
        with self.assertRaises(bl.ConflictError):
            store.claim("B-001", agent="bob", plan="steal attempt")
        # Same agent can refresh its own claim.
        store.claim("B-001", agent="alice", plan="updated plan")

        # Another agent cannot close or release alice's active claim without --force.
        with self.assertRaises(bl.ConflictError):
            store.close("B-001", agent="bob", notes="bad close")
        with self.assertRaises(bl.ConflictError):
            store.release("B-001", agent="bob")

        store.release("B-001", agent="alice")
        self.assertEqual(store.row("B-001")["Status"], "open")
        self.assertEqual(store.row("B-001")["Claimed by"], "")

        # Stale >24h claim can be taken over cleanly.
        res = store.claim("B-002", agent="alice", plan="recover stale")
        self.assertIn("taken over from ghost", res["detail"])

        # Done row cannot be claimed.
        with self.assertRaises(bl.ConflictError):
            store.claim("B-003", agent="alice", plan="reclaim done")

    # ------------------------------------------------------------------
    # true multi-process concurrency tests
    # ------------------------------------------------------------------

    def test_multiprocess_claim_race_single_winner(self) -> None:
        self._write_backlog([make_row("B-001", stream="core")])

        def attempt(idx: int) -> subprocess.CompletedProcess[str]:
            return run_cli(
                self.plan_dir,
                "claim",
                "B-001",
                "--agent",
                f"racer-{idx}",
                "--plan",
                f"plan-{idx}",
            )

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(attempt, range(8)))

        exit_codes = [r.returncode for r in results]
        self.assertEqual(exit_codes.count(0), 1, [(r.returncode, r.stdout, r.stderr) for r in results])
        self.assertEqual(exit_codes.count(3), 7, exit_codes)

        winner_out = [r.stdout.strip() for r in results if r.returncode == 0][0]
        winner_agent = winner_out.split(" by ")[1].split()[0]
        row = bl.Backlog(self.backlog_file).row("B-001")
        self.assertEqual(row["Status"], "claimed")
        self.assertTrue(row["Claimed by"].startswith(winner_agent + " @ "))
        self.assertTrue(bl.Backlog(self.backlog_file).check()["ok"])

    def test_multiprocess_reserve_race_single_winner(self) -> None:
        self._write_backlog([make_row("B-001", stream="core")])

        def attempt_reserve(idx: int) -> subprocess.CompletedProcess[str]:
            return run_cli(
                self.plan_dir,
                "reserve",
                "--stream",
                "core",
                "--lane",
                f"L{idx}",
                "--scope",
                "src/**",
                "--agent",
                f"agent-{idx}",
            )

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(attempt_reserve, range(8)))

        exit_codes = [r.returncode for r in results]
        self.assertEqual(exit_codes.count(0), 1, exit_codes)
        self.assertEqual(exit_codes.count(3), 7, exit_codes)

        res = bl.Backlog(self.backlog_file).reservations()
        self.assertIn("core", res)
        winner_lane = res["core"]["lane"]

        # Only the winning lane can claim B-001; losing lanes get ConflictError (exit 3).
        other_lane = "L0" if winner_lane != "L0" else "L1"
        bad = run_cli(
            self.plan_dir, "claim", "B-001", "--agent", "intruder", "--lane", other_lane
        )
        self.assertEqual(bad.returncode, 3)

        good = run_cli(
            self.plan_dir,
            "claim",
            "B-001",
            "--agent",
            f"agent-{winner_lane[1:]}",
            "--lane",
            winner_lane,
            "--plan",
            "won reserve race",
        )
        self.assertEqual(good.returncode, 0, good.stderr)

    def test_multiprocess_disjoint_rows_zero_lost_updates(self) -> None:
        rows = [make_row(f"B-{i:03d}", stream=f"stream-{i}") for i in range(1, 9)]
        self._write_backlog(rows, footer="\n## Streams and scopes\n")

        def claim_and_close(idx: int) -> tuple[int, int]:
            bid = f"B-{idx:03d}"
            agent = f"worker-{idx}"
            c = run_cli(self.plan_dir, "claim", bid, "--agent", agent, "--plan", f"do {bid}")
            d = run_cli(self.plan_dir, "close", bid, "--agent", agent, "--notes", f"verified {bid}")
            return (c.returncode, d.returncode)

        with ThreadPoolExecutor(max_workers=8) as pool:
            outcomes = list(pool.map(claim_and_close, range(1, 9)))

        self.assertTrue(all(o == (0, 0) for o in outcomes), outcomes)
        store = bl.Backlog(self.backlog_file)
        done_ids = {r["ID"] for r in store.rows() if r["Status"] == "done"}
        self.assertEqual(done_ids, {f"B-{i:03d}" for i in range(1, 9)})
        events = (self.plan_dir / ".backlog" / "events.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(events), 16)
        self.assertTrue(store.check()["ok"])

    # ------------------------------------------------------------------
    # stream reservations, scope overlap, and stream-aware claim
    # ------------------------------------------------------------------

    def test_reservations_overlap_and_stream_claim_enforcement(self) -> None:
        store = self._write_backlog([
            make_row("B-001", stream="core"),
            make_row("B-002", stream="tests"),
            make_row("B-003", stream="ffi"),
        ])
        store.reserve("core", lane="L1", scope="src/**", agent="alice")

        # Another lane cannot reserve the same stream.
        with self.assertRaises(bl.ConflictError):
            store.reserve("core", lane="L2", scope="src/lib.rs", agent="bob")

        # Another lane cannot reserve a custom/different stream with overlapping scope.
        with self.assertRaises(bl.ConflictError):
            store.reserve("tests", lane="L2", scope="tests/**, src/lib.rs", agent="bob")

        # Disjoint scope succeeds.
        store.reserve("tests", lane="L2", scope="tests/**", agent="bob")
        store.reserve("ffi", lane="L3", scope="", agent="carol")  # falls back to ffi default scope
        self.assertIn("quick3d.i", store.reservations()["ffi"]["scope"])

        # Stream-aware claim blocks mismatched agent/lane, allows owner.
        with self.assertRaises(bl.ConflictError):
            store.claim("B-001", agent="bob", lane="L2")
        with self.assertRaises(bl.ConflictError):
            store.claim("B-001", agent="mallory")
        store.claim("B-001", agent="alice", lane="L1", plan="owned claim")

        # Wrong lane cannot release reservation without force.
        with self.assertRaises(bl.ConflictError):
            store.release_reservation("core", lane="L2")
        store.release_reservation("core", lane="L1")
        self.assertNotIn("core", store.reservations())

    # ------------------------------------------------------------------
    # dependency gating (single, multi, and archived) + next selection
    # ------------------------------------------------------------------

    def test_dependency_gating_multi_deps_and_archive(self) -> None:
        store = self._write_backlog([
            make_row("B-001", priority="P1", sprint="S1", stream="core", status="done", notes="2026-12-10: done"),
            make_row("B-002", priority="P1", sprint="S1", stream="core", status="open"),
            make_row("B-003", priority="P0", sprint="S1", stream="ffi", notes="depends on B-001, B-002"),
            make_row("B-004", priority="P2", sprint="S2", stream="docs", notes="depends on B-000"),
            make_row("B-005", priority="P1", sprint="S2", stream="build", notes="depends on B-099"),
        ])
        (self.plan_dir / "backlog-archive.md").write_text(
            SEED_HEADER
            + make_row("B-000", status="done", notes="archived done") + "\n"
            + make_row("B-099", status="gated", notes="closing lane: macOS") + "\n",
            encoding="utf-8",
        )

        status_map = store.status_index()
        ready = bl.ready_rows(store.rows(), status_map=status_map)
        ready_ids = [r["ID"] for r in ready]
        # B-003 blocked by B-002 (even though B-001 is done); B-004 unblocked by archived B-000;
        # B-005 blocked by gated B-099.
        self.assertEqual(set(ready_ids), {"B-002", "B-004"})

        # Once B-002 closes, B-003 (P0) becomes ready and wins `next`.
        store.claim("B-002", agent="alice")
        store.close("B-002", agent="alice", notes="done")
        r = run_cli(self.plan_dir, "next", "--sprint", "S1", "--json")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(json.loads(r.stdout)["id"], "B-003")

    # ------------------------------------------------------------------
    # sprint planning, auto-sync, and concurrent wave scheduling
    # ------------------------------------------------------------------

    def test_sprint_lifecycle_sync_and_wave_planning(self) -> None:
        store = self._write_backlog([
            make_row("B-001", priority="P0", sprint="S1", stream="core"),
            make_row("B-002", priority="P1", sprint="S1", stream="ffi"),
            make_row("B-003", priority="P1", sprint="S1", stream="ffi", notes="depends on B-002"),
            make_row("B-004", priority="P1", sprint="S1", stream="docs"),
            make_row("B-005", priority="P2", sprint="S1", stream="build"),
            make_row("B-006", priority="P2", sprint="S1", stream="tests"),
            make_row("B-007", priority="P0", sprint="S2", stream="core"),
        ])
        s1_path = store.write_sprint_plan(
            "S1",
            goal="Initial sprint",
            capacity=3,
            dates="2026-12-10..2026-12-24",
            status="active",
            notes="Keep capacity at 3 lanes.",
        )
        self.assertTrue(s1_path.is_file())

        # Wave planning respects capacity=3 and dependency blocking (B-003 blocked on B-002).
        r = run_cli(self.plan_dir, "wave", "--sprint", "S1", "--json")
        self.assertEqual(r.returncode, 0, r.stderr)
        wave = json.loads(r.stdout)
        self.assertEqual(len(wave["lanes"]), 3)
        self.assertEqual([l["stream"] for l in wave["lanes"]], ["core", "ffi", "docs"])
        self.assertEqual(len(wave["deferred_by_capacity"]), 2)
        self.assertEqual([b["id"] for b in wave["blocked"]], ["B-003"])

        # Claiming/closing B-002 auto-syncs sprint-s1.md and unblocks B-003!
        store.claim("B-002", agent="ffi-dev", plan="update C FFI")
        store.close("B-002", agent="ffi-dev", notes="C FFI updated")
        s1_text = s1_path.read_text(encoding="utf-8")
        self.assertIn("1 done", s1_text)
        self.assertIn("Keep capacity at 3 lanes.", s1_text)
        # B-003 should no longer be blocked in sprint-s1.md.
        self.assertNotIn("Blocked:** B-003", s1_text)

        # Updating sprint status preserves goal/notes.
        store.write_sprint_plan("S1", status="completed")
        meta = bl.parse_sprint_meta(s1_path.read_text(encoding="utf-8"), "S1")
        self.assertEqual(meta["status"], "completed")
        self.assertEqual(meta["goal"], "Initial sprint")
        self.assertEqual(meta["capacity"], 3)

        # Assign moves B-007 from S2 -> S1 and updates sprint-s1.md.
        store.assign("B-007", "S1")
        self.assertIn("| B-007 |", s1_path.read_text(encoding="utf-8"))

        # Explicit sprint-sync CLI works and sprints summary reflects updated counts.
        sync_res = run_cli(self.plan_dir, "sprint-sync", "--id", "S1")
        self.assertEqual(sync_res.returncode, 0, sync_res.stderr)
        sprints_res = run_cli(self.plan_dir, "sprints", "--id", "S1", "--json")
        self.assertEqual(sprints_res.returncode, 0, sprints_res.stderr)
        summary = json.loads(sprints_res.stdout)[0]
        self.assertEqual(summary["id"], "S1")
        self.assertEqual(summary["counts"]["done"], 1)

    # ------------------------------------------------------------------
    # hygiene checker, archive, and watch event streaming
    # ------------------------------------------------------------------

    def test_check_catches_cycles_bad_deps_and_structural_errors(self) -> None:
        store = self._write_backlog([
            make_row("B-001", notes="depends on B-002"),
            make_row("B-002", notes="depends on B-001"),
            make_row("B-003", notes="depends on B-999"),
        ])
        report = store.check()
        self.assertFalse(report["ok"])
        joined = "\n".join(report["issues"])
        self.assertIn("dependency cycle detected", joined)
        self.assertIn("B-999, which does not exist", joined)

    def test_archive_moves_old_done_and_watch_streams_events(self) -> None:
        store = self._write_backlog([
            make_row("B-001", status="done", notes="2026-12-01: old 1"),
            make_row("B-002", status="done", notes="2026-12-02: old 2"),
            make_row("B-003", status="done", notes="2026-12-03: recent"),
            make_row("B-004", status="open", notes="depends on B-001"),
        ])
        dry = store.archive_done(keep_recent=1, dry_run=True)
        self.assertEqual(dry["moved"], ["B-001", "B-002"])
        self.assertEqual(len(store.rows()), 4)

        res = store.archive_done(keep_recent=1, dry_run=False)
        self.assertEqual(res["moved"], ["B-001", "B-002"])
        self.assertEqual([r["ID"] for r in store.rows()], ["B-003", "B-004"])
        self.assertTrue((self.plan_dir / "backlog-archive.md").is_file())
        self.assertTrue(store.check()["ok"])
        # B-004 still sees archived B-001 as done!
        self.assertEqual([r["ID"] for r in bl.ready_rows(store.rows(), store.status_index())], ["B-004"])

        w = run_cli(self.plan_dir, "watch", "--once", "--from-start", "--json")
        self.assertEqual(w.returncode, 0, w.stderr)
        events = [json.loads(line) for line in w.stdout.splitlines() if line.strip()]
        self.assertTrue(any(e["action"] == "archive" for e in events))

    # ------------------------------------------------------------------
    # live repo sanity check
    # ------------------------------------------------------------------

    def test_live_repo_backlog_and_sprints_are_clean(self) -> None:
        report = bl.Backlog().check()
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["warnings"], [], report)


if __name__ == "__main__":
    unittest.main(verbosity=2)
