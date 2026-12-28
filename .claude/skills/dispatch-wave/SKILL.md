---
name: dispatch-wave
description: >-
  Plan sprints and dispatch conflict-free concurrent agent lanes across quick-3d
  backlog workstreams using scripts/backlog.py. Handles sprint setup and sync,
  disjoint stream reservations, scope-overlap gating, wave computation,
  rolling refill as lanes finish, and final verification gates.
---

# Dispatch Wave — Concurrent Backlog Streaming & Sprint Planning

Orchestrates concurrent worker agents over `docs/backlog.md` and `docs/sprints/` so multiple disjoint streams (`core`, `ffi`, `docs`, `build`, `tests`, or explicit sub-scopes) execute in parallel up to the active sprint's lane capacity without lost table updates or overlapping file edits.

## When to Use

- Planning or kicking off a sprint (`sprint`, `assign`, `sprints`, `wave`)
- Running multiple concurrent agents across independent streams (`ffi`, `docs`, `build`, `tests`, `core`)
- Monitoring in-flight lanes (`watch`, `status`, `reservations`) and refilling freed slots as dependencies (`depends on B-xxx`) become `done`

---

## Step 1 — Pre-Flight & Sprint Setup

1. Validate backlog hygiene and sprint state before dispatching any lane:
   ```powershell
   python scripts\backlog.py check
   python scripts\backlog.py sprints
   python scripts\backlog.py status
   ```
   `check` must report `0 issue(s)`. Resolve or note any stale claims or out-of-sync sprint files (`python scripts\backlog.py sprint-sync`) first.
2. Create or activate the target sprint if needed:
   ```powershell
   python scripts\backlog.py sprint --id S1 --goal "<sprint goal>" --capacity 5 --dates "YYYY-MM-DD..YYYY-MM-DD" --status active
   ```
   Assign or add rows as needed (`assign ID --sprint S1`, `add --item "..." --sprint S1 --stream <stream> --depends-on B-xxx`). Never hand-edit `docs/backlog.md`.
3. Ensure the working tree has no conflicting uncommitted changes before launching concurrent writers (`git status`).

---

## Step 2 — Compute a Conflict-Free Wave Plan

Run the wave planner for the active sprint:
```powershell
python scripts\backlog.py wave --sprint S1 --json
```
`wave` enforces:
- **Priority & Sprint Order**: `P0` -> `P1` -> `P2` -> `P3`, active sprint first.
- **Dependency Gating**: rows with unfinished `depends on B-xxx` (including multi-dependency lists) stay in `blocked` until all prerequisites are `done`.
- **Stream & Scope Disjointness**: at most one lane per stream/scope pattern; overlapping globs (for example `src/**` vs `src/lib.rs`) are automatically flagged so concurrent writers never collide on the same file.
- **Sprint Capacity**: total concurrent lanes (active reservations + newly scheduled lanes) never exceed `--max-lanes` / the sprint's `Capacity`.

---

## Step 3 — Reserve Streams and Dispatch Concurrent Subagents

For each dispatchable lane in `wave["lanes"]`:

1. **Pre-reserve or have the worker reserve its stream** under lock:
   ```powershell
   python scripts\backlog.py reserve --stream <stream> --lane L1 --scope "<disjoint globs>" --agent <worker-name>
   ```
   If `reserve` exits with code `3` (conflict), another lane owns that stream or an overlapping scope — do not force-share it.
2. **Prepare the lane brief** using [`./assets/lane-brief-template.txt`](./assets/lane-brief-template.txt):
   - Lane ID, worker agent name, target sprint (`S1`), assigned stream (`ffi`, `docs`, etc.)
   - Exact ordered row IDs (`B-xxx`)
   - Explicit file scope (`ALLOW`) and `DO-NOT-TOUCH` paths
   - Exact verification commands (`cargo check`, `cargo test`, `python scripts\backlog.py check`, etc.)
3. **Launch concurrent workers** with `invoke_subagent` (`TypeName: "self"`, unique `Role` per lane such as `"FFI Stream Worker"`, `"Docs Stream Worker"`, embedding the full brief directly in `Prompt` with zero scratch files on disk).
   - **Serialization rules**:
     - Never launch two lanes that both edit `src/lib.rs` (if `tests` edits `src/lib.rs`, scope it explicitly and wait for `core` to finish).
     - Never run two windowed `interactive-testing` GUI captures concurrently; prefer headless E2E (`tests/headless_capture_e2e.rs`, `examples/headless_capture.rs`) whenever possible with unique `target/` output dirs.
     - For rendering/shader/backend work, instruct workers to run headless cross-backend parity: **WebGPU vs Vulkan** on Windows/Linux, and **WebGPU vs Metal** on macOS.
     - Cross-cutting items touching multiple streams wait until all required streams are unreserved, then run in an exclusive lane holding the union of scopes.

---

## Step 4 — Monitor, Verify, and Refill (Rolling Drain)

1. Stream live progress from the event log without polling the markdown file manually:
   ```powershell
   python scripts\backlog.py watch --tail 20
   ```
   Or check snapshots anytime with `python scripts\backlog.py status --json` and `python scripts\backlog.py sprints --json`.
2. When a worker subagent reports completion:
   - Inspect its changed paths against its reserved `--scope` (`git status` / `git diff --stat`).
   - Run the lane's required verification commands (`cargo check`, `cargo test`, `python scripts\backlog.py check`).
   - Confirm its rows are marked `done` in `docs/backlog.md` and its reservation is released (`reservations`). If a worker stopped unexpectedly without releasing, reclaim or release via `release --force` / `release-reservation --force` after restoring any partial broken edits.
3. **Rolling refill**: immediately re-run `python scripts\backlog.py wave --sprint S1`! Closing `B-003` automatically unblocks `B-004`, so freed lane slots can pick up newly unblocked or queued items while unrelated lanes continue running.

---

## Step 5 — Sprint Closeout & Archiving

Once all sprint work (or all non-blocked work) is verified:

1. Run final verification gates across all accumulated changes:
   - `cargo check` and `cargo test`
   - Rendering/shader/backend changes: `cargo test --test headless_capture_e2e --features webgpu` and cross-backend parity (**WebGPU vs Vulkan** on Windows/Linux via `cargo run --example headless_capture --features webgpu -- parity --scene test.bin.gz --webgpu-adapter software`, or **WebGPU vs Metal** on macOS)
   - `python scripts\backlog_test.py` (if tooling changed)
   - `python scripts\backlog.py check --strict`
2. Sync and close/update sprint status when complete:
   ```powershell
   python scripts\backlog.py sprint --id S1 --status completed
   ```
   Or keep `active` and document any remaining blocked items in `--notes`.
3. Optionally archive older `done` rows when the active table grows large:
   ```powershell
   python scripts\backlog.py archive --keep-recent 15
   ```
   (Archived `done` rows continue to satisfy `depends on B-xxx` checks.)
