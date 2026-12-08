from __future__ import annotations

import argparse
import collections
from contextlib import contextmanager
import csv
import json
import os
import re
import statistics
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Sequence

if os.name == "nt":
    import msvcrt
else:
    import fcntl

from .models import Puzzle, load_puzzles, load_submission_raw, serialize_program
from .verifier import (
    SubmissionVerificationResult,
    verify_program,
    verify_submission_csv,
)

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
_WINDOWS_RESERVED_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)
_THREAD_LOCKS_GUARD = threading.Lock()
_THREAD_LOCKS: dict[Path, threading.Lock] = {}


def _get_thread_lock(root_dir: Path) -> threading.Lock:
    key = root_dir.resolve()
    with _THREAD_LOCKS_GUARD:
        lock = _THREAD_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _THREAD_LOCKS[key] = lock
        return lock


@dataclass(frozen=True)
class StoredSolution:
    id: str
    steps: int
    byte_size: int
    solver: str
    updated_at: str
    program: list[list[Any]]


@dataclass(frozen=True)
class UpdateResult:
    puzzle_id: str
    status: str  # "added" | "improved" | "unchanged" | "invalid"
    old_steps: int | None
    new_steps: int | None
    error: str | None = None


class SolutionStore:
    """Monotonically improving per-puzzle Best-Known Solution Store.

    A candidate program is stored ONLY if it passes the Exact Verifier AND
    either no valid solution exists yet for that puzzle or its instruction count
    is strictly smaller than the currently stored verified best solution.
    """

    def __init__(self, root_dir: str | Path = Path("best_solutions/scored")) -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self._resolved_root = self.root_dir.resolve()

    def _puzzle_path(self, puzzle_id: str) -> Path:
        if (
            not isinstance(puzzle_id, str)
            or not puzzle_id
            or puzzle_id in (".", "..")
            or ".." in puzzle_id
            or not _SAFE_ID_RE.fullmatch(puzzle_id)
        ):
            raise ValueError(f"Unsafe puzzle id: {puzzle_id!r}")
        stem_upper = puzzle_id.split(".", 1)[0].upper()
        if stem_upper in _WINDOWS_RESERVED_NAMES:
            raise ValueError(f"Reserved device puzzle id not allowed: {puzzle_id!r}")
        candidate = self.root_dir / f"{puzzle_id}.json"
        if candidate.resolve().parent != self._resolved_root:
            raise ValueError(f"Unsafe puzzle id escaping store root: {puzzle_id!r}")
        return candidate

    @contextmanager
    def _store_lock(self, timeout_sec: float = 30.0) -> Iterator[None]:
        """Serialize store mutations across both threads and processes."""
        tlock = _get_thread_lock(self._resolved_root)
        lock_path = self.root_dir / ".store.lock"
        with tlock:
            with lock_path.open("a+b") as f:
                f.seek(0, os.SEEK_END)
                if f.tell() == 0:
                    f.write(b"\0")
                    f.flush()
                if os.name == "nt":
                    deadline = time.monotonic() + timeout_sec
                    while True:
                        try:
                            f.seek(0)
                            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                            break
                        except OSError:
                            if time.monotonic() >= deadline:
                                raise TimeoutError(
                                    f"Timed out acquiring lock on {lock_path}"
                                )
                            time.sleep(0.005)
                    try:
                        yield
                    finally:
                        f.seek(0)
                        msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(f.fileno(), fcntl.LOCK_EX)
                    try:
                        yield
                    finally:
                        fcntl.flock(f.fileno(), fcntl.LOCK_UN)

    def get(self, puzzle_id: str) -> StoredSolution | None:
        path = self._puzzle_path(puzzle_id)
        if not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Corrupt stored solution for {puzzle_id}: expected JSON object")
        prog = data.get("program")
        if not isinstance(prog, list):
            raise ValueError(f"Corrupt stored solution for {puzzle_id}: 'program' must be a list")
        stored_id = data.get("id")
        if stored_id != puzzle_id:
            raise ValueError(
                f"Stored solution id mismatch in {path.name}: expected {puzzle_id!r}, got {stored_id!r}"
            )
        raw_steps = data.get("steps")
        raw_bytes = data.get("byte_size")
        if type(raw_steps) is not int or raw_steps < 0:
            raise ValueError(f"Corrupt stored solution for {puzzle_id}: invalid 'steps' {raw_steps!r}")
        if type(raw_bytes) is not int or raw_bytes < 0:
            raise ValueError(
                f"Corrupt stored solution for {puzzle_id}: invalid 'byte_size' {raw_bytes!r}"
            )
        return StoredSolution(
            id=stored_id,
            steps=raw_steps,
            byte_size=raw_bytes,
            solver=str(data["solver"]),
            updated_at=str(data["updated_at"]),
            program=prog,
        )

    def _atomic_write_json(self, path: Path, payload: dict[str, Any]) -> None:
        tmp_path = path.with_name(
            f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:12]}"
        )
        text = json.dumps(payload, separators=(",", ":"))
        try:
            with tmp_path.open("w", encoding="utf-8", newline="\n") as f:
                f.write(text)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, path)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

    def _get_existing_safe(self, puzzle_id: str) -> StoredSolution | None:
        try:
            return self.get(puzzle_id)
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
            return None

    def update(
        self,
        puzzle: Puzzle,
        program: str | Sequence[Sequence[Any]],
        solver: str,
    ) -> UpdateResult:
        target_path = self._puzzle_path(puzzle.id)
        res = verify_program(puzzle, program)
        if not res.valid:
            existing = self._get_existing_safe(puzzle.id)
            return UpdateResult(
                puzzle_id=puzzle.id,
                status="invalid",
                old_steps=existing.steps if existing else None,
                new_steps=None,
                error=res.error,
            )

        parsed_prog = (
            json.loads(program)
            if isinstance(program, str)
            else [[instr[0], instr[1], instr[2], instr[3]] for instr in program]
        )
        compact_bytes = len(serialize_program(parsed_prog).encode("utf-8"))
        payload = {
            "id": puzzle.id,
            "steps": res.steps,
            "byte_size": compact_bytes,
            "solver": solver,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "program": parsed_prog,
        }

        with self._store_lock():
            existing = self._get_existing_safe(puzzle.id)
            valid_old_steps: int | None = None
            if existing is not None:
                # Always re-verify the stored program so tampered metadata (inflated or
                # deflated `steps`) can never break strict monotonicity or block repairs.
                ex_check = verify_program(puzzle, existing.program)
                if ex_check.valid:
                    valid_old_steps = ex_check.steps
                    if res.steps >= ex_check.steps:
                        if (
                            existing.steps != ex_check.steps
                            or existing.byte_size != ex_check.byte_size
                        ):
                            repaired = {
                                "id": puzzle.id,
                                "steps": ex_check.steps,
                                "byte_size": ex_check.byte_size,
                                "solver": existing.solver,
                                "updated_at": existing.updated_at,
                                "program": existing.program,
                            }
                            self._atomic_write_json(target_path, repaired)
                        return UpdateResult(
                            puzzle_id=puzzle.id,
                            status="unchanged",
                            old_steps=ex_check.steps,
                            new_steps=res.steps,
                        )

            self._atomic_write_json(target_path, payload)
            return UpdateResult(
                puzzle_id=puzzle.id,
                status="improved" if valid_old_steps is not None else "added",
                old_steps=valid_old_steps,
                new_steps=res.steps,
            )

    def import_submission_csv(
        self,
        puzzles: Sequence[Puzzle],
        csv_path: str | Path,
        solver: str,
    ) -> dict[str, int]:
        puzzle_by_id = {p.id: p for p in puzzles}
        header, rows = load_submission_raw(csv_path)
        if header != ["id", "program"]:
            raise ValueError(f"Invalid submission header in {csv_path}: {header!r}")

        counts: dict[str, int] = {
            "added": 0,
            "improved": 0,
            "unchanged": 0,
            "invalid": 0,
            "unknown": 0,
            "saved_steps": 0,
        }
        for pid, raw_prog in rows:
            puzzle = puzzle_by_id.get(pid)
            if puzzle is None:
                counts["unknown"] += 1
                continue
            u = self.update(puzzle, raw_prog, solver)
            counts[u.status] += 1
            if u.status == "improved" and u.old_steps is not None and u.new_steps is not None:
                counts["saved_steps"] += u.old_steps - u.new_steps
        return counts

    def summary(self, puzzles: Sequence[Puzzle]) -> dict[str, Any]:
        solved = 0
        missing: list[str] = []
        total_steps = 0
        steps_list: list[int] = []
        by_solver: collections.Counter[str] = collections.Counter()
        max_bytes = 0

        for p in puzzles:
            sol = self.get(p.id)
            if sol is None:
                missing.append(p.id)
                continue
            solved += 1
            total_steps += sol.steps
            steps_list.append(sol.steps)
            by_solver[sol.solver] += 1
            if sol.byte_size > max_bytes:
                max_bytes = sol.byte_size

        steps_sorted = sorted(steps_list)
        return {
            "total_puzzles": len(puzzles),
            "solved": solved,
            "missing_count": len(missing),
            "missing_sample": missing[:10],
            "total_steps": total_steps,
            "min_steps": steps_sorted[0] if steps_sorted else None,
            "median_steps": statistics.median(steps_sorted) if steps_sorted else None,
            "max_steps": steps_sorted[-1] if steps_sorted else None,
            "max_byte_size": max_bytes,
            "by_solver": dict(by_solver),
        }

    def export_submission(
        self,
        puzzles: Sequence[Puzzle],
        output_csv: str | Path,
    ) -> SubmissionVerificationResult:
        if not puzzles:
            raise ValueError("Cannot export submission for an empty puzzle list")
        seen_ids: set[str] = set()
        dup_ids: list[str] = []
        for p in puzzles:
            if p.id in seen_ids:
                dup_ids.append(p.id)
            seen_ids.add(p.id)
        if dup_ids:
            raise ValueError(
                f"Cannot export submission: duplicate puzzle id(s) in puzzle list: {dup_ids[:5]}"
            )
        out_path = Path(output_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_name(
            f".{out_path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:12]}"
        )

        rows_to_write: list[tuple[str, str]] = []
        with self._store_lock():
            for p in puzzles:
                sol = self.get(p.id)
                if sol is None:
                    raise RuntimeError(f"Cannot export submission: missing solution for {p.id}")
                raw_json = serialize_program(sol.program)
                res = verify_program(p, raw_json)
                if not res.valid:
                    raise RuntimeError(
                        f"Stored solution for {p.id} failed re-verification: {res.error}"
                    )
                if res.steps != sol.steps:
                    raise RuntimeError(
                        f"Stored step count mismatch for {p.id}: recorded {sol.steps}, verified {res.steps}"
                    )
                rows_to_write.append((p.id, raw_json))

        try:
            with tmp_path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["id", "program"])
                writer.writerows(rows_to_write)
                f.flush()
                os.fsync(f.fileno())
            final_check = verify_submission_csv(puzzles, tmp_path, require_exact_order=True)
            if not final_check.valid:
                raise RuntimeError(
                    f"Exported CSV failed end-to-end verification: {final_check.errors[:5]}"
                )
            os.replace(tmp_path, out_path)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

        return final_check


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Manage Santa 2026 Best-Known Solution Store.")
    parser.add_argument("--store", type=Path, default=Path("best_solutions/scored"))
    parser.add_argument("--puzzles", type=Path, default=Path("data/puzzles.csv"))
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_imp = sub.add_parser("import", help="Import solutions from a submission CSV")
    p_imp.add_argument("--csv", type=Path, required=True)
    p_imp.add_argument("--solver", type=str, required=True)

    p_exp = sub.add_parser("export", help="Export verified submission CSV")
    p_exp.add_argument("--out", type=Path, required=True)

    sub.add_parser("summary", help="Show store summary")

    args = parser.parse_args(argv)
    puzzles = load_puzzles(args.puzzles)
    store = SolutionStore(args.store)

    if args.cmd == "import":
        counts = store.import_submission_csv(puzzles, args.csv, args.solver)
        print("Import result:", json.dumps(counts, indent=2))
    elif args.cmd == "export":
        res = store.export_submission(puzzles, args.out)
        print(
            f"Exported {args.out}: valid={res.valid}, puzzles={res.valid_count}/{res.puzzle_count}, "
            f"total_steps={res.total_steps:,}, max_steps={res.max_steps}, max_bytes={res.max_byte_size:,}"
        )
    elif args.cmd == "summary":
        print(json.dumps(store.summary(puzzles), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
