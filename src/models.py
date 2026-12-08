from __future__ import annotations

import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

# Ensure CSV reader does not crash before the verifier can inspect oversized fields.
csv.field_size_limit(min(sys.maxsize, 64 * 1024 * 1024))

Instruction = tuple[str, int, int, int]


@dataclass(frozen=True)
class Puzzle:
    id: str
    starting_values: tuple[int, ...]
    targets: tuple[int, ...]
    value_limit: int
    registers: int
    family: str | None = None
    design_tier: str | None = None
    lower_bound: int | None = None

    @property
    def remaining_targets(self) -> frozenset[int]:
        return frozenset(self.targets) - frozenset(self.starting_values)


def load_puzzles(csv_path: str | Path) -> list[Puzzle]:
    path = Path(csv_path)
    puzzles: list[Puzzle] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        required = {"id", "starting_values", "targets", "value_limit", "registers"}
        if reader.fieldnames is None or not required.issubset(set(reader.fieldnames)):
            raise ValueError(f"Missing required columns in {path}: found {reader.fieldnames}")
        for row in reader:
            starts = tuple(int(x) for x in json.loads(row["starting_values"]))
            targets = tuple(int(x) for x in json.loads(row["targets"]))
            lb_raw = row.get("lower_bound")
            puzzles.append(
                Puzzle(
                    id=row["id"],
                    starting_values=starts,
                    targets=targets,
                    value_limit=int(row["value_limit"]),
                    registers=int(row["registers"]),
                    family=row.get("family") or None,
                    design_tier=row.get("design_tier") or None,
                    lower_bound=int(lb_raw) if lb_raw not in (None, "") else None,
                )
            )
    return puzzles


def serialize_program(program: Sequence[Sequence[object]]) -> str:
    """Serialize a program to compact official JSON format without spaces."""
    rows: list[list[object]] = []
    for idx, instr in enumerate(program):
        if len(instr) != 4:
            raise ValueError(
                f"Instruction at index {idx} must have exactly 4 elements, got {len(instr)}"
            )
        rows.append([instr[0], instr[1], instr[2], instr[3]])
    return json.dumps(rows, separators=(",", ":"))


def load_submission_raw(csv_path: str | Path) -> tuple[list[str], list[tuple[str, str]]]:
    """Load submission CSV returning (header, [(id, raw_program_json), ...])."""
    path = Path(csv_path)
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise ValueError(f"Empty submission CSV: {path}") from exc
        rows: list[tuple[str, str]] = []
        for line_no, row in enumerate(reader, start=2):
            if len(row) != 2:
                raise ValueError(
                    f"Malformed CSV row at line {line_no} in {path}: expected 2 columns, got {len(row)}"
                )
            rows.append((row[0], row[1]))
    return header, rows
