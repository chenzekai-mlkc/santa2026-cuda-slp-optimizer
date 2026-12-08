from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from .models import Puzzle, load_puzzles, load_submission_raw, serialize_program

ALLOWED_OPS = frozenset({"+", "-", "*", "/"})
MAX_INSTRUCTIONS = 4096
MAX_PROGRAM_BYTES = 128 * 1024  # 131,072 bytes (128 KiB)


@dataclass(frozen=True)
class VerificationResult:
    valid: bool
    steps: int
    byte_size: int
    error: str | None = None
    missing_targets: tuple[int, ...] = ()
    peak_value: int = 0
    regs_used: int = 0


@dataclass(frozen=True)
class SubmissionVerificationResult:
    valid: bool
    total_steps: int
    puzzle_count: int
    valid_count: int
    max_steps: int
    max_byte_size: int
    per_puzzle_steps: dict[str, int]
    errors: tuple[str, ...]


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant not allowed: {token!r}")


def _is_strict_int(value: Any) -> bool:
    return type(value) is int


def verify_program(
    puzzle: Puzzle,
    program: str | Sequence[Sequence[Any]],
    *,
    max_instructions: int = MAX_INSTRUCTIONS,
    max_program_bytes: int = MAX_PROGRAM_BYTES,
) -> VerificationResult:
    """Strictly verify a single puzzle solution against all Santa 2026 rules.

    Accepts either a raw JSON string (as stored in submission CSVs) or an
    in-memory sequence of 4-element instructions ``[op, i, j, d]``.
    """
    # Validate puzzle definition sanity
    if not _is_strict_int(puzzle.registers) or puzzle.registers <= 0:
        return VerificationResult(False, 0, 0, f"Invalid register count: {puzzle.registers!r}")
    if not _is_strict_int(puzzle.value_limit) or puzzle.value_limit < 1:
        return VerificationResult(False, 0, 0, f"Invalid value_limit: {puzzle.value_limit!r}")
    if len(puzzle.starting_values) > puzzle.registers:
        return VerificationResult(
            False,
            0,
            0,
            f"Starting values ({len(puzzle.starting_values)}) exceed registers ({puzzle.registers})",
        )
    for idx, val in enumerate(puzzle.starting_values):
        if not _is_strict_int(val) or val < 1 or val > puzzle.value_limit:
            return VerificationResult(
                False, 0, 0, f"Invalid starting value at index {idx}: {val!r}"
            )
    for idx, val in enumerate(puzzle.targets):
        if not _is_strict_int(val) or val < 1 or val > puzzle.value_limit:
            return VerificationResult(
                False, 0, 0, f"Invalid target value at index {idx}: {val!r}"
            )

    from_json = isinstance(program, str)
    if from_json:
        try:
            raw_bytes = len(program.encode("utf-8"))
        except UnicodeEncodeError as exc:
            return VerificationResult(False, 0, 0, f"Invalid UTF-8 string: {exc}")
        if raw_bytes > max_program_bytes:
            return VerificationResult(
                False,
                0,
                raw_bytes,
                f"Program byte size {raw_bytes} exceeds limit {max_program_bytes}",
            )
        try:
            parsed = json.loads(program, parse_constant=_reject_json_constant)
        except (json.JSONDecodeError, ValueError) as exc:
            return VerificationResult(False, 0, raw_bytes, f"Invalid JSON: {exc}")
        if not isinstance(parsed, list):
            return VerificationResult(
                False, 0, raw_bytes, f"Program JSON root must be a list, got {type(parsed).__name__}"
            )
        instrs = parsed
        byte_size = raw_bytes
    else:
        if not isinstance(program, (list, tuple)):
            return VerificationResult(
                False, 0, 0, f"Program must be a list or tuple, got {type(program).__name__}"
            )
        instrs = program
        byte_size = 0  # Computed after structural validation

    num_steps = len(instrs)
    if num_steps > max_instructions:
        return VerificationResult(
            False,
            num_steps,
            byte_size,
            f"Instruction count {num_steps} exceeds limit {max_instructions}",
        )

    num_regs = puzzle.registers
    vlim = puzzle.value_limit

    # Initialize registers and track targets (starting_values already count as satisfied)
    regs: list[int | None] = [None] * num_regs
    used_reg_indices: set[int] = set()
    peak_val = 0
    for idx, val in enumerate(puzzle.starting_values):
        regs[idx] = val
        used_reg_indices.add(idx)
        if val > peak_val:
            peak_val = val

    remaining = set(puzzle.targets)
    remaining.difference_update(puzzle.starting_values)

    for step_idx, instr in enumerate(instrs):
        if from_json:
            if not isinstance(instr, list) or len(instr) != 4:
                return VerificationResult(
                    False,
                    num_steps,
                    byte_size,
                    f"Step {step_idx}: instruction must be a 4-element list, got {instr!r}",
                )
        else:
            if not isinstance(instr, (list, tuple)) or len(instr) != 4:
                return VerificationResult(
                    False,
                    num_steps,
                    byte_size,
                    f"Step {step_idx}: instruction must be a 4-element list/tuple, got {instr!r}",
                )

        op, i, j, d = instr[0], instr[1], instr[2], instr[3]
        if type(op) is not str or op not in ALLOWED_OPS:
            return VerificationResult(
                False, num_steps, byte_size, f"Step {step_idx}: invalid op {op!r}"
            )
        if not (_is_strict_int(i) and _is_strict_int(j) and _is_strict_int(d)):
            return VerificationResult(
                False,
                num_steps,
                byte_size,
                f"Step {step_idx}: register indices must be strict ints, got ({i!r}, {j!r}, {d!r})",
            )
        if not (0 <= i < num_regs and 0 <= j < num_regs and 0 <= d < num_regs):
            return VerificationResult(
                False,
                num_steps,
                byte_size,
                f"Step {step_idx}: register index out of bounds [0, {num_regs - 1}]: ({i}, {j}, {d})",
            )

        a = regs[i]
        b = regs[j]
        if a is None:
            return VerificationResult(
                False, num_steps, byte_size, f"Step {step_idx}: read uninitialized register {i}"
            )
        if b is None:
            return VerificationResult(
                False, num_steps, byte_size, f"Step {step_idx}: read uninitialized register {j}"
            )

        if op == "+":
            res = a + b
        elif op == "-":
            res = a - b
        elif op == "*":
            res = a * b
        else:  # "/"
            if b == 0:
                return VerificationResult(
                    False, num_steps, byte_size, f"Step {step_idx}: division by zero"
                )
            if a % b != 0:
                return VerificationResult(
                    False,
                    num_steps,
                    byte_size,
                    f"Step {step_idx}: non-exact division {a} / {b} (remainder {a % b})",
                )
            res = a // b

        if res < 1:
            return VerificationResult(
                False,
                num_steps,
                byte_size,
                f"Step {step_idx}: result {res} <= 0 from {a} {op} {b}",
            )
        if res > vlim:
            return VerificationResult(
                False,
                num_steps,
                byte_size,
                f"Step {step_idx}: result {res} exceeds value_limit {vlim} from {a} {op} {b}",
            )

        regs[d] = res
        used_reg_indices.add(d)
        if res > peak_val:
            peak_val = res
        if remaining:
            remaining.discard(res)

    if not from_json:
        byte_size = len(serialize_program(instrs).encode("utf-8"))
        if byte_size > max_program_bytes:
            return VerificationResult(
                False,
                num_steps,
                byte_size,
                f"Serialized program byte size {byte_size} exceeds limit {max_program_bytes}",
            )

    if remaining:
        missing_sorted = tuple(sorted(remaining))
        sample = missing_sorted[:5]
        return VerificationResult(
            False,
            num_steps,
            byte_size,
            f"Missing {len(missing_sorted)} target(s), e.g. {sample}",
            missing_targets=missing_sorted,
            peak_value=peak_val,
            regs_used=len(used_reg_indices),
        )

    return VerificationResult(
        valid=True,
        steps=num_steps,
        byte_size=byte_size,
        error=None,
        missing_targets=(),
        peak_value=peak_val,
        regs_used=len(used_reg_indices),
    )


def verify_submission_csv(
    puzzles: Sequence[Puzzle] | str | Path,
    submission_csv: str | Path,
    *,
    require_exact_order: bool = True,
) -> SubmissionVerificationResult:
    """Strictly verify an entire submission CSV against the puzzle list."""
    puzzle_list = load_puzzles(puzzles) if isinstance(puzzles, (str, Path)) else list(puzzles)
    puzzle_by_id: dict[str, Puzzle] = {}
    dup_puzzle_ids: list[str] = []
    for p in puzzle_list:
        if p.id in puzzle_by_id:
            dup_puzzle_ids.append(p.id)
        puzzle_by_id[p.id] = p
    if dup_puzzle_ids:
        return SubmissionVerificationResult(
            valid=False,
            total_steps=0,
            puzzle_count=len(puzzle_list),
            valid_count=0,
            max_steps=0,
            max_byte_size=0,
            per_puzzle_steps={},
            errors=(f"Duplicate puzzle id(s) in reference puzzle list: {dup_puzzle_ids[:5]}",),
        )
    expected_ids = [p.id for p in puzzle_list]

    errors: list[str] = []
    try:
        header, rows = load_submission_raw(submission_csv)
    except Exception as exc:
        return SubmissionVerificationResult(
            valid=False,
            total_steps=0,
            puzzle_count=len(puzzle_list),
            valid_count=0,
            max_steps=0,
            max_byte_size=0,
            per_puzzle_steps={},
            errors=(f"Failed to read CSV: {exc}",),
        )

    if header != ["id", "program"]:
        errors.append(f"Invalid header: expected ['id', 'program'], got {header!r}")

    seen_ids: set[str] = set()
    row_ids: list[str] = []
    per_puzzle_steps: dict[str, int] = {}
    valid_count = 0
    total_steps = 0
    max_steps = 0
    max_byte_size = 0

    for row_idx, (pid, raw_program) in enumerate(rows):
        row_ids.append(pid)
        if pid in seen_ids:
            errors.append(f"Duplicate puzzle id {pid!r} at row {row_idx + 2}")
            continue
        seen_ids.add(pid)
        puzzle = puzzle_by_id.get(pid)
        if puzzle is None:
            errors.append(f"Unknown puzzle id {pid!r} at row {row_idx + 2}")
            continue

        res = verify_program(puzzle, raw_program)
        if res.byte_size > max_byte_size:
            max_byte_size = res.byte_size
        if res.steps > max_steps:
            max_steps = res.steps

        if not res.valid:
            errors.append(f"{pid}: {res.error}")
        else:
            valid_count += 1
            total_steps += res.steps
            per_puzzle_steps[pid] = res.steps

    missing_ids = [pid for pid in expected_ids if pid not in seen_ids]
    if missing_ids:
        errors.append(f"Missing {len(missing_ids)} puzzle id(s), e.g. {missing_ids[:5]}")

    if require_exact_order and not missing_ids and len(row_ids) == len(expected_ids):
        if row_ids != expected_ids:
            errors.append("Row ID order does not match puzzles.csv order")

    is_valid = (len(errors) == 0) and (valid_count == len(puzzle_list))
    return SubmissionVerificationResult(
        valid=is_valid,
        total_steps=total_steps,
        puzzle_count=len(puzzle_list),
        valid_count=valid_count,
        max_steps=max_steps,
        max_byte_size=max_byte_size,
        per_puzzle_steps=per_puzzle_steps,
        errors=tuple(errors),
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify a Santa 2026 submission CSV.")
    parser.add_argument(
        "--puzzles",
        type=Path,
        default=Path("data/puzzles.csv"),
        help="Path to puzzles.csv",
    )
    parser.add_argument(
        "--submission",
        type=Path,
        default=Path("data/sample_submission.csv"),
        help="Path to submission CSV to verify",
    )
    args = parser.parse_args(argv)

    result = verify_submission_csv(args.puzzles, args.submission)
    print(f"Submission: {args.submission}")
    print(f"Valid: {result.valid}")
    print(f"Puzzles valid: {result.valid_count}/{result.puzzle_count}")
    print(f"Total instructions (score): {result.total_steps:,}")
    print(f"Max instructions in a puzzle: {result.max_steps}")
    print(f"Max program byte size: {result.max_byte_size:,} / {MAX_PROGRAM_BYTES:,}")
    if result.errors:
        print(f"Errors ({len(result.errors)}):")
        for err in result.errors[:20]:
            print(f"  - {err}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
