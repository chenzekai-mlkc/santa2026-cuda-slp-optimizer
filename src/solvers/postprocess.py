from __future__ import annotations

from typing import Sequence

from ..models import Instruction, Puzzle
from ..verifier import verify_program


def eliminate_dead_code(
    puzzle: Puzzle,
    program: Sequence[Instruction],
) -> list[Instruction]:
    """Remove provably dead instructions via exact backward liveness analysis.

    An instruction at index ``k`` writing to ``d`` is dead if:
      1. ``d`` is NOT read by any later live instruction before being overwritten, AND
      2. Removing it does not lose the last remaining producer of any required target.

    Iterates until a fixed point and verifies the result with ``verify_program``;
    if anything unexpected occurs, returns the original program unchanged.
    """
    cur = list(program)
    if not cur:
        return cur

    remaining_targets = puzzle.remaining_targets
    num_regs = puzzle.registers

    while True:
        # Forward simulate once to record the exact value produced at each step.
        regs: list[int | None] = [None] * num_regs
        for idx, val in enumerate(puzzle.starting_values):
            regs[idx] = val

        produced_val: list[int] = []
        for op, i, j, d in cur:
            a = regs[i]
            b = regs[j]
            if a is None or b is None:
                return list(program)
            if op == "+":
                res = a + b
            elif op == "-":
                res = a - b
            elif op == "*":
                res = a * b
            else:
                res = a // b
            regs[d] = res
            produced_val.append(res)

        # Backward liveness pass: keep an instruction if it writes a live register
        # OR is the chosen producer for an uncovered remaining target.
        needed_targets = set(remaining_targets)
        live_regs: set[int] = set()
        keep = [False] * len(cur)

        # First pass: mark instructions needed for data dependencies and targets.
        # To maximize pruning when a target is produced multiple times, we prefer
        # keeping an instruction that is ALREADY live for data dependencies; if a
        # target is never produced by a live instruction, keep its earliest producer
        # (which typically has fewer dependencies) and propagate liveness from it.
        # Do a clean two-stage backward sweep:
        # Stage 1: track live_regs backwards; when encountering a needed target on a
        # non-live step, check if an earlier step also produces that target.
        earliest_prod: dict[int, int] = {}
        for k, val in enumerate(produced_val):
            if val in needed_targets and val not in earliest_prod:
                earliest_prod[val] = k

        for k in range(len(cur) - 1, -1, -1):
            _, i, j, d = cur[k]
            val = produced_val[k]
            is_live_write = d in live_regs
            is_mandatory_target = (val in needed_targets) and (earliest_prod.get(val) == k)

            if is_live_write or is_mandatory_target:
                keep[k] = True
                if val in needed_targets:
                    needed_targets.discard(val)
                # Read-before-write: d is killed, then i and j become live.
                live_regs.discard(d)
                live_regs.add(i)
                live_regs.add(j)

        if all(keep):
            break

        nxt = [instr for instr, flag in zip(cur, keep) if flag]
        if len(nxt) == len(cur):
            break
        cur = nxt

    if len(cur) < len(program):
        check = verify_program(puzzle, cur)
        if check.valid:
            return cur
        return list(program)
    return list(program)
