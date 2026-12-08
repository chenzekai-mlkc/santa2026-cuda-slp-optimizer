from __future__ import annotations

import argparse
import collections
from concurrent.futures import ProcessPoolExecutor
import heapq
import math
import os
import time
from pathlib import Path
from typing import Sequence

from ..models import Instruction, Puzzle, load_puzzles
from ..store import SolutionStore
from ..verifier import verify_program


class RegisterMachine:
    """Safe instruction emitter that tracks live register values and invariants."""

    def __init__(self, puzzle: Puzzle) -> None:
        self.puzzle = puzzle
        self.num_regs = puzzle.registers
        self.vlim = puzzle.value_limit
        self.regs: list[int | None] = [None] * self.num_regs
        self.val_to_reg: dict[int, int] = {}
        self.produced: set[int] = set(puzzle.starting_values)
        for idx, val in enumerate(puzzle.starting_values):
            self.regs[idx] = val
            self.val_to_reg[val] = idx
        self.program: list[Instruction] = []

    def find_reg_excluding(self, val: int, excluded: set[int]) -> int | None:
        """Return a live register holding val that is not in excluded, or None."""
        r = self.val_to_reg.get(val)
        if r is not None and r not in excluded:
            return r
        for r_idx, r_val in enumerate(self.regs):
            if r_val == val and r_idx not in excluded:
                return r_idx
        return None

    def live_values_excluding(self, excluded: set[int]) -> dict[int, int]:
        """Return {val: reg} for all live registers outside excluded."""
        live: dict[int, int] = {}
        for r_idx, r_val in enumerate(self.regs):
            if r_val is not None and r_idx not in excluded:
                live[r_val] = r_idx
        return live

    def emit(self, op: str, i: int, j: int, d: int) -> int:
        a = self.regs[i]
        b = self.regs[j]
        if a is None or b is None:
            raise RuntimeError(f"Attempted to read uninitialized register ({i}, {j})")
        if op == "+":
            res = a + b
        elif op == "-":
            res = a - b
        elif op == "*":
            res = a * b
        elif op == "/":
            if b == 0 or a % b != 0:
                raise RuntimeError(f"Non-exact division {a} / {b}")
            res = a // b
        else:
            raise ValueError(f"Invalid op {op!r}")
        if not (1 <= res <= self.vlim):
            raise RuntimeError(f"Result {res} out of bounds [1, {self.vlim}]")

        old = self.regs[d]
        self.regs[d] = res
        if old is not None and self.val_to_reg.get(old) == d:
            # Re-bind old value if another register still holds it
            del self.val_to_reg[old]
            for r_idx, r_val in enumerate(self.regs):
                if r_val == old:
                    self.val_to_reg[old] = r_idx
                    break
        self.val_to_reg[res] = d
        self.produced.add(res)
        self.program.append((op, i, j, d))
        return res


# ---------------------------------------------------------------------------
# Strategy A: Exact A* BFS for tiny puzzles (value_limit <= 64, <= 6 targets)
# ---------------------------------------------------------------------------

def solve_tiny_astar(
    puzzle: Puzzle,
    max_expansions: int = 50_000,
    max_depth: int = 10,
) -> list[Instruction] | None:
    remaining0 = puzzle.remaining_targets
    if not remaining0:
        return []
    if puzzle.value_limit > 64 or len(remaining0) > 6:
        return None

    vlim = puzzle.value_limit
    init_vals = tuple(sorted(set(puzzle.starting_values)))
    init_state = frozenset(init_vals)

    # Priority queue entries: (f, g, counter, state_frozenset)
    h0 = len(remaining0)
    counter = 0
    pq: list[tuple[int, int, int, frozenset[int]]] = [(h0, 0, counter, init_state)]
    best_g: dict[frozenset[int], int] = {init_state: 0}
    parent: dict[frozenset[int], tuple[frozenset[int], str, int, int, int]] = {}

    expansions = 0
    goal_state: frozenset[int] | None = None

    while pq and expansions < max_expansions:
        _, g, _, state = heapq.heappop(pq)
        if g != best_g.get(state, 10**9):
            continue
        if remaining0.issubset(state):
            goal_state = state
            break
        if g >= max_depth:
            continue
        # Cannot allocate more registers than puzzle.registers without spilling
        if len(puzzle.starting_values) + g >= puzzle.registers:
            continue

        expansions += 1
        vals = sorted(state)
        n = len(vals)
        seen_new: set[int] = set()

        for idx_a in range(n):
            a = vals[idx_a]
            for idx_b in range(idx_a, n):
                b = vals[idx_b]
                # Commutative ops: +, *
                for op, res in (("+", a + b), ("*", a * b)):
                    if 1 <= res <= vlim and res not in state and res not in seen_new:
                        seen_new.add(res)
                        ns = state | {res}
                        ng = g + 1
                        if ng < best_g.get(ns, 10**9):
                            best_g[ns] = ng
                            parent[ns] = (state, op, a, b, res)
                            nh = len(remaining0 - ns)
                            counter += 1
                            heapq.heappush(pq, (ng + nh, ng, counter, ns))
                # Non-commutative ops: b - a (since b >= a), b / a, a / b
                if b > a:
                    diff = b - a
                    if diff not in state and diff not in seen_new:
                        seen_new.add(diff)
                        ns = state | {diff}
                        ng = g + 1
                        if ng < best_g.get(ns, 10**9):
                            best_g[ns] = ng
                            parent[ns] = (state, "-", b, a, diff)
                            nh = len(remaining0 - ns)
                            counter += 1
                            heapq.heappush(pq, (ng + nh, ng, counter, ns))
                if b % a == 0:
                    q = b // a
                    if 1 <= q <= vlim and q not in state and q not in seen_new:
                        seen_new.add(q)
                        ns = state | {q}
                        ng = g + 1
                        if ng < best_g.get(ns, 10**9):
                            best_g[ns] = ng
                            parent[ns] = (state, "/", b, a, q)
                            nh = len(remaining0 - ns)
                            counter += 1
                            heapq.heappush(pq, (ng + nh, ng, counter, ns))

    if goal_state is None:
        return None

    # Reconstruct instruction list cleanly
    chain: list[tuple[str, int, int, int]] = []
    cur = goal_state
    while cur in parent:
        prev, op, va, vb, res = parent[cur]
        chain.append((op, va, vb, res))
        cur = prev
    chain.reverse()

    vm = RegisterMachine(puzzle)
    next_reg = len(puzzle.starting_values)
    for op, va, vb, res in chain:
        vm.emit(op, vm.val_to_reg[va], vm.val_to_reg[vb], next_reg)
        next_reg += 1
    return vm.program


# ---------------------------------------------------------------------------
# Generalized Variable-Window Signed-Odd-Digit (w-NAF) Decomposition
# ---------------------------------------------------------------------------

def decompose_var_wnaf(
    n: int,
    max_odd: int,
    max_shift_k: int,
    table_vals: set[int] | dict[int, int],
    vlim: int,
) -> tuple[int, list[tuple[int, int, int]]]:
    """Decompose positive integer n into (seed, [(shift_k, sign, odd_d), ...]).

    Going forward from acc = seed (where seed in table_vals):
      for shift_k, sign, odd_d in steps:
          acc = acc * (1 << shift_k)
          if sign == +1: acc += odd_d
          elif sign == -1: acc -= odd_d

    Every intermediate value is guaranteed in [1, vlim].
    """
    if n < 1:
        raise ValueError(f"n must be positive, got {n}")
    if max_odd < 1:
        raise ValueError(f"max_odd must be >= 1, got {max_odd}")
    if n in table_vals:
        return n, []
    if 1 not in table_vals:
        raise ValueError("table_vals must contain 1 to guarantee termination")

    rev_steps: list[tuple[int, int, int]] = []
    cur = n

    if (cur & 1) == 0:
        tz = (cur & -cur).bit_length() - 1
        cur >>= tz
        rev_steps.append((tz, 0, 0))

    max_k = max(2, max_shift_k)
    while cur not in table_vals:
        if cur <= 1:
            raise RuntimeError(f"decompose_var_wnaf reached cur={cur} not in table_vals")
        # Try largest single-op shift k first so each round clears maximum bits
        chosen = None
        for k in range(min(max_k, cur.bit_length() + 1), 1, -1):
            mod = 1 << k
            rem = cur & (mod - 1)
            if rem <= max_odd and rem < cur:
                prev_even = cur - rem
                chosen = (prev_even, 1, rem)
                break
            d_neg = mod - rem
            if d_neg <= max_odd and cur + d_neg <= vlim:
                prev_even = cur + d_neg
                chosen = (prev_even, -1, d_neg)
                break

        if chosen is None:
            # Guaranteed safe fallback: cur is odd and >= 3, so cur - 1 is even and >= 2
            prev_even = cur - 1
            chosen = (prev_even, 1, 1)

        prev_even, sign, d = chosen
        tz = (prev_even & -prev_even).bit_length() - 1
        next_cur = prev_even >> tz
        if next_cur >= cur:
            raise RuntimeError(f"Non-decreasing w-NAF transition: {cur} -> {next_cur}")
        cur = next_cur
        rev_steps.append((tz, sign, d))

    rev_steps.reverse()
    return cur, rev_steps


def _shift_op_count(shift_k: int, max_shift_k: int) -> int:
    if shift_k <= 0:
        return 0
    return (shift_k + max_shift_k - 1) // max_shift_k


def wnaf_step_cost(
    steps: Sequence[tuple[int, int, int]],
    max_shift_k: int,
) -> int:
    cost = 0
    for shift_k, sign, _ in steps:
        cost += _shift_op_count(shift_k, max_shift_k)
        if sign != 0:
            cost += 1
    return cost


def emit_wnaf(
    vm: RegisterMachine,
    seed: int,
    steps: Sequence[tuple[int, int, int]],
    pow2_regs: dict[int, int],
    max_shift_k: int,
    dest_reg: int,
    *,
    scratch_regs: set[int] | None = None,
) -> int:
    """Emit w-NAF instructions writing final result to dest_reg (without touching base regs)."""
    excl = scratch_regs or set()
    seed_reg = vm.find_reg_excluding(seed, excl)
    if seed_reg is None:
        seed_reg = vm.val_to_reg[seed]
    if not steps:
        return seed_reg

    src_reg = seed_reg
    for shift_k, sign, odd_d in steps:
        rem_k = shift_k
        while rem_k > 0:
            chunk = min(rem_k, max_shift_k)
            vm.emit("*", src_reg, pow2_regs[chunk], dest_reg)
            src_reg = dest_reg
            rem_k -= chunk
        if sign == 1:
            r_odd = vm.find_reg_excluding(odd_d, excl)
            if r_odd is None:
                r_odd = vm.val_to_reg[odd_d]
            vm.emit("+", src_reg, r_odd, dest_reg)
            src_reg = dest_reg
        elif sign == -1:
            r_odd = vm.find_reg_excluding(odd_d, excl)
            if r_odd is None:
                r_odd = vm.val_to_reg[odd_d]
            vm.emit("-", src_reg, r_odd, dest_reg)
            src_reg = dest_reg
    return dest_reg


def _build_base_constants(
    vm: RegisterMachine,
    needed_odds: set[int],
    max_pow2_k: int,
    scratch_regs: set[int],
    pinned_regs: set[int] | None = None,
) -> tuple[dict[int, int], set[int]]:
    """Build {1}, {2^1..2^max_pow2_k}, and needed odd constants into non-scratch registers.

    ``scratch_regs`` are never allocated AND never reused as base registers
    (because callers will overwrite them during target synthesis).
    ``pinned_regs`` are never overwritten, but values already in them MAY be
    reused as base constants.

    Returns (pow2_regs: k -> reg, base_regs: set of allocated/used non-scratch base registers).
    """
    vlim = vm.vlim
    pinned = set(pinned_regs) if pinned_regs else set()
    forbidden_alloc = scratch_regs | pinned
    base_regs: set[int] = set()

    def alloc_reg() -> int:
        for r in range(vm.num_regs):
            if r not in forbidden_alloc and r not in base_regs and vm.regs[r] is None:
                return r
        # If no empty reg left, overwrite a non-forbidden, non-base register
        for r in range(vm.num_regs):
            if r not in forbidden_alloc and r not in base_regs:
                return r
        raise RuntimeError("No register available for base constant")

    def live_all_map() -> dict[int, int]:
        """Live value -> register map (always fresh; prefers non-scratch registers)."""
        res: dict[int, int] = {}
        for r_idx, r_val in enumerate(vm.regs):
            if r_val is not None:
                if r_val not in res or r_idx not in scratch_regs:
                    res[r_val] = r_idx
        return res

    # 1. Ensure 1 is present in a non-scratch register
    r1 = vm.find_reg_excluding(1, scratch_regs)
    if r1 is None:
        init_r = next((idx for idx, val in enumerate(vm.regs) if val is not None), None)
        if init_r is None:
            raise RuntimeError("Cannot construct 1 with no initialized starting registers")
        r1 = alloc_reg()
        vm.emit("/", init_r, init_r, r1)
    base_regs.add(r1)

    # 2. Build powers of 2 up to max_pow2_k (clipped to vlim) in non-scratch registers
    pow2_regs: dict[int, int] = {}
    prev_reg = r1
    for k in range(1, max_pow2_k + 1):
        val = 1 << k
        if val > vlim:
            break
        rk = vm.find_reg_excluding(val, scratch_regs)
        if rk is None:
            rk = alloc_reg()
            vm.emit("+", prev_reg, prev_reg, rk)
        base_regs.add(rk)
        pow2_regs[k] = rk
        prev_reg = rk

    # 3. Build needed odd constants greedily into non-scratch registers
    to_build = sorted(d for d in needed_odds if 3 <= d <= vlim)

    # First mark any already-present non-scratch needed odds as base_regs so they aren't clobbered
    pending: set[int] = set()
    for d in to_build:
        rd_existing = vm.find_reg_excluding(d, scratch_regs)
        if rd_existing is not None:
            base_regs.add(rd_existing)
        else:
            pending.add(d)

    # Iterative pass: always query live registers so overwritten starting values are never stale
    while pending:
        progress = False
        for d in sorted(pending):
            rd_existing = vm.find_reg_excluding(d, scratch_regs)
            if rd_existing is not None:
                base_regs.add(rd_existing)
                pending.remove(d)
                progress = True
                continue

            live_map = live_all_map()
            found_op: tuple[str, int, int] | None = None
            if d in live_map:
                # Present only in a scratch register: copy into a non-scratch register in 1 op (* 1)
                found_op = ("*", live_map[d], r1)
            else:
                for x in sorted(live_map):
                    if d - x in live_map:
                        found_op = ("+", live_map[x], live_map[d - x])
                        break
                    if x > d and (x - d) in live_map:
                        found_op = ("-", live_map[x], live_map[x - d])
                        break
                    if x > 1 and d % x == 0 and (d // x) in live_map:
                        found_op = ("*", live_map[x], live_map[d // x])
                        break
                    if x > d and x % d == 0 and (x // d) in live_map:
                        found_op = ("/", live_map[x], live_map[x // d])
                        break

            if found_op is not None:
                op, rx, ry = found_op
                rd = alloc_reg()
                vm.emit(op, rx, ry, rd)
                base_regs.add(rd)
                pending.remove(d)
                progress = True

        if not progress:
            # Build smallest missing odd bridge using live non-scratch values (1 and 2 are guaranteed)
            next_d = min(pending)
            live_non_scratch = vm.live_values_excluding(scratch_regs)
            r2 = pow2_regs.get(1)
            cur = next_d
            while cur > 1 and (cur - 2) not in live_non_scratch:
                cur -= 2
            if cur not in live_non_scratch and (cur - 2) in live_non_scratch and r2 is not None:
                rd = alloc_reg()
                vm.emit("+", live_non_scratch[cur - 2], r2, rd)
                base_regs.add(rd)
            else:
                raise RuntimeError(f"Cannot bridge odd constant {next_d}")

    return pow2_regs, base_regs


# ---------------------------------------------------------------------------
# Strategy B: Pure Variable-Window w-NAF with Lazy Constant Construction
# ---------------------------------------------------------------------------

def solve_pure_wnaf(
    puzzle: Puzzle,
    max_odd: int,
    max_pow2_k: int,
    use_sorted_delta: bool = False,
) -> list[Instruction] | None:
    if not puzzle.remaining_targets:
        return []
    if not puzzle.starting_values:
        return None
    vlim = puzzle.value_limit
    eff_pow2_k = 0
    for k in range(1, max_pow2_k + 1):
        if (1 << k) <= vlim:
            eff_pow2_k = k
        else:
            break
    if eff_pow2_k == 0:
        return None
    eff_max_odd = min(max_odd, vlim if (vlim & 1) else vlim - 1)
    if eff_max_odd < 1:
        eff_max_odd = 1

    # Check register budget: odds (<= (eff_max_odd+1)//2) + pow2 (eff_pow2_k) + scratch (1 or 2)
    scratch_needed = 2 if use_sorted_delta else 1
    if (eff_max_odd + 1) // 2 + eff_pow2_k + scratch_needed > puzzle.registers:
        return None

    # Theoretical base table for dry-run to discover actually used odd constants & shifts
    base_odds = set(range(1, eff_max_odd + 1, 2))
    base_pow2 = {1 << k for k in range(1, eff_pow2_k + 1)}
    dry_table = base_odds | base_pow2

    targets = sorted(puzzle.remaining_targets)
    used_odds: set[int] = set()
    max_used_k = 1
    plans: list[tuple[str, int, int, list[tuple[int, int, int]]]] = []

    prev_t: int | None = None
    for t in targets:
        seed_direct, steps_direct = decompose_var_wnaf(
            t, eff_max_odd, eff_pow2_k, dry_table, vlim
        )
        cost_direct = wnaf_step_cost(steps_direct, eff_pow2_k)

        chosen_mode = "direct"
        chosen_seed = seed_direct
        chosen_steps = steps_direct

        if use_sorted_delta and prev_t is not None and t > prev_t:
            delta = t - prev_t
            seed_d, steps_d = decompose_var_wnaf(
                delta, eff_max_odd, eff_pow2_k, dry_table, vlim
            )
            cost_d = wnaf_step_cost(steps_d, eff_pow2_k) + 1
            if cost_d < cost_direct:
                chosen_mode = "delta"
                chosen_seed = seed_d
                chosen_steps = steps_d

        if chosen_seed in base_odds:
            used_odds.add(chosen_seed)
        elif chosen_seed in base_pow2:
            max_used_k = max(max_used_k, chosen_seed.bit_length() - 1)

        for shift_k, sign, odd_d in chosen_steps:
            if shift_k > 0:
                max_used_k = max(max_used_k, min(shift_k, eff_pow2_k))
            if sign != 0 and odd_d in base_odds:
                used_odds.add(odd_d)

        plans.append((chosen_mode, t, chosen_seed, chosen_steps))
        prev_t = t

    vm = RegisterMachine(puzzle)
    scratch_regs = {puzzle.registers - 1}
    prev_reg = puzzle.registers - 2
    if use_sorted_delta:
        scratch_regs.add(prev_reg)
    acc_reg = puzzle.registers - 1

    try:
        pow2_regs, _ = _build_base_constants(
            vm, used_odds, max_used_k, scratch_regs
        )
    except RuntimeError:
        return None

    eff_k_built = max(pow2_regs.keys()) if pow2_regs else 0
    if eff_k_built == 0:
        return None

    # Emit targets
    prev_val_reg: int | None = None
    n_plans = len(plans)
    for idx, (mode, t, seed, steps) in enumerate(plans):
        next_needs_prev = use_sorted_delta and (idx + 1 < n_plans) and (plans[idx + 1][0] == "delta")
        if not use_sorted_delta:
            if t in vm.produced:
                continue
        else:
            r_live = vm.find_reg_excluding(t, {acc_reg})
            if r_live is not None:
                prev_val_reg = r_live
                continue
            if t in vm.produced and not next_needs_prev:
                prev_val_reg = None
                continue

        if mode == "direct":
            out_r = prev_reg if use_sorted_delta else acc_reg
            res_r = emit_wnaf(
                vm, seed, steps, pow2_regs, eff_k_built, out_r, scratch_regs=scratch_regs
            )
            if use_sorted_delta:
                prev_val_reg = res_r
        else:
            # Delta mode: compute delta into acc_reg, then prev_reg = prev_val_reg + delta
            assert prev_val_reg is not None
            delta_r = emit_wnaf(
                vm, seed, steps, pow2_regs, eff_k_built, acc_reg, scratch_regs=scratch_regs
            )
            vm.emit("+", prev_val_reg, delta_r, prev_reg)
            prev_val_reg = prev_reg

    return vm.program


# ---------------------------------------------------------------------------
# Strategy C: Hybrid Shared-Base + Target-Reuse DAG Solver
# ---------------------------------------------------------------------------

def solve_hybrid_dag(
    puzzle: Puzzle,
    max_odd: int = 7,
    max_pow2_k: int = 8,
) -> list[Instruction] | None:
    """Keep a compact w-NAF base plus previously computed targets & starts live.

    For each target in ascending order, evaluates:
      0. Already in a register
      1. 1-op binary combination of any two live registers (+, -, *, /)
      2. From-scratch variable-window w-NAF seeded from ANY live register
      3. Delta from any live register: t = u ± delta
      4. Exact multiple / exact divisor of any live register: t = u * q or u / q
      5. Near-multiple of any live register: t = u * q ± r
      6. Shared-GCD jump via exact division: t = (u / d1) * d2
    """
    if not puzzle.remaining_targets:
        return []
    if not puzzle.starting_values:
        return None
    vlim = puzzle.value_limit
    eff_pow2_k = 0
    for k in range(1, max_pow2_k + 1):
        if (1 << k) <= vlim:
            eff_pow2_k = k
        else:
            break
    if eff_pow2_k == 0:
        return None
    eff_max_odd = min(max_odd, vlim if (vlim & 1) else vlim - 1)
    if eff_max_odd < 1:
        eff_max_odd = 1

    # Reserve 2 scratch registers at top of register file
    s0 = puzzle.registers - 1
    s1 = puzzle.registers - 2
    scratch_regs = {s0, s1}

    base_odds = set(range(3, eff_max_odd + 1, 2))
    if (eff_max_odd + 1) // 2 + eff_pow2_k + 2 >= puzzle.registers:
        return None

    vm = RegisterMachine(puzzle)
    # Pin starting values if they fit comfortably alongside base (excluding any start sitting in scratch)
    start_regs = {r for r in range(len(puzzle.starting_values)) if r not in scratch_regs}
    keep_starts = (len(start_regs) + (eff_max_odd + 1) // 2 + eff_pow2_k + 4) <= puzzle.registers

    try:
        pow2_regs, base_regs = _build_base_constants(
            vm,
            base_odds,
            eff_pow2_k,
            scratch_regs,
            pinned_regs=start_regs if keep_starts else None,
        )
    except RuntimeError:
        return None

    pinned_regs = set(base_regs) | scratch_regs
    if keep_starts:
        pinned_regs |= start_regs

    cache_slots = [r for r in range(puzzle.registers) if r not in pinned_regs]
    if not cache_slots:
        return None
    cache_cursor = 0
    eff_k_built = max(pow2_regs.keys())

    def next_target_reg() -> int:
        nonlocal cache_cursor
        # Prefer an empty cache slot first
        for r in cache_slots:
            if vm.regs[r] is None:
                return r
        r = cache_slots[cache_cursor % len(cache_slots)]
        cache_cursor += 1
        return r

    def fast_one_op(val: int, live: dict[int, int]) -> tuple[str, int, int] | None:
        """Check if val can be produced in 1 op from live registers."""
        for u, ru in live.items():
            if val > u and (val - u) in live:
                return ("+", ru, live[val - u])
            if u > val and (u - val) in live:
                return ("-", ru, live[u - val])
            if u >= 2 and val % u == 0 and (val // u) in live:
                return ("*", ru, live[val // u])
            if u > val and u % val == 0 and (u // val) in live:
                return ("/", ru, live[u // val])
        return None

    # Memoize synthesis cost per target step (cleared after live changes)
    def synth_plan(
        val: int, live: dict[int, int], memo: dict[int, tuple[int, tuple]]
    ) -> tuple[int, tuple]:
        hit = memo.get(val)
        if hit is not None:
            return hit
        if val in live:
            res = (0, ("live", val))
            memo[val] = res
            return res
        one = fast_one_op(val, live)
        if one is not None:
            res = (1, ("one", one))
            memo[val] = res
            return res
        seed, steps = decompose_var_wnaf(val, eff_max_odd, eff_k_built, live, vlim)
        c = wnaf_step_cost(steps, eff_k_built)
        res = (c, ("wnaf", seed, steps))
        memo[val] = res
        return res

    def emit_synth(plan: tuple, dest_reg: int) -> int:
        kind = plan[0]
        if kind == "live":
            r = vm.find_reg_excluding(plan[1], scratch_regs)
            return r if r is not None else vm.val_to_reg[plan[1]]
        if kind == "one":
            op, r_a, r_b = plan[1]
            vm.emit(op, r_a, r_b, dest_reg)
            return dest_reg
        if kind == "wnaf":
            _, seed, steps = plan
            return emit_wnaf(
                vm, seed, steps, pow2_regs, eff_k_built, dest_reg, scratch_regs=scratch_regs
            )
        raise RuntimeError(f"Unknown synth plan: {kind}")

    targets = sorted(puzzle.remaining_targets)
    n_targets = len(targets)
    for idx, t in enumerate(targets):
        # Build snapshot of persistent live registers (excluding scratch s0, s1)
        live = vm.live_values_excluding(scratch_regs)

        if t in live:
            continue
        if t in vm.produced and idx == n_targets - 1:
            continue

        memo: dict[int, tuple[int, tuple]] = {}

        # Plan 1 / Plan 2: direct 1-op or w-NAF seeded from any live register
        best_cost, best_action = synth_plan(t, live, memo)
        if best_cost <= 1:
            dest = next_target_reg()
            emit_synth(best_action, dest)
            continue

        live_items = list(live.items())

        for u, ru in live_items:
            # Plan 3: Delta (t = u + d or t = u - d)
            if t > u:
                d = t - u
                c_d, p_d = synth_plan(d, live, memo)
                if c_d + 1 < best_cost:
                    best_cost = c_d + 1
                    best_action = ("bin_u", "+", ru, p_d)
            elif u > t:
                d = u - t
                c_d, p_d = synth_plan(d, live, memo)
                if c_d + 1 < best_cost:
                    best_cost = c_d + 1
                    best_action = ("bin_u_sub", ru, p_d)

            # Plan 4: Exact multiple or exact divisor
            if u >= 2 and t % u == 0:
                q = t // u
                c_q, p_q = synth_plan(q, live, memo)
                if c_q + 1 < best_cost:
                    best_cost = c_q + 1
                    best_action = ("bin_u", "*", ru, p_q)
            if u > t and u % t == 0:
                q = u // t
                c_q, p_q = synth_plan(q, live, memo)
                if c_q + 1 < best_cost:
                    best_cost = c_q + 1
                    best_action = ("bin_u_div", ru, p_q)

            # Plan 5: Near-multiple t = u * q ± r (for u >= 2 and u < t)
            if u >= 2 and u < t:
                q_fl, r_fl = divmod(t, u)
                if q_fl >= 2 and r_fl > 0:
                    est_q = 0 if q_fl in live else q_fl.bit_length() // 5
                    est_r = 0 if r_fl in live else r_fl.bit_length() // 5
                    if est_q + est_r + 2 < best_cost:
                        c_q, p_q = synth_plan(q_fl, live, memo)
                        if c_q + 2 < best_cost:
                            c_r, p_r = synth_plan(r_fl, live, memo)
                            if c_q + c_r + 2 < best_cost:
                                best_cost = c_q + c_r + 2
                                best_action = ("near_mult", ru, p_q, "+", p_r)

                q_cl = q_fl + 1
                r_cl = u - r_fl
                if q_cl >= 2 and r_cl > 0 and u * q_cl <= vlim:
                    est_q = 0 if q_cl in live else q_cl.bit_length() // 5
                    est_r = 0 if r_cl in live else r_cl.bit_length() // 5
                    if est_q + est_r + 2 < best_cost:
                        c_q, p_q = synth_plan(q_cl, live, memo)
                        if c_q + 2 < best_cost:
                            c_r, p_r = synth_plan(r_cl, live, memo)
                            if c_q + c_r + 2 < best_cost:
                                best_cost = c_q + c_r + 2
                                best_action = ("near_mult", ru, p_q, "-", p_r)

            # Plan 6: Shared-GCD jump t = (u / d1) * d2
            if u >= 2:
                g = math.gcd(u, t)
                if g > 1 and g != u and g != t:
                    d1 = u // g
                    d2 = t // g
                    est_1 = 0 if d1 in live else d1.bit_length() // 5
                    est_2 = 0 if d2 in live else d2.bit_length() // 5
                    if est_1 + est_2 + 2 < best_cost:
                        c1, p1 = synth_plan(d1, live, memo)
                        if c1 + 2 < best_cost:
                            c2, p2 = synth_plan(d2, live, memo)
                            if c1 + c2 + 2 < best_cost:
                                best_cost = c1 + c2 + 2
                                best_action = ("gcd_jump", ru, p1, p2)

        dest = next_target_reg()
        kind = best_action[0]
        if kind in ("live", "one", "wnaf"):
            emit_synth(best_action, dest)
        elif kind == "bin_u":
            _, op, ru, p_rhs = best_action
            rhs_r = emit_synth(p_rhs, s0)
            vm.emit(op, ru, rhs_r, dest)
        elif kind == "bin_u_sub":
            _, ru, p_rhs = best_action
            rhs_r = emit_synth(p_rhs, s0)
            vm.emit("-", ru, rhs_r, dest)
        elif kind == "bin_u_div":
            _, ru, p_rhs = best_action
            rhs_r = emit_synth(p_rhs, s0)
            vm.emit("/", ru, rhs_r, dest)
        elif kind == "near_mult":
            _, ru, p_q, add_op, p_r = best_action
            q_r = emit_synth(p_q, s0)
            vm.emit("*", ru, q_r, s0)  # s0 now holds u * q
            r_r = emit_synth(p_r, s1)  # s1 holds r without clobbering s0
            vm.emit(add_op, s0, r_r, dest)
        elif kind == "gcd_jump":
            _, ru, p1, p2 = best_action
            d1_r = emit_synth(p1, s0)
            vm.emit("/", ru, d1_r, s0)  # s0 now holds g = u / d1
            d2_r = emit_synth(p2, s1)   # s1 holds d2 without clobbering s0
            vm.emit("*", s0, d2_r, dest)
        else:
            raise RuntimeError(f"Unexpected action: {best_action!r}")

    return vm.program


# ---------------------------------------------------------------------------
# Strategy D: Minimal-Register Binary Double-and-Add Fallback (1 or >= 2 regs)
# ---------------------------------------------------------------------------

def solve_binary_fallback(puzzle: Puzzle) -> list[Instruction] | None:
    """Guaranteed-valid fallback needing only 2 registers (or 1 reg if reachable)."""
    remaining = puzzle.remaining_targets
    if not remaining:
        return []
    if not puzzle.starting_values or puzzle.registers < 1:
        return None

    vlim = puzzle.value_limit
    if puzzle.registers == 1:
        # Exact BFS over 1-register states: (cur_val, achieved_mask)
        tgt_list = sorted(remaining)
        tgt_idx = {t: i for i, t in enumerate(tgt_list)}
        full_mask = (1 << len(tgt_list)) - 1
        start_val = puzzle.starting_values[0]
        start_state = (start_val, 0)
        q: collections.deque[tuple[int, int]] = collections.deque([start_state])
        parent: dict[tuple[int, int], tuple[tuple[int, int], str]] = {}
        seen = {start_state}
        goal: tuple[int, int] | None = None
        expansions = 0
        while q and expansions < 50_000:
            val, mask = q.popleft()
            if mask == full_mask:
                goal = (val, mask)
                break
            expansions += 1
            for op, nxt in (("+", val + val), ("*", val * val), ("/", 1)):
                if 1 <= nxt <= vlim:
                    nmask = mask
                    ti = tgt_idx.get(nxt)
                    if ti is not None:
                        nmask |= 1 << ti
                    ns = (nxt, nmask)
                    if ns not in seen:
                        seen.add(ns)
                        parent[ns] = ((val, mask), op)
                        q.append(ns)
        if goal is None:
            return None
        ops_rev: list[Instruction] = []
        cur = goal
        while cur in parent:
            prev, op = parent[cur]
            ops_rev.append((op, 0, 0, 0))
            cur = prev
        ops_rev.reverse()
        return ops_rev

    vm = RegisterMachine(puzzle)
    if 1 in vm.val_to_reg:
        r_one = vm.val_to_reg[1]
    else:
        r_one = 0
        vm.emit("/", 0, 0, r_one)
    r_acc = 1 if r_one == 0 else 0

    for t in sorted(remaining):
        if t in vm.produced:
            continue
        # t >= 2 because 1 is already produced
        bits = bin(t)[2:]
        vm.emit("+", r_one, r_one, r_acc)  # acc = 2
        if len(bits) >= 2 and bits[1] == "1":
            vm.emit("+", r_acc, r_one, r_acc)  # acc = 3
        for b in bits[2:]:
            vm.emit("+", r_acc, r_acc, r_acc)
            if b == "1":
                vm.emit("+", r_acc, r_one, r_acc)

    return vm.program


# ---------------------------------------------------------------------------
# Portfolio Driver for Baseline v1
# ---------------------------------------------------------------------------

def solve_puzzle_baseline_v1(puzzle: Puzzle) -> tuple[list[Instruction], str]:
    """Run baseline_v1 portfolio on a single puzzle and return shortest verified program."""
    candidates: list[tuple[str, list[Instruction] | None]] = []

    # 1. Exact A* for tiny puzzles
    if puzzle.value_limit <= 64 and len(puzzle.remaining_targets) <= 6:
        candidates.append(("tiny_astar", solve_tiny_astar(puzzle)))

    # 2. Hybrid Target-Reuse DAG across compact & medium w-NAF bases
    for max_odd, max_k in ((7, 8), (15, 8), (31, 8)):
        candidates.append(
            (f"hybrid_dag_m{max_odd}_k{max_k}", solve_hybrid_dag(puzzle, max_odd, max_k))
        )

    # 3. Pure variable-window w-NAF (excels on independent puzzles with large register dictionary)
    pure_configs = ((15, 10), (31, 10), (63, 10), (73, 9), (75, 8))
    if puzzle.registers < 16:
        pure_configs = ((1, 1), (3, 3), (7, 4)) + pure_configs
    for max_odd, max_k in pure_configs:
        candidates.append(
            (f"pure_wnaf_m{max_odd}_k{max_k}", solve_pure_wnaf(puzzle, max_odd, max_k, False))
        )
    # Also sorted-delta + variable-window w-NAF
    for max_odd, max_k in ((31, 10), (63, 10), (73, 8)):
        candidates.append(
            (f"delta_wnaf_m{max_odd}_k{max_k}", solve_pure_wnaf(puzzle, max_odd, max_k, True))
        )

    # 4. Guaranteed minimal-register binary fallback (works down to 2 regs, and 1 reg if reachable)
    candidates.append(("binary_fallback", solve_binary_fallback(puzzle)))

    best_prog: list[Instruction] | None = None
    best_name = ""

    for name, prog in candidates:
        if prog is None:
            continue
        if best_prog is not None and len(prog) >= len(best_prog):
            continue
        res = verify_program(puzzle, prog)
        if res.valid:
            best_prog = prog
            best_name = name

    if best_prog is None:
        raise RuntimeError(f"baseline_v1 produced no valid solution for {puzzle.id}")
    return best_prog, best_name


def _solve_worker(puzzle: Puzzle) -> tuple[str, list[Instruction], str]:
    prog, winner = solve_puzzle_baseline_v1(puzzle)
    return puzzle.id, prog, winner


def run_baseline_v1(
    puzzles_csv: Path = Path("data/puzzles.csv"),
    store_dir: Path = Path("best_solutions/scored"),
    export_csv: Path | None = Path("submissions/baseline_v1.csv"),
    update_store: bool = True,
    workers: int = 8,
) -> dict:
    puzzles = load_puzzles(puzzles_csv)
    puzzle_by_id = {p.id: p for p in puzzles}
    store = SolutionStore(store_dir) if update_store else None

    t0 = time.perf_counter()
    total_steps = 0
    strategy_wins: collections.Counter[str] = collections.Counter()
    status_counts: collections.Counter[str] = collections.Counter()
    total_saved = 0
    per_puzzle: dict[str, int] = {}

    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results_iter = ex.map(_solve_worker, puzzles, chunksize=8)
            for idx, (pid, prog, winner) in enumerate(results_iter, start=1):
                p = puzzle_by_id[pid]
                steps = len(prog)
                total_steps += steps
                per_puzzle[pid] = steps
                strategy_wins[winner] += 1

                if store is not None:
                    u = store.update(p, prog, solver=f"baseline_v1:{winner}")
                    status_counts[u.status] += 1
                    if u.status == "improved" and u.old_steps is not None and u.new_steps is not None:
                        total_saved += u.old_steps - u.new_steps

                if idx % 200 == 0 or idx == len(puzzles):
                    elapsed = time.perf_counter() - t0
                    print(
                        f"[{idx:4d}/{len(puzzles)}] elapsed={elapsed:5.1f}s | cum_steps={total_steps:,}",
                        flush=True,
                    )
    else:
        for idx, p in enumerate(puzzles, start=1):
            prog, winner = solve_puzzle_baseline_v1(p)
            steps = len(prog)
            total_steps += steps
            per_puzzle[p.id] = steps
            strategy_wins[winner] += 1

            if store is not None:
                u = store.update(p, prog, solver=f"baseline_v1:{winner}")
                status_counts[u.status] += 1
                if u.status == "improved" and u.old_steps is not None and u.new_steps is not None:
                    total_saved += u.old_steps - u.new_steps

            if idx % 200 == 0 or idx == len(puzzles):
                elapsed = time.perf_counter() - t0
                print(
                    f"[{idx:4d}/{len(puzzles)}] elapsed={elapsed:5.1f}s | cum_steps={total_steps:,}",
                    flush=True,
                )

    elapsed = time.perf_counter() - t0
    export_res = None
    if store is not None and export_csv is not None:
        export_res = store.export_submission(puzzles, export_csv)

    return {
        "puzzle_count": len(puzzles),
        "baseline_v1_total_steps": total_steps,
        "elapsed_sec": round(elapsed, 2),
        "strategy_wins": dict(strategy_wins.most_common()),
        "store_updates": dict(status_counts),
        "saved_vs_prev_store": total_saved,
        "exported_valid": export_res.valid if export_res else None,
        "exported_total_steps": export_res.total_steps if export_res else None,
        "exported_max_steps": export_res.max_steps if export_res else None,
        "exported_max_bytes": export_res.max_byte_size if export_res else None,
        "per_puzzle": per_puzzle,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Santa 2026 baseline_v1 solver.")
    parser.add_argument("--puzzles", type=Path, default=Path("data/puzzles.csv"))
    parser.add_argument("--store", type=Path, default=Path("best_solutions/scored"))
    parser.add_argument("--export", type=Path, default=Path("submissions/baseline_v1.csv"))
    parser.add_argument("--no-store", action="store_true")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args(argv)

    summary = run_baseline_v1(
        puzzles_csv=args.puzzles,
        store_dir=args.store,
        export_csv=None if args.no_store else args.export,
        update_store=not args.no_store,
        workers=args.workers,
    )
    print("\n=== baseline_v1 Summary ===")
    for k, v in summary.items():
        if k != "per_puzzle":
            print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
