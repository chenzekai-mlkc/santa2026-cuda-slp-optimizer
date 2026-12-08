from __future__ import annotations

import argparse
import collections
from concurrent.futures import ProcessPoolExecutor
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Sequence

from ..models import Instruction, Puzzle, load_puzzles
from ..store import SolutionStore
from ..verifier import verify_program
from .baseline_v1 import RegisterMachine
from .postprocess import eliminate_dead_code

LeafPlan = tuple[Any, ...]
FwdStep = tuple[Any, ...]
SynthPlan = tuple[LeafPlan, list[FwdStep]]


# ---------------------------------------------------------------------------
# Adaptive Multi-Base Dictionary Builder
# ---------------------------------------------------------------------------

def build_multibase_dictionary(
    vm: RegisterMachine,
    dict_size: int,
    scratch_regs: set[int],
    pinned_regs: set[int] | None = None,
    *,
    adaptive_vals: Sequence[int] | None = None,
    n_adaptive: int = 8,
    n_small: int = 8,
    max_band_cap: int = 14_000,
    seed: int = 7,
) -> set[int]:
    """Construct up to ``dict_size`` diverse multi-base constants in non-scratch registers.

    ``scratch_regs`` are never allocated or included in the returned dictionary register set.
    ``pinned_regs`` are never overwritten, though values already sitting in them may be
    included in the dictionary.
    """
    rng = random.Random(seed)
    vlim = vm.vlim
    pinned = set(pinned_regs) if pinned_regs else set()
    forbidden_alloc = scratch_regs | pinned
    dict_regs: set[int] = set()

    def alloc_reg() -> int | None:
        for r in range(vm.num_regs):
            if r not in forbidden_alloc and r not in dict_regs and vm.regs[r] is None:
                return r
        for r in range(vm.num_regs):
            if r not in forbidden_alloc and r not in dict_regs:
                return r
        return None

    def dict_val_map() -> dict[int, int]:
        out: dict[int, int] = {}
        for r in sorted(dict_regs):
            v = vm.regs[r]
            if v is not None and v not in out:
                out[v] = r
        return out

    def live_all_map() -> dict[int, int]:
        out: dict[int, int] = {}
        for r_idx, r_val in enumerate(vm.regs):
            if r_val is not None:
                if r_val not in out or r_idx not in scratch_regs:
                    out[r_val] = r_idx
        return out

    # 1. Include existing non-scratch starting values in dict_regs (leaving room for 1 + ladder + bands)
    max_start_slots = min(dict_size, max(2, dict_size // 3))
    for r_idx, r_val in enumerate(vm.regs):
        if r_val is not None and r_idx not in scratch_regs:
            if len(dict_regs) < max_start_slots:
                if r_val not in dict_val_map():
                    dict_regs.add(r_idx)

    # 2. Ensure 1 is present in dict_regs (unless already full)
    dmap = dict_val_map()
    if 1 not in dmap and len(dict_regs) < dict_size:
        r1 = vm.find_reg_excluding(1, scratch_regs)
        if r1 is not None:
            dict_regs.add(r1)
        else:
            init_r = next((idx for idx, val in enumerate(vm.regs) if val is not None), None)
            if init_r is None:
                return dict_regs
            r_new = alloc_reg()
            if r_new is not None:
                vm.emit("/", init_r, init_r, r_new)
                dict_regs.add(r_new)

    # 3. Build a compact small-prime/small-integer seed ladder
    small_ladder = (2, 3, 4, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    target_small_count = min(dict_size, max(len(dict_regs), n_small))
    for t in small_ladder:
        if len(dict_regs) >= target_small_count:
            break
        if t > vlim:
            continue
        dmap = dict_val_map()
        if t in dmap:
            continue
        r_exist = vm.find_reg_excluding(t, scratch_regs)
        if r_exist is not None:
            dict_regs.add(r_exist)
            continue

        live = live_all_map()
        found: tuple[str, int, int] | None = None
        for a, ra in live.items():
            if t > a and (t - a) in live:
                found = ("+", ra, live[t - a])
                break
            if a > t and (a - t) in live:
                found = ("-", ra, live[a - t])
                break
            if a > 1 and t % a == 0 and (t // a) in live:
                found = ("*", ra, live[t // a])
                break
            if a > t and a % t == 0 and (a // t) in live:
                found = ("/", ra, live[a // t])
                break
        if found is not None:
            rd = alloc_reg()
            if rd is None:
                break
            vm.emit(found[0], found[1], found[2], rd)
            dict_regs.add(rd)

    # 4. Build geometric medium-to-large diverse multipliers
    rem_slots = max(0, dict_size - len(dict_regs))
    eff_adaptive = min(n_adaptive, rem_slots // 2) if adaptive_vals else 0
    core_add = rem_slots - eff_adaptive

    max_band = min(max_band_cap, max(50, math.isqrt(vlim)))
    b1 = max(25, min(350, max_band // 10))
    b2 = max(b1 + 15, min(2200, max_band // 3))
    b3 = max(b2 + 15, max_band)

    c1 = core_add // 4
    c2 = core_add // 3
    c3 = core_add - c1 - c2
    bands = [
        (max(15, b1 // 4), b1, c1),
        (b1, b2, c2),
        (b2, b3, c3),
    ]

    for lo, hi, cnt in bands:
        added = 0
        cur_lo = lo
        hi_eff = min(hi, vlim)
        if hi_eff < 2 or cnt <= 0:
            continue
        for _ in range(cnt * 6):
            if len(dict_regs) >= dict_size - eff_adaptive or added >= cnt:
                break
            dmap = dict_val_map()
            items = list(dmap.items())
            n = len(items)
            cands: list[tuple[int, str, int, int]] = []
            seen_c: set[int] = set()
            for i in range(n):
                a, ra = items[i]
                for j in range(i, n):
                    b, rb = items[j]
                    s = a + b
                    if cur_lo <= s <= hi_eff and s not in dmap and s not in seen_c:
                        seen_c.add(s)
                        cands.append((s, "+", ra, rb))
                    pr = a * b
                    if cur_lo <= pr <= hi_eff and pr not in dmap and pr not in seen_c:
                        seen_c.add(pr)
                        cands.append((pr, "*", ra, rb))
                    if b > a:
                        df = b - a
                        if cur_lo <= df <= hi_eff and df not in dmap and df not in seen_c:
                            seen_c.add(df)
                            cands.append((df, "-", rb, ra))
                    elif a > b:
                        df = a - b
                        if cur_lo <= df <= hi_eff and df not in dmap and df not in seen_c:
                            seen_c.add(df)
                            cands.append((df, "-", ra, rb))
            if not cands:
                if cur_lo <= 2:
                    break
                cur_lo = max(2, cur_lo // 2)
                continue
            rng.shuffle(cands)
            best = max(
                cands[:80],
                key=lambda c: (
                    (c[0] % 2 != 0)
                    + (c[0] % 3 != 0)
                    + (c[0] % 5 != 0)
                    + (c[0] % 7 != 0),
                    c[0].bit_length(),
                ),
            )
            rd = alloc_reg()
            if rd is None:
                break
            vm.emit(best[1], best[2], best[3], rd)
            dict_regs.add(rd)
            added += 1

    # 5. Target-adaptive slots: greedily pick 1-op candidates dividing adaptive_vals (+/- d)
    if eff_adaptive > 0 and adaptive_vals:
        sample_vals = list(adaptive_vals)[:48]
        lo_ad = max(20, b1 // 2)
        hi_ad = min(vlim, max(25_000, max_band * 2))
        for _ in range(eff_adaptive):
            if len(dict_regs) >= dict_size:
                break
            dmap = dict_val_map()
            dset = set(dmap.keys())
            items = list(dmap.items())
            n = len(items)
            cands = []
            seen_c = set()
            for i in range(n):
                a, ra = items[i]
                for j in range(i, n):
                    b, rb = items[j]
                    s = a + b
                    if lo_ad <= s <= hi_ad and s not in dset and s not in seen_c:
                        seen_c.add(s)
                        cands.append((s, "+", ra, rb))
                    pr = a * b
                    if lo_ad <= pr <= hi_ad and pr not in dset and pr not in seen_c:
                        seen_c.add(pr)
                        cands.append((pr, "*", ra, rb))
                    if b > a:
                        df = b - a
                        if lo_ad <= df <= hi_ad and df not in dset and df not in seen_c:
                            seen_c.add(df)
                            cands.append((df, "-", rb, ra))
                    elif a > b:
                        df = a - b
                        if lo_ad <= df <= hi_ad and df not in dset and df not in seen_c:
                            seen_c.add(df)
                            cands.append((df, "-", ra, rb))
            if not cands:
                break
            if len(cands) > 180:
                rng.shuffle(cands)
                cands = cands[:180]

            best_c = cands[0]
            best_score = -1.0
            for cand in cands:
                v = cand[0]
                bl = float(v.bit_length())
                sc = 0.05 * ((v % 2 != 0) + (v % 3 != 0) + (v % 5 != 0) + (v % 7 != 0))
                for x in sample_vals:
                    rem = x % v
                    if rem == 0:
                        sc += 3.0 * bl
                    elif rem in dset or (v - rem) in dset:
                        sc += bl
                if sc > best_score:
                    best_score = sc
                    best_c = cand

            rd = alloc_reg()
            if rd is None:
                break
            vm.emit(best_c[1], best_c[2], best_c[3], rd)
            dict_regs.add(rd)

    return dict_regs


# ---------------------------------------------------------------------------
# Exact Backward Multi-Base Beam Planner (with 2-op and 3-op MITM Leaves)
# ---------------------------------------------------------------------------

class MultiBaseBeamPlanner:
    """Backward cost-layered beam search producing exact reconstructible plans."""

    def __init__(
        self,
        base_map: dict[int, int],
        vlim: int,
        *,
        beam_width: int = 100,
        use_3op_leaf: bool = True,
        max_3op_checks: int = 20,
    ) -> None:
        self.base_map = dict(base_map)  # val -> non-scratch reg
        self.vlim = vlim
        self.beam_width = beam_width
        self.use_3op_leaf = use_3op_leaf
        self.max_3op_checks = max_3op_checks

        self.D = sorted(self.base_map.keys())
        self.D_items = [(v, self.base_map[v]) for v in self.D]
        self.M_desc = [(m, self.base_map[m]) for m in reversed(self.D) if m >= 2]
        m_2op = [(m, rm) for m, rm in self.M_desc if m >= 6]
        self.M_2op = m_2op if m_2op else self.M_desc

        # Precompute 1-op leaves from base_map: val -> (op, ra, rb)
        one_op_map: dict[int, tuple[str, int, int]] = {}
        prod_vals: list[int] = []
        n = len(self.D_items)
        for i in range(n):
            a, ra = self.D_items[i]
            for j in range(i, n):
                b, rb = self.D_items[j]
                s = a + b
                if s <= vlim and s not in self.base_map and s not in one_op_map:
                    one_op_map[s] = ("+", ra, rb)
                pr = a * b
                if pr <= vlim and pr not in self.base_map:
                    if pr not in one_op_map:
                        one_op_map[pr] = ("*", ra, rb)
                        if a >= 2 and b >= 2:
                            prod_vals.append(pr)
                if b > a:
                    df = b - a
                    if df not in self.base_map and df not in one_op_map:
                        one_op_map[df] = ("-", rb, ra)
                if a >= 2 and b > a and b % a == 0:
                    q = b // a
                    if q not in self.base_map and q not in one_op_map:
                        one_op_map[q] = ("/", rb, ra)

        self.one_op_map = one_op_map
        self.prod_list = sorted(set(prod_vals))
        self.max_one_op = max(one_op_map.keys()) if one_op_map else 0
        self.max_2op_bound = self.max_one_op + (self.D[-1] if self.D else 0)
        self.max_3op_bound = self.max_one_op * 2

        # Modular lookup table for 2-op backward transitions: m -> {rem: [(sgn, d, r_d), ...]}
        mod_map: dict[int, dict[int, list[tuple[int, int, int]]]] = {}
        for m, _ in self.M_2op:
            mp: dict[int, list[tuple[int, int, int]]] = {}
            for d, rd in self.D_items:
                r1 = d % m
                lst1 = mp.get(r1)
                if lst1 is None:
                    mp[r1] = [(1, d, rd)]
                else:
                    lst1.append((1, d, rd))
                r2 = (-d) % m
                lst2 = mp.get(r2)
                if lst2 is None:
                    mp[r2] = [(-1, d, rd)]
                else:
                    lst2.append((-1, d, rd))
            mod_map[m] = mp
        self.mod_map = mod_map

        # Pure base cache (used only when extra_live is None/empty)
        self._pure_cache: dict[tuple[int, bool], tuple[int, SynthPlan]] = {}
        self._failed_cap: dict[tuple[int, bool], int] = {}

    def _find_extra_1op_leaf(
        self, x: int, extra_live: dict[int, int]
    ) -> LeafPlan | None:
        base_map = self.base_map
        for u, ru in extra_live.items():
            if x > u:
                rd = base_map.get(x - u)
                if rd is not None:
                    return ("op1", "+", ru, rd)
            elif u > x:
                rd = base_map.get(u - x)
                if rd is not None:
                    return ("op1", "-", ru, rd)
            if u >= 2 and x % u == 0:
                rd = base_map.get(x // u)
                if rd is not None:
                    return ("op1", "*", ru, rd)
            if u > x and u % x == 0:
                rd = base_map.get(u // x)
                if rd is not None:
                    return ("op1", "/", ru, rd)
        return None

    def _find_2op_leaf(self, x: int) -> LeafPlan | None:
        if x > self.max_2op_bound:
            return None
        one_op_map = self.one_op_map
        vlim = self.vlim
        for c, rc in self.D_items:
            if x > c:
                op1 = one_op_map.get(x - c)
                if op1 is not None:
                    return ("op2_add", op1[0], op1[1], op1[2], rc)
            if x + c <= vlim:
                op1 = one_op_map.get(x + c)
                if op1 is not None:
                    return ("op2_sub", op1[0], op1[1], op1[2], rc)
            if c > x:
                op1 = one_op_map.get(c - x)
                if op1 is not None:
                    return ("op2_rsub", op1[0], op1[1], op1[2], rc)
        return None

    def _find_3op_leaf(self, x: int) -> LeafPlan | None:
        if x > self.max_3op_bound:
            return None
        one_op_map = self.one_op_map
        vlim = self.vlim
        for p1 in self.prod_list:
            if x > p1:
                o2 = one_op_map.get(x - p1)
                if o2 is not None:
                    o1 = one_op_map[p1]
                    return ("op3", o1[0], o1[1], o1[2], o2[0], o2[1], o2[2], "+")
            if p1 > x:
                o2 = one_op_map.get(p1 - x)
                if o2 is not None:
                    o1 = one_op_map[p1]
                    return ("op3", o1[0], o1[1], o1[2], o2[0], o2[1], o2[2], "-")
            if x + p1 <= vlim:
                o2 = one_op_map.get(x + p1)
                if o2 is not None:
                    o1 = one_op_map[p1]
                    # x = o2 - p1
                    return ("op3", o2[0], o2[1], o2[2], o1[0], o1[1], o1[2], "-")
        return None

    def plan_value(
        self,
        val: int,
        *,
        cap: int = 24,
        extra_live: dict[int, int] | None = None,
        allow_3op_leaf: bool = True,
    ) -> tuple[int, SynthPlan] | None:
        """Return ``(cost, (leaf_plan, fwd_steps))`` with ``cost < cap``, or ``None``."""
        if val < 1 or val > self.vlim or cap <= 0:
            return None
        cap = min(cap, 24)

        use_pure_cache = not extra_live
        cache_key = (val, allow_3op_leaf)
        if use_pure_cache:
            cached = self._pure_cache.get(cache_key)
            if cached is not None:
                return cached if cached[0] < cap else None
            if self._failed_cap.get(cache_key, 0) >= cap:
                return None

        base_map = self.base_map
        one_op_map = self.one_op_map
        extra = extra_live or {}

        # Immediate 0-op / 1-op / 2-op leaf checks
        r0 = base_map.get(val)
        if r0 is None and extra:
            r0 = extra.get(val)
        if r0 is not None:
            res = (0, (("reg", r0), []))
            if use_pure_cache:
                self._pure_cache[cache_key] = res
            return res

        if cap <= 1:
            return None
        op1 = one_op_map.get(val)
        if op1 is not None:
            res = (1, (("op1", op1[0], op1[1], op1[2]), []))
            if use_pure_cache:
                self._pure_cache[cache_key] = res
            return res
        if extra:
            e1 = self._find_extra_1op_leaf(val, extra)
            if e1 is not None:
                return (1, (e1, []))

        if cap <= 2:
            return None
        leaf2 = self._find_2op_leaf(val)
        if leaf2 is not None:
            res = (2, (leaf2, []))
            if use_pure_cache:
                self._pure_cache[cache_key] = res
            return res

        # Cost-layered backward beam search
        vlim = self.vlim
        W = self.beam_width
        M_desc = self.M_desc
        M_2op = self.M_2op
        mod_map = self.mod_map
        do_3op = allow_3op_leaf and self.use_3op_leaf

        beam: dict[int, list[int]] = {0: [val]}
        seen: dict[int, int] = {val: 0}
        # parent[child_val] = (prev_val, fwd_step_from_child_to_prev)
        parent: dict[int, tuple[int, FwdStep]] = {}

        best_cost = cap
        best_goal: tuple[int, LeafPlan] | None = None

        for c in range(cap):
            if c >= best_cost:
                break
            cur = beam.get(c)
            if not cur:
                continue
            if len(cur) > 1:
                # Deduplicate while preserving only entries still at cost c
                cur = sorted({x for x in cur if seen.get(x) == c})
                if len(cur) > W:
                    cur = cur[:W]

            c1 = c + 1
            c2 = c + 2
            c3 = c + 3

            # 1. Check leaves on current beam layer
            for x in cur:
                rx = base_map.get(x)
                if rx is None and extra:
                    rx = extra.get(x)
                if rx is not None:
                    best_cost = c
                    best_goal = (x, ("reg", rx))
                    break
                if c1 < best_cost:
                    o1 = one_op_map.get(x)
                    if o1 is not None:
                        best_cost = c1
                        best_goal = (x, ("op1", o1[0], o1[1], o1[2]))
                        continue
                    if extra:
                        e1 = self._find_extra_1op_leaf(x, extra)
                        if e1 is not None:
                            best_cost = c1
                            best_goal = (x, e1)
                            continue
                if c2 < best_cost:
                    l2 = self._find_2op_leaf(x)
                    if l2 is not None:
                        best_cost = c2
                        best_goal = (x, l2)

            if c >= best_cost:
                break

            # 2. Check 3-op Meet-in-the-Middle leaves on smallest bounded states
            if do_3op and c3 < best_cost:
                checked = 0
                for x in cur:
                    if x <= self.max_3op_bound:
                        l3 = self._find_3op_leaf(x)
                        if l3 is not None:
                            best_cost = c3
                            best_goal = (x, l3)
                            break
                        checked += 1
                        if checked >= self.max_3op_checks:
                            break

            if c1 >= best_cost:
                continue

            # 3. Expand backward transitions
            for x in cur:
                # 1-op exact division (forward: nx * m)
                for m, rm in M_desc:
                    if x % m == 0:
                        nx = x // m
                        if nx >= 1 and c1 < seen.get(nx, 999):
                            seen[nx] = c1
                            parent[nx] = (x, ("mul", rm))
                            beam.setdefault(c1, []).append(nx)
                # 1-op exact square root (forward: rt * rt)
                if x >= 4:
                    rt = math.isqrt(x)
                    if rt * rt == x and c1 < seen.get(rt, 999):
                        seen[rt] = c1
                        parent[rt] = (x, ("sq",))
                        beam.setdefault(c1, []).append(rt)

                if c2 >= best_cost:
                    continue

                # 2-op (x -/+ d) // m (forward: nx * m +/- d)
                for m, rm in M_2op:
                    hits = mod_map[m].get(x % m)
                    if not hits:
                        continue
                    for sgn, d, rd in hits:
                        if sgn == 1:
                            if x > d:
                                nx = (x - d) // m
                                if nx >= 1 and c2 < seen.get(nx, 999):
                                    seen[nx] = c2
                                    parent[nx] = (x, ("mul_add", rm, "+", rd))
                                    beam.setdefault(c2, []).append(nx)
                        else:
                            if x + d <= vlim:
                                nx = (x + d) // m
                                if nx >= 1 and c2 < seen.get(nx, 999):
                                    seen[nx] = c2
                                    parent[nx] = (x, ("mul_add", rm, "-", rd))
                                    beam.setdefault(c2, []).append(nx)

        if best_goal is None:
            if use_pure_cache and cap > self._failed_cap.get(cache_key, 0):
                self._failed_cap[cache_key] = cap
            return None

        # Reconstruct forward steps from goal_x back up to val
        goal_x, leaf_plan = best_goal
        fwd_steps: list[FwdStep] = []
        node = goal_x
        while node != val:
            prev_node, step = parent[node]
            fwd_steps.append(step)
            node = prev_node

        result = (best_cost, (leaf_plan, fwd_steps))
        if use_pure_cache:
            # Only cache when the search actually found an optimal/unbounded-by-tight-cap result
            old = self._pure_cache.get(cache_key)
            if old is None or result[0] < old[0]:
                self._pure_cache[cache_key] = result
        return result


def emit_synth_plan(
    vm: RegisterMachine,
    plan: SynthPlan,
    acc_reg: int,
    aux_reg: int | None = None,
) -> int:
    """Emit instructions for ``plan`` into ``acc_reg`` (using ``aux_reg`` only for op3 leaves).

    Returns the register holding the resulting value (which may be a read-only base/live
    register if the plan has 0 instructions).
    """
    leaf, fwd_steps = plan
    kind = leaf[0]
    if kind == "reg":
        src_reg = leaf[1]
    elif kind == "op1":
        _, op, ra, rb = leaf
        vm.emit(op, ra, rb, acc_reg)
        src_reg = acc_reg
    elif kind == "op2_add":
        _, op1, ra, rb, rc = leaf
        vm.emit(op1, ra, rb, acc_reg)
        vm.emit("+", acc_reg, rc, acc_reg)
        src_reg = acc_reg
    elif kind == "op2_sub":
        _, op1, ra, rb, rc = leaf
        vm.emit(op1, ra, rb, acc_reg)
        vm.emit("-", acc_reg, rc, acc_reg)
        src_reg = acc_reg
    elif kind == "op2_rsub":
        _, op1, ra, rb, rc = leaf
        vm.emit(op1, ra, rb, acc_reg)
        vm.emit("-", rc, acc_reg, acc_reg)
        src_reg = acc_reg
    elif kind == "op3":
        if aux_reg is None or aux_reg == acc_reg:
            raise RuntimeError("op3 leaf requires a distinct aux_reg")
        _, op1, ra, rb, op2, rc, rd, join_op = leaf
        vm.emit(op1, ra, rb, acc_reg)
        vm.emit(op2, rc, rd, aux_reg)
        vm.emit(join_op, acc_reg, aux_reg, acc_reg)
        src_reg = acc_reg
    else:
        raise RuntimeError(f"Unknown leaf kind: {leaf!r}")

    for step in fwd_steps:
        sk = step[0]
        if sk == "mul":
            vm.emit("*", src_reg, step[1], acc_reg)
            src_reg = acc_reg
        elif sk == "sq":
            vm.emit("*", src_reg, src_reg, acc_reg)
            src_reg = acc_reg
        elif sk == "mul_add":
            _, rm, add_op, rd = step
            vm.emit("*", src_reg, rm, acc_reg)
            vm.emit(add_op, acc_reg, rd, acc_reg)
            src_reg = acc_reg
        else:
            raise RuntimeError(f"Unknown fwd step: {step!r}")

    return src_reg


# ---------------------------------------------------------------------------
# Strategy 2A-1: Pure Multi-Base Beam (+ Optional Sorted Delta)
# ---------------------------------------------------------------------------

def solve_pure_multibase(
    puzzle: Puzzle,
    *,
    dict_size: int = 45,
    beam_width: int = 120,
    use_delta: bool = True,
    adaptive: bool = True,
    seed: int = 7,
) -> list[Instruction] | None:
    remaining = puzzle.remaining_targets
    if not remaining:
        return []
    if not puzzle.starting_values or puzzle.value_limit < 16:
        return None

    scratch_needed = 3 if use_delta else 2  # acc, aux (+ prev_reg if delta)
    eff_dict_size = min(dict_size, puzzle.registers - scratch_needed)
    if eff_dict_size < 6:
        return None

    acc_reg = puzzle.registers - 1
    aux_reg = puzzle.registers - 2
    prev_reg = puzzle.registers - 3 if use_delta else -1
    scratch_regs = {acc_reg, aux_reg}
    if use_delta:
        scratch_regs.add(prev_reg)

    targets = sorted(remaining)
    adaptive_vals: list[int] | None = None
    if adaptive:
        adaptive_vals = list(targets)
        if use_delta:
            deltas = [targets[i] - targets[i - 1] for i in range(1, len(targets))]
            deltas.sort()
            adaptive_vals.extend(deltas[:16])

    vm = RegisterMachine(puzzle)
    dict_regs = build_multibase_dictionary(
        vm,
        eff_dict_size,
        scratch_regs,
        adaptive_vals=adaptive_vals,
        n_adaptive=min(10, max(0, eff_dict_size // 4)),
        n_small=min(8, max(4, eff_dict_size // 5)),
        seed=seed,
    )
    base_map = {vm.regs[r]: r for r in sorted(dict_regs) if vm.regs[r] is not None}
    if 1 not in base_map and len(base_map) < 2:
        return None

    planner = MultiBaseBeamPlanner(
        base_map,
        puzzle.value_limit,
        beam_width=beam_width,
        use_3op_leaf=True,
    )

    prev_val: int | None = None
    prev_val_reg: int | None = None

    for t in targets:
        # Check if already present in a non-scratch register
        r_live = vm.find_reg_excluding(t, {acc_reg, aux_reg})
        if r_live is not None:
            prev_val = t
            prev_val_reg = r_live
            continue

        direct = planner.plan_value(t, cap=32, allow_3op_leaf=True)
        best_cost = direct[0] if direct is not None else 10**9
        best_mode = "direct"
        best_plan = direct[1] if direct is not None else None

        if use_delta and prev_val is not None and prev_val_reg is not None and t > prev_val:
            delta = t - prev_val
            d_res = planner.plan_value(delta, cap=best_cost - 1, allow_3op_leaf=True)
            if d_res is not None and d_res[0] + 1 < best_cost:
                best_cost = d_res[0] + 1
                best_mode = "delta"
                best_plan = d_res[1]

        if best_plan is None:
            return None

        if best_mode == "direct":
            out_r = prev_reg if use_delta else acc_reg
            res_r = emit_synth_plan(vm, best_plan, out_r, aux_reg)
            prev_val = t
            prev_val_reg = res_r
        else:
            assert prev_val_reg is not None
            d_reg = emit_synth_plan(vm, best_plan, acc_reg, aux_reg)
            vm.emit("+", prev_val_reg, d_reg, prev_reg)
            prev_val = t
            prev_val_reg = prev_reg

    return eliminate_dead_code(puzzle, vm.program)


# ---------------------------------------------------------------------------
# Strategy 2A-2: Hybrid Live-Target Reuse + Multi-Base Beam Solver
# ---------------------------------------------------------------------------

def solve_hybrid_multibase(
    puzzle: Puzzle,
    *,
    dict_size: int = 28,
    beam_width: int = 90,
    adaptive: bool = True,
    seed: int = 7,
) -> list[Instruction] | None:
    remaining = puzzle.remaining_targets
    if not remaining:
        return []
    if not puzzle.starting_values or puzzle.value_limit < 16:
        return None
    if puzzle.registers < 10:
        return None

    s0 = puzzle.registers - 1
    s1 = puzzle.registers - 2
    scratch_regs = {s0, s1}

    eff_dict_size = min(dict_size, puzzle.registers - 4)
    if eff_dict_size < 6:
        return None

    targets = sorted(remaining)
    adaptive_vals: list[int] | None = None
    if adaptive:
        adaptive_vals = list(targets)
        deltas = [targets[i] - targets[i - 1] for i in range(1, len(targets))]
        deltas.sort()
        adaptive_vals.extend(deltas[:16])

    vm = RegisterMachine(puzzle)
    start_regs = {r for r in range(len(puzzle.starting_values)) if r not in scratch_regs}
    keep_starts = (len(start_regs) + eff_dict_size + 4) <= puzzle.registers

    dict_regs = build_multibase_dictionary(
        vm,
        eff_dict_size,
        scratch_regs,
        pinned_regs=start_regs if keep_starts else None,
        adaptive_vals=adaptive_vals,
        n_adaptive=min(8, max(0, eff_dict_size // 4)),
        n_small=min(8, max(4, eff_dict_size // 4)),
        seed=seed,
    )
    base_map = {vm.regs[r]: r for r in sorted(dict_regs) if vm.regs[r] is not None}
    if len(base_map) < 2:
        return None

    pinned = set(dict_regs) | scratch_regs
    if keep_starts:
        pinned |= start_regs
    cache_slots = [r for r in range(puzzle.registers) if r not in pinned]
    if not cache_slots:
        return None

    planner = MultiBaseBeamPlanner(
        base_map,
        puzzle.value_limit,
        beam_width=beam_width,
        use_3op_leaf=True,
    )
    vlim = puzzle.value_limit
    cache_cursor = 0

    def pick_dest_reg(protected: set[int]) -> int:
        nonlocal cache_cursor
        for r in cache_slots:
            if vm.regs[r] is None and r not in protected:
                return r
        n_slots = len(cache_slots)
        for offset in range(n_slots):
            r = cache_slots[(cache_cursor + offset) % n_slots]
            if r not in protected:
                cache_cursor = (cache_cursor + offset + 1) % n_slots
                return r
        # Fallback: write to scratch s0 (target is produced transiently without evicting protected)
        return s0

    def fast_one_op(val: int, live: dict[int, int]) -> tuple[str, int, int] | None:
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

    def plan_subvalue(
        val: int,
        live: dict[int, int],
        cap: int,
        *,
        allow_3op: bool = True,
    ) -> tuple[int, tuple[Any, ...]] | None:
        if cap <= 0 or val < 1 or val > vlim:
            return None
        r_live = live.get(val)
        if r_live is not None:
            return (0, ("live", r_live))
        if cap <= 1:
            return None
        one = fast_one_op(val, live)
        if one is not None:
            return (1, ("one", one))
        res = planner.plan_value(val, cap=cap, allow_3op_leaf=allow_3op)
        if res is not None:
            return (res[0], ("beam", res[1]))
        return None

    def subplan_regs(sp: tuple[Any, ...]) -> set[int]:
        kind = sp[0]
        if kind == "live":
            return {sp[1]}
        if kind == "one":
            _, (_, ra, rb) = sp
            return {ra, rb}
        # beam plans read only base_map registers (never cache_slots)
        return set()

    def emit_subplan(sp: tuple[Any, ...], acc_r: int, aux_r: int | None) -> int:
        kind = sp[0]
        if kind == "live":
            return sp[1]
        if kind == "one":
            op, ra, rb = sp[1]
            vm.emit(op, ra, rb, acc_r)
            return acc_r
        if kind == "beam":
            return emit_synth_plan(vm, sp[1], acc_r, aux_r)
        raise RuntimeError(f"Unknown subplan: {sp!r}")

    n_targets = len(targets)
    for idx, t in enumerate(targets):
        live = vm.live_values_excluding(scratch_regs)
        if t in live:
            continue
        if t in vm.produced and idx == n_targets - 1:
            continue

        # Plan 1: 1-op from any two live registers
        one = fast_one_op(t, live)
        if one is not None:
            dest = pick_dest_reg({one[1], one[2]})
            vm.emit(one[0], one[1], one[2], dest)
            continue

        # Build extra_live map (non-base live registers) for multi-hop backward beam
        extra_live = {v: r for v, r in live.items() if v not in base_map}

        # Plan 2: Direct multi-base beam (can terminate at ANY base OR live target!)
        direct = planner.plan_value(t, cap=32, extra_live=extra_live, allow_3op_leaf=True)
        best_cost = direct[0] if direct is not None else 10**9
        best_action: tuple[Any, ...] | None = ("direct_beam", direct[1]) if direct is not None else None

        if best_cost <= 1 and best_action is not None:
            dest = pick_dest_reg(set())
            emit_synth_plan(vm, best_action[1], dest, s1)
            continue

        live_items = list(live.items())

        # If cap is large (direct failed), keep sub-calls strictly bounded
        def sub_cap(budget: int) -> int:
            return min(22, budget)

        # Plan 3: Delta t = u + d or t = u - d (top 4 smallest |t - u|)
        delta_cands: list[tuple[int, int, int, str]] = []
        for u, ru in live_items:
            if t > u:
                delta_cands.append((t - u, u, ru, "+"))
            elif u > t:
                delta_cands.append((u - t, u, ru, "-"))
        delta_cands.sort(key=lambda x: x[0])
        for diff, _, ru, sgn in delta_cands[:4]:
            sp = plan_subvalue(diff, live, cap=sub_cap(best_cost - 1), allow_3op=True)
            if sp is not None and sp[0] + 1 < best_cost:
                best_cost = sp[0] + 1
                best_action = ("bin_u", sgn, ru, sp[1])

        # Plan 4: Exact multiple / exact divisor
        for u, ru in live_items:
            if u >= 2 and t % u == 0:
                sp = plan_subvalue(t // u, live, cap=sub_cap(best_cost - 1), allow_3op=True)
                if sp is not None and sp[0] + 1 < best_cost:
                    best_cost = sp[0] + 1
                    best_action = ("bin_u", "*", ru, sp[1])
            if u > t and u % t == 0:
                sp = plan_subvalue(u // t, live, cap=sub_cap(best_cost - 1), allow_3op=True)
                if sp is not None and sp[0] + 1 < best_cost:
                    best_cost = sp[0] + 1
                    best_action = ("bin_u", "/", ru, sp[1])

        # Plan 5: Near-multiple t = u * q +/- r (top 6 by bit-length score)
        if best_cost > 2:
            nm_cands: list[tuple[int, int, int, str, int]] = []
            for u, ru in live_items:
                if u >= 2 and u < t:
                    q_fl, r_fl = divmod(t, u)
                    if q_fl >= 2 and r_fl > 0:
                        sc = (0 if q_fl in live else q_fl.bit_length()) + (
                            0 if r_fl in live else r_fl.bit_length()
                        )
                        nm_cands.append((sc, ru, q_fl, "+", r_fl))
                    q_cl = q_fl + 1
                    r_cl = u - r_fl
                    if q_cl >= 2 and r_cl > 0 and u * q_cl <= vlim:
                        sc = (0 if q_cl in live else q_cl.bit_length()) + (
                            0 if r_cl in live else r_cl.bit_length()
                        )
                        nm_cands.append((sc, ru, q_cl, "-", r_cl))
            nm_cands.sort(key=lambda x: x[0])
            for _, ru, q_val, add_op, r_val in nm_cands[:6]:
                sp_q = plan_subvalue(q_val, live, cap=sub_cap(best_cost - 2), allow_3op=True)
                if sp_q is None or sp_q[0] + 2 >= best_cost:
                    continue
                sp_r = plan_subvalue(r_val, live, cap=sub_cap(best_cost - 2 - sp_q[0]), allow_3op=True)
                if sp_r is not None and sp_q[0] + sp_r[0] + 2 < best_cost:
                    best_cost = sp_q[0] + sp_r[0] + 2
                    best_action = ("near_mult", ru, sp_q[1], add_op, sp_r[1])

        # Plan 6: Shared-GCD jump t = (u / d1) * d2 (top 4 by bit-length score)
        if best_cost > 2:
            gcd_cands: list[tuple[int, int, int, int]] = []
            for u, ru in live_items:
                if u >= 2:
                    g = math.gcd(u, t)
                    if g > 1 and g != u and g != t:
                        d1 = u // g
                        d2 = t // g
                        sc = (0 if d1 in live else d1.bit_length()) + (
                            0 if d2 in live else d2.bit_length()
                        )
                        gcd_cands.append((sc, ru, d1, d2))
            gcd_cands.sort(key=lambda x: x[0])
            for _, ru, d1, d2 in gcd_cands[:4]:
                sp1 = plan_subvalue(d1, live, cap=sub_cap(best_cost - 2), allow_3op=True)
                if sp1 is None or sp1[0] + 2 >= best_cost:
                    continue
                sp2 = plan_subvalue(d2, live, cap=sub_cap(best_cost - 2 - sp1[0]), allow_3op=True)
                if sp2 is not None and sp1[0] + sp2[0] + 2 < best_cost:
                    best_cost = sp1[0] + sp2[0] + 2
                    best_action = ("gcd_jump", ru, sp1[1], sp2[1])

        # Plan 7: 2-live-target combinations (a + b, b - a, a * b) +/- diff (top 4)
        if best_cost > 2 and extra_live:
            ext_items = sorted(extra_live.items())
            m_ext = len(ext_items)
            comb_cands: list[tuple[int, str, int, int, str, int]] = []
            for i in range(m_ext):
                a, ra = ext_items[i]
                for j in range(i, m_ext):
                    b, rb = ext_items[j]
                    # a + b
                    s_ab = a + b
                    if s_ab <= vlim and s_ab != t:
                        diff = abs(t - s_ab)
                        if diff < t // 4 + 10_000:
                            comb_cands.append((diff, "+", ra, rb, "+" if t > s_ab else "-", diff))
                    # b - a
                    if b > a:
                        d_ab = b - a
                        if d_ab != t:
                            diff = abs(t - d_ab)
                            if diff < t // 4 + 10_000:
                                comb_cands.append((diff, "-", rb, ra, "+" if t > d_ab else "-", diff))
                    # a * b
                    p_ab = a * b
                    if p_ab <= vlim and p_ab != t:
                        diff = abs(t - p_ab)
                        if diff < t // 4 + 10_000:
                            comb_cands.append((diff, "*", ra, rb, "+" if t > p_ab else "-", diff))
            comb_cands.sort(key=lambda x: x[0])
            for _, cop, ra, rb, add_op, diff in comb_cands[:4]:
                sp_d = plan_subvalue(diff, live, cap=sub_cap(best_cost - 2), allow_3op=True)
                if sp_d is not None and sp_d[0] + 2 < best_cost:
                    best_cost = sp_d[0] + 2
                    best_action = ("comb2", cop, ra, rb, add_op, sp_d[1])

        if best_action is None:
            return None

        # Emit best_action cleanly without clobbering any register it reads!
        kind = best_action[0]
        if kind == "direct_beam":
            plan: SynthPlan = best_action[1]
            # Protect any extra_live register referenced by leaf
            leaf = plan[0]
            prot: set[int] = set()
            if leaf[0] == "reg":
                prot.add(leaf[1])
            elif leaf[0] == "op1":
                prot.add(leaf[2])
                prot.add(leaf[3])
            dest = pick_dest_reg(prot)
            emit_synth_plan(vm, plan, dest, s1)
        elif kind == "bin_u":
            _, op, ru, sp_rhs = best_action
            prot = {ru} | subplan_regs(sp_rhs)
            dest = pick_dest_reg(prot)
            rhs_r = emit_subplan(sp_rhs, s0, s1)
            vm.emit(op, ru, rhs_r, dest)
        elif kind == "near_mult":
            _, ru, sp_q, add_op, sp_r = best_action
            prot = {ru} | subplan_regs(sp_q) | subplan_regs(sp_r)
            dest = pick_dest_reg(prot)
            q_r = emit_subplan(sp_q, s0, s1)
            if dest != s0:
                vm.emit("*", ru, q_r, dest)
                r_r = emit_subplan(sp_r, s0, s1)
                vm.emit(add_op, dest, r_r, dest)
            else:
                # Fallback if all cache_slots were protected: s0 holds u*q, s1 holds r (no op3)
                vm.emit("*", ru, q_r, s0)
                if sp_r[0] == "beam" and sp_r[1][0][0] == "op3":
                    return None
                r_r = emit_subplan(sp_r, s1, None)
                vm.emit(add_op, s0, r_r, s0)
        elif kind == "gcd_jump":
            _, ru, sp1, sp2 = best_action
            prot = {ru} | subplan_regs(sp1) | subplan_regs(sp2)
            dest = pick_dest_reg(prot)
            d1_r = emit_subplan(sp1, s0, s1)
            if dest != s0:
                vm.emit("/", ru, d1_r, dest)
                d2_r = emit_subplan(sp2, s0, s1)
                vm.emit("*", dest, d2_r, dest)
            else:
                vm.emit("/", ru, d1_r, s0)
                if sp2[0] == "beam" and sp2[1][0][0] == "op3":
                    return None
                d2_r = emit_subplan(sp2, s1, None)
                vm.emit("*", s0, d2_r, s0)
        elif kind == "comb2":
            _, cop, ra, rb, add_op, sp_d = best_action
            prot = {ra, rb} | subplan_regs(sp_d)
            dest = pick_dest_reg(prot)
            if dest != s0:
                vm.emit(cop, ra, rb, dest)
                d_r = emit_subplan(sp_d, s0, s1)
                vm.emit(add_op, dest, d_r, dest)
            else:
                d_r = emit_subplan(sp_d, s0, s1)
                vm.emit(cop, ra, rb, s1)
                vm.emit(add_op, s1, d_r, s0)
        else:
            raise RuntimeError(f"Unknown action: {best_action!r}")

    return eliminate_dead_code(puzzle, vm.program)


# ---------------------------------------------------------------------------
# Phase 2A Portfolio Driver
# ---------------------------------------------------------------------------

def solve_puzzle_multibase_2a(
    puzzle: Puzzle,
    *,
    fast_mode: bool = False,
) -> tuple[list[Instruction] | None, str]:
    """Run Phase 2A multi-base portfolio on a single puzzle; returns (best_prog, winner_name)."""
    if not puzzle.remaining_targets:
        return [], "multibase_2a:empty"
    if puzzle.value_limit <= 64 or puzzle.registers < 10:
        return None, ""

    n_rem = len(puzzle.remaining_targets)
    max_bits = max(t.bit_length() for t in puzzle.remaining_targets)
    w_pure = 90 if fast_mode else 140
    w_hyb = 70 if fast_mode else 100

    configs: list[tuple[str, Any]] = []

    if n_rem <= 14 or max_bits <= 26:
        # Compact puzzles: low setup cost dictionaries + hybrid reuse
        configs.extend(
            [
                ("hyb_d12_ad", lambda: solve_hybrid_multibase(puzzle, dict_size=12, beam_width=w_hyb, adaptive=True, seed=7)),
                ("hyb_d16_ad", lambda: solve_hybrid_multibase(puzzle, dict_size=16, beam_width=w_hyb, adaptive=True, seed=13)),
                ("hyb_d22_ad", lambda: solve_hybrid_multibase(puzzle, dict_size=22, beam_width=w_hyb, adaptive=True, seed=29)),
                ("pure_d24_ad", lambda: solve_pure_multibase(puzzle, dict_size=24, beam_width=w_pure, use_delta=True, adaptive=True, seed=7)),
            ]
        )
    else:
        # Standard & large puzzles (28..32 targets, up to 60 bits)
        configs.extend(
            [
                ("hyb_d20_ad_s7", lambda: solve_hybrid_multibase(puzzle, dict_size=20, beam_width=w_hyb, adaptive=True, seed=7)),
                ("hyb_d26_ad_s13", lambda: solve_hybrid_multibase(puzzle, dict_size=26, beam_width=w_hyb, adaptive=True, seed=13)),
                ("hyb_d32_ad_s29", lambda: solve_hybrid_multibase(puzzle, dict_size=32, beam_width=w_hyb, adaptive=True, seed=29)),
                ("pure_d44_ad_s7", lambda: solve_pure_multibase(puzzle, dict_size=44, beam_width=w_pure, use_delta=True, adaptive=True, seed=7)),
                ("pure_d45_s19", lambda: solve_pure_multibase(puzzle, dict_size=45, beam_width=w_pure, use_delta=True, adaptive=False, seed=19)),
            ]
        )
        if not fast_mode:
            configs.extend(
                [
                    ("hyb_d34_ad_s41", lambda: solve_hybrid_multibase(puzzle, dict_size=34, beam_width=w_hyb, adaptive=True, seed=41)),
                    ("pure_d45_ad_s53", lambda: solve_pure_multibase(puzzle, dict_size=45, beam_width=w_pure, use_delta=True, adaptive=True, seed=53)),
                ]
            )

    best_prog: list[Instruction] | None = None
    best_name = ""

    for name, fn in configs:
        try:
            prog = fn()
        except Exception:
            continue
        if prog is None:
            continue
        if best_prog is not None and len(prog) >= len(best_prog):
            continue
        res = verify_program(puzzle, prog)
        if res.valid:
            best_prog = prog
            best_name = f"multibase_2a:{name}"

    return best_prog, best_name


def _worker(args: tuple[Puzzle, bool]) -> tuple[str, list[Instruction] | None, str]:
    puzzle, fast_mode = args
    prog, name = solve_puzzle_multibase_2a(puzzle, fast_mode=fast_mode)
    return puzzle.id, prog, name


def run_multibase_2a(
    puzzles_csv: Path = Path("data/puzzles.csv"),
    store_dir: Path = Path("best_solutions/scored"),
    export_csv: Path | None = Path("submissions/multibase_2a.csv"),
    *,
    update_store: bool = True,
    workers: int = 12,
    fast_mode: bool = False,
) -> dict[str, Any]:
    puzzles = load_puzzles(puzzles_csv)
    puzzle_by_id = {p.id: p for p in puzzles}
    store = SolutionStore(store_dir) if update_store else None

    t0 = time.perf_counter()
    strategy_wins: collections.Counter[str] = collections.Counter()
    status_counts: collections.Counter[str] = collections.Counter()
    total_saved = 0
    solved_2a = 0
    sum_2a = 0

    work_items = [(p, fast_mode) for p in puzzles]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results_iter = ex.map(_worker, work_items, chunksize=4)
            for idx, (pid, prog, winner) in enumerate(results_iter, start=1):
                p = puzzle_by_id[pid]
                if prog is not None:
                    solved_2a += 1
                    sum_2a += len(prog)
                    strategy_wins[winner] += 1
                    if store is not None:
                        u = store.update(p, prog, solver=winner)
                        status_counts[u.status] += 1
                        if u.status == "improved" and u.old_steps is not None and u.new_steps is not None:
                            total_saved += u.old_steps - u.new_steps
                if idx % 100 == 0 or idx == len(puzzles):
                    elapsed = time.perf_counter() - t0
                    print(
                        f"[{idx:4d}/{len(puzzles)}] elapsed={elapsed:6.1f}s | saved_vs_store={total_saved:,} | improved={status_counts['improved']}",
                        flush=True,
                    )
    else:
        for idx, (p, fm) in enumerate(work_items, start=1):
            prog, winner = solve_puzzle_multibase_2a(p, fast_mode=fm)
            if prog is not None:
                solved_2a += 1
                sum_2a += len(prog)
                strategy_wins[winner] += 1
                if store is not None:
                    u = store.update(p, prog, solver=winner)
                    status_counts[u.status] += 1
                    if u.status == "improved" and u.old_steps is not None and u.new_steps is not None:
                        total_saved += u.old_steps - u.new_steps
            if idx % 100 == 0 or idx == len(puzzles):
                elapsed = time.perf_counter() - t0
                print(
                    f"[{idx:4d}/{len(puzzles)}] elapsed={elapsed:6.1f}s | saved_vs_store={total_saved:,} | improved={status_counts['improved']}",
                    flush=True,
                )

    elapsed = time.perf_counter() - t0
    export_res = None
    if store is not None and export_csv is not None:
        export_res = store.export_submission(puzzles, export_csv)

    return {
        "puzzle_count": len(puzzles),
        "solved_by_2a": solved_2a,
        "sum_2a_raw": sum_2a,
        "elapsed_sec": round(elapsed, 2),
        "store_updates": dict(status_counts),
        "saved_vs_prev_store": total_saved,
        "strategy_wins": dict(strategy_wins.most_common()),
        "exported_valid": export_res.valid if export_res else None,
        "exported_total_steps": export_res.total_steps if export_res else None,
        "exported_max_steps": export_res.max_steps if export_res else None,
        "exported_max_bytes": export_res.max_byte_size if export_res else None,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Santa 2026 Phase 2A Multi-Base Beam Solver.")
    parser.add_argument("--puzzles", type=Path, default=Path("data/puzzles.csv"))
    parser.add_argument("--store", type=Path, default=Path("best_solutions/scored"))
    parser.add_argument("--export", type=Path, default=Path("submissions/multibase_2a.csv"))
    parser.add_argument("--no-store", action="store_true")
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1))
    args = parser.parse_args(argv)

    summary = run_multibase_2a(
        puzzles_csv=args.puzzles,
        store_dir=args.store,
        export_csv=None if args.no_store else args.export,
        update_store=not args.no_store,
        workers=args.workers,
        fast_mode=args.fast,
    )
    print("\n=== multibase_2a Summary ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
