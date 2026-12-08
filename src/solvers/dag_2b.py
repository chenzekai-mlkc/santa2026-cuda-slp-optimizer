from __future__ import annotations

import argparse
import collections
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Sequence

from ..models import Instruction, Puzzle, load_puzzles
from ..store import SolutionStore
from ..verifier import verify_program
from .multibase_2a import MultiBaseBeamPlanner, SynthPlan
from .postprocess import eliminate_dead_code
from .ssa_dag import SSADag, compile_ssa_dag

_SMALL_PRIMES = (
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47,
    53, 59, 61, 67, 71, 73, 79, 83, 89, 97,
)
_MR_BASES = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)


# ---------------------------------------------------------------------------
# Fast Exact 64-bit Factorization (Miller-Rabin + Pollard-Rho)
# ---------------------------------------------------------------------------

def is_probable_prime(n: int) -> bool:
    if n < 2:
        return False
    for p in _SMALL_PRIMES[:12]:
        if n == p:
            return True
        if n % p == 0:
            return False
    d = n - 1
    s = 0
    while (d & 1) == 0:
        d >>= 1
        s += 1
    for a in _MR_BASES:
        if a % n == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _pollard_rho(n: int) -> int:
    if (n & 1) == 0:
        return 2
    if n % 3 == 0:
        return 3
    for c in range(1, 64):
        x = 2
        y = 2
        d = 1
        # Brent-style batched gcd for speed
        steps = 0
        while d == 1 and steps < 20_000:
            q = 1
            for _ in range(32):
                x = (x * x + c) % n
                y = (y * y + c) % n
                y = (y * y + c) % n
                diff = x - y if x >= y else y - x
                if diff:
                    q = (q * diff) % n
            d = math.gcd(q, n)
            steps += 32
            if d == n:
                # Fallback single-step
                x2, y2, d2 = 2, 2, 1
                while d2 == 1:
                    x2 = (x2 * x2 + c) % n
                    y2 = (y2 * y2 + c) % n
                    y2 = (y2 * y2 + c) % n
                    d2 = math.gcd(abs(x2 - y2), n)
                d = d2
                break
        if 1 < d < n:
            return d
    return n


def factorize_int(n: int, cache: dict[int, tuple[int, ...]] | None = None) -> tuple[int, ...]:
    if n < 2:
        return ()
    if cache is not None:
        hit = cache.get(n)
        if hit is not None:
            return hit
    orig = n
    res: list[int] = []
    for p in _SMALL_PRIMES:
        while n % p == 0:
            res.append(p)
            n //= p
        if p * p > n:
            break
    if n > 1:
        stack = [n]
        while stack:
            m = stack.pop()
            if m <= 1:
                continue
            if is_probable_prime(m):
                res.append(m)
                continue
            d = _pollard_rho(m)
            if d == m:
                res.append(m)
            else:
                stack.append(d)
                stack.append(m // d)
    res.sort()
    out = tuple(res)
    if cache is not None:
        cache[orig] = out
    return out


# ---------------------------------------------------------------------------
# Hidden Common Ancestor (X) & Repeated-Factor Miner
# ---------------------------------------------------------------------------

def mine_hidden_backbones(
    puzzle: Puzzle,
    *,
    max_backbones: int = 8,
    fac_cache: dict[int, tuple[int, ...]] | None = None,
) -> list[int]:
    """Discover hidden shared intermediate integers X not directly in targets.

    Combines:
      1. Pairwise continued-fraction rational approximations t_j / t_i ≈ p / q
      2. Pairwise exact GCDs and small exact divisors
      3. Smooth-neighbor core extraction (e.g. t +/- k = c * r^2)
      4. Exact anchor refinement X = round(t_k / m_k) from largest multiplier m_k
      5. Repeated factor mining across targets
    """
    ts = sorted(puzzle.remaining_targets)
    n = len(ts)
    if n < 2:
        return []
    vlim = puzzle.value_limit
    t_set = set(ts) | set(puzzle.starting_values)

    cand_xs: set[int] = set()

    # 1. Pairwise continued-fraction rational approximations & GCDs
    for i in range(n):
        a = ts[i]
        for d in range(2, 25):
            if a % d == 0 and a // d >= 64:
                cand_xs.add(a // d)
        for j in range(i + 1, n):
            b = ts[j]
            g = math.gcd(a, b)
            if g >= 64 and g not in t_set:
                cand_xs.add(g)
            # Continued fraction convergents at two denominator caps
            for q_cap in (32, 160):
                fr = Fraction(b, a).limit_denominator(q_cap)
                pn, qd = fr.numerator, fr.denominator
                if pn > 8192 or qd > q_cap:
                    continue
                x_ls = round((a * qd + b * pn) / (qd * qd + pn * pn))
                if x_ls < 64 or x_ls > vlim:
                    continue
                r1 = abs(a - qd * x_ls)
                r2 = abs(b - pn * x_ls)
                err = max(r1, r2)
                if err <= max(2_000, x_ls // 200) and r1 < x_ls // 8 and r2 < x_ls // 8:
                    cand_xs.add(x_ls)
                    x_a = round(a / qd)
                    x_b = round(b / pn)
                    if 64 <= x_a <= vlim:
                        cand_xs.add(x_a)
                    if 64 <= x_b <= vlim:
                        cand_xs.add(x_b)

    # 2. Smooth-neighbor core extraction & repeated prime/composite factors
    prime_target_hits: collections.Counter[int] = collections.Counter()
    for t in ts:
        if t.bit_length() <= 52:
            facs = factorize_int(t, fac_cache)
            for pr in set(facs):
                if pr >= 31:
                    prime_target_hits[pr] += 1
        # Check tiny neighbors t +/- k for exact squares or very smooth numbers
        if t.bit_length() <= 38:
            for k in (-16, -15, -14, -12, -10, -8, -7, -6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 15, 16):
                v = t + k
                if 64 <= v <= vlim and v not in t_set:
                    # Quick smooth/power check: strip small primes
                    rem = v
                    for sp in (2, 3, 5, 7, 11, 13):
                        while rem % sp == 0:
                            rem //= sp
                    if rem == 1:
                        cand_xs.add(v)
                    else:
                        rt = math.isqrt(rem)
                        if rt >= 5 and rt * rt == rem:
                            cand_xs.add(v)
                            cand_xs.add(rt * rt)

    for pr, cnt in prime_target_hits.items():
        if cnt >= 3 and pr >= 64 and pr not in t_set:
            cand_xs.add(pr)

    # 3. Cluster & exact-anchor refine each candidate X
    def est_bits_cost(val: int) -> float:
        av = abs(val)
        if av == 0:
            return 0.0
        if av <= 32:
            return 1.0
        return max(1.5, av.bit_length() * 0.24 + 0.8)

    refined_clusters: list[tuple[float, int, frozenset[int]]] = []
    seen_refined_x: set[int] = set()

    for x0 in cand_xs:
        if x0 < 64 or x0 > vlim or x0 in t_set:
            continue
        # Gather initial member targets t_k ≈ m_k * x0
        members0: list[tuple[int, int]] = []
        tol_base = max(2_500, x0 // 200)
        for idx, t in enumerate(ts):
            m = round(t / x0)
            if 1 <= m <= 12_000:
                r = abs(t - m * x0)
                if r <= max(tol_base, t // 50_000) and r < x0 // 4:
                    members0.append((idx, m))
        if len(members0) < 2:
            continue

        # Exact anchor refinement: test X = round(t_k / m_k) from largest multipliers m_k
        members0.sort(key=lambda pair: -pair[1])
        anchors = {x0}
        for idx, m in members0[:4]:
            xa = round(ts[idx] / m)
            if 64 <= xa <= vlim and xa not in t_set:
                anchors.add(xa)

        best_x = x0
        best_gain = -1e9
        best_cov: frozenset[int] = frozenset()
        for xa in anchors:
            if xa in seen_refined_x:
                continue
            mems: list[tuple[int, int, int]] = []
            tol_a = max(2_500, xa // 200)
            for idx, t in enumerate(ts):
                m = round(t / xa)
                if 1 <= m <= 12_000:
                    r = t - m * xa
                    ar = abs(r)
                    if ar <= max(tol_a, t // 50_000) and ar < xa // 4:
                        mems.append((idx, m, r))
            if len(mems) < 2:
                continue

            # Estimate ops saved by creating xa once vs synthesizing each member directly
            cost_x = est_bits_cost(xa)
            direct_sum = sum(est_bits_cost(ts[idx]) for idx, _, _ in mems)
            via_x_sum = cost_x
            helpful_mems: list[int] = []
            for idx, m, r in mems:
                c_m = (0.0 if m == 1 else est_bits_cost(m) + 1.0)
                c_r = (0.0 if r == 0 else est_bits_cost(r) + 1.0)
                c_via = c_m + c_r
                c_dir = est_bits_cost(ts[idx])
                if c_via + 0.5 < c_dir:
                    via_x_sum += c_via
                    helpful_mems.append(idx)
                else:
                    via_x_sum += c_dir
            if len(helpful_mems) < 2:
                continue
            gain = direct_sum - via_x_sum
            if gain > best_gain:
                best_gain = gain
                best_x = xa
                best_cov = frozenset(helpful_mems)

        if best_gain >= 2.0 and best_x not in seen_refined_x:
            seen_refined_x.add(best_x)
            refined_clusters.append((best_gain, best_x, best_cov))

    # 4. Greedily select non-redundant high-gain backbones
    refined_clusters.sort(key=lambda item: (-item[0], item[1]))
    selected: list[int] = []
    covered_targets: set[int] = set()
    for gain, x_val, cov in refined_clusters:
        if len(selected) >= max_backbones:
            break
        new_cov = cov - covered_targets
        # Allow a backbone if it covers >= 2 new targets, OR covers >= 3 targets with huge gain
        if len(new_cov) >= 2 or (len(new_cov) >= 1 and gain >= 10.0 and len(cov) >= 3):
            selected.append(x_val)
            covered_targets |= cov

    selected.sort()
    return selected


# ---------------------------------------------------------------------------
# SSA Helpers: Dictionary Building & Plan Emission onto SSADag
# ---------------------------------------------------------------------------

def build_ssa_dictionary(
    dag: SSADag,
    dict_size: int,
    *,
    adaptive_vals: Sequence[int] | None = None,
    n_adaptive: int = 8,
    n_small: int = 8,
    max_band_cap: int = 14_000,
    seed: int = 7,
) -> dict[int, int]:
    """Populate up to ``dict_size`` diverse constants on an SSADag, returning ``val -> nid``."""
    rng = random.Random(seed)
    vlim = dag.vlim
    base_map: dict[int, int] = {}

    # 1. Include up to a third of slots from starting values (leaving room for 1 + ladder + bands)
    max_start_slots = min(dict_size, max(2, dict_size // 3))
    for i in range(dag.n_starts):
        v = dag.nodes[i].val
        if v not in base_map and len(base_map) < max_start_slots:
            base_map[v] = i

    # 2. Ensure 1 is present
    if 1 not in base_map and len(base_map) < dict_size:
        n1 = dag.get_node(1)
        if n1 is None:
            n1 = dag.add_op("/", 0, 0)
        base_map[1] = n1

    # 3. Compact small ladder
    small_ladder = (2, 3, 4, 5, 7, 11, 13, 17, 19, 23, 29, 31)
    target_small = min(dict_size, max(len(base_map), n_small))
    for t in small_ladder:
        if len(base_map) >= target_small:
            break
        if t > vlim or t in base_map:
            continue
        existing = dag.get_node(t)
        if existing is not None:
            base_map[t] = existing
            continue
        all_live = dag.val_to_node
        found: tuple[str, int, int] | None = None
        for a, na in all_live.items():
            if t > a and (t - a) in all_live:
                found = ("+", na, all_live[t - a])
                break
            if a > t and (a - t) in all_live:
                found = ("-", na, all_live[a - t])
                break
            if a > 1 and t % a == 0 and (t // a) in all_live:
                found = ("*", na, all_live[t // a])
                break
            if a > t and a % t == 0 and (a // t) in all_live:
                found = ("/", na, all_live[a // t])
                break
        if found is not None:
            nid = dag.add_op(*found)
            base_map[t] = nid

    # 4. Geometric medium-to-large diverse bands
    rem_slots = max(0, dict_size - len(base_map))
    eff_adaptive = min(n_adaptive, rem_slots // 2) if adaptive_vals else 0
    core_add = rem_slots - eff_adaptive

    max_band = min(max_band_cap, max(50, math.isqrt(vlim)))
    b1 = max(25, min(350, max_band // 10))
    b2 = max(b1 + 15, min(2200, max_band // 3))
    b3 = max(b2 + 15, max_band)

    c1 = core_add // 4
    c2 = core_add // 3
    c3 = core_add - c1 - c2
    bands = [(max(15, b1 // 4), b1, c1), (b1, b2, c2), (b2, b3, c3)]

    for lo, hi, cnt in bands:
        added = 0
        cur_lo = lo
        hi_eff = min(hi, vlim)
        if hi_eff < 2 or cnt <= 0:
            continue
        for _ in range(cnt * 6):
            if len(base_map) >= dict_size - eff_adaptive or added >= cnt:
                break
            items = list(base_map.items())
            n = len(items)
            cands: list[tuple[int, str, int, int]] = []
            seen_c: set[int] = set()
            for i in range(n):
                a, na = items[i]
                for j in range(i, n):
                    b, nb = items[j]
                    s = a + b
                    if cur_lo <= s <= hi_eff and s not in base_map and s not in seen_c:
                        seen_c.add(s)
                        cands.append((s, "+", na, nb))
                    pr = a * b
                    if cur_lo <= pr <= hi_eff and pr not in base_map and pr not in seen_c:
                        seen_c.add(pr)
                        cands.append((pr, "*", na, nb))
                    if b > a:
                        df = b - a
                        if cur_lo <= df <= hi_eff and df not in base_map and df not in seen_c:
                            seen_c.add(df)
                            cands.append((df, "-", nb, na))
                    elif a > b:
                        df = a - b
                        if cur_lo <= df <= hi_eff and df not in base_map and df not in seen_c:
                            seen_c.add(df)
                            cands.append((df, "-", na, nb))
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
            nid = dag.add_op(best[1], best[2], best[3])
            base_map[best[0]] = nid
            added += 1

    # 5. Target-adaptive slots
    if eff_adaptive > 0 and adaptive_vals:
        sample_vals = list(adaptive_vals)[:48]
        lo_ad = max(20, b1 // 2)
        hi_ad = min(vlim, max(25_000, max_band * 2))
        for _ in range(eff_adaptive):
            if len(base_map) >= dict_size:
                break
            dset = set(base_map.keys())
            items = list(base_map.items())
            n = len(items)
            cands = []
            seen_c = set()
            for i in range(n):
                a, na = items[i]
                for j in range(i, n):
                    b, nb = items[j]
                    s = a + b
                    if lo_ad <= s <= hi_ad and s not in dset and s not in seen_c:
                        seen_c.add(s)
                        cands.append((s, "+", na, nb))
                    pr = a * b
                    if lo_ad <= pr <= hi_ad and pr not in dset and pr not in seen_c:
                        seen_c.add(pr)
                        cands.append((pr, "*", na, nb))
                    if b > a:
                        df = b - a
                        if lo_ad <= df <= hi_ad and df not in dset and df not in seen_c:
                            seen_c.add(df)
                            cands.append((df, "-", nb, na))
                    elif a > b:
                        df = a - b
                        if lo_ad <= df <= hi_ad and df not in dset and df not in seen_c:
                            seen_c.add(df)
                            cands.append((df, "-", na, nb))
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
            nid = dag.add_op(best_c[1], best_c[2], best_c[3])
            base_map[best_c[0]] = nid

    return base_map


def emit_synth_plan_to_ssa(dag: SSADag, plan: SynthPlan) -> int:
    """Emit a MultiBaseBeamPlanner ``SynthPlan`` directly onto ``dag`` (returning node ID)."""
    leaf, fwd_steps = plan
    kind = leaf[0]
    if kind == "reg":
        cur = leaf[1]
    elif kind == "op1":
        _, op, na, nb = leaf
        cur = dag.add_op(op, na, nb)
    elif kind == "op2_add":
        _, op1, na, nb, nc = leaf
        t1 = dag.add_op(op1, na, nb)
        cur = dag.add_op("+", t1, nc)
    elif kind == "op2_sub":
        _, op1, na, nb, nc = leaf
        t1 = dag.add_op(op1, na, nb)
        cur = dag.add_op("-", t1, nc)
    elif kind == "op2_rsub":
        _, op1, na, nb, nc = leaf
        t1 = dag.add_op(op1, na, nb)
        cur = dag.add_op("-", nc, t1)
    elif kind == "op3":
        _, op1, na, nb, op2, nc, nd, join_op = leaf
        t1 = dag.add_op(op1, na, nb)
        t2 = dag.add_op(op2, nc, nd)
        cur = dag.add_op(join_op, t1, t2)
    else:
        raise RuntimeError(f"Unknown leaf kind in SSA emission: {leaf!r}")

    for step in fwd_steps:
        sk = step[0]
        if sk == "mul":
            cur = dag.add_op("*", cur, step[1])
        elif sk == "sq":
            cur = dag.add_op("*", cur, cur)
        elif sk == "mul_add":
            _, nm, add_op, nd = step
            t1 = dag.add_op("*", cur, nm)
            cur = dag.add_op(add_op, t1, nd)
        else:
            raise RuntimeError(f"Unknown fwd step in SSA emission: {step!r}")
    return cur


# ---------------------------------------------------------------------------
# Recursive Factor-Split & Smooth/Power Chain Synthesizer on SSADag
# ---------------------------------------------------------------------------

def _pow_op_cost(e: int) -> int:
    """Addition-chain op count to compute x^e from x (for small e)."""
    if e <= 1:
        return 0
    # Binary exponentiation upper bound (exact for e <= 14 except 15)
    return (e.bit_length() - 1) + (bin(e).count("1") - 1)


def _emit_pow_ssa(dag: SSADag, base_nid: int, e: int) -> int:
    if e == 1:
        return base_nid
    bits = bin(e)[2:]
    cur = base_nid
    for b in bits[1:]:
        cur = dag.add_op("*", cur, cur)
        if b == "1":
            cur = dag.add_op("*", cur, base_nid)
    return cur


def _balanced_factor_splits(facs: tuple[int, ...], val: int) -> list[tuple[int, int]]:
    """Return a few promising (A, B) divisor pairs with A * B == val, 2 <= A <= B."""
    if len(facs) < 2:
        return []
    counts = collections.Counter(facs)
    # 1. Power-square splits: if val = r^2 * rem, extract r^2!
    splits: set[tuple[int, int]] = set()
    sq_root = 1
    for pr, cnt in counts.items():
        if cnt >= 2:
            sq_root *= pr ** (cnt // 2)
    if sq_root >= 2:
        sq = sq_root * sq_root
        rem = val // sq
        if rem == 1:
            splits.add((sq_root, sq_root))
        else:
            splits.add((min(sq, rem), max(sq, rem)))

    # 2. Greedy balanced 2-way partition of prime factors (and prime powers)
    pp_list = sorted([pr**cnt for pr, cnt in counts.items()], reverse=True)
    if len(pp_list) >= 2:
        a, b = 1, 1
        for x in pp_list:
            if a <= b:
                a *= x
            else:
                b *= x
        if a > 1 and b > 1:
            splits.add((min(a, b), max(a, b)))

    # 3. Split off individual prime factors / prime powers (largest & smallest)
    if len(facs) >= 2:
        a, b = 1, 1
        for x in reversed(facs):
            if a <= b:
                a *= x
            else:
                b *= x
        if a > 1 and b > 1:
            splits.add((min(a, b), max(a, b)))
        # Largest prime factor split
        p_max = facs[-1]
        if 1 < p_max < val:
            other = val // p_max
            splits.add((min(p_max, other), max(p_max, other)))

    return sorted(splits)[:6]


# ---------------------------------------------------------------------------
# Phase 2B Core Solver: Hidden Backbones + Factor-Split + Prim-Steiner SSA
# ---------------------------------------------------------------------------

def solve_ssa_dag_2b(
    puzzle: Puzzle,
    *,
    base_size: int = 16,
    use_backbones: bool = True,
    use_factor_split: bool = True,
    two_phase_mixed: bool = True,
    beam_width: int = 80,
    seed: int = 7,
    fac_cache: dict[int, tuple[int, ...]] | None = None,
) -> list[Instruction] | None:
    remaining = puzzle.remaining_targets
    if not remaining:
        return []
    if not puzzle.starting_values or puzzle.value_limit < 16 or puzzle.registers < 10:
        return None

    vlim = puzzle.value_limit
    targets = sorted(remaining)
    dag = SSADag(puzzle)
    if fac_cache is None:
        fac_cache = {}

    # 1. Mine hidden common ancestors X before constructing anything
    backbones: list[int] = []
    if use_backbones and len(targets) >= 3:
        backbones = mine_hidden_backbones(puzzle, max_backbones=8, fac_cache=fac_cache)

    # 2. Build compact initial base dictionary on SSA DAG
    adaptive_seed_vals = list(targets) + list(backbones)
    base_map = build_ssa_dictionary(
        dag,
        base_size,
        adaptive_vals=adaptive_seed_vals,
        n_adaptive=min(6, max(0, base_size // 4)),
        n_small=min(8, max(4, base_size // 2)),
        seed=seed,
    )
    if len(base_map) < 2:
        return None

    planner = MultiBaseBeamPlanner(
        base_map,
        vlim,
        beam_width=beam_width,
        use_3op_leaf=True,
        max_3op_checks=10,
    )

    def fast_one_op(val: int, live: dict[int, int]) -> tuple[str, int, int] | None:
        for u, nu in live.items():
            if val > u and (val - u) in live:
                return ("+", nu, live[val - u])
            if u > val and (u - val) in live:
                return ("-", nu, live[u - val])
            if u >= 2 and val % u == 0 and (val // u) in live:
                return ("*", nu, live[val // u])
            if u > val and u % val == 0 and (u // val) in live:
                return ("/", nu, live[u // val])
        return None

    def plan_subvalue(
        val: int,
        cap: int,
        depth: int = 0,
        *,
        allow_factor: bool = False,
        skip_beam: bool = False,
    ) -> tuple[int, tuple[Any, ...]] | None:
        cap = min(cap, 22)
        if cap <= 0 or val < 1 or val > vlim:
            return None
        live = dag.val_to_node
        hit = live.get(val)
        if hit is not None:
            return (0, ("live", hit))
        if cap <= 1:
            return None
        one = fast_one_op(val, live)
        if one is not None:
            return (1, ("one", one))

        best_c = cap
        best_p: tuple[Any, ...] | None = None

        # Fast conservative bit-length prune when cap is small (cannot synthesize huge val in <= cap-1 ops from small base)
        max_b = planner.D[-1].bit_length() if planner.D else 4
        if not skip_beam and val.bit_length() > (cap - 1) * max(12, max_b + 2) + 26:
            return None

        if not skip_beam:
            bm = planner.plan_value(val, cap=best_c, allow_3op_leaf=True)
            if bm is not None and bm[0] < best_c:
                best_c = bm[0]
                best_p = ("beam", bm[1])

        # Try factor split & power shortcut ONLY when explicitly enabled (targets/backbones)
        if allow_factor and use_factor_split and depth == 0 and val >= 64 and best_c > 2 and val.bit_length() <= 54:
            facs = factorize_int(val, fac_cache)
            if len(facs) >= 2:
                counts = collections.Counter(facs)
                # 1. Exact power r^e
                g_exp = 0
                for cnt in counts.values():
                    g_exp = math.gcd(g_exp, cnt)
                if g_exp >= 2:
                    root = 1
                    for pr, cnt in counts.items():
                        root *= pr ** (cnt // g_exp)
                    pc = _pow_op_cost(g_exp)
                    if pc < best_c:
                        sp_r = plan_subvalue(root, cap=best_c - pc, depth=1, allow_factor=False)
                        if sp_r is not None and sp_r[0] + pc < best_c:
                            best_c = sp_r[0] + pc
                            best_p = ("pow", sp_r[1], g_exp)

                # 2. Square-core split: val = sq_root^2 * rem (e.g. 327184 = 143^2 * 16)
                sq_root = 1
                for pr, cnt in counts.items():
                    if cnt >= 2:
                        sq_root *= pr ** (cnt // 2)
                if sq_root >= 2 and sq_root * sq_root < val:
                    rem_v = val // (sq_root * sq_root)
                    if best_c > 2:
                        sp_s = plan_subvalue(sq_root, cap=best_c - 2, depth=1, allow_factor=False)
                        if sp_s is not None and sp_s[0] + 2 < best_c:
                            sp_rem = plan_subvalue(rem_v, cap=best_c - 2 - sp_s[0], depth=1, allow_factor=False)
                            if sp_rem is not None and sp_s[0] + sp_rem[0] + 2 < best_c:
                                best_c = sp_s[0] + sp_rem[0] + 2
                                best_p = ("mul_sub", ("pow", sp_s[1], 2), sp_rem[1])

                # 3. Balanced 2-way factor splits A * B (top 3 splits)
                for a_val, b_val in _balanced_factor_splits(facs, val)[:3]:
                    if a_val == b_val:
                        sp_a = plan_subvalue(a_val, cap=best_c - 1, depth=1, allow_factor=False)
                        if sp_a is not None and sp_a[0] + 1 < best_c:
                            best_c = sp_a[0] + 1
                            best_p = ("pow", sp_a[1], 2)
                    else:
                        sp_a = plan_subvalue(a_val, cap=best_c - 1, depth=1, allow_factor=False)
                        if sp_a is None or sp_a[0] + 1 >= best_c:
                            continue
                        sp_b = plan_subvalue(b_val, cap=best_c - 1 - sp_a[0], depth=1, allow_factor=False)
                        if sp_b is not None and sp_a[0] + sp_b[0] + 1 < best_c:
                            best_c = sp_a[0] + sp_b[0] + 1
                            best_p = ("mul_sub", sp_a[1], sp_b[1])

        return (best_c, best_p) if best_p is not None else None

    def emit_subplan(sp: tuple[Any, ...]) -> int:
        kind = sp[0]
        if kind == "live":
            return sp[1]
        if kind == "one":
            op, na, nb = sp[1]
            return dag.add_op(op, na, nb)
        if kind == "beam":
            return emit_synth_plan_to_ssa(dag, sp[1])
        if kind == "pow":
            r_nid = emit_subplan(sp[1])
            return _emit_pow_ssa(dag, r_nid, sp[2])
        if kind == "mul_sub":
            na = emit_subplan(sp[1])
            nb = emit_subplan(sp[2])
            return dag.add_op("*", na, nb)
        raise RuntimeError(f"Unknown SSA subplan: {sp!r}")

    def eval_target_from_scratch(t: int) -> tuple[int, tuple[Any, ...]] | None:
        live = dag.val_to_node
        if t in live:
            return (0, ("live", live[t]))
        one = fast_one_op(t, live)
        if one is not None:
            return (1, ("one", one))

        best_c = 24
        best_act: tuple[Any, ...] | None = None

        extra_live = {v: nid for v, nid in live.items() if v not in base_map}
        direct = planner.plan_value(t, cap=best_c, extra_live=extra_live, allow_3op_leaf=True)
        if direct is not None and direct[0] < best_c:
            best_c = direct[0]
            best_act = ("beam", direct[1])

        # Also check factor-split (+ tiny live-offset smooth neighbors!)
        if use_factor_split and best_c > 2:
            sp_f = plan_subvalue(t, cap=best_c, depth=0, allow_factor=True, skip_beam=True)
            if sp_f is not None and sp_f[0] < best_c:
                best_c = sp_f[0]
                best_act = sp_f[1]
            # Smooth neighbor check: t = v +/- d where d is a small live value (<= 64)
            if best_c > 3 and t.bit_length() <= 46:
                small_live = sorted([(v, nid) for v, nid in live.items() if 1 <= v <= 64])[:8]
                for dv, dn in small_live:
                    for cand_v, add_op in ((t - dv, "+"), (t + dv, "-")):
                        if 64 <= cand_v <= vlim:
                            # Quick filter: only factor if divisible by small primes >= 16 or square
                            rem = cand_v
                            for sp in (2, 3, 5, 7, 11, 13):
                                while rem % sp == 0:
                                    rem //= sp
                            if rem * 64 <= cand_v or (rem >= 4 and math.isqrt(rem) ** 2 == rem):
                                sp_v = plan_subvalue(cand_v, cap=best_c - 1, depth=0, allow_factor=True)
                                if sp_v is not None and sp_v[0] + 1 < best_c:
                                    best_c = sp_v[0] + 1
                                    best_act = ("bin_sub", add_op, sp_v[1], ("live", dn))

        # Check all current live nodes for delta, exact mul/div, near_mult, gcd_jump
        best_c, best_act = eval_target_against_nodes(t, list(live.items()), best_c, best_act)
        return (best_c, best_act) if best_act is not None else None

    def eval_target_against_nodes(
        t: int,
        new_items: Sequence[tuple[int, int]],
        best_c: int,
        best_act: tuple[Any, ...] | None,
        *,
        is_incremental: bool = False,
    ) -> tuple[int, tuple[Any, ...] | None]:
        live = dag.val_to_node
        if t in live:
            return (0, ("live", live[t]))
        if best_c <= 1:
            return best_c, best_act

        t_bl = t.bit_length()
        max_deltas = 2 if is_incremental else 4
        max_nm = 3 if is_incremental else 6
        max_gcd = 2 if is_incremental else 4
        max_comb = 2 if is_incremental else 4

        # 1-op check involving any u in new_items
        for u, nu in new_items:
            if t > u and (t - u) in live:
                return (1, ("one", ("+", nu, live[t - u])))
            if u > t and (u - t) in live:
                return (1, ("one", ("-", nu, live[u - t])))
            if u >= 2 and t % u == 0 and (t // u) in live:
                return (1, ("one", ("*", nu, live[t // u])))
            if u > t and u % t == 0 and (u // t) in live:
                return (1, ("one", ("/", nu, live[u // t])))

        # Delta (top smallest |t - u| that are actually smaller than t!)
        deltas: list[tuple[int, int, str]] = []
        for u, nu in new_items:
            if t > u:
                d = t - u
                if d.bit_length() + 2 < t_bl or d <= 10_000:
                    deltas.append((d, nu, "+"))
            elif u > t:
                d = u - t
                if d.bit_length() + 2 < t_bl or d <= 10_000:
                    deltas.append((d, nu, "-"))
        deltas.sort(key=lambda x: x[0])
        for diff, nu, sgn in deltas[:max_deltas]:
            sp = plan_subvalue(diff, cap=best_c - 1)
            if sp is not None and sp[0] + 1 < best_c:
                best_c = sp[0] + 1
                best_act = ("bin_u", sgn, nu, sp[1])

        # Exact multiple / divisor (allow factor-splitting on quotients — huge on multiplicative!)
        for u, nu in new_items:
            if u >= 2 and t % u == 0:
                sp = plan_subvalue(t // u, cap=best_c - 1, allow_factor=True)
                if sp is not None and sp[0] + 1 < best_c:
                    best_c = sp[0] + 1
                    best_act = ("bin_u", "*", nu, sp[1])
            if u > t and u % t == 0:
                sp = plan_subvalue(u // t, cap=best_c - 1, allow_factor=True)
                if sp is not None and sp[0] + 1 < best_c:
                    best_c = sp[0] + 1
                    best_act = ("bin_u", "/", nu, sp[1])

        # Near-multiple t = u * q +/- r AND factored (u * q1 +/- r1) * g when g = gcd(q, r) > 1
        if best_c > 2:
            nm_cands: list[tuple[int, int, int, str, int]] = []
            fnm_cands: list[tuple[int, int, int, str, int, int]] = []
            for u, nu in new_items:
                if u >= 2 and u < t:
                    q_fl, r_fl = divmod(t, u)
                    if q_fl >= 2 and r_fl > 0:
                        sc = (0 if q_fl in live else q_fl.bit_length()) + (
                            0 if r_fl in live else r_fl.bit_length()
                        )
                        if sc + 4 < t_bl:
                            nm_cands.append((sc, nu, q_fl, "+", r_fl))
                        g = math.gcd(q_fl, r_fl)
                        if g > 1:
                            q1, r1 = q_fl // g, r_fl // g
                            sc_f = (
                                (0 if q1 == 1 or q1 in live else q1.bit_length())
                                + (0 if r1 in live else r1.bit_length())
                                + (0 if g in live else g.bit_length())
                                + (0 if q1 == 1 else 2)
                            )
                            if sc_f + 4 < t_bl:
                                fnm_cands.append((sc_f, nu, q1, "+", r1, g))
                    q_cl = q_fl + 1
                    r_cl = u - r_fl
                    if q_cl >= 2 and r_cl > 0:
                        if u * q_cl <= vlim:
                            sc = (0 if q_cl in live else q_cl.bit_length()) + (
                                0 if r_cl in live else r_cl.bit_length()
                            )
                            if sc + 4 < t_bl:
                                nm_cands.append((sc, nu, q_cl, "-", r_cl))
                        g = math.gcd(q_cl, r_cl)
                        if g > 1:
                            q1, r1 = q_cl // g, r_cl // g
                            if u * q1 <= vlim:
                                sc_f = (
                                    (0 if q1 == 1 or q1 in live else q1.bit_length())
                                    + (0 if r1 in live else r1.bit_length())
                                    + (0 if g in live else g.bit_length())
                                    + (0 if q1 == 1 else 2)
                                )
                                if sc_f + 4 < t_bl:
                                    fnm_cands.append((sc_f, nu, q1, "-", r1, g))
            nm_cands.sort(key=lambda x: x[0])
            for _, nu, q_val, add_op, r_val in nm_cands[:max_nm]:
                sp_q = plan_subvalue(q_val, cap=best_c - 2, allow_factor=True)
                if sp_q is None or sp_q[0] + 2 >= best_c:
                    continue
                sp_r = plan_subvalue(r_val, cap=best_c - 2 - sp_q[0], allow_factor=(r_val.bit_length() <= 24))
                if sp_r is not None and sp_q[0] + sp_r[0] + 2 < best_c:
                    best_c = sp_q[0] + sp_r[0] + 2
                    best_act = ("near_mult", nu, sp_q[1], add_op, sp_r[1])
            fnm_cands.sort(key=lambda x: x[0])
            for _, nu, q1, add_op, r1, g_val in fnm_cands[:max_nm]:
                base_ops = 2 if q1 == 1 else 3
                if base_ops >= best_c:
                    continue
                sp_g = plan_subvalue(g_val, cap=best_c - base_ops, allow_factor=True)
                if sp_g is None or sp_g[0] + base_ops >= best_c:
                    continue
                if q1 == 1:
                    sp_r1 = plan_subvalue(r1, cap=best_c - 2 - sp_g[0], allow_factor=(r1.bit_length() <= 24))
                    if sp_r1 is not None and sp_g[0] + sp_r1[0] + 2 < best_c:
                        best_c = sp_g[0] + sp_r1[0] + 2
                        best_act = ("fac_near_mult1", nu, add_op, sp_r1[1], sp_g[1])
                else:
                    sp_q1 = plan_subvalue(q1, cap=best_c - 3 - sp_g[0], allow_factor=True)
                    if sp_q1 is None or sp_g[0] + sp_q1[0] + 3 >= best_c:
                        continue
                    sp_r1 = plan_subvalue(r1, cap=best_c - 3 - sp_g[0] - sp_q1[0], allow_factor=(r1.bit_length() <= 24))
                    if sp_r1 is not None and sp_g[0] + sp_q1[0] + sp_r1[0] + 3 < best_c:
                        best_c = sp_g[0] + sp_q1[0] + sp_r1[0] + 3
                        best_act = ("fac_near_mult2", nu, sp_q1[1], add_op, sp_r1[1], sp_g[1])

        # Shared-GCD jump t = (u / d1) * d2
        if best_c > 2:
            gcd_cands: list[tuple[int, int, int, int]] = []
            for u, nu in new_items:
                if u >= 2:
                    g = math.gcd(u, t)
                    if g > 1 and g != u and g != t:
                        d1, d2 = u // g, t // g
                        sc = (0 if d1 in live else d1.bit_length()) + (
                            0 if d2 in live else d2.bit_length()
                        )
                        if sc + 4 < t_bl:
                            gcd_cands.append((sc, nu, d1, d2))
            gcd_cands.sort(key=lambda x: x[0])
            for _, nu, d1, d2 in gcd_cands[:max_gcd]:
                sp1 = plan_subvalue(d1, cap=best_c - 2)
                if sp1 is None or sp1[0] + 2 >= best_c:
                    continue
                sp2 = plan_subvalue(d2, cap=best_c - 2 - sp1[0])
                if sp2 is not None and sp1[0] + sp2[0] + 2 < best_c:
                    best_c = sp1[0] + sp2[0] + 2
                    best_act = ("gcd_jump", nu, sp1[1], sp2[1])

        # 2-node combinations (u + v, |u - v|, u * v) +/- diff for u in new_items and v in non-base live
        if best_c > 2:
            non_base = [(v, nv) for v, nv in live.items() if v not in base_map]
            new_non_base = [(u, nu) for u, nu in new_items if u not in base_map]
            if new_non_base and non_base:
                comb_cands: list[tuple[int, str, int, int, str, int]] = []
                for u, nu in new_non_base:
                    for v, nv in non_base:
                        s_uv = u + v
                        if s_uv <= vlim and s_uv != t:
                            diff = abs(t - s_uv)
                            if diff.bit_length() + 6 < t_bl:
                                comb_cands.append((diff, "+", nu, nv, "+" if t > s_uv else "-", diff))
                        if u != v:
                            hi_v, hi_n, lo_v, lo_n = (u, nu, v, nv) if u > v else (v, nv, u, nu)
                            d_uv = hi_v - lo_v
                            if d_uv != t:
                                diff = abs(t - d_uv)
                                if diff.bit_length() + 6 < t_bl:
                                    comb_cands.append((diff, "-", hi_n, lo_n, "+" if t > d_uv else "-", diff))
                        p_uv = u * v
                        if p_uv <= vlim and p_uv != t:
                            diff = abs(t - p_uv)
                            if diff.bit_length() + 6 < t_bl:
                                comb_cands.append((diff, "*", nu, nv, "+" if t > p_uv else "-", diff))
                comb_cands.sort(key=lambda x: x[0])
                for _, cop, na, nb, add_op, diff in comb_cands[:max_comb]:
                    sp_d = plan_subvalue(diff, cap=best_c - 2)
                    if sp_d is not None and sp_d[0] + 2 < best_c:
                        best_c = sp_d[0] + 2
                        best_act = ("comb2", cop, na, nb, add_op, sp_d[1])

        return best_c, best_act

    def emit_action(act: tuple[Any, ...]) -> int:
        kind = act[0]
        if kind in ("live", "one", "beam", "pow", "mul_sub"):
            return emit_subplan(act)
        if kind == "bin_sub":
            _, op, sp1, sp2 = act
            n1 = emit_subplan(sp1)
            n2 = emit_subplan(sp2)
            return dag.add_op(op, n1, n2)
        if kind == "bin_u":
            _, op, nu, sp_rhs = act
            nr = emit_subplan(sp_rhs)
            return dag.add_op(op, nu, nr)
        if kind == "near_mult":
            _, nu, sp_q, add_op, sp_r = act
            nq = emit_subplan(sp_q)
            n_prod = dag.add_op("*", nu, nq)
            nr = emit_subplan(sp_r)
            return dag.add_op(add_op, n_prod, nr)
        if kind == "fac_near_mult1":
            _, nu, add_op, sp_r1, sp_g = act
            nr1 = emit_subplan(sp_r1)
            n_mid = dag.add_op(add_op, nu, nr1)
            ng = emit_subplan(sp_g)
            return dag.add_op("*", n_mid, ng)
        if kind == "fac_near_mult2":
            _, nu, sp_q1, add_op, sp_r1, sp_g = act
            nq1 = emit_subplan(sp_q1)
            n_prod = dag.add_op("*", nu, nq1)
            nr1 = emit_subplan(sp_r1)
            n_mid = dag.add_op(add_op, n_prod, nr1)
            ng = emit_subplan(sp_g)
            return dag.add_op("*", n_mid, ng)
        if kind == "gcd_jump":
            _, nu, sp1, sp2 = act
            n1 = emit_subplan(sp1)
            ng = dag.add_op("/", nu, n1)
            n2 = emit_subplan(sp2)
            return dag.add_op("*", ng, n2)
        if kind == "comb2":
            _, cop, na, nb, add_op, sp_d = act
            nc = dag.add_op(cop, na, nb)
            nd = emit_subplan(sp_d)
            return dag.add_op(add_op, nc, nd)
        raise RuntimeError(f"Unknown SSA action: {act!r}")

    # 3. Synthesize mined hidden backbones X in ascending order first!
    # (Any backbone that doesn't end up used by targets is auto-deleted by prune_to_targets!)
    for x_val in backbones:
        if x_val in dag.val_to_node:
            continue
        res_x = eval_target_from_scratch(x_val)
        if res_x is not None:
            emit_action(res_x[1])

    # 4. Prim-style Greedy Cheapest-Next target synthesis with optional Two-Phase Mixed expansion
    pending = set(targets) - set(dag.val_to_node.keys())
    best_for: dict[int, tuple[int, tuple[Any, ...]]] = {}
    for t in sorted(pending):
        ev = eval_target_from_scratch(t)
        if ev is not None:
            best_for[t] = ev

    expanded_mixed = False

    while pending:
        # Remove any targets serendipitously hit by intermediate nodes
        hit_now = [t for t in pending if t in dag.val_to_node]
        for t in hit_now:
            pending.remove(t)
            best_for.pop(t, None)
        if not pending:
            break

        # Pick cheapest pending target (ties broken by smaller value)
        avail = [(best_for[t][0], t) for t in pending if t in best_for]
        if not avail:
            # Fallback: try expanding dictionary once if not yet expanded
            if not expanded_mixed and len(base_map) < 38:
                expanded_mixed = True
                rem_sorted = sorted(pending)
                deltas = [rem_sorted[i] - rem_sorted[i - 1] for i in range(1, len(rem_sorted))]
                base_map = build_ssa_dictionary(
                    dag,
                    min(40, puzzle.registers - 6),
                    adaptive_vals=rem_sorted + deltas[:16],
                    n_adaptive=10,
                    n_small=8,
                    seed=seed + 101,
                )
                planner = MultiBaseBeamPlanner(base_map, vlim, beam_width=max(beam_width, 100), use_3op_leaf=True)
                for t in rem_sorted:
                    ev = eval_target_from_scratch(t)
                    if ev is not None:
                        best_for[t] = ev
                continue
            return None

        min_cost, t_star = min(avail)

        # Two-Phase Mixed Switch: once cheap DAG targets are exhausted and >= 7 expensive high-bit
        # targets remain (typical of mixed puzzles' independent tail), expand dictionary for them.
        high_bit_pending = sum(1 for t in pending if t.bit_length() >= 52)
        if (
            two_phase_mixed
            and not expanded_mixed
            and min_cost >= 8
            and high_bit_pending >= 7
            and len(base_map) < 34
        ):
            expanded_mixed = True
            rem_sorted = sorted(pending)
            deltas = [rem_sorted[i] - rem_sorted[i - 1] for i in range(1, len(rem_sorted))]
            base_map = build_ssa_dictionary(
                dag,
                min(40, puzzle.registers - 6),
                adaptive_vals=rem_sorted + deltas[:16],
                n_adaptive=10,
                n_small=8,
                seed=seed + 101,
            )
            planner = MultiBaseBeamPlanner(
                base_map,
                vlim,
                beam_width=max(beam_width, 110),
                use_3op_leaf=True,
            )
            # Re-evaluate remaining targets with the upgraded dictionary
            for t in rem_sorted:
                ev = eval_target_from_scratch(t)
                if ev is not None:
                    best_for[t] = ev
            # Re-select cheapest target after expansion
            avail = [(best_for[t][0], t) for t in pending if t in best_for]
            if not avail:
                return None
            min_cost, t_star = min(avail)

        prev_node_count = len(dag.nodes)
        emit_action(best_for[t_star][1])
        pending.discard(t_star)
        best_for.pop(t_star, None)

        # Collect newly added SSA nodes for incremental O(n) updates!
        new_nodes = [(dag.nodes[i].val, i) for i in range(prev_node_count, len(dag.nodes))]
        # Keep t_star and any large/useful intermediates (cap at 6 to stay fast)
        if len(new_nodes) > 6:
            new_nodes = new_nodes[-6:]

        # Incrementally update remaining pending targets against new_nodes
        for t in list(pending):
            if t in dag.val_to_node:
                pending.discard(t)
                best_for.pop(t, None)
                continue
            cur_c, cur_act = best_for.get(t, (24, None))
            nc, nact = eval_target_against_nodes(t, new_nodes, cur_c, cur_act, is_incremental=True)
            if nact is not None and nc < cur_c:
                best_for[t] = (nc, nact)

    # 5. Compile SSA DAG -> 48 physical registers (try low-pressure reorder & original order, keep shorter)
    best_prog: list[Instruction] | None = None
    for reorder_flag in (True, False):
        prog = compile_ssa_dag(dag, reorder=reorder_flag)
        if prog is not None:
            prog = eliminate_dead_code(puzzle, prog)
            if best_prog is None or len(prog) < len(best_prog):
                best_prog = prog
    return best_prog


# ---------------------------------------------------------------------------
# Phase 2B Portfolio Driver
# ---------------------------------------------------------------------------

def solve_puzzle_dag_2b(
    puzzle: Puzzle,
    *,
    fast_mode: bool = False,
) -> tuple[list[Instruction] | None, str]:
    if not puzzle.remaining_targets:
        return [], "dag_2b:empty"
    if puzzle.value_limit <= 64 or puzzle.registers < 10:
        return None, ""

    fac_cache: dict[int, tuple[int, ...]] = {}
    n_rem = len(puzzle.remaining_targets)
    max_bits = max(t.bit_length() for t in puzzle.remaining_targets)
    max_start = max(puzzle.starting_values) if puzzle.starting_values else 0
    is_independent = (max_start >= 80) and (
        math.log10(max(puzzle.remaining_targets) / max(1, min(puzzle.remaining_targets))) < 1.25
    )

    w = 50 if fast_mode else 90
    configs: list[tuple[str, Any]] = []

    if is_independent:
        if fast_mode:
            return None, ""
        # Independent puzzles: clean SSA 2A + wider multi-seed
        configs.extend(
            [
                ("ssa_ind_b38_s31", lambda: solve_ssa_dag_2b(puzzle, base_size=38, use_backbones=False, use_factor_split=False, two_phase_mixed=False, beam_width=w + 40, seed=31, fac_cache=fac_cache)),
                ("ssa_ind_b42_s73", lambda: solve_ssa_dag_2b(puzzle, base_size=42, use_backbones=False, use_factor_split=False, two_phase_mixed=False, beam_width=w + 40, seed=73, fac_cache=fac_cache)),
            ]
        )
    elif n_rem <= 14 or max_bits <= 26:
        # Medium structured puzzles (e.g. practice_0006, practice_0024, scored_0009)
        configs.extend(
            [
                ("ssa_med_b8_bb_fac", lambda: solve_ssa_dag_2b(puzzle, base_size=8, use_backbones=True, use_factor_split=True, two_phase_mixed=False, beam_width=w, seed=7, fac_cache=fac_cache)),
                ("ssa_med_b14_bb_fac", lambda: solve_ssa_dag_2b(puzzle, base_size=14, use_backbones=True, use_factor_split=True, two_phase_mixed=False, beam_width=w, seed=13, fac_cache=fac_cache)),
            ]
        )
    else:
        # Large structured DAG puzzles (shared / multiplicative / mixed)
        configs.extend(
            [
                ("ssa_b18_bb_fac_2p", lambda: solve_ssa_dag_2b(puzzle, base_size=18, use_backbones=True, use_factor_split=True, two_phase_mixed=True, beam_width=w, seed=7, fac_cache=fac_cache)),
                ("ssa_b26_bb_fac_2p", lambda: solve_ssa_dag_2b(puzzle, base_size=26, use_backbones=True, use_factor_split=True, two_phase_mixed=True, beam_width=w, seed=29, fac_cache=fac_cache)),
            ]
        )
        if not fast_mode:
            configs.extend(
                [
                    ("ssa_b12_bb_fac_2p", lambda: solve_ssa_dag_2b(puzzle, base_size=12, use_backbones=True, use_factor_split=True, two_phase_mixed=True, beam_width=w, seed=13, fac_cache=fac_cache)),
                    ("ssa_b20_nobb_fac", lambda: solve_ssa_dag_2b(puzzle, base_size=20, use_backbones=False, use_factor_split=True, two_phase_mixed=True, beam_width=w, seed=41, fac_cache=fac_cache)),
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
            best_name = f"dag_2b:{name}"

    return best_prog, best_name


def _worker(args: tuple[Puzzle, bool]) -> tuple[str, list[Instruction] | None, str]:
    puzzle, fast_mode = args
    prog, name = solve_puzzle_dag_2b(puzzle, fast_mode=fast_mode)
    return puzzle.id, prog, name


def run_dag_2b(
    puzzles_csv: Path = Path("data/puzzles.csv"),
    store_dir: Path = Path("best_solutions/scored"),
    export_csv: Path | None = Path("submissions/dag_2b.csv"),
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
    solved_2b = 0

    work_items = [(p, fast_mode) for p in puzzles]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results_iter = ex.map(_worker, work_items, chunksize=4)
            for idx, (pid, prog, winner) in enumerate(results_iter, start=1):
                p = puzzle_by_id[pid]
                if prog is not None:
                    solved_2b += 1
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
            prog, winner = solve_puzzle_dag_2b(p, fast_mode=fm)
            if prog is not None:
                solved_2b += 1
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
        "solved_by_2b": solved_2b,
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
    parser = argparse.ArgumentParser(description="Run Santa 2026 Phase 2B Hidden-DAG & SSA Solver.")
    parser.add_argument("--puzzles", type=Path, default=Path("data/puzzles.csv"))
    parser.add_argument("--store", type=Path, default=Path("best_solutions/scored"))
    parser.add_argument("--export", type=Path, default=Path("submissions/dag_2b.csv"))
    parser.add_argument("--no-store", action="store_true")
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1))
    args = parser.parse_args(argv)

    summary = run_dag_2b(
        puzzles_csv=args.puzzles,
        store_dir=args.store,
        export_csv=None if args.no_store else args.export,
        update_store=not args.no_store,
        workers=args.workers,
        fast_mode=args.fast,
    )
    print("\n=== dag_2b Summary ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
