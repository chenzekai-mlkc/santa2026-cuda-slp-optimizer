from __future__ import annotations

import argparse
import collections
from concurrent.futures import ProcessPoolExecutor, as_completed
import math
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..eda import extract_features
from ..models import Instruction, Puzzle, load_puzzles
from ..store import SolutionStore
from ..verifier import verify_program
from .beam_mitm_4a import (
    backward_beam_mitm_4a,
    build_mod_matrix,
    build_s01_bloom,
    emit_beam_plan_4a,
    emit_eid_4a,
    get_eligible_4a,
    pick_v_and_core_interleaved,
    reorder_dag_low_pressure,
    search_unified_S_fast,
    warmup_numba_4a,
)
from .dag_2b import (
    _balanced_factor_splits,
    _emit_pow_ssa,
    build_ssa_dictionary,
    emit_synth_plan_to_ssa,
    factorize_int,
)
from .multibase_2a import MultiBaseBeamPlanner
from .numba_gated_3b import (
    _INT64_SAFE_LIMIT,
    build_unified_S,
    build_vp_tables,
    compile_best_ssa,
    prune_dag_excluding,
    reachable_op_count,
    ripup_internal_nodes,
    search_vp_numba,
)
from .ssa_dag import SSADag

STRUCTURED_FAMILIES = frozenset(
    {"shared_dag", "multiplicative_or_dense_dag", "mixed_dag"}
)


# ---------------------------------------------------------------------------
# Stage 1: Exact All-Convergent CF Rational Backbone Miner
# ---------------------------------------------------------------------------

def _cf_convergents(num: int, den: int, max_den: int = 512):
    p0, p1 = 0, 1
    q0, q1 = 1, 0
    a, b = num, den
    while b:
        q_step, r = divmod(a, b)
        p2 = q_step * p1 + p0
        q2 = q_step * q1 + q0
        if q2 > max_den:
            break
        yield p2, q2
        p0, p1 = p1, p2
        q0, q1 = q1, q2
        a, b = b, r


def _all_divisors_from_factors(facs: tuple[int, ...], max_divs: int = 128) -> list[int]:
    if not facs:
        return [1]
    cnt = collections.Counter(facs)
    divs = [1]
    for p, e in sorted(cnt.items()):
        nxt = []
        pe = 1
        for _ in range(e + 1):
            for d in divs:
                nxt.append(d * pe)
                if len(nxt) >= max_divs * 6:
                    break
            pe *= p
            if len(nxt) >= max_divs * 6:
                break
        divs = nxt
    divs = sorted(set(divs))
    if len(divs) > max_divs:
        # Keep smallest, balanced middle (closest to sqrt), and largest divisors.
        third = max_divs // 3
        mid_start = max(third, (len(divs) - third) // 2)
        divs = sorted(set(divs[:third] + divs[mid_start : mid_start + third] + divs[-third:]))
    return divs


def _bin_chain_steps(r: int) -> list[int]:
    """Exact sequence of values produced by shift-add doubling (2v, 2v+1) for integer r."""
    if r < 4:
        return []
    bits = bin(r)[2:]
    steps: list[int] = []
    cur = 0
    for b in bits:
        cur *= 2
        if cur >= 2:
            steps.append(cur)
        if b == "1":
            cur += 1
            if cur >= 2:
                steps.append(cur)
    return steps


def mine_cf_backbones_v2(
    puzzle: Puzzle,
    *,
    fac_cache: dict[int, tuple[int, ...]] | None = None,
    max_den: int = 512,
) -> list[tuple[int, list[tuple[int, int, int, int, int]]]]:
    """Discover tight rational-multiple hidden backbones X via ALL CF convergents + shifted GCD."""
    ts = sorted(puzzle.remaining_targets)
    n = len(ts)
    if n < 2:
        return []
    vlim = puzzle.value_limit
    starts = list(puzzle.starting_values)

    raw_xs: list[tuple[int, int]] = []

    for i in range(n):
        ti = ts[i]
        if ti < 500:
            continue
        for j in range(i + 1, n):
            tj = ts[j]
            best_sc = -1
            best_x = 0
            for a, b in _cf_convergents(tj, ti, max_den=max_den):
                if b == 0 or a > 200_000:
                    continue
                if a == 1 and b == 1:
                    continue
                x = round((b * ti + a * tj) / (b * b + a * a))
                if x < 500 or x > vlim:
                    continue
                e1 = ti - b * x
                e2 = tj - a * x
                d1 = round(e1 / b) if b >= 2 else 0
                r1 = e1 - b * d1
                d2 = round(e2 / a) if a >= 2 else 0
                r2 = e2 - a * d2
                eff1 = min(abs(e1), abs(d1) * 4 + abs(r1))
                eff2 = min(abs(e2), abs(d2) * 4 + abs(r2))
                tol = min(6_000, max(32, x // 500))
                if eff1 <= tol and eff2 <= tol and abs(e1) < x // 10 and abs(e2) < x // 10:
                    sc = x.bit_length() - (
                        a.bit_length()
                        + b.bit_length()
                        + (0 if eff1 == 0 else eff1.bit_length())
                        + (0 if eff2 == 0 else eff2.bit_length())
                    )
                    if sc >= 8 and sc > best_sc:
                        best_sc = sc
                        best_x = x
            if best_x > 0:
                raw_xs.append((best_sc, best_x))

    # Shifted pairwise GCDs among targets
    shifts = sorted(set([0, 1, -1, 2, -2, 3, -3, 4, -4] + starts[:5] + [-s for s in starts[:5]]))
    for i in range(n):
        ti = ts[i]
        if ti < 10_000:
            continue
        for j in range(i + 1, n):
            tj = ts[j]
            min_g = max(2_000, math.isqrt(ti) // 2)
            best_g = 0
            for sa in shifts:
                va = ti + sa
                if va < min_g:
                    continue
                for sb in shifts:
                    vb = tj + sb
                    if vb < min_g:
                        continue
                    g = math.gcd(va, vb)
                    if g >= min_g and g < ti and g > best_g:
                        best_g = g
            if best_g >= min_g and best_g <= vlim:
                raw_xs.append((best_g.bit_length(), best_g))

    raw_xs.sort(key=lambda kv: (-kv[0], -kv[1]))
    clusters: list[int] = []
    for _, x in raw_xs:
        if any(abs(x - cx) <= max(4_000, min(x, cx) // 2_000) for cx in clusters):
            continue
        clusters.append(x)
        if len(clusters) >= 40:
            break

    refined: list[tuple[int, list[tuple[int, int, int, int, int]]]] = []
    for x0 in clusters:
        mems0: list[tuple[int, int]] = []
        for idx, t in enumerate(ts):
            if t < x0 * 0.9:
                continue
            m = round(t / x0)
            if 1 <= m <= 500_000:
                r = t - m * x0
                di = round(r / m) if m >= 2 else 0
                do = r - m * di
                eff = min(abs(r), abs(di) * 4 + abs(do))
                if eff <= min(6_000, max(48, x0 // 400)) and abs(r) < x0 // 6 and abs(di) <= 5_000:
                    mems0.append((idx, m))
        if len(mems0) < 2:
            continue

        cands_x = {x0}
        for idx, m in mems0[:8]:
            xc = round(ts[idx] / m)
            if 500 <= xc <= vlim:
                cands_x.add(xc)
        best_x = x0
        best_err = 10**30
        for xc in cands_x:
            err = 0
            for idx, m in mems0:
                r = ts[idx] - m * xc
                di = round(r / m) if m >= 2 else 0
                do = r - m * di
                err += min(abs(r), abs(di) * 2 + abs(do))
            if err < best_err:
                best_err = err
                best_x = xc

        final_mems = []
        for idx, m in mems0:
            r = ts[idx] - m * best_x
            di = round(r / m) if m >= 2 else 0
            do = r - m * di
            final_mems.append((idx, m, r, di, do))
        refined.append((best_x, final_mems))

    refined.sort(key=lambda z: (-len(z[1]), -z[0]))
    uniq: list[tuple[int, list[tuple[int, int, int, int, int]]]] = []
    for x, mems in refined:
        if any(abs(x - ux) <= max(4_000, min(x, ux) // 2_000) for ux, _ in uniq):
            continue
        uniq.append((x, mems))
    return uniq


# ---------------------------------------------------------------------------
# Stage 2: Exact Multi-Scale MDL L1-Root, L2-Product & Clean Spine Miner
# ---------------------------------------------------------------------------

def _est_val_cost(v: int, starts_set: set[int]) -> float:
    av = abs(v)
    if av == 0:
        return 0.0
    if av in starts_set or av <= 2:
        return 0.5
    if av <= 32:
        return 1.2
    return 1.0 + 0.28 * av.bit_length()


def _explain_target_with_prod(
    t: int,
    pr: int,
    starts_set: set[int],
    fac_cache: dict[int, tuple[int, ...]],
) -> tuple[float, int, int, int, int, int] | None:
    """Return ``(cost, m1, m2, d0, d1, d2)`` for ``t = m2 * (m1 * (pr + d0) + d1) + d2``."""
    if pr < 1_000 or t < pr * 0.9:
        return None
    m = round(t / pr)
    if m < 1 or m > 20_000_000:
        return None
    r = t - m * pr
    ar = abs(r)

    best: tuple[float, int, int, int, int, int] | None = None
    max_off = min(20_000, max(128, pr // 150))

    if ar <= max_off:
        c_m = 0.0 if m == 1 else (1.0 + _est_val_cost(m, starts_set))
        c_r = 0.0 if r == 0 else (1.0 + _est_val_cost(r, starts_set))
        best = (c_m + c_r, m, 1, 0, r, 0)

    if m >= 2:
        d0 = round(r / m)
        d1 = r - m * d0
        if abs(d0) <= min(5_000, max(64, pr // 300)) and abs(d1) <= min(6_000, max(64, m // 2)):
            c_m = 1.0 + _est_val_cost(m, starts_set)
            c_0 = 0.0 if d0 == 0 else (1.0 + _est_val_cost(d0, starts_set))
            c_1 = 0.0 if d1 == 0 else (1.0 + _est_val_cost(d1, starts_set))
            cand = (c_m + c_0 + c_1, m, 1, d0, d1, 0)
            if best is None or cand[0] < best[0]:
                best = cand

    if m >= 60 and (best is None or best[0] > 4.5) and ar <= m * 4_000:
        facs = factorize_int(m, fac_cache)
        if len(facs) >= 2:
            divs = _all_divisors_from_factors(facs, max_divs=96)
            for m2 in divs:
                if m2 < 3 or m2 == m:
                    continue
                m1 = m // m2
                if m1 < 2:
                    continue
                r1 = round(r / m2)
                d2 = r - m2 * r1
                if abs(d2) > min(4_000, max(64, m2 // 2)):
                    continue
                if abs(r1) <= min(5_000, max(64, pr // 300)):
                    c_m12 = (
                        _est_val_cost(m1, starts_set)
                        if m1 == m2
                        else (_est_val_cost(m1, starts_set) + _est_val_cost(m2, starts_set)) * 0.75
                    )
                    c = (
                        2.0
                        + c_m12
                        + (0.0 if r1 == 0 else 1.0 + 0.75 * _est_val_cost(r1, starts_set))
                        + (0.0 if d2 == 0 else 1.0 + 0.75 * _est_val_cost(d2, starts_set))
                    )
                    cand = (c, m1, m2, 0, r1, d2)
                    if best is None or cand[0] < best[0]:
                        best = cand
                d0 = round(r1 / m1)
                d1 = r1 - m1 * d0
                if abs(d0) <= 3_000 and abs(d1) <= min(4_000, max(64, m1 // 2)):
                    c_m12 = (
                        _est_val_cost(m1, starts_set)
                        if m1 == m2
                        else (_est_val_cost(m1, starts_set) + _est_val_cost(m2, starts_set)) * 0.75
                    )
                    c = (
                        2.0
                        + c_m12
                        + (0.0 if d0 == 0 else 1.0 + 0.75 * _est_val_cost(d0, starts_set))
                        + (0.0 if d1 == 0 else 1.0 + 0.75 * _est_val_cost(d1, starts_set))
                        + (0.0 if d2 == 0 else 1.0 + 0.75 * _est_val_cost(d2, starts_set))
                    )
                    cand = (c, m1, m2, d0, d1, d2)
                    if best is None or cand[0] < best[0]:
                        best = cand

    return best


def mine_structured_blueprint_v2(
    puzzle: Puzzle,
    *,
    fac_cache: dict[int, tuple[int, ...]] | None = None,
) -> dict[str, Any]:
    """Mine exact MDL L1 roots, L2 products, extra CF backbones, clean spine multipliers, hubs & Master Chain."""
    if fac_cache is None:
        fac_cache = {}
    ts = sorted(puzzle.remaining_targets)
    n = len(ts)
    if n < 2:
        return {
            "mult_spine": [],
            "one_op_start_hits": [],
            "desired_small": set(),
            "l1_roots": [],
            "l2_prods": [],
            "cf_extra": [],
            "cf_rich": [],
            "scaled_hubs": [],
            "l2_groups": {},
            "master_root": None,
            "master_chain_score": 0,
            "master_max_val": 0,
            "n_explained": 0,
            "n_targets": n,
            "mdl_saving": 0.0,
        }

    vlim = puzzle.value_limit
    starts = list(puzzle.starting_values)
    starts_set = set(starts)
    t_set = set(ts) | starts_set

    cf_bbs = mine_cf_backbones_v2(puzzle, fac_cache=fac_cache, max_den=512)

    l2_obs: list[int] = []
    for x, _ in cf_bbs:
        if x >= 100_000:
            l2_obs.append(x)
    covered_ge2: set[int] = set()
    for _, mems in cf_bbs:
        for idx, m, _, _, _ in mems:
            if m >= 2:
                covered_ge2.add(idx)
    for idx, t in enumerate(ts):
        if t < 100_000:
            continue
        if idx < 18 or idx not in covered_ge2:
            if not any(abs(t - x) <= max(4_000, min(t, x) // 2_000) for x in l2_obs):
                l2_obs.append(t)
    l2_obs = sorted(set(l2_obs))

    root_votes: dict[int, int] = collections.Counter()
    seed_roots: set[int] = set()

    # 3a. Statistically valid near-squares
    sq_scales = sorted(
        set(
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 15, 16, 18, 20, 24, 30, 32]
            + [s for s in starts if 2 <= s <= 36]
        )
    )
    for v in l2_obs:
        if v < 100_000:
            continue
        for c in sq_scales:
            if v < c * 40_000:
                continue
            r0 = math.isqrt(v // c)
            rr = r0 if abs(v - c * r0 * r0) <= abs(v - c * (r0 + 1) * (r0 + 1)) else (r0 + 1)
            if rr < 200 or rr > 20_000_000:
                continue
            d = abs(v - c * rr * rr)
            if c == 1:
                if d <= min(12_000, max(32, rr // 8)) or (rr >= 1000 and d <= min(2_000, rr // 2)):
                    root_votes[rr] += 8 if d <= min(8_000, max(16, rr // 20)) else 4
                    seed_roots.add(rr)
            else:
                if d <= min(600, max(16, rr // 40)):
                    root_votes[rr] += 6
                    seed_roots.add(rr)

    # 3b. Multi-scale triangle recovery on L2_obs
    tri_pool = l2_obs[:28]
    nt = len(tri_pool)
    for i in range(nt):
        xi = tri_pool[i]
        for j in range(i + 1, nt):
            xj = tri_pool[j]
            if xj > xi * 400:
                continue
            for k in range(j + 1, nt):
                xk = tri_pool[k]
                if xk > xi * 400:
                    continue
                trip = (xi, xj, xk)
                for a_idx in range(3):
                    xab = trip[a_idx]
                    xac = trip[(a_idx + 1) % 3]
                    xbc = trip[(a_idx + 2) % 3]
                    num = xab * xac
                    if num < xbc * 40_000:
                        continue
                    r0 = math.isqrt(num // xbc)
                    if r0 < 200 or r0 > 20_000_000:
                        continue
                    for ra in (r0 - 1, r0, r0 + 1):
                        if ra < 200:
                            continue
                        rb = round(xab / ra)
                        rc = round(xac / ra)
                        if rb < 200 or rc < 200:
                            continue
                        if (
                            abs(xab - ra * rb) <= min(6_000, max(24, min(ra, rb) // 10))
                            and abs(xac - ra * rc) <= min(6_000, max(24, min(ra, rc) // 10))
                            and abs(xbc - rb * rc) <= min(6_000, max(24, min(rb, rc) // 10))
                        ):
                            for r_c in (ra, rb, rc):
                                root_votes[r_c] += 6
                                seed_roots.add(r_c)
                            break

    # 3c. Shifted GCD among top CF backbones
    bb_large = sorted([x for x, _ in cf_bbs if x >= 1_000_000], reverse=True)[:12]
    for i in range(len(bb_large)):
        x = bb_large[i]
        for j in range(i + 1, len(bb_large)):
            y = bb_large[j]
            min_r = max(400, math.isqrt(min(x, y)) // 16)
            for dx in range(-12, 13):
                vx = x + dx
                for dy in range(-12, 13):
                    g = math.gcd(vx, y + dy)
                    if min_r <= g < min(x, y) // 20:
                        root_votes[g] += 4
                        seed_roots.add(g)
                        qx = vx // g
                        qy = (y + dy) // g
                        if qx >= min_r // 2:
                            root_votes[qx] += 3
                        if qy >= min_r // 2:
                            root_votes[qy] += 3

    # 3d. 2-Round Quotient Propagation
    prop_scales = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 15, 16, 18, 20, 24, 30, 32)
    active_seeds = [
        r for r, sc in sorted(root_votes.items(), key=lambda kv: (-kv[1], kv[0]))[:16] if sc >= 4
    ]
    for _round in range(2):
        new_q_votes: dict[int, int] = collections.Counter()
        for r in active_seeds:
            if r < 200:
                continue
            for v in l2_obs:
                if v < r * 200:
                    continue
                for c in prop_scales:
                    cr = c * r
                    if v < cr * 200:
                        continue
                    q = round(v / cr)
                    if not (200 <= q <= 20_000_000):
                        continue
                    rem = abs(v - cr * q)
                    if rem <= min(6_000, max(24, min(r, q) // 10)):
                        new_q_votes[q] += 4 if c == 1 else 2
                        if c == 1 and rem > min(r, q) // 4:
                            for dq in (-1, 1):
                                if abs(v - cr * (q + dq)) <= min(6_000, r):
                                    new_q_votes[q + dq] += 2
                        break
        for q, sc in new_q_votes.items():
            if sc >= 3:
                root_votes[q] += sc
        active_seeds = [
            r for r, sc in sorted(root_votes.items(), key=lambda kv: (-kv[1], kv[0]))[:20] if sc >= 4
        ]

    top_raw = [
        r
        for r, sc in sorted(root_votes.items(), key=lambda kv: (-kv[1], kv[0]))
        if sc >= 4 and 200 <= r <= vlim and r not in t_set
    ][:36]
    cand_pool_set: set[int] = set(top_raw)
    for r in top_raw[:16]:
        for g in (2, 3, 4, 5, 6, 10):
            if r * g <= min(vlim, 20_000_000):
                cand_pool_set.add(r * g)
            if r % g == 0 and r // g >= 200:
                cand_pool_set.add(r // g)
        for d in (-1, 1):
            if 200 <= r + d <= min(vlim, 20_000_000):
                cand_pool_set.add(r + d)
    cand_pool = sorted(r for r in cand_pool_set if r not in t_set)

    # 4. Exact MDL Root-Set Selection
    dir_cost = [0.22 * t.bit_length() + 1.5 for t in ts]
    prod_exp_cache: dict[int, list[float]] = {}

    def _get_prod_costs(pr: int) -> list[float]:
        hit = prod_exp_cache.get(pr)
        if hit is not None:
            return hit
        vec = [1e9] * n
        if pr <= vlim:
            for idx, t in enumerate(ts):
                ex = _explain_target_with_prod(t, pr, starts_set, fac_cache)
                if ex is not None:
                    vec[idx] = ex[0]
        prod_exp_cache[pr] = vec
        return vec

    solo_best: list[tuple[float, int]] = []
    for r in cand_pool:
        pr = r * r
        if pr > vlim:
            continue
        vec = _get_prod_costs(pr)
        sav = sum(max(0.0, dir_cost[i] - vec[i]) for i in range(n))
        solo_best.append((sav, r))
    useful_cands = sorted(
        set(top_raw[:24])
        | set(r for sav, r in sorted(solo_best, reverse=True)[:24] if sav >= 2.0)
        | set(r for r in cand_pool if r in seed_roots)
    )
    if len(useful_cands) > 48:
        useful_cands = sorted(
            useful_cands,
            key=lambda r: (
                -root_votes.get(r, 0),
                -sum(max(0.0, dir_cost[i] - _get_prod_costs(r * r)[i]) for i in range(n)),
            ),
        )[:48]

    def _eval_root_set(roots: Sequence[int]) -> tuple[float, int, set[int]]:
        if not roots:
            return sum(dir_cost), 0, set()
        r_cost = sum(0.27 * r.bit_length() + 1.8 for r in roots)
        best_t = list(dir_cost)
        best_pr = [-1] * n
        for i in range(len(roots)):
            ri = roots[i]
            for j in range(i, len(roots)):
                pr = ri * roots[j]
                if pr > vlim:
                    continue
                vec = _get_prod_costs(pr)
                for idx in range(n):
                    if vec[idx] < best_t[idx]:
                        best_t[idx] = vec[idx]
                        best_pr[idx] = pr
        used_prods = {p for p in best_pr if p != -1}
        n_imp = sum(1 for p in best_pr if p != -1)
        total = r_cost + 1.0 * len(used_prods) + sum(best_t)
        return total, n_imp, used_prods

    base_mdl = sum(dir_cost)
    sel_roots: list[int] = []
    cur_mdl = base_mdl

    best_init: tuple[float, list[int]] = (cur_mdl - 2.0, [])
    for r in useful_cands:
        sc, n_imp, _ = _eval_root_set([r])
        if n_imp >= 2 and sc < best_init[0]:
            best_init = (sc, [r])
    top_pair_cands = sorted(useful_cands, key=lambda r: -root_votes.get(r, 0))[:18]
    for i in range(len(top_pair_cands)):
        ri = top_pair_cands[i]
        for j in range(i + 1, len(top_pair_cands)):
            rj = top_pair_cands[j]
            if ri * rj > vlim:
                continue
            sc, n_imp, _ = _eval_root_set([ri, rj])
            if n_imp >= 3 and sc < best_init[0]:
                best_init = (sc, [ri, rj])
    if best_init[1]:
        sel_roots = list(best_init[1])
        cur_mdl = best_init[0]

    while len(sel_roots) < 6:
        best_add: tuple[float, int] | None = None
        sel_set = set(sel_roots)
        for r in useful_cands:
            if r in sel_set:
                continue
            if any(
                abs(r - s) <= 2
                or (r > s and r % s == 0 and r // s <= 1_000)
                or (s > r and s % r == 0 and s // r <= 1_000)
                for s in sel_roots
            ):
                continue
            sc, n_imp, _ = _eval_root_set(sel_roots + [r])
            if sc + 2.5 < cur_mdl:
                if best_add is None or sc < best_add[0]:
                    best_add = (sc, r)
        if best_add is None:
            break
        sel_roots.append(best_add[1])
        cur_mdl = best_add[0]

    for _pass in range(3):
        changed = False
        for idx in range(len(sel_roots)):
            r0 = sel_roots[idx]
            variants = set()
            for g in (2, 3, 4, 5, 6, 8, 10):
                if r0 * g <= min(vlim, 20_000_000) and (r0 * g) not in t_set:
                    variants.add(r0 * g)
                if r0 % g == 0 and r0 // g >= 200 and (r0 // g) not in t_set:
                    variants.add(r0 // g)
            for d in (-2, -1, 1, 2):
                if 200 <= r0 + d <= min(vlim, 20_000_000) and (r0 + d) not in t_set:
                    variants.add(r0 + d)
            best_v = r0
            best_sc = cur_mdl
            for rv in variants:
                if rv in sel_roots:
                    continue
                trial = sel_roots[:idx] + [rv] + sel_roots[idx + 1 :]
                sc, _, _ = _eval_root_set(trial)
                if sc + 0.15 < best_sc:
                    best_sc = sc
                    best_v = rv
            if best_v != r0:
                sel_roots[idx] = best_v
                cur_mdl = best_sc
                changed = True

        if len(sel_roots) < 6 and sel_roots:
            extra_q: dict[int, int] = collections.Counter()
            for r in sel_roots:
                for v in l2_obs:
                    if v < r * 200:
                        continue
                    for c in (1, 2, 3, 4, 6, 9, 10, 12, 14):
                        q = round(v / (c * r))
                        if 200 <= q <= 20_000_000 and q not in sel_roots and q not in t_set:
                            if abs(v - c * r * q) <= min(6_000, max(24, min(r, q) // 10)):
                                extra_q[q] += 3 if c == 1 else 2
                                break
            best_add = None
            for q, _ in extra_q.most_common(12):
                if any(
                    abs(q - s) <= 2
                    or (q > s and q % s == 0 and q // s <= 1_000)
                    or (s > q and s % q == 0 and s // q <= 1_000)
                    for s in sel_roots
                ):
                    continue
                sc, _, _ = _eval_root_set(sel_roots + [q])
                if sc + 2.5 < cur_mdl:
                    if best_add is None or sc < best_add[0]:
                        best_add = (sc, q)
            if best_add is not None:
                sel_roots.append(best_add[1])
                cur_mdl = best_add[0]
                changed = True

        for idx in range(len(sel_roots) - 1, -1, -1):
            trial = sel_roots[:idx] + sel_roots[idx + 1 :]
            sc, _, _ = _eval_root_set(trial)
            if sc <= cur_mdl + 1.5:
                sel_roots = trial
                cur_mdl = sc
                changed = True
                break

        if not changed:
            break

    if cur_mdl + 5.0 > base_mdl:
        sel_roots = []
    sel_roots.sort()

    # 5. Target explanations, L2 groups & extra non-L2 CF backbones
    l2_used_counts: dict[int, int] = collections.Counter()
    l2_groups: dict[int, list[int]] = collections.defaultdict(list)
    target_exps: dict[int, tuple[int, float, int, int, int, int, int]] = {}

    l2_all_prods = sorted(
        {
            sel_roots[i] * sel_roots[j]
            for i in range(len(sel_roots))
            for j in range(i, len(sel_roots))
            if sel_roots[i] * sel_roots[j] <= vlim
        }
    )

    for idx, t in enumerate(ts):
        best_e = None
        for pr in l2_all_prods:
            ex = _explain_target_with_prod(t, pr, starts_set, fac_cache)
            if ex is not None and ex[0] < dir_cost[idx] + 3.5:
                if best_e is None or ex[0] < best_e[1]:
                    best_e = (pr, ex[0], ex[1], ex[2], ex[3], ex[4], ex[5])
        if best_e is not None:
            target_exps[idx] = best_e
            l2_used_counts[best_e[0]] += 1
            l2_groups[best_e[0]].append(ts[idx])

    # Strict CF backbones (zero front-end bloat) + Rich high-support CF backbones (sup>=5, non-L1)
    cf_extra: list[int] = []
    cf_rich: list[int] = []

    def _is_cf_dup(val: int, pool: Sequence[int]) -> bool:
        for prev_x in pool:
            hi_x, lo_x = (val, prev_x) if val > prev_x else (prev_x, val)
            q_dup = round(hi_x / lo_x)
            if 1 <= q_dup <= 4 and abs(hi_x - q_dup * lo_x) <= max(128, lo_x // 500):
                return True
        return False

    for x, mems in cf_bbs:
        if x in t_set or x in l2_used_counts or x > vlim:
            continue
        if any(abs(x - p) <= max(4_000, min(x, p) // 2_000) for p in l2_all_prods):
            continue
        cost_x = 0.24 * x.bit_length() + 1.5
        net_strict = -cost_x
        helped_strict = []
        net_rich = -cost_x
        helped_rich = []
        for idx, m, r, di, do in mems:
            cur_c = target_exps[idx][1] if idx in target_exps else dir_cost[idx]
            ex = _explain_target_with_prod(ts[idx], x, starts_set, fac_cache)
            if ex is not None:
                if ex[0] + 0.5 < cur_c:
                    net_strict += cur_c - ex[0]
                    helped_strict.append((idx, ex))
                if not sel_roots:
                    cal_c = 0.28 * ts[idx].bit_length() + 2.2
                    if ex[0] + 0.4 < cal_c:
                        net_rich += cal_c - ex[0]
                        helped_rich.append((idx, ex))
        min_net = 0.4 if not sel_roots else 0.8
        if (
            len(helped_strict) >= 2
            and net_strict >= min_net
            and len(cf_extra) < 5
            and not _is_cf_dup(x, cf_extra)
        ):
            cf_extra.append(x)
            for idx, ex in helped_strict:
                target_exps[idx] = (x, ex[0], ex[1], ex[2], ex[3], ex[4], ex[5])
                l2_groups[x].append(ts[idx])
        if (
            not sel_roots
            and len(mems) >= 5
            and len(helped_rich) >= 3
            and net_rich >= 0.5
            and len(cf_rich) < 3
            and not _is_cf_dup(x, cf_rich)
        ):
            cf_rich.append(x)
            for idx, ex in helped_rich:
                if idx not in target_exps:
                    l2_groups[x].append(ts[idx])
    cf_rich = sorted(set(cf_extra) | set(cf_rich))[:4] if cf_rich else list(cf_extra)

    # 6. Clean Spine Multiplier Mining
    spine_votes: dict[int, float] = collections.Counter()
    tiny_votes: dict[int, int] = collections.Counter()
    per_prod_mults: dict[int, list[int]] = collections.defaultdict(list)
    all_offsets: list[int] = []
    mult_target_hits: dict[int, set[int]] = collections.defaultdict(set)

    for idx, (pr, _, m1, m2, d0, d1, d2) in target_exps.items():
        m_full = m1 * m2
        if m_full >= 2:
            per_prod_mults[pr].append(m_full)
        for mv, w in ((m1, 5.0), (m2, 5.0), (m_full, 4.0 if m2 == 1 else 2.5)):
            if mv < 3 or mv > 150_000 or mv in t_set or mv in sel_roots:
                continue
            if mv >= 25:
                spine_votes[mv] += w
                mult_target_hits[mv].add(idx)
            else:
                tiny_votes[mv] += 1
        if m_full >= 25:
            facs_m = factorize_int(m_full, fac_cache)
            for pf in set(facs_m):
                if 25 <= pf <= 100_000 and pf not in t_set and pf not in sel_roots:
                    spine_votes[pf] += 3.5
                    mult_target_hits[pf].add(idx)
            if len(facs_m) >= 2:
                for dv in _all_divisors_from_factors(facs_m, max_divs=48):
                    if 25 <= dv <= 20_000 and dv != m_full and dv not in t_set and dv not in sel_roots:
                        mult_target_hits[dv].add(idx)
        for ov in (abs(d0), abs(d1), abs(d2)):
            if ov >= 25:
                all_offsets.append(ov)

    for dv, tgts in mult_target_hits.items():
        if len(tgts) >= 2:
            spine_votes[dv] += len(tgts) * (3.0 + 0.35 * min(dv.bit_length(), 14))

    all_ms = sorted({m1 * m2 for _, _, m1, m2, _, _, _ in target_exps.values() if m1 * m2 >= 25})
    for i in range(len(all_ms)):
        for j in range(i + 1, len(all_ms)):
            g = math.gcd(all_ms[i], all_ms[j])
            if 25 <= g <= 100_000 and g not in t_set and g not in sel_roots:
                spine_votes[g] += 4.0

    # Strict high-precision prime factor mining when L1 is empty
    if not sel_roots:
        p_shifts = [0] + starts[:4] + [-s for s in starts[:4]]
        pf_t_hits: dict[int, int] = collections.Counter()
        for t in ts:
            if t.bit_length() > 54:
                continue
            seen_p: set[int] = set()
            for sh in p_shifts:
                if t + sh >= 200:
                    for pf in factorize_int(t + sh, fac_cache):
                        if 200 <= pf <= 50_000:
                            seen_p.add(pf)
            for pf in seen_p:
                pf_t_hits[pf] += 1
        for pf, cnt in pf_t_hits.items():
            if cnt >= 4 and pf not in t_set:
                spine_votes[pf] += cnt * 5.0

    # Backward addition-chain bridge mining from top genuine spine nodes
    core_sp = [m for m, sc in spine_votes.items() if sc >= 7.0 and m >= 50]
    for m in core_sp:
        for div in (2, 4):
            for delta in (-1, 0, 1):
                if (m + delta) % div == 0:
                    br = (m + delta) // div
                    if 25 <= br < m and br not in t_set and br not in sel_roots:
                        if br in spine_votes and spine_votes[br] >= 3.0:
                            spine_votes[br] += 6.0
                        elif any(abs(br - o) <= 24 for o in all_offsets):
                            spine_votes[br] += 5.0
        for delta in (-1, 1):
            if (m + delta) in spine_votes and spine_votes[m + delta] >= 4.0:
                spine_votes[m] += 3.0
                spine_votes[m + delta] += 3.0

    # Offset-alignment & L1-alignment bonus for genuine spine nodes
    for m in list(spine_votes.keys()):
        if spine_votes[m] >= 4.0:
            near_offs = sum(1 for o in all_offsets if abs(o - m) <= 32)
            if near_offs >= 1:
                spine_votes[m] += 4.0 * near_offs
            for k_sc in (2, 4):
                km = k_sc * m
                if km <= 100_000 and km not in t_set and km not in sel_roots:
                    n_k = sum(1 for o in all_offsets if abs(o - km) <= 24)
                    if n_k >= 2 or (n_k >= 1 and any(o == km for o in all_offsets)):
                        spine_votes[km] += 6.0 + 3.0 * n_k
            for r in sel_roots:
                if r > m * 1.5:
                    q_r = round(r / m)
                    if q_r in (2, 4, 8, 16, 32, 64, 128, 256) and abs(r - q_r * m) <= 40:
                        spine_votes[m] += 8.0

    # Deduplicate redundant small-multiple copies in spine (keep <= 6 core nodes)
    ranked_sp = sorted(spine_votes.items(), key=lambda kv: (-kv[1], kv[0]))
    mult_spine: list[int] = []
    for m, sc in ranked_sp:
        if len(mult_spine) >= 6:
            break
        if sc < 8.0 or m > vlim or m in t_set or m in sel_roots:
            continue
        if not sel_roots and m > 1_000 and len(mult_target_hits.get(m, ())) < 2:
            continue
        if (m & (m - 1)) == 0:
            continue
        is_dup = False
        for prev in mult_spine:
            hi_m, lo_m = (m, prev) if m > prev else (prev, m)
            if hi_m % lo_m == 0 and hi_m // lo_m in (2, 3, 4, 5, 6, 8, 10, 12, 16):
                direct_cnt = sum(
                    1
                    for _, _, m1, m2, _, _, _ in target_exps.values()
                    if m1 == m or m2 == m or m1 * m2 == m
                )
                if direct_cnt < 2:
                    is_dup = True
                    break
        if is_dup:
            continue
        mult_spine.append(m)

    # Add up to 2 high-support small constants (7 <= m < 25, >= 4 target hits)
    added_tiny = 0
    for m, cnt in sorted(tiny_votes.items(), key=lambda kv: (-kv[1], kv[0])):
        if 7 <= m < 25 and cnt >= 4 and m not in starts_set and m not in t_set and m not in mult_spine:
            mult_spine.append(m)
            added_tiny += 1
            if added_tiny >= 2:
                break
    mult_spine.sort()

    # Mine shared scaled-L2 hubs H = g * P where g >= 4 covers >= 2 targets on SAME P
    scaled_hubs: list[tuple[int, int, int]] = []
    seen_hubs: set[int] = set()
    for pr, mlist in per_prod_mults.items():
        if len(mlist) < 2:
            continue
        g_counts: dict[int, int] = collections.Counter()
        for i in range(len(mlist)):
            for j in range(i + 1, len(mlist)):
                g = math.gcd(mlist[i], mlist[j])
                if g >= 4 and pr * g <= vlim:
                    g_counts[g] += 1
        for g, cnt in sorted(g_counts.items(), key=lambda kv: (-kv[1], -kv[0]))[:2]:
            h_val = pr * g
            if h_val not in t_set and h_val not in seen_hubs and h_val <= vlim:
                if g in mult_spine or (g <= 64 and cnt >= 2) or cnt >= 3:
                    seen_hubs.add(h_val)
                    scaled_hubs.append((h_val, pr, g))

    # Mine Master Binary Shift-Add Chain Root among L1 roots
    master_root: int | None = None
    master_chain_score = 0
    master_max_val = 0
    if sel_roots and target_exps:
        all_m_vals: list[int] = []
        all_o_vals: list[int] = []
        for _, _, m1, m2, d0, d1, d2 in target_exps.values():
            for mv in (m1, m2, m1 * m2):
                if mv >= 16:
                    all_m_vals.append(mv)
            for dv in (abs(d0), abs(d1), abs(d2)):
                if dv >= 16:
                    all_o_vals.append(dv)
        for r in sel_roots:
            cn = _bin_chain_steps(r)
            cn_set = set(cn)
            m_exact = sum(1 for m in all_m_vals if m in cn_set)
            m_div = sum(
                1
                for m in all_m_vals
                if m >= 30 and any(c >= 30 and m % c == 0 and 2 <= m // c <= 40 for c in cn)
            )
            o_exact = sum(1 for o in all_o_vals if o in cn_set)
            o_near = sum(1 for o in all_o_vals if any(c >= 30 and abs(o - c) <= 32 for c in cn))
            sc = 3 * m_exact + m_div + 2 * o_exact + o_near
            if sc > master_chain_score:
                master_chain_score = sc
                master_root = r
                used_nodes = [
                    c
                    for c in cn
                    if c >= 20
                    and (
                        c in all_m_vals
                        or any(m % c == 0 and m // c <= 40 for m in all_m_vals if c >= 30)
                        or any(abs(o - c) <= 32 for o in all_o_vals if c >= 30)
                    )
                ]
                master_max_val = max(used_nodes) if used_nodes else r

    desired_small: set[int] = set(mult_spine)
    for _, _, m1, m2, d0, d1, d2 in target_exps.values():
        for mv in (m1, m2, m1 * m2):
            if 5 <= mv <= 100_000 and mv not in starts_set:
                desired_small.add(mv)
        for dv in (abs(d0), abs(d1), abs(d2)):
            if 5 <= dv <= 50_000 and dv not in starts_set:
                desired_small.add(dv)

    # Detect 1-op start combos (s_i +- s_j, s_i // 2) hitting >= 3 target multipliers
    one_op_start_hits: list[int] = []
    start_1op_cands: set[int] = set()
    for i in range(len(starts)):
        if starts[i] >= 10 and starts[i] % 2 == 0:
            start_1op_cands.add(starts[i] // 2)
        for j in range(i + 1, len(starts)):
            d = abs(starts[j] - starts[i])
            if d >= 5:
                start_1op_cands.add(d)
            if starts[i] + starts[j] <= 100:
                start_1op_cands.add(starts[i] + starts[j])
    for c1 in sorted(start_1op_cands):
        if c1 in starts_set or c1 in t_set:
            continue
        hits1 = sum(
            1
            for _, _, m1, m2, _, _, _ in target_exps.values()
            if (m1 == c1 or m2 == c1 or (m1 * m2) % c1 == 0)
        )
        if hits1 >= 3:
            one_op_start_hits.append(c1)

    l2_used = sorted(p for p, c in l2_used_counts.items() if c >= 1)
    return {
        "mult_spine": mult_spine,
        "one_op_start_hits": one_op_start_hits[:3],
        "desired_small": desired_small,
        "l1_roots": sel_roots,
        "l2_prods": l2_used,
        "cf_extra": sorted(cf_extra),
        "cf_rich": sorted(cf_rich),
        "scaled_hubs": sorted(scaled_hubs),
        "l2_groups": {k: sorted(set(v)) for k, v in l2_groups.items() if len(set(v)) >= 2},
        "master_root": master_root if master_chain_score >= 6 else None,
        "master_chain_score": master_chain_score,
        "master_max_val": master_max_val,
        "n_explained": len(target_exps),
        "n_targets": n,
        "mdl_saving": base_mdl - cur_mdl,
    }


# ---------------------------------------------------------------------------
# Stage 3: Phase 5A Structured DAG Solver Engine v2.4
# ---------------------------------------------------------------------------

def _extract_empirical_spine(
    dag: SSADag,
    targets_set: set[int],
    l1_roots: Sequence[int],
    max_nodes: int = 8,
    exclude_set: set[int] | None = None,
) -> list[int]:
    """Extract highest-fanout small/medium internal spine nodes from a solved pruned DAG."""
    fanout: dict[int, int] = collections.Counter()
    for nid in range(dag.n_starts, len(dag.nodes)):
        nd = dag.nodes[nid]
        fanout[nd.src1] += 1
        if nd.src2 != nd.src1:
            fanout[nd.src2] += 1
    l1_set = set(l1_roots)
    starts_set = set(dag.puzzle.starting_values)
    ex_s = exclude_set or set()
    scored: list[tuple[float, int]] = []
    for nid in range(dag.n_starts, len(dag.nodes)):
        val = dag.nodes[nid].val
        fo = fanout[nid]
        if val in targets_set or val in l1_set or val in starts_set or val in ex_s:
            continue
        if 5 <= val <= 150_000 and ((val >= 25 and fo >= 3) or (val >= 100 and fo >= 2) or fo >= 5):
            sc = fo * (1.0 + 0.35 * val.bit_length())
            scored.append((sc, val))
    scored.sort(reverse=True)
    res: list[int] = []
    for _, v in scored:
        if len(res) >= max_nodes:
            break
        if (v & (v - 1)) == 0 and v <= 64 and fanout[dag.val_to_node[v]] < 6:
            continue
        res.append(v)
    res.sort()
    return res


def _extract_empirical_hubs(
    dag: SSADag,
    targets_set: set[int],
    l1_roots: Sequence[int],
    l2_prods: Sequence[int],
    max_hubs: int = 4,
) -> list[int]:
    """Extract high-fanout large non-target, non-L2 intermediate hubs (e.g. m*L2) from a solved DAG."""
    fanout: dict[int, int] = collections.Counter()
    for nid in range(dag.n_starts, len(dag.nodes)):
        nd = dag.nodes[nid]
        fanout[nd.src1] += 1
        if nd.src2 != nd.src1:
            fanout[nd.src2] += 1
    skip = targets_set | set(l1_roots) | set(l2_prods) | set(dag.puzzle.starting_values)
    scored: list[tuple[int, int]] = []
    for nid in range(dag.n_starts, len(dag.nodes)):
        val = dag.nodes[nid].val
        fo = fanout[nid]
        if val >= 1_000_000 and fo >= 2 and val not in skip:
            scored.append((fo, val))
    scored.sort(key=lambda kv: (-kv[0], kv[1]))
    return [v for _, v in scored[:max_hubs]]


def _emit_master_chain(dag: SSADag, r_master: int, max_val: int | None = None) -> int:
    """Emit the exact shift-add doubling chain (2v, 2v+1) of r_master up to max_val."""
    starts = list(dag.puzzle.starting_values)
    vlim = dag.puzzle.value_limit
    if 1 not in dag.val_to_node:
        dag.add_op("/", 0, 0)
    n1 = dag.val_to_node[1]

    bits = bin(r_master)[2:]
    best_idx = 1
    best_cost = 999
    best_init = None
    for k in range(1, len(bits) + 1):
        pref = int(bits[:k], 2)
        if pref > vlim or pref < 2:
            continue
        if max_val is not None and pref > max_val:
            break
        if pref in dag.val_to_node:
            cost = 0
            init_plan: tuple[Any, ...] | None = ("exact", pref)
        else:
            cost = 999
            init_plan = None
            for s in starts:
                if abs(pref - s) == 1:
                    cost = 1
                    init_plan = ("pm1", s, pref - s)
                    break
                elif pref == 2 * s:
                    cost = 1
                    init_plan = ("dbl", s)
                    break
                elif abs(pref - s) == 2 and cost > 2:
                    cost = 2
                    init_plan = ("pm2", s, pref - s)
        if cost <= 2 and (k - cost) > (best_idx - best_cost):
            best_idx = k
            best_cost = cost
            best_init = (pref, init_plan)

    if best_init is None:
        if 2 not in dag.val_to_node and 2 <= vlim:
            dag.add_op("+", n1, n1)
        cur = 1
        start_pos = 1
    else:
        pref, plan = best_init
        assert plan is not None
        if plan[0] == "pm1":
            _, s, d = plan
            dag.add_op("+" if d > 0 else "-", dag.val_to_node[s], n1)
        elif plan[0] == "dbl":
            _, s = plan
            dag.add_op("+", dag.val_to_node[s], dag.val_to_node[s])
        elif plan[0] == "pm2":
            _, s, d = plan
            if 2 not in dag.val_to_node:
                dag.add_op("+", n1, n1)
            dag.add_op("+" if d > 0 else "-", dag.val_to_node[s], dag.val_to_node[2])
        cur = pref
        start_pos = best_idx

    for ch in bits[start_pos:]:
        nxt = cur * 2
        if nxt > vlim or (max_val is not None and nxt > max_val):
            break
        if nxt not in dag.val_to_node:
            dag.add_op("+", dag.val_to_node[cur], dag.val_to_node[cur])
        cur = nxt
        if ch == "1":
            nxt1 = cur + 1
            if nxt1 > vlim or (max_val is not None and nxt1 > max_val):
                break
            if nxt1 not in dag.val_to_node:
                dag.add_op("+", dag.val_to_node[cur], n1)
            cur = nxt1
    return cur


def solve_structured_v2(
    puzzle: Puzzle,
    *,
    blueprint: dict[str, Any] | None = None,
    override_spine: list[int] | None = None,
    override_cf: list[int] | None = None,
    extra_hubs: list[int] | None = None,
    extra_hubs_cost_cap: int = 2,
    frontend_mode: str = "joint",
    phase_b_order: str = "cheapest",
    prebuild_l2: bool = True,
    prebuild_hubs: bool = True,
    init_base_size: int = 0,
    reg_cap: int = 46,
    max_v_vp: int = 260,
    max_v_bm: int = 260,
    n_core: int = 68,
    max_s: int = 550_000,
    beam_w: int = 96,
    us_top_k: int = 6,
    lns_passes: int = 2,
    do_deep_lns: bool = True,
    ruin_iters: int = 0,
    us_wr_lns: int = 1,
    lns_time_cap: float = 16.0,
    init_dag: SSADag | None = None,
    keep_init_dag_unpruned: bool = False,
    seed: int = 7,
    fac_cache: dict[int, tuple[int, ...]] | None = None,
    return_dag: bool = False,
) -> Any:
    rem = puzzle.remaining_targets
    if not rem:
        return ([], SSADag(puzzle)) if return_dag else []
    if not puzzle.starting_values or puzzle.value_limit < 16 or puzzle.registers < 12:
        return (None, None) if return_dag else None
    if puzzle.value_limit > _INT64_SAFE_LIMIT:
        return (None, None) if return_dag else None

    vlim = puzzle.value_limit
    if fac_cache is None:
        fac_cache = {}
    eff_reg_cap = min(reg_cap, puzzle.registers - 2)
    if eff_reg_cap < 8:
        return (None, None) if return_dag else None

    targets = sorted(rem)
    targets_set = set(targets)
    max_t_bits = targets[-1].bit_length()

    if max_t_bits < 42:
        eff_max_s = min(max_s, 220_000)
        eff_n_core = min(n_core, 44)
        eff_beam_w = min(beam_w, 64)
    elif max_t_bits < 53:
        eff_max_s = min(max_s, 400_000)
        eff_n_core = min(n_core, 56)
        eff_beam_w = min(beam_w, 80)
    else:
        eff_max_s = max_s
        eff_n_core = n_core
        eff_beam_w = beam_w

    if blueprint is None:
        blueprint = mine_structured_blueprint_v2(puzzle, fac_cache=fac_cache)

    mult_spine: list[int] = (
        list(override_spine) if override_spine is not None else list(blueprint["mult_spine"])
    )
    l1_roots: list[int] = list(blueprint["l1_roots"])
    l2_prods: list[int] = list(blueprint["l2_prods"])
    cf_extra: list[int] = (
        list(override_cf) if override_cf is not None else list(blueprint["cf_extra"])
    )
    scaled_hubs: list[tuple[int, int, int]] = list(blueprint["scaled_hubs"])
    l2_groups: dict[int, list[int]] = blueprint.get("l2_groups", {})

    def _make_base_dag(base_sz: int, s_seed: int) -> tuple[SSADag, dict[int, int]]:
        d = SSADag(puzzle)
        if base_sz > 0:
            bm = build_ssa_dictionary(
                d,
                min(base_sz, eff_reg_cap - 2),
                n_small=min(base_sz, 10),
                seed=s_seed,
            )
        else:
            bm = {d.nodes[i].val: i for i in range(d.n_starts)}
            if 1 not in bm:
                bm[1] = d.add_op("/", 0, 0)
            if 2 not in bm and 2 <= vlim:
                bm[2] = d.add_op("+", bm[1], bm[1])
        return d, bm

    dag, base_map = _make_base_dag(init_base_size, seed)

    def build_vp_ctx(d: SSADag) -> tuple[Any, ...]:
        elig = get_eligible_4a(d, reg_cap=eff_reg_cap)
        elig_map = {v: u for v, u, _ in elig}
        bm = {v: elig_map[v] for v in sorted(base_map) if v in elig_map}
        max_bm = min(36, eff_reg_cap - 6)
        for v in sorted(elig_map):
            if len(bm) >= max_bm:
                break
            if v not in bm and 1 <= v <= 20_000:
                bm[v] = elig_map[v]
        pl = MultiBaseBeamPlanner(bm, vlim, beam_width=64, use_3op_leaf=True, max_3op_checks=8)
        if len(elig) <= max_v_vp:
            items = sorted(elig, key=lambda x: x[0])
        else:
            s = sorted(elig, key=lambda x: x[0])
            ks = min(64, max_v_vp // 4)
            items = s[:ks] + s[-(max_v_vp - ks) :]
            items.sort(key=lambda x: x[0])
        V = np.array([x[0] for x in items], dtype=np.int64)
        V_nids = [x[1] for x in items]
        V_pen = np.array([x[2] for x in items], dtype=np.int32)
        vp = build_vp_tables(V, V_pen, np.int64(vlim))
        P_val = vp[2]
        hi_p = int(np.searchsorted(P_val, 250_000, side="right"))
        p_small = set(P_val[:hi_p].tolist())
        return elig, elig_map, pl, V, V_nids, V_pen, vp, p_small

    def build_bm_ctx(
        elig: Sequence[tuple[int, int, int]],
        *,
        fast_fe: bool = False,
        tail_cap: bool = False,
    ) -> tuple[Any, ...]:
        if fast_fe:
            nc = min(36, eff_n_core)
            ms = min(140_000, eff_max_s)
        elif tail_cap:
            nc = min(56, eff_n_core)
            ms = min(340_000, eff_max_s)
        else:
            nc = eff_n_core
            ms = eff_max_s
        V, V_nids, V_pen, core_idx = pick_v_and_core_interleaved(
            elig, max_v=max_v_bm, n_core=nc
        )
        _, e_cost, e_op, e_a, e_b, e_pen, s_val, s_eid, s_cost, s_pen, bloom, ht_k, ht_eid = (
            build_unified_S(V, V_pen, core_idx, np.int64(vlim), max_s=ms)
        )
        m1 = s_cost == 1
        s1_val, s1_eid = s_val[m1], s_eid[m1]
        bl01 = build_s01_bloom(V, s1_val)
        div_vi, mod_vals, mod_di = build_mod_matrix(V, np.int64(10**11))
        return (
            V,
            V_nids,
            V_pen,
            e_cost,
            e_op,
            e_a,
            e_b,
            e_pen,
            s_val,
            s_eid,
            s_cost,
            s_pen,
            s1_val,
            s1_eid,
            bloom,
            bl01,
            ht_k,
            ht_eid,
            div_vi,
            mod_vals,
            mod_di,
        )

    def emit_P_on(
        cur_dag: SSADag,
        idx: int,
        V_nids: Sequence[int],
        P_op: np.ndarray,
        P_i: np.ndarray,
        P_j: np.ndarray,
    ) -> int:
        oc = int(P_op[idx])
        op_s = "+" if oc == 0 else ("-" if oc == 1 else ("*" if oc == 2 else "/"))
        return cur_dag.add_op(op_s, V_nids[int(P_i[idx])], V_nids[int(P_j[idx])])

    def emit_sub4_on(
        cur_dag: SSADag,
        sk: int,
        sa: int,
        sb: int,
        sop: int,
        sc: int,
        ss2: int,
        V_nids: Sequence[int],
        P_op: np.ndarray,
        P_i: np.ndarray,
        P_j: np.ndarray,
    ) -> int:
        if sk == 0:
            return V_nids[sa]
        if sk == 1:
            return emit_P_on(cur_dag, sa, V_nids, P_op, P_i, P_j)
        if sk == 2:
            np1 = emit_P_on(cur_dag, sa, V_nids, P_op, P_i, P_j)
            nv = V_nids[sb]
            if sop == 0:
                return cur_dag.add_op("+", np1, nv)
            if sop == 1:
                return cur_dag.add_op("-", np1, nv)
            if sop == 2:
                return cur_dag.add_op("-", nv, np1)
            if sop == 3:
                return cur_dag.add_op("*", np1, nv)
            return cur_dag.add_op("/", np1, nv)
        if sk == 3:
            np1 = emit_P_on(cur_dag, sa, V_nids, P_op, P_i, P_j)
            np2 = emit_P_on(cur_dag, sb, V_nids, P_op, P_i, P_j)
            return cur_dag.add_op("+" if sop == 0 else ("-" if sop == 1 else "*"), np1, np2)
        if sk == 5:
            np1 = emit_P_on(cur_dag, sa, V_nids, P_op, P_i, P_j)
            np2 = emit_P_on(cur_dag, sb, V_nids, P_op, P_i, P_j)
            nw = cur_dag.add_op("+" if sop == 0 else ("-" if sop == 1 else "*"), np1, np2)
            return cur_dag.add_op("+" if ss2 == 1 else "-", nw, V_nids[sc])
        raise RuntimeError(f"Unknown sub4 kind: {sk}")

    def emit_top_on(
        cur_dag: SSADag,
        tk: int,
        ta: int,
        tb: int,
        top1: int,
        V_nids: Sequence[int],
        P_op: np.ndarray,
        P_i: np.ndarray,
        P_j: np.ndarray,
    ) -> int:
        if tk == 1:
            return emit_P_on(cur_dag, ta, V_nids, P_op, P_i, P_j)
        if tk == 2:
            np1 = emit_P_on(cur_dag, ta, V_nids, P_op, P_i, P_j)
            nv = V_nids[tb]
            if top1 == 0:
                return cur_dag.add_op("+", np1, nv)
            if top1 == 1:
                return cur_dag.add_op("-", np1, nv)
            if top1 == 2:
                return cur_dag.add_op("-", nv, np1)
            return cur_dag.add_op("*", np1, nv)
        np1 = emit_P_on(cur_dag, ta, V_nids, P_op, P_i, P_j)
        np2 = emit_P_on(cur_dag, tb, V_nids, P_op, P_i, P_j)
        return cur_dag.add_op("+" if top1 == 0 else ("-" if top1 == 1 else "*"), np1, np2)

    def emit_struct_plan(
        cur_dag: SSADag,
        plan: tuple[Any, ...],
        V_nids: Sequence[int],
        P_op: np.ndarray,
        P_i: np.ndarray,
        P_j: np.ndarray,
    ) -> int:
        mode = plan[0]
        if mode == "live":
            return plan[1]
        if mode == "beam2a":
            return emit_synth_plan_to_ssa(cur_dag, plan[1])
        if mode == "numba":
            _, tk, ta, tb, top1, tse, sk, sa, sb, sop, sc, ss2 = plan
            if tk == 0:
                return emit_sub4_on(cur_dag, sk, sa, sb, sop, sc, ss2, V_nids, P_op, P_i, P_j)
            nw = emit_top_on(cur_dag, tk, ta, tb, top1, V_nids, P_op, P_i, P_j)
            ne = emit_sub4_on(cur_dag, sk, sa, sb, sop, sc, ss2, V_nids, P_op, P_i, P_j)
            return cur_dag.add_op("+" if tse == 1 else "-", nw, ne)
        if mode == "bin":
            _, op, p1, p2 = plan
            n1 = emit_struct_plan(cur_dag, p1, V_nids, P_op, P_i, P_j)
            n2 = emit_struct_plan(cur_dag, p2, V_nids, P_op, P_i, P_j)
            return cur_dag.add_op(op, n1, n2)
        if mode == "pow":
            return _emit_pow_ssa(
                cur_dag, emit_struct_plan(cur_dag, plan[1], V_nids, P_op, P_i, P_j), plan[2]
            )
        raise RuntimeError(f"Unknown struct plan mode: {mode!r}")

    def eval_struct(
        T: int,
        cap: int,
        vp_ctx: tuple[Any, ...],
        depth: int = 0,
        *,
        lean_vp: bool = False,
    ) -> tuple[int, int, tuple[Any, ...]] | None:
        _, elig_map, pl, V, _, V_pen, vp, p_small = vp_ctx
        v_ht_k, v_ht_i, P_val, _, _, _, P_pen, p_ht_k, p_ht_i = vp
        if T in elig_map:
            return (0, 0, ("live", elig_map[T]))
        if cap <= 0 or T < 1 or T > vlim:
            return None

        best_c = cap + 1
        best_pen = 10**9
        best_p: tuple[Any, ...] | None = None

        # 1. Numba VP exact 0..8 op search
        wr = 1 if (lean_vp or depth > 0) else 3
        nr = 8 if (lean_vp or depth > 0) else 20
        res = search_vp_numba(
            np.int64(T),
            V,
            V_pen,
            v_ht_k,
            v_ht_i,
            P_val,
            P_pen,
            p_ht_k,
            p_ht_i,
            np.int64(vlim),
            min(cap, 8),
            wr,
            nr,
        )
        bc, bpen, btk, bta, btb, btop1, btse, bsk, bsa, bsb, bsop, bsc, bss2 = res[:13]
        if btk != -1 and bsk != -1 and bc < best_c:
            best_c = int(bc)
            best_pen = int(bpen)
            best_p = (
                "numba",
                int(btk),
                int(bta),
                int(btb),
                int(btop1),
                int(btse),
                int(bsk),
                int(bsa),
                int(bsb),
                int(bsop),
                int(bsc),
                int(bss2),
            )
        if best_c <= 1:
            return (best_c, best_pen, best_p)

        # 2. Structured relational moves with exact S_0/S_1 op-cost scoring
        if depth == 0 and best_c > 2:
            def _op_est(val: int) -> float:
                av = abs(val)
                if av == 0:
                    return 0.0
                if av in elig_map:
                    return 0.0
                if av in p_small:
                    return 1.0
                return 1.6 + 0.24 * av.bit_length()

            est_lim = float(best_c) + 1.5
            diff_cands: list[tuple[float, int, str, int]] = []
            nm_cands: list[tuple[float, int, int, str, int]] = []
            io_cands: list[tuple[float, int, int, str, int, str, int]] = []
            fnm_cands: list[tuple[float, int, int, str, int, int]] = []
            twohop_cands: list[tuple[float, int, int, int, int, int, int]] = []
            gcd_cands: list[tuple[float, int, int, int]] = []
            rat_cands: list[tuple[float, int, int, int, int, int]] = []

            for u_val, nu in elig_map.items():
                if u_val >= 64 and u_val != T:
                    diff = abs(T - u_val)
                    if diff <= min(500_000, max(2_048, T // 20)):
                        est_d = 1.0 + _op_est(diff)
                        if est_d < est_lim:
                            diff_cands.append((est_d, nu, "+" if T > u_val else "-", diff))

                if u_val >= 64 and u_val < T:
                    q_fl, r_fl = divmod(T, u_val)
                    for q_c, aop, r_c in ((q_fl, "+", r_fl), (q_fl + 1, "-", u_val - r_fl)):
                        if q_c < 2:
                            continue
                        if r_c == 0:
                            est = 1.0 + _op_est(q_c)
                            if est < est_lim:
                                nm_cands.append((est, nu, q_c, "+", 0))
                            continue
                        if aop == "-" and u_val * q_c > vlim:
                            continue
                        est = 2.0 + _op_est(q_c) + _op_est(r_c)
                        if est < est_lim:
                            nm_cands.append((est, nu, q_c, aop, r_c))
                        g = math.gcd(q_c, r_c)
                        if g >= 2:
                            q1, r1 = q_c // g, r_c // g
                            if aop == "+" or u_val * q1 <= vlim:
                                est_f = (
                                    (2.0 if q1 == 1 else 3.0 + _op_est(q1))
                                    + _op_est(r1)
                                    + _op_est(g)
                                )
                                if est_f < est_lim:
                                    fnm_cands.append((est_f, nu, q1, aop, r1, g))

                    # Inner-Offset: T = q*(u +- d_in) +- d_out
                    q_rd = round(T / u_val)
                    if q_rd >= 2:
                        r_sgn = T - q_rd * u_val
                        if r_sgn != 0:
                            d_in0 = round(r_sgn / q_rd)
                            est_q = _op_est(q_rd)
                            if est_q + 2.0 < est_lim:
                                for d_in in (d_in0 - 1, d_in0, d_in0 + 1):
                                    if d_in == 0:
                                        continue
                                    d_out = r_sgn - q_rd * d_in
                                    u_adj = u_val + d_in
                                    if 1 <= u_adj <= vlim and q_rd * u_adj <= vlim:
                                        bops_io = 2.0 if d_out == 0 else 3.0
                                        est_io = bops_io + est_q + _op_est(d_in) + _op_est(d_out)
                                        if est_io < est_lim:
                                            io_cands.append(
                                                (
                                                    est_io,
                                                    nu,
                                                    q_rd,
                                                    "+" if d_in > 0 else "-",
                                                    abs(d_in),
                                                    "+" if d_out >= 0 else "-",
                                                    abs(d_out),
                                                )
                                            )

                        # 2-Hop Factorized Mixed-Radix: T = m2 * (m1 * (u + d0) + d1) + d2
                        if (
                            q_rd >= 6
                            and u_val >= 5_000
                            and abs(r_sgn) <= q_rd * 12_000
                            and q_rd <= 20_000_000
                        ):
                            facs_q = factorize_int(q_rd, fac_cache)
                            if len(facs_q) >= 2:
                                divs_q = _all_divisors_from_factors(facs_q, max_divs=96)
                                for m2 in divs_q:
                                    if m2 < 2 or m2 == q_rd:
                                        continue
                                    m1 = q_rd // m2
                                    if m1 < 2:
                                        continue
                                    em1 = _op_est(m1)
                                    em2 = _op_est(m2)
                                    if em1 + em2 + 2.0 >= est_lim:
                                        continue
                                    r1_0 = round(r_sgn / m2)
                                    for r1 in (r1_0 - 1, r1_0, r1_0 + 1):
                                        d2 = r_sgn - m2 * r1
                                        if abs(d2) > min(12_000, max(128, m2 * 2)):
                                            continue
                                        ed2 = _op_est(d2)
                                        if abs(r1) <= min(40_000, max(128, u_val // 30)):
                                            mid_a = m1 * u_val + r1
                                            if 1 <= mid_a <= vlim and m2 * mid_a <= vlim:
                                                bops_a = (
                                                    2.0
                                                    + (1.0 if r1 != 0 else 0.0)
                                                    + (1.0 if d2 != 0 else 0.0)
                                                )
                                                est_a = bops_a + em1 + em2 + _op_est(r1) + ed2
                                                if est_a < est_lim:
                                                    twohop_cands.append(
                                                        (est_a, nu, m1, m2, 0, r1, d2)
                                                    )
                                        if r1 != 0:
                                            d0 = round(r1 / m1)
                                            d1 = r1 - m1 * d0
                                            if (
                                                d0 != 0
                                                and abs(d0) <= 6_000
                                                and abs(d1) <= min(8_000, max(64, m1))
                                            ):
                                                u0 = u_val + d0
                                                mid_b = m1 * u0 + d1
                                                if (
                                                    1 <= u0 <= vlim
                                                    and 1 <= mid_b <= vlim
                                                    and m2 * mid_b <= vlim
                                                ):
                                                    bops_b = (
                                                        3.0
                                                        + (1.0 if d1 != 0 else 0.0)
                                                        + (1.0 if d2 != 0 else 0.0)
                                                    )
                                                    est_b = (
                                                        bops_b
                                                        + em1
                                                        + em2
                                                        + _op_est(d0)
                                                        + _op_est(d1)
                                                        + ed2
                                                    )
                                                    if est_b < est_lim:
                                                        twohop_cands.append(
                                                            (est_b, nu, m1, m2, d0, d1, d2)
                                                        )

                if u_val >= 64 and u_val != T:
                    g_ut = math.gcd(u_val, T)
                    if g_ut >= 32 and g_ut != u_val and g_ut != T:
                        d1, d2 = u_val // g_ut, T // g_ut
                        est_g = 2.0 + _op_est(d1) + _op_est(d2)
                        if est_g < est_lim:
                            gcd_cands.append((est_g, nu, d1, d2))

                if u_val >= 100_000 and u_val != T:
                    for a_c, b_c in _cf_convergents(T, u_val, max_den=48):
                        if b_c < 2 or a_c < 2 or a_c > 50_000:
                            continue
                        x_c = round((b_c * u_val + a_c * T) / (b_c * b_c + a_c * a_c))
                        if x_c < 1_000 or x_c > vlim:
                            continue
                        e1 = u_val - b_c * x_c
                        e2 = T - a_c * x_c
                        if abs(e1) <= min(4_000, u_val // 500) and abs(e2) <= min(4_000, T // 500):
                            if 1 <= u_val - e1 <= vlim and a_c * x_c <= vlim:
                                bops_r = (
                                    2.0
                                    + (1.0 if e1 != 0 else 0.0)
                                    + (1.0 if e2 != 0 else 0.0)
                                )
                                est_r = (
                                    bops_r
                                    + _op_est(a_c)
                                    + _op_est(b_c)
                                    + _op_est(e1)
                                    + _op_est(e2)
                                )
                                if est_r < est_lim:
                                    rat_cands.append((est_r, nu, a_c, b_c, e1, e2))

            diff_cands.sort(key=lambda x: x[0])
            for _, nu, dop, dval in diff_cands[:10]:
                if best_c <= 2:
                    break
                sd = eval_struct(dval, best_c - 2, vp_ctx, depth=1)
                if sd is not None and sd[0] + 1 < best_c:
                    best_c = sd[0] + 1
                    best_pen = 180
                    best_p = ("bin", dop, ("live", nu), sd[2])

            nm_cands.sort(key=lambda x: x[0])
            for _, nu, q_val, aop, r_val in nm_cands[:10]:
                if r_val == 0:
                    sq = eval_struct(q_val, best_c - 2, vp_ctx, depth=1)
                    if sq is not None and sq[0] + 1 < best_c:
                        best_c = sq[0] + 1
                        best_pen = 220
                        best_p = ("bin", "*", ("live", nu), sq[2])
                    continue
                sq = eval_struct(q_val, best_c - 3, vp_ctx, depth=1)
                if sq is None or sq[0] + 2 >= best_c:
                    continue
                sr = eval_struct(r_val, best_c - 3 - sq[0], vp_ctx, depth=1)
                if sr is not None and sq[0] + sr[0] + 2 < best_c:
                    best_c = sq[0] + sr[0] + 2
                    best_pen = 260
                    best_p = ("bin", aop, ("bin", "*", ("live", nu), sq[2]), sr[2])

            io_cands.sort(key=lambda x: x[0])
            for _, nu, q_val, in_op, d_in, out_op, d_out in io_cands[:12]:
                bops = 2 if d_out == 0 else 3
                if best_c <= bops:
                    break
                sq = eval_struct(q_val, best_c - bops - 1, vp_ctx, depth=1)
                if sq is None or sq[0] + bops >= best_c:
                    continue
                si = eval_struct(d_in, best_c - bops - 1 - sq[0], vp_ctx, depth=1)
                if si is None or sq[0] + si[0] + bops >= best_c:
                    continue
                if d_out == 0:
                    if sq[0] + si[0] + 2 < best_c:
                        best_c = sq[0] + si[0] + 2
                        best_pen = 270
                        best_p = ("bin", "*", sq[2], ("bin", in_op, ("live", nu), si[2]))
                else:
                    so = eval_struct(d_out, best_c - 4 - sq[0] - si[0], vp_ctx, depth=1)
                    if so is not None and sq[0] + si[0] + so[0] + 3 < best_c:
                        best_c = sq[0] + si[0] + so[0] + 3
                        best_pen = 290
                        best_p = (
                            "bin",
                            out_op,
                            ("bin", "*", sq[2], ("bin", in_op, ("live", nu), si[2])),
                            so[2],
                        )

            twohop_cands.sort(key=lambda x: x[0])
            for _, nu, m1, m2, d0, d1, d2 in twohop_cands[:14]:
                bops = 2 + (1 if d0 != 0 else 0) + (1 if d1 != 0 else 0) + (1 if d2 != 0 else 0)
                if bops >= best_c:
                    continue
                sm1 = eval_struct(m1, best_c - bops - 1, vp_ctx, depth=1)
                if sm1 is None or sm1[0] + bops >= best_c:
                    continue
                sm2 = eval_struct(m2, best_c - bops - 1 - sm1[0], vp_ctx, depth=1)
                if sm2 is None or sm1[0] + sm2[0] + bops >= best_c:
                    continue
                used_sub = sm1[0] if m1 == m2 else (sm1[0] + sm2[0])
                node_plan: tuple[Any, ...] = ("live", nu)
                if d0 != 0:
                    s0 = eval_struct(abs(d0), best_c - bops - 1 - used_sub, vp_ctx, depth=1)
                    if s0 is None:
                        continue
                    used_sub += s0[0]
                    if used_sub + bops >= best_c:
                        continue
                    node_plan = ("bin", "+" if d0 > 0 else "-", node_plan, s0[2])
                node_plan = ("bin", "*", sm1[2], node_plan)
                if d1 != 0:
                    s1 = eval_struct(abs(d1), best_c - bops - 1 - used_sub, vp_ctx, depth=1)
                    if s1 is None:
                        continue
                    used_sub += s1[0]
                    if used_sub + bops >= best_c:
                        continue
                    node_plan = ("bin", "+" if d1 > 0 else "-", node_plan, s1[2])
                node_plan = ("bin", "*", sm2[2], node_plan)
                if d2 != 0:
                    s2 = eval_struct(abs(d2), best_c - bops - 1 - used_sub, vp_ctx, depth=1)
                    if s2 is None:
                        continue
                    used_sub += s2[0]
                    if used_sub + bops >= best_c:
                        continue
                    node_plan = ("bin", "+" if d2 > 0 else "-", node_plan, s2[2])
                tot_c = used_sub + bops
                if tot_c < best_c:
                    best_c = tot_c
                    best_pen = 280
                    best_p = node_plan

            fnm_cands.sort(key=lambda x: x[0])
            for _, nu, q1, aop, r1, g_val in fnm_cands[:8]:
                bops_f = 2 if q1 == 1 else 3
                if bops_f >= best_c:
                    continue
                sg = eval_struct(g_val, best_c - bops_f - 1, vp_ctx, depth=1)
                if sg is None or sg[0] + bops_f >= best_c:
                    continue
                if q1 == 1:
                    sr1 = eval_struct(r1, best_c - 3 - sg[0], vp_ctx, depth=1)
                    if sr1 is not None and sg[0] + sr1[0] + 2 < best_c:
                        best_c = sg[0] + sr1[0] + 2
                        best_pen = 290
                        best_p = ("bin", "*", ("bin", aop, ("live", nu), sr1[2]), sg[2])
                else:
                    sq1 = eval_struct(q1, best_c - 4 - sg[0], vp_ctx, depth=1)
                    if sq1 is None or sg[0] + sq1[0] + 3 >= best_c:
                        continue
                    sr1 = eval_struct(r1, best_c - 4 - sg[0] - sq1[0], vp_ctx, depth=1)
                    if sr1 is not None and sg[0] + sq1[0] + sr1[0] + 3 < best_c:
                        best_c = sg[0] + sq1[0] + sr1[0] + 3
                        best_pen = 290
                        best_p = (
                            "bin",
                            "*",
                            ("bin", aop, ("bin", "*", ("live", nu), sq1[2]), sr1[2]),
                            sg[2],
                        )

            gcd_cands.sort(key=lambda x: x[0])
            for _, nu, d1, d2 in gcd_cands[:4]:
                s1 = eval_struct(d1, best_c - 3, vp_ctx, depth=1)
                if s1 is None or s1[0] + 2 >= best_c:
                    continue
                s2 = eval_struct(d2, best_c - 3 - s1[0], vp_ctx, depth=1)
                if s2 is not None and s1[0] + s2[0] + 2 < best_c:
                    best_c = s1[0] + s2[0] + 2
                    best_pen = 310
                    best_p = ("bin", "*", ("bin", "/", ("live", nu), s1[2]), s2[2])

            rat_cands.sort(key=lambda x: x[0])
            for _, nu, a_c, b_c, e1, e2 in rat_cands[:4]:
                bops_r = 2 + (1 if e1 != 0 else 0) + (1 if e2 != 0 else 0)
                if bops_r >= best_c:
                    continue
                sb = eval_struct(b_c, best_c - bops_r - 1, vp_ctx, depth=1)
                if sb is None or sb[0] + bops_r >= best_c:
                    continue
                sa = eval_struct(a_c, best_c - bops_r - 1 - sb[0], vp_ctx, depth=1)
                if sa is None or sb[0] + sa[0] + bops_r >= best_c:
                    continue
                used_r = sb[0] + sa[0]
                np_r: tuple[Any, ...] = ("live", nu)
                if e1 != 0:
                    se1 = eval_struct(abs(e1), best_c - bops_r - 1 - used_r, vp_ctx, depth=1)
                    if se1 is None:
                        continue
                    used_r += se1[0]
                    if used_r + bops_r >= best_c:
                        continue
                    np_r = ("bin", "-" if e1 > 0 else "+", np_r, se1[2])
                np_r = ("bin", "*", ("bin", "/", np_r, sb[2]), sa[2])
                if e2 != 0:
                    se2 = eval_struct(abs(e2), best_c - bops_r - 1 - used_r, vp_ctx, depth=1)
                    if se2 is None:
                        continue
                    used_r += se2[0]
                    if used_r + bops_r >= best_c:
                        continue
                    np_r = ("bin", "+" if e2 > 0 else "-", np_r, se2[2])
                if used_r + bops_r < best_c:
                    best_c = used_r + bops_r
                    best_pen = 320
                    best_p = np_r

        # 3. Exact/near-square & balanced factor split (<= 52b)
        if best_c > 2 and 64 <= T and T.bit_length() <= 52 and depth <= 1:
            rt = math.isqrt(T)
            rr = rt if (T - rt * rt) <= ((rt + 1) * (rt + 1) - T) else (rt + 1)
            if rr >= 4 and rr * rr <= vlim:
                if rr * rr == T:
                    sr = eval_struct(rr, best_c - 2, vp_ctx, depth=depth + 1)
                    if sr is not None and sr[0] + 1 < best_c:
                        best_c = sr[0] + 1
                        best_pen = sr[1]
                        best_p = ("pow", sr[2], 2)
                elif (
                    depth == 0
                    and best_c > 3
                    and abs(T - rr * rr) <= min(2_048, max(32, rr // 50))
                ):
                    d = abs(T - rr * rr)
                    sr = eval_struct(rr, best_c - 3, vp_ctx, depth=1)
                    if sr is not None and sr[0] + 2 < best_c:
                        sd = eval_struct(d, best_c - 3 - sr[0], vp_ctx, depth=1)
                        if sd is not None and sr[0] + sd[0] + 2 < best_c:
                            best_c = sr[0] + sd[0] + 2
                            best_pen = sr[1] + sd[1]
                            best_p = (
                                "bin",
                                "+" if T > rr * rr else "-",
                                ("pow", sr[2], 2),
                                sd[2],
                            )
            if depth == 0 and best_c > 3:
                facs = factorize_int(T, fac_cache)
                if len(facs) >= 2:
                    for a_val, b_val in _balanced_factor_splits(facs, T)[:2]:
                        sa = eval_struct(a_val, best_c - 2, vp_ctx, depth=1)
                        if sa is None or sa[0] + 1 >= best_c:
                            continue
                        sb = eval_struct(b_val, best_c - 2 - sa[0], vp_ctx, depth=1)
                        if sb is not None and sa[0] + sb[0] + 1 < best_c:
                            best_c = sa[0] + sb[0] + 1
                            best_pen = sa[1] + sb[1]
                            best_p = ("bin", "*", sa[2], sb[2])

        # 4. Lightweight multibase fallback
        if best_p is None or (depth == 1 and best_c > 4 and T.bit_length() <= 40):
            bcap = min(cap, best_c - 1) if best_p is not None else cap
            if bcap >= 1:
                bm_res = pl.plan_value(T, cap=bcap, allow_3op_leaf=(depth == 0))
                if bm_res is not None and bm_res[0] < best_c:
                    best_c = bm_res[0]
                    best_pen = 0
                    best_p = ("beam2a", bm_res[1])

        return (best_c, best_pen, best_p) if best_p is not None else None

    def emit_bm_us(cur_dag: SSADag, mode: str, pay: Any, bm_ctx: tuple[Any, ...]) -> int:
        V_nids = bm_ctx[1]
        ec, eop, ea, eb = bm_ctx[3], bm_ctx[4], bm_ctx[5], bm_ctx[6]
        if mode == "bm4a":
            _, _, leaf_eid, term_op, term_arg, end_nid, r_par, r_kind, r_a, r_b, r_c, _, _ = pay
            return emit_beam_plan_4a(
                cur_dag,
                int(leaf_eid),
                int(term_op),
                int(term_arg),
                int(end_nid),
                r_par,
                r_kind,
                r_a,
                r_b,
                r_c,
                V_nids,
                ec,
                eop,
                ea,
                eb,
            )
        _, _, e1, e2, op12, e3, s3 = pay
        if e2 == -1:
            return emit_eid_4a(cur_dag, int(e1), V_nids, ec, eop, ea, eb)
        n1 = emit_eid_4a(cur_dag, int(e1), V_nids, ec, eop, ea, eb)
        n2 = emit_eid_4a(cur_dag, int(e2), V_nids, ec, eop, ea, eb)
        nw = cur_dag.add_op("+" if op12 == 0 else ("-" if op12 == 1 else "*"), n1, n2)
        if e3 == -1:
            return nw
        n3 = emit_eid_4a(cur_dag, int(e3), V_nids, ec, eop, ea, eb)
        return cur_dag.add_op("+" if s3 == 1 else "-", nw, n3)

    def eval_bm4a_single(
        T: int,
        cap: int,
        bm_ctx: tuple[Any, ...],
        *,
        run_us: bool = True,
        us_wr: int = 1,
        bw_override: int | None = None,
    ) -> tuple[int, int, str, Any] | None:
        (
            V,
            _,
            V_pen,
            ec,
            _,
            _,
            _,
            ep,
            sv,
            se,
            sc,
            sp,
            s1v,
            s1e,
            bl,
            bl01,
            hk,
            hi,
            dv,
            mv,
            md,
        ) = bm_ctx
        best: tuple[int, int, str, Any] | None = None
        bw_use = eff_beam_w if bw_override is None else bw_override
        res_b = backward_beam_mitm_4a(
            np.int64(T),
            V,
            V_pen,
            dv,
            mv,
            md,
            ec,
            ep,
            sv,
            se,
            sc,
            sp,
            s1v,
            s1e,
            bl,
            hk,
            hi,
            np.int64(vlim),
            min(cap, 12),
            bw_use,
            True,
            True,
            True,
        )
        if int(res_b[2]) != -1 and int(res_b[0]) <= cap:
            best = (int(res_b[0]), int(res_b[1]), "bm4a", res_b)
            cap = int(res_b[0])
        if run_us and cap >= 3 and len(V) >= 24:
            ru = search_unified_S_fast(
                np.int64(T),
                ec,
                ep,
                sv,
                se,
                sc,
                sp,
                bl,
                bl01,
                hk,
                hi,
                np.int64(vlim),
                min(cap, 8),
                us_wr,
            )
            if int(ru[2]) != -1 and (
                best is None or (int(ru[0]), int(ru[1])) < (best[0], best[1])
            ):
                best = (int(ru[0]), int(ru[1]), "us4a", ru)
        return best

    def _synth_value_list_on(
        cur_dag: SSADag,
        vals: list[int],
        max_cap: int,
        use_bm: bool = True,
        priority_set: set[int] | None = None,
        first_forced: int | None = None,
        fast_fe: bool = True,
    ) -> None:
        rem_v = [x for x in vals if x not in cur_dag.val_to_node and 1 <= x <= vlim]
        if first_forced is not None and first_forced in rem_v:
            vp_ctx = build_vp_ctx(cur_dag)
            best_f = None
            ev_s = eval_struct(first_forced, max_cap, vp_ctx, depth=0)
            if ev_s is not None:
                best_f = (ev_s[0], ev_s[1], "struct", ev_s[2], None)
            if use_bm and (best_f is None or best_f[0] >= 3):
                bm_ctx = build_bm_ctx(vp_ctx[0], fast_fe=fast_fe)
                ev_b = eval_bm4a_single(
                    first_forced, best_f[0] if best_f else max_cap, bm_ctx, run_us=True
                )
                if ev_b is not None and (
                    best_f is None or (ev_b[0], ev_b[1]) < (best_f[0], best_f[1])
                ):
                    best_f = (ev_b[0], ev_b[1], ev_b[2], ev_b[3], bm_ctx)
            if best_f is not None and best_f[0] <= max_cap:
                if best_f[2] == "struct":
                    emit_struct_plan(
                        cur_dag, best_f[3], vp_ctx[4], vp_ctx[6][3], vp_ctx[6][4], vp_ctx[6][5]
                    )
                else:
                    emit_bm_us(cur_dag, best_f[2], best_f[3], best_f[4])
            rem_v = [x for x in rem_v if x not in cur_dag.val_to_node]

        while rem_v:
            vp_ctx = build_vp_ctx(cur_dag)
            bm_ctx = None
            best_r: tuple[float, int, int, int, str, Any] | None = None
            for x in rem_v:
                prio = -0.35 if (priority_set and x in priority_set) else 0.0
                cap = best_r[1] if best_r else max_cap
                ev_s = eval_struct(x, cap, vp_ctx, depth=0)
                if ev_s is not None:
                    key = (ev_s[0] + prio, ev_s[0], ev_s[1])
                    if best_r is None or key < best_r[:3]:
                        best_r = (key[0], key[1], key[2], x, "struct", ev_s[2])
            if use_bm and (best_r is None or best_r[1] >= 3):
                bm_ctx = build_bm_ctx(vp_ctx[0], fast_fe=fast_fe)
                for x in rem_v:
                    prio = -0.35 if (priority_set and x in priority_set) else 0.0
                    cap = best_r[1] if best_r else max_cap
                    if cap <= 2:
                        break
                    ev_b = eval_bm4a_single(x, cap, bm_ctx, run_us=True)
                    if ev_b is not None:
                        key = (ev_b[0] + prio, ev_b[0], ev_b[1])
                        if best_r is None or key < best_r[:3]:
                            best_r = (key[0], key[1], key[2], x, ev_b[2], ev_b[3])
            if best_r is None or best_r[1] > max_cap:
                break
            if best_r[4] == "struct":
                emit_struct_plan(
                    cur_dag, best_r[5], vp_ctx[4], vp_ctx[6][3], vp_ctx[6][4], vp_ctx[6][5]
                )
            else:
                assert bm_ctx is not None
                emit_bm_us(cur_dag, best_r[4], best_r[5], bm_ctx)
            rem_v = [x for x in rem_v if x not in cur_dag.val_to_node]

    if init_dag is not None:
        dag = reorder_dag_low_pressure(init_dag if keep_init_dag_unpruned else init_dag.prune_to_targets())
        base_map = {nd.val: i for i, nd in enumerate(dag.nodes) if 1 <= nd.val <= 20_000}
        if len(base_map) < 2:
            base_map = {dag.nodes[i].val: i for i in range(dag.n_starts)}
    else:
        # --- Phase A: Front-End Optimizer (Master Binary Chain / Multi-Start Spine + L1) ---
        master_root: int | None = blueprint.get("master_root")
        master_max_val: int = blueprint.get("master_max_val", 0)
        one_op_hits: list[int] = list(blueprint.get("one_op_start_hits", []))
        if frontend_mode in ("master_chain_trim", "master_chain_full") and master_root is not None:
            m_cap = (
                master_max_val
                if (frontend_mode == "master_chain_trim" and master_max_val > 0)
                else None
            )
            _emit_master_chain(dag, master_root, max_val=m_cap)
            extra_small = sorted(set(one_op_hits) | (set(override_spine) if override_spine else set()))
            extra_small = [x for x in extra_small if x not in dag.val_to_node and 3 <= x <= 150_000]
            if extra_small:
                _synth_value_list_on(dag, extra_small, max_cap=3, use_bm=False, fast_fe=True)
            rem_l1 = [r for r in l1_roots if r not in dag.val_to_node]
            if master_root in rem_l1:
                _synth_value_list_on(dag, [master_root], max_cap=10, use_bm=True, fast_fe=False)
                rem_l1 = [r for r in l1_roots if r not in dag.val_to_node]
            if rem_l1:
                _synth_value_list_on(dag, rem_l1, max_cap=14, use_bm=True, fast_fe=False)
        elif frontend_mode == "multistart" and (l1_roots or mult_spine):
            all_fe = sorted(set(mult_spine) | set(l1_roots))
            sp_set = set(mult_spine)
            fe_trials: list[tuple[str, int | None]] = [
                ("joint", None),
                ("spine_first", None),
                ("l1_first", None),
            ]
            for r in l1_roots[:2]:
                fe_trials.append(("joint", r))

            best_fe_dag: SSADag | None = None
            best_fe_ops = 10**9
            for mode_t, forced_v in fe_trials:
                d_t, _ = _make_base_dag(init_base_size, seed)
                if mode_t == "spine_first":
                    if mult_spine:
                        _synth_value_list_on(d_t, mult_spine, max_cap=7, use_bm=True, fast_fe=True)
                    if l1_roots:
                        _synth_value_list_on(d_t, l1_roots, max_cap=14, use_bm=True, fast_fe=False)
                elif mode_t == "l1_first":
                    if l1_roots:
                        _synth_value_list_on(d_t, l1_roots, max_cap=14, use_bm=True, fast_fe=False)
                    if mult_spine:
                        _synth_value_list_on(d_t, mult_spine, max_cap=7, use_bm=True, fast_fe=True)
                else:
                    _synth_value_list_on(
                        d_t,
                        all_fe,
                        max_cap=14,
                        use_bm=True,
                        priority_set=sp_set,
                        first_forced=forced_v,
                        fast_fe=False,
                    )
                if all(r in d_t.val_to_node for r in l1_roots):
                    n_built = sum(1 for v in all_fe if v in d_t.val_to_node)
                    score_fe = d_t.op_count() + 4 * (len(all_fe) - n_built)
                    if score_fe < best_fe_ops:
                        best_fe_ops = score_fe
                        best_fe_dag = d_t
            if best_fe_dag is not None:
                dag = best_fe_dag
        elif frontend_mode == "spine_first":
            if mult_spine:
                _synth_value_list_on(dag, mult_spine, max_cap=7, use_bm=True, fast_fe=True)
            if l1_roots:
                _synth_value_list_on(dag, l1_roots, max_cap=14, use_bm=True, fast_fe=False)
        elif frontend_mode == "l1_first":
            if l1_roots:
                _synth_value_list_on(dag, l1_roots, max_cap=14, use_bm=True, fast_fe=False)
            if mult_spine:
                _synth_value_list_on(dag, mult_spine, max_cap=7, use_bm=True, fast_fe=True)
        else:
            all_fe = sorted(set(mult_spine) | set(l1_roots))
            if all_fe:
                _synth_value_list_on(
                    dag, all_fe, max_cap=14, use_bm=True, priority_set=set(mult_spine), fast_fe=False
                )

        # Materialize L2 products, CF extra backbones, scaled hubs & empirical hubs
        if prebuild_l2 and l2_prods:
            for pr in l2_prods:
                if pr in dag.val_to_node or pr > vlim:
                    continue
                emitted = False
                for r in l1_roots:
                    if pr % r == 0 and (pr // r) in dag.val_to_node and r in dag.val_to_node:
                        dag.add_op("*", dag.val_to_node[r], dag.val_to_node[pr // r])
                        emitted = True
                        break
                if not emitted:
                    vp_ctx = build_vp_ctx(dag)
                    ev = eval_struct(pr, 4, vp_ctx, depth=0)
                    if ev is not None and ev[0] <= 3:
                        emit_struct_plan(
                            dag, ev[2], vp_ctx[4], vp_ctx[6][3], vp_ctx[6][4], vp_ctx[6][5]
                        )
        if cf_extra:
            _synth_value_list_on(dag, cf_extra, max_cap=14, use_bm=True, fast_fe=False)
        if prebuild_hubs and scaled_hubs:
            for h_val, pr, g in scaled_hubs:
                if h_val in dag.val_to_node or h_val > vlim:
                    continue
                if pr in dag.val_to_node and g in dag.val_to_node:
                    dag.add_op("*", dag.val_to_node[pr], dag.val_to_node[g])
        if extra_hubs:
            for hv in extra_hubs:
                if hv in dag.val_to_node or hv > vlim:
                    continue
                vp_ctx = build_vp_ctx(dag)
                ev = eval_struct(hv, extra_hubs_cost_cap, vp_ctx, depth=0)
                if ev is not None and ev[0] <= extra_hubs_cost_cap:
                    emit_struct_plan(dag, ev[2], vp_ctx[4], vp_ctx[6][3], vp_ctx[6][4], vp_ctx[6][5])

    # --- Phase B: Unified Target Synthesis (cheapest | l2_grouped | random_tie) ---
    pending = [t for t in targets if t not in dag.val_to_node]
    rng_b = np.random.default_rng(seed + 4242)
    l2_batch_queue: list[list[int]] = []
    if phase_b_order == "l2_grouped" and l2_groups:
        assigned: set[int] = set()
        for _, grp in sorted(l2_groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            g_pend = [t for t in grp if t in targets_set and t not in assigned]
            if g_pend:
                l2_batch_queue.append(g_pend)
                assigned.update(g_pend)
        leftover = [t for t in targets if t not in assigned]
        if leftover:
            l2_batch_queue.append(leftover)

    rnd = 0
    in_random_tail = False
    while pending:
        rnd += 1
        if rnd > 1 and rnd % 5 == 0:
            dag = reorder_dag_low_pressure(dag)
        vp_ctx = build_vp_ctx(dag)

        active_pend = pending
        if phase_b_order == "l2_grouped" and l2_batch_queue:
            while l2_batch_queue:
                cur_b = [t for t in l2_batch_queue[0] if t not in dag.val_to_node]
                if cur_b:
                    active_pend = cur_b
                    break
                l2_batch_queue.pop(0)

        best_ch: tuple[int, int, int, str, Any] | None = None
        tied_cands: list[tuple[int, int, int, str, Any]] = []
        for t in active_pend:
            cap = best_ch[0] if best_ch is not None else 18
            ev = eval_struct(t, cap, vp_ctx, depth=0, lean_vp=in_random_tail)
            if ev is not None:
                cand_t = (ev[0], ev[1], t, "struct", ev[2])
                if phase_b_order == "random_tie":
                    if best_ch is None or ev[0] < best_ch[0]:
                        best_ch = cand_t
                        tied_cands = [cand_t]
                    elif ev[0] == best_ch[0]:
                        tied_cands.append(cand_t)
                elif best_ch is None or (ev[0], ev[1]) < (best_ch[0], best_ch[1]):
                    best_ch = cand_t

        bm_ctx = None
        bm_thresh = 3 if (max_t_bits <= 42 and not in_random_tail) else 4
        if best_ch is None or best_ch[0] >= bm_thresh:
            in_random_tail = best_ch is None or best_ch[0] >= 6
            use_tail_fast = in_random_tail and max_t_bits >= 54 and len(active_pend) > 8
            bm_ctx = build_bm_ctx(vp_ctx[0], tail_cap=use_tail_fast)
            bm_cands = active_pend[:8] if use_tail_fast else active_pend
            bw_now = min(64, eff_beam_w) if use_tail_fast else eff_beam_w
            ranked_us: list[tuple[int, int, int]] = []
            for t in bm_cands:
                cap = best_ch[0] if best_ch is not None else 15
                if cap <= 2:
                    break
                ev_b = eval_bm4a_single(t, cap, bm_ctx, run_us=False, bw_override=bw_now)
                if ev_b is not None:
                    ranked_us.append((ev_b[0], ev_b[1], t))
                    cand_b = (ev_b[0], ev_b[1], t, ev_b[2], ev_b[3])
                    if phase_b_order == "random_tie":
                        if best_ch is None or ev_b[0] < best_ch[0]:
                            best_ch = cand_b
                            tied_cands = [cand_b]
                        elif ev_b[0] == best_ch[0]:
                            tied_cands.append(cand_b)
                    elif best_ch is None or (ev_b[0], ev_b[1]) < (best_ch[0], best_ch[1]):
                        best_ch = cand_b
                else:
                    ranked_us.append((20, t.bit_length(), t))
            if len(bm_ctx[0]) >= 24:
                us_k = len(bm_cands) if max_t_bits <= 48 else (4 if use_tail_fast else us_top_k)
                ranked_us.sort()
                (
                    _,
                    _,
                    _,
                    ec,
                    _,
                    _,
                    _,
                    ep,
                    sv,
                    se,
                    sc,
                    sp,
                    _,
                    _,
                    bl,
                    bl01,
                    hk,
                    hi,
                    _,
                    _,
                    _,
                ) = bm_ctx
                for _, _, t in ranked_us[:us_k]:
                    cap = best_ch[0] if best_ch is not None else 9
                    if cap < 3:
                        break
                    ru = search_unified_S_fast(
                        np.int64(t),
                        ec,
                        ep,
                        sv,
                        se,
                        sc,
                        sp,
                        bl,
                        bl01,
                        hk,
                        hi,
                        np.int64(vlim),
                        min(cap, 8),
                        1,
                    )
                    if int(ru[2]) != -1:
                        cand_u = (int(ru[0]), int(ru[1]), t, "us4a", ru)
                        if phase_b_order == "random_tie":
                            if best_ch is None or int(ru[0]) < best_ch[0]:
                                best_ch = cand_u
                                tied_cands = [cand_u]
                            elif int(ru[0]) == best_ch[0]:
                                tied_cands.append(cand_u)
                        elif best_ch is None or (int(ru[0]), int(ru[1])) < (best_ch[0], best_ch[1]):
                            best_ch = cand_u
        else:
            in_random_tail = False

        if phase_b_order == "random_tie" and len(tied_cands) > 1:
            best_ch = tied_cands[int(rng_b.integers(0, len(tied_cands)))]

        if best_ch is None:
            t0 = active_pend[0]
            bm_res = vp_ctx[2].plan_value(t0, cap=36, allow_3op_leaf=True)
            if bm_res is None:
                return (None, None) if return_dag else None
            nid = emit_synth_plan_to_ssa(dag, bm_res[1])
            if dag.nodes[nid].val != t0:
                return (None, None) if return_dag else None
        else:
            _, _, t_star, mode, pay = best_ch
            if mode == "struct":
                nid = emit_struct_plan(
                    dag, pay, vp_ctx[4], vp_ctx[6][3], vp_ctx[6][4], vp_ctx[6][5]
                )
            else:
                assert bm_ctx is not None
                nid = emit_bm_us(dag, mode, pay, bm_ctx)
            if dag.nodes[nid].val != t_star:
                return (None, None) if return_dag else None

        pending = [t for t in pending if t not in dag.val_to_node]

    dag = reorder_dag_low_pressure(dag.prune_to_targets())

    # --- Phase C: Super-LNS ---
    def _resynth_hybrid(d_safe: SSADag, val: int, budget: int, us_wr: int | None = None) -> int | None:
        if budget <= 0:
            return None
        wr_eff = us_wr_lns if us_wr is None else us_wr
        vp_ctx = build_vp_ctx(d_safe)
        best: tuple[int, int, str, Any, Any] | None = None
        ev_s = eval_struct(val, budget, vp_ctx, depth=0)
        if ev_s is not None and ev_s[0] <= budget:
            best = (ev_s[0], ev_s[1], "struct", ev_s[2], None)
        if best is None or best[0] >= 3:
            bcap = min(budget, (best[0] if best else budget), 11)
            if bcap >= 2:
                bm_ctx = build_bm_ctx(vp_ctx[0])
                ev_b = eval_bm4a_single(val, bcap, bm_ctx, run_us=True, us_wr=wr_eff)
                if ev_b is not None and ev_b[0] <= budget:
                    if best is None or (ev_b[0], ev_b[1]) < (best[0], best[1]):
                        best = (ev_b[0], ev_b[1], ev_b[2], ev_b[3], bm_ctx)
        if best is None:
            return None
        if best[2] == "struct":
            return emit_struct_plan(
                d_safe, best[3], vp_ctx[4], vp_ctx[6][3], vp_ctx[6][4], vp_ctx[6][5]
            )
        return emit_bm_us(d_safe, best[2], best[3], best[4])

    def _ripup_target_subset(cur_dag: SSADag, cl_tgts: set[int], try_reverse: bool = True) -> SSADag:
        cur_ops = cur_dag.op_count()
        dag_wo0 = reorder_dag_low_pressure(prune_dag_excluding(cur_dag, targets_set - cl_tgts))
        cl_budget = cur_ops - dag_wo0.op_count()
        if cl_budget <= len(cl_tgts) + 1:
            return cur_dag
        orders = (
            ("cheapest", "largest_first")
            if (try_reverse and len(cl_tgts) <= 5)
            else ("cheapest",)
        )
        best_dag = cur_dag
        best_ops = cur_ops
        for ord_mode in orders:
            dag_wo = reorder_dag_low_pressure(prune_dag_excluding(cur_dag, targets_set - cl_tgts))
            rem_cl = sorted(
                (t for t in cl_tgts if t not in dag_wo.val_to_node),
                reverse=(ord_mode == "largest_first"),
            )
            base_ops = dag_wo.op_count()
            ok_cl = True
            while rem_cl:
                used = dag_wo.op_count() - base_ops
                left_b = best_ops - base_ops - used - 1
                if left_b <= 0:
                    ok_cl = False
                    break
                vp_ctx = build_vp_ctx(dag_wo)
                bm_ctx = None
                best_ct = None
                cands_now = [rem_cl[0]] if ord_mode == "largest_first" else rem_cl
                for tv in cands_now:
                    cap_s = min(left_b, best_ct[0] if best_ct else left_b)
                    ev_s = eval_struct(tv, cap_s, vp_ctx, depth=0)
                    if ev_s is not None and (
                        best_ct is None or (ev_s[0], ev_s[1]) < (best_ct[0], best_ct[1])
                    ):
                        best_ct = (ev_s[0], ev_s[1], tv, "struct", ev_s[2])
                if best_ct is None or best_ct[0] >= 3:
                    bm_ctx = build_bm_ctx(vp_ctx[0])
                    for tv in cands_now:
                        bcap = min(left_b, best_ct[0] if best_ct else left_b, 11)
                        if bcap <= 1:
                            break
                        ev_b = eval_bm4a_single(
                            tv, bcap, bm_ctx, run_us=(bcap >= 3), us_wr=us_wr_lns
                        )
                        if ev_b is not None and (
                            best_ct is None or (ev_b[0], ev_b[1]) < (best_ct[0], best_ct[1])
                        ):
                            best_ct = (ev_b[0], ev_b[1], tv, ev_b[2], ev_b[3])
                if best_ct is None:
                    ok_cl = False
                    break
                if best_ct[3] == "struct":
                    emit_struct_plan(
                        dag_wo, best_ct[4], vp_ctx[4], vp_ctx[6][3], vp_ctx[6][4], vp_ctx[6][5]
                    )
                else:
                    assert bm_ctx is not None
                    emit_bm_us(dag_wo, best_ct[3], best_ct[4], bm_ctx)
                rem_cl = [t for t in rem_cl if t not in dag_wo.val_to_node]
            if ok_cl and all(x in dag_wo.val_to_node for x in targets_set):
                cand = dag_wo.prune_to_targets()
                if cand.op_count() < best_ops:
                    best_ops = cand.op_count()
                    best_dag = reorder_dag_low_pressure(cand)
        return best_dag

    t_lns0 = time.perf_counter()
    for _lns_round in range(lns_passes):
        if lns_time_cap > 0 and (time.perf_counter() - t_lns0) >= lns_time_cap:
            break
        ops_before = dag.op_count()

        # C1. Internal Non-Target Node Rip-Up
        dag = ripup_internal_nodes(
            dag,
            targets_set,
            _resynth_hybrid,
            max_passes=5 if do_deep_lns else 2,
            min_cone=2 if do_deep_lns else 3,
            max_attempts=18 if do_deep_lns else 10,
        )
        dag = reorder_dag_low_pressure(dag)
        if lns_time_cap > 0 and (time.perf_counter() - t_lns0) >= lns_time_cap:
            break

        # C2. Single-Target Rip-Up
        for _ in range(2):
            improved = False
            cur_ops = dag.op_count()
            t_excl_all = [
                (cur_ops - reachable_op_count(dag, targets_set - {tv}), tv) for tv in targets_set
            ]
            for e, tv in t_excl_all:
                if e != 2:
                    continue
                cur_ops = dag.op_count()
                dag_wo = reorder_dag_low_pressure(prune_dag_excluding(dag, targets_set - {tv}))
                if cur_ops - dag_wo.op_count() != 2 or tv in dag_wo.val_to_node:
                    continue
                vp_ctx = build_vp_ctx(dag_wo)
                ev1 = eval_struct(tv, 1, vp_ctx, depth=0, lean_vp=True)
                if ev1 is not None and ev1[0] <= 1:
                    emit_struct_plan(
                        dag_wo, ev1[2], vp_ctx[4], vp_ctx[6][3], vp_ctx[6][4], vp_ctx[6][5]
                    )
                    cand = dag_wo.prune_to_targets()
                    if cand.op_count() < cur_ops and all(x in cand.val_to_node for x in targets_set):
                        dag = reorder_dag_low_pressure(cand)
                        improved = True

            cur_ops = dag.op_count()
            t_excl = [
                (cur_ops - reachable_op_count(dag, targets_set - {tv}), tv) for tv in targets_set
            ]
            t_excl = [(e, tv) for e, tv in t_excl if e >= 3]
            t_excl.sort(reverse=True)
            for _, tv in t_excl[: (14 if do_deep_lns else 8)]:
                if lns_time_cap > 0 and (time.perf_counter() - t_lns0) >= lns_time_cap:
                    break
                cur_ops = dag.op_count()
                dag_wo = reorder_dag_low_pressure(prune_dag_excluding(dag, targets_set - {tv}))
                budget = cur_ops - dag_wo.op_count()
                if budget <= 2 or tv in dag_wo.val_to_node:
                    continue
                nid_new = _resynth_hybrid(dag_wo, tv, budget - 1)
                if nid_new is not None:
                    cand = dag_wo.prune_to_targets()
                    if cand.op_count() < cur_ops and all(x in cand.val_to_node for x in targets_set):
                        dag = reorder_dag_low_pressure(cand)
                        improved = True
            if not improved or (lns_time_cap > 0 and (time.perf_counter() - t_lns0) >= lns_time_cap):
                break

        # C3. Coupled Cluster / Internal-Node Bypass LNS
        if len(targets_set) >= 3 and (
            lns_time_cap <= 0 or (time.perf_counter() - t_lns0) < lns_time_cap
        ):
            N = len(dag.nodes)
            children: dict[int, list[int]] = collections.defaultdict(list)
            for nid in range(dag.n_starts, N):
                nd = dag.nodes[nid]
                children[nd.src1].append(nid)
                if nd.src2 != nd.src1:
                    children[nd.src2].append(nid)
            clusters: list[tuple[int, set[int]]] = []
            seen_cl: set[frozenset[int]] = set()
            max_sz = 6 if do_deep_lns else 4
            min_extra = 2 if do_deep_lns else 3
            for u in range(dag.n_starts, N):
                desc = {u}
                st = [u]
                while st:
                    c = st.pop()
                    for ch in children[c]:
                        if ch not in desc:
                            desc.add(ch)
                            st.append(ch)
                dep_tgts = {dag.nodes[d].val for d in desc if dag.nodes[d].val in targets_set}
                if 2 <= len(dep_tgts) <= max_sz:
                    fk = frozenset(dep_tgts)
                    if fk not in seen_cl:
                        seen_cl.add(fk)
                        excl = dag.op_count() - reachable_op_count(dag, targets_set - dep_tgts)
                        if excl >= len(dep_tgts) + min_extra:
                            clusters.append((excl - len(dep_tgts), dep_tgts))

            if do_deep_lns:
                for grp in l2_groups.values():
                    if 2 <= len(grp) <= max_sz:
                        gset = set(grp) & targets_set
                        fk = frozenset(gset)
                        if len(gset) >= 2 and fk not in seen_cl:
                            seen_cl.add(fk)
                            excl = dag.op_count() - reachable_op_count(dag, targets_set - gset)
                            if excl >= len(gset) + min_extra:
                                clusters.append((excl - len(gset), gset))

                cur_ops = dag.op_count()
                t_ex = sorted(
                    ((cur_ops - reachable_op_count(dag, targets_set - {tv}), tv) for tv in targets_set),
                    reverse=True,
                )
                top_exp = [tv for e, tv in t_ex[:5] if e >= 3]
                for i in range(len(top_exp)):
                    for j in range(i + 1, len(top_exp)):
                        pset = {top_exp[i], top_exp[j]}
                        fk = frozenset(pset)
                        if fk not in seen_cl:
                            seen_cl.add(fk)
                            excl = cur_ops - reachable_op_count(dag, targets_set - pset)
                            if excl >= 6:
                                clusters.append((excl - 2, pset))

            clusters.sort(key=lambda x: -x[0])
            max_cl = 7 if do_deep_lns else 4
            for _, cl_tgts in clusters[:max_cl]:
                if lns_time_cap > 0 and (time.perf_counter() - t_lns0) >= lns_time_cap:
                    break
                dag = _ripup_target_subset(dag, cl_tgts, try_reverse=do_deep_lns)

        # C4. Smart Co-Dependent Neighborhood Ruin-and-Recreate
        if (
            ruin_iters > 0
            and len(targets_set) >= 5
            and (lns_time_cap <= 0 or (time.perf_counter() - t_lns0) < lns_time_cap)
        ):
            rng = np.random.default_rng(seed + 1009 * _lns_round)
            tgt_to_grp: dict[int, list[int]] = {}
            for grp in l2_groups.values():
                g_in = [t for t in grp if t in targets_set]
                for t in g_in:
                    tgt_to_grp[t] = g_in
            for _ri in range(ruin_iters):
                if lns_time_cap > 0 and (time.perf_counter() - t_lns0) >= lns_time_cap:
                    break
                cur_ops = dag.op_count()
                t_ex = [
                    (max(1, cur_ops - reachable_op_count(dag, targets_set - {tv})), tv)
                    for tv in targets_set
                ]
                weights = np.array([e * e for e, _ in t_ex], dtype=np.float64)
                weights /= weights.sum()
                seed_t = t_ex[int(rng.choice(len(t_ex), p=weights))][1]
                rset = {seed_t}
                nbrs = [x for x in tgt_to_grp.get(seed_t, []) if x != seed_t]
                rng.shuffle(nbrs)
                k_target = int(rng.integers(3, min(6, len(t_ex))))
                for nb in nbrs:
                    if len(rset) >= k_target:
                        break
                    rset.add(nb)
                while len(rset) < k_target:
                    pick = t_ex[int(rng.choice(len(t_ex), p=weights))][1]
                    rset.add(pick)
                dag = _ripup_target_subset(dag, rset, try_reverse=False)

        if dag.op_count() >= ops_before:
            break

    prog = compile_best_ssa(puzzle, dag)
    if return_dag:
        return prog, dag
    return prog


def solve_portfolio_v2(puzzle: Puzzle) -> tuple[list[Instruction] | None, str, dict[str, Any]]:
    """Production Phase 5A Structured DAG Portfolio v2.4 (~15-35s single-thread CPU/puzzle)."""
    rem = puzzle.remaining_targets
    if not rem:
        return [], "already_satisfied", {
            "mult_spine": [],
            "one_op_start_hits": [],
            "desired_small": set(),
            "l1_roots": [],
            "l2_prods": [],
            "cf_extra": [],
            "cf_rich": [],
            "scaled_hubs": [],
            "l2_groups": {},
            "master_root": None,
            "master_chain_score": 0,
            "master_max_val": 0,
            "n_explained": 0,
            "n_targets": 0,
            "mdl_saving": 0.0,
        }
    fac_cache: dict[int, tuple[int, ...]] = {}
    bp = mine_structured_blueprint_v2(puzzle, fac_cache=fac_cache)
    if (
        not puzzle.starting_values
        or puzzle.value_limit < 16
        or puzzle.registers < 12
        or puzzle.value_limit > _INT64_SAFE_LIMIT
    ):
        return None, "", bp

    t_start = time.perf_counter()
    best_prog: list[Instruction] | None = None
    best_dag: SSADag | None = None
    best_name = ""

    ts = sorted(rem)
    max_bits = ts[-1].bit_length()
    is_mostly_struct = (bp["n_explained"] >= bp["n_targets"] * 0.65) or (max_bits <= 52)
    targets_set = set(ts)
    master_root = bp.get("master_root")
    chain_set = set(_bin_chain_steps(master_root)) if master_root is not None else set()
    sp_plus = sorted(set(bp["mult_spine"]) | set(bp.get("one_op_start_hits", [])))

    def _try(prog: list[Instruction] | None, dag: SSADag | None, name: str) -> None:
        nonlocal best_prog, best_dag, best_name
        if prog is not None and verify_program(puzzle, prog).valid:
            if best_prog is None or len(prog) < len(best_prog):
                best_prog = prog
                best_dag = dag
                best_name = name

    # --- Stage A: Fast Zero-LNS Multi-Start Rollouts (~6-18s total) ---
    if master_root is not None:
        p_mt, d_mt = solve_structured_v2(
            puzzle,
            blueprint=bp,
            frontend_mode="master_chain_trim",
            prebuild_l2=True,
            prebuild_hubs=True,
            lns_passes=0,
            fac_cache=fac_cache,
            return_dag=True,
        )
        _try(p_mt, d_mt, "struct_v24:mchain_trim")

        if is_mostly_struct and bp.get("l2_groups") and (time.perf_counter() - t_start) < 18.0:
            p_lg, d_lg = solve_structured_v2(
                puzzle,
                blueprint=bp,
                frontend_mode="master_chain_trim",
                phase_b_order="l2_grouped",
                prebuild_l2=True,
                prebuild_hubs=True,
                lns_passes=0,
                fac_cache=fac_cache,
                return_dag=True,
            )
            _try(p_lg, d_lg, "struct_v24:mchain_l2grp")

        if is_mostly_struct and (time.perf_counter() - t_start) < 16.0:
            p_rt, d_rt = solve_structured_v2(
                puzzle,
                blueprint=bp,
                frontend_mode="master_chain_trim",
                phase_b_order="random_tie",
                prebuild_l2=True,
                prebuild_hubs=True,
                lns_passes=0,
                seed=11,
                fac_cache=fac_cache,
                return_dag=True,
            )
            _try(p_rt, d_rt, "struct_v24:mchain_rt")

        if is_mostly_struct and best_dag is not None and (time.perf_counter() - t_start) < 18.0:
            emp_extra_sp = _extract_empirical_spine(
                best_dag, targets_set, bp["l1_roots"], max_nodes=5, exclude_set=chain_set
            )
            emp_hubs = _extract_empirical_hubs(
                best_dag, targets_set, bp["l1_roots"], bp["l2_prods"], max_hubs=4
            )
            if emp_extra_sp or emp_hubs:
                p_bmc, d_bmc = solve_structured_v2(
                    puzzle,
                    blueprint=bp,
                    override_spine=emp_extra_sp,
                    extra_hubs=emp_hubs,
                    frontend_mode="master_chain_trim",
                    prebuild_l2=True,
                    prebuild_hubs=True,
                    lns_passes=0,
                    fac_cache=fac_cache,
                    return_dag=True,
                )
                _try(p_bmc, d_bmc, "struct_v24:boot_mc")

        if is_mostly_struct and (time.perf_counter() - t_start) < 16.0:
            p_sf, d_sf = solve_structured_v2(
                puzzle,
                blueprint=bp,
                override_spine=sp_plus,
                frontend_mode="spine_first",
                prebuild_l2=True,
                prebuild_hubs=False,
                lns_passes=0,
                fac_cache=fac_cache,
                return_dag=True,
            )
            _try(p_sf, d_sf, "struct_v24:sp_first")

            if d_sf is not None and best_dag is not None and (time.perf_counter() - t_start) < 18.0:
                emp_sp = _extract_empirical_spine(best_dag, targets_set, bp["l1_roots"], max_nodes=7)
                if emp_sp and set(emp_sp) != set(sp_plus):
                    p_bms, d_bms = solve_structured_v2(
                        puzzle,
                        blueprint=bp,
                        override_spine=emp_sp,
                        frontend_mode="joint",
                        prebuild_l2=True,
                        prebuild_hubs=False,
                        lns_passes=0,
                        fac_cache=fac_cache,
                        return_dag=True,
                    )
                    _try(p_bms, d_bms, "struct_v24:boot_joint")
    else:
        cf_strict = list(bp.get("cf_extra", []))
        cf_rich = list(bp.get("cf_rich", cf_strict))
        p1, d1 = solve_structured_v2(
            puzzle,
            blueprint=bp,
            override_spine=sp_plus,
            override_cf=cf_strict,
            frontend_mode="joint",
            prebuild_l2=True,
            prebuild_hubs=True,
            lns_passes=0,
            fac_cache=fac_cache,
            return_dag=True,
        )
        _try(p1, d1, "struct_v25:joint_cf")

        if best_dag is not None and (time.perf_counter() - t_start) < 16.0:
            emp_sp = _extract_empirical_spine(best_dag, targets_set, bp["l1_roots"], max_nodes=7)
            emp_hubs = _extract_empirical_hubs(
                best_dag, targets_set, bp["l1_roots"], bp["l2_prods"], max_hubs=3
            )
            if emp_sp or emp_hubs:
                p2, d2 = solve_structured_v2(
                    puzzle,
                    blueprint=bp,
                    override_spine=emp_sp,
                    override_cf=cf_strict,
                    extra_hubs=emp_hubs,
                    frontend_mode="joint",
                    prebuild_l2=True,
                    prebuild_hubs=False,
                    lns_passes=0,
                    fac_cache=fac_cache,
                    return_dag=True,
                )
                _try(p2, d2, "struct_v25:boot_cf")

        if is_mostly_struct and (time.perf_counter() - t_start) < 18.0:
            p3, d3 = solve_structured_v2(
                puzzle,
                blueprint=bp,
                override_spine=sp_plus,
                override_cf=cf_strict,
                frontend_mode="joint",
                phase_b_order="random_tie",
                prebuild_l2=True,
                prebuild_hubs=True,
                lns_passes=0,
                seed=17,
                fac_cache=fac_cache,
                return_dag=True,
            )
            _try(p3, d3, "struct_v25:joint_rt")

        if (
            is_mostly_struct
            and cf_rich
            and set(cf_rich) != set(cf_strict)
            and (time.perf_counter() - t_start) < 22.0
        ):
            p_rc, d_rc = solve_structured_v2(
                puzzle,
                blueprint=bp,
                override_spine=sp_plus,
                override_cf=cf_rich,
                frontend_mode="joint",
                prebuild_l2=True,
                prebuild_hubs=True,
                lns_passes=0,
                fac_cache=fac_cache,
                return_dag=True,
            )
            _try(p_rc, d_rc, "struct_v25:joint_cfrich")
            if d_rc is not None and (time.perf_counter() - t_start) < 26.0:
                emp_sp_r = _extract_empirical_spine(d_rc, targets_set, bp["l1_roots"], max_nodes=7)
                emp_hubs_r = _extract_empirical_hubs(
                    d_rc, targets_set, bp["l1_roots"], bp["l2_prods"], max_hubs=3
                )
                if emp_sp_r or emp_hubs_r:
                    p_brc, d_brc = solve_structured_v2(
                        puzzle,
                        blueprint=bp,
                        override_spine=emp_sp_r,
                        override_cf=cf_rich,
                        extra_hubs=emp_hubs_r,
                        frontend_mode="joint",
                        prebuild_l2=True,
                        prebuild_hubs=False,
                        lns_passes=0,
                        fac_cache=fac_cache,
                        return_dag=True,
                    )
                    _try(p_brc, d_brc, "struct_v25:boot_cfrich")

    # --- Stage B: Time-Budgeted Sharp Final Super-LNS Polish ONCE on Winning DAG ---
    if best_dag is not None and best_prog is not None:
        pol_cap = 15.0 if is_mostly_struct else 7.0
        p_pol, d_pol = solve_structured_v2(
            puzzle,
            blueprint=bp,
            init_dag=best_dag,
            lns_passes=2 if is_mostly_struct else 1,
            do_deep_lns=True,
            ruin_iters=4 if is_mostly_struct else 0,
            us_wr_lns=1,
            lns_time_cap=pol_cap,
            fac_cache=fac_cache,
            return_dag=True,
        )
        if p_pol is not None and verify_program(puzzle, p_pol).valid and len(p_pol) < len(best_prog):
            best_prog = p_pol
            best_dag = d_pol
            best_name = best_name + "+pol"

    return best_prog, best_name, bp


# ---------------------------------------------------------------------------
# Multi-Process Sweep & Production CLI
# ---------------------------------------------------------------------------

def _solve_one_worker(
    puzzle: Puzzle,
) -> tuple[str, list[Instruction] | None, str, float, list[int], int | None]:
    t0 = time.perf_counter()
    prog, strat, bp = solve_portfolio_v2(puzzle)
    dt = time.perf_counter() - t0
    return puzzle.id, prog, strat, dt, list(bp.get("l1_roots", [])), bp.get("master_root")


def run_structured_5a_sweep(
    puzzles: Sequence[Puzzle],
    store: SolutionStore,
    *,
    workers: int = 10,
    all_puzzles: Sequence[Puzzle] | None = None,
) -> tuple[int, int]:
    """Run Phase 5A structured solver across puzzles in parallel and monotonically persist improvements."""
    if not puzzles:
        return 0, 0

    # Warm up Numba cache once in the parent before spawning workers to avoid concurrent cache writes.
    warmup_numba_4a()

    p_map = {p.id: p for p in puzzles}
    improved_cnt = 0
    saved_ops = 0
    done_cnt = 0
    t_all = time.perf_counter()
    n_tot = len(puzzles)

    def _handle_result(
        pid: str,
        prog: list[Instruction] | None,
        strat: str,
        dt: float,
        l1_roots: list[int],
        master_root: int | None,
    ) -> None:
        nonlocal improved_cnt, saved_ops, done_cnt
        done_cnt += 1
        p = p_map[pid]
        rec = store.get(pid)
        old_s = rec.steps if rec is not None else 10**9
        if prog is not None and len(prog) < old_s:
            solver_tag = f"phase5a_{strat}" if strat else "phase5a_struct_v24"
            ur = store.update(p, prog, solver=solver_tag)
            if ur.status in ("improved", "added"):
                d = (old_s - len(prog)) if old_s < 10**8 else 0
                saved_ops += d
                improved_cnt += 1
                mc_s = f"mc={master_root}" if master_root is not None else "mc=None"
                print(
                    f"[{done_cnt:4d}/{n_tot}] {pid}: {old_s:3d} -> {len(prog):3d} (-{d:2d}) "
                    f"| {dt:4.1f}s | {strat} | {mc_s} L1={len(l1_roots)} | cum=-{saved_ops}",
                    flush=True,
                )
                return
        if done_cnt % 25 == 0 or done_cnt == n_tot:
            elapsed = time.perf_counter() - t_all
            rate = done_cnt / max(elapsed, 1e-6)
            eta = (n_tot - done_cnt) / max(rate, 1e-6)
            print(
                f"[{done_cnt:4d}/{n_tot}] progress | imp={improved_cnt} cum_saved=-{saved_ops} "
                f"| elapsed={elapsed:.0f}s eta={eta:.0f}s",
                flush=True,
            )

    if workers <= 1:
        for p in puzzles:
            _handle_result(*_solve_one_worker(p))
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=warmup_numba_4a) as ex:
            futs = [ex.submit(_solve_one_worker, p) for p in puzzles]
            for fut in as_completed(futs):
                _handle_result(*fut.result())

    if all_puzzles is not None:
        new_total = store.summary(all_puzzles)["total_steps"]
        print(
            f"Phase 5A Structured Sweep DONE: improved={improved_cnt}/{n_tot} saved=-{saved_ops} ops "
            f"in {time.perf_counter() - t_all:.1f}s | new_total={new_total}",
            flush=True,
        )
    return improved_cnt, saved_ops


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Phase 5A: Master Binary Chain + MDL Structural DAG Portfolio Solver (v2.4)"
    )
    parser.add_argument("--data", type=Path, default=Path("data/puzzles.csv"))
    parser.add_argument("--store", type=Path, default=Path("best_solutions/scored"))
    parser.add_argument(
        "--family",
        type=str,
        default="structured",
        help="structured | all | shared_dag | multiplicative_or_dense_dag | mixed_dag | independent",
    )
    parser.add_argument("--only", type=str, default=None, help="Comma-separated puzzle IDs")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--start-idx", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--only-cfrich", action="store_true", help="Filter to non-L1 puzzles where cf_rich != cf_extra")
    parser.add_argument("--mine-only", action="store_true")
    args = parser.parse_args(argv)

    all_puzzles = load_puzzles(args.data)
    store = SolutionStore(args.store)

    if args.only:
        only_set = {x.strip() for x in args.only.split(",") if x.strip()}
        selected = [p for p in all_puzzles if p.id in only_set]
    else:
        selected = []
        for p in all_puzzles:
            fam = extract_features(p).inferred_family
            if fam == "tiny":
                continue
            if args.family == "structured":
                if fam not in STRUCTURED_FAMILIES:
                    continue
            elif args.family != "all" and fam != args.family:
                continue
            selected.append(p)
        selected = selected[args.start_idx :]
        if args.limit > 0:
            selected = selected[: args.limit]

    if args.only_cfrich:
        filtered: list[Puzzle] = []
        for p in selected:
            bp = mine_structured_blueprint_v2(p)
            if not bp["l1_roots"] and set(bp.get("cf_rich", [])) != set(bp.get("cf_extra", [])):
                filtered.append(p)
        print(
            f"Filtered --only-cfrich: {len(filtered)}/{len(selected)} non-L1 puzzles with new cf_rich backbones",
            flush=True,
        )
        selected = filtered

    if args.mine_only:
        for p in selected:
            t0 = time.perf_counter()
            bp = mine_structured_blueprint_v2(p)
            dt = (time.perf_counter() - t0) * 1000.0
            print(
                f"{p.id:14s} ({dt:5.1f}ms) | expl={bp['n_explained']:2d}/{bp['n_targets']:2d} "
                f"(sav={bp['mdl_saving']:5.1f}) | mc={bp['master_root']} L1={bp['l1_roots']} "
                f"SP={bp['mult_spine'][:6]}",
                flush=True,
            )
        return 0

    print(
        f"Phase 5A | family={args.family} n={len(selected)} workers={args.workers}",
        flush=True,
    )
    run_structured_5a_sweep(selected, store, workers=args.workers, all_puzzles=all_puzzles)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
