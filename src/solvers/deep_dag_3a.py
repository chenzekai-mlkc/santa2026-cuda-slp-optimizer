from __future__ import annotations

import argparse
import collections
from concurrent.futures import ProcessPoolExecutor
import math
import os
import time
from pathlib import Path
from typing import Any, Sequence

from ..models import Instruction, Puzzle, load_puzzles
from ..store import SolutionStore
from ..verifier import verify_program
from .dag_2b import (
    _balanced_factor_splits,
    _emit_pow_ssa,
    _pow_op_cost,
    build_ssa_dictionary,
    emit_synth_plan_to_ssa,
    factorize_int,
    mine_hidden_backbones,
)
from .multibase_2a import MultiBaseBeamPlanner
from .postprocess import eliminate_dead_code
from .ssa_dag import SSADag, compile_ssa_dag


# ---------------------------------------------------------------------------
# Stage 1: Multi-Level Hierarchical Ancestor Miner (Layer-1 Roots + Layer-2 Backbones)
# ---------------------------------------------------------------------------

def mine_hierarchical_ancestors(
    puzzle: Puzzle,
    *,
    max_factors: int = 4,
    max_roots: int = 6,
    max_backbones: int = 8,
    fac_cache: dict[int, tuple[int, ...]] | None = None,
) -> tuple[list[int], list[int], list[int]]:
    """Discover 3 high-precision tiers of hidden shared nodes bottom-up:

    1. ``shared_factors``: high-confidence repeated prime factors / common multipliers (e.g. 71, 509, 727, 63178)
    2. ``layer1_roots``: hidden square roots, scaled square roots, and pairwise shifted-GCD
       factors of large targets & backbones (e.g. 163451, 284818, 522040, 750700 in practice_0015)
    3. ``layer2_backbones``: large shared intermediate clusters X (t ≈ m*X ± r) and
       huge shifted-GCD cores (e.g. 62103444480 in practice_0001)
    """
    ts = sorted(puzzle.remaining_targets)
    n = len(ts)
    if n < 2:
        return [], [], []
    if fac_cache is None:
        fac_cache = {}

    vlim = puzzle.value_limit
    starts = list(puzzle.starting_values)
    t_set = set(ts) | set(starts)
    max_t_bits = ts[-1].bit_length()

    # --- 1. Level-2 Backbones via rational approximations + exact anchor refinement ---
    raw_b2 = mine_hidden_backbones(puzzle, max_backbones=max_backbones + 2, fac_cache=fac_cache)
    # Filter out fake m==1 midpoint backbones (e.g. (t0+t1)/2 when two targets are just close deltas!)
    b2_set: set[int] = set()
    for x in raw_b2:
        cnt_m_ge2 = 0
        cnt_m1 = 0
        tol_x = max(5_000, x // 100)
        for t in ts:
            m = round(t / x)
            if 1 <= m <= 20_000 and abs(t - m * x) <= max(tol_x, t // 50_000):
                if m >= 2:
                    cnt_m_ge2 += 1
                else:
                    cnt_m1 += 1
        rt_x = math.isqrt(x)
        if cnt_m_ge2 >= 1 or cnt_m1 >= 3 or (rt_x * rt_x == x):
            b2_set.add(x)

    # Shifted Pairwise GCDs among targets: ONLY keep genuinely large shared cores!
    # Require g >= max(256, isqrt(min(a, b)) // 4) so tiny random GCDs (like 76, 96, 112) NEVER pollute B2!
    shifts = sorted(set([0, 1, -1, 2, -2, 3, -3, 4, -4] + starts + [-s for s in starts]))
    if len(shifts) > 16:
        shifts = sorted(set([0, 1, -1, 2, -2, 3, -3] + starts[:5] + [-s for s in starts[:5]]))

    shifted_gcd_hits: collections.Counter[int] = collections.Counter()
    shifted_gcd_targets: dict[int, set[int]] = collections.defaultdict(set)
    for i in range(n):
        a = ts[i]
        if a < 10_000:
            continue
        for j in range(i + 1, n):
            b = ts[j]
            min_g = max(256, math.isqrt(a) // 4)
            best_g = 0
            for sa in shifts:
                va = a + sa
                if va < min_g:
                    continue
                for sb in shifts:
                    vb = b + sb
                    if vb < min_g:
                        continue
                    g = math.gcd(va, vb)
                    if g >= min_g and g < a and g > best_g:
                        best_g = g
            if best_g >= min_g and best_g not in t_set and best_g <= vlim:
                shifted_gcd_hits[best_g] += 1
                shifted_gcd_targets[best_g].add(i)
                shifted_gcd_targets[best_g].add(j)

    # Promote ONLY truly high-impact shifted-GCD cores (either >= 3 targets covered, or huge >= 28b core!)
    for g, cnt in shifted_gcd_hits.most_common(12):
        if len(b2_set) >= max_backbones + 3:
            break
        n_cov = len(shifted_gcd_targets[g])
        if (n_cov >= 3 and g >= 512) or (g.bit_length() >= max(24, max_t_bits // 2 + 4)):
            if g not in t_set and g <= vlim:
                b2_set.add(g)

    b2_all = sorted(b2_set)
    pool = sorted(set(ts) | b2_set)

    # --- 2. Level-1 Root Mining from Large Pool Items ---
    root_score: collections.Counter[int] = collections.Counter()
    root_support: dict[int, set[int]] = collections.defaultdict(set)

    def add_root_cand(r: int, src_val: int, weight: int = 1) -> None:
        if r < 64 or r > vlim or r in t_set or r in b2_set:
            return
        # Root must be meaningful relative to its source value (avoid tiny noise like 39, 155, 310 for 38b vals!)
        if src_val >= 1_000_000 and r.bit_length() < max(8, src_val.bit_length() // 3):
            return
        root_score[r] += weight
        root_support[r].add(src_val)

    # 2a. Tight near-squares r^2 +/- tiny and scaled near-squares c * r^2 +/- tiny
    small_scales = sorted(
        set([2, 3, 4, 5, 6, 8, 9, 10, 12, 14, 15, 16, 18, 20, 24, 25, 30, 32] + [s for s in starts if 2 <= s <= 36])
    )
    for v in pool:
        if v < 10_000:
            continue
        r = math.isqrt(v)
        # Pick the single closest integer root to sqrt(v)
        rr = r if (v - r * r) <= ((r + 1) * (r + 1) - v) else (r + 1)
        if rr >= 64:
            d = abs(v - rr * rr)
            if d <= min(2_000, max(32, rr // 50)):
                add_root_cand(rr, v, weight=6 if d <= 200 else 3)
        if v >= 100_000:
            for c in small_scales:
                if v < c * 4096:
                    continue
                rc = math.isqrt(v // c)
                rr = rc if abs(v - c * rc * rc) <= abs(v - c * (rc + 1) * (rc + 1)) else (rc + 1)
                if rr >= 64:
                    d = abs(v - c * rr * rr)
                    if d <= min(256, max(16, rr // 200)):
                        add_root_cand(rr, v, weight=5 if d <= 64 else 3)

    # 2b. Shifted Pairwise GCDs among the LARGEST B2 backbones!
    # Sort DESCENDING so huge 38b backbones (X1, X2, X3, X4 in practice_0015) are ALWAYS paired!
    b2_for_gcd = sorted(b2_all, reverse=True)[:10]
    k_rad = 16 if len(b2_for_gcd) <= 8 else 12
    k_range = list(range(-k_rad, k_rad + 1))
    for i in range(len(b2_for_gcd)):
        x = b2_for_gcd[i]
        for j in range(i + 1, len(b2_for_gcd)):
            y = b2_for_gcd[j]
            min_xy = min(x, y)
            if min_xy < 100_000:
                continue
            min_root = max(256, math.isqrt(min_xy) // 12)
            best_hit: tuple[int, int, int, int] | None = None
            for kx in k_range:
                vx = x + kx
                if vx < min_root:
                    continue
                for ky in k_range:
                    vy = y + ky
                    if vy < min_root:
                        continue
                    g = math.gcd(vx, vy)
                    if g >= min_root and g < min_xy // 8:
                        err = abs(kx) + abs(ky)
                        score_h = g.bit_length() * 4 - err
                        if best_hit is None or score_h > best_hit[3]:
                            best_hit = (g, vx // g, vy // g, score_h)
            if best_hit is not None:
                g, qx, qy, _ = best_hit
                add_root_cand(g, x, weight=6)
                add_root_cand(g, y, weight=6)
                if min_root // 2 <= qx < x // 8:
                    add_root_cand(qx, x, weight=4)
                if min_root // 2 <= qy < y // 8:
                    add_root_cand(qy, y, weight=4)
                # Strip power-of-2 factor from g if g is even (e.g. 2*C -> C)
                g_odd = g
                while g_odd % 2 == 0 and g_odd // 2 >= min_root:
                    g_odd //= 2
                    add_root_cand(g_odd, x, weight=4)
                    add_root_cand(g_odd, y, weight=4)

    # 2c. Validate root candidates across ALL of Pool & harvest shared Root Quotients!
    prelim_roots = [r for r, sc in root_score.most_common(32) if sc >= 3]
    confirmed_roots: list[tuple[int, int]] = []
    quotient_hits: collections.Counter[int] = collections.Counter()
    quotient_support: dict[int, set[int]] = collections.defaultdict(set)

    for r in prelim_roots:
        sup = set(root_support[r])
        exact_or_near = 0
        rem_tol = min(1_500, max(16, r // 100))
        sq_tol = min(2_000, max(32, r // 50))
        for v in pool:
            if v <= r:
                continue
            if abs(v - r * r) <= sq_tol:
                sup.add(v)
                exact_or_near += 3
                continue
            q, rem = divmod(v, r)
            if rem > r // 2:
                q += 1
                rem = r - rem
            if q >= 2 and rem <= rem_tol:
                sup.add(v)
                exact_or_near += 3 if rem == 0 else 1
                if r // 4 <= q <= vlim and q >= 256 and q not in t_set and q not in b2_set and q != r:
                    quotient_hits[q] += 2 if rem == 0 else 1
                    quotient_support[q].add(v)
        # Strict confirmation: must genuinely connect >= 2 pool values (or be an exact/tight square of a >=20b value!)
        if len(sup) >= 2 and exact_or_near >= 3:
            confirmed_roots.append((len(sup) * 6 + exact_or_near * 2 + min(r.bit_length(), 20), r))
        elif len(sup) == 1 and root_score[r] >= 6 and r.bit_length() >= 10:
            v0 = next(iter(sup))
            if abs(v0 - r * r) <= 200:
                confirmed_roots.append((10 + min(r.bit_length(), 20), r))

    for q, cnt in quotient_hits.most_common(16):
        if len(quotient_support[q]) >= 2 and q >= 256:
            confirmed_roots.append((cnt * 3 + len(quotient_support[q]) * 5 + min(q.bit_length(), 20), q))

    confirmed_roots.sort(key=lambda item: (-item[0], item[1]))
    layer1_roots: list[int] = []
    l1_set: set[int] = set()
    for _, r in confirmed_roots:
        if len(layer1_roots) >= max_roots:
            break
        if r in l1_set or r in t_set or r in b2_set:
            continue
        # Avoid redundant tiny multiples of an already chosen root
        if any((r % prev == 0 and r // prev <= 24) or (prev % r == 0 and prev // r <= 24) for prev in layer1_roots):
            continue
        l1_set.add(r)
        layer1_roots.append(r)

    # 2d. Discover hidden Layer-2 products r_i * r_j from confirmed Layer-1 roots (e.g. A*B in practice_0015!)
    for i in range(len(layer1_roots)):
        ri = layer1_roots[i]
        if ri < 500:
            continue
        for j in range(i, len(layer1_roots)):
            rj = layer1_roots[j]
            if rj < 500:
                continue
            pr = ri * rj
            if pr > vlim or pr in t_set or pr in b2_set or pr < 1_000_000:
                continue
            hits_pr = 0
            tol_pr = min(50_000, pr // 500)
            for t in ts:
                if t < pr:
                    continue
                m = round(t / pr)
                if 1 <= m <= 50_000 and abs(t - m * pr) <= tol_pr:
                    hits_pr += 1
            if hits_pr >= 2:
                b2_set.add(pr)
    b2_all = sorted(b2_set)

    # --- 3. High-Precision Shared Multipliers & Repeated Large Prime Factors ---
    factor_score: collections.Counter[int] = collections.Counter()

    mult_vals: list[int] = []
    anchor_pool = sorted(set(b2_all) | l1_set)
    for t in ts:
        for u in anchor_pool:
            if u < 256 or u >= t:
                continue
            q, rem = divmod(t, u)
            if rem > u // 2:
                q += 1
                rem = u - rem
            if 53 <= q <= 250_000 and rem <= max(50_000, u // 100):
                mult_vals.append(q)
                if rem == 0:
                    factor_score[q] += 3
                else:
                    g = math.gcd(q, rem)
                    if g >= 53:
                        factor_score[g] += 5
                        mult_vals.append(g)

    uniq_m = sorted(set(mult_vals))
    if len(uniq_m) <= 100:
        for i in range(len(uniq_m)):
            for j in range(i + 1, len(uniq_m)):
                g = math.gcd(uniq_m[i], uniq_m[j])
                if g >= 53 and g not in t_set:
                    factor_score[g] += 4

    # Repeated prime factors >= 53 across targets & (t +/- start)
    prime_hits: collections.Counter[int] = collections.Counter()
    p_shifts = [0] + starts + [-s for s in starts]
    for t in ts:
        if t.bit_length() > 54:
            continue
        seen_p: set[int] = set()
        for s in p_shifts:
            v = t + s
            if v < 64:
                continue
            for pr in factorize_int(v, fac_cache):
                if pr >= 53:
                    seen_p.add(pr)
        for pr in seen_p:
            prime_hits[pr] += 1

    min_prime_hits = 3 if n <= 12 else 5
    for pr, cnt in prime_hits.most_common(12):
        if cnt >= min_prime_hits and pr not in t_set:
            factor_score[pr] += cnt * 2
        elif cnt >= 4 and pr >= 200 and pr not in t_set:
            factor_score[pr] += cnt * 3

    # Prioritize larger high-value shared multipliers (e.g. 509, 727, 63178) over small 2-digit ones
    ranked_sf = sorted(
        factor_score.items(),
        key=lambda kv: (-(kv[1] + (4 if kv[0] >= 200 else 0)), -kv[0]),
    )
    shared_factors: list[int] = []
    sf_set: set[int] = set()
    for val, sc in ranked_sf[:20]:
        if len(shared_factors) >= max(max_factors, 5):
            break
        if sc < 8 or val < 53 or val > vlim or val in t_set or val in l1_set or val in b2_set or val in sf_set:
            continue
        sf_set.add(val)
        shared_factors.append(val)

    shared_factors.sort()
    layer1_roots.sort()
    layer2_backbones = sorted(b2_all)
    return shared_factors, layer1_roots, layer2_backbones


# ---------------------------------------------------------------------------
# Stage 2: Lean Dynamic-Base Recursive SSA DAG Solver (Phase 3A)
# ---------------------------------------------------------------------------

def solve_deep_dag_3a(
    puzzle: Puzzle,
    *,
    init_base_size: int = 6,
    max_dynamic_base: int = 32,
    use_hierarchical_mining: bool = True,
    use_recursive_factor: bool = True,
    two_phase_mixed: bool = True,
    beam_width: int = 60,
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
    total_high_bit_targets = sum(1 for t in targets if t.bit_length() >= 52)
    dag = SSADag(puzzle)
    if fac_cache is None:
        fac_cache = {}

    # 1. Mine 3-tier hidden ancestors (shared_factors -> layer1_roots -> layer2_backbones)
    shared_factors: list[int] = []
    layer1_roots: list[int] = []
    layer2_backbones: list[int] = []
    if use_hierarchical_mining and len(targets) >= 3:
        shared_factors, layer1_roots, layer2_backbones = mine_hierarchical_ancestors(
            puzzle, fac_cache=fac_cache
        )
    anchor_focus_set: set[int] = set(targets) | set(shared_factors) | set(layer1_roots) | set(layer2_backbones)

    # 2. Lean initial dictionary (NO wasteful 26-constant random table on structured DAGs!)
    base_map: dict[int, int] = {}
    if init_base_size > 0:
        adaptive_seed = list(targets) + shared_factors + layer1_roots + layer2_backbones
        base_map = build_ssa_dictionary(
            dag,
            init_base_size,
            adaptive_vals=adaptive_seed,
            n_adaptive=min(4, max(0, init_base_size // 4)),
            n_small=min(8, max(3, init_base_size)),
            seed=seed,
        )
    else:
        # Pure Zero-Waste Lean Mode: ONLY starting values + 1 (+ 2 if 1-op from starts/1)
        for i in range(dag.n_starts):
            v = dag.nodes[i].val
            if v not in base_map:
                base_map[v] = i
        if 1 not in base_map:
            n1 = dag.add_op("/", 0, 0)
            base_map[1] = n1
        # Add 2 if not present (1 + 1, almost universally useful)
        if 2 not in base_map and 2 <= vlim:
            n1 = base_map[1]
            base_map[2] = dag.add_op("+", n1, n1)

    if len(base_map) < 2:
        return None

    planner = MultiBaseBeamPlanner(
        base_map,
        vlim,
        beam_width=beam_width,
        use_3op_leaf=True,
        max_3op_checks=10,
    )
    last_refresh_base_len = len(base_map)
    expanded_mixed = False

    def absorb_live_into_base(force_refresh: bool = False) -> None:
        """Dynamically absorb useful small/medium SSA nodes into planner's base_map for FREE!"""
        nonlocal planner, last_refresh_base_len
        if expanded_mixed:
            return
        added = 0
        for v, nid in dag.val_to_node.items():
            if len(base_map) >= max_dynamic_base:
                break
            if v not in base_map and 1 <= v <= 16_000:
                base_map[v] = nid
                added += 1
        if (added > 0 and len(base_map) - last_refresh_base_len >= 6) or (
            force_refresh and len(base_map) > last_refresh_base_len
        ):
            planner = MultiBaseBeamPlanner(
                base_map,
                vlim,
                beam_width=beam_width,
                use_3op_leaf=True,
                max_3op_checks=10,
            )
            last_refresh_base_len = len(base_map)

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

        # Sound tight bit-length prune for linear beam search (does NOT prune factor/square moves!)
        max_b_val = planner.D[-1] if planner.D else 4
        max_b = max_b_val.bit_length()
        if not skip_beam and val.bit_length() <= (best_c + 1) * max(max_b, 5) + 8:
            beam_cap = min(best_c, 12) if (max_b_val < 200 and val.bit_length() >= 48) else best_c
            bm = planner.plan_value(val, cap=beam_cap, allow_3op_leaf=(depth == 0))
            if bm is not None and bm[0] < best_c:
                best_c = bm[0]
                best_p = ("beam", bm[1])

        # Near-Square Shortcut: val = rr^2 +/- d (only when allow_factor and depth <= 1!)
        if allow_factor and best_c > 2 and depth <= 1 and val >= 49 and val.bit_length() <= 54:
            rt = math.isqrt(val)
            rr = rt if (val - rt * rt) <= ((rt + 1) * (rt + 1) - val) else (rt + 1)
            sq = rr * rr
            if sq <= vlim and rr >= 4:
                if sq == val:
                    sp_r = plan_subvalue(rr, cap=best_c - 1, depth=depth + 1, allow_factor=(depth == 0))
                    if sp_r is not None and sp_r[0] + 1 < best_c:
                        best_c = sp_r[0] + 1
                        best_p = ("pow", sp_r[1], 2)
                elif best_c > 3:
                    d = abs(val - sq)
                    if d in live or d <= min(1_024, max(32, rr // 64)):
                        sp_r = plan_subvalue(rr, cap=best_c - 2, depth=depth + 1, allow_factor=(depth == 0))
                        if sp_r is not None and sp_r[0] + 2 < best_c:
                            sp_d = plan_subvalue(d, cap=best_c - 2 - sp_r[0], depth=depth + 1, allow_factor=False)
                            if sp_d is not None and sp_r[0] + sp_d[0] + 2 < best_c:
                                add_op = "+" if val > sq else "-"
                                best_c = sp_r[0] + sp_d[0] + 2
                                best_p = ("bin_sub", add_op, ("pow", sp_r[1], 2), sp_d[1])

        # Recursive Multi-Level Factor Tree (bounded cleanly to depth <= 2!)
        if allow_factor and use_recursive_factor and depth <= 2 and val >= 36 and best_c > 2 and val.bit_length() <= 54:
            # First: live-divisor extraction (0 op for largest live divisor u >= 16!)
            live_divs = [
                (u, nu)
                for u, nu in live.items()
                if 16 <= u < val and val % u == 0
            ]
            if live_divs:
                u, nu = max(live_divs, key=lambda pair: pair[0])
                q = val // u
                sp_q = plan_subvalue(q, cap=best_c - 1, depth=depth + 1, allow_factor=(depth == 0))
                if sp_q is not None and sp_q[0] + 1 < best_c:
                    best_c = sp_q[0] + 1
                    best_p = ("mul_sub", ("live", nu), sp_q[1])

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
                        sp_r = plan_subvalue(root, cap=best_c - pc, depth=depth + 1, allow_factor=(depth == 0))
                        if sp_r is not None and sp_r[0] + pc < best_c:
                            best_c = sp_r[0] + pc
                            best_p = ("pow", sp_r[1], g_exp)

                # 2. Square-core split: val = sq_root^2 * rem
                sq_root = 1
                for pr, cnt in counts.items():
                    if cnt >= 2:
                        sq_root *= pr ** (cnt // 2)
                if sq_root >= 2 and sq_root * sq_root < val and best_c > 2:
                    rem_v = val // (sq_root * sq_root)
                    sp_s = plan_subvalue(sq_root, cap=best_c - 2, depth=depth + 1, allow_factor=(depth == 0))
                    if sp_s is not None and sp_s[0] + 2 < best_c:
                        sp_rem = plan_subvalue(rem_v, cap=best_c - 2 - sp_s[0], depth=depth + 1, allow_factor=(depth == 0))
                        if sp_rem is not None and sp_s[0] + sp_rem[0] + 2 < best_c:
                            best_c = sp_s[0] + sp_rem[0] + 2
                            best_p = ("mul_sub", ("pow", sp_s[1], 2), sp_rem[1])

                # 3. Balanced 2-way factor splits A * B
                max_splits = 3 if depth == 0 else 1
                for a_val, b_val in _balanced_factor_splits(facs, val)[:max_splits]:
                    if a_val == b_val:
                        sp_a = plan_subvalue(a_val, cap=best_c - 1, depth=depth + 1, allow_factor=(depth == 0))
                        if sp_a is not None and sp_a[0] + 1 < best_c:
                            best_c = sp_a[0] + 1
                            best_p = ("pow", sp_a[1], 2)
                    else:
                        sp_a = plan_subvalue(a_val, cap=best_c - 1, depth=depth + 1, allow_factor=(depth == 0))
                        if sp_a is None or sp_a[0] + 1 >= best_c:
                            continue
                        sp_b = plan_subvalue(b_val, cap=best_c - 1 - sp_a[0], depth=depth + 1, allow_factor=(depth == 0))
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
        if kind == "bin_sub":
            _, op, sp1, sp2 = sp
            n1 = emit_subplan(sp1)
            n2 = emit_subplan(sp2)
            return dag.add_op(op, n1, n2)
        raise RuntimeError(f"Unknown SSA subplan: {sp!r}")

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
        is_mixed_tail = expanded_mixed and t_bl >= 54 and best_c <= 12
        min_save = 14 if is_mixed_tail else 4
        max_deltas = 2 if (is_incremental or is_mixed_tail) else 4
        max_nm = 2 if is_mixed_tail else (3 if is_incremental else 6)
        max_gcd = 1 if is_mixed_tail else (2 if is_incremental else 4)
        max_comb = 1 if is_mixed_tail else (3 if is_incremental else 6)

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

        # 1. Delta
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
            sp = plan_subvalue(diff, cap=best_c - 1, allow_factor=(not is_incremental and diff.bit_length() <= 28))
            if sp is not None and sp[0] + 1 < best_c:
                best_c = sp[0] + 1
                best_act = ("bin_u", sgn, nu, sp[1])

        # 2. Exact multiple / divisor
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

        # 3. Direct Square & Scaled Square of a live node: t = u^2 +/- d or t = c * u^2 +/- d!
        if best_c > 2:
            for u, nu in new_items:
                if u < 8:
                    continue
                sq = u * u
                if sq > vlim:
                    continue
                if sq == t:
                    return (1, ("one", ("*", nu, nu)))
                # u^2 +/- d
                d = abs(t - sq)
                if d > 0 and (d.bit_length() + 4 < t_bl or d <= 5_000):
                    sp_d = plan_subvalue(d, cap=best_c - 2, allow_factor=(d.bit_length() <= 24))
                    if sp_d is not None and sp_d[0] + 2 < best_c:
                        best_c = sp_d[0] + 2
                        best_act = ("sq_add", nu, "+" if t > sq else "-", sp_d[1])
                # c * u^2 +/- d (e.g. practice_0015 t[9] = 14 * 750700^2 + 31!)
                if best_c > 3 and sq < t:
                    q_fl, r_fl = divmod(t, sq)
                    for q_c, add_op, r_c in ((q_fl, "+", r_fl), (q_fl + 1, "-", sq - r_fl)):
                        if 2 <= q_c <= 2_000 and q_c * sq <= vlim:
                            if r_c == 0:
                                sp_q = plan_subvalue(q_c, cap=best_c - 2, allow_factor=True)
                                if sp_q is not None and sp_q[0] + 2 < best_c:
                                    best_c = sp_q[0] + 2
                                    best_act = ("sq_mul", nu, sp_q[1])
                            elif r_c.bit_length() + q_c.bit_length() + 6 < t_bl:
                                sp_q = plan_subvalue(q_c, cap=best_c - 3, allow_factor=True)
                                if sp_q is None or sp_q[0] + 3 >= best_c:
                                    continue
                                sp_r = plan_subvalue(r_c, cap=best_c - 3 - sp_q[0], allow_factor=(r_c.bit_length() <= 20))
                                if sp_r is not None and sp_q[0] + sp_r[0] + 3 < best_c:
                                    best_c = sp_q[0] + sp_r[0] + 3
                                    best_act = ("sq_mul_add", nu, sp_q[1], add_op, sp_r[1])

        # 4. Near-multiple t = u * q +/- r AND Factored (u * q1 +/- r1) * g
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
                        if sc + min_save < t_bl:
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
                            if sc_f + min_save < t_bl:
                                fnm_cands.append((sc_f, nu, q1, "+", r1, g))
                    q_cl = q_fl + 1
                    r_cl = u - r_fl
                    if q_cl >= 2 and r_cl > 0:
                        if u * q_cl <= vlim:
                            sc = (0 if q_cl in live else q_cl.bit_length()) + (
                                0 if r_cl in live else r_cl.bit_length()
                            )
                            if sc + min_save < t_bl:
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
                                if sc_f + min_save < t_bl:
                                    fnm_cands.append((sc_f, nu, q1, "-", r1, g))
            nm_cands.sort(key=lambda x: x[0])
            for _, nu, q_val, add_op, r_val in nm_cands[:max_nm]:
                sp_q = plan_subvalue(q_val, cap=best_c - 2, allow_factor=(q_val.bit_length() <= 36))
                if sp_q is None or sp_q[0] + 2 >= best_c:
                    continue
                sp_r = plan_subvalue(r_val, cap=best_c - 2 - sp_q[0], allow_factor=(not is_incremental and r_val.bit_length() <= 22))
                if sp_r is not None and sp_q[0] + sp_r[0] + 2 < best_c:
                    best_c = sp_q[0] + sp_r[0] + 2
                    best_act = ("near_mult", nu, sp_q[1], add_op, sp_r[1])
            fnm_cands.sort(key=lambda x: x[0])
            for _, nu, q1, add_op, r1, g_val in fnm_cands[:max_nm]:
                base_ops = 2 if q1 == 1 else 3
                if base_ops >= best_c:
                    continue
                sp_g = plan_subvalue(g_val, cap=best_c - base_ops, allow_factor=(g_val.bit_length() <= 32))
                if sp_g is None or sp_g[0] + base_ops >= best_c:
                    continue
                if q1 == 1:
                    sp_r1 = plan_subvalue(r1, cap=best_c - 2 - sp_g[0], allow_factor=(not is_incremental and r1.bit_length() <= 22))
                    if sp_r1 is not None and sp_g[0] + sp_r1[0] + 2 < best_c:
                        best_c = sp_g[0] + sp_r1[0] + 2
                        best_act = ("fac_near_mult1", nu, add_op, sp_r1[1], sp_g[1])
                else:
                    sp_q1 = plan_subvalue(q1, cap=best_c - 3 - sp_g[0], allow_factor=(not is_incremental and q1.bit_length() <= 28))
                    if sp_q1 is None or sp_g[0] + sp_q1[0] + 3 >= best_c:
                        continue
                    sp_r1 = plan_subvalue(r1, cap=best_c - 3 - sp_g[0] - sp_q1[0], allow_factor=False)
                    if sp_r1 is not None and sp_g[0] + sp_q1[0] + sp_r1[0] + 3 < best_c:
                        best_c = sp_g[0] + sp_q1[0] + sp_r1[0] + 3
                        best_act = ("fac_near_mult2", nu, sp_q1[1], add_op, sp_r1[1], sp_g[1])

        # 5. Shared-GCD jump t = (u / d1) * d2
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
                        if sc + min_save < t_bl:
                            gcd_cands.append((sc, nu, d1, d2))
            gcd_cands.sort(key=lambda x: x[0])
            for _, nu, d1, d2 in gcd_cands[:max_gcd]:
                sp1 = plan_subvalue(d1, cap=best_c - 2, allow_factor=(not is_incremental))
                if sp1 is None or sp1[0] + 2 >= best_c:
                    continue
                sp2 = plan_subvalue(d2, cap=best_c - 2 - sp1[0], allow_factor=(not is_incremental))
                if sp2 is not None and sp1[0] + sp2[0] + 2 < best_c:
                    best_c = sp1[0] + sp2[0] + 2
                    best_act = ("gcd_jump", nu, sp1[1], sp2[1])

        # 6. 2-node combinations (u + v, |u - v|, u * v) +/- diff AND (u * v) * q +/- r
        if best_c > 2:
            # Include all live nodes > 16 (not just non-base) so roots absorbed into base_map still pair!
            big_live = [(v, nv) for v, nv in live.items() if v >= 16]
            new_big = [(u, nu) for u, nu in new_items if u >= 16]
            if new_big and big_live:
                comb_cands: list[tuple[int, str, int, int, str, int]] = []
                for u, nu in new_big:
                    for v, nv in big_live:
                        s_uv = u + v
                        if s_uv <= vlim and s_uv != t:
                            diff = abs(t - s_uv)
                            if diff.bit_length() + (min_save + 2) < t_bl:
                                comb_cands.append((diff, "+", nu, nv, "+" if t > s_uv else "-", diff))
                        if u != v:
                            hi_v, hi_n, lo_v, lo_n = (u, nu, v, nv) if u > v else (v, nv, u, nu)
                            d_uv = hi_v - lo_v
                            if d_uv != t:
                                diff = abs(t - d_uv)
                                if diff.bit_length() + (min_save + 2) < t_bl:
                                    comb_cands.append((diff, "-", hi_n, lo_n, "+" if t > d_uv else "-", diff))
                        p_uv = u * v
                        if p_uv <= vlim and p_uv != t:
                            diff = abs(t - p_uv)
                            if diff.bit_length() + (min_save + 2) < t_bl:
                                comb_cands.append((diff, "*", nu, nv, "+" if t > p_uv else "-", diff))
                comb_cands.sort(key=lambda x: x[0])
                for _, cop, na, nb, add_op, diff in comb_cands[:max_comb]:
                    sp_d = plan_subvalue(diff, cap=best_c - 2, allow_factor=(not is_incremental and diff.bit_length() <= 22))
                    if sp_d is not None and sp_d[0] + 2 < best_c:
                        best_c = sp_d[0] + 2
                        best_act = ("comb2", cop, na, nb, add_op, sp_d[1])

        return best_c, best_act

    def eval_target_from_scratch(t: int, cap: int = 24) -> tuple[int, tuple[Any, ...]] | None:
        live = dag.val_to_node
        if t in live:
            return (0, ("live", live[t]))
        if cap <= 1:
            return None
        one = fast_one_op(t, live)
        if one is not None:
            return (1, ("one", one))

        best_c = min(cap, 24)
        best_act: tuple[Any, ...] | None = None

        # Keep extra_live compact (targets & mined anchors, capped at 28) so beam stays fast!
        extra_live: dict[int, int] = {}
        for v, nid in live.items():
            if v not in base_map and (v in anchor_focus_set or len(extra_live) < 16):
                extra_live[v] = nid
                if len(extra_live) >= 28:
                    break
        max_b_val = planner.D[-1] if planner.D else 4
        # On mixed puzzles before Phase-2 dictionary expansion, defer beam/factor on 52+b random tails
        defer_high_bit = (
            two_phase_mixed
            and not expanded_mixed
            and len(base_map) < 30
            and t.bit_length() >= 52
            and total_high_bit_targets >= 6
        )
        if not defer_high_bit:
            direct = planner.plan_value(t, cap=best_c, extra_live=extra_live, allow_3op_leaf=True)
            if direct is not None and direct[0] < best_c:
                best_c = direct[0]
                best_act = ("beam", direct[1])

            if best_c > 2:
                sp_f = plan_subvalue(t, cap=best_c, depth=0, allow_factor=True, skip_beam=True)
                if sp_f is not None and sp_f[0] < best_c:
                    best_c = sp_f[0]
                    best_act = sp_f[1]
                # Small-shift smooth neighbor check ONLY directly on top-level target t!
                if use_recursive_factor and best_c > 3 and 64 <= t <= vlim and t.bit_length() <= 46:
                    small_live = sorted([(v, nid) for v, nid in live.items() if 1 <= v <= 64])[:8]
                    for dv, dn in small_live:
                        for cand_v, add_op in ((t - dv, "+"), (t + dv, "-")):
                            if 64 <= cand_v <= vlim:
                                rem = cand_v
                                for sp in (2, 3, 5, 7, 11, 13):
                                    while rem % sp == 0:
                                        rem //= sp
                                if rem * 64 <= cand_v or (rem >= 4 and math.isqrt(rem) ** 2 == rem):
                                    sp_v = plan_subvalue(cand_v, cap=best_c - 1, depth=0, allow_factor=True)
                                    if sp_v is not None and sp_v[0] + 1 < best_c:
                                        best_c = sp_v[0] + 1
                                        best_act = ("bin_sub", add_op, sp_v[1], ("live", dn))

        rel_cap = min(best_c, 8) if defer_high_bit else best_c
        best_c, best_act = eval_target_against_nodes(t, list(live.items()), rel_cap, best_act)
        return (best_c, best_act) if best_act is not None else None

    def emit_action(act: tuple[Any, ...]) -> int:
        kind = act[0]
        if kind in ("live", "one", "beam", "pow", "mul_sub", "bin_sub"):
            return emit_subplan(act)
        if kind == "bin_u":
            _, op, nu, sp_rhs = act
            nr = emit_subplan(sp_rhs)
            return dag.add_op(op, nu, nr)
        if kind == "sq_add":
            _, nu, add_op, sp_d = act
            nsq = dag.add_op("*", nu, nu)
            nd = emit_subplan(sp_d)
            return dag.add_op(add_op, nsq, nd)
        if kind == "sq_mul":
            _, nu, sp_q = act
            nsq = dag.add_op("*", nu, nu)
            nq = emit_subplan(sp_q)
            return dag.add_op("*", nsq, nq)
        if kind == "sq_mul_add":
            _, nu, sp_q, add_op, sp_r = act
            nsq = dag.add_op("*", nu, nu)
            nq = emit_subplan(sp_q)
            nprod = dag.add_op("*", nsq, nq)
            nr = emit_subplan(sp_r)
            return dag.add_op(add_op, nprod, nr)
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

    # 3. Build mined ancestors BOTTOM-UP: shared_factors -> layer1_roots -> layer2_backbones!
    # Any ancestor that ends up unused by targets is automatically deleted by prune_to_targets()!
    for anc_val in shared_factors + layer1_roots + layer2_backbones:
        if anc_val in dag.val_to_node or anc_val < 1 or anc_val > vlim:
            continue
        ev = eval_target_from_scratch(anc_val)
        if ev is not None:
            emit_action(ev[1])
            absorb_live_into_base()
    absorb_live_into_base(force_refresh=True)

    # 4. Prim-style Cheapest-Next target synthesis with Dynamic Base Absorption + Two-Phase Mixed Switch
    pending = set(targets) - set(dag.val_to_node.keys())
    best_for: dict[int, tuple[int, tuple[Any, ...]]] = {}
    for t in sorted(pending):
        ev = eval_target_from_scratch(t)
        if ev is not None:
            best_for[t] = ev

    steps_since_refresh = 0
    while pending:
        hit_now = [t for t in pending if t in dag.val_to_node]
        for t in hit_now:
            pending.remove(t)
            best_for.pop(t, None)
        if not pending:
            break

        avail = [(best_for[t][0], t) for t in pending if t in best_for]
        if not avail:
            if not expanded_mixed and len(base_map) < 38:
                expanded_mixed = True
                rem_sorted = sorted(pending)
                deltas = [rem_sorted[i] - rem_sorted[i - 1] for i in range(1, len(rem_sorted))]
                base_map = build_ssa_dictionary(
                    dag,
                    min(36, puzzle.registers - 10),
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

        # Two-Phase Mixed Switch: once cheap structured targets are exhausted and >= 7 expensive
        # high-bit targets remain, expand the multi-base dictionary for the independent tail.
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
                min(36, puzzle.registers - 10),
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
            for t in rem_sorted:
                ev = eval_target_from_scratch(t)
                if ev is not None:
                    best_for[t] = ev
            avail = [(best_for[t][0], t) for t in pending if t in best_for]
            if not avail:
                return None
            min_cost, t_star = min(avail)

        prev_node_count = len(dag.nodes)
        emit_action(best_for[t_star][1])
        pending.discard(t_star)
        best_for.pop(t_star, None)

        prev_base_len = last_refresh_base_len
        absorb_live_into_base()
        steps_since_refresh += 1

        new_nodes = [(dag.nodes[i].val, i) for i in range(prev_node_count, len(dag.nodes))]
        if len(new_nodes) > 8:
            new_nodes = new_nodes[-8:]

        # If planner was refreshed with >= 5 new dynamic constants, re-evaluate remaining expensive targets
        if last_refresh_base_len - prev_base_len >= 5 and steps_since_refresh >= 4:
            steps_since_refresh = 0
            for t in list(pending):
                if t in dag.val_to_node:
                    pending.discard(t)
                    best_for.pop(t, None)
                    continue
                cur_c = best_for[t][0] if t in best_for else 24
                if cur_c >= 4:
                    ev = eval_target_from_scratch(t)
                    if ev is not None and ev[0] < cur_c:
                        best_for[t] = ev
        else:
            for t in list(pending):
                if t in dag.val_to_node:
                    pending.discard(t)
                    best_for.pop(t, None)
                    continue
                cur_c, cur_act = best_for.get(t, (24, None))
                inc_cap = min(cur_c, 8) if (
                    two_phase_mixed and not expanded_mixed and len(base_map) < 30
                    and t.bit_length() >= 52 and total_high_bit_targets >= 6
                ) else cur_c
                nc, nact = eval_target_against_nodes(t, new_nodes, inc_cap, cur_act, is_incremental=True)
                if nact is not None and nc < cur_c:
                    best_for[t] = (nc, nact)

    # 4.5 Exact Monotonic Rip-Up & Re-Synthesize Pass on the Pruned SSA DAG!
    # Lets early targets & nodes reuse structures built by later targets, and drops any
    # speculative ancestor whose exclusive cost wasn't actually worth keeping.
    dag = dag.prune_to_targets()
    all_targets_set = set(targets)

    def _reachable_op_count(src_dag: SSADag, keep_vals: set[int]) -> int:
        keep: set[int] = set(range(src_dag.n_starts))
        stack: list[int] = []
        for tv in keep_vals:
            nid = src_dag.val_to_node.get(tv)
            if nid is not None and nid not in keep:
                keep.add(nid)
                stack.append(nid)
        while stack:
            cur = stack.pop()
            node = src_dag.nodes[cur]
            if node.op is not None:
                if node.src1 not in keep:
                    keep.add(node.src1)
                    stack.append(node.src1)
                if node.src2 not in keep:
                    keep.add(node.src2)
                    stack.append(node.src2)
        return len(keep) - src_dag.n_starts

    def _prune_subset(src_dag: SSADag, keep_vals: set[int]) -> SSADag:
        keep: set[int] = set(range(src_dag.n_starts))
        stack: list[int] = []
        for tv in keep_vals:
            nid = src_dag.val_to_node.get(tv)
            if nid is not None and nid not in keep:
                keep.add(nid)
                stack.append(nid)
        while stack:
            cur = stack.pop()
            node = src_dag.nodes[cur]
            if node.op is not None:
                if node.src1 not in keep:
                    keep.add(node.src1)
                    stack.append(node.src1)
                if node.src2 not in keep:
                    keep.add(node.src2)
                    stack.append(node.src2)
        pruned = SSADag(src_dag.puzzle)
        remap: dict[int, int] = {i: i for i in range(src_dag.n_starts)}
        for nid in sorted(keep):
            if nid < src_dag.n_starts:
                continue
            node = src_dag.nodes[nid]
            assert node.op is not None
            remap[nid] = pruned.add_op(node.op, remap[node.src1], remap[node.src2])
        return pruned

    # Prevent defer_high_bit during rip-up
    expanded_mixed = True
    for _rip_pass in range(2):
        improved_any = False
        cur_ops = dag.op_count()
        scored_t: list[tuple[int, int]] = []
        for t in targets:
            wo_cnt = _reachable_op_count(dag, all_targets_set - {t})
            excl = cur_ops - wo_cnt
            if excl >= 3:
                scored_t.append((excl, t))
        scored_t.sort(reverse=True)
        for excl_est, t in scored_t[:10]:
            cur_ops = dag.op_count()
            dag_wo = _prune_subset(dag, all_targets_set - {t})
            budget = cur_ops - dag_wo.op_count()
            if budget <= 2 or t in dag_wo.val_to_node:
                if t in dag_wo.val_to_node and dag_wo.op_count() < cur_ops:
                    dag = dag_wo
                    improved_any = True
                continue
            # Build clean base_map from dag_wo's existing small/medium nodes (<= 25,000, up to 34 entries)
            saved_dag, saved_bm, saved_pl = dag, base_map, planner
            wo_bm: dict[int, int] = {}
            for v, nid in sorted(dag_wo.val_to_node.items()):
                if 1 <= v <= 25_000 and len(wo_bm) < 34:
                    wo_bm[v] = nid
            if len(wo_bm) < 2:
                continue
            dag = dag_wo
            base_map = wo_bm
            planner = MultiBaseBeamPlanner(
                wo_bm,
                vlim,
                beam_width=min(beam_width, 40),
                use_3op_leaf=(t.bit_length() <= 54),
                max_3op_checks=6,
            )
            # Re-evaluate t against ALL nodes of dag_wo with strict cap=budget
            if t.bit_length() >= 55 and budget <= 11:
                # For 55-60b random tail targets, only run fast relational check against existing nodes
                nc, nact = eval_target_against_nodes(t, list(dag_wo.val_to_node.items()), budget, None, is_incremental=True)
                ev_new = (nc, nact) if nact is not None and nc < budget else None
            else:
                ev_new = eval_target_from_scratch(t, cap=budget)
            if ev_new is not None and ev_new[0] < budget:
                try:
                    emit_action(ev_new[1])
                    cand_dag = dag.prune_to_targets()
                    if (
                        cand_dag.op_count() < cur_ops
                        and all(tv in cand_dag.val_to_node for tv in targets)
                    ):
                        dag = cand_dag
                        improved_any = True
                        continue
                except Exception:
                    pass
            dag, base_map, planner = saved_dag, saved_bm, saved_pl
        if not improved_any:
            break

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
# Phase 3A Portfolio Driver
# ---------------------------------------------------------------------------

def solve_puzzle_deep_dag_3a(
    puzzle: Puzzle,
    *,
    fast_mode: bool = False,
) -> tuple[list[Instruction] | None, str]:
    if not puzzle.remaining_targets:
        return [], "deep_dag_3a:empty"
    if puzzle.value_limit <= 64 or puzzle.registers < 10:
        return None, ""

    fac_cache: dict[int, tuple[int, ...]] = {}
    n_rem = len(puzzle.remaining_targets)
    max_bits = max(t.bit_length() for t in puzzle.remaining_targets)
    max_start = max(puzzle.starting_values) if puzzle.starting_values else 0
    is_independent = (max_start >= 80) and (
        math.log10(max(puzzle.remaining_targets) / max(1, min(puzzle.remaining_targets))) < 1.25
    )

    if is_independent:
        return None, ""

    w = 55 if fast_mode else 85
    configs: list[tuple[str, Any]] = []

    if n_rem <= 14 or max_bits <= 26:
        configs.extend(
            [
                ("lean0_hier", lambda: solve_deep_dag_3a(puzzle, init_base_size=0, max_dynamic_base=24, use_hierarchical_mining=True, use_recursive_factor=True, two_phase_mixed=False, beam_width=w, seed=7, fac_cache=fac_cache)),
                ("lean6_hier", lambda: solve_deep_dag_3a(puzzle, init_base_size=6, max_dynamic_base=28, use_hierarchical_mining=True, use_recursive_factor=True, two_phase_mixed=False, beam_width=w, seed=13, fac_cache=fac_cache)),
            ]
        )
    else:
        configs.extend(
            [
                ("lean0_hier_2p", lambda: solve_deep_dag_3a(puzzle, init_base_size=0, max_dynamic_base=32, use_hierarchical_mining=True, use_recursive_factor=True, two_phase_mixed=True, beam_width=w, seed=7, fac_cache=fac_cache)),
                ("lean10_hier_2p", lambda: solve_deep_dag_3a(puzzle, init_base_size=10, max_dynamic_base=34, use_hierarchical_mining=True, use_recursive_factor=True, two_phase_mixed=True, beam_width=w, seed=19, fac_cache=fac_cache)),
            ]
        )
        if not fast_mode:
            configs.extend(
                [
                    ("b18_hier_2p", lambda: solve_deep_dag_3a(puzzle, init_base_size=18, max_dynamic_base=36, use_hierarchical_mining=True, use_recursive_factor=True, two_phase_mixed=True, beam_width=w, seed=29, fac_cache=fac_cache)),
                    ("lean0_nohier_2p", lambda: solve_deep_dag_3a(puzzle, init_base_size=0, max_dynamic_base=32, use_hierarchical_mining=False, use_recursive_factor=True, two_phase_mixed=True, beam_width=w, seed=41, fac_cache=fac_cache)),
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
            best_name = f"deep_dag_3a:{name}"

    return best_prog, best_name


def _worker(args: tuple[Puzzle, bool]) -> tuple[str, list[Instruction] | None, str]:
    puzzle, fast_mode = args
    prog, name = solve_puzzle_deep_dag_3a(puzzle, fast_mode=fast_mode)
    return puzzle.id, prog, name


def run_deep_dag_3a(
    puzzles_csv: Path = Path("data/puzzles.csv"),
    store_dir: Path = Path("best_solutions/scored"),
    export_csv: Path | None = Path("submissions/deep_dag_3a.csv"),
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
    solved_3a = 0

    work_items = [(p, fast_mode) for p in puzzles]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results_iter = ex.map(_worker, work_items, chunksize=4)
            for idx, (pid, prog, winner) in enumerate(results_iter, start=1):
                p = puzzle_by_id[pid]
                if prog is not None:
                    solved_3a += 1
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
            prog, winner = solve_puzzle_deep_dag_3a(p, fast_mode=fm)
            if prog is not None:
                solved_3a += 1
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
        "solved_by_3a": solved_3a,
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
    parser = argparse.ArgumentParser(description="Run Santa 2026 Phase 3A Deep Hierarchical DAG Solver.")
    parser.add_argument("--puzzles", type=Path, default=Path("data/puzzles.csv"))
    parser.add_argument("--store", type=Path, default=Path("best_solutions/scored"))
    parser.add_argument("--export", type=Path, default=Path("submissions/deep_dag_3a.csv"))
    parser.add_argument("--no-store", action="store_true")
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1))
    args = parser.parse_args(argv)

    summary = run_deep_dag_3a(
        puzzles_csv=args.puzzles,
        store_dir=args.store,
        export_csv=None if args.no_store else args.export,
        update_store=not args.no_store,
        workers=args.workers,
        fast_mode=args.fast,
    )
    print("\n=== deep_dag_3a Summary ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
