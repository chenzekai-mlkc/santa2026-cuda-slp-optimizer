from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..models import Instruction, Puzzle, load_puzzles
from ..store import SolutionStore
from ..verifier import verify_program
from .dag_2b import (
    _balanced_factor_splits,
    _emit_pow_ssa,
    build_ssa_dictionary,
    emit_synth_plan_to_ssa,
    factorize_int,
)
from .deep_dag_3a import mine_hierarchical_ancestors
from .multibase_2a import MultiBaseBeamPlanner
from .numba_gated_3b import (
    _INF_ERR,
    _INT64_SAFE_LIMIT,
    build_vp_tables,
    compile_best_ssa,
    get_eligible_with_penalty,
    prune_dag_excluding,
    reachable_op_count,
    ripup_internal_nodes,
    search_vp_numba,
    solve_puzzle_numba_gated_3b,
    solve_unified_s_3b,
    warmup_numba_3b,
)
from .ssa_dag import SSADag


# ---------------------------------------------------------------------------
# Stage 1: Refined Hierarchical Ancestor Miner (3B)
# ---------------------------------------------------------------------------

def mine_hierarchical_ancestors_3b(
    puzzle: Puzzle,
    *,
    fac_cache: dict[int, tuple[int, ...]] | None = None,
) -> tuple[list[int], list[int], list[int]]:
    """Phase 3B refinement of 3-tier bottom-up ancestor mining.

    Preserves 3A's high-precision exact square & backbone recovery, while:
      1. Stripping small parasitic factors (2, 3, 5) from non-square L1 roots
         when the primitive divisor has >= pool support (e.g. 5*163451 -> 163451).
      2. Extracting Layer-3 product roots q = round(t / b2) (e.g. 63178 in practice_0015).
      3. Refreshing Layer-2 pairwise products r_i * r_j with any newly discovered L1 roots.
    """
    if fac_cache is None:
        fac_cache = {}
    sf, l1, l2 = mine_hierarchical_ancestors(puzzle, fac_cache=fac_cache)
    ts = sorted(puzzle.remaining_targets)
    if len(ts) < 2:
        return sf, l1, l2

    vlim = puzzle.value_limit
    t_set = set(ts) | set(puzzle.starting_values)
    pool = sorted(set(ts) | set(l2))

    # Identify which L1 roots are exact/tight square roots (NEVER strip factors from those!)
    exact_sq: set[int] = set()
    for r in l1:
        sq_tol = min(2_000, max(32, r // 50))
        for v in pool:
            if abs(v - r * r) <= sq_tol:
                exact_sq.add(r)
                break
            if v >= r * r * 2:
                c = round(v / (r * r))
                if 2 <= c <= 36 and abs(v - c * r * r) <= min(256, max(16, r // 200)):
                    exact_sq.add(r)
                    break

    def _root_support_count(r: int) -> int:
        rem_tol = min(1_500, max(16, r // 100))
        cnt = 0
        for v in pool:
            if v <= r:
                continue
            q, rem = divmod(v, r)
            if rem > r // 2:
                q += 1
                rem = r - rem
            if q >= 2 and rem <= rem_tol:
                cnt += 1
        return cnt

    # 1. Primitive-root cleanup on non-square L1 roots (e.g. 817255 = 5*163451 -> 163451)
    refined_l1: list[int] = []
    seen_l1: set[int] = set()
    for r in l1:
        cur = r
        if cur not in exact_sq and cur >= 1_000:
            base_sup = _root_support_count(cur)
            for sp in (2, 3, 5):
                while cur % sp == 0 and cur // sp >= 1_000:
                    cand = cur // sp
                    if cand not in t_set and _root_support_count(cand) >= base_sup:
                        cur = cand
                        base_sup = _root_support_count(cur)
                    else:
                        break
        if cur not in seen_l1 and cur not in t_set and cur <= vlim:
            seen_l1.add(cur)
            refined_l1.append(cur)

    # 2. Extract high-confidence Layer-3 product roots q = round(t / b2) (e.g. 63178)
    b2_large = sorted(l2, reverse=True)[:8]
    l3_hits: dict[int, int] = {}
    for t in ts:
        for b2 in b2_large:
            if b2 < 100_000 or t < b2 * 1_000:
                continue
            q = round(t / b2)
            rem = abs(t - q * b2)
            if 1_000 <= q <= 2_000_000 and rem <= min(500, max(32, b2 // 10_000)):
                l3_hits[q] = l3_hits.get(q, 0) + (2 if rem <= 64 else 1)
                if q % 2 == 0 and q // 2 >= 1_000:
                    l3_hits[q // 2] = l3_hits.get(q // 2, 0) + 1

    for q, sc in sorted(l3_hits.items(), key=lambda kv: (-kv[1], kv[0])):
        if len(refined_l1) >= 8:
            break
        if sc >= 2 and q not in seen_l1 and q not in t_set and q not in l2 and q <= vlim:
            if not any((q % p == 0 and q // p <= 12) or (p % q == 0 and p // q <= 12) for p in refined_l1):
                seen_l1.add(q)
                refined_l1.append(q)

    # 3. Refresh Layer-2 pairwise products r_i * r_j with refined L1 roots
    b2_set = set(l2)
    for i in range(len(refined_l1)):
        ri = refined_l1[i]
        if ri < 500:
            continue
        for j in range(i, len(refined_l1)):
            rj = refined_l1[j]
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

    refined_l1.sort()
    return sf, refined_l1, sorted(b2_set)


# ---------------------------------------------------------------------------
# Stage 2: Deep-DAG 3B Solver (Hierarchical + Structured + Numba VP + Rip-Up)
# ---------------------------------------------------------------------------

def solve_deep_dag_3b(
    puzzle: Puzzle,
    *,
    init_base_size: int = 0,
    reg_cap: int = 44,
    max_v_pool: int = 240,
    use_hierarchical_mining: bool = True,
    win_rad: int = 4,
    stage2_top_k: int = 6,
    do_internal_ripup: bool = True,
    do_target_ripup: bool = True,
    seed: int = 7,
    fac_cache: dict[int, tuple[int, ...]] | None = None,
) -> list[Instruction] | None:
    """Unified Phase 3B Deep-DAG solver fusing hierarchical ancestor mining,
    structured relational moves, Numba P=S_1(V) two-pointer MITM, and
    Internal + Target Monotonic Rip-Up."""
    remaining = puzzle.remaining_targets
    if not remaining:
        return []
    if not puzzle.starting_values or puzzle.value_limit < 16 or puzzle.registers < 12:
        return None
    if puzzle.value_limit > _INT64_SAFE_LIMIT:
        return None

    vlim = puzzle.value_limit
    targets = sorted(remaining)
    targets_set = set(targets)
    if fac_cache is None:
        fac_cache = {}
    eff_reg_cap = min(reg_cap, puzzle.registers - 4)
    if eff_reg_cap < 8:
        return None

    dag = SSADag(puzzle)
    sf: list[int] = []
    l1: list[int] = []
    l2: list[int] = []
    if use_hierarchical_mining and len(targets) >= 3:
        sf, l1, l2 = mine_hierarchical_ancestors_3b(puzzle, fac_cache=fac_cache)

    if init_base_size > 0:
        base_map = build_ssa_dictionary(
            dag,
            min(init_base_size, eff_reg_cap - 2),
            adaptive_vals=targets + sf + l1,
            n_adaptive=min(4, max(0, init_base_size // 3)),
            n_small=min(8, init_base_size),
            seed=seed,
        )
    else:
        base_map = {dag.nodes[i].val: i for i in range(dag.n_starts)}
        if 1 not in base_map:
            base_map[1] = dag.add_op("/", 0, 0)
        if 2 not in base_map and 2 <= vlim:
            base_map[2] = dag.add_op("+", base_map[1], base_map[1])

    fallback_planner = MultiBaseBeamPlanner(
        base_map, vlim, beam_width=70, use_3op_leaf=True, max_3op_checks=8
    )

    def build_ctx(cur_dag: SSADag) -> tuple[Any, ...]:
        elig = get_eligible_with_penalty(cur_dag, reg_cap=eff_reg_cap)
        elig_map = {v: u for v, u, _ in elig}
        bm: dict[int, int] = {}
        max_bm = min(34, eff_reg_cap - 6)
        for v in sorted(elig_map):
            if 1 <= v <= 20_000 and len(bm) < max_bm:
                bm[v] = elig_map[v]
        pl = (
            MultiBaseBeamPlanner(bm, vlim, beam_width=70, use_3op_leaf=True, max_3op_checks=8)
            if len(bm) >= 2
            else fallback_planner
        )
        if len(elig) <= max_v_pool:
            items = sorted(elig, key=lambda x: x[0])
        else:
            s = sorted(elig, key=lambda x: x[0])
            keep_small = min(44, max_v_pool // 4)
            items = s[:keep_small] + s[-(max_v_pool - keep_small):]
            items.sort(key=lambda x: x[0])
        V = np.array([x[0] for x in items], dtype=np.int64)
        V_nids = [x[1] for x in items]
        V_pen = np.array([x[2] for x in items], dtype=np.int32)
        vp = build_vp_tables(V, V_pen, np.int64(vlim))
        return elig_map, bm, pl, V, V_nids, V_pen, vp

    def emit_P_on(
        cur_dag: SSADag, idx: int, V_nids: Sequence[int], P_op: np.ndarray, P_i: np.ndarray, P_j: np.ndarray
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

    def emit_plan_on(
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
        if mode == "beam":
            return emit_synth_plan_to_ssa(cur_dag, plan[1])
        if mode == "numba":
            _, tk, ta, tb, top1, tse, sk, sa, sb, sop, sc, ss2 = plan
            if tk == 0:
                return emit_sub4_on(cur_dag, sk, sa, sb, sop, sc, ss2, V_nids, P_op, P_i, P_j)
            nw = emit_top_on(cur_dag, tk, ta, tb, top1, V_nids, P_op, P_i, P_j)
            ne = emit_sub4_on(cur_dag, sk, sa, sb, sop, sc, ss2, V_nids, P_op, P_i, P_j)
            return cur_dag.add_op("+" if tse == 1 else "-", nw, ne)
        if mode == "rec":
            _, tk, ta, tb, top1, tse, sub_pl = plan
            nw = emit_top_on(cur_dag, tk, ta, tb, top1, V_nids, P_op, P_i, P_j)
            ne = emit_plan_on(cur_dag, sub_pl, V_nids, P_op, P_i, P_j)
            return cur_dag.add_op("+" if tse == 1 else "-", nw, ne)
        if mode == "bin":
            _, op, p1, p2 = plan
            n1 = emit_plan_on(cur_dag, p1, V_nids, P_op, P_i, P_j)
            n2 = emit_plan_on(cur_dag, p2, V_nids, P_op, P_i, P_j)
            return cur_dag.add_op(op, n1, n2)
        if mode == "pow":
            return _emit_pow_ssa(cur_dag, emit_plan_on(cur_dag, plan[1], V_nids, P_op, P_i, P_j), plan[2])
        raise RuntimeError(f"Unknown deep_dag_3b plan mode: {mode!r}")

    def eval_on(
        T: int,
        cap: int,
        ctx: tuple[Any, ...],
        depth: int = 0,
        *,
        fast_screen: bool = False,
    ) -> tuple[int, int, tuple[Any, ...]] | None:
        elig_map, _, pl, V, _, V_pen, vp = ctx
        v_ht_k, v_ht_i, P_val, _, _, _, P_pen, p_ht_k, p_ht_i = vp
        if T in elig_map:
            return (0, 0, ("live", elig_map[T]))
        if cap <= 0 or T < 1 or T > vlim:
            return None

        best_c = cap + 1
        best_pen = 10**9
        best_p: tuple[Any, ...] | None = None

        # 1. Numba 0..8 op search over V and P = S_1(V)
        wr = 1 if fast_screen else (win_rad if depth == 0 else 2)
        nr = 12 if fast_screen else (32 if depth == 0 else 10)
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
            min(cap, 10),
            wr,
            nr,
        )
        bc, bpen, btk, bta, btb, btop1, btse, bsk, bsa, bsb, bsop, bsc, bss2 = res[:13]
        r_err, r_bops, r_tk, r_ta, r_tb, r_top1, r_tse = res[13:]
        if btk != -1 and bsk != -1 and bc < best_c:
            best_c = int(bc)
            best_pen = int(bpen)
            best_p = (
                "numba",
                int(btk), int(bta), int(btb), int(btop1), int(btse),
                int(bsk), int(bsa), int(bsb), int(bsop), int(bsc), int(bss2),
            )
        if best_c <= 1:
            return (best_c, best_pen, best_p)

        # 2. Structured relational moves: near_mult u*q +- r, factored (u*q1 +- r1)*g, gcd_jump
        if depth == 0 and best_c > 2:
            t_bl = T.bit_length()
            nm_cands: list[tuple[int, int, int, str, int]] = []
            fnm_cands: list[tuple[int, int, int, str, int, int]] = []
            gcd_cands: list[tuple[int, int, int, int]] = []
            for u_val, nu in elig_map.items():
                if u_val >= 64 and u_val < T:
                    q_fl, r_fl = divmod(T, u_val)
                    for q_c, aop, r_c in ((q_fl, "+", r_fl), (q_fl + 1, "-", u_val - r_fl)):
                        if q_c < 2 or r_c <= 0:
                            continue
                        if aop == "-" and u_val * q_c > vlim:
                            continue
                        sc = (0 if q_c in elig_map else q_c.bit_length()) + (
                            0 if r_c in elig_map else r_c.bit_length()
                        )
                        if sc + 6 < t_bl:
                            nm_cands.append((sc, nu, q_c, aop, r_c))
                        g = math.gcd(q_c, r_c)
                        if g >= 2:
                            q1, r1 = q_c // g, r_c // g
                            if aop == "+" or u_val * q1 <= vlim:
                                sc_f = (
                                    (0 if q1 == 1 or q1 in elig_map else q1.bit_length())
                                    + (0 if r1 in elig_map else r1.bit_length())
                                    + (0 if g in elig_map else g.bit_length())
                                    + (0 if q1 == 1 else 2)
                                )
                                if sc_f + 6 < t_bl:
                                    fnm_cands.append((sc_f, nu, q1, aop, r1, g))
                if not fast_screen and u_val >= 64 and u_val != T:
                    g_ut = math.gcd(u_val, T)
                    if g_ut >= 32 and g_ut != u_val and g_ut != T:
                        d1, d2 = u_val // g_ut, T // g_ut
                        sc_g = (0 if d1 in elig_map else d1.bit_length()) + (
                            0 if d2 in elig_map else d2.bit_length()
                        )
                        if sc_g + 6 < t_bl:
                            gcd_cands.append((sc_g, nu, d1, d2))

            max_rel = 2 if fast_screen else 4
            nm_cands.sort(key=lambda x: x[0])
            for _, nu, q_val, aop, r_val in nm_cands[:max_rel]:
                sq = eval_on(q_val, best_c - 3, ctx, depth=1, fast_screen=fast_screen)
                if sq is None or sq[0] + 2 >= best_c:
                    continue
                sr = eval_on(r_val, best_c - 3 - sq[0], ctx, depth=1, fast_screen=fast_screen)
                if sr is not None and sq[0] + sr[0] + 2 < best_c:
                    best_c = sq[0] + sr[0] + 2
                    best_pen = 400
                    best_p = ("bin", aop, ("bin", "*", ("live", nu), sq[2]), sr[2])

            fnm_cands.sort(key=lambda x: x[0])
            for _, nu, q1, aop, r1, g_val in fnm_cands[:max_rel]:
                bops_f = 2 if q1 == 1 else 3
                if bops_f >= best_c:
                    continue
                sg = eval_on(g_val, best_c - bops_f - 1, ctx, depth=1, fast_screen=fast_screen)
                if sg is None or sg[0] + bops_f >= best_c:
                    continue
                if q1 == 1:
                    sr1 = eval_on(r1, best_c - 3 - sg[0], ctx, depth=1, fast_screen=fast_screen)
                    if sr1 is not None and sg[0] + sr1[0] + 2 < best_c:
                        best_c = sg[0] + sr1[0] + 2
                        best_pen = 400
                        best_p = ("bin", "*", ("bin", aop, ("live", nu), sr1[2]), sg[2])
                else:
                    sq1 = eval_on(q1, best_c - 4 - sg[0], ctx, depth=1, fast_screen=fast_screen)
                    if sq1 is None or sg[0] + sq1[0] + 3 >= best_c:
                        continue
                    sr1 = eval_on(r1, best_c - 4 - sg[0] - sq1[0], ctx, depth=1, fast_screen=fast_screen)
                    if sr1 is not None and sg[0] + sq1[0] + sr1[0] + 3 < best_c:
                        best_c = sg[0] + sq1[0] + sr1[0] + 3
                        best_pen = 400
                        best_p = (
                            "bin", "*",
                            ("bin", aop, ("bin", "*", ("live", nu), sq1[2]), sr1[2]),
                            sg[2],
                        )

            if not fast_screen and gcd_cands:
                gcd_cands.sort(key=lambda x: x[0])
                for _, nu, d1, d2 in gcd_cands[:2]:
                    s1 = eval_on(d1, best_c - 3, ctx, depth=1, fast_screen=True)
                    if s1 is None or s1[0] + 2 >= best_c:
                        continue
                    s2 = eval_on(d2, best_c - 3 - s1[0], ctx, depth=1, fast_screen=True)
                    if s2 is not None and s1[0] + s2[0] + 2 < best_c:
                        best_c = s1[0] + s2[0] + 2
                        best_pen = 400
                        best_p = ("bin", "*", ("bin", "/", ("live", nu), s1[2]), s2[2])

        if fast_screen:
            # In fast screening mode, skip heavy depth-1 recursion & beam if already found <= 7
            if best_p is None and T.bit_length() <= 46:
                bm_res = pl.plan_value(T, cap=cap, allow_3op_leaf=False)
                if bm_res is not None and bm_res[0] < best_c:
                    best_c = bm_res[0]
                    best_pen = 0
                    best_p = ("beam", bm_res[1])
            return (best_c, best_pen, best_p) if best_p is not None else None

        # 3. Depth-1 residual recursion (crucial for 55-60b mixed tails!)
        if depth == 0 and best_c > 6 and len(r_err) > 0:
            cands: list[tuple[int, int, int, int]] = []
            for idx in range(len(r_err)):
                err = int(r_err[idx])
                if err >= int(_INF_ERR) - 1:
                    continue
                bops = int(r_bops[idx])
                if bops + 2 >= best_c:
                    continue
                if err.bit_length() + 6 < T.bit_length():
                    cands.append((err.bit_length() + bops * 5, err, bops, idx))
            cands.sort(key=lambda x: x[0])
            for _, err, bops, idx in cands[:5]:
                rem_c = best_c - bops - 1
                if rem_c <= 1:
                    continue
                sub = eval_on(err, rem_c - 1, ctx, depth=1)
                if sub is not None and bops + 1 + sub[0] < best_c:
                    best_c = bops + 1 + sub[0]
                    best_pen = 3000 + sub[1]
                    best_p = (
                        "rec",
                        int(r_tk[idx]), int(r_ta[idx]), int(r_tb[idx]),
                        int(r_top1[idx]), int(r_tse[idx]), sub[2],
                    )

        # 4. Exact/near-square & balanced factor splits (<= 52b)
        if best_c > 2 and 64 <= T and T.bit_length() <= 52 and depth <= 1:
            rt = math.isqrt(T)
            rr = rt if (T - rt * rt) <= ((rt + 1) * (rt + 1) - T) else (rt + 1)
            if rr >= 4 and rr * rr <= vlim:
                if rr * rr == T:
                    sr = eval_on(rr, best_c - 2, ctx, depth=depth + 1)
                    if sr is not None and sr[0] + 1 < best_c:
                        best_c = sr[0] + 1
                        best_pen = sr[1]
                        best_p = ("pow", sr[2], 2)
                elif depth == 0 and best_c > 3 and abs(T - rr * rr) <= min(2_048, max(32, rr // 50)):
                    d = abs(T - rr * rr)
                    sr = eval_on(rr, best_c - 3, ctx, depth=1)
                    if sr is not None and sr[0] + 2 < best_c:
                        sd = eval_on(d, best_c - 3 - sr[0], ctx, depth=1)
                        if sd is not None and sr[0] + sd[0] + 2 < best_c:
                            best_c = sr[0] + sd[0] + 2
                            best_pen = sr[1] + sd[1]
                            best_p = ("bin", "+" if T > rr * rr else "-", ("pow", sr[2], 2), sd[2])
            if depth == 0 and best_c > 3:
                facs = factorize_int(T, fac_cache)
                if len(facs) >= 2:
                    for a_val, b_val in _balanced_factor_splits(facs, T)[:2]:
                        sa = eval_on(a_val, best_c - 2, ctx, depth=1)
                        if sa is None or sa[0] + 1 >= best_c:
                            continue
                        sb = eval_on(b_val, best_c - 2 - sa[0], ctx, depth=1)
                        if sb is not None and sa[0] + sb[0] + 1 < best_c:
                            best_c = sa[0] + sb[0] + 1
                            best_pen = sa[1] + sb[1]
                            best_p = ("bin", "*", sa[2], sb[2])

        # 5. Multibase beam fallback
        if best_p is None or (depth == 0 and best_c > 6) or (depth == 1 and best_c > 4 and T.bit_length() <= 44):
            bcap = min(cap, best_c - 1) if best_p is not None else cap
            if bcap >= 1:
                bm_res = pl.plan_value(T, cap=bcap, allow_3op_leaf=(depth == 0))
                if bm_res is not None and bm_res[0] < best_c:
                    best_c = bm_res[0]
                    best_pen = 0
                    best_p = ("beam", bm_res[1])

        return (best_c, best_pen, best_p) if best_p is not None else None

    # 3. Synthesize mined ancestors bottom-up: shared_factors -> layer1_roots -> layer2_backbones
    for anc in sf + l1 + l2:
        if anc in dag.val_to_node or anc < 1 or anc > vlim:
            continue
        ctx = build_ctx(dag)
        ev = eval_on(anc, 22, ctx, depth=0)
        if ev is not None:
            emit_plan_on(dag, ev[2], ctx[4], ctx[6][3], ctx[6][4], ctx[6][5])

    # 4. Two-stage cheapest-next synthesis of all targets
    pending = [t for t in targets if t not in dag.val_to_node]
    while pending:
        ctx = build_ctx(dag)
        if len(pending) <= stage2_top_k:
            cand_targets = pending
        else:
            screened: list[tuple[int, int, int]] = []
            best_sc_c = 16
            for t in pending:
                ev_s = eval_on(t, best_sc_c, ctx, depth=0, fast_screen=True)
                if ev_s is not None:
                    c_s, pen_s, _ = ev_s
                    if c_s < best_sc_c:
                        best_sc_c = c_s
                    screened.append((c_s, pen_s, t))
                else:
                    screened.append((20, t.bit_length(), t))
            screened.sort(key=lambda x: (x[0], x[1], x[2]))
            cand_targets = [x[2] for x in screened[:stage2_top_k]]

        best_ch: tuple[int, int, int, tuple[Any, ...]] | None = None
        for t in cand_targets:
            cur_cap = best_ch[0] if best_ch is not None else 20
            ev = eval_on(t, cur_cap, ctx, depth=0)
            if ev is not None:
                c, pen, pl_act = ev
                if best_ch is None or (c, pen) < (best_ch[0], best_ch[1]):
                    best_ch = (c, pen, t, pl_act)

        if best_ch is None:
            t0 = pending[0]
            ev = eval_on(t0, 36, ctx, depth=0)
            if ev is None:
                return None
            best_ch = (ev[0], ev[1], t0, ev[2])

        _, _, t_star, pl_star = best_ch
        nid = emit_plan_on(dag, pl_star, ctx[4], ctx[6][3], ctx[6][4], ctx[6][5])
        if dag.nodes[nid].val != t_star:
            return None
        pending = [t for t in pending if t not in dag.val_to_node]

    dag = dag.prune_to_targets()

    # 4.5a Internal Non-Target Node Rip-Up
    if do_internal_ripup:
        def _resynth_internal(d_safe: SSADag, val: int, budget: int) -> int | None:
            ctx = build_ctx(d_safe)
            ev = eval_on(val, budget, ctx, depth=0)
            if ev is None or ev[0] > budget:
                return None
            return emit_plan_on(d_safe, ev[2], ctx[4], ctx[6][3], ctx[6][4], ctx[6][5])

        dag = ripup_internal_nodes(
            dag, targets_set, _resynth_internal, max_passes=2, min_cone=4, max_attempts=8
        )

    # 4.5b Target Rip-Up
    if do_target_ripup:
        for _ in range(2):
            improved = False
            cur_ops = dag.op_count()
            t_excl: list[tuple[int, int]] = []
            for tv in targets_set:
                excl = cur_ops - reachable_op_count(dag, targets_set - {tv})
                if excl >= 3:
                    t_excl.append((excl, tv))
            t_excl.sort(reverse=True)
            for _, tv in t_excl[:10]:
                cur_ops = dag.op_count()
                dag_wo = prune_dag_excluding(dag, targets_set - {tv})
                budget = cur_ops - dag_wo.op_count()
                if budget <= 2 or tv in dag_wo.val_to_node:
                    continue
                ctx = build_ctx(dag_wo)
                ev = eval_on(tv, budget - 1, ctx, depth=0)
                if ev is not None and ev[0] < budget:
                    emit_plan_on(dag_wo, ev[2], ctx[4], ctx[6][3], ctx[6][4], ctx[6][5])
                    cand = dag_wo.prune_to_targets()
                    if cand.op_count() < cur_ops and all(x in cand.val_to_node for x in targets_set):
                        dag = cand
                        improved = True
            if not improved:
                break

    return compile_best_ssa(puzzle, dag)


# ---------------------------------------------------------------------------
# Phase 3B Unified Portfolio Driver (All 1,000 Puzzles!)
# ---------------------------------------------------------------------------

def solve_puzzle_phase_3b(
    puzzle: Puzzle,
    *,
    fast_mode: bool = False,
) -> tuple[list[Instruction] | None, str]:
    """Run the optimal Phase 3B Numba portfolio for any puzzle family."""
    rem = puzzle.remaining_targets
    if not rem:
        return [], "phase_3b:empty"
    if puzzle.value_limit <= 64 or puzzle.registers < 12 or puzzle.value_limit > _INT64_SAFE_LIMIT:
        return None, ""

    ts = sorted(rem)
    max_bits = ts[-1].bit_length()
    if max_bits <= 10:
        return None, ""  # Tiny puzzles are already exact-A* optimal

    max_start = max(puzzle.starting_values) if puzzle.starting_values else 0
    span_log10 = math.log10(ts[-1] / max(1, ts[0])) if ts[0] > 0 else 10.0
    is_independent = (max_start >= 80) and (span_log10 < 1.25)

    # 1. Pure Independent Puzzles -> Numba Unified-S Pressure-Gated SSA Portfolio!
    if is_independent:
        return solve_puzzle_numba_gated_3b(puzzle, fast_mode=fast_mode)

    # 2. Detect Mixed Puzzles (high-bit random tail >= 40b mixed with lower-bit DAG targets)
    high_bit_cnt = sum(1 for t in ts if t.bit_length() >= max_bits - 3)
    low_bit_cnt = sum(1 for t in ts if t.bit_length() <= max_bits - 6)
    is_mixed_like = (max_bits >= 38) and (high_bit_cnt >= 6) and (low_bit_cnt >= 5)

    fac_cache: dict[int, tuple[int, ...]] = {}
    best_prog: list[Instruction] | None = None
    best_name = ""

    def _try(prog: list[Instruction] | None, name: str) -> None:
        nonlocal best_prog, best_name
        if prog is not None and verify_program(puzzle, prog).valid:
            if best_prog is None or len(prog) < len(best_prog):
                best_prog = prog
                best_name = name

    if is_mixed_like:
        # Mixed puzzles: fuse BOTH Deep-DAG 3B (hierarchical + VP) AND Unified-S!
        _try(
            solve_deep_dag_3b(
                puzzle, init_base_size=0, reg_cap=44, max_v_pool=240,
                use_hierarchical_mining=True, seed=7, fac_cache=fac_cache,
            ),
            "deep_dag_3b:mix_lean0_hier",
        )
        if not fast_mode:
            _try(
                solve_unified_s_3b(
                    puzzle, init_base_size=8, reg_cap=44, max_v=200,
                    n_core=42, max_s=200_000, stage2_win_rad=2, stage2_top_k=5,
                    seed=7, fac_cache=fac_cache,
                ),
                "numba_gated_3b:mix_us_b8",
            )
            _try(
                solve_deep_dag_3b(
                    puzzle, init_base_size=8, reg_cap=44, max_v_pool=240,
                    use_hierarchical_mining=False, seed=19, fac_cache=fac_cache,
                ),
                "deep_dag_3b:mix_vp_b8",
            )
    else:
        # Shared / Multiplicative structured DAGs: lean0 + lean6 hierarchical Deep-DAG 3B!
        _try(
            solve_deep_dag_3b(
                puzzle, init_base_size=0, reg_cap=44, max_v_pool=240,
                use_hierarchical_mining=True, seed=7, fac_cache=fac_cache,
            ),
            "deep_dag_3b:lean0_hier",
        )
        if not fast_mode:
            _try(
                solve_deep_dag_3b(
                    puzzle, init_base_size=6, reg_cap=44, max_v_pool=240,
                    use_hierarchical_mining=True, seed=7, fac_cache=fac_cache,
                ),
                "deep_dag_3b:lean6_hier",
            )
            # If still expensive (>= 180 ops & >= 44b), also try Unified-S (catches disguised mixed!)
            if best_prog is None or (len(best_prog) >= 180 and max_bits >= 44):
                _try(
                    solve_unified_s_3b(
                        puzzle, init_base_size=8, reg_cap=44, max_v=200,
                        n_core=42, max_s=200_000, stage2_win_rad=2, stage2_top_k=5,
                        seed=7, fac_cache=fac_cache,
                    ),
                    "numba_gated_3b:fallback_us_b8",
                )

    return best_prog, best_name


def _worker_phase_3b(
    args: tuple[Puzzle, bool],
) -> tuple[str, list[Instruction] | None, str, float]:
    puzzle, fast_mode = args
    t0 = time.perf_counter()
    prog, strategy = solve_puzzle_phase_3b(puzzle, fast_mode=fast_mode)
    return puzzle.id, prog, strategy, time.perf_counter() - t0


def run_phase_3b_sweep(
    puzzles_csv: Path,
    store_dir: Path,
    *,
    workers: int | None = None,
    fast_mode: bool = False,
    export_csv: Path | None = None,
    only_family: str | None = None,
) -> dict[str, Any]:
    puzzles = load_puzzles(puzzles_csv)
    store = SolutionStore(store_dir)
    if workers is None:
        workers = max(1, min(12, (os.cpu_count() or 4) - 2))

    # Warm up and cache all Numba kernels ONCE in parent process before spawning pool!
    print("[phase_3b] Warming up Numba JIT cache...", flush=True)
    warmup_numba_3b()

    if only_family:
        from ..eda import extract_features
        target_puzzles = [p for p in puzzles if extract_features(p).inferred_family == only_family]
    else:
        target_puzzles = [p for p in puzzles if p.remaining_targets and max(t.bit_length() for t in p.remaining_targets) > 10]

    # Sort hardest / largest first for optimal multiprocessing load balance!
    target_puzzles.sort(key=lambda p: -max(t.bit_length() for t in p.remaining_targets))
    puz_by_id = {p.id: p for p in target_puzzles}

    t0 = time.perf_counter()
    improved = 0
    saved_total = 0
    solved = 0

    print(
        f"[phase_3b] Starting sweep on {len(target_puzzles)} puzzles using {workers} workers "
        f"(fast_mode={fast_mode})...",
        flush=True,
    )

    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_worker_phase_3b, (p, fast_mode)) for p in target_puzzles]
        for idx, fut in enumerate(as_completed(futures), 1):
            pid, prog, strategy, _dt = fut.result()
            puz = puz_by_id[pid]
            if prog is not None:
                solved += 1
                res = store.update(puz, prog, strategy)
                if res.status == "improved" and res.old_steps is not None and res.new_steps is not None:
                    improved += 1
                    saved_total += res.old_steps - res.new_steps
                elif res.status == "added":
                    improved += 1
            if idx % 25 == 0 or idx == len(target_puzzles):
                elapsed = time.perf_counter() - t0
                rate = idx / max(0.01, elapsed)
                eta = (len(target_puzzles) - idx) / max(0.01, rate)
                print(
                    f"[phase_3b] {idx:4d}/{len(target_puzzles)} | improved={improved:3d} "
                    f"saved=-{saved_total:5d} | elapsed={elapsed:6.1f}s eta={eta:6.1f}s",
                    flush=True,
                )

    summary = store.summary(puzzles)
    total_steps = int(summary["total_steps"])
    print(
        f"[phase_3b] DONE in {time.perf_counter()-t0:.1f}s | solved={solved}/{len(target_puzzles)} "
        f"| improved={improved} | saved=-{saved_total} | NEW TOTAL={total_steps:,}",
        flush=True,
    )

    if export_csv is not None:
        ver = store.export_submission(puzzles, export_csv)
        print(
            f"[phase_3b] Exported & verified {export_csv}: valid={ver.valid}, "
            f"puzzles={ver.valid_count}/{ver.puzzle_count}, "
            f"total_steps={ver.total_steps:,}, max_steps={ver.max_steps}, "
            f"max_bytes={ver.max_byte_size:,}",
            flush=True,
        )
        if not ver.valid:
            raise RuntimeError(f"Submission verification failed: {ver.errors[:5]}")

    return {
        "solved": solved,
        "improved": improved,
        "saved": saved_total,
        "total_steps": total_steps,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Santa 2026 Phase 3B Numba Gated-SSA + Deep-DAG Sweep")
    ap.add_argument("--puzzles", type=Path, default=Path(r"D:\Antigravity\11_Santa_2026\data\puzzles.csv"))
    ap.add_argument("--store", type=Path, default=Path(r"D:\Antigravity\11_Santa_2026\best_solutions\scored"))
    ap.add_argument("--export", type=Path, default=Path(r"D:\Antigravity\11_Santa_2026\submissions\phase_3b.csv"))
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--family", type=str, default=None)
    args = ap.parse_args()
    run_phase_3b_sweep(
        args.puzzles,
        args.store,
        workers=args.workers,
        fast_mode=args.fast,
        export_csv=args.export,
        only_family=args.family,
    )


if __name__ == "__main__":
    main()
