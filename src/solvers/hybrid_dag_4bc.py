from __future__ import annotations

import argparse
import collections
from concurrent.futures import ProcessPoolExecutor, as_completed
import math
import os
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
    mine_hidden_backbones,
)
from .deep_dag_3b import mine_hierarchical_ancestors_3b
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


# ---------------------------------------------------------------------------
# Stage 1: Phase 4BC Clean Multi-Layer Ancestor Miner
#   - Relaxed near-square recovery (fixes root blindness when d > 2000)
#   - Triangle root recovery: R_a ~= isqrt(X_ab * X_ac // X_bc)
#   - Strict high-confidence L1 filtering (eliminates junk-root lock-in)
#   - Snapped clean L2 products + recurring small multiplier chain mining
# ---------------------------------------------------------------------------

def mine_hierarchical_ancestors_4bc(
    puzzle: Puzzle,
    *,
    fac_cache: dict[int, tuple[int, ...]] | None = None,
) -> tuple[list[int], list[int], list[int]]:
    """Return ``(shared_small_mults, clean_l1_roots, clean_l2_backbones)``."""
    if fac_cache is None:
        fac_cache = {}
    ts = sorted(puzzle.remaining_targets)
    if len(ts) < 2:
        return [], [], []

    vlim = puzzle.value_limit
    t_set = set(ts) | set(puzzle.starting_values)

    sf_3b, l1_3b, l2_3b = mine_hierarchical_ancestors_3b(puzzle, fac_cache=fac_cache)
    raw_bb = mine_hidden_backbones(puzzle, max_backbones=20)
    raw_l2_all = sorted(set(l2_3b) | set(raw_bb))

    def _target_support(x: int) -> int:
        if x < 16:
            return 0
        tol = min(20_000, max(32, x // 250))
        cnt = 0
        for t in ts:
            if t < x:
                continue
            q = round(t / x)
            if q < 1:
                continue
            r = abs(t - q * x)
            if r <= tol:
                cnt += 1
            elif q >= 2:
                di = round((t - q * x) / q)
                do = abs((t - q * x) - q * di)
                if abs(di) <= min(2_000, max(32, x // 500)) and do <= min(4_000, max(64, q // 4)):
                    cnt += 1
        return cnt

    # 1. Deduplicate noisy raw L2 into representative clusters
    l2_scored = [(_target_support(x), x) for x in raw_l2_all if 10_000 <= x <= vlim]
    l2_scored.sort(key=lambda kv: (-kv[0], kv[1]))
    b2_reps: list[int] = []
    for sup, x in l2_scored:
        if sup < 2:
            continue
        if any(abs(x - b) <= max(5_000, min(x, b) // 5_000) for b in b2_reps):
            continue
        b2_reps.append(x)
        if len(b2_reps) >= 14:
            break

    pool = sorted(set(ts) | set(b2_reps))
    l1_votes: dict[int, int] = collections.Counter()
    exact_sq_roots: set[int] = set()
    tri_roots: set[int] = set()
    l3_roots: set[int] = set()

    for r in l1_3b:
        if 4_000 <= r <= vlim and r not in t_set:
            l1_votes[r] += 2

    # 2. Relaxed near-square root recovery (e.g. scored_0007 d=4343, scored_0923 d=1)
    for v in pool:
        if v < 10_000_000:
            continue
        rt = math.isqrt(v)
        rr = rt if (v - rt * rt) <= ((rt + 1) * (rt + 1) - v) else (rt + 1)
        sq_tol = max(25_000, rr // 25)
        if rr >= 2_000 and abs(v - rr * rr) <= sq_tol:
            other_hits = 0
            for w in pool:
                if w == v or w < rr * 100:
                    continue
                q = round(w / rr)
                if q >= 2 and abs(w - q * rr) <= max(4_000, rr // 150):
                    other_hits += 1
            if other_hits >= 1 or abs(v - rr * rr) <= 128:
                exact_sq_roots.add(rr)
                l1_votes[rr] += 6 + 2 * other_hits

    # 3. Triangle root recovery on noisy b2_reps triples: R_a ~= isqrt(X_ab * X_ac // X_bc)
    large_b2 = sorted([x for x in b2_reps if x >= 10_000_000], reverse=True)[:12]
    n_lb = len(large_b2)
    if n_lb >= 3:
        for i in range(n_lb):
            for j in range(i + 1, n_lb):
                for k in range(j + 1, n_lb):
                    trip = (large_b2[i], large_b2[j], large_b2[k])
                    for a_idx in range(3):
                        x_ab = trip[a_idx]
                        x_ac = trip[(a_idx + 1) % 3]
                        x_bc = trip[(a_idx + 2) % 3]
                        num = x_ab * x_ac
                        if num < x_bc * 4_000_000:
                            continue
                        r0 = math.isqrt(num // x_bc)
                        if r0 < 2_000 or r0 > 20_000_000:
                            continue
                        for ra in (r0 - 1, r0, r0 + 1):
                            if ra < 2_000:
                                continue
                            qb = round(x_ab / ra)
                            qc = round(x_ac / ra)
                            if qb < 2_000 or qc < 2_000:
                                continue
                            tol_ab = max(2_500, ra // 150)
                            tol_ac = max(2_500, ra // 150)
                            tol_bc = max(2_500, min(qb, qc) // 150)
                            if (
                                abs(x_ab - ra * qb) <= tol_ab
                                and abs(x_ac - ra * qc) <= tol_ac
                                and abs(x_bc - qb * qc) <= tol_bc
                            ):
                                for cand_r in (ra, qb, qc):
                                    tri_roots.add(cand_r)
                                    l1_votes[cand_r] += 5
                                break

    # 4. Quotient propagation from confirmed seeds + Layer-3 quotient roots (e.g. 63178)
    for r in sorted(exact_sq_roots | tri_roots):
        for w in b2_reps:
            if w < r * 500:
                continue
            q = round(w / r)
            if 2_000 <= q <= 20_000_000 and abs(w - q * r) <= max(2_500, r // 150):
                l1_votes[q] += 4
                tri_roots.add(q)

    conf_prods: set[int] = set(b2_reps)
    top_conf = sorted(tri_roots | exact_sq_roots)[:10]
    for i in range(len(top_conf)):
        for j in range(i, len(top_conf)):
            pr = top_conf[i] * top_conf[j]
            if 10_000_000 <= pr <= vlim:
                conf_prods.add(pr)

    l3_counts: dict[int, int] = collections.Counter()
    for t in ts:
        for b2 in conf_prods:
            if b2 < 100_000 or t < b2 * 1_000:
                continue
            q = round(t / b2)
            if 2_000 <= q <= 5_000_000:
                rem = abs(t - q * b2)
                if rem <= min(2_000, max(64, b2 // 5_000)):
                    w_add = 4 if rem <= 64 else 2
                    l3_counts[q] += w_add
                    if q % 2 == 0 and q // 2 >= 2_000:
                        l3_counts[q // 2] += 2
                else:
                    di = round((t - q * b2) / q)
                    do = abs((t - q * b2) - q * di)
                    if 1 <= abs(di) <= 2_000 and do <= 256:
                        l3_counts[q] += 3
                        if q % 2 == 0 and q // 2 >= 2_000:
                            l3_counts[q // 2] += 2
    for q, sc in l3_counts.items():
        if sc >= 4:
            l3_roots.add(q)
            l1_votes[q] += sc

    # 5. Strict high-confidence L1 root selection (prevents junk roots polluting confirmed sets!)
    protected = exact_sq_roots | tri_roots
    has_strong_protected = len(protected) >= 2
    clean_l1: list[int] = []
    seen_l1: set[int] = set()
    for r, sc in sorted(l1_votes.items(), key=lambda kv: (-kv[1], kv[0])):
        if len(clean_l1) >= 6:
            break
        if r < 2_000 or r > vlim or r in t_set:
            continue
        if has_strong_protected:
            # Only admit confirmed square/triangle roots OR high-confidence L3 roots >= 10,000
            if r not in protected and not (r in l3_roots and r >= 10_000 and l3_counts[r] >= 5):
                continue
        else:
            if sc < 4:
                continue
        cur = r
        if cur not in protected:
            for sp in (2, 3, 5):
                while cur % sp == 0 and cur // sp >= 2_000:
                    cand = cur // sp
                    if cand in l1_votes and l1_votes[cand] >= sc:
                        cur = cand
                    else:
                        break
        if any(
            abs(cur - p) <= 8
            or (cur % p == 0 and cur // p <= 12)
            or (p % cur == 0 and p // cur <= 12)
            for p in clean_l1
        ):
            continue
        if cur not in seen_l1 and cur not in t_set:
            seen_l1.add(cur)
            clean_l1.append(cur)
    clean_l1.sort()

    # 6. Build clean snapped L2 backbones (prefer exact r_i * r_j over shifted noisy duplicates)
    clean_l2: list[int] = []
    clean_l2_set: set[int] = set()
    prod_cands: list[tuple[int, int]] = []
    for i in range(len(clean_l1)):
        for j in range(i, len(clean_l1)):
            pr = clean_l1[i] * clean_l1[j]
            if pr <= vlim and pr not in t_set:
                sup = _target_support(pr)
                if sup >= 2:
                    prod_cands.append((sup, pr))
    prod_cands.sort(key=lambda kv: (-kv[0], kv[1]))
    for _, pr in prod_cands[:10]:
        if pr not in clean_l2_set:
            clean_l2_set.add(pr)
            clean_l2.append(pr)

    for b in b2_reps:
        if len(clean_l2) >= 10:
            break
        if b in t_set or b in clean_l2_set:
            continue
        if any(abs(b - c) <= max(5_000, min(b, c) // 2_000) for c in clean_l2):
            continue
        if any((b % c == 0 and b // c <= 4) or (c % b == 0 and c // b <= 4) for c in clean_l2):
            continue
        if _target_support(b) >= 3:
            clean_l2_set.add(b)
            clean_l2.append(b)
    clean_l2.sort()

    # 7. Mine recurring small multipliers sf in [3, 2000] across clean_l2 quotients
    mult_votes: dict[int, int] = collections.Counter()
    for m in sf_3b:
        if 3 <= m <= 2_000 and m not in t_set:
            mult_votes[m] += 2
    q_list: list[int] = []
    for t in ts:
        for b2 in clean_l2:
            if t < b2 * 2:
                continue
            q = round(t / b2)
            if 3 <= q <= 50_000:
                di = round((t - q * b2) / q)
                do = abs((t - q * b2) - q * di)
                if abs(di) <= 2_000 and do <= max(4_000, q // 4):
                    q_list.append(q)
                    if q <= 2_000:
                        mult_votes[q] += 3
    for i in range(len(q_list)):
        for j in range(i + 1, len(q_list)):
            g = math.gcd(q_list[i], q_list[j])
            if 3 <= g <= 2_000:
                mult_votes[g] += 2
        if q_list[i] > 2_000:
            for p_fac in set(factorize_int(q_list[i], fac_cache)):
                if 7 <= p_fac <= 2_000:
                    mult_votes[p_fac] += 2

    clean_sf: list[int] = []
    for m, sc in sorted(mult_votes.items(), key=lambda kv: (-kv[1], kv[0])):
        if len(clean_sf) >= 6:
            break
        if sc >= 4 and m not in t_set and m <= vlim:
            clean_sf.append(m)
    clean_sf.sort()

    return clean_sf, clean_l1, clean_l2


# ---------------------------------------------------------------------------
# Stage 2: Unified Phase 4BC Hybrid Engine
#   Deep-DAG Relational + Inner-Offset + Beam-MITM 4A + Internal/Target/Cluster LNS
# ---------------------------------------------------------------------------

def solve_hybrid_4bc(
    puzzle: Puzzle,
    *,
    init_base_size: int = 0,
    reg_cap: int = 45,
    max_v_vp: int = 240,
    max_v_bm: int = 260,
    n_core: int = 64,
    max_s: int = 550_000,
    beam_w: int = 96,
    us_top_k: int = 5,
    use_mining: bool = True,
    do_cluster_lns: bool = True,
    seed: int = 7,
    fac_cache: dict[int, tuple[int, ...]] | None = None,
) -> list[Instruction] | None:
    """Solve any structured/mixed puzzle in one unified SSA DAG combining 4B + 4C."""
    rem = puzzle.remaining_targets
    if not rem:
        return []
    if not puzzle.starting_values or puzzle.value_limit < 16 or puzzle.registers < 12:
        return None
    if puzzle.value_limit > _INT64_SAFE_LIMIT:
        return None

    vlim = puzzle.value_limit
    if fac_cache is None:
        fac_cache = {}
    eff_reg_cap = min(reg_cap, puzzle.registers - 3)
    if eff_reg_cap < 8:
        return None

    targets = sorted(rem)
    targets_set = set(targets)
    max_t_bits = targets[-1].bit_length()

    # Adaptive table sizing by target scale (keeps 30-50b puzzles 2-3x faster!)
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

    sf, l1, l2 = mine_hierarchical_ancestors_4bc(puzzle, fac_cache=fac_cache) if use_mining else ([], [], [])

    dag = SSADag(puzzle)
    if init_base_size > 0:
        base_map = build_ssa_dictionary(
            dag,
            min(init_base_size, eff_reg_cap - 2),
            n_small=min(init_base_size, 10),
            seed=seed,
        )
    else:
        base_map = {dag.nodes[i].val: i for i in range(dag.n_starts)}
        if 1 not in base_map:
            base_map[1] = dag.add_op("/", 0, 0)
        if 2 not in base_map and 2 <= vlim:
            base_map[2] = dag.add_op("+", base_map[1], base_map[1])

    def build_vp_ctx(d: SSADag) -> tuple[Any, ...]:
        elig = get_eligible_4a(d, reg_cap=eff_reg_cap)
        elig_map = {v: u for v, u, _ in elig}
        bm = {v: elig_map[v] for v in sorted(base_map) if v in elig_map}
        max_bm = min(34, eff_reg_cap - 6)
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
            ks = min(44, max_v_vp // 4)
            items = s[:ks] + s[-(max_v_vp - ks):]
            items.sort(key=lambda x: x[0])
        V = np.array([x[0] for x in items], dtype=np.int64)
        V_nids = [x[1] for x in items]
        V_pen = np.array([x[2] for x in items], dtype=np.int32)
        vp = build_vp_tables(V, V_pen, np.int64(vlim))
        return elig, elig_map, pl, V, V_nids, V_pen, vp

    def build_bm_ctx(elig: Sequence[tuple[int, int, int]]) -> tuple[Any, ...]:
        V, V_nids, V_pen, core_idx = pick_v_and_core_interleaved(
            elig, max_v=max_v_bm, n_core=eff_n_core
        )
        _, e_cost, e_op, e_a, e_b, e_pen, s_val, s_eid, s_cost, s_pen, bloom, ht_k, ht_eid = (
            build_unified_S(V, V_pen, core_idx, np.int64(vlim), max_s=eff_max_s)
        )
        m1 = s_cost == 1
        s1_val, s1_eid = s_val[m1], s_eid[m1]
        bl01 = build_s01_bloom(V, s1_val)
        div_vi, mod_vals, mod_di = build_mod_matrix(V, np.int64(10**11))
        return (
            V, V_nids, V_pen, e_cost, e_op, e_a, e_b, e_pen,
            s_val, s_eid, s_cost, s_pen, s1_val, s1_eid,
            bloom, bl01, ht_k, ht_eid, div_vi, mod_vals, mod_di,
        )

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
        _, elig_map, pl, V, _, V_pen, vp = vp_ctx
        v_ht_k, v_ht_i, P_val, _, _, _, P_pen, p_ht_k, p_ht_i = vp
        if T in elig_map:
            return (0, 0, ("live", elig_map[T]))
        if cap <= 0 or T < 1 or T > vlim:
            return None

        best_c = cap + 1
        best_pen = 10**9
        best_p: tuple[Any, ...] | None = None

        # 1. Numba VP exact 0..7 op search
        wr = 1 if (lean_vp or depth > 0) else 3
        nr = 8 if (lean_vp or depth > 0) else 20
        res = search_vp_numba(
            np.int64(T), V, V_pen, v_ht_k, v_ht_i, P_val, P_pen, p_ht_k, p_ht_i,
            np.int64(vlim), min(cap, 8), wr, nr,
        )
        bc, bpen, btk, bta, btb, btop1, btse, bsk, bsa, bsb, bsop, bsc, bss2 = res[:13]
        if btk != -1 and bsk != -1 and bc < best_c:
            best_c = int(bc)
            best_pen = int(bpen)
            best_p = (
                "numba", int(btk), int(bta), int(btb), int(btop1), int(btse),
                int(bsk), int(bsa), int(bsb), int(bsop), int(bsc), int(bss2),
            )
        if best_c <= 1:
            return (best_c, best_pen, best_p)

        # 2. Structured relational moves: near_mult, inner-offset q*(u +- d_in) +- d_out, fac_near_mult, gcd_jump
        if depth == 0 and best_c > 2:
            t_bl = T.bit_length()
            nm_cands: list[tuple[int, int, int, str, int]] = []
            io_cands: list[tuple[int, int, int, str, int, str, int]] = []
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
                    # Exact inner-offset decomposition: T = q*(u +- d_in) +- d_out
                    q_rd = round(T / u_val)
                    if q_rd >= 3:
                        r_sgn = T - q_rd * u_val
                        if r_sgn != 0:
                            d_in = round(r_sgn / q_rd)
                            d_out = r_sgn - q_rd * d_in
                            if d_in != 0 and d_out != 0:
                                u_adj = u_val + d_in
                                if 1 <= u_adj <= vlim and q_rd * u_adj <= vlim:
                                    ad_in, ad_out = abs(d_in), abs(d_out)
                                    sc_io = (
                                        (0 if q_rd in elig_map else q_rd.bit_length())
                                        + (0 if ad_in in elig_map else ad_in.bit_length())
                                        + (0 if ad_out in elig_map else ad_out.bit_length())
                                    )
                                    if sc_io + 8 < t_bl:
                                        io_cands.append((
                                            sc_io, nu, q_rd,
                                            "+" if d_in > 0 else "-", ad_in,
                                            "+" if d_out > 0 else "-", ad_out,
                                        ))
                if u_val >= 64 and u_val != T:
                    g_ut = math.gcd(u_val, T)
                    if g_ut >= 32 and g_ut != u_val and g_ut != T:
                        d1, d2 = u_val // g_ut, T // g_ut
                        sc_g = (0 if d1 in elig_map else d1.bit_length()) + (
                            0 if d2 in elig_map else d2.bit_length()
                        )
                        if sc_g + 6 < t_bl:
                            gcd_cands.append((sc_g, nu, d1, d2))

            nm_cands.sort(key=lambda x: x[0])
            for _, nu, q_val, aop, r_val in nm_cands[:4]:
                sq = eval_struct(q_val, best_c - 3, vp_ctx, depth=1)
                if sq is None or sq[0] + 2 >= best_c:
                    continue
                sr = eval_struct(r_val, best_c - 3 - sq[0], vp_ctx, depth=1)
                if sr is not None and sq[0] + sr[0] + 2 < best_c:
                    best_c = sq[0] + sr[0] + 2
                    best_pen = 300
                    best_p = ("bin", aop, ("bin", "*", ("live", nu), sq[2]), sr[2])

            io_cands.sort(key=lambda x: x[0])
            for _, nu, q_val, in_op, d_in, out_op, d_out in io_cands[:4]:
                if best_c <= 3:
                    break
                sq = eval_struct(q_val, best_c - 4, vp_ctx, depth=1)
                if sq is None or sq[0] + 3 >= best_c:
                    continue
                si = eval_struct(d_in, best_c - 4 - sq[0], vp_ctx, depth=1)
                if si is None or sq[0] + si[0] + 3 >= best_c:
                    continue
                so = eval_struct(d_out, best_c - 4 - sq[0] - si[0], vp_ctx, depth=1)
                if so is not None and sq[0] + si[0] + so[0] + 3 < best_c:
                    best_c = sq[0] + si[0] + so[0] + 3
                    best_pen = 350
                    best_p = (
                        "bin", out_op,
                        ("bin", "*", sq[2], ("bin", in_op, ("live", nu), si[2])),
                        so[2],
                    )

            fnm_cands.sort(key=lambda x: x[0])
            for _, nu, q1, aop, r1, g_val in fnm_cands[:4]:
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
                        best_pen = 350
                        best_p = ("bin", "*", ("bin", aop, ("live", nu), sr1[2]), sg[2])
                else:
                    sq1 = eval_struct(q1, best_c - 4 - sg[0], vp_ctx, depth=1)
                    if sq1 is None or sg[0] + sq1[0] + 3 >= best_c:
                        continue
                    sr1 = eval_struct(r1, best_c - 4 - sg[0] - sq1[0], vp_ctx, depth=1)
                    if sr1 is not None and sg[0] + sq1[0] + sr1[0] + 3 < best_c:
                        best_c = sg[0] + sq1[0] + sr1[0] + 3
                        best_pen = 350
                        best_p = (
                            "bin", "*",
                            ("bin", aop, ("bin", "*", ("live", nu), sq1[2]), sr1[2]),
                            sg[2],
                        )

            gcd_cands.sort(key=lambda x: x[0])
            for _, nu, d1, d2 in gcd_cands[:2]:
                s1 = eval_struct(d1, best_c - 3, vp_ctx, depth=1)
                if s1 is None or s1[0] + 2 >= best_c:
                    continue
                s2 = eval_struct(d2, best_c - 3 - s1[0], vp_ctx, depth=1)
                if s2 is not None and s1[0] + s2[0] + 2 < best_c:
                    best_c = s1[0] + s2[0] + 2
                    best_pen = 350
                    best_p = ("bin", "*", ("bin", "/", ("live", nu), s1[2]), s2[2])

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
                elif depth == 0 and best_c > 3 and abs(T - rr * rr) <= min(2_048, max(32, rr // 50)):
                    d = abs(T - rr * rr)
                    sr = eval_struct(rr, best_c - 3, vp_ctx, depth=1)
                    if sr is not None and sr[0] + 2 < best_c:
                        sd = eval_struct(d, best_c - 3 - sr[0], vp_ctx, depth=1)
                        if sd is not None and sr[0] + sd[0] + 2 < best_c:
                            best_c = sr[0] + sd[0] + 2
                            best_pen = sr[1] + sd[1]
                            best_p = ("bin", "+" if T > rr * rr else "-", ("pow", sr[2], 2), sd[2])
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
                cur_dag, int(leaf_eid), int(term_op), int(term_arg), int(end_nid),
                r_par, r_kind, r_a, r_b, r_c, V_nids, ec, eop, ea, eb,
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
        T: int, cap: int, bm_ctx: tuple[Any, ...], *, run_us: bool = True
    ) -> tuple[int, int, str, Any] | None:
        (
            V, _, V_pen, ec, _, _, _, ep, sv, se, sc, sp, s1v, s1e,
            bl, bl01, hk, hi, dv, mv, md,
        ) = bm_ctx
        best: tuple[int, int, str, Any] | None = None
        res_b = backward_beam_mitm_4a(
            np.int64(T), V, V_pen, dv, mv, md, ec, ep, sv, se, sc, sp, s1v, s1e,
            bl, hk, hi, np.int64(vlim), min(cap, 12), eff_beam_w, True, True, True,
        )
        if int(res_b[2]) != -1 and int(res_b[0]) <= cap:
            best = (int(res_b[0]), int(res_b[1]), "bm4a", res_b)
            cap = int(res_b[0])
        if run_us and cap >= 3 and len(V) >= 24:
            ru = search_unified_S_fast(
                np.int64(T), ec, ep, sv, se, sc, sp, bl, bl01, hk, hi,
                np.int64(vlim), min(cap, 8), 1,
            )
            if int(ru[2]) != -1 and (best is None or (int(ru[0]), int(ru[1])) < (best[0], best[1])):
                best = (int(ru[0]), int(ru[1]), "us4a", ru)
        return best

    # 2. Synthesize clean mined ancestors bottom-up (sf -> l1 -> cheap l2!)
    rem_sf = [x for x in sf if x not in dag.val_to_node and 1 <= x <= vlim]
    while rem_sf:
        vp_ctx = build_vp_ctx(dag)
        best_a = None
        for x in rem_sf:
            ev = eval_struct(x, best_a[0] if best_a else 8, vp_ctx, depth=0)
            if ev is not None and (best_a is None or (ev[0], ev[1]) < (best_a[0], best_a[1])):
                best_a = (ev[0], ev[1], x, ev[2])
        if best_a is None or best_a[0] > 6:
            break
        emit_struct_plan(dag, best_a[3], vp_ctx[4], vp_ctx[6][3], vp_ctx[6][4], vp_ctx[6][5])
        rem_sf = [x for x in rem_sf if x not in dag.val_to_node]

    rem_l1 = [x for x in l1 if x not in dag.val_to_node and 1 <= x <= vlim]
    while rem_l1:
        vp_ctx = build_vp_ctx(dag)
        bm_ctx = build_bm_ctx(vp_ctx[0])
        best_r = None
        for x in rem_l1:
            cap = best_r[0] if best_r else 14
            ev_s = eval_struct(x, cap, vp_ctx, depth=0)
            if ev_s is not None and (best_r is None or (ev_s[0], ev_s[1]) < (best_r[0], best_r[1])):
                best_r = (ev_s[0], ev_s[1], x, "struct", ev_s[2])
                cap = ev_s[0]
            if cap >= 3:
                ev_b = eval_bm4a_single(x, cap, bm_ctx, run_us=True)
                if ev_b is not None and (best_r is None or (ev_b[0], ev_b[1]) < (best_r[0], best_r[1])):
                    best_r = (ev_b[0], ev_b[1], x, ev_b[2], ev_b[3])
        if best_r is None:
            break
        if best_r[3] == "struct":
            emit_struct_plan(dag, best_r[4], vp_ctx[4], vp_ctx[6][3], vp_ctx[6][4], vp_ctx[6][5])
        else:
            emit_bm_us(dag, best_r[3], best_r[4], bm_ctx)
        rem_l1 = [x for x in rem_l1 if x not in dag.val_to_node]

    for b2 in l2:
        if b2 in dag.val_to_node or b2 < 1 or b2 > vlim:
            continue
        vp_ctx = build_vp_ctx(dag)
        ev = eval_struct(b2, 5, vp_ctx, depth=0)
        if ev is not None and ev[0] <= 4:
            emit_struct_plan(dag, ev[2], vp_ctx[4], vp_ctx[6][3], vp_ctx[6][4], vp_ctx[6][5])

    # 3. Unified Cheapest-Next Target Synthesis (Structured -> Seamless Beam-MITM 4A!)
    pending = [t for t in targets if t not in dag.val_to_node]
    rnd = 0
    in_random_tail = False
    while pending:
        rnd += 1
        if rnd > 1 and rnd % 7 == 0:
            dag = reorder_dag_low_pressure(dag)
        vp_ctx = build_vp_ctx(dag)

        # Pass 1: Structured relational + VP search (switches to lean_vp once inside random tail!)
        best_ch: tuple[int, int, int, str, Any] | None = None
        for t in pending:
            cap = best_ch[0] if best_ch is not None else 18
            ev = eval_struct(t, cap, vp_ctx, depth=0, lean_vp=in_random_tail)
            if ev is not None and (best_ch is None or (ev[0], ev[1]) < (best_ch[0], best_ch[1])):
                best_ch = (ev[0], ev[1], t, "struct", ev[2])

        # Pass 2: Seamless Phase 4A Beam-MITM whenever no cheap <= 3 op structural edge exists!
        bm_ctx = None
        if best_ch is None or best_ch[0] >= 4:
            in_random_tail = (best_ch is None or best_ch[0] >= 6)
            bm_ctx = build_bm_ctx(vp_ctx[0])
            ranked_us: list[tuple[int, int, int]] = []
            for t in pending:
                cap = best_ch[0] if best_ch is not None else 15
                if cap <= 2:
                    break
                ev_b = eval_bm4a_single(t, cap, bm_ctx, run_us=False)
                if ev_b is not None:
                    ranked_us.append((ev_b[0], ev_b[1], t))
                    if best_ch is None or (ev_b[0], ev_b[1]) < (best_ch[0], best_ch[1]):
                        best_ch = (ev_b[0], ev_b[1], t, ev_b[2], ev_b[3])
                else:
                    ranked_us.append((20, t.bit_length(), t))
            # Run fast bl01-filtered Unified-S on top-K only (saves ~25% runtime!)
            if len(bm_ctx[0]) >= 24:
                us_k = len(pending) if max_t_bits <= 46 else us_top_k
                ranked_us.sort()
                (
                    _, _, _, ec, _, _, _, ep, sv, se, sc, sp, _, _,
                    bl, bl01, hk, hi, _, _, _,
                ) = bm_ctx
                for _, _, t in ranked_us[:us_k]:
                    cap = best_ch[0] if best_ch is not None else 9
                    if cap < 3:
                        break
                    ru = search_unified_S_fast(
                        np.int64(t), ec, ep, sv, se, sc, sp, bl, bl01, hk, hi,
                        np.int64(vlim), min(cap, 8), 1,
                    )
                    if int(ru[2]) != -1 and (
                        best_ch is None or (int(ru[0]), int(ru[1])) < (best_ch[0], best_ch[1])
                    ):
                        best_ch = (int(ru[0]), int(ru[1]), t, "us4a", ru)
        else:
            in_random_tail = False

        if best_ch is None:
            t0 = pending[0]
            bm_res = vp_ctx[2].plan_value(t0, cap=36, allow_3op_leaf=True)
            if bm_res is None:
                return None
            nid = emit_synth_plan_to_ssa(dag, bm_res[1])
            if dag.nodes[nid].val != t0:
                return None
        else:
            _, _, t_star, mode, pay = best_ch
            if mode == "struct":
                nid = emit_struct_plan(dag, pay, vp_ctx[4], vp_ctx[6][3], vp_ctx[6][4], vp_ctx[6][5])
            else:
                assert bm_ctx is not None
                nid = emit_bm_us(dag, mode, pay, bm_ctx)
            if dag.nodes[nid].val != t_star:
                return None

        pending = [t for t in pending if t not in dag.val_to_node]

    dag = reorder_dag_low_pressure(dag.prune_to_targets())

    def _resynth_hybrid(d_safe: SSADag, val: int, budget: int) -> int | None:
        if budget <= 0:
            return None
        vp_ctx = build_vp_ctx(d_safe)
        best: tuple[int, int, str, Any, Any] | None = None
        ev_s = eval_struct(val, budget, vp_ctx, depth=0)
        if ev_s is not None and ev_s[0] <= budget:
            best = (ev_s[0], ev_s[1], "struct", ev_s[2], None)
        if best is None or best[0] >= 3:
            bcap = min(budget, (best[0] if best else budget), 11)
            if bcap >= 2:
                bm_ctx = build_bm_ctx(vp_ctx[0])
                ev_b = eval_bm4a_single(val, bcap, bm_ctx, run_us=True)
                if ev_b is not None and ev_b[0] <= budget:
                    if best is None or (ev_b[0], ev_b[1]) < (best[0], best[1]):
                        best = (ev_b[0], ev_b[1], ev_b[2], ev_b[3], bm_ctx)
        if best is None:
            return None
        if best[2] == "struct":
            return emit_struct_plan(d_safe, best[3], vp_ctx[4], vp_ctx[6][3], vp_ctx[6][4], vp_ctx[6][5])
        return emit_bm_us(d_safe, best[2], best[3], best[4])

    # 4a. Internal Non-Target Node Rip-Up
    dag = ripup_internal_nodes(dag, targets_set, _resynth_hybrid, max_passes=2, min_cone=4, max_attempts=8)
    dag = reorder_dag_low_pressure(dag)

    # 4b. Single-Target Rip-Up
    for _ in range(2):
        improved = False
        cur_ops = dag.op_count()
        t_excl = [(cur_ops - reachable_op_count(dag, targets_set - {tv}), tv) for tv in targets_set]
        t_excl = [(e, tv) for e, tv in t_excl if e >= 3]
        t_excl.sort(reverse=True)
        for _, tv in t_excl[:12]:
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
        if not improved:
            break

    # 4c. Cluster LNS (rips out coupled 2..4-target cones sharing an early internal node!)
    if do_cluster_lns and len(targets_set) >= 3:
        N = len(dag.nodes)
        children: dict[int, list[int]] = collections.defaultdict(list)
        for nid in range(dag.n_starts, N):
            nd = dag.nodes[nid]
            children[nd.src1].append(nid)
            if nd.src2 != nd.src1:
                children[nd.src2].append(nid)
        clusters: list[tuple[int, set[int]]] = []
        seen_cl: set[frozenset[int]] = set()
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
            if 2 <= len(dep_tgts) <= 4:
                fk = frozenset(dep_tgts)
                if fk not in seen_cl:
                    seen_cl.add(fk)
                    excl = dag.op_count() - reachable_op_count(dag, targets_set - dep_tgts)
                    if excl >= 6:
                        clusters.append((excl, dep_tgts))
        clusters.sort(key=lambda x: -x[0])
        for _, cl_tgts in clusters[:6]:
            cur_ops = dag.op_count()
            dag_wo = reorder_dag_low_pressure(prune_dag_excluding(dag, targets_set - cl_tgts))
            cl_budget = cur_ops - dag_wo.op_count()
            if cl_budget <= 5:
                continue
            rem_cl = [t for t in sorted(cl_tgts) if t not in dag_wo.val_to_node]
            base_ops = dag_wo.op_count()
            ok_cl = True
            while rem_cl:
                used = dag_wo.op_count() - base_ops
                left_b = cl_budget - used - 1
                if left_b <= 0:
                    ok_cl = False
                    break
                vp_ctx = build_vp_ctx(dag_wo)
                bm_ctx = None
                best_ct = None
                for tv in rem_cl:
                    ev_s = eval_struct(
                        tv, min(left_b, best_ct[0] if best_ct else left_b), vp_ctx, depth=0
                    )
                    if ev_s is not None and (best_ct is None or (ev_s[0], ev_s[1]) < (best_ct[0], best_ct[1])):
                        best_ct = (ev_s[0], ev_s[1], tv, "struct", ev_s[2])
                if best_ct is None or best_ct[0] >= 3:
                    bm_ctx = build_bm_ctx(vp_ctx[0])
                    for tv in rem_cl:
                        bcap = min(left_b, best_ct[0] if best_ct else left_b, 11)
                        if bcap <= 1:
                            break
                        ev_b = eval_bm4a_single(tv, bcap, bm_ctx, run_us=True)
                        if ev_b is not None and (best_ct is None or (ev_b[0], ev_b[1]) < (best_ct[0], best_ct[1])):
                            best_ct = (ev_b[0], ev_b[1], tv, ev_b[2], ev_b[3])
                if best_ct is None:
                    ok_cl = False
                    break
                if best_ct[3] == "struct":
                    emit_struct_plan(dag_wo, best_ct[4], vp_ctx[4], vp_ctx[6][3], vp_ctx[6][4], vp_ctx[6][5])
                else:
                    assert bm_ctx is not None
                    emit_bm_us(dag_wo, best_ct[3], best_ct[4], bm_ctx)
                rem_cl = [t for t in rem_cl if t not in dag_wo.val_to_node]
            if ok_cl and all(x in dag_wo.val_to_node for x in targets_set):
                cand = dag_wo.prune_to_targets()
                if cand.op_count() < cur_ops:
                    dag = reorder_dag_low_pressure(cand)

    return compile_best_ssa(puzzle, dag)


# ---------------------------------------------------------------------------
# Phase 4BC Adaptive Portfolio & 12-Core Sweep CLI
# ---------------------------------------------------------------------------

def solve_puzzle_phase_4bc(
    puzzle: Puzzle,
    *,
    fast_mode: bool = False,
) -> tuple[list[Instruction] | None, str]:
    """Adaptive portfolio of Phase 4BC hybrid configs for mixed / shared / multiplicative puzzles."""
    rem = puzzle.remaining_targets
    if not rem:
        return [], "phase_4bc:empty"
    if puzzle.value_limit <= 64 or puzzle.registers < 12 or puzzle.value_limit > _INT64_SAFE_LIMIT:
        return None, ""
    ts = sorted(rem)
    max_bits = ts[-1].bit_length()
    if max_bits <= 10:
        return None, ""

    fac_cache: dict[int, tuple[int, ...]] = {}
    best_prog: list[Instruction] | None = None
    best_name = ""

    def _try(prog: list[Instruction] | None, name: str) -> None:
        nonlocal best_prog, best_name
        if prog is not None and verify_program(puzzle, prog).valid:
            if best_prog is None or len(prog) < len(best_prog):
                best_prog = prog
                best_name = name

    # Config 1: Clean lean-0 hierarchical mining + full Beam-MITM + Cluster LNS
    _try(
        solve_hybrid_4bc(
            puzzle,
            init_base_size=0,
            reg_cap=45,
            max_v_vp=240,
            max_v_bm=260,
            n_core=64,
            max_s=550_000,
            beam_w=96,
            use_mining=True,
            do_cluster_lns=not fast_mode,
            seed=7,
            fac_cache=fac_cache,
        ),
        "hybrid_4bc:lean0_hier",
    )

    if not fast_mode:
        # Run complementary Config 2 on fast puzzles (<= 46b) OR extreme 60b mixed (>= 215 ops)
        # where Config 2 adds diversity at minimal 12-core wall-clock cost.
        high_cnt = sum(1 for t in ts if t.bit_length() >= max_bits - 3)
        low_cnt = sum(1 for t in ts if t.bit_length() <= max_bits - 6)
        is_mixed_like = (max_bits >= 38) and (high_cnt >= 6) and (low_cnt >= 4)

        if is_mixed_like and (best_prog is None or len(best_prog) >= 215):
            _try(
                solve_hybrid_4bc(
                    puzzle,
                    init_base_size=8,
                    reg_cap=44,
                    max_v_vp=220,
                    max_v_bm=240,
                    n_core=56,
                    max_s=400_000,
                    beam_w=72,
                    use_mining=False,
                    do_cluster_lns=False,
                    seed=19,
                    fac_cache=fac_cache,
                ),
                "hybrid_4bc:mix_b8_nomine",
            )
        elif max_bits <= 46:
            _try(
                solve_hybrid_4bc(
                    puzzle,
                    init_base_size=6,
                    reg_cap=44,
                    max_v_vp=220,
                    max_v_bm=220,
                    n_core=48,
                    max_s=300_000,
                    beam_w=64,
                    use_mining=True,
                    do_cluster_lns=True,
                    seed=19,
                    fac_cache=fac_cache,
                ),
                "hybrid_4bc:lean6_hier",
            )

    return best_prog, best_name


def _worker_phase_4bc(
    args: tuple[Puzzle, bool],
) -> tuple[str, list[Instruction] | None, str, float]:
    puzzle, fast_mode = args
    t0 = time.perf_counter()
    prog, strategy = solve_puzzle_phase_4bc(puzzle, fast_mode=fast_mode)
    return puzzle.id, prog, strategy, time.perf_counter() - t0


def run_phase_4bc_sweep(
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

    print("[phase_4bc] Warming up Numba JIT cache...", flush=True)
    warmup_numba_4a()

    if only_family:
        target_puzzles = [
            p for p in puzzles if extract_features(p).inferred_family == only_family
        ]
    else:
        # Default: ALL 742 non-independent, non-tiny puzzles (mixed + shared + multiplicative)
        target_puzzles = [
            p for p in puzzles
            if extract_features(p).inferred_family not in ("independent", "tiny")
            and p.remaining_targets
            and max(t.bit_length() for t in p.remaining_targets) > 10
        ]

    # Sort hardest / highest-bit first for optimal 12-core load balancing
    target_puzzles.sort(key=lambda p: -max(t.bit_length() for t in p.remaining_targets))
    puz_by_id = {p.id: p for p in target_puzzles}

    t0 = time.perf_counter()
    improved = 0
    saved_total = 0
    solved = 0

    print(
        f"[phase_4bc] Starting sweep on {len(target_puzzles)} puzzles "
        f"using {workers} workers (fast_mode={fast_mode})...",
        flush=True,
    )

    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_worker_phase_4bc, (p, fast_mode)) for p in target_puzzles]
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
                    f"[phase_4bc] {idx:4d}/{len(target_puzzles)} | improved={improved:3d} "
                    f"saved=-{saved_total:5d} | elapsed={elapsed:6.1f}s eta={eta:6.1f}s",
                    flush=True,
                )

    summary = store.summary(puzzles)
    total_steps = int(summary["total_steps"])
    print(
        f"[phase_4bc] DONE in {time.perf_counter()-t0:.1f}s | solved={solved}/{len(target_puzzles)} "
        f"| improved={improved} | saved=-{saved_total} | NEW TOTAL={total_steps:,}",
        flush=True,
    )

    if export_csv is not None:
        ver = store.export_submission(puzzles, export_csv)
        print(
            f"[phase_4bc] Exported & verified {export_csv}: valid={ver.valid}, "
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
    ap = argparse.ArgumentParser(description="Santa 2026 Phase 4BC Unified Hybrid DAG + Beam-MITM Sweep")
    ap.add_argument("--puzzles", type=Path, default=Path(r"D:\Antigravity\11_Santa_2026\data\puzzles.csv"))
    ap.add_argument("--store", type=Path, default=Path(r"D:\Antigravity\11_Santa_2026\best_solutions\scored"))
    ap.add_argument("--export", type=Path, default=Path(r"D:\Antigravity\11_Santa_2026\submissions\phase_4bc.csv"))
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--family", type=str, default=None)
    args = ap.parse_args()
    run_phase_4bc_sweep(
        args.puzzles,
        args.store,
        workers=args.workers,
        fast_mode=args.fast,
        export_csv=args.export,
        only_family=args.family,
    )


if __name__ == "__main__":
    main()
