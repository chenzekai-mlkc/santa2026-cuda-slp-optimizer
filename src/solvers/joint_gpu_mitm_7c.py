"""Phase 7C — Multi-Target Lookahead, Q1-Beam & Large-Block Q1 Destroy-Rebuild GPU Solver.

Attacks the two largest remaining bottlenecks on `independent` (48,326 ops) and `mixed_dag`
random halves (~24,000 ops):
1. `+4,476` ops Q1 cold-start excess (`7.65 / 9.54 / 11.15 ops/t` in Q1 vs `4.80 / 6.19 / 7.89`
   in Q4) where greedy 1-target construction locks in ~90 haphazard Q1 nodes.
2. `51.5%` single-use (`fanout == 1`) non-target ops inside isolated per-target trees.

Components:
- `reorder_dag_min_peak`: multi-trial priority-randomized topological list scheduler minimizing
  `(peak_live, total_live_span)` to unlock more revivable leaves in `V` without spilling.
- `score_intermediates_multi_target_gpu`: vectorized CUDA synergy scorer ranking candidate
  target trees by how much their new intermediate values help ALL remaining pending targets.
- `solve_q1_beam_gpu_7c`: multi-basis Q1 beam search (`W=4` diverse initial bases + multi-target
  lookahead across Q1) followed by GPU Super-Oracle completion.
- `large_block_q1_rebuild_gpu_7c`: breaks the Q1-frozen-in-concrete barrier on existing champions
  via (A) High-Fanout Shared-Core Warm Rebuild and (B) Late-Target Prefix Swap (keeps late Q3/Q4
  targets' ancestor DAG for instant warm `|V| ~ 120`, destroys bloated Q1, and rebuilds Q1 warm!).
"""

from __future__ import annotations

import argparse
import copy
import math
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np

try:
    import torch

    _HAS_TORCH = True
except Exception:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    _HAS_TORCH = False

from src.eda import extract_features
from src.models import Instruction, Puzzle, load_puzzles
from src.solvers.beam_mitm_4a import (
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
from src.solvers.dag_2b import build_ssa_dictionary, emit_synth_plan_to_ssa
from src.solvers.gpu_b3_mitm_6a import (
    ExhaustiveGpuMitmOracle6A,
    batch_cone_lns_gpu_6b,
    collect_4a_choice_leaves,
    dag_liveness,
    exact_new_peak,
    get_eligible_lane_aware,
    solve_phase6_gpu_mitm,
)
from src.solvers.gpu_s3_lns_5b import cuda_available, gpu_s3_polish_program, prog_to_dag
from src.solvers.multibase_2a import MultiBaseBeamPlanner
from src.solvers.numba_gated_3b import (
    _INT64_SAFE_LIMIT,
    build_unified_S,
    compile_best_ssa,
    prune_dag_excluding,
    reachable_op_count,
)
from src.solvers.ssa_dag import SSADag
from src.store import SolutionStore
from src.verifier import verify_program


# ---------------------------------------------------------------------------
# Multi-Trial Minimum-Peak-Pressure Topological Rescheduler
# ---------------------------------------------------------------------------

def reorder_dag_min_peak(dag: SSADag, *, trials: int = 12, seed: int = 7) -> SSADag:
    """Return a topologically valid reordered `SSADag` minimizing `(peak_live, total_span)`."""
    base = reorder_dag_low_pressure(dag)
    n = len(base.nodes)
    if n <= base.n_starts + 3:
        return base

    def _score_dag(d: SSADag) -> tuple[int, int]:
        lu, pres, _ = dag_liveness(d)
        pk = max(pres) if pres else 0
        span = sum(max(0, lu[i] - i) for i in range(len(d.nodes)))
        return pk, span

    best_dag = base
    best_sc = _score_dag(base)

    # Precompute dependencies and fanout on `base`
    n_starts = base.n_starts
    children: list[list[int]] = [[] for _ in range(n)]
    rem_uses_init = [0] * n
    in_deg_init = [0] * n
    for i in range(n_starts, n):
        nd = base.nodes[i]
        s1, s2 = nd.src1, nd.src2
        children[s1].append(i)
        rem_uses_init[s1] += 1
        in_deg_init[i] += 1
        if s2 != s1:
            children[s2].append(i)
            rem_uses_init[s2] += 1
            in_deg_init[i] += 1

    # Bottom-up Sethi-Ullman / Strahler register number heuristic
    su_num = [1] * n
    for i in range(n_starts, n):
        nd = base.nodes[i]
        a, b = su_num[nd.src1], su_num[nd.src2]
        su_num[i] = (a + 1) if a == b else max(a, b)

    rng = np.random.default_rng(seed)
    weight_profiles = [
        (4.0, 1.5, 0.5, 0.0),
        (5.0, 0.5, 1.2, 0.0),
        (3.0, 2.5, 0.2, 0.0),
        (6.0, 1.0, 0.0, 0.2),
    ]

    for tr in range(max(0, trials - 1)):
        w_free, w_su, w_fan, jitter = weight_profiles[tr % len(weight_profiles)]
        if tr >= len(weight_profiles):
            jitter = 0.65
        rem_u = list(rem_uses_init)
        # Starts are already emitted in positions 0..n_starts-1; count non-start deps only
        in_deg = [0] * n
        for i in range(n_starts, n):
            nd = base.nodes[i]
            if nd.src1 >= n_starts:
                in_deg[i] += 1
            if nd.src2 >= n_starts and nd.src2 != nd.src1:
                in_deg[i] += 1
        ready = [i for i in range(n_starts, n) if in_deg[i] == 0]

        order: list[int] = []
        while ready:
            best_idx = 0
            best_key = -1e18
            for r_pos, u in enumerate(ready):
                nd = base.nodes[u]
                frees = 0
                if rem_u[nd.src1] == 1:
                    frees += 1
                if nd.src2 != nd.src1 and rem_u[nd.src2] == 1:
                    frees += 1
                # Bonus for nodes whose only consumers are already ready or few
                fan_pen = -float(len(children[u]))
                score = w_free * frees + w_su * su_num[u] + w_fan * fan_pen
                if jitter > 0.0:
                    score += float(rng.uniform(-jitter, jitter))
                if score > best_key:
                    best_key = score
                    best_idx = r_pos
            chosen = ready.pop(best_idx)
            order.append(chosen)
            nd_c = base.nodes[chosen]
            rem_u[nd_c.src1] -= 1
            if nd_c.src2 != nd_c.src1:
                rem_u[nd_c.src2] -= 1
            for ch in children[chosen]:
                in_deg[ch] -= 1
                if in_deg[ch] == 0:
                    ready.append(ch)

        if len(order) != n - n_starts:
            continue
        cand = SSADag(base.puzzle)
        old_to_new: dict[int, int] = {i: i for i in range(n_starts)}
        for old_i in order:
            nd_i = base.nodes[old_i]
            old_to_new[old_i] = cand.add_op(nd_i.op, old_to_new[nd_i.src1], old_to_new[nd_i.src2])  # type: ignore[arg-type]
        sc = _score_dag(cand)
        if sc < best_sc:
            best_sc = sc
            best_dag = cand
    return best_dag


# ---------------------------------------------------------------------------
# Vectorized GPU Multi-Target Intermediate Synergy Scorer
# ---------------------------------------------------------------------------

def extract_tree_intermediates(
    tree: Any,
    v_vals: Sequence[int],
    existing_vals: set[int],
    vlim: int,
) -> list[int]:
    """Return newly created non-leaf intermediate values produced by an oracle tree."""
    new_vals: list[int] = []
    seen: set[int] = set()

    def _walk(node: Any) -> int:
        if node[0] == "v":
            return v_vals[node[1]]
        _, op, lt, rt = node
        lv = _walk(lt)
        rv = _walk(rt)
        if lv < 1 or rv < 1:
            return -1
        if op == "+":
            val = lv + rv
        elif op == "-":
            val = lv - rv
        elif op == "*":
            val = lv * rv
        else:
            if rv == 0 or lv % rv != 0:
                return -1
            val = lv // rv
        if val < 1 or val > vlim:
            return -1
        if val not in existing_vals and val not in seen:
            seen.add(val)
            new_vals.append(val)
        return val

    _walk(tree)
    return new_vals


def score_intermediates_multi_target_gpu(
    new_intermediates: Sequence[int],
    pending_targets: Sequence[int],
    *,
    ora: ExhaustiveGpuMitmOracle6A | None = None,
    existing_bit_hist: Sequence[int] | None = None,
    target_bits: int = 50,
) -> float:
    """Compute a fast multi-target synergy score for newly created intermediate values `U`.

    Higher is better: rewards intermediates that directly hit pending targets, divide or
    closely divide multiple pending targets (with quotients in `tS0/tS1/tS2`), or fill
    underserved mid-bit (`16..38b`) anchor scales.
    """
    if not new_intermediates or not pending_targets:
        return 0.0
    p_set = set(pending_targets)
    bonus = 0.0
    non_t: list[int] = []
    for u in new_intermediates:
        if u in p_set:
            bonus += 100.0
        else:
            non_t.append(u)
    if not non_t:
        return bonus

    # Scale-coverage bonus for underserved mid-bit scales (critical on 45..60b puzzles!)
    lo_b = max(12, target_bits // 3)
    hi_b = max(lo_b + 4, (2 * target_bits) // 3)
    seen_buckets: set[int] = set()
    for u in non_t:
        bl = u.bit_length()
        if lo_b <= bl <= hi_b:
            bk = bl // 3
            if bk not in seen_buckets:
                seen_buckets.add(bk)
                crowding = existing_bit_hist[bl] if (existing_bit_hist is not None and bl < len(existing_bit_hist)) else 0
                bonus += 1.6 / (1.0 + 0.25 * crowding)

    if not cuda_available():
        # Lightweight CPU fallback
        for u in non_t:
            if u < 16:
                continue
            for t in pending_targets:
                if t > u:
                    rem = t % u
                    d = min(rem, u - rem)
                    if d == 0:
                        bonus += 6.0
                    elif d <= 2048:
                        bonus += 2.5
        return bonus

    dev = ora.device if ora is not None else torch.device("cuda")
    u_filt = [u for u in non_t if u >= 16]
    if not u_filt:
        return bonus

    U_t = torch.tensor(u_filt, dtype=torch.int64, device=dev).unsqueeze(0)  # (1, M)
    P_t = torch.tensor(list(pending_targets), dtype=torch.int64, device=dev).unsqueeze(1)  # (K, 1)
    valid = P_t > U_t
    if not bool(valid.any().item()):
        return bonus

    q = P_t // U_t
    rem = P_t - q * U_t
    d_min = torch.minimum(rem, U_t - rem)

    # Exact divisibility hits
    exact_hits = int((valid & (rem == 0)).sum().item())
    bonus += 6.5 * exact_hits

    # Tight remainder hits (d_min <= 4096)
    close_m = valid & (rem > 0) & (d_min <= 4096)
    close_hits = int(close_m.sum().item())
    bonus += 2.0 * close_hits

    # If GPU oracle is live, check whether quotients `q` on tight remainders ALREADY hit tS0/tS1/tS2!
    if ora is not None and close_hits > 0:
        q_c = q[close_m]
        if int(q_c.numel()) > 0:
            h0 = int(ora._probe(q_c, ora.tS0, ora.m0).sum().item())
            h1 = int(ora._probe(q_c, ora.tS1, ora.m1).sum().item())
            h2 = int(ora._probe(q_c, ora.tS2, ora.m2).sum().item())
            bonus += 10.0 * h0 + 6.0 * h1 + 3.0 * h2

    return bonus


# ---------------------------------------------------------------------------
# Track 7C Strategy 1: Multi-Basis Q1 Beam + Multi-Target Lookahead
# ---------------------------------------------------------------------------

def _build_target_tailored_basis(
    puzzle: Puzzle,
    base_size: int,
    seed: int,
    *,
    add_midscale: bool = False,
) -> SSADag:
    """Build an initial `SSADag` dictionary, optionally adding 1–2 mid-scale anchors matching target bits."""
    dag = SSADag(puzzle)
    hw_regs = puzzle.registers
    build_ssa_dictionary(
        dag,
        min(base_size, hw_regs - 6),
        n_small=min(base_size, 10),
        seed=seed,
    )
    if add_midscale and puzzle.remaining_targets:
        vlim = puzzle.value_limit
        med_t = sorted(puzzle.remaining_targets)[len(puzzle.remaining_targets) // 2]
        goal_bits = max(14, med_t.bit_length() // 2)
        # Grow 1-2 clean squares from the largest small/medium dictionary value to hit `goal_bits`
        cur_nid = max(range(len(dag.nodes)), key=lambda i: dag.nodes[i].val)
        while dag.nodes[cur_nid].val.bit_length() < goal_bits:
            v = dag.nodes[cur_nid].val
            if v < 2 or v * v > vlim:
                break
            cur_nid = dag.add_op("*", cur_nid, cur_nid)
    return dag


def _expand_beam_state_one_step(
    dag: SSADag,
    pending: list[int],
    vlim: int,
    hw_regs: int,
    mb: int,
    top_k_branches: int = 2,
) -> list[tuple[float, int, SSADag]]:
    """Expand a Q1 beam state into up to `top_k_branches` distinct successor DAGs (one target added each)."""
    rcap = min(hw_regs - 3, 45)
    elig = get_eligible_4a(dag, reg_cap=rcap)
    V, V_nids, V_pen, core_idx = pick_v_and_core_interleaved(elig, max_v=240, n_core=64)
    _, ec, eop, ea, eb, ep, sv, se, sc, sp, bl, hk, hi = build_unified_S(
        V, V_pen, core_idx, np.int64(vlim), max_s=360_000
    )
    m1 = sc == 1
    s1v, s1e = sv[m1], se[m1]
    bl01 = build_s01_bloom(V, s1v)
    dv, mv, md = build_mod_matrix(V, np.int64(10**11))

    # Evaluate every pending target via 4A beam + unified-S and collect per-target bests
    per_t_best: list[tuple[int, int, int, str, Any]] = []
    est_costs: dict[int, int] = {}
    for t in pending:
        rb = backward_beam_mitm_4a(
            np.int64(t), V, V_pen, dv, mv, md, ec, ep, sv, se, sc, sp, s1v, s1e, bl, hk, hi,
            np.int64(vlim), 12, 80, True, True, True,
        )
        bc, bp = int(rb[0]), int(rb[1])
        best_t: tuple[int, int, int, str, Any] | None = None
        if int(rb[2]) != -1:
            best_t = (bc, bp, t, "4a_bm", rb)
        if len(V) >= 24:
            ru = search_unified_S_fast(
                np.int64(t), ec, ep, sv, se, sc, sp, bl, bl01, hk, hi, np.int64(vlim), min(bc if best_t else 8, 8), 1
            )
            if int(ru[2]) != -1:
                bc_u, bp_u = int(ru[0]), int(ru[1])
                if best_t is None or (bc_u, bp_u) < (best_t[0], best_t[1]):
                    best_t = (bc_u, bp_u, t, "4a_us", ru)
        if best_t is not None:
            per_t_best.append(best_t)
            est_costs[t] = best_t[0]
        else:
            est_costs[t] = 14

    if not per_t_best:
        return []

    per_t_best.sort(key=lambda x: (x[0], x[1]))
    min_c = per_t_best[0][0]
    # Pick top candidate targets within min_c + 1 and score their emitted intermediates!
    pool = [row for row in per_t_best if row[0] <= min_c + 1][:6]
    existing_vals = set(dag.val_to_node.keys())
    bit_hist = [0] * 66
    for v in existing_vals:
        bl_v = v.bit_length()
        if bl_v < 66:
            bit_hist[bl_v] += 1

    scored_branches: list[tuple[float, int, SSADag]] = []
    for bc, bp, t_val, mode, pay in pool:
        cand_dag = copy.deepcopy(dag)
        if mode == "4a_bm":
            _, _, leaf_eid, term_op, term_arg, end_nid, r_par, r_kind, r_a, r_b, r_c, _, _ = pay
            emit_beam_plan_4a(
                cand_dag, int(leaf_eid), int(term_op), int(term_arg), int(end_nid),
                r_par, r_kind, r_a, r_b, r_c, V_nids, ec, eop, ea, eb,
            )
        else:
            _, _, e1, e2, op12, e3, s3 = pay
            if e2 == -1:
                emit_eid_4a(cand_dag, int(e1), V_nids, ec, eop, ea, eb)
            else:
                n1 = emit_eid_4a(cand_dag, int(e1), V_nids, ec, eop, ea, eb)
                n2 = emit_eid_4a(cand_dag, int(e2), V_nids, ec, eop, ea, eb)
                nw = cand_dag.add_op("+" if op12 == 0 else ("-" if op12 == 1 else "*"), n1, n2)
                if e3 != -1:
                    n3 = emit_eid_4a(cand_dag, int(e3), V_nids, ec, eop, ea, eb)
                    cand_dag.add_op("+" if s3 == 1 else "-", nw, n3)

        new_vals = [v for v in cand_dag.val_to_node if v not in existing_vals]
        rem_after = [x for x in pending if x not in cand_dag.val_to_node]
        syn = score_intermediates_multi_target_gpu(
            new_vals, rem_after, ora=None, existing_bit_hist=bit_hist, target_bits=mb
        )
        rem_est = sum(est_costs.get(x, 8) for x in rem_after)
        # Lower score is better: ops_so_far + rem_est - small synergy tie-breaker
        total_score = float(cand_dag.op_count() + rem_est) - min(3.5, 0.22 * syn) + 0.0005 * bp
        scored_branches.append((total_score, t_val, cand_dag))

    scored_branches.sort(key=lambda row: row[0])
    return scored_branches[:top_k_branches]


def solve_q1_beam_gpu_7c(
    puzzle: Puzzle,
    *,
    beam_width: int = 4,
    q1_targets: int = 7,
    finish_top_k: int = 2,
    log_m_s3: int = 29,
    run_trunk_polish: bool = True,
) -> list[Instruction] | None:
    """Multi-basis Q1 beam search with multi-target lookahead followed by GPU Super-Oracle completion."""
    remaining = puzzle.remaining_targets
    if not remaining:
        return []
    if not cuda_available() or puzzle.value_limit <= 64 or puzzle.registers < 12:
        return None
    if puzzle.value_limit > _INT64_SAFE_LIMIT:
        return None

    vlim = puzzle.value_limit
    mb = max(t.bit_length() for t in remaining)
    hw_regs = puzzle.registers
    all_t = set(remaining)

    # Diverse initial basis configurations (varying size, seed, and mid-scale anchors)
    configs = [
        (12 if mb < 54 else 14, 19, False),
        (10, 37, False),
        (16 if mb < 54 else 18, 53, True),
        (12, 71, True),
    ][: max(1, beam_width)]

    beam: list[tuple[float, SSADag]] = [
        (float(d.op_count()), d)
        for d in (_build_target_tailored_basis(puzzle, bs, sd, add_midscale=ms) for bs, sd, ms in configs)
    ]

    steps_to_run = min(q1_targets, max(1, len(remaining) // 3))
    for rnd in range(steps_to_run):
        next_pool: list[tuple[float, frozenset[int], SSADag]] = []
        seen_sigs: set[tuple[frozenset[int], int]] = set()
        for _, cur_dag in beam:
            pend = [t for t in sorted(remaining) if t not in cur_dag.val_to_node]
            if not pend:
                next_pool.append((float(cur_dag.op_count()), frozenset(all_t), cur_dag))
                continue
            branches = _expand_beam_state_one_step(
                cur_dag, pend, vlim, hw_regs, mb, top_k_branches=2
            )
            for sc, _, ndag in branches:
                solved_fs = frozenset(t for t in all_t if t in ndag.val_to_node)
                sig = (solved_fs, ndag.op_count())
                if sig in seen_sigs:
                    continue
                seen_sigs.add(sig)
                if rnd % 3 == 2:
                    ndag = reorder_dag_min_peak(ndag, trials=6, seed=7 + rnd)
                next_pool.append((sc, solved_fs, ndag))
        if not next_pool:
            break
        next_pool.sort(key=lambda row: row[0])
        beam = [(sc, dg) for sc, _, dg in next_pool[:beam_width]]

    # Finish top-`finish_top_k` diverse Q1 beam survivors with Phase 7C Lookahead GPU Super-Oracle!
    best_prog: list[Instruction] | None = None
    for _, q1_dag in beam[: max(1, min(finish_top_k, len(beam)))]:
        q1_opt = reorder_dag_min_peak(q1_dag, trials=10, seed=11)
        cand = solve_phase7c_lookahead_gpu(
            puzzle,
            init_dag=q1_opt,
            log_m_s3=log_m_s3,
            q1_rescue=True,
            run_trunk_polish=run_trunk_polish,
        )
        if cand is not None and verify_program(puzzle, cand).valid:
            if best_prog is None or len(cand) < len(best_prog):
                best_prog = cand
    return best_prog


# ---------------------------------------------------------------------------
# Track 7C Strategy 1B: Full GPU Lookahead Constructive + Q1 Cold-Start Rescue
# ---------------------------------------------------------------------------

def solve_phase7c_lookahead_gpu(
    puzzle: Puzzle,
    *,
    init_dag: SSADag | None = None,
    init_base_size: int | None = None,
    add_midscale: bool = False,
    seed: int = 7,
    log_m_s3: int = 29,
    q1_rescue: bool = True,
    warm_full_oracle: bool = False,
    run_trunk_polish: bool = True,
    trunk_polish_budget: float = 10.0,
    abort_after_ops: int | None = None,
    polish_if_le: int | None = None,
    use_muladd: bool = True,
    verbose: bool = False,
) -> list[Instruction] | None:
    """Exhaustive GPU MITM Constructive Solver with:
      1. Multi-Candidate Synergy Selection (`collect_candidates` + `score_intermediates_multi_target_gpu`)
      2. Lane-Guarded Q1 Cold-Start Super-Oracle Rescue (DivMod/T±S2/B3/FacMITM when 4A >= ideal+2)
      3. Periodic `reorder_dag_min_peak` register-pressure minimization
      4. Super-Oracle `batch_cone_lns_gpu_6b` final polish.
    """
    remaining = puzzle.remaining_targets
    if not remaining:
        return []
    if not cuda_available() or puzzle.value_limit <= 64 or puzzle.registers < 12:
        return None
    if puzzle.value_limit > _INT64_SAFE_LIMIT:
        return None

    vlim = puzzle.value_limit
    mb = max(t.bit_length() for t in remaining)
    n_tot = len(remaining)
    hw_regs = puzzle.registers

    if init_base_size is None:
        init_base_size = 14 if mb >= 54 else 12

    if init_dag is not None:
        dag = reorder_dag_min_peak(init_dag, trials=8, seed=seed)
        base_map = {nd.val: i for i, nd in enumerate(dag.nodes) if 1 <= nd.val <= 20_000}
        if len(base_map) < 2:
            base_map = {dag.nodes[i].val: i for i in range(dag.n_starts)}
    else:
        dag = _build_target_tailored_basis(puzzle, init_base_size, seed, add_midscale=add_midscale)
        base_map = {nd.val: i for i, nd in enumerate(dag.nodes) if 1 <= nd.val <= 20_000}
        if len(base_map) < 2:
            base_map = {dag.nodes[i].val: i for i in range(dag.n_starts)}

    planner = MultiBaseBeamPlanner(base_map, vlim, beam_width=80, use_3op_leaf=True, max_3op_checks=10)

    def refresh_planner(elig: Sequence[tuple[int, int, int]]) -> None:
        nonlocal base_map, planner
        elig_map = {v: u for v, u, _ in elig}
        new_bm = {v: elig_map[v] for v in sorted(base_map) if v in elig_map}
        max_bm = min(34, hw_regs - 8)
        for v in sorted(elig_map):
            if len(new_bm) >= max_bm:
                break
            if v not in new_bm and 1 <= v <= 20_000:
                new_bm[v] = elig_map[v]
        if new_bm != base_map and len(new_bm) >= 2:
            base_map = new_bm
            planner = MultiBaseBeamPlanner(base_map, vlim, beam_width=80, use_3op_leaf=True, max_3op_checks=10)

    def build_tables_4a(d: SSADag, rcap: int) -> tuple[Any, ...]:
        elig = get_eligible_4a(d, reg_cap=rcap)
        refresh_planner(elig)
        V, V_nids, V_pen, core_idx = pick_v_and_core_interleaved(elig, max_v=260, n_core=72)
        _, ec, eop, ea, eb, ep, sv, se, sc, sp, bl, hk, hi = build_unified_S(
            V, V_pen, core_idx, np.int64(vlim), max_s=450_000
        )
        m1 = sc == 1
        s1v, s1e = sv[m1], se[m1]
        bl01 = build_s01_bloom(V, s1v)
        dv, mv, md = build_mod_matrix(V, np.int64(10**11))
        return (V, V_nids, V_pen, ec, eop, ea, eb, ep, sv, se, sc, sp, s1v, s1e, bl, bl01, hk, hi, dv, mv, md)

    def emit_us(cur_dag: SSADag, pay: Any, V_nids: Sequence[int], ec: Any, eop: Any, ea: Any, eb: Any) -> int:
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

    pending = [t for t in sorted(remaining) if t not in dag.val_to_node]
    ora: ExhaustiveGpuMitmOracle6A | None = None
    last_gpu_n = -999
    rnd = 0
    t0 = time.perf_counter()

    try:
        while pending:
            if abort_after_ops is not None and dag.op_count() + len(pending) > abort_after_ops:
                return None
            rnd += 1
            if rnd > 1 and rnd % 4 == 0:
                dag = reorder_dag_min_peak(dag, trials=6, seed=seed + rnd)

            n_cur = len(dag.nodes)
            lu_cur, pres_cur, _ = dag_liveness(dag)
            frac_left = len(pending) / max(1, n_tot)
            in_q4 = warm_full_oracle or (frac_left <= 0.30)
            rcap_4a = min(hw_regs - 1, 47) if in_q4 else min(hw_regs - 3, 45)
            rcap_gpu = hw_regs if (warm_full_oracle or frac_left <= 0.45) else min(hw_regs - 1, 47)

            tbl = build_tables_4a(dag, rcap_4a)
            V, V_nids, V_pen, ec, eop, ea, eb, ep, sv, se, sc, sp, s1v, s1e, bl, bl01, hk, hi, dv, mv, md = tbl

            def _4a_lane_ok(mode: str, pay: Any) -> bool:
                if rcap_4a <= hw_regs - 3:
                    return True
                leaves = collect_4a_choice_leaves(mode, pay, V_nids, ec, eop, ea, eb)
                npk, _ = exact_new_peak(lu_cur, pres_cur, list(leaves), n_cur, temp_regs=1)
                return npk <= hw_regs

            # 1. Lane-Guarded 4A evaluation across pending targets
            best_choice: tuple[int, float, int, str, Any] | None = None
            ranked: list[tuple[int, int, int]] = []
            for t in pending:
                cap = best_choice[0] if best_choice is not None else 15
                rb = backward_beam_mitm_4a(
                    np.int64(t), V, V_pen, dv, mv, md, ec, ep, sv, se, sc, sp, s1v, s1e, bl, hk, hi,
                    np.int64(vlim), min(cap, 12), 88, True, True, True,
                )
                bc_b, bp_b = int(rb[0]), int(rb[1])
                if int(rb[2]) != -1 and bc_b <= cap and _4a_lane_ok("4a_bm", rb):
                    ranked.append((bc_b, bp_b, t))
                    if best_choice is None or (bc_b, float(bp_b)) < (best_choice[0], best_choice[1]):
                        best_choice = (bc_b, float(bp_b), t, "4a_bm", rb)
                else:
                    ranked.append((20, int(rb[12]).bit_length(), t))

            if len(V) >= 30:
                ranked.sort()
                for _, _, t in ranked[: (len(pending) if mb <= 48 else 6)]:
                    cap = best_choice[0] if best_choice is not None else 9
                    if cap < 3:
                        break
                    ru = search_unified_S_fast(
                        np.int64(t), ec, ep, sv, se, sc, sp, bl, bl01, hk, hi, np.int64(vlim), min(cap, 8), 1
                    )
                    bc_u, bp_u = int(ru[0]), int(ru[1])
                    if (
                        int(ru[2]) != -1
                        and _4a_lane_ok("4a_us", ru)
                        and (best_choice is None or (bc_u, float(bp_u)) < (best_choice[0], best_choice[1]))
                    ):
                        best_choice = (bc_u, float(bp_u), t, "4a_us", ru)

            if best_choice is None and rcap_4a > hw_regs - 3:
                tbl = build_tables_4a(dag, hw_regs - 3)
                V, V_nids, V_pen, ec, eop, ea, eb, ep, sv, se, sc, sp, s1v, s1e, bl, bl01, hk, hi, dv, mv, md = tbl
                for t in pending:
                    cap = best_choice[0] if best_choice is not None else 15
                    rb = backward_beam_mitm_4a(
                        np.int64(t), V, V_pen, dv, mv, md, ec, ep, sv, se, sc, sp, s1v, s1e, bl, hk, hi,
                        np.int64(vlim), min(cap, 12), 112, True, True, True,
                    )
                    bc_b, bp_b = int(rb[0]), int(rb[1])
                    if int(rb[2]) != -1 and bc_b <= cap:
                        if best_choice is None or (bc_b, float(bp_b)) < (best_choice[0], best_choice[1]):
                            best_choice = (bc_b, float(bp_b), t, "4a_bm", rb)

            # 2. Exhaustive GPU Super-Oracle with Early Activation, Q1 Cold-Start Rescue & Multi-Target Synergy!
            if n_cur >= 24 and (best_choice is None or best_choice[0] >= 4):
                gpu_refresh_gap = 28 if warm_full_oracle else 20
                need_gpu = (
                    (ora is None)
                    or (n_cur < 96 and n_cur - last_gpu_n >= 10)
                    or (n_cur - last_gpu_n >= gpu_refresh_gap)
                )
                if need_gpu:
                    if ora is not None:
                        ora.free()
                    elig_g, lu_cur, pres_cur = get_eligible_lane_aware(dag, reg_cap=rcap_gpu, max_v=260)
                    ora = ExhaustiveGpuMitmOracle6A(
                        elig_g, vlim, mb, max_s2=20_000_000, log_m_s3=log_m_s3
                    )
                    last_gpu_n = n_cur

                ideal_goal = 4 if mb <= 44 else (5 if mb <= 53 else 6)
                use_synergy = (len(pending) >= 3) and (not warm_full_oracle)
                existing_vals = set(dag.val_to_node.keys())
                bit_hist = [0] * 66
                if use_synergy:
                    for v_ex in existing_vals:
                        bl_ex = v_ex.bit_length()
                        if bl_ex < 66:
                            bit_hist[bl_ex] += 1

                def _consider_gpu_cands(t_val: int, cands_list: Sequence[tuple[int, int, Any, str]]) -> None:
                    nonlocal best_choice
                    if not cands_list:
                        return
                    min_d = min(c[0] for c in cands_list)
                    if best_choice is not None and min_d > best_choice[0]:
                        return
                    rem_other = [x for x in pending if x != t_val]
                    # Score all minimum-cost candidate trees via vectorized GPU multi-target synergy!
                    best_local: tuple[int, float, Any, str] | None = None
                    seen_trees = 0
                    for gd, gp, gtr, gtag in cands_list:
                        if gd != min_d:
                            continue
                        seen_trees += 1
                        if seen_trees > 6:
                            break
                        syn = 0.0
                        if use_synergy and len(rem_other) >= 2:
                            new_u = extract_tree_intermediates(gtr, ora.V_vals, existing_vals, vlim)  # type: ignore[union-attr]
                            if new_u:
                                syn = score_intermediates_multi_target_gpu(
                                    new_u, rem_other, ora=ora, existing_bit_hist=bit_hist, target_bits=mb
                                )
                        eff_pen = float(gp) - min(220.0, 16.0 * syn)
                        if best_local is None or eff_pen < best_local[1]:
                            best_local = (gd, eff_pen, gtr, gtag)
                    if best_local is not None:
                        gd, eff_p, gtr, gtag = best_local
                        if best_choice is None or (gd, eff_p) < (best_choice[0], best_choice[1]):
                            best_choice = (gd, eff_p, t_val, gtag, gtr)

                # PASS A: Fast scan across pending for ideal_goal (with early exit once crisp ideal hit found)
                if best_choice is None or best_choice[0] > ideal_goal:
                    pa_hits = 0
                    for t in pending:
                        pa_cap = min(best_choice[0] if best_choice is not None else ideal_goal, ideal_goal)
                        cands_a: list[tuple[int, int, Any, str]] | None = [] if use_synergy else None
                        gres = ora.search_target(
                            t, dag, lu_cur, pres_cur,
                            reg_cap=rcap_gpu,
                            cost_cap=pa_cap,
                            run_b3_add=False,
                            run_b4_div=False,
                            b1_s2_win=4096 if mb >= 54 else 0,
                            b2_s2_win=0,
                            t_s2_win=32_768 if in_q4 else 0,
                            run_divmod=in_q4,
                            divmod_s2_cap=0,
                            run_fac_mitm=False,
                            run_b1_s1=False,
                            run_muladd=(use_muladd and (in_q4 or warm_full_oracle) and pa_cap >= 5),
                            muladd_s1s2_win=0,
                            muladd_s2s2_win=0,
                            collect_candidates=cands_a,
                        )
                        if cands_a:
                            _consider_gpu_cands(t, cands_a)
                        elif gres is not None:
                            _consider_gpu_cands(t, [gres])
                        if best_choice is not None and best_choice[0] <= ideal_goal:
                            if gres is not None or cands_a:
                                pa_hits += 1
                            if best_choice[0] < ideal_goal or (
                                warm_full_oracle and (best_choice[1] < 200.0 or pa_hits >= 2)
                            ):
                                break

                # PASS B: Deep scan + Lane-Guarded Q1 Cold-Start Rescue!
                need_rescue = q1_rescue and (best_choice is None or best_choice[0] >= ideal_goal + 2)
                if best_choice is None or best_choice[0] > ideal_goal:
                    deep_cap = min(best_choice[0] if best_choice is not None else 8, ideal_goal + (2 if need_rescue else 1))
                    # Strict register cap during Q1/Q2 rescues so |V| NEVER collapses!
                    rcap_b = rcap_gpu if in_q4 else min(hw_regs - 3, 45)
                    g_hits = 0
                    ranked.sort()
                    cand_b = [t for _, _, t in ranked[: min(len(pending), 10)]] if ranked else pending[:10]
                    for t in cand_b:
                        cur_cap = min(best_choice[0] if best_choice is not None else 8, deep_cap)
                        cands_b: list[tuple[int, int, Any, str]] | None = [] if use_synergy else None
                        gres = ora.search_target(
                            t, dag, lu_cur, pres_cur,
                            reg_cap=rcap_b,
                            cost_cap=cur_cap,
                            run_b3_add=(mb <= 53 or need_rescue),
                            run_b4_div=((in_q4 or need_rescue) and mb >= 54 and cur_cap >= 7),
                            b1_s2_win=8192 if mb >= 54 else 2048,
                            b2_s2_win=24 if mb >= 54 else 0,
                            t_s2_win=65_536 if (in_q4 or need_rescue) else 0,
                            run_divmod=(in_q4 or need_rescue),
                            divmod_s2_cap=(2_000_000 if warm_full_oracle else (1_200_000 if in_q4 else (700_000 if need_rescue else 0))),
                            run_fac_mitm=(warm_full_oracle or (need_rescue and cur_cap >= 7)),
                            fac_v_limit=40,
                            run_b1_s1=(use_muladd and cur_cap >= 5 and mb <= 54),
                            run_muladd=(use_muladd and cur_cap >= 5),
                            muladd_s1s2_win=48 if cur_cap >= 6 else 0,
                            muladd_s2s2_win=4 if cur_cap >= 7 else 0,
                            collect_candidates=cands_b,
                        )
                        prev_bc = best_choice[0] if best_choice is not None else 99
                        if cands_b:
                            _consider_gpu_cands(t, cands_b)
                        elif gres is not None:
                            _consider_gpu_cands(t, [gres])
                        if best_choice is not None:
                            if best_choice[0] < prev_bc:
                                g_hits = 1
                            elif best_choice[0] == prev_bc and (cands_b or gres is not None):
                                g_hits += 1
                            if (
                                best_choice[0] <= ideal_goal
                                or (g_hits >= 2 and best_choice[1] < 320.0)
                                or g_hits >= 3
                            ):
                                break

            if best_choice is None:
                t0_p = pending[0]
                bm = planner.plan_value(t0_p, cap=36, allow_3op_leaf=True)
                if bm is None:
                    return None
                emit_synth_plan_to_ssa(dag, bm[1])
            else:
                _, _, _t_star, mode, pay = best_choice
                if mode == "4a_bm":
                    _, _, leaf_eid, term_op, term_arg, end_nid, r_par, r_kind, r_a, r_b, r_c, _, _ = pay
                    emit_beam_plan_4a(
                        dag, int(leaf_eid), int(term_op), int(term_arg), int(end_nid),
                        r_par, r_kind, r_a, r_b, r_c, V_nids, ec, eop, ea, eb,
                    )
                elif mode == "4a_us":
                    emit_us(dag, pay, V_nids, ec, eop, ea, eb)
                else:
                    assert ora is not None
                    ora.emit_tree(dag, pay)

            pending = [t for t in pending if t not in dag.val_to_node]
            if verbose and (rnd <= 4 or rnd % 8 == 0 or not pending):
                print(
                    f"    [7C-LA] rnd {rnd:2d}/{n_tot} tot={dag.op_count():3d} |V|={len(V):3d} t={time.perf_counter()-t0:.1f}s",
                    flush=True,
                )
    finally:
        if ora is not None:
            ora.free()

    dag = reorder_dag_min_peak(dag.prune_to_targets(), trials=10, seed=seed)
    prog = compile_best_ssa(puzzle, dag)
    if prog is None or not verify_program(puzzle, prog).valid:
        return None

    if run_trunk_polish and (polish_if_le is None or len(prog) <= polish_if_le):
        prog2 = batch_cone_lns_gpu_6b(puzzle, prog, log_m_s3=log_m_s3, time_budget=trunk_polish_budget)
        if len(prog2) < len(prog) and verify_program(puzzle, prog2).valid:
            prog = prog2
    return prog


# ---------------------------------------------------------------------------
# Track 7C Strategy 2: Large-Block Destroy-and-Rebuild (Unzip, Dep(u) 6..14, Warm-Swap)
# ---------------------------------------------------------------------------

def _extract_shared_core_dag(puzzle: Puzzle, dag: SSADag, *, min_fanout: int = 3, max_ops: int = 44) -> SSADag:
    """Extract high-fanout (`>= min_fanout`) shared hubs + ancestors into a compact warm prefix `SSADag`."""
    n = len(dag.nodes)
    fanout = [0] * n
    for i in range(dag.n_starts, n):
        nd = dag.nodes[i]
        fanout[nd.src1] += 1
        if nd.src2 != nd.src1:
            fanout[nd.src2] += 1

    hubs = sorted(
        (i for i in range(dag.n_starts, n) if fanout[i] >= min_fanout),
        key=lambda i: (-fanout[i], i),
    )
    keep: set[int] = set(range(dag.n_starts))
    for h in hubs:
        anc: set[int] = set()
        stk = [h]
        while stk:
            cx = stk.pop()
            if cx in keep or cx in anc:
                continue
            anc.add(cx)
            nd = dag.nodes[cx]
            if nd.op is not None:
                stk.append(nd.src1)
                stk.append(nd.src2)
        if (len(keep) - dag.n_starts) + len(anc) <= max_ops:
            keep.update(anc)

    core = SSADag(puzzle)
    old_to_new: dict[int, int] = {i: i for i in range(dag.n_starts)}
    for i in range(dag.n_starts, n):
        if i in keep:
            nd = dag.nodes[i]
            old_to_new[i] = core.add_op(nd.op, old_to_new[nd.src1], old_to_new[nd.src2])  # type: ignore[arg-type]
    return core


def _select_min_closure_warm_targets(dag: SSADag, t_ord: Sequence[int], k_keep: int) -> set[int]:
    """Greedily pick `k_keep` non-Q1 targets minimizing combined ancestor closure (frees bloated Q1!)."""
    q1_skip = max(4, len(t_ord) // 4)
    pool = list(t_ord[min(q1_skip, max(0, len(t_ord) - k_keep)):])
    if len(pool) <= k_keep:
        return set(pool)
    chosen: set[int] = set()
    # Pick first target with smallest standalone ancestor closure
    first = min(pool, key=lambda tv: reachable_op_count(dag, {tv}))
    chosen.add(first)
    cur_reach = reachable_op_count(dag, chosen)
    while len(chosen) < k_keep:
        best_t = None
        best_r = 10**9
        for tv in pool:
            if tv in chosen:
                continue
            r = reachable_op_count(dag, chosen | {tv})
            if r < best_r:
                best_r = r
                best_t = tv
                if r == cur_reach:
                    break
        if best_t is None:
            break
        chosen.add(best_t)
        cur_reach = best_r
    return chosen


def large_block_q1_rebuild_gpu_7c(
    puzzle: Puzzle,
    init_prog: Sequence[Instruction],
    *,
    log_m_s3: int = 29,
    run_late_swap: bool = True,
    run_core_rebuild: bool = True,
    run_unzip_peel: bool = True,
    run_dep_cone: bool = True,
    max_depcones: int = 2,
) -> tuple[list[Instruction], str]:
    """Break Q1 & mid-cone lock-in on existing champions via:
      1. Adaptive High-Excl Unzip-Peel (`6..14` targets) + Warm Super-Oracle Joint Rebuild
      2. Mid-Scale Coupled-Cone `Dep(u)` (`6 <= |Dep(u)| <= 14`) Ruin-and-Recreate
      3. Min-Closure Warm-Core Swap (keeps `k` compact non-Q1 targets, destroys Q1, rebuilds Q1 warm!)

    Strictly monotonic: returns `(list(init_prog), 'init')` if no strict valid improvement is found.
    """
    best_prog = list(init_prog)
    best_tag = "init"
    if (
        not cuda_available()
        or not puzzle.remaining_targets
        or puzzle.value_limit > _INT64_SAFE_LIMIT
        or puzzle.registers < 12
    ):
        return best_prog, best_tag

    dag0 = reorder_dag_min_peak(prog_to_dag(puzzle, best_prog).prune_to_targets(), trials=14, seed=7)
    all_t = set(puzzle.remaining_targets)
    t_ord = [nd.val for nd in dag0.nodes if nd.val in all_t]

    re_p = compile_best_ssa(puzzle, dag0)
    if re_p is not None and len(re_p) < len(best_prog) and verify_program(puzzle, re_p).valid:
        best_prog = re_p
        best_tag = "minpeak"

    def _try(cand: list[Instruction] | None, tag: str) -> None:
        nonlocal best_prog, best_tag, dag0
        if cand is not None and len(cand) < len(best_prog) and verify_program(puzzle, cand).valid:
            best_prog = cand
            best_tag = tag
            dag0 = reorder_dag_min_peak(prog_to_dag(puzzle, best_prog).prune_to_targets(), trials=10, seed=11)

    # Move 1: Adaptive High-Excl Iterative Unzip-Peel (frees 25%-42% of ops while keeping 18-24 targets warm!)
    if run_unzip_peel and len(all_t) >= 8:
        work = dag0
        ripped: set[int] = set()
        target_floor = int(dag0.op_count() * 0.60)
        for _ in range(min(14, max(4, len(all_t) // 2))):
            rem_in = all_t - ripped
            if len(rem_in) <= max(4, len(all_t) // 3):
                break
            c_ops = work.op_count()
            ex = sorted([(c_ops - reachable_op_count(work, rem_in - {tv}), tv) for tv in rem_in], reverse=True)
            if not ex or ex[0][0] < 3:
                break
            ripped.add(ex[0][1])
            work = reorder_dag_min_peak(prune_dag_excluding(work, all_t - ripped), trials=4, seed=7)
            if len(ripped) >= 6 and work.op_count() <= target_floor:
                break
        if len(ripped) >= 3 and work.op_count() < dag0.op_count() - 10:
            cand_u = solve_phase7c_lookahead_gpu(
                puzzle,
                init_dag=work,
                log_m_s3=log_m_s3,
                warm_full_oracle=True,
                run_trunk_polish=True,
                trunk_polish_budget=8.0,
                abort_after_ops=len(best_prog) + 3,
                polish_if_le=len(best_prog) + 2,
            )
            _try(cand_u, f"unzip{len(ripped)}")

    # Move 2: Mid-Scale Coupled-Cone Dep(u) (6..14 targets) — attacks Q1/Q2 backbones missed by Pass 2 (2..5)!
    if run_dep_cone and max_depcones > 0 and len(all_t) >= 12:
        n_nodes = len(dag0.nodes)
        deps: list[set[int]] = [set() for _ in range(n_nodes)]
        for u in range(n_nodes - 1, -1, -1):
            nd = dag0.nodes[u]
            if nd.val in all_t:
                deps[u].add(nd.val)
            if nd.op is not None:
                deps[nd.src1].update(deps[u])
                deps[nd.src2].update(deps[u])
        cur_ops = dag0.op_count()
        cone_cands: list[tuple[float, int, frozenset[int]]] = []
        seen_cones: set[frozenset[int]] = set()
        for u in range(dag0.n_starts, n_nodes):
            dset = deps[u]
            k = len(dset)
            if 6 <= k <= 14:
                fs = frozenset(dset)
                if fs not in seen_cones:
                    seen_cones.add(fs)
                    freed = cur_ops - reachable_op_count(dag0, all_t - dset)
                    if freed >= k * 3 + 4:
                        cone_cands.append((freed / k, freed, fs))
        cone_cands.sort(reverse=True)
        for idx_c, (_, _, cone_fs) in enumerate(cone_cands[:max_depcones]):
            base_c = reorder_dag_min_peak(prune_dag_excluding(dag0, all_t - set(cone_fs)), trials=6, seed=13 + idx_c)
            if base_c.op_count() >= 20:
                cand_c = solve_phase7c_lookahead_gpu(
                    puzzle,
                    init_dag=base_c,
                    log_m_s3=log_m_s3,
                    warm_full_oracle=True,
                    run_trunk_polish=True,
                    trunk_polish_budget=8.0,
                    abort_after_ops=len(best_prog) + 3,
                    polish_if_le=len(best_prog) + 2,
                )
                _try(cand_c, f"depcone{len(cone_fs)}")

    # Move 3: Min-Closure Warm-Core Swap (keeps compact non-Q1 targets, destroys bloated Q1, rebuilds Q1 warm!)
    if (run_late_swap or run_core_rebuild) and len(t_ord) >= 12:
        k_keep = max(7, len(t_ord) // 3)
        warm_ts = _select_min_closure_warm_targets(dag0, t_ord, k_keep)
        warm_dag = reorder_dag_min_peak(prune_dag_excluding(dag0, warm_ts), trials=8, seed=19)
        if 18 <= warm_dag.op_count() <= int(dag0.op_count() * 0.68):
            cand_w = solve_phase7c_lookahead_gpu(
                puzzle,
                init_dag=warm_dag,
                log_m_s3=log_m_s3,
                q1_rescue=True,
                warm_full_oracle=False,
                run_trunk_polish=True,
                trunk_polish_budget=8.0,
                abort_after_ops=len(best_prog) + 3,
                polish_if_le=len(best_prog) + 2,
            )
            _try(cand_w, "warm_swap")

    # Quick final cone_lns polish if improved
    if best_tag != "init":
        pol = batch_cone_lns_gpu_6b(puzzle, best_prog, log_m_s3=log_m_s3, time_budget=14.0)
        _try(pol, f"{best_tag}+cone")

    return best_prog, best_tag


def tail_peel_gpu_7c(
    puzzle: Puzzle,
    init_prog: Sequence[Instruction],
    *,
    min_excl: int = 4,
    max_peel: int = 18,
    log_m_s3: int = 29,
    cone_budget: float = 12.0,
) -> tuple[list[Instruction], str]:
    """Track 7C Upgraded Tail-Peel + Super-Oracle Joint Rebuild for `mixed_dag` & structured tails.

    Unzips all expensive random tail targets (`excl >= min_excl`) off a structured backbone,
    rebuilds them jointly via `solve_phase7c_lookahead_gpu(warm_full_oracle=True)` with
    `reorder_dag_min_peak`, and finishes with non-starved `batch_cone_lns_gpu_6b` (Pass 2B).
    Strictly monotonic via `verify_program`.
    """
    best_prog = list(init_prog)
    best_tag = "init"
    if (
        not cuda_available()
        or not puzzle.remaining_targets
        or puzzle.value_limit > _INT64_SAFE_LIMIT
        or puzzle.registers < 12
    ):
        return best_prog, best_tag

    dag0 = reorder_dag_min_peak(prog_to_dag(puzzle, best_prog).prune_to_targets(), trials=12, seed=7)
    all_t = set(puzzle.remaining_targets)

    re_p = compile_best_ssa(puzzle, dag0)
    if re_p is not None and len(re_p) < len(best_prog) and verify_program(puzzle, re_p).valid:
        best_prog = re_p
        best_tag = "minpeak"

    work = dag0
    ripped: set[int] = set()
    min_keep = max(4, len(all_t) // 4)
    for _ in range(max_peel):
        rem_in = all_t - ripped
        if len(rem_in) <= min_keep:
            break
        c_ops = work.op_count()
        ex = sorted([(c_ops - reachable_op_count(work, rem_in - {tv}), tv) for tv in rem_in], reverse=True)
        if not ex or ex[0][0] < min_excl:
            break
        ripped.add(ex[0][1])
        work = reorder_dag_min_peak(prune_dag_excluding(work, all_t - ripped), trials=4, seed=7)

    if len(ripped) >= 2 and work.op_count() >= 12:
        cand = solve_phase7c_lookahead_gpu(
            puzzle,
            init_dag=work,
            log_m_s3=log_m_s3,
            warm_full_oracle=True,
            run_trunk_polish=True,
            trunk_polish_budget=max(8.0, cone_budget * 0.75),
            abort_after_ops=len(best_prog) + 3,
            polish_if_le=len(best_prog) + 2,
        )
        if cand is not None and len(cand) < len(best_prog) and verify_program(puzzle, cand).valid:
            best_prog = cand
            best_tag = f"tp7c_{len(ripped)}"

    if cone_budget > 0.0:
        pol = batch_cone_lns_gpu_6b(puzzle, best_prog, log_m_s3=log_m_s3, time_budget=cone_budget)
        if len(pol) < len(best_prog) and verify_program(puzzle, pol).valid:
            best_prog = pol
            best_tag = f"{best_tag}+cone" if best_tag != "init" else "cone7d"

    return best_prog, best_tag


# ---------------------------------------------------------------------------
# Sweep CLI
# ---------------------------------------------------------------------------

def run_phase7c_gpu_sweep(
    puzzles_csv: Path,
    store_dir: Path,
    *,
    mode: str = "q1_rebuild",
    family: str = "independent",
    min_bits: int = 40,
    max_bits: int = 64,
    only_ids: set[str] | None = None,
    start_idx: int = 0,
    limit: int = 0,
    beam_width: int = 4,
    q1_targets: int = 7,
    finish_top_k: int = 2,
    log_m_s3: int = 29,
    seeds: Sequence[int] = (19,),
    max_depcones: int = 2,
    run_late_swap: bool = True,
    run_unzip_peel: bool = True,
    min_excl: int = 4,
    max_peel: int = 18,
    cone_budget: float = 12.0,
) -> dict[str, int]:
    all_puzzles = load_puzzles(puzzles_csv)
    store = SolutionStore(store_dir)
    warmup_numba_4a()

    selected: list[Puzzle] = []
    for p in all_puzzles:
        if only_ids is not None:
            if p.id in only_ids:
                selected.append(p)
            continue
        if not p.remaining_targets:
            continue
        fam = extract_features(p).inferred_family
        if fam == "tiny":
            continue
        if family != "all" and fam != family:
            if family == "structured" and fam in ("shared_dag", "multiplicative_or_dense_dag", "mixed_dag"):
                pass
            else:
                continue
        mb = max(t.bit_length() for t in p.remaining_targets)
        if mb < min_bits or mb > max_bits:
            continue
        selected.append(p)

    selected.sort(
        key=lambda p: (
            -(store.get(p.id).steps if store.get(p.id) is not None else 999),
            -max(t.bit_length() for t in p.remaining_targets),
        )
    )
    selected = selected[start_idx:]
    if limit > 0:
        selected = selected[:limit]

    print(
        f"[phase7c_gpu] mode={mode} family={family} bits=[{min_bits}..{max_bits}] "
        f"n={len(selected)} bw={beam_width} log_m_s3={log_m_s3}",
        flush=True,
    )
    t_all = time.perf_counter()
    improved = 0
    saved = 0

    for idx, p in enumerate(selected, 1):
        rec = store.get(p.id)
        old_s = rec.steps if rec is not None else 10**9
        t_p = time.perf_counter()
        best_p: list[Instruction] | None = list(rec.program) if rec is not None else None
        best_tag = "init"

        if mode == "tail_peel" and rec is not None:
            cand_tp, tag_tp = tail_peel_gpu_7c(
                p,
                rec.program,
                min_excl=min_excl,
                max_peel=max_peel,
                log_m_s3=log_m_s3,
                cone_budget=cone_budget,
            )
            if len(cand_tp) < old_s and verify_program(p, cand_tp).valid:
                best_p = cand_tp
                best_tag = f"phase7c_{tag_tp}"

        if mode in ("q1_rebuild", "full") and rec is not None:
            cand_r, tag_r = large_block_q1_rebuild_gpu_7c(
                p,
                rec.program,
                log_m_s3=log_m_s3,
                run_late_swap=run_late_swap,
                run_core_rebuild=run_late_swap,
                run_unzip_peel=run_unzip_peel,
                run_dep_cone=(max_depcones > 0),
                max_depcones=max_depcones,
            )
            if len(cand_r) < old_s and verify_program(p, cand_r).valid:
                best_p = cand_r
                best_tag = f"phase7c_{tag_r}"

        if mode in ("lookahead", "full"):
            for sd in seeds:
                cand_la = solve_phase7c_lookahead_gpu(
                    p, seed=sd, add_midscale=(sd % 2 == 0), log_m_s3=log_m_s3, q1_rescue=True, run_trunk_polish=True
                )
                if cand_la is not None and (best_p is None or len(cand_la) < len(best_p)):
                    if verify_program(p, cand_la).valid:
                        best_p = cand_la
                        best_tag = f"phase7c_la_s{sd}"

        if mode == "q1_beam":
            cand_b = solve_q1_beam_gpu_7c(
                p, beam_width=beam_width, q1_targets=q1_targets, finish_top_k=finish_top_k, log_m_s3=log_m_s3
            )
            if cand_b is not None and (best_p is None or len(cand_b) < len(best_p)):
                if verify_program(p, cand_b).valid:
                    best_p = cand_b
                    best_tag = f"phase7c_q1beam_w{beam_width}"

        dt = time.perf_counter() - t_p
        if best_p is not None and len(best_p) < old_s:
            ur = store.update(p, best_p, solver=best_tag)
            if ur.status in ("improved", "added"):
                d = (old_s - len(best_p)) if old_s < 10**8 else 0
                improved += 1
                saved += d
                print(
                    f"[{idx:4d}/{len(selected)}] {p.id}: {old_s:3d} -> {len(best_p):3d} (-{d:2d}) "
                    f"| {dt:4.1f}s | {best_tag} | cum=-{saved}",
                    flush=True,
                )
                continue
        if idx % 10 == 0 or idx == len(selected):
            el = time.perf_counter() - t_all
            eta = (len(selected) - idx) / max(idx / max(el, 1e-6), 1e-6)
            print(
                f"[{idx:4d}/{len(selected)}] progress | imp={improved} cum_saved=-{saved} "
                f"| elapsed={el:.0f}s eta={eta:.0f}s",
                flush=True,
            )

    new_total = int(store.summary(all_puzzles)["total_steps"])
    print(
        f"[phase7c_gpu] DONE mode={mode} in {time.perf_counter()-t_all:.1f}s | "
        f"improved={improved}/{len(selected)} saved=-{saved} | NEW TOTAL={new_total:,}",
        flush=True,
    )
    return {"improved": improved, "saved": saved, "total_steps": new_total}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Phase 7C Multi-Target Q1-Beam & Large-Block Q1 Rebuild GPU Solver")
    ap.add_argument("--puzzles", type=Path, default=Path("data/puzzles.csv"))
    ap.add_argument("--store", type=Path, default=Path("best_solutions/scored"))
    ap.add_argument(
        "--mode",
        type=str,
        default="q1_rebuild",
        choices=["q1_rebuild", "tail_peel", "lookahead", "q1_beam", "full"],
    )
    ap.add_argument("--family", type=str, default="independent")
    ap.add_argument("--min-bits", type=int, default=40)
    ap.add_argument("--max-bits", type=int, default=64)
    ap.add_argument("--only", type=str, default=None)
    ap.add_argument("--start-idx", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--beam-width", type=int, default=4)
    ap.add_argument("--q1-targets", type=int, default=7)
    ap.add_argument("--finish-top-k", type=int, default=2)
    ap.add_argument("--log-m-s3", type=int, default=29)
    ap.add_argument("--seeds", type=str, default="19")
    ap.add_argument("--max-depcones", type=int, default=2)
    ap.add_argument("--no-warm-swap", action="store_true")
    ap.add_argument("--no-unzip", action="store_true")
    ap.add_argument("--min-excl", type=int, default=4)
    ap.add_argument("--max-peel", type=int, default=18)
    ap.add_argument("--cone-budget", type=float, default=12.0)
    args = ap.parse_args(argv)
    only_set = {x.strip() for x in args.only.split(",") if x.strip()} if args.only else None
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    run_phase7c_gpu_sweep(
        args.puzzles,
        args.store,
        mode=args.mode,
        family=args.family,
        min_bits=args.min_bits,
        max_bits=args.max_bits,
        only_ids=only_set,
        start_idx=args.start_idx,
        limit=args.limit,
        beam_width=args.beam_width,
        q1_targets=args.q1_targets,
        finish_top_k=args.finish_top_k,
        log_m_s3=args.log_m_s3,
        seeds=seeds,
        max_depcones=args.max_depcones,
        run_late_swap=(not args.no_warm_swap),
        run_unzip_peel=(not args.no_unzip),
        min_excl=args.min_excl,
        max_peel=args.max_peel,
        cone_budget=args.cone_budget,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
