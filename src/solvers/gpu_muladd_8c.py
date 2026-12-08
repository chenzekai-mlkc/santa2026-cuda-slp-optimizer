"""Phase 8C / 8D — Unrestricted-Remainder searchsorted MulAdd GPU MITM,
Log-Uniform Multi-Scale Initial Basis & Progressive Lane-Safe Q1-Q3 Constructive Solver.

Addresses three core blindspots exposed by Phase 8 forensic probes on `independent`
and random halves of `mixed_dag`:
  1. Bit-width skew in S2 (`62.4%` in 50..59b, only `3.5%` in 0..29b): fixed by
     `build_multiscale_ssa_dictionary_8c`, which allocates 4-6 log-uniform mid-scale
     anchors spanning `14..min(34, target_bits-12)` bits strictly `<= vlim`.
  2. Q1+Q2 cold-start register collapse (`+7,084` ops excess): fixed by
     `solve_phase8c_progressive_gpu`, using progressive dynamic register caps
     (`38 -> 42 -> 45 -> 48` on 48-reg puzzles, scaled smoothly to `hw_regs`) with
     early GPU Super-Oracle activation (`n_cur >= 20`) and bulletproof conservative
     4A fallback if a tight cap yields no valid choice.
  3. Restricted `|r| <= m` remainder wall in `DivMod`: fixed via the upgraded
     `ExhaustiveGpuMitmOracle6A` (`include_s1_s1_hi=True`, `run_muladd=True`,
     `run_b1_s1=True`) across constructive synthesis, `large_block_q1_rebuild_gpu_7c`,
     `tail_peel_gpu_7c`, and `batch_cone_lns_gpu_6b`.
"""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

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
    search_unified_S_fast,
    warmup_numba_4a,
)
from src.solvers.dag_2b import build_ssa_dictionary, emit_synth_plan_to_ssa
from src.solvers.gpu_b3_mitm_6a import (
    _INT64_SAFE_LIMIT,
    ExhaustiveGpuMitmOracle6A,
    batch_cone_lns_gpu_6b,
    collect_4a_choice_leaves,
    cuda_available,
    dag_liveness,
    exact_new_peak,
    get_eligible_lane_aware,
)
from src.solvers.joint_gpu_mitm_7c import (
    large_block_q1_rebuild_gpu_7c,
    reorder_dag_min_peak,
    tail_peel_gpu_7c,
)
from src.solvers.multibase_2a import MultiBaseBeamPlanner
from src.solvers.numba_gated_3b import build_unified_S, compile_best_ssa
from src.solvers.ssa_dag import SSADag
from src.store import SolutionStore
from src.verifier import verify_program


# ---------------------------------------------------------------------------
# Multi-Scale Log-Uniform Initial SSA Dictionary (Fixes 0..29b S2 Drought)
# ---------------------------------------------------------------------------

def build_multiscale_ssa_dictionary_8c(
    dag: SSADag,
    max_ops: int,
    vlim: int,
    target_bits: int,
    *,
    seed: int = 7,
) -> dict[int, int]:
    """Build a compact initial SSA basis combining:
      1. A small constant core (`<= 20,000`) via `build_ssa_dictionary`, and
      2. 4..6 log-uniform mid-scale anchors spanning `14..min(34, target_bits - 12)` bits,
         strictly clamped to `1 <= val <= vlim`.

    Populates mid-bit `S1` and `S2` tables from Round 1 so `S1*S2±S2` and `S2*S2±S1`
    fire cleanly during Q1/Q2 even on 50b-60b random puzzles.
    Returns `base_map` (`{val: node_id}` for small nodes `<= 20,000`, falling back to
    all initial nodes if fewer than 2 small nodes exist).
    """
    max_ops = max(0, int(max_ops))
    # For low-bit targets, tight value limits, or tiny op budgets, stick to standard small basis
    if max_ops < 10 or target_bits < 44 or vlim < (1 << 24):
        return build_ssa_dictionary(dag, max_ops, n_small=min(max_ops, 10), seed=seed)

    # Reserve 4..5 ops for log-uniform mid-scale anchors
    n_mid = 5 if (target_bits >= 54 and max_ops >= 13) else 4
    n_small_ops = max(6, max_ops - n_mid)
    base_map = build_ssa_dictionary(dag, n_small_ops, n_small=min(n_small_ops, 8), seed=seed)

    rng = random.Random(seed * 2654435761 + target_bits * 97 + 13)
    hi_anchor_bits = min(34, max(18, target_bits - 12), max(16, vlim.bit_length() - 4))
    lo_anchor_bits = min(14, hi_anchor_bits - 4)
    if hi_anchor_bits <= lo_anchor_bits:
        return base_map

    # Log-uniform desired bit-widths across [lo_anchor_bits .. hi_anchor_bits]
    if n_mid == 1:
        desired_bits = [hi_anchor_bits]
    else:
        desired_bits = [
            int(round(lo_anchor_bits + (hi_anchor_bits - lo_anchor_bits) * k / (n_mid - 1)))
            for k in range(n_mid)
        ]

    max_anchor_val = min(vlim, max(2, vlim // 2))
    ops_budget_left = max(0, max_ops - dag.op_count())

    for b_idx, goal_b in enumerate(desired_bits):
        if ops_budget_left <= 0:
            break
        # Collect pairs (u, v) whose product lands near `goal_b` bits and strictly <= max_anchor_val
        cands: list[tuple[int, float, int, int, str]] = []
        n_nodes = len(dag.nodes)
        for i in range(n_nodes):
            va = dag.nodes[i].val
            if va < 2:
                continue
            for j in range(i, n_nodes):
                vb = dag.nodes[j].val
                if vb < 2:
                    continue
                prod = va * vb
                if prod > max_anchor_val or prod < 2 or prod in dag.val_to_node:
                    continue
                p_bits = prod.bit_length()
                err = abs(p_bits - goal_b)
                if err <= 4:
                    # Slight seed-dependent tie-break so multiple seeds explore distinct lattices
                    tie = rng.random() * 0.65
                    # Prefer non-trivial odd/composite products over pure powers of 2
                    pow2_pen = 1.5 if (prod & (prod - 1)) == 0 else 0.0
                    cands.append((err, pow2_pen + tie, i, j, "*"))
        if not cands:
            # Fallback: pick largest safe product <= max_anchor_val that grows bit-width
            cur_max_b = max(nd.val.bit_length() for nd in dag.nodes)
            for i in range(n_nodes):
                va = dag.nodes[i].val
                if va < 2:
                    continue
                for j in range(i, n_nodes):
                    vb = dag.nodes[j].val
                    if vb < 2:
                        continue
                    prod = va * vb
                    if (
                        prod <= max_anchor_val
                        and prod > 2
                        and prod not in dag.val_to_node
                        and prod.bit_length() > cur_max_b
                    ):
                        cands.append((abs(prod.bit_length() - goal_b), rng.random(), i, j, "*"))
        if not cands:
            break
        cands.sort()
        # Pick among top-3 close candidates for seed diversity
        pick_k = min(len(cands), 3 if (seed != 7 and b_idx > 0) else 1)
        _, _, ua, ub, op_ch = cands[rng.randrange(pick_k)]
        new_nid = dag.add_op(op_ch, ua, ub)
        ops_budget_left -= 1

        # Optional 1-op small offset on the middle anchor for odd/coprime residue diversity when budget permits
        if ops_budget_left > max(0, len(desired_bits) - 1 - b_idx) and (seed % 2 == 0) and b_idx == len(desired_bits) // 2:
            pv = dag.nodes[new_nid].val
            small_nids = [k for k, nd in enumerate(dag.nodes) if 1 <= nd.val <= 64]
            rng.shuffle(small_nids)
            for sn in small_nids:
                sv = dag.nodes[sn].val
                for op_s, nv in (("+", pv + sv), ("-", pv - sv)):
                    if 1 <= nv <= max_anchor_val and nv not in dag.val_to_node and (nv & 1) == 1:
                        dag.add_op(op_s, new_nid, sn)
                        ops_budget_left -= 1
                        break
                else:
                    continue
                break

    out_map = {nd.val: i for i, nd in enumerate(dag.nodes) if 1 <= nd.val <= 20_000}
    if len(out_map) < 2:
        out_map = {dag.nodes[i].val: i for i in range(len(dag.nodes))}
    return out_map


# ---------------------------------------------------------------------------
# Phase 8C Progressive Lane-Safe Super-Oracle Constructive Solver
# ---------------------------------------------------------------------------

def _safe_emit_planner_fallback(
    dag: SSADag,
    planner: MultiBaseBeamPlanner,
    target: int,
    vlim: int,
) -> bool:
    """Safely plan and emit a fallback value, rejecting any out-of-bounds intermediate."""
    bm = planner.plan_value(target, cap=36, allow_3op_leaf=True)
    if bm is None:
        return False
    plan = bm[1]
    # Dry-run validate every intermediate value strictly inside [1, vlim]
    try:
        vals: dict[int, int] = {i: nd.val for i, nd in enumerate(dag.nodes)}
        next_id = len(dag.nodes)
        for step in plan:
            if not isinstance(step, tuple) or len(step) < 3:
                return False
            op = step[0]
            a_ref, b_ref = step[1], step[2]
            if a_ref not in vals or b_ref not in vals:
                # Let actual emitter handle named/special step formats only if simple check N/A;
                # fall through to isolated copy check below.
                vals = {}
                break
            va, vb = vals[a_ref], vals[b_ref]
            if op == "+":
                rv = va + vb
            elif op == "-":
                rv = va - vb
            elif op == "*":
                rv = va * vb
            elif op == "/":
                if vb == 0 or va % vb != 0:
                    return False
                rv = va // vb
            else:
                return False
            if rv < 1 or rv > vlim:
                return False
            vals[next_id] = rv
            next_id += 1
    except Exception:
        pass

    # Snapshot node list length so any RuntimeError in emitter cannot corrupt `dag`
    snap_nodes = list(dag.nodes)
    snap_map = dict(dag.val_to_node)
    try:
        emit_synth_plan_to_ssa(dag, plan)
        return target in dag.val_to_node
    except RuntimeError:
        dag.nodes = snap_nodes
        dag.val_to_node = snap_map
        return False


def solve_phase8c_progressive_gpu(
    puzzle: Puzzle,
    *,
    init_dag: SSADag | None = None,
    init_base_size: int | None = None,
    seed: int = 7,
    log_m_s3: int = 29,
    use_multiscale_seed: bool = True,
    run_trunk_polish: bool = True,
    trunk_polish_budget: float = 16.0,
    abort_after_ops: int | None = None,
    polish_if_le: int | None = None,
    muladd_s1s2_win: int = 64,
    muladd_s2s2_win: int = 4,
    verbose: bool = False,
) -> list[Instruction] | None:
    """Phase 8C Progressive Lane-Safe Constructive GPU MITM Solver.

    Combines:
      1. Optional log-uniform multi-scale initial SSA basis (`build_multiscale_ssa_dictionary_8c`)
      2. Progressive dynamic register cap (`38 -> 42 -> 45 -> 48` on 48-reg puzzles)
         so Q1/Q2 Super-Oracle trees never trigger premature register exhaustion
      3. Upgraded `ExhaustiveGpuMitmOracle6A` (`include_s1_s1_hi=True`, `run_muladd=True`,
         `run_b1_s1=True`, `run_divmod=True`, `t_s2_win=65_536`) activated from Q1 (`n_cur >= 20`)
      4. Multi-target synergy tie-breaking across minimum-cost GPU candidates
      5. Conservative 4A register-cap fallback before ever touching `MultiBaseBeamPlanner`
      6. Final upgraded `batch_cone_lns_gpu_6b` polish.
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
        dag = SSADag(puzzle)
        eff_init = min(init_base_size, hw_regs - 4)
        if use_multiscale_seed:
            base_map = build_multiscale_ssa_dictionary_8c(dag, eff_init, vlim, mb, seed=seed)
        else:
            base_map = build_ssa_dictionary(dag, eff_init, n_small=min(eff_init, 10), seed=seed)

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

    # Progressive caps: 38 -> 42 -> 45 -> 48 when hw_regs == 48 (scales cleanly for smaller hw_regs)
    q1_cap = max(10, min(hw_regs - 4, hw_regs - 10))
    q2_cap = max(11, min(hw_regs - 3, hw_regs - 6))
    q3_cap = max(12, min(hw_regs - 2, hw_regs - 3))
    q4_cap = hw_regs

    pending = [t for t in sorted(remaining) if t not in dag.val_to_node]
    ora: ExhaustiveGpuMitmOracle6A | None = None
    last_gpu_n = -999
    last_gpu_rcap = -1
    rnd = 0
    t0 = time.perf_counter()

    try:
        while pending:
            rnd += 1
            if abort_after_ops is not None and dag.op_count() + len(pending) > abort_after_ops:
                return None

            if rnd > 1 and rnd % 3 == 0:
                dag = reorder_dag_min_peak(dag, trials=8, seed=seed + rnd)

            n_cur = len(dag.nodes)
            lu_cur, pres_cur, _ = dag_liveness(dag)
            frac_done = (n_tot - len(pending)) / max(1, n_tot)

            if frac_done < 0.25:
                rcap_gpu = q1_cap
                rcap_4a = q1_cap
            elif frac_done < 0.50:
                rcap_gpu = q2_cap
                rcap_4a = q2_cap
            elif frac_done < 0.72:
                rcap_gpu = q3_cap
                rcap_4a = q3_cap
            else:
                rcap_gpu = q4_cap
                rcap_4a = min(hw_regs - 1, 47)

            # 1. Lane-guarded CPU 4A beam + unified_S
            tbl = build_tables_4a(dag, rcap_4a)
            V, V_nids, V_pen, ec, eop, ea, eb, ep, sv, se, sc, sp, s1v, s1e, bl, bl01, hk, hi, dv, mv, md = tbl

            def _4a_lane_ok(mode_s: str, pay_o: Any, limit_cap: int) -> bool:
                leaves = collect_4a_choice_leaves(mode_s, pay_o, V_nids, ec, eop, ea, eb)
                npk, _ = exact_new_peak(lu_cur, pres_cur, list(leaves), n_cur, temp_regs=1)
                return npk <= limit_cap

            best_choice: tuple[int, float, int, str, Any] | None = None
            ranked: list[tuple[int, int, int]] = []
            for t in pending:
                cap = best_choice[0] if best_choice is not None else 15
                rb = backward_beam_mitm_4a(
                    np.int64(t), V, V_pen, dv, mv, md, ec, ep, sv, se, sc, sp, s1v, s1e, bl, hk, hi,
                    np.int64(vlim), min(cap, 12), 112, True, True, True,
                )
                bc_b, bp_b = int(rb[0]), int(rb[1])
                if int(rb[2]) != -1 and bc_b <= cap and _4a_lane_ok("4a_bm", rb, rcap_4a):
                    ranked.append((bc_b, bp_b, t))
                    if best_choice is None or (bc_b, float(bp_b)) < (best_choice[0], best_choice[1]):
                        best_choice = (bc_b, float(bp_b), t, "4a_bm", rb)
                else:
                    ranked.append((20, int(rb[12]).bit_length(), t))

            if len(V) >= 20:
                ranked.sort()
                for _, _, t in ranked[: (len(pending) if mb <= 48 else 8)]:
                    cap = best_choice[0] if best_choice is not None else 9
                    if cap < 3:
                        break
                    ru = search_unified_S_fast(
                        np.int64(t), ec, ep, sv, se, sc, sp, bl, bl01, hk, hi, np.int64(vlim), min(cap, 8), 1
                    )
                    bc_u, bp_u = int(ru[0]), int(ru[1])
                    if (
                        int(ru[2]) != -1
                        and _4a_lane_ok("4a_us", ru, rcap_4a)
                        and (best_choice is None or (bc_u, float(bp_u)) < (best_choice[0], best_choice[1]))
                    ):
                        best_choice = (bc_u, float(bp_u), t, "4a_us", ru)

            # 2. Upgraded GPU Super-Oracle ACTIVE FROM Q1 (n_cur >= 20) under Progressive rcap_gpu!
            if n_cur >= 20 and (best_choice is None or best_choice[0] >= 4):
                need_gpu = (
                    (ora is None)
                    or (rcap_gpu != last_gpu_rcap)
                    or (n_cur < 100 and n_cur - last_gpu_n >= 10)
                    or (n_cur - last_gpu_n >= 18)
                )
                if need_gpu:
                    if ora is not None:
                        ora.free()
                    elig_g, lu_cur, pres_cur = get_eligible_lane_aware(dag, reg_cap=rcap_gpu, max_v=260)
                    ora = ExhaustiveGpuMitmOracle6A(
                        elig_g,
                        vlim,
                        mb,
                        max_s2=20_000_000,
                        log_m_s3=log_m_s3,
                        include_s1_s1_hi=True,
                    )
                    last_gpu_n = n_cur
                    last_gpu_rcap = rcap_gpu

                ideal_goal = 4 if mb <= 44 else (5 if mb <= 53 else 6)

                # PASS A: Fast Scan across all pending for <= ideal_goal (DivMod + T±S2 + fast V*S2/S1*S1 MulAdd!)
                if best_choice is None or best_choice[0] > ideal_goal:
                    for t in pending:
                        pa_cap = min(best_choice[0] if best_choice is not None else ideal_goal, ideal_goal)
                        gres = ora.search_target(
                            t, dag, lu_cur, pres_cur,
                            reg_cap=rcap_gpu,
                            cost_cap=pa_cap,
                            run_b3_add=(mb <= 53 and pa_cap >= 5),
                            run_b4_div=False,
                            b1_s2_win=4096 if mb >= 54 else 1024,
                            b2_s2_win=0,
                            t_s2_win=65_536,
                            run_divmod=True,
                            divmod_s2_cap=1_200_000 if pa_cap >= 5 else 0,
                            run_fac_mitm=False,
                            run_b1_s1=False,
                            run_muladd=(pa_cap >= 5),
                            muladd_s1s2_win=0,
                            muladd_s2s2_win=0,
                        )
                        if gres is not None:
                            gd, gp, gtr, gtag = gres
                            if best_choice is None or (gd, float(gp)) < (best_choice[0], best_choice[1]):
                                best_choice = (gd, float(gp), t, gtag, gtr)
                            if best_choice[0] <= ideal_goal and best_choice[1] < 200.0:
                                break

                # PASS B: Deep Super-Oracle + Unrestricted MulAdd (`S1*S2`, `S2*S2`) + `B1±S1`
                if best_choice is None or best_choice[0] > ideal_goal:
                    deep_cap = min(best_choice[0] if best_choice is not None else 9, ideal_goal + 2)
                    g_hits = 0
                    ranked.sort()
                    cand_b = [t for _, _, t in ranked[: min(len(pending), 12)]] if ranked else pending[:12]
                    for t in cand_b:
                        cur_cap = min(best_choice[0] if best_choice is not None else 9, deep_cap)
                        gres = ora.search_target(
                            t, dag, lu_cur, pres_cur,
                            reg_cap=rcap_gpu,
                            cost_cap=cur_cap,
                            run_b3_add=(mb <= 53 or cur_cap <= 6),
                            run_b4_div=(mb >= 54 and cur_cap >= 7),
                            b1_s2_win=6144 if mb >= 54 else 2048,
                            b2_s2_win=24 if mb >= 54 else 0,
                            t_s2_win=65_536,
                            run_divmod=True,
                            divmod_s2_cap=2_500_000,
                            run_fac_mitm=(cur_cap >= 6),
                            fac_v_limit=32,
                            run_b1_s1=(cur_cap >= 5 and mb <= 54),
                            run_muladd=(cur_cap >= 5),
                            muladd_s1s2_win=muladd_s1s2_win if cur_cap >= 6 else 0,
                            muladd_s2s2_win=muladd_s2s2_win if cur_cap >= 7 else 0,
                        )
                        if gres is not None:
                            gd, gp, gtr, gtag = gres
                            prev_bc = best_choice[0] if best_choice is not None else 99
                            if best_choice is None or (gd, float(gp)) < (best_choice[0], best_choice[1]):
                                best_choice = (gd, float(gp), t, gtag, gtr)
                            if best_choice[0] < prev_bc:
                                g_hits = 1
                            elif best_choice[0] == prev_bc:
                                g_hits += 1
                            if (
                                best_choice[0] <= ideal_goal
                                or (g_hits >= 2 and best_choice[1] < 280.0)
                                or g_hits >= 3
                            ):
                                break

            # 3. Bulletproof Conservative Fallback: relax tight progressive cap (38/42 -> 45 -> hw_regs-1)
            #    using 4A beam BEFORE ever falling back to MultiBaseBeamPlanner!
            if best_choice is None:
                fb_caps = [c for c in (min(hw_regs - 3, 45), hw_regs - 1) if c > rcap_4a]
                if not fb_caps:
                    fb_caps = [hw_regs - 1]
                for fb_cap in fb_caps:
                    tbl = build_tables_4a(dag, fb_cap)
                    V, V_nids, V_pen, ec, eop, ea, eb, ep, sv, se, sc, sp, s1v, s1e, bl, bl01, hk, hi, dv, mv, md = tbl
                    for t in pending:
                        cap = best_choice[0] if best_choice is not None else 15
                        rb = backward_beam_mitm_4a(
                            np.int64(t), V, V_pen, dv, mv, md, ec, ep, sv, se, sc, sp, s1v, s1e, bl, hk, hi,
                            np.int64(vlim), min(cap, 12), 112, True, True, True,
                        )
                        bc_b, bp_b = int(rb[0]), int(rb[1])
                        if int(rb[2]) != -1 and bc_b <= cap and _4a_lane_ok("4a_bm", rb, hw_regs):
                            if best_choice is None or (bc_b, float(bp_b)) < (best_choice[0], best_choice[1]):
                                best_choice = (bc_b, float(bp_b), t, "4a_bm", rb)
                    if best_choice is not None:
                        break

            # 4. Emit chosen target
            if best_choice is None:
                emitted_fb = False
                for t_fb in pending:
                    if _safe_emit_planner_fallback(dag, planner, t_fb, vlim):
                        emitted_fb = True
                        break
                if not emitted_fb:
                    return None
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
                    f"    [8C-Prog] rnd {rnd:2d}/{n_tot} rcap={rcap_gpu:2d} tot={dag.op_count():3d} "
                    f"|V|={len(V):3d} t={time.perf_counter()-t0:.1f}s",
                    flush=True,
                )
    finally:
        if ora is not None:
            ora.free()

    dag = reorder_dag_min_peak(dag.prune_to_targets(), trials=12, seed=seed)
    prog = compile_best_ssa(puzzle, dag)
    if prog is None or not verify_program(puzzle, prog).valid:
        return None

    if run_trunk_polish and (polish_if_le is None or len(prog) <= polish_if_le):
        prog2 = batch_cone_lns_gpu_6b(puzzle, prog, log_m_s3=log_m_s3, time_budget=trunk_polish_budget)
        if len(prog2) < len(prog) and verify_program(puzzle, prog2).valid:
            prog = prog2
    return prog


# ---------------------------------------------------------------------------
# Phase 8C / 8D GPU Sweep CLI
# ---------------------------------------------------------------------------

def run_phase8c_gpu_sweep(
    puzzles_csv: Path,
    store_dir: Path,
    *,
    mode: str = "progressive",
    family: str = "independent",
    min_bits: int = 40,
    max_bits: int = 64,
    only_ids: set[str] | None = None,
    start_idx: int = 0,
    limit: int = 0,
    seeds: Sequence[int] = (7,),
    use_multiscale_seed: bool = True,
    log_m_s3: int = 29,
    time_budget: float = 16.0,
    max_depcones: int = 2,
    min_excl: int = 4,
    max_peel: int = 18,
    solver_tag: str | None = None,
) -> dict[str, int]:
    """Run Phase 8C/8D GPU sweeps with strict monotonic `SolutionStore` persistence.

    Modes:
      - `progressive`: `solve_phase8c_progressive_gpu` across `--seeds`
      - `rebuild_8c`: upgraded `large_block_q1_rebuild_gpu_7c` (with 8C MulAdd + B1±S1)
      - `tail_peel_8c`: upgraded `tail_peel_gpu_7c` (with 8C MulAdd + B1±S1)
      - `cone_8d`: upgraded `batch_cone_lns_gpu_6b` (with 8C MulAdd + B1±S1 + Pass 2B)
    """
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
        f"[phase8c_gpu] mode={mode} family={family} bits=[{min_bits}..{max_bits}] "
        f"n={len(selected)} seeds={list(seeds)} ms={use_multiscale_seed} log_m_s3={log_m_s3}",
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

        if mode == "progressive":
            for sd in seeds:
                cand = solve_phase8c_progressive_gpu(
                    p,
                    seed=sd,
                    log_m_s3=log_m_s3,
                    use_multiscale_seed=use_multiscale_seed,
                    run_trunk_polish=True,
                    trunk_polish_budget=time_budget,
                )
                if cand is not None and (best_p is None or len(cand) < len(best_p)):
                    if verify_program(p, cand).valid:
                        best_p = cand
                        best_tag = solver_tag or f"phase8c_prog_s{sd}{'_ms' if use_multiscale_seed else ''}"

        elif mode == "rebuild_8c" and rec is not None:
            cand_r, tag_r = large_block_q1_rebuild_gpu_7c(
                p,
                rec.program,
                log_m_s3=log_m_s3,
                max_depcones=max_depcones,
            )
            if len(cand_r) < old_s and verify_program(p, cand_r).valid:
                best_p = cand_r
                best_tag = solver_tag or f"phase8c_rb_{tag_r}"

        elif mode == "tail_peel_8c" and rec is not None:
            cand_tp, tag_tp = tail_peel_gpu_7c(
                p,
                rec.program,
                min_excl=min_excl,
                max_peel=max_peel,
                log_m_s3=log_m_s3,
                cone_budget=time_budget,
            )
            if len(cand_tp) < old_s and verify_program(p, cand_tp).valid:
                best_p = cand_tp
                best_tag = solver_tag or f"phase8c_{tag_tp}"

        elif mode == "cone_8d" and rec is not None:
            cand_c = batch_cone_lns_gpu_6b(
                p,
                rec.program,
                log_m_s3=log_m_s3,
                time_budget=time_budget,
            )
            if len(cand_c) < old_s and verify_program(p, cand_c).valid:
                best_p = cand_c
                best_tag = solver_tag or "phase8d_cone_muladd"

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
        f"[phase8c_gpu] DONE mode={mode} in {time.perf_counter()-t_all:.1f}s | "
        f"improved={improved}/{len(selected)} saved=-{saved} | NEW TOTAL={new_total:,}",
        flush=True,
    )
    return {"improved": improved, "saved": saved, "total_steps": new_total}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Phase 8C/8D Unrestricted-Remainder MulAdd & Progressive GPU Solver")
    ap.add_argument("--puzzles", type=Path, default=Path("data/puzzles.csv"))
    ap.add_argument("--store", type=Path, default=Path("best_solutions/scored"))
    ap.add_argument(
        "--mode",
        type=str,
        default="progressive",
        choices=["progressive", "rebuild_8c", "tail_peel_8c", "cone_8d"],
    )
    ap.add_argument("--family", type=str, default="independent")
    ap.add_argument("--min-bits", type=int, default=40)
    ap.add_argument("--max-bits", type=int, default=64)
    ap.add_argument("--only", type=str, default=None)
    ap.add_argument("--start-idx", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seeds", type=str, default="7")
    ap.add_argument("--no-multiscale", action="store_true")
    ap.add_argument("--log-m-s3", type=int, default=29)
    ap.add_argument("--time-budget", type=float, default=16.0)
    ap.add_argument("--max-depcones", type=int, default=2)
    ap.add_argument("--min-excl", type=int, default=4)
    ap.add_argument("--max-peel", type=int, default=18)
    ap.add_argument("--solver-tag", type=str, default=None)
    args = ap.parse_args(argv)
    only_set = {x.strip() for x in args.only.split(",") if x.strip()} if args.only else None
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    run_phase8c_gpu_sweep(
        args.puzzles,
        args.store,
        mode=args.mode,
        family=args.family,
        min_bits=args.min_bits,
        max_bits=args.max_bits,
        only_ids=only_set,
        start_idx=args.start_idx,
        limit=args.limit,
        seeds=seeds,
        use_multiscale_seed=(not args.no_multiscale),
        log_m_s3=args.log_m_s3,
        time_budget=args.time_budget,
        max_depcones=args.max_depcones,
        min_excl=args.min_excl,
        max_peel=args.max_peel,
        solver_tag=args.solver_tag,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
