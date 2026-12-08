"""Phase 7B — Exact Joint Front-End Chain Beam & Target-Rooted Shared-DAG Solver.

Closes two structural gaps uncovered by Phase 7 forensics on `shared` and `mixed` puzzles:
1. Target-Rooted & Multi-Hop `shared` Recovery: ~20% (`10/51`) of ground-truth `shared` puzzles
   use a target itself (e.g., `t[0] = 10,368` on `practice_0024`) or shifted target GCD as the
   shared root, leaving `l1_roots == []`; another ~22.5% of targets on L1-explained puzzles use
   2-hop composite quotients missed by `l2_groups`.
2. Joint Front-End Beam Synthesis (`beam_synthesize_joint_frontend`): jointly synthesizes the
   front-end root/spine set `{L1_roots, mult_spine}` via multi-root beam search instead of greedy
   root-by-root `_synth_value_list_on`, saving front-end ops before Phase B begins.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import math
from pathlib import Path
import time
from typing import Any, Sequence

from src.eda import extract_features
from src.models import Instruction, Puzzle, load_puzzles
from src.solvers.beam_mitm_4a import warmup_numba_4a
from src.solvers.dag_2b import factorize_int
from src.solvers.factor_steiner_7a import extract_shifted_factor_candidates, mine_steiner_product_tree
from src.solvers.gpu_s3_lns_5b import prog_to_dag
from src.solvers.mult_dag_6d import mine_multiplicative_and_relaxed_hubs_6d
from src.solvers.numba_gated_3b import _INT64_SAFE_LIMIT
from src.solvers.ssa_dag import SSADag
from src.solvers.struct_dag_5a import (
    _bin_chain_steps,
    _extract_empirical_hubs,
    _extract_empirical_spine,
    mine_structured_blueprint_v2,
    solve_structured_v2,
)
from src.store import SolutionStore
from src.verifier import verify_program


def mine_target_rooted_shared_blueprint(
    puzzle: Puzzle,
    *,
    fac_cache: dict[int, tuple[int, ...]] | None = None,
) -> dict[str, Any]:
    """Augment `mine_structured_blueprint_v2` with target-rooted shared backbones and 2-hop
    composite quotient hubs for unexplained targets.
    """
    if fac_cache is None:
        fac_cache = {}
    bp = dict(mine_structured_blueprint_v2(puzzle, fac_cache=fac_cache))
    ts = sorted(set(puzzle.remaining_targets))
    if len(ts) < 3:
        bp["target_roots"] = []
        bp["shifted_parents"] = []
        bp["twohop_hubs"] = []
        return bp

    vlim = puzzle.value_limit
    tset = set(ts)
    l1_roots: list[int] = list(bp.get("l1_roots", []))
    l2_prods: list[int] = list(bp.get("l2_prods", []))

    # 1. Target-rooted, shifted target-parent (`tj = q * (ti + d0) + d1`), & pairwise target-GCD backbones
    root_votes: Counter[int] = Counter()
    shifted_parent_votes: Counter[int] = Counter()
    for i, ti in enumerate(ts):
        if ti < 64:
            continue
        sup = 0
        for j in range(i + 1, len(ts)):
            tj = ts[j]
            if tj % ti == 0:
                q = tj // ti
                fac = factorize_int(q, fac_cache)
                if q <= 8192 or (fac and max(fac) <= 500):
                    sup += 2
            else:
                q = (2 * tj + ti) // (2 * ti)
                if 2 <= q <= 8192:
                    err = tj - q * ti
                    if abs(err) <= min(8_192, max(64, ti // 80)):
                        sup += 1
                    # Shifted target-parent recovery: tj = q * (ti + d0) + d1 (catches practice_0001 t[23]+6!)
                    if q >= 3:
                        d0 = (2 * err + q) // (2 * q) if err >= 0 else -((2 * (-err) + q) // (2 * q))
                        d1 = err - q * d0
                        if 1 <= abs(d0) <= 64 and abs(d1) <= min(256, max(16, q // 2)):
                            parent_v = ti + d0
                            if 64 <= parent_v <= vlim and parent_v not in tset:
                                fac_q = factorize_int(q, fac_cache)
                                if q <= 512 or (fac_q and max(fac_q) <= 256):
                                    w = 3 if d1 == 0 else (2 if abs(d1) <= 32 else 1)
                                    shifted_parent_votes[parent_v] += parent_v.bit_length() * w
        if sup >= 2:
            root_votes[ti] += sup * ti.bit_length()

    shifted_parents: list[int] = []
    for pv, sc in shifted_parent_votes.most_common(12):
        if sc < 24 or pv in l1_roots or pv in l2_prods:
            continue
        if any(abs(pv - x) <= 2 for x in shifted_parents):
            continue
        shifted_parents.append(pv)
        if len(shifted_parents) >= 4:
            break

    # Pairwise exact target GCDs (including GCDs that equal a target!)
    gcd_sup: dict[int, set[int]] = defaultdict(set)
    for i in range(len(ts)):
        ti = ts[i]
        if ti < 128:
            continue
        for j in range(i + 1, len(ts)):
            g = math.gcd(ti, ts[j])
            if 128 <= g <= vlim:
                gcd_sup[g].add(i)
                gcd_sup[g].add(j)
    for g, idxs in gcd_sup.items():
        if len(idxs) >= 3:
            root_votes[g] += len(idxs) * g.bit_length() * 2

    target_roots: list[int] = []
    for rv, _ in root_votes.most_common(12):
        if rv in l1_roots or rv in l2_prods:
            continue
        if any(
            abs(rv - x) <= 2 or (rv > x and rv % x == 0 and rv // x <= 4) or (x > rv and x % rv == 0 and x // rv <= 4)
            for x in target_roots
        ):
            continue
        target_roots.append(rv)
        if len(target_roots) >= 5:
            break

    # 2. 2-hop composite quotient hubs for unexplained targets on L1-explained puzzles
    expl: set[int] = set()
    for grp in bp.get("l2_groups", {}).values():
        expl.update(grp)
    unexpl = [t for t in ts if t not in expl]
    twohop_votes: Counter[int] = Counter()
    bases = sorted(set(l1_roots) | set(l2_prods) | set(target_roots))
    if unexpl and bases:
        q_list: list[tuple[int, int]] = []
        for t in unexpl:
            for b in bases:
                if b < 64 or b >= t:
                    continue
                q = (2 * t + b) // (2 * b)
                if 2 <= q <= 10**9:
                    rem = abs(t - q * b)
                    if rem <= min(12_000, max(128, b // 25)):
                        q_list.append((q, t))
                        if 16 <= q <= 250_000:
                            twohop_votes[q] += q.bit_length()
        # Shared GCD across unexplained quotients
        for i in range(len(q_list)):
            qi = q_list[i][0]
            for j in range(i + 1, len(q_list)):
                if q_list[i][1] == q_list[j][1]:
                    continue
                gq = math.gcd(qi, q_list[j][0])
                if 32 <= gq <= 500_000 and gq not in tset:
                    twohop_votes[gq] += gq.bit_length() * 2

    twohop_hubs: list[int] = []
    for hv, sc in twohop_votes.most_common(20):
        if sc < 16 or hv > vlim or hv in tset:
            continue
        if any(abs(hv - x) <= 2 for x in twohop_hubs):
            continue
        twohop_hubs.append(hv)
        if len(twohop_hubs) >= 6:
            break

    bp["target_roots"] = target_roots
    bp["shifted_parents"] = shifted_parents
    bp["twohop_hubs"] = twohop_hubs
    return bp


def _min_chain_est(target: int, vals: Sequence[int]) -> int:
    """Fast admissible-style lower bound on ops needed to build `target` from `vals`."""
    if target in vals:
        return 0
    # Check 1-op exact hit
    vset = set(vals)
    for a in vals:
        if target - a in vset or a - target in vset:
            return 1
        if a >= 2 and target % a == 0 and (target // a) in vset:
            return 1
        if target >= 2 and a > target and a % target == 0 and (a // target) in vset:
            return 1
    # Estimate remaining steps via nearest smaller/larger value and exact divisor / doubling gap
    best = target.bit_length() + 1
    for a in vals:
        if a < 1:
            continue
        if a < target:
            ratio_bits = (target // a).bit_length() - 1
            diff = target - (a << ratio_bits)
            est = max(2, ratio_bits + (1 if diff > 0 else 0))
            if a >= 2 and target % a == 0:
                q = target // a
                est_div = 1 + max(1, (q.bit_length() + 1) // 2)
                if est_div < est:
                    est = est_div
            if est < best:
                best = est
        else:
            d = a - target
            if d in vset:
                return 1
            est = 2 + (d.bit_length() // 4)
            if est < best:
                best = est
    return best


def beam_synthesize_joint_frontend(
    puzzle: Puzzle,
    required_values: Sequence[int],
    *,
    beam_width: int = 24,
    max_steps: int = 26,
) -> SSADag:
    """Synthesize a compact joint front-end `SSADag` covering `required_values` via multi-root beam search."""
    vlim = puzzle.value_limit
    starts_set = set(puzzle.starting_values)
    # Preserve priority order of `required_values` (L1 roots / target_roots FIRST, never drop largest root!)
    req: list[int] = []
    seen_r: set[int] = set()
    for v in required_values:
        if 1 <= v <= vlim and v not in starts_set and v not in seen_r:
            seen_r.add(v)
            req.append(v)
    dag0 = SSADag(puzzle)
    if not req:
        return dag0

    # Cap joint beam targets to top 8 highest-priority front-end values so search stays fast
    req_set = set(req[:8])

    # Precompute binary-chain prefixes for every required value (super high-value transition guide!)
    prefixes: set[int] = {1, 2}
    prefix_owner: dict[int, set[int]] = defaultdict(set)
    for r in req_set:
        for stp in _bin_chain_steps(r):
            if 1 <= stp <= vlim:
                prefixes.add(stp)
                prefix_owner[stp].add(r)

    init_vals = tuple(sorted(set(puzzle.starting_values)))
    # State: (vals_tuple, ops_tuple) where each op is (op_str, val_a, val_b, res_val)
    beam: list[tuple[tuple[int, ...], tuple[tuple[str, int, int, int], ...]]] = [(init_vals, ())]
    best_complete: tuple[tuple[int, ...], tuple[tuple[str, int, int, int], ...]] | None = None
    best_partial: tuple[int, tuple[int, ...], tuple[tuple[str, int, int, int], ...]] = (
        10**9,
        init_vals,
        (),
    )

    for step in range(1, max_steps + 1):
        if best_complete is not None and step >= len(best_complete[1]):
            break
        next_cands: list[tuple[tuple[int, int, int], tuple[int, ...], tuple[tuple[str, int, int, int], ...]]] = []
        seen_states: set[tuple[int, ...]] = set()

        for vals, ops in beam:
            vset = set(vals)
            rem_req = [r for r in req_set if r not in vset]
            if not rem_req:
                if best_complete is None or len(ops) < len(best_complete[1]):
                    best_complete = (vals, ops)
                continue

            # Collect candidate 1-op transitions from `vals`
            cand_ops: dict[int, tuple[int, str, int, int]] = {}

            def _reg_cand(res: int, op_s: str, va: int, vb: int) -> None:
                if res < 1 or res > vlim or res in vset:
                    return
                # Priority score (higher is better): exact hit > shared prefix > binary prefix > scale match
                prio = 0
                if res in req_set:
                    prio += 1000
                elif res in prefixes:
                    prio += 200 + 80 * len(prefix_owner[res])
                else:
                    # Check if res is 1-op away from any remaining required value
                    for r in rem_req:
                        if (r - res) in vset or (res - r) in vset:
                            prio += 140
                        elif res >= 2 and r % res == 0:
                            q = r // res
                            if q in vset:
                                prio += 160
                            elif q <= 64:
                                prio += 70
                            elif res >= 8:
                                prio += 45
                        elif res > 1 and r > res and abs(r - 2 * res) <= max(4, res // 16):
                            prio += 40
                    if res <= 32:
                        prio += 15
                if prio > 0 and (res not in cand_ops or prio > cand_ops[res][0]):
                    cand_ops[res] = (prio, op_s, va, vb)

            n_v = len(vals)
            # Always allow 1 = a / a if 1 not yet present
            if 1 not in vset and n_v > 0:
                _reg_cand(1, "/", vals[0], vals[0])
            for i in range(n_v):
                va = vals[i]
                for j in range(i, n_v):
                    vb = vals[j]
                    _reg_cand(va + vb, "+", va, vb)
                    if vb > va:
                        _reg_cand(vb - va, "-", vb, va)
                    if va >= 2 and vb >= 2 and va * vb <= vlim:
                        _reg_cand(va * vb, "*", va, vb)
                    if va >= 2 and vb > va and vb % va == 0:
                        _reg_cand(vb // va, "/", vb, va)

            # Expand top-10 candidate transitions per beam state
            top_trans = sorted(cand_ops.items(), key=lambda kv: (-kv[1][0], kv[0]))[:10]
            for res, (_, op_s, va, vb) in top_trans:
                new_vals = tuple(sorted(vset | {res}))
                if new_vals in seen_states:
                    continue
                seen_states.add(new_vals)
                new_ops = ops + ((op_s, va, vb, res),)
                new_rem = [r for r in req_set if r not in new_vals]
                if not new_rem:
                    if best_complete is None or len(new_ops) < len(best_complete[1]):
                        best_complete = (new_vals, new_ops)
                    continue
                # Joint heuristic: ops_so_far + sum of remaining estimates (discounted slightly for sharing)
                rem_est = sum(_min_chain_est(r, new_vals) for r in new_rem)
                h_score = (step + rem_est, len(new_rem), -sum(1 for x in new_vals if x in prefixes))
                next_cands.append((h_score, new_vals, new_ops))
                if step + rem_est < best_partial[0]:
                    best_partial = (step + rem_est, new_vals, new_ops)

        if not next_cands:
            break
        next_cands.sort(key=lambda row: row[0])
        beam = [(v, o) for _, v, o in next_cands[:beam_width]]

    chosen_ops = best_complete[1] if best_complete is not None else best_partial[2]
    dag = SSADag(puzzle)
    for op_s, va, vb, _ in chosen_ops:
        if va in dag.val_to_node and vb in dag.val_to_node:
            dag.add_op(op_s, dag.val_to_node[va], dag.val_to_node[vb])
    return dag


def polish_shared_joint_7b(
    puzzle: Puzzle,
    init_prog: Sequence[Instruction] | None = None,
    *,
    fac_cache: dict[int, tuple[int, ...]] | None = None,
    beam_width: int = 24,
    ruin_iters: int = 10,
    lns_time_cap: float = 18.0,
) -> tuple[list[Instruction] | None, str]:
    """Track 7B Joint Front-End Beam & Target-Rooted Shared-DAG solver.

    Strictly monotonic against `init_prog` when provided.
    """
    best_prog: list[Instruction] | None = list(init_prog) if init_prog is not None else None
    best_tag = "init"

    if (
        not puzzle.remaining_targets
        or puzzle.value_limit > _INT64_SAFE_LIMIT
        or puzzle.registers < 12
    ):
        return ([] if not puzzle.remaining_targets else best_prog), "skip"

    if fac_cache is None:
        fac_cache = {}

    bp = mine_target_rooted_shared_blueprint(puzzle, fac_cache=fac_cache)
    l1_roots: list[int] = list(bp.get("l1_roots", []))
    l2_prods: list[int] = list(bp.get("l2_prods", []))
    mult_spine: list[int] = list(bp.get("mult_spine", []))
    target_roots: list[int] = list(bp.get("target_roots", []))
    shifted_parents: list[int] = list(bp.get("shifted_parents", []))
    twohop_hubs: list[int] = list(bp.get("twohop_hubs", []))
    targets_set = set(puzzle.remaining_targets)

    # Fuse Track 7A Steiner composite hubs + Track 6D smooth-factor/relaxed hubs on NO_L1 or sparse-L2 puzzles!
    steiner_fe: list[int] = []
    m6d_hubs: list[int] = []
    m6d_spine: list[int] = []
    if not l1_roots or len(bp.get("l2_groups", {})) < 2:
        ext_7a = extract_shifted_factor_candidates(puzzle, fac_cache=fac_cache, max_per_target=1)
        if len(ext_7a) >= 4:
            ms_list = [cands[0][2] for _, cands in ext_7a]
            merges_7a, _ = mine_steiner_product_tree(ms_list, puzzle.value_limit, max_merges=24)
            for prod, _, _, sup in sorted(merges_7a, key=lambda m: (-m[3], -m[0].bit_length())):
                if sup >= 3 and 24 <= prod <= 500_000 and prod not in steiner_fe:
                    steiner_fe.append(prod)
                    if len(steiner_fe) >= 4:
                        break
        m6d_hubs, m6d_spine = mine_multiplicative_and_relaxed_hubs_6d(
            puzzle, fac_cache=fac_cache, max_hubs=6, max_spine=6
        )

    # Build joint front-end target list in priority order
    fe_targets: list[int] = []
    if l1_roots:
        fe_targets.extend(l1_roots[:4])
        fe_targets.extend([x for x in mult_spine[:4] if x not in fe_targets])
        fe_targets.extend([x for x in steiner_fe[:2] if x not in fe_targets])
    else:
        fe_targets.extend(target_roots[:3])
        fe_targets.extend([x for x in steiner_fe if x not in fe_targets][:3])
        fe_targets.extend([x for x in m6d_spine[:3] if x not in fe_targets])
        fe_targets.extend([x for x in mult_spine[:3] if x not in fe_targets])

    best_dag = prog_to_dag(puzzle, best_prog).prune_to_targets() if best_prog is not None else None

    def _try(prog: list[Instruction] | None, dag: SSADag | None, tag: str) -> None:
        nonlocal best_prog, best_dag, best_tag
        if prog is None:
            return
        if best_prog is not None and len(prog) >= len(best_prog):
            return
        if verify_program(puzzle, prog).valid:
            best_prog = prog
            best_dag = dag
            best_tag = tag

    # Candidate 1: Joint Front-End Beam DAG + L2 materialization -> Phase B completion!
    if fe_targets:
        fe_dag = beam_synthesize_joint_frontend(puzzle, fe_targets, beam_width=beam_width, max_steps=26)
        # Materialize L2 products & scaled hubs available in 1 op on top of joint front-end
        vlim = puzzle.value_limit
        for pr in l2_prods:
            if pr in fe_dag.val_to_node or pr > vlim:
                continue
            for r in l1_roots:
                if r in fe_dag.val_to_node and pr % r == 0 and (pr // r) in fe_dag.val_to_node:
                    fe_dag.add_op("*", fe_dag.val_to_node[r], fe_dag.val_to_node[pr // r])
                    break
        for h_val, pr, g in bp.get("scaled_hubs", []):
            if h_val not in fe_dag.val_to_node and h_val <= vlim:
                if pr in fe_dag.val_to_node and g in fe_dag.val_to_node:
                    fe_dag.add_op("*", fe_dag.val_to_node[pr], fe_dag.val_to_node[g])

        if fe_dag.op_count() > 0:
            orders: list[tuple[str, int]] = [("cheapest", 7), ("random_tie", 19)]
            if bp.get("l2_groups"):
                orders.append(("l2_grouped", 37))
            for ord_m, sd in orders:
                pr_out, dg_out = solve_structured_v2(
                    puzzle,
                    blueprint=bp,
                    init_dag=fe_dag,
                    keep_init_dag_unpruned=True,
                    phase_b_order=ord_m,
                    lns_passes=2,
                    do_deep_lns=True,
                    ruin_iters=ruin_iters // 2,
                    lns_time_cap=lns_time_cap * 0.65,
                    seed=sd,
                    fac_cache=fac_cache,
                    return_dag=True,
                )
                _try(pr_out, dg_out, f"jfe_{ord_m[:3]}")

    # Candidate 2: Target-rooted, shifted-parent, 2-hop & Steiner/6D hubs via cap=3/4 extra_hubs!
    comb_hubs: list[int] = []
    seen_ch: set[int] = set()
    for h in target_roots + shifted_parents + twohop_hubs + steiner_fe + m6d_hubs:
        if 1 <= h <= puzzle.value_limit and h not in seen_ch:
            seen_ch.add(h)
            comb_hubs.append(h)
            if len(comb_hubs) >= 10:
                break
    if comb_hubs:
        fe_mode = "master_chain_trim" if bp.get("master_root") is not None else "joint"
        cap_tr = 4 if (not l1_roots and (shifted_parents or target_roots)) else 3
        for ord_m, sd in (("cheapest", 13), ("random_tie", 43)):
            pr_out, dg_out = solve_structured_v2(
                puzzle,
                blueprint=bp,
                extra_hubs=comb_hubs,
                extra_hubs_cost_cap=cap_tr,
                frontend_mode=fe_mode,
                phase_b_order=ord_m,
                prebuild_l2=True,
                prebuild_hubs=True,
                lns_passes=2,
                do_deep_lns=True,
                ruin_iters=ruin_iters // 2,
                lns_time_cap=lns_time_cap * 0.65,
                seed=sd,
                fac_cache=fac_cache,
                return_dag=True,
            )
            _try(pr_out, dg_out, f"tr2h_{ord_m[:3]}")

    # Candidate 3: Final deep polish with empirical spine & hub re-bootstrapping if improved
    if best_dag is not None and best_tag != "init":
        emp_sp = _extract_empirical_spine(best_dag, targets_set, l1_roots, max_nodes=8)
        emp_hb = _extract_empirical_hubs(best_dag, targets_set, l1_roots, l2_prods, max_hubs=6)
        pr_p, dg_p = solve_structured_v2(
            puzzle,
            blueprint=bp,
            override_spine=emp_sp,
            extra_hubs=emp_hb,
            extra_hubs_cost_cap=3,
            init_dag=best_dag,
            lns_passes=3,
            do_deep_lns=True,
            ruin_iters=ruin_iters,
            us_wr_lns=1,
            lns_time_cap=lns_time_cap,
            fac_cache=fac_cache,
            return_dag=True,
        )
        _try(pr_p, dg_p, f"{best_tag}+pol7b")

    return best_prog, best_tag


def extract_shared_core_dag(
    puzzle: Puzzle,
    dag: SSADag,
    *,
    min_fanout: int = 3,
    max_ops: int = 44,
) -> SSADag:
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


def core_reboot_structured_7b(
    puzzle: Puzzle,
    init_prog: Sequence[Instruction],
    *,
    fac_cache: dict[int, tuple[int, ...]] | None = None,
    ruin_iters: int = 10,
    lns_time_cap: float = 14.0,
    max_rounds: int = 1,
) -> tuple[list[Instruction], str]:
    """Iterated High-Fanout Shared-Core Reboot for structured puzzles.

    Preserves the proven `fanout >= k` shared skeleton directly from the current best DAG
    (avoiding greedy front-end re-synthesis losses), discards all bloated `fanout == 1..2`
    per-target trees, and rebuilds every target jointly via `solve_structured_v2` + deep
    ruin-and-recreate. Repeats up to `max_rounds` times while strict improvements are found.
    Strictly monotonic via `verify_program`.
    """
    best_prog = list(init_prog)
    best_tag = "init"
    if (
        not puzzle.remaining_targets
        or puzzle.value_limit > _INT64_SAFE_LIMIT
        or puzzle.registers < 12
        or not best_prog
    ):
        return ([] if not puzzle.remaining_targets else best_prog), "skip"

    if fac_cache is None:
        fac_cache = {}
    best_dag = prog_to_dag(puzzle, best_prog).prune_to_targets()
    if best_dag.op_count() < 14:
        return best_prog, "skip"

    bp = mine_structured_blueprint_v2(puzzle, fac_cache=fac_cache)
    targets_set = set(puzzle.remaining_targets)
    l1_roots = list(bp.get("l1_roots", []))
    l2_prods = list(bp.get("l2_prods", []))

    def _try(prog: list[Instruction] | None, dag: SSADag | None, tag: str) -> bool:
        nonlocal best_prog, best_dag, best_tag
        if prog is None or dag is None or len(prog) >= len(best_prog):
            return False
        if verify_program(puzzle, prog).valid:
            best_prog = prog
            best_dag = dag
            best_tag = tag
            return True
        return False

    seen_cores: set[frozenset[int]] = set()
    for rnd in range(max(1, max_rounds)):
        dag0 = best_dag
        ops_start = len(best_prog)
        seed_off = rnd * 31
        core_specs = [(3, 44, "core3"), (2, 54, "core2")]
        for min_f, cap_ops, ctag in core_specs:
            core = extract_shared_core_dag(
                puzzle, dag0, min_fanout=min_f, max_ops=min(cap_ops, max(4, dag0.op_count() - 5))
            )
            if core.op_count() < 2 or core.op_count() >= dag0.op_count() - 4:
                continue
            sig = frozenset(core.val_to_node.keys())
            if sig in seen_cores:
                continue
            seen_cores.add(sig)
            orders: list[tuple[str, int]] = (
                [("cheapest", 7 + seed_off), ("random_tie", 19 + seed_off), ("random_tie", 43 + seed_off)]
                if ctag == "core3"
                else [("cheapest", 11 + seed_off), ("random_tie", 29 + seed_off)]
            )
            if ctag == "core3" and bp.get("l2_groups"):
                orders.append(("l2_grouped", 37 + seed_off))
            for ord_m, sd in orders:
                pr, dg = solve_structured_v2(
                    puzzle,
                    blueprint=bp,
                    init_dag=core,
                    keep_init_dag_unpruned=True,
                    phase_b_order=ord_m,
                    lns_passes=2,
                    do_deep_lns=True,
                    ruin_iters=max(4, ruin_iters // 2),
                    lns_time_cap=lns_time_cap * 0.7,
                    seed=sd,
                    fac_cache=fac_cache,
                    return_dag=True,
                )
                _try(pr, dg, f"{ctag}_{ord_m[:3]}_s{sd}")

        if len(best_prog) >= ops_start:
            break

        # Deep polish after each strictly improving round before extracting the next round's core
        emp_sp = _extract_empirical_spine(best_dag, targets_set, l1_roots, max_nodes=8)
        emp_hb = _extract_empirical_hubs(best_dag, targets_set, l1_roots, l2_prods, max_hubs=6)
        pr_p, dg_p = solve_structured_v2(
            puzzle,
            blueprint=bp,
            override_spine=emp_sp,
            extra_hubs=emp_hb,
            extra_hubs_cost_cap=3,
            init_dag=best_dag,
            lns_passes=3,
            do_deep_lns=True,
            ruin_iters=ruin_iters,
            us_wr_lns=1,
            lns_time_cap=lns_time_cap,
            seed=7 + seed_off,
            fac_cache=fac_cache,
            return_dag=True,
        )
        _try(pr_p, dg_p, f"{best_tag}+pol7b")

    return best_prog, best_tag


def _worker_7b(args: tuple[Puzzle, list[Instruction], int, int, float, str, int]) -> tuple[str, int, list[Instruction] | None, str, float]:
    puzzle, init_prog, beam_width, ruin_iters, lns_time_cap, mode, max_rounds = args
    t0 = time.perf_counter()
    if mode == "core_reboot":
        new_prog, tag = core_reboot_structured_7b(
            puzzle, init_prog, ruin_iters=ruin_iters, lns_time_cap=lns_time_cap, max_rounds=max_rounds
        )
    else:
        new_prog, tag = polish_shared_joint_7b(
            puzzle, init_prog, beam_width=beam_width, ruin_iters=ruin_iters, lns_time_cap=lns_time_cap
        )
    return puzzle.id, len(init_prog), new_prog, tag, time.perf_counter() - t0


def run_phase7b_cpu_sweep(
    puzzles_csv: Path,
    store_dir: Path,
    *,
    mode: str = "joint",
    family: str = "shared_dag",
    no_l1_only: bool = False,
    min_bits: int = 10,
    max_bits: int = 64,
    only_ids: set[str] | None = None,
    start_idx: int = 0,
    limit: int = 0,
    workers: int = 6,
    beam_width: int = 24,
    ruin_iters: int = 10,
    lns_time_cap: float = 18.0,
    max_rounds: int = 1,
) -> dict[str, int]:
    all_puzzles = load_puzzles(puzzles_csv)
    by_id = {p.id: p for p in all_puzzles}
    store = SolutionStore(store_dir)

    selected: list[Puzzle] = []
    for p in all_puzzles:
        if only_ids is not None:
            if p.id in only_ids:
                selected.append(p)
            continue
        if not p.remaining_targets:
            continue
        fam = extract_features(p).inferred_family
        if fam in ("tiny", "independent"):
            continue
        if family != "all" and family != "structured" and fam != family:
            continue
        mb = max(t.bit_length() for t in p.remaining_targets)
        if mb < min_bits or mb > max_bits:
            continue
        if no_l1_only and mine_structured_blueprint_v2(p)["l1_roots"]:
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

    tasks = [
        (p, store.get(p.id).program, beam_width, ruin_iters, lns_time_cap, mode, max_rounds)
        for p in selected
        if store.get(p.id) is not None
    ]
    print(
        f"[phase7b_{mode}] family={family} bits=[{min_bits}..{max_bits}] n={len(tasks)} "
        f"workers={workers} bw={beam_width} rounds={max_rounds}",
        flush=True,
    )
    t_all = time.perf_counter()
    improved = 0
    saved = 0
    done = 0

    def _handle(pid: str, old_s: int, new_prog: list[Instruction] | None, tag: str, dt: float) -> None:
        nonlocal improved, saved, done
        done += 1
        if new_prog is not None and len(new_prog) < old_s:
            ur = store.update(by_id[pid], new_prog, solver=f"phase7b_{tag}")
            if ur.status in ("improved", "added"):
                d = old_s - len(new_prog)
                improved += 1
                saved += d
                print(
                    f"[{done:4d}/{len(tasks)}] {pid}: {old_s:3d} -> {len(new_prog):3d} (-{d:2d}) "
                    f"| {dt:4.1f}s | {tag} | cum=-{saved}",
                    flush=True,
                )
                return
        if done % 20 == 0 or done == len(tasks):
            el = time.perf_counter() - t_all
            eta = (len(tasks) - done) / max(done / max(el, 1e-6), 1e-6)
            print(
                f"[{done:4d}/{len(tasks)}] progress | imp={improved} cum_saved=-{saved} "
                f"| elapsed={el:.0f}s eta={eta:.0f}s",
                flush=True,
            )

    if workers <= 1:
        warmup_numba_4a()
        for t in tasks:
            _handle(*_worker_7b(t))
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=warmup_numba_4a) as ex:
            futs = [ex.submit(_worker_7b, t) for t in tasks]
            for fut in as_completed(futs):
                _handle(*fut.result())

    new_total = int(store.summary(all_puzzles)["total_steps"])
    print(
        f"[phase7b_{mode}] DONE in {time.perf_counter()-t_all:.1f}s | "
        f"improved={improved}/{len(tasks)} saved=-{saved} | NEW TOTAL={new_total:,}",
        flush=True,
    )
    return {"improved": improved, "saved": saved, "total_steps": new_total}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Phase 7B Joint Front-End Beam & Target-Rooted Shared-DAG Solver")
    ap.add_argument("--puzzles", type=Path, default=Path("data/puzzles.csv"))
    ap.add_argument("--store", type=Path, default=Path("best_solutions/scored"))
    ap.add_argument("--mode", type=str, default="joint", choices=["joint", "core_reboot"])
    ap.add_argument("--family", type=str, default="shared_dag")
    ap.add_argument("--no-l1-only", action="store_true")
    ap.add_argument("--min-bits", type=int, default=10)
    ap.add_argument("--max-bits", type=int, default=64)
    ap.add_argument("--only", type=str, default=None)
    ap.add_argument("--start-idx", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--beam-width", type=int, default=24)
    ap.add_argument("--ruin-iters", type=int, default=10)
    ap.add_argument("--lns-time-cap", type=float, default=18.0)
    ap.add_argument("--max-rounds", type=int, default=1)
    args = ap.parse_args(argv)
    only_set = {x.strip() for x in args.only.split(",") if x.strip()} if args.only else None
    run_phase7b_cpu_sweep(
        args.puzzles,
        args.store,
        mode=args.mode,
        family=args.family,
        no_l1_only=args.no_l1_only,
        min_bits=args.min_bits,
        max_bits=args.max_bits,
        only_ids=only_set,
        start_idx=args.start_idx,
        limit=args.limit,
        workers=args.workers,
        beam_width=args.beam_width,
        ruin_iters=args.ruin_iters,
        lns_time_cap=args.lns_time_cap,
        max_rounds=args.max_rounds,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
