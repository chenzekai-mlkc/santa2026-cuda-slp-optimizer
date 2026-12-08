"""Phase 7A — Prime-Power & Composite Factor-Lattice Steiner-DAG Solver.

Forensic analysis of `practice_puzzles.csv` and all 1,000 scored puzzles revealed:
1. 386 / 742 (52.0%, 43,457 ops) structured scored puzzles have NO_L1 blueprint coverage
   (`149/242` multiplicative, `198/332` mixed_dag, `39/168` shared_dag).
2. 97.4% (148/152) of large ground-truth `multiplicative` targets are 10,000-smooth after a
   tiny legal shift `v = t + s <= value_limit`.
3. `struct_dag_5a`'s `cap=2` `extra_hubs` gate drops ~75% of deep composite hubs.

This module directly models smooth shifted targets over their prime-power / start-absorbed
factor lattice, runs bottom-up Steiner pair-merging to discover globally shared multi-layer
composite products, materializes only MDL-profitable atoms and hubs into an unpruned prefix
`SSADag`, and hands off residual targets to `solve_structured_v2` (and optional deep LNS).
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
from src.solvers.gpu_s3_lns_5b import prog_to_dag
from src.solvers.numba_gated_3b import _INT64_SAFE_LIMIT
from src.solvers.ssa_dag import SSADag
from src.solvers.struct_dag_5a import (
    _extract_empirical_hubs,
    _extract_empirical_spine,
    mine_structured_blueprint_v2,
    solve_structured_v2,
)
from src.store import SolutionStore
from src.verifier import verify_program


def _build_legal_shifts(starts: Sequence[int], max_shifts: int = 25) -> list[int]:
    """Generate 0-op and 1-op small shifts from starting values plus tiny integer offsets."""
    sh_set: set[int] = {0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6, 8, -8}
    for s in starts:
        sh_set.add(s)
        sh_set.add(-s)
        for s2 in starts:
            for v in (s + s2, s - s2, s2 - s, s * s2):
                if 1 <= v <= 250:
                    sh_set.add(v)
                    sh_set.add(-v)
    return sorted(sh_set, key=lambda x: (abs(x), x))[:max_shifts]


def extract_shifted_factor_candidates(
    puzzle: Puzzle,
    *,
    fac_cache: dict[int, tuple[int, ...]] | None = None,
    max_per_target: int = 3,
    smooth_cap: int = 50_000,
) -> list[tuple[int, list[tuple[int, int, Counter[int]]]]]:
    """For each remaining target `t`, return up to `max_per_target` smoothest legal shifted
    representations `(shift, v, prime_multiset)` with `2 <= v = t + shift <= value_limit`
    and `max(prime_multiset) <= smooth_cap`.
    """
    if fac_cache is None:
        fac_cache = {}
    vlim = puzzle.value_limit
    shifts = _build_legal_shifts(puzzle.starting_values, max_shifts=25)
    out: list[tuple[int, list[tuple[int, int, Counter[int]]]]] = []

    for t in sorted(set(puzzle.remaining_targets)):
        t_shifts = shifts[:9] if t.bit_length() > 56 else shifts
        cands: list[tuple[tuple[int, int, int], int, int, Counter[int]]] = []
        for sh in t_shifts:
            v = t + sh
            if v < 2 or v > vlim:
                continue
            fac = factorize_int(v, fac_cache)
            if not fac:
                continue
            mx = max(fac)
            if mx > smooth_cap:
                continue
            # Prefer fewer distinct large primes, smaller max prime, smaller |sh|
            cnt = Counter(fac)
            n_big = sum(1 for pr in cnt if pr > 32)
            sc = (mx.bit_length(), n_big, abs(sh) + len(fac))
            cands.append((sc, sh, v, cnt))
            if mx <= 64 and abs(sh) <= 16 and len(cands) >= max_per_target:
                break
        if cands:
            cands.sort(key=lambda row: row[0])
            out.append((t, [(sh, v, cnt) for _, sh, v, cnt in cands[:max_per_target]]))
    return out


def select_coherent_smooth_entries(
    extracted: Sequence[tuple[int, list[tuple[int, int, Counter[int]]]]],
) -> list[tuple[int, int, int, Counter[int]]]:
    """Select one shifted factorization per target maximizing global prime & factor-pair sharing.

    `extract_shifted_factor_candidates(..., max_per_target=3)` produces up to 3 smooth
    representations per target; choosing coherently across targets unlocks deeper Steiner merges
    than picking each target's locally smoothest shift in isolation.
    """
    if not extracted:
        return []
    prime_sup: Counter[int] = Counter()
    pair_sup: Counter[tuple[int, int]] = Counter()
    for _, cands in extracted:
        seen_p: set[int] = set()
        seen_pair: set[tuple[int, int]] = set()
        for _, _, cnt in cands:
            items = sorted(cnt.items())
            for p, c in items:
                seen_p.add(p)
                if c >= 2:
                    seen_pair.add((p, p))
            for i in range(len(items)):
                pi = items[i][0]
                for j in range(i + 1, len(items)):
                    seen_pair.add((pi, items[j][0]))
        for p in seen_p:
            prime_sup[p] += 1
        for pr in seen_pair:
            pair_sup[pr] += 1

    chosen: list[tuple[int, int, int, Counter[int]]] = []
    for t, cands in extracted:
        best_row = cands[0]
        best_sc = (-10**9, -10**9)
        for sh, v, cnt in cands:
            items = sorted(cnt.items())
            shared_pairs = 0
            for i, (p, c) in enumerate(items):
                if c >= 2 and pair_sup[(p, p)] >= 2:
                    shared_pairs += pair_sup[(p, p)] * min(p.bit_length(), 10)
                for j in range(i + 1, len(items)):
                    pj = items[j][0]
                    ps = pair_sup[(p, pj)]
                    if ps >= 2:
                        shared_pairs += ps * min((p * pj).bit_length(), 14)
            shared_primes = sum(prime_sup[p] for p in cnt if prime_sup[p] >= 2)
            mx = max(cnt) if cnt else 1
            unshared_big = sum(p.bit_length() for p in cnt if p > 16 and prime_sup[p] <= 1)
            shift_pen = 0 if sh == 0 else (3 if abs(sh) <= 16 else 6)
            sc = (
                shared_pairs * 2 + shared_primes * 3 - unshared_big * 6 - mx.bit_length() * 3 - shift_pen,
                -(abs(sh) + sum(cnt.values())),
            )
            if sc > best_sc:
                best_sc = sc
                best_row = (sh, v, cnt)
        chosen.append((t, best_row[0], best_row[1], best_row[2]))
    return chosen


def _absorb_starts_into_multiset(
    ms: Counter[int],
    start_facs: list[tuple[int, Counter[int]]],
) -> Counter[int]:
    """Greedily replace prime subsets with composite starting values `s` (0 ops!)."""
    rem = Counter(ms)
    for s_val, s_cnt in start_facs:
        while all(rem[p] >= e for p, e in s_cnt.items()):
            for p, e in s_cnt.items():
                rem[p] -= e
                if rem[p] == 0:
                    del rem[p]
            rem[s_val] += 1
    return rem


def mine_steiner_product_tree(
    multisets: Sequence[Counter[int]],
    vlim: int,
    *,
    max_merges: int = 48,
) -> tuple[list[tuple[int, int, int, int]], list[Counter[int]]]:
    """Iteratively merge highest-frequency legal factor pairs `(a, b) -> a * b <= vlim`.

    Returns `(merges, reduced_multisets)` where each merge is `(prod, a, b, support_count)`
    in strict bottom-up topological order.
    """
    merges: list[tuple[int, int, int, int]] = []
    cur = [Counter(ms) for ms in multisets]
    for _ in range(max_merges):
        pair_sup: Counter[tuple[int, int]] = Counter()
        for ms in cur:
            items = sorted(ms.items())
            for i, (a, ca) in enumerate(items):
                if ca >= 2 and a * a <= vlim:
                    pair_sup[(a, a)] += ca // 2
                for j in range(i + 1, len(items)):
                    b, cb = items[j]
                    if a * b <= vlim:
                        pair_sup[(a, b)] += min(ca, cb)
        if not pair_sup:
            break
        # Score by support first, tie-break by bit-length (larger shared composite first)
        best_pair, best_sup = max(
            pair_sup.items(),
            key=lambda kv: (kv[1], (kv[0][0] * kv[0][1]).bit_length(), -kv[0][0]),
        )
        if best_sup < 2:
            break
        a, b = best_pair
        prod = a * b
        merges.append((prod, a, b, best_sup))
        for ms in cur:
            take = (ms[a] // 2) if a == b else min(ms[a], ms[b])
            if take > 0:
                if a == b:
                    ms[a] -= 2 * take
                else:
                    ms[a] -= take
                    ms[b] -= take
                if ms[a] == 0:
                    del ms[a]
                if b in ms and ms[b] == 0:
                    del ms[b]
                ms[prod] += take
    return merges, cur


def _try_emit_small_atom(dag: SSADag, target_val: int, max_ops: int, vlim: int) -> bool:
    """Emit `target_val` into `dag` in <= `max_ops` ops via bounded 1-op / 2-op / short-chain search."""
    if target_val in dag.val_to_node:
        return True
    if target_val < 1 or target_val > vlim or max_ops <= 0:
        return False

    # Fast 1-op check against live nodes
    nodes_vals = [(nd.val, i) for i, nd in enumerate(dag.nodes)]
    val_map = dag.val_to_node

    if target_val == 1:
        dag.add_op("/", 0, 0)
        return True

    for v, nid in nodes_vals:
        # v + u == target_val
        u = target_val - v
        if u in val_map:
            dag.add_op("+", nid, val_map[u])
            return True
        # v - u == target_val
        u2 = v - target_val
        if u2 in val_map:
            dag.add_op("-", nid, val_map[u2])
            return True
        # v * u == target_val
        if v >= 2 and target_val % v == 0:
            q = target_val // v
            if q in val_map:
                dag.add_op("*", nid, val_map[q])
                return True
        # v / u == target_val
        if target_val >= 2 and v > target_val and v % target_val == 0:
            d = v // target_val
            if d in val_map:
                dag.add_op("/", nid, val_map[d])
                return True

    if max_ops == 1:
        return False

    # 2-op check: build 1-op table S1 from small/medium live nodes (<= 48 nodes)
    small_nodes = [x for x in nodes_vals if x[0] <= 250_000][:48]
    s1: dict[int, tuple[str, int, int]] = {}
    for i in range(len(small_nodes)):
        va, na = small_nodes[i]
        for j in range(i, len(small_nodes)):
            vb, nb = small_nodes[j]
            s_add = va + vb
            if s_add <= vlim and s_add not in val_map and s_add not in s1:
                s1[s_add] = ("+", na, nb)
            if va != vb:
                s_sub = abs(va - vb)
                if s_sub >= 1 and s_sub not in val_map and s_sub not in s1:
                    s1[s_sub] = ("-", na, nb) if va > vb else ("-", nb, na)
            s_mul = va * vb
            if s_mul <= vlim and s_mul not in val_map and s_mul not in s1:
                s1[s_mul] = ("*", na, nb)
            if vb >= 2 and va > vb and va % vb == 0:
                q = va // vb
                if q not in val_map and q not in s1:
                    s1[q] = ("/", na, nb)
            elif va >= 2 and vb > va and vb % va == 0:
                q = vb // va
                if q not in val_map and q not in s1:
                    s1[q] = ("/", nb, na)

    for v, nid in nodes_vals:
        for cand, op, rev in (
            (target_val - v, "+", False),
            (v - target_val, "-", True),
            (target_val + v, "-", False),
        ):
            if cand in s1:
                op1, a1, b1 = s1[cand]
                n_mid = dag.add_op(op1, a1, b1)
                if rev:
                    dag.add_op("-", nid, n_mid)
                else:
                    dag.add_op(op, n_mid, nid)
                return True
        if v >= 2 and target_val % v == 0:
            q = target_val // v
            if q in s1:
                op1, a1, b1 = s1[q]
                n_mid = dag.add_op(op1, a1, b1)
                dag.add_op("*", n_mid, nid)
                return True
        if v >= 2 and target_val * v <= vlim:
            p_val = target_val * v
            if p_val in s1:
                op1, a1, b1 = s1[p_val]
                n_mid = dag.add_op(op1, a1, b1)
                dag.add_op("/", n_mid, nid)
                return True

    if max_ops <= 2:
        return False

    # 3-op check: target_val = s1_a (+ | - | *) s1_b using already-built S1 table!
    if s1 and target_val <= 100_000:
        s1_small = [x for x in s1 if x <= 10_000][:256]
        for sa in s1_small:
            for cand_b, op_top, rev_top in (
                (target_val - sa, "+", False),
                (sa - target_val, "-", True),
                (target_val + sa, "-", False),
            ):
                if cand_b in s1 and cand_b != sa:
                    op1, a1, b1 = s1[sa]
                    op2, a2, b2 = s1[cand_b]
                    na_m = dag.add_op(op1, a1, b1)
                    nb_m = dag.add_op(op2, a2, b2)
                    if rev_top:
                        dag.add_op("-", na_m, nb_m)
                    else:
                        dag.add_op(op_top, nb_m, na_m)
                    return target_val in dag.val_to_node
            if sa >= 2 and target_val % sa == 0:
                qb = target_val // sa
                if qb in s1:
                    op1, a1, b1 = s1[sa]
                    na_m = dag.add_op(op1, a1, b1)
                    if qb == sa:
                        dag.add_op("*", na_m, na_m)
                    else:
                        op2, a2, b2 = s1[qb]
                        nb_m = dag.add_op(op2, a2, b2)
                        dag.add_op("*", na_m, nb_m)
                    return target_val in dag.val_to_node

    # 3..max_ops: short binary/signed chain if target_val is small and 1 exists
    if target_val <= 4096 and 1 in dag.val_to_node:
        bits = target_val.bit_length()
        if bits - 1 + bin(target_val).count("1") - 1 <= max_ops:
            cur_n = dag.val_to_node[1]
            n1 = cur_n
            for bit_ch in bin(target_val)[3:]:
                cur_n = dag.add_op("+", cur_n, cur_n)
                if bit_ch == "1":
                    cur_n = dag.add_op("+", cur_n, n1)
            return target_val in dag.val_to_node
    return False


def build_steiner_prefix_dag(
    puzzle: Puzzle,
    smooth_entries: Sequence[tuple[int, int, int, Counter[int]]],
    *,
    absorb_starts: bool = True,
    max_merges: int = 48,
    max_atom_cost: int = 3,
    max_prefix_ops: int = 24,
) -> tuple[SSADag, list[int]]:
    """Build a lean unpruned prefix `SSADag` from smooth shifted targets via bottom-up Steiner merging.

    Returns `(prefix_dag, mined_steiner_hubs)` with `mined_steiner_hubs` ranked by `(support, bits)`.
    """
    vlim = puzzle.value_limit
    fac_cache: dict[int, tuple[int, ...]] = {}
    start_facs: list[tuple[int, Counter[int]]] = []
    if absorb_starts:
        for s in sorted(set(puzzle.starting_values), reverse=True):
            if s >= 4:
                sf = factorize_int(s, fac_cache)
                if len(sf) >= 2:
                    start_facs.append((s, Counter(sf)))

    work_ms: list[Counter[int]] = []
    for _, _, _, cnt in smooth_entries:
        ms = _absorb_starts_into_multiset(cnt, start_facs) if start_facs else Counter(cnt)
        work_ms.append(ms)

    merges, reduced_ms = mine_steiner_product_tree(work_ms, vlim, max_merges=max_merges)

    # Compute exact reference count of each leaf atom across merges + reduced multisets
    atom_uses: Counter[int] = Counter()
    for _, a, b, _ in merges:
        atom_uses[a] += 1
        atom_uses[b] += 1
    for ms in reduced_ms:
        for k, c in ms.items():
            atom_uses[k] += c

    dag = SSADag(puzzle)
    if 1 not in dag.val_to_node and puzzle.starting_values:
        dag.add_op("/", 0, 0)
    if 2 not in dag.val_to_node and 1 in dag.val_to_node and 2 <= vlim:
        dag.add_op("+", dag.val_to_node[1], dag.val_to_node[1])

    # Materialize ONLY lean, high-reuse base atoms (keep prefix well below register wall!)
    merge_prods = {m[0] for m in merges}
    base_atoms = sorted(
        (v for v, u in atom_uses.items() if v not in merge_prods and u >= 2 and v not in dag.val_to_node),
        key=lambda v: (-atom_uses[v], v),
    )
    atom_budget = max(8, (max_prefix_ops * 2) // 3)
    for atom in base_atoms[:14]:
        if dag.op_count() >= atom_budget:
            break
        allowed = min(max_atom_cost, atom_uses[atom] - 1, atom_budget - dag.op_count())
        if allowed >= 1:
            _try_emit_small_atom(dag, atom, allowed, vlim)

    # Materialize ONLY lean, high-support Steiner merges directly into prefix DAG (prevent register blowup),
    # while ranking all profitable composite hubs (sup >= 2) by support & bit-length for MDL injection.
    hub_scored: list[tuple[int, int, int]] = []
    for prod, a, b, sup in merges:
        if prod > vlim:
            continue
        if sup >= 2 and prod >= 48:
            hub_scored.append((sup, prod.bit_length(), prod))
        if prod in dag.val_to_node or dag.op_count() >= max_prefix_ops:
            continue
        if a in dag.val_to_node and b in dag.val_to_node and sup >= 2:
            dag.add_op("*", dag.val_to_node[a], dag.val_to_node[b])

    hub_scored.sort(reverse=True)
    mined_hubs = [prod for _, _, prod in hub_scored]

    # Emit any smooth target whose reduced multiset + shift are immediately available in <= 1 extra op
    for (t, sh, v, _), ms in zip(smooth_entries, reduced_ms):
        if t in dag.val_to_node:
            continue
        if not ms:
            continue
        if not all(k in dag.val_to_node for k in ms):
            continue
        ash = abs(sh)
        if ash > 0 and ash not in dag.val_to_node:
            if not _try_emit_small_atom(dag, ash, 1, vlim):
                continue
        # Multiply remaining factors in ascending value order to stay <= vlim
        factors: list[int] = []
        for k, c in sorted(ms.items()):
            factors.extend([k] * c)
        cur_nid = dag.val_to_node[factors[0]]
        ok = True
        for fval in factors[1:]:
            if dag.nodes[cur_nid].val * fval > vlim:
                ok = False
                break
            cur_nid = dag.add_op("*", cur_nid, dag.val_to_node[fval])
        if not ok or dag.nodes[cur_nid].val != v:
            continue
        if sh == 0:
            continue
        sh_nid = dag.val_to_node[ash]
        # v = t + sh => t = v - sh
        if sh > 0:
            if v > ash:
                dag.add_op("-", cur_nid, sh_nid)
        else:
            if v + ash <= vlim:
                dag.add_op("+", cur_nid, sh_nid)

    return dag, mined_hubs


def solve_factor_steiner_7a(
    puzzle: Puzzle,
    init_prog: Sequence[Instruction] | None = None,
    *,
    fac_cache: dict[int, tuple[int, ...]] | None = None,
    ruin_iters: int = 10,
    lns_time_cap: float = 18.0,
) -> tuple[list[Instruction] | None, str]:
    """Track 7A Factor-Lattice Steiner-DAG constructive + residual structured solver.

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

    extracted = extract_shifted_factor_candidates(puzzle, fac_cache=fac_cache, max_per_target=3)
    if len(extracted) < 3:
        return best_prog, "no_smooth"

    bp = mine_structured_blueprint_v2(puzzle, fac_cache=fac_cache)
    targets_set = set(puzzle.remaining_targets)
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

    # Primary (locally smoothest) + globally coherent (shared-factor) shifted representations
    smooth_primary = [(t, cands[0][0], cands[0][1], cands[0][2]) for t, cands in extracted]
    smooth_coherent = select_coherent_smooth_entries(extracted)
    use_coherent = any(a[1] != b[1] for a, b in zip(smooth_primary, smooth_coherent))

    # Candidate 1A & 1B: Direct Steiner prefix DAG -> Phase B completion!
    prefix_specs: list[tuple[list[tuple[int, int, int, Counter[int]]], bool, str]] = [
        (smooth_primary, True, "st_abs"),
        (smooth_coherent, True, "st_coh") if use_coherent else (smooth_primary, False, "st_raw"),
    ]
    all_mined_hubs: list[int] = []
    for smooth_entries, absorb, ab_tag in prefix_specs:
        pref_dag, hubs = build_steiner_prefix_dag(
            puzzle,
            smooth_entries,
            absorb_starts=absorb,
            max_merges=48,
            max_atom_cost=3,
        )
        all_mined_hubs.extend(hubs)
        if pref_dag.op_count() == 0:
            continue
        for ord_m, sd in (("cheapest", 7), ("random_tie", 19)):
            pr, dg = solve_structured_v2(
                puzzle,
                blueprint=bp,
                init_dag=pref_dag,
                keep_init_dag_unpruned=True,
                phase_b_order=ord_m,
                lns_passes=2,
                do_deep_lns=True,
                ruin_iters=ruin_iters // 2,
                lns_time_cap=lns_time_cap * 0.6,
                seed=sd,
                fac_cache=fac_cache,
                return_dag=True,
            )
            _try(pr, dg, f"{ab_tag}_{ord_m[:3]}")

    # Candidate 2: MDL-gated Steiner hubs fed into solve_structured_v2 with cap=4 on NO_L1 (else cap=3)
    dedup_hubs: list[int] = []
    seen_h: set[int] = set()
    for h in all_mined_hubs:
        if h not in seen_h and 64 <= h <= puzzle.value_limit and h not in targets_set:
            seen_h.add(h)
            dedup_hubs.append(h)
            if len(dedup_hubs) >= 10:
                break
    if dedup_hubs:
        fe = "master_chain_trim" if bp.get("master_root") is not None else "joint"
        hub_cap = 4 if not bp.get("l1_roots") else 3
        for ord_m, sd in (("cheapest", 11), ("random_tie", 29)):
            pr, dg = solve_structured_v2(
                puzzle,
                blueprint=bp,
                extra_hubs=dedup_hubs,
                extra_hubs_cost_cap=hub_cap,
                frontend_mode=fe,
                phase_b_order=ord_m,
                prebuild_l2=True,
                prebuild_hubs=True,
                lns_passes=2,
                do_deep_lns=True,
                ruin_iters=ruin_iters // 2,
                lns_time_cap=lns_time_cap * 0.6,
                seed=sd,
                fac_cache=fac_cache,
                return_dag=True,
            )
            _try(pr, dg, f"st_hub{hub_cap}_{ord_m[:3]}")

    # Candidate 3: Final Deep Ruin-and-Recreate polish on best discovered DAG
    if best_dag is not None and best_tag != "init":
        emp_sp = _extract_empirical_spine(best_dag, targets_set, bp["l1_roots"], max_nodes=8)
        emp_hb = _extract_empirical_hubs(best_dag, targets_set, bp["l1_roots"], bp["l2_prods"], max_hubs=6)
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
        _try(pr_p, dg_p, f"{best_tag}+pol7a")

    return best_prog, best_tag


def _worker_7a(args: tuple[Puzzle, list[Instruction], int, float]) -> tuple[str, int, list[Instruction] | None, str, float]:
    puzzle, init_prog, ruin_iters, lns_time_cap = args
    t0 = time.perf_counter()
    new_prog, tag = solve_factor_steiner_7a(
        puzzle, init_prog, ruin_iters=ruin_iters, lns_time_cap=lns_time_cap
    )
    return puzzle.id, len(init_prog), new_prog, tag, time.perf_counter() - t0


def run_phase7a_cpu_sweep(
    puzzles_csv: Path,
    store_dir: Path,
    *,
    family: str = "structured",
    no_l1_only: bool = False,
    min_bits: int = 10,
    max_bits: int = 64,
    only_ids: set[str] | None = None,
    start_idx: int = 0,
    limit: int = 0,
    workers: int = 6,
    ruin_iters: int = 10,
    lns_time_cap: float = 18.0,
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

    tasks = [(p, store.get(p.id).program, ruin_iters, lns_time_cap) for p in selected if store.get(p.id) is not None]
    print(
        f"[phase7a_steiner] family={family} no_l1={no_l1_only} bits=[{min_bits}..{max_bits}] "
        f"n={len(tasks)} workers={workers}",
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
            ur = store.update(by_id[pid], new_prog, solver=f"phase7a_{tag}")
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
            _handle(*_worker_7a(t))
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=warmup_numba_4a) as ex:
            futs = [ex.submit(_worker_7a, t) for t in tasks]
            for fut in as_completed(futs):
                _handle(*fut.result())

    new_total = int(store.summary(all_puzzles)["total_steps"])
    print(
        f"[phase7a_steiner] DONE in {time.perf_counter()-t_all:.1f}s | "
        f"improved={improved}/{len(tasks)} saved=-{saved} | NEW TOTAL={new_total:,}",
        flush=True,
    )
    return {"improved": improved, "saved": saved, "total_steps": new_total}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Phase 7A Factor-Lattice Steiner-DAG Solver")
    ap.add_argument("--puzzles", type=Path, default=Path("data/puzzles.csv"))
    ap.add_argument("--store", type=Path, default=Path("best_solutions/scored"))
    ap.add_argument("--family", type=str, default="structured")
    ap.add_argument("--no-l1-only", action="store_true")
    ap.add_argument("--min-bits", type=int, default=10)
    ap.add_argument("--max-bits", type=int, default=64)
    ap.add_argument("--only", type=str, default=None)
    ap.add_argument("--start-idx", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--ruin-iters", type=int, default=10)
    ap.add_argument("--lns-time-cap", type=float, default=18.0)
    args = ap.parse_args(argv)
    only_set = {x.strip() for x in args.only.split(",") if x.strip()} if args.only else None
    run_phase7a_cpu_sweep(
        args.puzzles,
        args.store,
        family=args.family,
        no_l1_only=args.no_l1_only,
        min_bits=args.min_bits,
        max_bits=args.max_bits,
        only_ids=only_set,
        start_idx=args.start_idx,
        limit=args.limit,
        workers=args.workers,
        ruin_iters=args.ruin_iters,
        lns_time_cap=args.lns_time_cap,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
