"""Phase 8B — Wide-Shift Target-Ratio (`(t_i ± s_i) / d1 * d2`) & Coherent Factor-Lattice Solver.

Forensic analysis of `practice_0001` (`multiplicative/hard`) and all 386 `NO_L1` structured puzzles revealed:
1. Smooth shifts on multiplicative targets frequently sit in `|s| in [20..96]` (`±24, ±30, ±45, ±60`),
   beyond Track 7A's `max_shifts=25` cutoff.
2. Pairs of shifted smooth targets share huge composite GCDs (`gcd(t_i + s_i, t_j + s_j) >= 1024`,
   e.g. `practice_0001`: `t[29] = ((t[25] - 15) / 8) * 25 * 307` with `gcd = 31,052,135,808`), enabling
   direct target-to-target division-multiplication ratio links that bypass rebuilding deep prime chains.
3. 32.2% (`7,702` ops) of `multiplicative_or_dense_dag` are `<= 16b` constants; co-synthesizing the
   highest-support prime atoms & ratio factors via `beam_synthesize_joint_frontend` shrinks the front-end.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import math
from pathlib import Path
import time
from typing import Any, Sequence

from src.eda import extract_features
from src.models import Instruction, Puzzle, load_puzzles
from src.solvers.beam_mitm_4a import warmup_numba_4a
from src.solvers.dag_2b import factorize_int
from src.solvers.factor_steiner_7a import (
    _absorb_starts_into_multiset,
    _try_emit_small_atom,
    mine_steiner_product_tree,
    select_coherent_smooth_entries,
)
from src.solvers.gpu_s3_lns_5b import prog_to_dag
from src.solvers.joint_frontend_7b import (
    beam_synthesize_joint_frontend,
    core_reboot_structured_7b,
)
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


def _build_wide_legal_shifts(starts: Sequence[int], max_shifts: int = 128) -> list[int]:
    """Generate all smooth integer offsets up to ±96 first, followed by extra 0/1-op start combos."""
    base = [
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 15, 16, 18, 20,
        24, 25, 27, 28, 30, 32, 36, 40, 42, 45, 48, 50, 54, 60, 64, 72, 80, 90, 96,
    ]
    core_list: list[int] = [0]
    core_set: set[int] = {0}
    for b in base[1:]:
        core_list.append(b)
        core_list.append(-b)
        core_set.add(b)
        core_set.add(-b)

    extra_set: set[int] = set()
    for s in starts:
        if 1 <= s <= 250:
            extra_set.add(s)
            extra_set.add(-s)
        for s2 in starts:
            for v in (s + s2, abs(s - s2), s * s2):
                if 1 <= v <= 250:
                    extra_set.add(v)
                    extra_set.add(-v)
    extra_sorted = sorted((x for x in extra_set if x not in core_set), key=lambda x: (abs(x), x))
    return (core_list + extra_sorted)[:max_shifts]


def _sieve_primes(limit: int) -> tuple[int, ...]:
    sieve = bytearray(b"\x01") * (limit + 1)
    sieve[0:2] = b"\x00\x00"
    p = 2
    while p * p <= limit:
        if sieve[p]:
            sieve[p * p : limit + 1 : p] = b"\x00" * (((limit - p * p) // p) + 1)
        p += 1
    return tuple(i for i in range(2, limit + 1) if sieve[i])


_SMALL_PRIMES_1000: tuple[int, ...] = _sieve_primes(1000)


def _fast_smooth_factorize(
    v: int,
    smooth_cap: int,
    fac_cache: dict[int, tuple[int, ...]],
) -> tuple[int, ...] | None:
    """1-microsecond trial-division filter rejecting non-smooth 50b-60b shifts before Pollard-rho."""
    if v in fac_cache:
        f = fac_cache[v]
        return f if (f and max(f) <= smooth_cap) else None
    rem = v
    factors: list[int] = []
    # Fast 2-adic strip
    tz = (rem & -rem).bit_length() - 1
    if tz > 0:
        factors.extend([2] * tz)
        rem >>= tz
    for p in _SMALL_PRIMES_1000[1:]:
        if p * p > rem:
            break
        while rem % p == 0:
            factors.append(p)
            rem //= p
    if rem == 1:
        res = tuple(sorted(factors))
        fac_cache[v] = res
        return res
    if rem <= smooth_cap:
        factors.append(rem)
        res = tuple(sorted(factors))
        fac_cache[v] = res
        return res
    # If remaining cofactor > smooth_cap^2, it CANNOT be smooth_cap-smooth if it has no primes <= 1000
    # and rem is huge (> 10^10) — only invoke Pollard-rho when cofactor <= min(smooth_cap^2, 2_500_000_000)!
    if rem > smooth_cap * smooth_cap:
        return None
    if rem > 2_500_000_000:
        return None
    sub = factorize_int(rem, fac_cache)
    if not sub or max(sub) > smooth_cap:
        return None
    res = tuple(sorted(factors + list(sub)))
    fac_cache[v] = res
    return res


def extract_wide_smooth_candidates_8b(
    puzzle: Puzzle,
    *,
    fac_cache: dict[int, tuple[int, ...]] | None = None,
    max_per_target: int = 3,
    max_shifts: int = 128,
    smooth_cap: int = 50_000,
) -> list[tuple[int, list[tuple[int, int, Counter[int]]]]]:
    """Extract up to `max_per_target` smooth shifted representations `v = t + sh <= value_limit`
    across a wide shift window (`|sh| <= 96` + 1-op start combos).
    """
    if fac_cache is None:
        fac_cache = {}
    vlim = puzzle.value_limit
    shifts = _build_wide_legal_shifts(puzzle.starting_values, max_shifts=max_shifts)
    out: list[tuple[int, list[tuple[int, int, Counter[int]]]]] = []

    for t in sorted(set(puzzle.remaining_targets)):
        cands: list[tuple[tuple[int, int, int], int, int, Counter[int]]] = []
        for sh in shifts:
            v = t + sh
            if v < 2 or v > vlim:
                continue
            fac = _fast_smooth_factorize(v, smooth_cap, fac_cache)
            if not fac:
                continue
            mx = max(fac)
            cnt = Counter(fac)
            n_big = sum(1 for pr in cnt if pr > 48)
            sc = (mx.bit_length(), n_big, abs(sh) + len(fac))
            cands.append((sc, sh, v, cnt))
            if mx <= 64 and abs(sh) <= 20 and len(cands) >= max_per_target:
                break
        if cands:
            cands.sort(key=lambda row: row[0])
            out.append((t, [(sh, v, cnt) for _, sh, v, cnt in cands[:max_per_target]]))
    return out


def mine_shifted_target_ratio_graph_8b(
    puzzle: Puzzle,
    smooth_entries: Sequence[tuple[int, int, int, Counter[int]]],
    *,
    fac_cache: dict[int, tuple[int, ...]] | None = None,
    max_edges: int = 24,
) -> tuple[list[tuple[int, int, int, int, int, int, int]], list[int]]:
    """Mine directed rational target-to-target links `t_j + sh_j = ((t_i + sh_i) / d1) * d2`
    from large pairwise shifted GCDs `g = gcd(v_i, v_j) >= 512`.

    Returns `(ratio_edges, shared_gcd_hubs)` where each edge is
    `(src_t, dst_t, sh_src, sh_dst, d1, d2, gcd_val)` ordered by highest bit savings.
    """
    if fac_cache is None:
        fac_cache = {}
    vlim = puzzle.value_limit
    tset = set(puzzle.remaining_targets)
    n = len(smooth_entries)
    raw_edges: list[tuple[tuple[int, int, int], tuple[int, int, int, int, int, int, int]]] = []
    gcd_votes: Counter[int] = Counter()

    for i in range(n):
        ti, shi, vi, _ = smooth_entries[i]
        for j in range(i + 1, n):
            tj, shj, vj, _ = smooth_entries[j]
            g = math.gcd(vi, vj)
            if g < 512 or g > vlim:
                continue
            if g not in tset and g <= vlim:
                gcd_votes[g] += g.bit_length()
            d_i = vi // g
            d_j = vj // g
            # Check both directions: i -> j and j -> i
            for src_t, dst_t, sh_s, sh_d, d1, d2, vs in (
                (ti, tj, shi, shj, d_i, d_j, vi),
                (tj, ti, shj, shi, d_j, d_i, vj),
            ):
                if d1 == 1 and d2 == 1:
                    continue
                if d1 > 4096:
                    continue
                if d2 > (65_536 if d1 == 1 else 16_384):
                    continue
                # Verify intermediate (vs // d1) * d2 stays <= vlim (already equals vd <= vlim)
                f1 = factorize_int(d1, fac_cache) if d1 > 1 else ()
                f2 = factorize_int(d2, fac_cache) if d2 > 1 else ()
                if (f1 and max(f1) > 500) or (f2 and max(f2) > 1000):
                    continue
                if len(f1) + len(f2) > 6:
                    continue
                if g.bit_length() < (d1.bit_length() + d2.bit_length() + 4):
                    continue
                sc = (
                    -g.bit_length(),
                    (0 if d1 == 1 else 1) + (0 if d2 == 1 else 1) + len(f1) + len(f2),
                    abs(sh_s) + abs(sh_d),
                )
                raw_edges.append((sc, (src_t, dst_t, sh_s, sh_d, d1, d2, g)))

    raw_edges.sort(key=lambda row: row[0])
    # Keep DAG-safe orientation (smaller target -> larger target preferred, no duplicate dst)
    best_edges: list[tuple[int, int, int, int, int, int, int]] = []
    seen_dst: set[int] = set()
    for _, edge in raw_edges:
        src_t, dst_t = edge[0], edge[1]
        if dst_t in seen_dst:
            continue
        # Prevent 2-cycles
        if any(e[0] == dst_t and e[1] == src_t for e in best_edges):
            continue
        seen_dst.add(dst_t)
        best_edges.append(edge)
        if len(best_edges) >= max_edges:
            break

    shared_hubs = [g for g, _ in gcd_votes.most_common(12) if 64 <= g <= vlim]
    return best_edges, shared_hubs


def _emit_factor_chain(dag: SSADag, val: int, vlim: int, fac_cache: dict[int, tuple[int, ...]]) -> int | None:
    """Emit a small smooth multiplier/divisor `val >= 2` into `dag` via its prime factors or <= 2 ops."""
    if val in dag.val_to_node:
        return dag.val_to_node[val]
    if _try_emit_small_atom(dag, val, 2, vlim):
        return dag.val_to_node[val]
    fac = factorize_int(val, fac_cache)
    if not fac or len(fac) > 4:
        return None
    for pr in set(fac):
        if pr not in dag.val_to_node and not _try_emit_small_atom(dag, pr, 2, vlim):
            return None
    cur = dag.val_to_node[fac[0]]
    for pr in fac[1:]:
        if dag.nodes[cur].val * pr > vlim:
            return None
        cur = dag.add_op("*", cur, dag.val_to_node[pr])
    return cur if dag.nodes[cur].val == val else None


def build_ratio_steiner_dag_8b(
    puzzle: Puzzle,
    smooth_entries: Sequence[tuple[int, int, int, Counter[int]]],
    ratio_edges: Sequence[tuple[int, int, int, int, int, int, int]],
    *,
    fac_cache: dict[int, tuple[int, ...]] | None = None,
    beam_width: int = 24,
) -> tuple[SSADag, list[int]]:
    """Co-synthesize top prime atoms & small ratio factors via joint beam search, build lean
    Steiner composite hubs, emit smooth targets, and follow directed target-to-target ratio edges.
    """
    if fac_cache is None:
        fac_cache = {}
    vlim = puzzle.value_limit
    start_facs: list[tuple[int, Counter[int]]] = []
    for s in sorted(set(puzzle.starting_values), reverse=True):
        if s >= 4:
            sf = factorize_int(s, fac_cache)
            if len(sf) >= 2:
                start_facs.append((s, Counter(sf)))

    work_ms = [_absorb_starts_into_multiset(cnt, start_facs) if start_facs else Counter(cnt) for _, _, _, cnt in smooth_entries]
    merges, reduced_ms = mine_steiner_product_tree(work_ms, vlim, max_merges=48)

    atom_uses: Counter[int] = Counter()
    for _, a, b, _ in merges:
        atom_uses[a] += 1
        atom_uses[b] += 1
    for ms in reduced_ms:
        for k, c in ms.items():
            atom_uses[k] += c
    for _, _, sh_s, sh_d, d1, d2, _ in ratio_edges:
        if d1 > 1:
            atom_uses[d1] += 2
        if d2 > 1:
            atom_uses[d2] += 2
        if abs(sh_s) > 0:
            atom_uses[abs(sh_s)] += 1
        if abs(sh_d) > 0:
            atom_uses[abs(sh_d)] += 1

    merge_prods = {m[0] for m in merges}
    starts_set = set(puzzle.starting_values)
    top_atoms = [
        v
        for v, u in atom_uses.most_common(24)
        if v not in merge_prods and v not in starts_set and u >= 2 and 2 <= v <= min(4096, vlim)
    ]

    # Joint front-end beam over top 6 highest-support small atoms!
    fe_vals = top_atoms[:6]
    dag = (
        beam_synthesize_joint_frontend(puzzle, fe_vals, beam_width=beam_width, max_steps=18)
        if fe_vals
        else SSADag(puzzle)
    )
    if 1 not in dag.val_to_node and puzzle.starting_values:
        dag.add_op("/", 0, 0)
    if 2 not in dag.val_to_node and 1 in dag.val_to_node and 2 <= vlim:
        dag.add_op("+", dag.val_to_node[1], dag.val_to_node[1])

    for atom in top_atoms[6:24]:
        allowed = min(3, atom_uses[atom] - 1)
        if allowed >= 1:
            _try_emit_small_atom(dag, atom, allowed, vlim)

    # Materialize lean Steiner composite merges
    mined_hubs: list[int] = []
    emitted_m = 0
    for prod, a, b, sup in merges:
        if prod in dag.val_to_node or prod > vlim:
            continue
        if a in dag.val_to_node and b in dag.val_to_node and (sup >= 3 or emitted_m < 14):
            dag.add_op("*", dag.val_to_node[a], dag.val_to_node[b])
            emitted_m += 1
        if sup >= 2 and 48 <= prod <= vlim:
            mined_hubs.append(prod)

    # Emit smooth targets whose reduced multiset + shift are immediately available
    for (t, sh, v, _), ms in zip(smooth_entries, reduced_ms):
        if t in dag.val_to_node or not ms or not all(k in dag.val_to_node for k in ms):
            continue
        ash = abs(sh)
        if ash > 0 and ash not in dag.val_to_node and not _try_emit_small_atom(dag, ash, 1, vlim):
            continue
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
        if sh > 0 and v > ash:
            dag.add_op("-", cur_nid, dag.val_to_node[ash])
        elif sh < 0 and v + ash <= vlim:
            dag.add_op("+", cur_nid, dag.val_to_node[ash])

    # Propagate directed target-to-target ratio links `t_j = ((t_i + sh_i) / d1) * d2 - sh_j`!
    for _pass in range(2):
        progressed = False
        for src_t, dst_t, sh_s, sh_d, d1, d2, g_val in ratio_edges:
            if dst_t in dag.val_to_node or src_t not in dag.val_to_node:
                continue
            vs = src_t + sh_s
            vd = dst_t + sh_d
            if vs < 1 or vs > vlim or vd < 1 or vd > vlim or vs % d1 != 0 or (vs // d1) * d2 != vd:
                continue
            # Ensure shifts and ratio factors are cheap
            if abs(sh_s) > 0 and abs(sh_s) not in dag.val_to_node and not _try_emit_small_atom(dag, abs(sh_s), 2, vlim):
                continue
            if abs(sh_d) > 0 and abs(sh_d) not in dag.val_to_node and not _try_emit_small_atom(dag, abs(sh_d), 2, vlim):
                continue
            n_d1 = _emit_factor_chain(dag, d1, vlim, fac_cache) if d1 > 1 else None
            if d1 > 1 and n_d1 is None:
                continue
            n_d2 = _emit_factor_chain(dag, d2, vlim, fac_cache) if d2 > 1 else None
            if d2 > 1 and n_d2 is None:
                continue

            cur = dag.val_to_node[src_t]
            if sh_s > 0:
                cur = dag.add_op("+", cur, dag.val_to_node[sh_s])
            elif sh_s < 0:
                cur = dag.add_op("-", cur, dag.val_to_node[-sh_s])
            if d1 > 1:
                assert n_d1 is not None
                cur = dag.add_op("/", cur, n_d1)
            if d2 > 1:
                assert n_d2 is not None
                cur = dag.add_op("*", cur, n_d2)
            # cur now equals vd = dst_t + sh_d => dst_t = vd - sh_d
            if sh_d > 0 and vd > sh_d:
                dag.add_op("-", cur, dag.val_to_node[sh_d])
            elif sh_d < 0 and vd - sh_d <= vlim:
                dag.add_op("+", cur, dag.val_to_node[-sh_d])
            if dst_t in dag.val_to_node:
                progressed = True
        if not progressed:
            break

    return dag, mined_hubs


def solve_mult_ratio_8b(
    puzzle: Puzzle,
    init_prog: Sequence[Instruction] | None = None,
    *,
    fac_cache: dict[int, tuple[int, ...]] | None = None,
    beam_width: int = 24,
    ruin_iters: int = 8,
    lns_time_cap: float = 14.0,
) -> tuple[list[Instruction] | None, str]:
    """Track 8B Wide-Shift Target-Ratio & Coherent Factor-Lattice Steiner-DAG solver.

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

    extracted = extract_wide_smooth_candidates_8b(puzzle, fac_cache=fac_cache, max_per_target=3, max_shifts=128)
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

    smooth_coh = select_coherent_smooth_entries(extracted)
    ratio_edges, shared_gcds = mine_shifted_target_ratio_graph_8b(puzzle, smooth_coh, fac_cache=fac_cache)

    # Candidate 1: Co-synthesized Wide-Shift Ratio-Steiner Prefix DAG -> Phase B
    pref_dag, st_hubs = build_ratio_steiner_dag_8b(
        puzzle, smooth_coh, ratio_edges, fac_cache=fac_cache, beam_width=beam_width
    )
    all_hubs = list(dict.fromkeys(shared_gcds[:6] + st_hubs[:8]))[:10]
    if pref_dag.op_count() > 0:
        pr, dg = solve_structured_v2(
            puzzle,
            blueprint=bp,
            init_dag=pref_dag,
            keep_init_dag_unpruned=True,
            extra_hubs=all_hubs[:6] if all_hubs else None,
            extra_hubs_cost_cap=3,
            phase_b_order="cheapest",
            lns_passes=2,
            do_deep_lns=True,
            ruin_iters=max(4, ruin_iters // 2),
            lns_time_cap=lns_time_cap * 0.6,
            seed=7,
            fac_cache=fac_cache,
            return_dag=True,
        )
        _try(pr, dg, "rat8b_che")

    # Candidate 2: Shared-GCD + Wide Steiner Hubs injected with cap=4
    if all_hubs:
        fe = "master_chain_trim" if bp.get("master_root") is not None else "joint"
        for ord_m, sd in (("cheapest", 11), ("random_tie", 29)):
            pr, dg = solve_structured_v2(
                puzzle,
                blueprint=bp,
                extra_hubs=all_hubs,
                extra_hubs_cost_cap=4,
                frontend_mode=fe,
                phase_b_order=ord_m,
                prebuild_l2=True,
                prebuild_hubs=True,
                lns_passes=2,
                do_deep_lns=True,
                ruin_iters=max(4, ruin_iters // 2),
                lns_time_cap=lns_time_cap * 0.6,
                seed=sd,
                fac_cache=fac_cache,
                return_dag=True,
            )
            _try(pr, dg, f"gcd8b_{ord_m[:3]}")

    # Candidate 3: Empirical polish + 1-round shared-core reboot if strictly improved
    if best_prog is not None and best_dag is not None and best_tag != "init":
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
        _try(pr_p, dg_p, f"{best_tag}+pol8b")

        pr_cr, tag_cr = core_reboot_structured_7b(
            puzzle,
            best_prog,
            fac_cache=fac_cache,
            ruin_iters=max(4, ruin_iters // 2),
            lns_time_cap=lns_time_cap * 0.7,
            max_rounds=1,
        )
        if len(pr_cr) < len(best_prog) and verify_program(puzzle, pr_cr).valid:
            best_prog = pr_cr
            best_tag = f"{best_tag}+{tag_cr}"

    return best_prog, best_tag


def _worker_8b(args: tuple[Puzzle, list[Instruction], int, int, float]) -> tuple[str, int, list[Instruction] | None, str, float]:
    puzzle, init_prog, beam_width, ruin_iters, lns_time_cap = args
    t0 = time.perf_counter()
    new_prog, tag = solve_mult_ratio_8b(
        puzzle, init_prog, beam_width=beam_width, ruin_iters=ruin_iters, lns_time_cap=lns_time_cap
    )
    return puzzle.id, len(init_prog), new_prog, tag, time.perf_counter() - t0


def run_phase8b_cpu_sweep(
    puzzles_csv: Path,
    store_dir: Path,
    *,
    family: str = "multiplicative_or_dense_dag",
    no_l1_only: bool = False,
    min_bits: int = 10,
    max_bits: int = 64,
    only_ids: set[str] | None = None,
    start_idx: int = 0,
    limit: int = 0,
    workers: int = 6,
    beam_width: int = 24,
    ruin_iters: int = 8,
    lns_time_cap: float = 14.0,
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
        if family not in ("all", "structured") and fam != family:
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
        (p, store.get(p.id).program, beam_width, ruin_iters, lns_time_cap)
        for p in selected
        if store.get(p.id) is not None
    ]
    print(
        f"[phase8b_ratio] family={family} no_l1={no_l1_only} bits=[{min_bits}..{max_bits}] n={len(tasks)} workers={workers}",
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
            ur = store.update(by_id[pid], new_prog, solver=f"phase8b_{tag}")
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
            _handle(*_worker_8b(t))
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=warmup_numba_4a) as ex:
            futs = [ex.submit(_worker_8b, t) for t in tasks]
            for fut in as_completed(futs):
                _handle(*fut.result())

    new_total = int(store.summary(all_puzzles)["total_steps"])
    print(
        f"[phase8b_ratio] DONE in {time.perf_counter()-t_all:.1f}s | "
        f"improved={improved}/{len(tasks)} saved=-{saved} | NEW TOTAL={new_total:,}",
        flush=True,
    )
    return {"improved": improved, "saved": saved, "total_steps": new_total}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Phase 8B Wide-Shift Target-Ratio Multiplicative Solver")
    ap.add_argument("--puzzles", type=Path, default=Path("data/puzzles.csv"))
    ap.add_argument("--store", type=Path, default=Path("best_solutions/scored"))
    ap.add_argument("--family", type=str, default="multiplicative_or_dense_dag")
    ap.add_argument("--no-l1-only", action="store_true")
    ap.add_argument("--min-bits", type=int, default=10)
    ap.add_argument("--max-bits", type=int, default=64)
    ap.add_argument("--only", type=str, default=None)
    ap.add_argument("--start-idx", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--beam-width", type=int, default=24)
    ap.add_argument("--ruin-iters", type=int, default=8)
    ap.add_argument("--lns-time-cap", type=float, default=14.0)
    args = ap.parse_args(argv)
    only_set = {x.strip() for x in args.only.split(",") if x.strip()} if args.only else None
    run_phase8b_cpu_sweep(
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
        beam_width=args.beam_width,
        ruin_iters=args.ruin_iters,
        lns_time_cap=args.lns_time_cap,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
