"""Phase 8A — Factored Inner-Offset, Multi-Hop L2*q1*q2 & Small-Pool Co-Synthesis Solver.

Forensic analysis across all 168 `shared_dag`, 332 `mixed_dag`, and ground-truth `practice_puzzles.csv`
revealed three high-impact structural blindspots in Phases 5–7:
1. Exact & Near Factored Inner-Offset Forms (`(B + d1) * q + d2` and `(B * q1 + s1) * q2`):
   - 28.1% (`408/1,451`) of non-trivial `shared_dag` L2 targets have exact `gcd(q, r) >= 4` with `|r|/g <= 64`.
   - High-bit targets like `practice_0019` `t[19]=(L2-24634)*3078`, `t[22]=(L2+48)*12317`, and `scored_0170`
     `t[13]=(L2+1959)*32980` have expanded remainders `10^6..10^10` exceeding `struct_dag_5a`'s tolerance.
2. Multi-Hop `L2 * q1 * q2` & Shifted Target-to-Target Products `(t_i + d1) * q + d2`:
   - E.g. `practice_0019` `t[29]=(t[15]-3)*36948`, `t[31]=L2*6158*3076-66134`, `scored_0170` `t[15]=(L2+13)*17*7772`.
3. Global `<= 16b` Small-Constant Pool Co-Synthesis:
   - 26.9% (`24,170` ops, `32–34` ops/puzzle) of structured programs are `<= 16b` constants built piecemeal.
   - Co-synthesizing `L1` roots together with high-support multipliers `q_k`, inner shifts `d1`, and recurring
     remainder components via `beam_synthesize_joint_frontend` directly compresses the shared trunk.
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
from src.solvers.factor_steiner_7a import _try_emit_small_atom
from src.solvers.gpu_s3_lns_5b import prog_to_dag
from src.solvers.joint_frontend_7b import (
    beam_synthesize_joint_frontend,
    core_reboot_structured_7b,
    mine_target_rooted_shared_blueprint,
)
from src.solvers.numba_gated_3b import _INT64_SAFE_LIMIT
from src.solvers.ssa_dag import SSADag
from src.solvers.struct_dag_5a import (
    _extract_empirical_hubs,
    _extract_empirical_spine,
    solve_structured_v2,
)
from src.store import SolutionStore
from src.verifier import verify_program


def _round_div(num: int, den: int) -> int:
    """Exact arbitrary-precision nearest-integer division (no IEEE-754 float64 loss > 2^53)."""
    if num >= 0:
        return (2 * num + den) // (2 * den)
    return -((2 * (-num) + den) // (2 * den))


def extract_factored_target_forms(
    targets: Sequence[int],
    bases: Sequence[int],
    vlim: int,
    *,
    fac_cache: dict[int, tuple[int, ...]] | None = None,
) -> dict[int, list[tuple[str, int, int, int, int]]]:
    """Extract compact factored target decompositions over L2/L1 bases.

    Returns mapping `target -> list[form]` where each form is one of:
      - `('inner', base, d1, q, d2)`: `t = (base + d1) * q + d2`
      - `('split', base, q1, s1, q2)`: `t = (base * q1 + s1) * q2`  (exact `gcd(q, r)`)
      - `('multihop', base, q1, q2, r)`: `t = (base * q1) * q2 + r` (`q = q1 * q2`, smooth split)
    All intermediate values are strictly verified to lie in `[1, vlim]`.
    """
    if fac_cache is None:
        fac_cache = {}
    out: dict[int, list[tuple[str, int, int, int, int]]] = {}
    valid_bases = sorted({b for b in bases if 1000 <= b <= vlim})
    if not valid_bases:
        return out

    for t in targets:
        forms: list[tuple[tuple[int, int, int], tuple[str, int, int, int, int]]] = []
        for b in valid_bases:
            if b > t:
                continue
            q = _round_div(t, b)
            if q < 2 or q > 10**8:
                continue
            r = t - q * b

            # 1. Exact/near inner-offset: t = (b + d1) * q + d2
            if q >= 4 and abs(r) >= q:
                d1 = _round_div(r, q)
                d2 = r - d1 * q
                b_sh = b + d1
                if (
                    1 <= abs(d1) <= 32_768
                    and abs(d2) <= min(2048, max(32, q // 4))
                    and 1 <= b_sh <= vlim
                    and b_sh * q <= vlim
                    and b_sh * q + d2 == t
                ):
                    sc = (
                        0 if d2 == 0 else (1 if abs(d2) <= 32 else 2),
                        abs(d1).bit_length() + q.bit_length(),
                        abs(d2),
                    )
                    forms.append((sc, ("inner", b, d1, q, d2)))

            # 2. Exact factored quotient-remainder: t = (b * q1 + s1) * q2
            if q >= 4 and r != 0:
                g = math.gcd(q, abs(r))
                if g >= 4:
                    q1 = q // g
                    s1 = r // g
                    mid = b * q1 + s1
                    if (
                        abs(s1) <= 64
                        and 1 <= mid <= vlim
                        and mid * g == t
                    ):
                        sc = (
                            0 if abs(s1) <= 16 else 1,
                            q1.bit_length() + g.bit_length() + abs(s1).bit_length(),
                            abs(s1),
                        )
                        forms.append((sc, ("split", b, q1, s1, g)))

            # 3. Multi-hop quotient split for large targets: t = (b * q1) * q2 + r
            if q >= 4096 and abs(r) <= 200_000 and t.bit_length() >= 44:
                fac = factorize_int(q, fac_cache)
                if len(fac) >= 2 and max(fac) <= 65_536:
                    # Partition prime factors into balanced (q1, q2) with both <= 65_536
                    q1 = 1
                    q2 = 1
                    for pr in sorted(fac, reverse=True):
                        if q1 <= q2:
                            q1 *= pr
                        else:
                            q2 *= pr
                    if 2 <= q1 <= 65_536 and 2 <= q2 <= 65_536 and b * q1 <= vlim and b * q1 * q2 <= vlim:
                        sc = (
                            1 if abs(r) <= 4096 else 2,
                            q1.bit_length() + q2.bit_length() + abs(r).bit_length(),
                            abs(r),
                        )
                        forms.append((sc, ("multihop", b, q1, q2, r)))

        if forms:
            forms.sort(key=lambda row: row[0])
            out[t] = [f for _, f in forms[:3]]
    return out


def extract_target_to_target_shifted_products(
    targets: Sequence[int],
    vlim: int,
) -> list[tuple[int, int, int, int, int]]:
    """Find shifted target-to-target product edges `t_j = (t_i + d1) * q + d2`.

    Returns list of `(t_i, t_j, d1, q, d2)` with `|d1| <= 256, |d2| <= 256, 2 <= q <= 200_000`,
    strictly verifying `1 <= t_i + d1 <= vlim` and `(t_i + d1) * q <= vlim`.
    """
    ts = sorted({t for t in targets if 1000 <= t <= vlim})
    edges: list[tuple[tuple[int, int, int], tuple[int, int, int, int, int]]] = []
    for i, ti in enumerate(ts):
        for j in range(i + 1, len(ts)):
            tj = ts[j]
            q = _round_div(tj, ti)
            if q < 2 or q > 200_000:
                continue
            r = tj - q * ti
            d1 = _round_div(r, q)
            d2 = r - d1 * q
            t_sh = ti + d1
            if (
                abs(d1) <= 256
                and abs(d2) <= 256
                and 1 <= t_sh <= vlim
                and t_sh * q <= vlim
                and t_sh * q + d2 == tj
            ):
                sc = (
                    (0 if d1 == 0 else 1) + (0 if d2 == 0 else 1),
                    q.bit_length(),
                    abs(d1) + abs(d2),
                )
                edges.append((sc, (ti, tj, d1, q, d2)))
    edges.sort(key=lambda row: row[0])
    # Keep at most one best incoming edge per dst target `tj`
    seen_dst: set[int] = set()
    best_edges: list[tuple[int, int, int, int, int]] = []
    for _, edge in edges:
        if edge[1] not in seen_dst:
            seen_dst.add(edge[1])
            best_edges.append(edge)
    return best_edges


def mine_factored_and_multihop_blueprint_8a(
    puzzle: Puzzle,
    *,
    fac_cache: dict[int, tuple[int, ...]] | None = None,
) -> dict[str, Any]:
    """Augment Track 7B blueprint with factored inner-offset forms, multi-hop L2*q1*q2 hubs,
    shifted target-to-target products, and global small-constant pool anchors.
    """
    if fac_cache is None:
        fac_cache = {}
    bp = dict(mine_target_rooted_shared_blueprint(puzzle, fac_cache=fac_cache))
    ts = sorted(set(puzzle.remaining_targets))
    if len(ts) < 3:
        bp["factored_forms"] = {}
        bp["t2t_shifted"] = []
        bp["small_pool"] = []
        bp["factored_hubs"] = []
        return bp

    vlim = puzzle.value_limit
    tset = set(ts)
    l1_roots: list[int] = list(bp.get("l1_roots", []))
    l2_prods: list[int] = list(bp.get("l2_prods", []))
    target_roots: list[int] = list(bp.get("target_roots", []))
    extra_bases = list(bp.get("twohop_hubs", [])) + list(bp.get("shifted_parents", []))
    bases_set = set(l2_prods) | set(l1_roots) | set(target_roots) | set(extra_bases)
    if not bases_set and len(ts) >= 4:
        # Fallback shifted-GCD base miner for NO_L1 shared hubs (e.g., single L2 with small shifts <= 12)
        gcd_cnt: Counter[int] = Counter()
        small_sh = (0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6, 7, -7, 8, -8, 10, -10, 11, -11, 12, -12)
        sample_ts = ts[:14]
        for i in range(len(sample_ts)):
            for j in range(i + 1, len(sample_ts)):
                for s1 in small_sh[:15]:
                    v1 = sample_ts[i] + s1
                    if v1 < 1000 or v1 > vlim:
                        continue
                    for s2 in small_sh[:15]:
                        v2 = sample_ts[j] + s2
                        if v2 < 1000 or v2 > vlim:
                            continue
                        g = math.gcd(v1, v2)
                        if 1000 <= g <= vlim and g < sample_ts[i]:
                            gcd_cnt[g] += 1
        for gv, cnt in gcd_cnt.most_common(4):
            if cnt >= 2:
                bases_set.add(gv)
                if gv not in l2_prods:
                    l2_prods.append(gv)
        bp["l2_prods"] = l2_prods
    bases = sorted(bases_set)

    factored_forms = extract_factored_target_forms(ts, bases, vlim, fac_cache=fac_cache)
    t2t_shifted = extract_target_to_target_shifted_products(ts, vlim)

    # Tally global small-constant pool (<= 65_536) across factored forms, L2 quotients, and small remainders
    small_votes: Counter[int] = Counter()
    hub_votes: Counter[int] = Counter()
    small_rems: list[int] = []

    for b in l2_prods:
        for t in ts:
            if b > t:
                continue
            q = _round_div(t, b)
            r = t - q * b
            if 1 <= q <= 65_536 and abs(r) <= 20_000:
                if q >= 3:
                    small_votes[q] += 3
                ar = abs(r)
                if 3 <= ar <= 16_384:
                    small_votes[ar] += 1
                    small_rems.append(ar)

    for _, forms in factored_forms.items():
        kind, b, p1, p2, p3 = forms[0]
        if kind == "inner":
            d1, q, d2 = p1, p2, p3
            if 3 <= q <= 65_536:
                small_votes[q] += 5
            if 3 <= abs(d1) <= 32_768:
                small_votes[abs(d1)] += 4
            if 3 <= abs(d2) <= 2048:
                small_votes[abs(d2)] += 2
            b_sh = b + d1
            if 64 <= b_sh <= vlim and b_sh not in tset:
                hub_votes[b_sh] += 4
        elif kind == "split":
            q1, s1, q2 = p1, p2, p3
            if 3 <= q1 <= 65_536:
                small_votes[q1] += 4
            if 3 <= q2 <= 65_536:
                small_votes[q2] += 5
            if 3 <= abs(s1) <= 64:
                small_votes[abs(s1)] += 2
            mid = b * q1 + s1
            if 64 <= mid <= vlim and mid not in tset:
                hub_votes[mid] += 4
        elif kind == "multihop":
            q1, q2, r = p1, p2, p3
            if 3 <= q1 <= 65_536:
                small_votes[q1] += 4
            if 3 <= q2 <= 65_536:
                small_votes[q2] += 4
            mid = b * q1
            if 64 <= mid <= vlim and mid not in tset:
                hub_votes[mid] += 3
            if abs(r) <= 16_384:
                small_rems.append(abs(r))

    for _, _, d1, q, d2 in t2t_shifted:
        if 3 <= q <= 65_536:
            small_votes[q] += 5
        if 3 <= abs(d1) <= 256:
            small_votes[abs(d1)] += 2
        if 3 <= abs(d2) <= 256:
            small_votes[abs(d2)] += 2

    # Also mine recurring differences/GCDs among small remainders (e.g., 7294 = 7238 + 56)
    uniq_rems = sorted(set(small_rems))[:32]
    diff_cnt: Counter[int] = Counter()
    for i in range(len(uniq_rems)):
        for j in range(i + 1, len(uniq_rems)):
            diff = uniq_rems[j] - uniq_rems[i]
            if 4 <= diff <= 8192:
                diff_cnt[diff] += 1
            g = math.gcd(uniq_rems[i], uniq_rems[j])
            if 4 <= g <= 8192:
                diff_cnt[g] += 1
    for dv, cnt in diff_cnt.most_common(12):
        if cnt >= 2:
            small_votes[dv] += cnt * 2

    starts_set = set(puzzle.starting_values)
    small_pool: list[int] = []
    for val, sc in small_votes.most_common(48):
        if sc < 3 or val < 24 or val in starts_set or val > min(65_536, vlim):
            continue
        small_pool.append(val)
        if len(small_pool) >= 12:
            break

    factored_hubs: list[int] = []
    seen_h = set(l1_roots) | set(l2_prods) | starts_set | tset
    for hv, _ in hub_votes.most_common(16):
        if hv not in seen_h and 64 <= hv <= vlim:
            seen_h.add(hv)
            factored_hubs.append(hv)
            if len(factored_hubs) >= 8:
                break

    bp["factored_forms"] = factored_forms
    bp["t2t_shifted"] = t2t_shifted
    bp["small_pool"] = small_pool
    bp["factored_hubs"] = factored_hubs
    return bp


def _emit_add_signed(dag: SSADag, base_nid: int, delta: int, vlim: int, *, max_atom_ops: int = 2) -> int | None:
    """Emit `base_val + delta` into `dag`, building `abs(delta)` in <= `max_atom_ops` if needed."""
    if delta == 0:
        return base_nid
    bval = dag.nodes[base_nid].val
    target = bval + delta
    if target < 1 or target > vlim:
        return None
    if target in dag.val_to_node:
        return dag.val_to_node[target]
    ad = abs(delta)
    if ad not in dag.val_to_node:
        if not _try_emit_small_atom(dag, ad, max_atom_ops, vlim):
            return None
    d_nid = dag.val_to_node[ad]
    if delta > 0:
        return dag.add_op("+", base_nid, d_nid)
    return dag.add_op("-", base_nid, d_nid)


def synthesize_factored_prefix_dag_8a(
    puzzle: Puzzle,
    bp8a: dict[str, Any],
    *,
    beam_width: int = 28,
) -> SSADag:
    """Build an unpruned prefix `SSADag` co-synthesizing L1 roots + small-constant pool + L2
    + high-confidence factored inner-offset / split / target-to-target targets.
    """
    vlim = puzzle.value_limit
    l1_roots: list[int] = list(bp8a.get("l1_roots", []))
    l2_prods: list[int] = list(bp8a.get("l2_prods", []))
    target_roots: list[int] = list(bp8a.get("target_roots", []))
    mult_spine: list[int] = list(bp8a.get("mult_spine", []))
    small_pool: list[int] = list(bp8a.get("small_pool", []))

    fe_targets: list[int] = []
    if l1_roots:
        fe_targets.extend(l1_roots[:4])
        # Add only non-trivial shared multipliers/offsets (>= 32) so L1 roots are never starved!
        fe_targets.extend([x for x in small_pool[:4] if x >= 32 and x not in fe_targets])
    else:
        fe_targets.extend(target_roots[:3])
        fe_targets.extend([x for x in small_pool[:4] if x >= 32 and x not in fe_targets])
        fe_targets.extend([x for x in mult_spine[:2] if x >= 24 and x not in fe_targets])

    dag = (
        beam_synthesize_joint_frontend(puzzle, fe_targets, beam_width=beam_width, max_steps=40)
        if fe_targets
        else SSADag(puzzle)
    )
    # If l1_roots exist and joint frontend couldn't build all of them, retry cleanly on l1_roots alone!
    if l1_roots and any(r not in dag.val_to_node for r in l1_roots[:4]):
        dag = beam_synthesize_joint_frontend(puzzle, l1_roots[:4], beam_width=beam_width, max_steps=36)
        if any(r not in dag.val_to_node for r in l1_roots[:4]):
            return SSADag(puzzle)

    # Materialize L2 products & scaled hubs available in 1 op
    for pr in l2_prods:
        if pr in dag.val_to_node or pr > vlim:
            continue
        for r in l1_roots:
            if r in dag.val_to_node and pr % r == 0 and (pr // r) in dag.val_to_node:
                dag.add_op("*", dag.val_to_node[r], dag.val_to_node[pr // r])
                break
    for h_val, pr, g in bp8a.get("scaled_hubs", []):
        if h_val not in dag.val_to_node and h_val <= vlim:
            if pr in dag.val_to_node and g in dag.val_to_node:
                dag.add_op("*", dag.val_to_node[pr], dag.val_to_node[g])

    # Emit clean factored targets whose base is already present and small constants cost <= 2 ops
    factored_forms: dict[int, list[tuple[str, int, int, int, int]]] = bp8a.get("factored_forms", {})
    for t in sorted(factored_forms):
        if t in dag.val_to_node:
            continue
        for kind, b, p1, p2, p3 in factored_forms[t]:
            if b not in dag.val_to_node:
                continue
            b_nid = dag.val_to_node[b]
            if kind == "inner":
                d1, q, d2 = p1, p2, p3
                if abs(d1) > 4096 and abs(d1) not in dag.val_to_node:
                    continue
                if q > 16_384 and q not in dag.val_to_node:
                    continue
                if abs(d2) > 512 and abs(d2) not in dag.val_to_node:
                    continue
                # Ensure small constants exist before mutating b_sh (prevent dead speculative nodes)
                if q not in dag.val_to_node and not _try_emit_small_atom(dag, q, 2, vlim):
                    continue
                if abs(d1) > 0 and abs(d1) not in dag.val_to_node and not _try_emit_small_atom(dag, abs(d1), 2, vlim):
                    continue
                if abs(d2) > 0 and abs(d2) not in dag.val_to_node and not _try_emit_small_atom(dag, abs(d2), 2, vlim):
                    continue
                n_sh = _emit_add_signed(dag, b_nid, d1, vlim, max_atom_ops=1)
                if n_sh is None or dag.nodes[n_sh].val * q > vlim:
                    continue
                n_mul = dag.add_op("*", n_sh, dag.val_to_node[q])
                _emit_add_signed(dag, n_mul, d2, vlim, max_atom_ops=1)
                if t in dag.val_to_node:
                    break
            elif kind == "split":
                q1, s1, q2 = p1, p2, p3
                if q1 > 16_384 and q1 not in dag.val_to_node:
                    continue
                if q2 > 16_384 and q2 not in dag.val_to_node:
                    continue
                if q1 > 1 and q1 not in dag.val_to_node and not _try_emit_small_atom(dag, q1, 2, vlim):
                    continue
                if q2 not in dag.val_to_node and not _try_emit_small_atom(dag, q2, 2, vlim):
                    continue
                if abs(s1) > 0 and abs(s1) not in dag.val_to_node and not _try_emit_small_atom(dag, abs(s1), 2, vlim):
                    continue
                n_cur = b_nid if q1 == 1 else dag.add_op("*", b_nid, dag.val_to_node[q1])
                n_mid = _emit_add_signed(dag, n_cur, s1, vlim, max_atom_ops=1)
                if n_mid is None or dag.nodes[n_mid].val * q2 > vlim:
                    continue
                dag.add_op("*", n_mid, dag.val_to_node[q2])
                if t in dag.val_to_node:
                    break

    # Emit shifted target-to-target products if source target is already materialized
    for ti, tj, d1, q, d2 in bp8a.get("t2t_shifted", []):
        if tj in dag.val_to_node or ti not in dag.val_to_node:
            continue
        if q > 65_536 and q not in dag.val_to_node:
            continue
        if q not in dag.val_to_node and not _try_emit_small_atom(dag, q, 2, vlim):
            continue
        if abs(d1) > 0 and abs(d1) not in dag.val_to_node and not _try_emit_small_atom(dag, abs(d1), 1, vlim):
            continue
        if abs(d2) > 0 and abs(d2) not in dag.val_to_node and not _try_emit_small_atom(dag, abs(d2), 1, vlim):
            continue
        n_sh = _emit_add_signed(dag, dag.val_to_node[ti], d1, vlim, max_atom_ops=1)
        if n_sh is None or dag.nodes[n_sh].val * q > vlim:
            continue
        n_mul = dag.add_op("*", n_sh, dag.val_to_node[q])
        _emit_add_signed(dag, n_mul, d2, vlim, max_atom_ops=1)

    return dag


def solve_factored_struct_8a(
    puzzle: Puzzle,
    init_prog: Sequence[Instruction] | None = None,
    *,
    fac_cache: dict[int, tuple[int, ...]] | None = None,
    beam_width: int = 28,
    ruin_iters: int = 8,
    lns_time_cap: float = 14.0,
) -> tuple[list[Instruction] | None, str]:
    """Track 8A Factored Inner-Offset, Multi-Hop L2*q1*q2 & Small-Pool Co-Synthesis solver.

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

    bp8a = mine_factored_and_multihop_blueprint_8a(puzzle, fac_cache=fac_cache)
    has_signal = bool(
        bp8a.get("factored_forms")
        or bp8a.get("t2t_shifted")
        or bp8a.get("small_pool")
        or bp8a.get("l1_roots")
    )
    if not has_signal:
        return best_prog, "no_signal"

    targets_set = set(puzzle.remaining_targets)
    l1_roots: list[int] = list(bp8a.get("l1_roots", []))
    l2_prods: list[int] = list(bp8a.get("l2_prods", []))
    small_pool: list[int] = list(bp8a.get("small_pool", []))
    factored_hubs: list[int] = list(bp8a.get("factored_hubs", []))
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

    # Candidate 1: Co-synthesized Small-Pool + L1 + L2 + Factored Inner-Offset Prefix DAG -> Phase B!
    pref_dag = synthesize_factored_prefix_dag_8a(puzzle, bp8a, beam_width=beam_width)
    if pref_dag.op_count() > 0:
        for ord_m, sd in (("cheapest", 7), ("random_tie", 19)):
            pr, dg = solve_structured_v2(
                puzzle,
                blueprint=bp8a,
                init_dag=pref_dag,
                keep_init_dag_unpruned=True,
                override_spine=small_pool[:8] if small_pool else None,
                extra_hubs=factored_hubs[:6] if factored_hubs else None,
                extra_hubs_cost_cap=3,
                phase_b_order=ord_m,
                lns_passes=2,
                do_deep_lns=True,
                ruin_iters=max(4, ruin_iters // 2),
                lns_time_cap=lns_time_cap * 0.6,
                seed=sd,
                fac_cache=fac_cache,
                return_dag=True,
            )
            _try(pr, dg, f"fac8a_{ord_m[:3]}")

    # Candidate 2: Small-pool spine override + factored composite hubs with master/joint front-end
    if small_pool or factored_hubs:
        fe_mode = "master_chain_trim" if bp8a.get("master_root") is not None else "joint"
        comb_hubs = list(dict.fromkeys(factored_hubs + list(bp8a.get("twohop_hubs", [])) + list(bp8a.get("shifted_parents", []))))[:10]
        pr, dg = solve_structured_v2(
            puzzle,
            blueprint=bp8a,
            override_spine=small_pool[:10] if small_pool else None,
            extra_hubs=comb_hubs if comb_hubs else None,
            extra_hubs_cost_cap=3,
            frontend_mode=fe_mode,
            phase_b_order="cheapest",
            prebuild_l2=True,
            prebuild_hubs=True,
            lns_passes=2,
            do_deep_lns=True,
            ruin_iters=max(4, ruin_iters // 2),
            lns_time_cap=lns_time_cap * 0.6,
            seed=13,
            fac_cache=fac_cache,
            return_dag=True,
        )
        _try(pr, dg, "pool8a_che")

    # Candidate 3: Empirical polish + 1-round shared-core reboot if strictly improved
    if best_prog is not None and best_dag is not None and best_tag != "init":
        emp_sp = _extract_empirical_spine(best_dag, targets_set, l1_roots, max_nodes=8)
        emp_hb = _extract_empirical_hubs(best_dag, targets_set, l1_roots, l2_prods, max_hubs=6)
        pr_p, dg_p = solve_structured_v2(
            puzzle,
            blueprint=bp8a,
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
        _try(pr_p, dg_p, f"{best_tag}+pol8a")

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


def _worker_8a(args: tuple[Puzzle, list[Instruction], int, int, float]) -> tuple[str, int, list[Instruction] | None, str, float]:
    puzzle, init_prog, beam_width, ruin_iters, lns_time_cap = args
    t0 = time.perf_counter()
    new_prog, tag = solve_factored_struct_8a(
        puzzle, init_prog, beam_width=beam_width, ruin_iters=ruin_iters, lns_time_cap=lns_time_cap
    )
    return puzzle.id, len(init_prog), new_prog, tag, time.perf_counter() - t0


def run_phase8a_cpu_sweep(
    puzzles_csv: Path,
    store_dir: Path,
    *,
    family: str = "shared_dag",
    min_bits: int = 10,
    max_bits: int = 64,
    only_ids: set[str] | None = None,
    start_idx: int = 0,
    limit: int = 0,
    workers: int = 6,
    beam_width: int = 28,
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
        f"[phase8a_fac] family={family} bits=[{min_bits}..{max_bits}] n={len(tasks)} workers={workers} bw={beam_width}",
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
            ur = store.update(by_id[pid], new_prog, solver=f"phase8a_{tag}")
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
            _handle(*_worker_8a(t))
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=warmup_numba_4a) as ex:
            futs = [ex.submit(_worker_8a, t) for t in tasks]
            for fut in as_completed(futs):
                _handle(*fut.result())

    new_total = int(store.summary(all_puzzles)["total_steps"])
    print(
        f"[phase8a_fac] DONE in {time.perf_counter()-t_all:.1f}s | "
        f"improved={improved}/{len(tasks)} saved=-{saved} | NEW TOTAL={new_total:,}",
        flush=True,
    )
    return {"improved": improved, "saved": saved, "total_steps": new_total}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Phase 8A Factored Inner-Offset & Small-Pool Structured Solver")
    ap.add_argument("--puzzles", type=Path, default=Path("data/puzzles.csv"))
    ap.add_argument("--store", type=Path, default=Path("best_solutions/scored"))
    ap.add_argument("--family", type=str, default="shared_dag")
    ap.add_argument("--min-bits", type=int, default=10)
    ap.add_argument("--max-bits", type=int, default=64)
    ap.add_argument("--only", type=str, default=None)
    ap.add_argument("--start-idx", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--beam-width", type=int, default=28)
    ap.add_argument("--ruin-iters", type=int, default=8)
    ap.add_argument("--lns-time-cap", type=float, default=14.0)
    args = ap.parse_args(argv)
    only_set = {x.strip() for x in args.only.split(",") if x.strip()} if args.only else None
    run_phase8a_cpu_sweep(
        args.puzzles,
        args.store,
        family=args.family,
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
