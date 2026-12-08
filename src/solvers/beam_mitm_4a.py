from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import math
import os
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from numba import njit

from ..eda import extract_features
from ..models import Instruction, Puzzle, load_puzzles
from ..store import SolutionStore
from ..verifier import verify_program
from .dag_2b import (
    _balanced_factor_splits,
    build_ssa_dictionary,
    emit_synth_plan_to_ssa,
    factorize_int,
)
from .multibase_2a import MultiBaseBeamPlanner
from .numba_gated_3b import (
    _INT64_SAFE_LIMIT,
    _bsearch_ge,
    _h64,
    _ht_get_bloom,
    build_unified_S,
    compile_best_ssa,
    prune_dag_excluding,
    reachable_op_count,
    warmup_numba_3b,
)
from .ssa_dag import SSADag, _schedule_dag_low_pressure


# ---------------------------------------------------------------------------
# Numba Primitives: Sorted Mod-Matrix, 64KB S01 Bloom & Fast Unified-S
# ---------------------------------------------------------------------------

@njit(cache=True)
def build_mod_matrix(V: np.ndarray, max_div: np.int64) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For every divisor v = V[vi] in [2, max_div], precompute sorted residues (V[di] % v, di)."""
    nV = len(V)
    nD = 0
    for i in range(nV):
        if 2 <= V[i] <= max_div:
            nD += 1
    div_vi = np.empty(nD, dtype=np.int32)
    idx = 0
    for i in range(nV):
        if 2 <= V[i] <= max_div:
            div_vi[idx] = i
            idx += 1

    mod_vals = np.empty((nD, nV), dtype=np.int64)
    mod_di = np.empty((nD, nV), dtype=np.int16)
    tmp_r = np.empty(nV, dtype=np.int64)
    for k in range(nD):
        v = V[div_vi[k]]
        for j in range(nV):
            tmp_r[j] = V[j] % v
        order = np.argsort(tmp_r)
        for j in range(nV):
            oi = order[j]
            mod_vals[k, j] = tmp_r[oi]
            mod_di[k, j] = oi
    return div_vi, mod_vals, mod_di


@njit(cache=True)
def _bsearch_ge_row(mat: np.ndarray, row: int, n: int, target: np.int64) -> int:
    lo = 0
    hi = n
    while lo < hi:
        mid = (lo + hi) >> 1
        if mat[row, mid] < target:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(cache=True)
def build_s01_bloom(V: np.ndarray, s1_val: np.ndarray) -> np.ndarray:
    """Build a 64 KiB L1/L2-resident Bloom filter covering S_0 U S_1 (cost <= 1)."""
    bl = np.zeros(8192, dtype=np.uint64)  # 524,288 bits = 64 KiB
    for i in range(len(V)):
        h = _h64(V[i])
        b1 = h & np.int64(524287)
        bl[b1 >> 6] |= np.uint64(1) << np.uint64(b1 & 63)
        b2 = (h >> np.int64(20)) & np.int64(524287)
        bl[b2 >> 6] |= np.uint64(1) << np.uint64(b2 & 63)
    for i in range(len(s1_val)):
        h = _h64(s1_val[i])
        b1 = h & np.int64(524287)
        bl[b1 >> 6] |= np.uint64(1) << np.uint64(b1 & 63)
        b2 = (h >> np.int64(20)) & np.int64(524287)
        bl[b2 >> 6] |= np.uint64(1) << np.uint64(b2 & 63)
    return bl


@njit(cache=True)
def _bloom512_has(v: np.int64, bl: np.ndarray) -> bool:
    h = _h64(v)
    b1 = h & np.int64(524287)
    if (bl[b1 >> 6] & (np.uint64(1) << np.uint64(b1 & 63))) == np.uint64(0):
        return False
    b2 = (h >> np.int64(20)) & np.int64(524287)
    if (bl[b2 >> 6] & (np.uint64(1) << np.uint64(b2 & 63))) == np.uint64(0):
        return False
    return True


@njit(cache=True)
def search_unified_S_fast(
    T: np.int64,
    e_cost: np.ndarray,
    e_pen: np.ndarray,
    s_val: np.ndarray,
    s_eid: np.ndarray,
    s_cost: np.ndarray,
    s_pen: np.ndarray,
    bloom: np.ndarray,
    bl01: np.ndarray,
    ht_k: np.ndarray,
    ht_eid: np.ndarray,
    limit: np.int64,
    cap_ops: int,
    win_rad: int = 1,
) -> tuple[int, int, int, int, int, int, int]:
    """Cost-filtered exact (S op S) +- S search accelerated by 64 KiB bl01 filter."""
    ht_mask = np.int64(len(ht_k) - 1)
    nS = len(s_val)
    max_S = s_val[nS - 1] if nS > 0 else np.int64(0)

    best_c = cap_ops + 1
    best_pen = 1_000_000_000
    be1 = -1
    be2 = -1
    bop = -1
    be3 = -1
    bs3 = 0

    e0 = _ht_get_bloom(T, bloom, ht_k, ht_eid, ht_mask)
    if e0 != -1:
        c0 = int(e_cost[e0])
        if c0 <= cap_ops:
            return c0, int(e_pen[e0]), e0, -1, -1, -1, 0

    if nS == 0:
        return best_c, best_pen, be1, be2, bop, be3, bs3

    hi_T = _bsearch_ge(s_val, T)
    if hi_T >= nS:
        hi_T = nS - 1

    # 1. S[l] + S[r] ~ T
    l = 0
    r = hi_T
    while l <= r:
        sl = s_val[l]
        c1 = int(s_cost[l])
        if c1 + 1 <= best_c:
            p1 = int(s_pen[l])
            r_lo = r - win_rad if r - win_rad > l else l
            r_hi = r + win_rad if r + win_rad < nS else nS - 1
            for rr in range(r_lo, r_hi + 1):
                sr_v = s_val[rr]
                if sl > limit - sr_v:
                    break
                bc = c1 + int(s_cost[rr]) + 1
                if bc > best_c:
                    continue
                s = sl + sr_v
                err = T - s if T >= s else s - T
                if err == 0:
                    pen = p1 + int(s_pen[rr])
                    if bc < best_c or (bc == best_c and pen < best_pen):
                        best_c = bc
                        best_pen = pen
                        be1 = int(s_eid[l])
                        be2 = int(s_eid[rr])
                        bop = 0
                        be3 = -1
                        bs3 = 0
                elif bc + 1 <= best_c and err <= max_S:
                    rem_e3 = best_c - bc - 1
                    if rem_e3 <= 1 and not _bloom512_has(err, bl01):
                        continue
                    e3 = _ht_get_bloom(err, bloom, ht_k, ht_eid, ht_mask)
                    if e3 != -1 and int(e_cost[e3]) <= rem_e3:
                        tc = bc + int(e_cost[e3]) + 1
                        pen3 = p1 + int(s_pen[rr]) + int(e_pen[e3])
                        if tc < best_c or (tc == best_c and pen3 < best_pen):
                            best_c = tc
                            best_pen = pen3
                            be1 = int(s_eid[l])
                            be2 = int(s_eid[rr])
                            bop = 0
                            be3 = e3
                            bs3 = 1 if T > s else -1
        sr_v = s_val[r]
        if sl > limit - sr_v:
            r -= 1
            continue
        s = sl + sr_v
        if s < T:
            l += 1
        elif s > T:
            r -= 1
        else:
            l += 1
            r -= 1

    # 2. S[r] - S[l] ~ T
    l = 0
    r = _bsearch_ge(s_val, T)
    while l < nS and r < nS:
        if r <= l:
            r = l + 1
            if r >= nS:
                break
        sl = s_val[l]
        c1 = int(s_cost[l])
        if c1 + 1 <= best_c:
            p1 = int(s_pen[l])
            r_lo = r - win_rad if r - win_rad > l + 1 else l + 1
            r_hi = r + win_rad if r + win_rad < nS else nS - 1
            for rr in range(r_lo, r_hi + 1):
                bc = c1 + int(s_cost[rr]) + 1
                if bc > best_c:
                    continue
                diff = s_val[rr] - sl
                err = T - diff if T >= diff else diff - T
                if err == 0:
                    pen = p1 + int(s_pen[rr])
                    if bc < best_c or (bc == best_c and pen < best_pen):
                        best_c = bc
                        best_pen = pen
                        be1 = int(s_eid[rr])
                        be2 = int(s_eid[l])
                        bop = 1
                        be3 = -1
                        bs3 = 0
                elif bc + 1 <= best_c and err <= max_S:
                    rem_e3 = best_c - bc - 1
                    if rem_e3 <= 1 and not _bloom512_has(err, bl01):
                        continue
                    e3 = _ht_get_bloom(err, bloom, ht_k, ht_eid, ht_mask)
                    if e3 != -1 and int(e_cost[e3]) <= rem_e3:
                        tc = bc + int(e_cost[e3]) + 1
                        pen3 = p1 + int(s_pen[rr]) + int(e_pen[e3])
                        if tc < best_c or (tc == best_c and pen3 < best_pen):
                            best_c = tc
                            best_pen = pen3
                            be1 = int(s_eid[rr])
                            be2 = int(s_eid[l])
                            bop = 1
                            be3 = e3
                            bs3 = 1 if T > diff else -1
        diff = s_val[r] - sl
        if diff < T:
            r += 1
        elif diff > T:
            l += 1
        else:
            l += 1
            r += 1

    # 3. S[l] * S[r] ~ T (hoisted max_b = limit // a)
    l = 0
    r = hi_T
    prev_l = -1
    max_b = limit
    while l <= r:
        a = s_val[l]
        if l != prev_l:
            max_b = limit // a
            prev_l = l
        b = s_val[r]
        if b > max_b:
            r -= 1
            continue
        c1 = int(s_cost[l])
        if c1 + 1 <= best_c:
            p1 = int(s_pen[l])
            r_lo = r - win_rad if r - win_rad > l else l
            r_hi = r + win_rad if r + win_rad < nS else nS - 1
            for rr in range(r_lo, r_hi + 1):
                bv = s_val[rr]
                if bv > max_b:
                    break
                bc = c1 + int(s_cost[rr]) + 1
                if bc > best_c:
                    continue
                prod = a * bv
                err = T - prod if T >= prod else prod - T
                if err == 0:
                    pen = p1 + int(s_pen[rr])
                    if bc < best_c or (bc == best_c and pen < best_pen):
                        best_c = bc
                        best_pen = pen
                        be1 = int(s_eid[l])
                        be2 = int(s_eid[rr])
                        bop = 2
                        be3 = -1
                        bs3 = 0
                elif bc + 1 <= best_c and err <= max_S:
                    rem_e3 = best_c - bc - 1
                    if rem_e3 <= 1 and not _bloom512_has(err, bl01):
                        continue
                    e3 = _ht_get_bloom(err, bloom, ht_k, ht_eid, ht_mask)
                    if e3 != -1 and int(e_cost[e3]) <= rem_e3:
                        tc = bc + int(e_cost[e3]) + 1
                        pen3 = p1 + int(s_pen[rr]) + int(e_pen[e3])
                        if tc < best_c or (tc == best_c and pen3 < best_pen):
                            best_c = tc
                            best_pen = pen3
                            be1 = int(s_eid[l])
                            be2 = int(s_eid[rr])
                            bop = 2
                            be3 = e3
                            bs3 = 1 if T > prod else -1
        prod = a * b
        if prod < T:
            l += 1
        elif prod > T:
            r -= 1
        else:
            l += 1
            r -= 1

    return best_c, best_pen, be1, be2, bop, be3, bs3


# ---------------------------------------------------------------------------
# Phase 4A Core Kernel: Bidirectional SSA-Gated Backward Beam MITM
# ---------------------------------------------------------------------------

@njit(cache=True)
def backward_beam_mitm_4a(
    T: np.int64,
    V: np.ndarray,
    V_pen: np.ndarray,
    div_vi: np.ndarray,
    mod_vals: np.ndarray,
    mod_di: np.ndarray,
    e_cost: np.ndarray,
    e_pen: np.ndarray,
    s_val: np.ndarray,
    s_eid: np.ndarray,
    s_cost: np.ndarray,
    s_pen: np.ndarray,
    s1_val: np.ndarray,
    s1_eid: np.ndarray,
    bloom: np.ndarray,
    ht_k: np.ndarray,
    ht_eid: np.ndarray,
    limit: np.int64,
    cap_ops: int,
    beam_w: int = 112,
    enable_twosum: bool = True,
    enable_s_divmod: bool = True,
    enable_s2_s1_term: bool = True,
) -> tuple[
    int,
    int,
    int,
    int,
    int,
    int,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.int64,
]:
    """Bidirectional SSA-gated Backward Beam MITM meeting S = S_0 U S_1 U S_2.

    Terminal hit encoding (`term_op`):
      - 0: S[leaf_eid]
      - 1..5: S[leaf_eid] (+, -, r-, *, /) V[term_arg]
      - 11..13: S[leaf_eid] (+, -, r-) S[term_arg] (S_2 +- S_1, division-free!)

    Step encoding (`rec_kind`):
      - 1/2/3/4/5: +v, -v, v-x, *v, sq
      - 6/7: *v + d, *v - d (O(log|V|) sorted mod-matrix divmod)
      - 8/9/10: +S, -S, S-x
      - 11..14: *v +- (b +- c) (O(|V|) two-pointer Two-Sum mod v)
      - 15/16/17: *S[a] + S[b], *S[a] - S[b], *S[a] (full-S / S_1 divmod jump)
    """
    ht_mask = np.int64(len(ht_k) - 1)
    nV = len(V)
    nD = len(div_vi)
    nS = len(s_val)
    nS1 = len(s1_val)
    max_g = cap_ops
    if max_g > 13:
        max_g = 13

    e0 = _ht_get_bloom(T, bloom, ht_k, ht_eid, ht_mask)
    if e0 != -1 and int(e_cost[e0]) <= cap_ops:
        return (
            int(e_cost[e0]),
            int(e_pen[e0]),
            e0,
            0,
            -1,
            -1,
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int8),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int64),
            np.int64(0),
        )

    pool_cap = beam_w * 48 + 1024
    max_nodes = (max_g + 1) * beam_w + 64
    rec_x = np.empty(max_nodes, dtype=np.int64)
    rec_pen = np.empty(max_nodes, dtype=np.int32)
    rec_par = np.empty(max_nodes, dtype=np.int32)
    rec_kind = np.empty(max_nodes, dtype=np.int8)
    rec_a = np.empty(max_nodes, dtype=np.int32)
    rec_b = np.empty(max_nodes, dtype=np.int32)
    rec_c = np.empty(max_nodes, dtype=np.int32)

    cand_x = np.empty((max_g + 1, pool_cap), dtype=np.int64)
    cand_pen = np.empty((max_g + 1, pool_cap), dtype=np.int32)
    cand_par = np.empty((max_g + 1, pool_cap), dtype=np.int32)
    cand_kind = np.empty((max_g + 1, pool_cap), dtype=np.int8)
    cand_a = np.empty((max_g + 1, pool_cap), dtype=np.int32)
    cand_b = np.empty((max_g + 1, pool_cap), dtype=np.int32)
    cand_c = np.empty((max_g + 1, pool_cap), dtype=np.int32)
    cand_cnt = np.zeros(max_g + 1, dtype=np.int32)

    cand_x[0, 0] = T
    cand_pen[0, 0] = 0
    cand_par[0, 0] = -1
    cand_kind[0, 0] = 0
    cand_a[0, 0] = -1
    cand_b[0, 0] = -1
    cand_c[0, 0] = -1
    cand_cnt[0] = 1

    n_nodes = 0
    best_cost = cap_ops + 1
    best_pen = 1_000_000_000
    best_leaf_eid = -1
    best_term_op = 0
    best_term_arg = -1
    best_node = -1
    min_x_seen = T

    max_S = s_val[nS - 1] if nS > 0 else np.int64(0)
    max_V = V[nV - 1] if nV > 0 else np.int64(0)
    probe_thresh = np.int64(1) << np.int64(42)

    for g in range(max_g):
        if g > best_cost:
            break
        cc = int(cand_cnt[g])
        if cc == 0:
            continue

        xs = cand_x[g, :cc]
        order = np.argsort(xs)

        layer_start = n_nodes
        prev_x = np.int64(-1)
        kept = 0
        for oi in range(cc):
            idx = int(order[oi])
            xv = cand_x[g, idx]
            xp = int(cand_pen[g, idx])
            if xv <= 0 or xv > limit:
                continue
            if xv < min_x_seen:
                min_x_seen = xv
            if xv == prev_x:
                if kept > 0 and n_nodes > layer_start and rec_x[n_nodes - 1] == xv and xp < rec_pen[n_nodes - 1]:
                    rec_pen[n_nodes - 1] = xp
                    rec_par[n_nodes - 1] = cand_par[g, idx]
                    rec_kind[n_nodes - 1] = cand_kind[g, idx]
                    rec_a[n_nodes - 1] = cand_a[g, idx]
                    rec_b[n_nodes - 1] = cand_b[g, idx]
                    rec_c[n_nodes - 1] = cand_c[g, idx]
                continue
            prev_x = xv

            eh = _ht_get_bloom(xv, bloom, ht_k, ht_eid, ht_mask)
            if eh != -1:
                tc = g + int(e_cost[eh])
                tp = xp + int(e_pen[eh])
                if tc < best_cost or (tc == best_cost and tp < best_pen):
                    if n_nodes < max_nodes:
                        rec_x[n_nodes] = xv
                        rec_pen[n_nodes] = xp
                        rec_par[n_nodes] = cand_par[g, idx]
                        rec_kind[n_nodes] = cand_kind[g, idx]
                        rec_a[n_nodes] = cand_a[g, idx]
                        rec_b[n_nodes] = cand_b[g, idx]
                        rec_c[n_nodes] = cand_c[g, idx]
                        best_cost = tc
                        best_pen = tp
                        best_leaf_eid = eh
                        best_term_op = 0
                        best_term_arg = -1
                        best_node = n_nodes
                        n_nodes += 1
                continue

            if kept < beam_w and n_nodes < max_nodes:
                rec_x[n_nodes] = xv
                rec_pen[n_nodes] = xp
                rec_par[n_nodes] = cand_par[g, idx]
                rec_kind[n_nodes] = cand_kind[g, idx]
                rec_a[n_nodes] = cand_a[g, idx]
                rec_b[n_nodes] = cand_b[g, idx]
                rec_c[n_nodes] = cand_c[g, idx]
                n_nodes += 1
                kept += 1

        if g + 1 > best_cost:
            break

        layer_idx = 0
        for nid in range(layer_start, n_nodes):
            if nid == best_node and best_term_op == 0:
                continue
            x = rec_x[nid]
            xp = int(rec_pen[nid])
            layer_idx += 1

            # === 1. S-op-V TERMINAL PROBE (gated for speed!) ===
            if g + 1 <= best_cost and (x <= probe_thresh or layer_idx <= 20 or g >= best_cost - 3):
                can_addsub = (x <= max_S + max_V)
                for vi in range(nV):
                    vv = V[vi]
                    vp = int(V_pen[vi])
                    if can_addsub:
                        if vv < x:
                            sv = x - vv
                            if sv <= max_S:
                                eh = _ht_get_bloom(sv, bloom, ht_k, ht_eid, ht_mask)
                                if eh != -1:
                                    tc = g + 1 + int(e_cost[eh])
                                    tp = xp + vp + int(e_pen[eh])
                                    if tc < best_cost or (tc == best_cost and tp < best_pen):
                                        best_cost = tc
                                        best_pen = tp
                                        best_leaf_eid = eh
                                        best_term_op = 1
                                        best_term_arg = vi
                                        best_node = nid
                        elif vv > x:
                            sv = vv - x
                            if sv <= max_S:
                                eh = _ht_get_bloom(sv, bloom, ht_k, ht_eid, ht_mask)
                                if eh != -1:
                                    tc = g + 1 + int(e_cost[eh])
                                    tp = xp + vp + int(e_pen[eh])
                                    if tc < best_cost or (tc == best_cost and tp < best_pen):
                                        best_cost = tc
                                        best_pen = tp
                                        best_leaf_eid = eh
                                        best_term_op = 3
                                        best_term_arg = vi
                                        best_node = nid
                        if x <= limit - vv:
                            sv = x + vv
                            if sv <= max_S:
                                eh = _ht_get_bloom(sv, bloom, ht_k, ht_eid, ht_mask)
                                if eh != -1:
                                    tc = g + 1 + int(e_cost[eh])
                                    tp = xp + vp + int(e_pen[eh])
                                    if tc < best_cost or (tc == best_cost and tp < best_pen):
                                        best_cost = tc
                                        best_pen = tp
                                        best_leaf_eid = eh
                                        best_term_op = 2
                                        best_term_arg = vi
                                        best_node = nid
                    if vv >= 2 and vv < x and x % vv == 0:
                        sv = x // vv
                        if sv <= max_S:
                            eh = _ht_get_bloom(sv, bloom, ht_k, ht_eid, ht_mask)
                            if eh != -1:
                                tc = g + 1 + int(e_cost[eh])
                                tp = xp + vp + int(e_pen[eh])
                                if tc < best_cost or (tc == best_cost and tp < best_pen):
                                    best_cost = tc
                                    best_pen = tp
                                    best_leaf_eid = eh
                                    best_term_op = 4
                                    best_term_arg = vi
                                    best_node = nid
                    if vv >= 2 and x <= max_S // vv:
                        sv = x * vv
                        eh = _ht_get_bloom(sv, bloom, ht_k, ht_eid, ht_mask)
                        if eh != -1:
                            tc = g + 1 + int(e_cost[eh])
                            tp = xp + vp + int(e_pen[eh])
                            if tc < best_cost or (tc == best_cost and tp < best_pen):
                                best_cost = tc
                                best_pen = tp
                                best_leaf_eid = eh
                                best_term_op = 5
                                best_term_arg = vi
                                best_node = nid

            # === 2. DIVISION-FREE S_2 +- S_1 TERMINAL PROBE (~39-bit reach in 4 ops!) ===
            if (
                enable_s2_s1_term
                and nS1 > 0
                and g <= 4
                and layer_idx <= 6
                and g + 3 <= best_cost
                and x <= probe_thresh
            ):
                max_eh_c = best_cost - g - 2
                if max_eh_c >= 1:
                    hi_s1 = _bsearch_ge(s1_val, x + max_S)
                    if hi_s1 > nS1:
                        hi_s1 = nS1
                    for si in range(hi_s1):
                        s1v = s1_val[si]
                        if s1v < x:
                            sv = x - s1v
                            if sv <= max_S:
                                eh = _ht_get_bloom(sv, bloom, ht_k, ht_eid, ht_mask)
                                if eh != -1 and int(e_cost[eh]) <= max_eh_c:
                                    tc = g + 2 + int(e_cost[eh])
                                    eid1 = int(s1_eid[si])
                                    tp = xp + int(e_pen[eid1]) + int(e_pen[eh])
                                    if tc < best_cost or (tc == best_cost and tp < best_pen):
                                        best_cost = tc
                                        best_pen = tp
                                        best_leaf_eid = eh
                                        best_term_op = 11
                                        best_term_arg = eid1
                                        best_node = nid
                                        max_eh_c = best_cost - g - 2
                                        if max_eh_c < 1:
                                            break
                        elif s1v > x:
                            sv = s1v - x
                            if sv <= max_S:
                                eh = _ht_get_bloom(sv, bloom, ht_k, ht_eid, ht_mask)
                                if eh != -1 and int(e_cost[eh]) <= max_eh_c:
                                    tc = g + 2 + int(e_cost[eh])
                                    eid1 = int(s1_eid[si])
                                    tp = xp + int(e_pen[eid1]) + int(e_pen[eh])
                                    if tc < best_cost or (tc == best_cost and tp < best_pen):
                                        best_cost = tc
                                        best_pen = tp
                                        best_leaf_eid = eh
                                        best_term_op = 13
                                        best_term_arg = eid1
                                        best_node = nid
                                        max_eh_c = best_cost - g - 2
                                        if max_eh_c < 1:
                                            break
                        if x <= limit - s1v:
                            sv = x + s1v
                            if sv <= max_S:
                                eh = _ht_get_bloom(sv, bloom, ht_k, ht_eid, ht_mask)
                                if eh != -1 and int(e_cost[eh]) <= max_eh_c:
                                    tc = g + 2 + int(e_cost[eh])
                                    eid1 = int(s1_eid[si])
                                    tp = xp + int(e_pen[eid1]) + int(e_pen[eh])
                                    if tc < best_cost or (tc == best_cost and tp < best_pen):
                                        best_cost = tc
                                        best_pen = tp
                                        best_leaf_eid = eh
                                        best_term_op = 12
                                        best_term_arg = eid1
                                        best_node = nid
                                        max_eh_c = best_cost - g - 2
                                        if max_eh_c < 1:
                                            break

            # === 3. S-DIVMOD JUMP WITH MONOTONIC EARLY-BREAK ===
            if enable_s_divmod and g + 3 <= best_cost and x > 100_000:
                if g == 0:
                    hi_sv = _bsearch_ge(s_val, x // 2)
                    if hi_sv >= nS:
                        hi_sv = nS - 1
                    lo_sv = _bsearch_ge(s_val, np.int64(2_000))
                    pushed_sdm = 0
                    for si in range(hi_sv, lo_sv - 1, -1):
                        sv = s_val[si]
                        q = x // sv
                        if pushed_sdm >= 240 and q > max_S:
                            break
                        sc_v = int(s_cost[si])
                        if sc_v == 0:
                            continue
                        step_base = g + 2 + sc_v
                        if step_base > best_cost:
                            continue
                        r = x - q * sv
                        if r == 0:
                            g_ex = g + 1 + sc_v
                            if g_ex <= best_cost and g_ex <= max_g and q >= 2:
                                c_ex = int(cand_cnt[g_ex])
                                if c_ex < pool_cap:
                                    cand_x[g_ex, c_ex] = q
                                    cand_pen[g_ex, c_ex] = xp + int(s_pen[si])
                                    cand_par[g_ex, c_ex] = nid
                                    cand_kind[g_ex, c_ex] = 17
                                    cand_a[g_ex, c_ex] = int(s_eid[si])
                                    cand_b[g_ex, c_ex] = -1
                                    cand_c[g_ex, c_ex] = -1
                                    cand_cnt[g_ex] = c_ex + 1
                            continue
                        if r <= max_S:
                            er = _ht_get_bloom(r, bloom, ht_k, ht_eid, ht_mask)
                            if er != -1:
                                gn = step_base + int(e_cost[er])
                                if gn <= best_cost and gn <= max_g:
                                    cn = int(cand_cnt[gn])
                                    if cn < pool_cap:
                                        cand_x[gn, cn] = q
                                        cand_pen[gn, cn] = xp + int(s_pen[si]) + int(e_pen[er])
                                        cand_par[gn, cn] = nid
                                        cand_kind[gn, cn] = 15
                                        cand_a[gn, cn] = int(s_eid[si])
                                        cand_b[gn, cn] = er
                                        cand_c[gn, cn] = -1
                                        cand_cnt[gn] = cn + 1
                                        pushed_sdm += 1
                        mr = sv - r
                        if mr <= max_S and x <= limit - mr:
                            emr = _ht_get_bloom(mr, bloom, ht_k, ht_eid, ht_mask)
                            if emr != -1:
                                gn = step_base + int(e_cost[emr])
                                if gn <= best_cost and gn <= max_g:
                                    cn = int(cand_cnt[gn])
                                    if cn < pool_cap:
                                        cand_x[gn, cn] = q + 1
                                        cand_pen[gn, cn] = xp + int(s_pen[si]) + int(e_pen[emr])
                                        cand_par[gn, cn] = nid
                                        cand_kind[gn, cn] = 16
                                        cand_a[gn, cn] = int(s_eid[si])
                                        cand_b[gn, cn] = emr
                                        cand_c[gn, cn] = -1
                                        cand_cnt[gn] = cn + 1
                                        pushed_sdm += 1
                elif g <= 2 and layer_idx <= 10 and nS1 > 0:
                    hi_sv = _bsearch_ge(s1_val, x // 2)
                    if hi_sv >= nS1:
                        hi_sv = nS1 - 1
                    lo_sv = _bsearch_ge(s1_val, np.int64(2_000))
                    pushed_s1 = 0
                    for si in range(hi_sv, lo_sv - 1, -1):
                        if pushed_s1 >= 18:
                            break
                        sv = s1_val[si]
                        q = x // sv
                        r = x - q * sv
                        if r == 0:
                            g_ex = g + 2
                            if g_ex <= best_cost and g_ex <= max_g and q >= 2:
                                c_ex = int(cand_cnt[g_ex])
                                if c_ex < pool_cap:
                                    eid_s = int(s1_eid[si])
                                    cand_x[g_ex, c_ex] = q
                                    cand_pen[g_ex, c_ex] = xp + int(e_pen[eid_s])
                                    cand_par[g_ex, c_ex] = nid
                                    cand_kind[g_ex, c_ex] = 17
                                    cand_a[g_ex, c_ex] = eid_s
                                    cand_b[g_ex, c_ex] = -1
                                    cand_c[g_ex, c_ex] = -1
                                    cand_cnt[g_ex] = c_ex + 1
                                    pushed_s1 += 1
                            continue
                        if r <= max_S:
                            er = _ht_get_bloom(r, bloom, ht_k, ht_eid, ht_mask)
                            if er != -1:
                                gn = g + 3 + int(e_cost[er])
                                if gn <= best_cost and gn <= max_g:
                                    cn = int(cand_cnt[gn])
                                    if cn < pool_cap:
                                        eid_s = int(s1_eid[si])
                                        cand_x[gn, cn] = q
                                        cand_pen[gn, cn] = xp + int(e_pen[eid_s]) + int(e_pen[er])
                                        cand_par[gn, cn] = nid
                                        cand_kind[gn, cn] = 15
                                        cand_a[gn, cn] = eid_s
                                        cand_b[gn, cn] = er
                                        cand_c[gn, cn] = -1
                                        cand_cnt[gn] = cn + 1
                                        pushed_s1 += 1
                        mr = sv - r
                        if mr <= max_S and x <= limit - mr:
                            emr = _ht_get_bloom(mr, bloom, ht_k, ht_eid, ht_mask)
                            if emr != -1:
                                gn = g + 3 + int(e_cost[emr])
                                if gn <= best_cost and gn <= max_g:
                                    cn = int(cand_cnt[gn])
                                    if cn < pool_cap:
                                        eid_s = int(s1_eid[si])
                                        cand_x[gn, cn] = q + 1
                                        cand_pen[gn, cn] = xp + int(e_pen[eid_s]) + int(e_pen[emr])
                                        cand_par[gn, cn] = nid
                                        cand_kind[gn, cn] = 16
                                        cand_a[gn, cn] = eid_s
                                        cand_b[gn, cn] = emr
                                        cand_c[gn, cn] = -1
                                        cand_cnt[gn] = cn + 1
                                        pushed_s1 += 1

            # --- 1-OP TRANSITIONS (g + 1) ---
            g1 = g + 1
            if g1 <= best_cost and g1 <= max_g:
                pos = _bsearch_ge(V, x)
                for off in range(-3, 4):
                    vi = pos + off
                    if 0 <= vi < nV:
                        vv = V[vi]
                        vp = int(V_pen[vi])
                        if vv < x:
                            nx = x - vv
                            c1 = int(cand_cnt[g1])
                            if c1 < pool_cap:
                                cand_x[g1, c1] = nx
                                cand_pen[g1, c1] = xp + vp
                                cand_par[g1, c1] = nid
                                cand_kind[g1, c1] = 1
                                cand_a[g1, c1] = vi
                                cand_b[g1, c1] = -1
                                cand_c[g1, c1] = -1
                                cand_cnt[g1] = c1 + 1
                        elif vv > x:
                            nx = vv - x
                            c1 = int(cand_cnt[g1])
                            if c1 < pool_cap:
                                cand_x[g1, c1] = nx
                                cand_pen[g1, c1] = xp + vp
                                cand_par[g1, c1] = nid
                                cand_kind[g1, c1] = 3
                                cand_a[g1, c1] = vi
                                cand_b[g1, c1] = -1
                                cand_c[g1, c1] = -1
                                cand_cnt[g1] = c1 + 1
                div_pushed = 0
                for k in range(nD - 1, -1, -1):
                    if div_pushed >= 8:
                        break
                    vi = int(div_vi[k])
                    vv = V[vi]
                    if vv >= x:
                        continue
                    if x % vv == 0:
                        nx = x // vv
                        c1 = int(cand_cnt[g1])
                        if c1 < pool_cap:
                            cand_x[g1, c1] = nx
                            cand_pen[g1, c1] = xp + int(V_pen[vi])
                            cand_par[g1, c1] = nid
                            cand_kind[g1, c1] = 4
                            cand_a[g1, c1] = vi
                            cand_b[g1, c1] = -1
                            cand_c[g1, c1] = -1
                            cand_cnt[g1] = c1 + 1
                            div_pushed += 1
                if x >= 4:
                    rt = np.int64(math.sqrt(float(x)))
                    while (rt + 1) * (rt + 1) <= x:
                        rt += 1
                    while rt * rt > x:
                        rt -= 1
                    if rt * rt == x:
                        c1 = int(cand_cnt[g1])
                        if c1 < pool_cap:
                            cand_x[g1, c1] = rt
                            cand_pen[g1, c1] = xp
                            cand_par[g1, c1] = nid
                            cand_kind[g1, c1] = 5
                            cand_a[g1, c1] = -1
                            cand_b[g1, c1] = -1
                            cand_c[g1, c1] = -1
                            cand_cnt[g1] = c1 + 1

            # --- 2-OP TRANSITIONS (g + 2) ---
            g2 = g + 2
            if g2 <= best_cost and g2 <= max_g:
                dm_pushed = 0
                for k in range(nD - 1, -1, -1):
                    if dm_pushed >= 16:
                        break
                    vi = int(div_vi[k])
                    vv = V[vi]
                    if vv >= x:
                        continue
                    r = x % vv
                    if r != 0:
                        vp_i = int(V_pen[vi])
                        p1 = _bsearch_ge_row(mod_vals, k, nV, r)
                        while p1 < nV and mod_vals[k, p1] == r and dm_pushed < 16:
                            di = int(mod_di[k, p1])
                            dv = V[di]
                            if dv < x:
                                nx = (x - dv) // vv
                                if 1 <= nx < x:
                                    c2 = int(cand_cnt[g2])
                                    if c2 < pool_cap:
                                        cand_x[g2, c2] = nx
                                        cand_pen[g2, c2] = xp + vp_i + int(V_pen[di])
                                        cand_par[g2, c2] = nid
                                        cand_kind[g2, c2] = 6
                                        cand_a[g2, c2] = vi
                                        cand_b[g2, c2] = di
                                        cand_c[g2, c2] = -1
                                        cand_cnt[g2] = c2 + 1
                                        dm_pushed += 1
                            p1 += 1
                        mr = vv - r
                        p2 = _bsearch_ge_row(mod_vals, k, nV, mr)
                        while p2 < nV and mod_vals[k, p2] == mr and dm_pushed < 16:
                            di = int(mod_di[k, p2])
                            dv = V[di]
                            if x <= limit - dv:
                                nx = (x + dv) // vv
                                if 1 <= nx < x:
                                    c2 = int(cand_cnt[g2])
                                    if c2 < pool_cap:
                                        cand_x[g2, c2] = nx
                                        cand_pen[g2, c2] = xp + vp_i + int(V_pen[di])
                                        cand_par[g2, c2] = nid
                                        cand_kind[g2, c2] = 7
                                        cand_a[g2, c2] = vi
                                        cand_b[g2, c2] = di
                                        cand_c[g2, c2] = -1
                                        cand_cnt[g2] = c2 + 1
                                        dm_pushed += 1
                            p2 += 1
                if nS1 > 0:
                    pos1 = _bsearch_ge(s1_val, x)
                    for off in range(-2, 3):
                        si = pos1 + off
                        if 0 <= si < nS1:
                            sv = s1_val[si]
                            eid = int(s1_eid[si])
                            if sv < x:
                                nx = x - sv
                                c2 = int(cand_cnt[g2])
                                if c2 < pool_cap:
                                    cand_x[g2, c2] = nx
                                    cand_pen[g2, c2] = xp + int(e_pen[eid])
                                    cand_par[g2, c2] = nid
                                    cand_kind[g2, c2] = 8
                                    cand_a[g2, c2] = eid
                                    cand_b[g2, c2] = -1
                                    cand_c[g2, c2] = -1
                                    cand_cnt[g2] = c2 + 1
                            elif sv > x:
                                nx = sv - x
                                c2 = int(cand_cnt[g2])
                                if c2 < pool_cap:
                                    cand_x[g2, c2] = nx
                                    cand_pen[g2, c2] = xp + int(e_pen[eid])
                                    cand_par[g2, c2] = nid
                                    cand_kind[g2, c2] = 10
                                    cand_a[g2, c2] = eid
                                    cand_b[g2, c2] = -1
                                    cand_c[g2, c2] = -1
                                    cand_cnt[g2] = c2 + 1

            # --- 3-OP TRANSITIONS (g + 3) ---
            g3 = g + 3
            if g3 <= best_cost and g3 <= max_g:
                if nS > 0:
                    poss = _bsearch_ge(s_val, x)
                    for off in range(-2, 3):
                        si = poss + off
                        if 0 <= si < nS and int(s_cost[si]) == 2:
                            sv = s_val[si]
                            eid = int(s_eid[si])
                            if sv < x:
                                nx = x - sv
                                c3 = int(cand_cnt[g3])
                                if c3 < pool_cap:
                                    cand_x[g3, c3] = nx
                                    cand_pen[g3, c3] = xp + int(s_pen[si])
                                    cand_par[g3, c3] = nid
                                    cand_kind[g3, c3] = 8
                                    cand_a[g3, c3] = eid
                                    cand_b[g3, c3] = -1
                                    cand_c[g3, c3] = -1
                                    cand_cnt[g3] = c3 + 1
                            elif sv > x:
                                nx = sv - x
                                c3 = int(cand_cnt[g3])
                                if c3 < pool_cap:
                                    cand_x[g3, c3] = nx
                                    cand_pen[g3, c3] = xp + int(s_pen[si])
                                    cand_par[g3, c3] = nid
                                    cand_kind[g3, c3] = 10
                                    cand_a[g3, c3] = eid
                                    cand_b[g3, c3] = -1
                                    cand_c[g3, c3] = -1
                                    cand_cnt[g3] = c3 + 1

                if enable_twosum and x > 10_000 and layer_idx <= 48:
                    found_ts = 0
                    for k in range(nD - 1, -1, -1):
                        if found_ts >= 10:
                            break
                        vi = int(div_vi[k])
                        vv = V[vi]
                        if vv < 1_000:
                            break
                        if vv >= x:
                            continue
                        r = x % vv
                        if r == 0:
                            continue
                        vp_i = int(V_pen[vi])
                        for sgn in range(2):
                            tgt = r if sgn == 0 else (vv - r)
                            for sum_t in (tgt, tgt + vv):
                                l = 0
                                ri = nV - 1
                                while l <= ri:
                                    s_m = mod_vals[k, l] + mod_vals[k, ri]
                                    if s_m == sum_t:
                                        bi = int(mod_di[k, l])
                                        ci = int(mod_di[k, ri])
                                        bv = V[bi]
                                        cv = V[ci]
                                        if bv <= limit - cv:
                                            pv = bv + cv
                                            if sgn == 0:
                                                if pv < x:
                                                    nx = (x - pv) // vv
                                                    if 1 <= nx < x:
                                                        c3 = int(cand_cnt[g3])
                                                        if c3 < pool_cap:
                                                            cand_x[g3, c3] = nx
                                                            cand_pen[g3, c3] = xp + vp_i + int(V_pen[bi]) + int(V_pen[ci])
                                                            cand_par[g3, c3] = nid
                                                            cand_kind[g3, c3] = 11
                                                            cand_a[g3, c3] = vi
                                                            cand_b[g3, c3] = bi
                                                            cand_c[g3, c3] = ci
                                                            cand_cnt[g3] = c3 + 1
                                                            found_ts += 1
                                            else:
                                                if x <= limit - pv:
                                                    nx = (x + pv) // vv
                                                    if 1 <= nx < x:
                                                        c3 = int(cand_cnt[g3])
                                                        if c3 < pool_cap:
                                                            cand_x[g3, c3] = nx
                                                            cand_pen[g3, c3] = xp + vp_i + int(V_pen[bi]) + int(V_pen[ci])
                                                            cand_par[g3, c3] = nid
                                                            cand_kind[g3, c3] = 12
                                                            cand_a[g3, c3] = vi
                                                            cand_b[g3, c3] = bi
                                                            cand_c[g3, c3] = ci
                                                            cand_cnt[g3] = c3 + 1
                                                            found_ts += 1
                                        break
                                    elif s_m < sum_t:
                                        l += 1
                                    else:
                                        ri -= 1
                            for diff_t in (tgt, vv - tgt):
                                if diff_t <= 0 or diff_t >= vv:
                                    continue
                                l = 0
                                ri = 1
                                while l < nV and ri < nV:
                                    if ri <= l:
                                        ri = l + 1
                                        if ri >= nV:
                                            break
                                    dm = mod_vals[k, ri] - mod_vals[k, l]
                                    if dm == diff_t:
                                        bi = int(mod_di[k, ri])
                                        ci = int(mod_di[k, l])
                                        bv = V[bi]
                                        cv = V[ci]
                                        if bv != cv:
                                            if bv > cv:
                                                pv = bv - cv
                                                hi_i, lo_i = bi, ci
                                            else:
                                                pv = cv - bv
                                                hi_i, lo_i = ci, bi
                                            if pv < x and (x - pv) % vv == 0:
                                                nx = (x - pv) // vv
                                                if 1 <= nx < x:
                                                    c3 = int(cand_cnt[g3])
                                                    if c3 < pool_cap:
                                                        cand_x[g3, c3] = nx
                                                        cand_pen[g3, c3] = xp + vp_i + int(V_pen[hi_i]) + int(V_pen[lo_i])
                                                        cand_par[g3, c3] = nid
                                                        cand_kind[g3, c3] = 13
                                                        cand_a[g3, c3] = vi
                                                        cand_b[g3, c3] = hi_i
                                                        cand_c[g3, c3] = lo_i
                                                        cand_cnt[g3] = c3 + 1
                                                        found_ts += 1
                                            elif x <= limit - pv and (x + pv) % vv == 0:
                                                nx = (x + pv) // vv
                                                if 1 <= nx < x:
                                                    c3 = int(cand_cnt[g3])
                                                    if c3 < pool_cap:
                                                        cand_x[g3, c3] = nx
                                                        cand_pen[g3, c3] = xp + vp_i + int(V_pen[hi_i]) + int(V_pen[lo_i])
                                                        cand_par[g3, c3] = nid
                                                        cand_kind[g3, c3] = 14
                                                        cand_a[g3, c3] = vi
                                                        cand_b[g3, c3] = hi_i
                                                        cand_c[g3, c3] = lo_i
                                                        cand_cnt[g3] = c3 + 1
                                                        found_ts += 1
                                        break
                                    elif dm < diff_t:
                                        ri += 1
                                    else:
                                        l += 1

    return (
        best_cost,
        best_pen,
        best_leaf_eid,
        best_term_op,
        best_term_arg,
        best_node,
        rec_par[:n_nodes],
        rec_kind[:n_nodes],
        rec_a[:n_nodes],
        rec_b[:n_nodes],
        rec_c[:n_nodes],
        rec_x[:n_nodes],
        min_x_seen,
    )


def warmup_numba_4a() -> None:
    """Compile and cache all Phase 3B + Phase 4A Numba kernels once before spawning workers."""
    warmup_numba_3b()
    V = np.array([1, 2, 3, 5, 7, 11], dtype=np.int64)
    V_pen = np.zeros(6, dtype=np.int32)
    core = np.arange(6, dtype=np.int32)
    lim = np.int64(100_000)
    _, ec, _, _, _, ep, sv, se, sc, sp, bl, hk, hi = build_unified_S(V, V_pen, core, lim, max_s=2048)
    m1 = sc == 1
    bl01 = build_s01_bloom(V, sv[m1])
    dv, mv, md = build_mod_matrix(V, np.int64(1_000))
    search_unified_S_fast(np.int64(997), ec, ep, sv, se, sc, sp, bl, bl01, hk, hi, lim, 6, 1)
    backward_beam_mitm_4a(
        np.int64(997), V, V_pen, dv, mv, md, ec, ep, sv, se, sc, sp, sv[m1], se[m1],
        bl, hk, hi, lim, 8, 16, True, True, True,
    )


# ---------------------------------------------------------------------------
# Pressure-Preserving DAG Utilities & SSA Emitters
# ---------------------------------------------------------------------------

def reorder_dag_low_pressure(dag: SSADag) -> SSADag:
    """Rebuild SSA DAG in compressed low-pressure topological order."""
    order = _schedule_dag_low_pressure(dag)
    if not order:
        return dag
    new_dag = SSADag(dag.puzzle)
    remap: dict[int, int] = {i: i for i in range(dag.n_starts)}
    for nid in order:
        nd = dag.nodes[nid]
        assert nd.op is not None
        remap[nid] = new_dag.add_op(nd.op, remap[nd.src1], remap[nd.src2])
    return new_dag


def get_eligible_4a(dag: SSADag, reg_cap: int = 45) -> list[tuple[int, int, int]]:
    """Return eligible ``(val, nid, penalty)`` nodes with quadratic bottleneck protection."""
    N = len(dag.nodes)
    last_use = list(range(N))
    for idx, node in enumerate(dag.nodes):
        if node.op is not None:
            if idx > last_use[node.src1]:
                last_use[node.src1] = idx
            if idx > last_use[node.src2]:
                last_use[node.src2] = idx
    diff = [0] * (N + 2)
    for u in range(N):
        lu = last_use[u]
        if lu > u:
            diff[u] += 1
            diff[lu] -= 1
    pressure = [0] * N
    cur = 0
    for t in range(N):
        cur += diff[t]
        pressure[t] = cur
    suf_max = [0] * (N + 1)
    mx = 0
    for t in range(N - 1, -1, -1):
        if pressure[t] > mx:
            mx = pressure[t]
        suf_max[t] = mx

    best_by_val: dict[int, tuple[int, int]] = {}
    for u in range(N):
        lu = last_use[u]
        sm = suf_max[lu]
        if sm < reg_cap:
            v = dag.nodes[u].val
            span = (N - 1) - lu
            slack = reg_cap - sm
            b_pen = (7 - slack) * (7 - slack) * 80 if slack <= 6 else 0
            pen = span + b_pen
            prev = best_by_val.get(v)
            if prev is None or pen < prev[0]:
                best_by_val[v] = (pen, u)
    return [(v, u, pen) for v, (pen, u) in best_by_val.items()]


def pick_v_and_core_interleaved(
    elig: Sequence[tuple[int, int, int]],
    max_v: int = 260,
    n_core: int = 72,
) -> tuple[np.ndarray, list[int], np.ndarray, np.ndarray]:
    """Stratified V + interleaved multi-scale core_idx preventing low-bit S_2 starvation."""
    if len(elig) <= max_v:
        items = sorted(elig, key=lambda x: x[0])
    else:
        s = sorted(elig, key=lambda x: x[0])
        keep_small = min(44, max_v // 4)
        items = s[:keep_small] + s[-(max_v - keep_small):]
        items.sort(key=lambda x: x[0])
    V = np.array([x[0] for x in items], dtype=np.int64)
    V_nids = [x[1] for x in items]
    V_pen = np.array([x[2] for x in items], dtype=np.int32)

    if len(items) <= n_core:
        n = len(items)
        inter: list[int] = []
        lo, hi = 0, n - 1
        while lo <= hi:
            inter.append(hi)
            if lo != hi:
                inter.append(lo)
            lo += 1
            hi -= 1
        core_idx = np.array(inter, dtype=np.int32)
    else:
        bkts: dict[int, list[tuple[int, int]]] = {}
        for idx, (v, _, pen) in enumerate(items):
            b = v.bit_length() // 3
            bkts.setdefault(b, []).append((pen, idx))
        for b in bkts:
            bkts[b].sort()
        chosen: list[int] = []
        bls = sorted(bkts.keys(), reverse=True)
        pos = 0
        while len(chosen) < n_core:
            added = False
            for b in bls:
                if pos < len(bkts[b]):
                    chosen.append(bkts[b][pos][1])
                    added = True
                    if len(chosen) >= n_core:
                        break
            if not added:
                break
            pos += 1
        core_idx = np.array(chosen, dtype=np.int32)
    return V, V_nids, V_pen, core_idx


def emit_eid_4a(
    cur_dag: SSADag,
    eid: int,
    V_nids: Sequence[int],
    e_cost: np.ndarray,
    e_op: np.ndarray,
    e_a: np.ndarray,
    e_b: np.ndarray,
) -> int:
    c = int(e_cost[eid])
    if c == 0:
        return V_nids[int(e_a[eid])]
    op_map = ("+", "-", "*", "/")
    if c == 1:
        return cur_dag.add_op(op_map[int(e_op[eid])], V_nids[int(e_a[eid])], V_nids[int(e_b[eid])])
    n1 = emit_eid_4a(cur_dag, int(e_a[eid]), V_nids, e_cost, e_op, e_a, e_b)
    oc = int(e_op[eid])
    if oc == 6:
        return cur_dag.add_op("*", n1, n1)
    nb = V_nids[int(e_b[eid])]
    if oc == 4:
        return cur_dag.add_op("-", nb, n1)
    return cur_dag.add_op(op_map[oc], n1, nb)


def emit_beam_plan_4a(
    cur_dag: SSADag,
    leaf_eid: int,
    term_op: int,
    term_arg: int,
    end_nid: int,
    rec_par: np.ndarray,
    rec_kind: np.ndarray,
    rec_a: np.ndarray,
    rec_b: np.ndarray,
    rec_c: np.ndarray,
    V_nids: Sequence[int],
    e_cost: np.ndarray,
    e_op: np.ndarray,
    e_a: np.ndarray,
    e_b: np.ndarray,
) -> int:
    cur = emit_eid_4a(cur_dag, leaf_eid, V_nids, e_cost, e_op, e_a, e_b)
    if term_op == 1:
        cur = cur_dag.add_op("+", cur, V_nids[term_arg])
    elif term_op == 2:
        cur = cur_dag.add_op("-", cur, V_nids[term_arg])
    elif term_op == 3:
        cur = cur_dag.add_op("-", V_nids[term_arg], cur)
    elif term_op == 4:
        cur = cur_dag.add_op("*", cur, V_nids[term_arg])
    elif term_op == 5:
        cur = cur_dag.add_op("/", cur, V_nids[term_arg])
    elif term_op == 11:
        s1n = emit_eid_4a(cur_dag, term_arg, V_nids, e_cost, e_op, e_a, e_b)
        cur = cur_dag.add_op("+", cur, s1n)
    elif term_op == 12:
        s1n = emit_eid_4a(cur_dag, term_arg, V_nids, e_cost, e_op, e_a, e_b)
        cur = cur_dag.add_op("-", cur, s1n)
    elif term_op == 13:
        s1n = emit_eid_4a(cur_dag, term_arg, V_nids, e_cost, e_op, e_a, e_b)
        cur = cur_dag.add_op("-", s1n, cur)

    nid = end_nid
    while nid != -1:
        k = int(rec_kind[nid])
        a = int(rec_a[nid])
        b = int(rec_b[nid])
        c = int(rec_c[nid])
        if k == 0:
            break
        elif k == 1:
            cur = cur_dag.add_op("+", cur, V_nids[a])
        elif k == 2:
            cur = cur_dag.add_op("-", cur, V_nids[a])
        elif k == 3:
            cur = cur_dag.add_op("-", V_nids[a], cur)
        elif k == 4:
            cur = cur_dag.add_op("*", cur, V_nids[a])
        elif k == 5:
            cur = cur_dag.add_op("*", cur, cur)
        elif k == 6:
            cur = cur_dag.add_op("+", cur_dag.add_op("*", cur, V_nids[a]), V_nids[b])
        elif k == 7:
            cur = cur_dag.add_op("-", cur_dag.add_op("*", cur, V_nids[a]), V_nids[b])
        elif k == 8:
            cur = cur_dag.add_op("+", cur, emit_eid_4a(cur_dag, a, V_nids, e_cost, e_op, e_a, e_b))
        elif k == 9:
            cur = cur_dag.add_op("-", cur, emit_eid_4a(cur_dag, a, V_nids, e_cost, e_op, e_a, e_b))
        elif k == 10:
            cur = cur_dag.add_op("-", emit_eid_4a(cur_dag, a, V_nids, e_cost, e_op, e_a, e_b), cur)
        elif k == 11:
            p = cur_dag.add_op("+", V_nids[b], V_nids[c])
            cur = cur_dag.add_op("+", cur_dag.add_op("*", cur, V_nids[a]), p)
        elif k == 12:
            p = cur_dag.add_op("+", V_nids[b], V_nids[c])
            cur = cur_dag.add_op("-", cur_dag.add_op("*", cur, V_nids[a]), p)
        elif k == 13:
            p = cur_dag.add_op("-", V_nids[b], V_nids[c])
            cur = cur_dag.add_op("+", cur_dag.add_op("*", cur, V_nids[a]), p)
        elif k == 14:
            p = cur_dag.add_op("-", V_nids[b], V_nids[c])
            cur = cur_dag.add_op("-", cur_dag.add_op("*", cur, V_nids[a]), p)
        elif k == 15:
            na = emit_eid_4a(cur_dag, a, V_nids, e_cost, e_op, e_a, e_b)
            nb = emit_eid_4a(cur_dag, b, V_nids, e_cost, e_op, e_a, e_b)
            cur = cur_dag.add_op("+", cur_dag.add_op("*", cur, na), nb)
        elif k == 16:
            na = emit_eid_4a(cur_dag, a, V_nids, e_cost, e_op, e_a, e_b)
            nb = emit_eid_4a(cur_dag, b, V_nids, e_cost, e_op, e_a, e_b)
            cur = cur_dag.add_op("-", cur_dag.add_op("*", cur, na), nb)
        elif k == 17:
            na = emit_eid_4a(cur_dag, a, V_nids, e_cost, e_op, e_a, e_b)
            cur = cur_dag.add_op("*", cur, na)
        else:
            raise RuntimeError(f"Unknown beam_mitm_4a kind: {k}")
        nid = int(rec_par[nid])
    return cur


# ---------------------------------------------------------------------------
# Production Phase 4A Solver (Full-Scan Fast Beam MITM + Pair LNS Rip-Up)
# ---------------------------------------------------------------------------

def solve_beam_mitm_4a(
    puzzle: Puzzle,
    *,
    init_base_size: int = 14,
    reg_cap: int = 45,
    max_v: int = 260,
    n_core: int = 72,
    max_s: int = 650_000,
    beam_w: int = 112,
    us_top_k: int = 6,
    do_ripup: bool = True,
    do_pair_lns: bool = True,
    seed: int = 7,
    fac_cache: dict[int, tuple[int, ...]] | None = None,
) -> list[Instruction] | None:
    """Solve a puzzle with Bidirectional SSA-Gated Backward Beam MITM + Unified-S + LNS."""
    remaining = puzzle.remaining_targets
    if not remaining:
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

    planner = MultiBaseBeamPlanner(
        base_map, vlim, beam_width=80, use_3op_leaf=True, max_3op_checks=10
    )

    def refresh_planner(elig: Sequence[tuple[int, int, int]]) -> None:
        nonlocal base_map, planner
        elig_map = {v: u for v, u, _ in elig}
        new_bm = {v: elig_map[v] for v in sorted(base_map) if v in elig_map}
        max_bm = min(34, eff_reg_cap - 6)
        for v in sorted(elig_map):
            if len(new_bm) >= max_bm:
                break
            if v not in new_bm and 1 <= v <= 20_000:
                new_bm[v] = elig_map[v]
        if new_bm != base_map and len(new_bm) >= 2:
            base_map = new_bm
            planner = MultiBaseBeamPlanner(
                base_map, vlim, beam_width=80, use_3op_leaf=True, max_3op_checks=10
            )

    def build_tables(d: SSADag) -> tuple[Any, ...]:
        elig = get_eligible_4a(d, reg_cap=eff_reg_cap)
        refresh_planner(elig)
        V, V_nids, V_pen, core_idx = pick_v_and_core_interleaved(elig, max_v=max_v, n_core=n_core)
        _, e_cost, e_op, e_a, e_b, e_pen, s_val, s_eid, s_cost, s_pen, bloom, ht_k, ht_eid = (
            build_unified_S(V, V_pen, core_idx, np.int64(vlim), max_s=max_s)
        )
        m1 = s_cost == 1
        s1_val = s_val[m1]
        s1_eid = s_eid[m1]
        bl01 = build_s01_bloom(V, s1_val)
        div_vi, mod_vals, mod_di = build_mod_matrix(V, np.int64(10**11))
        return (
            V, V_nids, V_pen, e_cost, e_op, e_a, e_b, e_pen,
            s_val, s_eid, s_cost, s_pen, s1_val, s1_eid,
            bloom, bl01, ht_k, ht_eid, div_vi, mod_vals, mod_di,
        )

    def emit_us_plan(
        cur_dag: SSADag,
        pay: tuple[int, int, int, int, int, int, int],
        V_nids: Sequence[int],
        e_cost: np.ndarray,
        e_op: np.ndarray,
        e_a: np.ndarray,
        e_b: np.ndarray,
    ) -> int:
        _, _, e1, e2, op12, e3, s3 = pay
        if e2 == -1:
            return emit_eid_4a(cur_dag, int(e1), V_nids, e_cost, e_op, e_a, e_b)
        n1 = emit_eid_4a(cur_dag, int(e1), V_nids, e_cost, e_op, e_a, e_b)
        n2 = emit_eid_4a(cur_dag, int(e2), V_nids, e_cost, e_op, e_a, e_b)
        nw = cur_dag.add_op("+" if op12 == 0 else ("-" if op12 == 1 else "*"), n1, n2)
        if e3 == -1:
            return nw
        n3 = emit_eid_4a(cur_dag, int(e3), V_nids, e_cost, e_op, e_a, e_b)
        return cur_dag.add_op("+" if s3 == 1 else "-", nw, n3)

    def eval_single_target(
        t: int,
        cap: int,
        tbl: tuple[Any, ...],
        *,
        run_us: bool = True,
    ) -> tuple[int, int, str, Any] | None:
        (
            V, _, V_pen, e_cost, _, _, _, e_pen,
            s_val, s_eid, s_cost, s_pen, s1_val, s1_eid,
            bloom, bl01, ht_k, ht_eid, div_vi, mod_vals, mod_di,
        ) = tbl
        best: tuple[int, int, str, Any] | None = None

        res_b = backward_beam_mitm_4a(
            np.int64(t), V, V_pen, div_vi, mod_vals, mod_di, e_cost, e_pen,
            s_val, s_eid, s_cost, s_pen, s1_val, s1_eid, bloom, ht_k, ht_eid,
            np.int64(vlim), min(cap, 12), beam_w, True, True, True,
        )
        bc_b, bp_b = int(res_b[0]), int(res_b[1])
        if int(res_b[2]) != -1 and bc_b <= cap:
            best = (bc_b, bp_b, "beam", res_b)
            cap = bc_b

        if run_us and cap >= 3 and len(V) >= 30:
            r_u = search_unified_S_fast(
                np.int64(t), e_cost, e_pen, s_val, s_eid, s_cost, s_pen,
                bloom, bl01, ht_k, ht_eid, np.int64(vlim), min(cap, 8), 1,
            )
            bc_u, bp_u = int(r_u[0]), int(r_u[1])
            if int(r_u[2]) != -1 and (best is None or (bc_u, bp_u) < (best[0], best[1])):
                best = (bc_u, bp_u, "us", r_u)
                cap = bc_u

        # Balanced factor split for <= 52b targets
        if (best is None or best[0] > 4) and 10_000 <= t and t.bit_length() <= 52 and cap >= 4:
            facs = factorize_int(t, fac_cache)
            if len(facs) >= 2:
                for a_val, b_val in _balanced_factor_splits(facs, t)[:2]:
                    ra = search_unified_S_fast(
                        np.int64(a_val), e_cost, e_pen, s_val, s_eid, s_cost, s_pen,
                        bloom, bl01, ht_k, ht_eid, np.int64(vlim), min(cap - 2, 5), 0,
                    )
                    if int(ra[2]) == -1 or int(ra[0]) + 1 >= cap:
                        continue
                    rb = search_unified_S_fast(
                        np.int64(b_val), e_cost, e_pen, s_val, s_eid, s_cost, s_pen,
                        bloom, bl01, ht_k, ht_eid, np.int64(vlim), cap - 2 - int(ra[0]), 0,
                    )
                    if int(rb[2]) != -1 and int(ra[0]) + int(rb[0]) + 1 < cap:
                        fc = int(ra[0]) + int(rb[0]) + 1
                        fp = int(ra[1]) + int(rb[1])
                        best = (fc, fp, "fac", (ra, rb))
                        cap = fc
        return best

    def emit_choice(cur_dag: SSADag, mode: str, pay: Any, tbl: tuple[Any, ...]) -> int:
        V_nids = tbl[1]
        e_cost, e_op, e_a, e_b = tbl[3], tbl[4], tbl[5], tbl[6]
        if mode == "beam":
            _, _, leaf_eid, term_op, term_arg, end_nid, r_par, r_kind, r_a, r_b, r_c, _, _ = pay
            return emit_beam_plan_4a(
                cur_dag, int(leaf_eid), int(term_op), int(term_arg), int(end_nid),
                r_par, r_kind, r_a, r_b, r_c, V_nids, e_cost, e_op, e_a, e_b,
            )
        if mode == "us":
            return emit_us_plan(cur_dag, pay, V_nids, e_cost, e_op, e_a, e_b)
        if mode == "fac":
            na = emit_us_plan(cur_dag, pay[0], V_nids, e_cost, e_op, e_a, e_b)
            nb = emit_us_plan(cur_dag, pay[1], V_nids, e_cost, e_op, e_a, e_b)
            return cur_dag.add_op("*", na, nb)
        raise RuntimeError(f"Unknown 4A choice mode: {mode!r}")

    pending = [t for t in sorted(remaining) if t not in dag.val_to_node]
    max_t_bits = max((t.bit_length() for t in pending), default=0)
    rnd = 0
    while pending:
        rnd += 1
        if rnd > 1 and rnd % 6 == 0:
            dag = reorder_dag_low_pressure(dag)

        tbl = build_tables(dag)
        (
            V, _, V_pen, e_cost, _, _, _, e_pen,
            s_val, s_eid, s_cost, s_pen, s1_val, s1_eid,
            bloom, bl01, ht_k, ht_eid, div_vi, mod_vals, mod_di,
        ) = tbl

        # Full-target fast Backward Beam MITM (with monotonic early-break & division-free S2+-S1!)
        # Never drops a lucky S-divmod / S2+-S1 target like Stage-1 truncation did!
        best_choice: tuple[int, int, int, str, Any] | None = None
        ranked_for_us: list[tuple[int, int, int]] = []

        for t in pending:
            cap = best_choice[0] if best_choice is not None else 15
            res_b = backward_beam_mitm_4a(
                np.int64(t), V, V_pen, div_vi, mod_vals, mod_di, e_cost, e_pen,
                s_val, s_eid, s_cost, s_pen, s1_val, s1_eid, bloom, ht_k, ht_eid,
                np.int64(vlim), min(cap, 12), beam_w, True, True, True,
            )
            bc_b, bp_b = int(res_b[0]), int(res_b[1])
            if int(res_b[2]) != -1 and bc_b <= cap:
                ranked_for_us.append((bc_b, bp_b, t))
                if best_choice is None or (bc_b, bp_b) < (best_choice[0], best_choice[1]):
                    best_choice = (bc_b, bp_b, t, "beam", res_b)
            else:
                ranked_for_us.append((20, int(res_b[12]).bit_length(), t))

        # Run fast bl01-filtered Unified-S on top-K candidates (or all when <=50b where US wins often!)
        if len(V) >= 30:
            us_k = len(pending) if max_t_bits <= 48 else us_top_k
            ranked_for_us.sort()
            for _, _, t in ranked_for_us[:us_k]:
                cap = best_choice[0] if best_choice is not None else 9
                if cap < 3:
                    break
                r_u = search_unified_S_fast(
                    np.int64(t), e_cost, e_pen, s_val, s_eid, s_cost, s_pen,
                    bloom, bl01, ht_k, ht_eid, np.int64(vlim), min(cap, 8), 1,
                )
                bc_u, bp_u = int(r_u[0]), int(r_u[1])
                if int(r_u[2]) != -1 and (
                    best_choice is None or (bc_u, bp_u) < (best_choice[0], best_choice[1])
                ):
                    best_choice = (bc_u, bp_u, t, "us", r_u)

        if best_choice is None:
            t0 = pending[0]
            bm = planner.plan_value(t0, cap=36, allow_3op_leaf=True)
            if bm is None:
                return None
            nid = emit_synth_plan_to_ssa(dag, bm[1])
            if dag.nodes[nid].val != t0:
                return None
        else:
            _, _, t_star, mode, pay = best_choice
            nid = emit_choice(dag, mode, pay, tbl)
            if dag.nodes[nid].val != t_star:
                return None

        pending = [t for t in pending if t not in dag.val_to_node]

    dag = dag.prune_to_targets()
    dag = reorder_dag_low_pressure(dag)
    all_t = set(remaining)

    # 1. Exact Monotonic Single-Target Rip-Up
    if do_ripup:
        for _ in range(2):
            improved = False
            cur_ops = dag.op_count()
            t_excl: list[tuple[int, int]] = []
            for tv in all_t:
                excl = cur_ops - reachable_op_count(dag, all_t - {tv})
                if excl >= 5:
                    t_excl.append((excl, tv))
            t_excl.sort(reverse=True)
            for _, tv in t_excl[:12]:
                cur_ops = dag.op_count()
                dag_wo = reorder_dag_low_pressure(prune_dag_excluding(dag, all_t - {tv}))
                budget = cur_ops - dag_wo.op_count()
                if budget <= 4 or tv in dag_wo.val_to_node:
                    continue
                tbl = build_tables(dag_wo)
                ev = eval_single_target(tv, min(budget - 1, 11), tbl, run_us=True)
                if ev is not None and ev[0] < budget:
                    emit_choice(dag_wo, ev[2], ev[3], tbl)
                    cand = dag_wo.prune_to_targets()
                    if cand.op_count() < cur_ops and all(x in cand.val_to_node for x in all_t):
                        dag = reorder_dag_low_pressure(cand)
                        improved = True
            if not improved:
                break

    # 2. Exact Monotonic 2-Target Windowed Pair LNS (frees coupled cones!)
    if do_pair_lns and len(all_t) >= 4:
        cur_ops = dag.op_count()
        t_excl = [
            (cur_ops - reachable_op_count(dag, all_t - {tv}), tv) for tv in all_t
        ]
        t_excl.sort(reverse=True)
        top_ts = [tv for _, tv in t_excl[:6]]
        tried_pairs = 0
        for i in range(len(top_ts)):
            if tried_pairs >= 5:
                break
            for j in range(i + 1, len(top_ts)):
                if tried_pairs >= 5:
                    break
                ta, tb = top_ts[i], top_ts[j]
                cur_ops = dag.op_count()
                dag_wo = reorder_dag_low_pressure(prune_dag_excluding(dag, all_t - {ta, tb}))
                pair_budget = cur_ops - dag_wo.op_count()
                if pair_budget <= 10 or ta in dag_wo.val_to_node or tb in dag_wo.val_to_node:
                    continue
                tried_pairs += 1
                # Re-synthesize (ta, tb) in cheaper-first order!
                tbl1 = build_tables(dag_wo)
                eva = eval_single_target(ta, min(pair_budget - 5, 11), tbl1, run_us=True)
                evb = eval_single_target(tb, min(pair_budget - 5, 11), tbl1, run_us=True)
                if eva is None and evb is None:
                    continue
                if evb is not None and (eva is None or (evb[0], evb[1]) < (eva[0], eva[1])):
                    first_t, first_ev, second_t = tb, evb, ta
                else:
                    assert eva is not None
                    first_t, first_ev, second_t = ta, eva, tb
                emit_choice(dag_wo, first_ev[2], first_ev[3], tbl1)
                used1 = dag_wo.op_count() - (cur_ops - pair_budget)
                rem_b = pair_budget - used1 - 1
                if rem_b <= 0:
                    continue
                if second_t not in dag_wo.val_to_node:
                    tbl2 = build_tables(dag_wo)
                    ev2 = eval_single_target(second_t, min(rem_b, 11), tbl2, run_us=True)
                    if ev2 is None or ev2[0] > rem_b:
                        continue
                    emit_choice(dag_wo, ev2[2], ev2[3], tbl2)
                cand = dag_wo.prune_to_targets()
                if cand.op_count() < cur_ops and all(x in cand.val_to_node for x in all_t):
                    dag = reorder_dag_low_pressure(cand)
                    break

    return compile_best_ssa(puzzle, dag)


def solve_puzzle_phase_4a(
    puzzle: Puzzle,
    *,
    fast_mode: bool = False,
) -> tuple[list[Instruction] | None, str]:
    """Portfolio of Phase 4A Bidirectional Beam MITM configs for independent puzzles."""
    rem = puzzle.remaining_targets
    if not rem:
        return [], "phase_4a:empty"
    if puzzle.value_limit <= 64 or puzzle.registers < 12 or puzzle.value_limit > _INT64_SAFE_LIMIT:
        return None, ""

    fac_cache: dict[int, tuple[int, ...]] = {}
    max_bits = max(t.bit_length() for t in rem)

    if fast_mode:
        configs = [
            (
                "bm4a_b12_r45_s7",
                dict(
                    init_base_size=12, reg_cap=45, max_v=240, n_core=64,
                    max_s=500_000, beam_w=96, us_top_k=5, do_pair_lns=False, seed=7,
                ),
            ),
        ]
    elif max_bits >= 54:
        configs = [
            (
                "bm4a_b14_r45_s7",
                dict(
                    init_base_size=14, reg_cap=45, max_v=260, n_core=72,
                    max_s=650_000, beam_w=112, us_top_k=6, do_pair_lns=True, seed=7,
                ),
            ),
            (
                "bm4a_b10_r45_s19",
                dict(
                    init_base_size=10, reg_cap=45, max_v=240, n_core=64,
                    max_s=450_000, beam_w=72, us_top_k=5, do_pair_lns=False, seed=19,
                ),
            ),
        ]
    else:
        configs = [
            (
                "bm4a_b14_r45_s7",
                dict(
                    init_base_size=14, reg_cap=45, max_v=250, n_core=68,
                    max_s=600_000, beam_w=104, us_top_k=6, do_pair_lns=True, seed=7,
                ),
            ),
            (
                "bm4a_b8_r44_s19",
                dict(
                    init_base_size=8, reg_cap=44, max_v=230, n_core=60,
                    max_s=420_000, beam_w=72, us_top_k=5, do_pair_lns=False, seed=19,
                ),
            ),
        ]

    best_prog: list[Instruction] | None = None
    best_name = ""
    for tag, kwargs in configs:
        prog = solve_beam_mitm_4a(puzzle, fac_cache=fac_cache, **kwargs)
        if prog is not None and verify_program(puzzle, prog).valid:
            if best_prog is None or len(prog) < len(best_prog):
                best_prog = prog
                best_name = f"beam_mitm_4a:{tag}"
    return best_prog, best_name


# ---------------------------------------------------------------------------
# Multiprocessing Sweep CLI
# ---------------------------------------------------------------------------

def _worker_phase_4a(
    args: tuple[Puzzle, bool],
) -> tuple[str, list[Instruction] | None, str, float]:
    puzzle, fast_mode = args
    t0 = time.perf_counter()
    prog, strategy = solve_puzzle_phase_4a(puzzle, fast_mode=fast_mode)
    return puzzle.id, prog, strategy, time.perf_counter() - t0


def run_phase_4a_sweep(
    puzzles_csv: Path,
    store_dir: Path,
    *,
    workers: int | None = None,
    fast_mode: bool = False,
    export_csv: Path | None = None,
    only_family: str = "independent",
) -> dict[str, Any]:
    puzzles = load_puzzles(puzzles_csv)
    store = SolutionStore(store_dir)
    if workers is None:
        workers = max(1, min(12, (os.cpu_count() or 4) - 2))

    print("[phase_4a] Warming up Numba JIT cache...", flush=True)
    warmup_numba_4a()

    if only_family and only_family.lower() != "all":
        target_puzzles = [
            p for p in puzzles if extract_features(p).inferred_family == only_family
        ]
    else:
        target_puzzles = [
            p for p in puzzles
            if p.remaining_targets and max(t.bit_length() for t in p.remaining_targets) > 10
        ]

    target_puzzles.sort(key=lambda p: -max(t.bit_length() for t in p.remaining_targets))
    puz_by_id = {p.id: p for p in target_puzzles}

    t0 = time.perf_counter()
    improved = 0
    saved_total = 0
    solved = 0

    print(
        f"[phase_4a] Starting sweep on {len(target_puzzles)} '{only_family}' puzzles "
        f"using {workers} workers (fast_mode={fast_mode})...",
        flush=True,
    )

    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_worker_phase_4a, (p, fast_mode)) for p in target_puzzles]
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
            if idx % 20 == 0 or idx == len(target_puzzles):
                elapsed = time.perf_counter() - t0
                rate = idx / max(0.01, elapsed)
                eta = (len(target_puzzles) - idx) / max(0.01, rate)
                print(
                    f"[phase_4a] {idx:4d}/{len(target_puzzles)} | improved={improved:3d} "
                    f"saved=-{saved_total:5d} | elapsed={elapsed:6.1f}s eta={eta:6.1f}s",
                    flush=True,
                )

    summary = store.summary(puzzles)
    total_steps = int(summary["total_steps"])
    print(
        f"[phase_4a] DONE in {time.perf_counter()-t0:.1f}s | solved={solved}/{len(target_puzzles)} "
        f"| improved={improved} | saved=-{saved_total} | NEW TOTAL={total_steps:,}",
        flush=True,
    )

    if export_csv is not None:
        ver = store.export_submission(puzzles, export_csv)
        print(
            f"[phase_4a] Exported & verified {export_csv}: valid={ver.valid}, "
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
    ap = argparse.ArgumentParser(description="Santa 2026 Phase 4A Bidirectional Beam MITM Sweep")
    ap.add_argument("--puzzles", type=Path, default=Path(r"D:\Antigravity\11_Santa_2026\data\puzzles.csv"))
    ap.add_argument("--store", type=Path, default=Path(r"D:\Antigravity\11_Santa_2026\best_solutions\scored"))
    ap.add_argument("--export", type=Path, default=Path(r"D:\Antigravity\11_Santa_2026\submissions\phase_4a.csv"))
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--family", type=str, default="independent")
    args = ap.parse_args()
    run_phase_4a_sweep(
        args.puzzles,
        args.store,
        workers=args.workers,
        fast_mode=args.fast,
        export_csv=args.export,
        only_family=args.family,
    )


if __name__ == "__main__":
    main()
