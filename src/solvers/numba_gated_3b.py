from __future__ import annotations

import collections
import math
from typing import Any, Callable, Sequence

import numpy as np
from numba import njit

from ..models import Instruction, Puzzle
from ..verifier import verify_program
from .dag_2b import (
    _balanced_factor_splits,
    build_ssa_dictionary,
    emit_synth_plan_to_ssa,
    factorize_int,
)
from .multibase_2a import MultiBaseBeamPlanner
from .postprocess import eliminate_dead_code
from .ssa_dag import SSADag, compile_ssa_dag

_INT64_SAFE_LIMIT = 9_000_000_000_000_000_000
_INF_ERR = np.int64(9_000_000_000_000_000_000)


# ---------------------------------------------------------------------------
# Numba Core Primitives (64-bit SplitMix Hash + Overflow-Safe Arithmetic)
# ---------------------------------------------------------------------------

@njit(cache=True)
def _h64(x: np.int64) -> np.int64:
    z = np.uint64(x) + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return np.int64(z & np.uint64(0x7FFFFFFFFFFFFFFF))


@njit(cache=True)
def _ht_get(v: np.int64, ht_k: np.ndarray, ht_v: np.ndarray, mask: np.int64) -> int:
    pos = _h64(v) & mask
    while True:
        k = ht_k[pos]
        if k == v:
            return int(ht_v[pos])
        if k == -1:
            return -1
        pos = (pos + 1) & mask


@njit(cache=True)
def _ht_get_bloom(
    v: np.int64,
    bloom: np.ndarray,
    ht_k: np.ndarray,
    ht_v: np.ndarray,
    mask: np.int64,
) -> int:
    h = _h64(v)
    b1 = h & np.int64(1048575)
    if (bloom[b1 >> 6] & (np.uint64(1) << np.uint64(b1 & 63))) == np.uint64(0):
        return -1
    b2 = (h >> np.int64(20)) & np.int64(1048575)
    if (bloom[b2 >> 6] & (np.uint64(1) << np.uint64(b2 & 63))) == np.uint64(0):
        return -1
    pos = h & mask
    while True:
        k = ht_k[pos]
        if k == v:
            return int(ht_v[pos])
        if k == -1:
            return -1
        pos = (pos + 1) & mask


@njit(cache=True)
def _bsearch_ge(arr: np.ndarray, target: np.int64) -> int:
    lo = 0
    hi = len(arr)
    while lo < hi:
        mid = (lo + hi) >> 1
        if arr[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    return lo


# ---------------------------------------------------------------------------
# Engine A: Unified S = S_0(V) U S_1(V) U S_2(V_core) Two-Pointer MITM
# ---------------------------------------------------------------------------

@njit(cache=True)
def build_unified_S(
    V: np.ndarray,
    V_pen: np.ndarray,
    core_idx: np.ndarray,
    limit: np.int64,
    max_s: int = 200_000,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Build deduplicated sorted table S = S_0(V) U S_1(V) U S_2(V_core) + O(1) hash table.

    Entry encoding:
      - cost 0: e_a = vi in 0..len(V)-1
      - cost 1: e_a, e_b in 0..len(V)-1, op in {0:'+', 1:'-', 2:'*', 3:'/'}
      - cost 2: e_a = raw eid of a cost-1 core entry, e_b = vi in 0..len(V)-1,
                op in {0:'+', 1:'-' (a-b), 2:'*', 4:'-' (b-a), 6:'a*a'}
    """
    nV = len(V)
    nC = len(core_idx)
    ht_bits = 18
    while (1 << ht_bits) < max_s * 2:
        ht_bits += 1
    ht_cap = np.int64(1) << ht_bits
    ht_mask = ht_cap - 1
    ht_k = np.full(ht_cap, -1, dtype=np.int64)
    ht_eid = np.full(ht_cap, -1, dtype=np.int32)
    load_lim = min((ht_cap * 2) // 3, np.int64(max_s))

    cap_e = int(load_lim) + 16
    e_val = np.empty(cap_e, dtype=np.int64)
    e_cost = np.empty(cap_e, dtype=np.int8)
    e_op = np.empty(cap_e, dtype=np.int8)
    e_a = np.empty(cap_e, dtype=np.int32)
    e_b = np.empty(cap_e, dtype=np.int32)
    e_pen = np.empty(cap_e, dtype=np.int32)
    cnt = 0

    # 0. S_0(V)
    for i in range(nV):
        v = V[i]
        if v <= 0 or v > limit or cnt >= load_lim:
            continue
        p = _h64(v) & ht_mask
        while ht_k[p] != -1 and ht_k[p] != v:
            p = (p + 1) & ht_mask
        if ht_k[p] == -1:
            ht_k[p] = v
            ht_eid[p] = cnt
            e_val[cnt] = v
            e_cost[cnt] = 0
            e_op[cnt] = -1
            e_a[cnt] = i
            e_b[cnt] = -1
            e_pen[cnt] = V_pen[i]
            cnt += 1

    # 1a. S_1(V_core x V_core) tracked explicitly for zero-extra-pressure S_2(V_core)
    core_s1 = np.empty(nC * (nC + 1) * 2 + 16, dtype=np.int32)
    n_cs1 = 0
    for ii in range(nC):
        if cnt >= load_lim:
            break
        i = int(core_idx[ii])
        a = V[i]
        pa = V_pen[i]
        for jj in range(ii, nC):
            if cnt >= load_lim:
                break
            j = int(core_idx[jj])
            b = V[j]
            pab = pa + V_pen[j]
            if a <= limit - b and cnt < load_lim:
                v = a + b
                p = _h64(v) & ht_mask
                while ht_k[p] != -1 and ht_k[p] != v:
                    p = (p + 1) & ht_mask
                if ht_k[p] == -1:
                    ht_k[p] = v
                    ht_eid[p] = cnt
                    e_val[cnt] = v
                    e_cost[cnt] = 1
                    e_op[cnt] = 0
                    e_a[cnt] = i
                    e_b[cnt] = j
                    e_pen[cnt] = pab
                    core_s1[n_cs1] = cnt
                    n_cs1 += 1
                    cnt += 1
            if b > a and cnt < load_lim:
                v = b - a
                p = _h64(v) & ht_mask
                while ht_k[p] != -1 and ht_k[p] != v:
                    p = (p + 1) & ht_mask
                if ht_k[p] == -1:
                    ht_k[p] = v
                    ht_eid[p] = cnt
                    e_val[cnt] = v
                    e_cost[cnt] = 1
                    e_op[cnt] = 1
                    e_a[cnt] = j
                    e_b[cnt] = i
                    e_pen[cnt] = pab
                    core_s1[n_cs1] = cnt
                    n_cs1 += 1
                    cnt += 1
            elif a > b and cnt < load_lim:
                v = a - b
                p = _h64(v) & ht_mask
                while ht_k[p] != -1 and ht_k[p] != v:
                    p = (p + 1) & ht_mask
                if ht_k[p] == -1:
                    ht_k[p] = v
                    ht_eid[p] = cnt
                    e_val[cnt] = v
                    e_cost[cnt] = 1
                    e_op[cnt] = 1
                    e_a[cnt] = i
                    e_b[cnt] = j
                    e_pen[cnt] = pab
                    core_s1[n_cs1] = cnt
                    n_cs1 += 1
                    cnt += 1
            if a <= limit // b and cnt < load_lim:
                v = a * b
                p = _h64(v) & ht_mask
                while ht_k[p] != -1 and ht_k[p] != v:
                    p = (p + 1) & ht_mask
                if ht_k[p] == -1:
                    ht_k[p] = v
                    ht_eid[p] = cnt
                    e_val[cnt] = v
                    e_cost[cnt] = 1
                    e_op[cnt] = 2
                    e_a[cnt] = i
                    e_b[cnt] = j
                    e_pen[cnt] = pab
                    core_s1[n_cs1] = cnt
                    n_cs1 += 1
                    cnt += 1
            if b > a and b % a == 0 and cnt < load_lim:
                v = b // a
                p = _h64(v) & ht_mask
                while ht_k[p] != -1 and ht_k[p] != v:
                    p = (p + 1) & ht_mask
                if ht_k[p] == -1:
                    ht_k[p] = v
                    ht_eid[p] = cnt
                    e_val[cnt] = v
                    e_cost[cnt] = 1
                    e_op[cnt] = 3
                    e_a[cnt] = j
                    e_b[cnt] = i
                    e_pen[cnt] = pab
                    core_s1[n_cs1] = cnt
                    n_cs1 += 1
                    cnt += 1
            elif a > b and a % b == 0 and cnt < load_lim:
                v = a // b
                p = _h64(v) & ht_mask
                while ht_k[p] != -1 and ht_k[p] != v:
                    p = (p + 1) & ht_mask
                if ht_k[p] == -1:
                    ht_k[p] = v
                    ht_eid[p] = cnt
                    e_val[cnt] = v
                    e_cost[cnt] = 1
                    e_op[cnt] = 3
                    e_a[cnt] = i
                    e_b[cnt] = j
                    e_pen[cnt] = pab
                    core_s1[n_cs1] = cnt
                    n_cs1 += 1
                    cnt += 1

    # 1b. Full S_1(V x V) (prefers lower penalty on existing cost-1 collision)
    for i in range(nV):
        if cnt >= load_lim:
            break
        a = V[i]
        pa = V_pen[i]
        for j in range(i, nV):
            if cnt >= load_lim:
                break
            b = V[j]
            pab = pa + V_pen[j]
            if a <= limit - b:
                v = a + b
                p = _h64(v) & ht_mask
                while ht_k[p] != -1 and ht_k[p] != v:
                    p = (p + 1) & ht_mask
                if ht_k[p] == -1:
                    ht_k[p] = v
                    ht_eid[p] = cnt
                    e_val[cnt] = v
                    e_cost[cnt] = 1
                    e_op[cnt] = 0
                    e_a[cnt] = i
                    e_b[cnt] = j
                    e_pen[cnt] = pab
                    cnt += 1
                else:
                    old = ht_eid[p]
                    if e_cost[old] == 1 and pab < e_pen[old]:
                        e_op[old] = 0
                        e_a[old] = i
                        e_b[old] = j
                        e_pen[old] = pab
            if b > a and cnt < load_lim:
                v = b - a
                p = _h64(v) & ht_mask
                while ht_k[p] != -1 and ht_k[p] != v:
                    p = (p + 1) & ht_mask
                if ht_k[p] == -1:
                    ht_k[p] = v
                    ht_eid[p] = cnt
                    e_val[cnt] = v
                    e_cost[cnt] = 1
                    e_op[cnt] = 1
                    e_a[cnt] = j
                    e_b[cnt] = i
                    e_pen[cnt] = pab
                    cnt += 1
                else:
                    old = ht_eid[p]
                    if e_cost[old] == 1 and pab < e_pen[old]:
                        e_op[old] = 1
                        e_a[old] = j
                        e_b[old] = i
                        e_pen[old] = pab
            elif a > b and cnt < load_lim:
                v = a - b
                p = _h64(v) & ht_mask
                while ht_k[p] != -1 and ht_k[p] != v:
                    p = (p + 1) & ht_mask
                if ht_k[p] == -1:
                    ht_k[p] = v
                    ht_eid[p] = cnt
                    e_val[cnt] = v
                    e_cost[cnt] = 1
                    e_op[cnt] = 1
                    e_a[cnt] = i
                    e_b[cnt] = j
                    e_pen[cnt] = pab
                    cnt += 1
                else:
                    old = ht_eid[p]
                    if e_cost[old] == 1 and pab < e_pen[old]:
                        e_op[old] = 1
                        e_a[old] = i
                        e_b[old] = j
                        e_pen[old] = pab
            if a <= limit // b and cnt < load_lim:
                v = a * b
                p = _h64(v) & ht_mask
                while ht_k[p] != -1 and ht_k[p] != v:
                    p = (p + 1) & ht_mask
                if ht_k[p] == -1:
                    ht_k[p] = v
                    ht_eid[p] = cnt
                    e_val[cnt] = v
                    e_cost[cnt] = 1
                    e_op[cnt] = 2
                    e_a[cnt] = i
                    e_b[cnt] = j
                    e_pen[cnt] = pab
                    cnt += 1
                else:
                    old = ht_eid[p]
                    if e_cost[old] == 1 and pab < e_pen[old]:
                        e_op[old] = 2
                        e_a[old] = i
                        e_b[old] = j
                        e_pen[old] = pab
            if b > a and b % a == 0 and cnt < load_lim:
                v = b // a
                p = _h64(v) & ht_mask
                while ht_k[p] != -1 and ht_k[p] != v:
                    p = (p + 1) & ht_mask
                if ht_k[p] == -1:
                    ht_k[p] = v
                    ht_eid[p] = cnt
                    e_val[cnt] = v
                    e_cost[cnt] = 1
                    e_op[cnt] = 3
                    e_a[cnt] = j
                    e_b[cnt] = i
                    e_pen[cnt] = pab
                    cnt += 1
            elif a > b and a % b == 0 and cnt < load_lim:
                v = a // b
                p = _h64(v) & ht_mask
                while ht_k[p] != -1 and ht_k[p] != v:
                    p = (p + 1) & ht_mask
                if ht_k[p] == -1:
                    ht_k[p] = v
                    ht_eid[p] = cnt
                    e_val[cnt] = v
                    e_cost[cnt] = 1
                    e_op[cnt] = 3
                    e_a[cnt] = i
                    e_b[cnt] = j
                    e_pen[cnt] = pab
                    cnt += 1

    # 2. S_2(V_core): core_s1[k] op V_core[jj] (and core_s1[k]^2)
    for kk in range(n_cs1):
        if cnt >= load_lim:
            break
        ei = int(core_s1[kk])
        a = e_val[ei]
        pa = e_pen[ei]
        if a <= limit // a and cnt < load_lim:
            v = a * a
            p = _h64(v) & ht_mask
            while ht_k[p] != -1 and ht_k[p] != v:
                p = (p + 1) & ht_mask
            if ht_k[p] == -1:
                ht_k[p] = v
                ht_eid[p] = cnt
                e_val[cnt] = v
                e_cost[cnt] = 2
                e_op[cnt] = 6
                e_a[cnt] = ei
                e_b[cnt] = ei
                e_pen[cnt] = pa
                cnt += 1
        for jj in range(nC):
            if cnt >= load_lim:
                break
            j = int(core_idx[jj])
            b = V[j]
            pab = pa + V_pen[j]
            if a <= limit - b:
                v = a + b
                p = _h64(v) & ht_mask
                while ht_k[p] != -1 and ht_k[p] != v:
                    p = (p + 1) & ht_mask
                if ht_k[p] == -1:
                    ht_k[p] = v
                    ht_eid[p] = cnt
                    e_val[cnt] = v
                    e_cost[cnt] = 2
                    e_op[cnt] = 0
                    e_a[cnt] = ei
                    e_b[cnt] = j
                    e_pen[cnt] = pab
                    cnt += 1
            if a > b and cnt < load_lim:
                v = a - b
                p = _h64(v) & ht_mask
                while ht_k[p] != -1 and ht_k[p] != v:
                    p = (p + 1) & ht_mask
                if ht_k[p] == -1:
                    ht_k[p] = v
                    ht_eid[p] = cnt
                    e_val[cnt] = v
                    e_cost[cnt] = 2
                    e_op[cnt] = 1
                    e_a[cnt] = ei
                    e_b[cnt] = j
                    e_pen[cnt] = pab
                    cnt += 1
            elif b > a and cnt < load_lim:
                v = b - a
                p = _h64(v) & ht_mask
                while ht_k[p] != -1 and ht_k[p] != v:
                    p = (p + 1) & ht_mask
                if ht_k[p] == -1:
                    ht_k[p] = v
                    ht_eid[p] = cnt
                    e_val[cnt] = v
                    e_cost[cnt] = 2
                    e_op[cnt] = 4
                    e_a[cnt] = ei
                    e_b[cnt] = j
                    e_pen[cnt] = pab
                    cnt += 1
            if a <= limit // b and cnt < load_lim:
                v = a * b
                p = _h64(v) & ht_mask
                while ht_k[p] != -1 and ht_k[p] != v:
                    p = (p + 1) & ht_mask
                if ht_k[p] == -1:
                    ht_k[p] = v
                    ht_eid[p] = cnt
                    e_val[cnt] = v
                    e_cost[cnt] = 2
                    e_op[cnt] = 2
                    e_a[cnt] = ei
                    e_b[cnt] = j
                    e_pen[cnt] = pab
                    cnt += 1

    e_val = e_val[:cnt]
    e_cost = e_cost[:cnt]
    e_op = e_op[:cnt]
    e_a = e_a[:cnt]
    e_b = e_b[:cnt]
    e_pen = e_pen[:cnt]
    order = np.argsort(e_val)
    s_val = e_val[order]
    s_eid = order.astype(np.int32)
    s_cost = e_cost[order]
    s_pen = e_pen[order]
    bloom = np.zeros(16384, dtype=np.uint64)
    for idx in range(cnt):
        h = _h64(e_val[idx])
        b1 = h & np.int64(1048575)
        bloom[b1 >> 6] |= np.uint64(1) << np.uint64(b1 & 63)
        b2 = (h >> np.int64(20)) & np.int64(1048575)
        bloom[b2 >> 6] |= np.uint64(1) << np.uint64(b2 & 63)
    return e_val, e_cost, e_op, e_a, e_b, e_pen, s_val, s_eid, s_cost, s_pen, bloom, ht_k, ht_eid


@njit(cache=True)
def search_unified_S(
    T: np.int64,
    e_cost: np.ndarray,
    e_pen: np.ndarray,
    s_val: np.ndarray,
    s_eid: np.ndarray,
    s_cost: np.ndarray,
    s_pen: np.ndarray,
    bloom: np.ndarray,
    ht_k: np.ndarray,
    ht_eid: np.ndarray,
    limit: np.int64,
    cap_ops: int,
    win_rad: int = 1,
    n_res: int = 16,
) -> tuple[
    int,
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
]:
    """Two-pointer + L2-Bloom hash-window MITM over S = S_0(V) U S_1(V) U S_2(V_core)."""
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
            return (
                c0,
                int(e_pen[e0]),
                e0,
                -1,
                -1,
                -1,
                0,
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.int8),
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.int8),
                np.empty(0, dtype=np.int8),
            )

    r_score = np.full(n_res, 1e18, dtype=np.float64)
    r_err = np.full(n_res, _INF_ERR, dtype=np.int64)
    r_bops = np.zeros(n_res, dtype=np.int8)
    r_e1 = np.full(n_res, -1, dtype=np.int32)
    r_e2 = np.full(n_res, -1, dtype=np.int32)
    r_op = np.zeros(n_res, dtype=np.int8)
    r_se = np.zeros(n_res, dtype=np.int8)
    worst_sc = 1e18

    if nS == 0:
        return (
            best_c, best_pen, be1, be2, bop, be3, bs3,
            r_err, r_bops, r_e1, r_e2, r_op, r_se,
        )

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
                    e3 = _ht_get_bloom(err, bloom, ht_k, ht_eid, ht_mask)
                    if e3 != -1:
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
        if s != T and n_res > 0:
            bc = c1 + int(s_cost[r]) + 1
            if bc + 2 <= best_c:
                err = T - s if T > s else s - T
                sc = math.log2(float(err)) + float(bc) * 5.7
                if sc < worst_sc:
                    mx_i = 0
                    mx_s = r_score[0]
                    for k in range(1, n_res):
                        if r_score[k] > mx_s:
                            mx_s = r_score[k]
                            mx_i = k
                    if sc < mx_s:
                        r_score[mx_i] = sc
                        r_err[mx_i] = err
                        r_bops[mx_i] = bc
                        r_e1[mx_i] = int(s_eid[l])
                        r_e2[mx_i] = int(s_eid[r])
                        r_op[mx_i] = 0
                        r_se[mx_i] = 1 if T > s else -1
                        cw = r_score[0]
                        for k in range(1, n_res):
                            if r_score[k] > cw:
                                cw = r_score[k]
                        worst_sc = cw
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
                    e3 = _ht_get_bloom(err, bloom, ht_k, ht_eid, ht_mask)
                    if e3 != -1:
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
        if diff != T and n_res > 0:
            bc = c1 + int(s_cost[r]) + 1
            if bc + 2 <= best_c:
                err = T - diff if T > diff else diff - T
                sc = math.log2(float(err)) + float(bc) * 5.7
                if sc < worst_sc:
                    mx_i = 0
                    mx_s = r_score[0]
                    for k in range(1, n_res):
                        if r_score[k] > mx_s:
                            mx_s = r_score[k]
                            mx_i = k
                    if sc < mx_s:
                        r_score[mx_i] = sc
                        r_err[mx_i] = err
                        r_bops[mx_i] = bc
                        r_e1[mx_i] = int(s_eid[r])
                        r_e2[mx_i] = int(s_eid[l])
                        r_op[mx_i] = 1
                        r_se[mx_i] = 1 if T > diff else -1
                        cw = r_score[0]
                        for k in range(1, n_res):
                            if r_score[k] > cw:
                                cw = r_score[k]
                        worst_sc = cw
        if diff < T:
            r += 1
        elif diff > T:
            l += 1
        else:
            l += 1
            r += 1

    # 3. S[l] * S[r] ~ T (hoisted max_b = limit // a eliminates inner idiv!)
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
                    e3 = _ht_get_bloom(err, bloom, ht_k, ht_eid, ht_mask)
                    if e3 != -1:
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
        if prod != T and n_res > 0:
            bc = c1 + int(s_cost[r]) + 1
            if bc + 2 <= best_c:
                err = T - prod if T > prod else prod - T
                sc = math.log2(float(err)) + float(bc) * 5.7
                if sc < worst_sc:
                    mx_i = 0
                    mx_s = r_score[0]
                    for k in range(1, n_res):
                        if r_score[k] > mx_s:
                            mx_s = r_score[k]
                            mx_i = k
                    if sc < mx_s:
                        r_score[mx_i] = sc
                        r_err[mx_i] = err
                        r_bops[mx_i] = bc
                        r_e1[mx_i] = int(s_eid[l])
                        r_e2[mx_i] = int(s_eid[r])
                        r_op[mx_i] = 2
                        r_se[mx_i] = 1 if T > prod else -1
                        cw = r_score[0]
                        for k in range(1, n_res):
                            if r_score[k] > cw:
                                cw = r_score[k]
                        worst_sc = cw
        if prod < T:
            l += 1
        elif prod > T:
            r -= 1
        else:
            l += 1
            r -= 1

    return (
        best_c, best_pen, be1, be2, bop, be3, bs3,
        r_err, r_bops, r_e1, r_e2, r_op, r_se,
    )


# ---------------------------------------------------------------------------
# Engine B: Fast P = S_1(V) Exact 0..4 / 5..8-Op Kernel (for Deep-DAG & Mixed)
# ---------------------------------------------------------------------------

@njit(cache=True)
def build_vp_tables(
    V: np.ndarray,
    V_pen: np.ndarray,
    limit: np.int64,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Build V_ht and sorted deduplicated P = S_1(V) + P_ht."""
    M = len(V)
    v_bits = 10
    while (1 << v_bits) < M * 4:
        v_bits += 1
    v_cap = np.int64(1) << v_bits
    v_mask = v_cap - 1
    v_ht_k = np.full(v_cap, -1, dtype=np.int64)
    v_ht_i = np.full(v_cap, -1, dtype=np.int32)
    for i in range(M):
        v = V[i]
        p = _h64(v) & v_mask
        while v_ht_k[p] != -1 and v_ht_k[p] != v:
            p = (p + 1) & v_mask
        if v_ht_k[p] == -1:
            v_ht_k[p] = v
            v_ht_i[p] = i

    max_sz = M * (M + 1) * 2 + 16
    vals = np.empty(max_sz, dtype=np.int64)
    ops = np.empty(max_sz, dtype=np.int8)
    ii = np.empty(max_sz, dtype=np.int16)
    jj = np.empty(max_sz, dtype=np.int16)
    pens = np.empty(max_sz, dtype=np.int32)
    cnt = 0
    for a_idx in range(M):
        a = V[a_idx]
        pa = V_pen[a_idx]
        for b_idx in range(a_idx, M):
            b = V[b_idx]
            pab = pa + V_pen[b_idx]
            if a <= limit - b:
                vals[cnt] = a + b
                ops[cnt] = 0
                ii[cnt] = a_idx
                jj[cnt] = b_idx
                pens[cnt] = pab
                cnt += 1
            if b > a:
                vals[cnt] = b - a
                ops[cnt] = 1
                ii[cnt] = b_idx
                jj[cnt] = a_idx
                pens[cnt] = pab
                cnt += 1
            elif a > b:
                vals[cnt] = a - b
                ops[cnt] = 1
                ii[cnt] = a_idx
                jj[cnt] = b_idx
                pens[cnt] = pab
                cnt += 1
            if a <= limit // b:
                vals[cnt] = a * b
                ops[cnt] = 2
                ii[cnt] = a_idx
                jj[cnt] = b_idx
                pens[cnt] = pab
                cnt += 1
            if b > a and b % a == 0:
                vals[cnt] = b // a
                ops[cnt] = 3
                ii[cnt] = b_idx
                jj[cnt] = a_idx
                pens[cnt] = pab
                cnt += 1
            elif a > b and a % b == 0:
                vals[cnt] = a // b
                ops[cnt] = 3
                ii[cnt] = a_idx
                jj[cnt] = b_idx
                pens[cnt] = pab
                cnt += 1

    vals = vals[:cnt]
    order = np.argsort(vals)
    out_v = np.empty(cnt, dtype=np.int64)
    out_op = np.empty(cnt, dtype=np.int8)
    out_i = np.empty(cnt, dtype=np.int16)
    out_j = np.empty(cnt, dtype=np.int16)
    out_pen = np.empty(cnt, dtype=np.int32)
    u = 0
    for k in range(cnt):
        idx = order[k]
        v = vals[idx]
        if u == 0 or v != out_v[u - 1]:
            out_v[u] = v
            out_op[u] = ops[idx]
            out_i[u] = ii[idx]
            out_j[u] = jj[idx]
            out_pen[u] = pens[idx]
            u += 1
        elif pens[idx] < out_pen[u - 1]:
            out_op[u - 1] = ops[idx]
            out_i[u - 1] = ii[idx]
            out_j[u - 1] = jj[idx]
            out_pen[u - 1] = pens[idx]

    P_val = out_v[:u]
    P_op = out_op[:u]
    P_i = out_i[:u]
    P_j = out_j[:u]
    P_pen = out_pen[:u]

    p_bits = 12
    while (1 << p_bits) < u * 2 + 16:
        p_bits += 1
    p_cap = np.int64(1) << p_bits
    p_mask = p_cap - 1
    p_ht_k = np.full(p_cap, -1, dtype=np.int64)
    p_ht_i = np.full(p_cap, -1, dtype=np.int32)
    for k in range(u):
        v = P_val[k]
        pos = _h64(v) & p_mask
        while p_ht_k[pos] != -1:
            pos = (pos + 1) & p_mask
        p_ht_k[pos] = v
        p_ht_i[pos] = k

    return v_ht_k, v_ht_i, P_val, P_op, P_i, P_j, P_pen, p_ht_k, p_ht_i


@njit(cache=True)
def solve_exact_upto4(
    T: np.int64,
    V: np.ndarray,
    V_pen: np.ndarray,
    v_ht_k: np.ndarray,
    v_ht_i: np.ndarray,
    P_val: np.ndarray,
    P_pen: np.ndarray,
    p_ht_k: np.ndarray,
    p_ht_i: np.ndarray,
    limit: np.int64,
    cap_ops: int,
) -> tuple[int, int, int, int, int, int, int, int]:
    """Exact 0..4 op lookup in V and P = S_1(V)."""
    v_mask = np.int64(len(v_ht_k) - 1)
    p_mask = np.int64(len(p_ht_k) - 1)
    nV = len(V)
    nP = len(P_val)

    vi = _ht_get(T, v_ht_k, v_ht_i, v_mask)
    if vi != -1:
        return 0, int(V_pen[vi]), 0, vi, -1, 0, -1, 0
    if cap_ops <= 0:
        return 99, 0, -1, -1, -1, 0, -1, 0

    pi = _ht_get(T, p_ht_k, p_ht_i, p_mask)
    if pi != -1:
        return 1, int(P_pen[pi]), 1, pi, -1, 0, -1, 0
    if cap_ops <= 1:
        return 99, 0, -1, -1, -1, 0, -1, 0

    best_c = cap_ops + 1
    best_pen = 1_000_000_000
    bk = -1
    ba = -1
    bb = -1
    bop = 0
    bc = -1
    bs2 = 0

    for j in range(nV):
        v = V[j]
        vp = int(V_pen[j])
        if T > v:
            idx = _ht_get(T - v, p_ht_k, p_ht_i, p_mask)
            if idx != -1:
                pen = int(P_pen[idx]) + vp
                if 2 < best_c or (2 == best_c and pen < best_pen):
                    best_c = 2
                    best_pen = pen
                    bk = 2
                    ba = idx
                    bb = j
                    bop = 0
                    bc = -1
                    bs2 = 0
        if T <= limit - v:
            idx = _ht_get(T + v, p_ht_k, p_ht_i, p_mask)
            if idx != -1:
                pen = int(P_pen[idx]) + vp
                if 2 < best_c or (2 == best_c and pen < best_pen):
                    best_c = 2
                    best_pen = pen
                    bk = 2
                    ba = idx
                    bb = j
                    bop = 1
                    bc = -1
                    bs2 = 0
        if v > T:
            idx = _ht_get(v - T, p_ht_k, p_ht_i, p_mask)
            if idx != -1:
                pen = int(P_pen[idx]) + vp
                if 2 < best_c or (2 == best_c and pen < best_pen):
                    best_c = 2
                    best_pen = pen
                    bk = 2
                    ba = idx
                    bb = j
                    bop = 2
                    bc = -1
                    bs2 = 0
        if v >= 2 and T % v == 0:
            idx = _ht_get(T // v, p_ht_k, p_ht_i, p_mask)
            if idx != -1:
                pen = int(P_pen[idx]) + vp
                if 2 < best_c or (2 == best_c and pen < best_pen):
                    best_c = 2
                    best_pen = pen
                    bk = 2
                    ba = idx
                    bb = j
                    bop = 3
                    bc = -1
                    bs2 = 0
        if v >= 2 and T <= limit // v:
            idx = _ht_get(T * v, p_ht_k, p_ht_i, p_mask)
            if idx != -1:
                pen = int(P_pen[idx]) + vp
                if 2 < best_c or (2 == best_c and pen < best_pen):
                    best_c = 2
                    best_pen = pen
                    bk = 2
                    ba = idx
                    bb = j
                    bop = 4
                    bc = -1
                    bs2 = 0

    if best_c <= 2 or cap_ops <= 2 or nP == 0:
        return best_c, best_pen, bk, ba, bb, bop, bc, bs2

    max_V = V[nV - 1] if nV > 0 else np.int64(0)
    hi_T = _bsearch_ge(P_val, T)
    if hi_T >= nP:
        hi_T = nP - 1

    # 3a. P + P (and +- V)
    l = 0
    r = hi_T
    while l <= r:
        pl = P_val[l]
        pr = P_val[r]
        if pl > limit - pr:
            r -= 1
            continue
        s = pl + pr
        if s == T:
            pen = int(P_pen[l]) + int(P_pen[r])
            if 3 < best_c or (3 == best_c and pen < best_pen):
                best_c = 3
                best_pen = pen
                bk = 3
                ba = l
                bb = r
                bop = 0
                bc = -1
                bs2 = 0
            l += 1
            r -= 1
        else:
            if cap_ops >= 4 and best_c > 3:
                err = T - s if T > s else s - T
                if err <= max_V:
                    vi = _ht_get(err, v_ht_k, v_ht_i, v_mask)
                    if vi != -1:
                        pen = int(P_pen[l]) + int(P_pen[r]) + int(V_pen[vi])
                        if 4 < best_c or (4 == best_c and pen < best_pen):
                            best_c = 4
                            best_pen = pen
                            bk = 5
                            ba = l
                            bb = r
                            bop = 0
                            bc = vi
                            bs2 = 1 if T > s else -1
            if s < T:
                l += 1
            else:
                r -= 1

    # 3b. P - P (and +- V)
    l = 0
    r = _bsearch_ge(P_val, T)
    while l < nP and r < nP:
        if r <= l:
            r = l + 1
            if r >= nP:
                break
        diff = P_val[r] - P_val[l]
        if diff == T:
            pen = int(P_pen[r]) + int(P_pen[l])
            if 3 < best_c or (3 == best_c and pen < best_pen):
                best_c = 3
                best_pen = pen
                bk = 3
                ba = r
                bb = l
                bop = 1
                bc = -1
                bs2 = 0
            l += 1
            r += 1
        else:
            if cap_ops >= 4 and best_c > 3:
                err = T - diff if T > diff else diff - T
                if err <= max_V:
                    vi = _ht_get(err, v_ht_k, v_ht_i, v_mask)
                    if vi != -1:
                        pen = int(P_pen[r]) + int(P_pen[l]) + int(V_pen[vi])
                        if 4 < best_c or (4 == best_c and pen < best_pen):
                            best_c = 4
                            best_pen = pen
                            bk = 5
                            ba = r
                            bb = l
                            bop = 1
                            bc = vi
                            bs2 = 1 if T > diff else -1
            if diff < T:
                r += 1
            else:
                l += 1

    # 3c. P * P (and +- V)
    l = 0
    r = hi_T
    prev_l = -1
    max_b = limit
    while l <= r:
        a = P_val[l]
        if l != prev_l:
            max_b = limit // a
            prev_l = l
        b = P_val[r]
        if b > max_b:
            r -= 1
            continue
        prod = a * b
        if prod == T:
            pen = int(P_pen[l]) + int(P_pen[r])
            if 3 < best_c or (3 == best_c and pen < best_pen):
                best_c = 3
                best_pen = pen
                bk = 3
                ba = l
                bb = r
                bop = 2
                bc = -1
                bs2 = 0
            l += 1
            r -= 1
        else:
            if cap_ops >= 4 and best_c > 3:
                err = T - prod if T > prod else prod - T
                if err <= max_V:
                    vi = _ht_get(err, v_ht_k, v_ht_i, v_mask)
                    if vi != -1:
                        pen = int(P_pen[l]) + int(P_pen[r]) + int(V_pen[vi])
                        if 4 < best_c or (4 == best_c and pen < best_pen):
                            best_c = 4
                            best_pen = pen
                            bk = 5
                            ba = l
                            bb = r
                            bop = 2
                            bc = vi
                            bs2 = 1 if T > prod else -1
            if prod < T:
                l += 1
            else:
                r -= 1

    return best_c, best_pen, bk, ba, bb, bop, bc, bs2


@njit(cache=True)
def search_vp_numba(
    T: np.int64,
    V: np.ndarray,
    V_pen: np.ndarray,
    v_ht_k: np.ndarray,
    v_ht_i: np.ndarray,
    P_val: np.ndarray,
    P_pen: np.ndarray,
    p_ht_k: np.ndarray,
    p_ht_i: np.ndarray,
    limit: np.int64,
    cap_ops: int,
    win_rad: int = 4,
    n_res: int = 32,
) -> tuple[Any, ...]:
    """0..8 op search over V and P = S_1(V) with hash-window & 2-level exact solving."""
    v_mask = np.int64(len(v_ht_k) - 1)
    p_mask = np.int64(len(p_ht_k) - 1)
    nV = len(V)
    nP = len(P_val)
    max_V = V[nV - 1] if nV > 0 else np.int64(0)
    max_P = P_val[nP - 1] if nP > 0 else np.int64(0)

    c0, pen0, k0, a0, b0, op0, cc0, s0 = solve_exact_upto4(
        T, V, V_pen, v_ht_k, v_ht_i, P_val, P_pen, p_ht_k, p_ht_i, limit, min(cap_ops, 4)
    )
    best_c = cap_ops + 1
    best_pen = 1_000_000_000
    btk = -1
    bta = -1
    btb = -1
    btop1 = 0
    btse = 0
    bsk = -1
    bsa = -1
    bsb = -1
    bsop = 0
    bsc = -1
    bss2 = 0

    if k0 != -1 and c0 < best_c:
        best_c = c0
        best_pen = pen0
        btk = 0
        bsk = k0
        bsa = a0
        bsb = b0
        bsop = op0
        bsc = cc0
        bss2 = s0
    if best_c <= 3 or nP == 0:
        return (
            best_c, best_pen, btk, bta, btb, btop1, btse,
            bsk, bsa, bsb, bsop, bsc, bss2,
            np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int8),
            np.empty(0, dtype=np.int8), np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int8),
            np.empty(0, dtype=np.int8),
        )

    tot_r = 8 + 16 + n_res
    r_err = np.full(tot_r, _INF_ERR, dtype=np.int64)
    r_bops = np.zeros(tot_r, dtype=np.int8)
    r_tk = np.zeros(tot_r, dtype=np.int8)
    r_ta = np.full(tot_r, -1, dtype=np.int32)
    r_tb = np.full(tot_r, -1, dtype=np.int32)
    r_top1 = np.zeros(tot_r, dtype=np.int8)
    r_tse = np.zeros(tot_r, dtype=np.int8)
    r_pen = np.zeros(tot_r, dtype=np.int32)

    # A. 1-op approx: P
    pos = _bsearch_ge(P_val, T)
    for d in range(-8, 9):
        idx = pos + d
        if 0 <= idx < nP:
            w = P_val[idx]
            err = T - w if T >= w else w - T
            if err == 0:
                continue
            se = np.int8(1 if T > w else -1)
            mx_i = 0
            mx_e = r_err[0]
            for k in range(1, 8):
                if r_err[k] > mx_e:
                    mx_e = r_err[k]
                    mx_i = k
            if err < mx_e:
                r_err[mx_i] = err
                r_bops[mx_i] = 1
                r_tk[mx_i] = 1
                r_ta[mx_i] = idx
                r_tb[mx_i] = -1
                r_top1[mx_i] = 0
                r_tse[mx_i] = se
                r_pen[mx_i] = P_pen[idx]

    # B. 2-op approx: P op V (plus exact 4-op (P op V) +- P)
    off_b = 8
    for vi in range(nV):
        v = V[vi]
        vp = int(V_pen[vi])
        if T > v:
            pos = _bsearch_ge(P_val, T - v)
            for d in range(-2, 3):
                idx = pos + d
                if 0 <= idx < nP and P_val[idx] <= limit - v:
                    w = P_val[idx] + v
                    if w != T:
                        err = T - w if T > w else w - T
                        se = np.int8(1 if T > w else -1)
                        if best_c > 4 and err <= max_P:
                            pi3 = _ht_get(err, p_ht_k, p_ht_i, p_mask)
                            if pi3 != -1:
                                pen = int(P_pen[idx]) + vp + int(P_pen[pi3])
                                if 4 < best_c or (4 == best_c and pen < best_pen):
                                    best_c = 4
                                    best_pen = pen
                                    btk = 2
                                    bta = idx
                                    btb = vi
                                    btop1 = 0
                                    btse = se
                                    bsk = 1
                                    bsa = pi3
                                    bsb = -1
                                    bsop = 0
                                    bsc = -1
                                    bss2 = 0
                        mx_i = off_b
                        mx_e = r_err[off_b]
                        for k in range(off_b + 1, off_b + 16):
                            if r_err[k] > mx_e:
                                mx_e = r_err[k]
                                mx_i = k
                        if err < mx_e:
                            r_err[mx_i] = err
                            r_bops[mx_i] = 2
                            r_tk[mx_i] = 2
                            r_ta[mx_i] = idx
                            r_tb[mx_i] = vi
                            r_top1[mx_i] = 0
                            r_tse[mx_i] = se
                            r_pen[mx_i] = P_pen[idx] + vp
        if T <= limit - v:
            pos = _bsearch_ge(P_val, T + v)
            for d in range(-2, 3):
                idx = pos + d
                if 0 <= idx < nP and P_val[idx] > v:
                    w = P_val[idx] - v
                    if w != T:
                        err = T - w if T > w else w - T
                        se = np.int8(1 if T > w else -1)
                        if best_c > 4 and err <= max_P:
                            pi3 = _ht_get(err, p_ht_k, p_ht_i, p_mask)
                            if pi3 != -1:
                                pen = int(P_pen[idx]) + vp + int(P_pen[pi3])
                                if 4 < best_c or (4 == best_c and pen < best_pen):
                                    best_c = 4
                                    best_pen = pen
                                    btk = 2
                                    bta = idx
                                    btb = vi
                                    btop1 = 1
                                    btse = se
                                    bsk = 1
                                    bsa = pi3
                                    bsb = -1
                                    bsop = 0
                                    bsc = -1
                                    bss2 = 0
                        mx_i = off_b
                        mx_e = r_err[off_b]
                        for k in range(off_b + 1, off_b + 16):
                            if r_err[k] > mx_e:
                                mx_e = r_err[k]
                                mx_i = k
                        if err < mx_e:
                            r_err[mx_i] = err
                            r_bops[mx_i] = 2
                            r_tk[mx_i] = 2
                            r_ta[mx_i] = idx
                            r_tb[mx_i] = vi
                            r_top1[mx_i] = 1
                            r_tse[mx_i] = se
                            r_pen[mx_i] = P_pen[idx] + vp
        if v >= 2:
            pos = _bsearch_ge(P_val, T // v)
            for d in range(-2, 3):
                idx = pos + d
                if 0 <= idx < nP and P_val[idx] <= limit // v:
                    w = P_val[idx] * v
                    if w != T:
                        err = T - w if T > w else w - T
                        se = np.int8(1 if T > w else -1)
                        if best_c > 4 and err <= max_P:
                            pi3 = _ht_get(err, p_ht_k, p_ht_i, p_mask)
                            if pi3 != -1:
                                pen = int(P_pen[idx]) + vp + int(P_pen[pi3])
                                if 4 < best_c or (4 == best_c and pen < best_pen):
                                    best_c = 4
                                    best_pen = pen
                                    btk = 2
                                    bta = idx
                                    btb = vi
                                    btop1 = 3
                                    btse = se
                                    bsk = 1
                                    bsa = pi3
                                    bsb = -1
                                    bsop = 0
                                    bsc = -1
                                    bss2 = 0
                        mx_i = off_b
                        mx_e = r_err[off_b]
                        for k in range(off_b + 1, off_b + 16):
                            if r_err[k] > mx_e:
                                mx_e = r_err[k]
                                mx_i = k
                        if err < mx_e:
                            r_err[mx_i] = err
                            r_bops[mx_i] = 2
                            r_tk[mx_i] = 2
                            r_ta[mx_i] = idx
                            r_tb[mx_i] = vi
                            r_top1[mx_i] = 3
                            r_tse[mx_i] = se
                            r_pen[mx_i] = P_pen[idx] + vp

    # C. 3-op two-pointer with range-guarded +-win_rad band
    off_c = 24
    cur_worst = r_err[off_c]
    hi_T = _bsearch_ge(P_val, T)
    if hi_T >= nP:
        hi_T = nP - 1

    # C1. P + P
    l = 0
    r = hi_T
    while l <= r:
        pl = P_val[l]
        pr = P_val[r]
        if pl > limit - pr:
            r -= 1
            continue
        s = pl + pr
        if best_c >= 5 and (T - s if T > s else s - T) <= max_P:
            r_lo = r - win_rad if r - win_rad > l else l
            r_hi = r + win_rad if r + win_rad < nP else nP - 1
            for rr in range(r_lo, r_hi + 1):
                pv = P_val[rr]
                if pl <= limit - pv:
                    sw = pl + pv
                    if sw != T:
                        err = T - sw if T > sw else sw - T
                        se = np.int8(1 if T > sw else -1)
                        if best_c > 4 and err <= max_V:
                            vi = _ht_get(err, v_ht_k, v_ht_i, v_mask)
                            if vi != -1:
                                pen = int(P_pen[l]) + int(P_pen[rr]) + int(V_pen[vi])
                                if 4 < best_c or (4 == best_c and pen < best_pen):
                                    best_c = 4
                                    best_pen = pen
                                    btk = 3
                                    bta = l
                                    btb = rr
                                    btop1 = 0
                                    btse = se
                                    bsk = 0
                                    bsa = vi
                                    bsb = -1
                                    bsop = 0
                                    bsc = -1
                                    bss2 = 0
                        if best_c >= 5 and err <= max_P:
                            pi3 = _ht_get(err, p_ht_k, p_ht_i, p_mask)
                            if pi3 != -1:
                                pen = int(P_pen[l]) + int(P_pen[rr]) + int(P_pen[pi3])
                                if 5 < best_c or (5 == best_c and pen < best_pen):
                                    best_c = 5
                                    best_pen = pen
                                    btk = 3
                                    bta = l
                                    btb = rr
                                    btop1 = 0
                                    btse = se
                                    bsk = 1
                                    bsa = pi3
                                    bsb = -1
                                    bsop = 0
                                    bsc = -1
                                    bss2 = 0
        if s != T:
            err = T - s if T > s else s - T
            if err < cur_worst:
                se = np.int8(1 if T > s else -1)
                mx_i = off_c
                mx_e = r_err[off_c]
                for k in range(off_c + 1, off_c + n_res):
                    if r_err[k] > mx_e:
                        mx_e = r_err[k]
                        mx_i = k
                if err < mx_e:
                    r_err[mx_i] = err
                    r_bops[mx_i] = 3
                    r_tk[mx_i] = 3
                    r_ta[mx_i] = l
                    r_tb[mx_i] = r
                    r_top1[mx_i] = 0
                    r_tse[mx_i] = se
                    r_pen[mx_i] = P_pen[l] + P_pen[r]
                    cw = r_err[off_c]
                    for k in range(off_c + 1, off_c + n_res):
                        if r_err[k] > cw:
                            cw = r_err[k]
                    cur_worst = cw
        if s < T:
            l += 1
        elif s > T:
            r -= 1
        else:
            l += 1
            r -= 1

    # C2. P - P
    l = 0
    r = _bsearch_ge(P_val, T)
    while l < nP and r < nP:
        if r <= l:
            r = l + 1
            if r >= nP:
                break
        pl = P_val[l]
        diff = P_val[r] - pl
        if best_c >= 5 and (T - diff if T > diff else diff - T) <= max_P:
            r_lo = r - win_rad if r - win_rad > l + 1 else l + 1
            r_hi = r + win_rad if r + win_rad < nP else nP - 1
            for rr in range(r_lo, r_hi + 1):
                dw = P_val[rr] - pl
                if dw != T:
                    err = T - dw if T > dw else dw - T
                    se = np.int8(1 if T > dw else -1)
                    if best_c > 4 and err <= max_V:
                        vi = _ht_get(err, v_ht_k, v_ht_i, v_mask)
                        if vi != -1:
                            pen = int(P_pen[rr]) + int(P_pen[l]) + int(V_pen[vi])
                            if 4 < best_c or (4 == best_c and pen < best_pen):
                                best_c = 4
                                best_pen = pen
                                btk = 3
                                bta = rr
                                btb = l
                                btop1 = 1
                                btse = se
                                bsk = 0
                                bsa = vi
                                bsb = -1
                                bsop = 0
                                bsc = -1
                                bss2 = 0
                    if best_c >= 5 and err <= max_P:
                        pi3 = _ht_get(err, p_ht_k, p_ht_i, p_mask)
                        if pi3 != -1:
                            pen = int(P_pen[rr]) + int(P_pen[l]) + int(P_pen[pi3])
                            if 5 < best_c or (5 == best_c and pen < best_pen):
                                best_c = 5
                                best_pen = pen
                                btk = 3
                                bta = rr
                                btb = l
                                btop1 = 1
                                btse = se
                                bsk = 1
                                bsa = pi3
                                bsb = -1
                                bsop = 0
                                bsc = -1
                                bss2 = 0
        if diff != T:
            err = T - diff if T > diff else diff - T
            if err < cur_worst:
                se = np.int8(1 if T > diff else -1)
                mx_i = off_c
                mx_e = r_err[off_c]
                for k in range(off_c + 1, off_c + n_res):
                    if r_err[k] > mx_e:
                        mx_e = r_err[k]
                        mx_i = k
                if err < mx_e:
                    r_err[mx_i] = err
                    r_bops[mx_i] = 3
                    r_tk[mx_i] = 3
                    r_ta[mx_i] = r
                    r_tb[mx_i] = l
                    r_top1[mx_i] = 1
                    r_tse[mx_i] = se
                    r_pen[mx_i] = P_pen[r] + P_pen[l]
                    cw = r_err[off_c]
                    for k in range(off_c + 1, off_c + n_res):
                        if r_err[k] > cw:
                            cw = r_err[k]
                    cur_worst = cw
        if diff < T:
            r += 1
        elif diff > T:
            l += 1
        else:
            l += 1
            r += 1

    # C3. P * P (hoisted max_b = limit // a)
    l = 0
    r = hi_T
    prev_l = -1
    max_b = limit
    while l <= r:
        a = P_val[l]
        if l != prev_l:
            max_b = limit // a
            prev_l = l
        b = P_val[r]
        if b > max_b:
            r -= 1
            continue
        prod = a * b
        if best_c >= 5 and (T - prod if T > prod else prod - T) <= max_P:
            r_lo = r - win_rad if r - win_rad > l else l
            r_hi = r + win_rad if r + win_rad < nP else nP - 1
            for rr in range(r_lo, r_hi + 1):
                bb_v = P_val[rr]
                if bb_v > max_b:
                    break
                pw = a * bb_v
                if pw != T:
                    err = T - pw if T > pw else pw - T
                    se = np.int8(1 if T > pw else -1)
                    if best_c > 4 and err <= max_V:
                        vi = _ht_get(err, v_ht_k, v_ht_i, v_mask)
                        if vi != -1:
                            pen = int(P_pen[l]) + int(P_pen[rr]) + int(V_pen[vi])
                            if 4 < best_c or (4 == best_c and pen < best_pen):
                                best_c = 4
                                best_pen = pen
                                btk = 3
                                bta = l
                                btb = rr
                                btop1 = 2
                                btse = se
                                bsk = 0
                                bsa = vi
                                bsb = -1
                                bsop = 0
                                bsc = -1
                                bss2 = 0
                    if best_c >= 5 and err <= max_P:
                        pi3 = _ht_get(err, p_ht_k, p_ht_i, p_mask)
                        if pi3 != -1:
                            pen = int(P_pen[l]) + int(P_pen[rr]) + int(P_pen[pi3])
                            if 5 < best_c or (5 == best_c and pen < best_pen):
                                best_c = 5
                                best_pen = pen
                                btk = 3
                                bta = l
                                btb = rr
                                btop1 = 2
                                btse = se
                                bsk = 1
                                bsa = pi3
                                bsb = -1
                                bsop = 0
                                bsc = -1
                                bss2 = 0
        if prod != T:
            err = T - prod if T > prod else prod - T
            if err < cur_worst:
                se = np.int8(1 if T > prod else -1)
                mx_i = off_c
                mx_e = r_err[off_c]
                for k in range(off_c + 1, off_c + n_res):
                    if r_err[k] > mx_e:
                        mx_e = r_err[k]
                        mx_i = k
                if err < mx_e:
                    r_err[mx_i] = err
                    r_bops[mx_i] = 3
                    r_tk[mx_i] = 3
                    r_ta[mx_i] = l
                    r_tb[mx_i] = r
                    r_top1[mx_i] = 2
                    r_tse[mx_i] = se
                    r_pen[mx_i] = P_pen[l] + P_pen[r]
                    cw = r_err[off_c]
                    for k in range(off_c + 1, off_c + n_res):
                        if r_err[k] > cw:
                            cw = r_err[k]
                    cur_worst = cw
        if prod < T:
            l += 1
        elif prod > T:
            r -= 1
        else:
            l += 1
            r -= 1

    # D. Two-tier exact residual solving:
    #   Pass 1 (all tot_r): ultra-fast O(nV) exact 0..2 op check!
    #   Pass 2 (top deep_k smallest residuals): full 3..4 op P-op-P check!
    for k in range(tot_r):
        err = r_err[k]
        if err >= _INF_ERR - 1:
            continue
        bops = int(r_bops[k])
        rem_cap = min(best_c - bops - 1, 2)
        if rem_cap < 0:
            continue
        ec, epen, ek, ea, eb, eop, ecc, es2 = solve_exact_upto4(
            err, V, V_pen, v_ht_k, v_ht_i, P_val, P_pen, p_ht_k, p_ht_i, limit, rem_cap
        )
        if ek != -1:
            tot_c = bops + 1 + ec
            tot_pen = int(r_pen[k]) + epen
            if tot_c < best_c or (tot_c == best_c and tot_pen < best_pen):
                best_c = tot_c
                best_pen = tot_pen
                btk = int(r_tk[k])
                bta = int(r_ta[k])
                btb = int(r_tb[k])
                btop1 = int(r_top1[k])
                btse = int(r_tse[k])
                bsk = ek
                bsa = ea
                bsb = eb
                bsop = eop
                bsc = ecc
                bss2 = es2

    deep_k = 10 if n_res >= 20 else 3
    if best_c > 4 and deep_k > 0:
        order_r = np.argsort(r_err)
        tried = 0
        for oi in range(tot_r):
            if tried >= deep_k:
                break
            k = int(order_r[oi])
            err = r_err[k]
            if err >= _INF_ERR - 1:
                break
            bops = int(r_bops[k])
            rem_cap = min(best_c - bops - 1, 4)
            if rem_cap < 3:
                continue
            tried += 1
            ec, epen, ek, ea, eb, eop, ecc, es2 = solve_exact_upto4(
                err, V, V_pen, v_ht_k, v_ht_i, P_val, P_pen, p_ht_k, p_ht_i, limit, rem_cap
            )
            if ek != -1:
                tot_c = bops + 1 + ec
                tot_pen = int(r_pen[k]) + epen
                if tot_c < best_c or (tot_c == best_c and tot_pen < best_pen):
                    best_c = tot_c
                    best_pen = tot_pen
                    btk = int(r_tk[k])
                    bta = int(r_ta[k])
                    btb = int(r_tb[k])
                    btop1 = int(r_top1[k])
                    btse = int(r_tse[k])
                    bsk = ek
                    bsa = ea
                    bsb = eb
                    bsop = eop
                    bsc = ecc
                    bss2 = es2

    return (
        best_c, best_pen, btk, bta, btb, btop1, btse,
        bsk, bsa, bsb, bsop, bsc, bss2,
        r_err, r_bops, r_tk, r_ta, r_tb, r_top1, r_tse,
    )


def warmup_numba_3b() -> None:
    """Compile and cache all Numba kernels once before launching worker processes."""
    V = np.array([1, 2, 3, 5, 7], dtype=np.int64)
    V_pen = np.zeros(5, dtype=np.int32)
    core = np.arange(5, dtype=np.int32)
    lim = np.int64(100_000)
    _, ec, _, _, _, ep, sv, se, sc, sp, bl, hk, hi = build_unified_S(V, V_pen, core, lim, max_s=2048)
    search_unified_S(np.int64(1234), ec, ep, sv, se, sc, sp, bl, hk, hi, lim, 6, 1, 4)
    vk, vi, pv, _, _, _, pp, pk, pi = build_vp_tables(V, V_pen, lim)
    search_vp_numba(np.int64(1234), V, V_pen, vk, vi, pv, pp, pk, pi, lim, 6, 1, 4)


# ---------------------------------------------------------------------------
# Exact Live-Interval Register-Pressure Gate & Shared Rip-Up Utilities
# ---------------------------------------------------------------------------

def get_eligible_with_penalty(dag: SSADag, reg_cap: int = 44) -> list[tuple[int, int, int]]:
    """Return all ``(val, nid, penalty)`` nodes eligible to be read at step ``len(dag.nodes)``
    without pushing peak live register pressure above ``reg_cap``."""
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
        if suf_max[lu] < reg_cap:
            v = dag.nodes[u].val
            span = (N - 1) - lu
            pen = span + (suf_max[lu] * 6 if suf_max[lu] >= reg_cap - 8 else 0)
            prev = best_by_val.get(v)
            if prev is None or pen < prev[0]:
                best_by_val[v] = (pen, u)
    return [(v, u, pen) for v, (pen, u) in best_by_val.items()]


def pick_v_and_core(
    elig: Sequence[tuple[int, int, int]],
    *,
    max_v: int = 200,
    n_core: int = 42,
) -> tuple[np.ndarray, list[int], np.ndarray, np.ndarray]:
    """Select sorted eligible pool ``V`` and multi-scale low-penalty core indices."""
    if len(elig) <= max_v:
        items = sorted(elig, key=lambda x: x[0])
    else:
        s = sorted(elig, key=lambda x: x[0])
        keep_small = min(38, max_v // 4)
        items = s[:keep_small] + s[-(max_v - keep_small):]
        items.sort(key=lambda x: x[0])
    V = np.array([x[0] for x in items], dtype=np.int64)
    V_nids = [x[1] for x in items]
    V_pen = np.array([x[2] for x in items], dtype=np.int32)

    if len(items) <= n_core:
        core_idx = np.arange(len(items) - 1, -1, -1, dtype=np.int32)
    else:
        bkts: dict[int, list[tuple[int, int]]] = {}
        for idx, (v, _, pen) in enumerate(items):
            b = v.bit_length() // 3
            bkts.setdefault(b, []).append((pen, idx))
        for b in bkts:
            bkts[b].sort()
        chosen: list[int] = []
        bls = sorted(bkts.keys())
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
        # Order descending so S_2 populates large target scales first before any cap!
        core_idx = np.array(sorted(chosen, reverse=True), dtype=np.int32)
    return V, V_nids, V_pen, core_idx


def prune_dag_excluding(src_dag: SSADag, keep_vals: set[int]) -> SSADag:
    """Return a compacted SSA DAG containing only ancestors of ``keep_vals``."""
    keep: set[int] = set(range(src_dag.n_starts))
    stack: list[int] = []
    for tv in keep_vals:
        nid = src_dag.val_to_node.get(tv)
        if nid is not None and nid not in keep:
            keep.add(nid)
            stack.append(nid)
    while stack:
        c = stack.pop()
        nd = src_dag.nodes[c]
        if nd.op is not None:
            if nd.src1 not in keep:
                keep.add(nd.src1)
                stack.append(nd.src1)
            if nd.src2 not in keep:
                keep.add(nd.src2)
                stack.append(nd.src2)
    pruned = SSADag(src_dag.puzzle)
    remap: dict[int, int] = {i: i for i in range(src_dag.n_starts)}
    for nid in sorted(keep):
        if nid < src_dag.n_starts:
            continue
        nd = src_dag.nodes[nid]
        assert nd.op is not None
        remap[nid] = pruned.add_op(nd.op, remap[nd.src1], remap[nd.src2])
    return pruned


def reachable_op_count(src_dag: SSADag, keep_vals: set[int]) -> int:
    keep: set[int] = set(range(src_dag.n_starts))
    stack: list[int] = []
    for tv in keep_vals:
        nid = src_dag.val_to_node.get(tv)
        if nid is not None and nid not in keep:
            keep.add(nid)
            stack.append(nid)
    while stack:
        c = stack.pop()
        nd = src_dag.nodes[c]
        if nd.op is not None:
            if nd.src1 not in keep:
                keep.add(nd.src1)
                stack.append(nd.src1)
            if nd.src2 not in keep:
                keep.add(nd.src2)
                stack.append(nd.src2)
    return len(keep) - src_dag.n_starts


def ripup_internal_nodes(
    dag: SSADag,
    targets_set: set[int],
    resynth_fn: Callable[[SSADag, int, int], int | None],
    *,
    max_passes: int = 2,
    min_cone: int = 4,
    max_attempts: int = 8,
) -> SSADag:
    """Exact monotonic Internal Non-Target Node Rip-Up & Re-Synthesis pass."""
    for _ in range(max_passes):
        improved_any = False
        N = len(dag.nodes)
        children: dict[int, list[int]] = collections.defaultdict(list)
        for nid in range(dag.n_starts, N):
            nd = dag.nodes[nid]
            children[nd.src1].append(nid)
            if nd.src2 != nd.src1:
                children[nd.src2].append(nid)

        cand_internal: list[tuple[int, int, int, set[int], set[int]]] = []
        for u in range(dag.n_starts, N):
            v = dag.nodes[u].val
            if v in targets_set:
                continue
            if len(children[u]) < 2 and v.bit_length() < 15:
                continue
            desc: set[int] = {u}
            st = [u]
            while st:
                c = st.pop()
                for ch in children[c]:
                    if ch not in desc:
                        desc.add(ch)
                        st.append(ch)
            need_outside: set[int] = set(range(dag.n_starts))
            st = []
            for tv in targets_set:
                tnid = dag.val_to_node.get(tv)
                if tnid is not None and tnid != u and tnid not in need_outside:
                    need_outside.add(tnid)
                    st.append(tnid)
            while st:
                c = st.pop()
                nd = dag.nodes[c]
                if nd.op is not None:
                    for par in (nd.src1, nd.src2):
                        if par != u and par not in need_outside:
                            need_outside.add(par)
                            st.append(par)
            excl_cone = [nid for nid in range(dag.n_starts, N) if nid not in need_outside]
            if len(excl_cone) >= min_cone:
                cand_internal.append((len(excl_cone), u, v, desc, set(excl_cone)))

        cand_internal.sort(reverse=True)
        for excl_sz, u, u_val, desc_u, excl_set in cand_internal[:max_attempts]:
            cur_ops = dag.op_count()
            safe_keep = [
                nid for nid in range(dag.n_starts, N) if nid not in desc_u and nid not in excl_set
            ]
            dag_safe = SSADag(dag.puzzle)
            remap: dict[int, int] = {i: i for i in range(dag.n_starts)}
            valid_safe = True
            for nid in safe_keep:
                nd = dag.nodes[nid]
                if nd.src1 not in remap or nd.src2 not in remap:
                    valid_safe = False
                    break
                assert nd.op is not None
                remap[nid] = dag_safe.add_op(nd.op, remap[nd.src1], remap[nd.src2])
            if not valid_safe:
                continue
            new_u_nid = resynth_fn(dag_safe, u_val, excl_sz - 1)
            if new_u_nid is None:
                continue
            remap[u] = new_u_nid
            for nid in range(dag.n_starts, N):
                if nid in remap:
                    continue
                if nid in desc_u or nid in excl_set:
                    nd = dag.nodes[nid]
                    if nd.src1 in remap and nd.src2 in remap:
                        assert nd.op is not None
                        remap[nid] = dag_safe.add_op(nd.op, remap[nd.src1], remap[nd.src2])
            if all(tv in dag_safe.val_to_node for tv in targets_set):
                cand = dag_safe.prune_to_targets()
                if cand.op_count() < cur_ops:
                    dag = cand
                    improved_any = True
                    break
        if not improved_any:
            break
    return dag


def compile_best_ssa(puzzle: Puzzle, dag: SSADag) -> list[Instruction] | None:
    """Compile SSA DAG under both low-pressure reorder & original order, returning shorter."""
    best_prog: list[Instruction] | None = None
    for reorder in (True, False):
        prog = compile_ssa_dag(dag, reorder=reorder)
        if prog is not None:
            prog = eliminate_dead_code(puzzle, prog)
            if best_prog is None or len(prog) < len(best_prog):
                best_prog = prog
    return best_prog


# ---------------------------------------------------------------------------
# Production Unified-S Pressure-Gated Solver (Independent & Mixed Random Tails)
# ---------------------------------------------------------------------------

def solve_unified_s_3b(
    puzzle: Puzzle,
    *,
    init_base_size: int = 10,
    reg_cap: int = 44,
    max_v: int = 200,
    n_core: int = 42,
    max_s: int = 220_000,
    stage2_win_rad: int = 3,
    stage2_top_k: int = 6,
    do_ripup: bool = True,
    seed: int = 7,
    fac_cache: dict[int, tuple[int, ...]] | None = None,
) -> list[Instruction] | None:
    """Fast 2-stage Numba Unified-S Pressure-Gated SSA solver with Target Rip-Up."""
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
    eff_reg_cap = min(reg_cap, puzzle.registers - 4)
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

    def refresh_base(elig: Sequence[tuple[int, int, int]]) -> None:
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

    def emit_eid(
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
            return cur_dag.add_op(
                op_map[int(e_op[eid])], V_nids[int(e_a[eid])], V_nids[int(e_b[eid])]
            )
        n1 = emit_eid(cur_dag, int(e_a[eid]), V_nids, e_cost, e_op, e_a, e_b)
        oc = int(e_op[eid])
        if oc == 6:
            return cur_dag.add_op("*", n1, n1)
        nb = V_nids[int(e_b[eid])]
        if oc == 4:
            return cur_dag.add_op("-", nb, n1)
        return cur_dag.add_op(op_map[oc], n1, nb)

    def emit_plan(
        cur_dag: SSADag,
        pl: tuple[Any, ...],
        V_nids: Sequence[int],
        e_cost: np.ndarray,
        e_op: np.ndarray,
        e_a: np.ndarray,
        e_b: np.ndarray,
    ) -> int:
        mode = pl[0]
        if mode == "beam":
            return emit_synth_plan_to_ssa(cur_dag, pl[1])
        if mode == "s_exact":
            _, e1, e2, op12, e3, s3 = pl
            if e2 == -1:
                return emit_eid(cur_dag, e1, V_nids, e_cost, e_op, e_a, e_b)
            n1 = emit_eid(cur_dag, e1, V_nids, e_cost, e_op, e_a, e_b)
            n2 = emit_eid(cur_dag, e2, V_nids, e_cost, e_op, e_a, e_b)
            op_s = "+" if op12 == 0 else ("-" if op12 == 1 else "*")
            nw = cur_dag.add_op(op_s, n1, n2)
            if e3 == -1:
                return nw
            n3 = emit_eid(cur_dag, e3, V_nids, e_cost, e_op, e_a, e_b)
            return cur_dag.add_op("+" if s3 == 1 else "-", nw, n3)
        if mode == "s_rec":
            _, e1, e2, op12, se, sub_pl = pl
            n1 = emit_eid(cur_dag, e1, V_nids, e_cost, e_op, e_a, e_b)
            n2 = emit_eid(cur_dag, e2, V_nids, e_cost, e_op, e_a, e_b)
            op_s = "+" if op12 == 0 else ("-" if op12 == 1 else "*")
            nw = cur_dag.add_op(op_s, n1, n2)
            ne = emit_plan(cur_dag, sub_pl, V_nids, e_cost, e_op, e_a, e_b)
            return cur_dag.add_op("+" if se == 1 else "-", nw, ne)
        if mode == "mul_fac":
            na = emit_plan(cur_dag, pl[1], V_nids, e_cost, e_op, e_a, e_b)
            nb = emit_plan(cur_dag, pl[2], V_nids, e_cost, e_op, e_a, e_b)
            return cur_dag.add_op("*", na, nb)
        raise RuntimeError(f"Unknown unified_s plan mode: {mode!r}")

    def eval_stage2(
        T: int,
        cap: int,
        e_cost: np.ndarray,
        e_pen: np.ndarray,
        s_val: np.ndarray,
        s_eid: np.ndarray,
        s_cost: np.ndarray,
        s_pen: np.ndarray,
        bloom: np.ndarray,
        ht_k: np.ndarray,
        ht_eid: np.ndarray,
    ) -> tuple[int, int, tuple[Any, ...]] | None:
        r2 = search_unified_S(
            np.int64(T),
            e_cost,
            e_pen,
            s_val,
            s_eid,
            s_cost,
            s_pen,
            bloom,
            ht_k,
            ht_eid,
            np.int64(vlim),
            min(cap, 9),
            stage2_win_rad,
            16,
        )
        bc, bpen, be1, be2, bop, be3, bs3 = r2[:7]
        r_err, r_bops, r_e1, r_e2, r_op, r_se = r2[7:]
        best_c = cap + 1
        best_pen = 10**9
        best_p: tuple[Any, ...] | None = None
        if be1 != -1 and bc <= cap:
            best_c = int(bc)
            best_pen = int(bpen)
            best_p = ("s_exact", int(be1), int(be2), int(bop), int(be3), int(bs3))

        # Second-level solve on top-4 tightest residuals (win_rad=0 is 3x faster & hits exact!)
        if best_c > 5 and len(r_err) > 0:
            cands: list[tuple[float, int, int, int]] = []
            for idx in range(len(r_err)):
                err = int(r_err[idx])
                if err >= int(_INF_ERR) - 1:
                    continue
                bops = int(r_bops[idx])
                if bops + 2 >= best_c:
                    continue
                cands.append((err.bit_length() + bops * 5.6, err, bops, idx))
            cands.sort(key=lambda x: x[0])
            for _, err, bops, idx in cands[:4]:
                rem_c = best_c - bops - 1
                if rem_c <= 0:
                    continue
                ec, epen, ee1, ee2, eop, ee3, es3, _, _, _, _, _, _ = search_unified_S(
                    np.int64(err),
                    e_cost,
                    e_pen,
                    s_val,
                    s_eid,
                    s_cost,
                    s_pen,
                    bloom,
                    ht_k,
                    ht_eid,
                    np.int64(vlim),
                    min(rem_c - 1, 7),
                    0,
                    0,
                )
                if ee1 != -1 and bops + 1 + ec < best_c:
                    best_c = bops + 1 + int(ec)
                    best_pen = 2000 + int(epen)
                    best_p = (
                        "s_rec",
                        int(r_e1[idx]),
                        int(r_e2[idx]),
                        int(r_op[idx]),
                        int(r_se[idx]),
                        ("s_exact", int(ee1), int(ee2), int(eop), int(ee3), int(es3)),
                    )
                elif err.bit_length() <= 44 and bops + 2 < best_c:
                    bm = planner.plan_value(err, cap=best_c - bops - 2, allow_3op_leaf=False)
                    if bm is not None and bops + 1 + bm[0] < best_c:
                        best_c = bops + 1 + bm[0]
                        best_pen = 2500
                        best_p = (
                            "s_rec",
                            int(r_e1[idx]),
                            int(r_e2[idx]),
                            int(r_op[idx]),
                            int(r_se[idx]),
                            ("beam", bm[1]),
                        )

        # Balanced factor splits for <= 52b targets
        if best_c > 4 and 10_000 <= T and T.bit_length() <= 52:
            facs = factorize_int(T, fac_cache)
            if len(facs) >= 2:
                for a_val, b_val in _balanced_factor_splits(facs, T)[:2]:
                    ac, apen, ae1, ae2, aop, ae3, as3, _, _, _, _, _, _ = search_unified_S(
                        np.int64(a_val),
                        e_cost,
                        e_pen,
                        s_val,
                        s_eid,
                        s_cost,
                        s_pen,
                        bloom,
                        ht_k,
                        ht_eid,
                        np.int64(vlim),
                        min(best_c - 2, 5),
                        0,
                        0,
                    )
                    if ae1 == -1 or ac + 1 >= best_c:
                        continue
                    bc2, bpen2, be12, be22, bop2, be32, bs32, _, _, _, _, _, _ = search_unified_S(
                        np.int64(b_val),
                        e_cost,
                        e_pen,
                        s_val,
                        s_eid,
                        s_cost,
                        s_pen,
                        bloom,
                        ht_k,
                        ht_eid,
                        np.int64(vlim),
                        best_c - 2 - ac,
                        0,
                        0,
                    )
                    if be12 != -1 and ac + bc2 + 1 < best_c:
                        best_c = int(ac + bc2 + 1)
                        best_pen = int(apen + bpen2)
                        best_p = (
                            "mul_fac",
                            ("s_exact", int(ae1), int(ae2), int(aop), int(ae3), int(as3)),
                            ("s_exact", int(be12), int(be22), int(bop2), int(be32), int(bs32)),
                        )

        # Multibase beam fallback (needed on first 1-3 targets when |S| is still small!)
        if best_p is None or best_c > 8:
            bcap = min(cap, best_c - 1) if best_p is not None else cap
            if bcap >= 1:
                bm = planner.plan_value(T, cap=bcap, allow_3op_leaf=True)
                if bm is not None and bm[0] < best_c:
                    best_c = bm[0]
                    best_pen = 0
                    best_p = ("beam", bm[1])

        return (best_c, best_pen, best_p) if best_p is not None else None

    pending = [t for t in sorted(remaining) if t not in dag.val_to_node]
    while pending:
        elig = get_eligible_with_penalty(dag, reg_cap=eff_reg_cap)
        refresh_base(elig)
        V, V_nids, V_pen, core_idx = pick_v_and_core(elig, max_v=max_v, n_core=n_core)
        _, e_cost, e_op, e_a, e_b, e_pen, s_val, s_eid, s_cost, s_pen, bloom, ht_k, ht_eid = (
            build_unified_S(V, V_pen, core_idx, np.int64(vlim), max_s=max_s)
        )

        # Stage 1: ultra-fast win_rad=0 screening on ALL pending targets
        stage1: list[tuple[int, float, int, int]] = []
        best_s1 = 18
        for t in pending:
            r1 = search_unified_S(
                np.int64(t),
                e_cost,
                e_pen,
                s_val,
                s_eid,
                s_cost,
                s_pen,
                bloom,
                ht_k,
                ht_eid,
                np.int64(vlim),
                min(best_s1, 9),
                0,
                8,
            )
            bc, bpen, be1 = int(r1[0]), int(r1[1]), int(r1[2])
            if be1 != -1 and bc < best_s1:
                best_s1 = bc
            r_err = r1[7]
            r_bops = r1[8]
            min_sc = 999.0
            for k in range(len(r_err)):
                e_k = int(r_err[k])
                if e_k < int(_INF_ERR) - 1:
                    sc_k = e_k.bit_length() + int(r_bops[k]) * 5.6
                    if sc_k < min_sc:
                        min_sc = sc_k
            stage1.append((bc if be1 != -1 else 20, min_sc, bpen, t))

        stage1.sort(key=lambda x: (x[0], x[1], x[2]))

        # Stage 2: deep win_rad=stage2_win_rad + residual + factor + beam on top-K targets!
        best_ch: tuple[int, int, int, tuple[Any, ...]] | None = None
        for _, _, _, t in stage1[:stage2_top_k]:
            cur_cap = best_ch[0] if best_ch is not None else 18
            ev = eval_stage2(
                t, cur_cap, e_cost, e_pen, s_val, s_eid, s_cost, s_pen, bloom, ht_k, ht_eid
            )
            if ev is not None:
                c, pen, pl = ev
                if best_ch is None or (c, pen) < (best_ch[0], best_ch[1]):
                    best_ch = (c, pen, t, pl)

        if best_ch is None:
            t0 = pending[0]
            bm = planner.plan_value(t0, cap=36, allow_3op_leaf=True)
            if bm is None:
                return None
            best_ch = (bm[0], 0, t0, ("beam", bm[1]))

        _, _, t_star, pl_star = best_ch
        nid = emit_plan(dag, pl_star, V_nids, e_cost, e_op, e_a, e_b)
        if dag.nodes[nid].val != t_star:
            return None
        pending = [t for t in pending if t not in dag.val_to_node]

    dag = dag.prune_to_targets()

    # Exact Monotonic Target Rip-Up!
    if do_ripup:
        all_t = set(remaining)
        for _ in range(2):
            improved = False
            cur_ops = dag.op_count()
            t_excl: list[tuple[int, int]] = []
            for tv in all_t:
                excl = cur_ops - reachable_op_count(dag, all_t - {tv})
                if excl >= 5:
                    t_excl.append((excl, tv))
            t_excl.sort(reverse=True)
            for _, tv in t_excl[:8]:
                cur_ops = dag.op_count()
                dag_wo = prune_dag_excluding(dag, all_t - {tv})
                budget = cur_ops - dag_wo.op_count()
                if budget <= 4 or tv in dag_wo.val_to_node:
                    continue
                elig = get_eligible_with_penalty(dag_wo, reg_cap=eff_reg_cap)
                refresh_base(elig)
                V, V_nids, V_pen, core_idx = pick_v_and_core(elig, max_v=max_v, n_core=n_core)
                _, e_cost, e_op, e_a, e_b, e_pen, s_val, s_eid, s_cost, s_pen, bloom, ht_k, ht_eid = (
                    build_unified_S(V, V_pen, core_idx, np.int64(vlim), max_s=max_s)
                )
                ev = eval_stage2(
                    tv, budget - 1, e_cost, e_pen, s_val, s_eid, s_cost, s_pen, bloom, ht_k, ht_eid
                )
                if ev is not None and ev[0] < budget:
                    emit_plan(dag_wo, ev[2], V_nids, e_cost, e_op, e_a, e_b)
                    cand = dag_wo.prune_to_targets()
                    if cand.op_count() < cur_ops and all(x in cand.val_to_node for x in all_t):
                        dag = cand
                        improved = True
            if not improved:
                break

    return compile_best_ssa(puzzle, dag)


def solve_puzzle_numba_gated_3b(
    puzzle: Puzzle,
    *,
    fast_mode: bool = False,
) -> tuple[list[Instruction] | None, str]:
    """Portfolio of Numba Unified-S Pressure-Gated configs for independent & mixed puzzles."""
    if not puzzle.remaining_targets:
        return [], "numba_gated_3b:empty"
    if puzzle.value_limit <= 64 or puzzle.registers < 12 or puzzle.value_limit > _INT64_SAFE_LIMIT:
        return None, ""

    fac_cache: dict[int, tuple[int, ...]] = {}
    max_bits = max(t.bit_length() for t in puzzle.remaining_targets)
    if fast_mode:
        configs = [
            ("us_b10_r44_s7", dict(init_base_size=10, reg_cap=44, max_v=190, n_core=40, max_s=180_000, stage2_win_rad=2, stage2_top_k=4, seed=7)),
        ]
    elif max_bits >= 54:
        configs = [
            ("us_b12_r44_s7", dict(init_base_size=12, reg_cap=44, max_v=200, n_core=42, max_s=240_000, stage2_win_rad=3, stage2_top_k=5, seed=7)),
            ("us_b8_r45_s19", dict(init_base_size=8, reg_cap=45, max_v=210, n_core=42, max_s=240_000, stage2_win_rad=3, stage2_top_k=5, seed=19)),
        ]
    else:
        configs = [
            ("us_b8_r44_s7", dict(init_base_size=8, reg_cap=44, max_v=200, n_core=42, max_s=200_000, stage2_win_rad=2, stage2_top_k=5, seed=7)),
            ("us_b12_r45_s19", dict(init_base_size=12, reg_cap=45, max_v=200, n_core=42, max_s=220_000, stage2_win_rad=2, stage2_top_k=5, seed=19)),
        ]

    best_prog: list[Instruction] | None = None
    best_name = ""
    for tag, kwargs in configs:
        prog = solve_unified_s_3b(puzzle, fac_cache=fac_cache, **kwargs)
        if prog is not None and verify_program(puzzle, prog).valid:
            if best_prog is None or len(prog) < len(best_prog):
                best_prog = prog
                best_name = f"numba_gated_3b:{tag}"
    return best_prog, best_name
