from __future__ import annotations

import argparse
from collections import Counter
import math
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

try:
    import torch

    _HAS_TORCH = True
except Exception:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    _HAS_TORCH = False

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
from .dag_2b import build_ssa_dictionary, emit_synth_plan_to_ssa, factorize_int
from .gpu_s3_lns_5b import cuda_available, gpu_s3_polish_program, prog_to_dag
from .multibase_2a import MultiBaseBeamPlanner
from .numba_gated_3b import (
    _INT64_SAFE_LIMIT,
    build_unified_S,
    compile_best_ssa,
    prune_dag_excluding,
    reachable_op_count,
)
from .ssa_dag import SSADag


# ---------------------------------------------------------------------------
# SplitMix64 Direct-Mapped int32 Hash-Fingerprint Primitives (Zero Sort)
# ---------------------------------------------------------------------------

def _splitmix64_cuda(x: Any) -> Any:
    z = x + (-7046029254386353131)
    z = (z ^ (z.bitwise_right_shift(30) & 0x3FFFFFFFF)) * (-4658895280553007687)
    z = (z ^ (z.bitwise_right_shift(27) & 0x1FFFFFFFFF)) * (-7723592293110705685)
    z = z ^ (z.bitwise_right_shift(31) & 0x1FFFFFFFF)
    return z


def hash_slot_fp32(x: Any, mask: int) -> tuple[Any, Any]:
    h = _splitmix64_cuda(x)
    slot = h & mask
    fp = (h.bitwise_right_shift(30)).to(torch.int32)
    fp.masked_fill_(fp == 0, 1)
    return slot, fp


def _lookup_sorted_mask(arr: Any, q: Any) -> Any:
    n = int(arr.numel())
    if q.numel() == 0 or n == 0:
        return torch.zeros(q.numel(), dtype=torch.bool, device=arr.device)
    idx = torch.searchsorted(arr, q)
    ok = idx < n
    return ok & (arr[idx.clamp(max=n - 1)] == q)


# ---------------------------------------------------------------------------
# Exact Joint-Leaf Register Pressure & Lane-Aware Eligibility
# ---------------------------------------------------------------------------

def dag_liveness(dag: SSADag) -> tuple[list[int], list[int], list[int]]:
    """Return (last_use, live_pressure_at_step, suffix_max_pressure)."""
    n = len(dag.nodes)
    lu = list(range(n))
    for idx, nd in enumerate(dag.nodes):
        if nd.op is not None:
            if idx > lu[nd.src1]:
                lu[nd.src1] = idx
            if idx > lu[nd.src2]:
                lu[nd.src2] = idx
    diff = [0] * (n + 2)
    for u in range(n):
        if lu[u] > u:
            diff[u] += 1
            diff[lu[u]] -= 1
    pres = [0] * n
    cur = 0
    for t in range(n):
        cur += diff[t]
        pres[t] = cur
    suf = [0] * (n + 1)
    mx = 0
    for t in range(n - 1, -1, -1):
        if pres[t] > mx:
            mx = pres[t]
        suf[t] = mx
    return lu, pres, suf


def exact_new_peak(
    lu: Sequence[int],
    pres: Sequence[int],
    leaf_nids: Sequence[int],
    n_nodes: int,
    temp_regs: int = 1,
) -> tuple[int, int]:
    """Compute exact new live-register peak if a sub-DAG appended at n_nodes reads `leaf_nids`."""
    uniq = {u for u in leaf_nids if 0 <= u < n_nodes}
    if not uniq:
        base_pk = max(pres) if pres else 0
        return max(base_pk, temp_regs), 0
    ext_lus = sorted(lu[u] for u in uniq)
    n_ext = len(ext_lus)
    n_dead = sum(1 for x in ext_lus if x < n_nodes - 1)
    pk = max(pres[: ext_lus[0]]) if ext_lus[0] > 0 else 0
    j = 0
    for t in range(ext_lus[0], n_nodes):
        while j < n_ext and ext_lus[j] <= t:
            j += 1
        cur = pres[t] + j
        if cur > pk:
            pk = cur
    end_live = (pres[-1] if pres else 0) + n_ext + temp_regs
    return max(pk, end_live), n_dead


def get_eligible_lane_aware(
    dag: SSADag,
    *,
    reg_cap: int = 47,
    max_v: int = 260,
) -> tuple[list[tuple[int, int, int, int]], list[int], list[int]]:
    """Return eligible (val, nid, penalty, suffix_max) sorted by val, plus (lu, pres)."""
    n = len(dag.nodes)
    lu, pres, suf = dag_liveness(dag)
    best: dict[int, tuple[int, int, int]] = {}
    for u in range(n):
        lu_u = lu[u]
        sm = suf[lu_u]
        if sm < reg_cap:
            v = dag.nodes[u].val
            span = (n - 1) - lu_u
            pen = 0 if lu_u >= n - 2 else (span + 30 * max(0, sm - (reg_cap - 5)))
            prev = best.get(v)
            if prev is None or pen < prev[1]:
                best[v] = (u, pen, sm)
    items = [(v, u, pen, sm) for v, (u, pen, sm) in best.items()]
    if len(items) > max_v:
        by_bit: dict[int, list[tuple[int, int, int, int]]] = {}
        for it in items:
            by_bit.setdefault(it[0].bit_length(), []).append(it)
        for lst in by_bit.values():
            lst.sort(key=lambda x: (x[2], x[0]))
        kept: list[tuple[int, int, int, int]] = []
        rnd = 0
        while len(kept) < max_v:
            added = False
            for b in sorted(by_bit):
                lst = by_bit[b]
                if rnd < len(lst):
                    kept.append(lst[rnd])
                    added = True
                    if len(kept) >= max_v:
                        break
            if not added:
                break
            rnd += 1
        items = kept
    items.sort(key=lambda x: x[0])
    return items, lu, pres


def _collect_eid_leaves(
    eid: int,
    V_nids: Sequence[int],
    e_cost: np.ndarray,
    e_op: np.ndarray,
    e_a: np.ndarray,
    e_b: np.ndarray,
    out: set[int],
) -> None:
    c = int(e_cost[eid])
    if c == 0:
        out.add(int(V_nids[int(e_a[eid])]))
    elif c == 1:
        out.add(int(V_nids[int(e_a[eid])]))
        out.add(int(V_nids[int(e_b[eid])]))
    else:
        _collect_eid_leaves(int(e_a[eid]), V_nids, e_cost, e_op, e_a, e_b, out)
        if int(e_op[eid]) != 6:
            out.add(int(V_nids[int(e_b[eid])]))


def collect_4a_choice_leaves(
    mode: str,
    pay: Any,
    V_nids: Sequence[int],
    e_cost: np.ndarray,
    e_op: np.ndarray,
    e_a: np.ndarray,
    e_b: np.ndarray,
) -> set[int]:
    """Collect exact existing DAG leaf nids referenced by a 4A beam or unified-S payload."""
    leaves: set[int] = set()
    if mode == "4a_bm":
        _, _, leaf_eid, term_op, term_arg, end_nid, r_par, r_kind, r_a, r_b, r_c, _, _ = pay
        _collect_eid_leaves(int(leaf_eid), V_nids, e_cost, e_op, e_a, e_b, leaves)
        top = int(term_op)
        targ = int(term_arg)
        if top in (1, 2, 3, 4, 5) and targ >= 0:
            leaves.add(int(V_nids[targ]))
        elif top in (11, 12, 13) and targ >= 0:
            _collect_eid_leaves(targ, V_nids, e_cost, e_op, e_a, e_b, leaves)
        nid = int(end_nid)
        while nid >= 0:
            k = int(r_kind[nid])
            a, b, c = int(r_a[nid]), int(r_b[nid]), int(r_c[nid])
            if k == 0:
                break
            if k in (1, 2, 3, 4):
                leaves.add(int(V_nids[a]))
            elif k in (6, 7):
                leaves.add(int(V_nids[a]))
                leaves.add(int(V_nids[b]))
            elif k in (8, 9, 10, 17):
                _collect_eid_leaves(a, V_nids, e_cost, e_op, e_a, e_b, leaves)
            elif k in (11, 12, 13, 14):
                leaves.add(int(V_nids[a]))
                leaves.add(int(V_nids[b]))
                leaves.add(int(V_nids[c]))
            elif k in (15, 16):
                _collect_eid_leaves(a, V_nids, e_cost, e_op, e_a, e_b, leaves)
                _collect_eid_leaves(b, V_nids, e_cost, e_op, e_a, e_b, leaves)
            nid = int(r_par[nid])
    elif mode == "4a_us":
        _, _, e1, e2, _op12, e3, _s3 = pay
        _collect_eid_leaves(int(e1), V_nids, e_cost, e_op, e_a, e_b, leaves)
        if int(e2) != -1:
            _collect_eid_leaves(int(e2), V_nids, e_cost, e_op, e_a, e_b, leaves)
        if int(e3) != -1:
            _collect_eid_leaves(int(e3), V_nids, e_cost, e_op, e_a, e_b, leaves)
    return leaves


# ---------------------------------------------------------------------------
# Phase 6A Exhaustive GPU MITM Oracle (Dual-Band 2^30 Hash S3 + B1..B4_div)
# ---------------------------------------------------------------------------

class ExhaustiveGpuMitmOracle6A:
    """RTX 4060 Direct-Mapped SplitMix64 Dual-Band S3 + Exhaustive Backward Frontier MITM.

    Supports:
      - Direct S2/S3, B1 ∩ (S2, S3), B2 ∩ (S2, S3) [100% exhaustive]
      - B3_div = B2 / V ∩ (S2, S3) [all Two-Sum / Two-Diff / V-Prod mod V exhaustively]
      - B3_add = B2 ± V ∩ (S2, S3) [streamed exhaustive on 40b/50b -> 5-6 ops]
      - B4_div_add / B4_div_div = smallest(B3_div) op V ∩ (S2, S3) [low-leaf 6-7 ops on 60b]
      - B1 ± nearest-S2 ∩ (S2, S3) [6-7 ops] and B2 ± nearest-S2 ∩ S2 [7 ops, S3-free]
      - Zero-FP exact recursive reconstruction with strict exact_new_peak <= reg_cap guard.
    """

    def __init__(
        self,
        elig: Sequence[tuple[int, int, int, int]],
        vlim: int,
        target_bits: int,
        *,
        max_s2: int = 20_000_000,
        log_m_s3: int = 30,
        include_s1_s1_hi: bool = True,
    ) -> None:
        if not cuda_available():
            raise RuntimeError("CUDA is required for ExhaustiveGpuMitmOracle6A")
        t0 = time.perf_counter()
        self.device = torch.device("cuda")
        self.vlim = int(vlim)
        self.vlim_f = float(vlim)
        self.target_bits = int(target_bits)

        self.V_vals = [x[0] for x in elig]
        self.V_nids = [x[1] for x in elig]
        self.V_pens = [x[2] for x in elig]
        self.v_val_to_idx = {v: i for i, v in enumerate(self.V_vals)}
        self.V = torch.tensor(self.V_vals, dtype=torch.int64, device=self.device)
        n = len(self.V_vals)
        v_row = self.V.unsqueeze(0)

        # --- S1 = V U (V op V) ---
        if n > 0:
            ii, jj = torch.triu_indices(n, n, offset=0, device=self.device)
            a, b = self.V[ii], self.V[jj]
            p1 = [self.V, (a + b)[a <= (vlim - b)], (b - a).abs()[(b - a).abs() >= 1]]
            okm = (a.to(torch.float64) * b.to(torch.float64)) <= self.vlim_f
            if bool(okm.any().item()):
                pr = a[okm] * b[okm]
                p1.append(pr[(pr >= 1) & (pr <= vlim)])
            okd = (a > 1) & (b > a) & ((b % a) == 0)
            if bool(okd.any().item()):
                p1.append(b[okd] // a[okd])
            self.S1 = torch.unique(torch.cat(p1))
            del p1, ii, jj, a, b
        else:
            self.S1 = torch.empty(0, dtype=torch.int64, device=self.device)

        # --- S2 = S1 U (S1 op V), two-stage deduplicated BEFORE allocating 4.3GB tS3 ---
        ch1 = max(1, 2_000_000 // max(1, n))
        s2_c = [self.S1]
        cnt = int(self.S1.numel())
        for st in range(0, int(self.S1.numel()), ch1):
            x = self.S1[st : st + ch1].unsqueeze(1)
            parts = [(x + v_row)[x <= (vlim - v_row)], (x - v_row).abs()[(x - v_row).abs() >= 1]]
            okm = (x.to(torch.float64) * v_row.to(torch.float64)) <= self.vlim_f
            if bool(okm.any().item()):
                pr = x.expand_as(okm)[okm] * v_row.expand_as(okm)[okm]
                parts.append(pr[(pr >= 1) & (pr <= vlim)])
            c = torch.cat(parts)
            s2_c.append(c)
            cnt += int(c.numel())
            if cnt >= 24_000_000:
                m = torch.unique(torch.cat(s2_c))
                s2_c = [m]
                cnt = int(m.numel())
        S2 = torch.unique(torch.cat(s2_c)) if s2_c else torch.empty(0, dtype=torch.int64, device=self.device)
        del s2_c
        if int(S2.numel()) > max_s2:
            ix = (
                torch.linspace(0, int(S2.numel()) - 1, max_s2, dtype=torch.float64, device=self.device)
                .long()
                .clamp(max=int(S2.numel()) - 1)
            )
            S2 = S2[ix]
        self.S2 = S2
        torch.cuda.empty_cache()

        # --- Hash tables: tS0 (2^14), tS1 (2^20), tS2 (2^27), tS3 (2^log_m_s3) ---
        self.m0 = (1 << 14) - 1
        self.tS0 = torch.zeros(1 << 14, dtype=torch.int32, device=self.device)
        if n > 0:
            sl0, fp0 = hash_slot_fp32(self.V, self.m0)
            self.tS0[sl0] = fp0
        self._fac_cache: dict[int, tuple[int, ...]] = {}
        self._active_allowed: dict[int, int] | None = None
        self.V_order_pen = sorted(range(n), key=lambda i: (self.V_pens[i], self.V_vals[i]))

        self.m1 = (1 << 20) - 1
        self.tS1 = torch.zeros(1 << 20, dtype=torch.int32, device=self.device)
        if int(self.S1.numel()) > 0:
            sl, fp = hash_slot_fp32(self.S1, self.m1)
            self.tS1[sl] = fp

        self.m2 = (1 << 27) - 1
        self.tS2 = torch.zeros(1 << 27, dtype=torch.int32, device=self.device)
        for st in range(0, int(self.S2.numel()), 4_000_000):
            sl, fp = hash_slot_fp32(self.S2[st : st + 4_000_000], self.m2)
            self.tS2[sl] = fp

        self.m3 = (1 << log_m_s3) - 1
        self.tS3 = torch.zeros(1 << log_m_s3, dtype=torch.int32, device=self.device)
        for st in range(0, int(self.S2.numel()), 4_000_000):
            sl, fp = hash_slot_fp32(self.S2[st : st + 4_000_000], self.m3)
            self.tS3[sl] = fp

        # Band-tuned Dual-Band S3 insertion!
        scale_b = 1.0 if log_m_s3 >= 30 else 0.5
        ch2 = max(1, 1_800_000 // max(1, n))
        if target_bits <= 44:
            hi_budget = int(850_000_000 * scale_b)
            lo_budget = 0
            hi_thresh = 1
            lo_cap = vlim
        elif target_bits <= 53:
            hi_budget = int(700_000_000 * scale_b)
            lo_budget = int(220_000_000 * scale_b)
            hi_thresh = 1 << (target_bits - 7)
            lo_cap = min(vlim, 1 << 36)
        else:
            hi_budget = int(150_000_000 * scale_b)
            lo_budget = int(750_000_000 * scale_b)
            hi_thresh = 1 << (target_bits - 7)
            lo_cap = min(vlim, 1 << 39)

        if hi_budget > 0 and n > 0 and int(self.S2.numel()) > 0:
            v_max = int(self.V[-1].item())
            i_hi = int(torch.searchsorted(self.S2, max(1, hi_thresh // max(1, v_max))).item())
            s2_hi = self.S2[i_hi:]
            max_src = max(20_000, hi_budget // max(1, 2 * n))
            if int(s2_hi.numel()) > max_src:
                ix = (
                    torch.linspace(0, int(s2_hi.numel()) - 1, max_src, dtype=torch.float64, device=self.device)
                    .long()
                    .clamp(max=int(s2_hi.numel()) - 1)
                )
                s2_hi = s2_hi[ix]
            for st in range(0, int(s2_hi.numel()), ch2):
                x = s2_hi[st : st + ch2].unsqueeze(1)
                parts = []
                s = x + v_row
                ms = (x <= (vlim - v_row)) & (s >= hi_thresh)
                if bool(ms.any().item()):
                    parts.append(s[ms])
                d = (x - v_row).abs()
                md = d >= hi_thresh
                if bool(md.any().item()):
                    parts.append(d[md])
                okm = (x.to(torch.float64) * v_row.to(torch.float64)) <= self.vlim_f
                if bool(okm.any().item()):
                    pr = x.expand_as(okm)[okm] * v_row.expand_as(okm)[okm]
                    mp = (pr >= hi_thresh) & (pr <= vlim)
                    if bool(mp.any().item()):
                        parts.append(pr[mp])
                if parts:
                    sl, fp = hash_slot_fp32(torch.cat(parts), self.m3)
                    self.tS3[sl] = fp

        if lo_budget > 0 and n > 0 and int(self.S2.numel()) > 0:
            s2_lo = self.S2[self.S2 <= lo_cap]
            max_src = max(20_000, int(lo_budget * 0.72) // max(1, 2 * n))
            if int(s2_lo.numel()) > max_src:
                ix = (
                    torch.linspace(0, int(s2_lo.numel()) - 1, max_src, dtype=torch.float64, device=self.device)
                    .long()
                    .clamp(max=int(s2_lo.numel()) - 1)
                )
                s2_lo = s2_lo[ix]
            lo_f = float(lo_cap)
            for st in range(0, int(s2_lo.numel()), ch2):
                x = s2_lo[st : st + ch2].unsqueeze(1)
                parts = []
                ms = (v_row < lo_cap) & (x <= (lo_cap - v_row))
                if bool(ms.any().item()):
                    parts.append(x.expand_as(ms)[ms] + v_row.expand_as(ms)[ms])
                d = (x - v_row).abs()
                md = (d >= 1) & (d <= lo_cap)
                if bool(md.any().item()):
                    parts.append(d[md])
                okm = (x.to(torch.float64) * v_row.to(torch.float64)) <= lo_f
                if bool(okm.any().item()):
                    pr = x.expand_as(okm)[okm] * v_row.expand_as(okm)[okm]
                    mp = (pr >= 1) & (pr <= lo_cap)
                    if bool(mp.any().item()):
                        parts.append(pr[mp])
                if parts:
                    sl, fp = hash_slot_fp32(torch.cat(parts), self.m3)
                    self.tS3[sl] = fp
            # Also insert S1 - S1 adjacent diffs & S1_lo * S1_lo into Low-Band S3!
            n1 = int(self.S1.numel())
            if n1 >= 2:
                k_max = min(1500, n1 - 1)
                step = max(1, (n1 * k_max) // max(1, int(140_000_000 * scale_b)))
                for k_st in range(1, k_max + 1, 64 * step):
                    parts = []
                    for k in range(k_st, min(k_max + 1, k_st + 64 * step), step):
                        df = self.S1[k:] - self.S1[:-k]
                        md = (df >= 1) & (df <= lo_cap)
                        if bool(md.any().item()):
                            parts.append(df[md])
                    if parts:
                        sl, fp = hash_slot_fp32(torch.cat(parts), self.m3)
                        self.tS3[sl] = fp
            s1_lo = self.S1[self.S1 <= math.isqrt(lo_cap) * 4]
            if int(s1_lo.numel()) > 10_000:
                ix = (
                    torch.linspace(0, int(s1_lo.numel()) - 1, 10_000, dtype=torch.float64, device=self.device)
                    .long()
                    .clamp(max=int(s1_lo.numel()) - 1)
                )
                s1_lo = s1_lo[ix]
            if int(s1_lo.numel()) > 0:
                ch1s = max(1, 2_000_000 // int(s1_lo.numel()))
                r1 = s1_lo.unsqueeze(0)
                for st in range(0, int(s1_lo.numel()), ch1s):
                    x1 = s1_lo[st : st + ch1s].unsqueeze(1)
                    okm = (x1.to(torch.float64) * r1.to(torch.float64)) <= lo_f
                    if bool(okm.any().item()):
                        pr = x1.expand_as(okm)[okm] * r1.expand_as(okm)[okm]
                        mp = (pr >= 1) & (pr <= lo_cap)
                        if bool(mp.any().item()):
                            sl, fp = hash_slot_fp32(pr[mp], self.m3)
                            self.tS3[sl] = fp

        # Phase 8C: Enrich tS3 with full-range S1*S1 (<= vlim) and high-band S1+-S1!
        n1_all = int(self.S1.numel())
        if include_s1_s1_hi and n1_all >= 4:
            # Cap counts proportionally when log_m_s3 is small (e.g. unit tests)
            s1_lo_cap = 8_000 if log_m_s3 >= 29 else (2_000 if log_m_s3 >= 25 else 512)
            s1_hi_cap = 3_072 if log_m_s3 >= 29 else (1_024 if log_m_s3 >= 25 else 256)
            s1_lo_p = self.S1[: min(n1_all, s1_lo_cap)]
            ch_p = max(1, 2_000_000 // max(1, n1_all))
            s1_row = self.S1.unsqueeze(0)
            for st in range(0, int(s1_lo_p.numel()), ch_p):
                xa = s1_lo_p[st : st + ch_p].unsqueeze(1)
                okm = (xa.to(torch.float64) * s1_row.to(torch.float64)) <= self.vlim_f
                if bool(okm.any().item()):
                    pr = xa.expand_as(okm)[okm] * s1_row.expand_as(okm)[okm]
                    mp = (pr >= 1) & (pr <= vlim)
                    if bool(mp.any().item()):
                        sl, fp = hash_slot_fp32(pr[mp], self.m3)
                        self.tS3[sl] = fp
            s1_hi_p = self.S1[max(0, n1_all - s1_hi_cap) :]
            n_hi = int(s1_hi_p.numel())
            if n_hi >= 2:
                ch_h = max(1, 2_000_000 // n_hi)
                h_row = s1_hi_p.unsqueeze(0)
                for st in range(0, n_hi, ch_h):
                    xa = s1_hi_p[st : st + ch_h].unsqueeze(1)
                    parts_h = []
                    ms = xa <= (vlim - h_row)
                    if bool(ms.any().item()):
                        sm = xa.expand_as(ms)[ms] + h_row.expand_as(ms)[ms]
                        sm = sm[sm >= hi_thresh]
                        if int(sm.numel()) > 0:
                            parts_h.append(sm)
                    df = (xa - h_row).abs()
                    md = df >= hi_thresh
                    if bool(md.any().item()):
                        parts_h.append(df[md])
                    if parts_h:
                        sl, fp = hash_slot_fp32(torch.cat(parts_h), self.m3)
                        self.tS3[sl] = fp

        self.build_time = time.perf_counter() - t0

    def free(self) -> None:
        for attr in ("V", "S1", "S2", "tS0", "tS1", "tS2", "tS3"):
            if hasattr(self, attr):
                delattr(self, attr)
        if _HAS_TORCH and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _reconstruct_level(self, x: int, level: int) -> Any | None:
        if level == 0:
            vi = self.v_val_to_idx.get(x)
            if vi is not None and (self._active_allowed is None or x in self._active_allowed):
                return ("v", vi)
            return None
        if level == 1:
            return self.reconstruct_s1(x)
        if level == 2:
            return self.reconstruct_s2(x)
        return self.reconstruct_s3(x)

    @staticmethod
    def _balanced_divs(facs: tuple[int, ...], lo: int, hi: int, max_out: int = 48) -> list[int]:
        cnt = Counter(facs)
        divs = [1]
        for p, e in cnt.items():
            nxt = []
            pe = 1
            for _ in range(e + 1):
                for d in divs:
                    v = d * pe
                    if v <= hi:
                        nxt.append(v)
                pe *= p
            divs = nxt
            if len(divs) > 4096:
                divs.sort()
                divs = divs[-4096:]
        res = [d for d in divs if lo <= d <= hi]
        if len(res) > max_out:
            res.sort(reverse=True)
            res = res[:max_out]
        return res

    def _probe(self, q: Any, tbl: Any, mask: int) -> Any:
        if q.numel() == 0:
            return torch.zeros(0, dtype=torch.bool, device=self.device)
        sl, fp = hash_slot_fp32(q, mask)
        return tbl[sl] == fp

    # ---- Exact Forward Reconstruction ----

    def _inv_pair(self, x: int, A: Any, B: Any, allow_div: bool) -> list[tuple[str, int, int]]:
        vlim = self.vlim
        hits: list[tuple[str, int, int]] = []
        q = x - A
        m = q >= 1
        if bool(m.any().item()):
            qm = q[m]
            hm = _lookup_sorted_mask(B, qm)
            if bool(hm.any().item()):
                for av, bv in zip(A[m][hm][:4].tolist(), qm[hm][:4].tolist()):
                    hits.append(("+", int(bv), int(av)))
        m = A <= (vlim - x)
        if bool(m.any().item()):
            am = A[m]
            qm = x + am
            hm = _lookup_sorted_mask(B, qm)
            if bool(hm.any().item()):
                for av, bv in zip(am[hm][:4].tolist(), qm[hm][:4].tolist()):
                    hits.append(("-", int(bv), int(av)))
        q = A - x
        m = q >= 1
        if bool(m.any().item()):
            qm = q[m]
            hm = _lookup_sorted_mask(B, qm)
            if bool(hm.any().item()):
                for av, bv in zip(A[m][hm][:4].tolist(), qm[hm][:4].tolist()):
                    hits.append(("-", int(av), int(bv)))
        m = (A > 1) & ((x % A) == 0)
        if bool(m.any().item()):
            am = A[m]
            qm = x // am
            hm = _lookup_sorted_mask(B, qm)
            if bool(hm.any().item()):
                for av, bv in zip(am[hm][:4].tolist(), qm[hm][:4].tolist()):
                    hits.append(("*", int(bv), int(av)))
        if allow_div:
            okm = (A.to(torch.float64) * float(x)) <= self.vlim_f
            if bool(okm.any().item()):
                am = A[okm]
                qm = am * x
                m2 = (qm >= 1) & (qm <= vlim)
                if bool(m2.any().item()):
                    qm2 = qm[m2]
                    hm = _lookup_sorted_mask(B, qm2)
                    if bool(hm.any().item()):
                        for av, bv in zip(am[m2][hm][:3].tolist(), qm2[hm][:3].tolist()):
                            hits.append(("/", int(bv), int(av)))
        return hits

    def reconstruct_s1(self, x: int) -> Any | None:
        av = self._active_allowed
        vi = self.v_val_to_idx.get(x)
        if vi is not None and (av is None or x in av):
            return ("v", vi)
        best = None
        best_p = 10**18
        vmap = self.v_val_to_idx
        for i, a in enumerate(self.V_vals):
            if av is not None and a not in av:
                continue
            pa = self.V_pens[i]
            if pa >= best_p:
                continue
            j = vmap.get(x - a)
            if j is not None and (av is None or self.V_vals[j] in av) and pa + self.V_pens[j] < best_p:
                best_p = pa + self.V_pens[j]
                best = ("op", "+", ("v", i), ("v", j))
                if best_p == 0:
                    return best
            if a > x:
                j = vmap.get(a - x)
                if j is not None and (av is None or self.V_vals[j] in av) and pa + self.V_pens[j] < best_p:
                    best_p = pa + self.V_pens[j]
                    best = ("op", "-", ("v", i), ("v", j))
            if a > 1 and x % a == 0:
                j = vmap.get(x // a)
                if j is not None and (av is None or self.V_vals[j] in av) and pa + self.V_pens[j] < best_p:
                    best_p = pa + self.V_pens[j]
                    best = ("op", "*", ("v", i), ("v", j))
            if x * a <= self.vlim:
                j = vmap.get(x * a)
                if j is not None and (av is None or self.V_vals[j] in av) and pa + self.V_pens[j] < best_p:
                    best_p = pa + self.V_pens[j]
                    best = ("op", "/", ("v", j), ("v", i))
        return best

    def reconstruct_s2(self, x: int) -> Any | None:
        r1 = self.reconstruct_s1(x)
        if r1 is not None:
            return r1
        hits = self._inv_pair(x, self.V, self.S1, allow_div=False)
        hits.sort(
            key=lambda h: min(
                self.V_pens[self.v_val_to_idx[h[1]]] if h[1] in self.v_val_to_idx else 10**9,
                self.V_pens[self.v_val_to_idx[h[2]]] if h[2] in self.v_val_to_idx else 10**9,
            )
        )
        lim = 8 if self._active_allowed is not None else 4
        for op, lv, rv in hits[:lim]:
            lt = self.reconstruct_s1(lv)
            rt = self.reconstruct_s1(rv)
            if lt is not None and rt is not None:
                return ("op", op, lt, rt)
        return None

    def reconstruct_s3(self, x: int) -> Any | None:
        r2 = self.reconstruct_s2(x)
        if r2 is not None:
            return r2
        hits = self._inv_pair(x, self.V, self.S2, allow_div=False)
        hits.sort(
            key=lambda h: min(
                self.V_pens[self.v_val_to_idx[h[1]]] if h[1] in self.v_val_to_idx else 10**9,
                self.V_pens[self.v_val_to_idx[h[2]]] if h[2] in self.v_val_to_idx else 10**9,
            )
        )
        lim = 8 if self._active_allowed is not None else 4
        for op, lv, rv in hits[:lim]:
            lt = self.reconstruct_s2(lv)
            rt = self.reconstruct_s2(rv)
            if lt is not None and rt is not None:
                return ("op", op, lt, rt)
        lim_s1 = 6 if self._active_allowed is not None else 3
        for op, lv, rv in self._inv_pair(x, self.S1, self.S1, allow_div=False)[:lim_s1]:
            lt = self.reconstruct_s1(lv)
            rt = self.reconstruct_s1(rv)
            if lt is not None and rt is not None:
                return ("op", op, lt, rt)
        return None

    # ---- Exact Backward Step Inversion (b_k -> ... -> T) ----

    def _wrap_b1_to_T(self, b1_val: int, b1_tree: Any, T: int) -> Any | None:
        if b1_val == T:
            return b1_tree
        av = self._active_allowed
        vmap = self.v_val_to_idx
        best = None
        best_p = 10**18
        if T > b1_val:
            vi = vmap.get(T - b1_val)
            if vi is not None and (av is None or self.V_vals[vi] in av) and self.V_pens[vi] < best_p:
                best_p = self.V_pens[vi]
                best = ("op", "+", b1_tree, ("v", vi))
        else:
            vi = vmap.get(b1_val - T)
            if vi is not None and (av is None or self.V_vals[vi] in av) and self.V_pens[vi] < best_p:
                best_p = self.V_pens[vi]
                best = ("op", "-", b1_tree, ("v", vi))
        vi = vmap.get(T + b1_val)
        if vi is not None and (av is None or self.V_vals[vi] in av) and self.V_pens[vi] < best_p:
            best_p = self.V_pens[vi]
            best = ("op", "-", ("v", vi), b1_tree)
        if b1_val >= 1 and T % b1_val == 0:
            vi = vmap.get(T // b1_val)
            if vi is not None and (av is None or self.V_vals[vi] in av) and self.V_pens[vi] < best_p:
                best_p = self.V_pens[vi]
                best = ("op", "*", b1_tree, ("v", vi))
        if T >= 1 and b1_val % T == 0:
            vi = vmap.get(b1_val // T)
            if vi is not None and (av is None or self.V_vals[vi] in av) and self.V_pens[vi] < best_p:
                best_p = self.V_pens[vi]
                best = ("op", "/", b1_tree, ("v", vi))
        return best

    def _wrap_b2_to_T(self, b2_val: int, b2_tree: Any, B1: Any, T: int) -> Any | None:
        r1 = self._wrap_b1_to_T(b2_val, b2_tree, T)
        if r1 is not None:
            return r1
        if T > b2_val:
            t1 = self.reconstruct_s1(T - b2_val)
            if t1 is not None:
                return ("op", "+", b2_tree, t1)
        elif b2_val > T:
            t1 = self.reconstruct_s1(b2_val - T)
            if t1 is not None:
                return ("op", "-", b2_tree, t1)
        if T + b2_val <= self.vlim:
            t1 = self.reconstruct_s1(T + b2_val)
            if t1 is not None:
                return ("op", "-", t1, b2_tree)
        if b2_val >= 2 and T % b2_val == 0:
            t1 = self.reconstruct_s1(T // b2_val)
            if t1 is not None:
                return ("op", "*", b2_tree, t1)
        V = self.V
        for mode in ("+", "-", "r-", "*"):
            if mode == "*":
                ok = (V.to(torch.float64) * float(b2_val)) <= self.vlim_f
                if not bool(ok.any().item()):
                    continue
                vi_all = torch.nonzero(ok, as_tuple=False).squeeze(1)
                cm = b2_val * V[ok]
                m2 = (cm >= 1) & (cm <= self.vlim)
                if not bool(m2.any().item()):
                    continue
                cm = cm[m2]
                vi_all = vi_all[m2]
            elif mode == "+":
                m = V <= (self.vlim - b2_val)
                if not bool(m.any().item()):
                    continue
                vi_all = torch.nonzero(m, as_tuple=False).squeeze(1)
                cm = b2_val + V[m]
            elif mode == "-":
                m = V < b2_val
                if not bool(m.any().item()):
                    continue
                vi_all = torch.nonzero(m, as_tuple=False).squeeze(1)
                cm = b2_val - V[m]
            else:
                m = V > b2_val
                if not bool(m.any().item()):
                    continue
                vi_all = torch.nonzero(m, as_tuple=False).squeeze(1)
                cm = V[m] - b2_val
            hm = _lookup_sorted_mask(B1, cm)
            if bool(hm.any().item()):
                av = self._active_allowed
                lim_w = 8 if av is not None else 3
                for vi, b1v in zip(vi_all[hm][:lim_w].tolist(), cm[hm][:lim_w].tolist()):
                    if av is not None and self.V_vals[vi] not in av:
                        continue
                    mid = ("op", "-", ("v", vi), b2_tree) if mode == "r-" else ("op", mode, b2_tree, ("v", vi))
                    top = self._wrap_b1_to_T(int(b1v), mid, T)
                    if top is not None:
                        return top
        md = (V >= 2) & ((b2_val % V) == 0)
        if bool(md.any().item()):
            vi_all = torch.nonzero(md, as_tuple=False).squeeze(1)
            cm = b2_val // V[md]
            hm = _lookup_sorted_mask(B1, cm)
            if bool(hm.any().item()):
                av = self._active_allowed
                lim_w = 8 if av is not None else 3
                for vi, b1v in zip(vi_all[hm][:lim_w].tolist(), cm[hm][:lim_w].tolist()):
                    if av is not None and self.V_vals[vi] not in av:
                        continue
                    mid = ("op", "/", b2_tree, ("v", vi))
                    top = self._wrap_b1_to_T(int(b1v), mid, T)
                    if top is not None:
                        return top
        return None

    def _wrap_b3_to_T(self, b3_val: int, b3_tree: Any, B1: Any, B2: Any, T: int) -> Any | None:
        V = self.V
        for mode in ("*", "+", "-", "r-"):
            if mode == "*":
                ok = (V.to(torch.float64) * float(b3_val)) <= self.vlim_f
                if not bool(ok.any().item()):
                    continue
                vi_all = torch.nonzero(ok, as_tuple=False).squeeze(1)
                cm = b3_val * V[ok]
                m2 = (cm >= 1) & (cm <= self.vlim)
                if not bool(m2.any().item()):
                    continue
                cm = cm[m2]
                vi_all = vi_all[m2]
            elif mode == "+":
                m = V <= (self.vlim - b3_val)
                if not bool(m.any().item()):
                    continue
                vi_all = torch.nonzero(m, as_tuple=False).squeeze(1)
                cm = b3_val + V[m]
            elif mode == "-":
                m = V < b3_val
                if not bool(m.any().item()):
                    continue
                vi_all = torch.nonzero(m, as_tuple=False).squeeze(1)
                cm = b3_val - V[m]
            else:
                m = V > b3_val
                if not bool(m.any().item()):
                    continue
                vi_all = torch.nonzero(m, as_tuple=False).squeeze(1)
                cm = V[m] - b3_val
            hm = _lookup_sorted_mask(B2, cm)
            if bool(hm.any().item()):
                av = self._active_allowed
                lim_w = 8 if av is not None else 3
                for vi, b2v in zip(vi_all[hm][:lim_w].tolist(), cm[hm][:lim_w].tolist()):
                    if av is not None and self.V_vals[vi] not in av:
                        continue
                    mid = ("op", "-", ("v", vi), b3_tree) if mode == "r-" else ("op", mode, b3_tree, ("v", vi))
                    top = self._wrap_b2_to_T(int(b2v), mid, B1, T)
                    if top is not None:
                        return top
        return None

    def _wrap_b4_to_T(self, b4_val: int, b4_tree: Any, B1: Any, B2: Any, B3_div: Any, T: int) -> Any | None:
        V = self.V
        for mode in ("*", "+", "-", "r-"):
            if mode == "*":
                ok = (V.to(torch.float64) * float(b4_val)) <= self.vlim_f
                if not bool(ok.any().item()):
                    continue
                vi_all = torch.nonzero(ok, as_tuple=False).squeeze(1)
                cm = b4_val * V[ok]
                m2 = (cm >= 1) & (cm <= self.vlim)
                if not bool(m2.any().item()):
                    continue
                cm = cm[m2]
                vi_all = vi_all[m2]
            elif mode == "+":
                m = V <= (self.vlim - b4_val)
                if not bool(m.any().item()):
                    continue
                vi_all = torch.nonzero(m, as_tuple=False).squeeze(1)
                cm = b4_val + V[m]
            elif mode == "-":
                m = V < b4_val
                if not bool(m.any().item()):
                    continue
                vi_all = torch.nonzero(m, as_tuple=False).squeeze(1)
                cm = b4_val - V[m]
            else:
                m = V > b4_val
                if not bool(m.any().item()):
                    continue
                vi_all = torch.nonzero(m, as_tuple=False).squeeze(1)
                cm = V[m] - b4_val
            hm = _lookup_sorted_mask(B3_div, cm)
            if bool(hm.any().item()):
                av = self._active_allowed
                lim_w = 8 if av is not None else 3
                for vi, b3v in zip(vi_all[hm][:lim_w].tolist(), cm[hm][:lim_w].tolist()):
                    if av is not None and self.V_vals[vi] not in av:
                        continue
                    mid = ("op", "-", ("v", vi), b4_tree) if mode == "r-" else ("op", mode, b4_tree, ("v", vi))
                    top = self._wrap_b3_to_T(int(b3v), mid, B1, B2, T)
                    if top is not None:
                        return top
        return None

    # ---- Evaluation & Emission ----

    def eval_tree(self, tree: Any, existing: dict[int, int]) -> tuple[int, int, int, set[int]]:
        seen_new: set[int] = set()
        leaves: set[int] = set()
        pen_sum = 0
        seen_v: set[int] = set()

        def _walk(node: Any) -> int:
            nonlocal pen_sum
            if node[0] == "v":
                vi = node[1]
                val = self.V_vals[vi]
                nid = existing.get(val)
                if nid is None:
                    return -1
                leaves.add(nid)
                if vi not in seen_v:
                    seen_v.add(vi)
                    pen_sum += self.V_pens[vi]
                return val
            _, op, lt, rt = node
            lv = _walk(lt)
            rv = _walk(rt)
            if lv < 1 or rv < 1:
                return -1
            if op == "+":
                v = lv + rv
            elif op == "-":
                v = lv - rv
            elif op == "*":
                v = lv * rv
            else:
                if rv == 0 or lv % rv != 0:
                    return -1
                v = lv // rv
            if v < 1 or v > self.vlim:
                return -1
            if v in existing:
                leaves.add(existing[v])
            else:
                seen_new.add(v)
            return v

        val = _walk(tree)
        return val, len(seen_new), pen_sum, leaves

    def emit_tree(self, dag: SSADag, tree: Any) -> int:
        def _emit(node: Any) -> int:
            if node[0] == "v":
                return dag.val_to_node[self.V_vals[node[1]]]
            _, op, lt, rt = node
            return dag.add_op(op, _emit(lt), _emit(rt))

        return _emit(tree)

    # ---- Exhaustive B1/B2/B3/B4_div + B1±S2 + B2±S2 Search ----

    def search_target(
        self,
        T: int,
        dag: SSADag,
        lu: Sequence[int],
        pres: Sequence[int],
        *,
        reg_cap: int = 48,
        cost_cap: int = 8,
        run_b3_add: bool = True,
        run_b4_div: bool = False,
        b1_s2_win: int = 4096,
        b2_s2_win: int = 24,
        t_s2_win: int = 131_072,
        run_divmod: bool = True,
        divmod_s2_cap: int = 2_000_000,
        run_fac_mitm: bool = False,
        fac_v_limit: int = 100,
        run_b1_s1: bool = False,
        run_muladd: bool = False,
        muladd_s1s2_win: int = 64,
        muladd_s2s2_win: int = 4,
        collect_candidates: list[tuple[int, int, Any, str]] | None = None,
    ) -> tuple[int, int, Any, str] | None:
        existing = dag.val_to_node
        self._active_allowed = existing if any(v not in existing for v in self.V_vals) else None
        try:
            return self._search_target_inner(
                T,
                dag,
                lu,
                pres,
                reg_cap=reg_cap,
                cost_cap=cost_cap,
                run_b3_add=run_b3_add,
                run_b4_div=run_b4_div,
                b1_s2_win=b1_s2_win,
                b2_s2_win=b2_s2_win,
                t_s2_win=t_s2_win,
                run_divmod=run_divmod,
                divmod_s2_cap=divmod_s2_cap,
                run_fac_mitm=run_fac_mitm,
                fac_v_limit=fac_v_limit,
                run_b1_s1=run_b1_s1,
                run_muladd=run_muladd,
                muladd_s1s2_win=muladd_s1s2_win,
                muladd_s2s2_win=muladd_s2s2_win,
                collect_candidates=collect_candidates,
            )
        finally:
            self._active_allowed = None

    def _search_target_inner(
        self,
        T: int,
        dag: SSADag,
        lu: Sequence[int],
        pres: Sequence[int],
        *,
        reg_cap: int = 48,
        cost_cap: int = 8,
        run_b3_add: bool = True,
        run_b4_div: bool = False,
        b1_s2_win: int = 4096,
        b2_s2_win: int = 24,
        t_s2_win: int = 131_072,
        run_divmod: bool = True,
        divmod_s2_cap: int = 2_000_000,
        run_fac_mitm: bool = False,
        fac_v_limit: int = 100,
        run_b1_s1: bool = False,
        run_muladd: bool = False,
        muladd_s1s2_win: int = 64,
        muladd_s2s2_win: int = 4,
        collect_candidates: list[tuple[int, int, Any, str]] | None = None,
    ) -> tuple[int, int, Any, str] | None:
        n_nodes = len(dag.nodes)
        existing = dag.val_to_node
        V = self.V
        S1 = self.S1
        S2 = self.S2
        nV = int(V.numel())
        nS2 = int(S2.numel())
        if nV == 0:
            return None
        vlim = self.vlim
        v_row = V.unsqueeze(0)

        best: tuple[int, int, Any, str] | None = None
        best_cost = cost_cap

        def _try(tree: Any | None, tag: str) -> None:
            nonlocal best, best_cost
            if tree is None:
                return
            val, delta, psum, leaves = self.eval_tree(tree, existing)
            if val != T or delta > best_cost:
                return
            npk, ndead = exact_new_peak(lu, pres, list(leaves), n_nodes, temp_regs=2)
            if npk > reg_cap:
                return
            cliff = max(0, npk - (reg_cap - 2))
            pen_score = psum + 90 * cliff + 20 * ndead
            if collect_candidates is not None and len(collect_candidates) < 16:
                collect_candidates.append((delta, pen_score, tree, tag))
            if best is None or (delta, pen_score) < (best[0], best[1]):
                best = (delta, pen_score, tree, tag)
                best_cost = min(best_cost, delta)

        # 0. Direct S1 / S2 / S3
        if best_cost >= 1:
            t_ten = torch.tensor([T], dtype=torch.int64, device=self.device)
            if bool(self._probe(t_ten, self.tS1, self.m1).item()):
                _try(self.reconstruct_s1(T), "dirS1")
                if best is not None and best[0] <= 1:
                    return best
            if best_cost >= 2 and bool(self._probe(t_ten, self.tS2, self.m2).item()):
                _try(self.reconstruct_s2(T), "dirS2")
                if best is not None and best[0] <= 2:
                    return best
            if best_cost >= 3 and bool(self._probe(t_ten, self.tS3, self.m3).item()):
                _try(self.reconstruct_s3(T), "dirS3")
                if best is not None and best[0] <= 3:
                    return best

        # 1. B1(T)
        p1 = [(T - V)[T > V], (T + V)[V <= (vlim - T)], (V - T)[V > T]]
        md = (V >= 2) & ((T % V) == 0)
        if bool(md.any().item()):
            p1.append(T // V[md])
        okm = (V.to(torch.float64) * float(T)) <= self.vlim_f
        if bool(okm.any().item()):
            pr = V[okm] * T
            p1.append(pr[(pr >= 1) & (pr <= vlim)])
        B1 = torch.unique(torch.cat(p1))
        if int(B1.numel()) == 0:
            return best

        if best_cost >= 3:
            hm = self._probe(B1, self.tS2, self.m2)
            if bool(hm.any().item()):
                for bv in B1[hm][:6].tolist():
                    s2t = self.reconstruct_s2(int(bv))
                    if s2t is not None:
                        _try(self._wrap_b1_to_T(int(bv), s2t, T), "B1∩S2")
        if best_cost >= 4:
            hm = self._probe(B1, self.tS3, self.m3)
            if bool(hm.any().item()):
                for bv in B1[hm][:6].tolist():
                    s3t = self.reconstruct_s3(int(bv))
                    if s3t is not None:
                        _try(self._wrap_b1_to_T(int(bv), s3t, T), "B1∩S3")
        if best is not None and best[0] <= 4:
            return best

        # 2. B2(T) = (B1 op V) U (T +- S1) U (T / S1)
        x1 = B1.unsqueeze(1)
        p2 = [(x1 - v_row)[x1 > v_row], (x1 + v_row)[x1 <= (vlim - v_row)], (v_row - x1)[v_row > x1]]
        md2 = (v_row >= 2) & (x1 > v_row) & ((x1 % v_row) == 0)
        if bool(md2.any().item()):
            p2.append(x1.expand_as(md2)[md2] // v_row.expand_as(md2)[md2])
        okm2 = (x1.to(torch.float64) * v_row.to(torch.float64)) <= self.vlim_f
        if bool(okm2.any().item()):
            pr = x1.expand_as(okm2)[okm2] * v_row.expand_as(okm2)[okm2]
            p2.append(pr[(pr >= 1) & (pr <= vlim)])
        if int(S1.numel()) > 0:
            p2.append((T - S1)[T > S1])
            p2.append((T + S1)[S1 <= (vlim - T)])
            p2.append((S1 - T)[S1 > T])
            md_s1 = (S1 >= 2) & ((T % S1) == 0)
            if bool(md_s1.any().item()):
                p2.append(T // S1[md_s1])
        B2 = torch.unique(torch.cat(p2))
        nB2 = int(B2.numel())

        if best_cost >= 4 and nB2 > 0:
            hm = self._probe(B2, self.tS2, self.m2)
            if bool(hm.any().item()):
                for bv in B2[hm][:8].tolist():
                    s2t = self.reconstruct_s2(int(bv))
                    if s2t is not None:
                        _try(self._wrap_b2_to_T(int(bv), s2t, B1, T), "B2∩S2")
        if best is not None and best[0] <= 4:
            return best

        if best_cost >= 5 and nB2 > 0:
            hm = self._probe(B2, self.tS3, self.m3)
            if bool(hm.any().item()):
                for bv in B2[hm][:8].tolist():
                    s3t = self.reconstruct_s3(int(bv))
                    if s3t is not None:
                        _try(self._wrap_b2_to_T(int(bv), s3t, B1, T), "B2∩S3")
        if best is not None and best[0] <= 5 and best[1] < 200:
            return best

        # 2.5. Direct T +- nearest-S2 ∩ (S2 -> 5 ops, S3 -> 6 ops) & T +- small-S2 ∩ S3 (6 ops)
        if best_cost >= 5 and t_s2_win > 0 and nS2 > 0:
            ix_t = int(torch.searchsorted(S2, T).item())
            half_t = t_s2_win // 2
            lo_t = max(0, ix_t - half_t)
            hi_t = min(nS2, ix_t + half_t)
            if hi_t > lo_t:
                s2_sl = S2[lo_t:hi_t]
                rems_t = (T - s2_sl).abs()
                ok_t = rems_t >= 1
                hm2 = self._probe(rems_t, self.tS2, self.m2) & ok_t
                if bool(hm2.any().item()):
                    for fidx in torch.nonzero(hm2, as_tuple=False).squeeze(1)[:8].tolist():
                        s2v = int(s2_sl[fidx].item())
                        rv = int(rems_t[fidx].item())
                        t_s2 = self.reconstruct_s2(s2v)
                        t_r = self.reconstruct_s2(rv)
                        if t_s2 is not None and t_r is not None:
                            tr = ("op", "+", t_s2, t_r) if T > s2v else ("op", "-", t_s2, t_r)
                            _try(tr, "T±S2∩S2")
                if best_cost >= 6:
                    hm3 = self._probe(rems_t, self.tS3, self.m3) & ok_t
                    if bool(hm3.any().item()):
                        for fidx in torch.nonzero(hm3, as_tuple=False).squeeze(1)[:10].tolist():
                            s2v = int(s2_sl[fidx].item())
                            rv = int(rems_t[fidx].item())
                            t_s2 = self.reconstruct_s2(s2v)
                            t_r = self.reconstruct_s3(rv)
                            if t_s2 is not None and t_r is not None:
                                tr = ("op", "+", t_s2, t_r) if T > s2v else ("op", "-", t_s2, t_r)
                                _try(tr, "T±S2∩S3")
            if best_cost >= 6:
                s2_sm = S2[: min(nS2, 32_768)]
                m_sub = s2_sm < T
                if bool(m_sub.any().item()):
                    q_sub = T - s2_sm[m_sub]
                    hm3 = self._probe(q_sub, self.tS3, self.m3)
                    if bool(hm3.any().item()):
                        for s2v, qv in zip(s2_sm[m_sub][hm3][:6].tolist(), q_sub[hm3][:6].tolist()):
                            t_s2 = self.reconstruct_s2(int(s2v))
                            t_q = self.reconstruct_s3(int(qv))
                            if t_s2 is not None and t_q is not None:
                                _try(("op", "+", t_q, t_s2), "T-s2∩S3")
                m_add = s2_sm <= (vlim - T)
                if bool(m_add.any().item()):
                    q_add = T + s2_sm[m_add]
                    hm3 = self._probe(q_add, self.tS3, self.m3)
                    if bool(hm3.any().item()):
                        for s2v, qv in zip(s2_sm[m_add][hm3][:6].tolist(), q_add[hm3][:6].tolist()):
                            t_s2 = self.reconstruct_s2(int(s2v))
                            t_q = self.reconstruct_s3(int(qv))
                            if t_s2 is not None and t_q is not None:
                                _try(("op", "-", t_q, t_s2), "T+s2∩S3")
        if best is not None and best[0] <= 5 and best[1] < 200:
            return best

        # 3. B3_div(T) = B2 / V (5 ops in S2, 6 ops in S3)
        ch = max(1, 2_000_000 // max(1, nV))
        B3_div = torch.empty(0, dtype=torch.int64, device=self.device)
        if best_cost >= 5 and nB2 > 0:
            div_b3 = []
            for st in range(0, nB2, ch):
                xb = B2[st : st + ch].unsqueeze(1)
                md3 = (v_row >= 2) & (xb > v_row) & ((xb % v_row) == 0)
                if bool(md3.any().item()):
                    div_b3.append(xb.expand_as(md3)[md3] // v_row.expand_as(md3)[md3])
            if div_b3:
                B3_div = torch.unique(torch.cat(div_b3))
                hm2 = self._probe(B3_div, self.tS2, self.m2)
                if bool(hm2.any().item()):
                    for bv in B3_div[hm2][:6].tolist():
                        s2t = self.reconstruct_s2(int(bv))
                        if s2t is not None:
                            _try(self._wrap_b3_to_T(int(bv), s2t, B1, B2, T), "B3d∩S2")
                if best_cost >= 6:
                    hm3 = self._probe(B3_div, self.tS3, self.m3)
                    if bool(hm3.any().item()):
                        for bv in B3_div[hm3][:6].tolist():
                            s3t = self.reconstruct_s3(int(bv))
                            if s3t is not None:
                                _try(self._wrap_b3_to_T(int(bv), s3t, B1, B2, T), "B3d∩S3")
        if best is not None and best[0] <= 5:
            return best

        # 3.5. Vectorized GPU DivMod Search: T = q * m +- r over m in V (0), S1 (1), S2 (2)
        if run_divmod and best_cost >= 4 and T >= 4:
            def _divmod_block(
                M_ten: Any,
                m_cost: int,
                *,
                allow_q3: bool,
                allow_r2: bool,
                allow_r3: bool,
            ) -> None:
                nonlocal best_cost
                if int(M_ten.numel()) == 0 or m_cost + 2 > best_cost:
                    return
                q0 = torch.div(T, M_ten, rounding_mode="floor")
                m_ok = q0 >= 1
                if not bool(m_ok.any().item()):
                    return
                mv0 = M_ten[m_ok]
                q0 = q0[m_ok]
                r0 = T - q0 * mv0

                # Exact division branch: r0 == 0 -> T = q0 * m (cost = m_cost + q_cost + 1)
                ex_m = r0 == 0
                if bool(ex_m.any().item()) and m_cost + 1 <= best_cost:
                    em = mv0[ex_m]
                    eq = q0[ex_m]
                    ex_specs = [
                        (1, self.tS1, self.m1),
                        (2, self.tS2, self.m2),
                        (3, self.tS3, self.m3),
                    ]
                    if m_cost >= 2:
                        ex_specs.insert(0, (0, self.tS0, self.m0))
                    for qc, tbl, msk in ex_specs:
                        if m_cost + qc + 1 > best_cost:
                            break
                        if qc == 3 and not allow_q3:
                            continue
                        hm = self._probe(eq, tbl, msk)
                        if bool(hm.any().item()):
                            for m_val, q_val in zip(em[hm][:6].tolist(), eq[hm][:6].tolist()):
                                tm = self._reconstruct_level(int(m_val), m_cost)
                                tq = self._reconstruct_level(int(q_val), qc)
                                if tm is not None and tq is not None:
                                    _try(("op", "*", tm, tq), f"DMex_m{m_cost}q{qc}")

                # Remainder branches: (+) T = q0*m + r0, (-) T = (q0+1)*m - (m-r0)
                nz_m = r0 > 0
                if not bool(nz_m.any().item()) or m_cost + 2 > best_cost:
                    return
                mv_p = mv0[nz_m]
                q_p = q0[nz_m]
                r_p = r0[nz_m]

                branches: list[tuple[Any, Any, Any, str]] = [(mv_p, q_p, r_p, "+")]
                q1 = q_p + 1
                max_q = torch.div(vlim, mv_p, rounding_mode="floor")
                r1 = mv_p - r_p
                ok1 = (q1 <= max_q) & (r1 >= 1)
                if bool(ok1.any().item()):
                    branches.append((mv_p[ok1], q1[ok1], r1[ok1], "-"))

                for bm, bq, br, sgn in branches:
                    if m_cost + 2 > best_cost:
                        break
                    mr0 = self._probe(br, self.tS0, self.m0)
                    mr1 = self._probe(br, self.tS1, self.m1)
                    mr2 = self._probe(br, self.tS2, self.m2) if allow_r2 else None
                    mq0 = self._probe(bq, self.tS0, self.m0) if m_cost >= 1 else None
                    mq1 = self._probe(bq, self.tS1, self.m1)
                    mq2 = self._probe(bq, self.tS2, self.m2) if (m_cost + 4 <= best_cost) else None

                    # Check (q_c, r_c) in ascending total cost order
                    pair_specs: list[tuple[int, int, Any, Any]] = []
                    if mq0 is not None:
                        pair_specs.append((0, 0, mq0, mr0))
                        pair_specs.append((0, 1, mq0, mr1))
                        if mr2 is not None:
                            pair_specs.append((0, 2, mq0, mr2))
                    pair_specs.append((1, 0, mq1, mr0))
                    pair_specs.append((1, 1, mq1, mr1))
                    if mq2 is not None:
                        pair_specs.append((2, 0, mq2, mr0))
                        pair_specs.append((2, 1, mq2, mr1))
                    if mr2 is not None:
                        pair_specs.append((1, 2, mq1, mr2))
                        if mq2 is not None:
                            pair_specs.append((2, 2, mq2, mr2))

                    pair_specs.sort(key=lambda x: x[0] + x[1])
                    for qc, rc, m_q, m_r in pair_specs:
                        if m_cost + qc + rc + 2 > best_cost:
                            break
                        comb = m_q & m_r
                        if bool(comb.any().item()):
                            nz = torch.nonzero(comb, as_tuple=False).squeeze(1)[:6].tolist()
                            for idx_h in nz:
                                mv_i = int(bm[idx_h].item())
                                qv_i = int(bq[idx_h].item())
                                rv_i = int(br[idx_h].item())
                                tm = self._reconstruct_level(mv_i, m_cost)
                                tq = self._reconstruct_level(qv_i, qc)
                                tr = self._reconstruct_level(rv_i, rc)
                                if tm is not None and tq is not None and tr is not None:
                                    _try(("op", sgn, ("op", "*", tm, tq), tr), f"DM_m{m_cost}q{qc}r{rc}")

                    # Targeted S3 probes ONLY on positions where the partner already matched S0/S1/S2!
                    if allow_q3 and m_cost + 5 <= best_cost:
                        r_pairs = [(0, mr0)]
                        if m_cost + 6 <= best_cost:
                            r_pairs.append((1, mr1))
                        if mr2 is not None and m_cost + 7 <= best_cost:
                            r_pairs.append((2, mr2))
                        for rc, m_r in r_pairs:
                            if m_cost + 3 + rc + 2 > best_cost:
                                break
                            if not bool(m_r.any().item()):
                                continue
                            pos_r = torch.nonzero(m_r, as_tuple=False).squeeze(1)
                            if int(pos_r.numel()) > 200_000:
                                pos_r = pos_r[:200_000]
                            q_sub = bq[pos_r]
                            hm3 = self._probe(q_sub, self.tS3, self.m3)
                            if bool(hm3.any().item()):
                                hit_pos = pos_r[hm3][:6].tolist()
                                for idx_h in hit_pos:
                                    tm = self._reconstruct_level(int(bm[idx_h].item()), m_cost)
                                    tq = self.reconstruct_s3(int(bq[idx_h].item()))
                                    tr = self._reconstruct_level(int(br[idx_h].item()), rc)
                                    if tm is not None and tq is not None and tr is not None:
                                        _try(("op", sgn, ("op", "*", tm, tq), tr), f"DM_m{m_cost}q3r{rc}")

                    if allow_r3 and m_cost + 5 <= best_cost:
                        q_pairs: list[tuple[int, Any]] = []
                        if mq0 is not None:
                            q_pairs.append((0, mq0))
                        q_pairs.append((1, mq1))
                        if mq2 is not None and m_cost + 7 <= best_cost:
                            q_pairs.append((2, mq2))
                        for qc, m_q in q_pairs:
                            if m_cost + qc + 3 + 2 > best_cost:
                                break
                            if not bool(m_q.any().item()):
                                continue
                            pos_q = torch.nonzero(m_q, as_tuple=False).squeeze(1)
                            if int(pos_q.numel()) > 100_000:
                                pos_q = pos_q[:100_000]
                            r_sub = br[pos_q]
                            hm3 = self._probe(r_sub, self.tS3, self.m3)
                            if bool(hm3.any().item()):
                                hit_pos = pos_q[hm3][:6].tolist()
                                for idx_h in hit_pos:
                                    tm = self._reconstruct_level(int(bm[idx_h].item()), m_cost)
                                    tq = self._reconstruct_level(int(bq[idx_h].item()), qc)
                                    tr = self.reconstruct_s3(int(br[idx_h].item()))
                                    if tm is not None and tq is not None and tr is not None:
                                        _try(("op", sgn, ("op", "*", tm, tq), tr), f"DM_m{m_cost}q{qc}r3")

            # Tier 0: m in V (0 ops)
            m_v = V[(V >= 2) & (V <= T // 2)]
            if int(m_v.numel()) > 0:
                _divmod_block(
                    m_v,
                    0,
                    allow_q3=(best_cost >= 5),
                    allow_r2=(best_cost >= 5),
                    allow_r3=(best_cost >= 6),
                )
            # Tier 1: m in S1 (1 op)
            if best_cost >= 4 and int(S1.numel()) > 0:
                m_s1 = S1[(S1 >= 3) & (S1 <= T // 2)]
                if int(m_s1.numel()) > 0:
                    _divmod_block(
                        m_s1,
                        1,
                        allow_q3=(best_cost >= 6),
                        allow_r2=(best_cost >= 6),
                        allow_r3=(best_cost >= 7),
                    )
            if best is not None and best[0] <= 5 and best[1] < 200:
                return best

            # Tier 2: m in S2 (2 ops) over balanced range -> 5-7 ops (HUGE on 50b/60b!)
            if best_cost >= 5 and divmod_s2_cap > 0 and nS2 > 0:
                lo_m = max(4, T // (1 << 39))
                hi_m = min(T // 2, 1 << 39)
                if lo_m <= hi_m:
                    i0 = int(torch.searchsorted(S2, lo_m).item())
                    i1 = int(torch.searchsorted(S2, hi_m + 1).item())
                    if i1 > i0:
                        s2_rng = S2[i0:i1]
                        if int(s2_rng.numel()) > divmod_s2_cap:
                            ix_dm = (
                                torch.linspace(
                                    0, int(s2_rng.numel()) - 1, divmod_s2_cap, dtype=torch.float64, device=self.device
                                )
                                .long()
                                .clamp(max=int(s2_rng.numel()) - 1)
                            )
                            s2_rng = s2_rng[ix_dm]
                        for st_dm in range(0, int(s2_rng.numel()), 400_000):
                            if best is not None and (
                                best[0] <= 5 or (self.target_bits >= 54 and best[0] <= 6 and best[1] < 240)
                            ):
                                break
                            _divmod_block(
                                s2_rng[st_dm : st_dm + 400_000],
                                2,
                                allow_q3=(best_cost >= 7),
                                allow_r2=(best_cost >= 7),
                                allow_r3=False,
                            )
        if best is not None and best[0] <= 5 and best[1] < 200:
            return best

        # 4. B3_add(T) = B2 +- V (5 ops in S2, 6 ops in S3 — HUGE on 40b & 50b!)
        if run_b3_add and best_cost >= 5 and nB2 > 0:
            s3_hits_left = 8
            s2_hits_left = 6
            for st in range(0, nB2, ch):
                xb = B2[st : st + ch].unsqueeze(1)
                c = torch.cat(
                    [(xb - v_row)[xb > v_row], (xb + v_row)[xb <= (vlim - v_row)], (v_row - xb)[v_row > xb]]
                )
                if s2_hits_left > 0:
                    hm2 = self._probe(c, self.tS2, self.m2)
                    if bool(hm2.any().item()):
                        for bv in c[hm2][:3].tolist():
                            s2t = self.reconstruct_s2(int(bv))
                            if s2t is not None:
                                _try(self._wrap_b3_to_T(int(bv), s2t, B1, B2, T), "B3a∩S2")
                                s2_hits_left -= 1
                        if best is not None and best[0] <= 5 and best[1] < 200:
                            return best
                if best_cost >= 6 and s3_hits_left > 0:
                    hm3 = self._probe(c, self.tS3, self.m3)
                    if bool(hm3.any().item()):
                        for bv in c[hm3][:3].tolist():
                            s3t = self.reconstruct_s3(int(bv))
                            if s3t is not None:
                                _try(self._wrap_b3_to_T(int(bv), s3t, B1, B2, T), "B3a∩S3")
                                s3_hits_left -= 1
                        if best is not None and best[0] <= 6 and best[1] < 200 and not (self.target_bits <= 45):
                            break
        if best is not None and best[0] <= 6 and best[1] < 200:
            return best

        # 5. Low-Leaf B4_div (smallest 30K of B3_div op V ∩ S2/S3 -> 6-7 ops on 60b with LOW register pressure!)
        n3d = int(B3_div.numel())
        if run_b4_div and best_cost >= 6 and n3d > 0:
            b3_sm = B3_div[: min(n3d, 30_000)]
            d4_parts = []
            for st in range(0, int(b3_sm.numel()), ch):
                xb = b3_sm[st : st + ch].unsqueeze(1)
                md4 = (v_row >= 2) & (xb > v_row) & ((xb % v_row) == 0)
                if bool(md4.any().item()):
                    d4_parts.append(xb.expand_as(md4)[md4] // v_row.expand_as(md4)[md4])
            if d4_parts:
                b4d = torch.unique(torch.cat(d4_parts))
                hm2 = self._probe(b4d, self.tS2, self.m2)
                if bool(hm2.any().item()):
                    for bv in b4d[hm2][:4].tolist():
                        s2t = self.reconstruct_s2(int(bv))
                        if s2t is not None:
                            _try(self._wrap_b4_to_T(int(bv), s2t, B1, B2, B3_div, T), "B4dd∩S2")
                if best_cost >= 7:
                    hm3 = self._probe(b4d, self.tS3, self.m3)
                    if bool(hm3.any().item()):
                        for bv in b4d[hm3][:4].tolist():
                            s3t = self.reconstruct_s3(int(bv))
                            if s3t is not None:
                                _try(self._wrap_b4_to_T(int(bv), s3t, B1, B2, B3_div, T), "B4dd∩S3")
            if best_cost >= 7 and (best is None or best[0] > 6):
                b4_hits = 0
                for st in range(0, int(b3_sm.numel()), ch):
                    xb = b3_sm[st : st + ch].unsqueeze(1)
                    c = torch.cat(
                        [(xb - v_row)[xb > v_row], (xb + v_row)[xb <= (vlim - v_row)], (v_row - xb)[v_row > xb]]
                    )
                    hm2 = self._probe(c, self.tS2, self.m2)
                    if bool(hm2.any().item()):
                        for bv in c[hm2][:3].tolist():
                            s2t = self.reconstruct_s2(int(bv))
                            if s2t is not None:
                                _try(self._wrap_b4_to_T(int(bv), s2t, B1, B2, B3_div, T), "B4da∩S2")
                        if best is not None and best[0] <= 6:
                            return best
                    if best_cost >= 7 and b4_hits < 6:
                        hm3 = self._probe(c, self.tS3, self.m3)
                        if bool(hm3.any().item()):
                            for bv in c[hm3][:3].tolist():
                                s3t = self.reconstruct_s3(int(bv))
                                if s3t is not None:
                                    _try(self._wrap_b4_to_T(int(bv), s3t, B1, B2, B3_div, T), "B4da∩S3")
                                    b4_hits += 1
                            if b4_hits >= 6 and best is not None and best[0] <= 7 and best[1] < 240:
                                return best

        # 5.5. Factorization-Assisted Balanced-Split MITM: T = A * B and T +- v = A * B
        if run_fac_mitm and best_cost >= 4 and T >= 16:
            max_b = min(vlim, 1 << 40) if self.target_bits >= 45 else vlim
            cands_n: list[tuple[int, int, int, int]] = [(0, 0, -1, T)]  # (vcost, sign, vi, N)
            for vi in self.V_order_pen[:fac_v_limit]:
                vv = self.V_vals[vi]
                if T > vv + 15:
                    cands_n.append((1, 1, vi, T - vv))  # T = N + v
                if T + vv <= vlim:
                    cands_n.append((1, -1, vi, T + vv))  # T = N - v
            pair_a: list[int] = []
            pair_b: list[int] = []
            pair_meta: list[tuple[int, int, int]] = []
            for vcost, sgn, vi, nv in cands_n:
                if vcost + 3 > best_cost:
                    continue
                facs = factorize_int(nv, self._fac_cache)
                if len(facs) < 2:
                    continue
                sq_n = math.isqrt(nv)
                lo_d = max(2, (nv + max_b - 1) // max_b)
                hi_d = min(sq_n, max_b)
                if lo_d > hi_d:
                    continue
                for a_val in self._balanced_divs(facs, lo_d, hi_d, max_out=32):
                    pair_a.append(a_val)
                    pair_b.append(nv // a_val)
                    pair_meta.append((vcost, sgn, vi))
            if pair_a:
                tA = torch.tensor(pair_a, dtype=torch.int64, device=self.device)
                tB = torch.tensor(pair_b, dtype=torch.int64, device=self.device)
                ma1 = self._probe(tA, self.tS1, self.m1)
                ma2 = self._probe(tA, self.tS2, self.m2)
                mb1 = self._probe(tB, self.tS1, self.m1)
                mb2 = self._probe(tB, self.tS2, self.m2)
                ma3 = self._probe(tA, self.tS3, self.m3) if best_cost >= 6 else None
                mb3 = self._probe(tB, self.tS3, self.m3) if best_cost >= 6 else None
                fac_specs: list[tuple[int, int, Any, Any]] = [
                    (1, 1, ma1, mb1),
                    (1, 2, ma1, mb2),
                    (2, 1, ma2, mb1),
                    (2, 2, ma2, mb2),
                ]
                if ma3 is not None and mb3 is not None:
                    fac_specs.extend([(1, 3, ma1, mb3), (3, 1, ma3, mb1), (2, 3, ma2, mb3), (3, 2, ma3, mb2)])
                    if best_cost >= 7:
                        fac_specs.append((3, 3, ma3, mb3))
                fac_specs.sort(key=lambda x: x[0] + x[1])
                for ca, cb, m_a, m_b in fac_specs:
                    if ca + cb + 1 > best_cost:
                        break
                    hm = m_a & m_b
                    if bool(hm.any().item()):
                        hits_tried = 0
                        for idx_f in torch.nonzero(hm, as_tuple=False).squeeze(1).tolist():
                            vcost, sgn, vi = pair_meta[idx_f]
                            if ca + cb + 1 + vcost > best_cost:
                                continue
                            ta = self._reconstruct_level(pair_a[idx_f], ca)
                            tb = self._reconstruct_level(pair_b[idx_f], cb)
                            if ta is None or tb is None:
                                continue
                            hits_tried += 1
                            prod_tr = ("op", "*", ta, tb)
                            if vcost == 0:
                                _try(prod_tr, f"Fac0_{ca}x{cb}")
                            elif sgn == 1:
                                _try(("op", "+", prod_tr, ("v", vi)), f"Fac+_{ca}x{cb}")
                            else:
                                _try(("op", "-", prod_tr, ("v", vi)), f"Fac-_{ca}x{cb}")
                            if hits_tried >= 12:
                                break

        # 5.5. Phase 8C: Balanced 3-op backward B1 +- S1 ∩ (S2 -> 5 ops, S3 -> 6 ops)
        if run_b1_s1 and best_cost >= 5 and int(S1.numel()) > 0 and int(B1.numel()) > 0:
            nS1_b = int(S1.numel())
            s1_r = S1.unsqueeze(0)
            ch_b1 = max(1, 2_000_000 // max(1, nS1_b))
            hits_b1s1 = 0
            for st in range(0, int(B1.numel()), ch_b1):
                if best_cost < 5 or hits_b1s1 >= 8:
                    break
                xb = B1[st : st + ch_b1].unsqueeze(1)
                for mode_bs in ("-", "+", "r-"):
                    if best_cost < 5 or hits_b1s1 >= 8:
                        break
                    if mode_bs == "-":
                        mk = xb > s1_r
                        if not bool(mk.any().item()):
                            continue
                        vals = xb.expand_as(mk)[mk] - s1_r.expand_as(mk)[mk]
                    elif mode_bs == "+":
                        mk = xb <= (vlim - s1_r)
                        if not bool(mk.any().item()):
                            continue
                        vals = xb.expand_as(mk)[mk] + s1_r.expand_as(mk)[mk]
                    else:
                        mk = s1_r > xb
                        if not bool(mk.any().item()):
                            continue
                        vals = s1_r.expand_as(mk)[mk] - xb.expand_as(mk)[mk]
                    hm2 = self._probe(vals, self.tS2, self.m2)
                    hm3 = self._probe(vals, self.tS3, self.m3) if best_cost >= 6 else None
                    if not bool(hm2.any().item()) and (hm3 is None or not bool(hm3.any().item())):
                        continue
                    idx_mk = torch.nonzero(mk, as_tuple=False)
                    if bool(hm2.any().item()):
                        for pos_f in torch.nonzero(hm2, as_tuple=False).squeeze(1)[:6].tolist():
                            ri, ci = int(idx_mk[pos_f, 0].item()), int(idx_mk[pos_f, 1].item())
                            b1v = int(B1[st + ri].item())
                            s1v = int(S1[ci].item())
                            midv = int(vals[pos_f].item())
                            t_s1 = self.reconstruct_s1(s1v)
                            t_mid = self.reconstruct_s2(midv)
                            if t_s1 is not None and t_mid is not None:
                                if mode_bs == "-":
                                    b1_tr = ("op", "+", t_mid, t_s1)
                                elif mode_bs == "+":
                                    b1_tr = ("op", "-", t_mid, t_s1)
                                else:
                                    b1_tr = ("op", "-", t_s1, t_mid)
                                _try(self._wrap_b1_to_T(b1v, b1_tr, T), "B1±S1∩S2")
                                hits_b1s1 += 1
                    if hm3 is not None and best_cost >= 6 and bool(hm3.any().item()):
                        for pos_f in torch.nonzero(hm3, as_tuple=False).squeeze(1)[:6].tolist():
                            ri, ci = int(idx_mk[pos_f, 0].item()), int(idx_mk[pos_f, 1].item())
                            b1v = int(B1[st + ri].item())
                            s1v = int(S1[ci].item())
                            midv = int(vals[pos_f].item())
                            t_s1 = self.reconstruct_s1(s1v)
                            t_mid = self.reconstruct_s3(midv)
                            if t_s1 is not None and t_mid is not None:
                                if mode_bs == "-":
                                    b1_tr = ("op", "+", t_mid, t_s1)
                                elif mode_bs == "+":
                                    b1_tr = ("op", "-", t_mid, t_s1)
                                else:
                                    b1_tr = ("op", "-", t_s1, t_mid)
                                _try(self._wrap_b1_to_T(b1v, b1_tr, T), "B1±S1∩S3")
                                hits_b1s1 += 1
            if best is not None and best[0] <= 5 and best[1] < 220:
                return best

        # 5.8. Phase 8C: Unrestricted-Remainder `searchsorted` MulAdd: T = m * q +- r (|r| unrestricted!)
        if run_muladd and best_cost >= 5 and T >= 4 and nS2 > 0:
            nS1_m = int(S1.numel())

            def _run_muladd_block(
                M_ten: Any,
                Q_table: Any,
                m_c: int,
                q_c: int,
                half_win: int,
                r_levels: Sequence[tuple[int, Any, int]],
                tag_prefix: str,
                chunk_m: int = 16_000,
            ) -> None:
                nonlocal best_cost
                nQ = int(Q_table.numel())
                if int(M_ten.numel()) == 0 or nQ == 0:
                    return
                min_r_c = min(rc for rc, _, _ in r_levels)
                if m_c + q_c + min_r_c + 2 > best_cost and m_c + q_c + 1 > best_cost:
                    return
                offs_w = torch.arange(-half_win, half_win, dtype=torch.int64, device=self.device).unsqueeze(0)
                hits_blk = 0
                for st in range(0, int(M_ten.numel()), chunk_m):
                    if hits_blk >= 10:
                        break
                    mc = M_ten[st : st + chunk_m]
                    q_mid = torch.div(T, mc, rounding_mode="floor")
                    ix_q = torch.searchsorted(Q_table, q_mid)
                    qc = Q_table[(ix_q.unsqueeze(1) + offs_w).clamp(0, nQ - 1)]
                    ok_p = (mc.unsqueeze(1).to(torch.float64) * qc.to(torch.float64)) <= self.vlim_f
                    if not bool(ok_p.any().item()):
                        continue
                    m_exp = mc.unsqueeze(1).expand_as(qc)[ok_p]
                    q_exp = qc[ok_p]
                    pr = m_exp * q_exp
                    ok_v = (pr >= 1) & (pr <= vlim)
                    if not bool(ok_v.any().item()):
                        continue
                    m_exp = m_exp[ok_v]
                    q_exp = q_exp[ok_v]
                    pr = pr[ok_v]
                    rems = (T - pr).abs()
                    # Check exact hit pr == T first
                    if m_c + q_c + 1 <= best_cost:
                        ex_z = rems == 0
                        if bool(ex_z.any().item()):
                            for mv_i, qv_i in zip(m_exp[ex_z][:4].tolist(), q_exp[ex_z][:4].tolist()):
                                tm = self._reconstruct_level(int(mv_i), m_c)
                                tq = self._reconstruct_level(int(qv_i), q_c)
                                if tm is not None and tq is not None:
                                    _try(("op", "*", tm, tq), f"{tag_prefix}ex")
                                    hits_blk += 1
                    nz_r = rems >= 1
                    if not bool(nz_r.any().item()):
                        continue
                    m_nz = m_exp[nz_r]
                    q_nz = q_exp[nz_r]
                    pr_nz = pr[nz_r]
                    r_nz = rems[nz_r]
                    for r_c, r_tbl, r_msk in r_levels:
                        if m_c + q_c + r_c + 2 > best_cost:
                            break
                        hm = self._probe(r_nz, r_tbl, r_msk)
                        if bool(hm.any().item()):
                            for idx_h in torch.nonzero(hm, as_tuple=False).squeeze(1)[:6].tolist():
                                mv_i = int(m_nz[idx_h].item())
                                qv_i = int(q_nz[idx_h].item())
                                prv_i = int(pr_nz[idx_h].item())
                                rv_i = int(r_nz[idx_h].item())
                                if mv_i * qv_i != prv_i or prv_i > vlim:
                                    continue
                                tm = self._reconstruct_level(mv_i, m_c)
                                tq = self._reconstruct_level(qv_i, q_c)
                                tr = self._reconstruct_level(rv_i, r_c)
                                if tm is not None and tq is not None and tr is not None:
                                    op_top = "+" if T > prv_i else "-"
                                    _try(("op", op_top, ("op", "*", tm, tq), tr), f"{tag_prefix}r{r_c}")
                                    hits_blk += 1

            # 5.8A: V * S2 +- (S0:4, S1:5, S2:6, S3:7)
            mv_ma = V[(V >= 2) & (V < T)]
            _run_muladd_block(
                mv_ma,
                S2,
                0,
                2,
                128,
                [(0, self.tS0, self.m0), (1, self.tS1, self.m1), (2, self.tS2, self.m2), (3, self.tS3, self.m3)],
                "MA_VS2_",
                chunk_m=256,
            )
            # 5.8B: S1 * S1 +- (S0:4, S1:5, S2:6, S3:7)
            if best_cost >= 5 and nS1_m > 0:
                ms1_ma = S1[(S1 >= 2) & (S1 < T)]
                _run_muladd_block(
                    ms1_ma,
                    S1,
                    1,
                    1,
                    8,
                    [(0, self.tS0, self.m0), (1, self.tS1, self.m1), (2, self.tS2, self.m2), (3, self.tS3, self.m3)],
                    "MA_S1S1_",
                    chunk_m=16_000,
                )
                # 5.8C: S1 * S2 +- (S0:5, S1:6, S2:7)
                if best_cost >= 5 and muladd_s1s2_win > 0:
                    _run_muladd_block(
                        ms1_ma,
                        S2,
                        1,
                        2,
                        max(1, muladd_s1s2_win // 2),
                        [(0, self.tS0, self.m0), (1, self.tS1, self.m1), (2, self.tS2, self.m2)],
                        "MA_S1S2_",
                        chunk_m=12_000,
                    )
            # 5.8D: S2 * S2 +- (S0:6, S1:7, S2:8) — huge Q1/Q2 killer on 50b/60b!
            if best_cost >= 6 and muladd_s2s2_win > 0:
                sq_t = math.isqrt(T)
                lo_m = max(16, sq_t // 4096)
                i_lo = int(torch.searchsorted(S2, lo_m).item())
                i_hi = int(torch.searchsorted(S2, sq_t + 1).item())
                m_s2 = S2[i_lo:i_hi]
                if int(m_s2.numel()) > 2_000_000:
                    ixs = (
                        torch.linspace(0, int(m_s2.numel()) - 1, 2_000_000, dtype=torch.float64, device=self.device)
                        .long()
                        .clamp(max=int(m_s2.numel()) - 1)
                    )
                    m_s2 = m_s2[ixs]
                _run_muladd_block(
                    m_s2,
                    S2,
                    2,
                    2,
                    max(1, muladd_s2s2_win // 2),
                    [(0, self.tS0, self.m0), (1, self.tS1, self.m1), (2, self.tS2, self.m2)],
                    "MA_S2S2_",
                    chunk_m=300_000,
                )
            if best is not None and best[0] <= 5 and best[1] < 220:
                return best

        # 6. B1 +- nearest-S2 ∩ (S2 -> 6 ops, S3 -> 7 ops)
        if best_cost >= 6 and b1_s2_win > 0 and nS2 > 0:
            half_w = b1_s2_win // 2
            ix1 = torch.searchsorted(S2, B1)
            offs = torch.arange(-half_w, half_w, dtype=torch.int64, device=self.device).unsqueeze(0)
            for st in range(0, int(B1.numel()), 128):
                b_c = B1[st : st + 128]
                i_c = (ix1[st : st + 128].unsqueeze(1) + offs).clamp(0, nS2 - 1)
                s2_m = S2[i_c]
                rems = (b_c.unsqueeze(1) - s2_m).abs()
                flat_r = rems.reshape(-1)
                flat_ok = flat_r >= 1
                if not bool(flat_ok.any().item()):
                    continue
                hm2 = self._probe(flat_r, self.tS2, self.m2) & flat_ok
                if bool(hm2.any().item()):
                    nz = torch.nonzero(hm2, as_tuple=False).squeeze(1)[:8].tolist()
                    w_sz = s2_m.shape[1]
                    for fidx in nz:
                        ri, ci = divmod(fidx, w_sz)
                        b1v = int(b_c[ri].item())
                        s2v = int(s2_m[ri, ci].item())
                        rv = int(rems[ri, ci].item())
                        t_s2 = self.reconstruct_s2(s2v)
                        t_r = self.reconstruct_s2(rv)
                        if t_s2 is not None and t_r is not None:
                            b1_tr = ("op", "+", t_s2, t_r) if b1v > s2v else ("op", "-", t_s2, t_r)
                            _try(self._wrap_b1_to_T(b1v, b1_tr, T), "B1±S2∩S2")
                if best_cost >= 7:
                    hm3 = self._probe(flat_r, self.tS3, self.m3) & flat_ok
                    if bool(hm3.any().item()):
                        nz = torch.nonzero(hm3, as_tuple=False).squeeze(1)[:12].tolist()
                        w_sz = s2_m.shape[1]
                        for fidx in nz:
                            ri, ci = divmod(fidx, w_sz)
                            b1v = int(b_c[ri].item())
                            s2v = int(s2_m[ri, ci].item())
                            rv = int(rems[ri, ci].item())
                            t_s2 = self.reconstruct_s2(s2v)
                            t_r = self.reconstruct_s3(rv)
                            if t_s2 is not None and t_r is not None:
                                b1_tr = ("op", "+", t_s2, t_r) if b1v > s2v else ("op", "-", t_s2, t_r)
                                _try(self._wrap_b1_to_T(b1v, b1_tr, T), "B1±S2∩S3")
                if best is not None and best[0] <= 6:
                    return best
                if best is not None and best[0] <= 7 and best[1] < 260:
                    return best

        # 7. B2 +- nearest-S2 ∩ S2 (7 ops on 60b, S3-free!)
        if best_cost >= 7 and b2_s2_win > 0 and nS2 > 0 and nB2 > 0:
            half_w2 = b2_s2_win // 2
            ix2 = torch.searchsorted(S2, B2)
            offs2 = torch.arange(-half_w2, half_w2, dtype=torch.int64, device=self.device).unsqueeze(0)
            hits_done = 0
            for st in range(0, nB2, 24_000):
                b_c = B2[st : st + 24_000]
                i_c = (ix2[st : st + 24_000].unsqueeze(1) + offs2).clamp(0, nS2 - 1)
                s2_m = S2[i_c]
                rems = (b_c.unsqueeze(1) - s2_m).abs()
                flat_r = rems.reshape(-1)
                hm2 = self._probe(flat_r, self.tS2, self.m2) & (flat_r >= 1)
                if bool(hm2.any().item()):
                    nz = torch.nonzero(hm2, as_tuple=False).squeeze(1)[:10].tolist()
                    w_sz = s2_m.shape[1]
                    for fidx in nz:
                        ri, ci = divmod(fidx, w_sz)
                        b2v = int(b_c[ri].item())
                        s2v = int(s2_m[ri, ci].item())
                        rv = int(rems[ri, ci].item())
                        t_s2 = self.reconstruct_s2(s2v)
                        t_r = self.reconstruct_s2(rv)
                        if t_s2 is not None and t_r is not None:
                            b2_tr = ("op", "+", t_s2, t_r) if b2v > s2v else ("op", "-", t_s2, t_r)
                            _try(self._wrap_b2_to_T(b2v, b2_tr, B1, T), "B2±S2∩S2")
                            hits_done += 1
                    if hits_done >= 8 and best is not None and best[0] <= 7:
                        break

        return best


# ---------------------------------------------------------------------------
# Phase 6A Constructive + Lane-Guarded Q4 Unlock + Batch/Trunk LNS Solver
# ---------------------------------------------------------------------------

def solve_phase6_gpu_mitm(
    puzzle: Puzzle,
    *,
    init_dag: SSADag | None = None,
    init_base_size: int | None = None,
    seed: int = 7,
    log_m_s3: int = 29,
    run_trunk_polish: bool = True,
    verbose: bool = False,
) -> list[Instruction] | None:
    """Two-Pass Fast-First Exhaustive GPU B1..B4_div + Lane-Guarded 4A Q4-Unlock + Batch/Trunk LNS.

    Falls back gracefully to None if CUDA is unavailable or puzzle exceeds int64 safe limit.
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
        dag = reorder_dag_low_pressure(init_dag)
        base_map = {nd.val: i for i, nd in enumerate(dag.nodes) if 1 <= nd.val <= 20_000}
        if len(base_map) < 2:
            base_map = {dag.nodes[i].val: i for i in range(dag.n_starts)}
    else:
        dag = SSADag(puzzle)
        base_map = build_ssa_dictionary(
            dag,
            min(init_base_size, hw_regs - 4),
            n_small=min(init_base_size, 10),
            seed=seed,
        )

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
            rnd += 1
            if rnd > 1 and rnd % 4 == 0:
                dag = reorder_dag_low_pressure(dag)

            n_cur = len(dag.nodes)
            lu_cur, pres_cur, _ = dag_liveness(dag)
            frac_left = len(pending) / max(1, n_tot)
            # Unlock 4A reg_cap in Q4 ONLY with joint-leaf exact_new_peak <= hw_regs guard!
            rcap_4a = min(hw_regs - 1, 47) if frac_left <= 0.30 else min(hw_regs - 3, 45)
            rcap_gpu = hw_regs if frac_left <= 0.45 else min(hw_regs - 1, 47)

            tbl = build_tables_4a(dag, rcap_4a)
            V, V_nids, V_pen, ec, eop, ea, eb, ep, sv, se, sc, sp, s1v, s1e, bl, bl01, hk, hi, dv, mv, md = tbl

            def _4a_lane_ok(mode: str, pay: Any) -> bool:
                if rcap_4a <= hw_regs - 3:
                    return True
                leaves = collect_4a_choice_leaves(mode, pay, V_nids, ec, eop, ea, eb)
                npk, _ = exact_new_peak(lu_cur, pres_cur, list(leaves), n_cur, temp_regs=1)
                return npk <= hw_regs

            # 1. Exact Lane-Guarded 4A evaluation across pending targets
            best_choice: tuple[int, int, int, str, Any] | None = None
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
                    if best_choice is None or (bc_b, bp_b) < (best_choice[0], best_choice[1]):
                        best_choice = (bc_b, bp_b, t, "4a_bm", rb)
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
                        and (best_choice is None or (bc_u, bp_u) < (best_choice[0], best_choice[1]))
                    ):
                        best_choice = (bc_u, bp_u, t, "4a_us", ru)

            # Fallback to conservative reg_cap=45 if Q4 lane-guard rejected all 4A choices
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
                        if best_choice is None or (bc_b, bp_b) < (best_choice[0], best_choice[1]):
                            best_choice = (bc_b, bp_b, t, "4a_bm", rb)

            # 2. Exhaustive GPU Oracle (Two-Pass Fast-First!)
            if n_cur >= 35 and (best_choice is None or best_choice[0] >= 4):
                need_gpu = (
                    (ora is None)
                    or (n_cur < 100 and n_cur - last_gpu_n >= 14)
                    or (n_cur - last_gpu_n >= 22)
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
                in_q4 = frac_left <= 0.28
                # PASS A (fast scan across all pending for ideal_goal — preserve low leaf-pressure in Q1-Q3!)
                if best_choice is None or best_choice[0] > ideal_goal:
                    for t in pending:
                        gres = ora.search_target(
                            t, dag, lu_cur, pres_cur,
                            reg_cap=rcap_gpu,
                            cost_cap=ideal_goal,
                            run_b3_add=False,
                            run_b4_div=False,
                            b1_s2_win=4096 if mb >= 54 else 0,
                            b2_s2_win=0,
                            t_s2_win=32_768 if in_q4 else 0,
                            run_divmod=in_q4,
                            divmod_s2_cap=0,
                            run_fac_mitm=False,
                        )
                        if gres is not None:
                            gd, gp, gtr, gtag = gres
                            if best_choice is None or (gd, gp) < (best_choice[0], best_choice[1]):
                                best_choice = (gd, gp, t, gtag, gtr)

                # PASS B (deep scan for ideal_goal + 1 only if Pass A didn't hit ideal_goal)
                if best_choice is None or best_choice[0] > ideal_goal:
                    deep_cap = min(best_choice[0] if best_choice is not None else 8, ideal_goal + 1)
                    if deep_cap <= (best_choice[0] if best_choice is not None else 99):
                        g_hits = 0
                        ranked.sort()
                        cand_b = [t for _, _, t in ranked[: min(len(pending), 14)]] if ranked else pending[:14]
                        for t in cand_b:
                            cur_cap = min(best_choice[0] if best_choice is not None else 8, deep_cap)
                            gres = ora.search_target(
                                t, dag, lu_cur, pres_cur,
                                reg_cap=rcap_gpu,
                                cost_cap=cur_cap,
                                run_b3_add=(mb <= 53),
                                run_b4_div=(in_q4 and mb >= 54 and cur_cap >= 7),
                                b1_s2_win=6144 if mb >= 54 else 2048,
                                b2_s2_win=24 if mb >= 54 else 0,
                                t_s2_win=65_536 if in_q4 else 0,
                                run_divmod=in_q4,
                                divmod_s2_cap=(1_200_000 if in_q4 else 0),
                                run_fac_mitm=False,
                                fac_v_limit=40,
                            )
                            if gres is not None:
                                gd, gp, gtr, gtag = gres
                                if best_choice is None or gd < best_choice[0] or (gd == best_choice[0] and gp < best_choice[1]):
                                    best_choice = (gd, gp, t, gtag, gtr)
                                    g_hits = 1
                                elif gd == best_choice[0]:
                                    g_hits += 1
                                if best_choice[0] <= ideal_goal or (g_hits >= 2 and best_choice[1] < 240):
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
                    f"    [6A] rnd {rnd:2d}/{n_tot} tot={dag.op_count():3d} |V|={len(V):3d} t={time.perf_counter()-t0:.1f}s",
                    flush=True,
                )

        # Post-Pass 1: Batch-Excluded Top-12 Exhaustive GPU Rip-Up LNS
        dag = reorder_dag_low_pressure(dag.prune_to_targets())
        all_t = set(remaining)
        for _lp in range(1):
            cur_ops = dag.op_count()
            t_excl = sorted([(cur_ops - reachable_op_count(dag, all_t - {tv}), tv) for tv in all_t], reverse=True)
            batch = [tv for fr, tv in t_excl[:12] if fr >= 4]
            if not batch:
                break
            safe_dag = reorder_dag_low_pressure(prune_dag_excluding(dag, all_t - set(batch)))
            elig_s, _, _ = get_eligible_lane_aware(safe_dag, reg_cap=hw_regs, max_v=260)
            if ora is not None:
                ora.free()
            ora = ExhaustiveGpuMitmOracle6A(elig_s, vlim, mb, max_s2=20_000_000, log_m_s3=log_m_s3)
            imp = False
            for tv in batch:
                cur_ops = dag.op_count()
                dag_wo = reorder_dag_low_pressure(prune_dag_excluding(dag, all_t - {tv}))
                budget = cur_ops - dag_wo.op_count()
                if budget <= 3 or tv in dag_wo.val_to_node:
                    continue
                lu_w, pres_w, _ = dag_liveness(dag_wo)
                gres = ora.search_target(
                    tv, dag_wo, lu_w, pres_w,
                    reg_cap=hw_regs,
                    cost_cap=budget - 1,
                    run_b3_add=(mb <= 53),
                    run_b4_div=(mb >= 54),
                    b1_s2_win=12288 if mb >= 54 else 4096,
                    b2_s2_win=48 if mb >= 54 else 16,
                    t_s2_win=131_072,
                    run_divmod=True,
                    divmod_s2_cap=2_500_000,
                    run_fac_mitm=(budget >= 5),
                    fac_v_limit=48,
                    run_b1_s1=(budget >= 6 and mb <= 56),
                    run_muladd=(budget >= 6),
                    muladd_s1s2_win=64,
                    muladd_s2s2_win=4 if budget >= 8 else 0,
                )
                if gres is not None and gres[0] < budget:
                    ora.emit_tree(dag_wo, gres[2])
                    cand = dag_wo.prune_to_targets()
                    if cand.op_count() < cur_ops and all(x in cand.val_to_node for x in all_t):
                        dag = reorder_dag_low_pressure(cand)
                        imp = True
            if not imp:
                break
    finally:
        if ora is not None:
            ora.free()

    dag = reorder_dag_low_pressure(dag.prune_to_targets())
    prog = compile_best_ssa(puzzle, dag)
    if prog is None or not verify_program(puzzle, prog).valid:
        return None

    # Post-Pass 2: Fast Phase 5B Acyclic Safe(u) Trunk & Cluster LNS
    if run_trunk_polish:
        prog2, _ = gpu_s3_polish_program(puzzle, prog, cluster_budget=4.0, trunk_budget=5.0)
        if prog2 is not None and len(prog2) < len(prog) and verify_program(puzzle, prog2).valid:
            prog = prog2
    return prog


# ---------------------------------------------------------------------------
# Phase 6B Iterative Tail-Peeling + Batch-Excluded Exhaustive GPU LNS
# ---------------------------------------------------------------------------

def iterative_tail_peel_gpu_6b(
    puzzle: Puzzle,
    init_prog: Sequence[Instruction],
    *,
    min_excl: int = 5,
    max_peel: int = 20,
    log_m_s3: int = 30,
) -> list[Instruction]:
    """Iteratively unzip expensive random tail targets off an existing structured DAG,
    then rebuild the unzipped tail via Phase 6 Exhaustive GPU MITM + Trunk LNS.
    Strictly monotonic: returns init_prog unchanged if no valid strict improvement is found.
    """
    best_prog = list(init_prog)
    if not cuda_available() or not puzzle.remaining_targets or puzzle.value_limit > _INT64_SAFE_LIMIT:
        return best_prog

    dag = reorder_dag_low_pressure(prog_to_dag(puzzle, best_prog).prune_to_targets())
    all_t = set(puzzle.remaining_targets)
    work = dag
    ripped: set[int] = set()
    for _ in range(max_peel):
        rem_in = all_t - ripped
        if len(rem_in) <= 4:
            break
        c_ops = work.op_count()
        ex = sorted([(c_ops - reachable_op_count(work, rem_in - {tv}), tv) for tv in rem_in], reverse=True)
        if not ex or ex[0][0] < min_excl:
            break
        ripped.add(ex[0][1])
        work = reorder_dag_low_pressure(prune_dag_excluding(work, all_t - ripped))

    if len(ripped) >= 2:
        cand = solve_phase6_gpu_mitm(
            puzzle,
            init_dag=work,
            log_m_s3=log_m_s3,
            run_trunk_polish=True,
        )
        if cand is not None and len(cand) < len(best_prog) and verify_program(puzzle, cand).valid:
            best_prog = cand

    return best_prog


def batch_cone_lns_gpu_6b(
    puzzle: Puzzle,
    init_prog: Sequence[Instruction],
    *,
    log_m_s3: int = 30,
    time_budget: float = 20.0,
) -> list[Instruction]:
    """Fast Batch-Excluded Exhaustive GPU B1..B4_div + Coupled-Cone Dep(u) LNS polish."""
    best_prog = list(init_prog)
    if not cuda_available() or not puzzle.remaining_targets or puzzle.value_limit > _INT64_SAFE_LIMIT:
        return best_prog

    t0 = time.perf_counter()
    vlim = puzzle.value_limit
    all_t = set(puzzle.remaining_targets)
    mb = max(t.bit_length() for t in all_t)
    hw_regs = puzzle.registers
    dag = reorder_dag_low_pressure(prog_to_dag(puzzle, best_prog).prune_to_targets())

    def _commit(cand_dag: SSADag) -> bool:
        nonlocal dag, best_prog
        cand_dag = reorder_dag_low_pressure(cand_dag.prune_to_targets())
        if cand_dag.op_count() >= len(best_prog):
            return False
        if not all(t in cand_dag.val_to_node for t in all_t):
            return False
        prog = compile_best_ssa(puzzle, cand_dag)
        if prog is not None and len(prog) < len(best_prog) and verify_program(puzzle, prog).valid:
            best_prog = prog
            dag = cand_dag
            return True
        return False

    # Pass 1: Batch-Excluded Top-12 Single-Target Exhaustive GPU Rip-Up
    for _lp in range(2):
        if time.perf_counter() - t0 > time_budget * 0.55:
            break
        cur_ops = dag.op_count()
        t_excl = sorted([(cur_ops - reachable_op_count(dag, all_t - {tv}), tv) for tv in all_t], reverse=True)
        batch = [tv for fr, tv in t_excl[:12] if fr >= 3]
        if not batch:
            break
        safe_dag = reorder_dag_low_pressure(prune_dag_excluding(dag, all_t - set(batch)))
        elig_s, _, _ = get_eligible_lane_aware(safe_dag, reg_cap=hw_regs, max_v=260)
        ora = ExhaustiveGpuMitmOracle6A(elig_s, vlim, mb, max_s2=20_000_000, log_m_s3=log_m_s3)
        imp = False
        try:
            for tv in batch:
                if time.perf_counter() - t0 > time_budget * 0.55:
                    break
                cur_ops = dag.op_count()
                dag_wo = reorder_dag_low_pressure(prune_dag_excluding(dag, all_t - {tv}))
                budget = cur_ops - dag_wo.op_count()
                if budget <= 2 or tv in dag_wo.val_to_node:
                    continue
                lu_w, pres_w, _ = dag_liveness(dag_wo)
                gres = ora.search_target(
                    tv, dag_wo, lu_w, pres_w,
                    reg_cap=hw_regs,
                    cost_cap=budget - 1,
                    run_b3_add=(mb <= 53),
                    run_b4_div=(mb >= 54),
                    b1_s2_win=12288 if mb >= 54 else 4096,
                    b2_s2_win=48 if mb >= 54 else 16,
                    t_s2_win=131_072,
                    run_divmod=True,
                    divmod_s2_cap=2_500_000,
                    run_fac_mitm=(budget >= 5),
                    fac_v_limit=48,
                    run_b1_s1=(budget >= 6 and mb <= 56),
                    run_muladd=(budget >= 6),
                    muladd_s1s2_win=64,
                    muladd_s2s2_win=4 if budget >= 8 else 0,
                )
                if gres is not None and gres[0] < budget:
                    ora.emit_tree(dag_wo, gres[2])
                    if _commit(dag_wo):
                        imp = True
        finally:
            ora.free()
        if not imp:
            break

    # Pass 2: Coupled-Cone Dep(u) (2..5 targets) Rip-Up & Rebuild!
    p2_deadline = time_budget * 0.80 if time_budget >= 8.0 else time_budget
    tried: set[frozenset[int]] = set()
    for _cit in range(4):
        if time.perf_counter() - t0 > p2_deadline:
            break
        cur_ops = dag.op_count()
        n_nodes = len(dag.nodes)
        deps: list[set[int]] = [set() for _ in range(n_nodes)]
        for u in range(n_nodes - 1, -1, -1):
            nd = dag.nodes[u]
            if nd.val in all_t:
                deps[u].add(nd.val)
            if nd.op is not None:
                deps[nd.src1].update(deps[u])
                deps[nd.src2].update(deps[u])
        cands: list[tuple[float, int, frozenset[int]]] = []
        seen_c: set[frozenset[int]] = set()
        for u, nd in enumerate(dag.nodes):
            if nd.op is None:
                continue
            dset = deps[u]
            k = len(dset)
            if 2 <= k <= 5:
                fs = frozenset(dset)
                if fs not in seen_c and fs not in tried:
                    seen_c.add(fs)
                    freed = cur_ops - reachable_op_count(dag, all_t - dset)
                    if freed >= k * 3 + 2:
                        cands.append((freed / k, freed, fs))
        if not cands:
            break
        cands.sort(reverse=True)
        _, freed_b, cluster = cands[0]
        tried.add(cluster)

        work = reorder_dag_low_pressure(prune_dag_excluding(dag, all_t - set(cluster)))
        base_ops = work.op_count()
        rem_c = [t for t in sorted(cluster) if t not in work.val_to_node]
        if not rem_c:
            continue
        elig_w, _, _ = get_eligible_lane_aware(work, reg_cap=hw_regs, max_v=260)
        ora = ExhaustiveGpuMitmOracle6A(elig_w, vlim, mb, max_s2=20_000_000, log_m_s3=log_m_s3)
        ok_all = True
        step_idx = 0
        try:
            while rem_c:
                if time.perf_counter() - t0 > p2_deadline + 3.0:
                    ok_all = False
                    break
                spent = work.op_count() - base_ops
                rem_b = (freed_b - 1) - spent
                if rem_b < len(rem_c):
                    ok_all = False
                    break
                work = reorder_dag_low_pressure(work)
                lu_w, pres_w, _ = dag_liveness(work)
                n_w = len(work.nodes)
                best_step: tuple[int, int, int, str, Any] | None = None
                per_cap = min(rem_b - (len(rem_c) - 1), 10)

                # After emitting the first cluster target, run fast CPU 4A beam on the UPDATED `work`
                # so subsequent targets in the coupled cone can immediately share newly created nodes!
                bm_tbl = None
                if step_idx > 0:
                    elig_4 = get_eligible_4a(work, reg_cap=min(hw_regs - 1, 47))
                    if len(elig_4) >= 2:
                        V4, V4_nids, V4_pen, core4 = pick_v_and_core_interleaved(elig_4, max_v=260, n_core=56)
                        _, ec4, eop4, ea4, eb4, ep4, sv4, se4, sc4, sp4, bl4, hk4, hi4 = build_unified_S(
                            V4, V4_pen, core4, np.int64(vlim), max_s=220_000
                        )
                        m1_4 = sc4 == 1
                        s1v4, s1e4 = sv4[m1_4], se4[m1_4]
                        dv4, mv4, md4 = build_mod_matrix(V4, np.int64(10**11))
                        bm_tbl = (V4, V4_nids, V4_pen, ec4, eop4, ea4, eb4, ep4, sv4, se4, sc4, sp4, s1v4, s1e4, bl4, hk4, hi4, dv4, mv4, md4)
                        for tv in rem_c:
                            cur_c = best_step[0] if best_step is not None else per_cap
                            rb = backward_beam_mitm_4a(
                                np.int64(tv), V4, V4_pen, dv4, mv4, md4, ec4, ep4, sv4, se4, sc4, sp4,
                                s1v4, s1e4, bl4, hk4, hi4, np.int64(vlim), min(cur_c, 10), 72, True, True, True,
                            )
                            bc_b, bp_b = int(rb[0]), int(rb[1])
                            if int(rb[2]) != -1 and bc_b <= cur_c:
                                leaves_b = collect_4a_choice_leaves("4a_bm", rb, V4_nids, ec4, eop4, ea4, eb4)
                                npk_b, _ = exact_new_peak(lu_w, pres_w, list(leaves_b), n_w, temp_regs=1)
                                if npk_b <= hw_regs and (best_step is None or (bc_b, bp_b) < (best_step[0], best_step[1])):
                                    best_step = (bc_b, bp_b, tv, "4a_bm", rb)

                for tv in rem_c:
                    cur_c = best_step[0] if best_step is not None else per_cap
                    if cur_c <= 1:
                        break
                    gres = ora.search_target(
                        tv, work, lu_w, pres_w,
                        reg_cap=hw_regs,
                        cost_cap=cur_c,
                        run_b3_add=(mb <= 53),
                        run_b4_div=(mb >= 54),
                        b1_s2_win=8192 if mb >= 54 else 4096,
                        b2_s2_win=32 if mb >= 54 else 16,
                        t_s2_win=131_072,
                        run_divmod=True,
                        divmod_s2_cap=2_000_000,
                        run_fac_mitm=False,
                        fac_v_limit=32,
                        run_b1_s1=(cur_c >= 5 and mb <= 56),
                        run_muladd=(cur_c >= 5),
                        muladd_s1s2_win=48 if cur_c >= 6 else 0,
                        muladd_s2s2_win=4 if cur_c >= 7 else 0,
                    )
                    if gres is not None and (best_step is None or (gres[0], gres[1]) < (best_step[0], best_step[1])):
                        best_step = (gres[0], gres[1], tv, "gpu", gres[2])
                if best_step is None:
                    ok_all = False
                    break
                if best_step[3] == "4a_bm":
                    assert bm_tbl is not None
                    _, V4_nids, _, ec4, eop4, ea4, eb4 = bm_tbl[:7]
                    _, _, leaf_eid, term_op, term_arg, end_nid, r_par, r_kind, r_a, r_b, r_c, _, _ = best_step[4]
                    emit_beam_plan_4a(
                        work, int(leaf_eid), int(term_op), int(term_arg), int(end_nid),
                        r_par, r_kind, r_a, r_b, r_c, V4_nids, ec4, eop4, ea4, eb4,
                    )
                else:
                    ora.emit_tree(work, best_step[4])
                step_idx += 1
                rem_c = [t for t in rem_c if t not in work.val_to_node]
        finally:
            ora.free()
        if ok_all:
            _commit(work)

    # Pass 2B: Multi-Node Chain Safe(v) Acyclic Trunk Compression (re-synthesizes internal chains freed >= 2!)
    # Dedicated non-starved sub-budget so Pass 2's +3s grace window and ora_tr build cannot starve Pass 2B.
    if time_budget >= 3.0:
        cap_2b = max(2.5, min(6.0, time_budget * 0.30))
        dag = reorder_dag_low_pressure(dag.prune_to_targets())
        n_nodes = len(dag.nodes)
        children: list[list[int]] = [[] for _ in range(n_nodes)]
        for idx_n in range(dag.n_starts, n_nodes):
            nd = dag.nodes[idx_n]
            children[nd.src1].append(idx_n)
            if nd.src2 != nd.src1:
                children[nd.src2].append(idx_n)

        # Find non-target internal nodes v with exclusive ancestor chains of >= 3 ops
        chain_cands: list[tuple[int, int]] = []
        for v_id in range(dag.n_starts, n_nodes):
            nd = dag.nodes[v_id]
            if nd.val in all_t or not children[v_id]:
                continue
            # Descendants of v_id (strictly unsafe as inputs to v_id!)
            desc: set[int] = {v_id}
            stack = [v_id]
            while stack:
                cur_x = stack.pop()
                for ch_x in children[cur_x]:
                    if ch_x not in desc:
                        desc.add(ch_x)
                        stack.append(ch_x)
            # Nodes still required by all_t \ desc (plus non-desc inputs of desc)
            # An ancestor a < v_id is exclusive to v_id if every path from a to any target passes through v_id
            req_outside: set[int] = set()
            q_out = [i for i in range(n_nodes) if i not in desc and dag.nodes[i].val in all_t]
            for d_id in desc:
                if d_id == v_id:
                    continue
                dnd = dag.nodes[d_id]
                if dnd.src1 not in desc:
                    q_out.append(dnd.src1)
                if dnd.src2 not in desc:
                    q_out.append(dnd.src2)
            for s_id in q_out:
                if s_id not in req_outside:
                    req_outside.add(s_id)
            stk2 = list(req_outside)
            while stk2:
                cx = stk2.pop()
                cnd = dag.nodes[cx]
                if cnd.op is not None:
                    for src_x in (cnd.src1, cnd.src2):
                        if src_x not in req_outside and src_x not in desc:
                            req_outside.add(src_x)
                            stk2.append(src_x)
            # Exclusive ops freed if v_id is rebuilt from safe_set = req_outside U starts!
            safe_set = req_outside | set(range(dag.n_starts))
            excl_v = [i for i in range(dag.n_starts, n_nodes) if i not in desc and i not in safe_set]
            freed_v = 1 + len(excl_v)
            if freed_v >= 2:
                chain_cands.append((freed_v, dag.nodes[v_id].val))

        if chain_cands:
            chain_cands.sort(reverse=True)
            elig_all, _, _ = get_eligible_lane_aware(dag, reg_cap=hw_regs, max_v=260)
            ora_tr = ExhaustiveGpuMitmOracle6A(elig_all, vlim, mb, max_s2=12_000_000, log_m_s3=min(log_m_s3, 28))
            t0_2b = time.perf_counter()
            commits_2b = 0
            try:
                for freed_v, v_val in chain_cands[:24]:
                    if time.perf_counter() - t0_2b > cap_2b or commits_2b >= 3:
                        break
                    v_id = dag.val_to_node.get(v_val)
                    if v_id is None or v_id < dag.n_starts or v_val in all_t:
                        continue
                    # Recompute exact desc and safe_vals on current dag
                    n_cur = len(dag.nodes)
                    ch_cur: list[list[int]] = [[] for _ in range(n_cur)]
                    for idx_n in range(dag.n_starts, n_cur):
                        nd_c = dag.nodes[idx_n]
                        ch_cur[nd_c.src1].append(idx_n)
                        if nd_c.src2 != nd_c.src1:
                            ch_cur[nd_c.src2].append(idx_n)
                    desc_c: set[int] = {v_id}
                    stk = [v_id]
                    while stk:
                        cx = stk.pop()
                        for ch_x in ch_cur[cx]:
                            if ch_x not in desc_c:
                                desc_c.add(ch_x)
                                stk.append(ch_x)
                    req_out: set[int] = set(range(dag.n_starts))
                    stk2 = [i for i in range(n_cur) if i not in desc_c and dag.nodes[i].val in all_t]
                    for d_id in desc_c:
                        if d_id != v_id:
                            dnd = dag.nodes[d_id]
                            if dnd.src1 not in desc_c:
                                stk2.append(dnd.src1)
                            if dnd.src2 not in desc_c:
                                stk2.append(dnd.src2)
                    req_out.update(stk2)
                    while stk2:
                        cx = stk2.pop()
                        cnd = dag.nodes[cx]
                        if cnd.op is not None:
                            for sx in (cnd.src1, cnd.src2):
                                if sx not in req_out and sx not in desc_c:
                                    req_out.add(sx)
                                    stk2.append(sx)
                    excl_c = [i for i in range(dag.n_starts, n_cur) if i not in desc_c and i not in req_out]
                    real_freed = 1 + len(excl_c)
                    if real_freed < 2:
                        continue
                    # Build a safe prefix DAG containing ONLY req_out nodes
                    safe_dag = SSADag(puzzle)
                    old_to_new: dict[int, int] = {i: i for i in range(dag.n_starts)}
                    for i in range(dag.n_starts, n_cur):
                        if i in req_out:
                            nd_i = dag.nodes[i]
                            old_to_new[i] = safe_dag.add_op(nd_i.op, old_to_new[nd_i.src1], old_to_new[nd_i.src2])  # type: ignore[arg-type]
                    lu_s, pres_s, _ = dag_liveness(safe_dag)
                    cc_2b = min(real_freed - 1, 5)
                    gres = ora_tr.search_target(
                        v_val,
                        safe_dag,
                        lu_s,
                        pres_s,
                        reg_cap=hw_regs,
                        cost_cap=cc_2b,
                        run_b3_add=(cc_2b >= 4 and mb <= 53),
                        run_b4_div=False,
                        b1_s2_win=(2048 if cc_2b >= 5 else 0),
                        b2_s2_win=0,
                        t_s2_win=(32_768 if cc_2b >= 4 else 0),
                        run_divmod=(cc_2b >= 4),
                        divmod_s2_cap=0,
                        run_fac_mitm=False,
                        run_muladd=(cc_2b >= 5),
                        muladd_s1s2_win=32,
                        muladd_s2s2_win=0,
                    )
                    if gres is not None and gres[0] < real_freed:
                        new_v_nid = ora_tr.emit_tree(safe_dag, gres[2])
                        old_to_new[v_id] = new_v_nid
                        # Re-emit descendants of v_id in topological order
                        ok_re = True
                        for i in range(dag.n_starts, n_cur):
                            if i in desc_c and i != v_id:
                                nd_i = dag.nodes[i]
                                if nd_i.src1 not in old_to_new or nd_i.src2 not in old_to_new:
                                    ok_re = False
                                    break
                                old_to_new[i] = safe_dag.add_op(
                                    nd_i.op, old_to_new[nd_i.src1], old_to_new[nd_i.src2]  # type: ignore[arg-type]
                                )
                        if ok_re and _commit(safe_dag):
                            commits_2b += 1
            finally:
                ora_tr.free()

    # Pass 3: Fast Acyclic Shared-Trunk Safe(u) Compression
    if time_budget >= 8.0:
        rem_t = max(2.0, min(9.0, (time_budget + 4.0) - (time.perf_counter() - t0)))
        prog2, _ = gpu_s3_polish_program(
            puzzle, best_prog, cluster_budget=rem_t * 0.4, trunk_budget=rem_t * 0.6
        )
        if prog2 is not None and len(prog2) < len(best_prog) and verify_program(puzzle, prog2).valid:
            best_prog = prog2

    return best_prog


# ---------------------------------------------------------------------------
# Sweep CLI
# ---------------------------------------------------------------------------

def run_phase6_gpu_sweep(
    puzzles_csv: Path,
    store_dir: Path,
    *,
    mode: str = "constructive",
    family: str = "independent",
    min_bits: int = 38,
    max_bits: int = 64,
    only_ids: set[str] | None = None,
    start_idx: int = 0,
    limit: int = 0,
    seeds: Sequence[int] = (7,),
    log_m_s3: int = 30,
    time_budget: float = 18.0,
    min_excl: int = 5,
    max_peel: int = 20,
    solver_tag: str | None = None,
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

    # Sort hardest / highest-step puzzles first for maximum early ROI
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
        f"[phase6_gpu] mode={mode} family={family} bits=[{min_bits}..{max_bits}] "
        f"n={len(selected)} seeds={list(seeds)} log_m_s3={log_m_s3}",
        flush=True,
    )

    t_all = time.perf_counter()
    improved = 0
    saved = 0

    for idx, p in enumerate(selected, 1):
        rec = store.get(p.id)
        old_s = rec.steps if rec is not None else 10**9
        t_p = time.perf_counter()
        best_p: list[Instruction] | None = None
        tag = f"phase6_{mode}"

        if mode == "constructive":
            for sd in seeds:
                cand = solve_phase6_gpu_mitm(p, seed=sd, log_m_s3=log_m_s3, run_trunk_polish=True)
                if cand is not None and (best_p is None or len(cand) < len(best_p)):
                    best_p = cand
                    tag = f"phase6a_gpu_b3_s{sd}"
        elif mode == "tail_peel":
            if rec is not None:
                best_p = iterative_tail_peel_gpu_6b(
                    p, rec.program, min_excl=min_excl, max_peel=max_peel, log_m_s3=log_m_s3
                )
                tag = solver_tag or "phase6b_tail_peel"
        elif mode == "cone_lns":
            if rec is not None:
                best_p = batch_cone_lns_gpu_6b(p, rec.program, log_m_s3=log_m_s3, time_budget=time_budget)
                tag = solver_tag or "phase6b_cone_lns"
        else:
            raise ValueError(f"Unknown mode: {mode}")

        dt = time.perf_counter() - t_p
        if best_p is not None and len(best_p) < old_s:
            ur = store.update(p, best_p, solver=tag)
            if ur.status in ("improved", "added"):
                d = (old_s - len(best_p)) if old_s < 10**8 else 0
                improved += 1
                saved += d
                print(
                    f"[{idx:4d}/{len(selected)}] {p.id}: {old_s:3d} -> {len(best_p):3d} (-{d:2d}) "
                    f"| {dt:4.1f}s | {tag} | cum=-{saved}",
                    flush=True,
                )
                continue
        if idx % 10 == 0 or idx == len(selected):
            el = time.perf_counter() - t_all
            rate = idx / max(el, 1e-6)
            eta = (len(selected) - idx) / max(rate, 1e-6)
            print(
                f"[{idx:4d}/{len(selected)}] progress | imp={improved} cum_saved=-{saved} "
                f"| elapsed={el:.0f}s eta={eta:.0f}s",
                flush=True,
            )

    new_total = int(store.summary(all_puzzles)["total_steps"])
    print(
        f"[phase6_gpu] DONE mode={mode} in {time.perf_counter()-t_all:.1f}s | "
        f"improved={improved}/{len(selected)} saved=-{saved} | NEW TOTAL={new_total:,}",
        flush=True,
    )
    return {"improved": improved, "saved": saved, "total_steps": new_total}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Phase 6A/6B Exhaustive GPU B1..B4_div MITM & Tail-Peel Solver")
    ap.add_argument("--puzzles", type=Path, default=Path("data/puzzles.csv"))
    ap.add_argument("--store", type=Path, default=Path("best_solutions/scored"))
    ap.add_argument("--mode", type=str, default="constructive", choices=["constructive", "tail_peel", "cone_lns"])
    ap.add_argument("--family", type=str, default="independent")
    ap.add_argument("--min-bits", type=int, default=38)
    ap.add_argument("--max-bits", type=int, default=64)
    ap.add_argument("--only", type=str, default=None)
    ap.add_argument("--start-idx", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seeds", type=str, default="7")
    ap.add_argument("--log-m-s3", type=int, default=29)
    ap.add_argument("--time-budget", type=float, default=18.0)
    ap.add_argument("--min-excl", type=int, default=5)
    ap.add_argument("--max-peel", type=int, default=20)
    ap.add_argument("--solver-tag", type=str, default=None)
    args = ap.parse_args(argv)
    only_set = {x.strip() for x in args.only.split(",") if x.strip()} if args.only else None
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    run_phase6_gpu_sweep(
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
        log_m_s3=args.log_m_s3,
        time_budget=args.time_budget,
        min_excl=args.min_excl,
        max_peel=args.max_peel,
        solver_tag=args.solver_tag,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
