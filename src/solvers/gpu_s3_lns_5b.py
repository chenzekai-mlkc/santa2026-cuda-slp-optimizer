from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Sequence

import numpy as np

try:
    import torch

    _TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - CPU-only fallback
    torch = None  # type: ignore[assignment]
    _TORCH_AVAILABLE = False

from ..eda import extract_features
from ..models import Instruction, Puzzle, load_puzzles
from ..store import SolutionStore
from ..verifier import verify_program
from .beam_mitm_4a import (
    get_eligible_4a,
    reorder_dag_low_pressure,
    solve_beam_mitm_4a,
    warmup_numba_4a,
)
from .dag_2b import build_ssa_dictionary
from .numba_gated_3b import (
    _INT64_SAFE_LIMIT,
    compile_best_ssa,
    prune_dag_excluding,
    reachable_op_count,
)
from .ssa_dag import SSADag


def cuda_available() -> bool:
    """Return True iff PyTorch with an active CUDA GPU is available."""
    return bool(_TORCH_AVAILABLE and torch is not None and torch.cuda.is_available())


def prog_to_dag(puzzle: Puzzle, prog: Sequence[Instruction]) -> SSADag:
    """Lift a verified 48-register program back into an SSADag preserving exact value lineage."""
    dag = SSADag(puzzle)
    regs: list[int | None] = [None] * puzzle.registers
    for i in range(len(puzzle.starting_values)):
        regs[i] = i
    for op, i, j, d in prog:
        si = regs[i]
        sj = regs[j]
        assert si is not None and sj is not None
        nid = dag.add_op(op, si, sj)
        regs[d] = nid
    return dag


def _lookup_mask(arr: Any, q: Any) -> Any:
    n = int(arr.numel())
    if q.numel() == 0 or n == 0:
        return torch.zeros(q.numel(), dtype=torch.bool, device=arr.device)
    idx = torch.searchsorted(arr, q)
    ok = idx < n
    idx_c = idx.clamp(max=n - 1)
    return ok & (arr[idx_c] == q)


def _lookup_hits_vals(arr: Any, q: Any, limit: int = 8) -> list[int]:
    m = _lookup_mask(arr, q)
    if not bool(m.any().item()):
        return []
    pos = torch.nonzero(m, as_tuple=False).squeeze(1)[:limit]
    return [int(v) for v in q[pos].tolist()]


class GpuS3Oracle:
    """Stateless CUDA GPU S0/S1/S2/S3 MITM + Divmod + Modular-Jump oracle.

    Stores only sorted int64 tables (V, S1, S2, S3) in GPU VRAM (~2.2 GB for 80M S3),
    with zero parent-pointer bloat and 100%-exact low-register-pressure reconstruction.
    """

    def __init__(
        self,
        elig: Sequence[tuple[int, int, int]],
        vlim: int,
        *,
        pin_vals: set[int] | None = None,
        max_v: int = 195,
        max_s3: int = 80_000_000,
        device: str = "cuda",
    ) -> None:
        if not cuda_available():
            raise RuntimeError("GpuS3Oracle requires CUDA.")
        self.device = torch.device(device)
        self.vlim = int(vlim)

        # Select up to max_v multi-scale eligible nodes, preferring lowest pressure penalty per stratum.
        elig_dedup = list({int(x[0]): (int(x[0]), int(x[1]), int(x[2])) for x in elig if 1 <= int(x[0]) <= vlim}.values())
        if len(elig_dedup) > max_v:
            pinned = [x for x in elig_dedup if pin_vals and x[0] in pin_vals]
            rest = [x for x in elig_dedup if not (pin_vals and x[0] in pin_vals)]
            keep_rest = max(32, max_v - len(pinned))
            rest_s = sorted(rest, key=lambda x: x[0])
            ks = min(44, keep_rest // 4)
            head = rest_s[:ks]
            tail = rest_s[ks:]
            need = keep_rest - len(head)
            chosen = list(pinned) + list(head)
            if tail and need > 0:
                m = len(tail)
                for b in range(need):
                    lo = (b * m) // need
                    hi = max(lo + 1, ((b + 1) * m) // need)
                    chosen.append(min(tail[lo:hi], key=lambda x: (x[2], x[0])))
            items = sorted({x[0]: x for x in chosen}.values(), key=lambda x: x[0])
        else:
            items = sorted(elig_dedup, key=lambda x: x[0])

        self.V_list = [x[0] for x in items]
        self.V_nid = {x[0]: x[1] for x in items}
        self.V_pen = {x[0]: x[2] for x in items}
        self.V_set = set(self.V_list)
        self.V_by_pen = [x[0] for x in sorted(items, key=lambda x: (x[2], x[0]))]
        self.V = torch.tensor(self.V_list, dtype=torch.int64, device=self.device)

        n = len(self.V_list)
        vlim_f = float(vlim)

        # S1 = V op V (+, -, *, exact /)
        if n == 0:
            empty = torch.empty(0, dtype=torch.int64, device=self.device)
            self.S1 = empty
            self.S2 = empty
            self.S3 = empty
            return

        idx_i, idx_j = torch.triu_indices(n, n, offset=0, device=self.device)
        a, b = self.V[idx_i], self.V[idx_j]
        s1_parts = [self.V, (a + b)[a <= (vlim - b)]]
        d = (b - a).abs()
        s1_parts.append(d[d >= 1])
        ok_m = (a.to(torch.float64) * b.to(torch.float64)) <= vlim_f
        if bool(ok_m.any().item()):
            p = a[ok_m] * b[ok_m]
            s1_parts.append(p[(p >= 1) & (p <= vlim)])
        ok_d = (a > 1) & (b > a) & ((b % a) == 0)
        if bool(ok_d.any().item()):
            s1_parts.append(b[ok_d] // a[ok_d])
        self.S1 = torch.unique(torch.cat(s1_parts))
        del s1_parts, idx_i, idx_j, a, b, d

        # S2 = S1 op V (+, -, *, exact /)
        s2_parts = [self.S1]
        ch1 = max(1, 2_000_000 // max(1, n))
        for st in range(0, int(self.S1.numel()), ch1):
            x = self.S1[st : st + ch1].unsqueeze(1)
            v = self.V.unsqueeze(0)
            p = [(x + v)[x <= (vlim - v)]]
            df = (x - v).abs()
            p.append(df[df >= 1])
            ok_m = (x.to(torch.float64) * v.to(torch.float64)) <= vlim_f
            if bool(ok_m.any().item()):
                pr = x.expand_as(ok_m)[ok_m] * v.expand_as(ok_m)[ok_m]
                p.append(pr[(pr >= 1) & (pr <= vlim)])
            ok_d = (v > 1) & (x > v) & ((x % v) == 0)
            if bool(ok_d.any().item()):
                p.append(x.expand_as(ok_d)[ok_d] // v.expand_as(ok_d)[ok_d])
            s2_parts.append(torch.unique(torch.cat(p)))
            if len(s2_parts) >= 8:
                s2_parts = [torch.unique(torch.cat(s2_parts))]
        self.S2 = torch.unique(torch.cat(s2_parts))
        del s2_parts

        # S3 = S2 op V (+, -, * only -> guaranteed exact 1-step inverse to S2!)
        s2_n = int(self.S2.numel())
        keep_s2 = min(s2_n, max(40_000, int((max_s3 * 1.55) // max(1, n * 3))))
        if keep_s2 < s2_n:
            k_lo = keep_s2 // 3
            k_hi = keep_s2 - k_lo
            idx_hi = (
                torch.linspace(k_lo, s2_n - 1, k_hi, dtype=torch.float64, device=self.device)
                .long()
                .clamp(max=s2_n - 1)
            )
            s2_src = torch.cat([self.S2[:k_lo], self.S2[idx_hi]])
        else:
            s2_src = self.S2

        buf_cap = int(max_s3 * 1.15)
        buf = torch.empty(buf_cap, dtype=torch.int64, device=self.device)
        n_copy = min(s2_n, buf_cap // 4)
        buf[:n_copy] = self.S2[:n_copy]
        pos = n_copy

        ch2 = max(1, 2_000_000 // max(1, n))
        for st in range(0, int(s2_src.numel()), ch2):
            if pos >= buf_cap - 500_000:
                break
            x = s2_src[st : st + ch2].unsqueeze(1)
            v = self.V.unsqueeze(0)
            p = [(x + v)[x <= (vlim - v)]]
            df = (x - v).abs()
            p.append(df[df >= 1])
            ok_m = (x.to(torch.float64) * v.to(torch.float64)) <= vlim_f
            if bool(ok_m.any().item()):
                pr = x.expand_as(ok_m)[ok_m] * v.expand_as(ok_m)[ok_m]
                p.append(pr[(pr >= 1) & (pr <= vlim)])
            u = torch.unique(torch.cat(p))
            take = min(int(u.numel()), buf_cap - pos)
            buf[pos : pos + take] = u[:take]
            pos += take
            del p, u

        self.S3 = torch.unique(buf[:pos])
        del buf
        if int(self.S3.numel()) > max_s3:
            idx = (
                torch.linspace(0, int(self.S3.numel()) - 1, max_s3, dtype=torch.float64, device=self.device)
                .long()
                .clamp(max=int(self.S3.numel()) - 1)
            )
            self.S3 = self.S3[idx]

    def free(self) -> None:
        del self.V, self.S1, self.S2, self.S3
        torch.cuda.empty_cache()

    def exact_s_level(self, val: int) -> int:
        if val in self.V_set:
            return 0
        t = torch.tensor([val], dtype=torch.int64, device=self.device)
        if bool(_lookup_mask(self.S1, t)[0].item()):
            return 1
        if bool(_lookup_mask(self.S2, t)[0].item()):
            return 2
        if bool(_lookup_mask(self.S3, t)[0].item()):
            return 3
        return 99

    def _inv_1step_cands(self, val: int, allow_div: bool = True) -> list[tuple[int, str, int, bool]]:
        vlim = self.vlim
        out: list[tuple[int, str, int, bool]] = []
        for v in self.V_by_pen:
            if val > v:
                out.append((val - v, "+", v, False))
            if val + v <= vlim:
                out.append((val + v, "-", v, False))
            if v > val:
                out.append((v - val, "-", v, True))
            if v >= 2 and val % v == 0:
                out.append((val // v, "*", v, False))
            if allow_div and v >= 2 and val * v <= vlim:
                out.append((val * v, "/", v, False))
        return out

    def _fwd_1step_cands(self, cur: int) -> list[tuple[int, str, int, bool]]:
        vlim = self.vlim
        out: list[tuple[int, str, int, bool]] = []
        for v in self.V_by_pen:
            if cur + v <= vlim:
                out.append((cur + v, "+", v, False))
            if cur > v:
                out.append((cur - v, "-", v, False))
            elif v > cur:
                out.append((v - cur, "-", v, True))
            if cur * v <= vlim:
                out.append((cur * v, "*", v, False))
            if v >= 2 and cur >= v and cur % v == 0:
                out.append((cur // v, "/", v, False))
        return out

    def plan_s_val(
        self, val: int, max_level: int = 3
    ) -> tuple[int, list[tuple[int, str, int, bool]]] | None:
        """Return (root_v, [(res_val, op, v, swap), ...]) synthesizing val in <= max_level ops."""
        if val in self.V_set:
            return (val, [])
        if max_level <= 0:
            return None
        cands = self._inv_1step_cands(val, allow_div=True)
        for prev, op, v, swap in cands:
            if prev in self.V_set:
                return (prev, [(val, op, v, swap)])
        if max_level <= 1:
            return None

        prev_vals = [c[0] for c in cands]
        if prev_vals:
            m1 = _lookup_mask(self.S1, torch.tensor(prev_vals, dtype=torch.int64, device=self.device)).tolist()
            for k, ok in enumerate(m1):
                if ok:
                    prev, op, v, swap = cands[k]
                    sub = self.plan_s_val(prev, max_level=1)
                    if sub is not None:
                        return (sub[0], sub[1] + [(val, op, v, swap)])
        if max_level <= 2:
            return None

        cands3 = self._inv_1step_cands(val, allow_div=False)
        prev_vals3 = [c[0] for c in cands3]
        if prev_vals3:
            m2 = _lookup_mask(self.S2, torch.tensor(prev_vals3, dtype=torch.int64, device=self.device)).tolist()
            for k, ok in enumerate(m2):
                if ok:
                    prev, op, v, swap = cands3[k]
                    sub = self.plan_s_val(prev, max_level=2)
                    if sub is not None:
                        return (sub[0], sub[1] + [(val, op, v, swap)])
        return None

    def emit_plan_s(self, dag: SSADag, plan: tuple[int, list[tuple[int, str, int, bool]]]) -> int:
        root_v, steps = plan
        cur_nid = dag.val_to_node.get(root_v, self.V_nid[root_v])
        for res_v, op, v, swap in steps:
            if res_v in dag.val_to_node:
                cur_nid = dag.val_to_node[res_v]
                continue
            vn = dag.val_to_node.get(v, self.V_nid[v])
            cur_nid = dag.add_op(op, vn, cur_nid) if swap else dag.add_op(op, cur_nid, vn)
            assert dag.nodes[cur_nid].val == res_v
        return cur_nid

    def _expand_bwd_chunk(self, x_1d: Any) -> Any:
        x = x_1d.unsqueeze(1)
        v = self.V.unsqueeze(0)
        vlim = self.vlim
        parts = []
        ok1 = x > v
        if bool(ok1.any().item()):
            parts.append((x - v)[ok1])
        ok2 = v > x
        if bool(ok2.any().item()):
            parts.append((v - x)[ok2])
        ok3 = x <= (vlim - v)
        if bool(ok3.any().item()):
            parts.append((x + v)[ok3])
        ok4 = (v >= 2) & (x >= v) & ((x % v) == 0)
        if bool(ok4.any().item()):
            parts.append(x.expand_as(ok4)[ok4] // v.expand_as(ok4)[ok4])
        ok5 = (v >= 2) & ((x.to(torch.float64) * v.to(torch.float64)) <= float(vlim))
        if bool(ok5.any().item()):
            pr = x.expand_as(ok5)[ok5] * v.expand_as(ok5)[ok5]
            parts.append(pr[(pr >= 1) & (pr <= vlim)])
        if not parts:
            return torch.empty(0, dtype=torch.int64, device=self.device)
        return torch.cat(parts)

    def _reconstruct_bwd_chain(
        self,
        start_val: int,
        start_level: int,
        B_layers: list[Any],
    ) -> tuple[int, tuple[Any, ...]] | None:
        s_plan = self.plan_s_val(start_val, max_level=start_level)
        if s_plan is None:
            return None
        cur = start_val
        fwd_steps: list[tuple[int, str, int, bool]] = []
        pen = self.V_pen.get(s_plan[0], 0) + sum(self.V_pen.get(st[2], 0) for st in s_plan[1])
        for j in range(len(B_layers) - 1, -1, -1):
            cands = self._fwd_1step_cands(cur)
            if not cands:
                return None
            nxt_vals = [c[0] for c in cands]
            m = _lookup_mask(B_layers[j], torch.tensor(nxt_vals, dtype=torch.int64, device=self.device)).tolist()
            chosen = None
            for k, ok in enumerate(m):
                if ok:
                    chosen = cands[k]
                    break
            if chosen is None:
                return None
            cur = chosen[0]
            pen += self.V_pen.get(chosen[2], 0)
            fwd_steps.append(chosen)
        return pen, ("chain", s_plan, fwd_steps)

    def solve_target(
        self,
        T: int,
        cost_cap: int = 8,
        *,
        use_divmod: bool = True,
        use_modjump: bool = True,
    ) -> tuple[int, int, tuple[Any, ...]] | None:
        """Find shortest synthesis plan for T within cost_cap (<= cost_cap ops)."""
        if cost_cap < 0 or T < 1 or T > self.vlim or not self.V_list:
            return None
        best: tuple[int, int, tuple[Any, ...]] | None = None

        def upd(c: int, p: int, pay: tuple[Any, ...]) -> None:
            nonlocal best
            if c <= cost_cap and (best is None or (c, p) < (best[0], best[1])):
                best = (c, p, pay)

        # 0. Direct V/S1/S2/S3
        lvl0 = self.exact_s_level(T)
        if lvl0 <= min(3, cost_cap):
            sp = self.plan_s_val(T, max_level=lvl0)
            if sp is not None:
                pen = self.V_pen.get(sp[0], 0) + sum(self.V_pen.get(st[2], 0) for st in sp[1])
                upd(len(sp[1]), pen, ("chain", sp, []))
                if len(sp[1]) <= 2:
                    return best

        # 1. Streaming Non-Monotonic Backward B_d -> S1/S2/S3
        max_d = min(5, max(1, cost_cap - 1))
        if T.bit_length() <= 42:
            keep_sched = {1: 40_000, 2: 120_000, 3: 150_000, 4: 0, 5: 0}
            max_d = min(max_d, 3)
        elif T.bit_length() <= 52:
            keep_sched = {1: 50_000, 2: 180_000, 3: 220_000, 4: 220_000, 5: 0}
            max_d = min(max_d, 4)
        else:
            keep_sched = {1: 50_000, 2: 180_000, 3: 240_000, 4: 240_000, 5: 0}

        B_layers: list[Any] = [torch.tensor([T], dtype=torch.int64, device=self.device)]
        n = len(self.V_list)
        ch = max(1, 2_000_000 // max(1, n))

        for d in range(1, max_d + 1):
            eff_cap = min(cost_cap, (best[0] - 1) if best is not None else cost_cap)
            if d + 1 > eff_cap:
                break
            cur = B_layers[-1]
            max_keep = keep_sched.get(d, 0) if (d < max_d and d + 2 <= eff_cap) else 0
            kept_parts = []
            kept_n = 0
            hit_s1: list[int] = []
            hit_s2: list[int] = []
            hit_s3: list[int] = []

            for st in range(0, int(cur.numel()), ch):
                cand = self._expand_bwd_chunk(cur[st : st + ch])
                if cand.numel() == 0:
                    continue
                if d + 1 <= eff_cap and len(hit_s1) < 8:
                    hit_s1.extend(_lookup_hits_vals(self.S1, cand, limit=8 - len(hit_s1)))
                if d + 2 <= eff_cap and not hit_s1 and len(hit_s2) < 8:
                    hit_s2.extend(_lookup_hits_vals(self.S2, cand, limit=8 - len(hit_s2)))
                if d + 3 <= eff_cap and not hit_s1 and not hit_s2 and len(hit_s3) < 8:
                    hit_s3.extend(_lookup_hits_vals(self.S3, cand, limit=8 - len(hit_s3)))

                if max_keep > 0 and not hit_s1 and not (hit_s2 and d + 2 <= eff_cap):
                    u = torch.unique(cand)
                    if int(u.numel()) > 200_000:
                        k_lo = 130_000
                        k_hi = 70_000
                        ih = (
                            torch.linspace(k_lo, int(u.numel()) - 1, k_hi, dtype=torch.float64, device=self.device)
                            .long()
                            .clamp(max=int(u.numel()) - 1)
                        )
                        u = torch.cat([u[:k_lo], u[ih]])
                    kept_parts.append(u)
                    kept_n += int(u.numel())
                    if len(kept_parts) >= 8 or kept_n > max_keep * 2:
                        m = torch.unique(torch.cat(kept_parts))
                        if int(m.numel()) > max_keep:
                            k_lo = max_keep * 2 // 3
                            k_hi = max_keep - k_lo
                            ih = (
                                torch.linspace(k_lo, int(m.numel()) - 1, k_hi, dtype=torch.float64, device=self.device)
                                .long()
                                .clamp(max=int(m.numel()) - 1)
                            )
                            m = torch.cat([m[:k_lo], m[ih]])
                        kept_parts = [m]
                        kept_n = int(m.numel())

            for lvl, hlist in ((1, hit_s1), (2, hit_s2), (3, hit_s3)):
                if not hlist or d + lvl > eff_cap:
                    continue
                for hv in dict.fromkeys(hlist):
                    rec = self._reconstruct_bwd_chain(hv, lvl, B_layers)
                    if rec is not None:
                        real_c = len(rec[1][1][1]) + len(rec[1][2])
                        upd(real_c, rec[0], rec[1])
                if best is not None and best[0] <= d + lvl:
                    break

            if best is not None and best[0] <= d + 2:
                break
            if max_keep <= 0 or not kept_parts:
                break
            nxt = torch.unique(torch.cat(kept_parts))
            if int(nxt.numel()) > max_keep:
                k_lo = max_keep * 2 // 3
                k_hi = max_keep - k_lo
                ih = (
                    torch.linspace(k_lo, int(nxt.numel()) - 1, k_hi, dtype=torch.float64, device=self.device)
                    .long()
                    .clamp(max=int(nxt.numel()) - 1)
                )
                nxt = torch.cat([nxt[:k_lo], nxt[ih]])
            B_layers.append(nxt)

        # 2. GPU S2 +- S2 / S2 +- S3 and Divmod T = q * d +- r (d in V, S1)
        eff_cap = min(cost_cap, (best[0] - 1) if best is not None else cost_cap)
        if use_divmod and eff_cap >= 5:
            ch_s2 = 1_500_000
            found_sum = None
            for st in range(0, int(self.S2.numel()), ch_s2):
                x = self.S2[st : st + ch_s2]
                for mode in (0, 1, 2):
                    if mode == 0:
                        mask = x < T
                        if not bool(mask.any().item()):
                            continue
                        xm = x[mask]
                        ym = T - xm
                    elif mode == 1:
                        mask = x > T
                        if not bool(mask.any().item()):
                            continue
                        xm = x[mask]
                        ym = xm - T
                    else:
                        mask = x <= (self.vlim - T)
                        if not bool(mask.any().item()):
                            continue
                        xm = x[mask]
                        ym = T + xm
                    if eff_cap >= 5 and (found_sum is None or 5 < found_sum[0]):
                        h2 = _lookup_mask(self.S2, ym)
                        if bool(h2.any().item()):
                            idx0 = int(torch.nonzero(h2, as_tuple=False)[0].item())
                            found_sum = (5, int(xm[idx0].item()), 2, int(ym[idx0].item()), 2, mode)
                            break
                    if eff_cap >= 6 and (found_sum is None or 6 < found_sum[0]):
                        h3 = _lookup_mask(self.S3, ym)
                        if bool(h3.any().item()):
                            idx0 = int(torch.nonzero(h3, as_tuple=False)[0].item())
                            found_sum = (6, int(xm[idx0].item()), 2, int(ym[idx0].item()), 3, mode)
                if found_sum is not None and found_sum[0] == 5:
                    break
            if found_sum is not None:
                _, xv, xl, yv, yl, mode = found_sum
                px = self.plan_s_val(xv, max_level=xl)
                py = self.plan_s_val(yv, max_level=yl)
                if px is not None and py is not None:
                    tc = len(px[1]) + len(py[1]) + 1
                    pen = (
                        self.V_pen.get(px[0], 0)
                        + sum(self.V_pen.get(s[2], 0) for s in px[1])
                        + self.V_pen.get(py[0], 0)
                        + sum(self.V_pen.get(s[2], 0) for s in py[1])
                    )
                    upd(tc, pen, ("sum2", px, py, mode, T))

            eff_cap = min(cost_cap, (best[0] - 1) if best is not None else cost_cap)
            if eff_cap >= 5:
                for d_arr, dc in ((self.V, 0), (self.S1, 1)):
                    D = d_arr[(d_arr >= 2) & (d_arr <= T)]
                    if D.numel() == 0:
                        continue
                    q0 = T // D
                    r0 = T - q0 * D
                    q1 = q0 + 1
                    ok1 = (q1.to(torch.float64) * D.to(torch.float64)) <= float(self.vlim)
                    r1 = q1 * D - T
                    dd = torch.cat([D, D[ok1]])
                    qq = torch.cat([q0, q1[ok1]])
                    rr = torch.cat([r0, r1[ok1]])
                    sg = torch.cat([
                        torch.ones(D.numel(), dtype=torch.int8, device=self.device),
                        -torch.ones(int(ok1.sum().item()), dtype=torch.int8, device=self.device),
                    ])
                    qh = (
                        _lookup_mask(self.S3, qq)
                        | _lookup_mask(self.S2, qq)
                        | _lookup_mask(self.S1, qq)
                        | _lookup_mask(self.V, qq)
                    )
                    if not bool(qh.any().item()):
                        continue
                    dd, qq, rr, sg = dd[qh], qq[qh], rr[qh], sg[qh]
                    rc = torch.full((rr.numel(),), 99, dtype=torch.int32, device=self.device)
                    rc = torch.where(rr == 0, torch.zeros_like(rc), rc)
                    for r_lvl, r_arr in ((3, self.S3), (2, self.S2), (1, self.S1), (0, self.V)):
                        rm = (rr > 0) & _lookup_mask(r_arr, rr)
                        rc = torch.where(rm, torch.tensor(r_lvl + 1, dtype=torch.int32, device=self.device), rc)
                    ok_r = rc < 90
                    if not bool(ok_r.any().item()):
                        continue
                    dd, qq, rr, sg, rc = dd[ok_r], qq[ok_r], rr[ok_r], sg[ok_r], rc[ok_r]
                    qc = torch.full((qq.numel(),), 99, dtype=torch.int32, device=self.device)
                    for q_lvl, q_arr in ((3, self.S3), (2, self.S2), (1, self.S1), (0, self.V)):
                        qm = _lookup_mask(q_arr, qq)
                        qc = torch.where(qm, torch.tensor(q_lvl, dtype=torch.int32, device=self.device), qc)
                    tot = dc + qc + 1 + rc
                    best_i = int(torch.argmin(tot).item())
                    if int(tot[best_i].item()) <= eff_cap:
                        dv = int(dd[best_i].item())
                        qv = int(qq[best_i].item())
                        rv = int(rr[best_i].item())
                        sv = int(sg[best_i].item())
                        pd = self.plan_s_val(dv, max_level=dc)
                        pq = self.plan_s_val(qv, max_level=int(qc[best_i].item()))
                        pr = None if rv == 0 else self.plan_s_val(rv, max_level=int(rc[best_i].item()) - 1)
                        if pd is not None and pq is not None and (rv == 0 or pr is not None):
                            real_c = len(pd[1]) + len(pq[1]) + 1 + (0 if pr is None else len(pr[1]) + 1)
                            pen = (
                                self.V_pen.get(pd[0], 0)
                                + self.V_pen.get(pq[0], 0)
                                + (0 if pr is None else self.V_pen.get(pr[0], 0))
                            )
                            upd(real_c, pen, ("divmod", pd, pq, pr, sv, T))
                            eff_cap = min(cost_cap, best[0] - 1)

        # 3. GPU Modular S1-Divjump (T = q * v +- s1, q via B0/B1/B2 -> S3) for >=45b targets
        eff_cap = min(cost_cap, (best[0] - 1) if best is not None else cost_cap)
        if use_modjump and eff_cap >= 6 and T.bit_length() >= 45:
            v_divs = [v for v in self.V_list if 16 <= v < T]
            if v_divs:
                V_div_t = torch.tensor(v_divs, dtype=torch.int64, device=self.device)
                r_pos = T % V_div_t
                r_neg = (V_div_t - r_pos) % V_div_t
                rem_s1 = self.S1.unsqueeze(1) % V_div_t.unsqueeze(0)
                q_parts = []
                m_sub = (rem_s1 == r_pos.unsqueeze(0)) & (self.S1.unsqueeze(1) < T)
                if bool(m_sub.any().item()):
                    ii, jj = torch.nonzero(m_sub, as_tuple=True)
                    q_parts.append((T - self.S1[ii]) // V_div_t[jj])
                m_add = (rem_s1 == r_neg.unsqueeze(0)) & (self.S1.unsqueeze(1) <= (self.vlim - T))
                if bool(m_add.any().item()):
                    ii, jj = torch.nonzero(m_add, as_tuple=True)
                    q_parts.append((T + self.S1[ii]) // V_div_t[jj])
                del rem_s1
                if q_parts:
                    qs = torch.unique(torch.cat(q_parts))
                    qs = qs[qs >= 1]
                    q_layers = [qs]
                    hit_info = None
                    if eff_cap >= 6:
                        h3 = _lookup_hits_vals(self.S3, qs, limit=4)
                        if h3:
                            hit_info = (6, h3[0], 3, 0)
                    if hit_info is None and eff_cap >= 7:
                        q_sub = qs[:10_000]
                        b1_parts = []
                        for st in range(0, int(q_sub.numel()), ch):
                            cand = self._expand_bwd_chunk(q_sub[st : st + ch])
                            if cand.numel() == 0:
                                continue
                            h2 = _lookup_hits_vals(self.S2, cand, limit=4)
                            if h2:
                                hit_info = (6, h2[0], 2, 1)
                                break
                            h3 = _lookup_hits_vals(self.S3, cand, limit=4)
                            if h3:
                                hit_info = (7, h3[0], 3, 1)
                                break
                            if eff_cap >= 8:
                                b1_parts.append(torch.unique(cand)[:25_000])
                        if hit_info is None and eff_cap >= 8 and b1_parts:
                            b1 = torch.unique(torch.cat(b1_parts))[:25_000]
                            q_layers.append(b1)
                            for st in range(0, int(b1.numel()), ch):
                                cand2 = self._expand_bwd_chunk(b1[st : st + ch])
                                if cand2.numel() == 0:
                                    continue
                                h2 = _lookup_hits_vals(self.S2, cand2, limit=4)
                                if h2:
                                    hit_info = (7, h2[0], 2, 2)
                                    break
                                h3 = _lookup_hits_vals(self.S3, cand2, limit=4)
                                if h3:
                                    hit_info = (8, h3[0], 3, 2)
                                    break

                    if hit_info is not None:
                        _, hv, slvl, depth_q = hit_info
                        rec_q = self._reconstruct_bwd_chain(hv, slvl, q_layers[: depth_q + 1])
                        if rec_q is not None:
                            _, s_pl, f_st = rec_q[1]
                            q_val = f_st[-1][0] if f_st else (s_pl[1][-1][0] if s_pl[1] else s_pl[0])
                            for v in self.V_by_pen:
                                if not (16 <= v < T):
                                    continue
                                prod = q_val * v
                                if prod > self.vlim:
                                    continue
                                diff = T - prod
                                if diff == 0:
                                    real_c = len(s_pl[1]) + len(f_st) + 1
                                    upd(real_c, rec_q[0] + self.V_pen[v], ("modjump", s_pl, f_st, v, None, +1, T))
                                    break
                                ad = abs(diff)
                                if ad in self.V_set or bool(
                                    _lookup_mask(self.S1, torch.tensor([ad], dtype=torch.int64, device=self.device))[0].item()
                                ):
                                    p_s1 = self.plan_s_val(ad, max_level=1)
                                    if p_s1 is not None:
                                        real_c = len(s_pl[1]) + len(f_st) + 1 + len(p_s1[1]) + 1
                                        sgn = +1 if diff > 0 else -1
                                        upd(real_c, rec_q[0] + self.V_pen[v], ("modjump", s_pl, f_st, v, p_s1, sgn, T))
                                        break

        return best

    def emit_payload(self, dag: SSADag, payload: tuple[Any, ...]) -> int:
        kind = payload[0]
        if kind == "chain":
            _, s_plan, fwd_steps = payload
            cur_nid = self.emit_plan_s(dag, s_plan)
            for res_v, op, v, swap in fwd_steps:
                if res_v in dag.val_to_node:
                    cur_nid = dag.val_to_node[res_v]
                    continue
                vn = dag.val_to_node.get(v, self.V_nid[v])
                cur_nid = dag.add_op(op, vn, cur_nid) if swap else dag.add_op(op, cur_nid, vn)
                assert dag.nodes[cur_nid].val == res_v
            return cur_nid
        if kind == "sum2":
            _, px, py, mode, T = payload
            nx = self.emit_plan_s(dag, px)
            ny = self.emit_plan_s(dag, py)
            if mode == 0:
                nid = dag.add_op("+", nx, ny)
            elif mode == 1:
                nid = dag.add_op("-", nx, ny)
            else:
                nid = dag.add_op("-", ny, nx)
            assert dag.nodes[nid].val == T
            return nid
        if kind == "divmod":
            _, pd, pq, pr, sv, T = payload
            nd = self.emit_plan_s(dag, pd)
            nq = self.emit_plan_s(dag, pq)
            np_ = dag.add_op("*", nq, nd)
            if pr is None:
                assert dag.nodes[np_].val == T
                return np_
            nr = self.emit_plan_s(dag, pr)
            nid = dag.add_op("+" if sv == +1 else "-", np_, nr)
            assert dag.nodes[nid].val == T
            return nid
        if kind == "modjump":
            _, s_pl, f_st, v, p_s1, sgn, T = payload
            qn = self.emit_payload(dag, ("chain", s_pl, f_st))
            vn = dag.val_to_node.get(v, self.V_nid[v])
            pn = dag.add_op("*", qn, vn)
            if p_s1 is None:
                assert dag.nodes[pn].val == T
                return pn
            rn = self.emit_plan_s(dag, p_s1)
            nid = dag.add_op("+" if sgn == +1 else "-", pn, rn)
            assert dag.nodes[nid].val == T
            return nid
        raise RuntimeError(f"Unknown GpuS3Oracle payload kind: {kind}")


def gpu_s3_polish_program(
    puzzle: Puzzle,
    init_prog: Sequence[Instruction],
    *,
    cluster_budget: float = 16.0,
    trunk_budget: float = 10.0,
    max_cluster: int = 10,
    reg_cap: int = 46,
    max_v: int = 195,
    max_s3: int = 80_000_000,
    seed: int = 42,
) -> tuple[list[Instruction], dict[str, int]]:
    """Strictly monotonic two-pass GPU S3-MITM polisher:
      - Pass A: Coupled-Cluster LNS (subtree dependents 1..max_cluster + expensive singletons/pairs/triples)
      - Pass B: Acyclic Shared-Trunk Internal-Cone Safe(u) Compression (re-synthesizes shared hubs from
        all non-dependent nodes Safe(u), including nodes built after u!).
    Falls back cleanly to returning init_prog unchanged if CUDA is unavailable or puzzle exceeds int64.
    """
    best_prog = list(init_prog)
    stats = {"trials": 0, "acc_cluster": 0, "acc_trunk": 0}
    if not cuda_available() or not puzzle.remaining_targets or puzzle.value_limit > _INT64_SAFE_LIMIT:
        return best_prog, stats
    if len(best_prog) <= len(puzzle.remaining_targets):
        return best_prog, stats

    vlim = puzzle.value_limit
    all_t = set(puzzle.remaining_targets)
    eff_reg_cap = min(reg_cap, puzzle.registers - 2)
    best_dag = reorder_dag_low_pressure(prog_to_dag(puzzle, best_prog).prune_to_targets())
    best_len = len(best_prog)
    rng = np.random.default_rng(seed)

    # --- Pass A: Coupled-Cluster GPU S3 LNS ---
    t0 = time.perf_counter()
    for _rnd in range(1, 18):
        if time.perf_counter() - t0 > cluster_budget:
            break
        dag = best_dag
        tot_ops = dag.op_count()
        n_nodes = len(dag.nodes)
        t_nid_to_val = {dag.val_to_node[t]: t for t in all_t if t in dag.val_to_node}
        deps: list[set[int]] = [set() for _ in range(n_nodes)]
        for nid in range(n_nodes - 1, dag.n_starts - 1, -1):
            if nid in t_nid_to_val:
                deps[nid].add(t_nid_to_val[nid])
            nd = dag.nodes[nid]
            if nd.src1 >= dag.n_starts:
                deps[nd.src1].update(deps[nid])
            if nd.src2 >= dag.n_starts:
                deps[nd.src2].update(deps[nid])

        cand_map: dict[frozenset[int], int] = {}
        for nid in range(dag.n_starts, n_nodes):
            S = frozenset(deps[nid])
            if 1 <= len(S) <= max_cluster and S not in cand_map:
                cand_map[S] = tot_ops - reachable_op_count(dag, all_t - S)
        singles = sorted([(tot_ops - reachable_op_count(dag, all_t - {t}), t) for t in all_t], reverse=True)
        top_t = [t for _, t in singles[:12]]
        for k_sz in (2, 3, 4):
            for _ in range(5):
                if len(top_t) >= k_sz:
                    pick = frozenset(rng.choice(top_t, size=k_sz, replace=False).tolist())
                    if pick not in cand_map:
                        cand_map[pick] = tot_ops - reachable_op_count(dag, all_t - pick)

        ranked = sorted(
            [(freed / len(S), freed, len(S), S) for S, freed in cand_map.items() if freed >= len(S) + 2],
            reverse=True,
        )
        improved = False
        for _ratio, _freed, _k_sz, S in ranked[:20]:
            if time.perf_counter() - t0 > cluster_budget:
                break
            stats["trials"] += 1
            work = prune_dag_excluding(dag, all_t - S)
            if work.op_count() < 10:
                continue
            rem_budget = tot_ops - work.op_count() - 1
            pending = sorted(S, reverse=True)
            base_ops = work.op_count()
            ora = GpuS3Oracle(get_eligible_4a(work, reg_cap=eff_reg_cap), vlim, max_v=max_v, max_s3=max_s3)
            ok = True
            try:
                step_i = 0
                while pending:
                    rem_left = len(pending)
                    avail = rem_budget - (work.op_count() - base_ops)
                    if avail < rem_left:
                        ok = False
                        break
                    t_cur = pending[0]
                    t_cap = min(
                        avail - (rem_left - 1),
                        9 if t_cur.bit_length() >= 55 else (8 if t_cur.bit_length() >= 45 else 6),
                    )
                    if t_cap < 1:
                        ok = False
                        break
                    best_hit = None
                    for t_cand in pending[:4]:
                        cap_c = min(t_cap, (best_hit[0] - 1) if best_hit is not None else t_cap)
                        r = ora.solve_target(
                            t_cand,
                            cost_cap=cap_c,
                            use_divmod=True,
                            use_modjump=(t_cand.bit_length() >= 48),
                        )
                        if r is not None:
                            best_hit = (r[0], r[1], t_cand, r[2])
                            if r[0] <= 4:
                                break
                    if best_hit is None:
                        ok = False
                        break
                    ora.emit_payload(work, best_hit[3])
                    pending = [t for t in pending if t not in work.val_to_node]
                    step_i += 1
                    if pending and step_i % 3 == 0:
                        ora.free()
                        ora = GpuS3Oracle(
                            get_eligible_4a(work, reg_cap=eff_reg_cap), vlim, max_v=max_v, max_s3=max_s3
                        )
            finally:
                ora.free()
            if not ok:
                continue
            cand_dag = reorder_dag_low_pressure(work.prune_to_targets())
            if cand_dag.op_count() < best_len:
                cand_prog = compile_best_ssa(puzzle, cand_dag)
                if cand_prog is not None and len(cand_prog) < best_len and verify_program(puzzle, cand_prog).valid:
                    stats["acc_cluster"] += 1
                    best_prog = cand_prog
                    best_dag = reorder_dag_low_pressure(prog_to_dag(puzzle, best_prog).prune_to_targets())
                    best_len = len(best_prog)
                    improved = True
                    break
        if not improved:
            break

    # --- Pass B: Acyclic Shared-Trunk Internal-Cone Safe(u) GPU S3 Compression ---
    t1 = time.perf_counter()
    for _rnd in range(1, 10):
        if time.perf_counter() - t1 > trunk_budget:
            break
        dag = best_dag
        n_nodes = len(dag.nodes)
        tot_ops = dag.op_count()
        t_nids = {dag.val_to_node[t] for t in all_t if t in dag.val_to_node}
        trunk_cands: list[tuple[int, int, int, int, set[int], set[int]]] = []
        for u in range(dag.n_starts, n_nodes):
            down = {u}
            for nid in range(u + 1, n_nodes):
                nd = dag.nodes[nid]
                if nd.src1 in down or nd.src2 in down:
                    down.add(nid)
            if len(down) < 2:
                continue
            seeds = {tn for tn in t_nids if tn not in down}
            for nid in down:
                if nid == u:
                    continue
                nd = dag.nodes[nid]
                if nd.src1 not in down:
                    seeds.add(nd.src1)
                if nd.src2 not in down:
                    seeds.add(nd.src2)
            req = set(range(dag.n_starts))
            stack = list(seeds)
            while stack:
                cur = stack.pop()
                if cur in req or cur in down:
                    continue
                req.add(cur)
                nd = dag.nodes[cur]
                if nd.src1 >= 0:
                    stack.append(nd.src1)
                if nd.src2 >= 0:
                    stack.append(nd.src2)
            n_req_ops = sum(1 for x in req if x >= dag.n_starts)
            freed = tot_ops - (n_req_ops + len(down) - 1)
            if freed >= 2 and n_req_ops >= 25:
                trunk_cands.append((freed, n_req_ops, len(down), u, req, down))

        trunk_cands.sort(key=lambda x: (-x[0], -x[1]))
        improved = False
        seen_vals: set[int] = set()
        for freed, _n_req_ops, _n_down, u, req, down in trunk_cands:
            if time.perf_counter() - t1 > trunk_budget:
                break
            u_val = dag.nodes[u].val
            if u_val in seen_vals:
                continue
            seen_vals.add(u_val)
            if len(seen_vals) > 14:
                break
            stats["trials"] += 1

            safe_dag = SSADag(puzzle)
            old_to_new: dict[int, int] = {i: i for i in range(dag.n_starts)}
            for nid in sorted(req):
                if nid < dag.n_starts:
                    continue
                nd = dag.nodes[nid]
                assert nd.op is not None
                old_to_new[nid] = safe_dag.add_op(nd.op, old_to_new[nd.src1], old_to_new[nd.src2])

            ora_s = GpuS3Oracle(get_eligible_4a(safe_dag, reg_cap=eff_reg_cap), vlim, max_v=max_v, max_s3=max_s3)
            try:
                res_u = ora_s.solve_target(
                    u_val,
                    cost_cap=min(freed - 1, 8),
                    use_divmod=True,
                    use_modjump=(u_val.bit_length() >= 45),
                )
                if res_u is None:
                    continue
                new_u_nid = ora_s.emit_payload(safe_dag, res_u[2])
            finally:
                ora_s.free()

            old_to_new[u] = new_u_nid
            for nid in sorted(down):
                if nid == u:
                    continue
                nd = dag.nodes[nid]
                assert nd.op is not None
                old_to_new[nid] = safe_dag.add_op(nd.op, old_to_new[nd.src1], old_to_new[nd.src2])

            cand_dag = reorder_dag_low_pressure(safe_dag.prune_to_targets())
            if cand_dag.op_count() < best_len:
                cand_prog = compile_best_ssa(puzzle, cand_dag)
                if cand_prog is not None and len(cand_prog) < best_len and verify_program(puzzle, cand_prog).valid:
                    stats["acc_trunk"] += 1
                    best_prog = cand_prog
                    best_dag = reorder_dag_low_pressure(prog_to_dag(puzzle, best_prog).prune_to_targets())
                    best_len = len(best_prog)
                    improved = True
                    break
        if not improved:
            break

    return best_prog, stats


def _run_4a_variant(args: tuple[Puzzle, int, int, int]) -> tuple[str, int, int, list[Instruction] | None]:
    puzzle, init_base, seed, reg_cap = args
    prog = solve_beam_mitm_4a(
        puzzle,
        init_base_size=init_base,
        reg_cap=reg_cap,
        max_v=260,
        n_core=72,
        max_s=650_000,
        beam_w=128,
        do_ripup=True,
        do_pair_lns=True,
        seed=seed,
    )
    if prog is not None and verify_program(puzzle, prog).valid:
        return puzzle.id, init_base, seed, prog
    return puzzle.id, init_base, seed, None


def run_multistart_4a_sweep(
    puzzles: Sequence[Puzzle],
    store: SolutionStore,
    *,
    configs: Sequence[tuple[int, int, int]] = ((6, 7, 46), (10, 7, 46), (14, 13, 46)),
    workers: int = 10,
) -> tuple[int, int]:
    """Run parallel multi-start 4A across puzzles and monotonically persist improvements."""
    if not puzzles or not configs:
        return 0, 0
    warmup_numba_4a()
    tasks = [(p, ib, sd, rc) for p in puzzles for (ib, sd, rc) in configs]
    n_tot = len(tasks)
    done_cnt = 0
    improved_cnt = 0
    saved_ops = 0
    t_all = time.perf_counter()
    best_by_id = {p.id: (store.get(p.id).steps if store.get(p.id) else 10**9) for p in puzzles}
    p_map = {p.id: p for p in puzzles}

    with ProcessPoolExecutor(max_workers=workers, initializer=warmup_numba_4a) as ex:
        futs = [ex.submit(_run_4a_variant, t) for t in tasks]
        for fut in as_completed(futs):
            done_cnt += 1
            pid, ib, sd, prog = fut.result()
            if prog is not None and len(prog) < best_by_id[pid]:
                old_s = best_by_id[pid]
                ur = store.update(p_map[pid], prog, solver=f"phase5b_ms4a_ib{ib}_s{sd}")
                if ur.status in ("improved", "added"):
                    d = (old_s - len(prog)) if old_s < 10**8 else 0
                    saved_ops += d
                    best_by_id[pid] = len(prog)
                    improved_cnt += 1
                    print(
                        f"  [MS4A {done_cnt:4d}/{n_tot}] {pid}: {old_s:3d} -> {len(prog):3d} (-{d:2d}) "
                        f"| ib={ib} s={sd} | cum=-{saved_ops}",
                        flush=True,
                    )
                    continue
            if done_cnt % 40 == 0 or done_cnt == n_tot:
                el = time.perf_counter() - t_all
                eta = (n_tot - done_cnt) / max(done_cnt / max(el, 1e-6), 1e-6)
                print(
                    f"  [MS4A {done_cnt:4d}/{n_tot}] progress | imp={improved_cnt} cum=-{saved_ops} "
                    f"| elapsed={el:.0f}s eta={eta:.0f}s",
                    flush=True,
                )
    return improved_cnt, saved_ops


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 5B: Multi-Start 4A + RTX 4060 GPU S3 Cluster & Trunk LNS")
    parser.add_argument("--data", type=Path, default=Path("data/puzzles.csv"))
    parser.add_argument("--store", type=Path, default=Path("best_solutions/scored"))
    parser.add_argument("--family", type=str, default="all", help="all | independent | mixed_dag | shared_dag | multiplicative_or_dense_dag")
    parser.add_argument("--mode", type=str, default="gpu_polish", choices=("gpu_polish", "ms4a", "both"))
    parser.add_argument("--cluster-budget", type=float, default=12.0)
    parser.add_argument("--trunk-budget", type=float, default=8.0)
    parser.add_argument("--max-cluster", type=int, default=10)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--min-steps", type=int, default=0, help="Only select puzzles with current stored steps >= min-steps")
    parser.add_argument("--start-idx", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args(argv)

    all_puzzles = load_puzzles(args.data)
    store = SolutionStore(args.store)
    selected: list[Puzzle] = []
    for p in all_puzzles:
        fam = extract_features(p).inferred_family
        if fam == "tiny":
            continue
        if args.family != "all" and fam != args.family:
            continue
        if args.min_steps > 0:
            rec_chk = store.get(p.id)
            if rec_chk is None or rec_chk.steps < args.min_steps:
                continue
        selected.append(p)
    selected = selected[args.start_idx :]
    if args.limit > 0:
        selected = selected[: args.limit]

    print(
        f"Phase 5B | mode={args.mode} family={args.family} n={len(selected)} "
        f"cuda={cuda_available()} cluster_s={args.cluster_budget} trunk_s={args.trunk_budget}",
        flush=True,
    )

    if args.mode in ("ms4a", "both"):
        t0 = time.perf_counter()
        imp, sav = run_multistart_4a_sweep(selected, store, workers=args.workers)
        print(f"  [MS4A] improved={imp} saved=-{sav} ops in {time.perf_counter() - t0:.1f}s", flush=True)

    if args.mode in ("gpu_polish", "both"):
        if not cuda_available():
            print("CUDA not available; skipping GPU polish.", file=sys.stderr)
            return 1
        warmup_numba_4a()
        tot_saved = 0
        imp_cnt = 0
        t_all = time.perf_counter()
        for idx, p in enumerate(selected, 1):
            rec = store.get(p.id)
            if rec is None:
                continue
            old_s = rec.steps
            t0 = time.perf_counter()
            new_prog, st = gpu_s3_polish_program(
                p,
                rec.program,
                cluster_budget=args.cluster_budget,
                trunk_budget=args.trunk_budget,
                max_cluster=args.max_cluster,
            )
            dt = time.perf_counter() - t0
            if len(new_prog) < old_s:
                ur = store.update(p, new_prog, solver="phase5b_gpu_s3_lns")
                if ur.status in ("improved", "added"):
                    d = old_s - len(new_prog)
                    tot_saved += d
                    imp_cnt += 1
                    print(
                        f"[{idx:4d}/{len(selected)}] {p.id}: {old_s:3d} -> {len(new_prog):3d} (-{d:2d}) "
                        f"| cl={st['acc_cluster']} tr={st['acc_trunk']} | {dt:4.1f}s | cum=-{tot_saved}",
                        flush=True,
                    )
            elif idx % 25 == 0:
                print(
                    f"[{idx:4d}/{len(selected)}] progress | imp={imp_cnt} cum_saved=-{tot_saved} "
                    f"| elapsed={time.perf_counter() - t_all:.0f}s",
                    flush=True,
                )
        new_total = store.summary(all_puzzles)["total_steps"]
        print(
            f"Phase 5B GPU Polish DONE: improved={imp_cnt}/{len(selected)} saved=-{tot_saved} ops "
            f"in {time.perf_counter() - t_all:.1f}s | new_total={new_total}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
