"""Phase 6D — Smooth-Factor Multiplicative & Relaxed-Tolerance Structured DAG Solver.

Forensic analysis of ground-truth practice puzzles revealed that `mine_structured_blueprint_v2`
achieved 78.1% target explanation on `shared`, but only 12.8% on `multiplicative` (0/40 L1 roots)
and missed ~20% of `shared` puzzles whose `(R_i + d1) * (R_j + d2)` offsets exceeded the 6,000 cap.

This module closes both blind spots via:
1. Smooth-Factor Shifted Factorization + Pairwise & 3-Way GCD Mining (`mine_multiplicative_and_relaxed_hubs_6d`):
   - Shifts every target by 0-op and 1-op start combinations (`starts`, `s_i +- s_j`, `s_i * s_j`),
     finds the smoothest shifted factorization per target, and extracts shared composite hubs
     via pairwise GCDs, odd-stripped core GCDs, and 3-way GCD intersections.
   - Extracts recurring prime-power spine nodes (`p^e` shared across >= 3 shifted targets).
   - Adds relaxed-tolerance close-ratio & near-square hubs (`tol = max(65_000, x // 80)`) for
     non-L1 structured puzzles missed by strict CF convergence tolerances.
2. Strictly Monotonic Multi-Round Constructive + Empirical Re-Bootstrapping + Deep Ruin-Recreate
   Polisher (`polish_multiplicative_6d`) and multi-core CPU sweep CLI (`run_phase6d_cpu_sweep`).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import math
from pathlib import Path
import time
from typing import Sequence

from src.eda import extract_features
from src.models import Instruction, Puzzle, load_puzzles
from src.solvers.beam_mitm_4a import warmup_numba_4a
from src.solvers.dag_2b import factorize_int
from src.solvers.gpu_s3_lns_5b import prog_to_dag
from src.solvers.numba_gated_3b import _INT64_SAFE_LIMIT
from src.solvers.struct_dag_5a import (
    _bin_chain_steps,
    _extract_empirical_hubs,
    _extract_empirical_spine,
    mine_structured_blueprint_v2,
    solve_structured_v2,
)
from src.store import SolutionStore
from src.verifier import verify_program


def _strip_23(n: int) -> int:
    while n > 1 and (n & 1) == 0:
        n >>= 1
    while n > 1 and n % 3 == 0:
        n //= 3
    return n


def mine_multiplicative_and_relaxed_hubs_6d(
    puzzle: Puzzle,
    *,
    fac_cache: dict[int, tuple[int, ...]] | None = None,
    max_hubs: int = 8,
    max_spine: int = 8,
) -> tuple[list[int], list[int]]:
    """Mine shared multiplicative DAG hubs & spine nodes from smooth shifted factorizations,
    pairwise/3-way shifted GCDs, and relaxed-tolerance ratio clusters.

    Returns ``(big_hubs, med_spine)``.
    """
    ts = sorted(set(puzzle.remaining_targets))
    n = len(ts)
    if n < 2:
        return [], []
    if fac_cache is None:
        fac_cache = {}

    vlim = puzzle.value_limit
    starts = list(puzzle.starting_values)
    tset = set(ts) | set(starts)

    # 0-op and 1-op small shifts built from starts
    sh_set: set[int] = {0, 1, -1, 2, -2, 3, -3, 4, -4}
    for s in starts:
        sh_set.add(s)
        sh_set.add(-s)
        for s2 in starts:
            for v in (s + s2, s - s2, s2 - s, s * s2):
                if 1 <= v <= 250:
                    sh_set.add(v)
                    sh_set.add(-v)
    shifts = sorted(sh_set, key=lambda x: (abs(x), x))[:21]

    # 1. Smoothest shifted factorization per target (cap factorization work on huge targets)
    smooth_entries: list[tuple[int, int, int, tuple[int, ...]]] = []
    prime_tgts: dict[int, set[int]] = defaultdict(set)
    pp_tgts: dict[int, set[int]] = defaultdict(set)

    for idx, t in enumerate(ts):
        if t.bit_length() > 56:
            # On 57-60b random-like targets, only check 0 and tiny shifts to avoid slow Rho
            t_shifts = shifts[:7]
        else:
            t_shifts = shifts
        best: tuple[tuple[int, int, int], int, int, tuple[int, ...]] | None = None
        for sh in t_shifts:
            v = t + sh
            if v < 2 or v > vlim:
                continue
            fac = factorize_int(v, fac_cache)
            if not fac:
                continue
            mx = max(fac)
            sc = (mx.bit_length(), abs(sh), mx)
            if best is None or sc < best[0]:
                best = (sc, sh, v, fac)
                if mx <= 120 and abs(sh) <= 24:
                    break
        if best is not None:
            _, sh, v, fac = best
            smooth_entries.append((idx, sh, v, fac))
            cnt = Counter(fac)
            for pr, e in cnt.items():
                if pr >= 5:
                    prime_tgts[pr].add(idx)
                pe = pr
                for _ in range(e):
                    if 8 <= pe <= 100_000:
                        pp_tgts[pe].add(idx)
                    pe *= pr

    # 2. Pairwise GCD + odd/3-stripped core GCD across smoothest shifted targets
    hub_tgts: dict[int, set[int]] = defaultdict(set)
    m = len(smooth_entries)
    for i in range(m):
        i_idx, _, vi, _ = smooth_entries[i]
        for j in range(i + 1, m):
            j_idx, _, vj, _ = smooth_entries[j]
            g = math.gcd(vi, vj)
            if 50 <= g < min(vi, vj) and g <= vlim and g not in tset:
                hub_tgts[g].add(i_idx)
                hub_tgts[g].add(j_idx)
                gc = _strip_23(g)
                if 50 <= gc < g and gc not in tset:
                    hub_tgts[gc].add(i_idx)
                    hub_tgts[gc].add(j_idx)

    # 3. 3-way GCD intersections among top candidate hubs
    top_g = sorted(
        (g for g, idxs in hub_tgts.items() if len(idxs) >= 2 and g >= 100),
        key=lambda g: -(len(hub_tgts[g]) * g.bit_length()),
    )[:36]
    for i in range(len(top_g)):
        ga = top_g[i]
        for j in range(i + 1, len(top_g)):
            gb = top_g[j]
            g3 = math.gcd(ga, gb)
            if 50 <= g3 < min(ga, gb) and g3 not in tset:
                # Verify exact support across smooth_entries
                sup = {idx for idx, _, v, _ in smooth_entries if v % g3 == 0}
                if len(sup) >= 3:
                    hub_tgts[g3].update(sup)

    # 4. Raw shifted pairwise GCD (shifts[:9]) for medium/large shared factors >= 500
    raw_sh = shifts[:9]
    for i in range(n):
        ti = ts[i]
        if ti < 1_000:
            continue
        for j in range(i + 1, n):
            tj = ts[j]
            best_g = 0
            for sa in raw_sh:
                va = ti + sa
                if va < 500 or va > vlim:
                    continue
                for sb in raw_sh:
                    vb = tj + sb
                    if vb < 500 or vb > vlim:
                        continue
                    g = math.gcd(va, vb)
                    if 500 <= g < min(va, vb) and g <= vlim and g not in tset and g > best_g:
                        best_g = g
            if best_g >= 500:
                hub_tgts[best_g].add(i)
                hub_tgts[best_g].add(j)

    # 5. Relaxed-tolerance ratio/close-diff hubs (catches non-L1 shared offsets in 6K..65K)
    hub_scores: Counter[int] = Counter()
    for g, idxs in hub_tgts.items():
        if len(idxs) >= 2:
            hub_scores[g] += int(len(idxs) * (g.bit_length() ** 1.25))

    relaxed_votes: dict[int, set[int]] = defaultdict(set)
    for i in range(n):
        ti = ts[i]
        if ti < 50_000:
            continue
        for j in range(i + 1, n):
            tj = ts[j]
            q = (2 * tj + ti) // (2 * ti)
            if 1 <= q <= 64:
                err = abs(tj - q * ti)
                tol = min(65_000, max(256, ti // 80))
                if err <= tol:
                    den = 1 + q * q
                    x = (2 * (ti + q * tj) + den) // (2 * den)
                    if 50_000 <= x <= vlim and x not in tset:
                        relaxed_votes[x].add(i)
                        relaxed_votes[x].add(j)
    for x, idxs in relaxed_votes.items():
        if len(idxs) >= 2:
            # Check relaxed near-square root of x too
            r0 = math.isqrt(x)
            rr = r0 if abs(x - r0 * r0) <= abs(x - (r0 + 1) * (r0 + 1)) else (r0 + 1)
            if 200 <= rr <= 20_000_000 and abs(x - rr * rr) <= min(65_000, rr * 2) and rr not in tset:
                hub_scores[rr] += len(idxs) * rr.bit_length() * 2
            hub_scores[x] += len(idxs) * x.bit_length()

    # Deduplicate and rank big_hubs (>= 500)
    big_hubs: list[int] = []
    for g, _ in hub_scores.most_common(80):
        if g < 500 or g > vlim or g in tset:
            continue
        if any(
            abs(g - x) <= 2
            or (g > x and g % x == 0 and g // x <= 6)
            or (x > g and x % g == 0 and x // g <= 6)
            for x in big_hubs
        ):
            continue
        big_hubs.append(g)
        if len(big_hubs) >= max_hubs:
            break

    # Deduplicate and rank medium spine (7..50,000)
    spine_scores: Counter[int] = Counter()
    for pr, idxs in prime_tgts.items():
        if len(idxs) >= 3 and 7 <= pr <= 25_000 and pr not in tset:
            spine_scores[pr] += len(idxs) * pr.bit_length() * 12
    for pe, idxs in pp_tgts.items():
        if len(idxs) >= 3 and 25 <= pe <= 50_000 and pe not in tset:
            spine_scores[pe] += len(idxs) * pe.bit_length() * 10
    for g, idxs in hub_tgts.items():
        if 25 <= g <= 50_000 and len(idxs) >= 3 and g not in tset:
            spine_scores[g] += len(idxs) * g.bit_length() * 14

    med_spine: list[int] = []
    for v, _ in spine_scores.most_common(40):
        if v > vlim or v in tset or (v & (v - 1)) == 0:
            continue
        if any(
            (v > x and v % x == 0 and v // x <= 4) or (x > v and x % v == 0 and x // v <= 4)
            for x in med_spine
        ):
            continue
        med_spine.append(v)
        if len(med_spine) >= max_spine:
            break

    return big_hubs, med_spine


def polish_multiplicative_6d(
    puzzle: Puzzle,
    init_prog: Sequence[Instruction],
    *,
    bootstrap_rounds: int = 2,
    ruin_iters: int = 12,
    lns_time_cap: float = 18.0,
) -> tuple[list[Instruction], str]:
    """Strictly monotonic Smooth-Factor Multiplicative + Relaxed-Hub constructive & LNS polisher."""
    best_prog = list(init_prog)
    if (
        not puzzle.remaining_targets
        or puzzle.value_limit > _INT64_SAFE_LIMIT
        or puzzle.registers < 12
        or not best_prog
    ):
        return best_prog, "skip"

    fac_cache: dict[int, tuple[int, ...]] = {}
    bp = mine_structured_blueprint_v2(puzzle, fac_cache=fac_cache)
    m_hubs, m_spine = mine_multiplicative_and_relaxed_hubs_6d(puzzle, fac_cache=fac_cache)
    targets_set = set(puzzle.remaining_targets)

    best_dag = prog_to_dag(puzzle, best_prog).prune_to_targets()
    best_tag = "init"
    best_ops = len(best_prog)

    # Track top constructive DAG even if slightly worse than init so LNS can polish a fresh topology
    alt_dag = None
    alt_ops = 10**9
    alt_tag = ""

    def _try(prog: list[Instruction] | None, dag, tag: str) -> None:
        nonlocal best_prog, best_dag, best_tag, best_ops, alt_dag, alt_ops, alt_tag
        if prog is None or dag is None:
            return
        if not verify_program(puzzle, prog).valid:
            return
        lp = len(prog)
        if lp < best_ops:
            best_prog = prog
            best_dag = dag
            best_tag = tag
            best_ops = lp
        elif lp < alt_ops and lp <= best_ops + 5:
            alt_dag = dag
            alt_ops = lp
            alt_tag = tag

    master_root = bp.get("master_root")
    chain_set = set(_bin_chain_steps(master_root)) if master_root is not None else set()

    # 1. Fresh constructive rollouts seeded with mined multiplicative hubs & spine
    if m_hubs or m_spine:
        comb_sp0 = sorted(set(bp["mult_spine"]) | set(m_spine[:6]))[:8]
        fe_modes = ["joint"]
        if master_root is not None:
            fe_modes.insert(0, "master_chain_trim")
        for fe in fe_modes:
            for ord_m, sd in (("default", 7), ("random_tie", 19), ("random_tie", 43)):
                pr, dg = solve_structured_v2(
                    puzzle,
                    blueprint=bp,
                    override_spine=comb_sp0,
                    extra_hubs=m_hubs[:6],
                    frontend_mode=fe,
                    phase_b_order=ord_m,
                    prebuild_l2=True,
                    prebuild_hubs=True,
                    lns_passes=0,
                    seed=sd,
                    fac_cache=fac_cache,
                    return_dag=True,
                )
                _try(pr, dg, f"m6d_{fe[:2]}_{ord_m[:3]}_s{sd}")

    # 2. Iterative Empirical + Mined-Hub Re-Bootstrapping
    for b_rnd in range(bootstrap_rounds):
        src_dag = best_dag
        emp_sp = _extract_empirical_spine(src_dag, targets_set, bp["l1_roots"], max_nodes=8, exclude_set=chain_set)
        emp_hubs = _extract_empirical_hubs(src_dag, targets_set, bp["l1_roots"], bp["l2_prods"], max_hubs=5)
        comb_sp = sorted(set(emp_sp) | set(m_spine[:4]))[:8]
        comb_hubs = sorted(set(emp_hubs) | set(m_hubs[:5]))[:7]
        fe = "master_chain_trim" if master_root is not None else "joint"
        for ord_m, sd in (("default", 11 + b_rnd * 17), ("random_tie", 31 + b_rnd * 23)):
            pr, dg = solve_structured_v2(
                puzzle,
                blueprint=bp,
                override_spine=comb_sp,
                extra_hubs=comb_hubs,
                frontend_mode=fe,
                phase_b_order=ord_m,
                prebuild_l2=True,
                prebuild_hubs=True,
                lns_passes=0,
                seed=sd,
                fac_cache=fac_cache,
                return_dag=True,
            )
            _try(pr, dg, f"m6d_b{b_rnd}_{ord_m[:3]}")

    # 3. Deep Ruin-and-Recreate + Super-LNS polish on best_dag (and on fresh alt_dag if close!)
    p_pol, d_pol = solve_structured_v2(
        puzzle,
        blueprint=bp,
        init_dag=best_dag,
        lns_passes=3,
        do_deep_lns=True,
        ruin_iters=ruin_iters,
        us_wr_lns=1,
        lns_time_cap=lns_time_cap,
        fac_cache=fac_cache,
        return_dag=True,
    )
    _try(p_pol, d_pol, f"{best_tag}+pol6d")

    if alt_dag is not None and alt_ops <= best_ops + 5:
        p_alt, d_alt = solve_structured_v2(
            puzzle,
            blueprint=bp,
            init_dag=alt_dag,
            lns_passes=2,
            do_deep_lns=True,
            ruin_iters=max(6, ruin_iters // 2),
            us_wr_lns=1,
            lns_time_cap=max(8.0, lns_time_cap * 0.5),
            fac_cache=fac_cache,
            return_dag=True,
        )
        _try(p_alt, d_alt, f"{alt_tag}+pol6d")

    return best_prog, best_tag


def _worker_6d(args: tuple[Puzzle, list[Instruction], int, int, float]) -> tuple[str, int, list[Instruction], str, float]:
    puzzle, init_prog, bootstrap_rounds, ruin_iters, lns_time_cap = args
    t0 = time.perf_counter()
    new_prog, tag = polish_multiplicative_6d(
        puzzle,
        init_prog,
        bootstrap_rounds=bootstrap_rounds,
        ruin_iters=ruin_iters,
        lns_time_cap=lns_time_cap,
    )
    return puzzle.id, len(init_prog), new_prog, tag, time.perf_counter() - t0


def run_phase6d_cpu_sweep(
    puzzles_csv: Path,
    store_dir: Path,
    *,
    family: str = "multiplicative_or_dense_dag",
    min_bits: int = 10,
    max_bits: int = 64,
    non_l1_only: bool = False,
    only_ids: set[str] | None = None,
    start_idx: int = 0,
    limit: int = 0,
    workers: int = 8,
    bootstrap_rounds: int = 2,
    ruin_iters: int = 12,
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
        if fam == "tiny":
            continue
        if family != "all" and fam != family:
            if family == "structured" and fam in ("shared_dag", "multiplicative_or_dense_dag", "mixed_dag"):
                pass
            elif family == "mixed_shared" and fam in ("shared_dag", "mixed_dag"):
                pass
            else:
                continue
        mb = max(t.bit_length() for t in p.remaining_targets)
        if mb < min_bits or mb > max_bits:
            continue
        if non_l1_only:
            bp = mine_structured_blueprint_v2(p)
            if bp.get("l1_roots"):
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

    tasks: list[tuple[Puzzle, list[Instruction], int, int, float]] = []
    for p in selected:
        rec = store.get(p.id)
        if rec is None:
            continue
        tasks.append((p, rec.program, bootstrap_rounds, ruin_iters, lns_time_cap))

    print(
        f"[phase6d_cpu] family={family} bits=[{min_bits}..{max_bits}] n={len(tasks)} "
        f"workers={workers} ruin_iters={ruin_iters} cap={lns_time_cap:.0f}s",
        flush=True,
    )
    t_all = time.perf_counter()
    improved = 0
    saved = 0
    done = 0

    if workers <= 1:
        warmup_numba_4a()
        for t in tasks:
            pid, old_s, new_prog, tag, dt = _worker_6d(t)
            done += 1
            if len(new_prog) < old_s:
                ur = store.update(by_id[pid], new_prog, solver=f"phase6d_{tag}")
                if ur.status in ("improved", "added"):
                    d = old_s - len(new_prog)
                    improved += 1
                    saved += d
                    print(
                        f"[{done:4d}/{len(tasks)}] {pid}: {old_s:3d} -> {len(new_prog):3d} (-{d:2d}) "
                        f"| {dt:4.1f}s | {tag} | cum=-{saved}",
                        flush=True,
                    )
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=warmup_numba_4a) as ex:
            futs = [ex.submit(_worker_6d, t) for t in tasks]
            for fut in as_completed(futs):
                pid, old_s, new_prog, tag, dt = fut.result()
                done += 1
                if len(new_prog) < old_s:
                    ur = store.update(by_id[pid], new_prog, solver=f"phase6d_{tag}")
                    if ur.status in ("improved", "added"):
                        d = old_s - len(new_prog)
                        improved += 1
                        saved += d
                        print(
                            f"[{done:4d}/{len(tasks)}] {pid}: {old_s:3d} -> {len(new_prog):3d} (-{d:2d}) "
                            f"| {dt:4.1f}s | {tag} | cum=-{saved}",
                            flush=True,
                        )
                        continue
                if done % 20 == 0 or done == len(tasks):
                    el = time.perf_counter() - t_all
                    rate = done / max(el, 1e-6)
                    eta = (len(tasks) - done) / max(rate, 1e-6)
                    print(
                        f"[{done:4d}/{len(tasks)}] progress | imp={improved} cum_saved=-{saved} "
                        f"| elapsed={el:.0f}s eta={eta:.0f}s",
                        flush=True,
                    )

    new_total = int(store.summary(all_puzzles)["total_steps"])
    print(
        f"[phase6d_cpu] DONE in {time.perf_counter()-t_all:.1f}s | "
        f"improved={improved}/{len(tasks)} saved=-{saved} | NEW TOTAL={new_total:,}",
        flush=True,
    )
    return {"improved": improved, "saved": saved, "total_steps": new_total}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Phase 6D Smooth-Factor Multiplicative & Relaxed-Hub DAG Solver")
    ap.add_argument("--puzzles", type=Path, default=Path("data/puzzles.csv"))
    ap.add_argument("--store", type=Path, default=Path("best_solutions/scored"))
    ap.add_argument("--family", type=str, default="multiplicative_or_dense_dag")
    ap.add_argument("--min-bits", type=int, default=10)
    ap.add_argument("--max-bits", type=int, default=64)
    ap.add_argument("--non-l1-only", action="store_true")
    ap.add_argument("--only", type=str, default=None)
    ap.add_argument("--start-idx", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--bootstrap-rounds", type=int, default=2)
    ap.add_argument("--ruin-iters", type=int, default=12)
    ap.add_argument("--lns-time-cap", type=float, default=18.0)
    args = ap.parse_args(argv)
    only_set = {x.strip() for x in args.only.split(",") if x.strip()} if args.only else None
    run_phase6d_cpu_sweep(
        args.puzzles,
        args.store,
        family=args.family,
        min_bits=args.min_bits,
        max_bits=args.max_bits,
        non_l1_only=args.non_l1_only,
        only_ids=only_set,
        start_idx=args.start_idx,
        limit=args.limit,
        workers=args.workers,
        bootstrap_rounds=args.bootstrap_rounds,
        ruin_iters=args.ruin_iters,
        lns_time_cap=args.lns_time_cap,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
