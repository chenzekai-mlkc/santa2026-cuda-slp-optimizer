"""Phase 6C — CPU Multi-Core Structured Hidden-Hub, Re-Bootstrapping & Deep Ruin-Recreate Polisher.

Targets structured and small/medium puzzles (<45b and medium shared/dense/mixed DAGs) on CPU
cores concurrently with GPU Tracks 6A/6B:
1. Hidden-Hub Mining (`mine_extra_hidden_hubs_6c`): pairwise GCD hubs (>= 64) + multi-target
   exact-divisor intersection hubs `h = (t + s) // d` (d in 2..32).
2. Iterative Multi-Round Empirical Spine/Hub Re-Bootstrapping: extracts empirical spine & hub
   intermediates from the current best DAG, merges them with mined hidden hubs, and re-solves
   via `solve_structured_v2` across multiple Phase-B orderings.
3. Deep Ruin-and-Recreate + Super-LNS polish (`ruin_iters=12`, `lns_passes=3`).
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


def mine_extra_hidden_hubs_6c(puzzle: Puzzle, *, max_hubs: int = 6) -> list[int]:
    """Mine hidden medium/small GCD hubs (>= 64) and multi-target B1 exact-divisor hubs (t + s) / d."""
    ts = sorted(set(puzzle.remaining_targets))
    if len(ts) < 2:
        return []
    tset = set(ts) | set(puzzle.starting_values)
    k = len(ts)
    starts = list(puzzle.starting_values)
    shifts = sorted(set([0, 1, -1, 2, -2, 3, -3, 4, -4] + starts[:4] + [-s for s in starts[:4]]))

    scores: Counter[int] = Counter()

    # 1. Pairwise GCD >= 64 (captures shared medium/small factors missed by large-root mining)
    for i in range(k):
        ti = ts[i]
        for j in range(i + 1, k):
            g = math.gcd(ti, ts[j])
            if 64 <= g < ti and g not in tset:
                scores[g] += g.bit_length()

    # 2. Multi-target B1 exact-divisor intersection hubs: h = (t + s) // d
    hub_t: dict[int, set[int]] = defaultdict(set)
    vlim = puzzle.value_limit
    for idx, t in enumerate(ts):
        for s in shifts[:9]:
            v = t + s
            if v <= 100 or v > vlim:
                continue
            for d in range(2, 33):
                if v % d == 0:
                    h = v // d
                    if 64 <= h <= vlim and h not in tset:
                        hub_t[h].add(idx)

    for h, idxs in hub_t.items():
        if len(idxs) >= 2:
            scores[h] += len(idxs) * h.bit_length() * 2

    ranked = [h for h, _ in scores.most_common(24)]
    picked: list[int] = []
    for h in ranked:
        if any(abs(h - x) <= 2 or (h > x and h % x == 0 and h // x <= 8) for x in picked):
            continue
        picked.append(h)
        if len(picked) >= max_hubs:
            break
    return picked


def polish_structured_6c(
    puzzle: Puzzle,
    init_prog: Sequence[Instruction],
    *,
    bootstrap_rounds: int = 2,
    ruin_iters: int = 12,
    lns_time_cap: float = 22.0,
) -> tuple[list[Instruction], str]:
    """Strictly monotonic structured hidden-hub + empirical re-bootstrapping + deep ruin-and-recreate."""
    best_prog = list(init_prog)
    if (
        not puzzle.remaining_targets
        or puzzle.value_limit > _INT64_SAFE_LIMIT
        or puzzle.registers < 12
        or not best_prog
    ):
        return best_prog, "skip"

    bp = mine_structured_blueprint_v2(puzzle)
    extra_6c = mine_extra_hidden_hubs_6c(puzzle)
    targets_set = set(puzzle.remaining_targets)
    fac_cache: dict[int, tuple[int, ...]] = {}

    best_dag = prog_to_dag(puzzle, best_prog).prune_to_targets()
    best_tag = "init"

    def _try(prog: list[Instruction] | None, dag, tag: str) -> None:
        nonlocal best_prog, best_dag, best_tag
        if prog is not None and len(prog) < len(best_prog) and verify_program(puzzle, prog).valid:
            best_prog = prog
            best_dag = dag
            best_tag = tag

    # 1. Iterative multi-round Empirical Spine/Hub Re-Bootstrapping
    master_root = bp.get("master_root")
    chain_set = set(_bin_chain_steps(master_root)) if master_root is not None else set()
    for b_rnd in range(bootstrap_rounds):
        emp_sp = _extract_empirical_spine(best_dag, targets_set, bp["l1_roots"], max_nodes=8, exclude_set=chain_set)
        emp_hubs = _extract_empirical_hubs(best_dag, targets_set, bp["l1_roots"], bp["l2_prods"], max_hubs=5)
        comb_hubs = sorted(set(emp_hubs) | set(extra_6c[:4]))[:6]
        fe = "master_chain_trim" if master_root is not None else "joint"
        for ord_m, sd in (("default", 7 + b_rnd * 13), ("random_tie", 29 + b_rnd * 17), ("l2_grouped", 37)):
            if ord_m == "l2_grouped" and not bp.get("l2_groups"):
                continue
            pr, dg = solve_structured_v2(
                puzzle,
                blueprint=bp,
                override_spine=emp_sp,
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
            _try(pr, dg, f"b{b_rnd}_{ord_m}")

    # 2. Deep Ruin-and-Recreate + Super-LNS polish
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
    _try(p_pol, d_pol, f"{best_tag}+pol6c")
    return best_prog, best_tag


def _worker_6c(args: tuple[Puzzle, list[Instruction], int, int, float]) -> tuple[str, int, list[Instruction], str, float]:
    puzzle, init_prog, bootstrap_rounds, ruin_iters, lns_time_cap = args
    t0 = time.perf_counter()
    new_prog, tag = polish_structured_6c(
        puzzle,
        init_prog,
        bootstrap_rounds=bootstrap_rounds,
        ruin_iters=ruin_iters,
        lns_time_cap=lns_time_cap,
    )
    return puzzle.id, len(init_prog), new_prog, tag, time.perf_counter() - t0


def run_phase6c_cpu_sweep(
    puzzles_csv: Path,
    store_dir: Path,
    *,
    family: str = "structured",
    min_bits: int = 6,
    max_bits: int = 44,
    only_ids: set[str] | None = None,
    start_idx: int = 0,
    limit: int = 0,
    workers: int = 8,
    bootstrap_rounds: int = 2,
    ruin_iters: int = 12,
    lns_time_cap: float = 22.0,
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
            else:
                continue
        mb = max(t.bit_length() for t in p.remaining_targets)
        if mb < min_bits or mb > max_bits:
            continue
        selected.append(p)

    # Sort highest-step puzzles first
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
        f"[phase6c_cpu] family={family} bits=[{min_bits}..{max_bits}] n={len(tasks)} "
        f"workers={workers} ruin_iters={ruin_iters} cap={lns_time_cap:.0f}s",
        flush=True,
    )
    t_all = time.perf_counter()
    improved = 0
    saved = 0
    done = 0

    if workers <= 1:
        warmup_numba_4a()
        results_iter = (_worker_6c(t) for t in tasks)
        for pid, old_s, new_prog, tag, dt in results_iter:
            done += 1
            if len(new_prog) < old_s:
                ur = store.update(by_id[pid], new_prog, solver=f"phase6c_{tag}")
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
            futs = [ex.submit(_worker_6c, t) for t in tasks]
            for fut in as_completed(futs):
                pid, old_s, new_prog, tag, dt = fut.result()
                done += 1
                if len(new_prog) < old_s:
                    ur = store.update(by_id[pid], new_prog, solver=f"phase6c_{tag}")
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
                if done % 25 == 0 or done == len(tasks):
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
        f"[phase6c_cpu] DONE in {time.perf_counter()-t_all:.1f}s | "
        f"improved={improved}/{len(tasks)} saved=-{saved} | NEW TOTAL={new_total:,}",
        flush=True,
    )
    return {"improved": improved, "saved": saved, "total_steps": new_total}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Phase 6C CPU Multi-Core Structured Hidden-Hub & Deep LNS Polisher")
    ap.add_argument("--puzzles", type=Path, default=Path("data/puzzles.csv"))
    ap.add_argument("--store", type=Path, default=Path("best_solutions/scored"))
    ap.add_argument("--family", type=str, default="structured")
    ap.add_argument("--min-bits", type=int, default=6)
    ap.add_argument("--max-bits", type=int, default=44)
    ap.add_argument("--only", type=str, default=None)
    ap.add_argument("--start-idx", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--bootstrap-rounds", type=int, default=2)
    ap.add_argument("--ruin-iters", type=int, default=12)
    ap.add_argument("--lns-time-cap", type=float, default=22.0)
    args = ap.parse_args(argv)
    only_set = {x.strip() for x in args.only.split(",") if x.strip()} if args.only else None
    run_phase6c_cpu_sweep(
        args.puzzles,
        args.store,
        family=args.family,
        min_bits=args.min_bits,
        max_bits=args.max_bits,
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
