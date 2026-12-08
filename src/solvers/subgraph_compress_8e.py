"""Phase 8E — Exact Lossless Subgraph Interface Compression (Value-Cutoff & Shared-Trunk).

Empirically discovered during Phase 8 Gate-0 validation:
  1. Across all 984 non-tiny Phase 7 champions (`138,160` ops), low-bit subgraphs
     (`<= 65,536` and `<= 1,048,576`) contain `4,539` and `10,493` pure stepping-stone ops
     (`|S| - |I(S)|`) built piecemeal by earlier greedy/Phase-B passes.
  2. High-fanout shared trunks (`S_trunk = closed({u : fanout(u) >= k})`) are locked inside
     the full high-bit DAG because single-target LNS never rips up `fanout >= 2` nodes.
  3. Extracting ANY downward-closed subgraph `S` together with its exact interface `I(S)`
     (nodes in `S` that are puzzle targets or consumed by `D \\ S`) turns `S` into a compact,
     self-contained multi-target sub-puzzle `P_sub = Puzzle(starts, I(S), vlim, regs)` where:
       - Existing `orig_sub` seeds `solve_structured_v2(init_dag=orig_sub)` and lightweight
         GPU `batch_cone_lns_gpu_6b(log_m_s3=23..25)` so coupled-cone `Dep(u)` directly
         rewrites internal trunk nodes without disturbing a single `D \\ S` high-bit op;
       - Fresh multi-basis `4A` (`init_base_size=0/4/8`) + `struct_v2` can freely reorder
         and co-synthesize `I(S)`;
       - Strictly smaller sub-DAGs splice back under `D \\ S` by value mapping, compile via
         `reorder_dag_min_peak` + `compile_best_ssa`, and are gated by exact `verify_program`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import time
from typing import Sequence

from src.eda import extract_features
from src.models import Instruction, Puzzle, load_puzzles
from src.solvers.beam_mitm_4a import solve_beam_mitm_4a, warmup_numba_4a
from src.solvers.gpu_b3_mitm_6a import batch_cone_lns_gpu_6b, cuda_available
from src.solvers.gpu_s3_lns_5b import prog_to_dag
from src.solvers.joint_gpu_mitm_7c import reorder_dag_min_peak
from src.solvers.numba_gated_3b import _INT64_SAFE_LIMIT, compile_best_ssa
from src.solvers.ssa_dag import SSADag
from src.solvers.struct_dag_5a import solve_structured_v2
from src.store import SolutionStore
from src.verifier import verify_program


DEFAULT_VALUE_CUTOFFS: tuple[tuple[int, str], ...] = (
    (1_024, "c1k"),
    (4_096, "c4k"),
    (16_384, "c16k"),
    (65_536, "c64k"),
    (262_144, "c256k"),
    (1_048_576, "c1m"),
    (16_777_216, "c16m"),
)


def extract_closed_subdag_8e(
    puzzle: Puzzle,
    dag: SSADag,
    seed_ids: set[int],
    tset: set[int],
    *,
    label: str = "sub",
    min_ops: int = 6,
    min_slack: int = 2,
) -> tuple[set[int], tuple[int, ...], SSADag, Puzzle] | None:
    """Close `seed_ids` downward under all ancestors (so inputs are strictly `starting_values`)
    and extract its exact interface `I(S)` and standalone sub-puzzle `(closed, if_vals, orig_sub, sub_puz)`.
    """
    closed: set[int] = set()
    stk = list(seed_ids)
    while stk:
        u = stk.pop()
        if u < dag.n_starts or u in closed:
            continue
        closed.add(u)
        nd = dag.nodes[u]
        if nd.op is not None:
            if nd.src1 >= dag.n_starts:
                stk.append(nd.src1)
            if nd.src2 >= dag.n_starts:
                stk.append(nd.src2)

    if len(closed) < min_ops:
        return None

    iface: set[int] = set()
    for u in closed:
        if dag.nodes[u].val in tset:
            iface.add(u)
    for u in range(dag.n_starts, len(dag.nodes)):
        if u not in closed:
            nd = dag.nodes[u]
            if nd.src1 in closed:
                iface.add(nd.src1)
            if nd.src2 in closed:
                iface.add(nd.src2)

    starts_set = set(puzzle.starting_values)
    if_vals = tuple(sorted({dag.nodes[u].val for u in iface} - starts_set))
    if len(if_vals) < 3 or (len(closed) - len(if_vals)) < min_slack:
        return None

    sub_puz = Puzzle(
        id=f"{puzzle.id}_{label}",
        starting_values=puzzle.starting_values,
        targets=if_vals,
        value_limit=puzzle.value_limit,
        registers=puzzle.registers,
    )
    orig_sub = SSADag(sub_puz)
    o2n: dict[int, int] = {i: i for i in range(dag.n_starts)}
    for u in sorted(closed):
        nd = dag.nodes[u]
        o2n[u] = orig_sub.add_op(nd.op, o2n[nd.src1], o2n[nd.src2])  # type: ignore[arg-type]

    return closed, if_vals, orig_sub, sub_puz


def splice_subgraph_8e(
    puzzle: Puzzle,
    orig_dag: SSADag,
    sub_dag: SSADag,
    closed_ids: set[int],
) -> list[Instruction] | None:
    """Losslessly splice `sub_dag` in place of `closed_ids` underneath `orig_dag \\ closed_ids`,
    rewiring all outgoing consumers by exact value, compiling with `reorder_dag_min_peak`, and
    verifying with `verify_program`.
    """
    new_dag = SSADag(puzzle)
    sub_map: dict[int, int] = {i: i for i in range(sub_dag.n_starts)}
    for i in range(sub_dag.n_starts, len(sub_dag.nodes)):
        nd = sub_dag.nodes[i]
        sub_map[i] = new_dag.add_op(nd.op, sub_map[nd.src1], sub_map[nd.src2])  # type: ignore[arg-type]

    old_to_new: dict[int, int] = {i: i for i in range(orig_dag.n_starts)}
    for u in range(orig_dag.n_starts, len(orig_dag.nodes)):
        val = orig_dag.nodes[u].val
        if u in closed_ids:
            if val in new_dag.val_to_node:
                old_to_new[u] = new_dag.val_to_node[val]
        else:
            nd = orig_dag.nodes[u]
            if nd.src1 not in old_to_new or nd.src2 not in old_to_new:
                return None
            old_to_new[u] = new_dag.add_op(nd.op, old_to_new[nd.src1], old_to_new[nd.src2])  # type: ignore[arg-type]

    if any(t not in new_dag.val_to_node for t in puzzle.remaining_targets):
        return None

    pruned = reorder_dag_min_peak(new_dag.prune_to_targets(), trials=10, seed=7)
    prog = compile_best_ssa(puzzle, pruned)
    if prog is not None and verify_program(puzzle, prog).valid:
        return prog
    return None


def _fanout_seed_ids(dag: SSADag, min_fanout: int, tset: set[int]) -> set[int]:
    n = len(dag.nodes)
    fo = [0] * n
    for i in range(dag.n_starts, n):
        nd = dag.nodes[i]
        fo[nd.src1] += 1
        if nd.src2 != nd.src1:
            fo[nd.src2] += 1
    return {i for i in range(dag.n_starts, n) if fo[i] >= min_fanout and dag.nodes[i].val not in tset}


def compress_subgraphs_8e(
    puzzle: Puzzle,
    init_prog: Sequence[Instruction],
    *,
    cutoffs: Sequence[tuple[int, str]] = DEFAULT_VALUE_CUTOFFS,
    fanouts: Sequence[int] = (4, 3, 2),
    use_gpu_sub_lns: bool = False,
    gpu_sub_budget: float = 3.0,
    cpu_lns_cap: float = 2.0,
    max_rounds: int = 2,
) -> tuple[list[Instruction], str]:
    """Track 8E Lossless Subgraph Interface Compression (Value-Cutoffs + Shared Fanout Trunks).

    Strictly monotonic against `init_prog`: every candidate is spliced, compiled, and gated
    through exact `verify_program`.
    """
    best_prog = list(init_prog)
    best_tags: list[str] = []

    if (
        not puzzle.remaining_targets
        or not best_prog
        or puzzle.value_limit > _INT64_SAFE_LIMIT
        or puzzle.registers < 12
    ):
        return best_prog, "skip"

    can_gpu = bool(use_gpu_sub_lns and cuda_available())
    dag = reorder_dag_min_peak(prog_to_dag(puzzle, best_prog).prune_to_targets(), trials=10, seed=7)
    tset = set(puzzle.remaining_targets)

    # Check if min_peak compilation alone shaves any spill ops
    re_p = compile_best_ssa(puzzle, dag)
    if re_p is not None and len(re_p) < len(best_prog) and verify_program(puzzle, re_p).valid:
        best_prog = re_p
        best_tags.append("minpeak")

    for rnd in range(max_rounds):
        improved_round = False
        seen_ifaces: set[frozenset[int]] = set()

        # Build ordered schedule of subgraph specs: low-value cutoffs first, then fanout trunks
        spec_list: list[tuple[str, bool, int]] = [(lbl, True, cut) for cut, lbl in cutoffs]
        spec_list.extend((f"fo{mf}", False, mf) for mf in fanouts)

        for lbl, is_val_cut, param in spec_list:
            if is_val_cut:
                seed_ids = {i for i in range(dag.n_starts, len(dag.nodes)) if dag.nodes[i].val <= param}
            else:
                seed_ids = _fanout_seed_ids(dag, param, tset)

            ext = extract_closed_subdag_8e(puzzle, dag, seed_ids, tset, label=lbl)
            if ext is None:
                continue
            closed, if_vals, orig_sub, sub_puz = ext
            fs = frozenset(if_vals)
            if fs in seen_ifaces:
                continue
            seen_ifaces.add(fs)

            c_old = len(closed)
            mb_sub = max(v.bit_length() for v in if_vals)
            orig_sub_prog = compile_best_ssa(sub_puz, orig_sub)
            best_sub: list[Instruction] | None = (
                orig_sub_prog
                if (
                    orig_sub_prog is not None
                    and len(orig_sub_prog) <= c_old
                    and verify_program(sub_puz, orig_sub_prog).valid
                )
                else None
            )
            best_sub_len = len(best_sub) if best_sub is not None else c_old

            # 1. Seeded struct_v2 LNS directly on `orig_sub` (preserves existing sharing!)
            pr_seed = solve_structured_v2(
                sub_puz,
                init_dag=orig_sub,
                lns_passes=3,
                do_deep_lns=True,
                ruin_iters=8,
                us_wr_lns=1,
                lns_time_cap=cpu_lns_cap,
                seed=7 + rnd * 13,
            )
            if pr_seed is not None and len(pr_seed) < best_sub_len and verify_program(sub_puz, pr_seed).valid:
                best_sub = pr_seed
                best_sub_len = len(pr_seed)

            # 2. Fresh multi-base 4A beam (init_base_size=0/4/8) on <= 26b interfaces
            if mb_sub <= 26 and len(if_vals) <= 64:
                for ib, sd in ((0, 7 + rnd * 11), (4, 19 + rnd * 11), (8, 43 + rnd * 11)):
                    pr4 = solve_beam_mitm_4a(sub_puz, init_base_size=ib, beam_w=96, seed=sd)
                    if pr4 is not None and len(pr4) < best_sub_len and verify_program(sub_puz, pr4).valid:
                        best_sub = pr4
                        best_sub_len = len(pr4)

            # 3. Fresh struct_v2 (`cheapest` & `random_tie`) on <= 20b small-constant pools
            if is_val_cut and param <= 262_144 and len(if_vals) <= 64:
                for ord_m, sd in (("cheapest", 7 + rnd * 17), ("random_tie", 23 + rnd * 17)):
                    pr_st = solve_structured_v2(
                        sub_puz,
                        phase_b_order=ord_m,
                        lns_passes=2,
                        do_deep_lns=True,
                        ruin_iters=4,
                        lns_time_cap=max(1.2, cpu_lns_cap * 0.75),
                        seed=sd,
                    )
                    if pr_st is not None and len(pr_st) < best_sub_len and verify_program(sub_puz, pr_st).valid:
                        best_sub = pr_st
                        best_sub_len = len(pr_st)

            # 4. Lightweight GPU Cone-LNS (`log_m_s3=23..28`) directly on `best_sub`
            if can_gpu and best_sub is not None:
                log_m = 23 if mb_sub <= 24 else (25 if mb_sub <= 34 else 28)
                pol = batch_cone_lns_gpu_6b(sub_puz, best_sub, log_m_s3=log_m, time_budget=gpu_sub_budget)
                if len(pol) < best_sub_len and verify_program(sub_puz, pol).valid:
                    best_sub = pol
                    best_sub_len = len(pol)

            # Splice strictly improved subgraph back under `orig_dag \ closed`
            if best_sub is not None and best_sub_len < c_old:
                sub_dag = prog_to_dag(sub_puz, best_sub).prune_to_targets()
                spliced = splice_subgraph_8e(puzzle, dag, sub_dag, closed)
                if spliced is not None and len(spliced) < len(best_prog):
                    best_tags.append(f"{lbl}({c_old}->{best_sub_len})")
                    best_prog = spliced
                    dag = reorder_dag_min_peak(prog_to_dag(puzzle, best_prog).prune_to_targets(), trials=8, seed=7)
                    improved_round = True

        if not improved_round:
            break

    tag_str = "+".join(best_tags[:4]) if best_tags else "init"
    return best_prog, tag_str


def _worker_8e_cpu(
    args: tuple[Puzzle, list[Instruction], float, int],
) -> tuple[str, int, list[Instruction], str, float]:
    puzzle, init_prog, cpu_lns_cap, max_rounds = args
    t0 = time.perf_counter()
    new_prog, tag = compress_subgraphs_8e(
        puzzle,
        init_prog,
        use_gpu_sub_lns=False,
        cpu_lns_cap=cpu_lns_cap,
        max_rounds=max_rounds,
    )
    return puzzle.id, len(init_prog), new_prog, tag, time.perf_counter() - t0


def run_phase8e_sweep(
    puzzles_csv: Path,
    store_dir: Path,
    *,
    mode: str = "cpu",
    family: str = "all",
    min_bits: int = 10,
    max_bits: int = 64,
    only_ids: set[str] | None = None,
    start_idx: int = 0,
    limit: int = 0,
    workers: int = 6,
    cpu_lns_cap: float = 2.0,
    gpu_sub_budget: float = 3.0,
    max_rounds: int = 2,
) -> dict[str, int]:
    """Run Track 8E Lossless Subgraph Interface Compression sweep (CPU multi-core or GPU sub-cone)."""
    all_puzzles = load_puzzles(puzzles_csv)
    by_id = {p.id: p for p in all_puzzles}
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

    # Prioritize highest step counts first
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
        f"[phase8e_{mode}] family={family} bits=[{min_bits}..{max_bits}] n={len(selected)} "
        f"workers={workers if mode == 'cpu' else 1} max_rounds={max_rounds}",
        flush=True,
    )
    t_all = time.perf_counter()
    improved = 0
    saved = 0

    if mode == "cpu" and workers > 1:
        tasks = []
        for p in selected:
            rec = store.get(p.id)
            if rec is not None:
                tasks.append((p, list(rec.program), cpu_lns_cap, max_rounds))
        done_cnt = 0
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_worker_8e_cpu, t) for t in tasks]
            for fut in as_completed(futs):
                done_cnt += 1
                pid, old_s, new_p, tag, dt = fut.result()
                if len(new_p) < old_s:
                    ur = store.update(by_id[pid], new_p, solver=f"phase8e_cpu_{tag}")
                    if ur.status == "improved":
                        d = old_s - len(new_p)
                        improved += 1
                        saved += d
                        print(
                            f"[{done_cnt:4d}/{len(tasks)}] {pid}: {old_s:3d} -> {len(new_p):3d} (-{d:2d}) "
                            f"| {dt:4.1f}s | {tag} | cum=-{saved}",
                            flush=True,
                        )
                        continue
                if done_cnt % 25 == 0 or done_cnt == len(tasks):
                    el = time.perf_counter() - t_all
                    eta = (len(tasks) - done_cnt) / max(done_cnt / max(el, 1e-6), 1e-6)
                    print(
                        f"[{done_cnt:4d}/{len(tasks)}] progress | imp={improved} cum=-{saved} "
                        f"| elapsed={el:.0f}s eta={eta:.0f}s",
                        flush=True,
                    )
    else:
        for idx, p in enumerate(selected, 1):
            rec = store.get(p.id)
            if rec is None:
                continue
            old_s = rec.steps
            t0 = time.perf_counter()
            new_p, tag = compress_subgraphs_8e(
                p,
                rec.program,
                use_gpu_sub_lns=(mode == "gpu"),
                gpu_sub_budget=gpu_sub_budget,
                cpu_lns_cap=cpu_lns_cap,
                max_rounds=max_rounds,
            )
            dt = time.perf_counter() - t0
            if len(new_p) < old_s:
                ur = store.update(p, new_p, solver=f"phase8e_{mode}_{tag}")
                if ur.status == "improved":
                    d = old_s - len(new_p)
                    improved += 1
                    saved += d
                    print(
                        f"[{idx:4d}/{len(selected)}] {p.id}: {old_s:3d} -> {len(new_p):3d} (-{d:2d}) "
                        f"| {dt:4.1f}s | {tag} | cum=-{saved}",
                        flush=True,
                    )
                    continue
            if idx % 20 == 0 or idx == len(selected):
                el = time.perf_counter() - t_all
                eta = (len(selected) - idx) / max(idx / max(el, 1e-6), 1e-6)
                print(
                    f"[{idx:4d}/{len(selected)}] progress | imp={improved} cum=-{saved} "
                    f"| elapsed={el:.0f}s eta={eta:.0f}s",
                    flush=True,
                )

    new_total = int(store.summary(all_puzzles)["total_steps"])
    print(
        f"[phase8e_{mode}] DONE in {time.perf_counter()-t_all:.1f}s | "
        f"improved={improved}/{len(selected)} saved=-{saved} | NEW TOTAL={new_total:,}",
        flush=True,
    )
    return {"improved": improved, "saved": saved, "total_steps": new_total}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Phase 8E Lossless Subgraph Interface Compression")
    ap.add_argument("--puzzles", type=Path, default=Path("data/puzzles.csv"))
    ap.add_argument("--store", type=Path, default=Path("best_solutions/scored"))
    ap.add_argument("--mode", type=str, default="cpu", choices=["cpu", "gpu"])
    ap.add_argument("--family", type=str, default="all")
    ap.add_argument("--min-bits", type=int, default=10)
    ap.add_argument("--max-bits", type=int, default=64)
    ap.add_argument("--only", type=str, default=None)
    ap.add_argument("--start-idx", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--cpu-lns-cap", type=float, default=2.0)
    ap.add_argument("--gpu-sub-budget", type=float, default=3.0)
    ap.add_argument("--max-rounds", type=int, default=2)
    args = ap.parse_args(argv)
    only_set = {x.strip() for x in args.only.split(",") if x.strip()} if args.only else None
    run_phase8e_sweep(
        args.puzzles,
        args.store,
        mode=args.mode,
        family=args.family,
        min_bits=args.min_bits,
        max_bits=args.max_bits,
        only_ids=only_set,
        start_idx=args.start_idx,
        limit=args.limit,
        workers=args.workers,
        cpu_lns_cap=args.cpu_lns_cap,
        gpu_sub_budget=args.gpu_sub_budget,
        max_rounds=args.max_rounds,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
