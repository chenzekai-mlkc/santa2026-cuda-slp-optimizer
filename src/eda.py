from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

from .models import Puzzle, load_puzzles, load_submission_raw
from .store import SolutionStore
from .verifier import SubmissionVerificationResult, verify_submission_csv

SMALL_PRIMES = (
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71,
    73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151,
    157, 163, 167, 173, 179, 181, 191, 193, 197, 199,
)


@dataclass
class PuzzleFeatures:
    id: str
    n_starts: int
    n_targets: int
    n_remaining: int
    start_plus_target: int
    registers: int
    min_start: int
    max_start: int
    min_target: int
    max_target: int
    max_target_bits: int
    sum_target_bits: int
    value_limit: int
    headroom_ratio: float
    log10_span: float
    exact_div_pairs: int
    high_gcd_pairs: int
    close_diff_adj: int
    near_mult_pairs: int
    div_by_start_frac: float
    smooth200_bits_frac: float
    perfect_power_targets: int
    sample_steps: int | None = None
    inferred_family: str = ""
    true_family: str | None = None
    true_tier: str | None = None


def _integer_kth_root(n: int, k: int) -> int:
    """Exact floor(n ** (1 / k)) for n >= 1, k >= 2 using integer binary search."""
    if k == 2:
        return math.isqrt(n)
    lo = 1
    hi = 1 << ((n.bit_length() + k - 1) // k)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if mid**k <= n:
            lo = mid
        else:
            hi = mid - 1
    return lo


def _is_perfect_power(n: int) -> bool:
    if n < 4:
        return False
    max_k = n.bit_length()
    for k in range(2, max_k + 1):
        r = _integer_kth_root(n, k)
        if r >= 2 and r**k == n:
            return True
    return False


def extract_features(puzzle: Puzzle, sample_steps: int | None = None) -> PuzzleFeatures:
    starts = puzzle.starting_values
    ts = sorted(puzzle.targets)
    n = len(ts)
    max_t = ts[-1] if n else 0
    min_t = ts[0] if n else 0

    exact_div = 0
    high_gcd = 0
    close_diff = 0
    near_mult = 0
    for i in range(n):
        a = ts[i]
        if i + 1 < n:
            d = ts[i + 1] - a
            if d <= max(10_000, a // 1_000):
                close_diff += 1
        for j in range(i + 1, n):
            b = ts[j]
            if b % a == 0:
                exact_div += 1
            g = math.gcd(a, b)
            if g > 1_000 and g * g >= a:
                high_gcd += 1
            q = round(b / a)
            if 2 <= q <= 2_000 and abs(b - q * a) <= max(10_000, a // 1_000):
                near_mult += 1

    non_one_starts = [s for s in starts if s > 1]
    div_by_start = sum(
        1 for t in ts if any(t % s == 0 for s in non_one_starts)
    ) / max(1, n)

    smooth_log2 = 0.0
    total_log2 = 0.0
    total_bits = 0
    perfect_powers = 0
    for t in ts:
        bl = t.bit_length()
        total_bits += bl
        rem = t
        for pr in SMALL_PRIMES:
            while rem % pr == 0:
                rem //= pr
        if t > 1:
            t_log2 = math.log2(t)
            total_log2 += t_log2
            smooth_part = t // rem
            if smooth_part > 1:
                smooth_log2 += math.log2(smooth_part)
        if _is_perfect_power(t):
            perfect_powers += 1

    smooth_frac = (smooth_log2 / total_log2) if total_log2 > 0 else 1.0
    log10_span = math.log10(max_t / max(1, min_t)) if max_t > 0 else 0.0

    # First-principles rule-based family classifier calibrated against practice_puzzles.csv
    if max_t <= 100 and n <= 6:
        inferred = "tiny"
    elif (max(starts) if starts else 0) >= 80 and log10_span < 1.25:
        inferred = "independent"
    elif near_mult >= 22 or (high_gcd >= 2 and near_mult >= 12):
        inferred = "multiplicative_or_dense_dag"
    elif close_diff >= 2 and near_mult >= 8:
        inferred = "shared_dag"
    else:
        inferred = "mixed_dag"

    return PuzzleFeatures(
        id=puzzle.id,
        n_starts=len(starts),
        n_targets=n,
        n_remaining=len(puzzle.remaining_targets),
        start_plus_target=len(starts) + n,
        registers=puzzle.registers,
        min_start=min(starts) if starts else 0,
        max_start=max(starts) if starts else 0,
        min_target=min_t,
        max_target=max_t,
        max_target_bits=max_t.bit_length(),
        sum_target_bits=total_bits,
        value_limit=puzzle.value_limit,
        headroom_ratio=puzzle.value_limit / max(1, max_t),
        log10_span=log10_span,
        exact_div_pairs=exact_div,
        high_gcd_pairs=high_gcd,
        close_diff_adj=close_diff,
        near_mult_pairs=near_mult,
        div_by_start_frac=div_by_start,
        smooth200_bits_frac=smooth_frac,
        perfect_power_targets=perfect_powers,
        sample_steps=sample_steps,
        inferred_family=inferred,
        true_family=puzzle.family,
        true_tier=puzzle.design_tier,
    )


def _quantiles(vals: Sequence[float]) -> dict[str, float]:
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return {}
    return {
        "min": s[0],
        "p10": s[int(0.10 * (n - 1))],
        "p25": s[int(0.25 * (n - 1))],
        "median": float(statistics.median(s)),
        "p75": s[int(0.75 * (n - 1))],
        "p90": s[int(0.90 * (n - 1))],
        "max": s[-1],
    }


def _inspect_csv_meta(path: Path) -> dict[str, Any]:
    with path.open("rb") as bf:
        raw_head = bf.read(4096)
    has_bom = raw_head.startswith(b"\xef\xbb\xbf")
    has_crlf = b"\r\n" in raw_head
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, [])
        row_count = sum(1 for _ in reader)
    return {
        "columns": header,
        "rows": row_count,
        "has_utf8_bom": has_bom,
        "crlf_line_endings": has_crlf,
    }


def _dataset_hygiene(puzzles: Sequence[Puzzle]) -> dict[str, Any]:
    return {
        "registers_values": sorted(set(p.registers for p in puzzles)),
        "dup_starts_count": sum(
            1 for p in puzzles if len(p.starting_values) != len(set(p.starting_values))
        ),
        "dup_targets_count": sum(
            1 for p in puzzles if len(p.targets) != len(set(p.targets))
        ),
        "unsorted_starts_count": sum(
            1 for p in puzzles if list(p.starting_values) != sorted(p.starting_values)
        ),
        "unsorted_targets_count": sum(
            1 for p in puzzles if list(p.targets) != sorted(p.targets)
        ),
        "vlim_equals_max_target_count": sum(
            1 for p in puzzles if p.targets and p.value_limit == max(p.targets)
        ),
    }


def inspect_raw_data_rules(
    data_dir: Path,
    puzzles: Sequence[Puzzle],
    practice: Sequence[Puzzle],
    *,
    sample_res: SubmissionVerificationResult | None = None,
) -> dict[str, Any]:
    """Verify raw CSV schemas, sample execution semantics, and start/target overlap rules."""
    puzzles_csv = data_dir / "puzzles.csv"
    practice_csv = data_dir / "practice_puzzles.csv"
    sample_csv = data_dir / "sample_submission.csv"

    verified = (
        sample_res
        if sample_res is not None
        else verify_submission_csv(puzzles, sample_csv)
    )
    if not verified.valid:
        raise ValueError(f"sample_submission.csv failed verification: {verified.errors[:5]}")

    puzzles_meta = _inspect_csv_meta(puzzles_csv)
    puzzles_meta.update(_dataset_hygiene(puzzles))

    practice_meta = _inspect_csv_meta(practice_csv)
    practice_meta.update(_dataset_hygiene(practice))

    sample_meta = _inspect_csv_meta(sample_csv)
    sub_header, sub_rows = load_submission_raw(sample_csv)
    sub_by_id = dict(sub_rows)
    exact_id_order_match = [pid for pid, _ in sub_rows] == [p.id for p in puzzles]

    ops_used: set[str] = set()
    compact_json_all = True
    total_instrs = 0
    self_overwrite_instrs = 0
    puzzles_with_transient_targets = 0
    scored_overlap_puzzles: list[dict[str, Any]] = []
    sample_not_reproduced_ids: list[str] = []

    for p in puzzles:
        raw_prog = sub_by_id.get(p.id)
        if raw_prog is None:
            raise ValueError(f"Missing sample_submission row for puzzle {p.id!r}")
        prog = json.loads(raw_prog)
        if raw_prog != json.dumps(prog, separators=(",", ":")):
            compact_json_all = False

        regs: list[int | None] = [None] * p.registers
        for idx, val in enumerate(p.starting_values):
            regs[idx] = val

        produced_by_instr: set[int] = set()
        for op, i, j, d in prog:
            total_instrs += 1
            ops_used.add(op)
            if d == i or d == j:
                self_overwrite_instrs += 1
            a = regs[i]
            b = regs[j]
            if a is None or b is None:
                raise ValueError(
                    f"Uninitialized register read in sample_submission for {p.id}: ({i}, {j})"
                )
            if op == "+":
                res = a + b
            elif op == "-":
                res = a - b
            elif op == "*":
                res = a * b
            elif op == "/":
                if b == 0 or a % b != 0:
                    raise ValueError(
                        f"Invalid division {a} / {b} in sample_submission for {p.id}"
                    )
                res = a // b
            else:
                raise ValueError(f"Unsupported op {op!r} in sample_submission for {p.id}")
            regs[d] = res
            produced_by_instr.add(res)

        final_vals = {v for v in regs if v is not None}
        if not set(p.targets).issubset(final_vals):
            puzzles_with_transient_targets += 1

        ov = sorted(set(p.starting_values) & set(p.targets))
        if ov:
            not_reproduced = sorted(set(ov) - produced_by_instr)
            scored_overlap_puzzles.append(
                {
                    "id": p.id,
                    "overlap": ov,
                    "not_reproduced": not_reproduced,
                    "sample_steps": len(prog),
                }
            )
            if not_reproduced:
                sample_not_reproduced_ids.append(p.id)

    practice_overlap_puzzles = [
        {
            "id": p.id,
            "overlap": sorted(set(p.starting_values) & set(p.targets)),
            "n_targets": len(p.targets),
            "n_remaining": len(p.remaining_targets),
            "lower_bound": p.lower_bound,
        }
        for p in practice
        if set(p.starting_values) & set(p.targets)
    ]
    practice_with_lb = [p for p in practice if p.lower_bound is not None]
    lb_matches_remaining = sum(
        1 for p in practice_with_lb if p.lower_bound == len(p.remaining_targets)
    )
    lb_matches_all_targets = sum(
        1 for p in practice_with_lb if p.lower_bound == len(p.targets)
    )

    proven_by_sample = len(sample_not_reproduced_ids) > 0
    proven_by_practice_lb = (
        len(practice_overlap_puzzles) > 0
        and len(practice_with_lb) > 0
        and lb_matches_remaining == len(practice_with_lb)
        and lb_matches_all_targets < len(practice_with_lb)
    )

    return {
        "puzzles_csv": puzzles_meta,
        "practice_puzzles_csv": practice_meta,
        "sample_submission_csv": {
            **sample_meta,
            "header_exact_match": sub_header == ["id", "program"],
            "exact_id_order_match": exact_id_order_match,
            "compact_json_all": compact_json_all,
            "instruction_schema": '["op", i, j, d] with op in {"+", "-", "*", "/"}',
            "ops_used_in_sample": sorted(ops_used),
            "total_instructions": total_instrs,
            "self_overwrite_instrs": self_overwrite_instrs,
            "puzzles_with_transient_targets": puzzles_with_transient_targets,
        },
        "starting_values_target_overlap": {
            "scored_overlap_count": len(scored_overlap_puzzles),
            "scored_overlap_puzzles": scored_overlap_puzzles,
            "sample_not_reproduced_count": len(sample_not_reproduced_ids),
            "sample_not_reproduced_ids": sample_not_reproduced_ids,
            "practice_overlap_count": len(practice_overlap_puzzles),
            "practice_overlap_puzzles": practice_overlap_puzzles,
            "practice_with_lower_bound_count": len(practice_with_lb),
            "practice_lb_matches_remaining": lb_matches_remaining,
            "practice_lb_matches_all_targets": lb_matches_all_targets,
            "starting_values_satisfy_targets": (
                True if (proven_by_sample or proven_by_practice_lb) else None
            ),
        },
    }


def _count_stat_summary(vals: Sequence[int]) -> dict[str, Any]:
    q = _quantiles([float(v) for v in vals])
    return {
        "nonzero_puzzles": sum(1 for v in vals if v > 0),
        "total": sum(vals),
        "median": q.get("median", 0.0),
        "p90": q.get("p90", 0.0),
        "max": max(vals) if vals else 0,
    }


def run_eda(
    data_dir: Path = Path("data"),
    report_dir: Path = Path("reports"),
) -> dict[str, Any]:
    report_dir.mkdir(parents=True, exist_ok=True)
    puzzles = load_puzzles(data_dir / "puzzles.csv")
    if not puzzles:
        raise ValueError(f"No puzzles found in {data_dir / 'puzzles.csv'}")
    practice = load_puzzles(data_dir / "practice_puzzles.csv")
    sample_res = verify_submission_csv(puzzles, data_dir / "sample_submission.csv")
    if not sample_res.valid:
        raise RuntimeError(f"sample_submission.csv failed verification: {sample_res.errors[:5]}")

    raw_rules = inspect_raw_data_rules(data_dir, puzzles, practice, sample_res=sample_res)

    scored_feats = [
        extract_features(p, sample_res.per_puzzle_steps[p.id]) for p in puzzles
    ]
    practice_feats = [extract_features(p, None) for p in practice]

    # Calibration matrix on practice_puzzles.csv
    confusion: dict[str, dict[str, int]] = collections.defaultdict(lambda: collections.defaultdict(int))
    for f in practice_feats:
        confusion[f.true_family or "unknown"][f.inferred_family] += 1

    # Aggregate statistics on scored puzzles
    total_sample_steps = sample_res.total_steps
    total_lower_bound = sum(f.n_remaining for f in scored_feats)
    total_target_bits = sum(f.sum_target_bits for f in scored_feats)
    denom_steps = max(1, total_sample_steps)
    denom_bits = max(1, total_target_bits)

    by_inferred: dict[str, list[PuzzleFeatures]] = collections.defaultdict(list)
    for f in scored_feats:
        by_inferred[f.inferred_family].append(f)

    # Bit-length buckets for max_target
    bit_buckets: dict[str, list[PuzzleFeatures]] = collections.defaultdict(list)
    for f in scored_feats:
        b = f.max_target_bits
        if b <= 10:
            k = "01_tiny(<=10b)"
        elif b <= 25:
            k = "02_small(11-25b)"
        elif b <= 40:
            k = "03_medium(26-40b)"
        elif b <= 52:
            k = "04_large(41-52b)"
        else:
            k = "05_xlarge(53-60b)"
        bit_buckets[k].append(f)

    # Value limit buckets (exact integer boundaries, strictly ordered)
    vlim_bucket_order = [
        ("<=1e2", 10**2),
        ("(1e2, 1e6]", 10**6),
        ("(1e6, 1e10]", 10**10),
        ("(1e10, 1e14]", 10**14),
        ("(1e14, 1e18]", 10**18),
    ]
    vlim_buckets: dict[str, int] = {label: 0 for label, _ in vlim_bucket_order}
    for f in scored_feats:
        placed = False
        for label, upper in vlim_bucket_order:
            if f.value_limit <= upper:
                vlim_buckets[label] += 1
                placed = True
                break
        if not placed:
            vlim_buckets[">1e18"] = vlim_buckets.get(">1e18", 0) + 1

    # Starting-value structure summary
    n_starts_counts = dict(sorted(collections.Counter(f.n_starts for f in scored_feats).items()))
    contains_one_count = sum(1 for p in puzzles if 1 in p.starting_values)
    small_max_starts = [f.max_start for f in scored_feats if f.max_start <= 34]
    mid_max_starts = [f.max_start for f in scored_feats if 35 <= f.max_start < 80]
    large_max_starts = [f.max_start for f in scored_feats if f.max_start >= 80]

    def _regime_info(vals: list[int]) -> dict[str, int | None]:
        return {
            "count": len(vals),
            "min": min(vals) if vals else None,
            "max": max(vals) if vals else None,
        }

    starting_values_summary = {
        "n_starts_quantiles": _quantiles([float(f.n_starts) for f in scored_feats]),
        "n_starts_counts": {str(k): v for k, v in n_starts_counts.items()},
        "min_start_quantiles": _quantiles([float(f.min_start) for f in scored_feats]),
        "max_start_quantiles": _quantiles([float(f.max_start) for f in scored_feats]),
        "contains_one_count": contains_one_count,
        "max_start_regimes": {
            "small_le_34": _regime_info(small_max_starts),
            "mid_35_79": _regime_info(mid_max_starts),
            "large_ge_80": _regime_info(large_max_starts),
        },
        "div_by_start_frac_quantiles": _quantiles([f.div_by_start_frac for f in scored_feats]),
        "div_by_start_ge_50pct_count": sum(1 for f in scored_feats if f.div_by_start_frac >= 0.5),
        "div_by_start_eq_100pct_count": sum(1 for f in scored_feats if f.div_by_start_frac >= 1.0),
    }

    # Target-count distribution vs registers
    regs_always = sorted(set(f.registers for f in scored_feats))
    max_start_plus_target = max(f.start_plus_target for f in scored_feats)
    min_spare_regs = min(f.registers - f.start_plus_target for f in scored_feats)
    n_targets_counts = dict(sorted(collections.Counter(f.n_targets for f in scored_feats).items()))
    target_bucket_order = [
        ("1-4 (tiny)", 1, 4),
        ("5-18 (medium)", 5, 18),
        ("19-27 (mid-large)", 19, 27),
        ("28-32 (large)", 28, 32),
    ]
    n_targets_buckets: dict[str, int] = {label: 0 for label, _, _ in target_bucket_order}
    for f in scored_feats:
        placed = False
        for label, lo, hi in target_bucket_order:
            if lo <= f.n_targets <= hi:
                n_targets_buckets[label] += 1
                placed = True
                break
        if not placed:
            bucket_key = "0" if f.n_targets == 0 else ">32"
            n_targets_buckets[bucket_key] = n_targets_buckets.get(bucket_key, 0) + 1

    target_count_vs_registers = {
        "registers_always": regs_always,
        "n_targets_quantiles": _quantiles([float(f.n_targets) for f in scored_feats]),
        "n_targets_counts": {str(k): v for k, v in n_targets_counts.items()},
        "n_targets_buckets": n_targets_buckets,
        "n_remaining_quantiles": _quantiles([float(f.n_remaining) for f in scored_feats]),
        "start_plus_target_quantiles": _quantiles([float(f.start_plus_target) for f in scored_feats]),
        "max_start_plus_target": max_start_plus_target,
        "min_spare_registers_if_all_kept": min_spare_regs,
        "all_fit_in_registers_count": sum(
            1 for f in scored_feats if f.start_plus_target <= f.registers
        ),
    }

    # Number-theoretic & inter-target structural summary
    smooth_vals = [f.smooth200_bits_frac for f in scored_feats]
    div_start_vals = [f.div_by_start_frac for f in scored_feats]
    number_theory_and_dag_structure = {
        "smooth200_bits_frac": {
            "quantiles": {k: round(v, 4) for k, v in _quantiles(smooth_vals).items()},
            "ge_0_50_count": sum(1 for v in smooth_vals if v >= 0.5),
            "ge_0_90_count": sum(1 for v in smooth_vals if v >= 0.9),
        },
        "div_by_start_frac": {
            "quantiles": {k: round(v, 4) for k, v in _quantiles(div_start_vals).items()},
            "ge_0_50_count": sum(1 for v in div_start_vals if v >= 0.5),
            "eq_1_00_count": sum(1 for v in div_start_vals if v >= 1.0),
        },
        "exact_div_pairs": _count_stat_summary([f.exact_div_pairs for f in scored_feats]),
        "high_gcd_pairs": _count_stat_summary([f.high_gcd_pairs for f in scored_feats]),
        "close_diff_adj": _count_stat_summary([f.close_diff_adj for f in scored_feats]),
        "near_mult_pairs": _count_stat_summary([f.near_mult_pairs for f in scored_feats]),
        "perfect_power_targets": _count_stat_summary([f.perfect_power_targets for f in scored_feats]),
    }

    # Exact headroom counts
    tight_headroom_1_05 = sum(1 for f in scored_feats if f.headroom_ratio <= 1.05)
    tight_headroom_1_20 = sum(1 for f in scored_feats if f.headroom_ratio <= 1.20)
    tight_headroom_2_00 = sum(1 for f in scored_feats if f.headroom_ratio <= 2.00)

    # Top 15 most expensive puzzles in sample_submission
    top15 = sorted(scored_feats, key=lambda x: x.sample_steps or 0, reverse=True)[:15]

    summary: dict[str, Any] = {
        "scored_count": len(scored_feats),
        "practice_count": len(practice_feats),
        "sample_total_steps": total_sample_steps,
        "sample_max_steps": sample_res.max_steps,
        "sample_max_bytes": sample_res.max_byte_size,
        "trivial_lower_bound_sum": total_lower_bound,
        "total_target_bits": total_target_bits,
        "sample_ops_per_target_bit": total_sample_steps / denom_bits,
        "registers_always": regs_always,
        "max_start_plus_target": max_start_plus_target,
        "min_spare_registers_if_all_kept": min_spare_regs,
        "headroom_quantiles": _quantiles([f.headroom_ratio for f in scored_feats]),
        "tight_headroom_counts": {
            "<=1.05": tight_headroom_1_05,
            "<=1.20": tight_headroom_1_20,
            "<=2.00": tight_headroom_2_00,
        },
        "raw_data_verification": raw_rules,
        "starting_values_summary": starting_values_summary,
        "target_count_vs_registers": target_count_vs_registers,
        "number_theory_and_dag_structure": number_theory_and_dag_structure,
        "vlim_buckets": vlim_buckets,
        "practice_confusion": {k: dict(v) for k, v in sorted(confusion.items())},
        "inferred_families": {
            fam: {
                "count": len(flist),
                "sample_steps": sum(x.sample_steps or 0 for x in flist),
                "sample_steps_pct": 100.0 * sum(x.sample_steps or 0 for x in flist) / denom_steps,
                "median_sample_steps": statistics.median(x.sample_steps or 0 for x in flist),
                "median_max_bits": statistics.median(x.max_target_bits for x in flist),
                "median_max_start": statistics.median(x.max_start for x in flist),
                "median_near_mult": statistics.median(x.near_mult_pairs for x in flist),
                "median_close_diff": statistics.median(x.close_diff_adj for x in flist),
                "median_smooth_frac": round(
                    float(statistics.median(x.smooth200_bits_frac for x in flist)), 4
                ),
                "exact_div_puzzles": sum(1 for x in flist if x.exact_div_pairs > 0),
                "high_gcd_puzzles": sum(1 for x in flist if x.high_gcd_pairs > 0),
                "perfect_power_puzzles": sum(1 for x in flist if x.perfect_power_targets > 0),
            }
            for fam, flist in sorted(by_inferred.items())
        },
        "bit_buckets": {
            k: {
                "count": len(flist),
                "sample_steps": sum(x.sample_steps or 0 for x in flist),
                "sample_steps_pct": round(
                    100.0 * sum(x.sample_steps or 0 for x in flist) / denom_steps, 2
                ),
            }
            for k, flist in sorted(bit_buckets.items())
        },
        "top15_sample_cost": [
            {
                "id": f.id,
                "sample_steps": f.sample_steps,
                "inferred_family": f.inferred_family,
                "n_starts": f.n_starts,
                "max_start": f.max_start,
                "n_targets": f.n_targets,
                "max_bits": f.max_target_bits,
                "log10_span": round(f.log10_span, 2),
                "headroom": round(f.headroom_ratio, 3),
            }
            for f in top15
        ],
    }

    (report_dir / "phase0_eda.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (report_dir / "scored_features.json").write_text(
        json.dumps([asdict(f) for f in scored_feats], indent=2), encoding="utf-8"
    )

    # Render concise Markdown report
    regs_desc = (
        f"all `registers == {regs_always[0]}`"
        if len(regs_always) == 1
        else f"`registers` in `{regs_always}`"
    )
    regs_label = f"{regs_always[0]} Registers" if len(regs_always) == 1 else "Registers"
    p_meta = raw_rules["puzzles_csv"]
    pr_meta = raw_rules["practice_puzzles_csv"]
    s_meta = raw_rules["sample_submission_csv"]
    ov_meta = raw_rules["starting_values_target_overlap"]
    ov_scored_desc = ", ".join(
        f"`{item['id']}` ({item['overlap']})" for item in ov_meta["scored_overlap_puzzles"]
    ) or "none"
    ov_not_repro_desc = ", ".join(
        f"`{pid}`" for pid in ov_meta["sample_not_reproduced_ids"]
    ) or "none"

    is_clean_order = (
        p_meta["dup_starts_count"] == 0
        and p_meta["dup_targets_count"] == 0
        and p_meta["unsorted_starts_count"] == 0
        and p_meta["unsorted_targets_count"] == 0
    )
    hygiene_label = (
        "unique strictly-ascending `starting_values`/`targets`"
        if is_clean_order
        else "`starting_values`/`targets` hygiene"
    )

    if ov_meta["scored_overlap_count"] > 0:
        scored_ov_clause = (
            f"`{ov_meta['scored_overlap_count']}` scored puzzles have overlap ({ov_scored_desc}); "
            f"`sample_submission.csv` **never re-produces** the overlapping target in "
            f"**{ov_meta['sample_not_reproduced_count']}/{ov_meta['scored_overlap_count']}** "
            f"of them ({ov_not_repro_desc})."
        )
    else:
        scored_ov_clause = "`0` scored puzzles have start/target overlap."

    if ov_meta["practice_with_lower_bound_count"] > 0:
        practice_ov_clause = (
            f"On `practice_puzzles.csv` (`{ov_meta['practice_overlap_count']}` overlap puzzles), "
            f"`lower_bound == |targets \\ starts|` holds on "
            f"**{ov_meta['practice_lb_matches_remaining']}/{ov_meta['practice_with_lower_bound_count']}** "
            f"puzzles (vs `|targets|` on "
            f"{ov_meta['practice_lb_matches_all_targets']}/{ov_meta['practice_with_lower_bound_count']})."
        )
    else:
        practice_ov_clause = "No `practice_puzzles.csv` rows with `lower_bound` available."

    if ov_meta["starting_values_satisfy_targets"] is True:
        overlap_conclusion = (
            "**targets already present in `starting_values` are satisfied at step 0** "
            "(`starting_values_satisfy_targets=True`)."
        )
    else:
        overlap_conclusion = (
            "rule not empirically observable from this dataset "
            f"(`starting_values_satisfy_targets={ov_meta['starting_values_satisfy_targets']}`)."
        )

    n_starts_q = starting_values_summary["n_starts_quantiles"]
    min_start_q = starting_values_summary["min_start_quantiles"]
    max_start_q = starting_values_summary["max_start_quantiles"]
    reg_small = starting_values_summary["max_start_regimes"]["small_le_34"]
    reg_mid = starting_values_summary["max_start_regimes"]["mid_35_79"]
    reg_large = starting_values_summary["max_start_regimes"]["large_ge_80"]
    n_targets_q = target_count_vs_registers["n_targets_quantiles"]
    spt_q = target_count_vs_registers["start_plus_target_quantiles"]
    nt_struct = number_theory_and_dag_structure
    sm_q = nt_struct["smooth200_bits_frac"]["quantiles"]
    ds_q = nt_struct["div_by_start_frac"]["quantiles"]

    ge80_ids = {f.id for f in scored_feats if f.max_start >= 80}
    indep_ids = {f.id for f in scored_feats if f.inferred_family == "independent"}
    is_1_to_1_indep = bool(ge80_ids) and ge80_ids == indep_ids
    indep_note = " (1-to-1 with `independent`)" if is_1_to_1_indep else ""

    all_fit_count = target_count_vs_registers["all_fit_in_registers_count"]
    if all_fit_count == len(scored_feats):
        fit_clause = (
            f"**{all_fit_count}/{len(scored_feats)}** puzzles fit ALL starts and ALL targets "
            f"simultaneously with **at least {min_spare_regs} spare registers**."
        )
    else:
        fit_clause = (
            f"**{all_fit_count}/{len(scored_feats)}** puzzles fit ALL starts and ALL targets "
            f"simultaneously (min `registers - (|starts| + |targets|) = {min_spare_regs}`)."
        )

    def _fmt_regime(info: dict[str, int | None]) -> str:
        if info["count"] == 0:
            return "**0** puzzles"
        return f"**{info['count']}** puzzles (range `[{info['min']}, {info['max']}]`)"

    if s_meta["total_instructions"] > 0:
        overwrite_clause = (
            f"read-before-write source overwrite (`d == i` or `d == j`) occurs in "
            f"**{s_meta['self_overwrite_instrs']:,}/{s_meta['total_instructions']:,}** instructions"
        )
    else:
        overwrite_clause = "no instructions executed in `sample_submission.csv`"

    lines = [
        "# Santa 2026 - Phase 0 First-Principles EDA Report",
        "",
        "## 1. Raw Data Schema, Boundary Rules & Sample Baseline Verification",
        f"- **`puzzles.csv`**: {p_meta['rows']} rows, columns `{p_meta['columns']}`, UTF-8 BOM=`{p_meta['has_utf8_bom']}`, {regs_desc}, {hygiene_label} (`dup_starts={p_meta['dup_starts_count']}`, `dup_targets={p_meta['dup_targets_count']}`, `unsorted_starts={p_meta['unsorted_starts_count']}`, `unsorted_targets={p_meta['unsorted_targets_count']}`), exact `value_limit == max(targets)` on {p_meta['vlim_equals_max_target_count']} puzzle(s).",
        f"- **`practice_puzzles.csv`**: {pr_meta['rows']} rows, columns `{pr_meta['columns']}`, `registers` in `{pr_meta['registers_values']}`, exact `value_limit == max(targets)` on {pr_meta['vlim_equals_max_target_count']} puzzle(s).",
        f"- **`sample_submission.csv` exact format & execution**: {s_meta['rows']} rows, columns `{s_meta['columns']}`, exact ID order match=`{s_meta['exact_id_order_match']}`, compact JSON without spaces on all rows=`{s_meta['compact_json_all']}`, instruction schema `{s_meta['instruction_schema']}`, ops used in sample=`{s_meta['ops_used_in_sample']}`.",
        f"- **Verified execution semantics from `sample_submission.csv`**: {overwrite_clause}; transient target satisfaction (targets overwritten before program end) occurs in **{s_meta['puzzles_with_transient_targets']}/{len(scored_feats)}** puzzles.",
        f"- **Verified boundary rule (`starting_values` ∩ `targets`)**: {scored_ov_clause} {practice_ov_clause} -> {overlap_conclusion}",
        f"- **`sample_submission.csv` exact score**: **{total_sample_steps:,}** instructions ({sample_res.valid_count}/{sample_res.puzzle_count} valid, max {sample_res.max_steps} ops, max {sample_res.max_byte_size:,} bytes).",
        f"- **Trivial instruction lower bound** (`sum |targets \\ starts|`): **{total_lower_bound:,}** instructions; **total target bit-length** (`sum bit_length(t)`): {total_target_bits:,} bits (`sample_submission` = **{total_sample_steps / denom_bits:.3f} ops/bit**).",
        f"- **`value_limit / max(targets)` headroom**: min={summary['headroom_quantiles']['min']:.4f}, p10={summary['headroom_quantiles']['p10']:.3f}, median={summary['headroom_quantiles']['median']:.3f}, max={summary['headroom_quantiles']['max']:.3f} (`<=1.05`: {tight_headroom_1_05} puzzles, `<=1.20`: {tight_headroom_1_20} puzzles, `<=2.00`: {tight_headroom_2_00} puzzles).",
        "",
        f"## 2. Starting-Value Structure & Target-Count Distribution vs {regs_label}",
        f"- **Starting-value count (`|starts|`)**: min={int(n_starts_q['min'])}, median={n_starts_q['median']:g}, max={int(n_starts_q['max'])}; distribution `{starting_values_summary['n_starts_counts']}`.",
        f"- **Starting-value magnitudes**: `min_start` in [{int(min_start_q['min'])}, {int(min_start_q['max'])}] (median={min_start_q['median']:g}); `max_start` in [{int(max_start_q['min'])}, {int(max_start_q['max'])}] (median={max_start_q['median']:g}); only **{contains_one_count}/{len(scored_feats)}** puzzles already contain `1` in `starting_values`.",
        f"- **Bimodal `max_start` separation**: `max_start <= 34`: {_fmt_regime(reg_small)}; `35..79`: {_fmt_regime(reg_mid)}; `max_start >= 80`: {_fmt_regime(reg_large)}{indep_note}.",
        f"- **Target count (`|targets|`) vs {regs_label.lower()}**: min={int(n_targets_q['min'])}, p10={int(n_targets_q['p10'])}, median={n_targets_q['median']:g}, p90={int(n_targets_q['p90'])}, max={int(n_targets_q['max'])}; buckets: "
        + ", ".join(f"`{k}`={v}" for k, v in n_targets_buckets.items())
        + ".",
        f"- **Register headroom (`|starts| + |targets|` vs `registers`)**: min={int(spt_q['min'])}, median={spt_q['median']:g}, max={max_start_plus_target} -> {fit_clause}",
        "",
        "## 3. Number-Theoretic & Inter-Target Structure (`puzzles.csv`)",
        "| Structural Feature | Puzzles (>0 or >=0.5) | Total / Extra | Median | p90 | Max |",
        "|---|---:|---:|---:|---:|---:|",
        f"| `smooth200_bits_frac` (primes <= 199 bit share) | {nt_struct['smooth200_bits_frac']['ge_0_50_count']} (`>=0.50`) | {nt_struct['smooth200_bits_frac']['ge_0_90_count']} (`>=0.90`) | {sm_q['median']:.4f} | {sm_q['p90']:.4f} | {sm_q['max']:.4f} |",
        f"| `div_by_start_frac` (targets div by start > 1) | {nt_struct['div_by_start_frac']['ge_0_50_count']} (`>=0.50`) | {nt_struct['div_by_start_frac']['eq_1_00_count']} (`==1.00`) | {ds_q['median']:.4f} | {ds_q['p90']:.4f} | {ds_q['max']:.4f} |",
        f"| `exact_div_pairs` (`t_j % t_i == 0`) | {nt_struct['exact_div_pairs']['nonzero_puzzles']} | {nt_struct['exact_div_pairs']['total']:,} pairs | {nt_struct['exact_div_pairs']['median']:g} | {nt_struct['exact_div_pairs']['p90']:g} | {nt_struct['exact_div_pairs']['max']} |",
        f"| `high_gcd_pairs` (`gcd > 1000`, `gcd^2 >= a`) | {nt_struct['high_gcd_pairs']['nonzero_puzzles']} | {nt_struct['high_gcd_pairs']['total']:,} pairs | {nt_struct['high_gcd_pairs']['median']:g} | {nt_struct['high_gcd_pairs']['p90']:g} | {nt_struct['high_gcd_pairs']['max']} |",
        f"| `close_diff_adj` (adjacent close targets) | {nt_struct['close_diff_adj']['nonzero_puzzles']} | {nt_struct['close_diff_adj']['total']:,} pairs | {nt_struct['close_diff_adj']['median']:g} | {nt_struct['close_diff_adj']['p90']:g} | {nt_struct['close_diff_adj']['max']} |",
        f"| `near_mult_pairs` (`t_j ≈ q * t_i`, `2 <= q <= 2000`) | {nt_struct['near_mult_pairs']['nonzero_puzzles']} | {nt_struct['near_mult_pairs']['total']:,} pairs | {nt_struct['near_mult_pairs']['median']:g} | {nt_struct['near_mult_pairs']['p90']:g} | {nt_struct['near_mult_pairs']['max']} |",
        f"| `perfect_power_targets` (`t = r^k`, `k >= 2`) | {nt_struct['perfect_power_targets']['nonzero_puzzles']} | {nt_struct['perfect_power_targets']['total']:,} targets | {nt_struct['perfect_power_targets']['median']:g} | {nt_struct['perfect_power_targets']['p90']:g} | {nt_struct['perfect_power_targets']['max']} |",
        "",
        f"## 4. Inferred Puzzle Families on {len(scored_feats):,} Scored Puzzles",
        "| Inferred Archetype | Puzzles | Sample Steps | % of Total Cost | Median Steps | Med Max Bits | Med Max Start | Med Near-Mult | Med Close-Diff | Med Smooth200 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for fam, info in sorted(
        summary["inferred_families"].items(), key=lambda kv: -kv[1]["sample_steps"]
    ):
        lines.append(
            f"| `{fam}` | {info['count']} | {info['sample_steps']:,} | {info['sample_steps_pct']:.1f}% | "
            f"{info['median_sample_steps']:g} | {info['median_max_bits']:g} | {info['median_max_start']:g} | "
            f"{info['median_near_mult']:g} | {info['median_close_diff']:g} | {info['median_smooth_frac']:.3f} |"
        )

    lines += [
        "",
        "### Calibration Against Ground-Truth `practice_puzzles.csv` Families",
    ]
    if confusion:
        cols = sorted(set(by_inferred.keys()) | {f.inferred_family for f in practice_feats})
        lines.append("| True Family | " + " | ".join(cols) + " |")
        lines.append("|---|" + "|".join("---:" for _ in cols) + "|")
        for tfam, row in sorted(confusion.items()):
            lines.append(f"| `{tfam}` | " + " | ".join(str(row.get(c, 0)) for c in cols) + " |")
    else:
        lines.append("_No practice puzzles available for family calibration._")

    lines += [
        "",
        "## 5. Target Bit-Length Cost Breakdown (`puzzles.csv`)",
        "| Max Target Bits | Puzzles | Sample Steps | % of Total Cost |",
        "|---|---:|---:|---:|",
    ]
    for bname, info in sorted(summary["bit_buckets"].items()):
        lines.append(
            f"| `{bname}` | {info['count']} | {info['sample_steps']:,} | {info['sample_steps_pct']:.2f}% |"
        )

    lines += [
        "",
        "## 6. `value_limit` Distribution (`puzzles.csv`)",
    ]
    for k, v in vlim_buckets.items():
        lines.append(f"- `{k}`: {v} puzzles")

    lines += [
        "",
        "## 7. Top 10 Most Expensive Puzzles in `sample_submission.csv`",
        "| ID | Sample Steps | Inferred Family | #Starts | Max Start | #Targets | Max Bits | log10 Span | Headroom |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["top15_sample_cost"][:10]:
        lines.append(
            f"| `{row['id']}` | {row['sample_steps']} | `{row['inferred_family']}` | {row['n_starts']} | "
            f"{row['max_start']} | {row['n_targets']} | {row['max_bits']} | {row['log10_span']} | {row['headroom']} |"
        )

    (report_dir / "phase0_eda.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def generate_store_analysis(
    puzzles_csv: Path = Path("data/puzzles.csv"),
    sample_csv: Path = Path("data/sample_submission.csv"),
    store_dir: Path = Path("best_solutions/scored"),
    features_json: Path = Path("reports/scored_features.json"),
    out_md: Path = Path("reports/baseline_v1_analysis.md"),
) -> str:
    """Reproducibly generate bottleneck breakdown Markdown for a SolutionStore."""
    puzzles = load_puzzles(puzzles_csv)
    if not puzzles:
        raise ValueError(f"No puzzles found in {puzzles_csv}")
    sample_res = verify_submission_csv(puzzles, sample_csv)
    if not sample_res.valid:
        raise RuntimeError(f"Sample CSV invalid: {sample_res.errors[:5]}")
    feats = json.loads(features_json.read_text(encoding="utf-8"))
    fbyid = {f["id"]: f for f in feats}
    store = SolutionStore(store_dir)

    rows = []
    by_fam: dict[str, dict[str, int]] = collections.defaultdict(
        lambda: {"count": 0, "sample": 0, "best": 0, "bits": 0}
    )
    total_best = 0
    total_lb = 0
    for p in puzzles:
        sol = store.get(p.id)
        if sol is None:
            raise RuntimeError(f"Missing stored solution for {p.id} in {store_dir}")
        f = fbyid[p.id]
        fam = f["inferred_family"]
        s_steps = sample_res.per_puzzle_steps[p.id]
        b_steps = sol.steps
        total_best += b_steps
        total_lb += f["n_remaining"]
        agg = by_fam[fam]
        agg["count"] += 1
        agg["sample"] += s_steps
        agg["best"] += b_steps
        agg["bits"] += f["sum_target_bits"]
        rows.append(
            {
                "id": p.id,
                "best": b_steps,
                "sample": s_steps,
                "fam": fam,
                "max_bits": f["max_target_bits"],
                "n_targets": f["n_targets"],
                "solver": sol.solver,
            }
        )

    total_sample = sample_res.total_steps
    saved = total_sample - total_best
    pct = (100.0 * saved / total_sample) if total_sample > 0 else 0.0
    ratio = total_sample / max(1, total_best)
    avg_over_lb = (total_best - total_lb) / max(1, len(puzzles))

    lines = [
        "# Santa 2026 - Phase 1 `baseline_v1` Bottleneck Analysis",
        "",
        f"- **Official Sample Baseline**: {total_sample:,} instructions",
        f"- **`baseline_v1` Verified Score**: **{total_best:,}** instructions (-{saved:,}, **-{pct:.2f}%**, **{ratio:.2f}x** shorter)",
        f"- **Trivial Lower Bound** (`sum |targets \\ starts|`): {total_lb:,} instructions (current avg overhead above LB: **{avg_over_lb:.1f} ops/puzzle**)",
        "",
        "## Remaining Cost Breakdown by Inferred Archetype",
        "| Inferred Archetype | Puzzles | Sample Steps | `baseline_v1` Steps | % of `v1` Cost | Reduction | Avg Ops/Puzzle | Ops / Target-Bit |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for fam, d in sorted(by_fam.items(), key=lambda kv: -kv[1]["best"]):
        share = 100.0 * d["best"] / max(1, total_best)
        red = 100.0 * (d["sample"] - d["best"]) / max(1, d["sample"])
        avg = d["best"] / max(1, d["count"])
        opb = d["best"] / max(1, d["bits"])
        lines.append(
            f"| `{fam}` | {d['count']} | {d['sample']:,} | **{d['best']:,}** | **{share:.1f}%** | "
            f"-{red:.1f}% | {avg:.1f} | {opb:.3f} |"
        )

    lines += [
        "",
        "## Top 10 Most Expensive Puzzles in `baseline_v1`",
        "| ID | `v1` Steps | Sample Steps | Inferred Family | Max Bits | #Targets | Winning Strategy |",
        "|---|---:|---:|---|---:|---:|---|",
    ]
    for r in sorted(rows, key=lambda x: (-x["best"], x["id"]))[:10]:
        lines.append(
            f"| `{r['id']}` | {r['best']} | {r['sample']} | `{r['fam']}` | {r['max_bits']} | "
            f"{r['n_targets']} | `{r['solver']}` |"
        )

    md_text = "\n".join(lines) + "\n"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md_text, encoding="utf-8")
    return md_text


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Santa 2026 Phase 0 EDA and optional store analysis.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports"))
    parser.add_argument("--analyze-store", type=Path, default=None)
    parser.add_argument("--out-analysis", type=Path, default=Path("reports/baseline_v1_analysis.md"))
    args = parser.parse_args(argv)

    run_eda(args.data_dir, args.report_dir)
    print((args.report_dir / "phase0_eda.md").read_text(encoding="utf-8"))
    if args.analyze_store is not None:
        md = generate_store_analysis(
            puzzles_csv=args.data_dir / "puzzles.csv",
            sample_csv=args.data_dir / "sample_submission.csv",
            store_dir=args.analyze_store,
            features_json=args.report_dir / "scored_features.json",
            out_md=args.out_analysis,
        )
        print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
