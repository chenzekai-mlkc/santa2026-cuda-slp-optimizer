from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from src.eda import (
    _integer_kth_root,
    _is_perfect_power,
    extract_features,
    generate_store_analysis,
    inspect_raw_data_rules,
    run_eda,
)
from src.models import Puzzle
from src.store import SolutionStore


class TestEDA(unittest.TestCase):
    def test_extract_features_invariant_to_target_order(self) -> None:
        p_sorted = Puzzle("s", (3, 5), (10, 500, 1000), value_limit=2000, registers=48)
        p_unsorted = Puzzle("u", (3, 5), (1000, 10, 500), value_limit=2000, registers=48)
        fs = extract_features(p_sorted)
        fu = extract_features(p_unsorted)
        self.assertEqual(fs.exact_div_pairs, 3)
        self.assertEqual(fu.exact_div_pairs, fs.exact_div_pairs)
        self.assertEqual(fu.close_diff_adj, fs.close_diff_adj)
        self.assertEqual(fu.near_mult_pairs, fs.near_mult_pairs)
        self.assertEqual(fu.high_gcd_pairs, fs.high_gcd_pairs)
        self.assertEqual(fu.min_target, fs.min_target)
        self.assertEqual(fu.max_target, fs.max_target)

    def test_exact_perfect_power_above_float53(self) -> None:
        sq = (10**9 - 1) ** 2  # ~10^18 (> 53-bit float64 precision)
        cb = (10**6 + 3) ** 3  # ~10^18
        self.assertEqual(_integer_kth_root(sq, 2), 10**9 - 1)
        self.assertEqual(_integer_kth_root(cb, 3), 10**6 + 3)
        self.assertTrue(_is_perfect_power(sq))
        self.assertFalse(_is_perfect_power(sq + 1))
        self.assertFalse(_is_perfect_power(sq - 1))
        self.assertTrue(_is_perfect_power(cb))
        self.assertFalse(_is_perfect_power(cb + 1))
        self.assertFalse(_is_perfect_power(cb - 1))

    def test_smooth200_bits_frac_unbiased(self) -> None:
        p_smooth = Puzzle("sm", (1,), (1024,), value_limit=2000, registers=48)
        self.assertAlmostEqual(extract_features(p_smooth).smooth200_bits_frac, 1.0, places=6)

        p_prime = Puzzle("pr", (1,), (1009,), value_limit=2000, registers=48)
        self.assertAlmostEqual(extract_features(p_prime).smooth200_bits_frac, 0.0, places=6)

    def test_run_eda_raw_rules_and_summary_sections(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            data_dir = tmp / "data"
            report_dir = tmp / "reports"
            data_dir.mkdir()

            # Scored puzzles: one with start/target overlap (5 not re-produced), one with square/divisor structure
            with (data_dir / "puzzles.csv").open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["id", "starting_values", "targets", "value_limit", "registers"])
                w.writerow(["p1", "[5, 6]", "[5, 11]", "11", "12"])
                w.writerow(["p2", "[3, 100]", "[9, 18]", "150", "12"])

            # Practice puzzles: includes overlap where lower_bound == |targets \ starts|
            with (data_dir / "practice_puzzles.csv").open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(
                    [
                        "id",
                        "starting_values",
                        "targets",
                        "value_limit",
                        "registers",
                        "family",
                        "design_tier",
                        "lower_bound",
                    ]
                )
                w.writerow(["pr1", "[5, 6]", "[5, 11]", "12", "12", "tiny", "easy", "1"])

            # Sample submission: p1 never reproduces 5; p2 overwrites source register and transient target 9
            with (data_dir / "sample_submission.csv").open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["id", "program"])
                w.writerow(["p1", '[["+",0,1,2]]'])
                w.writerow(["p2", '[["*",0,0,0],["+",0,0,0]]'])

            summary = run_eda(data_dir=data_dir, report_dir=report_dir)

            # Check raw rule verification
            rv = summary["raw_data_verification"]
            ov = rv["starting_values_target_overlap"]
            self.assertEqual(ov["scored_overlap_count"], 1)
            self.assertEqual(ov["sample_not_reproduced_count"], 1)
            self.assertEqual(ov["sample_not_reproduced_ids"], ["p1"])
            self.assertEqual(ov["practice_overlap_count"], 1)
            self.assertEqual(ov["practice_lb_matches_remaining"], 1)
            self.assertEqual(ov["practice_lb_matches_all_targets"], 0)
            self.assertTrue(ov["starting_values_satisfy_targets"])

            sm = rv["sample_submission_csv"]
            self.assertTrue(sm["exact_id_order_match"])
            self.assertTrue(sm["compact_json_all"])
            self.assertEqual(sm["self_overwrite_instrs"], 2)
            self.assertEqual(sm["puzzles_with_transient_targets"], 1)

            # Check starting-value, register headroom, and structure sections
            self.assertEqual(summary["registers_always"], [12])
            self.assertEqual(summary["min_spare_registers_if_all_kept"], 8)
            sv = summary["starting_values_summary"]
            self.assertEqual(sv["max_start_regimes"]["small_le_34"]["count"], 1)
            self.assertEqual(sv["max_start_regimes"]["large_ge_80"]["count"], 1)

            nt = summary["number_theory_and_dag_structure"]
            self.assertEqual(nt["exact_div_pairs"]["total"], 1)
            self.assertEqual(nt["perfect_power_targets"]["total"], 1)

            # Check files written and Markdown contains all required sections
            json_out = json.loads((report_dir / "phase0_eda.json").read_text(encoding="utf-8"))
            self.assertEqual(json_out["sample_total_steps"], 3)
            md_out = (report_dir / "phase0_eda.md").read_text(encoding="utf-8")
            self.assertIn("Raw Data Schema, Boundary Rules & Sample Baseline Verification", md_out)
            self.assertIn("Starting-Value Structure & Target-Count Distribution vs 12 Registers", md_out)
            self.assertNotIn("48 Registers", md_out)
            self.assertNotIn("48 registers", md_out)
            self.assertNotIn("1-to-1 with `independent`", md_out)
            self.assertIn("Number-Theoretic & Inter-Target Structure", md_out)
            self.assertNotIn("[None, None]", md_out)

    def test_run_eda_empty_practice_no_overlap_and_zero_step_store_analysis(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            data_dir = tmp / "data"
            report_dir = tmp / "reports"
            store_dir = tmp / "store"
            data_dir.mkdir()

            with (data_dir / "puzzles.csv").open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["id", "starting_values", "targets", "value_limit", "registers"])
                w.writerow(["p0", "[5]", "[]", "10", "16"])

            with (data_dir / "practice_puzzles.csv").open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(
                    [
                        "id",
                        "starting_values",
                        "targets",
                        "value_limit",
                        "registers",
                        "family",
                        "design_tier",
                        "lower_bound",
                    ]
                )

            with (data_dir / "sample_submission.csv").open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["id", "program"])
                w.writerow(["p0", "[]"])

            summary = run_eda(data_dir=data_dir, report_dir=report_dir)
            ov = summary["raw_data_verification"]["starting_values_target_overlap"]
            self.assertIsNone(ov["starting_values_satisfy_targets"])
            buckets = summary["target_count_vs_registers"]["n_targets_buckets"]
            self.assertEqual(buckets.get("0"), 1)
            self.assertNotIn(">32", buckets)

            md_out = (report_dir / "phase0_eda.md").read_text(encoding="utf-8")
            self.assertNotIn("0/0", md_out)
            self.assertNotIn("satisfied at step 0", md_out)
            self.assertIn("not empirically observable", md_out)
            self.assertIn("No practice puzzles available", md_out)

            # Zero-step sample_submission must not crash generate_store_analysis with ZeroDivisionError
            st = SolutionStore(store_dir)
            st.update(Puzzle("p0", (5,), (), 10, 16), [], solver="opt")
            analysis_md = generate_store_analysis(
                puzzles_csv=data_dir / "puzzles.csv",
                sample_csv=data_dir / "sample_submission.csv",
                store_dir=store_dir,
                features_json=report_dir / "scored_features.json",
                out_md=report_dir / "analysis.md",
            )
            self.assertIn("0.00%", analysis_md)

    def test_run_eda_confusion_matrix_includes_practice_only_families(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            data_dir = tmp / "data"
            report_dir = tmp / "reports"
            data_dir.mkdir()

            with (data_dir / "puzzles.csv").open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["id", "starting_values", "targets", "value_limit", "registers"])
                w.writerow(["p1", "[3]", "[9]", "150", "48"])  # tiny

            with (data_dir / "practice_puzzles.csv").open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(
                    [
                        "id",
                        "starting_values",
                        "targets",
                        "value_limit",
                        "registers",
                        "family",
                        "design_tier",
                        "lower_bound",
                    ]
                )
                w.writerow(["pr1", "[500]", "[100000, 200000]", "500000", "48", "independent", "med", "2"])

            with (data_dir / "sample_submission.csv").open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["id", "program"])
                w.writerow(["p1", '[["*",0,0,1]]'])

            run_eda(data_dir=data_dir, report_dir=report_dir)
            md_out = (report_dir / "phase0_eda.md").read_text(encoding="utf-8")
            self.assertIn("| True Family | independent | tiny |", md_out)
            self.assertIn("| `independent` | 1 | 0 |", md_out)

    def test_inspect_raw_data_rules_rejects_malformed_submission(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = Path(tmpdir) / "data"
            data_dir.mkdir()
            with (data_dir / "puzzles.csv").open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["id", "starting_values", "targets", "value_limit", "registers"])
                w.writerow(["p1", "[5]", "[10]", "20", "4"])
            with (data_dir / "practice_puzzles.csv").open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["id", "starting_values", "targets", "value_limit", "registers"])
            with (data_dir / "sample_submission.csv").open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["id", "program"])
                w.writerow(["p1", '[["%",0,0,1]]'])

            p1 = Puzzle("p1", (5,), (10,), 20, 4)
            with self.assertRaises(ValueError):
                inspect_raw_data_rules(data_dir, [p1], [])


if __name__ == "__main__":
    unittest.main()
