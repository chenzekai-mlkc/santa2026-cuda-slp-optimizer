from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from src.models import Puzzle, serialize_program
from src.verifier import (
    MAX_INSTRUCTIONS,
    MAX_PROGRAM_BYTES,
    verify_program,
    verify_submission_csv,
)


class TestExactVerifier(unittest.TestCase):
    def setUp(self) -> None:
        self.base_puzzle = Puzzle(
            id="test_1",
            starting_values=(3, 5),
            targets=(1, 8, 15, 2),
            value_limit=20,
            registers=4,
        )

    def test_valid_all_four_ops_and_transient_target(self) -> None:
        # r0=3, r1=5
        # step 0: r2 = r1 - r0 = 2 (target 2 hit)
        # step 1: r2 = r0 * r1 = 15 (overwrites 2, target 15 hit)
        # step 2: r3 = r0 + r1 = 8 (target 8 hit)
        # step 3: r0 = r0 / r0 = 1 (overwrites source r0, target 1 hit)
        prog = [
            ["-", 1, 0, 2],
            ["*", 0, 1, 2],
            ["+", 0, 1, 3],
            ["/", 0, 0, 0],
        ]
        res = verify_program(self.base_puzzle, prog)
        self.assertTrue(res.valid, res.error)
        self.assertEqual(res.steps, 4)
        self.assertEqual(res.peak_value, 15)
        self.assertEqual(res.regs_used, 4)

        # Also validate JSON string input
        res_json = verify_program(self.base_puzzle, serialize_program(prog))
        self.assertTrue(res_json.valid, res_json.error)
        self.assertEqual(res_json.steps, 4)

    def test_read_before_write_overwrite_semantics(self) -> None:
        p = Puzzle("ov", (4, 6), (8, 10, 2, 1), value_limit=100, registers=2)
        prog = [
            ["+", 0, 0, 0],  # r0 = 4+4 = 8
            ["+", 0, 1, 1],  # r1 = 8+6 = 14
            ["-", 1, 0, 1],  # r1 = 14-8 = 6
            ["+", 0, 1, 0],  # r0 = 8+6 = 14
            ["-", 0, 1, 0],  # r0 = 14-6 = 8
            ["-", 0, 1, 1],  # r1 = 8-6 = 2 (hit 2)
            ["+", 0, 1, 0],  # r0 = 8+2 = 10 (hit 10)
            ["/", 0, 0, 0],  # r0 = 10/10 = 1 (hit 1)
        ]
        res = verify_program(p, prog)
        self.assertTrue(res.valid, res.error)
        self.assertEqual(res.steps, 8)

    def test_starting_values_already_satisfy_targets(self) -> None:
        p_all = Puzzle("all_start", (5, 7), (5, 7), value_limit=10, registers=4)
        res = verify_program(p_all, [])
        self.assertTrue(res.valid, res.error)
        self.assertEqual(res.steps, 0)

        # Even if starting register is overwritten on step 0, starting target remains satisfied
        p_partial = Puzzle("part_start", (5, 7), (5, 12), value_limit=20, registers=2)
        res2 = verify_program(p_partial, [["+", 0, 1, 0]])
        self.assertTrue(res2.valid, res2.error)
        self.assertEqual(res2.steps, 1)

    def test_exact_value_limit_and_one_boundaries(self) -> None:
        p = Puzzle("lim", (10, 10), (1, 20), value_limit=20, registers=4)
        res = verify_program(p, [["+", 0, 1, 2], ["/", 0, 1, 3]])
        self.assertTrue(res.valid, res.error)

        # Exceeding value_limit by 1 (even as intermediate) must fail
        p_over = Puzzle("over", (10, 11), (1,), value_limit=20, registers=4)
        res_over = verify_program(p_over, [["+", 0, 1, 2], ["-", 2, 0, 3]])
        self.assertFalse(res_over.valid)
        self.assertIn("exceeds value_limit", res_over.error or "")

    def test_large_10e18_overflow_rejected(self) -> None:
        vlim = 10**18
        p = Puzzle("big", (10**12, 10**12), (1,), value_limit=vlim, registers=4)
        res = verify_program(p, [["*", 0, 1, 2], ["/", 0, 0, 3]])
        self.assertFalse(res.valid)
        self.assertIn("exceeds value_limit", res.error or "")

    def test_zero_and_negative_results_rejected(self) -> None:
        p = Puzzle("neg", (3, 5), (2,), value_limit=20, registers=4)
        res_zero = verify_program(p, [["-", 0, 0, 2], ["-", 1, 0, 3]])
        self.assertFalse(res_zero.valid)
        self.assertIn("<= 0", res_zero.error or "")

        res_neg = verify_program(p, [["-", 0, 1, 2], ["-", 1, 0, 3]])
        self.assertFalse(res_neg.valid)
        self.assertIn("<= 0", res_neg.error or "")

    def test_non_exact_division_rejected(self) -> None:
        p = Puzzle("div", (15, 4), (3,), value_limit=20, registers=4)
        res = verify_program(p, [["/", 0, 1, 2]])
        self.assertFalse(res.valid)
        self.assertIn("non-exact division", res.error or "")

        p_small = Puzzle("div2", (3, 5), (1,), value_limit=20, registers=4)
        res2 = verify_program(p_small, [["/", 0, 1, 2]])
        self.assertFalse(res2.valid)
        self.assertIn("non-exact division", res2.error or "")

    def test_uninitialized_register_read_rejected(self) -> None:
        p = Puzzle("uninit", (3,), (6,), value_limit=20, registers=4)
        res_i = verify_program(p, [["+", 1, 0, 2]])
        self.assertFalse(res_i.valid)
        self.assertIn("uninitialized", res_i.error or "")

        res_j = verify_program(p, [["+", 0, 2, 2]])
        self.assertFalse(res_j.valid)
        self.assertIn("uninitialized", res_j.error or "")

    def test_register_bounds_negative_and_oob_rejected(self) -> None:
        p = Puzzle("bounds", (3, 5), (8,), value_limit=20, registers=4)
        # Writing to last valid register index (3) succeeds
        self.assertTrue(verify_program(p, [["+", 0, 1, 3]]).valid)
        # Negative indices must fail (guard against Python negative indexing)
        self.assertFalse(verify_program(p, [["+", -1, 0, 2]]).valid)
        self.assertFalse(verify_program(p, [["+", 0, -1, 2]]).valid)
        self.assertFalse(verify_program(p, [["+", 0, 1, -1]]).valid)
        # Index == registers must fail
        self.assertFalse(verify_program(p, [["+", 0, 1, 4]]).valid)
        self.assertFalse(verify_program(p, [["+", 4, 0, 2]]).valid)
        self.assertFalse(verify_program(p, [["+", 0, 4, 2]]).valid)

    def test_strict_types_and_schema_rejected(self) -> None:
        p = Puzzle("types", (3, 5), (8,), value_limit=20, registers=4)
        bad_programs = [
            [["%", 0, 1, 2]],
            [["//", 0, 1, 2]],
            [["**", 0, 1, 2]],
            [[1, 0, 1, 2]],
            [["+", True, 1, 2]],
            [["+", 0, False, 2]],
            [["+", 0, 1, True]],
            [["+", 0.0, 1, 2]],
            [["+", "0", 1, 2]],
            [["+", 0, 1]],
            [["+", 0, 1, 2, 3]],
        ]
        for bp in bad_programs:
            res = verify_program(p, bp)
            self.assertFalse(res.valid, f"Expected failure for {bp!r}")

        bad_jsons = [
            "not json",
            '{"op": "+"}',
            '[["+", true, 1, 2]]',
            '[["+", 0.0, 1, 2]]',
            '[["+", NaN, 1, 2]]',
            '[["+", Infinity, 1, 2]]',
            "\ud800",
        ]
        for bj in bad_jsons:
            res = verify_program(p, bj)
            self.assertFalse(res.valid, f"Expected failure for JSON {bj!r}")

    def test_missing_target_rejected(self) -> None:
        p = Puzzle("miss", (3, 5), (8, 15), value_limit=20, registers=4)
        res = verify_program(p, [["+", 0, 1, 2]])
        self.assertFalse(res.valid)
        self.assertEqual(res.missing_targets, (15,))

    def test_instruction_and_byte_limits(self) -> None:
        p = Puzzle("limits", (1,), (1,), value_limit=10, registers=2)
        # Exactly max_instructions allowed
        prog_exact = [["*", 0, 0, 1]] * MAX_INSTRUCTIONS
        res_ok = verify_program(p, prog_exact)
        self.assertTrue(res_ok.valid, res_ok.error)

        # max_instructions + 1 rejected
        prog_too_many = [["*", 0, 0, 1]] * (MAX_INSTRUCTIONS + 1)
        res_many = verify_program(p, prog_too_many)
        self.assertFalse(res_many.valid)
        self.assertIn("Instruction count", res_many.error or "")

        # Raw JSON byte limit exact boundary and +1
        base = "[]"
        padded_ok = base + (" " * (MAX_PROGRAM_BYTES - len(base)))
        self.assertTrue(verify_program(p, padded_ok).valid)
        padded_bad = base + (" " * (MAX_PROGRAM_BYTES - len(base) + 1))
        res_bytes = verify_program(p, padded_bad)
        self.assertFalse(res_bytes.valid)
        self.assertIn("byte size", res_bytes.error or "")

        # In-memory byte limit enforcement via custom tight cap
        res_mem_cap = verify_program(p, [["*", 0, 0, 1]], max_program_bytes=10)
        self.assertFalse(res_mem_cap.valid)
        self.assertIn("byte size", res_mem_cap.error or "")

    def test_verify_submission_csv_cases(self) -> None:
        puzzles = [
            Puzzle("p1", (3, 5), (8,), value_limit=20, registers=4),
            Puzzle("p2", (2,), (4,), value_limit=20, registers=4),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)

            # 1. Valid CSV
            good = tmp / "good.csv"
            with good.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["id", "program"])
                w.writerow(["p1", '[["+",0,1,2]]'])
                w.writerow(["p2", '[["+",0,0,1]]'])
            res = verify_submission_csv(puzzles, good)
            self.assertTrue(res.valid, res.errors)
            self.assertEqual(res.total_steps, 2)
            self.assertEqual(res.valid_count, 2)

            # 2. Wrong order fails
            reordered = tmp / "reordered.csv"
            with reordered.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["id", "program"])
                w.writerow(["p2", '[["+",0,0,1]]'])
                w.writerow(["p1", '[["+",0,1,2]]'])
            self.assertFalse(verify_submission_csv(puzzles, reordered).valid)

            # 3. Duplicate ID fails
            dup = tmp / "dup.csv"
            with dup.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["id", "program"])
                w.writerow(["p1", '[["+",0,1,2]]'])
                w.writerow(["p1", '[["+",0,1,2]]'])
            self.assertFalse(verify_submission_csv(puzzles, dup).valid)

            # 4. Single invalid puzzle fails whole submission
            one_bad = tmp / "one_bad.csv"
            with one_bad.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["id", "program"])
                w.writerow(["p1", '[["+",0,1,2]]'])
                w.writerow(["p2", '[["-",0,0,1]]'])  # result 0 invalid
            res_bad = verify_submission_csv(puzzles, one_bad)
            self.assertFalse(res_bad.valid)
            self.assertEqual(res_bad.valid_count, 1)

            # 5. Oversized >128 KiB program cell fails cleanly (no csv field_size crash)
            oversized = tmp / "oversized.csv"
            huge_json = '[["+",0,1,2]]' + (" " * (MAX_PROGRAM_BYTES + 100))
            with oversized.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["id", "program"])
                w.writerow(["p1", huge_json])
                w.writerow(["p2", '[["+",0,0,1]]'])
            res_over = verify_submission_csv(puzzles, oversized)
            self.assertFalse(res_over.valid)
            self.assertTrue(any("byte size" in e for e in res_over.errors))

            # 6. UTF-8 BOM rejected
            bom = tmp / "bom.csv"
            bom.write_bytes(b'\xef\xbb\xbfid,program\r\np1,"[[""+"",0,1,2]]"\r\np2,"[[""+"",0,0,1]]"\r\n')
            self.assertFalse(verify_submission_csv(puzzles, bom).valid)

            # 7. Duplicate puzzle IDs in reference puzzle list rejected
            res_dup_ref = verify_submission_csv([puzzles[0], puzzles[0]], good)
            self.assertFalse(res_dup_ref.valid)
            self.assertTrue(any("Duplicate puzzle id" in e for e in res_dup_ref.errors))

    def test_puzzle_definition_strict_sanity_and_serialize_guard(self) -> None:
        # Boolean registers / value_limit / target matching int 1 must be rejected
        self.assertFalse(verify_program(Puzzle("b1", (1,), (1,), 10, True), []).valid)  # type: ignore[arg-type]
        self.assertFalse(verify_program(Puzzle("b2", (1,), (1,), True, 2), []).valid)  # type: ignore[arg-type]
        self.assertFalse(verify_program(Puzzle("b3", (1,), (True,), 10, 2), []).valid)  # type: ignore[arg-type]
        self.assertFalse(verify_program(Puzzle("z1", (), (), 0, 2), []).valid)
        self.assertFalse(verify_program(Puzzle("t0", (1,), (0,), 10, 2), []).valid)

        with self.assertRaises(ValueError):
            serialize_program([["+", 0, 1, 2, 99]])


if __name__ == "__main__":
    unittest.main()
