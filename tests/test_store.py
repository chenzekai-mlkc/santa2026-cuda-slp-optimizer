from __future__ import annotations

import concurrent.futures
import csv
import json
import tempfile
import unittest
from pathlib import Path

from src.models import Puzzle
from src.store import SolutionStore
from src.verifier import verify_submission_csv


class TestSolutionStore(unittest.TestCase):
    def setUp(self) -> None:
        self.p1 = Puzzle("p1", (3, 5), (8,), value_limit=100, registers=6)
        self.p2 = Puzzle("p2", (2,), (8,), value_limit=100, registers=6)

    def test_monotonic_update_and_invalid_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = SolutionStore(Path(tmpdir) / "store")

            # Invalid solution must be rejected and not saved
            bad = store.update(self.p1, [["-", 0, 1, 2]], solver="bad_solver")
            self.assertEqual(bad.status, "invalid")
            self.assertIsNone(store.get("p1"))

            # First valid solution (3 steps): 3+3=6, 6+3=9, 9-1? Wait: make 3-step valid: r2=5/5=1, r3=3+5=8? Even simpler:
            prog_3 = [["/", 0, 0, 2], ["+", 0, 2, 3], ["+", 3, 3, 4]]  # 1, 4, 8
            r_add = store.update(self.p1, prog_3, solver="s_3step")
            self.assertEqual(r_add.status, "added")
            self.assertEqual(r_add.new_steps, 3)

            # Worse solution (4 steps) must not replace
            prog_4 = [["/", 0, 0, 2], ["+", 2, 2, 2], ["+", 2, 2, 2], ["+", 2, 2, 2]]
            r_worse = store.update(self.p1, prog_4, solver="s_4step")
            self.assertEqual(r_worse.status, "unchanged")
            self.assertEqual(store.get("p1").solver, "s_3step")  # type: ignore[union-attr]

            # Tied solution (3 steps) must NOT replace (strictly fewer required)
            prog_3b = [["/", 1, 1, 2], ["+", 0, 2, 3], ["+", 3, 3, 4]]
            r_tie = store.update(self.p1, prog_3b, solver="s_3step_b")
            self.assertEqual(r_tie.status, "unchanged")
            self.assertEqual(store.get("p1").solver, "s_3step")  # type: ignore[union-attr]

            # Invalid solution must not overwrite existing valid solution
            r_bad2 = store.update(self.p1, [], solver="empty_bad")
            self.assertEqual(r_bad2.status, "invalid")
            self.assertEqual(store.get("p1").steps, 3)  # type: ignore[union-attr]

            # Strictly better solution (1 step) MUST replace
            prog_1 = [["+", 0, 1, 2]]
            r_imp = store.update(self.p1, prog_1, solver="s_1step")
            self.assertEqual(r_imp.status, "improved")
            self.assertEqual(r_imp.old_steps, 3)
            self.assertEqual(r_imp.new_steps, 1)
            sol = store.get("p1")
            self.assertIsNotNone(sol)
            self.assertEqual(sol.steps, 1)  # type: ignore[union-attr]
            self.assertEqual(sol.solver, "s_1step")  # type: ignore[union-attr]

    def test_import_export_and_missing_guard(self) -> None:
        puzzles = [self.p1, self.p2]
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            store = SolutionStore(tmp / "store")

            # Seed p1 with optimal 1-step solution
            store.update(self.p1, [["+", 0, 1, 2]], solver="opt")

            # Export must fail while p2 is missing
            with self.assertRaises(RuntimeError):
                store.export_submission(puzzles, tmp / "out.csv")

            # Import CSV containing worse p1 (3 steps) and valid p2 (2 steps: 2+2=4, 4+4=8)
            in_csv = tmp / "in.csv"
            with in_csv.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["id", "program"])
                w.writerow(["p1", '[["/",0,0,2],["+",0,2,3],["+",3,3,4]]'])
                w.writerow(["p2", '[["+",0,0,1],["+",1,1,2]]'])

            counts = store.import_submission_csv(puzzles, in_csv, solver="imported")
            self.assertEqual(counts["unchanged"], 1)  # p1 kept optimal 1-step
            self.assertEqual(counts["added"], 1)      # p2 added 2-step

            out_csv = tmp / "sub.csv"
            res = store.export_submission(puzzles, out_csv)
            self.assertTrue(res.valid)
            self.assertEqual(res.total_steps, 3)  # 1 + 2

            # Independent verifier check on disk
            res2 = verify_submission_csv(puzzles, out_csv)
            self.assertTrue(res2.valid)
            self.assertEqual(res2.total_steps, 3)

    def test_unsafe_puzzle_id_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = SolutionStore(Path(tmpdir) / "store")
            for bad_id in ("../escape", "a/b", "a\\b", "D:evil", "", ".", "..", "CON", "nul.txt"):
                with self.assertRaises(ValueError, msg=f"Expected rejection for {bad_id!r}"):
                    store.get(bad_id)

    def test_corrupt_and_tampered_store_files_do_not_block_valid_update(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "store"
            store = SolutionStore(root)

            # 1. Corrupt JSON file on disk
            (root / "p1.json").write_text("{corrupt", encoding="utf-8")
            res1 = store.update(self.p1, [["+", 0, 1, 2]], solver="repair1")
            self.assertEqual(res1.status, "added")
            self.assertEqual(store.get("p1").steps, 1)  # type: ignore[union-attr]

            # 2. Tampered file claiming 0 steps with invalid empty program
            (root / "p1.json").write_text(
                json.dumps(
                    {
                        "id": "p1",
                        "steps": 0,
                        "byte_size": 2,
                        "solver": "tampered",
                        "updated_at": "now",
                        "program": [],
                    }
                ),
                encoding="utf-8",
            )
            res2 = store.update(self.p1, [["+", 0, 1, 2]], solver="repair2")
            self.assertEqual(res2.status, "added")
            sol = store.get("p1")
            self.assertIsNotNone(sol)
            self.assertEqual(sol.steps, 1)  # type: ignore[union-attr]
            self.assertEqual(sol.solver, "repair2")  # type: ignore[union-attr]

            # 3. Tampered deflated metadata (steps=0) on a VALID 1-step program:
            #    worse 3-step candidate MUST NOT overwrite it (strict monotonicity preserved)
            prog_3 = [["/", 0, 0, 2], ["+", 0, 2, 3], ["+", 3, 3, 4]]
            (root / "p1.json").write_text(
                json.dumps(
                    {
                        "id": "p1",
                        "steps": 0,
                        "byte_size": 15,
                        "solver": "good_1step",
                        "updated_at": "now",
                        "program": [["+", 0, 1, 2]],
                    }
                ),
                encoding="utf-8",
            )
            res3 = store.update(self.p1, prog_3, solver="worse_3step")
            self.assertEqual(res3.status, "unchanged")
            self.assertEqual(res3.old_steps, 1)
            sol3 = store.get("p1")
            self.assertIsNotNone(sol3)
            self.assertEqual(sol3.steps, 1)  # type: ignore[union-attr]
            self.assertEqual(sol3.solver, "good_1step")  # type: ignore[union-attr]

            # 4. Tampered inflated metadata (steps=5) on a VALID 1-step program:
            #    worse 3-step candidate MUST NOT overwrite it either
            (root / "p1.json").write_text(
                json.dumps(
                    {
                        "id": "p1",
                        "steps": 5,
                        "byte_size": 15,
                        "solver": "good_1step",
                        "updated_at": "now",
                        "program": [["+", 0, 1, 2]],
                    }
                ),
                encoding="utf-8",
            )
            res4 = store.update(self.p1, prog_3, solver="worse_3step")
            self.assertEqual(res4.status, "unchanged")
            self.assertEqual(res4.old_steps, 1)
            sol4 = store.get("p1")
            self.assertIsNotNone(sol4)
            self.assertEqual(sol4.steps, 1)  # type: ignore[union-attr]
            self.assertEqual(sol4.solver, "good_1step")  # type: ignore[union-attr]

            # 5. Tampered inflated metadata (steps=5) on an INVALID program:
            #    valid 3-step candidate replaces it as "added" (old_steps=None)
            (root / "p1.json").write_text(
                json.dumps(
                    {
                        "id": "p1",
                        "steps": 5,
                        "byte_size": 2,
                        "solver": "tampered_bad",
                        "updated_at": "now",
                        "program": [],
                    }
                ),
                encoding="utf-8",
            )
            res5 = store.update(self.p1, prog_3, solver="repair5")
            self.assertEqual(res5.status, "added")
            self.assertIsNone(res5.old_steps)
            self.assertEqual(store.get("p1").steps, 3)  # type: ignore[union-attr]

            # 6. Boolean steps/byte_size in JSON rejected by get()
            (root / "p1.json").write_text(
                json.dumps(
                    {
                        "id": "p1",
                        "steps": True,
                        "byte_size": 15,
                        "solver": "bool_bad",
                        "updated_at": "now",
                        "program": [["+", 0, 1, 2]],
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                store.get("p1")

    def test_unsafe_puzzle_id_rejected_even_with_invalid_program(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = SolutionStore(Path(tmpdir) / "store")
            bad_puzzle = Puzzle("../escape", (3, 5), (8,), value_limit=100, registers=6)
            with self.assertRaises(ValueError):
                store.update(bad_puzzle, [], solver="bad")

    def test_export_duplicate_puzzles_does_not_clobber_existing_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            store = SolutionStore(tmp / "store")
            store.update(self.p1, [["+", 0, 1, 2]], solver="opt")
            out = tmp / "sub.csv"
            res = store.export_submission([self.p1], out)
            self.assertTrue(res.valid)
            before = out.read_text(encoding="utf-8")

            with self.assertRaises(ValueError):
                store.export_submission([self.p1, self.p1], out)
            self.assertEqual(out.read_text(encoding="utf-8"), before)

    def test_concurrent_updates_preserve_strict_monotonicity(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = SolutionStore(Path(tmpdir) / "store")
            # Build 4 valid programs of lengths 1, 2, 3, 4 for p1: starts=(3,5), target=(8,)
            progs = [
                [["+", 0, 1, 2]],  # 1 step
                [["+", 0, 0, 2], ["+", 0, 1, 3]],  # 2 steps
                [["/", 0, 0, 2], ["+", 0, 2, 3], ["+", 3, 3, 4]],  # 3 steps
                [["/", 0, 0, 2], ["+", 2, 2, 2], ["+", 2, 2, 2], ["+", 2, 2, 2]],  # 4 steps
            ]
            work = [(progs[i % len(progs)], f"worker_{i}") for i in range(40)]

            def submit(item: tuple[list[list[object]], str]) -> str:
                prog, name = item
                return store.update(self.p1, prog, solver=name).status

            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
                statuses = list(ex.map(submit, work))

            self.assertNotIn("invalid", statuses)
            sol = store.get("p1")
            self.assertIsNotNone(sol)
            self.assertEqual(sol.steps, 1)  # type: ignore[union-attr]

    def test_export_empty_puzzles_rejected_and_dotted_filename(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            store = SolutionStore(tmp / "store")
            with self.assertRaises(ValueError):
                store.export_submission([], tmp / "empty.csv")

            store.update(self.p1, [["+", 0, 1, 2]], solver="opt")
            out = tmp / "sub.v1.2"
            res = store.export_submission([self.p1], out)
            self.assertTrue(res.valid)
            self.assertTrue(out.exists())


if __name__ == "__main__":
    unittest.main()
