from __future__ import annotations

import random
import unittest

from src.models import Puzzle
from src.solvers.baseline_v1 import (
    decompose_var_wnaf,
    solve_binary_fallback,
    solve_hybrid_dag,
    solve_puzzle_baseline_v1,
    solve_pure_wnaf,
    solve_tiny_astar,
)
from src.verifier import verify_program


class TestBaselineV1(unittest.TestCase):
    def test_zero_remaining_targets(self) -> None:
        p = Puzzle("zero", (3, 5), (3, 5), value_limit=5, registers=48)
        prog, _ = solve_puzzle_baseline_v1(p)
        self.assertEqual(prog, [])
        self.assertTrue(verify_program(p, prog).valid)

    def test_exact_value_limit_equals_target_tight_headroom(self) -> None:
        # Target == value_limit near 10^18, odd with trailing 1-bits that would trigger -d overflow if unguarded
        big = (1 << 59) - 1  # all 1s -> mod 128 == 127 -> -1 would exceed big!
        p = Puzzle("tight_big", (137, 509), (big - 129, big), value_limit=big, registers=48)
        prog, _ = solve_puzzle_baseline_v1(p)
        res = verify_program(p, prog)
        self.assertTrue(res.valid, res.error)

        # Also test each pure/hybrid sub-strategy directly on this adversarial tight-headroom case
        for max_odd, max_k in ((7, 8), (63, 10), (75, 8)):
            pr = solve_pure_wnaf(p, max_odd, max_k, False)
            self.assertIsNotNone(pr)
            r = verify_program(p, pr)  # type: ignore[arg-type]
            self.assertTrue(r.valid, f"pure_wnaf({max_odd},{max_k}) failed: {r.error}")

        hd = solve_hybrid_dag(p, 7, 8)
        self.assertIsNotNone(hd)
        r_hd = verify_program(p, hd)  # type: ignore[arg-type]
        self.assertTrue(r_hd.valid, f"hybrid_dag failed: {r_hd.error}")

    def test_tiny_value_limit_7_and_overlap(self) -> None:
        # Matches real scored_0348 edge case: starts=(1,), targets=(1, 2, 5), vlim=7
        p = Puzzle("tiny_7", (1,), (1, 2, 5), value_limit=7, registers=48)
        prog, name = solve_puzzle_baseline_v1(p)
        res = verify_program(p, prog)
        self.assertTrue(res.valid, res.error)
        self.assertEqual(name, "tiny_astar")
        self.assertLessEqual(res.steps, 3)  # 1+1=2, 2+2=4, 4+1=5 -> 3 ops optimal

    def test_tiny_astar_exact_optimality(self) -> None:
        # starts=(5, 6, 7), targets=(5, 8), vlim=8 -> 2 ops optimal: 6-5=1, 7+1=8
        p = Puzzle("tiny_opt", (5, 6, 7), (5, 8), value_limit=8, registers=48)
        prog = solve_tiny_astar(p)
        self.assertIsNotNone(prog)
        res = verify_program(p, prog)  # type: ignore[arg-type]
        self.assertTrue(res.valid, res.error)
        self.assertEqual(res.steps, 2)

    def test_hybrid_dag_exploits_gcd_and_near_multiple(self) -> None:
        # Targets sharing large factor and near-multiple structure
        base = 123456789
        p = Puzzle(
            "dag_struct",
            (3, 5, 7),
            (base * 5, base * 7, base * 7 + 13, base * 14 - 5),
            value_limit=base * 20,
            registers=48,
        )
        prog = solve_hybrid_dag(p, max_odd=7, max_pow2_k=8)
        self.assertIsNotNone(prog)
        res = verify_program(p, prog)  # type: ignore[arg-type]
        self.assertTrue(res.valid, res.error)
        # Should be dramatically shorter than solving 4 independent ~31-bit numbers
        self.assertLess(res.steps, 35)

    def test_decompose_var_wnaf_never_exceeds_vlim(self) -> None:
        table = set(range(1, 64, 2)) | {1 << k for k in range(1, 11)}
        for n in (1, 2, 3, 63, 64, 65, 127, 128, 255, 1023, (1 << 55) - 1, 10**18):
            seed, steps = decompose_var_wnaf(n, 63, 10, table, n)
            self.assertIn(seed, table)
            cur = seed
            for sk, sign, d in steps:
                cur = cur * (1 << sk)
                self.assertLessEqual(cur, n, f"Shift overflowed vlim={n} at cur={cur}")
                if sign == 1:
                    cur += d
                elif sign == -1:
                    cur -= d
                self.assertGreaterEqual(cur, 1)
                self.assertLessEqual(cur, n)
            self.assertEqual(cur, n)

        # Guard against infinite loop when 1 is missing from table_vals or n < 1
        with self.assertRaises(ValueError):
            decompose_var_wnaf(50000, 7, 8, {2, 3, 5, 7}, 10**6)
        with self.assertRaises(ValueError):
            decompose_var_wnaf(0, 7, 8, {1, 2}, 100)

    def test_starting_value_overwrite_no_stale_keyerror(self) -> None:
        # Regression test: realistic 8-start, 32-target, 48-reg puzzle that previously crashed with KeyError: 66
        odds = list(range(3, 76, 2))
        targets = tuple(
            (1 << 40)
            + (odds[i % len(odds)] << 24)
            + (odds[(i + 13) % len(odds)] << 12)
            + odds[(i + 25) % len(odds)]
            for i in range(32)
        )
        p = Puzzle(
            "realistic_8start_48reg",
            (66, 68, 70, 72, 74, 76, 78, 80),
            targets,
            value_limit=10**15,
            registers=48,
        )
        prog_wnaf = solve_pure_wnaf(p, 75, 8, False)
        self.assertIsNotNone(prog_wnaf)
        self.assertTrue(verify_program(p, prog_wnaf).valid)  # type: ignore[arg-type]

        prog, _ = solve_puzzle_baseline_v1(p)
        self.assertTrue(verify_program(p, prog).valid)

        # Also regression test full 48-register starting file
        p_full = Puzzle("full_48", tuple(range(100, 148)), (50000, 60000), value_limit=10**6, registers=48)
        prog_full, _ = solve_puzzle_baseline_v1(p_full)
        self.assertTrue(verify_program(p_full, prog_full).valid)

    def test_starting_one_in_scratch_register_no_hang_or_clobber(self) -> None:
        # Regression test: starting value 1 in reg 47 (scratch reg) previously hung forever in solve_hybrid_dag
        p = Puzzle(
            "one_in_reg47",
            tuple(range(100, 147)) + (1,),
            (50000, 60001),
            value_limit=10**6,
            registers=48,
        )
        for fn in (
            lambda q: solve_hybrid_dag(q, 7, 8),
            lambda q: solve_pure_wnaf(q, 15, 10, False),
            lambda q: solve_pure_wnaf(q, 31, 10, True),
        ):
            pr = fn(p)
            if pr is not None:
                res = verify_program(p, pr)
                self.assertTrue(res.valid, res.error)

        prog, _ = solve_puzzle_baseline_v1(p)
        self.assertTrue(verify_program(p, prog).valid)

    def test_small_register_puzzles_and_binary_fallback(self) -> None:
        cases = [
            Puzzle("reg1_self", (5,), (1, 2, 4), value_limit=10, registers=1),
            Puzzle("reg2_basic", (5,), (17, 100), value_limit=100, registers=2),
            Puzzle("reg3_start_in_scratch", (10, 20, 1), (100,), value_limit=1000, registers=3),
            Puzzle("reg4_basic", (3,), (100, 999), value_limit=1000, registers=4),
            Puzzle("reg20_overwrite", (6, 10, 12, 14, 18, 20), (1000001, 1000013, 1000015), value_limit=10**9, registers=20),
        ]
        for p in cases:
            fb = solve_binary_fallback(p)
            self.assertIsNotNone(fb, f"binary fallback returned None for {p.id}")
            self.assertTrue(verify_program(p, fb).valid)  # type: ignore[arg-type]

            prog, _ = solve_puzzle_baseline_v1(p)
            res = verify_program(p, prog)
            self.assertTrue(res.valid, f"{p.id} failed: {res.error}")

    def test_fuzz_diverse_synthetic_puzzles(self) -> None:
        rng = random.Random(2026)
        for trial in range(50):
            regs = rng.choice([2, 3, 4, 8, 16, 20, 32, 48])
            vlim = rng.choice([7, 15, 31, 63, 64, 65, 100, 1000, 10**6, 10**12, 10**18, (1 << 59) - 1])
            n_starts = rng.randint(1, min(regs, min(10, vlim)))
            starts = tuple(sorted(rng.sample(range(1, min(vlim, 2000) + 1), min(n_starts, min(vlim, 2000)))))
            n_tgts = rng.randint(1, min(20, vlim))
            if vlim <= 1000:
                tgts = tuple(sorted(rng.sample(range(1, vlim + 1), n_tgts)))
            else:
                tgts = tuple(sorted(set(rng.randint(1, vlim) for _ in range(n_tgts))))
            p = Puzzle(f"fuzz_{trial}", starts, tgts, vlim, regs)
            prog, _ = solve_puzzle_baseline_v1(p)
            res = verify_program(p, prog)
            self.assertTrue(res.valid, f"{p.id} failed: {res.error}")


if __name__ == "__main__":
    unittest.main()
