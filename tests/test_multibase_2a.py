from __future__ import annotations

import random
import unittest

from src.models import Puzzle
from src.solvers.baseline_v1 import solve_puzzle_baseline_v1
from src.solvers.multibase_2a import (
    solve_hybrid_multibase,
    solve_pure_multibase,
    solve_puzzle_multibase_2a,
)
from src.solvers.postprocess import eliminate_dead_code
from src.verifier import verify_program


class TestMultibase2A(unittest.TestCase):
    def test_dce_removes_unused_instructions_and_preserves_targets(self) -> None:
        p = Puzzle("dce", (3, 5), (8, 15), value_limit=100, registers=8)
        prog = [
            ("+", 0, 0, 2),  # dead: r2 = 6 (never used)
            ("+", 0, 1, 3),  # live: r3 = 8 (target 8)
            ("*", 0, 1, 4),  # live: r4 = 15 (target 15)
            ("+", 2, 2, 5),  # dead: r5 = 12 (never used, depends on dead r2)
            ("+", 0, 1, 6),  # duplicate target 8 (dead since step 1 already produced 8)
        ]
        self.assertTrue(verify_program(p, prog).valid)
        cleaned = eliminate_dead_code(p, prog)
        self.assertEqual(len(cleaned), 2)
        res = verify_program(p, cleaned)
        self.assertTrue(res.valid, res.error)

    def test_dce_prefers_already_live_duplicate_target_producer(self) -> None:
        # Step 0 produces target 6 (unused later), step 1 produces 6 and feeds step 2 -> target 12.
        # DCE should drop step 0 and keep steps 1 & 2!
        p = Puzzle("dce_dup", (3,), (6, 12), value_limit=100, registers=6)
        prog = [
            ("+", 0, 0, 1),  # r1 = 6 (dead once step 1 is live)
            ("+", 0, 0, 2),  # r2 = 6 (live, feeds step 2)
            ("+", 2, 2, 3),  # r3 = 12 (target 12)
        ]
        cleaned = eliminate_dead_code(p, prog)
        self.assertEqual(len(cleaned), 2)
        self.assertTrue(verify_program(p, cleaned).valid)

    def test_tight_headroom_60bit_valid_and_beats_v1(self) -> None:
        big = (1 << 59) - 1
        rng = random.Random(2026)
        tgts = tuple(sorted([big - rng.randint(1, 10**16) for _ in range(15)] + [big]))
        p = Puzzle("tight_60b", (1569,), tgts, value_limit=big, registers=48)

        v1_prog, _ = solve_puzzle_baseline_v1(p)
        p2a_prog, winner = solve_puzzle_multibase_2a(p, fast_mode=True)
        self.assertIsNotNone(p2a_prog)
        res = verify_program(p, p2a_prog)  # type: ignore[arg-type]
        self.assertTrue(res.valid, f"{winner} failed verification: {res.error}")
        self.assertLess(res.steps, len(v1_prog))

    def test_starting_one_in_scratch_and_many_starts(self) -> None:
        p = Puzzle(
            "many_starts",
            tuple(range(100, 147)) + (1,),
            (50000, 1234567, 987654321),
            value_limit=10**10,
            registers=48,
        )
        for fn in (
            lambda: solve_pure_multibase(p, dict_size=40, beam_width=60, use_delta=True),
            lambda: solve_hybrid_multibase(p, dict_size=24, beam_width=60),
        ):
            prog = fn()
            if prog is not None:
                res = verify_program(p, prog)
                self.assertTrue(res.valid, res.error)

    def test_zero_remaining_and_small_puzzles(self) -> None:
        p0 = Puzzle("zero", (3, 5), (3, 5), value_limit=10, registers=48)
        prog0, _ = solve_puzzle_multibase_2a(p0, fast_mode=True)
        self.assertEqual(prog0, [])

        p_tiny = Puzzle("tiny", (2, 3), (7, 11), value_limit=20, registers=48)
        prog_t, _ = solve_puzzle_multibase_2a(p_tiny, fast_mode=True)
        self.assertIsNone(prog_t)  # Handled by exact A* in baseline_v1

    def test_fuzz_diverse_synthetic_puzzles_verified(self) -> None:
        rng = random.Random(1337)
        for trial in range(25):
            regs = rng.choice([12, 16, 24, 36, 48])
            vlim = rng.choice([1000, 10**6, 10**9, 10**13, 10**18, (1 << 59) - 1])
            n_starts = rng.randint(1, min(8, regs - 4))
            starts = tuple(sorted(rng.sample(range(1, min(2000, vlim) + 1), n_starts)))
            n_tgts = rng.randint(2, 16)
            tgts = tuple(sorted(set(rng.randint(1, vlim) for _ in range(n_tgts))))
            p = Puzzle(f"fuzz_2a_{trial}", starts, tgts, vlim, regs)
            prog, winner = solve_puzzle_multibase_2a(p, fast_mode=True)
            if prog is not None:
                res = verify_program(p, prog)
                self.assertTrue(res.valid, f"{p.id} ({winner}) invalid: {res.error}")


if __name__ == "__main__":
    unittest.main()
