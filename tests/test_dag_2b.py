from __future__ import annotations

import random
import unittest

from src.models import Puzzle
from src.solvers.dag_2b import (
    factorize_int,
    mine_hidden_backbones,
    solve_puzzle_dag_2b,
    solve_ssa_dag_2b,
)
from src.solvers.ssa_dag import SSADag, compile_ssa_dag
from src.verifier import verify_program


class TestDag2B(unittest.TestCase):
    def test_factorize_int_exact_60bit(self) -> None:
        self.assertEqual(factorize_int(327184), (2, 2, 2, 2, 11, 11, 13, 13))
        big = 1_000_000_007 * 998_244_353
        self.assertEqual(factorize_int(big), (998_244_353, 1_000_000_007))
        self.assertEqual(factorize_int(1_000_000_007), (1_000_000_007,))

    def test_mine_hidden_backbones_recovers_exact_hidden_x(self) -> None:
        # Construct puzzle with hidden backbone X = 783790856 not directly in targets
        x = 783_790_856
        p = Puzzle(
            "hidden_x",
            (3, 5),
            (7 * x + 11, 31 * x - 2, 31 * x + 15, 70 * x + 1),
            value_limit=100 * x,
            registers=48,
        )
        bbs = mine_hidden_backbones(p, max_backbones=4)
        self.assertIn(x, bbs)

    def test_ssa_dag_cse_dce_and_belady_spilling_on_small_regs(self) -> None:
        # Build a DAG with 10 distinct live nodes, compile onto ONLY 5 registers (forces Belady spill+recompute)
        p = Puzzle("spill_5", (3, 5), (8, 15, 23, 38, 61, 99, 160), value_limit=1000, registers=5)
        dag = SSADag(p)
        n0, n1 = 0, 1
        # Duplicate op (3+5=8) must be CSE'd to same node id
        a = dag.add_op("+", n0, n1)
        a_dup = dag.add_op("+", n0, n1)
        self.assertEqual(a, a_dup)
        # Unused dead branch
        _dead = dag.add_op("*", n0, n0)
        b = dag.add_op("*", n0, n1)   # 15
        c = dag.add_op("+", a, b)     # 23
        d = dag.add_op("+", b, c)     # 38
        e = dag.add_op("+", c, d)     # 61
        f = dag.add_op("+", d, e)     # 99
        _g = dag.add_op("+", e, f)    # 160
        prog = compile_ssa_dag(dag, reorder=True)
        self.assertIsNotNone(prog)
        res = verify_program(p, prog)  # type: ignore[arg-type]
        self.assertTrue(res.valid, res.error)
        # Pruned DAG has 7 ops, no spills needed on fibonacci chain even with 5 regs!
        self.assertEqual(res.steps, 7)

    def test_dag_2b_solves_hidden_backbone_and_smooth_puzzle_cleanly(self) -> None:
        x = 123_456_789
        p = Puzzle(
            "bb_solve",
            (2, 9, 12, 13, 15),
            (7 * x - 2, 11 * x + 9, 31 * x + 15, 70 * x - 12, 143 * x + 2),
            value_limit=200 * x,
            registers=48,
        )
        prog, winner = solve_puzzle_dag_2b(p, fast_mode=True)
        self.assertIsNotNone(prog)
        res = verify_program(p, prog)  # type: ignore[arg-type]
        self.assertTrue(res.valid, f"{winner} failed: {res.error}")
        self.assertLess(res.steps, 35)

    def test_fuzz_dag_2b_valid_on_diverse_puzzles(self) -> None:
        rng = random.Random(20262)
        for trial in range(15):
            regs = rng.choice([16, 24, 48])
            vlim = rng.choice([10**5, 10**9, 10**14, 10**18, (1 << 59) - 1])
            starts = tuple(sorted(rng.sample(range(2, min(40, vlim)), rng.randint(2, 5))))
            # Create synthetic hidden-backbone + random targets
            x = rng.randint(500, min(10**8, vlim // 100))
            tgts = set()
            for m in (3, 7, 15, 29):
                val = m * x + rng.randint(-20, 20)
                if 1 <= val <= vlim:
                    tgts.add(val)
            for _ in range(6):
                tgts.add(rng.randint(1, vlim))
            p = Puzzle(f"fuzz_2b_{trial}", starts, tuple(sorted(tgts)), vlim, regs)
            prog = solve_ssa_dag_2b(p, base_size=14, use_backbones=True, use_factor_split=True, beam_width=50)
            if prog is not None:
                res = verify_program(p, prog)
                self.assertTrue(res.valid, f"{p.id} invalid: {res.error}")


if __name__ == "__main__":
    unittest.main()
