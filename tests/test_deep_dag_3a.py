from __future__ import annotations

import random
import unittest

from src.models import Puzzle
from src.solvers.deep_dag_3a import (
    mine_hierarchical_ancestors,
    solve_deep_dag_3a,
    solve_puzzle_deep_dag_3a,
)
from src.solvers.ssa_dag import SSADag, compile_ssa_dag
from src.verifier import verify_program


class TestDeepDag3A(unittest.TestCase):
    def test_mine_hierarchical_ancestors_recovers_layer1_roots(self) -> None:
        # 2-tier synthetic DAG: L1 roots a=28481, b=52204 -> L2 backbones a*b, a^2+5, b^2-7 -> targets
        a = 28_481
        b = 52_204
        x1 = a * b
        x2 = a * a + 5
        x3 = b * b - 7
        tgts = tuple(
            sorted(
                {
                    x2 + 12,
                    x3 - 14,
                    x1 + 2,
                    7 * x1 + 3,
                    17 * x1 - 4,
                    31 * x2 + 1,
                    19 * x2 - 6,
                    23 * x3 + 5,
                    41 * x3 - 2,
                }
            )
        )
        p = Puzzle("hier_test", (6, 14), tgts, value_limit=100 * max(x1, x2, x3), registers=48)
        _, l1, l2 = mine_hierarchical_ancestors(p)
        # Should recover at least one exact L1 root and the L2 backbones
        self.assertTrue(a in l1 or b in l1, f"Expected {a} or {b} in l1={l1}, l2={l2}")
        prog, winner = solve_puzzle_deep_dag_3a(p, fast_mode=True)
        self.assertIsNotNone(prog)
        res = verify_program(p, prog)  # type: ignore[arg-type]
        self.assertTrue(res.valid, f"{winner} invalid: {res.error}")
        self.assertLess(res.steps, 70)

    def test_ssa_dag_pin_starts_allows_recompute_after_last_direct_start_use(self) -> None:
        # Force Belady spilling of an op-node derived directly from start0 AFTER start0's last direct use
        # With 10 registers (n_starts=2, 10 >= 2+6), pin_starts fallback must compile validly!
        p = Puzzle(
            "spill_start_recomp",
            (3, 5),
            (100, 101, 102, 103, 104, 105, 106, 107, 108, 109),
            value_limit=10_000,
            registers=10,
        )
        dag = SSADag(p)
        n3, n5 = 0, 1
        # Build node 'v8 = 3 + 5' directly from starts, then create 12 other live nodes before reading v8 again
        v8 = dag.add_op("+", n3, n5)
        v10 = dag.add_op("+", n5, n5)
        v20 = dag.add_op("+", v10, v10)
        v50 = dag.add_op("*", v10, n5)
        v100 = dag.add_op("+", v50, v50)  # target 100
        # Chain of nodes that don't read n3 directly, forcing pressure > 10 regs while keeping v8 alive until end
        v1 = dag.add_op("/", v10, v10)
        cur = v100
        live_chain = []
        for _ in range(9):
            cur = dag.add_op("+", cur, v1)  # targets 101..109
            live_chain.append(cur)
        # Also force v8 and v20 to be read at the very end via a dummy target? Put a target needing v8:
        p2 = Puzzle(
            "spill_start_recomp2",
            (3, 5),
            (100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 117),
            value_limit=10_000,
            registers=10,
        )
        dag2 = SSADag(p2)
        v8 = dag2.add_op("+", 0, 1)
        v10 = dag2.add_op("+", 1, 1)
        v50 = dag2.add_op("*", v10, 1)
        v100 = dag2.add_op("+", v50, v50)
        v1 = dag2.add_op("/", v10, v10)
        # Create 8 independent values all used at the end so v8 MUST spill
        vals = [v100]
        for _ in range(9):
            vals.append(dag2.add_op("+", vals[-1], v1))
        # Read v8 at the very end (109 + 8 = 117)
        dag2.add_op("+", vals[-1], v8)
        prog = compile_ssa_dag(dag2, reorder=False)
        self.assertIsNotNone(prog)
        res = verify_program(p2, prog)  # type: ignore[arg-type]
        self.assertTrue(res.valid, res.error)

    def test_tight_headroom_60bit_mixed_puzzle(self) -> None:
        rng = random.Random(30301)
        x = 987_654_321
        tgts = [3 * x + 1, 7 * x - 2, 11 * x + 5, 19 * x - 3, 37 * x + 7]
        for _ in range(8):
            tgts.append(rng.randint(10**16, 5 * 10**17))
        tgts_sorted = tuple(sorted(set(tgts)))
        # Exact 1.000 headroom!
        p = Puzzle("tight_mixed", (3, 7, 11), tgts_sorted, value_limit=tgts_sorted[-1], registers=48)
        prog, winner = solve_puzzle_deep_dag_3a(p, fast_mode=True)
        self.assertIsNotNone(prog)
        res = verify_program(p, prog)  # type: ignore[arg-type]
        self.assertTrue(res.valid, f"{winner} failed tight headroom: {res.error}")

    def test_fuzz_deep_dag_3a_valid_on_diverse_puzzles(self) -> None:
        rng = random.Random(20263)
        for trial in range(12):
            regs = rng.choice([16, 24, 48])
            vlim = rng.choice([10**5, 10**9, 10**13, 10**17])
            starts = tuple(sorted(rng.sample(range(2, min(35, vlim)), rng.randint(2, 5))))
            r1 = rng.randint(80, min(5000, max(100, int(vlim**0.25))))
            r2 = rng.randint(80, min(5000, max(100, int(vlim**0.25))))
            x = r1 * r2
            tgts = set()
            for val in (r1 * r1 + 3, r2 * r2 - 2, x + 1, 5 * x - 4, 13 * x + 2):
                if 1 <= val <= vlim:
                    tgts.add(val)
            for _ in range(6):
                tgts.add(rng.randint(1, vlim))
            p = Puzzle(f"fuzz_3a_{trial}", starts, tuple(sorted(tgts)), vlim, regs)
            prog = solve_deep_dag_3a(p, init_base_size=0, beam_width=45)
            if prog is not None:
                res = verify_program(p, prog)
                self.assertTrue(res.valid, f"{p.id} invalid: {res.error}")


if __name__ == "__main__":
    unittest.main()
