from __future__ import annotations

import random
import unittest

from src.models import Puzzle
from src.solvers.beam_mitm_4a import warmup_numba_4a
from src.solvers.hybrid_dag_4bc import (
    mine_hierarchical_ancestors_4bc,
    solve_hybrid_4bc,
    solve_puzzle_phase_4bc,
)
from src.solvers.numba_gated_3b import _INT64_SAFE_LIMIT
from src.verifier import verify_program


class TestPhase4BC(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        warmup_numba_4a()

    def test_triangle_root_and_relaxed_near_square_recovery(self) -> None:
        # Synthetic noisy L2 puzzle modeled after scored_0007:
        # Near-square offset d=4343 (> 3A's 2000 cap!) + noisy L2 products with offsets +-40..90 (> k_rad=16!)
        r1, r2, r3 = 44_293, 67_104, 81_067
        x12 = r1 * r2 - 42
        x13 = r1 * r3 + 67
        x23 = r2 * r3 - 85
        tgts = tuple(
            sorted(
                {
                    r1 * r1 - 4343,
                    x12 + 3,
                    7 * x12 - 5,
                    19 * x12 + 2,
                    x13 - 4,
                    11 * x13 + 9,
                    23 * x13 - 1,
                    x23 + 6,
                    13 * x23 - 7,
                    29 * x23 + 4,
                }
            )
        )
        p = Puzzle("tri_sq_4bc", (5, 11), tgts, value_limit=100 * max(tgts), registers=48)
        _, l1, _ = mine_hierarchical_ancestors_4bc(p)
        recovered = sum(1 for r in (r1, r2, r3) if r in l1)
        self.assertGreaterEqual(recovered, 2, f"Expected >=2 triangle/sq roots in l1={l1}")

        prog, strat = solve_puzzle_phase_4bc(p, fast_mode=True)
        self.assertIsNotNone(prog)
        ver = verify_program(p, prog)  # type: ignore[arg-type]
        self.assertTrue(ver.valid, f"{strat} invalid: {ver.error}")

    def test_inner_offset_mult_pattern_and_cluster_lns(self) -> None:
        # Synthetic puzzle containing q*(u +- d_in) +- d_out targets + shared early cones
        u = 987_654_321
        tgts = tuple(
            sorted(
                {
                    u + 5,
                    3 * u - 7,
                    62 * (u + 14) + 7,
                    127 * (u - 19) - 11,
                    509 * (u + 31) + 13,
                    1019 * (u - 7) - 5,
                }
            )
        )
        p = Puzzle("inner_off_4bc", (2, 7, 16), tgts, value_limit=10 * max(tgts), registers=48)
        prog = solve_hybrid_4bc(
            p,
            init_base_size=0,
            reg_cap=45,
            max_v_vp=180,
            max_v_bm=180,
            n_core=40,
            max_s=120_000,
            beam_w=48,
            use_mining=True,
            do_cluster_lns=True,
        )
        self.assertIsNotNone(prog)
        ver = verify_program(p, prog)  # type: ignore[arg-type]
        self.assertTrue(ver.valid, ver.error)
        self.assertLess(ver.steps, 45)

    def test_guard_rails_and_already_satisfied(self) -> None:
        p_done = Puzzle("done4bc", (3, 8), (3, 8), value_limit=100, registers=48)
        prog, name = solve_puzzle_phase_4bc(p_done)
        self.assertEqual(prog, [])
        self.assertTrue(name)

        p_huge = Puzzle("huge4bc", (2, 3), (10**19,), value_limit=_INT64_SAFE_LIMIT + 5, registers=48)
        prog2, _ = solve_puzzle_phase_4bc(p_huge)
        self.assertIsNone(prog2)

        p_tiny_reg = Puzzle("tinyreg4bc", (2, 3), (5000,), value_limit=100_000, registers=8)
        prog3, _ = solve_puzzle_phase_4bc(p_tiny_reg)
        self.assertIsNone(prog3)

    def test_end_to_end_tight_headroom_mixed_and_mult_4bc(self) -> None:
        rng = random.Random(42429)
        base = 4_321_987
        mix_tgts = [3 * base + 5, 11 * base - 2, 29 * base + 1, 47 * base - 6, 83 * base + 3]
        for _ in range(7):
            mix_tgts.append(rng.randint(10**13, 3 * 10**13))
        mix_sorted = tuple(sorted(set(mix_tgts)))
        p_mix = Puzzle("mix_tight_4bc", (3, 7, 13), mix_sorted, value_limit=mix_sorted[-1], registers=48)
        prog_m, strat_m = solve_puzzle_phase_4bc(p_mix, fast_mode=True)
        self.assertIsNotNone(prog_m)
        vm = verify_program(p_mix, prog_m)  # type: ignore[arg-type]
        self.assertTrue(vm.valid, f"{strat_m} invalid: {vm.error}")

        mul_tgts = tuple(
            sorted(
                {
                    2 * 5 * 11 * 17,
                    (2 * 5 * 11 * 17) ** 2 - 9,
                    13 * (2 * 5 * 11 * 17) ** 2 + 5,
                    29 * (2 * 5 * 11 * 17) + 3,
                }
            )
        )
        p_mul = Puzzle("mul_tight_4bc", (2, 5, 11), mul_tgts, value_limit=mul_tgts[-1], registers=48)
        prog_u, strat_u = solve_puzzle_phase_4bc(p_mul, fast_mode=True)
        self.assertIsNotNone(prog_u)
        vu = verify_program(p_mul, prog_u)  # type: ignore[arg-type]
        self.assertTrue(vu.valid, f"{strat_u} invalid: {vu.error}")


if __name__ == "__main__":
    unittest.main()
