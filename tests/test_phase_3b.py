from __future__ import annotations

import random
import unittest

import numpy as np

from src.models import Puzzle
from src.solvers.deep_dag_3b import (
    mine_hierarchical_ancestors_3b,
    solve_deep_dag_3b,
    solve_puzzle_phase_3b,
)
from src.solvers.numba_gated_3b import (
    _INT64_SAFE_LIMIT,
    _ht_get,
    _ht_get_bloom,
    build_unified_S,
    build_vp_tables,
    get_eligible_with_penalty,
    ripup_internal_nodes,
    search_unified_S,
    search_vp_numba,
    solve_puzzle_numba_gated_3b,
    warmup_numba_3b,
)
from src.solvers.ssa_dag import SSADag, compile_ssa_dag
from src.verifier import verify_program


class TestPhase3B(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        warmup_numba_3b()

    def test_numba_unified_s_bloom_alignment_and_overflow_safety(self) -> None:
        limit = np.int64(4_000_000_000_000_000_000)
        V = np.array([1, 2, 3, 7, 19, 100_003, 1_000_000_007, 2_000_000_000_000_000_000], dtype=np.int64)
        V_pen = np.arange(len(V), dtype=np.int32)
        core = np.arange(len(V), dtype=np.int32)
        e_val, e_cost, _, _, _, e_pen, s_val, s_eid, s_cost, s_pen, bloom, ht_k, ht_eid = (
            build_unified_S(V, V_pen, core, limit, max_s=20_000)
        )

        # 1. Alignment & sorted order
        self.assertGreater(len(s_val), 20)
        self.assertTrue(np.all(s_val[:-1] < s_val[1:]))
        self.assertTrue(np.all(s_val <= limit))
        self.assertTrue(np.all(s_val >= 1))
        self.assertTrue(np.array_equal(s_cost, e_cost[s_eid]))
        self.assertTrue(np.array_equal(s_pen, e_pen[s_eid]))

        # 2. Zero false negatives in L2 Bloom filter
        ht_mask = np.int64(len(ht_k) - 1)
        for idx in range(min(500, len(e_val))):
            v = e_val[idx]
            got_ht = _ht_get(v, ht_k, ht_eid, ht_mask)
            got_bl = _ht_get_bloom(v, bloom, ht_k, ht_eid, ht_mask)
            self.assertEqual(got_bl, got_ht)
            self.assertEqual(e_val[got_bl], v)

        # 3. Exact 3-term match: (1_000_000_007 * 100_003) + 19 = 100_003_000_700_040
        target = np.int64(1_000_000_007 * 100_003 + 19)
        r = search_unified_S(
            target, e_cost, e_pen, s_val, s_eid, s_cost, s_pen, bloom, ht_k, ht_eid, limit, 6, 1, 8
        )
        bc, _, be1 = int(r[0]), int(r[1]), int(r[2])
        self.assertNotEqual(be1, -1)
        self.assertLessEqual(bc, 2)

        # 4. Near-limit query must not overflow int64
        near_lim = np.int64(3_999_999_999_999_999_999)
        r2 = search_unified_S(
            near_lim, e_cost, e_pen, s_val, s_eid, s_cost, s_pen, bloom, ht_k, ht_eid, limit, 7, 1, 8
        )
        # Either exact found or cleanly unfound without crashing
        self.assertGreaterEqual(int(r2[0]), 0)

    def test_numba_vp_tables_and_search_exactness(self) -> None:
        limit = np.int64(4_000_000_000_000_000_000)
        V = np.array([1, 2, 5, 11, 97, 10_007, 1_000_000_009], dtype=np.int64)
        V_pen = np.zeros(len(V), dtype=np.int32)
        vk, vi, pv, _, _, _, pp, pk, pi = build_vp_tables(V, V_pen, limit)
        self.assertTrue(np.all(pv[:-1] < pv[1:]))
        # Exact 3-op target: (10_007 * 97) + (11 * 5) = 970_679 + 55 = 970_734
        target = np.int64(10_007 * 97 + 11 * 5)
        res = search_vp_numba(target, V, V_pen, vk, vi, pv, pp, pk, pi, limit, 6, 2, 16)
        bc, _, btk = int(res[0]), int(res[1]), int(res[2])
        self.assertNotEqual(btk, -1)
        self.assertLessEqual(bc, 3)

    def test_pressure_gate_and_internal_ripup_monotonic(self) -> None:
        p = Puzzle("gate_ripup", (2, 3), (66, 67), value_limit=10_000, registers=16)
        dag = SSADag(p)
        # Build shared internal node 64 inefficiently in 5 ops, used by BOTH targets 66 and 67
        n2, n3 = 0, 1
        n4 = dag.add_op("+", n2, n2)
        n8 = dag.add_op("+", n4, n4)
        n16 = dag.add_op("+", n8, n8)
        n32 = dag.add_op("+", n16, n16)
        n64 = dag.add_op("+", n32, n32)
        dag.add_op("+", n64, n2)  # target 66
        dag.add_op("+", n64, n3)  # target 67

        elig = get_eligible_with_penalty(dag, reg_cap=12)
        self.assertGreaterEqual(len(elig), 2)

        before_ops = dag.op_count()

        # Resynthesize shared internal node 64 in 3 ops (2*2=4, 4*4=16, 16*4=64) instead of 5 ops!
        def _resynth(d_safe: SSADag, val: int, budget: int) -> int | None:
            if val == 64 and budget >= 3 and 2 in d_safe.val_to_node:
                a = d_safe.add_op("*", d_safe.val_to_node[2], d_safe.val_to_node[2])
                b = d_safe.add_op("*", a, a)
                return d_safe.add_op("*", b, a)
            return None

        dag_after = ripup_internal_nodes(dag, {66, 67}, _resynth, max_passes=2, min_cone=4)
        self.assertLess(dag_after.op_count(), before_ops)
        prog = compile_ssa_dag(dag_after, reorder=True)
        self.assertIsNotNone(prog)
        ver = verify_program(p, prog)  # type: ignore[arg-type]
        self.assertTrue(ver.valid, ver.error)

    def test_exact_recompute_cost_belady_spilling_tight_regs(self) -> None:
        # Stress Belady spilling with 12 registers and a mix of cheap (1-op) vs deep (6-op) nodes
        tgts = tuple(range(100, 114))
        p = Puzzle("belady_cost", (3, 7), tgts, value_limit=100_000, registers=12)
        dag = SSADag(p)
        n3, n7 = 0, 1
        n1 = dag.add_op("/", n3, n3)
        n10 = dag.add_op("+", n3, n7)
        n100 = dag.add_op("*", n10, n10)
        # Keep 11 distinct live nodes simultaneously while forcing spills
        extras = [dag.add_op("+", n100, n1)]
        for _ in range(12):
            extras.append(dag.add_op("+", extras[-1], n1))
        # Read n10 (cheap 1-op) and a deeper node at the end
        dag.add_op("+", extras[-1], n10)
        prog = compile_ssa_dag(dag, reorder=False)
        self.assertIsNotNone(prog)
        ver = verify_program(p, prog)  # type: ignore[arg-type]
        self.assertTrue(ver.valid, ver.error)

    def test_guard_rails_and_already_satisfied(self) -> None:
        p_done = Puzzle("done", (5, 10), (5, 10), value_limit=100, registers=48)
        prog, name = solve_puzzle_phase_3b(p_done)
        self.assertEqual(prog, [])
        self.assertTrue(name)

        p_huge = Puzzle("huge", (2, 3), (10**19,), value_limit=_INT64_SAFE_LIMIT + 100, registers=48)
        prog2, _ = solve_puzzle_phase_3b(p_huge)
        self.assertIsNone(prog2)

        p_small_regs = Puzzle("small_regs", (2, 3), (1000,), value_limit=10_000, registers=8)
        prog3, _ = solve_puzzle_numba_gated_3b(p_small_regs)
        self.assertIsNone(prog3)

    def test_mine_hierarchical_3b_preserves_exact_square_and_strips_parasitic(self) -> None:
        # Exact square root r_sq = 52_204 (even!), non-square root r_nsq = 16_345 appearing via 5*r_nsq
        r_sq = 52_204
        r_nsq = 16_345
        b1 = r_sq * r_sq
        b2 = r_sq * r_nsq
        tgts = tuple(
            sorted(
                {
                    b1 + 3,
                    b1 - 7,
                    7 * b1 + 2,
                    19 * b1 - 5,
                    b2 + 4,
                    5 * b2 + 1,
                    15 * b2 - 2,
                    25 * b2 + 6,
                    35 * b2 - 3,
                }
            )
        )
        p = Puzzle("mine3b", (6, 14), tgts, value_limit=100 * max(tgts), registers=48)
        _, l1, l2 = mine_hierarchical_ancestors_3b(p)
        self.assertIn(r_sq, l1 + l2, f"Exact square root {r_sq} was lost from l1={l1}, l2={l2}")
        prog, strat = solve_puzzle_phase_3b(p, fast_mode=True)
        self.assertIsNotNone(prog)
        ver = verify_program(p, prog)  # type: ignore[arg-type]
        self.assertTrue(ver.valid, f"{strat} failed: {ver.error}")

    def test_end_to_end_tight_headroom_all_families(self) -> None:
        rng = random.Random(202631)

        # 1. Independent 36-bit tight headroom
        ind_tgts = tuple(sorted(rng.sample(range(10**10, 9 * 10**10), 10)))
        p_ind = Puzzle("ind_tight", (137, 251), ind_tgts, value_limit=ind_tgts[-1], registers=48)
        prog_ind, s_ind = solve_puzzle_phase_3b(p_ind, fast_mode=True)
        self.assertIsNotNone(prog_ind)
        v_ind = verify_program(p_ind, prog_ind)  # type: ignore[arg-type]
        self.assertTrue(v_ind.valid, f"{s_ind} invalid: {v_ind.error}")

        # 2. Mixed 45-bit tight headroom
        base = 7_654_321
        mix_tgts = [3 * base + 5, 11 * base - 2, 29 * base + 1, 47 * base - 6, 83 * base + 3]
        for _ in range(7):
            mix_tgts.append(rng.randint(10**13, 3 * 10**13))
        mix_sorted = tuple(sorted(set(mix_tgts)))
        p_mix = Puzzle("mix_tight", (3, 7, 13), mix_sorted, value_limit=mix_sorted[-1], registers=48)
        prog_mix, s_mix = solve_puzzle_phase_3b(p_mix, fast_mode=True)
        self.assertIsNotNone(prog_mix)
        v_mix = verify_program(p_mix, prog_mix)  # type: ignore[arg-type]
        self.assertTrue(v_mix.valid, f"{s_mix} invalid: {v_mix.error}")

        # 3. Multiplicative tight headroom
        mul_tgts = tuple(sorted({3 * 7 * 13, 3 * 7 * 13 * 17 + 2, (3 * 7 * 13) ** 2 - 5, 19 * (3 * 7 * 13) ** 2 + 11}))
        p_mul = Puzzle("mul_tight", (3, 7, 13), mul_tgts, value_limit=mul_tgts[-1], registers=48)
        prog_mul = solve_deep_dag_3b(p_mul, init_base_size=0, reg_cap=44, max_v_pool=160)
        self.assertIsNotNone(prog_mul)
        v_mul = verify_program(p_mul, prog_mul)  # type: ignore[arg-type]
        self.assertTrue(v_mul.valid, v_mul.error)


if __name__ == "__main__":
    unittest.main()
