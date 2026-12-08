from __future__ import annotations

import random
import unittest

import numpy as np

from src.models import Puzzle
from src.solvers.beam_mitm_4a import (
    _bloom512_has,
    backward_beam_mitm_4a,
    build_mod_matrix,
    build_s01_bloom,
    emit_beam_plan_4a,
    get_eligible_4a,
    pick_v_and_core_interleaved,
    reorder_dag_low_pressure,
    search_unified_S_fast,
    solve_beam_mitm_4a,
    solve_puzzle_phase_4a,
    warmup_numba_4a,
)
from src.solvers.numba_gated_3b import _INT64_SAFE_LIMIT, build_unified_S
from src.solvers.ssa_dag import SSADag, compile_ssa_dag
from src.verifier import verify_program


class TestPhase4A(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        warmup_numba_4a()

    def test_mod_matrix_and_s01_bloom_exactness(self) -> None:
        V = np.array([1, 2, 3, 7, 19, 101, 2003, 99991], dtype=np.int64)
        V_pen = np.zeros(len(V), dtype=np.int32)
        lim = np.int64(4_000_000_000_000_000_000)
        core = np.arange(len(V), dtype=np.int32)
        _, _, _, _, _, _, s_val, _, s_cost, _, _, _, _ = build_unified_S(
            V, V_pen, core, lim, max_s=10_000
        )
        s1_val = s_val[s_cost == 1]

        # 1. Zero false negatives in 64 KiB S_0 U S_1 bloom filter
        bl01 = build_s01_bloom(V, s1_val)
        for v in V:
            self.assertTrue(_bloom512_has(v, bl01))
        for v in s1_val[:300]:
            self.assertTrue(_bloom512_has(v, bl01))

        # 2. Mod matrix residues match V[di] % V[div_vi[k]] and are sorted ascending
        div_vi, mod_vals, mod_di = build_mod_matrix(V, np.int64(100_000))
        self.assertEqual(len(div_vi), len(V) - 1)  # excludes 1
        for k in range(len(div_vi)):
            v = int(V[int(div_vi[k])])
            row = mod_vals[k]
            self.assertTrue(np.all(row[:-1] <= row[1:]))
            for j in range(len(V)):
                self.assertEqual(int(row[j]), int(V[int(mod_di[k, j])]) % v)

    def test_backward_beam_and_search_unified_s_fast_exact_and_safe(self) -> None:
        p = Puzzle("beam_exact", (2, 7, 19), (2003 * 101 + 19,), value_limit=4_000_000_000_000_000_000, registers=48)
        dag = SSADag(p)
        n1 = dag.add_op("/", 0, 0)
        n3 = dag.add_op("+", 0, n1)
        n21 = dag.add_op("*", n3, 1)
        n101 = dag.add_op("+", dag.add_op("*", n21, dag.add_op("+", n3, 0)), n1)  # 106 -> test arbitrary rich V
        _ = n101
        elig = get_eligible_4a(dag, reg_cap=45)
        V, V_nids, V_pen, core = pick_v_and_core_interleaved(elig, max_v=100, n_core=32)
        lim = np.int64(p.value_limit)
        _, ec, eop, ea, eb, ep, sv, se, sc, sp, bl, hk, hi = build_unified_S(
            V, V_pen, core, lim, max_s=10_000
        )
        m1 = sc == 1
        s1_val, s1_eid = sv[m1], se[m1]
        bl01 = build_s01_bloom(V, s1_val)
        dv, mv, md = build_mod_matrix(V, np.int64(10**11))

        # Exact target synthesized via backward beam emits the exact requested value!
        target = 2003 * 101 + 19
        res = backward_beam_mitm_4a(
            np.int64(target), V, V_pen, dv, mv, md, ec, ep, sv, se, sc, sp,
            s1_val, s1_eid, bl, hk, hi, lim, 10, 48, True, True, True,
        )
        self.assertNotEqual(int(res[2]), -1)
        _, _, leaf_eid, term_op, term_arg, end_nid, r_par, r_kind, r_a, r_b, r_c, _, _ = res
        out_nid = emit_beam_plan_4a(
            dag, int(leaf_eid), int(term_op), int(term_arg), int(end_nid),
            r_par, r_kind, r_a, r_b, r_c, V_nids, ec, eop, ea, eb,
        )
        self.assertEqual(dag.nodes[out_nid].val, target)

        # Near-limit int64 overflow safety check
        near_lim = np.int64(3_999_999_999_999_999_999)
        ru = search_unified_S_fast(near_lim, ec, ep, sv, se, sc, sp, bl, bl01, hk, hi, lim, 7, 1)
        self.assertGreaterEqual(int(ru[0]), 0)
        rb = backward_beam_mitm_4a(
            near_lim, V, V_pen, dv, mv, md, ec, ep, sv, se, sc, sp,
            s1_val, s1_eid, bl, hk, hi, lim, 6, 16, True, True, True,
        )
        self.assertGreaterEqual(int(rb[0]), 0)

    def test_reorder_dag_low_pressure_preserves_validity(self) -> None:
        p = Puzzle("reord", (3, 5), (29, 104, 317), value_limit=10_000, registers=16)
        dag = SSADag(p)
        n3, n5 = 0, 1
        n1 = dag.add_op("/", n3, n3)
        n15 = dag.add_op("*", n3, n5)
        n30 = dag.add_op("+", n15, n15)
        n29 = dag.add_op("-", n30, n1)
        n105 = dag.add_op("*", n15, dag.add_op("+", n5, dag.add_op("+", n1, n1)))
        n104 = dag.add_op("-", n105, n1)
        dag.add_op("+", dag.add_op("*", n104, n3), n5)  # 317
        reord = reorder_dag_low_pressure(dag)
        for t in p.remaining_targets:
            self.assertIn(t, reord.val_to_node)
        prog = compile_ssa_dag(reord, reorder=False)
        self.assertIsNotNone(prog)
        ver = verify_program(p, prog)  # type: ignore[arg-type]
        self.assertTrue(ver.valid, ver.error)

    def test_guard_rails_and_already_satisfied(self) -> None:
        p_done = Puzzle("done4a", (4, 9), (4, 9), value_limit=100, registers=48)
        prog, name = solve_puzzle_phase_4a(p_done)
        self.assertEqual(prog, [])
        self.assertTrue(name)

        p_huge = Puzzle("huge4a", (2, 3), (10**19,), value_limit=_INT64_SAFE_LIMIT + 10, registers=48)
        prog2, _ = solve_puzzle_phase_4a(p_huge)
        self.assertIsNone(prog2)

        p_tiny_reg = Puzzle("tinyreg4a", (2, 3), (1000,), value_limit=10_000, registers=8)
        prog3, _ = solve_puzzle_phase_4a(p_tiny_reg)
        self.assertIsNone(prog3)

    def test_end_to_end_tight_headroom_independent_4a(self) -> None:
        rng = random.Random(40401)
        tgts_40 = tuple(sorted(rng.sample(range(10**11, 9 * 10**11), 12)))
        p40 = Puzzle("ind40_tight", (131, 257), tgts_40, value_limit=tgts_40[-1], registers=48)
        prog, strat = solve_puzzle_phase_4a(p40, fast_mode=True)
        self.assertIsNotNone(prog)
        ver = verify_program(p40, prog)  # type: ignore[arg-type]
        self.assertTrue(ver.valid, f"{strat} invalid: {ver.error}")

        # Exercise 2-target pair LNS path explicitly on a smaller independent puzzle
        tgts_32 = tuple(sorted(rng.sample(range(10**9, 4 * 10**9), 8)))
        p32 = Puzzle("ind32_lns", (173, 311), tgts_32, value_limit=tgts_32[-1], registers=48)
        prog2 = solve_beam_mitm_4a(
            p32, init_base_size=10, reg_cap=44, max_v=180, n_core=40,
            max_s=120_000, beam_w=48, do_ripup=True, do_pair_lns=True, seed=7,
        )
        self.assertIsNotNone(prog2)
        ver2 = verify_program(p32, prog2)  # type: ignore[arg-type]
        self.assertTrue(ver2.valid, ver2.error)


if __name__ == "__main__":
    unittest.main()
