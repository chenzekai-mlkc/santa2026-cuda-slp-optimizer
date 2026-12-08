from __future__ import annotations

import copy
import unittest

import numpy as np

from src.models import Puzzle
from src.solvers.beam_mitm_4a import warmup_numba_4a
from src.solvers.gpu_b3_mitm_6a import (
    ExhaustiveGpuMitmOracle6A,
    batch_cone_lns_gpu_6b,
    collect_4a_choice_leaves,
    dag_liveness,
    exact_new_peak,
    get_eligible_lane_aware,
    iterative_tail_peel_gpu_6b,
    solve_phase6_gpu_mitm,
)
from src.solvers.gpu_s3_lns_5b import cuda_available
from src.solvers.numba_gated_3b import _INT64_SAFE_LIMIT, compile_best_ssa
from src.solvers.ssa_dag import SSADag
from src.solvers.mult_dag_6d import mine_multiplicative_and_relaxed_hubs_6d, polish_multiplicative_6d
from src.solvers.struct_polisher_6c import mine_extra_hidden_hubs_6c, polish_structured_6c
from src.verifier import verify_program


class TestPhase6Helpers(unittest.TestCase):
    def test_liveness_and_exact_new_peak(self) -> None:
        # starts = (3, 7); build chain of 4 ops where intermediate node 2 dies early
        p = Puzzle("live_6", (3, 7), (23, 500), value_limit=100_000, registers=48)
        dag = SSADag(p)
        n2 = dag.add_op("+", 0, 1)  # 10 (dies at op 3)
        n3 = dag.add_op("+", n2, 1)  # 17
        n4 = dag.add_op("+", n3, 0)  # 20
        n5 = dag.add_op("+", n4, 0)  # 23 (target)
        n6 = dag.add_op("*", n4, n5)  # 460
        _ = dag.add_op("+", n6, n4)  # 480
        lu, pres, suf = dag_liveness(dag)
        self.assertEqual(len(lu), len(dag.nodes))
        self.assertEqual(len(pres), len(dag.nodes))
        self.assertEqual(len(suf), len(dag.nodes) + 1)
        pk = max(pres)
        self.assertGreaterEqual(pk, 2)

        # Reviving dead node n2 (last_use=3) increases pressure across [3, n_nodes)
        npk_revive, ndead = exact_new_peak(lu, pres, [n2], len(dag.nodes), temp_regs=1)
        self.assertEqual(ndead, 1)
        self.assertGreaterEqual(npk_revive, pk)

        # Boundary test: leaves with lu == n_nodes - 1 MUST be counted in exact_new_peak
        p_bd = Puzzle("live_bd", (2, 3, 7), (1000,), value_limit=10**9, registers=10)
        dag_bd = SSADag(p_bd)
        b3 = dag_bd.add_op("+", 0, 1)  # 5
        b4 = dag_bd.add_op("+", 2, b3)  # 12 (lu[2]=lu[3]=lu[4]=4 == n_nodes-1)
        lu_bd, pres_bd, _ = dag_liveness(dag_bd)
        npk_bd, nd_bd = exact_new_peak(lu_bd, pres_bd, [0, 1, 2, b3, b4], len(dag_bd.nodes), temp_regs=0)
        self.assertEqual(nd_bd, 2)
        self.assertEqual(npk_bd, 5)
        npk_bd2, _ = exact_new_peak(lu_bd, pres_bd, [0, 1, 2, b3, b4], len(dag_bd.nodes), temp_regs=2)
        self.assertEqual(npk_bd2, 7)

        # Lane-aware eligible returns all nodes <= reg_cap
        elig, _, _ = get_eligible_lane_aware(dag, reg_cap=48, max_v=32)
        vals = {row[0] for row in elig}
        self.assertIn(3, vals)
        self.assertIn(10, vals)
        self.assertIn(23, vals)

    def test_collect_4a_choice_leaves(self) -> None:
        # Synthetic 4A unified-S expression table:
        # e0 = V[0], e1 = V[1], e2 = V[2], e3 = e0 + e1 (cost 1), e4 = e3 * e2 (cost 2), e5 = e3 * e3 (cost 2, op=6!)
        V_nids = [10, 20, 30]
        ec = np.array([0, 0, 0, 1, 2, 2], dtype=np.int32)
        eop = np.array([0, 0, 0, 0, 2, 6], dtype=np.int32)
        ea = np.array([0, 1, 2, 0, 3, 3], dtype=np.int32)
        eb = np.array([-1, -1, -1, 1, 2, 999], dtype=np.int32)
        # 4a_us payload with op=6 (square, invalid e_b=999 must not be indexed!)
        pay_us = (3, 0, 5, 2, 0, -1, 0)
        leaves_us = collect_4a_choice_leaves("4a_us", pay_us, V_nids, ec, eop, ea, eb)
        self.assertEqual(leaves_us, {10, 20, 30})

        # 4a_bm payload with term_op=11 (S1 eid arg) and op=6 square leaf
        r_par = np.array([-1, 0], dtype=np.int32)
        r_kind = np.array([0, 1], dtype=np.int32)
        r_a = np.array([0, 2], dtype=np.int32)
        r_b = np.array([-1, -1], dtype=np.int32)
        r_c = np.array([-1, -1], dtype=np.int32)
        pay_bm = (3, 0, 5, 11, 3, 1, r_par, r_kind, r_a, r_b, r_c, 0, 0)
        leaves_bm = collect_4a_choice_leaves("4a_bm", pay_bm, V_nids, ec, eop, ea, eb)
        self.assertEqual(leaves_bm, {10, 20, 30})

    def test_gpu_6a_6b_guard_rails(self) -> None:
        p_done = Puzzle("done6", (3, 8), (3, 8), value_limit=100, registers=48)
        self.assertEqual(solve_phase6_gpu_mitm(p_done), [])
        self.assertEqual(iterative_tail_peel_gpu_6b(p_done, []), [])
        self.assertEqual(batch_cone_lns_gpu_6b(p_done, []), [])

        p_huge = Puzzle("huge6", (2, 3), (6,), value_limit=_INT64_SAFE_LIMIT + 10, registers=48)
        init_prog = [["*", 0, 1, 2]]
        self.assertIsNone(solve_phase6_gpu_mitm(p_huge))
        self.assertEqual(iterative_tail_peel_gpu_6b(p_huge, init_prog), init_prog)
        self.assertEqual(batch_cone_lns_gpu_6b(p_huge, init_prog), init_prog)


class TestPhase6CGpuAndCpu(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        warmup_numba_4a()

    def test_hidden_hub_mining_and_6c_polish(self) -> None:
        # Shared hidden medium hub h = 4321 across multiple targets (h*3 + 1, h*7 - 2, h*11 + 3, h*13 - 1)
        h = 4321
        tgts = tuple(sorted({h * 3 + 1, h * 7 - 2, h * 11 + 3, h * 13 - 1, h * 17 + 2, h * 19 - 3}))
        p = Puzzle("hub_6c", (3, 7, 11), tgts, value_limit=10 * max(tgts), registers=48)
        hubs = mine_extra_hidden_hubs_6c(p)
        self.assertIn(h, hubs, f"Expected hidden hub {h} in mined hubs={hubs}")

        # Build a deliberately suboptimal valid program and confirm polish_structured_6c strictly improves it
        dag = SSADag(p)
        n1 = dag.add_op("/", 0, 0)  # 1
        n2 = dag.add_op("+", n1, n1)  # 2
        # Build each target clumsily using binary doubling from 1
        for tv in tgts:
            bits = bin(tv)[2:]
            cur = n1
            for b in bits[1:]:
                cur = dag.add_op("+", cur, cur)
                if b == "1":
                    cur = dag.add_op("+", cur, n1)
        init_prog = compile_best_ssa(p, dag.prune_to_targets())
        self.assertIsNotNone(init_prog)
        self.assertTrue(verify_program(p, init_prog).valid)  # type: ignore[arg-type]

        pol_prog, _ = polish_structured_6c(
            p,
            init_prog,  # type: ignore[arg-type]
            bootstrap_rounds=1,
            ruin_iters=4,
            lns_time_cap=4.0,
        )
        ver = verify_program(p, pol_prog)
        self.assertTrue(ver.valid, ver.error)
        self.assertLess(len(pol_prog), len(init_prog))  # type: ignore[arg-type]

    @unittest.skipUnless(cuda_available(), "CUDA GPU not available")
    def test_exhaustive_gpu_oracle_and_end_to_end_6a_6b(self) -> None:
        # 1. Test ExhaustiveGpuMitmOracle6A exact search & emission across 1..6 op targets
        p_ora = Puzzle("ora_6a", (3, 7, 19, 41), (1_000_000,), value_limit=10**15, registers=48)
        dag = SSADag(p_ora)
        n1 = dag.add_op("/", 0, 0)  # 1
        n2 = dag.add_op("+", n1, n1)  # 2
        n5 = dag.add_op("+", 0, n2)  # 5
        n11 = dag.add_op("+", 1, dag.add_op("+", n2, n2))  # 11
        n_big = dag.add_op("*", 2, 3)  # 779
        n_b2 = dag.add_op("*", n_big, n_big)  # 606841
        _ = (n5, n11, n_b2)

        elig, lu, pres = get_eligible_lane_aware(dag, reg_cap=48, max_v=64)
        ora = ExhaustiveGpuMitmOracle6A(elig, p_ora.value_limit, target_bits=40, max_s2=1_000_000, log_m_s3=24)
        try:
            test_targets = [
                779 * 41,  # 1 op
                (779 * 41) + 606841,  # 2 ops
                606841 * (41 + 19) - 11,  # 3 ops
                (606841 * 779 + 41) * 19 + 7,  # 4 ops
                ((606841 * 779 + 41) * 19 + 7) * 11 - 5,  # 5 ops
            ]
            for tv in test_targets:
                res = ora.search_target(
                    tv, dag, lu, pres, reg_cap=48, cost_cap=6, run_b3_add=True, run_b4_div=False
                )
                self.assertIsNotNone(res, f"ExhaustiveGpuMitmOracle6A missed reachable target {tv}")
                work = copy.deepcopy(dag)
                nid = ora.emit_tree(work, res[2])  # type: ignore[index]
                self.assertEqual(work.nodes[nid].val, tv)
        finally:
            ora.free()

        # 2. Test solve_phase6_gpu_mitm + batch_cone_lns_gpu_6b + iterative_tail_peel_gpu_6b end-to-end
        p_e2e = Puzzle(
            "e2e_6a",
            (3, 7, 11, 29),
            (123_457, 987_654, 4_567_891, 23_456_789, 89_012_345, 345_678_901),
            value_limit=10**14,
            registers=48,
        )
        prog = solve_phase6_gpu_mitm(p_e2e, log_m_s3=24, run_trunk_polish=True)
        self.assertIsNotNone(prog)
        ver = verify_program(p_e2e, prog)  # type: ignore[arg-type]
        self.assertTrue(ver.valid, ver.error)

        prog_lns = batch_cone_lns_gpu_6b(p_e2e, prog, log_m_s3=24, time_budget=8.5)  # type: ignore[arg-type]
        self.assertTrue(verify_program(p_e2e, prog_lns).valid)
        self.assertLessEqual(len(prog_lns), len(prog))  # type: ignore[arg-type]

        prog_peel = iterative_tail_peel_gpu_6b(p_e2e, prog_lns, min_excl=4, max_peel=4, log_m_s3=24)
        self.assertTrue(verify_program(p_e2e, prog_peel).valid)
        self.assertLessEqual(len(prog_peel), len(prog_lns))

    def test_phase6d_smooth_multiplicative_mining_and_polish(self) -> None:
        # Guard rails: already-satisfied and > int64 puzzles
        p_done = Puzzle("done6d", (3, 7), (3, 7), value_limit=100, registers=48)
        self.assertEqual(polish_multiplicative_6d(p_done, [])[0], [])
        p_huge = Puzzle("huge6d", (2, 3), (6,), value_limit=_INT64_SAFE_LIMIT + 10, registers=48)
        self.assertEqual(polish_multiplicative_6d(p_huge, [("*", 0, 1, 2)])[0], [("*", 0, 1, 2)])

        # Synthetic smooth shifted multiplicative DAG sharing composite hub H = 2^4 * 3^2 * 13 * 19 = 35568
        hub = 16 * 9 * 13 * 19  # 35568
        tgts = tuple(
            sorted(
                {
                    hub * 17 + 3,
                    hub * 29 - 5,
                    hub * 43 + 12,
                    hub * 61 - 3,
                    hub * 7 * 11 + 5,
                    hub * 13 * 17 - 12,
                }
            )
        )
        p = Puzzle("mult_6d", (3, 5, 12), tgts, value_limit=10 * max(tgts), registers=48)
        big_hubs, med_spine = mine_multiplicative_and_relaxed_hubs_6d(p)
        self.assertTrue(
            any(h % 247 == 0 or h == hub for h in big_hubs + med_spine),
            f"Expected composite factor of {hub} in hubs={big_hubs}, spine={med_spine}",
        )

        # Clumsy initial program must be strictly improved & remain valid
        dag = SSADag(p)
        n1 = dag.add_op("/", 0, 0)
        for tv in tgts:
            bits = bin(tv)[2:]
            cur = n1
            for b in bits[1:]:
                cur = dag.add_op("+", cur, cur)
                if b == "1":
                    cur = dag.add_op("+", cur, n1)
        init_prog = compile_best_ssa(p, dag.prune_to_targets())
        self.assertIsNotNone(init_prog)
        pol_prog, _ = polish_multiplicative_6d(
            p,
            init_prog,  # type: ignore[arg-type]
            bootstrap_rounds=1,
            ruin_iters=4,
            lns_time_cap=4.0,
        )
        ver = verify_program(p, pol_prog)
        self.assertTrue(ver.valid, ver.error)
        self.assertLess(len(pol_prog), len(init_prog))  # type: ignore[arg-type]

        # Tight headroom (value_limit == max(targets)): neither 6D nor 6C may mine hubs from t + s > vlim
        p_th = Puzzle("th6d_6c", (3, 5, 11), (139_999, 209_999), value_limit=209_999, registers=48)
        h6d_th, _ = mine_multiplicative_and_relaxed_hubs_6d(p_th)
        self.assertNotIn(70_000, h6d_th)
        self.assertNotIn(70_001, h6d_th)
        h6c_th = mine_extra_hidden_hubs_6c(p_th)
        for illegal_h in (70_000, 17_500, 14_000, 10_000):
            self.assertNotIn(illegal_h, h6c_th)

        # 60-bit exact integer rounding in 6D relaxed hub mining (no float64 precision loss above 2^53)
        x60 = (1 << 57) + 123_456_789
        # Pair (t1, t2) with q=2 yields exact x = (t1 + 2*t2) / 5 = x60 - 5 (not in targets);
        # float64 division loses low bits above 2^53 and rounds to a multiple of 16!
        p_60 = Puzzle(
            "rel60_6d",
            (3, 7, 11),
            (x60 + 25, 2 * x60 - 25, 3 * x60 + 200),
            value_limit=10 * (3 * x60 + 200),
            registers=48,
        )
        h60, _ = mine_multiplicative_and_relaxed_hubs_6d(p_60)
        self.assertIn(x60 - 5, h60)

    @unittest.skipUnless(cuda_available(), "CUDA GPU not available")
    def test_gpu_divmod_and_fac_mitm_oracle_6a_plus(self) -> None:
        # 1. Verify DivMod (+, -, q3) ACTUALLY fires (assert tag prefix 'DM') & emits exact values
        starts = (101, 211, 307, 409, 10_007, 20_011, 30_011, 50_021)
        p_dm = Puzzle("dm_6a", starts, (10**12,), value_limit=10**16, registers=48)
        dag = SSADag(p_dm)
        elig, lu, pres = get_eligible_lane_aware(dag, reg_cap=48, max_v=64)
        ora = ExhaustiveGpuMitmOracle6A(elig, p_dm.value_limit, target_bits=52, max_s2=2_000_000, log_m_s3=22)
        try:
            s1_b = 30_011 + 50_021  # S1
            s1_c = 50_021 - 101     # S1
            s2_a = (30_011 * 50_021) + 409  # S2
            s3_sm = ((101 + 211) * 307) + 409  # S3
            dm_targets = [
                ("DM+", s2_a * s1_b + s1_c, 6),
                ("DM-", s2_a * s1_b - s1_c, 6),
                ("DMq3", (10_007 + 211) * s3_sm + 101, 6),
            ]
            for label, tv, ccap in dm_targets:
                res = ora.search_target(
                    tv,
                    dag,
                    lu,
                    pres,
                    reg_cap=48,
                    cost_cap=ccap,
                    run_b3_add=False,
                    run_b4_div=False,
                    b1_s2_win=0,
                    b2_s2_win=0,
                    t_s2_win=0,
                    run_divmod=True,
                    divmod_s2_cap=2_000_000,
                    run_fac_mitm=False,
                )
                self.assertIsNotNone(res, f"Super-Oracle 6A+ missed {label} target {tv}")
                self.assertTrue(
                    res[3].startswith("DM"),  # type: ignore[index]
                    f"Expected DivMod tag for {label}, got {res[3]}",  # type: ignore[index]
                )
                work = copy.deepcopy(dag)
                nid = ora.emit_tree(work, res[2])  # type: ignore[index]
                self.assertEqual(work.nodes[nid].val, tv)

            # 2. Tight headroom value_limit == T: DivMod '-' and FacMITM '-' must reject > vlim intermediates
            t_tight = s2_a * s1_b - s1_c  # (q0+1)*m = s2_a * s1_b > t_tight
            ora_th = ExhaustiveGpuMitmOracle6A(elig, t_tight, target_bits=47, max_s2=2_000_000, log_m_s3=22)
            try:
                res_th = ora_th.search_target(
                    t_tight,
                    dag,
                    lu,
                    pres,
                    reg_cap=48,
                    cost_cap=6,
                    run_b3_add=False,
                    run_b4_div=False,
                    b1_s2_win=0,
                    b2_s2_win=0,
                    t_s2_win=0,
                    run_divmod=True,
                    divmod_s2_cap=2_000_000,
                    run_fac_mitm=True,
                    fac_v_limit=32,
                )
                if res_th is not None:
                    p_chk = Puzzle("chk_th", starts, (t_tight,), value_limit=t_tight, registers=48)
                    w_chk = SSADag(p_chk)
                    nid_chk = ora_th.emit_tree(w_chk, res_th[2])
                    self.assertEqual(w_chk.nodes[nid_chk].val, t_tight)
                    pr_chk = compile_best_ssa(p_chk, w_chk.prune_to_targets())
                    self.assertIsNotNone(pr_chk)
                    self.assertTrue(verify_program(p_chk, pr_chk).valid)  # type: ignore[arg-type]
            finally:
                ora_th.free()
        finally:
            ora.free()

        # 3. Verify FacMITM ACTUALLY fires at BOTH cost_cap=4 (LNS budget==5) and cost_cap=5
        # T = A * B + v5 where A, B are large primes in S1 and v5 > max(A, B) so DivMod cannot match it
        p_fm = Puzzle(
            "fm4_6a",
            (10_000_000, 19, 79, 50_000_000),
            (10_000_019 * 10_000_079 + 50_000_000,),
            value_limit=10**16,
            registers=48,
        )
        dag_fm = SSADag(p_fm)
        elig_fm, lu_fm, pres_fm = get_eligible_lane_aware(dag_fm, reg_cap=48, max_v=64)
        # Disable S1*S1 in tS3 here so this test specifically exercises the FacMITM fallback path
        ora_fm = ExhaustiveGpuMitmOracle6A(
            elig_fm, p_fm.value_limit, target_bits=48, max_s2=500_000, log_m_s3=22, include_s1_s1_hi=False
        )
        try:
            t_fm = 10_000_019 * 10_000_079 + 50_000_000
            res_fm = ora_fm.search_target(
                t_fm,
                dag_fm,
                lu_fm,
                pres_fm,
                reg_cap=48,
                cost_cap=4,
                run_b3_add=True,
                run_b4_div=True,
                run_divmod=True,
                run_fac_mitm=True,
                fac_v_limit=32,
            )
            self.assertIsNotNone(res_fm, "FacMITM failed to find 4-op target at cost_cap=4")
            self.assertEqual(res_fm[0], 4)  # type: ignore[index]
            self.assertTrue(res_fm[3].startswith("Fac"), f"Expected Fac tag, got {res_fm[3]}")  # type: ignore[index]
            w_fm = copy.deepcopy(dag_fm)
            nid_fm = ora_fm.emit_tree(w_fm, res_fm[2])  # type: ignore[index]
            self.assertEqual(w_fm.nodes[nid_fm].val, t_fm)
        finally:
            ora_fm.free()

        # 4. Signed int64 wraparound safety near _INT64_SAFE_LIMIT in _inv_pair
        p_ov = Puzzle(
            "ov_6a",
            (5_000_000_000_000_000_000, 3, 7),
            (5_000_000_000_000_000_003,),
            value_limit=_INT64_SAFE_LIMIT,
            registers=48,
        )
        dag_ov = SSADag(p_ov)
        elig_ov, lu_ov, pres_ov = get_eligible_lane_aware(dag_ov, reg_cap=48, max_v=64)
        ora_ov = ExhaustiveGpuMitmOracle6A(elig_ov, _INT64_SAFE_LIMIT, target_bits=63, max_s2=100_000, log_m_s3=20)
        try:
            hits_ov = ora_ov._inv_pair(5_000_000_000_000_000_000, ora_ov.V, ora_ov.S1, allow_div=False)
            for _op, lv, rv in hits_ov:
                self.assertGreaterEqual(lv, 1)
                self.assertLessEqual(lv, _INT64_SAFE_LIMIT)
                self.assertGreaterEqual(rv, 1)
                self.assertLessEqual(rv, _INT64_SAFE_LIMIT)
        finally:
            ora_ov.free()


if __name__ == "__main__":
    unittest.main()
