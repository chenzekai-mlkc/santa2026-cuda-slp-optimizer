from __future__ import annotations

from collections import Counter
import unittest

from src.models import Puzzle
from src.solvers.beam_mitm_4a import warmup_numba_4a
from src.solvers.factor_steiner_7a import (
    build_steiner_prefix_dag,
    extract_shifted_factor_candidates,
    mine_steiner_product_tree,
    select_coherent_smooth_entries,
    solve_factor_steiner_7a,
)
from src.solvers.gpu_b3_mitm_6a import (
    ExhaustiveGpuMitmOracle6A,
    batch_cone_lns_gpu_6b,
    dag_liveness,
    get_eligible_lane_aware,
)
from src.solvers.gpu_s3_lns_5b import cuda_available
from src.solvers.joint_frontend_7b import (
    beam_synthesize_joint_frontend,
    core_reboot_structured_7b,
    extract_shared_core_dag,
    mine_target_rooted_shared_blueprint,
    polish_shared_joint_7b,
)
from src.solvers.joint_gpu_mitm_7c import (
    large_block_q1_rebuild_gpu_7c,
    reorder_dag_min_peak,
    score_intermediates_multi_target_gpu,
    solve_q1_beam_gpu_7c,
    tail_peel_gpu_7c,
)
from src.solvers.numba_gated_3b import _INT64_SAFE_LIMIT, compile_best_ssa
from src.solvers.ssa_dag import SSADag
from src.verifier import verify_program


class TestPhase7A(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        warmup_numba_4a()

    def test_steiner_product_tree_merges_shared_composites(self) -> None:
        # Four targets sharing composite factor 5 * 7 * 11 = 385
        ms = [
            Counter({2: 2, 5: 1, 7: 1, 11: 1}),
            Counter({3: 1, 5: 1, 7: 1, 11: 1}),
            Counter({5: 1, 7: 1, 11: 1, 13: 1}),
            Counter({5: 1, 7: 1, 11: 1, 17: 1}),
        ]
        merges, reduced = mine_steiner_product_tree(ms, vlim=10**9, max_merges=10)
        prods = [m[0] for m in merges]
        self.assertIn(385, prods, f"Expected composite hub 385 in merges={merges}")
        # Each reduced multiset should now contain 385
        for rms in reduced:
            self.assertEqual(rms[385], 1)

    def test_select_coherent_smooth_entries_prefers_shared_factors(self) -> None:
        # Target 1 has a slightly smaller unshared candidate first (2*3*29) and a shared candidate second (7*11*13),
        # while targets 2..4 all use 7*11*13. Coherent selection must pick the shared representation!
        extracted = [
            (1000, [(0, 174, Counter({2: 1, 3: 1, 29: 1})), (1, 1001, Counter({7: 1, 11: 1, 13: 1}))]),
            (2002, [(0, 2002, Counter({2: 1, 7: 1, 11: 1, 13: 1}))]),
            (3003, [(0, 3003, Counter({3: 1, 7: 1, 11: 1, 13: 1}))]),
            (5005, [(0, 5005, Counter({5: 1, 7: 1, 11: 1, 13: 1}))]),
        ]
        chosen = select_coherent_smooth_entries(extracted)
        self.assertEqual(chosen[0][2], 1001)
        self.assertEqual(chosen[0][3], Counter({7: 1, 11: 1, 13: 1}))
        self.assertEqual(select_coherent_smooth_entries([]), [])

    def test_factor_steiner_7a_tight_headroom_and_end_to_end(self) -> None:
        # Synthetic deep multiplicative puzzle with shared composite factors (2^2*3*5*7*11 = 4620)
        # and tight value_limit == max(targets) so illegal >vlim shifts MUST be rejected!
        base = 2 * 2 * 3 * 5 * 7 * 11  # 4620
        tgts = tuple(
            sorted(
                {
                    base * 13 + 3,
                    base * 17 - 5,
                    base * 19 + 7,
                    base * 23 - 3,
                    base * 29 + 5,
                    base * 31 - 7,
                    base * 37,
                }
            )
        )
        p = Puzzle("mult_7a", (3, 5, 7, 11), tgts, value_limit=max(tgts), registers=48)
        ext = extract_shifted_factor_candidates(p)
        self.assertGreaterEqual(len(ext), 6)
        # Ensure no shifted value exceeds tight value_limit
        for _, cands in ext:
            for _, v, _ in cands:
                self.assertLessEqual(v, p.value_limit)

        smooth_primary = [(t, cands[0][0], cands[0][1], cands[0][2]) for t, cands in ext]
        pref_dag, hubs = build_steiner_prefix_dag(p, smooth_primary, absorb_starts=True)
        self.assertGreater(pref_dag.op_count(), 0)
        self.assertTrue(all(nd.val <= p.value_limit for nd in pref_dag.nodes))

        prog, _ = solve_factor_steiner_7a(p, ruin_iters=4, lns_time_cap=4.0)
        self.assertIsNotNone(prog)
        ver = verify_program(p, prog)  # type: ignore[arg-type]
        self.assertTrue(ver.valid, ver.error)
        self.assertLess(len(prog), 36)  # type: ignore[arg-type]

    def test_phase7a_guard_rails(self) -> None:
        p_done = Puzzle("done7a", (3, 8), (3, 8), value_limit=100, registers=48)
        prog, _ = solve_factor_steiner_7a(p_done)
        self.assertEqual(prog, [])

        p_huge = Puzzle("huge7a", (2, 3), (6,), value_limit=_INT64_SAFE_LIMIT + 10, registers=48)
        init_prog = [["*", 0, 1, 2]]
        prog2, _ = solve_factor_steiner_7a(p_huge, init_prog)
        self.assertEqual(prog2, init_prog)


class TestPhase7B(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        warmup_numba_4a()

    def test_target_rooted_shared_and_joint_frontend_beam(self) -> None:
        # Target-rooted shared puzzle (like practice_0024 where t[0]=10368 divides multiple targets!)
        r = 10_368  # 2^7 * 3^4
        tgts = tuple(
            sorted(
                {
                    r,
                    r * 11 - 12,
                    r * 25 + 7,
                    r * 64,
                    r * 125 - 3,
                    r * 320 + 14,
                    r * 512,
                }
            )
        )
        p = Puzzle("tr_7b", (3, 4, 7, 14), tgts, value_limit=10 * max(tgts), registers=48)
        bp = mine_target_rooted_shared_blueprint(p)
        self.assertIn(r, bp["target_roots"], f"Expected target root {r} in {bp['target_roots']}")

        fe_dag = beam_synthesize_joint_frontend(p, [r, 125, 64], beam_width=16, max_steps=16)
        self.assertIn(r, fe_dag.val_to_node)
        self.assertLessEqual(fe_dag.op_count(), 12)

        prog, _ = polish_shared_joint_7b(p, beam_width=16, ruin_iters=4, lns_time_cap=4.0)
        self.assertIsNotNone(prog)
        ver = verify_program(p, prog)  # type: ignore[arg-type]
        self.assertTrue(ver.valid, ver.error)
        self.assertLess(len(prog), 30)  # type: ignore[arg-type]

    def test_core_reboot_structured_7b_compresses_bloated_leaves_and_guards(self) -> None:
        # Guard rails: empty remaining targets & oversized value_limit
        p_done = Puzzle("done7b_core", (3, 7), (3, 7), value_limit=100, registers=48)
        pr_done, tag_done = core_reboot_structured_7b(p_done, [])
        self.assertEqual(pr_done, [])
        self.assertEqual(tag_done, "skip")

        p_huge = Puzzle("huge7b_core", (2, 3), (6,), value_limit=_INT64_SAFE_LIMIT + 10, registers=48)
        pr_huge, tag_huge = core_reboot_structured_7b(p_huge, [["*", 0, 1, 2]])
        self.assertEqual(pr_huge, [["*", 0, 1, 2]])
        self.assertEqual(tag_huge, "skip")

        # Synthetic shared-core puzzle with bloated fanout==1 target trees
        starts = (3, 7, 11, 29)
        p_tmp = Puzzle("core_7b", starts, (3,), value_limit=10**12, registers=48)
        dag = SSADag(p_tmp)
        n1 = dag.add_op("/", 0, 0)  # 1
        n2 = dag.add_op("+", n1, n1)  # 2
        nh = dag.add_op("*", 2, 3)  # 319 (shared core hub!)
        nh2 = dag.add_op("*", nh, 1)  # 2233 (shared core hub!)
        # 5 targets sharing nh2, with deliberately bloated 4-op additive chains for tiny shifts
        t1 = dag.add_op("+", nh2, 0)  # 2236
        t2 = dag.add_op("*", nh2, 2)  # 24563
        b1 = dag.add_op("+", nh2, n1)
        b2 = dag.add_op("+", b1, n1)
        b3 = dag.add_op("+", b2, n1)
        b4 = dag.add_op("+", b3, n1)  # nh2 + 4 (reachable in 2 ops: nh2 + 2 + 2 or nh2 + 7 - 3!)
        b5 = dag.add_op("+", b4, n2)
        t3 = dag.add_op("+", b5, n1)  # nh2 + 7 = nh2 + starts[1] (1 op!)
        c1 = dag.add_op("+", t2, n1)
        c2 = dag.add_op("+", c1, n1)
        c3 = dag.add_op("+", c2, n1)
        c4 = dag.add_op("+", c3, n1)
        t4 = dag.add_op("+", c4, n1)  # t2 + 5 (reachable via t2 + 7 - 2 in 2 ops!)
        t5 = dag.add_op("*", nh2, 3)  # 64757
        tgts = tuple(sorted({dag.nodes[x].val for x in (t1, t2, t3, t4, t5)}))
        p = Puzzle("core_7b", starts, tgts, value_limit=10**12, registers=48)
        dag.puzzle = p
        init_prog = compile_best_ssa(p, dag.prune_to_targets())
        self.assertIsNotNone(init_prog)

        core = extract_shared_core_dag(p, dag.prune_to_targets(), min_fanout=3, max_ops=20)
        self.assertIn(2233, core.val_to_node)

        new_prog, _ = core_reboot_structured_7b(p, init_prog, ruin_iters=4, lns_time_cap=4.0, max_rounds=2)  # type: ignore[arg-type]
        self.assertTrue(verify_program(p, new_prog).valid)
        self.assertLess(len(new_prog), len(init_prog))  # type: ignore[arg-type]


class TestPhase7CD(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        warmup_numba_4a()

    def test_reorder_dag_min_peak_and_synergy_scorer(self) -> None:
        p = Puzzle("mp_7c", (3, 7, 11), (1000, 2000), value_limit=10**9, registers=48)
        dag = SSADag(p)
        n3 = dag.add_op("+", 0, 1)  # 10
        n4 = dag.add_op("*", n3, n3)  # 100
        n5 = dag.add_op("*", n4, n3)  # 1000
        n6 = dag.add_op("+", n5, n5)  # 2000
        _ = n6
        _, pres0, _ = dag_liveness(dag)
        re = reorder_dag_min_peak(dag, trials=6, seed=7)
        _, pres1, _ = dag_liveness(re)
        self.assertLessEqual(max(pres1), max(pres0))
        self.assertIn(1000, re.val_to_node)
        self.assertIn(2000, re.val_to_node)

        # Synergy scorer rewards exact target hit and exact divisor
        sc_hit = score_intermediates_multi_target_gpu([2000], [1000, 2000], target_bits=20)
        sc_div = score_intermediates_multi_target_gpu([500], [1000, 2000], target_bits=20)
        sc_rnd = score_intermediates_multi_target_gpu([137], [1000, 2000], target_bits=20)
        self.assertGreater(sc_hit, sc_div)
        self.assertGreater(sc_div, sc_rnd)

    @unittest.skipUnless(cuda_available(), "CUDA GPU not available")
    def test_gpu_7c_q1_beam_rebuild_and_7d_collect_and_chain_trunk(self) -> None:
        # 1. Test collect_candidates in ExhaustiveGpuMitmOracle6A
        p_ora = Puzzle("col_7d", (3, 7, 19, 41), (1_000_000,), value_limit=10**14, registers=48)
        dag = SSADag(p_ora)
        n1 = dag.add_op("/", 0, 0)
        n2 = dag.add_op("+", n1, n1)
        nb = dag.add_op("*", 2, 3)  # 779
        nb2 = dag.add_op("*", nb, nb)  # 606841
        _ = (n2, nb2)
        elig, lu, pres = get_eligible_lane_aware(dag, reg_cap=48, max_v=64)
        ora = ExhaustiveGpuMitmOracle6A(elig, p_ora.value_limit, target_bits=30, max_s2=500_000, log_m_s3=22)
        try:
            cands: list = []
            tv = 606841 * 41 + 779 + 7
            res = ora.search_target(
                tv, dag, lu, pres, reg_cap=48, cost_cap=5, collect_candidates=cands
            )
            self.assertIsNotNone(res)
            self.assertGreaterEqual(len(cands), 1)
        finally:
            ora.free()

        # 1b. Verify subset-safe reconstruction when T is present in ora.V but excluded from safe_dag (Pass 2B!)
        p_sub = Puzzle("sub_7d", (3, 7, 11, 29), (30,), value_limit=10**9, registers=48)
        d_full = SSADag(p_sub)
        n1_s = d_full.add_op("/", 0, 0)  # 1
        n2_s = d_full.add_op("+", n1_s, n1_s)  # 2
        n_v = d_full.add_op("+", 3, n1_s)  # 30 (present in d_full, excluded from d_safe!)
        _ = (n2_s, n_v)
        d_safe = SSADag(p_sub)
        d_safe.add_op("/", 0, 0)  # 1
        d_safe.add_op("+", 4, 4)  # 2 (30 is NOT in d_safe; 30 = 29 + 1 in 1 op, 32 = 29 + 3 in 1 op, 62 = 2*(29+2) in 2 ops)
        elig_full, _, _ = get_eligible_lane_aware(d_full, reg_cap=48, max_v=64)
        lu_sf, pres_sf, _ = dag_liveness(d_safe)
        ora_sub = ExhaustiveGpuMitmOracle6A(elig_full, p_sub.value_limit, target_bits=16, max_s2=100_000, log_m_s3=20)
        try:
            self.assertIn(30, ora_sub.v_val_to_idx)
            res_sub = ora_sub.search_target(30, d_safe, lu_sf, pres_sf, reg_cap=48, cost_cap=2)
            self.assertIsNotNone(res_sub, "Expected subset-safe dirS1 hit for 30 = 29 + 1 when 30 is in ora.V")
            self.assertEqual(res_sub[0], 1)  # type: ignore[index]
            self.assertEqual(res_sub[3], "dirS1")  # type: ignore[index]
            self.assertIsNone(ora_sub._active_allowed)
        finally:
            ora_sub.free()

        # 2. Test Pass 2B multi-node Safe(v) chain compression on a deliberately bloated 4-op internal chain
        starts = (3, 7, 11, 29)
        p_ch = Puzzle("ch_7d", starts, (3,), value_limit=10**12, registers=48)
        d_ch = SSADag(p_ch)
        b1 = d_ch.add_op("/", 0, 0)  # 1
        b2 = d_ch.add_op("+", b1, b1)  # 2
        b4 = d_ch.add_op("+", b2, b2)  # 4
        b8 = d_ch.add_op("+", b4, b4)  # 8
        b16 = d_ch.add_op("+", b8, b8)  # 16
        # Bloated 4-op chain producing v = 30 = 29 + 1 (reachable in 1 op!), used by 2 targets!
        c1 = d_ch.add_op("+", b16, b8)  # 24
        c2 = d_ch.add_op("+", c1, b4)  # 28
        v_bloat = d_ch.add_op("+", c2, b2)  # 30 = 29 + 1!
        t1 = d_ch.add_op("*", v_bloat, 3)  # 870
        t2 = d_ch.add_op("*", v_bloat, 2)  # 330
        tgts_ch = tuple(sorted({d_ch.nodes[t1].val, d_ch.nodes[t2].val}))
        p_ch = Puzzle("ch_7d", starts, tgts_ch, value_limit=10**12, registers=48)
        d_ch.puzzle = p_ch
        init_ch = compile_best_ssa(p_ch, d_ch.prune_to_targets())
        self.assertIsNotNone(init_ch)
        pol_ch = batch_cone_lns_gpu_6b(p_ch, init_ch, log_m_s3=22, time_budget=4.0)  # type: ignore[arg-type]
        self.assertTrue(verify_program(p_ch, pol_ch).valid)
        self.assertLess(len(pol_ch), len(init_ch))  # type: ignore[arg-type]

        # 3. End-to-end Track 7C solve_q1_beam_gpu_7c + large_block_q1_rebuild_gpu_7c
        p_e2e = Puzzle(
            "e2e_7c",
            (3, 7, 11, 29),
            (123_457, 987_654, 4_567_891, 23_456_789, 89_012_345, 345_678_901, 678_901_235, 912_345_679),
            value_limit=10**14,
            registers=48,
        )
        prog_q1 = solve_q1_beam_gpu_7c(p_e2e, beam_width=2, q1_targets=3, log_m_s3=22, run_trunk_polish=False)
        self.assertIsNotNone(prog_q1)
        self.assertTrue(verify_program(p_e2e, prog_q1).valid)  # type: ignore[arg-type]

        prog_rb, _ = large_block_q1_rebuild_gpu_7c(p_e2e, prog_q1, log_m_s3=22)  # type: ignore[arg-type]
        self.assertTrue(verify_program(p_e2e, prog_rb).valid)
        self.assertLessEqual(len(prog_rb), len(prog_q1))  # type: ignore[arg-type]

        prog_tp, _ = tail_peel_gpu_7c(p_e2e, prog_rb, min_excl=3, max_peel=4, log_m_s3=22, cone_budget=4.0)
        self.assertTrue(verify_program(p_e2e, prog_tp).valid)
        self.assertLessEqual(len(prog_tp), len(prog_rb))

        # Guard-rail check on tail_peel_gpu_7c for oversized value_limit
        p_big = Puzzle("big_tp7c", (2, 3), (6,), value_limit=_INT64_SAFE_LIMIT + 10, registers=48)
        init_big = [["*", 0, 1, 2]]
        prog_big, tag_big = tail_peel_gpu_7c(p_big, init_big)
        self.assertEqual(prog_big, init_big)
        self.assertEqual(tag_big, "init")


if __name__ == "__main__":
    unittest.main()
