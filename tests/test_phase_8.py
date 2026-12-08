"""Unit tests for Phase 8 (Tracks 8A, 8B, 8C, 8D)."""

from __future__ import annotations

import unittest

from src.models import Puzzle
from src.solvers.beam_mitm_4a import warmup_numba_4a
from src.solvers.factored_struct_8a import (
    extract_factored_target_forms,
    extract_target_to_target_shifted_products,
    mine_factored_and_multihop_blueprint_8a,
    solve_factored_struct_8a,
)
from src.solvers.gpu_b3_mitm_6a import (
    ExhaustiveGpuMitmOracle6A,
    cuda_available,
    dag_liveness,
    get_eligible_lane_aware,
)
from src.solvers.gpu_muladd_8c import (
    build_multiscale_ssa_dictionary_8c,
    solve_phase8c_progressive_gpu,
)
from src.solvers.mult_ratio_8b import (
    extract_wide_smooth_candidates_8b,
    mine_shifted_target_ratio_graph_8b,
    solve_mult_ratio_8b,
)
from src.solvers.ssa_dag import SSADag
from src.solvers.subgraph_compress_8e import (
    compress_subgraphs_8e,
    extract_closed_subdag_8e,
    splice_subgraph_8e,
)
from src.verifier import verify_program


class TestTrack8A(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        warmup_numba_4a()

    def test_extract_factored_inner_split_and_multihop_forms(self) -> None:
        base = 247_545_804
        t_inner = (base - 1234) * 3078  # |r| = 3,798,252 > 10^5, exact d2=0
        t_inner_near = (base + 48) * 12317 + 9
        t_split = (base * 226 + 2) * 3619  # gcd(q, r) = 3619, s1 = 2
        t_multihop = base * 6158 * 3076 - 117
        vlim = t_multihop * 2

        forms = extract_factored_target_forms(
            [t_inner, t_inner_near, t_split, t_multihop],
            [base],
            vlim,
        )
        self.assertIn(t_inner, forms)
        self.assertTrue(
            any(f == ("inner", base, -1234, 3078, 0) for f in forms[t_inner]),
            f"Missing exact inner form: {forms[t_inner]}",
        )
        self.assertIn(t_inner_near, forms)
        self.assertTrue(
            any(f == ("inner", base, 48, 12317, 9) for f in forms[t_inner_near]),
            f"Missing near inner form: {forms[t_inner_near]}",
        )
        self.assertIn(t_split, forms)
        self.assertTrue(
            any(f == ("split", base, 113, 1, 7238) for f in forms[t_split]),
            f"Missing split form: {forms[t_split]}",
        )
        self.assertIn(t_multihop, forms)
        self.assertTrue(
            any(f[0] == "multihop" and f[1] == base and f[2] * f[3] == 6158 * 3076 and f[4] == -117 for f in forms[t_multihop]),
            f"Missing multihop form: {forms[t_multihop]}",
        )

        # Tight value_limit guard: reject forms whose intermediate exceeds vlim
        tight_vlim = t_inner - 1
        forms_tight = extract_factored_target_forms([t_inner], [base], tight_vlim)
        self.assertEqual(forms_tight, {})

    def test_extract_target_to_target_shifted_products(self) -> None:
        t_a = 9_123_457
        t_b = (t_a - 3) * 36948 + 5
        edges = extract_target_to_target_shifted_products([t_a, t_b], t_b + 100)
        self.assertIn((t_a, t_b, -3, 36948, 5), edges)

        # Reject if shifted product exceeds vlim (e.g., when d2 < 0 makes (t_a + d1)*q > vlim)
        t_c = (t_a + 2) * 5000 - 10
        edges_tight = extract_target_to_target_shifted_products([t_a, t_c], t_c)
        self.assertFalse(any(e[1] == t_c for e in edges_tight))

    def test_solve_factored_struct_8a_end_to_end_and_guards(self) -> None:
        # Guard 1: already solved puzzle
        p_done = Puzzle(
            id="t8a_done",
            registers=48,
            starting_values=(2, 3, 5),
            targets=(2, 5),
            value_limit=100,
        )
        prog_d, tag_d = solve_factored_struct_8a(p_done)
        self.assertEqual(prog_d, [])
        self.assertEqual(tag_d, "skip")

        # Guard 2: huge value_limit > _INT64_SAFE_LIMIT
        p_huge = Puzzle(
            id="t8a_huge",
            registers=48,
            starting_values=(2, 3),
            targets=(10**19,),
            value_limit=10**20,
        )
        prog_h, tag_h = solve_factored_struct_8a(p_huge)
        self.assertIsNone(prog_h)
        self.assertEqual(tag_h, "skip")

        # End-to-end synthetic factored shared-DAG puzzle
        l1_a = 317
        l1_b = 521
        l2 = l1_a * l1_b  # 165,157
        targets = tuple(
            sorted(
                {
                    l2 * 19 + 3,
                    l2 * 37 - 5,
                    (l2 - 11) * 43,
                    (l2 + 7) * 59 + 2,
                    (l2 * 13 + 3) * 29,
                    (l2 * 17 - 2) * 31,
                    l2 * 67 + 11,
                    l2 * 83 - 7,
                }
            )
        )
        p_syn = Puzzle(
            id="t8a_syn",
            registers=48,
            starting_values=(1, 2, 3, 5, 7),
            targets=targets,
            value_limit=max(targets) * 4,
        )
        bp = mine_factored_and_multihop_blueprint_8a(p_syn)
        self.assertTrue(bp["factored_forms"] or bp["l1_roots"] or bp["small_pool"])

        prog, tag = solve_factored_struct_8a(p_syn, beam_width=16, ruin_iters=4, lns_time_cap=4.0)
        self.assertIsNotNone(prog, f"8A returned None (tag={tag})")
        assert prog is not None
        res = verify_program(p_syn, prog)
        self.assertTrue(res.valid, f"Invalid 8A program: {res.error}")
        self.assertLess(len(prog), 65)


class TestTrack8B(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        warmup_numba_4a()

    def test_wide_smooth_candidates_and_ratio_graph(self) -> None:
        # practice_0001-inspired shifted huge GCD ratio pair
        g = (2**6) * (3**5) * (5**2) * (7**3) * 19 * 23  # 58,284,412,800
        t_a = g * 8 + 15  # shift -15 -> 8 * g
        t_b = g * 25 * 307 + 45  # wide shift -45 (> 25!) -> 7675 * g
        t_c = g * 9 - 60  # wide shift +60 (> 25!) -> 9 * g
        vlim = max(t_a, t_b, t_c) + 100
        p = Puzzle(
            id="t8b_ratio",
            registers=48,
            starting_values=(2, 3, 5, 7),
            targets=(t_a, t_b, t_c),
            value_limit=vlim,
        )
        extracted = extract_wide_smooth_candidates_8b(p, max_per_target=3, max_shifts=128)
        by_t = {t: cands for t, cands in extracted}
        self.assertIn(t_a, by_t)
        self.assertIn(t_b, by_t)
        self.assertIn(t_c, by_t)
        # Confirm wide shifts -45 and +60 were recovered
        self.assertTrue(any(sh == -45 for sh, _, _ in by_t[t_b]))
        self.assertTrue(any(sh == 60 for sh, _, _ in by_t[t_c]))

        # Tight value_limit must reject t_c + 60 > vlim
        p_tight = Puzzle(
            id="t8b_tight",
            registers=48,
            starting_values=(2, 3, 5, 7),
            targets=(t_c,),
            value_limit=t_c + 10,
        )
        ext_tight = extract_wide_smooth_candidates_8b(p_tight, max_per_target=3, max_shifts=128)
        if ext_tight:
            self.assertFalse(any(sh == 60 for sh, _, _ in ext_tight[0][1]))

        # Mine shifted ratio graph directly on the clean shifted entries
        entries = [
            (t_a, -15, t_a - 15, None),
            (t_b, -45, t_b - 45, None),
            (t_c, 60, t_c + 60, None),
        ]
        ratio_edges, shared_gcds = mine_shifted_target_ratio_graph_8b(p, entries)  # type: ignore[arg-type]
        self.assertIn(g, shared_gcds)
        self.assertTrue(
            any(e[1] == t_b and e[4] in (8, 9) and e[5] == 7675 and e[6] == g for e in ratio_edges),
            f"Expected ratio edge to t_b not found in {ratio_edges}",
        )

    def test_solve_mult_ratio_8b_end_to_end_and_guards(self) -> None:
        p_done = Puzzle(
            id="t8b_done",
            registers=48,
            starting_values=(2, 3),
            targets=(3,),
            value_limit=100,
        )
        pr_d, tag_d = solve_mult_ratio_8b(p_done)
        self.assertEqual(pr_d, [])
        self.assertEqual(tag_d, "skip")

        p_huge = Puzzle(
            id="t8b_huge",
            registers=48,
            starting_values=(2, 3),
            targets=(10**19,),
            value_limit=10**20,
        )
        pr_h, tag_h = solve_mult_ratio_8b(p_huge)
        self.assertIsNone(pr_h)
        self.assertEqual(tag_h, "skip")

        g1 = (2**4) * (3**3) * (5**2) * 7 * 11  # 831,600
        targets = tuple(
            sorted(
                {
                    g1 * 3 + 30,
                    g1 * 4 - 45,
                    g1 * 5 + 60,
                    g1 * 7 - 24,
                    g1 * 11 + 36,
                    g1 * 13 - 15,
                }
            )
        )
        p_syn = Puzzle(
            id="t8b_syn",
            registers=48,
            starting_values=(2, 3, 5, 7),
            targets=targets,
            value_limit=max(targets) * 4,
        )
        prog, tag = solve_mult_ratio_8b(p_syn, beam_width=16, ruin_iters=4, lns_time_cap=4.0)
        self.assertIsNotNone(prog, f"8B returned None (tag={tag})")
        assert prog is not None
        res = verify_program(p_syn, prog)
        self.assertTrue(res.valid, f"Invalid 8B program: {res.error}")
        self.assertLess(len(prog), 45)


@unittest.skipUnless(cuda_available(), "CUDA required for Track 8C / 8D GPU tests")
class TestTrack8CAnd8D(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        warmup_numba_4a()

    def test_ts3_s1_s1_insertion_and_reconstruction(self) -> None:
        starts = (3, 5, 7, 11, 13, 19, 29, 43, 101, 211, 503, 1009, 4001)
        vlim = 10**14
        p = Puzzle(
            id="t8c_s1s1",
            registers=48,
            starting_values=starts,
            targets=(10**12 + 7,),
            value_limit=vlim,
        )
        dag = SSADag(p)
        elig, _, _ = get_eligible_lane_aware(dag, reg_cap=48, max_v=64)
        ora = ExhaustiveGpuMitmOracle6A(elig, vlim, target_bits=42, max_s2=2_000_000, log_m_s3=22, include_s1_s1_hi=True)
        try:
            # Pick a genuine S1 * S1 value: (4001 * 1009) * (503 * 211) = 4,037,009 * 106,133
            a_s1 = 4001 * 1009
            b_s1 = 503 * 211
            prod_s3 = a_s1 * b_s1
            self.assertLessEqual(prod_s3, vlim)
            self.assertIsNone(ora.reconstruct_s2(prod_s3))
            tr = ora.reconstruct_s3(prod_s3)
            self.assertIsNotNone(tr, "reconstruct_s3 failed to recover S1 * S1 value")
            ev_val, _, _, _ = ora.eval_tree(tr, dag.val_to_node)
            self.assertEqual(ev_val, prod_s3)
        finally:
            ora.free()

    def test_unrestricted_muladd_and_b1_s1_hits(self) -> None:
        starts = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 101, 211, 503, 1009, 4001)
        vlim = 10**15
        # Target 1: Unrestricted-remainder MulAdd T1 = m * q + r with r >> m!
        # m = 1009 * 503 = 507,527 (S1, 1 op)
        # q = (4001 * 211) * 101 = 85,265,311 (S2, 2 ops)
        # r = (4001 * 1009) * 503 = 2,030,615,527 (S2, 2 ops) -> r / m ~= 4001 >> 1!
        m_v = 1009 * 503
        q_v = (4001 * 211) * 101
        r_v = (4001 * 1009) * 503
        t_muladd = m_v * q_v + r_v
        self.assertGreater(r_v, 100 * m_v)

        # Target 2: Balanced B1 ± S1 hit: T2 = 43 * (s2_v + s1_v)
        # where s2_v = (4001 * 1009) * 503 (S2), s1_v = 211 * 101 (S1)
        # So B1 = T2 / 43 = s2_v + s1_v, and B1 - s1_v = s2_v ∈ S2!
        s2_v = (4001 * 1009) * 503
        s1_v = 211 * 101
        t_b1s1 = 43 * (s2_v + s1_v)

        p = Puzzle(
            id="t8c_ma_b1s1",
            registers=48,
            starting_values=starts,
            targets=(t_muladd, t_b1s1),
            value_limit=vlim,
        )
        dag = SSADag(p)
        elig, lu, pres = get_eligible_lane_aware(dag, reg_cap=48, max_v=64)
        ora = ExhaustiveGpuMitmOracle6A(elig, vlim, target_bits=48, max_s2=2_000_000, log_m_s3=22, include_s1_s1_hi=True)
        try:
            # Verify MulAdd finds t_muladd even with legacy DivMod, B3, B1±S2, T±S2 disabled!
            res_ma = ora.search_target(
                t_muladd,
                dag,
                lu,
                pres,
                reg_cap=48,
                cost_cap=7,
                run_b3_add=False,
                run_b4_div=False,
                b1_s2_win=0,
                b2_s2_win=0,
                t_s2_win=0,
                run_divmod=False,
                run_fac_mitm=False,
                run_b1_s1=False,
                run_muladd=True,
                muladd_s1s2_win=64,
                muladd_s2s2_win=0,
            )
            self.assertIsNotNone(res_ma, "search_target(run_muladd=True) missed unrestricted-remainder S1*S2+S2 target")
            assert res_ma is not None
            self.assertLessEqual(res_ma[0], 7)
            ev_ma, _, _, _ = ora.eval_tree(res_ma[2], dag.val_to_node)
            self.assertEqual(ev_ma, t_muladd)
            nid_ma = ora.emit_tree(dag, res_ma[2])
            self.assertEqual(dag.nodes[nid_ma].val, t_muladd)

            # Verify B1 ± S1 finds t_b1s1 with all other deep modes disabled!
            lu2, pres2, _ = dag_liveness(dag)
            res_bs = ora.search_target(
                t_b1s1,
                dag,
                lu2,
                pres2,
                reg_cap=48,
                cost_cap=5,
                run_b3_add=False,
                run_b4_div=False,
                b1_s2_win=0,
                b2_s2_win=0,
                t_s2_win=0,
                run_divmod=False,
                run_fac_mitm=False,
                run_b1_s1=True,
                run_muladd=False,
            )
            self.assertIsNotNone(res_bs, "search_target(run_b1_s1=True) missed balanced B1±S1∩S2 target")
            assert res_bs is not None
            self.assertLessEqual(res_bs[0], 5)
            ev_bs, _, _, _ = ora.eval_tree(res_bs[2], dag.val_to_node)
            self.assertEqual(ev_bs, t_b1s1)
        finally:
            ora.free()

    def test_build_multiscale_ssa_dictionary_8c_and_tight_vlim(self) -> None:
        # 60b puzzle: verify log-uniform mid-scale nodes reach >= 24b within max_ops
        p60 = Puzzle(
            id="t8c_ms60",
            registers=48,
            starting_values=(2, 3, 5),
            targets=(1 << 59,),
            value_limit=(1 << 61) - 1,
        )
        dag60 = SSADag(p60)
        bm60 = build_multiscale_ssa_dictionary_8c(dag60, max_ops=14, vlim=p60.value_limit, target_bits=60, seed=7)
        self.assertLessEqual(dag60.op_count(), 14)
        self.assertGreaterEqual(len(bm60), 2)
        max_b = max(nd.val.bit_length() for nd in dag60.nodes)
        self.assertGreaterEqual(max_b, 24, f"Expected mid-scale anchor >= 24b, got {max_b}b")
        for nd in dag60.nodes:
            self.assertGreaterEqual(nd.val, 1)
            self.assertLessEqual(nd.val, p60.value_limit)

        # Tight value_limit: must fall back cleanly with zero overflow
        p_tight = Puzzle(
            id="t8c_mstight",
            registers=48,
            starting_values=(2, 3, 5),
            targets=(9000,),
            value_limit=10_000,
        )
        dag_t = SSADag(p_tight)
        bm_t = build_multiscale_ssa_dictionary_8c(dag_t, max_ops=10, vlim=p_tight.value_limit, target_bits=14, seed=11)
        self.assertGreaterEqual(len(bm_t), 2)
        for nd in dag_t.nodes:
            self.assertGreaterEqual(nd.val, 1)
            self.assertLessEqual(nd.val, p_tight.value_limit)

    def test_solve_phase8c_progressive_gpu_end_to_end(self) -> None:
        # Synthetic 40b puzzle with moderate registers=24 (exercises scaled progressive caps + fallback + polish)
        targets = (
            1_099_511_627_791,
            1_234_567_890_123,
            1_414_213_562_373,
            1_618_033_988_749,
            1_732_050_807_569,
            1_987_654_321_097,
        )
        p = Puzzle(
            id="t8c_prog_e2e",
            registers=24,
            starting_values=(1, 2, 3, 5, 7),
            targets=targets,
            value_limit=max(targets) * 4,
        )
        prog = solve_phase8c_progressive_gpu(
            p,
            seed=7,
            log_m_s3=22,
            use_multiscale_seed=True,
            run_trunk_polish=True,
            trunk_polish_budget=4.0,
        )
        self.assertIsNotNone(prog, "solve_phase8c_progressive_gpu returned None")
        assert prog is not None
        res = verify_program(p, prog)
        self.assertTrue(res.valid, f"Invalid 8C progressive program: {res.error}")


class TestTrack8E(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        warmup_numba_4a()

    def test_subgraph_extract_splice_and_compress_bloated_low_ladder(self) -> None:
        # Build a valid program with a deliberately bloated <= 1024 constant ladder feeding 3 high-bit targets
        # starts: r0=2, r1=3 -> target low interface = {16, 48, 64, 192} built inefficiently via repeated +2/+3
        # Bloated low ops: 4, 6, 8, 10, 12, 14, 16, 32, 48, 64, 128, 192 (12 ops; optimal is ~6 ops!)
        # High ops: h1 = 192 * 64 = 12288; t1 = h1 * 192 + 48; t2 = h1 * 64 + 16; t3 = h1 * 48 + 64
        h1 = 192 * 64
        t1 = h1 * 192 + 48
        t2 = h1 * 64 + 16
        t3 = h1 * 48 + 64
        p = Puzzle(
            id="t8e_bloat",
            registers=48,
            starting_values=(2, 3),
            targets=(t1, t2, t3),
            value_limit=t1 * 2,
        )
        # Deliberately inefficient program (19 ops)
        prog = [
            ("+", 0, 0, 2),   # r2 = 4
            ("+", 2, 0, 3),   # r3 = 6
            ("+", 3, 0, 4),   # r4 = 8
            ("+", 4, 0, 5),   # r5 = 10
            ("+", 5, 0, 6),   # r6 = 12
            ("+", 6, 0, 7),   # r7 = 14
            ("+", 7, 0, 8),   # r8 = 16  (iface)
            ("+", 8, 8, 9),   # r9 = 32
            ("+", 9, 8, 10),  # r10 = 48 (iface)
            ("+", 9, 9, 11),  # r11 = 64 (iface)
            ("+", 11, 11, 12),  # r12 = 128
            ("+", 12, 11, 13),  # r13 = 192 (iface)
            ("*", 13, 11, 14),  # r14 = h1 = 12288
            ("*", 14, 13, 15),  # r15 = h1 * 192
            ("+", 15, 10, 16),  # r16 = t1
            ("*", 14, 11, 17),  # r17 = h1 * 64
            ("+", 17, 8, 18),   # r18 = t2
            ("*", 14, 10, 19),  # r19 = h1 * 48
            ("+", 19, 11, 20),  # r20 = t3
        ]
        self.assertTrue(verify_program(p, prog).valid)

        from src.solvers.gpu_s3_lns_5b import prog_to_dag

        dag = prog_to_dag(p, prog).prune_to_targets()
        seed_ids = {i for i in range(dag.n_starts, len(dag.nodes)) if dag.nodes[i].val <= 1024}
        ext = extract_closed_subdag_8e(p, dag, seed_ids, set(p.remaining_targets), label="c1k")
        self.assertIsNotNone(ext)
        assert ext is not None
        closed, if_vals, orig_sub, _ = ext
        self.assertEqual(if_vals, (16, 48, 64, 192))
        self.assertEqual(len(closed), 12)

        # Verify identity splice preserves validity
        id_prog = splice_subgraph_8e(p, dag, orig_sub, closed)
        self.assertIsNotNone(id_prog)
        assert id_prog is not None
        self.assertTrue(verify_program(p, id_prog).valid)

        # Verify compress_subgraphs_8e strictly compresses the bloated low ladder!
        comp_prog, tag = compress_subgraphs_8e(
            p,
            prog,
            cutoffs=((1024, "c1k"),),
            fanouts=(),
            use_gpu_sub_lns=False,
            cpu_lns_cap=1.5,
            max_rounds=1,
        )
        self.assertTrue(verify_program(p, comp_prog).valid)
        self.assertLess(len(comp_prog), len(prog), f"Expected compression on bloated ladder, got {len(comp_prog)} ({tag})")

    def test_compress_subgraphs_8e_guards(self) -> None:
        p_done = Puzzle("t8e_done", (2, 3), (2,), 100, 48)
        pr_d, tag_d = compress_subgraphs_8e(p_done, [])
        self.assertEqual(pr_d, [])
        self.assertEqual(tag_d, "skip")

        p_huge = Puzzle("t8e_huge", (2, 3), (10**19,), 10**20, 48)
        pr_h, tag_h = compress_subgraphs_8e(p_huge, [("+", 0, 1, 2)])
        self.assertEqual(tag_h, "skip")
        self.assertEqual(len(pr_h), 1)


if __name__ == "__main__":
    unittest.main()
