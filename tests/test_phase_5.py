from __future__ import annotations

import copy
import unittest

from src.models import Puzzle
from src.solvers.beam_mitm_4a import get_eligible_4a, warmup_numba_4a
from src.solvers.gpu_s3_lns_5b import (
    GpuS3Oracle,
    cuda_available,
    gpu_s3_polish_program,
    prog_to_dag,
)
from src.solvers.numba_gated_3b import _INT64_SAFE_LIMIT, compile_best_ssa
from src.solvers.ssa_dag import SSADag
from src.solvers.struct_dag_5a import (
    _bin_chain_steps,
    _emit_master_chain,
    mine_structured_blueprint_v2,
    solve_portfolio_v2,
    solve_structured_v2,
)
from src.verifier import verify_program


class TestPhase5A(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        warmup_numba_4a()

    def test_master_binary_chain_detection_and_mdl_root_recovery(self) -> None:
        # Build a structured bipartite L1->L2 puzzle whose multipliers come from r1's binary chain.
        r1 = 15_948  # bin = 11111001001100 -> chain contains 62, 124, 249, 498, 996, 1993, 3987, 7974, 15948
        r2 = 22_317
        p11 = r1 * r1
        p12 = r1 * r2
        p22 = r2 * r2
        chain = _bin_chain_steps(r1)
        self.assertIn(r1, chain)
        self.assertIn(498, chain)
        self.assertIn(1993, chain)

        tgts = tuple(
            sorted(
                {
                    p11 + 124,
                    62 * p11 - 249,
                    498 * p11 + 15,
                    1993 * p11 - 62,
                    p12 - 17,
                    124 * p12 + 498,
                    249 * (p12 + 7) - 11,
                    996 * p12 + 31,
                    p22 + 23,
                    62 * p22 - 124,
                    498 * p22 + 249,
                }
            )
        )
        p = Puzzle("mchain_5a", (7, 15, 31), tgts, value_limit=10 * max(tgts), registers=48)
        bp = mine_structured_blueprint_v2(p)
        self.assertIn(r1, bp["l1_roots"], f"Expected r1={r1} in L1={bp['l1_roots']}")
        self.assertIn(r2, bp["l1_roots"], f"Expected r2={r2} in L1={bp['l1_roots']}")
        self.assertLessEqual(len(bp["l1_roots"]), 3, f"Unexpected junk roots: {bp['l1_roots']}")
        self.assertEqual(bp["master_root"], r1)

        # Verify _emit_master_chain produces valid exact values
        dag = SSADag(p)
        last_v = _emit_master_chain(dag, r1, max_val=r1)
        self.assertEqual(last_v, r1)
        self.assertIn(r1, dag.val_to_node)
        self.assertIn(498, dag.val_to_node)

        prog, strat, _ = solve_portfolio_v2(p)
        self.assertIsNotNone(prog)
        ver = verify_program(p, prog)  # type: ignore[arg-type]
        self.assertTrue(ver.valid, f"{strat} invalid: {ver.error}")
        self.assertLess(ver.steps, 55)

    def test_two_hop_mixed_radix_and_cf_backbones(self) -> None:
        u = 1_234_567
        # Targets with 2-hop mixed-radix offsets m2*(m1*(u + d0) + d1) + d2
        tgts = tuple(
            sorted(
                {
                    u + 9,
                    5 * u - 3,
                    17 * (u + 4) - 5,
                    19 * (13 * (u + 3) + 7) - 11,
                    23 * (17 * (u - 2) - 5) + 9,
                    29 * (13 * u + 11) - 4,
                    31 * u + 19,
                }
            )
        )
        p = Puzzle("twohop_5a", (3, 7, 13), tgts, value_limit=10 * max(tgts), registers=48)
        prog = solve_structured_v2(
            p,
            frontend_mode="joint",
            lns_passes=1,
            do_deep_lns=False,
            lns_time_cap=4.0,
        )
        self.assertIsNotNone(prog)
        ver = verify_program(p, prog)  # type: ignore[arg-type]
        self.assertTrue(ver.valid, ver.error)
        self.assertLess(ver.steps, 42)

    def test_struct_5a_guard_rails(self) -> None:
        p_done = Puzzle("done5a", (3, 8), (3, 8), value_limit=100, registers=48)
        prog, name, _ = solve_portfolio_v2(p_done)
        self.assertEqual(prog, [])
        self.assertEqual(name, "already_satisfied")

        p_huge = Puzzle("huge5a", (2, 3), (10**19,), value_limit=_INT64_SAFE_LIMIT + 5, registers=48)
        prog2, _, _ = solve_portfolio_v2(p_huge)
        self.assertIsNone(prog2)

        p_lowreg = Puzzle("lowreg5a", (2, 3), (5000,), value_limit=100_000, registers=8)
        prog3, _, _ = solve_portfolio_v2(p_lowreg)
        self.assertIsNone(prog3)


class TestPhase5B(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        warmup_numba_4a()

    def test_prog_to_dag_roundtrip(self) -> None:
        # starts = (3, 7); build 10, 70, 73, 511
        p = Puzzle("rt_5b", (3, 7), (73, 511), value_limit=10_000, registers=48)
        prog = [
            ["+", 0, 1, 2],  # r2 = 10
            ["*", 2, 1, 3],  # r3 = 70
            ["+", 3, 0, 4],  # r4 = 73 (target)
            ["*", 4, 1, 5],  # r5 = 511 (target)
        ]
        self.assertTrue(verify_program(p, prog).valid)
        dag = prog_to_dag(p, prog)
        self.assertIn(73, dag.val_to_node)
        self.assertIn(511, dag.val_to_node)
        recomp = compile_best_ssa(p, dag.prune_to_targets())
        self.assertIsNotNone(recomp)
        ver = verify_program(p, recomp)  # type: ignore[arg-type]
        self.assertTrue(ver.valid, ver.error)
        self.assertLessEqual(len(recomp), len(prog))  # type: ignore[arg-type]

    def test_gpu_polish_guard_rails(self) -> None:
        p_done = Puzzle("done5b", (3, 8), (3, 8), value_limit=100, registers=48)
        out, st = gpu_s3_polish_program(p_done, [])
        self.assertEqual(out, [])
        self.assertEqual(st["trials"], 0)

        p_huge = Puzzle("huge5b", (2, 3), (6,), value_limit=_INT64_SAFE_LIMIT + 10, registers=48)
        init_prog = [["*", 0, 1, 2]]
        out2, st2 = gpu_s3_polish_program(p_huge, init_prog)
        self.assertEqual(out2, init_prog)
        self.assertEqual(st2["trials"], 0)

    @unittest.skipUnless(cuda_available(), "CUDA GPU not available")
    def test_gpu_s3_oracle_and_polish_monotonicity(self) -> None:
        # Build a small DAG with ~18 eligible values and test exact GpuS3Oracle reconstruction.
        p_ora = Puzzle("ora_5b", (3, 7, 19, 41), (1_000_000,), value_limit=10**15, registers=48)
        dag = SSADag(p_ora)
        n1 = dag.add_op("/", 0, 0)  # 1
        n2 = dag.add_op("+", n1, n1)  # 2
        n5 = dag.add_op("+", 0, n2)  # 5
        n11 = dag.add_op("+", 1, dag.add_op("+", n2, n2))  # 11
        n_big = dag.add_op("*", 2, 3)  # 779
        n_b2 = dag.add_op("*", n_big, n_big)  # 606841
        _ = (n5, n11, n_b2)

        elig = get_eligible_4a(dag, reg_cap=46)
        ora = GpuS3Oracle(elig, p_ora.value_limit, max_v=64, max_s3=2_000_000)
        try:
            # 1-op, 2-op, 3-op, 4-op synthetic reachable values
            test_targets = [
                779 * 41,  # 1 op
                (779 * 41) + 606841,  # 2 ops
                606841 * (41 + 19) - 11,  # 3 ops
                (606841 * 779 + 41) * 19 + 7,  # 4 ops
            ]
            for tv in test_targets:
                res = ora.solve_target(tv, cost_cap=6, use_divmod=True, use_modjump=False)
                self.assertIsNotNone(res, f"GpuS3Oracle missed reachable target {tv}")
                work = copy.deepcopy(dag)
                nid = ora.emit_payload(work, res[2])  # type: ignore[index]
                self.assertEqual(work.nodes[nid].val, tv)
        finally:
            ora.free()

        # Test strict monotonicity & compression on a realistic ~30-op DAG with a bloated target path.
        # Build 12 genuine base targets (24 ops) plus 1 deliberately bloated 7-op target reachable in 2 ops!
        starts = (3, 7, 11, 29)
        base_dag = SSADag(Puzzle("tmp", starts, (3,), value_limit=10**14, registers=48))
        n0, n1, n2, n3 = 0, 1, 2, 3
        gen_targets: list[int] = []
        cur = base_dag.add_op("*", n3, n2)  # 319
        for k_step in range(11):
            cur = base_dag.add_op("+", cur, n1 if k_step % 2 == 0 else n0)
            cur = base_dag.add_op("*", cur, n2 if k_step % 2 == 0 else n1)
            gen_targets.append(base_dag.nodes[cur].val)
        # Add a deliberately bloated 7-op path to t_bloat = 29 * 11 * 29 + 7 = 9258 (reachable in 2 ops from 319!)
        b = base_dag.add_op("/", n0, n0)  # 1
        b2 = base_dag.add_op("+", b, b)  # 2
        b4 = base_dag.add_op("+", b2, b2)  # 4
        b8 = base_dag.add_op("+", b4, b4)  # 8
        b9250 = base_dag.add_op("-", base_dag.add_op("*", base_dag.val_to_node[319], n3), b)  # 9250
        t_bloat_nid = base_dag.add_op("+", b9250, b8)  # 9258 = 319*29 + 7 (2 ops via 319*29 + 7!)
        gen_targets.append(base_dag.nodes[t_bloat_nid].val)

        p_pol = Puzzle(
            "pol_5b", starts, tuple(sorted(set(gen_targets))), value_limit=10**14, registers=48
        )
        base_dag.puzzle = p_pol
        init_prog = compile_best_ssa(p_pol, base_dag)
        self.assertIsNotNone(init_prog)
        self.assertTrue(verify_program(p_pol, init_prog).valid)  # type: ignore[arg-type]

        polished, stats = gpu_s3_polish_program(
            p_pol,
            init_prog,  # type: ignore[arg-type]
            cluster_budget=4.0,
            trunk_budget=2.0,
            max_s3=2_000_000,
        )
        ver_p = verify_program(p_pol, polished)
        self.assertTrue(ver_p.valid, ver_p.error)
        self.assertLess(
            len(polished),
            len(init_prog),  # type: ignore[arg-type]
            f"Expected GPU S3 LNS compression on bloated path; stats={stats}",
        )


if __name__ == "__main__":
    unittest.main()
