# Santa 2026 — Phase 3B Verification & Analysis Report

## 1. Executive Summary

Phase 3B deployed two Numba-accelerated (`@njit(cache=True)`) algorithmic engines with exact live-interval register-pressure gating and zero-spill compilation across all 1,000 scored puzzles:

1. **Engine A — Live-Interval Pressure-Gated Unified-S Two-Pointer MITM** ([numba_gated_3b.py](file:///D:/Antigravity/11_Santa_2026/src/solvers/numba_gated_3b.py)):
   - Builds a deduplicated multi-scale table `S = S_0(V) ∪ S_1(V) ∪ S_2(V_core)` (up to `240,000` values from `~200` pressure-gated past targets & intermediates `V` with `suf_max[last_use[u]] < reg_cap`).
   - Searches `(S op S) ± S` (`op ∈ {+, -, *}`) in `O(|S|)` via Numba two-pointer scans accelerated by a 128 KiB L2-resident Bloom filter, sequentially aligned `s_cost`/`s_pen` arrays, and hoisted `max_b = limit // a` division elimination, followed by 2nd-level residual solving, balanced factor splits, and exact monotonic Target Rip-Up.
2. **Engine B — Deep-DAG 3B + Internal Non-Target Node Rip-Up + Exact-Cost Belady Spilling** ([deep_dag_3b.py](file:///D:/Antigravity/11_Santa_2026/src/solvers/deep_dag_3b.py), [ssa_dag.py](file:///D:/Antigravity/11_Santa_2026/src/solvers/ssa_dag.py)):
   - Refines 3-tier bottom-up ancestor mining (`mine_hierarchical_ancestors_3b`: strips parasitic `{2, 3, 5}` factors from non-square L1 roots while protecting exact square roots, mines Layer-3 quotient roots `round(t / b2)`, refreshes Layer-2 pairwise products).
   - Combines structured relational moves (`near_mult`, `fac_near_mult`, `gcd_jump`, exact/near-square, balanced factor splits) with two-tier Numba `P = S_1(V)` exact 0..8-op search, **Internal Non-Target Node Rip-Up**, and exact recursive recomputation-cost Belady spilling.

### Verified Score Trajectory (1,000 / 1,000 Valid)

| Milestone | Submission CSV | Verified Score | Delta vs Prev | Cumulative Saved | Max Steps | Max Bytes |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Sample | [sample_submission.csv](file:///D:/Antigravity/11_Santa_2026/data/sample_submission.csv) | 1,490,379 | — | — | 3,980 | 53,689 |
| Phase 1 | [baseline_v1.csv](file:///D:/Antigravity/11_Santa_2026/submissions/baseline_v1.csv) | 256,593 | -1,233,786 | -1,233,786 | 482 | 6,416 |
| Phase 2A | [multibase_2a.csv](file:///D:/Antigravity/11_Santa_2026/submissions/multibase_2a.csv) | 194,649 | -61,944 | -1,295,730 | 369 | 5,094 |
| Phase 2B | [dag_2b.csv](file:///D:/Antigravity/11_Santa_2026/submissions/dag_2b.csv) | 183,143 | -11,506 | -1,307,236 | 369 | 5,094 |
| Phase 3A | [deep_dag_3a.csv](file:///D:/Antigravity/11_Santa_2026/submissions/deep_dag_3a.csv) | 171,406 | -11,737 | -1,318,973 | 368 | 5,090 |
| **Phase 3B** | **[phase_3b.csv](file:///D:/Antigravity/11_Santa_2026/submissions/phase_3b.csv)** | **153,982** | **-17,424 (-10.2%)** | **-1,336,397** | **324** | **4,616** |

- **Independent Verification (`python -m src.verifier`)**: `Valid: True`, `1000/1000` puzzles valid, `total_steps = 153,982`, `max_steps = 324` (limit `4,096`), `max_bytes = 4,616` (limit `131,072`).
- **Sweep Wall-Clock Time**: `1,140.4s` (~19.0 min) on 12 workers (`984/984` non-tiny puzzles solved, **`854/984` = `86.8%` strictly improved**).
- **Unit Test Suite**: `61/61` tests passing in `19.6s` (including 7 new tests in [test_phase_3b.py](file:///D:/Antigravity/11_Santa_2026/tests/test_phase_3b.py)).

---

## 2. Per-Family & Per-Bit-Bucket Breakdown

### By Inferred Puzzle Family

| Family | Puzzles | Phase 3A | Phase 3B | Delta | % Drop | Improved | Ops / Target | Avg Bits / Op |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `independent` | 242 | 62,064 | **52,487** | **-9,577** | **-15.4%** | **242 / 242 (100%)** | 7.71 | 6.07 |
| `mixed_dag` | 332 | 57,805 | **52,252** | **-5,553** | **-9.6%** | **294 / 332 (88.6%)** | 5.99 | 6.17 |
| `multiplicative_or_dense_dag` | 242 | 28,382 | **27,239** | **-1,143** | **-4.0%** | **190 / 242 (78.5%)** | 4.02 | 6.77 |
| `shared_dag` | 168 | 23,098 | **21,947** | **-1,151** | **-5.0%** | **128 / 168 (76.2%)** | 4.83 | 7.11 |
| `tiny` | 16 | 57 | **57** | 0 | 0.0% | 0 / 16 (A* opt) | 1.39 | 2.19 |
| **Total** | **1,000** | **171,406** | **153,982** | **-17,424** | **-10.2%** | **854 / 1,000** | — | — |

### By Maximum Target Bit-Width

| Max Target Bits | Puzzles | Phase 3A | Phase 3B | Delta | % Drop | Improved |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `00-09b` | 16 | 57 | 57 | 0 | 0.0% | 0 / 16 |
| `10-19b` | 15 | 412 | 399 | -13 | -3.2% | 8 / 15 |
| `20-29b` | 97 | 4,274 | 4,079 | -195 | -4.6% | 49 / 97 |
| `30-39b` | 107 | 11,389 | 10,826 | -563 | -4.9% | 85 / 107 |
| `40-49b` | 314 | 54,364 | 48,276 | -6,088 | -11.2% | 297 / 314 |
| `50-59b` | 312 | 61,522 | 55,523 | -5,999 | -9.8% | 277 / 312 |
| `60-69b` | 139 | 39,388 | 34,822 | -4,566 | -11.6% | 138 / 139 |

### Top Winning Solvers in Store (`best_solutions/scored`)

| Solver Strategy | Wins | Total Steps |
| :--- | ---: | ---: |
| `deep_dag_3b:lean0_hier` | 243 | 30,565 |
| `deep_dag_3b:lean6_hier` | 216 | 28,569 |
| `numba_gated_3b:us_b8_r44_s7` | 103 | 19,052 |
| `numba_gated_3b:us_b12_r45_s19` | 79 | 15,757 |
| `deep_dag_3b:mix_vp_b8` | 72 | 14,451 |
| `deep_dag_3b:mix_lean0_hier` | 64 | 13,458 |
| `numba_gated_3b:us_b12_r44_s7` | 42 | 12,346 |
| `deep_dag_3a:*` (retained when 3B tied/higher) | 113 | 10,278 |
| `numba_gated_3b:us_b8_r45_s19` | 18 | 5,332 |
| `numba_gated_3b:mix_us_b8` | 13 | 2,193 |
| `baseline_v1:tiny_astar` | 16 | 57 |
| Other (`dag_2b`, etc.) | 21 | 1,873 |

### Biggest Single-Puzzle Phase 3B Wins

| Puzzle ID | Family | Max Bits | Targets | 3A -> 3B | Delta | Bits/Op | Winning Strategy |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `scored_0133` | `mixed_dag` | 60b | 32 | 287 -> 229 | **-58** | 7.19 | `deep_dag_3b:mix_vp_b8` |
| `scored_0974` | `independent` | 50b | 32 | 306 -> 249 | **-57** | 6.31 | `numba_gated_3b:us_b8_r44_s7` |
| `scored_0281` | `independent` | 40b | 32 | 248 -> 192 | **-56** | 6.57 | `numba_gated_3b:us_b8_r44_s7` |
| `scored_0788` | `mixed_dag` | 60b | 31 | 293 -> 238 | **-55** | 6.59 | `deep_dag_3b:mix_lean0_hier` |
| `scored_0106` | `mixed_dag` | 60b | 32 | 301 -> 247 | **-54** | 6.51 | `deep_dag_3b:mix_vp_b8` |
| `scored_0369` | `mixed_dag` | 60b | 31 | 313 -> 259 | **-54** | 6.32 | `deep_dag_3b:mix_vp_b8` |
| `scored_0765` | `independent` | 40b | 32 | 246 -> 192 | **-54** | 6.53 | `numba_gated_3b:us_b8_r44_s7` |

---

## 3. Gap to Medal Territory (`153,982 -> ~125,000`) & Phase 4 Roadmap

Remaining gap to medal lines: **-28,694** to Bronze (`125,288`), **-29,472** to Gold (`124,510`).
The remaining `153,982` ops split cleanly into three large, addressable pools:

1. **`independent` (`52,487` ops; currently `6.07 bits/op`, `7.71 ops/tgt`; top 15 puzzles are all 60b at `307–324` ops, `5.84–6.15 bits/op`)**:
   - **Root Cause**: With `|S| = 240,000` (`~2^{17.9}`), 3-term `(S op S) ± S` only covers `~2^{53.7}` distinct values — sufficient for 40b targets (`6.57 bits/op`, `192` ops), but `~6` bits short for 60b targets, forcing a second residual layer (`9–11` ops/target).
   - **Phase 4A Breakthrough — Large-Table / GPU-or-Numba Deep MITM (`|S| = 2M–6M`) + 4-Term Division/Quotient-Window Search + Multi-Target Shared-Intermediate Lookahead**:
     - Scaling `|S_2|` to `2M–4M` (`~2^{21.5}`) pushes `(S_1 * S_2) ± S_2` (`7 ops`) and `(S_2 * S_2) ± S_2` (`8 ops`) past `2^{62}`, targeting `7.5–8.5 bits/op` on 60b independent (`324 -> ~235–255` ops, **est. `-9,000` to `-13,000` ops**).
     - Add **shared-intermediate lookahead / pair-target joint synthesis**: choose an intermediate `m` that simultaneously cuts the residual of *two or more* pending targets (`T_i ≈ m * q_i + r_i`), breaking the single-target greedy ceiling.

2. **`mixed_dag` (`52,252` ops; `332` puzzles; `6.17 bits/op`)**:
   - **Root Cause**: Phase 3B ran `Deep-DAG 3B` (which has hierarchical mining + relational moves but only `P = S_1(V)`) and `Unified-S` (which has `S_2(V_core)` but NO hierarchical mining or relational moves) as *separate* runs. Consequently, neither solver solved *both* halves of a mixed puzzle optimally inside the same DAG.
   - **Phase 4B Breakthrough — Unified Hybrid Engine (`Deep-DAG + Unified-S` Fusion)**:
     - First synthesize the structured DAG half with hierarchical mining + relational moves (`near_mult`, `fac_near_mult`, `gcd_jump`), then feed the resulting rich DAG registers directly into Large-`S` `Unified-S` for the remaining high-bit random targets (and run joint Internal + Target Rip-Up). **Est. `-6,000` to `-9,000` ops**.

3. **`shared_dag` (`21,947` ops) + `multiplicative_or_dense_dag` (`27,239` ops) = `49,186` ops**:
   - **Root Cause**: Structural reverse-engineering still leaves ~30–45% excess ops on deep multi-layer DAGs (e.g. `practice_0015` at `146` vs true generator ~`70–90` ops) and medium 20–35b puzzles (`3.65–4.71 bits/op`).
   - **Phase 4C Breakthrough — True DAG Reverse-Engineering + Large Neighborhood Search (LNS)**:
     - **Global Shared-Multiplier & Bilinear Factor Mining**: Explicitly mine recurring small multipliers (`q` appearing across `round(t_i / b_j)`), shared `gcd(t_i ± d, t_j ± d')` shifted-GCD edges, and common smooth/power cores across all target pairs.
     - **Whole-DAG LNS / Destroy-and-Repair**: Iteratively rip out *clusters* of 2–5 coupled nodes (not just 1 target or 1 internal node at a time) and re-synthesize jointly with beam/MITM, escaping local greedy DAG traps. **Est. `-6,000` to `-9,000` ops**.
