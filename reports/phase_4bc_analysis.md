# Santa 2026 — Phase 4BC (Unified 4B + 4C) Verification & Analysis Report

## 1. Executive Summary

Phase 4BC unified **Phase 4B (Deep-DAG + Beam-MITM Same-DAG Fusion)** and **Phase 4C (True Multi-Layer Ancestor Mining + Cluster LNS)** into a single solver engine ([hybrid_dag_4bc.py](file:///D:/Antigravity/11_Santa_2026/src/solvers/hybrid_dag_4bc.py)) and swept all **742** non-independent, non-tiny puzzles (`mixed_dag`, `multiplicative_or_dense_dag`, `shared_dag`):

1. **Clean 3-Tier Ancestor Recovery (`mine_hierarchical_ancestors_4bc`)**:
   - **Relaxed near-square recovery** (`d <= max(25_000, rr // 25)`) + **triangle root recovery** (`R_a ≈ isqrt(X_ab * X_ac // X_bc)` with 3-way consistency verification), fixing L1 root blindness on noisy shifted L2 backbones (e.g., recovering 4/4 exact roots `[442937, 671048, 810679, 997340]` on `scored_0007` with zero false positives).
   - **High-confidence L1 filtering**, exact `r_i * r_j` snapping (eliminating noisy shifted L2 duplicate lock-in), and recurring small multiplier chain mining across clean L2 quotients.
2. **Same-DAG Hybrid Synthesis (`solve_hybrid_4bc`)**:
   - Adds exact **inner-offset relational decomposition** (`T = q * (u ± d_in) ± d_out` via two integer divisions) alongside `near_mult`, `fac_near_mult`, `gcd_jump`, near-square, and balanced factor splits.
   - Solves structured DAG targets first (building a rich, zero-bloat live register pool `V`), then seamlessly hands off hard/random tails inside the **same `SSADag`** to Phase 4A's `backward_beam_mitm_4a` + `search_unified_S_fast` (with adaptive scale sizing and `lean_vp` tail acceleration).
   - Finishes with **3-tier exact monotonic LNS**: Internal Non-Target Node Rip-Up, Single-Target Rip-Up, and **Cluster LNS** (jointly destroying and re-synthesizing coupled 2–4 target cones sharing an early internal node).

### Full Verified Score Progression (1,000 / 1,000 Valid)

| Milestone | Submission CSV | Verified Score | Delta vs Prev | Cumulative Saved | Max Steps | Max Bytes |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Sample | [sample_submission.csv](file:///D:/Antigravity/11_Santa_2026/data/sample_submission.csv) | 1,490,379 | — | — | 3,980 | 53,689 |
| Phase 1 | [baseline_v1.csv](file:///D:/Antigravity/11_Santa_2026/submissions/baseline_v1.csv) | 256,593 | -1,233,786 | -1,233,786 | 482 | 6,416 |
| Phase 2A | [multibase_2a.csv](file:///D:/Antigravity/11_Santa_2026/submissions/multibase_2a.csv) | 194,649 | -61,944 | -1,295,730 | 369 | 5,094 |
| Phase 2B | [dag_2b.csv](file:///D:/Antigravity/11_Santa_2026/submissions/dag_2b.csv) | 183,143 | -11,506 | -1,307,236 | 369 | 5,094 |
| Phase 3A | [deep_dag_3a.csv](file:///D:/Antigravity/11_Santa_2026/submissions/deep_dag_3a.csv) | 171,406 | -11,737 | -1,318,973 | 368 | 5,090 |
| Phase 3B | [phase_3b.csv](file:///D:/Antigravity/11_Santa_2026/submissions/phase_3b.csv) | 153,982 | -17,424 | -1,336,397 | 324 | 4,616 |
| Phase 4A | [phase_4a.csv](file:///D:/Antigravity/11_Santa_2026/submissions/phase_4a.csv) | 150,582 | -3,400 | -1,339,797 | 291 | 4,148 |
| **Phase 4BC** | **[phase_4bc.csv](file:///D:/Antigravity/11_Santa_2026/submissions/phase_4bc.csv)** | **147,601** | **-2,981** | **-1,342,778** | **291** | **4,148** |

- **Independent Verification (`python -m src.verifier`)**: `Valid: True`, `1000/1000` valid, `total_steps = 147,601`, `max_steps = 291`, `max_bytes = 4,148 / 131,072`.
- **Phase 4 Combined Drop (4A + 4BC)**: **`153,982 -> 147,601` (`-6,381` ops across `674 / 984` improved puzzles!)**.
- **Phase 4BC Sweep Runtime**: `1,991.5s` (~33.2 min) on 12 workers (`742/742` solved, **`446/742` = `60.1%` strictly improved**).
- **Unit Test Suite**: `70/70` tests passing in `28.4s` (including 4 new tests in [test_phase_4bc.py](file:///D:/Antigravity/11_Santa_2026/tests/test_phase_4bc.py)).

---

## 2. Per-Family & Bit-Width Breakdown (Phase 3B → Phase 4BC)

### By Inferred Puzzle Family (All 1,000 Puzzles)

| Family | Puzzles | Phase 3B | Phase 4BC | 4BC Delta | Full Phase 4 Delta | 4BC Improved | Ops / Target | Avg Bits / Op |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mixed_dag` | 332 | 52,252 | **50,604** | **-1,648** | -1,648 (-3.2%) | 222 / 332 (66.9%) | 5.80 | 6.36 |
| `independent` | 242 | 52,487 | **49,087** | 0 (4A) | **-3,400 (-6.5%)** | 228 / 242 (4A) | 7.21 | 6.45 |
| `multiplicative_or_dense_dag` | 242 | 27,239 | **26,572** | **-667** | -667 (-2.4%) | 132 / 242 (54.5%) | 3.92 | 6.95 |
| `shared_dag` | 168 | 21,947 | **21,281** | **-666** | -666 (-3.0%) | 92 / 168 (54.8%) | 4.68 | 7.32 |
| `tiny` | 16 | 57 | **57** | 0 | 0 (0.0%) | 0 / 16 (A* opt) | 1.39 | 2.19 |
| **Total** | **1,000** | **153,982** | **147,601** | **-2,981** | **-6,381 (-4.1%)** | **674 / 984** | — | — |

### 742 Non-Independent Puzzles by Bit-Width (4A → 4BC)

| Max Target Bits | Puzzles | Phase 4A | Phase 4BC | Delta | % Drop | Improved |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `10-19b` | 15 | 399 | 389 | -10 | -2.5% | 6 / 15 |
| `20-29b` | 89 | 3,676 | 3,559 | -117 | -3.2% | 44 / 89 |
| `30-39b` | 95 | 9,929 | 9,672 | -257 | -2.6% | 58 / 95 |
| `40-49b` | 226 | 32,539 | 31,965 | -574 | -1.8% | 117 / 226 |
| `50-59b` | 238 | 37,751 | 36,698 | -1,053 | -2.8% | 147 / 238 |
| `60-69b` | 79 | 17,144 | 16,174 | **-970** | **-5.7%** | **74 / 79 (93.7%)** |

### Top 10 Biggest Phase 4BC Single-Puzzle Wins

| Puzzle ID | Family | Max Bits | Targets | 4A -> 4BC | Delta | Bits/Op | Winning Strategy |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `scored_0182` | `mixed_dag` | 53b | 29 | 171 -> 143 | **-28** | 7.98 | `hybrid_4bc:lean0_hier` |
| `scored_0403` | `mixed_dag` | 60b | 32 | 257 -> 229 | **-28** | 7.00 | `hybrid_4bc:lean0_hier` |
| `scored_0334` | `mixed_dag` | 60b | 31 | 247 -> 220 | **-27** | 7.37 | `hybrid_4bc:lean0_hier` |
| `scored_0120` | `mixed_dag` | 60b | 28 | 218 -> 192 | **-26** | 7.35 | `hybrid_4bc:lean0_hier` |
| `scored_0568` | `shared_dag` | 50b | 29 | 150 -> 124 | **-26** | 7.56 | `hybrid_4bc:lean0_hier` |
| `scored_0342` | `mixed_dag` | 60b | 29 | 237 -> 213 | **-24** | 7.05 | `hybrid_4bc:lean0_hier` |
| `scored_0751` | `mixed_dag` | 60b | 29 | 221 -> 197 | **-24** | 7.56 | `hybrid_4bc:lean0_hier` |
| `scored_0932` | `mixed_dag` | 60b | 31 | 250 -> 227 | **-23** | 7.10 | `hybrid_4bc:lean0_hier` |
| `scored_0263` | `mixed_dag` | 60b | 32 | 261 -> 239 | **-22** | 6.97 | `hybrid_4bc:mix_b8_nomine` |
| `scored_0499` | `shared_dag` | 59b | 30 | 155 -> 134 | **-21** | 9.81 | `hybrid_4bc:lean0_hier` |

---

## 3. Gap to Medal Territory (`147,601 -> ~125,000`) & Phase 5 Paradigm Shifts

Remaining gap to medal lines: **-22,313** to Bronze (`125,288`), **-23,091** to Gold (`124,510`).
Every current solver builds targets greedily one-by-one into an SSA DAG. Closing the final `~22,000` ops requires moving beyond greedy one-target construction into **Phase 5**:

1. **Phase 5A — GPU-Backed Massive Leaf Oracle (`4M–8M` `S_2`) *Inside* Backward Beam MITM + Multi-Target Lookahead**:
   - Instead of using RTX 4060 `torch.cuda` as a standalone 3-term tree, use GPU `4M–8M` `S_2` as a **terminal oracle (`S_2 op V`, `S_2 op S_1`, `~43`-bit reach!) inside `backward_beam_mitm_4a`**, turning 60b targets from 8–9 ops down to 6–7 ops (`~7.5–8.2 bits/op` on `independent` + `mixed_dag` random halves).
2. **Phase 5B — Whole-Program Global LNS / Simulated Annealing & Exact Window Superoptimizer**:
   - Load every existing best program in `best_solutions/scored/`, reconstruct its exact SSA DAG, and run **multi-pass global destroy-and-repair** (destroying `k = 3..8` targets or entire early subtrees at once, plus exact sliding-window peephole superoptimization & multi-seed re-synthesis) — strictly monotonic over ALL 1,000 puzzles.
3. **Phase 5C — Exact Algebraic Multi-Layer Reverse-Engineering (`shared_dag` & `multiplicative`)**:
   - Exact bilinear / small-multiplier addition-chain solver (e.g., recovering `practice_0015`'s full 5-root + 8-L2 + `{14,31,62,63,127,509,1019}` chain toward `< 110` ops) and shifted-GCD multi-edge factorization across `multiplicative` DAGs.
