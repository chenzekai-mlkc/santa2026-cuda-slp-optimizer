# Santa 2026 — Phase 4A Verification & Analysis Report

## 1. Executive Summary

Phase 4A introduced the **Bidirectional SSA-Gated Backward Beam MITM** solver ([beam_mitm_4a.py](file:///D:/Antigravity/11_Santa_2026/src/solvers/beam_mitm_4a.py)) targeting all 242 `independent` puzzles:

1. **Bidirectional Chain + Forward MITM (`backward_beam_mitm_4a`)**:
   - Chains pressure-gated backward moves over the full eligible SSA pool `V` (`|V| <= 260`): 1-op exact add/sub/div/sqrt, 2-op `O(log |V|)` sorted mod-matrix divmod `(x ± d) / v`, 3-op `O(|V|)` two-pointer Two-Sum mod `v` `(x ± (b ± c)) / v`, and monotonic early-break full-`S` / `S_1` divmod jumps (`25–38` bits per step).
   - Terminates inside an interleaved multi-scale `S = S_0(V) ∪ S_1(V) ∪ S_2(V_core)` (`|S| <= 650,000`), extended via gated `S op V` (`~28`-bit reach) and division-free `S_2 ± S_1` (`~39`-bit reach in 4 ops) terminal probes.
2. **Pressure Preservation & Acceleration**:
   - Periodic low-pressure topological DAG reordering (`reorder_dag_low_pressure` every 6 rounds) + quadratic bottleneck penalty (`get_eligible_4a`).
   - Interleaved scale `core_idx` (`pick_v_and_core_interleaved`) fixing low-bit `S_2` starvation.
   - 64 KiB L1/L2 `bl01` Bloom filter inside `search_unified_S_fast` + exact monotonic Single-Target Rip-Up and 2-Target Pair LNS.

### Verified Score Trajectory (1,000 / 1,000 Valid)

| Milestone | Submission CSV | Verified Score | Delta vs Prev | Cumulative Saved | Max Steps | Max Bytes |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Sample | [sample_submission.csv](file:///D:/Antigravity/11_Santa_2026/data/sample_submission.csv) | 1,490,379 | — | — | 3,980 | 53,689 |
| Phase 1 | [baseline_v1.csv](file:///D:/Antigravity/11_Santa_2026/submissions/baseline_v1.csv) | 256,593 | -1,233,786 | -1,233,786 | 482 | 6,416 |
| Phase 2A | [multibase_2a.csv](file:///D:/Antigravity/11_Santa_2026/submissions/multibase_2a.csv) | 194,649 | -61,944 | -1,295,730 | 369 | 5,094 |
| Phase 2B | [dag_2b.csv](file:///D:/Antigravity/11_Santa_2026/submissions/dag_2b.csv) | 183,143 | -11,506 | -1,307,236 | 369 | 5,094 |
| Phase 3A | [deep_dag_3a.csv](file:///D:/Antigravity/11_Santa_2026/submissions/deep_dag_3a.csv) | 171,406 | -11,737 | -1,318,973 | 368 | 5,090 |
| Phase 3B | [phase_3b.csv](file:///D:/Antigravity/11_Santa_2026/submissions/phase_3b.csv) | 153,982 | -17,424 | -1,336,397 | 324 | 4,616 |
| **Phase 4A** | **[phase_4a.csv](file:///D:/Antigravity/11_Santa_2026/submissions/phase_4a.csv)** | **150,582** | **-3,400 (-2.2%)** | **-1,339,797** | **291** | **4,148** |

- **Independent Verification (`python -m src.verifier`)**: `Valid: True`, `1000/1000` valid, `total_steps = 150,582`, `max_steps = 291` (down `-33` from `324`!), `max_bytes = 4,148 / 131,072`.
- **Sweep Runtime**: `1,825.7s` (~30.4 min) on 12 workers (`242/242` solved, **`228/242` = `94.2%` strictly improved**).
- **Unit Test Suite**: `66/66` tests passing in `37.2s` (including 5 new tests in [test_phase_4a.py](file:///D:/Antigravity/11_Santa_2026/tests/test_phase_4a.py)).

---

## 2. Detailed Phase 4A Breakdown (`independent`: `52,487 -> 49,087`)

### By Max Target Bit-Width (`independent` Only)

| Max Target Bits | Puzzles | Phase 3B | Phase 4A | Delta | % Drop | Improved |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `20-29b` | 8 | 403 | 398 | -5 | -1.2% | 4 / 8 |
| `30-39b` | 12 | 897 | 887 | -10 | -1.1% | 6 / 12 |
| `40-49b` | 88 | 15,737 | 15,135 | -602 | -3.8% | 84 / 88 (95.5%) |
| `50-59b` | 74 | 17,772 | 16,605 | -1,167 | -6.6% | **74 / 74 (100%)** |
| `60-69b` | 60 | 17,678 | 16,062 | **-1,616** | **-9.1%** | **60 / 60 (100%)** |
| **Total `independent`** | **242** | **52,487** | **49,087** | **-3,400** | **-6.5%** | **228 / 242 (94.2%)** |

- Average `independent` efficiency jumped from **`6.07 -> 6.45 bits/op`** (`7.71 -> 7.21 ops/target`), and cumulative reduction on `independent` since Phase 3A (`62,064 -> 49,087`) is **`-12,977` ops (`-20.9%`)**.
- **Winning Portfolio Split (`independent`)**: `bm4a_b14_r45_s7` (`151`), `bm4a_b8_r44_s19` (`58`), `bm4a_b10_r45_s19` (`19`), `numba_gated_3b` retained (`14`).

### Top 10 Biggest Phase 4A Single-Puzzle Wins

| Puzzle ID | Max Bits | Targets | 3B -> 4A | Delta | Bits/Op | Winning Strategy |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `scored_0051` | 60b | 32 | 324 -> 286 | **-38** | 6.64 | `beam_mitm_4a:bm4a_b14_r45_s7` |
| `scored_0762` | 60b | 31 | 314 -> 276 | **-38** | 6.64 | `beam_mitm_4a:bm4a_b14_r45_s7` |
| `scored_0744` | 60b | 32 | 320 -> 283 | **-37** | 6.69 | `beam_mitm_4a:bm4a_b14_r45_s7` |
| `scored_0450` | 60b | 32 | 310 -> 276 | **-34** | 6.85 | `beam_mitm_4a:bm4a_b10_r45_s19` |
| `scored_0655` | 60b | 30 | 299 -> 265 | **-34** | 6.69 | `beam_mitm_4a:bm4a_b14_r45_s7` |
| `scored_0780` | 60b | 30 | 298 -> 264 | **-34** | 6.71 | `beam_mitm_4a:bm4a_b14_r45_s7` |
| `scored_0168` | 60b | 31 | 311 -> 278 | **-33** | 6.62 | `beam_mitm_4a:bm4a_b14_r45_s7` |
| `scored_0183` | 60b | 32 | 323 -> 290 | **-33** | 6.54 | `beam_mitm_4a:bm4a_b14_r45_s7` |
| `scored_0612` | 60b | 30 | 296 -> 263 | **-33** | 6.72 | `beam_mitm_4a:bm4a_b10_r45_s19` |
| `scored_0982` | 60b | 31 | 308 -> 275 | **-33** | 6.68 | `beam_mitm_4a:bm4a_b14_r45_s7` |

---

## 3. Updated Score Pool & Next Phases (4B & 4C)

| Family | Puzzles | Current Score | Ops / Target | Avg Bits / Op | Next Phase Target |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `mixed_dag` | 332 | **52,252** | 5.99 | 6.17 | **Phase 4B (Top Priority!)** |
| `independent` | 242 | **49,087** | 7.21 | 6.45 | Completed 4A (`-3,400`) |
| `multiplicative_or_dense_dag` | 242 | **27,239** | 4.02 | 6.77 | **Phase 4C** |
| `shared_dag` | 168 | **21,947** | 4.83 | 7.11 | **Phase 4B (disguised mixed) + 4C** |
| `tiny` | 16 | **57** | 1.39 | 2.19 | Exact A* optimal |
| **Total** | **1,000** | **150,582** | — | — | — |

### Immediate Next Steps (Already Forensically Validated)
1. **Phase 4B — Unified Deep-DAG + Beam-MITM Fusion (`mixed_dag` + disguised `mixed` = `55,942` ops)**:
   - Synthesize structured DAG targets first inside one `SSADag` via hierarchical mining + relational moves (`near_mult`, `fac_near_mult`, `gcd_jump`), then feed all live DAG registers directly into `backward_beam_mitm_4a` for the high-bit random tail, followed by joint Internal + Target + Pair LNS Rip-Up.
2. **Phase 4C — Deep DAG Reverse-Engineering + Cluster LNS (`shared_dag` + `multiplicative` = `45,496` pure ops)**:
   - Relax near-square tolerance (`d <= max(20_000, rr // 25)`), add **triangle root recovery** (`R_a ≈ isqrt(X_ab * X_ac // X_bc)`) fixing root blindness (e.g. `scored_0007`, `scored_0923`), remove noisy duplicate `l2` pre-synthesis lock-in (e.g. `practice_0015`), mine recurring small multiplier chains, and add multi-target Cluster LNS.
