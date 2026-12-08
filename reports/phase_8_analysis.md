# Phase 8 Analysis — Lossless Subgraph Interface Compression, Gate-0 Falsification & Medal-Gap Diagnosis (`138,160 → 137,512`)

## 1. Executive Summary

- **Verified Submission**: [phase_8.csv](file:///D:/Antigravity/11_Santa_2026/submissions/phase_8.csv)
- **Independent Verifier Result**: `Valid: True`, `1000/1000` puzzles valid, **`total_steps = 137,512`**, `max_steps = 285`, `max_bytes = 4,111 / 131,072`
- **Net Improvement vs Phase 7 (`138,160`)**: **`-648` ops (`-0.47%`)**, **`346 / 984` (`35.2%`)** non-tiny puzzles improved, **`0` regressions** puzzle-by-puzzle vs [phase_7.csv](file:///D:/Antigravity/11_Santa_2026/submissions/phase_7.csv)
- **Global Information Density**: `7.2998 → 7.3342 bits/op`
- **Repository Verification**: **`102 / 102` unit tests OK** (`66.82s`, `unittest discover -s tests -v`), **`43 / 43` Python files AST OK**, workspace root clean (`best_solutions`, `data`, `reports`, `src`, `submissions`, `tests`).

---

## 2. Verified Per-Family Breakdown (`phase_7.csv → phase_8.csv`)

| Family | Puzzles | Phase 7 Steps | Phase 8 Steps | Delta | Delta % | Improved | Bits / Op |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `shared_dag` | 168 | 18,815 | **18,603** | **-212** | -1.13% | 89 / 168 (53.0%) | 8.719 |
| `mixed_dag` | 332 | 47,271 | **47,034** | **-237** | -0.50% | 131 / 332 (39.5%) | 7.119 |
| `multiplicative_or_dense_dag` | 242 | 23,931 | **23,773** | **-158** | -0.66% | 92 / 242 (38.0%) | 7.989 |
| `independent` | 242 | 48,086 | **48,045** | **-41** | -0.09% | 34 / 242 (14.0%) | 6.691 |
| `tiny` | 16 | 57 | **57** | 0 | 0.00% | 0 / 16 (0.0%) | 2.193 |
| **TOTAL** | **1,000** | **138,160** | **137,512** | **-648** | **-0.47%** | **346 / 984 (35.2%)** | **7.334** |

### Winning Phase 8 Solver Provenance (`346` Newly Improved Puzzles)

| Solver Track | Puzzles Won | Role |
| :--- | ---: | :--- |
| `phase8e_cpu` | 261 | Pure-CPU multi-cutoff (`c1k..c16m`) & fanout-trunk (`fo4/3/2`) lossless subgraph interface compression |
| `phase8e_synergy` | 36 | Post-8E `core_reboot_structured_7b` cascade unlocking downstream savings after trunk compression |
| `phase8e_gpu` | 30 | GPU sub-cone (`log_m_s3=23..28`) lossless subgraph compression (`independent` & `mixed_dag`) |
| `phase8d_poola` | 8 | Upgraded Track 8D `batch_cone_lns_gpu_6b` (`MulAdd + B1±S1 + S1*S1 tS3`) on post-8E champions |
| `phase8d_poolb` | 6 | Upgraded Track 8D `batch_cone_lns_gpu_6b` on untouched Phase 4/5/6 `independent` champions |
| `phase8e_fp3` | 5 | Fixed-point Round-3 `8E ↔ core_reboot` iteration on actively cascading puzzles |

---

## 3. Gate-0 Empirical Validation & Scientific Pivot (Why Track 8E Won)

Strict read-only Gate-0 ROI gating against our live `138,160` Phase 7 champions prevented spending multi-hour sweeps on saturated hypotheses and directly guided our discovery of **Track 8E — Exact Lossless Subgraph Interface Compression**:

| Candidate Paradigm / Track | Read-Only Gate-0 Panel | Verified Result | ROI | Gate-0 Decision |
| :--- | :--- | ---: | ---: | :--- |
| Track 8A ([factored_struct_8a.py](file:///D:/Antigravity/11_Santa_2026/src/solvers/factored_struct_8a.py)) | 5 `shared_dag` (`phase7b_core3` champions) | `-0 / 5` | `0.00 ops/min` | **Held** (rebuilding from scratch loses lucky Phase-B/LNS structure) |
| Track 8B ([mult_ratio_8b.py](file:///D:/Antigravity/11_Santa_2026/src/solvers/mult_ratio_8b.py)) | 5 `multiplicative` champions | `-0 / 5` | `0.00 ops/min` | **Held** (saturated by `phase7b_core3` + `7a_st`; fast smooth filter preserved) |
| Track 8C Progressive ([gpu_muladd_8c.py](file:///D:/Antigravity/11_Santa_2026/src/solvers/gpu_muladd_8c.py)) | `40b` (`scored_0765`), `50b` (`scored_0036`) | `186 vs 186`, `241 vs 236` | `0.00 ops/min` | **Held** (single-target constructive hits linear-chain entropy ceiling) |
| Track 8D Upgraded `cone_lns` ([gpu_b3_mitm_6a.py](file:///D:/Antigravity/11_Santa_2026/src/solvers/gpu_b3_mitm_6a.py)) | 6 `indep` + 6 `mixed` | `-0/6` indep, `-2/6` mixed | `0.42 ops/min` | **Targeted synergy only** (single-target `excl <= 6-7` below `7-8` op MulAdd cost) |
| Taint-Free + `min_peak` Pass 1 LNS | 8 top `indep` + `mixed` | `-0 / 8` | `0.00 ops/min` | **Falsified** (exposed `T`-taint flood & `|S2|` collapse, but single-target already saturated) |
| Full-`S2` `T ± S2 ∩ (S2, S3)` on clean `dag_wo` | 16 top `40b/50b/60b` targets | `-0 / 16` | `0.00 ops/min` | **Falsified** (`4/4` hit `5` ops on `40b`, tying `excl=5`; sparse at `50-60b`) |
| Continued-Fraction Pair-Hub Joint Synthesis | `40b/50b/60b` `independent` | `7.0/t` (40b), `9.0/t` (50b) | Worse | **Falsified** (random CF convergents `m1, m2` cost `2-3` ops each) |
| Topological Prefix Subgraph Compression | 5 `independent` | `-0 / 5` | `0.00 ops/min` | **Held** |
| Taint-Free Pass 2B Single-Hub Trunk Rewrite | 12 puzzles (4 families) | `-0 / 12` | `0.00 ops/min` | **Held** |
| **Track 8E Lossless Subgraph Interface Compression** ([subgraph_compress_8e.py](file:///D:/Antigravity/11_Santa_2026/src/solvers/subgraph_compress_8e.py)) | 12 champions + 10 `S_trunk` | **`6 / 8` (`shared+mult`, `-11` ops) + `scored_0293 -2` (`fo4`)** | **`~10–18 ops/min` (6-core)** | **PROMOTED to full 984-puzzle sweep + `8E ↔ core_reboot` fixed-point cascade!** |

### Why Track 8E + Fixed-Point Synergy Worked Where Full-Rebuild Failed

1. **Exact Lossless Interface Extraction**: Across all `984` non-tiny Phase 7 champions, low-bit subgraphs contained **`4,539`** stepping-stone ops (`|S| - |I(S)|`) below `65,536` and **`10,493`** below `1,048,576`. Extracting any downward-closed subgraph `S` (`c1k..c16m` or `S_trunk = closed({u : fanout(u) >= k})`) together with its exact consumer interface `I(S)` lets us optimize `I(S)` as a compact `10–24`-bit sub-puzzle **without disturbing a single op of `D \ S`**.
2. **Cascading Fixed-Point Synergy (`8E → core_reboot → 8E → core_reboot`)**: Once Track 8E shaved 2–4 stepping-stone ops out of a champion's low-bit constant ladder, running `core_reboot_structured_7b` on the `312` improved structured champions unlocked another **`-66` ops** (`49 / 312`), Round-2 Track 8E on those `49` unlocked **`-26` more ops** in `2.6 min` (`9.8 ops/min`), and Round-3 unlocked **`-6` more ops** — driving multi-round drops up to **`-11` ops on a single already-polished `phase7b_core3` champion**!

---

## 4. Top 15 Single-Puzzle Improvements (Phase 7 → Phase 8)

| Puzzle ID | Family | Phase 7 | Phase 8 | Delta | Final Winning Tag |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `scored_0361` | `shared_dag` | 141 | **130** | **-11** | `phase8e_fp3_r3_core3_ran_s19` |
| `scored_0553` | `shared_dag` | 140 | **132** | **-8** | `phase8e_cpu_c1k(32->31)+c4k(42->40)` |
| `scored_0779` | `shared_dag` | 128 | **120** | **-8** | `phase8e_fp3_r3_core3_che_s7` |
| `scored_0007` | `shared_dag` | 143 | **136** | **-7** | `phase8e_cpu_c1k(31->29)` |
| `scored_0501` | `shared_dag` | 120 | **114** | **-6** | `phase8e_cpu_c1k(28->26)+c256k(43->42)` |
| `scored_0383` | `shared_dag` | 144 | **139** | **-5** | `phase8e_cpu_c4k(43->40)+c256k(63->61)` |
| `scored_0477` | `mixed_dag` | 139 | **134** | **-5** | `phase8e_cpu_c16k(42->41)+fo4(40->39)` |
| `scored_0304` | `shared_dag` | 132 | **127** | **-5** | `phase8e_cpu_c1k+c4k+c64k+c16m` |
| `scored_0068` | `mixed_dag` | 127 | **122** | **-5** | `phase8e_synergy_core2_che_s11` |
| `scored_0675` | `multiplicative_or_dense_dag` | 124 | **119** | **-5** | `phase8e_cpu_c1k(29->28)+c1m(43->42)` |
| `scored_0987` | `mixed_dag` | 124 | **119** | **-5** | `phase8e_cpu_c256k(46->45)` |
| `scored_0888` | `shared_dag` | 123 | **118** | **-5** | `phase8e_fp3_r3_core3_ran_s43` |
| `scored_0102` | `shared_dag` | 121 | **116** | **-5** | `phase8e_fp3_r3_core3_ran_s43` |
| `scored_0128` | `shared_dag` | 113 | **108** | **-5** | `phase8e_cpu_c1k+c4k+c16k` |
| `scored_0176` | `shared_dag` | 112 | **107** | **-5** | `phase8e_fp3_r3_core2_che_s11` |

---

## 5. Honest Assessment of Remaining Gap to Bronze (`137,512` vs `125,288`)

Our remaining gap to the Kaggle Bronze threshold (`125,288`, `8.05 bits/op`) is **`-12,224` ops** (`-12.4` ops/puzzle across `984` non-tiny puzzles). Phase 8's forensic & Gate-0 probes establish with high confidence why local Python / PyTorch (8 GB RTX 4060 Laptop VRAM) single-target MITM has plateaued near `137.5K`:

1. **Linear-Chain vs Full-DAG Entropy Ceiling on `independent` (`48,045` ops, `6.69 bits/op`)**:
   - Any chain step `x_{k+1} = x_k op r_b` over `48` registers carries at most $\log_2(48 \times 3) \approx 7.17\text{ bits/op}$, and our Phase 7–8 score on `independent` (`6.69 bits/op`, `5.83 / 7.28 / 8.84` ops/target on `40b/50b/60b`) sits at **93.3%** of that ceiling.
   - Reaching `4.6 / 5.8 / 7.2` ops/target (`~-9,000` ops on `independent` + `~-3,500` ops on `mixed_dag` random halves → `~125,000`) requires either:
     - **A native C++/CUDA search engine** (currently no `g++`/`cl`/`nvcc` installed locally) capable of materializing or streaming `2^{32}–2^{34}` 3-op states (`S3_full`, `10–50×` larger than our `2^{29}` 2 GB PyTorch table) so `B3 ∩ S3` (`6` ops on `60b`) and `B2 ∩ S3` (`5` ops on `50b`) fire systematically from Q1/Q2 onward; or
     - **A global multi-target non-greedy DAG synthesis paradigm** (e.g., high-throughput native simulated annealing / stochastic DAG rewriting / massive register-pool beam search operating across all 32 targets simultaneously rather than one target at a time).
2. **Next Concrete Step (Phase 9 Path if Pursuing Medals)**:
   - Installing native **MSVC / CUDA Toolkit** (or running on a cloud 24–80 GB GPU with compiled C++/CUDA kernels) to replace the 2 GB PyTorch hash-table bottleneck with fused register-streaming `S3 ∩ B3` / `B4 ∩ S2` kernels and high-throughput global DAG simulated annealing.
