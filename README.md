# Santa 2026 — Register-Constrained Arithmetic DAG & CUDA SLP Optimizer

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![CUDA](https://img.shields.io/badge/CUDA-sm__89%20Ada%20NVRTC-76B900?logo=nvidia&logoColor=white)](benchmarks/cuda_sm89_kernels.py)
[![Tests](https://img.shields.io/badge/Unit%20Tests-102%2F102%20Passing-brightgreen)](tests/)
[![Verified](https://img.shields.io/badge/Scored%20Puzzles-1000%2F1000%20Valid-blue)](src/verifier.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **High-performance solver & native CUDA `sm_89` research suite for the Kaggle *Santa 2026 — The Elf Calculator* register-constrained Straight-Line Program (SLP) synthesis problem.**
> Reduced total verified instruction count across all **1,000 scored puzzles** by **90.8%** (**`1,490,379 → 137,512`**, `7.334 bits/op`, `1000/1000 Valid`, zero regressions) on a single consumer laptop (**RTX 4060 Laptop 8 GB VRAM + 16 GB RAM**), culminating in zero-install native Ada Lovelace (`sm_89`) CUDA C++ kernels reaching **`38.3B probes/s`**.

---

## 1. Problem Formulation

Each puzzle specifies a small set of `starting_values`, up to `32` distinct positive integer `targets` (up to `60`-bit, $\le 4 \times 10^{18}$), a `value_limit`, and **`48` hardware registers**. A valid program is a sequence of 4-tuple instructions `["op", i, j, d]` with:
- `op ∈ {"+", "-", "*", "/"}` (exact integer division `a % b == 0` required for `/`);
- intermediate result bounds `1 <= res <= value_limit`;
- transient target satisfaction (a target is satisfied the moment it is produced and its register may subsequently be overwritten);
- hard limits of `<= 4,096` instructions and `<= 128 KiB` UTF-8 JSON per puzzle.

The objective is to minimize the **total instruction count** across all 1,000 puzzles.

---

## 2. Verified Score Progression (1,000 / 1,000 Valid)

Every milestone below was independently audited with [`src/verifier.py`](src/verifier.py) (`1000/1000 Valid`, strictly monotonic `SolutionStore` gating, `0` puzzle-level regressions):

| Phase | Core Algorithmic Upgrade | Verified Total Ops | Step Delta | Cumulative Reduction | Max Steps | Avg Bits / Op |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Baseline | Official `sample_submission.csv` | 1,490,379 | — | — | 3,980 | 0.68 |
| Phase 1 | A* (`tiny`) + base-chain baseline ([`baseline_v1.py`](src/solvers/baseline_v1.py)) | 256,593 | -1,233,786 | -82.78% | 482 | 3.93 |
| Phase 2A | Multi-base beam planner ([`multibase_2a.py`](src/solvers/multibase_2a.py)) | 194,649 | -61,944 | -86.94% | 369 | 5.18 |
| Phase 2B | Shared SSA DAG + CSE ([`dag_2b.py`](src/solvers/dag_2b.py), [`ssa_dag.py`](src/solvers/ssa_dag.py)) | 183,143 | -11,506 | -87.71% | 369 | 5.51 |
| Phase 3A | Deep DAG multi-target LNS ([`deep_dag_3a.py`](src/solvers/deep_dag_3a.py)) | 171,406 | -11,737 | -88.50% | 368 | 5.88 |
| Phase 3B | Numba AVX2 gated unified-$S$ MITM ([`numba_gated_3b.py`](src/solvers/numba_gated_3b.py)) | 153,982 | -17,424 | -89.67% | 324 | 6.55 |
| Phase 4A | Backward beam MITM + Bloom filters ([`beam_mitm_4a.py`](src/solvers/beam_mitm_4a.py)) | 150,582 | -3,400 | -89.90% | 291 | 6.70 |
| Phase 4BC | Hybrid DAG + multi-target ruin-recreate ([`hybrid_dag_4bc.py`](src/solvers/hybrid_dag_4bc.py)) | 147,601 | -2,981 | -90.10% | 291 | 6.83 |
| Phase 5 | Structured CF-backbone DAG + GPU $S_3$ LNS ([`struct_dag_5a.py`](src/solvers/struct_dag_5a.py), [`gpu_s3_lns_5b.py`](src/solvers/gpu_s3_lns_5b.py)) | 141,670 | -5,931 | -90.49% | 289 | 7.12 |
| Phase 6 | GPU Super-Oracle (`B1..B4_div`, `FacMITM`) + smooth multiplicative mining ([`gpu_b3_mitm_6a.py`](src/solvers/gpu_b3_mitm_6a.py), [`mult_dag_6d.py`](src/solvers/mult_dag_6d.py)) | 140,261 | -1,409 | -90.59% | 286 | 7.19 |
| Phase 7 | Factor-lattice Steiner-DAG, Joint Front-End Beam & Core-Reboot, GPU Q1 Rebuild & Min-Peak Scheduler ([`factor_steiner_7a.py`](src/solvers/factor_steiner_7a.py), [`joint_frontend_7b.py`](src/solvers/joint_frontend_7b.py), [`joint_gpu_mitm_7c.py`](src/solvers/joint_gpu_mitm_7c.py)) | 138,160 | -2,101 | -90.73% | 285 | 7.30 |
| **Phase 8** | **Exact Lossless Subgraph Interface Compression (`8E`) $\leftrightarrow$ Core-Reboot Fixed-Point Cascade** ([`subgraph_compress_8e.py`](src/solvers/subgraph_compress_8e.py)) | **137,512** | **-648** | **-90.77%** | **285** | **7.334** |

### Per-Family Breakdown (Final Phase 8: `137,512` ops)

| Inferred Family | Puzzles | Phase 8 Ops | Avg Ops / Puzzle | Information Density | Dominant Solver Tracks |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `shared_dag` | 168 | 18,603 | 110.7 | **8.719 bits/op** | `8E` Subgraph Compress, `7B` Core-Reboot, `5A` CF-Backbone |
| `multiplicative_or_dense_dag` | 242 | 23,773 | 98.2 | **7.989 bits/op** | `8E` Subgraph Compress, `7B` Core-Reboot, `7A` Factor Steiner, `6D` Smooth Hubs |
| `mixed_dag` | 332 | 47,034 | 141.7 | **7.119 bits/op** | `8E` CPU/GPU, `7C` Tail-Peel & Large-Block Rebuild, `7B` Core-Reboot |
| `independent` | 242 | 48,045 | 198.5 | **6.691 bits/op** | `6A` GPU MITM, `7C` Unzip / Warm-Swap, `8E` GPU Sub-Cone, `6B` Cone-LNS |
| `tiny` | 16 | 57 | 3.6 | 2.193 bits/op | Exact A* Optimal |
| **Total** | **1,000** | **137,512** | **137.5** | **7.334 bits/op** | **1000 / 1000 Valid · Max Bytes `4,111 / 131,072`** |

---

## 3. System Architecture

```mermaid
flowchart LR
    A["Puzzle EDA Classifier<br/>src/eda.py"] --> B{"Family?"}
    B -->|"tiny (16)"| C["Exact A* Optimal<br/>baseline_v1.py"]
    B -->|"shared / mult / mixed"| D["Algebraic Backbone & Factor-Steiner Mining<br/>struct_dag_5a · mult_dag_6d · factor_steiner_7a"]
    D --> E["Joint Front-End Beam & Core-Reboot<br/>joint_frontend_7b.py"]
    B -->|"independent / mixed tail"| F["GPU Exhaustive MITM & Large-Block Q1 Rebuild<br/>gpu_b3_mitm_6a · joint_gpu_mitm_7c"]
    E --> G["SSA Min-Peak Register Scheduler (peak <= 48)<br/>ssa_dag.py · reorder_dag_min_peak"]
    F --> G
    G --> H["Lossless Subgraph Interface Compression (8E)<br/>c1k..c16m + fo4/3/2 <-> Core-Reboot Fixed-Point"]
    H --> I["Strict Independent Verifier & Monotonic Store<br/>verifier.py · store.py"]
    G -.->|"Native sm_89 CUDA R&D"| J["NVRTC CUDA C++ Kernels<br/>16MB L2 Bloom + 4GB Partitioned S3_FULL + S3+-S3"]
```

---

## 4. Key Algorithmic & Systems Highlights

### 4.1 Unlimited-Register SSA DAG + Exact 48-Register Min-Peak Compilation
- Separates arithmetic synthesis from register allocation via an exact value-CSE SSA DAG ([`src/solvers/ssa_dag.py`](src/solvers/ssa_dag.py)).
- Multi-trial Sethi-Ullman / priority-randomized topological list scheduling (`reorder_dag_min_peak` in [`src/solvers/joint_gpu_mitm_7c.py`](src/solvers/joint_gpu_mitm_7c.py)) minimizes `(peak_live, total_live_span)` so historical intermediates remain revivable under an exact `exact_new_peak <= 48` lane guard.

### 4.2 Algebraic Backbone Recovery & Factor-Lattice Steiner Trees (Structured Families)
- Recovers hidden shared backbones in `shared_dag` and `multiplicative` puzzles via all-convergent continued fractions, shifted pairwise/3-way GCD mining, smooth-factor lattice coherence, and target-rooted / 2-hop quotient hubs ([`struct_dag_5a.py`](src/solvers/struct_dag_5a.py), [`mult_dag_6d.py`](src/solvers/mult_dag_6d.py), [`factor_steiner_7a.py`](src/solvers/factor_steiner_7a.py), [`joint_frontend_7b.py`](src/solvers/joint_frontend_7b.py)).
- **Shared-Core Reboot (`core_reboot_structured_7b`)** preserves proven `fanout >= 2..3` shared skeletons while stripping single-use `fanout == 1` leaves for joint re-synthesis (up to `-17` ops on a single puzzle, e.g. `scored_0219: 136 → 119`).

### 4.3 Exact Lossless Subgraph Interface Compression (Track 8E)
- Across 984 champions, low-bit subgraphs (`<= 2^16`, `<= 2^20`) contained over `10,000` stepping-stone ops built piecemeal during greedy passes.
- [`src/solvers/subgraph_compress_8e.py`](src/solvers/subgraph_compress_8e.py) extracts any downward-closed subgraph $S$ (by value cutoff `c1k..c16m` or shared trunk `fo4/3/2`) together with its exact consumer interface $I(S)$, solves $I(S)$ as a compact sub-puzzle, and losslessly splices strictly smaller sub-DAGs back under $D \setminus S$.
- Alternating `8E ↔ core_reboot` in a fixed-point cascade achieved **`-648` net ops** (`346/984` puzzles improved, up to `-11` ops on `scored_0361: 141 → 130`).

### 4.4 Zero-Install Native `sm_89` CUDA C++ Kernels (via NVRTC)
To overcome PyTorch's temporary VRAM overhead and kernel-launch latency on 8 GB VRAM, [`benchmarks/cuda_sm89_kernels.py`](benchmarks/cuda_sm89_kernels.py) compiles custom Ada Lovelace (`compute_89`) CUDA C++ directly at runtime via PyTorch's bundled `nvrtc64_120_0.dll` + driver `nvcuda.dll` (`cuModuleLoadData` / `cuLaunchKernel`) onto raw CUDA tensor pointers:
- **16 MB L2-Resident 2-Hash Bloom Filter (`2^27` bits)**: fits completely inside the RTX 4060's 24 MB L2 cache, streaming `B1 ± S2 ∩ S2` at **`25–38.3 BILLION` 64-bit probes/sec** (`~1,000×` faster than PyTorch tensor broadcasts).
- **4.0 GB Hash-Partitioned 100%-Lossless `S3_FULL` (`2^30` slots)**: partitions 64-bit `mix64` hashes in registers (`(h >> 60) & part_mask`) so billions of 3-op states are scanned with zero evictions and zero temp VRAM, amortized across all 32 targets simultaneously.
- **Per-Cost Isolated Hit Buffers + `atomicMin` Early Pruning**: prevents higher-cost hits from overflowing cheaper hit slots.
- **Zero-VRAM Streaming `S3 ± S3` (`7`-op `60b`) & `MaxCluster` Ruin-and-Recreate**: verified read-only improvements on live Phase 8 champions (`scored_0036 50b: 236 → 229 (-7)` in 84.6s single-seed; `scored_0765 40b: 185 → 183 (-2)`; `scored_0218 60b: 285 → 283 (-2)` via `MaxCluster K=6`).

---

## 5. Scientific Rigor: Gate-0 Falsification & Information-Theoretic Diagnosis

Rather than running blind multi-day sweeps, every new paradigm was gated through read-only **Gate-0 ROI benchmarks** against live champions (documented in [`reports/phase_8_analysis.md`](reports/phase_8_analysis.md)):

- **Falsified / Saturated Hypotheses**: isolated single-target `T ± S2 ∩ (S2, S3)` on frozen champions (`0/16`), continued-fraction pair-hub synthesis (`7.0/t` on 40b vs `5.8/t`), single-op `fo=1` algebraic re-association (`0/48`), naive Q1-only `WarmUnzip` (`ripFirst12` frees only `1.42–2.33` ops/target vs `MaxCluster`'s `6.5–8.0` ops/target).
- **Why Single-Target MITM Plateaus Near `135–137K`**: any $k$-op single-target tree (`fanout = 1` internal nodes) over $R = 48$ live registers carries at most $(k+1)\log_2 R + k\log_2 3.5 \approx 7.4k + 5.6$ bits, imposing a hard ceiling around `~5.0 / 6.2 / 7.5` ops/target on random `40b / 50b / 60b` targets. Surpassing `~125K` (`>8.05 bits/op`) requires either global non-greedy multi-target DAG rewriting (attacking the `54,762` single-use `fo=1` nodes and `~62K` frozen shared trunk ops simultaneously) or `48–80 GB` GPU `S4`-scale search.

---

## 6. Quick Start & Verification

### Installation
```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS:        source .venv/bin/activate
pip install -r requirements.txt
```

### Run Full Unit Test Suite (`102 / 102` Tests, No Kaggle Data Required)
```bash
python -m unittest discover -s tests -v
```

### Run Standalone Native `sm_89` CUDA C++ Micro-Benchmark (RTX / CUDA GPU)
```bash
python benchmarks/cuda_sm89_kernels.py --self-test
```

### Verify a Submission Against Kaggle Competition Data
Download `puzzles.csv` from the Kaggle *Santa 2026 — The Elf Calculator* competition into `data/puzzles.csv`, then run the independent verifier:
```bash
python -m src.verifier --puzzles data/puzzles.csv --submission submissions/phase_8.csv
```

---

## 7. Repository Structure

```text
.
├── benchmarks/
│   └── cuda_sm89_kernels.py     # Standalone native NVRTC sm_89 CUDA C++ kernels & throughput bench
├── reports/                     # Detailed per-phase empirical analysis reports (Phase 0 -> Phase 8)
├── src/
│   ├── eda.py                   # First-principles puzzle feature extractor & family classifier
│   ├── models.py                # Strict Puzzle / Instruction schemas & compact JSON serialization
│   ├── store.py                 # Verifier-gated monotonic SolutionStore with file locking
│   ├── verifier.py              # Independent zero-trust competition rule verifier
│   └── solvers/
│       ├── ssa_dag.py           # Unlimited-register SSA DAG with value-based CSE
│       ├── baseline_v1.py       # Phase 1: exact A* (tiny) & base-chain baseline
│       ├── multibase_2a.py      # Phase 2A: multi-base beam planner
│       ├── dag_2b.py            # Phase 2B: shared SSA dictionary & factor splits
│       ├── deep_dag_3a.py       # Phase 3A: deep DAG LNS
│       ├── numba_gated_3b.py    # Phase 3B: Numba JIT unified-S MITM & SSA compiler
│       ├── beam_mitm_4a.py      # Phase 4A: backward beam MITM + Bloom acceleration
│       ├── hybrid_dag_4bc.py    # Phase 4BC: hybrid DAG & ruin-and-recreate
│       ├── struct_dag_5a.py     # Phase 5A: CF-convergent rational backbone & structured DAG
│       ├── gpu_s3_lns_5b.py     # Phase 5B: GPU S3 trunk & cluster LNS
│       ├── gpu_b3_mitm_6a.py    # Phase 6A/6B: GPU Super-Oracle MITM, Tail-Peel & Cone-LNS
│       ├── struct_polisher_6c.py# Phase 6C: structured polisher
│       ├── mult_dag_6d.py       # Phase 6D: smooth-factor multiplicative & relaxed hubs
│       ├── factor_steiner_7a.py # Phase 7A: prime-power factor-lattice Steiner-DAG
│       ├── joint_frontend_7b.py # Phase 7B: joint front-end beam & Shared-Core Reboot
│       ├── joint_gpu_mitm_7c.py # Phase 7C: Min-Peak scheduler, synergy lookahead & Q1 rebuild
│       ├── factored_struct_8a.py# Phase 8A: factored inner-split algebraic mining
│       ├── mult_ratio_8b.py     # Phase 8B: shifted target-ratio graph & fast smooth factorizer
│       ├── gpu_muladd_8c.py     # Phase 8C: multi-scale dictionary & GPU MulAdd search
│       └── subgraph_compress_8e.py # Phase 8E: exact lossless subgraph interface compression
└── tests/                       # 102 unit & integration tests (Phase 0 -> Phase 8, CPU + CUDA)
```

---

## License

Released under the [MIT License](LICENSE).
