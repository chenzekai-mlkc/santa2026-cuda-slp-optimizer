# Santa 2026 - Phase 1 `baseline_v1` Bottleneck Analysis

- **Official Sample Baseline**: 1,490,379 instructions
- **`baseline_v1` Verified Score**: **256,593** instructions (-1,233,786, **-82.78%**, **5.81x** shorter)
- **Trivial Lower Bound** (`sum |targets \ starts|`): 26,898 instructions (current avg overhead above LB: **229.7 ops/puzzle**)

## Remaining Cost Breakdown by Inferred Archetype
| Inferred Archetype | Puzzles | Sample Steps | `baseline_v1` Steps | % of `v1` Cost | Reduction | Avg Ops/Puzzle | Ops / Target-Bit |
|---|---:|---:|---:|---:|---:|---:|---:|
| `mixed_dag` | 332 | 495,000 | **88,322** | **34.4%** | -82.2% | 266.0 | 0.264 |
| `independent` | 242 | 478,088 | **85,881** | **33.5%** | -82.0% | 354.9 | 0.267 |
| `multiplicative_or_dense_dag` | 242 | 278,549 | **43,731** | **17.0%** | -84.3% | 180.7 | 0.230 |
| `shared_dag` | 168 | 238,576 | **38,602** | **15.0%** | -83.8% | 229.8 | 0.238 |
| `tiny` | 16 | 166 | **57** | **0.0%** | -65.7% | 3.6 | 0.422 |

## Top 10 Most Expensive Puzzles in `baseline_v1`
| ID | `v1` Steps | Sample Steps | Inferred Family | Max Bits | #Targets | Winning Strategy |
|---|---:|---:|---|---:|---:|---|
| `scored_0729` | 505 | 2849 | `independent` | 60 | 32 | `baseline_v1:delta_wnaf_m63_k10` |
| `scored_0218` | 504 | 2837 | `independent` | 60 | 32 | `baseline_v1:delta_wnaf_m63_k10` |
| `scored_0183` | 501 | 2873 | `independent` | 60 | 32 | `baseline_v1:delta_wnaf_m63_k10` |
| `scored_0774` | 500 | 2845 | `independent` | 60 | 32 | `baseline_v1:delta_wnaf_m63_k10` |
| `scored_0255` | 498 | 2839 | `independent` | 60 | 32 | `baseline_v1:delta_wnaf_m63_k10` |
| `scored_0450` | 498 | 2816 | `independent` | 60 | 32 | `baseline_v1:delta_wnaf_m63_k10` |
| `scored_0051` | 497 | 2860 | `independent` | 60 | 32 | `baseline_v1:delta_wnaf_m63_k10` |
| `scored_0744` | 497 | 2810 | `independent` | 60 | 32 | `baseline_v1:delta_wnaf_m63_k10` |
| `scored_0129` | 496 | 2794 | `independent` | 60 | 32 | `baseline_v1:delta_wnaf_m63_k10` |
| `scored_0069` | 495 | 2787 | `independent` | 60 | 32 | `baseline_v1:delta_wnaf_m63_k10` |
