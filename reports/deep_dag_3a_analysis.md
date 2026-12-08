# Santa 2026 - Phase 1 `baseline_v1` Bottleneck Analysis

- **Official Sample Baseline**: 1,490,379 instructions
- **`baseline_v1` Verified Score**: **171,406** instructions (-1,318,973, **-88.50%**, **8.70x** shorter)
- **Trivial Lower Bound** (`sum |targets \ starts|`): 26,898 instructions (current avg overhead above LB: **144.5 ops/puzzle**)

## Remaining Cost Breakdown by Inferred Archetype
| Inferred Archetype | Puzzles | Sample Steps | `baseline_v1` Steps | % of `v1` Cost | Reduction | Avg Ops/Puzzle | Ops / Target-Bit |
|---|---:|---:|---:|---:|---:|---:|---:|
| `independent` | 242 | 478,088 | **62,064** | **36.2%** | -87.0% | 256.5 | 0.193 |
| `mixed_dag` | 332 | 495,000 | **57,805** | **33.7%** | -88.3% | 174.1 | 0.173 |
| `multiplicative_or_dense_dag` | 242 | 278,549 | **28,382** | **16.6%** | -89.8% | 117.3 | 0.149 |
| `shared_dag` | 168 | 238,576 | **23,098** | **13.5%** | -90.3% | 137.5 | 0.142 |
| `tiny` | 16 | 166 | **57** | **0.0%** | -65.7% | 3.6 | 0.422 |

## Top 10 Most Expensive Puzzles in `baseline_v1`
| ID | `v1` Steps | Sample Steps | Inferred Family | Max Bits | #Targets | Winning Strategy |
|---|---:|---:|---|---:|---:|---|
| `scored_0051` | 359 | 2860 | `independent` | 60 | 32 | `multibase_2a:pure_d44_ad_s7` |
| `scored_0183` | 359 | 2873 | `independent` | 60 | 32 | `multibase_2a:pure_d44_ad_s7` |
| `scored_0069` | 356 | 2787 | `independent` | 60 | 32 | `multibase_2a:pure_d44_ad_s7` |
| `scored_0218` | 356 | 2837 | `independent` | 60 | 32 | `multibase_2a:pure_d44_ad_s7` |
| `scored_0405` | 356 | 2718 | `independent` | 60 | 31 | `multibase_2a:pure_d44_ad_s7` |
| `scored_0729` | 355 | 2849 | `independent` | 60 | 32 | `multibase_2a:pure_d44_ad_s7` |
| `scored_0774` | 355 | 2845 | `independent` | 60 | 32 | `multibase_2a:pure_d44_ad_s7` |
| `scored_0269` | 354 | 2818 | `independent` | 60 | 32 | `multibase_2a:pure_d44_ad_s7` |
| `scored_0744` | 353 | 2810 | `independent` | 60 | 32 | `multibase_2a:pure_d44_ad_s7` |
| `scored_0450` | 351 | 2816 | `independent` | 60 | 32 | `multibase_2a:pure_d45_s19` |
