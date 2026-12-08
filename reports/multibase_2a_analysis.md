# Santa 2026 - Phase 1 `baseline_v1` Bottleneck Analysis

- **Official Sample Baseline**: 1,490,379 instructions
- **`baseline_v1` Verified Score**: **194,649** instructions (-1,295,730, **-86.94%**, **7.66x** shorter)
- **Trivial Lower Bound** (`sum |targets \ starts|`): 26,898 instructions (current avg overhead above LB: **167.8 ops/puzzle**)

## Remaining Cost Breakdown by Inferred Archetype
| Inferred Archetype | Puzzles | Sample Steps | `baseline_v1` Steps | % of `v1` Cost | Reduction | Avg Ops/Puzzle | Ops / Target-Bit |
|---|---:|---:|---:|---:|---:|---:|---:|
| `mixed_dag` | 332 | 495,000 | **66,134** | **34.0%** | -86.6% | 199.2 | 0.198 |
| `independent` | 242 | 478,088 | **62,064** | **31.9%** | -87.0% | 256.5 | 0.193 |
| `multiplicative_or_dense_dag` | 242 | 278,549 | **36,102** | **18.5%** | -87.0% | 149.2 | 0.190 |
| `shared_dag` | 168 | 238,576 | **30,292** | **15.6%** | -87.3% | 180.3 | 0.187 |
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
