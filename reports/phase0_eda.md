# Santa 2026 - Phase 0 First-Principles EDA Report

## 1. Raw Data Schema, Boundary Rules & Sample Baseline Verification
- **`puzzles.csv`**: 1000 rows, columns `['id', 'starting_values', 'targets', 'value_limit', 'registers']`, UTF-8 BOM=`False`, all `registers == 48`, unique strictly-ascending `starting_values`/`targets` (`dup_starts=0`, `dup_targets=0`, `unsorted_starts=0`, `unsorted_targets=0`), exact `value_limit == max(targets)` on 2 puzzle(s).
- **`practice_puzzles.csv`**: 200 rows, columns `['id', 'starting_values', 'targets', 'value_limit', 'registers', 'family', 'design_tier', 'lower_bound']`, `registers` in `[48]`, exact `value_limit == max(targets)` on 3 puzzle(s).
- **`sample_submission.csv` exact format & execution**: 1000 rows, columns `['id', 'program']`, exact ID order match=`True`, compact JSON without spaces on all rows=`True`, instruction schema `["op", i, j, d] with op in {"+", "-", "*", "/"}`, ops used in sample=`['*', '+', '/']`.
- **Verified execution semantics from `sample_submission.csv`**: read-before-write source overwrite (`d == i` or `d == j`) occurs in **1,462,481/1,490,379** instructions; transient target satisfaction (targets overwritten before program end) occurs in **996/1000** puzzles.
- **Verified boundary rule (`starting_values` ∩ `targets`)**: `4` scored puzzles have overlap (`scored_0348` ([1]), `scored_0597` ([3]), `scored_0798` ([15]), `scored_0931` ([5])); `sample_submission.csv` **never re-produces** the overlapping target in **3/4** of them (`scored_0597`, `scored_0798`, `scored_0931`). On `practice_puzzles.csv` (`6` overlap puzzles), `lower_bound == |targets \ starts|` holds on **200/200** puzzles (vs `|targets|` on 194/200). -> **targets already present in `starting_values` are satisfied at step 0** (`starting_values_satisfy_targets=True`).
- **`sample_submission.csv` exact score**: **1,490,379** instructions (1000/1000 valid, max 2873 ops, max 34,477 bytes).
- **Trivial instruction lower bound** (`sum |targets \ starts|`): **26,898** instructions; **total target bit-length** (`sum bit_length(t)`): 1,008,549 bits (`sample_submission` = **1.478 ops/bit**).
- **`value_limit / max(targets)` headroom**: min=1.0000, p10=1.024, median=2.236, max=5.000 (`<=1.05`: 126 puzzles, `<=1.20`: 215 puzzles, `<=2.00`: 437 puzzles).

## 2. Starting-Value Structure & Target-Count Distribution vs 48 Registers
- **Starting-value count (`|starts|`)**: min=1, median=3, max=8; distribution `{'1': 39, '2': 226, '3': 236, '4': 246, '5': 197, '6': 48, '7': 7, '8': 1}`.
- **Starting-value magnitudes**: `min_start` in [1, 1952] (median=9); `max_start` in [1, 1998] (median=30); only **4/1000** puzzles already contain `1` in `starting_values`.
- **Bimodal `max_start` separation**: `max_start <= 34`: **758** puzzles (range `[1, 34]`); `35..79`: **0** puzzles; `max_start >= 80`: **242** puzzles (range `[156, 1998]`) (1-to-1 with `independent`).
- **Target count (`|targets|`) vs 48 registers**: min=1, p10=11, median=30, p90=32, max=32; buckets: `1-4 (tiny)`=16, `5-18 (medium)`=134, `19-27 (mid-large)`=0, `28-32 (large)`=850.
- **Register headroom (`|starts| + |targets|` vs `registers`)**: min=2, median=33, max=38 -> **1000/1000** puzzles fit ALL starts and ALL targets simultaneously with **at least 10 spare registers**.

## 3. Number-Theoretic & Inter-Target Structure (`puzzles.csv`)
| Structural Feature | Puzzles (>0 or >=0.5) | Total / Extra | Median | p90 | Max |
|---|---:|---:|---:|---:|---:|
| `smooth200_bits_frac` (primes <= 199 bit share) | 100 (`>=0.50`) | 19 (`>=0.90`) | 0.2529 | 0.4978 | 1.0000 |
| `div_by_start_frac` (targets div by start > 1) | 222 (`>=0.50`) | 2 (`==1.00`) | 0.2857 | 0.6250 | 1.0000 |
| `exact_div_pairs` (`t_j % t_i == 0`) | 46 | 62 pairs | 0 | 0 | 4 |
| `high_gcd_pairs` (`gcd > 1000`, `gcd^2 >= a`) | 276 | 617 pairs | 0 | 2 | 15 |
| `close_diff_adj` (adjacent close targets) | 723 | 2,382 pairs | 1.5 | 6 | 19 |
| `near_mult_pairs` (`t_j ≈ q * t_i`, `2 <= q <= 2000`) | 838 | 20,461 pairs | 7 | 42 | 275 |
| `perfect_power_targets` (`t = r^k`, `k >= 2`) | 48 | 52 targets | 0 | 0 | 2 |

## 4. Inferred Puzzle Families on 1,000 Scored Puzzles
| Inferred Archetype | Puzzles | Sample Steps | % of Total Cost | Median Steps | Med Max Bits | Med Max Start | Med Near-Mult | Med Close-Diff | Med Smooth200 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mixed_dag` | 332 | 495,000 | 33.2% | 1556 | 49 | 27 | 4 | 1 | 0.250 |
| `independent` | 242 | 478,088 | 32.1% | 2099.5 | 50 | 1569 | 0 | 0 | 0.153 |
| `multiplicative_or_dense_dag` | 242 | 278,549 | 18.7% | 1078.5 | 40.5 | 28 | 36 | 4 | 0.389 |
| `shared_dag` | 168 | 238,576 | 16.0% | 1483 | 49.5 | 28 | 13 | 3 | 0.285 |
| `tiny` | 16 | 166 | 0.0% | 10 | 4 | 6.5 | 2 | 2 | 1.000 |

### Calibration Against Ground-Truth `practice_puzzles.csv` Families
| True Family | independent | mixed_dag | multiplicative_or_dense_dag | shared_dag | tiny |
|---|---:|---:|---:|---:|---:|
| `independent` | 45 | 0 | 0 | 0 | 0 |
| `mixed` | 0 | 45 | 0 | 3 | 0 |
| `multiplicative` | 0 | 9 | 28 | 3 | 0 |
| `shared` | 0 | 9 | 19 | 23 | 0 |
| `tiny` | 0 | 0 | 0 | 0 | 16 |

## 5. Target Bit-Length Cost Breakdown (`puzzles.csv`)
| Max Target Bits | Puzzles | Sample Steps | % of Total Cost |
|---|---:|---:|---:|
| `01_tiny(<=10b)` | 16 | 166 | 0.01% |
| `02_small(11-25b)` | 80 | 18,664 | 1.25% |
| `03_medium(26-40b)` | 267 | 305,863 | 20.52% |
| `04_large(41-52b)` | 346 | 559,569 | 37.55% |
| `05_xlarge(53-60b)` | 291 | 606,117 | 40.67% |

## 6. `value_limit` Distribution (`puzzles.csv`)
- `<=1e2`: 16 puzzles
- `(1e2, 1e6]`: 16 puzzles
- `(1e6, 1e10]`: 136 puzzles
- `(1e10, 1e14]`: 298 puzzles
- `(1e14, 1e18]`: 534 puzzles

## 7. Top 10 Most Expensive Puzzles in `sample_submission.csv`
| ID | Sample Steps | Inferred Family | #Starts | Max Start | #Targets | Max Bits | log10 Span | Headroom |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `scored_0183` | 2873 | `independent` | 1 | 1569 | 32 | 60 | 1.0 | 1.001 |
| `scored_0051` | 2860 | `independent` | 2 | 1711 | 32 | 60 | 0.73 | 1.007 |
| `scored_0729` | 2849 | `independent` | 2 | 912 | 32 | 60 | 0.9 | 1.034 |
| `scored_0774` | 2845 | `independent` | 3 | 1592 | 32 | 60 | 0.97 | 1.006 |
| `scored_0255` | 2839 | `independent` | 5 | 1998 | 32 | 60 | 0.76 | 1.001 |
| `scored_0218` | 2837 | `independent` | 1 | 252 | 32 | 60 | 0.91 | 1.006 |
| `scored_0269` | 2818 | `independent` | 3 | 1710 | 32 | 60 | 0.87 | 1.007 |
| `scored_0450` | 2816 | `independent` | 5 | 1120 | 32 | 60 | 0.86 | 1.056 |
| `scored_0321` | 2810 | `independent` | 4 | 1519 | 32 | 60 | 0.87 | 1.019 |
| `scored_0744` | 2810 | `independent` | 3 | 1482 | 32 | 60 | 0.85 | 1.001 |
