# Single-instance costs at the target input sizes

30 fresh target-size rows, 6 archived target-size rows and 11 projections. The table includes component timers. Only complete openings with comparable claims support a speed comparison.

| Implementation | Input | Workers | Commit (s) | Open (s) | Prover (s) | Proof (MiB) | Verify (ms) | Evidence |
|:--|:--|--:|--:|--:|--:|--:|--:|:--|
| **Mersenne-127 multilinear commitments** | | | | | | | | |
| **QAFold (t = 64)** | M127 | 32 | 8.20 | 4.46 | 12.67 | 4.78 | 11.32 | run |
| Ligero-QA, fused | M127 | 32 | 8.49 | 0.378 | 8.88 | 22.83 | 66.01 | run |
| Ligero-QA, owned input | M127 | 32 | 11.96 | 0.356 | 12.31 | 22.83 | 32.92 | run |
| Ligero-QA, buffered | M127 | 32 | 20.69 | 0.339 | 21.03 | 22.83 | 35.25 | run |
| Ligero-QA, BLAKE2s | M127 | 32 | 22.41 | 0.339 | 22.75 | 22.83 | 40.46 | run |
| Brakedown | M127 | 32 | 65.71 | 0.433 | 66.13 | 60.57 | 429.24 | run |
| Quasar | M127 | 32 | 16.63 | 56.89 | 73.52 | 9.94 | 134.49 | run |
| Quasar, cached | M127 | 32 | 16.64 | 15.60 | 32.03 | 9.94 | 132.53 | run |
| BaseFold-RS | M127 | 32 | 308.35 | 206.72 | 513.52 | 21.05 | 42.68 | run |
| HyperFold-QA | M127 | 32 | 14.49 | 41.60 | 56.10 | 1.23 | 8.62 | run |
| HyperFold-QA, BEEP | M127 | 32 | 14.94 | 53.00 | 67.92 | 0.867 | 6.60 | run |
| HyperFold-RS | M127 | 32 | 18.21 | 41.58 | 59.82 | 1.16 | 7.97 | run |
| HyperFold-RS, BEEP | M127 | 32 | 18.66 | 52.44 | 71.13 | 0.816 | 6.31 | run |
| Gust-QA, inflated | M127 | 32 | — | — | ≈367 | ≈0.376 | ≈10.7 | 24–28 → 30 |
| Gust-QA, fixed | M127 | 32 | — | — | ≈45.4 | ≈0.785 | ≈6.17 | 24–28 → 30 |
| BrakingBase | M127 | 32 | — | — | ≈1710 | ≈18.1 | ≈63.0 | 22–26 → 30 |
| **Binary multilinear commitments at equal payload** | | | | | | | | |
| **SPINFold** | bits | 32 | 3.24 | 6.36 | 9.59 | 8.73 | 67.60 | run |
| Flock | bits | 32 | 9.03 | 18.74 | 27.75 | 0.666 | 5.18 | run |
| Binius TensorPCS | bits | 32 | 96.84 | 180.87 | 276.49 | 152.04 | 4208.18 | run |
| Boolean WHIR | bits | 32 | 6.13 | 18.33 | 24.49 | 0.367 | 3.73 | run |
| FRI-Binius (94 bits) | bits | 32 | 21.24 | 43.78 | 64.96 | 1.91 | 9.40 | run |
| SPIN-Brakedown, IMT | bits | 32 | 3.52 | 1.14 | 4.65 | 136.13 | 93.11 | run |
| SPIN-Brakedown, Turbo | bits | 32 | 2.66 | 1.15 | 3.81 | 136.07 | 90.78 | run |
| Castor | B128 | 32 | 4.48 | 2.93 | 7.41 | 0.493 | 1.19 | run |
| Binary HyperFold | B128 | 32 | 41.94 | 6.42 | 48.39 | 4.72 | 19.61 | run |
| Gust Add-RS, inflated | B128 | 32 | — | — | ≈59.5 | ≈0.434 | ≈15.1 | 24–28 → 30 |
| Gust Add-RS, fixed | B128 | 32 | — | — | ≈34.6 | ≈0.616 | ≈6.30 | 24–28 → 30 |
| **Other fields, representations and assumptions** | | | | | | | | |
| BitZ | bits | 32 | — | — | ≈116 | ≈0.760 | ≈763 | 31–35 → 37 |
| LaBinius, clear | B162 | 1 | — | — | ≈109 | ≈27.0 | ≈125 | 20–24 → 29.66 |
| LaBinius, bit dropping | B162 | 1 | — | — | ≈78.1 | ≈23.6 | ≈135 | 20–24 → 29.66 |
| Sift, rate 1/2 | Gold | 32 | 15.81 | 114.77 | 130.58 | 0.209 | 0.669 | run |
| Sift, rate 1/4 | Gold | 32 | 21.97 | 95.67 | 117.64 | 0.156 | 0.576 | run |
| DeepFold | Gold | 1 | — | — | ≈1680 | ≈0.895 | ≈6.52 | 24–28 → 30 |
| WHIR | F192 | 32 | 117.71 | 134.78 | 252.73 | 0.287 | 3.03 | archive |
| Zeromorph-FRI | FFT128 | 32 | — | — | ≈4290 | ≈2.61 | ≈6.71 | 22–26 → 30 |
| **Different claims, accumulation and partial workflows** | | | | | | | | |
| ReedWeave-UB¹ | Gold | 32 | 32.44 | 8.92 | 41.36 | 1.62 | 5.89 | run |
| ReedWeave-JB¹ | Gold | 32 | 35.94 | 9.52 | 45.73 | 1.16 | 4.20 | run |
| Ligerito, encoding | B128 | 32 | — | — | 97.35 | 0.627 | 42.06 | run |
| Binius64, trace¹ | bits | 32 | 36.07 | 30.26 | 66.23 | 0.749 | 2.90 | run |
| FACS-Brakedown (with Decide) | M127 | 32 | 80.84 | 838.40 | 919.24 | 6010.61 | 86774.30 | archive (1) |
| FACS-QA (with Decide) | M127 | 32 | 59.47 | 639.10 | 698.57 | 196.19 | 63822.54 | archive |
| TensorSwitch-Brakedown² | M127 | 32 | 296.69 | 17.24 | 313.93 | 17.57 | 70.20 | archive |
| TensorSwitch-QA² | M127 | 32 | 175.51 | 17.27 | 192.71 | 0.336 | 1.38 | archive |
| Bolt-max | B32 | 32 | 8.74 | — | — | — | — | run |
| Bolt-min | B32 | 32 | 14.42 | — | — | — | — | run |
| Lightning² | U64 | 32 | 27.98 | 2.96 | 30.93 | 739.07 | 4687.00 | archive |
| Blaze64² | W64 | 32 | — | — | ≈747 | ≈24.2 | — | 24–28 → 31 |

**Notes.** Each measured column is the median of three trials unless marked (1). Where the API separates phases, we add Commit and Open within each trial before taking the median. Reusable setup and any separately supplied evaluation are excluded. The medians of two columns need not sum to the median of their total. A dash means unavailable or outside the timer. A run is fresh. An archive entry comes from an earlier experiment on this host.

- **Equal input volume.** 2³⁰ M127 elements of 16 bytes, 2³⁷ packed Boolean coefficients, 2³² binary 32-bit symbols and 2³⁰ binary 128-bit symbols each occupy 16,384 MiB before encoding. These representations give different evaluation problems. Goldilocks and U64 use 8 GiB at 2³⁰ entries. F192 uses 24 GiB. B denotes a binary extension field, FFT128 the native 128-bit FFT field and W64 a packed 64-bit word.
- **Extrapolation.** ≈ marks estimates beyond the completed runs. For example, 24–28 → 30 indicates native input lengths 2²⁴, 2²⁶ and 2²⁸ and a target of 2³⁰. We fit the two endpoints and check the trend against the largest observation using the two smaller ones. BitZ rejects exponents above 35. We project from 2³¹, 2³³ and 2³⁵ one-bit coefficients to 2³⁷. Blaze64 targets 2³¹ words. LaBinius uses a logical target of 2³⁷/162 symbols. These values do not demonstrate feasibility and are excluded from measured rankings. We do not assign artificial phase times to these inputs.
- **SPINFold.** The packed-bit rows use 16 GiB. At K = 2²³ all 32 encoding workers participate. The published distance table omits 2²³, so the sampling bound assumes sufficient distance. [The matched verifier control](spinfold-results.md) holds the initial commitment and evaluation fixed. The main SPIN-Brakedown row uses a different layout. A separate comparison holds its first commitment fixed at K = 2¹⁸. See [the encoder comparison](spin-results.md).
- **Workers.** This is the configured budget. Fresh parallel jobs have the same 32-core CPU mask. The LaBinius benchmark pins one CPU and sums ten-run stage medians. The archived DeepFold program uses a single worker. The SPIN rows use the authors’ encoders and our 32-worker PCS driver at K = 2¹⁸. The [SPIN measurements](spin-results.md) include the other shape, independent evaluation and one-core comparisons with the published data. Flock reached 67 operating-system threads and BitZ reached 65. The 32-core mask applies to all of their threads. The affinity records are less complete for archived jobs.
- **Proof accounting.** ¹ includes the initial commitment. Other rows use opening bytes, native component counts or the exceptions below. FACS targets 95 sampling bits, times verification with Decide and excludes the terminal witness from proof size. Ligerito checks encoding and Binius64 checks a trace. Boolean WHIR targets 100 bits with 16 bits of query grinding. FRI-Binius uses a 94-bit opening target without grinding. Bolt times commitment alone.
- **Limited checks.** ² marks TensorSwitch path and terminal workloads, Lightning contractions with a resident codeword, or Blaze64 with no acceptance assertion. TensorSwitch and Lightning report modeled bytes. We omit the unchecked Blaze64 verifier.

## Matched local controls

All rows below use the same M127 input and normalized claim. S denotes reusable setup. E is the separate evaluation of the claim supplied to some APIs. QAFold computes it during Open. Each sum is formed per trial.

| Implementation | S (s) | P (s) | E + P (s) | S + P (s) | Range of P (s) |
|:--|--:|--:|--:|--:|--:|
| QAFold (t = 64) | 16.82 | 12.67 | 12.67 | 29.49 | 12.27–12.73 |
| Ligero-QA, fused | 0.210 | 8.88 | 9.44 | 9.09 | 8.60–8.90 |
| Ligero-QA, owned input | 0.054 | 12.31 | 12.87 | 12.36 | 12.27–12.63 |
| Ligero-QA, buffered | 0.049 | 21.03 | 21.60 | 21.08 | 20.81–21.17 |
| Ligero-QA, BLAKE2s | 0.053 | 22.75 | 23.29 | 22.81 | 22.18–22.96 |
| Brakedown | 0.934 | 66.13 | 66.70 | 67.07 | 64.90–66.59 |
| Quasar | 6.80 | 73.52 | 74.13 | 80.31 | 72.83–73.85 |
| Quasar, cached | 7.28 | 32.03 | 32.66 | 39.26 | 31.80–32.35 |
| BaseFold-RS | 101.62 | 513.52 | 514.03 | 615.14 | 510.37–515.08 |

Relative to fused Ligero-QA, the QAFold differences are +3.79 s in proving time, -79.1% in opening bytes and -54.69 ms in verification time.

## Extrapolation checks

The last measured exponent is h. We hold out h and predict it from h−4 and h−2. Positive errors indicate overestimation. Input factors compare target length with the largest measured length. Long projections carry substantial uncertainty.

| Scheme | h | Trials at h | Input factor | Measured P (s) | Estimated P (s) | P error | Size error | Verify error |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| Gust-QA, inflated | 28 | 3 | 4× | 121.12 | 367 | -86.4% | -15.1% | -38.0% |
| Gust-QA, fixed | 28 | 3 | 4× | 13.60 | 45.4 | -52.8% | -19.5% | -9.1% |
| BrakingBase | 26 | 3 | 16× | 85.81 | 1710 | -14.3% | -2.3% | -8.1% |
| Gust Add-RS, inflated | 28 | 3 | 4× | 14.67 | 59.5 | +5.7% | -22.7% | -44.9% |
| Gust Add-RS, fixed | 28 | 3 | 4× | 8.89 | 34.6 | +0.7% | -1.5% | -24.7% |
| BitZ | 35 | 3 | 4× | 30.43 | 116 | +25.5% | -7.2% | +17.1% |
| LaBinius, clear | 24 | 1 | 50.6× | 2.50 | 109 | -10.4% | +12.0% | +23.1% |
| LaBinius, bit dropping | 24 | 1 | 50.6× | 2.49 | 78.1 | -25.4% | +1.0% | +0.8% |
| DeepFold | 28 | 1 | 4× | 412.65 | 1680 | -0.3% | -0.9% | -1.2% |
| Zeromorph-FRI | 26 | 3 | 16× | 271.98 | 4290 | -0.3% | -0.2% | +5.6% |
| Blaze64 | 28 | 3 | 8× | 91.49 | 747 | -2.3% | -0.1% | — |

Each trend is anchored to the largest measured value Y(h) and uses a = h−4. At target exponent d we compute Y(h) × (Y(h)/Y(a))^((x(d)−x(h))/(x(h)−x(a))). For proving x(k) = k. For size and verification x(k) = log₂(k), except for LaBinius where x(k) = k throughout. The sensitivity columns in [projection-diagnostics.csv](projection-diagnostics.csv) use linear time and quadratic growth in log input size for communication and verification, or square-root growth in input size for the latter two lattice metrics. They describe sensitivity to the scaling rule. They give no confidence interval.

## Comparison with the original publications and released data

Each row below compares the same statistic and byte convention. We add the manuscript’s separate commitment and opening sizes for the LaBinius checks and use the smaller total of its two nonrecursive variants at the measured length. The input length is 2ᵏ native elements. Percentages are relative to the source, so a negative time difference means a shorter time here. The [source comparison](reference-check.csv) also gives the size differences in percent. Hardware, scheduling and timer boundaries still differ.

| Scheme | k | Source | Statistic | Source P (s) | Here (s) | ΔP | Source V (ms) | Here (ms) | ΔV | Source KiB | Here KiB |
|:--|--:|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| HyperFold-QA | 30 | HyperFold paper, Table 4 | mean | 69.56 | 56.10 | -19.4% | 9.57 | 8.52 | -11.0% | 1254.80 | 1254.77 |
| HyperFold-QA | 30 | author CSV | sum of stage means | 69.56 | 56.10 | -19.4% | 9.57 | 8.52 | -11.0% | 1254.77 | 1254.77 |
| HyperFold-RS | 30 | HyperFold paper, Table 4 | mean | 72.78 | 59.75 | -17.9% | 9.06 | 7.98 | -11.9% | 1183.90 | 1183.91 |
| HyperFold-RS | 30 | author CSV | sum of stage means | 72.78 | 59.75 | -17.9% | 9.06 | 7.98 | -11.9% | 1183.91 | 1183.91 |
| HyperFold-QA, BEEP | 30 | HyperFold paper, Table 4 | mean | 82.02 | 67.96 | -17.1% | 7.57 | 6.60 | -12.9% | 888.20 | 888.18 |
| HyperFold-QA, BEEP | 30 | author CSV | sum of stage means | 81.16 | 67.96 | -16.3% | 7.50 | 6.60 | -12.1% | 888.18 | 888.18 |
| HyperFold-RS, BEEP | 30 | HyperFold paper, Table 4 | mean | 85.25 | 71.04 | -16.7% | 7.15 | 6.32 | -11.6% | 835.70 | 835.67 |
| HyperFold-RS, BEEP | 30 | author CSV | sum of stage means | 84.85 | 71.04 | -16.3% | 7.15 | 6.32 | -11.6% | 835.67 | 835.67 |
| Castor | 30 | author CSV | sum of stage means | 11.03 | 7.44 | -32.6% | 1.27 | 1.18 | -7.0% | 522.27 | 522.27 |
| Binary HyperFold | 30 | author CSV | sum of stage medians | 45.88 | 48.36 | +5.4% | 17.42 | 19.61 | +12.6% | 4835.06 | 4835.06 |
| Sift, rate 1/2 | 30 | author results | median | 125.29 | 130.58 | +4.2% | 0.667 | 0.669 | +0.3% | 215.41 | 215.51 |
| Sift, rate 1/4 | 30 | author results | median | 120.29 | 117.64 | -2.2% | 0.579 | 0.576 | -0.6% | 161.10 | 160.85 |
| ReedWeave-UB | 30 | author results | median | 42.95 | 41.36 | -3.7% | 3.93 | 5.89 | +49.9% | 1662.20 | 1662.20 |
| ReedWeave-JB | 30 | author results | median | 44.22 | 45.73 | +3.4% | 2.70 | 4.20 | +55.4% | 1190.24 | 1192.81 |
| LaBinius, bit dropping | 22 | LaBinius paper, Table 1 | sum of stage medians | 0.209 | 0.636 | +203.6% | 2.70 | 10.21 | +278.1% | 2569.40 | 2569.40 |
| LaBinius, bit dropping | 24 | LaBinius paper, Table 1 | sum of stage medians | 0.803 | 2.49 | +209.9% | 6.70 | 19.97 | +198.1% | 5357.30 | 5357.30 |

Binary HyperFold uses the authors’ primal-dual configuration with 2,001 queries. The separate analytic run uses 1,281. The sum of stage medians above need not equal the median of per-trial sums. See `paper_results_ccs/BASELINES.md` in the artifact for the configuration and source of each comparison.

## CPU and memory audit

The observer samples job threads, accumulated CPU time and resident memory. The CPU average is total user and system CPU time divided by elapsed process time. This includes setup, warmup, input preparation and verification. Counts of OS threads can exceed the CPU budget. RSS is a sampled lower bound. When available, processes.csv records mean concurrent activity on the other hardware threads of the selected physical cores. The machine was shared. Missing coverage means unknown load.

| Job | Processes | Cores | Peak OS threads | Peak threads with CPU time in one sample | Mean CPUs | Peak RSS (GiB) |
|:--|--:|--:|--:|--:|--:|--:|
| QAFold (t = 64) | 4 | 32 | 33 | 33 | 9.26 | 50.47 |
| Ligero-QA, fused | 4 | 32 | 33 | 33 | 14.00 | 47.84 |
| Ligero-QA, owned input | 4 | 32 | 33 | 33 | 17.40 | 48.44 |
| Ligero-QA, buffered | 4 | 32 | 33 | 33 | 12.91 | 64.44 |
| Ligero-QA, BLAKE2s | 4 | 32 | 33 | 33 | 13.84 | 64.44 |
| Brakedown | 4 | 32 | 33 | 33 | 22.62 | 67.96 |
| Quasar | 4 | 32 | 33 | 33 | 8.09 | 48.90 |
| Quasar, cached | 4 | 32 | 33 | 33 | 14.13 | 49.35 |
| BaseFold-RS | 4 | 32 | 33 | 33 | 5.52 | 259.95 |
| HyperFold-QA | 1 | 32 | 33 | 32 | 6.38 | 144.08 |
| HyperFold-QA, BEEP | 1 | 32 | 33 | 32 | 8.13 | 144.03 |
| HyperFold-RS | 1 | 32 | 33 | 32 | 6.95 | 144.11 |
| HyperFold-RS, BEEP | 1 | 32 | 33 | 32 | 8.69 | 144.04 |
| Gust-QA, inflated | 3 | 32 | 33 | 33 | 17.19 | 254.46 |
| Gust-QA, fixed | 3 | 32 | 33 | 33 | 6.98 | 31.06 |
| SPINFold | 4 | 32 | 32 | 32 | 5.22 | 84.07 |
| Flock | 4 | 32 | 67 | 35 | 16.26 | 82.01 |
| Binius TensorPCS | 4 | 32 | 33 | 33 | 23.21 | 81.40 |
| Boolean WHIR | 4 | 32 | 33 | 33 | 13.88 | 58.01 |
| FRI-Binius (94 bits) | 4 | 32 | 33 | 33 | 15.78 | 326.83 |
| SPIN-Brakedown, IMT | 4 | 32 | 32 | 32 | 6.04 | 49.86 |
| SPIN-Brakedown, Turbo | 4 | 32 | 32 | 32 | 5.71 | 49.85 |
| Castor | 1 | 32 | 33 | 33 | 10.61 | 72.79 |
| Binary HyperFold | 1 | 32 | 33 | 33 | 18.25 | 179.84 |
| Gust Add-RS, inflated | 12 | 32 | 33 | 33 | 13.04 | 39.21 |
| Gust Add-RS, fixed | 12 | 32 | 33 | 33 | 8.99 | 16.77 |
| BitZ | 12 | 32 | 65 | 65 | 14.85 | 67.93 |
| LaBinius, both modes | 4 | 1 | 1 | 1 | 1.00 | 5.92 |
| Sift, rate 1/2 | 4 | 32 | 33 | 33 | 22.84 | 75.50 |
| Sift, rate 1/4 | 4 | 32 | 33 | 33 | 22.38 | 91.68 |
| ReedWeave-UB | 1 | 32 | 33 | 33 | 11.70 | 49.96 |
| ReedWeave-JB | 1 | 32 | 33 | 33 | 12.09 | 50.05 |
| Ligerito, encoding | 1 | 32 | 34 | 32 | 12.89 | 95.47 |
| Binius64, trace | 4 | 32 | 33 | 33 | 8.06 | 93.02 |
| Bolt-max | 4 | 32 | 33 | 33 | 4.33 | 32.37 |
| Bolt-min | 4 | 32 | 33 | 33 | 5.30 | 32.22 |

Detailed records are in [trials.csv](trials.csv), [processes.csv](processes.csv), [measured.csv](measured.csv) and [schedule.csv](schedule.csv).

## Configuration and workload checks

The main sample and the separate checks below are disjoint. The latter use the original machine. They remain fixed when replaying measurements from a different machine. Each time is a median of three trials.

| Scheme | Separate check | Check P (s) | Main P (s) | Check opening (MiB) | Main opening (MiB) | Check V (ms) | Main V (ms) |
|:--|:--|--:|--:|--:|--:|--:|--:|
| Binary HyperFold | analytic profile | 38.28 | 48.39 | 3.188 | 4.721 | 11.94 | 19.61 |
| QAFold (t = 64) | separate native block | 16.23 | 12.67 | 4.776 | 4.776 | 10.94 | 11.32 |
| Ligero-QA, fused | separate native block | 11.37 | 8.88 | 22.833 | 22.833 | 59.23 | 66.01 |
| Ligero-QA, owned input | separate native block | 15.52 | 12.31 | 22.833 | 22.833 | 31.11 | 32.92 |
| Ligero-QA, buffered | separate native block | 24.33 | 21.03 | 22.833 | 22.833 | 30.96 | 35.25 |
| Ligero-QA, BLAKE2s | separate native block | 26.40 | 22.75 | 22.833 | 22.833 | 42.65 | 40.46 |
| Brakedown | separate native block | 79.57 | 66.13 | 60.566 | 60.566 | 470.85 | 429.24 |
| Quasar | separate native block | 78.58 | 73.52 | 9.936 | 9.936 | 119.97 | 134.49 |
| Quasar, cached | separate native block | 37.18 | 32.03 | 9.936 | 9.936 | 119.65 | 132.53 |

The Binary HyperFold command defaults to the analytic distance mode with 1,281 queries. The authors’ configuration uses primal-dual with 2,001 queries. We keep the analytic timing separate. Both have the same input length, field, arity and inverse rate.

We repeat the eight local drivers as a block, with a full warmup and three passes in each block. The original comparison uses the first block unless only the repeat satisfies the low-activity rule. That rule requires host samples covering at least 80% of each of the 24 measured processes and fewer than two busy sibling CPUs on average in every process. The rule uses no prover times. We never mix blocks or select the faster trial. Shared caches, memory traffic and other host conditions can also affect timing.

The initial block supplies the paper results. All 24 paired records agree on the evaluation claim, proof digest and length, as well as the commitment digest where available. QAFold has a median of 12.67 s in the selected block and 16.23 s in the other block. The difference describes run-to-run variation on a shared machine.

See [diagnostic-comparison.csv](diagnostic-comparison.csv), [diagnostic-trials.csv](diagnostic-trials.csv) and [diagnostic-processes.csv](diagnostic-processes.csv) for the separate records.
