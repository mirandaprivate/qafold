# Single-instance PCS comparison

The main tables compare 22 measured configurations at 16 GiB on 32 physical cores of a dual-socket Xeon Gold 6342. Each group uses a different input representation. The other 25 entries appear separately below.

[All 47 rows](comparison.csv) · [90 timed trials](trials.csv) · [Paper export](paper.py)

## Main comparisons

- [Quasar and QAFold](../quasar_optimization/RESULTS.md) take 32.334 s and 4.161 s, respectively, on the same M127 input.
- QAFold and Ligero-QA commit in 2.622 s and 2.725 s, respectively. With Open included, QAFold takes 4.161 s and Ligero-QA takes 2.904 s. QAFold uses 79.1% fewer proof bytes.
- Binary-QAFold uses 25.3% less prover time than Castor in their paired experiment. Its opening is 2.96 times as large. Both use the same top commitment and evaluation point.
- The paper uses K = 2²² for SPINFold and K = 2¹⁸ for SPIN-Brakedown Turbo. Their respective prover times are 3.666 s and 2.457 s. SPINFold reduces the opening by 91.0%. Both use the same 32 physical cores.

Bold marks six-trial configurations. Pairing is specific to each study. See the [QAFold commitment study](../commit_optimization/RESULTS.md) and the [packed-input measurements](../aligned_baselines/RESULTS.md) for controls.

P is the median of per-trial Commit + Open, excluding independent evaluation. A dash indicates an unavailable or inapplicable value. Opening size excludes the initial commitment. Setup is outside P.

### Mersenne-127, 2³⁰ field elements

| Scheme | Trials | Commit (s) | Open (s) | P (s) | Opening (MiB) | Verify (ms) |
|:--|--:|--:|--:|--:|--:|--:|
| **Ligero-QA (2,048 columns)** | 6 | 2.725 | 0.181 | **2.904** | 22.833 | 13.201 |
| **QAFold (t = 64)** | 6 | 2.622 | 1.551 | **4.161** | 4.776 | 11.456 |
| **Quasar** | 6 | 2.431 | 29.890 | **32.334** | 9.936 | 29.341 |
| Ligero-QA, owned input | 3 | 11.955 | 0.356 | 12.310 | 22.833 | 32.921 |
| Ligero-QA, buffered | 3 | 20.689 | 0.339 | 21.028 | 22.833 | 35.247 |
| Ligero-QA, BLAKE2s | 3 | 22.410 | 0.339 | 22.748 | 22.833 | 40.457 |
| HyperFold-QA | 3 | 14.490 | 41.601 | 56.099 | 1.225 | 8.625 |
| HyperFold-RS | 3 | 18.212 | 41.582 | 59.815 | 1.156 | 7.970 |
| Brakedown | 3 | 65.714 | 0.433 | 66.126 | 60.566 | 429.241 |
| HyperFold-QA, BEEP | 3 | 14.945 | 52.997 | 67.925 | 0.867 | 6.598 |
| HyperFold-RS, BEEP | 3 | 18.661 | 52.441 | 71.127 | 0.816 | 6.307 |
| BaseFold-RS | 3 | 308.353 | 206.724 | 513.521 | 21.047 | 42.678 |

### Binary extension field, 2³⁰ elements of GF(2¹²⁸)

| Scheme | Trials | Commit (s) | Open (s) | P (s) | Opening (MiB) | Verify (ms) |
|:--|--:|--:|--:|--:|--:|--:|
| **Binary-QAFold** | 6 | 4.494 | 1.157 | **5.645** | 1.458 | 1.131 |
| **Castor** | 6 | 4.526 | 3.036 | **7.555** | 0.493 | 1.197 |
| Binary HyperFold | 3 | 41.938 | 6.425 | 48.385 | 4.721 | 19.605 |

### Packed input, 2³⁷ Boolean coefficients

| Scheme | Trials | Commit (s) | Open (s) | P (s) | Opening (MiB) | Verify (ms) |
|:--|--:|--:|--:|--:|--:|--:|
| **SPIN-Brakedown Turbo (K = 2¹⁸)** | 6 | 2.133 | 0.325 | **2.457** | 136.070 | 36.001 |
| **SPIN-Brakedown IMT (K = 2¹⁸)** | 6 | 2.509 | 0.325 | **2.833** | 136.133 | 45.736 |
| **SPINFold (K = 2²²)** | 6 | 2.291 | 1.367 | **3.666** | 12.273 | 17.500 |
| Boolean WHIR | 3 | 6.134 | 18.326 | 24.490 | 0.367 | 3.725 |
| Flock | 3 | 9.027 | 18.738 | 27.751 | 0.666 | 5.176 |
| FRI-Binius (94 bits) | 3 | 21.239 | 43.783 | 64.960 | 1.907 | 9.400 |
| Binius TensorPCS | 3 | 96.840 | 180.868 | 276.485 | 152.036 | 4208.182 |

## Additional measurements and projections

These rows have different input sizes, claims, measurement boundaries or assumptions, or rely on extrapolation. They are outside the main comparison. An approximation sign marks every extrapolated metric. The fitting points are base-two exponents of the input length. The CPU column gives the worker budget.

### Other input sizes

| Scheme | Input | GiB | CPU | Commit (s) | Open (s) | P (s) | Size (MiB) | Verify (ms) | Evidence |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|:--|
| WHIR | F192 | 24 | 32 | 117.714 | 134.781 | 252.728 | 0.287 | 3.029 | CCS archive (3) |
| Sift, rate 1/4 | Gold | 8 | 32 | 21.970 | 95.667 | 117.637 | 0.156 | 0.576 | CCS (3) |
| Sift, rate 1/2 | Gold | 8 | 32 | 15.808 | 114.771 | 130.579 | 0.209 | 0.669 | CCS (3) |

### Different statements, accumulation or partial workflows

| Scheme | Input | GiB | CPU | Commit (s) | Open (s) | P (s) | Size (MiB) | Verify (ms) | Evidence |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|:--|
| Lightning | uint64 | 8 | 32 | 27.975 | 2.958 | 30.933 | 739.066 | 4687.000 | CCS archive (3) |
| ReedWeave-UB | Gold | 8 | 32 | 32.440 | 8.916 | 41.356 | 1.623 | 5.889 | CCS (3) |
| ReedWeave-JB | Gold | 8 | 32 | 35.943 | 9.518 | 45.728 | 1.165 | 4.197 | CCS (3) |
| Binius64, trace | bit | 16 | 32 | 36.070 | 30.262 | 66.229 | 0.749 | 2.904 | CCS (3) |
| Ligerito, encoding | B128 | 16 | 32 | — | — | 97.353 | 0.627 | 42.057 | CCS (3) |
| TensorSwitch-QA | M127 | 16 | 32 | 175.510 | 17.272 | 192.711 | 0.336 | 1.376 | CCS archive (3) |
| TensorSwitch-Brakedown | M127 | 16 | 32 | 296.691 | 17.236 | 313.927 | 17.570 | 70.196 | CCS archive (3) |
| FACS-QA (+Decide) | M127 | 16 | 32 | 59.468 | 639.100 | 698.568 | 196.189 | 63822.535 | CCS archive (3) |
| FACS-Brakedown (+Decide) | M127 | 16 | 32 | 80.844 | 838.400 | 919.244 | 6010.605 | 86774.303 | CCS archive (1) |
| Bolt-max | B32 | 16 | 32 | 8.740 | — | — | — | — | CCS (3) |
| Bolt-min | B32 | 16 | 32 | 14.416 | — | — | — | — | CCS (3) |

### Extrapolations from smaller inputs

| Scheme | Input | GiB | CPU | Commit (s) | Open (s) | P (s) | Size (MiB) | Verify (ms) | Evidence |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|:--|
| Gust Add-RS, fixed | B128 | 16 | 32 | — | — | ≈34.6 | ≈0.616 | ≈6.30 | 24, 26, 28 → 30 |
| Gust Add-RS, inflated | B128 | 16 | 32 | — | — | ≈59.5 | ≈0.434 | ≈15.1 | 24, 26, 28 → 30 |
| LaBinius, bit dropping | B162 | 16 | 1 | — | — | ≈78.1 | ≈23.6 | ≈135 | 20, 22, 24 → 29.66 |
| LaBinius, clear | B162 | 16 | 1 | — | — | ≈109 | ≈27.0 | ≈125 | 20, 22, 24 → 29.66 |
| Zeromorph-FRI | FFT128 | 16 | 32 | — | — | ≈4286 | ≈2.61 | ≈6.71 | 22, 24, 26 → 30 |
| DeepFold | Gold | 8 | 1 | — | — | ≈1682 | ≈0.895 | ≈6.52 | 24, 26, 28 → 30 |
| Gust-QA, fixed | M127 | 16 | 32 | — | — | ≈45.4 | ≈0.785 | ≈6.17 | 24, 26, 28 → 30 |
| Gust-QA, inflated | M127 | 16 | 32 | — | — | ≈367 | ≈0.376 | ≈10.7 | 24, 26, 28 → 30 |
| BrakingBase | M127 | 16 | 32 | — | — | ≈1709 | ≈18.1 | ≈63.0 | 22, 24, 26 → 30 |
| BitZ | bit | 16 | 32 | — | — | ≈116 | ≈0.760 | ≈763 | 31, 33, 35 → 37 |
| Blaze64 | word64 | 16 | 32 | — | — | ≈747 | ≈24.2 | — | 24, 26, 28 → 31 |

## Notes and data sources

- [Quasar and QAFold](../quasar_optimization/README.md) use BLAKE3. Quasar uses the original BaseFold encoder, batched Merkle hashing and parallel folding and sumcheck.
- QAFold and [Ligero-QA](../commit_optimization/RESULTS.md) use the same strided WHT kernels, raw input allocation with huge page advice and six trials each. Ligero-QA uses 2,048 columns and 463 queries. Its release time is recorded in [trials.csv](../commit_optimization/trials.csv). QAFold uses t = 64.
- [SPINFold and SPIN-Brakedown](../aligned_baselines/README.md) use passive OpenMP waiting, with K = 2²² and K = 2¹⁸, respectively.
- [Binary-QAFold and Castor](../../binary-qafold/RESULTS.md) use six alternating pairs. Each reported opening excludes the 17,952-byte initial commitment. Binary-QAFold targets 100 bits at each level. End-to-end soundness of the new recursion is not established.
- [CCS baseline records](../../paper_results_ccs/generated/comparison.csv) supply all other entries. They come from separate runs. The table preserves native security configurations and verifier timing conventions. Boolean WHIR uses 16 bits of query grinding. FRI-Binius targets 94 bits. Binius TensorPCS excludes the Merkle cap. Binary HyperFold uses native component sizes. The [baseline audit](../../paper_results_ccs/BASELINES.md) gives the precise configurations.
- Times exclude reusable setup and input generation. Commit and Open medians can sum to a different value from P. Independent claim evaluation is excluded throughout. Opening retains the row evaluations consumed by the proof. Flock reuses its folded vector and disables the independent evaluation oracle at this size. Reported sizes are in MiB, using 1 MiB = 1,048,576 bytes.
- FACS includes Decide, uses 95-bit sampling and excludes the terminal witness. ReedWeave and Binius64 include the commitment. Ligerito checks encoding. Bolt times commitment alone. TensorSwitch and Lightning report modeled sizes. Blaze64 did not check verifier acceptance. LaBinius targets 2³⁷ / 162 symbols. Goldilocks and U64 use 8 GiB at 2³⁰ entries. F192 uses 24 GiB.

## Reproduction

From the repository root, use Python 3.10+, Git and the [artifact dependencies](../../ARTIFACT.md). The check replays the CCS results and the paired benchmark datasets, then compares the generated files byte for byte.

~~~sh
python3 -B artifact/pcs_comparison/build.py --check
~~~

Omit the check flag to regenerate these CSV files and this README.

## Reproduce the paper tables and figure

From the repository root, use a new output directory outside the checkout.

~~~sh
python3 -B artifact/pcs_comparison/paper.py --out /tmp/switchfold-paper
~~~

This command first checks every source study. It then emits the LaTeX tables, numeric macros, Figure 2 and the CSV files used by the manuscript. The comparison uses the native message length of each protocol. The three-trial layout and generator controls remain separate from the current six-trial results. The figure requires Matplotlib and NumPy.
