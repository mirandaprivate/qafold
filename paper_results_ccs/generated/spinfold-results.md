# SPINFold on 16 GiB of Boolean coefficients

The two paths at K = 2²³ use the same Turbo SPIN codes, initial commitment, evaluation point and value for each seed. The independent SPIN-Brakedown control uses a different row length. Its claim agrees for each seed. The runs share the same host and 32-core affinity mask. They do not run simultaneously.

| Implementation | Commit (s) | Open (s) | Prover (s) | Opening (MiB) | Verify (ms) | With claim (s) |
|:--|--:|--:|--:|--:|--:|--:|
| SPINFold | 3.24 | 6.36 | 9.59 | 8.73 | 67.60 | 11.77 |
| Same layout, linear verifier | 2.95 | 3.54 | 6.47 | 7.40 | 607.08 | 8.68 |
| SPIN-Brakedown, Turbo | 2.66 | 1.15 | 3.81 | 136.07 | 90.78 | 6.24 |

Each column gives the median of three verified trials after one warmup. Prover is Commit plus Open per trial. With claim adds independent evaluation. Opening excludes the initial commitment and reusable public roots. All subsequent roots, authentication, table openings and the 256 KiB terminal message are included.

SPINFold uses 1.10 s for reusable code and table preparation, including 0.87 s for the auxiliary data. Adding the reusable preparation to each trial gives 10.69 s. Input generation and workspace allocation are outside these timers. The raw setup_s field additionally includes allocation and initialization of the workspace. The comparison CSV uses params_s as its reusable setup column.

## Matched generator check

Direct evaluation of the two generator claims takes 576.52 ms, compared with 6.11 ms for the two reductions. This subroutine excludes verification of the joint openings and Merkle paths. The reductions themselves use 15,344 bytes. The sampled auxiliary data alone adds 654,400 bytes. The complete median opening grows by 1.33 MiB relative to the same layout with a linear verifier.

The Turbo SPIN-Brakedown control opens 64 KiB rows. SPINFold opens 2 KiB rows at the first level, then recursively proves their consistency. The median opening is 93.59% smaller than the control. This comparison changes the matrix shape as well as the opening protocol.

| Verifier | Trial | Prover (s) | Opening (bytes) | Verify (ms) | Generator checks (ms) |
|:--|--:|--:|--:|--:|--:|
| Linear verifier | 1 | 6.354 | 7762400 | 599.390 | 558.819 |
| SPINFold | 1 | 9.214 | 9152656 | 23.139 | 4.838 |
| SPINFold | 2 | 10.158 | 9146480 | 67.603 | 6.112 |
| Linear verifier | 2 | 6.473 | 7753760 | 632.411 | 591.367 |
| SPINFold | 3 | 9.589 | 9162032 | 68.552 | 6.275 |
| Linear verifier | 3 | 6.570 | 7755040 | 607.081 | 576.516 |

The server is shared. The per-trial [measurements](spinfold-trials.csv) include all warmups, and [process records](spinfold-processes.csv) include all three correctness tests. See the [generator checks](spinfold-generators.csv), [summary](spinfold-summary.csv) and the protocol notes in the repository file `spinfold/README.md` for the schedule and distance assumptions.

## Varying the initial Turbo SPIN message length

K is the number of input bits per codeword. The rate is 1/2, so there are 2K encoded positions and the Merkle tree has 2K leaves. At fixed input size N = 2³⁷, each position contains one bit from each of N/K messages. The encoder processes 512 messages per call. We count each worker that finished at least one call.

| K | Leaf | Workers encoding | Encode (s) | Leaf packing and hashing (s) | Commit (s) | Prover (s) | Proof (MiB) | Verify (ms) |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|
| 2²³ | 2 KiB | 32 | 2.12 | 1.10 | 3.24 | 9.59 | 8.73 | 67.60 |
| 2²⁴ | 1 KiB | 16 | 3.12 | 1.71 | 4.82 | 14.19 | 8.06 | 22.01 |

Each row reports separate column medians. Per-trial Commit includes encoding, packing the leaves, hashing them and building the tree. All 32 workers completed an encoding call in each main trial. This count measures participation during encoding. The process-wide CPU statistics also cover allocation, input generation, setup, opening and verification.

Going from K = 2²⁴ to K = 2²³ reduces the median prover time by 32.4% and increases the median opening size by 8.3%. Verification ranges from 20.74 to 60.44 ms at K = 2²⁴ and from 23.14 to 68.55 ms at K = 2²³. Halving K also changes the leaf count, witness length and public tables. These are whole-configuration comparisons on a shared machine.

| Trial | K | Stripes | Workers | Encode (s) | Packing and hash (s) | Commit (s) | Open (s) | Prover (s) | Verify (ms) |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 1 | 2²³ | 32 | 32 | 1.812 | 1.040 | 2.852 | 6.362 | 9.214 | 23.139 |
| 1 | 2²⁴ | 16 | 16 | 2.938 | 1.629 | 4.567 | 9.619 | 14.186 | 60.437 |
| 2 | 2²³ | 32 | 32 | 2.122 | 1.114 | 3.236 | 6.922 | 10.158 | 67.603 |
| 2 | 2²⁴ | 16 | 16 | 3.115 | 1.710 | 4.825 | 8.602 | 13.427 | 22.012 |
| 3 | 2²³ | 32 | 32 | 2.151 | 1.097 | 3.248 | 6.341 | 9.589 | 68.552 |
| 3 | 2²⁴ | 16 | 16 | 3.311 | 1.937 | 5.248 | 9.211 | 14.459 | 20.740 |

### Opening bytes by component

| Component | K = 2²⁴ | K = 2²³ | Change (bytes) |
|:--|--:|--:|--:|
| Sampled witness rows | 4,711,680 | 5,758,720 | +1,047,040 |
| Sampled public tables | 1,047,040 | 654,400 | -392,640 |
| Authentication paths | 2,216,544 | 2,155,744 | -60,800 |
| Column projections | 197,888 | 303,872 | +105,984 |
| Generator reductions | 15,008 | 15,344 | +336 |
| Terminal message | 262,144 | 262,144 | +0 |
| Roots and remaining protocol messages | 2,464 | 2,432 | -32 |
| Total | 8,452,768 | 9,152,656 | +699,888 |

A sampled initial row grows by 1,024 bytes, while the next witness row shrinks by 512 bytes. At 2,045 rows per level these changes add 1,047,040 bytes. Narrower public tables recover 392,640 bytes. Only the authentication path count varies across seeds in each profile. Each column sums to the median opening.

During the three K = 2²³ processes, average activity on the 32 sibling hardware threads ranged from 12.44 to 14.46 busy CPU equivalents. The observer covers whole processes. It cannot isolate the impact on any single protocol phase. We retain every measured trial.

The published finite-length distance theorem for Turbo SPIN includes 2²⁴, 2¹⁸ and 2¹⁴ but omits 2²³. The main benchmark at 2²³ assumes sufficient distance. All timings are measured. The 2²⁴ configuration is a separate control under the published ensemble bound. The tasks rotate order on 32 physical cores.

## Holding the first commitment fixed across opening protocols

In this separate block both implementations use K = 2¹⁸. The 2³⁷-bit input gives 2¹⁹ parallel messages, 1,024 groups of 512 messages and 64 KiB per leaf. The output of both encoders occupies 32 GiB. We compare every byte and all 1,048,575 Merkle nodes for trial 1, then check the initial root and evaluation in every paired run. All checks agree.

| Opening | Encode (s) | Hash (s) | Commit (s) | Open (s) | Prover (s) | Proof (MiB) | Verify (ms) |
|:--|--:|--:|--:|--:|--:|--:|--:|
| Turbo SPIN-Brakedown | 2.19 | 1.02 | 3.18 | 0.99 | 4.17 | 136.07 | 58.03 |
| SPINFold, K = 2¹⁸ | 2.28 | 1.16 | 3.41 | 3.37 | 6.61 | 137.69 | 503.83 |

Each cell is the median of three timed trials after a warmup. Hash includes leaf packing and tree construction. Encoding uses the same compiled Turbo library and 512-bit records. The leaf packing loops differ. SPINFold transmits 2,045 distinct 64 KiB leaves at level zero and 2¹⁹ projection values of 16 bytes each. These two parts alone require 135.8125 MiB. The direct opening samples with replacement and uses a different transcript. This experiment tests the layouts at equal commitment. The main table retains the 2 KiB SPINFold configuration.

The [trial records](spinfold-layout-trials.csv), [summary](spinfold-layout-summary.csv) and [process observations](spinfold-layout-processes.csv) stay separate from the main comparison. Reproduce one trial with the matched Cargo benchmark.
