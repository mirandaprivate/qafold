# SPIN-Brakedown on the comparison host

We use the [published SPIN encoder](https://github.com/ladnir/spin_codes/tree/bac3385df939a3fc2842229c6993d1c80c24c6b9/spin) in an [independent PCS implementation](../drivers/spin/spin_pcs.cpp) that follows the [protocol appendix](https://github.com/ladnir/spin_codes/blob/720d18b10c4280aececbd04dab731cba983613e6/research/paper/pcs.tex). The public data identify Hypercat as the original benchmark. We could not locate that driver in the release. The transcript encoding, tree layout and timings below belong to our driver.

The same Brakedown opening uses two half-rate encoders. [BCH–IMT](https://github.com/ladnir/spin_codes/blob/720d18b10c4280aececbd04dab731cba983613e6/research/paper/finite_certificates.tex#L30-L67) uses a fixed binary [256,128] outer code, single-bit routing, and 128-bit steps with a 19-bit state. [Turbo](https://github.com/ladnir/spin_codes/blob/720d18b10c4280aececbd04dab731cba983613e6/research/paper/turbo_spin.tex#L12-L38) uses eight RS[8,4] rows over GF(16), randomized column maps, four-bit packets, and 64-bit steps with a 22-bit state. The proof format and number of draws are unchanged.

## Measured 16 GiB inputs

Each opening concerns 2³⁷ Boolean coefficients. The main table uses the longer rows (K = 2¹⁸) of the two published dimensions. We also run K = 2¹⁶. Both shapes have R = 2³⁷/K rows, inverse rate two and 2,045 draws with replacement. All runs use 32 workers. The two shapes map the same bit string and point to the same evaluation.

| Code | log₂ K | log₂ R | Commit (s) | Open (s) | P (s) | E + P (s) | Proof (MiB) | V (ms) |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| IMT | 18 | 19 | 3.515 | 1.137 | 4.651 | 7.032 | 136.133 | 93.110 |
| Turbo | 18 | 19 | 2.658 | 1.150 | 3.808 | 6.240 | 136.070 | 90.785 |
| IMT | 16 | 21 | 2.651 | 1.036 | 3.686 | 5.346 | 509.819 | 163.000 |
| Turbo | 16 | 21 | 2.306 | 1.038 | 3.389 | 5.217 | 509.573 | 157.043 |

P adds Commit and Open per trial. E evaluates the claim independently. The QAFold timer includes its own evaluation. SPIN follows the published boundary and takes this value as input. E + P includes that additional work. We exclude reusable setup, buffer allocation before Commit, outer serialization and decoding. The verifier receives the deserialized opening. Every timed proof passes a serialize–decode–verify round trip. Times are medians of three fresh processes after one discarded run. Columns are aggregated separately.

## Cost by phase at 16 GiB

| Code | log₂ K | Encode (s) | Column hashes (s) | Parents (s) | Two folds (s) | Queries and paths (s) | P range (s) |
|:--|--:|--:|--:|--:|--:|--:|--:|
| IMT | 18 | 2.409 | 0.934 | 0.066 | 1.046 | 0.091 | 4.595–4.773 |
| Turbo | 18 | 1.592 | 0.997 | 0.069 | 1.079 | 0.068 | 3.504–4.014 |
| IMT | 16 | 1.742 | 0.871 | 0.054 | 0.787 | 0.248 | 3.490–4.442 |
| Turbo | 16 | 1.366 | 0.877 | 0.048 | 0.781 | 0.264 | 3.211–3.395 |

The commitment is a separate 32-byte root. The wire proof contains two length-K vectors over GF(2¹²⁸), one packed R-bit column per distinct query, and one 32-byte digest per missing sibling in the shared Merkle proof. The verifier reconstructs the sorted query indices from the transcript. The byte count is 32K + R × unique/8 + 32 × path_hashes. No repetition of the same column is necessary.

## Check at the published 512 MiB scale

The [author records](../published/spin.csv) report one Ryzen 9 7950X worker with a requested 4.5 GHz clock. Here the single worker uses one Xeon Gold 6342 core on the shared host. The reference medians pool 10 IMT and 14 Turbo trials. Here each median uses three trials. A difference in time combines hardware, load, packing, memory traffic and driver choices.

| Code | log₂ K | Authors P (s) | Our 1-core P (s) | Our 32-core P (s) | 1-core ratio | Authors bytes | Our bytes | Δ bytes (%) | Authors V (ms) | Our 1-core V (ms) |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| IMT | 16 | 0.509 | 1.470 | 0.195 | 2.89× | 19071960 | 19070368 | -0.008 | 17.15 | 38.88 |
| Turbo | 16 | 0.274 | 1.571 | 0.202 | 5.74× | 19080120 | 19074144 | -0.031 | 13.98 | 36.75 |
| IMT | 18 | 0.525 | 2.113 | 0.171 | 4.02× | 13037656 | 13033856 | -0.029 | 13.10 | 36.13 |
| Turbo | 18 | 0.273 | 1.578 | 0.188 | 5.77× | 13039608 | 13034496 | -0.039 | 8.83 | 22.48 |

Each paired 1- and 32-core run agrees on the claim, commitment digest, serialized proof digest and byte count. The four 512 MiB checks with trial index zero also agree with [independent AVX2 results](../drivers/spin/avx2-check.csv) on a second CPU using one and four threads. We cannot check wire compatibility with Hypercat. Query collisions and the authentication encoding affect byte counts. Each excluded run also checks changes to the statement, both folds, a column, a path digest and the wire length.

See the [trial logs](spin-trials.csv), [medians](spin-comparison.csv), [process records](spin-processes.csv) and [benchmark guide](../README.md).
