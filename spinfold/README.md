# SPINFold

SPINFold opens packed Boolean coefficients with SwitchFold and Turbo SPIN.
It runs independently of the [Mersenne-127 QAFold benchmark](../README.md).
Both implement one recursive opening, including the terminal check.

## Run

Use x86-64 Linux or WSL2 with AVX2 and PCLMULQDQ, GCC 11+ with OpenMP,
CMake and CTest 3.20+, Make, Git, Python 3.10+ and Cargo. The first run
builds the pinned encoder and BLAKE3, checks their hashes and runs the
encoder tests. It needs network access unless the sources are cached.

From this directory run a small verified opening. It checks a supplied
vector and rejection of 26 changes, including altered table roots, a
different statement, modified proof messages and invalid wire lengths.

```sh
cargo bench
```

Use `cargo bench -- generator` for 24 independent generator checks.
Use `cargo bench -- full` for a 2³⁷-bit opening with K = 2²².
The full command verifies one trial against the paper record and
checks for at least 110 GiB of available RAM. The
[32-core suite](../artifact/aligned_baselines/README.md) measures all
six trials alongside Turbo and IMT.

From the repository root the small command is
`cargo bench --locked --manifest-path spinfold/Cargo.toml`.
This crate has a separate lockfile and a Rust launcher for the C++20
driver. QAFold retains its original dependency graph. The launcher
defaults to at most six threads for small checks and 32 for large ones.
It respects `OMP_NUM_THREADS` and does not set affinity. On a host with
32 available cores leave the variable unset or use `OMP_NUM_THREADS=32`.
Check `encode_workers` in the JSON output for the actual number of
workers that finished an encoding task. The paper harness also restricts
workers to a common set of cores and records the CPU mask and NUMA policy.

The first build uses `$XDG_CACHE_HOME/switchfold` or
`~/.cache/switchfold`. Use a fresh cache if changing machines or compiler
versions. The libraries use native instructions. The optional
`SPIN_MIRROR` points to a local Git mirror. A prebuilt `SPIN_BUILD`
must point to the validated `spin-build` directory created by the
[reference builder](../paper_results_ccs/drivers/spin/build.py).
It uses [SPIN revision bac3385d](https://github.com/ladnir/spin_codes/tree/bac3385df939a3fc2842229c6993d1c80c24c6b9/spin)
with a GCC attribute syntax adjustment and links the BLAKE3 C
implementation from the pinned version 1.8.5 crate. The upstream
licenses apply separately.

## From the paper to the code

| Component | Source |
|:--|:--|
| Commitment, recursive opening and verifier | [spinfold.cpp](src/spinfold.cpp) |
| Field arithmetic, transcript framing and sumcheck | [common.hpp](src/common.hpp) and [lanes.hpp](src/lanes.hpp) |
| Packed rows, encoding and authentication | [matrix.hpp](src/matrix.hpp) |
| Local map, routing and 22-bit state | [structure.hpp](src/structure.hpp) |
| Public tables, commitments and joint opening | [tables.hpp](src/tables.hpp) |
| Packet sumcheck | [route.hpp](src/route.hpp) |
| Generator MLE and sparse selectors | [reduction.hpp](src/reduction.hpp) |
| Comparisons with the full encoder | [check_generator.cpp](src/check_generator.cpp) |
| Exact layout and commitment comparison | [compare_commit.cpp](tests/compare_commit.cpp) |

We reuse the [SPIN-Brakedown driver](../paper_results_ccs/drivers/spin/spin_pcs.cpp)
for the input convention, field, hashing and encoder interface. The
input has 2³⁷ bits. The 37 evaluation coordinates and shorter messages
belong to GF(2¹²⁸). All codes use rate 1/2 and direct interleaving.

| Level | Message length | Witness columns | Additional public bit columns |
|--:|--:|:--|--:|
| 0 | 2²² | 32,768 binary | 0 |
| 1 | 2¹⁸ | 16 extension-field | 1,024 |
| 2 | 2¹⁴ | 16 extension-field | 1,024 |

K counts input symbols in one column. Each column encodes to 2K
symbols. For a fixed 2³⁷-bit input, K = 2²² gives 2¹⁵ columns and
2²³ encoded rows of 4 KiB each. One call processes 512 columns. This
gives 64 calls, two per worker on 32 cores. K = 2²⁴ gives 8,192
columns, 2²⁵ leaves of 1 KiB and the same 32 GiB of encoded data.
Changing K also changes the next witness and the auxiliary tables.

The generator factors as G = D Π B. In the state update on blocks of
64 coordinates let P₀ = I, Pᵢ₊₁ = Mᵢ Pᵢ and Qᵢ = Pᵢ₊₁⁻¹. Block (i,j) of
D equals I for i = j, A Pᵢ Qⱼ Aᵀ for j < i, and zero for j > i. State
continues across regions. A generator claim reduces to four linear
queries on public tables for B, the packet addresses, P and Q. At K = 2²² the
first reduction combines ten disjoint address-bit pairs and the
second combines eight. Their routing sumchecks have degrees 12 and 10.
The queries share the next witness opening. The verifier holds the
public setup roots and encodes only the final 2¹⁴-element message.
The linear control recomputes both earlier generator evaluations and
skips both auxiliary commitments.

### Using 32 workers at K = 2²⁴

The input arrives in 512-column groups. Each of the 16 groups splits
into two groups of 256. A single pass writes consecutive 256-bit
records for the public SPIN encoder. Each worker encodes one group
with a private workspace. The two halves use the same generator.
They meet again in the leaf hash buffer and in sampled rows. Open
reads the packed input directly for both projections. The prover
owns the input and reuses its original allocation for half the output,
so the split needs no extra 16 GiB copy of the witness in memory.

The log records `encode_stripes` calls of `encode_width_bits` columns.
`encode_workers` counts threads that completed at least one call.
`pack_input_s` is part of `encode_s` and Commit. Subtract it from
`encode_s` to get the SPIN calls and associated synchronization time.
The [layout experiment](../paper_results_ccs/spinfold_runs.py) also
measures 16 groups of 512 columns in the same 32-worker pool.
[The comparison](../paper_results_ccs/spinfold_layout.py) checks all
encoded bytes, tree nodes and projections for both widths.

## Distance and sampling

The [finite Turbo SPIN theorem](https://github.com/ladnir/spin_codes/blob/720d18b10c4280aececbd04dab731cba983613e6/research/paper/turbo_spin.tex#L42-L77)
covers the main schedule and both controls. We use the full
[PacketRs8T64 encoder](https://github.com/ladnir/spin_codes/blob/bac3385df939a3fc2842229c6993d1c80c24c6b9/spin/RS8.md#L102-L124)
with the 22-bit state map. The driver rejects message lengths outside
the seven [published endpoints](https://github.com/ladnir/spin_codes/blob/720d18b10c4280aececbd04dab731cba983613e6/research/lean/ladder_plans/README.md).
The table uses the paper's conservative two-decimal setup margins.

| Use | Message bits K | Codeword bits 2K | Minimum distance bound | Setup margin λ |
|:--|--:|--:|--:|--:|
| Main first level | 2²² | 8,388,608 | 838,861 | 56.36 |
| Second level and SPIN-Brakedown | 2¹⁸ | 524,288 | 52,429 | 60.36 |
| Terminal level | 2¹⁴ | 32,768 | 3,277 | 64.25 |
| Alternate first level | 2²⁴ | 33,554,432 | 3,355,444 | 54.36 |

Under ideal random setup at each listed length, the probability that
the minimum distance falls below the stated bound is less than 2^(−λ).
Outside that event the relative distance exceeds 0.1. The main schedule
has a combined failure bound below 2^(−56.26) by a union bound.
For the schedule starting at 2²⁴ the same calculation gives a bound
below 2^(−54.33), independent of the input packing width.
The experiment fixes seeds 17 and 41 for reproducibility. The theorem
does not certify an individual seeded code. Derive the table roots
independently of the prover. The verifier holds these roots separately.

Each level samples 2,045 distinct rows. Conditional on disagreement
on at least a 0.03333 fraction of rows, the probability of missing
all differences is at most (1 − 0.03333)²⁰⁴⁵ < 2⁻¹⁰⁰. This per-level
bound excludes setup failure, the other algebraic checks and Fiat–Shamir.

## Reading the results

[Main results](../artifact/aligned_baselines/RESULTS.md) report six trials
after a warmup. The [layout and generator controls](../paper_results_ccs/generated/spinfold-summary.csv)
use three timed trials each. They compare the recursive and linear
verifiers at K = 2²² and the two packing widths at K = 2²⁴.
See the [experiment guide](../paper_results_ccs/README.md) for replay.

Prover time is Commit plus Open, including wire serialization. The proof
contains all subsequent commitments, projections, sampled rows, Merkle
paths, generator messages and the 256 KiB terminal message. The initial
32-byte commitment and two reusable setup roots are separate. The
verifier reads the proof bytes. Reusable preparation (`params_s`),
workspace allocation and independent evaluation (`claim_s`) are excluded
from the online prover. Raw `setup_s` includes workspace initialization.
The `with_claim_s` column adds evaluation before aggregation.

The [diagnostics](../paper_results_ccs/diagnostics/spinfold) exercise
correctness only. Generator checks cover even exponents from 14
through 24 across the local and server tests. They compare the forward and
transposed maps, prefix recurrence, sparse selector, generator MLE and
final table claims. These timings are excluded from the paper.
