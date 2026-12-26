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

Use `cargo bench -- full` for the paper's 16 GiB input. Each full-size
command verifies one trial and checks for at least 110 GiB available RAM.

| Command | Input | What it checks |
|:--|:--|:--|
| `cargo bench -- full` | 2³⁷ bits | SPINFold at K = 2²³ with 32 parallel stripes |
| `cargo bench -- direct` | 2³⁷ bits | Same first commitment, linear generator verifier |
| `cargo bench -- k24` | 2³⁷ bits | K = 2²⁴ with 16 parallel stripes |
| `cargo bench -- matched` | 2³⁷ bits | K = 2¹⁸, same first commitment as Turbo SPIN-Brakedown |
| `cargo bench -- matched-check` | 2³² bits | Compare all encoded bytes and tree nodes, then test the opening. Allow 5 GiB free. |
| `cargo bench -- generator` | 24 cases | Independent tests of the local, routing and state maps |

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
| 0 | 2²³ | 16,384 binary | 0 |
| 1 | 2¹⁸ | 32 extension-field | 1,536 |
| 2 | 2¹⁴ | 16 extension-field | 1,024 |

K counts input symbols in one column. Each column encodes to 2K
symbols. For a fixed 2³⁷-bit input, K = 2²³ gives 2¹⁴ columns and
2²⁴ encoded rows of 2 KiB each. One call processes 512 columns. This
gives 32 independent calls, one per worker. The K = 2²⁴ control has
half as many calls and twice as many rows of 1 KiB each. Both encode
32 GiB. The first-level table and the later reductions also change,
so this comparison measures the combined effect of changing K.

The generator factors as G = D Π B. In the state update on blocks of
64 coordinates let P₀ = I, Pᵢ₊₁ = Mᵢ Pᵢ and Qᵢ = Pᵢ₊₁⁻¹. Block (i,j) of
D equals I for i = j, A Pᵢ Qⱼ Aᵀ for j < i, and zero for j > i. State
continues across regions. A generator claim reduces to four linear
queries on public tables for B, the packet addresses, P and Q. The
first reduction combines five disjoint address-bit pairs and the
second combines eight. Their routing sumchecks have degrees 18 and 10.
The queries share the next witness opening. The verifier holds the
public setup roots and encodes only the final 2¹⁴-element message.
The linear control recomputes both earlier generator evaluations and
skips both auxiliary commitments.

The public seeds 17 and 41 make the experiment deterministic. Derive
the table roots independently of the prover. The prototype uses the
resulting roots in a separate verifier state. This is research code.
The [finite-length bound](https://github.com/ladnir/spin_codes/blob/720d18b10c4280aececbd04dab731cba983613e6/research/paper/turbo_spin.tex#L42-L77)
covers 2²⁴, 2¹⁸ and 2¹⁴ under the ideal setup distribution. The
published list omits 2²³. At that length we assume relative distance
above 0.1 and set `listed_lengths=false`. Even a listed length gives
an ensemble bound only. No timing run certifies an individual seed.
Each level samples 2,045 distinct rows. Conditional on disagreement
on at least a 0.03333 fraction of rows, the probability of missing
all differences is at most (1 − 0.03333)²⁰⁴⁵ < 2⁻¹⁰⁰. This per-level
bound excludes setup failure, the other algebraic checks and Fiat–Shamir.

## Reading the results

[Results and controls](../paper_results_ccs/generated/spinfold-results.md)
give three measured trials per variant after one warmup. We rotate
the two K = 2²³ paths and the K = 2²⁴ control under the same
32-physical-core affinity mask and interleaved memory policy. The two
K = 2²³ paths have identical initial commitments and evaluations.
A separate experiment alternates SPINFold and Turbo SPIN-Brakedown
at K = 2¹⁸ and checks equal commitments for every seed. See the [experiment guide](../paper_results_ccs/README.md)
for replay and remeasurement.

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
through 24 and the main exponent 23 across the local and server tests. They compare the forward and
transposed maps, prefix recurrence, sparse selector, generator MLE and
final table claims. These timings are excluded from the paper.
