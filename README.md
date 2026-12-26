# SwitchFold with QAFold and SPINFold

This repository accompanies **SwitchFold: Code-Agnostic Succinct Polynomial
Commitments via Recursive Code Switching**. Both implementations commit to
16 GiB and finish the generator checks within one opening. They use rate
1/2 and direct interleaving. Their evaluation fields and input types differ.

| Implementation | Input | Generator reduction | Small verified run |
|:--|:--|:--|:--|
| [QAFold](#run-qafold) | 2³⁰ Mersenne-127 elements, width 64 | QA diagonals and Walsh–Hadamard transforms | `python3 artifact/qafold_run.py smoke --output /tmp/qafold-smoke` |
| [SPINFold](#run-spinfold) | 2³⁷ packed bits, evaluation in GF(2¹²⁸) | Turbo SPIN prefix matrices and packet permutation | `cargo bench --locked --manifest-path spinfold/Cargo.toml` |

## Read the results

- [Complete comparison and notes](paper_results_ccs/generated/comparison.md) groups
  Mersenne-127, binary and other inputs in one table. An ≈ marks an extrapolation.
  A dash means a phase was unavailable or outside the timer.
- [Figure 2](paper_results_ccs/generated/pcs-m127.pdf) shows selected measured
  openings at the target size. The [baseline audit](paper_results_ccs/BASELINES.md)
  records differences in the claims, implementations and thread counts.
- [SPINFold results](paper_results_ccs/generated/spinfold-results.md) compare
  K = 2²³ with a linear verifier, K = 2²⁴ and a separate K = 2¹⁸
  experiment that matches Turbo SPIN-Brakedown's first commitment.
- [Reproduction guide](paper_results_ccs/README.md) describes the source
  revisions, raw records, projections and full remeasurement.
- [Artifact guide](ARTIFACT.md) covers installation, Docker, smoke tests and
  licensing. [Source map](MANIFEST.md) links the paper to the Rust and C++ sources.

## Replay the data

Use Python 3.10 or later on Linux or WSL2. From the repository root, install
the plotting dependency and regenerate the tables and figure in a new directory.

```sh
python3 -m pip install -r artifact/requirements.txt
python3 -B paper_results_ccs/reproduce.py
```

The replay reads the supplied logs, verifies the source manifest and produces
`runs/ccs-replay/`. No large machine, Rust installation or network access is
required after the Python packages are installed. Pass `--out` for another run.

## Run QAFold

Install rustup, Git and a C/C++ toolchain. The workspace pins
`nightly-2026-03-21` and the Cargo dependency graph. For a small functional
check with a complete verification, use a fresh output directory.

```sh
python3 artifact/qafold_run.py smoke --output /tmp/qafold-smoke
```

The following benchmark is large. It runs one trial at 2³⁰ M127 elements
(16 GiB before encoding). Use a high-memory host. Start with no benchmark
environment overrides.

```sh
RAYON_NUM_THREADS=32 RUSTFLAGS='-C target-cpu=native' cargo bench --locked -p brakefold --bench experiment_qafold_short_nonacc
```

This command does not set CPU affinity. The recorded comparison uses three
trials after a warmup, a common 32-core budget for parallel jobs and matched
inputs for the local controls. The [full procedure](paper_results_ccs/README.md)
also records memory use and thread activity. We distinguish the 100-bit
proximity sampling target from the total error budget.

## Run SPINFold

Use x86-64 Linux or WSL2 with AVX2, PCLMULQDQ, GCC 11+, OpenMP and
CMake 3.20+. The first command builds the pinned libraries and verifies
a small instance. The second tests the generator reduction independently.

```sh
cd spinfold
cargo bench
cargo bench -- generator
```

For the full workload use `cargo bench -- full` in the same directory.
The default first level uses K = 2²³, 32 independent encoder calls
and 2 KiB per leaf. The distance assumption at this unlisted length is
conditional. Use `cargo bench -- k24` for the published-length control,
`cargo bench -- direct` for a linear verifier at K = 2²³, or
`cargo bench -- matched` for the Turbo SPIN-Brakedown layout.
Full runs require at least 110 GiB free RAM. See [implementation and timing details](spinfold/README.md).
