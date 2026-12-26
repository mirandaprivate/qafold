# Artifact evaluation guide

## 1. Environment

- Linux or WSL2, Python 3.10+, rustup, and a C/C++ build toolchain. Install
  GNU `time`, `util-linux` (`taskset`), and `numactl` for the paper hardware
  protocol.
- The root toolchain pin is `nightly-2026-03-21`. Use Cargo with `--locked`.
  The initial build fetches pinned registry and Git dependencies.
- Use `artifact/requirements.txt` in a Python virtual environment for the
  pinned plotting dependency (`matplotlib==3.10.8`).
- For SPINFold use x86-64 with AVX2 and PCLMULQDQ, CMake and CTest
  3.20 or later, and GCC 11+ with C++20 and OpenMP.
- Alternatively, build the included [Dockerfile](Dockerfile) for a pinned
  Ubuntu 22.04 container with `nightly-2026-03-21`, Python 3, Matplotlib,
  GNU `time`, `taskset`, and `numactl`:

```sh
docker build -t qafold-artifact .
docker run --rm qafold-artifact python3 -B paper_results_ccs/reproduce.py --out /tmp/ccs-results
docker run --rm qafold-artifact python3 artifact/qafold_run.py smoke --output /tmp/qafold-smoke
```

- The reference host has two Intel Xeon Gold 6342 CPUs, 48 physical cores,
  and approximately 377 GiB RAM. Figure 2 uses 32 physical cores, 16 per
  socket, with interleaved NUMA memory. Choose a machine with sufficient
  RAM for the requested witness size and available cores for the affinity.

## 2. Reviewer workflow

Run these commands from the repository root.

### Reproduce the recorded figure and tables

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r artifact/requirements.txt
python3 -B paper_results_ccs/reproduce.py --out /tmp/switchfold-results
```

The [CCS experiment guide](paper_results_ccs/README.md) distinguishes
target-size measurements, partial timers and extrapolations. The replay
verifies the raw records and regenerates the CSVs, comparison, figure and
TeX inputs. Run its consistency tests with the command below.

```sh
python3 -B paper_results_ccs/test_replay.py
```

For the complete fresh measurements, read the hardware and compiler
requirements first. The command fetches pinned third-party sources and
uses a new Linux directory. Archived and published data stay fixed.

```sh
bash paper_results_ccs/remeasure.sh /tmp/switchfold-new
```

To create a review copy from the source manifest and the CCS evidence
without Git history, run

```sh
python3 -B paper_results_ccs/prepare_review.py /tmp/switchfold-review
```

Inspect the copy before sharing. Exporting a directory does not publish it.

### Verify a small complete QAFold instance

```sh
python3 artifact/qafold_run.py smoke --output /tmp/qafold-smoke
```

The command builds the current source with the pinned dependency graph and
runs the native Mersenne-127 merged benchmark at N = 2^14, t = 64, rate 1/2,
and a 100-bit proximity-query target using two workers. The run receipt,
binary hash, logs, and parsed metrics are recorded in the output directory.
An accepted verification of the deserialized canonical proof and a zero exit
code are required.

For the full QAFold unit test suite (default parallel and single-threaded
`std` builds):

```sh
RAYON_NUM_THREADS=2 cargo test --locked -p brakefold --lib qafold -- --test-threads=1
cargo test --locked --no-default-features --features std -p brakefold --lib qafold -- --test-threads=1
```

### Verify SPINFold or run the generator checks

```sh
cargo bench --locked --manifest-path spinfold/Cargo.toml
cargo bench --locked --manifest-path spinfold/Cargo.toml -- generator
```

The first command checks one complete opening, a deterministic test vector
and rejection of altered inputs. The second compares generator evaluations
and the four table claims with the public encoder. See the
[SPINFold guide](spinfold/README.md) for dependencies. Append
`-- full` to the first command for K = 2²³, `-- direct` for the same
codes and a linear verifier, `-- k24` for K = 2²⁴, or `-- matched`
for the same first commitment as Turbo SPIN-Brakedown. Allow 110 GiB
available memory for any of these 16 GiB inputs. The smaller
`-- matched-check` compares the two commitment paths with 5 GiB free.
The first build downloads pinned sources if the cache is empty.

### Remeasure QAFold alone at width 64

For one trial with the default configuration and no affinity controls, use

```sh
RAYON_NUM_THREADS=32 RUSTFLAGS='-C target-cpu=native' cargo bench --locked -p brakefold --bench experiment_qafold_short_nonacc
```

For three trials with a topology check, explicit placement and receipts, use

```sh
python3 artifact/qafold_run.py paper --dry-run --output /tmp/qafold-plan
python3 artifact/qafold_run.py paper --output /tmp/qafold-paper \
  --cpus 0-15,24-39 --numa-nodes 0,1
```

The paper profile runs only N = 2^30. Each trial times one verification
after deserialization. The CPU and NUMA lists above match the reference host.
Use the corresponding physical cores and memory nodes on another machine.
A single instance already occupies 16 GiB before encoding. See the
[process records](paper_results_ccs/generated/processes.csv) for sampled
peak resident memory and allow additional headroom. Use a new directory
for each run. The standalone driver has no excluded warmup and uses the
native deterministic workload. The full suite adds a warmup, matches
inputs across local implementations and rotates the test order.

## 3. Measurement and source policy

QAFold's prover time includes commitment and merged opening with Decide.
Setup and witness generation are excluded by the benchmark; serialization
and parsing are measured separately. Proof size uses canonical serialized
bytes, divided by 2^20 for MiB. Report the median of the three same-trial
total prover times. The 100-bit proximity-query target is one component of
the security budget.

For SPINFold the timed prover writes the opening bytes. The verifier
reads them and checks every claim. The 32-byte initial commitment and
the fixed public table roots are separate. Reusable preprocessing,
workspace allocation and independent claim evaluation are excluded.
The [paired measurements](paper_results_ccs/generated/spinfold-results.md)
also report timing with the claim and the cost of the generator checks.
At K = 2²³, each of 32 threads encodes one group of 512 messages.
The published distance theorem covers the K = 2²⁴ control and both
shorter codes. It omits 2²³. The sampling estimate for the main
experiment assumes sufficient distance. The ensemble result does not
certify particular seeds.

The CCS QAFold runs use the current hash suite and transcript order.

- The current native short-field implementation uses BLAKE3 throughout
  (Merkle commitments, transcript challenges, row sampling, parameter/setup
  digests, and QA generator derivation) and binds each round's next carry
  root (or terminal vector digest at the base level) into the transcript
  **before** deriving the row-selection challenge. This closes the
  commit-before-query requirement across merged (`ShortQaNonaccPC`),
  separate (`ShortQaFoldPC::prove_decide`), and legacy generic (`QaFoldPC`)
  implementations. Native proof tags are `QFSHORT4`, `QFSDCID4`, and
  `QFSNACC4`.
- The `artifact/qafold_run.py paper` command measures the current
  implementation with 32 workers. The CCS replay keeps the archived
  comparison records separate from new timings.

Functional acceptance, commit-before-query binding-order, and tamper-rejection
unit tests exercise the native and generic implementations. They give no
independent security guarantee.

## 4. Repository organization and third-party notices

The repository includes the local SwitchFold, QAFold, SPINFold and BrakeFold sources and
all data for offline replay. Building from scratch requires Cargo downloads.
Remeasuring external implementations also fetches third-party repositories. See [MANIFEST.md](MANIFEST.md) for the full
directory and paper-section map.

Third-party licensing and attribution notices are preserved alongside their
components (`LICENSE_MIT`, `poly-commit/LICENSE-*`, `plonkish/LICENSE`,
`plonkish/UPSTREAM.md`, `whir/LICENSE-*`, `whir/UPSTREAM.md`). Because no
redistribution license was established for upstream DeepFold, its source is
omitted from this repository; an optional external comparison scaffold is
provided under [artifact/optional-deepfold/](artifact/optional-deepfold/README.md).

Cite the paper title from [README.md](README.md) when using this artifact.
