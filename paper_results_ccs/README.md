# Reproducing the SwitchFold comparison

Start with the [comparison and notes](generated/comparison.md),
[Figure 2](generated/pcs-m127.pdf) or the [implementation audit](BASELINES.md).
We evaluate a complete opening on 16 GiB of input with QAFold at 2³⁰
Mersenne-127 elements and t = 64, and with SPINFold at 2³⁷ packed bits.
The two statements have different evaluation fields. The comparison also
includes other representations and partial workflows.

## Replay the supplied data

From the project root on Linux or WSL2 with Python 3.10 or later, use

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r artifact/requirements.txt
python3 -B paper_results_ccs/test_replay.py
python3 -B paper_results_ccs/reproduce.py
```

Replay works offline once Matplotlib is installed. No Rust build, Julia
installation or server is needed. The default output directory is
`runs/ccs-replay`. Give `--out /tmp/switchfold-new-output` for a second run.
The destination must be new and outside this evidence directory.
Keep Python assertions enabled. The tests check malformed records as well
as successful cases. Replay verifies the bundled SHA-256 inventory and
the native code against `sources.json` and `spinfold-sources.json`, parses accepted trials and recomputes
the tables, figure, errors and cross-checks. These checks detect changes
relative to the supplied evidence. Replay alone cannot re-execute a verifier
or authenticate the original clock.

For a local review copy without Git history or the older study, run
`python3 -B paper_results_ccs/prepare_review.py /tmp/switchfold-review`.
The destination must be new and outside the repository. Inspect the local
contents before uploading. This command performs no upload.

## Where to look

| Path | Contents |
|---|---|
| [comparison.csv](generated/comparison.csv) | One row per implementation or variant, with status, origin, scope, input units, workers and timing boundaries |
| [trials.csv](generated/trials.csv) | Per-trial measurements, including smaller inputs and no artificial target-size trials |
| [measured.csv](generated/measured.csv) | Summary at each observed size for the main table |
| [processes.csv](generated/processes.csv) | CPU masks, peak process thread counts, sampled RSS and elapsed time including warmups |
| [SPINFold, linear verifier and K = 2²⁴](generated/spinfold-results.md) | Same initial root and evaluation, [trials](generated/spinfold-trials.csv), [medians](generated/spinfold-summary.csv), [processes](generated/spinfold-processes.csv) and [generator checks](generated/spinfold-generators.csv) |
| [SPIN results](generated/spin-results.md) | Same-host SPIN-Brakedown results, both row lengths, independent evaluation, [trials](generated/spin-trials.csv), [medians](generated/spin-comparison.csv) and [CPU records](generated/spin-processes.csv) |
| [schedule.csv](generated/schedule.csv) | Recomputed QAFold level sizes, distances and sampling counts |
| [projection-diagnostics.csv](generated/projection-diagnostics.csv) | Fit values, largest observed size, input multiplier, withheld prediction, signed error and alternative scaling |
| [reference-check.csv](generated/reference-check.csv) | Matched statistics and communication conventions for paper and release comparisons |
| [pcs-m127.csv](generated/pcs-m127.csv) | Selected measured points in the plot, in display order |
| [table-m127.tex](generated/table-m127.tex) | Full table including the Notes block |
| [Matched Turbo layout](generated/spinfold-layout-summary.csv) | Same commitment at K = 2¹⁸ with separate [trials](generated/spinfold-layout-trials.csv) and [process records](generated/spinfold-layout-processes.csv) |
| [table-controls.tex](generated/table-controls.tex), [table-spinfold.tex](generated/table-spinfold.tex), [table-estimates.tex](generated/table-estimates.tex), [experiment-values.tex](generated/experiment-values.tex) | Matched controls, extrapolation checks and numerical macros used by the paper |
| `data/` | Process logs, command receipts, executable digests, CPU samples, native benchmark CSVs and build descriptions |
| [limits/](limits/bitz-37-0.log) | Rejected BitZ request, retained to document the supported size range and excluded from trial measurements |
| `diagnostics/` | Separate checks of configuration or shared-host effects, excluded from the target-size trial pool |
| `archive/` | Selected records from the earlier study and their provenance |
| `published/` | Reference data with published or upstream measurements |
| `drivers/`, [revisions.json](revisions.json), [locks.json](locks.json) | Integration files, upstream revisions and dependency fingerprints used by the suite |

Time units in the summary are seconds for the prover and milliseconds for
the verifier. Opening bytes are divided by 2²⁰ for MiB. We sum Commit and
Open in each trial and take the median of those sums. Separately reported
stage medians can have a different sum. Setup and any standalone computation
of a supplied evaluation are separate columns in the local controls.
The QAFold opening computes its claimed value and includes Decide. For
implementation-specific inclusions and exclusions see [BASELINES.md](BASELINES.md).

## Interpreting the notes

- M127 uses 16 bytes per element. Committing to 2³⁰ such elements, 2³⁷
  bit-packed Boolean coefficients, 2³² binary 32-bit symbols or 2³⁰ binary
  128-bit symbols covers 16,384 MiB. Equal input volume does not give
  identical polynomials or claims. Other field sizes retain their own
  representation and input counts.
- A dagger in the paper and ≈ in Markdown mark projected cells. In the CSV
  these rows have `status=projected` and zero target-size trials. The last
  column gives the range of measured exponents and the desired exponent.
  The first and last points determine the scaling law. The two smaller
  points predict the withheld largest point in a separate check. For
  example, 24–28 → 30 uses exponents 24, 26 and 28. The alternative model
  in the diagnostics quantifies sensitivity to the scaling assumption.
  Neither the check nor the alternative gives a confidence interval.
- BitZ supports up to 2³⁵ one-bit coefficients. Its 31–35 → 37 row
  projects from 2³¹, 2³³ and 2³⁵ at 32 workers with the same profile.
- SPINFold uses Turbo SPIN with message lengths 2²³, 2¹⁸ and 2¹⁴.
  We check that all 32 workers complete a first-level encoding task
  and that the linear verifier receives the same initial commitment.
  The 2²³ distance is an assumption. The published finite-length table
  covers the 2²⁴ control and both shorter codes. A separate 2¹⁸
  comparison matches the first commitment of Turbo SPIN-Brakedown.
- SPIN-Brakedown uses 32 workers at the full 2³⁷-bit input length.
  We use the authors' SPIN library in our own PCS implementation.
  The [reference rows](published/spin.csv) only enter the 512 MiB check.
  The paper uses the longer row length, K = 2¹⁸, for both IMT and Turbo.
- The main plot omits projections and component-only interfaces. A blank
  metric in CSV or a dash in the table never indicates zero cost. The input
  normalization, worker budget and proof convention matter when comparing rows.

## Run only QAFold

With Git, a C/C++ build toolchain and rustup installed, use a functional
check before attempting a 16 GiB input.

```sh
python3 artifact/qafold_run.py smoke --output /tmp/qafold-smoke
```

The functional check uses 2¹⁴ elements, width 64 and two threads. It contributes
no measurement to the comparison. For a single large native run, start with
no other benchmark overrides and use

```sh
RAYON_NUM_THREADS=32 RUSTFLAGS='-C target-cpu=native' cargo bench --locked -p brakefold --bench experiment_qafold_short_nonacc
```

The benchmark performs commitment, merged opening, serialization and
verification after deserialization. This invocation alone does not set CPU
placement. For standalone three-trial receipts with a physical-core mask
and NUMA policy, install `time`, `taskset` and `numactl` and run

```sh
python3 artifact/qafold_run.py paper --output /tmp/qafold-standalone --cpus 0-15,24-39 --numa-nodes 0,1
```

The standalone driver uses the standard witness generator. For the matched
control input, excluded warmup and rotated ordering, use the suite below.

## Run only SPINFold

Use the [C++20 implementation](../spinfold/README.md) through Cargo.
From the repository root the verified 2²⁵-bit case and generator checks are

```sh
cargo bench --locked --manifest-path spinfold/Cargo.toml
cargo bench --locked --manifest-path spinfold/Cargo.toml -- generator
```

For a single 2³⁷-bit trial run one of these on a host with at least
110 GiB available memory.

```sh
cargo bench --locked --manifest-path spinfold/Cargo.toml -- full
cargo bench --locked --manifest-path spinfold/Cargo.toml -- direct
cargo bench --locked --manifest-path spinfold/Cargo.toml -- k24
cargo bench --locked --manifest-path spinfold/Cargo.toml -- matched
```

The first two run K = 2²³ with a reduced and a linear verifier,
respectively. The next two use the reduced verifier at K = 2²⁴ and
K = 2¹⁸. For a 2³²-bit equality check add `-- matched-check` to the
small command. It needs 5 GiB of free memory.

The full suite uses a fixed CPU mask and NUMA interleaving.
[The main driver](spinfold_runs.py) rotates three configurations over a
warmup and three measured seeds. [The audit](spinfold_audit.py) checks
the build, trial pairing, worker counts, wire sizes and 2³²-bit vectors.
The main process table includes only four SPINFold runs at K = 2²³.
The dedicated log includes all 12 runs and three correctness checks.
[The layout driver](spinfold_layout.py) alternates two implementations
at K = 2¹⁸ over eight more runs. It also compares the full encoded data
and tree on one seed and checks a smaller opening. [Its audit](layout_audit.py)
keeps these results separate. Only trials 1–3 enter the medians.

## Run only SPIN-Brakedown

On the reference Linux CPU topology, use a fresh scratch directory.

```sh
python3 -B paper_results_ccs/spin.py --run /tmp/spin-brakedown
```

This command uses Git, Python 3.10 or newer, CMake 3.20 or newer, Make, GCC/G++ 11
or newer with C++20 and OpenMP, and util-linux. It fetches the pinned
SPIN revision and uses BLAKE3 1.8.5 from Cargo's cache or crates.io.
It checks the source hashes, builds the encoder, runs the upstream
CTest suite and measures 12 cases. Allow at least 110 GiB free RAM.
Use the AVX-512, GFNI and VBMI host described below for similar performance.
The results appear in `/tmp/spin-brakedown/generated/spin-results.md`.
The replay command above regenerates these tables from the supplied logs.

For each of two encoders and K in {2¹⁶, 2¹⁸}, the driver runs one core
and 32 cores at 512 MiB, then 32 cores at 16 GiB. Each case has one
excluded check followed by three timed processes. It uses different
deterministic inputs across trials, with the same seed for the paired
cases. The [driver](drivers/spin/spin_pcs.cpp) emits both an evaluation
claim and digests to check agreement across worker counts. Only the
eight processes at 16 GiB and K = 2¹⁸ enter the main process audit.
The full set of 48 is in the SPIN-specific records.
We compare every 512 MiB check at trial zero with the [AVX2 test
vectors](drivers/spin/avx2-check.csv) produced on a separate Core i7-8700K.
The [server CTest summary](drivers/spin/server-ctest.log) records the
upstream library tests on the Xeon host.

## Remeasure the fresh rows

Use a Linux x86-64 host with the reference topology, permissions for
`sched_setaffinity` and interleaved memory placement, and enough free RAM.
The dual Xeon Gold 6342 host has 48 physical cores, 96 logical CPUs and
377 GiB RAM. We select CPUs 0–15 and 24–39, one per physical core on two
sockets. The process observer runs on CPU 16 and the host counters use
CPU 17. LaBinius runs on CPU 3 alone. Plan for at least 356 GiB of available
memory. BaseFold checks for 344 GiB. The FRI-Binius process reached about
327 GiB sampled resident memory on a 16 GiB input.
The Boolean Plonky3 and BitZ jobs cap virtual address space at 348 and 341 GiB,
respectively. They lower the cap as needed to preserve 8 and 11 GiB of headroom.
A failure due to a cap is not a successful run.
For memory and runtime planning consult [processes.csv](generated/processes.csv).
Allow extra space for compilers, fresh checkouts, dependency caches and build trees.
An ordinary container may prohibit the NUMA policy.

In addition to Python and the plotting dependency, install Git, a C/C++
toolchain with C++20 and OpenMP, CMake 3.20 or newer, Make, GNU coreutils, util-linux, rustup with `nightly-2026-03-21`,
`1.95.0` and `1.98.1`, and Julia 1.11.2 on PATH. Fetching pinned revisions
and dependencies requires network access. The destination must be on a
Linux filesystem outside the checkout and must not exist yet.

```sh
bash paper_results_ccs/remeasure.sh /tmp/switchfold-new
```

The script stages disposable sources, verifies upstream revisions and
lockfiles, builds binaries and executes the jobs sequentially. It keeps
the checkout unchanged. The fresh trial records go into
`/tmp/switchfold-new/data`. The regenerated comparison goes into
`/tmp/switchfold-new/generated`. The published anchors and archived
measurements are held fixed. To repeat just the analysis of that new run, use

```sh
python3 -B paper_results_ccs/reproduce.py --data /tmp/switchfold-new/data --out /tmp/switchfold-second-replay
```

The additional configuration checks in `diagnostics/` stay fixed.
For a second complete block of local M127 controls on the same installation,
change to the new suite directory and invoke `python3 -B repeat_native.py`.
Use a machine with no other experiment running. The driver requires a prior
successful native block and matching executables. It writes `replication/`,
with separate load counters, one warmup and three timed passes. We do not
replace individual results with faster ones. The [diagnostic comparison](generated/diagnostic-comparison.csv)
lists both blocks. Our selection rule keeps the first block unless only the
second meets the low-activity criterion in `sensitivity.py`. All 24 measured
processes in a qualifying block must have at least 80% time coverage and
an average of fewer than two busy sibling logical CPUs.

Read the job logs if a required check fails. Missing or failed trials
cannot silently replace a timing. System load, memory bandwidth, CPU
frequency and software differences affect timing even with the same
worker count. The script does not promise an exclusive host or identical
timings. Inspect the results before using updated numerical macros with
the paper's prose.
