# Evaluating SwitchFold

## Environment

- Linux or WSL2, Git, Python 3.10+, rustup, and a C/C++ build toolchain. Install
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
docker run --rm qafold-artifact python3 -B artifact/pcs_comparison/paper.py --out /tmp/ccs-results
docker run --rm qafold-artifact python3 artifact/qafold_run.py smoke --output /tmp/qafold-smoke
```

- The reference host has two Intel Xeon Gold 6342 CPUs, 48 physical cores,
  and approximately 377 GiB RAM. The main comparisons use 32 physical cores, 16 per
  socket, with interleaved NUMA memory. Choose a machine with sufficient
  RAM for the requested witness size and available cores for the affinity.

## Replay

Activate a Python environment with `python3 -m pip install -r artifact/requirements.txt`.
Keep Python assertions enabled. From the repository root run

```sh
python3 -B artifact/pcs_comparison/build.py --check
python3 -B artifact/pcs_comparison/paper.py --out /tmp/switchfold-paper
(cd /tmp/switchfold-paper && sha256sum -c SHA256SUMS)
```

The first command checks source fingerprints, process records, proof
acceptance where recorded, and the generated comparison. The second
repeats the checks and produces all manuscript inputs in a fresh directory.

| Output | Use |
| --- | --- |
| `fig/pcs-m127.pdf` and `.png` | Figure 2 |
| `table-controls.tex` | M127 timing breakdown |
| `table-spinfold.tex` | Direct and recursive generator checks |
| `table-m127.tex` | Complete comparison and measurement notes |
| `table-estimates.tex` | Extrapolation checks |
| `experiment-values.tex` | Text and SPINFold layout table |
| `fig/source/csv/` | Comparison, trials, plot data and supporting checks |

The [comparison](artifact/pcs_comparison/README.md) lists times in seconds,
verifier times in milliseconds and openings in MiB. Independent claim
evaluation is excluded. We add Commit and Open before taking medians.
The opening includes finalization and omits the initial commitment unless
the table notes a different interface. The [baseline notes](paper_results_ccs/BASELINES.md)
identify single-thread runs, smaller measured inputs and partial checks.

## Check the implementations

```sh
cargo test --locked --lib -p brakefold -p fsproof
python3 -B artifact/qafold_run.py smoke --output /tmp/qafold-smoke
cargo bench --locked --manifest-path spinfold/Cargo.toml
cargo bench --locked --manifest-path spinfold/Cargo.toml -- generator
(cd binary-qafold && python3 -B prepare.py && cargo test --release --locked)
```

The QAFold check verifies a complete opening at 2¹⁴ elements. The SPINFold
checks exercise proof verification, malformed proofs and the generator
maps. Binary-QAFold's preparation command materializes the pinned Castor
library. To test that modified records are rejected, run

```sh
for suite in paper_results_ccs artifact/{aligned_baselines,commit_optimization,quasar_optimization}
do
    python3 -B "$suite/test_replay.py"
done
```

## Remeasure

Use a Linux host with the reference CPU layout and NUMA permissions.
Run one suite at a time. The paired drivers pin 32 workers to CPUs 0–15
and 24–39 and reserve CPU 16 for observation. They check available
memory before each process. Plan for at least 154 GiB free. The M127
commitment and packed-bit builds use AVX-512 IFMA. The packed-bit suite
also requires VBMI, GFNI and VPCLMULQDQ.

```sh
cargo bench --locked --manifest-path artifact/quasar_optimization/Cargo.toml -- full
cargo bench --locked --manifest-path artifact/commit_optimization/Cargo.toml -- full
cargo bench --locked --manifest-path artifact/aligned_baselines/Cargo.toml -- full
```

Each driver writes its own work directory. Use `-- build` in place of
`-- full` for compilation only. The studies discard one warmup per
configuration and retain six timed trials. The main QAFold row comes from
the Quasar pair. The separate shared-kernel experiment supplies the
Ligero-QA row and the QAFold Commit control in the text.

For the Castor comparison use the [binary driver](binary-qafold/README.md).
After `prepare.py` on the reference host, run

```sh
cd binary-qafold
taskset -c 0-15,24-39 numactl --interleave=0,1 cargo bench --locked --bench compare -- --m 30 --threads 32 --pairs 6 > fresh.csv 2> fresh.log
python3 -B summarize.py fresh.csv
```

For third-party measurements and the layout and generator studies see
[paper_results_ccs](paper_results_ccs/README.md). That suite requires
additional toolchains and up to 356 GiB of available memory. The logs
marked `archive` and published reference numbers are replayed from the
supplied files.

## Review copy and licensing

Run `python3 -B paper_results_ccs/prepare_review.py /tmp/switchfold-review`
from the repository root to copy the listed sources and evidence into
a new directory. The copy excludes Git metadata, dependency caches and
build outputs. Run the replay from that directory to verify the copy.

Third-party licensing and attribution notices are preserved alongside their
components (`LICENSE_MIT`, `poly-commit/LICENSE-*`, `plonkish/LICENSE`,
`plonkish/UPSTREAM.md`, `whir/LICENSE-*`, `whir/UPSTREAM.md`). Because no
redistribution license was established for upstream DeepFold, its source is
omitted from this repository. An optional external comparison scaffold is
provided under [artifact/optional-deepfold/](artifact/optional-deepfold/README.md).

Cite the paper title from [README.md](README.md) when using this artifact.
