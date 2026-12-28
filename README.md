# SwitchFold

Artifact for **SwitchFold: Code-Agnostic Succinct Polynomial Commitments via Recursive Code Switching**.

[Results](artifact/pcs_comparison/README.md) · [Comparison CSV](artifact/pcs_comparison/comparison.csv) · [Trial data](artifact/pcs_comparison/trials.csv) · [Evaluation guide](ARTIFACT.md) · [Source map](MANIFEST.md)

## Reproduce the paper

Use Linux with Git and Python 3.10 or newer. Run from the repository root.
The output directory must be new.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r artifact/requirements.txt
python3 -B artifact/pcs_comparison/paper.py --out /tmp/switchfold-paper
```

After installing the dependencies, replay runs offline. It verifies the recorded
experiments and exports Figure 2, the experimental tables, numerical macros
and source CSVs. File names match the CCS manuscript. The comparison
covers 47 configurations. Figure 2 plots 19 measured points. The table marks
partial workloads and 11 extrapolations separately.

## Check individual experiments

The three commands below replay the paper measurements. Append `-- build` to
compile the drivers or `-- full` to measure on the reference hardware.
[Hardware requirements and other baselines](ARTIFACT.md) are listed separately.

```sh
cargo bench --locked --manifest-path artifact/quasar_optimization/Cargo.toml
cargo bench --locked --manifest-path artifact/commit_optimization/Cargo.toml
cargo bench --locked --manifest-path artifact/aligned_baselines/Cargo.toml
```

| Implementation | Paper input | Comparison |
| --- | --- | --- |
| QAFold | 2³⁰ Mersenne-127 elements, t = 64 | [Quasar](artifact/quasar_optimization/README.md) and [Ligero-QA](artifact/commit_optimization/README.md) |
| [SPINFold](spinfold/README.md) | 2³⁷ bits, first K = 2²² | [SPIN-Brakedown Turbo and IMT](artifact/aligned_baselines/README.md) |
| [Binary-QAFold](binary-qafold/README.md) | 2³⁰ elements of GF(2¹²⁸) | [Castor](binary-qafold/RESULTS.md) |

These inputs occupy 16 GiB each. Their field and evaluation interfaces differ.
Online prover time is the median of Commit + Open computed within each trial.
Independent evaluation and reusable setup are separate.

## Verify small instances

```sh
python3 -B artifact/qafold_run.py smoke --output /tmp/qafold-smoke
cargo bench --locked --manifest-path spinfold/Cargo.toml
```

The first build downloads pinned dependencies. See the [guide](ARTIFACT.md)
for the binary-field tests and the [baseline inventory](paper_results_ccs/BASELINES.md)
for external implementations.
