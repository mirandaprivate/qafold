# Artifact source and data map

## Reviewer-facing entry points

| Path | Purpose |
|---|---|
| [README.md](README.md) | Project overview and quick start |
| [ARTIFACT.md](ARTIFACT.md) | Environment setup, Docker usage, validation, and benchmarking |
| [Dockerfile](Dockerfile), `.dockerignore` | Pinned Ubuntu 22.04 + Rust nightly + Matplotlib container |
| [artifact/qafold_run.py](artifact/qafold_run.py) | QAFold smoke and 32-core runner at N = 2^30 |
| [spinfold/](spinfold/README.md) | C++20 binary implementation with its own Cargo benchmark entry point |
| [artifact/QAFOLD_VALIDATION.md](artifact/QAFOLD_VALIDATION.md) | Current verification and smoke receipts |
| [artifact/requirements.txt](artifact/requirements.txt) | Pinned plotting dependency (`matplotlib==3.10.8`) |
| [artifact/optional-deepfold/](artifact/optional-deepfold/README.md) | Optional external DeepFold comparison scaffold (source omitted due to missing upstream license) |
| [paper_results_ccs/](paper_results_ccs/README.md) | CCS evaluation, measurements, comparison scripts, Figure 2 and tables |
| `Cargo.toml`, `Cargo.lock`, `rust-toolchain.toml` | Rust workspace, pinned lockfile, and `nightly-2026-03-21` compiler pin |
| `LICENSE_MIT` and component notices | Licensing and upstream attribution |

## QAFold source map by paper section

| Paper section | Source path under `brakefold/src/qafold/` | Responsibility |
|---|---|---|
| Section 3: Recursive Code Switching | `pcs/opening.rs`, `pcs/row_commit.rs` | Commitment, authenticated row queries, BLAKE3 transcript, and recursive opening (`QFSHORT4`) |
| Section 4: Proving Generator-Matrix MLE Claims | `pcs/decide/` | Fixed setup commitments, generator reductions, recursive carry, Decide driver, and canonical wire encoding (`QFSDCID4`) |
| Section 4: Putting Everything Together | `pcs/merged/protocol.rs`, `pcs/merged/m127_tests.rs` | Merged per-level opening and Decide (`QFSNACC4`) and Mersenne-127 end-to-end tests |
| Section 5: QA-code instantiation | `code/rank_one.rs`, `code/short.rs` | QA code construction, recursive code parameters, encoding, and blocked WHT |
| Section 5: Concrete field and distance bounds | `code/mersenne127.rs`, `code/distance.rs` | Mersenne-127 arithmetic, canonical codecs, and the appendix on nonzero-frequency proximity bounds |
| Section 6: Implementation | `encoding/` | Row-major streaming encoder, AVX-512 / AVX2 butterflies, and huge-page hints |
| Earlier generic interface | `legacy/pcs.rs` | Generic `QaFoldPC` over arbitrary Arkworks prime fields |

The public Rust module paths (`qafold`, `qafold_short`,
`qafold_short_pc`, `qafold_short_nonacc`, `qafold_row_major`, and
`qafold_pc`) and Cargo benchmark targets are preserved through
`brakefold/src/mod.rs`.

## SPINFold source map

| Paper component | Implementation |
|:--|:--|
| Section 5, packed Boolean tables | [Packed row commitments](spinfold/src/matrix.hpp) and [recursive opening](spinfold/src/spinfold.cpp) |
| Generator reduction appendix | [State factorization](spinfold/src/structure.hpp), [routing](spinfold/src/route.hpp), [sumchecks](spinfold/src/reduction.hpp) and [table opening](spinfold/src/tables.hpp) |
| Independent generator checks | [Reference comparisons](spinfold/src/check_generator.cpp) |
| Identical initial commitment at K = 2¹⁸ | [Byte comparison](spinfold/tests/compare_commit.cpp), [runner](paper_results_ccs/spinfold_layout.py) and [audit](paper_results_ccs/layout_audit.py) |
| Section 6 and matched verifier control | [Trial runner](paper_results_ccs/spinfold_runs.py), [audit](paper_results_ccs/spinfold_audit.py) and [measurements](paper_results_ccs/generated/spinfold-results.md) |

## Workspace crates and benchmarks

| Path | Role |
|---|---|
| `brakefold/bench/experiment_qafold_short_nonacc.rs` | Primary Section 6 merged QAFold benchmark |
| `brakefold/bench/experiment_qafold_short.rs` | Separate QAFold opening and Decide benchmark |
| `brakefold/bench/experiment*.rs` | BrakeFold (separate & merged), Quasar, FACS, Ligero-QA, and TensorSwitch benchmarks |
| `atomic_proof/`, `composite/`, `mat/`, `fsproof/`, `poly-commit/` | Shared inner-product/MultiEval protocols, matrices, transcripts, and PCS baselines |
| `plonkish/`, `whir/` | Local comparator dependencies and upstream attribution records |

## Data lifecycle

`paper_results_ccs/` contains the primary [comparison and notes](paper_results_ccs/generated/comparison.md).
The files `sources.json`, `spinfold-sources.json` and `SHA256SUMS` bind the local code and evidence.
`data/` contains the new observations. `archive/` holds the selected earlier logs.
`published/` holds external comparison data. `drivers/` provides benchmark adapters.
`generated/` contains CSV, Markdown, PDF, PNG and LaTeX outputs. A fresh
replay checks the original files and writes to a separate directory.

Fresh benchmark runs write to a new directory
outside the tree (e.g., `/tmp/qafold-smoke`) or under `runs/` (ignored by Git).
