# Source and data map

## Paper inputs

| Evidence | Driver or directory |
| --- | --- |
| Complete comparison and trial CSV | [build.py](artifact/pcs_comparison/build.py) |
| Figure 2 and experimental tables | [paper.py](artifact/pcs_comparison/paper.py) and [plot.py](artifact/pcs_comparison/plot.py) |
| QAFold and Quasar | [quasar_optimization](artifact/quasar_optimization/) |
| QAFold Commit and Ligero-QA | [commit_optimization](artifact/commit_optimization/) |
| SPINFold and SPIN-Brakedown | [aligned_baselines](artifact/aligned_baselines/) |
| Binary-QAFold and Castor | [binary-qafold](binary-qafold/) |
| Baselines, SPINFold ablations, projections and reference checks | [paper_results_ccs](paper_results_ccs/README.md) |

Each study contains its recorded inputs and the command for verifying them.
[Artifact instructions](ARTIFACT.md) cover replay and fresh measurements.

## QAFold source map by paper section

| Paper section | Source path under `brakefold/src/qafold/` | Responsibility |
|---|---|---|
| Section 3: Recursive Code Switching | `pcs/opening.rs`, `pcs/row_commit.rs`, `pcs/batch_hash.rs` | Commitment, authenticated row queries, BLAKE3 transcript, and recursive opening (`QFSHORT4`) |
| Section 4: Proving Generator-Matrix MLE Claims | `pcs/decide/` | Fixed setup commitments, generator reductions, recursive carry, Decide driver, and canonical wire encoding (`QFSDCID4`) |
| Section 4: Putting Everything Together | `pcs/merged/protocol.rs`, `pcs/merged/m127_tests.rs` | Merged per-level opening and Decide (`QFSNACC4`) and Mersenne-127 end-to-end tests |
| Section 5: QA-code instantiation | `code/rank_one.rs`, `code/short.rs` | QA code construction, recursive code parameters, encoding, and blocked WHT |
| Section 5: Concrete field and distance bounds | `code/mersenne127.rs`, `code/distance.rs` | Mersenne-127 arithmetic, canonical codecs, and the appendix on nonzero-frequency proximity bounds |
| Section 6: Implementation | `encoding/` | Retained systematic columns, tiled parity rows, SIMD transforms and projections, and huge-page hints |

## SPINFold source map

| Paper component | Implementation |
|:--|:--|
| Section 5, packed Boolean tables | [Packed row commitments](spinfold/src/matrix.hpp) and [recursive opening](spinfold/src/spinfold.cpp) |
| Generator reduction appendix | [State factorization](spinfold/src/structure.hpp), [routing](spinfold/src/route.hpp), [sumchecks](spinfold/src/reduction.hpp) and [table opening](spinfold/src/tables.hpp) |
| Independent generator checks | [Reference comparisons](spinfold/src/check_generator.cpp) |
| Layout comparison at K = 2²⁴ | [Byte comparison](spinfold/tests/compare_commit.cpp), [runner](paper_results_ccs/spinfold_layout.py) |
| Generator checks | [Trial runner](paper_results_ccs/spinfold_runs.py), [audit](paper_results_ccs/spinfold_audit.py) and [measurements](paper_results_ccs/generated/spinfold-summary.csv) |

## Supporting code

The Rust benchmark targets reside in `brakefold/bench/`. `atomic_proof/`,
`composite/`, `mat/` and `fsproof/` provide shared operations. `poly-commit/`,
`plonkish/` and `whir/` contain local baseline code and dependencies.
[Binary-QAFold](binary-qafold/src/binary_qafold.rs) and
[its comparison driver](binary-qafold/compare.rs) use a separate Cargo
workspace with the Castor revision pinned in [prepare.py](binary-qafold/prepare.py).

[Source hashes](paper_results_ccs/sources.json) cover native inputs. The
[profile descriptions](paper_results_ccs/profiles/inputs.json) select the
source differences required by the paper's configurations.
[External revisions](paper_results_ccs/revisions.json) and
[lockfiles](paper_results_ccs/locks.json) identify the baseline dependencies.

[The review manifest](artifact/REVIEW.sha256) lists documentation, packaging
files and the checksums of the study manifests. The [copy command](paper_results_ccs/prepare_review.py)
combines that list with the native source hashes and the five study
manifests. Only these files enter a review copy.
