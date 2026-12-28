# CCS baselines and supporting experiments

For the full 47-row comparison, Figure 2 and the paper tables run the
[paper export](../artifact/pcs_comparison/paper.py) from the repository root.

```sh
python3 -B artifact/pcs_comparison/paper.py --out /tmp/switchfold-paper
```

## Baseline replay

```sh
python3 -B paper_results_ccs/reproduce.py --out /tmp/switchfold-baselines
```

This step verifies the baseline records and reconstructs 39 rows,
including 11 extrapolations. The paper export adds eight rows from the
[paired studies](../MANIFEST.md). Replay needs Python 3.10+, Git and the
[Python dependencies](../artifact/requirements.txt). Pick a fresh output
directory for each run.

| Input | Purpose |
| --- | --- |
| [data](data/) | Process logs, CPU samples, build records and verifier outcomes |
| [archive](archive/) | 44 source logs for the paper's archive rows and smaller-input fits |
| [published](published/) | External reference measurements used in the appendix |
| [diagnostics](diagnostics/) | Second M127 block, analytic Binary HyperFold and SPINFold checks |
| [limits](limits/) | BitZ's rejected target size, excluded from the fit |
| [profiles](profiles/) | Source differences and recorded build fingerprints |
| [drivers](drivers/) | Adapters for the [pinned external sources](revisions.json) |

[Comparison](generated/comparison.csv) · [Timings](generated/trials.csv) ·
[Processes](generated/processes.csv) · [Projection inputs](generated/projection-diagnostics.csv) ·
[Reference checks](generated/reference-check.csv) · [Baseline details](BASELINES.md)

The three-trial SPINFold [generator and layout study](generated/spinfold-summary.csv)
compares direct and recursive verification at K = 2²² and two record
widths at K = 2²⁴. [One-core calibration](generated/spin-comparison.csv)
uses a 512 MiB input. The six-trial 16 GiB comparisons are in
[aligned_baselines](../artifact/aligned_baselines/RESULTS.md).

[Source provenance](archive/sources.json) records input and released
digests and identifies excerpts. The two hashes can differ when a log
contains local paths or unused sweep points. [Build inputs](profiles/inputs.json)
keep the digests needed to check the measured source manifests. The native
drivers assemble each build from the included sources in a new directory.

## Remeasuring the baselines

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


The script measures one block of local M127 baselines. To collect a second
block with the same executables, run `python3 -B repeat_native.py` in the
new suite directory. It writes `replication/`. The recorded
[block comparison](generated/diagnostic-comparison.csv) selects the first
block unless only the second passes both host checks for every trial.
Host samples must cover at least 80% of the trial and fewer than two
sibling threads may be busy on average. The separate analytic Binary
HyperFold measurement uses 1,281 queries.
