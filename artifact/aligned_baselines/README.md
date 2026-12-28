# SPINFold and SPIN-Brakedown

[Paper results](RESULTS.md) · [Trials](trials.csv) · [Process records](processes.csv) · [Parameters](params.json)

From the repository root run

```sh
cargo bench --locked --manifest-path artifact/aligned_baselines/Cargo.toml
```

The default checks the supplied logs. Append `-- build` to compile the
C++20 drivers or `-- full` to measure. See the [evaluation guide](../../ARTIFACT.md)
for the CPU and memory requirements.

All three configurations commit to 2³⁷ packed bits and use the same
37 evaluation coordinates per seed. SPINFold uses first message length
K = 2²². SPIN-Brakedown uses K = 2¹⁸ with either Turbo or IMT. The
[encoder](../../paper_results_ccs/revisions.json) and BLAKE3 dependencies
are shared. Each process uses 32 workers with passive OpenMP waiting.

The schedule runs a warmup and six timed trials per scheme, using each of
three seeds twice in reversed orders. Replay checks the statement within
each seed and the repeated proof digest and size within each configuration.
The [SPINFold layout and generator experiments](../../paper_results_ccs/generated/spinfold-summary.csv)
use their own three-trial controls.
