# QAFold and Ligero-QA

[Results](RESULTS.md) · [Trials](trials.csv) · [Process records](processes.csv) · [Parameters](params.json)

Run the offline check from the repository root.

```sh
cargo bench --locked --manifest-path artifact/commit_optimization/Cargo.toml
```

Append `-- build` for the two Rust drivers or `-- full` for the paired
measurement on the [reference hardware](../../ARTIFACT.md). The runner
uses a fresh directory and reports its path.

Both schemes use 2³⁰ Mersenne-127 elements, the same strided WHT kernels,
huge-page advice, BLAKE3 and 32 workers. QAFold uses t = 64 and verifies
generator claims recursively. Ligero-QA uses 2,048 columns, 463 queries
and a direct opening. We discard one warmup and measure six trials per
scheme.

The main comparison uses the Ligero-QA row from this experiment and the
QAFold row from the [Quasar pair](../quasar_optimization/RESULTS.md).
The text reports the QAFold Commit timing from these paired trials.
Replay checks the two statements and the proof digests of equivalent
implementations against the corresponding records.
