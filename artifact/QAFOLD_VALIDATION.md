# Validation of the CCS artifact

The current benchmark defaults to 2³⁰ Mersenne-127 elements, width 64,
rate 1/2 throughout and a 100-bit sampling target. The functional check
uses a much smaller input to exercise the same merged verification path.
Its timing does not enter a figure or estimate.

| Check | Observed result |
|---|---|
| Pinned compiler | Rust 1.96.0-nightly (ac7f9ec7d) |
| Cargo check of the brakefold benchmark targets | Passed |
| QAFold library, default parallel build | 167 passed, 0 failed |
| QAFold library, single-threaded std build | 151 passed, 0 failed |
| Functional check, 2¹⁴ elements, two workers, width 64 | Accepted a 579,670-byte proof after deserialization |
| Native 2³⁰ measurement | See [the per-trial records](../paper_results_ccs/generated/trials.csv) |
| Smaller-input and extrapolation checks | See [projection diagnostics](../paper_results_ccs/generated/projection-diagnostics.csv) |

The functional check produced a canonical `QFSNACC4` proof with BLAKE3 digest
`49b69f438c3c122025a7e53ac55122e961e05e99b2eed791199688c2426ce661`.
For a checkout with cached dependencies, run

```sh
cargo check --locked --offline -p brakefold --benches
RAYON_NUM_THREADS=2 cargo test --locked --offline -p brakefold --lib qafold -- --test-threads=1
cargo test --locked --offline --no-default-features --features std -p brakefold --lib qafold -- --test-threads=1
python3 artifact/qafold_run.py smoke --offline --output /tmp/qafold-smoke
python3 -B paper_results_ccs/test_replay.py
python3 -B paper_results_ccs/reproduce.py --out /tmp/ccs-check
```

See [the guide](../ARTIFACT.md) for network and memory requirements.
The current BLAKE3 transcript binds the next root or terminal digest before
deriving the row-selection challenge. Separate and merged proofs have
distinct tags.
