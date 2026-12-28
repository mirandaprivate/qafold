# Quasar and QAFold

[Results](RESULTS.md) · [Trials](trials.csv) · [Logs](data/) · [PCS comparison](../pcs_comparison/README.md)

Run from the repository root. The default command verifies the recorded
trials offline. Use `build` to compile or `full` to measure both provers.

~~~sh
cargo bench --locked --manifest-path artifact/quasar_optimization/Cargo.toml
cargo bench --locked --manifest-path artifact/quasar_optimization/Cargo.toml -- build
cargo bench --locked --manifest-path artifact/quasar_optimization/Cargo.toml -- full
~~~

The replay uses Python 3.10+ and the [artifact dependencies](../requirements.txt).
A full run needs Linux, the pinned Rust toolchain, a C compiler, AVX-512
IFMA and the measurement host's CPU layout. We pin 32 physical cores
(0–15 and 24–39) and the observer on CPU 16. The runner checks for
154 GiB of available memory before each process. It writes the build,
logs and report to a new directory printed at startup.

## Measurement

Each prover commits to the same 16 GiB vector of 2³⁰ Mersenne-127 elements.
Both use BLAKE3. Quasar uses 256 rows, 492 QA queries and 249 BaseFold
queries at rate 1/2. The original BaseFold encoder derives points on demand.
The prover batches Merkle hashes and parallelizes folding and sumcheck.
QAFold uses t = 64 and rate 1/2 throughout. See [parameters](data/params.json).

We run one warmup and six timed processes per prover, with each prover
first in three pairs. Prover time is Commit plus Open. Reusable setup,
standalone evaluation, serialization and verification are separate.
The verifier checks each opening once. The [profile](profiles.csv) comes
from the Quasar warmup.

The replay checks the native source fingerprint, parameters, process
receipts, logs, verified claims, proof digests and opening sizes.
[Build metadata](data/build.json) and [source fingerprints](data/sources.json)
cover the two targets, their shared measurement helpers and parameters.
The per-process records are unchanged.
