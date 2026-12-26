# Optional external DeepFold comparison

This directory contains the project-owned benchmark wrapper, preparation code,
dependency metadata, and upstream file hashes. It does **not** contain the
DeepFold implementation; the vendored DeepFold source and its `poly-commit`
path dependency have been omitted from the repository so that DeepFold
comparisons remain an optional external step.

## Upstream and permission status

The source is obtained directly from
[DeepFold-Hyperplonk](https://github.com/paulguoyanpei/DeepFold-Hyperplonk), revision
`414802643f943476ce4219b66a05d036e7d1ec5c`. No license grant has been established
for that upstream revision. This optional acquisition path does not grant
redistribution permission and does not assign the project MIT license to
upstream code. The downloaded source stays in an external user cache and must
not be included in the submitted artifact or its public Git history.

The exact upstream archive has SHA256
`491cc4896c5ecb92bdf417c8249365c25744c5ab16ea9a422974c3a5c57e9e52`.
`upstream.json` additionally pins all 34 regular files and the four changed
integration outputs. A changed archive or source file is rejected.

## Prepare, build, and smoke-test on Ubuntu/WSL

Python 3.10 or later and the existing `nightly-2026-03-21` Rust toolchain are
required. From the repository root:

```sh
python3 artifact/optional-deepfold/prepare.py prepare
python3 artifact/optional-deepfold/prepare.py build
python3 artifact/optional-deepfold/prepare.py run -- \
  -d 10 --query-count 100 --verifier-warmups 1 \
  --verifier-samples 3 --verifier-batch-size 1
```

Preparation uses a dedicated directory below `$XDG_CACHE_HOME` or `~/.cache`.
`--cache /absolute/external/path` selects another dedicated external directory.
The tool refuses caches inside this repository, refuses wrong input hashes, and
does not overwrite a modified prepared tree. `check` validates an existing
receipt. To avoid network during preparation, supply an already downloaded
exact archive with `--archive /external/path/archive.tar.gz`. `--offline` on
`build` or `run` disables Cargo network access; all locked packages must already
be cached.

Preparation generates a standalone Cargo project in the external cache. Its
manifest has an independent `[workspace]`, exact lockfile, and the release
profile used by the current project. Building it does not modify the root
manifest or lockfile. The crate is not published.

## Preserved implementation and measurement scope

`benchmark.rs` is a byte-for-byte copy of the current project-owned
`poly-commit/src/bin/deepfold_experiment.rs`. It preserves its output fields,
complete honest-proof acceptance checks, query settings, and batched verifier
timing. The default workload uses Goldilocks64/Goldilocks64Ext, a rate-1/2 FFT
code, 100 queries, BLAKE3 Merkle hashing, and the SHA-256 Fiat–Shamir transcript.
The upstream native worker count is one; setting `RAYON_NUM_THREADS=64` does not
parallelize it.

The external preparation recreates the four recorded integration changes:

- remove the unused HyperPlonk `subroutines` dependency;
- move the KZG-benchmark-only CSV dependency to dev-dependencies;
- preserve the non-x86 arithmetic fallback while retaining the original x86
  fast path;
- add `Proof::rewind` to reset the cursor without cloning or reallocating proof
  bytes.

The corresponding prepared upstream lockfile is preserved as metadata. The
separate harness lockfile selects its own complete dependency closure. Each
prepared source output must match the existing integrated file hash, and the
cache receipt records both source identities and the wrapper/lockfile hashes.
The exact integration diff is generated **inside the external cache** as
`integration.diff`; it is not a bundled upstream source snapshot.

An optional-harness smoke validates a fresh build, not the historical timing
values. The tool does not rewrite published logs or CSVs, and does not claim
identical machine conditions or benchmark binaries across runs.

## Local preparation tests

```sh
cd artifact/optional-deepfold
DEEPFOLD_TEST_ARCHIVE=/external/path/archive.tar.gz \
  python3 -m unittest -v test_prepare.py
```

With the exact external archive, all tests exercise hash validation, repository
cache rejection, exact integration reconstruction, and rejection of modified
or augmented source caches. Without it, the two full reconstruction tests are
explicitly skipped.

## Repository integration status

The three DeepFold path dependencies, feature flag, and `deepfold_experiment`
binary target have been removed from `poly-commit/Cargo.toml`, and the
vendored `deepfold/` tree is omitted from the current working checkout.
