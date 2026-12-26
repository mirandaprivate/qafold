# Plonkish upstream provenance

This directory contains adapted source from [han0110/plonkish](https://github.com/han0110/plonkish). The local Git history first imports `plonkish_backend/` and `benchmark/` in commit `a29f19ddbeb5784a2c2d5260b3b7148e5ca0cfc1` (2026-04-26), and renames `plonkish_backend/` to `zktools/` in commit `3409aa6dd713d28126ce38bd8ed60799e7fd1aa2` (2026-04-27). These identifiers describe the development checkout; its Git history is not included in a clean artifact export.

## Inspected upstream snapshot

The provenance comparison on 2026-10-24 used upstream revision [`8d5adcee84e8bb8c56e1f87455213ec0a7835bcc`](https://github.com/han0110/plonkish/tree/8d5adcee84e8bb8c56e1f87455213ec0a7835bcc). This is a pinned comparison snapshot, not a claim that it was the exact original import base.

- Archive: <https://codeload.github.com/han0110/plonkish/tar.gz/8d5adcee84e8bb8c56e1f87455213ec0a7835bcc>
- Archive SHA-256: `618d26201c24e5fe7718315e1f3fe36554502faa395e2098690a9c605012ebe9`.
- [LICENSE](LICENSE) is the unchanged 1,022-byte [upstream notice](https://github.com/han0110/plonkish/blob/8d5adcee84e8bb8c56e1f87455213ec0a7835bcc/LICENSE), SHA-256 `30fefc3a7d6a0041541858293bcbea2dde4caa4c0a5802f996a7f7e8c0085652` at restoration.
- The root `LICENSE_MIT` is retained unchanged. Its permission and disclaimer text already matches this upstream notice; the byte difference is one additional final newline.

## Source correspondence and limits

The comparison considered current `.rs` and `.toml` files, mapped upstream `plonkish_backend/` to local `zktools/`, and mapped upstream `benchmark/` to local `benchmark/`.

| Local directory | Corresponding upstream files | Byte-identical | Crate-name replacement only | Modified | Added relative to snapshot |
|---|---:|---:|---:|---:|---:|
| `zktools/` | 50 | 3 | 1 | 46 | 20 |
| `benchmark/` | 7 | 1 | 0 | 6 | 7 |

The matching source and recorded rename establish ancestry. They do not identify the authors of every local change. The following 27 files are project additions relative to the inspected upstream snapshot; their authorship and any separate source provenance were not independently checked by this comparison:

- `zktools/src/pcs/multilinear/basefold.rs`
- `zktools/src/pcs/multilinear/blaze.rs`
- `zktools/src/pcs/multilinear/zeromorph_fri.rs`
- `zktools/src/pcs/univariate/fri.rs`
- `zktools/src/util/arithmetic/bh.rs`
- `zktools/src/util/avx_int_types/u256.rs`
- `zktools/src/util/avx_int_types/u512.rs`
- `zktools/src/util/avx_int_types/u64.rs`
- `zktools/src/util/avx_int_types/u64x8.rs`
- `zktools/src/util/avx_int_types.rs`
- `zktools/src/util/binary_extension_fields.rs`
- `zktools/src/util/binius_iter.rs`
- `zktools/src/util/blaze_transcript.rs`
- `zktools/src/util/code/binary_rs.rs`
- `zktools/src/util/code/raa.rs`
- `zktools/src/util/ff_255.rs`
- `zktools/src/util/goldilocksMont.rs`
- `zktools/src/util/mersenne_61_mont.rs`
- `zktools/src/util/new_fields.rs`
- `zktools/src/util/play_field.rs`
- `benchmark/benches/basefold_experiment.rs`
- `benchmark/benches/blaze_experiment.rs`
- `benchmark/benches/brakedown_bench.rs`
- `benchmark/benches/gemini_experiment.rs`
- `benchmark/benches/pcs_bench.rs`
- `benchmark/benches/zeromorph_fri_experiment.rs`
- `benchmark/src/BasefoldParams.rs`

Restoring the upstream notice does not assign ownership or extend its scope to unverified additions. No license declaration in a Cargo manifest has been changed by this restoration. `plonky2_util/` has its own MIT and Apache notices and is outside this comparison.

## Upstream acknowledgements

The [README of the inspected upstream revision](https://github.com/han0110/plonkish/blob/8d5adcee84e8bb8c56e1f87455213ec0a7835bcc/README.md) acknowledges earlier implementations:

- Circuit-structure types originate from [zcash/halo2](https://github.com/zcash/halo2).
- The HyperPlonk and multilinear KZG implementations build on [EspressoSystems/hyperplonk](https://github.com/EspressoSystems/hyperplonk).
- The Brakedown specification and multilinear commitment implementation build on [conroi/lcpc](https://github.com/conroi/lcpc).

These acknowledgements are retained as upstream provenance. This comparison is not a complete ownership audit of those earlier projects or of the local additions.
