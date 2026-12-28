# Binary QAFold and Castor

This standalone Rust experiment keeps Castor's systematic binary-extension QA
commitment and replaces its RS-BEEP opening backend with recursive QA switching.
Both schemes use the same 128-bit field, natural column order, BLAKE3 Merkle
implementation, public multipliers, top commitment and evaluation point.
The outer rate is 1/2. Each witness entry is an element of GF(2^128).
Input size is measured in these field elements.

## Reproduce

Run from this directory on Linux with Python 3.10+, Git, Rustup and a C toolchain.
The first command materializes the pinned Castor library from its public Git
repository. To use an existing local clone, append its path to the command.

```sh
python3 -B prepare.py
cargo test --release --locked
cargo bench --locked --bench compare
```

The default runs four measured pairs at 2^22 elements on six workers. An
already prepared directory can just run `cargo bench --locked`. A cold build
needs access to the locked dependencies. The following larger run needs
substantial RAM. One input alone takes 16 GiB. Leave room for a clone, codewords,
trees, fixed oracles, and both proving keys. We used a 377 GiB host.

```sh
cargo bench --locked --bench compare -- --m 30 --threads 32 --pairs 6 > fresh.csv 2> fresh.log
python3 -B summarize.py fresh.csv
python3 -B sizes.py fresh.csv
```

To reproduce the CPU placement used on the two-socket test host, first build
with `cargo bench --locked --bench compare --no-run`. Run the reported
executable through `taskset -c 0-15,24-39 numactl --interleave=0,1` with
the same arguments. Adapt the CPU list on other hardware. See the companion
[measurements](RESULTS.md) for hardware, timings and scope.

## Opening protocol

For K columns, T and U are the forward and inverse binary CRT tensor maps.
Each level uses its own public, length-K random spectrum A. Its parity block
is U diag(A) T. The top commitment includes the Castor row tags.

1. Send all row evaluations at the requested column point. Check the claimed
   value by folding those evaluations with the low-coordinate equality weights.
   Sample row weights only after absorbing the evaluations.
2. Form w by applying T to the weighted row sum. Before sampling any column
   of this level, commit w using the next, shorter QA code. The same child
   code already commits A in setup. Bind the child root and both sets of tags
   at the dynamic root's tag points. The static tree's own tag points would
   be different, so its joint tags are computed online.
3. Authenticate the sampled columns by Castor multiproofs. Run the spectral
   cubic sumcheck on w, the systematic selector plus inverse kernels and the
   parity selector weighted by A. Its two endpoints are w(r) and A(r) at a
   common challenge r.
4. At the next level, check both endpoints as row evaluations at that point,
   opening the dynamic and fixed trees at the same sampled indices. Use one
   vector of random weights over both matrices. This generates only one new
   dynamic spectrum. Width is 32 rows per matrix by default, so the joint
   tag budget uses 64 rows for each inner layer.
5. When K is at most 4096, send w directly before sampling. Check both final
   endpoints against this vector and the last public A held in the verifier
   key. All transmitted fields, including this terminal vector, are counted.

For 2^30 inputs and r = 5, the message lengths are 2^25, 2^20, 2^15 and
2^10. The key holds the public terminal 1024-element diagonal, fixed roots,
code identifiers and geometry. The verifier never rebuilds large spectra.

## What the comparison measures

* The benchmark parameterizes each QA level using Castor's finite-distance
  planner, Johnson endpoint and a 100-bit round target. Castor uses its
  default rate-1/8 RS-BEEP with two prelocks, five step tags, 67 queries
  at 2^30 and a final length of 128. The new recursion is an experimental
  construction. The planner checks individual levels. A joint security
  proof for the composed transcript and its Fiat–Shamir transform remains open.
* Setup, input generation, input cloning, serialization and parsing are outside
  Commit and Open. The timed Commit includes encoding, Merkle trees and top
  row tags. Open includes computing the claimed value, child commitments,
  fresh joint tags, openings and sumchecks. Both verifiers consume typed
  proofs. Serialization is deterministic and uses the geometry implied by
  the verifier key. There is no standalone untrusted byte-stream decoder here.
* Both schemes start from the same seed, 20261119, and the same setup seed
  (seed XOR 1). The benchmark asserts equality of the complete top commitment
  and output value for each pair. One warm-up pair precedes alternating
  timed pairs. The two proof formats differ. Their digests must be stable
  across repeats of the same scheme.
* `summarize.py` checks paired order, digests, sizes, verification and timing
  sums, then takes medians of the observed totals. `sizes.py` attributes
  the recursive proof to its components and computes the authentication
  residue. Neither script extrapolates.
* Unit tests cover direct MLE equality, deterministic transcripts, invalid
  shapes, wrong points, corrupted paths, tags, sumcheck and tail. Integration
  tests reuse a single Castor commitment for both schemes and check Boolean
  points, a wrong key, and a zero witness through three switches.

## Source

[Castor](https://github.com/jjllzhang/Castor/tree/590ca8f954c5a9224c10f92308b0faea9e8a18d8)
is pinned at commit `590ca8f954c5a9224c10f92308b0faea9e8a18d8`.
Its Cargo manifest declares MIT OR Apache-2.0. The manifest, lockfile and
build options here follow that revision. The launcher reads Git objects,
verifies the commit and lockfile and adds one module declaration in a
generated crate root to access the original private APIs. The upstream
code and baseline verifier are unchanged. See [the recursive implementation](src/binary_qafold.rs),
[paired benchmark](compare.rs) and [cross-implementation tests](tests/contract.rs).
