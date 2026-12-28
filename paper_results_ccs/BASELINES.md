# Comparison methods

[Full results](../artifact/pcs_comparison/README.md) · [Revisions](revisions.json) · [Lockfiles](locks.json) · [Reference checks](generated/reference-check.csv)

We match the unencoded payload where possible. A 16 GiB input holds
2³⁰ M127 or 128-bit binary elements, 2³² 32-bit symbols or 2³⁷ bits.
The table reports the native evaluation claim and worker budget for
each implementation. Published measurements are used for reference checks.
The local timings come from the listed trial records.

## Mersenne-127 and field controls

| Scheme | Driver and comparison boundary |
| --- | --- |
| QAFold | [M127 implementation](../brakefold/src/qafold/). BLAKE3, t = 64, direct interleaving and rate 1/2 throughout. One recursive opening includes the generator checks. |
| [Ligero](https://doi.org/10.1145/3133956.3134104) with QA code | 2,048 columns and 463 queries. The text compares BLAKE2s, buffered BLAKE3, owned input and the shared WHT kernels. The shared-kernel measurement supplies the main control. |
| [Brakedown](https://doi.org/10.1007/978-3-031-38545-2_7) | 512 columns, 2²¹ message rows, 3,293 samples, one sparse layer and a Circle-RS base. |
| [Quasar](https://eprint.iacr.org/2026/1839) | 256 rows, 492 QA and 249 BaseFold queries, BLAKE3 and rate 1/2. The BaseFold encoder computes points on demand. |
| [BaseFold](https://doi.org/10.1007/978-3-031-68403-6_5) | Standalone M127 backend with a 64-symbol RS base, rate 1/2 and 740 queries. |
| [HyperFold](https://eprint.iacr.org/2026/3506) and BEEP | [jjllzhang/HyperFold](https://github.com/jjllzhang/HyperFold/tree/695f84b0eaf5ccc8bb6f080efdb3173c622f30f8). QA and RS, each with and without BEEP. The released profiles select r = 8 and c = 2. Setup, memory release and standalone serialization are outside the sum of Commit and Open. |
| [Gust](https://eprint.iacr.org/2026/3570) | [jjllzhang/Gust](https://github.com/jjllzhang/Gust/tree/1084f80bb7c3a4d5ebf55df4790f984d7bc3fe58). P8-QA over M127 and Add-RS over Binary128, with fixed and inflated schedules. The 2³⁰ rows are projections from 2²⁴, 2²⁶ and 2²⁸. |

## Packed and binary inputs

| Scheme | Driver and comparison boundary |
| --- | --- |
| [Flock](https://eprint.iacr.org/2026/1329) | [succinctlabs/flock](https://github.com/succinctlabs/flock/tree/d5050a6baaccec3270c0609dd74c9f8d75dd5f24). One Boolean table. The Fast profile reuses the folded vector and omits a separate evaluation oracle. |
| [Original Binius](https://eprint.iacr.org/2023/630) | [IrreducibleOSS/binius](https://github.com/IrreducibleOSS/binius/tree/0c8c49b5cf7145949d5cbd4a237cda736c0dd1d3). TensorPCS opens one packed Boolean table. The measurement excludes the Merkle cap. |
| Boolean [WHIR](https://doi.org/10.1007/978-3-031-91134-7_8) and [FRI-Binius](https://eprint.iacr.org/2024/504) | [Plonky3](https://github.com/Plonky3/Plonky3/tree/0d803737b681774186cd283b1fd2d8e493655c82). The WHIR profile uses 16 grinding bits. The FRI-Binius profile targets 94 bits. |
| Castor | [jjllzhang/Castor](https://github.com/jjllzhang/Castor/tree/590ca8f954c5a9224c10f92308b0faea9e8a18d8). [Binary-QAFold](../binary-qafold/README.md) shares the commitment and evaluation point. We subtract the 17,952-byte initial commitment from each proof. |
| Binary HyperFold | [jjllzhang/binary-hyperfold](https://github.com/jjllzhang/binary-hyperfold/tree/1e1a2edc1c888dcc9a199ee42397ba65d8731daf). The reference profile selects 2,001 queries. Its 4,951,104 bytes include a 528-byte commitment. The analytic profile is reported separately. |
| [SPIN–Brakedown](https://eprint.iacr.org/2026/2317) | [Public encoder](https://github.com/ladnir/spin_codes/tree/bac3385df939a3fc2842229c6993d1c80c24c6b9/spin). The two public SPIN encoders run with our PCS driver at K = 2¹⁸. [SPINFold](../spinfold/README.md) uses Turbo at K = 2²². The 512 MiB calibration uses one worker and K = 2¹⁶. |
| [BitZ](https://eprint.iacr.org/2026/2141) | [albert-garreta/BitZ-PoC](https://github.com/albert-garreta/BitZ-PoC/tree/0648220b59dc41359e9d8c2146ee56ab1b740535). One-bit integer input. The released parameters stop at exponent 35. Use 31, 33 and 35 for the fit. |
| [LaBinius](https://eprint.iacr.org/2026/2103) | [osdnk/labinius](https://github.com/osdnk/labinius/tree/96b57f724fc15c8e40495015c01dc3e6d8dfe595). One core. We fit the clear and bit-dropping variants separately at exponents 20, 22 and 24. The target is 2³⁷ / 162 symbols. Each stage uses a ten-run median. |
| [Ligerito](https://eprint.iacr.org/2025/1187) | [bcc-research/Ligerito.jl](https://github.com/bcc-research/Ligerito.jl/tree/9a0d3a3b9d8217b3c07ba830884bc9e361fba1b5). Julia 1.11.2 and 32 threads. Encoding proof for 2³⁰ 128-bit symbols. |
| Binius64 | [Pinned trace implementation](https://github.com/binius-zk/binius64/tree/a41ff589ad23ed6e158e997c0ba85ede777fdce8). Trace proof with 128 planes of length 2³⁰. The count includes the commitment. |
| [Bolt](https://doi.org/10.1007/978-3-032-35424-2_14) | [bcc-research/bolt-rs](https://github.com/bcc-research/bolt-rs/tree/3832e47b24e7b3e10525c9c5bcfc1cfe66d525f2). CPU BLAKE3 Commit only, with 128 columns of 2²⁵ 32-bit symbols. The two release paths are bolt-xor and bolt32. |
| [Blaze](https://doi.org/10.1007/978-3-031-91134-7_5) | Packed 64-bit words. The driver lacks a proof acceptance check, so the estimate omits verification. |

## Other fields and workloads

- [Sift](https://eprint.iacr.org/2026/3544) and [ReedWeave](https://eprint.iacr.org/2026/2147)
  use 8 GiB of Goldilocks elements. Sift proves a multilinear evaluation at rates
  1/2 and 1/4. The two ReedWeave variants open a univariate polynomial and count
  the commitment. Sift averages 100 checks. ReedWeave uses 32 after a warmup.
- [BrakingBase](https://doi.org/10.1007/978-981-95-5116-3_14) uses M127.
  [Zeromorph](https://eprint.iacr.org/2023/917) uses FFT128 with FRI. Both use
  exponents 22, 24 and 26. [DeepFold](../artifact/optional-deepfold/README.md)
  uses one native worker and Goldilocks. Its fit and Blaze's use 24, 26 and 28.
  WHIR uses 24 GiB of Field192 elements.
- [FACS](https://doi.org/10.1007/978-3-032-35424-2_19) uses 95-bit sampling.
  The paper includes Decide time. The size covers the reduction proof and
  excludes the terminal accumulator witness.
- TensorSwitch and Lightning report modeled communication. Lightning
  uses 8 GiB of 64-bit integers and a resident codeword.

The [fit checks](generated/projection-diagnostics.csv) give input sizes
and errors for predictions at the largest measured size. A missing metric
is left blank. See the [trial records](generated/trials.csv) for actual
workers, repetitions and measurement boundaries.
