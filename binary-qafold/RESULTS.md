# Binary QAFold compared with Castor

## 32 physical cores, 16 GiB

Both runs used 2^30 elements of GF(2^128), 32 rows per matrix, rate 1/2,
the same seed and the same outer commitment. On a dual-socket Intel Xeon Gold
6342 host the experiment used 32 Rayon workers on CPUs 0–15 and 24–39.
Memory was interleaved over NUMA nodes 0 and 1. Peak process RSS sampled at
one-second intervals was 74.47 GiB with both proving keys resident. This
is a shared benchmark process, so RSS does not measure either scheme alone.

| N | Scheme | Commit (s) | Open (s) | Prover (s) | Verify (ms) | Opening (KiB) | Full (KiB) |
|---|---|---:|---:|---:|---:|---:|---:|
| 2^30 | Castor | 4.5263 | 3.0356 | 7.5548 | 1.197 | 504.73 | 522.27 |
| 2^30 | Binary-QAFold | 4.4943 | 1.1567 | 5.6450 | 1.131 | 1493.09 | 1510.62 |

Binary-QAFold reduced median Open time by 61.89% and median prover time
by 25.28%. Its opening was 2.96 times the size of Castor's. Including
the initial commitment gives a ratio of 2.89. The paper uses the opening.

Each median excludes one warm-up pair. Prover is computed as Commit + Open in
each trial before taking its median. Both schemes call the same top commitment
implementation. Interpret variations in Commit as measurement noise. Open
includes the claimed evaluation. Full proof size adds the 17,952-byte
reusable commitment to the serialized opening. The top commitment and evaluation
were equal across all pairs. The benchmark accepted every proof.

### Timed pairs

| Pair | Castor position | Castor Open (s) | Binary QA Open (s) | Castor Prover (s) | Binary QA Prover (s) |
|---|---:|---:|---:|---:|---:|
| 1 | 1 | 3.0110 | 1.1604 | 7.5401 | 5.6582 |
| 2 | 2 | 2.9694 | 1.1178 | 7.4961 | 5.6095 |
| 3 | 1 | 3.0423 | 1.1722 | 7.5681 | 5.6473 |
| 4 | 2 | 3.0513 | 1.1242 | 7.5570 | 5.6212 |
| 5 | 1 | 3.0491 | 1.1615 | 7.5527 | 5.6637 |
| 6 | 2 | 3.0289 | 1.1531 | 7.5687 | 5.6426 |

### Selected component medians

| Wall time (ms) | Castor | Binary QAFold |
|---|---:|---:|
| Top encoding and Merkle | 3611.64 | 3579.15 |
| Top tags | 913.40 | 915.82 |
| Row evaluation | 189.08 | 207.40 |
| Row combination and forward CRT | 385.51 | 393.30 |
| Spectrum commitments and locks | 1486.97 | 222.24 |
| Selectors | 87.93 | 102.71 |
| Cubic checks | 163.11 | 184.10 |
| RS-BEEP inner opening | 693.12 | — |

Binary QAFold aggregates the counters over all QA layers. Castor reports its
outer stage and accounts separately for RS-BEEP. The instrumentation does
not separate every allocation, transcript operation or deallocation.

### Recursive proof accounting

| Component | Bytes |
|---|---:|
| Dynamic roots including the top | 128 |
| Row tags including the top | 208,384 |
| Row evaluations | 3,584 |
| Sampled columns including fixed oracles | 833,536 |
| Merkle multiproofs (residual) | 481,376 |
| Cubic messages and endpoints | 3,488 |
| Terminal spectrum | 16,384 |
| Total | 1,546,880 |

The repeated authenticated openings of the dynamic and fixed matrices
account for 85.0% of the full
proof. Setup commits to the public spectral multipliers. The child authentication
paths, sampled columns and fresh tags are transmitted in the proof.

### Parameters

~~~
F4Poly128 N=2^30 bytes=17179869184 threads=32 seed=20261119 Castor RS-BEEP queries=67 stages=6 rbr=100.175
QA 0 log_K=25 joint_rows=32 delta=0.411422282 distance=27610083 queries=262 tags=35 setup_bits=100.00004 outer_rbr=100.1753
QA 1 log_K=20 joint_rows=64 delta=0.430883408 distance=903629 queries=246 tags=66 setup_bits=100.00205 outer_rbr=100.0312
QA 2 log_K=15 joint_rows=64 delta=0.450363159 distance=29516 queries=232 tags=61 setup_bits=100.00560 outer_rbr=100.3717
QA 3 log_K=10 joint_rows=64 delta=0.469726563 distance=963 queries=205 tags=59 setup_bits=100.89999 outer_rbr=100.0707
setup_s castor=2.053561 binary_qa=1.154412
~~~

The 100-bit target is applied to individual QA levels using Castor's finite
distance and proximity planner. No end-to-end soundness level is claimed for
the new recursion. These measurements compare engineering costs.

[Server trials](results/server/m30.csv) · [CPU observations](results/server/affinity.csv) ·
[Server medians](results/server/summary.csv) · [Methods](README.md)

## Replay

The server build used nightly-2026-03-21 with `-C target-cpu=native`.
The observer checked NUMA placement at startup and sampled affinity
and resident memory throughout the run.

~~~sh
python3 -B summarize.py results/server/m30.csv --out /tmp/qa-summary.csv
cmp results/server/summary.csv /tmp/qa-summary.csv
python3 -B sizes.py results/server/m30.csv
~~~

After preparing the Castor dependency, run
`sha256sum -c results/compiled.sha256` to check the source inputs.
