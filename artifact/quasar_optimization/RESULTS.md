# Quasar and QAFold at N = 2³⁰

Mersenne-127, 16 GiB, 32 physical cores on Intel(R) Xeon(R) Gold 6342 CPU @ 2.80GHz. Both implementations use BLAKE3.

| Implementation | Setup (s) | Commit (s) | Open (s) | Prover (s) | Opening (MiB) | Verify (ms) |
|:--|--:|--:|--:|--:|--:|--:|
| Quasar | 5.926 | 2.431 | 29.890 | 32.334 | 9.936 | 29.341 |
| QAFold, t = 64 | 16.252 | 2.622 | 1.551 | 4.161 | 4.776 | 11.456 |

Each entry is the median of six trials after one warmup. Prover time sums Commit and Open within each trial. Setup and standalone evaluation are timed separately. Opening size excludes the commitment.

[Method](README.md) · [Trials](trials.csv) · [Paired times](pairs.csv) · [Summary](summary.csv) · [Warmup profile](profiles.csv) · [Processes](processes.csv) · [Logs](data/)
