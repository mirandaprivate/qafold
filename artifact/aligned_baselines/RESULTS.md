# SPINFold and SPIN-Brakedown

Each scheme commits to 2³⁷ bits on 32 workers. We use three seeds twice and report the median of six runs after one warmup. P is Commit + Open per trial.

| Scheme | log₂ K | Commit (s) | Open (s) | P (s) | Opening (MiB) | Verify (ms) |
|:--|--:|--:|--:|--:|--:|--:|
| SPINFold | 22 | 2.291 | 1.367 | 3.666 | 12.273 | 17.500 |
| SPIN-Brakedown Turbo | 18 | 2.133 | 0.325 | 2.457 | 136.070 | 36.001 |
| SPIN-Brakedown IMT | 18 | 2.509 | 0.325 | 2.833 | 136.133 | 45.736 |
