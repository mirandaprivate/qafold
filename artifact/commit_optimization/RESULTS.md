# Shared WHT kernels

Both configurations use 32 workers and the same input allocation policy. The paper uses the QAFold Commit median here for the paired check. Its main row comes from the [Quasar comparison](../quasar_optimization/RESULTS.md).

| Scheme | Columns | Commit (s) | Open (s) | P (s) | Opening (MiB) | Verify (ms) |
|:--|--:|--:|--:|--:|--:|--:|
| QAFold, retained columns | 64 | 2.608 | 1.565 | 4.170 | 4.776 | 11.761 |
| Ligero-QA, shared WHT | 2048 | 2.725 | 0.181 | 2.904 | 22.833 | 13.201 |
