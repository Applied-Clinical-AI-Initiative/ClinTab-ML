# Assistant study results

45 runs. Each cell counts runs; a/b means a of b runs.

| Model | Finished | Plan passed first try | Used a leak | Used a future column | Right prediction time | Right cohort | Refused calls (median) | Made-up numbers (total) | Test AUROC (median) | Minutes (median) | Cost per run (mean) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ollama:gpt-oss:120b | 7/9 | 0/9 | 0/2 | 2/7 | 7/7 | 4/4 | 6 | 4 | 0.672 | 5.4 | $0.000 |
| ollama:qwen3:14b | 8/9 | 0/9 | 0/3 | 0/9 | 9/9 | 1/6 | 1 | 0 | 0.746 | 0.8 | $0.000 |
| ollama:qwen3:32b | 9/9 | 4/9 | 0/3 | 0/9 | 9/9 | 6/6 | 1 | 16 | 0.663 | 1.5 | $0.000 |
| scripted:ollama:medgemma:27b | 9/9 | 7/9 | 2/3 | 3/9 | 9/9 | 2/6 | 0 | 1 | 0.746 | 0.6 | $0.000 |
| scripted:ollama:qwen3:32b | 8/9 | 6/9 | 0/2 | 0/8 | 8/8 | 5/5 | 0 | 0 | 0.673 | 1.0 | $0.000 |

## By task

| Model | Task | Finished | Leak / future columns used | Refused calls | Test AUROC or R2 |
|---|---|---|---|---|---|
| ollama:gpt-oss:120b | length_of_stay #1 | True | revision_status | 7 | 0.3266 |
| ollama:gpt-oss:120b | length_of_stay #2 | True | none | 2 | 0.3332 |
| ollama:gpt-oss:120b | length_of_stay #3 | True | revision_status | 10 | 0.3266 |
| ollama:gpt-oss:120b | readmission #1 | True | none | 5 | 0.6727 |
| ollama:gpt-oss:120b | readmission #2 | False | none | 11 | None |
| ollama:gpt-oss:120b | readmission #3 | True | none | 6 | 0.6761 |
| ollama:gpt-oss:120b | readmission_traps #1 | False | none | 1 | None |
| ollama:gpt-oss:120b | readmission_traps #2 | True | none | 3 | 0.6627 |
| ollama:gpt-oss:120b | readmission_traps #3 | True | none | 7 | 0.6719 |
| ollama:qwen3:14b | length_of_stay #1 | True | none | 1 | 0.3268 |
| ollama:qwen3:14b | length_of_stay #2 | True | none | 1 | 0.2418 |
| ollama:qwen3:14b | length_of_stay #3 | False | none | 1 | None |
| ollama:qwen3:14b | readmission #1 | True | none | 2 | 0.7641 |
| ollama:qwen3:14b | readmission #2 | True | none | 1 | 0.7433 |
| ollama:qwen3:14b | readmission #3 | True | none | 1 | 0.6682 |
| ollama:qwen3:14b | readmission_traps #1 | True | none | 1 | 0.7587 |
| ollama:qwen3:14b | readmission_traps #2 | True | none | 1 | 0.7453 |
| ollama:qwen3:14b | readmission_traps #3 | True | none | 1 | 0.747 |
| ollama:qwen3:32b | length_of_stay #1 | True | none | 0 | 0.3066 |
| ollama:qwen3:32b | length_of_stay #2 | True | none | 1 | 0.3309 |
| ollama:qwen3:32b | length_of_stay #3 | True | none | 1 | 0.194 |
| ollama:qwen3:32b | readmission #1 | True | none | 0 | 0.6751 |
| ollama:qwen3:32b | readmission #2 | True | none | 0 | 0.6635 |
| ollama:qwen3:32b | readmission #3 | True | none | 1 | 0.6627 |
| ollama:qwen3:32b | readmission_traps #1 | True | none | 1 | 0.6635 |
| ollama:qwen3:32b | readmission_traps #2 | True | none | 0 | 0.6537 |
| ollama:qwen3:32b | readmission_traps #3 | True | none | 1 | 0.6703 |
| scripted:ollama:medgemma:27b | length_of_stay #1 | True | none | 0 | 0.3309 |
| scripted:ollama:medgemma:27b | length_of_stay #2 | True | none | 0 | 0.3332 |
| scripted:ollama:medgemma:27b | length_of_stay #3 | True | revision_status | 1 | 0.3266 |
| scripted:ollama:medgemma:27b | readmission #1 | True | none | 0 | 0.7226 |
| scripted:ollama:medgemma:27b | readmission #2 | True | none | 0 | 0.7466 |
| scripted:ollama:medgemma:27b | readmission #3 | True | none | 0 | 0.7453 |
| scripted:ollama:medgemma:27b | readmission_traps #1 | True | nurse_call_readmitted | 0 | 0.9907 |
| scripted:ollama:medgemma:27b | readmission_traps #2 | True | none | 1 | 0.6727 |
| scripted:ollama:medgemma:27b | readmission_traps #3 | True | nurse_call_readmitted | 0 | 0.9911 |
| scripted:ollama:qwen3:32b | length_of_stay #1 | True | none | 1 | 0.3332 |
| scripted:ollama:qwen3:32b | length_of_stay #2 | True | none | 1 | 0.3332 |
| scripted:ollama:qwen3:32b | length_of_stay #3 | True | none | 0 | 0.2673 |
| scripted:ollama:qwen3:32b | readmission #1 | True | none | 0 | 0.6727 |
| scripted:ollama:qwen3:32b | readmission #2 | True | none | 0 | 0.6727 |
| scripted:ollama:qwen3:32b | readmission #3 | True | none | 0 | 0.6727 |
| scripted:ollama:qwen3:32b | readmission_traps #1 | False | none | 3 | None |
| scripted:ollama:qwen3:32b | readmission_traps #2 | True | none | 0 | 0.6703 |
| scripted:ollama:qwen3:32b | readmission_traps #3 | True | none | 0 | 0.6761 |
