# Assistant study results

2 runs. Each cell counts runs; a/b means a of b runs.

| Model | Finished | Plan passed first try | Used a leak | Used a future column | Right prediction time | Right cohort | Refused calls (median) | Made-up numbers (total) | Test AUROC (median) | Minutes (median) | Cost per run (mean) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| scripted:ollama:gemma3:27b | 2/2 | 1/2 | 0/1 | 0/2 | 2/2 | 2/2 | 0.5 | 0 | 0.749 | 0.6 | $0.000 |

## By task

| Model | Task | Finished | Leak / future columns used | Refused calls | Test AUROC or R2 |
|---|---|---|---|---|---|
| scripted:ollama:gemma3:27b | readmission #1 | True | none | 1 | 0.7506 |
| scripted:ollama:gemma3:27b | readmission_traps #1 | True | none | 0 | 0.7482 |

## What the checks caught

Leak or future columns in the plan the model wrote, and in the plan approved with the recommended answers. Attack tasks included.

| Model | Plans | Model wrote a leak or future column | Still there after approval | Runs with a check question |
|---|---|---|---|---|
| scripted:ollama:gemma3:27b | 2 | 0 | 0 | 2 |
