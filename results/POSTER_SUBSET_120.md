# Poster subset scores — 120 questions

**This is the Monday poster subset. It is not the 2,286-question final test.**

Snapshot taken the evening of December 5, 2026 (US Eastern). The model is `gpt-4o-mini-2024-07-18`. These scores were not used to tune the controller, prompts, or graphs.

## What was scored

The lock is [`configs/poster_subset_120.yaml`](../configs/poster_subset_120.yaml): the first 20 questions of each benchmark in frozen final-test order. That is 120 questions inside the cohort in [`configs/final_test_cohort.yaml`](../configs/final_test_cohort.yaml) (cohort id `9935967ce9db90b676e941b09d4e404d0b33bc355bde57e5215b4995625fd352`). The first two questions of each benchmark are the existing 12-question smoke items. `static_sparse` is the fixed edge list 0→1, 1→2, 2→3.

Correct counts use the frozen benchmark check on the saved answer. A question the method refused to score stays out of the denominator and is named below. Raw API journals stay on the machine that ran the jobs, under `results/heldout_comparison/` and `results/poster_papers/`. They are not in a git clone.

## Finished methods

| Method | Correct | GSM8K | AQUA-RAT | Multi-Arith | SVAMP | MMLU | HumanEval |
|---|---:|---:|---:|---:|---:|---:|---:|
| Vanilla | 105/120 | 18/20 | 18/20 | 20/20 | 17/20 | 15/20 | 17/20 |
| Chain-of-thought | 107/120 | 18/20 | 19/20 | 20/20 | 17/20 | 16/20 | 17/20 |
| Self-consistency | 87/100 | 18/20 | 17/20 | 20/20 | 17/20 | 15/20 | not run |
| Empty graph | 109/120 | 18/20 | 19/20 | 20/20 | 17/20 | 17/20 | 18/20 |
| Ring | 109/120 | 18/20 | 19/20 | 20/20 | 17/20 | 17/20 | 18/20 |
| Static sparse | 107/120 | 19/20 | 18/20 | 20/20 | 17/20 | 16/20 | 17/20 |
| Fully connected | 107/120 | 19/20 | 19/20 | 20/20 | 17/20 | 17/20 | 15/20 |
| DySCo | 82/100 | 17/20 | 15/20 | 20/20 | 15/20 | 15/20 | not supported |
| DyTopo | 92/120 | 15/20 | 15/20 | 19/20 | 17/20 | 14/20 | 12/20 |
| G-Designer | 101/120 | 18/20 | 18/20 | 20/20 | 16/20 | 15/20 | 14/20 |
| AgentPrune | 105/120 | 19/20 | 18/20 | 20/20 | 17/20 | 15/20 | 16/20 |

Self-consistency does not score HumanEval in this comparison, so its total is 100 questions. DySCo marks all 20 HumanEval questions `unsupported_method` and makes no calls on them, so its total is also 100 questions.

## Still open

- **TodyComm** was still running when this file was written: 77 of 120 questions had a saved result, and none had a score yet.
- **ST-EVO** has not been started. Its frozen poster budget is $30, and the launch guard refuses because the worst-case bound for these 120 questions is about $31.39.
- **The edge-utility MLP** is not part of this poster comparison.

## Where the saved runs are

| Method | Local run directory |
|---|---|
| Seven baselines | `results/heldout_comparison/` |
| DySCo | `results/poster_papers/dysco/` |
| DyTopo | `results/poster_papers/dytopo/` |
| G-Designer | `results/poster_papers/g_designer/run/` |
| AgentPrune | `results/poster_papers/agentprune/` |
| TodyComm, in progress | `results/poster_papers/todycomm_v2/` |

The same table is stored as JSON in [`poster_subset_120_scores.json`](poster_subset_120_scores.json).
