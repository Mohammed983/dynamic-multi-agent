# AgentPrune final-test plan and adapter

Updated December 2, 2026. The active executable freeze is
`results/agentprune/final_test_v2/plan.json`; the earlier plan-only v1 remains
unchanged. This is a separate final-test lifecycle and cannot inherit development
funding receipts. No final-test provider calls or funding receipts were created
while implementing it.

## Shared evaluation identity

AgentPrune, the paper baselines and the eventual controller use the same question
IDs within supported benchmarks, through `src/final_cohort.py` and
`configs/final_test_cohort.yaml`: 1,319 GSM8K, 254 AQUA-RAT, 180 Multi-Arith,
300 SVAMP, the exact locked 153 MMLU questions and active-v2 80 HumanEval tasks.
AgentPrune supports all **2,286 questions**. Other methods must report unsupported
tasks explicitly. Settings, prompts, trained states and journals remain method
specific. Freeze the controller before final testing; never tune it from test
outcomes. Report each benchmark separately and pair methods by question ID.

## Frozen AgentPrune behavior

Use only the pruned arm of `controlled_no_tools_flattened_v1`, with
`explicit_choice_v2`, sampled inference, five agents, two reasoning rounds and
four code rounds. Keep `gpt-4o-mini-2024-07-18`, temperature 1,
2,048 output tokens and 60-second timeout. All within-question communication,
aggregation, parsing and learned state retain the development-validated behavior.
The original setup Config's `study_purpose: validation_smoke` remains provenance;
the new adapter's plan, run and funding scope are strictly `final_test`.

Reuse all six real banks from
`results/agentprune/choice_v2_format_check_12_live_v1/` exactly, including original
study IDs, logits, masks, optimizer state, history, timing and setup membership.
Do not repeat setup or relabel historical source hashes. Preserve unknown
failed-attempt exposure in setup-inclusive accounting. There are **25,946 logical
generation calls and zero new setup calls**. This is a controlled adaptation,
not an official-paper reproduction or evidence of gains.

The frozen **$20 evaluation ceiling** is a proposed hard cap, not a cost estimate
or authorization. The physical-attempt cap is 26,046, including 100 attempts of
headroom for explicitly inspected recovery. This does not permit automatic
retries, answer repairs or replacements. Conservative reservations can stop an
incomplete run before the ceiling. Original setup costs are already historical
and appear separately and in setup-inclusive reporting.

One question worker runs at a time under an exclusive run lock. The study-wide
allowance is 500 RPM / 200,000 reserved TPM / 0.12-second minimum starts, within
the seven-instance allocation. All generation within this instance shares that
allowance. Rolling state is incremental; resume verifies its entire chain and
head. The CLI prevents Mac idle sleep while running and checks that the lid is
open before dispatch. Keep the lid open: closing it mid-request can still
interrupt an in-flight call. Unknown lid state or stale admission stops dispatch.

## Preflight: checks before starting

Preflight verifies exact membership, data/source hashes, dependency versions,
bank provenance/reload and the proposed limits. With `--check-evaluator`, it also
checks the pinned local Docker image and runs one publicly defined correct and
one incorrect synthetic program. It does not use held-out hidden tests or send
model requests. Model access, current rates/account headroom and funding require
separate confirmation before live authorization.

```sh
.venv/bin/python -m experiments.agentprune_final check \
  --plan results/agentprune/final_test_v2
.venv/bin/python -m experiments.agentprune_final preflight \
  --plan results/agentprune/final_test_v2 --check-evaluator
```

The passing preflight is `results/agentprune/final_test_v2/preflight_docker_access.json`;
`readiness.json` records 146 passed tests and one optional source-oracle skip.
The initial sandbox Docker-socket denial is retained separately in `preflight.json`.
The active locator is `configs/agentprune_final_test_lock.json`.
A failed evaluator check blocks live generation; there is no host-code fallback.
The adapter repeats public synthetic probes before dispatching unfinished live
work. Fully completed generation replay requires no receipt, API key or container.

## Live lifecycle after separate funding approval

The commands below describe future execution; their inclusion does not authorize
or launch it. Initialization creates an empty run, not a provider request.
Authorization requires explicit confirmation, probes the evaluator and writes a
new plan/run/limits-bound final-test receipt valid for 24 hours. Renewal uses a
new receipt file and the same frozen run limits.

```sh
.venv/bin/python -m experiments.agentprune_final initialize \
  --plan results/agentprune/final_test_v2 \
  --run results/agentprune/final_test_live_v2 --backend openai
.venv/bin/python -m experiments.agentprune_final authorize \
  --run results/agentprune/final_test_live_v2 \
  --output results/agentprune/final_test_live_v2/funding_1.json \
  --funding-confirmed --rates-confirmed
.venv/bin/python -m experiments.agentprune_final evaluate \
  --run results/agentprune/final_test_live_v2 --backend openai \
  --authorization-file results/agentprune/final_test_live_v2/funding_1.json
.venv/bin/python -m experiments.agentprune_final score \
  --run results/agentprune/final_test_live_v2
.venv/bin/python -m experiments.agentprune_final report \
  --run results/agentprune/final_test_live_v2
```

Supply credentials only through the environment. Real runs reject fixture
providers and fixture banks; fixture execution is explicitly simulated and
cannot obtain live funding receipts. No training command exists in this adapter.

## Scoring, recovery and reporting

Only public task fields enter runtime generation. References stay separate;
HumanEval hidden tests load only during offline scoring from the exact active-v2
**test** evaluator tasks after outputs commit. Setup and the 12 prospective
format-development items are disjoint from final questions; the shared loader
also checks the historical 282 development questions.

Invalid answers, refusals and truncated final outputs are retained and scored
false without repair. Infrastructure failures, unknown usage, model/context
mismatches, budget violations or corrupt evidence stop dispatch. Journals retain
failed-attempt reservations. Missing, emptied or truncated journals and rate
histories fail closed, including when completed result files remain. Resume
reconstructs committed outputs from identical banks, seeds and journal responses;
it never calls a provider to replace a committed answer.

Recovery is an explicit offline action on exact failed/uncommitted call IDs:

```sh
.venv/bin/python -m experiments.agentprune_final recover \
  --run results/agentprune/final_test_live_v2 --call-id EXACT_CALL_ID
```

It preserves prior attempts/reservations and sends no request. Inspect and obtain
any needed user recovery authorization before resuming. Committed responses
cannot be regenerated. Scoring infrastructure failures can be retried offline
using the same saved generation.

Reporting includes per-benchmark correctness/completion bounds, calls, input and
output tokens, cached tokens, messages/UTF-8 bytes, summed provider latency,
optimizer timing, evaluation-only and setup-inclusive known costs and held
unknown exposure. Latency excludes pacing and offline scoring; bytes are not
billed tokens. There is no dense ablation, pooled accuracy or savings claim.
Source changes require a fresh plan, never rewritten historical hashes.
