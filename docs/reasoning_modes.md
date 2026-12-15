# Running the reasoning-mode comparison

The implementation uses the same 282 frozen validation questions as the earlier
GPT-4o-mini run. Vanilla asks for the final-answer line and does not forbid
working or request step-by-step reasoning. CoT requests step-by-step
reasoning, and Self-Consistency (SC) samples the exact CoT prompt independently
five times by default. SC excludes the 32 HumanEval tasks.

Verification includes offline tests, real isolated container tests, and a bounded
live smoke run. No full benchmark comparison is claimed. See the
[implementation plan](reasoning_modes_implementation_plan.md) and
[historical prompt audit](reasoning_modes_historical_audit.md).

## Prepare and check offline

From the repository root:

```sh
.venv/bin/python -m experiments.reasoning_modes prepare \
  --config configs/reasoning_modes.yaml \
  --output results/reasoning_modes_v2/plan \
  --budget-usd 3.00
.venv/bin/python -m experiments.reasoning_modes check \
  --plan results/reasoning_modes_v2/plan
```

The budget above is a **proposed ceiling for a new study**, not authorization to
spend. Preparation reports the conservative bound and refuses an insufficient
ceiling. It never loads credentials, initializes a provider, downloads data, or
starts Docker. The frozen prices are inherited historical evidence; verify rates,
model availability, and account access before any authorization. If they need to
change, update the implementation/configuration contract in a fresh plan rather
than editing historical manifests or hashes.

The default complete study has 282 Vanilla calls, 282 CoT calls, and 1,250 SC
calls: **1,814 nominal calls**. Extra physical recovery attempts also count and
consume the shared budget. The existing two-question-per-benchmark smoke subset
expands to 74 calls across the three modes; these calls are included in the total.

To choose other modes or sample counts, prepare a fresh plan in another directory:

```sh
.venv/bin/python -m experiments.reasoning_modes prepare \
  --output results/reasoning_modes_k3/plan --samples 3 --budget-usd 3.00
.venv/bin/python -m experiments.reasoning_modes prepare \
  --output results/reasoning_vanilla/plan --modes vanilla --budget-usd 1.00
```

`--modes` accepts `vanilla`, `cot`, and `self_consistency`. `--samples` is rejected
when SC is absent. Questions are always copied from the hash-verified historical
plan specified by `cohort_plan` in `configs/reasoning_modes.yaml`; no new dataset
sampling occurs. Source/prepared files must still match their frozen hashes.
Output directories must be fresh. Plans bind model, sampling settings, budget,
prices, prompts, parser/voting versions, dependencies, and executable source.

## Live execution after separate authorization

These commands are for a future explicitly authorized run. The old POC funding
receipt cannot authorize the new study. Confirm active API funding, current
model/rates, and the existing pinned HumanEval container before authorizing.
The backend uses no tools, history, peer messages, automatic retries, fallback,
or synthesis. The retained model lifecycle guard stops dispatch from January 14,
2027; access must also be checked before running.

```sh
.venv/bin/python -m experiments.reasoning_modes authorize \
  --plan results/reasoning_modes_v2/plan \
  --output results/reasoning_modes_v2/smoke_approval.json --funding-confirmed
.venv/bin/python -m experiments.reasoning_modes run \
  --plan results/reasoning_modes_v2/plan --output results/reasoning_modes_v2/run \
  --authorization-file results/reasoning_modes_v2/smoke_approval.json \
  > results/reasoning_modes_v2/smoke_output.json
.venv/bin/python -m experiments.reasoning_modes report results/reasoning_modes_v2/run \
  --save-prefix results/reasoning_modes_v2/smoke_report
```

Review the smoke report before separately authorizing the remaining stage:

```sh
.venv/bin/python -m experiments.reasoning_modes authorize \
  --plan results/reasoning_modes_v2/plan \
  --output results/reasoning_modes_v2/remaining_approval.json \
  --funding-confirmed --stage remaining --smoke-reviewed
.venv/bin/python -m experiments.reasoning_modes run \
  --plan results/reasoning_modes_v2/plan --output results/reasoning_modes_v2/run \
  --stage remaining --resume \
  --authorization-file results/reasoning_modes_v2/remaining_approval.json \
  > results/reasoning_modes_v2/remaining_output.json
.venv/bin/python -m experiments.reasoning_modes report results/reasoning_modes_v2/run \
  --save-prefix results/reasoning_modes_v2/full_report
```

Receipts are plan/stage/budget bound and valid for starting a session within one
hour. Failed/ambiguous slots require explicit `--restart-item SLOT_KEY` for exactly
the listed slots, a current receipt, and enough remaining conservative budget.
Do not discard earlier failed attempts or their unknown reservations.
Changing K or another frozen setting requires a fresh plan and run.

## Offline recovery and result interpretation

```sh
.venv/bin/python -m experiments.reasoning_modes inspect results/reasoning_modes_v2/run
.venv/bin/python -m experiments.reasoning_modes score \
  --plan results/reasoning_modes_v2/plan --output results/reasoning_modes_v2/run
```

Responses are committed before scoring. `score` resumes evaluation and aggregation
without any provider requests; it can retry a repaired evaluator against the same
saved code. Completed generation slots are never regenerated. A response with
unknown usage is preserved, retains its reservation, and blocks further generation.
An incomplete/torn journal fails inspection and needs evidence-preserving manual
resolution. A stale exclusive writer lock requires verifying that its process has
stopped before manual removal.

Numerical answers require the marker on the last line. An exact `#### <number>`
line is used as written. If that last line contains `####` but is not exact, the
last number after the marker is used. Options use `Final answer: X`, with A–E
for AQUA-RAT and A–D for MMLU. If that last line contains the marker but is not
exact, the last allowed option letter after the marker is used. The same
extraction and normalization apply to all new modes. SC gives each valid answer
one vote and selects the plurality. A tied top count takes the smallest number,
or the earliest letter when the answers are options. No valid answers is
unresolved and **incorrect**. Truncated/refused responses are invalid samples; no replacement
samples or early stopping are performed. A transport failure leaves a pending
slot until recovery, rather than becoming an invalid model vote.

HumanEval Vanilla returns the indented body directly. CoT may reason first, then
must end with exactly one fenced Python block containing the indented body. Only
the extracted code reaches the existing isolated evaluator. Ambiguous extraction
or invalid code is incorrect; evaluator infrastructure failure remains unscored.
SC HumanEval is not applicable.

Reports include per-benchmark accuracy with the **full frozen denominator**,
scoring coverage, provisional status, unresolved/invalid/truncated counts, known
input/output/cached tokens, physical API calls, and inference cost. The shared
five-benchmark comparison always uses 250 questions per mode. Six-benchmark
Vanilla/CoT totals include HumanEval and are labeled separately. Partial-run
accuracy is provisional, and unknown cost is null with separate known cost and
reserved exposure. Per-item/sample/attempt details and deterministic SC vote
histograms are available in JSON. Local voting adds no API calls; container
compute is separate from API inference cost.

New plans/runs are private ignored artifacts under `results/`. Historical
prompts/results are preserved and labeled separately from this new comparison.

## Verification recorded on 2026-12-01

- Full offline suite: `.venv/bin/python -m pytest -q` — 583 passed, 10 skipped.
  The 25 new mode tests exercise prompting, strict extraction, tie/no-vote scoring,
  accounting, budget/authorization guards, tamper detection, interrupted sample
  recovery, evaluator recovery, and durable aggregation.
- Real Docker integration: `RUN_HUMANEVAL_CONTAINERS=1 .venv/bin/python -m pytest
  tests/test_humaneval_containers.py -q` — all 10 passed outside the sandbox.
  The earlier preflight failure was denied sandbox access to the Docker socket,
  not evidence that the local engine was stopped.
- Independent exhaustive voting oracle: 17,748 cases passed across K = 1–5 and 7.
- Review found and fixed stale usage attribution after a local dispatch failure:
  undispatched requests now carry no previous response's token usage, and their
  cost is excluded consistently by the ledger and report. A regression test
  covers the failure and recovery.
- Prepared and checked `results/reasoning_modes_v2/plan` with K = 5 and a proposed
  $3 study ceiling. The full study's conservative frozen-rate reservation is
  $2.617037550 for 1,814 nominal calls. The original v1 plan is preserved; its
  executable source binding predates the accounting fix. Use v2 going forward.
- Verified all four copied historical cohort files remain byte-identical to
  their originals, and all 1,250 SC prompt hashes match corresponding CoT prompts.
  Historical results remain unchanged.
- With the user's authorization, completed the fixed 74-response live smoke
  stage: 12 Vanilla responses, 12 CoT responses, and 50 SC samples, producing 10
  aggregate answers. One separate access probe also succeeded. Closing the laptop
  interrupted one CoT request; its explicit recovery preserved the 15 responses
  already committed. There were 76 physical request starts including that failure
  and the probe, with no duplicate completed slots.
- Known probe-plus-smoke token cost is $0.011835150. The interrupted request has
  unknown usage and retains a $0.001470000 maximum reservation; its cost is not
  treated as zero. Current rates were checked against the
  [official model page](https://developers.openai.com/api/docs/models/gpt-4o-mini).
  The verification remained below its separately bounded $0.15 ceiling. Only the
  smoke stage was authorized; the remaining benchmark questions were not run.
- Independently reconciled per-mode token/call/cost totals, all 10 SC votes, and
  all four HumanEval program hashes. A completed smoke resume and offline scoring
  made zero additional API calls and left the generation journal byte-identical.
- Strict formatting produced seven invalid samples: two Vanilla HumanEval
  responses used prohibited enclosing code fences; four option responses ended
  with a punctuated letter (such as `D.`); one ended with `E. 3`. These are retained
  and scored according to the frozen explicit-format contract, not silently
  repaired. The two CoT HumanEval candidates extracted correctly: one passed and
  one produced a candidate runtime error. Operational verification does not imply
  every generated candidate is correct, nor establish comparative accuracy.
- Private reproducible evidence: `results/reasoning_modes_v2/verification/summary.json`,
  `smoke_report.json`, `vote_oracle.json`, and `live_verification.py`, plus the
  authoritative response/score/aggregate journals under `run/`.
