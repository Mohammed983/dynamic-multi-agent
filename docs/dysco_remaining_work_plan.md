# DySCo remaining work

Status: December 1, 2026. This is a prospective checklist, not evidence that its
unchecked steps have run. See [the integration guide](dysco.md) and
[the original implementation plan](dysco_implementation_plan.md).

## Target and current implementation

Run the controlled `dysco_paper_guided_gpt4o_mini_v1` adaptation through the OpenAI
API on the existing frozen cohort. Match the earlier single-agent experiment:
`gpt-4o-mini-2024-07-18`, temperature 1, 2,048 maximum output tokens, 60-second
timeout, and, for the historical sequential profile, at least five seconds between request starts. Generation settings
come from `configs/gpt4o_mini_single_agent_poc.yaml`, referenced by
`configs/dysco.yaml`; the adapter enforces `src/openai_client.py::MODEL`.

Routing, critique/revision/judge stages, trust/voting/stopping, frozen-cohort
planning, accounting, recovery, fixture simulation and offline scoring exist.
There is no trained-checkpoint requirement. The first real smoke completed on
December 1, 2026; its evidence and provisional cost forecast are recorded below.

## Work required for a usable API comparison

Current bounded development work follows [the experiment protocol](EXPERIMENT_PROTOCOL.md)
and `configs/dysco_validation_profile.json`. The user authorized additional
operational validation with early stopping. A separate four-question-worker
profile replaces sequential pacing without changing within-question stage
barriers. The current pointer is `results/dysco_validation_active.json`.

The first fast v2 attempt retained seven completed outcomes, one invalid
keep/changed-answer response, and three partial traces. All 369 calls replayed
without new generation; cost was $0.03531165 and exposure reconciled. Its frozen
runtime and interrupted audit remain under
`results/dysco_bounded_validation_20261202_041614/`. The current v3 prompt places
the stored answer immediately beside the output instructions. Both real malformed
responses remain invalid regression fixtures. New v3 validation uses a fresh plan
and 40 unattempted questions; it has a $1 supplemental cap inside the aggregate
$4 ceiling, including all prior DySCo expenditure. All 59 focused/concurrency
tests passed; the core 52 passed separately. The first v3 attempt then retained
15 completed outcomes, one capitalization-only invalid critique and three partial
traces (621 calls, $0.0666603). The follow-up parser accepts case variants of
Agreement/Decision enum values while preserving exact field labels, answers and
semantic keep checks. Historical invalids remain unchanged. A fresh parser-bound
plan then passed the **20-question early-stop checkpoint**: four fresh questions
per supported benchmark, zero invalids, 768 calls, $0.0824772, 6.13 minutes.
All 162 judge responses parsed, the longest critique was 92 words, and three
capitalized agreement values were accepted in real responses. Full trace replay
and credential-free completed resume added zero calls; usage/exposure reconciled.
All 61 focused/concurrency tests and the core 54 passed. The other 20 selected
questions were deliberately left unrun, with the stopping decision recorded.
The easy-to-find result/cost index is **`results/dysco_validation_index.json`**.
It includes per-benchmark paired reporting, source-bound evidence, prior failed
runs and forecasts. Total DySCo cost across all five runs is $0.2697021 at frozen
token rates. The 250-supported-question development forecast is about $1.03 and
1.28 hours under four-worker scheduling; the larger 2,206-supported-question
final-test forecast is separately labeled. These are projections, not invoices.
No final held-out inference is authorized or performed by this development work.

The checked live-smoke items below describe historical **prompt protocol v1**.
The historical **v2** revision prompt clarifies keep/revise decisions against the
stored answer field; the parser is unchanged. V1 evidence remains readable and
immutable, but v1 plans cannot dispatch under the new protocol.

V2 follow-up evidence is in
`results/dysco_revision_contract_v2_20261201_220748_fae692/`, also referenced by
`results/dysco_latest_prepared_plan.json`. All 50 focused tests passed, including
the observed contradictory response remaining invalid and committed on replay,
numeric-equivalent keep responses, reference isolation, and historical reporting.
Fresh-plan fixture execution/resume/scoring retained 300 synthetic dispatches
and unchanged tokens/cost, with zero new live API calls. Original v1 plan,
results, scores and journal hashes were unchanged. The proposed v2 budget is $4;
no funding receipt was created.

- [x] Authorize and score a new v2 real smoke; verify no-generation resume and
  assess live parsing and cost before broader validation.
- [x] Run bounded broader operational validation under a frozen prompt/parser
  protocol, preserving all earlier invalids and partials. Stop early after the
  clean 20-question v3/parser-v2 checkpoint and exact replay/accounting checks.
  This is operational evidence; it does not guarantee future conformance or
  establish full-cohort completion or an accuracy improvement.

V2 live smoke subsequently completed under explicit smoke-only authorization:
444 API calls, ten completed questions, zero invalids, six correct answers,
172,882 input tokens, 37,074 output tokens, zero cached tokens, and $0.0481767
at frozen rates. Maximum critique length was 94 words; 96 judge responses
parsed successfully. Usage/cost accounting reconciled with no unresolved
exposure. Credential-free resume and full request/checkpoint/outcome replay
added no API calls. Original v1 evidence hashes were unchanged. The operational
smoke gate passed; broader validation and final testing remain unrun.

Find this review via `results/dysco_live_smoke_v2_index.json` or
`results/dysco_current_live_smoke_index.json`. The v2 run's `cost_estimate.json`
projects approximately $1.15624 for the remaining 240 validation questions
(about 14.8 hours sequentially), or $1.20442 for all 250 including smoke.
These are provisional projections, not invoices or funding authorization. The
same plan retains its $4 hard ceiling; only smoke was authorized.

- [x] Prepare a fresh method plan after source changes; verify the exact frozen
  question IDs, reference hashes, settings and supported-task counts. Preserve
  historical plans and outputs rather than updating their hashes.
- [x] Re-run the focused tests below and the prepare/check/simulate/resume/score
  workflow. Retain evidence that resume does not repeat committed requests and
  that no reference answer enters solve, critique, revise or judge messages.
- [ ] Verify account access to the exact model, current rates and available
  funds. Calculate a method-specific budget: the ten supported smoke questions
  allow at most 780 attempts; the 250 supported questions allow at most 19,500
  calls. The earlier single-answer budget does not cover this method by default.
- [x] After explicit funding authorization, create a fresh plan-bound receipt,
  supply `OPENAI_API_KEY` through the process environment, and run only smoke.
- [x] Review real response parsing, the 120-word critique limit, judge scores,
  stopping, prompt size, provider usage, elapsed time and actual cost. Fix any
  observed incompatibility with regression coverage and prepare a fresh plan
  when executable behavior changes.
- [x] Score smoke offline and retain invalid/incomplete outcomes. Review smoke
  before separately authorizing the remaining cohort within the same budget.
- [ ] Complete per-benchmark reporting and the paired comparison against the
  saved single-agent outcomes, including coverage, calls, tokens and costs.
  The offline `compare --baseline` command now implements this reporting;
  completing the real cohort remains required for final results.

## Scope decisions and reproduction work

- [ ] If all six benchmarks are required, design and implement a separately
  labeled HumanEval adaptation with code-state diversity, public-only judge
  inputs, body-continuation output and isolated offline evaluation. Currently
  all 32 HumanEval rows are `unsupported_method`; do not count them as evaluated.
- [ ] Authenticate executable author code if it becomes available and add
  official trace/parity checks. Current prompts, length proxy, homogeneous-agent
  diversity, trust smoothing and judge mixture are documented local choices.
  Official parity is a separate claim, not a prerequisite for honestly labeled
  controlled-adaptation results.

## Verification and completion evidence

The explicitly approved ten-question live smoke is saved under
`results/dysco_live_smoke_20261201_201500_951523/`. Use the stable local index
`results/dysco_live_smoke_index.json` to locate the reports later. Its
`cost_estimate.json` retains per-question and per-benchmark calls, tokens, costs,
outcomes, forecasting formulas and caveats; `live/calls.jsonl` retains the sealed
request/response evidence. No remaining-cohort generation was authorized or run.

Observed smoke: 364 physical API calls, 128,399 input tokens, 29,694 output
tokens, zero cached tokens, and $0.03707625 in provider-token cost at frozen
rates. Nine outcomes completed and one was invalid (`inconsistent_revision_decision`:
the model said keep while changing its answer). The invalid outcome was retained
and scored incorrect, without repair or replacement. There were seven correct
answers across the ten smoke items; this small pilot is not a full comparison.
Maximum critique length was 84 words, judge responses parsed, the minimum
request-start gap was 5.000083 seconds, and usage/cost accounting reconciled with
zero unresolved exposure. A separate credential-free resume with provider
construction forbidden preserved the exact call-journal hash and added no API
calls. The live API acceptance gate passed; full-cohort completion remains false.

Provisional estimate: scaling the same two-per-benchmark sample to all 250
supported questions gives $0.92690625 total, including smoke, or $0.88983 for
the remaining 240. If every question uses all three communication rounds, the
observed per-round/stage mean costs instead project about $2.36 total. A $4
planning allowance gives headroom, but is neither authorization nor a guarantee.
The observed mix projects approximately 12.6 sequential execution hours for the
full cohort. These estimates assume unchanged prompts, output lengths and
stopping behavior; invalid early exits can reduce measured costs. Account
balance and invoice totals were not independently verified. HumanEval remains
unsupported and excluded from these estimates.

December 1 follow-up evidence is retained locally under
`results/dysco_readiness_20261201_200840_477396/`. The final focused command passed
47 tests. Its fresh plan verifies all 282 frozen identities/reference hashes,
250 supported rows, 32 unsupported HumanEval rows and ten supported smoke IDs.
Prepare/check/simulate/inspect/resume/verify-resume/score/report/compare completed.
The call journal hash, 300 synthetic dispatches, token totals and synthetic cost
were unchanged by resume; physical API calls remain zero. Historical plan and
baseline output hashes were also unchanged. The prompt-boundary canary test
passed for solve, critique, revision and judge messages. Fixture paired reports
are wiring evidence only. This completes the first two offline checklist items;
it does not satisfy real-smoke or full-comparison acceptance.

Implementation follow-up: `budget` provides output-only and conservative context
cost bounds. `verify-resume` retains an unchanged-journal proof for scored stages.
Reports now expose real-smoke/full-cohort acceptance gates and parsing/stopping
diagnostics; fixture results cannot pass those gates. `compare` checks exact
baseline/cohort/settings identity and retains missing pairs and unsupported
HumanEval. See the integration guide for command examples and proposed ceilings.
The earlier offline implementation follow-up created no funding receipt or live
request. The subsequently approved live smoke above is separate evidence; it
does not authorize remaining-cohort execution or establish available account
funds for that work.

Run `.venv/bin/python -m pytest -q tests/test_dysco_policy.py
tests/test_dysco_execution.py tests/test_dysco_cohort.py` as one command.
The command entry point is `python -m experiments.dysco --help`.

API readiness requires a scored real smoke with reconciled usage/cost and a
successful no-new-generation resume. Full comparison completion additionally
requires the supported frozen cohort and per-benchmark reports. Synthetic test
accuracy and a successful SDK mock do not satisfy either live acceptance gate.
