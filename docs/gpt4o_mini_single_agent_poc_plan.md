# GPT-4o-mini single-agent proof-of-concept plan

Status: implementation plan only; no live requests authorized or performed by writing this file.
Prepared: 2026-11-30.

Implementation note (2026-11-30): the workflow is now written in
`src/openai_client.py`, `src/single_agent_poc.py`, and
`experiments/single_agent_poc.py`, with config and usage guide. It uses a separate
one-slot journal rather than modifying historical execution/synthesis contracts.
The user explicitly requested no testing or live calls while the account is
unfunded. Implementation remains unverified; no results are claimed. See
`docs/gpt4o_mini_single_agent_poc.md` for actual CLI commands and funding guards.
Input reservations use UTF-8 byte bounds plus fixed message overhead, so this
implementation does not require a tokenizer download or an additional tokenizer
dependency during offline preparation.

## 1. Objective and fixed scope

Measure single-agent baseline accuracy and observed error headroom on the six
implemented benchmarks, using GPT-4o-mini. The project direction is fixed; this
experiment does not decide the controller architecture or establish that
communication improves accuracy.

- One agent, one reasoning round, one generated answer per selected question.
- No peer messages, self-revision, answer ensemble, controller, or synthesis call.
- Up to 50 validation questions per benchmark; use all eligible validation items
  if fewer than 50 exist. Preserve training and held-out test membership.
- Score numerical answers by existing exact match, AQUA-RAT with A–E labels,
  MMLU with A–D labels, and HumanEval with isolated functional evaluation.
- Use fresh, private artifacts under `results/`; do not overwrite historical runs.
- Do not change billing, install/start virtual machines, or purchase credits.

The user reports having added an API key and worked through Docker setup. This
does not establish current API credit/model access or a healthy evaluator. Those
remain execution preflight checks. Never read or print the key for planning.

## 2. Confirmed repository capabilities and gaps

Existing components to reuse:

- `src/benchmarks.py`: `BenchmarkItem`, `GSM8K`, `AQUARAT`, `MultiArith`, `SVAMP`,
  `MMLU`, `HumanEval`, and `make_benchmark()` implement data and answer contracts.
- `src/agents.py`: `Agent.build_prompt()` and `Agent.reason()` support an empty
  inbox and empty history, including the Python function-body continuation format.
- `src/evaluation.py`: numerical/option extraction and benchmark scoring.
- `src/code_support.py`: `parse_continuation()` provides the HumanEval parsing
  contract; persist its output rather than inventing a new code-extraction rule.
- `src/code_evaluator.py`: `preflight()` and `ContainerEvaluator.evaluate()`
  check the local evaluator and distinguish candidate failures from infrastructure
  failures. `experiments/humaneval_runtime.py` exposes explicit runtime commands.
- `src/execution.py`: `Execution` and `inspect_execution()` implement exclusive
  writers, durable identities, whole-question recovery, and result reconciliation.
- `src/code_journal.py`: `CodeJournalBackend` journals requests, responses, and
  attributable failure usage, including explicit unknown usage.
- Prepared arithmetic, MMLU, and HumanEval artifacts already exist locally.
- `.gitignore` excludes `.env` and new result artifacts by default.

Confirmed integration gaps:

1. `experiments/run_baseline.py` only accepts `mock` and `gemini` backends. No
   current OpenAI generation adapter is present in the shared backend interface.
2. `src/experiment_plan.py:preparation_api()` supports prepared arithmetic, MMLU,
   and HumanEval, but not GSM8K/AQUA-RAT. `build_plan()` requires Gemini.
3. `src/runner.py:_run_question()` unconditionally calls a synthesizer for code,
   even with one agent and one round. Numeric/option output uses voting.
4. `Execution.__init__()` and `inspect_execution()` assume an additional code
   synthesis slot. Existing experiment-plan request estimates do so as well.
5. `GSM8K.load()` uses the supplied seed for partitioning and selection; changing
   it would change development membership. Its default revision is `main`.

Consequently, setting `--agents 1 --rounds 1` alone does not implement this study.
Historical GPT-5-mini planning artifacts must not be treated as executed runs,
reused approval, or the new provider implementation.

## 3. Frozen validation cohorts

Planned counts, based on current local preparations and native dataset contracts:

- GSM8K: 50 from the existing seed-42, 20% development validation partition.
- AQUA-RAT: 50 from native validation; preserve the native train/test partitions.
- Multi-Arith: 50 from 82 prepared validation items.
- SVAMP: 50 from 140 prepared validation items.
- MMLU: 50 from 1,503 prepared validation items.
- HumanEval: all 32 prepared validation tasks; do not borrow the 50 test tasks.

Total: **282 unique questions and 282 nominal generation calls**, including smoke
items. Recovery attempts, if explicitly authorized, add physical calls and costs.

At preparation, verify actual counts and fail clearly if the expected preparation
has changed; never silently substitute another split, release, or sample size.

Selection policy:

- Seed 42; no difficulty filtering or selection based on references, model
  correctness, prior diagnostic outcomes, or desired headroom.
- For GSM8K, retain partition seed 42 and validation fraction 0.2. Pin revision
  `740312add88f781978c0658806c59bc2815b9866` used by the historical pilot after
  verifying it against the retained cache. Separate any subset-order seed from
  the partition seed instead of passing a new seed into `GSM8K.load()`.
- Pin AQUA-RAT to its existing full revision
  `33301c6a050c96af81f63cad5562cb5363e88971` and retain A–E options.
- Reuse prepared-data membership and overlap exclusions for the other adapters.
- For MMLU, deterministically shuffle eligible subject names, then sample one
  item from each of the first 50 subjects using stable local RNG. There are 57
  published subjects, so 50 questions cannot cover every subject. Record chosen
  and omitted subjects. If the eligible source has fewer subjects, use balanced
  round-robin sampling until 50 unique items are selected.
- Detect duplicate IDs and normalized question groups. Do not split known groups
  across train/validation, or silently remove prepared exclusions. Report known
  cross-benchmark overlap; pooled totals must not imply independent questions.
- Freeze ordered public questions and separate references, with source revisions,
  membership, preparation/source hashes, and the exact rendered prompt hashes.

GSM8K/AQUA-RAT cache acquisition must be a separate explicit preparation operation
if needed. Running or resuming inference must never download or reselect data.

## 4. Model and prompting contract

Proposed model: `gpt-4o-mini-2024-07-18`, through the official OpenAI API.
Use an explicit snapshot, no fallback or model substitution. Official documentation
currently lists this snapshot as deprecated, with shutdown on January 14, 2027;
the intended mid-December experiment precedes that date. Recheck before execution.

Proposed request settings:

- Standard synchronous Chat Completions; a single text/user message containing
  the frozen rendered prompt; `n=1`, temperature 1, output cap 2,048 tokens.
- Use the output-limit parameter supported by the installed official SDK and
  model. Verify the exact request schema during implementation.
- No tools, browsing, response chaining, hidden reasoning settings, or automatic
  retries. Set SDK retries to zero and an explicit timeout (proposed 60 seconds).
- Load `OPENAI_API_KEY` only when pending authorized generation exists; never
  put it in a plan, prompt, manifest, error dump, URL, or provider-response log.
- Record requested and returned model IDs, SDK version, request ID where present,
  finish reason, provider token usage, latency, and sanitized error category.

Reuse `Agent.build_prompt()` with agent 0, no custom role, no history, and an
empty inbox. Use its default numeric and code instructions. For option tasks,
use `concise_option_v2` with the correct benchmark label set and existing parser.
Freeze this choice; the prompt is part of the baseline definition.

For HumanEval, the agent directly produces the function-body continuation.
`parse_continuation()` processes that same output; do not run synthesis, repair,
candidate selection, visible tests, or model feedback. The task prompt's original
public docstring is allowed. Hidden tests/references stay outside prompts.

## 5. Implementation approach

Prefer an isolated POC orchestration path with shared helpers, keeping existing
multi-agent behavior unchanged:

1. Add `src/openai_client.py` implementing `LLMBackend`/`Completion`, sanitized
   `last_response` usage evidence, explicit settings, and provider lifecycle.
   Add the official OpenAI SDK and a local tokenizer dependency if not installed.
2. Add `src/single_agent_poc.py` for the versioned cohort/plan contract,
   single-answer generation, budget ledger, and scoring coordination.
3. Add `experiments/single_agent_poc.py` for the proposed CLI below, plus
   `configs/gpt4o_mini_single_agent_poc.yaml` for the proposed frozen settings.
4. Call `Agent.reason(question, 1, ())` directly and extract the sole answer,
   rather than using the multi-agent runner's vote or unconditional synthesis.
5. Reuse the durable execution/journal machinery after introducing an explicit
   execution mode that fixes expected slots at one per item. Audit both writer
   and inspector, not just the manifest constructor. Missing mode in historical
   manifests must retain the old code-synthesis semantics. Version new identity
   fields and validate them consistently on resume.
6. Keep existing `build_plan()` semantics intact. The POC-specific planner should
   reuse prepared-data APIs and hashing helpers without weakening old plan checks.
7. Keep generation commit separate from scoring commit. If evaluator execution
   fails after a durable model response, retry evaluation offline against that
   exact response instead of regenerating the answer.

If shared execution changes would require a broad migration, document that before
implementation and use a separate versioned one-slot execution contract with
equivalent durability checks. Do not mislabel POC data as a legacy code run.

## 6. Costs and application-enforced spending

Official standard text rates checked for this plan: $0.15 per million input tokens
and $0.60 per million output tokens. Cached input is $0.075/million; assume no
cache discount in reservations or estimates. Prices are frozen into plan evidence
and must be rechecked before running.

With 500 input tokens per item, estimated consumption for 282 calls is:

- 500 output tokens per call: $0.10575.
- 1,000 output tokens per call: $0.19035.
- All calls reaching the 2,048 output-token cap: $0.36767 (rounded).

These are illustrative generation estimates, not observed usage or an account
deposit. Calculate the real prompt-token estimate from all frozen prompts before
execution. Local container scoring has no provider API fee; local compute costs
and any separately purchased cloud resources are outside the API estimate.

Propose **$1.00 total run authorization**, shared across all six benchmarks,
smoke calls, restarts, and sessions. This document proposes that limit; it does
not authorize live spending. API credits may cover usage but do not make tokens
unmetered. Do not purchase credits or enable auto-recharge on the user's behalf.

Budget enforcement requirements:

- Serial dispatch and one exclusive writer across the entire study.
- Before dispatch, durably reserve a conservative per-call maximum using frozen
  input-token bounds, message overhead margin, the output cap, and standard rates.
  Record the tokenizer/version and bound method. A raw point estimate is not a
  hard upper bound: define a defensible bound and refuse unbounded dispatch.
- Require known spend + unresolved reservations + the next reservation <= $1.
- Persist reservation before `request_started`; reconcile releases only when
  evidence proves no dispatch or complete attributable usage establishes cost.
- Retain maximum reservation for timeout/ambiguous/unknown-usage attempts. Explicit
  recovery needs a fresh reservation; it does not erase earlier possible charges.
- If observed input usage exceeds its reserved bound, halt and report the budget
  assumption violation. Do not claim guaranteed invoice accuracy from local logs.
- Freeze prices and budget identity on resume. Increasing the cap needs a new
  explicit authorization; a dashboard alert is not an application hard stop.

## 7. Preflight, smoke, execution, and recovery

Planning/checking/inspection/scoring must not initialize a provider or load secrets.
Implementation and tests may proceed offline after this plan is reviewed.

Before any paid generation:

1. Verify frozen source/data/settings and request counts, offline tests, prompt
   budgets, output directory freshness, and current documented model access.
2. Verify key presence without displaying its value, project selection, active API
   credits/billing and account rate limits. Existence of `.env` is not proof of
   access. A metadata lookup is not proof of available funds or a free tier.
3. Run the existing HumanEval preflight before spending on any HumanEval item.
   Require its local Unix-socket Linux context, exact image, source label, and
   container isolation. Do not start/rebuild it automatically or fall back to host
   execution. The user's reported Docker work still needs this check.
4. Obtain execution authorization bound to the frozen plan and $1 maximum. This
   is a paid-provider contract; do not reuse Gemini-only free-tier receipts or
   falsely set `billing_disabled` for OpenAI.

Smoke stage: two predetermined items from each benchmark, **12 calls total**, all
inside the 282-question cohort. Report completion, parsing, truncation, evaluator
health, usage, and cost. Inspect operational quality, not favorable accuracy.
Stop after smoke so the operator can review the concrete evidence before the
remaining 270 calls. Correctness must never select replacement smoke questions.

Continue only with the same frozen settings and authorized budget. Keep compatible
smoke outputs as canonical. Prompt/output-limit/source changes require a fresh plan
and separate run; link and report earlier expenses without pooling performance.

Durability and recovery:

- Persist request start, response, and canonical generation commit before scoring.
- Represent not-started, completed, failed, and ambiguous generation states;
  scoring has its own pending/completed/infrastructure-error states.
- Invalid or truncated completed outputs are observed outcomes, not permission
  to regenerate a better answer. Record them and apply the frozen scoring policy.
- No SDK/HTTP automatic retries or silent fallbacks. Auth/quota/model/budget
  failures halt dispatch. A started call with no attributable outcome is ambiguous.
- Resume skips committed responses even when scoring is pending. An evaluator
  retry reads committed code and requires no API client or new model cost.
- Explicit restart applies only to named failed/ambiguous generation slots;
  preserve every prior attempt and cost. The first valid durable generation is
  canonical, never the highest-scoring one. Corrupt/partial evidence fails closed.

## 8. Scoring and report definitions

Keep raw output, parsing status, finish reason, normalized answer/code, and score
separate. A returned invalid answer is incorrect under benchmark rules. An API or
evaluator infrastructure failure has unknown correctness and is not silently
counted as a model reasoning error. Report truncation both separately and under
the frozen scoring contract; do not discard difficult outputs after seeing them.

Per benchmark, report:

- Planned, attempted, generation-completed, scored, correct, incorrect, invalid,
  truncated, infrastructure-failed, ambiguous, and not-started counts.
- Accuracy among scored items (HumanEval: empirical pass@1, one sample per task),
  exact numerator/denominator, and completion coverage. Include planned-cohort
  lower/upper bounds when outcomes are missing; no completed-cohort claim if partial.
- A descriptive 95% Wilson interval for scored correctness. State that MMLU's
  balanced subject sample is small and not a full-benchmark estimate; intervals do
  not capture all sampling/model variation. Group known duplicates for any pooled
  analysis, or omit a pooled interval.
- Known provider input/output/cached tokens; observed standard-rate cost estimate,
  unresolved maximum reservations, physical attempts, API latency, evaluator time,
  overall wall time, and remaining authorized budget. Never report unknown as zero.
- Descriptive error headroom and ceiling effects. Do not set an arbitrary
  go/no-go accuracy threshold. No claim that errors will be fixed by communication,
  or that one near-perfect 50-question sample solves a benchmark.

Retain original AQUA benchmark labels and flag parsing/key concerns separately;
do not rescore or replace questions after viewing results. Label all findings as
validation sanity checks, not final held-out research results.

## 9. Proposed commands and private artifact layout

The following are future interfaces, **not existing runnable commands**:

```sh
.venv/bin/python -m experiments.single_agent_poc prepare --config configs/gpt4o_mini_single_agent_poc.yaml --output results/gpt4o_mini_poc_v1/plan
.venv/bin/python -m experiments.single_agent_poc check --plan results/gpt4o_mini_poc_v1/plan
.venv/bin/python -m experiments.single_agent_poc run --plan results/gpt4o_mini_poc_v1/plan --stage smoke --authorization-file LOCAL_RECEIPT --output results/gpt4o_mini_poc_v1/run
.venv/bin/python -m experiments.single_agent_poc inspect results/gpt4o_mini_poc_v1/run
.venv/bin/python -m experiments.single_agent_poc run --plan results/gpt4o_mini_poc_v1/plan --stage remaining --authorization-file LOCAL_RECEIPT --output results/gpt4o_mini_poc_v1/run --resume
.venv/bin/python -m experiments.single_agent_poc score --plan results/gpt4o_mini_poc_v1/plan --output results/gpt4o_mini_poc_v1/run
.venv/bin/python -m experiments.single_agent_poc report results/gpt4o_mini_poc_v1/run
```

`plan/`: manifest, public questions, separate references, rendered prompts,
selection/subject audit, price/token reservations, source/dependency hashes.
`run/`: plan binding, exclusive lock, request/progress/session journals, durable
generation results, separate scores, budget ledger, sanitized evaluator errors,
machine-readable report and readable summary. Keep authorization receipts ignored.
Do not copy `.env`, raw HTTP headers, or credential-bearing SDK objects.

## 10. Implementation sequence and acceptance criteria

1. Frozen cohort/planner: verify six adapters, stable membership, source pinning,
   50/50/50/50/50/32 counts, disjoint test protection, MMLU sampling, prompt hashes.
2. OpenAI adapter: mocked request/usage/error handling and disabled retries;
   add SDK/tokenizer versions to reproducibility metadata.
3. Single-answer execution: one-slot mode, persistent accounting and explicit
   recovery, direct code scoring with no synthesizer, historical compatibility.
4. Offline scoring/reporting: evaluator failure recovery and clear denominators.
5. CLI/config/docs and focused tests; run relevant regression suites once changes
   are complete. Record actual results rather than inventing expected pass counts.
6. Present frozen counts/settings/cost bounds for live authorization; run smoke
   only after that authorization, then inspect before continuing the remaining set.

Required meaningful tests:

- Scripted backend is called exactly once for each completed selected item,
  including HumanEval; no vote, repair, peer messages, or synthesis request.
- References, rationales, and hidden tests never enter rendered prompts/requests.
- Numeric/A–E/A–D extraction and direct code continuation preserve scorer rules.
- Frozen selection is deterministic; IDs, groups, source/settings tampering, and
  unrelated supplied plans fail before provider initialization or scoring writes.
- Smoke is a fixed subset, costs count once, and resume never regenerates it.
- Budget reservation survives a crash before/after dispatch, unknown usage stays
  reserved, restart cannot overspend, and the cap is shared across benchmarks.
- Completed-generation/failed-evaluator recovery performs zero new provider calls.
- Invalid/truncated answers are retained; incomplete generation is not a label.
- No credential reads/client construction on prepare/check/report or completed
  resume; sanitized logs/errors contain no test key even on failures.
- Existing Gemini, legacy code-synthesis execution, journal, and snapshot tests
  continue to pass. Container tests run when runtime is available; otherwise
  report them as unverified rather than a successful evaluator integration.

Outstanding runtime facts: current project credits and model access, current rate
limits, evaluator health, cached GSM8K/AQUA availability, and measured prompt-token
bounds. These do not block implementation planning and must not be assumed from
the presence of an API key or historical receipts.

## 11. Official references

- GPT-4o-mini model, snapshot, token limits, and pricing:
  https://developers.openai.com/api/docs/models/gpt-4o-mini
- Model retirement schedule:
  https://developers.openai.com/api/docs/deprecations
- Chat Completions request schema:
  https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create
- API key setup:
  https://developers.openai.com/api/docs/guides/api-keys
- Eligible subscription API credits (must be claimed, not assumed):
  https://developers.openai.com/api/docs/guides/chatgpt-api-credits

Recheck official request parameters, rates, and access before live execution.
