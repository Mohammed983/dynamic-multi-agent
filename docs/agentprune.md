# AgentPrune controlled integration

Current requested scope: **pruned-only validation smoke over the original 282
questions**, followed eventually by a separate final comparison against the user's
method. The active config freezes `study_purpose: validation_smoke` and
`evaluation_arms: [pruned]`; authorization and execution reject the dense arm.
The original 12-question checkpoint runs first, then the remaining 270 reuse its
committed answers. Reports show only planned arms, with no paired outcomes or
savings/break-even claim for this run. Real setup and explicit funding review
remain required. Historical two-arm studies and the optional dense ablation
remain available under fresh configurations, but are outside this run.

The completed run's 11 choice-format invalids have now been inspected offline.
The active YAML selects the AgentPrune-local `explicit_choice_v2` contract;
historical configurations retain `explicit_choice_v1`. The stricter plain final-line
prompt and bounded cosmetic parser require fresh plans and training, with no
historical score changes. See [the inspection findings](agentprune_invalid_answer_findings.md)
for all 11 cases, the five new legacy-syntax rejections, setup-reward differences
and the prospective validation evidence. The fresh 12-question v2 format check
completed with 12 canonical final lines and zero invalid outputs. This small
development smoke does not establish future zero-invalid behavior or an accuracy
gain. Its known setup/evaluation cost is $0.7901463, with $0.00545715 held exposure
from recovered failed attempts; the original 282-question results remain unchanged.

For local long-running inference, use process-scoped idle-sleep prevention and
keep the lid open. The diagnosed operator launcher at
`results/agentprune/choice_v2_format_check_12_live_v1/operator_resume_awake.py`
also waits before dispatch while the lid is closed and logs sanitized exception
types. `caffeinate -i` does not override lid-closed sleep. Sleep/wake correlations,
read-only connection probes, explicit recovery reviews and completed keyless
replay evidence are retained alongside the new study's `completion_verified.json`.

The implementation adds a separate spatial/temporal graph executor and held-out graph optimizer, without changing the synchronous topology runner or introducing a random-sparse baseline generator. Entry point: `python -m experiments.agentprune --help`. All new runtime code is under `src/methods/agentprune/`; `configs/agentprune.yaml` records the controlled settings and study/phase ceilings.

## Supported behavior and reproduction limits

`controlled_no_tools_flattened_v1` supports GSM8K, AQUA-RAT, Multi-Arith, SVAMP, MMLU and HumanEval. It uses the released script horizons: one reasoning round, two HumanEval rounds, five agents on MMLU, AQUA-RAT and HumanEval, and four agents on GSM8K, Multi-Arith and SVAMP. It keeps the shared frozen GPT-4o-mini snapshot, a final paid summarizer, and one-shot pruning after held-out setup. Optional periodic pruning and sampled/retained inference are explicit configuration choices. Pruning follows the released minimum-one/rounding behavior, including when the configured fraction is zero. A zero fraction is therefore not an unpruned comparator; use the dense arm.

Spatial channels carry current-round results through a DAG. Temporal channels carry only the last completed round, including allowed temporal self-memory. Round 1 may already contain spatial communication. Each question has fresh conversation state. Learned artifacts are frozen before evaluation; evaluation never supplies gradients or correctness feedback to the optimizer.

Prompts are original, explicitly versioned controlled adaptations, flattened into the existing single-user-message backend. Roles are fixed in agent order. There are no tools, generated-code execution during reasoning, few-shot examples, Wikipedia access, public-test reuse shortcuts, or upstream prompt copies. HumanEval requests a body continuation rather than the upstream full fenced module. Both dense and pruned arms use these same adaptations. Numeric and choice tasks reuse repository extractors; HumanEval uses the existing isolated evaluator. Hidden tests never enter generation prompts.

This is **not numerical reproduction of the paper**. Its low-rank objective lacks a released implementation and sufficient reconstruction details. Paper-faithful and exact upstream prompt/tool profiles are deliberately rejected, not silently approximated. Dedicated released adapters for AQUA-RAT/Multi-Arith/SVAMP are unavailable; those three use controlled adapters. Published model results and cost savings are not asserted.

The official graph policy has been cross-checked against commit `c544dd6a1858c02c6d5d371d23c6e6ff55e0be21`. The optional reference command verifies the checkout pin and graph-file bytes, then loads only its graph class with fake nodes; no upstream provider/tool imports or API requests execute:

```sh
.venv/bin/python -m experiments.agentprune verify-reference --checkout /path/to/AgentPrune
AGENTPRUNE_REFERENCE_ROOT=/path/to/AgentPrune .venv/bin/python -m pytest tests/test_agentprune.py -q --basetemp=/tmp/agentprune-tests
```

The oracle checks 108 combinations of rounds, seeds, optimization flags and repeated pruning/Adam updates for identical sampled edges, DAG cycle exclusions, log probabilities, learned logits and support masks. This does not establish upstream prompt, tool or published-result parity. The method-specific research checkout used during development is `/tmp/agentprune-research/upstream`; it is not installed, vendored or required by normal execution. See [the research plan](agentprune_implementation_plan.md) for section/file evidence and discrepancies.

## Offline preparation and inspection

Run from the repository root with its existing environment:

```sh
.venv/bin/python -m experiments.agentprune prepare --output results/agentprune/study_v1
.venv/bin/python -m experiments.agentprune check --study results/agentprune/study_v1
```

Preparation reads existing pinned local caches and prepared benchmark data; it does not fetch datasets, load credentials or instantiate a provider. It preserves the original 282 validation IDs (50 per reasoning benchmark and 32 HumanEval tasks), the original 12 smoke IDs, source hashes, references and evaluator identity. It audits setup pools against all available validation/test question groups across tasks, excludes cross-benchmark overlap and setup duplicates, and deterministically freezes five setup questions per benchmark. MMLU preparation preserves reserved-dev exclusions. HumanEval setup is restricted to active v2 training membership even when the historical cohort points to v1 data; former training tasks now assigned to testing cannot enter setup. Historical evaluation membership stays unchanged. A missing source, changed source checksum or insufficient disjoint pool fails preparation.

Read-only readiness checks are available separately:

```sh
.venv/bin/python -m experiments.agentprune preflight --study results/agentprune/study_v1 --checkout /tmp/agentprune-research/upstream --check-evaluator
```

This verifies frozen source files, reports policy/settings and logical call bounds, and optionally runs the 108-case oracle and public synthetic pass/fail probes inside the pinned isolated evaluator. An omitted checkout is explicitly reported as a skip. Evaluator failures are reported as blocked. No inference provider or credential is loaded. Account model access, rates and funds still need operator review; this command alone cannot establish API readiness. Pacing below five seconds is rejected. All learned graphs are validated before the first evaluation request, including graphs for benchmarks later in the stage.

`study.json` is the completion marker. `public.json` contains public evaluation questions; `private.json` contains evaluation references, selected training references and isolated-evaluator tasks. Canonical solutions are excluded from the frozen tasks. Never feed `private.json` to an inference backend. Method code, shared provider/scoring interfaces and installed versions are frozen; source changes require a fresh preparation. Historical cohort source-code hashes are not rewritten. Plans and journals are local ignored results.

The default ceilings ($20 total, $10 setup, $10 evaluation; 12,000 total calls, 4,000 setup, 7,000 evaluation) are configurable limits, **not spending authorization or a price quote**. Exact prompt reservations can exhaust them before completing a study. Reverify model access, current rates and sufficient funds before a live authorization. The model retirement guard refuses live dispatch from January 14, 2027 in America/Detroit time.

## Offline fixture execution

Train/evaluate default to `--backend fixture`. It produces obvious canned responses and labels the entire journal/artifacts as simulated. It makes no model request and cannot produce scientifically useful learned masks or performance estimates. HumanEval still requires the pinned isolated evaluator unless a test explicitly injects a fake evaluator; there is no host-execution fallback. Fixture and live artifacts cannot share a study journal or learned bank.

The tests exercise all six task paths with injected fake responses/evaluation, including an interruption during setup and offline rescoring after evaluator failure. They do not run actual dataset training or live smoke tests.

## Future funded execution

Use a fresh study for live execution. Export `OPENAI_API_KEY` through the environment; this method does not load `.env`. Explicitly preflight/start the existing HumanEval runtime through the established workflow. The entire setup/evaluation stage containing code tasks checks its evaluator before generation.

`authorize` is an operator assertion, not an account-balance or rate lookup. Do not pass its confirmation flags unless access/funding and the frozen rates have actually been checked. Authorization binds the study, limits, stage, arm and one-hour expiry. The runtime checks it again before every live request. No SDK retries or model fallback are added.

```sh
.venv/bin/python -m experiments.agentprune authorize --study results/agentprune/study_v1 --output results/agentprune/study_v1/setup_approval.json --stage setup --funding-confirmed --rates-confirmed
.venv/bin/python -m experiments.agentprune train --study results/agentprune/study_v1 --backend openai --authorization-file results/agentprune/study_v1/setup_approval.json
```

After setup, authorize and run the initial checkpoint for `--arm pruned`:

```sh
.venv/bin/python -m experiments.agentprune authorize --study results/agentprune/study_v1 --output results/agentprune/study_v1/pruned_smoke_approval.json --stage smoke --arm pruned --funding-confirmed --rates-confirmed
.venv/bin/python -m experiments.agentprune evaluate --study results/agentprune/study_v1 --backend openai --arm pruned --stage smoke --authorization-file results/agentprune/study_v1/pruned_smoke_approval.json
.venv/bin/python -m experiments.agentprune score --study results/agentprune/study_v1
.venv/bin/python -m experiments.agentprune report --study results/agentprune/study_v1
```

The active pruned-only checkpoint has at most 152 logical generation requests. The entire 282-question pruned run has at most 3,422 logical generation requests, plus 3,040 setup calls. These are workload bounds, not completion-cost estimates. An optional two-arm ablation would have at most 304 checkpoint requests together. Evaluation's study/phase caps include both arms and all attempts. No automatic transition to the remaining cohort occurs. After scoring/review, use a new `--stage remaining --smoke-reviewed` authorization and an explicit `evaluate --stage remaining` for that arm. Smoke scores must bind committed results before remaining evaluation is allowed. Successful smoke items are not regenerated. Full two-arm default evaluation has at most 6,844 logical calls; setup has 3,040 with the default iterations/batch size. These counts exclude explicitly recovered failures and assume no prompt/cost cap interrupts execution.

`learned_<benchmark>.json` contains graph masks/logits, setup keys, Adam state and optimization history. `setup_trace_*.json` records retained messages for each rollout. `result_*.json` records evaluation masks realized per round, inboxes, generated-output hashes, aggregation inputs and final text. Final summarization is never disguised as a free vote. The dense arm uses full base support with deterministic cycle filtering and all temporal candidates; the sampled pruned arm compares the complete learned/sampled pruning policy against this unoptimized dense executor. `inference_policy: retained` gives a distinct deterministic-support adaptation.

## Recovery and accounting

`calls.jsonl` durably records a conservative dispatch intent before calling the backend, then a canonical response or sanitized failure. A dispatch intent is a conservative attempt count: provider initialization or an expired authorization may stop before an actual network call. Responses record available provider model/request IDs, finish reason, refusal, usage and latency. Missing usage retains the full reservation and halts dispatch. Unknown/mismatched model or token bounds also halt; no committed answer may be regenerated to improve its score.

Rerunning the same train/evaluate command replays committed responses without additional calls. Setup replays deterministic RNG and Adam updates from the beginning of an incomplete benchmark, then checks saved rollout traces. A completed learned bank is reused. Scoring is offline and can be retried after evaluator infrastructure failure without regenerating answers.

For an exact failed/ambiguous **uncommitted** call, inspect the journal, explicitly permit recovery, then rerun the original command (with a fresh live authorization when necessary):

```sh
.venv/bin/python -m experiments.agentprune recover --study results/agentprune/study_v1 --call-id 'EXACT_CALL_ID_FROM_JOURNAL'
```

Recovery preserves prior attempts and their held reservations. It cannot restart completed invalid/truncated responses, repair unknown usage, or erase charges. Missing/malformed usage on a committed response requires external reconciliation; the implementation intentionally has no operator command that fabricates provider token counts. Partial journals, changed prompts, source/version drift and conflicting artifacts fail closed. Preserve incomplete files for diagnosis; a stale `writer.lock` or atomic-write `.tmp` needs manual inspection after confirming no writer is active. There is no automatic destructive repair.

Reports separate setup and evaluation tokens/calls, measured/held cost, evaluation arms and benchmarks, paired correct/wrong outcomes, completion/scoring coverage, invalid results, incomplete-cohort accuracy bounds, and delivered peer bytes/message counts (including aggregation). Fixture tokens/cost are synthetic estimates, never provider charges. Peer bytes are not model-token counts. No pooled benchmark accuracy is produced. Published token-reduction claims still require a funded comparison; there is no evidence of an accuracy gain here.

## Shared-infrastructure boundary

This implementation adds method-specific files only. It uses existing POC cohort verification (`current=False` with explicit data checksum checks), numeric/option extractors, body-continuation parsing, isolated code evaluation and the original string backend API. It does not require the concurrently introduced shared research-method modules, modify shared source/configuration/dependencies, alter any other plan, change existing topology semantics or create a random-sparse generator. Reconciliation can later migrate the method's ledger/message wrappers behind shared interfaces, with schema/profile changes and regression tests.

## Verification recorded during implementation

- Final method suite: **18 passed**, including the 108-case pinned-source oracle, six-benchmark synthetic execution/scoring, train/evaluation leakage rejection, retained-message checks, failed-attempt recovery with identical learned state, offline evaluator recovery, final-response recovery with unknown usage, cached-token costs, model mismatch and bounded smoke attempts.
- Original tracked regression tests plus the then-current 17 method tests: **600 passed, 10 skipped** in a stable source snapshot with an independent temporary test directory. The final additional missing-usage test and accounting changes passed the focused 18-test rerun. Initial in-place regression attempts encountered concurrent source changes and a shared pytest temporary-directory collision; those runs are not claimed as clean results.
- The wider snapshot included concurrent framework tests. Its missing `.env.example` and DyTopo requirements file were snapshot omissions, subsequently supplied for regression isolation; one ST-EVO AST-fixture failure belonged to the concurrent work and was not changed by this integration.
- Real-data offline preparation verified exactly **282 evaluation items, 30 disjoint setup items and 12 original smoke items** using local sources. No dataset replacement, inference request, actual benchmark training or paid smoke occurred.

Setup artifacts also record optimizer-only wall and CPU seconds separately from total setup elapsed time. Reports expose setup accounting per benchmark and, only when both arms are completely scored with known usage in an explicitly configured pruning ablation, evaluation-only savings, setup-inclusive savings and a descriptive break-even question count. These fields do not establish a statistical quality guarantee.

Reports expose optimizer wall/CPU and elapsed setup time under `setup_timing_by_benchmark`. Fixture reports never emit savings or break-even conclusions. The December 1 readiness implementation and latest local verification are recorded in [the remaining-work plan](agentprune_remaining_work_plan.md).

## Final-test adapter

The separate final lifecycle is `python -m experiments.agentprune_final --help`.
Its active freeze covers the exact shared 2,286 test questions, reusing all six
real v2 banks with no new training and only the pruned arm. See
[the final-test plan and commands](agentprune_final_test_plan.md). Historical
validation commands, plans and approvals remain separate.
