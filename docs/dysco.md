# DySCo controlled adaptation

Implemented as `dysco_paper_guided_gpt4o_mini_v1`, based on [arXiv:2606.01828v1](https://arxiv.org/abs/2606.01828v1). This is a paper-guided reimplementation. The reviewed candidate repository contains a PDF only; ownership and an executable official implementation remain unverified. Neither offline fixture checks nor future small live checks reproduce the paper's reported results. See [the research and implementation plan](dysco_implementation_plan.md) and [provenance record](../research/dysco/provenance.json).

The method lives under `src/methods/dysco/`. It uses the shared `TaskView`, `MethodRequest`, frozen cohort loader and variable-call ledger without changing the historical runner, POC, evaluators, or other methods. No dependencies or random-sparse generator were added. There is no training or checkpoint requirement for this adaptation.

## Explicit algorithm choices

The current prompt protocol is
`appendix_a_paraphrase_and_reference_free_judge_v2`. It clarifies that revision
decisions compare against the explicit previous answer field, even when the
previous reasoning ends with another value: changing that answer is `revise`;
`keep` preserves its numeric value or option letter. Only the revision template
changed. The parser, vote/trust/stopping rules and no-repair policy did not.
This addresses an ambiguity observed in the v1 validation smoke. The approved
v2 ten-question smoke subsequently completed with zero invalid responses,
versus one in v1. These small stochastic runs do not establish a causal prompt
effect or guarantee future conformance. Do not treat fixture success or this
small smoke as evidence of an accuracy benefit.

V2 live review: 444 API calls, $0.0481767 token cost, ten completed outcomes and
six correct answers. Critiques stayed within 94 words, all 96 judge responses
parsed, and accounting reconciled. Credential-free resume and full committed
trace replay added no API calls. The durable index is
`results/dysco_live_smoke_v2_index.json`; details are recorded in the
[current experiment protocol](EXPERIMENT_PROTOCOL.md). The remaining 240
validation questions have not run and need separate authorization. The test
cohort integration also remains separate.

The original v1 smoke and its invalid result remain immutable. Historical v1
plans can still be inspected/reported/scored offline, but cannot resume generation
under the v2 implementation. New execution requires a fresh v2-bound plan and
separately reported results; do not mix old smoke with new remaining-cohort
generation. Both protocols use the same algorithm variant name; plan IDs,
source hashes and `choices.prompts` distinguish the configurations.

`configs/dysco.yaml` fixes six same-model agents, two incoming neighbors per receiver and at most three communication rounds after independent initialization. The shared config supplies exactly `gpt-4o-mini-2024-07-18`, temperature 1, 2,048 output tokens per request, 60-second timeout, at least five seconds between live dispatches, and the saved token rates. No model fallback or automatic retry occurs. Literal author prompt wording is **not** claimed: solve, critique and revise prompts paraphrase Appendix A with matching output fields; the verifier prompt is newly specified locally. Every rendered request is journaled with its hash.

Paper-specified components retained:

- Edge score `αT + βc + γD + δH − ηL`, receiver-specific top-k, and targeted critique calls for each selected edge.
- State confidence and trust, trust smoothing, and final voting with summed `T*c` weights.
- Independent round zero, synchronous communication rounds and strict entropy stopping after a completed round.
- The Table 5 edge weights and entropy threshold: `.30/.20/.25/.15/.10`, threshold `.30`.

Under-specified details resolved as controlled adaptations:

- `D` is canonical-answer inequality for numeric and option tasks. `H=0` for homogeneous agents.
- `L=min(1, utf8_bytes(answer + newline + reasoning)/(4*2048))`; this is a normalized length proxy, **not measured tokens or billed cost**.
- Trust smoothing `λ=.5` and verifier mixture `ρ=.5` are explicit local settings, not author defaults.
- Every revised state gets one independent judge call using the same model and generation settings. The judge sees the public task, candidate answer and reasoning only, and emits a score in `[0,1]`. No references, hidden tests, confidence, trust or peer majority enter its prompt. This is fallible model judgment, not an executable correctness oracle.
- All critiques read the frozen previous batch. All revisions complete before judging. Agreement is membership in a unique unweighted provisional plurality of revised answers; tied plurality assigns agreement zero to everyone. Trust updates are simultaneous from the old trust and revised-batch scores.
- Revision explanations become the next reasoning state. Adopted feedback IDs must name selected senders.
- Entropy uses natural logs and normalized positive vote masses. Stop strictly below `.30`, never at initialization. The paper's separate prose confidence-stability condition is disabled. Weighted ties and zero vote mass are unresolved, never successful early stops. Edge-score ties use ascending sender ID.
- Missing, duplicate, reordered or malformed fields, invalid confidence, invalid adopted IDs, refusals, filtering, truncation and critiques longer than 120 words commit an invalid item. There is no repair call, silent clipping, confidence imputation or replacement generation.

These choices are sealed into each plan. Changing them requires a fresh plan/results directory and a separately reported configuration. Trust resets to `1/6` for each question; validation accuracy never calibrates it.

## Cohort and accounting

The importer verifies the original frozen 282-question cohort and its source hashes. It preserves order, source revisions, validation splits, MMLU subject selection and original smoke IDs. Generation supports the 50 questions each from GSM8K, AQUA-RAT, Multi-Arith, SVAMP and MMLU. All 32 HumanEval rows are explicit `unsupported_method` outcomes with no generation or score. There is no pooled 282-question accuracy. Numeric and option scoring use the existing evaluators offline, bound to both final-result and evaluator-source hashes. A score failure never authorizes regeneration.

The maximum is `6 + 3*(12 critique + 6 revision + 6 verifier) = 78` calls per supported question; ten fixed smoke questions allow at most 780 physical attempts, including failed/ambiguous calls. Early unanimous consensus normally requires 30 calls per question. The full 250-question supported cohort permits at most 19,500 calls. Output ceilings alone are 1,597,440 tokens for smoke and 39,936,000 for the full cohort; repeated input, critique and judge prompts add cost. The original one-answer $1 ceiling is not reused.

Each live request gets a conservative UTF-8-byte bound plus framing and maximum-output reservation before dispatch, under a new explicit run-wide budget. Context overflow halts without truncation. Provider usage, cached tokens, failures, retries and unresolved reservations persist across restarts. Missing usage, mismatched model, token-bound violations and ambiguous dispatches halt further generation globally. Rates are frozen estimates, not invoices. Reports distinguish synthetic fixture usage from actual API calls, known costs from unresolved exposure, and per-benchmark coverage from conditional scored accuracy and correctness bounds.

Call records include dispatch timestamps and provider latency; reports include sequential session time and provider-latency sums. Session time includes pacing and method work. It does not imply parallel latency or comparability with the paper's latency numbers. The smoke deadline is two hours from its first session, including downtime on resume; reaching it leaves the current item incomplete. An expired deadline is not automatically reset.

## Offline use

Preparation, checking, simulation, inspection and scoring do not load credentials or construct a live provider. Choose fresh destinations. The budget below is an example **proposed study ceiling**, not authorization or an estimate of full-cohort completion cost.

```sh
.venv/bin/python -m experiments.dysco prepare --output results/dysco_v1/plan --budget-usd 5
.venv/bin/python -m experiments.dysco check --plan results/dysco_v1/plan
.venv/bin/python -m experiments.dysco simulate --plan results/dysco_v1/plan --output results/dysco_v1/fixture
.venv/bin/python -m experiments.dysco inspect results/dysco_v1/fixture
.venv/bin/python -m experiments.dysco score results/dysco_v1/fixture
```

`simulate` uses a constant-answer fixture independent of references, runs only the ten supported smoke IDs by default, and records **zero physical API calls**. Its tokens/costs are synthetic wiring evidence and its accuracy is meaningless as method performance. `--resume` replays committed stage outputs and verifies identical prompts/round checkpoints without repeating calls. Simulated and live directories cannot be mixed.

## Future live execution

Additional offline commands:

```sh
.venv/bin/python -m experiments.dysco budget --plan results/dysco_v1/plan
.venv/bin/python -m experiments.dysco verify-resume results/dysco_v1/fixture --plan results/dysco_v1/plan
.venv/bin/python -m experiments.dysco compare results/dysco_v1/fixture --baseline results/gpt4o_mini_poc_v1/run
```

`budget` calculates method-specific bounds from the sealed generation settings.
At the saved rates, maximum output alone costs $0.958464 for smoke and $23.9616
for the supported cohort; input costs are additional. The execution context
reservation gives conservative total bounds of $15.694848 and $392.3712,
respectively, without cache discounts. These assume every allowed attempt uses
its maximum input and output allowances; they are not expected spending. A
proposed $400 run-wide ceiling covers the latter bound and does not authorize
spending. Smoke and remaining still require separate explicit authorization.
Published input/cached-input/output rates were checked December 1, 2026 against
[the model page](https://developers.openai.com/api/docs/models/gpt-4o-mini):
$0.15/$0.075/$0.60 per million tokens. The exact snapshot is listed as deprecated;
public documentation does not establish account access or available funds.

`verify-resume` requires the selected stage to be scored, performs a completed
resume without a key or authorization receipt, and seals the unchanged call
journal hash under `resume_checks/`. Use `--stage remaining` for the full cohort.
Further dispatches invalidate that journal-specific proof until verification
runs again. Reports expose scored-stage, accounting and resume checks under
`acceptance`; fixtures always fail the real API acceptance gates. Review parsing,
critique word counts, judge scores, stopping and prompt bounds in its diagnostics,
alongside the per-benchmark tokens, cost and elapsed time. Token costs remain
estimates at frozen rates, not reconciliation against an account invoice.

`compare` checks the saved baseline's journal and scores, exact cohort plan,
question/reference hashes and generation settings. It reports per-benchmark
coverage, paired wins/losses, accuracy differences, physical calls, tokens and
costs. Missing pairs stay visible; HumanEval has zero pairs. Fixture comparisons
are explicitly marked invalid as performance evidence. These commands also
accept live output directories after separately authorized execution.

No live calls were made during initial implementation. The separately approved
December 1 smoke is now recorded in
[the remaining-work checklist](dysco_remaining_work_plan.md), with its durable
local index at `results/dysco_live_smoke_index.json`. It used 364 API calls and
$0.03707625 in token cost, retained one invalid outcome among ten questions, and
passed scored-smoke/accounting/no-generation-resume acceptance. The full cohort
has not run. A key is not a funding assertion. Confirm actual model access,
availability and current rates before preparing a final live plan; the saved
January 14, 2027 shutdown guard is retained. Changed executable files or
dependencies invalidate the new plan but never rewrite the historical cohort.
Use `OPENAI_API_KEY` in the process environment; this CLI does not read `.env`.

Only after confirming funding/access, explicitly create a one-hour plan-bound receipt:

```sh
.venv/bin/python -m experiments.dysco authorize --plan results/dysco_v1/plan --output results/dysco_v1/smoke_approval.json --funding-confirmed
.venv/bin/python -m experiments.dysco run --plan results/dysco_v1/plan --output results/dysco_v1/live --authorization-file results/dysco_v1/smoke_approval.json
.venv/bin/python -m experiments.dysco report results/dysco_v1/live
```

Review smoke parsing, routing, timing, verifier behavior, stopping, scoring and accounting before the remaining stage. Do not replace unfavorable questions or invalid answers. A remaining-stage receipt additionally requires `--stage remaining --smoke-reviewed`; execution uses `--stage remaining --resume`. Compatible smoke results stay in the same run and budget.

Recovery is conservative. Inspect first. A known failed request with measured usage requires its exact listed `--restart-slot` on resumed execution; all earlier cost remains charged. Unknown usage and a dispatch without a response cannot be retried automatically or through this flag: preserve the evidence and resolve its accounting externally before any new execution. Completed invalid answers cannot be restarted to improve their score. Committed responses without scores need `score`, not another call. A completed live resume needs no key/receipt when no new generation is required. Remove a stale `writer.lock` only after establishing that its writer has exited; the CLI never removes it automatically.

Artifacts are a frozen `plan/`, `execution.json`, chained `calls.jsonl`, sealed per-round checkpoints in `rounds/`, canonical `results/`, offline `scores/`, and session/stage timing records. Keep them private. No training, official-code parity or reported-result reproduction claim is made. Official-code cross-checks remain blocked until verified executable author code exists.

## Sixteen-worker offline candidate

The user requested higher-concurrency verification and then paused the API timing
batch because other chats are using the account. The candidate configurations
are `configs/dysco_final_fast.yaml` and `configs/dysco_throughput_profile.json`;
the saved verification index is `results/dysco_16_worker_offline_index.json`.
This is **offline correctness verification**, with no API calls, paid inference,
new funding receipt or live throughput measurement. The original four-worker
plan and source snapshot below remain historical, unchanged evidence.
The complete suite passed **99 checks** with **zero network attempts**. The saved
source snapshot also passed plan/preflight and credential-free fixture resume.

All 16 workers share one per-instance allocation of **500 RPM / 200,000 reserved
TPM**, with a **0.12-second minimum request-start gap**, following
`configs/openai_rate_limits.json`. The earlier higher-token draft was not run.
Concurrency does not multiply this allowance or establish unused account headroom.
The shared token allowance may govern speed while the other jobs are active.

The checks use scripted clients, blocked sockets/DNS and a removed process API key.
They verify distinct response identities, synchronous per-question stages, atomic
reservations, rate windows, provider-error draining and both partial and completed
resume. In-flight reservations remain held after 60 seconds until completion;
missing/empty journals fail before provider construction. Fresh plans preserve
the historical manifests and outputs rather than rewriting source hashes.

`budget` on a candidate plan retains the development-based **cost** projection,
but returns no measured runtime when the scheduling profiles differ. The old
12-hour estimate applies to the original four-worker profile; a faster runtime
has **not** been measured. Defer live timing until explicitly resumed with shared
capacity available. Final-test funding remains a separate approval.

## Frozen final-test lifecycle

The prepared final-test study is `results/dysco_final_test_v1/plan/`; its readiness
record is `results/dysco_final_test_v1/readiness.json`. Membership comes from the
shared `src/final_cohort.py` loader and `configs/final_test_cohort.yaml`, exactly
matching DyTopo's 2,286 ordered test identities and reference hashes. The method
freeze is `configs/dysco_final.yaml` plus `configs/dysco_final_test_lock.json`.
The supported workload is **2,206 questions**: GSM8K 1,319; AQUA-RAT 254;
Multi-Arith 180; SVAMP 300; and the exact MMLU 153. All **80 HumanEval v2 test
tasks remain unsupported**, with no model calls or code evaluation. This does
not implement an all-six-benchmark DySCo adaptation.

The final profile freezes the validated v3 prompts, parser-v2 compatibility,
six agents, k=2, at most three communication rounds and the same verifier/trust/
stopping/terminal-vote behavior. It uses four independent question workers,
300 RPM, 1M conservative reserved TPM and at least 0.2 seconds between starts.
Within each question, stage barriers are unchanged. The journal is fully
verified on load/resume and maintained incrementally between calls, avoiding a
full-history scan per request. Separate clients prevent concurrent response
metadata from crossing questions. There is no trained-checkpoint requirement.

For final testing, a malformed/refused/truncated response terminates that
question as invalid, commits all returned usage and scores false. Dispatch
continues to other questions when accounting is safe. It does not repair an
answer, substitute another question, fall back to an earlier answer, or tune
settings from scores. Unresolved votes are retained and scored false. Provider
errors, unknown usage, model mismatches, ambiguous journal entries, context and
budget violations halt new dispatch; in-flight requests are drained and retained.
Known committed mid-question calls replay without duplication. Failed or
ambiguous provider calls require investigation; there are no automatic retries.

The forecast from the retained 20-question development sample is **$10.06** and
**12.04 hours** for the supported final workload under four-worker scheduling.
This runtime extrapolation includes observed response latency and stage barriers,
not just request pacing. All three rounds at observed mean stage costs project
about **$19.30**. The proposed **$30 hard cap** provides planning headroom, but
neither estimate is a worst-case bound; a cap can halt an incomplete run.
Test difficulty, response length and shared account load can change these values.
See the saved `cost_estimate.json` for benchmark-specific calculations.

Preparation and local verification are offline:

```sh
.venv/bin/python -m experiments.dysco_final --help
.venv/bin/python -m experiments.dysco_final check --plan results/dysco_final_test_v1/plan
.venv/bin/python -m experiments.dysco_final preflight --plan results/dysco_final_test_v1/plan
.venv/bin/python -m experiments.dysco_final budget --plan results/dysco_final_test_v1/plan
```

`simulate` runs one fixed, synthetic representative per benchmark, explicitly
separate from real test evidence; it does not claim test accuracy. The saved
fixture completed 150 synthetic dispatches across five supported tasks, with
the HumanEval representative unsupported. Offline scoring and credential-free
completed resume preserved its journal hash. All 2,206 supported initial solve
prompts and all 80 unsupported paths passed public-field/context preflight.
The 87-check suite covers the existing method plus final funding separation,
known-usage invalid continuation, partial-question recovery, unknown-usage halts,
concurrent reservations, in-flight draining, rate limits and cached/full-ledger
state equivalence. Actual account access was checked using only a read-only
model-metadata GET, with zero inference calls. Available API funds/headroom
remain unverified; no final-test receipt has been created.

Use the saved source snapshot for launch so unrelated workspace edits cannot
change the prepared executable. The absolute Python path uses the existing
verified environment; keep those dependencies unchanged. Only **after explicit
final-test funding approval and confirmation of API headroom**, execute:

```sh
cd /Users/vaelone/Desktop/dynamic-multi-agent/results/dysco_final_test_v1/source_snapshot
/Users/vaelone/Desktop/dynamic-multi-agent/.venv/bin/python -m experiments.dysco_final check --plan ../plan
/Users/vaelone/Desktop/dynamic-multi-agent/.venv/bin/python -m experiments.dysco_final authorize --plan ../plan --output ../final_test_approval.json --funding-confirmed
/Users/vaelone/Desktop/dynamic-multi-agent/.venv/bin/python -m experiments.dysco_final run --plan ../plan --output ../run --authorization-file ../final_test_approval.json
```

Supply `OPENAI_API_KEY` through the process environment; the CLI does not read
`.env`. The receipt admits a session for this entire frozen workload; its one-hour
expiry applies to starting/resuming a session, not to each question inside an
already authorized multi-hour session. Development receipts cannot fund final
testing. For a safely interrupted run, inspect `report ../run`, then use a fresh
compatible final-test receipt and `run ... --resume`; never delete journals or
silently restart a failed provider slot. Remove a stale writer lock only after
independently establishing that the process exited. Source/settings changes
require a fresh plan and corresponding identity lock, preserving this plan.

Offline `score ../run` can recover missing scores without generation.
`verify-resume ../run` requires committed/scored outcomes and retains the unchanged
journal proof; completed resume needs no key or receipt. Reports retain missing,
invalid, unresolved and unsupported coverage, tokens/costs and measured session
time. Fixtures cannot pass the real final-test acceptance gate. The historical
single-agent validation outcomes are not a final-test baseline; final paired
comparisons require outputs on these same frozen test identities.

## Verification

For bounded operational validation with faster scheduling, use
`python -m experiments.dysco_validation --help`. The profile and review checkpoints
are frozen in `configs/dysco_validation_profile.json`, with a separate scope-bound
funding receipt. It runs independent questions concurrently while preserving all
within-question stage barriers. It does not consume the original smoke receipt,
change its five-second profile, regenerate old invalids, or run final test questions.
The current local evidence pointer is `results/dysco_validation_active.json`.
The accepted early-stop review and cost forecasts are indexed by
`results/dysco_validation_index.json`: 20 fresh supported development questions,
zero invalids, 768 calls, $0.0824772 and 6.13 minutes. Full replay and credential-free
resume added no calls; prior invalid/partial runs remain preserved. The active
prompt is v3, with case-insensitive Agreement/Decision enum values; exact field
labels, answer formats, word limits and semantic keep checks remain enforced.
The other 20 selected questions and the full final held-out evaluation were not run.
See [the current experiment protocol](EXPERIMENT_PROTOCOL.md) for scope, accounting
and the user-authorized stopping boundary. Completed resume constructs no provider;
incomplete provider/usage failures require investigation rather than automatic retry.
Run `tests/test_dysco_validation.py` alongside the focused suite for overlapping
requests, atomic reservations, draining in-flight calls, selection and exact replay.

```sh
.venv/bin/python -m pytest -q tests/test_dysco_policy.py tests/test_dysco_execution.py tests/test_dysco_cohort.py
```

Tests cover hand-computed scores/trust/votes/entropy, per-receiver routing, barriers, prompt boundaries, strict parsing, support and cohort hashes, fixed smoke simulation, unknown/mismatched usage, known and ambiguous failures, explicit mid-round recovery, call/context/budget/deadline limits, corrupted evidence, exclusive locks, offline scoring, and a mocked SDK transport preserving the shared model/decoding settings. See the implementation plan for the conditional official-code and future live-smoke acceptance gates.

December 1, 2026 verification: all 43 DySCo tests passed. The combined selection of DySCo and historical POC/reasoning/execution/snapshot/paired/provider/benchmark tests passed 306 checks in the concurrently edited workspace; its remaining POC plan-rebuild test detected a changed repository-wide source fingerprint. Question, reference and prompt files were unchanged. That test passed against an immutable temporary code/config snapshot, without disabling the identity guard. End-to-end CLI preparation, check, ten-item simulation, inspection, resume and offline rescoring preserved 300 synthetic dispatches, identical usage/cost totals and zero physical API calls. No training, funding assertion or live inference was performed. This is offline implementation verification, not a live smoke or reported-result reproduction.

## Opt-in HumanEval support (December 10, 2026)

The separately identified `dysco_humaneval_ast_v1` mode supports the exact
580-question sample, including all 80 HumanEval v2 test tasks. Legacy plans keep
their original numeric/option scope. Prepare at a fresh destination:

```sh
.venv/bin/python -m experiments.dysco_final prepare --sample --humaneval --config configs/dysco_final_fast.yaml --output <fresh-plan-path>
```

Preparation makes no provider call. The contract is frozen in
`configs/dysco_humaneval_v1.yaml`. See the
[HumanEval implementation plan](dysco_humaneval_support_plan.md) and local
[readiness index](../results/dysco_humaneval_readiness_index.json).

Offline verification passed 154 tests and the ten opt-in synthetic container
checks. The prepared candidate is `results/dysco_humaneval_sample_v6/plan`;
its 180-dispatch six-benchmark fixture used a simulated code evaluator and passed
completed resume. Real preflight executed only an independent toy program.

Four distinct validation tasks were tried across two frozen smoke attempts:
one selected program passed isolated tests, and three questions remained invalid
because of JSON format violations. All 51 model calls cost $0.004874250 at frozen
rates, with zero held usage. Invalids were preserved without repair or repetition.
This establishes a working isolated path and retained failure handling, not
reliable output conformance or an accuracy benefit. Final inference remains
unperformed and unauthorized.

## December 14 offline formatting correction

The current working-tree prompts request reasoning before the explicit answer
for numeric/option solve and revision, and reasoning before the code answer in
HumanEval JSON. Prompt/parser and code-envelope/extraction versions changed;
new execution needs a fresh plan. Historical source capsules and results retain
their original contracts. Earlier readiness and smoke sections above describe
those historical configurations, not verification of this new configuration.

The HumanEval parser now accepts one complete enclosing JSON fence, records
normalization, and can extract an unchanged body from one repeated function
with the exact public signature. It rejects ambiguous outputs, altered
signatures and extra top-level statements/imports. These changes are static
format handling: no repair request, code execution, hidden-test selection or
answer substitution occurs. See the current protocol section and
`tests/test_dysco_formatting_v4.py` for the contract and offline regressions.
