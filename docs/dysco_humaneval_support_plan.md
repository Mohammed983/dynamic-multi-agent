# Plan: HumanEval support for DySCo

Revised December 10, 2026 after reviewing the current working tree. Status:
**Implementation added as an opt-in mode.** The design below now has code and
offline/validation evidence; see the verification record at the end. Final-test
inference remains unauthorized. Historical plans and dataset locks are preserved.

## Goal and evidence

Add a separately identified HumanEval adaptation to a fresh DySCo plan for the
current **580-question** final test: 100 each from five numeric/option benchmarks
and all **80 HumanEval v2 test tasks**. Keep the existing numeric/option algorithm
and its prompt/parser behavior unchanged by this extension. There is no learned
controller or checkpoint requirement for this DySCo adaptation.

The [experiment protocol](EXPERIMENT_PROTOCOL.md) is the research reference.
The [original DySCo plan](dysco_implementation_plan.md#4-six-benchmark-cohort-and-scoring)
explicitly deferred code aggregation, candidate selection, and a leakage-free
verifier. These require declared adaptation choices, not an assertion of faithful
paper reproduction. Existing DySCo has no code-support path:

- `runner.py::SUPPORTED` excludes HumanEval and validates only numeric/option
  formats; `parsing.py::answer` rejects code.
- `policy.py` uses literal answer strings for divergence, agreement, and votes.
- `final.py::_score_locked` only scores numeric/option answers. Its outcome
  validator assumes every score binds `src/evaluation.py`.
- `final_plan.py`, reports, fixtures, CLI simulation, and historical-development
  code depend on the numeric/option support set.

The local `results/dysco_sample_580/plan` records 500 supported questions,
80 unsupported questions, and 39,000 maximum calls. Preserve it, the historical
282-question development artifacts, all parent-pool plans, and all existing
journals and hashes. Inspect and preserve unrelated working-tree changes.

## Critique of the first plan

The first draft had the right scope but left consequential decisions implicit:

1. **Extraction was described too strongly.** The shared extractor can realign
   indentation and accepts some appended top-level statements. It neither
   preserves every decoded byte nor proves the output is only a function body.
   The revised contract names these behaviors and retains each representation.
2. **AST equality was overstated.** An attribute-free AST also erases redundant
   parentheses and some literal spelling differences. It is a syntactic proxy,
   not semantic equivalence; source-sensitive programs can behave differently.
3. **The JSON and representative rules were incomplete.** Exact types, duplicate
   keys, decision consistency, and selection within a winning group must be
   specified. Choosing the lowest agent ID alone could select a zero-weight
   member; the proposal below selects the greatest contributing member first.
4. **Compatibility needs an explicit mode.** Expanding `SUPPORTED` or adding a
   serialized field to every legacy `State` would affect historical checks and
   traces. Trust updates currently reconstruct `State` positionally, so merely
   adding an identity field would also risk losing it after each round.
5. **Scoring was not yet idempotent.** The current scorer recomputes scores on
   each call. Container results contain timings, so rerunning an already scored
   program would conflict with immutable score artifacts. Simulations must also
   avoid executing synthetic candidates against real final hidden tests.
6. **Scheduling and evidence were conflated.** The saved sample uses four workers
   at 300 RPM / 1,000,000 reserved TPM, while the current protocol requires one
   shared 500 RPM / 200,000 reserved TPM allowance for a fresh instance. Old
   numeric/option forecasts cannot establish the new adaptation's total cost.

These findings come from repository inspection and independent synthetic parsing
probes. They are not results on generated HumanEval answers.

## Fixed boundaries

- Preserve `configs/final_test_sample_580.yaml` and the unchanged 2,286-question
  parent pool in `configs/final_test_cohort.yaml`. Use the ordered keys returned
  by `final_test_sample.select`, not a new draw or source-loader permutation.
- Use HumanEval's explicit **60 train / 24 validation / 80 test** membership in
  `configs/humaneval_sources_v2.yaml`. Its historical 82/32/50 lock and the
  historical 32-task validation results remain historical. Do not substitute
  the local `configs/humaneval.yaml` validation default for final-test scoring.
- Use synthetic tasks for implementation. Any later paid development must name
  eligible development IDs and check question-level exposure/roles. Test and
  poster scores cannot tune prompts, parameters, grouping, or output selection.
  All 20 HumanEval poster tasks are inside the final test, not development data.
- Keep six agents, two incoming neighbors, three maximum communication rounds,
  the current weights, trust smoothing and verifier mixture, per-question
  initial trust `1/6`, homogeneous relevance zero, and the existing length proxy.
  Keep synchronous stage barriers and strict natural-log entropy stopping
  `< 0.30` only after a complete communication round.
- Keep `gpt-4o-mini-2024-07-18`, temperature 1, 2,048 maximum output tokens,
  60-second request timeout, one user message, and `top_logprobs=0`. JSON below
  is a prompt/response convention; do not enable API JSON mode or structured
  outputs as an unrecorded generation change.
- No new synthesis, execution tools, repair calls, retries, model fallback, or
  hidden-test feedback during communication. Keep reference solutions and hidden
  tests outside `TaskView`, routing, agents, critiques, and model judges.
  This work does not change any baseline graph, including fixed `static_sparse`.

## Proposed code contract

Record these choices in a new, versioned machine-readable adaptation lock
(proposed `configs/dysco_humaneval_v1.yaml`). Its name and field names are
prospective. A fresh final-plan schema must bind its exact content and source
identity. Verification evidence below states which acceptance checks ran.

### Public task and response schemas

For HumanEval, `TaskView.question` is the original Python scaffold, not a prose
wrapper. Use it unchanged as the extraction scaffold. Require
`benchmark=humaneval` and `answer_format=code`; the existing cohort's
`option_labels=ABCDE` is a placeholder, not an option-answer requirement.
Do not add evaluator fields to the shared public task interface.

Request a function-body continuation with required indentation. Use these exact
JSON objects for the code path, with no Markdown around the outer object:

```json
{"answer": "    return x + 1\n", "reasoning": "Add one to the input.", "confidence": 0.8}
```

```json
{"decision": "keep", "answer": "    return x + 1\n", "reasoning": "The supplied feedback requires no change.", "adopted_feedback": [], "confidence": 0.8}
```

These are independent toy examples, not task-specific answers. The first object
is the solve schema; the second is the revision schema. Require exactly those
keys, without imposing JSON key order. Reject duplicate keys, extra/missing keys,
trailing content, malformed JSON, and invalid field types. `answer` must be a
nonempty UTF-8-encodable string; preserve its decoded whitespace. `reasoning`
must be a nonblank string and becomes the next reasoning state on revision.
Require valid UTF-8 encoding for every textual field, including reasoning, so
decoded surrogate escapes cannot become a later accounting/serialization error.
`confidence` must be an actual JSON number, not a Boolean or string, finite and
in `[0,1]`. `adopted_feedback` must be a list of distinct integer sender IDs
(excluding Booleans), all present in the selected incoming feedback; `[]` means
none. `decision` is a string case-folding to `keep` or `revise`.

Prompt for `keep` only when the extracted continuation is byte-identical to the
previous extracted continuation; otherwise request `revise`. The proposed hard
parser policy is answer-authoritative: a valid label never substitutes the old
answer for the emitted program. Record the claimed decision, byte change, AST-key
change, and decision mismatch separately. A mismatch alone is diagnostic.

This choice needs explicit protocol reconciliation before executable preparation:
the current working-tree `parsing.revise` accepts a changed answer labeled keep,
but existing prompt/protocol text still describes strict keep consistency.
Do not infer historical behavior from the modified parser or change historical
invalids. Preserve numeric/option behavior while documenting the actual chosen
policy and binding it in the new lock.

Keep critique and verifier response parsers on their existing field-based
contracts, with code-specific prompts. Critiques remain at most 120 words total;
feedback is advisory, never executed or substituted directly for an answer.
The verifier still emits bounded `Score` and nonblank `Rationale` fields.

### Extraction and representations

Pass only the decoded `answer` to the existing
`src/code_support.py::parse_continuation(scaffold, answer)`. Freeze the shared
helper's source hash and actual behavior, including its recognized single-fence
syntax, indentation realignment, extraction statuses, and static syntax checks.
Do not change this helper for other methods or add a hidden fallback parser.

Keep four distinct records: raw model response, decoded answer string, extracted
continuation, and structural key. Hash the decoded and extracted text separately.
The extracted continuation is the executable candidate stored in the code state,
shown to peers/judges, measured by the length proxy, and eventually scored.
Never trim it with the generic field parser's `.strip()` or normalize it again.

The shared helper is not byte-preserving preprocessing: realignment may change
multiline-string contents. It checks the combined scaffold/program and rejects
some repeated entry-point definitions, but does not exclude all new top-level
code or all outputs that violate the requested body-only style. Adopt its current
acceptance policy for extraction consistency, disclose that limitation, and test
it rather than invent a stricter DySCo-only filter without a separate contract.
Static parsing/compilation never executes candidate code.

Accept a candidate only if extraction is `extracted`, syntax is `valid`, and its
key is present. Require parsing the extracted continuation again to return the
same continuation and key: `ContainerEvaluator.evaluate` reparses its input, so
this fixed-point check binds the program that will actually execute. Failure
must be a named invalid-output reason, not silent further rewriting.

Malformed code envelopes, failed extraction/syntax checks, refusal, truncation,
filtering, invalid metadata, or overlength critique are terminal **question**
invalids under the existing fail-fast item policy. Retain all earlier paid calls
and the offending response; score false without another generation attempt.
Provider/accounting/context failures instead halt admission and drain in-flight
calls; they do not become incorrect model answers or silently disappear.

### Grouping, trust, and final candidate

Use the shared key: SHA-256 of the UTF-8 encoding of
`ast.dump(tree, annotate_fields=True, include_attributes=False)`, where `tree`
parses scaffold plus extracted code.
Bind the host Python version and key-construction version because AST structure
can vary across interpreter versions. Treat the key solely as a syntactic
agreement proxy. Different algorithms can both be correct yet have different
keys; equal keys do not prove equal behavior or correctness.

Use the same key consistently for code divergence, provisional unweighted
plurality, grouped weighted mass, and entropy. Preserve the existing equations:
`D_ij = 1[key_i != key_j]`; unique provisional plurality gives agreement 1 to
its members, while ties give every agent 0. Update all trust simultaneously
using the old trust and the completed revised batch's judge/agreement scores.
A group's final vote mass is the sum of `trust * confidence` over its members.

For the unique winning group, select the current member with greatest individual
`trust * confidence`, breaking equal contributions by ascending agent ID. Return
that member's exact extracted continuation, not a hash, AST reconstruction, older
round's program, or combined program. Record winning key, representative agent,
round/slot, and response/program hashes. Group ties or zero total mass remain
unresolved; no successful early stop occurs then, even if entropy is low.

Do not reuse the unweighted, lexicographically tie-breaking `code_vote` helper
as DySCo's final selector. Keep the existing length proxy on actual extracted
code plus reasoning bytes and keep program text in prompts. Report group counts,
rounds, and unresolved outcomes: sparse structural agreement can reduce early
stopping or leave final votes unresolved. Do not fix that using test scores.

The model judge sees only the public scaffold, one revised candidate, and its
reasoning. Peer votes, trust, confidence, canonical solutions, hidden tests, and
functional evaluation results are excluded. It may reason about public examples
but has no execution tool. It remains a fallible same-model assessment, not an
executable correctness oracle.

## Implementation sequence and compatibility

1. **Freeze the contract and distinguish modes.** Add the adaptation lock and a
   fresh final config/schema identifying the HumanEval contract separately from
   the legacy numeric/option variant. Synchronize the protocol and new lock before
   fresh execution-plan preparation, including the decision-policy discrepancy
   above. Do not edit dataset locks or claim completed support at this stage.
2. **Implement the code path.** Prefer a DySCo-local code adapter and an explicit
   optional grouping accessor in `policy.py` whose default is `state.answer`.
   Keep the legacy five-field `State` serialization unchanged. Thread code
   identity through selection, agreement/trust updates, and aggregation, and
   retain code metadata in the new mode's trace. `runner.execute` must require
   the checked code contract to enable HumanEval; absent it, retain the existing
   unsupported outcome. Keep numeric/option prompts, parsing, and slots intact.
3. **Integrate final lifecycle.** Change `final_plan.py`, `final.py`, and
   `final_execution.py` to derive support from the checked mode. Keep legacy
   `SUPPORTED` and historical `plan.py`, `study.py`, `validation.py`, and
   `reporting.py` behavior limited to numeric/option tasks. Add an explicit schema
   branch preserving the meaning of old plans, states, scores, and receipts.
   Historical offline
   inspect/report remains available with historical identities; current-code
   generation still requires a fresh source-bound plan.
4. **Bind exact scope and evaluator.** In this new mode, require `--sample` and
   the exact 580 ordered selected keys; reject parent-pool/poster expansion. The
   current CLI calls this `run --scope full`, meaning all selected sample keys;
   do not invent a working `--scope sample` or smoke stage in documentation.
   A new manifest must bind the adaptation/config, sample/poster membership
   dependencies, shared rate policy, public/evaluator preparation hashes, explicit
   evaluator split `test`, runtime versions, evaluator settings/image, and source.
   Include `code_evaluator.py`, `code_support.py`, `bounded_process.py`, image
   config, Dockerfile, worker, and `.dockerignore`; the current source glob alone
   does not bind every container dependency. Use fresh destinations and receipts.
5. **Separate simulation from real scoring.** Extend `ConsensusFixture` or add
   a code-aware fixture; the current fixture emits numeric/option fields. Select
   each benchmark once in `experiments/dysco_final.py::simulate`. Final-plan
   simulation scoring must use an explicitly simulated evaluator stub, without
   calling `evaluator_tasks` or executing final hidden tests. Preparation may
   still validate private data hashes. Its outputs/scores remain simulated and
   cannot be promoted into real outcomes. Real container integration uses only
   independent toy tasks. A real scorer must reject simulated evidence.
6. **Implement scoring and recovery as specified below.** Update `_outcomes`,
   `_score_locked`, report completeness, and `verify_resume` together. Replaying
   committed calls must preserve prompts, outputs, program identities, and costs.
   Keep final scoring after generation workers drain, as in the current runner;
   score code sequentially under the writer lock. No new concurrent evaluator
   scheduler is needed.
7. **Update reporting, preflight, and forecasts.** Compute support from manifest
   keys and mode; retain legacy unsupported counts/caveats for legacy results.
   Report exact new membership and contracts. Keep the historical development
   comparison path historical rather than expanding it into a test comparison.
   For the new budget command, return explicit unknown HumanEval expected cost
   and runtime until compatible development evidence exists. Do not relax the
   current forecast's configuration checks or label a five-benchmark subtotal
   as the full adaptation's forecast.
8. **Prepare fresh offline evidence after verification.** Snapshot the checked
   implementation and prepare a new sample plan without overwriting the saved
   numeric/option sample plan. Record exact checks, source/plan IDs, hashes, and
   remaining gates. Mark support as offline-verified only when its acceptance
   conditions pass; live readiness and final accuracy require separate evidence.

## Offline scoring, replay, and metrics

Reuse `src/code_evaluator.py::ContainerEvaluator` and
`humaneval_data.evaluator_tasks(prepared, 'test')` on the real offline-scoring
path. The nested parent-cohort manifest already records `humaneval_prepared`;
copy/bind its identity explicitly in the new final manifest. Verify exact test-80
membership and byte equality of each evaluator prompt to its public scaffold,
not task IDs alone. Private fields may be validated inside preparation/scoring
but never passed to the generation worker. Canonical solutions are not needed
in the container payload.

Before scoring, validate the ledger, outcome commitment, plan and extraction
identities, and candidate provenance. Deterministically reconstruct a code
outcome from its cached stage responses with provider construction forbidden;
verify the expected trace, stop decision, final representative, and call-slot
set. A self-consistent outcome hash alone does not prove that the claimed final
program was selected from the committed responses. Missing or mismatched
required evidence fails closed without requesting another model answer.

A score binds plan/key, outcome hash, selected continuation/program hashes,
response/representative provenance, evaluator-task/preparation identity,
extraction policy, evaluator source/image/settings, and the returned evaluation.
`ContainerEvaluator`'s composite source hash omits its own Python wrapper and the
shared extractor, so bind those files separately as well. `check(current=False)`
only permits historical inspection; it must not bypass scorer-source or task
checks before new program execution. A changed evaluator needs its matching
frozen runtime or a separately labeled diagnostic, not overwritten old scores.

- A completed code outcome evaluates only its selected program. Assertion,
  runtime, candidate timeout, resource-limit, and output-limit failures are false.
- Invalid/unresolved outcomes get false scores with explicit reasons and no
  container call. An outcome missing because dispatch stopped remains missing.
- An evaluator infrastructure failure (`passed is None`), preflight failure, or
  cleanup failure leaves scoring incomplete. Preserve the attempt/error and any
  returned evaluation details outside the immutable accepted-score namespace.
  Later scoring recovery can reattempt that same program without model calls.
- Validate and reuse an existing accepted score before constructing an evaluator.
  Do not rerun successful or failed candidate tests on ordinary score/resume:
  timing/environment fields can change and would conflict with immutable output.
  Reporting and a fully scored completed resume need neither a provider nor Docker.

Report HumanEval as **empirical final-program pass@1**: one selected final
program per question after a multi-call method, not single-call performance or
pass@k across the six agents. Before completion, show `passed / scored_supported`
as provisional, including invalid/unresolved false scores. Separately show all
80 eligible tasks, missing outcomes, committed-but-unscored outcomes, and
infrastructure errors. At completion the denominator is 80. Report benchmarks
separately, with calls/tokens/cost, raw and extracted hashes, and metric/contracts
visible. Comparisons require identical question IDs and declared compatible
extraction/evaluator policies; do not silently rescore older methods or drop
invalids to improve a comparison.

## Scheduling and call bounds

For a fresh configuration, use the existing sixteen-question-worker shared
profile from `configs/dysco_throughput_profile.json`: one **500 RPM / 200,000
reserved TPM** allowance with a **0.12-second** minimum start gap across workers.
Preserve old profiles only in their historical artifacts. Verify this profile
with the code path rather than treating older numeric/option timing as code timing.

The maximum remains `6 + 3 * (12 critiques + 6 revisions + 6 judges) = 78`
calls per question: **6,240** for 80 HumanEval tasks and **45,240** for all 580,
compared with the old 39,000. If every question finishes normally, at least one
communication round gives 30 calls per question, or 17,400 for all 580. Invalids
and infrastructure stops can use fewer calls; these are call-count bounds, not
budget or time guarantees.

Keep the current conservative per-request UTF-8-byte/framing input reservation
plus maximum output allowance. Check actual rendered prompts at every stage,
including JSON-escaped peer programs; the routing length proxy is not the input
token bound. Halt on overflow instead of clipping code, feedback, or reasoning.
Retain atomic call/cost/rate reservations, dispatch-time rolling windows,
in-flight exposure, drain-on-stop behavior, and unknown historical charges.

Keep the existing **proposed $30 ceiling** unless separately changed; it may stop
an incomplete run. Recompute context-envelope bounds and label them separately
from expected costs. Neither this document, fresh preparation, nor a nominal
call ceiling authorizes inference, increases spend, or verifies model access and
billing headroom. A later paid run needs applicable plan-bound authorization.

## Verification and acceptance

First add focused code-path tests. Then run existing DySCo and shared HumanEval
regressions in the implementation branch; these commands are future acceptance
checks, not a claim that the new behavior already exists or passed:

```sh
.venv/bin/python -m pytest -q tests/test_dysco_policy.py tests/test_dysco_execution.py tests/test_dysco_cohort.py tests/test_dysco_validation.py tests/test_dysco_concurrency.py tests/test_dysco_final.py tests/test_humaneval.py
```

Required added coverage:

- Exact JSON schemas/types, duplicate keys, escaped newlines, field-like strings
  inside Python, UTF-8 validity, raw/fenced bodies, syntax errors, metadata bounds,
  decision diagnostics, and invalid-output replay with no new generation.
- Actual shared-helper behavior: alignment and multiline strings, permitted
  top-level additions, rejected entry-point redefinition, extraction fixed points,
  and AST grouping of formatting/literal variants versus distinct algorithms.
- Hand-computed edge, agreement, trust, weighted-mass, entropy, tie/zero-mass, and
  representative cases, including a zero-weight member in the winning group.
  All-unique keys give every agent zero unweighted agreement; stopping still
  follows the existing weighted-entropy rule.
- Numeric/option trajectory and legacy schema parity: identical prompts, slots,
  edges, state serialization, trust, stopping, outcomes, unsupported HumanEval
  behavior, and accounting when the code contract is absent.
- Canary private fields excluded from solve/critique/revise/judge inputs and
  routing; no hidden-test resolver/evaluator construction on generation paths.
- Exact 580 ordered keys, all 80 test IDs, 580 supported/zero unsupported in the
  new mode, unchanged parent hashes, 45,240 maximum calls, and shared rate bounds.
  Tampered contracts, source/image/task hashes, stale receipts, wrong split,
  fixture promotion, and parent/poster scope expansion must be rejected before
  provider construction or program execution, as appropriate.
- Code-aware simulated lifecycle with evaluator stub; serial/parallel equality
  for per-question traces and predictions (not nondeterministic global journal
  interleaving). Partial replay after solve/critique/revise/judge and after the
  final response but before outcome commitment must not duplicate paid calls.
- Accepted-score reuse without provider or Docker; infrastructure-only scoring
  recovery for the same program; outcome/representative tamper rejection; clean
  accounting and in-flight drain under multi-worker failures.

Run the existing opt-in container suite only against its synthetic tasks:

```sh
RUN_HUMANEVAL_CONTAINERS=1 .venv/bin/python -m pytest -q tests/test_humaneval_containers.py
```

Add synthetic integration coverage for the new JSON-to-candidate-to-score path
and score-cache behavior. No container setup/build is implicit. Record failures
or unavailable runtime explicitly; skipped container checks do not establish
isolated-evaluator readiness. Preflight may verify real public membership and
hashes but executes only an independent toy task, never a final-task candidate
or reference solution.

Finally exercise prepare/check/preflight/simulate/score/report/verify-resume with
credentials absent and provider construction forbidden. Simulated final-plan
runs use the evaluator stub described above. Implementation is complete when the
code contract, compatibility/replay checks, isolated toy evaluation, and fresh
plan bindings are verified and reviewable. Paid development smoke, measured live
throughput, and final-test execution remain separate evidence stages.


## Implementation and validation record (December 10, 2026)

The opt-in final command is `python -m experiments.dysco_final prepare --sample
--humaneval --config configs/dysco_final_fast.yaml --output <fresh-plan-path>`.
The new contract is `configs/dysco_humaneval_v1.yaml`; public-only code behavior
is in `src/methods/dysco/code.py`, while `code_scoring.py` owns isolated scoring.
Legacy numeric/option support remains the default. Current preparation is
`results/dysco_humaneval_sample_v6/plan`; its fixture run uses an evaluator stub.
The final readiness index will bind the completed check results and hashes.

Real smoke evidence is separate and validation-only. The first frozen attempt
on HumanEval/124 and HumanEval/73 retained two invalid initial responses: each
used `code` instead of `answer`. Two API calls cost $0.000348600. The clarified
`explicit_json_keys_v2` prompt was then frozen for two fresh validation tasks,
HumanEval/86 and HumanEval/21; neither earlier item was regenerated. HumanEval/86
completed one communication round and passed isolated functional evaluation.
HumanEval/21 became terminally invalid when its first revision had an outer
Markdown JSON fence. All earlier responses remain committed. The second run
used 49 calls and $0.004525650; aggregate smoke cost is **$0.004874250**,
with zero held exposure, below the aggregate $0.50 ceiling. This is one passing
selected program and three invalid questions across four distinct validation
tasks, not a claim of robust JSON conformance or an accuracy benefit. No further
paid prompt iterations or final-test inference were performed.

The second run's saved 49 responses replayed exactly without a provider, new
program execution, or journal mutation. Both source snapshots, original invalids,
journals, scores, and replay evidence remain preserved under
`results/dysco_humaneval_validation_smoke_v2/` and
`results/dysco_humaneval_validation_smoke_v3/`. Later offline provenance changes
use fresh final plans and do not change or relabel these live artifacts.

Known limitation: the model can still violate the strict JSON-only envelope,
especially in revision. Those responses are retained as invalid by design.
The isolated path and failure handling have live evidence; clean multi-question
format conformance and broad code-task quality have not been established.

Final offline acceptance passed **154 regression tests**, **16 focused code
checks** (included in the 154), and **10 synthetic container checks**. The v6
six-benchmark fixture committed 180 simulated responses and completed resume
without changing its journal. Isolated preflight passed using an independent toy
program; no final-task program executed. The audited source snapshot, hashes,
plan, and checks are in `results/dysco_humaneval_sample_v6/readiness.json`, linked
by `results/dysco_humaneval_readiness_index.json`. The final plan has zero paid
model calls and no funding receipt. Strict JSON output conformance remains the
observed operational limitation described above.
