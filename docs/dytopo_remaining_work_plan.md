# DyTopo remaining work

Status: December 1, 2026. Unchecked steps are future work. See
[the integration guide](dytopo.md) and
[the original implementation plan](dytopo_implementation_plan.md).

## Target and current implementation

Run `dytopo_paper_grounded_gpt4omini_v1` on the original 282-question cohort.
Use the earlier experiment's `gpt-4o-mini-2024-07-18`, temperature 1, 2,048 output
tokens, 60-second timeout and five-second minimum request interval. Planning
inherits these generation settings from the frozen single-agent cohort, and
the OpenAI adapter enforces `src/openai_client.py::MODEL`.

Public/private channels, descriptor-based routing, manager-controlled stopping,
six final adapters, durable execution and scoring exist. The local encoder has
a pinned specification and optional numeric regression test. No routing-policy
training is needed. Live generation and official graph/trace parity remain
unverified.

## Work required for a usable API comparison

- [x] Inspect the local encoder installation against `configs/dytopo_encoder.json`.
  Provision the exact snapshot if absent, in the isolated dependency environment
  described in the guide. Record file hashes and resolved package versions;
  verify local-only loading, finite embeddings and the optional numeric fixture.
- [x] Verify the existing isolated HumanEval evaluator and its image/context
  before a stage containing code questions. Keep hidden tests out of inference.
- [x] Prepare and check a fresh method plan using `configs/dytopo.yaml`. Confirm
  all 282 original IDs and 12 smoke keys, encoder identity, model settings,
  prompt bounds and call/cost ceilings. Preserve historical source hashes.
- [x] Run focused tests and the complete fixture smoke/scoring/resume path;
  verify directed private-message visibility and manager-only public visibility.
- [x] Verify exact-model access, rates and sufficient API funds; review the
  plan's method-specific worst-case exposure. With funding authorization, create
  a fresh smoke receipt and run only the original smoke cohort with
  `OPENAI_API_KEY` supplied through the environment.
- [x] Inspect real JSON validity, descriptor lengths, embedding bounds, edge
  selection, manager stopping, final outputs, measured usage and timing. Record
  whether private edges were actually used; a smoke with no private edge is
  limited evidence and must not be described as exercising live private routing.
- [x] Score all smoke outputs offline, including isolated HumanEval evaluation.
  Verify a completed resume makes no additional provider calls. Resolve observed
  defects with targeted tests and fresh plans when sources change.
- [ ] After smoke review and separate remaining-stage authorization, execute the
  remaining cohort, reuse compatible smoke results and report per-benchmark
  paired outcomes, completion bounds, tokens, calls and costs.

## Separate reproduction work

- [ ] Authenticate an official executable source if available, then compare
  routing orientation, thresholds, prompt traces, memory and stopping against
  it. Current encoder regression is local implementation evidence, not author
  parity. Keep the controlled-adaptation label until that evidence exists.

## Verification and completion evidence

December 1 execution evidence is saved locally in
`results/dytopo_readiness_20261201/readiness.json`, with a fresh immutable plan
in `results/dytopo_readiness_20261201/plan/`. Plan ID:
`ed5f91aec5842a34898f071ec2e18b5b866eaef65c4e51c093d9f5ff7b88e3ac`.
Historical manifests and hashes were preserved. All 282 ordered keys and the
12 smoke keys match the original cohort. The proposed $10 study budget is
not funding authorization and does not guarantee completion of all questions.

The existing repository `.venv` has system-site packages disabled and the
required encoder package pins installed. All ten encoder files matched the
pinned specification; SHA-256 values and resolved package versions are recorded
in the evidence. Socket-blocked loading produced finite float32 embeddings of
shape 4 by 384. The required four-file test command passed **42 tests with zero
skips** in 11.93 seconds, including the numeric encoder regression, channel
visibility checks and the scripted 12-item/150-call smoke, scoring and resume
with zero additional provider calls. These are offline fixtures, not live scores.

The frozen `colima-humaneval` Linux/arm64 image and evaluator source binding
passed preflight. Both original HumanEval smoke tasks (76 and 130) passed with
their canonical solutions in isolated containers. This is evaluator sanity
evidence only; hidden tests were never sent to inference.

The inherited rates match the reviewed
[provider model page](https://developers.openai.com/api/docs/models/gpt-4o-mini):
$0.15 input, $0.075 cached input and $0.60 output per million tokens.
At the enforced 120,000-token context bound and 2,048 output-token cap, a
conservative per-call envelope is $0.01892160; 150 smoke calls give $2.83824,
and 3,480 full-cohort calls give $65.847168 before the tighter $10 study budget
stops dispatch. These envelopes are not expected costs. Actual expanded prompts
are reserved at uncached rates before each call, and over-limit prompts stop
without dispatch. Descriptor bounds are 1,024 characters and 256 encoder tokens.

The initial readiness check made no provider calls and created no live receipt.
It checked only the process environment and missed the existing project `.env`
key. After the user confirmed funding at the conservative $2.84 smoke ceiling,
that key was explicitly loaded into the child process environment without
displaying it. No key value was written into the plan or execution evidence.

The separately prepared live plan is
`results/dytopo_live_smoke_20261201/plan/`, ID
`4c9fda8070ee5cbaf24df30446ede9ba076f732894b1e34a47dd00162d21fae2`,
with an enforced **$2.84** budget and smoke-only receipt. Exact-model metadata
access passed, followed by successful generation using the frozen model.
The smoke completed all 12 original keys with 78 physical calls, 33,673 input
tokens, 13,016 output tokens, no cached tokens and **$0.01286055** known cost.
All usage is known, no unresolved reservation or token-bound violation remains,
and all final outputs are protocol-valid. Successful execution establishes funds
and effective rate access for this workload; no account balance or account-tier
limit was independently exposed or verified.

All 12 committed outputs were scored offline, including both HumanEval programs
in the frozen isolated evaluator. Correct outcomes among the two smoke items per
benchmark: GSM8K 2, AQUA-RAT 1, Multi-Arith 2, SVAMP 2, MMLU 1 and HumanEval 1.
These are smoke observations, not full-cohort accuracy estimates. Both HumanEval
items reached the three-round cap; the ten other items stopped by manager
decision. Live cross-round private delivery was observed. A completed resume
passed with provider and encoder construction forbidden and zero additional
provider calls.

`results/dytopo_live_smoke_20261201/audit.json` retains the report, paired smoke
outcomes against the historical baseline, and offline checks of JSON envelopes,
exact returned model, finite embeddings, recomputed edges, message routing,
cumulative memory and manager public-only fields. The longest observed worker
descriptor was 132 characters; all encoded descriptors passed the 256-token
bound. The largest expanded input reservation bound was 6,578 tokens. Summed
provider latency was 193.29 seconds, separate from pacing and local compute.
`execution.log` records scoring and the no-duplicate resume result.

The API smoke readiness gate passes. The remaining 270 items have not run and
still require separate post-smoke authorization and budget review. The $2.84
smoke approval does not authorize them. Official parity remains unverified.

Subsequent remaining-stage execution: the user explicitly authorized the
remaining 270 development questions under the existing $2.84 total ceiling.
`results/dytopo_live_smoke_20261201/remaining_approval.json` binds that approval
to the unchanged plan and scored smoke. The run reused all 12 smoke results,
then completed 101 additional questions before a chat interruption stopped the
writer. There are **113/282 committed and scored outcomes**, all protocol-valid;
169 questions remain unfinished. GSM8K completed 50/50 with 43 correct and
AQUA-RAT completed 50/50 with 40 correct. The other benchmarks are incomplete
and must not be presented as completed comparisons.

The interrupted run recorded 541 physical calls, 237,230 input tokens and
120,743 output tokens, with $0.10803030 known cumulative cost ($0.09516975
additional to the smoke). Its last event is a reservation of $0.00181185 for
a Multi-Arith manager stage, without a corresponding dispatch event. There
are zero unknown-usage physical calls and no token/model violations, but this
unfinished reservation intentionally blocks dispatch under the current ledger
protocol. No automatic retry or journal modification was attempted.

The stale writer PID was confirmed exited using a process check before its
lock was preserved as `remaining_interrupted_writer_lock.json`. Offline
scoring then completed for every committed output. Evidence:
`remaining_interruption.json`, `remaining_partial_score_report.json`,
`remaining_partial_comparison.json`, and `remaining_audit.json`, all under
`results/dytopo_live_smoke_20261201/`. The audit reconstructed 405 worker and
133 manager prompts and recomputed 133 committed round graphs, routed inboxes
and memory hashes without discrepancies. Further generation requires explicit
reconciliation of the interrupted reservation using a safe recovery mechanism;
budget and authorization are not the blocking conditions. The complete
remaining-stage no-duplicate resume check is pending because the run did not
finish. Final held-out test evaluation has not started.

## Reduced validation scope and completed supplemental coverage

The user subsequently chose minimum additional operational validation instead of
finishing all 169 remaining development questions. The frozen selection in
`configs/dytopo_validation.json` adds 27 previously unattempted items in cohort
order: three Multi-Arith and eight each of SVAMP, MMLU and HumanEval. No score
was used to choose questions. The interrupted item remains excluded; the old
journal and its entire $0.00181185 hold remain unchanged.

`experiments/dytopo_validation.py` prepares a fresh plan and scope, validates
prior journal/result hashes, restricts dispatch to the selected questions, and
enforces the combined prior-cost/hold plus supplemental budget against $2.84.
The supplemental cap is $0.50. The fresh source identity differs because shared
executable sources changed independently; the old evidence is read-only and is
not represented as generation under the fresh source identity. The scope binds
both source identities and the launcher's SHA-256. Three targeted selection,
budget/evidence-guard and complete synthetic execution/replay tests passed. The
four original focused test files plus these tests passed 45 tests with no skips;
the three launcher tests were rerun after the fresh-source boundary adjustment.

The selected 27 items completed and scored under
`results/dytopo_minimum_validation_20261201/`, plan
`13c557ddad333aa061fb659d7f37a17c1a060a8ad0ef63b396047c235950f6e7`.
The run used 212 calls, 90,132 input tokens and 33,838 output tokens, costing
$0.03382260. No usage is unknown and no supplemental reservation remains.
All envelopes were valid JSON. HumanEval/39's final Developer output repeated
the function definition instead of returning an indented body continuation;
it was correctly classified invalid and scored false without repair/replacement.

The offline audit reconstructed all 165 worker prompts and 47 manager prompts,
recomputed 47 graphs, routed inboxes and memory hashes, verified exact terminal
selection and found no discrepancy. It recorded 74 consumed private edges. The
longest worker descriptor was 179 characters; all encoder inputs passed the
256-token limit. The largest input reservation bound was 8,402 tokens and the
minimum observed dispatch interval was 5.00004 seconds. Completed replay with
provider/encoder construction forbidden made zero additional calls. The old
journal hash is unchanged, and none of the 27 questions had a prior attempt.

Combined descriptive development coverage across the two source identities is
140 scored questions: GSM8K 43/50 correct, AQUA-RAT 40/50, Multi-Arith 10/10,
SVAMP 9/10, MMLU 6/10 and HumanEval 6/10 (including the retained invalid output).
The original 282-question comparison remains incomplete. Cumulative known cost
is $0.14185290; known cost plus historical held exposure is $0.14366475.
These are development observations, not final-test accuracy claims.

The reduced operational-validation scope is complete. Further development
generation is not needed for this gate. Freeze the method and prepare/check a
separate held-out test adapter and plan before any test inference. Official
source/graph parity remains unverified. The interrupted historical run remains
blocked and was not resumed or rewritten to achieve this result.

Durable evidence: `audit.json`, `report.json`, `comparison.json`, `scope.json`,
`resume_check.json`, `execution.log` and `run/`, all under
`results/dytopo_minimum_validation_20261201/`.

## Final-test integration and plan readiness

The shared test-membership loader and DyTopo-specific final lifecycle are now
implemented. The final plan at `results/dytopo_final_test_v1/plan/` freezes all
2,286 test identities and generation/protocol settings. Its machine-readable
lock is `configs/dytopo_final_test_lock.json`; its plan ID is
`d687c168fa0146de7832e6d61bcfd7166b59e627f1ff23215d445e650551b439`.
The historical development loader/plans/results remain preserved.

The final lifecycle has separate funded authorization, durable per-stage
generation, explicit test-split HumanEval scoring, per-benchmark completion
bounds and invalid-outcome retention. A six-benchmark scripted fixture verified
malformed-response retention/continuation, scoring, keyless completed resume and
funding separation. All 2,286 initial worker prompts passed public-boundary and
input-bound checks. Unknown usage blocks continuation before provider creation.
The broad regression command passed 122 tests with ten container skips; all ten
container tests then passed under explicit isolated execution. The final-specific
eight-test suite passed after the public-toy scaffold correction and final source
snapshot bindings. The optional numeric encoder fixture ran without skipping.

The pinned encoder, frozen evaluator/image, public toy evaluator probe and exact
model metadata access passed preflight. The source snapshot passes the plan check
and contains no credentials. The development-based cost projection is about
$1.97; the proposed $10 cap is not spending authorization and need not cover the
extreme $523.60 context-limit envelope. The full-run nominal ceiling is 27,672
calls. See the final launch section of `docs/dytopo.md` for executable commands,
frozen pacing, authorization and interruption semantics.

Final-test implementation/planning is ready for funding review. No paid final-test
calls, real test answers or funded final-test receipt were created. Actual API
headroom confirmation and a separate plan-bound final-test authorization are the
remaining launch requirements. Official-paper reproduction remains unverified.

The paper and first author's publication entry were rechecked; neither supplied
an authenticated executable source link. Official graph/trace parity remains
pending and the controlled-adaptation label remains in force.

Run `.venv/bin/python -m pytest -q tests/test_dytopo_routing.py
tests/test_dytopo_protocol.py tests/test_dytopo_execution.py
tests/test_dytopo_parity.py` as one command. Account explicitly for optional
encoder skips. Use `python -m experiments.dytopo --help` for lifecycle commands.

API readiness requires the verified local encoder/evaluator, scored live smoke,
known provider accounting and no-duplicate resume. A completed benchmark
comparison requires the remaining cohort and reports; no real accuracy result
is established by the scripted 12-item smoke.
