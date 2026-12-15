# Current experiment protocol and dataset decisions

## Published token-accounting packet (December 15, 2026)

The [paper token metrics packet](../results/paper_token_metrics_20261215/README.md)
publishes usage-only per-question records, input/output totals, per-question
averages and LaTeX alternatives for all twelve methods in paper Table 4.
It combines the separately labeled SC code run with its legacy answer run,
preserves unknown-attempt exposure, and separates final-test token/cost metrics
from validation timing. The packet can be verified and its tables rebuilt from
a fresh clone with standard Python only. Collection-machine export reads saved
journals and a read-only recovery database; it performs no inference or scoring.
No scientific settings, cohort membership, original results or hashes change.

## Reporting-scope clarification recovered December 15, 2026

The independent [research-intent handoff](../RESEARCH_INTENT_HANDOFF.md) and
[coverage log](CHAT_REVIEW_COVERAGE.md) recover later user decisions missing from
the older technical handoff. Their machine-readable provenance is
`docs/chat_review/reporting_decisions.json`; these are reporting decisions and
status records, not new executable experiment settings or spending authorization.

- After offline diagnosis, the user explicitly dropped DySCo from the paper's
  evaluation/results comparison while retaining it as related work. This was
  decided after seeing results; preserve all original DySCo artifacts and disclose
  the exclusion rather than describing a complete original six-method comparison.
- The requested twelve-method single-worker timing scope is complete in
  `results/single_worker_timing_recovery_20261214_v2/skip_dysco_handoff/requested_scope_report.json`.
  DySCo and MLP are excluded. Historical four-worker timing retains its own label.
- The separate opt-in HumanEval SC run at
  `results/sc_he_test80_20261214_114930/run/` has 80 score records, 69 passing,
  and 400 response events. Legacy unsupported baseline records remain unchanged.
  Any combined SC presentation must identify the separate AST contract/run.
- In this recovery the owner clarified that 100 questions per non-code benchmark
  balanced useful evaluation coverage with cost; no formal power calculation was
  supplied. The final shared-versus-specialized MLP choice was left to the teammate.

All dataset locks, original plans, source capsules, journals, scores and hashes
remain unchanged. Dated sections below retain their original status boundaries.

Updated December 14, 2026. This is the starting reference for contributors and
coding agents explaining this project or preparing experiments. Read this
alongside the [README](../README.md); the root [AGENTS.md](../AGENTS.md) and
Cursor's always-applied evaluation rule point here. Historical implementation
plans remain records of earlier work, not authority for superseded split sizes.

## Where a clone should read the splits

Question text lives under `data/` and is gitignored. Membership is the committed
locks. The short map is the README section **Benchmark splits**.

- Current final test, **580** questions: [`configs/final_test_sample_580.yaml`](../configs/final_test_sample_580.yaml), checked by `src/final_test_sample.py`. One hundred questions each from GSM8K, AQUA-RAT, Multi-Arith, SVAMP, and the frozen MMLU test-153, plus all 80 HumanEval v2 test tasks. Poster keys are excluded from the five 100-question draws. The draw is NumPy `default_rng(20261208)`, one generator per benchmark, first 100 of the permutation.
- Parent test pool, **2,286** questions: [`configs/final_test_cohort.yaml`](../configs/final_test_cohort.yaml). GSM8K 1,319, AQUA-RAT 254, Multi-Arith 180, and SVAMP 300 are the entire pinned published test files. MMLU is the 153 IDs in [`configs/mmlu_test_153.yaml`](../configs/mmlu_test_153.yaml). HumanEval test is the 80 IDs in [`configs/humaneval_sources_v2.yaml`](../configs/humaneval_sources_v2.yaml). This file is the pool the current test was drawn from. It is not the current test, and its hashes stay as they are.
- Active HumanEval train/validation/test is **60 / 24 / 80** in that same v2 file. [`configs/humaneval_sources.yaml`](../configs/humaneval_sources.yaml) is the historical 82 / 32 / 50 record.
- [`configs/humaneval.yaml`](../configs/humaneval.yaml) and [`configs/mmlu.yaml`](../configs/mmlu.yaml) set `split: validation` as the default partition for a local baseline command. Those files do not list the final-test cohort.
- [`configs/todycomm/training_membership_v2.yaml`](../configs/todycomm/training_membership_v2.yaml) freezes TodyComm’s **32 fitting / 8 internal-development** questions per benchmark. That sample is inside source training data and is not the benchmark test split.
- The historical 282-question cohort remains development evidence.

These pointers restate the locks below. They do not change membership, hashes,
or which questions any completed run used.

## Single-worker latency measurement (December 14, 2026)

The user requested a new standalone latency study with **one question worker**,
including all seven baselines and six research methods, excluding MLP. The new
lock is `configs/single_worker_timing_20261214_v1.json`; operating instructions
are in `docs/single_worker_timing.md`. Use the same frozen validation identities
as the historical timing study: 20 measured and four warm-up questions per
benchmark (120 measured / 24 warm-up per method). This is a scheduling/measurement
change, not a dataset or controller-training change. Historical four-worker
plans, evidence and hashes remain unchanged and must retain their original labels.

One method runs at a time in a fresh process, directly executing one question at
a time without a question thread pool. Native method algorithms and fixed graph
edges remain unchanged. Self-Consistency HumanEval explicitly uses the existing
opt-in AST contract rather than relabeling unsupported historical baseline records.
The primary metric is observed per-question generation duration, with API and
admission times disclosed separately. Startup, client construction and final
functional scoring are excluded; this timing-only run does not produce new
functional accuracy evidence. Warm-ups remain separate and invalids stay included.

Durable per-response journals/controllers and per-question traces retain partial
work. Detached execution with caffeinate protects against terminal closure and
idle sleep, but not lid sleep or power loss. Detected sleep/discontinuity censors
the method trial and stops further dispatch. No retries, replacement calls or
cached/resumed traces may become primary measurements. Preparation is offline;
paid launch requires the user's explicit funding flag and per-method budget.
The 580-question final-test membership and all historical data roles are unchanged.

## Single-worker timing after lid closure (December 14, 2026)

The first single-worker run completed six whole 144-question method trials:
Vanilla, CoT, Self-Consistency, fully connected, empty and ring. A sleep/clock
discontinuity stopped Static sparse at 22:23 UTC (17:23 ET). Its 382 responses
and charges remain retained, with zero unresolved dispatches or unknown holds.
One of its 48 traces is incomplete; that interrupted method trial remains
censored and cannot be completed by replay into a fresh primary timing result.
All six research method trials remain unstarted in this study.

The user's resume request is prepared under
`configs/single_worker_timing_recovery_20261214_v1.json`. Reuse the six complete
uninterrupted trials; run a new whole 144-question Static sparse trial followed
by the six previously unstarted research methods, all with one question worker
and one active method. The separate recovery output binds the original event
heads, immutable evidence, complete-trial sessions and historical charges.
Neither the old halt nor its source hashes are changed. No unknown-request
replacement is allowed. This is an explicitly disclosed new whole-method timing
allowance, not an automatic retry or relabeled cached continuation. Launch needs
funding, a per-method cap and `--restart-interrupted-trial`. Preparation makes no
provider calls. Combined reports disclose both collection epochs and preserve
the historical interrupted charges. See `docs/single_worker_timing.md`.

## Second single-worker timing recovery (December 14, 2026)

The first recovery completed a fresh Static sparse trial, bringing the complete
single-worker method count to seven. DyTopo then stopped on a detected sleep/
clock discontinuity, retaining 174 responses with zero unknown holds. Its partial
trial remains censored. ST-EVO, AgentPrune, G-Designer, DySCo and TodyComm remain
unstarted. The user requested a new launch command.

`configs/single_worker_timing_recovery_20261214_v2.json` binds the next recovery:
reuse the seven complete method trials from their actual evidence roots; collect
a fresh whole DyTopo trial and the five unstarted method trials, each with one
question worker. All original scientific source bytes are retained; only new
recovery orchestration is added in a separate capsule. Both historical interrupted
trials, event heads and cumulative charges remain pinned. No unknown-request
replacement is authorized. The funding and fresh-interrupted-trial launch flags
are still required. Offline preparation does not launch inference. Combined
reports disclose the collection epochs and carry both censored trials' costs.

## User omission of DySCo from single-worker timing (December 14, 2026)

The user requested skipping DySCo while the second recovery was running. The
requested timing scope is now twelve methods, excluding MLP and DySCo. Existing
DySCo final-test accuracy/cost and historical four-worker timing remain unchanged;
no missing single-worker DySCo latency may be presented as measured.

The active frozen launcher has no live skip switch. A separately source-bound
method-boundary handoff under
`results/single_worker_timing_recovery_20261214_v2/skip_dysco_handoff/plan.json`
waits for a complete G-Designer trial, asks the existing supervisor to drain
before DySCo starts, and launches the previously authorized, unstarted TodyComm
worker with its same original immutable source, output, receipt, call cap and
budget. No extra call or spending allowance is added, and no active question is
interrupted to implement the omission. Any earlier failure or unexpected DySCo/
TodyComm start stops the handoff for inspection. The old all-thirteen report
stays incomplete; a separate requested-scope report explicitly names DySCo as
excluded and assesses the twelve requested methods. Scientific settings, cohorts,
old source hashes and all paid evidence remain unchanged.

## Standalone timing and parallel accuracy (December 12, 2026)

Standalone runtime estimation now has a separate validation-only lifecycle under
`src/runtime_timing/`, prepared and checked through
`experiments.runtime_timing_offline`. Its public membership lock is
`configs/standalone_timing_validation_20261212_v1.json`: four warm-up and twenty
measured questions per benchmark, 144 per method, chosen by seed 20261212 within
public input-length strata of the historical development cohort. HumanEval uses
only its 24 active v2 validation tasks. All actual fitting/internal-development
provenance is audited by key and normalized question group. This adds no new
training role or final-test membership and authorizes no paid calls.

Timing runs one method at a time in separate processes with four question workers,
the fixed model/decoding contracts and one 500-RPM / 200,000-reserved-TPM allocation.
API, admission, durable storage, local work, tools and scoring are recorded
separately. Full-580 runtime estimates use benchmark-stratified trajectory
bootstrap and quota replay; actual parallel-batch elapsed remains a different
reported quantity. Interrupted/cached timing cannot masquerade as a fresh trial.

The shared broker has an additive schema-2 implementation with indexed narrow
scheduling rows, immutable bulky evidence, read-only inspection, response inboxes
and actual-dispatch barriers. Schema-1 paid controllers remain read-only. A fresh
continuation requires verified parent evidence, sustained six-process/four-worker
offline repair evidence, unchanged scientific sources/checkpoints and new
source-bound plans and launch receipts. No source hash or paid database is
rewritten to make a continuation pass.

The December 12 inventory retains ST-EVO and AgentPrune at 580 scored each;
DyTopo, G-Designer, DySCo and TodyComm have 412, 457, 550 and 140 outcomes remaining.
Only those four methods may generate in a repaired accuracy continuation. All
paid responses, invalids, scores, call ceilings, costs and historical holds carry
forward. Current preparation/testing is offline; live timing and final continuation
need their separate future funding authorizations. See
[the implementation plan](standalone_timing_parallel_accuracy_implementation_plan_20261212.md)
and [the operating guide](runtime_timing.md) for command contracts and evidence.

The user authorized the frozen validation timing study on December 12 with no
additional budget restriction. The separate v2 funding decision binds its exact
source plan, 864 validation episodes and 26,544-call maximum, with zero replacement
allowance. Integer ledger budgets use the full frozen context envelopes rather
than an invented expected bill. The first v1 launch stopped before receipt or
inference when a native data path resolved inside the capsule; that evidence is
preserved. A fresh v2 capsule corrects only the data-path binding and is checked
through its actual offline entrypoint before launch. Scientific method behavior,
checkpoints, data roles and the final test are unchanged.
The authorized v2 timing run has started; its funding decision and source-bound
launch receipt are linked in `research/standalone_timing_live_launch_20261212.json`.
The source-bound terminal coordinator in `experiments/timing_then_accuracy.py`
can attach to that study, save the standalone estimates, then launch the prepared
remaining accuracy continuation when invoked with funding confirmation. Its own
plan is `results/timing_then_accuracy_20261212_v1/pipeline.json`; existing runtime
capsules remain unchanged. See `docs/timing_then_accuracy.md` for the one-command
handoff, logs and stop rules. Preparation and offline tests do not start it.

## Reviewed method timing recovery (December 13, 2026)

The December 12 timing campaign stopped on one G-Designer HTTP 520 response.
DyTopo, ST-EVO and AgentPrune each completed and scored all 144 validation
questions in a single fresh process. G-Designer had three saved responses, one
unresolved dispatch and four censored warm-up traces, with zero committed
questions. The original controller, responses, traces, outcomes, scores, source
capsule, receipt and event hashes remain unchanged.

`configs/standalone_timing_recovery_20261213_v1.json` binds the reviewed recovery.
Primary timing eligibility is one complete uninterrupted fresh 144-question
trial **per method**, with explicit source-bound provenance across reviewed
epochs. Whole completed method trials may be reused; cached or censored question
trajectories cannot be relabeled as fresh. The three completed methods are
retained. G-Designer receives a new whole-method timing trial; DySCo and TodyComm
start their previously unrun trials. Membership, prompts, model, decoding,
native controllers, checkpoints, tools, scoring and rate settings are fixed.
Correctness scores do not determine what is reused or restarted.

The aborted G-Designer trial remains diagnostic evidence and is disclosed in the
report. Its unknown maximum charge of 1,731,600 nano-USD stays held; its three
known response charges and four physical attempts remain in cumulative costs
and call counts. The fresh trial has its original 2,160-call allowance, so its
new reviewed cumulative ceiling is 2,164, including those four retained attempts.
This is an explicit new measurement allowance, not a reset or an automatic
request retry. The old ceiling and receipts are untouched. No invalid committed
item is regenerated, and API retries remain zero.

The recovery source plan and terminal coordinator are prepared separately.
Launching requires the terminal funding flag. Estimates disclose different
collection epochs and the censored provider-failure trial; conditional bootstrap
intervals do not quantify provider-failure probability or cross-session drift.
Final-test generation remains separate, with the previously preserved outcomes,
charges, holds and physical-call ceilings. See
`docs/g_designer_timing_recovery_20261213.md` and `docs/timing_then_accuracy.md`.

## Observed average question runtime (December 13, 2026)

The user clarified that the runtime target is the **observed average time per
question**, independent of a projected 580-question workload. The current metric
decision is `configs/observed_question_timing_20261213_v1.json`. Use each complete
trace's recorded monotonic elapsed duration (`seconds`), reporting arithmetic means by method and
benchmark over the **120 measured questions** (20 per benchmark). Report the
24 warm-ups separately; an all-144 mean is a secondary descriptive statistic.
Retained invalid outcomes remain included. These are observed generation
latencies with four concurrent question workers, including quota/admission waits
and in-question tools/local work. Process startup and final functional scoring
remain separate. Batch elapsed divided by question count measures throughput,
not mean question latency.

Bootstrap and full-580 quota-replay forecasts are no longer required for this
runtime metric. The existing forecast coordinator was interrupted after timing
completed, before remaining final-test generation began. Preserve its historical
plans, frozen sources, completed timing evidence, receipts, logs and hashes.
The 580-question accuracy membership lock is unchanged; this clarification does
not launch or authorize paid inference.

The current terminal launcher for the independently prepared accuracy continuation
is `experiments/run_remaining_sample_580.sh --funding-confirmed`. It delegates to
the unchanged frozen capsule in `results/parallel_sample_580_repaired_20261213_v1`,
resumes the four unfinished methods with four workers each and audits all six at
580 saved/scored outcomes. Caffeinate covers generation, scoring and the audit;
no timing forecast runs. Its `--check` mode is offline. Historical coordinators,
method settings, membership, budgets, call ceilings and evidence are preserved.

## Reviewed DySCo accuracy recovery (December 14, 2026)

The December 13 accuracy continuation stopped at 05:14 ET on December 14 with
one unanswered DySCo HumanEval verifier request. The frozen client maps its
exception to connection/timeout; no HTTP status or precise transport cause was
retained. Five methods finished 580 committed/scored questions each. DySCo
finished all 500 numeric/option questions and 43 HumanEval questions; 37 remain.

`configs/dysco_accuracy_recovery_20261214_v1.json` binds one exact request/hash/
lease for a separately prepared recovery. The parent controller and halt remain
unchanged. The fresh capsule imports all responses and unchanged outcome/score
bytes, retains the unknown 1,544,100-nano-USD charge and physical attempt, keeps
the existing $30 and 45,240-call ceilings, and activates only DySCo with four
workers. Scientific behavior, checkpoints, prompts and the locked 580 membership
are unchanged. Preparation is offline and does not authorize inference. Launch
requires both funding and explicit exact-failed-request-replacement flags; any
new failure stops without automatic retry. The original sustained controller
proof is retained with unchanged tested controller bytes and sufficient tested
evidence size. See [the recovery guide](dysco_accuracy_recovery_20261214.md) for
the new command and verification scope.

## Current framework readiness

The notes in this section describe adapters prepared for the 2,286-question
parent pool. The current evaluation membership is the 580-question sample in
the next section. Those earlier plans are preserved and were not retargeted.

**All six research frameworks are ready for final evaluation: AgentPrune,
DyTopo, DySCo, G-Designer, ST-EVO, and TodyComm.** Here “ready” means the final
adapter and local verification exist for the supported task scope; separate
funding/access/headroom gates still apply. DySCo supports 2,206 numeric/option
tasks and explicitly excludes all 80 HumanEval tasks. ST-EVO has already scored
its fixed 12-question final smoke (11 correct, zero invalid); those outputs are
preserved and 2,274 questions remain unstarted. TodyComm completed its own
12-question final smoke on December 4, 2026 (12 correct, including 2/2 HumanEval).
That smoke counts toward the frozen cohort, and its other 2,274 questions remain
unstarted.
The other four prepared frameworks have offline final readiness evidence, not
completed paid final inference. Full-scale throughput and published-paper accuracy
are not implied. This status does not cover every planned baseline.

The publishable [readiness summary](../research/final_run_readiness_20261202/summary.json)
binds the current plan IDs to original local evidence hashes and records the
remaining launch gates. Checkpoints, raw API journals and funding receipts stay
local. The detailed sections below retain the per-framework evidence and history.

## Final evaluation questions

The current final test is **580 questions**, locked on December 8, 2026 in
[`configs/final_test_sample_580.yaml`](../configs/final_test_sample_580.yaml):

- GSM8K, AQUA-RAT, Multi-Arith, SVAMP, and MMLU: **100** questions each.
- The eligible list for each of those five is that benchmark's order inside the
  2,286-question parent pool, with the Monday poster keys removed. A fresh
  NumPy `default_rng(20261208)` permutation is taken per benchmark, and the
  first 100 indices are the test. NumPy 2.4.6 produced the recorded IDs.
- MMLU's 100 are a subset of the frozen 153 test IDs. They are not a new draw
  from the 14,042-question published test split.
- HumanEval: all **80** task IDs in `split_membership.test` of
  [`configs/humaneval_sources_v2.yaml`](../configs/humaneval_sources_v2.yaml),
  in that file's order. Its train/validation split stays 60 / 24.
- Poster keys from the five sampled benchmarks are absent. The 20 HumanEval
  poster tasks are present because they belong to the 80-question test split.

All comparison methods must use these same question identities within each
benchmark. Unsupported tasks stay explicitly unsupported. Report each benchmark
separately rather than pooling unlike task types into one score. Existing
prepared plans that name the 2,286-question cohort remain historical records.
A run on these 580 questions needs a fresh plan. This lock does not authorize
spend.

The parent pools, retained unchanged in
[`configs/final_test_cohort.yaml`](../configs/final_test_cohort.yaml), are:

- GSM8K: **1,319** questions from the pinned published test split.
- AQUA-RAT: **254** questions from the pinned published test split.
- Multi-Arith: **180** questions from the pinned ChilleD test release.
- SVAMP: **300** questions from the pinned ChilleD test release.
- MMLU: **153 specific test questions**, selected as described below.
- HumanEval: **80 held-out tasks** from the custom v2 split described below.

Those six pools are **2,286 questions**. They are the source of the current
580-question test, and they are the target of historical final-test plans.
They are not the current test. Do not rewrite their hashes, and do not describe
a 2,286-question run as this 580-question test.

These are evaluation targets and frozen data decisions. They do not establish
that final inference plans for every method exist or that final experiments have
run. Existing research-method adapters were built around the historical
validation cohort; final-test plans/adapters need explicit compatible preparation.
Selecting evaluation questions does not choose the MLP architecture, its training
question budget, or authorize any paid generation.

DyTopo now has a separate prepared final-test lifecycle. The shared offline
membership loader is `src/final_cohort.py`, configured by
`configs/final_test_cohort.yaml`; other methods can reuse it without changing
their historical cohort contracts. DyTopo's method settings, stopping, terminal
selection, accounting and funding boundary are frozen separately in
`configs/dytopo_final.yaml` and `configs/dytopo_final_test_lock.json`.
The checked plan is `results/dytopo_final_test_v1/plan/`, with a verified source
snapshot and preflight evidence alongside it. This is offline launch readiness,
not execution or approval of the final test workload.

For final testing, malformed protocol responses terminate that question and
remain failed outcomes; the frozen scheduler continues to the next question
when usage/accounting are known. Invalid final answers are retained and scored
false. No repair calls, replacement questions, earlier-answer fallback, settings
changes or score-driven continuation are allowed. Infrastructure, unknown usage,
unresolved dispatch/reservation, model mismatch, context/budget violations and
corrupt evidence stop dispatch. HumanEval scoring explicitly uses the active v2
**test** evaluator tasks after final outputs commit. The development lifecycle
remains separate. The final plan proposes a $10 cap and requires its own funded
`final_test` receipt; development approvals cannot authorize it.

DySCo now has an independent final-test lifecycle using the **same ordered 2,286
test identities** through that shared loader. Its method freeze is
`configs/dysco_final.yaml` / `configs/dysco_final_test_lock.json`; the checked
plan and source snapshot are under `results/dysco_final_test_v1/`. DySCo supports
**2,206** numeric/option tasks and explicitly marks all **80 HumanEval test tasks
unsupported**, with no code generation or hidden-test evaluation. This does not
establish an all-six-benchmark adaptation. The [DySCo guide](dysco.md) contains the
funding boundary, launch commands and recovery policy.

Its final execution freezes the live-validated v3 prompt/parser-v2 method and
four-worker profile (300 RPM / 1M reserved TPM / 0.2-second minimum starts), with
unchanged within-question barriers and terminal votes. Final protocol invalids
are retained, scored false and followed by the next question when accounting is
safe; infrastructure/usage ambiguity stops dispatch without retries or fallback.
An incremental in-process accounting cache avoids repeatedly scanning the long
journal, while load/resume fully verifies its chain and state. The original
development workflow and historical artifacts are preserved separately.

The DySCo readiness record is `results/dysco_final_test_v1/readiness.json`.
**87 checks passed**, including exact membership, reference isolation, receipt
separation, invalid continuation, concurrency, cost reservations, replay/resume
and cached/full-journal consistency. The source snapshot passed plan/preflight
and no-new-generation fixture resume. A read-only metadata GET verified visibility
of the exact model; no paid final-test inference or funding receipt was created.
The development-based token-cost forecast is **$10.06**, or about **$19.30** if
every question uses all three rounds at observed mean stage costs. The proposed
hard cap is **$30**; projected elapsed time is **12.04 hours** at observed four-worker
throughput, including network latency. These are uncertain forecasts rather than
worst-case bounds or spending authorization. Separate final-test funding approval
and confirmation of current API headroom remain before launch. No trained DySCo
checkpoint or official-paper parity is claimed.

### DySCo sixteen-worker offline verification

The user asked for verification at higher concurrency, then explicitly deferred
API timing while other chats use the same account. The candidate profile is
`configs/dysco_final_fast.yaml` / `configs/dysco_throughput_profile.json`.
It uses **16 independent question workers** sharing one **500 RPM / 200,000
reserved TPM / 0.12-second minimum-start-gap** allocation from
`configs/openai_rate_limits.json`. These allowances apply to the whole study,
not to each worker. The earlier draft that proposed 1.5M TPM was never used for
live inference and was replaced before any candidate plan or paid run.

The offline verification record is `results/dysco_16_worker_offline_index.json`.
**99 checks passed**, with zero blocked network attempts and zero API calls.
The checks cover sixteen distinct clients, response/usage identity, per-question
stage order, atomic budget reservations, draining in-flight responses on failure,
partial and completed resume, and rolling rate limits. In-flight token reservations
remain held past the 60-second window until their responses commit. A missing or
emptied call journal is rejected before constructing a provider; resume never
silently starts a new journal over already committed outputs.

All checks are executed with socket connections and DNS resolution blocked and
the process API key removed. The frozen candidate plan, synthetic 16-question
workflow, credential-free replay and source snapshot are separate from the
historical four-worker readiness record. **No new API calls or funding receipts
are authorized or created by this offline work.** Live development timing and
final-test generation remain deferred. More workers do not increase this study's
share of account-wide quota, and the shared token allowance can limit throughput.
The old 12.04-hour projection is a four-worker reference; the sixteen-worker
candidate's measured runtime is explicitly unknown until API timing is authorized
and shared headroom is available. No final-test answers are used for tuning.

## ST-EVO final-test preparation

ST-EVO now has an additive final-test lifecycle in `experiments/st_evo_final.py`
using the existing `src/final_cohort.py` membership loader. The prepared plan is
`results/st_evo_final_test_v1/plan/`; its exact cohort is all **2,286** locked test
questions, including the ordered MMLU test-153 and HumanEval v2 test-80. Final
HumanEval scoring loads the **test** evaluator partition. The historical
282-question development CLI, source snapshots, journals and scores remain intact.

The machine-readable method decision is `configs/st_evo_final.yaml`: temperature
1, 2,048 output tokens, 60-second timeout, four role agents, three rounds, no tools
or demonstrations, no retries, frozen weights/memory/popularity, and the corrected
shared rate policy. Final inference reuses the six completed v2 checkpoints after
canonical training/internal-holdout audits and explicit final-test key/text-group
exclusion checks. They remain checkpoints trained under the historical v2 prompt
contract; they are not newly trained under the final-test inference prompt.

The new inference contract is
`st_evo_self_contained_continuation_shared_parser_v1`. HumanEval uses the original
single-agent continuation parser, accepting raw code or one enclosing code fence
without changing program logic. Ambiguous prose/multiple programs remain invalid.
Peer and final code prompts require imports and helpers inside the returned
function body, preserve the original scaffold, and forbid relying on code merely
mentioned by peers. This is an offline-verified contract change, not evidence of
improved live accuracy or restoration of the paper's public-example execution.

Twelve smoke questions are frozen as the first two test items per benchmark and
count toward the 2,286. Their review is operational only: do not tune prompts,
weights, memory or selections from test scores. Known protocol-invalid responses
terminate that question, remain false and allow the next frozen question; unsafe
usage/accounting/infrastructure stops dispatch. Completed resume reuses committed
responses; no automatic recovery or answer repair is allowed.

The proposed **$30** cap is a single-study ledger stop, not funding approval or a
guarantee that every possible context fits. The initial executor uses one writer
and one run ledger, sharing the instance rate allowance; do not launch copies in
separate output roots as if they shared that budget. Its final-test smoke and
remaining stages require separate `phase=final_test` receipts. Development receipts
cannot authorize them. Source/config snapshot, real final-question embeddings,
tests and isolated toy evaluator evidence are retained beside the plan. No paid
final generation, final-task program execution or funding receipt was created by
this preparation. Scaling performance and live smoke remain unverified.

## MMLU: exact 153-question selection

The authoritative selection lock is
[configs/mmlu_test_153.yaml](../configs/mmlu_test_153.yaml). It contains the
ordered question IDs, selection seed, source hashes and provenance. Use the IDs,
not an arbitrary sample with the same count. Prepared public questions and
separate offline references live under `data/prepared/mmlu_test_153_v1/`.

The selector follows the author-linked ST-EVO repository at commit
`960692a658198642913a7551460fbdd496572b92`:

1. Load the original **test** CSV files in ascending filename order, retaining
   each file's row order; concatenate all 57 subjects (14,042 rows).
2. Apply `numpy.random.default_rng(888).permutation(14042)`.
3. Retain the first **153** rows, in that shuffled order.

Relevant upstream files are
[the loader](https://github.com/decisionintelligence/ST-EVO/blob/960692a658198642913a7551460fbdd496572b92/datasets/mmlu_dataset.py),
[the driver](https://github.com/decisionintelligence/ST-EVO/blob/960692a658198642913a7551460fbdd496572b92/experiments/run_mmlu.py),
and [the evaluator](https://github.com/decisionintelligence/ST-EVO/blob/960692a658198642913a7551460fbdd496572b92/experiments/evaluate_mmlu.py).
The driver separately evaluates 153 validation rows and 153 test rows. Our final
selection uses its **test** rows. This is selection parity, not reproduction of
ST-EVO's model, training, prompts, or published accuracy. TodyComm also reports
153 MMLU evaluation questions; that count alone does not prove identical IDs.

The full pinned local source and `data/prepared/mmlu_v1/` remain intact. The
14,042-question test pool is not truncated or moved into controller training.
Auxiliary training, validation, and reserved-dev roles remain unchanged. The
153-question selection is independent of reference labels and observed scores.
It covers 54 of the 57 subjects; it is not a subject-balanced sample. The original
CSV order and all question/choice/answer records were verified against the pinned
local parquet, with archive and per-CSV hashes retained in
[the provenance record](../research/mmlu_test_153/provenance.json).
One changed outcome changes this subset's accuracy by about 0.654 percentage
points. Do not describe its score as full-MMLU test accuracy.

The selector is reproducible from the verified local preparation with
`src.mmlu_data.prepared_items(prepared_root, split='test', limit=153, seed=888)`.
Validate the resulting ordered IDs against the selection lock before generation.
The generic preparation CLI still defaults to whole partitions; use explicit
`--split test --limit 153 --selection-seed 888` when rebuilding a plan from the
full preparation, then verify that its ordered `item_ids` equal the lock. A bare
`--limit 153` uses a different default seed and does not select these same tasks.
The lock, rather than a mutable temporary upstream checkout, is the durable
membership authority.

## HumanEval: active 60/24/80 split

The original HumanEval benchmark has **164 tasks**. Our active custom split is
**60 training / 24 validation / 80 test**, frozen in
[configs/humaneval_sources_v2.yaml](../configs/humaneval_sources_v2.yaml).
The active [HumanEval config](../configs/humaneval.yaml) points to
`data/prepared/humaneval_v2/`. Offline train/validation/test plans and the split
migration audit are under `results/humaneval_v2/`.

The new test set retains all 50 old test tasks and adds 30 tasks from the old
training pool. All 32 previously evaluated validation tasks stay out of testing:
24 remain validation and eight move into training alongside 52 old training
tasks. This allocation uses frozen order and development exposure, not outcome
scores. Use the explicit IDs; taking a new contiguous 60/24/80 cut would place
previously evaluated validation tasks into testing.

The historical **82/32/50** source lock and v1 preparation remain intact.
Historical 32-task validation results do not become results on the new 24-task
validation split or 80-task test split. Use v2 consistently for future controller
training/model selection and final testing. Do not mix old validation records
with v2 training records without an explicit question-level leakage check.
One changed test outcome changes accuracy by 1.25 percentage points. This is a
custom HumanEval held-out subset, not full-164 HumanEval evaluation.

## Training and scoring boundaries

The MLP selects communication edges; LLM agents produce task answers. The
current trainer's binary target is whether an added edge improves correctness
in paired continuations. Neutral and harmful utility currently share class zero.
No genuine trained-controller benefit has been demonstrated.

**Label provider (decided December 3, 2026).** Paired edge-utility labels for the
MLP are collected with `gpt-4o-mini-2024-07-18` (temperature 1.0, 1024-token
cap) via `configs/paired_collection_openai.yaml`; see
[paired_collection.md](paired_collection.md). The earlier Gemini paired bundles
(34 train pairs and 4 validation pairs, all utility 0) are retained as historical
plumbing evidence only and are not training data. Collection items are chosen by
seeded permutation of the train split, never by screening on correctness.

**Prefix-disagreement gate (decided December 4, 2026).** Blind collection produced
1 positive label in about 1,100 pairs (near-unanimous four-agent votes), too few to
train. Further collection screens seeded one-question shards (SVAMP and MMLU
train/validation; MultiArith excluded as ~1% disagreement) with the empty-topology
prefix, and collects edge pairs (`candidates=4`, `replicates=1`) only when the four
parsed answers contain two or more distinct non-null values. The gate uses no
references or correctness. Consequently gated labels describe disagreement items
only and are not a uniform sample of questions; the 21 earlier blind shards are kept
and are included in training. Driver and logs: `results/openai_paired/gate_driver.py`
and `results/openai_paired/gate/results.jsonl` (local, gitignored). Spend caps were
$2.75 train / $0.80 validation (about $3.6 total); seven shards errored and were not
regenerated or used. A second MMLU-only round (SVAMP pools exhausted; December 4,
cap $3.20 train / $0.80 validation, actual about $4.01) added 174 train and 44
validation collected shards. Combined data: 432 bundles, 3,426 train samples (147
positive) and 954 validation samples (57 positive). Checkpoint
`mlp_openai_gated_v2.pt` (300 epochs, best epoch 112): validation BCE 0.217 vs 0.226
for the best constant and 0.229 for a constant at the training positive rate;
validation AUC 0.68. Its predictions never reach 0.5 (max 0.16), so runtime
comparison must set a threshold or `top_k` on validation data only.

**Offline validation-only policy comparison (December 4, 2026; no inference).**
`results/openai_paired/policy_compare_offline.py` scores the 954 validation
candidate-edge labels (213 questions, +57 / -53) with each policy's runtime
features and cross-fits add/skip thresholds across question halves. Result: no
rule gives a net benefit over never adding an edge (MLP top-1 utility -0.021, 95% CI
[-0.054, +0.012]; heuristic -0.002; random +0.007). The MLP detects edges that change
the vote (AUC 0.71) but not their direction (AUC 0.45 for helpful vs harmful among
changed edges; heuristic 0.57); helpful and harmful edges are equally common
(52% helpful). The positive-vs-nonpositive target therefore does not yet yield a
useful controller. No end-to-end accuracy comparison has been run: `run_baseline`
has no OpenAI backend and changing `src/` would invalidate the current evidence
hashes, so a live comparison needs a separate approved plan and budget.

**Direction-signal probe (December 4, 2026; offline, no `src/` change).** Before
changing the training target, logistic and depth-2 gradient-boosted probes were fit
on train examples to predict helpful vs harmful among edges that changed the vote
(284 train / 110 validation changed edges). With the 12 runtime features the
validation direction AUC was 0.47; adding vote-structure features read from the
saved prefix snapshots (source/target vote share, plurality membership, answer
count) gave 0.575 (logistic) and 0.545 (GBM), with no single feature beyond 0.54.
Edge-effect detection stays at about 0.71. A question-grouped 5x5-fold CV over all
4,380 labels (867 questions) with response-length, hedging and vote-structure
features gave direction AUC 0.554 (permutation p about 0.10) and top-1 utility
equal to random (+0.003), so no fresh-shard confirmation was bought. A three-way or
signed target alone is therefore not expected to fix the controller, and `src/training.py` was left
unchanged to preserve evidence verification. Direction likely depends on whether
the source answer is correct, which runtime features cannot observe from one round
of answers.

**Live paired topology comparison (pre-registered December 4, 2026; MMLU validation
only).** Runner: `results/openai_paired/policy_driver.py` (no `src/` change). Items:
fresh, never-claimed MMLU validation questions in seeded order (seeds from 700000),
each captured once as a four-agent round-1 prefix (`gpt-4o-mini-2024-07-18`,
temperature 1.0, 1024 cap). Round 2 is then continued from the identical prefix
under each policy's edge set: `empty`, `ring`, `fully_connected`, `static_sparse`
(edges 0->1, 1->2, 2->3), `heuristic` (default threshold), `heuristic_top2`,
`mlp_top1` and `mlp_top2` (`mlp_openai_gated_v2.pt`; top-k with no threshold because
the MLP never scores above 0.5). Two replicate continuations per distinct edge set;
identical edge sets share runs. Continuations are run for every question whose
prefix has two or more distinct non-null answers (reference-free gate) and for a
deterministic 10% hash sample of unanimous prefixes. Primary comparison: accuracy
difference of `mlp_top2` against `heuristic_top2`, `empty` and `ring` on gated items,
with question-level paired bootstrap 95% intervals; the population estimate weights
gated and sampled-unanimous accuracy by their prefix rates. No threshold or policy
changes after seeing outcomes; spend cap $3.5; test data untouched.

**Free MLP sweep (December 4, 2026; no API calls; `results/openai_paired/mlp_sweep.py`,
output `checkpoints/mlp_sweep.json`).** Grid: hidden dims (8), (16), (32,16), (64,32)
x epochs 100 and 300 x seeds 0-2, on all 432 verified bundles. The config was chosen
by grouped 5-fold CV inside the training split only (lowest mean held-out BCE):
`(64,32)`, 300 epochs, with median inner-CV best epoch 86. Its final model was trained
for a fixed 86 epochs on all training rows (no validation-based epoch choice). Results
on the real validation split, evaluated once: BCE 0.2248 (seed sd 0.0004), AUC 0.661,
against 0.2294 for a constant at the training positive rate. Every configuration
lands between 0.221 and 0.245 BCE, so the architecture choice matters little; the
small models at 100 epochs underfit badly (BCE 0.45 for (8,)). Correction: the earlier
`mlp_openai_gated_v2` figures (validation BCE 0.217, AUC 0.68) selected the epoch on
validation and are optimistic; the honest validation BCE is about 0.225, a gain of
about 0.005 over a constant. This is a calibration result only. It does not change the
policy-level finding that the MLP's top-ranked edges are no better than `empty`.

**Agreement-target MLP (December 4, 2026; free, existing verified branch records;
`results/openai_paired/agree_dataset.py`, `agree_mlp.py`, report
`checkpoints/agree_mlp_report.json`).** Target: the receiving agent's round-2 answer
under the edge is correct (reference used for training labels only, never at runtime).
The reference mapping was checked: recomputed vote correctness matched all 4,380
recorded outcomes. Label base rate 0.62. Same architecture and selection rule as the
sweep; chosen (64,32), fixed 279 epochs. Validation: BCE 0.574 vs 0.671 for a constant,
AUC 0.74 for predicting agreement. Policy (realized verified vote utility of the
top-1 picked edge): +0.002 (95% CI -0.021 to +0.026), versus -0.024 for the old vote-utility
MLP and -0.009 for the heuristic. Diagnosis: 79% of the agreement model's picks are edges
where the receiver already agrees with the source, and only 8% of picks change the vote
at all. The target rewards edges that leave outcomes unchanged, so this scorer avoids
harm but offers no benefit. A level target does not isolate the edge's effect; a
delta target (agreement with the edge minus agreement without it) would.

**Delta-target MLP (December 4, 2026; free; `results/openai_paired/delta_dataset.py`,
`delta_mlp.py`, report `checkpoints/delta_mlp_report.json`).** Target per edge: receiver
correct WITH the edge minus WITHOUT it (+1 helpful, 0 no change, -1 harmful), positive
class = +1. Base rates over 4,380 examples: +1 8.3%, -1 6.8%, 0 85.0%. Each side is a
single sample, so the delta includes sampling noise. Validation (85 positives among 954):
BCE 0.276 vs 0.301 for a constant; AUC 0.72 for predicting a helpful receiver. Policy
(verified vote utility of the top-1 pick): -0.009 (95% CI -0.035 to +0.016), same as the
heuristic and no better than `empty`. Interpretation: a helpful individual answer
rarely changes a four-agent majority vote (only 8% of edges change the vote at all), so
agent-level correctness gains are largely absorbed. A single-edge label cannot capture
a vote change; a target built on the vote change is the one matching the outcome, and
that is the target the original MLP already used, with the same null result.

*Scope note (December 4, 2026).* Empty, ring, fully-connected and static-sparse
topology evaluation belongs to the partner's experiments; those arms here exist only
as comparators for the MLP. Outcome (877 fresh validation questions screened, 131
gated, 66 sampled unanimous, about $3.0 spent): on gated items `mlp_top2` minus
`empty` -0.027 (95% CI -0.115 to +0.057), `mlp_top2` minus `heuristic_top2` -0.027
(-0.111 to +0.061), `mlp_top1` minus `empty` +0.011 (-0.057 to +0.076). No
demonstrated MLP benefit; no other topology differed from `empty` either. Raw
records: `results/openai_paired/policy/results.jsonl` (local, gitignored).

**Live delta-MLP run with receiver correctness (pre-registered December 4, 2026;
MMLU validation only).** Runner: `results/openai_paired/live_delta_driver.py` (no
`src/` change). Model: the delta-target MLP trained on the training split only
(`freeze_delta_ckpt.py`; hidden (64,32), fixed 282 epochs from train-only CV, mean of
seeds 0-2 checkpoints `checkpoints/mlp_delta_seed{0,1,2}.pt`, hashes in
`checkpoints/mlp_delta_hashes.json`). Items: the 132 gated (reference-free
prefix-disagreement) MMLU validation questions from the earlier live run, reusing their
saved round-1 snapshots (the fresh MMLU validation pool is exhausted: most new seeds
returned already-claimed questions; no test or training questions are substituted).
Reuse caveat: those items already served the vote-MLP comparison, but the delta MLP
was never fit on them. Round 2 is continued from the identical snapshot for five edge
sets: `empty`, `delta_top1`, `delta_top2` (top-k of the seed-averaged score over all
12 directed edges, ties by edge order, no threshold), `random_top1` and `random_top2`
(per-question seeded permutation of the 12 edges; top1 is its first edge). Three
replicate continuations per distinct edge set. Unlike the earlier run, each
continuation stores every agent's round-2 answer and its correctness. Primary
endpoint: receiver gain, the mean over the added edges' receivers of
(receiver correct under the set) minus (same receiver correct under `empty`), paired
by question, with question-level bootstrap 95% intervals; the primary contrast is
`delta_top1` minus `random_top1`. Secondary: the same for the top-2 sets, and
majority-vote accuracy of every set against `empty`. No change to the model,
selection rule or metrics after seeing outcomes. Hard cap $3.00 (expected about
$2.2); test data and any model fitting on these items are excluded.

*Outcome (December 4, 2026; all 132 items compared, $1.67 spent, no errors).* Receiver
gain: `delta_top1` +0.114 (95% CI +0.035 to +0.192), `delta_top2` +0.125 (+0.028 to
+0.220), `random_top1` +0.058 (-0.003 to +0.116), `random_top2` +0.047 (+0.003 to
+0.095). Primary contrast `delta_top1` minus `random_top1` +0.056 (-0.035 to +0.146);
top-2 contrast +0.078 (-0.020 to +0.176): positive but not distinguishable from zero.
The delta MLP points at receivers that were wrong in round 1 (75% of top-1 picks vs 58%
for random and 59% for all agents), where the room to improve is larger; their
correctness rose from 0.308 to 0.422. Mean four-agent accuracy rose by +0.027 (+0.006
to +0.048) for `delta_top1`, versus +0.022 (+0.003 to +0.039) for `random_top1`.
Majority-vote accuracy was unchanged: `empty` 0.510, `delta_top1` 0.505, `delta_top2`
0.505, `random_top1` 0.523, `random_top2` 0.508; `delta_top1` minus `empty` -0.005
(-0.040 to +0.028), minus `random_top1` -0.018 (-0.053 to +0.015). Reading: an edge does
improve the receiver's own correctness, and the delta MLP targets the right kind of
receiver, but the evidence that it beats random edge choice is not conclusive at 132
questions, and the gain is absorbed by the four-agent majority vote. Raw records:
`results/openai_paired/policy_delta/results.jsonl`; analysis `live_delta_analyze.py`.


Train on training questions, choose checkpoints/settings using development data,
then freeze the system before final testing. All snapshots, edge labels and
rollout replicates from one question inherit its data role. Do not tune features,
thresholds, prompts or checkpoints from final-test outcomes. Runtime agents,
features, judges and synthesis receive no reference answers or hidden tests.
Numeric/option scoring and isolated HumanEval functional evaluation occur after
outputs are committed. Retain invalid, unresolved and incomplete outcomes.

Compare answer quality with calls, input/output tokens, cost, communication edges
and latency. Account for training cost separately. Keep per-method adaptations
explicit, and distinguish a controlled adaptation from official-paper parity.
The selected model and generation settings belong in each new experiment plan;
a dataset selection lock does not itself fix those settings.

## Shared API pacing for future preparations

The user's account-dashboard screenshot records GPT-4o-mini limits of **5,000 RPM
and 2,000,000 TPM**. Budget for **seven concurrent instances**: each may plan for
**500 RPM and 200,000 reserved TPM**, totaling 3,500 RPM / 1.4M TPM (70% of the
supplied limits). Enforce both token and request allowances across all workers
within an instance; do not impose a blanket five-second floor for rate-limit
reasons. The durable evidence and machine-readable policy are linked in
[docs/openai_rate_limits.md](openai_rate_limits.md) and
[configs/openai_rate_limits.json](../configs/openai_rate_limits.json).
This supersedes historical pacing assumptions for fresh preparations, while
completed/running plan settings and hashes remain unchanged. Method runtimes
must implement compatible enforcement before using the faster policy.

## Historical development evidence

### DyTopo bounded operational validation

The user reduced the interrupted DyTopo remaining-cohort run to the minimum
additional development coverage needed for operational review. The frozen
supplemental selection is [configs/dytopo_validation.json](../configs/dytopo_validation.json):
27 previously unattempted questions selected in original cohort order, bringing
each benchmark to at least ten completed development questions if successful.
It adds three Multi-Arith and eight each of SVAMP, MMLU and HumanEval; existing
50-question GSM8K/AQUA-RAT runs and other committed evidence are retained.
This is operational coverage, not a power analysis or accuracy acceptance rule.

The old interrupted item is excluded and its full pre-dispatch reservation stays
held; no journal event or historical hash is rewritten. A separate fresh plan
binds current executable sources and the supplemental launcher's hash, with a
$0.50 supplemental cap. Prior known cost plus retained exposure plus that cap
remains below the approved $2.84 total. The historical and fresh source identities
are recorded separately; historical generation is not resumed under new sources.
No result-dependent replacement or extension is authorized. Hidden tests remain
offline, and final held-out test planning/evaluation remains a separate step.
The selection lock changes development execution scope only; final dataset locks
and the active HumanEval v2 split are unchanged.

The supplemental run completed and scored all 27 selected questions using 212
calls and $0.03382260 known cost. Its JSON envelopes, routing, memory, prompt
visibility, final selection and accounting audits passed; completed replay added
zero provider calls. One HumanEval final answer repeated the function header
instead of returning a body continuation and was correctly retained as invalid,
without repair or replacement. Combined descriptive development coverage is
140 scored questions across the historical and fresh source identities: 50 each
for GSM8K/AQUA-RAT and ten each for the other four benchmarks. This is sufficient
operational coverage to proceed to final-test infrastructure preparation, not
statistical evidence of accuracy or an official-paper reproduction. The evidence
is `results/dytopo_minimum_validation_20261201/audit.json`; cumulative known cost
is $0.14185290 plus the unchanged historical hold of $0.00181185. The broader
282-question development comparison remains incomplete and is no longer required
by the user's reduced validation scope. Final held-out testing has not started.

### AgentPrune readiness

AgentPrune's current `controlled_no_tools_flattened_v1` run is a **pruned-only
282-question validation smoke**, not a pruning-versus-dense comparison or final
held-out evaluation. `configs/agentprune.yaml` freezes `study_purpose:
validation_smoke` and `evaluation_arms: [pruned]`. The original 12-item smoke
is an initial checkpoint within those same 282 items, followed by the other 270
without regenerating successful answers. Dense execution is outside this study's
scope. The eventual comparison is AgentPrune against the user's method on the
same final questions; the dense ablation is optional. The original cohort is preserved. Fresh setup is restricted to
active v2 HumanEval training IDs, with all historical evaluation questions still
excluded. This is an application of the existing training boundary, not a new
split. The fresh local study and oracle/evaluator evidence are recorded in
[the AgentPrune remaining-work plan](agentprune_remaining_work_plan.md).
Real setup and the complete pruned-only 282-question validation smoke finished
on December 2 under the user's $5 authorization. Local evidence is under
`results/agentprune/pruned_validation_smoke_282_live_v1/`; `completion_verified.json`
binds the final report, journal, trained banks and isolated HumanEval scoring.
All 3,040 setup and 3,422 evaluation calls have known usage, with no failed calls
or held charges. Measured cost was $0.8186064 setup + $0.88175805 evaluation =
**$1.70036445 total**. Completed resume generated no new calls. Eleven final
choice-format invalids (nine AQUA-RAT, two MMLU) remain scored false without repair.
This is development evidence, not final held-out performance or a dense ablation.
The original five-second pacing is preserved; future preparations use the shared
API pacing policy above. Final-test work still requires a separate compatible plan.

The subsequent [choice-format inspection](agentprune_invalid_answer_findings.md)
implements AgentPrune-local `explicit_choice_v2`, frozen in
[configs/agentprune_answer_contract_v2.json](../configs/agentprune_answer_contract_v2.json)
and selected by the active method YAML. This is a development-motivated change:
all 11 old invalids contain explicit letters, eight agree with references, and
three remain wrong. The new stricter declaration grammar also rejects five
previously parsed legacy outputs. Five of 80 setup rewards differ, so historical
banks are not silently compatible. Original results remain unchanged; new banks
and prospective development validation are required before final-test freezing.
The new study and 12-item validation proposal are offline preparations only.

A subsequent user-approved v2 attempt, with the implemented seven-instance
RPM/TPM profile, is saved at `results/agentprune/choice_v2_format_check_12_live_v1/`.
It stopped during setup after two connection/timeout failures, with one explicitly
inspected recovery between them: 428 committed responses across 430 attempts,
$0.15865365 known cost plus $0.0039429 held exposure, no completed banks and no
evaluation questions run. No further recovery was attempted after the second
failure. See its `stop_report.json`; this is interrupted real setup, not live
validation or evidence that the format issue is resolved.

After a subsequent user-authorized diagnosis/recovery, the same v2 study completed
setup and its 12 independent development questions. Sleep/wake logs implicated
Mac sleep in all three observed connection/read-timeout interruptions. The
operator used process-scoped idle-sleep prevention and a pre-request lid-open
guard, preserving inference settings and explicitly recovering only uncommitted
calls. All six banks and 12 scored outputs are saved: **12 canonical final lines,
zero invalids**, AQUA-RAT 4/6 correct and MMLU 6/6 correct. No new evaluation call
failed. Known cost is **$0.7901463** plus **$0.00545715 held exposure** for unknown
failed-attempt usage. Keyless completed replay made no new calls or scores, and
all 830 original-study files remain unchanged. Its `completion_verified.json`
and `current_status.json` supersede the earlier stopped status while preserving
the stop reports as history. This is a successful bounded format smoke, not
final-test performance, a dense ablation or a guarantee of future compliance.

AgentPrune now has a separate **final-test execution adapter** and fresh schema-2
freeze at `results/agentprune/final_test_v2/plan.json`, documented in
[the final-test guide](agentprune_final_test_plan.md). The earlier plan-only v1
remains unchanged. It binds the same ordered 2,286 test identities to the six
completed real v2 banks, preserving original study IDs, optimizer state, setup
membership and accounting. The pruned-only profile has 25,946 logical generation
calls and no new setup. Its proposed $20 evaluation ceiling and 26,046 physical
attempt cap are limits, not an estimate or spending approval. Final receipts
cannot reuse development approvals. One worker shares the reviewed 500 RPM /
200,000 reserved TPM allowance, with durable incremental pacing/accounting.

Final generation, exact-bank replay, explicit uncommitted-call recovery, offline
active-v2 test scoring and per-benchmark completion/cost reporting have separate
commands. Missing/truncated journals or rate histories stop dispatch; committed
outputs are never regenerated. Runtime prompts receive public questions only.
Preflight and live launch use public synthetic evaluator probes; hidden tests
load only during offline scoring. Local verification/preflight evidence is stored
beside the new plan. Exact-model access, current rates/headroom and separate
funding confirmation remain before live authorization. No final-test inference
or funded receipt was created by this offline implementation.

### Current DySCo prompt revision

The active DySCo prompt protocol is
`appendix_a_paraphrase_and_reference_free_judge_v3`. The earlier v2 clarification,
following a v1 validation failure, explicitly compares `New Final Answer` to
`Your Previous Answer`, not to a value inside the previous reasoning. Changing
the answer requires `revise`, even when the new answer agrees with that reasoning.
Strict parsing, terminal invalid outcomes, no repair calls and original scores
are preserved. This is a versioned prompt clarification, not evidence that live
model inconsistencies have been eliminated.

Broader v2 validation exposed a second instance of the same contract violation:
the model labeled 682 -> 638 as `keep`. The v3 revision prompt additionally places
the actual stored answer beside the output instructions and gives a generic
17 -> 19 decision example. No reference label or task-specific corrected answer
is supplied. Both observed malformed responses remain invalid under the unchanged
parser and are retained as regression fixtures. V1/v2 plans remain inspectable
offline; new generation requires a fresh v3 plan. Broader v3 validation then
found that `Agreement: Disagree` was rejected solely for capitalization. The
current parser protocol, `exact_fields_casefold_agreement_decision_v2`, accepts
capitalization variants of Agreement and Decision enum values. It does not
change field labels, answer parsing, the 120-word limit or semantic keep/change
checks, and makes no repair calls. This compatibility change requires another
fresh source/parser-bound plan; its scored real operational validation passed
at the early-stop checkpoint described below.

The focused DySCo suite passed 50 tests. A fresh v2 plan and offline
prepare/check/simulate/resume/score evidence are under
`results/dysco_revision_contract_v2_20261201_220748_fae692/`. The mutable
`results/dysco_latest_prepared_plan.json` now locates the newer bounded study below.
The subsequently approved v2 live
smoke completed all ten questions with **zero invalid responses** and six correct
answers. It used **444 API calls**, 172,882 input tokens and 37,074 output tokens
for **$0.0481767** in token cost at frozen rates. The maximum critique was 94
words; all 96 judge responses parsed. Accounting reconciled with zero unknown
usage or unresolved exposure. Credential-free resume and a separate replay of
all committed requests, round checkpoints and final outcomes added zero calls.

The current durable index is `results/dysco_live_smoke_v2_index.json`, also linked
by `results/dysco_current_live_smoke_index.json`. The run's
`live_smoke_review.json` records operational acceptance, and `cost_estimate.json`
records per-question usage and forecasting assumptions. The remaining 240
validation questions project to approximately **$1.15624** and **14.8 sequential
hours**; the full 250-question v2 validation cohort projects to **$1.20442**.
The plan has a $4 hard ceiling, but only the ten-question smoke was authorized.
That receipt authorized only smoke. The later bounded-validation authorization
below is a separate fresh source/scheduling-bound study. Final held-out testing
remains a separate integration/execution step.

Zero invalids in this small stochastic v2 run, versus one in v1, does not prove
the clarification caused an improvement or that future invalids cannot occur.
Six correct answers do not establish a method accuracy benefit. Original v1
artifacts remain byte-for-byte unchanged. Inspect old v1 results offline, but do
not resume their generation using the new protocol or mix them with new-version
remaining-cohort results.

### DySCo bounded operational validation and faster scheduling

The user subsequently authorized continued development validation, with discretion
to stop early when operational evidence is sufficient. The machine-readable
profile is [configs/dysco_validation_profile.json](../configs/dysco_validation_profile.json).
It selects up to eight **previously unattempted** questions per supported benchmark
in original cohort order, interleaved across benchmarks: 40 additional questions,
with review checkpoints after 20 and 40. Selection excludes every historical
attempt, including invalids; it does not use correctness. The original 32 HumanEval
rows remain unsupported, and all final held-out tests remain untouched.

The separate `experiments.dysco_validation` entry point freezes the current sources,
cohort/reference hashes, selection and scheduling scope in a fresh plan. Four
independent question workers replace the historical five-second sequential pacing.
Within each question, agents, synchronous stages, prompts, decoding, trust updates,
stopping and strict parsing are unchanged. The scheduler conservatively caps starts
at 300 RPM and 1M reserved TPM, beneath the user-supplied 5K RPM / 2M TPM screenshot.
Other methods may share account limits. A single coordinator serializes reservations
and journal commits, with a separate API client per question. Invalid responses
stop new dispatch; in-flight calls are drained and accounted for. No automatic
retries or invalid-answer replacement are allowed.

The supplemental hard cap is **$1**. Both historical v1 and v2 smoke costs
($0.08525295 total), including any unresolved exposure, count toward the **$4
aggregate DySCo ceiling**. This is spending authorization for bounded operational
development validation, not full-cohort or final-test authorization. The convenient
local pointer is `results/dysco_validation_active.json`; its frozen scope and runtime
preserve the historical smoke plans and outputs. Review live parsing, accounting,
stopping and exact keyless replay before claiming readiness. Zero observed failures
cannot establish that future stochastic failures are impossible. Latencies from
the two scheduling profiles must be labeled separately.

The first fast v2 development attempt stopped on the above inconsistency after
369 calls in 130.49 seconds, costing $0.03531165. Seven questions completed, one
was invalid and three had committed partial traces. All 369 request hashes,
checkpoints and terminal/partial outcomes replayed with no new generation;
usage reconciled and no exposure remained held. Evidence is under
`results/dysco_bounded_validation_20261202_041614/interrupted_audit.json`.
These outcomes are preserved, excluded from fresh selection and never converted
to successes. A new source-frozen v3 validation plan selects 40 unattempted
questions and retains all three historical runs' $0.1205646 expenditure in its
aggregate ceiling. This is a new prompt-version development run, not completion
of the interrupted v2 selection.

The first v3/strict-parser attempt retained 15 completed questions, one invalid
capitalized agreement and three partial traces: 621 calls in 232.98 seconds,
costing $0.0666603. Its original invalid outcome remains unchanged, even though
the new parser accepts that harmless capitalization on future responses.
All 621 requests and traces replayed with zero new generation and reconciled
usage; the frozen strict-parser runtime is retained at
`results/dysco_bounded_validation_v3_20261202_042150/`. The following fresh
v3/parser-v2 plan excludes all earlier attempts and includes all four prior
runs' **$0.1872249** cost in its aggregate ceiling. This preserves versioned
failures and avoids repeatedly sampling the same questions until they succeed.

### DySCo operational validation accepted and stopped early

The v3/parser-v2 checkpoint completed **20 fresh development questions**, four per
supported benchmark, with **zero invalids**. It used **768 API calls** and
**$0.0824772** in token cost in **367.87 seconds (6.13 minutes)**. Sixteen questions
stopped after one round, one after two and three after all three rounds. All 162
judge responses parsed, critique length peaked at 92 words, and all 162 revision
decisions respected their stored answers (78 unchanged keeps / 84 changed revises).
Three capitalized agreement values were successfully accepted in real responses.

All request hashes, round checkpoints and outcomes replayed exactly. Credential-free
completed resume with provider construction forbidden added zero requests and left
the journal hash unchanged. Usage/cost reconciled with no unknown usage, held
exposure, failed calls or in-flight work. Peak outstanding calls were four; rolling
60-second starts peaked at 174 and reserved tokens at 795,867, below the profile's
300 RPM / 1M TPM limits. The focused/concurrency suite passed **61 tests** and the
core suite **54 tests**, using isolated pytest temporary directories.

This met the operational stopping criterion, so the other 20 selected questions
were left unrun. No accuracy threshold was used. This is a fresh scope-bound live
validation gate, not a claim that the original ten fixed smoke IDs ran under this
plan; the generic historical fixed-smoke/full-cohort gates remain distinct.
All earlier invalid and partial traces remain preserved. Total DySCo token cost
across the five historical/current runs is **$0.2697021**, beneath the $4 ceiling.
This is provider usage priced at verified frozen rates, not an independently
verified account invoice. Future stochastic invalids are still possible.

The durable local index is **`results/dysco_validation_index.json`**; it links the
scored review, exact replay/resume evidence, paired per-benchmark comparison,
cost forecasts and immutable early-stop decision. The active pointer is
`results/dysco_validation_active.json`, marked stopped/validated. Evidence lives at
`results/dysco_bounded_validation_v3_parser_v2_20261202_042931/`.

Benchmark-stratified projections under this four-worker profile are **$1.03 and
1.28 hours for all 250 supported development questions**. The observed-stage-cost
scenario in which every question uses all three rounds is about $2.09, not a worst
case bound. A separate, much rougher forecast for all **2,206 supported final test
questions** is $10.06 and 12.04 hours at the same throughput ($19.30 with all three
rounds at observed mean stage costs). Difficulty, output length, shared limits and
larger journal overhead may change these figures. HumanEval remains unsupported.
The full 250-question comparison and final-test integration/inference have not
run; neither forecast authorizes them. Further generation requires a new user
instruction, compatible fresh preparation and the appropriate funding receipt.

### G-Designer local deployment and training launcher

Local released-code parity and encoder/public-tool deployment are verified as of
December 1, 2026. The asset revisions, encoder file checksums, immutable tool
image/base and isolated encoder package lock are recorded in
[the asset lock](../configs/g_designer/assets.lock.json). The
[integration guide](g_designer.md) links the retained local evidence and fresh
40-query training selections for all six benchmarks. HumanEval training uses
active v2 membership and excludes the entire historical validation cohort.

The executable training launcher freezes initialization/assets and enforces a
separate training receipt, phase budget, call limit and deterministic replay.
These are local preparation and scripted verification, not real trained-controller
evidence. Read-only exact-model metadata visibility was verified; no paid training, live
smoke, inference quota/funds verification or final held-out evaluation was
performed. A trained artifact and separate training and
evaluation funding authorization are still required. Repository-wide source
changes invalidate prepared launch plans; preserve them and prepare fresh ones.

The user subsequently authorized G-Designer through real six-domain training
and the original 12-item smoke, and confirmed $65.92 of available API billing
headroom. The live evidence pointer is `results/g_designer_active_run.json`.
Training is underway in a frozen runtime; no trained-controller benefit or scored
live smoke is established until its retained artifacts pass the lifecycle audit.
Schema-2 evaluation plans bind one domain-matched trained checkpoint per supported
benchmark. The remaining 270 questions require later authorization.

G-Designer training-only stability update (December 2, 2026): the original
MMLU Adam learning rate 0.1 produced identical role logits after seven accepted
updates, before training query 32 could dispatch. All 403 returned requests and
its $0.10591545 token cost are retained. The normalization guard remains intact.
A fresh MMLU attempt and the not-yet-run HumanEval training use learning rate
0.01, after offline train-query stress fixtures passed 21/21 MMLU and 19/19
HumanEval cases at 0.01. These fixtures are numerical checks, not model quality.
No held-out outcomes were used. The optimizer remains GCN-only Adam; model,
architecture, 40-query memberships, initialization and generation settings stay
fixed. Four completed benchmark artifacts retain learning rate 0.1. The
machine-readable settings are in
[the training recipe](../configs/g_designer/training_recipe_v2.json); fresh plan
IDs and the retained failed-attempt hash are recorded there. This is a declared
controlled training adaptation, separate from released-kernel parity and paper
reproduction. Failed-attempt cost must be included in total training accounting.

### Original frozen cohort and v1 smoke

`results/gpt4o_mini_poc_v1/plan/` freezes **282 validation questions**: 50 each
from five choice/numeric benchmarks and 32 HumanEval validation tasks. The
historical cohort is reused by the current paper-method adaptation infrastructure.
DySCo supports **250** of those questions and marks the 32 HumanEval rows
unsupported. These are development cohorts, separate from the final test targets.

The approved ten-question DySCo smoke used 364 calls and $0.03707625 in token
cost at frozen rates, with nine completed and one invalid outcome. Its saved
local index is `results/dysco_live_smoke_index.json`; it links raw evidence,
scored reports, paired reporting and cost projections. Its approximately $0.93
full-cohort projection concerns **250 development questions**, not the final
2,286-question evaluation. It does not authorize further generation.

Preserve historical plans, journals, scores and hashes. Fresh executable behavior
or settings require fresh plans; never update old hashes merely to pass checks.
Credentials are private, and account access or an earlier smoke authorization is
not authorization for a new paid workload.

## MLP held-out runner (December 5, 2026)

The vote-utility MLP checkpoint `results/openai_paired/checkpoints/mlp_openai_gated_v2.pt`
(weights sha256 `642a4024…f8c2d2`, validated on gated OpenAI paired labels) has a
held-out runner at `src/mlp_final.py` / `experiments/mlp_final.py`, locked by
`configs/mlp_heldout.yaml`. It runs the locked Monday poster subset (120 final-test
keys in `configs/poster_subset_120.yaml`), not a substitute sample. Selection is
frozen from validation: `top_k=1`, `threshold=0.0` (scores never exceed 0.5).
HumanEval is unsupported under the answer-only poster lock because the
checkpoint's `answer_agreement_v1` features are incompatible with code
controllers. Dual-controller infrastructure now exists so HumanEval can be
supported once a validated `python_ast_v1` checkpoint is trained:

- `src/mlp_controllers.py` routes numeric/option items to `answer_agreement_v1`
  and code items to `python_ast_v1`, and allocates a synthesis call slot for code.
- `configs/mlp_heldout_dual.yaml` is the dual held-out profile. As of December 13,
  2026 it locks `code_mlp_checkpoint` to
  `results/paired_humaneval/checkpoints/mlp_humaneval_python_ast_v1.pt`
  (weights sha256 `2b4adc8a…d574fb`, `python_ast_v1`).
- `configs/mlp_code.yaml` and `configs/paired_collection_humaneval.yaml` document
  the code-controller training and HumanEval paired-collection settings.
- `experiments/prepare_paired.py` stamps `python_ast_v1` for HumanEval designs;
  continuation journals accept an optional synthesis slot.
- `experiments/mlp_final_580.py prepare --code-checkpoint PATH --code-weights HASH`
  enables the 80 HumanEval final-test tasks when that checkpoint is present.

HumanEval paired labels were collected on the v2 60/24 train/validation splits
(`candidates=4`, `replicates=1`, no disagreement gate; ~$0.69 OpenAI). Offline
validation BCE 0.144 vs best-constant 0.139; scores never reach 0.5 (use
`top_k` / threshold 0.0 as with the answer MLP). Dual held-out scoring of the 80
HumanEval v2 final-test tasks is recorded in
`results/mlp_final_580_humaneval/` (plan_id `ea88e797…`, Dec 14, 2026): k=1
69/80 (86.25%), k=2 70/80 (87.5%), shared spend $0.216, 0 errors. Answer-only
completed runs remain the historical 500-supported evidence. The full 2,286
remaining stage still needs the historical `results/gpt4o_mini_poc_v1/plan`
cohort on disk; this runner does not invent that cohort. Preparing a plan does
not authorize spend.

*Poster outcome (December 5, 2026).* Plan
`results/heldout_comparison/mlp/plan`, run `results/heldout_comparison/mlp/run`.
All 120 locked poster keys processed: 100 scored, 20 HumanEval unsupported, 90
correct → accuracy **0.90** on the 100 supported items (GSM8K 19/20, AQUA-RAT
19/20, Multi-Arith 20/20, SVAMP 17/20, MMLU 15/20). 800 physical provider calls;
known cost about **$0.129**. Round-2 graphs were single edges as expected under
`top_k=1`. This is poster evidence only; it does not replace the 2,286-question
final test and was not used to tune the controller.

## Seven baseline held-out runners (December 5, 2026)

December 11 parallel scheduling proposal: the user requested a plan for the six
paper methods to run concurrently within 60% of recorded account capacity.
The design is `docs/parallel_sample_580_plan.md`, with its machine-readable
decision in `configs/parallel_sample_580_plan.json`: aggregate 3,000 RPM /
1,200,000 reserved TPM, retaining per-method 500 RPM / 200,000 reserved TPM
ceilings. While static sparse runs separately, reserve its full allocation and
restrict the six-method shared pool to 2,500 RPM / 1,000,000 reserved TPM.
The separate implementation is `src/parallel_eval/`, prepared through
`experiments.parallel_sample_580`, with six processes and sixteen independent
question workers each. A shared SQLite WAL controller enforces aggregate/method
RPM, reserved TPM and cumulative budgets, preserves imported responses and held
charges, and rejects unresolved dispatches without automatic retries. A fresh
launch receipt binds one replacement attempt per named historical failed slot;
only those attempts extend the physical-call ceiling, with unchanged dollar caps. ST-EVO
retains question-local stochastic choices under a computation-only RNG lock.
The new continuation binds fresh source snapshots and historical evidence; it
does not rewrite existing runtime locks. `experiments/run_six_parallel.sh` loads
the project `.env` in Python and wraps the explicit funded launch in
`caffeinate -is`. Offline fixtures and deployment toys remain distinct from paid
parallel throughput/accuracy; preparation does not authorize inference.

December 11 four-worker continuation: after the user stopped the sixteen-worker
batch, the saved controller contained 276 new dispatched calls, all with committed
responses, and no unresolved local/public-tool operations. The requested next
profile uses four independent question workers per method (24 across six methods).
`experiments/run_six_parallel_4_workers.sh` launches the fresh source-bound
continuation prepared by `experiments.parallel_sample_580_offline continue-4`.
The old plan, journal/controller and receipts remain historical. A consistent
paid-parent SQLite snapshot binds its event head and prior funding references;
all responses, graph/tool artifacts, outcomes, scores, known costs and held charges
carry forward. Prior physical calls become the new cumulative baseline, with the
same dollar and physical-call ceilings and no new replacement allowance. Preparing
this handoff rejects a live writer, unknown/failed dispatch, unresolved local
operation, scientific/dependency changes or a recent dispatch window. No paid
inference is launched during preparation. New worker processes receive one
forwarded interrupt from the supervisor and drain in-flight calls before exit.

December 10 overnight queue: `experiments.overnight_sample_queue` prepares the
remaining empty/fully-connected work and all six paper-method adaptations for
the locked 580 questions, without launching inference. It preserves trained
checkpoint identities and the four-agent G-Designer sample policy. DySCo uses
the current opt-in HumanEval adaptation. Each method retains its existing budget;
TodyComm's sample ceiling remains $241.666666666. The queue runs methods
sequentially and records each method's status and log; a failed or interrupted
method is not retried automatically. A fresh baseline recovery epoch must bind
every earlier unknown-charge disposition to its original recovery authorization.
Unknown charges remain reserved. Fresh ST-EVO `sample` receipts last 24 hours
to cover an overnight workload; historical receipts and plans are preserved.
The queue's source snapshots and fresh native plans bind the executable changes.
Its launch command requires explicit funding and exact-replacement flags.
`caffeinate -is` wraps the queue for its entire lifetime; it does not impose an
18-hour runtime or justify extra questions, repeated trials, or budget increases.

December 10 operational recovery: the 580-sample empty run stopped after 356
scored questions with an HTTP 503; fully connected stopped after 326 with a
provider error without a retained HTTP status. Both have one failed attempt
with unknown usage. Plain resume intentionally refuses these journals.
`experiments.recover_baseline_sample` prepares an additive recovery plan and
source snapshot without inference. Its explicit
`--confirm-exact-failed-request-replacement` launch flag authorizes one exact
failed-slot replacement and continuation, reusing committed responses and
retaining the original unknown-charge reservation under the original method
budget. New failures stop; no automatic retries or answer repair are allowed.
The original plans, receipts, journal prefix, membership and method settings
remain preserved. Each launch writes a fresh funding receipt and checks the
recovery source hashes. `experiments/resume_empty_and_fully_connected.sh` runs
these two prepared recoveries sequentially. Preparation and offline tests do
not authorize or launch paid inference.

Vanilla, Chain-of-Thought, Self-Consistency, fully connected, empty, ring, and
static sparse now share one held-out runner, `src/baselines_final.py`, locked by
`configs/baselines/final_test.yaml`. They use the frozen 2,286-question cohort.
The first two items of each benchmark are the smoke and count toward that
cohort. Self-Consistency does not call the 80 HumanEval tasks; those stay
explicitly unsupported. The random-sparse name in the December 1 comparison
list is this runner's fixed `static_sparse` edges `0→1, 1→2, 2→3`. It does not
sample a graph. Saved calls replay after a crash. A provider failure with
unknown usage stops that method and is not retried. Preparing a plan or writing
this runner does not authorize spend.

The Monday poster Vanilla journal is one direct call at temperature 0. That
journal is not rewritten. Future baseline plans, including the 580-question
test, sample Vanilla at temperature 1, the same temperature as the other
baselines. The saved 2,286 plan still binds Vanilla at temperature 0, so it
no longer matches this lock. The fresh baseline plan for the 580 questions is
`results/baselines_sample_580/plan`, plan id
`5fef0eaed95702be7aa2cc342ffa0d67c0ac09eaae64933d6e6677fc69d3e87c`. It selects
the locked 580 keys and makes no provider call. Its only run stage is
`sample`. Preparing or checking it does not authorize spend. The six paper
methods have the same kind of plan. Each keeps the 2,286-question parent cohort
on disk, records the locked 580 keys, and has made no provider call. Checking
one does not authorize spend, and a later run cannot expand it to the parent
pool or the 120-question poster subset. Saved 2,286 plans stay historical.
DyTopo is `results/dytopo_sample_580/plan`, plan id
`115551aec005048fa1d29e1798265c7790535105921cb07440446b0c18c47692`, nominal call
cap 24,000, proposed ceiling $10. DySCo is `results/dysco_sample_580/plan`,
plan id `d63e8f2f0f0175b11701b7a10fac1fa5106a89b72c504278510631b02a9b14b5`, 500
supported questions and 80 unsupported HumanEval tasks, maximum 39,000 calls,
proposed ceiling $30. G-Designer is `results/g_designer_sample_580/plan`, plan
id `fb4938947728e0df2741c10289bc91cb1f06c798520bbe132d20ecbf821f9603`, the
trained 4-agent, 3-round policy, 8,700 nominal calls, proposed ceiling $15.
AgentPrune is `results/agentprune_sample_580/plan`, plan id
`9dc64d5da8c86696261c3814ff3e4ecbd7b418dfff60581668eebf5eaea36f08`, 7,180
logical generation calls, proposed ceiling $20. ST-EVO is
`results/st_evo_sample_580/plan`, plan id
`b14d768336bc6aeb980b43240253470d9f3df529a7e498d9813d50251cc5a706`, 7,540
nominal calls, proposed ceiling $30, and its only run stage is `sample`.
TodyComm is `results/todycomm_sample_580/plan`, plan id
`e111088c0acbc63fc79c5001e60aed057865b29241d91143aa4182eaa0f9788e`. Its smoke
keys stay empty because the 12-question smoke is not this run set. The only
run stage is `sample`: 13,920 calls at the locked $5 smoke ceiling scaled by
580/12, which is 241,666,666,666 nano-USD. Smoke, poster, and the remaining
2,274 questions are refused. That ceiling is a proposed cap.
`authorize-final-sample` with explicit funding writes the receipt; preparing
the plan does not.

The numeric and option prompts keep the final-answer line and do not forbid working, and
they do not ask the model to reason step by step. That request stays on
Chain-of-Thought. Self-Consistency still samples the Chain-of-Thought prompt
at temperature 1.
On December 6, 2026 a tied vote stopped being left blank. The smallest number
wins a numeric tie, and the earliest letter wins an option tie. A last line
that contains the answer marker but extra text uses the last number or allowed
letter after that marker. Saved call journals are not rewritten; a later
inspection of an older self-consistency aggregate can disagree with this rule.
HumanEval Vanilla asks for one fenced function-body continuation. A response
that is only that fence is scored; prose around it is not. The answer-only poster
journal was discarded and vanilla was rerun under this contract.

## Poster subset: 20 questions per benchmark (December 5, 2026)

The Monday poster uses **120 held-out test questions**: the first 20 items of
each benchmark in the frozen final-test order. The lock is
[configs/poster_subset_120.yaml](../configs/poster_subset_120.yaml), checked by
`src/poster_subset.py`. GSM8K, AQUA-RAT, Multi-Arith, SVAMP, MMLU, and HumanEval
each contribute 20. The first two of each benchmark are the existing 12 smoke
items, so those already-run calls stay inside this subset and must not be
regenerated.

These 120 questions remain members of the frozen 2,286 parent pool. The 100
poster questions from GSM8K, AQUA-RAT, Multi-Arith, SVAMP, and MMLU are not
part of the current 580-question test. The 20 HumanEval poster tasks are part
of it, because that test includes the whole HumanEval test split. The poster
subset does not define the current test. It does not change any question's
train, development, or test role, and
must not be used to tune prompts, weights, memory, routing, or the controller.
Report it as poster evidence. DySCo and Self-Consistency still
leave their HumanEval tasks unsupported inside this subset. A different sample
of 20 per benchmark is not this poster split.

The seven baselines can run it with `--stage poster` on
`experiments/baselines_final.py` or `experiments/heldout_comparison.py`. That
stage writes a `poster_approval.json` receipt and still requires
`--funding-confirmed`. DyTopo, DySCo, TodyComm, ST-EVO, G-Designer, and
AgentPrune keep their existing full-cohort plans. A poster run of those six
must use these same 120 keys. Their runners do not yet have a poster stage, so
do not point them at the remaining 2,274 and describe the result as this subset.
Creating this lock does not authorize spend.

## Finding and verifying artifacts

- `configs/mmlu_test_153.yaml`: durable ordered MMLU test IDs and source binding.
- `data/prepared/mmlu_test_153_v1/`: public questions, offline references and audit.
- `configs/humaneval_sources_v2.yaml`: durable 60/24/80 HumanEval membership.
- `results/humaneval_v2/split_migration_audit.json`: historical-to-v2 split audit.
- `docs/benchmark_comparison_baselines.md`: planned comparison methods.
- `src/features.py`, `src/controllers/mlp.py`, `src/training.py`: MLP features,
  architecture, selection and offline fitting interfaces.

Dataset caches and experiment results are local and normally git-ignored. Keep
the machine-readable selection locks and this reference with the source code.
Another checkout can reconstruct matching data from the pinned sources.

Relevant offline checks:

```sh
.venv/bin/python -m pytest -q tests/test_mmlu.py tests/test_humaneval.py
.venv/bin/python -m experiments.prepare_humaneval check --prepared-data data/prepared/humaneval_v2
```

When a user changes a research decision, update this document, the corresponding
selection/split lock, and fresh prepared artifacts together. Leave historical
evidence as historical evidence. These instructions apply to dataset/evaluation
work and to summaries of the codebase.

## ST-EVO preparation boundary

ST-EVO's historical 282-question controlled comparison continues to use its frozen
validation cohort. New training selections use active HumanEval v2 membership and
exclude all historical validation/test exposure as well as current validation/test
and reserved-development groups across benchmarks. Its reserved training-internal
holdout has a separate plan and authorization stage; evaluation freezes weights,
trajectory memory and popularity and does not select among checkpoints. Local
embeddings, partition audits and synthetic recovery tests are preparation evidence,
not trained-controller or live-smoke evidence. See [the integration guide](st_evo.md).

## TodyComm HumanEval adaptation boundary

TodyComm now has a separately labeled public-code component adaptation, frozen in
`configs/todycomm/humaneval_controlled_v1.yaml`. Agents return indented function-body
continuations. Code features embed completed public responses and parsed
continuations with the pinned local encoder; syntax checks do not execute code.
The final screened, syntax-valid candidate with highest controller potential is
selected (lowest agent ID breaks ties). Hidden tests never choose a candidate,
change a graph, repair an output or enter an agent prompt. Only the committed
candidate is scored by the existing isolated Docker evaluator. Infrastructure
errors remain unknown and scoring-only retries preserve outputs and expenditure.

This adds no new dataset split and does not authorize inference. The historical
32 HumanEval tasks retain their identities, even where v2 places eight of them
in training; all historical evaluation exposure must still be excluded from
future controller fitting. The active final HumanEval test membership remains
the locked 80 tasks. The original numeric/option live v1 profile and its 250-task
development stages are preserved. The new all-six controlled v2 workflow uses a
separate four-head training stage and original 12-question smoke stage; it does
not silently expand v1 authorization or authorize the other 270 questions.

### TodyComm all-six training freeze

`configs/todycomm/training_membership_v2.yaml` freezes **32 fitting and eight
training-internal development questions per benchmark** (192 fitting / 48
development total), selected independently of answers with seed 888 and explicit
ordered IDs. Only source-training questions are eligible. All 282 historical
evaluation questions are excluded by original identity and normalized question
group from both roles; active validation/test and reserved MMLU development groups
are excluded too. This method-internal holdout does not rewrite source splits.

HumanEval uses the active v2 training membership. Excluding the eight historically
evaluated IDs leaves 52 eligible tasks; 32 are assigned to fitting and eight to
the internal holdout, leaving 12 unused. No historical validation question is
reclassified as new controller training evidence. The global 60/24/80 lock and
historical artifacts remain unchanged.

The optimizer design is recorded in `configs/todycomm/training_v2.yaml`: numeric,
four-choice, five-choice and code heads, 20 steps per head, batch size 32, learning
rate 1e-4, epsilon .1, gamma 1, seed 888 and development evaluation every ten steps.
Checkpoints are selected at steps 10 and 20 using internal development accuracy,
with earliest-step tie breaking. These are controlled training choices, not
verified official TodyComm defaults. Training, code rewards, model/encoder IDs,
selected tensors and expenditure require real auditable evidence before smoke.

The all-six smoke uses exactly the original two questions per benchmark: twelve
episodes and at most 288 reasoning calls, with no added synthesis calls. A planned
process interruption after the first committed response exercises paid-output
recovery; final credential-free replay must leave calls, costs and outputs
unchanged. Training and smoke have separate spending caps and expiring receipts.
Prepared ceilings are proposals until explicitly funded; neither a data freeze
nor the active goal alone supplies a dollar ceiling or proves account funds.

The user subsequently approved hard caps of **$100 for controller training and
$5 for the original-12 evaluation smoke**. Real GPT-4o-mini rollouts have started;
the other 270 validation questions and final testing remain unauthorized. The
active index is `results/todycomm/latest_all_six_preparation.json`. Executable
sources and the existing Python environment were frozen together before paid
dispatch so unrelated workspace changes cannot invalidate paid-output recovery.
The execution-derived pool has the same fitting/development records and exclusion
audit as the original freeze; only its profile path resolves into that capsule.
Actual trained-head completion, checkpoint-selection audits and smoke/resume
evidence must still be verified before reporting this goal as complete.

The first run subsequently stopped on December 2 after **6,511 completed calls**
and **$1.00777560** known token cost. Twelve numeric optimizer updates are
committed. One failed request has unknown usage; its **$0.00152940** reservation
remains held, and it has not been retried or reclassified as free. The retained
stop record is `training_stop_unknown_usage.json` under that active run root.
The step-10 audit verified 320 fitting and 24 internal-development episodes;
its 23/24 development result is checkpoint-selection evidence, not smoke or
trained-controller benefit. No smoke has run. Faster preparations must follow
the shared seven-instance RPM/TPM policy above and preserve this paid history;
the failed slot requires explicit recovery rather than an automatic retry.

After the user resumed this funded goal and supplied the higher account limits,
an explicit execution continuation was prepared in `continuation_20261202_01/`
under the same run root. It binds 11,208 original artifact hashes and the unchanged
old journal prefix. The new epoch permits one replacement of the exact failed
request while retaining its full unknown-usage reservation inside the same $100
cap. The existing 6,511 responses, twelve optimizer updates, membership, source
capsule and episode bindings are preserved. No old hash was rewritten.

The continuation passed 180 regression checks and 23 checks in its frozen runtime.
Its replacement request succeeded and training resumed with the shared 500 RPM /
200,000 reserved TPM budget; dispatch records identify the new execution epoch.
The single acknowledged old failure remains unknown and reserved in reports.
Any new ambiguity stops execution again. Full training, the step-20 selections,
the other heads and the original-12 smoke still require completion and audit.
The first recovered real episode also passed an independent offline audit:
the old journal prefix and ten existing snapshots were unchanged, exactly one
replacement used the original request hash, and the saved recurrent potentials
and final hidden state reproduced from optimizer checkpoint 12. Its evidence is
`continuation_20261202_01/first_recovered_episode_audit.json`; the audit made no
provider requests and does not replace the still-pending live-smoke resume test.

That continuation subsequently stopped on a second usage-unknown request. Current
retained evidence contains **6,948 completed calls**, **$1.08300900** known token
cost and **$0.00327060** held across two unknown requests. Thirteen numeric updates
are committed; update 13 independently reproduced its model and Adam state exactly
across the interruption. The second failed request has not been retried. The
current active index records the stopped state; another explicit execution epoch
is needed before further generation. No smoke or full trained-head completion is
established by these intermediate audits.

Execution epoch 2 is now registered append-only under `execution_epochs/`, with
its frozen runtime in `continuation_20261202_02/`. It retains both unknown charges
and the same $100 ceiling, and permits one replacement of the second failed
request. The replacement succeeded. The old journal prefix and 22 paused-episode
snapshots remained byte-identical; recurrent state reproduced from checkpoint 13.
The accounting cache matches full journal replay and avoids rescanning historical
completions on every request. This version passed 192 regression checks and 34
checks inside the frozen runtime. SIGINT/SIGTERM or its `stop_after_call` control
file stops between committed calls; new ambiguity still stops execution and needs
a fresh inspected epoch. All dataset, prompt, policy and optimizer decisions are
unchanged. Training is continuing; the original-12 smoke remains unrun.

### ST-EVO final-contract clarification v2

The first real training attempt on the historical cohort integration was stopped
before evaluation: six of twelve AQUA-RAT finals violated the existing strict
answer contract (for example `Final answer: B) 94`). These outputs and scores
remain unchanged. This is training-only operational evidence, not final-test
feedback. The active controlled adaptation is now
`st_evo_controlled_release_final_contract_v2`, with the same graph, entropy,
memory, optimizer, model and generation settings. Existing final-output contracts
are repeated at system priority; option finals must contain only the option
letter after `Final answer: `. The extractor is unchanged.

Fresh training membership is locked in
[configs/st_evo_training_exposure_v2.json](../configs/st_evo_training_exposure_v2.json).
All fifteen v1 questions on which any request was dispatched (two GSM8K, thirteen
AQUA-RAT) are uniformly retired from new training, irrespective of validity or
correctness. They keep their historical training role and all past costs remain
in the study accounting. Replacement training records follow the same seed-42
eligible-pool order, after the original eight internal holdout records; no easier
questions are selected using outcomes. Each benchmark still uses forty training
questions and the exact same eight internal holdout questions. Other benchmarks'
training IDs are unchanged. No lost or invalid v1 question is regenerated.

The exact historical 282 evaluation questions, twelve smoke questions, final
MMLU 153-question lock, HumanEval 60/24/80 split and all validation/test/reserved-dev
exclusions remain unchanged. Old plans, partial checkpoints, ledgers and hashes
stay historical. New prompts require newly exported real embedding provenance,
fresh plans and complete v2 checkpoints before evaluation. The earlier proposed
single-call GSM8K recovery is superseded; it is not executed.

On December 2, HumanEval's outer format-review monitor stopped after two of the
first twelve training finals used forbidden Markdown fences. All 156 replies had
known usage and checkpoint three had exactly three optimizer steps. The reviewed
continuation retains both strict-parser failures and false rewards, and resumes
the same forty-question plan at question thirteen. It does not repair, regenerate,
replace or relabel either failed question. Known HumanEval code-fence failures now
remain ordinary incorrect training examples without another outer review stop;
other invalid types and all financial/infrastructure stops retain their triggers.
Method source, prompts, parser, rewards, memory admission, generation, call ceiling,
final-update selection, training membership and evaluation identities are unchanged.
The machine-readable operator decision and its source hashes are retained in
[the continuation scope](../results/st_evo/live_20261201_goal/operator_scope_humaneval_format_review_v1.json),
with the immutable pre-resume audit alongside it. This is a training-only operator
review, not validation-driven tuning or additional paid attempts.


## Completed G-Designer live smoke (December 2, 2026)

The authorized lifecycle completed six actual domain-specific checkpoints, each
with 40 real training episodes and 10 accepted updates, followed by the original
12-question historical development smoke. The evidence index is
[results/g_designer_live_smoke_index.json](../results/g_designer_live_smoke_index.json).
The frozen executable snapshot remains bound to its original source digest;
subsequent documentation/workspace edits do not rewrite historical plans.

The smoke scored 9/12 correct and 0 invalid under existing scorers. All 156 API
requests returned known usage with no failed/uncertain dispatches. Current-round
DAG routing, previous-round memory, graph sampling and prompt/output replay were
verified without new generation. All six trained-model/Adam/RNG replays matched;
completed training and smoke resumes added zero calls. This establishes this
controlled adaptation's execution readiness, without claiming baseline improvement
or paper-faithful reproduction. Incorrect outputs remain unchanged.

Training token cost was $0.89754975 including the preserved failed MMLU attempt;
smoke token cost was $0.04007055. The remaining 270-question estimate is
$0.9113841 (two smoke observations per benchmark), with a conservative full-context
uncached ceiling of $70.626816 and 3,510 nominal calls. These are API usage
estimates at frozen published rates, not an invoice; local compute is unmeasured.
The other 270 questions have not run and require separate authorization. Final
held-out evaluation and its dataset locks remain separate.

### ST-EVO trained artifacts and faster development-cohort execution

All six fixed v2 training plans completed forty real training questions and ten
optimizer updates. Each final checkpoint retains optimizer/RNG state, exact
training membership, real MiniLM identity and ledger provenance; completed
credential-free training resumes made no new calls. The evidence lives under
`results/st_evo/live_20261201_goal/contract_v2_training/`. Earlier stopped attempts
and their costs, including the unresolved historical GSM8K usage reservation,
remain separate and unchanged. This is trained-controller execution evidence,
not evidence of an accuracy improvement or a scored evaluation smoke.

The user authorized continuing through the original 282 development questions,
including holdouts and the original twelve-question smoke, with operational
checkpoints and a stop if something goes seriously wrong. Fresh plans under
`results/st_evo/live_20261201_goal/post_training_fast_v1/` bind all six completed
checkpoints and the unchanged original cohort/smoke identities. The v4 frozen
runtime applies the shared seven-instance policy through one process-locked
500-RPM / 200,000-reserved-TPM gate across six independent benchmark workers.
It uses the pinned local o200k tokenizer plus conservative message framing and
the full 2,048-token output reservation, including in-flight requests. Within each
question, round and graph dependencies remain unchanged. Old five-second plans
and their source hashes are preserved. Each benchmark worker has its own bound
scope and original hash-chain journal; aggregate reports reference those journals
rather than rewriting them. The operator retains the $10 total known-cost-plus-
held-exposure review stop, zero provider retries, immutable checkpoints, and a
review of the actual scored smoke before remaining generation. Preparation and
running holdouts do not establish completed smoke or all-282 results.

The faster operator subsequently overlaps independent stages by benchmark:
a benchmark's original two smoke questions may start after its own eight-question
holdout, unchanged-checkpoint proof and no-new-call resume have verified. This
uses a freed worker without waiting for slower benchmarks. No holdout score is
used to select weights or change the method. All six holdouts and all twelve
smoke questions must still complete, and the complete original smoke is reviewed
before any remaining-cohort generation. The scheduling-only decision is retained
in `operator_scope_fast_v3_pipelined_smoke.json` under the live evidence directory.


### ST-EVO stopped partial smoke (December 2, 2026)

All six real training artifacts and all 48 frozen internal holdout scores are
complete, with no-new-call completed resumes. Ten original smoke questions are
scored: eight correct and zero invalid finals. HumanEval smoke has three committed
intermediate replies and one failed request with unknown usage after clamshell/
maintenance sleep overlapped that request. The shared stop marker ended dispatch;
no paid retry, replacement question or remaining-cohort generation occurred.
Full smoke and the original 282-question run are not complete.

The retained study has $1.747827600 known token cost and $0.004206450 held unknown
usage, including the older GSM8K ambiguity. A compatible explicitly bounded
recovery must be reviewed before another paid attempt; the current plan's recovery
allowance is zero. Preserve every original plan, failed-attempt record, response
and hash. The current evidence pointer is
[the stopped-run index](../results/st_evo_original_282_index.json), linking the
per-benchmark results, immutable report identity and recovery boundary.

A separately prepared ST-EVO recovery is now available offline under
`results/st_evo/live_20261201_goal/smoke_recovery_preparation_v1/`, with the new
frozen runtime `results/st_evo/recovery_runtime_v5_20261202/`. It preserves the
original 282 identities, twelve smoke identities, six checkpoints, generation
settings and every historical journal. Derivative journals bind each imported
record to its original hash; all ten scored smoke outputs and scores are unchanged.
Credential-free replay of those ten questions made no calls. The three committed
HumanEval node responses replayed exactly, and the next reconstructed request
matched the original failed request hash before any provider construction.

This preparation is **not authorized inference**. Its proposed exception is one
replacement of that named failed HumanEval request, with an individual maximum
reservation of **$0.002154000**, retaining the original unknown charge. It raises
the physical ceilings to 157 smoke calls / 3,667 full-cohort calls, including the
old failed attempt; ordinary logical outputs remain 156 / 3,666. The existing
$75 evaluation ceiling, $10 known-plus-held review stop and shared 500-RPM /
200,000-reserved-TPM allowance remain unchanged. Another unknown failure stops
without another retry. An explicit user decision is pending; no funding receipt,
unknown-attempt disposition or paid call was created by this preparation.

### ST-EVO recovered smoke and remaining-cohort execution

The user manually reactivated the blocked goal immediately after the explicit
single-request recovery proposal. The operator recorded that action as approval
of exactly the prepared exception, with a $0.002154000 individual reservation
ceiling. The unapproved proposal, older stop marker and every original journal
remain preserved; a new user-decision record binds the approved plan and operator
hashes. No committed model response was regenerated. The original failed request
is explicitly retained with unknown usage and its entire reservation held.

The complete original smoke now has twelve scored questions: eight correct and
one invalid final, with both HumanEval answers scored false. One HumanEval answer
failed its functional assertions; the other used a forbidden code fence. These
are retained outcomes, without repair, replacement, checkpoint selection or
validation-driven updates. The 157 physical smoke calls contain 156 known logical
responses and the one retained failed attempt. Keyless completed resumes made no
new calls. All known responses stopped normally and supplied real top-20
logprobs; entropy recomputation and frozen memory retrieval matched all traces.
Known smoke token cost is $0.066135150, plus $0.002154000 held unknown usage.

After that operational review, the original remaining 270 questions started in
six benchmark processes from the same v5 plan. All weights, memory, popularity,
prompts and question identities remain fixed. The review is
`results/st_evo/live_20261201_goal/smoke_recovery_preparation_v1/smoke_review.json`.
The complete-cohort physical ceiling is 3,667 calls, including the retained failed
attempt; ordinary logical outputs remain 3,666. Any additional unknown failure
stops without another retry. The shared 500-RPM / 200,000-reserved-TPM allowance,
$75 evaluation ceiling and $10 global known-plus-held review stop remain active.
Idle-sleep prevention is scoped to the running job and does not override clamshell
sleep or change system power settings. Full-cohort completion remains unproven
until all 282 scores and final keyless-resume evidence exist.


### ST-EVO original 282 completed (December 2, 2026)

All original 282 development questions completed with the fixed six trained
checkpoints and real pinned MiniLM embeddings. Results are GSM8K **47/50 (94%)**,
AQUA-RAT **44/50 (88%)**, Multi-Arith **49/50 (98%)**, SVAMP **46/50 (92%)**,
MMLU **37/50 (74%)**, and HumanEval **18/32 (56.25% final-program pass@1)**.
There are eleven invalid finals: one SVAMP and ten HumanEval. Invalid outputs
remain false; no repair, replacement, checkpoint selection or held-out tuning
occurred. These are one-repeat historical development results, separate from
the final 2,286-question test target and official-paper accuracy reproduction.

The reviewed original twelve-question smoke precedes the remaining 270 outputs.
Evaluation retained 3,667 physical attempts, 3,666 known logical responses and
exactly the one explicitly approved unknown-request replacement. All six final
keyless resumes added zero calls and preserved journal hashes; checkpoint bytes,
training memory and popularity stayed frozen. The supervisor exited zero at
19:41 UTC. Progress checkpoints retain the 50/100/150/200/250/282 milestones.
The immutable runtime remains `results/st_evo/recovery_runtime_v5_20261202/`,
source SHA-256 `9e56dc89c7713a95f3e5d5ee1f8ac75d0ea76f374c74217984f2c28a78d17d25`;
the final plan ID is
`0d48d06ae459e5ecf9e2645070d417c0a42b4f33f3e7169088807e51365570c6`.

Known API cost is **$3.201907500**: completed v2 training $1.344405300,
retired training $0.085870950, internal holdouts $0.268249050 and evaluation
$1.503382200. Two historical interrupted requests retain **$0.004206450** unknown
usage exposure, giving **$3.206113950 known plus held**. These are token-ledger
amounts, not an independently reconciled provider invoice. Local compute is
unmetered. Migration accounting counts each physical attempt once and preserves
all original failed charges and original journals. The older retired v1 GSM8K
request remains an unresolved dispatched record with its reservation held; only
that retired journal has a pending attempt. Completed v2 training, holdouts and
evaluation have no pending attempts.

The final actual-dispatch audit found **61 RPM / 202,281 reserved TPM** peak.
Seven equally paced instances project **427 RPM / 1,415,967 TPM**, within the
user-supplied account limits of 5,000 RPM / 2,000,000 TPM. However, actual TPM
exceeded our extra 200,000 per-instance planning allowance by **1.1405%**.
The frozen v5 gate expired completed reservations from admission time rather
than actual dispatch. This deviation is retained explicitly; the original strict
audit failure is not represented as a pass. Root-code schema-v2 pacing now uses
recorded dispatch time, keeps uncompleted reservations active and releases
cancelled pre-dispatch admissions. Legacy policies cannot dispatch from corrected
code. The offline correction passed **79 tests**, including the four required
focused suites and full optional official GCN dependency parity, with zero skips.
It was not applied retroactively or verified by another paid run. Future execution
requires fresh source snapshots and plans; historical hashes remain unchanged.

The [current results index](../results/st_evo_original_282_index.json) links the
complete immutable report, independent completion audit, actual-dispatch audit,
usage/timing details and every benchmark's journal and checkpoint identity.
Historical stopped/prepared/running notes above describe their dated stages;
they do not override this completed record. Separate paper-reproduction work
and final-test execution remain outside this completed development study.


### ST-EVO HumanEval comparison caveat

The post-run offline investigation found different extraction policies in the
original single-agent and ST-EVO HumanEval scoring paths. ST-EVO remains recorded
at 18/32, versus the single-agent 28/32. Applying the original baseline's parser
to the saved ST-EVO final outputs yields a separately labeled 24/32 diagnostic:
six rejected fenced programs pass unchanged isolated tests. Original plans,
journals and scores remain unchanged; no model calls or optimization occurred.
See [the investigation](st_evo.md#humaneval-investigation-after-the-completed-run)
and its hashed diagnostic record through the results index. Any future
comparison must explicitly freeze a shared extraction policy in fresh plans;
this finding does not authorize a rerun or alter final-test dataset decisions.


The subsequent independent HumanEval recheck evaluated both sets of 32 saved
programs in the same isolation and confirmed 28/32 baseline and 24/32 diagnostic.
The original baseline also emitted fences on all 32 tasks; its parser accepted
them. The investigation's initial contrary description was a counting error,
corrected in `diagnosis_v2.json` while preserving the original record. The current
results index links this correction, the second recheck and a versioned paper
comparison. The original/v5 paper reports HumanEval 73.28% vanilla to 94.36%
ST-EVO with gpt-oss-120b; this tool-free GPT-4o-mini adaptation does not establish
that result. Its no-tools and body-continuation decisions remain unchanged by
this investigation; restoring released public-example testing or changing output
contracts requires explicit fresh experimental preparation.

### G-Designer final-test preparation and exclusion binding

The separate offline `experiments.g_designer_final` lifecycle prepares schema-3
plans using the shared exact ordered 2,286 test cohort. The active prepared
snapshot is `results/g_designer_final_test_v3/`; its identity and evidence are
recorded in `configs/g_designer_final_test_lock.json`. Each of six real trained
checkpoints is checked against all final questions, across benchmark boundaries,
by both key and normalized question hash. HumanEval scoring binds the active v2
**test-80** evaluator tasks, while historical development plans retain their
validation evaluator split. Development receipts and entry points cannot launch
final plans. Local deployment preflight uses only an independent toy task; no
final-test outputs are generated. This completes cohort/exclusion preparation,
not parallel scheduler implementation, final execution validation or paid launch
authorization. The proposed $15 budget supplies no spending authority.

Offline verification for this ST-EVO final packet passed **96 unique tests**,
including optional official dependency parity with zero skips, plus four semantic
tamper checks. The frozen-source plan check and isolated synthetic evaluator
preflight passed. Ordered final membership exactly matches the existing DyTopo
and DySCo final cohorts. See
[the readiness record](../results/st_evo_final_test_v1/readiness.json). No final
model outputs, final-task program executions or funding receipts were created.


### ST-EVO final-test smoke and launch verification completed

On December 2, 2026 (America/Detroit), the user requested the remaining artifact
and launch checks, excluding budget planning. That instruction authorized only
the fixed twelve-question live final-test smoke. Its separate smoke receipt binds
the existing plan and stage; no remaining-stage receipt was created and the
budget configuration was not changed.

All twelve smoke questions are scored: **11 correct, zero invalid**, including
**2/2 HumanEval** programs passed in the pinned isolated test evaluator. AQUA-RAT
has one retained incorrect answer; no output was repaired or replaced. All 156
physical generation calls returned known usage, stopped normally and supplied
top-20 logprobs. Offline inspection recomputed entropy over the saved traces and
verified eligible training memory, checkpoint identities and shared-parser output
bindings. This is operational smoke evidence, not an estimate of full-cohort
accuracy or proof that the new prompt improves HumanEval generally.

Completed keyless resume added zero model calls, zero rate reservations and no
journal changes. Additional frozen-source synthetic recovery tests interrupted
after five committed responses and after all thirteen responses before outcome
commit; both recovered without duplicating responses or reservations. There are
now **98 unique unit/regression tests** passed, with zero optional official
dependency skips. Fresh artifact and evaluator preflight checks passed. Actual
rolling dispatch peaked at **18 RPM / 59,832 reserved TPM**, within the corrected
shared policy; every lease closed. All six checkpoint hashes and the source-bound
plan remain unchanged.

Current evidence: [final-test launch index](../results/st_evo_final_test_index.json)
and [launch verification](../results/st_evo_final_test_v1/launch_verification.json).
The earlier offline readiness record is preserved as preparation history. The
smoke counts toward the frozen final cohort, leaving **2,274** questions unstarted.
The operator exited successfully. Budget planning remains deferred per the user;
remaining-stage funding/authorization and full-workload scaling remain separate.

### G-Designer parallel final execution contract

The additive schema-4 lifecycle uses `configs/g_designer_final.yaml`: 16
independent question workers under one 500 RPM / 200,000 reserved TPM /
0.12-second minimum-gap allocation from the shared account policy. The pinned
local tokenizer is `configs/g_designer_tokenizer.json`. Within-question graph,
round order, prompts, decoding, tools and final decisions remain unchanged;
only independent questions overlap. CPU tensor threads are fixed at one and
encoder access is serialized. Final-test IDs, checkpoint selection and all
training/development/test roles remain unchanged.

The current frozen candidate is `results/g_designer_final_parallel_v2/`, with
`configs/g_designer_final_parallel_lock.json` recording source/cohort/checkpoint
identities and evidence. It supersedes the earlier offline-only preparation for
launch purposes without rewriting its artifacts. Budget/rate/call reservations
are atomic across workers, and in-flight capacity is held until durable response
accounting. Unsafe calls, usage/model/context/rate violations, corrupted or missing
journal/head evidence and unresolved tools stop new dispatch; in-flight responses
are drained. Safe replay checks prompt hashes and reuses accepted graph/call/tool
operations. Known invalid responses remain failed outcomes and allow the next
frozen question, with no repair, retry or replacement. Hidden-test scoring stays
offline and binds HumanEval v2 test-80.

A separate `phase=final_test` receipt must bind the plan, model, scheduler, proposed
$15 cap, call bound, one exact output root and a 72-hour deadline. It cannot be
reused for another output root. Development/training authorization does not cover
final inference. Preparing, testing and preflighting this runner creates no real
funding receipt or final answers. Live sixteen-worker timing and final generation
remain unperformed; actual launch still requires separate funding authorization
and confirmation of current billing headroom.

The offline parallel readiness audit passed **64 tests** against the retained
source snapshot with network access blocked and credentials removed. It verified
16 distinct scripted clients, exact sequential/parallel graph/routing/prompt/tool
and output parity, rate/budget reservations, in-flight drain, unsafe-evidence
stops, missing/truncated-journal rejection, safe partial replay and completed
resume after scoring. Real checkpoint graph construction passed on all **2,286
public final inputs**, with zero API calls or generated final answers. Exact
HumanEval test-80 evaluator membership and an isolated toy probe passed. The
record is `results/g_designer_final_parallel_v2/readiness.json`. These are offline
checks; live throughput, final-test accuracy and controller benefit remain
unmeasured.


### TodyComm three-worker scheduling continuation (December 3, 2026)

The execution lock `configs/todycomm/parallel_execution_v1.json` defines three
independent episode workers sharing **one 500-RPM / 200,000-reserved-TPM**
allocation. These are study-wide limits, not separate allowances per worker.
The original model, temperature, output cap, timeout, public prompts, features,
encoder, graph construction, question identities and role exclusions stay fixed.
All four heads retain twenty updates with ordered batches of thirty-two rollouts;
Adam waits for the complete batch, and development selection stays at 10 and 20.
Within each question, the existing DAG dependencies and recurrent state remain
sequential. Each worker has separate SDK response/usage state. The local encoder
and isolated code scoring are serialized; references and hidden tests remain
outside agents and routing, with code scored only after its candidate commits.

The implementation is an additive scheduling continuation over the original
hash-chain journal. A fresh execution epoch freezes the old journal prefix,
snapshots, optimizer states and source capsules before any new dispatch. A
scheduling-only handoff grants no new replacement or physical-call allowance.
Every historical unknown charge keeps its full reservation. New unknown usage,
unresolved dispatch, model/token-bound errors or accounting failures stop new
admission while outstanding requests finish durably. Any subsequent replacement
requires its exact named failure, a new reviewed epoch and a matching receipt.
The existing $100 training / $5 original-12 smoke caps do not increase; remaining
270-question and final-test inference remain unauthorized.

Offline serial/concurrent fixtures reproduce episodes, development selection,
model tensors and Adam state exactly. A separate network-disabled replay of the
actual paid first AQUA batch reproduced all thirty-two episodes and the optimizer
update with zero new provider requests or expenditure changes. These establish
execution/recovery compatibility, not a measured live speedup, controller benefit,
full smoke completion or paper reproduction. Historical serial timing stays
historical; any concurrent live timing must identify its new execution epoch.
The current execution and evidence remain linked by
`results/todycomm/latest_all_six_preparation.json`.

### TodyComm final-test smoke (December 4, 2026)

The user redirected the next paid gate from the historical validation twelve to
the frozen final-test twelve. `configs/todycomm/final_test.yaml` binds that
decision: the first two items of each benchmark in the locked 2,286-question
cohort, including HumanEval test-80, using the four completed all-six heads.
Those twelve count toward the final cohort. The remaining stage is defined as
the other 2,274 keys and cannot select the smoke keys. Its funding remains
unauthorized. The smoke cap is the existing **$5** and 288-call ceiling. Scores
from this smoke are operational evidence only and must not tune prompts, weights,
or checkpoint selection. The historical validation-twelve workflow is unchanged.
The prepared plan is `results/todycomm/final_test_2286_v1/plan`. The smoke
receipt remains `results/todycomm/final_test_2286_v1/smoke_approval.json`. The
run under `results/todycomm/final_test_2286_v1/smoke_run` finished on December
4, 2026: 12 of 12 smoke questions scored, 288 committed responses, and one
retained connection-timeout attempt whose reservation stays on the ledger.
Known cost was 65,648,700 nano-USD, inside the $5 cap. Resume verification
replayed the journal without a provider, and
`results/todycomm/final_test_2286_v1/smoke_run/smoke_review.json` accepts the
smoke as operational evidence only. The remaining 2,274 questions stay
unauthorized. These scores must not tune prompts, weights, or checkpoint
selection.

Code scoring in a continued or concurrent training session uses that runtime's
verified ledger. It retains every reviewed historical unknown charge and permits
only the writer's tracked in-flight requests for other episodes. A new failure,
untracked dispatch, unfinished call for the candidate, model mismatch or token
bound violation still blocks scoring and new admission. The ledger lock covers
evidence inspection only; hidden tests are resolved afterwards and run solely in
the isolated evaluator. The standalone disk reader remains strict. This fixes an
accounting-interface guard exposed at the first real HumanEval training episodes;
it changes no public prompts, selection rule, rewards, data roles or optimizer
settings. The corrected executable requires a fresh continuation plan and source
capsule, preserving all earlier plans and paid outputs. Offline replay of the two
already-paid candidates verifies scoring and cached reuse without new provider
requests; it does not establish completed HumanEval training or smoke evidence.


### DySCo HumanEval adaptation (December 10, 2026)

The opt-in `dysco_humaneval_ast_v1` contract is frozen in
`configs/dysco_humaneval_v1.yaml`. It adds strict JSON code envelopes, shared
continuation extraction with fixed-point validation, AST-key agreement, and
weighted-group selection of the greatest trust/confidence contributor (agent ID
breaks contribution ties). AST equality is a syntactic proxy, not semantic
equivalence. Judges remain public-only; final functional scoring uses the pinned
isolated evaluator after outcome commitment. The new final schema requires the
locked 580 sample, supports all 580 tasks, and allows at most 45,240 calls.
Legacy plans and their unsupported HumanEval outcomes remain historical.

The current working-tree revision parser is answer-authoritative: a valid
keep/revise label does not veto the emitted answer. Earlier notes about strict
keep/change rejection describe historical frozen runtimes; their invalids stay
invalid. The new code contract records decision mismatches without repair.
Numeric/option runtime behavior is preserved by this extension.

A separate first-two-in-frozen-order HumanEval v2 validation smoke is prepared
through `experiments.dysco_humaneval_smoke`, with a $0.50 ceiling and 156-call
maximum under the shared 500 RPM / 200,000 reserved TPM allowance. The user
explicitly requested real validation smoke testing in this chat. This is no
authorization for final-test inference. Offline fixture scores never execute
final-task programs or establish model quality. Verification and live evidence
will be recorded separately; preparation alone does not establish live success.


The DySCo validation smoke subsequently completed two frozen attempts on four
distinct v2 validation questions. The first two emitted a wrong JSON key and
remain invalid (2 calls, $0.000348600). A fresh explicit-key prompt tested the
next two validation IDs: HumanEval/86 passed isolated functional tests after a
complete round; HumanEval/21 emitted an outer Markdown JSON fence during revision
and remains invalid (49 calls, $0.004525650). Total cost is $0.004874250, with
zero held unknown usage. No item was repaired or regenerated. All 49 second-run
responses replayed without new provider calls or program execution and preserved
the journal hash. These are operational validation results, not evidence of an
accuracy benefit or reliable JSON conformance. See the implementation plan's
verification record and `results/dysco_humaneval_validation_smoke_v3/review.json`.
The active prompt choice is `explicit_json_keys_v2` in the adaptation lock.

## HumanEval Self-Consistency opt-in contract (December 12, 2026)

The additive `self_consistency_humaneval_ast_v1` implementation uses
`configs/baselines/self_consistency_humaneval_v1.yaml` and
`experiments.self_consistency_humaneval`. Legacy baseline profiles retain their
unsupported HumanEval SC outcomes. The new default scope is the exact ordered
80-task HumanEval projection of the locked 580 test, with five independent CoT
samples (400 calls). Development scopes use the first two v2 validation IDs
or all 24. The optional full-580 adapter remains outside this initial code-only
implementation; it cannot launch through this CLI.

The extractor requires unchanged function-body bytes, rejects shared-parser
indentation rewriting and top-level escapes, and preserves provider terminal
metadata. Valid programs group by pinned Python AST; largest group wins, ties
and representatives use the earliest fixed sample index. All K slots are
consumed even when earlier samples are invalid; unknown accounting or protocol
metadata stops dispatch without retries. This explicit fixed-sampling policy
applies only to this opt-in contract. AST equality is a syntactic proxy, and
all-distinct selection is reported as such. Functional scoring uses only the
committed selected program in the isolated evaluator, never to choose a sample.

Preparation and offline verification authorize no spend. Launch requires a
fresh root-bound receipt, explicit budget and available rate allocation.
Readiness, live validation and final accuracy are separate evidence milestones.
See `docs/self_consistency_humaneval_support_plan.md` and the new offline tests.

## DySCo offline formatting correction (December 14, 2026)

The user requested correction after the completed 580-question diagnosis, with
no model calls and no changes to old results. This is a new configuration for
future experiments, not a rescore or a continuation of the completed test.
Numeric/option prompts now emit reasoning before the explicit answer at both
solve and revision stages (`reasoning_first_reference_free_judge_v4`). The new
parser version accepts the documented new order and the historical order, while
retaining strict field, explicit-answer and feedback validation. Reasoning is
never substituted for an invalid answer.

`configs/dysco_humaneval_v1.yaml` now binds `reasoning_first_json_v3`,
`single_json_fence_v2` and `shared_continuation_matching_function_v2`. Code solve
and revision prompts request reasoning before code. Exactly one enclosing JSON
fence may be removed; duplicate keys, prose and ambiguous JSON stay invalid.
A single repeated function with the exact public signature can supply its body
without modifying statement bytes. Changed signatures, decorators and extra
module statements/imports are rejected rather than relocated. Raw responses and
normalization flags remain in code records. AST voting and functional scoring
are unchanged; no hidden tests are used to normalize or select code.

Old prompt/parser/code contracts remain inspectable. Current generation requires
fresh source-bound plans; historical capsules, hashes, journals, scores and
invalid outcomes remain unchanged. Offline regression tests cover all six
benchmarks, deterministic replay, malformed-output rejection and completed
fixture resume. These checks do not establish accuracy improvement. The held-out
diagnosis does not authorize iterative optimization or new paid inference.
