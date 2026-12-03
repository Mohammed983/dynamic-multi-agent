# ST-EVO remaining work

Status: December 2, 2026. Unchecked items are future work, not completed training
or live evidence. See [the integration guide](st_evo.md) and
[the original implementation plan](st_evo_implementation_plan.md).

## Target and current implementation

Run `st_evo_controlled_release_final_contract_v2` on the original 282-question cohort, matching
the earlier `gpt-4o-mini-2024-07-18` experiment: temperature 1, 2,048 output
tokens and a 60-second timeout. Historical training plans retain their five-second
pacing; fresh holdout/evaluation plans use the shared 500-RPM / 200,000-reserved-TPM
instance allowance documented in `configs/openai_rate_limits.json`.
`configs/st_evo.yaml` names the same model; executable plans inherit generation
and pricing settings from the frozen cohort.

Released-code graph/entropy/memory mechanisms, training and evaluation lifecycle,
checkpoint recovery, source parity fixtures, six output adapters and accounting
are implemented. All six real benchmark training runs produced their fixed final
checkpoints after forty questions and ten optimizer updates each. All six passed
evaluation-loader and exact training-membership checks; completed keyless training
resumes made no new calls. The frozen v4 runtime and fresh evaluation plan retain
the original 282 identities and twelve smoke questions. The 48 internal holdout
questions and the original twelve-question smoke completed with frozen-state and
keyless-resume proofs. Smoke scored eight correct and one invalid final. Its
single unknown-usage failed request was retained under an approved one-request
recovery, giving 157 physical calls and 156 known logical responses. All original 282 questions are now scored, with six completed keyless resumes
that made no new calls. See the final completion record below for per-benchmark
results, costs and the disclosed rate-planning deviation. Synthetic optimizer
tests are not benchmark training.

## Work required for a usable API comparison

- [x] Provision the pinned local MiniLM snapshot and its isolated resolved
  dependencies. Export and validate real embeddings for controlled node texts
  and eligible training/development/evaluation questions; retain artifact and
  prompt hashes. Fixture embeddings cannot qualify as production artifacts.
- [x] Re-run the focused suite and optional full official GCN dependency parity
  in the documented isolated environment; record optional skips explicitly.
- [x] Prepare fresh training plans for each benchmark policy/checkpoint needed
  by the evaluation profile. Audit all validation/test and reserved-development
  exclusions, cross-task duplicate groups, and the internal holdout. Preserve
  the original evaluation cohort rather than reselecting easier questions.
- [x] Verify exact-model API access, current rates and funds, then review a
  training-specific call/cost ceiling and authorization. Train with real
  rollouts using only permitted training rewards; evaluate the internal holdout
  without optimization or validation-driven memory/weight updates.
- [x] Export trained checkpoints with optimizer/RNG state, embedding identity,
  source inventory, training membership and complete ledger provenance. Verify
  interrupted training recovers without repeated paid calls or optimizer steps.
- [x] Validate trained artifacts through the evaluation loader, freeze weights,
  memory and popularity according to the implemented held-out protocol, and
  prepare a fresh evaluation plan. Confirm required checkpoints for all six
  benchmarks and verify the isolated HumanEval evaluator before code generation.
- [x] With separate evaluation funding authorization, run only the original
  12-item smoke. The documented primary profile schedules 156 ordinary smoke
  calls and 3,666 ordinary calls per cohort repeat; budget for actual context,
  failures and any separately authorized recovery rather than calls alone.
- [x] Inspect real top-logprob availability, entropy calculations, retrieved
  memory, output formats, stopping, tokens and costs; score smoke offline and
  verify keyless completed resume produces no new calls.
- [x] After smoke review and separate remaining-stage authorization, complete
  the cohort and report per-benchmark correctness, coverage, usage, timing,
  training cost and evaluation cost with immutable artifact identities.

## Separate reproduction work

- [ ] Resolve paper/release differences, unavailable alternatives and controlled
  prompt/tool choices before making a paper-faithful reproduction claim. Current
  released-source numerical parity supports the implemented components, not
  equivalence to published accuracy or to every paper-only variant.

## Verification and completion evidence

Run `.venv/bin/python -m pytest -q tests/test_st_evo_core.py
tests/test_st_evo_execution.py tests/test_st_evo_planning.py
tests/test_st_evo_official.py` as one command. The optional official dependency
test needs the environment documented in the guide. Use
`python -m experiments.st_evo --help` for lifecycle commands.

API readiness requires real compatible trained artifacts, checked local assets,
and a scored live smoke with attributable usage and no-duplicate recovery.
Do not rewrite historical hashes after source changes; generate new plans.

## Local preparation completed December 1, 2026

Fresh evidence is under `results/st_evo/readiness_20261201_frozen/`; its
`readiness.json` index binds artifact hashes. The pinned local MiniLM snapshot
was verified against `configs/st_evo_encoder.json`, and real CPU embeddings were
exported with isolated, resolved dependencies for 570 public question records
and 581 distinct question/role texts. The inventory includes the unchanged 282
historical evaluation questions, 240 training questions and 48 internal holdout
questions. Artifact and prompt-source hashes are retained.

All six training plans were prepared and checked with 40 training questions,
eight reserved internal holdout questions and seed 42. New HumanEval training
uses v2 and excludes historical development exposure, leaving 52 eligible tasks
before selection. Plans retain full source inventories and partition audit
hashes; no final-test membership was changed.

The new `prepare-holdout` command and separately authorized `run --stage holdout`
freeze weights, trajectory memory and popularity. Checkpoints retain optimizer
and CPU RNG state, deterministic per-question seed policy and ledger provenance.
Synthetic recovery checks cover crashes before and after checkpoint commitment;
they do not constitute real training or paid recovery evidence.

The focused suite, including the optional isolated torch-geometric 2.6.1 oracle,
passed 46 tests with no skips. The exact-model metadata endpoint was accessible,
and current published rates matched inherited rates. This is not a generation,
logprob-support or funds check. The existing isolated HumanEval container and
immutable image passed preflight without starting services.

The proposed training ceilings are 520 ordinary calls and $11 per benchmark,
3,120 calls and $66 across six plans, with zero recovery allowance. The conservative
complete-context bound is $62.779392 across six plans; it is not a forecast.
Internal holdout evaluation would add 104 ordinary calls per benchmark under its
own authorization. No funding receipts were created. Funds confirmation and
explicit training authorization are still required before any paid rollout.
Trained artifacts, real holdout scores, evaluation plans and live smoke remain
future work; API readiness is not claimed.

The first preparation packet at `results/st_evo/readiness_20261201/` is retained
as historical preparation evidence. Concurrent changes to other methods altered
the repository-wide executable hash after its checks. Its plans must not be used
for execution. Replacement plans bind the immutable `source/` snapshot in the
`readiness_20261201_frozen` packet. Run plan checks and future authorized lifecycle
commands from that directory with the project `.venv/bin/python`; data remains
bound to the original verified local preparations. Credentials are not copied
into the snapshot. Changing executable source requires another fresh packet.

## Interrupted first training attempt and staged recovery

The user subsequently authorized pursuit of the full 282-question run. Real
GSM8K training began: 20 requests were dispatched and 19 replies committed, with
20 logprob alternatives and attributable usage. The intentional turn interruption
terminated the managed process with the last request unresolved, before the first
four-question optimizer checkpoint. Known cost is $0.009968850; additional held
exposure is $0.002052450. This is partial real training-rollout evidence, not a
trained checkpoint or evaluation smoke.

The original evidence and incident report are preserved under
`results/st_evo/live_20261201_goal/`. Recovery v2 prepares fresh plans and stages
all original replies/charges without paid regeneration. Its focused suite passed
52 tests, including source parity and explicit abandonment/migration guards.
The GSM8K plan adds one explicit recovery attempt within the existing $11 ceiling;
permission for that one replacement was requested because the original plan
allowed zero. No replacement has been dispatched while that decision is pending.
At that checkpoint, other paid stages had not run. See the integration guide's recovery section.

### Unaffected training continued

The independently authorized AQUA-RAT, Multi-Arith, SVAMP, MMLU and HumanEval
training plans now run sequentially under a persistent launchd supervisor, with
no automatic restart or provider retry. Their own ledgers have no ambiguous
requests; the unresolved GSM8K reservation remains in the global cost accounting.
The supervisor verifies complete checkpoints and keyless no-call resume before
moving between benchmarks. A $10 known-cost-plus-reserved-exposure review stop
retains the earlier conservative stage ceilings.

The first real AQUA-RAT checkpoint completed one optimizer update on four training
questions and 52 calls for $0.023809500. Its optimizer step, RNG state, finite
weights/statistics, training-only memory and exact ledger/outcome/score prefixes
were verified and archived under
`results/st_evo/live_20261201_goal/checkpoint_archives/aqua_rat/update_01/`.
This is partial real training evidence, not a completed benchmark checkpoint,
held-out performance result or evaluation smoke. GSM8K's one-call replacement
approval remains pending; the unaffected supervisor does not dispatch that slot.

### V1 stopped; final-contract v2 prepared

V1 AQUA-RAT was stopped safely after six of twelve scored finals were invalid.
Its final in-flight reply committed: 164 requests have 164 responses, twelve
scored outcomes and three partial optimizer updates, without another ambiguous
AQUA-RAT call. The global known spend is $0.085870950 plus the original GSM8K
maximum unresolved exposure of $0.002052450. No evaluation inference ran.

V2 strengthens only the existing final-output instructions, retains the strict
extractor and all old records, and starts fresh training. The new exposure lock
retires all fifteen attempted v1 training questions uniformly, preserving their
training role, the original internal holdouts and every evaluation ID. Thus the
superseded GSM8K replacement need not run and no invalid v1 item is regenerated.
The nominal new training bound plus all retired-v1 exposure remains below the
previous $66 training ceiling; the $10 actual-cost/exposure review stop remains.
See the protocol's versioned decision and machine-readable exposure lock.

### V2 live checkpoint and evaluation-runtime preparation

The first v2 four-question AQUA-RAT batch produced 52 committed calls, zero
invalid finals and one verified optimizer update for $0.030406800. Training
continues under the persistent six-benchmark supervisor. Later update archives
are under `checkpoint_archives/final_contract_v2/`; all source ledgers and prefix
hashes remain authoritative. This is partial real training, not completed
benchmark training or 282-question evaluation.

A lighter evaluation-only journal runtime is frozen separately under
`results/st_evo/evaluation_runtime_v2_20261202/`. Its 77 tests and real-journal
record equivalence checks passed without inference. Core model/prompt/encoder/
selection bytes match the training source. All six complete trained checkpoints
must still pass the evaluation loader before a fresh evaluation plan is prepared.

### December 2 operational recovery and fifth v2 checkpoint

An auxiliary monitoring timeout safely stopped v2 AQUA-RAT at 216 responses;
all dispatched calls had committed replies and the fourth checkpoint remained
intact. The operator now separates optional asynchronous checkpoint archiving
from financial observations and tolerates two transient observation timeouts.
Four operator regression checks passed. The frozen training source, plan,
membership, model settings and ledger were unchanged.

The resumed job verified the original 216-response journal prefix and dispatched
only new slots. Its fifth checkpoint contains exactly five optimizer steps,
twenty scored training questions, 260 calls and $0.133277700 known cost, with no
invalid finals or unresolved usage in this v2 run. Exact journal/score prefixes,
finite state and RNG retention were archived. This remains partial training;
the other five complete checkpoints and the 282-question evaluation are pending.
The separate isolated HumanEval integration suite passed all ten checks without
model inference. A stage operator is prepared, but has not launched holdout,
smoke or remaining evaluation. Remaining dispatch requires review of actual
smoke evidence, rather than advancing automatically from smoke completion.

### First completed v2 benchmark training checkpoint

V2 AQUA-RAT completed all forty training questions and 520 calls for
$0.286261050, with zero invalid finals, request failures or unresolved usage in
this run. The final checkpoint has ten optimizer steps, twenty training-memory
items and retained RNG state. Its exact source journals and prefixes are archived
under `checkpoint_archives/final_contract_v2/aqua_rat/update_10/`.
The separately frozen evaluation runtime loaded the complete artifact and rebuilt
its training membership successfully; the proof is
`artifact_loader_checks/aqua_rat.json` in the live evidence directory.
This is trained-controller evidence for one benchmark, not held-out performance
or completion of the six-benchmark training/evaluation lifecycle. The persistent
supervisor verifies completed keyless resume before advancing to GSM8K.

The AQUA-RAT completed keyless resume subsequently passed, preserving every
journal/checkpoint hash and making zero new calls. GSM8K v2 training started
under the same persistent supervisor. Evaluation runtime v3 is frozen at
`results/st_evo/evaluation_runtime_v3_20261202/`: it adds a single validated
response snapshot for outcome binding instead of rescanning the same in-memory
journal per outcome. All 77 checks passed without skips, and its report on the
real completed 520-call AQUA-RAT journal exactly matched the original report.
Runtime v2 and the training snapshot remain intact. Future holdout/evaluation
plans will bind runtime v3; this introduces no graph, prompt, scoring, selection,
memory or generation changes.

GSM8K's one-hour receipt expired with 460 committed replies and no unresolved
usage in its v2 ledger. The operator renewed the receipt for the same immutable
plan and resumed from checkpoint eight. The saved pre-renewal journal prefix
was unchanged, all dispatched slots remained unique, and checkpoint nine
contained exactly nine optimizer steps and 468 calls. Live evidence is retained
in `gsm8k_receipt_renewal_prefix.json` and
`gsm8k_receipt_renewal_verified.json`; no provider retry allowance was added.

### Second completed v2 benchmark training checkpoint

GSM8K v2 completed forty scored training questions, 520 calls and ten optimizer
updates for $0.198070050, with zero invalid finals, request failures or unresolved
usage in this run. The final archive retains its twenty-item training memory,
optimizer/RNG state and exact journal prefixes. Evaluation runtime v3 loaded the
artifact and rebuilt its training membership successfully. Its completed keyless
resume preserved all journal/checkpoint hashes and made no new provider calls.
Proofs are `artifact_loader_checks/gsm8k.json` and
`contract_v2_training/gsm8k/completion_verification.json` in the live directory.
The persistent supervisor then started Multi-Arith; SVAMP, MMLU and HumanEval
training, all internal holdouts and the original 282-question evaluation remain
pending. These training completions do not establish held-out accuracy.

### Third completed v2 benchmark training checkpoint

Multi-Arith completed forty scored training questions, 520 calls and ten optimizer
updates for $0.154760250, with zero invalid finals, request failures or unresolved
usage in its v2 ledger. Its receipt renewal reused the existing 516 committed
replies; the final ledger still contains exactly 520 paid calls. The final
checkpoint's optimizer/RNG state, twenty-item training memory and exact journal
prefixes were archived. Evaluation runtime v3 loaded it and rebuilt its training
membership successfully. Completed keyless resume preserved every journal and
checkpoint hash and made no new calls. The evidence is retained in
`artifact_loader_checks/multi_arith.json` and
`contract_v2_training/multi_arith/completion_verification.json`.
SVAMP training then started under the same persistent supervisor. SVAMP, MMLU and
HumanEval complete checkpoints, internal holdouts, smoke and the original
282-question evaluation remain pending.

### Fourth completed v2 benchmark training checkpoint and accounting cache

SVAMP completed forty scored training questions, 520 calls and ten optimizer
updates for $0.151107450, with zero invalid finals, request failures or unresolved
usage in its v2 ledger. Its final checkpoint and exact journal prefixes were
archived. Evaluation runtime v3 loaded it and rebuilt its training membership;
completed keyless resume preserved all hashes and made no new calls. Proofs are
`artifact_loader_checks/svamp.json` and
`contract_v2_training/svamp/completion_verification.json`. MMLU training then
started; MMLU and HumanEval complete artifacts, internal holdouts, smoke and the
original 282-question evaluation remain outstanding.

Repeated full-scan financial observations timed out in the background supervisor,
while direct checks confirmed attributable usage and continued safe progress.
The observation helper now uses a disposable decoded-prefix cache and hashes
every cached journal byte prefix before reuse. Appends are decoded incrementally;
changed prefixes or invalid caches rebuild from the original journals. Seven
regression checks passed, including partial writes, held unknown usage, cache
corruption, prefix changes, and migration/archive exclusion. An independent
original full scan and cached scan exactly agreed on frozen real prefixes covering
2,264 paid calls, $0.876069750 known cost and $0.002052450 retained exposure.
Warm observation took 0.70 seconds versus 9.46 seconds for the original scan.
The old helper and all source journals remain intact; training source/plans and
generation settings were unchanged. Installation and subsequent background cache
refresh evidence are retained in `progress_cache_install_20261202.json` and
`progress_cache_background_observation.json` in the live directory.

### Fifth completed v2 benchmark training checkpoint

MMLU completed forty scored training questions, 520 calls and ten optimizer
updates for $0.209844150, with zero invalid finals, request failures or unresolved
usage in its v2 ledger. Receipt renewal reused the existing 496 committed replies;
the final ledger still contains exactly 520 paid calls. The final checkpoint's
optimizer/RNG state, twenty-item training memory and exact journal prefixes were
archived. Evaluation runtime v3 loaded it and rebuilt its training membership.
Completed keyless resume preserved all hashes and made no new calls. Proofs are
`artifact_loader_checks/mmlu.json` and
`contract_v2_training/mmlu/completion_verification.json`. HumanEval training then
started. Its complete artifact, all internal holdouts, smoke and the original
282-question evaluation remain pending. This is training evidence, not a result
on either the historical fifty-question MMLU evaluation subset or the separate
frozen 153-question final-test target.

### HumanEval code-fence review and same-plan continuation

HumanEval training stopped for operator review after two of its first twelve
finals used forbidden Markdown fences. All 156 calls had committed replies and
known usage; checkpoint three retained exactly three optimizer steps. Both finals
remain strict-parser failures with false rewards and no paid regeneration.
The original stop marker, outputs, scores, checkpoint and source identities are
preserved. The audit is `humaneval_format_resume_audit.json` in the live directory.

The review classified these known code fences as ordinary incorrect training
examples, rather than infrastructure failures. The outer HumanEval review trigger
now lets this specific failure type retain its false score and continue. Other
invalid types, financial limits, unknown usage, model/context checks and provider
retry restrictions retain their earlier stops. This does not change method source,
prompts, parser, rewards, memory admission, data membership, question stopping,
generation settings, the 520-call ceiling or the selected final update.
Fifteen operator/cache regression checks passed, including confirmation that the
reviewed exception cannot bypass the financial stop.

A separate persistent supervisor resumes the same HumanEval plan from question
thirteen under the active user goal; the five already verified benchmark artifacts
are retained. Its scope is `operator_scope_humaneval_format_review_v1.json` and its
job label is `com.codex.stevo.training.humaneval.reviewed.20261202`. No failed
question was replaced, repaired, relabeled or resampled.


### Six trained checkpoints and faster holdouts (December 2, 2026)

HumanEval completed its same forty-question plan with 520 real calls and ten
optimizer updates for $0.344362350. Strict-parser failures retain their false
rewards; no question was regenerated or replaced. All six final artifacts are
complete, with $1.344405300 total token cost for v2 training. Earlier attempts
retain $0.085870950 known cost and $0.002052450 unresolved usage exposure.
Training completion, exact prefix archives and completed keyless-resume evidence
are under `results/st_evo/live_20261201_goal/contract_v2_training/` and
`checkpoint_archives/final_contract_v2/`.

The original 282-question evaluation and six eight-question internal holdouts
were freshly prepared and checked under `post_training_fast_v1/`. The v4 frozen
evaluation runtime retains the trained method while applying the user's shared
rate allowance across six disjoint benchmark processes. Eighty-one focused and
official checks passed without optional skips, the additional disjoint-worker
fixture passed, and all ten isolated HumanEval evaluator tests passed.

Operator v2 reuses a complete partition audit only after rehashing all 79 input
files on every reuse. Real repeated checks were identical; three tests covered
changed inputs, changes during auditing and separate seeds/configurations. This
avoids repeatedly rebuilding the same large source partitions; it does not
change membership, method code or plan hashes. Earlier operator versions remain
preserved. The actual scored smoke still requires review before the remaining
270 questions; the active user goal authorizes continuation through those stages
under the retained operational and cost checks.


### Smoke stopped with unknown usage (December 2, 2026)

All six internal holdouts completed: 48 scored questions, 624 attributable calls,
unchanged checkpoints and completed keyless resumes. Five benchmarks completed
their original two smoke questions each, with eight correct answers and zero
invalid finals across those ten questions. Their keyless resumes made no calls.
HumanEval smoke committed three intermediate replies before its fourth request
failed without usage information. Neither HumanEval smoke question is scored.
The smoke therefore has 134 dispatched calls, 133 known replies and one failed
unknown-usage attempt; it is not a completed 12-question/156-call smoke.

System power logs record clamshell sleep followed by maintenance sleep while the
HumanEval request was in flight. The safety guard stopped the supervisor. The
failed slot, its three previously committed peer replies, all original membership
and every old journal remain unchanged. No failed slot was retried, no question
was replaced, and no remaining-cohort calls were made. The plan has zero recovery
allowance; another paid attempt requires an explicitly reviewed compatible recovery.

Known token cost across retained training, holdouts and partial smoke is
$1.747827600. Unknown usage remains held at $0.004206450: $0.002052450 from the
earlier interrupted GSM8K attempt and $0.002154000 from this smoke failure. These
are usage-priced costs and reservations, not an independently verified invoice.
The actual-dispatch audit covers all 758 new holdout/smoke calls and verifies the
shared instance allowance. The durable index is
`results/st_evo_original_282_index.json`; it links the immutable stopped-smoke
report and the recovery boundary. The 282-question goal is unfinished.

### Offline single-request recovery prepared, approval pending

The v5 recovery runtime passed 87 focused/official checks, thirteen recovery and
accounting checks, nine approval guards and ten isolated HumanEval checks. A fresh
plan under `results/st_evo/live_20261201_goal/smoke_recovery_preparation_v1/`
retains all original question, prompt, embedding and checkpoint identities.
All original source journals remain unchanged. Explicit derivative migrations
preserve source-event hashes and existing costs without double charging. The ten
completed smoke questions resumed without a provider, and HumanEval's three saved
replies reproduced the exact failed request hash in a dry replay.

The proposed action replaces only the named failed request, once, for at most
$0.002154000 additional cost, while keeping its original unknown charge held.
No funding receipt, disposition or paid call has been issued. The original
zero-recovery plan remains stopped; the new allowance requires explicit approval.
After approval, the complete smoke still requires review before the remaining
270 questions. The proposal and preparation proof are linked from the current
`results/st_evo_original_282_index.json`.


### Recovered original smoke complete; remaining 270 running

The user reactivated the blocked goal after the bounded retry proposal. The new
user-decision receipt authorizes only that one uncertain request, for at most
$0.002154000 additional reservation, while retaining its original unknown charge.
All three committed HumanEval node replies were reused, and all original source
journals remain unchanged. The v5 plan retains all original 282 identities and six
trained checkpoints.

All twelve smoke questions are scored: eight correct, one invalid HumanEval final,
and no evaluator infrastructure failures. The other HumanEval answer failed its
functional assertions. Both false results remain unchanged. The raw top-20
logprobs, 65,041 output-token logprob records, recomputed entropy, three-round
traces, frozen retrieval, normal stopping and completed keyless resumes passed
review. Known smoke cost is $0.066135150, with $0.002154000 held for the original
unknown attempt. The review in `smoke_recovery_preparation_v1/smoke_review.json`
authorizes the original remaining 270 under the existing active goal.

Remaining execution uses six scoped workers and the shared rate gate. The full
physical ceiling is 3,667, including the retained failed attempt, for 3,666 ordinary
logical responses. There are no additional automatic retries. Full 282-question
completion and final reporting are still required.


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


### Final-test adapter and shared HumanEval contract prepared

The requested final-cohort wiring and HumanEval inference contract are implemented
in a separate versioned lifecycle; see the integration guide's final-test section
and `results/st_evo_final_test_v1/`. Exact final membership, test-80 scoring,
checkpoint exclusions, shared single-agent code parsing and self-contained code
prompts have offline verification. Existing training/checkpoint bytes and all
historical scores remain unchanged. This prepares the code and local artifacts;
paid smoke, final inference, performance validation and any accuracy claims are
still future work under separate final-test funding. The paper's public-example
execution remains disabled in this controlled profile.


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
