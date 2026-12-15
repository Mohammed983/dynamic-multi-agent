# Separate standalone timing from parallel final accuracy

Prepared December 12, 2026 (America/Detroit). **Implementation plan only.**
This document authorizes no implementation, inference, funding receipt, retry,
replacement, or expenditure. The new interfaces and commands specified below
must be implemented and verified before use. No runtime estimate is established
by writing this plan.

## 1. Deliverables and order of work

1. Freeze the validation timing membership in section 4, its public inputs, data
   roles, selection algorithm, and proposed measurement protocol before measuring
   it. Audit already-paid timing evidence before requesting additional calls.
2. Repair the shared scheduling/accounting broker, add instrumentation, and pass
   sustained offline contention, crash, drain, migration, and replay checks.
3. Prepare fresh, source-bound timing and accuracy-continuation packets. Obtain
   separate, explicit future authorization for any paid timing and final work;
   create receipts only at those authorized launches.
4. Measure the six methods **sequentially, one method active at a time, with four
   independent question workers**, using the same model, decoding and rate policy.
   Estimate a fresh full 580-question standalone run, by benchmark, with intervals.
5. After the repair passes, finish the four unfinished methods concurrently,
   retaining four question workers per method. Import all six methods' evidence,
   but skip ST-EVO and AgentPrune generation completely.
6. Produce separate reports for validation-derived standalone estimates, measured
   validation time, and actual parallel-batch elapsed time. Retain original final
   accuracy, including every invalid/incorrect outcome.

The implementation must keep prompts, parsers, within-question dependencies,
graphs, stopping, tools, decoding, learned controllers, checkpoints, memory and
candidate selection fixed. The repair concerns the infrastructure broker, not
the scientific communication controllers. No test correctness may inform either
method changes or timing-sample selection. Keep the existing fixed `static_sparse`
graph; introduce no random graph baseline.

## 2. Repository and saved-artifact checks

### 2.1 Sources and decisions inspected

Read `AGENTS.md` and `docs/EXPERIMENT_PROTOCOL.md` first. Inspected the README split
map, `docs/parallel_sample_580_plan.md`, its JSON decision, the reliable-execution
plan, rate policy, native method plans, adapters, broker, preparation, runner,
offline CLI, launch scripts and `tests/test_parallel_sample.py`. Examined the
four-worker paid controller using SQLite `mode=ro`, its source capsule, completion
and launch records, partial calls, and all five saved diagnostic files under
`results/diagnostics/parallel_20261212/`.

The working tree already contains substantial tracked and untracked work. This
plan adds only this document. Future implementation must preserve those changes
and compare against the paid source capsule, not assume that Git HEAD alone
identifies the paid executable.

### 2.2 Current final accuracy and recovery inventory

Rechecked `results/parallel_sample_580_4_workers_20261211_v1/controller.sqlite3`:

- DyTopo: **168 committed/scored; 412 remaining**. Remaining: AQUA-RAT 32,
  Multi-Arith 100, SVAMP 100, MMLU 100, HumanEval 80.
- G-Designer: **123 committed/scored; 457 remaining**. Remaining: AQUA-RAT 77,
  Multi-Arith 100, SVAMP 100, MMLU 100, HumanEval 80.
- DySCo: **30 committed/scored; 550 remaining**. Remaining: GSM8K 70,
  AQUA-RAT 100, Multi-Arith 100, SVAMP 100, MMLU 100, HumanEval 80. The active
  adaptation supports HumanEval; older unsupported-only plans are historical.
- TodyComm: **440 committed/scored; 140 remaining**. Remaining: MMLU 60 and
  HumanEval 80.
- ST-EVO: **580 committed/scored; zero remaining**.
- AgentPrune: **580 committed/scored; zero remaining**.

There are **1,559 remaining question-method outcomes**, not 1,559 empty questions:
partial questions already contain paid responses. Every one of the controller's
**14,657 call rows is `response`**; its 840 memo rows are `done`. No writer locks
were present. This is a read-only inventory, not a new full integrity certificate.

Replay must preserve these partial-response counts before the next missing call:

- DyTopo AQUA-RAT source test rows 232, 48, 69, 78: **5, 4, 18, 3** responses.
- G-Designer AQUA-RAT test rows 158, 23, 47, 90: **5, 11, 7, 11** responses.
- DySCo GSM8K test rows 1017, 1235, 66, 866: **18, 11, 27, 36** responses.
- TodyComm MMLU test rows 4039, 5907, 9566: **4, 11, 21** responses.

Resolve full keys from the parent's selected-key list; these row numbers are not
permission to select questions from another source revision. Totals are 30, 34,
92 and 36 cached responses in unfinished questions, respectively.

Preserve the following cumulative accounting exactly (integer nano-USD):

```json
{
  "dytopo":     {"physical_calls":830,   "call_ceiling":24000, "known":176926650,  "held":0,       "budget":10000000000},
  "st_evo":     {"physical_calls":7541,  "call_ceiling":7541,  "known":2765183400, "held":2378100, "budget":30000000000},
  "agentprune": {"physical_calls":7181,  "call_ceiling":7281,  "known":1672114050, "held":1468050, "budget":20000000000},
  "g_designer": {"physical_calls":1879,  "call_ceiling":8700,  "known":603433500,  "held":0,       "budget":15000000000},
  "dysco":      {"physical_calls":1328,  "call_ceiling":45240, "known":145721100,  "held":0,       "budget":30000000000},
  "todycomm":   {"physical_calls":10597, "call_ceiling":13921, "known":2493114300, "held":1657050, "budget":241666666666}
}
```

ST-EVO is already at its physical-call ceiling and needs no further generation.
Imported older calls are not all present as individual rows in this controller;
physical totals must use the existing baseline plus new dispatches. Do not replace
that total with `COUNT(calls)`. Historical training/setup accounting and unknown
charges outside this final ledger remain separately linked and preserved.

The parent pool is 3,000 RPM / 1,200,000 reserved TPM, with no global halt.
DyTopo, DySCo and TodyComm have `OperationalError` method halts; G-Designer has a
`RuntimeError` halt. The logs retain exception types without the original detailed
cause. A future continuation must explicitly disposition these local stops after
full accounting/replay checks; do not claim to have recovered their exact original
SQL statements or clear the parent halts in place.

### 2.3 Controller defect: verified, still unfixed

The production database is **1,382,875,136 bytes**. Production and paid-snapshot
`broker.py` and `runner.py` match. `Broker.tx()` opens `BEGIN IMMEDIATE` for
identity checks, `pool`, cached reads, outcomes, status, verification and scoring
reads as well as writes. Admission scans `calls`, whose rows also contain large
completion/logprob traces; it also recounts historical dispatches. There are no
production secondary indexes on this table.

Saved reproduction evidence shows `SQLITE_BUSY` / `database is locked` with six
processes and four pollers each, with waits around 31 seconds. The diagnostic
`calls(started,state,method,tokens)` covering index changed a rate-window scan from
about 0.26 seconds warm (1.73 seconds cold) to about 0.0008 seconds. A subsequent
**20-second** polling test had zero errors. This was a diagnostic-copy change,
not a production repair, sustained workload test, or evidence that indexing alone
solves commit, scoring, growth and recovery contention.

Preserve the diagnostic forecasts as dated remaining-work scenarios. They are not
confidence intervals, standalone full-580 measurements, or approval for paid work.

### 2.4 Evidence anchors

At inspection, parent plan ID:
`0bc4138afbd546ceb7601d16b36f414dbc9d61860fca375bd02fecd3dc0bf39d`.
Parent event head: ID **33720**, SHA-256
`42dd2e6eb7373667943a4d318206125fcd71829b50951d0983105f0779c7fabe`.

File SHA-256 anchors:

```text
configs/final_test_sample_580.yaml
  4aed456d5496871b9ba4743e6b5e0af2083a349cc894debc7454f9b1a1f29bb9
src/parallel_eval/broker.py
  686c66d88fe0641f87b3dd6bb29deca839fc324921eca5dcd84343e3112d4170
src/parallel_eval/runner.py
  efa3e3e73f8ab0eb84121c08ce7dd685a3df4bd51c1009335cd3d6627b35643e
results/gpt4o_mini_poc_v1/plan/manifest.json
  d7b8e6525051043781e596760dc91537771f76dc90bb4af5137c6dd0a6d4b989
results/gpt4o_mini_poc_v1/plan/questions.jsonl
  1c1ea85dfd66ee529735164f29a6b58f718112d0e0c32d7939cc3b7acd82bc67
configs/humaneval_sources_v2.yaml
  7724e4209233811fee3224e7e278e72807b1a989865c1dfd0459e74a8eb6ebab
```

Recheck these and all parent evidence immediately before preparation. If the
parent advances, preserve this dated inventory and produce a new audit instead
of overwriting these observations or forcing old hashes to pass.

## 3. Existing data roles and timing evidence

### 3.1 Data-role check

The locked final sample remains 100 each from GSM8K, AQUA-RAT, Multi-Arith, SVAMP
and the frozen MMLU test-153, plus all 80 HumanEval v2 test tasks. Keep the
2,286-question parent and its original hashes. The poster subset remains test
evidence; its first-20 order is not a validation timing sample.

`load_frozen_cohort()` verified the historical 282-question development cohort
and its source bindings. For timing eligibility, retain its five sets of 50
numeric/option validation items and intersect its 32 HumanEval IDs with active
v2 validation. That leaves **274 eligible development items: 250 + 24**.
The eight old HumanEval validation IDs now assigned to training are excluded.
All retained HumanEval public texts match active v2 prepared validation texts.
The literal `train` segment in some GSM8K/arithmetic source IDs describes the
published source, not their project role: their audited project split is
validation. Do not relabel their question keys.

Checked the eligible pool against AgentPrune's actual v2 setup records by key and
normalized public-question group (zero overlap); TodyComm's actual fitting and
internal-development records by ID and group (zero); ST-EVO's v2 training and
internal-holdout keys (zero); and G-Designer's six checkpoint training manifests
by key and recorded question hash (zero). The selected 144 keys also have zero
key or normalized-text-group overlap with all 2,286 parent test inputs.

The preparation implementation must repeat and export a complete cross-benchmark
key/group audit against **all actual checkpoint training and internal-holdout
records**, retired exposure and source split locks. In particular, finish the
ST-EVO normalized-group audit against its actual checkpoint provenance rather
than treating the key-only check here as sufficient. Verify canonical membership
against the current preparations. A conflict blocks preparation; never silently
drop an item, reassign its role or substitute a reserve question.

### 3.2 Reuse paid evidence before proposing calls

Create an offline `evidence_inventory.json` classifying method, question role,
method/checkpoint/prompt/parser signature, source epoch, worker count, quota,
start/finish boundaries, API latency, local/tool/scoring timing, completeness,
and immutable evidence hashes. No credentials or provider construction are needed.

Start with these inspected sources:

- `results/diagnostics/parallel_20261212/timings.json`: current parallel calls,
  earlier final-sample ST-EVO/TodyComm runs, and poster calls. Its notes explicitly
  exclude broker waits, commits and local computation from API latency. These are
  test or poster timing observations, not the primary validation estimator.
  AgentPrune's late solo tail still uses the defective controller and a selected
  tail of benchmarks; do not turn it into a controlled standalone comparison.
- `results/dysco_validation_index.json` and its linked 20-question review/cost
  report: real four-worker validation, four items per supported numeric/option
  benchmark, but 300 RPM / 1M reserved TPM and older behavior. Useful historical
  operational evidence, not a matched 500 / 200k all-six timing experiment.
- `results/dytopo_minimum_validation_20261201/audit.json`: 140 descriptive
  development outcomes across historical/supplemental versions, including ten
  per later benchmark; separate version/pacing evidence, not a matched sample.
- AgentPrune's original 282 completion and its v2 12-choice-question completion:
  original answer contract/banks and five-second pacing differ; the v2 record
  covers only AQUA-RAT/MMLU. Preserve original costs and held setup charges.
- `results/st_evo_original_282_index.json`: complete historical development,
  historical parser/prompt/runtime and a disclosed 200k-TPM planning deviation.
  Do not use the later offline HumanEval parser diagnostic as new runtime data.
- `results/g_designer_live_smoke_index.json`: real original 12-question
  development smoke, two per benchmark, with a different historical execution
  contract from the current 15-call sample policy.
- TodyComm's training/development and final-smoke indexes: training/update or
  test-smoke time cannot supply an independent validation inference time.
- `results/dysco_humaneval_validation_smoke_v3/review.json`: two real validation
  outcomes, 49 responses and one container timing, after an earlier two-invalid
  attempt. Both versions' failures remain. This cannot determine an all-HumanEval
  timing distribution, especially under the current answer-authoritative parser.

Reuse existing matching records without new calls when their whole measurement
contract matches. Component evidence can inform diagnostics and sensitivity
checks with provenance; it cannot fill absent admission/DB/local/scoring spans
with zeros. No inspected artifact establishes a complete matched six-method,
four-worker standalone validation timing study. Export the gap/call/cost proposal
before requesting money. A future repeat on previously exposed validation is an
explicit new timing study, never a repair or replacement of an old invalid result.

## 4. Proposed frozen validation timing membership

### 4.1 Selection and sample-size rationale

Use the eligible pool above, unchanged, for all six methods. Selection seed is
**20261212**, NumPy **2.4.6**. Independently for each benchmark:

1. Sort eligible public records by `(UTF-8 byte length of question, key)`.
2. Split the sorted integer positions with `numpy.array_split(..., 4)` into four
   input-length strata. Start a fresh `numpy.random.default_rng(20261212)` per
   benchmark and process strata from shortest to longest.
3. Within each stratum take the first six of its seeded permutation: first is
   warm-up, next five are measured. For HumanEval each stratum contains six,
   so all 24 active validation questions participate, without replacement.
4. Warm-up order is strata 0,1,2,3. Measured order cycles strata 0,1,2,3 for each
   of five positions. These are queue orders, not artificial within-wave barriers.

This gives **4 warm-up + 20 measured = 24 questions per benchmark**, 144 per
method, at most 864 method-question episodes across six methods before reuse.
Twenty measured questions yield five four-question-sized waves and include short
and long inputs. This is an initial precision/budget compromise, not a power claim:
the rough independent-observation 95% relative half-width is
`1.96 * CV / sqrt(20)`, about 22% for CV=.5 or 44% for CV=1, before dependence or
validation-to-test shift. Five waves cannot support a precise tail guarantee.
Use actual stratum weights 13/50,13/50,12/50,12/50 for numeric/option validation
and 6/24 each for HumanEval, not unqualified equal weights for all four.

Select only with public input length and seeded order. Do not screen for accuracy,
invalids, agreement, number of rounds, observed speed or cost. Predeclare no
automatic sample expansion, retries or substitution. Report wide intervals or
incomplete evidence if necessary; a different sample requires a separately frozen,
explicitly authorized study. The sample represents this established development
cohort, not every subject, difficulty or provider condition in the final test.

### 4.2 Explicit identities and order

For the first five benchmarks, construct the full item ID as `prefix + suffix`
and the full question key as `benchmark + '/' + item_id`. Suffixes below are
literal strings, including SVAMP's `chal-` IDs. For HumanEval the full item IDs
are shown; prepend `humaneval/` to obtain keys. The source hashes in section 2.4
bind their public texts. Order within each list is frozen.

```json
{
  "gsm8k": {
    "prefix": "gsm8k:740312add88f781978c0658806c59bc2815b9866:train:",
    "warmup": ["2838","6533","5642","6419"],
    "measured": ["2467","5758","5545","3362","5164","920","6577","7124","5186","7396","5831","5754","5666","4896","6101","5876","1309","6297","1575","6621"]
  },
  "aqua_rat": {
    "prefix": "aqua_rat:33301c6a050c96af81f63cad5562cb5363e88971:validation:",
    "warmup": ["163","144","117","215"],
    "measured": ["253","51","5","193","239","111","17","139","89","199","158","124","3","169","122","175","218","54","33","138"]
  },
  "multi_arith": {
    "prefix": "multi_arith:144d44c3fb87c0b9097ac9593c789e716a282e3e:train:",
    "warmup": ["18","28","329","227"],
    "measured": ["206","265","202","298","199","266","322","419","299","126","62","19","305","130","371","31","150","365","360","383"]
  },
  "svamp": {
    "prefix": "svamp:5e0bf1e5e7c0e9c4bc39180d224f41f3f801b7ef:train:",
    "warmup": ["chal-770","chal-813","chal-642","chal-431"],
    "measured": ["chal-361","chal-903","chal-358","chal-880","chal-564","chal-201","chal-577","chal-193","chal-505","chal-401","chal-743","chal-241","chal-669","chal-269","chal-423","chal-443","chal-838","chal-467","chal-793","chal-609"]
  },
  "mmlu": {
    "prefix": "mmlu:c30699e8356da336a370243923dbaf21066bb9fe:validation:",
    "warmup": ["43","385","767","1050"],
    "measured": ["88","154","920","699","749","9","1423","103","607","692","208","636","30","434","1504","1343","142","1393","509","270"]
  },
  "humaneval": {
    "warmup": ["HumanEval/59","HumanEval/96","HumanEval/118","HumanEval/10"],
    "measured": ["HumanEval/29","HumanEval/63","HumanEval/73","HumanEval/94","HumanEval/65","HumanEval/21","HumanEval/158","HumanEval/95","HumanEval/131","HumanEval/146","HumanEval/116","HumanEval/124","HumanEval/55","HumanEval/91","HumanEval/86","HumanEval/74","HumanEval/26","HumanEval/71","HumanEval/103","HumanEval/153"]
  }
}
```

Reproduction checksums use `src.arithmetic_data.object_hash` over full keys in
`warmup + measured` order, one benchmark at a time:

```json
{
  "gsm8k": "a8fae8193354dc1c55c56c7c31f70dd9a5948a118406bc1b74bcc0815f0f23c7",
  "aqua_rat": "c53d05ffc3abf5121ae5e2b3c386b0c2993259e7fd75b1ef90ba26de675a1fcb",
  "multi_arith": "37d98af2af1392c698e40f8888056a64f53c5de46191e78511a1172e29c93bd4",
  "svamp": "ecc3a243ba43a99f1de0f1951e2b0a1cc3e78bb0fc74d934195500662966f247",
  "mmlu": "5953c14112437bf99a98f8b7d83a2a7766b02442724492417bafec078cca2e2d",
  "humaneval": "44b5000763b6442c669451b8eff627fe839e29b4aacad6f214148da04a6f1d00"
}
```

Before implementing measurements, export these identities, stratum membership,
inclusion weights, public-question hashes, source/role audit and warm-up labels
to a new `configs/standalone_timing_validation_20261212_v1.json`. Keep references
in a separate evaluator-only file and keep hidden tests out of that public lock.
Update `docs/EXPERIMENT_PROTOCOL.md` and this new machine lock together when the
workflow is adopted. This planning task does not modify either historical locks
or the protocol.

## 5. Controller repair and evidence durability

### 5.1 Production changes

Implement a versioned controller schema and explicit legacy reader in
`src/parallel_eval/broker.py`, with migration logic in `preparation.py` (or a small
new `storage.py`). Do not modify any existing controller database in place.

- Split read and write interfaces. Identity, pool/status, cached lookup and
  scoring-input reads use short read-only connections/deferred snapshots. Run
  integrity/event/blob verification against a consistent offline snapshot, not
  inside a live `BEGIN IMMEDIATE`. Never hold a cursor/read transaction while
  executing a Docker scorer, model, encoder, JSON serializer or tool.
- Keep a narrow hot call table: method, slot, request hash, state, lease/attempt,
  reservation, input/token bounds, dispatch time, evidence digest and compact
  usage/accounting. Keep requests, completion text, top-logprob traces and large
  memo/outcome evidence out of scheduling scans.
- Use immutable content-addressed evidence files for bulky payloads. Serialize,
  hash, write, fsync, atomically publish and fsync the directory **before** a short
  database transaction commits its evidence pointer and accounting/event update.
  A small durable response inbox keyed by lease protects a paid response when the
  main commit is busy or the process is interrupted. Hash and retain all payload
  bytes; do not discard logprobs or move evidence to an unverified cache.
- Define crash reconciliation explicitly: a published but unreferenced response
  can be validated and committed once against its exact dispatch/lease without a
  provider. A missing/corrupt referenced blob blocks dispatch. An incomplete or
  absent response remains unknown with its full hold; orphan files never prove
  that a request was free or permit a replacement.
- Maintain atomic cumulative physical-call, known-cost, held-cost and outcome/score
  counters; reconcile them against the full immutable event/evidence stream on
  preparation/resume. Stop recounting every historical call during admission.
- Maintain a bounded indexed rolling dispatch table plus an explicit unresolved
  in-flight set. Count a live request once even when it is both recent and in
  flight. Completed requests remain counted through their dispatch window;
  unresolved requests stay held beyond 60 seconds. Only derived completed window
  rows may expire; preserve permanent call/evidence/accounting history.
- Keep reserve/admit, dispatch, finish and score transitions short and atomic.
  Preserve method/global RPM and reserved-TPM limits, .12-second method start gap,
  budget caps, call caps and existing eligible-method fairness. Update only small
  waiting/heartbeat records and use eligibility deadlines instead of repeated
  scans and writes by every half-second poller. No waiting/sleep inside a write
  transaction. Report quota delay separately from SQL lock delay.
- Record and enforce actual dispatch timing. Pending admissions reserve capacity
  until dispatched/cancelled; they cannot expire on an earlier admission clock.
  Prevent a delayed stale lease from creating a burst. Cancellation is allowed
  only with proof that dispatch did not occur; a crash across dispatch is unknown.
- Preserve WAL and `synchronous=FULL`. Bound checkpoint work, monitor WAL/read
  snapshot age and free space, and test disk-full/slow-fsync behavior. Do not
  trade durable paid-response evidence for benchmark throughput.

Useful indexes, checked with `EXPLAIN QUERY PLAN` on the actual new queries:
global recent dispatch `(started,method,tokens)`, method recent dispatch
`(method,started,tokens)`, a partial unresolved-state index, and exact lease and
`(method,slot)` uniqueness. Keep `(method,state,started)` if needed for legacy
count/audit access and `(method,key)` for outcome/score lookup. The diagnostic
`(started,state,method,tokens)` is a valid comparison for the old query, not proof
that its `OR state != response` predicate is optimal. Split recent and unresolved
queries or use the hot tables instead. No `SELECT *` or completion decoding in
admission/status paths.

For SQLite contention use a bounded busy timeout and bounded backoff for **local
idempotent storage operations only**, with a total deadline and operation IDs.
On uncertain commit, inspect the lease/event identity before reapplying. Never
repeat a provider invocation to recover from `finish()` or telemetry failure.
Exhaustion stops new admission while responders drain to durable inboxes.
API retries stay zero and the generation timeout stays 60 seconds.

### 5.2 Detailed safe logging

Add structured per-process logs outside the scheduling database. Every error
records method, question/slot hash, execution/plan/attempt/lease ID, phase and
constant operation name, UTC and monotonic times, elapsed lock/query/commit time,
SQLite error code/name, sanitized message and repository stack frames without
locals. Include busy attempts, rows/window size, serialized byte counts, WAL
size, admission-denial reasons and next eligible time. Preserve safe provider
category, HTTP status and request ID when available. Do not log credentials,
headers, `.env`, raw SDK exceptions, prompts, responses, references or hidden tests
in operational logs. Large evidence belongs only in its bound evidence store.

`Calls.__call__()` currently catches provider and finish failures together, and
workers largely retain exception class names. Separate provider completion,
response preservation, accounting and halt phases so the original failure is
logged even if the halt transaction also fails. Guard against secondary logging
errors masking the initiating exception. A telemetry failure must be visible;
it cannot lose a paid response or turn missing timing into zero duration.

## 6. Instrumentation and standalone measurement

Add a small shared telemetry module and a separate `src/runtime_timing/` lifecycle;
reuse method algorithms and frozen assets. Extend runner/task/asset loading, not
prompts or learning. Current `selected_items()` only selects final-test membership,
`score_all()` hardcodes HumanEval `test`, ST-EVO's embedding file contains final
keys, and `Calls` assumes a final receipt. Do not use those defaults for validation.

The timing lifecycle must accept only its validation lock and a
`purpose=validation_timing` receipt. Compute missing public-input embeddings with
the same pinned encoder/preprocessing; export their provenance without fitting
or updating checkpoints/memory. Supply the same final inference contracts and
frozen learned assets through explicit bindings. Namespace timing evidence by
execution and purpose. Resolve HumanEval **validation** evaluator tasks only in
the scorer after commitment; final continuation keeps **test-80**. Add negative
tests for crossing these lifecycles. If small adapter glue changes are necessary,
review and bind that exact diff with parity evidence; do not waive scientific
source checks globally.

Use `perf_counter_ns()` for durations and UTC timestamps for cross-process audit.
Record at least these spans for every physical attempt and question:

1. Queue arrival, worker claim and task-start/end; cache hit/miss and reused origin.
2. Client construction and host/model/encoder/tool/evaluator cold initialization.
3. Request construction/token bound calculation and local routing/graph/embedding
   work, including waits for encoder, RNG and tool locks.
4. Admission request, quota/fairness-denial intervals, eligibility wakeups and grant.
5. DB connection, `BEGIN` lock wait, SQL execution/transaction hold, commit,
   rollback and evidence serialization/fsync; classify by broker operation.
6. Actual SDK invocation to SDK response/failure, plus the existing
   `MethodCompletion.latency` as an independent field. SDK elapsed includes
   transport/provider service and parsing; do not claim it isolates network RTT
   or provider inference time without provider telemetry.
7. Response inbox preservation, durable accounting, outcome commitment and drain.
8. Public tool lock wait, container start and execution; scorer queue wait,
   startup/execution, score commitment and scoring-only failure/recovery.

Use parent/child span IDs and exclusive durations for additive diagnostics.
Overlapping calls across workers and nested DB spans cannot be summed as wall
time. A question's service time excludes its admission waits; estimate elapsed
time by replaying the scheduling dependencies. Record unknown/missing spans and
censored failures explicitly. Historical replay is labeled cached/local replay,
never new API timing. Measure telemetry overhead with synthetic fixtures.

Freeze the controlled measurement settings:

- Model `gpt-4o-mini-2024-07-18`, temperature 1.0, max output 2,048, timeout 60,
  no retries; retain method-specific logprob requests and native context bounds.
  Preserve the existing model-retirement guard; do not substitute a model if it
  blocks a later launch.
- Four independent question workers total for the active method; one active
  method, one method ledger and one 500 RPM / 200,000 **reserved** TPM allowance,
  .12-second minimum starts. Use the existing UTF-8-plus-framing bound until an
  explicitly separate policy decision; changing the bound changes throughput.
- CPU tensor threads one; fixed encoder/image/dependency/device identities and
  current native local locks. Record OS, CPU/RAM, Docker resources, wall-clock
  window, cache state and known unrelated account/host activity. Caffeinate
  prevents idle sleep for the job; keep the laptop awake/lid open as required by
  the existing operational policy.
- Method order: DyTopo, ST-EVO, AgentPrune, G-Designer, DySCo, TodyComm. Benchmark
  order: GSM8K, AQUA-RAT, Multi-Arith, SVAMP, MMLU, HumanEval. Drain a benchmark
  before switching; score its committed outputs before the next benchmark.
  Score warm-up outputs too. A method's processes, tools and scorer must exit
  before another method begins. Wait until the last dispatch ages out and all
  work drains before changing methods; never reset quota to hide residual usage.
- Four warm-up questions precede the 20 measured questions in each benchmark.
  Keep their quota reservations active normally. Record both cold and warm
  phases; never subtract measured quota waits because warm-up caused them.
  No extra paid warm-up beyond the fixed membership. Numeric scoring and code
  scoring are timed after outcome commitment; references never enter workers.

One fixed order and one trial do not eliminate provider-time confounding. Record
that limitation; do not add paid repeats to obtain a preferred ranking. Pauses,
new unknown dispatches or scoring infrastructure failure stop progression and
remain visible. A resumed/cached measurement is a separate session segment; do
not present its elapsed time as an uninterrupted fresh standalone trial.

## 7. Benchmark-stratified runtime estimator and reporting

Implement `src/runtime_timing/estimate.py` as an offline consumer of the frozen
validation traces. The target is a **fresh run of all 580 questions**, including
those already answered for accuracy. Target counts are 100 for each of the five
numeric/option benchmarks and 80 HumanEval. This is separate from the 1,559
question-method outcomes still needed for accuracy.

- Estimate each method/benchmark's calls, reserved/billed tokens, API service,
  local work, tool use, scoring, invalid termination and stop-round distributions
  from complete validation question trajectories, with the declared stratum
  weights. Do not scale a GSM8K-only speed to code or pool unlike task formats.
- Simulate four workers running whole sampled trajectories with their native
  dependencies, measured service spans, local serialization and the exact rolling
  rate/admission rules. Recompute quota waits in the simulated 100/80-question
  workload; do not resample observed quota waits and then add simulated waits
  again. Model DB/commit/fsync overhead from the repaired, realistic-size
  measurements. Do not divide call latency sums or sample wall time by four and
  call the result full runtime.
- Estimate a cold full-method start once, benchmark transition work where it
  actually occurs, the first-question/client/container transient, steady state,
  end-of-block drain and scoring. Use recorded warm-up traces to bound startup
  effects and show a warm-cache alternative. Calibration warm-up calls are paid
  measurement overhead, not 24 extra tasks added to the hypothetical 580. Do not
  multiply one-time model loading by 580 or omit it from the total.
- Use 10,000 reproducible bootstrap draws (seed **20261213**), resampling whole
  questions within benchmark/length stratum, keeping each question's linked
  calls, tokens, rounds and tools together. Publish percentile 95% intervals for
  the conditional mean estimate and a separately labeled predictive interval
  from simulated future workloads. Retain shared question pairing for method
  comparisons. Add a scheduling-wave/session-block sensitivity analysis for
  temporal dependence; five waves and a single provider session remain weak
  evidence about temporal variation. Never bootstrap calls as independent items.
- Show per-benchmark estimates and interval widths, then the ordered full-run
  estimate including shared startup once. Aggregate each bootstrap simulation
  before taking quantiles; do not sum benchmark interval endpoints. Check
  concurrency/service and rate-capacity lower bounds with finite-window/burst
  effects. Report simulated cap/deadline infeasibility rather than hiding it.
- Include prespecified sensitivity scenarios for longer API service, larger
  reservations, maximum allowed rounds, slow tools/scoring and account contention.
  Distinguish these scenarios from statistical intervals. Retain invalids and
  known-accounted failed terminations. Unknown/incomplete episodes are censored,
  not fast successes; disclose missing strata and withhold an unqualified full
  estimate where the traces do not identify it.

Audit public input-length/subject coverage differences without changing the
sample or method. Twenty HumanEval measurements and a public length proxy cannot
establish representativeness of code difficulty, rare tool use, long tails or
all 54 MMLU subjects covered by the test pool. Validation-to-test difficulty,
provider drift, account interference and host thermal/cache effects are outside
the conditional bootstrap. State these limitations beside the estimates.

Keep three distinct report artifacts and labels:

- `validation_timing_report.json`: measured cold/warm validation elapsed, complete
  timing components, costs/holds, sample identity and measurement conditions.
- `standalone_runtime_estimates.json`: validation-derived per-benchmark/full-580
  four-worker standalone estimates, intervals and transfer assumptions; no test
  accuracy or observed final throughput is fitted into this estimator.
- `parallel_accuracy_completion.json`: preserved and newly completed final
  accuracy by benchmark, incomplete/invalid/unsupported states, cumulative costs,
  and **actual parallel elapsed** from supervisor start through final durable
  score/drain. Record generation-only and scoring elapsed, active segments,
  operator downtime, per-method start/finish and overlapping processes separately.

The December 11/12 run and later continuation are separate observed segments;
do not simply sum per-method wall times as batch elapsed or omit interrupted
calendar time. Standalone estimates cannot establish parallel speedup, fairness,
interference or a parallel completion ETA. Parallel runs share quota, disk, CPU,
encoder/tool resources and scoring; validating the repair does not identify those
effects. Any modeled parallel scenario must be separately labeled and validated
against observed parallel timing, without feeding test scores into method tuning.

## 8. Sustained offline verification gates

Extend `experiments.parallel_sample_580_offline` and add
`experiments.runtime_timing_offline`. Strip credentials and block provider
construction, socket connection and DNS in **every spawned process**. Container
checks may use only the existing local Docker socket with no pulls or network.
Separate toy/offline fixture results from real smoke, trained-controller evidence,
final accuracy and official-paper reproduction.

### 8.1 Large-history contention and growth

- Make a consistent SQLite backup from the quiescent read-only parent. Bind its
  event head/identity and snapshot hash; never copy a live main DB without WAL
  consistency. Run the legacy reproduction and repair only on disposable copies.
- Start at the actual 1.38-GB history and migrate the full bulky evidence. Seed
  further synthetic permanent history to at least 100,000 calls (and at least
  the cumulative ceiling-derived required size), with realistic completion,
  top-logprob, memo and outcome sizes. Exercise at least twice the initial bulk
  evidence size; record actual sizes/free space and preflight disk requirements.
- Run **six actual generation processes, four question workers each**, with
  independent scripted clients, real multiprocess SQLite connections and growing
  history. Include a bounded concurrent scorer, status readers, response-inbox
  commits and WAL checkpoint activity. The scorer uses numeric fixtures and an
  isolated toy code task, never saved final programs for stress testing.
- Require at least **two hours** of sustained mixed activity and **20,000 new
  dispatch/response transitions** after seeding. Preserve real rolling-rate
  semantics; synthetic high-history fixtures have their own non-funded caps.
  Cover simultaneous startup, steady admissions, near-200k token saturation,
  long in-flight calls beyond 60 seconds, method completion and four-active-method
  continuation. Run sustained scoring/read load, not only admission polling.
- Record query/lock/transaction/commit/inbox latency distributions in fixed
  intervals, throughput, denied-admission reasons, per-method progress/fairness,
  WAL growth, storage growth and memory. Save before/after query plans.

Acceptance on the named host: zero unhandled busy/locked errors, zero lost/duplicate
responses or accounting events, zero unexpected provider/network access, and no
starvation of an eligible method. For non-deliberately-stalled normal load, target
p99 lock acquisition under 100 ms and p99 admission write-transaction hold under
50 ms; save actual p50/p95/p99/max and reject sustained regression as history
grows. Deliberate lock/fsync stalls must produce bounded, fully logged local
recovery or a safe stop, not be counted as passing the normal latency target.
These are infrastructure acceptance targets, not a promised paid runtime.

### 8.2 Interruption, drain, accounting and resume

Inject SIGINT/SIGTERM and process death before admission, after admission, around
dispatch, after SDK response, before/after inbox publication, before/after DB
commit, before/after outcome commit and during scoring. Also inject expired
receipts, backward clock, model/token/usage violations, SQLite busy/disk-full,
truncated/missing blobs, corrupt event heads, stale locks and incomplete tool
intents. Verify:

- The supervisor forwards one interrupt, stops new admission and waits for every
  actual responder and tool/score intent to drain or remain explicitly unresolved.
  No forced teardown at an arbitrary timeout discards a paid response.
- An ambiguous dispatch stays held and blocks automatic replacement. A safely
  cancelled pre-dispatch admission does not become a physical provider call.
  Complete responses/spools commit exactly once through idempotent local recovery.
- Four unfinished methods replay cached prefixes to the exact next request hash;
  no unknown public-tool operation is re-executed. TodyComm episode/checkpoint
  state and ST-EVO RNG/model-memory state stay bound to their original identities.
- Full event replay equals incremental known/held/physical-call counters and rate
  state. Old holds, already-authorized historical replacement records and fixed
  ceilings carry forward without a new retry allowance.
- Complete ST-EVO/AgentPrune and already-complete questions invoke no backend,
  encoder, API reservation or scoring. Scoring-only resume reads committed outputs
  and cannot generate. Equal pre-existing scores are reused; differing scores
  block rather than overwrite history.
- Concurrent scoring leases prevent duplicate execution/commit. Score events bind
  the exact outcome hash, evaluator source/image/settings and split. References
  and hidden tests are absent from workers, routing, judges and telemetry.

### 8.3 Method, selection and estimator parity

Run current focused suites plus new broker stress/recovery, timing-role,
instrumentation and estimator tests. Use fixed scripted responses and frozen real
checkpoints for all six adapters and numeric/option/code tasks; compare sequential
and concurrent requests, graphs, routing, tools, parser/stopping and final
outcomes. Exercise actual paid partial-prefix replay on derivative copies for all
four unfinished methods. The existing offline `replay` is hardcoded to ST-EVO
and TodyComm and assumes a pending question; completed ST-EVO now makes it
unsuitable without replacement by a generalized safe replay command.

Selection tests reproduce section 4 exactly, reject test/train/internal-holdout
groups and isolate HumanEval validation/test scorers. Estimator tests use known
synthetic durations, four-worker overlap, burst/token constraints, cold start,
tool serialization, censored failures and quota waits; verify interval behavior
and absence of double counting. Required optional checkpoint/evaluator dependency
paths must run or be explicitly resolved; the historical 243-test record with one
optional skip is not sustained-production validation. Export hashed verification
reports with duration, size, process/thread counts and all skips/failures.

## 9. Fresh continuation and preservation contract

Enhance `preparation.py` with a purpose-specific repaired continuation operation.
The current `continue-4` only documents a clean scheduling handoff and imports via
the legacy table layout; the default launcher also starts all six methods. Do not
rerun `experiments/run_six_parallel_4_workers.sh` against the stopped output.

The repaired preparation must:

1. Verify quiescence, all six native/scientific/checkpoint/dependency identities,
   source capsules, all ancestor journals/receipts, the parent event chain and
   outcome/score bindings. Copy with SQLite backup, hash the consistent snapshot,
   and verify parent head/locks again after copying. Refuse a changing parent.
2. Bind an append-only `local_stop_dispositions.json` generated by offline review
   for the four halted methods. It must cite the saved error evidence and the
   full drained-call/tool audit. Where precise causes are unavailable, state that
   limitation. Clearing a halt is permitted only in the new epoch after the
   verified infrastructure correction; no ambiguous dispatch may be cleared.
3. Import all paid response bytes, request hashes, bulky traces, tool/memo evidence,
   outcomes and scores with origin file/event/plan/lease hashes. Keep the original
   580 selected keys in original order for every method. Carry forward the exact
   accounting in section 2, refreshing only from a newly verified parent state.
4. Seed physical calls as the parent's baseline plus its recorded new dispatches,
   exactly once. Imported responses are not charged again. Hold every historical
   unknown charge. Do not erase failed physical attempts, reset budgets, add call
   slots or turn a scheduling migration into recovery authorization.
5. Import TodyComm episode snapshots and preserve the state/plan identity expected
   by paid replay; preserve original graph/RNG/checkpoint/local artifacts. Verify
   all existing outcome and score content hashes, especially the 1,160 completed
   ST-EVO/AgentPrune records, before and after migration.
6. Freeze `active_methods=[dytopo,g_designer,dysco,todycomm]`, four workers each,
   remaining-key sets, new schema/evidence/telemetry contracts, source files,
   package versions, evaluator/tool/encoder images, .env-loading launcher code and
   parent snapshot/head/receipt digests into a fresh plan ID. Old scientific hashes
   are origin evidence; new infrastructure hashes identify the new executable.
   No blanket `current=False`, hash editing or dependency bypass enables dispatch.
7. Execute the verified frozen source capsule, with revalidation before dispatch,
   rather than an unrelated mutable workspace module. Restrict any permitted
   adapter glue/instrumentation difference to an explicit reviewed diff and its
   parity tests. Missing evidence fails closed.

Launch only the four pending methods in parallel; retain the completed methods in
accounting/reports and prove their skip path. Keep 500 RPM / 200k reserved TPM
per active method, without lending completed methods' unused shares. The pool
remains bounded by the existing 3,000 / 1.2M policy (2,500 / 1M while static sparse
is genuinely active). Recheck external static-sparse drain/account usage; the
recorded pool value alone is not proof of current account headroom. Unknown new
failures stop according to the existing scope; no script rerun is an automatic
retry. Known-accounted invalids remain failed and proceed only under the already
frozen method rule.

After executable changes, a paid launch needs a **fresh receipt** bound to the new
plan/source/schema, purpose, output root, exact method set, worker/rate settings,
deadline, dollar caps, physical caps, parent evidence and zero new replacements.
Timing has separate explicitly approved call/dollar ceilings and cannot consume
or reset final-test authorization. Preserve cumulative study totals across both
purposes and report the new timing cost separately. An offline preparation creates
no funding receipt. A future explicit funding decision must supply timing caps
after the reuse/gap audit; this plan deliberately invents no approved dollar amount.

## 10. Exact command contracts and release gates

Run from `/Users/vaelone/Desktop/dynamic-multi-agent`. Commands below describe the
implementation acceptance interface. **Only the commands identified as existing
are available now. No commands in this section were launched for this planning
task.** New commands must fail closed until their files and offline gates exist.
Use fresh versioned roots; refuse an existing output instead of overwriting it.

### 10.1 Existing offline regression/deployment commands

```bash
cd /Users/vaelone/Desktop/dynamic-multi-agent
.venv/bin/python -m experiments.parallel_sample_580_offline test
.venv/bin/python -m experiments.parallel_sample_580_offline deployment
```

The existing `deployment` uses local Docker toys with Python networking blocked.
Do not substitute a paid smoke for an offline check. The existing `check`/`status`
paths use the defective broker's write transactions; the implementation must
repair those interfaces before using them for nonintrusive live monitoring.

### 10.2 New offline preparation commands to implement

First freeze membership and audit the parent/evidence; these operations must not
construct providers or load `.env`:

```bash
.venv/bin/python -m experiments.runtime_timing_offline freeze \
  --design docs/standalone_timing_parallel_accuracy_implementation_plan_20261212.md \
  --membership configs/standalone_timing_validation_20261212_v1.json

.venv/bin/python -m experiments.parallel_sample_580_offline audit-parent \
  --parent results/parallel_sample_580_4_workers_20261211_v1 \
  --output results/parallel_controller_repair_20261212_v1/parent_audit

.venv/bin/python -m experiments.runtime_timing_offline inventory \
  --membership configs/standalone_timing_validation_20261212_v1.json \
  --parent results/parallel_sample_580_4_workers_20261211_v1 \
  --output results/runtime_timing_evidence_20261212_v1
```

`freeze` expands the literal membership block and checks its specified algorithm
and hashes; it does not let a model reinterpret the prose or select new IDs.
`audit-parent` exports a verified backup, invariants and reviewed local-stop
dispositions. `inventory` emits the reuse matrix, missing measurement cells,
per-method exact logical/physical call bounds, conservative reservation/cost
proposal and training/setup provenance. None creates a funding decision.

After implementing the broker/instrumentation and adding the test files:

```bash
.venv/bin/python -m experiments.parallel_sample_580_offline test

.venv/bin/python -m experiments.runtime_timing_offline test

.venv/bin/python -m experiments.parallel_sample_580_offline soak \
  --parent-audit results/parallel_controller_repair_20261212_v1/parent_audit \
  --output results/parallel_controller_repair_20261212_v1/soak \
  --processes 6 --workers 4 --seconds 7200 \
  --seed-history-calls 110000 --minimum-new-responses 20000 \
  --concurrent-scoring --fault-matrix full

.venv/bin/python -m experiments.parallel_sample_580_offline deployment
```

The soak command runs until **both** its duration and transition minima pass,
with a bounded failure deadline and saved progress; it must fail if it cannot
finish safely. Use a supervised background process with periodic status, not a
two-hour blocking tool invocation. It audits growth and all section 8 gates.

Prepare the final new source-bound packets only after code stops changing:

```bash
.venv/bin/python -m experiments.runtime_timing_offline prepare \
  --membership configs/standalone_timing_validation_20261212_v1.json \
  --native-bindings results/parallel_sample_580_4_workers_20261211_v1/plan.json \
  --evidence results/runtime_timing_evidence_20261212_v1 \
  --repair-verification results/parallel_controller_repair_20261212_v1/soak \
  --output results/runtime_timing_validation_20261212_v1

.venv/bin/python -m experiments.parallel_sample_580_offline continue-repaired \
  --parent results/parallel_sample_580_4_workers_20261211_v1 \
  --parent-audit results/parallel_controller_repair_20261212_v1/parent_audit \
  --repair-verification results/parallel_controller_repair_20261212_v1/soak \
  --methods dytopo g_designer dysco todycomm --workers 4 \
  --output results/parallel_sample_580_repaired_20261212_v1

.venv/bin/python -m experiments.runtime_timing_offline check \
  --output results/runtime_timing_validation_20261212_v1

.venv/bin/python -m experiments.parallel_sample_580_offline check \
  --output results/parallel_sample_580_repaired_20261212_v1

.venv/bin/python -m experiments.parallel_sample_580_offline replay-pending \
  --output results/parallel_sample_580_repaired_20261212_v1 \
  --report results/parallel_controller_repair_20261212_v1/paid_prefix_replay.json
```

`replay-pending` runs on disposable derivative workspaces with provider creation
forbidden, validates the exact next missing request, and leaves both parent and
prepared packet unchanged. It also proves complete-method skip and zero calls,
reservations, score changes and expenditure changes on completed resume.

### 10.3 Eventual paid timing launch — separate future authorization

Only after the offline inventory and an explicit user-approved timing funding
decision is saved at the path below, implement/run this launch command:

```bash
caffeinate -is .venv/bin/python -u -m experiments.runtime_timing run \
  --output results/runtime_timing_validation_20261212_v1 \
  --funding-decision results/runtime_timing_validation_20261212_v1/funding_decision.json \
  --funding-confirmed \
  --key-file /Users/vaelone/Desktop/dynamic-multi-agent/.env
```

The decision must bind the prepared plan, explicit per-method and total new caps,
historical known/held accounting, method order, zero replacements and expiry.
The command rechecks the source capsule and writes a fresh timing receipt only
after that decision is verified. Python reads **only** `OPENAI_API_KEY` from the
specified `.env` using `dotenv_values`, validates it privately and supplies it to
the clients; no shell `source`, shell key expansion, value printing or copying
`.env` into source/evidence. The child-process environment must not log the key.
The sequential supervisor, its workers and scorers remain under `caffeinate -is`
for the whole job. On stop it drains and does not automatically start the next
method. Do not invoke the internal worker directly to bypass the receipt guard.

Analyze without credentials or new inference:

```bash
.venv/bin/python -m experiments.runtime_timing_offline estimate \
  --output results/runtime_timing_validation_20261212_v1 \
  --target configs/final_test_sample_580.yaml \
  --bootstrap-draws 10000 --bootstrap-seed 20261213 \
  --report results/runtime_timing_validation_20261212_v1/standalone_runtime_estimates.json
```

### 10.4 Eventual remaining-accuracy launch — separate future authorization

After timing drains, the controller gates pass, account headroom is reconfirmed
and the user explicitly authorizes this source-bound continuation:

```bash
caffeinate -is .venv/bin/python -u -m experiments.parallel_sample_580 run \
  --output results/parallel_sample_580_repaired_20261212_v1 \
  --funding-confirmed \
  --key-file /Users/vaelone/Desktop/dynamic-multi-agent/.env
```

Add `--key-file` and purpose-specific launch guards to this CLI. Read the frozen
active-method list from the plan; do not expose a runtime override that expands
membership or starts completed methods. This new operation creates a fresh
continuation receipt with zero additional replacements; it must not require the
old misleading blanket `--confirm-exact-failed-request-replacement` flag.
Python loads the key as above and launches the verified source capsule. Retain
the existing cumulative final caps, historical holds and named old recovery
dispositions. Starting from a different parent/output/worker/model setting needs
a fresh preparation and authorization, never a flag-only bypass.

Monitoring and scoring-only completion commands to implement:

```bash
.venv/bin/python -m experiments.parallel_sample_580_offline status \
  --output results/parallel_sample_580_repaired_20261212_v1

caffeinate -is .venv/bin/python -m experiments.parallel_sample_580_offline score \
  --output results/parallel_sample_580_repaired_20261212_v1

.venv/bin/python -m experiments.parallel_sample_580_offline audit-completion \
  --output results/parallel_sample_580_repaired_20261212_v1 \
  --report results/parallel_sample_580_repaired_20261212_v1/parallel_accuracy_completion.json
```

Status uses read-only snapshots; score uses local isolated evaluation of committed
final outputs with credentials absent and provider access blocked. It cannot
repair an invalid final or generate a missing answer. Infrastructure scoring
failures remain unknown and can resume scoring only. The final audit requires
580 immutable outcomes and scores per method, with the exact 100/100/100/100/100/80
benchmark membership,
reconciled costs/holds/calls, preserved original results, exact keyless no-new-call
resume, and distinct timing reports. Incomplete/unsupported tasks are reported
explicitly instead of being silently removed from denominators.

## 11. Implementation completion criteria

The work is ready for future paid launch only when the new public validation lock
and protocol agree; evidence reuse and additional-call proposals are exported;
all method signatures/checkpoints remain fixed; the large-history two-hour
six-process/four-worker test and crash/drain/replay gates pass; and fresh packets
bind verified sources and all original evidence/accounting. Passing these gates
does not itself authorize inference.

The research workflow is complete only after authorized timing supports labeled
per-benchmark standalone estimates with uncertainty, the four unfinished accuracy
methods each reach 580 committed/scored outcomes, completed methods' accuracy is
unchanged, and measured parallel elapsed is reported separately. If funding,
infrastructure or a frozen method limit prevents completion, report the retained
incomplete states and the blocking condition; do not label the final evaluation
complete or replace its missing/invalid items.
No claim of trained-controller benefit, official-paper reproduction, causal
parallel speedup or precise full-test runtime follows from infrastructure fixtures.
