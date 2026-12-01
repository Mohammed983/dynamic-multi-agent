# Paired experiment collection using snapshots and reliable execution

Status: implemented and verified offline, 2026-11-30. See
[the collection guide](paired_collection.md) for the finalized commands and limits.
The separately authorized live pilot remains a subsequent step. This plan adds offline planning,
branch execution evidence, and genuine edge-utility label collection. It does not
run live experiments or establish that a learned controller improves performance.

## Goal and experimental meaning

Answer a specific question: given the agents' completed reasoning state and a
surrounding communication graph, does adding one directed edge improve final
correctness? Restore exactly the same snapshot for both branches, continue without
and with that edge, evaluate each result offline, and retain all evidence needed
to reproduce the label calculation and audit the requests.

For snapshot S, context graph G, candidate edge e absent from G, and one additional
round, collect two separately generated outcomes (without assuming independent
provider randomness):

- Without branch: continue S with G.
- With branch: continue S with G union {e}.
- Utility: integer correctness(with) minus integer correctness(without), in {-1, 0, 1}.

This is an observed paired outcome, not a noise-free causal label. Repetitions
estimate how consistently an intervention helps under hosted-model randomness.
Utility is conditional on the snapshot, context graph, model, and horizon. It does
not establish usefulness in every graph or justify summing individual edge effects.

The estimand is the difference in expected correctness under the two graphs,
conditional on S and the frozen execution settings. The average signed utility
estimates that difference under a stable sampling regime; three replicates are a
plumbing default, not a precision guarantee. Identical prompts may still produce
different responses in the unaffected agents, so a nonzero pair need not be caused
solely by the changed target inbox. Execute full separate continuations; do not
reuse unaffected responses or share a control branch across candidates in v1.

Keep the current training target explicit: BCE on `utility > 0` estimates positive
paired-outcome frequency, not expected signed utility. For example, under independent
sampling, equal branch correctness probabilities of 0.5 give P(utility > 0)=0.25
and expected utility zero. Preserve signed labels and report mean utility separately.
Changing the learning objective belongs to a subsequent research workstream.

## Existing implementation and integration gaps

Reuse these working interfaces rather than implement a second reasoning engine:

- `src/snapshots.py`: immutable complete-round snapshots, reasoning identity,
  artifact integrity, durable publication, offline restoration.
- `src/runner.py`: capture callbacks and `continue_question`, isolated branches,
  explicit topology changes, backend compatibility, inherited/new usage.
- `src/features.py`: versioned ground-truth-free features from full response history.
- `src/training.py`: `EdgeTrainingExample`, paired utility, grouped train/validation
  checks, and supervised fitting.
- `src/execution.py`: conservative execution reconciliation and explicit restarts.
- `src/code_journal.py`: request starts/outcomes and durable provider evidence.
- `src/experiment_plan.py`: prepared cohort verification and source fingerprints.

The existing paired collector delegates restoration and trace persistence to an
arbitrary closure. IDs alone do not prove the branches share a snapshot or differ
by one edge. Its append function also supplies no duplicate/recovery protocol.
The current journal explicitly rejects continuation: its indexes assume whole
questions beginning at round 1. Existing execution reconciliation assumes one
fixed topology and a whole-question call count. Do not pass branches through these
interfaces unchanged or remove the journal's continuation guard globally.

The working tree already contains snapshot implementation changes. Implement this
plan against those interfaces without overwriting unrelated work. Existing prepared
execution manifests and historical outputs retain their current interpretation.

## First milestone scope and decisions

Implement a complete collection workflow for prepared Multi-Arith, SVAMP, and MMLU
train/validation partitions, initially exercised on one arithmetic benchmark.
Use one snapshot after independent round 1, four agents, exactly one continuation
round, and static context graphs. Keep these defaults explicit in the plan rather
than hard-code them as scientific conclusions.

Accept externally captured snapshots only through an explicit binding/import
step that verifies them against prepared items and the current collection contract.
The normal workflow captures its own source snapshots through durable execution.
Do not import arbitrary legacy result JSON as snapshots. Defer the external import
command until after the normal capture-to-export path works; reject external
snapshots in the first release rather than ship an unverified alternate path.

Initial defaults: one source snapshot per item, three paired replicates per
snapshot/context/edge, at most four sampled directed edges per item, and two context
families: empty and ring with the candidate removed. Canonicalize and deduplicate
identical resulting contexts for each edge. Sample edges with a frozen local seed
without looking at reference answers, correctness, or eventual utility. Record
actual contexts and edge choices, not just the random seed. In v1 use agents 0..3,
no self-loops, the existing ring i -> (i+1) mod 4, and a uniform sample without
replacement from the 12 directed nonself edges. Keep all sampled items regardless
of prefix correctness or agreement. Give cohort, edge, and branch-order selection
separate recorded seeds so changing one algorithm does not silently change others.

The intervention applies only to the next reasoning round. Reject horizons other
than one in schema v1. A longer horizon needs an explicit decision about whether
later graphs remain different or revert to a shared policy, followed by a new
semantics version. This avoids confusing a one-message intervention with a
persistent graph intervention.

Defer HumanEval collection, code synthesis/evaluator integration, dynamic context
controllers, partial-round replay, parallel workers, automatic retries, training
algorithm changes, and paid large-scale studies. Reject unsupported benchmarks
and code snapshots during planning, before provider initialization. Numeric and
option answer evaluation use the existing benchmark adapters.

## 1. Freeze the collection and artifact contracts

Add `src/paired_plan.py` and `src/paired_execution.py`. Use a separate versioned
collection schema; baseline plans do not estimate this workload and must not be
silently reinterpreted as collection plans.

A collection plan must freeze:

- Prepared-data manifest and partition hashes, benchmark, split, ordered item IDs,
  cohort digest, and exact item-to-question binding. Reject test and reserved dev.
- Source snapshot capture round and prefix policy, ordered roles, prompt options,
  model/provider reasoning settings, source digest and relevant semantics versions.
- Candidate selection algorithm/version, seed, explicit selected edges and contexts,
  self-loop policy, replicate count, and one-round intervention semantics.
- Feature names/version/semantics and evaluation semantics/source fingerprint.
- Per-pair branch order, expected request slots, request estimate and output-token
  ceiling; existing access/quota checks still govern actual provider invocation.
- Separate identities for the frozen design and realized snapshot inventory. A
  design can be prepared before generation; once snapshots exist, publish an
  immutable inventory bound to that design. Branch tasks bind both digests.

The inventory stores item/split, prefix execution/attempt identity, snapshot ID,
and whole-artifact digest, with artifact locations supplied by a separate locator map. Snapshot identity excludes incidental
accounting, so also verify whole-artifact integrity and source-attempt linkage.
Never place references, evaluation outcomes, or tests in snapshot metadata.

Define deterministic logical IDs from canonical versioned JSON: design ID,
snapshot inventory ID, pair ID, and branch task ID. A pair identity includes
benchmark/item/split, snapshot ID, context, candidate, replicate, feature semantics,
horizon and design, plus the realized inventory identity. Branch side is part of
task identity. Define canonical JSON bytes once (UTF-8, sorted object keys, sorted
unique edge lists, preserved agent/item order, no NaN/Infinity, no self-hash fields).
Resolve artifact locations through a separate locator map; paths and relocation
must not change design/inventory/pair/task identities. Every physical execution
attempt gets a fresh ID, and every returned continuation retains its unique run ID.
File paths and timestamps must not determine logical pair identity.

Reject duplicate or unknown fields where required, nonfinite numbers, unsupported
versions, duplicate tasks, invalid agents/edges, candidate present in context,
question/split mismatches, or incompatible reasoning descriptors before generation.

Acceptance: identical validated inputs produce identical task manifests offline;
changing a scientific setting changes identity. Planning reads no credentials and
constructs no provider. Freeze fresh prepared prefix plans after implementation
stabilizes: the existing `code_digest()` covers source and experiment scripts, so
adding this plumbing invalidates older prepared plans. Never patch historical
source hashes. Inspection can verify archived evidence without claiming it is
compatible with the current executable; new calls require compatibility checks.

## 2. Capture and bind source snapshots durably

Add a source-capture mode that runs the frozen prefix via `run_question` and the
existing completed-round callback. Use a fresh prepared execution for the prefix;
link its request evidence to the published snapshot and inventory. Concretely,
reuse the baseline prepared-execution contract for an empty-topology, one-round
prefix, with capture integrated through its public lifecycle. Record the collection
design-to-prefix-plan mapping outside the baseline manifest. Do not create a
baseline manifest and then bypass its reconciliation or source validation.

Publish the target-round snapshot before allowing the item to be marked available
for branching. Reconcile crashes between snapshot publication, result publication,
and inventory publication. An existing snapshot with complete matching prefix-call
evidence can be adopted without new generation. An incomplete prefix needs an
explicit whole-prefix restart; never invent a source from partial-round calls.
An orphan snapshot or result lacking required evidence is an inspection problem,
not permission to replay silently. A source is ready only when its snapshot,
committed prefix result, exact A completed request slots, and identity/prompt/text
bindings all verify. A snapshot plus call evidence can repair a missing snapshot
publication event, but cannot substitute for a missing prefix result. Complete
calls with no durable prefix result require explicit whole-prefix restart.

Capture supports `--resume [--restart-item ITEM_ID ...]` with the existing exact
restart-set rule. Inspection must cover prefix state before an inventory exists.
After inventory publication, source attempts are pinned: no recapture or replacement
within that inventory. A replacement source requires a new inventory and branch
identities.

For the initial numeric/option prefix, final voting requires no extra generation.
Save the chosen round only; do not save arbitrary later states and label them as
the planned boundary. Publish the inventory once the entire planned source cohort
is available. Branch execution begins only after that inventory is validated.

Acceptance: capture interruption cannot expose a partial source as ready; each
branch resolves to a valid snapshot and the exact prepared question, split, and
prefix execution evidence.

## 3. Add a continuation-aware journal without breaking baseline runs

Introduce `ContinuationJournalBackend` in `src/code_journal.py`, sharing low-level
append/usage handling where safe. Keep `CodeJournalBackend` and its current guard
compatible. The continuation wrapper delegates the original reasoning descriptor
and preserves current provider access/rate-limit checks.

Before each branch, bind execution, pair, task, attempt, item and snapshot identity,
side, selected graph, starting completed round, and expected slots. Slot zero maps
to agent zero at `completed_round + 1`, never round 1. Validate overflow and exact
completion count. Support only reasoning calls for this milestone and reject code
synthesis rather than misclassify it.

Persist request_started before invocation, and a matching completion or failure
afterward. A start without an outcome remains ambiguous. A result is committable
only with complete matching call evidence. Failure records retain known usage
without copying raw provider exception messages or credentials into artifacts.
Audit existing usage handling for stale `last_response` values: failed calls must
not inherit usage from an earlier successful request. The current Gemini adapter
already clears `last_response` before generation; the wrapper must also behave
correctly for other injected backends, using current-call evidence rather than
assuming that property universally.

Resolve preassigned task/attempt IDs versus `continue_question`'s generated run ID:
journal by task and attempt before calls, then bind the returned run ID on durable
result publication. Do not require advance knowledge of that generated run ID or
change fresh-run identity behavior merely for this integration.

Acceptance: journaled prompts/rounds/agents agree with actual continuation traces;
reasoning descriptor matching still works; whole-question recovery stays unchanged.

## 4. Execute and recover individual branches

Use a new collection execution manifest and reconciler. Reuse proven filesystem
primitives and request semantics, but do not coerce branches into schema-v1
whole-question records with false round counts or topology metadata.

Store an exclusive writer lock, immutable execution manifest, request journal,
progress journal, and durable branch results. Branch states are not_started,
completed, failed, or ambiguous; pair states are pending, partial, ready_to_label,
and labeled, derived from evidence rather than a mutable cache alone. Record
`attempt_started` durably before any branch call. If interrupted before the first
request start, that attempted branch still needs explicit restart; a bare task
with no attempt evidence is the only `not_started` case. Journal write failure
stops execution before any subsequent provider request.

Run each branch from a fresh restore of the same snapshot. Freeze balanced branch
order across pairs to reduce systematic order effects; use a deterministic seeded
schedule and retain actual order/timestamps. Do not claim provider RNG coupling.
A local selection seed cannot guarantee matched hosted-model samples. Keep each
pair adjacent in the frozen schedule, use near-equal with-first/without-first
counts (difference at most one), and retain actual deviations caused by recovery.
Record requested and returned model identifiers when available and execution
sessions/timestamps; matching descriptors cannot guarantee an unchanged hosted
model. Report substantial session gaps and provider drift as limitations.

Recovery rules:

- Skip committed branches with verified result and complete call evidence.
- Execute never-started branches normally; retain a completed sibling when the
  other branch has failed or was interrupted.
- Require explicit `--restart-branch TASK_ID` for exactly the failed/ambiguous set
  before issuing new requests. Restart from the original snapshot, with a new
  linked attempt. Preserve all old calls and costs. The first valid committed
  generation is the canonical branch result. Restarts are allowed only before such
  a result exists; never choose between successful attempts using correctness.
  Scoring failure retries offline scoring on the same result and never authorizes
  generation.
- Halt on ordinary request errors; never automatically retry unknown outcomes.
- Reconcile a durable valid result with missing commit event without generation.
- Completed calls with no durable branch result do not authorize reconstruction or
  replay in v1. Report the branch ambiguous and require explicit restart.
- Preserve and reject partial JSONL lines, conflicting duplicates, invalid hashes,
  foreign identities, missing committed results, or incompatible plans/source.
- Enforce one writer; stale locks require verifying the process has stopped.
  Do not automatically delete a lock merely because it is old.

Inspection, validation, export, and a fully completed resume must initialize no
provider and read no credentials. Operational pacing may change and is recorded
per session, while frozen reasoning settings must match. Restarts consume real
additional requests and never reset an account-wide quota assumption.

Acceptance: interruption at any publication boundary either reconciles safely or
produces an explicit actionable failure; it never silently duplicates a branch.

## 5. Evaluate pairs and export evidence-backed training examples

Add `src/paired_collection.py` for task orchestration, feature derivation, evaluation
and pair assembly. Keep reference-bearing benchmark items in the offline scoring
layer. Pass only snapshot reasoning state and branch graph to the runner/backend.

Extract candidate features once from the source snapshot's complete histories,
using its answer format and option labels. Derive them before branch evaluation;
never use child responses or evaluator answers as feature inputs. Store the exact
feature names, values, version and semantics with their source binding.

The current `FeatureExtractor` receives no context graph: the same snapshot/edge
has identical inputs under empty and ring contexts. Preserve context in evidence
and report results by context; any unchanged trainer pools a declared context
mixture and cannot learn context-specific utility. At round 1, history-dependent
features have their existing unavailable/zero values. Verify this explicitly;
collecting later snapshots or adding graph features requires a new design/schema
where appropriate, not an unannounced extractor change.

Persist each scored outcome with result digest, evaluator identity, boolean
correctness, and evaluation status. Recompute prediction from the final-round
response texts using the bound parser/voter and verify the stored result prediction. Freeze abstention
and tie-breaking semantics; do not introduce an evaluator-specific vote. Bind the
score to the prepared reference through the offline dataset digest, without copying
that reference into runtime artifacts. A request failure or evaluation error produces
no label. A well-formed generation with an invalid final answer is scored using
the existing benchmark rules, while recording invalid-answer status separately.

Publish a pair record only when both selected successful attempts are committed
and scored, share the bound source, and their graphs differ by exactly the candidate
edge. Store both correctness values, utility, context, replicate, features, run and
attempt IDs, and result/evaluation digests. Verify all of these on inspection.
A pair record publication interrupted after a complete write is reconciled, not
appended twice. Explicitly superseding an evaluated result requires a new collection
identity; never silently replace an already labeled branch.

Retain `collect_paired_example` for existing low-level callers, but do not use its
arbitrary closure as the evidence authority. Use `EdgeTrainingExample` as the
training projection of verified pair records. Export a fresh bundle directory
containing `examples.jsonl`, `manifest.json`, and the minimal scored pair evidence
needed for verification. The manifest contains
collection/inventory IDs, source hashes, ordered pair IDs, row count, member hashes,
and export digest. Sort rows by pair ID and serialize deterministically. Write and
fsync all members before publishing a final commit marker with durable no-overwrite
semantics; consumers reject bundles without that marker. Two independent file
renames do not provide atomic data-plus-sidecar publication. Re-exporting identical
evidence to another destination must produce identical bundle bytes, including
the commit marker; exclude export-time timestamps and absolute locators from them.
Resolve source evidence through the separate locator map.
Do not use unchecked `append_example` as the collection database.

Update `experiments/train_controller.py` to support checked exports and validate
the bundle manifest/evidence binding, duplicate pair identities, and train/validation
item disjointness. Define the verification boundary: hashes detect corruption,
not authenticity or scientific validity. Full verification resolves source snapshots,
results, journals, prepared data and evaluator semantics; if those are unavailable,
report a bundle as integrity-checked only and require explicit unchecked training.
Do not set verified provenance merely because a matching sidecar exists. Keep any
legacy unchecked input mode explicit and documented; do not silently describe arbitrary legacy JSONL as verified collection evidence. Record
collection provenance in training reports/checkpoint provenance, with backward
compatibility tests for existing checkpoint loading.

Acceptance: every exported row resolves to two complete runs and reproducible
feature/utility calculations. No test records enter collection or training.

## 6. Provide offline planning, execution and inspection commands

Proposed command surfaces, finalized during contract implementation:

- `python -m experiments.prepare_paired plan --config CONFIG --output DESIGN`
- `python -m experiments.prepare_paired check DESIGN`
- `python -m experiments.run_paired capture --plan DESIGN --output PREFIX`
- `python -m experiments.run_paired capture --plan DESIGN --output PREFIX --resume [--restart-item ITEM_ID ...]`
- `python -m experiments.run_paired collect --plan DESIGN --inventory INVENTORY --output PREFIX`
- `python -m experiments.run_paired collect ... --resume [--restart-branch TASK_ID ...]`
- `python -m experiments.inspect_paired PREFIX`
- `python -m experiments.export_paired PREFIX --output BUNDLE`

Use explicit fresh destinations and keep generated artifacts under ignored
`results/`. Error messages identify the relevant pair/task/attempt and recovery
action. Inspection reports source availability, pair/branch states, failed and
ambiguous requests, duplicate/corrupt evidence, evaluation/export readiness, and
known/unknown usage. Provide machine-readable JSON output for repeatable analysis.

Train and validation designs are separate, bound to their original partitions.
Export may combine validated train/validation collections only after compatibility
and item-disjointness checks; retain all contributing design identities and split
labels. Use benchmark-qualified item IDs and the prepared-data question-group
identity where provided to catch known duplicate questions across partitions.

## 7. Account for costs and report label quality

Let Q be source items, A agents, R prefix rounds, K distinct candidate/context
combinations per item, P paired replicates, and H continuation rounds (one in v1).
With uniform K and one source per item:

- Prefix requests = Q * A * R.
- Branch requests = Q * K * P * 2 * A * H.
- Total nominal generation requests = prefix plus branch requests.

Use an exact sum over manifest tasks when K varies after deduplication. For
example, Q=20, A=4, R=1, four candidates, two distinct contexts per candidate,
P=3, H=1 gives 80 prefix requests and 3,840 branch requests: 3,920 total. This is
an illustrative successful-run estimate, excluding metadata/access checks and
restarts, not authorization to spend that budget.

Track physical usage from request evidence, including abandoned attempts. Count
prefix generation once; do not sum inherited_usage across all child results as
actual collection expenditure. Report inherited/new/combined usage per branch for
audit, and separately sum unique physical calls for collection cost. Unknown usage
remains unknown and known totals are lower bounds. State provider-reported versus
simulated token semantics. A durable request start means dispatch may have happened,
not proof the provider received it: report starts, usable completions, failures and
unresolved starts separately. Do not infer monetary cost without a verified price.

Report counts of positive/neutral/negative labels, both-correct/both-incorrect
neutral cases, invalid answers, complete/incomplete pairs, and outcomes by context,
edge, split and benchmark. Retain repeated outcomes rather than collapsing a noisy
pair into a definitive edge property. Distinguish repeated branch sampling from
independent source snapshots: all replicates here share one prefix per item.
Report completion rates and failure categories by branch side, context, and session;
complete-pair estimates exclude unfinished pairs and may be affected by missingness.
Never resample until a favorable label appears. Any uncertainty calculation
resamples/groups by question rather than treating all edges and replicates as independent questions. Avoid performance significance
claims from the small pilot. The existing classifier merges neutral and harmful
labels; retain signed utilities for later objective changes.

## 8. Offline verification and failure injection

Add focused tests in `tests/test_paired_plan.py`, `tests/test_paired_execution.py`,
and `tests/test_paired_collection.py`, using recording deterministic backends and
local prepared-data fixtures. These are plumbing tests, not reasoning-quality tests.

Required checks:

- Offline plan/check/inspect/export and completed resume make zero provider calls
  and do not load credentials; reject unsupported split/benchmark before access.
- Stable identities, canonical graphs, explicit seeded selection/order, deduplicated
  contexts, correct task estimates, and rejection of every binding mismatch.
- Both branches start from equal source histories; parent and sibling histories
  remain unchanged. Trace graphs differ by exactly e. At the first continuation
  round, only the target agent's peer inbox changes; other prompts match exactly.
- Correct restored round/agent call slots, journal identity and descriptor delegation,
  backend errors with known/unknown usage, and stale-usage isolation.
- Correct +1/0/-1 utility, all four correctness combinations, numeric and MMLU
  scoring, invalid final answers, and evaluator errors producing no example.
- Feature equality against the existing extractor on source history; sentinels for
  reference leakage in prompts, snapshots, controller inputs, and feature records.
- Crash injection before/after request start/outcome, snapshot publication, branch
  result write/commit, pair publication, inventory publication, and export publication.
- Safe result reconciliation, partial pair recovery retaining the completed sibling,
  explicit restart linkage, exact restart-set validation, pre-request attempt crashes,
  deterministic canonical attempt selection, offline scoring retry, duplicate and
  corruption refusal, partial JSONL rejection, lock contention, and no overwrite behavior.
- Physical costs count prefix once and retain failed/restarted calls; unknown usage
  never becomes zero; inherited totals are not charged per pair.
- Deterministic verified export, tamper/duplicate rejection, mixed-schema handling,
  feature compatibility, train/validation separation and checkpoint provenance.
- Context-invariant source features and unavailable round-1 history features;
  identical unaffected prompts without requiring equal stochastic responses.
- Incomplete export bundles are refused; equal evidence yields byte-identical
  bundles at different paths; a self-consistent sidecar alone cannot pass full
  evidence verification.

Run focused paired tests, existing snapshot/execution/backend/training tests, then
the full offline suite. Record actual results in the usage guide; do not reuse
historical test counts as evidence for new code. No live provider or container
execution is needed to complete implementation verification.

## Delivery sequence and acceptance gates

Start with one deterministic two-agent fixture, one source item, one edge, one
context and one replicate through plan -> capture -> interrupted collect -> resume
-> score -> export -> verify. The two-agent case is an internal test fixture; the
production v1 design retains four agents. Expand to the four-agent defaults and all three
benchmark adapters after that vertical path passes. No paid pilot is needed for
any implementation gate.

1. Contracts and offline planner: settle schemas, IDs, intervention semantics,
   inventory binding, defaults, request estimates, and validation fixtures.
2. Source capture: durable prefix-to-snapshot linkage and crash reconciliation.
3. Continuation journal: correct restored-round evidence and unchanged baseline
   behavior. Keep independent from pair assembly for focused verification.
4. Branch execution/recovery: manifests, locks, publication and offline inspection.
5. Pair scoring/export: source features, benchmark evaluation, evidence validation,
   deterministic training projection and provenance-aware loader.
6. CLI/docs/regression: add proposed commands, usage guide and README links;
   document recovery examples and pass the offline suite.
7. Separately authorized live pilot: freeze a small arithmetic train cohort and
   disjoint validation cohort, inspect the exact request estimate, then collect
   and inspect genuine outcomes under current provider access rules.

Implementation is complete at gate 6 when a fresh process can resume an interrupted
fixture collection, preserve both old and new evidence, finish partial pairs, and
export each valid example exactly once without unintended calls. The live pilot
is a subsequent research step, not a prerequisite for claiming plumbing tests pass.

Use the pilot to decide whether to scale: examine nonneutral-label yield,
repeatability, invalid-answer rate, class balance, cost per usable pair, and
question diversity. If positive labels are absent or unstable, investigate context,
task difficulty or sampling before spending on a larger collection. Do not select
questions retrospectively by observed intervention success without declaring a new
selection study. Do not tune on test outcomes.

Controller fitting and final held-out accuracy/communication comparisons follow
collection. Validation BCE or a software provenance flag alone does not establish
benchmark benefit. Edge costs are measured separately from the correctness label;
training a cost-aware objective would be an additional explicit change.


## Implementation handoff

The v1 implementation provides the canonical planner and resolved contracts,
prepared source capture with immutable inventory/features, a dedicated continuation
journal, branch reconciliation/restart, offline scoring, committed deterministic
export bundles, full-evidence training input, checkpoint provenance, and CLIs.
`inspect_paired --archived` reports structural evidence separately from current
executable compatibility. External snapshot imports remain deferred as specified.
The exact CLI configuration and recovery examples are in the usage guide.
No live pilot has been run as part of implementation.

Verification: 34 focused paired tests passed; the full offline suite passed
381 tests with 10 existing container integration tests skipped. No live requests
or container execution were performed. See the usage guide for commands and scope.
