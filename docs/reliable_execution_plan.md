# Reliable execution of prepared benchmark plans

Status: implemented and verified offline, 2026-11-23. See
[the execution guide](reliable_execution.md) for usage and limitations. No live
inference was performed. This document records the original implementation scope.

## Goal

Make prepared Multi-Arith, SVAMP, MMLU, and HumanEval experiments auditable and
recoverable without losing evidence of issued requests, silently replaying calls,
or treating unfinished questions as completed results. Preserve existing benchmark
membership, prompts, communication behavior, and evaluation semantics.

This is an experiment-infrastructure workstream. It does not choose controller
architecture, features, learning targets, experiment cohorts, or training budgets.
It does not implement paired edge-label collection or reasoning snapshots.

## Current evidence and gaps

The initial code inspection found:

- `src/experiment_plan.py` validates frozen plans and their provenance.
- `experiments/run_baseline.py` consumes prepared plans and refuses an existing
  output file. It writes results only after an entire question finishes, using
  ordinary append writes. Prepared runs cannot currently resume through this CLI.
- Numeric and option runs do not use the call journal provided for HumanEval.
  Successful requests within an unfinished question can therefore be absent from
  saved results even though they consumed resources.
- `src/code_journal.py` records request starts, completions, and failures for code
  generation, including synthesis. It deliberately refuses journal reuse.
- `src/pilot.py` already supplies flushed, fsynced JSONL appends.
- The Gemini adapter exposes successful usage records and last-response evidence;
  failed requests may have unknown usage.
- Dedicated pilot/diagnostic recovery workflows already exist. Inspect their
  invariants before designing shared recovery; do not rewrite historical artifacts.

These observations are a starting audit, not a claim that all failure paths have
already been examined.

## Phase 1: Finish the execution audit and define the contract

Inspect the shared runner, provider adapter, code journal, dedicated diagnostic
and recovery runners, plan validation, and reporting consumers. Record which
existing pieces can be reused and where schemas must remain compatible.

Define a versioned execution manifest bound to the plan hash, topology, ordered
item IDs, resolved settings, and applicable source/configuration fingerprints.
Include an execution ID and the expected reasoning/synthesis call counts.

Define distinct concepts:

- A request attempt: one provider invocation, including unsuccessful invocations.
- A completed generation: a usable provider response, not necessarily a correct
  answer or valid benchmark answer.
- A completed question: its generation result has been durably committed.
- Evaluation state: separate from generation; HumanEval remains unscored until
  isolated evaluation.

Acceptance: document the artifacts, event schema, status transitions, and recovery
rules before wiring them into execution. Existing frozen-plan fingerprints remain
enforced; source changes may require fresh plans, never edited historical hashes.

## Phase 2: Add shared durable request and progress journaling

Generalize or reuse the provider-neutral journal for every prepared benchmark.
Retain compatibility with existing HumanEval journal consumers, or introduce a
versioned reader with explicit compatibility coverage.

Record:

- Execution, item, attempt, and call IDs; topology; round/agent or synthesis stage.
- A durable start event before calling the provider.
- Completion text and available provider usage on success.
- Failure category, available usage, and elapsed time on failure, without recording
  credentials or raw exception contents that could expose secrets.
- Question start and result-commit events, plus execution completion/failure state.
- UTC timestamps and an explicit simulated/provider-reported usage designation.

Use fsynced event writes and durable result writes. Close provider resources on
normal completion, exceptions, and interrupts. Reject concurrent writers using an
exclusive execution lock with a documented stale-lock recovery procedure.

Acceptance: a failure on a later call preserves every earlier completion and the
failed attempt. All four prepared benchmarks have equivalent generation evidence;
HumanEval synthesis remains identifiable and counted.

## Phase 3: Implement read-only inspection and controlled recovery

Provide an offline inspection command showing completed, failed, not-started, and
ambiguous items, unresolved request starts, known usage, and unknown-usage attempts.

Recovery must first reconcile the manifest, journal, and result records. The
journal is execution evidence; any convenient state file is a rebuildable cache.

Rules:

- Skip durably completed questions after verifying their identity and provenance.
- Never infer that a started request was not issued just because no terminal event
  exists. A process can die after the provider responds but before the write.
- Treat a partial final JSONL line as incomplete evidence. Report it and preserve
  the original bytes; do not silently truncate or discard the file.
- Reject duplicate/conflicting results, mismatched settings, changed plans, and
  incompatible source/configuration fingerprints.
- Do not automatically retry failed or ambiguous requests.
- For the initial implementation, recover at question boundaries: restarting an
  incomplete question is an explicit operator action under a new linked attempt
  ID. Retain all previous attempts and costs. Mid-question replay/resumption is
  outside this milestone.
- Inspect completed results written just before a crash without appending them
  again merely because a later progress event is missing.
- Require the existing applicable live-access/approval checks for new provider
  requests. Inspection must not load credentials or construct a provider client.

Acceptance: resuming skips completed questions; incomplete or ambiguous work
requires an explicit recovery choice. Recovery never overwrites old evidence or
duplicates a canonical completed result.

## Phase 4: Reconcile accounting and expose execution summaries

Derive accounting from request evidence, including abandoned question attempts,
rather than only complete-result rows. Report:

- Planned calls, attempted calls, usable completions, failed calls, and unresolved
  starts, with reconciliation rules for each category.
- Known input/output/total tokens, retaining available provider-specific fields.
- Unknown-usage attempt counts; unknown usage must never become zero usage.
- Request durations separately from execution wall time and pacing.
- Planned/completed/missing question counts and generation/evaluation status.
- Separate simulated estimates and provider-reported consumption.

Preserve existing accuracy summaries over completed results, while linking the
execution summary so costs of incomplete/restarted work remain visible. Do not
mix incompatible executions or imply that a completed subset is the full cohort.

Acceptance: totals reconcile with the journal; repeated attempts contribute costs
but do not inflate benchmark sample counts. HumanEval synthesis counts once per
actual attempt, and evaluation remains a separate step.

## Phase 5: Focused offline verification

Use deterministic injected backends and temporary artifacts; the apple-only mock
must not be presented as a benchmark reasoning model. Cover:

- Successful numeric, option, and code runs, including synthesis accounting.
- Failure after earlier successful calls; truncation with known usage; provider
  failure with unknown usage; and keyboard interruption.
- Unresolved starts and process termination between event/result writes.
- A result committed before its completion event; partial final lines; duplicate
  records; manifest mismatch; and concurrent execution attempts.
- Resume skipping completed questions and explicit linked restarts retaining costs.
- Plan-bound checks and prevention of unintended provider calls during inspection
  or rejected recovery.
- Compatibility with existing benchmark reports and HumanEval journal readers.

Run the relevant existing tests and new failure/recovery tests, then the full
offline suite. Container integration is only needed if isolated evaluation changes.
No live model requests are required for this milestone.

## Phase 6: Documentation and handoff

Add exact commands for fresh execution, inspection, safe continuation, and explicit
restart of an incomplete question. Document artifacts, statuses, unknown usage,
stale locks, plan invalidation after code changes, and HumanEval's evaluation step.
Provide an offline demonstration with expected outputs and a short troubleshooting
guide. Mark historic result files as unchanged.

## Completion checklist

- [x] Shared durable generation evidence across all four prepared benchmarks.
- [x] Versioned, plan-bound execution manifest and exclusive writer protection.
- [x] Explicit failure and ambiguous-request statuses.
- [x] Read-only inspection without provider initialization.
- [x] Controlled recovery with no silent retries or overwritten artifacts.
- [x] Accounting includes incomplete/restarted work and preserves unknown usage.
- [x] Reporting compatibility and focused offline failure tests pass.
- [x] A teammate can execute, inspect, and recover using documented commands.

Suggested ownership: one infrastructure owner can implement this milestone;
the experiment owner supplies frozen plans and makes live-run/recovery decisions.
Controller design and label-collection methodology remain separate workstreams.
