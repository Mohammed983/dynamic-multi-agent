# Agent history snapshots and reasoning restoration

Status: proposed. This document plans implementation; no snapshot API or live
inference is introduced by this change.

## Goal and scope

Provide one versioned, provider-neutral way to save completed agent histories and
restore them for further reasoning. A restored run must retain the exact question,
agent IDs and ordering, role names and instructions, response histories, prompt
settings, and resolved generation settings. Verify equivalence before any new
generation. Hosted-model output equality is not guaranteed, even when inputs match.

Use completed synchronized rounds as the initial save boundary. Saving after the
final reasoning round is supported, with continuation beginning at the next round.
Partial-round recovery, controller design/training, edge-label collection, provider
session serialization, and automatic retry of interrupted requests are out of scope.

## Existing interfaces and constraints

- `src/agents.py` stores `Agent.history` as ordered `Response` values. Prompts use
  the most recent own response, while the complete history must survive restoration.
- `src/runner.py` owns the question, agent construction, round histories, prior-round
  messages, topology, and optional controller. Its round barrier is the save point.
- `src/llm_client.py` exposes model identity and generation, but no portable resolved
  settings descriptor. Backend objects must not be serialized.
- `src/roles.py` defines ordered role assignments; preserve stored strings exactly
  rather than reload or normalize a potentially changed role file.
- `src/training.py` refers to snapshot IDs and assumes a restoring rollout closure,
  but does not supply a standard snapshot implementation.
- Prepared execution recovery currently skips completed questions or explicitly
  restarts incomplete ones. Snapshot continuation must not silently change those
  rules or rewrite their journals, manifests, results, or historical fingerprints.

## 1. Define the snapshot contract

Add `src/snapshots.py` with typed snapshot records and explicit JSON conversion.
Document schema version 1 before wiring it into the runner. Store:

- Exact question/scaffold and optional opaque item/experiment identifiers; exclude
  reference answers, tests, and evaluator-only metadata.
- Ordered agent IDs, per-agent role or explicit null, and all response fields:
  agent ID, round, text, parsed answer, input/output tokens, and latency.
- Completed round number, answer format, prompt style, and option labels.
- Resolved backend/provider identity, model, simulated designation, and every
  effective generation option supported by the adapter, including temperature and
  output budget. Audit defaults and wrappers so omitted options cannot silently
  change continuation behavior. Unsupported backends require an explicit descriptor.
- Per-round graph/message records sufficient to audit the saved prefix, plus static
  topology settings and self-loop policy. Derive the next inbox from the final
  completed responses and the explicitly selected continuation graph.
- Prompt/response semantics version, source/configuration provenance where available,
  creation metadata, and a stable snapshot ID from canonical state content. Keep
  incidental timestamps outside the identity calculation.

Validate types, supported versions, unique contiguous agent IDs, role assignments,
equal history lengths, round numbering, response ownership, finite nonnegative
usage/latency values, graph validity, and agreement between redundant round and
agent records. Reuse current prompt compatibility checks, including code restrictions.
Reject incomplete, inconsistent, or unsupported snapshots with actionable errors.
Treat response text as opaque data; do not regenerate or reparse historical answers.

Acceptance: the contract represents numeric, option, and code states losslessly,
including null answers and agents without roles, without embedding credentials or
provider clients.

## 2. Implement durable save and offline load

Expose `capture_snapshot(...)`, `save_snapshot(...)`, and `load_snapshot(...)`.
Capture detached state only after every agent completes a round. Write UTF-8 JSON
with deterministic serialization and integrity validation; use an exclusive,
no-overwrite publication strategy with flushed/fsynced data so interrupted saves
cannot appear as valid snapshots. Preserve any existing destination unchanged.

Loading validates schema, integrity, and compatibility without constructing a
provider, reading credentials, or issuing inference. Reject unknown versions rather
than guessing a migration. Document that the integrity digest detects changes but
does not authenticate the artifact. Snapshot files contain full problem/response
text and should follow the repository's local-artifact defaults.

Acceptance: round-trip state equality; corrupt, truncated, mismatched, and duplicate
destination cases fail without modifying valid artifacts.

## 3. Restore agents and continue through the shared engine

Extract the runner's initialization and completed-round loop into reusable state
operations while preserving `run_question(...)` behavior. Add an explicit
`restore_snapshot(snapshot, backend, ...)` operation and a continuation entrypoint
with `additional_rounds` semantics. Require a positive additional-round count.

Restore fresh `Agent` objects and independent history lists, preserving all stored
fields. Bind the caller-supplied backend only after checking its resolved descriptor
against the snapshot. Reject settings or semantics mismatches before generation;
do not apply present-day configuration defaults to missing saved settings.

Continue at `completed_round + 1`, using only completed prior-round messages. Share
the same prompt construction, routing, validation, feature extraction, voting, and
code synthesis paths as fresh runs. Preserve the historical prefix and distinguish
inherited usage from new continuation usage, with explicit combined totals. Do not
charge prior synthesis to reasoning history or replay it as part of restoration;
code continuation performs a new final synthesis and records its new cost.

Default static continuation to the recorded topology. Permit an explicitly supplied
valid continuation graph/policy as a recorded branch choice, without mutating the
snapshot. Dynamic continuation requires an explicitly supplied compatible controller;
do not serialize controller objects or claim exact policy-state restoration. Stateful
controllers need a separate future state contract. Record parent snapshot ID and
continuation choices in each result, with a distinct child/run identity.

Acceptance: multiple branches from one snapshot cannot change each other's state
or the parent; restoration alone makes zero generation calls.

## 4. Verify restored inputs and continuation behavior offline

Add focused tests (for example `tests/test_snapshots.py`) using deterministic,
recording backends that support varied questions and responses. Do not use the
apple-only mock as evidence of benchmark reasoning quality.

- Round-trip exact question text, ordered roles/instructions, every response field,
  prompt options, and resolved backend settings, including Unicode and multiline
  code scaffolds with significant whitespace.
- Compare uninterrupted execution with save/load/continue at the same round barrier:
  assert byte-identical next prompts for every agent, identical peer ordering and
  next round numbers, and equivalent subsequent deterministic responses/results.
  Exclude measured wall-clock times from deterministic equality assertions.
- Exercise numeric, four/five-option, concise-option, code, absent-role, empty-graph,
  ring, and explicit branch-graph cases. Check code synthesis happens only when
  requested by execution, never by save/load/restore.
- Verify full histories survive even though current prompts use only the last own
  response; independent branches and in-memory capture must not alias mutable lists.
- Reject changed question expectations, role/settings mismatches, unsupported schema
  or semantics versions, malformed histories, invalid graphs, and tampered/truncated
  files before any backend call. Test no-overwrite and interrupted-write behavior.
- Check inherited/new/combined usage, original trace prefix, parent identity, and
  unchanged fresh-run outputs. Confirm current prepared recovery retains its rules.

Run focused agent/runner/routing/backend and snapshot tests, then the full offline
pytest suite. No live provider requests or container execution are required unless
the implementation changes isolated code evaluation, which is outside this scope.

## 5. Document and hand off

Add a short usage guide with an offline save/load/continue example, schema fields,
completed-round boundary, compatibility errors, branching semantics, and usage
accounting. Link it from the README. Show exact proposed API signatures once the
implementation settles and demonstrate that changing current role/config files
does not change restored state.

Keep prepared-run CLI recovery integration as a separate follow-up: a snapshot is
reasoning state, not proof that a request was never issued or a canonical question
result was committed. Future integrations must reconcile execution evidence and
retain existing live-run access controls. Existing source-bound plans may need fresh
generation after code changes; never edit historical hashes to accept new code.

## Completion checklist

- [ ] Versioned, validated snapshot contract and stable content identity.
- [ ] Durable no-overwrite saving and provider-free loading/restoration.
- [ ] Exact question, roles, full histories, prompt and generation settings retained.
- [ ] Shared round-loop continuation with explicit graph/controller handling.
- [ ] Prompt-equivalence, branch isolation, failure, and accounting tests pass.
- [ ] Fresh execution and prepared recovery behavior remain compatible.
- [ ] Offline usage guide and README link explain limits and continuation semantics.
