# Agent history snapshots and reasoning restoration

Status: implemented and verified offline, 2026-11-30. See [the snapshot guide](snapshots.md)
for the finalized API and limitations. This document records the implementation
scope. No live inference was performed.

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

## Initial interfaces and constraints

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
  Include thinking budget/level, response modality, candidate count, and tool-call
  behavior where applicable. Represent an omitted provider option explicitly as
  `provider_default`, rather than inventing its effective server value. Match that
  marker on restoration and retain available SDK/API/model revision provenance;
  mutable provider defaults or model aliases limit reproducibility.
- Operational settings in separate provenance metadata, including request pacing,
  rate limits, and recorded quota allowances. Do not store credentials or treat
  recorded access/quota information as current authorization.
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
Use the ordered per-agent histories as the authoritative response data. Validate
trace responses against them, and verify each recorded inbox contains exactly the
prior-round responses selected by that round's edges, in sender-ID order. Round 1
must have empty inboxes and no communication edges. Preserve the configured static
graph separately: its edges cannot be inferred from an independent first round.

Define the canonical identity payload explicitly: schema/semantics versions,
question, ordered roles and response histories (agent ID, round, text, and answer),
prompt/generation descriptors, and recorded communication state projected without
usage/latency fields or derived feature caches. Hash this payload for the snapshot ID. Store usage,
latency, operational settings, source fingerprints, timestamps, and external IDs as
integrity-protected provenance outside that identity. They still round-trip exactly.
Use a separate whole-artifact digest (excluding the digest field itself). Broad
source/config hashes are audit evidence, not automatic compatibility gates: use
explicit semantics versions to reject incompatible implementations without blocking
an otherwise compatible operational-only configuration change.

Distinguish settings that affect reasoning from settings that manage requests.
Question, roles, history, prompt options, model identity, and effective generation
options must match for equivalent restoration. Operational settings such as waiting
between requests or requests-per-minute limits may change without changing those
reasoning inputs. Keep operational provenance outside the reasoning-state identity
and compatibility comparison, while including it in artifact integrity protection.
Classify adapter settings explicitly; a setting that changes prompts, generation
parameters, or response handling must not be exempted as merely operational.

Acceptance: the contract represents numeric, option, and code states losslessly,
including null answers and agents without roles, without embedding credentials or
provider clients.

## 2. Implement durable save and offline load

Expose `capture_snapshot(...)`, `save_snapshot(...)`, and `load_snapshot(...)`.
Capture detached state only after every agent completes a round. Write UTF-8 JSON
with deterministic serialization and integrity validation; use an exclusive,
no-overwrite publication strategy with flushed/fsynced data so interrupted saves
cannot appear as valid snapshots. Preserve any existing destination unchanged.
Specify same-directory temporary-file publication, atomic no-clobber destination
creation, directory fsync where supported, and cleanup of unpublished temporary
files. An interrupted save may leave no destination or a complete valid artifact,
never a partially published destination. Test the chosen filesystem primitives.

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
`restore_snapshot(snapshot)` operation that reconstructs backend-free reasoning
state. A separate continuation entrypoint accepts that state, a caller-supplied
backend, and `additional_rounds`. Require a positive additional-round count.

Expose an opt-in completed-round callback or equivalent public state-stepping API
so callers can capture intermediate and final-round snapshots without rebuilding
state from result JSON. Invoke it after the complete round trace is assembled and
before final voting/synthesis. Callback/save failure stops execution before another
generation; partial rounds are never exposed as completed snapshots. Existing
callers receive unchanged outputs and call counts when capture is unused. Legacy
result files are not automatically importable because they can omit required settings.

Restore independent history lists and preserve all stored fields without creating
a provider client. Construct fresh backend-bound `Agent` objects at continuation,
only after checking the reasoning-relevant fields of its resolved descriptor
against the snapshot. Reject reasoning-setting
or semantics mismatches before generation; do not apply present-day configuration
defaults to missing saved reasoning settings. Allow operational settings to differ
and record their effective continuation values without modifying parent metadata.
For example, increasing the delay between requests must not invalidate restoration.
Apply current access, quota, and rate-limit checks before new requests; saved
operational metadata never overrides current limits or grants authorization.

Continue at `completed_round + 1`, using only completed prior-round messages. Share
the same prompt construction, routing, validation, feature extraction, voting, and
code synthesis paths as fresh runs. Preserve the historical prefix and distinguish
inherited usage from new continuation usage, with explicit combined totals. Do not
charge prior synthesis to reasoning history or replay it as part of restoration;
code continuation performs a new final synthesis and records its new cost.
Version 1 snapshots end before synthesis and contain reasoning usage only. A
snapshot retained from a finished code run still excludes that run's later synthesis;
link the parent execution for that separate cost. Define combined continuation
totals as inherited reasoning plus new reasoning plus new final synthesis, never
as the total cost of all ancestor executions or branches. Keep measured continuation
wall time separate from inherited per-call latency; do not fabricate historical
wall time or include snapshot persistence time as agent inference latency.

Default static continuation to the recorded topology. Permit an explicitly supplied
valid continuation graph/policy as a recorded branch choice, without mutating the
snapshot. Dynamic continuation requires an explicitly supplied compatible controller;
do not serialize controller objects or claim exact policy-state restoration. Stateful
controllers need a separate future state contract. Record parent snapshot ID and
continuation choices in each result, with a distinct child/run identity.
For version 1, accept only controllers declared stateless with respect to prior
selection calls, with recorded configuration/checkpoint identity. Reject unsupported
stateful continuation explicitly. Prompt-equivalence claims apply only when the
continuation chooses the same graph; an intentional graph intervention changes
peer inputs and is a branch, not an equivalent replay.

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
- Accept changed pacing, rate limits, and quota allowances while retaining identical
  next prompts and generation parameters. Verify that operational-only changes do
  not change reasoning-state identity, that continuation metadata records them, and
  that current access/quota checks can still block generation. Conversely, reject
  changed model, temperature, output budget, or prompt settings before generation.
- Check inherited/new/combined usage, original trace prefix, parent identity, and
  unchanged fresh-run outputs. Confirm current prepared recovery retains its rules.
- Test capture at intermediate/final round barriers, callback failure, provider-free
  restoration, explicit provider-default markers, inconsistent inboxes, and a saved
  static graph after round 1. Cover stateless-controller continuation and rejection
  of unsupported stateful controllers. Verify code accounting excludes parent
  synthesis and capture failure prevents later reasoning/synthesis calls.

Run focused agent/runner/routing/backend and snapshot tests, then the full offline
pytest suite. No live provider requests or container execution are required unless
the implementation changes isolated code evaluation, which is outside this scope.

## 5. Document and hand off

Add a short usage guide with an offline save/load/continue example, schema fields,
completed-round boundary, compatibility errors, branching semantics, and usage
accounting. Explain which settings must match and which operational settings may
change, with a pacing-change example. Link it from the README. Show exact proposed
API signatures once the implementation settles and demonstrate that changing current role/config files
does not change restored state. Resolve the public API signatures and schema during
the contract phase, before implementing runner integration; publish the finalized
signatures in the guide.

Keep prepared-run CLI recovery integration as a separate follow-up: a snapshot is
reasoning state, not proof that a request was never issued or a canonical question
result was committed. Future integrations must reconcile execution evidence and
retain existing live-run access controls. Existing source-bound plans may need fresh
generation after code changes; never edit historical hashes to accept new code.

## Completion checklist

- [x] Versioned, validated snapshot contract and stable content identity.
- [x] Durable no-overwrite saving and provider-free loading/restoration.
- [x] Exact question, roles, full histories, prompt and generation settings retained.
- [x] Operational changes allowed and recorded; current access/quota checks retained.
- [x] Shared round-loop continuation with explicit graph/controller handling.
- [x] Prompt-equivalence, branch isolation, failure, and accounting tests pass.
- [x] Fresh execution and prepared recovery behavior remain compatible.
- [x] Offline usage guide and README link explain limits and continuation semantics.

## Implementation verification

Implemented `src/snapshots.py`, completed-round capture and shared-loop continuation
in `src/runner.py`, backend/controller descriptors, and the offline usage guide.
The whole-question journal supports capture but explicitly rejects continuation
before any new call; its round-index accounting requires a separate integration.
Snapshots and branches preserve full reasoning state; code snapshots end before
synthesis, with parent synthesis costs retained only in parent execution evidence.

The full offline suite passed: 347 tests passed, 10 container integration tests
skipped. Coverage includes numeric/option/code prompt equivalence, controller
identity, branch isolation, operational changes, malformed artifacts, concurrent
no-overwrite publication, interrupted saves, and accounting. Existing execution
recovery tests pass without changing its contract. No provider or container calls
were needed.
