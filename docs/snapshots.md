# Save and continue agent reasoning

Snapshots save complete synchronized reasoning rounds. Loading and restoration are
fully offline: they do not construct a provider, load credentials, generate text,
reparse historical answers, or execute code. Continuation requires an explicitly
supplied backend and starts at the next round number.

## Offline example

Run this from the repository root with a fresh output path:

```python
from src.llm_client import DEMO_QUESTION, MockLLM
from src.runner import run_question, continue_question
from src.snapshots import save_snapshot, load_snapshot, restore_snapshot

snapshots = []
run_question(DEMO_QUESTION, MockLLM(), count=4, rounds=2,
             topology="ring", on_round_complete=snapshots.append)
save_snapshot(snapshots[-1], "results/demo.snapshot.json")
state = restore_snapshot(load_snapshot("results/demo.snapshot.json"))
result = continue_question(state, MockLLM(), additional_rounds=1)
assert result["rounds"] == 3
assert result["prediction"] == "6"
```

This mock is an apple-example routing fixture, not a benchmark reasoning model.
The callback receives an immutable snapshot after each completed round, before
final voting or code synthesis. Use a distinct filename for every saved round;
saves never overwrite existing files. Callback failure stops the run before the
next generation or synthesis. Failed partial rounds do not produce snapshots.

## Public interfaces

- `run_question(..., on_round_complete=None, backend_settings=None,
  snapshot_metadata=None)`: existing execution with optional snapshot capture.
  Existing callers retain their result shape and call counts.
- `capture_snapshot(*, question, agents, trace, backend_settings, topology,
  configured_edges, allow_self_loops=False, controller=None, metadata=None)`:
  lower-level capture from complete live state; validates and detaches the state.
- `save_snapshot(snapshot, path)` and `load_snapshot(path)`: durable no-overwrite
  JSON publication and validated offline loading.
- `restore_snapshot(snapshot)`: returns backend-free `RestoredState` with `question`,
  immutable `histories`, and the validated `snapshot`.
- `continue_question(state, backend, additional_rounds, *, topology=None,
  sparse_edges=None, controller=None, on_round_complete=None,
  backend_settings=None)`: accepts restored state or a snapshot; returns a new run
  result with parent identity, a fresh run ID, policy, operational settings, and
  inherited/new/combined usage. Additional rounds must be a positive integer.
- `Snapshot.to_dict()`: detached artifact data for inspection. Changing that data
  does not change the original snapshot. No mutable backend or controller is saved.

The descriptor method `backend.snapshot_descriptor()` returns JSON sections:

```python
{
    "reasoning": {
        "provider": "my-adapter",
        "model": "my-model",
        "simulated": False,
        "generation": {"temperature": "provider_default", "max_output_tokens": 512},
    },
    "operational": {"delay_seconds": 10, "rate_limits": {"rpm": 6}},
    "provenance": {"adapter_revision": "v1"},
}
```

MockLLM and GeminiLLM provide descriptors. Other backends must implement this
method or supply `backend_settings` explicitly to capture and continuation. The
caller is responsible for a complete, truthful explicit descriptor; the framework
can verify model and simulated identity but cannot infer arbitrary backend options.
Use an explicit `provider_default` marker for options delegated to the server.
Never include credentials, access receipts, reference answers, or tests in metadata.

Question text, role strings and ordering, complete histories, prompt options,
model/provider identity, generation settings, and semantics versions are preserved.
The continuation API does not accept question, role, or prompt overrides. Backend
reasoning descriptor changes are rejected before generation. Gemini's descriptor
includes thinking settings, output budget, modality, candidate count, and tool-call
configuration. SDK/API revision is recorded as provenance. Provider defaults and
mutable model aliases can change remotely, so matched inputs do not promise
identical hosted-model outputs.

Operational settings can change. For example, a backend configured with a longer
request delay or lower rate limit can continue the same snapshot; its current
values are recorded in the child result. Timeouts are also operational and can
change whether a request succeeds, without changing its reasoning inputs. Current
backend access/quota/rate checks still apply to each new request. A saved quota
allowance grants no authorization and must never reset a provider's usage counters.

## Branching and controllers

Static continuation defaults to the saved topology, including sparse edges that
were not yet used in independent round 1. Choose an explicit topology to branch:

```python
without_peers = continue_question(state, MockLLM(), 1, topology="empty")
with_edge = continue_question(state, MockLLM(), 1,
                              topology="static_sparse", sparse_edges=[(0, 1)])
```

Each call reconstructs independent agents and history lists. Parent state remains
unchanged. Choosing another graph intentionally changes peer inputs; input
equivalence applies when the same graph is selected.

Dynamic continuation requires an explicit controller declared
`snapshot_stateless = True` with a JSON `snapshot_descriptor()` identifying its
configuration/checkpoint. HeuristicController and MLPController provide this;
MLP identity includes a digest of its weights and its runtime validation guard
remains enforced. Without an explicit topology change, controller identity must
match. To intentionally branch controller policy, supply `topology="dynamic"`
and the new compatible controller. Stateful controllers are unsupported in v1.
Feature extraction uses the restored full round history, never evaluator answers.

## Artifact and accounting contract

Schema 1 stores `state` (question, ordered agents/roles/histories, completed round,
prompt options, backend reasoning descriptor, topology/configured edges, self-loop
policy, controller identity, and complete round traces) and `provenance` (creation
time, backend operational settings/revision, and supplied metadata).

`snapshot_id` is a SHA-256 of canonical reasoning state, excluding usage, latency,
derived feature caches, and provenance. `artifact_sha256` covers the complete
artifact except its own field. Both are validated; the digest detects changes but
does not authenticate the creator. Roles and text are preserved without stripping
whitespace. Unknown schemas/semantics, missing fields, invalid histories/graphs,
inconsistent traces or inboxes, nonfinite values, duplicate JSON keys, and digest
mismatches fail closed. Broad source/config hashes can be stored in metadata for
audit; explicit semantics versions govern implementation compatibility. Bump the
semantics version for incompatible prompt, routing, parsing, or feature changes.

Saving uses a same-directory temporary file, fsynced contents, atomic hard-link
publication without overwrite, and directory fsync where supported. Publication
failure removes the temporary file. A crash can leave an unpublished temporary
file; only the final destination is a snapshot. Filesystems without the required
hard-link primitive report failure rather than fall back to partial writes.
If directory fsync fails after publication, the complete destination may already
exist; inspect it with `load_snapshot` instead of overwriting it.

Snapshots end before synthesis and contain reasoning costs only, even when their
parent code run later completed synthesis. Result token totals and `combined_usage`
mean inherited reasoning + new reasoning + new final synthesis. `inherited_usage`
and `continuation_usage` show the two portions separately; these totals do not sum
all ancestor executions or branches. Parent synthesis belongs to parent execution
evidence. Code continuation performs one new final synthesis and no code execution.
Result `latency` measures this continuation's wall time, including callback time;
`agent_inference_latency` sums historical and new reasoning call durations, excluding
persistence. Neither reconstructs historical execution wall time.

Snapshots contain full problem and response text; save local artifacts under
`results/` (ignored by default). Review them before sharing. Existing result JSON
is not a snapshot: it may omit required generation settings and is not imported.
Prepared-run journals/manifests and recovery rules are unchanged. Capture through
the journal wrapper is supported, but that whole-question wrapper is rejected for
continuation because its call indexes would mislabel resumed rounds. Use a separate
backend and child result; prepared-run continuation integration is a future step.
Snapshots neither authorize new live requests nor resolve ambiguous prior requests.

Offline verification: `python -m pytest tests/test_snapshots.py tests/test_gemini.py -q`.
