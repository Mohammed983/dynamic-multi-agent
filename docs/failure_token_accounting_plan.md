# Shared failure-token accounting hardening plan

Status: implemented after the planning review. The findings below describe the
pre-implementation working tree, including existing uncommitted changes, rather
than only the committed version. No applicable `AGENTS.md` was found in the
repository or its ancestor directories. Existing work was preserved; no live
requests were made. See the implementation verification below.

## Scope and invariants

Correct attribution of token usage on failed backend invocations in the two
adapters in `src/code_journal.py`. Preserve reliably attributable failed-call
usage; represent unproven usage as JSON `null`. An aggregate of known tokens may
be zero while unknown attempts exist; that does not make those attempts free.

Do not add retries, recovery requests, provider probes, model implementations,
model configuration changes, or changes to prompts, reasoning, controllers,
scoring, or continuation slots. Paired-plan binding is outside this work.
Keep successful-call accounting and current artifact formats compatible.

## Confirmed behavior and affected paths

- `src/code_journal.py::CodeJournalBackend.generate` writes `request_started`
  before invoking the backend and catches `BaseException`. Its failure branch
  reads `last_response.usage` without capturing any pre-call state. A backend
  that succeeds once and then raises while retaining that response causes the
  successful call's tokens to be charged again to the failure. This is a
  confirmed defect in the wrapper, reproducible with an offline fixture; it is
  not evidence that archived Gemini runs have this error.
- `src/code_journal.py::ContinuationJournalBackend.generate` captures a reference
  to `last_response` and accepts usage only when the post-call dictionary is a
  different object. This rejects retained stale state. It also discards genuine
  failed-call usage when a backend updates that dictionary in place, including
  replacing its nested `usage` dictionary. This is a confirmed limitation of
  the guard, with impact conditional on such a backend. The same identity guard
  also controls successful event usage and `model_version`; do not inadvertently
  alter that success path in a failure-only fix.
- `src/gemini_client.py::GeminiLLM.generate` clears `last_response` at entry,
  before credential/access validation, metadata verification, and pacing. A
  request error handled as `GeminiError` publishes a new response with unknown
  usage. A returned response first publishes `usage=None`; `_usage` validates
  counters, then usage is attached and appended to `usage_records` before
  truncation/blocking/empty-text rejection. Thus those failures retain known
  usage, whereas missing/invalid metadata stays unknown. Its current lifecycle
  avoids the stale-state defect in both wrappers. An unexpected exception before
  usage publication also supplies no trustworthy usage. Clearing Gemini state
  is not a provider-neutral guarantee for other backends.
- `src/llm_client.py::LLMBackend` requires only `model`, `simulated`, and
  `generate`; it does not require `last_response`, `usage_records`, or a response
  publication lifecycle. `MockLLM.generate` returns `Completion` without response
  evidence. Keep such backends supported.
- `experiments/run_baseline.py::main` wraps prepared executions and code-answer
  runs with the historical `JournalBackend` alias for `CodeJournalBackend`.
  Prepared arithmetic, MMLU, and HumanEval paths therefore share this failure
  behavior. Calls include reasoning and HumanEval synthesis slots.
- `src/paired_collection.py::capture` uses `CodeJournalBackend` for source-prefix
  calls. `src/paired_execution.py::execute` uses `ContinuationJournalBackend` for
  continuation branches and can reuse one raw backend across multiple branches.
  Fresh wrapper construction does not imply fresh backend response state.
- `src/execution.py::inspect_execution` and
  `src/paired_execution.py::reconcile` use `Completion` counts for successful
  calls, but failure-event `usage` for failures. They count `usage=None` and
  unresolved starts as unknown, and include old attempts after explicit restart.
  Stale usage therefore inflates known totals and suppresses unknown counts.
- `src/humaneval_reporting.py::summarize_records` validates call slots and counts
  failures, but its journal token subtotals cover completed calls. Keep that
  established meaning; do not turn this into a reporting redesign.
- `experiments/gemini_pilot.py::JournalBackend.generate` is a separate legacy,
  Gemini-specific adapter, also consumed by diagnostic/recovery tools. It reads
  raw response state but currently depends on Gemini's entry reset and has its
  own issued-call, fatal-error, and incomplete-call rules. No confirmed stale
  production path was found there with the current Gemini implementation.
  Preserve its behavior and historical artifacts; do not fold it into the two
  shared adapters in this change.

Potential risks, distinct from confirmed defects: malformed response objects can
currently mask an original whole-question error through `.get`; shallow snapshots
cannot detect nested mutation; metadata-only changes can leave stale usage in
place; and equality of token counts cannot prove that a new request did or did
not consume tokens. No historical artifact should be silently corrected from
these risks alone.

## Attribution design

Introduce one private, provider-neutral failure-evidence capture/extraction pair
in `src/code_journal.py`, used by both adapters. Keep the implementation local
unless a real reuse requirement appears. Do not add a required method to
`LLMBackend` or mutate/reset the backend's response from the wrapper.

Define the supported response-publication contract explicitly: during a single,
synchronous `generate` invocation, a backend publishes a current response by
replacing `last_response`, or publishes complete current usage by updating its
`usage` value in place. A backend must not present a copy of historical usage as
new evidence. The wrapper cannot infer provider acceptance or actual consumption
from object identity, elapsed time, or an exception alone. Concurrent invocations
on one raw backend are not supported by this observation contract.

1. Before each backend invocation, retain the prior response identity and an
   independent deep snapshot of its usage value, including nested data. Capture
   before invocation even on a new journal/question/branch wrapper. Distinguish
   missing state from a dictionary with missing/null usage. Keep this observation
   within the existing durable-start/invocation boundary; it must issue no request.
2. On failure, safely inspect post-call state. Absent, null, non-dictionary, or
   unobservable response/usage state yields `None`. A diagnostic observation
   failure must not mask the original exception or prevent the ordinary failure
   event from being written. Do not copy arbitrary provider text/client objects
   merely to observe usage.
3. A newly published response dictionary with complete usage is evidence under
   the publication contract. If it merely carries forward the exact old usage
   object without any usage-content change, treat that as ambiguous and record
   unknown. Freshly published independent usage may have the same numeric counts
   as the preceding call; equality alone must not discard it.
4. For the same response dictionary, accept a complete usage value when its
   contents differ from the deep pre-call snapshot, including nested in-place
   changes or a transition from missing/null to known usage. Changing response
   text, latency, finish reason, or model version alone is insufficient. Replacing
   only the nested usage object with an equal value remains ambiguous under this
   conservative rule and is unknown.
5. An unchanged response/usage value is unknown, even if the backend really
   performed another request with identical token counts. That observation is
   indistinguishable from retained stale state. Backends needing reliable
   attribution in that case must publish fresh independent response evidence
   under the contract. Do not invent a request ID from the journal's `call_id`
   and pretend the backend echoed it. An explicit backend-issued call-generation
   marker could strengthen a future contract, but is not required for this fix.
6. Preserve only complete, valid usage in the existing event shape expected by
   the readers: nonnegative integer `prompt_token_count`,
   `candidates_token_count`, `total_token_count`, and optional
   `thoughts_token_count` (reject booleans as counts). Retain other reported usage
   fields, including cache counters; do not add cache tokens again. Missing or
   invalid required counts yield unknown, never estimates or replacement zeros.
   Preserve the readers' established optional-thinking convention. Do not impose
   Gemini-specific total-breakdown rules on every provider.
7. Return detached usage evidence for serialization. Do not borrow earlier
   `usage_records[-1]`, success `Completion` counts, prompt length, or cumulative
   counters to fill a failure. Do not infer zero for pre-provider rejection.

Both adapters need changes: whole-question failure handling needs the guard, and
continuation failure handling needs mutation-aware observation. Use the same
helper and parameterized tests for both to prevent divergent rules. Leave their
successful branches and metadata publication behavior intact; consolidating all
success handling is outside scope. In particular, success totals remain derived
from returned `Completion`, even when event-level response usage is absent.

## Implementation sequence and preservation requirements

1. Add offline reproductions and shared helper tests before changing failure
   handling. Preserve existing wrapper constructors, `JournalBackend` alias,
   descriptors, delegated `usage_records`, close behavior, and slot validation.
2. Add the observation helper and route only the two failure branches through
   it. Keep catching/re-raising the original `BaseException` with its traceback.
   Each authorized invocation still has one durable start, one failure outcome
   when writable, and one backend call. Preserve credential checks before journal
   writes, sanitized `error_type`, prompts/identities, index progression, and
   current timing keys (`latency` versus `elapsed_seconds`).
3. Verify reconciliation without changing its successful accounting, restart
   policy, commit validation, schema versions, or request pairing. No artifact
   migration is needed: existing failure `usage` dictionaries and `null` remain
   readable. Never rewrite historical journals, manifests, or frozen hashes.
   Existing ambiguous historical usage cannot be repaired without external proof.
4. Update the tests and documentation below. Source fingerprinting in
   `src/experiment_plan.py::code_digest` includes source Python files;
   preserve existing identity checks. Use fresh test plans for changed source,
   and document that old executions retain their original environment/recovery
   requirements. Do not weaken validation to make old plans resume under new code.

## Focused offline tests

Add `tests/test_code_journal.py` for a shared parameterized failure matrix over
both adapters, with deterministic scripted backends and JSONL assertions:

- Success followed by failure on the same raw backend: retained prior response
  and usage become unknown on failure; the success remains unchanged. Repeat
  across question boundaries and newly constructed continuation wrappers.
- No `last_response` attribute; `None`; empty/missing usage; non-dictionary state;
  unchanged dictionary; response cleared by the failed call: all unknown.
- Same dictionary with complete changed usage, nested usage dictionary mutated
  in place, and previously null usage populated: preserve current failed usage.
  Use a deep snapshot assertion to catch aliasing mistakes.
- Same dictionary with only text/latency/model metadata changed: unknown. Equal
  nested usage replacement remains unknown. New response reusing unchanged old
  usage object is unknown. Fresh independent response/usage with identical
  numeric counts is retained under the publication contract.
- New response with attributable complete failed usage: retain it. Missing,
  partial, negative, boolean, or otherwise invalid required counters: unknown;
  never a synthesized zero dictionary. Explicitly reported valid zero usage is
  retained only when attributable. Verify output includes thinking once and
  excludes double-counted cache through the existing readers.
- `RuntimeError` and `KeyboardInterrupt`: original exception escapes, no raw
  exception message/credential enters evidence, exactly one invocation per start,
  and durable starts/outcomes remain paired. Subsequent backend mutation cannot
  change already written evidence. Observation failures must preserve the
  original failure and unknown usage.
- Success regressions: returned `Completion`, successful event fields/counts,
  model version behavior, stage/agent/round assignments, and continuation
  completion/overflow validation stay unchanged.

Existing coverage to extend, with specific gaps:

- `tests/test_execution.py::test_failed_attempt_retained_on_explicit_restart`
  covers known/unknown failure totals and explicit recovery. Its `Backend`
  currently preloads `last_response` in `__init__`, even for the known-failure
  case. Change that fixture to publish known usage inside the failing `generate`
  invocation; retain a separate preloaded-state test expecting unknown. Do not
  weaken the fix to preserve this fixture's false attribution.
- `tests/test_execution.py::test_complete_and_resume_without_duplicate_results`
  verifies success counts from `Completion`, independently of response evidence.
  Extend restart coverage with a successful call followed by a stale failure,
  inspect after closing, construct a new execution/backend with explicit
  `restart_items`, and inspect again. Old failed attempts must remain unknown;
  successful and known-failure usage must each be counted exactly once. Include
  fresh-process offline inspection, plus unresolved-start accounting from
  `test_unresolved_start_and_commit_before_progress_crash`.
- `tests/test_paired_execution.py::test_failure_does_not_inherit_stale_usage`
  currently exercises a preloaded unchanged dictionary only. Add mutation and
  attributable-failure cases through the shared matrix, retaining its slot tests.
- `tests/test_paired_collection.py::test_partial_pair_restart_retains_completed_sibling`
  covers unknown failure and explicit branch restart, but the fixture never
  publishes usage. Extend with known and stale failed-call evidence, check
  `reconcile`/`inspect` before and after restart, preserve completed sibling bytes,
  and assert prefix cost is counted once. Retain
  `test_fresh_process_partial_resume` and `test_request_boundary_interruptions`.
- `tests/test_humaneval.py::test_journal_failure_is_durable_and_never_retried`
  verifies durable/sanitized evidence but has no preceding response. Retain it
  and cover a failed synthesis slot after successful reasoning calls.
- `tests/test_gemini.py` already covers provider counts, retained usage for
  blocked/truncated/empty text, invalid metadata, access rejection, and no retry
  with a mocked SDK. Add same-instance success-then-request-error,
  success-then-access/metadata-verification rejection, and success-then-invalid
  response usage cases through both adapters (explicitly invalidate the cached
  `model_metadata` in the metadata-verification failure fixture). Assert current null/known usage
  and SDK call counts; no real client network requests. Verify both known-failure
  adapters retain Gemini usage before its post-response validation raises.

## Regression checks and acceptance criteria

For the eventual implementation, run in the repository's existing environment:

```sh
python -m pytest tests/test_code_journal.py tests/test_execution.py tests/test_paired_execution.py tests/test_gemini.py -q
python -m pytest tests/test_arithmetic.py tests/test_mmlu.py tests/test_humaneval.py tests/test_paired_collection.py tests/test_snapshots.py tests/test_gemini_pilot.py tests/test_diagnostic_recovery.py -q
python -m pytest -q
```

These were the planned checks; implementation results are recorded below. Keep tests
offline with fixture backends/mock SDKs; do not run live baseline, pilot, recovery,
or provider smoke commands. Container integration remains opt-in.

Acceptance requires all of the following:

- Both adapters follow identical failure-attribution rules, reject retained stale
  usage, handle nested mutation, retain reliable current-call usage, and use
  `null` whenever attribution or required counters are unproven.
- Success totals and artifacts remain compatible; failure evidence retains its
  existing shape. Known totals and unknown counts remain correct across explicit
  restarts and offline inspection in another process, without duplicate charges.
- Starts remain durable before generation; unresolved starts remain unknown;
  original exceptions propagate; recovery remains explicit; no extra requests,
  retries, controller changes, or reasoning changes are introduced.
- Existing artifacts are readable without rewriting evidence or bypassing source
  identity checks. Existing uncommitted work remains intact.
- Update `docs/reliable_execution.md` to explain current-call publication,
  unknown usage, known totals as lower bounds, and historical evidence limits.
  Update the accounting paragraph in `docs/paired_collection.md` to state the
  same failure policy for prefix and continuation costs, including in-place
  mutation and identical-count ambiguity. Add a concise pointer near execution
  accounting in `README.md` if needed, and document the private helper's contract
  in `src/code_journal.py`. Do not broaden existing implementation plans or add
  unrelated model or paired-plan work.

## Implementation verification

Both failure branches now share `_capture_response_usage` and
`_failed_call_usage` in `src/code_journal.py`. The observation copies JSON usage
only and retains response identity even when usage cannot be serialized, so the
continuation adapter's successful-call metadata policy remains intact. Failed
observations and invalid counts become unknown without masking backend errors.
Neither provider implementations nor accounting readers needed changes.

`tests/test_code_journal.py` covers the shared attribution matrix, exception
preservation, failed synthesis, and successful-call compatibility. Extended
execution tests verify exact known/unknown accounting before and after explicit
restart and fresh-process inspection. Extended collection tests cover stale,
fresh, and in-place failure usage while preserving completed siblings and counting
prefix costs once. Gemini tests use the existing mocked SDK for same-instance
success followed by access, metadata, request, usage, and content failures.

The focused final checks passed (170 tests), as did the broader regression set
(217 tests). The final full offline suite passed: 510 tests passed and 10 opt-in
container tests skipped. `git diff --check` passed. No live provider calls, model
changes, retries, or historical artifact migrations were introduced.
