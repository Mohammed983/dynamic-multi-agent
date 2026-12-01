# Running and recovering prepared experiments

Prepared Multi-Arith, SVAMP, MMLU, and HumanEval runs now use the same durable
execution tracking. No agent prompts, benchmark partitions, controller features,
or evaluation rules change. HumanEval generation and isolated evaluation remain
separate.

## Before a live run

Use a newly generated, checked plan and a fresh output prefix. Source fingerprints
include the execution code, so plans made before this implementation must be
regenerated under new names using the existing preparation commands. Never edit
historical plans or approval hashes to make them pass.

Confirm current account/model access, billing and quota using the existing research
workflow. The baseline runner retains its existing Gemini free-access/rate-limit
checks; it does not enforce the dedicated diagnostic runner's approval receipts.
Resume is not permission to bypass those checks. Restarts issue new requests and
consume additional quota; the provider's local session allowance resets with a new
process, so it is not an account-wide remaining-quota ledger.

From the repository root, with the project environment active:

```sh
python -m experiments.run_baseline --prepared-plan results/NEW_PLAN.json --topology ring --output results/NEW_RUN.jsonl
```

Replace the uppercase placeholders with actual fresh plan/run names. This is a
live command when the plan selects Gemini; creating this guide did not execute it.

## Artifacts and guarantees

For `NEW_RUN.jsonl`, the runner produces:

- `NEW_RUN.jsonl`: canonical completed question results; one row per question.
- `NEW_RUN.execution.json`: versioned execution identity, frozen settings, ordered
  item IDs, plan hash, expected call counts, and usage designation.
- `NEW_RUN.calls.jsonl`: durable request starts, usable completions, and failures,
  including partial and abandoned question attempts. HumanEval synthesis is marked.
- `NEW_RUN.progress.jsonl`: sessions, question attempts, failure/commit events, and
  explicit links between restarted attempts.
- `NEW_RUN.lock`: exclusive-writer marker containing the process ID and creation
  time; removed on ordinary exit, exceptions, and keyboard interrupts.

JSONL evidence and results are flushed and fsynced. Starts are written before
backend invocation. A start with no outcome means the request outcome is unknown;
there is no automatic retry. A start can also precede a backend-side rejection, so
attempt counts conservatively describe backend invocations, not verified provider
acceptance. Returned malformed benchmark answers are distinct from request errors.

Journals contain prompts and returned text. Keep them private and review metadata
before sharing. Provider exception messages are not written into failure events.
Existing results under `results/` remain ignored unless explicitly allowlisted.

## Offline inspection

```sh
python -m experiments.inspect_execution results/NEW_RUN.jsonl
```

This reads local artifacts only, without loading credentials or constructing a
provider client. It checks request/attempt pairing, identity, duplicate results,
result commit hashes, and completed-call evidence. It reports:

- Generation completion and per-question `completed`, `not_started`, `failed`, or
  `ambiguous` state. Ambiguous includes interruption before a result was committed.
- Planned, attempted, completed, failed, and unresolved request counts.
- Known input/output/total tokens, including failed/restarted question attempts.
- Attempts with unknown token usage. Known totals are lower bounds when this count
  is nonzero; unknown usage is never substituted with zero.
- Backend invocation elapsed time, including pacing; closed-session wall time;
  unclosed sessions and lock presence. An abruptly terminated session has unknown
  full duration, rather than an invented duration.

This execution report supplements benchmark summaries. Accuracy still uses unique
completed question results; request costs include work that never produced one.
HumanEval still needs its isolated evaluation and benchmark summary commands.
Existing HumanEval journal summaries understand distinct restarted attempts.

Failed-call usage is retained only when the shared journals can attribute it to
that invocation. A backend publishes a fresh response with independent usage, or
updates complete usage in place during its synchronous `generate` call. The
journals snapshot usage before the call, including nested values. An unchanged
response, or a change only to response text/metadata, leaves usage unknown (`null`).
A new response carrying the unchanged old usage object is also ambiguous. Usage
must contain valid nonnegative integer prompt, candidate, and total counts;
optional thinking counts must also be valid. No token estimate or zero is supplied
when that evidence is missing, even for a rejection before provider acceptance.

Identical counts in the same response dictionary cannot establish freshness,
including an equal replacement of its nested usage dictionary. Such backends
must publish a fresh response with independent usage to make those counts
attributable. Backends must not copy historical usage as new evidence; concurrent
calls on one raw backend are outside this observation contract. Successful-call
totals still use the returned completion. Known totals remain lower bounds when
any attempts have unknown usage.

This policy does not rewrite historical artifacts or prove that historical
failure counts were correctly attributed. Existing journals remain readable;
investigate suspect old evidence separately and preserve it. Source changes do
not authorize bypassing frozen execution identities or recovery requirements.

## Controlled continuation and restart

To continue an execution whose earlier questions completed, rerun the same command
with `--resume`:

```sh
python -m experiments.run_baseline --prepared-plan results/NEW_PLAN.json --topology ring --output results/NEW_RUN.jsonl --resume
```

Completed questions are skipped. If all are complete, no provider is initialized
and no credentials are loaded. Identity/plan mismatches and incomplete-question
recovery errors are rejected before credential access.

If inspection lists a failed or ambiguous question, explicitly name every such
question to restart it from its beginning:

```sh
python -m experiments.run_baseline --prepared-plan results/NEW_PLAN.json --topology ring --output results/NEW_RUN.jsonl --resume --restart-item ACTUAL_ITEM_ID
```

Repeat `--restart-item` for each incomplete question ID. The provided set must
exactly match the failed/ambiguous set. Old evidence remains, a new linked attempt
is created, and its costs are added. Completed questions cannot be restarted in
place. There is no mid-question continuation in this milestone.

An ordinary provider error halts execution. Successful earlier calls are retained.
A crash after a complete result write but before its commit event is reconciled
from the result plus complete call evidence; it does not cause another generation.

## Problems that require manual investigation

- **Lock exists:** another process may be writing. Inspect the lock's PID and verify
  that the owning run has stopped. Only after verifying that no writer remains,
  remove the `.lock` file; preserve all other artifacts, inspect, then resume.
  Do not remove a lock merely because the run seems slow or a PID is unfamiliar.
- **Partial final JSONL line:** inspection and resume refuse it. Preserve the entire
  artifact set and investigate the incomplete bytes. Automated evidence repair is
  deliberately unsupported; never delete journals to bypass this check.
- **Mismatched plan/settings/source:** restore the original environment/code for
  that execution, or create a separately reviewed fresh plan/run. Do not edit
  frozen hashes or merge incompatible runs.
- **Legacy outputs:** runs without an execution manifest cannot be resumed by this
  workflow. Keep their original dedicated recovery tools and historical evidence.

## Offline verification and handoff

```sh
python -m pytest tests/test_code_journal.py tests/test_execution.py tests/test_paired_execution.py tests/test_gemini.py -q
python -m pytest tests/test_arithmetic.py tests/test_mmlu.py tests/test_humaneval.py tests/test_paired_collection.py -q
python -m pytest -q
```

Failure-injection tests cover interruption, known/unknown usage, ambiguous starts,
explicit restarts, duplicate/conflicting records, partial lines, writer locks,
completed-result crash windows, and the CLI's skip/rejection behavior. Tests also
cover stale responses, nested in-place usage mutation, attributable failure usage,
and unchanged counts across restarts and fresh-process inspection. Test backends
are fixtures, not benchmark reasoning models. No API calls or container runtime
are needed for these checks. Container integration remains separately opt-in.

Implementation entry points: `src/execution.py` owns reconciliation and recovery,
`src/code_journal.py` supplies the shared journal adapter (retaining its historical
class name), and `experiments/run_baseline.py` integrates them for prepared plans.
`experiments/inspect_execution.py` is the offline report command.
