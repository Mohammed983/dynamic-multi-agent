# Six-method parallel evaluation plan

Prepared December 11, 2026. Design and implementation plan only: this file is
not an executable inference plan, funding receipt, or paid launch. Machine-readable
decisions are in `configs/parallel_sample_580_plan.json`.

## Current four-worker continuation

The user stopped the initial paid sixteen-worker run and requested four workers
per method for the M2 Pro MacBook Pro with 16 GB RAM. The new entry point is
`experiments/run_six_parallel_4_workers.sh`, with the prepared output at
`results/parallel_sample_580_4_workers_20261211_v1/`. The earlier sixteen-worker
plans remain historical; the original design below describes them.

All 276 newly dispatched requests from the stopped batch have committed responses.
The new packet reuses those responses and the earlier paid cache, preserves every
cumulative charge and call ceiling, and creates no additional replacement slots.
It uses six methods concurrently with four question workers each, for 24 total.
RPM/TPM and dollar caps stay fixed. No controller is trained or retuned.

Run:

```bash
bash experiments/run_six_parallel_4_workers.sh --funding-confirmed
```

`caffeinate -is` and Python `.env` loading are included. Ctrl+C is delivered once
through the supervisor; allow in-flight requests to commit before shutdown ends.
The previous output is preserved alongside a hashed SQLite snapshot in the new
packet. The snapshot is verified before the new baseline imports costs, held
charges, physical calls, responses, outcomes, scores and local/tool artifacts.
An ambiguous request or incomplete tool blocks preparation rather than creating
an automatic retry. This scheduling handoff adds no call or budget allowance.

## Implemented continuation runner

The implementation is `src/parallel_eval/`, with the CLI
`experiments.parallel_sample_580` and launch script
`experiments/run_six_parallel.sh`. It uses six supervised processes, sixteen
independent question workers per method, and one SQLite WAL controller with
atomic shared rate, method rate and cumulative budget reservations. The database
keeps durable dispatch/response events, completion hashes, immutable outcomes,
local tool intents and an independently checked event chain. Missing or unresolved
evidence blocks continuation. All old run directories remain read-only.

The prepared continuation lives at `results/parallel_sample_580_20261211_v6/`.
Its native method settings and checkpoint identities are embedded unchanged;
source snapshots, original evidence hashes and runtime package versions are bound
separately. ST-EVO gets a question-local RNG context around only local stochastic
computation, releasing the RNG lock before model requests. Historical responses
replay against their original request hashes. TodyComm's episode snapshots retain
the original execution identity; all new paid calls use the continuation's shared
controller and cumulative ledger.

The controller reserves static sparse's allocation until its complete journal
has drained and aged out of the rolling window. It controls the six new processes;
the existing static-sparse process and unrelated applications are outside this
controller. Its reserved static share is an allowance, not instrumentation of
that old process. The six processes never exceed their own shared pool.

Offline checks can be repeated with:

```bash
.venv/bin/python -m experiments.parallel_sample_580_offline test
.venv/bin/python -m experiments.parallel_sample_580_offline check
.venv/bin/python -m experiments.parallel_sample_580_offline deployment
```

The deployment check needs access to the existing local Docker socket. It executes
only a synthetic add-function probe and public arithmetic toy, with provider
credentials removed and Python networking blocked. No final-task program is
executed during offline verification. The native parity fixtures cover numeric,
option and code tasks using scripted completions and frozen real checkpoints.

Launch from the repository root:

```bash
bash experiments/run_six_parallel.sh --funding-confirmed --confirm-exact-failed-request-replacement
```

The script verifies the prepared packet before running `caffeinate -is`. Python
loads `OPENAI_API_KEY` from the project `.env`. No shell sourcing or key printing
is used. Launch creates a fresh 72-hour final-test receipt that binds this exact
packet, output root, original cumulative caps and named historical replacement
slots. A new failed/ambiguous request stops that method and cannot be retried by
rerunning the script. Other methods drain/continue independently; unsafe returned
usage/model/bounds or a provider 429 stops admission globally. Durable logs live
under `<output>/<method>/run.log`; `status` prints progress and accounting.

The original design and runtime forecast follow. This implementation does not
establish measured paid parallel throughput or accuracy.

## Scope and remaining work

Run DyTopo, ST-EVO, AgentPrune, G-Designer, DySCo, and TodyComm concurrently on
the same locked 580 keys in `configs/final_test_sample_580.yaml`. Static sparse
continues separately. The MLP is outside this six-method batch.

Observed committed outcomes at preparation: DyTopo 0, ST-EVO 416, AgentPrune 0,
G-Designer 0, DySCo 0, TodyComm 387. Remaining question-method evaluations:
580 + 164 + 580 + 580 + 580 + 193 = 2,677. Recount and verify journals immediately
before creating continuation plans; a partial question can contain reusable calls.
Evidence is in `results/evaluation_queue_20261210_18h_v1/`; these are real paid
artifacts, not the similarly named offline fixtures.

Keep all checkpoints, four-agent G-Designer policy, prompts, parsers, decoding,
graphs, rounds, early stopping and hidden-test isolation fixed. DySCo uses the
existing opt-in HumanEval adaptation. Do not tune anything from held-out scores.
Preserve original cohort locks, plans, journal prefixes, outputs and hashes.

## Capacity decision

The user requests 60% of the recorded account capacity. The local dashboard
record in `configs/openai_rate_limits.json` is 5,000 RPM and 2,000,000 TPM:
the new batch ceiling is **3,000 RPM / 1,200,000 reserved TPM**.
The existing 500 RPM / 200,000 reserved TPM is a per-method planning allocation,
not the whole account limit. Six such allocations equal 60% of the account.
This plan uses the recorded account limits; it does not assert a fresh dashboard check.

While static sparse is active, reserve its full 500 RPM / 200,000 TPM outside
the new controller and limit the six paper methods together to **2,500 RPM /
1,000,000 reserved TPM**. Each retains a local ceiling of 500 / 200,000.
Fair shared admission distributes the smaller pool among all six; do not give
each process an independent copy of that pool. Static sparse is left untouched.
After its writer stops, all requests drain, and its final dispatch ages out of
the 60-second window, release that share to the six methods. Unknown in-flight
status prevents release until evidence resolves it. Unrelated account activity
uses the remaining 40%; this batch cannot enforce limits on other programs.

Use one cross-process controller with atomic reservations and durable state.
Admit only when both the global pool and the method allowance permit dispatch.
Reserve a verified conservative prompt-token bound plus the configured maximum
output allowance, including tool follow-ups. Enforce a rolling 60-second actual
dispatch window, retain all in-flight reservations beyond 60 seconds, and keep
completed reservations until their dispatch window expires. Never substitute
mean billed tokens for reservation bounds. Pace each method at >=0.12 seconds
between starts. Use a monotonic wait clock and detect invalid persisted clock state.
Round-robin eligible methods and then eligible questions to avoid starvation.
Wait outside the controller lock; never hold the lock during model calls.

## Implementation work before launch

1. Audit the failed/interrupted journals without constructing providers. DyTopo
   stopped for a missing API key; ST-EVO and AgentPrune have failed-call evidence;
   G-Designer stopped after graph artifacts; DySCo stopped before calls committed;
   TodyComm has an interrupted request. Classify each pending slot and charge
   before continuation. Never delete a journal or silently treat a pending
   dispatch as uncharged. Authorize any exact replacement separately in the
   continuation packet. Stop on a new unsafe failure; do not retry automatically.
2. Implement the shared controller and an adapter at each physical dispatch
   boundary. Existing rate gates are heterogeneous, and several policy validators
   hard-code allocations. Six shell background commands do not provide a shared
   rate limit. Keep method-local gates and add shared admission consistently,
   avoiding deadlock or stale reservations between the gates.
3. Add independent-question concurrency to DyTopo, ST-EVO, AgentPrune and
   TodyComm. Their current final loops are sequential; AgentPrune explicitly
   freezes one question worker and DyTopo freezes a five-second request interval.
   Prepare new scheduling contracts instead of editing old plan hashes. Target
   16 question workers per method, with a fresh client/response state per worker.
   G-Designer and DySCo already have 16-worker final executors; connect those to
   the same controller. Preserve every within-question dependency and barrier.
   Parallelize complete independent questions, not dependent agent stages.
4. Retain one durable writer and budget ledger per method. Workers hand commits
   to a synchronized writer; do not append concurrent writes to the old JSONL
   journals. Make budget reservation atomic across workers. Serialize encoder
   access and code evaluation as required; set tensor CPU threads to one to
   prevent six model runtimes from oversubscribing the Mac. Check RAM before
   increasing workers; this target is not a measured safe memory ceiling.
5. Build additive, source-frozen continuation plans. Bind the old journal head,
   imported response hashes, checkpoints, exact remaining keys, known costs,
   every held charge and original funding references. Preserve paid response
   replay identity across the scheduling change. An import must verify full
   prompt/model/settings identity; no regenerate-on-mismatch behavior. A fresh
   output directory must not reset cost or call allowances. Load the project
   `.env` inside each runner without printing secrets.
6. Launch one supervised six-process batch wrapped in `caffeinate -is`. Keep
   per-method logs plus durable progress, calls/minute, reserved tokens/minute,
   in-flight counts, known cost, held charges and remaining counts. A safe
   method-specific failure stops that method while independent methods continue;
   controller corruption or account-wide accounting/rate failures stop admission
   globally and drain in-flight work. Inspect process state rather than trusting
   the old queue's stale `running` label.

Keep original cumulative method budgets: DyTopo $10, ST-EVO $30, AgentPrune $20,
G-Designer $15, DySCo $30, TodyComm 241,666,666,666 nano-USD. These are ceilings,
not predicted spending or new approval. Already incurred costs and held charges
consume them. A fresh receipt may add only the explicitly enumerated historical
failed-slot replacement attempts to the original physical-attempt ceiling. Concurrent execution does not create a new shared spending budget.
Receipts must cover the expected duration; expiration must stop new dispatch
without discarding in-flight evidence.

## Offline acceptance checks

- Across six synthetic processes, every rolling window obeys the global and
  method RPM/TPM limits; include static-sparse capacity reservation, long-running
  calls, cancelled pre-dispatch leases, oversized requests, crash/restart and
  corrupted/missing controller state. Block network and remove credentials.
- Sequential versus parallel fixtures produce identical per-question prompts,
  graphs, routing, stopping and outputs with keyed scripted responses. Verify
  no global random-state races change any question's sampling seed.
- Reuse actual saved responses without new generation, duplicate commits or
  evaluator execution during replay; exercise partial-question interruption,
  post-response/pre-outcome interruption and completed keyless resume.
- Verify exact 580-key identities and supported-task declarations, isolated
  HumanEval test scoring after commits, checkpoint hashes, cumulative charges,
  deadline enforcement, safe draining and no automatic second replacement.

Only after these pass, prepare concrete fresh native plans and matching launch
receipts. Planning here does not launch inference or regenerate failed items.

## Runtime estimate and evidence

Working estimate after implementing question concurrency and resolving recovery:
**10–18 hours of inference**, with **24–36 hours** as a heavy-round/large-prompt
scenario. Confidence is low; these are scenarios, not a measured parallel ETA or
a guaranteed upper bound. Implementation and recovery preparation time are extra.
Long HumanEval prompts, conservative reservations, serialization, infrastructure
failures or budget/deadline exhaustion can exceed these times or prevent completion.

The saved ST-EVO journal has 5,418 responses over an 8.167-hour dispatch span
(about 11 responses/minute), averaging 6,891 reserved tokens per request versus
1,359 actual billed tokens. Its 164 remaining questions need at most roughly
2,132 nominal calls before partial-call reuse; at the observed average bound,
200,000 reserved TPM gives a token-only floor of about 74 minutes. Current
serial speed instead suggests about 3.2 hours. Later benchmarks may cost more.

TodyComm has 9,295 responses over a 9.519-hour dispatch span (about 16/minute),
averaging 5,235 reserved tokens versus 848 actual billed tokens. Its 193 remaining
questions need at most roughly 4,632 nominal calls before partial-call reuse:
about 121 minutes at its 200,000 reserved TPM ceiling, versus about 4.7 hours at
the historical serial rate. These dispatch spans include local work and waiting;
they are not isolated network-latency measurements.

The main uncertain tails are DyTopo (up to 24,000 nominal calls with early
stopping) and DySCo (up to 45,240 calls). AgentPrune's current queue plan records
7,280 calls; G-Designer records 8,700. Using 6,000 reserved tokens/call as an
explicit unmeasured planning assumption, DyTopo takes 12 token-limited hours
at its full call cap and DySCo takes 22.6; at 8,000 tokens, those become 16 and
30.2 hours. Earlier stopping lowers these substantially. The 10–18-hour working
range assumes earlier stopping reduces the DySCo workload to roughly
17,400–26,100 calls (30–45/question) at 6,000–8,000 reserved tokens/call.
Neither stopping frequency nor token size is measured for the pending all-six
workload, so plan a full day of runway rather than promise an overnight finish.

Tokens, not the nominal 500 RPM, are likely to bind: the observed ST-EVO and
TodyComm bounds allow only about 29 and 38 requests/minute per 200,000-TPM
share. More workers hide latency; they cannot overcome the token ceiling.
Keep local ceilings fixed even as other methods finish; do not silently give
DySCo or DyTopo the entire account share. Revise ETA from committed live
throughput and reserved-token measurements after 15 and 60 minutes without
looking at accuracy or changing method behavior.
