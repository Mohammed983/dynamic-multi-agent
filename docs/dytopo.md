# DyTopo controlled comparison

DyTopo is implemented as a separate worker/manager protocol, under `src/methods/dytopo/`. It is a **paper-grounded adaptation**, not a verified reproduction of official code. No authenticated author repository was found during the research recorded in [the implementation plan](dytopo_implementation_plan.md). The reviewed third-party repository is not used as an official oracle or imported dependency.

The default profile preserves the 282 saved validation questions and two existing smoke keys per benchmark. It uses three math workers (ProblemParser, Solver, Verifier), four HumanEval workers (Developer, Researcher, Tester, Designer), and one separate Manager. All generative stages use `gpt-4o-mini-2024-07-18`, temperature 1, maximum 2,048 output tokens, a 60-second timeout and five-second request interval. The default cap is ten rounds, the horizon in the paper's Appendix Table 7, with manager early stopping. The 282-question nominal ceiling is 11,600 calls; the 12-item smoke ceiling is 500. Retries consume these ceilings as well.

At each round every worker reads its original public task, manager goal and frozen local memory. One JSON output contains public/private text and need/offer descriptors. The local pinned MiniLM encoder produces vectors; `cosine(query_consumer, key_provider) > 0.3` selects provider-to-consumer edges, capped at three incoming edges per recipient. Stable integer IDs break ties. Private messages enter the following round's memory in recipient similarity order. Manager public aggregation uses a deterministic topological order or minimum restricted in-degree order for cycles. Cycles do not remove edges or introduce within-round worker dependencies.

Private role-addressed entries are serialized as one sender payload; a named target never overrides selected edges. Every worker retains its own public contribution and cumulative routed private contributions. The Manager sees worker public outputs, not their private payloads. Manager guidance can summarize public information for the next round. A terminal graph is recorded even when its deliveries are unused.

The final output comes only from the terminal Solver `answer` (numeric/options) or Developer `answer` (one indented Python body continuation). No voting, earlier-round fallback, hidden-test selection or extra synthesis call occurs. Invalid envelopes stop the study with a committed invalid outcome; malformed responses never become empty substitute messages. Numeric/options payloads must contain only the answer. Unknown fields, duplicate JSON keys, string booleans and missing/empty descriptors are rejected.

## Support and adaptations

HumanEval overlaps the paper's task family; our custom 32-item validation split, continuation format, no generated-code execution during reasoning, and Developer selection are adaptations. Tester outputs are verbal public-test analysis, never evidence that tests ran. The frozen isolated evaluator checks the final program offline after commitment.

GSM8K, Multi-Arith and SVAMP use transferred math roles. AQUA-RAT and MMLU additionally adapt those roles to five- and four-choice outputs. These five benchmarks are unvalidated transfers, not authenticated upstream support. Their existing exact-match/option evaluators and split provenance remain unchanged. APPS, MATH-500 and Omni-MATH are not part of this cohort or CLI.

Other declared choices include a fixed initial goal (no paid initialization call), full original-task retention, persistent memories, recipient-based top-three capping, strict JSON-object API requests, and hard context/descriptor limits instead of silent truncation. The paper's temperature 0.3, 3,000–5,000 output tokens, and other LLM backbones are not implemented as a claimed reproduction profile. `early_stop: false` creates a separately hashed forced-round experiment; every configuration change requires a fresh plan.

## Offline setup and verification

From the repository root:

Use the repository's isolated `.venv` with system-site packages disabled for
the optional encoder stack. Inspect `.venv/pyvenv.cfg` before installation;
record resolved package versions in each fresh plan. Do not install this stack
into the system Python. The December 1 readiness check found the exact pinned
snapshot and required packages already present, so no provisioning was needed.

```sh
.venv/bin/python -m pip install -r requirements-dytopo.txt
.venv/bin/python -m experiments.dytopo fetch-encoder
.venv/bin/python -m experiments.dytopo check-encoder
.venv/bin/python -m pytest -q tests/test_dytopo_routing.py tests/test_dytopo_protocol.py tests/test_dytopo_execution.py tests/test_dytopo_parity.py --basetemp=/private/tmp/dytopo-tests
```

`fetch-encoder` explicitly downloads only pinned artifacts into `data/published/dytopo/`. It does not call any inference API. All other encoder operations are local-only and reject changed/missing artifacts. The Apache-2.0 MiniLM snapshot is pinned at `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`; [the publisher's model metadata](https://huggingface.co/api/models/sentence-transformers/all-MiniLM-L6-v2) and immutable artifact identities are recorded in `configs/dytopo_encoder.json`. The weights are SHA-256 verified; small files use their published Git blob hashes. CPU float32, 384 dimensions and a 256-token descriptor limit are fixed. No remote embedding service is used. Dependency pins are optional; preparation records installed encoder/tokenizer/provider versions, and execution rejects changes. Install dependencies before preparing a live plan.

Prepare a new immutable plan with a proposed total budget, then check it. This creates no provider, loads no model, and grants no spending authorization:

```sh
.venv/bin/python -m experiments.dytopo prepare --output results/dytopo_v1/plan --budget-usd 10.00
.venv/bin/python -m experiments.dytopo check --plan results/dytopo_v1/plan
```

The example budget is a user-chosen ceiling, not a prediction of full-study cost. Each expanded prompt is conservatively reserved at uncached rates before dispatch. The shared POC's historical $1 authorization cannot authorize DyTopo. Questions/references/prompts are copied byte-for-byte into the new plan's `cohort/` directory; only allowlisted public fields reach runtime. Source bindings cover DyTopo and its executable shared dependencies, excluding unrelated method code that may be developed concurrently.

## Future funded execution

No live generation was performed during implementation. Once funding, pricing, model availability and the isolated HumanEval evaluator have been reviewed, the CLI supports explicit plan-bound authorization:

```sh
.venv/bin/python -m experiments.dytopo authorize --plan results/dytopo_v1/plan --output results/dytopo_v1/smoke_approval.json --funding-confirmed
.venv/bin/python -m experiments.dytopo run --plan results/dytopo_v1/plan --output results/dytopo_v1/run --authorization-file results/dytopo_v1/smoke_approval.json
.venv/bin/python -m experiments.dytopo score --plan results/dytopo_v1/plan --output results/dytopo_v1/run
.venv/bin/python -m experiments.dytopo report results/dytopo_v1/run
```

The run reads `OPENAI_API_KEY` from the environment; it does not implicitly load credentials or switch endpoints. HumanEval preflight runs before provider construction if code items remain. `authorize` creates an ignored local receipt; it does not make API calls. Current saved rates are frozen accounting data, not a guarantee of future pricing. Recheck rates before planning/authorization. An unavailable model blocks the profile rather than permitting substitution.

Remaining-stage authorization requires all 12 smoke keys scored, no protocol-invalid rounds accepted, at most one invalid final output, no unknown usage or token-bound violations, and explicit review through the following commands:

```sh
.venv/bin/python -m experiments.dytopo authorize --plan results/dytopo_v1/plan --output results/dytopo_v1/remaining_approval.json --funding-confirmed --stage remaining --run-output results/dytopo_v1/run
.venv/bin/python -m experiments.dytopo run --plan results/dytopo_v1/plan --output results/dytopo_v1/run --authorization-file results/dytopo_v1/remaining_approval.json --stage remaining --resume
```

Compatible smoke outputs are reused. If the stochastic smoke consumes no private edge, the report flags that and the offline trace fixtures remain the mechanics evidence; no extra live samples are added automatically. The small smoke gate is not an accuracy claim.

## Evidence, accounting and recovery

For the separately scoped minimum development coverage, use
`experiments.dytopo_validation`. Its `scope.json` binds the exact previously
unattempted keys, launcher hash, prior journal/result hashes and combined budget
exposure. `configs/dytopo_validation.json` retains the selection lock. This
launcher never resumes or changes the interrupted historical run; it retains
all prior holds and rejects unresolved physical sends. Current sources require
a fresh plan and results stay labeled by their own source identity. Its
`run --output ... --funding-confirmed` executes only the frozen supplemental
keys, and a completed invocation returns without constructing a provider.

The shared `src/method_execution.py::Ledger` records reservations, actual dispatches, complete role-preserving requests, complete responses, usage and failed attempts in a hash chain. DyTopo's Caller maps each item/round/agent/stage to a stable slot. Provider JSON enforcement is opt-in through `OpenAILLM.generate_messages`; the historical `generate(prompt)` request remains byte-for-byte equivalent in SDK tests.

Local embedding artifacts, full round commits and final results are published exclusively and atomically, with plan/input/output bindings. Records retain embeddings, scores, edge direction, ordering, manager decisions and memory hashes. Local encoder batches/texts/time are reported separately from API calls. Scores bind to committed results and the frozen evaluator. Reports show per-benchmark intended/completed denominators, invalid statuses, stop reasons, rounds, induced edges, physical calls, cached/input/output tokens, known cost and unresolved reservations. Missing results remain in intended-cohort denominators; provisional flags identify incomplete comparisons. There is no pooled six-benchmark headline accuracy.

`compare RUN --baseline-output HISTORICAL_POC_RUN` reports item-level paired correctness and discordant counts against the same saved cohort. It does not reuse baseline completions for generation or make independence claims about duplicate groups.

`run --resume` replays committed paid stages and saved local embeddings, validates each round commit and dispatches only missing stages. An exclusive writer lock prevents concurrent writers. A crash after a recorded dispatch without a response is ambiguous and blocks further dispatch. Missing usage retains the reservation and blocks; model mismatch and token-bound violations also block. Torn journals and modified artifacts are rejected. Preserve evidence rather than editing event files to force a continuation. A stale writer lock requires manual inspection that its recorded process is no longer writing before removing it; the program does not guess.

A failed stage with **known valid usage** can be explicitly retried using `run --resume --retry-failed-slot 'EXACT_SLOT'` under the same funded ceiling. Slots appear in `calls.jsonl`; previous attempts and costs remain. There are no SDK retries or implicit fallback calls. An unknown-usage failure, unresolved send, or reservation interrupted before dispatch requires external reconciliation; there is intentionally no unsafe CLI command that declares it free or retries it blindly. Such recovery remains blocked until billing/dispatch evidence is resolved. Pure parsing/scoring failures can be retried offline without regeneration. HumanEval infrastructure failures leave scores pending and preserve generated outputs.

## Verification and remaining gates

Deterministic scripted tests cover asymmetric routing, threshold equality, ties/caps, DAG/cycle ordering, retained memories/removed edges, round barriers, manager-only public visibility, early/forced stopping, all six final adapters, invalid JSON, no earlier-round fallback, reference/test canaries, budget/context/call ceilings, failed/unknown/truncated attempts, crash/replay without duplicate generation, explicit known-usage retries, journal corruption, and a complete mocked 12-item/150-call smoke with scoring and resume.

The actual pinned encoder has a local numeric fixture with `atol=rtol=1e-5`, validated without network access. Float comparisons tolerate ordinary numerical variation; scripted graph/state/selection assertions are exact. No test requires identical independently generated natural-language answers.

Official graph/trace parity remains unverified because no authenticated official source was available. The fixture is labeled local encoder regression, not official parity. Real model accuracy, paid smoke/full runs and live budget approval remain outstanding. Other concurrently implemented frameworks are not certified by DyTopo's tests. No router training, checkpoint fitting, random-sparse baseline generator, dataset reselection or hidden-test feedback was introduced.

Shared-interface reconciliation: use the existing additive `method_protocol` request/completion types, `method_cohort.load_frozen_cohort`, and variable-call `method_execution.Ledger`; DyTopo owns its barrier scheduler, encoder, prompts, private-payload interpretation, memory, stopping and selection. No changes are needed to legacy controllers, topology generation, source datasets, historical plans, snapshot schemas, evaluator image or other framework plans. Shared request transport adds only an opt-in JSON flag, preserving existing call behavior. Further consolidation of schedulers/training policies is outside this method integration.

## Final held-out test launch

The active method config uses a ten-round cap. A 2,286-question plan prepared
under the previous three-round cap remains at
`results/dytopo_final_test_v1/plan/`, ID
`d687c168fa0146de7832e6d61bcfd7166b59e627f1ff23215d445e650551b439`.
It is historical evidence and needs a fresh preparation before it matches the
current cap. The reusable membership loader is `src/final_cohort.py`. DyTopo's
separate `experiments.dytopo_final` lifecycle uses the unchanged role prompts,
local encoder, the cap in the method config, threshold 0.3, maximum three
incoming edges, manager stopping and terminal Solver/Developer selection. All generation settings remain
the reviewed exact model, temperature 1, 2,048 output tokens, 60-second timeout
and five-second request interval. No routing-policy training is required.

`configs/dytopo_final_test_lock.json` records all ordered keys and the frozen
settings. Counts are GSM8K 1,319; AQUA-RAT 254; Multi-Arith 180; SVAMP 300;
the exact locked MMLU test 153; and HumanEval v2 test 80. No historical development
answer is reused as a test output. A normalized question-text audit found no
overlap with the entire historical 282-question development cohort. All public
task records are separate from offline references and hidden HumanEval tests.

There is no new live test smoke or tuning stage. The final scheduler records
invalid protocol/final outcomes as failures and proceeds to the next question
when accounting is known. It makes no repairs/replacements or selection based
on hidden tests. Infrastructure, unresolved billing/dispatch, changed source,
model mismatch and budget/context violations stop dispatch. The report gives
each benchmark's intended, completed, scored, invalid and missing counts, plus
completion bounds, calls, usage and known cost. There is no pooled headline
accuracy. Old schema-1 development plans remain readable with `current=False`.

A newly prepared plan's call ceiling is 92,240; one full round per question would use 9,224 calls.
At frozen rates, benchmark-weighted development usage projects approximately
$1.97, with substantial uncertainty about test prompts and stopping. The proposed
hard cap is $10; reaching it stops the run rather than guaranteeing completion.
The extreme context-limit envelope is $523.5985152 and is not the expected cost
or spending authorization. Five-second pacing alone is 12.81 hours when every question stops after one
round and 128.1 hours at the ten-round cap. The development
projection is about 11,061 calls / 15.36 pacing hours, plus any extra provider
latency. Scheduling remains sequential and was not changed to accelerate testing.

Evidence lives alongside the plan: `preflight.json`, `readiness.json`,
`cost_estimate.json`, test XML files and `source_snapshot_complete_manifest.json`.
The source snapshot includes code/config/evaluator files and a link to the pinned
local data, with no credentials copied. Both the normal workspace and snapshot
pass the final plan check. The local encoder/evaluator preflight uses a public
toy program, never a final-test canonical solution. Exact-model metadata access
is verified; account balance/headroom and final funding approval remain external
launch requirements. No paid final-test inference or funded test receipt exists.

To protect a long run from unrelated shared-source edits, launch from the verified
snapshot. The original virtual environment is reused and its recorded package
versions are checked. From the repository root, first inspect the plan:

```sh
.venv/bin/python -m experiments.dytopo_final check --plan results/dytopo_final_test_v1/plan
```

After explicit funding approval and confirmation of API headroom, use these
commands from the snapshot directory. `OPENAI_API_KEY` must already be supplied
through the process environment; the CLI does not implicitly load `.env` and no
credential belongs in the plan, snapshot, command arguments or logs.

```sh
cd /Users/vaelone/Desktop/dynamic-multi-agent/results/dytopo_final_test_v1/source_snapshot
/Users/vaelone/Desktop/dynamic-multi-agent/.venv/bin/python -m experiments.dytopo_final authorize \
  --plan /Users/vaelone/Desktop/dynamic-multi-agent/results/dytopo_final_test_v1/plan \
  --output /Users/vaelone/Desktop/dynamic-multi-agent/results/dytopo_final_test_v1/final_test_approval.json \
  --funding-confirmed
/Users/vaelone/Desktop/dynamic-multi-agent/.venv/bin/python -m experiments.dytopo_final run \
  --plan /Users/vaelone/Desktop/dynamic-multi-agent/results/dytopo_final_test_v1/plan \
  --output /Users/vaelone/Desktop/dynamic-multi-agent/results/dytopo_final_test_v1/run \
  --authorization-file /Users/vaelone/Desktop/dynamic-multi-agent/results/dytopo_final_test_v1/final_test_approval.json
/Users/vaelone/Desktop/dynamic-multi-agent/.venv/bin/python -m experiments.dytopo_final score \
  --plan /Users/vaelone/Desktop/dynamic-multi-agent/results/dytopo_final_test_v1/plan \
  --output /Users/vaelone/Desktop/dynamic-multi-agent/results/dytopo_final_test_v1/run
/Users/vaelone/Desktop/dynamic-multi-agent/.venv/bin/python -m experiments.dytopo_final report \
  /Users/vaelone/Desktop/dynamic-multi-agent/results/dytopo_final_test_v1/run
```

Use the identical `run` command with `--resume` only after inspecting an interrupted
run. Committed responses/embeddings/rounds are reused. A completed resume does
not construct a provider. Unresolved sends or pre-dispatch reservations remain
blocked; never modify the journal or regenerate invalid items. Local infrastructure
repairs may require a fresh executable plan and explicit evidence migration;
changing prompts/settings based on held-out scores is outside this evaluation.
