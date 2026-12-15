# G-Designer integration

This is an opt-in integration of the **released deterministic GCN implementation**, pinned to [`a6efcfa3b40bb4d9cbf46f883a95d62020bd8251`](https://github.com/yanweiyue/GDesigner/tree/a6efcfa3b40bb4d9cbf46f883a95d62020bd8251). It is not the paper's unavailable virtual-node VGAE/refinement implementation. See [the research plan](g_designer_implementation_plan.md) for the evidence map and unresolved paper details.

The new executor preserves same-round spatial DAG messages, previous-round temporal messages, ordered cycle-filtered Bernoulli sampling, query conditioning, role-specific prompt rendering, and public-code feedback/reuse. A summarizer runs after every round. The last summary is the scored answer, and that summary is not given to the next round. Legacy synchronous graph runners keep their previous-round semantics. Native release coverage is GSM8K/MMLU/HumanEval; Multi-Arith/SVAMP/AQUA-RAT are explicitly labeled controlled extensions. Five agents and three rounds are the controlled defaults, matching the paper experiment's agent count and K=3; graph direction and candidate ordering are preserved.

## Offline commands

Use the repository Python environment. Obtain a separate official checkout at the exact commit above; no upstream code or prompt text is redistributed here because no license file was supplied. All source reads are checked against Git objects, including working-tree edits. Keep research and reference dependencies under a G-Designer-specific directory.

```bash
python -m experiments.g_designer audit-source --upstream /path/to/GDesigner
python -m experiments.g_designer parity --upstream /path/to/GDesigner --reference-deps /path/to/reference-packages
python -m experiments.g_designer prepare --upstream /path/to/GDesigner --output results/g_designer_v1/plan --budget-usd 100
python -m experiments.g_designer check results/g_designer_v1/plan
python -m experiments.g_designer prepare-training --benchmark mmlu --count 40 --output data/prepared/g_designer_v1/mmlu
python -m experiments.g_designer check-training data/prepared/g_designer_v1/mmlu
```

The example budget is a **proposal**, not funding or permission to spend. Preparation can complete with explicit blockers when trained weights, local embeddings or the public-tool image are unavailable. It binds the original 282-question cohort by its exact manifest/file hashes and never reselects questions. Training preparation uses local pinned sources only, accepts 40/80 unique train queries, excludes evaluation/test overlap and fails if too few eligible queries exist. It performs no fitting or inference. Repeat with the other five benchmark names as needed. Historical cohort/source files remain read-only.

`configs/g_designer/controlled.yaml` is consumed by `prepare --config`; agent/round overrides are explicit. Model, temperature, output cap, pacing, timeout and frozen token rates come from the original cohort's GPT-4o-mini configuration. New study plans bind the current executable-source hash and must be recreated after source changes.

The optional reference package list is `configs/g_designer/requirements-reference.txt`; install it in a separate environment/directory. The native PyTorch implementation itself does not require PyG. Parity loads selected unmodified upstream definitions with fixed inputs, checks GCN/logits, all sampling modes and an optimizer update, and compares original role/decision message bytes on three benchmarks. No provider is constructed.

## Training and checkpoints

`src/methods/g_designer/training.py` supplies local source preparation, leakage validation, the GCN-only Adam/REINFORCE update, a rollout engine (`fit`), and evidence-preserving export. `src/methods/g_designer/launch.py` adds an explicit training lifecycle. Evaluation never triggers fitting. The launcher checks a training-only receipt before constructing `OpenAILLM`; evaluation receipts cannot authorize training. Physical-call ceilings, conservative cost reservations, frozen rates and dispatch deadlines apply independently to training.

```bash
python -m experiments.g_designer prepare-training-launch --training-plan PATH_TO_SELECTION --upstream artifacts/g_designer/upstream --embeddings artifacts/g_designer/minilm --embedding-revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 --tool-context colima-humaneval --tool-image IMAGE_ID --initial-seed 42 --iterations 10 --batch-size 4 --budget-usd PROPOSED_BOUND --output NEW_LAUNCH_PLAN
python -m experiments.g_designer check-training-launch NEW_LAUNCH_PLAN
```

Preparation freezes the actual initial tensors/RNG, resolved runtime, checked selection and cohort exclusions, policy, source inventory, encoder files, tool identity and training reward evaluator. Use exactly one `--initial-seed` or `--initial-checkpoint`. An initial checkpoint must have compatible assets and membership contained in the selected training manifest; it starts a new launch with fresh Adam. Interrupted launches use `train --resume` with the same plan and initial state: committed generations/rewards/updates replay to reconstruct Adam exactly. Completed checkpoint resumes construct no provider. Valid staged exports recover atomically; incomplete exports remain in `checkpoint.pending` for inspection.

Only after independently verifying model access, frozen rates and available funds may an operator use `authorize-training --plan PLAN --output NAME_approval.json --funding-confirmed --model-access-confirmed --rates-confirmed`, followed by `train --plan PLAN --output RUN --authorization-file NAME_approval.json`. These switches are operator attestations, not automatic account/funds verification. No such receipt or paid run was created during implementation. `inspect-training RUN` reports phase accounting; `retry-training-tool RUN --key KEY` permits only identical local-tool computation, never another provider dispatch. Failed or uncertain provider attempts remain terminal. An abrupt process kill can retain the exclusive writer lock; inspect the process and retained evidence before operator lock recovery.

Numeric/choice rewards are scored offline. HumanEval rewards load only active v2 **training** tasks into the separate hidden evaluator, after deployment preflight and outside inference prompts. New HumanEval selections use v2 regardless of the historical cohort's v1 path. The historical 32-task cohort is still excluded.

`fit` consumes a checked training plan. Use the same initial weights and settings for recovery: deterministic dropout/sampling and committed request replay reproduce the updates without regenerating accepted responses. The full initial/checkpoint/model revision, source inventory, embedding snapshot, training membership, optimizer, RNG and phase-journal evidence must be retained. `checkpoint.save` requires actual training rows/manifest/journal for trained exports; evaluation refuses random initialization, hash mismatches, missing provenance and overlap with the frozen validation cohort. Provenance checks enforce software contracts, not independent proof of research quality.

No trained checkpoint or MiniLM weights are checked into Git. The provisioned local snapshot and its isolated environment are under `artifacts/g_designer/`; `configs/g_designer/assets.lock.json` retains revision/file checksums and immutable tool identities, and `configs/g_designer/requirements-encoder.lock` records the encoder environment. `Encoder` requires a local `sentence-transformers/all-MiniLM-L6-v2` snapshot, a full revision and checksums for every file; it never downloads automatically. Supply the embedding library in an isolated, resolved environment and record that environment with the training artifact.

## Isolated tools and scoring

Public example tests and arithmetic generated code use `PublicTools`, never host `exec`. Build `containers/g_designer_tools/Dockerfile` separately, providing `BASE_IMAGE` as an immutable compatible Python/Linux digest and `SOURCE_SHA256` from `tools.source_hash()`. Use the repository root as Docker build context. Record the resulting local image ID and explicit Docker context in the new method plan. This image does not replace or modify the existing HumanEval hidden-test image. Execution has no network, an unprivileged user, read-only root, resource/output/time bounds and a fresh container per operation.

Public examples reproduce the upstream passed/failed feedback shape. Execution limits are a declared portability adaptation: a whole tool job has a ten-second child bound, rather than unbounded host execution or independently multiplying the timeout by the number of examples. Resource/worker failures stop the workflow. The controlled final HumanEval prompt requests a body continuation compatible with the unchanged host evaluator; intermediate agent code remains full implementations. Full-code output is never silently repaired into a continuation. Only public docstring examples enter inference tools; held-out tests remain offline.

## Future authorized evaluation

After a valid trained checkpoint, local embedding snapshot and tool image exist, prepare a fresh plan with `--checkpoint`, `--embeddings`, `--tool-context` and `--tool-image`. The conservative bound reserves full-context input per nominal call; the default complete study has 5,076 nominal calls before code reuse. The original single-agent $1 receipt is inapplicable.

`authorize --plan ... --output ..._approval.json --funding-confirmed` creates a new evaluation-only smoke receipt with a one-hour dispatch deadline and a stage-specific physical-call ceiling (216 by default). `run --plan ... --output ... --authorization-file ...` evaluates only the two original smoke keys per supported benchmark. The remaining stage has a 24-hour deadline and additionally requires explicit smoke review and all smoke outcomes. No key/client is accessed before plan/receipt checks. Do not run these commands until the study is funded and authorized.

Use `score RUN_DIRECTORY` for offline numeric/option exact match and isolated HumanEval pass@1; `inspect`/`report` show coverage, planned-denominator bounds, token usage, calls and known/unresolved exposure, separately for preparation/training/evaluation. Score commits are replayable without generation. Pending/failed provider attempts or unknown usage halt dependent requests and retain exposure. Completed refusals/truncations are invalid outcomes, never retry-until-correct. Resume preserves committed graph samples, messages, tool results and generations. After investigating an unresolved isolated tool, `retry-public-tool RUN_DIRECTORY --key OPERATION_KEY` explicitly allows that local computation to retry with identical inputs, retaining prior attempt evidence. It cannot authorize a provider retry or discard a reservation. Operator reconciliation of uncertain paid dispatches remains unsupported; those calls halt until a separately designed recovery policy exists.

The current run's phase ledger and the checkpoint's archived training accounting are reported separately. Training rates come from its frozen training configuration. External preparation and compute costs are marked unknown when unmeasured, rather than treated as free.

## Verification and remaining gates

Offline checks cover graph orientation/sampling, current/previous-round traces, query conditioning, numerical degeneracy, role messages, checkpoint reload/tampering, train/evaluation leakage, budget and physical-call bounds, unknown usage, failure/replay, tool reuse and six-benchmark scripted smoke/scoring. Scripted smoke is a routing fixture, not a model performance measurement.

Paper-faithful reproduction remains blocked by the documented architectural/solver discrepancies. Live training and smoke evaluation remain unperformed: local encoder/tool deployment is verified, but exact-model account/rate/funds confirmation, separate funding receipts and a validated real trained artifact are still required. No standalone random-sparse baseline generator is added.


## Local verification evidence (December 1, 2026)

The retained official checkout is `artifacts/g_designer/upstream` at the pinned commit. `source_audit.json` and `parity.json` in that artifact directory record audited source bytes, numerical GCN/logit/sampling/update parity and byte-identical role/decision messages on all three native domains. Reference dependencies live separately in `reference-packages`, with their installed versions in `reference-requirements.lock`; host PyTorch supplies the reference tensor runtime. This is released-code parity, not paper reproduction.

`encoder_verification.json` records full snapshot checksums, resolved isolated packages, local-only execution and a finite 384-dimensional output. `encoder-env/bin/python -m pip check` passed. `host_encoder_verification.json` separately checks the training host's resolved runtime; this is a different package environment and its tensor digest need not equal the isolated encoder digest. Each training launch binds its own environment.

`tools_verification_v2.json` records real-container arithmetic/public-example success and failure, unprivileged UID, read-only root, disabled network, cgroup CPU/memory/PID bounds, candidate and hard timeouts, memory/output stops, and separate hidden-evaluator success/failure. The base image, built image ID and context are in the asset lock. `verify-encoder` and `verify-tools` rerun these local checks into new evidence files without provider calls.

Fresh 40-question selections and proposed launch plans are retained under `artifacts/g_designer/preparation_20261201_222902/`, with `proposal_index.json` recording validated proposal paths and source identity. A default proposal has 10 updates of four queries, at most 520 calls and a conservative $10.463232 bound **per benchmark**, not funding authorization or a measured cost. Plans bind the repository-wide executable hash: concurrent source changes invalidate proposals. Always run `check-training-launch` immediately before authorization, and prepare fresh directories if it fails; never modify historical hashes.

`artifacts/g_designer/account_readiness.json` records successful read-only metadata visibility for the exact model. This does not establish inference entitlement, available quota/funds or current rates; the check made zero inference requests.


## Authorized training and smoke lifecycle

The user authorized completion through real training and the original 12-question
smoke, and confirmed at least $65.92 of API credit/project billing headroom.
The active run pointer is `results/g_designer_active_run.json`. Its retained
runtime is copied from the tested executable source, with a detached host revision
and a bound source digest, so unrelated workspace edits do not alter a live run.
Earlier proposals and their hashes remain unchanged.

New evaluation plans accept `--checkpoints PATH_TO_JSON`, mapping every supported
benchmark to its own trained checkpoint directory. Schema 2 binds each artifact
ID, validates its archived training domain and all cohort exclusions, and routes
each task to the matching model. Missing, swapped or changed artifacts fail
before paid dispatch. Legacy single-checkpoint plans remain separately readable.

Each of the six launches uses 40 disjoint queries, 10 updates of four queries,
initial seed 42 and learning rate 0.1. The total training ceiling is 3,120 calls
and $62.779392 at the verified frozen rates. Only a smoke receipt will be issued
after training validation: 156 nominal calls and a $3.1389696 ceiling. The
remaining 270 questions are not authorized by this lifecycle. The complete-study
budget in the prepared evaluation plan is a proposal; the stage receipt limits
actual dispatch to the original smoke.

The live lifecycle preserves its phase journals and stops on uncertain provider
attempts rather than automatically retrying them. Completed training and smoke
resumes are checked for byte-identical journals and no added provider calls.
Smoke auditing and the remaining-270 estimate are performed only from committed
outputs/usage, with training and evaluation costs reported separately.


The first MMLU training attempt stopped at query 32 after seven updates because
its learned role logits became identical. The original journal, reconstructed
optimizer/RNG tensors and numerical diagnosis are retained in the active run.
`training_recipe_v2.json` freezes learning rate 0.01 for fresh MMLU and HumanEval
plans, with the same 40 selected questions and initial tensors. Offline numerical
stress fixtures used only training inputs and synthetic/previous training reward
bits; they are not trained-model evidence. All remaining live work, including the
retained failed attempt, has a conservative $24.75028575 ceiling, below the
original confirmed $65.92. The additional failed attempt is accounted separately;
no original event hash or completed artifact is rewritten. The kernel's failure
guard and generation controls remain unchanged.


## Completed G-Designer live smoke (December 2, 2026)

The authorized lifecycle completed six actual domain-specific checkpoints, each
with 40 real training episodes and 10 accepted updates, followed by the original
12-question historical development smoke. The evidence index is
[results/g_designer_live_smoke_index.json](../results/g_designer_live_smoke_index.json).
The frozen executable snapshot remains bound to its original source digest;
subsequent documentation/workspace edits do not rewrite historical plans.

The smoke scored 9/12 correct and 0 invalid under existing scorers. All 156 API
requests returned known usage with no failed/uncertain dispatches. Current-round
DAG routing, previous-round memory, graph sampling and prompt/output replay were
verified without new generation. All six trained-model/Adam/RNG replays matched;
completed training and smoke resumes added zero calls. This establishes this
controlled adaptation's execution readiness, without claiming baseline improvement
or paper-faithful reproduction. Incorrect outputs remain unchanged.

Training token cost was $0.89754975 including the preserved failed MMLU attempt;
smoke token cost was $0.04007055. The remaining 270-question estimate is
$0.9113841 (two smoke observations per benchmark), with a conservative full-context
uncached ceiling of $70.626816 and 3,510 nominal calls. These are API usage
estimates at frozen published rates, not an invoice; local compute is unmeasured.
The other 270 questions have not run and require separate authorization. Final
held-out evaluation and its dataset locks remain separate.

## Final-test cohort and exclusion preparation (December 2, 2026)

`experiments.g_designer_final` provides separate `prepare`, `check`,
`preflight`, `score` and `report` commands; the initial schema-3 preparation
was offline only. Schema 4 adds explicitly funded `authorize` and `run` commands. It uses `src/final_cohort.py` for the
exact ordered 2,286 test IDs. Schema 3 binds HumanEval's active v2 test-80
preparation and explicitly selects `evaluator_tasks(..., 'test')` for offline
scoring. Historical schema-1/2 plans continue to score validation tasks.
Development `authorize` and `run` commands reject schema-3 plans before provider
construction; preparation itself adds no spending authority.

The initial schema-3 snapshot and plan are retained under `results/g_designer_final_test_v3/`;
`configs/g_designer_final_test_lock.json` records the final membership identity,
checkpoint identities and evidence paths. All six checkpoints are compared with
all 2,286 final questions, across benchmark boundaries, using both IDs and
normalized question hashes. The archived training rows, manifests and journals
are bound to the exclusion audit. Source changes invalidate a plan; the retained
runtime capsule avoids unrelated concurrent workspace edits changing its identity.
Earlier preparation attempts remain preserved.

Run checks from the retained `runtime` directory with the repository's absolute
`.venv/bin/python` interpreter, for example:

```sh
cd results/g_designer_final_test_v3/runtime
/Users/vaelone/Desktop/dynamic-multi-agent/.venv/bin/python -m experiments.g_designer_final check --plan ../plan
/Users/vaelone/Desktop/dynamic-multi-agent/.venv/bin/python -m experiments.g_designer_final preflight --plan ../plan
```

The local preflight loads all six real checkpoints, verifies the public-tool and
hidden-evaluator deployment, verifies exact test-80 evaluator membership, and
executes only an independent toy evaluator task. It generates no final-test
answers and makes no API calls. The $15 plan budget is a proposal, not approval
or a worst-case completion guarantee. Implementing and validating the shared
request/token scheduler and final execution/recovery handling remain separate
work before final launch. The original trained checkpoints and smoke hashes are
unchanged.

## Parallel final runner (December 2, 2026)

The fresh schema-4 plan and frozen executable are under
`results/g_designer_final_parallel_v2/`. The machine-readable scheduler is
`configs/g_designer_final.yaml`; `configs/g_designer_final_parallel_lock.json`
records its exact final cohort, six checkpoints and readiness evidence.
`results/g_designer_final_preparation_index.json` is the current evidence pointer.
Earlier schema-3 plans, source snapshots, smoke results and hashes stay historical.

Sixteen independent question workers share **one** 500 RPM / 200,000 reserved TPM
allowance and a 0.12-second minimum dispatch gap. Each worker owns a separate lazy
API client. Within-question agent order, DAG, temporal memory, graph seed, prompts,
public tools, final decision and decoding are unchanged. Local encoder access is
serialized; CPU tensor work uses one Torch thread to avoid oversubscription.
The pinned local `o200k_base` tokenizer estimates input tokens with conservative
message framing; each rate reservation includes the full 2,048-token output
allowance. Budget reservations independently use the conservative UTF-8 bound and
uncached rates. In-flight reservations remain held beyond sixty seconds until
responses commit. There is no blanket five-second request floor in the new plan.

One coordinator writes the hash-chained journal, atomically reserves study-wide
budget/calls/rate capacity, and caches accounting. A durable journal-head file
makes a missing, emptied or truncated journal fail before client construction.
Safe partial resume checks request hashes and reuses committed graph, call and
tool records. Completed resume creates no clients or added requests, including
after offline scoring. An operator may create `run/STOP_REQUESTED.json` to stop
new dispatch; already in-flight responses drain and retain their usage.
Remove that marker only after inspection and an explicit decision to resume.
Unknown usage, failed/uncertain calls, model/rate/context/reservation violations,
corrupt evidence and unresolved tools stop dispatch and block automatic recovery.
Known invalid generations terminate their question, remain false, and allow other
frozen questions to continue. No repair, replacement or automatic regeneration.

Final funding receipts bind `phase=final_test`, model, source-bound plan, budget,
call cap, scheduler and **one exact output directory**, with a 72-hour deadline.
Development/training receipts cannot authorize the final run. Prepare/check and
local preflights remain free of API inference. `authorize --funding-confirmed`
may be used only after separate user approval of the final budget and confirmation
of current project billing headroom; this implementation task grants neither.
The current proposed cap is $15, with a much larger full-context envelope reported
separately. A cap is a stop condition, not a guarantee of completing every context.

From the retained `runtime` directory, use the repository's absolute virtualenv
interpreter with `-m experiments.g_designer_final --help` for `graph-preflight`,
`authorize`, `run --authorization-file ...`, `run --resume`, `score`, and `report`.
The plan binds the future output to `results/g_designer_final_parallel_v2/run`;
launching a duplicate output root with the same receipt is rejected. Live timing
at sixteen workers has not been measured; fixture concurrency is offline evidence.

The retained readiness audit passed **64 tests**, with network/DNS blocked and
credentials removed. Parallel versus sequential production execution matched
all graphs, spatial/temporal routing, request hashes, tool feedback and outputs
on synthetic fixtures. Sixteen separately scripted clients verified the actual
pinned tokenizer/rate profile; completed replay added zero calls. The real
trained checkpoints constructed valid graphs on **all 2,286 public final inputs**,
without references reaching graph construction or any final answers generated.
The separate hidden evaluator passed its toy probe and exact test-80 membership
check. `results/g_designer_final_parallel_v2/readiness.json` records these checks.
This is offline launch readiness. No real final funding receipt, parallel API
timing run or paid final-test generation was created.
