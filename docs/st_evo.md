# ST-EVO controlled integration

ST-EVO now has an additive workflow executor, a native-torch port of the released
GCN/flow scheduler, training-only trajectory memory, top-20 token-entropy rewards,
and a plan-bound training/evaluation CLI. The legacy synchronous topology runners
keep their existing behavior. See the [research plan](st_evo_implementation_plan.md)
for the paper-to-code evidence map and reproduction limitations.

The active profile is `st_evo_controlled_release_final_contract_v2`, based on official commit
`960692a658198642913a7551460fbdd496572b92`. It is a **controlled adaptation**:

- Four explicitly ordered role agents, three DAG dialogue iterations, and one
  separate final-decision call. Spatial messages arrive within the current
  iteration; temporal messages use only completed previous-iteration outputs.
- The release's 20 flow steps, 100 latent draws, Gram regularizer and score
  sampling. Latent draws make no additional LLM requests. The native-torch GCN
  has compatible parameter names and matches torch-geometric 2.6.1 numerically.
- Deterministic per-question CPU RNG seeds, registered positional embeddings,
  non-mutating conditioning, and a neutral `p=0.5` correction for undefined
  constant-score normalization. The strict normalization helper still rejects
  the original defect for parity diagnostics.
- Demonstration-free role prompts, no arithmetic/code execution tools or public
  test feedback, and a final HumanEval body-continuation prompt. Role titles are
  also the controlled node-embedding texts; these are not the official profiles.
- `gpt-4o-mini-2024-07-18`, temperature 1, 2,048 output tokens, official endpoint,
  top-20 logprobs and zero automatic retries. Historical training retains its
  five-second interval; the completed development evaluation used six benchmark
  workers sharing the fresh rate allowance described below.

No upstream benchmark checkpoints are supplied. All six local v2 benchmark
checkpoints completed real training, and the original 282-question development
evaluation is complete. The stopped v1 partial checkpoints do not qualify as
completed v2 artifacts; they remain historical evidence.
Evaluation refuses an untrained or partition-incompatible checkpoint. Paper
Algorithm 1's different integrator, full paper-prompt/tool reproduction, the
sampled entropy alternatives and a learned confidence probe are not selectable
production profiles. Their unresolved equations/artifacts remain blockers rather
than hidden substitutions. The optional upstream source fixtures are MIT with
their original license and exact file hashes.

## Shared interface decisions

The concurrent plans converge on separate workflow executors, structured
requests, and variable-call journals. ST-EVO uses the shared `MethodRequest` and
`MethodCompletion` types in `src/method_protocol.py`; it explicitly requests 20
alternatives rather than depending on another method's default. The additive
`OpenAIMethodLLM` adapter in `src/method_backend.py` preserves system/user messages
and the frozen endpoint/model guards without modifying legacy string dispatch.

`src/method_execution.py` provides the shared hash-chained call ledger, writer
lock, integer nano-USD reservations and prompt-checked response replay.
`src/method_cohort.py` provides the exact historical manifest hash binding,
format/smoke checks and optional source/preparation verification. Existing
benchmark loaders, parsers and the isolated HumanEval evaluator are reused.
ST-EVO's optimizer, state, graph sampler, memory, prompts, plans, checkpoint
format and lifecycle live under `src/methods/st_evo/`. Other methods' plans and
method modules are not edited by this integration.

## Prepare local embeddings

Inspect the CLI without credentials or network access:

```sh
.venv/bin/python -m experiments.st_evo --help
```

Runtime needs only the existing torch/numpy dependencies. For actual embedding
preparation, supply the local all-MiniLM-L6-v2 snapshot pinned by `configs/st_evo_encoder.json` and an
isolated environment containing the optional dependencies listed in
`src/methods/st_evo/requirements-embedding.txt`. The resolved macOS arm64 / Python 3.11 environment is retained in `requirements-embedding-resolved.txt` in the same directory. No CLI command downloads model
weights or datasets, starts Docker, or loads API credentials during preparation.

```sh
.venv/bin/python -m experiments.st_evo embed \
  --model-dir /absolute/path/to/all-MiniLM-L6-v2/snapshot \
  --revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 \
  --include-training \
  --output results/st_evo/embeddings.json
```

`embed` records hashes of all local model files, the claimed model revision,
exact-text vector bindings, local setup compute time, and zero API calls. The exporter verifies every file size and SHA-256 against the pinned inventory before loading the model; a claimed revision alone is rejected. It records exact dependency versions, preprocessing, the prompt-source hash, and a hash of the complete exact-text inventory. Vectors must
be finite and 384-dimensional. Test/fixture artifacts are rejected for live use.
With `--include-training`, the command includes the frozen validation questions, deterministic training selections and reserved internal holdout questions for all six benchmarks; it does not fit embeddings on those questions.

Default training selection is 40 distinct training items plus eight reserved
training-internal development items, seed 42. Selection excludes **all** local
validation/test partitions, MMLU reserved dev, and cross-benchmark duplicate
question groups. HumanEval training uses the active 60/24/80 v2 split. All historical validation/test exposure also remains excluded, including the eight historical validation tasks moved into v2 training. The historical 32-task comparison cohort stays unchanged. This leaves 52 eligible HumanEval training tasks before selecting 40 and reserving eight. No
checkpoint selection uses the 282 validation items. If count/seed/development
changes, use the same options for embedding and training-plan preparation.

For a strictly isolated embedding environment, install the resolved dependencies in
an ordinary venv (without system site packages). Export the public item list using
`planning.embedding_items(cohort, items)` in the project environment after
`load_frozen_cohort`, serialize it to JSON, then run the local exporter inside the
isolated environment:

```sh
PYTHONPATH=. HF_HOME=/private/tmp/st_evo_embedding_cache HF_HUB_OFFLINE=1 \
TRANSFORMERS_OFFLINE=1 /private/tmp/st_evo_embedding_v1/bin/python - <<'PYTHON'
import json
from pathlib import Path
from src.methods.st_evo.artifacts import encode_local
items = json.loads(Path('results/st_evo/readiness_20261201/embedding_items.json').read_text())
print(encode_local(items, 'data/published/dytopo/minilm_1110a243',
                   '1110a243fdf4706b3f48f1d95db1a4f5529b4d41',
                   'results/st_evo/new_embeddings.json'))
PYTHON
```

## Prepare training and evaluation plans

Prepare one training plan per benchmark; this makes no training or API calls:

```sh
.venv/bin/python -m experiments.st_evo prepare-training \
  --benchmark gsm8k --embeddings results/st_evo/embeddings.json \
  --budget-usd 11.00 --output results/st_evo/gsm8k_training/plan
.venv/bin/python -m experiments.st_evo check \
  --plan results/st_evo/gsm8k_training/plan
```

Supported names are `gsm8k`, `aqua_rat`, `multi_arith`, `svamp`, `mmlu`, and
`humaneval`. A plan copies immutable public items, scorer references, embedding
artifact and historical cohort files. Its manifest binds their hashes, executable
source, package versions, profile, encoder, partition audit, budget and pricing.
Never rewrite an old manifest after source/dependency changes; prepare a new plan.

After separately authorized training has produced six complete checkpoints,
create a JSON map from each benchmark name to its absolute `checkpoint.pt` path.
Then prepare evaluation:

```sh
.venv/bin/python -m experiments.st_evo prepare \
  --embeddings results/st_evo/embeddings.json \
  --checkpoints /absolute/path/to/checkpoint_map.json \
  --budget-usd 75.00 --output results/st_evo/evaluation/plan
```

Each checkpoint's exact training selection and completed-update count are rebuilt
against the frozen source partitions; self-declared training keys are insufficient.
Evaluation copies weights into the plan and requires the same embedding model
identity. It preserves the exact ordered **50/50/50/50/50/32** validation questions,
original reference bindings and 12 smoke keys. The primary profile schedules
3,666 ordinary calls per cohort repeat and 156 for smoke. `--seed` creates a
separate seeded plan for stochastic repeats. No random-sparse baseline generator
is introduced; configured `static_sparse` remains a fixed graph elsewhere.

The YAML at `configs/st_evo.yaml` describes this versioned profile. There is no
arbitrary YAML policy override: architecture/prompt changes require a new profile
and new plans rather than silently changing the comparison.

## Explicit future execution gates

The following commands are usage examples, not evidence of executed runs or
authorization to spend. Confirm funding, model access, current rates and actual
logprob support first. The retained model cutoff refuses requests on/after
January 14, 2027; there is no alias fallback. HumanEval stages preflight the
existing pinned local container before dispatch and never execute code on host.

For training, explicitly authorize and then run each benchmark's plan:

```sh
.venv/bin/python -m experiments.st_evo authorize \
  --plan results/st_evo/gsm8k_training/plan --stage training \
  --funding-confirmed --output results/st_evo/gsm8k_training/train_approval.json
.venv/bin/python -m experiments.st_evo train \
  --plan results/st_evo/gsm8k_training/plan --output results/st_evo/gsm8k_training/run \
  --authorization-file results/st_evo/gsm8k_training/train_approval.json
```

Training scores only committed training outputs, then performs one Adam update
per four-item batch. Correct training trajectories alone enter detached memory.
Weights, optimizer state, memory, seed, last loss and update cursor are committed
atomically in one checkpoint. Deterministic per-item seeds and durable response
replay reconstruct an interrupted batch without a second model request or a
duplicated optimizer update. Internal development is reserved, not optimized or
used for opportunistic checkpoint selection; the final fixed update is selected.

The reserved internal holdout now has a separate immutable evaluation plan and
funding stage. Prepare it from the completed checkpoint; the checkpoint determines
the exact original training selection and holdout. It uses training-partition
references only for offline scoring and never calls the optimizer or memory
admission. State fingerprints cover weights, memory and popularity before/after
each trajectory. Holdout results do not select a checkpoint: the fixed final
training update remains the selected checkpoint.

```sh
.venv/bin/python -m experiments.st_evo prepare-holdout \
  --benchmark gsm8k --checkpoint results/st_evo/gsm8k_training/run/checkpoint.pt \
  --embeddings results/st_evo/embeddings.json --budget-usd 3.00 \
  --output results/st_evo/gsm8k_holdout/plan
# Only after separate funding confirmation:
.venv/bin/python -m experiments.st_evo authorize \
  --plan results/st_evo/gsm8k_holdout/plan --stage holdout --funding-confirmed \
  --output results/st_evo/gsm8k_holdout/holdout_approval.json
.venv/bin/python -m experiments.st_evo run --stage holdout \
  --plan results/st_evo/gsm8k_holdout/plan --output results/st_evo/gsm8k_holdout/run \
  --authorization-file results/st_evo/gsm8k_holdout/holdout_approval.json
```

The default eight-question holdout schedules 104 ordinary calls per benchmark,
accounted separately from the 520 training calls. Training checkpoints additionally
retain the CPU RNG state, deterministic per-question RNG policy, ledger file
hashes and run location alongside the final call-chain hash. Crash tests cover
both sides of the atomic checkpoint transaction, including replay of a complete
uncommitted batch without new provider calls and equality to one optimizer update.

Evaluation has separately authorized `smoke` and `remaining` stages:

```sh
.venv/bin/python -m experiments.st_evo authorize \
  --plan results/st_evo/evaluation/plan --funding-confirmed \
  --output results/st_evo/evaluation/smoke_approval.json
.venv/bin/python -m experiments.st_evo run \
  --plan results/st_evo/evaluation/plan --output results/st_evo/evaluation/run \
  --authorization-file results/st_evo/evaluation/smoke_approval.json
```

Inspect smoke before authorizing `--stage remaining --smoke-reviewed`, then run
that stage with its new receipt. Receipts bind plan, phase, stage, budget and a
one-hour expiry; each physical dispatch rechecks them. Remaining generation also
requires the actual smoke score records. No validation weights/memory/popularity
updates occur; state fingerprints are checked before/after every trajectory.

## Accounting, recovery, and reporting

Setup embedding compute, training inference/optimizer compute, and evaluation
inference/scheduler compute are separate. Reports expose per-benchmark provider
input/output/cached tokens, physical attempts, known API cost, unresolved reserved
exposure and local scheduler time. Local compute dollar cost is unknown unless
metered externally. Evaluation reports include frozen checkpoint training-cost
summaries and refer to separate training ledgers rather
than counting training as zero or charging shared setup again per benchmark.

At the inherited rates, authorizing a complete-context worst-case bound requires
approximately $10.47 per 40-question training plan or $73.77 per evaluation repeat;
these bounds are conservative, not forecasts. The exact bound is printed by
`prepare`/`check` and validated for the authorized stage. Runtime reserves the
actual rendered prompt's UTF-8 bytes plus framing margin and maximum output at
uncached rates before every dispatch; no peer truncation is used to fit a budget.
Sparsity reduces prompt traffic, not the fixed number of agent calls.

`--recovery-call-allowance` at preparation explicitly budgets additional physical
attempts (default zero). A known failed slot can be retried only through an exact
`--restart-slot SLOT` within that bound. Every earlier attempt remains charged.
Unknown usage or an ambiguous dispatch stops further requests and retains its
maximum reservation; there is no automatic replay or unsupported zero-cost
assumption. Resolve ambiguous evidence manually before continuing. A missing or
nonfinite entropy payload, bad model, invalid intermediate or token-bound violation
stops the trajectory. Completed invalid/truncated final answers are scored without
replacement. Do not clear journals or reset a budget by changing directories.

```sh
.venv/bin/python -m experiments.st_evo inspect --plan PLAN --output RUN
.venv/bin/python -m experiments.st_evo score --plan PLAN --output RUN
.venv/bin/python -m experiments.st_evo report --plan PLAN --output RUN
```

`calls.jsonl` is authoritative for reservations, dispatches and committed answers;
`outcomes.jsonl` binds final parsing and graph trace to the committed final response;
`scores.jsonl` binds evaluator results to outcome hashes. A durable answer without
a score needs offline `score`, never another generation. Completed evaluation
resume needs no key/receipt. Corrupt/torn evidence is preserved and rejected.
Remove a stale `writer.lock` only after verifying its process has stopped.

Reports retain full per-benchmark denominators, coverage and provisional status;
HumanEval reports empirical final-program pass@1 on its 32 custom validation tasks.
There is no pooled six-benchmark superiority claim. Independent training seeds and
evaluation repeats, paired question-level uncertainty, paid official comparisons,
and the bounded 12-item live smoke are still future separately funded experiments.
DS-1000 and the other paper-only tasks remain unsupported.

## Offline verification

```sh
.venv/bin/python -m pytest tests/test_st_evo_core.py \
  tests/test_st_evo_execution.py tests/test_st_evo_planning.py -q \
  --basetemp=/private/tmp/st_evo_research/pytest_focused
```

Pinned official source definitions are compiled selectively in parity fixtures,
avoiding upstream import-time clients, downloads and unsafe tools. Tests check
graph selection, current/previous routing, fixed stopping, one final call,
entropy, retrieval/eviction, logits/loss/gradient/update parity, immutable held-out
state, all six final formats, protected labels, checkpoint recovery, accounting,
budget/authorization guards, changed prompts, corrupt journals and keyless resume.

For full original GCN dependency parity, install torch-geometric 2.6.1 and its
dependencies in an isolated temporary directory, then explicitly opt in:

```sh
ST_EVO_PARITY_DEPS=/private/tmp/st_evo_research/parity_deps \
  .venv/bin/python -m pytest tests/test_st_evo_official.py -q \
  --basetemp=/private/tmp/st_evo_research/pytest_official
```

The reviewed full dependency comparison had zero latent/loss differences in four
training/evaluation/retrieval cases, and matching gradients plus an Adam update at
`atol=1e-6, rtol=1e-5`. The port has 2,941,744 parameters. Historical v1 source data audits found
5,979/97,363/322/560/98,640/82 eligible training items before the selected 40 and
eight-item internal holdout. These are offline operational checks, not benchmark
training, live API smoke, or an accuracy result. Local evidence is under ignored
`results/st_evo/verification/`.

Final verification on December 1, 2026: the complete repository suite passed
**762 tests, with 12 skipped**, using an isolated pytest temporary directory;
the 40 focused ST-EVO checks plus six provider-scope checks passed separately.
The optional full official dependency comparison passed separately as well.
Implementation-file hashes remained unchanged during the final regression run.
The synthetic optimizer/checkpoint fixtures do not constitute benchmark training.

## Concurrent-checkout preparation

The December 1 remaining-work packet is
`results/st_evo/readiness_20261201_frozen/readiness.json`. Because other methods
were changing concurrently, its six plans bind the packet's copied `source/`
directory, not the moving shared checkout. Use the project interpreter from that
working directory for checks and authorized execution, for example:

```sh
cd results/st_evo/readiness_20261201_frozen/source
/Users/vaelone/Desktop/dynamic-multi-agent/.venv/bin/python -m experiments.st_evo check \
  --plan ../training/gsm8k/plan
```

Set authorized credentials through the process environment when execution is
funded; the snapshot contains no credential files. The original preparation
packet is retained, with its original source hashes, as superseded evidence.

## Explicit recovery after an interrupted dispatch

A deliberately interrupted chat stopped the original managed training process
before its twentieth response could be saved. The original plan and entire
ledger remain at `results/st_evo/live_20261201_goal/training/gsm8k/`.
Nineteen committed replies cost $0.009968850; one lost dispatch retains its full
$0.002052450 reservation. No optimizer checkpoint had yet been committed.

Recovery v2 is prepared under `results/st_evo/readiness_20261201_recovery_v2/`.
Its fresh GSM8K plan adds exactly one recovery attempt within the existing $11
ceiling; the question membership, seed, prompts, model, generation settings and
training optimizer are unchanged. The original plan's hashes are not edited.
`src.methods.st_evo.recovery.stage` imports every verified original event with
its original attempt ID and source-event hash into a fresh plan-bound ledger,
rebinding existing outcome/score hashes transparently. It verifies that the old
writer has exited, preserves every previous charge and keeps generation blocked.
The old run is superseded for aggregation, not erased or counted again.

Only after explicit recovery approval may `recovery.abandon` append an operator
abandonment record bound to the incident evidence and funding receipt. Unknown
usage stays unknown; its whole reservation remains held permanently. An exact
`restart_slots` entry and the new physical-call allowance are still required.
The default shared ledger rejects abandonment; other workflows retain their
existing fail-closed behavior. A completed reply is never fabricated, and a
whole question is not regenerated to replace one missing node response.

The recovery runner requires `replacement_authorization.json` before using this
exception. Subsequent execution is to use a temporary launchd job, with automatic
restarts disabled, so it survives chat/tool interruptions. A harmless probe
verified independent execution with launchd as parent and was then unloaded.
A later failed replacement is not automatically retried.

## Active final-contract v2 preparation

The v1 real training attempt stopped after six of twelve AQUA-RAT finals were
invalid under the unchanged strict extractor. V2 repeats the existing final
numeric/code contracts at system priority and makes option finals explicitly
single-line and letter-only. Dialogue prompts, released graph/entropy/memory
mechanisms, optimizer and generation settings are unchanged. V1 invalid results
are neither reinterpreted nor regenerated.

`configs/st_evo_training_exposure_v2.json` freezes the fresh forty training IDs
per benchmark and the original eight internal holdout IDs. Every previously
attempted v1 training question is uniformly excluded, regardless of its result;
new training records follow the same frozen seed-42 order. All old training
charges and the unresolved GSM8K reservation remain in overall accounting.
The original 282 evaluation items and twelve smoke items are unchanged.

V2 uses fresh source, real embeddings and plans under
`results/st_evo/final_contract_v2_20261201/`. Run it from that packet's `source/`
directory with the project interpreter and explicit absolute cohort path when
preparing plans. V1 receipts/checkpoints cannot authorize or qualify v2 execution.
Training membership is locked at count=40, seed=42, development=8; alternate
membership requires another explicit study lock rather than arbitrary reselection.
The earlier one-call recovery proposal is superseded and the lost call will not
be repeated.

## Evaluation journal memory overhead

The full cohort retains detailed token alternatives. The evaluation runtime at
`results/st_evo/evaluation_runtime_v2_20261202/` streams physical JSONL records
and releases preliminary/finished ledger objects before reopening a journal for
execution or reporting. It retains the same decoded records and fail-closed
integrity checks. Seventy-seven focused/generic execution tests passed, including
Unicode, CRLF, invalid/torn evidence preservation, single-live-ledger checks and
official numerical parity. All 156 records of a real archived training-journal
prefix were identical under the old and new readers.

This is a bookkeeping-only runtime revision: graph, model, optimizer, memory,
entropy, prompts, encoder and training-selection implementation bytes are
unchanged from final-contract v2. Current training continues from its original
frozen source. Once all six completed checkpoints exist, validate them through
the evaluation loader and prepare a fresh evaluation plan from the lighter
runtime; do not edit training or historical plan hashes. Complete-checkpoint
compatibility remains a required check, not an inference from these reader tests.


### ST-EVO stopped partial smoke (December 2, 2026)

All six real training artifacts and all 48 frozen internal holdout scores are
complete, with no-new-call completed resumes. Ten original smoke questions are
scored: eight correct and zero invalid finals. HumanEval smoke has three committed
intermediate replies and one failed request with unknown usage after clamshell/
maintenance sleep overlapped that request. The shared stop marker ended dispatch;
no paid retry, replacement question or remaining-cohort generation occurred.
Full smoke and the original 282-question run are not complete.

The retained study has $1.747827600 known token cost and $0.004206450 held unknown
usage, including the older GSM8K ambiguity. A compatible explicitly bounded
recovery must be reviewed before another paid attempt; the current plan's recovery
allowance is zero. Preserve every original plan, failed-attempt record, response
and hash. The current evidence pointer is
[the stopped-run index](../results/st_evo_original_282_index.json), linking the
per-benchmark results, immutable report identity and recovery boundary.


### ST-EVO original 282 completed (December 2, 2026)

All original 282 development questions completed with the fixed six trained
checkpoints and real pinned MiniLM embeddings. Results are GSM8K **47/50 (94%)**,
AQUA-RAT **44/50 (88%)**, Multi-Arith **49/50 (98%)**, SVAMP **46/50 (92%)**,
MMLU **37/50 (74%)**, and HumanEval **18/32 (56.25% final-program pass@1)**.
There are eleven invalid finals: one SVAMP and ten HumanEval. Invalid outputs
remain false; no repair, replacement, checkpoint selection or held-out tuning
occurred. These are one-repeat historical development results, separate from
the final 2,286-question test target and official-paper accuracy reproduction.

The reviewed original twelve-question smoke precedes the remaining 270 outputs.
Evaluation retained 3,667 physical attempts, 3,666 known logical responses and
exactly the one explicitly approved unknown-request replacement. All six final
keyless resumes added zero calls and preserved journal hashes; checkpoint bytes,
training memory and popularity stayed frozen. The supervisor exited zero at
19:41 UTC. Progress checkpoints retain the 50/100/150/200/250/282 milestones.
The immutable runtime remains `results/st_evo/recovery_runtime_v5_20261202/`,
source SHA-256 `9e56dc89c7713a95f3e5d5ee1f8ac75d0ea76f374c74217984f2c28a78d17d25`;
the final plan ID is
`0d48d06ae459e5ecf9e2645070d417c0a42b4f33f3e7169088807e51365570c6`.

Known API cost is **$3.201907500**: completed v2 training $1.344405300,
retired training $0.085870950, internal holdouts $0.268249050 and evaluation
$1.503382200. Two historical interrupted requests retain **$0.004206450** unknown
usage exposure, giving **$3.206113950 known plus held**. These are token-ledger
amounts, not an independently reconciled provider invoice. Local compute is
unmetered. Migration accounting counts each physical attempt once and preserves
all original failed charges and original journals. The older retired v1 GSM8K
request remains an unresolved dispatched record with its reservation held; only
that retired journal has a pending attempt. Completed v2 training, holdouts and
evaluation have no pending attempts.

The final actual-dispatch audit found **61 RPM / 202,281 reserved TPM** peak.
Seven equally paced instances project **427 RPM / 1,415,967 TPM**, within the
user-supplied account limits of 5,000 RPM / 2,000,000 TPM. However, actual TPM
exceeded our extra 200,000 per-instance planning allowance by **1.1405%**.
The frozen v5 gate expired completed reservations from admission time rather
than actual dispatch. This deviation is retained explicitly; the original strict
audit failure is not represented as a pass. Root-code schema-v2 pacing now uses
recorded dispatch time, keeps uncompleted reservations active and releases
cancelled pre-dispatch admissions. Legacy policies cannot dispatch from corrected
code. The offline correction passed **79 tests**, including the four required
focused suites and full optional official GCN dependency parity, with zero skips.
It was not applied retroactively or verified by another paid run. Future execution
requires fresh source snapshots and plans; historical hashes remain unchanged.

The [current results index](../results/st_evo_original_282_index.json) links the
complete immutable report, independent completion audit, actual-dispatch audit,
usage/timing details and every benchmark's journal and checkpoint identity.
Historical stopped/prepared/running notes above describe their dated stages;
they do not override this completed record. Separate paper-reproduction work
and final-test execution remain outside this completed development study.


### HumanEval investigation after the completed run

The December 2 offline investigation compared all 32 saved final outputs and
traced failing cases through the peer discussions. Original recorded results
remain **18/32 ST-EVO versus 28/32 single-agent**. The comparison has an extraction
policy mismatch: ST-EVO's vanilla-mode parser rejects all Markdown fences, while
the original single-agent `parse_continuation` accepts one enclosing fence.
All 32 baseline finals also contained fences, which its parser accepted. Ten ST-EVO finals were rejected for
fences before execution; six of those saved programs pass under the original
baseline parser and the unchanged pinned isolated evaluator. This gives a
separately labeled **24/32 (75%) offline common-parser diagnostic**, not a
replacement benchmark score. Four other fenced programs still fail, leaving
eight genuine program failures after common parsing.

Six baseline passes are lost under that diagnostic, offset by two baseline
failures becoming correct. The lost passes include two confirmed discussion
regressions: first-round candidates for HumanEval/76 and /116 pass the isolated
tests, but later candidates/finals fail after losing the x==1 base case or adding
an unwarranted negative-input rejection. Three other final programs omit support
code present in the peers: HumanEval/94 drops is_prime, /91 drops import re, and
/71 drops import math. HumanEval/118 has incorrect scan bounds. The two remaining
failures already wrong in the baseline are /65 (>= instead of > at the shift
boundary) and /130 (using a not-yet-computed recurrence term).

All 416 saved ST-EVO responses ended with stop. The diagnostic made zero model
calls and changed no weights, memory, prompts, original outputs or scores.
Source hashes and every task's findings are in
[the diagnostic record](../results/st_evo/humaneval_diagnosis_20261202_v1/diagnosis_v2.json).
This identifies parser, synthesis and discussion problems; it does not isolate
the causal effect of learned routing. Future comparisons need a shared frozen
extraction policy and a consistent self-contained code contract, with fresh
plans for any executable or prompt changes.


A second independent offline pass evaluated all 32 saved baseline programs and
all 32 saved ST-EVO programs under identical parsing, scaffolds and the same
pinned isolated evaluator. Every program hash and pass/fail status matched:
baseline 28/32, ST-EVO common-parser diagnostic 24/32. The first diagnostic's
baseline fence count had inspected the completion object rather than its text;
all 32 baseline outputs were actually fenced. `diagnosis_v2.json` corrects this
fact while preserving the earlier record and both historical scores.

The paper's original v1 and pinned v5 Table 2 both report HumanEval 73.28% vanilla
versus 94.36% ST-EVO, using gpt-oss-120b. This project uses GPT-4o-mini, 32 historical
development tasks rather than the paper's listed 164 test tasks, and temperature
1 rather than the pinned v5's 0.1. Its controlled tool-free prompts omit the
release's public-example testing, successful-peer reuse and final-agent test
feedback. That omission is material to interpreting the observed regressions;
it is not evidence that enabling those mechanisms would guarantee a gain.
See the [original paper](https://arxiv.org/html/2602.14681v1#S5.T2),
[pinned revision](https://arxiv.org/html/2602.14681v5), and saved
[comparison record](../results/st_evo/humaneval_diagnosis_20261202_v1/paper_comparison.json).


## Frozen final-test lifecycle

The final-test adapter is separate from the historical development CLI:
`python -m experiments.st_evo_final --help`. Its decision lock is
`configs/st_evo_final.yaml`; the prepared packet is
`results/st_evo_final_test_v1/`, including a source/config snapshot, real MiniLM
embeddings for all final public questions, all six reused trained checkpoints,
partition audits, a fresh plan and an isolated evaluator preflight.

Final membership comes directly from the shared frozen 2,286-item loader.
HumanEval uses the active v2 **test-80** evaluator, and MMLU retains the exact
seed-888 test-153 identities. Checkpoint training and internal holdout roles are
reconstructed canonically, with no final-test key or normalized-question overlap.
Checkpoint bytes, weights, memory, popularity, optimizer and RNG evidence are
preserved. The original training prompt contract remains recorded; final
inference uses the newly versioned self-contained code contract without retraining.

Code extraction now matches the original single-agent parser: raw continuations
and a single enclosing fence are accepted; explanatory prose, multiple programs,
invalid syntax, refusals and truncations are not repaired. All peer code proposals
and final synthesis are instructed to keep required imports/nested helpers inside
the continuation and to honor public examples without extra input restrictions.
The historical strict parser and its recorded 18/32 result are unchanged.
Tools remain disabled. Prompt changes alone do not establish improved accuracy.

The snapshot can be checked without credentials using the project interpreter:

```sh
cd results/st_evo_final_test_v1/source_snapshot
PYTHONPATH=. /Users/vaelone/Desktop/dynamic-multi-agent/.venv/bin/python -m experiments.st_evo_final check --plan /Users/vaelone/Desktop/dynamic-multi-agent/results/st_evo_final_test_v1/plan
```

`embed`, `prepare`, `check`, and `preflight` perform no model inference. Preflight
checks all 80 test task IDs but executes only a separate synthetic addition
program in the pinned isolated container. The plan freezes 12 smoke questions
(first two per benchmark), 156 smoke calls, and at most 29,718 ordinary calls for
the complete cohort. Invalid intermediate protocol responses end the question
and remain false; known final invalids remain false. Unsafe usage/model/budget/
infrastructure states stop dispatch. No automatic retries, hidden-test feedback,
answer replacement, or test-driven updates occur.

A future explicitly funded launch uses separate `authorize` receipts for `smoke`
and `remaining`, bound to `phase=final_test`; `remaining` also requires operational
smoke review. The proposed $30 cap is enforced by the single run ledger's request
reservations. It is not a full-context completion guarantee or spending approval.
Use one writer/output root for this initial executor; independently launched roots
do not share a financial ledger. The corrected process-shared rate policy uses
actual dispatch time. No live smoke or final generation was performed here;
full-workload performance has not been demonstrated by the offline tests.

Offline verification for this ST-EVO final packet passed **96 unique tests**,
including optional official dependency parity with zero skips, plus four semantic
tamper checks. The frozen-source plan check and isolated synthetic evaluator
preflight passed. Ordered final membership exactly matches the existing DyTopo
and DySCo final cohorts. See
[the readiness record](../results/st_evo_final_test_v1/readiness.json). No final
model outputs, final-task program executions or funding receipts were created.


### ST-EVO final-test smoke and launch verification completed

On December 2, 2026 (America/Detroit), the user requested the remaining artifact
and launch checks, excluding budget planning. That instruction authorized only
the fixed twelve-question live final-test smoke. Its separate smoke receipt binds
the existing plan and stage; no remaining-stage receipt was created and the
budget configuration was not changed.

All twelve smoke questions are scored: **11 correct, zero invalid**, including
**2/2 HumanEval** programs passed in the pinned isolated test evaluator. AQUA-RAT
has one retained incorrect answer; no output was repaired or replaced. All 156
physical generation calls returned known usage, stopped normally and supplied
top-20 logprobs. Offline inspection recomputed entropy over the saved traces and
verified eligible training memory, checkpoint identities and shared-parser output
bindings. This is operational smoke evidence, not an estimate of full-cohort
accuracy or proof that the new prompt improves HumanEval generally.

Completed keyless resume added zero model calls, zero rate reservations and no
journal changes. Additional frozen-source synthetic recovery tests interrupted
after five committed responses and after all thirteen responses before outcome
commit; both recovered without duplicating responses or reservations. There are
now **98 unique unit/regression tests** passed, with zero optional official
dependency skips. Fresh artifact and evaluator preflight checks passed. Actual
rolling dispatch peaked at **18 RPM / 59,832 reserved TPM**, within the corrected
shared policy; every lease closed. All six checkpoint hashes and the source-bound
plan remain unchanged.

Current evidence: [final-test launch index](../results/st_evo_final_test_index.json)
and [launch verification](../results/st_evo_final_test_v1/launch_verification.json).
The earlier offline readiness record is preserved as preparation history. The
smoke counts toward the frozen final cohort, leaving **2,274** questions unstarted.
The operator exited successfully. Budget planning remains deferred per the user;
remaining-stage funding/authorization and full-workload scaling remain separate.
