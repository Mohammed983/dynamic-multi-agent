# ReWire: Dynamic Topology Adaptation for Scalable Multi-Agent Reasoning

**ReWire** is a research framework for studying **which LLM agents should communicate, and when**. Agents solve the same problem independently, exchange responses over a directed graph, and revise their answers across synchronized reasoning rounds. The proposed learned controller scores candidate communication edges so that the system can retain useful exchanges and reduce redundant context.

## Research paper

[**Read the ReWire paper (PDF)**](docs/paper/rewire.pdf)

**ReWire: Dynamic Topology Adaptation for Scalable Multi-Agent Reasoning**

Mohammed Almakrami, Ayan Nair, Vaelone Elankumaran, and Himanish Kolli.

CSE 585: Advanced Scalable Systems for Agentic AI, University of Michigan, Fall 2026. Course research paper.

The paper studies rule-based and learned controllers that adapt communication between reasoning rounds. Citation metadata is available in [CITATION.cff](CITATION.cff).

For paper Table 4, the committed [token metrics packet](results/paper_token_metrics_20261215/README.md)
includes all twelve methods' input/output token totals, per-question averages,
supporting usage records, and ready-to-paste LaTeX. No inference rerun or private
logs are needed to use or rebuild those tables.

This CSE 585 project includes a communication engine, fixed-topology baselines, a heuristic controller, benchmark-specific evaluation, and six research-framework integrations. Saved final comparison outcomes and the requested twelve-method single-worker timing study are complete; DySCo was subsequently excluded from the paper's evaluation scope. The teammate's MLP report describes real training and separate answer/code final-test studies, whose raw artifacts are not included in this clone. These results do not by themselves establish a learned-routing benefit over a matched baseline. Older readiness sections below retain their historical scope.

**Research background and evidence:** start with [research intentions](RESEARCH_INTENT_HANDOFF.md),
then the [completed technical handoff](PAPER_HANDOFF.md), and
[the teammate's MLP report](MLP_REPORT.txt). The technical handoff distinguishes
locally checked evidence, reported results, historical contracts and missing artifacts.

**Current dataset and evaluation decisions:** read
[the experiment protocol](docs/EXPERIMENT_PROTOCOL.md). Coding agents should
start with [AGENTS.md](AGENTS.md), which points to the same reference.

## Benchmark splits

Question text is downloaded into `data/` and is not part of a git clone. The
committed files below are the membership. Use them as written; do not draw a
new sample of the same size.

**Current final test is 580 questions**, locked in
[`configs/final_test_sample_580.yaml`](configs/final_test_sample_580.yaml):
100 each from GSM8K, AQUA-RAT, Multi-Arith, SVAMP, and the MMLU test-153, plus
all **80** HumanEval v2 test tasks. The 100-question draws exclude Monday poster
keys. HumanEval uses its entire test split, so its 20 poster tasks are included.
Each 100-question draw is one NumPy `default_rng(20261208)` permutation, taking
the first 100 keys after the poster keys are removed from the parent test order.

The parent pool is the **2,286-question** file
[`configs/final_test_cohort.yaml`](configs/final_test_cohort.yaml). It is the
source of this sample and the target of earlier final-test plans.
It is not the current test.

| Benchmark | Parent test pool | Current test |
|---|---|---|
| GSM8K | All **1,319** questions in the pinned published test split | **100** |
| AQUA-RAT | All **254** questions in the pinned published test split | **100** |
| Multi-Arith | All **180** records in the pinned ChilleD `test.json`, hashed in [`configs/arithmetic_sources.yaml`](configs/arithmetic_sources.yaml) | **100** |
| SVAMP | All **300** records in the pinned ChilleD `test.json`, hashed in the same file | **100** |
| MMLU | The **153** ordered IDs in [`configs/mmlu_test_153.yaml`](configs/mmlu_test_153.yaml) (ST-EVO seed 888). The published test pool has 14,042 questions | **100** of those 153 |
| HumanEval | The **80** task IDs under `split_membership.test` in [`configs/humaneval_sources_v2.yaml`](configs/humaneval_sources_v2.yaml) | all **80** |

That HumanEval file is also the active train/validation split: **60 train / 24
validation / 80 test**, with every task ID listed. The historical 282-question
cohort is earlier development evidence and is separate from this final test.

Three other files look like split definitions and serve a different role:

- [`configs/humaneval.yaml`](configs/humaneval.yaml) and [`configs/mmlu.yaml`](configs/mmlu.yaml) set `split: validation`. That chooses the partition for a local baseline run. It does not list final-test questions.
- [`configs/humaneval_sources.yaml`](configs/humaneval_sources.yaml) is the historical **82 / 32 / 50** HumanEval split. Current work uses `configs/humaneval_sources_v2.yaml`.
- [`configs/todycomm/training_membership_v2.yaml`](configs/todycomm/training_membership_v2.yaml) is TodyComm’s fitting sample: **32 train and 8 internal-development questions per benchmark**, taken from source training data. It is not the benchmark test split.

## Poster subset scores

The Monday poster uses the first 20 questions of each benchmark in the parent 2,286-question order: **120 questions**, locked in [`configs/poster_subset_120.yaml`](configs/poster_subset_120.yaml). Those 120 sit inside that parent pool. The 100 poster questions from the five sampled benchmarks are not part of the current test. The 20 HumanEval poster tasks are, because the current test includes the whole HumanEval test split. These scores were not used to tune anything.

The score sheet is [`results/POSTER_SUBSET_120.md`](results/POSTER_SUBSET_120.md). The same numbers are in [`results/poster_subset_120_scores.json`](results/poster_subset_120_scores.json). Search the repository for `POSTER_SUBSET_120`.

## Final-run readiness — December 2, 2026

**All six research frameworks are ready for final evaluation: AgentPrune,
DyTopo, DySCo, G-Designer, ST-EVO, and TodyComm.** TodyComm's readiness is the
December 4 reviewed final-test smoke. The December 2 packet below remains the
record for the other five.

The frozen comparison cohort contains **2,286 test questions**: GSM8K 1,319,
AQUA-RAT 254, Multi-Arith 180, SVAMP 300, the exact MMLU test-153, and HumanEval
v2 test-80. This is separate from the completed historical 282-question
development cohort.

- **AgentPrune:** final adapter, six real answer banks and offline preflight
  verified; 146 tests passed, with one explicit optional source-oracle skip.
- **DyTopo:** final plan, six task adapters, local encoder and isolated evaluator
  verified; 133 distinct checks passed.
- **DySCo:** final execution and recovery verified for **2,206 supported questions**.
  All **80 HumanEval tasks remain explicitly unsupported**. Its 16-worker
  candidate passed 99 offline checks; live timing remains paused.
- **G-Designer:** six trained checkpoints, all 2,286 public graphs and the
  16-worker final executor verified offline; 64 tests passed, no implementation
  blockers recorded in the current readiness packet.
- **ST-EVO:** six trained checkpoints, final embeddings and exclusions verified;
  98 tests passed. Its fixed **12-question final smoke completed: 11 correct,
  zero invalid, including 2/2 HumanEval**, using 156 calls. Keyless resume added
  no calls. Those saved answers count toward the final cohort; 2,274 remain.
- **TodyComm:** four trained heads, the frozen 2,286-question plan, and a reviewed
  **12-question final smoke (12 correct, including 2/2 HumanEval)**. The smoke
  used 288 committed responses plus one retained connection-timeout attempt.
  Those twelve answers count toward the final cohort; 2,274 remain unstarted.

**Prepared does not mean authorized to spend or already evaluated.** Launches
still require their separate funding/headroom checks; full-scale throughput is
not established by offline fixtures or ST-EVO's small smoke. This status covers
the six research frameworks, not every planned baseline. It makes no claim of
paper-score reproduction or demonstrated final-test accuracy improvement.

The [reviewed readiness summary](research/final_run_readiness_20261202/summary.json)
records plan IDs, evidence hashes, supported scope and remaining launch gates.
The [experiment protocol](docs/EXPERIMENT_PROTOCOL.md) remains authoritative.
Private checkpoints, API journals and approval receipts remain local.

## Motivation

Fully connected communication gives every agent access to every other agent's response. For N agents, this requires N(N − 1) directed edges per communication round. Repeated peer responses increase prompt length and token consumption, even when agents already agree.

A sparse graph reduces communication, but a fixed graph may omit a useful correction. This project investigates whether adapting edges from intermediate responses can improve the accuracy–communication tradeoff. The research question is whether a controller can identify helpful exchanges before seeing the reference answer—not simply whether fewer edges consume fewer tokens.

## System architecture

**Round 1 is independent reasoning.** Before each subsequent round, the system selects a graph and delivers messages from the completed previous round. An edge `A → B` means B receives A's previous response. Each agent also retains its own preceding response.

Inference currently executes sequentially, while completed-round snapshots enforce synchronized communication: an agent cannot see a neighbor's current-round answer. Graph updates affect the following reasoning round. Numerical and multiple-choice responses are voted; HumanEval uses one final synthesis call and separate isolated functional evaluation.

```mermaid
flowchart TD
    Q["Shared question"] --> I["Round 1: independent agents"]
    I --> S["Completed-round response snapshot"]
    S -->|More rounds| G["Select next communication graph"]
    S -.->|Dynamic mode: runtime edge features| C["Heuristic controller or MLP interface"]
    C -.->|Edge scores and selection| G
    G --> M["Route previous-round neighbor messages"]
    M --> R["Agents revise their own solutions"]
    R --> S
    S -->|Final round| V["Answer vote or code synthesis"]
    V --> E["Benchmark-specific evaluation and logging"]
    T["Reference answer: evaluation only"] --> E
```

The agent and controller interfaces do not receive reference answers. Offline training labels may use ground truth, but runtime edge features may not.

### Communication topologies

| Mode | Behavior | Edges for four agents, without self-loops |
|---|---|---:|
| `fully_connected` | Every agent sends to every other agent | 12 |
| `ring` | Each agent sends to the next agent | 4 |
| `static_sparse` | Fixed edges supplied in YAML | Configurable; baseline config has 3 |
| `empty` | No peer messages; later rounds allow self-revision | 0 |
| `heuristic` | Recomputes edges from disagreement, consensus support and lexical redundancy | Selected between rounds |
| `mlp` | Scores all candidate directed edges using a PyTorch MLP | Requires a checkpoint with training/validation provenance |

Dynamic controllers evaluate absent edges as well as existing ones, allowing additions and removals. Agent IDs are `0..N-1`; invalid nodes and unconfigured self-loops are rejected. Round 1 has zero active communication edges regardless of the selected topology.

### Controller signals

The feature extractor produces 12 values per candidate edge, covering answer agreement, consensus agreement, changes in answer support, within-agent response similarity across rounds, and between-agent response similarity. Availability masks distinguish missing temporal information from observed zero change.

Answer support is a consensus-based confidence **proxy**, not calibrated model confidence. Similarity uses word-token Jaccard overlap, not semantic correctness. Temporal changes become available only after two completed rounds, so at least three reasoning rounds are needed for them to affect a topology decision.

## Key features and implementation status

| Capability | Current status |
|---|---|
| Synchronized multi-round reasoning and directed message routing | Implemented, covered by offline tests, and exercised in the real GSM8K pilot |
| Fixed graphs and heuristic dynamic selection | Implemented and tested; no reported real-LLM heuristic performance study |
| Modular LLM backend | Provider-neutral interface with the official Google Gen AI adapter and an offline mock; Gemini used in the recorded experiments |
| Offline mock backend | Deterministic apple-problem fixture for routing tests; not a benchmark reasoning model |
| Configurable agent roles | Step-by-step solver, alternative solver, critical reasoner and independent verifier; opt-in, with fixed role order |
| GSM8K, AQUA-RAT, Multi-Arith, SVAMP, MMLU and HumanEval | Dataset loading, provenance, split separation and benchmark-specific evaluation; frozen arithmetic/MMLU/HumanEval preparation |
| Reproducible experiment artifacts | JSONL traces, frozen question manifests, configuration/source hashes and package-version records in dedicated runners |
| Usage and failure accounting | Provider-reported tokens, request latency, graph/message traces and durable failure journals in dedicated pilot/diagnostic runners |
| MLP and offline training code | Configurable ReLU MLP, checkpointing, paired-label interface and supervised fitting; genuine training data and research validation remain future work |

GSM8K uses numerical exact match. AQUA-RAT uses five-choice option labels; v2 requires a final line such as `Final answer: B`. Voting selects the most frequent parsed answer (plurality): numeric ties choose the smallest numerical value, while option ties choose alphabetically. Missing or invalid answers abstain. References never determine the winning agent.

GSM8K training/validation partitions are formed before subset selection. AQUA-RAT retains its native train/validation/test partitions. Multi-Arith and SVAMP preserve pinned published test membership and derive validation from eligible training data, with an explicit overlap-exclusion audit. MMLU uses auxiliary training, published validation/test, and a separate reserved dev pool, with audited development exclusions and A-D answers. The harder-question diagnostic freezes a question-text-only complexity selection; it does not select items based on which topology performs better. This proxy is not a validated measure of difficulty. HumanEval now uses a frozen custom 60/24/80 task split (v2) and isolated functional tests after generation; historical v1 studies retain their original 82/32/50 split. Its code features use an explicitly labeled AST proxy.

## Preliminary experimental results

The planned benchmark comparison set is recorded in [Benchmark comparison baselines](docs/benchmark_comparison_baselines.md): 3 single-agent/independent reasoning baselines, 4 communication topology baselines, and 6 research methods (13 total).

[ST-EVO integration](docs/st_evo.md) provides a controlled release-based workflow,
offline official-code parity tests, and separately gated training/evaluation on
the frozen validation cohort. All six benchmark checkpoints completed real training, the historical 282-question
development run is complete, and a separate final-test adapter passed its fixed
12-question live smoke. See the readiness section above for scope and launch gates.

Both studies below used the recorded model ID `gemini-3.5-flash-lite` with minimal thinking. These are small validation-set experiments, not final held-out evaluations.

### GSM8K: fixed-topology pilot

The same **10 frozen questions** were evaluated with four agents and three rounds per topology. Agents used generic reasoning prompts and a 512-token output cap. Round 1 was independent; communication occurred before rounds 2 and 3.

| Topology | Final accuracy | Input tokens | Output tokens | Edges in rounds 1 / 2 / 3 |
|---|---:|---:|---:|---|
| Fully connected | 10/10 (100%) | 75,200 | 22,498 | 0 / 12 / 12 |
| Ring | 10/10 (100%) | 44,002 | 22,175 | 0 / 4 / 4 |

The ring used **41.5% fewer input tokens**: `(75,200 − 44,002) / 75,200`. Both configurations were already correct after round 1, and no extracted agent answers changed across subsequent rounds. The pilot therefore showed a ceiling effect; it did not demonstrate communication-driven error correction or establish equivalent performance beyond these ten questions.

Token figures cover successful calls. The run required 240 successful responses and one additional HTTP 504 attempt, whose token usage is unknown. That timeout is excluded from the token comparison.

Source: [GSM8K pilot summary](results/gemini_10_question_pilot_summary.json).

### AQUA-RAT v2: independent-reasoning diagnostic

This was **not a communication-topology experiment**. Four role-specific agents answered the same harder-question cohort independently, with one round, zero edges and a 2,048-token output cap. Of 20 frozen validation questions, 16 completed, one was partial and three were not attempted; the run stopped after 66/80 generation attempts.

| Agent or aggregate | Correct on 16 completed questions | Accuracy |
|---|---:|---:|
| Step-by-step solver | 14/16 | 87.50% |
| Alternative solver | 14/16 | 87.50% |
| Critical reasoner | 15/16 | 93.75% |
| Independent verifier | 14/16 | 87.50% |
| System majority/plurality vote | 14/16 | 87.50% |

| Agreement diagnostic | Completed questions |
|---|---:|
| Agent disagreement | 3/16 (18.75%) |
| At least one label-correct and one label-incorrect agent | 3/16 (18.75%) |
| Unanimously label-correct | 13/16 (81.25%) |
| Unanimously label-incorrect | 0/16 |

Two system votes were tied 2–2; alphabetical tie-breaking matched the reference once and missed it once. The incomplete item is excluded from the 16-question accuracy denominator. Its second agent reached `MAX_TOKENS`; the backend rejected the truncated response and halted further requests.

**Answer-option/key consistency caveat:** the analysis flags questions whose stated arithmetic yields an answer absent from the displayed options, including the interrupted mixture question. Scores above retain the original benchmark labels, without rescoring or removing flagged items. They measure label agreement, not independently adjudicated mathematical correctness.

The AQUA-RAT and GSM8K results differ in dataset, prompts, roles, output limits, round count, sample size and completion. **They are not a controlled cross-dataset comparison and do not establish a benefit from communication or role diversity.**

Sources: [AQUA-RAT midterm report](results/aqua_v2_midterm.md) · [machine-readable analysis](results/aqua_v2_midterm.json).

## Installation and usage

### Single-agent GPT-4o-mini sanity check

The separate [single-agent POC workflow](docs/gpt4o_mini_single_agent_poc.md)
prepares up to 50 validation questions per benchmark (32 for HumanEval), with one
answer per item, a 12-question smoke stage, durable recovery, offline scoring,
and a proposed $1 study-wide budget. Preparation/checking require no API key;
live execution requires a fresh explicit funding/spending receipt. **An API key
alone does not provide funded access.** The single-agent CLI defaults to the
OpenAI config; its original body-continuation prompt and $1 per-study budget are
restored.

The [reasoning modes workflow](docs/reasoning_modes.md) compares explicit Vanilla,
CoT, and Self-Consistency modes on those same frozen validation questions.
Self-Consistency uses five configurable independent CoT samples per question,
excludes HumanEval, and breaks a tied vote by the smallest number or the earliest letter. Reports
track accuracy, input/output tokens, physical API calls, and inference cost per
mode. This is a new study with a separate plan and authorization; historical
concise-explanation results keep their original labels.

### Environment setup

Use **Python 3.11+**. Dependencies are specified in [requirements.txt](requirements.txt): the Google Gen AI SDK, NetworkX, PyTorch, Hugging Face Datasets, NumPy, pandas, scikit-learn, python-dotenv, PyYAML and pytest. Version ranges are provided rather than an exact dependency lock. Supported backends are `gemini` for real inference and `mock` for offline routing tests.

From the repository root in Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

In VS Code, select `.venv\Scripts\python.exe` as the Python interpreter. If activation is unavailable, replace `python` in subsequent commands with `.\.venv\Scripts\python.exe`. On macOS/Linux, create the environment with `python3 -m venv .venv` and activate it with `source .venv/bin/activate`.

### Offline tests and topology demos

No API key is needed for these commands:

```powershell
# Skip the existing test that fits a synthetic MLP; run all other offline tests.
python -m pytest -q -k "not test_training_pipeline_and_leakage_guard"

# Four agents, two rounds, deterministic apple-problem fixture.
python -m experiments.run_baseline --backend mock --topology fully_connected --output results/demo_full.jsonl
python -m experiments.run_baseline --backend mock --topology ring --output results/demo_ring.jsonl
python -m experiments.run_baseline --backend mock --topology static_sparse --output results/demo_sparse.jsonl
python -m experiments.run_baseline --backend mock --topology empty --output results/demo_empty.jsonl

# Heuristic graph selection between three rounds.
python -m experiments.run_dynamic --backend mock --topology heuristic --rounds 3 --output results/demo_heuristic.jsonl

python -m experiments.summarize results/demo_full.jsonl results/demo_ring.jsonl
```

The mock supports only the supplied apple question. Its tokens are whitespace estimates and its latency is local execution time; neither represents API consumption or real reasoning. The baseline CLI appends JSONL, so use fresh output names to avoid mixing repetitions.

Offline coverage includes graph validation, routing, synchronized rounds, edge changes, feature masks, extraction/voting, reference isolation, mocked provider responses, approval guards and interrupted-run accounting. Passing these tests does not validate real-LLM reasoning or controller quality.

### API configuration

Create a local `.env` from [.env.example](.env.example) without replacing an existing file, then supply your Gemini API key:

```dotenv
GEMINI_API_KEY=
GEMINI_MODEL=gemini-3.5-flash-lite
```

`GEMINI_API_KEY` is required only for real inference; offline tests and mock demos need no key. `GEMINI_MODEL` supplies a default when YAML does not specify a model. The experiment YAML takes precedence, including the explicit `gemini-3.5-flash-lite` configuration. Never put real credentials in YAML, result files or version control. `.env` remains ignored by [.gitignore](.gitignore).

| Configuration | Purpose |
|---|---|
| [baseline.yaml](configs/baseline.yaml) | Offline default; agent count, rounds, graph edges and controller thresholds |
| [gemini.yaml](configs/gemini.yaml) | Gemini 2.5 adapter configuration |
| [gemini_3_5_flash_lite.yaml](configs/gemini_3_5_flash_lite.yaml) | Model/settings used by the Gemini smoke and pilot tooling |
| [diverse_roles.yaml](configs/diverse_roles.yaml) | Four fixed reasoning strategies, mapped to nodes 0–3 |
| [diagnostic_aqua.yaml](configs/diagnostic_aqua.yaml) | Original independent diagnostic, 1,024-token cap |
| [diagnostic_aqua_v2.yaml](configs/diagnostic_aqua_v2.yaml) | Revised frozen-cohort diagnostic, concise final-option prompts and 2,048-token cap |

Roles are opt-in through `--roles-config configs/diverse_roles.yaml` on the baseline CLI. The v2 diagnostic selects its roles and prompt style through its configuration. Generic default agent behavior remains unchanged.

### Reproduce the recorded analysis without API calls

With the full local audit artifacts present, regenerate the AQUA-RAT tables and JSON under a new prefix:

```powershell
python -m experiments.analyze_diagnostic_v2 --output-prefix results/aqua_v2_midterm_reproduced
```

The analyzer recomputes choices and votes from returned text, reconciles call journals, checks stored evaluations and records source hashes. It refuses existing output names. It specifically analyzes the archived 66-request snapshot; a later continuation requires a separately reviewed analysis.

The full audit additionally requires three local-only files: `independent_diagnostic_aqua_v2_calls.jsonl`, `independent_diagnostic_aqua_v2_plan.json` and `independent_diagnostic_aqua_v2_state.json`, at their original paths in `results/`. These contain internal request/provenance metadata and are intentionally ignored by Git. The command therefore needs the preserved local artifact set; a public checkout alone is insufficient for full journal reconciliation. Public reports, summary metrics, original outcomes and frozen question/reference files remain available separately. No API request is made to recover missing artifacts.

### Multi-Arith and SVAMP preparation

The `multi_arith` and `svamp` adapters use pinned **ChilleD published releases**,
matching the dataset sources identified by Guided Topology Diffusion. These are
release-specific partitions, not a claim that every distribution uses these splits:

- Multi-Arith: 420 published training records and **180 unchanged test records**.
- SVAMP: 700 published training records and **300 unchanged test records**.

Source revisions, file checksums and expected counts are tracked in
[`configs/arithmetic_sources.yaml`](configs/arithmetic_sources.yaml). Multi-Arith
maps `question` / `final_ans`; SVAMP combines `Body` and `Question` and scores
`Answer`. Equations, answers and type labels never enter runtime question artifacts.
Both adapters reuse the existing numeric prompts, exact-match evaluator and vote.

Preparation derives validation from 20% of **eligible published training records**,
using partition seed 42. Exact normalized duplicate question groups remain together.
The published Multi-Arith training/test releases share six normalized question texts;
matching training records are excluded and individually reported, while every test
record is preserved. Remaining duplicate records are retained and reported. SVAMP
has no normalized training/test overlap in the pinned release. The generated
`splits.json` records actual counts, exclusions and cross-benchmark overlaps.
Normalization detects exact text duplicates after NFKC, case folding and whitespace
collapsing; it does not establish freedom from paraphrase/template contamination.

Partition membership and subset ordering are separate: changing `--selection-seed`,
the run seed, topology or subset limit never changes training/validation membership.
Use a fixed preparation for the entire study. Cross-benchmark overlap must also be
considered before a future pooled-controller or transfer experiment.

Run the following from the repository root (use `.venv/bin/python` on macOS/Linux
or the activated environment's `python`). Only `fetch` downloads public data;
the other commands are offline and do not access credentials or LLM providers:

```sh
python -m experiments.prepare_arithmetic fetch
python -m experiments.prepare_arithmetic prepare --output data/prepared/arithmetic_v1
python -m experiments.prepare_arithmetic check --prepared-data data/prepared/arithmetic_v1

# Freeze an initial 40-question training cohort; this is not paired-label collection.
python -m experiments.prepare_arithmetic plan --prepared-data data/prepared/arithmetic_v1 --config configs/multi_arith.yaml --split train --limit 40 --output results/multi_arith_train_plan.json

# Freeze complete validation/test cohorts; no inference is performed.
python -m experiments.prepare_arithmetic plan --prepared-data data/prepared/arithmetic_v1 --config configs/svamp.yaml --split validation --all --output results/svamp_validation_plan.json
python -m experiments.prepare_arithmetic plan --prepared-data data/prepared/arithmetic_v1 --config configs/multi_arith.yaml --split test --all --output results/multi_arith_test_plan.json
python -m experiments.prepare_arithmetic check --plan results/multi_arith_test_plan.json
```

Preparation writes question/reference JSONL for all three partitions of both
benchmarks, a split manifest, and a completion manifest with hashes. It refuses
existing output directories. Checking requires the retained pinned raw cache and
source lock and reconciles records with those sources, not just stored hashes.
Keep the complete preparation together; paths are local absolute paths. To move
the study to another machine, fetch the same lock and regenerate preparation and
plans there, then compare membership. No raw datasets or private run artifacts
are newly published by these commands.

Experiment plans freeze cohort order, model/settings, roles, source code and package
versions. They default to `empty`, `ring`, and `fully_connected`. They report
`questions × agents × rounds × topologies` generation requests and aggregate output
caps, excluding metadata/recovery calls. They do not verify current model access,
quota or billing and do not authorize inference. A training budget of 40 questions
is only a starting point; nested subsets support later training-size studies.

After separately verifying current access and configuring the existing Gemini
generation gates, a prepared plan can be consumed by the baseline runner:

```sh
python -m experiments.run_baseline --prepared-plan results/multi_arith_test_plan.json --topology ring --output results/multi_arith_test_ring.jsonl
```

The runner rejects changed data/settings, requires a topology listed in the plan
and a fresh result path, and records the plan/cohort/preparation hashes. It does
not provide generalized full-run recovery; a failure may leave an empty or partial
output which must not be appended/replayed automatically. The example configs
deliberately leave free-tier confirmation false and quotas unset. Make a new plan
after changing experiment settings. Existing historical approval/recovery scripts
remain specific to their archived pilots.

For direct nonprepared-plan selection, both new adapters also support
`--prepared-data data/prepared/arithmetic_v1 --benchmark multi_arith --split validation
--all`; `--all` is mutually exclusive with an explicit `--limit`. Use frozen
experiment plans for reported comparisons. Keep test results out of checkpoint,
threshold and feature selection. Controller training and real baseline runs are
separate milestones.

### MMLU preparation and subject reporting

The current final evaluation selects the **153 specific ST-EVO seed-888 test
questions** locked in [configs/mmlu_test_153.yaml](configs/mmlu_test_153.yaml).
See [the current protocol](docs/EXPERIMENT_PROTOCOL.md) for identity/provenance
checks and the distinction from historical development cohorts. The full
14,042-row source pool described below remains intact; full-pool preparation
and older full-pool plans do not override the current 153-question target.

MMLU uses the pinned `cais/mmlu` `all` release recorded in
[`configs/mmlu_sources.yaml`](configs/mmlu_sources.yaml). Its designated source
roles are retained: `auxiliary_train` becomes project `train`, published validation
supports model selection, and published test is final evaluation. Dev remains a
separate reserved pool for potential demonstrations. **No few-shot demonstrations
are inserted into prompts, and no training budget is chosen.** Planning defaults
to the complete eligible partition; only an explicit `--limit` requests a subset.

The pinned source contains 99,842 auxiliary training, 285 dev, 1,531 validation,
and 14,042 test records. An indexed audit groups normalized stems and choice-text
sets, independent of option ordering and reference labels. Test takes precedence
over validation, then reserved dev, then training. In this release, 28 validation
and six dev records duplicate higher-priority tasks. Effective counts are:

- **Training: 99,842**, all from auxiliary training. Subjects are unavailable and
  are explicitly recorded as null; these are questions from other multiple-choice
  datasets, not 99,842 additional subject-labeled MMLU evaluation questions.
- **Validation: 1,503**, after 28 recorded exclusions.
- **Test: all 14,042 published records**, with membership unchanged.
- **Reserved dev: 279**, after six recorded exclusions; never selectable as training.

Within-split duplicates, same-stem/different-choice tasks, and conflicting keys
are reported. The pinned source has one duplicate-task reference conflict; no key
is changed or independently adjudicated. Normalization cannot establish freedom
from paraphrases, shared templates or pretraining contamination.

Questions retain four choices in source order. MMLU enforces A-D in prompts,
parsing, votes and controller agreement/support features. Invalid E answers abstain;
ties remain alphabetical. AQUA-RAT keeps A-E, and the 12-feature MLP schema is
unchanged. This generated-answer multi-agent protocol is not the original
few-shot/answer-likelihood evaluation and is not automatically comparable with
related papers' smaller MMLU cohorts.

```sh
python -m experiments.prepare_mmlu fetch
python -m experiments.prepare_mmlu prepare --output data/prepared/mmlu_v1
python -m experiments.prepare_mmlu check --prepared-data data/prepared/mmlu_v1

# Full eligible pools; these commands only prepare plans, not rollouts or training.
python -m experiments.prepare_mmlu plan --prepared-data data/prepared/mmlu_v1 --config configs/mmlu.yaml --split train --output results/mmlu_train_plan.json
python -m experiments.prepare_mmlu plan --prepared-data data/prepared/mmlu_v1 --config configs/mmlu.yaml --split validation --output results/mmlu_validation_plan.json
python -m experiments.prepare_mmlu plan --prepared-data data/prepared/mmlu_v1 --config configs/mmlu.yaml --split test --output results/mmlu_test_plan.json
python -m experiments.prepare_mmlu check --plan results/mmlu_test_plan.json
```

Only `fetch` downloads public files. The remaining operations require the retained
verified local cache, use no credentials/provider clients, refuse overwrite, and
reconcile prepared questions and references against source bytes. Reserved-dev
files are separate audit artifacts. Plans record subject coverage (or missing
subject counts), all settings, hashes and request estimates. The full test plan
with four agents, two rounds and empty/ring/fully-connected configurations implies
**337,008 generation requests**; preparing it does not issue those requests.

After separate current-account checks, existing generation gates and a reviewed
execution decision, consume a plan using the same baseline runner:

```sh
python -m experiments.run_baseline --prepared-plan results/mmlu_test_plan.json --topology ring --output results/mmlu_test_ring.jsonl
python -m experiments.summarize_mmlu results/mmlu_test_ring.jsonl --plan results/mmlu_test_plan.json --output results/mmlu_test_ring_summary.json
```

The summary recomputes votes/correctness, reconciles supplied plan membership,
reports missing IDs, and separates incompatible experiment settings/cohorts. It
reports question-weighted accuracy, per-subject counts/accuracy, secondary
unweighted mean across represented subjects, invalid answers, tokens, latency,
and mean active edges by round. Partial/sample results are labeled explicitly;
without a plan, completeness is unverified. Duplicate IDs within an experiment
group are rejected. Output artifacts refuse overwrite.

Shared experiment planning now lives in `src/experiment_plan.py`, while arithmetic
entrypoints remain compatible wrappers. Existing arithmetic data preparations keep
their membership and still check. Any old source-bound experiment plans need new
output names and regeneration after code changes; fingerprint checks are retained.
Live experiments, paired-label collection, and controller training remain
separate milestones. See [the implementation plan](docs/mmlu_implementation_plan.md).

### HumanEval: preparation and isolated evaluation

HumanEval v2 is prepared for future controller experiments with **60 training,
24 validation, 80 test tasks**. The versioned lock explicitly freezes membership
derived from the original seed-42 order: all 50 old test tasks plus 30 old training
tasks form the new test set. None of the 32 previously evaluated validation tasks
enters testing; 24 remain validation and eight move to training. The old
82/32/50 preparation and historical real-model validation studies remain intact.
No controller-training data have been collected. Report held-out results as a
custom HumanEval subset, rather than the standard complete 164-task benchmark.
Source revision/checksum and task membership are recorded in the preparation.
The original function scaffold is preserved exactly. Tests and reference solutions
are stored separately and never supplied to reasoning agents or synthesis.

```sh
python -m experiments.prepare_humaneval fetch
python -m experiments.prepare_humaneval prepare --output data/prepared/humaneval_v2
python -m experiments.prepare_humaneval check --prepared-data data/prepared/humaneval_v2
```

For macOS, the local setup used here is a dedicated Colima Linux VM, with no host
folder mounts or change to the active Docker context. An existing local Linux
Docker Desktop context also works; set its name in `configs/humaneval.yaml`.
Setup is explicit and only needed when the runtime/image is absent:

```sh
brew install colima docker
colima start humaneval --cpu 2 --memory 2 --disk 12 --mount none --activate=false --ssh-config=false
# Pull the exact base recorded in configs/humaneval_image.yaml before building.
docker --context colima-humaneval pull python:3.11.14-slim-bookworm@sha256:65a93d69fa75478d554f4ad27c85c1e69fa184956261b4301ebaf6dbb0a3543d
python -m experiments.humaneval_runtime build
python -m experiments.humaneval_runtime preflight
```

The builder sends only the three evaluator source files to Docker and writes the
immutable local image ID to the configuration. Build before freezing plans. Image
or evaluator changes require a fresh build and plans. Each evaluated candidate
gets a fresh non-root container with network disabled, a read-only root, no host
mounts, dropped capabilities, one CPU, 512 MiB memory, 64 processes, a 64 MiB
scratch filesystem, 64 KiB captured output, and a three-second execution deadline.
The outer container deadline is 30 seconds. Runtime/image absence stops evaluation;
there is no automatic installation, VM startup, image pull, or host execution.

```sh
python -m experiments.prepare_humaneval plan --prepared-data data/prepared/humaneval_v2 --config configs/humaneval.yaml --split train --output results/humaneval_v2/train_plan.json
python -m experiments.prepare_humaneval plan --prepared-data data/prepared/humaneval_v2 --config configs/humaneval.yaml --split validation --output results/humaneval_v2/validation_plan.json
python -m experiments.prepare_humaneval plan --prepared-data data/prepared/humaneval_v2 --config configs/humaneval.yaml --split test --output results/humaneval_v2/test_plan.json
```

Planning defaults to the full partition. With four agents and two rounds, each task
uses eight reasoning calls plus one synthesis call. Across empty/ring/fully
connected comparisons, the v2 train/validation/test plans contain 1,620/648/2,160
planned generation calls respectively. These are estimates, not issued requests.
Planning makes no provider calls and does not authorize live execution.

After the live-run access/quota checks described below, generation, evaluation,
and reporting are separate steps, each with fresh output paths:

```sh
python -m experiments.run_baseline --prepared-plan results/humaneval_v2/test_plan.json --topology ring --output results/humaneval_test_ring.jsonl
python -m experiments.evaluate_humaneval results/humaneval_test_ring.jsonl --plan results/humaneval_v2/test_plan.json --output results/humaneval_test_ring_evaluated.jsonl
python -m experiments.summarize_humaneval results/humaneval_test_ring.jsonl results/humaneval_test_ring_evaluated.jsonl --plan results/humaneval_v2/test_plan.json --output results/humaneval_test_ring_summary.json
```

Every agent uses the same continuation instruction. The final synthesizer receives
the unchanged scaffold and final responses in agent-ID order, with the same model
and output budget across topologies. It returns a function-body continuation.
One enclosing Python fence is accepted; indentation is preserved and invalid or
ambiguous output is recorded without repair or regeneration. No code runs during
reasoning or synthesis, and generation records remain unscored until isolated
evaluation. Synthesis tokens and latency count toward system cost. Reports show
pass@1, confidence intervals, planned/generated/evaluated counts, missing IDs,
failure classes, costs, and communication; agent count does not constitute pass@k.
Infrastructure outcomes remain unknown and halt evaluation. The calls journal
preserves successful calls in unfinished questions and provider failures.

The 12 controller features retain their shape but use `python_ast_v1` for code
agreement. Formatting/comments are ignored; names, literals, and operations remain.
Different correct programs may disagree and matching programs may share a bug.
This is a research concern to revisit, with code-specific checkpoint provenance
required. It has not been validated as a predictor of useful communication.

Local acceptance checks use synthetic programs and original reference solutions:

```sh
python -m pytest -q
RUN_HUMANEVAL_CONTAINERS=1 python -m pytest tests/test_humaneval_containers.py -q
python -m experiments.humaneval_runtime sanity --prepared-data data/prepared/humaneval_v2 --output results/humaneval_canonical_sanity.jsonl
```

All 164 original solutions passed the isolated sanity check on Linux arm64/Python
3.11.14. This verifies evaluator compatibility and is **not model performance**.
Ordinary tests skip container integration unless explicitly enabled. Preparation,
plans, generations, and evaluation outputs refuse overwrite. See the
[implementation plan](docs/humaneval_implementation_plan.md) for decisions and
remaining research concerns. Colima can be stopped explicitly when no longer used:
`colima stop humaneval`.

### Agent reasoning snapshots

Completed rounds can be captured, saved, and restored offline for independent
continuation branches. Restoration preserves the exact question, roles, histories,
prompt options, and generation settings; operational pacing/limits may change.
See [the snapshot guide](docs/snapshots.md) for the Python API, offline example,
compatibility checks, and accounting limits. Prepared-run recovery remains separate.

### Prepared-run progress and recovery

Prepared Multi-Arith, SVAMP, MMLU, and HumanEval runs now save a plan-bound execution
manifest, durable per-call journal, question/session progress, and an exclusive
writer lock. Inspect progress and known/unknown usage offline:

```sh
python -m experiments.inspect_execution results/YOUR_RUN.jsonl
```

Use `--resume` with the original prepared-run command to skip completed questions.
Failed or ambiguous questions require an explicit `--restart-item ITEM_ID` for
whole-question restart; earlier attempts and their costs remain recorded. There
are no automatic retries. See [the execution and recovery guide](docs/reliable_execution.md)
for commands, artifact schemas, accounting limits, and stale-lock troubleshooting.
Failed-call tokens are retained only from attributable current-call usage; stale
or ambiguous response state remains unknown. Known totals are lower bounds when
unknown attempts exist, and historical evidence is never rewritten automatically.
Plans created before source changes must be regenerated under fresh names; never
edit historical hashes. Legacy runs without the new manifest retain their existing
recovery workflows. Live-access requirements below still apply.

### Paired snapshot experiments

Prepared train/validation collections can capture independent source snapshots,
execute one-round edge interventions, recover individual branches, and export
verified signed-utility examples. Planning, inspection, scoring, export, and a
completed resume run offline. See [the paired collection guide](docs/paired_collection.md)
for exact commands, evidence contracts, recovery examples, costs, and verified
training. Start with [the paired configuration](configs/paired_collection.yaml).
The paired `score --plan PATH --output DIR` command validates that the supplied
plan matches the stored collection's logical identity before writing scores;
export intentionally uses the stored collection alone.

### Live experiments and approval

**Verify current account access, model availability, billing status and remaining quota before requesting a live run. Use a fresh, plan-bound approval receipt for research experiments.** A historical YAML confirmation or old receipt is not a current account check.

The dedicated [diagnostic runner](experiments/run_diagnostic.py) separates preparation, local preflight, execution and reporting. Its local preflight makes no Gemini calls:

```powershell
python -m experiments.run_diagnostic preflight --config configs/diagnostic_aqua_v2.yaml
python -m experiments.run_diagnostic --help
```

A new diagnostic trial needs a separate configuration/output prefix, frozen question/reference manifests and a reviewed plan. The `run` action requires `--config` and `--approval-file`. The receipt must contain `approved`, `plan_sha256`, `free_tier`, `billing_disabled`, `remaining_daily_requests` and `checked_at`; approval and access flags must be true, the hash must match the exact plan, and the timezone-aware UTC confirmation must be less than one hour old.

For an 80-request diagnostic, at least **100 remaining daily requests** are required: 80 planned plus a 20-request reserve. The current diagnostic caps are 12 RPM, 200,000 conservative input TPM and at least 5.1 seconds between starts. Confirm that these fit the current project limits. Free-tier/billing and project-wide quota require an operator check in AI Studio; model metadata alone cannot attest them. The backend does not enable billing or select a paid fallback.

The archived v2 prefix already contains attempts. The runner intentionally refuses re-execution, overwrites and automatic replay. Do not delete existing logs to bypass these guards. Source, configuration, roles and data hashes are checked before live execution. Truncation, quota/authentication errors and unknown usage halt the diagnostic without mock substitution.

The lower-level `run_baseline` CLI supports `--backend gemini` and `--backend mock` but does **not** enforce approval receipts; use the dedicated Gemini experiment runners for guarded research runs. No live API command is part of the offline quick start. Provider cleanup changes source fingerprints, so historical approvals cannot authorize the changed code: prepare a new reviewed plan for any future live run rather than updating old hashes.

## Repository structure

```text
dynamic-multi-agent/
├── README.md
├── CITATION.cff                # Project and preferred paper citation
├── docs/paper/rewire.pdf        # ReWire course research paper
├── requirements.txt
├── pytest.ini
├── configs/                    # Baselines, backend settings, roles and diagnostics
├── src/
│   ├── agents.py               # Prompts, response histories and reasoning roles
│   ├── runner.py               # Synchronized multi-round execution
│   ├── topology.py             # Directed graph construction and validation
│   ├── communication.py        # Previous-round message routing
│   ├── llm_client.py           # Provider-neutral backend protocol and mock fixture
│   ├── gemini_client.py        # Gemini adapter, usage accounting and pacing
│   ├── features.py             # Candidate-edge features and availability masks
│   ├── controllers/            # Heuristic and MLP selection interfaces
│   ├── benchmarks.py           # Five benchmark adapters and shared selection
│   ├── arithmetic_data.py      # Pinned sources, grouped splits and integrity checks
│   ├── arithmetic_plan.py      # Compatibility wrapper for arithmetic plans
│   ├── experiment_plan.py      # Shared frozen cohorts/settings and estimates
│   ├── mmlu_data.py            # Pinned MMLU sources, native roles and audits
│   ├── mmlu_reporting.py       # Offline subject and cohort summaries
│   ├── evaluation.py           # Numeric/option extraction, voting and scoring
│   ├── roles.py                # Ordered role configuration
│   ├── difficulty.py           # Question-only complexity selection
│   ├── diagnostics.py          # Independent-agent agreement and error metrics
│   ├── training.py             # Offline paired labels and supervised fitting
│   └── pilot.py                # Durable JSONL logging shared by Gemini runners
├── experiments/                # Baseline/dynamic CLIs, guarded pilots, diagnostics,
│                               # recovery tools and offline analysis
├── tests/                      # Offline unit and regression tests
├── data/                       # Local dataset caches and frozen input artifacts
└── results/                    # JSONL traces, plans, summaries and reports
```

Dataset caches are local; the frozen GSM8K input `data/pilot_questions.jsonl` is explicitly allowlisted for reproducibility. For results, [.gitignore](.gitignore) uses an explicit allowlist for reviewed reports, summary metrics, original/canonical outcomes, frozen question/reference files and selected provenance records. Other results—including approvals, account-access confirmations, API journals, execution states and recovery bookkeeping—remain local and ignored. The README's result links target the public allowlist; allowlisting does not stage, commit or publish a file.

Use `gemini_10_question_pilot_final.jsonl` for the canonical 20 GSM8K question/topology outcomes. The original `gemini_10_question_pilot.jsonl` retains 37 historical snapshots/revisions and must not be averaged as 37 independent trials. Original AQUA-RAT v1 and v2 outcomes are retained separately, including incomplete/not-run statuses.

Historical artifacts bound by SHA-256 records retain their exact bytes, paths and recorded provider metadata. The `openai/gsm8k` identifier is a Hugging Face dataset namespace, not an inference backend; it requires neither an OpenAI key nor the OpenAI SDK. Historical `real_pilot_plan.json` and `real_pilot_references.jsonl` files remain because the Gemini pilot uses their frozen dataset provenance and labels. The general baseline runners retain their original Gemini/mock scope; the explicit OpenAI single-agent POC is separate. Keep credentials and access receipts private; review metadata before publishing additional artifacts.

## Research roadmap

1. **Study communication on harder questions.** Review benchmark option/key consistency, then compare peer communication against empty-graph self-revision with matched questions, roles, model settings and budgets.
2. **Collect genuine edge-utility labels.** Restore a frozen response snapshot and compare paired continuations with and without one candidate edge. Repeat interventions across training questions and context graphs; retain rollout traces and separate validation questions. Ground truth is permitted only for offline labeling/evaluation.
3. **Train and validate the MLP.** The current fitting target is whether adding an edge improves correctness; neutral and harmful outcomes share the nonpositive class. Assess label balance, variance, calibration and question-level generalization before interpreting predictions as useful edge scores.
4. **Compare learned, heuristic and fixed policies.** Evaluate accuracy, token usage, latency and active edges on held-out questions. Study edge interactions and broader benchmarks only after the single-edge methodology is established.

The paired-label and fitting code provides a starting point, not a completed data-collection study. Edge utility depends on the surrounding graph and other agents' behavior; interacting edges complicate attribution. A checkpoint's provenance flag is a software guard, not evidence of scientific validity.

## Current Challenges & Future Directions

- **Small, preliminary samples:** ten GSM8K questions per topology and sixteen completed AQUA-RAT questions do not establish general performance or statistical superiority.
- **Initial ceiling effect:** GSM8K votes were correct before communication, leaving no observed accuracy errors for later rounds to correct.
- **Incomplete AQUA-RAT execution:** output truncation stopped both diagnostic versions; the v2 150-word instruction is not a hard generation-length constraint. Completed-prefix analysis may be biased.
- **Benchmark quality:** reported answer-option/key inconsistencies require review. Current accuracy remains agreement with the supplied reference labels.
- **No demonstrated learned-controller benefit:** no MLP has been trained and validated on genuine edge-utility data, and no dynamic-controller accuracy improvement has been shown.
- **Approximate controller signals:** lexical similarity and consensus support can reflect shared mistakes; diverse role prompts do not guarantee independent errors.
- **Reproducibility and latency:** frozen inputs and recorded settings do not guarantee identical hosted-model responses. Execution is sequential, and request latency differs from wall time including pacing.
- **HumanEval scope:** isolated functional evaluation is implemented on a custom task split. The v2 80-task test pool changes by 1.25 percentage points per outcome. AST agreement is a structural proxy, not behavioral equivalence; its usefulness needs validation before learned-controller claims.

### DyTopo paper-grounded protocol

The opt-in [DyTopo workflow](docs/dytopo.md) adds descriptor-based semantic routing,
separate public/private channels and manager-controlled rounds on the frozen
282-question cohort. It is a documented adaptation; official-code parity remains
unverified. Use `python -m experiments.dytopo --help` for offline preparation,
local encoder verification, durable execution and scoring. Paid smoke/full runs
require their own plan-bound funding receipt; implementation tests make no
inference API calls.

### G-Designer released-code integration

The opt-in [G-Designer workflow](docs/g_designer.md) integrates the pinned official
deterministic GCN, current-round DAG communication, temporal memory, and final
decision agent. It distinguishes the released code from the paper's unresolved
VGAE/refinement design and labels three benchmark extensions. Run
`python -m experiments.g_designer --help` for offline parity, frozen-cohort and
training-data preparation, checkpoint checks, guarded execution and scoring.
Six real trained artifacts and the original 12-question scored smoke are complete;
[the evidence index](results/g_designer_live_smoke_index.json) records checkpoint,
replay and cost audits. The remaining 270 historical development questions require
separate evaluation authorization.
The separate [parallel final-test runner](docs/g_designer.md#parallel-final-runner-december-2-2026)
uses 16 question workers under shared rate limits. Its
[readiness evidence](results/g_designer_final_parallel_v2/readiness.json) covers
64 offline tests and all 2,286 public graph inputs; paid final inference still
requires a separate funded authorization.
