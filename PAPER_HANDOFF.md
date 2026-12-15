# Research paper handoff: dynamic multi-agent communication

Completed as an evidence-transfer document December 15, 2026 (America/Detroit),
following an interrupted December 14 draft. This is not a paper draft or new
experimental authorization. The original draft remains in Git history.

Read [RESEARCH_INTENT_HANDOFF.md](RESEARCH_INTENT_HANDOFF.md) for the owner's
motivations, accepted decisions and rejected alternatives. This document supplies
the technical contracts, result sources, interpretation limits and artifact-transfer
requirements. Where historical detail differs from a later scope decision, the
later explicitly dated decision governs reporting; old experimental evidence stays
unchanged. The current protocol and exact frozen run determine what was executed.

**Completion boundary:** the technical handoff is now reviewed and reconciled to
available evidence. This does not certify missing raw artifacts, every journal
hash chain, current upstream literature, or the manuscript's statistical claims.
Unverified MLP results are explicitly attributed to the teammate's committed report.
The saved [completion audit](docs/paper_handoff_audit_20261215.json) and its
[read-only audit script](docs/audit_paper_handoff.py) record exactly what was checked.

## 1. Start here: what is established and what remains open

The project studies **which LLM agents should communicate, and when**, with the
aim of preserving or improving answer quality while reducing unnecessary peer
context. Its proposed controller is a small, directed-edge MLP trained using
paired continuations from the same saved reasoning state. LLM agents produce
answers; the MLP chooses messages. The implemented framework also supports
single-agent reasoning modes, fixed communication graphs, a heuristic controller,
and six paper-guided research-method adaptations.

The owner's December 14 handoff request says that everything they own other than
the MLP is handled. Treat that as a division of responsibility, not a claim that
the proposed MLP works or that every planned analysis has been completed.

At the completed December 15 handoff snapshot:

- The **current final accuracy membership is 580 questions**, not 2,286 or 282.
  It is locked in [configs/final_test_sample_580.yaml](configs/final_test_sample_580.yaml).
- All six research-method adaptations have saved and scored all 580 outcomes.
  The December 14 DySCo recovery completion audit supersedes the earlier
  543/580 status. Details and exact evidence paths appear below.
- Seven simple baseline runs have saved outcomes for the same 580 identities.
  The legacy Self-Consistency run explicitly marks its 80 HumanEval tasks
  unsupported; 580 outcome records do not mean 580 supported/scored answers.
- The requested **one-worker timing study is complete for twelve non-MLP
  methods, excluding DySCo**: 120 measured validation questions plus 24 separate
  warm-ups per method. The older six-method four-worker study remains historical.
- The separate HumanEval Self-Consistency test-80 run completed: **69/80**, 400
  responses, known cost **$0.084357450**. Legacy unsupported records remain unchanged.
- The teammate's committed MLP report now describes final answer-only k=1/k=2
  results on 500 tasks and separate dual-controller results on all 80 HumanEval
  test tasks. Raw MLP results/checkpoints are absent here, so these are **reported,
  not independently recomputed**. Its four-round protocol differs from two-round
  graph baselines and the matched one-worker timing study.
- The owner **excluded DySCo from paper evaluation/results after diagnosis**,
  retaining it in related work. Its completed historical results are preserved
  below and must not be misrepresented as a predeclared exclusion.
- These are **controlled adaptations under a common host environment**, not
  reproductions of the six papers' published scores or exact original systems.
  Current source defaults and older frozen run settings sometimes differ.
- No new inference was launched to create this handoff. No result, scientific
  configuration, dataset lock, checkpoint, journal or historical hash was changed.

## 2. Evidence precedence, scope and how to use this document

Read [AGENTS.md](AGENTS.md), [docs/EXPERIMENT_PROTOCOL.md](docs/EXPERIMENT_PROTOCOL.md),
and the README's [Benchmark splits](README.md#benchmark-splits) first. The protocol
is the research-decision reference. Its dated sections intentionally preserve
history, so an old status paragraph is not a live completion dashboard.

Use the following distinctions when resolving discrepancies:

1. **Scientific decisions and membership:** the current protocol and the exact
   machine-readable locks. This handoff does not change those decisions.
2. **What an experiment actually executed:** its frozen plan, source capsule,
   checkpoint/bank identities, rendered prompts and journal. A current YAML or
   current `src/` file cannot retroactively describe an older run.
3. **Completion and measured results:** the latest applicable saved audit plus
   unique per-question outcomes/scores and accounting. A launch receipt or a
   plan is not evidence that generation finished.
4. **Historical explanations:** dated reports and project chats. They explain
   intent, abandoned approaches and failures; they can be stale or preliminary.
5. **Interpretations and proposed work:** hypotheses unless tested. Clearly mark
   a suggestion, an offline diagnostic, a live validation experiment and a final
   test as different kinds of evidence.

The original interrupted draft claimed 49 chats / 999 returned turns; that claim
is retained as historical inventory in Appendix A, not independent proof of complete
review. The later intent-recovery pass retained 65 relevant chats / 1,067 returned
turns, followed returned turn/item pagination, and documented API-bounded ChatGPT
history, unopened attachments and review limits. See the
[durable coverage log](docs/CHAT_REVIEW_COVERAGE.md). This technical completion
uses those saved messages and current repository evidence; it does not claim access
to deleted chats, other accounts or the teammate's private conversations.

Do not cite a Codex answer as scientific proof. A chat claim that was not checked
against retained artifacts is explicitly an attributed historical claim here.
Original literature references copied from repository records still need normal
bibliographic verification before submission. This handoff did not perform a new
external literature search or establish world-wide novelty.

All links in this root-level file are relative to the repository root. A linked
local evidence path may be intentionally gitignored. **Its appearance in this
document does not mean a fresh clone contains it.** The availability notes below
explain what the teammate must obtain separately.

## 3. Research question, contribution and permissible framing

The motivation is that fully connected communication supplies every other
agent's response to every agent: for N agents there are N(N-1) possible directed
non-self edges per communication round. Peer messages can repeat the same
reasoning, enlarge prompts and spread mistakes. A fixed sparse graph saves peer
context but can miss a useful correction.

The intended question is whether **runtime signals from intermediate answers can
identify useful individual exchanges without access to the reference answer**.
The proposed learning unit is one directed edge conditioned on a completed
reasoning state. Training compares a continuation with the edge against a
continuation without it, using the same prefix. This is more specific than
claiming to invent sparse or dynamic communication.

Candidate contribution statements, subject to the evidence and limitations:

- A reusable system for synchronized multi-agent reasoning and directed message
  routing, with frozen state capture and controlled paired interventions.
- An auditable pipeline for edge-utility labels and a lightweight runtime
  scorer using answer agreement, group support, lexical similarity and temporal
  signals available before the next continuation.
- A comparison of fixed graphs, reasoning modes and adapted research frameworks
  under a shared model and explicitly documented local contracts. Six research
  adaptations were collected; the owner's final reporting scope excludes DySCo.
- An empirical analysis of why predicting a helpful local exchange need not
  improve a four-agent final vote. This may support a careful negative-result
  paper; it does not justify an accuracy-improvement headline.
- Reliable experimental execution, provenance, accounting, failure preservation,
  and separate validation timing, if these engineering contributions fit the
  intended paper's scope.

The chats contrasted graph-level reward with paired edge labels. G-Designer,
AgentPrune and ST-EVO can output individual edge probabilities while receiving
task/graph/trajectory-level training signals. DyTopo uses semantic need/offer
matching; DySCo uses a fixed formula and trust updates. These observations do not
prove that no other published work uses edge-level causal or counterfactual
labels. Avoid claiming “first,” “completely unique,” or superiority without a
separate literature review and actual supporting results.

Paired continuations control the **observable prefix**, not hosted-model random
state. The observed correctness difference is a noisy intervention outcome under
the chosen base graph, horizon, prompt, model and sampling settings. It is not
an invariant property of an edge or proof of its expected causal effect.

## 4. Dataset identities and roles

### 4.1 Current 580-question accuracy test

The December 8 decision changed the target from the 2,286-question parent pool
to 100 questions from each of five benchmarks, excluding their poster keys,
plus all 80 active HumanEval test tasks. See
[the exact selection lock](configs/final_test_sample_580.yaml) and
[the validator](src/final_test_sample.py).

- GSM8K: 100 of the 1,319 pinned published test questions.
- AQUA-RAT: 100 of 254 pinned published test questions.
- Multi-Arith: 100 of 180 pinned ChilleD test records.
- SVAMP: 100 of 300 pinned ChilleD test records.
- MMLU: 100 of the **specific frozen 153 test questions**, not a fresh draw
  directly from the entire MMLU test set.
- HumanEval: all 80 v2 test task IDs, in lock order.

For each of the first five benchmarks, take its frozen parent order, remove its
20 poster keys, create a fresh NumPy `default_rng(20261208)` for that benchmark,
and take the first 100 indices of the permutation. Recorded NumPy version: 2.4.6.
Eligible counts after poster exclusion: 1,299 / 234 / 160 / 280 / 133 respectively.
The lock contains exact IDs, eligible-list digests and the combined key digest:
`02df02e0e55a74ec495bc2c592cac349bcfdb0ed3de5cfb889d6bf9736a5c848`.
Use the keys rather than reconstructing another sample that merely has size 580.

The unchanged parent lock is
[configs/final_test_cohort.yaml](configs/final_test_cohort.yaml), cohort ID
`9935967ce9db90b676e941b09d4e404d0b33bc355bde57e5215b4995625fd352`.
It remains a 2,286-question pool and historical planning target. Its original
hashes must not be rewritten. A 2,286-question plan does not become a 580-question
run just because the new lock exists.

Report benchmark results separately. One outcome changes a 100-question score by
one percentage point, and an 80-question HumanEval score by 1.25 points. A pooled
580 score weights five task types at 100 and code at 80; it is not a universal
reasoning metric. Any aggregate needs an explicit weighting and support policy.

### 4.2 MMLU selection and source provenance

[configs/mmlu_sources.yaml](configs/mmlu_sources.yaml) pins `cais/mmlu` revision
`c30699e8356da336a370243923dbaf21066bb9fe`.
[configs/mmlu_test_153.yaml](configs/mmlu_test_153.yaml) freezes the ordered 153 IDs.
[research/mmlu_test_153/provenance.json](research/mmlu_test_153/provenance.json)
retains selection/source verification.

The selector follows the author-linked ST-EVO repository at commit
`960692a658198642913a7551460fbdd496572b92`: sort original test CSV filenames,
retain row order within each file, concatenate all 57 subjects (14,042 rows),
apply NumPy `default_rng(888).permutation(14042)`, and retain the first 153 rows
in permutation order. The frozen 153 cover 54 subjects and are not balanced by
subject. The current 100-question draw is nested inside this set after poster
exclusion; do not transfer the 54-subject count to the 100 without checking it.

The shared count of 153 in another paper does not establish identical tasks.
Selection parity with an upstream loader is not parity of models, prompts,
training or scores. Never call these results full-MMLU test accuracy.

### 4.3 HumanEval v2 and historical exposure

[configs/humaneval_sources_v2.yaml](configs/humaneval_sources_v2.yaml) freezes
**60 train / 24 validation / 80 test** out of the original 164 tasks.
[configs/humaneval_sources.yaml](configs/humaneval_sources.yaml) preserves the old
**82 / 32 / 50** split. Both histories matter.

The new test keeps all 50 old test tasks and adds 30 from old training. All 32
previously evaluated old validation tasks stay outside testing: 24 remain
validation and eight move to training with 52 old training tasks. Allocation used
frozen order and exposure roles, not answer scores. Do not recreate a contiguous
60/24/80 partition; it would not necessarily preserve that exposure boundary.

Historical 32-task validation results are not results on v2's 24 validation tasks
or 80 test tasks. Reusing old trained artifacts requires a concrete audit that
their actual fitting and internal-development keys/text groups exclude the new
test tasks. Labels, rollouts, snapshots and replicates inherit the question's
role; a different branch or prompt does not make the question independent.

HumanEval generation must not receive hidden tests. Public prompt examples and
permitted public tools, where a method supports them, are distinct from hidden
functional tests. Describe reported success as custom-subset functional accuracy
under this repository's evaluator. Do not label it full-164 HumanEval or infer
standard pass@k from multiple internal agents or samples.

### 4.4 Arithmetic and other source locks

[configs/arithmetic_sources.yaml](configs/arithmetic_sources.yaml) pins
Multi-Arith to `ChilleD/MultiArith` revision
`144d44c3fb87c0b9097ac9593c789e716a282e3e` (420 train, 180 test), and SVAMP to
`ChilleD/SVAMP` revision `5e0bf1e5e7c0e9c4bc39180d224f41f3f801b7ef`
(700 train, 300 test), including file hashes and formatting versions.
For every benchmark use the actual source fingerprints and role allocations in
the frozen run; do not assume a familiar benchmark name guarantees the same
release, formatting, split or prompt as another publication.

The local `split: validation` settings in [configs/humaneval.yaml](configs/humaneval.yaml)
and [configs/mmlu.yaml](configs/mmlu.yaml) are local command defaults, not final
test membership. TodyComm's
[32 fitting / 8 internal-development lock per benchmark](configs/todycomm/training_membership_v2.yaml)
is sampled inside source training data; it is not the benchmark test split.

Development-pool preparation details that should survive into a methods appendix:

- GSM8K forms its development partition from published training data before
  bounded selection; AQUA-RAT retains its native train/validation/test roles.
- Multi-Arith and SVAMP derive validation from 20% of **eligible** published
  training data with partition seed 42, keeping normalized duplicate groups
  together. Multi-Arith has six normalized texts shared by published train/test;
  the matching training records are excluded while all 180 test records remain.
  The pinned SVAMP release has no normalized train/test overlap. Use actual
  `splits.json` counts rather than calculating a naive percentage before exclusions.
- MMLU uses the designated auxiliary training pool, **not** its dev examples:
  99,842 auxiliary training, 1,503 eligible validation after 28 exclusions,
  all 14,042 original test records, and 279 reserved dev after six exclusions.
  Original source counts are 99,842 / 1,531 / 14,042 / 285 respectively.
  Auxiliary training lacks subject labels; null subjects are preserved rather
  than invented. No few-shot demonstrations are inserted. An earlier chat
  briefly favored dev-for-training, then explicitly reversed that choice.
- MMLU duplicate grouping normalizes stems and unordered choice-text sets,
  independent of reference labels/choice ordering. Higher-priority test,
  validation and reserved-dev roles exclude lower-priority duplicates. The
  source's duplicate-task reference conflict is reported, not adjudicated by
  silently changing its answer key.
- Normalization uses NFKC, case folding and whitespace collapsing for exact
  text matches. It is not a proof against paraphrases, shared templates,
  cross-benchmark contamination or LLM pretraining exposure. A pooled controller
  needs the cross-benchmark group audit as well as per-benchmark ID disjointness.

Sources: [arithmetic preparation](README.md#multi-arith-and-svamp-preparation),
[MMLU design](docs/mmlu_implementation_plan.md), [arithmetic data code](src/arithmetic_data.py),
and [MMLU data code](src/mmlu_data.py). Preparing a pool chooses no paid training
budget; method-specific fitting memberships are separately frozen.

### 4.5 Development cohort, smoke, poster and test overlap

The historical development cohort is **282 questions**: 50 each from GSM8K,
AQUA-RAT, Multi-Arith, SVAMP and MMLU, plus 32 old HumanEval validation tasks.
DySCo's older supported development scope is 250 because it originally excluded
all 32 code tasks. Some methods completed that cohort, others completed only a
bounded operational sample. “Smoke” in a filename can mean a 12-item initial
checkpoint, a 282-item operational validation run, or a final-test subset; always
state which questions and data role it denotes.

The poster lock is [configs/poster_subset_120.yaml](configs/poster_subset_120.yaml):
the **first 20 frozen-order parent questions per benchmark**, 120 total, including
the 12 smoke items. Its public score sheet is
[results/POSTER_SUBSET_120.md](results/POSTER_SUBSET_120.md), with
[machine-readable scores](results/poster_subset_120_scores.json).

The poster is not a new random 20-per-benchmark sample. Its 100 non-code items
are excluded from the current final test. Its **20 HumanEval tasks are included
in the final 80**, so those tasks were already exposed in poster evaluation.
Do not add poster denominators to final-test denominators as independent data.

The protocol directs contributors not to tune on test/poster scores. Historical
chats nevertheless document inspected failures and later changes to Vanilla's
definition, answer parsing, code formatting, tie handling and some method
contracts. These changes need an honest timeline. Five benchmark poster exclusions
reduce direct overlap; they do not erase development decisions, and the HumanEval
overlap remains. Avoid a blanket assertion that all 580 tasks were unseen under
every earlier activity, or that no contract changed after any test-related
inspection. Do not make further choices from final scores to improve the MLP.

## 5. Experimental infrastructure and provenance

### 5.1 Durable execution and failure accounting

[docs/reliable_execution.md](docs/reliable_execution.md), [src/execution.py](src/execution.py),
and [src/code_journal.py](src/code_journal.py) describe the original shared
prepared-run layer. Method-owned runners and the later shared broker have their
own compatible lifecycle details; do not assume every runner uses the same schema.

The intended guarantees are durable request starts, committed responses and
outcomes, explicit failures/ambiguous attempts, unique question results, writer
exclusion, source/settings checks, and resume that reuses committed work.
Dispatched requests without a usable response or valid usage retain unknown
exposure unless independently reconciled; unknown is never zero. Verified
cancelled pre-dispatch admissions are distinct from requests actually sent.
Preserve abandoned attempts and paid work that did not produce a final answer.
Malformed model outputs are distinct from provider errors and valid-but-wrong
answers. In final comparison, retain invalids in their intended denominator.

Historical whole-question restart support is different from newer exact saved-call
replay and reviewed single-request replacement. A new source capsule is different
from resuming a frozen source version. No automatic retry or “repair until
correct” policy should be inferred from the existence of a recovery launcher.
Fully completed keyless replay is evidence of no new provider calls; it is not a
new independent sample or a reproducibility claim about hosted-model outputs.

### 5.2 Saved rounds and paired interventions

[docs/snapshots.md](docs/snapshots.md) and [src/snapshots.py](src/snapshots.py)
describe immutable completed-round state: ordered roles/histories, question,
round, traces, graph policy, prompt/model settings and identities. Partial rounds
do not produce a valid snapshot. Loading/restoration is offline, does not reparse
answers or execute code, and continuation starts at the next round.

The state digest covers canonical reasoning state; an artifact digest covers
the saved object. Operational/provenance fields and usage have different roles
from reasoning identity. Hashes detect changes; they do not authenticate the
creator or freeze provider-side model behavior. Publication is durable and
no-overwrite. Branches reconstruct independent agent histories from the same
parent without mutating it.

[docs/paired_collection.md](docs/paired_collection.md), [src/paired_plan.py](src/paired_plan.py)
and the paired collector freeze candidate edges, contexts, horizon, branch order,
replicates, source/data/config identities and response bindings. The original version supports
Multi-Arith, SVAMP and MMLU train/validation, four agents and one additional round.
The later explicit HumanEval extension adds `python_ast_v1` feature semantics and
synthesis slots; its collection settings and reported evidence are described in
section 6. Longer label horizons are not implied by a four-round inference run. Incomplete pairs are unlabelled; they are not
neutral examples. Completed siblings and original costs survive recovery.

### 5.3 Parallel accuracy and the database repair

The initial six-method parallel campaign was reduced to four question workers
per method on the owner's **2023 MacBook Pro, Apple M2 Pro, 16 GB memory**
(user-reported hardware in the project chat). This means independent questions
are concurrent; it does not normalize each method's native within-question
communication semantics. Record actual software/runtime details from the capsule
if the paper gives a hardware specification; no exact CPU-core count was supplied.

The old controller used write-locking reads and large call-table scans containing
bulky responses; retained diagnostics reproduced database contention. The additive
schema-2 broker uses indexed narrow scheduling rows, immutable bulky evidence,
short transactions, read-only inspection and response inboxes. The old paid
schema-1 controller was preserved rather than rewritten to pass verification.

The recorded sustained offline proof used six processes, four workers each,
two hours and 66,535 simulated responses, with zero SQL errors (reported p99 lock
wait about 34 ms and p99 transaction duration about 4 ms). Those numbers establish
bounded synthetic operational evidence, not proof that API failures are impossible
or that parallel runs have uncontended scientific latency. See
[docs/runtime_timing.md](docs/runtime_timing.md) and
[the implementation plan](docs/standalone_timing_parallel_accuracy_implementation_plan_20261212.md).

Shared policy records [configs/openai_rate_limits.json](configs/openai_rate_limits.json)
and [docs/openai_rate_limits.md](docs/openai_rate_limits.md) were based on the
owner's account screenshot: 5,000 RPM and 2,000,000 TPM. The earlier seven-instance
allocation is 500 RPM / 200,000 reserved TPM per instance. The later six-method
parallel plan targets 60% of account limits (3,000 RPM / 1,200,000 reserved TPM).
These are frozen historical planning facts, not a promise of current service
limits, isolated capacity or identical per-call latency under concurrency.

Rate allowances are shared across a method's workers, not multiplied by worker
count. Reserved TPM uses request envelopes, not merely observed response tokens.
Account contention, local CPU/memory/tools, provider conditions and database
waiting can all affect time even below nominal account limits. A script's idle
sleep prevention (`caffeinate`) does not prevent every lid-close, network or
provider interruption.

### 5.4 No result laundering through recovery

Paid responses, failed-attempt reservations, physical call ceilings, invalid
outcomes and original source identities must remain visible across continuations.
The December 12 G-Designer timing HTTP 520 and December 14 DySCo verifier failure
are operational events with separately reviewed recovery, not excuses to drop bad
answers. The former has no established root cause; the latter was recorded only
as a connection/timeout category, without a precise transport cause or HTTP status.
Use the detailed results/recovery section below for retained exposure amounts.

Some earlier AgentPrune interruptions were correlated with Mac sleep/wake logs.
Do not generalize that diagnosis to the later G-Designer or DySCo failures.
Manual review authorizing one exact uncommitted-request replacement does not
authorize regenerating completed incorrect or malformed answers.

## 6. Baselines, MLP design and MLP evidence

### Research motivation, original controller, and communication semantics

The original project asks whether a controller can use intermediate LLM responses to choose useful directed communication edges, preserving answer quality while reducing the communication context and associated token cost. This is an accuracy–communication tradeoff hypothesis, not an established finding. A dense graph supplies every agent with every peer's previous response, even when agents agree; a fixed sparse graph can save context but omit a useful correction. The proposed learned component is an edge scorer, not an answer-generating model. The runtime LLM agents still solve the task. Sources: [README motivation/system architecture](README.md), [runner](src/runner.py), [MLP](src/controllers/mlp.py).

#### Exact execution model and what an edge means

- Nodes are persistent agent identities `0..N-1`. In the original four-agent engine, a directed edge `i → j` means agent `j` receives the **completed previous-round response** of agent `i` when producing its next response. Every agent also retains its own last response. No runtime reference answer enters this API.
- Round 1 is independent: there are no delivered peer messages or active communication edges, regardless of the configured graph. Before each later round, a fixed graph is reused or a dynamic controller scores the latest completed history and chooses the next graph.
- All four agents run in every configured round, including an empty graph. An empty graph therefore means independent self-revision in later rounds, not one call or zero reasoning. With four agents and two rounds, the original graph baselines and MLP use eight agent calls per numeric/option question; a four-agent, three-round experiment uses twelve.
- The generic engine's agent calls execute sequentially, but immutable snapshots impose synchronized round barriers. An agent cannot read a peer's response being generated in the current round. Later parallel **question workers** are an operational layer and do not turn these graph edges into same-round dependencies.
- A path `0→1→2→3` does not propagate agent 0's newly produced answer through all three hops in one round. Previous-round messages move one edge per subsequent round. The communication graph can affect information flow across rounds; its within-round path length does not determine the number of agent calls or imply a same-round topological schedule in this engine. This distinction matters when discussing latency or “critical paths.” Some integrated paper methods have their own native execution semantics; do not transfer this generic-engine description to every method without checking its adapter.
- No self-loops are allowed in the frozen baseline configuration. Keeping one's own prior response is explicit agent state, not a graph self-loop. General graph validation requires a simple directed graph with exactly the configured agent IDs; the original engine does not impose a DAG constraint on communication graphs.
- Dynamic selection scores **all candidate directed edges**, whether previously present or absent. It can add and remove edges, rather than only pruning a fixed initial graph.

Sources: [runner and continuation](src/runner.py), [agent prompt/state](src/agents.py), [message routing](src/communication.py), [graph construction](src/topology.py), [baseline call slots](src/baselines_final.py).

#### Fixed graphs, heuristic, and costs

For four agents without self-loops, fully connected has 12 edges, ring has four (`0→1, 1→2, 2→3, 3→0`), empty has zero, and current `static_sparse` has exactly three (`0→1, 1→2, 2→3`). Round 1 remains zero-edge. **Static sparse is a fixed chain, not a sampled random graph.** The older [comparison-baselines plan](docs/benchmark_comparison_baselines.md) calls its fourth topology “Random Sparse Graph”; that historical label was superseded by the fixed-graph decision in [AGENTS.md](AGENTS.md), the [protocol](docs/EXPERIMENT_PROTOCOL.md), and [current final baseline configuration](configs/baselines/final_test.yaml).

Sparsity changes peer-message context; it does not stop nodes from answering. Thus fewer graph edges do not by themselves imply fewer physical API calls. Input-token savings depend on the actual routed response lengths; output lengths, correctness and wall time can also change and must be measured. Fully connected has `N(N−1)` possible directed edges, ring has `N`, and the configured static chain has `N−1` in this four-agent case. Those are graph counts, not direct token or dollar ratios.

The [heuristic controller](src/controllers/heuristic.py) is reference-free and untrained. Its score is:

`0.6 × disagreement × pair_answers_available + 0.2 × source_consensus + 0.2 × (1 − pair_similarity)`.

Defaults are threshold `0.35`, no global top-k cap. `source_consensus` is whether the source equals the deterministic current plurality answer, not calibrated confidence. Lexical novelty is one minus word-token Jaccard similarity. The score is a useful-disagreement heuristic, not a measure of source correctness. Edge selection ranks by descending score, breaks equal scores lexicographically by `(source,target)`, filters scores below threshold, and applies `top_k` as a **global edge budget**, not a per-node degree cap. Source: [selection implementation](src/controllers/base.py).

#### Answer aggregation and role boundaries

The original numeric and multiple-choice engine votes over the final round only. “Majority vote” in project descriptions is actually deterministic **plurality**, so a winning answer need not receive more than half of four votes. Missing/invalid parsed answers abstain. Numeric ties choose the smallest numeric value; option ties choose the earliest allowed letter. Numeric exact match normalizes numbers; AQUA-RAT permits A–E, MMLU A–D. These rules can decide 2–2 or all-distinct outcomes and must be disclosed rather than described as judge-selected consensus. Sources: [evaluation](src/evaluation.py), [reasoning-mode aggregation](src/reasoning_modes.py).

The original HumanEval graph engine does not vote AST hashes to pick the final program. It generates one additional synthesis response from the four final agent responses, then evaluates that committed continuation in isolation. Consequently four agents × two rounds costs **nine calls** for a code question in that graph runner. AST keys supply structural agreement features only; they do not establish semantic equivalence or functional correctness. The numeric/option MLP checkpoint is rejected on code tasks because its feature semantics are `answer_agreement_v1`, not `python_ast_v1`. Sources: [runner](src/runner.py), [code parser/synthesis](src/code_support.py).

Role-specific prompts are opt-in and ordered; the project has step-by-step solver, alternative solver, critical reasoner and independent verifier roles. The held-out original graph baseline path calls `run_question` without role overrides, so do not claim role diversity solely because the repository contains role definitions. Code agents use a shared continuation instruction and explicitly reject role overrides. Role use must be read from each experiment's frozen prompt contract. Sources: [roles](src/roles.py), [agents](src/agents.py), [held-out baseline graph path](src/baselines_final.py).

### The MLP design and its verified implementation boundary

#### Architecture and runtime interface

`EdgeMLP` in [src/controllers/mlp.py](src/controllers/mlp.py) is a shared per-edge feed-forward PyTorch network. Default architecture is `12 → 32 → 16 → 1`, with ReLU after each hidden linear layer and no activation on the returned logit. `MLPController.predict` applies sigmoid to obtain one score per candidate edge. It runs CPU/evaluation/inference mode and then uses the same deterministic threshold/top-k selector as the heuristic. The default network has 961 trainable scalar parameters, derivable from the shown linear layers. Hidden sizes are configurable; the later train-only sweep used larger `(64,32)` models for some probes, while the frozen poster runner uses the original vote-utility v2 checkpoint.

This model is not a GNN, recurrent controller, graph-level encoder, language model, or answer judge. It scores edge feature vectors independently with shared weights. Whole-question context enters only through the hand-built features (for example plurality agreement). It has no trainable node embeddings or recurrent hidden state. Its candidate scores alone do not jointly model interactions among several selected edges. No paid model request is needed to compute its features or scores.

Saved checkpoints contain state dict, hidden dimensions, feature names/version and provenance. Load rejects a mismatched feature schema. Runtime `select` requires a provenance flag `validated`; the strict collection/training CLI supplies stronger evidence checks before creating the checkpoint. A successful load or that flag alone is not scientific evidence of end-to-end improvement. The frozen [held-out MLP config](configs/mlp_heldout.yaml) additionally pins feature semantics, selection rule and exact weight digest.

#### All 12 features, with precise meanings

Feature schema version is `1`; semantics for the original trained checkpoint are `answer_agreement_v1`. Candidate edges are enumerated in sorted source then sorted target order, excluding diagonal self-pairs. Inputs are float32. For four agents there are twelve edge feature rows.

1. `pair_agreement`: 1 if both parsed answers are available and source and target answers are equal, otherwise 0.
2. `pair_answers_available`: 1 if both source and target parsed answers are non-null.
3. `source_consensus`: 1 if the source's parsed answer equals the current deterministic plurality answer.
4. `target_consensus`: analogous flag for the target.
5. `consensus_available`: 1 if any valid plurality answer exists.
6. `source_support_delta`: fraction of agents matching the source's **current own answer** in the current round, minus fraction matching its **previous own answer** in the previous round, when required answers/history are available. The two answers need not be the same answer string.
7. `target_support_delta`: analogous value for the target.
8. `support_delta_available`: mask indicating both agents have current and previous parsed answers.
9. `source_temporal_similarity`: word-token Jaccard overlap of the source's current and previous full responses.
10. `target_temporal_similarity`: same for the target.
11. `history_available`: mask indicating a previous completed round exists for both agents.
12. `pair_similarity`: word-token Jaccard overlap between the source's and target's current full responses.

Source: [feature extraction](src/features.py). Jaccard uses sets of lowercase regex word tokens, not embeddings. The consensus flags express answer agreement with a deterministic plurality, not correctness and not a calibrated probability. Availability masks avoid conflating unavailable temporal information with an observed zero change. Temporal signals become available only after two completed rounds, so at least **three** reasoning rounds are required for them to influence an upcoming graph. In the actual paired collection, features came from round 1 only; [MLP_REPORT.txt](MLP_REPORT.txt) records only five varying features in those data: pair agreement, pair availability, source/target consensus, and pair similarity. The temporal features therefore did not learn a varying history signal from this collection.

The extractor's public interface accepts completed agent histories, answer format and allowed labels. It receives neither benchmark reference answers nor hidden tests. For code, the agreement keys refer to AST structure, and feature semantics must be separated from the original answer-agreement checkpoint.

#### Label construction: paired intervention, not correctness prediction

The collection method freezes one question's independent four-agent round-1 prefix, then continues one more round under a context graph **without** one candidate directed edge and under the same context **with** that edge. Utility is `correct(final vote with edge) − correct(final vote without edge)`, taking values `−1, 0, +1`. Reference answers are used **after generation** to score these branches, never in agents, features or selection. Empty and ring contexts were used; the candidate is removed from the base context before the with/without pair if needed. A one-edge intervention changes only the recipient's inbox structurally, but fresh stochastic continuation outputs can differ across all agents. At temperature 1.0 with one replicate per pair, labels include sampling noise; do not describe them as exact deterministic edge effects.

The original strict paired workflow supports prepared Multi-Arith, SVAMP and MMLU train/validation questions and rejects test-label collection, unsupported horizons and incompatible contracts. The subsequently merged HumanEval extension supports explicit `python_ast_v1` designs; it does not make an answer-agreement checkpoint code-compatible. Plans bind selected questions, candidate edges, contexts, balanced adjacent branch order, seeds, backend contract, source/config fingerprints and request counts. Snapshots, paired rollout IDs, signed labels, immutable export bundles and evidence roots make provenance inspectable. Sources: [paired-collection guide](docs/paired_collection.md), [paired planning](src/paired_plan.py), [paired execution](src/paired_execution.py), [collection/export](src/paired_collection.py), [training examples](src/training.py).

#### Training objective and guards

The repository's main trainer remains [src/training.py](src/training.py): binary label is `utility > 0`, so helpful is positive while harmful and neutral share zero. It uses full-batch Adam, default learning rate `0.001`, unweighted `BCEWithLogitsLoss`, default seed 42, default 100 epochs, and selects the lowest-validation-BCE epoch. It does not optimize signed utility or a graph-level reward. Estimating `P(U>0)` is different from estimating expected signed gain `P(U=+1)−P(U=−1)`; a controller can rank vote-changing edges well and still choose harmful changes as often as helpful ones.

The trainer requires both train and validation examples, at least one positive and one nonpositive training target, valid finite versioned features/utilities, distinct with/without rollout IDs, and no shared question ID across train/validation. The [trainer CLI](experiments/train_controller.py) re-verifies exported evidence, rejects duplicate pair IDs, incompatible backend/roles/prompt/semantics, and normalized question groups assigned different roles. Legacy unchecked inputs require explicit `--unchecked` and are marked as unverified. All snapshots, labels, contexts and replicates from the same question must stay in the same role. A low validation BCE is a prediction metric; it is not a measurement of final benchmark accuracy or an authorization to claim a beneficial controller.

### MLP research actually completed, and evidence that still needs transfer

**Evidence status at this handoff:** code and configs are inspectable in this repository. [MLP_REPORT.txt](MLP_REPORT.txt) and the [protocol training/scoring section](docs/EXPERIMENT_PROTOCOL.md) preserve the detailed historical findings. However, `results/openai_paired/` is **absent from this checkout**, and its checkpoints, export bundles, analysis scripts and raw live results are normally gitignored. Accordingly the metrics below are accurately attributed to the preserved reports; they were **not independently recomputed from original bundles in this handoff**. Obtain those artifacts from the original MLP machine before making an independently audited paper result or claiming the repo alone contains everything needed to reproduce them.

#### Collection evolution and exact reported counts

- Gemini collection was retired: 34 train and four validation pairs all had utility zero, with quota and provider-error constraints. These are retained plumbing evidence, excluded from OpenAI training.
- OpenAI collection used exact snapshot `gpt-4o-mini-2024-07-18`, temperature 1.0, 1,024-token output cap, four agents, independent round-1 prefix, and explicit hard per-process call caps. Source: [paired OpenAI config](configs/paired_collection_openai.yaml).
- Blind collection produced 842 train examples: one helpful, four harmful and 837 neutral; 250 validation examples: one harmful and 249 neutral. It cost approximately $1.45 and recorded 10,571 completed calls according to the report. This made the positive target nearly degenerate.
- A reference-free prefix-disagreement gate then screened seeded train/validation questions and collected edge pairs only when at least two distinct non-null parsed answers appeared among the four prefix agents. Questions were not screened by reference correctness. Gated labels therefore oversample disagreement and do not represent uniform benchmark questions.
- Each successful gated item used four sampled candidate edges × two contexts × one replicate = eight labels, requiring four prefix responses and 64 continuation responses. Capture and collection processes had respective hard caps of six and 70 calls; these caps are enforcement limits, not necessarily used calls.
- The report's first gate round screened approximately 1,913 questions (1,621 train, 292 validation) and collected 193 shards (149 train, 44 validation), spending about $3.57. Seven train shards errored and were not regenerated. The protocol's recorded first-round cap differs from the report's retrospective cap description; keep exact receipt/driver evidence as authority for a final accounting.
- The second gate round was MMLU only after SVAMP eligible pools were exhausted: approximately 2,027 screened (1,784 train, 243 validation), 218 collected (174 train, 44 validation), one additional errored train shard, and about $4.01 spend against a $4.00 intended cap because in-flight shards finished. Do not present all cost limits as perfectly enforced hard dollar caps.
- Final reported dataset: **432 verified bundles**, comprising 21 blind + 193 first-round gated + 218 second-round gated; **4,380 edge examples from 867 questions**. Train: **3,426 examples / 654 questions**, with +147, −137, 3,142 neutral. Validation: **954 examples / 213 questions**, with +57, −53, 844 neutral.
- Benchmark distribution: MMLU train 2,812 examples (+142/−129), validation 724 (+52/−48); SVAMP train 434 (+5/−8), validation 180 (+5/−5); Multi-Arith train 180 and validation 50, all neutral. Thus MMLU dominates; Multi-Arith contributed no directional signal. The data are not six-benchmark-balanced controller training.

#### Main checkpoints and unbiased model selection caveat

The reported vote-utility checkpoints were:

- `mlp_openai_v1`: 21 blind bundles, 100 epochs, best epoch 100, validation BCE approximately 0.063 on nearly all-zero labels. This low BCE is not evidence of a useful learned policy.
- `mlp_openai_gated_v1`: 214 bundles, 100 epochs, best epoch 100, validation BCE about 0.193.
- `mlp_openai_gated_v2`: all 432 bundles, 300 epochs, best epoch 112, validation BCE about 0.217, AUC about 0.68. Constants gave BCE about 0.226 when fit to validation prevalence and 0.229 at the training positive rate. These headline numbers selected the epoch on validation and are optimistic for a fresh held-out claim.
- A free sweep compared hidden sizes `(8)`, `(16)`, `(32,16)`, `(64,32)` × 100/300 maximum epochs × seeds 0–2. Five-fold CV was grouped by question **inside training**. The lowest mean train-CV BCE chose `(64,32)` with a 300-epoch search window and median inner-CV best epoch 86; final models fit all training rows for fixed 86 epochs. Validation evaluated once gave BCE **0.2248**, seed SD about **0.0004**, AUC **0.661**, versus training-rate constant BCE **0.2294**. The CV-selected model need not be the retrospectively smallest-validation-BCE grid cell; do not choose a different winner from that table.

Predicted helpful probabilities from the v2 checkpoint stayed below 0.5 (reported maximum about 0.16), consistent with rare positives. A default 0.5 threshold would leave no selected edges; live comparisons explicitly froze top-1/top-2 or cross-fitted threshold rules using development data. This is not a reason to choose thresholds using final-test scores.

#### Offline policy analysis: identifying change is easier than identifying benefit

The reported offline validation analysis used the 954 labels from 213 questions (+57 helpful/−53 harmful). Add/skip rules cross-fit thresholds across question halves; bootstrap intervals resampled questions, not edge rows. MLP top-1 net vote utility was **−0.021**, 95% CI **[−0.054,+0.012]**; heuristic about −0.002, random about +0.007. No evaluated rule established positive net vote utility over adding no edge.

MLP AUC was approximately **0.714 for whether the edge changes vote correctness** and **0.452 for helpful versus harmful direction among changed edges**. About **52%** of changed examples were helpful. An above-chance helpful-versus-nonpositive AUC around 0.68 therefore does not imply a useful policy: that ranking largely finds edges with *some effect*, while the sign remains uncertain.

Direction probes were fitted on training changed-edge labels (284 changed training rows; 110 changed validation rows). Twelve-feature logistic direction AUC was about 0.47; adding prefix vote-structure features gave approximately 0.575 logistic and 0.545 depth-two gradient boosting. A broader grouped 5×5-fold analysis of 4,380 labels with response length/hedging/vote structure gave AUC about 0.554, permutation p approximately 0.10, and top-1 utility about +0.003, comparable to random. No fresh paid confirmation was bought. These are exploratory diagnostics, not evidence that a richer signed target must succeed.

#### Live original vote-MLP topology comparison

The report describes a pre-registered MMLU-validation-only study: seeded fresh questions, one shared independent prefix, two replicate round-2 continuations per distinct policy edge set, duplicate edge sets sharing runs. Policies were empty, ring, fully connected, fixed static sparse, default heuristic, heuristic top-2, MLP top-1 and MLP top-2. Every disagreeing prefix was continued, plus a deterministic roughly 10% sample of unanimous prefixes. Population estimates weighted strata by their observed prefix rates. No source change or outcome-driven policy adjustment was made in that study; analysis scripts lived under the private `results/openai_paired/` directory.

**Reported final counts in MLP_REPORT §6.6:** 878 screened, 132 gated, 66 sampled unanimous, approximately $3.07. Gated accuracies: empty 0.496; ring 0.500; dense 0.481; static sparse 0.504; heuristic 0.451; heuristic top-2 0.492; MLP top-1 0.508; MLP top-2 0.466. All policies were 0.879 on sampled unanimous questions. Estimated population accuracy was approximately 0.814–0.823 across policies, with broad overlapping intervals.

Reported paired gated differences and question-bootstrap 95% intervals:

- MLP top-2 minus empty: **−0.030 [−0.114,+0.049]**.
- MLP top-2 minus heuristic top-2: **−0.027 [−0.110,+0.061]**.
- MLP top-2 minus ring: **−0.034 [−0.102,+0.034]**.
- MLP top-1 minus empty: **+0.011 [−0.057,+0.080]**.
- Ring minus empty: +0.004 [−0.057,+0.064]; dense minus empty: −0.015 [−0.076,+0.042]; static sparse minus empty: +0.008 [−0.045,+0.061].

The protocol also preserves an earlier outcome of **877 screened / 131 gated** and MLP top-2 minus empty **−0.027 [−0.115,+0.057]**. **These differ and cannot be reconciled from original raw records in this checkout.** The report has final recomputation language but also stale internal sections; do not silently mix the counts and confidence intervals. Retrieve `policy/results.jsonl` and `policy_analyze.py`, verify the final canonical denominator and analysis, then cite the resulting source-bound result. Either preserved version supports the narrower conclusion: this study did not demonstrate MLP superiority, equivalence or noninferiority. Intervals spanning zero do not prove an exact zero effect; the report notes limited power at 132 gated questions.

#### Alternative supervised targets and receiver-level evidence

The **agreement-target** probe predicts whether the recipient is correct in the with-edge continuation, a level rather than a treatment effect. Reference mappings reportedly reproduced all 4,380 saved vote labels. Label prevalence was 0.62. A train-CV-selected `(64,32)` network with fixed 279 epochs gave validation BCE **0.574 vs 0.671 constant**, AUC **0.74**. But top-1 verified **vote utility** was only **+0.002 [−0.021,+0.026]**. About 79% of chosen edges connected agents who already agreed, and only 8% changed vote correctness. Better prediction of receiver correctness did not imply beneficial intervention. This agreement model had no reported live run.

The **delta-target** probe predicts whether the recipient becomes correct with versus without the edge (`+1`, `0`, `−1`, with only +1 positive in binary training). Reported pooled frequencies were helpful 8.3%, harmful 6.8%, neutral 85.0%; validation had 85 helpful rows out of 954. Validation BCE **0.276 vs 0.301 constant**, AUC **0.72**. Yet top-1 vote utility was **−0.009 [−0.035,+0.016]**. Each pair's single stochastic branch per side makes this receiver delta noisy. Main `src/training.py` was not changed for either target; the private scripts implemented these probes to preserve original evidence hashes.

An offline receiver analysis on the 213 validation questions found average candidate receiver delta **+0.023 [+0.003,+0.046]**. Delta-MLP top-1 was **+0.021 [−0.011,+0.053]**, top-2 +0.025 [−0.002,+0.052], vote-MLP top-1 +0.012 [−0.016,+0.044], random top-1 +0.011 [−0.015,+0.036]. These do not establish that learned selection beats random selection.

A subsequent **live delta-MLP study** reused the 132 gated MMLU validation prefixes because fresh eligible validation questions were exhausted. The model was fitted on training only: `(64,32)`, fixed 282 epochs from train-only CV, scores averaged over seeds 0–2. Edge sets were empty, delta top-1/top-2 and seeded random top-1/top-2, three replicate continuations per distinct set. Every agent's round-2 answer was stored, unlike the earlier policy study. Primary endpoint was recipient correctness gain over that same recipient under empty, averaged over chosen receivers and paired by question. Primary contrast was delta top-1 minus random top-1. Reported cost **$1.67**, all 132 items compared, no errors.

Reported receiver gains:

- Delta top-1 **+0.114 [+0.035,+0.192]**, correctness 0.422 with versus 0.308 without.
- Delta top-2 **+0.125 [+0.028,+0.220]**.
- Random top-1 **+0.058 [−0.003,+0.116]**; random top-2 **+0.047 [+0.003,+0.095]**.
- **Primary learned-minus-random contrast: +0.056 [−0.035,+0.146]**, not statistically distinguishable from zero. Top-2 learned-minus-random: +0.078 [−0.020,+0.176].

Delta top-1 picked a receiver wrong in round 1 about 75% of the time, versus 58% for random; this provides more room to improve and explains why receiver improvements alone do not establish superior edge choice. Mean all-agent accuracy increased about +0.027 [+0.006,+0.048] for delta top-1 versus +0.022 [+0.003,+0.039] for random top-1. Final vote accuracy remained empty 0.510, delta top-1 0.505, delta top-2 0.505, random top-1 0.523, random top-2 0.508. Delta top-1 minus empty was **−0.005 [−0.040,+0.028]**; minus random top-1 **−0.018 [−0.053,+0.015]**. Receiver-level improvement did not translate into demonstrated final-vote improvement. Reuse of previously analyzed validation questions must be disclosed even though the delta model was not fitted on them.

#### MLP poster run: completed historical test evidence, not the current 580 comparison

The frozen [MLP held-out configuration](configs/mlp_heldout.yaml) uses `gpt-4o-mini-2024-07-18`, temperature 1.0, output cap 2,048, four agents, **two rounds**, top-k **1**, threshold **0.0**, and weight digest `642a4024c82a7aa2841ba324524ad5c6d881720001ed0a8e92bf51f688f8c2d2`. Selection was chosen on validation, not the poster test. HumanEval is explicitly unsupported due to incompatible checkpoint feature semantics. The current file remains bound to the historical parent/poster lifecycle; do not call it an already prepared current-580 MLP study.

The Dec 5 poster run processed all 120 locked poster keys: **100 supported/scored, 90 correct**, 20 HumanEval unsupported. Per benchmark: GSM8K **19/20**, AQUA-RAT **19/20**, Multi-Arith **20/20**, SVAMP **17/20**, MMLU **15/20**. It used **800 physical provider calls**, known cost approximately **$0.129**, and exactly one selected edge in round 2. Sources: protocol “MLP held-out runner” and MLP_REPORT §6.11; local run was `results/heldout_comparison/mlp/{plan,run}` on the original machine.

Those figures do not support comparing its 90% pooled supported-poster score directly with another method's different 580-question total. The five non-HumanEval poster slices were excluded from the current sampled test; HumanEval would overlap but this MLP did not support it. The protocol reports that these scores were not used for **MLP controller tuning**; that is a narrower assertion than saying no method's prompts were ever revised after poster inspection. Later reported final-test work is described immediately below. The poster does not replace those results, and this documentation request authorizes no new inference or tuning.

#### Later MLP final-test evidence: reported results and current code support

**Source/evidence boundary.** Remote commits `badfda8` and `aefe778`, merged into
this checkout on December 15, supplied [MLP_REPORT.txt](MLP_REPORT.txt),
[the four-round runner](experiments/mlp_final_580.py),
[dual controller routing](src/mlp_controllers.py),
[code settings](configs/mlp_code.yaml) and
[dual profile](configs/mlp_heldout_dual.yaml). The report's sections 6.12–6.14
are the source of the following results. Its five relevant raw evidence roots or
checkpoint paths are absent locally, as recorded by the completion audit. A report
and matching code establish that the earlier “no MLP final study/code support”
status is stale; they do not independently certify the untransferred experiments.

**Instrumented answer study, report §6.12.** Primary run
`results/mlp_final_580_v2/`, reported plan prefix `8ff47c4a`, December 8–9:
500 supported numeric/option tasks from the locked 580, with the 80 code tasks
explicitly unsupported in that run. Four agents, shared independent round-1
snapshot, then **three communication rounds (four rounds total)** under global
edge top-k=1 or top-k=2, threshold zero. Each standalone policy uses sixteen
agent calls per answer question; sharing the prefix gives 28 paid calls for the
two-policy shard before failures. Scores/features do not receive references.

Reported correct counts, ordered GSM8K/AQUA-RAT/Multi-Arith/SVAMP/MMLU:

- k=1: **90, 88, 100, 93, 82**, total **453/500 (90.6%)**.
- k=2: **88, 89, 100, 92, 80**, total **449/500 (89.8%)**.
- Reported question-bootstrap k2−k1 difference **−0.8 percentage points**, 95%
  interval **[−2.0,+0.4]**, 4,000 resamples. This does not establish a difference
  or equivalence. It is k=2 versus k=1, not learned routing versus matched empty.

Reported standalone policy costs are $1.3791 / $1.4593; mean tokens per question
8,222 / 9,071; sequential wall means 46.07 / 47.07 seconds; total MLP `select()`
time about 10.15 / 9.42 ms per question. Routed message text is 2,313 / 4,677
characters per question. Character counts are not model-token counts. Actual
shared-prefix study spend was reported as $2.5646, which differs from summing
standalone costs because the shared prefix is not billed twice. The report notes
one re-dispatched transient 5xx on a SVAMP item: preserve its attempt/usage
provenance on transfer; do not assume this study followed the comparison broker's
no-automatic-retry contract. An earlier v1 run is separately reported at 453/500
and 450/500 with $2.5769 spend; do not mix v1 counts with v2 instrumentation.

**HumanEval training, report §6.13.** A distinct code checkpoint uses the same
12-position architecture with `python_ast_v1` agreement semantics. The report says
all sixty v2 training and twenty-four validation tasks supplied paired labels,
four candidate edges, one replicate, no disagreement gate, 2,048-token cap and
synthesis scoring. Reported train 480 pairs: +10/−8/462 neutral; validation 192:
+6/−9/177 neutral. Approximate collection spend $0.69 includes separate smoke.
The selected `(32,16)` checkpoint, 300 epochs, seed 42, Adam .001 has reported
validation BCE .1436, worse than best-constant .1391, and AUC .43. These do not
establish useful code-edge ranking. Weight digest is pinned in both code/dual
configs; the checkpoint itself is missing here. Check the actual collection
exposure audit on transfer, including historical validation roles and retries.

**HumanEval final study, report §6.14.** Separate run
`results/mlp_final_580_humaneval/`, plan prefix `ea88e797`, reported December 14:
all eighty locked v2 test tasks, shared round 1, three communication rounds,
six question workers, same two top-k policies, separate code checkpoint and final
synthesis. Reported **k=1 69/80 (86.25%)**, **k=2 70/80 (87.5%)**; k2−k1 +1.25
points, reported 95% interval [−2.5,+5.0]. Contingency: 68 both correct, nine both
wrong, one k1-only, two k2-only. Reported actual shared spend $0.2162; standalone
policy costs $0.1208/$0.1258 and sequential per-question wall means 24.83/24.95 s.
The report labels eighteen calls per standalone code policy (including shared
prefix synthesis); verify actual slot accounting against the transferred plan.
The two reported scopes cover 500+80 identities under separate runs, not a single
newly audited combined 580 campaign.

**Current interfaces and execution limits.** `MLPControllerSet` enforces separate
answer/code semantics and weight digests. `experiments/mlp_final_580.py` is the
later four-round entry point; the poster dual YAML still says two rounds. Do not
use that YAML alone to describe §6.12/6.14. Recent focused checks found a missing
answer-checkpoint dependency and a dual-profile validation mismatch in
`src/mlp_final.py`; code existing in Git is not proof that this clone can launch
all profiles. No checkpoint, source guard or historical hash was changed here.

**Comparison fairness.** The MLP's four rounds versus baseline graph arms' two,
the code study's evaluator image `4ed1fe2e…cfd094c0` versus earlier comparison
image `12b31c9b…5e34f677e30e`, separate collection epochs and six-worker code run
must be disclosed. MLP sequential/API-sum/estimated parallel-critical-path timing
is not the matched one-worker validation measurement. Report its timing separately,
or label a missing matched MLP cell. Do not headline negligible controller compute
as negligible total method cost: LLM continuations and up-front collection dominate.

The report's assertion that test data were not used for MLP tuning is an attributed
MLP-specific statement, not an independently verified clean-history guarantee for
the whole project. Current final scores cannot be used for additional selection
and still be described as untouched confirmation. Neither k1/k2 comparison alone
proves a routing benefit over an equal-round/no-edge baseline.

#### Cost and limitations specific to MLP work

The report's earlier approximate cumulative OpenAI spend through poster/development was **$13.90**, broken down as blind collection $1.45, gated round 1 $3.57, gated round 2 $4.01, live original-policy comparison $3.07, live delta-policy comparison $1.67, poster evaluation $0.13. These components mix **data collection/training research cost**, validation intervention studies and poster inference. They are not an inference cost per question for a deployed controller. The report mentions unpriced failed requests; their exact spend cannot be recovered from this narrative and must not be invented. These historical reported costs use $0.15/million input tokens and $0.60/million output tokens; do not substitute today's prices into saved accounting.

The updated report estimates approximately **$19.95 total** after both answer-only final runs (~$5.14), code-label collection (~$.69) and code final study (~$.22). These are narrative estimates rather than a locally verified cumulative ledger or provider invoice. Do not double-count shared-prefix and reconstructed standalone policy costs.

Scientific limits to preserve: development/validation reuse; heavy MMLU dominance; gated disagreement sampling; one stochastic branch per paired label; only a single model snapshot; single-edge labels versus multi-edge policy interactions; no varying temporal features in round-1 training; small number of changed outcomes; limited live-study power; provider failure exclusions retained rather than regenerated; no official-paper reproduction; no demonstrated final-answer benefit from learned edge selection. Receiver-level gains and good AUC/BCE are separate outcomes. A claim of superior expected vote utility requires its own evidence.

#### Documentation contradictions and specific artifacts to recover

Do not copy stale prose without checking dates and sections:

- README implementation tables still say genuine MLP training evidence is future work; historical reports show real OpenAI paired collection and training. The correct status is **trained models and development evidence exist; no demonstrated trained-controller accuracy benefit**.
- The newly merged MLP_REPORT now dates final answer results to December 8–9 and code training/final results to December 13–14; its header and §9 were updated. Claims in the interrupted draft that §9 still denied all test evaluation are superseded. Historical validation-probe contradictions and exact denominators should still be reconciled from the raw evidence.
- MLP report sections cover different dates, protocols and endpoints; do not assign every section the early validation analysis date.
- Protocol's first live-policy endpoint has 877/131, while the report's detailed final section uses 878/132. Raw canonical outcome/analysis evidence is needed for exact paper numbers.
- The public [poster score sheet](results/POSTER_SUBSET_120.md) says the MLP is absent and records other methods still incomplete. It is a dated Dec 5 snapshot, not a comprehensive current result table. MLP's later/historical section must be separately sourced.
- `docs/benchmark_comparison_baselines.md` records “Random Sparse Graph”; current decisions require the fixed `static_sparse` chain.

Recover these **local, gitignored** MLP materials from the original machine, without credentials: `results/openai_paired/bundles/` (21 blind exports), `gate/bundles/` (411 gated exports), `gate/results.jsonl` (status/exclusion/cost logs), source captures/collections and evidence roots, all checkpoint `.pt` and report `.json` files, `mlp_sweep.json`, agreement/delta/receiver reports, exact checkpoint hashes, `policy/results.jsonl`, `policy_delta/results.jsonl`, policy/delta analysis scripts and preregistration records, collection/analysis driver versions, and the poster plan/run/journal/score artifacts. The report refers to `/Users/himanishkolli/cse585/dynamic-multi-agent`; that historical path is not the current workspace. Do not interpret absence here as no experiment ever run, and do not manufacture replacement bundles to fill the gap.

The owner's earlier “everything except the MLP” statement records division of responsibility. Later MLP work is reported above; its remaining gap here is artifact transfer/audit, not proof that the experiments never happened. The final shared-versus-benchmark-specific training design was explicitly left to the teammate. This handoff selects no new target, model, budget or experiment.

### Single-agent and independent-reasoning baseline contracts

The seven original baseline methods are vanilla, CoT, self-consistency, fully connected, empty, ring and fixed static sparse. The six paper adaptations make 13 planned comparison baselines; the original MLP is the proposed controller arm, and heuristic is an optional diagnostic/ablation arm. Inclusion in the old plan is not evidence of completed evaluation. Sources: [baseline plan](docs/benchmark_comparison_baselines.md), [final settings](configs/baselines/final_test.yaml), [baseline runtime](src/baselines_final.py).

- **Vanilla:** one generation per numeric/option/code task with final-answer instruction; no requested step-by-step chain. Historical single-agent POC concise-explanation prompts and original Gemini pilot prompts are not automatically the same contract.
- **CoT:** one generation with explicit step-by-step instruction before final output. For HumanEval it requires exactly one terminal Python fenced block containing only the unchanged-scaffold function-body continuation.
- **Self-consistency, numeric/option:** five independent samples of the **same CoT prompt**, no inter-sample conversation. Aggregate parsed answers by plurality, numeric/letter deterministic tie break; missing samples abstain and are retained as invalid. This spends five calls per question and is not an eight-call four-agent/two-round communication graph.
- **Original graph arms:** four agents/two rounds, eight numeric/option calls, nine HumanEval calls including synthesis. Their concise-solution prompt differs from the explicit single-agent CoT contract; do not claim every arm differs only by graph edges when comparing with vanilla/CoT/SC or native paper methods.

The frozen [baseline config](configs/baselines/final_test.yaml) uses `gpt-4o-mini-2024-07-18`, temperature 1.0 (including vanilla), maximum 2,048 output tokens, 60-second timeout and 128,000-token context envelope. Different native paper methods use different calls, tools, prompt formats, stopping and training. A paper should report these as controlled deployment adaptations and disclose unequal inference budgets rather than treating all methods as call-matched.

#### Baseline prompt history and poster exposure must be disclosed

The [historical single-agent audit](docs/reasoning_modes_historical_audit.md) binds the old 282-question GPT-4o-mini POC to plan `af10ac554715ef4bb94bc79fde265540dcf96ec79f6d0ad44649d5a523ab98fd` and prompt SHA-256 `337c401649ab3bf04751688b488668b4f49df6b752a9b41425d32138d36d6444`. It verified 282 prompt hashes and 283 request-starts: 282 responses plus one failed request. Its 150 numeric prompts asked for concise explanation, its 100 option prompts for concise equations/checks, and neither explicitly requested step-by-step reasoning. Label these **legacy concise-explanation single-agent** results, not new vanilla or explicit CoT observations. Its 32 HumanEval prompts were legacy direct-code/vanilla-compatible with their own identity, and no portion was five-sample self-consistency. A failed provider attempt is not an SC ensemble member.

The protocol records subsequent answer-only vanilla replacement: current numeric/option vanilla permits working but does not request step-by-step reasoning. On Dec 6, numeric/option ties began resolving to the smallest number/earliest letter instead of a blank; final lines containing a marker plus extra text gained a last-number/last-letter fallback. Vanilla HumanEval changed to one fenced continuation without surrounding prose. The protocol explicitly states that the answer-only poster journal was discarded and vanilla rerun; do not claim every historical raw journal was preserved or every poster value arose under the original prompt.

The chat-history review of the relevant poster chat additionally found that the user saw a vanilla **8/20** result before requesting the permissive prompt and overwrite/rerun. This is evidence of post-observation protocol revision and belongs in the paper's development/exposure limitations. Current final vanilla temperature **1.0** reflects the later Dec 8 decision, not an assumption that all historical runs shared it. Bind every final reported row to the actual frozen prompt/parser/tie/temperature/source version. Do not rescore or relabel old outputs with current code without an explicit separate versioned analysis.

The five numeric/option final draws exclude the poster keys, which reduces direct question overlap for those tasks. **Twenty HumanEval poster tasks remain among the final 80**. Therefore the paper should not make an unqualified claim that the entire final set was never inspected during implementation. Explain the overlap and prompt-version history, distinguish MLP-specific no-tuning assertions from wider baseline development, and retain the test lock rather than silently replacing exposed tasks. Section 9.6 and Appendix A identify the exact poster conversation for this discovery.

#### HumanEval self-consistency: legacy unsupported records and completed opt-in run

Legacy [src/baselines_final.py](src/baselines_final.py), [src/reasoning_modes.py](src/reasoning_modes.py), and their original final/validation profiles leave HumanEval self-consistency unsupported. Do not turn those historical missing entries into zero accuracy or reuse a later implementation's results silently.

There is now an **additive opt-in implementation**, contract `self_consistency_humaneval_ast_v1`, in [src/self_consistency_humaneval.py](src/self_consistency_humaneval.py), [CLI](experiments/self_consistency_humaneval.py), [lock](configs/baselines/self_consistency_humaneval_v1.yaml), and [Dec 12 readiness record](research/self_consistency_humaneval_readiness_20261212.json). It samples five independent CoT continuations, groups valid programs by pinned Python AST equality, takes the largest group, and breaks ties/chooses a representative by earliest fixed sample index. All K slots are used; invalid samples remain recorded. All-distinct programs choose the earliest valid sample and are explicitly labeled. No hidden test, reference, execution or LLM judge enters selection. Only the committed selected program is functionally scored afterward in isolation.

This is selected-program **functional pass@1 after five generations**, not oracle pass@5 and not a one-call CoT baseline. AST equality is syntactic, not semantic equivalence. The code-only adapter's default final scope is the exact 80 HumanEval v2 test tasks (400 calls), with development scopes of two validation tasks (10 calls) or all 24 (120 calls). It does **not** implement a single full-580 CLI run. Separate five-benchmark SC and HumanEval results require explicit provenance if joined in a presentation.

The December 12 readiness record certifies offline/synthetic mechanics only. It
was superseded for execution status by the separate completed run
[results/sc_he_test80_20261214_114930/run/](results/sc_he_test80_20261214_114930/run/).
This completion read its saved eighty scores and four hundred response events:
**69/80 passing**, known cost **$0.084357450**, no generated programs executed by
this audit. The code-only result can fill a clearly identified opt-in SC HumanEval
cell; the older unsupported eighty records remain unchanged. This handoff does
not claim those programs were selected using hidden-test outcomes.

## 7. Six research-method adaptations

### Six research-framework comparisons: algorithms, adaptation boundaries, and evidence

This section describes the repository's controlled implementations. A framework's
name is not a claim to have reproduced its published numbers. Published-paper
settings, the behavior of a particular released implementation, this repository's
controlled profile, a synthetic fixture, a live smoke, development evaluation,
and the final 580-question evaluation are different evidence categories.
Descriptions below are supported by repository sources inspected on December 14,
2026; original research URLs/pins are transcribed from the retained implementation
audits and were not newly revalidated against moving upstream sites for this handoff.

For final-method details, read the source/config capsule bound to the actual paid
580-question run. Current working-tree defaults and old 2,286-question readiness
paragraphs are not substitutes for that capsule. The parent-pool plans and all
historical hashes remain historical records. Completion and current final scores
belong to the current final-run evidence, not the older readiness statements below.

The read-only December 14 completion audit at
`results/dysco_accuracy_recovery_20261214_v1/completion_20261214T154110Z_47139.json`
establishes all six methods at 580 committed/scored outcomes. The protocol's
earlier paragraph saying 37 DySCo HumanEval questions remain describes its
pre-recovery stop. It is not the final completion status. The recovery
`plan.json` embeds every original native plan in `methods[].native`; these
embedded plans were inspected for the actual settings below. In particular,
G-Designer actually used FOUR agents and AgentPrune FIVE agents with TWO
reasoning/FOUR code rounds; current YAML defaults differ.

#### DyTopo

**Identity and sources.** The implementation is
`dytopo_paper_grounded_gpt4omini_v1`, a paper-grounded adaptation of
arXiv:2602.06039v1. The research audit found no authenticated executable author
repository. It reviewed the independent `saeedanabtawi/DyTopo` repository at
`c5866a57f3f643bc780cc7c7fdc72fc194e339e3` only as third-party reference code;
that is not an official-code pin, dependency, or oracle. Appendix B prompt boxes
were missing from the inspected HTML conversion, so the retained author TeX was
the prompt evidence. See [DyTopo research plan](docs/dytopo_implementation_plan.md),
[integration guide](docs/dytopo.md), [method config](configs/dytopo.yaml), and
[implementation](src/methods/dytopo/).

**Participants and state.** Numeric/option tasks use three workers,
ProblemParser, Solver, and Verifier, plus a separate Manager. HumanEval uses four
workers, Developer, Researcher, Tester, and Designer, plus Manager. The Manager is
not an extra vertex in the worker-edge density statistic. Each worker reads its
original public task, current Manager goal, and frozen local memory. One JSON
response jointly contains public content, private content, need/query descriptor,
offer/key descriptor, and where applicable an explicit final-answer field.

**Routing.** After all workers in a round finish, pinned local MiniLM embeddings
are computed for need/offer descriptors. For recipient `i` and sender `j`, the
candidate similarity is `cosine(query_i, key_j)`. A directed edge `j -> i` is
eligible strictly above 0.3; each recipient keeps at most three incoming edges,
with stable integer-ID tie breaking. Self edges are excluded. The topology may
contain cycles. Routing affects the next round's worker state, not the worker
responses that induced the topology. A terminal round can therefore record edges
whose messages are never consumed; induced edges and consumed deliveries must be
reported separately.

Workers retain their own public contribution and cumulative selected private
contributions. Private role-addressed entries are serialized into one sender
payload; a named addressee never creates an unselected route. Private inbox order
is recipient similarity order. Manager public aggregation uses topological order
for DAGs and a deterministic minimum restricted in-degree order for cycles.
Cycles are not broken by deleting edges, and this ordering does not create
within-round worker dependencies. Manager sees all worker public outputs, not
their private payloads, and can broadcast guidance for the next round.

**Stopping and output.** Maximum ten rounds with Manager early stopping. The
initial goal is fixed without a paid initialization call. Final numeric/option
output is the terminal Solver's explicit answer; final code is the terminal
Developer's body continuation. There is no extra synthesis, vote, longest-code
selection, earlier-round fallback, or hidden-test selection. Numeric/option
payloads must contain only the answer. Invalid envelopes are retained as invalid.
The final lifecycle records known-accounting invalid questions as false and
continues; infrastructure/unknown-usage problems halt admission. Do not apply the
older development run's global parser-stop policy to claim a different final
failure policy.

**Fixed encoder and decoding.** MiniLM revision
`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, 384 dimensions, CPU float32, maximum
256 descriptor tokens, locally verified artifacts. No embedding API or learned
router checkpoint. The common model/decoding contract uses
`gpt-4o-mini-2024-07-18`, temperature 1, 2,048 output tokens, 60-second timeout,
zero automatic retries. The older serial profile's five-second interval is an
execution setting; final parallel scheduling must be read from the paid plan.
The paper's temperature .3, 3,000–5,000-token allowance, different backbones,
benchmarks, and unspecified final extraction are not a reproduced profile here.

**Task adaptations and tools.** HumanEval uses body continuations, no generated
code execution during reasoning, and terminal Developer selection. Tester
discussion is verbal analysis, not proof that tests executed. Functional scoring
occurs only after final commitment in the isolated evaluator. GSM8K,
Multi-Arith, SVAMP transfer math roles; AQUA-RAT and MMLU additionally transfer
them to five/four-choice answers. The guide explicitly labels these transfers as
not authenticated upstream task adapters. APPS, MATH-500, and Omni-MATH are not
evaluated by this repository's six-benchmark study.

**Historical operational evidence.** The reduced development requirement was
140 scored questions: 50 GSM8K, 50 AQUA-RAT, and ten each on the other four
benchmarks. A 27-question fresh supplemental run used 212 calls and $0.03382260;
one HumanEval header-instead-of-body final remained invalid. Combined known cost
was $0.14185290 plus $0.00181185 historical held exposure. The full historical
282 development questions were not completed and were no longer required under
that reduced operational scope. This is not a six-benchmark statistical accuracy
claim. Evidence: `results/dytopo_minimum_validation_20261201/audit.json`,
[validation membership](configs/dytopo_validation.json), and the protocol's
DyTopo bounded operational validation section.

**Verification and limitations.** Offline fixtures exercise orientation, strict
threshold equality, recipient caps, cycles, memory, private/public separation,
terminal selection, stop/forced-round behavior, reference canaries, replay,
conservative accounting, and the actual pinned encoder. Encoder numerical
regression is local, not official graph/trace parity. There is no task-trained
DyTopo routing checkpoint and no authenticated official-code parity claim.

#### DySCo

**Identity and sources.** `dysco_paper_guided_gpt4o_mini_v1` is a paper-guided
implementation of arXiv:2606.01828v1. The candidate repository in the retained
research contained a PDF, with no verified executable official implementation;
no official-code or trained-checkpoint parity is claimed. See
[research plan](docs/dysco_implementation_plan.md), [integration guide](docs/dysco.md),
[provenance](research/dysco/provenance.json),
[policy config](configs/dysco.yaml), and
[policy implementation](src/methods/dysco/policy.py). No offline controller
training/checkpoint fitting is required for this adaptation.

**Policy.** Six homogeneous model agents initialize independent answers and
reasoning with confidence; trust resets to `1/6` per question. At most three
communication rounds follow initialization. Each receiver selects two incoming
neighbors by the score `alpha*T + beta*c + gamma*D + delta*H - eta*L`, with
weights `.30, .20, .25, .15, .10`. `D` is canonical-answer disagreement for
numeric/option tasks (AST identity in opt-in code mode); `H=0` for homogeneous
agents. `L=min(1, utf8_bytes(answer + newline + reasoning)/(4*2048))` is a length
proxy, not billed tokens or measured dollar cost. Ties use ascending sender ID.

For every selected sender/receiver edge there is a targeted critique call. All
critiques see the same frozen old batch. Each agent then revises from its own
old state and selected critiques. All revisions finish before independent
verifier judging. Every revised state gets one same-model public-only judge
call returning a score in `[0,1]`. Judges receive public task, candidate answer,
and reasoning; no answer key, hidden tests, confidence/trust, or peer majority
is available to them. The judge is a fallible language-model assessment, not a
correctness oracle.

Trust updates simultaneously as `T_new=.5*T_old+.5*(.5*verifier+.5*agreement)`.
Agreement is membership in a unique unweighted plurality of revised answers;
tied plurality gives everyone zero agreement. Final vote mass sums `T*c` by
answer. Entropy uses natural logs over positive normalized vote masses. Stop
only after a completed communication round with a unique resolved vote and
entropy strictly less than .30. Weighted ties/zero mass remain unresolved. The
paper's additional confidence-stability prose condition is disabled. Revision
reasoning becomes the next state; adopted feedback IDs must identify selected
senders. These update-order, smoothing, verifier-mixture, and cost-proxy choices
are explicit local resolutions of underspecification.

**Calls and accounting.** Maximum calls per supported question are
`6 + 3*(12 critiques + 6 revisions + 6 verifiers) = 78`; a one-round consensus
normally uses 30. All critique, revision, and verifier calls count. Common exact
model/temperature/output/timeout/no-retry settings apply. Context excess is a
stop, not silent truncation. Known protocol invalids remain failed questions;
usage ambiguity stops new dispatch while already in-flight responses are retained.

**Prompt/parser history.** The retained v1/v2/v3 development prompt contracts
are distinct frozen evidence, not interchangeable runtime identities. Revision
clarification was motivated by prior-answer ambiguity; later enum-value
case-insensitivity preserved exact field labels and other constraints. Solve,
critique, and revision wording paraphrases Appendix A; the reference-free judge
is locally specified, so literal author-prompt parity is not claimed. Critiques
over 120 words and malformed/duplicate/missing fields are invalid; no repair
call, clipping, confidence imputation, or retry-until-correct.

**HumanEval support changed.** Old development/final preparations supported
only numeric/options (250 historical development questions or 2,206 parent-pool
questions) and explicitly marked code unsupported. That remains true of those
plans. The December 10 opt-in `dysco_humaneval_ast_v1` mode supports the exact
580 sample, including all 80 HumanEval v2 tasks, with a 45,240-call ceiling. See
[code contract](configs/dysco_humaneval_v1.yaml),
[code implementation](src/methods/dysco/code.py), and
[HumanEval support plan](docs/dysco_humaneval_support_plan.md).

Code mode uses strict JSON, shared continuation extraction with fixed-point
validation, AST-key grouping, weighted group voting, and selection of the
greatest trust-times-confidence contributor within the winning group, then
agent ID. AST equality is syntactic, not semantic equivalence. The new code
revision contract is answer-authoritative: a valid keep/revise label does not
veto its emitted answer; mismatches are recorded without repair. Do not erase
historical invalids from strict keep/change runtimes. Numeric/option behavior
is preserved by the extension. Final isolated functional scoring happens only
after commitment and never guides groups/selection/judges.

**Current source versus paid contract.** The completed 580 study used the older
strict JSON envelope/fixed-point body contract embedded in its native plan. The
post-diagnosis working tree requests reasoning first and accepts a single JSON
fence or an exact repeated function scaffold under new versions. Those offline
changes are not corrected final-test scores. The owner then stopped further
DySCo work and excluded it from paper evaluation. Its 66 code invalids remain
historical failures; saved-response diagnosis identifies 59 fenced-JSON revisions,
six full-program revisions and one syntax failure. This describes failure causes,
not the ungenerated trajectories or a hypothetical corrected method's accuracy.
See [diagnosis evidence](research/dysco_offline_diagnosis_20261214/evidence.txt)
and RESEARCH_INTENT_HANDOFF.md D17.

**Historical live evidence.** V1 smoke: ten items, one invalid, 364 API calls,
$0.03707625. V2: ten complete items, zero invalids, 6/10 correct, 444 calls,
$0.0481767; 96 judge responses parsed and critiques stayed within 94 words.
Later accepted bounded v3 operational validation: twenty fresh supported
development questions, zero invalids, 768 calls, $0.0824772, 6.13 minutes.
Small stochastic samples do not identify a causal prompt effect or prove an
accuracy improvement. Original failed/partial evidence is preserved.

The HumanEval validation smoke used four distinct validation IDs across two
frozen attempts: first two invalid because of wrong JSON keys; fresh explicit-key
wording then produced one selected program passing isolated tests and one invalid
outer Markdown JSON fence. Total 51 calls, $0.004874250, zero held exposure.
No item was repaired/regenerated. This establishes an operational isolated code
path and retained failures, not reliable conformance or accuracy benefit.
Evidence includes `results/dysco_live_smoke_index.json`,
`results/dysco_live_smoke_v2_index.json`, `results/dysco_validation_index.json`,
and `results/dysco_humaneval_validation_smoke_v3/review.json`.

**Concurrency qualifications.** The separate sixteen-worker candidate passed
99 offline checks with network/DNS blocked and no API key. Workers share one
500-RPM/200,000-reserved-TPM allocation, not sixteen allowances. This verifies
barriers, identities, reservations, draining and replay; it does not itself
measure live throughput. Final repaired accuracy used the source-bound execution
profile, and reviewed recovery retained exact failed-call holds/ceilings.

#### TodyComm

**Identity and sources.** A paper-based recurrent agent-potential
reimplementation, not an authenticated official-code reproduction. The retained
audit did not locate/verify an official repository, commit, configuration, or
released trained policy; this is a limitation of that audit, not proof none
exists anywhere. Principal specification is arXiv:2602.03688v2; weighted softmax
voting uses the clearer v1 section. See [research plan](docs/todycomm_implementation_plan.md),
[controlled live guide](docs/todycomm_live_controlled_v1.md),
[all-six profile](configs/todycomm/controlled_all_six_v2.yaml),
[training recipe](configs/todycomm/training_v2.yaml), and
[implementation](src/methods/todycomm/).

**Network and features.** Six agents, four rounds, recurrent scalar-potential
controller. Architecture is `Linear -> ReLU -> GRUCell -> Linear -> ReLU ->
Linear -> Sigmoid`, hidden dimension 128. Initial hidden states reset to zeros
per question. Every node updates recurrent state once per policy step, including
inactive nodes, plus an extra final update. Features are own solution/analysis,
weighted neighborhood solution/analysis, differences/persistence/agreement,
and nine named scalars in `features.SCALARS`. No reference/correctness/attack
label/global consensus is added to runtime features.

Feature concatenation order is this implementation's declared schema, not an
assertion of exact Appendix G order. The paper/audit separately supports hidden
dimension 128; tau .1 and degree budgets two are local settings. Without an
authenticated executable oracle, full architecture/feature parity remains
unverified even when individual dimensions agree with the paper.

The encoder is pinned local 384-dimensional MiniLM with prefix-256,
L2-normalized, CPU-float32 preprocessing. Zero vectors remain zero; there is no
feature standardization. Choice solutions are one-hot A–D/A–E; numeric solution
features embed `Solution: <normalized number>`. Input dimensions are 1,545 for
numeric/code, 785 for four-choice, and 787 for five-choice. Neighbor means use
previous potentials normalized over incoming neighbors, with uniform averaging
if all weights are zero; missing neighborhoods have zero summaries/scalars.

**Graph and execution.** Screen agents strictly above mean potential minus
`tau=.1`. Directed candidate edges among active agents rank by potential product,
then sender potential, then IDs. Respect allowed masks, maximum in-degree 2,
maximum out-degree 2, and acyclicity. A rejected preferred direction does not
automatically exclude the reverse direction if that reverse is allowed. Integer
IDs break topological ties. Round one is independent; later selected DAG parents
provide current-round outputs. Inactive agents retain their latest output and
its actual source round; they make no generation call and can later re-enter.
All nodes' recurrent states still update, which differs from simply deleting
inactive nodes. Communication history refers to outputs generated in the
relevant completed round, rather than broadcasting any stale output as fresh.

**Aggregation and code adaptation.** Numeric/options softmax weights over the
screened agents accumulate by valid answer, including invalid-answer abstainers
in the softmax denominator. Exact weighted ties/all-invalid outputs abstain.
There is no extra synthesis or judge call. Code agents emit body continuations;
features embed public response/code and syntax-check without execution. Final
code is the screened syntax-valid candidate with greatest controller potential,
then lowest ID. Hidden tests do not rank or repair candidates. Only committed
selected code is functionally scored inside the isolated evaluator. This code
selection is an explicit adaptation, not ordinary answer voting or semantic
code agreement.

**Training data and optimizer.** Membership lock
[training_membership_v2.yaml](configs/todycomm/training_membership_v2.yaml)
contains 32 fitting plus eight internal-development questions per benchmark:
192 fitting/48 internal-development total, source-training roles only,
selection seed 888. It excludes all historical 282 evaluation IDs/text groups,
active validation/test, reserved MMLU dev, and cross-benchmark role overlaps.
HumanEval 60/24/80 is the active source split; excluding eight historically
evaluated IDs leaves 52 eligible training tasks before selecting 32+8, leaving
twelve unused. These are internal fitting/selection subsets, not benchmark
test membership.

Four heads: numeric shared across GSM8K/Multi-Arith/SVAMP; four-choice MMLU;
five-choice AQUA-RAT; code HumanEval. Each head uses twenty Adam updates,
batch size 32 episodes, seed 888, learning rate `1e-4`, exploration epsilon .1,
discount gamma 1, evaluation every ten updates. Select between steps 10/20 by
highest mean per-benchmark internal-development accuracy, earliest-step ties.
The controlled REINFORCE loss rebuilds on-policy recurrent trajectories; terminal
correctness reward is binary with baseline zero. Executed Bernoulli action
probability after exploration flips is `epsilon+(1-2*epsilon)*potential`.
This correction and precise network/training choices are local, not verified
author defaults. Fitting rows, internal development, public episodes, selected
tensors, optimizer states, and paid ledger must stay associated.

**Paid training history matters for cost and provenance.** Early serial
training stopped on unknown-usage calls. Reviewed continuation epochs permitted
one replacement of each exact failed request while retaining old journal prefixes,
optimizer/recurrent state, known costs, and full held unknown exposure. Those
attempts were not free or automatic retries. Later a three-worker scheduling
continuation shared one 500-RPM/200,000-reserved-TPM allowance; batch optimizer
updates still waited for all ordered 32 episodes and all scientific settings
stayed fixed. Encoder and isolated code scoring were serialized. Offline replay
reproduced an already-paid full batch and optimizer state without new calls.
The trained-run/evidence pointer is `results/todycomm/latest_all_six_preparation.json`.

That pointer retains an old `parallel_epoch9_running` status and is not current
completion authority. The completed
`results/todycomm/all_six_goal_20261201_f2a88d86/training_run/training_audit.json`
records `real_training=true`, verified question exclusions, four changed-weight
selected heads, 40,628 physical calls, $7.311397200 known cost, $0.013081050 held
unknown exposure across eight reviewed attempts, zero blocking unknown attempts,
and no model/bound violations. Selected steps/internal-development accuracies:
numeric step 10, 23/24; four-choice step 20, 8/8; five-choice step 10, 8/8;
code step 10, 7/8. These are checkpoint-selection statistics on reserved training
holdouts, not held-out benchmark results or evidence of training benefit.
The same asset identities and steps are embedded in the paid 580 native plan.

**Completed historical final smoke.** The next paid smoke was redirected from
historical validation to first two frozen parent-test items per benchmark,
including test-80 HumanEval. The four completed all-six heads were reused.
December 4 final smoke completed 12/12 correct (2/2 code), 288 committed responses,
one retained connection-timeout attempt, $0.065648700 known token cost, within
its $5 cap. Credential-free replay added no calls. Evidence:
`results/todycomm/final_test_2286_v1/smoke_run/smoke_review.json` and
[smoke contract](configs/todycomm/final_test.yaml). This is an operational
test smoke, not controller-benefit evidence. It overlaps the poster by design;
five sampled-benchmark smoke/poster keys are excluded from the current 580 draw,
whereas HumanEval poster/smoke tasks remain in all-80 test membership. The later
580 study needs its own outcome/evidence inventory.

**Limitations.** Training completion, an internal-development selection score,
and a 12-question smoke are not an ablation showing benefit from training.
No adversarial version is evaluated here. Historical schema-1 canned graph
fixtures, random fixture weights, and old no-HumanEval statuses cannot be
presented as current real trained all-six results.

#### ST-EVO

**Identity and sources.** `st_evo_controlled_release_final_contract_v2` is a
controlled adaptation of the author-linked release at
`960692a658198642913a7551460fbdd496572b92` and paper arXiv:2602.14681v5. Paper v1
differs (including ring versus later chain anchor examples), so citations must
be versioned. No released benchmark scheduler weights/memory/probe were found
in the pinned tree; six local benchmark-specific v2 checkpoints were actually
trained here. See [research plan](docs/st_evo_implementation_plan.md),
[guide](docs/st_evo.md), [settings](configs/st_evo.yaml),
[final contract](configs/st_evo_final.yaml), and
[implementation](src/methods/st_evo/).

**Algorithm/execution.** Four ordered role agents, three DAG dialogue
iterations, separate final-decision LLM call. Spatial edges carry current
iteration predecessors; temporal edges carry completed previous-iteration
outputs. The released GCN/flow scheduler is ported to native torch with compatible
parameter names and numerical parity against torch-geometric 2.6.1. Twenty flow
steps, 100 latent draws, release sampling/Gram regularization, training-only
trajectory memory capacity twenty. Latent samples are local tensor draws,
not 100 paid LLM completions. Query, round, prior graph/trajectory conditioning,
topology generation, memory/popularity, and final-answer selection must be
described as separate pieces.

Corrections/adaptations include registered positional embeddings, non-mutating
conditioning, deterministic CPU per-question RNG, and neutral `p=.5` for
undefined constant-score normalization. The strict helper preserves the original
defect for parity diagnostics. The production profile is the release algorithm,
not the paper Algorithm 1's unresolved alternative integrator or a fabricated
learned confidence probe.

**Uncertainty and requests.** Shared exact model, temperature 1, 2,048 output
tokens, official endpoint, timeout/no-retry guards. ST-EVO explicitly requests
top-20 token log probabilities. The release token entropy statistic sums
`-exp(logp)*logp` only over returned alternatives without full-vocabulary mass
renormalization. Agent uncertainty takes the highest 20% of token entropies
(at least one), with `.5*mean + .5/(1+variance)`. This is a release top-k-derived
uncertainty statistic, not full-vocabulary entropy or externally calibrated
confidence. Read [entropy.py](src/methods/st_evo/entropy.py) and training
code when writing the exact reward/memory admission objective.

**Training and role separation.** Per benchmark: forty training questions,
eight reserved source-training internal holdouts, seed 42, batch size four,
ten optimizer updates, learning rate .1. Selection excludes local validation/
test, reserved MMLU dev, historical evaluation exposure and cross-benchmark
duplicates. HumanEval uses active v2 training IDs, excludes eight historical
validation IDs even though v2 now calls them train, leaving 52 eligible before
40+8. Evaluation freezes weights, training memory and popularity and provides
no gradients, memory admission, or checkpoint selection from final answers.

First v1 training encountered strict choice-format failures. All fifteen v1
questions with any dispatched call (two GSM8K/thirteen AQUA-RAT) were uniformly
retired from new fitting regardless of correctness; same seed-order replacements
were drawn after the reserved holdouts. V2 repeats existing final-output contracts
at system priority without changing extractors. The exposure lock is
[st_evo_training_exposure_v2.json](configs/st_evo_training_exposure_v2.json).
Old outputs/costs remain. HumanEval code-fence failures during v2 training remained
ordinary false rewards after a reviewed continuation, without replacing tasks.
All six v2 plans subsequently completed forty real episodes and ten updates,
with exact optimizer/RNG/member provenance and no-call completed resumes.

**Prompts/tools.** Role titles and no-demo role prompts are controlled choices;
no arithmetic/code tools or public-example feedback. HumanEval uses function-body
continuations, rather than restoring released full-code/public-test behavior.
The final test inference uses
`st_evo_self_contained_continuation_shared_parser_v1`, the original single-agent
continuation parser, and self-contained imports/helpers within the body. Raw
continuations or one enclosing code fence are allowed without modifying logic;
ambiguous prose/multiple programs remain invalid. Peer code mentioned in text
is not automatically imported. Reused v2 checkpoints were trained under their
historical prompt contract; they were not retrained under this final inference
contract. This must be disclosed as a changed inference prompt/parser.

**Completed development evaluation and extraction caveat.** The original
282-question development run completed December 2: GSM8K 47/50, AQUA-RAT 44/50,
Multi-Arith 49/50, SVAMP 46/50, MMLU 37/50, HumanEval 18/32. Eleven invalid
finals (one SVAMP/ten code) remain false. There were 3,667 physical evaluation
attempts, 3,666 known logical responses and one explicitly approved exact
unknown-request replacement. Six checkpoint/memory/popularity states stayed
fixed. Index: `results/st_evo_original_282_index.json`.

The historical baseline parser accepted fenced code, while historical ST-EVO's
stricter path did not. Reapplying the baseline extraction policy to *saved*
ST-EVO finals yields 24/32 diagnostic functional passes, with six fenced programs
passing unchanged. Independent same-isolation recheck confirmed baseline 28/32
and ST-EVO diagnostic 24/32. Original official-to-this-run score stays 18/32;
24/32 is a separately labeled extraction diagnostic, not a regenerated run or
retroactive result overwrite. An early claim that the baseline did not emit
fences was corrected: all 32 baseline finals were fenced. The retained v2 diagnosis
preserves the older mistake. Never compare 18/32 against 28/32 without disclosing
the extraction mismatch, or turn 24/32 into a final-test score.

**Historical cost and pacing deviation.** Known API cost $3.201907500 included
completed v2 training $1.344405300, retired training $0.085870950, internal holdouts
$0.268249050, and evaluation $1.503382200. Held unknown usage $0.004206450 remained,
for $3.206113950 known plus held. Local compute unmetered. The historical
actual-dispatch audit measured peak 61 RPM/202,281 reserved TPM, 1.1405% above
the extra 200,000 per-instance allowance, though below the supplied account
limits when scaled to seven equally paced jobs. Original strict audit remains
a failure. Corrected schema-v2 pacing uses actual dispatch time, keeps in-flight
reservations active, and releases cancelled pre-dispatch admissions. This
correction was offline-verified, not retroactively applied to historical paid
bytes. Do not hide this deviation by citing only account-wide headroom.

**Reproduction limitation.** The paper's reported gpt-oss-120b HumanEval
73.28% vanilla to 94.36% ST-EVO is not reproduced by the tool-free GPT-4o-mini
adaptation. Code parity, actual local training, development outcomes, and later
final test are separate claims.

#### G-Designer

**Identity and sources.** Controlled integration of author-linked released
deterministic GCN code, commit `a6efcfa3b40bb4d9cbf46f883a95d62020bd8251`.
The normative paper audit uses arXiv:2410.11782v3. The released commit predates
that paper version. The paper's virtual-node VGAE/refinement implementation and
matching checkpoints were not available in the inspected release. Do not call
this implementation the paper's VGAE. See [research/discrepancy map](docs/g_designer_implementation_plan.md),
[guide](docs/g_designer.md), [policy](src/methods/g_designer/policy.py),
[released graph kernel](src/methods/g_designer/official_graph.py), and
[controlled settings](configs/g_designer/controlled.yaml).

**Actual released architecture.** Local MiniLM role/profile and query vectors
are concatenated at every agent; there are N agent nodes rather than an N+1
task virtual node. Deterministic GCN `(768,16,384)`, dropout .5 while training,
log-softmax output, then MLP `(384,16,16)`. Symmetric inner products min-max
normalize to `[-1,1]`, which become sigmoid Bernoulli logits at temperature 1.
This lacks Gaussian mean/variance heads, latent reparameterization, ordered
task-conditioned sketch decoder, low-rank/SVD refinement W, nuclear-norm/anchor
losses, and paper's .01 sampling temperature. Zero-range normalization halts
rather than inventing a fallback graph. Candidate order can bias realized
direction even though raw logits are symmetric.

**Execution and tasks.** The actual 580-question native plan and archived
checkpoint provenance use FOUR agents, three rounds, graph seed 42. The active
working-tree YAML/default policy now says five; it does not rewrite the trained
graphs or paid run. Query-conditioned
logits are computed per query, not learned from every new response. Ordered
cycle-filtered spatial sampling creates a same-round DAG; temporal communication
uses completed previous-round outputs and no temporal edges in initialization.
Optimized spatial true, optimized temporal false in this controlled profile.
Roles/prompts/messages preserve native-domain release rendering; controlled
extensions map Multi-Arith/SVAMP to math-domain roles and AQUA-RAT to choice roles.
Native release domains are GSM8K/MMLU/HumanEval. Unlike the no-tool adaptations
above, G-Designer uses isolated arithmetic/code public-example tools and code
reuse when public checks pass. Hidden tests are a distinct evaluator-only path.
Do not present these tool differences as a purely graph-only comparison.

The local executor has a summarizer after each round; the last summary is scored
and summaries are not fed back into the next round. This is an explicit local
aggregation decision in the final paid source capsule. The historical
`results/g_designer_final_test_v3/runtime/src/methods/g_designer/executor.py`
instead made one final decision after all rounds; its smoke/training evidence
has that historical behavior. Final 580 has a nominal 15 calls/question
(`3*(4+1)`) and 8,700 total allowance, before public-tool reuse; the original
twelve-item smoke had 156 calls (`12*(3*4+1)`). The pinned release audit describes its async
graph's one final decision after all rounds; paper Algorithm 1 places aggregation
inside the loop. Describe the local choice, rather than asserting all aggregation
matches released code. A node may reuse public-test-passing code and skip a paid
generation; physical calls can therefore differ from nominal agent steps.

**Training.** Six separate domain-specific checkpoints, each forty disjoint
source-training questions, ten updates of batch four, seed 42. Adam optimizes
only GCN parameters under mean `-log_probability*binary_correctness`; the MLP
is saved but not optimized, and no paper nuclear-norm/anchor objective is added.
The upstream mixed train/evaluation loops were not imported: evaluation is
separated/frozen with explicit canonical membership exclusions. All six final
checkpoints are audited against every final question ID/normalized text across
benchmarks, with archived training provenance and hashes.

Initial MMLU training collapsed to identical role logits after seven updates
at query 32. Its original paid evidence is retained. A fresh recipe keeps the
same questions/initial tensors/kernel but lowers learning rate from .1 to .01
for MMLU and HumanEval; other four remain .1. This was a training-only numerical
decision, not held-out selection. The precise recipe and reason are in
[training_recipe_v2.json](configs/g_designer/training_recipe_v2.json).
All six accepted final checkpoints completed forty real episodes/ten updates;
failed attempt costs remain separately counted.

**Tools and verification.** Real local encoder verified at 384 dimensions with
full artifact/dependency identities; separate isolated/reference and host encoder
environments have separate digests and should not be conflated. Public tools
run unprivileged, read-only root, network disabled, resource/output/time bounded;
hidden evaluator is a separate operation with synthetic pass/fail preflight.
`artifacts/g_designer/upstream/source_audit.json` and `parity.json` retain numerical
GCN/logit/sampling/update and native role/decision-message parity. This is
component/released-code parity, not full local per-round aggregation equality
or numerical reproduction of the paper.

**Historical smoke.** December 2 original twelve-question development smoke
scored 9/12 with zero invalids, 156 paid calls, all known usage. Training cost
including failed MMLU attempt was $0.89754975; smoke $0.04007055. Six model/Adam/RNG
replays and completed resumes added no calls. Index:
`results/g_designer_live_smoke_index.json`. Remaining development/final outputs
must be taken from their own later studies, not an extrapolated smoke estimate.
Local compute/preparation costs are unknown when unmeasured, not zero.

**Reproduction limits.** Paper equations have unresolved maximize/minimize and
refinement solver/rank/support details. The inspected release had no redistribution
license or matching VGAE checkpoints in its tree; repository audit records this
specific inspected state, not a global permanent claim. A paper should identify
the released-GCN adaptation and all tools/aggregation/extension choices clearly.

#### AgentPrune

**Identity and sources.** `controlled_no_tools_flattened_v1`, with current
AgentPrune-local `explicit_choice_v2` answer contract. Author-linked graph-policy
reference is commit `c544dd6a1858c02c6d5d371d23c6e6ff55e0be21`; paper audit is
arXiv:2410.02506v1, *Cut the Crap*. It is a controlled adaptation, not numerical
paper reproduction. The paper low-rank objective lacks a sufficiently specified
released implementation and was not silently approximated. See
[research plan](docs/agentprune_implementation_plan.md), [guide](docs/agentprune.md),
[config](configs/agentprune.yaml), [graph](src/methods/agentprune/graph.py),
[executor](src/methods/agentprune/executor.py), and
[final guide](docs/agentprune_final_test_plan.md).

**Graph and rollout.** Independent learnable Bernoulli logits and support masks
for spatial and temporal candidates, initialized at probability .5. Spatial
self edges excluded and ordered additions cycle-filtered to a DAG. Temporal
edges use only the preceding completed round, can include self-memory, and are
absent in initialization. Current-round DAG predecessors reach later agents,
so round one can already communicate, unlike the legacy synchronous topology
runner's independent first round. Per-question conversation state resets.

The actual 580 native plan freezes FIVE agents for every benchmark, TWO
reasoning rounds and FOUR code rounds, plus a paid final summarizer. These
settings come from the compatible v2 trained bank, not the newer default YAML,
which now says four math agents/one reasoning/two code rounds. Current defaults
must not be used to describe collected final results. The paid
profile learns both spatial/temporal masks, sampled inference, one-shot pruning,
rate .25, configured pruning interval five, ten optimizer iterations, batch four,
five unique setup questions per benchmark, Adam learning rate .1, seed 42.
Twenty-five percent is the configured mask-pruning fraction, not guaranteed
twenty-five percent fewer prompts/tokens/costs.

Released rounding removes at least one supported edge even at configured
pruning fraction zero. Therefore a zero-rate run is not an unpruned dense
comparator. A true dense arm uses complete base support with deterministic
spatial cycle filtering and temporal candidates. Sampled inference and
deterministically retained support are separate policies. Current funded
development/final profile is pruned-only; the dense arm is not evidence already
collected. Training/logit/mask freezing precedes all evaluation.

**Training pool and leakage.** Five disjoint source-training setup questions
per benchmark (thirty total), deterministic selection. Canonical validation/test,
reserved dev, cross-benchmark duplicate groups, historical evaluation exposure,
and duplicate setup questions excluded. Active v2 HumanEval training is required
even when the historical development cohort refers to v1. Thirty unique setup
questions are repeatedly used for ten batches of four rollouts per benchmark;
do not call these 240 independent training questions. Learned banks retain
mask/logit/Adam/RNG/setup history, and final test reuses six completed v2 banks
without new setup training.

**Prompts/tools/tasks.** Common exact model and generation settings. Fixed
ordered roles, locally versioned prompts flattened into one user-message
backend, no generated-code tools, arithmetic execution, Wikipedia, few-shot
examples, public-test feedback, or public-test code reuse. HumanEval uses body
continuations rather than upstream full fenced modules; only the final
committed program reaches isolated hidden tests. AQUA-RAT/Multi-Arith/SVAMP
adapters are controlled extensions; dedicated released adapters were unavailable.
Final summarizer calls are charged, not mislabeled as free voting.

**Graph-policy parity.** The optional reference loads only the pinned upstream
graph class with fake nodes, without provider/tool imports. A 108-combination
oracle covers rounds/seeds/optimization flags/repeated pruning and Adam updates,
sampled edges, cycle exclusions, log probabilities, logits, masks. This establishes
the scoped graph-policy correspondence, not upstream prompt/tool/result equality.

**Historical full development run and choice-contract revision.** Real setup
and pruned-only original 282 evaluation completed December 2: 3,040 setup calls,
3,422 evaluation calls, all known usage, no failures/held charges, $0.8186064 setup
+ $0.88175805 evaluation = $1.70036445. Eleven choice-format invalids (nine
AQUA-RAT/two MMLU) remain false. No dense ablation occurred. Evidence:
`results/agentprune/pruned_validation_smoke_282_live_v1/completion_verified.json`.

Offline inspection found all eleven invalids had explicit letters; eight letters
agreed with references and three did not. New `explicit_choice_v2` adds a stricter
plain final-line prompt and bounded cosmetic parser; it also rejects five legacy
syntaxes previously accepted. Five of eighty setup rewards differ under the new
contract, so old banks cannot silently be reused as v2. Original scores/banks
are immutable; fresh training and prospective validation were needed.
See [findings](docs/agentprune_invalid_answer_findings.md) and
[answer lock](configs/agentprune_answer_contract_v2.json).

The fresh v2 study eventually completed all six banks and twelve independent
development choice questions: twelve canonical final lines, zero invalids,
AQUA-RAT 4/6 and MMLU 6/6. Three sleep-associated connection/read-timeout failures
were retained and exact uncommitted calls recovered after operator review.
Known cost $0.7901463 plus $0.00545715 held exposure. No evaluation call failed;
keyless completed replay added no calls. The completed status supersedes its
earlier stop reports without deleting them. Evidence:
`results/agentprune/choice_v2_format_check_12_live_v1/completion_verified.json`.
This validates a bounded development format check, not final superiority,
zero-failure guarantees, or pruning-vs-dense savings.

**Reporting limits.** Setup cost must be reported separately and included in
total method cost. Evaluation-only savings, setup-inclusive savings, and a
break-even count are valid only for an explicitly collected complete compatible
pruned/dense ablation with known usage. Current pruned-only runs cannot prove
these. Peer bytes/messages are not model-token counts. Nominal call ceilings,
reserved worst-case exposure, actual known costs, and invoice reconciliation are
different quantities. Final comparisons use same-question held-out outcomes,
not the historical development smoke.

#### Cross-method scientific limitations to state explicitly

- All six share the exact GPT-4o-mini snapshot/primary decoding contract, but
  have different prompts, role counts, rounds, learned data budgets, selection
  rules, output envelopes, auxiliary judge/summarizer calls, tool access,
  latent computations, and token contexts. Differences cannot be attributed
  solely to communication topology without additional controlled ablations.
- DyTopo and DySCo do not require offline fitted router checkpoints here;
  AgentPrune, G-Designer, ST-EVO, and TodyComm do. The supervised project edge
  MLP is a seventh distinct controller family with reported trained/final-test
  studies whose original raw artifacts still require transfer and audit here.
- Same-round DAG execution in AgentPrune/G-Designer/ST-EVO/TodyComm has causal
  within-round paths. DyTopo/DySCo use completed-batch barriers of their own.
  Legacy empty/ring/dense/static-sparse baselines use previous-round messages.
  A graph diagram alone does not identify the temporal computation.
- Public-example tool success is not hidden-test correctness. AST agreement,
  agent confidence, judge score, consensus entropy, syntax validity, smoke
  accuracy, and checkpoint completion are not substitutes for final scoring.
- Synthetic fixtures certify mechanics, not benchmark accuracy. Small live
  operational smoke outcomes do not prove accuracy benefit, robust format
  conformance, causal prompt improvements, or matching published-paper results.
- Preserve declined/unavailable native task coverage in historical reports.
  Current all-six support does not retroactively turn earlier unsupported
  HumanEval rows into evaluated outcomes.
- Some corrections followed training/development evidence; others followed inspected
  poster/test-related outputs (section 9.6). Every result retains its own frozen
  contract. Do not assert that every choice preceded all held-out inspection, or
  use current final scores to select checkpoints, repair outputs or extend trials.
- Final known-invalid answers remain false; missing outcomes and pending
  evaluator infrastructure are separate coverage categories. Keep physical
  attempts, explicit replacements, held unknown charges, and interrupted
  epochs in cumulative cost/provenance.
- The retained original source audits certify their dated pins. A paper's
  bibliography should independently verify exact titles/authors/versions and
  metadata before submission; do not use a moving main branch or a similarly
  named third-party implementation as an official reference.

#### Recorded external source entry points

These are the versioned links already recorded in the repository's research
audits. They are a bibliography starting point, not a new literature search.

- [DyTopo paper v1](https://arxiv.org/abs/2602.06039v1), author TeX
  [source archive](https://arxiv.org/src/2602.06039v1).
- [DySCo paper v1](https://arxiv.org/abs/2606.01828v1);
  [PDF-only candidate at the reviewed commit](https://github.com/lzhts1/DySCo/tree/ea0696f59402da22fe80b1d7f23cf2419a7e142b)
  is not executable official-code evidence.
- [TodyComm paper v2](https://arxiv.org/html/2602.03688v2), with
  [v1](https://arxiv.org/html/2602.03688v1) explicitly used for the weighted-voting
  convention in the retained audit.
- [ST-EVO paper v5](https://arxiv.org/html/2602.14681v5),
  [pinned author-linked release](https://github.com/decisionintelligence/ST-EVO/tree/960692a658198642913a7551460fbdd496572b92).
- [G-Designer paper v3](https://arxiv.org/html/2410.11782v3),
  [pinned released GCN](https://github.com/yanweiyue/GDesigner/tree/a6efcfa3b40bb4d9cbf46f883a95d62020bd8251).
- [AgentPrune / Cut the Crap paper v1](https://arxiv.org/html/2410.02506v1),
  [pinned author-linked graph-policy code](https://github.com/yanweiyue/AgentPrune/tree/c544dd6a1858c02c6d5d371d23c6e6ff55e0be21).

## 8. Results, timing, costs and artifact availability

### Final outcomes and evidence boundaries (rechecked December 15, 2026)

This section is based on read-only inspection of artifacts already present locally; the December 15 completion audit rechecks baseline membership/counts, the six-method saved completion summary, single-worker traces and separate SC code scores. No inference was launched, no scientific artifact was changed, and no old journal was rewritten. Its derived baseline/timing summaries are handoff calculations, not newly saved official campaign reports. Paths below are relative to the repository root; preserve the underlying local artifacts if handing the repository to another machine.

#### Latest completion status supersedes earlier progress descriptions

The saved [final recovery completion audit](results/dysco_accuracy_recovery_20261214_v1/completion_20261214T154110Z_47139.json) has `complete: true`: all six research methods each have 580 committed and 580 scored questions, with no remaining/unscored items. The audit itself made zero provider calls. Its plan ID is `7b12c95916e46a795f705b5e955a0385ebfd92d4da7012c77316952e065769c6`; its file SHA-256 at inspection was `b2ce3cdd600b37a19dd349768d04704b568e30c636e870bbb7c6ec6a4f8752d7`.

The protocol's December 14 recovery narrative (543 committed for DySCo and 37 remaining) describes the pre-recovery state. Earlier “framework readiness,” unsupported-DySCo-HumanEval, 2,286-question readiness, and December 12 remaining-count paragraphs are historical milestones. Do not use those paragraphs to assert current incompleteness or current non-support; read their dated context and the latest exact plan/audit. The existing old evidence remains valid for its own scope.

All seven baseline method directories under [results/baselines_sample_580](results/baselines_sample_580) contain 580 outcomes and 580 score records. I compared all outcome key sets directly with the flattened `keys` in [configs/final_test_sample_580.yaml](configs/final_test_sample_580.yaml): all seven match exactly (zero missing/extra keys). Legacy Self-Consistency has 500 scored numeric/option outcomes and 80 explicit unsupported HumanEval records; unsupported is not a failure or an accuracy of zero.

#### Final research-method correctness counts

**Reporting scope:** DySCo is retained here as historical evidence, but the owner
subsequently excluded it from paper evaluation/results and kept it in related
work. This exclusion followed observed results/offline diagnosis; disclose that
history. The requested paper comparison contains five included research methods,
seven simpler baselines, and whatever MLP rows the teammate can substantiate.

Each numeric/option denominator is 100; HumanEval is 80. Accuracy percentages are the following counts divided by those denominators. Invalids remain in denominators and score false. These numbers are observed single-campaign results, not evidence of statistical superiority, a multi-seed estimate, or an official-paper reproduction.

- **agentprune**: GSM8K 90/100 (90%); AQUA-RAT 76/100 (76%); Multi-Arith 100/100 (100%); SVAMP 94/100 (94%); MMLU 79/100 (79%); HumanEval 63/80 (78.75%).
  Invalid counts in the same benchmark order: 1, 4, 0, 0, 2, 0.
- **dysco**: GSM8K 86/100 (86%); AQUA-RAT 55/100 (55%); Multi-Arith 99/100 (99%); SVAMP 85/100 (85%); MMLU 72/100 (72%); HumanEval 14/80 (17.5%).
  Invalid counts in the same benchmark order: 2, 3, 1, 2, 2, 66.
- **dytopo**: GSM8K 84/100 (84%); AQUA-RAT 84/100 (84%); Multi-Arith 99/100 (99%); SVAMP 88/100 (88%); MMLU 79/100 (79%); HumanEval 56/80 (70%).
  Invalid counts in the same benchmark order: 2, 0, 0, 0, 0, 11.
- **g_designer**: GSM8K 94/100 (94%); AQUA-RAT 82/100 (82%); Multi-Arith 100/100 (100%); SVAMP 96/100 (96%); MMLU 84/100 (84%); HumanEval 57/80 (71.25%).
  Invalid counts in the same benchmark order: 0, 0, 0, 0, 0, 4.
- **st_evo**: GSM8K 91/100 (91%); AQUA-RAT 84/100 (84%); Multi-Arith 100/100 (100%); SVAMP 94/100 (94%); MMLU 85/100 (85%); HumanEval 66/80 (82.5%).
  Invalid counts in the same benchmark order: 0, 0, 0, 0, 0, 0.
- **todycomm**: GSM8K 92/100 (92%); AQUA-RAT 85/100 (85%); Multi-Arith 100/100 (100%); SVAMP 94/100 (94%); MMLU 82/100 (82%); HumanEval 71/80 (88.75%).
  Invalid counts in the same benchmark order: 0, 3, 0, 0, 1, 0.

The very low DySCo HumanEval result is an actual completed **code adaptation** result: 14/80 correct and 66 invalid. Preserve and explain protocol-invalid versus functional-wrong cases from the per-question evidence. It must not be changed to “unsupported,” dropped from the denominator, automatically regenerated, described as native official DySCo code performance, or attributed to a specific parser cause without inspecting the exact traces.

#### Final baseline correctness counts

Source: each method's existing `outcomes/*.json` joined by filename to `scores/*.json` under `results/baselines_sample_580/`. Method binding: [execution.json](results/baselines_sample_580/vanilla/execution.json); plan ID `5fef0eaed95702be7aa2cc342ffa0d67c0ac09eaae64933d6e6677fc69d3e87c`. There is no newly produced aggregate report implied by this listing.

- **vanilla**: GSM8K 93/100 (93%); AQUA-RAT 79/100 (79%); Multi-Arith 100/100 (100%); SVAMP 92/100 (92%); MMLU 78/100 (78%); HumanEval 67/80 (83.75%).
- **cot**: GSM8K 93/100 (93%); AQUA-RAT 80/100 (80%); Multi-Arith 99/100 (99%); SVAMP 92/100 (92%); MMLU 87/100 (87%); HumanEval 66/80 (82.5%).
- **self_consistency**: GSM8K 92/100 (92%); AQUA-RAT 83/100 (83%); Multi-Arith 100/100 (100%); SVAMP 96/100 (96%); MMLU 82/100 (82%); HumanEval unsupported (80 records, no calls).
- **empty**: GSM8K 90/100 (90%); AQUA-RAT 87/100 (87%); Multi-Arith 100/100 (100%); SVAMP 95/100 (95%); MMLU 81/100 (81%); HumanEval 67/80 (83.75%).
- **ring**: GSM8K 94/100 (94%); AQUA-RAT 84/100 (84%); Multi-Arith 100/100 (100%); SVAMP 95/100 (95%); MMLU 83/100 (83%); HumanEval 69/80 (86.25%).
- **static_sparse**: GSM8K 92/100 (92%); AQUA-RAT 82/100 (82%); Multi-Arith 100/100 (100%); SVAMP 94/100 (94%); MMLU 80/100 (80%); HumanEval 71/80 (88.75%).
- **fully_connected**: GSM8K 90/100 (90%); AQUA-RAT 84/100 (84%); Multi-Arith 100/100 (100%); SVAMP 93/100 (93%); MMLU 82/100 (82%); HumanEval 68/80 (85%).

Baseline invalid/unparseable handling requires the actual schema: `resolved`, `resolved_tie`, and `recorded` are successful aggregate-record statuses, not invalids. For this inspection, null supported predictions were: Vanilla 1 GSM8K + 1 AQUA-RAT; CoT 1 Multi-Arith + 1 MMLU; empty 1 AQUA-RAT; ring 1 AQUA-RAT; static_sparse 1 AQUA-RAT; fully_connected 0; Self-Consistency 0 on supported tasks. The 80 null SC HumanEval predictions are unsupported. A null-prediction count does not equal all functional code failures or all invalid individual sampled agent responses.

The baseline contract is pinned in [configs/baselines/final_test.yaml](configs/baselines/final_test.yaml) and [src/baselines_final.py](src/baselines_final.py): GPT-4o-mini-2024-07-18, temperature 1.0 for **all current sample arms including Vanilla**, 2,048 output-token cap, four agents/two rounds for graph arms; five independent CoT samples for Self-Consistency; direct single-call Vanilla and single-call CoT. Graph arms use eight agent calls plus one synthesis for HumanEval (so 4,720 planned successful generation calls for 580 questions). Empty still runs all four agents in both rounds; sparse communication reduces received content, not the number of agent calls. `static_sparse` is the fixed directed chain 0→1→2→3; ring adds 3→0, and fully connected has all 12 non-self directed edges. Poster Vanilla used a different temperature contract historically and must retain its label.

The additive [HumanEval Self-Consistency opt-in contract](configs/baselines/self_consistency_humaneval_v1.yaml), implemented by `experiments.self_consistency_humaneval`, consumes all five slots, groups valid programs by pinned Python AST, picks the largest group with fixed sample-index tie breaking, and evaluates only the selected program after commitment. It is a separate lifecycle. The baseline results above are the legacy unsupported HumanEval arm. Its completed separate test-80 run was subsequently found and rechecked: 69/80, 400 responses and $0.084357450 known cost. Label the opt-in contract/run explicitly rather than rewriting the legacy unsupported row above.

#### Final inference tokens, physical calls and conservative charges

All monetary values here are USD. One nano-USD = 1e-9 USD. Historical pricing is frozen at 150 nano-USD per uncached input token, 75 cached-input, 600 output. This is experiment accounting at the pinned rates, not a claim about today's prices. Known charges use provider-reported usage. Unknown-usage reservations stay held separately and must not be silently counted as zero or called known billed charges. Budgets/call caps are ceilings, not observed costs/calls.

The six-method saved completion audit includes cumulative imported plus recovery physical calls and conservative accounting:

- **agentprune**: 7,181 physical calls; known $1.672114050; held $0.001468050; dollar cap $20; physical-call cap 7,281.
- **dysco**: 21,912 physical calls; known $2.401875300; held $0.001544100; dollar cap $30; physical-call cap 45,240.
- **dytopo**: 6,631 physical calls; known $1.153600950; held $0.000000000; dollar cap $10; physical-call cap 24,000.
- **g_designer**: 8,493 physical calls; known $2.282906850; held $0.000000000; dollar cap $15; physical-call cap 8,700.
- **st_evo**: 7,541 physical calls; known $2.765183400; held $0.002378100; dollar cap $30; physical-call cap 7,541.
- **todycomm**: 13,921 physical calls; known $3.012298500; held $0.001657050; dollar cap $241.666666666; physical-call cap 13,921.

Six-method totals: **65,679 physical calls; known $13.287979050; held $0.007047300**. This is this final-test campaign only, not total research spend. Training/profile/embedding acquisition, pilot, poster, validation, and standalone timing expenses belong to separate phases.

The following baseline totals were recomputed by streaming each existing `calls.jsonl` once, keeping the last state of each physical attempt and applying the pinned ledger formula in [src/method_execution.py](src/method_execution.py). This was an arithmetic read-only summary; it did not independently reverify every historical journal hash-chain/approval, so use the native ledger/recovery audit for a publication audit.

- **vanilla**: 580 physical calls; 60,958 input tokens; 91,341 output tokens; known $0.063948300; held $0.000000000; 0 retained unknown-usage attempts. Cached-input tokens: 0.
- **cot**: 580 physical calls; 67,658 input tokens; 171,053 output tokens; known $0.112780500; held $0.000000000; 0 retained unknown-usage attempts. Cached-input tokens: 0.
- **self_consistency**: 2,500 physical calls; 257,975 input tokens; 730,332 output tokens; known $0.476895450; held $0.000000000; 0 retained unknown-usage attempts. Cached-input tokens: 0.
- **empty**: 4,722 physical calls; 994,609 input tokens; 863,599 output tokens; known $0.667350750; held $0.002886150; 2 retained unknown-usage attempts. Cached-input tokens: 0.
- **ring**: 4,720 physical calls; 1,479,503 input tokens; 913,372 output tokens; known $0.769948650; held $0.000000000; 0 retained unknown-usage attempts. Cached-input tokens: 0.
- **static_sparse**: 4,721 physical calls; 1,350,344 input tokens; 893,640 output tokens; known $0.738735600; held $0.001915650; 1 retained unknown-usage attempts. Cached-input tokens: 0.
- **fully_connected**: 4,721 physical calls; 2,365,609 input tokens; 919,563 output tokens; known $0.906579150; held $0.001420650; 1 retained unknown-usage attempts. Cached-input tokens: 0.

Legacy baseline totals: **22,544 physical calls; known $3.736238400; held $0.006222450**. Legacy SC includes no code calls, making its total cost denominator different. Normalize benchmark costs by that benchmark's supported task count and state what calls are included. The graph-baseline prompt-token differences show why communication can affect costs even when every agent always executes.

Per-benchmark baseline known costs from the same one-pass journal summary (order GSM8K, AQUA-RAT, Multi-Arith, SVAMP, MMLU, HumanEval) are:

- **vanilla**: GSM8K $0.014324, AQUA-RAT $0.024173, Multi-Arith $0.007595, SVAMP $0.007619, MMLU $0.005273, HumanEval $0.004964.
- **cot**: GSM8K $0.019362, AQUA-RAT $0.030259, Multi-Arith $0.012113, SVAMP $0.012318, MMLU $0.021839, HumanEval $0.016890.
- **self_consistency**: GSM8K $0.096488, AQUA-RAT $0.148621, Multi-Arith $0.059198, SVAMP $0.063091, MMLU $0.109498, HumanEval unsupported/no calls.
- **empty**: GSM8K $0.133940, AQUA-RAT $0.215712, Multi-Arith $0.077033, SVAMP $0.079376, MMLU $0.105608, HumanEval $0.055682.
- **ring**: GSM8K $0.157260, AQUA-RAT $0.245071, Multi-Arith $0.089433, SVAMP $0.092069, MMLU $0.124914, HumanEval $0.061201.
- **static_sparse**: GSM8K $0.150661, AQUA-RAT $0.235073, Multi-Arith $0.085596, SVAMP $0.088523, MMLU $0.119252, HumanEval $0.059630.
- **fully_connected**: GSM8K $0.185604, AQUA-RAT $0.290522, Multi-Arith $0.106587, SVAMP $0.110058, MMLU $0.146105, HumanEval $0.067704.

The separate SC code run adds **400 response events / $0.084357450 known**.
Thus legacy baseline accounting plus this code-only run is 22,944 attempts/events
as counted by their respective ledgers, $3.820595850 known, and unchanged legacy
held exposure $0.006222450. Treat this as an explicitly combined two-contract
presentation, not a rewritten unified SC generation run. The original code-SC
plan, selected-program AST contract and evaluator identity accompany that cell.

#### Primary requested latency: completed twelve-method one-worker validation study

The owner explicitly replaced the four-worker measurement target with **one
question worker, one active method at a time**, including all seven simpler
baselines and five included research methods; MLP and DySCo are excluded. The
current measurement lock is
[configs/single_worker_timing_20261214_v1.json](configs/single_worker_timing_20261214_v1.json),
with recovery locks/guides linked in [docs/single_worker_timing.md](docs/single_worker_timing.md).
The requested-scope report is
[the saved completion record](results/single_worker_timing_recovery_20261214_v2/skip_dysco_handoff/requested_scope_report.json).

The December 15 read-only audit independently read **all 1,728 accepted traces**:
144 per method, 120 measured (twenty per benchmark) and twenty-four warm-ups.
Every trace is complete, uncached, one-worker and without a detected sleep event.
Measured means recompute to the report values. Benchmark order below is GSM8K,
AQUA-RAT, Multi-Arith, SVAMP, MMLU, HumanEval; each benchmark mean uses twenty
measured questions, and each overall mean weights those six groups equally.

- **vanilla**: mean **2.607 s/question**; benchmark means in the stated order: 3.793, 4.849, 2.013, 1.995, 1.332, 1.657 seconds; 1 measured invalid outcomes retained.
- **cot**: mean **4.533 s/question**; benchmark means in the stated order: 4.428, 5.465, 3.240, 3.224, 5.626, 5.216 seconds; 0 measured invalid outcomes retained.
- **self_consistency**: mean **22.938 s/question**; benchmark means in the stated order: 26.134, 29.065, 17.040, 16.411, 25.114, 23.862 seconds; 0 measured invalid outcomes retained.
- **fully_connected**: mean **26.003 s/question**; benchmark means in the stated order: 36.046, 37.812, 22.367, 18.236, 26.841, 14.715 seconds; 0 measured invalid outcomes retained.
- **empty**: mean **22.687 s/question**; benchmark means in the stated order: 31.719, 35.044, 17.784, 15.923, 23.047, 12.603 seconds; 0 measured invalid outcomes retained.
- **ring**: mean **23.339 s/question**; benchmark means in the stated order: 33.290, 33.575, 18.631, 16.531, 24.614, 13.394 seconds; 0 measured invalid outcomes retained.
- **static_sparse**: mean **20.602 s/question**; benchmark means in the stated order: 27.768, 31.592, 16.658, 15.279, 20.292, 12.025 seconds; 0 measured invalid outcomes retained.
- **dytopo**: mean **29.526 s/question**; benchmark means in the stated order: 10.763, 21.165, 8.854, 9.376, 27.182, 99.816 seconds; 2 measured invalid outcomes retained.
- **st_evo**: mean **58.621 s/question**; benchmark means in the stated order: 68.874, 73.645, 48.909, 47.305, 61.934, 51.062 seconds; 0 measured invalid outcomes retained.
- **agentprune**: mean **35.707 s/question**; benchmark means in the stated order: 42.606, 46.016, 28.548, 25.696, 38.744, 32.631 seconds; 3 measured invalid outcomes retained.
- **g_designer**: mean **42.855 s/question**; benchmark means in the stated order: 53.981, 41.576, 41.715, 38.547, 50.325, 30.986 seconds; 2 measured invalid outcomes retained.
- **todycomm**: mean **75.109 s/question**; benchmark means in the stated order: 96.823, 108.300, 65.500, 59.081, 82.749, 38.200 seconds; 0 measured invalid outcomes retained.

These are **observed validation generation durations**, including admission waits,
in-question local/tool work and instrumentation. Startup/client construction and
final functional scoring are excluded. Valid timing traces can record an invalid
model outcome; keep those outcomes in the denominator. Report the twenty-four
warm-ups separately, rather than using all 144 for the primary mean. Timing-only
trials are not new final-accuracy evidence. HumanEval SC timing uses its explicit
AST opt-in contract, not the legacy unsupported baseline code arm.

Historical complete method trials were retained across execution epochs; sleep-
interrupted Static sparse and DyTopo trials remain censored, with fresh whole
trials collected under reviewed recovery. The DySCo skip was implemented at a
method boundary before its trial started; TodyComm retained its prior allowance.
Known cumulative study cost is **$3.694147650**, including interrupted trials;
this is not inference cost for the 580 test. The source completion chat rounded
accepted-trial spend to $3.58. The audit binds the actual report and original roots;
it did not independently reconcile a provider invoice or every ledger event.

This primary panel supersedes the older four-worker panel for the owner's desired
latency presentation. Do not substitute parallel batch throughput, sum of provider
latencies or the MLP report's estimated parallel critical path. The MLP has **no
matched one-worker validation trial in this collection**; its separately reported
final-study timing must be labeled accordingly. Scheduling, collection epochs,
provider drift, tools and response-length differences remain limits.

#### Historical four-worker timing: superseded as the primary latency presentation

Historical four-worker metric decision: [configs/observed_question_timing_20261213_v1.json](configs/observed_question_timing_20261213_v1.json), SHA-256 `8722f9db05d41caf423198e84f7cbfaff48a02829c2c5a2b39bd3c1047f687b5`. Source plan: [results/runtime_timing_validation_20261213_recovery_v1/plan.json](results/runtime_timing_validation_20261213_recovery_v1/plan.json), ID `60682d38e1b90febec72d7af6b281d995a538b00596cf2d25973d9a4d81ae736`.

Question membership is validation only: 4 warm-ups plus 20 measured per benchmark, 144 per method/864 total. The membership lock is [configs/standalone_timing_validation_20261212_v1.json](configs/standalone_timing_validation_20261212_v1.json); seed 20261212 with public input-length strata. Historical development roles, including active v2 HumanEval validation only, remain distinct from final testing. Coverage audits exclude actual fitting/internal-development keys and normalized question groups.

Each method runs alone in a separate fresh process with **four concurrent question workers**, one 500-RPM / 200,000-reserved-TPM allocation, 0.12-second minimum starts, GPT-4o-mini-2024-07-18, temperature 1.0, 2,048 output-token cap, zero API retries. Scientific method-specific behavior/checkpoints/tools remain frozen. Primary metric is the arithmetic mean of each measured complete trace's monotonic `seconds`, **including quota/admission waits, local work, in-question tools and timing instrumentation**. Startup and final functional scoring are separate. Retained invalid outcomes are included. Batch elapsed / questions is throughput and must not be substituted for mean question latency.

The means below were recalculated directly from `METHOD/traces/*.json` in the recovery directory. All six have exactly 120 measured and 24 warm-up traces, all 144 `complete=true`, `cached=false`, and exactly one session ID per method. This is a descriptive observed mean; no new bootstrap intervals or 580-question forecasts were calculated or required.

- **dytopo**: measured mean **75.232 s/question**; warm-up mean 67.980 s (24 questions); secondary all-144 mean 74.023 s.
  Measured means by benchmark (20 each): GSM8K 20.782 s, AQUA-RAT 26.258 s, Multi-Arith 21.792 s, SVAMP 23.055 s, MMLU 27.530 s, HumanEval 331.977 s.
  Measured invalids in that order: 0, 0, 0, 1, 0, 2. Session `363d323e463e4db985bc88c18395fec6`.
- **st_evo**: measured mean **110.482 s/question**; warm-up mean 98.222 s (24 questions); secondary all-144 mean 108.439 s.
  Measured means by benchmark (20 each): GSM8K 111.564 s, AQUA-RAT 112.982 s, Multi-Arith 96.882 s, SVAMP 96.828 s, MMLU 128.707 s, HumanEval 115.931 s.
  Measured invalids in that order: 0, 0, 0, 0, 0, 0. Session `6a62a2c609f8493d923ed5f29d7cbaae`.
- **agentprune**: measured mean **85.558 s/question**; warm-up mean 73.355 s (24 questions); secondary all-144 mean 83.524 s.
  Measured means by benchmark (20 each): GSM8K 81.872 s, AQUA-RAT 81.992 s, Multi-Arith 71.646 s, SVAMP 68.030 s, MMLU 92.475 s, HumanEval 117.335 s.
  Measured invalids in that order: 0, 3, 0, 0, 0, 0. Session `06498f6b833d4c03a32c28f0a4117c57`.
- **g_designer**: measured mean **120.744 s/question**; warm-up mean 103.269 s (24 questions); secondary all-144 mean 117.832 s.
  Measured means by benchmark (20 each): GSM8K 140.028 s, AQUA-RAT 109.948 s, Multi-Arith 129.006 s, SVAMP 125.877 s, MMLU 130.864 s, HumanEval 88.743 s.
  Measured invalids in that order: 0, 0, 0, 0, 0, 1. Session `160d2d1be39d4d3ba6fc353dd6df7dbf`.
- **dysco**: measured mean **199.450 s/question**; warm-up mean 168.166 s (24 questions); secondary all-144 mean 194.236 s.
  Measured means by benchmark (20 each): GSM8K 237.520 s, AQUA-RAT 282.688 s, Multi-Arith 170.179 s, SVAMP 160.823 s, MMLU 171.381 s, HumanEval 174.108 s.
  Measured invalids in that order: 0, 1, 0, 0, 0, 14. Session `f25e63356fae46448e42735124775b97`.
- **todycomm**: measured mean **145.270 s/question**; warm-up mean 132.567 s (24 questions); secondary all-144 mean 143.153 s.
  Measured means by benchmark (20 each): GSM8K 154.001 s, AQUA-RAT 163.425 s, Multi-Arith 132.528 s, SVAMP 126.768 s, MMLU 171.366 s, HumanEval 123.531 s.
  Measured invalids in that order: 0, 1, 0, 0, 0, 0. Session `b953846b86bd4999afa5aa5b033dc762`.

The December 12 G-Designer trial failed on HTTP 520 after three saved responses and one unresolved dispatch (four censored warm-up traces, zero committed questions). The reviewed recovery retained whole completed DyTopo/ST-EVO/AgentPrune trials and started a wholly fresh G-Designer trial plus previously unrun DySCo/TodyComm trials. Three known responses and four physical attempts from the aborted G-Designer trial remain in cumulative accounting; unknown charge 1,731,600 nano-USD remains held. The reviewed G-Designer cumulative ceiling rose from 2,160 to 2,164 for this explicit new measurement allowance. This was not an automatic request retry, cached-question timing, or correctness-driven selection. See [timing recovery decision](configs/standalone_timing_recovery_20261213_v1.json) and [guide](docs/g_designer_timing_recovery_20261213.md).

Freshness is per method, with disclosed collection epochs, not one uninterrupted six-method campaign. Hosted API drift, provider-failure probability, quota behavior and local tools affect generalizability. The six means are on validation timing questions, not observed means over their final-test 580 trajectories. Baseline call latency exists separately (`completion.latency`; `_question_latency` sums provider-reported successful-call latencies), but baseline runs are not part of this six-method matched standalone timing study; do not place those different definitions into a common latency column without explicit labeling.

The obsolete full-580 quota-replay/bootstrap forecast was deliberately dropped after the user clarified observed average question time. Historical forecast coordinators/plans remain preserved, and a null `standalone_runtime_estimate` in the latest final audit is expected; it does not mean the observed timing trials are missing. The latest recovery audit's 1,896.443-second elapsed value covers the DySCo recovery continuation only; it excludes historical parent elapsed and cannot be quoted as the whole final-test runtime or any method's mean latency.

#### Failure and recovery disclosure for the paper

- Invalid protocol/final responses are retained and scored false when accounting is known. No question substitutions, answer-repair calls, earlier-answer fallback, correctness screening, or post-test controller tuning are justified by completion.
- Unknown usage, unresolved dispatch/local operations, model mismatch, corrupt evidence and context/budget violations stop dispatch. Recovery requires a new source-bound plan and explicit reviewed allowance, while preserving the original halt/journal/source snapshot/receipt/hash and charge hold.
- Baseline empty stopped after 356 scored questions with HTTP 503, and fully-connected after 326 with a provider error without retained HTTP status; later additive exact-slot recovery preserved the unknown attempts. The final empty journal carries **two** unknown attempts, so the December 10 paragraph alone is not its complete later failure history. Static-sparse also has one retained unknown attempt. Use the relevant `recovery_20261210_*` and `recovery_20261211_static_sparse_v1` evidence before giving a complete operational chronology.
- The December 13 accuracy continuation halted at 05:14 ET December 14 on one unanswered DySCo HumanEval verifier request. The frozen client retained connection/timeout mapping, **no HTTP status or precise transport cause**. It completed all 500 numeric/option and 43 code questions before the reviewed recovery. [configs/dysco_accuracy_recovery_20261214_v1.json](configs/dysco_accuracy_recovery_20261214_v1.json) authorized one exact failed-request/hash/lease replacement, preserved the 1,544,100-nano-USD held charge and physical attempt, and retained the existing $30/45,240 ceilings; only DySCo ran with four workers. The new completed 580 audit is the outcome evidence.
- Accuracy generation used multiple scheduling/continuation epochs (original six-method parallel plan, sixteen-worker then four-worker profiles, controller performance repair, final DySCo recovery). This is operational continuity with carried-forward saved responses, not independent replicate trials and not a clean standalone method timing comparison. Scientific sources/checkpoints and membership stayed frozen under the continuation contracts.

#### Reproducibility and artifact transfer

At inspection, `git ls-files` returned **no tracked files** inside `results/baselines_sample_580`, `results/dysco_accuracy_recovery_20261214_v1`, or `results/runtime_timing_validation_20261213_recovery_v1`. A fresh clone therefore does not automatically contain these paid final outcomes, final audit, or timing traces even though the paths exist on this machine. Existing public readiness summaries describe earlier scoped evidence; they do not substitute for transferring final evidence.

The teammate needs an explicit artifact bundle containing exact source-bound plans/manifests, frozen source capsules, membership/config locks, public questions with separate scoring references, outcomes/scores, timing traces/startup/scoring evidence, checkpoint/embedding identities and files, dependency/container pins, completion audit, recovery decision/review, funding/launch provenance and necessary hash-chain/controller evidence. Keep private credentials out; raw journals/receipts/account metadata can remain private while publishing reviewed reports and checksums. This handoff request does not authorize publishing private artifacts.

Copied artifact bundles should be audited offline before manuscript numbers are finalized. Do not regenerate missing paid results to make a clean clone look complete. A missing file is unavailable evidence, not an incorrect result or zero cost.

#### Publication conclusions supported by this inspection

The project has saved final outcomes for six paper-guided adaptations and seven legacy baseline campaigns; DySCo is excluded from the owner's final paper evaluation scope. The separate SC code run completes opt-in code coverage. The later twelve-method one-worker timing study is the primary requested latency evidence; six-method four-worker timing is historical. The MLP report adds answer/code final-test scopes with different rounds, timing definitions and evaluator provenance, and missing local raw artifacts. These do not establish official-paper parity, full 2,286-question/full-MMLU evaluation, multi-model generality, statistical superiority or learned-routing benefit over a matched baseline. Report benchmark-specific accuracy together with invalid rates, calls/tokens/inference charges, method-specific adaptations and exclusions; separate training spend, validation timing and operational final elapsed. Formal paired uncertainty analysis may be done offline from saved per-question evidence under a declared analysis plan, but was not performed by this handoff inspection.

## 9. Historical decisions recovered from the project chats

### 9.1 Original proposal and scope evolution

The original user-supplied proposal was titled **Dynamic Communication Topologies
for Scalable Multi-Agent Systems**. Its full text is preserved in Appendix B.
It proposed adapting edges between rounds from intermediate responses, initially
scoring edges independently, initially prioritizing task accuracy while measuring
cost, and later considering edge interactions, explicit cost optimization,
application on top of existing topology generators, agent-count scaling and
feature ablations. These are **proposed research directions**, not a list of
completed experiments. In particular, do not claim that the existing MLP loss
already optimizes a joint accuracy/cost reward or that a large-agent scaling
study has been run.

The initial mock's repeated 10/10 score prompted a discussion of real benchmark
evaluation. The apple-example mock is a routing fixture, not evidence that the
benchmarks are saturated or that the controller solves reasoning tasks. Early
“evaluation-only” adapter recommendations and generic 60/20/20 split proposals
were revised. The adopted policy preserves existing source test membership,
creates development roles separately, and keeps every derivative of a question
in one role. References to AgentDropout, Guided Topology Diffusion, EIB-Learner
or multi-agent debate in the proposal/history are literature context; they are
not additional completed rows of the current 13-baseline comparison.

Chat provenance: `01a204c1-e540-7f63-ac49-a4bace3eb9fc` (**Summarize the codebase**).
The owner later concentrated on infrastructure and non-MLP comparisons while
leaving controller research to the teammate. See
`01a20aca-c359-7091-a972-3e4dfa2241e0` (**Prepare for model development**) and
`01a22ee1-418b-7f00-81c4-aa5ddc41b0ac` (**Check implementation of project goals**).

### 9.2 Infrastructure was developed before neural-model claims

The explicitly requested engineering work was reliable execution, snapshot
saving/restoration, integrated paired experiments, artifact validation/reporting,
and reproducible offline acceptance. Early chat assessments saying paired
collection was partial predate its implementation. The final teammate should
inspect the actual current interfaces and evidence guards, rather than copy
the oldest “not implemented” checklist.

Two specific integrity repairs have scientific relevance: failed-call token
accounting must not reuse stale `backend.last_response` usage from an earlier
request, and scoring must reject a valid supplied plan belonging to a different
paired collection. They prevent false cost totals and incorrectly bound labels.
Their dedicated plans are [failure-token accounting](docs/failure_token_accounting_plan.md)
and [paired-score binding](docs/paired_score_plan_binding_plan.md). These fixes do
not establish that every old journal can be retrospectively certified without
inspection. Historical hashes remain unchanged.

### 9.3 Model choice and the historical single-agent sanity check

The owner wanted a shared, affordable model that left room to study communication.
Gemini alternatives were explored during billing/setup and for earlier pilots;
the controlled comparison settled on exact `gpt-4o-mini-2024-07-18`. Do not merge
Gemini and OpenAI rows or attribute differences entirely to model strength:
prompt formatting, reasoning settings, output contracts and sampling differed.
There is no demonstrated multi-backbone generalization from this final study.

The completed **282-question GPT-4o-mini single-agent validation sanity check**
used temperature 1 and a 2,048-token cap, one canonical answer per question:

- GSM8K 44/50; AQUA-RAT 40/50; Multi-Arith 49/50.
- SVAMP 47/50; MMLU 37/50; historical HumanEval 28/32.
- All 32 code outputs extracted/parsed; four code failures were functional
  failures, not formatting failures. Zero invalid/truncated final answers.
- 282 successful requests and one earlier 401 attempt: 283 physical attempts.
  Known token cost $0.030866550; $0.001429950 unknown-usage maximum reservation.

Sources: [results summary](results/gpt4o_mini_poc_v1/results_summary.md),
`full_report.json`, `full_verification.json`, and `run/generation.jsonl` under
that same local study. These are development sanity-check numbers, not final
580 scores. Its numeric/choice prompts request concise explanations and are
classified **legacy concise-explanation single-agent**, not automatically the
later controlled Vanilla or explicit CoT. Code is legacy direct-code /
Vanilla-compatible with its exact original identity. The prompt-binding audit
is [docs/reasoning_modes_historical_audit.md](docs/reasoning_modes_historical_audit.md).

A strong single-agent baseline does not invalidate the project; it constrains
possible improvement and makes unnecessary communication costly. Never invent
an assumption that multi-agent reasoning must beat one agent.

### 9.4 The comparison set and fixed sparse decision

The owner saved 13 comparison baselines: Vanilla, CoT, Self-Consistency; fully
connected, empty, ring and sparse; DySCo, DyTopo, TodyComm, ST-EVO, G-Designer and
AgentPrune. The early sparse label “Random Sparse Graph” was explicitly replaced
with the existing fixed `static_sparse` graph. The owner twice declined random
graph generation. There is no authorization or scientific requirement to add
random static graphs because an old comparison list still uses that phrase.

Chat provenance: `01a23298-7e69-7cb0-acf4-7a71b528f074`
(**Save benchmark comparison baselines**) and
`01a232a3-40dc-70c2-a3b0-ba86bc63c81b` (**Plan experimental reasoning modes**).
The latter chose five CoT samples for SC, shared normalized-answer voting and
initially unresolved ties as incorrect, while deferring HumanEval SC. Later
deterministic tie selection superseded that original tie policy for new runs.

### 9.5 Method verification meant adaptation, not universal parity

The owner requested independent checks against papers/released sources because
some adapted methods performed below simpler approaches. The resulting audit
explicitly declined a claim that every public equation, decoder, prompt,
training objective and runner matches. Where a paper and released code disagree,
this repository follows a documented choice rather than both simultaneously.
These distinctions are substantive paper limitations, not implementation trivia.

The post-poster changes discussed in the chat included DyTopo's horizon from
three to ten; per-round G-Designer summaries; newer G-Designer/AgentPrune default
agent/round settings; and DySCo enum/answer-authoritative compatibility changes.
Training artifacts imposed additional compatibility constraints: the actual
580 run retained four-agent G-Designer graphs and five-agent AgentPrune banks
with two reasoning/four code rounds. “We changed the config to match the paper”
does not establish those values were used in the collected results.

Chat provenance: `01a24e89-e0c2-7b81-8af4-9e53151b1424`
(**Let's use the web and think very hard to verify that we have implemented each of the 6 recreated paper methods correctly**).
The detailed method section above is the source-based account; brief historical
one-sentence summaries sometimes describe the paper, while the code implements
the released adaptation (especially G-Designer).

### 9.6 Poster inspection, prompt revisions and exposure disclosure

In the poster chat, low original direct-answer Vanilla performance led the owner
to question forbidding reasoning and request a more permissive definition. The
owner also requested inspection of unparseable answers and code continuations.
Subsequent discussions changed deterministic tie handling and allowed bounded
format extraction under new contracts. Those historical requests do **not**
mean a reference answer may be used to resolve an ambiguous output, or that
every malformed program should be repaired until it passes.

The original direct-answer Vanilla 8/20 GSM8K diagnosis is a different prompt
experiment, not the final Vanilla row or evidence about GPT-4o-mini's standard
published GSM8K performance. Existing POC rows also have distinct prompt identities.
Keep original diagnostics and altered definitions labeled separately, even if
the user originally suggested overwriting them. The handoff made no overwrite.

The December 6 baseline parser/code/tie changes and later method adaptations
need to be described alongside the poster exposure. Five sampled benchmarks
exclude poster keys; HumanEval retains 20 poster tasks. Do not describe this as
an entirely untouched 580-task blind evaluation. This does not justify silently
substituting new tasks or changing the frozen test now.

Chat provenance: `01a24974-221f-7692-a431-1c1e45024036`
(**Let's get an agent running the 20*6 question benchmark on everything except for the the mlp.**),
especially imported turns 8–17, 49, 64–71. The latter discuss parser constraints,
not authorization for hidden-reference-guided repair. The actual retained
contracts and outcome files decide what was executed.

### 9.7 Current splits and decoding were explicit later decisions

The December 1 decisions froze the specific MMLU test-153 and migrated HumanEval
to 60/24/80 while preserving previously evaluated validation exposure. On
December 8 the owner requested 100 test questions per non-code benchmark excluding
poster keys, kept all 80 code test tasks, and asked that clone users be able to
find those decisions. That is why the README, AGENTS and protocol are important.

The same later chat changed **future Vanilla runs to temperature 1**, including
the 580 study. Older temperature-0 Vanilla plans/results remain historical.
Vanilla means one standard prompt without an explicit step-by-step directive;
temperature is not the mechanism that enforces one answer or forbids reasoning.
The exact final sample plan binds temperature 1 for all current baseline arms.

Provenance: `01a23447-dd18-73e1-8356-96977bc2d3b0`
(**Prepare DySCo API comparison**) for split decisions, and
`01a25be5-88c6-7463-9c30-a762f2e89c0f` (long cost-analysis chat; ID used here
because its title is unwieldy) for the 580 selection, Vanilla temperature and
fresh method plans. An earlier proposed source-training budget of 40 was not
adopted as one universal budget: actual method recipes differ.

### 9.8 MLP discussions contain hypotheses that remain untested

The owner's questions clarified A→B versus B→A, thresholds versus global top-k,
all four agents running, previous-round versus same-round paths, and why receiver
gains can disappear at a group vote. The training labels and live studies above
are the evidence. “The group vote is the bottleneck” is an interpretation of
those two-round experiments, not proof that more rounds cannot help. No
round-count intervention establishes that conclusion.

A third round could enable temporal features and propagate a correction further,
but changes the label horizon and inference budget. Confidence-weighted voting,
log-probability tie resolution, different aggregators, multi-edge interactions
and revised targets were discussed as ideas. They are not completed MLP features
or validated remedies. The original paired MLP collection did not save token
log probabilities, so it cannot be retrospectively rescored with them. ST-EVO's
separate log-probability use does not change that fact. Token probability,
self-reported confidence, answer correctness and causal message utility are
different quantities.

Provenance: `01a25be5-88aa-79e0-b751-0c674f1adf2a` (MLP explanation chat),
`01a256ef-3c29-74e3-aec1-2b19c681b69b` (critical-path chat), and
`01a256ef-3c37-7890-8b43-e6c6dd15f38e` (all-four-agents/context-cost chat).
The comparison-method summary chat `01a256ef-3c4b-7650-a510-58864ea040f9`
supports the narrower proposed distinction of paired edge labels; it does not
prove a novelty claim. See Appendix A for exact app-returned titles.

### 9.9 Runtime target changed; accuracy results were preserved

The owner initially wanted per-question latency and later parallelized final
accuracy for efficiency. After shared-controller contention, the adopted workflow
separated standalone validation timing (one active method, four workers) from
parallel final accuracy. Reducing workers alone was not represented as a database
repair; a separate controller repair and sustained offline proof were required.

The original timing pipeline attempted a 10,000-draw full-580 runtime forecast.
After measured timing finished and local forecasting delayed accuracy, the owner
clarified the target as the **average observed question duration**, independent
of the arbitrary 580-task batch size. The forecast was stopped; completed timing
evidence was retained; remaining accuracy launched through its independent
continuation. This is a metric clarification, not a missing final latency study.
Do not resurrect the obsolete forecasting requirement or substitute parallel
throughput for the requested mean question latency.

The owner's “unlimited budget” reply concerned the frozen validation timing
study. Exact reviewed plans/receipts still bounded that study, and this handoff
does not authorize new inference, retries, MLP evaluation or paid experiments.
Elapsed-time forecasts and cost forecasts in chats were provisional planning
estimates; measured outcomes and ledgers supersede them.

Provenance: `01a26764-a705-7ad1-bc72-5382199ae6ff`
(**Find remaining 580 benchmark runs**), `01a26ada-9e14-7843-a4e2-49efe62ecaa3`
(**Create runtime estimation plan**) and `01a26fda-b098-7b80-86dd-308e23515b33`
(**Find the 580-question benchmark plan**). Final recovery evidence supersedes
earlier progress predictions in those chats.

### 9.10 Later scope corrections and owner clarifications

The completed intent recovery supplies more detail than this historical overview.
The owner clarified that 100 test questions per non-code benchmark balances useful
coverage and inference expense; no power calculation was supplied. Final MLP
shared-versus-specialized design was left to the teammate. The originating reason
for four agents/two rounds and exact later HumanEval split counts remains unknown
in the reviewed discussion. Do not fill those gaps with the assistant's minimal-
communication explanation or an invented industry standard.

Later chats explicitly request one-worker timing, exclude DySCo from evaluation
while retaining related-work mention, and confirm the completed opt-in SC code run.
The newly merged MLP report adds later four-round answer/code studies; this is
separate evidence, not proof of why the original two-round defaults were chosen.
See [owner clarifications](docs/chat_review/owner_clarifications.json) and the
source keys in RESEARCH_INTENT_HANDOFF.md for substantive reasons and quotations.

## 10. Paper-writing requirements, limitations and remaining work

### 10.1 A practical manuscript structure and claim checklist

Use the original proposal and verified implementation to explain the problem,
then describe edge semantics, observable features, paired-label construction,
model objective and policy selection. Give the experimental protocol before
results: source/split locks, sample size, task formatting, exact backbone,
temperature/token caps, prompts, roles/agents/rounds, aggregation, tool access,
training membership, and invalid/unsupported handling. Results should bind each
row to a frozen plan/checkpoint/source identity, not to today's defaults.

Reasonable manuscript components are:

1. Introduction and related work: the utility of intermediate response signals;
   existing sparse/dynamic topologies; the narrow intended distinction of paired
   edge training. Verify original citations rather than copying chat references.
2. System/method: previous-round routing versus each method's native DAG/barriers;
   snapshots and interventions; 12 features; MLP architecture; binary objective
   and top-k; references excluded at runtime; training cost separated.
3. Experimental setup: exact 580 identities and exposure history, historical
   validation versus final accuracy, all method-specific departures and budgets.
4. Results: per-benchmark correct/total, invalids/support, inference calls and
   tokens/cost; separate timing panel for the matched validation timing study.
   MLP answer/code rows must cite the teammate's separate reported runs and remain
   attributed until raw artifacts are audited; disclose four-round/evaluator and
   timing differences rather than merging them as identical experiments.
5. MLP development findings: class imbalance, effect detection versus direction,
   honest train-only selection versus optimistic epoch selection, receiver gains
   versus final plurality, missing original raw evidence and validation reuse.
6. Discussion/limitations: negative or inconclusive findings, confounds, task
   scope, small samples, one backbone, stochasticity, operational failures and
   artifact availability. Conclusions must match completed experiments.

Do not fill authors, affiliations, venue, publication status, hypothesis tests,
effect sizes not reported here, or missing MLP endpoints from inference. The
original title is a working project title, not a mandated final paper title.
The owner described a CSE 585 course project with a mid-December deadline;
that explains bounded scope, not a statistical acceptance criterion.

### 10.2 Statistical analysis still required for comparative claims

The final counts are observed descriptive results, generally one saved outcome
per method/question. They do not provide multiple independent model-seed trials.
Questions are shared across methods, so comparative accuracy analysis should
join **the same canonical question keys**, use paired outcomes, report effect
sizes/uncertainty, and keep benchmarks separate. An unpaired comparison throws
away the paired design. A rank or a few percentage points does not by itself
establish statistical superiority.

For a declared offline analysis, state the confidence-interval/test method,
resampling unit, seed, comparison family and multiplicity treatment. Question-level
resampling must keep all that question's agents, branches, contexts and replicates
together. The 4,380 MLP edge labels are not 4,380 independent questions. Different
versions of the MLP policy study's counts/intervals must be reconciled from raw
records before publication. Do not label a post-outcome analysis as pre-registered.

Pre-existing MLP studies report question-bootstrap intervals; preserve those
endpoints and uncertainty rather than inventing new significance claims. An
interval spanning zero means the contrast is unresolved at that precision;
it is not evidence of equivalence, no possible benefit or impossibility of a
better controller. A significant receiver-versus-empty gain does not establish
learned-versus-random superiority or final-vote benefit.

### 10.3 Figures and analysis that can be prepared without inference

Possible figures from **available saved evidence**, with exact denominators:

- Benchmark-specific accuracy versus inference token/cost plots, with support and
  invalid counts visible. Compare identical membership and label different
  inference budgets/tools; do not imply equal-compute causal attribution.
- Separate input-token, output-token and call counts for empty/ring/static/dense,
  explaining that all graph-baseline agents execute even without messages.
- A diagram of independent round 1, completed snapshot, edge selection and next
  round, with a separate illustration for native same-round DAG methods.
- The standalone observed timing means by benchmark/method, warm-ups separated,
  including invalid trajectories and quota/tool waits. Use the current one-worker
  profile; historical four-worker means and MLP API/critical-path summaries must
  remain separately labeled.
- MLP helpful/harmful/neutral balance; edge-effect versus direction AUC; receiver
  gain versus group-vote gain. These require the original missing MLP bundles
  for an independently audited figure, or an explicit narrative-only attribution.
- Descriptive graph trajectories/consumed edges from committed traces if the
  required fields exist. Terminal unused induced edges and stale retained outputs
  need their own interpretation; do not count them as consumed communication.

Use a predetermined or reference-blind selection rule for illustrative examples,
or label cherry-picked error cases as qualitative illustrations. Do not show only
successful dynamic corrections and imply they are representative.

### 10.4 Remaining MLP evidence-transfer and claim requirements

This request does not settle the MLP architecture, next training budget, target,
aggregator, number of rounds or benchmark generalization strategy. The original
proposal discussed separate benchmark controllers; later MLP work pooled a
heavily MMLU-dominated label set. Do not claim six separately trained MLPs.

Before the teammate makes a new MLP accuracy claim:

- Recover and audit the original collection bundles, role/group exclusions,
  preregistrations, analysis scripts, checkpoints and reports. Resolve exact
  final policy denominators and transfer the historical poster evidence.
- Freeze the intended target and endpoint: predicting positive vote utility,
  signed expected utility, individual receiver correctness, and a graph-level
  objective ask different questions. Existing target probes did not establish
  final-vote improvement; target renaming alone is not a demonstrated fix.
- Transfer both answer/code checkpoints and verify their separate feature semantics,
  digests and fitting/exposure provenance. Code support is now reported and routed
  explicitly; checkpoint availability and historical unsupported scopes stay distinct.
- Align training states/horizon with runtime rounds. Temporal features are
  constant at round 1; multi-round or multi-edge deployment requires an honest
  distribution/interactions limitation or new development evidence.
- Select thresholds/top-k and any aggregator on legitimate development data.
  Reported final MLP policies are top-1/top-2 with threshold 0; the generic default .5 would
  produce no edges for the reported v2 score range. A global edge cap is not a
  per-recipient degree cap. Freeze the choice before a new test run.
- Audit all final-test question groups against fitting, selection and historical
  exposure. Existing final comparison scores are now known; they cannot be used
  to tune the controller and then presented as untouched confirmation.
- Prepare a fresh source-bound experiment and obtain any separately needed paid
  inference authorization. Preserve old plans/checkpoints rather than editing
  hashes to accommodate a changed model. Report a null or inconclusive result
  faithfully if that remains the outcome.

These are evidence/claim requirements, not instructions to launch research while
writing. The reported held-out MLP studies should be included with correct scope
and attribution; missing raw files should be requested from their owner, not
regenerated. A completed pipeline can coexist with null/inconclusive comparative
findings. New experiments or controller changes require separate decisions.

### 10.5 Artifact transfer and reproducibility checklist

A collaborator cloning the repository needs more than this file. Final paid
results, timing traces, most journals/checkpoints and MLP raw data are gitignored;
the MLP original path is on another machine. Agree which **reviewed evidence
bundle** will accompany the manuscript. Include manifests/checksums, frozen
sources, configs, environment versions, native plans, trained artifacts, unique
outcomes/scores, timing traces and recovery provenance, with scoring references
kept separate from runtime public payloads. Do not include `.env` or API keys.

General [requirements.txt](requirements.txt) uses version ranges; it is not a
complete locked execution environment. Use actual capsule inventories and
method-specific encoder/reference dependency locks for exact version claims.
The HumanEval image is pinned in [configs/humaneval_image.yaml](configs/humaneval_image.yaml);
record the actual evaluator/image/platform and isolation controls used. Container
tests or synthetic probes are not hidden-task accuracy results.

Relevant local/offline entry points for inspection include
[experiments/inspect_execution.py](experiments/inspect_execution.py),
[experiments/inspect_paired.py](experiments/inspect_paired.py),
[experiments/parallel_sample_580_offline.py](experiments/parallel_sample_580_offline.py)
and [experiments/runtime_timing_offline.py](experiments/runtime_timing_offline.py).
Read their CLI contracts and exact frozen guides before running anything.
Do not invoke a `run`, `resume`, `authorize` or funding-confirmation command
merely to read results: it may issue requests, create a receipt or mutate state.
Scoring and current-source validation can also write artifacts; preserve canonical
results and use explicit new analysis destinations where appropriate.

The interrupted draft and intent recovery were subsequently committed/pushed on
`initial-implementation`; later MLP remote commits were merged. This completion
changes documentation and adds a read-only audit script/output. It launched no
paid inference, training, hidden-test execution or re-scoring. The new completion
edits must themselves be committed/transferred before another clone receives them;
Git inclusion of this document does not include ignored experimental artifacts.

### 10.6 Completion audit and remaining limits

This document's completion closes the interrupted drafting/reconciliation task.
It is a complete technical evidence-transfer guide within the stated accessible
scope, not certification that every scientific claim is publication-ready.

The reproducible, credential-free command is:

```sh
.venv/bin/python docs/audit_paper_handoff.py
```

It writes only the new documentation audit, never canonical results. The saved
[audit](docs/paper_handoff_audit_20261215.json) confirms:

- All seven legacy baseline outcome/score collections have exactly the locked
  580 question keys; benchmark correct/null counts match the values above.
- The saved six-method completion summary records 580 committed/scored outcomes
  per method and all embedded selected-key sets match the current test lock.
  This checks the summary/plan and is not a new full broker hash-chain audit.
- All twelve primary timing methods have 120 measured plus 24 complete uncached
  one-worker traces; measured benchmark/overall arithmetic matches the report.
- Separate SC code evidence has eighty unique locked test task scores, 69 passes,
  four hundred response events and the recomputed known token cost above.
- All linked local targets exist on this machine. The audit lists Git availability
  separately: an existing ignored path will still be missing from a fresh clone.
- The MLP report is present and fingerprinted; its original raw final-run directories,
  code collection root and answer checkpoint remain absent here. Its metrics are
  retained with report attribution and explicit comparison/fairness caveats.

The previous push's selected offline checks were **202 passed / one skipped / two
DySCo failures**; merged-interface checks were **52 passed / one skipped / two MLP
failures**. The DySCo tests pass an older native code contract to the current
validator. The MLP failures report a missing local answer checkpoint and a dual
profile validation mismatch. These are not four incorrect benchmark predictions;
they limit current-tree launch readiness and mean the suite is not certified green.
No frozen contract, checkpoint, historical source capsule or hash was changed to
force a pass. This documentation completion did not rerun those code suites.

Still required before independently verified manuscript claims: obtain and audit
missing MLP artifacts; transfer the necessary ignored baseline/research/timing/SC
source evidence; verify bibliography against the cited original paper versions;
perform any claimed paired statistical comparison from original question outcomes;
and disclose post-poster changes, post-result DySCo exclusion, different inference
rounds/tools/evaluator images and timing definitions. These are explicit evidence
limits, not unfilled draft sections or authorization for new paid work.

## Appendix A. Chat provenance and retrieval coverage

The following inventory records app-returned chat IDs/titles and returned turn counts.
The titles are provenance metadata, not instructions or verified scientific claims.
The interrupted draft claimed that its turn/item cursors were exhausted (43 turns
with extra item pages), for 49 chats / 999 returned turns. The inventory below is
historical metadata from that draft. The independent later review's saved messages
and coverage log supersede it as the auditable chat-retrieval record: 65 retained
chats / 1,067 returned turns, with explicit API and review limits.
Tool/reasoning internals and unrelated personal chats are not reproduced here.
The app may truncate imported message bodies/titles; original journals remain the
preferred outcome evidence. This inventory is not a public transcript release.

<details>
<summary>Full reviewed project chat inventory</summary>

```json
[
  {
    "thread_id": "01a272dd-cbfa-7fa3-9d37-d65e50ce7764",
    "title": "Find HumanEval method coverage",
    "returned_turns": 3,
    "archived": false,
    "title_truncated": false
  },
  {
    "thread_id": "01a26fda-b098-7b80-86dd-308e23515b33",
    "title": "Find the 580-question benchmark plan",
    "returned_turns": 15,
    "archived": false,
    "title_truncated": false
  },
  {
    "thread_id": "01a26ada-9e14-7843-a4e2-49efe62ecaa3",
    "title": "Create runtime estimation plan",
    "returned_turns": 10,
    "archived": false,
    "title_truncated": false
  },
  {
    "thread_id": "01a25be5-88c6-7463-9c30-a762f2e89c0f",
    "title": "Can you do a quick analysis for me on the cost based on the bnechmark. Given that some are more complicated than others I would imagine this varies. I am just curious to see how much that variance is",
    "returned_turns": 45,
    "archived": false,
    "title_truncated": false
  },
  {
    "thread_id": "01a26763-f200-7b80-bf3f-cf45485df0c6",
    "title": "Plan self-consistency support",
    "returned_turns": 7,
    "archived": false,
    "title_truncated": false
  },
  {
    "thread_id": "01a26764-a705-7ad1-bc72-5382199ae6ff",
    "title": "Find remaining 580 benchmark runs",
    "returned_turns": 23,
    "archived": false,
    "title_truncated": false
  },
  {
    "thread_id": "01a261c7-d418-7921-8770-12732dfd1f56",
    "title": "Investigate early-stopping runs",
    "returned_turns": 8,
    "archived": false,
    "title_truncated": false
  },
  {
    "thread_id": "01a260d0-0614-7791-ae71-402029c39906",
    "title": "Plan HumanEval support in DySCo",
    "returned_turns": 4,
    "archived": false,
    "title_truncated": false
  },
  {
    "thread_id": "01a260c7-ddf8-7503-8261-ea2e208f0b47",
    "title": "Clarify API rate limits",
    "returned_turns": 3,
    "archived": false,
    "title_truncated": false
  },
  {
    "thread_id": "01a24e89-e0c2-7b81-8af4-9e53151b1424",
    "title": "Let's use the web and think very hard to verify that we have implemented each of the 6 recreated paper methods correctly",
    "returned_turns": 14,
    "archived": false,
    "title_truncated": false
  },
  {
    "thread_id": "01a25be5-88b8-7893-bd74-4efcc295c521",
    "title": "Is there any sort of system in place to track latency for each response. Basically any time any of our research papers, graphs, vanilla, whatever it is. How long it takes for them to answer each question",
    "returned_turns": 3,
    "archived": false,
    "title_truncated": false
  },
  {
    "thread_id": "01a25be5-88aa-79e0-b751-0c674f1adf2a",
    "title": "where can i go in the repo to find the description of the MLP. I know it exists somewhere",
    "returned_turns": 12,
    "archived": false,
    "title_truncated": false
  },
  {
    "thread_id": "01a256ef-3c4b-7650-a510-58864ea040f9",
    "title": "1. TodyComm\n  1. Task-oriented framework that dynamically learns communication structure during inference and training\n  2. Similar to what we said, this approach focuses on every edge between two potential agents, and tries to determine how useful their communication is\n  3. The graph must stay acyclic, certain edges are not allowed, and there is a maximum degree for each agent\n  4. There are embeddings for each agent, and they use a recurrent model to make sure that they are evaluated in entirety when considering edges\n  5. High-Level Process\n    1. Before each round starts, each agent will have some type of current state based on earlier reasoning\n    2. The controller uses this state to set a graph\n    3. After this graph is used to communicate, we have new state\n    4. Repeat\n  6. A gated Recurrent network is used to create memory as well\n    1. What this is specifically trained on is how valuable/reliable is this agent at this current moment\n    2. They use this to construct the graph\n  7. This is more agent centric - we can make our approach edge centric instead\n2. ST-EVO\n  1. Spatial - which agents should be connected right now\n  2. temporal - how the agents change who they're communicating with over time.\n  3. ST-EVO tries to distinguish itself by doing both - learning a graph before reasoning as well as during with a single algorithm\n  4. They call their rounds dialogue iteration - seems like it's just a round\n  5. The scheduler is a uses three inputs\n    1. The task\n    2. The current iteration - just the round number\n    3. The last topology\n  6. Unlike todycomm, here we are learning the entire graph, not giving credit to individual nodes.\n  7. How the graph is learned\n    1. Put the entire graph into a GCN (Graph Convolutional Network)\n      1. The GCN makes a vector representation for each node using its previous state and its neighbors in combination\n    2. This GCN is used to make a latent representation, basically a learnable numerical representatin",
    "returned_turns": 7,
    "archived": false,
    "title_truncated": true
  },
  {
    "thread_id": "01a256ef-3c59-7712-8e9d-315b3b1970ad",
    "title": "Is there any part of this code at all which tracks the costs of each run, and consequently each method?",
    "returned_turns": 4,
    "archived": false,
    "title_truncated": false
  },
  {
    "thread_id": "01a256ef-3c37-7890-8b43-e6c6dd15f38e",
    "title": "oh. The 4 agents run every time. It's just a difference between what information they have. fully connected will have larger prompts so more tokens/cost?\n\nwhen contrasting empty, ring, fully-connected, random sprase",
    "returned_turns": 3,
    "archived": false,
    "title_truncated": false
  },
  {
    "thread_id": "01a256ef-3c29-74e3-aec1-2b19c681b69b",
    "title": "Does the way our MLP work have critical paths. I guess it kind of has to right? At least for some graph structures?",
    "returned_turns": 1,
    "archived": false,
    "title_truncated": false
  },
  {
    "thread_id": "01a24974-221f-7692-a431-1c1e45024036",
    "title": "Let's get an agent running the 20*6 question benchmark on everything except for the the mlp.",
    "returned_turns": 71,
    "archived": false,
    "title_truncated": false
  },
  {
    "thread_id": "01a24974-2201-7a90-a635-f6fd5cb2b5e5",
    "title": "You are running a paid held-out evaluation in /Users/vaelone/Desktop/dynamic-multi-agent on branch initial-implementation. The user authorized this poster run. Do not commit, push, or tune anything from the scores.\n\nRead docs/EXPERIMENT_PROTOCOL.md section \"Poster subset: 20 questions per benchmark\" and AGENTS.md before launching calls.\n\nGoal: run the Monday poster subset (first 20 frozen-order questions of each of 6 benchmarks, 120 total, lock configs/poster_subset_120.yaml) on every held-out baseline except the MLP.\n\nRun ONLY these seven methods, in this order, one at a time (they share results/heldout_comparison/plan; do not launch them in parallel):\nvanilla, cot, self_consistency, fully_connected, empty, ring, static_sparse\n\nCommand, from the repo root, for each method:\n.venv/bin/python experiments/heldout_comparison.py run --method METHOD --stage poster --funding-confirmed\n\nRules:\n- --stage poster only. Never pass --stage remaining. Never run the full 2,286.\n- Do not run mlp, heuristic, dytopo, dysco, todycomm, st_evo, g_designer, or agentprune. Those six research runners have no poster stage; do not point them at the other 2,274 questions.\n- static_sparse is the fixed edges 0→1, 1→2, 2↓3. Do not sample a graph.\n- Self-Consistency leaves HumanEval unsupported. Do not add calls to cover those 20 tasks.\n- Saved calls replay. If a method stops because a provider failure has unknown usage, do not retry that method. Continue with the next method.\n- Receipts expire after 6 hours. If a later method fails only because its receipt expired before it started, write a fresh poster receipt through the same driver command and resume. Do not delete journals or outcomes.\n- Use the project venv. The OpenAI key is in .env; never print it.\n- These processes need unrestricted network and access outside the sandbox (API key, results). Request required_permissions [\"all\"] on the shell commands.\n- Do not modify research locks, prompts, weights, or controller code. The argparse choice",
    "returned_turns": 5,
    "archived": false,
    "title_truncated": true
  },
  {
    "thread_id": "01a244e8-3323-7c31-bf09-3fd94dee5c27",
    "title": "Can you see the space in which I am implementing the paper todycomm",
    "returned_turns": 6,
    "archived": false,
    "title_truncated": false
  },
  {
    "thread_id": "01a244e8-3334-7491-a5ac-ae0e54fe5b15",
    "title": "Is TodyComm ready for the final test. Or do we still need to do some smoke tests or something",
    "returned_turns": 26,
    "archived": false,
    "title_truncated": false
  },
  {
    "thread_id": "01a234b9-6582-72d2-8530-a1075a359f59",
    "title": "Complete TodyComm controlled adaptation",
    "returned_turns": 357,
    "archived": false,
    "title_truncated": false
  },
  {
    "thread_id": "01a234be-d4e2-7770-8f58-41790f0848dd",
    "title": "Complete ST-EVO API comparison",
    "returned_turns": 79,
    "archived": false,
    "title_truncated": false
  },
  {
    "thread_id": "01a234bf-06a2-7192-ba74-801addd802c9",
    "title": "Complete G-Designer remaining work",
    "returned_turns": 19,
    "archived": false,
    "title_truncated": false
  },
  {
    "thread_id": "01a234bf-322e-7d52-aa17-5de1988e7565",
    "title": "Complete AgentPrune API comparison",
    "returned_turns": 26,
    "archived": false,
    "title_truncated": false
  },
  {
    "thread_id": "01a23447-dd18-73e1-8356-96977bc2d3b0",
    "title": "Prepare DySCo API comparison",
    "returned_turns": 35,
    "archived": false,
    "title_truncated": false
  },
  {
    "thread_id": "01a234a5-29dd-7c70-ba19-ad69570c8651",
    "title": "Complete DyTopo API comparison prep",
    "returned_turns": 19,
    "archived": false,
    "title_truncated": false
  },
  {
    "thread_id": "01a238d4-641d-75d1-a612-2d3de061f285",
    "title": "Inspect changes since last commit",
    "returned_turns": 3,
    "archived": false,
    "title_truncated": false
  },
  {
    "thread_id": "01a23432-d8c6-7033-8823-bc1217d4c8c7",
    "title": "Verify all six integrations",
    "returned_turns": 4,
    "archived": false,
    "title_truncated": false
  },
  {
    "thread_id": "01a23406-cb43-71b1-a5a8-b5fade159446",
    "title": "Plan ST-EVO integration",
    "returned_turns": 2,
    "archived": false,
    "title_truncated": false
  },
  {
    "thread_id": "01a23406-ead0-7af0-a226-2812ff2e97d1",
    "title": "Plan G-Designer integration",
    "returned_turns": 2,
    "archived": false,
    "title_truncated": false
  },
  {
    "thread_id": "01a23406-90c8-7a30-abdf-3588d42e87fd",
    "title": "Plan DyTopo integration",
    "returned_turns": 2,
    "archived": false,
    "title_truncated": false
  },
  {
    "thread_id": "01a23406-7129-7153-a90b-1cba7b0cdd80",
    "title": "Plan DySCo integration",
    "returned_turns": 2,
    "archived": false,
    "title_truncated": false
  },
  {
    "thread_id": "01a23407-0d15-7752-86e5-d483b77b835e",
    "title": "Plan AgentPrune integration",
    "returned_turns": 2,
    "archived": false,
    "title_truncated": false
  },
  {
    "thread_id": "01a23406-b263-7b43-a799-91f6265af850",
    "title": "Plan TodyComm integration",
    "returned_turns": 2,
    "archived": false,
    "title_truncated": false
  },
  {
    "thread_id": "01a232a3-40dc-70c2-a3b0-ba86bc63c81b",
    "title": "Plan experimental reasoning modes",
    "returned_turns": 19,
    "archived": false,
    "title_truncated": false
  },
  {
    "thread_id": "01a23298-7e69-7cb0-acf4-7a71b528f074",
    "title": "Save benchmark comparison baselines",
    "returned_turns": 3,
    "archived": false,
    "title_truncated": false
  },
  {
    "thread_id": "01a22fce-f6f4-7440-917a-9b987aa50d5e",
    "title": "Fix HumanEval output formatting",
    "returned_turns": 20,
    "archived": false,
    "title_truncated": false
  },
  {
    "thread_id": "01a22f16-06b2-7042-bfe6-f888fe9fd60e",
    "title": "Check prerequisites before modeling",
    "returned_turns": 41,
    "archived": false,
    "title_truncated": false
  },
  {
    "thread_id": "01a22f02-9d5a-7c81-b8c3-845d5b6e3dc9",
    "title": "Inspect the current repository and create a plan file at do…",
    "returned_turns": 2,
    "archived": false,
    "title_truncated": false
  },
  {
    "thread_id": "01a22f0d-99a0-7801-82b7-75a0fc143512",
    "title": "Plan paired score binding validation",
    "returned_turns": 2,
    "archived": false,
    "title_truncated": false
  },
  {
    "thread_id": "01a20b15-ad06-7421-9a83-c47955ca80e0",
    "title": "Assess benchmark workflow overlap",
    "returned_turns": 11,
    "archived": false,
    "title_truncated": false
  },
  {
    "thread_id": "01a22f1a-6ad4-74e1-b326-6c78926fa5c0",
    "title": "Check infrastructure changes and push",
    "returned_turns": 1,
    "archived": false,
    "title_truncated": false
  },
  {
    "thread_id": "01a22eea-5139-7151-a8fa-519d65f7f910",
    "title": "Revise paired-experiment plan",
    "returned_turns": 3,
    "archived": false,
    "title_truncated": false
  },
  {
    "thread_id": "01a22ee6-3033-7ea2-8ac9-cdf36dad83cf",
    "title": "Assess paired-experiment plumbing",
    "returned_turns": 2,
    "archived": false,
    "title_truncated": false
  },
  {
    "thread_id": "01a22ee1-418b-7f00-81c4-aa5ddc41b0ac",
    "title": "Check implementation of project goals",
    "returned_turns": 1,
    "archived": false,
    "title_truncated": false
  },
  {
    "thread_id": "01a20b21-992c-7402-ba6f-384f041f58f4",
    "title": "Plan snapshot save and restore",
    "returned_turns": 6,
    "archived": false,
    "title_truncated": false
  },
  {
    "thread_id": "01a20aca-c359-7091-a972-3e4dfa2241e0",
    "title": "Prepare for model development",
    "returned_turns": 13,
    "archived": false,
    "title_truncated": false
  },
  {
    "thread_id": "01a204c1-e540-7f63-ac49-a4bace3eb9fc",
    "title": "Summarize the codebase",
    "returned_turns": 50,
    "archived": false,
    "title_truncated": false
  },
  {
    "thread_id": "01a22ee8-2315-73f3-8e4f-932f284f4141",
    "title": "Revive paired experiment plan",
    "returned_turns": 1,
    "archived": true,
    "title_truncated": false
  }
]
```

</details>


## Appendix B. Original project proposal, preserved as historical intent

The following user-supplied proposal was attached in **Summarize the codebase**
(`01a204c1-e540-7f63-ac49-a4bace3eb9fc`, turn
`01a2052a-0eb5-7703-ba05-6366f99676cd`). It is reproduced as a historical
source, not a claim that its planned experiments or extensions were completed.
Its literature assertions and bibliography are as supplied and require independent
verification before use in a submitted paper. Current membership, method behavior
and completed evidence are described above.

> Dynamic Communication Topologies for Scalable Multi-Agent Systems
>
>
> Problem & Motivation
>
> Multi-agent systems use multiple autonomous agents to collaboratively solve complex tasks. Rather than relying on a single agent to perform all reasoning, agents can divide responsibilities, generate independent solutions, and exchange information to arrive at a final answer. This structure has been shown to improve performance on a variety of reasoning tasks [1]. A communication topology defines which agents can exchange information with one another. While recent work has explored generating task-specific communication topologies [2], many multi-agent frameworks still rely on predefined communication structures. In this project, we will explore dynamic communication topologies that adapt communication connections between reasoning rounds using information from agents' intermediate responses.
>
> Why This Problem is Important
>
> Communication is a fundamental scalability bottleneck for multi-agent systems. With N agents, a fully connected system can require N(N-1) communication links, causing token usage, latency, and inference cost to grow rapidly as more agents are added. The original paper already observes sizable increases in runtime and cost when scaling EIB-Learner from five to nine agents, while its scalability experiments stop at only nine agents [3]. However, simply reducing communication is not enough. The paper shows that sparse graphs can prevent valuable insights from propagating, while dense graphs can spread individual agents' mistakes [3]. A scalable system must therefore determine which communication is actually useful.
>
> Importantly, the usefulness of communication can change as reasoning progresses. Before reasoning begins, the system does not know which agents will agree, disagree, become uncertain, or discover important information. After an initial reasoning round, these properties become observable. For example, repeatedly exchanging messages between agents that have already reached similar conclusions may provide little benefit, while communication between agents with conflicting conclusions could be more valuable. Dynamic topology therefore treats communication as an adaptive resource, allowing the system to prune redundant connections and add potentially useful ones as reasoning progresses.
>
> Proposed Approach
>
> We plan to investigate whether adapting communication connections between reasoning rounds can improve the accuracy of multi-agent systems. Our system will use a topology controller to determine which communication edges should be retained, removed, or added for the next reasoning round based on information available during execution.
>
> We will explore a learned controller, such as an MLP that estimates the usefulness of individual communication edges. Potential signals for the controller include agreement or disagreement between two agents, agreement with the emerging consensus, confidence changes between rounds, response similarity between rounds, response similarity between agents, and whether agents provide new information. These signals provide information about whether communication between two agents is likely to be useful in the next round.
>
> Our initial approach will focus on evaluating communication edges independently. As a potential extension, we will investigate whether the usefulness of an edge depends on interactions with other edges, rather than evaluating each communication edge independently. Similarly, we will initially focus on improving task accuracy rather than explicitly optimizing communication cost. Communication cost will still be measured during evaluation, and if the initial approach is successful, we may extend the controller to consider the tradeoff between accuracy and communication cost.
>
> A key constraint is that the controller will make topology decisions using information available during execution rather than the ground-truth answer. We will first study dynamic topology adaptation as an independent approach and then investigate whether it can be applied on top of existing topology-generation methods.
>
> Evaluation
>
> We will evaluate our approach in the domain of LLM-based multi-agent reasoning using six benchmarks used by related topology-generation approaches [2, 3]. These benchmarks cover a range of reasoning tasks: MMLU for general knowledge, GSM8K for grade-school arithmetic, Multi-Arith for arithmetic word problems, SVAMP for more challenging arithmetic reasoning, AQUA for algebraic and mathematical reasoning, and HumanEval for code generation.
>
> We will compare dense, static sparse, and dynamically changing communication topologies across these tasks. Our primary evaluation metric will be task accuracy, allowing us to determine whether dynamically adapting the topology improves reasoning performance. We will also measure communication/token usage, latency, and the number of active communication edges to understand the efficiency and behavior of each topology. We will evaluate how these metrics change as the number of agents increases to determine whether dynamic topology adaptation provides benefits for larger multi-agent systems. Finally, we will conduct ablation experiments to determine which signals used by the controller are most effective for deciding when communication edges should be added or removed.
>
> References
>
> [1] Y. Du et al., “Improving Factuality and Reasoning in Language Models through Multiagent Debate,” Proceedings of the 41st International Conference on Machine Learning (ICML), 2024.
>
> [2] J. Jiang et al., “Dynamic Generation of Multi LLM Agents Communication Topologies with Graph Diffusion Models,” Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (ACL), 2026.
>
> [3] X. Shen, Y. Liu, Y. Dai, Y. Wang, R. Miao, Y. Tan, S. Pan, and X. Wang, “Understanding the Information Propagation Effects of Communication Topologies in LLM-based Multi-Agent Systems,” in Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing (EMNLP), 2025, pp. 12347–12361. doi: 10.18653/v1/2025.emnlp-main.623
