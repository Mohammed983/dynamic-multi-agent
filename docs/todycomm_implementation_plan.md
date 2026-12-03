# TodyComm integration implementation plan

Research date: December 1, 2026. Planning only; no implementation, training, model inference, dependency installation, or evaluator execution was performed. Repository inspected at `c20d7aec9bbdc776aeafa9af98574308b66bc129`. Only this plan is a repository deliverable. Downloaded research is isolated under `/tmp/todycomm-research/`; that directory is temporary and must be archived under a method-specific research location before implementation if retention is needed.

## 1. Decision and reproduction status

TodyComm is a learned, recurrent, behavior-conditioned communication policy with node screening, constrained DAG construction, and a separately learned final decision graph. It is not interchangeable with this repository's stateless edge MLP. A faithful integration needs a DAG execution mode, recurrent policy state, sentence embeddings, participation semantics, and weighted final voting.

**Official implementation: not located or verified. Reviewed upstream commit: unavailable. Released configurations/checkpoints: not located.** This is an unresolved reproduction blocker, not evidence that no release exists anywhere. No official source filenames or code behavior can responsibly be cited yet. The implementable design below is a **paper-based reimplementation proposal**, with unresolved choices explicitly gated. It must never be reported as an official-code reproduction until ownership, a full commit SHA, configuration, checkpoint provenance, and parity tests are established.

The frozen GPT-4o-mini configuration can support a controlled model-substitution experiment, but cannot reproduce the paper's reported setting. The existing one-agent/one-round POC itself does not preserve TodyComm. Using the existing synchronous runner, ordinary plurality, lexical edge features, or an untrained/random policy would also change the method.

Repository instructions: no `AGENTS.md` was found in the workspace/ancestor locations inspected. Read the always-applied saved rule [topology-preferences.mdc](../.cursor/rules/topology-preferences.mdc): do not add reproducible random sparse graph generation; `static_sparse` means fixed configured edges. The older [comparison inventory](benchmark_comparison_baselines.md) mentions Random Sparse Graph, but this plan follows the explicit current request and saved preference. No standalone random-sparse baseline generator is proposed. TodyComm's training-time Bernoulli participation is an internal method operation, not a new baseline.

## 2. Primary sources, ownership verification, and pins

### Paper and appendices

- [P2: arXiv v2, May 11, 2026](https://arxiv.org/html/2602.03688v2), especially §§3–4.3, §5, Appendices B–D, F–K, M, O–P. This is the principal specification. [Version history](https://arxiv.org/abs/2602.03688) establishes the revision dates.
- [P1: arXiv v1, February 3, 2026](https://arxiv.org/html/2602.03688v1), especially §§4.2.1–4.3 and Appendices A–D. Used to identify changes and recover details removed or shortened in v2, not silently merged into v2.
- [Pinned v2 PDF](https://arxiv.org/pdf/2602.03688v2): downloaded SHA-256 `81a6f181536c11d2b58d98638cb3b27e4012ce87b7619eab0a4cd4f44324abdb`.
- Downloaded v2 HTML SHA-256 `c1447d0fc0aff1ab575642eea5065087064c3994ee8fae7e02d6a5db2369bbd5`; v1 HTML `2e5c1b87c5d117b83939e6672cfc79c6557abfc85d64ca0b4d5a9a574a5535f1`. HTML hashes identify the reviewed render, which may change independently of the versioned PDF. Extracted text is in the method-specific temporary directory.

### Search and ownership evidence

- Both paper versions' outgoing links were inspected. Their GitHub links point to arXiv/LaTeXML infrastructure; no TodyComm project link was present.
- [GitHub repository search for TodyComm](https://api.github.com/search/repositories?q=TodyComm) returned `total_count: 0`, `incomplete_results: false`; saved as `github-search.json`, SHA-256 `08c082fdf7ca87ba911a2aabb0f0cf2d3e482a6feeaac9713e4578c20b2600b2`.
- Cross-checked [Xinhua Zhang's UIC page](https://www.cs.uic.edu/~zhangx/), [Henry Peng Zou's page](https://henrypengzou.github.io/), and [the coauthor account's public repository listing](https://api.github.com/users/HenryPengZou/repos?per_page=100). None supplied a TodyComm repository in the inspected responses. Author pages can be incomplete or stale; this is bounded search evidence.
- A GitHub name search returned `123fool`. Its [self-described profile](https://api.github.com/users/123fool) describes a different affiliation/research area, and its public repository list did not establish a connection to this paper. A matching name is insufficient ownership evidence. Do not attribute this account to the paper author.

Consequently, official repository ownership could not be verified and no upstream commit can be pinned. This plan deliberately records that failure instead of assigning a third-party implementation an official label. Repository-to-paper contradictions and actual released defaults remain **unassessable**, distinct from the paper's own ambiguities listed below.

Before implementation, obtain an author-linked repository URL without sending unsolicited messages. Verify an author-controlled paper/project/profile link to it and the repository's reciprocal paper citation. Record owner, repository, license, full 40-character SHA, tree/submodule/LFS identities, release/config paths and hashes, and checkpoint files/hashes. Review code at that SHA using immutable `blob/<SHA>/<path>#Lx-Ly` links. A moving `main` link is not a pin. Download into a TodyComm-only directory and never execute an unreviewed entry point that could initiate paid training/inference. If ownership remains unresolved, retain the reimplementation label and do not pass the official reproduction gate.

## 3. Paper-to-code evidence map

Each entry gives the paper evidence, actual local compatibility, and the missing upstream evidence. Local paths describe inspected code, not proposed changes already made.

1. **Round 1 is independent; later communication is a DAG executed in topological order.** P2 §3 and Appendix B Algorithm 1 specify current-round parent outputs in messages. Local [runner.py](../src/runner.py), `_run_question`, instead computes every inbox from the completed previous round; [communication.py](../src/communication.py), `route_messages`, enforces a same-completed-round snapshot. New execution semantics are required. Official executor/prompt paths: unavailable pending release verification.
2. **Recurrent node features and potentials.** P2 §4.2, Appendix C Algorithm 2, Appendix G: own and previous-neighbor outputs feed a GRN, then an MLP produces scalar potentials. Local [features.py](../src/features.py), `FeatureExtractor.extract`, has twelve pairwise lexical/agreement features; [controllers/base.py](../src/controllers/base.py), `Controller.select`, has no explicit recurrent state. Neither implements the paper. Official feature/model paths: unavailable.
3. **Participation screening.** P2 Appendix C Algorithm 3: Bernoulli node participation plus exploration flips in training; deterministic mean-minus-offset threshold at inference. Local edge-threshold/top-k selection is different. Official sampling/inference-config paths: unavailable.
4. **Graph construction.** P2 §4.2, Appendix C Algorithm 4, Appendix P: sort directed candidate edges by endpoint-potential product, then enforce screening, mask, degree budgets, and acyclicity. Local [topology.py](../src/topology.py), `validate_graph`, requires all agent IDs and permits cycles; `select_edges` uses a global budget. Official DAG/mask/tie-handling paths: unavailable.
5. **Decision graph and weighted answer.** P2 §4.3 adds a final recurrent update and screening before normalized weights. P1 §4.2.2 explicitly specifies softmax and weighted voting over selected agents. Local `runner._run_question` uses unweighted `vote_for_format`, or unconditional HumanEval synthesis. Official aggregation/parsing paths: unavailable.
6. **Learning.** P2 §§4.1–4.3 and Appendices D/M specify task-utility policy gradient and GRN/MLP training; P1 §4.3 supplies a discounted REINFORCE expression. Local [training.py](../src/training.py), `train_controller`, fits supervised paired-intervention edge labels, a different objective. Official optimizer, reward, exploration, checkpoint-selection paths: unavailable.
7. **Experiment setting and prompts.** P2 §5, Appendices I/K/M: six agents, four rounds, GPT-4.1-nano default temperature, attacks, local sentence encoder. Local [agents.py](../src/agents.py), `Agent.build_prompt`, includes self-history and previous-round messages; [openai_client.py](../src/openai_client.py) pins GPT-4o-mini. Official normal/attack templates, API settings and benchmark configs: unavailable.
8. **Scoring/accounting.** P2 §5 and Appendices D/L report task accuracy and tokens, but do not establish our retry/billing semantics. Local [evaluation.py](../src/evaluation.py), [single_agent_poc.py](../src/single_agent_poc.py), [code_evaluator.py](../src/code_evaluator.py), and [execution.py](../src/execution.py) supply benchmark-specific scoring and durable evidence. Official evaluation/usage paths: unavailable.

Replace each unavailable upstream location with verified pinned file/function/line references before claiming paper-to-official-code coverage. A paper algorithm is not evidence of what unreleased code does.

## 4. Communication decisions and permitted information

### Episode chronology

**Paper specification:** start with query `q`, fixed agent models/roles, and independent outputs `o_i^1`. For each `t=2..T`, construct features only from completed information through `t-1`, update each recurrent state `h_i^t = GRN(h_i^(t-1), f_i^t)`, and compute `c_i^t` in `[0,1]`. Screen nodes, construct the entire communication DAG, then execute its nodes in topological order. A receiver can consume its selected predecessors' newly generated outputs in round `t`. Do not recompute the graph mid-round from these new outputs. After round `T`, compute `h_i^(T+1)` and potentials from the final completed outputs, then construct the decision graph and aggregate. The extra policy update is not an extra agent reasoning round or inherently an LLM call. Sources: P2 §3, §§4.2–4.3, Algorithms 1–4.

**Decision inputs:** the centralized policy can process each agent's prior output, prior incoming-neighbor outputs, prior graph/potentials needed for neighborhood statistics, and its own recurrent history. P2 §4.1 describes a broad MDP state including the query/history; Algorithm 2 and Appendix G give the narrower actual feature construction. Do not infer that raw query embeddings, agent IDs, roles, global consensus, future outputs, attack labels, or gold answers are feature channels merely because they are available to the orchestrator. An edge decision may depend indirectly on both endpoints through their histories/potentials. This is not a strictly decentralized selector.

An ordinary agent sees the public question, its configured role, and allowed incoming messages rendered from parent output and parent role (P2 §3). Ordinary prompt templates and whether self-history is included are not completely specified. The policy can see historical text centrally without broadcasting all of it to every agent. Keep these two visibility boundaries separate.

### Feature construction and learned components

P2 Appendix G groups features into:

- Self: parsed solution, analysis embedding, solution persistence and analysis persistence relative to the initial round.
- Neighborhood: potential-weighted solution/analysis summaries, a neighbor-present indicator, and solution/analysis dispersion.
- Difference: solution/analysis agreement and distance between the agent and its neighborhood.

P2 §3 mentions one-hot solutions for multiple choice; it does not fully specify numeric GSM8K solution representation. Exact dimensions, normalization, similarity metrics, weighting/zero-neighbor rules, malformed-answer handling, and inactive-agent updates need official code/configuration or explicit reimplementation choices. The existing lexical Jaccard features and HumanEval AST proxy are not equivalent substitutions.

P2 Appendix M.2 gives feature projector + GRU + MLP, approximately 250K–270K parameters, hidden dimension 128, learning rate `1e-4`, batch size 32, four rounds, `all-MiniLM-L6-v2`, evaluation interval 10. Record the sentence-transformer model revision, tokenizer, pooling, normalization, truncation, package versions, and device/dtype as well as recurrent policy weights. No policy checkpoint was verified. Do not load the repository's existing edge MLP under a TodyComm name. Whether the sentence encoder is frozen must be confirmed; the explicitly optimized components in §4.3 are the GRN and potential MLP.

### Participation and routing

Training in P2 Algorithm 3 samples `a_i ~ Bernoulli(c_i)`, samples exploration flip `xi_i ~ Bernoulli(epsilon)`, and replaces `a_i` by `abs(a_i-xi_i)`. Inference selects `c_i > mean(c)-tau` with `tau>0`; it is not Bernoulli sampling or a fixed 0.5 threshold. Epsilon, its schedule, and tau values are not supplied in Appendix M's hyperparameter table. Preserve them as missing configuration, not guessed official defaults.

For selected endpoints, score `(i,j)` by `c_i*c_j`; enumerate descending products, giving `(i,j)` precedence over its reverse when `c_i>=c_j`. Skip self edges, masked edges, edges violating receiver in-degree or sender out-degree limits, and cycle-producing edges. Continue over admissible candidates. This is greedy feasible construction, not a guaranteed exact solution of the graph objective. The relative order of unrelated equal-product edges still needs specification. Node-wise degree limits must not be converted into the existing global `top_k` edge budget. Sources: P2 §4.2 and Algorithm 4; Appendix P's ideal-optimization analysis does not remove greedy approximation effects.

The paper selects a participating subset but is unclear about whether screened-out agents still run independently, retain previous outputs, or are omitted from feature updates and later reconsideration. Do not equate node screening automatically with reduced API calls. Use an explicit participation/output-retention policy, obtain official evidence if available, and block faithful runtime parity until resolved. Local graph validation assumes all nodes; represent universe IDs separately from active IDs.

### Final answer and stopping

P1 §4.2.2 screens agents, softmaxes final potentials, and sums weighted votes over selected agents. P2 §4.3 retains screening and normalized weights but abbreviates the normalization details. Proposed paper-based numeric/option implementation: group valid normalized answers, sum selected-agent weights by answer, choose maximum total weight. Mark softmax, normalization scope, invalid abstentions, ties, and no-valid-answer behavior as explicit conventions awaiting official confirmation. Do not silently inherit local smallest-number/alphabetical plurality tie behavior. No extra judge model is specified for these votes.

The episode horizon is fixed `T` (normally four). No paper-supported agreement/confidence early stopping or learned stopping head was established. Decision screening ends the voting process after `T`; it does not retrospectively shorten reasoning. Operational stops for budget, context overflow, invalid state, provider failure or unknown usage are failures/incomplete episodes, not algorithmic convergence. Do not manufacture a final successful score from a partial episode.

### Learning and adversarial setting

The learned object is the communication/decision policy, not LLM fine-tuning. Supervised task utility enters training via policy gradient; gold answers and adversary identities must be absent from the inference policy payload. P1 §4.3 discounts earlier communication log-probabilities and uses final utility. Its displayed gradient expression omits the usual gradient-on-log-policy notation; treat it as intent, not directly executable optimizer code. P2 retains REINFORCE but does not resolve all optimizer details. Reward transformation, discount gamma, baseline/variance reduction, epsilon schedule, training steps, gradient clipping, and checkpoint selection remain missing.

The exploration flip requires particular care: the executed Bernoulli marginal is `epsilon + (1-2*epsilon)*c`. P1 Algorithm 2 appears to evaluate the flipped action under the original Bernoulli policy. Whether official code uses the latent pre-flip action, the marginal probability, or that stated approximation cannot be checked. This affects training reproduction and must be resolved/documented rather than silently fixed.

P2 §5 normally has six agents, four rounds, transitions at round 3 or 4, and 2/3/4 adversarial agents. Appendix K supplies a targeted wrong-answer prompt and a persuasion suffix; §5.4/Appendix E also describe untargeted attacks and outbreak generalization. Wrong-answer selection and attacker access to reference information need an isolated attack-generator contract. A benchmark-aware attacker may require gold information to exclude/choose an incorrect answer; this must never leak to honest agents, features, policy state, or runtime metadata. Clean cooperative evaluation is a separate controlled adaptation and does not reproduce the principal adversarial claims.

## 5. Missing details, version differences, and contradictions

1. **Timing conflict within P2 Algorithm 1:** its comment describes previous-round messages while the formula uses `o_j^t`; §3 explicitly describes topological execution and current-round parent outputs. Prefer the formula/§3 as the paper-based interpretation, but require an official chain example to settle runtime semantics. Previous-round-only routing must be labeled a timing adaptation.
2. **Graph construction changed:** P1 §4.2.1 ranks agents and constructs credit-prioritized edges; P2 §4.2/Algorithm 4 explicitly sorts pair products under constraints. Pin the selected version; do not combine old construction with new thresholds without a variant label.
3. **Inference screening changed:** P1 Algorithm 2 uses the mean threshold; P2 Algorithm 3 subtracts positive tau. This can materially alter active sets. Tau is absent from the released paper hyperparameter table.
4. **Aggregation/training detail abbreviated in v2:** P1 explicitly gives softmax, weighted voting and the discounted objective, whereas P2 gives normalized decision weights and a brief REINFORCE statement. Earlier details are historical evidence, not verified v2 implementation behavior.
5. **Partial feature specification:** Appendix G provides names and descriptions, not executable formulas for every statistic or numeric answer feature. Empty neighborhoods, unavailable solutions, initial state tensor values, and inactive/rejoining nodes are unresolved.
6. **Prompts/configuration:** Appendix K gives attack text but not a complete normal-agent prompt package, role assignment, exact GPT-4.1-nano snapshot, max completion/context limits, or a full machine-readable experiment config. Default temperature is stated in §5, not an exact shared setting.
7. **Training and checkpoints:** no verified weights, license, training-data membership, seed list, stopping/checkpoint rule, or optimizer config. Evaluation every ten iterations is not a stopping rule. Reported cross-domain transfer does not establish transfer of an unavailable checkpoint to our model/cohort.
8. **Dataset provenance mismatch:** P2 Appendix M.1 lists GSM8K training 8,790 and test 1,320, unlike this repository's pinned native counts 7,473/1,319 (`single_agent_poc.native_source`). MMLU inference count 153 is also not our 50-item cohort. Do not reconstruct paper splits by assumption or merge published splits to match these counts; require official manifests and audit overlap.
9. **No observable paper–implementation comparison yet:** absent official code, all claims about implementation-specific scheduling, parsing, caching, call reduction, retries, prompts or checkpoints remain unknown. When code arrives, record each discrepancy with paper section, pinned source line, chosen precedence and effect on results. Do not erase this uncertainty by calling a reimplementation faithful.

## 6. Reproduction and controlled-comparison tracks

### Track R — faithful reproduction target, currently blocked

Use verified author code/checkpoint and exact paper-version settings, task membership, agent roles, attack distributions and prompts. Preserve four-round DAG scheduling, recurrent features, inference screening and decision voting. Run paper-native GSM8K/MMLU first; the paper also evaluates ARC-Challenge, OpenBookQA and MedQA, which are outside this repository's six-benchmark scope. Do not add those datasets to the shared comparison as part of this plan. Report all deliberate departures from the official runtime. Released code would be **official implementation**; a matching adapter would be **integration of official implementation**; replacement components remain **reimplementation**.

Without official code, a paper-based implementation may be developed only under an explicit reimplementation label after missing conventions are frozen. It can pass internal tests, but cannot pass the official parity acceptance gate. Without a valid learned checkpoint, it cannot produce a meaningful TodyComm benchmark run. Training is a separately scoped future activity, never an implicit prerequisite executed by this plan.

### Track C — GPT-4o-mini controlled comparison, adaptation

Reuse `gpt-4o-mini-2024-07-18`, temperature 1.0, maximum 2,048 output tokens per generation, 60-second timeout, and five-second minimum request interval from [the shared POC config](../configs/gpt4o_mini_single_agent_poc.yaml). These are comparison controls, not paper defaults. Keep six agents/four rounds initially so agent-count reduction is not conflated with model substitution. A four-agent profile, different horizon, generic role prompt, clean setting, or uniform aggregator needs a distinct variant identifier and ablation; none is silently called faithful.

Retaining dynamic learned potentials, recurrent features, screening, constrained DAGs, and final weighted voting preserves the method's structural idea under model substitution. It does not establish learned-policy transfer or the paper's accuracy/robustness claims. A transferred checkpoint needs documented feature dimensional compatibility and provenance; a policy retrained on disjoint training data is a new GPT-4o-mini policy. A frozen random policy is only a development fixture. Do not replace task-trained potentials with an LLM router or a consensus heuristic.

The historical one-answer prompt is not suitable for every multi-agent interaction. Preserve original question bytes and output formats, but freeze new method templates, role assignments, ordering and hashes in a separate study manifest. System/user role structure must also be recorded: the existing OpenAI client sends one user message, which may differ from official role-separated prompts. Truncation/context overflow may alter behavior; fail or use a separately named, predeclared truncation policy rather than silently shortening peer messages. The POC's $1 authorization is not authorization for this study. Recheck model availability/pricing before any later live run; no fallback model is permitted.

### Benchmark support and adaptations

- **GSM8K, 50 items:** paper-evaluated domain, but numeric solution features/parsing and split mismatch block operational faithfulness. Retain numeric exact match in `evaluation.py`; introduce no answer choices. A numeric equality/embedding representation must be independently specified and labeled if official code remains unavailable.
- **MMLU, 50 items:** closest paper-supported format; retain A–D one-hot solutions, subject provenance, no few-shot demonstrations, and `option_exact_match(..., option_labels='ABCD')`. Our subject-balanced frozen subset differs from the paper subset. Do not use reserved dev examples as demonstrations.
- **AQUA-RAT, 50 items:** not evaluated in the paper. Extend solution vectors to A–E and freeze an explicit feature schema/checkpoint compatibility policy. Existing benchmark formatting/scoring can be reused, but this is an unsupported-domain adaptation, not native support inferred from MMLU.
- **Multi-Arith and SVAMP, 50 each:** not evaluated in the paper. Reuse numeric evaluators and frozen data adapters; resolve the same numeric-feature issue as GSM8K. Transferring or retraining a math policy is an adaptation with a separate provenance record.
- **HumanEval, 32 items:** unsupported by the paper; no established discrete solution-vector or semantic program-equivalence representation, code-specific policy, or weighted voting-to-executable-program procedure. Default comparison status is `unsupported`, with no numeric score imputed. Do not encode hidden-test outcomes as features. If separately authorized later, define an experimental code variant using static syntax/AST features and selection of an existing candidate by explicit weighted structural groups (or synthesis as a distinct variant). Syntax/AST similarity is not functional equivalence; a synthesis call changes aggregation and costs. The existing raw-body continuation contract forbids prose roles and requires a code-specific prompt. This variant cannot be included as native TodyComm.

At current evidence levels, paper task overlap is 100/282, potential numeric/choice adaptation coverage is 250/282, and HumanEval is unsupported. These are coverage categories, not claims that any adapter/checkpoint is runnable today. Never pool unsupported tasks into a six-benchmark accuracy denominator as wrong or omit them without reporting coverage.

## 7. Frozen cohort, scoring, and accounting contracts

### Cohort binding and leakage boundaries

Use the existing [POC manifest](../results/gpt4o_mini_poc_v1/plan/manifest.json) as the cohort source, not a newly sampled selection. Its `plan_id` is `af10ac554715ef4bb94bc79fde265540dcf96ec79f6d0ad44649d5a523ab98fd`; its manifest byte SHA-256 is `d7b8e6525051043781e596760dc91537771f76dc90bb4af5137c6dd0a6d4b989`.

- `questions.jsonl`: `1c1ea85dfd66ee529735164f29a6b58f718112d0e0c32d7939cc3b7acd82bc67`.
- `references.jsonl`: `d5771e494af2c1b72c3db8193ab5c6be394b4bb4134aa0611d3ca27491aed0c3`.
- Historical `prompts.jsonl`: `337c401649ab3bf04751688b488668b4f49df6b752a9b41425d32138d36d6444`.

Verified local question counts are 50 each for GSM8K, AQUA-RAT, Multi-Arith, SVAMP, MMLU, and 32 HumanEval. Preserve item IDs, public question text, order, split, source revisions, duplicate audits and existing smoke keys. [reasoning_modes.py](../src/reasoning_modes.py), `_cohort`, is an example of importing the historical cohort with `check_plan(current=False)` and verifying counts/formats. Do not require historical source hashes to match a newly implemented method or rewrite the old manifest to make them match.

New method manifests bind the historical cohort and fresh method/config/source/prompt/feature/checkpoint/encoder identities, supported/unsupported item statuses, execution semantics, random seeds and evaluator identity. Keep generation inputs separate from reference files; `BenchmarkItem` carries a reference and must not be passed wholesale to policy/agent code. Training/tuning/checkpoint selection must exclude the entire frozen 282 cohort, their normalized duplicate groups, published test records and reserved MMLU dev pool. Use an inner development split of eligible training data. Existing local supervised training permits some validation examples; the TodyComm workflow must enforce the stronger comparison-specific exclusion instead of inheriting that permission.

### Scoring and reporting

Use existing numeric normalization/exact match for GSM8K, Multi-Arith and SVAMP, five-choice option exact match for AQUA-RAT, and four-choice exact match for MMLU. Parse agent outputs for features independently of gold; score only the committed final prediction against gold offline. Keep malformed answers/refusals/truncation visible; valid earlier-round answers cannot be substituted after observing correctness. Distinguish aggregator failure from all-invalid abstention.

An eventual HumanEval variant uses `code_support.parse_continuation` and the pinned local `ContainerEvaluator`, evaluates exactly one committed final body, and reports empirical single-sample pass@1. Hidden tests/canonical solutions and evaluator feedback remain evaluator-only. Infrastructure failures yield unknown correctness and can be rescored offline; assertion/runtime/syntax failures are candidate outcomes. Do not pick the best passing agent with hidden tests. Keep the existing image/source binding and resource limits; no host execution fallback.

Report per benchmark and variant: cohort size, supported coverage, attempted/completed/scored/invalid/truncated/failed/ambiguous/missing counts, final accuracy and incomplete-cohort bounds, paired item-level changes against existing baselines, descriptive uncertainty, tokens/calls/cost, and latency. Keep clean and adversarial conditions separate. No pooled six-benchmark headline accuracy; preserve MMLU subject and duplicate-group interpretation. Reuse historical generated responses only if every generation-setting/prompt/state identity matches; sharing a question alone is insufficient.

### Calls, tokens, costs and recovery

Communication edges are not API calls. Each active agent invocation is one logical generation; every provider dispatch attempt is a physical API attempt. Count policy/embedding forward passes separately from LLM calls and account local compute even when no API billing applies. For `N=6,T=4`, the conservative ceiling is 24 reasoning calls/item, conditional on resolving nonparticipation semantics. Pure weighted voting adds zero LLM calls; the final GRN update adds zero LLM calls. If official behavior skips agents, report realized count `N + sum(active_calls_t)` rather than assuming 24 or multiplying edges by tokens.

Ceilings for one configuration/seed and no retries: 2,400 reasoning calls for the 100 paper-overlap items; 6,000 for the 250-item numeric/choice adaptation track; a hypothetical all-agent 282-item extension is 6,768, or 6,800 if its 32 HumanEval items each add one synthesis call. These are alternative scopes, not additive planned execution. Attacks, repeated seeds, training rollouts, reward computation and recovery must have separate budgets and totals. A 2,048-token output ceiling implies at most 49,152 output tokens/item at 24 calls, excluding extra services/retries; do not derive a dollar ceiling from output tokens alone.

Record every call's phase, agent, round, attempt ID, parent message hashes/source rounds, exact request hash, model identity, usage, finish reason, latency, cached input tokens and reservation. Prompt token usage includes repeated query, self-history, role and all routed text. Report routed text bytes/token estimates separately from provider-measured prompt/completion totals; estimates are never reported as measured billing.

Reuse the accounting principles in `single_agent_poc._cost`, `inspect_run`, and `run`: integer nano-USD; cost `(input-cached)*input_rate + cached*cached_rate + output*output_rate`; pre-dispatch conservative reservations at uncached rates; journal dispatch before calling; commit response before scoring; stop on unknown usage/model mismatch; preserve maximum reservation for potentially billed ambiguous attempts. The saved rates are configuration evidence, not a guarantee of future price. Runtime-dependent prompts require reservations computed from the exact rendered prompt immediately before dispatch plus an episode/study cap. Multi-message framing needs its own bound; do not blindly reuse the POC's single-user-message framing estimate.

Existing `execution.py` assumes fixed calls per question; `CodeJournalBackend` indexes fixed whole-question slots and uses provider-specific failed-usage fields. Neither is automatically compatible with dynamic agent participation and the OpenAI usage object. A shared variable-call event adapter must be reconciled first. No implicit SDK retries or provider/model fallback. Resume must retain all prior costs and use exclusive writer ownership. A committed response is never regenerated because its score is missing. Ambiguous sends halt dependent DAG nodes; reconcile externally or restart an explicitly authorized episode/attempt, retaining prior evidence and charges. Never feed partial new outputs into an old policy state. Exact continuation requires policy hidden state, RNG, active sets, decisions, completed-node outputs and schema identity; until validated, recovery is at a whole-episode boundary, not via old synchronous snapshots.

## 8. Implementation ownership and shared interfaces to reconcile

The following is the complete proposed change surface for this design. Paths are future work, not edits authorized by this document. Prefer new method modules and opt-in shared contracts; no other plan is to be edited during reconciliation. Any later change outside this list requires an updated interface inventory.

### Method-specific additions

- `src/methods/todycomm/` (new package including `__init__.py`): `policy.py` for projector/GRU/potential head and strict checkpoint loading; `features.py` for versioned paper features; `graph.py` for screening/masks/degree constraints/tie ordering; `prompts.py` for frozen method/attack templates; `aggregation.py` for decision weights and votes; `runtime.py` for method lifecycle; `plan.py` for release/cohort bindings; `reporting.py` for method diagnostics. Names are proposals, not claims about upstream files.
- `experiments/todycomm.py`: explicit offline prepare/check/inspect/score/report commands, and separately gated future smoke/run commands. No automatic training, downloads, API initialization or fallback during preparation. A later training entry point must be explicitly scoped and gated.
- `configs/todycomm/`: separate reproduction and controlled-comparison profiles, numeric/choice schemas, explicit support matrix and all missing conventions once resolved. Do not modify the shared POC config to make it multi-agent.
- `tests/test_todycomm_*.py` and `tests/fixtures/todycomm/`: controlled text/embeddings/potentials/graphs/prompt traces and official parity evidence when obtainable. Random-weight tensors may test plumbing only, clearly labeled.
- Method-owned future artifact directories: `data/research/todycomm/` for retained papers/release review; `data/checkpoints/todycomm/` for pinned weights/encoder references; `results/todycomm/<study-id>/` for immutable manifests, journals, traces and reports. No writes to another method's directories.

### Shared infrastructure proposals, reconcile before implementation

1. **Runtime protocol:** new `src/method_runtime.py` for explicit `initialize / choose_round / execute / choose_final / serialize_state` contracts, public inputs only, active-node universe separation, and semantic IDs. It must support stateful methods rather than widening `Controller.select` invisibly. Existing `src/controllers/base.py` is a compatibility boundary; retain its current contract unless all plans agree on a versioned adapter.
2. **Scheduler/routing:** new `src/dag_execution.py` for topological same-round routing, chosen-graph immutability, deterministic ordering and node completion events. `src/runner.py` would gain only an opt-in dispatch hook if a common CLI requires it. `src/communication.py` remains the previous-round router; a new explicit route mode/API is required if consolidated. `src/topology.py` needs a separate subset/DAG validator if reused, without changing legacy all-node/cycle semantics or creating a random-sparse generator.
3. **Prompts/responses:** `src/agents.py`/`src/llm_client.py` are shared boundaries for immutable output/usage objects and exact prompt/request rendering. Prefer a TodyComm-specific prompt adapter; changing `Agent.build_prompt` globally would alter legacy experiments. `src/roles.py` is read-only unless a versioned role-rendering extension is approved. Code role restrictions remain intact.
4. **Provider and ledger:** `src/openai_client.py` may need an opt-in structured-message request contract and detached metadata, if official prompts need it; otherwise reuse the present client. Proposed new `src/method_execution.py` provides variable-call identity/reservation/commit/recovery. Reconcile shared extraction from `src/single_agent_poc.py`, `src/execution.py`, and `src/code_journal.py` rather than patching incompatible journals separately. Preserve old schemas and command behavior.
5. **Planning/registration:** proposed `src/method_registry.py` and `src/cohort_binding.py` centralize capability declarations and read-only frozen cohort validation. `src/experiment_plan.py` is currently Gemini-only with fixed call-count estimates and a topology enum; `experiments/run_baseline.py` and `experiments/run_dynamic.py` need opt-in method dispatch only if consolidated. Do not merely append `todycomm` to `TOPOLOGIES`. `src/reasoning_modes.py::_cohort` and `src/single_agent_poc.py::check_plan` are reuse/extraction candidates, not authority to regenerate cohorts.
6. **Snapshots:** `src/snapshots.py` describes stateless-controller round barriers. Add a new versioned method-state format (prefer `src/method_snapshots.py`) rather than changing schema-1 semantics. Explicitly reject old snapshots as TodyComm continuations. `src/paired_collection.py`, `src/paired_execution.py`, and `src/paired_plan.py` currently define one-edge interventions on synchronous snapshots; mark TodyComm unsupported there until a new causal intervention design is agreed. No change to those paired workflows in the initial integration.
7. **Scoring/report compatibility:** reuse `src/evaluation.py`, `src/benchmarks.py`, `src/code_support.py`, `src/code_evaluator.py`, `src/humaneval_reporting.py`, `src/mmlu_reporting.py` without changing benchmark correctness definitions. A common normalized result envelope, if required, belongs in new `src/method_reporting.py`; it must preserve unsupported and infrastructure-unknown states. No paper-specific scoring rules should overwrite shared evaluators.
8. **Dependencies/documentation/tests:** `requirements.txt` would need a reviewed/pinned sentence-transformers dependency and compatible transitive versions; torch already exists but exact encoder/runtime pins are missing. Optional method extras are preferable if packaging is introduced jointly. `.gitignore` may need method artifact rules; no broad research/result allowlisting. `README.md` should later register the method with its reproduction status and command links. Shared additions require tests in `tests/test_method_runtime.py`, `tests/test_method_execution.py`, `tests/test_method_cohort_binding.py`, and regression extensions to existing runtime/snapshot/provider/plan tests.

Frozen `data/prepared/**`, POC/reasoning-mode configs/manifests/results, existing benchmark source files, existing controllers/training artifacts, evaluator image/container files and other framework plans require no behavioral edits for the initial numeric/choice integration. In particular, `src/training.py` and `experiments/train_controller.py` must not be repurposed as REINFORCE training under unchanged names. Shared contracts should be agreed once across all six plans, with one schema owner and backward-compatibility tests, before method implementation starts.

## 9. Milestones and cross-checks

### M0 — evidence and configuration gate

Resolve official repository ownership and pin; map paper mechanisms to actual upstream files/functions; enumerate shipped configs, checkpoints and licenses. Compare both paper versions with code, including execution order, selection threshold, participation retention and aggregation. Freeze all unresolved conventions and choose R versus C labels. **Acceptance:** every mechanism has evidence or an explicit blocker; no fabricated defaults; official reproduction remains blocked until source/weights exist.

### M1 — shared-contract reconciliation and offline fixtures

Agree the interfaces above with the other five plans before modifying shared code. Implement immutable public round state, recurrent state lifecycle, explicit DAG scheduling and variable-call ledger contracts. Validate missing checkpoint/config/encoder inputs before touching credentials. **Acceptance:** existing runner, snapshots, reasoning-mode cohorts, POC and paired-collection contracts still pass; unsupported combinations fail before generation; saved topology preference is enforced.

### M2 — official-code versus integration controlled examples

Once official code is available, run isolated official functions and our integration on exactly the same small fixtures using injected LLM outputs and embeddings, with network/API calls disabled. Test the following through both paths, not only through a new local simulator:

- Six distinct potentials such as `[.9,.8,.6,.4,.2,.1]`, explicit tau/mask, and degree budget 1 or 2; compare active nodes, ordered candidate edges, rejected edges and final DAG. Do not publish an expected official graph until confirmed by the pinned code.
- A three-node chain `0 -> 1 -> 2`: tag each scripted output with agent/round. Compare exact prompts to determine whether node 2 sees node 1's round-`t` result; compare against the old previous-round behavior as a negative test.
- Equal potentials/products, masked reverse edges, disconnected nodes, zero-degree limits, empty neighbors, malformed solution, and inactive/rejoining agents. Compare feature tensors, recurrent states and zero/retention behavior.
- Predetermined training actions/exploration flips and final potentials: compare screening decisions, log probabilities, policy loss and one offline gradient update on synthetic rewards. This is a future fixture test, not permission to train a benchmark policy now.
- Conflicting final answers where weighted voting differs from plurality, plus ties/all-invalid outputs, and an adversarial switch at the last round. Compare normalization, selected decision edges, prediction and stop reason.

Require exact agreement for discrete decisions, message provenance, parsing, prediction and prompt bytes; define numeric tolerances in advance (e.g. CPU float32 `atol=1e-6, rtol=1e-5`) and investigate threshold-boundary differences rather than hiding them behind tolerance. Save both traces, versions, fixtures, expected results and command hashes. **Acceptance:** all controlled cases match, or each deliberate difference is a named adaptation. If code is unavailable, internal fixtures can proceed under a reimplementation label, but this milestone's official-parity gate is unresolved.

### M3 — information, timing, stopping and aggregation tests

- Poison/permute gold references, hidden tests, canonical solutions, score caches and attack labels; identical public histories must yield identical policy tensors/graphs/prompts. Reject unexpected fields rather than ignoring them silently.
- Mutate future/current-round outputs before graph selection: no effect. Change permitted prior own/neighbor outputs: verify the expected feature channel changes. Change non-neighbor history while holding all permitted channels/potentials fixed: no effect on that agent's feature. Test initial-state reset between questions and ensure policy state never crosses cohort items.
- Verify every routed message follows a selected directed edge, uses the declared source round, appears once in deterministic order, and comes from a completed predecessor. No all-agent broadcast, hidden fallback edge, cycles, self loops, out-of-budget edges, or schedule-dependent graph rebuilding.
- Verify four-round horizon and the extra final GRN update, including last-round attacker changes. Consensus does not trigger early termination. Validate participation semantics and graph/active-call counts against official fixtures.
- Verify weighted final voting, abstention/tie/all-invalid conventions; no gold-aware winner selection or unconditional synthesis. For any future code variant, no hidden-test choice among candidate programs and no execution feedback in messages/features.

**Acceptance:** invariance/negative tests pass, message/decision provenance is complete, and timing differences cannot be hidden behind a shared `round` label.

### M4 — scoring, accounting, recovery and regressions

Use fake OpenAI SDK responses and scripted failures, never live APIs, for normal, cached, truncated, refusal, malformed-output, missing-usage, timeout and wrong-model cases. Cross-check independent token/cost sums with the ledger; include failed/abandoned attempts and verify no double counting of inherited state. Test cap exhaustion before a dependent node, exact prompt reservation, exclusive writers, corrupt/truncated journals, committed response without score, ambiguous sends, duplicate resumes, and checkpoint/config/RNG mismatch rejection. Offline scoring must work without a key and without dispatch.

Cross-check the same final numeric/option predictions through existing evaluators and the new result adapter. For a future HumanEval variant, validate direct-body composition and isolated evaluator behavior; infrastructure errors remain unknown, candidate errors remain failures. Compare unsupported counts and incomplete-cohort bounds independently. Add real regression coverage for legacy graph routing, snapshots, POC and reasoning modes, provider scoping, paired experiments and usage attribution. **Acceptance:** no successful-result duplication, hidden retry, free unknown usage, scorer-induced generation, leaked reference, or baseline behavior change; all relevant existing tests pass.

### M5 — bounded live smoke, future separately authorized work

Only after M0–M4 and a valid frozen learned policy, verified current model access/prices, a concrete budget and a separate run authorization. This planning task authorizes none of these calls.

Start with the two existing smoke keys each for MMLU and GSM8K: four episodes, one configuration, one seed, four rounds, at most **96 reasoning calls** and no judge calls/retries. GSM8K dispatch remains blocked until its numeric feature convention is resolved. Freeze exact prompt bounds and a dollar ceiling from those prompts before authorization; impose both physical-attempt and cost caps. Stop immediately on unknown usage, wrong model, missing state, provider error or context overflow. Report text/graph/feature/usage coverage and parsability, not accuracy improvement from four items. Compatible committed smoke outputs count toward a later run and are not rerun.

If the choice/numeric adaptation track is explicitly approved, extend to the existing two smoke keys each for AQUA-RAT, Multi-Arith and SVAMP: six further episodes, at most **144 additional reasoning calls**, total at most 240 across five benchmarks. Each new benchmark first needs offline format/feature/checkpoint tests. HumanEval is excluded by default. If its separate code variant is later approved and the evaluator preflight passes, its two smoke tasks add at most 48 reasoning calls, or 50 including a separately specified one-call-per-task synthesis variant. Do not dispatch unsupported benchmarks to satisfy a superficial six-benchmark checklist.

**Acceptance:** all supported smoke episodes finish or produce explicit failure states within the fixed cap; all provider attempts reconcile; no feedback-based question replacement; final predictions are scorable; traces verify permitted information and DAG timing. Smoke results do not tune the policy/thresholds on the frozen cohort. Full validation requires separate review of smoke evidence and explicit scope/budget binding.

## 10. Release acceptance and unresolved blockers

An integration is acceptable for the **controlled comparison** only when:

- The label identifies official-code integration versus paper reimplementation and every model/prompt/task/timing/aggregation adaptation.
- Reconciled shared contracts preserve legacy behavior; cohort membership and hashes match exactly; new method identity and learned artifacts are immutable and independently checkable.
- A valid task-trained policy and sentence encoder have known provenance, dimensions, training/development exclusion audits and compatible execution settings. No random or legacy edge-MLP checkpoint substitutes for TodyComm.
- Deterministic graph/feature/prompt/aggregation tests, leakage tests, scorer parity, accounting/recovery tests and regressions pass; bounded live smoke passes only after its separate authorization.
- Per-benchmark supported coverage, all failed/unknown outcomes, measured tokens/physical attempts/cost and operational stops are reported. Unsupported HumanEval is explicit rather than assigned an invented result.

The stronger **faithful reproduction** claim additionally requires verified official ownership, a pinned upstream commit, exact released configuration/checkpoint and split manifests, and successful official-code controlled-example parity with documented discrepancies. It cannot currently be accepted.

Blocking evidence still needed: official repository/config/checkpoint/license; normal-agent templates/roles; participation/output-retention semantics; precise numeric and neighborhood feature formulas; tau/epsilon/gamma and training/selection settings; final normalization/parsing/tie/empty-vote behavior; resolution of the timing comment/formula conflict; official data membership and overlap audit; checkpoint transfer validity under GPT-4o-mini. HumanEval requires a separately designed unsupported-domain adaptation. Shared infrastructure reconciliation and later live authorization are subsequent gates, not reasons to edit source or run inference during this task.
