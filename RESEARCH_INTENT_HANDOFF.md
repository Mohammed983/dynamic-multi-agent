# Research intentions and decision history

> Integration note, December 15: the subsequent push fetched and merged remote
> commits `badfda8` and `aefe778`, which supply newer MLP reports, 580-question
> runners and HumanEval controller support. Statements below about missing MLP
> support/results describe the recovery's earlier local evidence snapshot.
> Consult [MLP_REPORT.txt](MLP_REPORT.txt) and the merged
> [protocol](docs/EXPERIMENT_PROTOCOL.md) for that subsequent evidence; this
> intent recovery did not independently audit those newly fetched experiments.
> The subsequently completed [technical handoff](PAPER_HANDOFF.md) now reconciles
> those reports with the available code and explicitly lists the missing raw
> artifacts. Use it for current experimental status; the decision narratives here
> preserve the historical sequence and do not imply those later studies never ran.

Recovered December 15, 2026 for the teammate writing the eight-page report from a separate clone. **Read this before PAPER_HANDOFF.md.** This document transfers reasoning from conversations; PAPER_HANDOFF.md supplies the much larger implementation/evidence map. Neither a chat assertion nor an assistant recommendation is experimental proof.

## What the report is trying to explain

The proposed research asks whether intermediate agent responses can guide **which directed messages should be exchanged before the next reasoning round**, without knowing the reference answer at runtime. The original motivation is a tension: dense communication can repeat reasoning and propagate mistakes; sparse communication can prevent a useful correction from reaching another agent. Runtime disagreement, consensus support, response changes and similarity might reveal where communication is useful. The owner wanted a research-level investigation of this question, rather than a system demonstration or an accumulation of experiments for their own sake.

The distinctive proposed learning procedure compares continuations from the **same saved reasoning state**, differing in one directed edge. It seeks supervision about a particular exchange's downstream usefulness, rather than merely imitating similarity or crediting all edges in a successful graph. That is the intended methodological distinction; it is not a verified claim of worldwide novelty. The goal was initially **accuracy first**, while measuring communication cost and latency. A joint accuracy/cost objective, edge interactions, scaling to larger teams, applying the controller on top of existing topology generators and feature ablations were possible extensions, not established contributions.

The owner concentrated on benchmarks, execution, comparison methods and evidence transfer; the teammate owns the MLP research decisions. The owner's clarification in this recovery chat is explicit: the final choice between shared and benchmark-specific MLP training was **“left to the teammate.”** Earlier accepted plans favored benchmark-specific controllers; do not turn those plans into a claim about the final trained MLP.

## Current reporting scope, including corrections to the old handoff

1. **DySCo is excluded from the requested evaluation/results comparison, and may appear in related work.** This was a deliberate decision after inspecting its poor results and diagnosing formatting/answer-order problems. The owner's final statement was “well im going to drop it from the evaluation we can mention it in similar papers.” This supersedes the original six-paper comparison list for report presentation. Historical DySCo results and fixes remain preserved. The exclusion occurred after seeing results; do not present it as an advance exclusion or use it to imply a complete comparison against all six originally selected methods. [S21]
2. **Single-worker timing is complete for twelve methods**, excluding MLP and DySCo. Each has 120 measured validation questions and 24 separate warm-ups, one method active at a time. The saved requested-scope report confirms completion and primary eligibility for all twelve; cumulative known cost is $3.69414765 including interrupted attempts. The earlier four-worker study is historical and cannot stand in for this later requested metric. [S20; E4]
3. **HumanEval Self-Consistency has a separate completed test-80 run:** 69/80 passing score records, five samples per question. The legacy 580 baseline still contains its original unsupported code outcomes. The new run is a separate opt-in AST selection contract, not a silent repair of those records. A later comparison visual still labeled SC HumanEval unsupported, so its cell is stale relative to the separate completed run. [S22; E5]
4. Current final membership remains **580**: 100 each from GSM8K, AQUA-RAT, Multi-Arith, SVAMP and the frozen MMLU test-153, plus all 80 HumanEval v2 test tasks. The 2,286-question pool and historical 282-question development cohort have distinct roles. No new inference, scoring execution, training or changes to scientific run settings were performed for this recovery.

## Decision history and the reasons that must survive the chats

### D01. Narrow a broad scalability proposal into an observable routing question

**Problem and alternatives.** An early proposal discussed software engineering, autonomous systems, larger networks, communication budgets and heuristic adaptation broadly. The later user-supplied proposal made the workload concrete: six LLM reasoning benchmarks, a lightweight learned edge controller, and intermediate responses available after the independent round. Static task-level graph generation was the contrast; running a new graph every round alone was not the whole intended contribution.

**Owner's rationale.** The supplied proposal says, “Before reasoning begins, the system does not know which agents will agree, disagree, become uncertain, or discover important information. After an initial reasoning round, these properties become observable.” The owner explicitly proposed initially evaluating edges independently and prioritizing task accuracy over explicit cost optimization. [S01, S02]

**Tradeoff and status.** Cheap local features may miss meaning, complementarity and multi-edge interactions. Pairwise evaluation still has quadratic candidate count. Four-agent experiments cannot establish scalability. The repository implements the framework and paired collector, but the existing MLP evidence does not establish a final-vote improvement. “Scalable” in the project title is motivation, not an accomplished scaling result.

### D02. Build infrastructure that can be handed to a teammate before choosing the model

**Owner's constraint.** “This is a group project. I don't want to do everything” and “whatever I do I want to be easily hand off able.” The owner then asked to do “every possible thing ... which doesn't deal with actually thinking about the model.” [S03]

**Chosen approach.** Complete adapters, reliable execution, saved-state restoration, paired branching, artifact validation and offline acceptance while leaving the scoring target, horizon, graph choices and repetitions configurable for the group. These were support for the eventual controller research, not evidence that the owner had designed or validated the final controller.

**Scientific consequence.** Reproducible request histories and trace-to-label binding make the learning claim auditable. Crash recovery, credentials, terminal scripts, pacing and sleep handling are operational necessities. They matter to valid accounting and measurement, but should not displace the communication question as the report's principal contribution.

### D03. Train within benchmark families, while preserving question-level separation

**Rejected alternative.** The assistant initially recommended evaluation-only adapters and additional training datasets. The owner pushed back: “it's seem logical to split the 6 datasets into test/validation/train and just make sure our test data never leaks.” Their concern was both having enough training data and aligning with the related papers' experimental practice. [S01, S04]

**Direction adopted at the time.** Same benchmark families can supply controller training and held-out evaluation, with every snapshot, rollout, edge label and repetition from one question assigned to that question's role. A generic 60/20/20 repartition was also challenged; native published test membership was preferred where available. Source-training pools and actual expensive fitting samples are separate decisions.

**Shared versus separate controller correction.** In ChatGPT the assistant recommended training a shared MLP first and then six specialized ones. The owner rejected the “in between step” as a waste of time relative to research effort. In Codex the assistant subsequently recommended one checkpoint per benchmark with common architecture/features/procedure, and the owner accepted a revised preparation plan. This establishes historical planning, not final implementation. On December 15 the owner clarified that the final controller choice was delegated to the teammate. Report the actual trained artifact and its membership; do not claim cross-domain generalization or six specialized MLPs solely from these discussions. [S01 turns 13–14; S04 last two returned turns; current recovery clarification]

### D04. Preserve published arithmetic test sets rather than invent comparable-sized splits

**Choice and reason.** After asking how the proposed 60/20/20 allocation aligned with the papers, the owner selected the published Multi-Arith/SVAMP splits: “let's just use the published one then.” The assistant had acknowledged that 60/20/20 was its own generic suggestion, not the papers' protocol. Matching established source membership, rather than merely matching task counts, was the concern. [S01]

**Implementation and tradeoff.** Pinned ChilleD releases provide 180 Multi-Arith and 300 SVAMP test records; validation is formed inside eligible training data. On discovering six Multi-Arith train/test duplicate texts, the owner explicitly chose exclusion of matching training records while preserving the published test set. This sacrifices training records to protect evaluation identity. Normalized exact-text exclusion does not prove absence of paraphrases, cross-benchmark similarity or pretraining exposure. [E1]

### D05. Reverse MMLU dev-for-training in favor of its designated auxiliary pool

**Sequence.** The assistant initially favored 285 subject-specific dev examples, citing subject coverage and another implementation. The owner initially accepted, then questioned the arbitrary 40-example budget, whether 285 was sufficient, and why dev was being used for training. The assistant acknowledged that it had no evidence that dev would outperform auxiliary training. The owner reversed course: “I don't see a reason to do that when I could instead just do what the creators of MMLU recommneded.” [S01 turns 26–38]

**Chosen approach and tradeoff.** Use auxiliary training for controller development, keep validation/test separate, reserve dev rather than training on it, and do not add few-shot demonstrations as an incidental consequence. Auxiliary training is much larger but lacks subject labels and may differ from MMLU's specialist subjects. The rationale was role fidelity and avoiding an unsupported exception, not a demonstrated accuracy advantage.

**Status.** The preparation retains 99,842 auxiliary training records, 1,503 validation after exclusions, all 14,042 source test records and 279 reserved dev records. Final evaluation later narrowed its MMLU membership separately; that did not change the training-source decision. [E1]

### D06. Use HumanEval to study communication, with original completion format and isolated scoring

**Owner's explicit choices.** Custom HumanEval train/validation/test partitions; “Evaluate only after reasoning; keep the initial study focused on communication”; identical coding instructions across agents; function-body continuations “matching HumanEval’s original completion format.” The owner challenged the assistant's complete-function recommendation. The assistant admitted that recommendation was for implementation convenience, not better performance. [S01 turns 39–47]

**Reasoning and tradeoffs.** Keeping execution feedback out of the initial reasoning study limits confounds from tool access. Same instructions isolate topology from role specialization. Original continuation format avoids additional decisions about changed signatures/import relocation, but is fragile to indentation, fences and full-function outputs. Local Linux containers were an accepted operational solution for isolated functional scoring; they are not the scientific motivation for using HumanEval.

**Agreement proxy.** The owner accepted conservative AST structure matching while preserving the twelve-feature layout and explicitly asked that it remain a concern to revisit. AST equality is syntactic similarity, not behavioral equivalence; different correct implementations can disagree structurally. Retain this limitation and code-specific checkpoint semantics. Later paper adaptations may permit public-example tools; do not generalize the initial tool-free choice to every method. Hidden tests remain evaluator-only in every case. [E1; S01]

### D07. Revise HumanEval allocation as evaluation needs changed

**Earlier rationale.** A proposed 49/33/82 split was challenged: “that's way too much on test.” The assistant recommended 82 train / 32 validation / 50 test to increase controller training diversity while retaining model selection. The owner accepted. This was a compromise under 164 tasks, not a published canonical split. [S01]

**Later decision.** After asking how papers evaluated all 164 tasks and how prior validation exposure mattered, the owner explicitly changed to **60/24/80**. All 50 old test tasks remain test; 30 old training tasks were added; all 32 previously inspected validation tasks stay outside test (24 validation, eight training). The exposure-preserving allocation is the implementation's safeguard, while the owner's explicit instruction supplies the target counts. The reviewed messages do not establish a detailed numerical optimization rationale for 60/24/80. [S05, S06; E1]

**Limitation.** Previously fitted artifacts require membership audits against the new test. This is custom-subset functional accuracy, not full-164 HumanEval or standard pass@k. Five internal SC samples do not change that reporting unit.

### D08. Select the specific MMLU 153, then draw 100 within it

**Owner's intent.** The owner asked whether 153 was relevant because other papers seemed to use it, then said “let's use that specific 153” and requested a reference that another clone's coding agent could find. The assistant traced the ST-EVO selector; the accepted choice is exact membership, not any convenient 153. [S05]

**Status and tradeoff.** The frozen seed-888 selector starts from ordered original test CSVs and chooses 153 from 14,042. The current final 100 are drawn inside that frozen set after poster exclusion. The 153 are not subject-balanced, and a shared count with another paper does not prove common tasks or equal evaluation conditions. This improves a specific source-level comparison while limiting the scope of any MMLU claim. [E1]

### D09. Choose a usable shared model with room for communication research

**Owner's motivations.** The owner asked what models related papers used, whether GPT-4o-mini was too strong, whether a single-agent sanity check left room for improvement, and whether experiments could run free. A mid-December class deadline and temporary billing problems were explicit constraints. Gemini options were explored; one request to change Gemini models said “That performance was too strong.” Later the owner returned to OpenAI. [S07, S08]

**Final comparison intent.** “Doesn't it make sense that i use the same model on these approaches as I use for my approach.” The six integrations target exact `gpt-4o-mini-2024-07-18`, shared with the contemporary baselines. This controls a major source of variation; it does not equalize every prompt, tool, agent count, round count or training budget. [S09]

**Interpretation.** Affordability/setup and research headroom both influenced exploration. Do not rewrite this as a formal model-selection study, claim the model was selected independently of development observations, or merge Gemini pilot scores into the controlled GPT comparison. A strong single agent is a demanding baseline, not proof that communication cannot help.

### D10. Use thirteen comparison entries, with the existing fixed sparse graph

**Original selection.** The owner specified three reasoning baselines (Vanilla, CoT, SC), four graphs (fully connected, empty, ring, sparse), four direct competitors (DySCo, DyTopo, TodyComm, ST-EVO) and two established literature baselines (G-Designer, AgentPrune). This distinguishes testing communication itself from testing additional independent sampling and from comparing learned/research routing methods. That explanatory grouping is in the owner's saved list. [S10]

**Correction.** “we will just use a static sparse graph. NO need to do anything for that.” A later instruction explicitly rejected adding reproducible random sparse generation. The inherited graph is fixed, despite repeated casual use of “random sparse” in questions. No explicit reason beyond declining additional work is established; do not claim a variance-control rationale the owner never gave. [S10, S11]

**Current scope.** DySCo was later dropped from evaluation, leaving twelve non-MLP methods for the requested comparison. The heuristic and MLP remain important implementation/research context without automatically becoming additional completed final-test rows. [S21]

### D11. Keep four-agent/two-round graph semantics distinct from node pruning and DAG execution

**Clarification sought.** The owner checked that all four agents still run under empty/ring/sparse/fully connected and that cost differences come from available peer context. The assistant confirmed that edges route previous-round messages, so fewer edges do not automatically reduce the number of generation calls. A directed A→B score differs from B→A. Multi-hop propagation requires additional rounds, rather than an immediate same-round chain. [S12, S13]

**Unknown origin of the defaults.** The owner explicitly asked whether two rounds were arbitrary or standard. The assistant could not find a recorded reason and offered “minimal communication setting” and a recollected debate-paper convention. Those are assistant explanations, with the literature recollection explicitly unverified. The user's historical reason for four agents/two rounds remains unknown. Do not write “we chose two rounds because the literature proved sufficiency.”

**Consequence.** Two rounds permit one communication transition and little multi-hop propagation; some temporal features cannot affect routing yet. Other methods use same-round DAG dependencies, native stopping, extra judges or tools. Shared backbone/membership therefore provides a controlled host comparison, not an isolated equal-compute topology ablation. [E2]

### D12. Use paired edge interventions rather than labels from successful graphs alone

**Accepted reasoning.** The assistant explained saving a completed round, continuing with and without A→B, comparing final correctness and preserving both traces. The owner responded “nah you're right this is important” and asked for detailed implementation, then insisted on completing the revised plan. [S14]

**Why it matters.** A successful multi-edge graph cannot tell which particular exchange helped. The saved prefix makes the compared inputs traceable; labels are +1, 0 or −1 correctness differences, with the current trainer learning helpful versus nonpositive. This is narrower than all claims about causal communication value: hosted sampling is not paired random-state control, and edge effects depend on base graph, horizon, prompts and aggregation.

**Later research status.** Blind collection produced very few useful vote-changing labels; the protocol records a later prefix-disagreement gate using parsed answer diversity without references. That changes the training population toward disagreement cases. Gated data, alternative receiver targets, threshold/top-k studies and small live MLP experiments belong to the controller evidence, not a completed 580-question MLP result. The chat questions about extra rounds, confidence voting and thresholds are ideas and clarification requests, not accepted/validated remedies. [S13; E1 training boundaries; PAPER_HANDOFF.md §6]

### D13. Permit operational changes while preserving scientific inputs and original evidence

**Owner's accepted distinction.** In the snapshot plan review the assistant distinguished model, temperature, output cap, roles, history and prompt format from pacing/quota settings. The owner said “that makes sense, add it into the plan file.” Thus a slower/faster admission policy should not invalidate identical reasoning inputs merely because requests wait differently, while its timing effect still needs disclosure. [S15]

**Related integrity decisions.** Requested repairs prevent stale `last_response` usage being attributed to a failed call, and prevent scoring a collection with a valid but unrelated supplied plan. Unknown usage stays unknown; saved failures and immutable source identities are evidence. These are cost/label-validity requirements rather than successful research outcomes. The owner repeatedly wanted interruption-tolerant terminal scripts to avoid consuming coding-assistant quota while jobs ran, with progress logs and caffeinate. Sleep recovery is not permission to regenerate invalid answers. [S16; S17; S19]

### D14. Compare adapted methods in a common environment rather than copy published scores

**Owner's intent.** The owner asked whether recomputing prior methods in the same environment was normal, requested primary-source verification, and asked that public paper/code discrepancies and missing details be explicit. The later concern was specific: recreated methods were weaker than naive approaches, so they wanted independent checks rather than assuming a faithful implementation. [S05; S09; S18]

**Chosen comparison boundary.** Preserve each method's meaningful native mechanism under a common GPT model and question set, with documented local adaptations. Exact reproduction of every public detail was not achieved. Paper and released code can disagree; training compatibility can force retained historical agent counts even after default YAML changes. The existing detailed handoff records the per-method contracts. Do not infer executed settings from today's source defaults.

**Rejected extra experiment.** For AgentPrune the owner declined the dense-versus-pruned development comparison because the goal was comparing the eventual MLP against the final AgentPrune system, not studying pruning itself. They requested a pruned-only operational run. This saves scope but means that run cannot isolate the causal benefit of pruning. [S23]

### D15. Distinguish prompting strategies, and correct an overly restrictive Vanilla

**Initial decision.** Vanilla is one response without an explicit step-by-step request; CoT explicitly requests steps; SC uses the exact CoT prompt with five independent samples and normalized-answer voting. Initially ties/no valid samples were unresolved and incorrect; HumanEval SC was deferred. The owner specifically requested historical prompt auditing, token/call/cost reporting and separate modes. [S11]

**Change after poster evidence.** Low direct-answer scores triggered repeated checks for formatting and prompt adequacy. After reviewing outside evaluation information, the owner said forbidding reasoning was “not pragmatic” and requested a Vanilla definition that allows reasoning without explicitly soliciting CoT. They also suggested overwriting the old 8/20 result. Preserve that as historical preference, not authority to erase records now: that old direct-answer experiment and later permissive Vanilla answer different prompt questions. [S17]

**Temperature correction.** The owner challenged the claim that temperature zero ensures one answer and explicitly set future Vanilla, including the final 580, to temperature one “just like everywhere else.” Output multiplicity is a sampling/prompt contract, not a temperature guarantee. Earlier temperature-zero evidence stays separate. [S24]

**Limits.** Deterministic tie selection later replaced unresolved ties for new runs. HumanEval SC required its own AST grouping/selection and was ultimately run separately. These changes are protocol history, not interchangeable labels on one fixed experiment. [E1; E5]

### D16. Poster evaluation was a deadline-driven operational subset; the 580 sample balances coverage and expense

**Explicit poster reason.** “I have a poster presentation on monday ... I will not be able to run all 2274 before then.” The owner requested twenty questions per benchmark and visible documentation for other developers. The implementation selected the first twenty in frozen parent order, including smoke items: 120 total, not a random representative sample. [S25]

**Later choice.** The owner replaced the full parent target with 100 randomly sampled questions per non-code benchmark, excluded poster keys from those five draws and retained all 80 HumanEval test tasks. They asked whether this was saved where clone users could find it. [S24]

**Reason clarified in this review.** On December 15 the owner said it was “a good balance bewteen being enough questions to be significant but also not being too expensive,” while expressing uncertainty about saying this in the paper. Preserve this as a practical coverage/cost judgment. No formal power calculation was supplied, so it does not establish statistical significance. A factual report can state that a fixed evaluation budget used 100 questions per non-code benchmark, with uncertainty reported for observed differences. Do not replace the motivation with a claim that 100 is an established standard.

**Exposure limitation.** The five sampled test sets exclude poster items, but all twenty HumanEval poster tasks remain in the final eighty. Prompt/parser/method revisions followed poster inspection. Thus the final evaluation is not uniformly untouched by earlier development activity. Freeze identities now rather than inventing a cleaner history. [E1]

### D17. Diagnose discarded answers without hidden-answer-guided repair

**Owner's concern.** “I don't want you to ever accept something as unparseable,” followed by requests to arbitrate ties and redeem code continuations. Their point was that local protocol strictness might punish a model for an evaluator/interface problem rather than reasoning failure. These requests arose after inspecting poster results. [S17]

**Implemented boundary and tradeoff.** New deterministic extraction, formatting or tie contracts can reduce avoidable interface failures. They must operate from public response structure and fixed rules, without choosing a reference-matching answer or repairing until tests pass. Raw outputs, original invalids and old parser identities remain part of the historical evidence. A more permissive parser can be checked offline; changing a prompt cannot be evaluated by rearranging old output text.

**DySCo example.** Offline diagnosis reproduced all 580 saved outcomes and found extensive HumanEval JSON-fence/full-program failures, plus numeric answers that contradicted later reasoning. This supports a mechanical formatting explanation for some losses and an answer-order hypothesis; it does not prove what a corrected prompt would achieve. The owner requested offline corrections with no model calls or changes to old results, then stopped the work and excluded DySCo from the report evaluation. Report this exclusion honestly, without inferring that the original algorithm is intrinsically weak. [S21]

### D18. Separate fast accuracy collection from interpretable latency measurement

**Evolution.** The owner repeatedly sought faster execution, then explicitly asked whether parallelism would compromise question latency. Account headroom alone did not eliminate local/shared-controller contention. A six-method run exposed SQLite locking and costly admission scans. The adopted design separated validation timing, one active method, from parallel final-accuracy collection. Reducing workers alone was not the database repair. [S19]

**Metric correction.** The original plan included stratified extrapolation and 10,000-draw estimates for a 580-question batch. The owner rejected the extra forecast: “all i need is the average time ... the 580 question run is completley arbitrary.” Observed mean question duration, not batch elapsed divided by 580, became the target. [S26]

**Final correction.** After discovering that the first timing study still had four workers, the owner requested “only one worker. I want an accurate latency measurement,” kept 120 measured questions, and included the seven simpler baselines as well. Complete accepted trials survived separately from sleep-interrupted/censored trials. DySCo was omitted at a method boundary; the twelve-method scope finished. [S20; E4]

**Interpretation.** The later study measures generation duration under the retained method implementation and admission settings; API/admission/local components are separately available. It excludes startup and final functional scoring. Timing uses validation identities; accuracy/cost use final-test records. Invalid outcomes stay in timing denominators, warm-ups remain separate, and multiple recovery collection epochs limit environmental control. This is not an idealized critical-path or deployment-throughput benchmark. [E1; E4]

## What remains unknown, and what must not be silently inferred

- The originating reason for four agents and two rounds was not recovered. The assistant's minimal-communication explanation is plausible but is not an owner's stated rationale.
- The exact numerical rationale for the later 60/24/80 HumanEval allocation is not in the returned discussion. Exposure-preserving membership is verified; a power/optimization rationale is not.
- The final MLP architecture, training scope and shared-versus-specialized decision belong to the teammate. The owner has explicitly clarified delegation; inspect the teammate's actual artifacts rather than asking this owner to retrospectively select an experiment.
- No scientific reason beyond declining extra work was found for rejecting random sparse generation. Preserve the fixed graph without embellishment.
- Token probabilities, self-reported confidence, consensus support and correctness are different concepts. Confidence-weighted aggregation and more rounds were discussed, not established as cures for the MLP's final-vote limitation.
- Full feature ablation, edge interaction, scaling, transfer and universal novelty claims remain proposed/unsupported unless the teammate supplies additional evidence.
- Some original MLP data/scripts/checkpoints and paid journals are gitignored or absent in this checkout. The existing handoff's artifact-transfer list remains necessary. A prose description does not substitute for those artifacts.

Two targeted questions were answered during this recovery: why 100 was chosen, and who owns the final MLP training design. Their exact questions/answers and the pending round-count/HumanEval-allocation questions are preserved in [owner_clarifications.json](docs/chat_review/owner_clarifications.json). These questions do not authorize new experiments or block transfer of established reasoning.

## Provenance and how to audit this document without the chats

The short quotations above are from user messages, except where an assistant explanation is explicitly identified. Pasted literature summaries are claims the user supplied or the assistant made, not newly verified literature findings. This recovery performed no external literature search. Repository files verify implementation/status; the conversations explain intent. The complete retrieval/coverage ledger is [docs/CHAT_REVIEW_COVERAGE.md](docs/CHAT_REVIEW_COVERAGE.md). Saved message excerpts are repository-relative and therefore portable to the teammate's clone when these documentation files are transferred.

Source keys below resolve to the saved user/assistant discussions. Each JSON preserves thread title, actual turn IDs, returned message bodies and page counts; use the named turn or surrounding chronological items. `external-import-turn-N` is an imported locator, not a native timestamp. Do not confuse imported automatic status/instruction messages with the owner's intentions.

- **S01:** [Summarize the codebase](docs/chat_review/01a204c1-e540-7f63-ac49-a4bace3eb9fc.json), especially turns `01a2052a-0eb5-7703-ba05-6366f99676cd`, `01a20608-e394-7bb0-ba28-ddfae15e3ffa`, `01a20614-d620-7641-b374-b2bb7414398d`, `01a20625-d122-7ad0-bcf3-99d3c6e8b74c`, `01a20660-a693-7f53-b7ee-013cc4bd1116`, and HumanEval discussion beginning `01a20673-cf35-7e00-bcfa-0caede265667`.
- **S02:** [Clarify Dynamic Communication](docs/chat_review/6ac65f67-ebf0-83ea-ab1d-037436d5916c.json), user proposal and feedback questions, turn `f7aaa250-407e-464a-a06f-4f9df69d1d70`; historical earlier proposal differs from S01's later supplied version.
- **S03:** [Prepare for model development](docs/chat_review/01a20aca-c359-7091-a972-3e4dfa2241e0.json), `01a20ae3-db7c-7f12-b28c-23dc40e083e2` and following design/infrastructure discussion.
- **S04:** [Dynamic Communication Topologies](docs/chat_review/6b038aa4-af84-83ea-ad95-69bd85e177cb.json), five returned turns, especially `760087b9-45db-40ee-8b5b-573ca78e2681` and `85acdf2e-0fe3-43da-a185-8b320107e663`.
- **S05:** [Prepare DySCo API comparison](docs/chat_review/01a23447-dd18-73e1-8356-96977bc2d3b0.json), `01a23450-1a44-7c70-ad2d-de6cf4c99f6c`, `01a23498-5a74-7690-8af3-7a7f357cc206`, `01a2349d-ddd6-7123-aec2-05e91f5a4abc` and surrounding discussion.
- **S06:** [Research Evaluation Setup](docs/chat_review/6b0eedf4-4464-83ea-83f9-279b0d5db29e.json), five returned user/assistant exchanges about paper sample sizes and validation exposure. Its pasted 16,145 target is historical and superseded.
- **S07:** [Check prerequisites before modeling](docs/chat_review/01a22f16-06b2-7042-bfe6-f888fe9fd60e.json), model/headroom, deadline, billing and POC discussion.
- **S08:** [Fix HumanEval output formatting](docs/chat_review/01a22fce-f6f4-7440-917a-9b987aa50d5e.json), model-switch and comparison-scope discussion.
- **S09:** [Verify all six integrations](docs/chat_review/01a23432-d8c6-7033-8823-bc1217d4c8c7.json), especially `01a23445-8fd0-7a12-9607-2d0245ae9aa0`.
- **S10:** [Save benchmark comparison baselines](docs/chat_review/01a23298-7e69-7cb0-acf4-7a71b528f074.json), original list and static-sparse correction.
- **S11:** [Plan experimental reasoning modes](docs/chat_review/01a232a3-40dc-70c2-a3b0-ba86bc63c81b.json), explicit answers `01a232a5-49bd-7cc0-a6ae-778f28b893d1`, random-sparse refusal `01a233de-b004-78a3-8ce9-f7590ef9492d`.
- **S12:** [Four agents and context-cost discussion](docs/chat_review/01a256ef-3c37-7890-8b43-e6c6dd15f38e.json), imported turns 1–3; [critical-path discussion](docs/chat_review/01a256ef-3c29-74e3-aec1-2b19c681b69b.json).
- **S13:** [MLP explanation and hypotheses](docs/chat_review/01a25be5-88aa-79e0-b751-0c674f1adf2a.json), imported turns 1–12; [methodological-distinction discussion](docs/chat_review/01a256ef-3c4b-7650-a510-58864ea040f9.json), imported turns 5–7. Long app titles are retained verbatim in the extracts.
- **S14:** [Assess paired-experiment plumbing](docs/chat_review/01a22ee6-3033-7ea2-8ac9-cdf36dad83cf.json); [Revise paired-experiment plan](docs/chat_review/01a22eea-5139-7151-a8fa-519d65f7f910.json); [archived Revive paired experiment plan](docs/chat_review/01a22ee8-2315-73f3-8e4f-932f284f4141.json).
- **S15:** [Plan snapshot save and restore](docs/chat_review/01a20b21-992c-7402-ba6f-384f041f58f4.json), `01a22ed3-a246-7f03-a1af-63c638bc859d` and acceptance `01a22ed3-f96f-7b91-86aa-136f87881a11`.
- **S16:** [Failure-token accounting plan discussion](docs/chat_review/01a22f02-9d5a-7c81-b8c3-845d5b6e3dc9.json); [Plan paired score binding validation](docs/chat_review/01a22f0d-99a0-7801-82b7-75a0fc143512.json).
- **S17:** [Poster evaluation and revisions](docs/chat_review/01a24974-221f-7692-a431-1c1e45024036.json), imported turns 8–17, 49, 64–71; long app title retained in source.
- **S18:** [Six-method verification discussion](docs/chat_review/01a24e89-e0c2-7b81-8af4-9e53151b1424.json), imported turns 1–14; app title retained in source.
- **S19:** [Find remaining 580 benchmark runs](docs/chat_review/01a26764-a705-7ad1-bc72-5382199ae6ff.json), particularly `01a26ad8-9f61-7920-80ea-f34d526d3241`; [Create runtime estimation plan](docs/chat_review/01a26ada-9e14-7843-a4e2-49efe62ecaa3.json).
- **S20:** [Summarize 580-test benchmark results](docs/chat_review/01a27569-a94e-7870-801e-1407ce329c03.json), one-worker request `01a27598-d2ee-7163-b564-15a2bfb81184`, skip `01a277ef-4800-7c61-afcd-eba6d7ea0f7a`, completion `01a27a16-37b7-75d0-916b-25abd05dad8d`.
- **S21:** [Diagnose DySCo performance offline](docs/chat_review/01a27654-6da6-7293-abe4-2fa31ff6643d.json), diagnosis/fix/stop `01a27658-c57b-75a0-9350-d865a7f0ebe8`, final reporting exclusion `01a2765f-f7d0-7911-941d-5320c613815d`.
- **S22:** [Find HumanEval self-consistency runs](docs/chat_review/01a27570-db5e-7fa3-a69d-6d9be4d260f4.json), completion/capsule correction `01a276b9-8dff-7f63-8264-a77d890b2936`; [Compare benchmark methods visually](docs/chat_review/01a27a18-0e25-75b2-b6a6-8d5e6021c954.json) preserves the later stale unsupported label.
- **S23:** [Complete AgentPrune API comparison](docs/chat_review/01a234bf-322e-7d52-aa17-5de1988e7565.json), `01a234cc-f6f7-7b50-8dca-a86db40939c8` through `01a234cf-7014-79e3-a8e2-ef07bc6b877f`.
- **S24:** [Cost, 580 selection and decoding discussion](docs/chat_review/01a25be5-88c6-7463-9c30-a762f2e89c0f.json), imported turns 2–4 and 9–12; app title retained in source.
- **S25:** [TodyComm final readiness and poster scope](docs/chat_review/01a244e8-3334-7491-a5ac-ae0e54fe5b15.json), imported turn 20.
- **S26:** [Find the 580-question benchmark plan](docs/chat_review/01a26fda-b098-7b80-86dd-308e23515b33.json), metric correction `01a27227-5f1a-7ef2-abe0-7db21249519e`.

Repository evidence anchors:

- **E1:** [Experiment protocol](docs/EXPERIMENT_PROTOCOL.md), [sample lock](configs/final_test_sample_580.yaml), [HumanEval v2 lock](configs/humaneval_sources_v2.yaml), [MMLU selector lock](configs/mmlu_test_153.yaml), [arithmetic source lock](configs/arithmetic_sources.yaml).
- **E2:** [Baseline final config](configs/baselines/final_test.yaml), [message routing](src/communication.py), [training](src/training.py), [features](src/features.py); PAPER_HANDOFF.md §6 distinguishes current interfaces from reported MLP studies.
- **E3:** [DySCo diagnosis evidence](research/dysco_offline_diagnosis_20261214/evidence.txt) and [offline correction artifacts](research/dysco_formatting_offline_20261214/). Diagnostic findings are not corrected final-test scores.
- **E4:** [Single-worker requested-scope completion](results/single_worker_timing_recovery_20261214_v2/skip_dysco_handoff/requested_scope_report.json), [measurement guide](docs/single_worker_timing.md).
- **E5:** [Separate HumanEval SC run](results/sc_he_test80_20261214_114930/run/), its `scores/` directory and [contract](configs/baselines/self_consistency_humaneval_v1.yaml). This recovery counted 80 score files and 69 passing functional results without executing programs.

Some E3–E5 evidence is gitignored. Transfer the required artifacts separately or label them unavailable in a clean clone. The source discussion excerpts and this reasoning document should travel together; the teammate does not need live chat access to understand the decisions.

The original proposal attachment from S01 was independently opened during this review and is preserved as [original_proposal.txt](docs/chat_review/original_proposal.txt). Its literature statements remain historical assertions, not newly verified citations.
