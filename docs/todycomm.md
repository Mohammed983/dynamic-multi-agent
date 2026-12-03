# TodyComm reimplementation

December 2 pacing update: use the user's account-specific
[shared API budget](openai_rate_limits.md) and
[machine-readable lock](../configs/openai_rate_limits.json) for fresh preparations:
**500 RPM and 200,000 reserved TPM per instance**, including all its workers.
Seven equally active instances total 3,500 RPM / 1.4M TPM, below the supplied
5,000 RPM / 2M TPM account limits. A blanket five-second floor is not required
by those limits. Faster execution needs both request/token enforcement and a
fresh compatible plan; preserve historical plans, paid outputs and reservations.
The [current experiment protocol](EXPERIMENT_PROTOCOL.md) records the all-six
training and HumanEval adaptation; the December 1 descriptions below remain
historical implementation notes.

Fresh all-six plans now record `todycomm_account_paced_execution_v1`. Its rolling
request/token scheduler replaces the legacy study profile's five-second pacing;
each dispatch records its execution epoch and conservative token reservation.
The model, temperature, output allowance, timeout, task identities, training jobs,
graph/policy rules and hidden-test isolation remain bound independently. Throughput
is also limited by provider latency and the token budget; 500 RPM is a ceiling.

The `prepare-continuation` / `check-continuation` commands prepare and verify a
fresh execution epoch for the interrupted all-six training run. They bind every
existing artifact hash and the entire old journal prefix without rebinding old
episode states or rewriting old hashes. Profile-path relocation is allowed only
after checking the exact versioned profile contents and every source-selected
membership/reference. The original pool file and its hash remain unchanged.

`authorize-continuation` requires separate local operator attestations for funding
and replacement of the **one exact failed request**. Its unknown usage and full
reservation remain in accounting, inside the original training cap; it receives
one additional attempt allowance. Known outputs are replayed, not regenerated.
`run-continuation` checks assets and the expiring receipt before provider creation.
Any new failed or ambiguous request stops execution again. This disposition is
not an automatic retry policy or a declaration that the old request was free.

Continuation v2 appends later registrations under `execution_epochs/` while
retaining the first `continuation.json`. Each epoch verifies its predecessor's
frozen sources, authorization and paid journal prefix. Its receipt lists every
retained unknown charge; only the newly failed, outstanding request receives a
replacement allowance. No known response can be regenerated through this path.
The shared ledger is fully validated on load, then updated incrementally in
memory after each durable event. Cache/replay equality is regression-tested,
including retries, unknown usage, cached-token prices and invalid transitions.

Each v2 plan names a `stop_after_call` control file beside its plan directory.
Creating that file, or sending SIGINT/SIGTERM to its Python process, requests a
stop after the current dispatched call is committed. Rate waits check for a stop
before creating another reservation. An intentional resume removes this control
file and uses the same valid plan/receipt; it does not reset calls or charges.
New unknown usage still requires inspection and a fresh bounded execution epoch.

December 1 update: the original schema-1 offline foundation below is retained.
A separate guarded schema-2 training/live workflow, audited real local encoder,
versioned clean profile, recovery, authorization and reporting are documented in
[the controlled workflow guide](todycomm_live_controlled_v1.md). No task-trained
checkpoint, paid rollout, or benchmark result has been produced. Model-download
approval does not authorize OpenAI inference.

The original integration implements the offline, paper-based portion of the [implementation plan](todycomm_implementation_plan.md). It does **not** provide official-code reproduction or a trained benchmark result. No official author repository/commit or released trained policy was verified during research. The original offline profile still disables dispatch and training. The new workflow requires independently validated real assets and authorization. HumanEval remains unsupported.

Implemented components:

- Recurrent feature projector, GRU cell, and scalar-potential head, with weights-only, checksum-bound checkpoint loading. Fixture weights require explicit opt-in and cannot masquerade as a trained checkpoint.
- Own/neighbor/difference features from completed public outputs, with an injected encoder and explicit feature/encoder identities.
- Mean-minus-tau screening, product-ranked directed edges, masks, per-node degree limits, cycle prevention, and deterministic topological scheduling.
- Same-round parent messages, independent first-round generation, four-round default horizon, retained inactive outputs, and an extra recurrent update for screened weighted voting.
- A method-owned durable journal with conservative reservations, exact synthetic token/cost accounting, refusal/truncation handling, failure stops, hash-chain verification, and exclusive writers. Committed responses survive failures; existing journals cannot trigger automatic generation replay.
- Read-only binding to the exact frozen 282-question cohort, independent verification of the public task projection, offline inspection/scoring/reporting, and a scripted end-to-end routing oracle.

These modules are under `src/methods/todycomm/`. They do not alter the legacy runner, controllers, prompts, snapshots, evaluators, POC configurations, or paired-intervention workflow. Concurrent work has begun adding shared method protocols/ledgers elsewhere in the repository. Those interfaces are not stable inputs to this implementation yet; TodyComm keeps the proposed contracts method-scoped, with a separate journal schema. Promotion to shared infrastructure requires reconciliation and migration tests; do not read this journal as another method's journal or as historical POC evidence.

## Offline commands

Run from the repository root using the existing virtual environment. None of these commands reads credentials, initializes an API client, downloads models, trains on benchmark data, or makes inference API calls.

Prepare a fresh, blocked-for-live method plan using the existing frozen cohort:

```sh
.venv/bin/python -m experiments.todycomm prepare --output results/todycomm/offline_v1/plan
.venv/bin/python -m experiments.todycomm check --plan results/todycomm/offline_v1/plan
```

The cohort is the existing `results/gpt4o_mini_poc_v1/plan`, not newly sampled data. Source checkouts without these local historical artifacts must supply the exact frozen cohort with `--cohort`; preparation stops if it is unavailable or differs. The manifest is written last. A partial/existing plan directory is never reused. Changes to TodyComm executable sources require a new plan; historical hashes are not rewritten.

Run the hand-authored three-agent chain fixture:

```sh
.venv/bin/python -m experiments.todycomm fixture --output results/todycomm/chain_v1
.venv/bin/python -m experiments.todycomm inspect results/todycomm/chain_v1
.venv/bin/python -m experiments.todycomm report results/todycomm/chain_v1
```

Expected oracle outcome: six simulated backend calls, final answer B, 60 synthetic input tokens, 30 synthetic output tokens, 24 cached input tokens, and 25,200 nano-USD at the fixture's pricing assumptions. Actual physical API calls are zero. These outputs, embeddings, and potentials are scripted; the dollar amount is a synthetic pricing estimate. This fixture tests routing/accounting, not learned-policy performance or official parity.

The fixture checks that the round-2 chain `0 -> 1 -> 2` delivers node 1's newly generated response to node 2, with no implicit broadcast of node 0's response to node 2. A different oracle destination must be fresh. Re-running against an existing journal refuses to regenerate answers. `writer.lock` is never automatically deleted as stale; inspect the PID/process before manual recovery.

Offline score interface for a **plan-bound** diagnostic run:

```sh
.venv/bin/python -m experiments.todycomm score --plan results/todycomm/offline_v1/plan --output results/todycomm/plan_bound_diagnostic
```

Generic fixture runs intentionally have a different identity and cannot be presented as cohort scores. Scoring operates only on committed final predictions, uses the existing numeric/option evaluators, and never generates an answer. Reports mark simulated diagnostic scoring as non-benchmark evidence. Missing items retain incomplete-cohort correctness bounds; HumanEval is unsupported. There is no full-cohort simulated run command that fabricates benchmark results.

`python -m experiments.todycomm run` without a live plan, authorization receipt and output root exits with the outstanding blockers before credentials/client construction. The original offline runtime still rejects any backend whose `simulated` flag is not explicitly true. A simulated flag is an application contract for trusted test adapters, not a security sandbox around arbitrary third-party Python code.

## Explicit conventions and evidence

Core mechanisms follow [paper v2](https://arxiv.org/html/2602.03688v2), §3, §§4.2–4.3, Algorithms 1–4 and Appendix G. Weighted softmax voting uses the more explicit description in [v1 §4.2.2](https://arxiv.org/html/2602.03688v1). No upstream source-file parity is claimed.

The controlled profile freezes these previously underspecified choices:

- `tau=0.1`, in/out degree budgets 2, six agents, four rounds. Tau/budgets are our configuration choices, not verified author defaults. Screening uses strict `>` with no added comparison epsilon.
- Candidate ties sort by descending pair product, descending sender potential, then integer sender/receiver IDs. Reverse edges can be admitted after the preferred direction is excluded by a degree budget, provided they do not form a cycle. Topological ties use integer IDs.
- Screened-out agents retain their last output, with its actual source round; they receive no new messages and make no call. Their recurrent features/states are still updated at each policy step, allowing later re-entry. Historical neighbor edges refer only to outputs generated in that completed round.
- First hidden states are zeros. The network is `Linear -> ReLU -> GRUCell -> Linear -> ReLU -> Linear -> Sigmoid`. Hidden dimension defaults to 128. This exact architecture is a reimplementation choice, not a verified 250K–270K-parameter official architecture.
- Analysis text is the output prefix before the last `####` marker. Embeddings are L2-normalized; zero vectors remain zero. Choice solutions are A–D/A–E one-hot vectors; unknown solutions are zeros. Numeric solutions are embeddings of `Solution: <normalized number>`, an explicit numeric adaptation.
- Feature order is own solution, own analysis, neighbor solution, neighbor analysis, then the nine named scalars in `features.SCALARS`. The dimension is `2*solution_dim + 2*embedding_dim + 9`. Neighbor means use previous potentials normalized over incoming neighbors; all-zero weights use a uniform mean. Dispersion is weighted squared Euclidean deviation. Persistence/agreement use cosine; differences use Euclidean norm. Missing neighborhoods have zero summaries and zero neighborhood/difference scalars.
- Prompts contain public question, role, previous own output, and only selected current-round parents with their roles. Generic role instructions and prompt wording are adaptations. No global consensus/query embedding/reference/score/attack label is added to features.
- Final weights are softmaxed over all screened agents, including invalid-answer abstainers. Valid answers accumulate these weights. Exact weighted ties abstain; all-invalid outputs abstain. Refused and non-`stop` completions have no parsed answer. No extra judge or synthesis call is made.
- The isolated training primitive returns log probability under the executed-action marginal `epsilon + (1-2*epsilon)*c` after Bernoulli exploration flips. This documents a correction relative to ambiguous v1 notation; it is not an official optimizer, benchmark trainer, or claim about released training behavior.

Configuration and manifests identify the implementation as `paper_reimplementation`, semantics `todycomm_controlled_v1`, feature schema `todycomm_self_neighbor_difference_cosine_v1`, and prompt version `todycomm_public_same_round_v1`. Altering these conventions requires a new semantic/schema/profile identity rather than silently changing old results.

## Checkpoints, recovery, and remaining gates

`PotentialNetwork` and `RecurrentPolicy` can be exercised offline with injected, finite feature tensors. `load_checkpoint` requires a manifest beside its weights file, checksum, feature/encoder identities, exact dimensions, provenance, and a finite strict state dictionary. It uses `torch.load(..., weights_only=True)`. Declared training provenance is an assertion for review, not independent proof of author ownership or dataset exclusion. No trained checkpoint is included, and the constructor's random weights are fixtures only.

Encoders are injected objects exposing `dimension`, `identity`, and `encode(texts)`. The included `VectorEncoder` accepts explicit fixture vectors only; missing text is an error. The new `encoder.MiniLMEncoder` separately supplies the pinned real local encoder with audited file/package hashes and numeric regressions. It never downloads or falls back to fixture vectors. See the controlled workflow guide for its frozen prefix preprocessing.

Schema-1 journals distinguish known synthetic charges from unresolved maximum reservations. Unknown usage, incorrect model identity, usage bounds, and ambiguous dispatches stop dependent work. An answer committed before scoring failure can be inspected/scored again without generating it again. Exact continuation is supplied only by the new schema-2 workflow; neither old synchronous snapshots nor schema-1 journals are accepted there. Retain evidence and prior charges rather than deleting a journal to obtain a better answer.

The new controlled workflow implements the encoder, source audits, training mechanism, shared-ledger adapters, staged provider path and recovery. Remaining acceptance gates are actual task-trained checkpoints, approved training memberships/jobs/funding, verified current access/rates/funds, bounded smoke and separately reviewed later inference. HumanEval and an adversarial profile need separately labeled adaptations. Official ownership/commit/config/checkpoint and parity fixtures remain unresolved; this is not a completed faithful reproduction or a trained comparison result.

## Verification

The tests use a network-denial fixture and no credentials:

```sh
.venv/bin/python -m pytest tests/test_todycomm.py -q --basetemp=.pytest_tmp_todycomm
```

They cover hand-calculated graph and feature values; strict thresholds; degree/mask/cycle invariants; weighted-vote/majority disagreement; same-round routing; inactive-node retention/re-entry; public-field rejection and non-neighbor invariance; recurrent-state reset and checkpoint tamper/dimension guards; exploration marginal gradients; unknown/failed/mismatched usage; cap exhaustion before dispatch; truncation and prompt bounds; exclusive locks; corrupt/ambiguous journals; original cohort binding; and no-key offline CLI/report behavior. Broader legacy regression results are recorded in the implementation handoff rather than treated as permanent claims in this document.
