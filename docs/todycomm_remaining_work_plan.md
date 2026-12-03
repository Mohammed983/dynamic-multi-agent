# TodyComm remaining work

Status: December 1, 2026. The original offline foundation is retained. A new
guarded training/live workflow is implemented and has passed keyless validation.
The user approved $100 for prerequisite controller training and $5 for the later
original-12 evaluation smoke; the remaining 270 questions are not authorized.
Real training is now running in a frozen source/environment capsule. Completed
trained heads and smoke results are not yet claimed. See
[the controlled workflow guide](todycomm_live_controlled_v1.md),
[the integration guide](todycomm.md) and
[the original implementation plan](todycomm_implementation_plan.md).

## Target and current implementation

Complete an honestly labeled controlled adaptation that can run through the same
OpenAI API model as the earlier experiment: `gpt-4o-mini-2024-07-18`, temperature
1, 2,048 output tokens, 60-second timeout and five-second minimum pacing.
`configs/todycomm/controlled_offline.yaml` already matches those values and
validates its model against the shared POC model.

Graph construction, recurrent potential policy, feature primitives, voting,
checkpoint validation, synthetic fixtures and method-owned accounting exist.
Bare `run` and the original runtime remain blocked for live use. The separate
schema-2 workflow requires a fresh plan, verified assets and an expiring receipt.
The pinned real local encoder is supplied; no task-trained checkpoint has been
produced. Merely setting `live_enabled: true` cannot complete this integration.

## Required implementation work, in dependency order

- [x] Define a versioned live controlled profile and an explicit benchmark
  support matrix. Retain the existing offline profile and its fixtures. Resolve
  feature dimensions, normalization, recurrent-state semantics and policy
  selection rules before generating training artifacts.
- [x] Supply a pinned real sentence-encoder adapter with local-only loading,
  audited artifact hashes, resolved packages and numeric regression fixtures.
  Do not substitute fixture vectors or random weights for a real encoder.
- [x] Obtain an auditable compatible trained policy, or implement a complete
  benchmark-training workflow around the existing primitives: frozen disjoint
  train/development pools, rollout/reward collection, optimizer, deterministic
  recovery and checkpoint export. Record model/encoder identities and training
  membership. Do not tune on the frozen evaluation cohort. The implemented path
  is collection/optimization/selection/export; only synthetic optimizer evidence
  exists so far. Actual benchmark training remains a separate paid gate below.
- [x] Reconcile the method-owned task/backend/journal contracts with shared
  interfaces, documenting any retained differences and journal migration
  boundaries. Add schema compatibility tests before reusing shared execution.
- [x] Implement a real OpenAI backend path with exact-model checking, pacing,
  bounded prompts, refusal/truncation handling, measured/cached usage and durable
  reservations. Preserve explicit stops on unknown usage and ambiguous dispatch.
- [x] Add immutable live plans, stage-specific budgets and expiring authorization
  receipts. Validate all assets before loading credentials or constructing a
  provider. Implement a bounded original-smoke stage and a separately reviewed
  remaining stage; remove live blockers only when their requirements are met.
- [x] Implement exact episode continuation: persist hidden states, retained
  inactive outputs, graph/action samples, encoder identity and committed calls.
  Prove interruption/resume cannot regenerate paid outputs or reset expenditure.
  Mocked dispatch/recovery evidence is covered; the actual live smoke proof is
  still required below.
- [x] Add real-run offline scoring/reporting with supported denominators,
  invalid/incomplete outcomes, training/setup costs and provider usage separated
  from synthetic fixture accounting.
- [x] If all six benchmarks are required, implement a separately labeled
  HumanEval adaptation using public inputs and the isolated evaluator. It is
  implemented as an explicit code-schema component with candidate selection,
  isolated committed-output scoring and recovery tests. The original v1 launch
  profile still excludes HumanEval; no existing plan is relabeled as all-six.
- [x] Implement separately versioned all-six training and original 12-question
  smoke preparation, including the code optimizer/reward path and a planned
  committed-response interruption probe. V1 plans remain unchanged.
- [ ] Supply actual audited trained heads and complete real original-12 smoke
  before proposing remaining-270 authorization.
- [ ] Implement the adversarial profile only if that profile is part of the
  intended comparison; do not claim it from clean-profile tests.

## Validation and execution gates

The active run is indexed by `results/todycomm/latest_all_six_preparation.json`.
`active_training_supervision.json` under that preparation root records the live
process/session and latest accounting observation. Use the frozen runtime and
the exact plan/root for recovery; do not resume it with edited working-copy code.
The first three completed training episodes passed an exact public-prompt and
same-round-routing audit over 44 provider calls. This is early execution evidence,
not a completed optimizer run or evidence of controller benefit.

Checked implementation entries above describe keyless functionality, not a live
acceptance result, approved training population, or evidence of controller benefit.

- [x] Freeze fitting/internal-development memberships and optimizer jobs. The
  v2 locks select 192 fitting and 48 development questions, exclude all 282
  evaluation questions, and restrict HumanEval to eligible active v2 train IDs.
- [ ] Review the prepared attempt/cost bounds and separately authorize funded
  rollout collection. Current proposed spending caps are not authorizations.
- [ ] Train and audit compatible heads using real provider outputs; fixture
  optimizer runs cannot satisfy this gate.

- [x] Extend `tests/test_todycomm.py` with mocked SDK transport, trained-artifact
  rejection, train/evaluation exclusion, live authorization, known/unknown
  failures, complete episode recovery and supported benchmark scoring tests.
  Retain its network-denial coverage for offline commands.
- [x] Complete a keyless prepare/check/fixture/report regression; ensure old
  synthetic journals cannot be accepted as live benchmark evidence.
- [ ] Verify model access, current rates and funds. Only after the implementation
  gates and funding authorization, prepare a fresh plan and run bounded live
  smoke with `OPENAI_API_KEY`; inspect, score and verify no-duplicate resume.
- [ ] Review smoke before authorizing the remaining cohort and publish
  per-benchmark comparison reports with checkpoint and accounting provenance.

Run `.venv/bin/python -m pytest -q tests/test_todycomm.py` for the current offline
suite. Use `python -m experiments.todycomm --help` to inspect current commands.
Official ownership/commit/prompt/config parity remains a separate research task;
if unavailable, results must retain the controlled-reimplementation label.

Validation recorded locally: 41 TodyComm tests passed; 114 additional related
POC, DyTopo execution, arithmetic and MMLU regression tests passed. These checks
made no paid calls and do not satisfy the remaining live execution gates.
