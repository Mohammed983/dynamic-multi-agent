# G-Designer remaining work

Status: December 2, 2026. Unchecked items are future work. See
[the integration guide](g_designer.md) and
[the original implementation plan](g_designer_implementation_plan.md).

## Target and current implementation

Run the controlled released-code GCN adaptation with the same API model used
earlier: `gpt-4o-mini-2024-07-18`, temperature 1, 2,048 output tokens, 60-second
timeout and five-second minimum pacing. Evaluation plans inherit these settings
from the original cohort; trained-checkpoint model validation uses the shared
`src/openai_client.py::MODEL` constant.

The deterministic released GCN, current-round DAG execution, temporal memory,
final decision agent, parity harness, programmatic training, checkpoint export,
isolated-tool worker and evaluation lifecycle exist. The local encoder/tool deployment is now pinned and verified. Six validated real trained checkpoints and the scored original 12-question smoke are now available. The remaining 270 questions await separate authorization.

## Required work, in dependency order

- [x] Retain and audit the pinned official source checkout. Run numerical
  graph/sampling/update and role-message parity using isolated reference
  dependencies. Distinguish the parity track from the controlled execution track.
- [x] Provision the exact local MiniLM encoder snapshot, full revision and file
  checksums in an isolated resolved environment; verify local-only encoding.
- [x] Build and verify `containers/g_designer_tools/Dockerfile` using an
  immutable compatible base image and worker source hash. Record image ID and
  Docker context; test arithmetic code/public-example success, failure, timeout
  and resource bounds. Verify the separate hidden-test HumanEval evaluator.
- [x] Prepare disjoint local training selections for each required benchmark
  using the implemented 40/80-query preparation and leakage audit. Freeze train
  manifests, reward evaluator, policy, initial weights and all local assets.
- [x] Add a reviewed, executable training-launch entry point around the existing
  programmatic `training.fit`: explicit backend construction, phase budget,
  training-specific authorization, initial/checkpoint selection, resume and
  export. Evaluation receipts must never authorize training requests. Test this
  orchestration before relying on it for funded training.
- [x] Verify exact-model account access, rates and funds, then separately
  authorize and run real training. Preserve optimizer/RNG state, requests,
  rewards, membership, tool results and cost evidence. Export actual trained
  artifacts; random initialization cannot satisfy the evaluation loader.
- [x] Verify interruption/replay produces identical accepted updates without
  duplicate generation. Validate checkpoint model, source, encoder, tool and
  train/evaluation exclusion evidence through the production loader.
- [x] Prepare a fresh controlled evaluation plan with checkpoint, encoder and
  tool image/context supplied. It must have no unresolved execution blockers and
  retain the original 282 IDs and 12 smoke keys. Historical hashes stay unchanged.
- [x] With separate evaluation authorization, run only original smoke (156
  nominal calls by default). Inspect current/previous-round routing, tool
  feedback, final numeric/choice/code formats, usage, timing and failure stops.
  Score offline and verify completed resume makes no additional paid calls.
- [ ] Review smoke before authorizing remaining evaluation (3,666 nominal calls
  for the default full study before reuse). Report coverage, invalid outcomes,
  per-benchmark paired results, training and evaluation costs separately.

## Implemented local evidence

- `artifacts/g_designer/source_audit.json` and `parity.json`: pinned retained
  checkout, numerical graph/sampling/update parity and three native-domain
  byte-identical role/decision message comparisons; no provider calls.
- `configs/g_designer/assets.lock.json` and `requirements-encoder.lock`: full
  MiniLM revision/file inventory, isolated resolved encoder packages, immutable
  compatible tool base/image IDs and Docker context. Local-only 384-dimensional
  encoding and `pip check` passed in `encoder-env`.
- `artifacts/g_designer/tools_verification_v2.json`: real arithmetic/public-example
  success/failure, candidate/hard timeout, CPU/memory/PID/output bounds,
  unprivileged/read-only/networkless execution, and separate hidden-evaluator
  success/failure.
- `artifacts/g_designer/preparation_20261201_222902/`: 40 unique training queries
  per benchmark, v2 HumanEval membership, cohort exclusion, frozen initial
  tensors/RNG and per-benchmark proposed launch plans. Default proposals reserve
  520 calls and $10.463232 each; they grant no spending authority. Earlier proposals were invalidated by concurrent source edits and preserved.
  The six refreshed proposals passed checks together; `proposal_index.json`
  records their paths and source identity. Recheck before authorization and
  reprepare into new directories after further source changes; do not rewrite
  hashes.
- `prepare-training-launch`, `check-training-launch`, `authorize-training`,
  `train`, `inspect-training`, and `retry-training-tool`: explicit provider
  construction after training-only receipt validation, phase budget/call/deadline
  enforcement, initialization selection, replay and staged checkpoint export.
- Focused suite: **29 passed**, including receipt separation/expiry/budget,
  provider construction gates, accepted-update interruption and exact Adam/model
  replay, end-to-end scripted launch/export, and completed resume with zero new
  provider construction/calls. This is local fixture evidence, not a real policy.

## Completed live evidence (December 2, 2026)

`results/g_designer_live_smoke_index.json` points to the retained frozen runtime,
six domain-specific trained checkpoints, phase receipts/journals, replay audits,
scored smoke and remaining-cost estimate. The production loader validates all
six artifacts against model, source, local encoder/tool identities and exclusions.
Each checkpoint contains 40 real training episodes and 10 accepted updates.
The first MMLU attempt stopped on degenerate logits; its journal and $0.10591545
cost remain preserved. Fresh MMLU and HumanEval training used learning rate
0.01 under `configs/g_designer/training_recipe_v2.json`; the other four used 0.1.

All original 12 smoke questions were scored: 9 correct, 0 invalid under existing
scorers, 156 returned API requests and no failed/uncertain dispatches. Graph,
current/previous-round routing, prompts and outputs replay identically. Actual
training replay preserves model, Adam and RNG state; completed training and smoke
resumes add zero calls. These are controlled released-code adaptation results,
not evidence of improvement over baselines or paper-faithful reproduction.

Training API usage cost was $0.89754975 including the failed attempt; smoke cost
was $0.04007055. The remaining 270 estimate is $0.9113841, using each benchmark's
two smoke costs and its remaining membership. The observed min/max extrapolation
is $0.8404416–$0.9823266, a planning scenario rather than a confidence interval.
The full-context uncached ceiling is $70.626816 for 3,510 nominal calls.
These amounts use returned token usage and frozen published rates, not an invoice;
local compute is unmeasured. No remaining-cohort requests were made or authorized.

## Separate reproduction work

- [ ] Resolve the unavailable paper VGAE/virtual-node/refinement design and
  solver discrepancies before claiming paper-faithful reproduction. Current
  deterministic GCN parity and benchmark extensions support a labeled
  released-code adaptation, not published-result equivalence.

## Verification and completion evidence

Run `.venv/bin/python -m pytest -q tests/test_g_designer.py`; use
`python -m experiments.g_designer --help` for existing lifecycle commands.
Add training-launch authorization/budget/recovery tests with its implementation.

API readiness requires the verified real training artifact and local encoder/tool
deployment, plus scored real smoke with known accounting and no-duplicate resume.
Training preparation alone does not fit a policy or establish readiness.
