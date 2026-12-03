# AgentPrune remaining work

Status: December 2, 2026. The authorized pruned-only 282-question run is complete. Unchecked steps are future work. See
[the integration guide](agentprune.md) and
[the original implementation plan](agentprune_implementation_plan.md).

## Target and current implementation

Run `controlled_no_tools_flattened_v1` on the original **282 validation questions
as a pruned-only smoke run**. The user removed the dense comparison from the
current scope; this is development evidence before eventual final comparison
against the user's method. `configs/agentprune.yaml` binds this decision with
`study_purpose: validation_smoke` and `evaluation_arms: [pruned]`. Match the earlier model/settings:
`gpt-4o-mini-2024-07-18`, temperature 1, 2,048 output tokens, 60-second timeout
and five-second minimum pacing. `Config.model` and its validation now use
`src/openai_client.py::MODEL`, the same constant as the earlier OpenAI adapter.

Released sampling/pruning mechanisms, held-out setup, six task adapters, durable
accounting, recovery and offline scoring exist. No separate pretrained policy or
sentence encoder is required; real setup learns the masks. Source-oracle and
synthetic setup/evaluation tests do not establish real trained-mask quality.

## Work required for the pruned-only validation smoke

- [x] Re-run focused tests and the pinned 108-case source oracle, explicitly
  supplying the reviewed official checkout when required. Record an optional
  oracle skip rather than presenting it as a parity pass.
- [x] Prepare a fresh study after source changes. Verify the original 282
  evaluation items, 12 smoke items and 30 setup items, full disjointness audits,
  evaluator identity, source hashes and explicit sampled/retained policy.
- [x] Verify the existing isolated HumanEval evaluator before either setup or
  evaluation stages containing code. Hidden tests must remain offline, and
  training rewards must use only the permitted setup task evaluations.
- [x] Review exact-model access, current rates, funds and setup/evaluation
  ceilings. Defaults allow 3,040 setup calls and up to 3,422 logical evaluation
  calls for the pruned arm; conservative prompt reservations may exhaust a budget
  earlier. A configured ceiling is not a completion-cost estimate.
- [x] With training/setup funding authorization, supply `OPENAI_API_KEY` through
  the environment and run real setup. Preserve learned logits/masks, optimizer
  state, source identity, setup membership, all attempts and measured usage.
- [x] Verify learned-bank reload and replay use identical state and never
  regenerate committed setup calls. Confirm fixture-trained banks cannot enter
  live evaluation. Dense execution remains outside this study scope.
- [x] Authorize and run the initial 12-item pruned checkpoint (up to 152
  logical generation requests), then score/review it before the remaining 270. Inspect
  delivered spatial/temporal messages, final aggregation, answer formats,
  functional scoring, measured usage and actual setup/evaluation expenditure.
- [x] Score the pruned checkpoint offline, check no-new-generation completed
  resume, and review coverage/invalid outputs before remaining-stage authorization. Reuse successful smoke outcomes without regenerating them.
- [x] Complete the 282-item pruned-only run and produce per-benchmark correctness,
  completion bounds, calls, tokens, message bytes, optimizer time, setup-inclusive
  and evaluation-only costs. No paired outcomes, pruning-savings or break-even
  claims are required; message bytes are not billed tokens.

## Separate reproduction work

- [ ] Resolve the unreleased low-rank objective and unavailable exact prompt/tool
  profiles before claiming paper reproduction. Current parity covers released
  sampling/pruning/optimization components, while three arithmetic adapters and
  flattened no-tools prompts remain controlled adaptations.
- [ ] Reconcile method-owned backend/ledger wrappers with shared interfaces only
  if needed for common orchestration; preserve journal/schema boundaries and
  add migration regressions rather than treating different journals as equivalent.

## Verification and completion evidence

Completed live study: `results/agentprune/pruned_validation_smoke_282_live_v1/`,
identity `23d73a4cdb6e2343768b70a287b0c0ad4b769d929469ef034df77f907a2d6219`.
The user explicitly approved $5 total, split into $2 setup and $3 evaluation.
Real setup on 30 disjoint questions produced six learned banks in 3,040 calls;
all 282 pruned evaluation outputs were committed and scored in 3,422 calls.
Measured costs: **$0.8186064 setup + $0.88175805 evaluation = $1.70036445 total**.
Every call has known usage; no failed calls, recovery attempts or held charges.

`setup_resume_verified.json` confirms learned-bank identity and completed-setup
replay without new generation. `smoke_review.json` records review of all 12 initial
items before continuing; `remaining_resume_verified.json` confirms no new calls
on completed remaining-stage replay. `completion_verified.json` binds the journal,
final report, bank identity and all 32 isolated HumanEval scores. Offline rescore
created no new scores. No answers were repaired or regenerated.

Per-benchmark correctness, including invalids as false: GSM8K 47/50; AQUA-RAT 38/50;
Multi-Arith 49/50; SVAMP 48/50; MMLU 32/50; HumanEval 29/32. Eleven final choice-format
invalids remain in the results: nine AQUA-RAT and two MMLU. These are historical
validation results, not final-test evidence or a pruning-versus-dense comparison.

The completed run retains five-second pacing. The user's later rate-limit
instruction is saved in [the shared rate policy](openai_rate_limits.md), with
machine-readable seven-instance budgets in `configs/openai_rate_limits.json`.
Future scheduling changes require fresh plans; no completed plan hashes changed.

Earlier offline readiness evidence (before this completed live run):

Current pruned-only plan: `results/agentprune/pruned_validation_smoke_282_v1/`,
identity `caaefd391cfe33b09390824e515b91ccd584bf9cd4f072dfc87b2e51d005c509`.
It freezes all original 282 evaluation questions, 12 initial checkpoint items,
30 setup items, `validation_smoke` purpose and only the `pruned` arm.
The source oracle passed all 108 cases. The updated focused suite passed
**28 tests**, including pruned-only execution, scoring, remaining-stage reuse,
no-new-generation resume and rejection of dense execution/authorization.
The existing $20 total / $10 setup / $10 evaluation caps are proposed ceilings,
not funding approval or completion estimates. `OPENAI_API_KEY` was absent from
the process environment; no credential was read from files or printed. No paid
generation has started. Earlier studies below are historical evidence and were
preserved with their original hashes.

December 1 implementation adds `preflight`, active-v2 HumanEval setup membership
enforcement, five-second minimum pacing enforcement, validation of every learned
graph before evaluation dispatch, report timing per benchmark, and suppression
of fixture savings/break-even conclusions. Private evaluator tasks are restricted
to selected setup/evaluation membership. Historical evaluation IDs are preserved;
new setup never uses the thirty former HumanEval training tasks now held for testing.

Fresh local study: `results/agentprune/controlled_readiness_20261201_v2/`.
Its identity is
`1a3d85fd896ad6dcf30907ca0e268cd3afc9d5e02c09bca1bfe1a75ee1438944`.
`preflight.json` records 282 evaluation items, 12 original smoke items, 30 setup
items, source verification, setup overlap audits and the explicit sampled policy.
The pinned 108-case oracle passed with `/tmp/agentprune-research/upstream`.
The existing pinned HumanEval image passed public synthetic correct/incorrect
probes in `colima-humaneval`, with statuses `passed` and `assertion_failure`.
This is evaluator verification, not task accuracy or trained-mask evidence.
The earlier `controlled_readiness_20261201_v1/` is preserved; its diagnostic
probe used an incomplete scaffold and is superseded by v2, not rewritten.

Final regression command:

```sh
AGENTPRUNE_REFERENCE_ROOT=/tmp/agentprune-research/upstream .venv/bin/python -m pytest -q tests/test_agentprune.py tests/test_humaneval.py --basetemp=/tmp/agentprune-final-v2-20261201
```

Result: **63 passed**, including 24 AgentPrune tests and the optional oracle.
Recovery/reload/dense-arm evidence remains synthetic. No live setup bank,
live smoke scores, account-access check, funds confirmation or paid inference
was produced. The default call bounds were verified as 3,040 setup,
304 both-arm smoke and 6,844 both-arm evaluation calls.

Public [model pricing](https://developers.openai.com/api/docs/models/gpt-4o-mini)
was reviewed on December 1: $0.15 input, $0.075 cached input and $0.60 output
per million tokens, matching the frozen ledger rates. The
[deprecation notice](https://developers.openai.com/api/docs/deprecations)
lists January 14, 2027 shutdown for the exact snapshot. Public documentation
does not establish this account's access or available funds. Confirm these again
before authorization; the frozen $20/$10/$10 ceilings are not completion estimates.

Run `.venv/bin/python -m pytest -q tests/test_agentprune.py`; supply
`AGENTPRUNE_REFERENCE_ROOT` for the optional source oracle. Use
`python -m experiments.agentprune --help` for lifecycle commands.

Pruned-only readiness requires real setup artifacts and scored live smoke for the
pruned arm with known accounting and verified recovery. Eventual final comparison
against the user's method requires a separate compatible final-cohort plan; no gain or savings is
established by fixture output. Never update old plan hashes to bypass drift checks.
