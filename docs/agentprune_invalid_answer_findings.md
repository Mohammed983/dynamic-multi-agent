# AgentPrune answer-format inspection findings

Completed offline inspection and implementation: December 2, 2026. This executes
the offline portions of [the inspection plan](agentprune_invalid_answer_inspection_plan.md).
No paid calls, answer regeneration, score replacement or learned-bank updates occurred.

## Evidence and cause

The original study is `results/agentprune/pruned_validation_smoke_282_live_v1/`,
identity `23d73a4cdb6e2343768b70a287b0c0ad4b769d929469ef034df77f907a2d6219`.
All 830 original files remain byte-identical. Its source identity was verified
before edits and a matching source snapshot preserved under
`results/agentprune/invalid_answer_inspection_v1/source_snapshot/`.
The audit script is `results/agentprune/invalid_answer_inspection_v1/audit_answers.py`.

All 11 invalid final answers finished normally with `finish_reason: stop`, no
refusal, known usage and no infrastructure issue. The original option extractor
rejects trailing Markdown or text after a choice. Four outputs had bold wrappers,
five had parenthetical suffixes, and two had both. The original prompt requested
`ANSWER: X` but did not explicitly forbid those additions.

All 11 final prompts, worker prompt hashes and committed final answers were
verified against their journal bindings. Cosmetic terminal forms also appear
among the final-round proposals in nine cases; this is evidence of possible
format propagation, not proof of causation. In two cases aggregation introduced
cosmetic formatting despite plain final-round proposal endings.

AQUA-RAT `validation:229` also contains the Markdown heading
`#### Eventually Reach December 19:`. The legacy extractor prioritizes any `####`
over `ANSWER:`, creating a second failure mechanism. The new choice parser does
not treat an unrelated numerical/heading marker as the final option declaration.

## Case findings

Question suffixes below identify the exact full keys in `output_only_inventory.json`.
Agreement was checked only after recording the reference-blind contract decision.
Reference agreement does not certify the quality of all surrounding reasoning.

- AQUA-RAT `62`: bold wrapper; aggregation introduced cosmetic formatting;
  explicit A agrees with the reference.
- AQUA-RAT `70`: parenthetical suffix; explicit A disagrees with the reference.
  Parsing the letter does not fix the answer's correctness.
- AQUA-RAT `98`: parenthetical arithmetic expression `25*pi`; explicit B
  disagrees with the reference. The multiplication symbol is annotation text,
  not Markdown to strip or a calculation to evaluate.
- AQUA-RAT `139`: bold wrapper plus annotation; explicit D agrees with the
  reference. Repetitive surrounding prose remains a reasoning-quality concern.
- AQUA-RAT `152`: bold wrapper; explicit B agrees with the reference.
- AQUA-RAT `175`: parenthetical suffix; explicit B agrees with the reference.
- AQUA-RAT `184`: bold wrapper introduced by aggregation; explicit D agrees with
  the reference. Its "closest answer" justification is not validated by parsing.
- AQUA-RAT `229`: bold wrapper, annotation and earlier `####` heading;
  explicit D disagrees with the reference. Reasoning/correctness remains wrong.
- AQUA-RAT `235`: parenthetical suffix; explicit C agrees with the reference.
- MMLU `920`: bold wrapper; explicit A agrees with the reference.
- MMLU `1343`: parenthetical description; explicit D agrees with the reference.

Thus all 11 contain recoverable explicit letters, but only eight agree with the
references. Three remain incorrect after cosmetic extraction. None is an
infrastructure failure or an invitation to generate a replacement answer.

## Implemented prospective contract

The decision was recorded before label comparison in `answer_contract_decision.json`.
Its SHA-256 is `599e959e822d007d9e116d088199c2f802d8969ba79d8520ecf03605da5cdc4c`.
The durable lock is [configs/agentprune_answer_contract_v2.json](../configs/agentprune_answer_contract_v2.json).

`explicit_choice_v2` is local to AgentPrune. The shared extractor and every other
method's behavior are unchanged. Its option prompts explicitly require exactly
one plain final `ANSWER: X` line without Markdown, annotation or punctuation, and
instruct workers/aggregation not to echo peer answer markers into reasoning.
The prompt version is `controlled_no_tools_flattened_choice_v2`.

The parser accepts one explicit terminal choice, optionally wrapped in balanced
bold Markdown and/or a bounded parenthetical annotation. It never derives a
letter from calculations, peer votes or reference labels. Multiple explicit
choice declarations, unsupported labels, unbalanced wrappers, alternative labels
and trailing commentary fail closed. The prompt asks for the simplest exact form;
parser tolerance handles a documented subset of cosmetic violations.

This also intentionally narrows some legacy syntax: the terminal line must begin
with `ANSWER:`, and repeated explicit declarations are rejected. The historical
`explicit_choice_v1` remains selectable and is the compatibility default for
previously serialized configurations. The active AgentPrune YAML explicitly
selects v2. Training rewards and offline scoring both receive the frozen contract.
Numeric and HumanEval prompts and extraction are unchanged.

## Complete choice-cohort diagnostic

The separate diagnostic covers all 100 saved AQUA-RAT/MMLU outputs, not just the
11 failures. These are alternative parsing diagnostics on old generations, not
new live performance results and not replacements for the original scores.

- AQUA-RAT: original 9 invalid / 38 correct; prospective parsing 0 invalid /
  44 correct. Six of the nine newly extracted choices agree with references.
- MMLU: original 2 invalid / 32 correct; prospective parsing 5 invalid /
  31 correct. The two original invalids become parseable, but five previously
  parsed outputs violate the new terminal-line/declaration contract.

Every newly rejected case was reviewed. MMLU `411`, `1423` and `509` prepend
prose to the terminal `ANSWER:` line; `306` uses `FINAL ANSWER:`; `1476` states
the same explicit choice twice. None contains conflicting choice letters.
These five are deliberate syntax-policy rejections, not discoveries of ambiguous
correctness. The contract was not loosened after observing their labels.
The new prompt specifically addresses these forms, but only prospective live
validation can show whether models obey it. It is not yet justified to claim
that v2 lowers the future invalid-output rate.

## Setup-reward compatibility

All 80 saved choice-task setup rollouts were checked against their original
recorded rewards using only permitted setup references. The old rewards match
the saved optimization history exactly.

- AQUA-RAT: 2/40 rewards differ; total reward changes from 22 to 24.
- MMLU: 3/40 rewards differ; total reward changes from 35 to 34.

The historical banks were optimized under a different prompt/reward contract.
Do not transfer them silently into a v2 run or recompute their history in place.
The prepared v2 study has no learned banks; fresh setup is required for live use.

## Validation and next executable work

**204 tests passed**, including the pinned 108-case source oracle, using:

```sh
AGENTPRUNE_REFERENCE_ROOT=/tmp/agentprune-research/upstream .venv/bin/python -m pytest -q tests/test_agentprune_answers.py tests/test_agentprune.py tests/test_mmlu.py tests/test_ceiling_diagnostic.py tests/test_humaneval.py --basetemp=/tmp/agentprune-choice-v2-final-complete
```

The retained log is `results/agentprune/invalid_answer_inspection_v1/tests.log`.
Regression tests cover the 11 raw outputs without reference labels, label
permutations, malformed/ambiguous outputs, marker precedence, reference isolation,
option-prompt versioning, unchanged non-option paths, and shared use of v2 by
setup rewards and evaluation scoring. The pinned graph oracle remains separate
from answer-format validation.

Fresh study: `results/agentprune/answer_contract_v2_prepared_v1/`, identity
`1bc25ea41be9b41875c6463c061128f1cf36f680cec822966b3d2f20ece51dc9`.
It freezes v2, the original 282 evaluation questions, 30 disjoint setup questions
and the sampled pruned policy. It has no generation journal or learned bank.
Its preparation does not request regeneration of the completed 282-question run.

The separate `prospective_format_check_proposal.json` freezes six new AQUA-RAT
and six new MMLU development questions, chosen by ascending ID with no score-based
selection. It excludes all original AgentPrune evaluation/setup questions and
the question groups in 16,175 protected test records across all six benchmarks,
including the entire original MMLU test pool. No test generations or evaluation
claims on that full pool are made. Selected public questions and source hashes
are retained separately; no reference labels enter the public proposal.

Those 12 items are now bound in an executable offline-prepared study at
`results/agentprune/choice_v2_format_check_12_prepared_v1/`, identity
`0a3c60c28228d90f11fdee1de74d3b7067a47148dbf56e20e8c2e50591b2642e`.
It has no authorization receipt, learned bank or generation journal. Proposed
ceilings are $5 total / $2 setup / $3 evaluation, not a cost estimate or approval.
Train new banks and implement the separately requested seven-instance RPM/TPM
scheduling policy in a fresh plan before paid execution. The 12-item check has
132 logical evaluation calls; the current all-six-benchmark setup defaults have
3,040 calls. New paid work requires separate funding. The completed run's $5
approval is not a standing authorization.

No final held-out items were used to choose this contract. Final-test readiness
still requires prospective validation and a separate frozen final-cohort plan.

## Subsequent approved live attempt

After the user's instruction to run the proposal, the method gained durable
seven-instance request/token admission and passed 208 tests, including pacing
recreation/window checks. A fresh source-bound study was frozen at
`results/agentprune/choice_v2_format_check_12_live_v1/`, identity
`e16d0b3a2b774712aaafa2f042e644a23f25a1b1431acf97ca6b6bc534a41310`.
The scope remained fresh setup plus the same 12 independent choice questions,
with proposed $5 total / $2 setup / $3 evaluation ceilings and no dense arm.

Live setup stopped after two provider `connection_or_timeout` failures. The first
uncommitted failed call was explicitly recovered after inspection, retaining its
reservation; all 209 earlier successful responses were verified unchanged on
replay. The second failure stopped the run without further recovery.
There are 430 physical attempts, 428 committed responses, no completed learned
bank and **zero evaluated questions**. Known token cost is **$0.15865365**, with
**$0.0039429** held for the two attempts whose billed usage is unknown. These held
amounts are reservations, not confirmed provider charges.

`stop_report.json` records the failed call, accounting and journal identity;
`recovery_review_1.json` records the inspected first recovery and response hashes.
Successful responses remain available for deterministic replay, but no further
paid launch is running. The original 830-file completed study remains unchanged.
This interrupted setup establishes no prospective v2 format-compliance result.

## Diagnosis, mitigation and completed prospective validation

The user subsequently authorized diagnosis/recovery within the same $5 ceiling.
DNS and six read-only exact-model metadata probes passed. Mac power logs show
both initial failures overlapping sleep: lid-closed sleep and idle sleep. A third
interruption after resumption was captured precisely as `APITimeoutError` caused
by `httpx.ReadTimeout` after 60 seconds; the Mac was again in lid-closed sleep
when that call started. This strongly implicates sleep-related networking
interruptions; it does not prove a provider outage or rate-limit issue.

The operator launcher now runs under process-scoped `caffeinate -i` and checks
the lid before each new generation request, waiting while it is closed. The
pause/resume helper was checked with injected lid states. Detailed sanitized
exception types are logged without exception text or credentials. These operator
mitigations do not change model settings, the 60-second inference timeout,
prompts, source hashes or trained-graph logic. A lid closure during an already
active request can still interrupt it; keep the lid open during execution.
No global power preferences were changed.

All three uncommitted failed calls were explicitly inspected and recovered,
preserving earlier responses and failed-attempt reservations. No committed
response was regenerated. Recovery reviews, network probes, sleep correlations
and operator launcher hashes are retained in the study directory. Earlier stop
reports remain as historical interruption evidence.

The study **completed real setup and all 12 prospective questions**:

- Six real learned banks; 3,040 committed setup responses across 3,043 attempts.
- All 12 evaluation outputs committed and scored in 132 calls, with no evaluation
  failures, refusals, truncation or missing usage.
- **12/12 canonical plain `ANSWER: X` final lines and zero invalid outputs**.
- AQUA-RAT: 4/6 correct; MMLU: 6/6 correct. These tiny development samples are
  format/operation checks, not final-test accuracy estimates or a dense comparison.
- Known token cost: $0.74799045 setup + $0.04215585 evaluation = **$0.7901463**.
  **$0.00545715 remains held** for the three failed attempts with unknown billed
  usage, giving $0.79560345 known-plus-held exposure. Held amounts are not
  confirmed provider charges and must not be silently converted to measured usage.
- Completed setup/evaluation replay worked with a backend that raises on any
  generation call; no calls, scores, rewards, banks or rate history changed.
- The original 830-file, 282-question study remains byte-identical.

Authoritative new evidence is in
`results/agentprune/choice_v2_format_check_12_live_v1/completion_verified.json`,
`final_report.json`, `format_compliance.json`,
`keyless_completed_replay_verified.json` and `current_status.json`.
The answer-contract lock now links this completed live evidence. Source identity
and all recovered response hashes were checked after completion. This passes the
bounded prospective format check; future invalids remain possible, and final
held-out evaluation still requires its separate compatible plan and authorization.
