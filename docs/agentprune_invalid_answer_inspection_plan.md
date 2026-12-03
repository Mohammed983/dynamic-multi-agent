# AgentPrune: inspect the 11 invalid choice answers

Status: offline inspection, v2 implementation and the separately authorized
12-question prospective format smoke completed December 2, 2026.
See [the execution findings](agentprune_invalid_answer_findings.md). Final-test
freezing remains separate future work. This plan does not
authorize paid generation; original scores and learned banks remain unchanged.
Read [the experiment protocol](EXPERIMENT_PROTOCOL.md) and
[AgentPrune integration guide](agentprune.md) before executing it.

## Objective and boundaries

Explain every invalid choice output in the completed pruned-only 282-question
validation smoke, distinguish formatting failures from reasoning errors, and
specify a defensible answer contract for a future version. Do not assume that
making an output parseable makes its answer correct.

The original 282-question results remain the historical record: nine AQUA-RAT
and two MMLU invalids stay scored false. Do not overwrite scores, regenerate
answers, repair text, change old plan hashes or select a parser to maximize
correctness. Do not inspect final held-out questions or labels. References and
hidden tests must never enter runtime prompts or routing features.

## Frozen evidence

Study directory: `results/agentprune/pruned_validation_smoke_282_live_v1/`.
Study identity: `23d73a4cdb6e2343768b70a287b0c0ad4b769d929469ef034df77f907a2d6219`.
The directory contains public/private data, `calls.jsonl`, learned banks,
`result_*.json`, `score_*.json`, `final_report.json` and `completion_verified.json`.

Raw file SHA-256 anchors, recorded when writing this plan:

- `study.json`: `74d78342fa3bd9b70740cc485d77e087befa2c2858a4862671ff2dafd52db017`.
- `calls.jsonl`: `5ea12b5efa4e36e859d5b19a7f10dc693d1e2251bdaa257b2cfd5415655f6386`.
- `final_report.json`: `734487d42729b4164318af43821e8b7738519d52916a625847d131e1cff59f5f`.
- `completion_verified.json`: `1965e8ad4cbd67d700d1e616f19d1ab73c68a1f13c54a55f7badd6182b3a55af`.

These are file-byte hashes, distinct from the canonical payload identities used
inside sealed artifacts. Preserve both; never replace one with the other.

Relevant source locations:

- `src/methods/agentprune/prompts.py`: `VERSION`, `instruction`, `render`.
- `src/methods/agentprune/study.py`: `score_answer`, `_invalid`, `score`.
- `src/evaluation.py`: `extract_option_answer`, `option_exact_match`.
- `src/methods/agentprune/executor.py`: final aggregation and message provenance.
- `tests/test_agentprune.py`, `tests/test_mmlu.py`, `tests/test_ceiling_diagnostic.py`.

## Preliminary inventory — not a completed diagnosis

The following suffixes identify exact questions within the study's full public
keys. AQUA-RAT keys use revision `33301c6a050c96af81f63cad5562cb5363e88971`;
MMLU keys use `c30699e8356da336a370243923dbaf21066bb9fe`.
The displayed terminal text is a model output, not a reference answer.

1. AQUA-RAT `validation:62`: `**ANSWER: A**`.
2. AQUA-RAT `validation:70`: `ANSWER: A (9)`.
3. AQUA-RAT `validation:98`: `ANSWER: B (25*pi).`.
4. AQUA-RAT `validation:139`: `**ANSWER: D (250)**`.
5. AQUA-RAT `validation:152`: `**ANSWER: B**`.
6. AQUA-RAT `validation:175`: `ANSWER: B (12)`.
7. AQUA-RAT `validation:184`: `**ANSWER: D**`.
8. AQUA-RAT `validation:229`: `**ANSWER: D (19)**.`.
9. AQUA-RAT `validation:235`: `ANSWER: C (12)`.
10. MMLU `validation:920`: `**ANSWER: A**`.
11. MMLU `validation:1343`: `ANSWER: D (Placenta previa)`.

All 11 saved final responses have `finish_reason: stop`, no refusal and a null
parsed prediction. Preliminary formatting groups are four Markdown-only, five
parenthetical-suffix-only and two containing both. Some surrounding prose is
repetitive or questionable; inspect that separately from answer extraction.
Do not conclude that any displayed choice agrees with its reference yet.

## Inspection work

- [x] **1. Verify provenance and build an output-only inventory.** Use a fresh
  directory such as `results/agentprune/invalid_answer_inspection_v1/`; fail if it
  already exists. Verify the anchors above, sealed artifact identities and the
  282-result/282-score membership. Discover invalids from committed score flags
  and assert exactly the 11 full keys listed above. Save full keys, result/score
  paths, file and answer hashes, final-call IDs, finish reasons, refusal flags,
  old prediction/invalid status and original terminal text. Keep reference labels
  out of this initial inventory. Verify every answer against its journal response.

- [x] **2. Reproduce the existing failures offline.** Establish whether the
  current checkout still matches the frozen source identity before importing
  scoring code. If it differs, use verified historical sources or document the
  mismatch; do not bypass guards or rewrite the study. Confirm that the original
  parser returns `None` on each full answer with the correct A–E/A–D label set.
  Identify the exact rejected suffix/Markdown bytes and whether an earlier
  `####` or competing answer marker changes extraction precedence. Record
  whether each failure comes from the prompt contract, parser contract, or both.

- [x] **3. Inspect prompt and communication provenance.** Reconstruct the final
  prompt from the public question and committed final-round proposals, matching
  the dispatch prompt hash. Inspect whether bold formatting, parenthetical
  answers or repetitive prose propagated from peers into aggregation. Check the
  final decision instruction against the same instruction used by workers.
  Classify repetition, inconsistent choices and reasoning errors independently;
  a clearly printed letter is not proof of sound reasoning.

- [x] **4. Specify a prospective answer contract before consulting labels.**
  Compare a prompt-only clarification retaining strict parsing with a versioned,
  method-scoped parser that accepts explicitly bounded cosmetic wrappers. State
  which exact terminal forms are accepted and rejected, permitted label sets,
  Markdown balance, optional suffix rules, marker precedence and ambiguity rules.
  Address conflicting/multiple final declarations, commentary after the final
  answer, out-of-range labels and malformed wrappers. Never infer a choice from
  calculations, prose mentions, peer votes, nearest numerical options or the
  reference. Prefer an AgentPrune-specific contract unless a shared change is
  explicitly justified and all callers are audited. Record the chosen grammar
  and decision rationale before measuring reference agreement.

- [x] **5. Run offline diagnostics over the complete choice cohort.** After the
  grammar is fixed, apply old/proposed parsers to all 100 saved AQUA-RAT/MMLU
  outputs, including the 89 originally valid outputs. Record extraction changes,
  disagreements, newly accepted/rejected forms and, in a separate offline-only
  label comparison, correctness changes. Review every disagreement. Do not tune
  the grammar repeatedly against correctness or present this diagnostic as a new
  live run. Retain separate, versioned diagnostic files; the original scores and
  reported 38/50 AQUA-RAT and 32/50 MMLU results remain unchanged.

- [x] **6. Check setup-reward consequences.** A changed option parser also
  changes the optimizer's reward contract. Inspect the 80 committed choice-task
  setup rollouts (40 AQUA-RAT and 40 MMLU), using only their permitted setup
  references offline. Record any old/proposed reward differences without
  recomputing or overwriting learned banks. A future prompt/reward change needs
  fresh training/plans or a separately justified compatibility decision; do not
  assume historical banks remain valid under new training semantics.

## Proposed implementation and validation — future work

- [x] Implement only the documented, versioned contract after inspection. Keep
  graph policy, cohort membership, model/decoding and cost accounting unchanged
  unless separately requested. Treat faster scheduling as the separate
  [shared rate-policy](openai_rate_limits.md) change, not a formatting fix.
- [x] Add meaningful parser/prompt regressions using the 11 raw-output cases and
  synthetic label permutations. Cover clean `ANSWER: X`, supported cosmetic
  forms, ambiguous/contradictory markers, invalid labels, malformed Markdown,
  numbers-only answers and instruction-like text inside untrusted peer messages.
  Keep references out of prompt fixtures. Verify numeric and HumanEval paths
  retain their original behavior and inspect shared callers before shared edits.
- [x] Run focused offline checks with independent temporary directories:

  ```sh
  .venv/bin/python -m pytest -q tests/test_agentprune.py tests/test_mmlu.py tests/test_ceiling_diagnostic.py --basetemp=/tmp/agentprune-answer-contract-tests
  AGENTPRUNE_REFERENCE_ROOT=/tmp/agentprune-research/upstream .venv/bin/python -m pytest -q tests/test_agentprune.py --basetemp=/tmp/agentprune-answer-contract-oracle
  ```

  Supply the reviewed checkout for the optional oracle; report a missing oracle
  as skipped, never as a parity pass. Add targeted new tests to these commands
  if implementation introduces a separate test file.
- [x] Prepare a fresh versioned study after source/settings changes. Do not
  resume historical generation under new code or silently transfer learned
  banks. Propose a bounded live format check on independent, audited development
  questions; exclude final held-out questions and do not regenerate these 11 to
  improve the old score. New paid setup/generation requires separate funding
  authorization; the completed run's $5 approval is not a standing budget.
- [ ] Only after prospective validation, freeze the chosen contract and trained
  state for a separate final-cohort plan. Changes motivated by this inspection
  are development decisions, not untouched held-out evidence.

The later paid validation completed at
`results/agentprune/choice_v2_format_check_12_live_v1/`: 12/12 canonical final
lines, zero invalids, exact completed keyless replay and unchanged original
artifacts. Sleep-related interruptions and three explicit recoveries are retained,
with $0.7901463 measured cost plus $0.00545715 held exposure. This completes the
bounded prospective format check; it does not execute final held-out testing.

## Deliverables and completion criteria

- A provenance-checked inventory of all 11 cases with exact failure mechanisms.
- A reference-blind contract decision, ambiguity policy and source impact map.
- Separate 100-output parsing diagnostics and 80-rollout setup-reward diagnostics,
  with original scores, journals, masks and hashes unchanged.
- A regression specification and, if subsequently implemented, recorded test
  results and a fresh-plan/live-validation proposal with explicit funding scope.
- A concise finding for each case: formatting only, reasoning concern, ambiguity,
  or infrastructure issue, allowing multiple categories when supported.

Inspection is complete when every invalid is explained, original artifacts are
verified unchanged and the prospective fix/validation path is reviewable. Offline
acceptance of these 11 is not proof that future generations will follow the format
or that final-test accuracy will improve.
