# MMLU adapter and reproducible experiment preparation

Current decision (December 1, 2026): final evaluation uses the exact 153 test
questions in `configs/mmlu_test_153.yaml`, following the pinned ST-EVO
sorted-CSV/seed-888/prefix selector. The original CSV-to-parquet order/content
parity check passed. See [the current experiment protocol](EXPERIMENT_PROTOCOL.md).
The original 14,042-task test preparation and historical plans remain intact;
the full-pool infrastructure design below is not the current final sample size.

Status: implemented and verified offline on 2026-11-22. No live inference or
controller training was performed.

## Goal and agreed decisions

Add MMLU with the same preparation, integrity checking, frozen experiment planning,
and runner integration implemented for Multi-Arith and SVAMP. Reuse the existing
multiple-choice reasoning path rather than building a separate reasoning engine.

- Use a pinned `cais/mmlu` release, configuration `all`, covering 57 subjects.
- Use the complete eligible published **auxiliary_train** split as the
  controller-training pool, following the release's designated split roles.
- Use published **validation** for model selection and published **test** for final
  evaluation. Do not pool and randomly repartition these datasets.
- Do not insert few-shot demonstrations into agent prompts.
- Reserve **dev** for possible future few-shot demonstrations; do not use it for
  controller training. Few-shot prompting remains disabled in this milestone.
- Plan one MMLU controller checkpoint across subjects, with subject-level reporting.
- **Do not choose a training budget now.** In particular, do not default to 40
  training questions. Full-partition preparation does not execute training rollouts.
- Support explicit bounded subsets for future experiments, independently of the
  complete prepared training pool.

Published source counts are 99,842 auxiliary training, 285 dev, 1,531 validation,
and 14,042 test. Verify them against the selected revision before locking it.
Effective development counts may be smaller after the documented leakage audit;
test membership must stay intact. Preparing the full training pool does not commit
to generating rollouts for all 99,842 questions.

Sources:

- [MMLU release and split documentation](https://huggingface.co/datasets/cais/mmlu)
- [Original benchmark and evaluation implementation](https://github.com/hendrycks/test)

The auxiliary training pool contains questions from other multiple-choice datasets;
it is not 99,842 additional subject-matched MMLU evaluation questions. Training the
controller on that designated pool and validating on MMLU is the chosen design.
This generated-answer, multi-agent implementation does not claim to reproduce the
original answer-likelihood evaluation or any related paper's complete protocol.

## 1. Pin, fetch, and validate source data

Add a tracked source-lock configuration containing the repository, configuration,
full commit SHA, exact auxiliary_train/dev/validation/test file paths, byte checksums, expected
counts, formatting version, and attribution. Inspect actual pinned schemas during
implementation; do not infer their physical layout from the dataset card alone.

Fetch only the files required for those four splits, not duplicate copies of every
subject configuration. Store files in the ignored local data directory. Inspect
and explicitly normalize any auxiliary-training schema wrappers in the pinned
release rather than assuming all four physical split schemas are identical.

Follow the existing fetch safeguards:

- Explicit public download with no application credentials or remote dataset code.
- TLS and hostname verification, timeout, and checksum verification before install.
- Temporary files and reuse of already verified cache entries.
- Offline source loading after fetch; no implicit downloads during inference.

Use direct local PyArrow batches (the Parquet runtime also used by Datasets) to
decode verified files without derived Arrow caches or PyTorch shared-memory
workers. Declare PyArrow as a direct dependency. Keep immutable raw bytes and
their hashes so checks can reconcile prepared records against the pinned source.

Validate each selected source record for a nonempty question, exactly four
nonempty choices, and an integer answer index in 0..3. Reject booleans as answer
indices. Map indices explicitly to A, B, C, and D. Require known MMLU subjects for
dev/validation/test. Auxiliary training may lack subject assignments: preserve
available metadata, represent unavailable subjects explicitly as null, and do not
invent MMLU subject labels or discard otherwise valid training records for that
reason.

## 2. Adapter, identity, and split mapping

Add `MMLU` in `src/benchmarks.py` and register it in `make_benchmark`:

- `answer_format = 'option'` and `option_labels = 'ABCD'`.
- `load(split, limit, seed)` for an explicitly bounded subset.
- `load_all(split, seed)` for a complete eligible partition.
- Exact option-label scoring, with invalid or missing predictions incorrect.

Keep the existing `BenchmarkItem` interface. Project splits are `train`,
`validation`, and `test`; source-to-project mapping is auxiliary_train -> train,
validation -> validation, and test -> test.

Keep dev as a separate reserved source, with audit artifacts, outside those three
runtime partitions. Neither the adapter nor experiment planning may alias dev to
train or automatically insert its examples into prompts.

Format runtime questions as:

```text
<question>

Options:
A. <choice 1>
B. <choice 2>
C. <choice 3>
D. <choice 4>
```

Preserve source choice order. Do not insert references, explanations, demonstrations,
or subject-specific hints into runtime prompts. Keep subject identity in metadata
for reporting, not as a new controller feature.

Stable IDs include benchmark, source revision, published split, and source-row
identity, with subject when available. Missing auxiliary subject metadata must not
prevent stable identity. IDs must not depend on project split aliases, subset
limits, selection seed, topology, agent count, or rounds.

Public provenance includes repository, configuration, revision, source file hash,
source split/row, project split, subject, formatting version, and question/options
hash. It must not contain references or solution metadata.

### Leakage audit

Fingerprint normalized question text plus the sorted normalized choice texts,
excluding the reference label. Use NFKC, case folding, and collapsed whitespace.
This catches identical tasks even when options are reordered.

Apply this explicit precedence:

1. Preserve every published test record.
2. Exclude validation records matching test tasks; report each exclusion.
3. Mark dev records matching retained validation or test tasks ineligible for
   future demonstrations; preserve raw dev membership in the audit.
4. Exclude auxiliary-training records matching validation, test, or eligible
   reserved dev tasks; report each exclusion.

Use indexed fingerprints rather than pairwise scans over the roughly 100,000
training records. Do not change source files or silently relabel source splits.

Retain and report duplicates within a partition. Report identical stems with
different choices separately without automatically deleting them. Conflicting
references for identical tasks are an audit finding, not grounds for silently
changing the benchmark key.

Record raw and effective counts and subject coverage. This audit does not claim
to detect all paraphrases, related templates, or pretraining contamination.

## 3. Carry A-D constraints through the existing engine

Current option processing assumes A-E. MMLU must reject E before it can influence
voting or controller features, not merely score it incorrect at the end.

Introduce an optional `option_labels` argument, defaulting to `ABCDE`, through:

- Option extraction, voting, scoring, and format-dispatch helpers.
- Agent prompting and parsing.
- `run_question` and its trace metadata.
- Feature extraction's consensus calculation.

Use keyword-only parameters on functions where possible. For the Agent dataclass,
append the field so existing positional construction remains compatible. Validate
the supported label sequences centrally. Numerical behavior remains unchanged;
existing AQUA-RAT calls continue to accept A-E and retain their default prompt text.

MMLU requests `#### <one option letter A-D>` using the existing default prompt
style. Out-of-range letters and ambiguous/malformed final answers become `None`;
they abstain from voting and cannot contribute agreement or consensus support.
Keep deterministic alphabetical tie-breaking.

The existing strict concise-option parser must also respect configured labels,
but MMLU does not adopt that prompt style by default.

Keep the current 12 features, their order, and the MLP input dimensions. Do not add
references, correctness, or subject labels to runtime features. Record `ABCD` in
MMLU results and plans; do not bump the feature schema solely for restricting
previously invalid choices.

## 4. Preparation artifacts and shared experiment planning

Add `experiments.prepare_mmlu` with `fetch`, `prepare`, `check`, and `plan`
operations. Match the arithmetic workflow without copying all its generic planning
logic into a second implementation.

Preparation writes:

- A split-membership/exclusion manifest with source mappings, reserved-dev
  eligibility, subject counts, and missing-subject counts for auxiliary training.
- Separate question/reference JSONL files for each project split.
- Separate reserved-dev question/reference audit files, not selectable as training
  data or automatically consumed as demonstrations.
- A completion manifest with paths, hashes, schema versions, source locks, and
  validation findings.

Write the completion marker last and refuse existing output destinations. Checking
requires the pinned local source cache and verifies exact source mapping,
membership, reference correspondence, allowed fields, and hashes.

No preparation operation reads `.env`, constructs a provider client, queries model
metadata, performs generation, or generates edge-utility labels.

Extract benchmark-independent experiment-plan code into a shared module. Reuse
settings checks, role/checkpoint hashes, source/package fingerprints, cohort hashes,
request estimates, and plan verification. Preserve `src/arithmetic_plan.py` public
functions as wrappers with their current defaults. Dispatch preparation checks
explicitly by benchmark; never infer a benchmark from filenames.

### Selection defaults

- MMLU planning defaults to **all eligible questions in the requested split**.
- `--limit N` explicitly requests a subset; `--all` selects a full partition.
- Defaults must not inherit `limit: 40` from arithmetic/base configurations.
- Keep a deterministic seeded permutation, with larger subsets extending smaller
  prefixes. Selection changes never change partition membership.
- Record selected IDs, selection seed, selected/available counts, available subject
  coverage, and missing-subject counts. Do not claim auxiliary-training examples
  cover all 57 MMLU subjects when those assignments are unavailable.
- Do not implement a training-budget or subject-balancing study in this milestone.

Plans freeze dataset/split, cohort, model/settings, allowed option labels, roles,
agent count, rounds, topologies, code fingerprint, and package versions. Default
planned topologies remain empty, ring, and fully connected.

Estimate requests as questions x agents x rounds x topology configurations, showing
per-topology totals and the aggregate output-token cap. For example, the complete
14,042-question test set at four agents, two rounds, and three topologies implies
337,008 generation requests. This excludes metadata, failures/recovery, and paired
edge-intervention collection; it is not a precise cost or runtime estimate.

### Runner integration and compatibility

Extend `experiments.run_baseline` to accept MMLU, its prepared-data directories,
full-partition selection, and prepared plans. Pass the adapter's option labels to
the existing reasoning engine. Explicit MMLU config defaults should select full
partitions rather than silently using a base configuration's 40-question limit.

Verify plans and reject conflicts before provider construction. Continue requiring
a listed topology and fresh output for prepared runs. Record subject plus plan,
preparation, split, and cohort hashes in result records.

Preserve existing arithmetic preparation membership and command behavior. Source-
bound experiment plans become stale after code changes; document regeneration and
do not weaken fingerprint checks. Leave historical pilot/diagnostic recovery
scripts specific to their archived experiments.

## 5. Subject-aware offline reporting

Add a dedicated MMLU summary command. Report:

- Primary question-weighted accuracy over the evaluated cohort.
- Correct/evaluated counts and accuracy for each subject.
- Secondary unweighted mean of represented subject accuracies, clearly labeled.
- Invalid parsed-answer counts, tokens, latency, and active-edge statistics.
- Planned versus completed membership when a plan is supplied.

Do not combine incompatible cohorts, model/settings, topologies, or repeated item
IDs into one summary. Separate compatible groups explicitly. Label partial and
sampled results; never report their denominator as the complete published test set.

## 6. Tests and real-data acceptance

### Fixture tests

- Correct four-choice formatting and answer-index mapping.
- Missing fields, invalid subjects/indices, and malformed choices fail clearly.
- Stable IDs, source/project split mapping, and complete test membership.
- Auxiliary records with absent subject metadata remain valid, while evaluation
  records require known subjects. Dev cannot be selected as controller training.
- Deterministic subsets and complete-partition defaults with no implicit 40 cap.
- Duplicate detection, option-reordering matches, development exclusions, and
  source-key conflicts appearing in the audit.
- Reference changes do not affect prompts, cohort selection, or controller inputs.
- Hash tampering, rewritten hashes with incorrect source mapping, incomplete
  preparations, and overwrite refusal.
- Preparation works with credential/provider access patched to fail.

### Pipeline and compatibility tests

- E is invalid throughout MMLU parsing, voting, consensus, and support features.
- E remains valid for AQUA-RAT; missing/ambiguous answers abstain correctly.
- Existing default prompts and numerical behavior remain unchanged.
- Concise-option parsing respects configured labels.
- Feature dimensions and existing checkpoint loading remain compatible.
- Scripted end-to-end MMLU runs exercise empty, ring, fully connected, and heuristic
  communication, including synchronized rounds and correct subject provenance.
- Changed plans/configuration fail before provider construction.
- Subject summaries correctly handle unequal subject sizes, missing results,
  invalid answers, duplicate IDs, and incompatible experiment groups.

### Real-data verification, without inference

1. Fetch and lock the selected release files and verify raw counts.
2. Validate every auxiliary_train, dev, validation, and test record and all 57
   evaluation subjects; audit auxiliary missing-subject metadata separately.
3. Report duplicate findings, exclusions, and effective development counts.
4. Prepare and check complete train, validation, and test artifacts plus reserved
   dev audit artifacts. Confirm no dev records enter the training partition.
5. Generate and verify full eligible training-pool, validation, and test plans.
6. Verify existing Multi-Arith/SVAMP preparations still check successfully.
7. Run the complete offline regression suite and report results.

## Delivery sequence and completion

Implement in four reviewable stages:

1. Pinned source loading, adapter, and native split mapping.
2. Configurable option labels with backward compatibility.
3. Preparation, shared planning, CLI integration, and full-pool defaults.
4. Subject reporting, example configuration, documentation, and verification.

Completion means MMLU can be prepared, checked, planned, consumed by the existing
engine, and summarized by subject while preserving test membership and reference
isolation. No live experiments, controller training, HumanEval changes, or final
training-budget decisions are included.

## Implementation verification

- Pinned revision: `c30699e8356da336a370243923dbaf21066bb9fe`.
- Full source validation and prepared-artifact reconciliation passed.
- Effective pools: 99,842 training, 1,503 validation, 14,042 test, and 279 reserved
  dev records. Audited exclusions are 28 validation and six dev records matching
  higher-priority tasks; no auxiliary-training exclusions were found.
- All published test records are retained. One duplicate-task reference conflict
  is reported without changing its source keys.
- All 249 offline tests passed inside the sandbox, including the existing
  arithmetic and historical pilot/diagnostic regression coverage.
- Existing arithmetic preparations still verify with their original membership.
- Usage and limitations are documented in README.md; complete-pool experiment
  plans are local artifacts, not evidence of executed inference or training.
