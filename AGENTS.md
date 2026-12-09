# Project context for coding agents

Read [docs/EXPERIMENT_PROTOCOL.md](docs/EXPERIMENT_PROTOCOL.md) before explaining
the evaluation setup or changing datasets, training, cohort plans, or reports.
It is the current research-decision reference; older chats and implementation
plans may describe superseded decisions.

- The benchmark split map for a fresh clone is the README section
  **Benchmark splits**. The current final test is the 580-question sample in
  `configs/final_test_sample_580.yaml`: 100 each from GSM8K, AQUA-RAT,
  Multi-Arith, SVAMP, and the MMLU test-153, seed 20261208, with those poster
  keys excluded, plus all 80 HumanEval v2 test tasks.
  `configs/final_test_cohort.yaml` remains the 2,286-question parent pool and
  must keep its original hashes.
  `configs/humaneval.yaml` and `configs/mmlu.yaml` set `split: validation` only
  as a local-run default.
- The MMLU test pool remains the frozen **153 test questions** in
  `configs/mmlu_test_153.yaml`, following the pinned ST-EVO seed-888 selector.
  The current test uses 100 of those 153. Do not substitute any other 153
  questions or claim full 14,042-task evaluation.
- Active HumanEval is **60 train / 24 validation / 80 test**, with explicit task
  IDs in `configs/humaneval_sources_v2.yaml`. `configs/humaneval_sources.yaml`
  keeps the historical 82/32/50 split for old artifacts.
- `configs/todycomm/training_membership_v2.yaml` is TodyComm’s 32/8 fitting
  sample inside source training data. It does not define benchmark test
  membership.
- The historical 282-question validation cohort (250 supported by DySCo) is
  development evidence, separate from the final held-out evaluation.
- The Monday poster subset is the first 20 frozen-order questions of each
  benchmark in `configs/poster_subset_120.yaml` (120 total, including the 12
  smoke items). It stays inside the 2,286-question parent pool. Its questions
  from the five sampled benchmarks are outside the current 580-question test.
  Its 20 HumanEval tasks are inside that test. Do not substitute another
  20-per-benchmark sample or tune from its scores.
- Keep all records from the same question in one training/development/test role.
  Never use test results to tune the controller. Keep references and hidden
  tests out of runtime agents, routing features, judges, and synthesis prompts.
- Preserve historical plans, journals, outputs, and hashes. Prepare fresh plans
  after executable/settings changes; never rewrite old hashes to bypass guards.
- Use the existing fixed `static_sparse` graph; do not add random graph sampling
  unless the user explicitly changes that decision.
- Distinguish offline fixtures, real smoke, full evaluation, trained-controller
  evidence, and official-paper reproduction. Report unsupported tasks explicitly.
- Preparing a plan does not authorize paid inference. Follow the user's current
  scope and budget; never print credentials or silently regenerate invalid items.

The protocol document links the current data locks, historical evidence, and
verification commands. If a user changes a research decision, update that
document and its relevant machine-readable lock together.
