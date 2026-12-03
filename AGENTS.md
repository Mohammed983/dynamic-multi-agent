# Project context for coding agents

Read [docs/EXPERIMENT_PROTOCOL.md](docs/EXPERIMENT_PROTOCOL.md) before explaining
the evaluation setup or changing datasets, training, cohort plans, or reports.
It is the current research-decision reference; older chats and implementation
plans may describe superseded decisions.

- Final MMLU evaluation uses the frozen **153 test questions** identified in
  `configs/mmlu_test_153.yaml`, following the pinned ST-EVO seed-888 selector.
  Do not substitute any other 153 questions or claim full 14,042-task evaluation.
- Active HumanEval is **60 train / 24 validation / 80 test**, with explicit task
  IDs in `configs/humaneval_sources_v2.yaml`. Keep historical 82/32/50 artifacts.
- The historical 282-question validation cohort (250 supported by DySCo) is
  development evidence, separate from the final held-out evaluation.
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
