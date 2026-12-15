# HumanEval self-consistency

The opt-in `self_consistency_humaneval_ast_v1` adapter independently samples the
existing CoT prompt K times, then selects a program by AST plurality. Group ties
and representatives use the earliest fixed sample index. All-distinct samples
therefore select the earliest valid candidate; agreement statistics expose this.
This is syntactic agreement, not semantic equivalence or a claim of improved
accuracy. Existing baseline profiles still report HumanEval SC as unsupported.

The default `humaneval_test_80` scope uses the exact HumanEval projection of the
locked 580 sample. `validation_smoke` uses HumanEval/124 and HumanEval/73;
`validation_24` uses all active v2 validation tasks. Nominal calls at K=5 are
400, 10 and 120 respectively. The CLI deliberately rejects full-580 and poster
launches. K=1 provides a matched one-call comparison using the same extraction
and evaluator contract, with a separately prepared plan and attributable costs.

Preparation is offline and requires existing verified v2 data. Specify an explicit
budget and a recent timezone-aware timestamp for your pricing review; the frozen
rates are in the new lock and must be confirmed before live authorization.
Use a fresh immutable plan folder and a separate run folder:

```sh
.venv/bin/python -m experiments.self_consistency_humaneval prepare \
  --plan results/sc_he_validation_v1/plan --scope validation_smoke \
  --samples 5 --budget-usd 0.50 --checked-at '<pricing-review-ISO8601-with-timezone>'
.venv/bin/python -m experiments.self_consistency_humaneval check \
  --plan results/sc_he_validation_v1/plan
```

These commands generate no model answers and write no funding receipt. Inspect
`call_cap` and `maximum_cost_nano_usd`: the budget is an independent hard cap,
and a smaller budget can stop the workload before completion. Plans freeze exact
prompts, public inputs, runtime dependencies, evaluator settings and source copies.
Changes require a fresh plan; historical runs are never rewritten.

Only after explicit funding and confirmation of available shared-account rate
allocation, authorize that single output root. These are live-launch commands;
they are not part of offline verification:

```sh
.venv/bin/python -m experiments.self_consistency_humaneval authorize \
  --plan results/sc_he_validation_v1/plan --root results/sc_he_validation_v1/run \
  --receipt results/sc_he_validation_v1/validation_approval.json \
  --funding-confirmed --allocation-confirmed
.venv/bin/python -m experiments.self_consistency_humaneval generate \
  --plan results/sc_he_validation_v1/plan --root results/sc_he_validation_v1/run \
  --receipt results/sc_he_validation_v1/validation_approval.json
```

Generation has one writer, rolling RPM/reserved-TPM limits, budget reservations,
no retries and no extra samples. Refusals/truncations are retained invalid votes;
missing/unknown terminal metadata or accounting stops dispatch. Public-only
checks do not read reference/evaluator files. Parsing rejects body rewriting,
top-level escapes and ambiguous fences. Selection commits before hidden tests.

The following commands are offline and never construct a provider or read API
credentials. `aggregate` rebuilds missing derived selections from committed
responses. It cannot replace unknown dispatches or change code. `score` uses only
the saved selected program in the pinned Docker evaluator, recording infrastructure
failures for explicit scoring-only recovery. Reinvoking `score` reuses verified
completed scores; known program failures are never retried.

```sh
.venv/bin/python -m experiments.self_consistency_humaneval aggregate \
  --plan results/sc_he_validation_v1/plan --root results/sc_he_validation_v1/run
.venv/bin/python -m experiments.self_consistency_humaneval score \
  --plan results/sc_he_validation_v1/plan --root results/sc_he_validation_v1/run
.venv/bin/python -m experiments.self_consistency_humaneval report \
  --plan results/sc_he_validation_v1/plan --root results/sc_he_validation_v1/run
```

The primary result is selected-program functional accuracy with actual K and
scope denominator. Incomplete accuracy is null; planned, selected, scored and
pending coverage is retained. Reports also include selection/invalid reasons,
agreement denominator, physical calls, tokens, known cost and held unknown
exposure. Ledger anchors detect lost committed history. Response-derived
aggregates and evaluator-bound scores are verified before reuse, even on
completed runs. Do not combine these scores with old five-benchmark reports
without a separately reviewed cross-study provenance record.

Offline readiness does not establish live validation, model access, current
pricing/headroom or final-test accuracy. The implementation and retained design
are described in [the support plan](self_consistency_humaneval_support_plan.md).
