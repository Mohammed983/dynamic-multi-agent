# HumanEval Self-Consistency support plan

Prepared December 11, 2026; revised December 12, 2026. Implementation update:
the additive HumanEval-only adapter is implemented and verified offline. See
[usage](self_consistency_humaneval.md) and the source-bound verification record
at `research/self_consistency_humaneval_readiness_20261212.json`. The retained
design below describes the contract. No paid inference or funding receipt was
created. Full-580 execution remains outside this initial adapter; existing
numeric/option and historical unsupported profiles are unchanged.
The [original draft](self_consistency_humaneval_support_plan_20261211.md) is
preserved. Read [the experiment protocol](EXPERIMENT_PROTOCOL.md) first.

## Critique addressed in this revision

The original draft had six material weaknesses:

- Defaulting to all 580 questions would repeat 2,500 unrelated generation calls.
  The default is now an exact HumanEval-only projection of the existing test.
- AST plurality can reduce to the first valid sample when programs all differ.
  Selection reasons and agreement statistics now expose this behavior.
- The shared parser can shift indentation, including whitespace inside multiline
  strings. A fixed point proves stability, not preservation of program meaning.
  The new code contract rejects bodies that the shared parser would rewrite.
- “Reuse the ledger” overstated current infrastructure: the baseline drops
  completion metadata and does not pass the ledger's rolling rate pacer.
  Those integrations are now explicit implementation requirements.
- Saved outcomes/scores are currently trusted by file existence. Fresh-contract
  resume and reporting must verify their full provenance before accepting them.
- “Pass@1” and “fresh receipt” were underspecified. The primary metric, validation
  stages, one-output-root authorization and scoring-only recovery are now defined.

AST agreement remains a proposed, tool-free code adaptation. It is a syntactic
proxy, not semantic equivalence or evidence that sampling improves correctness.
A correct implementation may show no benefit. Functional accuracy must never
decide whether to change the method or continue a final run.

## Scope and frozen membership

Default final scope: `humaneval_test_80`, the ordered HumanEval projection of
`configs/final_test_sample_580.yaml`, also equal to the explicit test IDs in
`configs/humaneval_sources_v2.yaml`. At K=5 this is 400 nominal generation
calls. It is an 80-task benchmark component of the locked 580, not a new test draw
or a completed six-benchmark study.

An explicit `sample_580` scope may prepare a fresh full comparison: 580*K =
2,900 nominal calls at K=5, including the existing 500*K = 2,500 numeric/option
calls. Keep their prompt, extraction and tie policies unchanged. No scope may
expand to the 2,286 parent pool, poster subset or historical 282 development items.
The HumanEval 60/24/80 roles, MMLU test-153 and all membership hashes stay fixed.
The 20 HumanEval poster tasks remain inside the 80; their scores cannot inform
this method's design. Frozen membership does not imply previously unseen tasks.

Provide separate development scopes using active v2 validation data and evaluator
records: `validation_smoke` freezes the first two IDs, HumanEval/124 and
HumanEval/73, in lock order (2*K = 10 calls); `validation_24` freezes all 24
(24*K = 120). These counts are SC only; a separately requested matched one-call
CoT comparator adds one call per task. Do not pick smoke tasks by outcome or
silently replace failures. An explicit follow-up version may reuse validation
items with prior exposure recorded; it must preserve every original attempt.

Keep K a positive integer (reject booleans), default 5, fixed in each plan.
The first implementation uses one writer and sequential calls. Parallel workers,
training, public-example execution, generated tests, semantic clustering, judges
and synthesis are outside this adaptation.

## Versioned contract and compatibility

Proposed contract: `self_consistency_humaneval_ast_v1`, with a dedicated lock at
`configs/baselines/self_consistency_humaneval_v1.yaml`. It must record at least:

- `samples`, supported scopes and exact ordered membership hashes;
- prompt version/hash, request settings and extraction version
  `terminal_python_body_exact_v1`;
- grouping `python_ast_v1`, selection `plurality_then_first_sample_v1`,
  accepted completion reason `stop`, and invalid/missing-metadata policy;
- pinned Python implementation/version, source/dependency hashes and evaluator
  configuration/image/source identities;
- model `gpt-4o-mini-2024-07-18`, temperature 1, 2,048 output tokens,
  60-second timeout, context bound and all other provider request parameters;
- pricing evidence/check time, conservative reservation rule, rate-policy
  identity, one-worker scheduler and independently specified budget/call caps.

On implementation, update this adopted decision in `docs/EXPERIMENT_PROTOCOL.md`
and its new machine-readable lock together. This draft does not adopt a runtime
decision or alter `configs/baselines/final_test.yaml`. Keep historical
unsupported behavior, reasoning-mode schemas, graph methods and their fixed
`static_sparse` edges available under their original versions. Unknown
contracts/scopes must fail before provider construction.

Prefer an additive module, e.g. `src/self_consistency_humaneval.py`, and a
dedicated CLI, e.g. `experiments.self_consistency_humaneval`. Do not remove
the historical SC-code guard globally. Share pure prompt, parser, accounting
and evaluator helpers through explicit contract-aware adapters.

## Sampling, extraction and selection

### Fixed independent samples

Use slots `(plan_id, scope, task_key, sample_index)`, indices 0..K-1 fixed
before dispatch. Each request has empty history/inbox, `n=1`, the same model
settings and the exact rendered HumanEval CoT prompt bytes. Include the original
public scaffold/docstring examples unchanged; do not execute those examples.
Do not put sample IDs or diversity instructions in prompts, force a shared
deterministic generation seed, share outputs or reuse a standalone CoT response.

Commit each full provider completion before deriving a vote. Known invalid model
outputs consume their slots. Sample all K even after an invalid or apparent
consensus; explicitly freeze this SC rule in the new protocol entry. Operational
failure stops admission and leaves the task incomplete, with no aggregate yet.
Missing responses or unknown usage are not invalid votes. No early stop, extra
sample, automatic replacement/retry, repair or synthesis is allowed.

Use `MethodCompletion` metadata from the ledger, not the legacy four-field
`Completion`. Admission requires valid known usage and the expected model.
A refusal, `length` or `content_filter` result is a retained invalid sample.
Only an explicit `stop` can otherwise be parsed. Missing/unknown terminal
metadata is an operational protocol error: preserve evidence, stop dispatch
and require explicit review; never default it to success or retry it.

### Exact continuation contract

Accept optional reasoning before exactly one terminal fenced `python` block
and only whitespace after its closing fence. Reject empty, absent, multiple or
unclosed fences and trailing prose. Never send reasoning to AST grouping or
evaluation. Reuse the CoT prompt bytes; do not broaden extraction opportunistically.

Retain raw response and extracted body bytes. Call `parse_continuation()` with
the unchanged scaffold for syntax/structural analysis, but accept only if its
returned continuation is byte-for-byte equal to the extracted body. Excess
indentation that the shared parser would align is invalid under this contract.
Do not unparse an AST, strip headers, dedent, alter literals or add imports/helpers.

Also enforce body scope: the assembled module must preserve the scaffold's
top-level nodes, function signature/decorators and existing entry-point body;
only body statements within that entry point may be appended. Reject a
continuation that dedents into new top-level statements or redefines the entry
point, even if it compiles. Helpers/imports inside the function remain allowed.
Use synthetic scaffolds to test this guard. Syntax-only parse/compile is permitted;
host execution, imports or invocation of candidate code is prohibited.

Require a second parse to preserve the same bytes and structural key. This
fixed-point check is supplementary; it does not replace the byte-preservation
and scope checks. Freeze parser/guard versions and record exact failure reasons.

This stricter extraction/metadata contract differs from legacy CoT. A controlled
one-call CoT comparison must use the same prompt, metadata policy, extraction,
body guard, decoding and evaluator in a fresh plan. Label older comparisons as
contract-mismatched; neither rewrite their scores nor rerun them automatically.

### Deterministic AST plurality

For valid samples, use the shared `python_ast_v1` key: SHA-256 of the UTF-8
`ast.dump(ast.parse(scaffold + continuation), annotate_fields=True,
include_attributes=False)`. Pin the interpreter. Identifiers, literals and
docstrings remain significant; comments/formatting/source locations do not.
This does not certify behavioral equivalence, including source-introspection cases.

Group by structural key. Select the largest group, breaking group ties by the
lowest original sample index contained in each tied group. Select that group's
lowest-index candidate, preserving its exact extracted bytes. Completion order
must never matter. Do not break ties by hidden tests, code length, logprobability,
judges or lexicographic code order.

Record one selection reason, in this precedence order:
`no_valid` (0 valid), `single_valid` (1 valid), `all_distinct` (at least 2
valid and every group size 1), `tied_plurality` (multiple largest groups),
or `unique_plurality`. No valid sample yields
`unresolved_no_valid_program` and no selected code; it scores false.
A single valid sample wins regardless of invalid siblings.

Let V be valid count, D distinct groups and c1/c2 the largest/second-largest
group counts; c2=0 when only one group exists. Define vote margin c1-c2,
and tie=true iff at least two groups share c1. For V=0 use counts/margin zero,
tie=false and support fractions null; otherwise record c1/K and c1/V.
Report the share of tasks with c1>=2, all-distinct selections and selections
that differ from the earliest valid sample. These diagnose how often voting
changes selection without executing additional candidates. Use all tasks with
K committed responses as the common denominator, report numerator/denominator,
and exclude pending tasks. No-valid tasks contribute to that denominator but to
none of these three numerators. Treat support as a descriptive agreement
statistic, not a calibrated correctness probability.

## Durable evidence and offline scoring

The per-task state machine is:
`pending -> K responses committed -> aggregate committed -> scored`.
A task may instead remain operationally incomplete or await offline scoring.
Persist sample evidence and selection before loading evaluator records.

Each sample record binds slot/request hash, durable response-event hash, terminal
metadata, extraction/status, raw/extracted/accepted-code hashes and AST key.
An aggregate binds the plan/contract/task/scaffold hashes, ordered K response
hashes, group memberships/counts, diagnostics and selected slot/code/program hash.
A score binds aggregate hash, exact assembled-program hash, evaluator partition,
task-record hash, evaluator image/source/settings and detailed result status.

Verify this chain before accepting any saved outcome/score on resume, score or
report. Recompute deterministic derived records from the committed responses.
Missing, truncated, duplicated or mismatched journals, orphaned artifacts, extra
task IDs and stale scores must fail closed. Existence alone is insufficient.
Verify completed runs too; reporting must use exact planned keys rather than
glob and count arbitrary score files. Publish artifacts atomically; a crash
after response commit may recreate derived artifacts without new generation.

Use a public-only generation loader/checker. Current `final_cohort.check()`
reads references and the baseline `_run_locked()` loads them before generation;
do not call those private-reading paths inside the new generator. Offline
preparation may verify and hash private sources, but runtime generation/selection
receives only public tasks, plan metadata and committed public completions.
Test with private-reference/evaluator access denied until the scoring boundary.

Score only the selected program, after aggregate commitment, in the existing
pinned Docker evaluator; canonical solutions are never provided to it. Verify
task identity, scaffold and exact `test` or `validation` partition rather
than inheriting the local `split: validation` default. Confirm the evaluator's
own parse preserves the selected bytes and program hash. Record candidate
timeout/runtime/assertion/resource failures as false; infrastructure/cleanup
failures remain unscored and stop scoring pending review. No host fallback.
No-valid outcomes can be recorded false without running a program.

Provide credential-free `score` recovery for committed aggregates, independent
of live funding receipts, model availability or generation shutdown checks.
A separately invoked scoring retry may reevaluate the same committed program
after a documented infrastructure recovery; retain attempt history. It cannot
generate, reselection-vote, replace code or retry a known candidate failure.

## Launch, accounting and lifecycle interfaces

A fresh plan must snapshot code/dependencies/configuration and exact public
prompts, not merely hash settings. Bind selected IDs/order, parent membership
locks, K, all slot/request hashes, contract and evaluator identities in its ID.
Use a new root under `results/self_consistency_humaneval_ast_v1/`; immutable
plan and mutable run directories must be separate.

Proposed CLI operations (not implemented by this document):

- `prepare --scope ...` / `check`: keyless, offline, no receipt or provider;
  generate and validate the immutable plan without generating candidate answers.
- `authorize` / `generate`: explicitly funded launch only. Bind the receipt
  to phase (development/final_test), scope, plan/source/contract IDs, canonical
  output root, model, dollar cap, physical-call ceiling and expiration. The
  default call ceiling equals task_count*K; no replacement allowance is implied.
- `inspect` / `aggregate` / `score` / `report`: offline, no provider
  construction, credential reads or generation-side lifecycle gates. They verify
  provenance; aggregate/score may only derive artifacts from committed evidence.
  Existing verified artifacts are reused, not reevaluated by completed resume.

For a supplied scope, conservative maximum cost is the sum over its frozen
requests of input_bound*uncached_input_rate + output_cap*output_rate. Check
context/token bounds before launch and reserve each call before dispatch; a
budget cap may prevent completion and must not be presented as a sufficient
completion bound. Account in integer nano-USD, including every physical attempt,
known failed-call usage and held unknown exposure. Never silently raise a cap
or reuse a development/legacy receipt for the new final workload.

Wire an explicit corrected pacing policy into `Ledger.call(..., pacing=...)`
or an equivalent verified adapter. The current baseline passes no pacer and
its minimum-gap sleep alone does not enforce RPM/TPM. Use the recorded instance
ceilings (500 RPM / 200,000 reserved TPM / 0.12-second minimum start gap) only
within confirmed available account allocation; existing parallel studies must
not be assumed to have spare quota. Reserve prompt plus maximum output tokens,
retain in-flight capacity and audit rolling limits by actual dispatch times.

Resume reuses committed slots and performs no speculative retries. Changed K,
prompt/settings, source, membership, parser/selector or evaluator needs a fresh
plan and cannot silently continue an old run. This implementation does not
import prior responses or graft HumanEval scores into old study reports. A
future cross-study comparison/reuse requires its own provenance and cost review.
Existing numeric/option results can be referenced as separate historical evidence.

## Metrics, verification and completion

Primary result: **selected-program functional accuracy, K={plan.samples}**;
render the actual frozen K (default 5) and scope denominator. Show correct/80
and a percentage for a complete HumanEval test-80 run, and correct/2 or
correct/24 for the respective validation scope. This is one selected program
after K generations. Do not label it a one-call baseline,
oracle pass@K or full-164 HumanEval evaluation. Report validation separately.
Retain invalid/no-valid tasks in the denominator; unsupported legacy rows stay
unsupported under their original contract. Partial reports show planned,
responses-complete, selected, scored and pending counts plus correct/planned;
final accuracy remains unavailable until every task has a scoring disposition.

Report selection reasons/agreement, invalid reasons, known/held cost, physical
attempts versus logical slots, input/output/cached tokens, wall time and scoring
coverage by benchmark. Do not pool unlike benchmarks or treat a higher SC score
as a controlled benefit when the comparator's extraction/settings differ.

Implement and verify in these stages:

1. Contract, scope loaders and public-only runtime check path; new lock and
   protocol entry together. Assert exact ordered test-80, validation-2/24 and
   optional 580 identities, disjoint roles and K-derived call bounds.
2. Pure extraction/body-guard/AST-selector fixtures. Cover multiline strings,
   overindentation, tabs/CRLF, nested helpers, top-level escapes, refusals,
   length/filter stops, missing/unknown metadata, all grouping/tie reasons and K=1.
   Assert exact prompt equality to CoT and completion-order independence.
3. Sequential fake-provider execution with network/credentials blocked. Verify
   exactly K fresh contexts, no extra calls for invalids, metadata replay parity,
   actual rolling RPM/TPM reservations, context/budget stops and one-root receipts.
4. Crash/tamper tests at reservation, dispatch, response, aggregate and score
   boundaries. Verify unknown dispatch stays blocked, safe replay adds zero
   calls, completed replay verifies the journal, missing evidence is rejected,
   score provenance cannot be swapped, and scoring never constructs a provider.
5. Focused regressions: `tests/test_reasoning_modes.py`,
   `tests/test_baselines_final.py`, `tests/test_baseline_sample_recovery.py`,
   `tests/test_humaneval.py`, plus new `tests/test_self_consistency_humaneval.py`.
   Verify legacy unsupported/numeric/option behavior. Run container integration
   only with independent synthetic tasks; offline tests execute no final programs.
6. Produce a source-bound readiness record with pass/fail/skip evidence, membership,
   prompt/contract/evaluator hashes, rate/accounting checks and call/cost bounds.
   Missing container checks mean isolated readiness is incomplete, not passed.
7. Any later authorized validation smoke uses its frozen development scope and
   receipt. Retain failures; a method change creates a fresh version and evidence.
   Freeze the selected contract before any final generation/scoring. Final
   accuracy or poster/test observations cannot trigger tuning or another trial.

The design-only revision ended with this reviewed contract. The subsequent
implementation provides offline and isolated synthetic verification; real
validation evidence and final-test results remain separate milestones. Passing
fixtures establishes neither live accuracy nor a benefit from AST voting.
