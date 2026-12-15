# HumanEval Self-Consistency support plan

Prepared December 11, 2026. Status: proposed implementation contract; planning
only. No executable settings, dataset locks, historical results, funding receipts,
or runtime support change with this document. No paid inference is authorized.

Read [the experiment protocol](EXPERIMENT_PROTOCOL.md) first. The older
[reasoning-mode plan](reasoning_modes_implementation_plan.md) deferred HumanEval
SC; its historical requirements and artifacts remain intact. This proposal adds
an opt-in code adaptation to the current held-out baseline lifecycle.

## Intended behavior

For each HumanEval task, independently sample the existing HumanEval CoT prompt
K times (default 5). Extract and statically validate each function-body
continuation, group valid programs by their Python AST, and select one existing
candidate from the largest group. Commit that selection before loading hidden
tests. Evaluate only the selected program with the pinned isolated evaluator.

Label this method **Self-Consistency with AST agreement**. AST equality is a
syntactic proxy: differently written correct solutions may split their votes,
and repeated incorrect solutions may win. This adaptation does not establish
semantic equivalence or official-paper reproduction. It requires no learned
controller, judge, synthesis call, public-example execution, or candidate repair.

## Current implementation boundaries

- `src/baselines_final.py`: `configuration()` pins HumanEval SC to unsupported;
  `slots()` returns no calls; `execute_item()` emits unsupported outcomes.
  `_single()` already samples the CoT prompt but its generic answer aggregator
  must not be used to compare code strings.
- `src/reasoning_modes.py`: direct SC code rendering is rejected. CoT already
  supports reasoning followed by exactly one terminal Python code fence and
  returns a parsed continuation with structural metadata. Historical development
  mode counts and reports still describe the old 282-question cohort.
- `src/code_support.py`: `parse_continuation()` supplies a structural key from
  the assembled program AST without executing it. It can align excess body
  indentation; that existing transformation must be explicit in the new contract.
  `code_vote()` is documented as a structural feature helper, not a final-program
  selector; add a separate versioned selector rather than changing its meaning.
- `_score_code()` already binds the test evaluator task to its public scaffold.
  The final runner, progress launcher, plan checks, call bounds and reporting all
  need to recognize the new opt-in contract without changing legacy plans.

## Proposed frozen method contract

Use a new contract ID, `self_consistency_humaneval_ast_v1`, in a separate
machine-readable lock (proposed path `configs/baselines/self_consistency_humaneval_v1.yaml`).
During implementation, record this adopted decision in
`docs/EXPERIMENT_PROTOCOL.md` together with that lock. Keep
`configs/baselines/final_test.yaml` and historical unsupported behavior available
under their original profile. Reject unknown versions or incomplete contracts.

Freeze K, prompt/extractor/grouping/selection versions, Python version, model,
temperature, output cap, timeout, evaluator image/configuration, source snapshot,
cohort identities, rate policy, pricing evidence and budget in each fresh plan.
Initially retain the baseline model `gpt-4o-mini-2024-07-18`, temperature 1,
2,048 output tokens and 60-second timeout. Existing pricing is planning evidence;
confirm access and current pricing before any separately authorized live run.

### Independent sampling and extraction

1. Create exactly K fixed sample slots per task, each with empty history, `n=1`,
   and the exact rendered standalone CoT prompt bytes. Sample indices are local
   metadata. Never reuse the standalone CoT response or share candidate outputs.
2. Consume all K slots, including invalid model outputs. No early stopping,
   replacement samples, automatic retries, or synthesis calls.
3. Reuse the CoT terminal-fence envelope: optional preceding reasoning, exactly
   one fenced `python` block, and only whitespace afterwards. Reasoning never
   enters AST grouping or functional scoring. Reject ambiguous, empty, malformed,
   refused, filtered and truncated outputs; retain their raw response and usage.
4. Pass the extracted body through `parse_continuation()` with the unchanged
   scaffold. Freeze its existing indentation alignment as part of this version;
   retain both extracted bytes and parsed continuation with their hashes. Require
   the returned continuation to parse again to identical bytes and structural key.
   Add no other indentation repair, header removal, rewriting or semantic fixes.
5. Preserve response finish reason and refusal metadata through `ReplayBackend`
   and replay. The current `_single()` passes `finish_reason=None`; the new path
   must not accidentally admit truncated code merely because it parses.

### AST grouping and deterministic selection

Group valid samples by the existing `python_ast_v1` key: SHA-256 of
`ast.dump(ast.parse(scaffold + parsed_continuation), annotate_fields=True,
include_attributes=False)`. Pin the interpreter and source implementation.
Whitespace/comments and source locations do not distinguish groups; identifiers,
constants, statement structure and docstrings remain significant. Do not rename
variables, reorder code, infer equivalence or execute programs to form groups.

The largest group wins by plurality. If groups tie, select the group containing
the lowest original sample index; within the winning group select its lowest
sample index. Record ties explicitly. This rule also covers all-distinct programs
and K=1. One valid sample among invalids wins. If none are valid, emit
`unresolved_no_valid_program` with no selected program; score it false.
Numeric/option tie policies remain unchanged.

Persist per-slot validity, extraction/syntax status, code hash and structural key;
group membership/counts; valid count; top count and margin; tie flag; selected
slot, continuation and hashes. Bind the aggregate to all K committed response
hashes and the contract ID. Candidate completion order must not affect selection.

## Membership, evaluation and reporting

The final target remains `configs/final_test_sample_580.yaml`: 500 numeric/option
questions plus all 80 HumanEval v2 test tasks in frozen order. The parent 2,286
pool, MMLU test-153 lock, poster membership and hashes remain unchanged. Never
substitute the historical 50-task HumanEval test or 32-task validation cohort.
Active HumanEval roles remain 60 train / 24 validation / 80 test.

Keep references and hidden tests outside generation, parsing and selection.
Durably commit the aggregate before resolving evaluator records. Verify exact
v2 test membership and scaffold equality, then execute only the selected program
inside the existing pinned container. Never run generated code on the host or
choose whichever sample passes a hidden test. Evaluator infrastructure errors
remain unscored and recoverable offline from the saved selection.

Report HumanEval selected-program functional pass@1 over all 80 tasks, including
invalid/unresolved outcomes as false. This is one selected output after K
generations, not an oracle pass@K or a one-call baseline. Report per-benchmark
coverage, invalid samples, ties, no-valid outcomes, vote histograms, physical
calls, tokens, known cost and held unknown exposure. Partial runs stay provisional;
infrastructure failures must not silently shrink the denominator. Historical
unsupported outcomes remain unsupported under their old contract.

## Execution, cost and provenance

At K=5, HumanEval adds 80*5 = 400 nominal calls. A fresh six-benchmark SC run
requires 580*5 = 2,900 calls, compared with 2,500 for the five supported benchmark
portion of the current sample plan. A separate full v2 validation run would use
24*5 = 120 calls. These are workload counts, not spending authorization.

Reuse the shared ledger, exclusive writer, atomic reservations and corrected
account-wide rate allocation. Recompute conservative prompt/output reservations
and total cost bounds for the added slots. Do not infer extra budget from an
existing receipt. Unknown usage or unresolved dispatch stops new generation and
retains its reservation; known invalid responses consume their slot and cost.

Prepare fresh plans and source snapshots in a new output root, proposed
`results/self_consistency_humaneval_ast_v1/`. Bind all response, aggregate and
score artifacts to their plan and source identities. Existing plans, journals,
unsupported outcomes and hashes must never be overwritten to enable code SC.
Reject resume across changed K, prompts, grouping, tie rule, cohort, settings,
source or evaluator. Partial replay reuses committed samples; completed replay
creates no provider, new reservation or inference request.

Default preparation should create a fresh complete 580-question plan. If earlier
five-benchmark responses are later reused, require a separately reviewed,
hash-bound reuse manifest with exact prompt/settings/slot parity and explicit
cost attribution; do not copy old journals into the new contract implicitly.

## Implementation sequence and acceptance

1. Add the opt-in lock and protocol entry, versioned plan validation and exact
   membership/call-bound checks. Preserve legacy unsupported paths and the old
   development runner's cohort contracts.
2. Add the code-specific extractor/selector and per-sample evidence. Route SC
   code through the exact CoT prompt and carry finish/refusal metadata durably.
3. Extend final preparation, execution, scoring, reporting and progress CLI to
   opt into the new profile. Require a fresh plan-bound receipt for live work;
   keep preparation/check/report/replay credential-free.
4. Add offline tests for CoT/SC prompt equality, exactly K independent calls,
   malformed envelopes, truncation/refusal, parser fixed points, equivalent ASTs,
   structurally distinct programs, unique plurality, ties, K=1 and zero valid.
5. Test crash/resume after response commit, aggregate commit and scoring;
   response/hash tampering; changed settings; unknown usage; no duplicate calls;
   selected-code/scaffold binding; and zero hidden-test access before selection.
   Confirm completion-order independence and unchanged numeric/option behavior.
6. Run focused regressions in `tests/test_reasoning_modes.py`,
   `tests/test_baselines_final.py`, `tests/test_baseline_sample_recovery.py`,
   `tests/test_humaneval.py`, plus new code-SC tests. Run available isolated
   container integration with independent toy tasks; report unavailable container
   checks explicitly. Offline fixtures must not execute final-task programs.
7. Produce a readiness record with test evidence, source/lock hashes, exact
   80-task membership and 400/2,900 call bounds. Any live operational smoke must
   be separately authorized on a frozen validation subset with its own budget;
   do not tune on test/poster scores or silently regenerate failed items.

Implementation is complete when the new offline path and fresh plan pass these
checks. Live validation evidence and final-test execution are separate milestones.
