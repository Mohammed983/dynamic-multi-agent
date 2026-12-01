# Vanilla, CoT, and Self-Consistency implementation plan

Prepared: 2026-12-01. Status: implemented offline; no live comparison performed.

Implementation update (2026-12-01): implemented in the subsequent user-authorized
task. See [usage](reasoning_modes.md) and the
[historical audit](reasoning_modes_historical_audit.md). The original scope and
acceptance criteria below are retained as the implementation contract.

This document originally recorded planning only, based on read-only inspection
of source and historical local artifacts. Implementation was authorized separately
in the subsequent task. Neither this plan nor its implementation authorizes live
API calls or spending.

## 1. Agreed scope

Define three explicit experimental modes using shared generation, dataset,
accounting, and evaluation infrastructure:

- **Vanilla:** one agent, one direct answer; no requested explanation or explicit
  step-by-step reasoning.
- **CoT:** one agent, one response explicitly prompted to reason step by step,
  followed by its final answer or code.
- **Self-Consistency (SC):** independently sample the exact CoT prompt K times,
  normalize the final answers, then aggregate locally by voting. Default K = 5;
  make K a positive integer configuration parameter frozen into the plan.

Vanilla and CoT cover GSM8K, AQUA-RAT, Multi-Arith, SVAMP, MMLU, and HumanEval.
SC covers the first five; HumanEval SC is deferred and must be reported as not
applicable, never as zero accuracy. Reject configurations requesting SC HumanEval
before provider initialization.

Reuse the existing frozen GPT-4o-mini validation cohorts: 50 questions each for
the five numerical/option benchmarks and all 32 HumanEval tasks. Preserve exact
ordered IDs, question bytes, references, source revisions, overlap exclusions,
MMLU subject selection, and provenance. Do not reselect the cohorts after seeing
results or regenerate membership using a different sampling algorithm.

Retain the frozen GPT-4o-mini snapshot `gpt-4o-mini-2024-07-18`, temperature 1.0,
2,048 output-token cap per call, timeout and pacing configuration, and the existing
backend and evaluator. Freeze settings in each new plan. Recheck provider access,
supported request parameters, current rates, and lifecycle before a future live
run; this planning audit makes no new claims about their current availability.

## 2. Historical prompt audit and classification

The current source builds POC prompts with `Agent.build_prompt()` in
`src/agents.py`, called by `src/single_agent_poc.py:_build()`. It selects `default`
for numerical/code tasks and `concise_option_v2` for options. Source alone is not
proof of historical requests, so the saved run was inspected separately.

Audited GPT-4o-mini artifacts:

- `results/gpt4o_mini_poc_v1/plan/{manifest.json,questions.jsonl,prompts.jsonl}`.
- The corresponding copies under `run/plan/`, plus `run/generation.jsonl` and
  `run/scores.jsonl`.
- Plan identity:
  `af10ac554715ef4bb94bc79fde265540dcf96ec79f6d0ad44649d5a523ab98fd`.
- Both prompt files have SHA-256
  `337c401649ab3bf04751688b488668b4f49df6b752a9b41425d32138d36d6444`.
  Every saved prompt's content hash was verified. All 283 `request_started`
  events match the saved prompt hash for their question. The journal contains
  282 response events and one failed request; there are 282 score records.
  Response count must not be substituted for physical API call count.

Observed instructions across all saved questions:

- GSM8K, Multi-Arith, SVAMP: “Give a concise solution explanation and end with
  #### <numeric answer>.” All 150 prompts use this instruction.
- AQUA-RAT and MMLU: request a concise explanation of at most 150 words of
  essential equations and checks, ending with `Final answer: X`. All 100 option
  prompts use this strategy, with their respective A–E/A–D label sets.
- HumanEval: all 32 request only an indented function-body continuation, forbid
  explanatory prose, and include “Reason carefully about edge cases.”
- No prompt explicitly asks for step-by-step reasoning. These counts concern
  instructions, not whether the model happened to produce reasoning.

Classification after this audit:

- Retain numerical/option results as **legacy concise-explanation single-agent**
  results. They do not satisfy the new direct-answer Vanilla contract or the
  explicit step-by-step CoT contract.
- HumanEval is compatible with the broad one-call, direct-code Vanilla definition;
  label it **legacy direct-code / Vanilla-compatible**. Its exact wording differs
  from the proposed new template, so retain its historical prompt identity and
  keep it separate from the new controlled comparison.
- None of this run is SC. Do not infer SC from the extra failed physical attempt,
  or infer CoT from model output style or the generic “reason carefully” wording.
- Do not rewrite historical manifests, prompt files, hashes, scores, or summaries
  to assign new mode identities. Generate new results for the controlled study.

Additional inventory: saved `run/plan/prompts.jsonl` files for
`gemini_25_flash_lite_poc_v1`, `gemini_31_flash_lite_poc_v1`, and
`gemini_31_flash_lite_poc_v2` each contain 282 prompts, with no explicit
step-by-step instruction in their instruction prefixes. They use different
models and are outside this GPT-4o-mini comparison. This limited inventory does
not classify every Gemini variant or historical diagnostic. Any later reuse of
those results requires its own prompt, request-binding, and settings audit;
uninspected artifacts remain unclassified.

## 3. Frozen prompting contracts

Add versioned mode-specific prompt templates without changing legacy `Agent`
defaults or historical prompt-style semantics. Keep the original question,
scaffold, and answer-format contract identical across applicable modes. Store
exact rendered prompts and hashes, not just template names.

Proposed numerical and option instructions:

- Vanilla: “Return only the final answer. Do not include an explanation.” End with
  `#### <numeric answer>` for numerical tasks or a separate `Final answer: X`
  line for options. Supply the correct A–E or A–D label set.
- CoT: “Reason step by step, then give the final answer.” Use the same final
  markers and option labels as Vanilla. Do not retain the legacy option-only
  150-word explanation restriction; use the common 2,048-token output cap.
- SC: reuse the **exact rendered CoT prompt bytes** for the same question.
  Do not add sample IDs, agent IDs that vary by sample, voting instructions,
  alternative roles, or diversity hints to the request. Put sample identifiers
  only in local metadata. Assert CoT/SC prompt-hash equality during preparation.

Each SC sample uses a fresh request with empty history and inbox, `n=1`, and the
same model and sampling settings as CoT. No shared reasoning, peer messages,
self-revision, synthesis, or previous sample output enters any request. Do not
force a shared deterministic provider seed across samples. Independence is an
experimental sampling procedure, not a promise that responses will differ.

Run the standalone CoT response separately from all SC samples. Do not reuse it
as SC sample zero; each mode then has explicit, independently attributable costs.
The local cohort selection seed remains distinct from generation sampling.

## 4. HumanEval Vanilla and CoT

Vanilla requests only the indented function-body continuation, with no explanation,
header repetition, or Markdown. CoT explicitly requests step-by-step reasoning
before exactly one final fenced Python block containing that same continuation.
Reasoning and code share the existing per-response output cap.

Introduce a versioned CoT envelope extractor: accept prose before exactly one
terminal fenced `python` block; preserve the block's indentation and code bytes;
allow only whitespace after the closing fence. Reject absent, multiple, unclosed,
or ambiguous fences, trailing prose, and empty code. Document this grammar in the
prompt. Do not guess a code region from arbitrary reasoning text.

Pass only the extracted continuation to existing
`parse_continuation(original_scaffold, continuation)`, then use the existing
isolated functional evaluator and original scaffold. Never pass reasoning to the
evaluator, run generated code on the host, repair indentation, rewrite the code,
or select candidates using hidden tests. Persist raw response, extracted code,
extraction/syntax status, and code hash separately. Token/cost accounting includes
the entire response, including reasoning and delimiters.

The current `parse_continuation()` accepts raw code or one enclosing fence and
rejects prose before code; passing the CoT response directly to it is insufficient.
Malformed output is an incorrect candidate. Evaluator infrastructure failure is
an unscored operational failure, recoverable offline from the durable candidate
without another generation call. HumanEval SC remains out of scope.

## 5. Normalization, voting, and accuracy

Use one versioned final-answer extraction and normalization contract across
Vanilla, CoT, and SC for each non-code format. Require the final marker defined
above; do not accidentally extract an intermediate number from CoT reasoning.
Reuse existing number normalization and option validation where suitable. Keep
historical permissive parser behavior intact under its existing version.

For SC, each of the K committed responses contributes at most one valid normalized
answer. Invalid/refused/truncated responses contribute no vote and retain their
raw output and failure status. Count frequencies of valid answers:

- A unique highest count wins (plurality; an absolute majority is not required).
- Equal highest counts produce `unresolved_tie`, with no tie-breaker.
- Zero valid answers produce `unresolved_no_valid_answers`.

Examples: A,A,B,C,D resolves to A; A,A,B,B,invalid is unresolved; five invalid
responses are unresolved. A single valid answer among invalid responses wins;
record valid-vote count so this weak agreement remains visible.

The current `majority_vote()` and `majority_vote_options()` break ties numerically
or alphabetically. Add a separate versioned SC aggregator; do not reuse these
helpers unchanged or alter their historical behavior.

Report accuracy as correct final answers divided by the full frozen applicable
cohort. Unresolved SC outcomes and invalid completed outputs count as incorrect.
Do not drop them or report accuracy only among resolved answers. Report ties,
zero-valid outcomes, invalid samples, vote histograms, and vote margins separately.
Pending requests or transport failures are operational incompleteness, not invalid
model votes: retain fixed sample slots, stop for explicit recovery as required,
and label partial-run accuracy provisional. Do not finalize an SC aggregate
until all K response slots are committed. Report generation/scoring coverage and
infrastructure failures so incomplete runs cannot masquerade as final results.

## 6. Accounting and planned request volume

With the frozen cohorts and K = 5:

- Vanilla: 282 nominal generation calls.
- CoT: 282 nominal generation calls.
- SC: 250 questions × 5 = 1,250 nominal generation calls.
- Total: 1,814 nominal calls, excluding additional physical recovery attempts.
  For configurable K the total is `564 + 250*K`.

Do not stop SC sampling early after an apparent consensus or replace invalid
answers with extra samples. Smoke questions are a frozen subset of these totals,
not additional questions or free repeat attempts. Aggregation uses no API calls.

Persist and report per mode, benchmark, item, sample, and physical attempt:
input tokens, output tokens, cached input tokens where known, request starts,
responses, failures, usage completeness, and total inference cost. Distinguish
logical sample counts from physical API attempts. Include all attributable failed
attempts and recovery costs in each mode's totals, including reasoning tokens
reported as output usage. Do not substitute estimates for provider usage.

Reuse integer nano-USD accounting and frozen price evidence. Known attempt cost
is `(input - cached_input)*input_rate + cached_input*cached_rate +
output*output_rate`. Report known cost plus unresolved reserved exposure when
usage is unknown; never represent unknown usage or spend as zero. Local voting
has zero incremental API cost; report evaluator compute separately if measured.

Recompute prompt bounds and per-call output reservations for the new templates
and K before any run. Extend durable reservation and budget enforcement across
every mode and sample. The old $1 POC authorization/budget must not silently be
reused or increased for this expanded study. Produce a concrete future cost bound
and require a new authorized study budget before live execution. Keep existing
model/access, credential handling, explicit recovery, and no-automatic-retry
guards. Cached discounts may affect observed cost but not conservative dispatch
reservations. No rate lookup or live cost estimate is needed to write this plan.

## 7. Shared implementation and artifact design

1. Add explicit mode, template/extractor/aggregator versions, K, applicable
   benchmarks, cohort binding, and sampling settings to a new versioned plan
   contract. Validate these on prepare, inspect, score, report, and resume.
2. Extend the POC orchestration through shared helpers or a dedicated reasoning
   modes entry point. Reuse `src/openai_client.py`, frozen cohort loading,
   accounting, and scoring. Three separate backends or evaluators are unnecessary.
3. Bind the cohort to the audited existing public-question/reference files and
   their hashes. Freeze new prompts separately; never rebuild or overwrite the
   old plan to accommodate changed source hashes or templates.
4. Generalize the one-slot journal into versioned `(mode, benchmark, item_id,
   sample_index)` slots, with separate physical attempt IDs. Enforce exclusive
   writers and a shared study budget. Resume only missing slots; retain unknown
   attempt reservations. Reject changed K, prompts, model, prices, or cohort.
5. Persist each response before parsing/scoring. Store extraction and SC
   aggregation as separate deterministic artifacts bound to response hashes.
   Interrupted voting or scoring resumes offline without regenerating responses.
6. Preserve legacy schema behavior. Do not retrofit new slot identities into
   historical journals, weaken existing hash checks, or change multi-agent,
   communication, controller, or code-synthesis behavior.
7. Store new private plans, runs, accounting, scores, and reports in a fresh
   `results/reasoning_modes_v1/` study directory. Add a readable historical audit
   artifact during implementation, with the evidence above and explicit scope.

The eventual CLI should expose mode selection and configurable `--samples` for
SC (default 5), plus prepare/check/run/inspect/score/report operations. Reject
sample-count flags for Vanilla/CoT rather than silently ignoring them. These are
proposed interfaces, not commands implemented by this plan.

Report per-benchmark accuracy, fixed denominators, unresolved/invalid counts,
coverage, input/output tokens, physical API calls, and total inference cost for
each mode. Compare all three modes on the shared five-benchmark cohort and report
HumanEval separately for Vanilla/CoT. Any pooled six-benchmark Vanilla/CoT result
must be labeled separately from the five-benchmark SC comparison. Retain known
cross-benchmark overlap caveats and label results as validation experiments.

## 8. Implementation order and acceptance checks

Implement in this order: versioned contracts and cohort binding; prompt templates
and extractors; sample-slot execution and accounting; SC aggregation; shared
scoring/reporting; CLI/config documentation. Then run focused offline tests and
relevant regression checks. Writing this plan runs no implementation tests.

Required acceptance checks for the future implementation:

- Vanilla contains no requested explanation/step-by-step instruction; CoT does.
  Exact CoT/SC prompt bytes and hashes match for every shared question.
- Vanilla/CoT make exactly one nominal call per item; SC makes exactly K,
  with fresh contexts and no extra aggregation/synthesis calls or output reuse.
- Cohort identity, order, references, and exclusions remain identical to the
  frozen study; references and hidden tests never enter generation prompts.
- SC handles unique plurality, ties, zero-valid samples, mixed valid/invalid
  responses, equivalent normalized numbers, correct option labels, and K = 1.
  Unresolved outcomes count as incorrect under the full cohort denominator.
- HumanEval CoT reasoning never reaches the evaluator. Validate indentation,
  ambiguous/missing fences, syntax failures, and unchanged scaffold assembly;
  prohibit SC HumanEval at configuration validation.
- Crash/resume at reservation, dispatch, response commit, aggregation, and
  evaluation boundaries neither loses attributable cost nor duplicates completed
  slots. Changed K or prompt identity prevents resume. Unknown usage remains
  reserved; failed requests count toward physical-call totals.
- Known input/output usage and cached rates reconcile from attempt to item,
  benchmark, mode, and study. Full default nominal totals are 282/282/1,250;
  additional failed/recovery attempts remain visible.
- Existing legacy prompt, parser, tie-breaking, one-slot execution, historical
  inspection, and multi-agent regression behavior remains compatible.
- Prepare/check/inspect/score/report and completed resumes do not initialize a
  provider or read credentials. Scripted backends cover generation tests; container
  integration is reported separately when its existing runtime is available.

Completion of implementation means these offline contracts are verified and a
fresh plan with frozen prompts and conservative costs is reviewable. It does not
by itself authorize or claim a live experiment.
