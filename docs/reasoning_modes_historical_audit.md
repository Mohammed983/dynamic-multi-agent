# Historical single-agent prompt audit

Audited 2026-12-01 before implementing the new mode labels. This is a local
artifact inspection, not a new provider run or a rescore of historical answers.

The primary evidence is `results/gpt4o_mini_poc_v1/plan/` and its saved copy under
`run/plan/`, together with `run/generation.jsonl` and `run/scores.jsonl`.
Both manifests bind plan
`af10ac554715ef4bb94bc79fde265540dcf96ec79f6d0ad44649d5a523ab98fd`.
Both `prompts.jsonl` files have SHA-256
`337c401649ab3bf04751688b488668b4f49df6b752a9b41425d32138d36d6444`.
All 282 saved prompt content hashes were verified; all 283 request-start records
match their corresponding prompt hash. There are 282 response records, one failed
request, and 282 score records. This distinction matters for physical-call and
cost reporting.

The 150 numerical prompts request a concise solution explanation ending with a
numeric answer. The 100 option prompts request concise equations/checks, with a
150-word explanation limit and an explicit final option. None explicitly asks
for step-by-step reasoning. Classify these as **legacy concise-explanation
single-agent** results, separate from both the new direct-answer Vanilla and
explicit step-by-step CoT runs.

The 32 HumanEval prompts request only an indented function-body continuation,
prohibit prose, and ask the model to reason carefully about edge cases. Classify
these as **legacy direct-code / Vanilla-compatible**, retaining their original
prompt identity. They are not new controlled-comparison observations. No part of
this run is SC; a failed API attempt is not an independent CoT ensemble sample.

The saved run prompt files for `gemini_25_flash_lite_poc_v1`,
`gemini_31_flash_lite_poc_v1`, and `gemini_31_flash_lite_poc_v2` were also inventoried:
each has 282 prompts, with no explicit step-by-step wording in the instruction
prefixes. Their provider/configuration differs. This inventory does not establish
full request bindings or classify every prompt variant, and those runs are not
included in the GPT-4o-mini comparison. Other historical diagnostics remain
unclassified unless separately audited.

Historical bytes, names, hashes, scores, and reports are unchanged. New study
preparation copies and binds the exact existing cohort, but renders new versioned
prompts and creates fresh results. See [usage](reasoning_modes.md) for execution
and reporting.
