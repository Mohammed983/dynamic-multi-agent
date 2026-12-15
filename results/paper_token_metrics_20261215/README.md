# Token metrics for paper Table 4

This committed packet contains everything needed to replace the paper's
**physical calls** column with **tokens**, without model inference, code scoring,
private logs, credentials, checkpoints, or access to the collection machine.
It covers all twelve methods currently in Table 4. ReWire MLP is absent from
that table and its separate reported token figures remain in `MLP_REPORT.txt`.

## Use in Overleaf

Copy `table4_tokens.tex` to Overleaf and insert it with
`\input{table4_tokens}`. It preserves the original four-column structure:
method, mean validation seconds/question, **total known final-test tokens**,
and total known final-test inference dollars. It requires `booktabs`, as do
the paper's existing tables.

For separate input/output averages, use `table4_tokens_per_question.tex` instead.
This is a wider `table*` with input tokens/question, output tokens/question,
total tokens/question, and dollars/question. Choose one of the two versions;
they are alternative presentations of the same saved data.

`summary.json` contains exact unrounded totals, per-question averages, API-request
counts, unknown-attempt counts and held exposure, and all six benchmark groups
for every method. There is no need to reconstruct tokens from dollars.

## Definitions and scope

- Input and output counts are provider-reported. Total tokens = input + output.
  Cached input is a subset of input; do not add it again.
- Token/cost totals cover the frozen **580-question final test per method**:
  100 each GSM8K, AQUA-RAT, Multi-Arith, SVAMP, and MMLU; 80 HumanEval.
  Per-question averages divide by 580, including incorrect and invalid outcomes.
- Training, development, poster runs and the separate timing study are excluded
  from final-test token/cost totals.
- The seconds column comes from the **separate single-worker validation timing
  study**, 120 measured questions per method. It is not measured on the 580 test
  trajectories and is not inferred from token usage.
- Self-Consistency combines the legacy answer run on 500 supported tasks with
  the separately completed opt-in AST HumanEval run on 80 tasks. Its 2,900
  requests and costs include both contracts. Legacy unsupported code records
  remain unchanged.
- Original responses imported into recovery runs are counted once, by method
  and logical call slot. Earlier completed ST-EVO and TodyComm responses are
  included from their original journals.
- Known-usage failed attempts are included. Unknown-usage failed attempts have
  **unknown token counts**, not zero tokens. A dagger marks methods whose known
  token totals are lower bounds. Their retained request counts and held dollar
  exposure remain in `summary.json`.
- Historical unknown research-method attempts are preserved at method level,
  without inventing their benchmark/question allocation. Per-benchmark research
  subtotals cover known usage; consult method-level unknown exposure as well.
- Dollar figures reproduce the saved pricing: $0.15/million uncached input,
  $0.075/million cached input, and $0.60/million output tokens. They are known
  inference costs, excluding training and held unknown charges.
- The five research methods are controlled adaptations; this export does not
  change their scores or establish original-paper reproduction. DySCo remains
  excluded from the paper scope under the already disclosed later decision.

## Supporting evidence and verification

`per_question_usage.jsonl` publishes 6,960 unique method/question records
(12 x 580) with token counters, known costs and counts. It contains no prompts,
generated answers, references, hidden tests, operator receipts or credentials.
Its derived evidence digest binds the underlying saved usage records; the
original large/private response journals are not required to rebuild the table.

`provenance.json` pins this export's membership, source journal digests/heads,
read-only recovery-database event head, input packet digest, timing source,
and previously reported accounting totals. Export checks verified original
journal linkage and content-addressed recovery response files, de-duplicated
imports, and exactly reconciled costs against the retained completion audit.
This is an offline usage/accounting check, not a new full receipt, journal-chain
or functional scoring audit.

From a fresh clone, with standard Python 3 only:

```sh
python3 docs/build_paper_token_table.py
```

This verifies the committed packet, all twelve accounting totals, membership,
token identities and all 72 benchmark groups, then deterministically regenerates
`summary.json` and both LaTeX variants. It never calls a provider or runs task
programs. The read-only exporter for the original collection machine is
`docs/export_paper_token_metrics.py`; only that exporter needs the local original
journals and PyYAML. A paper writer does not need to run it.
