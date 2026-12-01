# Single-agent GPT-4o-mini sanity check

Implementation status: restored to the original OpenAI-only POC after the separate
Gemini study. Offline SDK-fixture and regression checks verify the restoration;
no live OpenAI requests or funding checks were made during the revert. The account
requires explicit funding confirmation before a live run.

This workflow measures one-answer baseline accuracy on validation data. It does
not train the controller or test whether communication helps. Existing Gemini,
multi-agent, synthesis, snapshot, and paired-collection behavior is unchanged.

## Study settings

Use the explicit config `configs/gpt4o_mini_single_agent_poc.yaml` (the CLI default):

- Exactly `gpt-4o-mini-2024-07-18`; no model fallback.
- 50 validation questions each for GSM8K, AQUA-RAT, Multi-Arith, SVAMP, and MMLU;
  all 32 HumanEval validation tasks: **282 nominal generation calls**.
- One agent, one answer, 2,048 maximum output tokens, temperature 1.
- No communication, voting, self-revision, synthesis, or execution feedback.
- MMLU selects one question per subject until 50 subjects are represented. The
  frozen audit names the seven omitted subjects when all 57 are eligible.
- Fixed 12-item smoke subset (two per benchmark), followed by the other 270.
- $1 study-wide application budget including smoke, retries, and earlier attempts.
  No automatic retries; unknown usage retains its maximum cost reservation.
- HumanEval evaluates the generated function body directly in the existing
  isolated local container, with hidden tests confined to the evaluator.

The fixed snapshot is documented for shutdown January 14, 2027. The run command
refuses to dispatch on or after that date. Recheck official access/rates before
executing; the code does not claim to discover account balances or invoice totals.

## Work that can be done without money or a key

Install the declared dependencies into the existing environment when ready:

```sh
.venv/bin/python -m pip install -r requirements.txt
```

Only `fetch` downloads public datasets. It sends no OpenAI request, does not read
`.env`, and does not use a Hugging Face token. Other preparation/checking uses
the pinned local caches and existing prepared artifacts:

```sh
.venv/bin/python -m experiments.single_agent_poc fetch --config configs/gpt4o_mini_single_agent_poc.yaml
.venv/bin/python -m experiments.single_agent_poc prepare --config configs/gpt4o_mini_single_agent_poc.yaml --output results/gpt4o_mini_poc_v1/plan
.venv/bin/python -m experiments.single_agent_poc check --plan results/gpt4o_mini_poc_v1/plan
```

If dependencies, sources, or prepared artifacts are missing, preparation stops
with a setup error instead of substituting questions. Arithmetic, MMLU, and
HumanEval must already have valid preparations at the configured paths. The new
native GSM8K/AQUA cache is separate from historical diagnostic caches; an explicit
fetch may therefore be needed even if old diagnostics once ran.

Preparation excludes native validation question texts duplicated in training/test
and retains a deterministic representative of duplicate groups. Existing prepared
benchmark exclusions remain unchanged. Source hashes, exact prompts, references,
subject selection, known selected cross-benchmark duplicates, installed package
versions, and source-code identity are frozen. With the default dataset contracts
the expected counts are 282; inspect actual counts before execution.

The completion marker is `plan/manifest.json`, written last. Never reuse an
incomplete output directory. Source/dependency changes require a freshly prepared
plan; do not patch historical hashes. Install dependencies before preparing the
final plan so installing the OpenAI SDK later does not invalidate its version record.

Prompt-token reservations use UTF-8 byte length plus 1,024 framing tokens for a
single plain user message, and the maximum output allowance at uncached standard
prices. These are conservative reservations, not measured usage. Preparation
refuses a cohort whose initial reservations exceed $1. Subsequent responses use
provider token counts and cached-token evidence when present; unexpected token
bounds/model identity or missing response usage halt further generation.

## External setup before live requests

An API key does not imply a funded account. While the account still shows $0 with
no active credits, **do not create an authorization claiming funding is confirmed**.
The run command without an authorization stops before loading credentials or
initializing a provider. Preparing and inspecting remain available.

Once funding or claimed API credits are actually active:

1. Confirm the API project, model access, current token rates and account limits.
   The provided rates are $0.15/million input, $0.075/million cached input, and
   $0.60/million output tokens. Freeze changed rates in a fresh config/plan.
2. Keep `OPENAI_API_KEY` in the ignored repository `.env`, or the process
   environment. Do not put it in CLI arguments, config, receipts, or logs. The
   client uses the official endpoint and zero SDK retries.
3. Start the existing Colima/Docker runtime explicitly and verify its pinned image:

```sh
.venv/bin/python -m experiments.humaneval_runtime preflight
```

The POC also checks the evaluator before a stage containing HumanEval, before
spending on the stage. It does not start a VM, pull/build images, mount your
workspace, or fall back to running candidate code on the host.

## Smoke authorization and run — only after funding is working

The `authorize` command is an **operator assertion**, not an account-balance API.
It writes an ignored receipt binding the plan, stage, model, and entire $1 study
limit. It performs no generation. A receipt expires after one hour; refresh it
only after confirming access/funding again. It is not a Gemini free-tier receipt.

```sh
.venv/bin/python -m experiments.single_agent_poc authorize --plan results/gpt4o_mini_poc_v1/plan --output results/gpt4o_mini_poc_v1/smoke_approval.json --funding-confirmed
.venv/bin/python -m experiments.single_agent_poc run --plan results/gpt4o_mini_poc_v1/plan --output results/gpt4o_mini_poc_v1/run --stage smoke --authorization-file results/gpt4o_mini_poc_v1/smoke_approval.json
.venv/bin/python -m experiments.single_agent_poc inspect results/gpt4o_mini_poc_v1/run
```

Smoke stops after its 12 calls and offline scoring. Review formatting, invalid or
truncated responses, evaluator health, actual usage, errors, and budget. Do not
replace questions because their answers are easy, difficult, or unfavorable.
Compatible successful smoke generations count toward the 282 and are not rerun.

If funding is still unavailable despite an operator assertion, the first failed
provider request stops the run. The error is sanitized; there is no retry storm
and no automatic billing change. Inspect the failure before explicitly recovering.

## Remaining questions — after reviewing smoke evidence

```sh
.venv/bin/python -m experiments.single_agent_poc authorize --plan results/gpt4o_mini_poc_v1/plan --output results/gpt4o_mini_poc_v1/remaining_approval.json --funding-confirmed --stage remaining --smoke-reviewed
.venv/bin/python -m experiments.single_agent_poc run --plan results/gpt4o_mini_poc_v1/plan --output results/gpt4o_mini_poc_v1/run --stage remaining --authorization-file results/gpt4o_mini_poc_v1/remaining_approval.json --resume
```

Changing prompts/settings requires separate plans/results. Repeated attempts on
the same run never reset its budget. A new directory is a new study, not a way to
erase account-level charges from an earlier one. Local reservations bound this
workflow's planned spending; other programs using your API account remain separate.

## Recovery and offline evaluation

Inspect first. Failed or ambiguous items require exactly the listed item keys,
using one `--restart-item KEY` per item on the appropriate stage's resumed `run`
command. Do not restart completed invalid/truncated answers to improve their score.
All earlier attempted and potentially consumed tokens remain in the ledger.

The generation journal's durable `response` event is the canonical committed
answer. A committed answer without a score needs offline scoring, **not another
model request**:

```sh
.venv/bin/python -m experiments.single_agent_poc score --plan results/gpt4o_mini_poc_v1/plan --output results/gpt4o_mini_poc_v1/run
.venv/bin/python -m experiments.single_agent_poc report results/gpt4o_mini_poc_v1/run --save-prefix results/gpt4o_mini_poc_v1/summary
```

Those commands do not load credentials or initialize an API client. Evaluator
errors retain the committed answer for another offline scoring attempt. Successfully
scored items are skipped. Completed resume also needs no key or fresh authorization
if the stage has no remaining generation work.

Each run has an exclusive `writer.lock`. Remove a leftover lock manually only after
confirming its PID is no longer running. Preserve partial/corrupt journals for
diagnosis; incomplete lines and conflicting evidence are rejected, never truncated.

Artifacts:

- `run/plan/`: the frozen plan and public/reference/prompt files.
- `run/execution.json`: one-slot study identity.
- `run/generation.jsonl`: chained session, reservation, dispatch, failure, and
  canonical response evidence; includes every attempt, not just selected successes.
- `run/scores.jsonl`: scores bound to canonical response hashes.
- `run/evaluation_errors.jsonl`: sanitized evaluator failure history.
- Fresh summary `.json` and `.md` files created with `report --save-prefix`.

Reports separate planned, attempted, completed, scored, invalid, truncated, failed,
ambiguous, and missing items. They include per-benchmark usage/cost, empirical
single-sample HumanEval pass@1, completion coverage, descriptive Wilson intervals,
and correctness bounds for incomplete cohorts. There is no pooled accuracy because
subjects/benchmarks and duplicate groups have different sampling interpretations.

## Verification status

The restoration is checked with mocked OpenAI SDK responses, deterministic
preparation/rebuilding of the 282-item cohort, original shared prompt equality,
authorization and budget guards, journal recovery, and completed resume without
an API key. The Google-specific POC modules, configs, prompts, quota receipts and
CLI options are archived under `results/gemini_poc_revert_archive`. Historical
Gemini result files remain at their original paths, and the archive includes the
prior source tree so their journals can still be inspected offline. The older
shared Gemini/mock experiment runners retain their original behavior.

The current CLI defaults to `configs/gpt4o_mini_single_agent_poc.yaml`, uses only
`OPENAI_API_KEY` for this POC, and returns to schema 1 and the original raw
function-body continuation prompt. New source-bound plans must be prepared for
future runs; historical hashes and approval receipts are never rewritten.

Sources: [model and pricing](https://developers.openai.com/api/docs/models/gpt-4o-mini),
[retirement schedule](https://developers.openai.com/api/docs/deprecations),
[project API keys](https://developers.openai.com/api/docs/guides/api-keys),
[eligible subscription credits](https://developers.openai.com/api/docs/guides/chatgpt-api-credits).
