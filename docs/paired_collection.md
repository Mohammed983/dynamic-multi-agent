# Paired snapshot collection

The paired workflow captures an independent round-1 snapshot, runs separate
one-round continuations with and without a directed edge, scores their final votes
offline, and exports signed correctness differences. Supported prepared benchmarks
are Multi-Arith, SVAMP, and MMLU, on train or validation only. Version 1 uses four
agents and no self-loops. HumanEval, external snapshot imports, parallel workers,
automatic retries, and horizons beyond one are rejected or outside this release.

## Prepare and inspect without credentials

Use the existing arithmetic/MMLU preparation commands first. Start from
`configs/paired_collection.yaml`; choose the benchmark, prepared-data directory,
model, split, cohort size, prompt options, and generation settings explicitly.
Free-access confirmation and quota fields retain their existing meaning.

```sh
python -m experiments.prepare_paired plan --config configs/paired_collection.yaml --candidates 1 --replicates 1 --output results/paired-train-design.json
python -m experiments.prepare_paired check results/paired-train-design.json
```

Alternatively, `plan --prefix-plan PATH` accepts a fresh existing prepared plan
containing only empty topology and one reasoning round. Existing plans may be
invalidated by source changes; generate fresh plans after implementation changes.
Never edit historical hashes. `inspect_paired PREFIX --archived` checks structural
evidence with the archived identity and reports executable compatibility; it does
not claim to reproduce labels under changed scoring code. Full verification and
new calls require matching code and prepared data. Legacy `max_retries` must be zero.

Planning freezes actual edge/context choices, adjacent balanced branch order,
source/data/configuration fingerprints, resolved backend generation settings,
features, and exact successful-run request counts. Cohort selection uses the
prepared prefix plan's selection seed, edge sampling uses `--seed`, and order uses
the separately recorded derived seed. With two questions, one edge, two contexts,
and one replicate, there are 8 prefix and 32 continuation requests: 40 nominal
requests, excluding metadata/access checks and restarts. Planning grants no live
access. It reads no credentials and creates no provider client.

## OpenAI GPT-4o-mini provider (current label source)

On December 3, 2026 the user retired the free-tier Gemini route for label
collection (daily request quota, frequent HTTP 503s, no positive labels in 34
pairs). New paired collections use `backend: openai` with the exact frozen
snapshot `gpt-4o-mini-2024-07-18`, temperature 1.0 and a 1024-token output cap
(`configs/paired_collection_openai.yaml`). The existing Gemini paired bundles and
designs are historical; they are not mixed into training because their model,
sampling and answer behavior differ.

- The plan and live client share one generation contract
  (`src.openai_client.reasoning_descriptor`); a mismatch is rejected at capture.
- OpenAI plans must not carry `gemini_*` keys and need an explicit temperature.
- Every live OpenAI command requires `--max-calls N`, a hard per-process cap on
  API requests enforced before dispatch. It is not part of plan identity.
  The key is read from `.env` (`OPENAI_API_KEY`) and never logged.
- `--operational-config` may override only `timeout` for OpenAI plans.
- No client-side pacing is applied: the account limit (5,000 RPM / 2,000,000 TPM,
  see [openai_rate_limits.md](openai_rate_limits.md)) is far above one sequential
  process. A call that fails before a response is recorded with unknown usage and
  needs the same explicit `--restart-branch`/`--restart-item` recovery as before.
- Item selection stays reference-blind (seeded permutation of the train split).
  Do not screen items by correctness before planning; that makes labels depend on
  outcomes.

## Capture, collect, and recover

These commands may issue live inference when pending work exists and existing
provider access checks permit it. Run a pilot only after reviewing the frozen
cohort and counts.

```sh
python -m experiments.run_paired capture --plan results/paired-train-design.json --output results/paired-train-source
python -m experiments.inspect_paired results/paired-train-source
python -m experiments.run_paired collect --plan results/paired-train-design.json --inventory results/paired-train-source/inventory.json --output results/paired-train-branches
python -m experiments.inspect_paired results/paired-train-branches
```

Capture reuses the whole-question `Execution` contract with an empty, one-round
prefix. Snapshot publication precedes prefix-result commit. Inventory publication
requires the entire source cohort, exact prompt/response bindings, and complete
prefix request evidence. A committed prefix with no snapshot is an inspection
failure; it is never silently recaptured. A snapshot with no committed prefix
result cannot authorize branching. Restart the incomplete prefix explicitly:

```sh
python -m experiments.run_paired capture --plan results/paired-train-design.json --output results/paired-train-source --resume --restart-item ITEM_ID
```

Source attempts are pinned after inventory publication. Replacing a source means
creating a new source inventory and new branch identities. Orphan snapshots from
failed attempts remain as evidence and are excluded from the selected inventory.

Branches have not_started, completed, failed, or ambiguous states. Inspect first,
then supply precisely the reported failed/ambiguous task IDs:

```sh
python -m experiments.run_paired collect --plan results/paired-train-design.json --inventory results/paired-train-source/inventory.json --output results/paired-train-branches --resume --restart-branch TASK_ID
```

Repeat restart flags for multiple IDs. Completed siblings are retained. Every
restart restores the original snapshot and receives a fresh linked attempt ID.
The first valid committed generation is canonical; correctness never selects
between attempts. Starts without outcomes remain uncertain even if the process
probably failed before dispatch. Completed calls without a durable result also
require explicit restart. A valid result missing its commit event is reconciled
without regeneration. A fully completed resume initializes no provider and reads
no credentials.

All writes use exclusive writer locks. A leftover `writer.lock` (or the nested
prefix execution lock) requires confirming its PID has stopped before manually
removing only that lock. Never delete a lock because it is old. Preserve partial
JSONL bytes, corrupt artifacts, and conflicting evidence for diagnosis; the
workflow refuses them and does not silently truncate or overwrite anything.
Startup failures before a complete manifest exists are reported as missing
artifacts; use a fresh destination and retain the incomplete directory.

`--operational-config FILE` permits YAML containing only `timeout` and/or
`gemini_rate_limits`. Resolved operational settings are recorded per session;
generation settings must match the snapshot. Previous prefix/branch request starts,
including abandoned attempts, count against the collection's local RPD allowance
on resume. This conservative allowance is not account-wide quota discovery; usage
from other programs remains unknown and current provider access rules still apply.

## Score and export offline

Collection automatically scores once generation completes. Scoring can also be
retried independently, without generation:

```sh
python -m experiments.run_paired score --plan results/paired-train-design.json --output results/paired-train-branches
python -m experiments.export_paired results/paired-train-branches --output results/paired-train-bundle
```

`score --plan PATH --output DIR` validates the supplied plan and
`DIR/collection.json` against current local data and code, then requires their
existing logical collection IDs to match. A valid plan for another collection is
rejected before scoring writes or evaluator-error records. For example, supplying
a validation design for a training output reports `Scoring plan binding differs`;
rerun with the correct existing training design and output. Preserve frozen
evidence and select the correct paths; do not edit historical hashes or regenerate
branches to recover from a plan-selection mistake.

Compatibility permits physical paths excluded by the existing collection identity
when both plans remain independently current-valid. A rebuilt plan pointing to
identical prepared data at a new location can match even if its raw prefix hash
differs. Scoring continues to use the stored collection and original evidence;
this does not migrate historical manifests or allow missing original data/source
paths. Local data, dependencies, and compatible executable code are still required.
Archived inspection does not authorize scoring with changed code.

Allowed `--operational-config` runtime overrides do not change this comparison or
create a provider session during scoring. Timeout/rate-limit settings embedded in
a different frozen plan remain part of its collection identity and can make it
incompatible. Scoring reads no credentials, initializes no provider, and performs
no generation or automatic retries.

The Python API `score_pairs(root, expected_collection=collection)` makes the same
explicit assertion. `score_pairs(root)` and `export_paired` intentionally use only
the stored collection and fully verify its evidence; neither requires a separate
plan. Read-only inspection also uses the stored collection.

A scorer error records its category without raw exception text and creates no
label. This applies to evaluator failures, whereas plan binding failures leave
the evidence unchanged. Retry the same committed generation explicitly after an
evaluator failure. Invalid final answers retain the
benchmark's ordinary incorrect/abstention rules and a separate invalid status.
Only pairs with two verified committed and scored branches are exported. Exports
of partial collections retain only completed pairs; inspect completion counts
before interpreting a sample as the planned cohort.

A bundle contains deterministic `examples.jsonl`, `pairs.json`, `manifest.json`,
and a final `COMMITTED.json` marker. It is consumable only when all members and the
marker agree. An interrupted export requires a fresh output destination. Exporting
the same evidence twice yields identical bytes. Hashes detect changes; they do not
authenticate scientific truth. Full verification requires the collection directory,
source directory, prepared data, and compatible source code, not merely a sidecar.
Locators live outside logical pair IDs; after moving evidence, update the branch
`locators.json` source root to its new location while preserving source artifacts.
The prepared-data loader's own source/cache locators must also remain resolvable.

## Train from verified bundles

Prepare a separate disjoint validation design and repeat capture/collect/export.
The trainer accepts multiple bundles, with one evidence root per bundle in order:

```sh
python -m experiments.train_controller results/paired-train-bundle results/paired-validation-bundle --evidence-root results/paired-train-branches --evidence-root results/paired-validation-branches --output results/paired-controller.pt
```

The loader verifies pair identities, full request/result/feature/score bindings,
member hashes, duplicate pairs, feature compatibility, item disjointness, and known
question-group overlap. Reports and checkpoint provenance record all contributing
collections and whether evidence verification succeeded. Old checkpoint loading
remains compatible. Arbitrary legacy JSONL or bundles without accessible evidence
require explicit `--unchecked`; they never acquire verified collection provenance.
Training still requires both train and validation data and positive/nonpositive
training examples. A pilot with no positive labels can be valid plumbing evidence
but cannot satisfy those existing fitting requirements.

## Artifacts and interpretation

Source directories contain `collection.json`, baseline `prefix.*` execution files,
`snapshots/`, `sessions.jsonl`, and the sealed `inventory.json`. Inventory records
bind whole-artifact snapshot hashes, source attempts, results, and the exact source
feature vectors. Branch directories contain collection/inventory copies, separate
`locators.json`, `execution.json`, request/progress/session journals, `branches/`,
`scores/`, `pairs/`, and optional `evaluation_errors.jsonl`. JSON inspection reports
branch/pair states, signed-label counts, neutral subtypes, invalid answers,
context/edge breakdowns, known physical tokens, and unknown-usage attempts. Prefix
cost is counted once; inherited usage is not charged separately for every branch.

Prefix and continuation journals use the same failed-call attribution rules:
complete valid usage is retained from a fresh response with independent usage,
or from usage changed in place during the call, including nested mutation.
Unchanged usage, metadata-only changes, and a fresh response reusing the unchanged
old usage object remain unknown (`null`). Equal counts in the same response
dictionary are ambiguous even if its nested usage dictionary was replaced; publish
a fresh response with independent usage to attribute identical counts. Backends
must not copy historical usage as new evidence. Known physical totals are lower
bounds when any attempts are unknown; unknown attempts are never assigned zero.
Explicit restart preserves earlier costs and unknown counts. This policy leaves
successful accounting and historical artifacts intact; see the
[execution guide](reliable_execution.md) for the publication contract and limits.

The signed sample utility is correctness(with) minus correctness(without).
Repeated sampling shares one prefix per question. Hosted randomness can change
responses to identical unaffected prompts; identical RNG samples are not promised.
Report mean signed utility, missing-pair rates, and outcomes by context. Group any
uncertainty calculation by question. Three replicates are not a precision guarantee.
The existing BCE learner predicts positive paired-outcome frequency, not expected
signed accuracy gain. Features do not contain context, and round-1 temporal features
are unavailable. A verified checkpoint or lower validation BCE does not establish
held-out accuracy or communication benefit. No live research conclusions follow
from deterministic plumbing fixtures.

## Offline verification

The focused paired tests cover arithmetic and MMLU, all signed outcomes, invalid
answers, scoring retry, interrupted inventory/result/pair/export publication,
explicit branch/prefix restart, sibling preservation, fresh-process completed
resume and export, tamper refusal, lock contention, deterministic bundles,
verified training, and checkpoint provenance. Scoring binding tests also cover
valid unrelated plans, supported relocation, operational settings, rejection
without evidence changes, the locked recheck, and offline idempotent retries. Run:

```sh
python -m pytest tests/test_paired_plan.py tests/test_paired_execution.py tests/test_paired_collection.py tests/test_paired_mmlu.py tests/test_paired_score_binding.py tests/test_snapshots.py -q
python -m pytest -q
```

Verified on 2026-11-30 with the workspace Python environment:

- Focused paired suite: **34 passed**.
- Full offline suite: **381 passed, 10 skipped**, in 27.58 seconds.
- All four new CLI help entrypoints load successfully.
- No live provider requests or container execution were performed.

The skipped tests are the existing container integration tests; this work does
not change isolated code evaluation. Verification includes real fresh-process
continuation of an interrupted deterministic fixture and provenance-aware fitting
with a checkpoint reload. These counts describe software checks, not reasoning
quality or a completed research pilot.
