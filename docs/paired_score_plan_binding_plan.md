# Bind paired scoring to its supplied plan

## Scope and verified behavior

This is an implementation plan only. Limit changes to scoring-plan binding, its
offline tests, and usage documentation. Do not change failure-token accounting,
model implementations, generation, retry policy, identity formats, or artifacts.
The inspected checkout already contains substantial modified and untracked work,
including the paired workflow. Preserve it; do not reset, replace, or stage it.
No applicable `AGENTS.md` was found in the repository or its ancestor directories.

**Confirmed defect:** `experiments/run_paired.py:main` requires `--plan` for
`score`, calls `load_collection(args.plan)`, and builds a lazy backend factory,
but its score branch calls only `score_pairs(args.output)`. The supplied collection
is never compared with the output's stored collection. In
`src/paired_collection.py:score_pairs`, `verified_branches(root)` loads
`root/collection.json` and returns the collection used for evaluation and labels.
Thus successful validation of the supplied plan does not bind it to the run.

An offline reproduction using the existing synthetic fixtures
(`tests/test_arithmetic.py:sources`, `prepared`, and
`tests/test_paired_collection.py:collection`, `setup_collection`, `Backend`) created
collection A, collected its branches, prepared a current-valid B with design seed
43 instead of 42, and ran `run_paired.main` with B and A's branch output. It
succeeded, writing four scores and two pairs with A's collection ID; no provider
was invoked. All reproduction artifacts were in a temporary directory.

**Potential consequences, not additional confirmed defects:** a mistaken plan
path can make a user believe a different experiment was scored, and a rejection
placed too late could leave scores or evaluator-error records behind. The observed
defect does not show that labels use B's references, that stored evidence validation
is bypassed, or that score initializes a provider. Current scoring uses A and
checks its evidence. Do not claim otherwise.

## Existing contracts and affected functions

- `src/paired_collection.py:load_collection(path, current=True)` uses
  `src/paired_execution.py:read_json` (duplicate-key and nonfinite JSON rejection),
  `experiments/prepare_paired.py:validate_binding`, and, by default, `check`.
- `experiments/prepare_paired.py:validate_binding` checks schema, canonical design,
  current semantics and workload, prefix hash, logical collection identity,
  resolved backend reasoning, prefix/design agreement, and v1 restrictions,
  including zero automatic retries. `validate_current` rebuilds the prefix with
  `src/experiment_plan.py:build_plan` and requires exact agreement, covering local
  prepared data, source code, package/Python versions, config, roles, and cohort.
  `check` applies that validation to a file. Structural validity alone is not
  current executable compatibility.
- `src/paired_plan.py:build_design`, `validate_design`, `digest`, and
  `collection_identity` define the existing canonical design and collection IDs.
  `experiments/prepare_paired.py:prepare` and `seal` produce validated bindings.
- `src/paired_collection.py:verified_branches` validates the stored collection,
  located source inventory, copied inventory, execution tasks, journals, snapshots,
  ancestry, model, and exact request/result traces. `verify_inventory` rebuilds
  inventory through `build_inventory`; the latter checks the original prefix
  execution's raw plan hash and config. `verify_auxiliary` checks session and
  evaluator-error evidence. Keep all of these checks.
- `src/paired_collection.py:score_pairs` holds `src/paired_execution.py:writer`,
  computes `expected_score`, publishes scores, and builds `expected_pair` records.
  Existing scores/pairs must exactly equal recomputed records. Evaluator exceptions
  append category-only records to `evaluation_errors.jsonl` before propagating.
  Binding failures must occur outside that evaluator exception handler.
- `src/paired_execution.py:writer` creates the root and exclusive `writer.lock`;
  `publish` creates directories and publishes without overwrite. Place binding
  preflight before these mutations, and retain locking during actual scoring.
- `experiments/run_paired.py:main` is the CLI integration point; its `collect`
  branch also invokes scoring. `backend_factory` defers credential reading and
  `GeminiLLM` creation until its returned closure is called.

## Compatibility rule

Use the existing logical collection ID, after validating both complete bindings.
Two individually current-valid collections are compatible for scoring iff their
`collection_id` values are equal. Reuse `validate_current`/`load_collection` and
their recomputation of `collection_identity`; never trust an unchecked ID string.
Do not add a scoring identity, compare only design/item IDs, compare only model
settings, or use raw JSON/prefix hashes as the compatibility predicate.

This retains all identity-bearing differences already captured by the contract:
design, cohort/data fingerprints, source/settings, semantics, resolved generation
settings, and remaining frozen prefix fields. A fully resealed and current-valid
different design is an incompatibility, not a malformed plan. Tampered inputs
that fail validation remain validation errors even if their ID strings match.

### Physical paths and operational settings

`collection_identity` excludes `collection_id`, `prefix_plan_sha256`, top-level
`prefix_plan.prepared_data`, and the prefix config keys `prepared_data`,
`roles_config`, `mlp_checkpoint`, and `output`. All other fields remain in the
logical digest. Valid plans rebuilt against identical data/role content at new
supported physical locations can therefore share an ID while their raw prefix
hashes differ. Accept that compatibility; whole-binding equality would reject it.
Each supplied plan must still pass `validate_current` at its own paths. Merely
editing locator strings without updating and validating the binding is not valid
relocation. Do not broaden the excluded fields.

Continue using the **stored collection** for inventory checks, item loading,
evaluation, and artifact identities after the comparison. A compatible supplied
plan is an assertion of intent, not replacement evidence. Substituting it would
conflict with `build_inventory`'s original raw prefix hash/config checks.
`locators.json.source_root` already lives outside logical IDs; moving source/output
directories still requires resolvable locators and every existing evidence check.
This work does not introduce a migration tool, rewrite historical collections or
prefix manifests, or make missing original data paths scoreable. Test supported
relocation with both plans independently valid and the original stored evidence
still verifiable; do not promise arbitrary archive relocation or archived scoring.

The CLI's `--operational-config` permits only `timeout` and `gemini_rate_limits`
and updates a local runtime config, leaving the frozen binding unchanged. Such
overrides must not affect scoring compatibility or cause a session/provider call.
Preserve existing allowlist parsing. However, these fields, when embedded in a
new frozen prefix config, are **not excluded by `collection_identity`**: a
current-valid, resealed plan differing only there has a different collection ID
and is rejected. Do not borrow snapshot identity rules
(`src/snapshots.py:_identity`; `tests/test_snapshots.py:test_operational_identity_and_isolation`)
to silently redefine collection identity. Changing this policy would be separate
work with provenance/identity implications.

## Proposed implementation sequence

1. Extend `src/paired_collection.py:score_pairs` with an optional keyword-only
   expected collection argument (for example, `expected_collection=None`). Keep
   `score_pairs(root)` as the documented stored-collection-only API. Centralize
   the validated ID comparison in a small internal helper if useful.
2. For an explicit expectation, validate it and read/validate
   `root/collection.json`, then compare IDs in a read-only preflight **before**
   entering `writer`. Missing output/stored collection, malformed bindings, stale
   plans, and incompatible IDs must fail without creating an output directory,
   lock, journal, score, pair, or temporary publication file. Use a clear binding
   error identifying supplied versus stored collection IDs for valid mismatches;
   do not write the error into run evidence or expose raw provider data.
3. Inside the existing writer lock, reread/revalidate the stored binding and
   repeat the comparison before `verified_branches` and the evaluation loop.
   This avoids relying solely on an unlocked preflight if another cooperating
   writer changes the stored binding before lock acquisition. Preserve exclusive
   writer behavior and cleanup; never remove another writer's lock. The lock may
   exist transiently for this protected recheck, but no durable evidence/artifacts
   may change on rejection. This is not a new general filesystem security model.
4. Pass the validated supplied collection from the CLI score branch. Keep the
   score route independent of credential/provider setup; move lazy factory
   construction into generation-command handling if needed to make that property
   directly testable. Do not add new flag policy or retry behavior. Keep all
   existing stored evidence verification and score/pair conflict detection.
5. Use the explicit expectation for the CLI's scoring after `collect` as well.
   `collect` already validates the supplied collection, verifies its inventory,
   and on resume requires exact stored collection/inventory equality. Passing
   the expectation at the scoring boundary closes the same intent gap there;
   it does not relax capture/collect resume's stricter raw-binding rules.

The read-only preflight requirement concerns binding rejection. It does not
change existing partial publication on an actual evaluator or I/O failure.
Successful scoring remains offline and idempotent; an explicit retry reuses
committed generations and equal artifacts without overwriting them.

## Other public entry points

- `src/paired_collection.py:score_pairs(root)` intentionally uses only the stored
  collection when no expected plan is supplied. Preserve existing callers/tests;
  document the distinction from the explicit-expectation API.
- `experiments/export_paired.py:main` calls `src/paired_collection.py:export`,
  which calls `score_pairs(root)` before export. Neither accepts an external plan:
  retain stored-only semantics and existing full evidence validation. No synthetic
  plan parameter or second identity is needed. Export may legitimately persist
  missing scores/pairs before creating its fresh bundle.
- `experiments/inspect_paired.py:main` and `src/paired_collection.py:inspect`
  recompute scores/pairs read-only against stored evidence. They accept no supplied
  plan and need no new comparison. `inspect_archive` is structural-only and must
  not gain permission to score stale executable evidence.
- `src/paired_collection.py:load_export` and `verify_pair` validate exported labels
  against an explicit evidence root, including collection/inventory/source IDs;
  they accept no supplied plan. Preserve their existing verification and explicit
  unchecked mode. Repository call-site search found no further public callers of
  `score_pairs` beyond the run CLI, export, and tests.

## Offline tests to add

Reuse the local synthetic preparation fixtures and fake `Backend` in
`tests/test_paired_collection.py`; extend `tests/test_paired_plan.py` for focused
identity assertions. Add CLI tests in the collection test module or a focused
`tests/test_run_paired.py`. No downloads, credentials, access checks, real provider
construction, generation, or automatic retries are permitted during scoring.
Fake generation is allowed only to construct committed test evidence beforehand.

1. Matching plan: exercise CLI score and the explicit-expectation API on unscored
   committed branches. Assert expected labels, stored IDs, and byte-identical
   repeated scoring. Include completed and partial collections, preserving the
   existing rule that only complete sibling pairs receive labels.
2. Valid mismatch: independently prepare/check another plan with a changed design
   seed (and parameterize representative replicate/cohort/generation changes).
   Establish that both plans are individually current-valid and IDs differ. CLI
   and API must reject before `expected_score`, `expected_pair`, or publication.
   This distinguishes the new binding test from existing tamper rejection.
3. Tampering: mutate design, prefix config/raw prefix hash, or collection ID
   without resealing; also copy the stored ID onto a different plan. Assert
   existing validation rejects it. Include malformed/duplicate-key JSON and stale
   source/data validation, plus a corrupt stored binding. No ID-only bypass.
4. Supported relocation: copy identical prepared data (and roles if used), rebuild
   the supplied prefix/design via existing planning APIs, and check both bindings.
   Assert equal collection IDs but differing physical paths/raw prefix hashes;
   score against the unchanged, valid original stored evidence. Also move only
   the branch output directory while its source locator remains resolvable.
   Do not patch historical hashes/manifests to make a test pass.
5. Operational distinction: allowed runtime operational YAML leaves binding and
   output bytes unchanged on scoring retry; disallowed override keys still fail.
   Separately prepare a plan with changed embedded timeout/rate-limit settings,
   validate it, and assert its different ID is rejected. Preserve snapshot tests.
6. Rejection immutability: snapshot recursive file paths and bytes for both source
   and branch roots before mismatched/tampered scoring and compare afterward.
   Cover unscored, fully scored, and partially scored/evaluator-error evidence;
   preserve existing scores, pairs, journals, sessions, locators, inventory,
   snapshots, manifests, and partial JSONL bytes. Assert no added directories,
   temporary files, or leftover locks, and no evaluator-error append. An absent
   output must remain absent. An occupied writer lock must remain untouched.
7. Ordering/offline guards: patch evaluator, publish/error append, credential reads,
   provider constructor/access checks, and generation to fail if invoked after
   fixture setup. Mismatch rejection must precede evaluation; matching scoring
   must succeed without credential/provider/generation calls. Simulate a stored
   binding change between preflight and lock acquisition and assert the locked
   recheck rejects before any scoring/evidence write.
8. Public API compatibility: retain stored-only direct scoring and export;
   verify matching `collect` passes its expectation to scoring without live calls
   on completed resume. Ensure inspection stays read-only and export bundle
   contents/verified loading remain compatible.

## Focused regression checks and acceptance criteria

Existing relevant tests in `tests/test_paired_collection.py` include
`test_end_to_end_resume_score_export`, `test_fresh_process_completed_resume_and_export`,
`test_invalid_answers_and_scoring_retry`, `test_publication_interruption`,
`test_result_and_journal_tampering_rejected`, `test_lock_partial_line_and_feature_tamper`,
`test_self_consistent_bundle_tamper_is_not_verified`,
`test_archived_inspection_after_source_change`, and
`test_auxiliary_partial_journal_is_preserved`. Preserve their evidence, retry,
conflict, archive, and publication behavior. Also retain
`tests/test_paired_plan.py:test_manifest_reproducible_balanced_and_exact`,
`test_reject_unsupported`, and `tests/test_paired_mmlu.py:test_option_collection`.

Run the new targeted tests, then the focused offline regression command:

```sh
.venv/bin/python -m pytest tests/test_paired_plan.py tests/test_paired_execution.py tests/test_paired_collection.py tests/test_paired_mmlu.py tests/test_snapshots.py -q
```

Inspection baseline: the four paired modules in that command (without
`tests/test_snapshots.py`) passed **37 tests** in 21.74 seconds using a separate
temporary pytest base directory. This is current-behavior regression evidence,
not evidence that the proposed binding checks have been implemented or tested.

Include `tests/test_run_paired.py` if added. Create fresh temporary plans using the
current checkout: `src/experiment_plan.py:code_digest` hashes `src/**/*.py` and
`experiments/*.py`, so implementation edits intentionally invalidate older plans.
Do not modify old hashes or weaken current-source validation to keep fixtures
passing. Documentation-only edits do not enter that executable digest.

Acceptance requires:

- A valid supplied plan for a different collection fails clearly before scoring
  or durable writes; malformed/stale supplied or stored bindings also fail.
- Valid matching logical IDs, including supported locator differences, succeed
  while stored collection/evidence remains authoritative and fully verified.
- Rejected runs preserve file membership and bytes, existing evidence and locks;
  ordinary mismatches do not create even transient writer artifacts.
- Scoring needs local data/dependencies but no credentials, provider initialization,
  generation, access checks, automatic retries, or new sessions.
- Repeated scoring and existing evaluator-error recovery remain idempotent, and
  all existing identity formats, schema versions, task/pair IDs, score records,
  inventories, snapshots, and export artifacts stay compatible. No migration.
- Both CLI scoring boundaries pass the explicit expectation; stored-only APIs
  intentionally retain their documented behavior. Focused regressions pass.

## Usage documentation updates during implementation

Update `docs/paired_collection.md` under “Score and export offline” to explain that
`score --plan PATH --output DIR` asserts compatibility with `DIR/collection.json`,
and a valid unrelated plan is rejected without scoring writes. Retain the existing
command example; add a mismatch/recovery example directing users to select the
correct existing plan/output, never edit frozen evidence or regenerate branches
automatically. Explain logical-ID relocation limits, runtime overrides versus
embedded frozen settings, required local current data/source, and the distinction
between binding errors (no error journal append) and evaluator failures (existing
category-only evidence and explicit offline retry). Document export and direct
`score_pairs(root)` as stored-only. Add a concise binding note alongside the paired
workflow link in `README.md`, preserving its existing uncommitted edits. Do not
present archived inspection as current scoring or broaden supported workflows.
