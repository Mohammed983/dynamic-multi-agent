# TodyComm clean controlled workflow v1

Implemented December 1, 2026. This is a **paper reimplementation**, not official
code parity or a trained benchmark result. No paid training or evaluation was
performed for this implementation. Read [the experiment protocol](EXPERIMENT_PROTOCOL.md)
before selecting memberships or interpreting scores.

The original `controlled_offline_v1` profile, schema-1 synthetic journals, graph
fixtures, and offline CLI remain available. The new workflow uses a separate
schema-2 execution binding, the shared `calls.jsonl` ledger, immutable recurrent
snapshots, and explicit plan-bound authorization. Schema-1 journals cannot be
imported as live evidence. There is no journal migration or implicit regeneration.

## Frozen conventions and support

`configs/todycomm/controlled_live_v1.yaml` freezes the clean adaptation before
training: six agents, four rounds, tau .1, degree budgets 2, fixed potential-ranked
DAG construction, retained inactive outputs, zero initial hidden states, an update
for every node at each policy step, and one extra final recurrent update. No
random sparse graph baseline or adversarial profile is added.

Provider settings are exactly `gpt-4o-mini-2024-07-18`, temperature 1, 2,048 output
tokens, 60-second timeout, no automatic retries, and at least five seconds between
dispatch starts across restarts. Prompts retain the existing public-only template.
That five-second interval belongs to this historical frozen profile; it is not
the account's rate limit. Fresh scheduling follows the
[shared seven-instance API budget](openai_rate_limits.md), with 500 RPM and
200,000 reserved TPM per instance and enforcement of both dimensions. Do not
edit historical plan hashes or discard paid evidence to change pacing.
The conservative UTF-8 reservation and context envelope can reject a long prompt
before dispatch; there is no silent prompt truncation or overflow fallback.

The frozen 384-dimensional encoder produces three policy shapes. Numeric tasks
(GSM8K, Multi-Arith, SVAMP) share a 1,545-input head. MMLU uses a 785-input head
with four solution coordinates. AQUA-RAT uses a 787-input head with five solution
coordinates. Each has hidden dimension 128. Feature order, neighborhood weighting,
zero-vector handling and scalar definitions retain the original feature schema.
Encoder vectors are L2-normalized; full features are not standardized. No padding,
fixture vectors, random semantic model, or legacy edge-MLP checkpoint substitutes
for a trained head. HumanEval and adversarial experiments remain unsupported by
this frozen v1 launch profile.

A separate code component adaptation is now implemented under
`configs/todycomm/humaneval_controlled_v1.yaml` and `src/methods/todycomm/code.py`:
public continuation embeddings, strict extraction, potential-ranked candidate
selection and schema-2 recovery. It requires explicit
`code_adaptation=code.identity()` and a distinct code-schema policy. Numeric
checkpoints of the same input size are rejected. This is a controlled adaptation,
not official TodyComm code parity or an automatically enabled 282-task launch.

Code selection performs no execution and adds no synthesis call. Only after the
final candidate commits can `score-code --run-root <run> --key <public-key>
--task-id <HumanEval/id>` resolve hidden tests at the scorer boundary and invoke
the existing isolated evaluator. The task's unchanged public scaffold is checked
against the active v2 source. Canonical solutions are excluded from the evaluator
request. Invalid/refused/truncated candidates abstain. Only one selected program
is tested; test failure does not fall back to another candidate. Known scores are
cached immutably; infrastructure failures remain unknown, with retry evidence
retained separately. Scoring never loads an inference backend or reads an API key.

Run `.venv/bin/python -m pytest -q tests/test_todycomm_code.py` for keyless code
feature, selection, leakage, scoring and recovery tests. A real Docker execution
requires the configured HumanEval VM to be running; there is no host fallback or
automatic VM installation/startup. No planning document is needed for this code
change. Paid training and all-six-benchmark run preparation remain separate gates.

The all-six v2 workflow now implements those preparation gates via
`freeze-all-six`, `prepare-all-six-training`, `prepare-all-six-smoke`,
`check-all-six`, `authorize-all-six` and `run-all-six`. It retains the v1 commands
and original files above. The fitting/internal-development IDs and optimizer
design are frozen in `configs/todycomm/training_membership_v2.yaml` and
`configs/todycomm/training_v2.yaml`. HumanEval rewards use only committed code
candidates and the isolated evaluator; unknown rewards stop training while
preserving generation for scoring-only recovery.

The training stage covers all four heads and checks actual optimizer transactions,
development checkpoint selection, exported weights, source membership, individual
rollout rewards, provider-call evidence and accounting. Random initialization
that never changed cannot satisfy the trained-head gate. `audit-all-six-training`
independently checks these records; fixture optimization remains fixture evidence.

`prepare-all-six-smoke` requires audited real training and freezes the original
twelve smoke keys (two per benchmark). Its separate budget cannot fund training
or the other 270 questions. The first `run-all-six` deliberately stops after the
first response commits and before its episode cursor is saved. Rerunning the
same stage resumes that exact response without a duplicate dispatch.
`verify-all-six-resume` subsequently replays the entire completed smoke with no
credentials/provider and checks identical results, calls and expenditure.

All-six receipts bind exact plan, root, phase budget and call cap and expire
within seven days, allowing the longer paced training job. Funding confirmation
is explicit; no receipt is created by preparation. Renewals retain the same
immutable stage, existing ledger and expenditure. This workflow does not claim
that model metadata visibility establishes inference quota or account balance.

The live profile's `live_enabled: false` is deliberately not a dispatch switch.
Changing it fails contract validation. Dispatch requires all assets, a fresh
immutable plan, and a separate unexpired authorization receipt.

## Real local encoder

The existing local copy at `data/published/dytopo/minilm_1110a243` was reused;
no download was necessary. Its original Git-blob/LFS hashes were verified before
recording SHA-256 for all ten files in `configs/todycomm/encoder_v1.json`.
The model is `sentence-transformers/all-MiniLM-L6-v2`, revision
`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. Loading is local-only, CPU float32,
with remote code disabled. Extra files, symlinks, changed hashes, package versions
or runtime platform cause rejection before model loading.

The manifest and `requirements-todycomm.txt` record the complete active base
dependency closure of sentence-transformers, torch and numpy in the audited
environment (46 resolved distributions). Nothing is installed automatically.
A different platform requires a separately audited lock and numeric regression.

Preprocessing explicitly uses the encoder's first 256 wordpieces including
special tokens, then L2 normalization. This prefix convention can discard later
analysis; it is frozen before training and does not shorten the agent's prompt or
stored output. The real numeric fixture includes empty text, ordinary analysis,
numeric solution strings and text longer than the prefix window. It is regression
evidence for this local encoder, not official TodyComm parity.

```sh
.venv/bin/python -m experiments.todycomm profile
.venv/bin/python -m experiments.todycomm encoder-check
```

## Training workflow and remaining authorization

No training question count, optimizer job, spend cap, or receipt has been approved
by implementing this workflow. The model-download approval does not fund OpenAI
rollouts. The following preparation steps are keyless; only a separately
authorized `run` reads `OPENAI_API_KEY`.

`prepare-training-pools --memberships <json> --output <fresh-json>` accepts explicit
`{"train": ["original question IDs"], "development": ["original question IDs"]}`.
It reconstructs pinned local sources without downloads, preserves their existing
roles and historical development exposure, and excludes all published test-source
questions (including the full MMLU test source, stronger than the 153 selection).
Question text as well as original IDs is checked across roles. References remain
in the offline pool artifact and are never passed to the rollout agent or policy.
Audits are repeated before real training and checkpoint acceptance. It does not
resample or replace source splits. Source files must already exist locally.

`prepare-training --pools <json> --jobs <json> --pricing <json>
--budget-nano-usd <integer> --output <fresh-directory>` creates a training plan.
Jobs explicitly provide `head`, `steps`, `batch_size`, `seed`, `epsilon`, `gamma`,
`learning_rate`, and `evaluate_every`. Each head must cover train and development
questions from every benchmark it claims to support. The maximum attempt cap
includes every rollout and every development evaluation at the 24-call episode
upper bound. The money cap applies across all jobs, not anew at each optimizer
step or restart. Exhaustion stops collection instead of reducing the workload.

The optimizer is CPU Adam with a zero baseline, binary correctness reward,
discounted REINFORCE and gradient norm cap 1. Exploration flips use the executed
Bernoulli marginal `epsilon + (1-2*epsilon)*potential`. Both communication and
final participation are sampled in training. An empty sampled subset retains
outputs for a communication round and abstains at the final vote. Development
uses deterministic mean-minus-tau screening. These are controlled choices, not
claims about an official optimizer. The default API values are learning rate
1e-4, batch size 32, epsilon .1, gamma 1 and evaluation interval 10; immutable
live jobs must state every value explicitly.

Rollouts commit before detached correctness rewards are computed. Optimization
reconstructs the recurrent autograd graph and rejects stale/off-policy
potentials. Optimizer steps, selection history and weights are stored in
checksum-bound, weights-only recovery transactions. A restart reuses the same
episode slots and ledger, restores the prior optimizer transaction, and replays
committed outputs. Partial/corrupt transactions stop recovery; they are not
silently discarded. The selected checkpoint maximizes mean development accuracy
across represented benchmarks, breaking ties by earliest step. Test outcomes do
not participate. A synthetic end-to-end training run can only export `fixture`
provenance; the live gate rejects it.

## Evaluation stages, receipts, and recovery

`prepare-live --checkpoints <json> --stage <stage> --pricing <json>
--budget-nano-usd <integer> --output <fresh-directory>` takes a mapping from each
required policy head to its training output directory. Acceptance checks actual
pool/source membership, model/encoder/profile compatibility, optimizer selection,
exported tensors, training ledger and provenance artifacts rather than accepting
three asserted provenance hashes alone.

Stages are separately prepared and authorized:

- `original_smoke`: the original two GSM8K and two MMLU development smoke keys,
  at most 96 reasoning calls, no judges or retries.
- `remaining_development`: the other 246 supported historical development
  questions, at most 5,904 additional calls. The four smoke items are not rerun.
- `final_test`: 2,206 supported held-out questions: GSM8K 1,319, AQUA-RAT 254,
  Multi-Arith 180, SVAMP 300, and the exact ordered MMLU 153 selection. The 80
  HumanEval tasks remain explicitly unsupported. At most 52,944 reasoning calls.

The latter two require `--smoke-review <json>` containing `run_root`, the exact
`journal_sha256` of the smoke `calls.jsonl`, `reviewed_by`, and `accepted: true`.
The validator also requires four completed safely accounted smoke episodes
within the 96-call cap. This records an explicit review; it does not infer human
review from a passing test or from the model's access to the account.

Pricing JSON must contain positive integer `input_nano_usd_per_token`,
`cached_input_nano_usd_per_token`, and `output_nano_usd_per_token`, plus a `source`
URL and timezone-aware `checked_at` within seven days. The implementation does
not claim to have verified current rates, account funds, or model access.

`authorize --plan <directory> --run-root <directory> --expires-at <timestamp>
--attest-model-access-and-funds --output <fresh-receipt-json>` is an explicit local
operator attestation. Receipts bind the exact plan, output root, money cap and
attempt cap and expire within 24 hours. They are not cryptographic account-balance
proofs. Preparing a plan does not create a receipt.

`run --plan <directory> --authorization <receipt-json> --output <run-root>` validates
all assets and the receipt, checks the real numeric encoder regression, and checks
existing dispatch evidence before reading a key or constructing the provider.
The receipt is rechecked before new reservations and immediately before provider
dispatch after pacing. Renewals use a new receipt for the same plan/root; receipt
history, ledger expenditure and committed calls remain intact. A new root is a
new separately authorized execution, not a way to resume or reset a prior run.

Schema-2 snapshots persist hidden tensors, initial and retained inactive outputs,
round decisions, sampled actions, features, potentials, graph ordering and partial
round cursors. If a response commits before its snapshot, the shared ledger
returns the exact response for the same prompt hash. Unknown usage, an ambiguous
dispatch, a failed call or a model/bound mismatch blocks further generation. No
retry flag is exposed by this workflow. Lock files are never removed as stale.
Process-death remnants require inspection; incomplete files are preserved.

## Reports and acceptance limits

`live-report <run-root>` scores committed outputs offline without credentials.
It validates stage membership, state chains, asset identities, call evidence and
the final weighted vote. Reports distinguish supported denominators, invalid and
incomplete episodes, unsupported HumanEval, measured provider usage, unresolved
reservations, training cost and local encoder setup. Shared training ledgers are
counted once across policy heads. Missing outcomes retain correctness bounds;
there is no completed-cohort accuracy until all planned items finish. Reports are
per benchmark; no pooled six-benchmark accuracy is manufactured.

Remaining external gates are explicit frozen training memberships/jobs and a
funded training authorization, actual task-trained heads, verified current model
access/rates/funds, a bounded live smoke and no-duplicate resume inspection, then
separate review/authorization of later cohorts. Full comparison reports require
those real outputs. HumanEval, adversarial experiments and official ownership/
commit/prompt/config parity are separate unresolved work. Passing keyless tests
does not establish trained-controller benefit or official-paper reproduction.
