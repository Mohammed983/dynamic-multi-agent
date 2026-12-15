# Standalone timing and remaining parallel accuracy

For a single terminal command that attaches to timing, saves the estimates, then
runs the remaining parallel accuracy work, use the
[terminal launcher](timing_then_accuracy.md). It writes timestamped progress and
stage logs without a Codex watcher.

Use the [implementation plan](standalone_timing_parallel_accuracy_implementation_plan_20261212.md)
for the frozen design and `configs/standalone_timing_validation_20261212_v1.json`
for exact public validation identities. The final 580 test and its parent pool
are unchanged. This guide describes implementation and offline preparation; it
does not authorize inference.

The [offline readiness record](../research/standalone_timing_parallel_accuracy_readiness_20261212.json)
binds the tested source to both prepared packets. The sustained controller test
passed after 7,210 seconds with six processes, four workers each, concurrent
scoring and 66,535 new scripted responses. It recorded zero SQL errors, 34 ms
p99 lock wait and 4 ms p99 transaction hold. This was a local load test with no
provider requests. These are historical offline preparation results; live authorization and launch records are kept separately.
The [December 12 live launch record](../research/standalone_timing_live_launch_20261212.json)
records the authorized v2 validation run. It started with DyTopo; subsequent
methods are queued sequentially. The accuracy packet remains unfunded.

The current validation timing plan is
`e4a7bda78ddb8258d1aea01f0d4837779702b70630ae47c35fbc9c4f159fccf3`;
the fresh, unfunded accuracy plan is
`5ddf737ba1702a67dee9a1362cb9f0203d84226114d8fe6b7209adc539ad236d`.
The original v1 timing launch stopped in native preflight before issuing a receipt
or calling a provider. Its failure and unconsumed funding decision remain in v1.
The v2 launcher binds TodyComm's original data paths before pool imports; all
scientific sources, membership, checkpoints, call caps and settings are unchanged.
The user subsequently authorized this fixed validation study with an unlimited
budget; the v2 funding decision uses the full frozen context envelopes for its
integer ledger budgets ($526.907750400 total at the locked rates, not an expected
bill). This authorization covers 864 validation episodes and at most 26,544 calls.
Preparation preserved 14,657 response rows, 1,921 scored outcomes and 1,907
episode/work files. Offline replay reused all 192 saved responses in unfinished
questions. Remaining accuracy counts are DyTopo 412, G-Designer 457, DySCo 550
and TodyComm 140; completed ST-EVO and AgentPrune generation is skipped.

## Controller repair

Schema 2 keeps requests and full completion/logprob evidence in content-addressed,
fsynced files. Admission queries use narrow covering indexes and durable counters.
Read paths use SQLite read-only snapshots. Local write transactions have bounded
lock acquisition; responders publish an inbox before accounting, so storage
recovery never reissues a paid request. A dispatch barrier refreshes the rate
window at invocation, and unresolved requests retain their reservations.
Each process serializes its writers and reuses one protected write connection;
connection setup and `BEGIN` both have bounded retries. Admission aggregates the
indexed rate window once per method rather than repeatedly scanning it for each
waiting worker. The quota, ordering and accounting rules remain fixed.

Schema-1 runs, including
`results/parallel_sample_580_4_workers_20261211_v1/`, are historical read-only
inputs. Never launch its old script after the repair. Import its paid evidence to
a fresh packet using the commands below. Completed ST-EVO and AgentPrune results
remain complete. The four unfinished methods use four workers each without
increasing their existing dollar/call caps or replacement allowance.

## Offline verification and preparation

Run from `/Users/vaelone/Desktop/dynamic-multi-agent`:

```bash
.venv/bin/python -m experiments.runtime_timing_offline test
.venv/bin/python -m experiments.parallel_sample_580_offline test
.venv/bin/python -m experiments.parallel_sample_580_offline deployment
```

All offline commands remove provider credentials and block Python network access
in the coordinator and spawned generation processes. Deployment uses only the
existing local Docker socket and independent public toy tasks; no final program
is executed by these deployment tests. A deliberate scoring command evaluates
already-committed final outputs only.

The original preparation sequence uses fresh, exclusive output roots:

```bash
.venv/bin/python -m experiments.parallel_sample_580_offline audit-parent \
  --parent results/parallel_sample_580_4_workers_20261211_v1 \
  --output results/parallel_controller_repair_20261212_v1/parent_audit

.venv/bin/python -m experiments.parallel_sample_580_offline audit-work \
  --parent-audit results/parallel_controller_repair_20261212_v1/parent_audit

.venv/bin/python -m experiments.parallel_sample_580_offline audit-prefixes \
  --parent-audit results/parallel_controller_repair_20261212_v1/parent_audit \
  --report results/parallel_controller_repair_20261212_v1/paid_prefix_audit.json

.venv/bin/python -m experiments.runtime_timing_offline inventory \
  --membership configs/standalone_timing_validation_20261212_v1.json \
  --parent results/parallel_sample_580_4_workers_20261211_v1 \
  --output results/runtime_timing_evidence_20261212_v1

caffeinate -is .venv/bin/python -u -m experiments.parallel_sample_580_offline soak \
  --parent-audit results/parallel_controller_repair_20261212_v1/parent_audit \
  --output results/parallel_controller_repair_20261212_v1/soak_sustained_v3 \
  --processes 6 --workers 4 --seconds 7200 \
  --seed-history-calls 110000 --minimum-new-responses 20000 \
  --fixture-parent results/parallel_controller_repair_20261212_v1/soak_sustained_v2/controller \
  --concurrent-scoring --fault-matrix full

caffeinate -is .venv/bin/python -u -m experiments.runtime_timing_offline prepare \
  --membership configs/standalone_timing_validation_20261212_v1.json \
  --native-bindings results/parallel_sample_580_4_workers_20261211_v1/plan.json \
  --evidence results/runtime_timing_evidence_20261212_v1 \
  --repair-verification results/parallel_controller_repair_20261212_v1/soak_sustained_v3 \
  --output results/runtime_timing_validation_20261212_v2

caffeinate -is .venv/bin/python -u -m experiments.parallel_sample_580_offline continue-repaired \
  --parent results/parallel_sample_580_4_workers_20261211_v1 \
  --parent-audit results/parallel_controller_repair_20261212_v1/parent_audit \
  --repair-verification results/parallel_controller_repair_20261212_v1/soak_sustained_v3 \
  --methods dytopo g_designer dysco todycomm --workers 4 \
  --output results/parallel_sample_580_repaired_20261212_v2
```

Do not rerun preparation into an existing root. Reuse verified artifacts or use a
new versioned root after changes. The soak saves `progress.json` and a final
`verification.json`; preparation rejects incomplete/failed sustained evidence.
An offline pass says nothing about live API throughput or method accuracy.
The earlier `soak/` result preserves an interrupted, failed acceptance run;
`soak_lock_candidate/` preserves the first short lock-acquisition screen.
`soak_final/` stopped with a saved response inbox during the setup-path investigation;
its diagnosis is `soak_final_failure.json`. `soak_setup_candidate/` records the
subsequent short setup/lock screen. None of these short or failed runs can
satisfy the two-hour preparation gate. `soak_sustained_v2/` preserves a drained 69-minute attempt with zero errors but
lock-wait p99 above target. `soak_aggregate_candidate/` screens the protected
connection and grouped-window implementation. The sustained `soak_sustained_v3/`
reuses the stopped larger fixture with
`--fixture-parent results/parallel_controller_repair_20261212_v1/soak_sustained_v2/controller`;
the origin and its database/verification hashes remain recorded.

Check and replay without credentials. Include the actual capsule entrypoint,
which verifies native data paths in the same context used by paid launches:

```bash
caffeinate -is .venv/bin/python -u \
  results/runtime_timing_validation_20261212_v2/source/experiments/frozen_launch.py \
  --output results/runtime_timing_validation_20261212_v2 \
  --module experiments.runtime_timing_offline -- check \
  --output results/runtime_timing_validation_20261212_v2
.venv/bin/python -m experiments.runtime_timing_offline check \
  --output results/runtime_timing_validation_20261212_v2
.venv/bin/python -m experiments.parallel_sample_580_offline check \
  --output results/parallel_sample_580_repaired_20261212_v2
.venv/bin/python -m experiments.parallel_sample_580_offline replay-pending \
  --output results/parallel_sample_580_repaired_20261212_v2 \
  --report results/parallel_controller_repair_20261212_v1/paid_prefix_replay.json
```

## Future paid launches

Timing requires an explicit user funding decision file containing `plan_id`,
`purpose: validation_timing`, `funding_confirmed: true`, an aware ISO `expires_at`,
`new_replacement_allowance: 0`, all six integer `budgets_nano_usd`, and `call_caps`
exactly matching the prepared plan. The evidence inventory's context envelopes
are conservative ceilings, not expected bills or approved budgets. Preparation
does not create a timing ledger or funding receipt.
The decision may also record `measurement_conditions` with `cache_state`,
`known_unrelated_account_activity` and `known_unrelated_host_activity`. Omitted
conditions stay `unknown`; the report also records CPU/RAM, OS, Docker resources,
fixed images and thread/cache settings.

Only after those separate authorizations:

```bash
caffeinate -is .venv/bin/python -u -m experiments.runtime_timing run \
  --output results/runtime_timing_validation_20261212_v2 \
  --funding-decision results/runtime_timing_validation_20261212_v2/funding_decision.json \
  --funding-confirmed \
  --key-file /Users/vaelone/Desktop/dynamic-multi-agent/.env

caffeinate -is .venv/bin/python -u -m experiments.parallel_sample_580 run \
  --output results/parallel_sample_580_repaired_20261212_v2 \
  --funding-confirmed \
  --key-file /Users/vaelone/Desktop/dynamic-multi-agent/.env
```

Launchers verify and execute the source capsule. Python reads `OPENAI_API_KEY`
privately from `.env`; shell sourcing and key printing are not used. Caffeinate
covers the supervisor, workers and scoring. An interrupt stops admission and
drains responders; a prior halt/ambiguous dispatch is not retried by rerunning the
command. No runtime guard permits changing prompts, checkpoints, task membership,
quota allocation or call/budget ceilings.

After an interrupted repaired accuracy job, local response reconciliation is
available before preparing its next audited epoch:

```bash
.venv/bin/python -m experiments.parallel_sample_580_offline reconcile-inbox \
  --output results/parallel_sample_580_repaired_20261212_v2 \
  --report results/parallel_sample_580_repaired_20261212_v2/local_response_recovery.json
```

This commits only already-saved responses and preserves every halt. Live or stale
writer locks block it; inspect owners rather than deleting locks automatically.
Unspooled/unsafe calls and incomplete tools remain blocking evidence. A fresh
parent audit, source-bound continuation and later funding authorization are still
required before generating more accuracy responses. Repeated reconciliation is
idempotent and never creates a generation allowance.

## Reports

After a complete uninterrupted timing study:

```bash
.venv/bin/python -m experiments.runtime_timing_offline estimate \
  --output results/runtime_timing_validation_20261212_v2 \
  --target configs/final_test_sample_580.yaml \
  --bootstrap-draws 10000 --bootstrap-seed 20261213 \
  --report results/runtime_timing_validation_20261212_v2/standalone_runtime_estimates.json

# If scoring was interrupted, score saved validation outcomes without generation:
caffeinate -is .venv/bin/python -m experiments.runtime_timing_offline score \
  --output results/runtime_timing_validation_20261212_v2

.venv/bin/python -m experiments.parallel_sample_580_offline status \
  --output results/parallel_sample_580_repaired_20261212_v2
caffeinate -is .venv/bin/python -m experiments.parallel_sample_580_offline score \
  --output results/parallel_sample_580_repaired_20261212_v2
.venv/bin/python -m experiments.parallel_sample_580_offline audit-completion \
  --output results/parallel_sample_580_repaired_20261212_v2 \
  --report results/parallel_sample_580_repaired_20261212_v2/parallel_accuracy_completion.json
```

The estimator replays whole validation trajectories under four workers and the
same rolling RPM/TPM policy, carrying quota between benchmark blocks. It includes
startup, local computation, tools, durable storage, invalid termination and
scoring. It never adds observed quota waits again to simulated waits. Intervals
are conditional on the small validation sample and provider session. They cannot
identify test-difficulty shift, rare tails or parallel interference. Missing,
censored or cached timing stays explicit and cannot become a zero-duration sample.
Parallel accuracy and actual elapsed are separate artifacts, linked to their
preserved parent segments and cumulative paid accounting.
The estimator also reports warm-cache alternatives, service/rate lower bounds,
and separate slow-service, maximum-call, tool/scorer, host and account-contention
scenarios. Repeating observed per-call work to a native ceiling assumes unchanged
prompt sizes and is not a runtime upper bound. Infeasible scenarios remain explicit.
Scorer setup is separated from each question's scoring work and charged once per
benchmark, using the larger observed warm-up/measured setup. Encoder lock waits
stay outside encoder service time. The warm-cache alternative assumes process
startup work is already complete; it is a sensitivity scenario, not another
measured trial. Scoring-only recovery preserves results but cannot make an
interrupted launch qualify for the primary standalone estimate.
Preparation also writes `public_coverage_audit.json`, comparing public input
lengths and MMLU subject coverage with the fixed target. It reports gaps without
changing the frozen sample, method settings or extrapolation weights. It uses no
correctness scores or reference values, and stays outside runtime agents.
