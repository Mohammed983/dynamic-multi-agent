# Single-worker validation latency

This is a fresh study, separate from the December 12–13 four-worker measurements.
Its decision lock is `configs/single_worker_timing_20261214_v1.json`. It retains the
same frozen validation identities: 20 measured and four warm-up questions per
benchmark, six benchmarks, 120 measured plus 24 warm-ups per method. MLP is excluded.

All 13 methods execute **one at a time**, with **exactly one question worker**.
The implementation directly calls each question synchronously; it has no question
executor/thread pool. Native methods retain their algorithms, prompts, checkpoints,
local tools, stopping rules and internal execution. The baseline methods use the
existing native single-agent/graph functions and fixed static_sparse edges.
Self-Consistency HumanEval uses the separately prepared opt-in AST adaptation;
that is explicitly different from the historical baseline's unsupported records.
No references or hidden tests enter generation. Final functional scoring is not
performed in this latency-only study; G-Designer retains its native public tools.

The primary statistic is the arithmetic mean of complete uncached per-question
monotonic generation durations over the 120 measured questions, with benchmark
breakdowns. Warm-ups are separate. Admission/quota waits and durable response and
outcome storage are included and disclosed separately from API service. Startup,
client construction and report generation are outside question timers. One worker
does not guarantee zero rate-limit waiting; the fixed allocation remains 500 RPM,
200,000 reserved TPM, 0.12 seconds between starts. Avoid other inference jobs on
the same account and heavy host activity. Provider speed and caching can vary;
this is observed runtime under disclosed conditions, not a hardware-independent
constant. No division by worker count or subtraction of waits creates a measured
standalone latency.

## Offline checks

```bash
bash experiments/run_single_worker_timing.sh --prepare
bash experiments/run_single_worker_timing.sh --check
```

Preparation freezes a new executable capsule and checks existing scientific assets.
It makes no provider calls, creates no funding receipt, and does not start inference.
The output is `results/single_worker_timing_20261214_v1`. Old plans, journals,
checkpoints, costs, traces and hashes are unchanged.

## Explicit live launch

Choose a per-method USD cap before launching; the same cap applies separately to
each of 13 methods. This example permits at most $65 in total, not an expected bill:

```bash
bash experiments/run_single_worker_timing.sh --funding-confirmed --budget-usd-per-method 5
```

This starts a detached session wrapped in `/usr/bin/caffeinate -is`. Closing the
terminal/chat does not terminate it. The printed PID belongs to the detached job.
Logs and the launch record are saved under the output directory. A supervisor
lock and an active-method lock prevent duplicate/concurrent runs. Every response
is committed durably by the existing controller before use; each outcome and
trace is saved before moving to the next question. SQLite uses WAL/FULL durability.

For a foreground launch, the explicit caffeinate command is:

```bash
caffeinate -i -s bash experiments/run_single_worker_timing.sh --foreground --funding-confirmed --budget-usd-per-method 5
```

The foreground script also applies caffeinate itself; the outer wrapper is optional.

**Caffeinate does not override MacBook lid-close sleep.** Keep the Mac plugged in
with the lid open, or use a supported powered closed-display setup. A detached
process cannot run while the machine is asleep or powered off. If uninterrupted
lid-closed operation is essential without a supported setup, use an always-on host.

A macOS continuous-versus-absolute clock guard detects sleep longer than two
seconds and also flags wall/monotonic clock discontinuities. The current method
trial becomes ineligible for primary timing; its partial traces, responses and
charges remain preserved. Abrupt power loss/kill can leave an unanswered paid
request conservatively reserved; it is never silently retried. A provider failure,
unknown usage, operator stop or budget exhaustion also stops the study without
replacement. Other forms of network degradation can increase latency without a
detectable sleep event; the measurements still reflect those collection conditions.

## Inspect and stop

```bash
tail -f results/single_worker_timing_20261214_v1/supervisor.log
# Per-question progress:
tail -f results/single_worker_timing_20261214_v1/dysco/run.log
# Offline, including partial studies:
bash experiments/run_single_worker_timing.sh --report
# Stop before the next provider dispatch:
touch results/single_worker_timing_20261214_v1/STOP
```

Versioned `report_*.json` files contain latency means, medians, API service,
admission waits, warm-ups, invalid counts, and method eligibility. Partial groups
are diagnostics only. Complete means require all 144 fresh traces from one
uninterrupted method trial. No interrupted run can be relaunched into a primary
trial by replaying saved answers. Recovery or a new trial requires a fresh reviewed
plan; this launcher intentionally refuses to automatically resume any started study.

## Recovery after the December 14 lid closure

The first six methods completed cleanly. Static sparse stopped on detected
sleep/clock discontinuity; all 382 requests have saved responses and no charge
is held unknown. The interrupted method remains censored. The six research
methods had not started. The reviewed recovery reuses the six complete trials
and collects a **fresh whole** Static sparse trial plus those six research trials.
Historical records and charges remain unchanged. Membership and algorithms match.
The recovery copies every executable/scientific source from the original frozen
capsule byte-for-byte and adds only recovery orchestration. Later workspace
DySCo edits are excluded from this continuation.

Prepared output: `results/single_worker_timing_recovery_20261214_v1`.

```bash
bash experiments/resume_single_worker_timing.sh --check
bash experiments/resume_single_worker_timing.sh --funding-confirmed --restart-interrupted-trial --budget-usd-per-method 5
```

The explicit restart flag authorizes a fresh 144-question Static sparse
measurement, not a replacement for an unknown paid request. The example caps
new spending at $5 for each of seven methods ($35 total), separately from the
old study's already-paid charges. It is not an expected bill. This command
starts detached and wraps the job in caffeinate. Keep AC power and the lid open;
closing the lid can trigger the same stop again.

```bash
tail -f results/single_worker_timing_recovery_20261214_v1/supervisor.log
bash experiments/resume_single_worker_timing.sh --report
```

`combined_report_*.json` files link each method to its original or fresh evidence
root and include cumulative costs, including the old interrupted Static sparse
trial. The six completed methods are not regenerated. The new recovery also
refuses automatic restart if interrupted again; inspect its evidence first.


## Second recovery: DyTopo sleep interruption

Static sparse completed in the first recovery. DyTopo then stopped on a detected
sleep/clock discontinuity; all 174 requests have saved responses and no unknown
holds remain. Seven complete methods can be reused. The second recovery preserves
both earlier interrupted trials and the original scientific capsule, and runs a
fresh whole DyTopo trial followed by the five unstarted methods, one worker each.

```bash
bash /Users/vaelone/Desktop/dynamic-multi-agent/experiments/resume_single_worker_timing_v2.sh --check
bash /Users/vaelone/Desktop/dynamic-multi-agent/experiments/resume_single_worker_timing_v2.sh --funding-confirmed --restart-interrupted-trial --budget-usd-per-method 5
```

The $5 example caps new spending at $30 across six methods, not an expected bill.
It detaches and applies caffeinate. Keep AC power connected and the lid open.
Logs and versioned combined reports are saved under
`results/single_worker_timing_recovery_20261214_v2`. The previous spent $1.02820605
is retained cumulatively, including both interrupted trials. No completed method
is regenerated and no old hash is rewritten.


## Omit unstarted DySCo during the second recovery

The user's current requested timing scope excludes DySCo. The detached
`skip_dysco_handoff` coordinator waits for the existing G-Designer trial to finish,
drains the old supervisor at the method boundary, then runs only the unstarted
TodyComm worker using its existing funding receipt and original $5 cap. No active
question is interrupted; existing source capsules and receipts are not edited.

Progress: `results/single_worker_timing_recovery_20261214_v2/skip_dysco_handoff/run.log`.
The original supervisor log ends at the handoff; TodyComm continues in its original
method log. `requested_scope_report.json` in the handoff directory assesses the
twelve requested methods and labels DySCo excluded. Original all-thirteen reports
remain incomplete. If an earlier method fails or sleeps, the handoff stops without
starting TodyComm or retrying a question. As before, keep power connected and the
lid open. The coordinator is source-bound by its separate immutable plan and
adds no API calls beyond the already authorized TodyComm method trial.
