# G-Designer timing failure and reviewed recovery

The API returned HTTP 520 during G-Designer's first four-question warm-up batch
on December 12 at approximately 9:22 p.m. America/Detroit time. The safe telemetry
records `OpenAIError`, phase `provider`, and status 520. The dataset, model output
parser, local tools and SQLite scheduler did not cause this recorded exception.
The evidence cannot establish whether the provider processed or billed the
failed request: no completion, usage or provider request ID was saved for it.

Three concurrent requests returned successfully and were committed before the
workers drained. The fourth reservation remains held. No G-Designer question
completed. The launcher and terminal coordinator stopped as designed, so DySCo,
TodyComm, estimation and final-accuracy continuation never started.

The review is
`results/runtime_timing_recovery_review_20261213_v1/review.json`, ID
`dd5db8a83958d66b469c6e3894e8cdfea8b294dabe39c186eb63e2084d32c646`.
It binds a consistent controller snapshot, the original event head and receipt,
call metadata, operational telemetry, all original trace/work hashes and outcome
and score hashes. The parent remains at event 17866,
`8af0fa3a819640ecbba5ea946613fa55355f5b5513fa70ab30f0a606747014a5`.

## What changed

The recovery keeps the complete DyTopo, ST-EVO and AgentPrune 144-question
measurements, with their original outcomes, scores, traces, startup records and
scoring timings. It verifies each completed method's zero exit status, exact
sample membership, one session, complete traces and absence of cached timing.
Native method source, timing instrumentation and worker behavior must match.

G-Designer's aborted warm-up batch remains separate diagnostic evidence. A new
fresh process runs its same full 144-question validation sample, then DySCo and
TodyComm run sequentially. The new G-Designer ledger has no cached calls, graph
memos, tool results or timing traces from the interrupted trial. This preserves
fresh cold/warm measurement instead of assigning cached work a zero duration.
No complete G-Designer outcome is discarded or replaced.

The reporter accepts reviewed complete **whole-method trials** across source-bound
epochs. It still rejects missing, cached, censored, resumed or failed primary
question trajectories. It explicitly reports the inherited trials, aborted
trial and different collection epochs. It makes no claim that its bootstrap
intervals estimate failure frequency or provider drift.

All original G-Designer charges are retained: 733,200 nano-USD known and
1,731,600 nano-USD held. Four original physical calls remain counted. The new
cumulative G-Designer ceiling is 2,164: those four attempts plus the original
2,160-call allowance for one clean trial. Its ledger budget also retains the
known and held amounts in addition to the fresh context envelope. Other timing
ceilings and all final-accuracy ceilings remain unchanged. No parent receipt,
hash or halt is rewritten. API request retries remain disabled.

The recovery packet is
`results/runtime_timing_validation_20261213_recovery_v1/`, source plan
`60682d38e1b90febec72d7af6b281d995a538b00596cf2d25973d9a4d81ae736`.
The policy lock is `configs/standalone_timing_recovery_20261213_v1.json`.
The terminal coordinator also shows safe HTTP status and the worker-log path on
future provider failures, so its stop reason is actionable without reading raw
SDK diagnostics.

## Start from the terminal

```bash
bash /Users/vaelone/Desktop/dynamic-multi-agent/experiments/run_timing_then_accuracy.sh --funding-confirmed
```

The current wrapper targets
`results/timing_then_accuracy_20261213_v1/`; the old December 12 pipeline and its
logs remain unchanged. The command runs the three remaining timing methods,
saves the standalone estimates, then runs the existing remaining accuracy work.
Caffeinate, private Python `.env` loading, detailed stage logs, progress counts
and stop rules remain in place. Preparation and testing make no provider calls;
the terminal command is the launch step.
