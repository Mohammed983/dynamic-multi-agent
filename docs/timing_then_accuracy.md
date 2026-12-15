# Run remaining accuracy from a terminal

The reviewed December 14 recovery resumes DySCo's 37 remaining HumanEval
questions after its single unanswered API request. The other five methods have
580 saved and scored outcomes each:

```bash
bash /Users/vaelone/Desktop/dynamic-multi-agent/experiments/resume_dysco_sample_580.sh --funding-confirmed --confirm-exact-failed-request-replacement
```

It retains all paid responses, scores, unknown charges and cumulative call
counts, within the existing budget and physical-call ceiling. The explicit
replacement flag covers only the named unanswered request. See
[the recovery guide](dysco_accuracy_recovery_20261214.md) for the frozen review,
offline checks and new output/log paths.

## December 13 four-method launcher

The preceding accuracy epoch used this preserved launcher:

```bash
bash /Users/vaelone/Desktop/dynamic-multi-agent/experiments/run_remaining_sample_580.sh --funding-confirmed
```

It runs DyTopo, G-Designer, DySCo and TodyComm in parallel with four question
workers each through the existing frozen capsule in
`results/parallel_sample_580_repaired_20261213_v1`. Saved responses and outcomes,
ST-EVO's and AgentPrune's completed results, cumulative dollar/call caps and held
charges carry forward. Python reads `.env` privately. `caffeinate -is` covers
generation, scoring and a final offline audit of all six methods at 580 saved
and scored outcomes each. It performs no timing study or bootstrap estimation.

Keep the terminal open. Progress prints every minute; detailed worker logs are
`results/parallel_sample_580_repaired_20261213_v1/<method>/run.log`. A successful
run prints `COMPLETE` and the path of a fresh `completion_<timestamp>_<pid>.json`
report in that same root. Failure stops the script, preserves evidence and
does not automatically retry. Ctrl+C lets the supervisor drain in-flight calls.

To verify the existing packet without credentials or provider access:

```bash
bash /Users/vaelone/Desktop/dynamic-multi-agent/experiments/run_remaining_sample_580.sh --check
```

This wrapper delegates directly to the unchanged prepared accuracy entrypoint;
it does not change the scientific executable capsule or its plan. The observed
average question runtime decision is recorded in
`configs/observed_question_timing_20261213_v1.json`.

## Historical timing-then-accuracy coordinator

The earlier coordinator below retains its original estimation dependency. Its
December 13 run was interrupted during estimation after timing completed. Use
the accuracy launcher above for the remaining final-test work.

Run this once from any directory:

```bash
bash /Users/vaelone/Desktop/dynamic-multi-agent/experiments/run_timing_then_accuracy.sh --funding-confirmed
```

The terminal owns this coordinator. Codex does not need to poll the job or spend
tokens monitoring it. Keep the terminal running. The earlier December 12 timing
process stopped on G-Designer's HTTP 520 error; the current command uses the
reviewed December 13 recovery packet. It retains the completed DyTopo, ST-EVO and
AgentPrune timing trials and starts only G-Designer, DySCo and TodyComm. If this
new packet is already running, the coordinator attaches without duplicating it.
See [the G-Designer review](g_designer_timing_recovery_20261213.md) for the retained
failed trial, cumulative accounting and freshness rules.

The stages run in this order:

1. Finish the frozen timing study: reuse the three reviewed complete 144-question
   method trials and run the remaining three sequentially with four workers each.
   Every method must have its own complete fresh uninterrupted trial. All 864
   outcomes and scores, reviewed lineage and a clean recovery launch are required.
2. Save benchmark-stratified standalone runtime estimates with 10,000 bootstrap
   draws and the frozen seed. Estimation runs offline and may take substantial
   local CPU time. Its log and periodic heartbeat distinguish it from inference.
3. Run the prepared repaired accuracy continuation in
   `results/parallel_sample_580_repaired_20261213_v1`: DyTopo, G-Designer, DySCo and
   TodyComm in parallel, four workers each. The 1,559 remaining outcomes reuse
   all paid prefixes. ST-EVO and AgentPrune retain their completed 580 results.
4. Audit all six methods at 580 saved and scored outcomes each. Save actual
   parallel elapsed separately from the standalone estimates.

The funding flag authorizes both paid stages when needed, within their existing
source-bound budgets, physical-call ceilings and zero replacement allowance.
Python loads `OPENAI_API_KEY` privately from `.env`; the shell never sources it.
Caffeinate covers waiting, generation, tools, scoring, estimation and auditing.
Method prompts, checkpoints, model, decoding, rate settings, membership and
historical evidence remain unchanged. No new funding receipt is made by preparing
or checking this coordinator.

## Logs and status

Everything for the coordinator is under
`results/timing_then_accuracy_20261213_v1/`:

- `pipeline.log`: timestamped stage transitions and periodic per-method saved,
  scored, cumulative physical-call, known-cost and held-charge counts.
- `status.json`: the latest coordinator event; `events.jsonl` preserves the
  append-only event history, commands and stop reasons.
- `standalone_estimates.log`, `accuracy_generation.log`, and
  `completion_audit.log`: detailed output for each owned command. A newly started
  timing stage uses `timing_generation.log`; an attached timing
  supervisor continues to use its existing method logs.
- Per-method `run.log`, traces and safe call/database timing telemetry remain
  inside each bound timing or accuracy root. The coordinator does not copy
  prompts, responses or provider diagnostics into its terminal progress lines.
- `standalone_runtime_estimates.json`, `validation_timing_report.json` and
  `parallel_accuracy_completion.json`: final reports. Each offline report stage
  records a separate hash manifest before the next stage can start.

Read the latest status without launching anything:

```bash
/Users/vaelone/Desktop/dynamic-multi-agent/.venv/bin/python \
  /Users/vaelone/Desktop/dynamic-multi-agent/experiments/timing_then_accuracy.py status \
  --pipeline /Users/vaelone/Desktop/dynamic-multi-agent/results/timing_then_accuracy_20261213_v1
```

You will see `COMPLETE` when every stage has passed. On an error, you will see
`STOPPED` and the relevant log path. No downstream paid stage starts after a
failed timing or estimation stage. A failed or interrupted timing trial is not
silently resumed as fresh measurement. Reviewed whole-method reuse is explicitly
bound to the recovery policy; the aborted G-Designer trial remains separate. Partial reports, stale locks and new
failed/unknown dispatches require review; the script never removes them or
automatically replaces an item.

Ctrl+C stops the coordinator and signals only a child it launched, allowing that
child to drain its saved responses. An attached external run is left running.
Repeating the command reuses verified complete stages, but does not retry a
failed paid run. A second coordinator is rejected by an exclusive writer lock.

## Preparation and verification

The prepared coordinator freezes its own Python and shell source and binds the
exact two existing source capsules and timing funding decision. It executes
those capsules directly, so an unrelated workspace edit cannot change a running
research method. Do not edit its `pipeline.json` or source hashes. Prepare a new
versioned coordinator after changing its executable code.

The preparation command used for this handoff was:

```bash
.venv/bin/python experiments/timing_then_accuracy.py prepare \
  --pipeline results/timing_then_accuracy_20261213_v1 \
  --timing results/runtime_timing_validation_20261213_recovery_v1 \
  --accuracy results/parallel_sample_580_repaired_20261213_v1 \
  --funding-decision results/runtime_timing_validation_20261213_recovery_v1/funding_decision.json \
  --key-file /Users/vaelone/Desktop/dynamic-multi-agent/.env
```

Preparation is exclusive; do not repeat it into the existing output root.
The offline tests use temporary SQLite ledgers and scripted child commands, block
network access, and make no provider calls. They cover live attachment, complete
and failed phase gates, inherited held charges, completed-method reuse, repeated
invocation, source tampering, duplicate writers, partial reports, private key
handling and signal ownership.
