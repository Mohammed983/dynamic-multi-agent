# HumanEval integration and isolated code evaluation

## Current split decision — December 1, 2026

The active HumanEval split is now **60 training / 24 validation / 80 test**,
versioned in `configs/humaneval_sources_v2.yaml` and prepared under
`data/prepared/humaneval_v2`. The default HumanEval config points to v2. Fresh
offline plans are `results/humaneval_v2/{train,validation,test}_plan.json`;
`results/humaneval_v2/split_migration_audit.json` records the transition.

Membership is explicit, rather than a new contiguous cut of the seed-42 order:
retain all 50 prior test tasks and add the last 30 prior training tasks. Keep the
first 24 prior validation tasks in validation; move its final eight to training
alongside the first 52 prior training tasks. The complete set of 32 historical
validation tasks stays out of the new test set. Selection uses IDs and frozen
order, not correctness scores. Local generation records identified no previously
generated HumanEval tasks outside the old validation set. No new model calls or
candidate-code evaluation were required for this migration.

The original source lock, preparation, experiment plans and 282-question POC
cohort retain their original membership and hashes. Those historical studies
still contain 32 HumanEval validation questions; they are not relabeled as v2.
Changing the current split does not automatically change any frozen comparison
cohort. Future controller training and final testing must use v2 consistently;
old source-bound execution plans require fresh plans after executable changes.
One outcome changes the 80-task test accuracy by 1.25 percentage points.

The original implementation record below documents the superseded v1 design.

Status: implemented and verified on 2026-11-22. No live model experiments or
controller training were run in this milestone.

## Goal and agreed decisions

Make HumanEval the sixth benchmark ready for future controlled experiments,
following the preparation, integrity-checking, frozen-plan, and runner patterns
already used for Multi-Arith, SVAMP, and MMLU.

- Custom split: **82 training / 32 validation / 50 test tasks** out of 164.
- This replaces the earlier proposed 49/33/82 allocation.
- Keep task membership frozen before collecting model outcomes.
- Every reasoning agent uses the same coding instruction.
- Agents and the final synthesizer return function-body continuations, matching
  HumanEval's original completion contract.
- One final synthesis agent receives the original task and final agent responses.
- No code execution, correctness labels, or execution feedback during reasoning
  or synthesis. Evaluate only after the final program is frozen.
- Use local Linux containers through the Docker CLI, with Docker Desktop or Colima.
- Retain the 12-feature controller layout using explicitly versioned structural
  agreement proxies. Their limitations are a research concern to revisit.

This milestone builds the future reasoning/evaluation path and verifies it using
scripted model responses, synthetic programs, and evaluator sanity checks. It does
not run real LLM baseline experiments, generate paired edge-utility research data,
train the MLP, or demonstrate an accuracy improvement.

## 1. Pinned data and custom partitions

Pin the original HumanEval release to a full source revision and file checksum.
Verify all 164 task IDs and fields: task_id, prompt, entry_point, test, and
canonical_solution. Preserve the original prompt bytes/text without rewriting.

Use a deterministic task permutation with partition seed 42. Assign the first 82
tasks to training, the next 32 to validation, and the last 50 to test. Audit
duplicate prompts first; if groups prevent exact counts without leakage, stop and
report instead of silently splitting a group or changing the allocation.

Selection seeds, subset limits, topologies, agents, and rounds cannot change split
membership. Every snapshot, repeated rollout, edge example, and generated program
inherits its source task's partition. No post-outcome reshuffling is allowed.

Artifacts:

- Public task files with IDs, unchanged prompts, entry points, and provenance.
- Separate evaluator files with tests and canonical solutions.
- Frozen membership and duplicate audit.
- Source lock and completion manifest with checksums and schema versions.

Tests and canonical solutions never enter runtime prompts or controller inputs.
Visible examples already in the original docstring remain public task content.
Provide fetch, prepare, check, and plan commands with offline checks and overwrite
refusal. Preparation performs no generation or provider-account access.

Reports must say custom HumanEval held-out subset, not full standard HumanEval.

## 2. Continuations and final synthesis

Agents receive the original function scaffold and a shared instruction to return
only a compatible continuation. Preserve indentation and store raw output
separately from the extracted continuation.

Accept a raw continuation or exactly one enclosing Python code fence. Remove only
the enclosing fence; preserve enclosed indentation. Reject ambiguous multiple
blocks or surrounding explanations. Do not silently dedent, repair syntax,
replace signatures, or choose among alternative programs.

Assemble programs as original prompt + extracted continuation. Parse syntax
without executing. Track extraction and syntax status separately; syntactic
validity is not functional correctness.

After the final reasoning round, the synthesizer receives the original prompt and
final responses in ascending agent-ID order. It emits one continuation. It sees
no evaluator tests, reference solution, or execution results.

Use the same synthesizer model, prompt, input order, and output budget across
compared multi-agent topologies. Count its tokens and latency separately and in
totals. Invalid final output is a recorded failure, not an invitation to regenerate
until a test passes. Retain individual final agent programs for optional offline
diagnostics, never for hidden-test-based selection of the primary answer.

## 3. Code features and checkpoint compatibility

Keep 12 feature positions. For code tasks, construct structural keys from ASTs of
assembled programs, ignoring comments, formatting, and source locations while
preserving names, literals, operators, statement order, and executable structure.
Use keys for pair agreement, structural consensus, and support changes. Unparseable
programs have unavailable structural agreement; two invalid programs do not agree.
Retain reference-free response-similarity signals.

Use deterministic key counting for structural consensus. Do not use numeric voting
on code; the final system answer comes from synthesis.

Record a code-specific feature interpretation such as python_ast_v1 in traces,
training examples, and checkpoints. Reject incompatible numeric/option controller
checkpoints even if their input dimensions match. Preserve existing benchmark
behavior and loading of existing checkpoints outside code runs.

### Research concern to revisit

AST matching is not behavioral equivalence. Different correct programs may have
different trees, and identical programs can share a bug. Keep the calculation
replaceable and label its interpretation explicitly. Future validation/ablations
should assess whether these signals help. Changing them requires versioning and
may require recollecting labels, retraining, and rerunning comparisons.

## 4. Isolated evaluator and local setup

Target the Docker CLI. Document Colima as a CLI-oriented macOS setup path and
support an existing Docker Desktop runtime. Add explicit setup/build instructions,
a runtime preflight, and an evaluator image pinned to a Python version and base
image digest, with evaluator-source hashes.

Ordinary evaluation must not automatically install software, start a VM, pull
images, or fall back to execution on the host.

Follow HumanEval's functional assembly: original prompt + completion + test code +
the check(entry_point) invocation. Run each candidate in a fresh container with:

- Network disabled, non-root user, read-only root filesystem.
- All capabilities dropped, no privilege escalation, default seccomp protection.
- One CPU, 512 MiB memory, and a 64-process limit.
- Bounded writable temporary storage; no repository/home/credential/socket mounts.
- Only the current job inputs, with stdout/stderr capture bounded to 64 KiB.
- Three-second candidate execution timeout and separate 30-second outer deadline.

Make limits configurable and freeze them in plans. Record image ID, architecture,
limits, and execution duration. Kill/remove only the current job container after
timeout or interruption, without broad cleanup commands.

Isolation protects the host; passing tests is not a proof of general correctness.
Do not treat the original Python reliability guard as a security sandbox.

## 5. Scoring, accounting, and reporting

Initially produce one synthesized program per task per system run. Report pass@1
on the custom held-out subset. Agent count is not pass@k; hidden-test best-of-agent
performance is not the primary score.

Report planned/generated/evaluated counts, passed counts, evaluated-task accuracy
with confidence intervals, and missing IDs. Label partial results explicitly.
On 50 test tasks, one changed outcome changes accuracy by two percentage points;
small improvements need cautious interpretation. Repeated generations do not
replace distinct test tasks.

Distinguish extraction, syntax, assertion, runtime, timeout, resource-limit,
provider, and evaluator-infrastructure failures. Candidate failures count as
incorrect. Infrastructure/provider failures are separately identified and cannot
silently disappear or be conflated with candidate incorrectness. Preserve failure
evidence; no automatic generation retries until successful.

Report reasoning and synthesis tokens/latencies separately and combined. Report
container execution time separately, plus communication edges and traces.

For one topology, planned generation requests are:

tasks x (agents x rounds + 1 synthesis call)

Report execution-job counts separately. Full-partition planning does not collect
paired edge-intervention labels or fix a future training budget.

## 6. Verification and acceptance

Offline tests cover pinned source validation, 82/32/50 membership, no task leakage,
exact prompt preservation, private evaluator fields, continuation/fence/indentation
handling, syntax failures, synthesis ordering, no execution feedback, structural
keys/masks/consensus, feature/checkpoint compatibility, and synthesis accounting.

Use scripted backends for empty, ring, fully connected, and heuristic end-to-end
runs. Verify stale/tampered plans and conflicting overrides fail before inference.
Run all existing benchmark regressions.

Container tests use synthetic programs: correct/wrong results, exceptions, syntax
errors, infinite loops, output/resource bounds, blocked network/host-file access,
infrastructure errors, and container cleanup. Never substitute host execution
when containers are unavailable; report integration checks as incomplete.

Real-data acceptance, without LLM calls:

1. Fetch and verify all 164 tasks.
2. Prepare and check the custom partitions and complete-pool plans.
3. Check canonical solutions against their tests inside isolated containers as
   evaluator sanity checks, never as model performance results.
4. Confirm private tests/solutions cannot enter agent/controller inputs.
5. Report offline and container tests separately.

## Delivery sequence

1. Dataset adapter, custom membership, and preparation.
2. Continuation handling and final synthesis.
3. Versioned structural code features.
4. Container evaluator, setup instructions, and preflight.
5. Shared runner/planner integration, reporting, and documentation.
6. Offline and isolated-execution verification.

The end result is HumanEval infrastructure ready for future controlled reasoning
experiments. Live experiments, research-label collection, controller training,
and claims about dynamic communication improvements remain subsequent work.


## Verification record (2026-11-22)

- Prepared and checked the pinned 164-task release with exactly 82/32/50 tasks;
  full-partition train/validation/test plans were written and independently checked.
- Scripted generation covers empty, ring, fully connected, and heuristic policies,
  synthesis ordering/costs, durable call journals, and separate offline scoring.
- The offline regression suite passed: 286 tests; 10 opt-in container tests skipped.
- The opt-in container suite passed separately: 10 tests, including incorrect code,
  exceptions, syntax/extraction failures, time/output/memory limits, blocked host
  paths/network access, read-only root, configured cgroup limits, and cleanup.
- All 164 original reference solutions passed their original tests inside isolated
  Linux arm64 containers using Python 3.11.14. This is evaluator sanity evidence,
  not generated-model performance. The local record is
  `results/humaneval_canonical_sanity.jsonl`.
- Dependency consistency and whitespace checks passed.

The dedicated `colima-humaneval` context and immutable evaluator image are set up
locally. Setup/build commands are in the README. No model baselines, paired
edge-utility research labels, or learned-controller results were produced.
The custom split and AST-proxy research concerns above remain in force.
