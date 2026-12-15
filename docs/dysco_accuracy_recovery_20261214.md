# DySCo accuracy recovery, December 14

The December 13 accuracy continuation ended at 05:14 ET on December 14. Five
methods have 580 committed and scored outcomes each. DySCo has all 500
numeric/option questions and 43 of 80 HumanEval questions committed and scored;
37 HumanEval questions remain, including partial questions with saved responses.

The unanswered request is `humaneval/HumanEval/14/round/1/verify/5`. Its provider
exception reached frozen `src/openai_client.py:113` with no HTTP status. This
maps to the connection/timeout category; the underlying transport exception was
not retained. There is no saved response inbox for that lease. Its possible
charge, 1,544,100 nano-USD ($0.0015441), remains reserved. The later RuntimeErrors
are worker shutdowns after the initial exception, not separate paid failures.

`configs/dysco_accuracy_recovery_20261214_v1.json` locks one exact unanswered
request, hash and lease. Preparation creates a fresh run under
`results/dysco_accuracy_recovery_20261214_v1`, with an untouched parent snapshot,
all saved responses, identical outcome/score bytes, cumulative costs and physical
attempts, unchanged dollar and call ceilings, and only DySCo active. The inherited
two-hour controller verification remains applicable: its tested broker,
telemetry and load-generator bytes are unchanged and its tested evidence size
exceeds twice the new paid controller size. No new controller performance claim
is made. Scientific algorithms, prompts, checkpoint identities and membership
remain fixed. Preparation creates neither a funding receipt nor provider calls.

Offline preparation and checks:

```sh
.venv/bin/python -m experiments.recover_dysco_accuracy prepare
.venv/bin/python -m experiments.recover_dysco_accuracy check
.venv/bin/python -m experiments.recover_dysco_accuracy replay
```

The prepared launch command is:

```sh
bash /Users/vaelone/Desktop/dynamic-multi-agent/experiments/resume_dysco_sample_580.sh --funding-confirmed --confirm-exact-failed-request-replacement
```

Running it explicitly authorizes one replacement of the named unanswered
request and the remaining DySCo work within the existing $30 and 45,240-physical-
call ceilings. The original attempt and its unknown charge stay counted. A
changed reconstructed request is rejected. Saved valid and invalid outcomes are
reused, and the other five methods generate no calls. The source-bound receipt
names the single replacement and four workers. Every new failure stops without
automatic retry. The original paid controller, halt, capsule and receipts remain
unchanged. The wrapper keeps the computer awake through generation, scoring and
a final offline audit of all six methods. The method log is
`results/dysco_accuracy_recovery_20261214_v1/dysco/run.log`.

Verification completed offline: 14 recovery tests passed, the actual frozen
launcher's check passed, and all 91 saved responses across four partial HumanEval
questions replayed. HumanEval/14 reconstructed the exact reviewed failed-request
hash. The pinned isolated evaluator passed an independent addition-function toy.
No provider calls, final-task program execution or funding receipt occurred.
The readiness index is
`research/dysco_accuracy_recovery_readiness_20261214.json`.
