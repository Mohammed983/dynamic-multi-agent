# Shared OpenAI API rate budget

Recorded December 2, 2026 from the user's December 1 account-dashboard
[screenshot](../research/openai_rate_limits/2026-12-01_gpt4o_mini_dashboard.png).
Machine-readable policy: [configs/openai_rate_limits.json](../configs/openai_rate_limits.json).

For `gpt-4o-mini-2024-07-18`, the supplied account limits are **5,000 requests
per minute and 2,000,000 tokens per minute**. The user explicitly wants faster
scheduling while allowing this instance plus six other equally active instances.
Do not assume five-second sequential pacing is required by these rate limits.

For fresh preparations, use a per-instance planning allowance of **500 RPM and
200,000 reserved TPM**. Across seven instances this is **3,500 RPM and
1,400,000 reserved TPM**, using 70% of each supplied account limit. Count every
worker/client within an instance against that same instance allowance. Do not
give each worker its own full allowance.

Pace against both dimensions. A 0.12-second start gap corresponds to the request
allowance alone; it does not ensure token compliance. Reserve prompt tokens plus
the maximum output allowance before dispatch, including in-flight work, and wait
when either allowance is exhausted. Preserve task/round dependencies and durable
accounting while parallelizing independent questions where supported.

AgentPrune now implements the opt-in `seven_instance_reserved_v1` scheduling
profile: 500 RPM, 200,000 reserved TPM and a 0.12-second request-only minimum gap.
`src/methods/agentprune/pacing.py` enforces both rolling 60-second allowances with
durable admission history shared across backend recreation and stages within a
study. Each study is one quota participant; do not allocate multiple full shares
to workers or overlapping studies in one instance. Source identity binds the
shared policy and screenshot. Legacy configurations retain the five-second profile.
The pacing and method suite passed 208 tests before the new paid launch.

This does not retroactively change frozen studies. The completed AgentPrune
282-question run retains its original five-second pacing. Existing method-specific
profiles such as 300 RPM / 1M TPM describe their historical scheduling and must
not be treated as seven-instance allocations. Applying the new scheduling
requires compatible enforcement and fresh plans, preserving old journals and hashes.

OpenAI documents separate RPM/TPM limits, shared organization/project limits and
rate-limit response headers in its [rate-limit guide](https://developers.openai.com/api/docs/guides/rate-limits).
The screenshot is account-specific evidence; it does not authorize spending.


ST-EVO's completed December 2 development run recorded an actual peak of 61 RPM
and 202,281 reserved TPM. This stayed within the supplied account limits even
with seven equal instances, while exceeding the extra per-instance 200,000 TPM
planning allowance by 1.1405%. The admission-clock expiry defect and original
strict-audit failure are preserved in the final results index. For future fresh
ST-EVO plans, schema-v2 enforcement retains reservations until 60 seconds after
recorded dispatch and keeps uncompleted requests reserved. It also closes unused
admissions when authorization expires before dispatch. This correction does not
rewrite frozen study sources, historical rate states or plan hashes.
