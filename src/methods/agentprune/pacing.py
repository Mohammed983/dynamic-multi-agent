"""Durable per-study RPM/TPM admission; one study is one of seven budget shares."""
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import time
from .artifacts import identity, seal, verified


class RateGate:
    def __init__(self, root, study_id, config, *, clock=None, sleep=None):
        self.root, self.study_id, self.config = Path(root), study_id, config
        self.clock, self.sleep = clock or time.time, sleep or time.sleep
        repo = Path(__file__).resolve().parents[3]
        policy = json.loads((repo/'configs/openai_rate_limits.json').read_text())
        evidence = repo/policy['evidence']['path']
        if hashlib.sha256(evidence.read_bytes()).hexdigest() != policy['evidence']['sha256']:
            raise ValueError('Rate-limit evidence changed.')
        allowance = policy['per_instance_planning_budget']
        if (policy['model'] != config.model or policy['concurrent_instances'] != 7 or
                config.requests_per_minute > allowance['requests_per_minute'] or
                config.reserved_tokens_per_minute > allowance['reserved_tokens_per_minute'] or
                7*config.requests_per_minute > policy['account_limits']['requests_per_minute'] or
                7*config.reserved_tokens_per_minute > policy['account_limits']['tokens_per_minute']):
            raise ValueError('Rate configuration exceeds the reviewed seven-instance share.')
        self.binding = identity(dict(study_id=study_id, policy=policy, config=config.to_dict()))

    def admit(self, prompt, guard):
        # Same conservative prompt bound as the cost ledger, plus output cap.
        tokens = len(prompt.encode()) + 1024 + self.config.max_output_tokens
        if tokens > self.config.reserved_tokens_per_minute:
            raise RuntimeError('One request exceeds the reserved token-rate allowance.')
        path = self.root/'rate_reservations.jsonl'
        while True:
            guard()
            with (self.root/'rate_gate.lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                data = path.read_bytes() if path.exists() else b''
                if data and not data.endswith(b'\n'):
                    raise ValueError('Partial rate reservation history; preserve evidence.')
                rows, previous = [], None
                for line in data.splitlines():
                    row = verified(json.loads(line))
                    if (row['binding'] != self.binding or row['previous'] != previous or
                            type(row['tokens']) is not int or row['tokens'] < 1 or
                            type(row['time']) not in (int, float) or not math.isfinite(row['time']) or
                            rows and row['time'] < rows[-1]['time']):
                        raise ValueError('Rate reservation identity/history changed.')
                    rows.append(row)
                    previous = identity(row)
                now = self.clock()
                if rows and now < rows[-1]['time']:
                    raise RuntimeError('Clock moved behind a durable rate reservation.')
                recent = [r for r in rows if r['time'] > now-60]
                delay = max(0., rows[-1]['time']+self.config.minimum_interval_seconds-now) if rows else 0.
                if len(recent) >= self.config.requests_per_minute:
                    delay = max(delay, recent[-self.config.requests_per_minute]['time']+60-now)
                used = sum(r['tokens'] for r in recent)
                if used+tokens > self.config.reserved_tokens_per_minute:
                    for row in recent:
                        used -= row['tokens']
                        if used+tokens <= self.config.reserved_tokens_per_minute:
                            delay = max(delay, row['time']+60-now)
                            break
                if delay <= 0:
                    guard()
                    row = dict(binding=self.binding, previous=previous, time=now, tokens=tokens)
                    with path.open('a') as stream:
                        stream.write(json.dumps(seal(row), allow_nan=False)+'\n')
                        stream.flush()
                        os.fsync(stream.fileno())
                    return
            self.sleep(min(delay+1e-6, 60.))
