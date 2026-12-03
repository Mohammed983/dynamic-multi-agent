"""Lazy provider creation: offline commands and complete replay need no credentials."""
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from pathlib import Path
import os
import time
from .artifacts import identity, read, seal, verified, write
from .study import load
from ...llm_client import Completion


class FixtureBackend:
    simulated = True
    model = 'agentprune-offline-fixture-v1'

    def generate(self, prompt):
        text = '    return None\n' if 'function-body continuation' in prompt else 'ANSWER: A' if 'ANSWER: X' in prompt else '#### 0'
        return Completion(text, len(prompt.encode()), len(text.encode()), 0.)


def authorize(root, output, *, stage, arm, funding_confirmed=False, rates_confirmed=False, smoke_reviewed=False):
    study, config, _, _ = load(root)
    if arm not in config.evaluation_arms:
        raise ValueError('Authorization arm is outside the frozen study scope.')
    if study['fixture']:
        raise ValueError('Fixture studies cannot authorize live inference.')
    if not funding_confirmed or not rates_confirmed or stage not in ('setup', 'smoke', 'remaining') or arm not in ('pruned', 'dense'):
        raise ValueError('Explicit funding/access and current rate confirmation, stage and arm are required.')
    if stage == 'remaining' and not smoke_reviewed:
        raise ValueError('Remaining authorization requires explicit smoke review.')
    now = datetime.now(timezone.utc).timestamp()
    receipt = seal(dict(study_id=identity(study), stage=stage, arm=arm, limits=study['limits'],
                        pricing=study['pricing'], issued=now, expires=now+3600, smoke_reviewed=smoke_reviewed))
    write(output, receipt)
    return receipt


class LiveBackend:
    simulated = False

    def __init__(self, root, receipt_path, stage, arm):
        self.study, self.config, _, _ = load(root)
        self.root, self.receipt_path, self.stage, self.arm = root, receipt_path, stage, arm
        self.model = self.config.model
        self.client = None
        self.last_response = None
        self.last_dispatch = None
        self.rate_gate = None
        if self.config.scheduling_profile == 'seven_instance_reserved_v1':
            from .pacing import RateGate
            self.rate_gate = RateGate(root, identity(self.study), self.config)
        self._check()

    def _check(self):
        if self.arm not in self.config.evaluation_arms:
            raise ValueError('Live arm is outside the frozen study scope.')
        if self.study['fixture']:
            raise ValueError('Fixture studies cannot send live requests.')
        receipt = verified(read(self.receipt_path))
        now = datetime.now(timezone.utc).timestamp()
        if (receipt['study_id'] != identity(self.study) or receipt['stage'] != self.stage or receipt['arm'] != self.arm or
                receipt['limits'] != self.study['limits'] or receipt['pricing'] != self.study['pricing'] or
                not receipt['issued'] <= now < receipt['expires'] or
                self.stage == 'remaining' and not receipt['smoke_reviewed']):
            raise ValueError('Authorization expired or does not match study/stage/arm.')
        if datetime.now(ZoneInfo('America/Detroit')).date().isoformat() >= '2027-01-14':
            raise ValueError('Frozen model retirement guard: no fallback; replan explicitly.')

    def generate(self, prompt):
        self._check()
        if self.client is None:
            from ...openai_client import OpenAILLM
            self.client = OpenAILLM(api_key=os.environ.get('OPENAI_API_KEY'), model=self.model,
                                    max_output_tokens=self.config.max_output_tokens,
                                    temperature=self.config.temperature, timeout=self.config.timeout)
        if self.rate_gate is not None:
            self.rate_gate.admit(prompt, self._check)
        elif self.last_dispatch is not None:
            remaining = self.config.minimum_interval_seconds - (time.monotonic()-self.last_dispatch)
            if remaining > 0:
                time.sleep(remaining)
        self._check()
        self.last_dispatch = time.monotonic()
        try:
            result = self.client.generate(prompt)
        finally:
            self.last_response = self.client.last_response
        return result

    def close(self):
        if self.client is not None:
            self.client.close()
