"""Rolling request/token reservations for a single shared-budget instance."""
import hashlib
import json
from pathlib import Path
import time

from .schemas import fingerprint, integer

POLICY_PATH = Path(__file__).resolve().parents[3] / 'configs/openai_rate_limits.json'


def load_policy(path=POLICY_PATH):
    value = json.loads(Path(path).read_text())
    evidence = value['evidence']
    relative = Path(evidence['path'])
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('Rate-limit evidence must be inside the source capsule.')
    artifact = Path(path).resolve().parent.parent/relative
    if artifact.is_symlink() or hashlib.sha256(artifact.read_bytes()).hexdigest()!=evidence['sha256']:
        raise ValueError('User-supplied rate-limit screenshot hash changed.')
    p = value['per_instance_planning_budget']
    if (value.get('schema_version') != 1 or value.get('model') != 'gpt-4o-mini-2024-07-18'
            or value.get('concurrent_instances') != 7):
        raise ValueError('Expected the reviewed seven-instance account rate policy.')
    for key in ('requests_per_minute', 'reserved_tokens_per_minute'):
        integer(p[key], key, 1)
    gap = p['request_only_minimum_start_gap_seconds']
    if type(gap) not in (int, float) or gap < 60/p['requests_per_minute']:
        raise ValueError('Request start gap is below the reviewed RPM allowance.')
    if (7*p['requests_per_minute'] > value['account_limits']['requests_per_minute']
            or 7*p['reserved_tokens_per_minute'] > value['account_limits']['tokens_per_minute']):
        raise ValueError('Seven instances would exceed the supplied account limits.')
    return dict(schema_version=1, kind='rolling_reserved_request_and_token_budget_v1',
                policy_sha256=fingerprint(value), concurrent_instances=7,
                requests_per_minute=p['requests_per_minute'],
                reserved_tokens_per_minute=p['reserved_tokens_per_minute'],
                minimum_start_gap_seconds=float(gap))


class RollingBudget:
    """All requests in this instance share one durable rolling 60-second window.

    Uses conservative prompt bound + maximum output, including failures and active
    calls. Earlier legacy dispatches also count when continuing an old ledger.
    The exclusive ledger writer serializes reservation/start decisions.
    """
    def __init__(self, config, identity, *, clock=None, sleep=None, guard=None):
        if (config.get('kind') != 'rolling_reserved_request_and_token_budget_v1'
                or config.get('schema_version') != 1 or not isinstance(identity, str) or not identity):
            raise ValueError('Invalid versioned rate-budget binding.')
        for key in ('requests_per_minute', 'reserved_tokens_per_minute'):
            integer(config[key], key, 1)
        gap = config['minimum_start_gap_seconds']
        if type(gap) not in (int, float) or not 0 <= gap <= 60:
            raise ValueError('Invalid dispatch-start gap.')
        self.config, self.identity = dict(config), identity
        self.clock, self.sleep = clock or time.time, sleep or time.sleep
        self.guard = guard

    def wait(self, events, tokens):
        if self.guard is not None: self.guard()
        integer(tokens, 'reserved rate tokens', 1)
        limit = self.config['reserved_tokens_per_minute']
        if tokens > limit:
            raise RuntimeError('One request exceeds the instance token allowance; no dispatch.')
        reservations = {e['attempt']: e for e in events if e['event'] == 'reserved'}
        starts = []
        for event in events:
            if event['event'] != 'dispatched':
                continue
            reservation = reservations[event['attempt']]
            # Legacy start records have no token field. Their original reservation
            # remains a conservative bound, recovered from the immutable event.
            bound = event.get('reserved_rate_tokens')
            if bound is None:
                # These exact-model historical profiles fix a 2,048-token cap.
                bound = reservation['input_bound'] + 2048
            integer(bound, 'historical reserved rate tokens', 1)
            starts.append((event['time'], bound))
        while True:
            now = self.clock()
            if any(at > now+1e-6 for at, _ in starts):
                raise RuntimeError('Clock moved behind a durable dispatch; preserve rate history.')
            recent = [(at, size) for at, size in starts if at > now-60]
            wait = max(0., (starts[-1][0]+self.config['minimum_start_gap_seconds']-now) if starts else 0.)
            if len(recent) >= self.config['requests_per_minute']:
                wait = max(wait, recent[-self.config['requests_per_minute']][0]+60-now)
            used = sum(size for _, size in recent)
            if used+tokens > limit:
                for at, size in recent:
                    used -= size
                    if used+tokens <= limit:
                        wait = max(wait, at+60-now)
                        break
            if wait <= 0:
                if self.guard is not None: self.guard()
                return
            self.sleep(min(wait+1e-6, 60.))
