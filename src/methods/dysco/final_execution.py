"""Single-writer concurrent final-test accounting with incremental verified state.

The durable journal uses the existing Ledger schema. Load/resume verifies the
entire hash chain and state machine. In-process updates avoid rescanning a long
journal for each of the up to 172,068 requests. Network I/O releases the lock.
"""
from collections import defaultdict, deque
from dataclasses import asdict
from pathlib import Path
import threading
import time
import uuid
import re

from ...arithmetic_data import object_hash
from ...method_execution import Ledger
from ...method_protocol import MethodCompletion, validate_completion, validate_usage


class CachedLedger(Ledger):
    def __init__(self, *args, **kwargs):
        self.state = None
        super().__init__(*args, **kwargs)
        self.state = super().inspect()

    def inspect(self):
        return self.state if self.state is not None else super().inspect()

    def append(self, kind, **data):
        s, slot, attempt = self.state, data['slot'], data['attempt']
        if kind == 'reserved':
            if (slot in s['latest'] or attempt in s['attempts'] or data.get('parent') is not None or
                    any(type(data.get(k)) is not int or data[k] < 0 for k in ('reservation','input_bound'))):
                raise ValueError('Duplicate/invalid final reservation; no retry supported.')
        elif kind in {'dispatched','response','failed'}:
            old = s['attempts'].get(attempt)
            expected = 'reserved' if kind == 'dispatched' else 'dispatched'
            if old is None or old['start']['slot'] != slot or old['status'] != expected:
                raise ValueError('Invalid final call transition.')
            if kind == 'response':
                validate_completion(MethodCompletion(**data['completion']))
            elif kind == 'failed' and data.get('usage') is not None and not validate_usage(data['usage']):
                raise ValueError('Malformed failure usage.')
        else:
            raise ValueError('Unsupported final ledger event.')
        event = super().append(kind, **data)
        if kind == 'reserved':
            s['attempts'][attempt] = dict(start=event,status='reserved')
            s['latest'][slot] = attempt
            s['reserved_exposure_nano_usd'] += event['reservation']
        else:
            a = s['attempts'][attempt]
            a['status'] = kind
            if kind == 'dispatched':
                s['physical_calls'] += 1
                s['unknown_usage_attempts'] += 1
                s['blocking_unknown_usage_attempts'] += 1
            else:
                a['outcome'] = event
                usage = event['completion']['usage'] if kind == 'response' else event.get('usage')
                if usage is not None:
                    s['reserved_exposure_nano_usd'] -= a['start']['reservation']
                    s['unknown_usage_attempts'] -= 1
                    s['blocking_unknown_usage_attempts'] -= 1
                    s['known_cost_nano_usd'] += self.cost(usage)
                    for key,value in usage.items():
                        s['known_tokens'][key] += value
                    if usage['input_tokens'] > a['start']['input_bound'] or usage['output_tokens'] > self.config['max_output_tokens']:
                        s['bound_violations'].append(slot)
                if kind == 'response':
                    s['responses'][slot] = event
                    if event['completion']['model'] != self.config['model']:
                        s['model_errors'].append(slot)
        return event


def config(plan):
    return dict(plan['generation'],budget_nano_usd=plan['budget_nano_usd'],
                context_token_limit=plan['context_token_limit'])


class Coordinator:
    def __init__(self, root, plan, *, simulated=False):
        self.root, self.plan, self.simulated = Path(root),plan,simulated
        self.lock, self.halted = threading.RLock(),None
        self.ledger = CachedLedger(root,plan['plan_id'],config(plan))
        self.state = self.ledger.inspect()
        s = self.state
        if (s['model_errors'] or s['bound_violations'] or s['unknown_usage_attempts'] or
                any(a['status'] != 'response' for a in s['attempts'].values())):
            raise RuntimeError('Unresolved/failed/incompatible final-test evidence; no automatic recovery.')
        self.allowed = set(plan['supported_keys'])
        self.slots = defaultdict(set)
        self.recent, self.recent_tokens = deque(),0
        self.older_inflight = {}
        for attempt in s['attempts'].values():
            key = attempt['start']['slot'].split('/round/')[0]
            if key not in self.allowed:
                raise ValueError('Foreign or unsupported final-test call.')
            start = attempt['start']
            request = start.get('request',{})
            if (set(request) != {'messages','top_logprobs'} or request['top_logprobs'] != 0 or
                    len(request['messages']) != 1 or set(request['messages'][0]) != {'role','content'} or
                    request['messages'][0]['role'] != 'user' or not isinstance(request['messages'][0]['content'],str) or
                    object_hash(request) != start['request_sha256']):
                raise ValueError('Invalid committed final request identity/roles.')
            bound = sum(len(msg['content'].encode())+len(msg['role'].encode()) for msg in request['messages'])+1024
            price = plan['generation']['pricing']
            reservation = bound*price['input_nano_usd_per_token']+plan['generation']['max_output_tokens']*price['output_nano_usd_per_token']
            if bound != start['input_bound'] or reservation != start['reservation'] or bound+plan['generation']['max_output_tokens'] > plan['context_token_limit']:
                raise ValueError('Invalid committed final reservation/context bound.')
            self._slot(start['slot'])
            self.slots[key].add(attempt['start']['slot'])
        if (len(s['attempts']) > plan['maximum_calls'] or
                any(len(v) > plan['maximum_calls_per_question'] for v in self.slots.values()) or
                s['known_cost_nano_usd']+s['reserved_exposure_nano_usd'] > plan['budget_nano_usd']):
            raise RuntimeError('Final-test journal exceeds frozen call/budget bounds.')
        now = time.time()
        for event in self.ledger.events:
            if event['event'] == 'dispatched' and event['time'] > now-60:
                tokens = s['attempts'][event['attempt']]['start']['input_bound']+plan['generation']['max_output_tokens']
                self.recent.append((event['time'],tokens,event['attempt']))
                self.recent_tokens += tokens

    def _slot(self, slot):
        key,marker,suffix = slot.partition('/round/')
        if key not in self.allowed or marker != '/round/' or not re.fullmatch(
                r'(?:0/solve/[0-5]|[1-3]/(?:revise|verify)/[0-5]|[1-3]/critique/[0-5]/to/[0-5])',suffix):
            raise ValueError('Invalid/unselected final task slot.')
        if '/critique/' in suffix:
            _,_,sender,_,receiver = suffix.split('/')
            if sender == receiver:
                raise ValueError('Self-critique is outside the frozen method.')

    def stop(self, reason):
        with self.lock:
            self.halted = self.halted or reason

    def call(self, slot, request, backend_factory, holder):
        request_data = asdict(request)
        self._slot(slot)
        if request.top_logprobs != 0 or len(request.messages) != 1 or request.messages[0]['role'] != 'user':
            raise ValueError('Final method requires one user message and no logprobs.')
        request_hash = object_hash(request_data)
        key = slot.split('/round/')[0]
        bound = sum(len(m['content'].encode())+len(m['role'].encode()) for m in request.messages)+1024
        cfg, profile = self.ledger.config,self.plan['scheduling']
        tokens = bound+cfg['max_output_tokens']
        price = cfg['pricing']
        reservation = bound*price['input_nano_usd_per_token']+cfg['max_output_tokens']*price['output_nano_usd_per_token']
        while True:
            with self.lock:
                s = self.state
                if self.halted:
                    raise RuntimeError('Final-test dispatch halted; preserve evidence.')
                if key not in self.allowed or '/round/' not in slot:
                    raise ValueError('Unselected or unsupported final task slot.')
                if slot in s['responses']:
                    response = s['responses'][slot]
                    if s['attempts'][response['attempt']]['start']['request_sha256'] != request_hash:
                        raise ValueError('Final replay prompt differs from committed request.')
                    return MethodCompletion(**response['completion'])
                if slot in s['latest']:
                    raise RuntimeError('Uncommitted slot cannot be retried automatically.')
                if tokens > cfg['context_token_limit']:
                    self.stop('context_bound')
                    raise RuntimeError('Final context bound exceeded before dispatch.')
                if (len(s['attempts']) >= self.plan['maximum_calls'] or
                        len(self.slots[key]) >= self.plan['maximum_calls_per_question'] or
                        s['known_cost_nano_usd']+s['reserved_exposure_nano_usd']+reservation > cfg['budget_nano_usd']):
                    self.stop('budget_or_call_ceiling')
                    raise RuntimeError('Final budget/call ceiling reached before dispatch.')
                now = time.time()
                while self.recent and self.recent[0][0] <= now-60:
                    _,expired_tokens,expired_attempt = self.recent.popleft()
                    self.recent_tokens -= expired_tokens
                    if s['attempts'][expired_attempt]['status'] == 'dispatched':
                        self.older_inflight[expired_attempt] = expired_tokens
                self.older_inflight = {a:n for a,n in self.older_inflight.items()
                                       if s['attempts'][a]['status'] == 'dispatched'}
                wait = 0 if self.simulated or not self.recent else max(0,profile['minimum_start_gap_seconds']-(now-self.recent[-1][0]))
                if not self.simulated and (len(self.recent) >= profile['requests_per_minute'] or
                        self.recent_tokens+sum(self.older_inflight.values())+tokens > profile['reserved_tokens_per_minute']):
                    wait = max(wait,self.recent[0][0]+60-now if self.recent else 60)
                if wait <= 0:
                    if not holder:
                        holder.append(backend_factory())
                    attempt = uuid.uuid4().hex
                    self.ledger.append('reserved',slot=slot,attempt=attempt,parent=None,request_sha256=request_hash,
                                       input_bound=bound,reservation=reservation,request=request_data)
                    started = time.time()
                    self.ledger.append('dispatched',slot=slot,attempt=attempt,time=started)
                    self.slots[key].add(slot)
                    self.recent.append((started,tokens,attempt))
                    self.recent_tokens += tokens
                    break
            time.sleep(min(wait,.2))
        backend = holder[0]
        try:
            if hasattr(backend,'last_response'):
                backend.last_response = None
            result = validate_completion(backend.generate_request(request))
        except Exception as exc:
            with self.lock:
                last = getattr(backend,'last_response',None) or {}
                usage = last.get('usage') if validate_usage(last.get('usage')) else None
                # Store only the adapter's safe error category, never raw SDK text.
                from ...openai_client import OpenAIError
                category = exc.category if isinstance(exc,OpenAIError) else 'provider_or_completion_error'
                self.ledger.append('failed',slot=slot,attempt=attempt,usage=usage,category=category)
                self.stop('provider_error')
            raise RuntimeError('Final provider request failed; no automatic retry.') from None
        with self.lock:
            self.ledger.append('response',slot=slot,attempt=attempt,completion=asdict(result))
            if not validate_usage(result.usage) or result.model != cfg['model'] or self.state['bound_violations']:
                self.stop('usage_model_or_bound_violation')
                raise RuntimeError('Incompatible final response preserved; dispatch halted.')
        return result
