"""Opt-in, public-only AST self-consistency. No provider during offline operations."""
import ast
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone, timedelta
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import time

import yaml

from .arithmetic_data import ROOT, digest, object_hash
from .code_support import parse_continuation
from .method_execution import Ledger, writer
from .method_protocol import MethodRequest
from .reasoning_modes import render_prompt

LOCK = 'configs/baselines/self_consistency_humaneval_v1.yaml'
CONTRACT = 'self_consistency_humaneval_ast_v1'


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    data = Path(path).read_bytes()
    if data and not data.endswith(b'\n'):
        raise ValueError('Truncated records.')
    return [json.loads(line) for line in data.splitlines()]


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    with temp.open('w') as stream:
        stream.write(json.dumps(value, sort_keys=True, allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def sealed(value):
    return dict(value, sha256=object_hash(value))


def verify(value):
    body = {k: v for k, v in value.items() if k != 'sha256'}
    if object_hash(body) != value.get('sha256'):
        raise ValueError('Artifact hash mismatch.')
    return body


def _parse_sample(prompt, completion):
    if completion.refusal:
        return dict(status='refusal', code=None, ast_key=None)
    if completion.finish_reason in {'length', 'content_filter'}:
        return dict(status=completion.finish_reason, code=None, ast_key=None)
    if completion.finish_reason != 'stop':
        raise RuntimeError('Unknown terminal metadata; explicit review required.')
    match = re.fullmatch(r'.*?```python[ \t]*\r?\n(.*?)\r?\n```[ \t\r\n]*', completion.text, re.S)
    if completion.text.count('```') != 2 or match is None:
        return dict(status='invalid_envelope', code=None, ast_key=None)
    code = match.group(1)
    parsed = parse_continuation(prompt, code)
    if parsed.syntax_status != 'valid' or parsed.extraction_status != 'extracted':
        return dict(status='invalid_syntax', code=None, ast_key=None)
    if parsed.continuation != code:
        return dict(status='would_rewrite_body', code=None, ast_key=None)
    original, assembled = ast.parse(prompt), ast.parse(prompt + code)
    # Only the final scaffold function may gain body statements.
    if not original.body or not isinstance(original.body[-1], (ast.FunctionDef, ast.AsyncFunctionDef)):
        raise ValueError('Unsupported scaffold shape.')
    expected = original.body[-1]
    if len(original.body) != len(assembled.body):
        return dict(status='body_scope_invalid', code=None, ast_key=None)
    actual = assembled.body[-1]
    suffix = actual.body[len(expected.body):]
    actual.body = actual.body[:len(expected.body)]
    if ast.dump(original) != ast.dump(assembled) or not suffix:
        return dict(status='body_scope_invalid', code=None, ast_key=None)
    again = parse_continuation(prompt, code)
    if again != parsed:
        raise ValueError('Unstable parser.')
    return dict(status='valid', code=code, ast_key=parsed.structural_key)


def parse_sample(prompt, completion):
    result = _parse_sample(prompt, completion)
    match = re.fullmatch(r'.*?```python[ \t]*\r?\n(.*?)\r?\n```[ \t\r\n]*', completion.text, re.S)
    extracted = match.group(1) if match and completion.text.count('```') == 2 else None
    result.update(raw_sha256=hashlib.sha256(completion.text.encode()).hexdigest(),
                  extracted=extracted,
                  extracted_sha256=hashlib.sha256(extracted.encode()).hexdigest() if extracted is not None else None,
                  code_sha256=hashlib.sha256(result['code'].encode()).hexdigest() if result['code'] is not None else None)
    return result


def select(samples):
    valid = [(i, s) for i, s in enumerate(samples) if s['status'] == 'valid']
    groups = {}
    for i, sample in valid:
        groups.setdefault(sample['ast_key'], []).append(i)
    ordered = sorted(groups.values(), key=lambda indices: (-len(indices), indices[0]))
    v, d = len(valid), len(groups)
    c1 = len(ordered[0]) if ordered else 0
    c2 = len(ordered[1]) if len(ordered) > 1 else 0
    tie = len(ordered) > 1 and c1 == c2
    reason = ('no_valid' if v == 0 else 'single_valid' if v == 1 else
              'all_distinct' if d == v else 'tied_plurality' if tie else 'unique_plurality')
    index = ordered[0][0] if ordered else None
    return dict(groups=groups, valid=v, distinct=d, top_count=c1, margin=c1-c2,
                tie=tie, reason=reason, support_all=c1/len(samples) if v else None,
                support_valid=c1/v if v else None, selected=index,
                code=samples[index]['code'] if index is not None else None,
                changed_from_first_valid=bool(v and index != valid[0][0]))


def prompt(item):
    return render_prompt(dict(question=item['question'], answer_format='code'), 'cot')


def request(item):
    return MethodRequest((dict(role='user', content=prompt(item)),), top_logprobs=5)


def slots(plan):
    return {f"{item['key']}/sample/{i}": item for item in plan['items'] for i in range(plan['samples'])}


def environment():
    return dict(python=platform.python_version(), implementation=platform.python_implementation(),
                packages={p: importlib.metadata.version(p) for p in ('numpy', 'PyYAML', 'openai')})


def prepare(output, scope='humaneval_test_80', samples=5, budget_nano_usd=None,
            checked_at=None, prepared=None):
    from .humaneval_data import check_preparation, read_lock
    if type(samples) is not int or samples < 1 or type(budget_nano_usd) is not int or budget_nano_usd <= 0:
        raise ValueError('Positive integer samples and explicit budget required.')
    stamp = datetime.fromisoformat(checked_at or '')
    if stamp.tzinfo is None or abs((datetime.now(timezone.utc)-stamp).total_seconds()) > 7*86400:
        raise ValueError('Provide a recent timezone-aware pricing verification timestamp.')
    config = yaml.safe_load((ROOT/LOCK).read_text())
    if scope not in config['scopes']:
        raise ValueError('Unsupported scope. Full-580 execution is outside this HumanEval-only adapter.')
    prepared = Path(prepared or ROOT/'data/prepared/humaneval_v2').resolve()
    check_preparation(prepared)  # Offline preparation only; private records never enter generation.
    lock = read_lock()
    split = 'test' if scope == 'humaneval_test_80' else 'validation'
    ids = lock['split_membership'][split][:2] if scope == 'validation_smoke' else lock['split_membership'][split]
    if split == 'test':
        from .final_test_sample import _load
        if list(_load()[0]['keys']['humaneval']) != ['humaneval/'+i for i in ids]:
            raise ValueError('Test projection mismatch.')
    public = {r['item_id']: r for r in rows(prepared/f'humaneval_{split}_questions.jsonl')}
    items = [dict(key='humaneval/'+i, task_id=i, question=public[i]['question']) for i in ids]
    evaluator = yaml.safe_load((ROOT/'configs/humaneval.yaml').read_text())['evaluator']
    evaluator_file = prepared/f'humaneval_{split}_evaluator.jsonl'
    sources = sorted(set([str(p.relative_to(ROOT)) for p in (ROOT/'src').rglob('*.py')] +
                         [LOCK, 'experiments/self_consistency_humaneval.py',
                          'configs/humaneval_sources_v2.yaml', 'configs/final_test_sample_580.yaml',
                          'configs/final_test_cohort.yaml', 'configs/openai_rate_limits.json',
                          'configs/humaneval.yaml', 'configs/humaneval_image.yaml',
                          'containers/humaneval/worker.py', 'containers/humaneval/Dockerfile', '.dockerignore']))
    plan = dict(contract=CONTRACT, scope=scope, split=split, samples=samples, config=config,
                items=items, environment=environment(), evaluator=evaluator,
                evaluator_file=str(evaluator_file), evaluator_file_hash=digest(evaluator_file),
                public_file=str(prepared/f'humaneval_{split}_questions.jsonl'),
                public_file_hash=digest(prepared/f'humaneval_{split}_questions.jsonl'),
                evaluator_task_hashes={r['task_id']: object_hash(r) for r in rows(evaluator_file)},
                source_hashes={s: digest(ROOT/s) for s in sources},
                prompts=[prompt(i) for i in items], requests=[object_hash(asdict(request(i))) for i in items],
                budget_nano_usd=budget_nano_usd, call_cap=len(items)*samples,
                pricing_checked_at=stamp.isoformat())
    rate = config['pricing']
    for item in items:
        bound = sum(len(m['content'].encode())+len(m['role'].encode()) for m in request(item).messages)+1024
        if bound+config['max_output_tokens'] > min(config['context_token_limit'], config['reserved_tokens_per_minute']):
            raise ValueError('Request exceeds context/rate bound; no plan published.')
    plan['maximum_cost_nano_usd'] = samples*sum(
        (sum(len(m['content'].encode())+len(m['role'].encode()) for m in request(i).messages)+1024)*rate['input_nano_usd_per_token']+
        config['max_output_tokens']*rate['output_nano_usd_per_token'] for i in items)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    for source in sources:
        target = output/'source'/source
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT/source).read_bytes())
    save(output/'plan.json', sealed(plan))
    return check(output)


def check(folder):
    folder = Path(folder)
    plan = verify(read(folder/'plan.json'))
    if plan['contract'] != CONTRACT or plan['environment'] != environment():
        raise ValueError('Contract or dependency environment changed.')
    for source, sha in plan['source_hashes'].items():
        if digest(ROOT/source) != sha or digest(folder/'source'/source) != sha:
            raise ValueError('Source changed; prepare a fresh plan.')
    if plan['config'] != yaml.safe_load((ROOT/LOCK).read_text()):
        raise ValueError('Lock changed.')
    if plan['prompts'] != [prompt(i) for i in plan['items']] or plan['requests'] != [object_hash(asdict(request(i))) for i in plan['items']]:
        raise ValueError('Prompt/request changed.')
    public_rows = {r['item_id']: r['question'] for r in rows(plan['public_file'])}
    if digest(Path(plan['public_file'])) != plan['public_file_hash'] or any(public_rows.get(i['task_id']) != i['question'] for i in plan['items']):
        raise ValueError('Public scaffold source changed.')
    members = yaml.safe_load((ROOT/'configs/humaneval_sources_v2.yaml').read_text())['split_membership']
    split = 'test' if plan['scope'] == 'humaneval_test_80' else 'validation'
    expected = members[split][:2] if plan['scope'] == 'validation_smoke' else members[split]
    if (plan['scope'] not in plan['config']['scopes'] or plan['split'] != split or
            [i['task_id'] for i in plan['items']] != expected or
            any(i['key'] != 'humaneval/'+i['task_id'] for i in plan['items']) or
            type(plan['samples']) is not int or plan['samples'] < 1 or
            plan['call_cap'] != len(expected)*plan['samples']):
        raise ValueError('Membership or sample contract changed.')
    return plan


class AnchoredLedger(Ledger):
    def append(self, kind, **data):
        event = super().append(kind, **data)
        save(self.root/'journal_head.json', sealed(dict(count=len(self.events), head=event['sha256'])))
        return event


def ledger_config(plan):
    return {**plan['config'], 'budget_nano_usd': plan['budget_nano_usd']}


class Pacer:
    def __init__(self, plan, guard, clock=time.time, sleep=time.sleep):
        self.identity, self.config, self.guard = object_hash(plan), plan['config'], guard
        self.clock, self.sleep = clock, sleep

    def wait(self, events, tokens):
        c = self.config
        if tokens > c['reserved_tokens_per_minute']:
            raise RuntimeError('Request exceeds token rate allocation.')
        while True:
            self.guard()
            now = self.clock()
            dispatches = [e for e in events if e['event'] == 'dispatched']
            if dispatches and now < dispatches[-1]['time']:
                raise RuntimeError('Clock moved backwards.')
            recent = [e for e in dispatches if e['time'] > now-60]
            delay = max(0, dispatches[-1]['time']+c['minimum_request_interval_seconds']-now) if dispatches else 0
            if len(recent) >= c['requests_per_minute'] or sum(e['reserved_rate_tokens'] for e in recent)+tokens > c['reserved_tokens_per_minute']:
                delay = max(delay, recent[0]['time']+60-now)
            if delay <= 0:
                return
            self.sleep(min(delay+0.001, 60))


def authorize(folder, root, receipt, *, funding_confirmed=False, allocation_confirmed=False):
    plan = check(folder)
    if not funding_confirmed or not allocation_confirmed:
        raise ValueError('Explicit funding and available rate allocation confirmation required.')
    if Path(receipt).exists():
        raise ValueError('Receipt exists.')
    now = datetime.now(timezone.utc)
    body = dict(plan_id=object_hash(plan), root=str(Path(root).resolve()), phase='final_test' if plan['split']=='test' else 'development',
                call_cap=plan['call_cap'], budget=plan['budget_nano_usd'], model=plan['config']['model'],
                expires=(now+timedelta(hours=6)).isoformat(), issued=now.isoformat())
    save(receipt, sealed(body))
    Path(receipt).chmod(0o600)
    return body


def receipt_guard(receipt, plan, root):
    r = verify(read(receipt))
    if (r['plan_id'] != object_hash(plan) or r['root'] != str(Path(root).resolve()) or
            r['call_cap'] != plan['call_cap'] or r['budget'] != plan['budget_nano_usd'] or
            r['model'] != plan['config']['model'] or r['phase'] != ('final_test' if plan['split']=='test' else 'development') or
            not datetime.fromisoformat(r['issued']) <= datetime.now(timezone.utc) < datetime.fromisoformat(r['expires'])):
        raise ValueError('Receipt mismatch/expired.')


def load_run(folder, root):
    plan = check(folder)
    root = Path(root)
    binding = verify(read(root/'execution.json'))
    if binding != dict(plan_id=object_hash(plan), root=str(root.resolve())):
        raise ValueError('Run binding changed.')
    if not (root/'calls.jsonl').is_file():
        raise ValueError('Missing call journal.')
    ledger = AnchoredLedger(root, object_hash(plan), ledger_config(plan))
    anchor = verify(read(root/'journal_head.json'))
    count = anchor['count']
    if (type(count) is not int or count < 0 or len(ledger.events) < count or
            (ledger.events[count-1]['sha256'] if count else None) != anchor['head']):
        raise ValueError('Journal lost committed history.')
    state = ledger.inspect()
    expected = slots(plan)
    if state['physical_calls'] > plan['call_cap']:
        raise ValueError('Call ceiling exceeded.')
    for a in state['attempts'].values():
        slot = a['start']['slot']
        if slot not in expected or a['start']['request_sha256'] != object_hash(asdict(request(expected[slot]))):
            raise ValueError('Unexpected request/slot.')
    from .method_protocol import MethodCompletion
    for slot, response in state['responses'].items():
        parse_sample(expected[slot]['question'], MethodCompletion(**response['completion']))
    return plan, ledger


def aggregates(plan, ledger):
    from .method_protocol import MethodCompletion
    state = ledger.inspect()
    if state['bound_violations'] or state['model_errors'] or state['blocking_unknown_usage_attempts']:
        raise RuntimeError('Unsafe journal evidence.')
    result = {}
    for item in plan['items']:
        names = [f"{item['key']}/sample/{i}" for i in range(plan['samples'])]
        if not all(n in state['responses'] for n in names):
            continue
        responses = [state['responses'][n] for n in names]
        samples = [parse_sample(item['question'], MethodCompletion(**r['completion'])) for r in responses]
        body = dict(plan_id=object_hash(plan), task=item, responses=[r['sha256'] for r in responses],
                    samples=samples, selection=select(samples))
        body['program_hash'] = hashlib.sha256((item['question']+(body['selection']['code'] or '')).encode()).hexdigest()
        result[item['task_id']] = sealed(body)
    return result


def sync_aggregates(root, derived, create=False):
    directory = Path(root)/'aggregates'
    if directory.exists() and {p.stem for p in directory.iterdir()} - {k.replace('/', '_') for k in derived}:
        raise ValueError('Unexpected aggregate files.')
    for key, value in derived.items():
        path = directory/(key.replace('/', '_')+'.json')
        if path.exists():
            if read(path) != value:
                raise ValueError('Aggregate differs from responses.')
        elif create:
            save(path, value)
        else:
            raise ValueError('Missing aggregate; invoke aggregate recovery.')


def generate(folder, root, receipt, live_factory=None):
    plan = check(folder)
    root = Path(root).resolve()
    if root == Path(folder).resolve() or root in Path(folder).resolve().parents or Path(folder).resolve() in root.parents:
        raise ValueError('Plan/run must be separate.')
    receipt_guard(receipt, plan, root)
    with writer(root):
        if not (root/'execution.json').exists():
            if any(p.name != 'writer.lock' for p in root.iterdir()):
                raise ValueError('Run root is not empty.')
            save(root/'execution.json', sealed(dict(plan_id=object_hash(plan), root=str(root))))
            (root/'calls.jsonl').touch(exist_ok=False)
            save(root/'journal_head.json', sealed(dict(count=0, head=None)))
        plan, ledger = load_run(folder, root)
        state = ledger.inspect()
        if any(a['status'] != 'response' for a in state['attempts'].values()):
            raise RuntimeError('Incomplete/failed dispatch requires review; no retries.')
        derived = aggregates(plan, ledger)
        sync_aggregates(root, derived, create=True)
        guard = lambda: receipt_guard(receipt, plan, root)
        pacer = Pacer(plan, guard)
        live = None
        try:
            for name, item in slots(plan).items():
                if name in state['responses']:
                    continue
                guard()
                if datetime.now(timezone.utc).date() >= datetime(2027, 1, 14).date():
                    raise RuntimeError('Generation lifecycle gate reached.')
                if live is None:
                    if live_factory:
                        live = live_factory()
                    else:
                        from dotenv import load_dotenv
                        from .method_backend import OpenAIMethodLLM
                        load_dotenv(ROOT/'.env')
                        c = plan['config']
                        live = OpenAIMethodLLM(api_key=os.environ.get('OPENAI_API_KEY', ''), model=c['model'],
                            max_output_tokens=c['max_output_tokens'], temperature=c['temperature'], timeout=c['timeout'])
                response = ledger.call(name, request(item), live, pacing=pacer)
                parse_sample(item['question'], response)  # Unknown metadata stops immediately.
                sync_aggregates(root, aggregates(plan, ledger), create=True)
        finally:
            if live is not None and hasattr(live, 'close'):
                live.close()
    return report(folder, root)


def score(folder, root, evaluator=None):
    with writer(root):
        plan, ledger = load_run(folder, root)
        derived = aggregates(plan, ledger)
        sync_aggregates(root, derived)
        if digest(Path(plan['evaluator_file'])) != plan['evaluator_file_hash']:
            raise ValueError('Evaluator partition changed.')
        tasks = {r['task_id']: r for r in rows(plan['evaluator_file'])}
        for key, a in derived.items():
            path = Path(root)/'scores'/(key.replace('/', '_')+'.json')
            if path.exists():
                verify_score(plan, a, read(path))
                continue
            task = tasks[key]
            if task['prompt'] != a['task']['question']:
                raise ValueError('Scaffold mismatch.')
            selection = a['selection']
            if selection['code'] is None:
                result = dict(passed=False, status='no_valid')
            else:
                if evaluator is None:
                    from .code_evaluator import ContainerEvaluator
                    evaluator = ContainerEvaluator(plan['evaluator'])
                result = evaluator.evaluate({k: task[k] for k in ('task_id', 'prompt', 'test', 'entry_point')}, selection['code'])
                if result.get('program_sha256') != a['program_hash']:
                    raise ValueError('Evaluator program hash mismatch.')
            attempt = sealed(dict(aggregate=a['sha256'], evaluator=object_hash(plan['evaluator']),
                                  task_hash=object_hash(task), result=result))
            attempts = Path(root)/'scoring_attempts'/key.replace('/', '_')
            save(attempts/(str(len(list(attempts.glob('*.json'))))+'.json'), attempt)
            if type(result.get('passed')) is not bool:
                raise RuntimeError('Evaluator infrastructure failed; evidence retained.')
            save(path, attempt)
    return report(folder, root)


def verify_score(plan, aggregate, score):
    body = verify(score)
    if body['aggregate'] != aggregate['sha256'] or body['evaluator'] != object_hash(plan['evaluator']) or body['task_hash'] != plan['evaluator_task_hashes'][aggregate['task']['task_id']] or type(body['result'].get('passed')) is not bool:
        raise ValueError('Stale score.')


def report(folder, root, recover=False):
    plan, ledger = load_run(folder, root)
    derived = aggregates(plan, ledger)
    sync_aggregates(root, derived, create=recover)
    scored, correct = 0, 0
    expected = {k.replace('/', '_')+'.json': a for k, a in derived.items()}
    for path in (Path(root)/'scores').glob('*'):
        if path.name not in expected:
            raise ValueError('Unexpected score.')
        value = read(path)
        verify_score(plan, expected[path.name], value)
        scored += 1
        correct += value['result']['passed']
    state = ledger.inspect()
    reasons = Counter(a['selection']['reason'] for a in derived.values())
    count = len(plan['items'])
    from .method_protocol import MethodCompletion
    committed = [parse_sample(slots(plan)[key]['question'], MethodCompletion(**r['completion'])) for key, r in state['responses'].items()]
    dispatches = [e for e in ledger.events if e['event'] == 'dispatched']
    span = None
    if dispatches:
        latencies = [r['completion']['latency'] for r in state['responses'].values()]
        span = dispatches[-1]['time']-dispatches[0]['time']+(latencies[-1] if latencies else 0)
    return dict(scope=plan['scope'], samples=plan['samples'], planned=count,
                committed_slots=len(state['responses']), selected=len(derived), scored=scored,
                pending=count-scored, responses_complete=len(derived), generation_span_seconds=span,
                correct=correct, accuracy=correct/count if scored == count else None,
                reasons=dict(reasons), agreement_denominator=len(derived),
                repeated_agreement=sum(a['selection']['top_count'] >= 2 for a in derived.values()),
                changed_selection=sum(a['selection']['changed_from_first_valid'] for a in derived.values()),
                invalid_reasons=dict(Counter(s['status'] for s in committed if s['status']!='valid')),
                physical_calls=state['physical_calls'], known_tokens=state['known_tokens'],
                known_cost_nano_usd=state['known_cost_nano_usd'], held_nano_usd=state['reserved_exposure_nano_usd'])
