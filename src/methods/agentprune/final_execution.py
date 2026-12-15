"""Separate, receipt-bound final testing using immutable real setup artifacts.

Runtime generation receives only public tasks and learned graph state. Offline
scoring is the only path that loads final references or HumanEval hidden tests.
"""
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

from ... import final_cohort, humaneval_data
from ...paired_execution import read_rows
from ...code_evaluator import ContainerEvaluator, evaluator_source_hash
from ...llm_client import Completion
from . import final_plan, study
from .artifacts import identity, read, seal, verified, write, writer
from .config import Config, BENCHMARKS
from .executor import execute
from .final_ledger import FinalLedger
from .graph import Graph


def _plan(root):
    final_plan.check(root)
    plan = verified(read(Path(root)/'plan.json'))
    if plan['schema'] != 2 or plan['execution']['adapter'] != 'agentprune_final_v1':
        raise ValueError('Prepare a fresh schema-2 plan for final execution; old freezes stay historical.')
    if plan['versions'] != {n: importlib.metadata.version(n) for n in plan['versions']}:
        raise ValueError('Dependency versions changed; prepare a fresh plan.')
    return plan


def initialize(plan_root, run_root, *, simulated):
    plan_root, run_root = Path(plan_root).resolve(), Path(run_root)
    plan = _plan(plan_root)
    run_root.mkdir(parents=True, exist_ok=False)
    run = seal(dict(schema=1, method='agentprune', stage='final_test', arm='pruned',
                    plan_id=identity(plan), plan_root=str(plan_root), simulated=bool(simulated),
                    limits=plan['limits'], pricing=plan['pricing']))
    write(run_root/'run.json', run)
    (run_root/'calls.jsonl').touch(exist_ok=False)
    write(run_root/'journal_head.json', seal(dict(binding=identity(verified(run)),
          simulated=bool(simulated), event_count=0, previous=None)))
    from .final_pacing import initialize as initialize_pacing
    initialize_pacing(run_root, identity(verified(run)), Config.from_dict(plan['settings']))
    return run


def _load(root):
    root = Path(root)
    run = verified(read(root/'run.json'))
    plan_root = Path(run['plan_root'])
    plan = _plan(plan_root)
    if (run['schema'] != 1 or run['stage'] != 'final_test' or run['arm'] != 'pruned'
            or type(run['simulated']) is not bool or run['plan_id'] != identity(plan)
            or run['limits'] != plan['limits'] or run['pricing'] != plan['pricing']):
        raise ValueError('Final run/plan/limit identity mismatch.')
    config = Config.from_dict(plan['settings'])
    # No test references or evaluator tasks are passed to the runtime.
    public = read_rows(plan_root/'cohort/questions.jsonl')
    if plan.get('membership') == 'final_test_sample_580_v1':
        by_key = {item['key']: item for item in public}
        public = [by_key[key] for key in plan['selected_keys']]
    origin = verified(read(plan_root/'origin/study.json'))
    banks = {name: study.learned(plan_root/'origin', name, origin, False) for name in BENCHMARKS}
    book = FinalLedger(root, identity(run), run['limits'], run['pricing'],
                       config.max_output_tokens, simulated=run['simulated'])
    return run, plan, config, public, banks, book


def _probe(plan, *, evaluator=None):
    if plan['evaluator']['source_sha256'] != evaluator_source_hash():
        raise ValueError('Isolated evaluator source changed.')
    evaluator = evaluator or ContainerEvaluator(plan['evaluator']['settings'])
    task = dict(task_id='agentprune/final-preflight', prompt='def identity(value):\n    """Return value unchanged."""\n',
                entry_point='identity', test='def check(candidate):\n    assert candidate(7) == 7\n')
    good = evaluator.evaluate(task, '    return value\n')
    bad = evaluator.evaluate(task, '    return None\n')
    if good.get('passed') is not True or bad.get('passed') is not False or bad.get('status') != 'assertion_failure':
        raise RuntimeError('Isolated evaluator public synthetic probes failed; no dispatch.')
    return dict(status='passed', environment=evaluator.environment,
                probes=dict(correct=good['status'], incorrect=bad['status']))


def preflight(plan_root, *, check_evaluator=False):
    plan = _plan(plan_root)
    evaluator = dict(status='not_checked')
    if check_evaluator:
        try:
            evaluator = _probe(plan)
        except Exception as exc:
            evaluator = dict(status='blocked', category=type(exc).__name__,
                             reason='Verify the pinned local Docker runtime/image; no host fallback.')
    return dict(plan_id=identity(plan), stage='final_test', evaluation_items=plan['selected_count'],
                counts=plan['counts'], real_trained_banks=6, logical_calls=plan['logical_generation_calls'],
                limits=plan['limits'], evaluator=evaluator, provider_calls_made=0,
                model_access='requires_confirmation', rates_and_funds='requires_confirmation',
                offline_ready=evaluator['status']=='passed', funding_authorized=False,
                note='Only public synthetic programs are evaluated; no held-out hidden tests or model generation.')


def authorize(root, output, *, funding_confirmed=False, rates_confirmed=False):
    run, plan, _, _, _, book = _load(root)
    if run['simulated'] or not funding_confirmed or not rates_confirmed:
        raise ValueError('Real final run and explicit funding/model-access/current-rate confirmation required.')
    book._ensure_dispatch_safe()
    # Must succeed before a live receipt is written; no model requests here.
    _probe(plan)
    now = time.time()
    receipt = seal(dict(run_id=identity(run), plan_id=identity(plan), stage='final_test', arm='pruned',
                        limits=run['limits'], pricing=run['pricing'], issued=now,
                        expires=now+plan['execution']['receipt_lifetime_seconds']))
    output = Path(output)
    if output.exists():
        raise FileExistsError('Write a new authorization receipt; preserve historical receipts.')
    write(output, receipt)
    return receipt


class LiveBackend:
    simulated = False

    def __init__(self, root, receipt):
        self.root, self.receipt = Path(root), Path(receipt) if receipt else None
        self.run, self.plan, self.config, _, _, _ = _load(root)
        if self.run['simulated']:
            raise ValueError('Fixture runs cannot use a live provider.')
        self.model, self.client, self.rate_gate, self.last_response = self.config.model, None, None, None

    def _check(self):
        if self.receipt is None:
            raise ValueError('Final dispatch requires a separately funded final_test receipt.')
        value = verified(read(self.receipt))
        now = time.time()
        if (value.get('stage') != 'final_test' or value.get('arm') != 'pruned'
                or value.get('run_id') != identity(self.run) or value.get('plan_id') != identity(self.plan)
                or value.get('limits') != self.run['limits'] or value.get('pricing') != self.run['pricing']
                or not value['issued'] <= now < value['expires']
                or value['expires']-value['issued'] > self.plan['execution']['receipt_lifetime_seconds']):
            raise ValueError('Expired or mismatched final-test funding receipt; no dispatch.')
        if datetime.now(ZoneInfo('America/Detroit')).date().isoformat() >= '2027-01-14':
            raise ValueError('Frozen model retirement guard; no model fallback.')

    def _awake(self, *, wait=True):
        if sys.platform != 'darwin':
            return
        while True:
            self._check()
            response = subprocess.run(['ioreg','-r','-k','AppleClamshellState','-d','4'],
                                      capture_output=True, text=True, timeout=10, check=True)
            import re
            states = re.findall(r'"AppleClamshellState"\s*=\s*(Yes|No)', response.stdout)
            if len(states) != 1:
                raise RuntimeError('Unknown Mac lid state; no provider dispatch.')
            if states == ['No']:
                return
            if not wait:
                raise RuntimeError('Mac lid closed after admission; no provider dispatch.')
            time.sleep(1)

    def generate(self, prompt):
        self._check()
        self._awake()
        if self.client is None:
            from ...openai_client import OpenAILLM
            from .final_pacing import FinalRateGate
            self.rate_gate = FinalRateGate(self.root, identity(self.run), self.config)
            self.client = OpenAILLM(api_key=os.environ.get('OPENAI_API_KEY'), model=self.model,
                                    max_output_tokens=self.config.max_output_tokens,
                                    temperature=self.config.temperature, timeout=self.config.timeout)
        admitted = self.rate_gate.admit(prompt, self._check)
        self._awake(wait=False)
        self._check()
        if not 0 <= time.time()-admitted <= 1.:
            raise RuntimeError('Stale admission after pause; preserve reservation and inspect before recovery.')
        try:
            return self.client.generate(prompt)
        finally:
            self.last_response = self.client.last_response

    def close(self):
        if self.client:
            self.client.close()


class FixtureBackend:
    simulated = True
    model = 'agentprune-final-offline-fixture-v1'
    last_response = dict(finish_reason='stop', refusal=False)

    def generate(self, prompt):
        text = ('    return None\n' if 'function-body continuation' in prompt
                else 'ANSWER: A' if 'ANSWER: X' in prompt else '#### 0')
        return Completion(text, len(prompt.encode()), len(text.encode()), 0.)


def _result_path(root, key, prefix='result'):
    return Path(root)/f'{prefix}_{identity(["pruned",key])}.json'


def _compute(run, plan, config, item, bank, book, backend):
    call_prefix = f'evaluation/pruned/{item["key"]}'
    used = []
    def generate(key, prompt):
        if len(prompt.encode())+1024+config.max_output_tokens > plan['execution']['context_token_bound']:
            raise RuntimeError('Conservative context bound exceeded; no dispatch or fallback.')
        if isinstance(backend, NoCalls) and (key not in book.calls or not book.calls[key]['response']):
            raise ValueError('Committed result is missing journal responses; no regeneration.')
        text = book.generate(key, prompt, 'evaluation', backend)
        used.append(key)
        return text
    graph = Graph(config.for_benchmark(item['benchmark'])).load(bank['graph'])
    value, _ = execute(graph, item, generate, identity=call_prefix, dense=False)
    response = book.calls[call_prefix+'/aggregate']['response']
    return dict(run_id=identity(run), plan_id=identity(plan), key=item['key'], arm='pruned',
                simulated=run['simulated'], artifact_sha256=identity(bank), **value,
                invalid=study._invalid(book, call_prefix+'/aggregate'),
                final_finish_reason=response['finish_reason'], final_refusal=response['refusal'],
                generation_latency_seconds=sum(book.calls[k]['response']['latency'] for k in used),
                response_binding=identity({k:book.calls[k]['response'] for k in used}))


class NoCalls:
    def generate(self, prompt):
        raise RuntimeError('Committed result is missing its journal responses; never regenerate it.')


def _validate_results(root, run, plan, config, public, banks, book):
    keys = {item['key'] for item in public}
    paths = {_result_path(root,k) for k in keys}
    if any(p not in paths for p in Path(root).glob('result_*.json')):
        raise ValueError('Foreign result in final run.')
    for item in public:
        path = _result_path(root, item['key'])
        if path.exists():
            result = verified(read(path))
            expected = _compute(run, plan, config, item, banks[item['benchmark']], book, NoCalls())
            if identity(result) != identity(expected):
                raise ValueError('Final result/journal/bank replay mismatch.')


def evaluate(root, backend, *, evaluator=None, scope='full'):
    root = Path(root)
    with writer(root):
        run, plan, config, public, banks, book = _load(root)
        if plan.get('membership') == 'final_test_sample_580_v1' and scope != 'full':
            raise ValueError('The 580-question AgentPrune plan runs with scope full. Poster stays on the historical plan.')
        if not run['simulated'] and backend.model != config.model:
            raise ValueError('Final provider model differs from the frozen model.')
        if backend.simulated != run['simulated']:
            raise ValueError('Final run/provider simulation mismatch.')
        book._ensure_dispatch_safe()
        _validate_results(root, run, plan, config, public, banks, book)
        remaining = [item for item in public if not _result_path(root,item['key']).exists()]
        scope_path = root/'poster_scope.json'
        if scope == 'poster' and not scope_path.is_file():
            from ...poster_subset import membership
            scope_path.write_text(json.dumps({'keys': membership()}), encoding='utf-8')
        if scope_path.is_file():
            from ...poster_subset import membership
            allowed = set(json.loads(scope_path.read_text())['keys'])
            if allowed != set(membership()) or not allowed <= {item['key'] for item in public}:
                raise ValueError('AgentPrune poster scope escaped the locked 120 questions.')
            remaining = [item for item in remaining if item['key'] in allowed]
        # Full completed replay needs no provider, credentials or running container.
        if remaining and not run['simulated']:
            expected = [f'evaluation/pruned/{i["key"]}/round/{r}/agent/{a}'
                        for i in remaining for r in range(config.rounds(i['benchmark']))
                        for a in range(config.agents_for(i['benchmark']))]
            expected += [f'evaluation/pruned/{i["key"]}/aggregate' for i in remaining]
            if isinstance(backend, LiveBackend) and any(k not in book.calls for k in expected):
                backend._check()  # Reject an unfunded launch before journal admission.
            _probe(plan, evaluator=evaluator)
        for item in remaining:
            result = _compute(run, plan, config, item, banks[item['benchmark']], book, backend)
            write(_result_path(root,item['key']), seal(result))
        return dict(run_id=identity(run), completed=len(public), accounting=book.summary(),
                    simulated=run['simulated'])


def recover(root, call_ids):
    """Explicit exact uncommitted IDs only. No requests; old exposure stays held."""
    with writer(root):
        _, _, _, _, _, book = _load(root)
        if (not call_ids or len(call_ids)!=len(set(call_ids))
                or any(k not in book.calls or book.calls[k]['response'] for k in call_ids)):
            raise ValueError('Specify exact unique failed/uncommitted final-call IDs only.')
        for key in call_ids:
            book.restart(key)
        return book.summary()


def score(root, *, evaluator=None):
    root = Path(root)
    with writer(root):
        run, plan, config, public, banks, book = _load(root)
        _validate_results(root, run, plan, config, public, banks, book)
        _, _, refs = final_cohort.check(Path(run['plan_root'])/'cohort')
        tasks = None
        count = 0
        for item in public:
            path = _result_path(root,item['key'])
            if not path.exists():
                continue
            result = verified(read(path))
            target = _result_path(root,item['key'],'score')
            binding = dict(run_id=identity(run), plan_id=identity(plan), key=item['key'],
                           result_sha256=identity(result), simulated=run['simulated'])
            if target.exists():
                saved = verified(read(target))
                if any(saved.get(k)!=v for k,v in binding.items()):
                    raise ValueError('Final score/result binding mismatch.')
                continue
            reference = refs[item['key']]
            if item['benchmark']=='humaneval' and tasks is None:
                tasks = humaneval_data.evaluator_tasks(Path(plan['evaluator']['prepared_root']), 'test')
                if set(tasks) != set(humaneval_data.read_lock()['split_membership']['test']):
                    raise ValueError('Final HumanEval evaluator must use exact active-v2 test tasks.')
                evaluator = evaluator or ContainerEvaluator(plan['evaluator']['settings'])
            try:
                scored = study.score_answer(item, result['answer'], reference, evaluator=evaluator,
                    task=tasks.get(reference) if tasks else None, invalid=result['invalid'],
                    answer_contract=config.answer_contract)
            except Exception as exc:
                # No hidden tests, references, provider secrets or raw exception text.
                with (root/'scoring_errors.jsonl').open('a') as stream:
                    import json
                    stream.write(json.dumps(dict(**binding, category=type(exc).__name__))+'\n')
                    stream.flush()
                    os.fsync(stream.fileno())
                raise
            write(target, seal(dict(**binding, **scored)))
            count += 1
        return dict(new_scores=count, simulated=run['simulated'])


def report(root):
    run, plan, config, public, banks, book = _load(root)
    _validate_results(root, run, plan, config, public, banks, book)
    rows = {}
    for name in BENCHMARKS:
        items = [i for i in public if i['benchmark']==name]
        completed = correct = scored = invalid = peer_bytes = messages = 0
        latency = 0.
        for item in items:
            path, score_path = _result_path(root,item['key']), _result_path(root,item['key'],'score')
            if not path.exists():
                if score_path.exists():
                    raise ValueError('Orphan final score.')
                continue
            result = verified(read(path))
            completed += 1
            latency += result['generation_latency_seconds']
            inboxes = [c[f] for t in result['trace'] for c in t['calls'] for f in ('spatial','temporal')]
            inboxes.append(result['aggregation'])
            messages += sum(len(inbox) for inbox in inboxes)
            peer_bytes += sum(len(m['output'].encode()) for inbox in inboxes for m in inbox)
            if score_path.exists():
                value = verified(read(score_path))
                if (value['run_id']!=identity(run) or value['plan_id']!=identity(plan)
                        or value['result_sha256']!=identity(result) or value['key']!=item['key']
                        or value['simulated']!=run['simulated']):
                    raise ValueError('Final report score/result mismatch.')
                scored += 1
                correct += value['correct']
                invalid += value['invalid']
        n = len(items)
        rows[name] = dict(planned=n, completed=completed, scored=scored, correct=correct, invalid=invalid,
                          missing=n-completed, unscored=completed-scored,
                          accuracy=correct/scored if scored else None,
                          correctness_bounds=[correct/n,(correct+n-scored)/n] if n else None,
                          delivered_messages=messages, delivered_peer_utf8_bytes=peer_bytes,
                          generation_latency_seconds=latency,
                          accounting=book.summary(benchmark=name)['evaluation'])
    accounting = book.summary()['evaluation']
    setup = plan['origin']['ledger_summary']['setup']
    return dict(run_id=identity(run), plan_id=identity(plan), scope='final_test', evaluation_arms=['pruned'],
                simulated=run['simulated'], benchmarks=rows, unsupported=[], evaluation_accounting=accounting,
                original_setup_accounting=setup,
                evaluation_only_known_nano_usd=accounting['known_nano_usd'],
                setup_inclusive_known_nano_usd=setup['known_nano_usd']+accounting['known_nano_usd'],
                setup_inclusive_held_nano_usd=setup['held_nano_usd']+accounting['held_nano_usd'],
                setup_optimizer_timing={name:{k:banks[name][k] for k in
                    ('optimizer_cpu_seconds','optimizer_wall_seconds','elapsed_seconds')} for name in BENCHMARKS},
                complete=all(row['scored']==row['planned'] for row in rows.values()),
                note='Fixture output is not scientific evidence. No dense ablation, pooled accuracy or savings claim. '
                     'Latency sums provider calls, excluding pacing and offline scoring. Message bytes are not billed tokens.')
