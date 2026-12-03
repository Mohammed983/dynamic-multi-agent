"""Frozen-cohort study lifecycle; preparation/reporting never create a provider."""
from collections import Counter
from datetime import datetime, timedelta, timezone
import hashlib
import os
from pathlib import Path
import shutil

from ...arithmetic_data import object_hash
from ...code_support import parse_continuation
from ...evaluation import exact_match, extract_for_format, option_exact_match
from ...experiment_plan import code_digest
from ...paired_execution import publish, read_json, read_rows, writer
from ...reasoning_modes import _cohort
from ...single_agent_poc import money, dollars
from . import CONTROLLED, PAPER_BLOCKERS, UPSTREAM_COMMIT
from . import checkpoint
from .embeddings import Encoder
from .executor import execute
from .journal import Journal
from .policy import BENCHMARKS, Policy
from .training import question_hash
from .upstream import Source

COHORT_FILES = ('manifest.json', 'questions.jsonl', 'references.jsonl', 'prompts.jsonl')
COHORT_SHA256 = 'd7b8e6525051043781e596760dc91537771f76dc90bb4af5137c6dd0a6d4b989'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_artifact(artifact, policy, source_files, items, embedding_path=None, tool_image=None):
    """Bind a trained artifact to the actual controlled deployment and exclusions."""
    provenance = artifact['provenance']
    if provenance['policy'] != policy.identity() or provenance['source_files'] != source_files:
        raise ValueError('Checkpoint policy or upstream source inventory mismatch.')
    if (set(provenance['training_keys']) & {i['key'] for i in items} or
            set(provenance['training_question_hashes']) & {question_hash(i['question']) for i in items}):
        raise ValueError('Checkpoint training overlaps the frozen cohort.')
    if embedding_path:
        from .embeddings import inventory
        if inventory(embedding_path) != provenance['embedding']['files']:
            raise ValueError('Local encoder differs from training.')
    from .tools import source_hash
    configuration = provenance['training_configuration']
    if configuration['tool_source_sha256'] != source_hash() or (tool_image and configuration['tool_image'] != tool_image):
        raise ValueError('Tool deployment differs from training.')


def checkpoint_bindings(plan):
    """Schema 2 freezes a distinct training artifact for every supported domain."""
    if plan.get('schema') in (2, 3, 4):
        bindings = plan['checkpoints']
        supported = {b for b, value in plan['support'].items() if value != 'unsupported'}
        if not isinstance(bindings, dict) or set(bindings) != supported:
            raise ValueError('Supply exactly one checkpoint per supported benchmark.')
        if any(not isinstance(v, dict) or set(v) != {'path', 'checkpoint_id'} or
               not v['path'] or not v['checkpoint_id'] for v in bindings.values()):
            raise ValueError('Incomplete benchmark checkpoint binding.')
        return bindings
    if plan.get('checkpoint_path'):
        return {b: dict(path=plan['checkpoint_path'], checkpoint_id=plan['checkpoint_id'])
                for b, value in plan['support'].items() if value != 'unsupported'}
    return {}


def validate_bindings(plan, items):
    bindings = checkpoint_bindings(plan)
    policy = Policy(**plan['policy'])
    for benchmark, binding in bindings.items():
        artifact = checkpoint.inspect(binding['path'])
        if artifact['checkpoint_id'] != binding['checkpoint_id']:
            raise ValueError('Checkpoint identity differs: ' + benchmark)
        validate_artifact(artifact, policy, plan['source_files'], items,
                          plan['embedding_path'], plan['tool_image'])
        if plan['schema'] in (2, 3, 4):
            domains = {r['benchmark'] for r in read_rows(Path(binding['path'])/'training_rows.jsonl')}
            if domains != {benchmark}:
                raise ValueError('Checkpoint training domain differs from route: ' + benchmark)
    return bindings


def prepare(cohort_path, upstream_path, output, *, budget_usd, checkpoint_path=None, checkpoints=None,
            policy=None, embedding_path=None, tool_context=None, tool_image=None):
    policy = policy or Policy()
    if sha(Path(cohort_path)/'manifest.json') != COHORT_SHA256:
        raise ValueError('Use the original frozen cohort, without reselection.')
    cohort, items, _ = _cohort(cohort_path)
    source = Source(upstream_path)
    source_files = source.audit()
    budget = money(budget_usd)
    if checkpoint_path is not None and checkpoints is not None:
        raise ValueError('Choose either legacy single checkpoint or benchmark checkpoints.')
    bindings = None
    if checkpoints is not None:
        supported_domains = {b for b, value in policy.support().items() if value != 'unsupported'}
        if not isinstance(checkpoints, dict) or set(checkpoints) != supported_domains:
            raise ValueError('Supply exactly one checkpoint per supported benchmark.')
        bindings = {b: dict(path=str(Path(path).resolve()),
                           checkpoint_id=checkpoint.inspect(path)['checkpoint_id']) for b, path in checkpoints.items()}
    trained = checkpoint.inspect(checkpoint_path) if checkpoint_path else None
    if trained:
        validate_artifact(trained, policy, source_files, items, embedding_path, tool_image)
    supported = [i for i in items if policy.support()[i['benchmark']] != 'unsupported']
    nominal = len(supported)*(policy.agents*policy.rounds+1)
    pricing = cohort['config']['pricing']
    # Deliberately conservative: full context reservation rather than guesses
    # about the unknown intermediate responses or public-tool feedback.
    per_call = (128000-2048)*pricing['input_nano_usd_per_token'] + 2048*pricing['output_nano_usd_per_token']
    blockers = []
    if not trained and bindings is None:
        blockers.append('No verified trained checkpoint; random initialization cannot run evaluation.')
    if not embedding_path:
        blockers.append('No local revision-bound MiniLM snapshot supplied.')
    if not tool_context or not tool_image:
        blockers.append('Required isolated public-code tool image/context unavailable.')
    if policy.track != CONTROLLED:
        blockers.append('Official-code track is for parity; live cohort execution requires the controlled output/transport policy.')
    plan = dict(schema=1, method=policy.track, policy=policy.identity(),
                host_source_sha256=code_digest(), upstream_commit=UPSTREAM_COMMIT,
                upstream_path=str(Path(upstream_path).resolve()), source_files=source_files,
                cohort_plan_id=cohort['plan_id'],
                cohort_files={name: sha(Path(cohort_path)/name) for name in COHORT_FILES},
                cohort_counts=dict(Counter(i['benchmark'] for i in items)), support=policy.support(),
                checkpoint_path=str(Path(checkpoint_path).resolve()) if checkpoint_path else None,
                checkpoint_id=trained['checkpoint_id'] if trained else None,
                embedding_path=str(Path(embedding_path).resolve()) if embedding_path else None,
                tool_context=tool_context, tool_image=tool_image,
                evaluator=cohort['evaluator'], evaluator_source_sha256=cohort['evaluator_source_sha256'],
                humaneval_prepared=cohort['config']['humaneval_prepared'],
                generation={k: cohort['config'][k] for k in ('model', 'max_output_tokens', 'temperature', 'timeout',
                                                           'minimum_request_interval_seconds', 'pricing')},
                budget_nano_usd=budget, nominal_calls=nominal, maximum_initial_cost_nano_usd=nominal*per_call,
                smoke_keys=[k for k in cohort['smoke_keys'] if k in {i['key'] for i in supported}],
                blockers=blockers, paper_reproduction_blockers=list(PAPER_BLOCKERS),
                adaptations=['deterministic released GCN, not paper VGAE', 'explicit stable role/agent IDs',
                             'GPT-4o-mini snapshot and enforced generation controls',
                             'isolated public tools with bounded feedback', 'training separated from evaluation',
                             'controlled HumanEval final body-continuation prompt',
                             'explicit numeric and five-choice benchmark extensions'])
    if bindings is not None:
        plan.update(schema=2, checkpoints=bindings)
        validate_bindings(plan, items)
    plan['plan_id'] = object_hash(plan)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output/'cohort').mkdir()
    for name in COHORT_FILES:
        shutil.copyfile(Path(cohort_path)/name, output/'cohort'/name)
    publish(output/'manifest.json', plan)
    return summary(plan)


def check(path, *, current=True):
    path = Path(path)
    plan = read_json(path/'manifest.json')
    if plan.get('schema') in (3, 4):
        from . import final
        return final.check(path, current=current)
    if plan.get('schema') not in (1, 2) or object_hash({k: v for k, v in plan.items() if k != 'plan_id'}) != plan.get('plan_id'):
        raise ValueError('Invalid method plan identity.')
    policy = Policy(**plan['policy'])
    checkpoint_bindings(plan)
    if (policy.track != plan['method'] or policy.support() != plan['support'] or
            plan['upstream_commit'] != UPSTREAM_COMMIT):
        raise ValueError('Method track/support binding differs.')
    for name in COHORT_FILES:
        if sha(path/'cohort'/name) != plan['cohort_files'][name]:
            raise ValueError('Frozen cohort bytes changed.')
    if plan['cohort_files']['manifest.json'] != COHORT_SHA256:
        raise ValueError('Method plan does not bind the original frozen cohort.')
    cohort, items, refs = _cohort(path/'cohort')
    if (cohort['plan_id'] != plan['cohort_plan_id'] or
            dict(Counter(i['benchmark'] for i in items)) != plan['cohort_counts']):
        raise ValueError('Frozen cohort identity/counts differ.')
    if current:
        if plan['host_source_sha256'] != code_digest():
            raise ValueError('Executable code changed; prepare a new method plan.')
        if Source(plan['upstream_path']).audit() != plan['source_files']:
            raise ValueError('Pinned upstream inventory differs.')
        validate_bindings(plan, items)
    return plan, items, refs


def summary(plan):
    return dict(plan_id=plan['plan_id'], method=plan['method'], counts=plan['cohort_counts'], support=plan['support'],
                nominal_calls=plan['nominal_calls'], conservative_cost_bound_usd=dollars(plan['maximum_initial_cost_nano_usd']),
                proposed_budget_usd=dollars(plan['budget_nano_usd']), blockers=plan['blockers'],
                paper_reproduction_blockers=plan['paper_reproduction_blockers'], provider_calls_made=0)


def authorize(path, output, *, funding_confirmed=False, stage='smoke', smoke_reviewed=False):
    plan, _, _ = check(path)
    if plan.get('schema') in (3, 4):
        raise ValueError('Final-test plans require a separate final execution lifecycle; development receipts cannot authorize testing.')
    if plan['blockers']:
        raise ValueError('Study is blocked: ' + '; '.join(plan['blockers']))
    if not funding_confirmed or stage not in {'smoke', 'remaining'} or (stage == 'remaining' and not smoke_reviewed):
        raise ValueError('Fresh funding confirmation and explicit smoke/remaining review are required.')
    if not str(output).endswith('_approval.json'):
        raise ValueError('Use a local ignored filename ending in _approval.json.')
    if plan['budget_nano_usd'] < plan['maximum_initial_cost_nano_usd']:
        raise ValueError('Proposed budget is below the conservative complete-study bound.')
    # A path/label alone is insufficient evidence that a study is deployable.
    from .embeddings import inventory
    from .tools import PublicTools
    validate_bindings(plan, check(path)[1])
    PublicTools(plan['tool_context'], plan['tool_image'])
    policy = Policy(**plan['policy'])
    calls = len(plan['smoke_keys'])*(policy.agents*policy.rounds+1) if stage == 'smoke' else plan['nominal_calls']
    receipt = dict(plan_id=plan['plan_id'], stage=stage, phase='evaluation', funding_confirmed=True,
                   maximum_calls=calls, smoke_reviewed=smoke_reviewed,
                   expires=(datetime.now(timezone.utc)+timedelta(hours=1 if stage == 'smoke' else 24)).isoformat())
    publish(output, receipt)
    return receipt


def ledger(root, plan):
    if plan.get('schema') == 4:
        from .final_execution import ParallelJournal
        return ParallelJournal(root, plan)
    return Journal(root, plan['plan_id'], budget=plan['budget_nano_usd'], pricing=plan['generation']['pricing'],
                   max_output_tokens=plan['generation']['max_output_tokens'],
                   minimum_interval=plan['generation']['minimum_request_interval_seconds'], max_calls=plan['nominal_calls'])


def run(path, root, *, authorization_file=None, stage='smoke', resume=False):
    plan, items, _ = check(path)
    if plan.get('schema') in (3, 4):
        raise ValueError('Final-test plans require a separate final execution lifecycle; development receipts cannot authorize testing.')
    if plan['blockers']:
        raise ValueError('Study is blocked: ' + '; '.join(plan['blockers']))
    if stage not in {'smoke', 'remaining'}:
        raise ValueError('Unknown stage.')
    # Check authorization before keys, provider clients, output directories or tools.
    if authorization_file is None:
        raise ValueError('No fresh plan-bound funding authorization; no provider initialized.')
    receipt = read_json(authorization_file)
    policy = Policy(**plan['policy'])
    call_limit = len(plan['smoke_keys'])*(policy.agents*policy.rounds+1) if stage == 'smoke' else plan['nominal_calls']
    if (receipt.get('plan_id') != plan['plan_id'] or receipt.get('stage') != stage or
            receipt.get('phase') != 'evaluation' or receipt.get('funding_confirmed') is not True or
            receipt.get('maximum_calls') != call_limit or
            (stage == 'remaining' and receipt.get('smoke_reviewed') is not True) or
            datetime.fromisoformat(receipt['expires']) <= datetime.now(timezone.utc)):
        raise ValueError('Missing, expired or incompatible method authorization.')
    root = Path(root)
    if root.exists() and not resume:
        raise ValueError('Existing study requires explicit resume.')
    with writer(root):
        if not (root/'plan').exists():
            shutil.copytree(path, root/'plan')
        elif read_json(root/'plan/manifest.json') != plan:
            raise ValueError('Run is bound to a different method plan.')
        journal = ledger(root, plan)
        journal.max_calls = call_limit
        journal.deadline = datetime.fromisoformat(receipt['expires'])
        if stage == 'remaining' and any(k+'/result' not in journal.artifacts for k in plan['smoke_keys']):
            raise ValueError('All supported smoke outcomes must be committed before remaining execution.')
        policy = Policy(**plan['policy'])
        selected = [i for i in items if policy.support()[i['benchmark']] != 'unsupported' and
                    (i['key'] in plan['smoke_keys']) == (stage == 'smoke')]
        pending = [i for i in selected if i['key']+'/result' not in journal.artifacts]
        if pending:
            from ...openai_client import OpenAILLM
            from .tools import PublicTools
            bindings = checkpoint_bindings(plan)
            models = {}
            encoders = {}
            for benchmark in {i['benchmark'] for i in pending}:
                model, manifest, state = checkpoint.load(bindings[benchmark]['path'])
                embedding = manifest['provenance']['embedding']
                models[benchmark] = (model, state)
                encoders[benchmark] = Encoder(plan['embedding_path'], embedding['revision'], embedding['files'])
            source = Source(plan['upstream_path'])
            tools = PublicTools(plan['tool_context'], plan['tool_image'])
            # Hidden evaluator preflight precedes paid HumanEval generation.
            if any(i['benchmark'] == 'humaneval' for i in pending):
                from ...code_evaluator import preflight
                preflight(plan['evaluator'])
            generation = plan['generation']
            backend = OpenAILLM(api_key=os.environ.get('OPENAI_API_KEY', ''),
                                **{k: generation[k] for k in ('model', 'max_output_tokens', 'temperature', 'timeout')})
            try:
                for item in pending:
                    model, state = models[item['benchmark']]
                    encoder = encoders[item['benchmark']]
                    public = {k: item[k] for k in ('key', 'question', 'benchmark')}
                    result = execute(public, policy, source, model, encoder, journal, backend,
                                     tools=tools, temporal_logits=state['temporal_logits'])
                    journal.memo(item['key']+'/result', public, lambda: result)
                    if result['invalid']:
                        break  # Completed invalid output is preserved, never retried.
            finally:
                backend.close()
            validate_bindings(plan, items)
    return report(root)


def score(root):
    root = Path(root)
    plan, items, refs = check(root/'plan')
    with writer(root):
        journal = ledger(root, plan)
        evaluator, tasks = None, None
        for item in items:
            key = item['key']
            if key+'/result' not in journal.artifacts or key+'/score' in journal.artifacts:
                continue
            result = journal.artifacts[key+'/result']['value']
            if item['benchmark'] == 'humaneval' and not result['invalid']:
                from ...code_evaluator import ContainerEvaluator, evaluator_source_hash
                from ...humaneval_data import evaluator_tasks
                if evaluator_source_hash() != plan['evaluator_source_sha256']:
                    raise ValueError('Frozen evaluator source changed.')
                if evaluator is None:
                    evaluator = ContainerEvaluator(plan['evaluator'])
                    tasks = evaluator_tasks(Path(plan['humaneval_prepared']), 'test' if plan.get('schema') in (3, 4) else 'validation')
            def evaluate():
                if result['invalid']:
                    return dict(correct=False, invalid=True)
                if item['benchmark'] == 'humaneval':
                    parsed = parse_continuation(item['question'], result['text'])
                    evaluated = evaluator.evaluate(tasks[refs[key]], parsed.continuation if parsed.extraction_status == 'extracted' else None)
                    if evaluated['passed'] is None:
                        raise RuntimeError('Evaluator infrastructure failed; generation preserved for offline rescore.')
                    return dict(correct=evaluated['passed'], evaluation=evaluated,
                                invalid=evaluated.get('status') in {'extraction_failure','syntax_error'})
                prediction = extract_for_format(result['text'], item['answer_format'], option_labels=item['option_labels'])
                correct = (exact_match(prediction, refs[key]) if item['answer_format'] == 'numeric' else
                           option_exact_match(prediction, refs[key], option_labels=item['option_labels']))
                return dict(correct=correct, prediction=prediction, invalid=prediction is None)
            journal.memo(key+'/score', dict(result_sha256=object_hash(result), evaluator=plan['evaluator_source_sha256']), evaluate)
    return report(root)


def report(root):
    root = Path(root)
    plan, items, _ = check(root/'plan', current=False)
    journal = ledger(root, plan)
    benchmarks = {}
    for benchmark in BENCHMARKS:
        subset = [i for i in items if i['benchmark'] == benchmark]
        results = [journal.artifacts[i['key']+'/result']['value'] for i in subset if i['key']+'/result' in journal.artifacts]
        scores = [journal.artifacts[i['key']+'/score']['value'] for i in subset if i['key']+'/score' in journal.artifacts]
        correct = sum(s['correct'] for s in scores)
        calls = [s for s in journal.starts.values() if s['key'].startswith(tuple(i['key']+'/' for i in subset))]
        known = sum(journal.cost(journal.ends.get(s['key'], {}).get('usage')) or 0 for s in calls)
        exposure = sum(s['reservation'] for s in calls if journal.cost(journal.ends.get(s['key'], {}).get('usage')) is None)
        tokens = {k: sum((journal.ends.get(s['key'], {}).get('usage') or {}).get(k, 0) for s in calls)
                  for k in ('input_tokens', 'output_tokens', 'cached_input_tokens')}
        applicable = plan['support'][benchmark] != 'unsupported'
        benchmarks[benchmark] = dict(support=plan['support'][benchmark], applicable=applicable,
                                     planned=len(subset), completed=len(results),
                                     scored=len(scores), correct=correct if applicable else None,
                                     planned_accuracy=correct/len(subset) if applicable and subset else None,
                                     correctness_bounds=[correct/len(subset), (correct+len(subset)-len(scores))/len(subset)] if applicable and subset else None,
                                     invalid=sum(s.get('invalid', False) for s in scores), physical_api_calls=len(calls),
                                     known_provider_tokens=tokens,
                                     known_cost_usd=dollars(known), unresolved_exposure_usd=dollars(exposure))
    phases = {phase: row | dict(known_api_cost_usd=dollars(row['known_cost_nano_usd']),
                                unresolved_exposure_usd=dollars(row['unresolved_reservation_nano_usd']),
                                compute_cost_usd=None) for phase, row in journal.accounting().items()}
    recovery = [key for key in journal.starts if key not in journal.ends or
                journal.ends[key]['event'] == 'failed' or journal.ends[key].get('usage') is None]
    recovery += [key for key in journal.tool_starts if key not in journal.artifacts]
    if plan.get('schema') == 4:
        recovery += [key for key,row in journal.ends.items() if
                     row.get('metadata',{}).get('returned_model') != plan['generation']['model'] or
                     (row.get('usage') is not None and row['usage']['input_tokens']+plan['generation']['max_output_tokens'] > journal.starts[key]['rate_tokens'])]
        if journal.bound_exceeded or journal.ceilings_exceeded:
            recovery.append('final/budget_or_reservation_bound_violation')
        recovery = list(dict.fromkeys(recovery))
    return dict(plan_id=plan['plan_id'], method=plan['method'], model=plan['generation']['model'],
                scope=('Frozen 2,286-question held-out test evaluation; released GCN, not paper VGAE.'
                       if plan.get('schema') in (3, 4) else 'Frozen 282-question validation comparison; released GCN, not paper VGAE.'),
                phases=phases, benchmarks=benchmarks, adaptations=plan['adaptations'], recovery_blockers=recovery,
                phase_scope='Current run ledger only; archived checkpoint training is separately attributable.',
                checkpoint_training=({b: checkpoint.training_accounting(v['path']) for b, v in checkpoint_bindings(plan).items()}
                                     if plan.get('schema') in (2, 3, 4) else
                                     checkpoint.training_accounting(plan['checkpoint_path']) if plan.get('checkpoint_path') else None),
                external_preparation_compute_cost_usd=None,
                paper_reproduction_blockers=plan['paper_reproduction_blockers'])
