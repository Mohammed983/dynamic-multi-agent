"""Frozen cohort preparation, held-out optimization and offline scoring/reporting."""
from collections import Counter
import json
from dataclasses import asdict
from pathlib import Path
import importlib.metadata
import random
import time
import torch
from .artifacts import identity, read, seal, verified, write, source_identity, writer
from .config import BENCHMARKS, Config, UPSTREAM_COMMIT
from .executor import execute
from .graph import Graph
from .ledger import Ledger
from .prompts import task_format
from .answers import extract_choice, LEGACY
from ...arithmetic_data import digest, question_group
from ...evaluation import exact_match, extract_answer, extract_option_answer, option_exact_match
from ...code_support import parse_continuation


def _training(cfg):
    from ...single_agent_poc import native_source
    from ...benchmarks import AQUARAT, partition_indices
    from ... import arithmetic_data, mmlu_data, humaneval_data
    pools, forbidden, sources = {}, set(), {}
    tasks = {}
    for name in ('gsm8k', 'aqua_rat'):
        rows, files = native_source(cfg, name)
        sources.update(files)
        format_question = (lambda r: r['question']) if name == 'gsm8k' else lambda r: AQUARAT.format_question(r['question'], r['options'])
        indices = partition_indices(len(rows['train']), 'train', 42, .2) if name == 'gsm8k' else list(range(len(rows['train'])))
        val = partition_indices(len(rows['train']), 'validation', 42, .2) if name == 'gsm8k' else []
        excluded = rows['test'] + ([rows['train'][i] for i in val] if name == 'gsm8k' else rows['validation'])
        forbidden.update(question_group(format_question(r)) for r in excluded)
        pools[name] = [dict(key=f'{name}/train/{i}', benchmark=name, question=format_question(rows['train'][i]),
                            reference=rows['train'][i]['answer' if name == 'gsm8k' else 'correct'], split='train') for i in indices]
    for name, api, root in (
            ('multi_arith', arithmetic_data, cfg['arithmetic_prepared']),
            ('svamp', arithmetic_data, cfg['arithmetic_prepared']),
            ('mmlu', mmlu_data, cfg['mmlu_prepared']),
            ('humaneval', humaneval_data, cfg['humaneval_prepared'])):
        root = Path(root)
        manifest = api.check_preparation(root)
        sources[str(root/'manifest.json')] = digest(root/'manifest.json')
        sources.update({str(root/f): h for f, h in manifest['files'].items()})
        pools[name] = []
        for split in ('train', 'validation', 'test'):
            items = api.prepared_items(root, name, split, None, 42, checked=True)
            if split != 'train':
                forbidden.update(question_group(i.question) for i in items)
            else:
                pools[name] = [dict(key=f'{name}/{i.item_id}', benchmark=name, question=i.question,
                                    reference=i.reference, split='train') for i in items]
        if name == 'humaneval':
            tasks = {task_id: {k: v for k, v in task.items() if k != 'canonical_solution'}
                     for split in ('train', 'validation') for task_id, task in humaneval_data.evaluator_tasks(root, split).items()}
    # The evaluation cohort remains historical, but new setup must respect the
    # active split: thirty former v1 training tasks are now held-out test tasks.
    lock = humaneval_data.read_lock()
    allowed = set(lock['split_membership']['train'])
    pools['humaneval'] = [i for i in pools['humaneval'] if i['reference'] in allowed]
    sources[str(humaneval_data.SOURCE_LOCK)] = digest(humaneval_data.SOURCE_LOCK)
    return pools, forbidden, sources, tasks


def prepare(cohort_path, config, output, limits):
    from ...single_agent_poc import check_plan
    cohort, public, references, _ = check_plan(cohort_path, current=False)
    if Counter(i['benchmark'] for i in public) != Counter({name: 32 if name == 'humaneval' else 50 for name in BENCHMARKS}):
        raise ValueError('Expected the complete frozen 282-item cohort.')
    if len(cohort['smoke_keys']) != 12:
        raise ValueError('Expected the original 12-item smoke cohort.')
    # Historical executable hashes may differ; immutable data sources must not.
    for path, expected in cohort['sources'].items():
        if digest(Path(path)) != expected:
            raise ValueError('Frozen cohort source changed.')
    pools, forbidden, sources, tasks = _training(cohort['config'])
    forbidden.update(question_group(i['question']) for i in public)
    training, audit, selected_groups = [], {}, set()
    for name in BENCHMARKS:
        pool = sorted(pools[name], key=lambda i: i['key'])
        random.Random(config.seed).shuffle(pool)
        chosen, excluded = [], 0
        for item in pool:
            group = question_group(item['question'])
            if group in forbidden or group in selected_groups:
                excluded += 1
                continue
            if len(chosen) < config.training_questions:
                chosen.append(item)
                selected_groups.add(group)
        if len(chosen) != config.training_questions:
            raise ValueError(f'Insufficient disjoint setup questions: {name}.')
        training.extend(chosen)
        audit[name] = dict(selected_keys=[i['key'] for i in chosen], excluded_overlap_or_duplicate=excluded,
                           candidate_count=len(pool), forbidden_question_groups=len(forbidden),
                           forbidden_groups_sha256=identity(sorted(forbidden)),
                           selected_groups_sha256=identity(sorted(question_group(i['question']) for i in chosen)))
    permitted_tasks = {i['reference'] for i in training if i['benchmark'] == 'humaneval'}
    permitted_tasks.update(references[i['key']] for i in public if i['benchmark'] == 'humaneval')
    tasks = {key: value for key, value in tasks.items() if key in permitted_tasks}
    return freeze(output, config, public, references, training, tasks, cohort['smoke_keys'], limits,
                  provenance=dict(cohort_plan_id=cohort['plan_id'], cohort_files=cohort['files'], sources=sources,
                                  audits=audit, evaluator=cohort['evaluator'], evaluator_source_sha256=cohort['evaluator_source_sha256']))


def freeze(output, config, public, references, training, tasks, smoke_keys, limits, *, provenance, fixture=False):
    if set(limits) != {'budget_nano_usd', 'max_calls', 'setup_budget_nano_usd', 'setup_max_calls', 'evaluation_budget_nano_usd', 'evaluation_max_calls'} or any(type(v) is not int or v < 1 for v in limits.values()):
        raise ValueError('Positive study/phase budgets and call caps are required.')
    keys = [i['key'] for i in public]
    if len(set(keys)) != len(keys) or set(references) != set(keys) or len(set(smoke_keys)) != len(smoke_keys) or not set(smoke_keys) <= set(keys):
        raise ValueError('Misaligned evaluation cohort.')
    if any(i['split'] != 'train' or i['benchmark'] not in BENCHMARKS for i in training):
        raise ValueError('Setup must use supported training items only.')
    if not fixture:
        from ...humaneval_data import read_lock
        allowed = set(read_lock()['split_membership']['train'])
        if any(i['reference'] not in allowed for i in training if i['benchmark'] == 'humaneval'):
            raise ValueError('HumanEval setup must use active v2 training membership.')
    if any(i['split'] != 'validation' or i['benchmark'] not in BENCHMARKS for i in public):
        raise ValueError('Evaluation must use supported validation items only.')
    groups = {question_group(i['question']) for i in public}
    train_groups = [question_group(i['question']) for i in training]
    if groups.intersection(train_groups) or len(train_groups) != len(set(train_groups)) or set(keys).intersection(i['key'] for i in training):
        raise ValueError('Setup/evaluation leakage or duplicate setup examples.')
    for name in BENCHMARKS:
        if len([i for i in training if i['benchmark'] == name]) != config.training_questions:
            raise ValueError('Setup cohort count mismatch.')
    if any(set(i) & {'test', 'canonical_solution', 'reference'} for i in public):
        raise ValueError('Private data in evaluation public items.')
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    write(root/'public.json', public)
    write(root/'private.json', dict(references=references, training=training, tasks=tasks))
    manifest = seal(dict(schema=1, method='agentprune', config=config.to_dict(), limits=limits,
                         pricing=dict(input=150, cached=75, output=600),
                         source_sha256=source_identity(), upstream_commit=UPSTREAM_COMMIT,
                         versions={n: importlib.metadata.version(n) for n in ('torch', 'numpy', 'openai')},
                         public_sha256=identity(public), private_sha256=identity(read(root/'private.json')),
                         smoke_keys=smoke_keys, fixture=fixture, provenance=provenance))
    write(root/'study.json', manifest)
    return manifest


def load(root, *, current=True):
    root = Path(root)
    study = verified(read(root/'study.json'))
    config = Config.from_dict(study['config'])
    public, private = read(root/'public.json'), read(root/'private.json')
    if identity(public) != study['public_sha256'] or identity(private) != study['private_sha256']:
        raise ValueError('Study data changed.')
    if current and study['versions'] != {n: importlib.metadata.version(n) for n in ('torch', 'numpy', 'openai')}:
        raise ValueError('Dependency versions changed; replay requires the frozen environment.')
    if current and study['source_sha256'] != source_identity():
        raise ValueError('Executable source changed; prepare a fresh study, preserving this one.')
    return study, config, public, private


def ledger(root, study, config, simulated):
    return Ledger(root, identity(study), study['limits'], study['pricing'], config.max_output_tokens, simulated=simulated)


def preflight(root, *, checkout=None, check_evaluator=False):
    """Read-only readiness evidence; never initializes an inference provider."""
    study, config, public, private = load(root)
    for path, expected in study['provenance'].get('sources', {}).items():
        if digest(Path(path)) != expected:
            raise ValueError('Frozen study source changed.')
    setup = config.iterations * config.batch_size * sum(
        config.question_calls(name) for name in BENCHMARKS)
    per_arm = sum(config.question_calls(i['benchmark']) for i in public)
    smoke = sum(config.question_calls(i['benchmark'])
                for i in public if i['key'] in study['smoke_keys'])
    oracle = dict(status='skipped', reason='No reviewed checkout supplied; no parity pass claimed.')
    if checkout is not None:
        from .reference import verify_reference
        oracle = dict(status='passed', **verify_reference(checkout))
    evaluator = dict(status='not_checked')
    if check_evaluator:
        try:
            instance = _evaluator(study)
            # Public synthetic probe only; no held-out task or hidden test used.
            task = dict(task_id='agentprune/preflight', prompt='def identity(value):\n    """Return value unchanged."""\n',
                        entry_point='identity', test='def check(candidate):\n    assert candidate(7) == 7\n')
            good = instance.evaluate(task, '    return value\n')
            bad = instance.evaluate(task, '    return None\n')
            if good['passed'] is not True or bad.get('status') != 'assertion_failure' or bad['passed'] is not False:
                raise RuntimeError('Evaluator probe failed.')
            evaluator = dict(status='passed', environment=instance.environment,
                             probes=dict(correct=good['status'], incorrect=bad['status']))
        except Exception as exc:
            evaluator = dict(status='blocked', category=type(exc).__name__,
                             reason='Verify/start the pinned isolated runtime; no host fallback.')
    banks = {name: (root_path.exists()) for name in BENCHMARKS
             for root_path in [Path(root)/f'learned_{name}.json']}
    if not study['fixture']:
        from ...humaneval_data import read_lock
        allowed = set(read_lock()['split_membership']['train'])
        if any(i['reference'] not in allowed for i in private['training'] if i['benchmark'] == 'humaneval'):
            raise ValueError('HumanEval setup must use active v2 training membership; prepare a fresh study.')
    return dict(study_id=identity(study), profile=config.profile, fixture=study['fixture'],
                evaluation_items=len(public), smoke_items=len(study['smoke_keys']), setup_items=len(private['training']),
                setup_audits=study['provenance'].get('audits'),
                source_sha256=study['source_sha256'], source_files_verified=len(study['provenance'].get('sources', {})),
                generation_settings=config.to_dict(), inference_policy=config.inference_policy,
                study_purpose=config.study_purpose, evaluation_arms=config.evaluation_arms,
                logical_call_bounds=dict(setup=setup, evaluation_both_arms=2*per_arm, smoke_both_arms=2*smoke,
                                         evaluation_planned_arms=len(config.evaluation_arms)*per_arm,
                                         smoke_planned_arms=len(config.evaluation_arms)*smoke),
                limits=study['limits'], frozen_pricing_nano_usd_per_token=study['pricing'],
                source_oracle=oracle, evaluator=evaluator, learned_banks_present=banks,
                model_access='unverified', current_rates='unverified', funds='unverified',
                api_ready=False,
                note='Offline preflight is not API readiness or spending authorization. Real setup and scored live smoke for planned arms remain required; call bounds exclude recovery and are not cost estimates.')


def score_answer(item, text, reference, *, evaluator=None, task=None, invalid=False, answer_contract=LEGACY):
    fmt = task_format(item['benchmark'])
    if fmt == 'code':
        parsed = parse_continuation(item['question'], '' if invalid else text)
        if evaluator is None or task is None or task['prompt'] != item['question']:
            raise ValueError('HumanEval requires the matching isolated evaluator task.')
        result = evaluator.evaluate(task, parsed.continuation)
        if result['passed'] is None:
            raise RuntimeError('Evaluator infrastructure failed; keep generation and retry offline scoring.')
        return dict(prediction=parsed.continuation, correct=result['passed'], evaluation=result,
                    invalid=invalid or parsed.extraction_status != 'extracted' or parsed.syntax_status != 'valid')
    labels = 'ABCD' if item['benchmark'] == 'mmlu' else 'ABCDE'
    prediction = None if invalid else (extract_answer(text) if fmt == 'numeric' else extract_choice(text, option_labels=labels, contract=answer_contract))
    correct = exact_match(prediction, reference) if fmt == 'numeric' else option_exact_match(prediction, reference, option_labels=labels)
    return dict(prediction=prediction, correct=correct, invalid=invalid or prediction is None)


def _evaluator(study):
    from ...code_evaluator import ContainerEvaluator, evaluator_source_hash
    if study['provenance']['evaluator_source_sha256'] != evaluator_source_hash():
        raise ValueError('Evaluator source changed.')
    return ContainerEvaluator(study['provenance']['evaluator'])


def _invalid(book, call_id):
    response = book.calls[call_id]['response']
    return bool(response['refusal'] or response.get('halt_reason') or response['finish_reason'] in ('length', 'content_filter'))


def train(root, backend, *, evaluator=None):
    root = Path(root)
    with writer(root):
        study, config, _, private = load(root)
        book = ledger(root, study, config, backend.simulated)
        if evaluator is None and any(i['benchmark'] == 'humaneval' for i in private['training']):
            evaluator = _evaluator(study)
        for name in BENCHMARKS:
            path = root/f'learned_{name}.json'
            if path.exists():
                learned(root, name, study, backend.simulated)
                continue
            pool = [i for i in private['training'] if i['benchmark'] == name]
            if name == 'humaneval' and evaluator is None:
                evaluator = _evaluator(study)  # Before spending any code-rollout calls.
            graph = Graph(config.for_benchmark(name))
            optimizer = torch.optim.Adam([graph.spatial_logits, graph.temporal_logits], lr=config.learning_rate)
            order = list(range(len(pool)))
            random.Random(config.seed).shuffle(order)
            history = []
            optimizer_seconds = 0.
            optimizer_cpu_seconds = 0.
            start = time.perf_counter()
            for step in range(config.iterations):
                losses, utilities = [], []
                for slot in range(config.batch_size):
                    item = pool[order[(step*config.batch_size+slot) % len(pool)]]
                    call_id = f'setup/{name}/{step}/{slot}'
                    result, logp = execute(graph, item, lambda key, prompt: book.generate(key, prompt, 'setup', backend), identity=call_id, training=True)
                    trace_path = root/('setup_trace_'+identity(call_id)+'.json')
                    trace = dict(study_id=identity(study), call_id=call_id, key=item['key'], **result)
                    if trace_path.exists():
                        if identity(verified(read(trace_path))) != identity(trace):
                            raise ValueError('Setup replay trace changed.')
                    else:
                        write(trace_path, seal(trace))
                    task = private['tasks'].get(item['reference']) if name == 'humaneval' else None
                    score = score_answer(item, result['answer'], item['reference'], evaluator=evaluator, task=task,
                                         invalid=_invalid(book, call_id+'/aggregate'), answer_contract=config.answer_contract)
                    utility = float(score['correct'])
                    utilities.append(utility)
                    losses.append(-logp*utility)
                optimization_start, cpu_start = time.perf_counter(), time.process_time()
                loss = torch.stack(losses).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                prune = (config.pruning_schedule == 'periodic' and (step+1) % config.pruning_interval == 0 or
                         config.pruning_schedule == 'one_shot' and step+1 == config.iterations)
                changes = graph.prune() if prune else {}
                optimizer_seconds += time.perf_counter()-optimization_start
                optimizer_cpu_seconds += time.process_time()-cpu_start
                history.append(dict(iteration=step, loss=float(loss.detach()), utilities=utilities, removed=changes))
            # JSON optimizer state is evidence; recovery deterministically replays cached responses.
            state = optimizer.state_dict()
            for values in state['state'].values():
                for key, value in values.items():
                    if isinstance(value, torch.Tensor):
                        values[key] = value.tolist()
            write(path, seal(dict(study_id=identity(study), benchmark=name, simulated=backend.simulated,
                                  graph=graph.state(), history=history, optimizer=state,
                                  training_keys=[i['key'] for i in pool], replay_policy='seeded_replay_committed_responses_v1',
                                  elapsed_seconds=time.perf_counter()-start, optimizer_wall_seconds=optimizer_seconds,
                                  optimizer_cpu_seconds=optimizer_cpu_seconds)))
        return book.summary()


def learned(root, name, study, simulated):
    value = verified(read(Path(root)/f'learned_{name}.json'))
    if value['study_id'] != identity(study) or value['benchmark'] != name or value['simulated'] != simulated:
        raise ValueError('Learned artifact identity mismatch.')
    Graph(Config.from_dict(study['config']).for_benchmark(name)).load(value['graph'])
    return value


def evaluate(root, backend, *, stage='smoke', arm='pruned', evaluator=None):
    if stage not in ('smoke', 'remaining') or arm not in ('pruned', 'dense'):
        raise ValueError('Invalid evaluation stage/arm.')
    root = Path(root)
    with writer(root):
        study, config, public, _ = load(root)
        if arm not in config.evaluation_arms:
            raise ValueError('Evaluation arm is outside the frozen study scope.')
        book = ledger(root, study, config, backend.simulated)
        # Freeze and verify all benchmark artifacts before opening any evaluation question.
        bank = {name: learned(root, name, study, backend.simulated) for name in BENCHMARKS}
        if stage == 'remaining':
            for key in study['smoke_keys']:
                path = root/('score_'+identity([arm, key])+'.json')
                if not path.exists():
                    raise ValueError('Score and review the complete smoke stage before remaining evaluation.')
                smoke_score = verified(read(path))
                smoke_result = verified(read(root/('result_'+identity([arm, key])+'.json')))
                if (smoke_score['study_id'] != identity(study) or smoke_score['result_sha256'] != identity(smoke_result) or
                        smoke_result['study_id'] != identity(study) or smoke_result['arm'] != arm):
                    raise ValueError('Smoke score/result binding mismatch.')
        selected = [i for i in public if (i['key'] in study['smoke_keys']) == (stage == 'smoke')]
        if any(i['benchmark'] == 'humaneval' for i in selected) and evaluator is None:
            evaluator = _evaluator(study)
        stage_limit = None
        if stage == 'smoke':
            prefixes = [f'evaluation/{arm}/{i["key"]}/' for i in selected]
            stage_limit = (prefixes, sum(config.question_calls(i['benchmark']) for i in selected))
        for item in selected:
            name = item['benchmark']
            graph = Graph(config.for_benchmark(name)).load(bank[name]['graph'])
            call_id = f'evaluation/{arm}/{item["key"]}'
            path = root/('result_'+identity([arm, item['key']])+'.json')
            binding = dict(study_id=identity(study), artifact_sha256=identity(bank[name]), key=item['key'], arm=arm,
                           simulated=backend.simulated)
            if path.exists():
                result = verified(read(path))
                if any(result.get(k) != v for k, v in binding.items()):
                    raise ValueError('Existing result identity mismatch.')
                continue
            result, _ = execute(graph, item, lambda key, prompt: book.generate(key, prompt, 'evaluation', backend, stage_limit=stage_limit, replay_unverified=True),
                                identity=call_id, dense=arm == 'dense')
            write(path, seal(dict(binding, **result, invalid=_invalid(book, call_id+'/aggregate'),
                                  final_finish_reason=book.calls[call_id+'/aggregate']['response']['finish_reason'],
                                  final_refusal=book.calls[call_id+'/aggregate']['response']['refusal'])))
        return book.summary()


def score(root, *, evaluator=None):
    root = Path(root)
    with writer(root):
        study, config, public, private = load(root)
        items = {i['key']: i for i in public}
        count = 0
        for path in sorted(root.glob('result_*.json')):
            result = verified(read(path))
            item = items[result['key']]
            if result['study_id'] != identity(study):
                raise ValueError('Result belongs to another study.')
            artifact = learned(root, item['benchmark'], study, result['simulated'])
            if result['artifact_sha256'] != identity(artifact):
                raise ValueError('Result references another learned graph.')
            score_path = root/path.name.replace('result_', 'score_', 1)
            if score_path.exists():
                if verified(read(score_path))['result_sha256'] != identity(result):
                    raise ValueError('Score/response mismatch.')
                continue
            if item['benchmark'] == 'humaneval' and evaluator is None:
                evaluator = _evaluator(study)
            reference = private['references'][item['key']]
            try:
                scoring = score_answer(item, result['answer'], reference, evaluator=evaluator,
                                       task=private['tasks'].get(reference), invalid=result['invalid'], answer_contract=config.answer_contract)
            except Exception as exc:
                # Durable sanitized evidence; no provider or hidden test text in error records.
                import os
                with (root/'evaluation_errors.jsonl').open('a', encoding='utf-8') as stream:
                    stream.write(json.dumps(dict(study_id=identity(study), key=item['key'], arm=result['arm'],
                                                 result_sha256=identity(result), category=type(exc).__name__))+'\n')
                    stream.flush()
                    os.fsync(stream.fileno())
                raise
            write(score_path, seal(dict(study_id=identity(study), key=item['key'], arm=result['arm'],
                                        result_sha256=identity(result), **scoring)))
            count += 1
        return dict(new_scores=count)


def report(root):
    root = Path(root)
    study, config, public, _ = load(root, current=False)
    events = root/'calls.jsonl'
    simulated = verified(json.loads(events.read_text().splitlines()[0]))['simulated'] if events.exists() else True
    book = ledger(root, study, config, simulated)
    rows = {}
    for arm in config.evaluation_arms:
        for name in BENCHMARKS:
            items = [i for i in public if i['benchmark'] == name]
            scores, completed, invalid, peer_bytes, messages = [], 0, 0, 0, 0
            for item in items:
                result_path = root/('result_'+identity([arm, item['key']])+'.json')
                score_path = root/('score_'+identity([arm, item['key']])+'.json')
                if result_path.exists():
                    result = verified(read(result_path))
                    if result['study_id'] != identity(study):
                        raise ValueError('Report result study mismatch.')
                    completed += 1
                    inboxes = [call[family] for trace in result['trace'] for call in trace['calls'] for family in ('spatial', 'temporal')]
                    inboxes.append(result['aggregation'])
                    messages += sum(len(inbox) for inbox in inboxes)
                    peer_bytes += sum(len(peer['output'].encode()) for inbox in inboxes for peer in inbox)
                if score_path.exists():
                    scored = verified(read(score_path))
                    if not result_path.exists() or scored['result_sha256'] != identity(result) or scored['study_id'] != identity(study):
                        raise ValueError('Report score binding mismatch.')
                    scores.append(scored['correct'])
                    invalid += scored['invalid']
            rows[f'{arm}/{name}'] = dict(planned=len(items), completed=completed, scored=len(scores),
                                        correct=sum(scores), invalid=invalid, missing=len(items)-completed, unscored=completed-len(scores),
                                        delivered_messages_including_aggregation=messages, delivered_peer_utf8_bytes=peer_bytes,
                                        accounting=book.summary(arm=arm, benchmark=name)['evaluation'],
                                        accuracy=sum(scores)/len(scores) if scores else None,
                                        accuracy_bounds=[sum(scores)/len(items), (sum(scores)+len(items)-len(scores))/len(items)] if items else None)
    accounting = book.summary()
    paired = {}
    for name in (BENCHMARKS if set(config.evaluation_arms) == {'pruned', 'dense'} else ()):
        outcomes = Counter()
        for item in [i for i in public if i['benchmark'] == name]:
            paths = [root/('score_'+identity([arm, item['key']])+'.json') for arm in ('pruned', 'dense')]
            if all(p.exists() for p in paths):
                left, right = [verified(read(p))['correct'] for p in paths]
                outcomes['both_correct' if left and right else 'pruned_only' if left else 'dense_only' if right else 'both_wrong'] += 1
        paired[name] = dict(outcomes)
    arms = {arm: book.summary(arm=arm)['evaluation'] for arm in config.evaluation_arms}
    optimizer = {}
    for name in BENCHMARKS:
        if (root/f'learned_{name}.json').exists():
            value = learned(root, name, study, simulated)
            optimizer[name] = {key: value[key] for key in
                               ('elapsed_seconds', 'optimizer_wall_seconds', 'optimizer_cpu_seconds')}
    comparison = None
    if config.study_purpose == 'pruning_ablation' and not simulated and all(row['scored'] == row['planned'] for row in rows.values()) and not any(part['unknown_usage'] for part in accounting.values()):
        saving = arms['dense']['known_nano_usd']-arms['pruned']['known_nano_usd']
        setup = accounting['setup']['known_nano_usd']
        comparison = dict(evaluation_saving_nano_usd=saving, setup_inclusive_saving_nano_usd=saving-setup,
                          break_even_questions=setup/(saving/len(public)) if saving > 0 and public else None)
    return dict(study_id=identity(study), profile=config.profile, simulated=simulated, benchmarks=rows, paired_outcomes=paired,
                study_purpose=config.study_purpose, evaluation_arms=config.evaluation_arms,
                accounting=accounting, cost_comparison=comparison,
                setup_timing_by_benchmark=optimizer,
                setup_by_benchmark={name: book.summary(benchmark=name)['setup'] for name in BENCHMARKS}, evaluation_by_arm=arms, total_known_nano_usd=sum(x['known_nano_usd'] for x in accounting.values()),
                total_held_nano_usd=sum(x['held_nano_usd'] for x in accounting.values()),
                note='Fixture usage and cost are synthetic estimates, not provider charges. No pooled accuracy; setup and evaluation are separate.')


def recover(root, call_ids):
    """Explicitly permit selected uncommitted retries, preserving all earlier charges."""
    root = Path(root)
    with writer(root):
        plan, config, _, _ = load(root)
        lines = (root/'calls.jsonl').read_text().splitlines()
        simulated = verified(json.loads(lines[0]))['simulated']
        book = ledger(root, plan, config, simulated)
        if not call_ids or len(call_ids) != len(set(call_ids)) or any(key not in book.calls or book.calls[key]['response'] for key in call_ids):
            raise ValueError('Specify unique exact failed/ambiguous call IDs only.')
        for key in call_ids:
            book.restart(key)
        return book.summary()
