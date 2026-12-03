"""Offline plan building and partition audits; no inference clients or model downloads."""
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
from pathlib import Path
import random
import shutil

from ... import single_agent_poc as poc
from ...arithmetic_data import digest, object_hash, question_group
from ...benchmarks import AQUARAT, BenchmarkItem, partition_indices
from ...execution import read_rows
from ...experiment_plan import code_digest
from ...method_cohort import load_frozen_cohort, EXPECTED_MANIFEST
from . import PROFILE, UPSTREAM_COMMIT
from .artifacts import validate_embeddings, load_checkpoint
from .prompts import VERSION


ACTIVE_HUMANEVAL = poc.ROOT / 'data/prepared/humaneval_v2'
TRAINING_EXPOSURE_LOCK = poc.ROOT / 'configs/st_evo_training_exposure_v2.json'


def training_selection(cohort, benchmark, count=40, seed=42, development=8, *, internal_holdout=False):
    if benchmark not in poc.NAMES or type(count) is not int or not 4 <= count <= 80 or count % 4:
        raise ValueError('Training needs 4–80 questions, in batches of four, for a supported benchmark.')
    if type(development) is not int or development < 1 or type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError('Invalid training-internal holdout or seed.')
    return _select_training(_training_partitions(cohort, seed), benchmark, count, seed, development, internal_holdout)


def _training_partitions(cohort, seed):
    cfg = cohort['config']
    forbidden, pools, inventories = set(), {}, {}
    # Historical comparison exposure remains forbidden even where v2 moved a task to train.
    historical = Path(cfg['humaneval_prepared'])
    from ... import humaneval_data
    humaneval_data.check_preparation(historical)
    for split in ('validation', 'test'):
        forbidden.update(question_group(x.question) for x in humaneval_data.prepared_items(historical, split=split))
    inventories['historical_humaneval'] = digest(historical/'manifest.json')
    # Audit all validation/test partitions, not just the 282 selected questions.
    for name in poc.NAMES:
        if name in {'gsm8k', 'aqua_rat'}:
            native, sources = poc.native_source(cfg, name, fetch=False)
            inventories[name] = sources
            render = (lambda r: r['question']) if name == 'gsm8k' else (lambda r: AQUARAT.format_question(r['question'], r['options']))
            if name == 'gsm8k':
                indices = partition_indices(len(native['train']), 'train', 42, .2)
                validation = [native['train'][i] for i in partition_indices(len(native['train']), 'validation', 42, .2)]
            else:
                indices, validation = list(range(len(native['train']))), native['validation']
            forbidden.update(question_group(render(r)) for r in validation + native['test'])
            revision = cfg['gsm8k_revision' if name == 'gsm8k' else 'aqua_revision']
            pools[name] = [BenchmarkItem(f'{name}:{revision}:train:{i}', render(native['train'][i]),
                                        native['train'][i]['answer'] if name == 'gsm8k' else native['train'][i]['correct'].upper(),
                                        'train', dict(revision=revision, source_split='train', source_row=i)) for i in indices]
        else:
            from ... import arithmetic_data, humaneval_data, mmlu_data
            api = {'multi_arith': arithmetic_data, 'svamp': arithmetic_data, 'mmlu': mmlu_data, 'humaneval': humaneval_data}[name]
            root = Path(cfg['arithmetic_prepared' if name in {'multi_arith', 'svamp'} else f'{name}_prepared'])
            if name == 'humaneval':
                root = ACTIVE_HUMANEVAL
            api.check_preparation(root)
            inventories[name] = digest(root/'manifest.json')
            for split in ('validation', 'test'):
                forbidden.update(question_group(x.question) for x in api.prepared_items(root, name, split, None, seed, checked=True))
            if name == 'mmlu':
                forbidden.update(question_group(x['question']) for x in read_rows(root/'mmlu_reserved_dev_questions.jsonl'))
            pools[name] = api.prepared_items(root, name, 'train', None, seed, checked=True)
    # Dedupe across all training benchmarks as well; deterministic owner prevents cross-task reuse.
    owned = set(forbidden)
    eligible = {}
    for name in poc.NAMES:
        eligible[name] = []
        for item in sorted(pools[name], key=lambda x: x.item_id):
            group = question_group(item.question)
            if group not in owned:
                eligible[name].append(item)
                owned.add(group)
    return forbidden, eligible, inventories


def _select_training(partitions, benchmark, count, seed, development, internal_holdout):
    forbidden, eligible, inventories = partitions
    pool = list(eligible[benchmark])
    random.Random(seed).shuffle(pool)
    if len(pool) < count + development:
        raise ValueError('Too few eligible training items after full partition and holdout exclusions.')
    lock = json.loads(TRAINING_EXPOSURE_LOCK.read_text())
    if (lock['profile'] != PROFILE or lock['selection'] != dict(count=count, seed=seed, development=development)
            or lock['source_inventory'] != inventories or lock['forbidden_group_sha256'] != object_hash(sorted(forbidden))):
        raise ValueError('Training exposure lock/source/selection changed; prepare an explicitly versioned study.')
    holdout = pool[:development]
    retired = set(lock['retired_training_keys'][benchmark])
    chosen = [x for x in pool[development:] if f'{benchmark}/{x.item_id}' not in retired][:count]
    expected = lock['benchmarks'][benchmark]
    if (len(chosen) != count or [f'{benchmark}/{x.item_id}' for x in chosen] != expected['training_keys']
            or [f'{benchmark}/{x.item_id}' for x in holdout] != expected['internal_holdout_keys']):
        raise ValueError('Training exposure lock membership differs.')
    public, refs = [], {}
    for item in (holdout if internal_holdout else chosen):
        value = asdict(item)
        refs[f'{benchmark}/{item.item_id}'] = value.pop('reference')
        public.append(dict(key=f'{benchmark}/{item.item_id}', benchmark=benchmark, **value,
                           data_role='internal_holdout' if internal_holdout else 'training',
                           answer_format=poc.FORMATS[benchmark], option_labels='ABCD' if benchmark == 'mmlu' else 'ABCDE',
                           prompt_style=PROFILE))
    audit = dict(count=count, seed=seed, development=development, development_ids=[x.item_id for x in holdout],
                 forbidden_group_sha256=object_hash(sorted(forbidden)), eligible_count=len(pool),
                 source_inventory=inventories | {'training_exposure_lock_sha256': digest(TRAINING_EXPOSURE_LOCK)},
                 retired_training_keys=sorted(retired),
                 training_ids=[x.item_id for x in chosen],
                 training_groups_sha256=object_hash(sorted(question_group(x.question) for x in chosen)),
                 holdout_groups_sha256=object_hash(sorted(question_group(x.question) for x in holdout)),
                 policy='active_v2_fixed_internal_holdout_skip_all_attempted_v1_training_v3')
    return public, refs, audit


def embedding_items(cohort, original, count=40, seed=42, development=8):
    """Audit full source partitions once for the shared embedding inventory."""
    if type(count) is not int or not 4 <= count <= 80 or count % 4 or type(development) is not int or development < 1:
        raise ValueError('Invalid training/holdout sizes.')
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError('Invalid selection seed.')
    partitions = _training_partitions(cohort, seed)
    items = list(original)
    for name in poc.NAMES:
        for holdout in (False, True):
            selected, _, _ = _select_training(partitions, name, count, seed, development, holdout)
            items.extend(selected)
    return items


def configuration(cohort, budget_usd, rate_policy=None):
    cfg = cohort['config']
    return dict(model=cfg['model'], temperature=1., max_output_tokens=2048, timeout=60,
                minimum_request_interval_seconds=(.12 if rate_policy else 5.), context_token_limit=128000,
                budget_nano_usd=poc.money(budget_usd), pricing=cfg['pricing'])


def verify_training_checkpoint(payload, cohort, name, encoder, *, partitions=None):
    provenance = payload['provenance']
    training, refs, audit = (training_selection(cohort, name, **provenance['selection']) if partitions is None else
                             _select_training(partitions, name, **provenance['selection'], internal_holdout=False))
    manifest = provenance['training_manifest']
    def json_digest(value):
        return hashlib.sha256((json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False)+'\n').encode()).hexdigest()
    if (provenance['cohort_manifest_sha256'] != EXPECTED_MANIFEST or provenance['encoder_identity'] != encoder or
            provenance['training_keys'] != [i['key'] for i in training] or provenance['audit'] != audit or
            payload['updates'] != len(training)//4 or
            manifest['plan_id'] != provenance['training_plan_id'] or
            object_hash({k: v for k, v in manifest.items() if k != 'plan_id'}) != manifest['plan_id'] or
            manifest['profile'] != PROFILE or manifest['upstream_commit'] != UPSTREAM_COMMIT or
            manifest['prompt_version'] != VERSION or manifest['phase'] != 'training' or manifest['benchmark'] != name or
            manifest['selection'] != provenance['selection'] or manifest['audit'] != audit or
            manifest['encoder_identity'] != encoder or
            manifest['config'] != configuration(cohort, poc.dollars(manifest['config']['budget_nano_usd'])) or
            manifest['files']['items.json'] != json_digest(training) or
            manifest['files']['references.json'] != json_digest(refs)):
        raise ValueError('Checkpoint training partition/encoder provenance mismatch.')


def prepare(cohort_path, embeddings, output, *, budget_usd, benchmark=None, checkpoints=None,
            count=40, seed=42, development=8, recovery_call_allowance=0, holdout_checkpoint=None, rate_state_path=None):
    if (type(seed) is not int or not 0 <= seed < 2**32 or type(recovery_call_allowance) is not int
            or not 0 <= recovery_call_allowance <= 1000):
        raise ValueError('Invalid seed or physical recovery allowance.')
    cohort, original, original_refs = load_frozen_cohort(cohort_path)
    if holdout_checkpoint is not None:
        if not benchmark:
            raise ValueError('Internal holdout requires an explicit benchmark checkpoint.')
        _, _, payload = load_checkpoint(holdout_checkpoint, benchmark=benchmark)
        selection = payload['provenance']['selection']
        count, seed, development = (selection[k] for k in ('count', 'seed', 'development'))
        items, refs, audit = training_selection(cohort, benchmark, count, seed, development, internal_holdout=True)
        phase, smoke, bindings = 'internal_holdout', [], {}
        checkpoints = {benchmark: holdout_checkpoint}
    elif benchmark:
        items, refs, audit = training_selection(cohort, benchmark, count, seed, development)
        phase, smoke, bindings = 'training', [x['key'] for x in items], {}
    else:
        items, refs, audit = original, original_refs, None
        phase, smoke, bindings = 'evaluation', cohort['smoke_keys'], {}
        if checkpoints is None or set(checkpoints) != set(poc.NAMES):
            raise ValueError('Evaluation needs one trained checkpoint for each of the six benchmarks.')
    rate_policy = None
    if rate_state_path is not None:
        if phase == "training":
            raise ValueError("New rate policy is for fresh holdout/evaluation plans only.")
        from .rate_gate import policy
        rate_policy = policy(rate_state_path)
    training_accounting = {}
    embedding = validate_embeddings(json.loads(Path(embeddings).read_text()), items)
    encoder = object_hash({k: embedding[k] for k in ('model', 'revision', 'model_files')})
    if phase in {'evaluation', 'internal_holdout'}:
        for name, path in checkpoints.items():
            _, _, payload = load_checkpoint(path, benchmark=name)
            # Rebuild exact training membership from frozen sources; self-declared keys are insufficient.
            verify_training_checkpoint(payload, cohort, name, encoder)
            bindings[name] = digest(Path(path))
            training_accounting[name] = payload['provenance']['training_accounting']
    output = Path(output)
    if output.exists():
        raise ValueError('Plan destination exists; never replace historical plans.')
    output.mkdir(parents=True)
    poc.write_json(output/'items.json', items)
    poc.write_json(output/'references.json', refs)
    shutil.copyfile(embeddings, output/'embeddings.json')
    if phase in {'evaluation', 'internal_holdout'}:
        (output/'checkpoints').mkdir()
        for name, path in checkpoints.items():
            shutil.copyfile(path, output/'checkpoints'/f'{name}.pt')
    for filename in ('manifest.json', 'questions.jsonl', 'references.jsonl', 'prompts.jsonl'):
        (output/'cohort').mkdir(exist_ok=True)
        shutil.copyfile(Path(cohort_path)/filename, output/'cohort'/filename)
    files = {str(p.relative_to(output)): digest(p) for p in sorted(output.rglob('*')) if p.is_file()}
    manifest = dict(schema_version=1, profile=PROFILE, upstream_commit=UPSTREAM_COMMIT, phase=phase,
                    benchmark=benchmark, files=files, config=configuration(cohort, budget_usd, rate_policy),
                    smoke_keys=smoke, selected_count=len(items), nominal_calls=len(items)*13,
                    recovery_call_allowance=recovery_call_allowance,
                    source_sha256=code_digest(), prompt_version=VERSION, seed=seed, rounds=3,
                    encoder_identity=encoder, audit=audit, checkpoint_hashes=bindings,
                    training_accounting=training_accounting,
                    selection=dict(count=count, seed=seed, development=development) if benchmark else None,
                    evaluator=cohort['evaluator'], evaluator_source_sha256=cohort['evaluator_source_sha256'],
                    humaneval_prepared=str(ACTIVE_HUMANEVAL) if phase != 'evaluation' else cohort['config']['humaneval_prepared'],
                    versions={p: importlib.metadata.version(p) for p in ('torch', 'numpy', 'openai')})
    if rate_policy is not None:
        manifest['execution_rate_policy'] = rate_policy
        manifest['versions']['tiktoken'] = importlib.metadata.version('tiktoken')
    manifest['plan_id'] = object_hash(manifest)
    poc.write_json(output/'manifest.json', manifest)
    return summary(manifest)


def check(path, *, current=True):
    root = Path(path)
    plan = json.loads((root/'manifest.json').read_text())
    if (plan.get('schema_version') != 1 or plan.get('profile') != PROFILE or
            plan.get('upstream_commit') != UPSTREAM_COMMIT or plan.get('prompt_version') != VERSION or
            object_hash({k: v for k, v in plan.items() if k != 'plan_id'}) != plan.get('plan_id')):
        raise ValueError('Invalid or incompatible ST-EVO plan.')
    for file, checksum in plan['files'].items():
        if Path(file).is_absolute() or '..' in Path(file).parts or digest(root/file) != checksum:
            raise ValueError('ST-EVO plan file hash mismatch.')
    required = {'items.json', 'references.json', 'embeddings.json'} | {
        'cohort/'+name for name in ('manifest.json', 'questions.jsonl', 'references.jsonl', 'prompts.jsonl')}
    if plan['phase'] in {'evaluation', 'internal_holdout'}:
        required |= {f'checkpoints/{name}.pt' for name in (poc.NAMES if plan['phase'] == 'evaluation' else [plan['benchmark']])}
    if set(plan['files']) != required:
        raise ValueError('Incomplete ST-EVO artifact inventory.')
    cohort, original, original_refs = load_frozen_cohort(root/'cohort', verify_sources=current)
    items, refs, embedding = [json.loads((root/f).read_text()) for f in ('items.json', 'references.json', 'embeddings.json')]
    if (plan['config'] != configuration(cohort, poc.dollars(plan['config']['budget_nano_usd']), plan.get('execution_rate_policy')) or
            type(plan['seed']) is not int or not 0 <= plan['seed'] < 2**32 or plan['rounds'] != 3 or
            type(plan['recovery_call_allowance']) is not int or not 0 <= plan['recovery_call_allowance'] <= 1000 or
            plan['nominal_calls'] != len(items)*13 or
            plan['encoder_identity'] != object_hash({k: embedding[k] for k in ('model', 'revision', 'model_files')})):
        raise ValueError('ST-EVO frozen profile/configuration changed.')
    if plan.get('execution_rate_policy') is not None:
        from .rate_gate import validate_policy
        validate_policy(plan['execution_rate_policy'])
        if plan['phase'] == 'training':
            raise ValueError('Historical training pacing must be preserved.')
    if current:
        if plan['source_sha256'] != code_digest() or plan['versions'] != {p: importlib.metadata.version(p) for p in plan['versions']}:
            raise ValueError('Source/dependencies changed; prepare a fresh plan without editing old hashes.')
    if plan['phase'] == 'evaluation':
        if (items != original or refs != original_refs or plan['smoke_keys'] != cohort['smoke_keys']
                or plan['humaneval_prepared'] != cohort['config']['humaneval_prepared']):
            raise ValueError('Evaluation cohort changed.')
        for name in poc.NAMES:
            file = f'checkpoints/{name}.pt'
            if plan['checkpoint_hashes'].get(name) != plan['files'][file]:
                raise ValueError('Checkpoint file/manifest binding differs.')
            if current:
                _, _, payload = load_checkpoint(root/file, benchmark=name)
                verify_training_checkpoint(payload, cohort, name, plan['encoder_identity'])
                if plan['training_accounting'].get(name) != payload['provenance']['training_accounting']:
                    raise ValueError('Checkpoint training accounting binding differs.')
    elif plan['phase'] == 'internal_holdout':
        name = plan['benchmark']
        file = f'checkpoints/{name}.pt'
        if (plan['checkpoint_hashes'] != {name: plan['files'][file]} or plan['smoke_keys']
                or Path(plan['humaneval_prepared']).resolve() != ACTIVE_HUMANEVAL.resolve()):
            raise ValueError('Internal holdout checkpoint/data binding differs.')
        if current:
            _, _, payload = load_checkpoint(root/file, benchmark=name)
            verify_training_checkpoint(payload, cohort, name, plan['encoder_identity'])
            expected, targets, audit = training_selection(cohort, name, **plan['selection'], internal_holdout=True)
            if (items != expected or refs != targets or audit != plan['audit']
                    or payload['provenance']['selection'] != plan['selection']
                    or plan['training_accounting'].get(name) != payload['provenance']['training_accounting']):
                raise ValueError('Internal holdout membership/provenance changed.')
    elif plan['phase'] == 'training':
        if current:
            expected, targets, audit = training_selection(cohort, plan['benchmark'], **plan['selection'])
            if items != expected or refs != targets or audit != plan['audit']:
                raise ValueError('Training partition selection changed.')
        if Path(plan['humaneval_prepared']).resolve() != ACTIVE_HUMANEVAL.resolve():
            raise ValueError('Active HumanEval training preparation changed.')
        if any(i['split'] != 'train' for i in items):
            raise ValueError('Training plan contains a non-training item.')
    else:
        raise ValueError('Unsupported ST-EVO phase.')
    validate_embeddings(embedding, items)
    if len(items) != plan['selected_count'] or len({i['key'] for i in items}) != len(items) or set(refs) != {i['key'] for i in items}:
        raise ValueError('Invalid ST-EVO item/reference binding.')
    return plan, items, refs, embedding


def summary(plan):
    cfg = plan['config']
    worst = ((cfg['context_token_limit']-cfg['max_output_tokens'])*cfg['pricing']['input_nano_usd_per_token'] +
             cfg['max_output_tokens']*cfg['pricing']['output_nano_usd_per_token'])
    return dict(plan_id=plan['plan_id'], phase=plan['phase'], questions=plan['selected_count'],
                nominal_calls=plan['nominal_calls'], smoke_calls=len(plan['smoke_keys'])*13,
                recovery_call_allowance=plan['recovery_call_allowance'],
                conservative_complete_cost_bound_usd=poc.dollars((plan['nominal_calls']+plan['recovery_call_allowance'])*worst),
                budget_usd=poc.dollars(plan['config']['budget_nano_usd']), live_calls_authorized=False,
                profile=PROFILE, faithful_paper_reproduction=False)
