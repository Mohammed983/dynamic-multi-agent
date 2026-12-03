"""Explicit, phase-separated training launch, deterministic replay and export.

Preparation never constructs a provider. Receipts authorize only this training
plan, not evaluation, and retain conservative dollar and physical-call ceilings.
"""
from datetime import datetime, timedelta, timezone
from importlib import metadata
import os
from pathlib import Path
import platform
import shutil

from ...arithmetic_data import object_hash
from ...experiment_plan import code_digest
from ...paired_execution import publish, read_json, writer
from ...reasoning_modes import _cohort
from ...single_agent_poc import money
from ...openai_client import MODEL
from . import CONTROLLED, checkpoint, training
from .embeddings import Encoder, inventory
from .journal import Journal
from .official_graph import build_model
from .policy import Policy
from .study import COHORT_FILES, COHORT_SHA256, sha
from .tools import PublicTools, source_hash
from .upstream import Source


def environment():
    """Bind the resolved local runtime, including transitive embedding packages."""
    import torch
    import numpy
    packages = {d.metadata['Name']: d.version for d in metadata.distributions() if d.metadata['Name']}
    return dict(python=platform.python_version(), torch=torch.__version__, numpy=numpy.__version__,
                embedding_packages=dict(sorted(packages.items())), device='cpu')


def evaluator_hash():
    from ...code_evaluator import evaluator_source_hash
    return object_hash(dict(launcher=sha(__file__), evaluator=evaluator_source_hash()))


def prepare(training_plan, cohort, upstream, embeddings, embedding_revision, output, *,
            tool_context, tool_image, budget_usd, initial_seed=None, initial_checkpoint=None,
            iterations=10, batch_size=4, learning_rate=.1, policy=None,
            humaneval_prepared=Path('data/prepared/humaneval_v2')):
    import math
    import torch
    policy = policy or Policy()
    if policy.track != CONTROLLED or not policy.optimized_spatial:
        raise ValueError('Training launch requires the controlled optimized-spatial policy.')
    if any(type(x) is not int or x < 1 for x in (iterations, batch_size)) or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError('Positive iterations, batch size and finite learning rate required.')
    if (initial_seed is None) == (initial_checkpoint is None):
        raise ValueError('Select exactly one initial seed or initial checkpoint.')
    if sha(Path(cohort)/'manifest.json') != COHORT_SHA256:
        raise ValueError('Use the original frozen cohort for exclusions and generation settings.')
    original, held, _ = _cohort(cohort)
    manifest, rows = training.check(training_plan)
    training.validate_training(rows, held)
    generation = {k: original['config'][k] for k in ('model', 'max_output_tokens', 'temperature', 'timeout',
                                                  'minimum_request_interval_seconds', 'pricing')}
    if any(generation[k] != v for k, v in dict(model=MODEL, max_output_tokens=2048, temperature=1,
                                               timeout=60, minimum_request_interval_seconds=5).items()):
        raise ValueError('Original controlled generation settings differ.')
    embedding = dict(model='sentence-transformers/all-MiniLM-L6-v2', revision=embedding_revision,
                     files=inventory(embeddings))
    encoder = Encoder(embeddings, embedding_revision, embedding['files'])
    encoder.encode('G-Designer local-only deployment verification')
    source = Source(upstream)
    files = source.audit()
    PublicTools(tool_context, tool_image)
    from ...code_evaluator import evaluator_source_hash, preflight
    evaluator = original['evaluator']
    reward_assets = {}
    if any(r['benchmark'] == 'humaneval' for r in rows):
        from ...humaneval_data import check_preparation, evaluator_tasks
        check_preparation(humaneval_prepared)
        tasks = evaluator_tasks(Path(humaneval_prepared), 'train')
        if any(r['reference'] not in tasks for r in rows):
            raise ValueError('Training HumanEval tasks must belong to the active v2 train split.')
        preflight(evaluator)
        reward_assets = {str(p.resolve()): sha(p) for p in Path(humaneval_prepared).rglob('*') if p.is_file()}
    if initial_checkpoint is not None:
        model, artifact, state = checkpoint.load(initial_checkpoint)
        initial_rng = state['rng']
        provenance = artifact['provenance']
        if (provenance['policy'] != policy.identity() or provenance['embedding'] != embedding or
                provenance['source_files'] != files or
                not set(provenance['training_keys']) <= set(manifest['training_keys']) or
                not set(provenance['training_question_hashes']) <= set(manifest['training_question_hashes'])):
            raise ValueError('Initial checkpoint assets/policy/membership differ from this training plan.')
        initialization = dict(checkpoint_id=artifact['checkpoint_id'], optimizer='fresh Adam for this launch')
    else:
        if type(initial_seed) is not int or not 0 <= initial_seed < 2**32:
            raise ValueError('Initial seed must be an unsigned 32-bit integer.')
        with torch.random.fork_rng():
            torch.manual_seed(initial_seed)
            model = build_model()
            initial_rng = torch.get_rng_state()
        initialization = dict(seed=initial_seed)
    calls = iterations*batch_size*(policy.agents*policy.rounds+1)
    pricing = generation['pricing']
    bound = calls*((128000-2048)*pricing['input_nano_usd_per_token']+2048*pricing['output_nano_usd_per_token'])
    budget = money(budget_usd)
    if budget < bound:
        raise ValueError('Training budget is below the conservative phase bound.')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    shutil.copytree(training_plan, output/'selection')
    (output/'cohort').mkdir()
    for name in COHORT_FILES:
        shutil.copyfile(Path(cohort)/name, output/'cohort'/name)
    torch.save(dict(model=model.state_dict(), rng=initial_rng), output/'initial.pt')
    plan = dict(schema=1, phase='training', host_source_sha256=code_digest(),
                training_plan_id=manifest['training_plan_id'], policy=policy.identity(),
                upstream_path=str(Path(upstream).resolve()), source_files=files,
                embedding_path=str(Path(embeddings).resolve()), embedding=embedding,
                tool_context=tool_context, tool_image=tool_image, tool_source_sha256=source_hash(),
                generation=generation, iterations=iterations, batch_size=batch_size, learning_rate=learning_rate,
                initialization=initialization, initial_sha256=sha(output/'initial.pt'),
                maximum_calls=calls, budget_nano_usd=budget, conservative_cost_nano_usd=bound,
                environment=environment(), reward_evaluator_sha256=evaluator_hash(),
                evaluator=evaluator, evaluator_source_sha256=evaluator_source_hash(),
                humaneval_prepared=str(Path(humaneval_prepared).resolve()), reward_assets=reward_assets,
                cohort_files={n: sha(output/'cohort'/n) for n in COHORT_FILES})
    plan['plan_id'] = object_hash(plan)
    publish(output/'manifest.json', plan)
    return plan


def check(path):
    path = Path(path)
    plan = read_json(path/'manifest.json')
    if (plan.get('schema') != 1 or plan.get('phase') != 'training' or
            object_hash({k:v for k,v in plan.items() if k != 'plan_id'}) != plan.get('plan_id') or
            plan['host_source_sha256'] != code_digest() or sha(path/'initial.pt') != plan['initial_sha256']):
        raise ValueError('Training launch/source/initial state identity changed.')
    manifest, rows = training.check(path/'selection')
    if manifest['training_plan_id'] != plan['training_plan_id']:
        raise ValueError('Training selection changed.')
    for name, digest in plan['cohort_files'].items():
        if sha(path/'cohort'/name) != digest:
            raise ValueError('Training exclusions changed.')
    if plan['cohort_files']['manifest.json'] != COHORT_SHA256:
        raise ValueError('Training launch must bind the original frozen cohort.')
    _, held, _ = _cohort(path/'cohort')
    training.validate_training(rows, held)
    if (Source(plan['upstream_path']).audit() != plan['source_files'] or
            inventory(plan['embedding_path']) != plan['embedding']['files'] or
            source_hash() != plan['tool_source_sha256'] or environment() != plan['environment'] or
            evaluator_hash() != plan['reward_evaluator_sha256']):
        raise ValueError('Training source, encoder, tool, evaluator or environment changed.')
    for name, digest in plan['reward_assets'].items():
        if sha(name) != digest:
            raise ValueError('Training reward assets changed.')
    return plan, rows, held


def authorize(path, output, *, funding_confirmed=False, model_access_confirmed=False, rates_confirmed=False):
    plan, _, _ = check(path)
    if not all((funding_confirmed, model_access_confirmed, rates_confirmed)):
        raise ValueError('Separate training funding, exact-model access and frozen rates confirmation required.')
    if not str(output).endswith('_approval.json'):
        raise ValueError('Use an ignored local filename ending in _approval.json.')
    receipt = dict(plan_id=plan['plan_id'], phase='training', funding_confirmed=True,
                   model_access_confirmed=True, rates_confirmed=True, maximum_calls=plan['maximum_calls'],
                   budget_nano_usd=plan['budget_nano_usd'],
                   expires=(datetime.now(timezone.utc)+timedelta(hours=24)).isoformat())
    publish(output, receipt)
    return receipt


def validate_receipt(plan, receipt):
    if (receipt.get('phase') != 'training' or receipt.get('plan_id') != plan['plan_id'] or
            any(receipt.get(k) is not True for k in ('funding_confirmed', 'model_access_confirmed', 'rates_confirmed')) or
            receipt.get('maximum_calls') != plan['maximum_calls'] or
            receipt.get('budget_nano_usd') != plan['budget_nano_usd']):
        raise ValueError('Missing or incompatible training-only authorization.')
    expiry = datetime.fromisoformat(receipt['expires'])
    if expiry.tzinfo is None or expiry <= datetime.now(timezone.utc):
        raise ValueError('Training authorization expired or lacks a timezone.')
    return expiry


def reward_evaluator(plan, rows, journal):
    """References/tests exist only in this offline training reward boundary."""
    from ...evaluation import exact_match, extract_for_format, option_exact_match
    from ...code_support import parse_continuation
    evaluator, tasks = None, None
    if any(r['benchmark'] == 'humaneval' for r in rows):
        from ...code_evaluator import ContainerEvaluator
        from ...humaneval_data import evaluator_tasks
        evaluator = ContainerEvaluator(plan['evaluator'])
        tasks = evaluator_tasks(Path(plan['humaneval_prepared']), 'train')
    def reward(row, outcome):
        def assess():
            if outcome['invalid']:
                return dict(correct=False, invalid=True)
            if row['benchmark'] == 'humaneval':
                parsed = parse_continuation(row['question'], outcome['text'])
                value = evaluator.evaluate(tasks[row['reference']], parsed.continuation if parsed.extraction_status == 'extracted' else None)
                if value['passed'] is None:
                    raise RuntimeError('Training hidden evaluator infrastructure failed.')
                return dict(correct=value['passed'], evaluation=value)
            option = row['benchmark'] in {'mmlu', 'aqua_rat'}
            labels = 'ABCD' if row['benchmark'] == 'mmlu' else 'ABCDE'
            prediction = extract_for_format(outcome['text'], 'option' if option else 'numeric', option_labels=labels)
            correct = option_exact_match(prediction, row['reference'], option_labels=labels) if option else exact_match(prediction, row['reference'])
            return dict(correct=correct, prediction=prediction)
        result = journal.memo(outcome['key']+'/reward-evaluation', dict(row=row, outcome=outcome), assess,
                              phase='training', operation='tool' if row['benchmark'] == 'humaneval' else 'artifact')
        return int(result['correct'])
    return reward


def run(path, root, *, authorization_file=None, resume=False):
    import torch
    plan, rows, held = check(path)
    if authorization_file is None:
        raise ValueError('Training-only authorization required before provider construction.')
    deadline = validate_receipt(plan, read_json(authorization_file))
    root = Path(root)
    if root.exists() and not resume:
        raise ValueError('Existing training run requires explicit resume.')
    with writer(root):
        if not (root/'plan').exists():
            shutil.copytree(path, root/'plan')
        elif read_json(root/'plan/manifest.json') != plan:
            raise ValueError('Run belongs to a different training launch.')
        # Always replay from immutable initial state, including accepted updates.
        # This reconstructs Adam/RNG state without retrying any physical attempt.
        journal = Journal(root, plan['plan_id'], budget=plan['budget_nano_usd'], pricing=plan['generation']['pricing'],
                          max_calls=plan['maximum_calls'], max_output_tokens=plan['generation']['max_output_tokens'],
                          minimum_interval=plan['generation']['minimum_request_interval_seconds'])
        journal.deadline = deadline
        if not (root/'checkpoint').exists() and (root/'checkpoint.pending').exists():
            pending = checkpoint.inspect(root/'checkpoint.pending')
            if sha(journal.path) != pending['provenance']['training_ledger_sha256']:
                raise ValueError('Interrupted export differs from the training journal; retain it for inspection.')
            (root/'checkpoint.pending').rename(root/'checkpoint')
        if (root/'checkpoint').exists():
            artifact = checkpoint.inspect(root/'checkpoint')
            if sha(journal.path) != artifact['provenance']['training_ledger_sha256']:
                raise ValueError('Completed checkpoint and journal differ.')
            return dict(checkpoint_id=artifact['checkpoint_id'], accounting=journal.accounting(), completed=True)
        PublicTools(plan['tool_context'], plan['tool_image'])
        encoder = Encoder(plan['embedding_path'], plan['embedding']['revision'], plan['embedding']['files'])
        source = Source(plan['upstream_path'])
        reward = reward_evaluator(plan, rows, journal)  # Hidden evaluator preflight before provider.
        model = build_model()
        initial = torch.load(Path(path)/'initial.pt', map_location='cpu', weights_only=True)
        model.load_state_dict(initial['model'], strict=True)
        torch.set_rng_state(initial['rng'])
        if any(not torch.isfinite(p).all() for p in model.parameters()):
            raise ValueError('Nonfinite initial parameters; no provider initialized.')
        from ...openai_client import OpenAILLM
        backend = OpenAILLM(api_key=os.environ.get('OPENAI_API_KEY', ''),
                            **{k: plan['generation'][k] for k in ('model', 'temperature', 'max_output_tokens', 'timeout')})
        try:
            fitted = training.fit(Path(path)/'selection', held, Policy(**plan['policy']), source, model, encoder,
                                  journal, backend, reward, tools=PublicTools(plan['tool_context'], plan['tool_image']),
                                  **{k: plan[k] for k in ('iterations', 'batch_size', 'learning_rate')})
        finally:
            backend.close()
        # Publish a fully inspected export atomically; interrupted exports retain
        # their staging directory and never masquerade as completed checkpoints.
        staging = root/'checkpoint.pending'
        if staging.exists():
            raise ValueError('Interrupted checkpoint export retained; inspect checkpoint.pending before recovery.')
        training.export(staging, model, fitted, Path(path)/'selection', journal, Policy(**plan['policy']), source,
                        plan['embedding'], environment=plan['environment'],
                        reward_evaluator_sha256=plan['reward_evaluator_sha256'], tool_image=plan['tool_image'],
                        tool_source_sha256=plan['tool_source_sha256'])
        staging.rename(root/'checkpoint')
        artifact = checkpoint.inspect(root/'checkpoint')
        return dict(checkpoint_id=artifact['checkpoint_id'], accounting=journal.accounting(), completed=True)


def report(root):
    """Read-only training accounting, including interrupted/unknown dispatches."""
    root = Path(root)
    plan, _, _ = check(root/'plan')
    if not (root/'events.jsonl').is_file():
        raise ValueError('Training journal is missing.')
    journal = Journal(root, plan['plan_id'], budget=plan['budget_nano_usd'], pricing=plan['generation']['pricing'],
                      max_calls=plan['maximum_calls'], max_output_tokens=plan['generation']['max_output_tokens'],
                      minimum_interval=plan['generation']['minimum_request_interval_seconds'])
    artifact = checkpoint.inspect(root/'checkpoint') if (root/'checkpoint').exists() else None
    return dict(plan_id=plan['plan_id'], completed=artifact is not None,
                checkpoint_id=artifact['checkpoint_id'] if artifact else None,
                accounting=journal.accounting(), preparation_compute_cost_usd=None, training_compute_cost_usd=None,
                completed_updates=sum(k.startswith('training/update/') for k in journal.artifacts),
                maximum_calls=plan['maximum_calls'], budget_nano_usd=plan['budget_nano_usd'])


def retry_tool(root, key):
    """Authorize only a failed local computation with identical recorded inputs."""
    root = Path(root)
    plan, _, _ = check(root/'plan')
    with writer(root):
        journal = Journal(root, plan['plan_id'], budget=plan['budget_nano_usd'], pricing=plan['generation']['pricing'],
                          max_calls=plan['maximum_calls'], max_output_tokens=plan['generation']['max_output_tokens'],
                          minimum_interval=plan['generation']['minimum_request_interval_seconds'])
        journal.allow_tool_retry(key)
    return dict(key=key, training_tool_retry_authorized=True, provider_retry_authorized=False)
