"""Official-code policy gradient utilities; never trains during evaluation."""
import hashlib
from pathlib import Path

from ...arithmetic_data import object_hash
from ...paired_execution import publish, read_json, read_rows


def question_hash(text):
    from ...arithmetic_data import question_group
    return question_group(text)


def validate_training(rows, cohort):
    """Require disjoint public questions and IDs before any reward rollouts."""
    held_ids = {r['key'] for r in cohort}
    held_text = {question_hash(r['question']) for r in cohort}
    seen, hashes = set(), set()
    if not rows:
        raise ValueError('Empty training manifest.')
    for row in rows:
        if set(row) != {'key', 'question', 'benchmark', 'split', 'reference'} or row['split'] != 'train':
            raise ValueError('Training requires explicit train membership and separate reward references.')
        from .policy import BENCHMARKS
        if row['benchmark'] not in BENCHMARKS or not isinstance(row['question'], str) or not row['question'].strip():
            raise ValueError('Invalid training task.')
        h = question_hash(row['question'])
        if row['key'] in held_ids or h in held_text:
            raise ValueError('Training/evaluation leakage detected.')
        if row['key'] in seen or h in hashes:
            raise ValueError('Duplicate training membership.')
        seen.add(row['key'])
        hashes.add(h)
    return sorted(seen), sorted(hashes)


def prepare(cohort_path, output, benchmark, *, count=40, seed=42):
    """Select only local pinned train pools. No implicit data/model fetching."""
    from ... import single_agent_poc as poc
    from ...benchmarks import BenchmarkItem, AQUARAT, partition_indices
    from ...experiment_plan import preparation_api, code_digest
    from .study import COHORT_SHA256, sha
    from .policy import BENCHMARKS
    if benchmark not in BENCHMARKS or count not in (40, 80) or type(seed) is not int:
        raise ValueError('Choose a supported benchmark, 40/80 unique training questions and integer seed.')
    if sha(Path(cohort_path)/'manifest.json') != COHORT_SHA256:
        raise ValueError('Training exclusion requires the exact frozen cohort.')
    cohort, held, refs, _ = poc.check_plan(cohort_path, current=False)
    cfg = cohort['config']
    sources = {}
    if benchmark in {'gsm8k', 'aqua_rat'}:
        native, sources = poc.native_source(cfg, benchmark, fetch=False)
        train = native['train']
        indices = (partition_indices(len(train), 'train', 42, .2) if benchmark == 'gsm8k' else range(len(train)))
        def text(r):
            return r['question'] if benchmark == 'gsm8k' else AQUARAT.format_question(r['question'], r['options'])
        excluded = {question_hash(text(r)) for r in native['test']}
        if benchmark == 'gsm8k':
            excluded.update(question_hash(text(train[i])) for i in partition_indices(len(train), 'validation', 42, .2))
        else:
            excluded.update(question_hash(text(r)) for r in native['validation'])
        revision = cfg['gsm8k_revision' if benchmark == 'gsm8k' else 'aqua_revision']
        pool = [BenchmarkItem(f'{benchmark}:{revision}:train:{i}', text(train[i]),
                              train[i]['answer'] if benchmark == 'gsm8k' else train[i]['correct'], 'train')
                for i in indices if question_hash(text(train[i])) not in excluded]
    else:
        prepared = (Path('data/prepared/humaneval_v2') if benchmark == 'humaneval' else
                    Path(cfg['arithmetic_prepared' if benchmark in {'multi_arith','svamp'} else benchmark+'_prepared']))
        api = preparation_api(benchmark)
        api.check_preparation(prepared)
        pool = api.prepared_items(prepared, benchmark, 'train', None, seed)
        # Bind every preparation file, including train/test membership audits.
        sources = {str(p.resolve()): sha(p) for p in prepared.rglob('*') if p.is_file()}
    held_hashes = {question_hash(r['question']) for r in held}
    pool = [r for r in pool if question_hash(r.question) not in held_hashes]
    selected = poc._choose(pool, count, seed)
    if len(selected) != count:
        raise ValueError('Insufficient unique eligible training queries; do not duplicate tasks.')
    rows = [dict(key=f'{benchmark}/{r.item_id}', benchmark=benchmark, question=r.question,
                 reference=r.reference, split='train') for r in selected]
    keys, hashes = validate_training(rows, held)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    with (output/'rows.jsonl').open('x') as f:
        for row in rows:
            f.write(__import__('json').dumps(row, ensure_ascii=False)+'\n')
    manifest = dict(schema=1, benchmark=benchmark, count=count, seed=seed, sources=sources,
                    cohort_sha256=COHORT_SHA256, host_source_sha256=code_digest(),
                    rows_sha256=sha(output/'rows.jsonl'), training_keys=keys, training_question_hashes=hashes)
    manifest['training_plan_id'] = object_hash(manifest)
    publish(output/'manifest.json', manifest)
    return manifest | dict(provider_calls_made=0)


def check(path):
    from ...experiment_plan import code_digest
    from .study import sha, COHORT_SHA256
    root = Path(path)
    manifest = read_json(root/'manifest.json')
    if (manifest['schema'] != 1 or manifest['cohort_sha256'] != COHORT_SHA256 or
            object_hash({k:v for k,v in manifest.items() if k != 'training_plan_id'}) != manifest['training_plan_id'] or
            manifest['rows_sha256'] != sha(root/'rows.jsonl') or manifest['host_source_sha256'] != code_digest()):
        raise ValueError('Training plan/source identity changed.')
    for path, digest in manifest['sources'].items():
        if sha(path) != digest:
            raise ValueError('Training source bytes changed.')
    rows = read_rows(root/'rows.jsonl')
    keys, hashes = validate_training(rows, [])
    if len(rows) != manifest['count'] or keys != manifest['training_keys'] or hashes != manifest['training_question_hashes']:
        raise ValueError('Training membership changed.')
    return manifest, rows


def optimizer(model, learning_rate=0.1):
    import torch
    if not 0 < learning_rate < float('inf'):
        raise ValueError('Invalid learning rate.')
    return torch.optim.Adam(model.gcn.parameters(), lr=learning_rate)


def step(model, opt, log_probabilities, rewards):
    """One real REINFORCE update, with the released GCN-only optimizer group.

    Rollouts/rewards must come from training data. No fake labels or fitting is
    performed by prepare/check or by the verification tests.
    """
    import torch
    if not model.training or not model.gcn.training:
        raise ValueError('Training step requires explicit training mode.')
    if not log_probabilities or len(log_probabilities) != len(rewards):
        raise ValueError('Aligned rollout log probabilities and rewards are required.')
    if any(type(r) not in (int, float, bool) or r not in (0, 1) for r in rewards):
        raise ValueError('Released-code rewards are binary correctness.')
    ids = {id(p) for group in opt.param_groups for p in group['params']}
    if ids != {id(p) for p in model.gcn.parameters()}:
        raise ValueError('Optimizer parameter group differs from the official code.')
    loss = torch.stack([-p*r for p, r in zip(log_probabilities, rewards)]).mean()
    if not torch.isfinite(loss):
        raise ValueError('Nonfinite training loss.')
    model.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    return float(loss.detach())


def fit(training_plan, cohort, policy, source, model, encoder, journal, backend, reward,
        *, tools=None, iterations=10, batch_size=4, learning_rate=.1):
    """Explicit training engine for a separately authorized caller/phase ledger.

    No provider is created here. `reward` is the isolated training-only evaluator.
    Recovery replays committed generations from the identical initial state and
    deterministic per-iteration dropout/sampling. It never trains on evaluation.
    """
    import torch
    from .executor import execute
    from .official_graph import role_edges, sample_graphs
    from .prompts import Prompts
    manifest, rows = check(training_plan)
    validate_training(rows, cohort)
    if any(type(x) is not int or x < 1 for x in (iterations, batch_size)):
        raise ValueError('Positive training iterations and batch size required.')
    if not policy.optimized_spatial:
        raise ValueError('The released GCN training objective requires optimized spatial edges.')
    initial = object_hash({k: hashlib.sha256(v.detach().cpu().numpy().tobytes()).hexdigest() for k,v in model.state_dict().items()})
    identity = dict(training_plan_id=manifest['training_plan_id'], initial_weights=initial,
                    policy=policy.identity(), iterations=iterations, batch_size=batch_size, learning_rate=learning_rate)
    journal.memo('training/setup', identity, lambda: identity, phase='training')
    opt = optimizer(model, learning_rate)
    model.train()
    results = []
    import numpy as np
    permutation = np.random.RandomState(manifest['seed']).permutation(len(rows))
    for iteration in range(iterations):
        probabilities, rewards = [], []
        with torch.random.fork_rng():
            torch.manual_seed(policy.graph_seed+iteration)
            for offset in range(batch_size):
                row = rows[int(permutation[(iteration*batch_size+offset) % len(rows)])]
                item = {k:row[k] for k in ('key','question','benchmark')}
                item['key'] += f'/training/{iteration}/{offset}'
                prompts = Prompts(source, item['benchmark'], policy)
                profiles = torch.stack([encoder.encode(prompts.data['ROLE_DESCRIPTION'][r]) for r in prompts.roles])
                logits = model(profiles, encoder.encode(item['question']), role_edges(prompts.roles, prompts.data['ROLE_CONNECTION']))
                graphs, logp = sample_graphs(logits, policy)
                graph = dict(logits=logits.detach().tolist(), rounds=graphs, log_probability=float(logp.detach()))
                outcome = execute(item, policy, source, model, encoder, journal, backend, tools=tools,
                                  phase='training', training_graph=graph)
                def assess():
                    value = reward(row, outcome)
                    if type(value) not in (bool, int) or value not in (0, 1):
                        raise ValueError('Training evaluator must return binary correctness.')
                    return int(value)
                value = journal.memo(item['key']+'/reward', dict(outcome=outcome, reference=row['reference']),
                                     assess, phase='training')
                if type(value) is not int or value not in (0, 1):
                    raise ValueError('Training evaluator must return binary correctness.')
                probabilities.append(logp)
                rewards.append(value)
            loss = step(model, opt, probabilities, rewards)
        journal.memo(f'training/update/{iteration}', dict(loss=loss, rewards=rewards),
                     lambda: dict(loss=loss, rewards=rewards), phase='training')
        results.append(dict(loss=loss, rewards=rewards))
    model.eval()
    return dict(optimizer=opt, updates=results, manifest=manifest,
                configuration=dict(iterations=iterations,batch_size=batch_size,learning_rate=learning_rate,
                                   pricing=journal.pricing,model=backend.model))


def export(root, model, fitted, training_plan, journal, policy, source, embedding, *,
           environment, reward_evaluator_sha256, tool_image, tool_source_sha256):
    """Export only an engine's completed updates, including its original evidence."""
    import subprocess
    from ...arithmetic_data import ROOT
    from . import UPSTREAM_COMMIT
    from .checkpoint import save
    from .study import sha
    manifest, _ = check(training_plan)
    if manifest != fitted['manifest'] or len(fitted['updates']) < 1:
        raise ValueError('Missing completed training updates.')
    provenance = dict(host_commit=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'], text=True).strip(),
                      upstream_commit=UPSTREAM_COMMIT, policy=policy.identity(),
                      training_manifest_sha256=sha(Path(training_plan)/'manifest.json'),
                      training_keys=manifest['training_keys'], training_question_hashes=manifest['training_question_hashes'],
                      steps=len(fitted['updates']), optimizer_parameters=['gcn'], embedding=embedding,
                      source_files=source.audit(), training_ledger_sha256=sha(journal.path), trained=True,
                      environment=environment, training_configuration=fitted['configuration'] | dict(
                          reward_evaluator_sha256=reward_evaluator_sha256,tool_image=tool_image,tool_source_sha256=tool_source_sha256))
    return save(root, model, provenance, optimizer=fitted['optimizer'], training_plan=training_plan,
                training_journal=journal.path)
