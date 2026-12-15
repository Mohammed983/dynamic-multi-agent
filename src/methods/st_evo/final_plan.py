"""Fresh final-test artifacts; frozen development plans/checkpoints are never rewritten."""
from collections import Counter
import importlib.metadata
import json
from pathlib import Path
import shutil
import yaml

from ... import final_cohort, final_test_sample, single_agent_poc as poc
from ...arithmetic_data import digest, object_hash, question_group
from ...code_evaluator import evaluator_source_hash
from ...experiment_plan import code_digest
from ...method_cohort import load_frozen_cohort
from . import PROFILE as TRAINING_PROFILE, UPSTREAM_COMMIT
from . import artifacts, planning, rate_gate, final_contract

PROFILE = 'st_evo_controlled_release_final_test_v1'
CONFIG = poc.ROOT/'configs/st_evo_final.yaml'


def configuration(path=CONFIG):
    value = yaml.safe_load(Path(path).read_text())
    expected = dict(schema_version=1, profile=PROFILE, cohort_config='configs/final_test_cohort.yaml',
                    historical_cohort='results/gpt4o_mini_poc_v1/plan', training_profile=TRAINING_PROFILE,
                    prompt_version=final_contract.VERSION, code_parser=final_contract.PARSER,
                    checkpoint_policy='reuse_frozen_v2_no_optimization',
                    smoke_policy='first_two_per_benchmark_operational_review_only', tools='disabled',
                    recovery_call_allowance=0, budget_usd='30.00')
    if value != expected:
        raise ValueError('Use the frozen ST-EVO final-test configuration.')
    return value


def source_identity():
    return object_hash(dict(code=code_digest(), config=digest(CONFIG),
                            training_exposure_lock=digest(planning.TRAINING_EXPOSURE_LOCK)))


def versions():
    return {p:importlib.metadata.version(p) for p in ('torch','numpy','openai','tiktoken')}


def smoke_keys(items):
    return [i['key'] for name in poc.NAMES for i in [x for x in items if x['benchmark']==name][:2]]


def checkpoint_audit(checkpoints, historical, items, encoder):
    if set(checkpoints) != set(poc.NAMES):
        raise ValueError('Final testing requires all six trained benchmark checkpoints.')
    partitions = planning._training_partitions(historical, 42)
    test_keys = {i['key'] for i in items}
    test_groups = {question_group(i['question']) for i in items}
    audits, accounting, hashes = {}, {}, {}
    for name,path in checkpoints.items():
        _, _, payload = artifacts.load_checkpoint(path, benchmark=name)
        planning.verify_training_checkpoint(payload, historical, name, encoder, partitions=partitions)
        selected, _, _ = planning._select_training(partitions, name, **payload['provenance']['selection'], internal_holdout=False)
        holdout, _, _ = planning._select_training(partitions, name, **payload['provenance']['selection'], internal_holdout=True)
        if (test_keys & {i['key'] for i in selected+holdout} or
                test_groups & {question_group(i['question']) for i in selected+holdout}):
            raise ValueError('Final test overlaps checkpoint training/internal holdout.')
        hashes[name] = digest(Path(path))
        audits[name] = dict(training_keys=payload['provenance']['training_keys'],
                            internal_holdout_keys=[i['key'] for i in holdout],
                            training_plan_id=payload['provenance']['training_plan_id'],
                            training_prompt_version=payload['provenance']['training_manifest']['prompt_version'],
                            updates=payload['updates'], final_test_key_overlap=[], final_test_question_group_overlap=[])
        accounting[name] = payload['provenance']['training_accounting']
    return audits, accounting, hashes


def prepare(config_path, embeddings, checkpoints, output, *, rate_state_path, sample=False):
    cfg = configuration(config_path)
    output = Path(output)
    if output.exists():
        raise ValueError('Use a fresh final-test plan directory; preserve historical plans.')
    cohort,items,reference_rows = final_cohort.build(cfg['cohort_config'])
    historical_path = final_cohort.resolve(cfg['historical_cohort'])
    historical,_,_ = load_frozen_cohort(historical_path)
    embedding = artifacts.validate_embeddings(json.loads(Path(embeddings).read_text()), items)
    encoder = object_hash({k:embedding[k] for k in ('model','revision','model_files')})
    audits,accounting,hashes = checkpoint_audit(checkpoints,historical,items,encoder)
    policy = rate_gate.policy(rate_state_path)
    if historical['evaluator_source_sha256'] != evaluator_source_hash():
        raise ValueError('Pinned evaluator source changed; prepare/review its image first.')
    output.mkdir(parents=True)
    (output/'cohort').mkdir();(output/'checkpoints').mkdir();(output/'training_cohort').mkdir()
    for filename,rows in zip(final_cohort.FILES,(items,reference_rows)):
        with (output/'cohort'/filename).open('x') as f:
            for row in rows:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
    cohort['files'] = {n:digest(output/'cohort'/n) for n in final_cohort.FILES}
    poc.write_json(output/'cohort/manifest.json',cohort)
    for filename in ('manifest.json',*poc.PLAN_FILES):
        shutil.copyfile(historical_path/filename,output/'training_cohort'/filename)
    for name,path in checkpoints.items():shutil.copyfile(path,output/'checkpoints'/f'{name}.pt')
    shutil.copyfile(embeddings,output/'embeddings.json')
    files = {str(p.relative_to(output)):digest(p) for p in sorted(output.rglob('*')) if p.is_file()}
    manifest = dict(schema_version=2,profile=PROFILE,upstream_commit=UPSTREAM_COMMIT,phase='final_test',
                    evaluation_split='test',selected_count=580 if sample else 2286,
                    counts=dict(final_test_sample.COUNTS) if sample else dict(final_cohort.COUNTS),
                    cohort_id=cohort['cohort_id'],prompt_version=final_contract.VERSION,
                    code_parser=final_contract.PARSER,training_profile=TRAINING_PROFILE,
                    checkpoint_policy=cfg['checkpoint_policy'],tools='disabled',rounds=3,seed=42,
                    smoke_keys=[] if sample else smoke_keys(items),
                    nominal_calls=(580 if sample else 2286)*13,recovery_call_allowance=0,
                    config=planning.configuration(historical,cfg['budget_usd'],policy),
                    execution_rate_policy=policy,encoder_identity=encoder,checkpoint_hashes=hashes,
                    checkpoint_audit=audits,training_accounting=accounting,
                    evaluator=historical['evaluator'],evaluator_source_sha256=historical['evaluator_source_sha256'],
                    humaneval_prepared=cohort['humaneval_prepared'],files=files,
                    source_sha256=source_identity(),versions=versions(),provider_calls_made=0,
                    policies=dict(weights='frozen',memory='read_only',popularity='read_only',
                                  retries='none',invalid_final='retain_and_score_false',
                                  smoke_review='operational_only_no_test_driven_updates'))
    if sample:
        chosen = final_test_sample.select(items)
        manifest['membership'] = final_test_sample.STUDY
        manifest['selected_keys'] = [i['key'] for i in chosen]
    manifest['plan_id'] = object_hash(manifest)
    poc.write_json(output/'manifest.json',manifest)
    return summary(manifest)


def check(path, *, current=True):
    root=Path(path);m=json.loads((root/'manifest.json').read_text());cfg=configuration()
    if (m.get('schema_version')!=2 or m.get('profile')!=PROFILE or m.get('phase')!='final_test' or
            m.get('evaluation_split')!='test' or m.get('upstream_commit')!=UPSTREAM_COMMIT or
            m.get('prompt_version')!=final_contract.VERSION or m.get('code_parser')!=final_contract.PARSER or
            object_hash({k:v for k,v in m.items() if k!='plan_id'})!=m.get('plan_id')):
        raise ValueError('Invalid ST-EVO final-test plan.')
    required={'embeddings.json'} | {f'cohort/{n}' for n in ('manifest.json',*final_cohort.FILES)} | {
        f'training_cohort/{n}' for n in ('manifest.json',*poc.PLAN_FILES)} | {f'checkpoints/{n}.pt' for n in poc.NAMES}
    if set(m['files'])!=required:
        raise ValueError('Incomplete final-test artifact inventory.')
    for name,h in m['files'].items():
        if Path(name).is_absolute() or '..' in Path(name).parts or digest(root/name)!=h:
            raise ValueError('Final-test artifact hash mismatch.')
    cohort,items,refs=final_cohort.check(root/'cohort',current=current)
    historical,_,_=load_frozen_cohort(root/'training_cohort',verify_sources=current)
    embedding=artifacts.validate_embeddings(json.loads((root/'embeddings.json').read_text()),items)
    encoder=object_hash({k:embedding[k] for k in ('model','revision','model_files')})
    sample = m.get('membership')==final_test_sample.STUDY
    chosen = final_test_sample.select(items) if sample else items
    if sample and (m.get('counts')!=dict(final_test_sample.COUNTS) or m.get('selected_count')!=580 or
            m.get('selected_keys')!=[i['key'] for i in chosen] or m.get('smoke_keys')!=[] or
            m.get('nominal_calls')!=580*13):
        raise ValueError('ST-EVO sample plan does not match the locked 580-question test.')
    if (m['cohort_id']!=cohort['cohort_id'] or
            (not sample and (m['counts']!=final_cohort.COUNTS or m['selected_count']!=2286 or
                             m['smoke_keys']!=smoke_keys(items) or m['nominal_calls']!=len(items)*13)) or
            Counter(i['benchmark'] for i in items)!=final_cohort.COUNTS or
            m['rounds']!=3 or m['seed']!=42 or m['recovery_call_allowance']!=0 or
            m['humaneval_prepared']!=cohort['humaneval_prepared'] or m['encoder_identity']!=encoder or
            m['training_profile']!=TRAINING_PROFILE or m['checkpoint_policy']!=cfg['checkpoint_policy'] or m['tools']!='disabled' or
            m['config']!=planning.configuration(historical,cfg['budget_usd'],m['execution_rate_policy']) or
            m['evaluator']!=historical['evaluator'] or m['evaluator_source_sha256']!=historical['evaluator_source_sha256'] or
            m['checkpoint_hashes']!={n:m['files'][f'checkpoints/{n}.pt'] for n in poc.NAMES} or
            m['policies']!=dict(weights='frozen',memory='read_only',popularity='read_only',retries='none',
                                invalid_final='retain_and_score_false',smoke_review='operational_only_no_test_driven_updates')):
        raise ValueError('Frozen final-test membership/settings/checkpoint binding changed.')
    rate_gate.validate_policy(m['execution_rate_policy'])
    if m['execution_rate_policy']['schema_version']!=2:
        raise ValueError('Final testing requires corrected actual-dispatch rate policy.')
    if current:
        if m['source_sha256']!=source_identity() or m['versions']!=versions() or m['evaluator_source_sha256']!=evaluator_source_hash():
            raise ValueError('Source/dependencies/evaluator changed; prepare a fresh final-test plan.')
        audits,accounting,hashes=checkpoint_audit({n:root/'checkpoints'/f'{n}.pt' for n in poc.NAMES},historical,items,encoder)
        if (audits,accounting,hashes)!=(m['checkpoint_audit'],m['training_accounting'],m['checkpoint_hashes']):
            raise ValueError('Final checkpoint provenance audit changed.')
    return m,items,refs,embedding


def summary(m):
    return dict(plan_id=m['plan_id'],profile=PROFILE,phase='final_test',evaluation_split='test',
                questions=m['selected_count'],counts=m['counts'],nominal_calls=m['nominal_calls'],
                smoke_questions=len(m['smoke_keys']),smoke_calls=len(m['smoke_keys'])*13,
                budget_usd=poc.dollars(m['config']['budget_nano_usd']),provider_calls=0,
                trained_checkpoint_reuse=True,live_calls_authorized=False,live_smoke_completed=False)
