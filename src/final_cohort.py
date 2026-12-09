"""Shared offline final-test membership, separate from the historical cohort.

No inference, fetching, sampling by outcome, or truncation of benchmark pools.
Private references are returned separately from allowlisted public task records.
"""
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

import yaml

from . import arithmetic_data, humaneval_data, mmlu_data, single_agent_poc as poc
from .method_cohort import load_frozen_cohort
from .paired_execution import publish, read_json, read_rows

COUNTS = dict(gsm8k=1319, aqua_rat=254, multi_arith=180, svamp=300, mmlu=153, humaneval=80)
FILES = ('questions.jsonl', 'references.jsonl')


def resolve(path):
    path = Path(path)
    return path.resolve() if path.is_absolute() else (poc.ROOT/path).resolve()


def build(config_path):
    config_path = resolve(config_path)
    cfg = yaml.safe_load(config_path.read_text())
    if (cfg.get('schema_version') != 1 or cfg.get('scope') != 'final_test_2286_v1'
            or cfg.get('counts') != COUNTS):
        raise ValueError('Use the frozen six-benchmark 2,286-question test target.')
    sources = {str(config_path):poc.digest(config_path)}
    def bind(path):
        path = resolve(path)
        sources[str(path)] = poc.digest(path)
        return path
    native_config = bind(cfg['native_config'])
    native = poc.configuration(native_config)
    selected = []
    for name in ('gsm8k','aqua_rat'):
        rows, files = poc.native_source(native,name,fetch=False)
        sources.update(files)
        revision = native['gsm8k_revision' if name=='gsm8k' else 'aqua_revision']
        for index,row in enumerate(rows['test']):
            question = row['question'] if name=='gsm8k' else poc.AQUARAT.format_question(row['question'],row['options'])
            reference = row['answer'] if name=='gsm8k' else row['correct'].strip().upper()
            selected.append((name,poc.BenchmarkItem(f'{name}:{revision}:test:{index}',question,reference,'test',
                dict(revision=revision,source_split='test',source_row=index))))
    def preparation(root,api):
        root = resolve(root)
        manifest = api.check_preparation(root)
        bind(root/'manifest.json')
        bind(manifest['source_lock'])
        for name in manifest['files']:
            bind(root/name)
        return root
    arithmetic = preparation(cfg['arithmetic_prepared'],arithmetic_data)
    for name in ('multi_arith','svamp'):
        public = read_rows(arithmetic/f'{name}_test_questions.jsonl')
        refs = {r['item_id']:r['reference'] for r in read_rows(arithmetic/f'{name}_test_references.jsonl')}
        selected.extend((name,poc.BenchmarkItem(r['item_id'],r['question'],refs[r['item_id']],'test',r['provenance'])) for r in public)
    mlock = yaml.safe_load(bind(cfg['mmlu_lock']).read_text())
    mroot = preparation(mlock['prepared_data'],mmlu_data)
    # The preparation manifest embeds absolute source_lock/cache paths, so its
    # digest is machine-local. Bind on the path-independent content hashes and
    # the ordered 153 IDs instead of rewriting the locked preparation_sha256.
    if poc.digest(mroot/'manifest.json') != mlock['preparation_sha256']:
        if (poc.digest(mroot/'mmlu_test_questions.jsonl') != mlock['public_source_sha256']
                or poc.digest(mroot/'mmlu_test_references.jsonl') != mlock['reference_source_sha256']):
            raise ValueError('MMLU preparation differs from exact-153 lock.')
    mm = mmlu_data.prepared_items(mroot,'mmlu','test',153,888,checked=True)
    if [i.item_id for i in mm] != mlock['question_ids']:
        raise ValueError('Exact ordered MMLU test-153 membership differs.')
    selected.extend(('mmlu',i) for i in mm)
    hlock = yaml.safe_load(bind(cfg['humaneval_lock']).read_text())
    hroot = preparation(cfg['humaneval_prepared'],humaneval_data)
    if read_json(hroot/'manifest.json')['source'] != hlock:
        raise ValueError('HumanEval preparation must use active v2 lock.')
    hp = {r['item_id']:r for r in read_rows(hroot/'humaneval_test_questions.jsonl')}
    if set(hp) != set(hlock['split_membership']['test']):
        raise ValueError('HumanEval exact test-80 membership differs.')
    for key in hlock['split_membership']['test']:
        row = hp[key]
        # Only the task ID is a scoring reference; hidden tests stay evaluator-only.
        selected.append(('humaneval',poc.BenchmarkItem(key,row['question'],key,'test',row['provenance'])))
    public, references = [], []
    for name,item in selected:
        public.append(dict(key=f'{name}/{item.item_id}',benchmark=name,
                           **{k:v for k,v in asdict(item).items() if k!='reference'},
                           answer_format=poc.FORMATS[name],option_labels='ABCD' if name=='mmlu' else 'ABCDE'))
        references.append(dict(key=f'{name}/{item.item_id}',reference=item.reference))
    keys = [i['key'] for i in public]
    if (Counter(i['benchmark'] for i in public) != COUNTS or len(keys)!=len(set(keys))
            or any(i['split']!='test' for i in public)):
        raise ValueError('Invalid final-test identities/counts/splits.')
    historical = resolve(cfg['development_cohort'])
    _,development,_ = load_frozen_cohort(historical)
    for filename in ('manifest.json',*poc.PLAN_FILES):
        bind(historical/filename)
    dev_groups = {poc.question_group(i['question']):i['key'] for i in development}
    overlap = [dict(test=i['key'],development=dev_groups[poc.question_group(i['question'])])
               for i in public if poc.question_group(i['question']) in dev_groups]
    if overlap:
        raise ValueError('Final-test question overlaps historical development exposure: '+str(overlap[:5]))
    groups = defaultdict(list)
    for item in public:
        groups[poc.question_group(item['question'])].append(item['key'])
    identity = dict(schema_version=1,scope=cfg['scope'],split='test',counts=COUNTS,
                    selected_count=2286,keys=keys,sources=sources,
                    public_sha256=poc.object_hash(public),references_sha256=poc.object_hash(references),
                    historical_development_overlap=[],cross_benchmark_question_groups=[ks for ks in groups.values() if len(ks)>1],
                    humaneval_prepared=str(hroot),provider_calls_made=0)
    identity['cohort_id'] = poc.object_hash(identity)
    return identity,public,references


def prepare(config_path,output):
    manifest,public,refs = build(config_path)
    output = Path(output)
    output.mkdir(parents=True,exist_ok=False)
    for name,rows in zip(FILES,(public,refs)):
        with (output/name).open('x') as handle:
            import json
            for row in rows:
                handle.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
    manifest['files'] = {name:poc.digest(output/name) for name in FILES}
    # Artifact hashes are additional to the source-derived membership identity.
    publish(output/'manifest.json',manifest)
    return manifest


def check(root,*,current=True):
    root = Path(root)
    m = read_json(root/'manifest.json')
    unsigned = {k:v for k,v in m.items() if k not in {'cohort_id','files'}}
    if (poc.object_hash(unsigned)!=m.get('cohort_id') or m.get('counts')!=COUNTS
            or m.get('selected_count')!=2286 or m.get('split')!='test' or set(m['files'])!=set(FILES)):
        raise ValueError('Invalid final-test cohort lock.')
    for name,h in m['files'].items():
        if poc.digest(root/name)!=h:
            raise ValueError('Frozen final cohort artifact changed.')
    public,refs = [read_rows(root/name) for name in FILES]
    if ([r['key'] for r in public]!=m['keys'] or [r['key'] for r in refs]!=m['keys']
            or len(set(m['keys']))!=2286 or Counter(i['benchmark'] for i in public)!=COUNTS
            or any(i['split']!='test' or 'reference' in i for i in public)
            or poc.object_hash(public)!=m['public_sha256'] or poc.object_hash(refs)!=m['references_sha256']):
        raise ValueError('Frozen test membership/reference separation changed.')
    if current:
        for path,h in m['sources'].items():
            if poc.digest(Path(path))!=h:
                raise ValueError('Final cohort source changed; prepare fresh artifacts.')
    return m,public,{r['key']:r['reference'] for r in refs}
