"""Source-bound validation timing preparation. Preparation grants no funding."""
import importlib.metadata
import json
from pathlib import Path
import platform
import shutil

from ..arithmetic_data import ROOT,digest,object_hash
from ..parallel_eval.broker import Broker,METHODS,MODEL,dumps
from ..parallel_eval.preparation import check_native,write
from ..parallel_eval.recovery import freeze_source,validate_repair_proof,validate_scientific
from .membership import load as load_membership,BENCHMARKS


def call_bound(row,item):
    method,native=row['method'],row['native']
    if method=='dytopo':
        from ..method_protocol import TaskView
        from ..methods.dytopo.schemas import roles
        return (len(roles(TaskView.from_item(item)))+1)*native['config']['rounds']
    if method=='st_evo':return 13
    if method=='agentprune':
        from ..methods.agentprune.config import Config
        return Config.from_dict(native['settings']).question_calls(item['benchmark'])
    if method=='g_designer':return native['maximum_calls_per_question']
    if method=='dysco':return native['maximum_calls_per_question']
    if method=='todycomm':return native['controller']['settings']['agents']*native['controller']['settings']['rounds']
    raise ValueError('Unsupported timing method.')


def inventory(membership,parent,output):
    membership=load_membership(membership);parent=Path(parent)
    packet=json.loads((parent/'plan.json').read_text());output=Path(output)
    if output.exists():raise ValueError('Use a fresh evidence inventory output.')
    evidence=[]
    candidates=[
        ('results/diagnostics/parallel_20261212/timings.json','test_or_poster','Missing independent validation and queue/storage spans'),
        ('results/dysco_validation_index.json','validation','Different historical quota/protocol; numeric/option coverage only'),
        ('results/dytopo_minimum_validation_20261201/audit.json','validation','Mixed historical versions/pacing'),
        ('results/agentprune/choice_v2_format_check_12_live_v1/completion_verified.json','validation','Only two choice benchmarks, no matched complete timing spans'),
        ('results/st_evo_original_282_index.json','historical_validation','Different final prompt/parser and disclosed pacing deviation'),
        ('results/g_designer_live_smoke_index.json','historical_validation','Two per benchmark and older call contract'),
        ('results/todycomm/latest_all_six_preparation.json','training_or_internal_development','Training/update time is not validation inference time'),
        ('results/dysco_humaneval_validation_smoke_v3/review.json','validation','Two outcomes and historical parser, incomplete timing components')]
    for name,role,reason in candidates:
        p=ROOT/name
        evidence.append(dict(path=str(p),sha256=digest(p) if p.exists() else None,role=role,
            primary_reusable=False,reason=reason))
    methods={};current=Broker(parent).status()
    for row in packet['methods']:
        bounds={b:sum(call_bound(row,i) for i in membership['items'] if i['benchmark']==b) for b in BENCHMARKS}
        context=row['native'].get('max_context_tokens',row['native'].get('context_token_limit',128000))
        maximum_per_call=(context-2048)*150+2048*600
        methods[row['method']]=dict(episodes=144,measured=120,warmup=24,call_bound=sum(bounds.values()),by_benchmark=bounds,
            context_envelope_cost_ceiling_nano_usd=sum(bounds.values())*maximum_per_call,
            expected_cost_nano_usd=None,expected_cost_reason='Matched validation timing/usage distribution not available; envelope is not an expected bill.',
            primary_reusable_questions=0,historical_final_known=current[row['method']]['known'],historical_final_held=current[row['method']]['held'])
    report=dict(schema=1,purpose='timing_evidence_gap_audit',membership_id=membership['membership_id'],evidence=evidence,
        methods=methods,additional_episode_bound=864,additional_call_bound=sum(r['call_bound'] for r in methods.values()),
        budget_approved=False,provider_calls_made=0,
        policy='No inspected saved study matches the complete primary measurement contract. Reuse all paid historical evidence for diagnostics; never relabel replay as fresh timing.')
    report['inventory_id']=object_hash(report);write(output/'evidence_inventory.json',report)
    return report


def prepare(membership,native_bindings,evidence,repair_verification,output):
    output=Path(output).resolve()
    if output.exists():raise ValueError('Use a fresh timing packet output.')
    selected=load_membership(membership);bindings=json.loads(Path(native_bindings).read_text())
    audit=json.loads((Path(evidence)/'evidence_inventory.json').read_text())
    proof=validate_repair_proof(repair_verification)
    if proof['audited_parent_plan_id']!=bindings['plan_id']:raise ValueError('Timing native bindings differ from the repaired paid-parent plan.')
    validate_scientific(bindings)
    if audit['membership_id']!=selected['membership_id'] or object_hash({k:v for k,v in audit.items() if k!='inventory_id'})!=audit['inventory_id']:
        raise ValueError('Evidence inventory/membership binding changed.')
    if not proof.get('passed') or proof['seconds']<7200 or proof['new_responses']<20000:
        raise ValueError('Sustained repair verification required before timing preparation.')
    for name,h in proof['tested_sources'].items():
        if digest(ROOT/name)!=h:raise ValueError('Tested controller changed.')
    rows=[];output.mkdir(parents=True)
    for original in bindings['methods']:
        method=original['method'];native=check_native(method,original['native_path'])
        if native!=original['native']:raise ValueError('Frozen native method changed.')
        rows.append(dict(method=method,native=native,native_path=original['native_path'],asset_path=original['native_path'],
            selected_keys=[i['key'] for i in selected['items']],workers=4,
            cap=audit['methods'][method]['call_bound'],purpose='validation_timing',scoring_split='validation'))
    # Only the public query embeddings change; checkpoints and role vectors retain
    # their exact encoder/method provenance. No model fitting or API calls.
    from ..methods.st_evo import artifacts
    import torch
    torch.set_num_threads(1)
    stevo=next(r for r in rows if r['method']=='st_evo');asset=output/'native_st_evo'
    shutil.copytree(Path(stevo['native_path'])/'checkpoints',asset/'checkpoints')
    encoder_root=next(r for r in rows if r['method']=='dytopo')['native']['config']['encoder_path']
    encoder=json.loads((ROOT/'configs/st_evo_encoder.json').read_text())
    artifacts.encode_local(selected['items'],encoder_root,encoder['revision'],asset/'embeddings.json')
    stevo['asset_path']=str(asset)
    asset_files={str(f.relative_to(output)):digest(f) for f in asset.rglob('*') if f.is_file()}
    shutil.copyfile(membership,output/'membership.json')
    from .coverage import build
    write(output/'public_coverage_audit.json',build(selected,bindings))
    p=dict(schema=2,purpose='validation_timing',project_root=str(ROOT),output_root=str(output),
        membership_id=selected['membership_id'],membership_file='membership.json',membership_file_sha256=digest(output/'membership.json'),
        methods=rows,active_methods=list(METHODS),benchmark_order=list(BENCHMARKS),workers_per_method=4,
        model=MODEL,temperature=1.,max_output_tokens=2048,timeout=60,api_retries=0,
        per_method_rpm=500,per_method_reserved_tpm=200000,minimum_start_gap_seconds=.12,
        python=platform.python_version(),versions={n:importlib.metadata.version(n) for n in ('torch','numpy','openai','tiktoken','sentence-transformers','transformers')},
        assets=asset_files,evidence_inventory=dict(path=str(Path(evidence).resolve()),sha256=digest(Path(evidence)/'evidence_inventory.json')),
        public_coverage_audit=dict(file='public_coverage_audit.json',sha256=digest(output/'public_coverage_audit.json')),
        repair_verification=dict(path=str(Path(repair_verification).resolve()),sha256=digest(Path(repair_verification)/'verification.json')),
        historical_final_parent=dict(path=str(Path(native_bindings).resolve()),sha256=digest(Path(native_bindings))),
        funding=dict(approved=False,receipt_purpose='validation_timing',budgets='Explicit decision required at launch; no ledger or receipt is initialized by preparation.'),
        source=freeze_source(output),provider_calls_made=0)
    p['plan_id']=object_hash(p);write(output/'plan.json',p)
    write(output/'prepared.json',dict(plan_id=p['plan_id'],provider_calls_made=0))
    check(output);return p


def check(output, *, current=True):
    output=Path(output).resolve();p=json.loads((output/'plan.json').read_text())
    ready=json.loads((output/'prepared.json').read_text())
    if p['purpose']!='validation_timing' or p['output_root']!=str(output) or ready['plan_id']!=p['plan_id'] or object_hash({k:v for k,v in p.items() if k!='plan_id'})!=p['plan_id']:
        raise ValueError('Timing plan/ready/root binding corrupt.')
    if p['python']!=platform.python_version() or any(importlib.metadata.version(k)!=v for k,v in p['versions'].items()):
        raise ValueError('Timing runtime dependencies changed.')
    for name,h in p['source'].items():
        from ..parallel_eval.launch_support import execution_root
        if (current and digest(execution_root(ROOT)/name)!=h) or digest(output/'source'/name)!=h:raise ValueError('Source changed; prepare a fresh timing packet.')
    if digest(output/p['membership_file'])!=p['membership_file_sha256']:raise ValueError('Timing membership changed.')
    membership=load_membership(output/p['membership_file'])
    if membership['membership_id']!=p['membership_id']:raise ValueError('Wrong membership purpose/identity.')
    for name,h in p['assets'].items():
        if digest(output/name)!=h:raise ValueError('Timing assets changed.')
    coverage=p['public_coverage_audit']
    if digest(output/coverage['file'])!=coverage['sha256']:raise ValueError('Public coverage audit changed.')
    for row in p['methods']:
        if check_native(row['method'],row['native_path'])!=row['native']:raise ValueError('Native method/checkpoint changed.')
    for section in ('evidence_inventory','repair_verification'):
        filename='evidence_inventory.json' if section=='evidence_inventory' else 'verification.json'
        if digest(Path(p[section]['path'])/filename)!=p[section]['sha256']:raise ValueError('Prepared evidence changed.')
    if p.get('timing_recovery'):
        from .recovery import check_lineage
        check_lineage(output,p)
    if (output/'controller.sqlite3').exists():
        broker=Broker(output)
        if broker.identity['plan_id']!=p['plan_id'] or broker.identity.get('purpose')!='validation_timing':raise ValueError('Timing controller/plan purpose mismatch.')
        allowed={r['key'] for r in membership['items']}
        with broker.read() as db:
            if any(r['key'] not in allowed for r in db.execute('SELECT key FROM outcomes')):raise ValueError('Foreign question in timing controller.')
    return p
