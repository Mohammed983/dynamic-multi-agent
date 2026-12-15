"""Read-only DySCo diagnosis. Replays recorded completions; constructs no provider.
Run from repository root: PYTHONPATH=. .venv/bin/python research/dysco_offline_diagnosis_20261214/diagnose.py
References are used only for offline diagnosis, never to revise or select an outcome.
"""
import sqlite3,json,collections
from src.parallel_eval.preparation import selected_items
from src.evaluation import exact_match,option_exact_match
p=json.load(open('results/dysco_accuracy_recovery_20261214_v1/plan.json'))
row=next(r for r in p['methods'] if r['method']=='dysco')
items,refs=selected_items(row['native_path']); items={i['key']:i for i in items}
c=sqlite3.connect('file:results/dysco_accuracy_recovery_20261214_v1/controller.sqlite3?mode=ro',uri=True)
stats=collections.defaultdict(collections.Counter); judges=collections.defaultdict(list)
for key,v,score in c.execute("select key,value,score from outcomes where method='dysco'"):
 v=json.loads(v); b=key.split('/')[0];s=stats[b];s['total']+=1;s['final_correct']+=json.loads(score)['correct']
 if v['invalid']: s['invalid:'+v['raw']['reason']]+=1;continue
 if b=='humaneval':continue
 ref=refs[key];task=items[key]
 def correct(a):return option_exact_match(a,ref,option_labels=task['option_labels']) if task['answer_format']=='option' else exact_match(a,ref)
 tr=v['raw']['trace'];a=correct(tr[0]['vote']['prediction']);z=correct(v['prediction'])
 s['valid']+=1;s['initial_vote_correct']+=a;s['initial_any_correct']+=any(correct(x['answer']) for x in tr[0]['states']);s['correct_to_wrong']+=a and not z;s['wrong_to_correct']+=not a and z
 s['initial_individual_correct']+=sum(correct(x['answer']) for x in tr[0]['states'])
 s['final_any_correct']+=any(correct(x['answer']) for x in tr[-1]['states'])
 s['wrong_final_with_correct_survivor']+=not z and any(correct(x['answer']) for x in tr[-1]['states'])
 for t in tr[1:]:
  for x,j in zip(t['states'],t['verifier_scores']):judges[(b,correct(x['answer']))].append(j)
  for old,new in zip(t['previous_states'],t['states']):
   s['agent_correct_to_wrong']+=correct(old['answer']) and not correct(new['answer']);s['agent_wrong_to_correct']+=not correct(old['answer']) and correct(new['answer'])
for b,s in stats.items():print(b,dict(s))
for (b,good),v in judges.items():print('judge',b,good,'n',len(v),'mean',round(sum(v)/len(v),3),'ge.9',sum(x>=.9 for x in v))

from pathlib import Path
from src.methods.dysco.runner import execute
from src.methods.dysco.policy import Policy
from src.method_protocol import TaskView,MethodCompletion
from src.methods.dysco.parsing import ProtocolError
import hashlib
root=Path('results/dysco_accuracy_recovery_20261214_v1')
def decode(x):
 if x.startswith('@sha256:'):
  h=x[8:];raw=(root/'evidence'/h[:2]/(h+'.json')).read_bytes();assert hashlib.sha256(raw).hexdigest()==h;return json.loads(raw)
 return json.loads(x)
print('completion fields',MethodCompletion.__dataclass_fields__.keys())
counts=collections.Counter();examples={};match=0
for key,v in c.execute("select key,value from outcomes where method='dysco'"):
 v=json.loads(v);last={}
 def call(slot,request):
  r=c.execute("select request,completion from calls where method='dysco' and slot=?",(slot,)).fetchone()
  assert r and r[1],slot
  assert decode(r[0])==json.loads(json.dumps(__import__('dataclasses').asdict(request))),slot
  comp=decode(r[1]);last.update(slot=slot,text=comp['text']);return MethodCompletion(**comp)
 try:
  actual=execute(TaskView.from_item(items[key]),Policy(**row['native']['policy']),call,code_contract=row['native'].get('code_contract'))
  assert actual==v['raw'],key
  match+=1
 except ProtocolError as e:
  assert v['invalid'] and str(e)==v['raw']['reason']
  match+=1
  if key.startswith('humaneval/'):
   t=last['text'];cat='other'
   if str(e)=='invalid_code_envelope':
    if t.lstrip().startswith('```'):cat='outer_markdown_fence'
    else:
     try:
      obj=json.loads(t);cat='json_keys:'+','.join(sorted(obj)) if isinstance(obj,dict) else 'json_not_object'
     except ValueError:cat='invalid_json'
   else:cat=str(e)
   stage=last['slot'].split('/round/')[1].split('/')[1];counts[(stage,cat)]+=1;examples.setdefault(cat,(last['slot'],t[:650]))
print('EXACT_REPLAY_MATCHES',match)
print('FAILURES',counts)
print('EXAMPLES',examples)

from src.evaluation import extract_answer
for b in ['gsm8k','svamp','multi_arith']:
 s=collections.Counter();ex=[]
 for key,v in c.execute("select key,value from outcomes where method='dysco' and key like ?",(b+'/%',)):
  v=json.loads(v)
  if v['invalid']:continue
  for state in v['raw']['trace'][0]['states']:
   a=state['answer'];r=extract_answer(state['reasoning']);ref=refs[key];s['agents']+=1
   s['explicit_correct']+=exact_match(a,ref);s['reasoning_last_number_correct']+=exact_match(r,ref)
   s['explicit_wrong_reasoning_last_number_correct']+=not exact_match(a,ref) and exact_match(r,ref)
 print(b,dict(s))
