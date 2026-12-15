import json,sqlite3,hashlib,collections
from pathlib import Path
from src.parallel_eval.preparation import selected_items
from src.methods.dysco.code import envelope,CodeAdapter
from src.methods.dysco.parsing import ProtocolError
from src.method_protocol import TaskView
root=Path('results/dysco_accuracy_recovery_20261214_v1')
c=sqlite3.connect('file:'+str(root/'controller.sqlite3')+'?mode=ro',uri=True)
rows=c.execute("select method,key,value,sha256,score from outcomes order by method,key").fetchall()
digest=lambda:hashlib.sha256(json.dumps(c.execute("select method,key,value,sha256,score from outcomes order by method,key").fetchall()).encode()).hexdigest()
before=digest()
p=json.loads((root/'plan.json').read_text());row=next(r for r in p['methods'] if r['method']=='dysco');items,_=selected_items(row['native_path']);items={i['key']:i for i in items}
def decode(ptr):
 if not ptr.startswith('@sha256:'):return json.loads(ptr)
 h=ptr[8:];raw=(root/'evidence'/h[:2]/(h+'.json')).read_bytes();assert hashlib.sha256(raw).hexdigest()==h;return json.loads(raw)
counts=collections.Counter()
for method,key,v,_,_ in rows:
 if method!='dysco' or not key.startswith('humaneval/'):continue
 v=json.loads(v)
 if not v['invalid']:continue
 # Runtime stages execute serially within each question; the final saved response
 # is the response that caused its terminal parsing failure.
 calls=c.execute("select slot,completion from calls where method='dysco' and slot like ? and completion is not null",(key+'/round/%',)).fetchall()
 order=lambda r:(int(r[0].split('/round/')[1].split('/')[0]), {'solve':0,'critique':1,'revise':2,'verify':3}[r[0].split('/round/')[1].split('/')[1]],int(r[0].split('/round/')[1].split('/')[2]))
 slot,ptr=max(calls,key=order);text=decode(ptr)['text'];rev='/revise/' in slot
 # All selected IDs supplied so this check isolates envelope/code formatting only.
 try:
  decoded=envelope(text,rev,range(6));counts['envelope_accepted']+=1
 except ProtocolError:counts['envelope_rejected']+=1;continue
 try:
  adapter=CodeAdapter(TaskView.from_item(items[key]));adapter.solve(json.dumps({k:decoded[k] for k in ('reasoning','answer','confidence')}), adapter.task)
  counts['code_body_accepted']+=1
 except ProtocolError as exc:counts['code_body_rejected:'+str(exc)]+=1
assert before==digest()
print(json.dumps(dict(historical_outcome_score_rows=len(rows),historical_rows_sha256=before,unchanged=True,static_checks=dict(counts),model_calls=0,hidden_tests_executed=0),indent=2))
