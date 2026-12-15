"""Versioned durable controller: narrow indexed scheduling rows, immutable evidence.

Schema 1 is readable for audits only. Never migrate a paid database in place.
"""
from contextlib import contextmanager
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import threading
import time
import uuid

from ..arithmetic_data import object_hash
from ..method_protocol import MethodCompletion, validate_completion, validate_usage
from .telemetry import Telemetry

METHODS = ('dytopo', 'st_evo', 'agentprune', 'g_designer', 'dysco', 'todycomm')
MODEL = 'gpt-4o-mini-2024-07-18'
SCHEMA = 2


def request_hash(method, request):
    if method == 'agentprune':
        return object_hash(request['messages'][0]['content'])
    if method == 'g_designer':
        return object_hash(request['messages'])
    return object_hash(request)


def dumps(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


def cost(usage):
    if not validate_usage(usage):
        raise ValueError('Unknown usage cannot be priced.')
    return ((usage['input_tokens']-usage['cached_input_tokens'])*150 +
            usage['cached_input_tokens']*75 + usage['output_tokens']*600)


def durable_file(path, raw):
    """Publish once, with directory durability; concurrent equal writes are safe."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != raw:
            raise RuntimeError('Immutable evidence differs.')
        return
    temporary = path.with_name('.'+path.name+'.'+uuid.uuid4().hex)
    try:
        with temporary.open('xb') as f:
            f.write(raw); f.flush(); os.fsync(f.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            if path.read_bytes() != raw:
                raise RuntimeError('Immutable evidence differs.')
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        temporary.unlink(missing_ok=True)


class Broker:
    def __init__(self, root, *, clock=time.time):
        self.root, self.clock = Path(root), clock
        self.write_lock=threading.Lock()
        self._write_db=None;self._write_pid=os.getpid()
        self.path = self.root/'controller.sqlite3'
        if not self.path.is_file() or not (self.root/'controller.identity.json').is_file():
            raise RuntimeError('Missing controller evidence; never initialize on resume.')
        self.identity = json.loads((self.root/'controller.identity.json').read_text())
        self.schema = self.identity.get('controller_schema', 1)
        if self.schema not in (1, SCHEMA):
            raise RuntimeError('Unsupported controller schema.')
        self.telemetry = Telemetry(self.root/'telemetry', enabled=self.schema == SCHEMA)
        self.telemetry_failed = False
        self.local = threading.local()
        with self.read() as db:
            if json.loads(db.execute('SELECT value FROM meta WHERE key="identity"').fetchone()[0]) != self.identity:
                raise RuntimeError('Controller identity mismatch.')

    @classmethod
    def create(cls, root, identity, methods, *, pool_rpm=2500, pool_tpm=1000000):
        root = Path(root); root.mkdir(parents=True, exist_ok=True)
        path = root/'controller.sqlite3'
        if path.exists() or (root/'controller.identity.json').exists():
            raise ValueError('Controller already exists.')
        identity = dict(identity, controller_schema=SCHEMA,
            initial_methods=[{k:r.get(k,0) for k in ['method','budget','cap','base_calls','known','held']} for r in methods],
            initial_pool=[pool_rpm,pool_tpm])
        db = sqlite3.connect(path)
        db.executescript('''
        PRAGMA journal_mode=WAL;
        PRAGMA synchronous=FULL;
        CREATE TABLE meta(key TEXT PRIMARY KEY,value TEXT NOT NULL);
        CREATE TABLE methods(name TEXT PRIMARY KEY,budget INTEGER,cap INTEGER,base_calls INTEGER,
          known INTEGER,held INTEGER,halt TEXT,last_start REAL DEFAULT 0);
        CREATE TABLE calls(method TEXT,slot TEXT,request_hash TEXT,request TEXT,state TEXT,
          completion TEXT,reservation INTEGER,input_bound INTEGER,tokens INTEGER,started REAL,
          lease TEXT UNIQUE,PRIMARY KEY(method,slot));
        CREATE INDEX calls_window ON calls(started,method,tokens,state) WHERE started IS NOT NULL;
        CREATE INDEX calls_method_window ON calls(method,started,tokens,state) WHERE started IS NOT NULL;
        CREATE INDEX calls_unresolved ON calls(started,method,tokens,state)
          WHERE started IS NOT NULL AND state!='response';
        CREATE TABLE counts(name TEXT PRIMARY KEY,dispatched INTEGER DEFAULT 0,
          committed INTEGER DEFAULT 0,scored INTEGER DEFAULT 0,last_dispatch REAL DEFAULT 0);
        CREATE TRIGGER calls_add AFTER INSERT ON calls WHEN NEW.started IS NOT NULL
          BEGIN UPDATE counts SET dispatched=dispatched+1 WHERE name=NEW.method; END;
        CREATE TRIGGER calls_remove AFTER DELETE ON calls WHEN OLD.started IS NOT NULL
          BEGIN UPDATE counts SET dispatched=dispatched-1 WHERE name=OLD.method; END;
        CREATE TRIGGER calls_cancel AFTER UPDATE OF started ON calls
          WHEN OLD.started IS NOT NULL AND NEW.started IS NULL
          BEGIN UPDATE counts SET dispatched=dispatched-1 WHERE name=OLD.method; END;
        CREATE TABLE dispatch_marks(lease TEXT PRIMARY KEY,time REAL NOT NULL);
        CREATE TABLE memos(method TEXT,key TEXT,request_hash TEXT,value TEXT,state TEXT,
          PRIMARY KEY(method,key));
        CREATE TABLE outcomes(method TEXT,key TEXT,value TEXT,sha256 TEXT,score TEXT,
          PRIMARY KEY(method,key));
        CREATE INDEX outcomes_unscored ON outcomes(method,key) WHERE score IS NULL;
        CREATE TRIGGER outcomes_add AFTER INSERT ON outcomes BEGIN
          UPDATE counts SET committed=committed+1,scored=scored+(NEW.score IS NOT NULL) WHERE name=NEW.method; END;
        CREATE TRIGGER score_add AFTER UPDATE OF score ON outcomes BEGIN
          UPDATE counts SET scored=scored+(NEW.score IS NOT NULL)-(OLD.score IS NOT NULL) WHERE name=NEW.method; END;
        CREATE TABLE waiting(method TEXT,slot TEXT,since REAL,touched REAL,tokens INTEGER,PRIMARY KEY(method,slot));
        CREATE TABLE events(id INTEGER PRIMARY KEY,previous TEXT,body TEXT,sha256 TEXT);
        CREATE TABLE scoring(method TEXT,key TEXT,lease TEXT,PRIMARY KEY(method,key));
        ''')
        for key,value in dict(identity=identity,pool=[pool_rpm,pool_tpm],global_halt=None,last_clock=0).items():
            db.execute('INSERT INTO meta VALUES(?,?)',(key,dumps(value)))
        for row in methods:
            db.execute('INSERT INTO methods(name,budget,cap,base_calls,known,held,halt) VALUES(?,?,?,?,?,?,NULL)',
                (row['method'],row['budget'],row['cap'],row.get('base_calls',0),row.get('known',0),row.get('held',0)))
            db.execute('INSERT INTO counts(name) VALUES(?)',(row['method'],))
        db.commit(); db.close()
        durable_file(root/'controller.identity.json',(dumps(identity)+'\n').encode())
        return cls(root)

    def log(self, operation, **fields):
        try:
            self.telemetry.emit(operation, **fields)
        except OSError:
            self.telemetry_failed = True
            # Never mask a committed paid response with a logging exception.
            os.write(2, b'Controller telemetry unavailable; new admission stopped.\n')

    @contextmanager
    def read(self):
        db = None
        try:
            db = sqlite3.connect(f'file:{self.path.resolve()}?mode=ro', uri=True, timeout=2)
            db.row_factory = sqlite3.Row
            db.execute('BEGIN')
            yield db
        except BaseException as exc:
            self.log('db_error',sql_operation='read',error_type=type(exc).__name__,
                sqlite_code=getattr(exc,'sqlite_errorcode',None),sqlite_name=getattr(exc,'sqlite_errorname',None))
            raise
        finally:
            if db is not None:db.rollback();db.close()

    @contextmanager
    def tx(self, operation='write'):
        if self.schema != SCHEMA:
            raise RuntimeError('Historical controller is read-only; prepare a fresh schema-2 continuation.')
        db=None;begin=time.perf_counter();attempts=0;setup_attempts=0;acquired=None;setup_done=None;setup_wait=0.;local_wait=0.;owned=False;healthy=False;phase='local_writer_gate'
        def busy(exc):
            code=getattr(exc,'sqlite_errorcode',None)
            return isinstance(code,int) and code&255 in (sqlite3.SQLITE_BUSY,sqlite3.SQLITE_LOCKED)
        def pause():
            time.sleep((1+(os.getpid() ^ threading.get_ident() ^ time.monotonic_ns())%10)/1000)
        try:
            # SQLite has one writer. Queue this process's question threads before
            # opening connections instead of making all 24 threads busy-poll SQL.
            owned=self.write_lock.acquire(timeout=5)
            local_wait=time.perf_counter()-begin
            if not owned:raise TimeoutError('Local controller writer gate timed out.')
            phase='connection_setup'
            if self._write_pid!=os.getpid():
                self._write_db=None;self._write_pid=os.getpid()
            db=self._write_db
            # Opening a WAL database and setting synchronous can themselves need
            # schema/file locks. Keep both inside the same bounded, logged gate.
            while db is None:
                tick=time.perf_counter()
                try:
                    db=sqlite3.connect(self.path,timeout=.005,check_same_thread=False);db.row_factory=sqlite3.Row
                    db.execute('PRAGMA synchronous=FULL');self._write_db=db
                except sqlite3.OperationalError as exc:
                    if db is not None:db.close();db=None
                    if not busy(exc) or time.perf_counter()-begin>=5:raise
                    setup_attempts+=1;pause();setup_wait+=time.perf_counter()-tick
            setup_done=time.perf_counter();phase='begin'
            while True:
                try:
                    db.execute('BEGIN IMMEDIATE'); break
                except sqlite3.OperationalError as exc:
                    if not busy(exc) or time.perf_counter()-begin >= 5:
                        raise
                    attempts+=1;pause()
            acquired=time.perf_counter();phase='transaction'
            yield db
            commit=time.perf_counter();phase='commit';db.commit();healthy=True
            self.log('db_commit', seconds=time.perf_counter()-commit, sql_operation=operation)
        except BaseException as exc:
            if db is not None:
                try:db.rollback()
                except sqlite3.Error as secondary:self.log('db_rollback_error',error_type=type(secondary).__name__)
            self.log('db_error', sql_operation=operation, error_type=type(exc).__name__,
                sqlite_code=getattr(exc,'sqlite_errorcode',None),sqlite_name=getattr(exc,'sqlite_errorname',None),phase=phase)
            raise
        finally:
            end=time.perf_counter()
            if db is not None and not healthy:
                if self._write_db is db:self._write_db=None
                db.close()
            if owned:self.write_lock.release()
            self.log('db_transaction', seconds=end-acquired if acquired else 0., sql_operation=operation,
                setup_seconds=max(0.,(setup_done or end)-begin-setup_wait-local_wait),setup_wait_seconds=setup_wait,local_wait_seconds=local_wait,
                lock_seconds=(acquired or end)-(setup_done or end)+setup_wait+local_wait,
                busy_attempts=attempts,setup_busy_attempts=setup_attempts)

    def close(self):
        """After draining, explicitly release this process's idle writer handle."""
        with self.write_lock:
            if self._write_db is not None:self._write_db.close();self._write_db=None

    def encode(self, value):
        if self.schema != SCHEMA:
            raise RuntimeError('Historical controller is read-only; no evidence may be published.')
        raw=dumps(value).encode(); h=hashlib.sha256(raw).hexdigest()
        start=time.perf_counter()
        durable_file(self.root/'evidence'/h[:2]/(h+'.json'),raw)
        self.log('evidence_fsync',seconds=time.perf_counter()-start,bytes=len(raw))
        return '@sha256:'+h

    def decode(self, value):
        if value is None: return None
        if value.startswith('@sha256:'):
            h=value[8:]
            if len(h)!=64 or any(c not in '0123456789abcdef' for c in h):
                raise RuntimeError('Invalid evidence pointer.')
            path=self.root/'evidence'/h[:2]/(h+'.json')
            try: raw=path.read_bytes()
            except FileNotFoundError as exc: raise RuntimeError('Missing paid evidence; never regenerate.') from exc
            if hashlib.sha256(raw).hexdigest()!=h: raise RuntimeError('Evidence corrupt.')
            return json.loads(raw)
        return json.loads(value)

    def export_call(self, row):
        row=dict(row)
        for key in ('request','completion'):
            if row[key] is not None: row[key]=dumps(self.decode(row[key]))
        return row

    def event(self, db, kind, **fields):
        last=db.execute('SELECT sha256 FROM events ORDER BY id DESC LIMIT 1').fetchone()
        previous=last[0] if last else None; body=dict(kind=kind,**fields)
        db.execute('INSERT INTO events(previous,body,sha256) VALUES(?,?,?)',
            (previous,dumps(body),object_hash([previous,body])))

    def verify(self, *, method=None):
        """Consistent read snapshot; no writer reservation or evidence mutation."""
        with self.read() as db:
            if db.execute('PRAGMA integrity_check').fetchone()[0]!='ok': raise RuntimeError('Controller corrupt.')
            previous=None; dispatches={}; completions={}; expected=set(); outcomes={}; memos={}; scores={}; cancelled=set(); actual={}; projected={}; requests={}; last_start={m:0 for m in METHODS}
            for row in db.execute('SELECT * FROM events ORDER BY id'):
                body=json.loads(row['body'])
                if row['previous']!=previous or object_hash([previous,body])!=row['sha256']:
                    raise RuntimeError('Controller event chain corrupt.')
                previous=row['sha256']; kind=body['kind']
                if kind in ('dispatch','import_response','import_failure','actual_dispatch','response','cancelled_pre_dispatch'):
                    k=(body['method'],body['slot']);old_state=projected.get(k)
                    allowed={'dispatch':(None,'imported_failure'),'import_response':(None,),
                        'import_failure':(None,),'actual_dispatch':('dispatched',),
                        'response':('dispatched',),'cancelled_pre_dispatch':('dispatched',)}[kind]
                    if old_state not in allowed:raise RuntimeError('Invalid call event state transition.')
                    if kind in ('actual_dispatch','response','cancelled_pre_dispatch') and body.get('lease')!=dispatches[k]['lease']:
                        raise RuntimeError('Call event lease mismatch.')
                    if kind=='actual_dispatch' and k in actual:raise RuntimeError('Duplicate actual dispatch event.')
                    if kind=='cancelled_pre_dispatch' and k in actual:raise RuntimeError('Cancelled actual dispatch event.')
                if kind in ('dispatch','import_response','import_failure'): expected.add((body['method'],body['slot']))
                if kind in ('dispatch','import_response','import_failure'):
                    requests[(body['method'],body['slot'])]=body['request_hash']
                    projected[(body['method'],body['slot'])]={'dispatch':'dispatched','import_response':'response','import_failure':'imported_failure'}[kind]
                if kind=='dispatch':
                    dispatches[(body['method'],body['slot'])]=body;last_start[body['method']]=body['time']
                if kind=='actual_dispatch':
                    actual[(body['method'],body['slot'])]=body;last_start[body['method']]=body['time']
                if kind=='cancelled_pre_dispatch':
                    cancelled.add((body['method'],body['slot'],body['lease']));projected[(body['method'],body['slot'])]='cancelled'
                if kind=='response':projected[(body['method'],body['slot'])]='response' if body.get('safe',True) else 'unsafe'
                if kind in ('response','import_response'): completions[(body['method'],body['slot'])]=body
                if kind=='outcome': outcomes[(body['method'],body['key'])]=body['sha256']
                if kind=='memo': memos[(body['method'],body['key'])]=body['value_sha256']
                if kind=='score': scores[(body['method'],body['key'])]=body['sha256']
            if expected!={(r['method'],r['slot']) for r in db.execute('SELECT method,slot FROM calls')}:
                raise RuntimeError('Missing call/event evidence; do not regenerate.')
            initial={r['method']:r for r in self.identity['initial_methods']}
            sums={m:dict(known=r['known'],held=r['held'],dispatched=0) for m,r in initial.items()}
            for row in db.execute('SELECT * FROM calls'):
                key=(row['method'],row['slot']); request=self.decode(row['request'])
                if projected.get(key)!=row['state'] or requests.get(key)!=row['request_hash']:
                    raise RuntimeError('Call state/request event projection mismatch.')
                if row['state']=='cancelled' and (row['method'],row['slot'],row['lease']) not in cancelled:
                    raise RuntimeError('Unbound cancelled admission.')
                if request is not None and request_hash(row['method'],request)!=row['request_hash']:
                    raise RuntimeError('Controller request hash mismatch.')
                if row['started'] is not None:
                    d=dispatches.get(key)
                    if not d or d['lease']!=row['lease'] or d['request_hash']!=row['request_hash']:
                        raise RuntimeError('Saved dispatch/event binding mismatch.')
                    if (row['input_bound']!=d['bound'] or row['tokens']!=d['tokens'] or row['reservation']!=d['bound']*150+2048*600):
                        raise RuntimeError('Reservation/event binding mismatch.')
                    if row['started']!=actual.get(key,d)['time']:
                        raise RuntimeError('Dispatch timestamp/event mismatch.')
                    sums[row['method']]['dispatched']+=1
                    if row['state']!='cancelled': sums[row['method']]['held']+=row['reservation']
                if row['state']=='response':
                    raw_completion=self.decode(row['completion'])
                    value=validate_completion(MethodCompletion(**raw_completion))
                    if value.model!=MODEL or not validate_usage(value.usage): raise RuntimeError('Unsafe saved response.')
                    if key not in completions or completions[key]['completion_sha256']!=object_hash(raw_completion):
                        raise RuntimeError('Saved response/event binding mismatch.')
                    if row['started'] is not None:
                        sums[row['method']]['held']-=row['reservation']; sums[row['method']]['known']+=cost(value.usage)
            for row in db.execute('SELECT * FROM methods'):
                seed=initial[row['name']]; totals=sums[row['name']]
                if row['last_start']!=last_start[row['name']]:raise RuntimeError('Method dispatch-clock cache mismatch.')
                if any(row[k]!=seed[k] for k in ('budget','cap','base_calls')) or any(row[k]!=totals[k] for k in ('known','held')):
                    raise RuntimeError('Cumulative accounting/event mismatch.')
                if self.schema==SCHEMA:
                    c=db.execute('SELECT * FROM counts WHERE name=?',(row['name'],)).fetchone()
                    if c['dispatched']!=totals['dispatched']: raise RuntimeError('Physical-call counter mismatch.')
                    if c['last_dispatch']!=max((v['time'] for k,v in actual.items() if k[0]==row['name']),default=0):raise RuntimeError('Actual-dispatch cache mismatch.')
                    for field,sql in [('committed','SELECT count(*) FROM outcomes WHERE method=?'),
                        ('scored','SELECT count(*) FROM outcomes WHERE method=? AND score IS NOT NULL')]:
                        if c[field]!=db.execute(sql,(row['name'],)).fetchone()[0]: raise RuntimeError('Outcome counter mismatch.')
            if self.schema==SCHEMA:
                marks={(r['lease'],r['time']) for r in db.execute('SELECT * FROM dispatch_marks')}
                if marks!={(r['lease'],r['time']) for r in actual.values()}:raise RuntimeError('Actual-dispatch marker/event mismatch.')
                indexes={r['name'] for r in db.execute("SELECT name FROM sqlite_master WHERE type='index'")}
                if not {'calls_window','calls_method_window','calls_unresolved','outcomes_unscored'}<=indexes:raise RuntimeError('Controller scheduling index missing.')
            if json.loads(db.execute('SELECT value FROM meta WHERE key="pool"').fetchone()[0]) not in (self.identity['initial_pool'],[3000,1200000]):
                raise RuntimeError('Unreviewed shared rate ceiling.')
            if set(outcomes)!={(r['method'],r['key']) for r in db.execute('SELECT method,key FROM outcomes')}:
                raise RuntimeError('Missing committed outcome; do not regenerate.')
            if set(memos)!={(r['method'],r['key']) for r in db.execute('SELECT method,key FROM memos WHERE state="done"')}:raise RuntimeError('Missing committed local/tool evidence.')
            for row in db.execute('SELECT * FROM memos WHERE state="done" AND (? IS NULL OR method=?)',(method,method)):
                if memos.get((row['method'],row['key']))!=object_hash(json.loads(row['value'])):
                    raise RuntimeError('Local artifact/event binding mismatch.')
            for row in db.execute('SELECT * FROM outcomes WHERE (? IS NULL OR method=?)',(method,method)):
                key=(row['method'],row['key']); value=json.loads(row['value'])
                if object_hash(value)!=row['sha256'] or outcomes[key]!=row['sha256']: raise RuntimeError('Outcome corrupt.')
                if (key in scores)!=(row['score'] is not None):raise RuntimeError('Missing committed score evidence.')
                if row['score'] is not None:
                    score=json.loads(row['score'])
                    if scores.get(key)!=object_hash(score): raise RuntimeError('Score/event binding mismatch.')
                    if score.get('outcome_sha256',row['sha256'])!=row['sha256']: raise RuntimeError('Score/outcome mismatch.')
            if db.execute('SELECT count(*) FROM calls WHERE state NOT IN ("response","imported_failure","cancelled") AND (? IS NULL OR method=?)',(method,method)).fetchone()[0]:
                raise RuntimeError('Unresolved dispatch evidence; explicit recovery required.')
            if db.execute('SELECT count(*) FROM memos WHERE state!="done" AND (? IS NULL OR method=?)',(method,method)).fetchone()[0]:
                raise RuntimeError('Unresolved local/tool operation; inspect before replay.')

    def halt(self, method, reason, *, global_stop=False):
        with self.tx('halt') as db:
            db.execute('UPDATE methods SET halt=COALESCE(halt,?) WHERE name=?',(reason,method))
            if global_stop: db.execute('UPDATE meta SET value=? WHERE key="global_halt"',(dumps(reason),))
            self.event(db,'halt',method=method,reason=reason,global_stop=global_stop)

    def cached(self, method, slot, request):
        with self.read() as db:
            row=db.execute('SELECT request_hash,state,completion FROM calls WHERE method=? AND slot=?',(method,slot)).fetchone()
        if not row: return None
        if row['request_hash']!=request_hash(method,request): raise ValueError('Replay request changed; no regeneration.')
        if row['state']=='response': return MethodCompletion(**self.decode(row['completion']))
        if row['state']!='imported_failure': raise RuntimeError('Unresolved request; no automatic retry.')
        return None

    def active(self, db, now):
        # Disjoint indexed branches: old unresolved calls must never expire.
        return list(db.execute('SELECT method,tokens,started FROM calls WHERE started>? '
            'UNION ALL SELECT method,tokens,started FROM calls WHERE started<=? AND state!="response"',
            (now-60,now-60)))

    def window_stats(self,db,now):
        # Aggregate once in SQLite instead of rescanning the active calls for
        # every waiting worker. The disjoint branches retain old unresolved calls.
        rows=db.execute('SELECT method,count(*) AS n,sum(tokens) AS tokens,'
            'min(CASE WHEN started+60>? THEN started+60 END) AS next_release FROM ('
            'SELECT method,tokens,started FROM calls WHERE started>? UNION ALL '
            'SELECT method,tokens,started FROM calls WHERE started<=? AND state!="response") GROUP BY method',
            (now,now-60,now-60))
        return {r['method']:dict(r) for r in rows}

    def try_admit(self, method, slot, request, bound, *, guard=lambda:None):
        guard()
        if type(bound) is not int or bound < 0: raise ValueError('Invalid input bound.')
        if self.telemetry_failed: raise RuntimeError('Telemetry failed; admission stopped.')
        tokens=bound+2048; reserve=bound*150+2048*600
        if tokens>200000 or tokens>self.pool()[1]: raise ValueError('Single request exceeds token allowance.')
        if bound+2048>128000: raise ValueError('Context envelope exceeded.')
        encoded=self.encode(request); h=request_hash(method,request)
        with self.tx('admit') as db:
            now=self.clock(); global_stop=json.loads(db.execute('SELECT value FROM meta WHERE key="global_halt"').fetchone()[0])
            m=db.execute('SELECT * FROM methods WHERE name=?',(method,)).fetchone()
            if global_stop or m['halt']: raise RuntimeError('Dispatch halted: '+str(global_stop or m['halt']))
            last=json.loads(db.execute('SELECT value FROM meta WHERE key="last_clock"').fetchone()[0])
            if now<last: raise RuntimeError('Clock moved backwards.')
            db.execute('UPDATE meta SET value=? WHERE key="last_clock"',(dumps(now),))
            row=db.execute('SELECT state,request_hash FROM calls WHERE method=? AND slot=?',(method,slot)).fetchone()
            if row and row['state']!='imported_failure': raise RuntimeError('Duplicate or unresolved dispatch.')
            if row and row['request_hash']!=h: raise ValueError('Replacement request changed.')
            count=db.execute('SELECT dispatched FROM counts WHERE name=?',(method,)).fetchone()[0]
            if m['base_calls']+count>=m['cap'] or m['known']+m['held']+reserve>m['budget']:
                raise RuntimeError('Cumulative budget/call cap reached.')
            stats=self.window_stats(db,now);local=stats.get(method,dict(n=0,tokens=0))
            rpm,tpm=json.loads(db.execute('SELECT value FROM meta WHERE key="pool"').fetchone()[0])
            db.execute('INSERT INTO waiting VALUES(?,?,?,?,?) ON CONFLICT(method,slot) DO UPDATE SET tokens=excluded.tokens,touched=excluded.touched',
                (method,slot,now,now,tokens))
            total=sum(s['tokens'] for s in stats.values());active_count=sum(s['n'] for s in stats.values());eligible=[]
            for w in db.execute('SELECT w.*,m.last_start FROM waiting w JOIN methods m ON m.name=w.method WHERE m.halt IS NULL'):
                used=stats.get(w['method'],dict(n=0,tokens=0))
                if now-w['touched']<10 and used['n']<500 and used['tokens']+w['tokens']<=200000 and now-w['last_start']>=.12 and total+w['tokens']<=tpm:
                    eligible.append(w)
            turn=min(eligible,key=lambda x:(x['last_start'],x['since'],x['method'],x['slot'])) if eligible else None
            if active_count>=rpm or total+tokens>tpm or local['n']>=500 or local['tokens']+tokens>200000 or now-m['last_start']<.12 or turn is None or (turn['method'],turn['slot'])!=(method,slot):
                earliest=min((s['next_release']-now for s in stats.values() if s['next_release'] is not None),default=.1)
                self.local.delay=min(.5,max(.02,min(earliest,.12-(now-m['last_start'])) if now-m['last_start']<.12 else earliest))
                return None
            lease=uuid.uuid4().hex
            db.execute('INSERT OR REPLACE INTO calls VALUES(?,?,?,?,?,?,?,?,?,?,?)',
                (method,slot,h,encoded,'dispatched',None,reserve,bound,tokens,now,lease))
            db.execute('UPDATE methods SET held=held+?,last_start=? WHERE name=?',(reserve,now,method))
            db.execute('DELETE FROM waiting WHERE method=? AND slot=?',(method,slot))
            self.event(db,'dispatch',method=method,slot=slot,request_hash=h,bound=bound,tokens=tokens,lease=lease,time=now)
            return lease

    def dispatch(self, method, slot, lease):
        """Refresh reservation at actual invocation; never age it from admission."""
        with self.tx('actual_dispatch') as db:
            row=db.execute('SELECT * FROM calls WHERE method=? AND slot=?',(method,slot)).fetchone()
            if not row or row['lease']!=lease or row['state']!='dispatched': raise RuntimeError('Unmatched dispatch lease.')
            now=self.clock()
            if now<json.loads(db.execute('SELECT value FROM meta WHERE key="last_clock"').fetchone()[0]):
                raise RuntimeError('Clock moved backwards.')
            if db.execute('SELECT 1 FROM dispatch_marks WHERE lease=?',(lease,)).fetchone():
                raise RuntimeError('Dispatch already recorded; never invoke provider twice.')
            last=db.execute('SELECT last_dispatch FROM counts WHERE name=?',(method,)).fetchone()[0]
            if now-last<.12: return False
            db.execute('UPDATE calls SET started=? WHERE method=? AND slot=?',(now,method,slot))
            db.execute('UPDATE counts SET last_dispatch=? WHERE name=?',(now,method))
            db.execute('UPDATE methods SET last_start=? WHERE name=?',(now,method))
            db.execute('INSERT INTO dispatch_marks VALUES(?,?)',(lease,now))
            self.event(db,'actual_dispatch',method=method,slot=slot,lease=lease,time=now)
            return True

    def cancel_admission(self, method, slot, lease):
        """Only a proven pre-invocation guard failure can cancel a reservation."""
        with self.tx('cancel_pre_dispatch') as db:
            row=db.execute('SELECT * FROM calls WHERE method=? AND slot=?',(method,slot)).fetchone()
            if not row or row['lease']!=lease or row['state']!='dispatched' or db.execute('SELECT 1 FROM dispatch_marks WHERE lease=?',(lease,)).fetchone():
                raise RuntimeError('Cannot cancel an actual/ambiguous dispatch.')
            db.execute('UPDATE methods SET held=held-? WHERE name=?',(row['reservation'],method))
            db.execute('UPDATE calls SET state="cancelled",started=NULL WHERE method=? AND slot=?',(method,slot))
            self.event(db,'cancelled_pre_dispatch',method=method,slot=slot,lease=lease)

    def pool(self):
        with self.read() as db: return json.loads(db.execute('SELECT value FROM meta WHERE key="pool"').fetchone()[0])

    def finish(self, method, slot, lease, result):
        # Response publication precedes SQL and survives any subsequent failure.
        value=asdict(result); completion_sha256=object_hash(value);encoded=self.encode(value)
        inbox=self.root/'inbox'/(lease+'.json')
        durable_file(inbox,(dumps(dict(method=method,slot=slot,lease=lease,completion=encoded))+'\n').encode())
        validate_completion(result)
        with self.tx('finish') as db:
            row=db.execute('SELECT * FROM calls WHERE method=? AND slot=?',(method,slot)).fetchone()
            if not row or row['lease']!=lease: raise RuntimeError('Unmatched completion.')
            if row['state']=='response':
                if row['completion']!=encoded: raise RuntimeError('Conflicting completion.')
                return
            if row['state']!='dispatched': raise RuntimeError('Unmatched completion.')
            safe=(validate_usage(result.usage) and result.model==MODEL and result.finish_reason in ['stop','length','content_filter'] and result.usage['input_tokens']<=row['input_bound'] and result.usage['output_tokens']<=2048)
            db.execute('UPDATE calls SET state=?,completion=? WHERE method=? AND slot=?',('response' if safe else 'unsafe',encoded,method,slot))
            if safe: db.execute('UPDATE methods SET known=known+?,held=held-? WHERE name=?',(cost(result.usage),row['reservation'],method))
            self.event(db,'response',method=method,slot=slot,lease=lease,completion_sha256=completion_sha256,safe=safe)
            if not safe: db.execute('UPDATE meta SET value=? WHERE key="global_halt"',(dumps('unsafe_response'),))
        if not safe: raise RuntimeError('Usage/model/bound violation; response preserved, admission stopped.')

    def reconcile_inbox(self):
        count=0
        for path in sorted((self.root/'inbox').glob('*.json')):
            row=json.loads(path.read_text())
            if path.stem!=row['lease']: raise RuntimeError('Inbox lease mismatch.')
            self.finish(row['method'],row['slot'],row['lease'],MethodCompletion(**self.decode(row['completion'])))
            count+=1
        return count

    def memo(self, method, key, payload, calculate):
        h=object_hash(payload)
        with self.read() as db: row=db.execute('SELECT * FROM memos WHERE method=? AND key=?',(method,key)).fetchone()
        if row:
            if row['request_hash']!=h or row['state']!='done': raise RuntimeError('Changed or unresolved local operation.')
            return json.loads(row['value'])
        with self.tx('memo_intent') as db:
            db.execute('INSERT INTO memos VALUES(?,?,?,?,?)',(method,key,h,None,'started'))
        start=time.perf_counter(); value=calculate(); encoded=dumps(value)
        self.log('local_operation',seconds=time.perf_counter()-start,method=method,key_hash=object_hash(key))
        with self.tx('memo_finish') as db:
            db.execute('UPDATE memos SET value=?,state="done" WHERE method=? AND key=?',(encoded,method,key))
            self.event(db,'memo',method=method,key=key,request_hash=h,value_sha256=object_hash(value))
        return value

    def outcome(self, method, key, value):
        h=object_hash(value); encoded=dumps(value)
        with self.tx('outcome') as db:
            row=db.execute('SELECT sha256 FROM outcomes WHERE method=? AND key=?',(method,key)).fetchone()
            if row and row[0]!=h: raise RuntimeError('Outcome already committed with different content.')
            if not row:
                db.execute('INSERT INTO outcomes VALUES(?,?,?,?,NULL)',(method,key,encoded,h))
                self.event(db,'outcome',method=method,key=key,sha256=h)

    def outcomes(self, method):
        with self.read() as db: return {r['key']:json.loads(r['value']) for r in db.execute('SELECT key,value FROM outcomes WHERE method=?',(method,))}

    def score(self, method, key, score):
        encoded=dumps(score)
        with self.tx('score') as db:
            row=db.execute('SELECT score FROM outcomes WHERE method=? AND key=?',(method,key)).fetchone()
            if not row: raise ValueError('Score before outcome commitment.')
            if row[0] is not None:
                if json.loads(row[0])!=score: raise ValueError('Score already committed.')
                return
            db.execute('UPDATE outcomes SET score=? WHERE method=? AND key=?',(encoded,method,key))
            self.event(db,'score',method=method,key=key,sha256=object_hash(score))

    def claim_score(self, method, key):
        lease=str(os.getpid())+':'+uuid.uuid4().hex
        with self.tx('score_claim') as db:
            row=db.execute('SELECT score FROM outcomes WHERE method=? AND key=?',(method,key)).fetchone()
            if not row or row['score'] is not None: return None
            if db.execute('SELECT 1 FROM scoring WHERE method=? AND key=?',(method,key)).fetchone(): return None
            db.execute('INSERT INTO scoring VALUES(?,?,?)',(method,key,lease))
        return lease

    def release_score(self, method, key, lease):
        with self.tx('score_release') as db:
            db.execute('DELETE FROM scoring WHERE method=? AND key=? AND lease=?',(method,key,lease))

    def status(self):
        with self.read() as db:
            result={r['name']:dict(r) for r in db.execute('SELECT * FROM methods')}
            for method,row in result.items():
                if self.schema==SCHEMA:
                    c=db.execute('SELECT * FROM counts WHERE name=?',(method,)).fetchone()
                    row.update(committed=c['committed'],scored=c['scored'])
                else:
                    row['committed']=db.execute('SELECT count(*) FROM outcomes WHERE method=?',(method,)).fetchone()[0]
                    row['scored']=db.execute('SELECT count(*) FROM outcomes WHERE method=? AND score IS NOT NULL',(method,)).fetchone()[0]
            return result
