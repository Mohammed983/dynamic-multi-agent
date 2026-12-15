"""Explicit scoring-only lease recovery; never retry generation or public tools."""
import os


def recover_dead_scorers(broker):
    with broker.read() as db:rows=list(db.execute('SELECT * FROM scoring'))
    recovered=0
    for row in rows:
        try:pid=int(row['lease'].split(':',1)[0])
        except (TypeError,ValueError):raise RuntimeError('Invalid scoring lease; inspect before recovery.')
        try:os.kill(pid,0)
        except ProcessLookupError:pass
        except PermissionError:raise RuntimeError('Cannot verify scoring owner is dead; lease retained.')
        else:raise RuntimeError('A scoring owner is still active; no duplicate scoring allowed.')
        with broker.tx('scoring_only_recovery') as db:
            saved=db.execute('SELECT sha256 FROM outcomes WHERE method=? AND key=?',(row['method'],row['key'])).fetchone()
            if not saved:raise RuntimeError('Scoring lease has no committed outcome.')
            db.execute('DELETE FROM scoring WHERE method=? AND key=? AND lease=?',(row['method'],row['key'],row['lease']))
            broker.event(db,'scoring_only_recovery',method=row['method'],key=row['key'],lease=row['lease'],outcome_sha256=saved['sha256'])
            recovered+=1
    return recovered
