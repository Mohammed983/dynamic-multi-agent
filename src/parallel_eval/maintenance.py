"""Explicit local response reconciliation without generation or halt clearing."""
from pathlib import Path

from .broker import Broker
from .preparation import load
from ..method_execution import writer


def reconcile_saved(output):
    output=Path(output).resolve();packet=load(output)
    if packet.get('schema')!=2 or packet.get('purpose')!='final_accuracy_continuation':
        raise ValueError('Local recovery requires a current repaired accuracy packet.')
    if list(output.glob('**/writer.lock')):
        raise RuntimeError('A writer lock remains; inspect its owner before local recovery. No lock is removed automatically.')
    with writer(output/'supervisor'):
        own=output/'supervisor/writer.lock'
        if any(p!=own for p in output.glob('**/writer.lock')):raise RuntimeError('A method writer lock remains; drain before local recovery.')
        broker=Broker(output)
        with broker.read() as db:before=db.execute('SELECT count(*) FROM events').fetchone()[0]
        inspected=broker.reconcile_inbox()
        # An unspooled/unsafe dispatch or incomplete tool remains a blocking error.
        broker.verify()
        with broker.read() as db:after=db.execute('SELECT count(*) FROM events').fetchone()[0]
    return dict(purpose='saved_response_local_reconciliation',plan_id=packet['plan_id'],
        saved_inboxes_inspected=inspected,new_accounting_events=after-before,methods=broker.status(),
        provider_calls_made=0,funding_receipts_created=0,halts_cleared=False)
