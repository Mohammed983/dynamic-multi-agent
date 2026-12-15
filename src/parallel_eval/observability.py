"""Safe error detail for production runners without recording exception payloads."""
import sys
from pathlib import Path
import traceback


def instrument_errors(broker):
    if getattr(broker,'safe_errors_instrumented',False):return broker
    original=broker.log
    def log(operation,**fields):
        exc=sys.exc_info()[1]
        if exc is not None and ('error' in operation or 'failure' in operation):
            fields['frames']=[dict(file=Path(f.filename).name,line=f.lineno,function=f.name)
                              for f in traceback.extract_tb(exc.__traceback__)]
            code=getattr(exc,'sqlite_errorcode',None)
            fields['safe_message']={5:'database is locked',6:'database table is locked',13:'database or disk is full'}.get(code,'operation failed; raw exception payload withheld')
        original(operation,**fields)
    broker.log=log;broker.safe_errors_instrumented=True
    return broker
