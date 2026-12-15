"""Content-free operational spans; separate files keep telemetry off the SQL lock."""
from contextlib import contextmanager
import contextvars
import json
import os
from pathlib import Path
import threading
import time
import traceback
import uuid

context = contextvars.ContextVar('execution_span', default={})


class Telemetry:
    def __init__(self, root, *, enabled=True):
        self.root = Path(root)
        self.enabled = enabled
        self.lock = threading.Lock()

    def emit(self, operation, *, seconds=None, **fields):
        if not self.enabled:
            return
        row = dict(schema=1, operation=operation, pid=os.getpid(),
                   thread=threading.get_ident(), utc=time.time(),
                   monotonic_ns=time.perf_counter_ns())
        row.update(context.get()); row.update(fields)
        if seconds is not None:
            row['seconds'] = seconds
        raw = json.dumps(row, sort_keys=True, allow_nan=False) + '\n'
        self.root.mkdir(parents=True, exist_ok=True)
        with self.lock, (self.root / f'{os.getpid()}.jsonl').open('a') as f:
            f.write(raw)

    @contextmanager
    def span(self, operation, **fields):
        start = time.perf_counter()
        parent = context.get()
        token = context.set(dict(parent, parent_span=parent.get('span_id'), span_id=uuid.uuid4().hex))
        try:
            yield
        finally:
            try:
                self.emit(operation, seconds=time.perf_counter()-start, **fields)
            finally:
                context.reset(token)

    def error(self, operation, exc, **fields):
        # Neither exception text nor frame locals are safe for SDK/tool failures.
        # SQLite names/codes and constant error category suffice for diagnosis.
        self.emit(operation, error_type=type(exc).__name__,
                  sqlite_code=getattr(exc, 'sqlite_errorcode', None),
                  sqlite_name=getattr(exc, 'sqlite_errorname', None),
                  http_status=getattr(exc, 'status', None),
                  frames=[dict(file=Path(f.filename).name, line=f.lineno, function=f.name)
                          for f in traceback.extract_tb(exc.__traceback__)], **fields)
