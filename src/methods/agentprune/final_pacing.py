"""Single-worker final pacing with verified replay and incremental rolling state.

The run writer lock excludes concurrent evaluators. A durable head/byte count
rejects missing history; reload verifies every reservation and its hash chain.
"""
from collections import deque
import fcntl
import json
import math
import os
from pathlib import Path
from .artifacts import identity, read, seal, verified, write
from .pacing import RateGate


def initialize(root, run_id, config):
    gate = RateGate(root, run_id, config)
    (Path(root)/'rate_reservations.jsonl').touch(exist_ok=False)
    write(Path(root)/'rate_head.json',seal(dict(binding=gate.binding,count=0,previous=None,bytes=0)))


class FinalRateGate(RateGate):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.path = self.root/'rate_reservations.jsonl'
        self.head_path = self.root/'rate_head.json'
        if not self.path.is_file() or not self.head_path.is_file():
            raise ValueError('Missing final rate history/head; preserve evidence.')
        data = self.path.read_bytes()
        if data and not data.endswith(b'\n'):
            raise ValueError('Partial final rate history.')
        self.recent, self.previous, self.count, self.bytes, self.last_time = deque(), None, 0, len(data), None
        for line in data.splitlines():
            row = verified(json.loads(line))
            if (row['binding']!=self.binding or row['previous']!=self.previous
                    or type(row['tokens']) is not int or row['tokens']<1
                    or type(row['time']) not in (int,float) or not math.isfinite(row['time'])
                    or self.last_time is not None and row['time']<self.last_time):
                raise ValueError('Final rate history identity/chain mismatch.')
            self.recent.append(row)
            self.previous, self.last_time = identity(row), row['time']
            self.count+=1
        self._check_head()

    def head(self):
        return dict(binding=self.binding,count=self.count,previous=self.previous,bytes=self.bytes)

    def _check_head(self):
        if not self.path.is_file() or self.path.stat().st_size!=self.bytes or verified(read(self.head_path))!=self.head():
            raise ValueError('Final rate history/head changed; no dispatch.')

    def admit(self,prompt,guard):
        tokens = len(prompt.encode())+1024+self.config.max_output_tokens
        if tokens>self.config.reserved_tokens_per_minute:
            raise RuntimeError('One request exceeds the reserved token-rate allowance.')
        while True:
            guard()
            with (self.root/'rate_gate.lock').open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                self._check_head()
                now=self.clock()
                if self.last_time is not None and now<self.last_time:
                    raise RuntimeError('Clock moved behind final rate history.')
                while self.recent and self.recent[0]['time']<=now-60:
                    self.recent.popleft()
                delay=max(0.,self.last_time+self.config.minimum_interval_seconds-now) if self.last_time is not None else 0.
                if len(self.recent)>=self.config.requests_per_minute:
                    delay=max(delay,self.recent[-self.config.requests_per_minute]['time']+60-now)
                used=sum(row['tokens'] for row in self.recent)
                if used+tokens>self.config.reserved_tokens_per_minute:
                    for row in self.recent:
                        used-=row['tokens']
                        if used+tokens<=self.config.reserved_tokens_per_minute:
                            delay=max(delay,row['time']+60-now)
                            break
                if delay<=0:
                    guard()
                    stamp=self.clock()
                    if stamp<now:
                        raise RuntimeError('Clock moved during rate admission.')
                    row=dict(binding=self.binding,previous=self.previous,time=stamp,tokens=tokens)
                    line=(json.dumps(seal(row),allow_nan=False)+'\n').encode()
                    with self.path.open('ab') as stream:
                        stream.write(line);stream.flush();os.fsync(stream.fileno())
                    self.recent.append(row)
                    self.previous,self.last_time=identity(row),stamp
                    self.count+=1;self.bytes+=len(line)
                    write(self.head_path,seal(self.head()))
                    return stamp
            self.sleep(min(delay+1e-6,60.))
