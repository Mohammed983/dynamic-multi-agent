"""Bounded subprocess I/O. Launching a process is not a code security sandbox."""
import os
import selectors
import signal
import subprocess
from time import monotonic


def run_bounded(command: list[str], payload: bytes, timeout: float, output_limit: int,
                *, process_group: bool = False, cwd=None, env=None) -> dict:
    start = monotonic()
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, start_new_session=process_group, cwd=cwd, env=env)
    buffers = {'stdout': bytearray(), 'stderr': bytearray()}
    offset, failure = 0, None
    selector = selectors.DefaultSelector()
    for stream, name in ((process.stdout, 'stdout'), (process.stderr, 'stderr')):
        os.set_blocking(stream.fileno(), False)
        selector.register(stream, selectors.EVENT_READ, name)
    os.set_blocking(process.stdin.fileno(), False)
    if payload:
        selector.register(process.stdin, selectors.EVENT_WRITE, 'stdin')
    else:
        process.stdin.close()
    try:
        while selector.get_map():
            remaining = timeout - (monotonic() - start)
            if remaining <= 0:
                failure = 'timeout'
                break
            for key, _ in selector.select(min(remaining, .1)):
                if key.data == 'stdin':
                    try:
                        offset += os.write(key.fd, payload[offset:offset + 8192])
                    except BrokenPipeError:
                        offset = len(payload)
                    if offset >= len(payload):
                        selector.unregister(key.fileobj)
                        key.fileobj.close()
                else:
                    chunk = os.read(key.fd, 8192)
                    if not chunk:
                        selector.unregister(key.fileobj)
                        key.fileobj.close()
                    else:
                        used = sum(map(len, buffers.values()))
                        buffers[key.data].extend(chunk[:max(0, output_limit - used)])
                        if used + len(chunk) > output_limit:
                            failure = 'output_limit'
                            break
            if failure:
                break
        if failure is None:
            try:
                process.wait(timeout=max(.001, timeout - (monotonic() - start)))
            except subprocess.TimeoutExpired:
                failure = 'timeout'
    finally:
        if process_group:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        elif process.poll() is None:
            process.kill()
        process.wait()
        selector.close()
        for stream in (process.stdin, process.stdout, process.stderr):
            if not stream.closed:
                stream.close()
    return {'returncode': process.returncode, 'failure': failure,
            **{k: bytes(v).decode('utf-8', errors='replace') for k, v in buffers.items()},
            'latency': monotonic() - start}
