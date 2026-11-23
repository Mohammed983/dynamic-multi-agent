"""Trusted container entrypoint. Candidate execution only occurs inside this image."""
import json
import math
import os
import secrets
import sys

sys.path.insert(0, '/opt/evaluator')
from bounded_process import run_bounded


def main():
    raw = sys.stdin.buffer.read(262145)
    if len(raw) > 262144:
        raise ValueError('Evaluation job too large.')
    job = json.loads(raw)
    nonce = secrets.token_hex(24)
    candidate = job['prompt'] + job['continuation']
    # Compile candidate separately so SyntaxError and assertion/runtime failures
    # remain distinguishable. No function is called before the official check.
    harness = ('import resource, signal\n'
               f'resource.setrlimit(resource.RLIMIT_CPU, ({math.ceil(job["timeout"]) + 1}, {math.ceil(job["timeout"]) + 1}))\n'
               'def _timeout(*args):\n    raise TimeoutError("candidate execution timeout")\n'
               'signal.signal(signal.SIGALRM, _timeout)\n'
               f'signal.setitimer(signal.ITIMER_REAL, {job["timeout"]!r})\n'
               'try:\n'
               f'    _candidate = compile({candidate!r}, "<candidate>", "exec")\n'
               'except SyntaxError:\n'
               f'    print({nonce!r} + ":syntax_error")\n'
               'else:\n'
               '    try:\n'
               '        _scope = {}\n'
               '        exec(_candidate, _scope)\n'
               f'        exec(compile({job["test"]!r}, "<tests>", "exec"), _scope)\n'
               f'        _scope["check"](_scope[{job["entry_point"]!r}])\n'
               '    except AssertionError:\n'
               f'        print({nonce!r} + ":assertion_failure")\n'
               '    except TimeoutError:\n'
               f'        print({nonce!r} + ":timeout")\n'
               '    except MemoryError:\n'
               f'        print({nonce!r} + ":resource_limit")\n'
               '    except BaseException:\n'
               f'        print({nonce!r} + ":runtime_error")\n'
               '    else:\n'
               f'        print({nonce!r} + ":passed")\n')
    result = run_bounded([sys.executable, '-I', '-'], harness.encode(), job['timeout'] + 1,
                         job['output_limit'], process_group=True, cwd='/tmp',
                         env={'PATH': '/usr/local/bin:/usr/bin:/bin', 'PYTHONDONTWRITEBYTECODE': '1'})
    if result['failure']:
        status = result['failure']
    else:
        markers = [s.split(':', 1)[1] for s in result['stdout'].splitlines() if s.startswith(nonce + ':')]
        status = markers[-1] if markers and result['returncode'] == 0 else 'resource_limit' if result['returncode'] in (-9, 137) else 'runtime_error'
    if status not in {'passed', 'syntax_error', 'assertion_failure', 'runtime_error', 'timeout', 'resource_limit', 'output_limit'}:
        status = 'runtime_error'
    print(json.dumps({'status': status, 'passed': status == 'passed', 'execution_seconds': result['latency']}))


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        print(json.dumps({'status': 'infrastructure_error', 'passed': None}))
        sys.exit(2)
