"""Trusted public-tool worker. Execute only inside the restricted tool image."""
import json
import secrets
import sys

sys.path.insert(0, '/opt/g_designer')
from bounded_process import run_bounded


def main():
    raw = sys.stdin.buffer.read(262145)
    if len(raw) > 262144:
        raise ValueError('Oversized public tool request.')
    job = json.loads(raw)
    if set(job) != {'kind', 'code', 'examples'} or job['kind'] not in {'arithmetic', 'public_examples'}:
        raise ValueError('Invalid public tool request.')
    marker = secrets.token_hex(24)
    # A random marker separates ordinary printed output from the tool protocol.
    # Candidate execution stays inside the networkless, unprivileged container.
    program = 'job = ' + repr(job) + '\nmarker = ' + repr(marker) + '\n' + '''import ast, json, resource, signal
resource.setrlimit(resource.RLIMIT_CPU, (11, 11))
def expired(*args):
    raise TimeoutError('TIMEOUT')
signal.signal(signal.SIGALRM, expired)
signal.alarm(10)
result = {}
if job['kind'] == 'arithmetic':
    local = {}
    try:
        exec(job['code'], {}, local)
        result['answer'] = local.get('answer')
        if not isinstance(result['answer'], (str, int, float, bool, type(None))):
            result['answer'] = str(result['answer'])
    except BaseException as exc:
        result['answer'] = 'Error occurred: ' + str(exc)
else:
    good, bad = [], []
    for test in job['examples']:
        scope = {}
        try:
            exec('from typing import *\\n' + job['code'] + '\\n' + test, scope)
            good.append(test)
        except BaseException as exc:
            try:
                expr = ast.parse(test).body[0].test
                call = expr.left if isinstance(expr, ast.Compare) else expr
                value = eval(compile(ast.Expression(call), '<public-expression>', 'eval'), scope)
            except BaseException as inner:
                value = str(inner)
            bad.append(test + ' # output: ' + str(value))
    result = dict(passed=not bad, feedback='Tests passed:\\n' + '\\n'.join(good) + '\\n\\nTests failed:' + '\\n'.join(bad))
print(marker + json.dumps(result, allow_nan=False))
'''
    child = run_bounded([sys.executable, '-I', '-'], program.encode(), 12, 60000,
                        process_group=True, cwd='/tmp', env={'PATH': '/usr/local/bin:/usr/bin:/bin'})
    lines = [line[len(marker):] for line in child['stdout'].splitlines() if line.startswith(marker)]
    if child['failure'] or child['returncode'] or len(lines) != 1:
        raise RuntimeError('Public tool child failed.')
    print(json.dumps(dict(status='completed', result=json.loads(lines[0]))))


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        print(json.dumps(dict(status='infrastructure_error')))
        sys.exit(2)
