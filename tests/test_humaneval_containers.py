"""Opt-in integration suite. Candidates execute only inside the pinned Linux image."""
import os
import subprocess
from pathlib import Path

import pytest
import yaml

from src.code_evaluator import ContainerEvaluator

pytestmark = pytest.mark.skipif(os.environ.get('RUN_HUMANEVAL_CONTAINERS') != '1',
                                reason='Requires explicitly enabled local Docker integration.')
PROMPT = 'def solve(x):\n    """Return x plus one."""\n'
TASK = {'task_id': 'synthetic/0', 'prompt': PROMPT, 'entry_point': 'solve',
        'test': 'def check(candidate):\n    assert candidate(8) == 9\n',
        'canonical_solution': '    return x + 1\n'}


@pytest.fixture(scope='module')
def evaluator():
    config = yaml.safe_load(Path('configs/humaneval.yaml').read_text())
    return ContainerEvaluator(config['evaluator'])


@pytest.mark.parametrize('continuation,status', [
    ('    return x + 1\n', 'passed'),
    ('    return x - 1\n', 'assertion_failure'),
    ('    return (', 'syntax_error'),
    ('def solve(x):\n    return x + 1', 'extraction_failure'),
    ('    raise ValueError("synthetic exception")\n', 'runtime_error'),
    ('    while True: pass\n', 'timeout'),
    ('    while True: print("X" * 8192, flush=True)\n', 'output_limit'),
    ('    data = bytearray(1024 * 1024 * 1024)\n    return len(data)\n', 'resource_limit'),
])
def test_candidate_outcomes(evaluator, continuation, status):
    result = evaluator.evaluate(TASK, continuation)
    assert result['status'] == status, result
    assert result['passed'] is (status == 'passed')


def test_host_files_network_and_limits_are_isolated(evaluator):
    continuation = '''    import os, pathlib, socket
    assert not pathlib.Path('/Users/vaelone').exists()
    assert not pathlib.Path('/var/run/docker.sock').exists()
    assert set(os.listdir('/sys/class/net')) == {'lo'}
    assert pathlib.Path('/sys/fs/cgroup/pids.max').read_text().strip() == '64'
    assert int(pathlib.Path('/sys/fs/cgroup/memory.max').read_text()) == 512 * 1024 * 1024
    try:
        pathlib.Path('/opt/evaluator/forbidden').write_text('denied')
    except OSError:
        pass
    else:
        raise AssertionError('writable root')
    connection = socket.socket()
    connection.settimeout(.2)
    try:
        connection.connect(('1.1.1.1', 80))
    except OSError:
        pass
    else:
        raise AssertionError('external network enabled')
    finally:
        connection.close()
    return x + 1
'''
    result = evaluator.evaluate(TASK, continuation)
    assert result['status'] == 'passed', result


def test_fresh_job_is_removed_after_timeout(evaluator, monkeypatch):
    names, original = [], evaluator.command
    def command(name):
        names.append(name)
        return original(name)
    monkeypatch.setattr(evaluator, 'command', command)
    assert evaluator.evaluate(TASK, '    while True: pass\n')['status'] == 'timeout'
    inspect = subprocess.run(['docker', '--context', evaluator.config['context'], 'inspect', names[0]],
                             capture_output=True, text=True, timeout=15)
    assert inspect.returncode != 0 and 'no such object' in inspect.stderr.lower()
