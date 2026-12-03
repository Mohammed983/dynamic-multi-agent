"""Local deployment verification; no downloads, inference providers or host exec."""
from pathlib import Path
import time

from ...paired_execution import publish
from .tools import PublicTools, source_hash


def verify_tools(context, image, output, *, evaluator):
    """Exercise the actual restricted worker and separate hidden evaluator."""
    from ...code_evaluator import ContainerEvaluator
    tool = PublicTools(context, image)
    cases = {}
    def require(condition, value):
        if not condition:
            raise ValueError('Deployment probe failed: '+repr(value))
    value = tool('arithmetic', 'answer = 6 * 7', [])
    require(value['answer'] == 42, value)
    cases['arithmetic_success'] = value
    value = tool('arithmetic', "raise ValueError('expected failure')", [])
    require('expected failure' in value['answer'], value)
    cases['arithmetic_failure'] = value
    for name, code, passed in [('public_success', 'def f(x): return x+1', True),
                               ('public_failure', 'def f(x): return x-1', False)]:
        value = tool('public_examples', code, ['assert f(1) == 2'])
        require(value['passed'] is passed, value)
        cases[name] = value
    value = tool('arithmetic', "import os\nanswer = [os.getuid(), os.getgid()]\nanswer = str(answer)", [])
    require(value['answer'] == '[10001, 10001]', value)
    cases['unprivileged'] = value
    value = tool('arithmetic', "open('/root-write-probe', 'w')\nanswer = 'unexpected'", [])
    require(value['answer'].startswith('Error occurred:'), value)
    cases['read_only_root'] = value
    before = time.monotonic()
    value = tool('arithmetic', 'while True: pass', [])
    require(value['answer'] == 'Error occurred: TIMEOUT', value)
    cases['candidate_timeout'] = dict(result=value, wall_seconds=time.monotonic()-before)
    value = tool('arithmetic', "import socket\ns = socket.socket()\ns.settimeout(1)\ns.connect(('1.1.1.1', 53))\nanswer = 'unexpected network'", [])
    require(value['answer'].startswith('Error occurred:'), value)
    cases['network_disabled'] = value
    value = tool('arithmetic', "answer = str({name: open('/sys/fs/cgroup/' + name).read().strip() for name in ['memory.max', 'pids.max', 'cpu.max']})", [])
    import ast
    limits = ast.literal_eval(value['answer'])
    require(limits['memory.max'] == '536870912' and limits['pids.max'] == '64', limits)
    quota, period = limits['cpu.max'].split()
    require(quota != 'max' and int(quota) <= int(period), limits)
    cases['cgroup_bounds'] = limits
    for name, code in [('hard_timeout', 'import signal\nsignal.signal(signal.SIGALRM, signal.SIG_IGN)\nwhile True: pass'),
                       ('memory_bound', 'answer = bytearray(1024 * 1024 * 1024)'),
                       ('output_bound', "print('x' * 1000000)\nanswer = 42")]:
        before = time.monotonic()
        try:
            tool('arithmetic', code, [])
        except RuntimeError:
            cases[name] = dict(infrastructure_stop=True, wall_seconds=time.monotonic()-before)
        else:
            raise ValueError('Expected bounded worker failure: '+name)
    hidden = ContainerEvaluator(evaluator)
    task = dict(task_id='deployment-probe', prompt='def add_one(x):\n    """Return x plus one."""\n', entry_point='add_one',
                test='def check(candidate):\n    assert candidate(1) == 2\n')
    cases['hidden_success'] = hidden.evaluate(task, '    return x + 1\n')
    cases['hidden_failure'] = hidden.evaluate(task, '    return x - 1\n')
    require(cases['hidden_success']['passed'] is True, cases['hidden_success'])
    require(cases['hidden_failure']['passed'] is False, cases['hidden_failure'])
    result = dict(context=context, image=image, tool_source_sha256=source_hash(), cases=cases,
                  evaluator_environment=hidden.environment, provider_calls_made=0)
    publish(Path(output), result)
    return result


def verify_encoder(root, revision, output):
    """Verify an explicitly provisioned snapshot with library offline mode set."""
    import hashlib
    from importlib import metadata
    import os
    import platform
    from .embeddings import Encoder, inventory
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    files = inventory(root)
    encoder = Encoder(root, revision, files)
    vector = encoder.encode('G-Designer local-only verification')
    if inventory(root) != files:
        raise ValueError('Encoder modified its frozen local snapshot.')
    result = dict(root=str(Path(root).resolve()), revision=revision, files=files,
                  encoder_identity=encoder.identity, dimension=len(vector), local_only=True,
                  vector_sha256=hashlib.sha256(vector.numpy().tobytes()).hexdigest(),
                  python=platform.python_version(),
                  packages={d.metadata['Name']:d.version for d in metadata.distributions() if d.metadata['Name']},
                  provider_calls_made=0)
    publish(output, result)
    return result
