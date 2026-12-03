"""Public-only Docker tools; hidden-test evaluation uses its existing protocol."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import uuid

from ...arithmetic_data import ROOT, object_hash
from ...bounded_process import run_bounded


def source_hash():
    names = ('containers/g_designer_tools/worker.py', 'containers/g_designer_tools/Dockerfile', 'src/bounded_process.py')
    return object_hash({n: hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in names})


class PublicTools:
    def __init__(self, context, image):
        if not re.fullmatch('[a-zA-Z0-9_.-]+', context) or not re.fullmatch('sha256:[a-f0-9]{64}', image):
            raise ValueError('Public tools require an explicit context and immutable image ID.')
        self.context, self.image = context, image
        endpoint = self.docker('context', 'inspect', context)
        if not endpoint[0]['Endpoints']['docker']['Host'].startswith('unix://'):
            raise ValueError('Public tool Docker endpoint must be local.')
        info = self.docker('image', 'inspect', image)[0]
        if (info['Id'] != image or
                info.get('Config', {}).get('Labels', {}).get('org.dynamic-multi-agent.g_designer_tools') != source_hash()):
            raise ValueError('Public tool image/source mismatch.')

    def docker(self, *args):
        result = subprocess.run(['docker', '--context', self.context, *args],
                                capture_output=True, text=True, timeout=15, check=True)
        return json.loads(result.stdout)

    def __call__(self, kind, code, examples):
        if kind not in {'arithmetic', 'public_examples'} or not isinstance(code, str):
            raise ValueError('Unknown public tool operation.')
        payload = json.dumps(dict(kind=kind, code=code, examples=examples)).encode()
        if len(payload) > 262144:
            raise ValueError('Public tool payload exceeds its bound.')
        name = 'g-designer-tool-' + uuid.uuid4().hex
        command = ['docker', '--context', self.context, 'run', '--pull=never', '-i', '--name', name,
                   '--network=none', '--read-only', '--user=10001:10001', '--cap-drop=ALL',
                   '--security-opt=no-new-privileges', '--cpus', '1', '--memory', '512m', '--memory-swap', '512m',
                   '--pids-limit', '64', '--tmpfs', '/tmp:rw,noexec,nosuid,size=64m', self.image]
        try:
            result = run_bounded(command, payload, 30, 65536)
            if result['failure'] or result['returncode']:
                raise RuntimeError('Public tool infrastructure failed; no host fallback.')
            value = json.loads(result['stdout'])
            if value.get('status') != 'completed':
                raise RuntimeError('Public tool worker failed; no host fallback.')
            return value['result']
        finally:
            cleanup = subprocess.run(['docker', '--context', self.context, 'rm', '-f', name],
                                     capture_output=True, text=True, timeout=15)
            if cleanup.returncode and 'no such container' not in cleanup.stderr.lower():
                raise RuntimeError('Could not verify cleanup of this public-tool job.')
