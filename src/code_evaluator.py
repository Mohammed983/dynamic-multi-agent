"""Explicit Docker-only evaluation. No host exec/eval or automatic runtime setup."""
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import uuid

from .arithmetic_data import ROOT, digest, object_hash
from .bounded_process import run_bounded
from .code_support import parse_continuation

DEFAULTS = {'context': 'colima-humaneval', 'image': None, 'timeout': 3., 'outer_timeout': 30.,
            'memory_mb': 512, 'cpus': 1, 'pids_limit': 64, 'tmp_mb': 64, 'output_limit': 65536}
CANDIDATE_STATUSES = {'passed', 'extraction_failure', 'syntax_error', 'assertion_failure', 'runtime_error',
                      'timeout', 'resource_limit', 'output_limit'}


def evaluator_source_hash() -> str:
    paths = ('.dockerignore', 'configs/humaneval_image.yaml', 'containers/humaneval/Dockerfile',
             'containers/humaneval/worker.py', 'src/bounded_process.py')
    return object_hash({p: digest(ROOT / p) for p in paths})


def settings(values: dict) -> dict:
    if any(key not in DEFAULTS for key in values):
        raise ValueError('Unknown evaluator setting.')
    result = {**DEFAULTS, **values}
    if (not isinstance(result['context'], str) or not re.fullmatch(r'[a-zA-Z0-9_.-]+', result['context'])
            or not isinstance(result['image'], str) or not re.fullmatch(r'sha256:[a-f0-9]{64}', result['image'])):
        raise ValueError('Evaluator requires an explicit Docker context and immutable local image ID; run setup first.')
    for key in ('timeout', 'outer_timeout', 'cpus'):
        if type(result[key]) not in (int, float) or not math.isfinite(result[key]) or result[key] <= 0:
            raise ValueError(f'Invalid evaluator {key}.')
    for key in ('memory_mb', 'pids_limit', 'tmp_mb', 'output_limit'):
        if type(result[key]) is not int or result[key] < 1:
            raise ValueError(f'Invalid evaluator {key}.')
    if result['outer_timeout'] <= result['timeout'] + 1:
        raise ValueError('Outer deadline must include worker startup and candidate cleanup.')
    return result


def docker_json(config: dict, *args) -> object:
    completed = subprocess.run(['docker', '--context', config['context'], *args], capture_output=True,
                               text=True, timeout=15)
    if completed.returncode:
        raise RuntimeError('Docker preflight failed; explicitly start the configured runtime/build its image. No host fallback.')
    return json.loads(completed.stdout)


def preflight(values: dict) -> dict:
    config = settings(values)
    endpoint = docker_json(config, 'context', 'inspect', config['context'])
    if len(endpoint) != 1 or not endpoint[0]['Endpoints']['docker']['Host'].startswith('unix://'):
        raise RuntimeError('HumanEval requires a local Unix-socket Docker context.')
    info = docker_json(config, 'info', '--format', '{{json .}}')
    if info.get('OSType') != 'linux':
        raise RuntimeError('HumanEval requires a Linux Docker engine.')
    image = docker_json(config, 'image', 'inspect', config['image'])[0]
    source_hash = evaluator_source_hash()
    if (image['Id'] != config['image'] or image.get('Config', {}).get('Labels', {}).get('org.dynamic-multi-agent.evaluator_source_sha256') != source_hash):
        raise RuntimeError('Evaluator image/source mismatch; explicitly rebuild and prepare new plans.')
    return {'settings': config, 'image_id': image['Id'], 'architecture': image['Architecture'],
            'os': info['OSType'], 'docker_server_version': info['ServerVersion'],
            'evaluator_source_sha256': source_hash}


class ContainerEvaluator:
    def __init__(self, values: dict):
        self.config = settings(values)
        self.environment = preflight(self.config)

    def command(self, name: str) -> list[str]:
        c = self.config
        return ['docker', '--context', c['context'], 'run', '--pull=never', '-i', '--name', name,
                '--network=none', '--read-only', '--user=10001:10001', '--cap-drop=ALL',
                '--security-opt=no-new-privileges', '--cpus', str(c['cpus']), '--memory', f"{c['memory_mb']}m",
                '--memory-swap', f"{c['memory_mb']}m",
                '--pids-limit', str(c['pids_limit']), '--tmpfs', f"/tmp:rw,noexec,nosuid,size={c['tmp_mb']}m",
                c['image']]

    def evaluate(self, task: dict, continuation: str | None) -> dict:
        """Task tests stay evaluator-only. Canonical solutions are not sent to the worker."""
        parsed = parse_continuation(task['prompt'], continuation or '')
        base = {'task_id': task['task_id'], 'environment': self.environment,
                'program_sha256': hashlib.sha256((task['prompt'] + (parsed.continuation or '')).encode()).hexdigest()}
        if parsed.extraction_status != 'extracted':
            return {**base, 'status': 'extraction_failure', 'passed': False, 'execution_seconds': 0.}
        if parsed.syntax_status != 'valid':
            return {**base, 'status': 'syntax_error', 'passed': False, 'execution_seconds': 0.}
        if not task['entry_point'].isidentifier():
            raise ValueError('Invalid entry point.')
        payload = json.dumps({'prompt': task['prompt'], 'continuation': parsed.continuation,
                              'test': task['test'], 'entry_point': task['entry_point'],
                              'timeout': self.config['timeout'], 'output_limit': self.config['output_limit']}).encode()
        if len(payload) > 262144:
            return {**base, 'status': 'infrastructure_error', 'passed': None, 'reason': 'job_too_large'}
        name = 'humaneval-' + uuid.uuid4().hex
        try:
            result = run_bounded(self.command(name), payload, self.config['outer_timeout'], self.config['output_limit'])
            if result['failure']:
                return {**base, 'status': 'infrastructure_error', 'passed': None,
                        'reason': 'container_' + result['failure'], 'container_wall_seconds': result['latency']}
            if result['returncode'] == 137:
                state = docker_json(self.config, 'inspect', name)[0]['State']
                if state.get('OOMKilled'):
                    return {**base, 'status': 'resource_limit', 'passed': False, 'container_wall_seconds': result['latency']}
            try:
                response = json.loads(result['stdout'])
            except (json.JSONDecodeError, TypeError):
                response = {}
            if (result['returncode'] or response.get('status') not in CANDIDATE_STATUSES
                    or type(response.get('passed')) is not bool
                    or response['passed'] != (response['status'] == 'passed')):
                return {**base, 'status': 'infrastructure_error', 'passed': None, 'reason': 'worker_protocol_error'}
            return {**base, **response, 'container_wall_seconds': result['latency']}
        except (OSError, subprocess.SubprocessError, RuntimeError) as exc:
            return {**base, 'status': 'infrastructure_error', 'passed': None, 'reason': type(exc).__name__}
        finally:
            # A named, fresh job only. No daemon-wide prune/cleanup, even when interrupted.
            try:
                cleanup = subprocess.run(['docker', '--context', self.config['context'], 'rm', '-f', name],
                                         capture_output=True, text=True, timeout=15, check=False)
                if cleanup.returncode and 'no such container' not in cleanup.stderr.lower():
                    raise RuntimeError(f'Container cleanup failed for {name}; inspect this specific job before continuing.')
            except (OSError, subprocess.SubprocessError) as exc:
                raise RuntimeError(f'Container cleanup could not be verified for {name}.') from exc
