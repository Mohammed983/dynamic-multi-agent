"""Explicit image build and read-only runtime checks; never starts or installs a VM."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import shutil
import tempfile

import yaml

from src.arithmetic_data import ROOT
from src.code_evaluator import evaluator_source_hash, preflight


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['build', 'preflight', 'sanity'])
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/humaneval.yaml')
    parser.add_argument('--prepared-data', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    if args.command == 'sanity':
        if args.prepared_data is None or args.output is None:
            parser.error('Sanity requires --prepared-data and a fresh --output.')
        if args.output.exists():
            parser.error('Sanity output exists; refuse overwrite.')
        from src.humaneval_data import evaluator_tasks
        from src.code_evaluator import ContainerEvaluator
        from src.pilot import append_jsonl
        evaluator = ContainerEvaluator(config['evaluator'])
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x'):
            pass
        passed = 0
        for split in ('train', 'validation', 'test'):
            for task in evaluator_tasks(args.prepared_data, split).values():
                result = evaluator.evaluate(task, task['canonical_solution'])
                append_jsonl(args.output, {**result, 'split': split, 'scope': 'Canonical evaluator sanity check; not model performance.'})
                if result['passed'] is None:
                    raise RuntimeError('Sanity halted: evaluator infrastructure failure.')
                passed += result['passed']
        print(json.dumps({'canonical_passed': passed, 'scope': 'Evaluator sanity only; no LLM calls.'}))
        return
    if args.command == 'build':
        lock = yaml.safe_load((ROOT / 'configs/humaneval_image.yaml').read_text())
        if not re.fullmatch(r'python:3\.11\.14-slim-bookworm@sha256:[a-f0-9]{64}', lock['base_image']):
            raise ValueError('Evaluator base image must be pinned.')
        docker = ['docker', '--context', config['evaluator']['context']]
        # Send only three reviewed evaluator files, never the project workspace,
        # its datasets, credentials, environment, or result artifacts.
        with tempfile.TemporaryDirectory(prefix='humaneval-build-') as directory:
            for source, destination in (('containers/humaneval/Dockerfile', 'Dockerfile'),
                                        ('containers/humaneval/worker.py', 'worker.py'),
                                        ('src/bounded_process.py', 'bounded_process.py')):
                shutil.copyfile(ROOT / source, Path(directory) / destination)
            subprocess.run([*docker, 'build', '--pull=false', '--network=none', '--build-arg', f"BASE_IMAGE={lock['base_image']}",
                            '--label', 'org.dynamic-multi-agent.evaluator_source_sha256=' + evaluator_source_hash(),
                            '-t', lock['local_tag'], directory], check=True)
        inspected = subprocess.run([*docker, 'image', 'inspect', lock['local_tag']], capture_output=True, text=True, check=True, timeout=15)
        config['evaluator']['image'] = json.loads(inspected.stdout)[0]['Id']
        args.config.write_text(yaml.safe_dump(config, sort_keys=False))
    print(json.dumps(preflight(config['evaluator']), indent=2))


if __name__ == '__main__':
    main()
