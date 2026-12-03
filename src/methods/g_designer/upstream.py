"""Read the author checkout without vendoring its unlicensed prompt assets.

Every read is verified against the pinned Git object, including staged changes.
No upstream imports, model downloads, runners or provider clients are executed.
"""
import ast
import hashlib
from pathlib import Path
import subprocess

from . import UPSTREAM_COMMIT


class Source:
    def __init__(self, root):
        self.root = Path(root).resolve()
        if self.git('rev-parse', 'HEAD').decode().strip() != UPSTREAM_COMMIT:
            raise ValueError('G-Designer checkout does not match the reviewed commit.')

    def git(self, *args):
        return subprocess.check_output(['git', '-C', str(self.root), *args], stderr=subprocess.PIPE)

    def read(self, path):
        committed = self.git('show', f'{UPSTREAM_COMMIT}:{path}')
        target = (self.root / path).resolve()
        if not target.is_relative_to(self.root) or target.read_bytes() != committed:
            raise ValueError('Changed or missing pinned upstream source: ' + path)
        return committed.decode('utf-8')

    def audit(self):
        names = self.git('ls-tree', '-r', '--name-only', UPSTREAM_COMMIT).decode().splitlines()
        paths = [p for p in names if p.endswith('.py') and
                 p.startswith(('GDesigner/', 'experiments/', 'datasets/'))]
        return {p: hashlib.sha256(self.read(p).encode()).hexdigest() for p in paths}

    def templates(self, benchmark):
        domain = {'multi_arith': 'gsm8k', 'svamp': 'gsm8k', 'aqua_rat': 'mmlu'}.get(benchmark, benchmark)
        tree = ast.parse(self.read(f'GDesigner/prompt/{domain}_prompt_set.py'))
        data = {}
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id in {'ROLE_DESCRIPTION', 'ROLE_CONNECTION', 'FEW_SHOT_DATA'}:
                        data[target.id] = ast.literal_eval(node.value)
            if isinstance(node, ast.ClassDef):
                for method in node.body:
                    if isinstance(method, ast.FunctionDef) and method.name.startswith('get_decision_'):
                        returns = [n for n in method.body if isinstance(n, ast.Return)]
                        if len(returns) == 1:
                            data[method.name] = ast.literal_eval(returns[0].value)
        if not {'ROLE_DESCRIPTION', 'ROLE_CONNECTION', 'get_decision_role', 'get_decision_constraint'} <= data.keys():
            raise ValueError('Incomplete pinned prompt set.')
        data['domain'] = domain
        return data

    def numeric_hint_parser(self):
        # The pinned module consists of re plus pure string-processing functions.
        tree = ast.parse(self.read('datasets/gsm8k_dataset.py'))
        definitions = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
        import re
        scope = {'re': re}
        exec(compile(ast.Module(body=definitions, type_ignores=[]), '<pinned-gsm-parser>', 'exec'), scope)
        return scope['gsm_get_predict']
