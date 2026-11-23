"""Continuation extraction and static structural proxies. Never executes code."""
import ast
from collections import Counter
from dataclasses import dataclass
import hashlib
import re

CODE_FEATURE_SEMANTICS = 'python_ast_v1'
ANSWER_FEATURE_SEMANTICS = 'answer_agreement_v1'


@dataclass(frozen=True)
class CodeResult:
    continuation: str | None
    extraction_status: str
    syntax_status: str
    structural_key: str | None


def parse_continuation(prompt: str, text: str) -> CodeResult:
    """Strip at most one enclosing fence, preserving code indentation and bytes.

    Raw code is syntax-checked only when combined with the unchanged scaffold.
    Explanatory prose that is not valid Python is never repaired or guessed away.
    """
    continuation = text
    if '```' in text:
        match = re.fullmatch(r'\s*```(?:python|py)?[ \t]*\r?\n(.*?)\r?\n```[ \t\r\n]*', text, re.S)
        if match is None or '```' in match.group(1):
            return CodeResult(None, 'ambiguous_output', 'not_checked', None)
        continuation = match.group(1)
    if not continuation.strip():
        return CodeResult(None, 'empty_output', 'not_checked', None)
    first = next(line for line in continuation.splitlines() if line.strip())
    if not first[0].isspace():
        return CodeResult(continuation, 'not_a_body_continuation', 'not_checked', None)
    try:
        tree = ast.parse(prompt + continuation)
        original_names = {n.name for n in ast.parse(prompt).body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
        if any(sum(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name for n in tree.body) != 1 for name in original_names):
            return CodeResult(continuation, 'redefined_entry_point', 'not_checked', None)
        compile(tree, '<syntax-only>', 'exec')
    except (SyntaxError, ValueError, RecursionError):
        return CodeResult(continuation, 'extracted', 'invalid', None)
    key = hashlib.sha256(ast.dump(tree, annotate_fields=True, include_attributes=False).encode()).hexdigest()
    return CodeResult(continuation, 'extracted', 'valid', key)


def code_vote(keys) -> str | None:
    """Structural consensus only; never used to choose the final program."""
    counts = Counter(k for k in keys if k is not None)
    return min(counts, key=lambda k: (-counts[k], k)) if counts else None


def synthesis_prompt(prompt: str, responses) -> str:
    return ('Produce one final Python function-body continuation for the original scaffold. '
            'Return only the continuation, preserving required indentation; do not repeat the scaffold, '
            'use Markdown, or add explanatory prose. You may combine or improve the proposed solutions.\n'
            'Original scaffold (unchanged):\n' + prompt + '\nFinal agent responses:\n' +
            '\n'.join(f'Agent {r.agent_id}:\n{r.text}' for r in sorted(responses, key=lambda r: r.agent_id)))
