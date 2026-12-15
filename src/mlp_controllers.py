"""Dual MLP controller routing: answer_agreement for numeric/option, python_ast for code.

The frozen vote-utility checkpoint (answer_agreement_v1) cannot drive HumanEval. A
separate validated python_ast_v1 checkpoint is required. This module loads and
routes the two controllers without mixing their feature semantics.
"""
from __future__ import annotations

from pathlib import Path

from .code_support import ANSWER_FEATURE_SEMANTICS, CODE_FEATURE_SEMANTICS
from .controllers.mlp import MLPController

ROOT = Path(__file__).resolve().parents[1]


def required_semantics(answer_format: str) -> str:
    if answer_format == 'code':
        return CODE_FEATURE_SEMANTICS
    if answer_format in {'numeric', 'option'}:
        return ANSWER_FEATURE_SEMANTICS
    raise ValueError(f'Unsupported answer format for MLP routing: {answer_format}')


def load_controller(path: str | Path, *, threshold: float = 0.0, top_k: int | None = 1,
                    require_semantics: str | None = None) -> MLPController:
    """Load a validated MLP checkpoint and optionally enforce feature semantics."""
    path = Path(path)
    if not path.is_file():
        raise ValueError(f'MLP checkpoint missing at {path}.')
    controller = MLPController.load(path, threshold=threshold, top_k=top_k)
    digest = controller.snapshot_descriptor()['weights_sha256']
    if not controller.provenance.get('validated'):
        raise ValueError('MLP checkpoint is not marked validated.')
    semantics = controller.provenance.get('feature_semantics')
    if require_semantics is not None and semantics != require_semantics:
        raise ValueError(
            f'MLP checkpoint feature semantics are {semantics!r}; '
            f'required {require_semantics!r}.')
    if semantics not in {ANSWER_FEATURE_SEMANTICS, CODE_FEATURE_SEMANTICS}:
        raise ValueError(f'Unsupported MLP feature semantics: {semantics!r}.')
    return controller


def resolve_path(path: str | Path | None) -> Path | None:
    if path is None or path == '' or path is False:
        return None
    value = Path(path)
    return value if value.is_absolute() else (ROOT / value)


class MLPControllerSet:
    """Route each item to the checkpoint whose feature semantics match its format.

    HumanEval/code items are supported only when a validated python_ast_v1
    checkpoint is present. Numeric/option items always require answer_agreement_v1.
    """

    def __init__(self, answer: MLPController, code: MLPController | None = None, *,
                 answer_path: str | Path | None = None, code_path: str | Path | None = None,
                 answer_weights_sha256: str | None = None, code_weights_sha256: str | None = None):
        if answer.provenance.get('feature_semantics') != ANSWER_FEATURE_SEMANTICS:
            raise ValueError('Answer MLP must use answer_agreement_v1 semantics.')
        if code is not None and code.provenance.get('feature_semantics') != CODE_FEATURE_SEMANTICS:
            raise ValueError('Code MLP must use python_ast_v1 semantics.')
        self.answer = answer
        self.code = code
        self.answer_path = None if answer_path is None else str(Path(answer_path))
        self.code_path = None if code_path is None else str(Path(code_path))
        self.answer_weights_sha256 = answer_weights_sha256 or answer.snapshot_descriptor()['weights_sha256']
        self.code_weights_sha256 = (
            None if code is None else (code_weights_sha256 or code.snapshot_descriptor()['weights_sha256']))

    @classmethod
    def from_paths(cls, answer_path: str | Path, *, code_path: str | Path | None = None,
                   threshold: float = 0.0, top_k: int | None = 1,
                   answer_weights_sha256: str | None = None,
                   code_weights_sha256: str | None = None) -> 'MLPControllerSet':
        answer = load_controller(answer_path, threshold=threshold, top_k=top_k,
                                 require_semantics=ANSWER_FEATURE_SEMANTICS)
        if answer_weights_sha256 and answer.snapshot_descriptor()['weights_sha256'] != answer_weights_sha256:
            raise ValueError('Answer MLP weights do not match the locked hash.')
        code = None
        resolved_code = resolve_path(code_path)
        if resolved_code is not None:
            code = load_controller(resolved_code, threshold=threshold, top_k=top_k,
                                   require_semantics=CODE_FEATURE_SEMANTICS)
            if code_weights_sha256 and code.snapshot_descriptor()['weights_sha256'] != code_weights_sha256:
                raise ValueError('Code MLP weights do not match the locked hash.')
        return cls(answer, code, answer_path=resolve_path(answer_path), code_path=resolved_code,
                   answer_weights_sha256=answer_weights_sha256, code_weights_sha256=code_weights_sha256)

    @property
    def supports_code(self) -> bool:
        return self.code is not None

    def for_format(self, answer_format: str) -> MLPController:
        semantics = required_semantics(answer_format)
        if semantics == CODE_FEATURE_SEMANTICS:
            if self.code is None:
                raise ValueError('No python_ast_v1 MLP checkpoint is configured for code tasks.')
            return self.code
        return self.answer

    def for_item(self, item: dict) -> MLPController | None:
        """Return the controller for this item, or None when HumanEval is unsupported."""
        fmt = item.get('answer_format') or ('code' if item.get('benchmark') == 'humaneval' else None)
        if fmt == 'code' and not self.supports_code:
            return None
        return self.for_format(fmt)

    def descriptor(self) -> dict:
        return dict(
            answer_agreement_v1=dict(
                path=self.answer_path,
                weights_sha256=self.answer_weights_sha256,
                threshold=self.answer.threshold,
                top_k=self.answer.top_k,
            ),
            python_ast_v1=(None if self.code is None else dict(
                path=self.code_path,
                weights_sha256=self.code_weights_sha256,
                threshold=self.code.threshold,
                top_k=self.code.top_k,
            )),
            humaneval='supported' if self.supports_code else 'unsupported',
        )


def call_slots(item: dict, *, agents: int, rounds: int, controller_set: MLPControllerSet | None = None) -> tuple[str, ...]:
    """Deterministic provider slots. Code adds one synthesis call; unsupported HumanEval has none."""
    if item.get('benchmark') == 'humaneval' or item.get('answer_format') == 'code':
        if controller_set is not None and not controller_set.supports_code:
            return ()
        names = [f"{item['key']}/round/{rnd}/agent/{agent}"
                 for rnd in range(1, rounds + 1) for agent in range(agents)]
        names.append(f"{item['key']}/synthesis")
        return tuple(names)
    return tuple(f"{item['key']}/round/{rnd}/agent/{agent}"
                 for rnd in range(1, rounds + 1) for agent in range(agents))
