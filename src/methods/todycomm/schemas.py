"""Strict public task and immutable state boundaries. References are not accepted."""
from dataclasses import dataclass
import hashlib
import json
import math

from ...evaluation import validate_option_labels

BENCHMARKS = ('gsm8k', 'aqua_rat', 'multi_arith', 'svamp', 'mmlu', 'humaneval')
FORMATS = dict.fromkeys(BENCHMARKS, 'numeric') | {'mmlu': 'option', 'aqua_rat': 'option', 'humaneval': 'code'}


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def fingerprint(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}.')
    return value


def finite(value, name, minimum=None, maximum=None):
    if (type(value) not in (int, float) or not math.isfinite(value)
            or (minimum is not None and value < minimum)
            or (maximum is not None and value > maximum)):
        raise ValueError(f'Invalid {name}.')
    return value


@dataclass(frozen=True)
class Task:
    key: str
    benchmark: str
    question: str
    answer_format: str
    option_labels: str = 'ABCDE'

    def __post_init__(self):
        if any(not isinstance(x, str) or not x.strip() for x in (self.key, self.question)):
            raise ValueError('Task key and public question are required.')
        if self.benchmark not in BENCHMARKS or FORMATS[self.benchmark] != self.answer_format:
            raise ValueError('Benchmark/answer format mismatch.')
        validate_option_labels(self.option_labels)
        if self.option_labels != ('ABCD' if self.benchmark == 'mmlu' else 'ABCDE'):
            raise ValueError('Benchmark option labels mismatch.')

    @classmethod
    def from_dict(cls, row):
        if not isinstance(row, dict) or set(row) != {'key', 'benchmark', 'question', 'answer_format', 'option_labels'}:
            raise ValueError('Only the declared public task fields are permitted.')
        return cls(**row)

    def require_supported(self, *, allow_code=False):
        if self.answer_format == 'code' and not allow_code:
            raise ValueError('HumanEval is unsupported: no validated code features or aggregation.')


@dataclass(frozen=True)
class Output:
    agent: int
    round: int
    text: str
    answer: str | None

    def __post_init__(self):
        integer(self.agent, 'agent')
        integer(self.round, 'round', 1)
        if not isinstance(self.text, str) or not (self.answer is None or isinstance(self.answer, str)):
            raise ValueError('Invalid agent output.')


@dataclass(frozen=True)
class Settings:
    agents: int = 6
    rounds: int = 4
    tau: float = .1
    in_degree: int = 2
    out_degree: int = 2
    max_output_tokens: int = 2048
    max_prompt_bytes: int = 131072
    # Only this explicit adaptation is implemented; no hidden policy switch.
    inactive_policy: str = 'retain_last_output'

    def __post_init__(self):
        integer(self.agents, 'agents', 1)
        integer(self.rounds, 'rounds', 1)
        if self.agents > 64 or self.rounds > 32:
            raise ValueError('Offline execution envelope exceeded.')
        finite(self.tau, 'tau', 0, 1)
        if self.tau == 0:
            raise ValueError('The v2 threshold requires positive tau.')
        integer(self.in_degree, 'in_degree')
        integer(self.out_degree, 'out_degree')
        integer(self.max_output_tokens, 'max_output_tokens', 1)
        if self.max_output_tokens > 2048:
            raise ValueError('The controlled profile output cap cannot exceed 2048 tokens.')
        integer(self.max_prompt_bytes, 'max_prompt_bytes', 1)
        if self.inactive_policy != 'retain_last_output':
            raise ValueError('Unsupported inactive-node convention.')
