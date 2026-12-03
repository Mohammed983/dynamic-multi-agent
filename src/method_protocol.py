"""Additive public task/request boundary for variable-stage research methods."""
from dataclasses import asdict, dataclass
from typing import Protocol

from .arithmetic_data import object_hash


@dataclass(frozen=True)
class TaskView:
    key: str
    benchmark: str
    question: str
    answer_format: str
    option_labels: str

    @classmethod
    def from_item(cls, item):
        # Deliberate allowlist: reference/test/provenance blobs never cross this boundary.
        return cls(**{name: item[name] for name in cls.__dataclass_fields__})


@dataclass(frozen=True)
class StageRequest:
    key: str
    round: int
    stage: str
    agent: str
    system: str
    user: str

    @property
    def messages(self):
        return [{'role': 'system', 'content': self.system},
                {'role': 'user', 'content': self.user}]

    @property
    def identity(self):
        return object_hash(asdict(self))


class StageCaller(Protocol):
    def call(self, request: StageRequest) -> str: ...


class DescriptorEncoder(Protocol):
    def encode(self, texts: list[str]): ...


@dataclass(frozen=True)
class MethodRequest:
    """Role-preserving request also used by other concurrently integrated methods."""
    messages: tuple[dict, ...]
    top_logprobs: int = 5

    def __post_init__(self):
        if (not self.messages or any(set(m) != {'role', 'content'} or
                m['role'] not in {'system', 'user', 'assistant'} or not isinstance(m['content'], str)
                for m in self.messages) or type(self.top_logprobs) is not int or not 0 <= self.top_logprobs <= 20):
            raise ValueError('Invalid method request.')


@dataclass(frozen=True)
class MethodCompletion:
    text: str
    usage: dict | None
    model: str | None
    request_id: str | None
    finish_reason: str | None
    refusal: bool
    logprobs: list | None
    latency: float


def validate_usage(usage):
    return (isinstance(usage, dict) and
            set(usage) == {'input_tokens', 'output_tokens', 'total_tokens', 'cached_input_tokens'} and
            all(type(v) is int and v >= 0 for v in usage.values()) and
            usage['input_tokens'] + usage['output_tokens'] == usage['total_tokens'] and
            usage['cached_input_tokens'] <= usage['input_tokens'])


def validate_completion(result):
    import math
    if (not isinstance(result, MethodCompletion) or not isinstance(result.text, str) or
            (result.usage is not None and not validate_usage(result.usage)) or
            type(result.refusal) is not bool or type(result.latency) not in (float, int) or
            not math.isfinite(result.latency) or result.latency < 0):
        raise ValueError('Invalid method completion.')
    return result
