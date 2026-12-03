"""Explicit adapters; schema-1 synthetic journals are never live ledger inputs."""
from dataclasses import asdict

from ...llm_client import Completion
from ...method_protocol import MethodCompletion, MethodRequest, TaskView, validate_completion
from .schemas import Task


def public_task(view):
    if type(view) is not TaskView:
        raise ValueError('Expected the shared public task view.')
    return Task.from_dict(asdict(view))


def request(prompt):
    # Preserve existing prompt bytes and role semantics. TodyComm does not ask
    # for logprobs; it trains a local potential network, not the provider model.
    return MethodRequest(({'role': 'user', 'content': prompt},), top_logprobs=0)


def legacy_completion(value):
    validate_completion(value)
    return (Completion(value.text, value.usage['input_tokens'] if value.usage else None,
                       value.usage['output_tokens'] if value.usage else None, value.latency),
            dict(usage=value.usage, returned_model=value.model, request_id=value.request_id,
                 finish_reason=value.finish_reason, refusal=value.refusal))


def shared_completion(completion, metadata):
    return validate_completion(MethodCompletion(
        completion.text, metadata.get('usage'), metadata.get('returned_model'),
        metadata.get('request_id'), metadata.get('finish_reason'),
        bool(metadata.get('refusal')), None, completion.latency))
