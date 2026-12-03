"""Opt-in structured OpenAI requests. Never constructed by offline commands."""
from time import perf_counter
import math

from .openai_client import OpenAILLM, OpenAIError, _usage
from .method_protocol import MethodRequest, MethodCompletion


class OpenAIMethodLLM(OpenAILLM):
    capabilities = frozenset({'messages', 'top_logprobs', 'provider_usage'})

    def generate_request(self, request: MethodRequest) -> MethodCompletion:
        self.last_response = None
        if any(self._key in m['content'] for m in request.messages):
            raise OpenAIError('credential_in_prompt')
        start = perf_counter()
        try:
            response = self.client.chat.completions.create(
                model=self.model, messages=list(request.messages), n=1,
                temperature=self.temperature, max_completion_tokens=self.max_output_tokens,
                stream=False, store=False, logprobs=True, top_logprobs=request.top_logprobs)
        except Exception as exc:
            status = getattr(exc, 'status_code', None)
            raise OpenAIError('workflow_provider_error', status if type(status) is int else None) from None
        usage = _usage(getattr(response, 'usage', None))
        elapsed = perf_counter() - start
        self.last_response = dict(usage=usage, returned_model=getattr(response, 'model', None),
                                  request_id=getattr(response, '_request_id', None), latency=elapsed)
        choices = getattr(response, 'choices', [])
        if len(choices) != 1:
            raise OpenAIError('unexpected_choice_count')
        choice = choices[0]
        text = choice.message.content or ''
        if not isinstance(text, str) or self._key in text:
            raise OpenAIError('invalid_or_sensitive_response')
        raw = getattr(getattr(choice, 'logprobs', None), 'content', None)
        def probability(value):
            return value if type(value) in (int, float) and math.isfinite(value) else None
        try:
            logprobs = None if raw is None else [
                dict(token=t.token, top_logprobs=[dict(token=a.token, logprob=probability(a.logprob))
                                                 for a in t.top_logprobs]) for t in raw]
        except (AttributeError, TypeError):
            # Keep the returned answer/usage durable even when capability data is malformed.
            logprobs = None
        return MethodCompletion(text, usage, getattr(response, 'model', None),
                                getattr(response, '_request_id', None), choice.finish_reason,
                                bool(getattr(choice.message, 'refusal', None)), logprobs, elapsed)
