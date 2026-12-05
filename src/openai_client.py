"""Explicit, synchronous OpenAI text generation. No implicit retries or fallback."""
from time import perf_counter

from .llm_client import Completion

MODEL = 'gpt-4o-mini-2024-07-18'


def reasoning_descriptor(model, max_output_tokens, temperature):
    """Offline generation contract shared by paired plans and the live backend."""
    if model != MODEL:
        raise ValueError('OpenAI paired collection requires the exact frozen GPT-4o-mini snapshot.')
    if type(max_output_tokens) is not int or max_output_tokens < 1:
        raise ValueError('OpenAI max_output_tokens must be a positive integer.')
    if type(temperature) not in (int, float) or not 0 <= temperature <= 2:
        raise ValueError('OpenAI paired plans require an explicit temperature between 0 and 2.')
    return dict(provider='openai', model=model, simulated=False,
                generation=dict(max_completion_tokens=max_output_tokens, n=1,
                                temperature=float(temperature), store=False))


class OpenAIError(RuntimeError):
    """Safe error category: raw SDK exceptions may contain request information."""

    def __init__(self, category, status=None):
        self.category, self.status = category, status
        super().__init__(f'OpenAI request stopped: {category}. No automatic retry.')


def _usage(value):
    if value is None:
        return None
    counts = [getattr(value, k, None) for k in ('prompt_tokens', 'completion_tokens', 'total_tokens')]
    if any(type(n) is not int or n < 0 for n in counts) or sum(counts[:2]) != counts[2]:
        return None
    details = getattr(value, 'prompt_tokens_details', None)
    cached = getattr(details, 'cached_tokens', 0) or 0
    if type(cached) is not int or not 0 <= cached <= counts[0]:
        return None
    return dict(input_tokens=counts[0], output_tokens=counts[1], total_tokens=counts[2], cached_input_tokens=cached)


class OpenAILLM:
    simulated = False

    def __init__(self, *, api_key, model=MODEL, max_output_tokens=2048, temperature=1.0, timeout=60,
                 max_calls=None):
        if model != MODEL:
            raise ValueError('This POC requires the exact frozen GPT-4o-mini snapshot.')
        if not isinstance(api_key, str) or not api_key.strip():
            raise ValueError('OPENAI_API_KEY is missing; no request made.')
        if max_calls is not None and (type(max_calls) is not int or max_calls < 1):
            raise ValueError('max_calls must be a positive integer when supplied.')
        from openai import OpenAI
        self.model, self._key = model, api_key.strip()
        self.max_output_tokens, self.temperature = max_output_tokens, temperature
        self.timeout, self.max_calls, self._calls = timeout, max_calls, 0
        # Explicit endpoint ignores ambient OPENAI_BASE_URL and prevents paid routing elsewhere.
        self.client = OpenAI(api_key=self._key, base_url='https://api.openai.com/v1',
                             max_retries=0, timeout=timeout)
        self.last_response = None

    def close(self):
        self.client.close()

    def snapshot_descriptor(self):
        """Opt-in descriptor for snapshot continuation; never includes the key."""
        from importlib.metadata import version
        return {'reasoning': reasoning_descriptor(self.model, self.max_output_tokens, self.temperature),
                'operational': {'timeout': self.timeout},
                'provenance': {'sdk': version('openai'), 'base_url': 'https://api.openai.com/v1'}}

    @property
    def generation_calls_issued(self):
        return self._calls

    def generate(self, prompt):
        return self.generate_messages([{'role': 'user', 'content': prompt}])

    def generate_messages(self, messages, *, json_object=False):
        """Opt-in role-preserving requests; the legacy string API is unchanged."""
        self.last_response = None
        if (type(json_object) is not bool or not isinstance(messages, (list, tuple)) or not messages or
                any(not isinstance(m, dict) or set(m) != {'role', 'content'} or
                    m['role'] not in {'system', 'user', 'assistant'} or
                    not isinstance(m['content'], str) for m in messages)):
            raise ValueError('Expected nonempty text role/content messages.')
        messages = [dict(m) for m in messages]
        if any(self._key in m['content'] for m in messages):
            raise OpenAIError('credential_in_prompt')
        if self.max_calls is not None and self._calls >= self.max_calls:
            raise OpenAIError('local_call_limit')
        self._calls += 1
        start = perf_counter()
        try:
            result = self.client.chat.completions.create(
                model=self.model, messages=messages,
                n=1, temperature=self.temperature, max_completion_tokens=self.max_output_tokens,
                stream=False, store=False,
                **({'response_format': {'type': 'json_object'}} if json_object else {}))
        except Exception as exc:
            status = getattr(exc, 'status_code', None)
            body = getattr(exc, 'body', None)
            code = body.get('code') if isinstance(body, dict) else None
            if isinstance(body, dict) and isinstance(body.get('error'), dict):
                code = body['error'].get('code')
            category = ('insufficient_credits' if code in {'insufficient_quota', 'credit_balance_exhausted'}
                        else 'authentication' if status in {401, 403}
                        else 'quota_or_rate_limit' if status == 429
                        else 'invalid_request_or_unavailable_model' if status in {400, 404}
                        else 'provider_error' if type(status) is int and status >= 500
                        else 'connection_or_timeout')
            raise OpenAIError(category, status if type(status) is int else None) from None
        latency = perf_counter() - start
        usage = _usage(getattr(result, 'usage', None))
        self.last_response = dict(usage=usage, returned_model=getattr(result, 'model', None),
                                  request_id=getattr(result, '_request_id', None), latency=latency)
        choices = getattr(result, 'choices', [])
        if len(choices) != 1:
            raise OpenAIError('unexpected_choice_count')
        choice = choices[0]
        text = choice.message.content or ''
        refusal = bool(getattr(choice.message, 'refusal', None))
        if not isinstance(text, str) or self._key in text:
            raise OpenAIError('invalid_or_sensitive_response')
        returned_model = getattr(result, 'model', None)
        self.last_response = dict(usage=usage, finish_reason=choice.finish_reason,
                                  returned_model=returned_model, refusal=refusal,
                                  request_id=getattr(result, '_request_id', None), latency=latency)
        # Preserve a returned answer even when usage is unavailable. The POC
        # commits it, retains its maximum reservation, and halts further dispatch.
        # Completion is a dataclass, so explicit None avoids fabricating usage.
        return Completion(text, usage['input_tokens'] if usage else None,
                          usage['output_tokens'] if usage else None, latency)
