"""Exact-model SDK transport. Construct only after plan and authorization checks."""
from ...openai_client import OpenAILLM, MODEL
from .contracts import shared_completion


class OpenAIBackend:
    simulated = False
    model = MODEL

    def __init__(self, *, api_key):
        self.client = OpenAILLM(api_key=api_key, model=MODEL, temperature=1.0,
                                max_output_tokens=2048, timeout=60)
        self.last_response = None

    def generate_request(self, request):
        self.last_response = None
        if request.top_logprobs != 0:
            raise ValueError('TodyComm does not request provider logprobs.')
        try:
            completion = self.client.generate_messages(request.messages)
        finally:
            self.last_response = self.client.last_response
        return shared_completion(completion, self.last_response)

    def close(self):
        self.client.close()
