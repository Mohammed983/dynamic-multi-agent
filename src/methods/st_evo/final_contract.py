"""Final-test-only inference contract; historical training/prompts stay unchanged."""
from ... import single_agent_poc as poc
from ...reasoning_modes import parse_response
from ...method_protocol import MethodRequest
from .prompts import build_request as historical_request

VERSION = 'st_evo_self_contained_continuation_shared_parser_v1'
PARSER = 'single_agent_poc_continuation_v1'
SELF_CONTAINED = (
    'Every proposed program must be self-contained when appended to the original scaffold. '
    'Put every required import and helper function inside the indented function body. '
    'Names defined in peer messages are not available at execution time. '
    'Do not assume any imports or helper definitions beyond those actually present in the scaffold. '
    'Preserve the task requirements and public examples, including boundary cases; '
    'do not add input restrictions that contradict them. No execution tools or tests are available.'
)


def build_request(item, iteration, node, spatial, temporal, *, final=False):
    original = historical_request(item, iteration, node, spatial, temporal, final=final)
    if item['answer_format'] != 'code':
        return original
    messages = [dict(m) for m in original.messages]
    messages[0]['content'] += ' ' + SELF_CONTAINED
    if not final:
        messages[1]['content'] += (
            '\n\nGive your analysis, followed by one proposed indented function-body continuation. '
            'Do not write a replacement top-level function, module-level imports, '
            'standalone helper functions, or example-execution statements. '
            'Keep required imports and helper definitions inside the continuation.'
        )
    else:
        messages[1]['content'] += (
            '\n\nCheck that the returned body includes every import and nested helper it uses. '
            'Return one complete body continuation; do not return just a fragment from a peer. '
            'Keep the original scaffold unchanged. Output only the continuation.'
        )
    return MethodRequest(tuple(messages), top_logprobs=original.top_logprobs)


def parse_final(item, text, refusal=False, finish_reason=None):
    if item['answer_format'] != 'code':
        return parse_response(item | {'reasoning_mode':'vanilla'}, text, refusal, finish_reason)
    # Exactly the established single-agent extraction policy: at most one
    # enclosing code fence, no guessed prose stripping or code repairs.
    public = {k:v for k,v in item.items() if k != 'reasoning_mode'}
    result = poc._parsed(public, text, refusal or finish_reason in {'length','content_filter'}, finish_reason)
    return dict(result, extractor_version=PARSER)
