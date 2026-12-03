"""Strict paper-field decoding; malformed rounds never become empty substitutes."""
import json

PROFILE = 'dytopo_paper_grounded_gpt4omini_v1'
MATH_ROLES = ('ProblemParser', 'Solver', 'Verifier')
CODE_ROLES = ('Developer', 'Researcher', 'Tester', 'Designer')


class ProtocolError(ValueError):
    pass


def roles(task):
    return CODE_ROLES if task.answer_format == 'code' else MATH_ROLES


def _unique(pairs):
    result = {}
    for k, v in pairs:
        if k in result:
            raise ProtocolError('duplicate_json_key')
        result[k] = v
    return result


def decode(text, *, manager=False, answer=False):
    try:
        value = json.loads(text, object_pairs_hook=_unique,
                           parse_constant=lambda _: (_ for _ in ()).throw(ProtocolError('nonfinite_json')))
    except (json.JSONDecodeError, TypeError, RecursionError) as exc:
        raise ProtocolError('invalid_json') from exc
    if not isinstance(value, dict):
        raise ProtocolError('expected_object')
    required = {'public_content', 'private_content'}
    required |= {'is_complete', 'next_goal'} if manager else set()
    required |= {'answer'} if answer else set()
    for short, long in [('q_vector', 'q_desc'), ('k_vector', 'k_desc')]:
        if (short in value) == (long in value):
            raise ProtocolError('missing_or_ambiguous_descriptor')
        required.add(short if short in value else long)
    if set(value) != required:
        raise ProtocolError('unexpected_or_missing_field')
    if not isinstance(value['public_content'], str) or not value['public_content'].strip():
        raise ProtocolError('empty_public_content')
    for short, long in [('q_vector', 'q_desc'), ('k_vector', 'k_desc')]:
        descriptor = value.get(short, value.get(long))
        if not isinstance(descriptor, str) or not descriptor.strip() or len(descriptor) > 1024:
            raise ProtocolError('invalid_descriptor')
    private = value['private_content']
    if not isinstance(private, dict) or any(not isinstance(k, str) or not isinstance(v, str)
                                            for k, v in private.items()):
        raise ProtocolError('invalid_private_content')
    if manager and private:
        raise ProtocolError('manager_has_no_private_successors')
    if manager and (type(value['is_complete']) is not bool or
                    not isinstance(value['next_goal'], str) or
                    (not value['is_complete'] and not value['next_goal'].strip())):
        raise ProtocolError('invalid_manager_decision')
    if answer and not isinstance(value['answer'], str):
        raise ProtocolError('invalid_answer_type')
    return dict(public=value['public_content'], private='\n'.join(
        f'[To {k}]: {private[k]}' for k in sorted(private) if private[k]),
        query=value.get('q_vector', value.get('q_desc')),
        key=value.get('k_vector', value.get('k_desc')),
        **({'answer': value['answer']} if answer else {}),
        **({'is_complete': value['is_complete'], 'next_goal': value['next_goal']} if manager else {}))
