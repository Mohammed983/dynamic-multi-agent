"""Versioned controlled-comparison prompts; these are not official templates."""
from .schemas import Output, Task, integer

PROMPT_VERSION = 'todycomm_public_same_round_v1'


def render(task: Task, agent: int, round_number: int, role: str,
           own: Output | None, incoming: tuple[Output, ...], roles: tuple[str, ...]):
    task.require_supported(allow_code=True)
    integer(agent, 'agent')
    integer(round_number, 'round', 1)
    if (not 0 <= agent < len(roles) or role != roles[agent] or
            any(not isinstance(r, str) or not r.strip() for r in roles)):
        raise ValueError('Provide one nonempty role instruction per agent.')
    if own is not None and (own.agent != agent or own.round >= round_number):
        raise ValueError('Own history must precede this round.')
    if len({m.agent for m in incoming}) != len(incoming):
        raise ValueError('Duplicate parent message.')
    if any(m.agent == agent or m.round != round_number or not 0 <= m.agent < len(roles) for m in incoming):
        raise ValueError('Parent messages must be current-round completed predecessors.')
    if round_number == 1 and (own is not None or incoming):
        raise ValueError('Round one must be independent.')
    instruction = ('Return only a Python function-body continuation for the unchanged scaffold below. '
                   'Preserve indentation. Do not repeat the function signature, add prose, or execute code.'
                   if task.answer_format == 'code' else
                   'End with #### <numeric answer>.' if task.answer_format == 'numeric' else
                   f'End with #### <one option letter A-{task.option_labels[-1]}>.')
    pieces = [f'You are agent {agent}. Solve the public question carefully.',
              instruction if task.answer_format == 'code' else 'Give a concise solution explanation. ' + instruction,
              f'Role instruction: {role}', f'Question:\n{task.question}']
    if own is not None:
        pieces.append(f'Your previous response (round {own.round}):\n{own.text}')
    for message in sorted(incoming, key=lambda m: m.agent):
        pieces.append(f'Parent agent {message.agent}, round {message.round}, role: {roles[message.agent]}\n{message.text}')
    if incoming:
        pieces.append('Check these possibly incorrect suggestions and form your own answer.')
    return '\n\n'.join(pieces) + '\n'
