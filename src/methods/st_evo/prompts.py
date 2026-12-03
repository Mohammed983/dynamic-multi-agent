"""Versioned, demonstration-free and tool-free controlled-comparison prompts."""
from ...method_protocol import MethodRequest

VERSION = 'st_evo_roles_no_tools_continuation_final_contract_v2'
ROLES = {
    'numeric': ('Problem manager', 'Mathematician', 'Solution analyst', 'Numerical checker'),
    'option': ('Problem manager', 'Subject expert', 'Critical analyst', 'Answer checker'),
    'code': ('Project manager', 'Algorithm designer', 'Programmer', 'Code reviewer'),
}


def build_request(item, iteration, node, spatial, temporal, *, final=False):
    # Accept public fields only. Callers must not pass scorer records here.
    if set(item) - {'key', 'benchmark', 'item_id', 'question', 'split', 'provenance',
                    'answer_format', 'prompt_style', 'option_labels', 'data_role'}:
        raise ValueError('Unexpected private fields at generation boundary.')
    kind = item['answer_format']
    role = 'Final decision maker' if final else ROLES[kind][node]
    system = f'You are the {role}. Solve the supplied task carefully. No tools or tests are available.'
    if final and kind == 'option':
        system += (f' For this multiple-choice task, return ONLY one line: the literal prefix '
                   f'"Final answer: " followed immediately by exactly one uppercase option letter from '
                   f'{item["option_labels"]}. Return no explanation, option text, numeric value, '
                   'parentheses, punctuation, Markdown, or additional lines.')
    elif final and kind == 'numeric':
        system += (' End your response with a final nonempty line consisting only of the literal '
                   'prefix "#### " followed by your numeric answer. Put no units, Markdown, or '
                   'explanation on that final line.')
    elif final and kind == 'code':
        system += (' Your entire response must be only the indented Python function-body '
                   'continuation for the supplied scaffold. Do not repeat the function header '
                   'or docstring, and do not include Markdown fences or explanatory prose.')
    question = item['question']
    parts = [f'Question:\n{question}', f'Dialogue iteration: {iteration + 1}']
    if spatial:
        parts += ['Current iteration peer outputs:\n' + '\n'.join(f'Agent {i}:\n{t}' for i, t in spatial)]
    if temporal:
        parts += ['Previous iteration peer outputs:\n' + '\n'.join(f'Agent {i}:\n{t}' for i, t in temporal)]
    if final:
        parts.append('Select the final option from the task and agent outputs.' if kind == 'option'
                     else 'Synthesize one final solution from the task and agent outputs.')
        if kind == 'numeric':
            parts.append('End with a separate line exactly: #### <numeric answer>')
        elif kind == 'option':
            parts.append(f'Output only the literal prefix "Final answer: " followed by exactly one '
                         f'uppercase letter from {item["option_labels"]}. Nothing may follow the letter.')
        else:
            parts.append('Return only the indented Python function-body continuation for the original scaffold. '
                         'Do not repeat the function header or docstring, use Markdown, or add prose.')
    else:
        parts.append('Provide your analysis and proposed solution for the other agents.')
    return MethodRequest((dict(role='system', content=system), dict(role='user', content='\n\n'.join(parts))), top_logprobs=20)
