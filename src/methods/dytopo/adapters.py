"""Select exactly one terminal payload before any scoring or hidden-test access."""
import re
from dataclasses import asdict

from ...code_support import parse_continuation
from ...evaluation import NUMBER, normalize_number


def select_final(task, outputs, role_names):
    role = 'Developer' if task.answer_format == 'code' else 'Solver'
    payload = outputs[role_names.index(role)]['answer']
    result = dict(prediction=None, status='invalid_final_answer', selected_agent=role, raw_answer=payload)
    if task.answer_format == 'code':
        # Controlled profile does not permit fences or selection among multiple blocks.
        parsed = parse_continuation(task.question, payload) if '```' not in payload else None
        result['code_result'] = asdict(parsed) if parsed else None
        if parsed and parsed.extraction_status == 'extracted' and parsed.syntax_status == 'valid':
            result.update(prediction=parsed.continuation, status='valid')
    elif task.answer_format == 'numeric':
        answer = payload.strip()
        if re.fullmatch(NUMBER, answer):
            result['prediction'] = normalize_number(answer)
    elif payload.strip() in tuple(task.option_labels):
        result['prediction'] = payload.strip()
    if result['prediction'] is not None:
        result['status'] = 'valid'
    return result
