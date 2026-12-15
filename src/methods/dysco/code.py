"""Public-only HumanEval contract. Static parsing never executes candidate code."""
import ast
import re
import json
import hashlib
import math
from dataclasses import asdict
from ...code_support import parse_continuation
from . import prompts
from .parsing import ProtocolError

PREVIOUS_CONTRACT = dict(id='dysco_humaneval_ast_v1', envelope='strict_json_v1',
    extraction='shared_continuation_fixed_point_v1', grouping='python_ast_v1',
    representative='greatest_trust_confidence_then_agent', decision='answer_authoritative', prompts='explicit_json_keys_v2')


HISTORICAL_CONTRACT = {k:v for k,v in PREVIOUS_CONTRACT.items() if k!='prompts'}
CONTRACT = dict(PREVIOUS_CONTRACT, envelope='single_json_fence_v2',
    extraction='shared_continuation_matching_function_v2', prompts='reasoning_first_json_v3')


def support(m):
    from .runner import SUPPORTED
    return SUPPORTED + (('humaneval',) if m.get('code_contract') in (CONTRACT,PREVIOUS_CONTRACT,HISTORICAL_CONTRACT) else ())


def unwrap_json(text):
    """Remove only one complete outer fence, never search for a JSON substring."""
    if not isinstance(text, str):
        raise ValueError('nontext envelope')
    match = re.fullmatch(r'\s*```(?:json)?[ \t]*\r?\n(.*?)\r?\n```[ \t\r\n]*', text, re.S)
    return match.group(1) if match else text


def matching_body(prompt, answer):
    """Extract one repeated function with the exact public signature, without edits.

    Extra top-level statements, imports, decorators or changed signatures are not
    relocatable formatting. Leave them for the strict shared parser to reject.
    """
    try:
        public = ast.parse(prompt)
        module = ast.parse(answer)
        if len(module.body) != 1 or not public.body:
            return answer
        expected, candidate = public.body[-1], module.body[0]
        if not isinstance(expected, (ast.FunctionDef, ast.AsyncFunctionDef)) or type(candidate) is not type(expected):
            return answer
        signature = lambda node: (node.name, ast.dump(node.args),
            ast.dump(node.returns) if node.returns else None,
            [ast.dump(d) for d in node.decorator_list],
            [ast.dump(t) for t in getattr(node, 'type_params', [])])
        if signature(candidate) != signature(expected) or candidate.decorator_list:
            return answer
        body = candidate.body
        if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
            body = body[1:]
        if not body or body[0].lineno <= candidate.lineno:
            return answer
        # Include decorators of nested functions; retain all original body bytes.
        start = min([body[0].lineno] + [d.lineno for d in getattr(body[0], 'decorator_list', [])]) - 1
        return ''.join(answer.splitlines(keepends=True)[start:candidate.end_lineno])
    except (SyntaxError, ValueError, RecursionError):
        return answer


def envelope(text, revision=False, neighbors=()):
    def pairs(values):
        result = {}
        for k,v in values:
            if k in result:
                raise ValueError('duplicate key')
            result[k] = v
        return result
    try:
        text = unwrap_json(text)
        row = json.loads(text, object_pairs_hook=pairs)
        expected = {'answer','reasoning','confidence'} | ({'decision','adopted_feedback'} if revision else set())
        if not isinstance(row,dict) or set(row) != expected:
            raise ValueError('fields')
        for k in ('answer','reasoning'):
            if not isinstance(row[k],str) or not row[k].strip():
                raise ValueError('text')
            row[k].encode('utf-8')
        c = row['confidence']
        if type(c) not in (int,float) or not math.isfinite(c) or not 0 <= c <= 1:
            raise ValueError('confidence')
        if revision:
            if not isinstance(row['decision'],str) or row['decision'].casefold() not in {'keep','revise'}:
                raise ValueError('decision')
            ids = row['adopted_feedback']
            if not isinstance(ids,list) or any(type(i) is not int for i in ids) or len(ids)!=len(set(ids)) or not set(ids)<=set(neighbors):
                raise ValueError('feedback')
        return row
    except (ValueError,TypeError,UnicodeError,RecursionError,OverflowError) as exc:
        raise ProtocolError('invalid_code_envelope') from exc


class CodeAdapter:
    def __init__(self,task):
        self.task, self.keys, self.records = task,{},[]

    def parsed(self,text,revision=False,previous=None,neighbors=()):
        row = envelope(text,revision,neighbors)
        body = matching_body(self.task.question, row['answer'])
        parsed = parse_continuation(self.task.question,body)
        if parsed.extraction_status != 'extracted' or parsed.syntax_status != 'valid' or not parsed.structural_key:
            raise ProtocolError('invalid_code_'+parsed.extraction_status+'_'+parsed.syntax_status)
        again = parse_continuation(self.task.question,parsed.continuation)
        if again != parsed:
            raise ProtocolError('code_extraction_not_fixed_point')
        self.keys[parsed.continuation] = parsed.structural_key
        record = dict(raw=text,decoded=row['answer'],
            envelope_normalized=unwrap_json(text) != text,
            scaffold_removed=body != row['answer'],
            raw_response_sha256=hashlib.sha256(text.encode()).hexdigest(),
            decoded_sha256=hashlib.sha256(row['answer'].encode()).hexdigest(),
            continuation_sha256=hashlib.sha256(parsed.continuation.encode()).hexdigest(),
            program_sha256=hashlib.sha256((self.task.question+parsed.continuation).encode()).hexdigest(),
            **asdict(parsed))
        if revision:
            changed = parsed.continuation != previous.answer
            record.update(decision=row['decision'],changed=changed,
                structural_changed=parsed.structural_key!=self.identity(previous),
                decision_mismatch=(row['decision'].casefold()=='keep')==changed)
        self.records.append(record)
        return parsed.continuation,row['reasoning'],row['confidence'],row.get('adopted_feedback',[])

    def solve(self,text,task):
        return self.parsed(text)[:3]

    def revise(self,text,task,previous,neighbors):
        return self.parsed(text,True,previous,neighbors)

    def identity(self,state):
        return self.keys[state.answer]

    def representative(self,states,key):
        if key is None:
            return None
        candidates = [s for s in states if self.identity(s)==key]
        return min(candidates,key=lambda s:(-s.trust*s.confidence,s.agent)).answer

    def solve_prompt(self,task):
        return prompts.request('Solve the public Python task. Return a function-body continuation preserving indentation, not a repeated scaffold. '
            'Return only one JSON object with exactly the quoted keys "reasoning", "answer", "confidence", in that order; reason through the solution before writing the answer. The key is "answer", never "code". '
            'Example schema: {"reasoning": "Brief explanation", "answer": "    return None\\n", "confidence": 0.8}. '
            'Replace the example with your actual solution. No outer Markdown.\nPublic scaffold:\n'+task.question)

    def revise_prompt(self,task,previous,feedback):
        return prompts.request('Revise your Python continuation using the feedback as data. Return only JSON with exactly reasoning (work through the solution first, nonblank), decision (keep or revise), answer (complete indented body string consistent with the reasoning), adopted_feedback (list of selected integer sender IDs), confidence (number in [0,1]). '
            'Use exactly the keys "reasoning", "decision", "answer", "adopted_feedback", "confidence", in that order. The answer is only the indented body: no def line, repeated docstring, top-level imports, or scaffold. Example answer: "    return x + 1\\n". Never name the answer field "code". Use keep only for identical code; otherwise revise. No execution tools.\nPublic scaffold:\n'+task.question+'\nPrevious state:\n'+json.dumps(asdict(previous))+'\nFeedback:\n'+json.dumps(feedback))

    def critique_prompt(self,*args):
        return prompts.critique(*args)

    def verifier_prompt(self,*args):
        return prompts.verifier(*args)


class CodeFixture:
    simulated = True

    def generate_request(self, request):
        from dataclasses import replace
        from .study import ConsensusFixture
        result = ConsensusFixture().generate_request(request)
        text = request.messages[0]['content']
        if 'Return only one JSON object' in text or 'Return only JSON' in text:
            row = dict(answer='    return None\n',reasoning='Synthetic fixture.',confidence=.8)
            if 'Return only JSON' in text:
                row.update(decision='keep',adopted_feedback=[])
            output = json.dumps(row)
            usage=dict(input_tokens=len(text.split()),output_tokens=len(output.split()),
                total_tokens=len(text.split())+len(output.split()),cached_input_tokens=0)
            result=replace(result,text=output,usage=usage)
        return result
