"""Role-specific prompts from pinned external assets, with declared adaptations."""


class Prompts:
    def __init__(self, source, benchmark, policy):
        self.data = source.templates(benchmark)
        self.benchmark, self.policy = benchmark, policy
        self.roles = policy.roles(benchmark)
        self.numeric = source.numeric_hint_parser()

    def messages(self, question, index, spatial, temporal, *, decision=False, tools=None):
        d = self.data
        role = self.roles[index] if not decision else d['get_decision_role']
        domain = d['domain']
        if decision:
            system = f"{d['get_decision_role']}.\n {d['get_decision_constraint']}"
            if domain == 'humaneval':
                current = self._code_info(question, role, spatial, tools, final=True)
                user = (f"The task is:\n\n{question}.\n At the same time, the outputs and feedbacks "
                        f"of other agents are as follows:\n\n{current}\n\n")
                if self.policy.track.endswith('gpt4o_mini_v1'):
                    system = system.replace('Write your full implementation (restate the function signature). ', '')
                    system += ('\nControlled output adaptation: return only a Python function-body continuation '
                               'for the unchanged scaffold, preserving indentation. Do not repeat its header or docstring.')
            else:
                current = ''.join(f"{i}: {info['output']}\n\n" for i, info in spatial.items())
                user = (f"{d.get('get_decision_few_shot', '')} The task is:\n\n {question}.\n "
                        f"At the same time, the output of other agents is as follows:\n\n{current}")
        elif domain == 'mmlu':
            # Preserve upstream get_analyze_constraint's conditional-expression behavior.
            system = d['ROLE_DESCRIPTION'][role]
            user = f'The task is: {question}\n'
            current = ''.join(f"Agent {i}, role is {info['role']}, output is:\n\n {info['output']}\n\n" for i, info in spatial.items())
            prior = ''.join(f"Agent {i}, role is {info['role']}, output is:\n\n {info['output']}\n\n" for i, info in temporal.items())
            if current:
                user += f'At the same time, the outputs of other agents are as follows:\n\n{current} \n\n'
            if prior:
                user += f'In the last round of dialogue, the outputs of other agents were: \n\n{prior}'
        elif domain == 'gsm8k':
            system = d['ROLE_DESCRIPTION'][role]
            user = f"{d['FEW_SHOT_DATA'][role]}\n\nQ:{question}"
            if role == 'Math Solver':
                user += '(Hint: The answer is near to'
                for info in (*spatial.values(), *temporal.values()):
                    user += ' ' + self.numeric(info['output'])
                user += ').'
            else:
                current = ''.join(f"Agent {i} as a {info['role']} his answer to this question is:\n\n{info['output']}\n\n" for i, info in spatial.items())
                prior = ''.join(f"Agent {i} as a {info['role']} his answer to this question was:\n\n{info['output']}\n\n" for i, info in temporal.items())
                if current:
                    user += f'At the same time, there are the following responses to the same question for your reference:\n\n{current} \n\n'
                if prior:
                    user += f'In the last round of dialogue, there were the following responses to the same question for your reference: \n\n{prior}'
        else:
            system = d['ROLE_DESCRIPTION'][role]
            current = self._code_info(question, role, spatial, tools)
            if isinstance(current, tuple):
                return None, current[1]
            prior = self._code_info(question, role, temporal, tools)
            if isinstance(prior, tuple):
                return None, prior[1]
            user = f'The task is:\n\n{question}\n'
            if current:
                user += f'At the same time, the outputs and feedbacks of other agents are as follows:\n\n{current} \n\n'
            if prior:
                user += f'In the last round of dialogue, the outputs and feedbacks of some agents were: \n\n{prior}'
        if self.benchmark == 'aqua_rat':
            # Explicit five-option extension, never presented as an upstream template.
            system = system.replace('A, B, C and D', 'A, B, C, D and E').replace('4 answers', '5 answers').replace('4 letters', '5 letters')
            system += '\nChoose from A, B, C, D, E. End with exactly: Final answer: <letter>.'
        return [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}], None

    def _code_info(self, question, role, info, tools, final=False):
        text = ''
        for i, item in info.items():
            code = item['output']
            if code.startswith('```python') and code.endswith('```'):
                if tools is None:
                    raise RuntimeError('Public-example tool is required; no host execution fallback.')
                tests = public_examples(question)
                result = tools('public_examples', code.lstrip('```python\n').rstrip('\n```'), tests)
                if not final and result['passed'] and tests:
                    return 'reuse', code
                text += (f"Agent {i} as a {item['role']}:\n\nThe code written by the agent is:\n\n{code}\n\n "
                         f"Whether it passes internal testing? {result['passed']}.\n\nThe feedback is:\n\n {result['feedback']}.\n\n")
            else:
                text += f"Agent {i} as a {item['role']} provides the following info: {code}\n\n"
        return text


def public_examples(question):
    lines = iter(line.strip() for line in question.split('\n') if line.strip())
    tests = []
    for line in lines:
        if line.startswith('>>>'):
            expected = next(lines, None)
            if expected:
                tests.append(f'assert {line[4:]} == {expected}')
    return tests
