"""Validated controlled-comparison settings, deliberately not a paper reproduction."""
from dataclasses import asdict, dataclass, replace
import math

from ...openai_client import MODEL
from .answers import CONTRACTS, LEGACY

UPSTREAM_COMMIT = 'c544dd6a1858c02c6d5d371d23c6e6ff55e0be21'
BENCHMARKS = ('gsm8k', 'aqua_rat', 'multi_arith', 'svamp', 'mmlu', 'humaneval')


@dataclass(frozen=True)
class Config:
    profile: str = 'controlled_no_tools_flattened_v1'
    answer_contract: str = LEGACY
    study_purpose: str = 'pruning_ablation'
    evaluation_arms: tuple[str, ...] = ('pruned', 'dense')
    agents: int = 5
    math_agents: int = 4
    reasoning_rounds: int = 1
    code_rounds: int = 2
    seed: int = 42
    initial_probability: float = .5
    spatial: bool = True
    temporal: bool = True
    inference_policy: str = 'sampled'
    pruning_schedule: str = 'one_shot'
    pruning_rate: float = .25
    pruning_interval: int = 5
    iterations: int = 10
    batch_size: int = 4
    learning_rate: float = .1
    training_questions: int = 5
    model: str = MODEL
    temperature: float = 1.
    max_output_tokens: int = 2048
    timeout: int = 60
    minimum_interval_seconds: float = 5.
    scheduling_profile: str = 'legacy_five_second_v1'
    requests_per_minute: int = 500
    reserved_tokens_per_minute: int = 200000

    def __post_init__(self):
        if self.answer_contract not in CONTRACTS:
            raise ValueError('Unsupported AgentPrune answer contract.')
        if not isinstance(self.evaluation_arms, (list, tuple)):
            raise ValueError('Evaluation arms must be an explicit sequence.')
        object.__setattr__(self, 'evaluation_arms', tuple(self.evaluation_arms))
        if (not self.evaluation_arms or len(set(self.evaluation_arms)) != len(self.evaluation_arms)
                or any(a not in ('pruned', 'dense') for a in self.evaluation_arms)):
            raise ValueError('Select unique supported evaluation arms.')
        if self.study_purpose not in ('pruning_ablation', 'validation_smoke'):
            raise ValueError('Unsupported study purpose.')
        if self.study_purpose == 'pruning_ablation' and set(self.evaluation_arms) != {'pruned', 'dense'}:
            raise ValueError('A pruning ablation requires both arms.')
        if self.profile != 'controlled_no_tools_flattened_v1':
            raise ValueError('Only the explicitly adapted controlled profile is implemented; paper low-rank details are unresolved.')
        for name in ('agents', 'math_agents', 'reasoning_rounds', 'code_rounds', 'pruning_interval', 'iterations', 'batch_size', 'training_questions', 'max_output_tokens', 'timeout'):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f'{name} must be a positive integer.')
        if self.agents < 4 or self.math_agents < 4 or type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError('At least four agents and a uint32 seed are required.')
        for name in ('initial_probability', 'pruning_rate', 'learning_rate', 'temperature', 'minimum_interval_seconds'):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f'Invalid {name}.')
        if self.scheduling_profile not in ('legacy_five_second_v1', 'seven_instance_reserved_v1'):
            raise ValueError('Unsupported scheduling profile.')
        if (type(self.requests_per_minute) is not int or not 1 <= self.requests_per_minute <= 500 or
                type(self.reserved_tokens_per_minute) is not int or not 1 <= self.reserved_tokens_per_minute <= 200000):
            raise ValueError('Invalid seven-instance RPM/TPM allowance.')
        if self.scheduling_profile == 'legacy_five_second_v1' and self.minimum_interval_seconds < 5:
            raise ValueError('Controlled profile requires at least five-second minimum pacing.')
        if self.scheduling_profile == 'seven_instance_reserved_v1' and self.minimum_interval_seconds < 60/self.requests_per_minute:
            raise ValueError('Start gap exceeds the configured RPM allowance.')
        if not 0 < self.initial_probability < 1 or not 0 <= self.pruning_rate <= 1 or self.learning_rate <= 0:
            raise ValueError('Invalid probability, rate or learning rate.')
        if any(type(getattr(self, n)) is not bool for n in ('spatial', 'temporal')):
            raise ValueError('Optimization flags must be Boolean.')
        if not (self.spatial or self.temporal) or self.inference_policy not in ('sampled', 'retained'):
            raise ValueError('Enable an edge family and select sampled or retained inference.')
        if self.pruning_schedule not in ('one_shot', 'periodic'):
            raise ValueError('Invalid pruning schedule.')
        if (self.model, self.temperature, self.max_output_tokens, self.timeout) != (MODEL, 1., 2048, 60):
            raise ValueError('Controlled profile requires the shared frozen model/settings.')

    @classmethod
    def from_dict(cls, value):
        """Load a saved study. Older studies stored one agent count for every benchmark."""
        data = dict(value)
        data.setdefault('math_agents', data.get('agents', 5))
        return cls(**data)

    def rounds(self, benchmark):
        if benchmark not in BENCHMARKS:
            raise ValueError('Unsupported benchmark.')
        return self.code_rounds if benchmark == 'humaneval' else self.reasoning_rounds

    def agents_for(self, benchmark):
        if benchmark not in BENCHMARKS:
            raise ValueError('Unsupported benchmark.')
        # Released run_gsm8k.py uses four MathSolvers. Multi-Arith and SVAMP have no
        # released script and follow that math setup. MMLU, AQUA-RAT, and HumanEval use five.
        if benchmark in ('gsm8k', 'multi_arith', 'svamp'):
            return self.math_agents
        return self.agents

    def for_benchmark(self, benchmark):
        count = self.agents_for(benchmark)
        return self if count == self.agents else replace(self, agents=count)

    def question_calls(self, benchmark):
        return self.agents_for(benchmark) * self.rounds(benchmark) + 1

    def to_dict(self):
        return asdict(self)
