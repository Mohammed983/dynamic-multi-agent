"""Explicit method identity and controlled-comparison settings."""
from dataclasses import asdict, dataclass

from . import CONTROLLED, OFFICIAL, PAPER_BLOCKERS

BENCHMARKS = ('gsm8k', 'aqua_rat', 'multi_arith', 'svamp', 'mmlu', 'humaneval')
NATIVE = ('gsm8k', 'mmlu', 'humaneval')
ROLES = {
    'gsm8k': ('Math Solver', 'Mathematical Analyst', 'Programming Expert', 'Inspector'),
    'mmlu': ('Knowlegable Expert', 'Critic', 'Mathematician', 'Psychologist', 'Historian',
             'Doctor', 'Lawyer', 'Economist', 'Programmer'),
    'humaneval': ('Project Manager', 'Algorithm Designer', 'Programming Expert', 'Test Analyst', 'Bug Fixer'),
}


@dataclass(frozen=True)
class Policy:
    track: str = CONTROLLED
    agents: int = 5
    rounds: int = 3
    graph_seed: int = 42
    optimized_spatial: bool = True
    optimized_temporal: bool = False
    sampling_temperature: float = 1.0
    extensions: bool = True

    def __post_init__(self):
        if self.track not in {CONTROLLED, OFFICIAL}:
            raise ValueError('Paper reproduction is blocked: ' + ' '.join(PAPER_BLOCKERS))
        if any(type(x) is not int or x < 1 for x in (self.agents, self.rounds)):
            raise ValueError('Positive integer agents and rounds are required.')
        if type(self.graph_seed) is not int or not 0 <= self.graph_seed < 2**32:
            raise ValueError('Invalid graph seed.')
        if self.sampling_temperature != 1.0:
            raise ValueError('This released-code policy preserves sampling temperature 1.0.')
        if any(type(x) is not bool for x in (self.optimized_spatial, self.optimized_temporal, self.extensions)):
            raise ValueError('Policy switches must be explicit booleans.')
        if self.track == OFFICIAL and self.extensions:
            raise ValueError('Benchmark extensions require the controlled track.')

    def calls_per_question(self):
        """Agent steps plus the summarizer at the end of every round."""
        return self.rounds * (self.agents + 1)

    def roles(self, benchmark):
        if benchmark not in BENCHMARKS or (benchmark not in NATIVE and not self.extensions):
            raise ValueError('Benchmark is unsupported by this track.')
        domain = {'aqua_rat': 'mmlu', 'multi_arith': 'gsm8k', 'svamp': 'gsm8k'}.get(benchmark, benchmark)
        return tuple(ROLES[domain][i % len(ROLES[domain])] for i in range(self.agents))

    def identity(self):
        return asdict(self)

    def support(self):
        return {b: ('official-code' if b in NATIVE else 'controlled-extension' if self.extensions else 'unsupported')
                for b in BENCHMARKS}
