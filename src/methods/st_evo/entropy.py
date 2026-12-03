"""Release top-k token entropy, distinct from full-vocabulary uncertainty."""
import math


def token_entropies(logprobs):
    if not isinstance(logprobs, list) or not logprobs:
        raise ValueError('ST-EVO requires nonempty token top-logprobs.')
    values = []
    for token in logprobs:
        alternatives = token.get('top_logprobs')
        if not isinstance(alternatives, list) or not 1 <= len(alternatives) <= 20:
            raise ValueError('Missing or invalid token alternatives.')
        probs = [a.get('logprob') for a in alternatives]
        if any(type(p) not in (int, float) or not math.isfinite(p) or p > 0 for p in probs):
            raise ValueError('Invalid token log-probabilities.')
        if sum(math.exp(p) for p in probs) > 1.00001:
            raise ValueError('Invalid top-k probability mass.')
        values.append(-sum(math.exp(p) * p for p in probs))
    return values


def uncertainty(entropies):
    if not entropies or any(not math.isfinite(x) or x < 0 for x in entropies):
        raise ValueError('Missing or nonfinite agent entropy.')
    top = sorted(entropies, reverse=True)[:max(1, int(len(entropies) * .2))]
    mean = sum(top) / len(top)
    variance = sum((x - mean) ** 2 for x in top) / len(top)
    return .5 * mean + .5 / (1 + variance)
