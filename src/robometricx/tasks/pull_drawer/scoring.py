import math


def linear_score(error: float, lower: float, upper: float) -> float:
    if not 0 < lower < upper:
        raise ValueError('Score tolerances must satisfy 0 < lower < upper')
    if not math.isfinite(error) or error < 0:
        return 0.0
    return 100.0 * max(0.0, min(1.0, (upper - error) / (upper - lower)))
