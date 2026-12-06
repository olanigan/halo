"""Calibration metrics for a P(resolved) decider. Standard library only: deterministic, gold-label, no judge, no keys.

Inputs are parallel lists: ``probs`` (the model's P(resolved) in [0, 1]) and ``labels`` (1 = resolved, 0 = not).

- accuracy: share of rows where (p >= 0.5) matches the label.
- ECE: expected calibration error over ``N_BINS`` equal-width bins of p; a bin's gap is |mean(p) - mean(label)|.
- Brier: mean squared error of p against the label.
- selective accuracy at ``COVERAGE``: accuracy on the most confident ``COVERAGE`` share of rows, where confidence is
  max(p, 1 - p).
- temperature scaling: p' = sigmoid(logit(p) / T), with T fitted to minimise negative log-likelihood on a calibration
  split (never on the eval split).
"""

import math

N_BINS = 10
COVERAGE = 0.5
EPS = 1e-12
TEMPERATURE_LOG_RANGE = (-3.0, 3.0)  # search log T over [e^-3, e^3]
TEMPERATURE_ITERS = 200


def _check(probs: list[float], labels: list[int]) -> None:
    if len(probs) != len(labels) or not probs:
        raise ValueError("probs and labels must be non-empty and the same length")
    for p in probs:
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"probability out of [0, 1]: {p}")
    for y in labels:
        if y not in (0, 1):
            raise ValueError(f"label must be 0 or 1, got {y}")


def accuracy(probs: list[float], labels: list[int]) -> float:
    _check(probs, labels)
    hits = sum((p >= 0.5) == bool(y) for p, y in zip(probs, labels))
    return hits / len(labels)


def expected_calibration_error(probs: list[float], labels: list[int]) -> float:
    _check(probs, labels)
    n = len(labels)
    sums = [[0.0, 0.0, 0] for _ in range(N_BINS)]  # per bin: sum p, sum y, count
    for p, y in zip(probs, labels):
        b = min(int(p * N_BINS), N_BINS - 1)
        sums[b][0] += p
        sums[b][1] += y
        sums[b][2] += 1
    ece = 0.0
    for sp, sy, cnt in sums:
        if cnt:
            ece += (cnt / n) * abs(sp / cnt - sy / cnt)
    return ece


def brier(probs: list[float], labels: list[int]) -> float:
    _check(probs, labels)
    return sum((p - y) ** 2 for p, y in zip(probs, labels)) / len(labels)


def selective_accuracy(probs: list[float], labels: list[int], coverage: float = COVERAGE) -> float:
    _check(probs, labels)
    if not 0.0 < coverage <= 1.0:
        raise ValueError(f"coverage must be in (0, 1], got {coverage}")
    ranked = sorted(zip(probs, labels), key=lambda pair: -max(pair[0], 1.0 - pair[0]))
    k = max(1, math.ceil(coverage * len(ranked)))
    kept = ranked[:k]
    return sum((p >= 0.5) == bool(y) for p, y in kept) / k


def _logit(p: float) -> float:
    p = min(max(p, EPS), 1.0 - EPS)
    return math.log(p / (1.0 - p))


def apply_temperature(probs: list[float], temperature: float) -> list[float]:
    if temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    return [1.0 / (1.0 + math.exp(-_logit(p) / temperature)) for p in probs]


def _nll(probs: list[float], labels: list[int]) -> float:
    total = 0.0
    for p, y in zip(probs, labels):
        q = min(max(p, EPS), 1.0 - EPS)
        total -= y * math.log(q) + (1 - y) * math.log(1.0 - q)
    return total / len(labels)


def fit_temperature(probs: list[float], labels: list[int]) -> float:
    """Temperature minimising NLL on this split. Ternary search over log T; NLL is unimodal in T for a logistic
    model, so the search finds the global minimum (no random restarts)."""
    _check(probs, labels)
    lo, hi = TEMPERATURE_LOG_RANGE
    for _ in range(TEMPERATURE_ITERS):
        m1 = lo + (hi - lo) / 3
        m2 = hi - (hi - lo) / 3
        if _nll(apply_temperature(probs, math.exp(m1)), labels) < _nll(apply_temperature(probs, math.exp(m2)), labels):
            hi = m2
        else:
            lo = m1
    return math.exp((lo + hi) / 2)


def all_metrics(probs: list[float], labels: list[int]) -> dict[str, float]:
    return {
        "n": len(labels),
        "accuracy": accuracy(probs, labels),
        "ece": expected_calibration_error(probs, labels),
        "brier": brier(probs, labels),
        "selective_accuracy": selective_accuracy(probs, labels),
        "nll": _nll(probs, labels),
    }
