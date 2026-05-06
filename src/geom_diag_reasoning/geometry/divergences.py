"""Divergences on diagnosis-support simplices."""

from __future__ import annotations

from math import log, sqrt
from typing import Mapping


Distribution = Mapping[str, float]


def normalize(dist: Distribution, *, frame: list[str] | None = None, smoothing: float = 0.0) -> dict[str, float]:
    """Normalize a nonnegative mapping over an optional frame."""
    keys = list(dict.fromkeys(frame or list(dist)))
    values = {key: max(0.0, float(dist.get(key, 0.0))) + smoothing for key in keys}
    total = sum(values.values())
    if total <= 0:
        uniform = 1.0 / len(keys) if keys else 0.0
        return {key: uniform for key in keys}
    return {key: value / total for key, value in values.items()}


def union_frame(*distributions: Distribution) -> list[str]:
    """Return a stable union frame."""
    keys: dict[str, None] = {}
    for dist in distributions:
        for key in dist:
            keys.setdefault(key, None)
    return sorted(keys)


def kl_divergence(p: Distribution, q: Distribution, *, smoothing: float = 1e-12) -> float:
    """Compute KL(p || q) with small smoothing."""
    frame = union_frame(p, q)
    pp = normalize(p, frame=frame, smoothing=smoothing)
    qq = normalize(q, frame=frame, smoothing=smoothing)
    return sum(pp[key] * log(pp[key] / qq[key]) for key in frame if pp[key] > 0)


def jensen_shannon(p: Distribution, q: Distribution, *, smoothing: float = 1e-12) -> float:
    """Compute Jensen-Shannon divergence in nats."""
    frame = union_frame(p, q)
    pp = normalize(p, frame=frame, smoothing=smoothing)
    qq = normalize(q, frame=frame, smoothing=smoothing)
    mid = {key: 0.5 * (pp[key] + qq[key]) for key in frame}
    return 0.5 * kl_divergence(pp, mid, smoothing=smoothing) + 0.5 * kl_divergence(qq, mid, smoothing=smoothing)


def js_distance(p: Distribution, q: Distribution) -> float:
    """Metric square-root Jensen-Shannon distance."""
    return sqrt(max(0.0, jensen_shannon(p, q)))


def total_variation(p: Distribution, q: Distribution) -> float:
    """Total variation distance."""
    frame = union_frame(p, q)
    pp = normalize(p, frame=frame)
    qq = normalize(q, frame=frame)
    return 0.5 * sum(abs(pp[key] - qq[key]) for key in frame)


def pairwise_js(distributions: Mapping[str, Distribution]) -> dict[tuple[str, str], float]:
    """Pairwise Jensen-Shannon divergences between named distributions."""
    names = sorted(distributions)
    output: dict[tuple[str, str], float] = {}
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            output[(left, right)] = jensen_shannon(distributions[left], distributions[right])
    return output

