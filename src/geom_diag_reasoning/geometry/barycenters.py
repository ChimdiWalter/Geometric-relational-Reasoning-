"""Barycenters and geometric averages of support states."""

from __future__ import annotations

from math import exp, log
from typing import Mapping

from geom_diag_reasoning.geometry.divergences import Distribution, jensen_shannon, normalize, union_frame


def arithmetic_barycenter(distributions: list[Distribution], weights: list[float] | None = None) -> dict[str, float]:
    """Euclidean/simplex arithmetic barycenter."""
    if not distributions:
        return {}
    frame = union_frame(*distributions)
    weights = _weights(len(distributions), weights)
    accum = {key: 0.0 for key in frame}
    for weight, dist in zip(weights, distributions, strict=True):
        norm = normalize(dist, frame=frame)
        for key in frame:
            accum[key] += weight * norm[key]
    return normalize(accum, frame=frame)


def log_linear_barycenter(
    distributions: list[Distribution],
    weights: list[float] | None = None,
    *,
    smoothing: float = 1e-8,
) -> dict[str, float]:
    """Information-geometric log-linear barycenter.

    This is a product-of-experts style mean on the simplex. It is sharper than
    arithmetic averaging and can punish labels not supported across models.
    """
    if not distributions:
        return {}
    frame = union_frame(*distributions)
    weights = _weights(len(distributions), weights)
    scores = {key: 0.0 for key in frame}
    for weight, dist in zip(weights, distributions, strict=True):
        norm = normalize(dist, frame=frame, smoothing=smoothing)
        for key in frame:
            scores[key] += weight * log(norm[key])
    return normalize({key: exp(value) for key, value in scores.items()}, frame=frame)


def frechet_objective(candidate: Distribution, distributions: list[Distribution]) -> float:
    """Average JS divergence from a candidate support state."""
    if not distributions:
        return 0.0
    return sum(jensen_shannon(candidate, dist) for dist in distributions) / len(distributions)


def model_disagreement(distributions: Mapping[str, Distribution]) -> dict[str, float]:
    """Summarize geometric disagreement across model support states."""
    if len(distributions) < 2:
        return {"mean_js": 0.0, "max_js": 0.0, "num_pairs": 0.0}
    values = []
    names = sorted(distributions)
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            values.append(jensen_shannon(distributions[left], distributions[right]))
    return {
        "mean_js": sum(values) / len(values),
        "max_js": max(values),
        "num_pairs": float(len(values)),
    }


def _weights(n: int, weights: list[float] | None) -> list[float]:
    if weights is None:
        return [1.0 / n for _ in range(n)]
    if len(weights) != n:
        raise ValueError("weights length must match distributions")
    total = sum(max(0.0, value) for value in weights)
    if total <= 0:
        return [1.0 / n for _ in range(n)]
    return [max(0.0, value) / total for value in weights]

