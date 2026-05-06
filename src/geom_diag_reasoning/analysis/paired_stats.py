"""Paired statistical inference for method comparisons."""

from __future__ import annotations

from collections import defaultdict
from math import comb, sqrt
from random import Random
from statistics import mean
from typing import Any

from geom_diag_reasoning.core.utils import safe_float


BINARY_METRICS = {"top_1", "top_3", "top_5", "region_top_1", "region_top_3", "region_top_5"}


def paired_comparison(
    rows: list[dict[str, Any]],
    *,
    baseline: str,
    comparator: str,
    metrics: list[str] | None = None,
    n_bootstrap: int = 2000,
    seed: int = 13,
) -> list[dict[str, Any]]:
    """Compute paired deltas baseline - comparator."""
    metrics = metrics or ["top_1", "top_5", "mrr", "region_top_5", "region_mrr"]
    output = []
    for metric in metrics:
        left, right = _aligned(rows, baseline, comparator, metric)
        delta = _bootstrap_delta(left, right, n_bootstrap=n_bootstrap, seed=seed)
        result: dict[str, Any] = {
            "baseline": baseline,
            "comparator": comparator,
            "metric": metric,
            **delta,
            "sign_flip_p": _sign_flip_p(left, right, seed=seed),
            "paired_dz": _paired_dz(left, right),
        }
        if metric in BINARY_METRICS:
            result.update(_mcnemar(left, right))
        output.append(result)
    return output


def compare_many(
    rows: list[dict[str, Any]],
    *,
    baseline: str,
    comparators: list[str],
    n_bootstrap: int = 2000,
    seed: int = 13,
) -> list[dict[str, Any]]:
    """Compare one baseline against many methods."""
    output: list[dict[str, Any]] = []
    for comparator in comparators:
        output.extend(
            paired_comparison(rows, baseline=baseline, comparator=comparator, n_bootstrap=n_bootstrap, seed=seed)
        )
    return output


def _aligned(rows: list[dict[str, Any]], baseline: str, comparator: str, metric: str) -> tuple[list[float], list[float]]:
    table: dict[str, dict[str, float]] = defaultdict(dict)
    for row in rows:
        method = str(row.get("method", ""))
        if method in {baseline, comparator}:
            table[str(row.get("case_id", ""))][method] = safe_float(row.get(metric))
    cases = sorted(case for case, values in table.items() if baseline in values and comparator in values)
    return [table[case][baseline] for case in cases], [table[case][comparator] for case in cases]


def _bootstrap_delta(left: list[float], right: list[float], *, n_bootstrap: int, seed: int) -> dict[str, float]:
    if not left:
        return {"n": 0.0, "mean_delta": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    diffs = [a - b for a, b in zip(left, right, strict=True)]
    rng = Random(seed)
    draws = [mean(diffs[rng.randrange(len(diffs))] for _ in diffs) for _ in range(n_bootstrap)]
    draws.sort()
    return {
        "n": float(len(diffs)),
        "mean_delta": mean(diffs),
        "ci_low": draws[int(0.025 * len(draws))],
        "ci_high": draws[min(len(draws) - 1, int(0.975 * len(draws)))],
    }


def _sign_flip_p(left: list[float], right: list[float], *, seed: int, n_permutations: int = 5000) -> float:
    if not left:
        return 1.0
    diffs = [a - b for a, b in zip(left, right, strict=True)]
    observed = abs(mean(diffs))
    rng = Random(seed)
    extreme = 0
    for _ in range(n_permutations):
        value = abs(mean(diff if rng.random() < 0.5 else -diff for diff in diffs))
        extreme += int(value >= observed)
    return (extreme + 1.0) / (n_permutations + 1.0)


def _mcnemar(left: list[float], right: list[float]) -> dict[str, float]:
    b = sum(1 for a, c in zip(left, right, strict=True) if a > 0.5 and c <= 0.5)
    c = sum(1 for a, c_ in zip(left, right, strict=True) if a <= 0.5 and c_ > 0.5)
    n = b + c
    if n == 0:
        p = 1.0
    else:
        tail = sum(comb(n, k) for k in range(min(b, c) + 1)) / (2**n)
        p = min(1.0, 2.0 * tail)
    return {"mcnemar_left_only": float(b), "mcnemar_right_only": float(c), "mcnemar_p": p}


def _paired_dz(left: list[float], right: list[float]) -> float:
    if len(left) < 2:
        return 0.0
    diffs = [a - b for a, b in zip(left, right, strict=True)]
    m = mean(diffs)
    variance = sum((value - m) ** 2 for value in diffs) / (len(diffs) - 1)
    return m / sqrt(variance) if variance > 0 else 0.0

