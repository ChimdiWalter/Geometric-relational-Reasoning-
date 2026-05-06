"""Exact singleton ranking metrics."""

from __future__ import annotations

from typing import Any

from geom_diag_reasoning.core.utils import normalize_key


def ranking_metrics(ranking: list[dict[str, Any]], gold: list[str], *, top_ks: tuple[int, ...] = (1, 3, 5)) -> dict[str, float]:
    """Compute exact top-k and reciprocal-rank metrics."""
    gold_keys = {normalize_key(item) for item in gold}
    ranked = [normalize_key(str(row.get("hypothesis_id", row.get("label", "")))) for row in ranking]
    metrics: dict[str, float] = {}
    for k in top_ks:
        metrics[f"top_{k}"] = float(any(item in gold_keys for item in ranked[:k]))
    rr = 0.0
    for index, item in enumerate(ranked, start=1):
        if item in gold_keys:
            rr = 1.0 / index
            break
    metrics["mrr"] = rr
    return metrics

