"""Quotient-region and clinically related recovery metrics."""

from __future__ import annotations

from typing import Any

from geom_diag_reasoning.core.types import QuotientRegion
from geom_diag_reasoning.core.utils import normalize_key


def region_recovery_metrics(
    ranking: list[dict[str, Any]],
    gold: list[str],
    node_to_region: dict[str, str],
    regions: list[QuotientRegion],
    *,
    top_ks: tuple[int, ...] = (1, 3, 5),
) -> dict[str, float]:
    """Compute recovery after quotienting singleton diagnoses into regions."""
    member_to_region = dict(node_to_region)
    for region in regions:
        for member in region.members:
            member_to_region[member] = region.region_id
    gold_regions = {
        member_to_region.get(normalize_key(label), f"region_{normalize_key(label)}")
        for label in gold
    }
    ranked_regions = [
        member_to_region.get(normalize_key(str(row.get("hypothesis_id", ""))), f"region_{normalize_key(str(row.get('hypothesis_id', '')))}")
        for row in ranking
    ]
    metrics: dict[str, float] = {}
    for k in top_ks:
        metrics[f"region_top_{k}"] = float(any(region in gold_regions for region in ranked_regions[:k]))
    rr = 0.0
    for index, region in enumerate(ranked_regions, start=1):
        if region in gold_regions:
            rr = 1.0 / index
            break
    metrics["region_mrr"] = rr
    return metrics

