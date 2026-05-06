"""Projection from singleton diagnosis support to quotient-region support."""

from __future__ import annotations

from geom_diag_reasoning.geometry.divergences import normalize


def project_support_to_regions(
    support: dict[str, float],
    node_to_region: dict[str, str],
) -> dict[str, float]:
    """Aggregate singleton support into quotient-region support."""
    projected: dict[str, float] = {}
    for node, value in support.items():
        region = node_to_region.get(node, f"region_{node}")
        projected[region] = projected.get(region, 0.0) + max(0.0, float(value))
    return normalize(projected)


def lift_region_scores(
    region_scores: dict[str, float],
    node_to_region: dict[str, str],
    *,
    frame: list[str],
) -> dict[str, float]:
    """Lift region scores back to singleton nodes for evaluation."""
    members: dict[str, list[str]] = {}
    for node in frame:
        members.setdefault(node_to_region.get(node, f"region_{node}"), []).append(node)
    lifted = {node: 0.0 for node in frame}
    for region, nodes in members.items():
        share = region_scores.get(region, 0.0) / len(nodes) if nodes else 0.0
        for node in nodes:
            lifted[node] += share
    return normalize(lifted, frame=frame)

