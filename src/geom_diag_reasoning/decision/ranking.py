"""Ranking rules over support states and quotient regions."""

from __future__ import annotations

from typing import Any

from geom_diag_reasoning.bridge.geometric_relational import hybrid_geometric_relational_scores
from geom_diag_reasoning.bridge.projection import lift_region_scores, project_support_to_regions
from geom_diag_reasoning.core.types import RelationSpace, SupportState
from geom_diag_reasoning.decision.hybrid_ranking import weighted_hybrid_scores
from geom_diag_reasoning.geometry.barycenters import arithmetic_barycenter, log_linear_barycenter
from geom_diag_reasoning.relations.region_builder import RegionBuildResult, build_regions


def flat_confidence_average(states: list[SupportState]) -> dict[str, float]:
    """Flat confidence average baseline."""
    return arithmetic_barycenter([state.support for state in states])


def geometry_only_scores(states: list[SupportState], *, mode: str = "log_linear") -> dict[str, float]:
    """Geometry-only centroid ranking."""
    if mode == "arithmetic":
        return arithmetic_barycenter([state.support for state in states])
    return log_linear_barycenter([state.support for state in states])


def quotient_region_scores(states: list[SupportState], mapping: dict[str, str]) -> dict[str, float]:
    """Region-only support lifted back to singleton coordinates."""
    centroid = flat_confidence_average(states)
    region_scores = project_support_to_regions(centroid, mapping)
    return lift_region_scores(region_scores, mapping, frame=sorted(centroid))


def hybrid_scores(states: list[SupportState], space: RelationSpace, mapping: dict[str, str]) -> dict[str, float]:
    """Hybrid geometry + relation ranking."""
    return hybrid_geometric_relational_scores(states, space, mapping)


def rank_scores(scores: dict[str, float], labels: dict[str, str] | None = None) -> list[dict[str, Any]]:
    """Turn a score mapping into ranked rows."""
    labels = labels or {}
    return [
        {
            "rank": rank,
            "hypothesis_id": key,
            "label": labels.get(key, key.replace("_", " ")),
            "score": value,
        }
        for rank, (key, value) in enumerate(
            sorted(scores.items(), key=lambda item: (-item[1], item[0])),
            start=1,
        )
    ]


def all_rankings(
    states: list[SupportState],
    space: RelationSpace,
    mapping: dict[str, str],
    labels: dict[str, str],
) -> dict[str, list[dict[str, Any]]]:
    """Compute required method comparisons."""
    region_result = RegionBuildResult(
        regions=[],
        node_to_region=mapping,
        region_confidence={region: 1.0 for region in set(mapping.values())},
        soft_membership={},
    )
    if not mapping:
        region_result = build_regions(space)
    methods = {
        "flat_confidence_average": flat_confidence_average(states),
        "geometry_only": geometry_only_scores(states),
        "quotient_region_only": quotient_region_scores(states, mapping),
        "hybrid_geometry_relation": hybrid_scores(states, space, mapping),
        "hybrid_geometry_relation_v2": weighted_hybrid_scores(states, space, region_result),
    }
    return {name: rank_scores(scores, labels) for name, scores in methods.items()}
