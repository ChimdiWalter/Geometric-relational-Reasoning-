"""Tunable hybrid geometry + relation ranking family."""

from __future__ import annotations

from dataclasses import dataclass

from geom_diag_reasoning.bridge.projection import project_support_to_regions
from geom_diag_reasoning.core.types import RelationSpace, SupportState
from geom_diag_reasoning.geometry.barycenters import arithmetic_barycenter, log_linear_barycenter
from geom_diag_reasoning.geometry.divergences import jensen_shannon, normalize
from geom_diag_reasoning.relations.region_builder import RegionBuildResult


@dataclass(frozen=True)
class HybridWeights:
    """Weights for the hybrid geometric-relational score."""

    geometry: float = 0.50
    region: float = 0.28
    compatibility: float = 0.12
    neighborhood: float = 0.10
    contradiction_penalty: float = 0.15
    disagreement_penalty: float = 0.05


FLAGSHIP_HYBRID_WEIGHTS = HybridWeights(geometry=0.50, region=0.28, compatibility=0.12, neighborhood=0.10)
HIGH_REGION_HYBRID_WEIGHTS = HybridWeights(geometry=0.35, region=0.42, compatibility=0.12, neighborhood=0.11)
FLAGSHIP_NEIGHBORHOOD_RADIUS = 0.08


def weighted_hybrid_scores(
    states: list[SupportState],
    space: RelationSpace,
    regions: RegionBuildResult,
    *,
    weights: HybridWeights | None = None,
    neighborhood_radius: float = 0.08,
) -> dict[str, float]:
    """Compute a tunable hybrid score over singleton diagnoses."""
    weights = weights or HybridWeights()
    if not states:
        return {}
    frame = sorted({key for state in states for key in state.support})
    arithmetic = arithmetic_barycenter([state.support for state in states])
    geometric = log_linear_barycenter([state.support for state in states])
    region_support = project_support_to_regions(arithmetic, regions.node_to_region)
    stability = region_stability_scores(states, regions)
    disagreement = _node_disagreement(states, frame)
    raw: dict[str, float] = {}
    for node in frame:
        region_id = regions.node_to_region.get(node, f"region_{node}")
        region_score = region_support.get(region_id, 0.0) * regions.region_confidence.get(region_id, 1.0)
        compatibility = _compatibility(node, arithmetic, space)
        contradiction = _contradiction(node, arithmetic, space)
        neighborhood = _neighborhood_borrow(node, arithmetic, space, radius=neighborhood_radius)
        raw[node] = (
            weights.geometry * geometric.get(node, 0.0)
            + weights.region * region_score
            + weights.compatibility * compatibility
            + weights.neighborhood * neighborhood
            + 0.05 * stability.get(region_id, 0.0)
            - weights.contradiction_penalty * contradiction
            - weights.disagreement_penalty * disagreement.get(node, 0.0)
        )
    return normalize({key: max(0.0, value) for key, value in raw.items()}, frame=frame)


def flagship_hybrid_scores(
    states: list[SupportState],
    space: RelationSpace,
    regions: RegionBuildResult,
) -> dict[str, float]:
    """Return the Paper 2 flagship hybrid score."""
    return weighted_hybrid_scores(
        states,
        space,
        regions,
        weights=FLAGSHIP_HYBRID_WEIGHTS,
        neighborhood_radius=FLAGSHIP_NEIGHBORHOOD_RADIUS,
    )


def high_region_hybrid_scores(
    states: list[SupportState],
    space: RelationSpace,
    regions: RegionBuildResult,
) -> dict[str, float]:
    """Return a region-heavier sensitivity variant."""
    return weighted_hybrid_scores(
        states,
        space,
        regions,
        weights=HIGH_REGION_HYBRID_WEIGHTS,
        neighborhood_radius=FLAGSHIP_NEIGHBORHOOD_RADIUS,
    )


def divergence_penalized_region_scores(
    states: list[SupportState],
    regions: RegionBuildResult,
    *,
    penalty: float = 0.25,
) -> dict[str, float]:
    """Rank by quotient-region support penalized by within-region instability."""
    if not states:
        return {}
    frame = sorted({key for state in states for key in state.support})
    centroid = arithmetic_barycenter([state.support for state in states])
    region_support = project_support_to_regions(centroid, regions.node_to_region)
    stability = region_stability_scores(states, regions)
    raw = {}
    for node in frame:
        region = regions.node_to_region.get(node, f"region_{node}")
        raw[node] = region_support.get(region, 0.0) * (1.0 - penalty * (1.0 - stability.get(region, 0.0)))
    return normalize(raw, frame=frame)


def region_stability_scores(states: list[SupportState], regions: RegionBuildResult) -> dict[str, float]:
    """Score how stable each region is across model support states."""
    if len(states) < 2:
        return {region.region_id: 1.0 for region in regions.regions}
    projected = [project_support_to_regions(state.support, regions.node_to_region) for state in states]
    stability: dict[str, float] = {}
    for region in [item.region_id for item in regions.regions]:
        values = [dist.get(region, 0.0) for dist in projected]
        mean = sum(values) / len(values)
        variance = sum((value - mean) ** 2 for value in values) / len(values)
        stability[region] = max(0.0, 1.0 - variance * 4.0)
    return stability


def _node_disagreement(states: list[SupportState], frame: list[str]) -> dict[str, float]:
    values: dict[str, float] = {}
    for node in frame:
        masses = [state.support.get(node, 0.0) for state in states]
        mean = sum(masses) / len(masses)
        values[node] = sum(abs(value - mean) for value in masses) / len(masses)
    return values


def _compatibility(node: str, support: dict[str, float], space: RelationSpace) -> float:
    return sum(value * max(space.get(node, other).overlap, space.get(node, other).entailment) for other, value in support.items())


def _contradiction(node: str, support: dict[str, float], space: RelationSpace) -> float:
    return sum(
        value * max(space.get(node, other).contradiction, space.get(other, node).contradiction)
        for other, value in support.items()
    )


def _neighborhood_borrow(node: str, support: dict[str, float], space: RelationSpace, *, radius: float) -> float:
    total = 0.0
    anchor = {node: 1.0}
    for other, value in support.items():
        relation = max(space.get(node, other).overlap, space.get(other, node).overlap)
        if relation <= 0:
            continue
        if jensen_shannon(anchor, {other: 1.0}) <= radius or relation >= 0.55:
            total += value * relation
    return total
