"""Joint geometric-relational summaries and hybrid scores."""

from __future__ import annotations

from geom_diag_reasoning.bridge.projection import project_support_to_regions
from geom_diag_reasoning.core.types import RelationSpace, SupportState
from geom_diag_reasoning.geometry.barycenters import arithmetic_barycenter, log_linear_barycenter, model_disagreement
from geom_diag_reasoning.geometry.divergences import jensen_shannon, normalize
from geom_diag_reasoning.relations.incompatibility import support_incompatibility


def disagreement_decomposition(
    states: list[SupportState],
    space: RelationSpace,
    node_to_region: dict[str, str],
) -> dict[str, float]:
    """Compare singleton-space and quotient-region geometric disagreement."""
    singleton = {state.model_id: state.support for state in states}
    region = {state.model_id: project_support_to_regions(state.support, node_to_region) for state in states}
    singleton_geom = model_disagreement(singleton)
    region_geom = model_disagreement(region)
    centroid = arithmetic_barycenter([state.support for state in states])
    return {
        "mean_js_singleton": singleton_geom["mean_js"],
        "max_js_singleton": singleton_geom["max_js"],
        "mean_js_region": region_geom["mean_js"],
        "max_js_region": region_geom["max_js"],
        "region_disagreement_drop": singleton_geom["mean_js"] - region_geom["mean_js"],
        "relational_incompatibility": support_incompatibility(space, centroid),
    }


def hybrid_geometric_relational_scores(
    states: list[SupportState],
    space: RelationSpace,
    node_to_region: dict[str, str],
    *,
    alpha_geometry: float = 0.55,
    beta_region: float = 0.35,
    gamma_compatibility: float = 0.10,
    contradiction_penalty: float = 0.20,
) -> dict[str, float]:
    """Score diagnoses by combining geometric centroid and relational regions."""
    if not states:
        return {}
    frame = sorted({key for state in states for key in state.support})
    arithmetic = arithmetic_barycenter([state.support for state in states])
    geometric = log_linear_barycenter([state.support for state in states])
    region_support = project_support_to_regions(arithmetic, node_to_region)
    raw: dict[str, float] = {}
    for node in frame:
        region = node_to_region.get(node, f"region_{node}")
        compatibility = _compatibility_to_supported_region(node, arithmetic, space)
        contradiction = _contradiction_to_supported_region(node, arithmetic, space)
        raw[node] = (
            alpha_geometry * geometric.get(node, 0.0)
            + beta_region * region_support.get(region, 0.0)
            + gamma_compatibility * compatibility
            - contradiction_penalty * contradiction
        )
    return normalize({key: max(0.0, value) for key, value in raw.items()}, frame=frame)


def geometric_relation_tension(
    states: list[SupportState],
    space: RelationSpace,
    node_to_region: dict[str, str],
) -> dict[str, float]:
    """Quantify when geometry and relations disagree."""
    if len(states) < 2:
        return {"geometry_relation_tension": 0.0}
    singleton = {state.model_id: state.support for state in states}
    region = {state.model_id: project_support_to_regions(state.support, node_to_region) for state in states}
    tensions = []
    names = sorted(singleton)
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            js_single = jensen_shannon(singleton[left], singleton[right])
            js_region = jensen_shannon(region[left], region[right])
            tensions.append(max(0.0, js_single - js_region))
    return {"geometry_relation_tension": sum(tensions) / len(tensions) if tensions else 0.0}


def _compatibility_to_supported_region(node: str, support: dict[str, float], space: RelationSpace) -> float:
    total = 0.0
    for other, value in support.items():
        edge = space.get(node, other)
        total += value * max(edge.overlap, edge.entailment)
    return total


def _contradiction_to_supported_region(node: str, support: dict[str, float], space: RelationSpace) -> float:
    total = 0.0
    for other, value in support.items():
        total += value * max(space.get(node, other).contradiction, space.get(other, node).contradiction)
    return total

