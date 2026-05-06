"""Geometric-relational disagreement analysis."""

from __future__ import annotations

from typing import Any

from geom_diag_reasoning.bridge.projection import project_support_to_regions
from geom_diag_reasoning.core.types import RelationSpace, SupportState
from geom_diag_reasoning.geometry.barycenters import arithmetic_barycenter, model_disagreement
from geom_diag_reasoning.geometry.divergences import jensen_shannon
from geom_diag_reasoning.relations.incompatibility import support_incompatibility
from geom_diag_reasoning.relations.region_builder import RegionBuildResult


def pairwise_divergence_matrix(states: list[SupportState], regions: RegionBuildResult | None = None) -> list[dict[str, Any]]:
    """Return pairwise singleton and optional region-space JS divergences."""
    rows: list[dict[str, Any]] = []
    for i, left in enumerate(states):
        for right in states[i + 1 :]:
            row: dict[str, Any] = {
                "left_model": left.model_id,
                "right_model": right.model_id,
                "js_singleton": jensen_shannon(left.support, right.support),
            }
            if regions is not None:
                left_region = project_support_to_regions(left.support, regions.node_to_region)
                right_region = project_support_to_regions(right.support, regions.node_to_region)
                row["js_region"] = jensen_shannon(left_region, right_region)
                row["js_drop_after_projection"] = row["js_singleton"] - row["js_region"]
            rows.append(row)
    return rows


def case_disagreement_summary(
    states: list[SupportState],
    space: RelationSpace,
    regions: RegionBuildResult,
) -> dict[str, float]:
    """Summarize lexical/granularity vs incompatibility disagreement."""
    singleton = model_disagreement({state.model_id: state.support for state in states})
    region = model_disagreement(
        {state.model_id: project_support_to_regions(state.support, regions.node_to_region) for state in states}
    )
    centroid = arithmetic_barycenter([state.support for state in states])
    return {
        "mean_js_singleton": singleton["mean_js"],
        "max_js_singleton": singleton["max_js"],
        "mean_js_region": region["mean_js"],
        "max_js_region": region["max_js"],
        "lexical_granularity_component": max(0.0, singleton["mean_js"] - region["mean_js"]),
        "region_instability": max(0.0, region["mean_js"]),
        "relational_incompatibility": support_incompatibility(space, centroid),
        "num_regions": float(len(regions.regions)),
        "num_merges": float(len(regions.merge_records)),
    }


def disagreement_bucket(summary: dict[str, float]) -> str:
    """Categorize a case-level disagreement pattern."""
    lexical = summary.get("lexical_granularity_component", 0.0)
    region = summary.get("region_instability", 0.0)
    incompat = summary.get("relational_incompatibility", 0.0)
    if incompat >= 0.2:
        return "true_relational_incompatibility"
    if lexical >= 0.08 and region < 0.12:
        return "lexical_or_granularity_disagreement"
    if region >= 0.18:
        return "diffuse_region_disagreement"
    if lexical >= 0.04:
        return "partially_collapsed_disagreement"
    return "low_disagreement"

