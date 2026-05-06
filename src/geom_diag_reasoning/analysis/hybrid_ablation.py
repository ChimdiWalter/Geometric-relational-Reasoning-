"""Hybrid weight ablation helpers."""

from __future__ import annotations

from typing import Any

from geom_diag_reasoning.core.types import CaseRecord, RelationSpace, SupportState
from geom_diag_reasoning.decision.hybrid_ranking import HybridWeights, weighted_hybrid_scores
from geom_diag_reasoning.decision.ranking import rank_scores
from geom_diag_reasoning.evaluation.clinical_region_metrics import region_recovery_metrics
from geom_diag_reasoning.evaluation.exact_metrics import ranking_metrics
from geom_diag_reasoning.relations.region_builder import RegionBuildResult


def evaluate_hybrid_weights(
    case: CaseRecord,
    states: list[SupportState],
    space: RelationSpace,
    regions: RegionBuildResult,
    labels: dict[str, str],
    *,
    weights: HybridWeights,
    neighborhood_radius: float = 0.08,
) -> dict[str, Any]:
    """Evaluate one hybrid-weight setting on one case."""
    scores = weighted_hybrid_scores(
        states,
        space,
        regions,
        weights=weights,
        neighborhood_radius=neighborhood_radius,
    )
    ranking = rank_scores(scores, labels)
    return {
        "case_id": case.case_id,
        "method": "hybrid_grid",
        "geometry_weight": weights.geometry,
        "region_weight": weights.region,
        "compatibility_weight": weights.compatibility,
        "neighborhood_weight": weights.neighborhood,
        "contradiction_penalty": weights.contradiction_penalty,
        "disagreement_penalty": weights.disagreement_penalty,
        "neighborhood_radius": neighborhood_radius,
        **ranking_metrics(ranking, case.gold_diagnoses),
        **region_recovery_metrics(ranking, case.gold_diagnoses, regions.node_to_region, regions.regions),
    }

