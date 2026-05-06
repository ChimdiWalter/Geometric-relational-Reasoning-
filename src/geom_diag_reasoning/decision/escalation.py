"""Clinician-facing escalation labels."""

from __future__ import annotations

from geom_diag_reasoning.decision.abstention import abstention_reason, should_abstain


def escalation_label(disagreement: dict[str, float], *, top_region_recovered: bool = False) -> str:
    """Create a clinician-interpretable escalation label."""
    if should_abstain(disagreement):
        return "recommend_human_review_geometric_relational_conflict"
    if top_region_recovered and float(disagreement.get("region_disagreement_drop", 0.0)) > 0.05:
        return "stable_region_but_unstable_singleton"
    if float(disagreement.get("mean_js_region", 0.0)) < 0.05:
        return "stable_diagnostic_region"
    return "review_suggested"


def escalation_summary(disagreement: dict[str, float], *, top_region_recovered: bool = False) -> dict[str, str]:
    """Return escalation label and reason."""
    return {
        "escalation": escalation_label(disagreement, top_region_recovered=top_region_recovered),
        "escalation_reason": abstention_reason(disagreement),
    }

