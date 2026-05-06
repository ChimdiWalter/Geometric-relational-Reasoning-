"""Abstention rules for geometric-relational uncertainty."""

from __future__ import annotations


def should_abstain(disagreement: dict[str, float], *, js_threshold: float = 0.18, incompat_threshold: float = 0.2) -> bool:
    """Return whether uncertainty is high enough to abstain/escalate."""
    return (
        float(disagreement.get("mean_js_singleton", 0.0)) >= js_threshold
        and float(disagreement.get("relational_incompatibility", 0.0)) >= incompat_threshold
    )


def abstention_reason(disagreement: dict[str, float]) -> str:
    """Return a short interpretable abstention reason."""
    if should_abstain(disagreement):
        return "geometrically diffuse and relationally incompatible"
    if float(disagreement.get("region_disagreement_drop", 0.0)) > 0.05:
        return "singleton disagreement collapses in quotient region"
    if float(disagreement.get("mean_js_singleton", 0.0)) > 0.18:
        return "geometrically diffuse but relationally compatible"
    return "decision region stable"

