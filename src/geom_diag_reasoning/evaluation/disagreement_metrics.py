"""Disagreement metrics for model support states."""

from __future__ import annotations

from geom_diag_reasoning.bridge.geometric_relational import disagreement_decomposition, geometric_relation_tension
from geom_diag_reasoning.core.types import RelationSpace, SupportState


def disagreement_metrics(states: list[SupportState], space: RelationSpace, mapping: dict[str, str]) -> dict[str, float]:
    """Return combined geometry and relation disagreement metrics."""
    return {
        **disagreement_decomposition(states, space, mapping),
        **geometric_relation_tension(states, space, mapping),
    }

