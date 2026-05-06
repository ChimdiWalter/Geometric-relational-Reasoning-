"""Region-support objects for geometric-relational experiments."""

from __future__ import annotations

from geom_diag_reasoning.bridge.projection import project_support_to_regions
from geom_diag_reasoning.core.types import QuotientRegion, SupportState


def region_labels(regions: list[QuotientRegion]) -> dict[str, str]:
    """Return region ID to display label mapping."""
    return {region.region_id: region.label for region in regions}


def region_support_states(
    states: list[SupportState],
    mapping: dict[str, str],
) -> dict[str, dict[str, float]]:
    """Project all support states to quotient-region coordinates."""
    return {state.model_id: project_support_to_regions(state.support, mapping) for state in states}

