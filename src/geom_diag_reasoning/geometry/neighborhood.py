"""Geometric neighborhoods in support-state space."""

from __future__ import annotations

from geom_diag_reasoning.geometry.divergences import Distribution, jensen_shannon


def nearest_support_states(
    query: Distribution,
    candidates: dict[str, Distribution],
    *,
    limit: int = 5,
) -> list[dict[str, float | str]]:
    """Return nearest candidate support states under JS divergence."""
    rows = [
        {"name": name, "js_divergence": jensen_shannon(query, dist)}
        for name, dist in candidates.items()
    ]
    return sorted(rows, key=lambda row: (float(row["js_divergence"]), str(row["name"])))[:limit]


def support_neighborhood(
    query: Distribution,
    candidates: dict[str, Distribution],
    *,
    radius: float,
) -> list[str]:
    """Return candidate names inside a JS radius."""
    return [
        str(row["name"])
        for row in nearest_support_states(query, candidates, limit=len(candidates))
        if float(row["js_divergence"]) <= radius
    ]

