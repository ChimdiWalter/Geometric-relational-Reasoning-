"""Relational closure operations."""

from __future__ import annotations

from geom_diag_reasoning.core.types import RelationSpace
from geom_diag_reasoning.relations.fuzzy_preorder import hom_value


def max_min_closure(space: RelationSpace) -> dict[tuple[str, str], float]:
    """Compute max-min transitive closure of fuzzy hom-values."""
    nodes = sorted(space.nodes)
    values: dict[tuple[str, str], float] = {}
    for a in nodes:
        for b in nodes:
            values[(a, b)] = hom_value(space.get(a, b))
    for k in nodes:
        for i in nodes:
            for j in nodes:
                values[(i, j)] = max(values[(i, j)], min(values[(i, k)], values[(k, j)]))
    return values

