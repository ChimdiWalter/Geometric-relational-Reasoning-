"""Contradiction and incompatibility summaries."""

from __future__ import annotations

from geom_diag_reasoning.core.types import RelationKind, RelationSpace


def incompatibility(space: RelationSpace, left: str, right: str) -> float:
    """Symmetric incompatibility from directed contradiction scores."""
    ab = space.get(left, right)
    ba = space.get(right, left)
    if ab.relation == RelationKind.CONFLICTS or ba.relation == RelationKind.CONFLICTS:
        return max(ab.contradiction, ba.contradiction, 0.75)
    return max(ab.contradiction, ba.contradiction)


def support_incompatibility(space: RelationSpace, support: dict[str, float]) -> float:
    """Expected pairwise incompatibility inside one support state."""
    keys = sorted(support)
    total = 0.0
    weight = 0.0
    for i, left in enumerate(keys):
        for right in keys[i + 1 :]:
            pair_weight = support[left] * support[right]
            total += pair_weight * incompatibility(space, left, right)
            weight += pair_weight
    return total / weight if weight > 0 else 0.0

