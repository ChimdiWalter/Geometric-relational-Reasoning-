"""Quotient and region construction from enriched relations."""

from __future__ import annotations

from geom_diag_reasoning.core.types import QuotientRegion, RelationKind, RelationSpace
from geom_diag_reasoning.relations.region_builder import RegionBuildConfig, build_regions


def quotient_regions(
    space: RelationSpace,
    *,
    equivalence_threshold: float = 0.85,
    include_strong_overlap: bool = True,
) -> tuple[list[QuotientRegion], dict[str, str]]:
    """Build quotient regions from equivalence and strong symmetric overlap."""
    if include_strong_overlap:
        result = build_regions(
            space,
            config=RegionBuildConfig(
                equivalence_threshold=equivalence_threshold,
                symmetric_overlap_threshold=0.75,
                include_overlap=True,
                include_subsumption=False,
            ),
        )
        return result.regions, result.node_to_region
    parent = {node: node for node in space.nodes}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    nodes = sorted(space.nodes)
    for i, left in enumerate(nodes):
        for right in nodes[i + 1 :]:
            ab = space.get(left, right)
            ba = space.get(right, left)
            equivalent = (
                ab.relation == RelationKind.EQUIVALENT
                or ba.relation == RelationKind.EQUIVALENT
                or (ab.entailment >= equivalence_threshold and ba.entailment >= equivalence_threshold)
            )
            strong_overlap = include_strong_overlap and min(ab.overlap, ba.overlap) >= 0.75
            if equivalent or strong_overlap:
                union(left, right)

    grouped: dict[str, set[str]] = {}
    for node in nodes:
        grouped.setdefault(find(node), set()).add(node)

    regions: list[QuotientRegion] = []
    mapping: dict[str, str] = {}
    for root, members in sorted(grouped.items()):
        representative = _choose_representative(members, space)
        region_id = f"region_{representative}"
        label = space.nodes.get(representative, representative.replace("_", " "))
        regions.append(QuotientRegion(region_id, members, representative, label))
        for member in members:
            mapping[member] = region_id
    return regions, mapping


def _choose_representative(members: set[str], space: RelationSpace) -> str:
    """Choose shortest stable clinical label as representative."""
    return sorted(members, key=lambda key: (len(space.nodes.get(key, key)), key))[0]
