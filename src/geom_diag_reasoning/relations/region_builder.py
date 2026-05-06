"""Stronger quotient-region construction for diagnosis spaces."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from geom_diag_reasoning.core.types import QuotientRegion, RelationKind, RelationSpace
from geom_diag_reasoning.relations.closure import max_min_closure


@dataclass(frozen=True)
class RegionBuildConfig:
    """Configuration for clinically conservative region construction."""

    equivalence_threshold: float = 0.86
    symmetric_overlap_threshold: float = 0.78
    subsumption_threshold: float = 0.88
    include_overlap: bool = True
    include_subsumption: bool = False
    closure_depth: int = 1
    min_region_confidence: float = 0.0


@dataclass(slots=True)
class RegionBuildResult:
    """Region construction result with confidence and soft memberships."""

    regions: list[QuotientRegion]
    node_to_region: dict[str, str]
    region_confidence: dict[str, float]
    soft_membership: dict[str, dict[str, float]]
    merge_records: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


def build_regions(space: RelationSpace, *, config: RegionBuildConfig | None = None) -> RegionBuildResult:
    """Build quotient regions with confidence scores and soft memberships."""
    config = config or RegionBuildConfig()
    nodes = sorted(space.nodes)
    parent = {node: node for node in nodes}
    records: list[dict[str, Any]] = []

    def find(node: str) -> str:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(left: str, right: str, reason: str, confidence: float) -> None:
        root_left = find(left)
        root_right = find(right)
        if root_left == root_right:
            return
        chosen = min(root_left, root_right)
        other = max(root_left, root_right)
        parent[other] = chosen
        records.append({"source": left, "target": right, "reason": reason, "confidence": confidence})

    closure = max_min_closure(space) if config.closure_depth > 0 else {}
    for i, left in enumerate(nodes):
        for right in nodes[i + 1 :]:
            ab = space.get(left, right)
            ba = space.get(right, left)
            equivalent_score = max(
                float(ab.relation == RelationKind.EQUIVALENT),
                float(ba.relation == RelationKind.EQUIVALENT),
                min(ab.entailment, ba.entailment),
                min(closure.get((left, right), 0.0), closure.get((right, left), 0.0)),
            )
            overlap_score = min(ab.overlap, ba.overlap)
            subsumption_score = max(
                ab.entailment if ab.relation == RelationKind.SUBSUMES else 0.0,
                ba.entailment if ba.relation == RelationKind.SUBSUMES else 0.0,
            )
            if equivalent_score >= config.equivalence_threshold:
                union(left, right, "equivalence_or_bidirectional_entailment", equivalent_score)
            elif config.include_overlap and overlap_score >= config.symmetric_overlap_threshold:
                union(left, right, "strong_symmetric_overlap", overlap_score)
            elif config.include_subsumption and subsumption_score >= config.subsumption_threshold:
                union(left, right, "strong_subsumption", subsumption_score)

    grouped: dict[str, set[str]] = {}
    for node in nodes:
        grouped.setdefault(find(node), set()).add(node)

    regions: list[QuotientRegion] = []
    mapping: dict[str, str] = {}
    confidence: dict[str, float] = {}
    for _, members in sorted(grouped.items()):
        representative = choose_representative(members, space)
        region_id = f"region_{representative}"
        label = space.nodes.get(representative, representative.replace("_", " "))
        region_confidence = _region_confidence(members, space)
        if region_confidence < config.min_region_confidence and len(members) > 1:
            # Keep conservative singleton regions if region support is weak.
            for member in sorted(members):
                member_region = f"region_{member}"
                regions.append(QuotientRegion(member_region, {member}, member, space.nodes.get(member, member.replace("_", " "))))
                mapping[member] = member_region
                confidence[member_region] = 1.0
            continue
        regions.append(
            QuotientRegion(
                region_id,
                members,
                representative,
                label,
                metadata={"region_confidence": region_confidence, "size": len(members)},
            )
        )
        confidence[region_id] = region_confidence
        for member in members:
            mapping[member] = region_id

    soft = soft_memberships(space, regions)
    return RegionBuildResult(
        regions=regions,
        node_to_region=mapping,
        region_confidence=confidence,
        soft_membership=soft,
        merge_records=records,
        metadata={
            "num_nodes": len(nodes),
            "num_regions": len(regions),
            "config": config.__dict__,
            "num_merges": len(records),
        },
    )


def choose_representative(members: set[str], space: RelationSpace) -> str:
    """Choose a stable representative favoring concise clinical labels."""
    return sorted(members, key=lambda key: (len(space.nodes.get(key, key)), space.nodes.get(key, key), key))[0]


def soft_memberships(space: RelationSpace, regions: list[QuotientRegion]) -> dict[str, dict[str, float]]:
    """Return soft node-to-region memberships from overlap/entailment relations."""
    output: dict[str, dict[str, float]] = {}
    for node in space.nodes:
        scores: dict[str, float] = {}
        for region in regions:
            if node in region.members:
                scores[region.region_id] = 1.0
                continue
            relation_score = 0.0
            for member in region.members:
                ab = space.get(node, member)
                ba = space.get(member, node)
                relation_score = max(relation_score, ab.overlap, ba.overlap, ab.entailment * 0.7, ba.entailment * 0.7)
            if relation_score >= 0.35:
                scores[region.region_id] = relation_score
        total = sum(scores.values())
        output[node] = {key: value / total for key, value in scores.items()} if total > 0 else {}
    return output


def _region_confidence(members: set[str], space: RelationSpace) -> float:
    if len(members) <= 1:
        return 1.0
    values = []
    member_list = sorted(members)
    for i, left in enumerate(member_list):
        for right in member_list[i + 1 :]:
            ab = space.get(left, right)
            ba = space.get(right, left)
            values.append(max(min(ab.entailment, ba.entailment), min(ab.overlap, ba.overlap)))
    return sum(values) / len(values) if values else 1.0

