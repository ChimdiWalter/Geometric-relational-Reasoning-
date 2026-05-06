"""Optional expert-label hooks for relation/region construction."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import csv

from geom_diag_reasoning.core.types import RelationEdge, RelationKind, RelationSpace
from geom_diag_reasoning.core.utils import normalize_key


ALLOWED = {"equivalent", "subsumes", "subsumed_by", "conflicts", "overlaps", "independent"}


def load_expert_relations(path: str | Path | None) -> list[dict[str, str]]:
    """Load expert relation labels if available."""
    if path is None:
        return []
    source = Path(path)
    if not source.exists():
        return []
    rows: list[dict[str, str]] = []
    with source.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            label = str(row.get("gold_relation", "")).strip()
            if not label:
                continue
            if label not in ALLOWED:
                raise ValueError(f"invalid expert relation label: {label}")
            rows.append(
                {
                    "source": str(row.get("source", "")),
                    "target": str(row.get("target", "")),
                    "gold_relation": label,
                    "pair_id": str(row.get("pair_id", "")),
                    "notes": str(row.get("notes", "")),
                }
            )
    return rows


def apply_expert_relations(space: RelationSpace, rows: list[dict[str, str]]) -> RelationSpace:
    """Apply expert relation rows as overrides to a copy-like updated space."""
    updated = RelationSpace(nodes=dict(space.nodes), edges=dict(space.edges), metadata={**space.metadata, "expert_overrides": len(rows)})
    for row in rows:
        source = normalize_key(row["source"])
        target = normalize_key(row["target"])
        relation = RelationKind(row["gold_relation"])
        if relation == RelationKind.EQUIVALENT:
            edge = RelationEdge(source, target, relation, entailment=0.98, overlap=0.98, confidence=1.0, evidence="expert")
        elif relation == RelationKind.SUBSUMES:
            edge = RelationEdge(source, target, relation, entailment=0.9, overlap=0.8, confidence=1.0, evidence="expert")
        elif relation == RelationKind.SUBSUMED_BY:
            edge = RelationEdge(source, target, relation, entailment=0.4, overlap=0.8, confidence=1.0, evidence="expert")
        elif relation == RelationKind.OVERLAPS:
            edge = RelationEdge(source, target, relation, entailment=0.25, overlap=0.8, confidence=1.0, evidence="expert")
        elif relation == RelationKind.CONFLICTS:
            edge = RelationEdge(source, target, relation, contradiction=0.9, confidence=1.0, evidence="expert")
        else:
            edge = RelationEdge(source, target, relation, confidence=1.0, evidence="expert")
        updated.add(edge)
    return updated


def expert_summary(rows: list[dict[str, str]]) -> dict[str, Any]:
    """Return simple expert label counts."""
    counts = {label: 0 for label in sorted(ALLOWED)}
    for row in rows:
        counts[row["gold_relation"]] += 1
    return {"has_expert_labels": bool(rows), "num_expert_labels": len(rows), "label_counts": counts}

