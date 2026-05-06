"""Typed objects for geometric-relational diagnosis reasoning."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from geom_diag_reasoning.core.utils import normalize_key


class RelationKind(str, Enum):
    """Directed diagnosis relation labels."""

    EQUIVALENT = "equivalent"
    SUBSUMES = "subsumes"
    SUBSUMED_BY = "subsumed_by"
    OVERLAPS = "overlaps"
    CONFLICTS = "conflicts"
    INDEPENDENT = "independent"


@dataclass(slots=True)
class CaseRecord:
    """A case with optional model responses and gold diagnoses."""

    case_id: str
    vignette: str = ""
    gold_diagnoses: list[str] = field(default_factory=list)
    model_responses: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class SupportState:
    """A model-induced point on a diagnosis support simplex."""

    case_id: str
    model_id: str
    support: dict[str, float]
    labels: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        clean: dict[str, float] = {}
        labels = dict(self.labels)
        for label_or_key, value in self.support.items():
            key = normalize_key(label_or_key)
            clean[key] = clean.get(key, 0.0) + max(0.0, float(value))
            labels.setdefault(key, str(label_or_key).strip() or key.replace("_", " "))
        total = sum(clean.values())
        if total > 0:
            clean = {key: value / total for key, value in clean.items()}
        self.support = clean
        self.labels = labels

    @property
    def frame(self) -> tuple[str, ...]:
        """Return support keys."""
        return tuple(sorted(self.support))


@dataclass(frozen=True, slots=True)
class RelationEdge:
    """A directed enriched relation between diagnoses."""

    source: str
    target: str
    relation: RelationKind = RelationKind.INDEPENDENT
    entailment: float = 0.0
    overlap: float = 0.0
    contradiction: float = 0.0
    confidence: float = 1.0
    evidence: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "source", normalize_key(self.source))
        object.__setattr__(self, "target", normalize_key(self.target))
        if not isinstance(self.relation, RelationKind):
            object.__setattr__(self, "relation", RelationKind(str(self.relation)))
        for name in ("entailment", "overlap", "contradiction", "confidence"):
            value = max(0.0, min(1.0, float(getattr(self, name))))
            object.__setattr__(self, name, value)


@dataclass(slots=True)
class RelationSpace:
    """An enriched diagnosis space with graded hom-values."""

    nodes: dict[str, str]
    edges: dict[tuple[str, str], RelationEdge] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.nodes = {normalize_key(key): label for key, label in self.nodes.items()}
        self.edges = {(normalize_key(a), normalize_key(b)): edge for (a, b), edge in self.edges.items()}

    def get(self, source: str, target: str) -> RelationEdge:
        """Return an edge, with identity as equivalence."""
        source_key = normalize_key(source)
        target_key = normalize_key(target)
        if source_key == target_key:
            return RelationEdge(
                source_key,
                target_key,
                RelationKind.EQUIVALENT,
                entailment=1.0,
                overlap=1.0,
                confidence=1.0,
                evidence="identity",
            )
        return self.edges.get((source_key, target_key), RelationEdge(source_key, target_key))

    def add(self, edge: RelationEdge) -> None:
        """Add or replace an edge."""
        self.edges[(edge.source, edge.target)] = edge
        self.nodes.setdefault(edge.source, edge.source.replace("_", " "))
        self.nodes.setdefault(edge.target, edge.target.replace("_", " "))


@dataclass(slots=True)
class QuotientRegion:
    """A quotient diagnosis region induced by enriched relations."""

    region_id: str
    members: set[str]
    representative: str
    label: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class GeometricRelationalResult:
    """Per-case geometric-relational analysis output."""

    case_id: str
    rankings: dict[str, list[dict[str, Any]]]
    disagreement: dict[str, float]
    regions: list[QuotientRegion]
    metrics: list[dict[str, Any]]
    metadata: dict[str, Any] = field(default_factory=dict)

