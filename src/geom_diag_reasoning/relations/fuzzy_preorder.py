"""Fuzzy-preorder style relation construction over diagnoses."""

from __future__ import annotations

from itertools import permutations

from geom_diag_reasoning.core.types import RelationEdge, RelationKind, RelationSpace
from geom_diag_reasoning.core.utils import normalize_key


ALIAS_GROUPS = [
    {"covid pneumonia", "covid-19 pneumonia", "pneumonia due to covid 19", "sars cov 2 pneumonia"},
    {"pulmonary embolism", "pe"},
    {"myocardial infarction", "nstemi", "stemi", "acute coronary syndrome"},
    {"urinary tract infection", "uti"},
    {"gastroesophageal reflux disease", "gerd"},
]

HIERARCHY_PAIRS = [
    ("pneumonia", "bacterial pneumonia"),
    ("pneumonia", "viral pneumonia"),
    ("pneumonia", "covid-19 pneumonia"),
    ("neuropathy", "peripheral neuropathy"),
    ("infection", "cellulitis"),
    ("infection", "lymphadenitis"),
    ("deep neck space infection", "retropharyngeal abscess"),
    ("deep neck space infection", "peritonsillar abscess"),
]

CONFLICT_PAIRS = [
    ("pulmonary embolism", "musculoskeletal chest pain"),
    ("anaphylaxis", "gastroesophageal reflux disease"),
    ("stroke", "migraine"),
]


def build_heuristic_relation_space(labels: dict[str, str]) -> RelationSpace:
    """Build a conservative enriched relation space from diagnosis labels."""
    space = RelationSpace(nodes={normalize_key(key): label for key, label in labels.items()})
    keys = sorted(space.nodes)
    for source, target in permutations(keys, 2):
        edge = score_pair(space.nodes[source], space.nodes[target], source_key=source, target_key=target)
        if edge.relation != RelationKind.INDEPENDENT:
            space.add(edge)
    return space


def score_pair(source_label: str, target_label: str, *, source_key: str | None = None, target_key: str | None = None) -> RelationEdge:
    """Score one directed relation pair using clinical lexical heuristics."""
    source = source_key or normalize_key(source_label)
    target = target_key or normalize_key(target_label)
    s_norm = _norm(source_label)
    t_norm = _norm(target_label)
    if s_norm == t_norm or _same_alias_group(s_norm, t_norm):
        return RelationEdge(source, target, RelationKind.EQUIVALENT, entailment=0.98, overlap=0.98, confidence=0.9, evidence="alias/exact")
    if _hierarchy(s_norm, t_norm):
        return RelationEdge(source, target, RelationKind.SUBSUMES, entailment=0.85, overlap=0.75, confidence=0.75, evidence="heuristic parent-child")
    if _hierarchy(t_norm, s_norm):
        return RelationEdge(source, target, RelationKind.SUBSUMED_BY, entailment=0.35, overlap=0.75, confidence=0.75, evidence="heuristic child-parent")
    if _conflict(s_norm, t_norm):
        return RelationEdge(source, target, RelationKind.CONFLICTS, contradiction=0.85, confidence=0.65, evidence="heuristic incompatibility")
    overlap = _token_jaccard(s_norm, t_norm)
    if overlap >= 0.45:
        return RelationEdge(source, target, RelationKind.OVERLAPS, entailment=0.25, overlap=min(0.8, overlap), confidence=0.55, evidence="token overlap")
    return RelationEdge(source, target)


def hom_value(edge: RelationEdge) -> float:
    """Return a fuzzy preorder hom-value for refinement/compatibility."""
    if edge.relation == RelationKind.EQUIVALENT:
        return 1.0
    if edge.relation == RelationKind.SUBSUMES:
        return edge.entailment
    if edge.relation == RelationKind.SUBSUMED_BY:
        return 0.5 * edge.overlap
    if edge.relation == RelationKind.OVERLAPS:
        return 0.5 * edge.overlap
    if edge.relation == RelationKind.CONFLICTS:
        return 0.0
    return 0.1


def _norm(text: str) -> str:
    return normalize_key(text).replace("_", " ")


def _same_alias_group(left: str, right: str) -> bool:
    for group in ALIAS_GROUPS:
        normalized = {_norm(item) for item in group}
        if left in normalized and right in normalized:
            return True
    return False


def _hierarchy(parent: str, child: str) -> bool:
    if parent == child:
        return False
    for broad, specific in HIERARCHY_PAIRS:
        if parent == _norm(broad) and child == _norm(specific):
            return True
    parent_tokens = set(parent.split())
    child_tokens = set(child.split())
    return bool(parent_tokens and parent_tokens < child_tokens)


def _conflict(left: str, right: str) -> bool:
    pairs = {(_norm(a), _norm(b)) for a, b in CONFLICT_PAIRS}
    return (left, right) in pairs or (right, left) in pairs


def _token_jaccard(left: str, right: str) -> float:
    a = set(left.split())
    b = set(right.split())
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)

