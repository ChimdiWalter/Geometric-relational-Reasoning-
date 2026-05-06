"""Tests for hybrid ranking ablation."""

from __future__ import annotations

import unittest

from geom_diag_reasoning.analysis.hybrid_ablation import evaluate_hybrid_weights
from geom_diag_reasoning.core.types import CaseRecord, SupportState
from geom_diag_reasoning.decision.hybrid_ranking import HybridWeights
from geom_diag_reasoning.relations.fuzzy_preorder import build_heuristic_relation_space
from geom_diag_reasoning.relations.region_builder import build_regions


class HybridAblationTests(unittest.TestCase):
    def test_evaluate_hybrid_weights_returns_metrics(self) -> None:
        case = CaseRecord("c", gold_diagnoses=["COVID-19 pneumonia"])
        states = [SupportState("c", "m1", {"COVID pneumonia": 0.8}), SupportState("c", "m2", {"COVID-19 pneumonia": 0.7})]
        labels = {key: label for state in states for key, label in state.labels.items()}
        space = build_heuristic_relation_space(labels)
        regions = build_regions(space)
        row = evaluate_hybrid_weights(case, states, space, regions, labels, weights=HybridWeights())
        self.assertIn("region_top_1", row)
        self.assertGreaterEqual(row["region_top_1"], 0.0)


if __name__ == "__main__":
    unittest.main()

