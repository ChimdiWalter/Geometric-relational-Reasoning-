"""Tests for geometric-relational bridge and decision rules."""

from __future__ import annotations

import unittest

from geom_diag_reasoning.core.types import SupportState
from geom_diag_reasoning.decision.ranking import all_rankings
from geom_diag_reasoning.relations.fuzzy_preorder import build_heuristic_relation_space
from geom_diag_reasoning.relations.quotient import quotient_regions


class BridgeDecisionTests(unittest.TestCase):
    def test_hybrid_ranking_runs(self) -> None:
        states = [
            SupportState("c", "m1", {"COVID pneumonia": 0.8, "asthma": 0.2}),
            SupportState("c", "m2", {"COVID-19 pneumonia": 0.7, "bronchitis": 0.3}),
        ]
        labels = {key: label for state in states for key, label in state.labels.items()}
        space = build_heuristic_relation_space(labels)
        _, mapping = quotient_regions(space)
        rankings = all_rankings(states, space, mapping, labels)
        self.assertIn("hybrid_geometry_relation", rankings)
        self.assertGreaterEqual(len(rankings["hybrid_geometry_relation"]), 1)


if __name__ == "__main__":
    unittest.main()

