"""Tests for disagreement analysis."""

from __future__ import annotations

import unittest

from geom_diag_reasoning.analysis.disagreement import case_disagreement_summary, disagreement_bucket, pairwise_divergence_matrix
from geom_diag_reasoning.core.types import SupportState
from geom_diag_reasoning.relations.fuzzy_preorder import build_heuristic_relation_space
from geom_diag_reasoning.relations.region_builder import build_regions


class DisagreementTests(unittest.TestCase):
    def test_pairwise_matrix_has_projection_drop(self) -> None:
        states = [SupportState("c", "m1", {"COVID pneumonia": 1.0}), SupportState("c", "m2", {"COVID-19 pneumonia": 1.0})]
        labels = {key: label for state in states for key, label in state.labels.items()}
        space = build_heuristic_relation_space(labels)
        regions = build_regions(space)
        rows = pairwise_divergence_matrix(states, regions)
        self.assertEqual(len(rows), 1)
        self.assertGreaterEqual(rows[0]["js_drop_after_projection"], 0.0)
        summary = case_disagreement_summary(states, space, regions)
        self.assertIn(disagreement_bucket(summary), {"lexical_or_granularity_disagreement", "low_disagreement", "partially_collapsed_disagreement"})


if __name__ == "__main__":
    unittest.main()

