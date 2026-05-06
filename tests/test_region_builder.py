"""Tests for region builder."""

from __future__ import annotations

import unittest

from geom_diag_reasoning.relations.fuzzy_preorder import build_heuristic_relation_space
from geom_diag_reasoning.relations.region_builder import RegionBuildConfig, build_regions


class RegionBuilderTests(unittest.TestCase):
    def test_region_builder_returns_confidence(self) -> None:
        labels = {"covid_pneumonia": "COVID pneumonia", "covid_19_pneumonia": "COVID-19 pneumonia", "asthma": "asthma"}
        space = build_heuristic_relation_space(labels)
        result = build_regions(space, config=RegionBuildConfig(equivalence_threshold=0.85))
        self.assertEqual(result.node_to_region["covid_pneumonia"], result.node_to_region["covid_19_pneumonia"])
        region = result.node_to_region["covid_pneumonia"]
        self.assertGreater(result.region_confidence[region], 0.5)


if __name__ == "__main__":
    unittest.main()

