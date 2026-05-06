"""Tests for enriched relation and quotient construction."""

from __future__ import annotations

import unittest

from geom_diag_reasoning.relations.fuzzy_preorder import build_heuristic_relation_space
from geom_diag_reasoning.relations.quotient import quotient_regions


class RelationTests(unittest.TestCase):
    def test_aliases_collapse_to_region(self) -> None:
        labels = {
            "covid_pneumonia": "COVID pneumonia",
            "covid_19_pneumonia": "COVID-19 pneumonia",
            "pulmonary_embolism": "pulmonary embolism",
        }
        space = build_heuristic_relation_space(labels)
        _, mapping = quotient_regions(space)
        self.assertEqual(mapping["covid_pneumonia"], mapping["covid_19_pneumonia"])
        self.assertNotEqual(mapping["covid_pneumonia"], mapping["pulmonary_embolism"])


if __name__ == "__main__":
    unittest.main()

