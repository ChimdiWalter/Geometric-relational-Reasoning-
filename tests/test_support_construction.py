"""Tests for improved support construction."""

from __future__ import annotations

import unittest

from geom_diag_reasoning.core.types import CaseRecord
from geom_diag_reasoning.data.support_construction import build_support_states, canonicalize_label, extract_candidates_with_quality


class SupportConstructionTests(unittest.TestCase):
    def test_alias_canonicalization(self) -> None:
        self.assertEqual(canonicalize_label("COVID pneumonia"), "COVID-19 pneumonia")
        self.assertEqual(canonicalize_label("PE"), "Pulmonary embolism")
        self.assertEqual(canonicalize_label("1. **Peritonsillar Abscess**"), "Peritonsillar Abscess")

    def test_quality_filters_reasoning_fragment(self) -> None:
        candidates = extract_candidates_with_quality(
            """
            1. **Epiglottitis / supraglottitis**
            - Reasoning: severe sore throat and drooling
            2. Peritonsillar abscess
            """
        )
        labels = [item.canonical_label for item in candidates if item.quality >= 0.22]
        self.assertIn("Epiglottitis", labels)
        self.assertIn("supraglottitis", labels)
        self.assertIn("Peritonsillar abscess", labels)
        self.assertNotIn("Reasoning", labels)

    def test_quality_penalizes_advisory_fragment(self) -> None:
        candidates = extract_candidates_with_quality(
            """
            **Pulmonary embolism**
            **This is a medical emergency requiring urgent evaluation**
            """
        )
        kept = [item.canonical_label for item in candidates if item.quality >= 0.22]
        self.assertIn("Pulmonary embolism", kept)
        self.assertNotIn("This is a medical emergency requiring urgent evaluation", kept)

    def test_build_support_states_records_diagnostics(self) -> None:
        case = CaseRecord("c", model_responses={"m": "1. COVID pneumonia\n2. Pulmonary embolism"})
        states, diagnostics = build_support_states(case)
        self.assertEqual(len(states), 1)
        self.assertEqual(diagnostics[0].kept_candidates, 2)
        self.assertAlmostEqual(sum(states[0].support.values()), 1.0)


if __name__ == "__main__":
    unittest.main()
