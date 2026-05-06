"""Tests for additive v2 support construction."""

from __future__ import annotations

import unittest

from geom_diag_reasoning.core.types import CaseRecord
from geom_diag_reasoning.data.support_construction_v2 import (
    SupportBuilderV2Config,
    build_support_states_v2,
    canonicalize_label_v2,
    extract_candidates_with_quality_v2,
    model_family,
)


class SupportConstructionV2Tests(unittest.TestCase):
    def test_alias_canonicalization_v2(self) -> None:
        self.assertEqual(canonicalize_label_v2("COVID pneumonia"), "COVID-19 pneumonia")
        self.assertEqual(canonicalize_label_v2("PE"), "Pulmonary embolism")

    def test_slash_and_parenthetical_expansion(self) -> None:
        candidates = extract_candidates_with_quality_v2("1. Epiglottitis / supraglottitis (upper airway infection)")
        labels = {item.canonical_label for item in candidates}
        self.assertIn("Epiglottitis / supraglottitis (upper airway infection)", labels)
        self.assertIn("Epiglottitis", labels)
        self.assertIn("supraglottitis (upper airway infection)", labels)

    def test_model_family_detection(self) -> None:
        self.assertEqual(model_family("openai_strong"), "openai")
        self.assertEqual(model_family("anthropic_model"), "anthropic")
        self.assertEqual(model_family("unknown_backend"), "unknown")

    def test_build_support_states_v2_records_metadata(self) -> None:
        case = CaseRecord("c1", model_responses={"openai_strong": "1. COVID pneumonia\n2. Pulmonary embolism"})
        states, diagnostics = build_support_states_v2(case, config=SupportBuilderV2Config(max_hypotheses=6))
        self.assertEqual(len(states), 1)
        self.assertEqual(diagnostics[0].model_family, "openai")
        self.assertGreater(states[0].metadata["reliability_weight"], 0.9)
        self.assertAlmostEqual(sum(states[0].support.values()), 1.0)


if __name__ == "__main__":
    unittest.main()
