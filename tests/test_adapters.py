"""Tests for frozen-output adapters."""

from __future__ import annotations

import unittest

from geom_diag_reasoning.data.adapters import extract_diagnosis_candidates


class AdapterTests(unittest.TestCase):
    def test_extracts_markdown_numbered_diagnoses(self) -> None:
        text = """
        # Differential Diagnosis
        1. **Peritonsillar Abscess** - severe throat pain
        - Reasoning: dangerous airway infection
        2. Epiglottitis / supraglottitis
        """
        labels = extract_diagnosis_candidates(text)
        self.assertIn("Peritonsillar Abscess", labels)
        self.assertIn("Epiglottitis / supraglottitis", labels)
        self.assertNotIn("Reasoning", labels)


if __name__ == "__main__":
    unittest.main()

