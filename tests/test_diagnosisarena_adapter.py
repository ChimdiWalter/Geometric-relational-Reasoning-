"""Focused tests for the v12 DiagnosisArena pilot adapter."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from geom_diag_reasoning.data.diagnosisarena_adapter import DiagnosisArenaAdapter


class DiagnosisArenaPilotAdapterTests(unittest.TestCase):
    def test_open_diagnostic_schema_hides_options(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "diagnosisarena.parquet"
            pd.DataFrame(
                [
                    {
                        "id": "dx_1",
                        "Case Information": "adult with fever and cough",
                        "Physical Examination": "crackles",
                        "Diagnostic Tests": "chest radiograph opacity",
                        "Final Diagnosis": "bacterial pneumonia",
                        "Options": {"A": "asthma", "B": "bacterial pneumonia", "C": "heart failure"},
                        "Right Option": "B",
                    }
                ]
            ).to_parquet(path)
            case = DiagnosisArenaAdapter().load(path)[0]
            self.assertEqual(case.case_id, "dx_1")
            self.assertEqual(case.dataset, "diagnosisarena")
            self.assertEqual(case.task_type, "native_open_diagnostic_case")
            self.assertEqual(case.gold_labels, ["bacterial pneumonia"])
            self.assertIsNone(case.candidate_options)
            self.assertIn("ranked differential diagnosis", case.prompt)
            self.assertNotIn("A. asthma", case.prompt)
            self.assertEqual(case.metadata["license"], "mit")


if __name__ == "__main__":
    unittest.main()
