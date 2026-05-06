"""Tests for the v11 MIMIC-CDM adapter skeleton."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from geom_diag_reasoning.data.mimic_cdm_adapter import MIMICCDMAdapter


class MIMICCDMAdapterTests(unittest.TestCase):
    def test_mimic_cdm_csv_loader_maps_four_way_task(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mimic_cdm_sample.csv"
            with path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["hadm_id", "hpi", "pe", "discharge_diagnosis"])
                writer.writeheader()
                writer.writerow(
                    {
                        "hadm_id": "h1",
                        "hpi": "abdominal pain with fever",
                        "pe": "right upper quadrant tenderness",
                        "discharge_diagnosis": "cholecystitis",
                    }
                )
            cases = MIMICCDMAdapter().load(path)
            self.assertEqual(len(cases), 1)
            self.assertEqual(cases[0].task_type, "clinical_decision_diagnosis")
            self.assertIn("pancreatitis", cases[0].candidate_options or [])
            self.assertTrue(cases[0].metadata["restricted_data"])


if __name__ == "__main__":
    unittest.main()
