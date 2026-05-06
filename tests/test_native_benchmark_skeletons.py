"""Tests for Paper 2 v11 public native-benchmark adapters."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from geom_diag_reasoning.data.diagnosisarena_adapter import DiagnosisArenaAdapter
from geom_diag_reasoning.data.medcase_reasoning_adapter import MedCaseReasoningAdapter
from geom_diag_reasoning.data.preceptron_adapter import PrecepTronAdapter


class NativeBenchmarkSkeletonTests(unittest.TestCase):
    def test_diagnosisarena_parquet_loader(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "diagnosisarena_sample.parquet"
            pd.DataFrame(
                [
                    {
                        "id": 1,
                        "Case Information": "case",
                        "Physical Examination": "exam",
                        "Diagnostic Tests": "tests",
                        "Final Diagnosis": "condition b",
                        "Options": {"A": "condition a", "B": "condition b"},
                        "Right Option": "B",
                    }
                ]
            ).to_parquet(path)
            cases = DiagnosisArenaAdapter().load(path)
            self.assertEqual(cases[0].gold_labels, ["condition b"])
            self.assertIsNone(cases[0].candidate_options)
            self.assertEqual(cases[0].task_type, "native_open_diagnostic_case")
            self.assertEqual(cases[0].metadata["candidate_options_hidden_for_open_pilot"], ["condition a", "condition b"])

    def test_medcase_reasoning_parquet_loader(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "medcasereasoning_sample.parquet"
            pd.DataFrame(
                [{"pmcid": "PMC1", "case_prompt": "case prompt", "final_diagnosis": "traumatic neuroma"}]
            ).to_parquet(path)
            cases = MedCaseReasoningAdapter().load(path)
            self.assertEqual(cases[0].dataset, "medcase_reasoning")
            self.assertEqual(cases[0].gold_labels, ["traumatic neuroma"])

    def test_preceptron_empty_when_no_final_diagnosis(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "preceptron_sample.parquet"
            pd.DataFrame([{"case_id": "p1", "prompt": "case without final diagnosis"}]).to_parquet(path)
            self.assertEqual(PrecepTronAdapter().load(path), [])


if __name__ == "__main__":
    unittest.main()
