"""Tests for v9 cross-dataset adapters."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from geom_diag_reasoning.data.cross_dataset_adapters import CrossDatasetCase
from geom_diag_reasoning.data.dataset_registry import available_adapters, dataset_classification
from geom_diag_reasoning.data.ddxplus_adapter import DDXPlusAdapter
from geom_diag_reasoning.data.medqa_adapter import MedQAAdapter


class CrossDatasetAdapterTests(unittest.TestCase):
    def test_common_schema_round_trip(self) -> None:
        case = CrossDatasetCase(
            case_id="c1",
            dataset="toy",
            task_type="multiple_choice_medical_qa",
            prompt="Question?",
            gold_labels=["A"],
            candidate_options=["A", "B"],
            metadata={"x": 1},
        )
        self.assertEqual(case.to_dict()["case_id"], "c1")
        self.assertEqual(case.to_dict()["gold_labels"], ["A"])

    def test_registry_contains_expected_adapters(self) -> None:
        registry = available_adapters()
        self.assertIn("ddxplus", registry)
        self.assertIn("medqa", registry)
        self.assertTrue(dataset_classification("ddxplus").startswith("A."))

    def test_ddxplus_jsonl_loader(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ddxplus_subset.jsonl"
            path.write_text(json.dumps({"case_id": "x", "vignette": "fever", "gold_diagnoses": ["flu"], "model_responses": {"m": "flu"}}) + "\n")
            cases = DDXPlusAdapter().load(path)
            self.assertEqual(len(cases), 1)
            self.assertEqual(cases[0].task_type, "differential_diagnosis")
            self.assertEqual(cases[0].gold_labels, ["flu"])

    def test_medqa_loader_converts_options(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "medqa.jsonl"
            path.write_text(json.dumps({"id": "q1", "question": "Dx?", "options": {"A": "flu", "B": "asthma"}, "answer": "A"}) + "\n")
            cases = MedQAAdapter().load(path)
            self.assertEqual(cases[0].candidate_options, ["flu", "asthma"])
            self.assertEqual(cases[0].gold_labels, ["flu"])


if __name__ == "__main__":
    unittest.main()
