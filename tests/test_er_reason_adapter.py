"""Tests for the v11 ER-Reason adapter skeleton."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from geom_diag_reasoning.data.er_reason_adapter import ERReasonAdapter


class ERReasonAdapterTests(unittest.TestCase):
    def test_er_reason_jsonl_loader_uses_final_diagnosis(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "er_reason_sample.jsonl"
            path.write_text(
                json.dumps(
                    {
                        "encounterkey": "e1",
                        "primarychiefcomplaintname": "chest pain",
                        "One_Sentence_Extracted": "adult with acute chest pain",
                        "primaryeddiagnosisname": "acute coronary syndrome",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            cases = ERReasonAdapter().load(path)
            self.assertEqual(len(cases), 1)
            self.assertEqual(cases[0].gold_labels, ["acute coronary syndrome"])
            self.assertIn("Emergency-room", cases[0].prompt)


if __name__ == "__main__":
    unittest.main()
