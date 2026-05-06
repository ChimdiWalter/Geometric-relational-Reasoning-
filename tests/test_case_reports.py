"""Tests for clinical case report generation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from geom_diag_reasoning.clinical.case_reports import write_region_case_report


class CaseReportTests(unittest.TestCase):
    def test_write_region_case_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "report.md"
            write_region_case_report(
                path=path,
                metric_rows=[{"case_id": "c", "method": "hybrid", "top_5": 0, "region_top_5": 1, "mrr": 0, "region_mrr": 1}],
                ranking_rows=[{"case_id": "c", "method": "hybrid", "rank": 1, "label": "COVID pneumonia", "score": 0.9}],
                disagreement_rows=[{"case_id": "c", "escalation": "stable_region_but_unstable_singleton", "escalation_reason": "region"}],
                method="hybrid",
            )
            self.assertIn("stable_region", path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()

