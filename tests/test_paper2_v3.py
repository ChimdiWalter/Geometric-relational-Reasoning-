from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from geom_diag_reasoning.analysis.paper2_v3 import export_method_diagram, load_run_defaults, scan_scale_feasibility


class Paper2V3Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.repo_root = Path(__file__).resolve().parents[1]

    def test_load_run_defaults_reads_existing_manifest(self) -> None:
        defaults = load_run_defaults(self.repo_root / "outputs" / "frozen_subset_100_v3")
        self.assertIn("ddxplus_subset_test_100_mixed_responses.jsonl", defaults.case_jsonl)
        self.assertEqual(defaults.limit, 100)

    def test_export_method_diagram_writes_expected_svg(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "method_diagram.svg"
            export_method_diagram(output_svg=path)
            text = path.read_text(encoding="utf-8")
            self.assertIn("Support-state construction", text)
            self.assertIn("Hybrid geometry + relation ranking", text)

    def test_scale_scan_finds_open_weight_confirmation(self) -> None:
        rows = scan_scale_feasibility(self.repo_root)
        by_name = {row["candidate"]: row for row in rows}
        self.assertIn("open_weight_250_cached", by_name)
        self.assertEqual(by_name["open_weight_250_cached"]["adapter_compatible"], "yes")
        self.assertEqual(by_name["open_weight_250_cached"]["proprietary_api_required"], "no")


if __name__ == "__main__":
    unittest.main()
