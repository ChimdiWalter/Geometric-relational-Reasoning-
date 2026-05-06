"""Tests for paired statistical inference."""

from __future__ import annotations

import unittest

from geom_diag_reasoning.analysis.paired_stats import paired_comparison


class PairedStatsTests(unittest.TestCase):
    def test_paired_comparison_runs(self) -> None:
        rows = [
            {"case_id": "a", "method": "hybrid", "top_1": 1, "mrr": 1, "region_top_5": 1},
            {"case_id": "a", "method": "flat", "top_1": 0, "mrr": 0, "region_top_5": 1},
            {"case_id": "b", "method": "hybrid", "top_1": 0, "mrr": 0.5, "region_top_5": 1},
            {"case_id": "b", "method": "flat", "top_1": 0, "mrr": 0, "region_top_5": 0},
        ]
        stats = paired_comparison(rows, baseline="hybrid", comparator="flat", n_bootstrap=100)
        self.assertTrue(stats)
        self.assertGreaterEqual(stats[0]["mean_delta"], 0.0)


if __name__ == "__main__":
    unittest.main()

