"""Tests for Paper 2 NeurIPS export helpers."""

from __future__ import annotations

import unittest

from geom_diag_reasoning.analysis.paper2_neurips import (
    classify_disagreement_rows,
    disagreement_count_rows,
    summarize_support_rows,
)


class Paper2NeuripsTests(unittest.TestCase):
    def test_support_summary_nonempty(self) -> None:
        rows = [
            {
                "raw_candidates": "5",
                "kept_candidates": "3",
                "dropped_candidates": "2",
                "mean_quality": "0.7",
                "generic_drops": "1",
                "alias_merges": "1",
                "support_entropy": "1.2",
            },
            {
                "raw_candidates": "4",
                "kept_candidates": "2",
                "dropped_candidates": "2",
                "mean_quality": "0.4",
                "generic_drops": "0",
                "alias_merges": "0",
                "support_entropy": "1.0",
            },
        ]
        summary = summarize_support_rows(rows)
        self.assertTrue(summary)
        self.assertEqual(summary[0]["metric"], "case-model rows")

    def test_disagreement_taxonomy_splits_cases(self) -> None:
        rows = [
            {"case_id": "a", "region_instability": "0.30", "lexical_granularity_component": "0.00", "relational_incompatibility": "0.01", "num_merges": "0"},
            {"case_id": "b", "region_instability": "0.14", "lexical_granularity_component": "0.02", "relational_incompatibility": "0.01", "num_merges": "1"},
            {"case_id": "c", "region_instability": "0.09", "lexical_granularity_component": "0.00", "relational_incompatibility": "0.25", "num_merges": "0"},
        ]
        classified = classify_disagreement_rows(rows)
        buckets = {row["paper2_bucket"] for row in classified}
        self.assertGreaterEqual(len(buckets), 2)
        counts = disagreement_count_rows(classified)
        self.assertEqual(sum(int(row["count"]) for row in counts), 3)


if __name__ == "__main__":
    unittest.main()
