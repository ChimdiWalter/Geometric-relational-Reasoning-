"""Tests for divergence and barycenter helpers."""

from __future__ import annotations

import unittest

from geom_diag_reasoning.geometry.barycenters import arithmetic_barycenter, log_linear_barycenter
from geom_diag_reasoning.geometry.divergences import jensen_shannon


class GeometryTests(unittest.TestCase):
    def test_js_is_zero_for_identical_distribution(self) -> None:
        self.assertAlmostEqual(jensen_shannon({"a": 0.7, "b": 0.3}, {"a": 0.7, "b": 0.3}), 0.0)

    def test_arithmetic_barycenter_normalizes_union_frame(self) -> None:
        center = arithmetic_barycenter([{"a": 1.0}, {"b": 1.0}])
        self.assertAlmostEqual(sum(center.values()), 1.0)
        self.assertAlmostEqual(center["a"], 0.5)
        self.assertAlmostEqual(center["b"], 0.5)

    def test_log_linear_barycenter_rewards_shared_support(self) -> None:
        center = log_linear_barycenter([{"a": 0.8, "b": 0.2}, {"a": 0.7, "b": 0.3}])
        self.assertGreater(center["a"], center["b"])


if __name__ == "__main__":
    unittest.main()

