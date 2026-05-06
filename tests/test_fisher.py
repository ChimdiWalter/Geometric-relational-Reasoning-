"""Tests for Fisher information geometry module."""

from __future__ import annotations

import math
import unittest

from geom_diag_reasoning.geometry.fisher import (
    cramer_rao_bound,
    disagreement_decomposition_fisher,
    dual_barycenter_gap,
    effective_dimension,
    fisher_information_matrix,
    fisher_rao_distance,
    hellinger_distance,
    information_gain_from_quotient,
    quotient_cramer_rao_bound,
)


class TestFisherRaoDistance(unittest.TestCase):
    def test_identity(self):
        p = {"a": 0.5, "b": 0.5}
        self.assertAlmostEqual(fisher_rao_distance(p, p), 0.0, places=6)

    def test_symmetry(self):
        p = {"a": 0.7, "b": 0.3}
        q = {"a": 0.4, "b": 0.6}
        self.assertAlmostEqual(fisher_rao_distance(p, q), fisher_rao_distance(q, p), places=10)

    def test_positive(self):
        p = {"a": 0.6, "b": 0.4}
        q = {"a": 0.3, "b": 0.7}
        self.assertGreater(fisher_rao_distance(p, q), 0.0)

    def test_triangle_inequality(self):
        p = {"a": 0.6, "b": 0.3, "c": 0.1}
        q = {"a": 0.2, "b": 0.5, "c": 0.3}
        r = {"a": 0.3, "b": 0.3, "c": 0.4}
        d_pq = fisher_rao_distance(p, q)
        d_qr = fisher_rao_distance(q, r)
        d_pr = fisher_rao_distance(p, r)
        self.assertLessEqual(d_pr, d_pq + d_qr + 1e-10)


class TestHellingerDistance(unittest.TestCase):
    def test_identity(self):
        p = {"a": 0.5, "b": 0.5}
        self.assertAlmostEqual(hellinger_distance(p, p), 0.0, places=6)

    def test_bounded(self):
        p = {"a": 1.0}
        q = {"b": 1.0}
        h = hellinger_distance(p, q)
        self.assertLessEqual(h, 1.0 + 1e-6)


class TestFisherInformationMatrix(unittest.TestCase):
    def test_diagonal(self):
        p = {"a": 0.5, "b": 0.5}
        fim = fisher_information_matrix(p)
        self.assertAlmostEqual(fim[("a", "a")], 2.0, places=4)
        self.assertAlmostEqual(fim[("a", "b")], 0.0, places=10)

    def test_inverse_proportional(self):
        p = {"a": 0.25, "b": 0.75}
        fim = fisher_information_matrix(p)
        self.assertAlmostEqual(fim[("a", "a")], 4.0, places=4)
        self.assertAlmostEqual(fim[("b", "b")], 4.0 / 3.0, places=4)


class TestCramerRaoBound(unittest.TestCase):
    def test_uniform(self):
        p = {"a": 0.5, "b": 0.5}
        crlb = cramer_rao_bound(p, n_samples=10)
        self.assertAlmostEqual(crlb["a"], 0.025, places=6)

    def test_scales_with_n(self):
        p = {"a": 0.3, "b": 0.7}
        c1 = cramer_rao_bound(p, n_samples=1)
        c10 = cramer_rao_bound(p, n_samples=10)
        self.assertAlmostEqual(c1["a"], 10 * c10["a"], places=6)


class TestQuotientCRLB(unittest.TestCase):
    def test_reduction(self):
        p = {"a": 0.4, "b": 0.3, "c": 0.3}
        qmap = {"a": "R1", "b": "R1", "c": "R2"}
        singleton = cramer_rao_bound(p, n_samples=5)
        quotient = quotient_cramer_rao_bound(p, qmap, n_samples=5)
        singleton_sum_r1 = singleton["a"] + singleton["b"]
        self.assertLess(quotient["R1"], singleton_sum_r1)


class TestInformationGain(unittest.TestCase):
    def test_gain_greater_one(self):
        p = {"a": 0.4, "b": 0.3, "c": 0.3}
        qmap = {"a": "R1", "b": "R1", "c": "R2"}
        gains = information_gain_from_quotient(p, qmap)
        self.assertGreater(gains["R1"], 1.0)

    def test_singleton_gain_one(self):
        p = {"a": 0.4, "b": 0.3, "c": 0.3}
        qmap = {"a": "R1", "b": "R1", "c": "R2"}
        gains = information_gain_from_quotient(p, qmap)
        self.assertAlmostEqual(gains["R2"], 1.0, places=4)


class TestDisagreementDecomposition(unittest.TestCase):
    def test_components_sum(self):
        d1 = {"a": 0.6, "b": 0.3, "c": 0.1}
        d2 = {"a": 0.2, "b": 0.5, "c": 0.3}
        qmap = {"a": "R1", "b": "R1", "c": "R2"}
        decomp = disagreement_decomposition_fisher([d1, d2], qmap)
        self.assertAlmostEqual(
            decomp["horizontal"] + decomp["vertical"], decomp["total"], places=6
        )

    def test_identical_zero(self):
        d = {"a": 0.5, "b": 0.3, "c": 0.2}
        qmap = {"a": "R1", "b": "R2", "c": "R3"}
        decomp = disagreement_decomposition_fisher([d, d], qmap)
        self.assertAlmostEqual(decomp["total"], 0.0, places=6)


class TestDualBarycenterGap(unittest.TestCase):
    def test_zero_for_identical(self):
        d = {"a": 0.5, "b": 0.5}
        gap = dual_barycenter_gap([d, d, d])
        self.assertAlmostEqual(gap, 0.0, places=6)

    def test_positive_for_different(self):
        d1 = {"a": 0.7, "b": 0.2, "c": 0.1}
        d2 = {"a": 0.1, "b": 0.6, "c": 0.3}
        gap = dual_barycenter_gap([d1, d2])
        self.assertGreater(gap, 0.0)


class TestEffectiveDimension(unittest.TestCase):
    def test_concentrated(self):
        p = {"a": 0.99, "b": 0.01}
        self.assertEqual(effective_dimension(p, threshold=0.05), 1)

    def test_uniform(self):
        p = {"a": 0.25, "b": 0.25, "c": 0.25, "d": 0.25}
        self.assertEqual(effective_dimension(p, threshold=0.05), 4)


if __name__ == "__main__":
    unittest.main()
