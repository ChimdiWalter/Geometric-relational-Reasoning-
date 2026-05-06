"""Fisher information geometry on diagnosis simplexes.

The Fisher-Rao metric equips the probability simplex with a Riemannian
structure.  This module provides:

- Fisher information matrix for categorical distributions
- Fisher-Rao geodesic distance (= 2 * Hellinger angle)
- Cramér-Rao lower bound for support estimation
- Information decomposition under quotient maps
- Effective dimension reduction from quotient aggregation

These computations support Propositions 4-6 in the paper: quotient
aggregation provably reduces estimation variance when true support
concentrates within regions, and the disagreement decomposition
corresponds to vertical/horizontal splitting on the statistical manifold.
"""

from __future__ import annotations

from math import acos, log, sqrt
from typing import Mapping

from geom_diag_reasoning.geometry.divergences import Distribution, normalize, union_frame


def fisher_information_matrix(
    p: Distribution,
    *,
    frame: list[str] | None = None,
    smoothing: float = 1e-12,
) -> dict[tuple[str, str], float]:
    """Compute the Fisher information matrix g_{ij} = delta_{ij} / p_i.

    For a categorical distribution on a finite frame, the Fisher-Rao metric
    tensor at point p is diagonal with entries 1/p_i.  This is the unique
    (up to scale) Riemannian metric invariant under sufficient statistics.
    """
    frame = frame or sorted(p)
    pp = normalize(p, frame=frame, smoothing=smoothing)
    return {(i, j): (1.0 / pp[i] if i == j else 0.0) for i in frame for j in frame}


def fisher_rao_distance(
    p: Distribution,
    q: Distribution,
    *,
    smoothing: float = 1e-12,
) -> float:
    """Geodesic distance on the simplex under the Fisher-Rao metric.

    For categorical distributions, this equals 2 * arccos(sum_i sqrt(p_i * q_i)),
    which is 2 * the Hellinger angle (Bhattacharyya angle).
    """
    frame = union_frame(p, q)
    pp = normalize(p, frame=frame, smoothing=smoothing)
    qq = normalize(q, frame=frame, smoothing=smoothing)
    bhattacharyya = sum(sqrt(pp[k] * qq[k]) for k in frame)
    bhattacharyya = max(-1.0, min(1.0, bhattacharyya))
    return 2.0 * acos(bhattacharyya)


def hellinger_distance(
    p: Distribution,
    q: Distribution,
    *,
    smoothing: float = 1e-12,
) -> float:
    """Hellinger distance: H(p,q) = sqrt(1 - BC(p,q))."""
    frame = union_frame(p, q)
    pp = normalize(p, frame=frame, smoothing=smoothing)
    qq = normalize(q, frame=frame, smoothing=smoothing)
    bc = sum(sqrt(pp[k] * qq[k]) for k in frame)
    return sqrt(max(0.0, 1.0 - bc))


def cramer_rao_bound(
    p: Distribution,
    *,
    n_samples: int = 1,
    frame: list[str] | None = None,
    smoothing: float = 1e-12,
) -> dict[str, float]:
    """Cramér-Rao lower bound on variance for estimating each p_i.

    For a categorical with n_samples observations, the CRLB for
    estimating p_i is p_i(1-p_i)/n.  This is the diagonal of the
    inverse Fisher information matrix restricted to the simplex.
    """
    frame = frame or sorted(p)
    pp = normalize(p, frame=frame, smoothing=smoothing)
    return {k: pp[k] * (1.0 - pp[k]) / n_samples for k in frame}


def quotient_cramer_rao_bound(
    p: Distribution,
    quotient_map: dict[str, str],
    *,
    n_samples: int = 1,
    smoothing: float = 1e-12,
) -> dict[str, float]:
    """Cramér-Rao bound after pushforward to quotient regions.

    Aggregating labels into regions reduces the frame dimension.
    The CRLB for estimating region-level support p_q = sum_{h in q} p_h
    is p_q(1-p_q)/n, which is <= sum_{h in q} p_h(1-p_h)/n when
    the region contains multiple labels with positive mass.
    """
    frame = sorted(p)
    pp = normalize(p, frame=frame, smoothing=smoothing)
    region_mass: dict[str, float] = {}
    for k in frame:
        region = quotient_map.get(k, f"region_{k}")
        region_mass[region] = region_mass.get(region, 0.0) + pp[k]
    return {q: pq * (1.0 - pq) / n_samples for q, pq in region_mass.items()}


def information_gain_from_quotient(
    p: Distribution,
    quotient_map: dict[str, str],
    *,
    smoothing: float = 1e-12,
) -> dict[str, float]:
    """Ratio of singleton CRLB sum to quotient CRLB for each region.

    A ratio > 1 means quotient estimation is more efficient.
    This is guaranteed when the region contains multiple labels
    with positive mass, because Var(sum) < sum(Var) for positively
    correlated multinomial components.
    """
    frame = sorted(p)
    pp = normalize(p, frame=frame, smoothing=smoothing)
    regions: dict[str, list[str]] = {}
    for k in frame:
        region = quotient_map.get(k, f"region_{k}")
        regions.setdefault(region, []).append(k)

    gains: dict[str, float] = {}
    for region, members in regions.items():
        singleton_crlb_sum = sum(pp[k] * (1.0 - pp[k]) for k in members)
        region_mass = sum(pp[k] for k in members)
        region_crlb = region_mass * (1.0 - region_mass)
        gains[region] = singleton_crlb_sum / region_crlb if region_crlb > 0 else 1.0
    return gains


def effective_dimension(
    p: Distribution,
    *,
    threshold: float = 1e-6,
    smoothing: float = 1e-12,
) -> int:
    """Number of labels with mass above threshold (effective support size)."""
    pp = normalize(p, smoothing=smoothing)
    return sum(1 for v in pp.values() if v > threshold)


def disagreement_decomposition_fisher(
    distributions: list[Distribution],
    quotient_map: dict[str, str],
    *,
    smoothing: float = 1e-12,
) -> dict[str, float]:
    """Decompose model disagreement into vertical and horizontal components.

    Under the Fisher-Rao metric on the simplex, the quotient map
    π: Δ(Θ) → Δ(Q) defines a Riemannian submersion.  Total disagreement
    (mean pairwise Fisher-Rao distance) decomposes into:

    - horizontal: between-region disagreement (pushforward distances)
    - vertical: within-region disagreement (fiber distances)

    The vertical component measures disagreement about label granularity
    within agreed-upon regions.  The horizontal component measures
    genuine diagnostic disagreement.
    """
    if len(distributions) < 2:
        return {"total": 0.0, "horizontal": 0.0, "vertical": 0.0, "vertical_fraction": 0.0}

    frame = union_frame(*distributions)
    norms = [normalize(d, frame=frame, smoothing=smoothing) for d in distributions]

    pushed = []
    for d in norms:
        region_mass: dict[str, float] = {}
        for k in frame:
            region = quotient_map.get(k, f"region_{k}")
            region_mass[region] = region_mass.get(region, 0.0) + d[k]
        pushed.append(region_mass)

    total_pairs = []
    horizontal_pairs = []
    for i in range(len(norms)):
        for j in range(i + 1, len(norms)):
            total_pairs.append(fisher_rao_distance(norms[i], norms[j]))
            horizontal_pairs.append(fisher_rao_distance(pushed[i], pushed[j]))

    total = sum(total_pairs) / len(total_pairs)
    horizontal = sum(horizontal_pairs) / len(horizontal_pairs)
    vertical = max(0.0, total - horizontal)
    return {
        "total": total,
        "horizontal": horizontal,
        "vertical": vertical,
        "vertical_fraction": vertical / total if total > 0 else 0.0,
    }


def dual_barycenter_gap(
    distributions: list[Distribution],
    *,
    smoothing: float = 1e-8,
) -> float:
    """Fisher-Rao distance between the arithmetic and log-linear barycenters.

    The arithmetic barycenter is the m-projection (mixture geodesic center).
    The log-linear barycenter is the e-projection (exponential geodesic center).
    Their gap measures how much the consensus depends on the choice of
    connection on the statistical manifold.  A small gap means models
    roughly agree; a large gap means the geometric mean strongly differs
    from the arithmetic mean, indicating disagreement about which labels
    to suppress.
    """
    from geom_diag_reasoning.geometry.barycenters import arithmetic_barycenter, log_linear_barycenter

    if not distributions:
        return 0.0
    arith = arithmetic_barycenter(distributions)
    loglin = log_linear_barycenter(distributions, smoothing=smoothing)
    return fisher_rao_distance(arith, loglin)
