"""Paper-2-specific summaries for NeurIPS-strength exports.

This module is intentionally additive. It does not replace the core geometry
or relation codepaths; it packages current frozen-run artifacts into cleaner
paper-facing analyses.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from geom_diag_reasoning.core.utils import safe_float


METHOD_ORDER = [
    "current_relation_aware",
    "flat_confidence_average",
    "geometry_only",
    "quotient_region_only",
    "hybrid_geometry_relation",
    "hybrid_geometry_relation_high_region",
]

METHOD_LABELS = {
    "current_relation_aware": "Concerted baseline",
    "flat_confidence_average": "Flat confidence",
    "geometry_only": "Geometry only",
    "quotient_region_only": "Region only",
    "hybrid_geometry_relation": "Hybrid",
    "hybrid_geometry_relation_high_region": "Hybrid high-region",
}

METHOD_ROLES = {
    "current_relation_aware": "Imported external baseline",
    "flat_confidence_average": "Flat baseline",
    "geometry_only": "Geometry ablation",
    "quotient_region_only": "Region ablation",
    "hybrid_geometry_relation": "Flagship method",
    "hybrid_geometry_relation_high_region": "Sensitivity variant",
}

DISAGREEMENT_LABELS = {
    "high_geometric_diffusion_low_relational_tension": "High diffuse, low tension",
    "moderate_geometric_diffusion_low_relational_tension": "Moderate diffuse, low tension",
    "lexical_or_granularity_alignment_gain": "Lexical / granularity gain",
    "partial_projection_alignment": "Partial projection alignment",
    "true_relational_incompatibility": "Relational incompatibility",
    "structured_low_tension_disagreement": "Structured low tension",
}

DISAGREEMENT_INTERPRETATIONS = {
    "high_geometric_diffusion_low_relational_tension": "Models are geometrically dispersed, but the relation layer does not indicate strong semantic incompatibility.",
    "moderate_geometric_diffusion_low_relational_tension": "Models disagree in support allocation, yet remain mostly compatible in region space.",
    "lexical_or_granularity_alignment_gain": "A projection-aware analysis reveals lexical or granularity differences more than true clinical contradiction.",
    "partial_projection_alignment": "Region projection or weak merges partially reduce disagreement without fully collapsing the case.",
    "true_relational_incompatibility": "The relation layer indicates clinically meaningful incompatibility between supported diagnoses.",
    "structured_low_tension_disagreement": "Disagreement is present but organized and relatively low-tension.",
}


def percentile(values: list[float], q: float) -> float:
    """Return a simple deterministic percentile estimate."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = max(0.0, min(1.0, q)) * (len(ordered) - 1)
    low = int(position)
    high = min(len(ordered) - 1, low + 1)
    weight = position - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def build_main_comparison_rows(summary_rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """Create a stable main-comparison table for the manuscript."""
    by_method = {row.get("method", ""): row for row in summary_rows}
    output: list[dict[str, str]] = []
    for method in METHOD_ORDER:
        row = by_method.get(method)
        if row is None:
            continue
        output.append(
            {
                "method": method,
                "paper_role": METHOD_ROLES.get(method, method),
                "method_label": METHOD_LABELS.get(method, method),
                "exact_top_1": f"{safe_float(row.get('top_1')):.3f}",
                "exact_top_5": f"{safe_float(row.get('top_5')):.3f}",
                "mrr": f"{safe_float(row.get('mrr')):.3f}",
                "region_top_5": "n/a" if method == "current_relation_aware" else f"{safe_float(row.get('region_top_5')):.3f}",
            }
        )
    return output


def build_paired_rows(paired_rows: list[dict[str, str]], *, baseline: str = "hybrid_geometry_relation") -> list[dict[str, str]]:
    """Keep the paired statistics most relevant to the paper."""
    metrics = {"top_1", "top_5", "mrr", "region_top_5"}
    comparators = {
        "flat_confidence_average",
        "geometry_only",
        "quotient_region_only",
        "current_relation_aware",
        "hybrid_geometry_relation_high_region",
    }
    filtered = [
        row
        for row in paired_rows
        if row.get("baseline") == baseline
        and row.get("metric") in metrics
        and row.get("comparator") in comparators
    ]
    metric_order = {"top_1": 0, "top_5": 1, "mrr": 2, "region_top_5": 3}
    comparator_order = {name: idx for idx, name in enumerate(METHOD_ORDER)}
    filtered.sort(key=lambda row: (comparator_order.get(row.get("comparator", ""), 99), metric_order.get(row.get("metric", ""), 99)))
    return [
            {
                "baseline": baseline,
                "comparator": METHOD_LABELS.get(row.get("comparator", ""), row.get("comparator", "")),
                "metric": row.get("metric", ""),
                "delta": f"{safe_float(row.get('mean_delta')):+.3f}",
                "ci": f"[{safe_float(row.get('ci_low')):+.3f}, {safe_float(row.get('ci_high')):+.3f}]",
            "sign_flip_p": f"{safe_float(row.get('sign_flip_p')):.3f}",
            "mcnemar_p": "" if row.get("metric") not in {"top_1", "top_5", "region_top_5"} else f"{safe_float(row.get('mcnemar_p'), default=1.0):.3f}",
            "effect_size_dz": f"{safe_float(row.get('paired_dz')):+.3f}",
        }
        for row in filtered
    ]


def summarize_support_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """Summarize support-state diagnostics for paper-facing reporting."""
    if not rows:
        return []
    raw = [safe_float(row.get("raw_candidates")) for row in rows]
    kept = [safe_float(row.get("kept_candidates")) for row in rows]
    dropped = [safe_float(row.get("dropped_candidates")) for row in rows]
    qualities = [safe_float(row.get("mean_quality")) for row in rows]
    entropies = [safe_float(row.get("support_entropy")) for row in rows]
    return [
        {"metric": "case-model rows", "value": str(len(rows)), "interpretation": "Total model outputs processed by the support-state adapter."},
        {"metric": "mean raw candidates", "value": f"{sum(raw)/len(raw):.2f}", "interpretation": "Average diagnosis-like candidates before quality filtering."},
        {"metric": "mean kept candidates", "value": f"{sum(kept)/len(kept):.2f}", "interpretation": "Average candidates retained into the support state."},
        {"metric": "mean dropped candidates", "value": f"{sum(dropped)/len(dropped):.2f}", "interpretation": "Average candidates removed by quality filtering."},
        {"metric": "low-quality row rate", "value": f"{sum(1 for value in qualities if value < 0.55)/len(qualities):.3f}", "interpretation": "Fraction of rows whose retained candidates remain low-quality on average."},
        {"metric": "generic-drop row rate", "value": f"{sum(1 for row in rows if safe_float(row.get('generic_drops')) > 0)/len(rows):.3f}", "interpretation": "Fraction of rows where generic headings or fragments were filtered."},
        {"metric": "alias-merge row rate", "value": f"{sum(1 for row in rows if safe_float(row.get('alias_merges')) > 0)/len(rows):.3f}", "interpretation": "Fraction of rows requiring alias or lexical-variant consolidation."},
        {"metric": "mean retained quality", "value": f"{sum(qualities)/len(qualities):.3f}", "interpretation": "Average retained-candidate quality after filtering and alias handling."},
        {"metric": "mean support entropy", "value": f"{sum(entropies)/len(entropies):.3f}", "interpretation": "Average support-state diffuseness after smoothing and reliability weighting."},
    ]


def summarize_support_by_family(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """Summarize support diagnostics by model family."""
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row.get("model_family", "unknown")].append(row)
    output = []
    for family, family_rows in sorted(grouped.items()):
        qualities = [safe_float(row.get("mean_quality")) for row in family_rows]
        output.append(
            {
                "model_family": family,
                "n_rows": str(len(family_rows)),
                "mean_kept_candidates": f"{sum(safe_float(row.get('kept_candidates')) for row in family_rows) / len(family_rows):.2f}",
                "mean_quality": f"{sum(qualities) / len(qualities):.3f}",
                "generic_drop_rate": f"{sum(1 for row in family_rows if safe_float(row.get('generic_drops')) > 0) / len(family_rows):.3f}",
                "alias_merge_rate": f"{sum(1 for row in family_rows if safe_float(row.get('alias_merges')) > 0) / len(family_rows):.3f}",
                "low_quality_rate": f"{sum(1 for value in qualities if value < 0.55) / len(qualities):.3f}",
            }
        )
    return output


def classify_disagreement_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """Refine disagreement into a more informative paper-facing taxonomy."""
    if not rows:
        return []
    region_values = [safe_float(row.get("region_instability")) for row in rows]
    lexical_values = [safe_float(row.get("lexical_granularity_component")) for row in rows]
    incompat_values = [safe_float(row.get("relational_incompatibility")) for row in rows]
    q33_region = percentile(region_values, 0.33)
    q67_region = percentile(region_values, 0.67)
    q67_lexical = percentile(lexical_values, 0.67)
    q67_incompat = percentile(incompat_values, 0.67)

    output: list[dict[str, str]] = []
    for row in rows:
        region = safe_float(row.get("region_instability"))
        lexical = safe_float(row.get("lexical_granularity_component"))
        incompat = safe_float(row.get("relational_incompatibility"))
        merges = safe_float(row.get("num_merges"))
        if incompat >= max(0.08, q67_incompat) and incompat > 0.35 * max(region, 1e-6):
            bucket = "true_relational_incompatibility"
        elif lexical >= max(0.015, q67_lexical) and region <= max(q33_region, 0.12):
            bucket = "lexical_or_granularity_alignment_gain"
        elif region >= max(0.18, q67_region) and incompat < max(0.05, q67_incompat * 0.75):
            bucket = "high_geometric_diffusion_low_relational_tension"
        elif region >= max(0.10, q33_region) and incompat < max(0.06, q67_incompat * 0.85):
            bucket = "moderate_geometric_diffusion_low_relational_tension"
        elif merges > 0 or lexical > 0.0:
            bucket = "partial_projection_alignment"
        else:
            bucket = "structured_low_tension_disagreement"
        enriched = dict(row)
        enriched["paper2_bucket"] = bucket
        enriched["paper2_interpretation"] = DISAGREEMENT_INTERPRETATIONS[bucket]
        output.append(enriched)
    return output


def disagreement_count_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """Count refined disagreement buckets."""
    counts = Counter(row.get("paper2_bucket", "") for row in rows)
    total = sum(counts.values()) or 1
    output = []
    for bucket, count in counts.most_common():
        output.append(
            {
                "bucket": DISAGREEMENT_LABELS.get(bucket, bucket),
                "count": str(count),
                "rate": f"{count / total:.3f}",
                "interpretation": DISAGREEMENT_INTERPRETATIONS.get(bucket, ""),
            }
        )
    return output


def disagreement_method_rows(
    metric_rows: list[dict[str, str]],
    classified_rows: list[dict[str, str]],
    *,
    methods: list[str] | None = None,
) -> list[dict[str, str]]:
    """Compare method behavior across refined disagreement buckets."""
    methods = methods or [
        "flat_confidence_average",
        "geometry_only",
        "quotient_region_only",
        "hybrid_geometry_relation",
        "current_relation_aware",
    ]
    bucket_for_case = {row.get("case_id", ""): row.get("paper2_bucket", "") for row in classified_rows}
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in metric_rows:
        method = row.get("method", "")
        if method in methods:
            grouped[(bucket_for_case.get(row.get("case_id", ""), "unclassified"), method)].append(row)
    output = []
    for bucket in sorted({key[0] for key in grouped}):
        for method in methods:
            rows = grouped.get((bucket, method), [])
            if not rows:
                continue
            output.append(
                {
                    "bucket": DISAGREEMENT_LABELS.get(bucket, bucket),
                    "method": METHOD_LABELS.get(method, method),
                    "n_cases": str(len(rows)),
                    "mean_exact_top_5": f"{sum(safe_float(row.get('top_5')) for row in rows) / len(rows):.3f}",
                    "mean_mrr": f"{sum(safe_float(row.get('mrr')) for row in rows) / len(rows):.3f}",
                    "mean_region_top_5": f"{sum(safe_float(row.get('region_top_5')) for row in rows) / len(rows):.3f}",
                }
            )
    return output


def region_sensitivity_rows(rows: list[dict[str, str]], *, method: str = "hybrid_geometry_relation", limit: int = 9) -> list[dict[str, str]]:
    """Select the most informative hybrid threshold-sweep rows."""
    filtered = [row for row in rows if row.get("method") == method]
    filtered.sort(
        key=lambda row: (
            safe_float(row.get("region_top_5")),
            safe_float(row.get("region_mrr")),
            -(safe_float(row.get("top_5"))),
        ),
        reverse=True,
    )
    output = []
    for row in filtered[:limit]:
        region = safe_float(row.get("region_top_5"))
        exact = safe_float(row.get("top_5"))
        output.append(
            {
                "equivalence_threshold": f"{safe_float(row.get('equivalence_threshold')):.2f}",
                "overlap_threshold": f"{safe_float(row.get('overlap_threshold')):.2f}",
                "exact_top_5": f"{exact:.3f}",
                "region_top_5": f"{region:.3f}",
                "region_gain": f"{(region - exact):+.3f}",
                "region_mrr": f"{safe_float(row.get('region_mrr')):.3f}",
            }
        )
    return output


def best_region_case_rows(rows: list[dict[str, str]], *, method: str = "hybrid_geometry_relation", limit: int = 8) -> list[dict[str, str]]:
    """Find exact-miss / region-hit cases for the hybrid method."""
    filtered = [row for row in rows if row.get("method") == method and safe_float(row.get("region_top_5")) > safe_float(row.get("top_5"))]
    filtered.sort(key=lambda row: (safe_float(row.get("region_mrr")) - safe_float(row.get("mrr")), safe_float(row.get("region_top_5"))), reverse=True)
    output = []
    for row in filtered[:limit]:
        output.append(
            {
                "case_id": row.get("case_id", ""),
                "exact_top_5": f"{safe_float(row.get('top_5')):.3f}",
                "region_top_5": f"{safe_float(row.get('region_top_5')):.3f}",
                "exact_mrr": f"{safe_float(row.get('mrr')):.3f}",
                "region_mrr": f"{safe_float(row.get('region_mrr')):.3f}",
                "region_gain": f"{(safe_float(row.get('region_mrr')) - safe_float(row.get('mrr'))):+.3f}",
            }
        )
    return output


def limitation_future_rows() -> list[dict[str, str]]:
    """Current limitations and future strengthening path."""
    return [
        {"topic": "Sample size", "current_status": "Frozen mixed-model subset currently has 100 cases.", "future_strengthening": "Run larger frozen subsets or full held-out corpora when artifacts become available."},
        {"topic": "Top-1 strength", "current_status": "The strongest current signal is exact top-5, not exact top-1.", "future_strengthening": "Confirm top-1 behavior under larger reruns and stronger support-state construction."},
        {"topic": "Region structure", "current_status": "Quotient-region construction remains heuristic and threshold-sensitive.", "future_strengthening": "Use doctor-labeled relations to validate or refine equivalence, overlap, and subsumption thresholds."},
        {"topic": "Disagreement semantics", "current_status": "Current disagreement decomposition is informative but still driven by heuristic relation edges.", "future_strengthening": "Plug in expert-labeled relation graphs and compare taxonomy stability."},
        {"topic": "Standalone identity", "current_status": "Paper 2 is geometry-first and distinct from evidential-fusion work.", "future_strengthening": "Keep imported relation-aware outputs only as external baselines, not architectural dependencies."},
    ]


def write_case_panel_svg(path: str | Path, rows: list[dict[str, str]], *, title: str = "Representative Region-Hit Cases") -> None:
    """Write a lightweight SVG panel for representative cases."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    width = 1180
    height = 110 + max(1, len(rows)) * 84
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="#fbfaf6"/>',
        f'<text x="20" y="32" font-family="serif" font-size="22" fill="#1f1f1f">{_escape(title)}</text>',
    ]
    for index, row in enumerate(rows):
        y = 58 + index * 84
        lines.append(f'<rect x="18" y="{y}" width="1140" height="68" rx="10" fill="#f0ece1" stroke="#c9bea6"/>')
        lines.append(f'<text x="32" y="{y + 22}" font-family="monospace" font-size="14" fill="#202020">{_escape(row.get("case_id", ""))}</text>')
        detail = (
            f"exact top-5 {row.get('exact_top_5', '')} | region top-5 {row.get('region_top_5', '')} | "
            f"exact MRR {row.get('exact_mrr', '')} | region MRR {row.get('region_mrr', '')} | "
            f"region gain {row.get('region_gain', '')}"
        )
        lines.append(f'<text x="32" y="{y + 46}" font-family="sans-serif" font-size="13" fill="#2f2f2f">{_escape(detail)}</text>')
    lines.append("</svg>")
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
