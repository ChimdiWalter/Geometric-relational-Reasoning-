#!/usr/bin/env python
"""Export Paper 2 v4 manuscript tables.

The v4 layer is deliberately additive: it repackages frozen v3 and cached
confirmation artifacts into a cleaner main-text / appendix split without
changing any metrics.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Iterable

from geom_diag_reasoning.analysis.paper2_assets import latex_escape


METHOD_LABELS = {
    "current_relation_aware": "Concerted baseline",
    "flat_confidence_average": "Flat confidence",
    "geometry_only": "Geometry only",
    "quotient_region_only": "Region only",
    "hybrid_geometry_relation": r"\texttt{hybrid\_geometry\_relation}",
    "hybrid_geometry_relation_high_region": "Hybrid high-region",
    "geometry_region_only": "Geometry + region",
    "geometry_compatibility_only": "Geometry + compatibility",
    "geometry_neighborhood_only": "Geometry + neighborhood",
    "region_compatibility_only": "Region + compatibility",
    "hybrid_no_contradiction_penalty": "Hybrid, no contradiction penalty",
    "hybrid_no_neighborhood": "Hybrid, no neighborhood",
    "hybrid_no_region_support": "Hybrid, no region support",
    "hybrid_randomized_relation_graph": "Hybrid, randomized graph topology",
    "hybrid_shuffled_relation_labels": "Hybrid, shuffled relation labels",
    "hybrid_random_support_perturbation": "Hybrid, perturbed support",
}

ROLE_LABELS = {
    "current_relation_aware": "External baseline",
    "flat_confidence_average": "Flat baseline",
    "geometry_only": "Geometry ablation",
    "quotient_region_only": "Region ablation",
    "hybrid_geometry_relation": "Flagship",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary-csv", default="outputs/frozen_subset_100_v3/frozen_summary.csv")
    parser.add_argument("--paired-csv", default="outputs/paper2_full_stats_v3/full_stats_key_rows.csv")
    parser.add_argument("--ablation-csv", default="outputs/paper2_ablation_v3/ablation_summary.csv")
    parser.add_argument("--threshold-csv", default="outputs/paper2_threshold_sweep_v3/threshold_sweep_summary.csv")
    parser.add_argument("--case-study-csv", default="outputs/paper2_case_studies_v3/case_study_table.csv")
    parser.add_argument("--disagreement-csv", default="outputs/paper2_disagreement_v3/disagreement_summary.csv")
    parser.add_argument("--disagreement-performance-csv", default="outputs/paper2_disagreement_v3/disagreement_bucket_performance.csv")
    parser.add_argument("--confirmation-csv", default="outputs/paper2_confirmation_250/frozen_summary.csv")
    parser.add_argument("--confirmation-500-csv", default="outputs/paper2_confirmation_500/frozen_summary.csv")
    parser.add_argument("--support-summary-csv", default="outputs/paper2_support_diagnostics/support_summary.csv")
    parser.add_argument("--asset-dir", default="manuscripts/assets/paper2_v4")
    parser.add_argument("--output-dir", default="outputs/paper2_v4_assets")
    args = parser.parse_args()

    repo = Path(__file__).resolve().parents[1]
    asset_dir = repo / args.asset_dir
    output_dir = repo / args.output_dir
    asset_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = read_csv(repo / args.summary_csv)
    paired_rows = read_csv(repo / args.paired_csv)
    ablation_rows = read_csv(repo / args.ablation_csv)
    threshold_rows = read_csv(repo / args.threshold_csv)
    case_rows = read_csv(repo / args.case_study_csv)
    disagreement_rows = read_csv(repo / args.disagreement_csv)
    disagreement_performance_rows = read_csv(repo / args.disagreement_performance_csv)
    confirmation_rows = read_csv(repo / args.confirmation_csv)
    confirmation_500_rows = read_csv(repo / args.confirmation_500_csv)
    support_rows = read_csv(repo / args.support_summary_csv)

    exports = {
        "main_comparison_table": write_main_comparison(asset_dir / "main_comparison_table.tex", summary_rows),
        "compact_ablation_table": write_compact_ablation(asset_dir / "compact_ablation_table.tex", ablation_rows),
        "threshold_tradeoff_table": write_threshold_tradeoff(asset_dir / "threshold_tradeoff_table.tex", threshold_rows),
        "case_study_table": write_case_study_table(asset_dir / "case_study_table.tex", case_rows),
        "disagreement_table": write_disagreement_table(asset_dir / "disagreement_table.tex", disagreement_rows),
        "appendix_full_disagreement_table": write_appendix_full_disagreement(asset_dir / "appendix_full_disagreement_table.tex", disagreement_performance_rows),
        "appendix_full_stats_table": write_appendix_full_stats(asset_dir / "appendix_full_stats_table.tex", paired_rows),
        "appendix_full_ablation_table": write_appendix_full_ablation(asset_dir / "appendix_full_ablation_table.tex", ablation_rows),
        "appendix_threshold_sweep_table": write_appendix_threshold_sweep(asset_dir / "appendix_threshold_sweep_table.tex", threshold_rows),
        "appendix_support_diagnostics_table": write_appendix_support_diagnostics(asset_dir / "appendix_support_diagnostics_table.tex", support_rows),
        "appendix_250case_table": write_appendix_250case(asset_dir / "appendix_250case_table.tex", confirmation_rows),
        "appendix_500case_table": write_appendix_500case(asset_dir / "appendix_500case_table.tex", confirmation_500_rows),
    }

    manifest = {
        "note": "Paper 2 v4 table exports. Metrics are repackaged from existing frozen artifacts; no new metrics are introduced.",
        "exports": exports,
    }
    (output_dir / "table_exports_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, sort_keys=True))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def f(value: Any, default: float = 0.0) -> float:
    try:
        if value in ("", None):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def rate(value: Any) -> str:
    return f"{f(value):.3f}"


def delta(value: Any) -> str:
    return f"{f(value):+.3f}"


def method_label(method: str) -> str:
    return METHOD_LABELS.get(method, method.replace("_", " "))


def write_table(
    path: Path,
    *,
    columns: list[str],
    rows: Iterable[dict[str, Any]],
    caption: str,
    label: str,
    align: str | None = None,
    size: str = r"\small",
) -> str:
    table_rows = list(rows)
    alignment = align or ("Y" + "r" * (len(columns) - 1))
    environment = "tabularx" if "Y" in alignment else "tabular"
    width_arg = r"{\linewidth}" if environment == "tabularx" else ""
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        size,
        r"\setlength{\tabcolsep}{4pt}",
        r"\renewcommand{\arraystretch}{1.08}",
        rf"\begin{{{environment}}}{width_arg}{{{alignment}}}",
        r"\toprule",
        " & ".join(latex_escape(column) for column in columns) + r" \\",
        r"\midrule",
    ]
    for row in table_rows:
        lines.append(" & ".join(str(row.get(column, "")) for column in columns) + r" \\")
    lines.extend(
        [
            r"\bottomrule",
            rf"\end{{{environment}}}",
            rf"\caption{{{latex_escape(caption)}}}",
            rf"\label{{{label}}}",
            r"\end{table}",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(path)


def write_main_comparison(path: Path, rows: list[dict[str, str]]) -> str:
    wanted = [
        "flat_confidence_average",
        "geometry_only",
        "quotient_region_only",
        "hybrid_geometry_relation",
        "current_relation_aware",
    ]
    by_method = {row["method"]: row for row in rows}
    table_rows = []
    for method in wanted:
        row = by_method[method]
        table_rows.append(
            {
                "Method": method_label(method),
                "Role": ROLE_LABELS.get(method, ""),
                "Top-1": rate(row.get("top_1")),
                "Top-5": rate(row.get("top_5")),
                "MRR": rate(row.get("mrr")),
                "Region top-5": "n/a" if method == "current_relation_aware" else rate(row.get("region_top_5")),
            }
        )
    return write_table(
        path,
        columns=["Method", "Role", "Top-1", "Top-5", "MRR", "Region top-5"],
        rows=table_rows,
        caption="Controlled 100-case mixed-model benchmark. Exact top-5 is the primary differential-diagnosis recovery target; top-1 and MRR are reported for completeness.",
        label="tab:v4_main_comparison",
        align="YYrrrr",
    )


def write_compact_ablation(path: Path, rows: list[dict[str, str]]) -> str:
    wanted = [
        "flat_confidence_average",
        "geometry_only",
        "geometry_compatibility_only",
        "geometry_neighborhood_only",
        "hybrid_geometry_relation",
        "hybrid_no_region_support",
        "hybrid_randomized_relation_graph",
        "hybrid_shuffled_relation_labels",
    ]
    by_method = {row["method"]: row for row in rows}
    table_rows = []
    for method in wanted:
        row = by_method[method]
        table_rows.append(
            {
                "Variant": method_label(method),
                "Top-1": rate(row.get("top_1")),
                "Top-5": rate(row.get("top_5")),
                "MRR": rate(row.get("mrr")),
                "Reading": ablation_reading(method),
            }
        )
    return write_table(
        path,
        columns=["Variant", "Top-1", "Top-5", "MRR", "Reading"],
        rows=table_rows,
        caption="Compact ablation view. The quotient layer is most useful as an interpretability and region-recovery object; exact ranking gains also arise from geometry plus local semantic compatibility.",
        label="tab:v4_compact_ablation",
        align="YrrrY",
    )


def ablation_reading(method: str) -> str:
    readings = {
        "flat_confidence_average": "Flat baseline.",
        "geometry_only": "Geometry carries much of the signal.",
        "geometry_compatibility_only": "Local relation semantics recover the flagship top-5.",
        "geometry_neighborhood_only": "Neighborhood borrowing also recovers the flagship top-5.",
        "hybrid_geometry_relation": "Flagship method.",
        "hybrid_no_region_support": "Exact top-5 is not driven solely by quotient support.",
        "hybrid_randomized_relation_graph": "Current topology is not the main exact-ranking driver.",
        "hybrid_shuffled_relation_labels": "Label semantics matter.",
    }
    return readings.get(method, "")


def write_threshold_tradeoff(path: Path, rows: list[dict[str, str]]) -> str:
    selected = [
        row
        for row in rows
        if (row.get("equivalence_threshold"), row.get("overlap_threshold"))
        in {("0.86", "0.72"), ("0.86", "0.78"), ("0.86", "0.84")}
    ]
    selected.sort(key=lambda row: f(row.get("overlap_threshold")))
    table_rows = [
        {
            "Eq.": row.get("equivalence_threshold"),
            "Ov.": row.get("overlap_threshold"),
            "Exact top-5": rate(row.get("exact_top_5")),
            "Region top-5": rate(row.get("region_top_5")),
            "Region gain": delta(row.get("region_gain")),
            "Over-collapse": rate(row.get("over_collapse_risk")),
        }
        for row in selected
    ]
    return write_table(
        path,
        columns=["Eq.", "Ov.", "Exact top-5", "Region top-5", "Region gain", "Over-collapse"],
        rows=table_rows,
        caption="Threshold tradeoff at the default equivalence threshold. Looser overlap projection exposes region recovery but also increases over-collapse risk.",
        label="tab:v4_threshold_tradeoff",
        align="rrrrrr",
    )


def write_case_study_table(path: Path, rows: list[dict[str, str]]) -> str:
    wanted = ["exact_miss_region_hit", "hybrid_beats_flat", "hybrid_beats_geometry"]
    filtered = [row for row in rows if row.get("category") in wanted]
    order = {name: index for index, name in enumerate(wanted)}
    filtered.sort(key=lambda row: order[row.get("category", "")])
    table_rows = []
    for row in filtered:
        table_rows.append(
            {
                "Case": mono(row.get("case_id")),
                "Panel": category_label(row.get("category", "")),
                "Gold": latex_escape(shorten(row.get("gold_label", ""), 80)),
                "Exact": rate(row.get("hybrid_exact_top_5")),
                "Region": rate(row.get("hybrid_region_top_5")),
                "Bucket": latex_escape(row.get("bucket", "")),
            }
        )
    return write_table(
        path,
        columns=["Case", "Panel", "Gold", "Exact", "Region", "Bucket"],
        rows=table_rows,
        caption="Representative case panels. The full panel files list method-specific top predictions and short interpretations without patient vignettes.",
        label="tab:v4_case_studies",
        align="YYYrrY",
        size=r"\scriptsize",
    )


def write_disagreement_table(path: Path, rows: list[dict[str, str]]) -> str:
    table_rows = [
        {
            "Bucket": latex_escape(row.get("bucket", "")),
            "Count": row.get("count", ""),
            "Rate": rate(row.get("rate")),
            "Interpretation": latex_escape(row.get("interpretation", "")),
        }
        for row in rows
    ]
    return write_table(
        path,
        columns=["Bucket", "Count", "Rate", "Interpretation"],
        rows=table_rows,
        caption="Disagreement taxonomy. The decomposition separates geometric diffusion from relation-level tension.",
        label="tab:v4_disagreement",
        align="YrrY",
    )


def write_appendix_full_stats(path: Path, rows: list[dict[str, str]]) -> str:
    table_rows = [
        {
            "Comparator": latex_escape(method_label(row.get("comparator", ""))),
            "Metric": latex_escape(row.get("metric", "")),
            "Delta": delta(row.get("mean_delta")),
            "CI low": delta(row.get("ci_low")),
            "CI high": delta(row.get("ci_high")),
            "Sign-flip p": rate(row.get("sign_flip_p")),
            "Paired dz": delta(row.get("paired_dz")),
        }
        for row in rows
    ]
    return write_table(
        path,
        columns=["Comparator", "Metric", "Delta", "CI low", "CI high", "Sign-flip p", "Paired dz"],
        rows=table_rows,
        caption="Full paired statistics for the controlled 100-case mixed-model benchmark and selected ablations.",
        label="tab:v4_appendix_full_stats",
        align="YYrrrrr",
        size=r"\scriptsize",
    )


def write_appendix_full_ablation(path: Path, rows: list[dict[str, str]]) -> str:
    table_rows = [
        {
            "Variant": method_label(row.get("method", "")),
            "Top-1": rate(row.get("top_1")),
            "Top-3": rate(row.get("top_3")),
            "Top-5": rate(row.get("top_5")),
            "MRR": rate(row.get("mrr")),
            "Region top-5": rate(row.get("region_top_5")),
        }
        for row in rows
    ]
    return write_table(
        path,
        columns=["Variant", "Top-1", "Top-3", "Top-5", "MRR", "Region top-5"],
        rows=table_rows,
        caption="Full reviewer-facing ablation table.",
        label="tab:v4_appendix_full_ablation",
        align="Yrrrrr",
        size=r"\scriptsize",
    )


def write_appendix_full_disagreement(path: Path, rows: list[dict[str, str]]) -> str:
    table_rows = [
        {
            "Bucket": latex_escape(row.get("bucket", "")),
            "Method": latex_escape(row.get("method", "")),
            "Cases": row.get("n_cases", ""),
            "Exact top-5": rate(row.get("mean_exact_top_5")),
            "MRR": rate(row.get("mean_mrr")),
            "Region top-5": rate(row.get("mean_region_top_5")),
        }
        for row in rows
    ]
    return write_table(
        path,
        columns=["Bucket", "Method", "Cases", "Exact top-5", "MRR", "Region top-5"],
        rows=table_rows,
        caption="Full bucket-wise disagreement performance table.",
        label="tab:v4_appendix_full_disagreement",
        align="YYrrrr",
        size=r"\scriptsize",
    )


def write_appendix_threshold_sweep(path: Path, rows: list[dict[str, str]]) -> str:
    table_rows = [
        {
            "Eq.": row.get("equivalence_threshold", ""),
            "Ov.": row.get("overlap_threshold", ""),
            "Exact top-5": rate(row.get("exact_top_5")),
            "Region top-5": rate(row.get("region_top_5")),
            "Region MRR": rate(row.get("region_mrr")),
            "Mean regions": rate(row.get("mean_num_regions")),
            "Mean size": rate(row.get("mean_region_size")),
            "Over-collapse": rate(row.get("over_collapse_risk")),
        }
        for row in rows
    ]
    return write_table(
        path,
        columns=["Eq.", "Ov.", "Exact top-5", "Region top-5", "Region MRR", "Mean regions", "Mean size", "Over-collapse"],
        rows=table_rows,
        caption="Full threshold sweep for quotient-region sensitivity.",
        label="tab:v4_appendix_threshold_sweep",
        align="rrrrrrrr",
        size=r"\scriptsize",
    )


def write_appendix_support_diagnostics(path: Path, rows: list[dict[str, str]]) -> str:
    table_rows = [
        {
            "Metric": latex_escape(row.get("metric", "")),
            "Value": latex_escape(row.get("value", "")),
            "Interpretation": latex_escape(row.get("interpretation", "")),
        }
        for row in rows
    ]
    return write_table(
        path,
        columns=["Metric", "Value", "Interpretation"],
        rows=table_rows,
        caption="Support-state adapter diagnostics for the frozen mixed-model benchmark.",
        label="tab:v4_appendix_support_diagnostics",
        align="YrY",
        size=r"\small",
    )


def write_appendix_250case(path: Path, rows: list[dict[str, str]]) -> str:
    wanted = [
        "flat_confidence_average",
        "geometry_only",
        "quotient_region_only",
        "hybrid_geometry_relation",
        "current_relation_aware",
    ]
    by_method = {row["method"]: row for row in rows}
    table_rows = []
    for method in wanted:
        row = by_method[method]
        table_rows.append(
            {
                "Method": method_label(method),
                "Top-1": rate(row.get("top_1")),
                "Top-3": rate(row.get("top_3")),
                "Top-5": rate(row.get("top_5")),
                "MRR": rate(row.get("mrr")),
                "Region top-5": "n/a" if method == "current_relation_aware" else rate(row.get("region_top_5")),
            }
        )
    return write_table(
        path,
        columns=["Method", "Top-1", "Top-3", "Top-5", "MRR", "Region top-5"],
        rows=table_rows,
        caption="Cached 250-case open-weight confirmation. This is a scale and model-family robustness check, not a direct replication of the controlled mixed-model benchmark.",
        label="tab:v4_appendix_250case",
        align="Yrrrrr",
    )


def write_appendix_500case(path: Path, rows: list[dict[str, str]]) -> str:
    wanted = [
        "flat_confidence_average",
        "geometry_only",
        "quotient_region_only",
        "hybrid_geometry_relation",
    ]
    by_method = {row["method"]: row for row in rows}
    table_rows = []
    for method in wanted:
        row = by_method[method]
        table_rows.append(
            {
                "Method": method_label(method),
                "Top-1": rate(row.get("top_1")),
                "Top-3": rate(row.get("top_3")),
                "Top-5": rate(row.get("top_5")),
                "MRR": rate(row.get("mrr")),
                "Region top-5": rate(row.get("region_top_5")),
            }
        )
    return write_table(
        path,
        columns=["Method", "Top-1", "Top-3", "Top-5", "MRR", "Region top-5"],
        rows=table_rows,
        caption="Cached 500-case open-weight scale check. This run has no imported Concerted baseline and is not directly comparable to the controlled mixed-model benchmark.",
        label="tab:v4_appendix_500case",
        align="Yrrrrr",
    )


def category_label(category: str) -> str:
    labels = {
        "exact_miss_region_hit": "Exact miss / region hit",
        "hybrid_beats_flat": "Hybrid beats flat",
        "hybrid_beats_geometry": "Hybrid beats geometry",
        "high_geometric_diffuse_low_tension": "Diffuse, low tension",
    }
    return latex_escape(labels.get(category, category.replace("_", " ")))


def shorten(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 3)].rstrip() + "..."


def mono(text: str | None) -> str:
    return r"\texttt{" + latex_escape(text or "") + "}"


if __name__ == "__main__":
    main()
