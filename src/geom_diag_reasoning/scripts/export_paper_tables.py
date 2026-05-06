"""Export Paper 2 manuscript tables from frozen-run artifacts."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

from geom_diag_reasoning.core.utils import ensure_dir, read_csv, safe_float, write_json


METHOD_ROLES = {
    "flat_confidence_average": "Flat baseline",
    "geometry_only": "Geometry-only ablation",
    "quotient_region_only": "Region-only ablation",
    "hybrid_geometry_relation": "Flagship method",
    "hybrid_geometry_relation_high_region": "Hybrid sensitivity variant",
    "current_relation_aware": "Imported Concerted Abduction baseline",
}

METHOD_ORDER = [
    "current_relation_aware",
    "flat_confidence_average",
    "geometry_only",
    "quotient_region_only",
    "hybrid_geometry_relation",
    "hybrid_geometry_relation_high_region",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default="outputs/frozen_subset_100_v3")
    parser.add_argument("--paired-stats", default="")
    parser.add_argument("--threshold-sweep", default="outputs/threshold_sweep_v3/threshold_sweep_summary.csv")
    parser.add_argument("--hybrid-grid", default="outputs/hybrid_grid_v3/hybrid_grid_summary.csv")
    parser.add_argument("--disagreement-buckets", default="outputs/disagreement_suite_v3/disagreement_buckets.csv")
    parser.add_argument("--output-dir", default="")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    output_dir = ensure_dir(args.output_dir or run_dir / "paper2_assets" / "tables")
    paired_path = Path(args.paired_stats or run_dir / "paired_stats" / "paired_stats.csv")

    outputs: dict[str, str] = {}
    summary_rows = read_csv(run_dir / "frozen_summary.csv")
    main_table = build_main_comparison_table(summary_rows)
    outputs["main_comparison_csv"] = str(output_dir / "main_comparison_table.csv")
    outputs["main_comparison_md"] = str(output_dir / "main_comparison_table.md")
    write_ordered_csv(output_dir / "main_comparison_table.csv", main_table)
    write_markdown_table(output_dir / "main_comparison_table.md", main_table, title="Table 1. Main Method Comparison")

    if paired_path.exists():
        paired_table = build_paired_delta_table(read_csv(paired_path))
        outputs["paired_delta_csv"] = str(output_dir / "paired_delta_table.csv")
        outputs["paired_delta_md"] = str(output_dir / "paired_delta_table.md")
        write_ordered_csv(output_dir / "paired_delta_table.csv", paired_table)
        write_markdown_table(output_dir / "paired_delta_table.md", paired_table, title="Table 2. Paired Deltas")

    threshold_path = Path(args.threshold_sweep)
    if threshold_path.exists():
        threshold_table = build_threshold_table(read_csv(threshold_path))
        outputs["threshold_sensitivity_csv"] = str(output_dir / "threshold_sensitivity_table.csv")
        outputs["threshold_sensitivity_md"] = str(output_dir / "threshold_sensitivity_table.md")
        write_ordered_csv(output_dir / "threshold_sensitivity_table.csv", threshold_table)
        write_markdown_table(
            output_dir / "threshold_sensitivity_table.md",
            threshold_table,
            title="Table 3. Quotient Threshold Sensitivity",
        )

    grid_path = Path(args.hybrid_grid)
    if grid_path.exists():
        grid_table = build_hybrid_grid_table(read_csv(grid_path))
        outputs["hybrid_grid_csv"] = str(output_dir / "hybrid_grid_table.csv")
        outputs["hybrid_grid_md"] = str(output_dir / "hybrid_grid_table.md")
        write_ordered_csv(output_dir / "hybrid_grid_table.csv", grid_table)
        write_markdown_table(output_dir / "hybrid_grid_table.md", grid_table, title="Table 4. Hybrid Weight Sensitivity")

    bucket_path = Path(args.disagreement_buckets)
    if bucket_path.exists():
        bucket_table = build_disagreement_bucket_table(read_csv(bucket_path))
        outputs["disagreement_buckets_csv"] = str(output_dir / "disagreement_buckets_table.csv")
        outputs["disagreement_buckets_md"] = str(output_dir / "disagreement_buckets_table.md")
        write_ordered_csv(output_dir / "disagreement_buckets_table.csv", bucket_table)
        write_markdown_table(
            output_dir / "disagreement_buckets_table.md",
            bucket_table,
            title="Table 5. Disagreement Buckets",
        )

    manifest = {"run_dir": str(run_dir), "output_dir": str(output_dir), "outputs": outputs}
    write_json(output_dir / "paper_tables_manifest.json", manifest)
    print_jsonish(manifest)


def build_main_comparison_table(summary_rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Build the main paper comparison table in a stable method order."""
    by_method = {row["method"]: row for row in summary_rows if row.get("method")}
    rows: list[dict[str, Any]] = []
    for method in METHOD_ORDER:
        if method not in by_method:
            continue
        row = by_method[method]
        has_region_outputs = method != "current_relation_aware"
        rows.append(
            {
                "method": method,
                "paper_role": METHOD_ROLES.get(method, ""),
                "n": int(safe_float(row.get("n"))),
                "exact_top_1": fmt(row.get("top_1")),
                "exact_top_3": fmt(row.get("top_3")),
                "exact_top_5": fmt(row.get("top_5")),
                "mrr": fmt(row.get("mrr")),
                "region_top_5": fmt(row.get("region_top_5")) if has_region_outputs else "n/a",
                "region_mrr": fmt(row.get("region_mrr")) if has_region_outputs else "n/a",
                "mean_js_singleton": fmt(row.get("mean_js_singleton")) if has_region_outputs else "n/a",
                "mean_js_region": fmt(row.get("mean_js_region")) if has_region_outputs else "n/a",
            }
        )
    return rows


def build_paired_delta_table(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Build paired-delta table centered on the flagship method."""
    wanted_metrics = {"top_1", "top_5", "mrr", "region_top_5", "region_mrr"}
    wanted_comparators = [
        "flat_confidence_average",
        "geometry_only",
        "quotient_region_only",
        "current_relation_aware",
        "hybrid_geometry_relation_high_region",
    ]
    output: list[dict[str, Any]] = []
    for row in rows:
        metric = row.get("metric", "")
        comparator = row.get("comparator", "")
        if metric not in wanted_metrics or comparator not in set(wanted_comparators):
            continue
        output.append(
            {
                "baseline": row.get("baseline", "hybrid_geometry_relation"),
                "comparator": comparator,
                "metric": metric,
                "mean_delta": fmt(row.get("mean_delta")),
                "ci_low": fmt(row.get("ci_low")),
                "ci_high": fmt(row.get("ci_high")),
                "sign_flip_p": fmt(row.get("sign_flip_p")),
                "mcnemar_p": fmt(row.get("mcnemar_p")),
                "paired_dz": fmt(row.get("paired_dz")),
            }
        )
    metric_order = {"top_1": 0, "top_5": 1, "mrr": 2, "region_top_5": 3, "region_mrr": 4}
    method_order = {method: index for index, method in enumerate(wanted_comparators)}
    return sorted(output, key=lambda row: (method_order.get(str(row["comparator"]), 99), metric_order.get(str(row["metric"]), 99)))


def build_threshold_table(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Keep the threshold-sweep rows most relevant to Paper 2."""
    wanted = {"hybrid_geometry_relation", "geometry_only", "quotient_region_only", "flat_confidence_average"}
    output = []
    for row in rows:
        if row.get("method") not in wanted:
            continue
        output.append(
            {
                "equivalence_threshold": fmt(row.get("equivalence_threshold")),
                "overlap_threshold": fmt(row.get("overlap_threshold")),
                "method": row.get("method", ""),
                "exact_top_5": fmt(row.get("top_5")),
                "region_top_5": fmt(row.get("region_top_5")),
                "region_mrr": fmt(row.get("region_mrr")),
                "region_disagreement_drop": fmt(row.get("region_disagreement_drop")),
            }
        )
    return output


def build_hybrid_grid_table(rows: list[dict[str, str]], *, limit: int = 12) -> list[dict[str, Any]]:
    """Return top hybrid grid settings by exact top-5 then MRR."""
    sorted_rows = sorted(rows, key=lambda row: (safe_float(row.get("top_5")), safe_float(row.get("mrr"))), reverse=True)
    output = []
    for row in sorted_rows[:limit]:
        output.append(
            {
                "method": row.get("method", ""),
                "exact_top_1": fmt(row.get("top_1")),
                "exact_top_3": fmt(row.get("top_3")),
                "exact_top_5": fmt(row.get("top_5")),
                "mrr": fmt(row.get("mrr")),
                "region_top_5": fmt(row.get("region_top_5")),
            }
        )
    return output


def build_disagreement_bucket_table(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Attach paper-facing interpretations to disagreement buckets."""
    interpretations = {
        "diffuse_region_disagreement": "Model support states remain dispersed after region projection.",
        "lexical_or_granularity_disagreement": "Singleton divergence drops after relational projection.",
        "true_relational_incompatibility": "Supported diagnoses are semantically incompatible.",
        "partially_collapsed_disagreement": "Projection removes part of the disagreement.",
        "low_disagreement": "Models occupy nearby support states.",
    }
    return [
        {
            "bucket": row.get("bucket", ""),
            "count": int(safe_float(row.get("count"))),
            "paper_interpretation": interpretations.get(row.get("bucket", ""), "Unclassified disagreement pattern."),
        }
        for row in rows
    ]


def write_ordered_csv(path: str | Path, rows: list[dict[str, Any]]) -> None:
    """Write CSV preserving field order from the first row."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        target.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown_table(path: str | Path, rows: list[dict[str, Any]], *, title: str) -> None:
    """Write a markdown table."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"# {title}", ""]
    if not rows:
        lines.append("No rows available.")
        target.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return
    fields = list(rows[0].keys())
    lines.append("| " + " | ".join(fields) + " |")
    lines.append("| " + " | ".join("---" for _ in fields) + " |")
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(field, "")) for field in fields) + " |")
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")


def fmt(value: Any) -> str:
    """Format floats compactly for paper tables."""
    parsed = safe_float(value)
    return f"{parsed:.3f}"


def print_jsonish(payload: dict[str, Any]) -> None:
    """Print a compact manifest without importing json at module top for one line."""
    import json

    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
