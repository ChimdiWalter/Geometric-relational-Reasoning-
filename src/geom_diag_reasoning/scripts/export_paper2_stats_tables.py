"""Export Paper 2 tables for a NeurIPS-style manuscript bundle."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from geom_diag_reasoning.analysis.paper2_assets import read_csv_rows, write_latex_table, write_manifest, write_markdown_table
from geom_diag_reasoning.analysis.paper2_neurips import (
    best_region_case_rows,
    build_main_comparison_rows,
    build_paired_rows,
    classify_disagreement_rows,
    disagreement_count_rows,
    disagreement_method_rows,
    limitation_future_rows,
    region_sensitivity_rows,
    summarize_support_by_family,
    summarize_support_rows,
)
from geom_diag_reasoning.core.utils import ensure_dir


def write_csv_rows(path: str | Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in columns})


def export_table_bundle(
    output_dir: Path,
    stem: str,
    rows: list[dict[str, Any]],
    columns: list[str],
    *,
    headers: dict[str, str],
    caption: str,
    label: str,
) -> dict[str, str]:
    csv_path = output_dir / f"{stem}.csv"
    md_path = output_dir / f"{stem}.md"
    tex_path = output_dir / f"{stem}.tex"
    write_csv_rows(csv_path, rows, columns)
    write_markdown_table(md_path, rows, columns, headers=headers)
    write_latex_table(tex_path, rows, columns, headers=headers, caption=caption, label=label)
    return {"csv": str(csv_path), "md": str(md_path), "tex": str(tex_path)}


def run(
    *,
    run_dir: str | Path = "outputs/frozen_subset_100_v3",
    paired_stats: str | Path | None = None,
    support_run_dir: str | Path = "outputs/paper2_support_diagnostics/frozen_subset_100_support_v2",
    threshold_sweep: str | Path = "outputs/threshold_sweep_v3/threshold_sweep_summary.csv",
    disagreement_case_csv: str | Path = "outputs/disagreement_suite_v3/case_disagreement.csv",
    output_dir: str | Path = "outputs/paper2_camera_ready_assets/tables",
) -> dict[str, Any]:
    run_path = Path(run_dir)
    output_path = ensure_dir(output_dir)
    paired_path = Path(paired_stats) if paired_stats else run_path / "paired_stats" / "paired_stats.csv"
    support_path = Path(support_run_dir) / "support_diagnostics.csv"
    threshold_path = Path(threshold_sweep)
    disagreement_path = Path(disagreement_case_csv)

    outputs: dict[str, Any] = {}

    main_rows = build_main_comparison_rows(read_csv_rows(run_path / "frozen_summary.csv"))
    outputs["main_comparison"] = export_table_bundle(
        output_path,
        "main_comparison_table",
        main_rows,
        ["method_label", "paper_role", "exact_top_1", "exact_top_5", "mrr", "region_top_5"],
        headers={
            "method_label": "Method",
            "paper_role": "Role",
            "exact_top_1": "Exact top-1",
            "exact_top_5": "Exact top-5",
            "mrr": "MRR",
            "region_top_5": "Region top-5",
        },
        caption="Main method comparison for Paper 2.",
        label="tab:paper2_main_comparison",
    )

    paired_rows = build_paired_rows(read_csv_rows(paired_path))
    outputs["paired_delta"] = export_table_bundle(
        output_path,
        "paired_delta_table",
        paired_rows,
        ["comparator", "metric", "delta", "ci", "sign_flip_p", "mcnemar_p", "effect_size_dz"],
        headers={
            "comparator": "Comparator",
            "metric": "Metric",
            "delta": "Delta",
            "ci": "95% bootstrap CI",
            "sign_flip_p": "Sign-flip p",
            "mcnemar_p": "McNemar p",
            "effect_size_dz": "Paired d_z",
        },
        caption="Paired comparisons against the flagship hybrid method.",
        label="tab:paper2_paired_deltas",
    )

    if support_path.exists():
        support_rows = read_csv_rows(support_path)
        outputs["support_summary"] = export_table_bundle(
            output_path,
            "support_diagnostics_table",
            summarize_support_rows(support_rows),
            ["metric", "value", "interpretation"],
            headers={"metric": "Metric", "value": "Value", "interpretation": "Interpretation"},
            caption="Support-state adapter diagnostics for the opt-in v2 builder.",
            label="tab:paper2_support_diagnostics",
        )
        outputs["support_by_family"] = export_table_bundle(
            output_path,
            "support_family_table",
            summarize_support_by_family(support_rows),
            ["model_family", "n_rows", "mean_kept_candidates", "mean_quality", "generic_drop_rate", "alias_merge_rate", "low_quality_rate"],
            headers={
                "model_family": "Model family",
                "n_rows": "Rows",
                "mean_kept_candidates": "Mean kept",
                "mean_quality": "Mean quality",
                "generic_drop_rate": "Generic-drop rate",
                "alias_merge_rate": "Alias-merge rate",
                "low_quality_rate": "Low-quality rate",
            },
            caption="Support-state diagnostics by model family.",
            label="tab:paper2_support_family",
        )

    if threshold_path.exists():
        threshold_rows = read_csv_rows(threshold_path)
        outputs["region_sensitivity"] = export_table_bundle(
            output_path,
            "region_sensitivity_table",
            region_sensitivity_rows(threshold_rows),
            ["equivalence_threshold", "overlap_threshold", "exact_top_5", "region_top_5", "region_gain", "region_mrr"],
            headers={
                "equivalence_threshold": "Eq.",
                "overlap_threshold": "Ov.",
                "exact_top_5": "Exact top-5",
                "region_top_5": "Region top-5",
                "region_gain": "Region gain",
                "region_mrr": "Region MRR",
            },
            caption="Hybrid threshold sensitivity for quotient-region recovery.",
            label="tab:paper2_region_sensitivity",
        )

    if disagreement_path.exists():
        classified = classify_disagreement_rows(read_csv_rows(disagreement_path))
        outputs["disagreement_taxonomy"] = export_table_bundle(
            output_path,
            "disagreement_taxonomy_table",
            disagreement_count_rows(classified),
            ["bucket", "count", "rate", "interpretation"],
            headers={"bucket": "Bucket", "count": "Count", "rate": "Rate", "interpretation": "Interpretation"},
            caption="Refined disagreement taxonomy for Paper 2.",
            label="tab:paper2_disagreement_taxonomy",
        )
        metric_rows = read_csv_rows(run_path / "frozen_by_case.csv")
        outputs["disagreement_method_comparison"] = export_table_bundle(
            output_path,
            "disagreement_method_table",
            disagreement_method_rows(metric_rows, classified),
            ["bucket", "method", "n_cases", "mean_exact_top_5", "mean_mrr", "mean_region_top_5"],
            headers={
                "bucket": "Bucket",
                "method": "Method",
                "n_cases": "Cases",
                "mean_exact_top_5": "Mean exact top-5",
                "mean_mrr": "Mean MRR",
                "mean_region_top_5": "Mean region top-5",
            },
            caption="Method behavior across disagreement regimes.",
            label="tab:paper2_disagreement_methods",
        )

    outputs["limitations_future"] = export_table_bundle(
        output_path,
        "limitations_future_path_table",
        limitation_future_rows(),
        ["topic", "current_status", "future_strengthening"],
        headers={"topic": "Topic", "current_status": "Current status", "future_strengthening": "Future strengthening"},
        caption="Current limitations and future strengthening path.",
        label="tab:paper2_limitations_future",
    )

    if threshold_path.exists():
        threshold_rows = read_csv_rows(Path(threshold_sweep).parent / "eq_0p82_ov_0p72" / "frozen_by_case.csv") if (Path(threshold_sweep).parent / "eq_0p82_ov_0p72" / "frozen_by_case.csv").exists() else []
        if threshold_rows:
            outputs["region_cases"] = export_table_bundle(
                output_path,
                "region_case_examples_table",
                best_region_case_rows(threshold_rows),
                ["case_id", "exact_top_5", "region_top_5", "exact_mrr", "region_mrr", "region_gain"],
                headers={
                    "case_id": "Case ID",
                    "exact_top_5": "Exact top-5",
                    "region_top_5": "Region top-5",
                    "exact_mrr": "Exact MRR",
                    "region_mrr": "Region MRR",
                    "region_gain": "Region gain",
                },
                caption="Representative exact-miss / region-hit cases under a looser hybrid region setting.",
                label="tab:paper2_region_cases",
            )

    manifest = {
        "run_dir": str(run_path),
        "paired_stats": str(paired_path),
        "support_run_dir": str(support_run_dir),
        "threshold_sweep": str(threshold_path),
        "disagreement_case_csv": str(disagreement_path),
        "output_dir": str(output_path),
        "outputs": outputs,
    }
    write_manifest(output_path / "paper2_stats_tables_manifest.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default="outputs/frozen_subset_100_v3")
    parser.add_argument("--paired-stats", default="")
    parser.add_argument("--support-run-dir", default="outputs/paper2_support_diagnostics/frozen_subset_100_support_v2")
    parser.add_argument("--threshold-sweep", default="outputs/threshold_sweep_v3/threshold_sweep_summary.csv")
    parser.add_argument("--disagreement-case-csv", default="outputs/disagreement_suite_v3/case_disagreement.csv")
    parser.add_argument("--output-dir", default="outputs/paper2_camera_ready_assets/tables")
    args = parser.parse_args()
    manifest = run(
        run_dir=args.run_dir,
        paired_stats=args.paired_stats or None,
        support_run_dir=args.support_run_dir,
        threshold_sweep=args.threshold_sweep,
        disagreement_case_csv=args.disagreement_case_csv,
        output_dir=args.output_dir,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
