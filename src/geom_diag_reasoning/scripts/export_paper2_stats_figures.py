"""Export Paper 2 SVG figures for the submission bundle."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from geom_diag_reasoning.analysis.paper2_assets import PALETTE, read_csv_rows, write_grouped_bar_svg, write_interval_svg, write_line_svg, write_manifest
from geom_diag_reasoning.analysis.paper2_neurips import (
    METHOD_LABELS,
    best_region_case_rows,
    build_main_comparison_rows,
    classify_disagreement_rows,
    disagreement_count_rows,
    write_case_panel_svg,
)
from geom_diag_reasoning.core.utils import ensure_dir, safe_float


def run(
    *,
    run_dir: str | Path = "outputs/frozen_subset_100_v3",
    paired_stats: str | Path | None = None,
    support_run_dir: str | Path = "outputs/paper2_support_diagnostics/frozen_subset_100_support_v2",
    threshold_sweep: str | Path = "outputs/threshold_sweep_v3/threshold_sweep_summary.csv",
    disagreement_case_csv: str | Path = "outputs/disagreement_suite_v3/case_disagreement.csv",
    output_dir: str | Path = "outputs/paper2_camera_ready_assets/figures",
) -> dict[str, Any]:
    run_path = Path(run_dir)
    output_path = ensure_dir(output_dir)
    paired_path = Path(paired_stats) if paired_stats else run_path / "paired_stats" / "paired_stats.csv"
    support_path = Path(support_run_dir) / "support_diagnostics.csv"
    threshold_path = Path(threshold_sweep)
    disagreement_path = Path(disagreement_case_csv)

    outputs: dict[str, str] = {}

    summary_rows = build_main_comparison_rows(read_csv_rows(run_path / "frozen_summary.csv"))
    categories = [METHOD_LABELS.get(row["method"], row["method"]).replace("Imported ", "").replace(" baseline", "") for row in summary_rows]
    main_metrics_path = output_path / "main_metrics_figure.svg"
    write_grouped_bar_svg(
        main_metrics_path,
        title="Main Exact-Recovery Metrics",
        subtitle="Hybrid geometry + relation is the flagship method; paired evidence is strongest for exact top-5.",
        categories=categories,
        series=[
            {"label": "Exact top-1", "color": PALETTE["exact_top_5"], "values": [{"value": row["exact_top_1"]} for row in summary_rows]},
            {"label": "Exact top-5", "color": PALETTE["geometry"], "values": [{"value": row["exact_top_5"]} for row in summary_rows]},
            {"label": "MRR", "color": PALETTE["mrr"], "values": [{"value": row["mrr"]} for row in summary_rows]},
        ],
        y_max=0.45,
    )
    outputs["main_metrics_figure"] = str(main_metrics_path)

    if paired_path.exists():
        paired_rows = []
        for row in read_csv_rows(paired_path):
            if row.get("baseline") != "hybrid_geometry_relation" or row.get("metric") != "top_5":
                continue
            paired_rows.append(
                {
                    "label": METHOD_LABELS.get(row.get("comparator", ""), row.get("comparator", "")),
                    "value": safe_float(row.get("mean_delta")),
                    "ci_low": safe_float(row.get("ci_low")),
                    "ci_high": safe_float(row.get("ci_high")),
                }
            )
        paired_figure_path = output_path / "paired_top5_delta_figure.svg"
        write_interval_svg(
            paired_figure_path,
            title="Paired Top-5 Deltas Against the Flagship Hybrid Method",
            subtitle="Positive values favor hybrid geometry + relation.",
            rows=paired_rows,
            label_key="label",
            value_key="value",
            low_key="ci_low",
            high_key="ci_high",
        )
        outputs["paired_top5_delta_figure"] = str(paired_figure_path)

    if threshold_path.exists():
        overlap_best: dict[float, dict[str, float]] = {}
        for row in read_csv_rows(threshold_path):
            if row.get("method") != "hybrid_geometry_relation":
                continue
            overlap = round(safe_float(row.get("overlap_threshold")), 2)
            existing = overlap_best.get(overlap)
            if existing is None or safe_float(row.get("region_top_5")) > existing["region_top_5"]:
                overlap_best[overlap] = {
                    "exact_top_5": safe_float(row.get("top_5")),
                    "region_top_5": safe_float(row.get("region_top_5")),
                }
        x_values = sorted(overlap_best)
        region_path = output_path / "region_sensitivity_figure.svg"
        write_line_svg(
            region_path,
            title="Region Sensitivity Under Overlap Threshold Sweeps",
            subtitle="Looser overlap thresholds can reveal region recovery not visible under conservative exact-singleton settings.",
            x_values=x_values,
            x_label="Overlap threshold",
            y_label="Recovery",
            series=[
                {"label": "Exact top-5", "color": PALETTE["exact_top_5"], "values": [overlap_best[x]["exact_top_5"] for x in x_values]},
                {"label": "Region top-5", "color": PALETTE["region_top_5"], "values": [overlap_best[x]["region_top_5"] for x in x_values]},
            ],
            y_max=max([overlap_best[x]["region_top_5"] for x in x_values] + [0.45]),
        )
        outputs["region_sensitivity_figure"] = str(region_path)

        threshold_case_path = Path(threshold_sweep).parent / "eq_0p82_ov_0p72" / "frozen_by_case.csv"
        if threshold_case_path.exists():
            case_panel_path = output_path / "case_study_panel_figure.svg"
            write_case_panel_svg(case_panel_path, best_region_case_rows(read_csv_rows(threshold_case_path), limit=5))
            outputs["case_study_panel_figure"] = str(case_panel_path)

    if disagreement_path.exists():
        counts = disagreement_count_rows(classify_disagreement_rows(read_csv_rows(disagreement_path)))
        categories = [row["bucket"] for row in counts]
        disagreement_path_out = output_path / "disagreement_taxonomy_figure.svg"
        write_grouped_bar_svg(
            disagreement_path_out,
            title="Refined Disagreement Taxonomy",
            subtitle="The paper-facing taxonomy separates geometric diffusion from lexical/projection-sensitive behavior and true relational incompatibility.",
            categories=categories,
            series=[{"label": "Cases", "color": PALETTE["diffusion"], "values": [{"value": row["count"]} for row in counts]}],
            y_max=max([safe_float(row["count"]) for row in counts] + [5.0]),
        )
        outputs["disagreement_taxonomy_figure"] = str(disagreement_path_out)

    if support_path.exists():
        support_rows = read_csv_rows(support_path)
        families = sorted({row.get("model_family", "unknown") for row in support_rows})
        quality_by_family = []
        kept_by_family = []
        for family in families:
            family_rows = [row for row in support_rows if row.get("model_family", "unknown") == family]
            quality_by_family.append({"value": sum(safe_float(row.get("mean_quality")) for row in family_rows) / len(family_rows)})
            kept_by_family.append({"value": sum(safe_float(row.get("kept_candidates")) for row in family_rows) / len(family_rows)})
        support_path_out = output_path / "support_diagnostics_figure.svg"
        write_grouped_bar_svg(
            support_path_out,
            title="Support-State Adapter Diagnostics by Model Family",
            subtitle="The v2 builder is additive: it improves provenance and lexical robustness without changing the core paper identity.",
            categories=families,
            series=[
                {"label": "Mean quality", "color": PALETTE["hybrid"], "values": quality_by_family},
                {"label": "Mean kept candidates", "color": PALETTE["flat"], "values": kept_by_family},
            ],
            y_max=max([safe_float(item["value"]) for item in quality_by_family + kept_by_family] + [1.0]),
        )
        outputs["support_diagnostics_figure"] = str(support_path_out)

    manifest = {
        "run_dir": str(run_path),
        "paired_stats": str(paired_path),
        "support_run_dir": str(support_run_dir),
        "threshold_sweep": str(threshold_path),
        "disagreement_case_csv": str(disagreement_path),
        "output_dir": str(output_path),
        "outputs": outputs,
    }
    write_manifest(output_path / "paper2_stats_figures_manifest.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default="outputs/frozen_subset_100_v3")
    parser.add_argument("--paired-stats", default="")
    parser.add_argument("--support-run-dir", default="outputs/paper2_support_diagnostics/frozen_subset_100_support_v2")
    parser.add_argument("--threshold-sweep", default="outputs/threshold_sweep_v3/threshold_sweep_summary.csv")
    parser.add_argument("--disagreement-case-csv", default="outputs/disagreement_suite_v3/case_disagreement.csv")
    parser.add_argument("--output-dir", default="outputs/paper2_camera_ready_assets/figures")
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
