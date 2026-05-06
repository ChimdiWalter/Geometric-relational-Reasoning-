"""Run the additive Paper 2 strengthening suite."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from geom_diag_reasoning.analysis.paper2_assets import copy_asset, read_csv_rows, write_manifest, write_markdown_table
from geom_diag_reasoning.analysis.paper2_neurips import (
    classify_disagreement_rows,
    disagreement_count_rows,
    summarize_support_by_family,
    summarize_support_rows,
)
from geom_diag_reasoning.core.utils import ensure_dir, write_csv
from geom_diag_reasoning.experiments.run_frozen_llm_subset import run as run_frozen_subset
from geom_diag_reasoning.scripts.export_paper2_stats_figures import run as export_figures
from geom_diag_reasoning.scripts.export_paper2_stats_tables import run as export_tables


DEFAULT_CONFIG = {
    "case_jsonl": "data/data/ddxplus_subset_test_100_mixed_responses.jsonl",
    "concerted_metrics_csv": "data/outputs/ranking_failure_analysis_v5/per_case_method_metrics.csv",
    "main_run_dir": "outputs/frozen_subset_100_v3",
    "support_run_dir": "outputs/paper2_support_diagnostics/frozen_subset_100_support_v2",
    "paper2_support_diagnostics": "outputs/paper2_support_diagnostics",
    "threshold_sweep_csv": "outputs/threshold_sweep_v3/threshold_sweep_summary.csv",
    "disagreement_case_csv": "outputs/disagreement_suite_v3/case_disagreement.csv",
    "camera_ready_assets": "outputs/paper2_camera_ready_assets",
    "paper2_main_method_assets": "outputs/paper2_main_method_assets",
    "paper2_region_assets": "outputs/paper2_region_assets",
    "paper2_disagreement_assets": "outputs/paper2_disagreement_assets",
    "paper2_paired_stats": "outputs/paper2_paired_stats",
    "paper2_neurips_strengthening": "outputs/paper2_neurips_strengthening",
    "manuscript_assets": "manuscripts/assets/paper2",
    "limit": 100,
}


def load_config(path: str | Path | None) -> dict[str, Any]:
    if not path:
        return dict(DEFAULT_CONFIG)
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    merged = dict(DEFAULT_CONFIG)
    merged.update(payload)
    return merged


def write_support_reports(support_csv: Path, output_dir: Path) -> dict[str, str]:
    rows = read_csv_rows(support_csv)
    summary_rows = summarize_support_rows(rows)
    family_rows = summarize_support_by_family(rows)
    write_csv(output_dir / "support_summary.csv", summary_rows)
    write_csv(output_dir / "support_family.csv", family_rows)
    write_markdown_table(
        output_dir / "support_summary.md",
        summary_rows,
        ["metric", "value", "interpretation"],
        headers={"metric": "Metric", "value": "Value", "interpretation": "Interpretation"},
    )
    write_markdown_table(
        output_dir / "support_family.md",
        family_rows,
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
    )
    report_lines = [
        "# Paper 2 Support Diagnostics",
        "",
        "These diagnostics come from the additive v2 support-state builder. They strengthen provenance, lexical robustness, and quality-aware smoothing without changing the core geometry-first identity of the paper.",
        "",
        "## Core Summary",
        "",
    ]
    report_lines.extend((output_dir / "support_summary.md").read_text(encoding="utf-8").splitlines())
    report_lines.extend(["", "## By Model Family", ""])
    report_lines.extend((output_dir / "support_family.md").read_text(encoding="utf-8").splitlines())
    report_path = output_dir / "support_report.md"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    return {
        "summary_csv": str(output_dir / "support_summary.csv"),
        "family_csv": str(output_dir / "support_family.csv"),
        "report_md": str(report_path),
    }


def write_disagreement_reports(disagreement_csv: Path, output_dir: Path, main_run_dir: Path) -> dict[str, str]:
    classified = classify_disagreement_rows(read_csv_rows(disagreement_csv))
    counts = disagreement_count_rows(classified)
    write_csv(output_dir / "classified_disagreement.csv", classified)
    write_csv(output_dir / "disagreement_taxonomy_counts.csv", counts)
    write_markdown_table(
        output_dir / "disagreement_taxonomy_counts.md",
        counts,
        ["bucket", "count", "rate", "interpretation"],
        headers={"bucket": "Bucket", "count": "Count", "rate": "Rate", "interpretation": "Interpretation"},
    )
    report_lines = [
        "# Paper 2 Disagreement Diagnostics",
        "",
        "This report refines the coarse disagreement bucket from the base run into a more paper-facing taxonomy. The goal is not to claim expert-validated semantics yet, but to separate high geometric diffusion from projection-sensitive or truly incompatible cases.",
        "",
        "## Refined Bucket Counts",
        "",
    ]
    report_lines.extend((output_dir / "disagreement_taxonomy_counts.md").read_text(encoding="utf-8").splitlines())
    report_lines.extend(
        [
            "",
            "## Reading Guide",
            "",
            "- `high_geometric_diffusion_low_relational_tension`: models are far apart geometrically, but relation edges do not support strong incompatibility.",
            "- `moderate_geometric_diffusion_low_relational_tension`: moderate geometric diffusion with low relational tension.",
            "- `lexical_or_granularity_alignment_gain`: projection would plausibly help by collapsing lexical or granularity mismatches.",
            "- `true_relational_incompatibility`: semantic structure suggests a stronger clinical incompatibility signal.",
            "",
            "## Main Caveat",
            "",
            "These categories remain heuristic until doctor-labeled relations arrive. They are intended as a stronger descriptive analysis, not as a replacement for future expert validation.",
        ]
    )
    report_path = output_dir / "disagreement_report.md"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    return {
        "classified_csv": str(output_dir / "classified_disagreement.csv"),
        "counts_csv": str(output_dir / "disagreement_taxonomy_counts.csv"),
        "report_md": str(report_path),
    }


def copy_bundle(paths: list[str], destination: Path) -> list[str]:
    copied = []
    for path in paths:
        if path and Path(path).exists():
            copied.append(str(copy_asset(path, destination)))
    return copied


def run_suite(config: dict[str, Any]) -> dict[str, Any]:
    support_run_dir = ensure_dir(config["support_run_dir"])
    run_frozen_subset(
        case_jsonl=config["case_jsonl"],
        concerted_metrics_csv=config["concerted_metrics_csv"],
        output_dir=support_run_dir,
        limit=int(config["limit"]),
        support_builder="v2",
    )

    camera_ready_dir = ensure_dir(config["camera_ready_assets"])
    table_manifest = export_tables(
        run_dir=config["main_run_dir"],
        support_run_dir=config["support_run_dir"],
        threshold_sweep=config["threshold_sweep_csv"],
        disagreement_case_csv=config["disagreement_case_csv"],
        output_dir=camera_ready_dir / "tables",
    )
    figure_manifest = export_figures(
        run_dir=config["main_run_dir"],
        support_run_dir=config["support_run_dir"],
        threshold_sweep=config["threshold_sweep_csv"],
        disagreement_case_csv=config["disagreement_case_csv"],
        output_dir=camera_ready_dir / "figures",
    )

    support_assets_dir = ensure_dir(config["paper2_support_diagnostics"])
    support_reports = write_support_reports(Path(config["support_run_dir"]) / "support_diagnostics.csv", support_assets_dir)

    disagreement_assets_dir = ensure_dir(config["paper2_disagreement_assets"])
    disagreement_reports = write_disagreement_reports(Path(config["disagreement_case_csv"]), disagreement_assets_dir, Path(config["main_run_dir"]))

    main_assets_dir = ensure_dir(config["paper2_main_method_assets"])
    region_assets_dir = ensure_dir(config["paper2_region_assets"])
    paired_assets_dir = ensure_dir(config["paper2_paired_stats"])
    manuscript_assets_dir = ensure_dir(config["manuscript_assets"])
    manuscript_tables_dir = ensure_dir(manuscript_assets_dir / "tables")
    manuscript_figures_dir = ensure_dir(manuscript_assets_dir / "figures")

    copy_bundle(
        [
            table_manifest["outputs"]["main_comparison"]["csv"],
            table_manifest["outputs"]["main_comparison"]["md"],
            table_manifest["outputs"]["main_comparison"]["tex"],
            table_manifest["outputs"]["paired_delta"]["csv"],
            table_manifest["outputs"]["paired_delta"]["md"],
            table_manifest["outputs"]["paired_delta"]["tex"],
            figure_manifest["outputs"].get("main_metrics_figure", ""),
            figure_manifest["outputs"].get("paired_top5_delta_figure", ""),
        ],
        main_assets_dir,
    )
    copy_bundle(
        [
            table_manifest["outputs"].get("region_sensitivity", {}).get("csv", ""),
            table_manifest["outputs"].get("region_sensitivity", {}).get("md", ""),
            table_manifest["outputs"].get("region_sensitivity", {}).get("tex", ""),
            table_manifest["outputs"].get("region_cases", {}).get("csv", ""),
            figure_manifest["outputs"].get("region_sensitivity_figure", ""),
            figure_manifest["outputs"].get("case_study_panel_figure", ""),
        ],
        region_assets_dir,
    )
    copy_bundle(
        [
            table_manifest["outputs"].get("disagreement_taxonomy", {}).get("csv", ""),
            table_manifest["outputs"].get("disagreement_taxonomy", {}).get("md", ""),
            table_manifest["outputs"].get("disagreement_taxonomy", {}).get("tex", ""),
            table_manifest["outputs"].get("disagreement_method_comparison", {}).get("csv", ""),
            figure_manifest["outputs"].get("disagreement_taxonomy_figure", ""),
            disagreement_reports["classified_csv"],
            disagreement_reports["report_md"],
        ],
        disagreement_assets_dir,
    )
    copy_bundle(
        [
            table_manifest["outputs"]["paired_delta"]["csv"],
            table_manifest["outputs"]["paired_delta"]["md"],
            table_manifest["outputs"]["paired_delta"]["tex"],
            figure_manifest["outputs"].get("paired_top5_delta_figure", ""),
        ],
        paired_assets_dir,
    )

    for table_info in table_manifest["outputs"].values():
        if isinstance(table_info, dict):
            copy_bundle([table_info.get("tex", "")], manuscript_tables_dir)
    copy_bundle(list(figure_manifest["outputs"].values()), manuscript_figures_dir)

    strengthening_dir = ensure_dir(config["paper2_neurips_strengthening"])
    summary_path = strengthening_dir / "paper2_strengthening_summary.md"
    summary_lines = [
        "# Paper 2 NeurIPS Strengthening Summary",
        "",
        "## Main Method",
        "",
        "`hybrid_geometry_relation` remains the conceptual and empirical center of Paper 2. The current frozen 100-case run continues to show the strongest exact top-5 signal for the hybrid method.",
        "",
        "## What This Additive Pass Strengthened",
        "",
        "- exported camera-ready tables and figures for the main comparison, paired deltas, region sensitivity, disagreement taxonomy, and limitations path;",
        "- reran the frozen subset with the additive v2 support-state builder to improve provenance and support diagnostics;",
        "- separated support diagnostics, region assets, paired statistics, and disagreement assets into standalone output bundles;",
        "- copied manuscript-ready LaTeX tables and figures into `manuscripts/assets/paper2`;",
        "- preserved Paper 2 as a geometry-first paper rather than drifting back into DST or uncertainty-calculus framing.",
        "",
        "## Current Limits",
        "",
        "- The main frozen evaluation still uses 100 cases.",
        "- The strongest paired evidence remains exact top-5 rather than exact top-1.",
        "- Region construction and disagreement taxonomy remain heuristic; expert relation labels are optional future validation rather than a dependency for the current claim.",
        "",
        "## Key Output Directories",
        "",
        f"- camera-ready assets: `{camera_ready_dir}`",
        f"- support diagnostics: `{support_assets_dir}`",
        f"- main method assets: `{main_assets_dir}`",
        f"- region assets: `{region_assets_dir}`",
        f"- disagreement assets: `{disagreement_assets_dir}`",
        f"- manuscript assets: `{manuscript_assets_dir}`",
    ]
    summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    manifest = {
        "config": config,
        "support_rerun_dir": str(support_run_dir),
        "table_manifest": table_manifest,
        "figure_manifest": figure_manifest,
        "support_reports": support_reports,
        "disagreement_reports": disagreement_reports,
        "summary_md": str(summary_path),
    }
    write_manifest(strengthening_dir / "paper2_strengthening_manifest.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/paper2_neurips_strengthening.yaml")
    args = parser.parse_args()
    manifest = run_suite(load_config(args.config if Path(args.config).exists() else None))
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
