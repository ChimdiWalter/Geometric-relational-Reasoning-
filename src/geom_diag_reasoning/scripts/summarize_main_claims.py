"""Generate the manuscript-oriented Paper 2 summary artifact."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from geom_diag_reasoning.core.utils import read_csv, safe_float, write_json


MAIN_METHOD = "hybrid_geometry_relation"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default="outputs/frozen_subset_100_v3")
    parser.add_argument("--paired-stats", default="")
    parser.add_argument("--threshold-sweep", default="outputs/threshold_sweep_v3/threshold_sweep_summary.csv")
    parser.add_argument("--hybrid-grid", default="outputs/hybrid_grid_v3/hybrid_grid_summary.csv")
    parser.add_argument("--disagreement-buckets", default="outputs/disagreement_suite_v3/disagreement_buckets.csv")
    parser.add_argument("--output-file", default="")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    output_file = Path(args.output_file or run_dir / "paper2_summary.md")
    summary_rows = read_csv(run_dir / "frozen_summary.csv")
    by_method = {row.get("method", ""): row for row in summary_rows}
    paired_path = Path(args.paired_stats or run_dir / "paired_stats" / "paired_stats.csv")
    paired_rows = read_csv(paired_path) if paired_path.exists() else []
    threshold_rows = read_csv(args.threshold_sweep) if Path(args.threshold_sweep).exists() else []
    grid_rows = read_csv(args.hybrid_grid) if Path(args.hybrid_grid).exists() else []
    bucket_rows = read_csv(args.disagreement_buckets) if Path(args.disagreement_buckets).exists() else []

    text = build_summary(by_method, paired_rows, threshold_rows, grid_rows, bucket_rows)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(text, encoding="utf-8")
    manifest = {"run_dir": str(run_dir), "output_file": str(output_file)}
    write_json(output_file.parent / "paper2_summary_manifest.json", manifest)
    print_jsonish(manifest)


def build_summary(
    by_method: dict[str, dict[str, str]],
    paired_rows: list[dict[str, str]],
    threshold_rows: list[dict[str, str]],
    grid_rows: list[dict[str, str]],
    bucket_rows: list[dict[str, str]],
) -> str:
    hybrid = by_method.get(MAIN_METHOD, {})
    flat = by_method.get("flat_confidence_average", {})
    geometry = by_method.get("geometry_only", {})
    quotient = by_method.get("quotient_region_only", {})
    concerted = by_method.get("current_relation_aware", {})

    flat_top5 = paired_lookup(paired_rows, comparator="flat_confidence_average", metric="top_5")
    flat_mrr = paired_lookup(paired_rows, comparator="flat_confidence_average", metric="mrr")
    geometry_top5 = paired_lookup(paired_rows, comparator="geometry_only", metric="top_5")
    concerted_top5 = paired_lookup(paired_rows, comparator="current_relation_aware", metric="top_5")
    best_grid = best_grid_row(grid_rows)
    best_region_threshold = best_threshold_row(threshold_rows)

    lines = [
        "# Paper 2 Summary: Geometric-Relational Diagnosis Spaces",
        "",
        "## Main Method",
        "",
        "The flagship method is `hybrid_geometry_relation`. It is a hybrid decision rule over a support-state geometry and an enriched relational diagnosis space. Flat confidence averaging, geometry-only ranking, quotient-region-only ranking, and imported Concerted Abduction outputs are baselines or ablations.",
        "",
        "## Main Quantitative Result",
        "",
        "| method | exact top-1 | exact top-5 | MRR | role |",
        "| --- | ---: | ---: | ---: | --- |",
        method_row("current_relation_aware", concerted, "imported external baseline"),
        method_row("flat_confidence_average", flat, "flat baseline"),
        method_row("geometry_only", geometry, "geometry-only ablation"),
        method_row("quotient_region_only", quotient, "region-only ablation"),
        method_row("hybrid_geometry_relation", hybrid, "flagship method"),
        "",
        "Current frozen 100-case signal: `hybrid_geometry_relation` achieves exact top-1 {top1:.3f}, exact top-5 {top5:.3f}, and MRR {mrr:.3f}.".format(
            top1=safe_float(hybrid.get("top_1")),
            top5=safe_float(hybrid.get("top_5")),
            mrr=safe_float(hybrid.get("mrr")),
        ),
        "",
        "## Paired Statistical Evidence",
        "",
        paired_sentence("flat confidence averaging", flat_top5, metric_label="top-5"),
        paired_sentence("flat confidence averaging", flat_mrr, metric_label="MRR"),
        paired_sentence("geometry-only ranking", geometry_top5, metric_label="top-5"),
        paired_sentence("imported current relation-aware baseline", concerted_top5, metric_label="top-5"),
        "",
        "Interpretation: the strongest current paired signal is exact top-5. MRR is positive against flat confidence but should be described cautiously until larger runs confirm it.",
        "",
        "## Secondary Finding 1: Quotient-Region Recovery",
        "",
        "Quotient-region recovery is a secondary contribution rather than the central method. Conservative v3 regions make region metrics close to exact metrics, while threshold sweeps show that looser overlap policies can increase region recovery and reduce region-space disagreement.",
        "",
        threshold_sentence(best_region_threshold),
        "",
        "## Secondary Finding 2: Disagreement Diagnostics",
        "",
        "The disagreement suite decomposes disagreement into singleton JS divergence, region JS divergence, projection drop, region instability, and relational incompatibility. This lets the paper distinguish geometric diffusion from semantic contradiction.",
        "",
        bucket_sentence(bucket_rows),
        "",
        "## Sensitivity",
        "",
        grid_sentence(best_grid),
        "",
        "## Current Limitations",
        "",
        "- The frozen subset has 100 cases.",
        "- Exact top-1 remains low and should not be overstated.",
        "- Relation construction is heuristic until doctor relation labels return.",
        "- Region thresholds are experimental and need larger validation.",
        "- The project should not be framed as TBM, credal, info-gap, or Dempster-Shafer fusion.",
        "",
        "## Future Doctor-Label Strengthening",
        "",
        "Doctor relation labels can later validate equivalence, overlap, subsumption, conflict, and independence edges. They can refine quotient thresholds and test whether expert-induced regions improve recovery and interpretation. They are not required for the current Paper 2 claim.",
        "",
        "## How This Stays Distinct From Concerted Abduction",
        "",
        "Concerted Abduction is an evidential-fusion project. This paper is geometry-first: it studies support states, divergence, quotient regions, hybrid geometric-relational ranking, and disagreement decomposition. The imported relation-aware baseline is a comparator, not the architecture of this paper.",
        "",
    ]
    return "\n".join(lines)


def method_row(method: str, row: dict[str, str], role: str) -> str:
    return "| {method} | {top1:.3f} | {top5:.3f} | {mrr:.3f} | {role} |".format(
        method=method,
        top1=safe_float(row.get("top_1")),
        top5=safe_float(row.get("top_5")),
        mrr=safe_float(row.get("mrr")),
        role=role,
    )


def paired_lookup(rows: list[dict[str, str]], *, comparator: str, metric: str) -> dict[str, str]:
    for row in rows:
        if row.get("baseline") == MAIN_METHOD and row.get("comparator") == comparator and row.get("metric") == metric:
            return row
    return {}


def paired_sentence(comparator_label: str, row: dict[str, str], *, metric_label: str) -> str:
    if not row:
        return f"- Hybrid versus {comparator_label} for {metric_label}: paired statistics not available."
    return "- Hybrid versus {comp} for {metric}: delta {delta:+.3f}, bootstrap CI [{low:+.3f}, {high:+.3f}], sign-flip p={p:.3f}.".format(
        comp=comparator_label,
        metric=metric_label,
        delta=safe_float(row.get("mean_delta")),
        low=safe_float(row.get("ci_low")),
        high=safe_float(row.get("ci_high")),
        p=safe_float(row.get("sign_flip_p")),
    )


def best_grid_row(rows: list[dict[str, str]]) -> dict[str, str]:
    return max(rows, key=lambda row: (safe_float(row.get("top_5")), safe_float(row.get("mrr"))), default={})


def best_threshold_row(rows: list[dict[str, str]]) -> dict[str, str]:
    hybrid_rows = [row for row in rows if row.get("method") == MAIN_METHOD]
    return max(hybrid_rows, key=lambda row: (safe_float(row.get("region_top_5")), safe_float(row.get("region_mrr"))), default={})


def threshold_sentence(row: dict[str, str]) -> str:
    if not row:
        return "Threshold sweep output is not available."
    return "Best observed hybrid region-top-5 setting in the exploratory threshold sweep: equivalence threshold {eq:.2f}, overlap threshold {ov:.2f}, exact top-5 {top5:.3f}, region top-5 {rtop5:.3f}. This sweep is a sensitivity analysis, not the main exact-ranking result.".format(
        eq=safe_float(row.get("equivalence_threshold")),
        ov=safe_float(row.get("overlap_threshold")),
        top5=safe_float(row.get("top_5")),
        rtop5=safe_float(row.get("region_top_5")),
    )


def grid_sentence(row: dict[str, str]) -> str:
    if not row:
        return "Hybrid grid output is not available."
    return "Best observed hybrid-grid setting by exact top-5: `{method}` with exact top-5 {top5:.3f} and MRR {mrr:.3f}.".format(
        method=row.get("method", ""),
        top5=safe_float(row.get("top_5")),
        mrr=safe_float(row.get("mrr")),
    )


def bucket_sentence(rows: list[dict[str, str]]) -> str:
    if not rows:
        return "Disagreement bucket output is not available."
    chunks = [f"{row.get('bucket', '')}: {int(safe_float(row.get('count')))}" for row in rows]
    return "Current disagreement bucket counts: " + "; ".join(chunks) + "."


def print_jsonish(payload: dict[str, Any]) -> None:
    import json

    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
