"""Summarize runnable Paper 2 v9 cross-dataset evaluations.

This script does not fabricate non-DDXPlus results. Public MCQ/QA datasets are
reported as adapter-ready unless a separately collected cross-task response
summary is available.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

from geom_diag_reasoning.core.utils import write_csv


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def run(output_dir: str | Path) -> list[dict[str, Any]]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    ddx_summary = Path("outputs/frozen_subset_500_mixed_v1/frozen_summary.csv")
    if ddx_summary.exists():
        for row in read_csv(ddx_summary):
            rows.append({"dataset": "ddxplus_500_mixed", "task_type": "differential_diagnosis", "evaluation_status": "cached_five_family_complete", **row})
    baseline = Path("outputs/paper2_cross_dataset/baselines/baseline_suite_summary.csv")
    if baseline.exists():
        for row in read_csv(baseline):
            if row["method"] not in {"hybrid_geometry_relation", "flat_confidence_average", "geometry_only"}:
                rows.append({"evaluation_status": "cached_five_family_complete", **row})
    inv = Path("outputs/paper2_cross_dataset/feasibility_inventory.csv")
    readiness = []
    local_cross_task = Path("outputs/paper2_cross_dataset/local_five_family_eval_v9/cross_task_summary.csv")
    completed_cross_task_datasets: set[str] = set()
    if local_cross_task.exists():
        for row in read_csv(local_cross_task):
            if row.get("method") == "responses_collected_unscored" or row.get("top_1") != "":
                completed_cross_task_datasets.add(row.get("dataset", ""))
    if inv.exists():
        for row in read_csv(inv):
            if row["dataset"] == "ddxplus":
                continue
            if row["dataset"] in completed_cross_task_datasets:
                continue
            if int(row.get("cases") or 0) > 0 and row.get("status") == "loaded":
                readiness.append(
                    {
                        "dataset": row["dataset"],
                        "task_type": row["task_type"],
                        "method": "adapter_ready_no_cached_responses",
                        "n_cases": row["cases"],
                        "top_1": "",
                        "top_3": "",
                        "top_5": "",
                        "mrr": "",
                        "option_accuracy": "",
                        "region_top_5": "",
                        "evaluation_status": "downloaded_gold_available_needs_response_collection",
                    }
                )
    rows.extend(readiness)
    if local_cross_task.exists():
        for row in read_csv(local_cross_task):
            rows.append({"evaluation_status": "bounded_five_family_cross_task_complete", **row})
    write_csv(out / "cross_dataset_summary.csv", rows)
    write_csv(out / "cross_dataset_paired_stats.csv", _paired_rows())
    write_report(out / "cross_dataset_report.md", rows)
    write_latex(Path("manuscripts/assets/paper2_v9/tables/cross_dataset_summary.tex"), rows)
    return rows


def _paired_rows() -> list[dict[str, Any]]:
    path = Path("outputs/frozen_subset_500_mixed_v1/paired_deltas_vs_hybrid.csv")
    return read_csv(path) if path.exists() else []


def write_latex(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    eol = "\\\\"
    keep = [row for row in rows if row.get("method") in {"hybrid_geometry_relation", "flat_confidence_average", "geometry_only", "adapter_ready_no_cached_responses", "reciprocal_rank_fusion", "borda_count", "best_single_model"}]
    lines = [r"\begin{tabularx}{\linewidth}{llXrrrr}", r"\toprule", "Dataset & Task & Method/status & Top-1 & Top-3 & Top-5 & MRR " + eol, r"\midrule"]
    for row in keep:
        method = str(row.get("method", row.get("evaluation_status", ""))).replace("_", r"\_")
        dataset = str(row.get("dataset", "")).replace("_", r"\_")
        task = str(row.get("task_type", "")).replace("_", r"\_")
        vals = [fmt(row.get(k, "")) for k in ("top_1", "top_3", "top_5", "mrr")]
        lines.append(f"{dataset} & {task} & {method} & {vals[0]} & {vals[1]} & {vals[2]} & {vals[3]} " + eol)
    lines.extend([r"\bottomrule", r"\end{tabularx}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def fmt(value: Any) -> str:
    try:
        if value == "" or value is None:
            return "--"
        return f"{float(value):.3f}"
    except ValueError:
        return "--"


def write_report(path: Path, rows: list[dict[str, Any]]) -> None:
    complete = [r for r in rows if r.get("evaluation_status") == "cached_five_family_complete"]
    ready = [r for r in rows if r.get("evaluation_status") == "downloaded_gold_available_needs_response_collection"]
    cross_task = [r for r in rows if r.get("evaluation_status") == "bounded_five_family_cross_task_complete"]
    lines = [
        "# Paper 2 v9 Cross-Dataset Evaluation Report",
        "",
        f"Completed cached DDXPlus evaluations: {len(complete)} method rows",
        f"Completed bounded cross-task rows: {len(cross_task)} method rows",
        f"Downloaded/adapted datasets awaiting model responses: {len(ready)} rows",
        "",
        "The main empirical claim remains the 500-case DDXPlus mixed differential-diagnosis benchmark. MedMCQA, MedQA, PubMedQA, and RealMedQA are reported as bounded cross-task checks when response summaries are present, not as native diagnosis replications.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="outputs/paper2_cross_dataset/evaluation")
    args = parser.parse_args()
    rows = run(args.output_dir)
    print(f"wrote {len(rows)} cross-dataset summary rows")


if __name__ == "__main__":
    main()
