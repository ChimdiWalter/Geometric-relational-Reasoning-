"""Stratified 500-case generalization analysis for Paper 2 v9."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from statistics import median
from typing import Any

from geom_diag_reasoning.core.utils import write_csv


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def run(output_dir: str | Path) -> list[dict[str, Any]]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    by_case = read_csv("outputs/frozen_subset_500_mixed_v1/frozen_by_case.csv")
    dis = {row["case_id"]: row for row in read_csv("outputs/frozen_subset_500_mixed_v1/frozen_disagreement.csv")}
    methods = {"hybrid_geometry_relation", "flat_confidence_average", "geometry_only"}
    rows = [row for row in by_case if row["method"] in methods]
    case_ids = sorted({row["case_id"] for row in rows})
    js_vals = [float(dis[c].get("mean_js_singleton", 0.0)) for c in case_ids if c in dis]
    reg_vals = [float(dis[c].get("num_regions", 0.0)) for c in case_ids if c in dis]
    js_med = median(js_vals) if js_vals else 0.0
    reg_med = median(reg_vals) if reg_vals else 0.0
    enriched = []
    for row in rows:
        d = dis.get(row["case_id"], {})
        js = float(d.get("mean_js_singleton", 0.0))
        regions = float(d.get("num_regions", 0.0))
        enriched.append({**row, "js_bucket": "high_dispersion" if js >= js_med else "low_dispersion", "region_count_bucket": "many_candidates" if regions >= reg_med else "fewer_candidates"})
    summary = []
    for field in ["js_bucket", "region_count_bucket"]:
        for bucket in sorted({row[field] for row in enriched}):
            for method in sorted(methods):
                subset = [row for row in enriched if row[field] == bucket and row["method"] == method]
                if subset:
                    summary.append({"stratum": field, "bucket": bucket, "method": method, "n_cases": len(subset), "top_1": mean(r["top_1"] for r in subset), "top_3": mean(r["top_3"] for r in subset), "top_5": mean(r["top_5"] for r in subset), "mrr": mean(r["mrr"] for r in subset)})
    summary.extend(win_loss_rows(rows))
    write_csv(out / "stratified_summary.csv", summary)
    write_report(out / "stratified_report.md", summary)
    write_svg(out / "stratified_top5_by_bucket.svg", summary)
    write_latex(Path("manuscripts/assets/paper2_v9/tables/stratified_summary.tex"), summary)
    return summary


def win_loss_rows(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    by_case: dict[str, dict[str, dict[str, str]]] = {}
    for row in rows:
        by_case.setdefault(row["case_id"], {})[row["method"]] = row
    out = []
    for comparison in ["flat_confidence_average", "geometry_only"]:
        hybrid_wins = hybrid_losses = ties = 0
        for methods in by_case.values():
            h = float(methods.get("hybrid_geometry_relation", {}).get("top_5", 0.0))
            b = float(methods.get(comparison, {}).get("top_5", 0.0))
            if h > b:
                hybrid_wins += 1
            elif h < b:
                hybrid_losses += 1
            else:
                ties += 1
        out.append({"stratum": "case_winner", "bucket": f"hybrid_vs_{comparison}", "method": "hybrid_geometry_relation", "n_cases": hybrid_wins + hybrid_losses + ties, "top_1": "", "top_3": "", "top_5": "", "mrr": "", "hybrid_wins": hybrid_wins, "hybrid_losses": hybrid_losses, "ties": ties})
    return out


def mean(values) -> float:
    seq = [float(v) for v in values]
    return sum(seq) / len(seq) if seq else 0.0


def write_report(path: Path, rows: list[dict[str, Any]]) -> None:
    lines = ["# Paper 2 v9 Stratified Generalization", "", "The hybrid gain is stratified by geometric dispersion and candidate/region count. Winner rows count exact top-5 case-level wins, losses, and ties.", "", "| Stratum | Bucket | Method | N | Top-5 |", "|---|---|---|---:|---:|"]
    for row in rows:
        if row["stratum"] == "case_winner":
            lines.append(f"| {row['stratum']} | {row['bucket']} | wins/losses/ties | {row['n_cases']} | {row.get('hybrid_wins', 0)}/{row.get('hybrid_losses', 0)}/{row.get('ties', 0)} |")
        else:
            lines.append(f"| {row['stratum']} | {row['bucket']} | {row['method']} | {row['n_cases']} | {float(row['top_5']):.3f} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_latex(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    eol = "\\\\"
    keep = [r for r in rows if r["stratum"] != "case_winner"][:12]
    lines = [r"\begin{tabular}{lllrr}", r"\toprule", "Stratum & Bucket & Method & N & Top-5 " + eol, r"\midrule"]
    for row in keep:
        lines.append(f"{row['stratum'].replace('_', r'\_')} & {row['bucket'].replace('_', r'\_')} & {row['method'].replace('_', r'\_')} & {row['n_cases']} & {float(row['top_5']):.3f} " + eol)
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_svg(path: Path, rows: list[dict[str, Any]]) -> None:
    data = [r for r in rows if r.get("method") == "hybrid_geometry_relation" and r["stratum"] != "case_winner"]
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="640" height="240" viewBox="0 0 640 240">', '<rect width="100%" height="100%" fill="white"/>']
    for i, row in enumerate(data):
        x = 50 + i * 140
        h = 150 * float(row["top_5"]) / 0.45
        y = 190 - h
        parts.append(f'<rect x="{x}" y="{y:.1f}" width="80" height="{h:.1f}" fill="#1f6f78"/>')
        parts.append(f'<text x="{x+40}" y="{y-5:.1f}" text-anchor="middle" font-size="11">{float(row["top_5"]):.3f}</text>')
        parts.append(f'<text x="{x+40}" y="212" text-anchor="middle" font-size="9">{row["bucket"]}</text>')
    parts.append('<text x="320" y="24" text-anchor="middle" font-size="15" font-weight="bold">Hybrid top-5 by stratum</text></svg>')
    path.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="outputs/paper2_cross_dataset/stratified")
    args = parser.parse_args()
    rows = run(args.output_dir)
    print(f"wrote {len(rows)} stratified rows")


if __name__ == "__main__":
    main()
