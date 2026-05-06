"""Run controlled synthetic mechanism checks for Paper 2 v9."""

from __future__ import annotations

import argparse
from pathlib import Path

from geom_diag_reasoning.core.utils import write_csv
from geom_diag_reasoning.data.synthetic_stress_v9 import build_synthetic_stress_cases
from geom_diag_reasoning.decision.hybrid_ranking import flagship_hybrid_scores
from geom_diag_reasoning.decision.ranking import flat_confidence_average, geometry_only_scores, rank_scores
from geom_diag_reasoning.evaluation.exact_metrics import ranking_metrics
from geom_diag_reasoning.relations.region_builder import RegionBuildConfig, build_regions


def run(output_dir: str | Path) -> list[dict]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for case in build_synthetic_stress_cases():
        regions = build_regions(case.relation_space, config=RegionBuildConfig(equivalence_threshold=0.86, symmetric_overlap_threshold=0.70))
        methods = {
            "flat": flat_confidence_average(case.states),
            "geometry_only": geometry_only_scores(case.states),
            "hybrid_geometry_relation": flagship_hybrid_scores(case.states, case.relation_space, regions),
        }
        for method, scores in methods.items():
            ranking = rank_scores(scores, case.labels)
            metrics = ranking_metrics(ranking, case.gold)
            rows.append({"case_id": case.case_id, "description": case.description, "expected_pattern": case.expected_pattern, "method": method, "top_prediction": ranking[0]["label"] if ranking else "", **metrics})
    summary = summarize(rows)
    write_csv(out / "synthetic_stress_by_case.csv", rows)
    write_csv(out / "synthetic_stress_summary.csv", summary)
    write_report(Path("docs/paper2_synthetic_stress_v9.md"), rows)
    write_latex(Path("manuscripts/assets/paper2_v9/tables/synthetic_stress_table.tex"), rows)
    return rows


def summarize(rows: list[dict]) -> list[dict]:
    out = []
    for method in sorted({r["method"] for r in rows}):
        subset = [r for r in rows if r["method"] == method]
        out.append({"method": method, "n_cases": len(subset), "top_1": sum(r["top_1"] for r in subset) / len(subset), "top_5": sum(r["top_5"] for r in subset) / len(subset), "mrr": sum(r["mrr"] for r in subset) / len(subset)})
    return out


def write_report(path: Path, rows: list[dict]) -> None:
    lines = ["# Paper 2 v9 Synthetic Mechanism Stress Tests", "", "These are controlled mechanism checks, not clinical evidence.", "", "| Case | Pattern | Method | Top prediction | Top-1 |", "|---|---|---|---|---:|"]
    for row in rows:
        lines.append(f"| {row['case_id']} | {row['description']} | {row['method']} | {row['top_prediction']} | {row['top_1']:.0f} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_latex(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    eol = "\\\\"
    keep = [r for r in rows if r["method"] == "hybrid_geometry_relation"]
    lines = [r"\begin{tabularx}{\linewidth}{lXXr}", r"\toprule", "Case & Stress pattern & Hybrid top prediction & Top-1 " + eol, r"\midrule"]
    for row in keep:
        lines.append(f"{row['case_id']} & {row['description']} & {row['top_prediction']} & {row['top_1']:.0f} " + eol)
    lines.extend([r"\bottomrule", r"\end{tabularx}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="outputs/paper2_cross_dataset/synthetic_stress")
    args = parser.parse_args()
    rows = run(args.output_dir)
    print(f"wrote {len(rows)} synthetic rows")


if __name__ == "__main__":
    main()
