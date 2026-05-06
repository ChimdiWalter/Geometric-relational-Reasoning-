"""Hyperparameter provenance and local sensitivity for Paper 2 v9."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from geom_diag_reasoning.core.utils import normalize_key, write_csv
from geom_diag_reasoning.data.adapters import load_frozen_cases
from geom_diag_reasoning.data.support_construction import SupportBuilderConfig, build_support_states
from geom_diag_reasoning.decision.hybrid_ranking import HybridWeights, weighted_hybrid_scores
from geom_diag_reasoning.decision.ranking import rank_scores
from geom_diag_reasoning.evaluation.exact_metrics import ranking_metrics
from geom_diag_reasoning.relations.fuzzy_preorder import build_heuristic_relation_space
from geom_diag_reasoning.relations.region_builder import RegionBuildConfig, build_regions

CONFIGS = {
    "flagship_fixed": HybridWeights(geometry=0.50, region=0.28, compatibility=0.12, neighborhood=0.10),
    "nearby_more_geometry": HybridWeights(geometry=0.56, region=0.22, compatibility=0.12, neighborhood=0.10),
    "nearby_more_region": HybridWeights(geometry=0.44, region=0.34, compatibility=0.12, neighborhood=0.10),
    "nearby_less_relation": HybridWeights(geometry=0.56, region=0.30, compatibility=0.07, neighborhood=0.07),
    "nearby_more_relation": HybridWeights(geometry=0.44, region=0.24, compatibility=0.17, neighborhood=0.15),
    "geometry_region_only": HybridWeights(geometry=0.58, region=0.42, compatibility=0.00, neighborhood=0.00),
    "relation_light": HybridWeights(geometry=0.62, region=0.24, compatibility=0.08, neighborhood=0.06),
}


def run(case_jsonl: str | Path, output_dir: str | Path) -> list[dict[str, Any]]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cases = load_frozen_cases(case_jsonl)
    by_case: list[dict[str, Any]] = []
    provenance = []
    for name, weights in CONFIGS.items():
        provenance.append({"config": name, **weights.__dict__, "provenance": "fixed v7/v9 sensitivity; not post-hoc selected on v9 test"})
    for case in cases:
        states, _ = build_support_states(case, config=SupportBuilderConfig(max_hypotheses=8))
        if not states:
            continue
        labels = {key: label for state in states for key, label in state.labels.items()}
        for gold in case.gold_diagnoses:
            labels.setdefault(normalize_key(gold), gold)
        space = build_heuristic_relation_space(labels)
        regions = build_regions(space, config=RegionBuildConfig(equivalence_threshold=0.86, symmetric_overlap_threshold=0.78))
        for name, weights in CONFIGS.items():
            scores = weighted_hybrid_scores(states, space, regions, weights=weights)
            by_case.append({"case_id": case.case_id, "config": name, **ranking_metrics(rank_scores(scores, labels), case.gold_diagnoses)})
    summary = summarize(by_case)
    write_csv(out / "hyperparameter_by_case.csv", by_case)
    write_csv(out / "hyperparameter_sensitivity_summary.csv", summary)
    write_csv(out / "hyperparameter_provenance.csv", provenance)
    write_latex(Path("manuscripts/assets/paper2_v9/tables/hyperparameter_provenance.tex"), summary)
    write_svg(Path("manuscripts/assets/paper2_v9/figures/hyperparameter_sensitivity.svg"), summary)
    Path("docs/paper2_hyperparameter_provenance_v9.md").write_text(report(summary, provenance), encoding="utf-8")
    return summary


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    configs = sorted({row["config"] for row in rows})
    out = []
    for config in configs:
        subset = [row for row in rows if row["config"] == config]
        out.append({"config": config, "n_cases": len(subset), "top_1": mean(r["top_1"] for r in subset), "top_3": mean(r["top_3"] for r in subset), "top_5": mean(r["top_5"] for r in subset), "mrr": mean(r["mrr"] for r in subset)})
    return sorted(out, key=lambda row: (-float(row["top_5"]), -float(row["mrr"])))


def mean(values) -> float:
    seq = list(values)
    return sum(float(v) for v in seq) / len(seq) if seq else 0.0


def write_latex(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    eol = "\\\\"
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule", "Configuration & Top-1 & Top-3 & Top-5 & MRR " + eol, r"\midrule"]
    for row in rows:
        name = str(row["config"]).replace("_", r"\_")
        lines.append(f"{name} & {float(row['top_1']):.3f} & {float(row['top_3']):.3f} & {float(row['top_5']):.3f} & {float(row['mrr']):.3f} " + eol)
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_svg(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    width, height = 760, 270
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">', '<rect width="100%" height="100%" fill="white"/>']
    maxv = max([float(r["top_5"]) for r in rows] + [0.36])
    for i, row in enumerate(rows):
        x = 35 + i * 100
        h = 160 * float(row["top_5"]) / maxv
        y = 215 - h
        color = "#1f6f78" if row["config"] == "flagship_fixed" else "#a6b8b6"
        parts.append(f'<rect x="{x}" y="{y:.1f}" width="62" height="{h:.1f}" fill="{color}"/>')
        parts.append(f'<text x="{x+31}" y="{y-5:.1f}" text-anchor="middle" font-size="11">{float(row["top_5"]):.3f}</text>')
        parts.append(f'<text x="{x+31}" y="235" text-anchor="middle" font-size="8">{row["config"].replace("nearby_", "")}</text>')
    parts.append('<text x="380" y="24" text-anchor="middle" font-size="15" font-weight="bold">Hybrid weight sensitivity: exact top-5</text></svg>')
    path.write_text("\n".join(parts), encoding="utf-8")


def report(summary: list[dict[str, Any]], provenance: list[dict[str, Any]]) -> str:
    flagship = next(row for row in summary if row["config"] == "flagship_fixed")
    lines = ["# Paper 2 v9 Hyperparameter Provenance", "", "The flagship weights are fixed from the prior Paper 2 development path and are not selected by searching the v9 500-case test results.", "", f"Flagship exact top-5 is {float(flagship['top_5']):.3f}. Nearby configurations range from {min(float(r['top_5']) for r in summary):.3f} to {max(float(r['top_5']) for r in summary):.3f}.", "", "| Config | Top-1 | Top-3 | Top-5 | MRR |", "|---|---:|---:|---:|---:|"]
    for row in summary:
        lines.append(f"| {row['config']} | {float(row['top_1']):.3f} | {float(row['top_3']):.3f} | {float(row['top_5']):.3f} | {float(row['mrr']):.3f} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-jsonl", default="data/data/ddxplus_subset_test_500_five_family_responses.jsonl")
    parser.add_argument("--output-dir", default="outputs/paper2_cross_dataset/hyperparameters")
    args = parser.parse_args()
    summary = run(args.case_jsonl, args.output_dir)
    print(f"wrote {len(summary)} hyperparameter rows")


if __name__ == "__main__":
    main()
