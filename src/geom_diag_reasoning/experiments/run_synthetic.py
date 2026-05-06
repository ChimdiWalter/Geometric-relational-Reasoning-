"""Run synthetic geometric-relational diagnosis experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from geom_diag_reasoning.analysis.plots import write_simple_bar_svg
from geom_diag_reasoning.analysis.summaries import summarize_methods, write_markdown_report
from geom_diag_reasoning.bridge.geometric_relational import disagreement_decomposition
from geom_diag_reasoning.core.types import CaseRecord, RelationSpace, SupportState
from geom_diag_reasoning.core.utils import ensure_dir, write_csv, write_json
from geom_diag_reasoning.data.synthetic_generators import synthetic_cases
from geom_diag_reasoning.decision.escalation import escalation_summary
from geom_diag_reasoning.decision.hybrid_ranking import HybridWeights, weighted_hybrid_scores
from geom_diag_reasoning.decision.ranking import all_rankings, rank_scores
from geom_diag_reasoning.evaluation.clinical_region_metrics import region_recovery_metrics
from geom_diag_reasoning.evaluation.exact_metrics import ranking_metrics
from geom_diag_reasoning.relations.region_builder import build_regions


def run(output_dir: str | Path) -> dict[str, Any]:
    """Run all synthetic scenarios."""
    output = ensure_dir(output_dir)
    metric_rows: list[dict[str, Any]] = []
    disagreement_rows: list[dict[str, Any]] = []
    ranking_rows: list[dict[str, Any]] = []

    for case, states, space in synthetic_cases():
        rows, disagreements, rankings = _evaluate_case(case, states, space)
        metric_rows.extend(rows)
        disagreement_rows.extend(disagreements)
        ranking_rows.extend(rankings)

    summary = summarize_methods(metric_rows)
    write_csv(output / "synthetic_by_case.csv", metric_rows)
    write_csv(output / "synthetic_summary.csv", summary)
    write_csv(output / "synthetic_disagreement.csv", disagreement_rows)
    write_csv(output / "synthetic_rankings.csv", ranking_rows)
    write_markdown_report(str(output / "synthetic_report.md"), summary, title="Synthetic Geometric-Relational Results")
    write_simple_bar_svg(output / "synthetic_region_top5.svg", summary, metric="region_top_5")
    manifest = {
        "output_dir": str(output),
        "n_cases": len(synthetic_cases()),
        "outputs": {
            "by_case": str(output / "synthetic_by_case.csv"),
            "summary": str(output / "synthetic_summary.csv"),
            "disagreement": str(output / "synthetic_disagreement.csv"),
            "rankings": str(output / "synthetic_rankings.csv"),
            "report": str(output / "synthetic_report.md"),
        },
    }
    write_json(output / "synthetic_manifest.json", manifest)
    return manifest


def _evaluate_case(
    case: CaseRecord,
    states: list[SupportState],
    space: RelationSpace,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    labels = {key: label for state in states for key, label in state.labels.items()}
    labels.update(space.nodes)
    region_result = build_regions(space)
    regions, mapping = region_result.regions, region_result.node_to_region
    rankings = all_rankings(states, space, mapping, labels)
    rankings["hybrid_geometry_relation_v2"] = rank_scores(
        weighted_hybrid_scores(states, space, region_result, weights=HybridWeights()),
        labels,
    )
    disagreement = disagreement_decomposition(states, space, mapping)
    metric_rows = []
    ranking_rows = []
    top_region = False
    for method, ranking in rankings.items():
        exact = ranking_metrics(ranking, case.gold_diagnoses)
        region = region_recovery_metrics(ranking, case.gold_diagnoses, mapping, regions)
        top_region = top_region or bool(region["region_top_1"])
        metric_rows.append({"case_id": case.case_id, "method": method, **exact, **region, **disagreement})
        for row in ranking[:8]:
            ranking_rows.append({"case_id": case.case_id, "method": method, **row})
    escalation = escalation_summary(disagreement, top_region_recovered=top_region)
    disagreement_rows = [{"case_id": case.case_id, **disagreement, **escalation, "num_regions": len(regions)}]
    return metric_rows, disagreement_rows, ranking_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="outputs/synthetic")
    args = parser.parse_args()
    print(json.dumps(run(args.output_dir), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
