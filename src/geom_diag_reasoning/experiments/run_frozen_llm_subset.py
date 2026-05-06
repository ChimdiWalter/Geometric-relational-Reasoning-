"""Run geometric-relational analysis on frozen Concerted Abduction LLM outputs."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from geom_diag_reasoning.analysis.plots import write_simple_bar_svg
from geom_diag_reasoning.analysis.summaries import summarize_methods, write_markdown_report
from geom_diag_reasoning.bridge.geometric_relational import disagreement_decomposition
from geom_diag_reasoning.core.types import CaseRecord, RelationSpace, SupportState
from geom_diag_reasoning.core.utils import ensure_dir, normalize_key, write_csv, write_json
from geom_diag_reasoning.data.adapters import load_concerted_relation_aware_metrics, load_frozen_cases
from geom_diag_reasoning.data.support_construction import SupportBuilderConfig, build_support_states
from geom_diag_reasoning.data.support_construction_v2 import SupportBuilderV2Config, build_support_states_v2
from geom_diag_reasoning.decision.escalation import escalation_summary
from geom_diag_reasoning.decision.hybrid_ranking import (
    divergence_penalized_region_scores,
    flagship_hybrid_scores,
    high_region_hybrid_scores,
)
from geom_diag_reasoning.decision.ranking import (
    flat_confidence_average,
    geometry_only_scores,
    quotient_region_scores,
    rank_scores,
)
from geom_diag_reasoning.evaluation.clinical_region_metrics import region_recovery_metrics
from geom_diag_reasoning.evaluation.exact_metrics import ranking_metrics
from geom_diag_reasoning.relations.fuzzy_preorder import build_heuristic_relation_space
from geom_diag_reasoning.relations.region_builder import RegionBuildConfig, RegionBuildResult, build_regions


def run(
    *,
    case_jsonl: str | Path,
    output_dir: str | Path,
    concerted_metrics_csv: str | Path | None = None,
    limit: int | None = None,
    equivalence_threshold: float = 0.86,
    overlap_threshold: float = 0.78,
    include_subsumption: bool = False,
    support_builder: str = "v1",
) -> dict[str, Any]:
    """Run frozen-output analysis with optional Concerted baseline rows."""
    output = ensure_dir(output_dir)
    cases = load_frozen_cases(case_jsonl, limit=limit)
    concerted = load_concerted_relation_aware_metrics(concerted_metrics_csv) if concerted_metrics_csv else {}
    metric_rows: list[dict[str, Any]] = []
    disagreement_rows: list[dict[str, Any]] = []
    ranking_rows: list[dict[str, Any]] = []
    support_diag_rows: list[dict[str, Any]] = []

    for case in cases:
        if support_builder == "v2":
            states, diagnostics = build_support_states_v2(case, config=SupportBuilderV2Config(max_hypotheses=8))
        else:
            states, diagnostics = build_support_states(case, config=SupportBuilderConfig(max_hypotheses=8))
        support_diag_rows.extend([asdict(diag) for diag in diagnostics])
        if not states:
            continue
        labels = _labels_for_case(case, states)
        space = build_heuristic_relation_space(labels)
        region_result = build_regions(
            space,
            config=RegionBuildConfig(
                equivalence_threshold=equivalence_threshold,
                symmetric_overlap_threshold=overlap_threshold,
                include_subsumption=include_subsumption,
            ),
        )
        rows, disagreements, rankings = _evaluate_case(case, states, space, region_result)
        metric_rows.extend(rows)
        disagreement_rows.extend(disagreements)
        ranking_rows.extend(rankings)
        if case.case_id in concerted:
            metric_rows.append({"case_id": case.case_id, "method": "current_relation_aware", **concerted[case.case_id]})

    summary = summarize_methods(metric_rows)
    write_csv(output / "frozen_by_case.csv", metric_rows)
    write_csv(output / "frozen_summary.csv", summary)
    write_csv(output / "frozen_disagreement.csv", disagreement_rows)
    write_csv(output / "frozen_rankings.csv", ranking_rows)
    write_csv(output / "support_diagnostics.csv", support_diag_rows)
    write_markdown_report(str(output / "frozen_report.md"), summary, title="Frozen Mixed-LLM Geometric-Relational Results")
    write_simple_bar_svg(output / "frozen_region_top5.svg", summary, metric="region_top_5")
    manifest = {
        "case_jsonl": str(case_jsonl),
        "concerted_metrics_csv": str(concerted_metrics_csv) if concerted_metrics_csv else "",
        "output_dir": str(output),
        "n_cases_loaded": len(cases),
        "n_metric_rows": len(metric_rows),
        "outputs": {
            "by_case": str(output / "frozen_by_case.csv"),
            "summary": str(output / "frozen_summary.csv"),
            "disagreement": str(output / "frozen_disagreement.csv"),
            "rankings": str(output / "frozen_rankings.csv"),
            "support_diagnostics": str(output / "support_diagnostics.csv"),
            "report": str(output / "frozen_report.md"),
        },
        "support_builder": support_builder,
    }
    write_json(output / "frozen_manifest.json", manifest)
    return manifest


def _evaluate_case(
    case: CaseRecord,
    states: list[SupportState],
    space: RelationSpace,
    region_result: RegionBuildResult,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    labels = _labels_for_case(case, states)
    labels.update(space.nodes)
    regions = region_result.regions
    mapping = region_result.node_to_region
    scores = {
        "flat_confidence_average": flat_confidence_average(states),
        "geometry_only": geometry_only_scores(states),
        "quotient_region_only": quotient_region_scores(states, mapping),
        "hybrid_geometry_relation": flagship_hybrid_scores(states, space, region_result),
        "hybrid_divergence_penalized_region": divergence_penalized_region_scores(states, region_result),
        "hybrid_geometry_relation_high_region": high_region_hybrid_scores(states, space, region_result),
    }
    rankings = {method: rank_scores(method_scores, labels) for method, method_scores in scores.items()}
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
    disagreement_rows = [
        {
            "case_id": case.case_id,
            **disagreement,
            **escalation_summary(disagreement, top_region_recovered=top_region),
            "num_states": len(states),
            "num_regions": len(regions),
            "num_region_merges": len(region_result.merge_records),
        }
    ]
    return metric_rows, disagreement_rows, ranking_rows


def _labels_for_case(case: CaseRecord, states: list[SupportState]) -> dict[str, str]:
    labels = {key: label for state in states for key, label in state.labels.items()}
    for label in case.gold_diagnoses:
        labels.setdefault(normalize_key(label), label)
    return labels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-jsonl", default="data/data/ddxplus_subset_test_100_mixed_responses.jsonl")
    parser.add_argument("--concerted-metrics-csv", default="data/outputs/ranking_failure_analysis_v5/per_case_method_metrics.csv")
    parser.add_argument("--output-dir", default="outputs/frozen_subset")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--equivalence-threshold", type=float, default=0.86)
    parser.add_argument("--overlap-threshold", type=float, default=0.78)
    parser.add_argument("--include-subsumption", action="store_true")
    parser.add_argument("--support-builder", choices=["v1", "v2"], default="v1")
    args = parser.parse_args()
    print(
        json.dumps(
            run(
                case_jsonl=args.case_jsonl,
                concerted_metrics_csv=args.concerted_metrics_csv,
                output_dir=args.output_dir,
                limit=args.limit,
                equivalence_threshold=args.equivalence_threshold,
                overlap_threshold=args.overlap_threshold,
                include_subsumption=args.include_subsumption,
                support_builder=args.support_builder,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
