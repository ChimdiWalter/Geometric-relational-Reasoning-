"""Run hybrid geometry-relation weight grid on frozen outputs."""

from __future__ import annotations

import argparse
import json
from itertools import product

from geom_diag_reasoning.analysis.hybrid_ablation import evaluate_hybrid_weights
from geom_diag_reasoning.analysis.summaries import summarize_methods, write_markdown_report
from geom_diag_reasoning.core.utils import ensure_dir, normalize_key, write_csv, write_json
from geom_diag_reasoning.data.adapters import load_frozen_cases
from geom_diag_reasoning.data.support_construction import SupportBuilderConfig, build_support_states
from geom_diag_reasoning.decision.hybrid_ranking import HybridWeights
from geom_diag_reasoning.relations.fuzzy_preorder import build_heuristic_relation_space
from geom_diag_reasoning.relations.region_builder import build_regions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-jsonl", default="data/data/ddxplus_subset_test_100_mixed_responses.jsonl")
    parser.add_argument("--output-dir", default="outputs/hybrid_grid")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--geometry-weights", nargs="+", type=float, default=[0.40, 0.50, 0.60])
    parser.add_argument("--region-weights", nargs="+", type=float, default=[0.22, 0.32, 0.42])
    parser.add_argument("--radii", nargs="+", type=float, default=[0.04, 0.08, 0.14])
    args = parser.parse_args()

    output = ensure_dir(args.output_dir)
    cases = load_frozen_cases(args.case_jsonl, limit=args.limit)
    rows = []
    for case in cases:
        states, _ = build_support_states(case, config=SupportBuilderConfig(max_hypotheses=8))
        if not states:
            continue
        labels = {key: label for state in states for key, label in state.labels.items()}
        for gold in case.gold_diagnoses:
            labels.setdefault(normalize_key(gold), gold)
        space = build_heuristic_relation_space(labels)
        regions = build_regions(space)
        for geometry, region, radius in product(args.geometry_weights, args.region_weights, args.radii):
            remaining = max(0.0, 1.0 - geometry - region)
            weights = HybridWeights(
                geometry=geometry,
                region=region,
                compatibility=remaining * 0.55,
                neighborhood=remaining * 0.45,
            )
            row = evaluate_hybrid_weights(case, states, space, regions, labels, weights=weights, neighborhood_radius=radius)
            row["method"] = f"hybrid_g{geometry:.2f}_r{region:.2f}_rad{radius:.2f}"
            rows.append(row)
    summary = summarize_methods(rows)
    write_csv(output / "hybrid_grid_by_case.csv", rows)
    write_csv(output / "hybrid_grid_summary.csv", summary)
    write_markdown_report(str(output / "hybrid_grid_report.md"), summary, title="Hybrid Weight Grid")
    manifest = {"output_dir": str(output), "n_rows": len(rows), "summary": str(output / "hybrid_grid_summary.csv")}
    write_json(output / "hybrid_grid_manifest.json", manifest)
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
