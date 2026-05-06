"""Run geometric-relational disagreement decomposition suite."""

from __future__ import annotations

import argparse
import json

from geom_diag_reasoning.analysis.disagreement import case_disagreement_summary, disagreement_bucket, pairwise_divergence_matrix
from geom_diag_reasoning.core.utils import ensure_dir, write_csv, write_json
from geom_diag_reasoning.data.adapters import load_frozen_cases
from geom_diag_reasoning.data.support_construction import SupportBuilderConfig, build_support_states
from geom_diag_reasoning.decision.escalation import escalation_summary
from geom_diag_reasoning.relations.fuzzy_preorder import build_heuristic_relation_space
from geom_diag_reasoning.relations.region_builder import build_regions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-jsonl", default="data/data/ddxplus_subset_test_100_mixed_responses.jsonl")
    parser.add_argument("--output-dir", default="outputs/disagreement_suite")
    parser.add_argument("--limit", type=int, default=100)
    args = parser.parse_args()

    output = ensure_dir(args.output_dir)
    case_rows = []
    pair_rows = []
    for case in load_frozen_cases(args.case_jsonl, limit=args.limit):
        states, _ = build_support_states(case, config=SupportBuilderConfig(max_hypotheses=8))
        if not states:
            continue
        labels = {key: label for state in states for key, label in state.labels.items()}
        space = build_heuristic_relation_space(labels)
        regions = build_regions(space)
        summary = case_disagreement_summary(states, space, regions)
        bucket = disagreement_bucket(summary)
        case_rows.append({"case_id": case.case_id, **summary, "disagreement_bucket": bucket, **escalation_summary(summary)})
        for row in pairwise_divergence_matrix(states, regions):
            pair_rows.append({"case_id": case.case_id, **row})
    write_csv(output / "case_disagreement.csv", case_rows)
    write_csv(output / "pairwise_divergence.csv", pair_rows)
    bucket_rows = _bucket_counts(case_rows)
    write_csv(output / "disagreement_buckets.csv", bucket_rows)
    manifest = {
        "output_dir": str(output),
        "case_rows": len(case_rows),
        "pair_rows": len(pair_rows),
        "outputs": {
            "case_disagreement": str(output / "case_disagreement.csv"),
            "pairwise_divergence": str(output / "pairwise_divergence.csv"),
            "buckets": str(output / "disagreement_buckets.csv"),
        },
    }
    write_json(output / "disagreement_manifest.json", manifest)
    print(json.dumps(manifest, indent=2, sort_keys=True))


def _bucket_counts(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    counts: dict[str, int] = {}
    for row in rows:
        bucket = str(row.get("disagreement_bucket", ""))
        counts[bucket] = counts.get(bucket, 0) + 1
    return [{"bucket": key, "count": value} for key, value in sorted(counts.items())]


if __name__ == "__main__":
    main()

