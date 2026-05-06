"""Run quotient-region threshold sweep on frozen LLM outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from geom_diag_reasoning.core.utils import ensure_dir, read_csv, write_csv, write_json
from geom_diag_reasoning.experiments.run_frozen_llm_subset import run as run_frozen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-jsonl", default="data/data/ddxplus_subset_test_100_mixed_responses.jsonl")
    parser.add_argument("--concerted-metrics-csv", default="data/outputs/ranking_failure_analysis_v5/per_case_method_metrics.csv")
    parser.add_argument("--output-dir", default="outputs/threshold_sweep")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--equivalence-thresholds", nargs="+", type=float, default=[0.82, 0.86, 0.90])
    parser.add_argument("--overlap-thresholds", nargs="+", type=float, default=[0.72, 0.78, 0.84])
    args = parser.parse_args()

    output = ensure_dir(args.output_dir)
    rows = []
    manifests = []
    for eq in args.equivalence_thresholds:
        for overlap in args.overlap_thresholds:
            run_dir = output / f"eq_{eq:.2f}_ov_{overlap:.2f}".replace(".", "p")
            manifest = run_frozen(
                case_jsonl=args.case_jsonl,
                concerted_metrics_csv=args.concerted_metrics_csv,
                output_dir=run_dir,
                limit=args.limit,
                equivalence_threshold=eq,
                overlap_threshold=overlap,
            )
            manifests.append(manifest)
            for row in read_csv(Path(manifest["outputs"]["summary"])):
                row["equivalence_threshold"] = eq
                row["overlap_threshold"] = overlap
                rows.append(row)
    write_csv(output / "threshold_sweep_summary.csv", rows)
    write_json(output / "threshold_sweep_manifest.json", {"runs": manifests, "output_csv": str(output / "threshold_sweep_summary.csv")})
    print(json.dumps({"output_csv": str(output / "threshold_sweep_summary.csv"), "runs": len(manifests)}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

