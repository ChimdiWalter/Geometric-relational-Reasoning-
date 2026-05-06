"""Run paired statistical comparisons from a by-case metric CSV."""

from __future__ import annotations

import argparse
import json

from geom_diag_reasoning.analysis.paired_stats import compare_many
from geom_diag_reasoning.core.utils import ensure_dir, read_csv, write_csv, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", default="outputs/frozen_subset_100/frozen_by_case.csv")
    parser.add_argument("--output-dir", default="outputs/paired_stats")
    parser.add_argument("--baseline", default="hybrid_geometry_relation")
    parser.add_argument(
        "--comparators",
        nargs="+",
        default=["flat_confidence_average", "geometry_only", "quotient_region_only", "current_relation_aware"],
    )
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()

    output = ensure_dir(args.output_dir)
    rows = read_csv(args.input_csv)
    stats = compare_many(
        rows,
        baseline=args.baseline,
        comparators=args.comparators,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
    )
    write_csv(output / "paired_stats.csv", stats)
    manifest = {
        "input_csv": args.input_csv,
        "baseline": args.baseline,
        "comparators": args.comparators,
        "n_bootstrap": args.n_bootstrap,
        "output_csv": str(output / "paired_stats.csv"),
    }
    write_json(output / "paired_stats_manifest.json", manifest)
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

