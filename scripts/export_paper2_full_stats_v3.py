#!/usr/bin/env python
"""Export full Paper 2 v3 paired statistics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from geom_diag_reasoning.analysis.paper2_v3 import export_full_stats_v3


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default="outputs/frozen_subset_100_v3")
    parser.add_argument("--output-dir", default="outputs/paper2_full_stats_v3")
    parser.add_argument("--ablation-dir", default="outputs/paper2_ablation_v3")
    parser.add_argument("--threshold-dir", default="outputs/paper2_threshold_sweep_v3")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    result = export_full_stats_v3(
        run_dir=repo_root / args.run_dir,
        output_dir=repo_root / args.output_dir,
        ablation_dir=repo_root / args.ablation_dir,
        threshold_dir=repo_root / args.threshold_dir,
        manuscript_table_path=repo_root / "manuscripts" / "assets" / "paper2_v3" / "tables" / "full_stats_table.tex",
        doc_path=repo_root / "docs" / "paper2_stats_interpretation_v3.md",
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
