#!/usr/bin/env python
"""Run the Paper 2 v3 reviewer-facing ablation suite."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from geom_diag_reasoning.analysis.paper2_v3 import run_ablation_suite_v3


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default="outputs/frozen_subset_100_v3")
    parser.add_argument("--output-dir", default="outputs/paper2_ablation_v3")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    result = run_ablation_suite_v3(
        run_dir=repo_root / args.run_dir,
        output_dir=repo_root / args.output_dir,
        manuscript_table_path=repo_root / "manuscripts" / "assets" / "paper2_v3" / "tables" / "ablation_table.tex",
        manuscript_figure_path=repo_root / "manuscripts" / "assets" / "paper2_v3" / "figures" / "ablation_barplot.svg",
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
