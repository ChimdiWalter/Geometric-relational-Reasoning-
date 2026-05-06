#!/usr/bin/env python
"""Export Paper 2 v3 case studies."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from geom_diag_reasoning.analysis.paper2_v3 import export_case_studies_v3


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default="outputs/frozen_subset_100_v3")
    parser.add_argument("--case-jsonl", default="data/data/ddxplus_subset_test_100_mixed_responses.jsonl")
    parser.add_argument("--output-dir", default="outputs/paper2_case_studies_v3")
    parser.add_argument("--disagreement-csv", default="outputs/disagreement_suite_v3/case_disagreement.csv")
    parser.add_argument("--threshold-case-csv", default="outputs/paper2_threshold_sweep_v3/eq_0p82_ov_0p72/frozen_by_case.csv")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    result = export_case_studies_v3(
        run_dir=repo_root / args.run_dir,
        output_dir=repo_root / args.output_dir,
        case_jsonl=str(repo_root / args.case_jsonl),
        disagreement_csv=str(repo_root / args.disagreement_csv),
        threshold_case_csv=str(repo_root / args.threshold_case_csv),
        manuscript_table_path=repo_root / "manuscripts" / "assets" / "paper2_v3" / "tables" / "case_study_table.tex",
        manuscript_figure_path=repo_root / "manuscripts" / "assets" / "paper2_v3" / "figures" / "case_study_panel_figure.svg",
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
