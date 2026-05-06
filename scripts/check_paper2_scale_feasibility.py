#!/usr/bin/env python
"""Check Paper 2 larger-run feasibility from local artifacts."""

from __future__ import annotations

import json
from pathlib import Path

from geom_diag_reasoning.analysis.paper2_v3 import write_confirmation_configs, write_larger_confirmation_plan, write_scale_feasibility_report


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    result = write_scale_feasibility_report(repo_root=repo_root, output_dir=repo_root / "outputs" / "paper2_scale_feasibility")
    configs = write_confirmation_configs(repo_root)
    plan = write_larger_confirmation_plan(repo_root=repo_root, output_path=repo_root / "docs" / "paper2_larger_confirmation_plan.md")
    print(json.dumps({**result, **configs, "plan_md": plan}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
