#!/usr/bin/env python
"""Export the Paper 2 v3 method diagram."""

from __future__ import annotations

import json
from pathlib import Path

from geom_diag_reasoning.analysis.paper2_v3 import export_method_diagram
from geom_diag_reasoning.core.utils import ensure_dir


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    output_dir = ensure_dir(repo_root / "outputs" / "paper2_v3_assets")
    manuscript_dir = ensure_dir(repo_root / "manuscripts" / "assets" / "paper2_v3" / "figures")
    output_svg = export_method_diagram(output_svg=output_dir / "method_diagram.svg")
    manuscript_svg = export_method_diagram(output_svg=manuscript_dir / "method_diagram.svg")
    print(json.dumps({"output_svg": output_svg, "manuscript_svg": manuscript_svg}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
