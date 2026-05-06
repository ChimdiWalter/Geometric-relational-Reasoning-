#!/usr/bin/env python
"""Export Paper 2 v4 figure assets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-dir", default="manuscripts/assets/paper2_v4")
    parser.add_argument("--output-dir", default="outputs/paper2_v4_assets")
    args = parser.parse_args()

    repo = Path(__file__).resolve().parents[1]
    asset_dir = repo / args.asset_dir
    output_dir = repo / args.output_dir
    asset_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    method_diagram = asset_dir / "method_diagram.svg"
    write_method_diagram(method_diagram)
    manifest = {
        "note": "Paper 2 v4 figure exports. The method diagram is standalone and geometry-first.",
        "exports": {"method_diagram": str(method_diagram)},
    }
    (output_dir / "figure_exports_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, sort_keys=True))


def write_method_diagram(path: Path) -> None:
    width = 1280
    height = 760
    boxes = [
        (430, 70, 420, 66, "#f3efe4", "#9a7b42", "Multi-LLM diagnostic responses", "Free-text differentials from diverse model families"),
        (430, 170, 420, 66, "#dff2f6", "#1f7a8c", "Model-induced support states", "Case-specific simplex states over diagnosis candidates"),
        (160, 300, 360, 76, "#dff2f6", "#1f7a8c", "Information geometry", "Barycenters, divergence summaries, consensus"),
        (760, 300, 360, 76, "#f4ead7", "#a36f1f", "Enriched relation space", "Equivalence, overlap, subsumption, contradiction"),
        (760, 420, 360, 76, "#f4ead7", "#a36f1f", "Quotient diagnostic regions", "Region objects for coherence and sensitivity analysis"),
        (430, 560, 420, 76, "#e2efe3", "#4f7c4d", "hybrid_geometry_relation", "Geometry-dominant ranking with local relation support"),
        (430, 660, 420, 66, "#efe4f7", "#7a5c99", "Paper-facing outputs", "Exact top-5, region recovery, disagreement decomposition"),
    ]
    arrows = [
        (640, 136, 640, 170),
        (640, 236, 340, 300),
        (640, 236, 940, 300),
        (940, 376, 940, 420),
        (340, 376, 560, 560),
        (940, 496, 720, 560),
        (640, 636, 640, 660),
    ]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<defs>",
        '<marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="#52616b"/></marker>',
        "</defs>",
        "<style>",
        "text { font-family: Helvetica, Arial, sans-serif; fill: #1f2930; }",
        ".title { font-size: 27px; font-weight: 700; }",
        ".subtitle { font-size: 14px; fill: #52616b; }",
        ".label { font-size: 17px; font-weight: 700; }",
        ".detail { font-size: 13px; fill: #344045; }",
        ".box { rx: 10; ry: 10; stroke-width: 2; }",
        ".arrow { stroke: #52616b; stroke-width: 2.4; fill: none; marker-end: url(#arrow); }",
        "</style>",
        '<rect width="100%" height="100%" fill="#fbfaf6"/>',
        '<text class="title" x="42" y="42">Geometric-Relational Diagnosis Space</text>',
        '<text class="subtitle" x="42" y="66">Support-state geometry and semantic relation structure meet in a single diagnostic ranking layer.</text>',
    ]
    for x1, y1, x2, y2 in arrows:
        parts.append(f'<path class="arrow" d="M {x1} {y1} L {x2} {y2}"/>')
    for x, y, w, h, fill, stroke, label, detail in boxes:
        parts.append(f'<rect class="box" x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" stroke="{stroke}"/>')
        parts.append(f'<text class="label" x="{x + 18}" y="{y + 29}">{svg_escape(label)}</text>')
        parts.append(f'<text class="detail" x="{x + 18}" y="{y + 52}">{svg_escape(detail)}</text>')
    parts.extend(
        [
            '<rect x="42" y="690" width="16" height="16" fill="#dff2f6" stroke="#1f7a8c"/>',
            '<text class="detail" x="66" y="703">Geometry path</text>',
            '<rect x="192" y="690" width="16" height="16" fill="#f4ead7" stroke="#a36f1f"/>',
            '<text class="detail" x="216" y="703">Relation path</text>',
            '<rect x="338" y="690" width="16" height="16" fill="#e2efe3" stroke="#4f7c4d"/>',
            '<text class="detail" x="362" y="703">Hybrid ranker</text>',
            "</svg>",
        ]
    )
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def svg_escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


if __name__ == "__main__":
    main()
