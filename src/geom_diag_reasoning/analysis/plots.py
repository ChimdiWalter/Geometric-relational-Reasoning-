"""Dependency-free plot placeholders for paper-ready CSVs."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def write_simple_bar_svg(path: str | Path, rows: list[dict[str, Any]], *, metric: str, label_key: str = "method") -> None:
    """Write a tiny dependency-free SVG bar chart."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    width = 900
    bar_h = 26
    height = 60 + bar_h * max(1, len(rows))
    max_value = max([float(row.get(metric, 0.0) or 0.0) for row in rows] + [1e-9])
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">']
    lines.append('<rect width="100%" height="100%" fill="#fbfaf6"/>')
    lines.append(f'<text x="20" y="30" font-family="serif" font-size="18">{metric}</text>')
    for index, row in enumerate(rows):
        y = 50 + index * bar_h
        value = float(row.get(metric, 0.0) or 0.0)
        bar_w = int(520 * value / max_value) if max_value > 0 else 0
        label = str(row.get(label_key, ""))
        lines.append(f'<text x="20" y="{y + 16}" font-family="monospace" font-size="12">{label}</text>')
        lines.append(f'<rect x="280" y="{y}" width="{bar_w}" height="18" fill="#3f6f73"/>')
        lines.append(f'<text x="{290 + bar_w}" y="{y + 14}" font-family="monospace" font-size="12">{value:.3f}</text>')
    lines.append("</svg>")
    target.write_text("\n".join(lines), encoding="utf-8")

