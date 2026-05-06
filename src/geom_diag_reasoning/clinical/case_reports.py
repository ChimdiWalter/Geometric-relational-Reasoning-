"""Clinician-readable case reports for geometric-relational reasoning."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def write_region_case_report(
    *,
    path: str | Path,
    metric_rows: list[dict[str, Any]],
    ranking_rows: list[dict[str, Any]],
    disagreement_rows: list[dict[str, Any]],
    method: str = "hybrid_geometry_relation_v2",
    limit: int = 12,
) -> None:
    """Write markdown cases where exact ranking and region recovery differ."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    candidates = [
        row
        for row in metric_rows
        if row.get("method") == method
        and float(row.get("top_5", 0.0) or 0.0) < 0.5
        and float(row.get("region_top_5", 0.0) or 0.0) > 0.5
    ]
    if not candidates:
        candidates = [row for row in metric_rows if row.get("method") == method]
    by_case_disagreement = {row.get("case_id"): row for row in disagreement_rows}
    lines = [
        "# Geometric-Relational Region Case Report",
        "",
        "Cases emphasize where exact singleton ranking and quotient-region recovery diverge.",
        "",
    ]
    for row in candidates[:limit]:
        case_id = str(row.get("case_id", ""))
        disagreement = by_case_disagreement.get(case_id, {})
        top_rows = [
            item
            for item in ranking_rows
            if item.get("case_id") == case_id and item.get("method") == method and int(float(item.get("rank", 0) or 0)) <= 5
        ]
        lines.extend(
            [
                f"## {case_id}",
                "",
                f"- method: {method}",
                f"- exact top-5: {row.get('top_5', '')}",
                f"- region top-5: {row.get('region_top_5', '')}",
                f"- exact MRR: {float(row.get('mrr', 0.0) or 0.0):.3f}",
                f"- region MRR: {float(row.get('region_mrr', 0.0) or 0.0):.3f}",
                f"- mean JS singleton: {float(row.get('mean_js_singleton', 0.0) or 0.0):.3f}",
                f"- mean JS region: {float(row.get('mean_js_region', 0.0) or 0.0):.3f}",
                f"- escalation: {disagreement.get('escalation', '')}",
                f"- reason: {disagreement.get('escalation_reason', '')}",
                "",
                "| rank | diagnosis | score |",
                "|---:|---|---:|",
            ]
        )
        for item in top_rows:
            lines.append(f"| {item.get('rank', '')} | {item.get('label', '')} | {float(item.get('score', 0.0) or 0.0):.3f} |")
        lines.append("")
    target.write_text("\n".join(lines), encoding="utf-8")

