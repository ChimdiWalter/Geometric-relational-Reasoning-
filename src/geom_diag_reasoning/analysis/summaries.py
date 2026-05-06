"""Summary table helpers."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from geom_diag_reasoning.core.utils import mean, safe_float


def summarize_methods(rows: list[dict[str, Any]], *, method_key: str = "method") -> list[dict[str, Any]]:
    """Aggregate method-level metrics."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get(method_key, ""))].append(row)
    metrics = [
        "top_1",
        "top_3",
        "top_5",
        "mrr",
        "region_top_1",
        "region_top_3",
        "region_top_5",
        "region_mrr",
        "mean_js_singleton",
        "mean_js_region",
        "region_disagreement_drop",
        "relational_incompatibility",
    ]
    return [
        {
            "method": method,
            "n": len(method_rows),
            **{metric: mean(safe_float(row.get(metric)) for row in method_rows) for metric in metrics},
        }
        for method, method_rows in sorted(grouped.items())
    ]


def write_markdown_report(path: str, summary: list[dict[str, Any]], *, title: str) -> None:
    """Write a compact markdown summary report."""
    lines = [
        f"# {title}",
        "",
        "| method | n | top-1 | top-5 | MRR | region top-5 | mean JS | region JS |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        lines.append(
            "| {method} | {n} | {top_1:.3f} | {top_5:.3f} | {mrr:.3f} | {region_top_5:.3f} | {mean_js_singleton:.3f} | {mean_js_region:.3f} |".format(
                **row
            )
        )
    from pathlib import Path

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")

