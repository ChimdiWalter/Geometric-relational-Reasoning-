"""Export dependency-free SVG figures for Paper 2."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from geom_diag_reasoning.core.utils import ensure_dir, read_csv, safe_float, write_json


METHOD_LABELS = {
    "current_relation_aware": "Concerted baseline",
    "flat_confidence_average": "Flat confidence",
    "geometry_only": "Geometry only",
    "quotient_region_only": "Region only",
    "hybrid_geometry_relation": "Hybrid",
    "hybrid_geometry_relation_high_region": "Hybrid high-region",
}

METHOD_ORDER = [
    "current_relation_aware",
    "flat_confidence_average",
    "geometry_only",
    "quotient_region_only",
    "hybrid_geometry_relation",
    "hybrid_geometry_relation_high_region",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default="outputs/frozen_subset_100_v3")
    parser.add_argument("--paired-stats", default="")
    parser.add_argument("--threshold-sweep", default="outputs/threshold_sweep_v3/threshold_sweep_summary.csv")
    parser.add_argument("--hybrid-grid", default="outputs/hybrid_grid_v3/hybrid_grid_summary.csv")
    parser.add_argument("--disagreement-buckets", default="outputs/disagreement_suite_v3/disagreement_buckets.csv")
    parser.add_argument("--output-dir", default="")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    output_dir = ensure_dir(args.output_dir or run_dir / "paper2_assets" / "figures")
    paired_path = Path(args.paired_stats or run_dir / "paired_stats" / "paired_stats.csv")

    outputs: dict[str, str] = {}
    summary = order_methods(read_csv(run_dir / "frozen_summary.csv"))
    main_path = output_dir / "main_metrics.svg"
    write_grouped_metric_svg(main_path, summary, metrics=["top_1", "top_5", "mrr"], title="Main Exact-Recovery Metrics")
    outputs["main_metrics_svg"] = str(main_path)

    if paired_path.exists():
        paired_rows = read_csv(paired_path)
        paired_path_out = output_dir / "paired_top5_deltas.svg"
        write_paired_delta_svg(paired_path_out, paired_rows, metric="top_5", title="Hybrid Top-5 Paired Deltas")
        outputs["paired_top5_deltas_svg"] = str(paired_path_out)

    threshold_path = Path(args.threshold_sweep)
    if threshold_path.exists():
        threshold_out = output_dir / "threshold_sweep_region_top5.svg"
        write_threshold_svg(
            threshold_out,
            read_csv(threshold_path),
            method="hybrid_geometry_relation",
            title="Hybrid Threshold Sensitivity",
        )
        outputs["threshold_sweep_region_top5_svg"] = str(threshold_out)

    grid_path = Path(args.hybrid_grid)
    if grid_path.exists():
        grid_out = output_dir / "hybrid_grid_top5.svg"
        write_top_grid_svg(grid_out, read_csv(grid_path), title="Hybrid Weight Sensitivity")
        outputs["hybrid_grid_top5_svg"] = str(grid_out)

    bucket_path = Path(args.disagreement_buckets)
    if bucket_path.exists():
        bucket_out = output_dir / "disagreement_buckets.svg"
        write_simple_bar_svg(
            bucket_out,
            read_csv(bucket_path),
            value_key="count",
            label_key="bucket",
            title="Disagreement Buckets",
            color="#8b5a2b",
        )
        outputs["disagreement_buckets_svg"] = str(bucket_out)

    manifest = {"run_dir": str(run_dir), "output_dir": str(output_dir), "outputs": outputs}
    write_json(output_dir / "paper_figures_manifest.json", manifest)
    print_jsonish(manifest)


def order_methods(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    by_method = {row.get("method", ""): row for row in rows}
    return [by_method[method] for method in METHOD_ORDER if method in by_method]


def write_grouped_metric_svg(path: Path, rows: list[dict[str, str]], *, metrics: list[str], title: str) -> None:
    """Write a grouped bar chart for methods by metric."""
    width = 1080
    height = 110 + len(rows) * 52
    metric_colors = {"top_1": "#294c60", "top_5": "#3f6f73", "mrr": "#d58a42", "region_top_5": "#6f5d8f"}
    lines = svg_header(width, height, title)
    max_value = max([safe_float(row.get(metric)) for row in rows for metric in metrics] + [1e-9])
    for i, row in enumerate(rows):
        y = 70 + i * 52
        label = METHOD_LABELS.get(row.get("method", ""), row.get("method", ""))
        lines.append(text(20, y + 17, label, size=13, family="monospace"))
        for j, metric in enumerate(metrics):
            value = safe_float(row.get(metric))
            bar_width = int(430 * value / max_value) if max_value else 0
            x = 280 + j * 245
            lines.append(rect(x, y + j * 15, bar_width, 12, metric_colors.get(metric, "#3f6f73")))
            lines.append(text(x + bar_width + 6, y + j * 15 + 10, f"{metric}={value:.3f}", size=11))
    lines += legend(760, 28, [(metric, metric_colors.get(metric, "#3f6f73")) for metric in metrics])
    lines.append("</svg>")
    write_svg(path, lines)


def write_paired_delta_svg(path: Path, rows: list[dict[str, str]], *, metric: str, title: str) -> None:
    """Write paired delta bars with CI text labels."""
    filtered = [row for row in rows if row.get("baseline") == "hybrid_geometry_relation" and row.get("metric") == metric]
    filtered.sort(key=lambda row: safe_float(row.get("mean_delta")), reverse=True)
    width = 1000
    height = 90 + len(filtered) * 42
    lines = svg_header(width, height, title)
    max_abs = max([abs(safe_float(row.get("mean_delta"))) for row in filtered] + [0.01])
    zero_x = 420
    scale = 360 / max_abs
    lines.append(rect(zero_x, 55, 1, height - 70, "#333333"))
    for i, row in enumerate(filtered):
        y = 72 + i * 42
        comparator = METHOD_LABELS.get(row.get("comparator", ""), row.get("comparator", ""))
        delta = safe_float(row.get("mean_delta"))
        ci_low = safe_float(row.get("ci_low"))
        ci_high = safe_float(row.get("ci_high"))
        x = zero_x if delta >= 0 else zero_x + int(delta * scale)
        bar_w = max(1, abs(int(delta * scale)))
        color = "#3f6f73" if delta >= 0 else "#b15d4a"
        lines.append(text(20, y + 13, f"Hybrid vs {comparator}", size=12, family="monospace"))
        lines.append(rect(x, y, bar_w, 14, color))
        ci_text = f"delta={delta:+.3f}, CI [{ci_low:+.3f}, {ci_high:+.3f}]"
        lines.append(text(790, y + 12, ci_text, size=11))
    lines.append("</svg>")
    write_svg(path, lines)


def write_threshold_svg(path: Path, rows: list[dict[str, str]], *, method: str, title: str) -> None:
    """Write exact and region top-5 over threshold settings."""
    filtered = [row for row in rows if row.get("method") == method]
    filtered.sort(key=lambda row: (safe_float(row.get("overlap_threshold")), safe_float(row.get("equivalence_threshold"))))
    width = 1050
    height = 120 + len(filtered) * 32
    lines = svg_header(width, height, title)
    max_value = max([safe_float(row.get("region_top_5")) for row in filtered] + [0.01])
    for i, row in enumerate(filtered):
        y = 68 + i * 32
        label = f"eq={safe_float(row.get('equivalence_threshold')):.2f}, ov={safe_float(row.get('overlap_threshold')):.2f}"
        exact = safe_float(row.get("top_5"))
        region = safe_float(row.get("region_top_5"))
        lines.append(text(20, y + 13, label, size=11, family="monospace"))
        lines.append(rect(260, y, int(310 * exact / max_value), 11, "#294c60"))
        lines.append(rect(590, y, int(310 * region / max_value), 11, "#3f6f73"))
        lines.append(text(915, y + 10, f"exact={exact:.3f}, region={region:.3f}", size=11))
    lines += legend(260, 35, [("exact top-5", "#294c60"), ("region top-5", "#3f6f73")])
    lines.append("</svg>")
    write_svg(path, lines)


def write_top_grid_svg(path: Path, rows: list[dict[str, str]], *, title: str, limit: int = 12) -> None:
    sorted_rows = sorted(rows, key=lambda row: (safe_float(row.get("top_5")), safe_float(row.get("mrr"))), reverse=True)
    write_simple_bar_svg(path, sorted_rows[:limit], value_key="top_5", label_key="method", title=title, color="#3f6f73")


def write_simple_bar_svg(
    path: Path,
    rows: list[dict[str, str]],
    *,
    value_key: str,
    label_key: str,
    title: str,
    color: str,
) -> None:
    width = 1060
    height = 80 + len(rows) * 32
    lines = svg_header(width, height, title)
    max_value = max([safe_float(row.get(value_key)) for row in rows] + [1e-9])
    for i, row in enumerate(rows):
        y = 60 + i * 32
        label = str(row.get(label_key, ""))
        value = safe_float(row.get(value_key))
        bar_width = int(520 * value / max_value) if max_value else 0
        lines.append(text(20, y + 13, label[:48], size=11, family="monospace"))
        lines.append(rect(430, y, bar_width, 14, color))
        lines.append(text(960, y + 12, f"{value:.3f}", size=11))
    lines.append("</svg>")
    write_svg(path, lines)


def svg_header(width: int, height: int, title: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="#fbfaf6"/>',
        text(20, 30, title, size=19, family="serif"),
    ]


def legend(x: int, y: int, items: list[tuple[str, str]]) -> list[str]:
    lines = []
    for i, (label, color) in enumerate(items):
        item_x = x + i * 140
        lines.append(rect(item_x, y, 14, 14, color))
        lines.append(text(item_x + 20, y + 12, label, size=11))
    return lines


def rect(x: int, y: int, width: int, height: int, fill: str) -> str:
    return f'<rect x="{x}" y="{y}" width="{width}" height="{height}" fill="{fill}"/>'


def text(x: int, y: int, value: str, *, size: int = 12, family: str = "sans-serif") -> str:
    escaped = value.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return f'<text x="{x}" y="{y}" font-family="{family}" font-size="{size}" fill="#202020">{escaped}</text>'


def write_svg(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def print_jsonish(payload: dict[str, Any]) -> None:
    import json

    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

