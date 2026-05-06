"""Shared helpers for Paper 2 manuscript assets."""

from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Any, Iterable, Sequence
import csv
import shutil

from geom_diag_reasoning.core.utils import ensure_dir, write_json


PALETTE = {
    "hybrid": "#1f7a8c",
    "flat": "#d17a22",
    "geometry": "#4f7c4d",
    "region": "#7a5c99",
    "concerted": "#a84832",
    "exact_top_5": "#1f7a8c",
    "mrr": "#d17a22",
    "region_top_5": "#4f7c4d",
    "diffusion": "#a84832",
    "projection": "#7a5c99",
}


def read_csv_rows(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def to_float(value: Any, default: float = 0.0) -> float:
    try:
        if value in ("", None):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def format_rate(value: float) -> str:
    return f"{value:.3f}"


def format_delta(value: float) -> str:
    return f"{value:+.3f}"


def latex_escape(text: Any) -> str:
    raw = str(text)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    out = raw
    for source, target in replacements.items():
        out = out.replace(source, target)
    return out


def write_markdown_table(
    path: str | Path,
    rows: Sequence[dict[str, Any]],
    columns: Sequence[str],
    headers: dict[str, str] | None = None,
) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    header_map = headers or {}
    labels = [header_map.get(column, column) for column in columns]
    lines = [
        "| " + " | ".join(labels) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(column, "")) for column in columns) + " |")
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_latex_table(
    path: str | Path,
    rows: Sequence[dict[str, Any]],
    columns: Sequence[str],
    headers: dict[str, str] | None = None,
    caption: str = "",
    label: str = "",
) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    header_map = headers or {}
    numeric_columns = {column: _looks_numeric_column(rows, column) for column in columns}
    alignment = "".join("r" if numeric_columns[column] else "Y" for column in columns)
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\renewcommand{\arraystretch}{1.08}",
        rf"\begin{{tabularx}}{{\linewidth}}{{{alignment}}}",
        r"\toprule",
        " & ".join(latex_escape(header_map.get(column, column)) for column in columns) + r" \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(" & ".join(latex_escape(row.get(column, "")) for column in columns) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabularx}"])
    if caption:
        lines.append(rf"\caption{{{latex_escape(caption)}}}")
    if label:
        lines.append(rf"\label{{{label}}}")
    lines.append(r"\end{table}")
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")


def copy_asset(path: str | Path, destination_dir: str | Path) -> Path:
    source = Path(path)
    target_dir = ensure_dir(destination_dir)
    target = target_dir / source.name
    if source.resolve() == target.resolve():
        return target
    shutil.copyfile(source, target)
    return target


def write_grouped_bar_svg(
    path: str | Path,
    *,
    title: str,
    subtitle: str,
    categories: Sequence[str],
    series: Sequence[dict[str, Any]],
    y_max: float | None = None,
) -> None:
    width = 1080
    height = 620
    left = 92
    right = 40
    top = 90
    bottom = 136
    chart_w = width - left - right
    chart_h = height - top - bottom
    values = [to_float(item["value"]) for group in series for item in group["values"]]
    max_value = y_max if y_max is not None else max(0.05, max(values, default=0.0) * 1.15)
    group_w = chart_w / max(1, len(categories))
    usable_group_w = group_w * 0.72
    gap = 6
    bar_w = (usable_group_w - gap * (len(series) - 1)) / max(1, len(series))

    body: list[str] = []
    body.extend(_background(width, height))
    body.extend(_title(title, subtitle, left))
    body.extend(_y_axis(left, top, chart_w, chart_h, max_value))

    for category_index, category in enumerate(categories):
        x0 = left + category_index * group_w + group_w * 0.14
        for series_index, group in enumerate(series):
            value = to_float(group["values"][category_index]["value"])
            bar_h = 0 if max_value <= 0 else value / max_value * chart_h
            x = x0 + series_index * (bar_w + gap)
            y = top + chart_h - bar_h
            body.append(_rect(x, y, bar_w, bar_h, str(group["color"])))
            body.append(_text(x + bar_w / 2, y - 8, format_rate(value), size=12, anchor="middle"))
        body.append(_text(left + category_index * group_w + group_w / 2, top + chart_h + 34, category, size=13, anchor="middle", weight="700"))

    legend_x = left
    legend_y = height - 58
    for group in series:
        body.append(_rect(legend_x, legend_y - 10, 16, 16, str(group["color"])))
        body.append(_text(legend_x + 24, legend_y + 2, str(group["label"]), size=13))
        legend_x += max(170, 12 * len(str(group["label"])))

    _write_svg(path, width, height, body)


def write_interval_svg(
    path: str | Path,
    *,
    title: str,
    subtitle: str,
    rows: Sequence[dict[str, Any]],
    label_key: str,
    value_key: str,
    low_key: str,
    high_key: str,
) -> None:
    width = 1040
    height = 120 + len(rows) * 64
    left = 280
    right = 40
    top = 88
    bottom = 50
    chart_w = width - left - right
    min_value = min([to_float(row[low_key]) for row in rows] + [0.0]) if rows else -0.05
    max_value = max([to_float(row[high_key]) for row in rows] + [0.05]) if rows else 0.05
    span = max(0.02, max_value - min_value)
    min_value -= span * 0.08
    max_value += span * 0.08
    span = max_value - min_value

    body: list[str] = []
    body.extend(_background(width, height))
    body.extend(_title(title, subtitle, 40))

    zero_x = left + (0.0 - min_value) / span * chart_w
    body.append(_line(zero_x, top, zero_x, height - bottom, "#8d9aa3", 1.5, dash="6 5"))
    for index in range(6):
        value = min_value + span * index / 5
        x = left + (value - min_value) / span * chart_w
        body.append(_line(x, top, x, height - bottom, "#e6ecef", 1.0))
        body.append(_text(x, height - 20, format_delta(value), size=11, anchor="middle", fill="#52616b"))

    for row_index, row in enumerate(rows):
        y = top + row_index * 64 + 18
        low = to_float(row[low_key])
        high = to_float(row[high_key])
        value = to_float(row[value_key])
        x_low = left + (low - min_value) / span * chart_w
        x_high = left + (high - min_value) / span * chart_w
        x_value = left + (value - min_value) / span * chart_w
        body.append(_text(24, y + 5, str(row[label_key]), size=13))
        body.append(_line(x_low, y, x_high, y, "#1f7a8c", 3.0))
        body.append(_line(x_low, y - 8, x_low, y + 8, "#1f7a8c", 2.0))
        body.append(_line(x_high, y - 8, x_high, y + 8, "#1f7a8c", 2.0))
        body.append(_circle(x_value, y, 5, "#d17a22"))
        body.append(_text(x_high + 8, y + 5, format_delta(value), size=12))

    _write_svg(path, width, height, body)


def write_line_svg(
    path: str | Path,
    *,
    title: str,
    subtitle: str,
    x_values: Sequence[float],
    series: Sequence[dict[str, Any]],
    x_label: str,
    y_label: str,
    y_max: float | None = None,
) -> None:
    width = 1040
    height = 620
    left = 92
    right = 40
    top = 90
    bottom = 100
    chart_w = width - left - right
    chart_h = height - top - bottom
    max_y = y_max if y_max is not None else max(
        0.05,
        max((to_float(value) for group in series for value in group["values"]), default=0.0) * 1.12,
    )
    x_min = min(x_values) if x_values else 0.0
    x_max = max(x_values) if x_values else 1.0
    x_span = max(1e-9, x_max - x_min)

    body: list[str] = []
    body.extend(_background(width, height))
    body.extend(_title(title, subtitle, left))
    body.extend(_y_axis(left, top, chart_w, chart_h, max_y))
    body.append(_text(left + chart_w / 2, height - 18, x_label, size=13, anchor="middle", fill="#52616b"))
    body.append(_text(26, top + chart_h / 2, y_label, size=13, fill="#52616b"))

    for x in x_values:
        px = left + (x - x_min) / x_span * chart_w
        body.append(_line(px, top, px, top + chart_h, "#edf2f4", 1.0))
        body.append(_text(px, top + chart_h + 28, f"{x:.2f}", size=11, anchor="middle", fill="#52616b"))

    legend_x = left
    legend_y = height - 58
    for group in series:
        color = str(group["color"])
        points: list[tuple[float, float]] = []
        for x, value in zip(x_values, group["values"], strict=True):
            px = left + (x - x_min) / x_span * chart_w
            py = top + chart_h - (to_float(value) / max_y * chart_h)
            points.append((px, py))
        body.append(_polyline(" ".join(f"{x:.2f},{y:.2f}" for x, y in points), color, 3.0))
        for px, py in points:
            body.append(_circle(px, py, 4, color))
        body.append(_rect(legend_x, legend_y - 10, 16, 16, color))
        body.append(_text(legend_x + 24, legend_y + 2, str(group["label"]), size=13))
        legend_x += max(180, 12 * len(str(group["label"])))

    _write_svg(path, width, height, body)


def write_manifest(path: str | Path, payload: dict[str, Any]) -> None:
    write_json(path, payload)


def _looks_numeric_column(rows: Sequence[dict[str, Any]], column: str) -> bool:
    values = [str(row.get(column, "")).strip() for row in rows if str(row.get(column, "")).strip()]
    if not values:
        return False
    for value in values:
        try:
            float(value)
        except ValueError:
            return False
    return True


def _background(width: int, height: int) -> list[str]:
    return [
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#f7f6f2" />',
        f'<rect x="16" y="16" width="{width - 32}" height="{height - 32}" rx="20" fill="#ffffff" stroke="#dfe6ea" stroke-width="1.2" />',
    ]


def _title(title: str, subtitle: str, left: float) -> list[str]:
    return [
        _text(left, 40, title, size=24, weight="700"),
        _text(left, 64, subtitle, size=13, fill="#52616b"),
    ]


def _y_axis(left: float, top: float, chart_w: float, chart_h: float, max_value: float) -> list[str]:
    body: list[str] = []
    ticks = 5
    for index in range(ticks + 1):
        value = max_value * index / ticks
        y = top + chart_h - chart_h * index / ticks
        body.append(_line(left, y, left + chart_w, y, "#e6ecef", 1.0))
        body.append(_text(left - 10, y + 4, format_rate(value), size=11, anchor="end", fill="#52616b"))
    return body


def _write_svg(path: str | Path, width: int, height: int, body: Iterable[str]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        *body,
        "</svg>",
    ]) + "\n", encoding="utf-8")


def _rect(x: float, y: float, width: float, height: float, fill: str) -> str:
    return f'<rect x="{x:.2f}" y="{y:.2f}" width="{max(0.0, width):.2f}" height="{max(0.0, height):.2f}" rx="4" fill="{escape(fill)}" />'


def _line(x1: float, y1: float, x2: float, y2: float, stroke: str, stroke_width: float, dash: str | None = None) -> str:
    dash_attr = f' stroke-dasharray="{escape(dash)}"' if dash else ""
    return (
        f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
        f'stroke="{escape(stroke)}" stroke-width="{stroke_width:.2f}"{dash_attr} />'
    )


def _circle(x: float, y: float, radius: float, fill: str) -> str:
    return f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius:.2f}" fill="{escape(fill)}" />'


def _polyline(points: str, stroke: str, stroke_width: float) -> str:
    return (
        f'<polyline points="{escape(points)}" fill="none" stroke="{escape(stroke)}" '
        f'stroke-width="{stroke_width:.2f}" stroke-linecap="round" stroke-linejoin="round" />'
    )


def _text(
    x: float,
    y: float,
    text: Any,
    *,
    size: int = 14,
    anchor: str = "start",
    fill: str = "#1f2933",
    weight: str = "400",
) -> str:
    return (
        f'<text x="{x:.2f}" y="{y:.2f}" font-family="Arial, Helvetica, sans-serif" '
        f'font-size="{size}" font-weight="{escape(weight)}" text-anchor="{escape(anchor)}" '
        f'fill="{escape(fill)}">{escape(str(text))}</text>'
    )
