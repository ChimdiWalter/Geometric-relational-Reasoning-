#!/usr/bin/env python
"""Export detailed Paper 2 v4 case panels."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from geom_diag_reasoning.analysis.paper2_assets import latex_escape


METHODS = [
    ("flat_confidence_average", "Flat confidence"),
    ("geometry_only", "Geometry only"),
    ("hybrid_geometry_relation", r"\texttt{hybrid\_geometry\_relation}"),
]

CASE_SELECTION = [
    ("exact_miss_region_hit", "Exact miss / region hit"),
    ("hybrid_beats_flat", "Hybrid beats flat confidence"),
    ("hybrid_beats_geometry", "Hybrid beats geometry-only"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-study-csv", default="outputs/paper2_case_studies_v3/case_study_table.csv")
    parser.add_argument("--by-case-csv", default="outputs/frozen_subset_100_v3/frozen_by_case.csv")
    parser.add_argument("--rankings-csv", default="outputs/frozen_subset_100_v3/frozen_rankings.csv")
    parser.add_argument("--threshold-by-case-csv", default="outputs/paper2_threshold_sweep_v3/eq_0p82_ov_0p72/frozen_by_case.csv")
    parser.add_argument("--output-dir", default="outputs/paper2_case_panels_v4")
    parser.add_argument("--asset-dir", default="manuscripts/assets/paper2_v4")
    args = parser.parse_args()

    repo = Path(__file__).resolve().parents[1]
    output_dir = repo / args.output_dir
    asset_dir = repo / args.asset_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    asset_dir.mkdir(parents=True, exist_ok=True)

    case_rows = read_csv(repo / args.case_study_csv)
    metrics = read_csv(repo / args.by_case_csv)
    threshold_metrics = read_csv(repo / args.threshold_by_case_csv)
    rankings = read_csv(repo / args.rankings_csv)

    metrics_by_case_method = index_metrics(metrics)
    threshold_by_case_method = index_metrics(threshold_metrics)
    rankings_by_case_method = index_rankings(rankings)

    selected = select_cases(case_rows)
    exports: dict[str, str] = {}
    markdown_rows: list[dict[str, str]] = []
    for index, (category, title, case_row) in enumerate(selected, start=1):
        case_id = case_row["case_id"]
        context = {
            "category": category,
            "title": title,
            "case": case_row,
            "metrics": metrics_by_case_method[case_id],
            "threshold_metrics": threshold_by_case_method.get(case_id, {}),
            "rankings": rankings_by_case_method[case_id],
        }
        tex_path = asset_dir / f"case_panel_{index}.tex"
        md_path = output_dir / f"case_panel_{index}_{category}_{case_id}.md"
        tex_path.write_text(render_case_panel_tex(context, index), encoding="utf-8")
        md_path.write_text(render_case_panel_md(context), encoding="utf-8")
        exports[f"case_panel_{index}"] = str(tex_path)
        markdown_rows.append(
            {
                "panel": str(index),
                "case_id": case_id,
                "category": category,
                "gold_label": case_row.get("gold_label", ""),
                "tex_path": str(tex_path),
                "md_path": str(md_path),
            }
        )

    write_csv(output_dir / "case_panel_index.csv", markdown_rows)
    manifest = {
        "note": "Case panels use case IDs and diagnostic labels only; patient vignettes are intentionally excluded.",
        "exports": exports,
        "index_csv": str(output_dir / "case_panel_index.csv"),
    }
    (output_dir / "case_panel_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, sort_keys=True))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def index_metrics(rows: list[dict[str, str]]) -> dict[str, dict[str, dict[str, str]]]:
    out: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
    for row in rows:
        out[row.get("case_id", "")][row.get("method", "")] = row
    return out


def index_rankings(rows: list[dict[str, str]]) -> dict[str, dict[str, list[dict[str, str]]]]:
    out: dict[str, dict[str, list[dict[str, str]]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        out[row.get("case_id", "")][row.get("method", "")].append(row)
    for by_method in out.values():
        for method_rows in by_method.values():
            method_rows.sort(key=lambda row: int(float(row.get("rank", "999"))))
    return out


def select_cases(rows: list[dict[str, str]]) -> list[tuple[str, str, dict[str, str]]]:
    by_category = {row.get("category", ""): row for row in rows}
    selected = []
    for category, title in CASE_SELECTION:
        if category in by_category:
            selected.append((category, title, by_category[category]))
    return selected


def render_case_panel_tex(context: dict[str, Any], panel_number: int) -> str:
    case = context["case"]
    case_id = case.get("case_id", "")
    rows = []
    for method, label in METHODS:
        metric = context["metrics"].get(method, {})
        rows.append(
            {
                "Method": label,
                "Top predictions": latex_escape(predictions(context["rankings"].get(method, []), limit=3)),
                "Exact": hit(metric.get("top_5")),
                "Region": hit(metric.get("region_top_5")),
                "MRR": rate(metric.get("mrr")),
            }
        )
    threshold = context["threshold_metrics"].get("hybrid_geometry_relation", {})
    explanation = interpretation(context)
    if context["category"] == "exact_miss_region_hit" and threshold:
        region_note = (
            "Under the looser overlap-threshold projection used for the case panel, "
            f"hybrid exact top-5 is {rate(threshold.get('top_5'))} while region top-5 is {rate(threshold.get('region_top_5'))}."
        )
    else:
        region_note = "The default quotient region status is shown in the table."
    lines = [
        rf"\paragraph{{Panel {panel_number}: {latex_escape(context['title'])}.}}",
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\renewcommand{\arraystretch}{1.08}",
        r"\begin{tabularx}{\linewidth}{YYrrr}",
        r"\toprule",
        r"Method & Top predictions & Exact top-5 & Region top-5 & MRR \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(" & ".join(row[column] for column in ["Method", "Top predictions", "Exact", "Region", "MRR"]) + r" \\")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabularx}",
            rf"\caption{{Case {latex_escape(case_id)}. Gold labels: {latex_escape(case.get('gold_label', 'n/a'))}. Disagreement bucket: {latex_escape(case.get('bucket', 'n/a'))}.}}",
            rf"\label{{tab:v4_case_panel_{panel_number}}}",
            r"\end{table}",
            "",
            latex_escape(region_note),
            " ",
            latex_escape(explanation),
            "\n",
        ]
    )
    return "\n".join(lines)


def render_case_panel_md(context: dict[str, Any]) -> str:
    case = context["case"]
    lines = [
        f"# {context['title']}: {case.get('case_id', '')}",
        "",
        f"- gold diagnosis label(s): {case.get('gold_label', 'n/a')}",
        f"- disagreement bucket: {case.get('bucket', 'n/a')}",
        f"- category: {context['category']}",
        "",
        "| method | exact top-5 | region top-5 | MRR | top predictions |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for method, label in METHODS:
        metric = context["metrics"].get(method, {})
        lines.append(
            f"| {label} | {rate(metric.get('top_5'))} | {rate(metric.get('region_top_5'))} | {rate(metric.get('mrr'))} | {predictions(context['rankings'].get(method, []), limit=5)} |"
        )
    lines.extend(["", interpretation(context), ""])
    return "\n".join(lines)


def interpretation(context: dict[str, Any]) -> str:
    case = context["case"]
    category = context["category"]
    base = case.get("interpretation", "")
    mapping = {
        "exact_miss_region_hit": "This case is the clearest reminder that exact singleton recovery and region recovery are different objects. The hybrid ranker misses the exact gold string under default singleton scoring, while quotient projection can recover the local diagnostic neighborhood.",
        "hybrid_beats_flat": "This case isolates the value of geometry plus relation-aware scoring over flat confidence averaging. The top predictions remain clinically nearby rather than merely high-confidence strings.",
        "hybrid_beats_geometry": "This case shows relation-sensitive scoring sharpening a geometrically diffuse support state. The gain should be read as local semantic compatibility helping the ranking, not as proof that the whole relation graph topology is clinically validated.",
    }
    return f"{mapping.get(category, '')} {base}".strip()


def predictions(rows: list[dict[str, str]], *, limit: int) -> str:
    labels = [row.get("label", "") for row in rows[:limit] if row.get("label", "")]
    return "; ".join(labels) if labels else "n/a"


def rate(value: Any) -> str:
    try:
        if value in ("", None):
            return "0.000"
        return f"{float(value):.3f}"
    except (TypeError, ValueError):
        return "0.000"


def hit(value: Any) -> str:
    return "hit" if float(rate(value)) > 0.0 else "miss"


if __name__ == "__main__":
    main()
