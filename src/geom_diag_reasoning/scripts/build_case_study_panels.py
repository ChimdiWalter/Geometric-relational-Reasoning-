"""Build Paper 2 case-study panels from frozen-run artifacts."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any

from geom_diag_reasoning.core.types import CaseRecord
from geom_diag_reasoning.core.utils import ensure_dir, read_csv, safe_float, write_csv, write_json
from geom_diag_reasoning.data.adapters import load_frozen_cases


MAIN_METHODS = [
    "flat_confidence_average",
    "geometry_only",
    "quotient_region_only",
    "hybrid_geometry_relation",
    "current_relation_aware",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default="outputs/frozen_subset_100_v3")
    parser.add_argument("--case-jsonl", default="data/data/ddxplus_subset_test_100_mixed_responses.jsonl")
    parser.add_argument("--disagreement-csv", default="outputs/disagreement_suite_v3/case_disagreement.csv")
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--max-panels", type=int, default=8)
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    output_dir = ensure_dir(args.output_dir or run_dir / "paper2_assets" / "case_studies")
    by_case = read_csv(run_dir / "frozen_by_case.csv")
    rankings = read_csv(run_dir / "frozen_rankings.csv")
    disagreement_rows = read_csv(args.disagreement_csv) if Path(args.disagreement_csv).exists() else []
    cases = load_case_map(args.case_jsonl)

    grouped_metrics = group_by_case_method(by_case)
    grouped_rankings = group_rankings(rankings)
    disagreement = {row.get("case_id", ""): row for row in disagreement_rows}

    selected = select_case_studies(grouped_metrics, disagreement, max_panels=args.max_panels)
    index_rows = []
    for idx, item in enumerate(selected, start=1):
        case_id = item["case_id"]
        category = item["category"]
        case = cases.get(case_id, CaseRecord(case_id=case_id))
        panel_path = output_dir / f"{idx:02d}_{category}_{case_id}.md"
        write_panel(panel_path, category, case, grouped_metrics.get(case_id, {}), grouped_rankings.get(case_id, {}), disagreement.get(case_id, {}))
        index_rows.append({"case_id": case_id, "category": category, "panel_path": str(panel_path), "reason": item["reason"]})

    write_csv(output_dir / "case_study_index.csv", index_rows)
    write_index_markdown(output_dir / "case_study_index.md", index_rows)
    manifest = {"output_dir": str(output_dir), "n_panels": len(index_rows), "index_csv": str(output_dir / "case_study_index.csv")}
    write_json(output_dir / "case_study_manifest.json", manifest)
    print_jsonish(manifest)


def load_case_map(path: str) -> dict[str, CaseRecord]:
    target = Path(path)
    if not target.exists():
        return {}
    return {case.case_id: case for case in load_frozen_cases(target)}


def group_by_case_method(rows: list[dict[str, str]]) -> dict[str, dict[str, dict[str, str]]]:
    grouped: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
    for row in rows:
        grouped[row.get("case_id", "")][row.get("method", "")] = row
    return dict(grouped)


def group_rankings(rows: list[dict[str, str]]) -> dict[str, dict[str, list[dict[str, str]]]]:
    grouped: dict[str, dict[str, list[dict[str, str]]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        grouped[row.get("case_id", "")][row.get("method", "")].append(row)
    for methods in grouped.values():
        for ranking_rows in methods.values():
            ranking_rows.sort(key=lambda row: safe_float(row.get("rank"), default=999.0))
    return {case_id: dict(methods) for case_id, methods in grouped.items()}


def select_case_studies(
    metrics: dict[str, dict[str, dict[str, str]]],
    disagreement: dict[str, dict[str, str]],
    *,
    max_panels: int,
) -> list[dict[str, str]]:
    """Select representative cases for the paper."""
    selected: list[dict[str, str]] = []
    seen: set[str] = set()

    def add(case_id: str, category: str, reason: str) -> None:
        if case_id and case_id not in seen and len(selected) < max_panels:
            selected.append({"case_id": case_id, "category": category, "reason": reason})
            seen.add(case_id)

    for case_id, methods in metrics.items():
        hybrid = methods.get("hybrid_geometry_relation", {})
        flat = methods.get("flat_confidence_average", {})
        if safe_float(hybrid.get("top_5")) > safe_float(flat.get("top_5")):
            add(case_id, "hybrid_gain_vs_flat", "hybrid top-5 correct while flat confidence misses")
            if len(selected) >= 2:
                break

    for case_id, methods in metrics.items():
        hybrid = methods.get("hybrid_geometry_relation", {})
        geometry = methods.get("geometry_only", {})
        if case_id not in seen and safe_float(hybrid.get("top_5")) > safe_float(geometry.get("top_5")):
            add(case_id, "hybrid_gain_vs_geometry", "hybrid top-5 correct while geometry-only misses")
            break

    for case_id, methods in metrics.items():
        hybrid = methods.get("hybrid_geometry_relation", {})
        if case_id not in seen and safe_float(hybrid.get("region_top_5")) > safe_float(hybrid.get("top_5")):
            add(case_id, "exact_miss_region_hit", "region top-5 correct while exact top-5 misses")
            break

    diffuse = sorted(
        disagreement.values(),
        key=lambda row: (safe_float(row.get("mean_js_region")), -safe_float(row.get("relational_incompatibility"))),
        reverse=True,
    )
    for row in diffuse:
        case_id = row.get("case_id", "")
        if case_id not in seen and safe_float(row.get("relational_incompatibility")) < 0.05:
            add(case_id, "diffuse_geometry_low_incompatibility", "high geometric dispersion with low relational incompatibility")
            break

    for case_id, methods in metrics.items():
        hybrid = methods.get("hybrid_geometry_relation", {})
        if case_id not in seen and safe_float(hybrid.get("top_5")) > 0:
            add(case_id, "hybrid_success", "hybrid top-5 success representative")
        if len(selected) >= max_panels:
            break

    return selected


def write_panel(
    path: Path,
    category: str,
    case: CaseRecord,
    metrics: dict[str, dict[str, str]],
    rankings: dict[str, list[dict[str, str]]],
    disagreement: dict[str, str],
) -> None:
    """Write one markdown case-study panel."""
    lines = [
        f"# Case Study: {case.case_id}",
        "",
        f"Category: `{category}`",
        "",
        "## Gold Diagnoses",
        "",
        ", ".join(case.gold_diagnoses) if case.gold_diagnoses else "Not available in adapter input.",
        "",
        "## Vignette",
        "",
        case.vignette.strip() if case.vignette else "Vignette not available in adapter input.",
        "",
        "## Method Metrics",
        "",
        "| method | exact top-5 | MRR | region top-5 | mean JS singleton | mean JS region |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method in MAIN_METHODS:
        row = metrics.get(method, {})
        lines.append(
            "| {method} | {top5:.3f} | {mrr:.3f} | {region_top5:.3f} | {js_singleton:.3f} | {js_region:.3f} |".format(
                method=method,
                top5=safe_float(row.get("top_5")),
                mrr=safe_float(row.get("mrr")),
                region_top5=safe_float(row.get("region_top_5")),
                js_singleton=safe_float(row.get("mean_js_singleton")),
                js_region=safe_float(row.get("mean_js_region")),
            )
        )
    lines += ["", "## Top Predictions", ""]
    for method in MAIN_METHODS:
        lines.append(f"### {method}")
        top_rows = rankings.get(method, [])[:5]
        if not top_rows:
            lines.append("No ranking rows available.")
        else:
            lines.append("| rank | label | score |")
            lines.append("| ---: | --- | ---: |")
            for row in top_rows:
                lines.append(f"| {int(safe_float(row.get('rank')))} | {row.get('label', '')} | {safe_float(row.get('score')):.3f} |")
        lines.append("")
    lines += [
        "## Disagreement Diagnostics",
        "",
        f"- Bucket: `{disagreement.get('disagreement_bucket', 'not_available')}`",
        f"- Escalation: `{disagreement.get('escalation', 'not_available')}`",
        f"- Reason: {disagreement.get('escalation_reason', 'not_available')}",
        f"- Mean singleton JS: {safe_float(disagreement.get('mean_js_singleton')):.3f}",
        f"- Mean region JS: {safe_float(disagreement.get('mean_js_region')):.3f}",
        f"- Relational incompatibility: {safe_float(disagreement.get('relational_incompatibility')):.3f}",
        "",
        "## Paper Interpretation",
        "",
        interpretation_for_category(category),
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def interpretation_for_category(category: str) -> str:
    interpretations = {
        "hybrid_gain_vs_flat": "This case illustrates the flagship claim: hybrid geometry + relation can recover a diagnosis missed by flat confidence averaging.",
        "hybrid_gain_vs_geometry": "This case isolates the added value of the relation layer beyond support-state geometry alone.",
        "exact_miss_region_hit": "This case illustrates why exact singleton recovery and region recovery should be reported separately.",
        "diffuse_geometry_low_incompatibility": "This case shows that geometric dispersion need not imply clinical contradiction; it motivates disagreement decomposition.",
        "hybrid_success": "This is a representative successful hybrid case for appendix-level qualitative inspection.",
    }
    return interpretations.get(category, "Representative case for qualitative inspection.")


def write_index_markdown(path: Path, rows: list[dict[str, str]]) -> None:
    lines = ["# Paper 2 Case Study Index", "", "| case_id | category | reason | panel |", "| --- | --- | --- | --- |"]
    for row in rows:
        lines.append(f"| {row['case_id']} | {row['category']} | {row['reason']} | {row['panel_path']} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def print_jsonish(payload: dict[str, Any]) -> None:
    import json

    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

