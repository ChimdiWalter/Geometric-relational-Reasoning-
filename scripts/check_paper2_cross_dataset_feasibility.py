"""Inventory local datasets/caches for Paper 2 cross-dataset validation."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

from geom_diag_reasoning.data.dataset_registry import available_adapters, dataset_classification

DEFAULT_ROOTS = [
    ".",
    "data/data",
    "data/outputs",
    "data",
    "outputs",
    "logs",
    "examples",
    "models",
    "~/.cache/huggingface/datasets",
]


def _case_count(adapter: Any, path: Path, limit: int = 100000) -> tuple[int, bool, str]:
    try:
        cases = adapter.load(path, limit=limit)
    except Exception as exc:  # noqa: BLE001 - audit should not crash on unknown formats.
        return 0, False, f"load_error: {exc}"
    has_gold = bool(cases) and all(case.gold_labels for case in cases[: min(len(cases), 20)])
    return len(cases), has_gold, "loaded" if cases else "no_loadable_cases"


def run(output_dir: str | Path, roots: list[str]) -> list[dict[str, str]]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    adapters = available_adapters()
    rows: list[dict[str, str]] = []
    for name, adapter in adapters.items():
        paths = adapter.discover(Path(root).expanduser() for root in roots)
        if not paths:
            rows.append(_missing_row(name, adapter.task_type))
            continue
        for path in paths:
            count, has_gold, status = _case_count(adapter, path)
            has_responses = "responses" in path.name.lower() or "model_responses" in path.name.lower()
            rows.append(
                {
                    "dataset": name,
                    "classification": dataset_classification(name),
                    "task_type": adapter.task_type,
                    "local_path": str(path),
                    "cases": str(count),
                    "gold_labels_exist": str(has_gold),
                    "model_responses_exist": str(has_responses),
                    "prompts_must_be_generated": str(not has_responses),
                    "api_required": "False" if has_responses else "Optional only; local/open-weight or cached replay preferred",
                    "open_weight_local_enough": "True" if count else "Unknown",
                    "supports_exact_topk": str(adapter.task_type in {"differential_diagnosis", "multiple_choice_medical_qa", "clinical_decision"}),
                    "supports_region_recovery": str(adapter.task_type in {"differential_diagnosis", "clinical_decision"}),
                    "recommended_location": _location(name, count, has_responses),
                    "status": status,
                }
            )
    _write_csv(output / "feasibility_inventory.csv", rows)
    _write_report(output / "feasibility_report.md", rows)
    docs = Path("docs")
    docs.mkdir(exist_ok=True)
    (docs / "paper2_cross_dataset_feasibility_audit.md").write_text(_report_text(rows), encoding="utf-8")
    return rows


def _missing_row(name: str, task_type: str) -> dict[str, str]:
    return {
        "dataset": name,
        "classification": dataset_classification(name),
        "task_type": task_type,
        "local_path": "NOT_FOUND_LOCALLY",
        "cases": "0",
        "gold_labels_exist": "False",
        "model_responses_exist": "False",
        "prompts_must_be_generated": "True",
        "api_required": "No for adapter; yes only if five-family responses are desired and not cached",
        "open_weight_local_enough": "Possible after dataset is obtained",
        "supports_exact_topk": str(task_type in {"differential_diagnosis", "multiple_choice_medical_qa", "clinical_decision"}),
        "supports_region_recovery": str(task_type in {"differential_diagnosis", "clinical_decision"}),
        "recommended_location": "future_work_or_supplement_adapter",
        "status": "not_found_locally",
    }


def _location(name: str, count: int, has_responses: bool) -> str:
    if name == "ddxplus" and count and has_responses:
        return "main_text_primary_or_cross_dataset_anchor"
    if count and has_responses:
        return "supplement_cross_dataset_evaluation"
    if count:
        return "supplement_feasibility; needs response collection"
    return "future_work_or_supplement_adapter"


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_report(path: Path, rows: list[dict[str, str]]) -> None:
    path.write_text(_report_text(rows), encoding="utf-8")


def _report_text(rows: list[dict[str, str]]) -> str:
    found = [row for row in rows if row["local_path"] != "NOT_FOUND_LOCALLY"]
    runnable = [row for row in found if row["model_responses_exist"] == "True" and int(row["cases"] or 0) > 0]
    lines = [
        "# Paper 2 Cross-Dataset Feasibility Audit",
        "",
        f"Datasets/files discovered: {len(found)}",
        f"Runnable cached response evaluations: {len(runnable)}",
        "",
        "## Interpretation",
        "",
        "Only datasets with local gold labels and cached/model responses can produce new empirical results without spending API budget. Multiple-choice datasets are treated as converted option-recovery tasks, not as native differential diagnosis.",
        "",
        "## Inventory",
        "",
        "| Dataset | Class | Cases | Responses | Exact top-k | Region meaningful | Location | Path |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['dataset']} | {row['classification']} | {row['cases']} | {row['model_responses_exist']} | {row['supports_exact_topk']} | {row['supports_region_recovery']} | {row['recommended_location']} | `{row['local_path']}` |"
        )
    lines.extend(
        [
            "",
            "## Safe v9 Claim",
            "",
            "The current repository supports a stronger 500-case mixed DDXPlus validation and provides adapters for additional public datasets. No non-DDXPlus empirical result is claimed unless local data and cached responses are present.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="outputs/paper2_cross_dataset")
    parser.add_argument("--roots", nargs="*", default=DEFAULT_ROOTS)
    args = parser.parse_args()
    rows = run(args.output_dir, args.roots)
    print(f"wrote feasibility audit with {len(rows)} rows")


if __name__ == "__main__":
    main()
