"""Evaluate Paper 2 v9 cross-task option-recovery responses.

MedMCQA, MedQA, and PubMedQA are evaluated as option-recovery tasks. RealMedQA
responses are counted but not exact-scored because the target is free-form
clinical recommendation text rather than a finite diagnosis/option set.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--responses-jsonl", default="outputs/paper2_cross_dataset/responses/local_cross_task_responses_v9.jsonl")
    parser.add_argument("--output-dir", default="outputs/paper2_cross_dataset/local_five_family_eval_v9")
    args = parser.parse_args()
    rows = _read_jsonl(Path(args.responses_jsonl))
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    by_response = [_score_response(row) for row in rows]
    scored = [row for row in by_response if row["scored"]]
    ensemble = _ensemble_rows(scored)
    summary = _summary(by_response + ensemble)
    _write_csv(out / "cross_task_response_scores.csv", by_response)
    _write_csv(out / "cross_task_ensemble_scores.csv", ensemble)
    _write_csv(out / "cross_task_summary.csv", summary)
    _write_report(out / "cross_task_report.md", summary, rows)
    _write_latex(Path("manuscripts/assets/paper2_v9/tables/cross_task_local_results.tex"), summary)
    print(json.dumps({"responses": len(rows), "scored_responses": len(scored), "summary_rows": len(summary)}, indent=2))


def _score_response(row: dict[str, Any]) -> dict[str, Any]:
    metadata = row.get("metadata", {})
    options = metadata.get("candidate_options") or []
    gold = metadata.get("gold_labels") or []
    base = {
        "case_id": row["case_id"],
        "dataset": row["dataset"],
        "task_type": row["task_type"],
        "method": row["model_name"],
        "scored": bool(options and gold),
        "parse_valid": False,
        "top_1": "",
        "top_3": "",
        "top_5": "",
        "mrr": "",
        "gold_option": gold[0] if gold else "",
        "predicted_top": "",
        "predicted_ranking": "",
    }
    if not options or not gold:
        return base
    ranking = _parse_option_ranking(str(row.get("raw_response", "")), options)
    base["parse_valid"] = bool(ranking)
    if not ranking:
        return {**base, "scored": True, "top_1": 0.0, "top_3": 0.0, "top_5": 0.0, "mrr": 0.0}
    gold_index = _gold_index(gold[0], options)
    base["predicted_top"] = options[ranking[0]] if ranking else ""
    base["predicted_ranking"] = " || ".join(options[idx] for idx in ranking)
    if gold_index is None:
        return base
    rank_pos = next((idx + 1 for idx, opt_idx in enumerate(ranking) if opt_idx == gold_index), None)
    return {
        **base,
        "scored": True,
        "top_1": float(rank_pos == 1),
        "top_3": float(rank_pos is not None and rank_pos <= min(3, len(options))),
        "top_5": float(rank_pos is not None and rank_pos <= min(5, len(options))),
        "mrr": (1.0 / rank_pos) if rank_pos else 0.0,
    }


def _ensemble_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["dataset"], row["case_id"])].append(row)
    out = []
    for (dataset, case_id), case_rows in grouped.items():
        if len({row["method"] for row in case_rows}) < 2:
            continue
        for method in ["five_family_vote", "five_family_borda"]:
            scores: dict[str, float] = defaultdict(float)
            gold = case_rows[0]["gold_option"]
            for row in case_rows:
                if method == "five_family_vote":
                    pred = row["predicted_top"]
                    if not pred:
                        continue
                    scores[pred] += 1.0
                else:
                    ranking = [item for item in str(row.get("predicted_ranking", "")).split(" || ") if item]
                    if not ranking:
                        continue
                    for idx, pred in enumerate(ranking):
                        # Borda points use only predicted rank order, never gold labels.
                        scores[pred] += float(len(ranking) - idx)
            ranked = sorted(scores, key=lambda key: (-scores[key], key))
            rank_pos = next((i + 1 for i, item in enumerate(ranked) if _norm(item) == _norm(gold)), None)
            out.append(
                {
                    "case_id": case_id,
                    "dataset": dataset,
                    "task_type": case_rows[0]["task_type"],
                    "method": method,
                    "scored": True,
                    "parse_valid": True,
                    "top_1": float(rank_pos == 1),
                    "top_3": float(rank_pos is not None and rank_pos <= 3),
                    "top_5": float(rank_pos is not None and rank_pos <= 5),
                    "mrr": (1.0 / rank_pos) if rank_pos else 0.0,
                    "gold_option": gold,
                    "predicted_top": ranked[0] if ranked else "",
                }
            )
    return out


def _parse_option_ranking(text: str, options: list[str]) -> list[int]:
    upper = text.upper()
    letters = [chr(65 + idx) for idx in range(len(options))]
    found: list[int] = []
    for token in re.findall(r"\b[A-E]\b", upper):
        if token in letters:
            idx = ord(token) - 65
            if idx not in found:
                found.append(idx)
    if found:
        return found
    norm_text = _norm(text)
    for idx, option in enumerate(options):
        if _norm(option) and _norm(option) in norm_text:
            found.append(idx)
    return found


def _gold_index(gold: str, options: list[str]) -> int | None:
    gold_norm = _norm(gold)
    for idx, option in enumerate(options):
        if _norm(option) == gold_norm:
            return idx
    return None


def _summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    scored = [row for row in rows if row.get("scored")]
    keys = sorted({(row["dataset"], row["task_type"], row["method"]) for row in scored})
    out = []
    for dataset, task_type, method in keys:
        subset = [row for row in scored if (row["dataset"], row["task_type"], row["method"]) == (dataset, task_type, method)]
        out.append(
            {
                "dataset": dataset,
                "task_type": task_type,
                "method": method,
                "n_cases": len(subset),
                "parse_rate": _mean(float(bool(row.get("parse_valid"))) for row in subset),
                "top_1": _mean(float(row.get("top_1") or 0.0) for row in subset),
                "top_3": _mean(float(row.get("top_3") or 0.0) for row in subset),
                "top_5": _mean(float(row.get("top_5") or 0.0) for row in subset),
                "mrr": _mean(float(row.get("mrr") or 0.0) for row in subset),
            }
        )
    collected = [
        row
        for row in rows
        if not row.get("scored") and not (row.get("metadata", {}).get("candidate_options") or [])
    ]
    if collected:
        by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in collected:
            by_dataset[row["dataset"]].append(row)
        for dataset, dataset_rows in sorted(by_dataset.items()):
            out.append(
                {
                    "dataset": dataset,
                    "task_type": dataset_rows[0]["task_type"],
                    "method": "responses_collected_unscored",
                    "n_cases": len({(row["case_id"], row.get("method", row.get("model_name", ""))) for row in dataset_rows}),
                    "parse_rate": "",
                    "top_1": "",
                    "top_3": "",
                    "top_5": "",
                    "mrr": "",
                }
            )
    return sorted(out, key=lambda row: (row["dataset"], row["method"]))


def _write_report(path: Path, summary: list[dict[str, Any]], raw_rows: list[dict[str, Any]]) -> None:
    lines = [
        "# Paper 2 v9 Local Five-Family Cross-Task Response Results",
        "",
        "MedMCQA, MedQA, and PubMedQA are scored as option-recovery tasks. RealMedQA responses are collected but not exact-scored because targets are free-form recommendations.",
        "",
        f"Raw response rows: {len(raw_rows)}",
        "",
        "| Dataset | Task | Method | N | Parse | Top-1 | Top-3 | Top-5 | MRR |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        lines.append(
            f"| {row['dataset']} | {row['task_type']} | {row['method']} | {row['n_cases']} | {_fmt(row['parse_rate'])} | {_fmt(row['top_1'])} | {_fmt(row['top_3'])} | {_fmt(row['top_5'])} | {_fmt(row['mrr'])} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_latex(path: Path, summary: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    eol = "\\\\"
    keep = [
        row
        for row in summary
        if row["method"] in {"openai", "anthropic", "qwen", "deepseek", "llama", "five_family_vote", "five_family_borda"}
    ]
    lines = [r"\begin{tabularx}{\linewidth}{lllrrrr}", r"\toprule", "Dataset & Task & Method & N & Top-1 & Top-3 & MRR " + eol, r"\midrule"]
    for row in keep:
        lines.append(
            f"{_tex(row['dataset'])} & {_tex(_task_short(row['task_type']))} & {_tex(row['method'])} & {row['n_cases']} & {_fmt(row['top_1'])} & {_fmt(row['top_3'])} & {_fmt(row['mrr'])} " + eol
        )
    lines.extend([r"\bottomrule", r"\end{tabularx}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _mean(values) -> float:
    seq = list(values)
    return sum(seq) / len(seq) if seq else 0.0


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def _fmt(value: Any) -> str:
    if value == "" or value is None:
        return "--"
    return f"{float(value):.3f}"


def _task_short(task: str) -> str:
    return {
        "multiple_choice_medical_qa": "MCQ",
        "biomedical_yes_no_maybe": "yes/no/maybe",
        "clinical_decision": "clinical QA",
    }.get(task, task)


def _tex(text: str) -> str:
    return str(text).replace("_", r"\_")


if __name__ == "__main__":
    main()
