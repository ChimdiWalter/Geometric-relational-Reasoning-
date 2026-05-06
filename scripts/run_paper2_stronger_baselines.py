"""Run stronger non-DST baselines for Paper 2 on the cached 500-case benchmark."""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path
from typing import Any

from geom_diag_reasoning.core.types import SupportState
from geom_diag_reasoning.core.utils import normalize_key, write_csv
from geom_diag_reasoning.data.adapters import load_frozen_cases
from geom_diag_reasoning.data.support_construction import SupportBuilderConfig, build_support_states
from geom_diag_reasoning.decision.hybrid_ranking import flagship_hybrid_scores, high_region_hybrid_scores
from geom_diag_reasoning.decision.ranking import flat_confidence_average, geometry_only_scores, rank_scores
from geom_diag_reasoning.evaluation.exact_metrics import ranking_metrics
from geom_diag_reasoning.relations.fuzzy_preorder import build_heuristic_relation_space
from geom_diag_reasoning.relations.region_builder import RegionBuildConfig, build_regions


def run(case_jsonl: str | Path, output_dir: str | Path, *, limit: int | None = None) -> list[dict[str, Any]]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cases = load_frozen_cases(case_jsonl, limit=limit)
    by_case: list[dict[str, Any]] = []
    for case in cases:
        states, _ = build_support_states(case, config=SupportBuilderConfig(max_hypotheses=8))
        if not states:
            continue
        labels = {key: label for state in states for key, label in state.labels.items()}
        for gold in case.gold_diagnoses:
            labels.setdefault(normalize_key(gold), gold)
        space = build_heuristic_relation_space(labels)
        region_result = build_regions(space, config=RegionBuildConfig(equivalence_threshold=0.86, symmetric_overlap_threshold=0.78))
        methods = {
            "flat_confidence_average": flat_confidence_average(states),
            "geometry_only": geometry_only_scores(states),
            "majority_vote": majority_vote_scores(states),
            "borda_count": borda_scores(states),
            "reciprocal_rank_fusion": reciprocal_rank_scores(states),
            "model_family_weighted_average": family_weighted_average(states),
            "open_weight_only_ensemble": subset_average(states, include=("qwen", "deepseek", "llama")),
            "proprietary_only_ensemble": subset_average(states, include=("openai", "anthropic")),
            "random_ranking_sanity": random_scores(states, case.case_id),
            "hybrid_geometry_relation": flagship_hybrid_scores(states, space, region_result),
            "hybrid_geometry_relation_high_region": high_region_hybrid_scores(states, space, region_result),
        }
        for state in states:
            methods[f"single_model::{state.model_id}"] = state.support
        for method, scores in methods.items():
            if not scores:
                continue
            ranking = rank_scores(scores, labels)
            by_case.append({"case_id": case.case_id, "method": method, **ranking_metrics(ranking, case.gold_diagnoses)})
    summary = summarize(by_case)
    best = best_single_model(summary)
    if best:
        summary.append({**best, "method": "best_single_model"})
    write_csv(out / "baseline_by_case.csv", by_case)
    write_csv(out / "baseline_suite_summary.csv", summary)
    write_csv(out / "baseline_paired_deltas.csv", paired_deltas(by_case, anchor="hybrid_geometry_relation"))
    write_latex_table(Path("manuscripts/assets/paper2_v9/tables/baseline_suite.tex"), summary)
    Path("docs/paper2_baseline_suite_v9.md").write_text(report(summary), encoding="utf-8")
    write_svg(Path("manuscripts/assets/paper2_v9/figures/cross_dataset_topk.svg"), summary)
    return summary


def majority_vote_scores(states: list[SupportState]) -> dict[str, float]:
    scores: dict[str, float] = {}
    for state in states:
        if not state.support:
            continue
        top = max(state.support.items(), key=lambda item: item[1])[0]
        scores[top] = scores.get(top, 0.0) + 1.0
    return normalize(scores)


def borda_scores(states: list[SupportState]) -> dict[str, float]:
    scores: dict[str, float] = {}
    for state in states:
        ranked = sorted(state.support.items(), key=lambda item: (-item[1], item[0]))
        n = len(ranked)
        for rank, (key, _) in enumerate(ranked, start=1):
            scores[key] = scores.get(key, 0.0) + (n - rank + 1)
    return normalize(scores)


def reciprocal_rank_scores(states: list[SupportState], k: int = 60) -> dict[str, float]:
    scores: dict[str, float] = {}
    for state in states:
        ranked = sorted(state.support.items(), key=lambda item: (-item[1], item[0]))
        for rank, (key, _) in enumerate(ranked, start=1):
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
    return normalize(scores)


def family_weighted_average(states: list[SupportState]) -> dict[str, float]:
    weights = {"openai": 1.15, "anthropic": 1.15, "qwen": 1.0, "deepseek": 1.0, "llama": 1.0}
    raw: dict[str, float] = {}
    for state in states:
        weight = next((value for key, value in weights.items() if key in state.model_id.lower()), 1.0)
        for key, value in state.support.items():
            raw[key] = raw.get(key, 0.0) + weight * value
    return normalize(raw)


def subset_average(states: list[SupportState], *, include: tuple[str, ...]) -> dict[str, float]:
    selected = [state for state in states if any(key in state.model_id.lower() for key in include)]
    if not selected:
        return {}
    raw: dict[str, float] = {}
    for state in selected:
        for key, value in state.support.items():
            raw[key] = raw.get(key, 0.0) + value
    return normalize(raw)


def random_scores(states: list[SupportState], case_id: str) -> dict[str, float]:
    frame = sorted({key for state in states for key in state.support})
    raw = {}
    for key in frame:
        digest = hashlib.sha256(f"{case_id}:{key}".encode()).hexdigest()
        raw[key] = int(digest[:8], 16) / 16**8
    return normalize(raw)


def normalize(scores: dict[str, float]) -> dict[str, float]:
    total = sum(max(0.0, value) for value in scores.values())
    return {key: max(0.0, value) / total for key, value in scores.items()} if total else scores


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    methods = sorted({row["method"] for row in rows})
    out = []
    for method in methods:
        subset = [row for row in rows if row["method"] == method]
        out.append(
            {
                "dataset": "ddxplus_500_mixed",
                "task_type": "differential_diagnosis",
                "method": method,
                "n_cases": len(subset),
                "top_1": mean(row["top_1"] for row in subset),
                "top_3": mean(row["top_3"] for row in subset),
                "top_5": mean(row["top_5"] for row in subset),
                "mrr": mean(row["mrr"] for row in subset),
            }
        )
    return sorted(out, key=lambda row: (-float(row["top_5"]), -float(row["mrr"]), row["method"]))


def best_single_model(summary: list[dict[str, Any]]) -> dict[str, Any] | None:
    singles = [row for row in summary if row["method"].startswith("single_model::")]
    if not singles:
        return None
    best = max(singles, key=lambda row: (float(row["top_5"]), float(row["mrr"])))
    return {key: value for key, value in best.items() if key != "method"}


def paired_deltas(rows: list[dict[str, Any]], *, anchor: str) -> list[dict[str, Any]]:
    by_case_method = {(row["case_id"], row["method"]): row for row in rows}
    methods = sorted({row["method"] for row in rows if row["method"] != anchor})
    case_ids = sorted({row["case_id"] for row in rows if row["method"] == anchor})
    out = []
    for method in methods:
        paired = [(by_case_method.get((case_id, anchor)), by_case_method.get((case_id, method))) for case_id in case_ids]
        paired = [(a, b) for a, b in paired if a and b]
        if not paired:
            continue
        out.append(
            {
                "anchor": anchor,
                "baseline": method,
                "n": len(paired),
                "delta_top_1": mean(a["top_1"] - b["top_1"] for a, b in paired),
                "delta_top_3": mean(a["top_3"] - b["top_3"] for a, b in paired),
                "delta_top_5": mean(a["top_5"] - b["top_5"] for a, b in paired),
                "delta_mrr": mean(a["mrr"] - b["mrr"] for a, b in paired),
            }
        )
    return sorted(out, key=lambda row: -float(row["delta_top_5"]))


def mean(values) -> float:
    seq = list(values)
    return sum(float(value) for value in seq) / len(seq) if seq else 0.0


def write_latex_table(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keep = [row for row in rows if not row["method"].startswith("single_model::")][:12]
    eol = "\\\\"
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule", "Method & Top-1 & Top-3 & Top-5 & MRR " + eol, r"\midrule"]
    for row in keep:
        method = str(row["method"]).replace("_", r"\_")
        lines.append(f"{method} & {float(row['top_1']):.3f} & {float(row['top_3']):.3f} & {float(row['top_5']):.3f} & {float(row['mrr']):.3f} " + eol)
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_svg(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keep = [row for row in rows if row["method"] in {"hybrid_geometry_relation", "flat_confidence_average", "geometry_only", "reciprocal_rank_fusion", "borda_count", "best_single_model"}]
    width, height = 720, 260
    margin = 40
    bar_w = 70
    maxv = max([float(row["top_5"]) for row in keep] + [0.4])
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">', '<rect width="100%" height="100%" fill="white"/>']
    for i, row in enumerate(keep):
        x = margin + i * 105
        h = (height - 90) * float(row["top_5"]) / maxv
        y = height - 60 - h
        color = "#1f6f78" if row["method"] == "hybrid_geometry_relation" else "#8aa6a3"
        parts.append(f'<rect x="{x}" y="{y:.1f}" width="{bar_w}" height="{h:.1f}" fill="{color}"/>')
        parts.append(f'<text x="{x + bar_w/2}" y="{y - 6:.1f}" text-anchor="middle" font-size="12">{float(row["top_5"]):.3f}</text>')
        label = row["method"].replace("hybrid_geometry_relation", "hybrid").replace("flat_confidence_average", "flat").replace("reciprocal_rank_fusion", "RRF").replace("best_single_model", "best single")
        parts.append(f'<text x="{x + bar_w/2}" y="{height - 35}" text-anchor="middle" font-size="10">{label}</text>')
    parts.append('<text x="360" y="22" text-anchor="middle" font-size="15" font-weight="bold">DDXPlus 500 mixed exact top-5</text>')
    parts.append('</svg>')
    path.write_text("\n".join(parts), encoding="utf-8")


def report(summary: list[dict[str, Any]]) -> str:
    best = summary[:8]
    lines = ["# Paper 2 v9 Baseline Suite", "", "Baselines are non-DST ranking rules over the same model-induced support states.", "", "| Method | Top-1 | Top-3 | Top-5 | MRR |", "|---|---:|---:|---:|---:|"]
    for row in best:
        lines.append(f"| {row['method']} | {float(row['top_1']):.3f} | {float(row['top_3']):.3f} | {float(row['top_5']):.3f} | {float(row['mrr']):.3f} |")
    lines.extend(["", "The flagship method remains `hybrid_geometry_relation`; learned baselines are not used here, so there is no train/test leakage."])
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-jsonl", default="data/data/ddxplus_subset_test_500_five_family_responses.jsonl")
    parser.add_argument("--output-dir", default="outputs/paper2_cross_dataset/baselines")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    summary = run(args.case_jsonl, args.output_dir, limit=args.limit)
    print(f"wrote {len(summary)} baseline summary rows")


if __name__ == "__main__":
    main()
