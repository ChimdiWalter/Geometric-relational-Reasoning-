"""Compute Fisher information geometry analysis on the DDXPlus 500-case benchmark.

Produces:
1. Disagreement decomposition (vertical/horizontal) per case
2. Information gain from quotient aggregation per case
3. Dual barycenter gap per case
4. Fisher-Rao distances between models
5. Summary statistics for the manuscript
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from geom_diag_reasoning.core.types import CaseRecord
from geom_diag_reasoning.data.support_construction_v2 import SupportBuilderV2Config, build_support_states_v2
from geom_diag_reasoning.geometry.fisher import (
    cramer_rao_bound,
    disagreement_decomposition_fisher,
    dual_barycenter_gap,
    effective_dimension,
    fisher_rao_distance,
    information_gain_from_quotient,
    quotient_cramer_rao_bound,
)
from geom_diag_reasoning.geometry.barycenters import arithmetic_barycenter
from geom_diag_reasoning.geometry.divergences import jensen_shannon
from geom_diag_reasoning.relations.fuzzy_preorder import build_heuristic_relation_space
from geom_diag_reasoning.relations.region_builder import build_regions


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    case_jsonl = ROOT / "data" / "ddxplus_subset_test_500_five_family_responses.jsonl"
    out_dir = ROOT / "outputs" / "fisher_analysis_v12"
    out_dir.mkdir(parents=True, exist_ok=True)

    cases = _load_cases(case_jsonl)
    rows: list[dict[str, Any]] = []

    for case in cases:
        states, _ = build_support_states_v2(case, config=SupportBuilderV2Config())
        if len(states) < 2:
            continue

        labels = {}
        for s in states:
            labels.update(s.labels)
        space = build_heuristic_relation_space(labels)
        regions = build_regions(space)

        supports = [s.support for s in states]
        centroid = arithmetic_barycenter(supports)

        decomp = disagreement_decomposition_fisher(supports, regions.node_to_region)
        gains = information_gain_from_quotient(centroid, regions.node_to_region)
        gap = dual_barycenter_gap(supports)

        mean_gain = sum(gains.values()) / len(gains) if gains else 1.0
        max_gain = max(gains.values()) if gains else 1.0

        singleton_crlb = cramer_rao_bound(centroid, n_samples=len(states))
        quotient_crlb = quotient_cramer_rao_bound(centroid, regions.node_to_region, n_samples=len(states))

        singleton_total = sum(singleton_crlb.values())
        quotient_total = sum(quotient_crlb.values())
        crlb_reduction = 1.0 - (quotient_total / singleton_total) if singleton_total > 0 else 0.0

        eff_dim = effective_dimension(centroid, threshold=0.01)

        mean_js = sum(
            jensen_shannon(supports[i], supports[j])
            for i in range(len(supports))
            for j in range(i+1, len(supports))
        ) / max(1, len(supports) * (len(supports)-1) // 2)

        rows.append({
            "case_id": case.case_id,
            "n_models": len(states),
            "n_candidates": len(centroid),
            "n_regions": len(regions.regions),
            "effective_dim": eff_dim,
            "fisher_total_disagreement": round(decomp["total"], 6),
            "fisher_horizontal": round(decomp["horizontal"], 6),
            "fisher_vertical": round(decomp["vertical"], 6),
            "vertical_fraction": round(decomp["vertical_fraction"], 4),
            "mean_js": round(mean_js, 6),
            "dual_gap": round(gap, 6),
            "mean_info_gain": round(mean_gain, 4),
            "max_info_gain": round(max_gain, 4),
            "singleton_crlb_total": round(singleton_total, 6),
            "quotient_crlb_total": round(quotient_total, 6),
            "crlb_reduction_fraction": round(crlb_reduction, 4),
        })

    _write_csv(out_dir / "fisher_by_case.csv", rows)

    summary = _summarize(rows)
    (out_dir / "fisher_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    _write_latex(out_dir, summary)
    print(json.dumps(summary, indent=2))


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    def _mean(key: str) -> float:
        return round(sum(r[key] for r in rows) / n, 4) if n else 0.0

    return {
        "n_cases": n,
        "mean_fisher_total": _mean("fisher_total_disagreement"),
        "mean_fisher_horizontal": _mean("fisher_horizontal"),
        "mean_fisher_vertical": _mean("fisher_vertical"),
        "mean_vertical_fraction": _mean("vertical_fraction"),
        "mean_dual_gap": _mean("dual_gap"),
        "mean_info_gain": _mean("mean_info_gain"),
        "mean_max_info_gain": _mean("max_info_gain"),
        "mean_crlb_reduction": _mean("crlb_reduction_fraction"),
        "mean_effective_dim": _mean("effective_dim"),
        "mean_n_regions": _mean("n_regions"),
        "mean_n_candidates": _mean("n_candidates"),
        "cases_with_gain_gt_1": sum(1 for r in rows if r["mean_info_gain"] > 1.01),
        "cases_with_vertical_gt_10pct": sum(1 for r in rows if r["vertical_fraction"] > 0.10),
    }


def _write_latex(out_dir: Path, summary: dict[str, Any]) -> None:
    tables_dir = ROOT / "manuscripts" / "assets" / "paper2_v12" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        r"\begin{tabular}{lr}",
        r"\toprule",
        r"Quantity & Value \\",
        r"\midrule",
        f"Cases analyzed & {summary['n_cases']} \\\\",
        f"Mean Fisher-Rao disagreement & {summary['mean_fisher_total']:.3f} \\\\",
        f"Mean horizontal (between-region) & {summary['mean_fisher_horizontal']:.3f} \\\\",
        f"Mean vertical (within-region) & {summary['mean_fisher_vertical']:.3f} \\\\",
        f"Mean vertical fraction & {summary['mean_vertical_fraction']:.3f} \\\\",
        f"Mean dual barycenter gap & {summary['mean_dual_gap']:.4f} \\\\",
        f"Mean information gain from quotient & {summary['mean_info_gain']:.2f} \\\\",
        f"Mean CRLB reduction fraction & {summary['mean_crlb_reduction']:.3f} \\\\",
        f"Cases with info gain $>$ 1 & {summary['cases_with_gain_gt_1']}/{summary['n_cases']} \\\\",
        f"Cases with vertical $>$ 10\\% & {summary['cases_with_vertical_gt_10pct']}/{summary['n_cases']} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        "",
    ]
    (tables_dir / "fisher_analysis_summary.tex").write_text("\n".join(lines), encoding="utf-8")


def _load_cases(path: Path) -> list[CaseRecord]:
    cases = []
    with path.open("r") as f:
        for line in f:
            obj = json.loads(line.strip())
            cases.append(CaseRecord(
                case_id=str(obj.get("case_id", "")),
                gold_diagnoses=obj.get("gold_diagnoses", []),
                model_responses=obj.get("model_responses", {}),
            ))
    return cases


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
