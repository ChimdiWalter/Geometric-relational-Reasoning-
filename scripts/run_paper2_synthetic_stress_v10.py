"""Run controlled synthetic mechanism checks for Paper 2 v10.

Reports mechanism metrics (target rank, top-k hits, mechanism triggers,
JS dispersion, rank improvements) rather than only top-1.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from geom_diag_reasoning.core.utils import normalize_key, write_csv, write_json
from geom_diag_reasoning.data.synthetic_stress_v10 import (
    SyntheticStressCase,
    build_synthetic_stress_cases_v10,
)
from geom_diag_reasoning.decision.hybrid_ranking import flagship_hybrid_scores
from geom_diag_reasoning.decision.ranking import (
    flat_confidence_average,
    geometry_only_scores,
    rank_scores,
)
from geom_diag_reasoning.evaluation.exact_metrics import ranking_metrics
from geom_diag_reasoning.geometry.barycenters import arithmetic_barycenter
from geom_diag_reasoning.geometry.divergences import jensen_shannon
from geom_diag_reasoning.relations.region_builder import RegionBuildConfig, build_regions


def _find_rank(ranking: list[dict[str, Any]], gold_keys: set[str]) -> int | None:
    for row in ranking:
        key = normalize_key(str(row.get("hypothesis_id", "")))
        if key in gold_keys:
            return int(row["rank"])
    return None


def _js_dispersion(states: list[dict[str, float]]) -> float:
    if len(states) < 2:
        return 0.0
    total = 0.0
    count = 0
    for i in range(len(states)):
        for j in range(i + 1, len(states)):
            total += jensen_shannon(states[i], states[j])
            count += 1
    return total / count if count > 0 else 0.0


def mechanism_metrics(
    case: SyntheticStressCase,
    regions_result: Any,
) -> dict[str, Any]:
    """Compute full mechanism metrics for one synthetic case."""
    gold_keys = {normalize_key(g) for g in case.gold}

    methods = {
        "flat": flat_confidence_average(case.states),
        "geometry_only": geometry_only_scores(case.states),
        "hybrid": flagship_hybrid_scores(case.states, case.relation_space, regions_result),
    }

    rankings = {name: rank_scores(scores, case.labels) for name, scores in methods.items()}
    metrics_by_method = {name: ranking_metrics(r, case.gold) for name, r in rankings.items()}

    flat_rank = _find_rank(rankings["flat"], gold_keys)
    geom_rank = _find_rank(rankings["geometry_only"], gold_keys)
    hybrid_rank = _find_rank(rankings["hybrid"], gold_keys)

    supports = [s.support for s in case.states]
    js_disp = _js_dispersion(supports)

    centroid = arithmetic_barycenter(supports)
    region_mapping = regions_result.node_to_region
    gold_key = next(iter(gold_keys))
    region_hit = False
    if gold_key in region_mapping:
        gold_region = region_mapping[gold_key]
        region_hit = any(
            region_mapping.get(normalize_key(str(row.get("hypothesis_id", ""))), "") == gold_region
            for row in rankings["hybrid"][:5]
        )

    overcollapse = len(regions_result.regions) < len(case.relation_space.nodes) * 0.6

    has_contradiction = any(
        e.contradiction > 0.5
        for e in case.relation_space.edges.values()
    )
    contradiction_activated = has_contradiction and any(
        e.contradiction > 0.5 and (
            centroid.get(e.source, 0) > 0.05 and centroid.get(e.target, 0) > 0.05
        )
        for e in case.relation_space.edges.values()
    )

    relation_helped = (hybrid_rank or 999) < (geom_rank or 999)
    geometry_helped = (geom_rank or 999) < (flat_rank or 999)

    frag_count = sum(1 for s in case.states if centroid.get(gold_key, 0) > 0 and s.support.get(gold_key, 0) > 0)
    frag_index = 1.0 - (frag_count / len(case.states)) if case.states else 0.0

    flat_improvement = (flat_rank or 999) - (hybrid_rank or 999)
    geom_improvement = (geom_rank or 999) - (hybrid_rank or 999)

    expected_mech = case.expected_mechanism
    mechanism_success = False
    if expected_mech == "quotient_unification":
        mechanism_success = region_hit
    elif expected_mech == "neighborhood_borrow":
        mechanism_success = relation_helped
    elif expected_mech == "compatibility_boost":
        mechanism_success = relation_helped or (hybrid_rank is not None and hybrid_rank <= 3)
    elif expected_mech == "contradiction_penalty":
        mechanism_success = contradiction_activated and metrics_by_method["hybrid"].get("top_1", 0) > 0
    elif expected_mech == "geometry_consensus":
        mechanism_success = metrics_by_method["hybrid"].get("top_1", 0) > 0
    elif expected_mech == "overcollapse_risk":
        mechanism_success = overcollapse

    failure_mode = ""
    if hybrid_rank is None:
        failure_mode = "gold not in frame"
    elif hybrid_rank > 5:
        failure_mode = "gold outside top-5"
    elif not mechanism_success:
        failure_mode = f"expected {expected_mech} did not trigger"

    return {
        "case_id": case.case_id,
        "case_type": case.expected_mechanism,
        "expected_behavior": case.expected_pattern,
        "flat_rank": flat_rank,
        "geometry_rank": geom_rank,
        "hybrid_rank": hybrid_rank,
        "top1_hit": int(metrics_by_method["hybrid"].get("top_1", 0)),
        "top3_hit": int(metrics_by_method["hybrid"].get("top_3", 0)),
        "top5_hit": int(metrics_by_method["hybrid"].get("top_5", 0)),
        "region_hit": int(region_hit),
        "mechanism_success": int(mechanism_success),
        "relation_helped": int(relation_helped),
        "geometry_helped": int(geometry_helped),
        "overcollapse_detected": int(overcollapse),
        "contradiction_activated": int(contradiction_activated),
        "support_fragmentation": round(frag_index, 3),
        "js_dispersion": round(js_disp, 4),
        "hybrid_vs_flat_improvement": flat_improvement,
        "hybrid_vs_geom_improvement": geom_improvement,
        "failure_mode": failure_mode,
        "interpretation": case.description,
    }


def run(output_dir: str | Path) -> list[dict]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    cases = build_synthetic_stress_cases_v10()
    rows = []

    for case in cases:
        regions = build_regions(
            case.relation_space,
            config=RegionBuildConfig(
                equivalence_threshold=0.86,
                symmetric_overlap_threshold=0.70,
            ),
        )
        row = mechanism_metrics(case, regions)
        rows.append(row)

    write_csv(out / "synthetic_stress_mechanism_v10.csv", rows)

    summary = _summary(rows)
    write_csv(out / "synthetic_stress_summary_v10.csv", summary)
    write_json(out / "synthetic_stress_manifest_v10.json", {
        "n_cases": len(rows),
        "mechanism_success_rate": sum(r["mechanism_success"] for r in rows) / len(rows) if rows else 0,
        "top5_rate": sum(r["top5_hit"] for r in rows) / len(rows) if rows else 0,
    })

    _write_report(Path("docs/paper2_synthetic_stress_v10.md"), rows)
    _write_latex_main(Path("manuscripts/assets/paper2_v10/tables/synthetic_stress_mechanism_table.tex"), rows)
    _write_latex_full(Path("manuscripts/assets/paper2_v10/tables/synthetic_stress_full_table.tex"), rows)

    return rows


def _summary(rows: list[dict]) -> list[dict]:
    return [{
        "total_cases": len(rows),
        "mechanism_success": sum(r["mechanism_success"] for r in rows),
        "mechanism_rate": round(sum(r["mechanism_success"] for r in rows) / len(rows), 3) if rows else 0,
        "top1_hits": sum(r["top1_hit"] for r in rows),
        "top3_hits": sum(r["top3_hit"] for r in rows),
        "top5_hits": sum(r["top5_hit"] for r in rows),
        "mean_js_dispersion": round(sum(r["js_dispersion"] for r in rows) / len(rows), 4) if rows else 0,
        "relation_helped_count": sum(r["relation_helped"] for r in rows),
        "geometry_helped_count": sum(r["geometry_helped"] for r in rows),
    }]


def _write_report(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Paper 2 v10 Synthetic Mechanism Stress Tests",
        "",
        "These are controlled mechanism sanity checks, not clinical performance evidence.",
        "",
        "| Case | Mechanism | Flat | Geom | Hybrid | Top-5 | Region | Success | Failure |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['case_id']} | {r['case_type']} | {r['flat_rank'] or '-'} "
            f"| {r['geometry_rank'] or '-'} | {r['hybrid_rank'] or '-'} "
            f"| {r['top5_hit']} | {r['region_hit']} | {r['mechanism_success']} "
            f"| {r['failure_mode'] or 'none'} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _tex_escape(s: str) -> str:
    return s.replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")


def _write_latex_main(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    eol = "\\\\"
    lines = [
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"Case & Mechanism & Flat & Geom & Hybrid & Top-5 & Mech. & Failure \\",
        r"\midrule",
    ]
    for r in rows:
        fr = str(r["flat_rank"]) if r["flat_rank"] else "--"
        gr = str(r["geometry_rank"]) if r["geometry_rank"] else "--"
        hr = str(r["hybrid_rank"]) if r["hybrid_rank"] else "--"
        case_name = _tex_escape(r["case_id"])
        mech = _tex_escape(r["case_type"].replace("_", " "))
        fail = _tex_escape(r["failure_mode"]) if r["failure_mode"] else "none"
        lines.append(
            f"{case_name} & {mech} & {fr} & {gr} & {hr} "
            f"& {r['top5_hit']} & {r['mechanism_success']} & {fail} {eol}"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_latex_full(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    eol = "\\\\"
    lines = [
        r"\begin{tabular}{lcccccccccc}",
        r"\toprule",
        r"Case & Flat & Geom & Hybrid & Top-5 & Region & Rel.\ helped & JS disp.\ & Frag.\ & $\Delta$flat & $\Delta$geom \\",
        r"\midrule",
    ]
    for r in rows:
        fr = str(r["flat_rank"]) if r["flat_rank"] else "--"
        gr = str(r["geometry_rank"]) if r["geometry_rank"] else "--"
        hr = str(r["hybrid_rank"]) if r["hybrid_rank"] else "--"
        case_name = _tex_escape(r["case_id"])
        lines.append(
            f"{case_name} & {fr} & {gr} & {hr} "
            f"& {r['top5_hit']} & {r['region_hit']} & {r['relation_helped']} "
            f"& {r['js_dispersion']:.3f} & {r['support_fragmentation']:.2f} "
            f"& {r['hybrid_vs_flat_improvement']} & {r['hybrid_vs_geom_improvement']} {eol}"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="outputs/paper2_synthetic_stress_v10")
    args = parser.parse_args()
    rows = run(args.output_dir)
    print(f"Wrote {len(rows)} synthetic mechanism rows")
    successes = sum(r["mechanism_success"] for r in rows)
    print(f"Mechanism success: {successes}/{len(rows)}")
    for r in rows:
        status = "OK" if r["mechanism_success"] else "FAIL"
        print(f"  [{status}] {r['case_id']}: hybrid rank {r['hybrid_rank']}, "
              f"top-5={r['top5_hit']}, mechanism={r['case_type']}, "
              f"failure={r['failure_mode'] or 'none'}")


if __name__ == "__main__":
    main()
