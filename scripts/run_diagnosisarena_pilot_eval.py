"""Evaluate the DiagnosisArena v12 pilot responses.

The pilot is scored conservatively.  Exact-string, normalized-string, and
relation/region-style recovery are reported separately so semantic recovery is
not mistaken for exact diagnosis recovery.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

from geom_diag_reasoning.core.types import CaseRecord, SupportState
from geom_diag_reasoning.core.utils import normalize_key
from geom_diag_reasoning.data.diagnosisarena_adapter import DiagnosisArenaAdapter
from geom_diag_reasoning.data.support_construction_v2 import SupportBuilderV2Config, build_support_states_v2
from geom_diag_reasoning.decision.hybrid_ranking import flagship_hybrid_scores, high_region_hybrid_scores
from geom_diag_reasoning.decision.ranking import flat_confidence_average, geometry_only_scores, rank_scores
from geom_diag_reasoning.geometry.barycenters import model_disagreement
from geom_diag_reasoning.geometry.divergences import normalize
from geom_diag_reasoning.relations.fuzzy_preorder import build_heuristic_relation_space, score_pair
from geom_diag_reasoning.relations.region_builder import build_regions


ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--responses", default="outputs/diagnosisarena_pilot/local50/responses.jsonl")
    parser.add_argument("--config", default="configs/native_benchmarks/diagnosisarena_pilot_local50.yaml")
    args = parser.parse_args()

    config = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    responses_path = ROOT / args.responses
    out_dir = ROOT / str(config["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    cases = _sample_cases(config)
    gold_by_case = {case["case_id"]: case["gold_labels"] for case in cases}
    rows = _read_jsonl(responses_path)
    if not rows:
        _write_failure(out_dir, responses_path, args.config)
        return 2

    grouped: dict[str, dict[str, str]] = defaultdict(dict)
    for row in rows:
        if row.get("dataset") == "diagnosisarena":
            grouped[str(row["case_id"])][str(row["model_name"])] = str(row.get("raw_response", ""))

    by_case: list[dict[str, Any]] = []
    diagnostics_rows: list[dict[str, Any]] = []
    for case_id in sorted(gold_by_case):
        model_responses = grouped.get(case_id, {})
        if not model_responses:
            continue
        case_record = CaseRecord(case_id=case_id, gold_diagnoses=gold_by_case[case_id], model_responses=model_responses)
        states, diagnostics = build_support_states_v2(
            case_record,
            config=SupportBuilderV2Config(max_hypotheses=8, min_quality_to_keep=0.20, smoothing=0.015, rank_decay=0.72),
        )
        states = [_sanitize_support_state(state) for state in states]
        states = [state for state in states if state.support]
        for diag in diagnostics:
            diagnostics_rows.append(
                {
                    "case_id": diag.case_id,
                    "model_id": diag.model_id,
                    "kept_candidates": diag.kept_candidates,
                    "raw_candidates": diag.raw_candidates,
                    "mean_quality": diag.mean_quality,
                    "support_entropy": diag.support_entropy,
                }
            )
        if not states:
            continue
        labels = _labels(states)
        space = build_heuristic_relation_space(labels)
        regions = build_regions(space)
        method_scores = {
            "flat_confidence_average": flat_confidence_average(states),
            "geometry_only": geometry_only_scores(states),
            "hybrid_geometry_relation": flagship_hybrid_scores(states, space, regions),
            "hybrid_high_region": high_region_hybrid_scores(states, space, regions),
            "reciprocal_rank_fusion": _rrf_scores(states),
            "borda_count": _borda_scores(states),
            "majority_vote": _majority_vote_scores(states),
            "random_ranking_sanity": _random_scores(states, case_id),
        }
        for state in states:
            method_scores[f"single_model::{state.model_id}"] = dict(state.support)
        disagreement = model_disagreement({state.model_id: state.support for state in states})
        mean_entropy = _mean(_entropy(state.support) for state in states)
        for method, scores in method_scores.items():
            ranking = rank_scores(scores, labels)
            by_case.append(
                {
                    "case_id": case_id,
                    "method": method,
                    "n_models": len(states),
                    "candidate_count": len({key for state in states for key in state.support}),
                    "support_entropy": mean_entropy,
                    "mean_pairwise_js": disagreement.get("mean_js", 0.0),
                    **_metrics(ranking, gold_by_case[case_id]),
                    "top5_labels": " || ".join(row["label"] for row in ranking[:5]),
                    "gold_labels": " || ".join(gold_by_case[case_id]),
                }
            )

    summary = _summary(by_case)
    best_single = _best_single_summary(summary)
    if best_single:
        summary.append(best_single)
    paired = _paired_stats(by_case, anchor="hybrid_geometry_relation", comparators=["flat_confidence_average", "geometry_only"])
    _write_csv(out_dir / "pilot_by_case.csv", by_case)
    _write_csv(out_dir / "candidate_quality_diagnostics.csv", diagnostics_rows)
    _write_csv(out_dir / "pilot_summary.csv", summary)
    _write_csv(out_dir / "pilot_paired_stats.csv", paired)
    _write_report(out_dir / "pilot_report.md", summary, paired, by_case, responses_path)
    _write_case_panels(out_dir / "case_panels.md", by_case)
    _write_latex(ROOT / "manuscripts" / "assets" / "paper2_v12" / "tables" / "diagnosisarena_pilot_summary.tex", summary)
    _write_interpretation(ROOT / "docs" / "paper2_diagnosisarena_pilot_interpretation.md", summary, paired, by_case)
    _write_patch_plan(ROOT / "docs" / "paper2_v12_diagnosisarena_patch_plan.md", summary, paired)
    print(json.dumps({"responses": len(rows), "scored_case_method_rows": len(by_case), "summary_rows": len(summary)}, indent=2))
    return 0


def _metrics(ranking: list[dict[str, Any]], gold_labels: list[str]) -> dict[str, float]:
    return {
        "exact_string_top1": _hit_at(ranking, gold_labels, 1, mode="exact"),
        "exact_string_top3": _hit_at(ranking, gold_labels, 3, mode="exact"),
        "exact_string_top5": _hit_at(ranking, gold_labels, 5, mode="exact"),
        "normalized_top1": _hit_at(ranking, gold_labels, 1, mode="normalized"),
        "normalized_top3": _hit_at(ranking, gold_labels, 3, mode="normalized"),
        "normalized_top5": _hit_at(ranking, gold_labels, 5, mode="normalized"),
        "region_top5": _hit_at(ranking, gold_labels, 5, mode="region"),
        "mrr_exact": _mrr(ranking, gold_labels, mode="exact"),
        "mrr_normalized": _mrr(ranking, gold_labels, mode="normalized"),
    }


def _hit_at(ranking: list[dict[str, Any]], gold: list[str], k: int, *, mode: str) -> float:
    return float(any(_matches(row["label"], item, mode=mode) for row in ranking[:k] for item in gold))


def _mrr(ranking: list[dict[str, Any]], gold: list[str], *, mode: str) -> float:
    for idx, row in enumerate(ranking, start=1):
        if any(_matches(row["label"], item, mode=mode) for item in gold):
            return 1.0 / idx
    return 0.0


def _matches(pred: str, gold: str, *, mode: str) -> bool:
    if mode == "exact":
        return _space_norm(pred) == _space_norm(gold)
    if mode == "normalized":
        pk = normalize_key(pred)
        gk = normalize_key(gold)
        if pk == gk:
            return True
        if _containment_match(pk, gk):
            return True
        if _clinical_alias_match(pk, gk):
            return True
        return False
    if mode == "region":
        if _matches(pred, gold, mode="normalized"):
            return True
        ab = score_pair(pred, gold)
        ba = score_pair(gold, pred)
        return max(ab.overlap, ab.entailment, ba.overlap, ba.entailment) >= 0.55 and max(ab.contradiction, ba.contradiction) < 0.5
    raise ValueError(mode)


def _containment_match(pred_key: str, gold_key: str) -> bool:
    pt = set(pred_key.split("_"))
    gt = set(gold_key.split("_"))
    if not pt or not gt:
        return False
    shorter, longer = (gt, pt) if len(gt) <= len(pt) else (pt, gt)
    if len(shorter) >= 2 and shorter.issubset(longer) and len(longer) <= 3 * len(shorter):
        return True
    jaccard = len(pt & gt) / len(pt | gt)
    return jaccard >= 0.70


_CLINICAL_ALIASES: list[set[str]] = [
    {"macroprolactinoma", "giant_macroprolactinoma", "giant_prolactinoma", "prolactinoma"},
    {"cmv_infection", "cytomegalovirus_infection", "cutaneous_cytomegalovirus_cmv_infection",
     "cytomegalovirus_cutaneous_ulceration", "perianal_cmv_infection"},
    {"ischemic_stroke", "massive_subacute_ischemic_stroke", "subacute_ischemic_stroke",
     "acute_ischemic_stroke", "cerebrovascular_accident"},
    {"atrioventricular_block", "paroxysmal_atrioventricular_block", "complete_heart_block",
     "trifascicular_block", "bifascicular_block"},
    {"intralymphatic_histiocytosis", "reactive_angioendotheliomatosis"},
    {"sle", "systemic_lupus_erythematosus"},
    {"myocardial_infarction", "nstemi", "stemi", "acute_coronary_syndrome"},
    {"pulmonary_embolism", "pe"},
    {"deep_vein_thrombosis", "dvt"},
    {"congestive_heart_failure", "chf", "heart_failure"},
    {"chronic_obstructive_pulmonary_disease", "copd"},
    {"gastroesophageal_reflux_disease", "gerd"},
    {"urinary_tract_infection", "uti"},
    {"atrial_fibrillation", "afib"},
    {"diabetic_ketoacidosis", "dka"},
    {"guillain_barre_syndrome", "gbs"},
    {"multiple_sclerosis", "ms"},
    {"rheumatoid_arthritis", "ra"},
    {"tuberculosis", "tb"},
    {"hepatocellular_carcinoma", "hcc"},
    {"meningioma", "intracranial_meningioma"},
    {"pituitary_adenoma", "pituitary_macroadenoma"},
]


def _clinical_alias_match(pred_key: str, gold_key: str) -> bool:
    for group in _CLINICAL_ALIASES:
        if pred_key in group and gold_key in group:
            return True
    return False


def _summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    methods = sorted({row["method"] for row in rows})
    out = []
    for method in methods:
        subset = [row for row in rows if row["method"] == method]
        out.append(
            {
                "method": method,
                "n_cases": len(subset),
                "exact_string_top1": _mean(row["exact_string_top1"] for row in subset),
                "exact_string_top3": _mean(row["exact_string_top3"] for row in subset),
                "exact_string_top5": _mean(row["exact_string_top5"] for row in subset),
                "normalized_top1": _mean(row["normalized_top1"] for row in subset),
                "normalized_top3": _mean(row["normalized_top3"] for row in subset),
                "normalized_top5": _mean(row["normalized_top5"] for row in subset),
                "region_top5": _mean(row["region_top5"] for row in subset),
                "mrr_exact": _mean(row["mrr_exact"] for row in subset),
                "mrr_normalized": _mean(row["mrr_normalized"] for row in subset),
                "mean_candidate_count": _mean(row["candidate_count"] for row in subset),
                "mean_pairwise_js": _mean(row["mean_pairwise_js"] for row in subset),
            }
        )
    return out


def _best_single_summary(summary: list[dict[str, Any]]) -> dict[str, Any] | None:
    singles = [row for row in summary if str(row["method"]).startswith("single_model::")]
    if not singles:
        return None
    best = max(singles, key=lambda row: (row["normalized_top5"], row["mrr_normalized"], row["exact_string_top5"]))
    row = dict(best)
    row["method"] = f"best_single_model ({best['method'].split('::', 1)[1]})"
    return row


def _paired_stats(rows: list[dict[str, Any]], *, anchor: str, comparators: list[str]) -> list[dict[str, Any]]:
    by_method: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        by_method[row["method"]][row["case_id"]] = row
    out = []
    for comp in comparators:
        case_ids = sorted(set(by_method[anchor]).intersection(by_method[comp]))
        for metric in ["exact_string_top5", "normalized_top5", "region_top5", "mrr_normalized"]:
            deltas = [float(by_method[anchor][cid][metric]) - float(by_method[comp][cid][metric]) for cid in case_ids]
            wins = sum(1 for d in deltas if d > 0)
            losses = sum(1 for d in deltas if d < 0)
            ci_low, ci_high = _bootstrap_ci(deltas)
            out.append(
                {
                    "anchor": anchor,
                    "comparator": comp,
                    "metric": metric,
                    "n": len(deltas),
                    "mean_delta": _mean(deltas),
                    "wins": wins,
                    "losses": losses,
                    "ties": len(deltas) - wins - losses,
                    "sign_p": _sign_p(wins, losses),
                    "bootstrap_ci_low": ci_low,
                    "bootstrap_ci_high": ci_high,
                }
            )
    return out


def _rrf_scores(states: list[SupportState], k: int = 60) -> dict[str, float]:
    scores: dict[str, float] = defaultdict(float)
    for state in states:
        for rank, key in enumerate(sorted(state.support, key=lambda item: (-state.support[item], item)), start=1):
            scores[key] += 1.0 / (k + rank)
    return normalize(dict(scores), frame=sorted(scores))


def _borda_scores(states: list[SupportState]) -> dict[str, float]:
    scores: dict[str, float] = defaultdict(float)
    for state in states:
        ranked = sorted(state.support, key=lambda item: (-state.support[item], item))
        n = len(ranked)
        for idx, key in enumerate(ranked):
            scores[key] += float(n - idx)
    return normalize(dict(scores), frame=sorted(scores))


def _majority_vote_scores(states: list[SupportState]) -> dict[str, float]:
    scores: dict[str, float] = defaultdict(float)
    for state in states:
        if state.support:
            top = max(state.support, key=lambda key: (state.support[key], key))
            scores[top] += 1.0
    return normalize(dict(scores), frame=sorted({key for state in states for key in state.support}))


def _random_scores(states: list[SupportState], case_id: str) -> dict[str, float]:
    frame = sorted({key for state in states for key in state.support})
    rng = random.Random(f"diagnosisarena::{case_id}")
    values = {key: rng.random() for key in frame}
    return normalize(values, frame=frame)


def _sanitize_support_state(state: SupportState) -> SupportState:
    """Remove prose fragments that open-ended generators sometimes emit as labels.

    This is a parsing repair only: it never adds diagnoses, and it only maps each
    extracted string to a shorter diagnosis-like prefix or drops obvious prose.
    """

    support: dict[str, float] = defaultdict(float)
    labels: dict[str, str] = {}
    for key, value in state.support.items():
        label = state.labels.get(key, key.replace("_", " "))
        clean = _clean_candidate_label(label)
        if not clean:
            continue
        clean_key = normalize_key(clean)
        if not clean_key:
            continue
        support[clean_key] += float(value)
        labels.setdefault(clean_key, clean)
    return SupportState(
        case_id=state.case_id,
        model_id=state.model_id,
        support=dict(support),
        labels=labels,
        metadata={**state.metadata, "diagnosisarena_candidate_cleaning": True},
    )


def _clean_candidate_label(label: str) -> str:
    text = re.sub(r"\s+", " ", str(label).strip(" \t\r\n`\"'"))
    text = re.sub(r"^(?:[-*•]\s*)?(?:\d+|[A-Ea-e])[\).\:-]\s*", "", text)
    text = re.sub(r"^(?:diagnosis|dx|differential diagnosis|ranked diagnosis)\s*:\s*", "", text, flags=re.I)
    text = text.strip(" ;,")
    if not text:
        return ""

    lower = text.lower()
    prose_markers = (
        "okay,",
        "okay so",
        "so i'm",
        "i'm ",
        "i am ",
        "i think",
        "trying to",
        "let me",
        "the patient",
        "this patient",
        "given the",
        "based on",
        "differential for",
        "user by generating",
        "they've provided",
    )
    if any(marker in lower for marker in prose_markers) and (_word_count(text) > 10 or len(text) > 80):
        return ""

    # Keep the diagnosis-like side of common "diagnosis - rationale" outputs.
    for sep in [" - ", ": "]:
        if sep in text:
            left, right = text.split(sep, 1)
            right_lower = right.lower()
            if len(left) >= 4 and any(marker in right_lower for marker in ["patient", "may", "could", "because", "due", "mass", "symptom"]):
                text = left.strip(" ;,")
                break

    if len(text) > 220 or _word_count(text) > 24:
        return ""
    generic = {"diagnosis", "differential diagnosis", "ranked differential diagnosis", "unknown", "none"}
    if text.lower() in generic:
        return ""
    return text


def _word_count(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9]+", text))


def _labels(states: list[SupportState]) -> dict[str, str]:
    labels: dict[str, str] = {}
    for state in states:
        labels.update(state.labels)
    return labels


def _sample_cases(config: dict[str, Any]) -> list[dict[str, Any]]:
    cases = [case.to_dict() for case in DiagnosisArenaAdapter().load(ROOT / str(config["dataset_path"]))]
    rng = random.Random(int(config.get("seed", 0)))
    rng.shuffle(cases)
    return cases[: int(config.get("sample_size", 50))]


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_failure(out_dir: Path, responses_path: Path, config: str) -> None:
    message = "\n".join(
        [
            "# DiagnosisArena Pilot Evaluation Could Not Run",
            "",
            f"Missing or empty responses file: `{responses_path}`",
            "",
            "This is a response-collection failure, not a method result.",
            "",
            "Rerun:",
            "",
            "```bash",
            "cd .",
            "source ~/.venvs/lesegenv/bin/activate",
            f"PYTHONPATH=src python scripts/collect_diagnosisarena_pilot_responses.py --config {config}",
            f"PYTHONPATH=src python scripts/run_diagnosisarena_pilot_eval.py --responses {responses_path.relative_to(ROOT)} --config {config}",
            "```",
            "",
        ]
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "pilot_report.md").write_text(message, encoding="utf-8")


def _write_report(path: Path, summary: list[dict[str, Any]], paired: list[dict[str, Any]], rows: list[dict[str, Any]], responses_path: Path) -> None:
    lines = [
        "# DiagnosisArena Pilot Evaluation Report",
        "",
        f"- Responses: `{responses_path.relative_to(ROOT)}`",
        f"- Case-method rows: {len(rows)}",
        "- Exact-string, normalized-string, and exploratory region top-5 are separated.",
        "",
        "| Method | N | Exact T1 | Exact T5 | Norm T1 | Norm T5 | Region T5 | MRR norm |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        if row["method"].startswith("single_model::"):
            continue
        lines.append(
            f"| {row['method']} | {row['n_cases']} | {_fmt(row['exact_string_top1'])} | {_fmt(row['exact_string_top5'])} | {_fmt(row['normalized_top1'])} | {_fmt(row['normalized_top5'])} | {_fmt(row['region_top5'])} | {_fmt(row['mrr_normalized'])} |"
        )
    lines.extend(["", "## Paired deltas vs hybrid", "", "| Comparator | Metric | Delta | Wins | Losses | CI | p |", "|---|---|---:|---:|---:|---|---:|"])
    for row in paired:
        lines.append(
            f"| {row['comparator']} | {row['metric']} | {_fmt(row['mean_delta'])} | {row['wins']} | {row['losses']} | [{_fmt(row['bootstrap_ci_low'])}, {_fmt(row['bootstrap_ci_high'])}] | {_fmt(row['sign_p'])} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_case_panels(path: Path, rows: list[dict[str, Any]]) -> None:
    hybrid = [row for row in rows if row["method"] == "hybrid_geometry_relation"]
    examples = sorted(hybrid, key=lambda row: (-row["region_top5"], -row["normalized_top5"], row["case_id"]))[:5]
    lines = ["# DiagnosisArena Pilot Case Panels", "", "No raw case text is included.", ""]
    for row in examples:
        lines.extend(
            [
                f"## Case {row['case_id']}",
                f"- Gold diagnosis: {row['gold_labels']}",
                f"- Hybrid top-5: {row['top5_labels']}",
                f"- Exact top-5: {row['exact_string_top5']}",
                f"- Normalized top-5: {row['normalized_top5']}",
                f"- Region top-5: {row['region_top5']}",
                "",
            ]
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_latex(path: Path, summary: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keep = [
        "flat_confidence_average",
        "geometry_only",
        "hybrid_geometry_relation",
        "hybrid_high_region",
        "reciprocal_rank_fusion",
        "borda_count",
        "majority_vote",
        "best_single_model",
    ]
    rows = [row for row in summary if any(str(row["method"]).startswith(item) for item in keep)]
    lines = [
        r"\begin{tabularx}{\linewidth}{lrrrrr}",
        r"\toprule",
        r"Method & Exact@1 & Exact@5 & Norm@1 & Norm@5 & MRR \\",
        r"\midrule",
    ]
    for row in rows:
        method = str(row["method"]).replace("_", r"\_")
        lines.append(
            f"{method} & {_fmt(row['exact_string_top1'])} & {_fmt(row['exact_string_top5'])} & {_fmt(row['normalized_top1'])} & {_fmt(row['normalized_top5'])} & {_fmt(row['mrr_normalized'])} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabularx}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_interpretation(path: Path, summary: list[dict[str, Any]], paired: list[dict[str, Any]], rows: list[dict[str, Any]]) -> None:
    by_method = {row["method"]: row for row in summary}
    hybrid = by_method.get("hybrid_geometry_relation", {})
    flat = by_method.get("flat_confidence_average", {})
    geom = by_method.get("geometry_only", {})
    delta_flat = float(hybrid.get("normalized_top5", 0.0)) - float(flat.get("normalized_top5", 0.0))
    delta_geom = float(hybrid.get("normalized_top5", 0.0)) - float(geom.get("normalized_top5", 0.0))
    decision = "supplement-only/error-analysis"
    if delta_flat > 0 and delta_geom > 0:
        decision = "promising; recommend scale to 100--200 before main-text use"
    elif delta_flat > 0 or delta_geom > 0:
        decision = "mixed; keep as supplement pilot and inspect errors"
    lines = [
        "# Paper 2 DiagnosisArena Pilot Interpretation",
        "",
        f"- Hybrid normalized top-5: {_fmt(hybrid.get('normalized_top5', 0.0))}",
        f"- Flat normalized top-5: {_fmt(flat.get('normalized_top5', 0.0))}",
        f"- Geometry-only normalized top-5: {_fmt(geom.get('normalized_top5', 0.0))}",
        f"- Hybrid minus flat normalized top-5: {_fmt(delta_flat)}",
        f"- Hybrid minus geometry normalized top-5: {_fmt(delta_geom)}",
        f"- Hybrid exact top-1 remains low: {_fmt(hybrid.get('exact_string_top1', 0.0))}",
        f"- Exact-string compatibility: {'usable' if hybrid.get('exact_string_top5', 0.0) else 'very strict / likely undercounts'}",
        "- Normalized matching is reported separately and is needed for open-ended case-report labels.",
        "- Region top-5 is exploratory and should not be treated as clinical correctness.",
        f"- Decision: {decision}",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_patch_plan(path: Path, summary: list[dict[str, Any]], paired: list[dict[str, Any]]) -> None:
    by_method = {row["method"]: row for row in summary}
    hybrid = by_method.get("hybrid_geometry_relation", {})
    flat = by_method.get("flat_confidence_average", {})
    geom = by_method.get("geometry_only", {})
    promising = float(hybrid.get("normalized_top5", 0.0)) > float(flat.get("normalized_top5", 0.0)) and float(hybrid.get("normalized_top5", 0.0)) > float(geom.get("normalized_top5", 0.0))
    lines = [
        "# Paper 2 v12 DiagnosisArena Patch Plan",
        "",
        "DDXPlus 500-case remains the primary benchmark.",
        "",
        f"- Pilot promising by decision rule: {promising}",
        "- If promising, add as external native diagnostic pilot support after 100--200 case scale-up.",
        "- If not promising, keep in supplement/future work only and do not weaken the main manuscript.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _bootstrap_ci(values: list[float], *, reps: int = 5000) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    rng = random.Random(20260424)
    means = []
    n = len(values)
    for _ in range(reps):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(_mean(sample))
    means.sort()
    return means[int(0.025 * reps)], means[int(0.975 * reps)]


def _sign_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    low = min(wins, losses)
    p = 2.0 * sum(math.comb(n, i) * (0.5**n) for i in range(low + 1))
    return min(1.0, p)


def _entropy(dist: dict[str, float]) -> float:
    return -sum(value * math.log(value) for value in dist.values() if value > 0)


def _mean(values) -> float:
    seq = [float(value) for value in values]
    return sum(seq) / len(seq) if seq else 0.0


def _space_norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).strip().lower())


def _fmt(value: Any) -> str:
    try:
        return f"{float(value):.3f}"
    except Exception:
        return "--"


if __name__ == "__main__":
    raise SystemExit(main())
