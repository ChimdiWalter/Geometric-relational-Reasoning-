"""Paper 2 v3 analysis helpers and manuscript-facing exports.

This module is intentionally additive. It packages existing geometry-first
artifacts into a stronger NeurIPS-facing layer, and adds a small amount of
rerun logic where the current repository can honestly support it without
calling external APIs or importing Concerted Abduction internals.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from random import Random
from typing import Any
import json
import math
import shutil

from geom_diag_reasoning.analysis.disagreement import case_disagreement_summary, pairwise_divergence_matrix
from geom_diag_reasoning.analysis.paired_stats import compare_many, paired_comparison
from geom_diag_reasoning.analysis.paper2_assets import (
    PALETTE,
    copy_asset,
    read_csv_rows,
    write_latex_table,
    write_markdown_table,
)
from geom_diag_reasoning.analysis.paper2_neurips import (
    DISAGREEMENT_INTERPRETATIONS,
    DISAGREEMENT_LABELS,
    METHOD_LABELS,
    classify_disagreement_rows,
    disagreement_count_rows,
    disagreement_method_rows,
)
from geom_diag_reasoning.analysis.summaries import summarize_methods
from geom_diag_reasoning.core.types import CaseRecord, RelationEdge, RelationSpace, SupportState
from geom_diag_reasoning.core.utils import ensure_dir, normalize_key, read_csv, read_jsonl, safe_float, write_csv, write_json
from geom_diag_reasoning.data.adapters import load_frozen_cases
from geom_diag_reasoning.data.support_construction import SupportBuilderConfig, build_support_states
from geom_diag_reasoning.data.support_construction_v2 import SupportBuilderV2Config, build_support_states_v2
from geom_diag_reasoning.decision.escalation import escalation_summary
from geom_diag_reasoning.decision.hybrid_ranking import (
    FLAGSHIP_HYBRID_WEIGHTS,
    HybridWeights,
    high_region_hybrid_scores,
    weighted_hybrid_scores,
)
from geom_diag_reasoning.decision.ranking import (
    flat_confidence_average,
    geometry_only_scores,
    quotient_region_scores,
    rank_scores,
)
from geom_diag_reasoning.evaluation.clinical_region_metrics import region_recovery_metrics
from geom_diag_reasoning.evaluation.exact_metrics import ranking_metrics
from geom_diag_reasoning.experiments.run_frozen_llm_subset import run as run_frozen_subset
from geom_diag_reasoning.relations.fuzzy_preorder import build_heuristic_relation_space
from geom_diag_reasoning.relations.region_builder import RegionBuildConfig, RegionBuildResult, build_regions


DEFAULT_EQ_THRESHOLDS = (0.82, 0.86, 0.90)
DEFAULT_OV_THRESHOLDS = (0.72, 0.78, 0.84)


@dataclass(frozen=True)
class RunDefaults:
    case_jsonl: str
    concerted_metrics_csv: str
    limit: int | None
    support_builder: str


def load_run_defaults(run_dir: str | Path) -> RunDefaults:
    """Infer case paths and defaults from an existing run manifest."""
    manifest_path = Path(run_dir) / "frozen_manifest.json"
    if manifest_path.exists():
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        return RunDefaults(
            case_jsonl=str(payload.get("case_jsonl", "data/data/ddxplus_subset_test_100_mixed_responses.jsonl")),
            concerted_metrics_csv=str(
                payload.get("concerted_metrics_csv", "data/outputs/ranking_failure_analysis_v5/per_case_method_metrics.csv")
            ),
            limit=int(payload["n_cases_loaded"]) if payload.get("n_cases_loaded") else None,
            support_builder=str(payload.get("support_builder", "v1")),
        )
    return RunDefaults(
        case_jsonl="data/data/ddxplus_subset_test_100_mixed_responses.jsonl",
        concerted_metrics_csv="data/outputs/ranking_failure_analysis_v5/per_case_method_metrics.csv",
        limit=100,
        support_builder="v1",
    )


def scan_scale_feasibility(repo_root: str | Path) -> list[dict[str, str]]:
    """Scan larger-run candidates available from local artifacts."""
    root = Path(repo_root)
    candidates = [
        ("mixed_100_cached", root / "data/data/ddxplus_subset_test_100_mixed_responses.jsonl"),
        ("mixed_10_cached", root / "data/data/ddxplus_subset_test_10_mixed_responses.jsonl"),
        ("local_100_cached", root / "data/data/ddxplus_subset_test_100_local_responses.jsonl"),
        ("open_weight_250_cached", root / "data/data/paper1_confirmation_250_open_weight_responses.jsonl"),
        ("open_weight_500_planned", root / "data/data/paper1_confirmation_500_open_weight_responses.jsonl"),
        ("ddxplus_cases_raw", root / "data/data/ddxplus_cases.jsonl"),
        ("paper1_500_response_log_partial", root / "data/outputs/paper1_open_weight_confirmation/model_responses_500.jsonl"),
        ("paper1_250_concerted_metrics", root / "data/outputs/paper1_confirmation_250/ddxplus_metrics.csv"),
    ]

    rows: list[dict[str, str]] = []
    for name, path in candidates:
        record = {
            "candidate": name,
            "path": str(path),
            "exists": "yes" if path.exists() else "no",
            "kind": "unknown",
            "cases": "0",
            "mean_models_per_case": "0.0",
            "has_model_responses": "no",
            "adapter_compatible": "no",
            "proprietary_api_required": "n/a",
            "notes": "",
        }
        if not path.exists():
            record["notes"] = "missing artifact"
            rows.append(record)
            continue
        if path.suffix == ".jsonl":
            payload, total_rows = _sample_jsonl(path)
            record["kind"] = "case_jsonl"
            record["cases"] = str(total_rows)
            if payload and "model_responses" in payload[0]:
                model_counts = [len((row.get("model_responses") or {})) for row in payload]
                record["mean_models_per_case"] = f"{sum(model_counts) / len(model_counts):.2f}"
                has_responses = any(model_counts)
                record["has_model_responses"] = "yes" if has_responses else "no"
                adapter_ok = has_responses and all("case_id" in row and "model_responses" in row for row in payload[: min(3, len(payload))])
                record["adapter_compatible"] = "yes" if adapter_ok else "no"
                families = sorted({family for row in payload for family in (row.get("model_responses") or {})})
                if not has_responses:
                    record["proprietary_api_required"] = "yes"
                    record["notes"] = "raw case JSONL; responses still need to be collected"
                elif any("openai" in family or "anthropic" in family for family in families):
                    record["proprietary_api_required"] = "no"
                    record["notes"] = "cached mixed-response file already contains proprietary outputs"
                elif record["adapter_compatible"] == "yes":
                    record["proprietary_api_required"] = "no"
                    record["notes"] = "cached open-weight response file"
            elif payload and {"model_id", "prompt", "raw_text"} <= set(payload[0]):
                record["kind"] = "raw_response_log"
                record["has_model_responses"] = "yes"
                record["adapter_compatible"] = "no"
                record["proprietary_api_required"] = "no"
                record["notes"] = "raw response log exists, but case-level merge into adapter format is still required"
            else:
                record["notes"] = "raw cases only; no model responses yet"
                record["proprietary_api_required"] = "yes"
        elif path.suffix == ".csv":
            record["kind"] = "metrics_csv"
            csv_rows = read_csv(path)
            case_ids = {row.get("case_id", "") for row in csv_rows if row.get("case_id", "")}
            record["cases"] = str(len(case_ids))
            record["notes"] = "per-case Concerted-style metrics; usable as imported baseline if paired responses exist"
            record["proprietary_api_required"] = "no"
        else:
            record["kind"] = "raw_log"
            payload = read_jsonl(path)
            record["cases"] = str(len(payload))
            record["notes"] = "raw model response log; not directly adapter-ready without case-level merge"
            record["proprietary_api_required"] = "no"
        rows.append(record)
    return rows


def write_scale_feasibility_report(
    *,
    repo_root: str | Path,
    output_dir: str | Path,
) -> dict[str, str]:
    """Write the v3 scale-feasibility report."""
    output = ensure_dir(output_dir)
    rows = scan_scale_feasibility(repo_root)
    write_csv(output / "scale_feasibility.csv", rows)
    feasible_commands = [
        {
            "label": "250-case open-weight confirmation",
            "command": "PYTHONPATH=src python -m geom_diag_reasoning.experiments.run_frozen_llm_subset --case-jsonl data/data/paper1_confirmation_250_open_weight_responses.jsonl --concerted-metrics-csv data/outputs/paper1_confirmation_250/ddxplus_metrics.csv --output-dir outputs/paper2_open_weight_confirmation --limit 250",
            "status": "feasible_now",
        },
        {
            "label": "500-case open-weight confirmation",
            "command": "Finish data/paper1_confirmation_500_open_weight_responses.jsonl, then rerun the same frozen-subset command with --limit 500 and outputs/paper2_confirmation_500.",
            "status": "blocked_by_missing_case_jsonl",
        },
        {
            "label": "250-case mixed proprietary confirmation",
            "command": "Would require a cached mixed-response JSONL or new proprietary API collection; not runnable from current standalone artifacts.",
            "status": "blocked_by_missing_cached_responses",
        },
    ]
    write_csv(output / "feasible_commands.csv", feasible_commands)
    lines = [
        "# Paper 2 Scale Feasibility",
        "",
        "## Candidate Artifacts",
        "",
    ]
    for row in rows:
        lines.extend(
            [
                f"### {row['candidate']}",
                "",
                f"- path: `{row['path']}`",
                f"- exists: {row['exists']}",
                f"- cases: {row['cases']}",
                f"- mean models per case: {row['mean_models_per_case']}",
                f"- has model responses: {row['has_model_responses']}",
                f"- adapter compatible: {row['adapter_compatible']}",
                f"- proprietary API required: {row['proprietary_api_required']}",
                f"- notes: {row['notes']}",
                "",
            ]
        )
    lines.extend(
        [
            "## Feasible Larger Runs Without New API Spend",
            "",
            "- A `250`-case open-weight confirmation is feasible now from `paper1_confirmation_250_open_weight_responses.jsonl` plus the paired `paper1_confirmation_250/ddxplus_metrics.csv` file for the imported Concerted baseline.",
            "- A `500`-case open-weight confirmation is not yet adapter-ready because the merged case-level JSONL does not exist yet, even though a partial raw response log is present.",
            "- A larger mixed proprietary confirmation is not currently feasible from cached standalone artifacts alone.",
            "",
            "## Exact Commands",
            "",
        ]
    )
    for row in feasible_commands:
        lines.append(f"- `{row['label']}` ({row['status']}): `{row['command']}`")
    report_path = output / "scale_feasibility_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "report_md": str(report_path),
        "scale_csv": str(output / "scale_feasibility.csv"),
        "commands_csv": str(output / "feasible_commands.csv"),
    }


def _sample_jsonl(path: str | Path, *, sample_size: int = 3) -> tuple[list[dict[str, Any]], int]:
    """Stream a JSONL file once, returning a small sample plus exact row count."""
    sample: list[dict[str, Any]] = []
    total = 0
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            total += 1
            if len(sample) < sample_size:
                sample.append(json.loads(line))
    return sample, total


def export_method_diagram(
    *,
    output_svg: str | Path,
) -> str:
    """Write a dependency-light SVG method diagram."""
    target = Path(output_svg)
    target.parent.mkdir(parents=True, exist_ok=True)
    width = 1260
    height = 760
    box_w = 300
    box_h = 70
    center_x = 470
    top_y = 38
    style = """
<style>
text { font-family: 'Helvetica', 'Arial', sans-serif; fill: #1f1f1f; }
.title { font-size: 26px; font-weight: 700; }
.label { font-size: 15px; font-weight: 700; }
.small { font-size: 13px; fill: #344045; }
.box { rx: 14; ry: 14; stroke-width: 2; }
.arrow { stroke: #52616b; stroke-width: 2.4; fill: none; marker-end: url(#arrow); }
</style>
""".strip()

    geometry_color = "#dff2f6"
    relation_color = "#f4ead7"
    hybrid_color = "#e2efe3"
    output_color = "#efe4f7"

    def rect(x: int, y: int, w: int, h: int, fill: str, stroke: str, label: str, detail: str) -> str:
        return (
            f'<rect class="box" x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" stroke="{stroke}"/>'
            f'<text class="label" x="{x + 18}" y="{y + 28}">{_svg_escape(label)}</text>'
            f'<text class="small" x="{x + 18}" y="{y + 50}">{_svg_escape(detail)}</text>'
        )

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<defs><marker id="arrow" viewBox="0 0 10 10" refX="7.5" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="#52616b"/></marker></defs>',
        style,
        '<rect width="100%" height="100%" fill="#fbfaf6"/>',
        '<text class="title" x="38" y="42">Paper 2 Method Diagram: Geometric-Relational Diagnosis Spaces</text>',
        '<text class="small" x="38" y="66">Geometry path, relation path, hybrid decision layer, and paper-facing outputs.</text>',
    ]
    stages = [
        (center_x, top_y + 45, box_w, box_h, "#f3efe4", "#b9a27b", "Raw multi-LLM diagnostic responses", "Free-text differentials from diverse model families"),
        (center_x, top_y + 145, box_w, box_h, geometry_color, "#1f7a8c", "Support-state construction", "Quality-aware parsing, alias handling, support weighting"),
        (center_x, top_y + 245, box_w, box_h, geometry_color, "#1f7a8c", "Case-specific diagnosis simplex Δ(Θx)", "Model-induced support states on a shared frame"),
        (190, top_y + 355, box_w, box_h, geometry_color, "#1f7a8c", "Information-geometric summaries", "Barycenters, divergence geometry, disagreement"),
        (750, top_y + 355, box_w, box_h, relation_color, "#a36f1f", "Enriched relational diagnosis space", "Equivalence, overlap, subsumption, contradiction"),
        (750, top_y + 455, box_w, box_h, relation_color, "#a36f1f", "Quotient / diagnostic regions", "Conservative region construction over related diagnoses"),
        (center_x, top_y + 565, box_w, box_h, hybrid_color, "#4f7c4d", "Hybrid geometry + relation ranking", "Flagship method: consensus + region + compatibility + borrowing"),
        (center_x, top_y + 665, box_w, box_h, output_color, "#7a5c99", "Exact ranking + region recovery + disagreement diagnostics", "Paper-facing outputs and clinical interpretation"),
    ]
    for item in stages:
        parts.append(rect(*item))

    arrow_segments = [
        (center_x + box_w / 2, top_y + 115, center_x + box_w / 2, top_y + 145),
        (center_x + box_w / 2, top_y + 215, center_x + box_w / 2, top_y + 245),
        (center_x + box_w / 2, top_y + 315, 340, top_y + 355),
        (center_x + box_w / 2, top_y + 315, 900, top_y + 355),
        (900, top_y + 425, 900, top_y + 455),
        (340, top_y + 425, center_x + box_w / 2, top_y + 565),
        (900, top_y + 525, center_x + box_w / 2, top_y + 565),
        (center_x + box_w / 2, top_y + 635, center_x + box_w / 2, top_y + 665),
    ]
    for x1, y1, x2, y2 in arrow_segments:
        parts.append(f'<path class="arrow" d="M {x1:.1f} {y1:.1f} L {x2:.1f} {y2:.1f}"/>')

    parts.extend(
        [
            '<rect x="38" y="660" width="16" height="16" fill="#dff2f6" stroke="#1f7a8c"/>',
            '<text class="small" x="64" y="673">Geometry path</text>',
            '<rect x="180" y="660" width="16" height="16" fill="#f4ead7" stroke="#a36f1f"/>',
            '<text class="small" x="206" y="673">Relation path</text>',
            '<rect x="320" y="660" width="16" height="16" fill="#e2efe3" stroke="#4f7c4d"/>',
            '<text class="small" x="346" y="673">Hybrid decision layer</text>',
            '<rect x="505" y="660" width="16" height="16" fill="#efe4f7" stroke="#7a5c99"/>',
            '<text class="small" x="531" y="673">Outputs / evaluation</text>',
            "</svg>",
        ]
    )
    target.write_text("\n".join(parts) + "\n", encoding="utf-8")
    return str(target)


def _prepare_case_context(
    case: CaseRecord,
    *,
    support_builder: str,
    equivalence_threshold: float,
    overlap_threshold: float,
    include_subsumption: bool = False,
) -> tuple[list[SupportState], dict[str, str], RelationSpace, RegionBuildResult]:
    if support_builder == "v2":
        states, _ = build_support_states_v2(case, config=SupportBuilderV2Config(max_hypotheses=8))
    else:
        states, _ = build_support_states(case, config=SupportBuilderConfig(max_hypotheses=8))
    labels = _labels_for_case(case, states)
    space = build_heuristic_relation_space(labels)
    regions = build_regions(
        space,
        config=RegionBuildConfig(
            equivalence_threshold=equivalence_threshold,
            symmetric_overlap_threshold=overlap_threshold,
            include_subsumption=include_subsumption,
        ),
    )
    return states, labels, space, regions


def _labels_for_case(case: CaseRecord, states: list[SupportState]) -> dict[str, str]:
    labels = {key: label for state in states for key, label in state.labels.items()}
    for label in case.gold_diagnoses:
        labels.setdefault(normalize_key(label), label)
    return labels


def _evaluate_methods_for_case(
    case: CaseRecord,
    states: list[SupportState],
    labels: dict[str, str],
    space: RelationSpace,
    regions: RegionBuildResult,
    method_scores: dict[str, dict[str, float]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    disagreement = case_disagreement_summary(states, space, regions)
    metric_rows: list[dict[str, Any]] = []
    ranking_rows: list[dict[str, Any]] = []
    top_region_recovered = False
    for method, scores in method_scores.items():
        ranking = rank_scores(scores, labels)
        exact = ranking_metrics(ranking, case.gold_diagnoses)
        region = region_recovery_metrics(ranking, case.gold_diagnoses, regions.node_to_region, regions.regions)
        top_region_recovered = top_region_recovered or bool(region["region_top_1"])
        metric_rows.append(
            {
                "case_id": case.case_id,
                "method": method,
                **exact,
                **region,
                **disagreement,
            }
        )
        for row in ranking[:8]:
            ranking_rows.append({"case_id": case.case_id, "method": method, **row})
    disagreement_row = {
        "case_id": case.case_id,
        **disagreement,
        **escalation_summary(disagreement, top_region_recovered=top_region_recovered),
        "num_regions": len(regions.regions),
        "num_merges": len(regions.merge_records),
        "mean_region_size": (sum(len(region.members) for region in regions.regions) / len(regions.regions)) if regions.regions else 0.0,
        "max_region_size": max((len(region.members) for region in regions.regions), default=0),
    }
    return metric_rows, ranking_rows, disagreement_row


def _randomized_relation_space(space: RelationSpace, *, seed: int) -> RelationSpace:
    rng = Random(seed)
    keys = list(space.edges)
    edges = list(space.edges.values())
    if len(edges) < 2:
        return space
    shuffled = list(edges)
    rng.shuffle(shuffled)
    out = RelationSpace(nodes=dict(space.nodes))
    for (source, target), edge in zip(keys, shuffled, strict=True):
        out.add(
            RelationEdge(
                source=source,
                target=target,
                relation=edge.relation,
                entailment=edge.entailment,
                overlap=edge.overlap,
                contradiction=edge.contradiction,
                confidence=edge.confidence,
                evidence=f"randomized::{edge.evidence}",
            )
        )
    return out


def _shuffled_label_relation_space(labels: dict[str, str], *, seed: int) -> RelationSpace:
    rng = Random(seed)
    keys = sorted(labels)
    values = [labels[key] for key in keys]
    rng.shuffle(values)
    return build_heuristic_relation_space({key: value for key, value in zip(keys, values, strict=True)})


def _perturb_support_states(states: list[SupportState], *, seed: int, epsilon: float = 0.03) -> list[SupportState]:
    rng = Random(seed)
    perturbed: list[SupportState] = []
    for state in states:
        raw = {}
        for key, value in state.support.items():
            raw[key] = max(1e-6, value + rng.uniform(-epsilon, epsilon))
        total = sum(raw.values())
        raw = {key: value / total for key, value in raw.items()}
        perturbed.append(SupportState(case_id=state.case_id, model_id=state.model_id, support=raw, labels=dict(state.labels), metadata=dict(state.metadata)))
    return perturbed


def _variant_method_scores(
    *,
    states: list[SupportState],
    labels: dict[str, str],
    space: RelationSpace,
    regions: RegionBuildResult,
    seed: int = 13,
) -> dict[str, dict[str, float]]:
    shuffled_space = _shuffled_label_relation_space(labels, seed=seed)
    shuffled_regions = build_regions(
        shuffled_space,
        config=RegionBuildConfig(
            equivalence_threshold=regions.metadata["config"]["equivalence_threshold"],
            symmetric_overlap_threshold=regions.metadata["config"]["symmetric_overlap_threshold"],
            include_subsumption=regions.metadata["config"]["include_subsumption"],
        ),
    )
    randomized_space = _randomized_relation_space(space, seed=seed)
    randomized_regions = build_regions(
        randomized_space,
        config=RegionBuildConfig(
            equivalence_threshold=regions.metadata["config"]["equivalence_threshold"],
            symmetric_overlap_threshold=regions.metadata["config"]["symmetric_overlap_threshold"],
            include_subsumption=regions.metadata["config"]["include_subsumption"],
        ),
    )
    perturbed_states = _perturb_support_states(states, seed=seed)
    return {
        "flat_confidence_average": flat_confidence_average(states),
        "geometry_only": geometry_only_scores(states),
        "quotient_region_only": quotient_region_scores(states, regions.node_to_region),
        "geometry_region_only": weighted_hybrid_scores(
            states,
            space,
            regions,
            weights=HybridWeights(geometry=0.64, region=0.36, compatibility=0.0, neighborhood=0.0, contradiction_penalty=0.0, disagreement_penalty=0.0),
        ),
        "geometry_compatibility_only": weighted_hybrid_scores(
            states,
            space,
            regions,
            weights=HybridWeights(geometry=0.80, region=0.0, compatibility=0.20, neighborhood=0.0, contradiction_penalty=0.0, disagreement_penalty=0.0),
        ),
        "geometry_neighborhood_only": weighted_hybrid_scores(
            states,
            space,
            regions,
            weights=HybridWeights(geometry=0.85, region=0.0, compatibility=0.0, neighborhood=0.15, contradiction_penalty=0.0, disagreement_penalty=0.0),
        ),
        "region_compatibility_only": weighted_hybrid_scores(
            states,
            space,
            regions,
            weights=HybridWeights(geometry=0.0, region=0.70, compatibility=0.30, neighborhood=0.0, contradiction_penalty=0.0, disagreement_penalty=0.0),
        ),
        "hybrid_geometry_relation": weighted_hybrid_scores(states, space, regions, weights=FLAGSHIP_HYBRID_WEIGHTS),
        "hybrid_no_contradiction_penalty": weighted_hybrid_scores(
            states,
            space,
            regions,
            weights=HybridWeights(
                geometry=FLAGSHIP_HYBRID_WEIGHTS.geometry,
                region=FLAGSHIP_HYBRID_WEIGHTS.region,
                compatibility=FLAGSHIP_HYBRID_WEIGHTS.compatibility,
                neighborhood=FLAGSHIP_HYBRID_WEIGHTS.neighborhood,
                contradiction_penalty=0.0,
                disagreement_penalty=FLAGSHIP_HYBRID_WEIGHTS.disagreement_penalty,
            ),
        ),
        "hybrid_no_neighborhood": weighted_hybrid_scores(
            states,
            space,
            regions,
            weights=HybridWeights(
                geometry=FLAGSHIP_HYBRID_WEIGHTS.geometry,
                region=FLAGSHIP_HYBRID_WEIGHTS.region,
                compatibility=FLAGSHIP_HYBRID_WEIGHTS.compatibility,
                neighborhood=0.0,
                contradiction_penalty=FLAGSHIP_HYBRID_WEIGHTS.contradiction_penalty,
                disagreement_penalty=FLAGSHIP_HYBRID_WEIGHTS.disagreement_penalty,
            ),
        ),
        "hybrid_no_region_support": weighted_hybrid_scores(
            states,
            space,
            regions,
            weights=HybridWeights(
                geometry=0.68,
                region=0.0,
                compatibility=0.18,
                neighborhood=0.14,
                contradiction_penalty=FLAGSHIP_HYBRID_WEIGHTS.contradiction_penalty,
                disagreement_penalty=FLAGSHIP_HYBRID_WEIGHTS.disagreement_penalty,
            ),
        ),
        "hybrid_randomized_relation_graph": weighted_hybrid_scores(states, randomized_space, randomized_regions, weights=FLAGSHIP_HYBRID_WEIGHTS),
        "hybrid_shuffled_relation_labels": weighted_hybrid_scores(states, shuffled_space, shuffled_regions, weights=FLAGSHIP_HYBRID_WEIGHTS),
        "hybrid_random_support_perturbation": weighted_hybrid_scores(perturbed_states, space, regions, weights=FLAGSHIP_HYBRID_WEIGHTS),
    }


def _copy_into_bundle(paths: list[Path], destination: Path) -> list[str]:
    copied = []
    for path in paths:
        if path.exists():
            copied.append(str(copy_asset(path, destination)))
    return copied


def export_case_studies_v3(
    *,
    run_dir: str | Path,
    output_dir: str | Path,
    case_jsonl: str | Path = "data/data/ddxplus_subset_test_100_mixed_responses.jsonl",
    disagreement_csv: str | Path | None = None,
    threshold_case_csv: str | Path | None = None,
    manuscript_table_path: str | Path | None = None,
    manuscript_figure_path: str | Path | None = None,
) -> dict[str, str]:
    """Select and export manuscript-facing case studies."""
    run_path = Path(run_dir)
    output = ensure_dir(output_dir)
    metrics = read_csv_rows(run_path / "frozen_by_case.csv")
    rankings = read_csv_rows(run_path / "frozen_rankings.csv")
    threshold_case_path = Path(threshold_case_csv) if threshold_case_csv else run_path.parent / "threshold_sweep_v3" / "eq_0p82_ov_0p72" / "frozen_by_case.csv"
    threshold_rows = read_csv_rows(threshold_case_path) if threshold_case_path.exists() else []
    disagreement_path = Path(disagreement_csv) if disagreement_csv else run_path.parent / "disagreement_suite_v3" / "case_disagreement.csv"
    disagreement_rows = classify_disagreement_rows(read_csv_rows(disagreement_path)) if disagreement_path.exists() else []

    cases = {case.case_id: case for case in load_frozen_cases(case_jsonl)}
    by_case_method = defaultdict(dict)
    by_case_rankings = defaultdict(lambda: defaultdict(list))
    for row in metrics:
        by_case_method[row.get("case_id", "")][row.get("method", "")] = row
    for row in rankings:
        by_case_rankings[row.get("case_id", "")][row.get("method", "")].append(row)
    for methods in by_case_rankings.values():
        for rows in methods.values():
            rows.sort(key=lambda row: safe_float(row.get("rank"), default=999.0))

    threshold_case_map = defaultdict(dict)
    for row in threshold_rows:
        threshold_case_map[row.get("case_id", "")][row.get("method", "")] = row

    disagreement_map = {row.get("case_id", ""): row for row in disagreement_rows}
    selected: list[dict[str, str]] = []
    seen: set[str] = set()

    def add(case_id: str, category: str, explanation: str) -> None:
        if case_id and case_id not in seen:
            seen.add(case_id)
            selected.append({"case_id": case_id, "category": category, "explanation": explanation})

    for case_id, methods in threshold_case_map.items():
        hybrid = methods.get("hybrid_geometry_relation", {})
        if safe_float(hybrid.get("top_5")) <= 0.0 and safe_float(hybrid.get("region_top_5")) > 0.0:
            add(case_id, "exact_miss_region_hit", "Looser quotient projection recovers a clinically coherent region while exact singleton top-5 still misses.")
            break
    for case_id, methods in by_case_method.items():
        if safe_float(methods.get("hybrid_geometry_relation", {}).get("top_5")) > safe_float(methods.get("flat_confidence_average", {}).get("top_5")):
            before = len(selected)
            add(case_id, "hybrid_beats_flat", "Hybrid succeeds where flat confidence averaging misses.")
            if len(selected) > before:
                break
    for case_id, methods in by_case_method.items():
        if safe_float(methods.get("hybrid_geometry_relation", {}).get("top_5")) > safe_float(methods.get("geometry_only", {}).get("top_5")):
            before = len(selected)
            add(case_id, "hybrid_beats_geometry", "Relation structure sharpens a case that geometry-only leaves unresolved.")
            if len(selected) > before:
                break
    for case_id, methods in by_case_method.items():
        if safe_float(methods.get("hybrid_geometry_relation", {}).get("top_5")) < safe_float(methods.get("geometry_only", {}).get("top_5")):
            before = len(selected)
            add(case_id, "geometry_beats_hybrid", "A cautionary case where the relation layer adds too little or too much structure.")
            if len(selected) > before:
                break
    diffuse = sorted(
        disagreement_rows,
        key=lambda row: (safe_float(row.get("region_instability")), -safe_float(row.get("relational_incompatibility"))),
        reverse=True,
    )
    for row in diffuse:
        case_id = row.get("case_id", "")
        if safe_float(row.get("relational_incompatibility")) < 0.02:
            add(case_id, "high_geometric_diffuse_low_tension", "Geometrically diffuse disagreement remains clinically low-tension after relation-aware interpretation.")
            break
    lexical = sorted(disagreement_rows, key=lambda row: safe_float(row.get("lexical_granularity_component")), reverse=True)
    for row in lexical:
        case_id = row.get("case_id", "")
        if safe_float(row.get("lexical_granularity_component")) > 0.0:
            add(case_id, "lexical_projection_gain", "Projection reduces lexical or granularity mismatch more than true semantic contradiction.")
            break

    table_rows: list[dict[str, str]] = []
    panels_dir = ensure_dir(output / "case_panels")
    for index, item in enumerate(selected, start=1):
        case_id = item["case_id"]
        case = cases.get(case_id, CaseRecord(case_id=case_id))
        methods = by_case_method.get(case_id, {})
        threshold_hybrid = threshold_case_map.get(case_id, {}).get("hybrid_geometry_relation", {})
        disagreement = disagreement_map.get(case_id, {})
        gold = ", ".join(case.gold_diagnoses[:3]) if case.gold_diagnoses else "n/a"
        interpretation = _case_interpretation(item["category"], disagreement)
        hybrid_exact_top5 = safe_float(methods.get("hybrid_geometry_relation", {}).get("top_5"))
        hybrid_region_top5 = safe_float(methods.get("hybrid_geometry_relation", {}).get("region_top_5"))
        if item["category"] == "exact_miss_region_hit" and threshold_hybrid:
            hybrid_exact_top5 = safe_float(threshold_hybrid.get("top_5"))
            hybrid_region_top5 = safe_float(threshold_hybrid.get("region_top_5"))
        panel_path = panels_dir / f"{index:02d}_{item['category']}_{case_id}.md"
        panel_lines = [
            f"# Case {case_id}",
            "",
            f"- category: `{item['category']}`",
            f"- gold label(s): {gold}",
            f"- disagreement bucket: {DISAGREEMENT_LABELS.get(disagreement.get('paper2_bucket', ''), disagreement.get('paper2_bucket', 'n/a'))}",
            f"- interpretation: {interpretation}",
            "",
            "## Method outcomes",
            "",
            "| method | exact top-5 | region top-5 | MRR | top-5 predictions |",
            "| --- | ---: | ---: | ---: | --- |",
        ]
        for method in ["flat_confidence_average", "geometry_only", "quotient_region_only", "hybrid_geometry_relation"]:
            row = methods.get(method, {})
            top_preds = ", ".join(rank.get("label", "") for rank in by_case_rankings.get(case_id, {}).get(method, [])[:3]) or "n/a"
            panel_lines.append(
                f"| {method} | {safe_float(row.get('top_5')):.3f} | {safe_float(row.get('region_top_5')):.3f} | {safe_float(row.get('mrr')):.3f} | {top_preds} |"
            )
        if threshold_hybrid:
            panel_lines.extend(
                [
                    "",
                    "## Looser threshold projection",
                    "",
                    f"- hybrid exact top-5: {safe_float(threshold_hybrid.get('top_5')):.3f}",
                    f"- hybrid region top-5: {safe_float(threshold_hybrid.get('region_top_5')):.3f}",
                    f"- hybrid region MRR: {safe_float(threshold_hybrid.get('region_mrr')):.3f}",
                ]
            )
        panel_lines.extend(
            [
                "",
                "## Region / disagreement explanation",
                "",
                f"- explanation: {item['explanation']}",
                f"- relational tension: {safe_float(disagreement.get('relational_incompatibility')):.3f}",
                f"- region instability: {safe_float(disagreement.get('region_instability')):.3f}",
                f"- lexical / projection gain: {safe_float(disagreement.get('lexical_granularity_component')):.3f}",
            ]
        )
        panel_path.write_text("\n".join(panel_lines) + "\n", encoding="utf-8")
        table_rows.append(
            {
                "case_id": case_id,
                "category": item["category"],
                "gold_label": gold,
                "hybrid_exact_top_5": f"{hybrid_exact_top5:.3f}",
                "hybrid_region_top_5": f"{hybrid_region_top5:.3f}",
                "bucket": DISAGREEMENT_LABELS.get(disagreement.get("paper2_bucket", ""), disagreement.get("paper2_bucket", "n/a")),
                "interpretation": interpretation,
                "panel_path": str(panel_path),
            }
        )

    write_csv(output / "case_study_table.csv", table_rows)
    index_lines = ["# Paper 2 Case Studies (v3)", "", "| case_id | category | interpretation | panel |", "| --- | --- | --- | --- |"]
    for row in table_rows:
        index_lines.append(f"| {row['case_id']} | {row['category']} | {row['interpretation']} | {row['panel_path']} |")
    (output / "case_study_index.md").write_text("\n".join(index_lines) + "\n", encoding="utf-8")

    if manuscript_table_path:
        write_latex_table(
            manuscript_table_path,
            table_rows,
            ["case_id", "category", "gold_label", "hybrid_exact_top_5", "hybrid_region_top_5", "bucket", "interpretation"],
            headers={
                "case_id": "Case ID",
                "category": "Category",
                "gold_label": "Gold label(s)",
                "hybrid_exact_top_5": "Hybrid exact top-5",
                "hybrid_region_top_5": "Hybrid region top-5",
                "bucket": "Bucket",
                "interpretation": "Interpretation",
            },
            caption="Representative v3 case studies for Paper 2.",
            label="tab:paper2_v3_case_studies",
        )
    if manuscript_figure_path:
        _write_case_panels_svg(Path(manuscript_figure_path), table_rows[:4])
    return {
        "index_md": str(output / "case_study_index.md"),
        "table_csv": str(output / "case_study_table.csv"),
        "panels_dir": str(panels_dir),
    }


def _case_interpretation(category: str, disagreement: dict[str, str]) -> str:
    bucket = disagreement.get("paper2_bucket", "")
    bucket_text = DISAGREEMENT_INTERPRETATIONS.get(bucket, "Case-level disagreement remains descriptive rather than expert-validated.")
    mapping = {
        "exact_miss_region_hit": "Exact singleton scoring misses this case, while region projection recovers a clinically coherent area.",
        "hybrid_beats_flat": "The flagship hybrid rule extracts useful structure beyond flat confidence averaging.",
        "hybrid_beats_geometry": "Relation structure adds measurable value beyond geometry-only aggregation.",
        "geometry_beats_hybrid": "This cautionary case helps delimit when geometry alone is sufficient or less fragile.",
        "high_geometric_diffuse_low_tension": "Diffusion in support space does not necessarily imply contradiction in diagnosis space.",
        "lexical_projection_gain": "Projection helps because models differ in naming or granularity more than in clinical content.",
    }
    return f"{mapping.get(category, 'Representative qualitative case.')} {bucket_text}"


def _write_case_panels_svg(path: Path, rows: list[dict[str, str]]) -> None:
    width = 1220
    height = 120 + max(1, len(rows)) * 110
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="#fbfaf6"/>',
        '<text x="24" y="36" style="font-family: Helvetica, Arial, sans-serif; font-size: 24px; font-weight: 700;">Paper 2 v3 Case Panels</text>',
    ]
    for index, row in enumerate(rows):
        y = 70 + index * 108
        parts.append(f'<rect x="20" y="{y}" width="1180" height="88" rx="12" fill="#f0ece1" stroke="#c8bea9"/>')
        parts.append(f'<text x="38" y="{y + 24}" style="font-family: monospace; font-size: 14px; font-weight: 700;">{_svg_escape(row["case_id"])} | {_svg_escape(row["category"])}</text>')
        parts.append(f'<text x="38" y="{y + 48}" style="font-family: Helvetica, Arial, sans-serif; font-size: 13px;">Gold: {_svg_escape(row["gold_label"])}</text>')
        parts.append(
            f'<text x="38" y="{y + 70}" style="font-family: Helvetica, Arial, sans-serif; font-size: 13px;">Hybrid exact top-5 {row["hybrid_exact_top_5"]} | Hybrid region top-5 {row["hybrid_region_top_5"]} | {_svg_escape(row["bucket"])}</text>'
        )
    parts.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def analyze_threshold_sweep_v3(
    *,
    run_dir: str | Path,
    output_dir: str | Path,
    manuscript_table_path: str | Path | None = None,
    manuscript_figure_path: str | Path | None = None,
    doc_path: str | Path | None = None,
    equivalence_thresholds: tuple[float, ...] = DEFAULT_EQ_THRESHOLDS,
    overlap_thresholds: tuple[float, ...] = DEFAULT_OV_THRESHOLDS,
) -> dict[str, str]:
    """Run and explain a stronger threshold sweep for Paper 2 v3."""
    defaults = load_run_defaults(run_dir)
    output = ensure_dir(output_dir)
    rows: list[dict[str, Any]] = []
    merge_examples: list[dict[str, Any]] = []
    default_region_top5 = None
    best_row: dict[str, Any] | None = None

    cases = load_frozen_cases(defaults.case_jsonl, limit=defaults.limit)
    for eq in equivalence_thresholds:
        for ov in overlap_thresholds:
            per_case_region_stats = []
            merge_counter: Counter[tuple[str, str, str]] = Counter()
            for case in cases:
                states, _, space, regions = _prepare_case_context(
                    case,
                    support_builder=defaults.support_builder,
                    equivalence_threshold=eq,
                    overlap_threshold=ov,
                )
                if not states:
                    continue
                per_case_region_stats.append(
                    {
                        "num_regions": len(regions.regions),
                        "mean_region_size": (sum(len(region.members) for region in regions.regions) / len(regions.regions)) if regions.regions else 0.0,
                        "max_region_size": max((len(region.members) for region in regions.regions), default=0),
                        "num_merges": len(regions.merge_records),
                    }
                )
                for record in regions.merge_records[:3]:
                    merge_counter[(record.get("source", ""), record.get("target", ""), record.get("reason", ""))] += 1
            run_subdir = output / f"eq_{eq:.2f}_ov_{ov:.2f}".replace(".", "p")
            run_frozen_subset(
                case_jsonl=defaults.case_jsonl,
                concerted_metrics_csv=defaults.concerted_metrics_csv,
                output_dir=run_subdir,
                limit=defaults.limit,
                equivalence_threshold=eq,
                overlap_threshold=ov,
                support_builder=defaults.support_builder,
            )
            summary_rows = read_csv_rows(run_subdir / "frozen_summary.csv")
            hybrid_row = next((row for row in summary_rows if row.get("method") == "hybrid_geometry_relation"), None)
            high_region_row = next((row for row in summary_rows if row.get("method") == "hybrid_geometry_relation_high_region"), None)
            if hybrid_row is None:
                continue
            row = {
                "equivalence_threshold": f"{eq:.2f}",
                "overlap_threshold": f"{ov:.2f}",
                "exact_top_5": f"{safe_float(hybrid_row.get('top_5')):.3f}",
                "region_top_5": f"{safe_float(hybrid_row.get('region_top_5')):.3f}",
                "region_gain": f"{(safe_float(hybrid_row.get('region_top_5')) - safe_float(hybrid_row.get('top_5'))):+.3f}",
                "region_mrr": f"{safe_float(hybrid_row.get('region_mrr')):.3f}",
                "high_region_exact_top_5": f"{safe_float(high_region_row.get('top_5')):.3f}" if high_region_row else "",
                "high_region_region_top_5": f"{safe_float(high_region_row.get('region_top_5')):.3f}" if high_region_row else "",
                "mean_num_regions": f"{sum(item['num_regions'] for item in per_case_region_stats) / len(per_case_region_stats):.2f}",
                "mean_region_size": f"{sum(item['mean_region_size'] for item in per_case_region_stats) / len(per_case_region_stats):.2f}",
                "mean_max_region_size": f"{sum(item['max_region_size'] for item in per_case_region_stats) / len(per_case_region_stats):.2f}",
                "mean_num_merges": f"{sum(item['num_merges'] for item in per_case_region_stats) / len(per_case_region_stats):.2f}",
                "over_collapse_risk": f"{sum(1 for item in per_case_region_stats if item['max_region_size'] >= 3 or item['mean_region_size'] > 1.80) / len(per_case_region_stats):.3f}",
                "run_dir": str(run_subdir),
            }
            rows.append(row)
            if math.isclose(eq, 0.86) and math.isclose(ov, 0.78):
                default_region_top5 = safe_float(row["region_top_5"])
            if best_row is None or safe_float(row["region_top_5"]) > safe_float(best_row["region_top_5"]):
                best_row = row
            for (source, target, reason), count in merge_counter.most_common(4):
                merge_examples.append(
                    {
                        "equivalence_threshold": f"{eq:.2f}",
                        "overlap_threshold": f"{ov:.2f}",
                        "source": source,
                        "target": target,
                        "reason": reason,
                        "count": count,
                    }
                )

    rows.sort(key=lambda row: (float(row["equivalence_threshold"]), float(row["overlap_threshold"])))
    for row in rows:
        if default_region_top5 is None:
            row["delta_region_top_5_vs_default"] = "+0.000"
        else:
            row["delta_region_top_5_vs_default"] = f"{(safe_float(row['region_top_5']) - default_region_top5):+.3f}"
    write_csv(output / "threshold_sweep_summary.csv", rows)
    write_csv(output / "threshold_merge_examples.csv", merge_examples)

    report_lines = [
        "# Paper 2 Threshold Sweep (v3)",
        "",
        "This sweep asks a question reviewers will reasonably ask: what changes when quotient construction becomes looser? The answer is not that exact ranking magically improves. Instead, looser overlap thresholds can reveal additional region recovery while exact top-5 remains flat, because the quotient map changes the evaluation object more than it changes the singleton ordering itself.",
        "",
        "## Main Reading",
        "",
        "- exact top-5 is the primary ranking target and often stays relatively stable across moderate threshold moves;",
        "- region top-5 can increase because clinically related singleton labels collapse into the same diagnostic region;",
        "- the improvement is useful only while over-collapse risk stays controlled;",
        "- doctor-labeled relations would strengthen this analysis by turning threshold choice from heuristic tuning into calibrated region construction.",
        "",
    ]
    if best_row is not None:
        report_lines.extend(
            [
                "## Best Region-Recovery Setting",
                "",
                f"- equivalence threshold: {best_row['equivalence_threshold']}",
                f"- overlap threshold: {best_row['overlap_threshold']}",
                f"- exact top-5: {best_row['exact_top_5']}",
                f"- region top-5: {best_row['region_top_5']}",
                f"- region gain: {best_row['region_gain']}",
                f"- mean regions per case: {best_row['mean_num_regions']}",
                f"- mean region size: {best_row['mean_region_size']}",
                f"- over-collapse risk: {best_row['over_collapse_risk']}",
                "",
            ]
        )
    report_lines.extend(
        [
            "## Why Region Top-5 Can Improve While Exact Top-5 Stays Fixed",
            "",
            "Exact top-5 asks whether the gold singleton label appears verbatim or canonically in the top five. Region top-5 asks whether the model reaches the correct neighborhood after quotient projection. Looser overlap thresholds change the quotient map and therefore can increase region recovery without changing the singleton top five at all.",
            "",
            "## When Looser Thresholds Are Clinically Meaningful",
            "",
            "They are most defensible when merges remain small, representative labels stay interpretable, and the induced region gain does not come from collapsing clearly incompatible diagnoses.",
            "",
            "## When Looser Thresholds Risk Over-Collapsing",
            "",
            "If the average max-region size grows too large or many cases merge three or more diagnoses into one region, the quotient becomes too coarse to support a convincing clinical claim.",
        ]
    )
    report_path = output / "threshold_sweep_report.md"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    if manuscript_table_path:
        write_latex_table(
            manuscript_table_path,
            rows,
            ["equivalence_threshold", "overlap_threshold", "exact_top_5", "region_top_5", "region_gain", "region_mrr", "mean_num_regions", "mean_region_size", "over_collapse_risk"],
            headers={
                "equivalence_threshold": "Eq.",
                "overlap_threshold": "Ov.",
                "exact_top_5": "Exact top-5",
                "region_top_5": "Region top-5",
                "region_gain": "Region gain",
                "region_mrr": "Region MRR",
                "mean_num_regions": "Mean # regions",
                "mean_region_size": "Mean region size",
                "over_collapse_risk": "Over-collapse risk",
            },
            caption="Threshold sensitivity for v3 quotient-region analysis.",
            label="tab:paper2_v3_threshold_sweep",
        )
    if manuscript_figure_path:
        _write_threshold_sweep_svg(Path(manuscript_figure_path), rows)
    if doc_path:
        Path(doc_path).write_text(report_path.read_text(encoding="utf-8"), encoding="utf-8")
    return {
        "summary_csv": str(output / "threshold_sweep_summary.csv"),
        "report_md": str(report_path),
        "merge_csv": str(output / "threshold_merge_examples.csv"),
    }


def _write_threshold_sweep_svg(path: Path, rows: list[dict[str, str]]) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("matplotlib is required to render threshold sweep SVG") from exc

    grouped: dict[float, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[float(row["equivalence_threshold"])].append(row)
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    for eq, subset in sorted(grouped.items()):
        subset = sorted(subset, key=lambda item: float(item["overlap_threshold"]))
        xs = [float(item["overlap_threshold"]) for item in subset]
        ax.plot(xs, [float(item["exact_top_5"]) for item in subset], marker="o", linestyle="--", label=f"Exact top-5 (eq={eq:.2f})")
        ax.plot(xs, [float(item["region_top_5"]) for item in subset], marker="s", linestyle="-", label=f"Region top-5 (eq={eq:.2f})")
    ax.set_xlabel("Overlap threshold")
    ax.set_ylabel("Recovery")
    ax.set_title("Threshold sensitivity: exact vs region recovery")
    ax.set_ylim(0.0, max(0.45, max(float(row["region_top_5"]) for row in rows) + 0.05))
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8, ncol=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, format="svg")
    plt.close(fig)


def run_ablation_suite_v3(
    *,
    run_dir: str | Path,
    output_dir: str | Path,
    manuscript_table_path: str | Path | None = None,
    manuscript_figure_path: str | Path | None = None,
    seed: int = 13,
) -> dict[str, str]:
    """Run reviewer-facing hybrid ablations for v3."""
    defaults = load_run_defaults(run_dir)
    output = ensure_dir(output_dir)
    cases = load_frozen_cases(defaults.case_jsonl, limit=defaults.limit)
    metric_rows: list[dict[str, Any]] = []
    ranking_rows: list[dict[str, Any]] = []
    disagreement_rows: list[dict[str, Any]] = []
    for case in cases:
        states, labels, space, regions = _prepare_case_context(
            case,
            support_builder=defaults.support_builder,
            equivalence_threshold=0.86,
            overlap_threshold=0.78,
        )
        if not states:
            continue
        method_scores = _variant_method_scores(states=states, labels=labels, space=space, regions=regions, seed=seed)
        case_metrics, case_rankings, disagreement_row = _evaluate_methods_for_case(case, states, labels, space, regions, method_scores)
        metric_rows.extend(case_metrics)
        ranking_rows.extend(case_rankings)
        disagreement_rows.append(disagreement_row)
    summary_rows = summarize_methods(metric_rows)
    paired_rows = compare_many(
        metric_rows,
        baseline="hybrid_geometry_relation",
        comparators=[
            "flat_confidence_average",
            "geometry_only",
            "quotient_region_only",
            "geometry_region_only",
            "geometry_compatibility_only",
            "geometry_neighborhood_only",
            "region_compatibility_only",
            "hybrid_no_contradiction_penalty",
            "hybrid_no_neighborhood",
            "hybrid_no_region_support",
            "hybrid_randomized_relation_graph",
            "hybrid_shuffled_relation_labels",
            "hybrid_random_support_perturbation",
        ],
        n_bootstrap=1500,
        seed=seed,
    )
    write_csv(output / "ablation_by_case.csv", metric_rows)
    write_csv(output / "ablation_rankings.csv", ranking_rows)
    write_csv(output / "ablation_disagreement.csv", disagreement_rows)
    write_csv(output / "ablation_summary.csv", summary_rows)
    write_csv(output / "ablation_paired_stats.csv", paired_rows)

    summary_by_method = {row["method"]: row for row in summary_rows}
    report_lines = [
        "# Paper 2 Ablation Suite (v3)",
        "",
        "## Reviewer-facing questions",
        "",
        f"- Is geometry doing most of the work? Geometry-only reaches exact top-5 {safe_float(summary_by_method.get('geometry_only', {}).get('top_5')):.3f}; full hybrid reaches {safe_float(summary_by_method.get('hybrid_geometry_relation', {}).get('top_5')):.3f}.",
        f"- Does relation structure add value beyond geometry? Geometry-only MRR is {safe_float(summary_by_method.get('geometry_only', {}).get('mrr')):.3f}; hybrid MRR is {safe_float(summary_by_method.get('hybrid_geometry_relation', {}).get('mrr')):.3f}.",
        f"- Does quotient-region support help? Hybrid without region support reaches exact top-5 {safe_float(summary_by_method.get('hybrid_no_region_support', {}).get('top_5')):.3f}.",
        f"- Does neighborhood borrowing matter? Hybrid without neighborhood support reaches exact top-5 {safe_float(summary_by_method.get('hybrid_no_neighborhood', {}).get('top_5')):.3f}.",
        f"- Are gains robust to relation randomization? Randomized relation graph hybrid reaches exact top-5 {safe_float(summary_by_method.get('hybrid_randomized_relation_graph', {}).get('top_5')):.3f}.",
        f"- Are gains robust to support perturbation? Perturbed-support hybrid reaches exact top-5 {safe_float(summary_by_method.get('hybrid_random_support_perturbation', {}).get('top_5')):.3f}.",
        "",
        "## Interpretation",
        "",
        "The intended reading is not that every relation-heavy variant wins. The more useful result is whether the full hybrid stays better than geometry-only and relation-damaged controls while remaining competitive with simpler baselines.",
    ]
    report_path = output / "ablation_report.md"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    if manuscript_table_path:
        write_latex_table(
            manuscript_table_path,
            summary_rows,
            ["method", "top_1", "top_5", "mrr", "region_top_5", "region_mrr"],
            headers={
                "method": "Method",
                "top_1": "Exact top-1",
                "top_5": "Exact top-5",
                "mrr": "MRR",
                "region_top_5": "Region top-5",
                "region_mrr": "Region MRR",
            },
            caption="Reviewer-facing v3 ablations for the Paper 2 hybrid method.",
            label="tab:paper2_v3_ablations",
        )
    if manuscript_figure_path:
        _write_ablation_svg(Path(manuscript_figure_path), summary_rows)
    return {
        "summary_csv": str(output / "ablation_summary.csv"),
        "paired_stats_csv": str(output / "ablation_paired_stats.csv"),
        "report_md": str(report_path),
    }


def _write_ablation_svg(path: Path, summary_rows: list[dict[str, Any]]) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("matplotlib is required to render ablation SVG") from exc

    order = [
        "flat_confidence_average",
        "geometry_only",
        "quotient_region_only",
        "geometry_region_only",
        "geometry_compatibility_only",
        "geometry_neighborhood_only",
        "region_compatibility_only",
        "hybrid_geometry_relation",
        "hybrid_no_contradiction_penalty",
        "hybrid_no_neighborhood",
        "hybrid_no_region_support",
        "hybrid_randomized_relation_graph",
        "hybrid_shuffled_relation_labels",
        "hybrid_random_support_perturbation",
    ]
    by_method = {row["method"]: row for row in summary_rows}
    labels = [METHOD_LABELS.get(method, method.replace("_", " ")) for method in order if method in by_method]
    top5 = [safe_float(by_method[method]["top_5"]) for method in order if method in by_method]
    mrr = [safe_float(by_method[method]["mrr"]) for method in order if method in by_method]
    xs = range(len(labels))
    fig, ax = plt.subplots(figsize=(11.5, 5.6))
    ax.bar([x - 0.18 for x in xs], top5, width=0.36, label="Exact top-5", color=PALETTE["geometry"])
    ax.bar([x + 0.18 for x in xs], mrr, width=0.36, label="MRR", color=PALETTE["hybrid"])
    ax.set_xticks(list(xs))
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_ylim(0.0, max(0.45, max(top5 + mrr) + 0.05))
    ax.set_ylabel("Score")
    ax.set_title("Paper 2 v3 reviewer-facing ablations")
    ax.grid(axis="y", alpha=0.2)
    ax.legend()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, format="svg")
    plt.close(fig)


def analyze_disagreement_v3(
    *,
    run_dir: str | Path,
    output_dir: str | Path,
    disagreement_case_csv: str | Path | None = None,
    pairwise_csv: str | Path | None = None,
    manuscript_scatter_path: str | Path | None = None,
    manuscript_hist_path: str | Path | None = None,
    manuscript_table_path: str | Path | None = None,
    doc_path: str | Path | None = None,
) -> dict[str, str]:
    """Produce manuscript-grade disagreement diagnostics."""
    run_path = Path(run_dir)
    output = ensure_dir(output_dir)
    disagreement_path = Path(disagreement_case_csv) if disagreement_case_csv else run_path.parent / "disagreement_suite_v3" / "case_disagreement.csv"
    pairwise_path = Path(pairwise_csv) if pairwise_csv else run_path.parent / "disagreement_suite_v3" / "pairwise_divergence.csv"
    classified = classify_disagreement_rows(read_csv_rows(disagreement_path))
    summary_rows = disagreement_count_rows(classified)
    performance_rows = disagreement_method_rows(read_csv_rows(run_path / "frozen_by_case.csv"), classified)
    write_csv(output / "disagreement_summary.csv", summary_rows)
    write_csv(output / "disagreement_bucket_performance.csv", performance_rows)

    examples_by_bucket: dict[str, list[str]] = defaultdict(list)
    for row in classified:
        bucket = DISAGREEMENT_LABELS.get(row.get("paper2_bucket", ""), row.get("paper2_bucket", ""))
        if len(examples_by_bucket[bucket]) < 3:
            examples_by_bucket[bucket].append(row.get("case_id", ""))

    report_lines = [
        "# Paper 2 Disagreement Diagnostics (v3)",
        "",
        "Geometric disagreement is not the same as semantic contradiction. The refined taxonomy separates diffuse but low-tension cases from projection-sensitive cases and from the smaller set of cases that would justify stronger escalation once relation edges become more mature.",
        "",
        "## Bucket Examples",
        "",
    ]
    for bucket, cases in examples_by_bucket.items():
        report_lines.append(f"- {bucket}: {', '.join(cases)}")
    report_lines.extend(
        [
            "",
            "## Current Reading",
            "",
            "- low-tension diffuse disagreement can still be clinically coherent;",
            "- lexical or granularity gains matter because projection can reduce mismatch without claiming full equivalence;",
            "- high-tension disagreement should be escalated, but doctor labels would make that escalation boundary stronger rather than merely heuristic.",
        ]
    )
    report_path = output / "disagreement_report.md"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    if manuscript_table_path:
        write_latex_table(
            manuscript_table_path,
            performance_rows,
            ["bucket", "method", "n_cases", "mean_exact_top_5", "mean_mrr", "mean_region_top_5"],
            headers={
                "bucket": "Bucket",
                "method": "Method",
                "n_cases": "Cases",
                "mean_exact_top_5": "Mean exact top-5",
                "mean_mrr": "Mean MRR",
                "mean_region_top_5": "Mean region top-5",
            },
            caption="Bucket-wise method performance under the v3 disagreement taxonomy.",
            label="tab:paper2_v3_disagreement_buckets",
        )
    if manuscript_scatter_path:
        _write_disagreement_scatter(Path(manuscript_scatter_path), classified)
    if manuscript_hist_path and pairwise_path.exists():
        _write_projection_histogram(Path(manuscript_hist_path), read_csv_rows(pairwise_path))
    if doc_path:
        Path(doc_path).write_text(report_path.read_text(encoding="utf-8"), encoding="utf-8")
    return {
        "summary_csv": str(output / "disagreement_summary.csv"),
        "bucket_performance_csv": str(output / "disagreement_bucket_performance.csv"),
        "report_md": str(report_path),
    }


def _write_disagreement_scatter(path: Path, rows: list[dict[str, str]]) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("matplotlib is required to render disagreement scatter") from exc

    color_map = {
        "high_geometric_diffusion_low_relational_tension": "#1f7a8c",
        "moderate_geometric_diffusion_low_relational_tension": "#4f7c4d",
        "lexical_or_granularity_alignment_gain": "#7a5c99",
        "partial_projection_alignment": "#d17a22",
        "true_relational_incompatibility": "#a84832",
        "structured_low_tension_disagreement": "#7d8b8f",
    }
    fig, ax = plt.subplots(figsize=(7.4, 5.4))
    for bucket, subset in defaultdict(list, {bucket: [row for row in rows if row.get("paper2_bucket") == bucket] for bucket in {row.get("paper2_bucket", "") for row in rows}}).items():
        xs = [safe_float(row.get("region_instability")) for row in subset]
        ys = [safe_float(row.get("relational_incompatibility")) for row in subset]
        ax.scatter(xs, ys, label=DISAGREEMENT_LABELS.get(bucket, bucket), s=32, alpha=0.8, color=color_map.get(bucket, "#52616b"))
    ax.set_xlabel("Geometric diffusion / region instability")
    ax.set_ylabel("Relational tension / incompatibility")
    ax.set_title("Geometric vs relational disagreement")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, format="svg")
    plt.close(fig)


def _write_projection_histogram(path: Path, rows: list[dict[str, str]]) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("matplotlib is required to render projection histogram") from exc

    drops = [safe_float(row.get("js_drop_after_projection")) for row in rows if row.get("js_drop_after_projection", "") != ""]
    if not drops:
        drops = [0.0]
    fig, ax = plt.subplots(figsize=(7.0, 4.8))
    ax.hist(drops, bins=18, color=PALETTE["projection"], alpha=0.85)
    ax.set_xlabel("Projection drop (singleton JS - region JS)")
    ax.set_ylabel("Pair count")
    ax.set_title("Projection-drop histogram")
    ax.grid(axis="y", alpha=0.2)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, format="svg")
    plt.close(fig)


def export_full_stats_v3(
    *,
    run_dir: str | Path,
    output_dir: str | Path,
    ablation_dir: str | Path | None = None,
    threshold_dir: str | Path | None = None,
    manuscript_table_path: str | Path | None = None,
    doc_path: str | Path | None = None,
) -> dict[str, str]:
    """Export full paired statistics for central Paper 2 v3 claims."""
    output = ensure_dir(output_dir)
    run_path = Path(run_dir)
    metric_rows = read_csv_rows(run_path / "frozen_by_case.csv")
    comparisons = compare_many(
        metric_rows,
        baseline="hybrid_geometry_relation",
        comparators=[
            "flat_confidence_average",
            "geometry_only",
            "quotient_region_only",
            "current_relation_aware",
            "hybrid_geometry_relation_high_region",
        ],
        n_bootstrap=2000,
        seed=13,
    )
    if ablation_dir and Path(ablation_dir, "ablation_by_case.csv").exists():
        ablation_rows = read_csv_rows(Path(ablation_dir) / "ablation_by_case.csv")
        comparisons.extend(
            compare_many(
                ablation_rows,
                baseline="hybrid_geometry_relation",
                comparators=[
                    "geometry_region_only",
                    "geometry_compatibility_only",
                    "geometry_neighborhood_only",
                    "region_compatibility_only",
                    "hybrid_no_contradiction_penalty",
                    "hybrid_no_neighborhood",
                    "hybrid_no_region_support",
                    "hybrid_randomized_relation_graph",
                    "hybrid_shuffled_relation_labels",
                    "hybrid_random_support_perturbation",
                ],
                n_bootstrap=1500,
                seed=13,
            )
        )
    if threshold_dir:
        threshold_summary_path = Path(threshold_dir) / "threshold_sweep_summary.csv"
        if threshold_summary_path.exists():
            threshold_rows = read_csv_rows(threshold_summary_path)
            hybrid_rows = [row for row in threshold_rows if row.get("run_dir")]
            best = max(hybrid_rows, key=lambda row: (safe_float(row.get("region_top_5")), safe_float(row.get("region_mrr"))), default=None)
            if best and Path(best["run_dir"], "frozen_by_case.csv").exists():
                best_rows = [row for row in read_csv_rows(Path(best["run_dir"]) / "frozen_by_case.csv") if row.get("method") == "hybrid_geometry_relation"]
                default_rows = [row for row in metric_rows if row.get("method") == "hybrid_geometry_relation"]
                comparisons.extend(
                    paired_comparison(
                        default_rows + [{**row, "method": "hybrid_threshold_best"} for row in best_rows],
                        baseline="hybrid_threshold_best",
                        comparator="hybrid_geometry_relation",
                        metrics=["top_5", "mrr", "region_top_5", "region_mrr"],
                        n_bootstrap=1500,
                        seed=13,
                    )
                )
    write_csv(output / "full_stats.csv", comparisons)

    key_rows = [
        row
        for row in comparisons
        if row.get("metric") in {"top_1", "top_5", "mrr", "region_top_5", "region_mrr"}
        and row.get("comparator")
        in {
            "flat_confidence_average",
            "geometry_only",
            "quotient_region_only",
            "current_relation_aware",
            "geometry_region_only",
            "hybrid_no_region_support",
            "hybrid_randomized_relation_graph",
        }
    ]
    write_csv(output / "full_stats_key_rows.csv", key_rows)
    report_lines = [
        "# Paper 2 Full Statistics (v3)",
        "",
        "These are paired, case-aligned comparisons. The main paper should emphasize exact top-5 as the strongest signal, report top-1 more cautiously, and treat multiple comparisons as descriptive unless a small subset is explicitly predeclared in the text.",
        "",
        "- strongest current central comparison: hybrid vs flat confidence on exact top-5;",
        "- next strongest: hybrid vs geometry-only on exact top-5;",
        "- imported Concerted baseline remains a useful external comparator, not the core identity of the paper;",
        "- ablation comparisons are reviewer-facing diagnostics, not all equal-priority headline claims.",
    ]
    report_path = output / "full_stats_report.md"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    if manuscript_table_path:
        write_latex_table(
            manuscript_table_path,
            key_rows,
            ["comparator", "metric", "mean_delta", "ci_low", "ci_high", "sign_flip_p", "paired_dz"],
            headers={
                "comparator": "Comparator",
                "metric": "Metric",
                "mean_delta": "Delta",
                "ci_low": "CI low",
                "ci_high": "CI high",
                "sign_flip_p": "Sign-flip p",
                "paired_dz": "Paired d_z",
            },
            caption="Key paired statistics for Paper 2 v3.",
            label="tab:paper2_v3_full_stats",
        )
    if doc_path:
        Path(doc_path).write_text(report_path.read_text(encoding="utf-8"), encoding="utf-8")
    return {
        "full_stats_csv": str(output / "full_stats.csv"),
        "key_rows_csv": str(output / "full_stats_key_rows.csv"),
        "report_md": str(report_path),
    }


def write_confirmation_configs(repo_root: str | Path) -> dict[str, str]:
    """Create manuscript-facing configuration placeholders for larger runs."""
    root = Path(repo_root)
    config_250 = root / "configs" / "paper2_confirmation_250.yaml"
    config_500 = root / "configs" / "paper2_confirmation_500.yaml"
    config_250.write_text(
        "\n".join(
            [
                "name: paper2_confirmation_250_open_weight",
                "case_jsonl: data/data/paper1_confirmation_250_open_weight_responses.jsonl",
                "concerted_metrics_csv: data/outputs/paper1_confirmation_250/ddxplus_metrics.csv",
                "output_dir: outputs/paper2_open_weight_confirmation",
                "limit: 250",
                "note: Cached open-weight confirmation with imported Concerted baseline rows.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    config_500.write_text(
        "\n".join(
            [
                "name: paper2_confirmation_500_open_weight_planned",
                "case_jsonl: data/data/paper1_confirmation_500_open_weight_responses.jsonl",
                "concerted_metrics_csv: ''",
                "output_dir: outputs/paper2_confirmation_500",
                "limit: 500",
                "note: Planned only; currently blocked because the merged case-level 500-case response JSONL does not exist yet.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return {"config_250": str(config_250), "config_500": str(config_500)}


def write_larger_confirmation_plan(
    *,
    repo_root: str | Path,
    output_path: str | Path,
) -> str:
    """Write a manuscript-ready larger-confirmation plan note."""
    text = """# Paper 2 Larger Confirmation Plan

## What is feasible now

- A `250`-case open-weight confirmation is feasible from cached artifacts and has already been run in `outputs/paper2_open_weight_confirmation`.

## What is not yet feasible

- A `500`-case open-weight confirmation cannot be run yet because the merged case-level file `data/data/paper1_confirmation_500_open_weight_responses.jsonl` does not exist.
- A larger mixed proprietary confirmation would require either a cached mixed-response JSONL beyond 100 cases or a new API collection step, neither of which is part of the current standalone repository.

## Why this does not break the main claim

The main Paper 2 claim is about a geometry-first ranking method on the current frozen benchmark. The `250`-case open-weight confirmation is a useful external robustness check, but the central qualitative result still comes from the mixed 100-case flagship run where the full comparison set is available.
"""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")
    return str(path)


def _svg_escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
