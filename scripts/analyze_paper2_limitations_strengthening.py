#!/usr/bin/env python3
"""Export Paper 2 limitation-strengthening diagnostics.

This script does not create new empirical results. It consolidates frozen
artifacts that already exist in the repository into reviewer-facing tables:

* whether a larger matched mixed-model cache is available,
* the top-1/top-5 frontier among frozen ablations,
* relation-topology sensitivity under label shuffling and topology
  randomization, and
* open-weight scale diagnostics, including MRR and support-quality shifts.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs" / "paper2_limitations_strengthening"
ASSET_DIR = ROOT / "manuscripts" / "assets" / "paper2_final" / "tables"


@dataclass(frozen=True)
class Paths:
    ablation: Path = ROOT / "outputs" / "paper2_ablation_v3" / "ablation_summary.csv"
    run_summary: Path = ROOT / "outputs" / "paper2_v4_readiness" / "run_summary.csv"
    paired: Path = ROOT / "outputs" / "paper2_v4_readiness" / "paired_gain_loss.csv"
    support_quality: Path = ROOT / "outputs" / "paper2_v4_readiness" / "support_quality_by_run.csv"
    scale_feasibility: Path = ROOT / "outputs" / "paper2_scale_feasibility" / "scale_feasibility.csv"
    confirmation_250: Path = ROOT / "outputs" / "paper2_confirmation_250" / "frozen_summary.csv"
    confirmation_500: Path = ROOT / "outputs" / "paper2_confirmation_500" / "frozen_summary.csv"


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: Iterable[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in fieldnames})


def as_float(row: dict[str, str], key: str, default: float = 0.0) -> float:
    try:
        return float(row.get(key, default))
    except (TypeError, ValueError):
        return default


def fmt(value: object, digits: int = 3) -> str:
    if isinstance(value, str):
        try:
            value = float(value)
        except ValueError:
            return value
    if isinstance(value, (int, float)):
        return f"{value:.{digits}f}"
    return str(value)


def tex_escape(value: object) -> str:
    text = str(value)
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
    return "".join(replacements.get(ch, ch) for ch in text)


def write_tex_table(
    path: Path,
    caption: str,
    label: str,
    headers: list[str],
    rows: list[list[object]],
    align: str | None = None,
    footnote: str | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if align is None:
        align = "l" + "c" * (len(headers) - 1)
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        rf"\caption{{{tex_escape(caption)}}}",
        rf"\label{{{tex_escape(label)}}}",
        rf"\begin{{tabular}}{{{align}}}",
        r"\toprule",
        " & ".join(tex_escape(header) for header in headers) + r" \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(" & ".join(tex_escape(item) for item in row) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    if footnote:
        lines.extend([r"\vspace{0.35em}", rf"\parbox{{0.94\linewidth}}{{\footnotesize {tex_escape(footnote)}}}"])
    lines.append(r"\end{table}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def method_label(method: str) -> str:
    labels = {
        "flat_confidence_average": "Flat confidence",
        "geometry_only": "Geometry only",
        "geometry_compatibility_only": "Geometry + compatibility",
        "geometry_neighborhood_only": "Geometry + neighborhood",
        "hybrid_geometry_relation": "Flagship hybrid",
        "hybrid_no_region_support": "Hybrid, no quotient term",
        "hybrid_randomized_relation_graph": "Randomized topology",
        "hybrid_shuffled_relation_labels": "Shuffled relation labels",
        "hybrid_random_support_perturbation": "Random support perturbation",
        "quotient_region_only": "Quotient only",
    }
    return labels.get(method, method.replace("_", " "))


def export_top1_frontier(paths: Paths) -> list[dict[str, object]]:
    rows = read_csv(paths.ablation)
    selected = [
        "flat_confidence_average",
        "geometry_only",
        "geometry_compatibility_only",
        "geometry_neighborhood_only",
        "hybrid_geometry_relation",
        "hybrid_no_region_support",
        "hybrid_shuffled_relation_labels",
    ]
    notes = {
        "flat_confidence_average": "Flat baseline.",
        "geometry_only": "Pure support-state geometry.",
        "geometry_compatibility_only": "Best deterministic top-1 frontier point.",
        "geometry_neighborhood_only": "Also reaches top-1 0.160.",
        "hybrid_geometry_relation": "Flagship balanced top-5/MRR setting.",
        "hybrid_no_region_support": "Shows quotient support is not the exact-ranking driver.",
        "hybrid_shuffled_relation_labels": "Semantic-label ablation; performance drops.",
    }
    by_method = {row["method"]: row for row in rows}
    frontier: list[dict[str, object]] = []
    for method in selected:
        row = by_method.get(method)
        if not row:
            continue
        frontier.append(
            {
                "method": method,
                "label": method_label(method),
                "top_1": as_float(row, "top_1"),
                "top_5": as_float(row, "top_5"),
                "mrr": as_float(row, "mrr"),
                "interpretation": notes[method],
            }
        )

    fieldnames = ["method", "label", "top_1", "top_5", "mrr", "interpretation"]
    write_csv(OUT_DIR / "top1_frontier.csv", frontier, fieldnames)
    write_tex_table(
        ASSET_DIR / "top1_frontier_table.tex",
        "Frozen top-1 frontier on the controlled mixed benchmark.",
        "tab:paper2-top1-frontier",
        ["Variant", "Top-1", "Top-5", "MRR", "Use"],
        [
            [row["label"], fmt(row["top_1"]), fmt(row["top_5"]), fmt(row["mrr"]), row["interpretation"]]
            for row in frontier
        ],
        align="lcccl",
        footnote=(
            "These are frozen ablations, not newly tuned results. Geometry plus local compatibility reaches "
            "top-1 0.160 while preserving top-5 0.400, but the paper keeps the balanced hybrid as the flagship."
        ),
    )
    return frontier


def paired_metric(rows: list[dict[str, str]], run_id: str, comparator: str, metric: str) -> float | None:
    for row in rows:
        if row.get("run_id") == run_id and row.get("comparator") == comparator and row.get("metric") == metric:
            return as_float(row, "mean_delta")
    return None


def export_open_weight_scale(paths: Paths) -> list[dict[str, object]]:
    runs = read_csv(paths.run_summary)
    paired = read_csv(paths.paired)
    scale_rows: list[dict[str, object]] = []
    for row in runs:
        run_id = row["run_id"]
        scale_rows.append(
            {
                "run_id": run_id,
                "label": row["label"],
                "n_cases": int(float(row["n_cases"])),
                "families": row["families"],
                "hybrid_top_1": as_float(row, "hybrid_top1"),
                "hybrid_top_5": as_float(row, "hybrid_top5"),
                "flat_top_5": as_float(row, "flat_top5"),
                "geometry_top_5": as_float(row, "geometry_top5"),
                "delta_top_5_vs_flat": as_float(row, "delta_top5_vs_flat"),
                "delta_top_5_vs_geometry": as_float(row, "delta_top5_vs_geometry"),
                "hybrid_mrr": as_float(row, "hybrid_mrr"),
                "delta_mrr_vs_flat": paired_metric(paired, run_id, "flat_confidence_average", "mrr"),
                "delta_mrr_vs_geometry": paired_metric(paired, run_id, "geometry_only", "mrr"),
                "long_fragment_rate": as_float(row, "long_fragment_rate"),
                "low_quality_rate": as_float(row, "low_quality_rate"),
                "zero_kept_rate": as_float(row, "zero_kept_rate"),
            }
        )
    fieldnames = [
        "run_id",
        "label",
        "n_cases",
        "families",
        "hybrid_top_1",
        "hybrid_top_5",
        "flat_top_5",
        "geometry_top_5",
        "delta_top_5_vs_flat",
        "delta_top_5_vs_geometry",
        "hybrid_mrr",
        "delta_mrr_vs_flat",
        "delta_mrr_vs_geometry",
        "long_fragment_rate",
        "low_quality_rate",
        "zero_kept_rate",
    ]
    write_csv(OUT_DIR / "open_weight_scale_summary.csv", scale_rows, fieldnames)
    write_tex_table(
        ASSET_DIR / "open_weight_scale_table.tex",
        "Scale and model-family sensitivity checks.",
        "tab:paper2-open-weight-scale",
        ["Run", "Cases", "Families", "Hybrid top-5", "Delta top-5 vs flat", "Delta MRR vs flat", "Support burden"],
        [
            [
                row["label"],
                row["n_cases"],
                row["families"],
                fmt(row["hybrid_top_5"]),
                fmt(row["delta_top_5_vs_flat"]),
                fmt(row["delta_mrr_vs_flat"] if row["delta_mrr_vs_flat"] is not None else 0.0),
                f"long={fmt(row['long_fragment_rate'])}, lowQ={fmt(row['low_quality_rate'])}",
            ]
            for row in scale_rows
        ],
        align="lclcccc",
        footnote=(
            "Open-weight checks are not matched replications of Mixed-100. They use fewer model families and "
            "show higher long-fragment/low-quality support-state burden; top-5 is neutral or slightly negative, "
            "while MRR remains modestly positive versus flat confidence."
        ),
    )
    return scale_rows


def export_scale_feasibility(paths: Paths) -> list[dict[str, object]]:
    source_rows = read_csv(paths.scale_feasibility)
    rows: list[dict[str, object]] = []
    for row in source_rows:
        candidate = row.get("candidate", "")
        if candidate in {"mixed_100_cached", "mixed_10_cached", "local_100_cached", "open_weight_250_cached", "ddxplus_cases_raw", "paper1_500_response_log_partial"}:
            rows.append(
                {
                    "candidate": candidate,
                    "cases": row.get("cases", ""),
                    "responses": row.get("has_model_responses", ""),
                    "adapter_compatible": row.get("adapter_compatible", ""),
                    "models_per_case": row.get("mean_models_per_case", ""),
                    "role": row.get("notes", ""),
                }
            )

    open500_exists = paths.confirmation_500.exists()
    rows.append(
        {
            "candidate": "open_weight_500_completed",
            "cases": 500 if open500_exists else 0,
            "responses": "yes" if open500_exists else "no",
            "adapter_compatible": "yes" if open500_exists else "no",
            "models_per_case": "3.00" if open500_exists else "0.00",
            "role": "completed cached open-weight scale check; not a matched mixed-model benchmark",
        }
    )
    rows.append(
        {
            "candidate": "larger_matched_mixed_cached",
            "cases": 0,
            "responses": "no",
            "adapter_compatible": "no",
            "models_per_case": "0.00",
            "role": "not present in frozen/local artifacts; requires new mixed-model response collection",
        }
    )
    fieldnames = ["candidate", "cases", "responses", "adapter_compatible", "models_per_case", "role"]
    write_csv(OUT_DIR / "scale_feasibility_final.csv", rows, fieldnames)
    write_tex_table(
        ASSET_DIR / "scale_feasibility_table.tex",
        "Available cached case sets for Paper 2.",
        "tab:paper2-scale-feasibility",
        ["Artifact", "Cases", "Responses", "Adapter", "Models/case", "Role"],
        [
            [
                row["candidate"].replace("_", " "),
                row["cases"],
                row["responses"],
                row["adapter_compatible"],
                row["models_per_case"],
                row["role"],
            ]
            for row in rows
        ],
        align="lccccl",
        footnote=(
            "The flagship cannot be honestly expanded beyond 100 matched mixed-model cases from current cached "
            "artifacts. The available larger runs are open-weight scale checks with different model-family composition."
        ),
    )
    return rows


def export_relation_topology(paths: Paths) -> list[dict[str, object]]:
    rows = read_csv(paths.ablation)
    by_method = {row["method"]: row for row in rows}
    hybrid = by_method.get("hybrid_geometry_relation", {})
    shuffled = by_method.get("hybrid_shuffled_relation_labels", {})
    randomized = by_method.get("hybrid_randomized_relation_graph", {})
    compat = by_method.get("geometry_compatibility_only", {})
    neighborhood = by_method.get("geometry_neighborhood_only", {})
    no_region = by_method.get("hybrid_no_region_support", {})

    def delta(candidate: dict[str, str], metric: str) -> float:
        return as_float(hybrid, metric) - as_float(candidate, metric)

    audit = [
        {
            "check": "Shuffled relation labels",
            "observed": (
                f"top-5 {fmt(as_float(shuffled, 'top_5'))}, "
                f"MRR {fmt(as_float(shuffled, 'mrr'))}"
            ),
            "delta_vs_hybrid": f"top-5 {fmt(delta(shuffled, 'top_5'))}, MRR {fmt(delta(shuffled, 'mrr'))}",
            "interpretation": "Label semantics matter for local compatibility.",
        },
        {
            "check": "Randomized graph topology",
            "observed": (
                f"top-5 {fmt(as_float(randomized, 'top_5'))}, "
                f"MRR {fmt(as_float(randomized, 'mrr'))}"
            ),
            "delta_vs_hybrid": f"top-5 {fmt(delta(randomized, 'top_5'))}, MRR {fmt(delta(randomized, 'mrr'))}",
            "interpretation": "Current edge topology is not yet the main exact-ranking driver.",
        },
        {
            "check": "Geometry + compatibility",
            "observed": (
                f"top-1 {fmt(as_float(compat, 'top_1'))}, "
                f"top-5 {fmt(as_float(compat, 'top_5'))}"
            ),
            "delta_vs_hybrid": f"top-1 {fmt(as_float(compat, 'top_1') - as_float(hybrid, 'top_1'))}",
            "interpretation": "A rigid local-compatibility view improves top-1 slightly.",
        },
        {
            "check": "Geometry + neighborhood",
            "observed": (
                f"top-1 {fmt(as_float(neighborhood, 'top_1'))}, "
                f"top-5 {fmt(as_float(neighborhood, 'top_5'))}"
            ),
            "delta_vs_hybrid": f"top-1 {fmt(as_float(neighborhood, 'top_1') - as_float(hybrid, 'top_1'))}",
            "interpretation": "Neighborhood support is helpful but not sufficient alone.",
        },
        {
            "check": "Remove quotient support",
            "observed": (
                f"top-5 {fmt(as_float(no_region, 'top_5'))}, "
                f"MRR {fmt(as_float(no_region, 'mrr'))}"
            ),
            "delta_vs_hybrid": f"top-5 {fmt(delta(no_region, 'top_5'))}, MRR {fmt(delta(no_region, 'mrr'))}",
            "interpretation": "Quotient regions are interpretive, not the sole ranking mechanism.",
        },
    ]
    fieldnames = ["check", "observed", "delta_vs_hybrid", "interpretation"]
    write_csv(OUT_DIR / "relation_topology_audit.csv", audit, fieldnames)
    write_tex_table(
        ASSET_DIR / "relation_topology_audit_table.tex",
        "Relation-layer rigidity and topology audit.",
        "tab:paper2-relation-topology-audit",
        ["Check", "Observed", "Delta/readout", "Interpretation"],
        [[row["check"], row["observed"], row["delta_vs_hybrid"], row["interpretation"]] for row in audit],
        align="llll",
        footnote=(
            "The reviewer-safe claim is not that the heuristic edge topology is clinically final. The frozen "
            "evidence says relation-label semantics and local compatibility matter, while exact graph topology "
            "should be further validated in future work."
        ),
    )
    return audit


def write_reports(
    frontier: list[dict[str, object]],
    scale_rows: list[dict[str, object]],
    feasibility_rows: list[dict[str, object]],
    topology_rows: list[dict[str, object]],
) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    top1_best = max(frontier, key=lambda row: float(row["top_1"]))
    mixed = next(row for row in scale_rows if row["run_id"] == "mixed100")
    open250 = next(row for row in scale_rows if row["run_id"] == "open250")
    open500 = next(row for row in scale_rows if row["run_id"] == "open500")

    report = f"""# Paper 2 limitation-strengthening report

This report consolidates existing frozen artifacts. It does not create new
case-level predictions and does not change the flagship claim.

## 1. Larger mixed benchmark

No larger matched mixed-model cached benchmark is present in the current
artifacts. The available controlled mixed cache remains 100 cases with five
model families. Larger cached runs are open-weight checks, not matched
replications. The correct reviewer-facing move is to keep the 100-case result
as the flagship and present larger mixed-model collection as future work.

## 2. Top-1 frontier

The best deterministic frozen top-1 frontier point is
{top1_best['label']} with top-1 {fmt(top1_best['top_1'])}, top-5
{fmt(top1_best['top_5'])}, and MRR {fmt(top1_best['mrr'])}. The flagship
hybrid remains preferable as the main method because it is the balanced
geometry-relational configuration with top-5 {fmt(mixed['hybrid_top_5'])}
and MRR {fmt(mixed['hybrid_mrr'])}. Top-1 can be nudged from 0.150 to 0.160,
but this is not a top-1 breakthrough.

## 3. Relation topology rigidity

The relation layer is now best framed through frozen audit checks rather than
through stronger claims about clinician-final topology. Shuffling relation
labels drops exact top-5 from 0.400 to 0.350; randomized topology leaves
top-5 near 0.400. This means label semantics and local compatibility matter,
while the current heuristic topology is not yet the main exact-ranking
driver. Expert relation labels remain optional future semantic validation for
Paper 2.

## 4. Open-weight scale checks

Open-250 has hybrid top-5 {fmt(open250['hybrid_top_5'])} with delta top-5 vs
flat {fmt(open250['delta_top_5_vs_flat'])}; Open-500 has hybrid top-5
{fmt(open500['hybrid_top_5'])} with delta top-5 vs flat
{fmt(open500['delta_top_5_vs_flat'])}. These runs do not improve the top-5
scale story, but hybrid MRR remains modestly positive versus flat confidence:
{fmt(open250['delta_mrr_vs_flat'])} on Open-250 and
{fmt(open500['delta_mrr_vs_flat'])} on Open-500. The support-state burden is
higher in open-weight runs, especially long-fragment rates around 0.39--0.40
versus 0.236 in Mixed-100.

## Reviewer-safe replacement sentence

The remaining limitations are now bounded by frozen diagnostics: the flagship
benchmark cannot be expanded beyond 100 matched mixed-model cases from current
cached artifacts; top-1 improves only slightly in frozen top-1-sensitive
ablations (0.150 to 0.160) and is not a headline; relation-label semantics
matter but heuristic edge topology remains future-validatable; and 250/500
open-weight checks show operational scale and modest MRR robustness, not a
top-5 replication of the mixed benchmark.
"""
    (OUT_DIR / "strengthening_report.md").write_text(report, encoding="utf-8")

    doc = f"""# Paper 2 final limitation-strengthening notes

## What we can honestly improve now

- Increase evidence around the 100-case limitation by documenting that no
  larger matched mixed-model cached response set is available locally.
- Improve the top-1 discussion by reporting the frozen top-1 frontier:
  geometry plus compatibility reaches top-1 0.160 while preserving top-5
  0.400.
- Make the relation layer more rigid by reporting relation-label and topology
  stress tests rather than claiming a clinically final graph.
- Improve the open-weight story by reporting 250/500-case scale checks with
  support-quality diagnostics and MRR deltas.

## What we should not claim

- Do not claim the flagship benchmark is larger than 100 mixed-model cases.
- Do not claim a top-1 breakthrough.
- Do not claim the heuristic relation topology is clinically validated.
- Do not claim 250/500 open-weight checks replicate the mixed top-5 gain.

## What should remain in the paper

The main claim remains exact top-5 recovery on a controlled mixed-model
benchmark. The limitation paragraph should be precise rather than apologetic:
it should say which weaknesses were stress-tested, which are bounded, and
which require a new matched mixed-model run.
"""
    (ROOT / "docs" / "paper2_final_limitations_strengthening.md").write_text(doc, encoding="utf-8")

    manifest = {
        "generated_outputs": sorted(str(path.relative_to(ROOT)) for path in OUT_DIR.glob("*")),
        "generated_assets": sorted(str(path.relative_to(ROOT)) for path in ASSET_DIR.glob("*")),
        "source_artifacts": {
            name: str(path.relative_to(ROOT))
            for name, path in Paths().__dict__.items()
            if isinstance(path, Path)
        },
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    paths = Paths()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    frontier = export_top1_frontier(paths)
    scale_rows = export_open_weight_scale(paths)
    feasibility_rows = export_scale_feasibility(paths)
    topology_rows = export_relation_topology(paths)
    write_reports(frontier, scale_rows, feasibility_rows, topology_rows)
    print(f"Wrote limitation-strengthening outputs to {OUT_DIR.relative_to(ROOT)}")
    print(f"Wrote LaTeX assets to {ASSET_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
