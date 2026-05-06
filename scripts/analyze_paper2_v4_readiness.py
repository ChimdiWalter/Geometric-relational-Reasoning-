#!/usr/bin/env python
"""Generate additive NeurIPS-readiness diagnostics for Paper 2 v4.

This script does not tune the method or change any headline metrics. It
repackages existing frozen outputs into reviewer-facing checks:

- paired gain/loss counts for the flagship method;
- uncertainty intervals for top-k recovery and MRR;
- support-quality summaries for the mixed and open-weight cached runs;
- a concise appendix table and a concrete next-action plan.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path
from statistics import mean
from typing import Any, Iterable


RUNS = {
    "mixed100": {
        "label": "Mixed-100",
        "role": "Controlled mixed-model benchmark",
        "dir": "outputs/frozen_subset_100_v3",
        "reading": "Headline controlled comparison.",
    },
    "open250": {
        "label": "Open-250",
        "role": "Cached open-weight scale check",
        "dir": "outputs/paper2_confirmation_250",
        "reading": "Scale/model-family sensitivity; not matched to Mixed-100.",
    },
    "open500": {
        "label": "Open-500",
        "role": "Cached open-weight scale check",
        "dir": "outputs/paper2_confirmation_500",
        "reading": "Operational scale check; not a top-5 replication.",
    },
}

METHODS_FOR_INTERVALS = [
    "flat_confidence_average",
    "geometry_only",
    "hybrid_geometry_relation",
]

COMPARATORS = [
    "flat_confidence_average",
    "geometry_only",
    "quotient_region_only",
    "current_relation_aware",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-dir", default="manuscripts/assets/paper2_v4")
    parser.add_argument("--output-dir", default="outputs/paper2_v4_readiness")
    parser.add_argument("--docs-dir", default="docs")
    args = parser.parse_args()

    repo = Path(__file__).resolve().parents[1]
    asset_dir = repo / args.asset_dir
    output_dir = repo / args.output_dir
    docs_dir = repo / args.docs_dir
    asset_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    docs_dir.mkdir(parents=True, exist_ok=True)

    run_summaries: list[dict[str, Any]] = []
    interval_rows: list[dict[str, Any]] = []
    paired_rows: list[dict[str, Any]] = []
    support_rows: list[dict[str, Any]] = []

    for run_id, config in RUNS.items():
        run_dir = repo / config["dir"]
        summary = read_csv(run_dir / "frozen_summary.csv")
        by_case = read_csv(run_dir / "frozen_by_case.csv")
        support = read_csv(run_dir / "support_diagnostics.csv")

        support_summary = summarize_support(run_id, config, support)
        support_rows.append(support_summary)
        run_summaries.append(summarize_run(run_id, config, summary, support_summary))
        interval_rows.extend(metric_intervals(run_id, config, by_case))
        paired_rows.extend(paired_diagnostics(run_id, config, by_case))

    readiness_rows = readiness_decision_rows()

    write_csv(output_dir / "run_summary.csv", run_summaries)
    write_csv(output_dir / "metric_uncertainty.csv", interval_rows)
    write_csv(output_dir / "paired_gain_loss.csv", paired_rows)
    write_csv(output_dir / "support_quality_by_run.csv", support_rows)
    write_csv(output_dir / "readiness_decision_matrix.csv", readiness_rows)

    appendix_table = write_appendix_table(asset_dir / "appendix_readiness_diagnostics_table.tex", run_summaries)
    summary_doc = write_summary_doc(
        docs_dir / "paper2_neurips_readiness_upgrade_plan_v4.md",
        run_summaries=run_summaries,
        paired_rows=paired_rows,
        support_rows=support_rows,
        readiness_rows=readiness_rows,
    )

    manifest = {
        "note": "Additive v4 readiness diagnostics; no method tuning and no new headline metrics.",
        "outputs": {
            "run_summary": str(output_dir / "run_summary.csv"),
            "metric_uncertainty": str(output_dir / "metric_uncertainty.csv"),
            "paired_gain_loss": str(output_dir / "paired_gain_loss.csv"),
            "support_quality_by_run": str(output_dir / "support_quality_by_run.csv"),
            "readiness_decision_matrix": str(output_dir / "readiness_decision_matrix.csv"),
            "appendix_table": appendix_table,
            "summary_doc": summary_doc,
        },
    }
    (output_dir / "readiness_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, sort_keys=True))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def as_float(value: Any, default: float = 0.0) -> float:
    try:
        if value in ("", None):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def method_row(rows: list[dict[str, str]], method: str) -> dict[str, str]:
    for row in rows:
        if row.get("method") == method:
            return row
    return {}


def summarize_run(
    run_id: str,
    config: dict[str, str],
    summary_rows: list[dict[str, str]],
    support_summary: dict[str, Any],
) -> dict[str, Any]:
    hybrid = method_row(summary_rows, "hybrid_geometry_relation")
    flat = method_row(summary_rows, "flat_confidence_average")
    geometry = method_row(summary_rows, "geometry_only")
    return {
        "run_id": run_id,
        "label": config["label"],
        "role": config["role"],
        "families": support_summary["families"],
        "n_cases": int(as_float(hybrid.get("n"))),
        "hybrid_top1": as_float(hybrid.get("top_1")),
        "hybrid_top5": as_float(hybrid.get("top_5")),
        "hybrid_mrr": as_float(hybrid.get("mrr")),
        "flat_top5": as_float(flat.get("top_5")),
        "geometry_top5": as_float(geometry.get("top_5")),
        "delta_top5_vs_flat": as_float(hybrid.get("top_5")) - as_float(flat.get("top_5")),
        "delta_top5_vs_geometry": as_float(hybrid.get("top_5")) - as_float(geometry.get("top_5")),
        "zero_kept_rate": support_summary["zero_kept_rate"],
        "low_quality_rate": support_summary["low_quality_rate"],
        "long_fragment_rate": support_summary["long_fragment_rate"],
        "reading": config["reading"],
    }


def metric_intervals(run_id: str, config: dict[str, str], by_case_rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    grouped = group_by_method(by_case_rows)
    rows: list[dict[str, Any]] = []
    for method in METHODS_FOR_INTERVALS:
        if method not in grouped:
            continue
        method_cases = grouped[method]
        for metric in ("top_1", "top_5", "region_top_5"):
            values = [as_float(row.get(metric)) for row in method_cases.values()]
            ci_low, ci_high = wilson_interval(sum(values), len(values))
            rows.append(
                {
                    "run_id": run_id,
                    "label": config["label"],
                    "method": method,
                    "metric": metric,
                    "n": len(values),
                    "value": mean(values) if values else 0.0,
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                    "interval": "wilson_95",
                }
            )
        values = [as_float(row.get("mrr")) for row in method_cases.values()]
        ci_low, ci_high = bootstrap_mean_ci(values)
        rows.append(
            {
                "run_id": run_id,
                "label": config["label"],
                "method": method,
                "metric": "mrr",
                "n": len(values),
                "value": mean(values) if values else 0.0,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "interval": "paired_bootstrap_95",
            }
        )
    return rows


def paired_diagnostics(run_id: str, config: dict[str, str], by_case_rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    grouped = group_by_method(by_case_rows)
    hybrid = grouped.get("hybrid_geometry_relation", {})
    rows: list[dict[str, Any]] = []
    if not hybrid:
        return rows
    for comparator in COMPARATORS:
        if comparator not in grouped:
            continue
        cases = sorted(set(hybrid) & set(grouped[comparator]))
        for metric in ("top_1", "top_5", "region_top_5"):
            diffs = [as_float(hybrid[case].get(metric)) - as_float(grouped[comparator][case].get(metric)) for case in cases]
            wins = sum(diff > 0 for diff in diffs)
            losses = sum(diff < 0 for diff in diffs)
            ties = len(diffs) - wins - losses
            ci_low, ci_high = bootstrap_mean_ci(diffs)
            rows.append(
                {
                    "run_id": run_id,
                    "label": config["label"],
                    "comparator": comparator,
                    "metric": metric,
                    "n": len(diffs),
                    "hybrid_value": mean(as_float(hybrid[case].get(metric)) for case in cases),
                    "comparator_value": mean(as_float(grouped[comparator][case].get(metric)) for case in cases),
                    "mean_delta": mean(diffs) if diffs else 0.0,
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                    "wins": wins,
                    "losses": losses,
                    "ties": ties,
                    "discordant": wins + losses,
                    "exact_sign_p": exact_binomial_two_sided(wins, wins + losses),
                }
            )
        diffs = [as_float(hybrid[case].get("mrr")) - as_float(grouped[comparator][case].get("mrr")) for case in cases]
        ci_low, ci_high = bootstrap_mean_ci(diffs)
        rows.append(
            {
                "run_id": run_id,
                "label": config["label"],
                "comparator": comparator,
                "metric": "mrr",
                "n": len(diffs),
                "hybrid_value": mean(as_float(hybrid[case].get("mrr")) for case in cases),
                "comparator_value": mean(as_float(grouped[comparator][case].get("mrr")) for case in cases),
                "mean_delta": mean(diffs) if diffs else 0.0,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "wins": "",
                "losses": "",
                "ties": "",
                "discordant": "",
                "exact_sign_p": "",
            }
        )
    return rows


def group_by_method(rows: list[dict[str, str]]) -> dict[str, dict[str, dict[str, str]]]:
    grouped: dict[str, dict[str, dict[str, str]]] = {}
    for row in rows:
        grouped.setdefault(row["method"], {})[row["case_id"]] = row
    return grouped


def summarize_support(run_id: str, config: dict[str, str], support_rows: list[dict[str, str]]) -> dict[str, Any]:
    if not support_rows:
        return {
            "run_id": run_id,
            "label": config["label"],
            "n_rows": 0,
            "n_cases": 0,
            "families": "",
            "n_families": 0,
            "mean_raw_candidates": 0.0,
            "mean_kept_candidates": 0.0,
            "mean_dropped_candidates": 0.0,
            "mean_quality": 0.0,
            "zero_kept_rate": 0.0,
            "low_quality_rate": 0.0,
            "generic_drop_rate": 0.0,
            "long_fragment_rate": 0.0,
        }
    families = sorted({model_family(row.get("model_id", "")) for row in support_rows})
    return {
        "run_id": run_id,
        "label": config["label"],
        "n_rows": len(support_rows),
        "n_cases": len({row["case_id"] for row in support_rows}),
        "families": ", ".join(families),
        "n_families": len(families),
        "mean_raw_candidates": mean(as_float(row.get("raw_candidates")) for row in support_rows),
        "mean_kept_candidates": mean(as_float(row.get("kept_candidates")) for row in support_rows),
        "mean_dropped_candidates": mean(as_float(row.get("dropped_candidates")) for row in support_rows),
        "mean_quality": mean(as_float(row.get("mean_quality")) for row in support_rows),
        "zero_kept_rate": mean(1.0 if as_float(row.get("kept_candidates")) == 0 else 0.0 for row in support_rows),
        "low_quality_rate": mean(1.0 if as_float(row.get("mean_quality")) < 0.5 else 0.0 for row in support_rows),
        "generic_drop_rate": mean(1.0 if "generic_heading" in row.get("notes", "") else 0.0 for row in support_rows),
        "long_fragment_rate": mean(1.0 if "long_fragment" in row.get("notes", "") else 0.0 for row in support_rows),
    }


def model_family(model_id: str) -> str:
    if model_id.startswith("openai"):
        return "openai"
    if model_id.startswith("anthropic"):
        return "anthropic"
    return model_id.split("_", 1)[0]


def wilson_interval(successes: float, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    phat = successes / n
    denom = 1 + z * z / n
    centre = phat + z * z / (2 * n)
    margin = z * math.sqrt((phat * (1 - phat) + z * z / (4 * n)) / n)
    return max(0.0, (centre - margin) / denom), min(1.0, (centre + margin) / denom)


def bootstrap_mean_ci(values: list[float], *, n_boot: int = 4000, seed: int = 20240501) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    rng = random.Random(seed)
    estimates = []
    n = len(values)
    for _ in range(n_boot):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        estimates.append(mean(sample))
    estimates.sort()
    return estimates[int(0.025 * n_boot)], estimates[int(0.975 * n_boot)]


def exact_binomial_two_sided(wins: int, discordant: int) -> float | str:
    if discordant == 0:
        return ""
    observed = math.comb(discordant, wins) * 0.5**discordant
    p = 0.0
    for k in range(discordant + 1):
        prob = math.comb(discordant, k) * 0.5**discordant
        if prob <= observed + 1e-15:
            p += prob
    return min(1.0, p)


def readiness_decision_rows() -> list[dict[str, str]]:
    return [
        {
            "area": "Data",
            "current_status": "Headline evidence is a controlled 100-case mixed-model benchmark plus cached 250/500 open-weight scale checks.",
            "reviewer_risk": "Reviewers may view 100 cases as too small for a top-tier empirical claim.",
            "done_now": "Added paired gain/loss diagnostics, intervals, and explicit non-comparability language for open-weight runs.",
            "next_best_step": "Collect a matched 300-500 case mixed-model run with the same model-family composition as Mixed-100.",
        },
        {
            "area": "Method",
            "current_status": "Flagship hybrid uses geometry plus local relation semantics; ablations show quotient support is interpretive, not sole driver.",
            "reviewer_risk": "Hybrid may be read as a tuned heuristic if parameter choice is not frozen.",
            "done_now": "Readiness diagnostics preserve the flagship setting and avoid post-hoc tuning.",
            "next_best_step": "Pre-register one parameter-free or frozen-parameter configuration before any new mixed-model run.",
        },
        {
            "area": "Relations",
            "current_status": "Label semantics matter, but heuristic topology is not the main exact-ranking driver.",
            "reviewer_risk": "Reviewer may ask whether the graph is clinically meaningful.",
            "done_now": "Kept relation graph framed as semantic compatibility and interpretability, not as a clinician-labeled gold graph.",
            "next_best_step": "Optionally collect a small expert relation-label audit for topology validation only; not required for the current claim.",
        },
        {
            "area": "Top-5",
            "current_status": "Exact top-5 is the strongest signal and primary differential-diagnosis target.",
            "reviewer_risk": "Low top-1 may be overinterpreted.",
            "done_now": "Added paired top-5 wins/losses and kept top-1 reported but bounded.",
            "next_best_step": "Add a clinical-user-facing evaluation only after the exact benchmark claim is locked.",
        },
    ]


def latex_escape(value: Any) -> str:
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
    return "".join(replacements.get(char, char) for char in text)


def rate(value: Any) -> str:
    return f"{as_float(value):.3f}"


def signed(value: Any) -> str:
    return f"{as_float(value):+.3f}"


def pct(value: Any) -> str:
    return f"{100 * as_float(value):.1f}\\%"


def write_appendix_table(path: Path, rows: list[dict[str, Any]]) -> str:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\renewcommand{\arraystretch}{1.08}",
        r"\begin{tabularx}{\linewidth}{YrrrrrY}",
        r"\toprule",
        r"Run & Cases & Families & Hybrid top-1 & Hybrid top-5 & $\Delta$ top-5 vs flat & Support-quality reading \\",
        r"\midrule",
    ]
    for row in rows:
        reading = (
            f"{latex_escape(row['role'])}; zero-kept {pct(row['zero_kept_rate'])}, "
            f"low-quality {pct(row['low_quality_rate'])}, long-fragment {pct(row['long_fragment_rate'])}."
        )
        lines.append(
            " & ".join(
                [
                    latex_escape(row["label"]),
                    str(row["n_cases"]),
                    str(len(str(row["families"]).split(", "))),
                    rate(row["hybrid_top1"]),
                    rate(row["hybrid_top5"]),
                    signed(row["delta_top5_vs_flat"]),
                    reading,
                ]
            )
            + r" \\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabularx}",
            r"\caption{Additive readiness diagnostics across frozen runs. The open-weight checks use a different model-family composition from the controlled mixed benchmark and are therefore scale and sensitivity checks rather than direct replications.}",
            r"\label{tab:v4_readiness_diagnostics}",
            r"\end{table}",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(path)


def write_summary_doc(
    path: Path,
    *,
    run_summaries: list[dict[str, Any]],
    paired_rows: list[dict[str, Any]],
    support_rows: list[dict[str, Any]],
    readiness_rows: list[dict[str, Any]],
) -> str:
    mixed_flat_top5 = find_paired(paired_rows, "mixed100", "flat_confidence_average", "top_5")
    mixed_geom_top5 = find_paired(paired_rows, "mixed100", "geometry_only", "top_5")
    open500_flat_top5 = find_paired(paired_rows, "open500", "flat_confidence_average", "top_5")
    lines = [
        "# Paper 2 NeurIPS Readiness Upgrade Plan v4",
        "",
        "This additive pass strengthens review readiness without changing the flagship method, inventing doctor labels, or fabricating a larger mixed-model result.",
        "",
        "## What I Did Now",
        "",
        "- Added paired gain/loss diagnostics for top-1, top-5, region top-5, and MRR across Mixed-100, Open-250, and Open-500.",
        "- Added uncertainty intervals for exact top-k recovery and MRR.",
        "- Added support-quality summaries showing model-family composition, zero-kept rows, low-quality rows, and long-fragment filtering burden.",
        "- Added a manuscript appendix table, `appendix_readiness_diagnostics_table.tex`, so reviewers can see why open-weight checks are scale/sensitivity evidence rather than failed mixed-model replications.",
        "",
        "## Key Readiness Findings",
        "",
        f"- Mixed-100 hybrid vs flat exact top-5: delta {signed(mixed_flat_top5.get('mean_delta'))}, wins {mixed_flat_top5.get('wins')}, losses {mixed_flat_top5.get('losses')}.",
        f"- Mixed-100 hybrid vs geometry exact top-5: delta {signed(mixed_geom_top5.get('mean_delta'))}, wins {mixed_geom_top5.get('wins')}, losses {mixed_geom_top5.get('losses')}.",
        f"- Open-500 hybrid vs flat exact top-5: delta {signed(open500_flat_top5.get('mean_delta'))}, wins {open500_flat_top5.get('wins')}, losses {open500_flat_top5.get('losses')}. This confirms Open-500 is not a top-5 win and should stay a scale/sensitivity check.",
        "- Mixed-100 uses five model families; Open-250/Open-500 use only open-weight families, which supports the manuscript's non-comparability framing.",
        "",
        "## Highest-Value Next Work",
        "",
    ]
    for row in readiness_rows:
        lines.append(f"- {row['area']}: {row['next_best_step']}")
    lines.extend(
        [
            "",
            "## What Not To Do",
            "",
            "- Do not rebrand the open-weight runs as replications of the controlled mixed benchmark.",
            "- Do not switch the flagship method after seeing cached results unless a new train/validation/test protocol is created.",
            "- Do not make doctor labels sound required. Expert relation labels are optional future validation for relation topology and quotient interpretation.",
            "- Do not introduce DST, TBM, credal, or info-gap framing into this geometry-first paper.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(path)


def find_paired(rows: list[dict[str, Any]], run_id: str, comparator: str, metric: str) -> dict[str, Any]:
    for row in rows:
        if row["run_id"] == run_id and row["comparator"] == comparator and row["metric"] == metric:
            return row
    return {}


if __name__ == "__main__":
    main()
