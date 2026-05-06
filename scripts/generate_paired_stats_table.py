"""Generate LaTeX paired stats table from frozen_subset_500_mixed_v1 results."""

from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    paired_path = ROOT / "outputs" / "frozen_subset_500_mixed_v1" / "paired_deltas_vs_hybrid.csv"
    with paired_path.open("r") as f:
        rows = list(csv.DictReader(f))

    out_dir = ROOT / "manuscripts" / "assets" / "paper2_v12" / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)

    lines = [
        r"\begin{tabular}{llrrrrl}",
        r"\toprule",
        r"Comparator & Metric & $\Delta$ & Wins & Losses & $p$ & 95\% CI \\",
        r"\midrule",
    ]
    for row in rows:
        comp = row["comparator"].replace("_", r"\_")
        metric = row["metric"].replace("_", r"\_")
        delta = float(row["mean_delta"])
        wins = int(float(row["wins"]))
        losses = int(float(row["losses"]))
        p = float(row["exact_sign_p"])
        ci_lo = float(row["ci_low"])
        ci_hi = float(row["ci_high"])

        if p < 0.001:
            p_str = "$<$0.001"
        elif p < 0.01:
            p_str = f"{p:.3f}"
        else:
            p_str = f"{p:.3f}"

        sig = r"\textbf" if p < 0.05 else ""
        delta_str = f"{sig}{{{delta:+.3f}}}" if sig else f"{delta:+.3f}"

        lines.append(
            f"{comp} & {metric} & {delta_str} & {wins} & {losses} & {p_str} & [{ci_lo:+.3f}, {ci_hi:+.003f}] \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    (out_dir / "paired_stats.tex").write_text("\n".join(lines), encoding="utf-8")

    compact = [
        r"\begin{tabular}{llrrrl}",
        r"\toprule",
        r"Baseline & Metric & $\Delta$ & $p$ & W/L & 95\% CI \\",
        r"\midrule",
    ]
    key_rows = [r for r in rows if r["metric"] in ("top_1", "top_5", "mrr") and r["comparator"] in ("flat_confidence_average", "geometry_only")]
    for row in key_rows:
        comp_raw = row["comparator"]
        short = "flat" if "flat" in comp_raw else "geom-only"
        metric = row["metric"].replace("_", r"\_")
        delta = float(row["mean_delta"])
        wins = int(float(row["wins"]))
        losses = int(float(row["losses"]))
        p = float(row["exact_sign_p"])
        ci_lo = float(row["ci_low"])
        ci_hi = float(row["ci_high"])
        p_str = "$<$0.001" if p < 0.001 else f"{p:.3f}"
        bold = p < 0.05
        d_str = f"\\textbf{{{delta:+.3f}}}" if bold else f"{delta:+.003f}"
        compact.append(
            f"{short} & {metric} & {d_str} & {p_str} & {wins}/{losses} & [{ci_lo:+.3f}, {ci_hi:+.3f}] \\\\"
        )
    compact.extend([r"\bottomrule", r"\end{tabular}", ""])
    (out_dir / "paired_stats_compact.tex").write_text("\n".join(compact), encoding="utf-8")
    print(f"Wrote {out_dir / 'paired_stats.tex'} and {out_dir / 'paired_stats_compact.tex'}")


if __name__ == "__main__":
    main()
