"""Generate publication-quality figures for Paper 2 v12 NeurIPS submission."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "manuscripts" / "assets" / "paper2_v12" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 9,
    "font.family": "serif",
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
})


def fig1_method_comparison():
    """Bar chart comparing methods on DDXPlus 500 with bootstrap CIs."""
    paired_csv = ROOT / "outputs" / "frozen_subset_500_mixed_v1" / "paired_deltas_vs_hybrid.csv"
    rows = list(csv.DictReader(paired_csv.open()))

    methods = [
        ("Hybrid\n(ours)", 0.342, 0.144, 0.233, None, None),
        ("Flat avg", 0.290, 0.090, 0.184, 0.052, [0.028, 0.078]),
        ("Geom-only", 0.294, 0.136, 0.216, 0.048, [0.024, 0.072]),
        ("RRF", 0.284, 0.130, 0.214, 0.058, None),
        ("Borda", 0.268, 0.086, 0.175, 0.074, None),
        ("Best single", 0.238, 0.096, 0.167, 0.104, None),
    ]

    fig, ax = plt.subplots(figsize=(5.5, 2.8))
    x = np.arange(len(methods))
    width = 0.25

    top5_vals = [m[1] for m in methods]
    top1_vals = [m[2] for m in methods]
    mrr_vals = [m[3] for m in methods]

    colors_t5 = ["#2166ac" if i == 0 else "#92c5de" for i in range(len(methods))]
    colors_t1 = ["#b2182b" if i == 0 else "#f4a582" for i in range(len(methods))]
    colors_mrr = ["#1b7837" if i == 0 else "#a6dba0" for i in range(len(methods))]

    bars_t5 = ax.bar(x - width, top5_vals, width, color=colors_t5, edgecolor="black", linewidth=0.5)
    bars_t1 = ax.bar(x, top1_vals, width, color=colors_t1, edgecolor="black", linewidth=0.5)
    bars_mrr = ax.bar(x + width, mrr_vals, width, color=colors_mrr, edgecolor="black", linewidth=0.5)

    for i, m in enumerate(methods):
        if m[5] is not None:
            ci_low, ci_high = m[5]
            delta = m[4]
            hybrid_val = methods[0][1]
            ax.annotate(
                f"$\\Delta$={delta:.3f}*",
                xy=(i - width, top5_vals[i]),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center", va="bottom", fontsize=6, color="#2166ac",
            )

    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in methods])
    ax.set_ylabel("Score")
    ax.set_ylim(0, 0.42)

    legend_patches = [
        mpatches.Patch(color="#2166ac", label="Top-5"),
        mpatches.Patch(color="#b2182b", label="Top-1"),
        mpatches.Patch(color="#1b7837", label="MRR"),
    ]
    ax.legend(handles=legend_patches, loc="upper right", framealpha=0.9, ncol=3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.axhline(y=methods[0][1], color="#2166ac", linestyle="--", alpha=0.3, linewidth=0.8)

    fig.savefig(FIG_DIR / "method_comparison.pdf")
    fig.savefig(FIG_DIR / "method_comparison.png")
    plt.close(fig)
    print("  [1] method_comparison.pdf")


def fig2_fisher_decomposition():
    """Stacked bar showing horizontal vs vertical Fisher disagreement + dual gap histogram."""
    fisher_csv = ROOT / "outputs" / "fisher_analysis_v12" / "fisher_by_case.csv"
    rows = list(csv.DictReader(fisher_csv.open()))

    horizontals = [float(r["fisher_horizontal"]) for r in rows]
    verticals = [float(r["fisher_vertical"]) for r in rows]
    dual_gaps = [float(r["dual_gap"]) for r in rows]
    eff_dims = [float(r["effective_dim"]) for r in rows]

    fig, axes = plt.subplots(1, 3, figsize=(5.5, 2.2))

    # Panel A: Disagreement decomposition pie
    ax = axes[0]
    mean_h = np.mean(horizontals)
    mean_v = np.mean(verticals)
    sizes = [mean_h, mean_v]
    labels_pie = [f"Between-region\n({mean_h/(mean_h+mean_v)*100:.1f}%)",
                  f"Within-region\n({mean_v/(mean_h+mean_v)*100:.1f}%)"]
    colors_pie = ["#2166ac", "#f4a582"]
    wedges, texts = ax.pie(sizes, labels=None, colors=colors_pie, startangle=90,
                           wedgeprops={"edgecolor": "black", "linewidth": 0.5})
    ax.set_title("(a) Disagreement\ndecomposition", fontsize=9)
    ax.legend(wedges, labels_pie, loc="lower center", fontsize=6, bbox_to_anchor=(0.5, -0.15))

    # Panel B: Dual gap distribution
    ax = axes[1]
    ax.hist(dual_gaps, bins=30, color="#1b7837", edgecolor="black", linewidth=0.4, alpha=0.85)
    ax.axvline(np.mean(dual_gaps), color="red", linestyle="--", linewidth=1, label=f"Mean={np.mean(dual_gaps):.2f}")
    ax.set_xlabel("Dual barycenter gap")
    ax.set_ylabel("Cases")
    ax.set_title("(b) Dual gap\ndistribution", fontsize=9)
    ax.legend(fontsize=6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel C: Effective dimension distribution
    ax = axes[2]
    ax.hist(eff_dims, bins=25, color="#762a83", edgecolor="black", linewidth=0.4, alpha=0.85)
    ax.axvline(np.mean(eff_dims), color="red", linestyle="--", linewidth=1, label=f"Mean={np.mean(eff_dims):.1f}")
    ax.set_xlabel("Effective dimension")
    ax.set_ylabel("Cases")
    ax.set_title("(c) Support\ncomplexity", fontsize=9)
    ax.legend(fontsize=6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fisher_analysis.pdf")
    fig.savefig(FIG_DIR / "fisher_analysis.png")
    plt.close(fig)
    print("  [2] fisher_analysis.pdf")


def fig3_paired_bootstrap():
    """Paired delta visualization with CIs for top-5."""
    paired_csv = ROOT / "outputs" / "frozen_subset_500_mixed_v1" / "paired_deltas_vs_hybrid.csv"
    rows = list(csv.DictReader(paired_csv.open()))

    fig, ax = plt.subplots(figsize=(4.5, 2.5))

    comparisons = []
    for row in rows:
        if row["metric"] in ("top_5", "mrr", "top_1", "region_top_5") and row["comparator"] in ("flat_confidence_average", "geometry_only"):
            comparisons.append(row)

    labels = []
    deltas = []
    ci_lows = []
    ci_highs = []
    colors = []
    for row in comparisons:
        comp_short = "Flat" if "flat" in row["comparator"] else "Geom"
        metric_short = row["metric"].replace("_", "-")
        labels.append(f"{comp_short}\n{metric_short}")
        d = float(row["mean_delta"])
        deltas.append(d)
        ci_lows.append(float(row["ci_low"]))
        ci_highs.append(float(row["ci_high"]))
        p = float(row["exact_sign_p"])
        colors.append("#2166ac" if p < 0.001 else "#92c5de" if p < 0.05 else "#cccccc")

    y = np.arange(len(labels))
    xerr_low = [d - cl for d, cl in zip(deltas, ci_lows)]
    xerr_high = [ch - d for d, ch in zip(deltas, ci_highs)]

    ax.barh(y, deltas, color=colors, edgecolor="black", linewidth=0.5, height=0.6)
    ax.errorbar(deltas, y, xerr=[xerr_low, xerr_high], fmt="none", ecolor="black", capsize=3, linewidth=1)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("$\\Delta$ (hybrid $-$ baseline)")
    ax.invert_yaxis()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    dark_patch = mpatches.Patch(color="#2166ac", label="$p < 0.001$")
    mid_patch = mpatches.Patch(color="#92c5de", label="$p < 0.05$")
    ns_patch = mpatches.Patch(color="#cccccc", label="n.s.")
    ax.legend(handles=[dark_patch, mid_patch, ns_patch], loc="lower right", fontsize=7)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "paired_bootstrap.pdf")
    fig.savefig(FIG_DIR / "paired_bootstrap.png")
    plt.close(fig)
    print("  [3] paired_bootstrap.pdf")


def fig4_stratified_heatmap():
    """Heatmap of top-5 by dispersion and candidate count strata."""
    fisher_csv = ROOT / "outputs" / "fisher_analysis_v12" / "fisher_by_case.csv"
    frows = list(csv.DictReader(fisher_csv.open()))

    dual_gaps = [float(r["dual_gap"]) for r in frows]
    n_candidates = [int(r["n_candidates"]) for r in frows]
    disagreements = [float(r["fisher_total_disagreement"]) for r in frows]

    fig, ax = plt.subplots(figsize=(4.0, 3.0))
    sc = ax.scatter(
        n_candidates, disagreements,
        c=dual_gaps, cmap="viridis", s=8, alpha=0.6, edgecolors="none",
    )
    cbar = plt.colorbar(sc, ax=ax, label="Dual barycenter gap")
    ax.set_xlabel("Number of candidates $|\\Theta_x|$")
    ax.set_ylabel("Fisher-Rao disagreement")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "geometry_scatter.pdf")
    fig.savefig(FIG_DIR / "geometry_scatter.png")
    plt.close(fig)
    print("  [4] geometry_scatter.pdf")


if __name__ == "__main__":
    print("Generating NeurIPS figures...")
    fig1_method_comparison()
    fig2_fisher_decomposition()
    fig3_paired_bootstrap()
    fig4_stratified_heatmap()
    print("Done. Figures in:", FIG_DIR)
