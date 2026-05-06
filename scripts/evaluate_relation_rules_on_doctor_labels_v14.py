"""Evaluate Paper 2 relation heuristics against expert doctor labels.

Uses the 117 exact-agreement consensus pairs from Paper 1 doctor-label annotations
as an auxiliary relation-semantics sanity check.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from geom_diag_reasoning.relations.fuzzy_preorder import score_pair
from geom_diag_reasoning.core.types import RelationKind

DOCTOR_LABEL_DIR = ROOT / "data" / "doctor_labels"
PACKET_A = DOCTOR_LABEL_DIR / "relation_annotations_expert_packet_A(1).csv"
PACKET_B = DOCTOR_LABEL_DIR / "relation_annotations_expert_packet_B(1).csv"

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs" / "paper2_v14_doctor_relation_validation"
TABLES_DIR = Path(__file__).resolve().parent.parent / "manuscripts" / "assets" / "paper2_v14" / "tables"

LABEL_MAP = {
    "equivalent": "equivalent",
    "subsumes": "subsumes",
    "subsumed_by": "subsumed_by",
    "conflicts": "conflicts",
    "overlaps": "overlaps",
    "independent": "independent",
}

RELATION_TO_LABEL = {
    RelationKind.EQUIVALENT: "equivalent",
    RelationKind.SUBSUMES: "subsumes",
    RelationKind.SUBSUMED_BY: "subsumed_by",
    RelationKind.CONFLICTS: "conflicts",
    RelationKind.OVERLAPS: "overlaps",
    RelationKind.INDEPENDENT: "independent",
}


def load_annotations(path: Path) -> list[dict]:
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("gold_relation") and row["gold_relation"].strip():
                rows.append(row)
    return rows


def build_consensus(packets: list[list[dict]]) -> list[dict]:
    by_pair: dict[str, dict[str, str]] = defaultdict(dict)
    meta: dict[str, dict] = {}
    for packet in packets:
        for row in packet:
            pid = row["pair_id"]
            annotator = row["annotator"]
            label = row["gold_relation"].strip().lower()
            by_pair[pid][annotator] = label
            if pid not in meta:
                meta[pid] = {"source": row["source"], "target": row["target"]}

    consensus = []
    for pid, labels in by_pair.items():
        if len(labels) >= 2:
            vals = list(labels.values())
            if vals[0] == vals[1]:
                consensus.append({
                    "pair_id": pid,
                    "source": meta[pid]["source"],
                    "target": meta[pid]["target"],
                    "gold_label": vals[0],
                })
    return consensus


def evaluate(consensus: list[dict]) -> dict:
    gold_labels_all = sorted(set(r["gold_label"] for r in consensus))
    pred_labels_all = sorted(RELATION_TO_LABEL.values())
    all_labels = sorted(set(gold_labels_all) | set(pred_labels_all))

    correct = 0
    total = len(consensus)
    per_label_tp: Counter = Counter()
    per_label_fp: Counter = Counter()
    per_label_fn: Counter = Counter()
    confusion: dict[str, Counter] = {g: Counter() for g in all_labels}
    predictions = []

    for row in consensus:
        source = row["source"]
        target = row["target"]
        gold = row["gold_label"]

        edge = score_pair(source, target)
        pred = RELATION_TO_LABEL[edge.relation]

        predictions.append({
            "pair_id": row["pair_id"],
            "source": source,
            "target": target,
            "gold": gold,
            "pred": pred,
            "correct": gold == pred,
            "evidence": edge.evidence,
        })

        confusion[gold][pred] += 1
        if gold == pred:
            correct += 1
            per_label_tp[gold] += 1
        else:
            per_label_fp[pred] += 1
            per_label_fn[gold] += 1

    accuracy = correct / total if total else 0

    per_label_f1 = {}
    for label in all_labels:
        tp = per_label_tp[label]
        fp = per_label_fp[label]
        fn = per_label_fn[label]
        precision = tp / (tp + fp) if (tp + fp) else 0
        recall = tp / (tp + fn) if (tp + fn) else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0
        per_label_f1[label] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": per_label_tp[label] + per_label_fn[label],
        }

    macro_f1 = sum(v["f1"] for v in per_label_f1.values() if v["support"] > 0) / max(1, sum(1 for v in per_label_f1.values() if v["support"] > 0))

    independent_baseline_correct = sum(1 for r in consensus if r["gold_label"] == "independent")
    independent_baseline_acc = independent_baseline_correct / total if total else 0

    return {
        "total_pairs": total,
        "correct": correct,
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "independent_baseline_accuracy": round(independent_baseline_acc, 4),
        "per_label_f1": per_label_f1,
        "confusion": {g: dict(c) for g, c in confusion.items()},
        "predictions": predictions,
        "gold_label_distribution": dict(Counter(r["gold_label"] for r in consensus)),
    }


def write_latex_table(results: dict, path: Path) -> None:
    lines = [
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Relation & Support & Precision & Recall & F1 & Gold \% \\",
        r"\midrule",
    ]
    total = results["total_pairs"]
    for label in ["equivalent", "subsumes", "subsumed_by", "overlaps", "conflicts", "independent"]:
        stats = results["per_label_f1"].get(label, {"precision": 0, "recall": 0, "f1": 0, "support": 0})
        pct = round(100 * stats["support"] / total, 1) if total else 0
        lines.append(
            f"  {label} & {stats['support']} & {stats['precision']:.3f} & {stats['recall']:.3f} & {stats['f1']:.3f} & {pct}\\% \\\\"
        )
    lines.append(r"\midrule")
    lines.append(f"  Overall accuracy & \\multicolumn{{4}}{{r}}{{{results['accuracy']:.3f}}} & --- \\\\")
    lines.append(f"  Macro-F1 & \\multicolumn{{4}}{{r}}{{{results['macro_f1']:.3f}}} & --- \\\\")
    lines.append(f"  Independent baseline & \\multicolumn{{4}}{{r}}{{{results['independent_baseline_accuracy']:.3f}}} & --- \\\\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_confusion_csv(results: dict, path: Path) -> None:
    labels = ["equivalent", "subsumes", "subsumed_by", "overlaps", "conflicts", "independent"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["gold\\pred"] + labels)
        for g in labels:
            row = [g] + [results["confusion"].get(g, {}).get(p, 0) for p in labels]
            writer.writerow(row)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    packet_a = load_annotations(PACKET_A)
    packet_b = load_annotations(PACKET_B)
    print(f"Loaded {len(packet_a)} annotated rows from packet A")
    print(f"Loaded {len(packet_b)} annotated rows from packet B")

    consensus = build_consensus([packet_a, packet_b])
    print(f"Exact-agreement consensus pairs: {len(consensus)}")

    if not consensus:
        print("ERROR: No consensus pairs found. Check data paths.")
        sys.exit(1)

    results = evaluate(consensus)

    print(f"\nAccuracy: {results['accuracy']:.4f}")
    print(f"Macro-F1: {results['macro_f1']:.4f}")
    print(f"Independent baseline: {results['independent_baseline_accuracy']:.4f}")
    print(f"Gold distribution: {results['gold_label_distribution']}")
    print(f"\nPer-label F1:")
    for label, stats in results["per_label_f1"].items():
        if stats["support"] > 0:
            print(f"  {label}: P={stats['precision']:.3f} R={stats['recall']:.3f} F1={stats['f1']:.3f} (n={stats['support']})")

    print(f"\nConfusion matrix:")
    labels = ["equivalent", "subsumes", "subsumed_by", "overlaps", "conflicts", "independent"]
    print(f"  {'gold\\pred':>15} " + " ".join(f"{l:>12}" for l in labels))
    for g in labels:
        row = " ".join(f"{results['confusion'].get(g, {}).get(p, 0):>12}" for p in labels)
        print(f"  {g:>15} {row}")

    summary_path = OUTPUT_DIR / "doctor_relation_validation_summary.json"
    summary_out = {k: v for k, v in results.items() if k != "predictions"}
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_out, f, indent=2)
    print(f"\nSummary written to {summary_path}")

    pred_path = OUTPUT_DIR / "doctor_relation_predictions.csv"
    with open(pred_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["pair_id", "source", "target", "gold", "pred", "correct", "evidence"])
        writer.writeheader()
        for p in results["predictions"]:
            writer.writerow(p)
    print(f"Predictions written to {pred_path}")

    write_confusion_csv(results, OUTPUT_DIR / "confusion_matrix.csv")
    write_latex_table(results, TABLES_DIR / "doctor_relation_validation.tex")
    print(f"LaTeX table written to {TABLES_DIR / 'doctor_relation_validation.tex'}")


if __name__ == "__main__":
    main()
