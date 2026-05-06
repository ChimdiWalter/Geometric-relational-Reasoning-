"""Print a short summary of Paper 2 cross-dataset evaluation artifacts."""

from __future__ import annotations

from pathlib import Path


def main() -> None:
    report = Path("outputs/paper2_cross_dataset/evaluation/cross_dataset_report.md")
    print(report.read_text(encoding="utf-8") if report.exists() else "cross-dataset report missing")


if __name__ == "__main__":
    main()
