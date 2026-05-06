"""Merge cached cross-dataset response files into a common response schema."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", default="outputs/paper2_cross_dataset/feasibility_inventory.csv")
    parser.add_argument("--output", default="outputs/paper2_cross_dataset/responses/merged_response_manifest.json")
    args = parser.parse_args()
    inv = Path(args.inventory)
    cached = []
    if inv.exists():
        with inv.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                if row.get("model_responses_exist") == "True":
                    cached.append({"dataset": row["dataset"], "path": row["local_path"], "schema": "source_native_with_model_responses"})
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({"cached_sources": cached, "paid_api_enabled": False}, indent=2, sort_keys=True), encoding="utf-8")
    print(f"wrote {target}")


if __name__ == "__main__":
    main()
