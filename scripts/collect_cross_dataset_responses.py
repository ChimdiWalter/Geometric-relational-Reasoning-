"""Replay or collect Paper 2 cross-dataset model responses.

This script is intentionally conservative: by default it only indexes cached
responses and writes prompt files for missing datasets.  It does not call paid
APIs unless a future implementation explicitly enables them in config.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/cross_dataset_response_collection.yaml")
    parser.add_argument("--inventory", default="outputs/paper2_cross_dataset/feasibility_inventory.csv")
    parser.add_argument("--output-dir", default="outputs/paper2_cross_dataset/responses")
    args = parser.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    inv = Path(args.inventory)
    if inv.exists():
        with inv.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
    manifest = {
        "mode": "cached_replay_only",
        "paid_api_enabled": False,
        "cached_response_files": [row["local_path"] for row in rows if row.get("model_responses_exist") == "True"],
        "note": "No API calls are made by this script.",
    }
    (out / "response_replay_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
