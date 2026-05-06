"""Download public cross-task datasets for Paper 2 v9 into a local cache.

No paid APIs are used.  We download direct HF files with huggingface_hub where
license metadata is suitable for research use or explicitly marked as requiring
careful treatment in the paper.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download

DATASETS = [
    {
        "dataset": "medmcqa",
        "repo_id": "openlifescienceai/medmcqa",
        "repo_type": "dataset",
        "license": "apache-2.0",
        "task_type": "multiple_choice_medical_qa",
        "files": [
            "data/validation-00000-of-00001.parquet",
            "data/test-00000-of-00001.parquet",
        ],
        "paper_use": "cross-task MCQ option-recovery check",
    },
    {
        "dataset": "realmedqa",
        "repo_id": "k2141255/RealMedQA",
        "repo_type": "dataset",
        "license": "cc-by-nc-4.0",
        "task_type": "clinical_decision",
        "files": ["RealMedQA.json"],
        "paper_use": "non-commercial realistic clinical QA feasibility/transfer check",
    },
    {
        "dataset": "pubmedqa",
        "repo_id": "bigbio/pubmed_qa",
        "repo_type": "dataset",
        "license": "mit",
        "task_type": "biomedical_yes_no_maybe",
        "files": ["pqal.zip", "README.md"],
        "paper_use": "labeled biomedical yes/no/maybe QA transfer check; not diagnosis",
    },
    {
        "dataset": "medqa",
        "repo_id": "fzkuji/MedQA",
        "repo_type": "dataset",
        "license": "source-specific/TODO verify before main-text claims",
        "task_type": "multiple_choice_medical_qa",
        "files": [
            "med_qa_en_4options_source/validation-00000-of-00001.parquet",
            "med_qa_en_4options_source/test-00000-of-00001.parquet",
        ],
        "paper_use": "optional MCQ check only after license verification",
        "optional": True,
    },
]


def download(output_dir: str | Path) -> list[dict[str, Any]]:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    for spec in DATASETS:
        ds_dir = root / spec["dataset"]
        ds_dir.mkdir(parents=True, exist_ok=True)
        downloaded = []
        errors = []
        for filename in spec["files"]:
            try:
                local = hf_hub_download(
                    repo_id=spec["repo_id"],
                    repo_type=spec["repo_type"],
                    filename=filename,
                    local_dir=ds_dir,
                    local_dir_use_symlinks=False,
                )
                downloaded.append(local)
            except Exception as exc:  # noqa: BLE001
                errors.append({"file": filename, "error": str(exc)})
        row = {
            "dataset": spec["dataset"],
            "repo_id": spec["repo_id"],
            "license": spec["license"],
            "task_type": spec["task_type"],
            "paper_use": spec["paper_use"],
            "downloaded_files": downloaded,
            "errors": errors,
        }
        (ds_dir / "dataset_download_manifest.json").write_text(json.dumps(row, indent=2, sort_keys=True), encoding="utf-8")
        rows.append(row)
    (root / "download_manifest.json").write_text(json.dumps(rows, indent=2, sort_keys=True), encoding="utf-8")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="outputs/paper2_cross_dataset/downloads")
    args = parser.parse_args()
    rows = download(args.output_dir)
    print(json.dumps(rows, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
