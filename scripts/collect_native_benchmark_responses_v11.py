"""Create safe prompt manifests for future Paper 2 v11 native benchmarks.

The script is append-only and local-first.  It does not call paid APIs unless a
future implementation explicitly enables providers in the config.  The default
behavior writes a prompt manifest with dataset/case identifiers and prompt
lengths, not raw clinical notes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from geom_diag_reasoning.data.diagnosisarena_adapter import DiagnosisArenaAdapter
from geom_diag_reasoning.data.medcase_reasoning_adapter import MedCaseReasoningAdapter


ROOT = Path(__file__).resolve().parents[1]
DOWNLOAD_DIR = ROOT / "outputs" / "paper2_native_benchmark_audit_v11" / "downloads"
OUT_DIR = ROOT / "outputs" / "paper2_native_benchmark_responses_v11"


def _load_public_cases(limit_per_dataset: int | None = 50) -> list[dict[str, object]]:
    cases = []
    datasets = [
        ("diagnosisarena", DiagnosisArenaAdapter()),
        ("medcase_reasoning", MedCaseReasoningAdapter()),
    ]
    for name, adapter in datasets:
        base = DOWNLOAD_DIR / name
        if not base.exists():
            continue
        loaded = 0
        for path in sorted(base.rglob("*.parquet")):
            if ".cache" in path.parts:
                continue
            for case in adapter.load(path):
                cases.append(
                    {
                        "dataset": case.dataset,
                        "case_id": case.case_id,
                        "task_type": case.task_type,
                        "gold_label_count": len(case.gold_labels),
                        "candidate_option_count": len(case.candidate_options or []),
                        "prompt_chars": len(case.prompt),
                        "source_path": str(path.relative_to(ROOT)),
                    }
                )
                loaded += 1
                if limit_per_dataset is not None and loaded >= limit_per_dataset:
                    break
            if limit_per_dataset is not None and loaded >= limit_per_dataset:
                break
    return cases


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/native_benchmarks/native_response_collection_v11.yaml")
    parser.add_argument("--limit-per-dataset", type=int, default=50)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prompt_manifest = _load_public_cases(args.limit_per_dataset)
    manifest_path = OUT_DIR / "prompt_manifest_public_v11.jsonl"
    with manifest_path.open("w", encoding="utf-8") as handle:
        for row in prompt_manifest:
            handle.write(json.dumps(row, sort_keys=True) + "\n")

    plan = {
        "config": args.config,
        "paid_api_enabled": False,
        "public_prompt_manifest": str(manifest_path.relative_to(ROOT)),
        "cases_in_manifest": len(prompt_manifest),
        "note": "No provider calls were made. Raw prompts are intentionally omitted from console output and manifest rows.",
    }
    (OUT_DIR / "response_collection_plan_v11.json").write_text(json.dumps(plan, indent=2, sort_keys=True), encoding="utf-8")
    (OUT_DIR / "response_collection_plan_v11.md").write_text(
        "\n".join(
            [
                "# Native Benchmark Response Collection Plan v11",
                "",
                "This run created a safe prompt manifest only. Paid API calls are disabled by default.",
                "",
                f"- Cases in manifest: {len(prompt_manifest)}",
                f"- Manifest: `{manifest_path.relative_to(ROOT)}`",
                "- Raw prompts are not printed to console.",
                "- For restricted clinical datasets, run only after credentialed access and appropriate DUA approval.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(f"Wrote prompt manifest for {len(prompt_manifest)} public diagnostic cases.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
