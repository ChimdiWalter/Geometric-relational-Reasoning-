"""Safe DiagnosisArena scale-up wrapper for Paper 2 v12."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-size", type=int, required=True, choices=[100, 200])
    parser.add_argument("--mode", required=True, choices=["local", "five_family"])
    parser.add_argument("--paid-api-enabled", action="store_true")
    parser.add_argument("--run", action="store_true", help="Actually run collection/evaluation. Without this flag, print commands only.")
    args = parser.parse_args()

    if args.mode == "five_family" and not args.paid_api_enabled:
        raise SystemExit("Refusing five_family scale-up with paid API disabled. Pass --paid-api-enabled only when cost is approved.")
    config = f"configs/native_benchmarks/diagnosisarena_pilot_scale{args.sample_size}.yaml"
    collect = [
        sys.executable,
        "scripts/collect_diagnosisarena_pilot_responses.py",
        "--config",
        config,
    ]
    if args.paid_api_enabled:
        collect.append("--paid-api-enabled")
    eval_cmd = [
        sys.executable,
        "scripts/run_diagnosisarena_pilot_eval.py",
        "--responses",
        f"outputs/diagnosisarena_pilot/scale{args.sample_size}/responses.jsonl",
        "--config",
        config,
    ]
    print(" ".join(collect))
    print(" ".join(eval_cmd))
    if not args.run:
        return 0
    subprocess.check_call(collect, cwd=ROOT)
    subprocess.check_call(eval_cmd, cwd=ROOT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
