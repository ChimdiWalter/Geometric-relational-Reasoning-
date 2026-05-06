"""Collect locked DiagnosisArena pilot responses for Paper 2 v12.

Default mode is local/open-weight only.  API models are refused unless both the
config and command line explicitly enable paid API use.  Public reports never
print raw clinical case text; raw prompts are used only inside the restricted
response JSONL.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any

import yaml

from geom_diag_reasoning.data.diagnosisarena_adapter import DiagnosisArenaAdapter


ROOT = Path(__file__).resolve().parents[1]
API_MODELS = {
    "openai": {"provider": "openai", "model_id": "gpt-5.4", "api_key_env": "OPENAI_API_KEY"},
    "anthropic": {"provider": "anthropic", "model_id": "claude-sonnet-4-5", "api_key_env": "ANTHROPIC_API_KEY"},
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/native_benchmarks/diagnosisarena_pilot_local50.yaml")
    parser.add_argument("--paid-api-enabled", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    config_path = ROOT / args.config
    config = _load_yaml(config_path)
    out_dir = ROOT / str(config["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    root_out = ROOT / "outputs" / "diagnosisarena_pilot"
    root_out.mkdir(parents=True, exist_ok=True)

    cases = _sample_cases(config)
    _write_adapter_validation(root_out, cases, config)
    output_jsonl = out_dir / "responses.jsonl"
    completed = _completed_keys(output_jsonl)
    config_hash = _hash_text(json.dumps(config, sort_keys=True))
    model_status: list[dict[str, Any]] = []
    _load_env_files()

    paid_allowed = bool(config.get("paid_api_enabled")) and args.paid_api_enabled
    for model_name in config.get("models", []):
        if model_name in API_MODELS and not paid_allowed:
            model_status.append(
                {
                    "model": model_name,
                    "status": "skipped_api_disabled",
                    "error": "paid API disabled; rerun with config paid_api_enabled=true and --paid-api-enabled",
                }
            )
            continue
        generator: Any | None = None
        model_path = None
        try:
            if model_name in API_MODELS:
                generator = APIGenerator(model_name=model_name, config=config)
                source = API_MODELS[model_name]["model_id"]
            else:
                model_path = (ROOT / str(config["model_paths"][model_name])).resolve()
                source = str(model_path)
                if not model_path.exists():
                    model_status.append({"model": model_name, "status": "missing_model", "path": source})
                    continue
                if args.dry_run:
                    model_status.append({"model": model_name, "status": "dry_run_available", "path": source})
                    continue
                generator = LocalGenerator(
                    model_path=model_path,
                    device=str(config.get("generation", {}).get("device", "cuda:0")),
                    max_new_tokens=int(config.get("generation", {}).get("max_new_tokens", 96)),
                )
            if args.dry_run:
                model_status.append({"model": model_name, "status": "dry_run_available", "path": source})
                continue
            wrote = 0
            for case in cases:
                key = (case["case_id"], model_name)
                if key in completed:
                    continue
                raw = generator.generate(case["prompt"])
                row = {
                    "case_id": case["case_id"],
                    "dataset": "diagnosisarena",
                    "model_name": model_name,
                    "raw_response": raw,
                    "prompt_hash": _hash_text(case["prompt"]),
                    "config_hash": config_hash,
                    "metadata": {
                        "task_type": case["task_type"],
                        "gold_labels": case["gold_labels"],
                        "license": case["metadata"].get("license", ""),
                        "source_path": case["metadata"].get("source_path", ""),
                        "local_model_path": str(model_path) if model_path else "",
                        "api_model_id": API_MODELS[model_name]["model_id"] if model_name in API_MODELS else "",
                        "paid_api": model_name in API_MODELS,
                    },
                }
                _append_jsonl(output_jsonl, row)
                completed.add(key)
                wrote += 1
            model_status.append({"model": model_name, "status": "completed", "new_rows": wrote, "source": source})
        except Exception as exc:
            model_status.append({"model": model_name, "status": "failed", "error": repr(exc)})
        finally:
            if generator is not None:
                generator.close()

    manifest = {
        "config": str(config_path.relative_to(ROOT)),
        "config_hash": config_hash,
        "dataset": "diagnosisarena",
        "sample_size": len(cases),
        "models": config.get("models", []),
        "output_jsonl": str(output_jsonl.relative_to(ROOT)),
        "paid_api_enabled": paid_allowed,
        "model_status": model_status,
        "completed_response_rows": sum(1 for _ in _iter_jsonl(output_jsonl)),
        "no_raw_clinical_text_in_public_reports": True,
    }
    (out_dir / "collection_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    _write_status(out_dir / "collection_status.md", manifest)
    print(json.dumps({k: manifest[k] for k in ["sample_size", "completed_response_rows", "model_status"]}, indent=2))
    return 0


class LocalGenerator:
    def __init__(self, *, model_path: Path, device: str, max_new_tokens: int) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = device if torch.cuda.is_available() and device.startswith("cuda") else "cpu"
        dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            local_files_only=True,
            trust_remote_code=True,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        )
        self.model.to(self.device)
        self.model.eval()
        self.max_new_tokens = max_new_tokens

    def generate(self, prompt: str) -> str:
        text = self._chat_text(prompt)
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=1792).to(self.device)
        with self.torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        generated = output[0][inputs["input_ids"].shape[-1] :]
        return self.tokenizer.decode(generated, skip_special_tokens=True).strip()

    def close(self) -> None:
        del self.model
        del self.tokenizer
        if self.device.startswith("cuda"):
            self.torch.cuda.empty_cache()

    def _chat_text(self, prompt: str) -> str:
        messages = [
            {"role": "system", "content": "You are a careful clinician. Return ONLY a numbered list of diagnoses (1. through 5.). Each line must be ONLY the diagnosis name — no explanations, no reasoning, no qualifiers. Use the shortest standard clinical name."},
            {"role": "user", "content": prompt},
        ]
        try:
            return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except Exception:
            return f"System: {messages[0]['content']}\nUser: {prompt}\nAssistant:"


class APIGenerator:
    def __init__(self, *, model_name: str, config: dict[str, Any]) -> None:
        self.model_name = model_name
        self.spec = API_MODELS[model_name]
        self.max_tokens = int(config.get("generation", {}).get("api_max_tokens", 128))
        self.temperature = float(config.get("generation", {}).get("temperature", 0.0))
        key = str(self.spec["api_key_env"])
        self.api_key = os.environ.get(key)
        if not self.api_key:
            raise RuntimeError(f"Missing {key} for {model_name}")

    def generate(self, prompt: str) -> str:
        if self.spec["provider"] == "openai":
            from openai import OpenAI

            client = OpenAI(api_key=self.api_key)
            response = client.responses.create(
                model=str(self.spec["model_id"]),
                input=prompt,
                max_output_tokens=self.max_tokens,
                temperature=self.temperature,
            )
            return str(getattr(response, "output_text", "")).strip()
        from anthropic import Anthropic

        client = Anthropic(api_key=self.api_key)
        response = client.messages.create(
            model=str(self.spec["model_id"]),
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        return "\n".join(getattr(block, "text", "") for block in getattr(response, "content", [])).strip()

    def close(self) -> None:
        return None


def _sample_cases(config: dict[str, Any]) -> list[dict[str, Any]]:
    path = ROOT / str(config["dataset_path"])
    cases = [case.to_dict() for case in DiagnosisArenaAdapter().load(path)]
    rng = random.Random(int(config.get("seed", 0)))
    rng.shuffle(cases)
    return cases[: int(config.get("sample_size", 50))]


def _write_adapter_validation(root_out: Path, cases: list[dict[str, Any]], config: dict[str, Any]) -> None:
    lines = [
        "# DiagnosisArena Pilot Adapter Validation",
        "",
        f"- Dataset: diagnosisarena",
        f"- Sample size: {len(cases)}",
        f"- Seed: {config.get('seed')}",
        "- Task type: native_open_diagnostic_case",
        "- Candidate options: hidden from prompt; retained only in metadata when present",
        "- License metadata: MIT",
        "- Public reports omit raw case text.",
        "",
    ]
    (root_out / "adapter_validation.md").write_text("\n".join(lines), encoding="utf-8")
    manifest = [
        {
            "case_id": case["case_id"],
            "dataset": "diagnosisarena",
            "task_type": case["task_type"],
            "gold_label_count": len(case["gold_labels"]),
            "gold_label": " || ".join(case["gold_labels"]),
            "prompt_hash": _hash_text(case["prompt"]),
            "license": case["metadata"].get("license", ""),
        }
        for case in cases
    ]
    _write_csv(root_out / "diagnosisarena_case_manifest.csv", manifest)


def _completed_keys(path: Path) -> set[tuple[str, str]]:
    return {(str(row["case_id"]), str(row["model_name"])) for row in _iter_jsonl(path)}


def _iter_jsonl(path: Path):
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_status(path: Path, manifest: dict[str, Any]) -> None:
    lines = [
        "# DiagnosisArena Pilot Collection Status",
        "",
        f"- Sample size: {manifest['sample_size']}",
        f"- Completed response rows: {manifest['completed_response_rows']}",
        f"- Paid API enabled: {manifest['paid_api_enabled']}",
        "",
        "| Model | Status | Detail |",
        "|---|---|---|",
    ]
    for row in manifest["model_status"]:
        detail = row.get("error") or row.get("source") or row.get("path") or ""
        lines.append(f"| {row['model']} | {row['status']} | {detail} |")
    lines.extend(
        [
            "",
            "Rerun command:",
            "",
            "```bash",
            "cd .",
            "source ~/.venvs/lesegenv/bin/activate",
            f"PYTHONPATH=src python scripts/collect_diagnosisarena_pilot_responses.py --config {manifest['config']}",
            "```",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def _load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _load_env_files() -> None:
    for env_path in [ROOT / ".env", ROOT / ".env"]:
        if not env_path.exists():
            continue
        for raw in env_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


if __name__ == "__main__":
    raise SystemExit(main())
