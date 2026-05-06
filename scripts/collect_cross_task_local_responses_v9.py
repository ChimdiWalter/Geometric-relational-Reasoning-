"""Collect five-family responses for Paper 2 v9 cross-task datasets.

The default model list includes OpenAI, Anthropic, Qwen, DeepSeek, and Llama.
The three open-weight models are loaded from local cached Hugging Face paths.
OpenAI and Anthropic use environment keys and therefore may incur API costs;
run with ``--models qwen deepseek llama`` for an offline-only collection pass.

The generated prompts explicitly frame MedMCQA, MedQA, and PubMedQA as
option-recovery tasks, not as native differential diagnosis. RealMedQA responses
are collected but not exact-scored unless a defensible scoring target is later
defined.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from geom_diag_reasoning.data.medmcqa_adapter import MedMCQAAdapter
from geom_diag_reasoning.data.medqa_adapter import MedQAAdapter
from geom_diag_reasoning.data.pubmedqa_adapter import PubMedQAAdapter
from geom_diag_reasoning.data.realmedqa_adapter import RealMedQAAdapter


MODEL_PATHS = {
    "qwen": "data/models/huggingface/Qwen__Qwen2.5-0.5B-Instruct",
    "deepseek": "data/models/huggingface/deepseek-ai__DeepSeek-R1-Distill-Qwen-1.5B",
    "llama": "data/models/huggingface/meta-llama__Llama-3.2-1B-Instruct",
}

API_MODELS = {
    "openai": {"provider": "openai", "model_id": "gpt-5.4", "api_key_env": "OPENAI_API_KEY"},
    "anthropic": {"provider": "anthropic", "model_id": "claude-sonnet-4-5", "api_key_env": "ANTHROPIC_API_KEY"},
}

DATASET_PATHS = {
    "medmcqa": "outputs/paper2_cross_dataset/downloads/medmcqa/data/validation-00000-of-00001.parquet",
    "medqa": "outputs/paper2_cross_dataset/downloads/medqa/med_qa_en_4options_source/validation-00000-of-00001.parquet",
    "pubmedqa": "outputs/paper2_cross_dataset/downloads/pubmedqa/pqal.zip",
    "realmedqa": "outputs/paper2_cross_dataset/downloads/realmedqa/RealMedQA.json",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-jsonl", default="outputs/paper2_cross_dataset/responses/local_cross_task_responses_v9.jsonl")
    parser.add_argument("--models", nargs="+", default=["openai", "anthropic", "qwen", "deepseek", "llama"])
    parser.add_argument("--datasets", nargs="+", default=["medmcqa", "medqa", "pubmedqa", "realmedqa"])
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--realmedqa-limit", type=int, default=25)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--api-max-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    output = Path(args.output_jsonl)
    output.parent.mkdir(parents=True, exist_ok=True)
    _load_env_files()
    completed = _completed_keys(output)
    cases_by_dataset = _load_cases(args.datasets, limit=args.limit, realmedqa_limit=args.realmedqa_limit)
    manifest_rows: list[dict[str, Any]] = []
    for model_name in args.models:
        if model_name in API_MODELS:
            model_path = None
            generator: Any = APIGenerator(
                model_name=model_name,
                max_tokens=args.api_max_tokens,
                temperature=args.temperature,
            )
        else:
            model_path = Path(MODEL_PATHS[model_name]).resolve()
            if not model_path.exists():
                manifest_rows.append({"model": model_name, "status": "missing_model", "path": str(model_path)})
                continue
            generator = None
        if args.dry_run:
            manifest_rows.append({"model": model_name, "status": "dry_run_available", "path": str(model_path) if model_path else API_MODELS[model_name]["model_id"]})
            continue
        if generator is None:
            generator = LocalGenerator(model_path=model_path, device=args.device, max_new_tokens=args.max_new_tokens)
        try:
            for dataset, cases in cases_by_dataset.items():
                for case in cases:
                    key = (dataset, case["case_id"], model_name)
                    if key in completed:
                        continue
                    prompt = _response_prompt(case)
                    raw = generator.generate(prompt)
                    row = {
                        "case_id": case["case_id"],
                        "dataset": dataset,
                        "task_type": case["task_type"],
                        "model_name": model_name,
                        "raw_response": raw,
                        "prompt": prompt,
                        "metadata": {
                            "gold_labels": case["gold_labels"],
                            "candidate_options": case.get("candidate_options"),
                            "source_path": case["metadata"].get("source_path", ""),
                            "local_model_path": str(model_path) if model_path else "",
                            "api_model_id": API_MODELS[model_name]["model_id"] if model_name in API_MODELS else "",
                            "paid_api": model_name in API_MODELS,
                        },
                    }
                    _append_jsonl(output, row)
                    completed.add(key)
            manifest_rows.append({"model": model_name, "status": "completed", "path": str(model_path) if model_path else API_MODELS[model_name]["model_id"]})
        finally:
            generator.close()
    manifest = {
        "output_jsonl": str(output),
        "models": args.models,
        "datasets": {name: len(rows) for name, rows in cases_by_dataset.items()},
        "model_status": manifest_rows,
        "paid_api": any(model in API_MODELS for model in args.models),
    }
    manifest_path = output.parent / "local_cross_task_responses_manifest_v9.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, sort_keys=True))


class LocalGenerator:
    """Small sequential local generator that frees the model after use."""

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
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=1536).to(self.device)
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
            {
                "role": "system",
                "content": "You are a careful medical QA ranker. Follow the requested output format exactly.",
            },
            {"role": "user", "content": prompt},
        ]
        try:
            return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except Exception:
            return f"System: {messages[0]['content']}\nUser: {prompt}\nAssistant:"


class APIGenerator:
    """OpenAI/Anthropic generator with the same interface as LocalGenerator."""

    def __init__(self, *, model_name: str, max_tokens: int, temperature: float) -> None:
        self.model_name = model_name
        self.spec = API_MODELS[model_name]
        self.max_tokens = max_tokens
        self.temperature = temperature
        api_key = os.environ.get(str(self.spec["api_key_env"]))
        if not api_key:
            raise RuntimeError(f"Missing {self.spec['api_key_env']} for {model_name}")
        self.api_key = api_key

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
        parts = [
            getattr(block, "text", "")
            for block in getattr(response, "content", [])
            if getattr(block, "type", "") == "text"
        ]
        return "\n".join(part for part in parts if part).strip()

    def close(self) -> None:
        return None


def _load_cases(datasets: list[str], *, limit: int, realmedqa_limit: int) -> dict[str, list[dict[str, Any]]]:
    adapters = {
        "medmcqa": MedMCQAAdapter(),
        "medqa": MedQAAdapter(),
        "pubmedqa": PubMedQAAdapter(),
        "realmedqa": RealMedQAAdapter(),
    }
    cases_by_dataset: dict[str, list[dict[str, Any]]] = {}
    for dataset in datasets:
        dataset_limit = realmedqa_limit if dataset == "realmedqa" else limit
        cases = adapters[dataset].load(DATASET_PATHS[dataset], limit=dataset_limit)
        cases_by_dataset[dataset] = [case.to_dict() for case in cases]
    return cases_by_dataset


def _response_prompt(case: dict[str, Any]) -> str:
    options = case.get("candidate_options") or []
    if options:
        letters = [chr(65 + idx) for idx in range(len(options))]
        option_lines = "\n".join(f"{letter}. {option}" for letter, option in zip(letters, options, strict=True))
        question = _question_from_prompt(case["prompt"])
        return (
            "Rank the answer options from most likely to least likely.\n"
            "Return ONLY a comma-separated list of option letters, for example: C, A, B, D.\n\n"
            f"Question:\n{question}\n\nOptions:\n{option_lines}"
        )
    return (
        "Answer the following realistic clinical question in one concise recommendation. "
        "Do not include caveats or a differential diagnosis unless necessary.\n\n"
        f"{case['prompt']}"
    )


def _question_from_prompt(prompt: str) -> str:
    marker = "Question:"
    if marker in prompt:
        rest = prompt.split(marker, 1)[1]
        if "\nA." in rest:
            return rest.split("\nA.", 1)[0].strip()
        return rest.strip()
    return prompt.strip()


def _completed_keys(path: Path) -> set[tuple[str, str, str]]:
    if not path.exists():
        return set()
    keys = set()
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            keys.add((str(row["dataset"]), str(row["case_id"]), str(row["model_name"])))
    return keys


def _load_env_files() -> None:
    """Load simple KEY=VALUE .env files without requiring python-dotenv."""
    for env_path in [
        Path(".env"),
        Path("data/.env"),
        Path(".env"),
    ]:
        if not env_path.exists():
            continue
        for raw in env_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and value and key not in os.environ:
                os.environ[key] = value


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
