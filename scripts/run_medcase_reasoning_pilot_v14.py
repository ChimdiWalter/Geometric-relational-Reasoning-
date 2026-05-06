"""MedCaseReasoning 50-case five-family pilot for Paper 2 v14.

Collects responses from five model families on a locked 50-case subset,
then evaluates using the same pipeline as the DDXPlus and DiagnosisArena benchmarks.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import sys
import time
import traceback
from pathlib import Path
from collections import defaultdict
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from geom_diag_reasoning.core.types import CaseRecord, SupportState
from geom_diag_reasoning.core.utils import normalize_key
from geom_diag_reasoning.data.medcase_reasoning_adapter import MedCaseReasoningAdapter
from geom_diag_reasoning.data.support_construction_v2 import SupportBuilderV2Config, build_support_states_v2
from geom_diag_reasoning.decision.hybrid_ranking import flagship_hybrid_scores, high_region_hybrid_scores
from geom_diag_reasoning.decision.ranking import flat_confidence_average, geometry_only_scores, rank_scores
from geom_diag_reasoning.geometry.barycenters import model_disagreement
from geom_diag_reasoning.geometry.divergences import normalize
from geom_diag_reasoning.relations.fuzzy_preorder import build_heuristic_relation_space
from geom_diag_reasoning.relations.region_builder import build_regions

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "outputs" / "paper2_native_benchmark_audit_v11" / "downloads" / "medcase_reasoning" / "data" / "test-00000-of-00001.parquet"
OUTPUT_DIR = ROOT / "outputs" / "paper2_v14_medcase_pilot"
TABLES_DIR = ROOT / "manuscripts" / "assets" / "paper2_v14" / "tables"

SAMPLE_SIZE = 50
SEED = 20260505

MODEL_PATHS = {
    "qwen": ROOT / "data" / "models" / "huggingface" / "Qwen__Qwen2.5-0.5B-Instruct",
    "deepseek": ROOT / "data" / "models" / "huggingface" / "deepseek-ai__DeepSeek-R1-Distill-Qwen-1.5B",
    "llama": ROOT / "data" / "models" / "huggingface" / "meta-llama__Llama-3.2-1B-Instruct",
}

SYSTEM_PROMPT = """You are a medical diagnostic assistant. Given a clinical case presentation, provide your differential diagnosis as a JSON object.
Respond ONLY with valid JSON in this exact format:
{"diagnoses": [{"name": "diagnosis name", "confidence": 0.9}, {"name": "second diagnosis", "confidence": 0.7}]}
List up to 8 diagnoses ordered by likelihood. Confidence should be between 0.0 and 1.0."""


def _load_env_files() -> None:
    for env_path in [ROOT / ".env", ROOT / "data" / ".env"]:
        if not env_path.exists():
            continue
        for raw in env_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def load_cases() -> list[dict]:
    adapter = MedCaseReasoningAdapter()
    all_cases = adapter.load(str(DATA_PATH))
    rng = random.Random(SEED)
    rng.shuffle(all_cases)
    selected = all_cases[:SAMPLE_SIZE]
    return [{"case_id": c.case_id, "prompt": c.prompt, "gold_labels": c.gold_labels, "metadata": c.metadata} for c in selected]


def collect_api_response(model_name: str, prompt: str) -> str:
    if model_name == "openai":
        import openai
        client = openai.OpenAI()
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
            max_tokens=1024,
        )
        return resp.choices[0].message.content or ""
    elif model_name == "anthropic":
        import anthropic
        client = anthropic.Anthropic()
        resp = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=1024,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.content[0].text if resp.content else ""
    return ""


def _generate_local(model, tokenizer, prompt: str) -> str:
    import torch

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    try:
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        text = f"{SYSTEM_PROMPT}\n\nCase: {prompt}\n\nDiagnosis:"

    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=2048).to(model.device)
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=512, temperature=0.3, do_sample=True, pad_token_id=tokenizer.eos_token_id)
    generated = tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return generated


def _load_local_model(model_path: Path, gpu_id: int = 0):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path), dtype=torch.float16, device_map={"": f"cuda:{gpu_id}"}, trust_remote_code=True
    )
    model.eval()
    return model, tokenizer


def _unload_local_model(model, tokenizer):
    import torch, gc
    del model
    del tokenizer
    gc.collect()
    torch.cuda.empty_cache()


def collect_responses(cases: list[dict], responses_path: Path) -> list[dict]:
    completed = set()
    rows = []
    if responses_path.exists():
        with open(responses_path, "r") as f:
            for line in f:
                row = json.loads(line)
                rows.append(row)
                completed.add((row["case_id"], row["model_name"]))

    models = ["openai", "anthropic", "qwen", "deepseek", "llama"]

    for model_name in models:
        needed = [(c, model_name) for c in cases if (c["case_id"], model_name) not in completed]
        if not needed:
            print(f"  {model_name}: all {len(cases)} responses already collected")
            continue
        print(f"  {model_name}: collecting {len(needed)} responses...")

        local_model = None
        local_tokenizer = None
        if model_name in MODEL_PATHS:
            try:
                local_model, local_tokenizer = _load_local_model(MODEL_PATHS[model_name])
                print(f"    loaded {model_name} on GPU")
            except Exception as e:
                print(f"    ERROR loading {model_name}: {e}")
                traceback.print_exc()
                continue

        for i, (case, mn) in enumerate(needed):
            try:
                if mn in ("openai", "anthropic"):
                    raw = collect_api_response(mn, case["prompt"])
                else:
                    raw = _generate_local(local_model, local_tokenizer, case["prompt"])

                row = {
                    "case_id": case["case_id"],
                    "model_name": mn,
                    "dataset": "medcase_reasoning",
                    "raw_response": raw,
                    "gold_labels": case["gold_labels"],
                }
                rows.append(row)
                with open(responses_path, "a") as f:
                    f.write(json.dumps(row) + "\n")
                completed.add((case["case_id"], mn))

                if (i + 1) % 10 == 0:
                    print(f"    {mn}: {i+1}/{len(needed)} done")

            except Exception as e:
                print(f"    ERROR {mn} case {case['case_id']}: {e}")
                traceback.print_exc()
                continue

        if local_model is not None:
            _unload_local_model(local_model, local_tokenizer)
            print(f"    unloaded {model_name}")

    return rows


def _json_to_list(raw: str) -> str:
    """Convert JSON diagnosis responses to numbered lists for the support-state builder."""
    import re
    try:
        text = raw.strip()
        match = re.search(r'\{.*\}', text, re.DOTALL)
        if not match:
            return raw
        parsed = json.loads(match.group())
        diagnoses = parsed.get("diagnoses", [])
        if not diagnoses:
            return raw
        lines = []
        for i, d in enumerate(diagnoses, 1):
            name = d.get("name", "")
            if name:
                lines.append(f"{i}. {name}")
        return "\n".join(lines) if lines else raw
    except (json.JSONDecodeError, AttributeError, TypeError):
        return raw


def evaluate(rows: list[dict], gold_by_case: dict[str, list[str]]) -> list[dict]:
    grouped: dict[str, dict[str, str]] = defaultdict(dict)
    for row in rows:
        raw = str(row.get("raw_response", ""))
        grouped[str(row["case_id"])][str(row["model_name"])] = _json_to_list(raw)

    by_case: list[dict] = []
    for case_id in sorted(gold_by_case):
        model_responses = grouped.get(case_id, {})
        if len(model_responses) < 2:
            continue
        case_record = CaseRecord(case_id=case_id, gold_diagnoses=gold_by_case[case_id], model_responses=model_responses)
        states, _ = build_support_states_v2(
            case_record,
            config=SupportBuilderV2Config(max_hypotheses=8, min_quality_to_keep=0.20, smoothing=0.015, rank_decay=0.72),
        )
        states = [s for s in states if s.support]
        if not states:
            continue

        labels = {key: key for state in states for key in state.support}
        space = build_heuristic_relation_space(labels)
        regions = build_regions(space)
        method_scores = {
            "flat_confidence_average": flat_confidence_average(states),
            "geometry_only": geometry_only_scores(states),
            "hybrid_geometry_relation": flagship_hybrid_scores(states, space, regions),
            "reciprocal_rank_fusion": _rrf_scores(states),
            "borda_count": _borda_scores(states),
            "random_ranking_sanity": _random_scores(states, case_id),
        }
        for state in states:
            method_scores[f"single_model::{state.model_id}"] = dict(state.support)

        disagreement = model_disagreement({s.model_id: s.support for s in states})
        for method, scores in method_scores.items():
            ranking = rank_scores(scores, labels)
            by_case.append({
                "case_id": case_id,
                "method": method,
                "n_models": len(states),
                **_metrics(ranking, gold_by_case[case_id]),
            })

    return by_case


def _rrf_scores(states: list[SupportState]) -> dict[str, float]:
    scores: dict[str, float] = defaultdict(float)
    for state in states:
        ranked = sorted(state.support.items(), key=lambda x: -x[1])
        for rank, (key, _) in enumerate(ranked):
            scores[key] += 1.0 / (60 + rank + 1)
    return dict(scores)


def _borda_scores(states: list[SupportState]) -> dict[str, float]:
    scores: dict[str, float] = defaultdict(float)
    for state in states:
        ranked = sorted(state.support.items(), key=lambda x: -x[1])
        n = len(ranked)
        for rank, (key, _) in enumerate(ranked):
            scores[key] += n - rank
    return dict(scores)


def _random_scores(states: list[SupportState], seed: str) -> dict[str, float]:
    rng = random.Random(seed)
    all_keys = {key for state in states for key in state.support}
    return {key: rng.random() for key in all_keys}


def _metrics(ranking: list[dict], gold_labels: list[str]) -> dict:
    top_labels = [r["label"] for r in ranking]
    gold_norm = {normalize_key(g) for g in gold_labels}

    def _match(label: str, gold_set: set[str]) -> bool:
        ln = normalize_key(label)
        for g in gold_set:
            if ln == g:
                return True
            if ln in g or g in ln:
                return True
            ln_tokens = set(ln.replace("_", " ").split())
            g_tokens = set(g.replace("_", " ").split())
            if ln_tokens and g_tokens:
                jaccard = len(ln_tokens & g_tokens) / len(ln_tokens | g_tokens)
                if jaccard >= 0.5:
                    return True
        return False

    exact_hits = [_match(l, gold_norm) for l in top_labels]
    mrr = 0.0
    for i, hit in enumerate(exact_hits):
        if hit:
            mrr = 1.0 / (i + 1)
            break

    return {
        "normalized_top1": int(any(exact_hits[:1])),
        "normalized_top3": int(any(exact_hits[:3])),
        "normalized_top5": int(any(exact_hits[:5])),
        "mrr_normalized": mrr,
    }


def write_summary(by_case: list[dict], out_dir: Path):
    methods = sorted(set(r["method"] for r in by_case if not r["method"].startswith("single_model::")))
    single_methods = sorted(set(r["method"] for r in by_case if r["method"].startswith("single_model::")))

    with open(out_dir / "pilot_summary.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "n_cases", "norm_top1", "norm_top3", "norm_top5", "mrr_norm"])
        for method in methods + single_methods:
            rows = [r for r in by_case if r["method"] == method]
            n = len(rows)
            if n == 0:
                continue
            writer.writerow([
                method, n,
                f"{sum(r['normalized_top1'] for r in rows)/n:.3f}",
                f"{sum(r['normalized_top3'] for r in rows)/n:.3f}",
                f"{sum(r['normalized_top5'] for r in rows)/n:.3f}",
                f"{sum(r['mrr_normalized'] for r in rows)/n:.3f}",
            ])

    print(f"\n{'Method':<35} {'N':>4} {'T1':>6} {'T3':>6} {'T5':>6} {'MRR':>6}")
    print("-" * 68)
    for method in methods + single_methods:
        rows = [r for r in by_case if r["method"] == method]
        n = len(rows)
        if n == 0:
            continue
        t1 = sum(r['normalized_top1'] for r in rows) / n
        t3 = sum(r['normalized_top3'] for r in rows) / n
        t5 = sum(r['normalized_top5'] for r in rows) / n
        mrr = sum(r['mrr_normalized'] for r in rows) / n
        print(f"  {method:<33} {n:>4} {t1:>6.3f} {t3:>6.3f} {t5:>6.3f} {mrr:>6.3f}")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading MedCaseReasoning test cases...")
    cases = load_cases()
    print(f"Selected {len(cases)} cases (seed={SEED})")

    gold_by_case = {c["case_id"]: c["gold_labels"] for c in cases}

    responses_path = OUTPUT_DIR / "responses.jsonl"
    _load_env_files()
    print("\nCollecting responses...")
    rows = collect_responses(cases, responses_path)
    print(f"Total response rows: {len(rows)}")

    print("\nEvaluating...")
    by_case = evaluate(rows, gold_by_case)

    with open(OUTPUT_DIR / "pilot_by_case.csv", "w", newline="") as f:
        if by_case:
            writer = csv.DictWriter(f, fieldnames=list(by_case[0].keys()))
            writer.writeheader()
            writer.writerows(by_case)

    write_summary(by_case, OUTPUT_DIR)

    manifest = {
        "dataset": "medcase_reasoning",
        "sample_size": SAMPLE_SIZE,
        "seed": SEED,
        "data_path": str(DATA_PATH),
        "license": "MIT",
        "source": "https://huggingface.co/datasets/zou-lab/MedCaseReasoning",
    }
    with open(OUTPUT_DIR / "pilot_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    print("\nDone. Results in", OUTPUT_DIR)
    return 0


if __name__ == "__main__":
    sys.exit(main())
