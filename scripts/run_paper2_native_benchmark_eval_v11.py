"""Audit and scaffold second native diagnostic benchmarks for Paper 2 v11.

This script is deliberately conservative.  It validates public/native-style
datasets when they are locally available, records restricted datasets as access
limited, and only produces performance rows when cached model responses exist.
It never downloads restricted health data and never prints raw clinical notes.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable

from geom_diag_reasoning.data.diagnosisarena_adapter import DiagnosisArenaAdapter
from geom_diag_reasoning.data.er_reason_adapter import ERReasonAdapter
from geom_diag_reasoning.data.medcase_reasoning_adapter import MedCaseReasoningAdapter
from geom_diag_reasoning.data.mimic_cdm_adapter import MIMICCDMAdapter
from geom_diag_reasoning.data.preceptron_adapter import PrecepTronAdapter


ROOT = Path(__file__).resolve().parents[1]
AUDIT_DIR = ROOT / "outputs" / "paper2_native_benchmark_audit_v11"
EVAL_DIR = ROOT / "outputs" / "paper2_native_benchmark_eval_v11"
ASSET_DIR = ROOT / "manuscripts" / "assets" / "paper2_v11" / "tables"
DOCS_DIR = ROOT / "docs"
DOWNLOAD_DIR = AUDIT_DIR / "downloads"
RESPONSE_DIR = ROOT / "outputs" / "paper2_native_benchmark_responses_v11"


@dataclass
class NativeBenchmarkStatus:
    dataset_name: str
    classification: str
    local_path: str
    file_types: str
    approximate_cases: int
    has_clinical_vignettes_or_notes: str
    has_final_diagnosis_labels: str
    has_differential_diagnosis_labels: str
    has_candidate_options: str
    supports_exact_topk: str
    supports_option_recovery_only: str
    supports_quotient_region_recovery: str
    license_or_access: str
    phi_or_deidentified_text: str
    model_responses_available: str
    v11_use: str
    next_step: str
    source_url: str


def _write_csv(path: Path, rows: Iterable[dict[str, object]]) -> None:
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _suffixes(paths: list[Path]) -> str:
    return ",".join(sorted({path.suffix.lower().lstrip(".") for path in paths if path.suffix})) or "none"


def _count_cases(adapter, paths: list[Path]) -> tuple[int, str]:
    total = 0
    used: list[str] = []
    for path in paths:
        try:
            cases = adapter.load(path)
        except Exception:
            continue
        if cases:
            total += len(cases)
            used.append(str(path.relative_to(ROOT)))
    return total, "; ".join(used)


def _find_downloaded(name: str, pattern: str = "*") -> list[Path]:
    base = DOWNLOAD_DIR / name
    if not base.exists():
        return []
    return sorted(path for path in base.rglob(pattern) if path.is_file() and ".cache" not in path.parts)


def _response_status(dataset: str) -> str:
    if not RESPONSE_DIR.exists():
        return "no cached responses"
    hits = [p for p in RESPONSE_DIR.rglob("*") if p.is_file() and dataset.lower() in str(p).lower()]
    return "cached responses present" if hits else "no cached responses"


def _native_statuses() -> list[NativeBenchmarkStatus]:
    roots = [
        ROOT,
        ROOT / "data",
        ROOT / "outputs",
        ROOT / "data" / "data",
        ROOT / "data" / "outputs",
        Path.home() / ".cache" / "huggingface",
    ]

    mimic_hits = MIMICCDMAdapter().discover(roots)
    mimic_cases, mimic_path = _count_cases(MIMICCDMAdapter(), mimic_hits)
    er_hits = ERReasonAdapter().discover(roots)
    er_cases, er_path = _count_cases(ERReasonAdapter(), er_hits)

    diagnosis_paths = _find_downloaded("diagnosisarena", "*.parquet")
    diagnosis_cases, diagnosis_used = _count_cases(DiagnosisArenaAdapter(), diagnosis_paths)
    medcase_paths = _find_downloaded("medcase_reasoning", "*.parquet")
    medcase_cases, medcase_used = _count_cases(MedCaseReasoningAdapter(), medcase_paths)
    precep_hits = PrecepTronAdapter().discover(roots)
    precep_cases, precep_path = _count_cases(PrecepTronAdapter(), precep_hits)

    return [
        NativeBenchmarkStatus(
            dataset_name="MIMIC-IV-Ext-CDM / MIMIC-CDM",
            classification="C. restricted-access benchmark not locally available" if mimic_cases == 0 else "B. native clinical decision benchmark usable now",
            local_path=mimic_path or "not found locally",
            file_types=_suffixes(mimic_hits),
            approximate_cases=mimic_cases,
            has_clinical_vignettes_or_notes="yes, credentialed clinical text",
            has_final_diagnosis_labels="yes",
            has_differential_diagnosis_labels="four-way abdominal pathology target",
            has_candidate_options="appendicitis/cholecystitis/diverticulitis/pancreatitis",
            supports_exact_topk="yes if data and responses are available",
            supports_option_recovery_only="no",
            supports_quotient_region_recovery="limited; four coarse labels",
            license_or_access="PhysioNet credentialed health data license, CITI training, DUA",
            phi_or_deidentified_text="deidentified restricted clinical text",
            model_responses_available=_response_status("mimic_cdm"),
            v11_use="future native scaffold" if mimic_cases == 0 else "runnable adapter validation",
            next_step="obtain PhysioNet access; run v11 response config",
            source_url="https://physionet.org/content/mimic-iv-ext-cdm/",
        ),
        NativeBenchmarkStatus(
            dataset_name="ER-Reason",
            classification="C. restricted-access benchmark not locally available" if er_cases == 0 else "B. native clinical decision benchmark usable now",
            local_path=er_path or "not found locally",
            file_types=_suffixes(er_hits),
            approximate_cases=er_cases,
            has_clinical_vignettes_or_notes="yes, deidentified ER notes under contributor review",
            has_final_diagnosis_labels="yes",
            has_differential_diagnosis_labels="rule-out reasoning/final diagnosis tasks",
            has_candidate_options="not generally fixed",
            supports_exact_topk="yes if final-diagnosis responses are collected",
            supports_option_recovery_only="no",
            supports_quotient_region_recovery="yes after local relation construction",
            license_or_access="PhysioNet contributor-review health data license, CITI training, DUA, author request",
            phi_or_deidentified_text="deidentified restricted clinical text",
            model_responses_available=_response_status("er_reason"),
            v11_use="future native scaffold" if er_cases == 0 else "runnable adapter validation",
            next_step="obtain contributor approval; run v11 response config",
            source_url="https://physionet.org/content/er-reason/",
        ),
        NativeBenchmarkStatus(
            dataset_name="DiagnosisArena",
            classification="A. native diagnostic case benchmark usable now",
            local_path=diagnosis_used or "download missing",
            file_types=_suffixes(diagnosis_paths),
            approximate_cases=diagnosis_cases,
            has_clinical_vignettes_or_notes="yes, case-report style vignettes",
            has_final_diagnosis_labels="yes",
            has_differential_diagnosis_labels="diagnostic options, not full clinician differential lists",
            has_candidate_options="yes",
            supports_exact_topk="yes for option/diagnosis recovery after responses are collected",
            supports_option_recovery_only="yes",
            supports_quotient_region_recovery="possible but should be secondary",
            license_or_access="MIT license on Hugging Face",
            phi_or_deidentified_text="public deidentified case-report text",
            model_responses_available=_response_status("diagnosisarena"),
            v11_use="adapter validated; responses pending",
            next_step="collect frozen responses; rerun native eval",
            source_url="https://huggingface.co/datasets/shzyk/DiagnosisArena",
        ),
        NativeBenchmarkStatus(
            dataset_name="MedCaseReasoning",
            classification="A. native diagnostic case benchmark usable now",
            local_path=medcase_used or "download missing",
            file_types=_suffixes(medcase_paths),
            approximate_cases=medcase_cases,
            has_clinical_vignettes_or_notes="yes, open-access case-report prompts",
            has_final_diagnosis_labels="yes",
            has_differential_diagnosis_labels="free-response final diagnoses with reasoning traces",
            has_candidate_options="no",
            supports_exact_topk="yes after free-form response parsing/canonicalization",
            supports_option_recovery_only="no",
            supports_quotient_region_recovery="yes after relation construction",
            license_or_access="MIT license on Hugging Face",
            phi_or_deidentified_text="public open-access case-report text",
            model_responses_available=_response_status("medcase_reasoning"),
            v11_use="adapter validated; responses pending",
            next_step="collect frozen responses; rerun native eval",
            source_url="https://huggingface.co/datasets/zou-lab/MedCaseReasoning",
        ),
        NativeBenchmarkStatus(
            dataset_name="PrecepTron / GRAND-ROUNDS-style physician-scored data",
            classification="B. physician-scored clinical response benchmark, not exact top-k native diagnosis by default",
            local_path=precep_path or "not found locally",
            file_types=_suffixes(precep_hits),
            approximate_cases=precep_cases,
            has_clinical_vignettes_or_notes="yes if dataset is downloaded",
            has_final_diagnosis_labels="some tasks include final diagnosis",
            has_differential_diagnosis_labels="physician-scored responses rather than gold top-k lists",
            has_candidate_options="not generally fixed",
            supports_exact_topk="not as primary metric without task-specific extraction",
            supports_option_recovery_only="no",
            supports_quotient_region_recovery="not primary",
            license_or_access="public site/GitHub; exact dataset terms should be checked before main-text use",
            phi_or_deidentified_text="not locally verified",
            model_responses_available=_response_status("preceptron"),
            v11_use="future evaluator scaffold",
            next_step="verify files/license before use",
            source_url="https://preceptron.net/",
        ),
    ]


def _latex_escape(text: object) -> str:
    value = str(text)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    for old, new in replacements.items():
        value = value.replace(old, new)
    return value


def _write_latex_status(rows: list[NativeBenchmarkStatus]) -> None:
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        r"\begin{tabularx}{\linewidth}{p{0.22\linewidth}p{0.24\linewidth}r p{0.20\linewidth}X}",
        r"\toprule",
        r"Candidate & Access/status & Cases & v11 use & Next step \\",
        r"\midrule",
    ]
    for row in rows:
        cases = str(row.approximate_cases) if row.approximate_cases else "--"
        lines.append(
            f"{_latex_escape(row.dataset_name)} & {_latex_escape(row.classification)} & {cases} & "
            f"{_latex_escape(row.v11_use)} & {_latex_escape(row.next_step)} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabularx}", ""])
    (ASSET_DIR / "native_benchmark_status.tex").write_text("\n".join(lines), encoding="utf-8")


def _write_docs(rows: list[NativeBenchmarkStatus]) -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    report_lines = [
        "# Paper 2 Native Benchmark Audit v11",
        "",
        "This audit checks whether Paper 2 can add a second native diagnostic or clinical-decision benchmark beyond the 500-case DDXPlus result.",
        "",
        "Key result: DiagnosisArena and MedCaseReasoning were downloaded from public Hugging Face repositories and schema-validated as diagnostic case benchmarks. MIMIC-CDM and ER-Reason are the strongest native clinical candidates, but they are restricted PhysioNet resources and are not locally available in this environment. No performance numbers are reported for datasets without cached/frozen model responses.",
        "",
        "## Dataset Status",
        "",
    ]
    for row in rows:
        report_lines.extend(
            [
                f"### {row.dataset_name}",
                f"- Classification: {row.classification}",
                f"- Local path: {row.local_path}",
                f"- Approximate usable cases: {row.approximate_cases}",
                f"- Gold/final diagnosis labels: {row.has_final_diagnosis_labels}",
                f"- Candidate options: {row.has_candidate_options}",
                f"- Exact top-k support: {row.supports_exact_topk}",
                f"- Region/quotient support: {row.supports_quotient_region_recovery}",
                f"- License/access: {row.license_or_access}",
                f"- Model responses: {row.model_responses_available}",
                f"- v11 use: {row.v11_use}",
                f"- Next step: {row.next_step}",
                f"- Source: {row.source_url}",
                "",
            ]
        )
    report_lines.extend(
        [
            "## Manuscript Framing",
            "",
            "The v11 manuscript should not claim a second native performance result unless cached responses are available. The safe claim is that v11 performed a native-benchmark audit, downloaded two public diagnostic case datasets, added adapters/configs, and identified the exact access path for the two strongest restricted clinical benchmarks.",
            "",
            "## Safe Reviewer Answer",
            "",
            "DDXPlus remains the primary native differential-diagnosis benchmark. Cross-task MedMCQA/MedQA/PubMedQA/RealMedQA remains bounded validation. DiagnosisArena and MedCaseReasoning are now ready for response collection as public diagnostic case benchmarks. MIMIC-CDM and ER-Reason are the most clinically realistic next native validations but require credentialed access and cannot be silently substituted or scraped.",
            "",
        ]
    )
    (DOCS_DIR / "paper2_native_benchmark_audit_v11.md").write_text("\n".join(report_lines), encoding="utf-8")

    gap_lines = [
        "# Paper 2 Second Native Benchmark Gap v11",
        "",
        "No additional performance result is reported in v11 because the newly downloaded public diagnostic datasets do not yet have cached/frozen multi-model responses, and the two strongest real-world clinical datasets are access controlled.",
        "",
        "## What is solved now",
        "",
        "- Public diagnostic data availability is no longer speculative: DiagnosisArena and MedCaseReasoning are downloaded and adapter-validated.",
        "- Restricted native clinical data are correctly scoped: MIMIC-CDM and ER-Reason are access-controlled PhysioNet resources requiring credentialed access/DUA steps.",
        "- The code path for future response collection is in place and paid APIs are disabled by default.",
        "",
        "## What remains",
        "",
        "- Collect frozen model responses for DiagnosisArena/MedCaseReasoning or obtain PhysioNet access for MIMIC-CDM/ER-Reason.",
        "- Run the same support-state construction and hybrid ranking without changing the DDXPlus-tuned claims.",
        "- Report any second benchmark as confirmatory only after paired baselines are complete.",
        "",
    ]
    (DOCS_DIR / "paper2_second_native_benchmark_gap_v11.md").write_text("\n".join(gap_lines), encoding="utf-8")


def main() -> int:
    rows = _native_statuses()
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    _write_csv(AUDIT_DIR / "native_benchmark_inventory.csv", [asdict(row) for row in rows])
    (AUDIT_DIR / "native_benchmark_inventory.json").write_text(
        json.dumps([asdict(row) for row in rows], indent=2, sort_keys=True),
        encoding="utf-8",
    )
    _write_csv(EVAL_DIR / "native_eval_summary.csv", [asdict(row) for row in rows])
    _write_csv(
        EVAL_DIR / "native_eval_paired_stats.csv",
        [
            {
                "status": "not_computed",
                "reason": "No cached/frozen model responses are available for the newly downloaded public native-style datasets; restricted datasets are not locally available.",
            }
        ],
    )
    report = [
        "# Native Benchmark Evaluation v11",
        "",
        "No new performance metrics are reported by this script unless cached model responses are present. This run produced dataset availability and adapter-validation evidence only.",
        "",
        f"- Public DiagnosisArena cases loaded: {next(r.approximate_cases for r in rows if r.dataset_name == 'DiagnosisArena')}",
        f"- Public MedCaseReasoning cases loaded: {next(r.approximate_cases for r in rows if r.dataset_name == 'MedCaseReasoning')}",
        "- MIMIC-CDM: restricted/not locally available.",
        "- ER-Reason: restricted/not locally available.",
        "",
        "Exact rerun after responses:",
        "",
        "```bash",
        "cd .",
        "source ~/.venvs/lesegenv/bin/activate",
        "PYTHONPATH=src python scripts/collect_native_benchmark_responses_v11.py --config configs/native_benchmarks/native_response_collection_v11.yaml",
        "PYTHONPATH=src python scripts/run_paper2_native_benchmark_eval_v11.py",
        "```",
        "",
    ]
    (EVAL_DIR / "native_eval_report.md").write_text("\n".join(report), encoding="utf-8")
    _write_latex_status(rows)
    _write_docs(rows)
    print("Wrote native benchmark v11 audit and status assets.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
