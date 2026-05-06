# Geometric-Relational Diagnosis Spaces for Multi-LLM Clinical Reasoning

Code for the paper *Geometric-Relational Diagnosis Spaces for Multi-LLM Clinical Reasoning*.

## Overview

This repository implements a framework for aggregating diagnostic predictions from multiple large language models using information geometry and enriched relational structures. The core idea is to represent each model's diagnostic output as a support state on a case-specific probability simplex, then combine them using Fisher-Rao geometry and fuzzy preorder relations that capture semantic relationships between diagnoses.

### Key Components

- **Support-state construction** (`src/geom_diag_reasoning/core/`, `src/geom_diag_reasoning/data/`): Extracts ranked diagnostic hypotheses from raw LLM outputs and normalizes them into probability distributions on per-case simplexes.
- **Fisher-Rao geometry** (`src/geom_diag_reasoning/geometry/`): Computes geodesic distances, barycenters, and disagreement decompositions on the statistical manifold of diagnosis distributions.
- **Fuzzy preorder relations** (`src/geom_diag_reasoning/relations/`): Builds heuristic semantic relations (equivalence, subsumption, overlap, conflict) between diagnosis labels using lexical and structural rules.
- **Region-based quotient aggregation** (`src/geom_diag_reasoning/relations/region_builder.py`): Groups related diagnoses into compatibility regions via the fuzzy preorder, enabling relation-aware scoring.
- **Hybrid ranking** (`src/geom_diag_reasoning/decision/`): Combines geometric support with relational quotient scores, contradiction penalties, and dispersion penalties into a final diagnostic ranking.
- **Evaluation pipeline** (`scripts/`): End-to-end scripts for collecting LLM responses, computing Fisher-Rao analysis, running benchmarks (DDXPlus, DiagnosisArena, MedCaseReasoning), and generating figures/tables.

## Installation

```bash
pip install -e .
```

### Dependencies

- Python >= 3.12
- numpy, scipy
- transformers, torch (for local model inference)
- openai, anthropic (for API model inference)
- datasets (for loading HuggingFace benchmarks)
- matplotlib (for figure generation)

## Quick Start

### Run tests

```bash
PYTHONPATH=src python -m pytest tests/ -v
```

### Primary DDXPlus evaluation (uses cached frozen responses)

```bash
PYTHONPATH=src python scripts/compute_fisher_analysis.py
PYTHONPATH=src python scripts/generate_neurips_figures.py
```

### DiagnosisArena stress test (requires API keys)

```bash
PYTHONPATH=src python scripts/collect_diagnosisarena_pilot_responses.py \
  --config configs/native_benchmarks/diagnosisarena_v12_five_family200_paid.yaml \
  --paid-api-enabled
PYTHONPATH=src python scripts/run_diagnosisarena_pilot_eval.py \
  --responses outputs/diagnosisarena_pilot/v12_five_family200_paid/responses.jsonl \
  --config configs/native_benchmarks/diagnosisarena_v12_five_family200_paid.yaml
```

### MedCaseReasoning pilot (requires API keys + local models)

```bash
PYTHONPATH=src python scripts/run_medcase_reasoning_pilot_v14.py
```

### Synthetic stress tests

```bash
PYTHONPATH=src python scripts/run_paper2_synthetic_stress_v10.py
```

## Data

The primary evaluation uses the DDXPlus dataset (MIT license). DiagnosisArena and MedCaseReasoning are public HuggingFace benchmarks under MIT license. Cached frozen responses for the primary DDXPlus evaluation are included in the data directory when available; API-based response collection requires OpenAI and Anthropic API keys set as environment variables.

## Project Structure

```
src/geom_diag_reasoning/
  core/           # Types, utilities, support-state representation
  data/           # Dataset adapters (DDXPlus, DiagnosisArena, MedCaseReasoning)
  decision/       # Ranking methods: flat, geometric, hybrid
  geometry/       # Fisher-Rao metric, barycenters, divergences
  relations/      # Fuzzy preorder construction, region builder
  evaluation/     # Metrics and evaluation utilities
scripts/          # End-to-end experiment scripts
tests/            # Unit tests (pytest)
configs/          # YAML configuration files
```

## License

MIT
