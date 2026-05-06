"""Small dependency-free utilities for standalone experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable
import csv
import json
import math
import re


def normalize_key(text: str) -> str:
    """Normalize a diagnosis label into a stable key."""
    lowered = text.strip().lower()
    lowered = re.sub(r"[^a-z0-9]+", "_", lowered)
    lowered = re.sub(r"_+", "_", lowered).strip("_")
    return lowered or "unknown"


def ensure_dir(path: str | Path) -> Path:
    """Create and return a directory."""
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    return target


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read JSONL rows."""
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_json(path: str | Path, payload: Any) -> None:
    """Write pretty JSON."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def write_csv(path: str | Path, rows: list[dict[str, Any]]) -> None:
    """Write a list of dictionaries to CSV."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        target.write_text("", encoding="utf-8")
        return
    fieldnames = sorted({key for row in rows for key in row})
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def read_csv(path: str | Path) -> list[dict[str, str]]:
    """Read CSV rows."""
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def mean(values: Iterable[float]) -> float:
    """Return arithmetic mean or zero for empty input."""
    seq = list(values)
    return sum(seq) / len(seq) if seq else 0.0


def safe_float(value: Any, default: float = 0.0) -> float:
    """Parse a float robustly."""
    try:
        if value is None or value == "":
            return default
        parsed = float(value)
        return default if math.isnan(parsed) else parsed
    except (TypeError, ValueError):
        return default

