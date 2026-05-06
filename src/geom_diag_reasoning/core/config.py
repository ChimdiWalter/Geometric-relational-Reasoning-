"""Minimal config helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import json


def load_config(path: str | Path) -> dict[str, Any]:
    """Load JSON or simple YAML-like key-value configs.

    The project avoids mandatory YAML dependencies. For `.yaml` files this
    parser supports the simple scalar/list structures used in `configs/`.
    """
    source = Path(path)
    text = source.read_text(encoding="utf-8")
    if source.suffix.lower() == ".json":
        return dict(json.loads(text))
    config: dict[str, Any] = {}
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        key, value = line.split(":", 1)
        value = value.strip()
        if value.startswith("[") and value.endswith("]"):
            config[key.strip()] = [item.strip().strip("'\"") for item in value[1:-1].split(",") if item.strip()]
        elif value.lower() in {"true", "false"}:
            config[key.strip()] = value.lower() == "true"
        else:
            config[key.strip()] = value.strip("'\"")
    return config

