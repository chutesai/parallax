"""Canonical JSON for deterministic plan manifests."""

import json
from pathlib import Path


def canonical(value) -> str:
    return json.dumps(value, indent=2, sort_keys=True) + "\n"


def write_json(path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(canonical(value), encoding="utf-8")


def no_hardware_pass(document, path="$") -> None:
    """Refuse to emit a plan or blocked execute that claims PASS."""
    if isinstance(document, dict):
        if document.get("hardware_pass") is True or document.get("verdict") == "PASS":
            raise RuntimeError(f"hardware PASS at {path}")
        for key, item in document.items():
            no_hardware_pass(item, f"{path}.{key}")
    elif isinstance(document, list):
        for index, item in enumerate(document):
            no_hardware_pass(item, f"{path}[{index}]")
