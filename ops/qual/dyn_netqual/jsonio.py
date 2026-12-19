"""Canonical JSON. A written plan cannot claim T06 acceptance."""

import json
from pathlib import Path


def jsonable(value):
    """Lists and hex, so a manifest can be dumped."""
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, bytes):
        return value.hex()
    return value


def canonical(value) -> str:
    return json.dumps(jsonable(value), indent=2, sort_keys=True) + "\n"


def write_json(path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(canonical(value), encoding="utf-8")


def forbid_pass(document, path="$") -> None:
    """Refuse a plan or blocked execute that claims acceptance."""
    if isinstance(document, dict):
        if document.get("t06_pass") is True or document.get("acceptance_pass") is True:
            raise RuntimeError(f"T06 PASS at {path}")
        if document.get("hardware_pass") is True:
            raise RuntimeError(f"hardware PASS at {path}")
        if document.get("verdict") in ("PASS", "PASSED"):
            raise RuntimeError(f"PASS verdict at {path}")
        for key, item in document.items():
            forbid_pass(item, f"{path}.{key}")
    elif isinstance(document, list):
        for index, item in enumerate(document):
            forbid_pass(item, f"{path}[{index}]")
