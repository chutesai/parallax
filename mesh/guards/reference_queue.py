"""Requests to, and results from, the trusted reference machine: a spool directory.

The trunk home asks; a reference worker (`python -m mesh.guards.reference_worker`) answers. Both
are trusted-side processes; learners never see the directory. A file spool was chosen over
control store records because the control store's partitions are a fixed sealed set whose keys
are covered by signed heads (adding keys there needs the schema owner), and because a result can
be megabytes at the launch shape.

    <spool>/req/<id>.json     one request, written atomically by the home
    <spool>/res/<id>.json     its result, written atomically by the worker
    <spool>/res/<id>.bin      optional payload bytes named by the result (sha256 inside the json)
    <spool>/done/             requests the worker has answered (moved, kept for the audit trail)

Request kinds: ``recompute_window`` (layer 4) and ``loss_probe`` (layer 3). The reference machine
of a real fleet is a GPU learner on another host: share this directory with it (one writer per
subdirectory, so any file sync or network mount works) and start the worker there.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Iterator, Mapping


def _atomic_write(path: Path, data: bytes) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _safe_id(request_id: str) -> str:
    rid = str(request_id)
    if not rid or any(c not in "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ-_." for c in rid) or rid.startswith("."):
        rid = hashlib.sha256(rid.encode("utf-8")).hexdigest()[:40]
    return rid


class ReferenceSpool:
    def __init__(self, root: str | os.PathLike) -> None:
        self.root = Path(root)
        for sub in ("req", "res", "done"):
            (self.root / sub).mkdir(parents=True, exist_ok=True)

    # ---- home side -----------------------------------------------------------------------------
    def submit(self, request_id: str, kind: str, body: Mapping[str, Any], *, payload: bytes | None = None) -> str:
        rid = _safe_id(request_id)
        doc: dict[str, Any] = {"v": 1, "id": rid, "kind": str(kind), "submitted_unix_ms": int(time.time() * 1000), "body": dict(body)}
        if payload is not None:
            _atomic_write(self.root / "req" / f"{rid}.bin", bytes(payload))
            doc["payload_sha256"] = hashlib.sha256(bytes(payload)).hexdigest()
        path = self.root / "req" / f"{rid}.json"
        if not path.exists() and not (self.root / "done" / f"{rid}.json").exists():
            _atomic_write(path, json.dumps(doc, sort_keys=True).encode("utf-8"))
        return rid

    def _consume_result_path(self, path: Path) -> tuple[dict[str, Any], bytes | None] | None:
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
        payload = None
        if doc.get("payload_sha256"):
            bin_path = path.with_suffix(".bin")
            if not bin_path.is_file():
                return None  # the worker writes the payload first; a result without it is not complete
            payload = bin_path.read_bytes()
            if hashlib.sha256(payload).hexdigest() != doc["payload_sha256"]:
                doc = dict(doc, ok=False, error="payload digest mismatch")
                payload = None
        for p in (path, path.with_suffix(".bin")):
            try:
                p.unlink()
            except FileNotFoundError:
                pass
        return doc, payload

    def take_result(self, request_id: str) -> tuple[dict[str, Any], bytes | None] | None:
        """Consume the result for one specific request id if ready, else None."""
        path = self.root / "res" / f"{_safe_id(request_id)}.json"
        if not path.is_file():
            return None
        return self._consume_result_path(path)

    def wait_result(
        self, request_id: str, *, timeout_s: float = 15.0, poll_s: float = 0.01
    ) -> tuple[dict[str, Any], bytes | None] | None:
        """Wait up to `timeout_s` for one specific request id's result, consuming only that id."""
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        step = max(0.002, float(poll_s))
        while True:
            got = self.take_result(request_id)
            if got is not None:
                return got
            left = deadline - time.monotonic()
            if left <= 0.0:
                return None
            time.sleep(min(step, left))

    def take_results(
        self, *, prefix: str = "", exclude_prefixes: tuple[str, ...] = ()
    ) -> Iterator[tuple[dict[str, Any], bytes | None]]:
        """Results not yet consumed (each is yielded once, then its files are removed)."""
        for path in sorted((self.root / "res").glob(f"{prefix}*.json")):
            if exclude_prefixes and any(path.name.startswith(ex) for ex in exclude_prefixes):
                continue
            got = self._consume_result_path(path)
            if got is not None:
                yield got

    # ---- worker side ---------------------------------------------------------------------------
    def pending(self) -> list[dict[str, Any]]:
        out = []
        for path in sorted((self.root / "req").glob("*.json")):
            try:
                out.append(json.loads(path.read_text(encoding="utf-8")))
            except Exception:
                continue
        return out

    def request_payload(self, request_id: str) -> bytes | None:
        p = self.root / "req" / f"{_safe_id(request_id)}.bin"
        return p.read_bytes() if p.is_file() else None

    def answer(self, request_id: str, result: Mapping[str, Any], *, payload: bytes | None = None) -> None:
        rid = _safe_id(request_id)
        doc = dict(result, v=1, id=rid, answered_unix_ms=int(time.time() * 1000))
        if payload is not None:
            _atomic_write(self.root / "res" / f"{rid}.bin", bytes(payload))
            doc["payload_sha256"] = hashlib.sha256(bytes(payload)).hexdigest()
        _atomic_write(self.root / "res" / f"{rid}.json", json.dumps(doc, sort_keys=True).encode("utf-8"))
        for ext in (".json", ".bin"):
            src = self.root / "req" / f"{rid}{ext}"
            if src.is_file():
                if ext == ".json":
                    os.replace(src, self.root / "done" / f"{rid}.json")
                else:
                    src.unlink()

    def counts(self) -> dict[str, int]:
        return {sub: sum(1 for _ in (self.root / sub).glob("*.json")) for sub in ("req", "res", "done")}
