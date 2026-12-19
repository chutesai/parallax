"""Bounded capture of trunk offers at a trunk home, for offline analysis.

Off unless the home is started with `--capture-offers-dir`. It needs no sealed parameter and
does not need `update_guards` to be sealed: it records, it never decides. It changes nothing
about admission, weights or merges, and a failure to write is logged once and swallowed.

Layout under the capture directory:

    f<fragment>/views.json                    the fragment's class views (key layout), once
    f<fragment>/v<version>/<offer_id>.offer   one file per offer that PASSED intake
    commits.jsonl                             one line per committed record: every offer's
                                              disposition ("accepted" or "rejected:<reason>")

An offer is "accepted" when the commit line for its (fragment, version) says so. Each `.offer`
file is: 8 bytes magic, 4 bytes big-endian header length, a JSON header (the envelope's fields,
the home's weight, and the name and length of each lane blob), then the lane blobs as received.

Bounds: capture stops for good at `max_bytes` (default 2 GiB) or `max_offers` (default 200,000),
whichever comes first, and says so once in the log and in `capture_state.json`.
"""
from __future__ import annotations

import dataclasses
import json
import logging
import os
import re
import struct
import threading
import time
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

logger = logging.getLogger(__name__)

MAGIC = b"MOFFCAP1"
DEFAULT_MAX_BYTES = 2 * 1024 * 1024 * 1024
DEFAULT_MAX_OFFERS = 200_000
_SAFE = re.compile(r"[^A-Za-z0-9._-]")


def _safe_name(text: str) -> str:
    return _SAFE.sub("_", str(text))[:160] or "offer"


def _jsonable(value: Any) -> Any:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: _jsonable(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (bytes, bytearray)):
        return {"__bytes_hex__": bytes(value).hex()}
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


class OfferCapture:
    """Writes offers that passed intake, and each commit's dispositions, under one directory."""

    def __init__(
        self,
        directory: str | os.PathLike,
        *,
        max_bytes: int = DEFAULT_MAX_BYTES,
        max_offers: int = DEFAULT_MAX_OFFERS,
        fragments: Sequence[int] | None = None,
        views: Mapping[int, Mapping[str, Any]] | None = None,
    ) -> None:
        self.directory = Path(directory)
        self.max_bytes = max(0, int(max_bytes))
        self.max_offers = max(0, int(max_offers))
        self.fragments = None if fragments is None else {int(f) for f in fragments}
        self.bytes_written = 0
        self.offers_written = 0
        self.commits_written = 0
        self.stopped_reason = ""
        self._warned = False
        self._lock = threading.Lock()
        self.directory.mkdir(parents=True, exist_ok=True)
        self._load_state()
        if views:
            self.write_views(views)

    def write_views(self, views: Mapping[int, Mapping[str, Any]]) -> None:
        """Record each fragment's class views (key layout), which decoding a lane blob needs."""
        try:
            for fid, by_cls in views.items():
                out_dir = self.directory / f"f{int(fid)}"
                out_dir.mkdir(parents=True, exist_ok=True)
                doc = {str(cls_name): _jsonable(view) for cls_name, view in dict(by_cls).items()}
                tmp = out_dir / "views.json.tmp"
                tmp.write_text(json.dumps(doc, sort_keys=True), encoding="utf-8")
                os.replace(tmp, out_dir / "views.json")
        except Exception as exc:  # noqa: BLE001
            self._fail("writing class views", exc)

    # -- state -------------------------------------------------------------------------------
    def _state_path(self) -> Path:
        return self.directory / "capture_state.json"

    def _load_state(self) -> None:
        try:
            doc = json.loads(self._state_path().read_text(encoding="utf-8"))
            self.bytes_written = int(doc.get("bytes_written", 0))
            self.offers_written = int(doc.get("offers_written", 0))
            self.commits_written = int(doc.get("commits_written", 0))
            self.stopped_reason = str(doc.get("stopped_reason", ""))
        except (OSError, ValueError):
            return

    def _save_state(self) -> None:
        doc = {
            "bytes_written": self.bytes_written,
            "offers_written": self.offers_written,
            "commits_written": self.commits_written,
            "max_bytes": self.max_bytes,
            "max_offers": self.max_offers,
            "stopped_reason": self.stopped_reason,
        }
        tmp = self._state_path().with_suffix(".json.tmp")
        tmp.write_text(json.dumps(doc, sort_keys=True), encoding="utf-8")
        os.replace(tmp, self._state_path())

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "directory": str(self.directory),
                "bytes_written": self.bytes_written,
                "offers_written": self.offers_written,
                "commits_written": self.commits_written,
                "stopped_reason": self.stopped_reason,
            }

    def _fail(self, what: str, exc: BaseException) -> None:
        if not self._warned:
            self._warned = True
            logger.warning("offer capture: %s failed and is ignored from now on: %s", what, exc)

    # -- hooks -------------------------------------------------------------------------------
    def on_intake(self, fragment_id: int, env: Any, lanes: Mapping[str, tuple[bytes, bytes]], weight: float) -> bool:
        """Record one offer that passed intake. Returns True when a file was written."""
        try:
            fid = int(fragment_id)
            if self.fragments is not None and fid not in self.fragments:
                return False
            blobs: list[tuple[str, bytes]] = []
            for cls_name in sorted(lanes):
                fresh, debt = lanes[cls_name]
                blobs.append((f"{cls_name}.fresh", bytes(fresh or b"")))
                if debt:
                    blobs.append((f"{cls_name}.debt", bytes(debt)))
            header = {
                "v": 1,
                "captured_unix_ms": int(time.time() * 1000),
                "fragment_id": fid,
                "weight": float(weight),
                "envelope": _jsonable(env),
                "blobs": [{"name": n, "length": len(b)} for n, b in blobs],
            }
            head = json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8")
            size = len(MAGIC) + 4 + len(head) + sum(len(b) for _n, b in blobs)
            with self._lock:
                if self.stopped_reason:
                    return False
                if self.offers_written >= self.max_offers:
                    self.stopped_reason = f"max_offers {self.max_offers} reached"
                elif self.bytes_written + size > self.max_bytes:
                    self.stopped_reason = f"max_bytes {self.max_bytes} reached"
                if self.stopped_reason:
                    logger.warning("offer capture stopped: %s", self.stopped_reason)
                    self._save_state()
                    return False
                out_dir = self.directory / f"f{fid}" / f"v{int(env.version)}"
                out_dir.mkdir(parents=True, exist_ok=True)
                path = out_dir / f"{_safe_name(env.offer_id)}.offer"
                tmp = path.with_suffix(".offer.tmp")
                with open(tmp, "wb") as fh:
                    fh.write(MAGIC)
                    fh.write(struct.pack(">I", len(head)))
                    fh.write(head)
                    for _n, b in blobs:
                        fh.write(b)
                os.replace(tmp, path)
                self.bytes_written += size
                self.offers_written += 1
                if self.offers_written % 64 == 0:
                    self._save_state()
            return True
        except Exception as exc:  # noqa: BLE001 - capture must never disturb the home
            self._fail("writing an offer", exc)
            return False

    def on_commit(self, fragment_id: int, record: Any) -> bool:
        """Append the committed record's dispositions. Returns True when a line was written."""
        try:
            fid = int(fragment_id)
            if self.fragments is not None and fid not in self.fragments:
                return False
            line = {
                "fragment_id": fid,
                "version": int(getattr(record, "version", 0)),
                "kind": str(getattr(record, "kind", "")),
                "reason": str(getattr(record, "reason", "")),
                "digest": str(getattr(record, "digest", "")),
                "contributors": [
                    {
                        "offer_id": str(getattr(c, "offer_id", "")),
                        "node_id": int(getattr(c, "node_id", 0)),
                        "disposition": str(getattr(c, "disposition", "")),
                        "weight": float(getattr(c, "weight", 0.0)),
                        "c_tokens": int(getattr(c, "c_tokens", 0)),
                        "c_steps": int(getattr(c, "c_steps", 0)),
                    }
                    for c in getattr(record, "contributors", ())
                ],
            }
            raw = (json.dumps(line, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
            with self._lock:
                if self.bytes_written + len(raw) > self.max_bytes:
                    return False
                with open(self.directory / "commits.jsonl", "ab") as fh:
                    fh.write(raw)
                self.bytes_written += len(raw)
                self.commits_written += 1
                self._save_state()
            return True
        except Exception as exc:  # noqa: BLE001
            self._fail("writing a commit line", exc)
            return False


def read_captured_offer(path: str | os.PathLike) -> tuple[dict[str, Any], dict[str, bytes]]:
    """Return ``(header, {blob name: bytes})`` of one `.offer` file."""
    raw = Path(path).read_bytes()
    if raw[: len(MAGIC)] != MAGIC:
        raise ValueError(f"{path}: not a captured offer")
    (hlen,) = struct.unpack(">I", raw[len(MAGIC): len(MAGIC) + 4])
    start = len(MAGIC) + 4
    header = json.loads(raw[start: start + hlen].decode("utf-8"))
    blobs: dict[str, bytes] = {}
    pos = start + hlen
    for item in header["blobs"]:
        n = int(item["length"])
        blobs[str(item["name"])] = raw[pos: pos + n]
        pos += n
    if pos != len(raw):
        raise ValueError(f"{path}: trailing or missing bytes")
    return header, blobs


def envelope_from_header(header: Mapping[str, Any]) -> Any:
    """Rebuild the trunk `Envelope` a captured header describes."""
    from mesh.runtime.trunk_syncer.wire import Envelope, LanePacket

    doc = dict(header["envelope"])
    lane_fields = {f.name for f in dataclasses.fields(LanePacket)}
    env_fields = {f.name for f in dataclasses.fields(Envelope)}
    lanes = tuple(LanePacket(**{k: v for k, v in ln.items() if k in lane_fields}) for ln in doc.get("lanes", ()))
    kwargs = {k: v for k, v in doc.items() if k in env_fields and k != "lanes"}
    for key in ("pacing", "grant_ids"):
        if key in kwargs and isinstance(kwargs[key], list):
            kwargs[key] = tuple(kwargs[key])
    return Envelope(lanes=lanes, **kwargs)


def iter_captured_offers(directory: str | os.PathLike) -> Iterator[Path]:
    yield from sorted(Path(directory).glob("f*/v*/*.offer"))


def read_commit_lines(directory: str | os.PathLike) -> list[dict[str, Any]]:
    path = Path(directory) / "commits.jsonl"
    if not path.is_file():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def read_views(directory: str | os.PathLike, fragment_id: int) -> dict[str, Any]:
    """The class views recorded for a fragment, or an empty dict when none were recorded."""
    from mesh.runtime.trunk_syncer.merge import FragmentClassView

    path = Path(directory) / f"f{int(fragment_id)}" / "views.json"
    if not path.is_file():
        return {}
    out: dict[str, Any] = {}
    for cls_name, doc in json.loads(path.read_text(encoding="utf-8")).items():
        if not isinstance(doc, Mapping) or "keys" not in doc:
            continue
        out[str(cls_name)] = FragmentClassView(
            cls=str(doc["cls"]),
            fragment_id=int(doc["fragment_id"]),
            keys=tuple(str(k) for k in doc["keys"]),
            offsets=tuple(int(x) for x in doc["offsets"]),
            numels=tuple(int(x) for x in doc["numels"]),
            shapes=tuple(tuple(int(d) for d in shp) for shp in doc["shapes"]),
            numel=int(doc["numel"]),
            block_size=int(doc.get("block_size", 4096)),
            value_bits=int(doc.get("value_bits", 4)),
            unit_domain=doc.get("unit_domain"),
        )
    return out
