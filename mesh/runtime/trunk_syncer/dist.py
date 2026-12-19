"""The distribution tier of the trunk lane (sealed ``legacy_trunk_home.dist_mirrors``; DIST_TIER.md).

Published trunk blobs are immutable and named by the hash of their bytes, and the name reaches a
learner inside a record its home signed. So the bytes can come from a machine that is trusted for
nothing: a MIRROR. This module holds every part of that path:

* the sealed key and the signed, short-lived MIRROR LIST (``sign_list`` / ``verify_list``);
* the mirror server (``serve_mirror``): ``GET /b/<name>`` with ranges, a signed ``PUT /b/<name>``
  whose body must hash to the name, ``GET`` and ``PUT /list``, and a pull from its peer mirrors of
  a blob it was asked for and does not hold. It holds public keys only;
* the home's side (``MirrorPusher``): push a blob to the mirrors BEFORE its record is committed and
  say in the record which mirrors acknowledged it (``dist.seq``, ``dist.mask``);
* the learner's side (``MirrorFetcher``, ``MirrorBlobTransport``): records from the relay without
  their blobs, each blob by outbound HTTP from the mirrors the record names, then the other mirrors,
  then the relay RPC. Bytes that do not hash to the name are dropped and their mirror avoided;
* the director (``python -m mesh.runtime.trunk_syncer.dist director``): signs a new list from the
  operator's file of mirrors and its own health probes and hands it to the mirrors.

A learner under this key opens outbound connections only. Nothing here listens in a learner.

    python -m mesh.runtime.trunk_syncer.dist init-key --key-file K
    python -m mesh.runtime.trunk_syncer.dist mirror --directory D --run-id R --sealed-json F --port P ...
    python -m mesh.runtime.trunk_syncer.dist director --key-file K --run-id R --sealed-json F --mirrors-file M ...

Without the sealed key none of this is constructed and every blob comes from the relay RPC as before.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import hashlib
import http.client
import json
import os
import signal
import sys
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from urllib.parse import urlsplit

__all__ = [
    "SEALED_KEY", "STAT_SEQ", "STAT_MASK", "DistConfig", "DistError", "MirrorList", "MirrorListFollower",
    "MirrorPusher", "MirrorFetcher", "MirrorBlobTransport", "FetchResult", "config_from_sealed", "validate_sealed",
    "sign_list", "verify_list", "name_of_cid", "serve_mirror", "learner_fetcher", "home_pusher", "main",
]

SEALED_KEY = "dist_mirrors"
STAT_SEQ, STAT_MASK = "dist.seq", "dist.mask"      # record statistics are numbers: both stay under 2**32
MAX_MIRRORS = 32
MAX_LIST_BYTES = 262144
AUTH_HEADER = "X-Mesh-Dist-Auth"
_LIST_KIND = "mesh-dist-list"
_PUT_KIND = "mesh-dist-put"
_HEDGE_FLOOR_BPS = 125_000.0                       # with hedging: the pace under which a transfer no longer holds off the next mirror
_AVOID_CAP = 16                                    # a failed mirror is avoided for at most this many times avoid_s

_INT_KEYS: dict[str, tuple[int, int]] = {
    "v": (1, 1),
    "k": (0, MAX_MIRRORS),                 # mirrors that must acknowledge a blob before its record is built
    "push_wait_ms": (0, 60_000),           # the longest a record waits for them
    "push_grace_ms": (0, 10_000),          # once k have acknowledged: how long the others are still waited for
    "list_ttl_s": (4, 86_400),             # the lifetime of a mirror list
    "mirror_timeout_ms": (100, 120_000),   # the longest a learner waits for one mirror to start answering
    "avoid_s": (1, 3_600),                 # the first time a failed mirror is avoided; doubles to 16 times this
    # a learner that has no answer from a mirror after this long asks the next mirror as well and takes the
    # first blob that verifies (0: one mirror at a time, each waited for up to mirror_timeout_ms)
    "hedge_ms": (0, 60_000),
    # volunteer mirrors (section 5a): learners that opted in to serve, tested by the trusted side before listing
    "volunteers": (0, 1),                  # 1: the director lists tested volunteers and fetchers use them
    "volunteer_tries": (0, 8),             # volunteers a fetcher asks for a blob before a trusted mirror
    "volunteer_neighbours": (1, 64),       # the volunteers one fetcher uses at all (its connections are bounded by this)
    "volunteer_probe_s": (1, 3_600),       # how often a listed volunteer is tested again
    "volunteer_bar_s": (1, 86_400),        # how long a learner whose volunteer served wrong bytes may not volunteer
    "volunteer_min_kbps": (0, 10_000_000), # a volunteer measured slower than this is not listed
    "volunteer_max": (1, 1024),            # volunteers in one list
    "volunteer_loopback": (0, 1),          # PROOF RUNS ONLY: loopback addresses may be listed (everything on one host)
}
_DEFAULTS = {"k": 1, "push_wait_ms": 1500, "push_grace_ms": 100, "list_ttl_s": 120, "mirror_timeout_ms": 4000, "avoid_s": 15,
             "hedge_ms": 0, "volunteers": 0, "volunteer_tries": 2, "volunteer_neighbours": 4, "volunteer_probe_s": 30,
             "volunteer_bar_s": 600, "volunteer_min_kbps": 0, "volunteer_max": 256, "volunteer_loopback": 0}


class DistError(ValueError):
    """A mirror list, a push or a name that is not what it must be."""


def validate_sealed(value: Any) -> None:
    """Refuse a malformed sealed ``dist_mirrors`` value (ValueError). Called by the run-object validator."""
    if not isinstance(value, dict):
        raise ValueError(f"{SEALED_KEY} must be a map")
    unknown = sorted(set(value) - set(_INT_KEYS) - {"keys"})
    if unknown:
        raise ValueError(f"{SEALED_KEY} has unknown keys {unknown}")
    if value.get("v") != 1:
        raise ValueError(f"{SEALED_KEY}.v must be 1")
    for key, raw in value.items():
        if key == "keys":
            continue
        lo, hi = _INT_KEYS[key]
        if isinstance(raw, bool) or not isinstance(raw, int) or not lo <= raw <= hi:
            raise ValueError(f"{SEALED_KEY}.{key} must be an integer in {lo}..{hi}")
    keys = value.get("keys")
    if not isinstance(keys, list) or not keys or len(keys) > 8:
        raise ValueError(f"{SEALED_KEY}.keys must be a list of 1 to 8 public keys")
    for k in keys:
        if not isinstance(k, str) or len(k) != 64:
            raise ValueError(f"{SEALED_KEY}.keys entries must be 32-byte keys in hex")
        try:
            bytes.fromhex(k)
        except ValueError as exc:
            raise ValueError(f"{SEALED_KEY}.keys entries must be 32-byte keys in hex") from exc


@dataclass(frozen=True)
class DistConfig:
    keys: tuple[bytes, ...]
    k: int = _DEFAULTS["k"]
    push_wait_ms: int = _DEFAULTS["push_wait_ms"]
    push_grace_ms: int = _DEFAULTS["push_grace_ms"]
    list_ttl_s: int = _DEFAULTS["list_ttl_s"]
    mirror_timeout_ms: int = _DEFAULTS["mirror_timeout_ms"]
    avoid_s: int = _DEFAULTS["avoid_s"]
    hedge_ms: int = _DEFAULTS["hedge_ms"]
    volunteers: int = _DEFAULTS["volunteers"]
    volunteer_tries: int = _DEFAULTS["volunteer_tries"]
    volunteer_neighbours: int = _DEFAULTS["volunteer_neighbours"]
    volunteer_probe_s: int = _DEFAULTS["volunteer_probe_s"]
    volunteer_bar_s: int = _DEFAULTS["volunteer_bar_s"]
    volunteer_min_kbps: int = _DEFAULTS["volunteer_min_kbps"]
    volunteer_max: int = _DEFAULTS["volunteer_max"]
    volunteer_loopback: int = _DEFAULTS["volunteer_loopback"]


def config_from_sealed(value: Any) -> DistConfig | None:
    """The configuration a sealed value selects; None when the key is absent."""
    if not value:
        return None
    validate_sealed(value)
    kw = {k: int(value[k]) for k in _DEFAULTS if k in value}
    return DistConfig(keys=tuple(bytes.fromhex(k) for k in value["keys"]), **kw)


# --------------------------------------------------------------------------
# names
# --------------------------------------------------------------------------

_HEX = frozenset("0123456789abcdef")


def cid_of_bytes(blob: bytes) -> str:
    """The content id of the trunk lane (``wire.cid_of``), restated here so a mirror imports nothing heavy."""
    return "b2:" + hashlib.blake2b(bytes(blob), digest_size=32).hexdigest()


def name_of_cid(cid: str) -> str:
    """The name a blob has on a mirror: ``b2-<64 hex>``. Refuses anything that is not a trunk content id."""
    cid = str(cid)
    if len(cid) != 67 or not cid.startswith("b2:") or not set(cid[3:]) <= _HEX:
        raise DistError("not a trunk content id")
    return "b2-" + cid[3:]


def _is_name(name: str) -> bool:
    return isinstance(name, str) and len(name) == 67 and name.startswith("b2-") and set(name[3:]) <= _HEX


def _cid_of_name(name: str) -> str:
    return "b2:" + name[3:]


def _clean_url(url: str) -> str:
    url = str(url).strip().rstrip("/")
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.netloc or len(url) > 256:
        raise DistError(f"not a mirror address: {url!r}")
    return url


# --------------------------------------------------------------------------
# the signed mirror list
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class MirrorList:
    run_id: str
    seq: int
    issued: int
    expires: int
    mirrors: tuple[str, ...]
    signed: bytes = b""
    volunteers: tuple[tuple[str, str, int], ...] = ()      # (address, the learner's node id, measured kbit/s): untrusted, tested
    registrar: str = ""                                    # where complaints and byte counts go

    def named(self, mask: int) -> tuple[str, ...]:
        return tuple(u for i, u in enumerate(self.mirrors) if (int(mask) >> i) & 1)


def _signing_key(seed_or_key: Any) -> Any:
    from nacl.signing import SigningKey

    return seed_or_key if isinstance(seed_or_key, SigningKey) else SigningKey(bytes(seed_or_key))


def load_key(path: str | os.PathLike) -> Any:
    raw = Path(path).read_bytes()
    if len(raw) != 32:
        raise DistError("a distribution key file holds 32 bytes")
    return _signing_key(raw)


def sign_list(signing_key: Any, *, run_id: str, seq: int, mirrors: Sequence[str], ttl_s: int, now: float | None = None,
              volunteers: Sequence[Sequence[Any]] = (), registrar: str = "") -> bytes:
    """A signed mirror list. ``seq`` orders lists; a list is dead ``ttl_s`` after it was issued. ``volunteers``:
    (address, node id, measured kbit/s) of learners that serve and passed the trusted side's test."""
    key = _signing_key(signing_key)
    issued = int(time.time() if now is None else now)
    urls = [_clean_url(u) for u in mirrors]
    if len(urls) > MAX_MIRRORS or len(set(urls)) != len(urls):
        raise DistError(f"a mirror list holds at most {MAX_MIRRORS} different mirrors")
    if not 0 < int(seq) < 2 ** 32:
        raise DistError("a mirror list's sequence number is 1 .. 2**32 - 1")
    doc = {"v": 1, "kind": _LIST_KIND, "run_id": str(run_id), "seq": int(seq), "issued": issued,
           "expires": issued + int(ttl_s), "mirrors": urls}
    if volunteers:
        doc["volunteers"] = [[_clean_url(u), str(n), int(k)] for u, n, k in volunteers]
    if registrar:
        doc["registrar"] = _clean_url(registrar)
    body = json.dumps(doc, sort_keys=True, separators=(",", ":"))
    sig = key.sign(_LIST_KIND.encode() + b"\n" + body.encode()).signature
    return json.dumps({"body": body, "key": bytes(key.verify_key).hex(), "sig": sig.hex()}, sort_keys=True).encode()


def verify_list(signed: bytes, keys: Sequence[bytes], *, run_id: str, now: float | None = None) -> MirrorList:
    """The list inside ``signed`` if one of ``keys`` signed it for this run and it has not expired."""
    from nacl.exceptions import BadSignatureError
    from nacl.signing import VerifyKey

    if not isinstance(signed, (bytes, bytearray)) or not 0 < len(signed) <= MAX_LIST_BYTES:
        raise DistError("mirror list empty or oversized")
    try:
        outer = json.loads(bytes(signed).decode("utf-8"))
        body_s, key_hex, sig_hex = outer["body"], outer["key"], outer["sig"]
        key, sig = bytes.fromhex(key_hex), bytes.fromhex(sig_hex)
        if not isinstance(body_s, str):
            raise TypeError("body")
    except (ValueError, KeyError, TypeError) as exc:
        raise DistError("mirror list is not well formed") from exc
    if key not in tuple(bytes(k) for k in keys):
        raise DistError("mirror list is signed by a key the run did not seal")
    try:
        VerifyKey(key).verify(_LIST_KIND.encode() + b"\n" + body_s.encode(), sig)
    except (BadSignatureError, ValueError) as exc:
        raise DistError("mirror list signature does not verify") from exc
    try:
        body = json.loads(body_s)
        if body.get("v") != 1 or body.get("kind") != _LIST_KIND:
            raise DistError("mirror list has an unknown form")
        if str(body["run_id"]) != str(run_id):
            raise DistError("mirror list is for another run")
        seq, issued, expires = int(body["seq"]), int(body["issued"]), int(body["expires"])
        mirrors = tuple(_clean_url(u) for u in body["mirrors"])
        volunteers = tuple((_clean_url(u), str(n), int(k)) for u, n, k in (body.get("volunteers") or []))
        registrar = _clean_url(body["registrar"]) if body.get("registrar") else ""
    except (KeyError, TypeError, ValueError) as exc:
        if isinstance(exc, DistError):
            raise
        raise DistError("mirror list is not well formed") from exc
    if not 0 < seq < 2 ** 32 or len(mirrors) > MAX_MIRRORS or len(set(mirrors)) != len(mirrors):
        raise DistError("mirror list is not well formed")
    if expires <= (time.time() if now is None else now):
        raise DistError("mirror list has expired")
    if len(volunteers) > 1024:
        raise DistError("mirror list is not well formed")
    return MirrorList(run_id=str(run_id), seq=seq, issued=issued, expires=expires, mirrors=mirrors, signed=bytes(signed),
                      volunteers=volunteers, registrar=registrar)


def _put_message(run_id: str, name: str, length: int, expires: int) -> bytes:
    return f"{_PUT_KIND}\n{run_id}\n{name}\n{int(length)}\n{int(expires)}".encode()


def put_auth(signing_key: Any, *, run_id: str, name: str, length: int, ttl_s: int = 120, now: float | None = None) -> str:
    key = _signing_key(signing_key)
    expires = int(time.time() if now is None else now) + int(ttl_s)
    sig = key.sign(_put_message(run_id, name, length, expires)).signature
    return f"{bytes(key.verify_key).hex()}:{expires}:{sig.hex()}"


def check_put_auth(header: str, keys: Sequence[bytes], *, run_id: str, name: str, length: int, now: float | None = None) -> None:
    from nacl.exceptions import BadSignatureError
    from nacl.signing import VerifyKey

    try:
        key_hex, expires_s, sig_hex = str(header).split(":")
        key, expires, sig = bytes.fromhex(key_hex), int(expires_s), bytes.fromhex(sig_hex)
    except ValueError as exc:
        raise DistError("push is not signed") from exc
    now = time.time() if now is None else now
    if key not in tuple(bytes(k) for k in keys):
        raise DistError("push is signed by a key the run did not seal")
    if not now < expires <= now + 3600:
        raise DistError("push signature has expired")
    try:
        VerifyKey(key).verify(_put_message(run_id, name, length, expires), sig)
    except (BadSignatureError, ValueError) as exc:
        raise DistError("push signature does not verify") from exc


# --------------------------------------------------------------------------
# HTTP client: one persistent connection per (thread, mirror)
# --------------------------------------------------------------------------

class _Http:
    """Outbound requests on persistent connections: a few idle connections are kept per address and a
    request takes one, so the number opened follows how many requests run at once, not how many are
    made. Opens connections; never listens."""

    def __init__(self, timeout_s: float, *, max_idle: int = 4) -> None:
        self.timeout_s = float(timeout_s)
        self.max_idle = int(max_idle)
        self._lock = threading.Lock()
        self._idle: dict[str, list] = {}
        self.connections_opened = 0

    def _take(self, url: str) -> tuple[Any, bool]:
        with self._lock:
            idle = self._idle.get(url)
            if idle:
                return idle.pop(), True
            self.connections_opened += 1
        parts = urlsplit(url)
        cls = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
        return cls(parts.netloc, timeout=self.timeout_s), False

    def _give(self, url: str, conn: Any) -> None:
        with self._lock:
            idle = self._idle.setdefault(url, [])
            if len(idle) < self.max_idle:
                idle.append(conn)
                return
        self._shut(conn)

    @staticmethod
    def _shut(conn: Any) -> None:
        try:
            conn.close()
        except OSError:
            pass

    def close(self) -> None:
        with self._lock:
            conns = [c for idle in self._idle.values() for c in idle]
            self._idle.clear()
        for conn in conns:
            self._shut(conn)

    def request(self, url: str, method: str, path: str, *, body: bytes | None = None, headers: Mapping[str, str] | None = None,
                limit: int = 1 << 30, min_rate_bps: int = 262_144,
                on_answer: Callable[[int], None] | None = None) -> tuple[int, dict[str, str], bytes]:
        """(status, headers, body). Raises OSError / http.client.HTTPException when the mirror cannot be
        reached, answers too slowly or sends more than ``limit``. A connection that had gone stale while
        idle is opened again once. ``on_answer`` is called with the answer's length when its headers have arrived."""
        base = urlsplit(url).path.rstrip("/")
        for attempt in (0, 1):
            conn, reused = self._take(url)
            t0 = time.monotonic()
            try:
                conn.request(method, base + path, body=body, headers=dict(headers or {}))
                resp = conn.getresponse()
            except (OSError, http.client.HTTPException):
                self._shut(conn)
                if reused and attempt == 0:
                    continue                       # an idle connection the mirror had closed: one fresh try
                raise
            try:
                length = resp.getheader("Content-Length")
                if length is None or int(length) > limit:
                    raise http.client.HTTPException("no length or too long")
                if on_answer is not None:
                    on_answer(int(length))
                want, got = int(length), bytearray()
                while len(got) < want:
                    chunk = resp.read(min(1 << 20, want - len(got)))
                    if not chunk:
                        raise http.client.IncompleteRead(bytes(got), want - len(got))
                    got += chunk
                    if time.monotonic() - t0 > self.timeout_s + len(got) / float(min_rate_bps):
                        raise TimeoutError("mirror sends too slowly")
                resp.read()                        # an empty body too: only a response read to its end frees the connection
                out = int(resp.status), {k.lower(): v for k, v in resp.getheaders()}, bytes(got)
            except (OSError, http.client.HTTPException, ValueError):
                self._shut(conn)
                raise
            self._give(url, conn)
            return out
        raise OSError("unreachable")


# --------------------------------------------------------------------------
# following the mirror list (learners and homes)
# --------------------------------------------------------------------------

class MirrorListFollower:
    """Holds the newest verified mirror list. Reads it from the mirrors it knows and from the bootstrap
    addresses (``GET /list``), in a thread of its own so a dead mirror never delays a fetch or a push."""

    def __init__(self, cfg: DistConfig, run_id: str, bootstrap: Sequence[str], *, start: bool = True,
                 clock: Callable[[], float] = time.time) -> None:
        self.cfg, self.run_id, self._clock = cfg, str(run_id), clock
        self.bootstrap = tuple(_clean_url(u) for u in bootstrap)
        self._lock = threading.Lock()
        self._lists: "collections.OrderedDict[int, MirrorList]" = collections.OrderedDict()
        self._newest: MirrorList | None = None
        self._http = _Http(timeout_s=min(5.0, cfg.mirror_timeout_ms / 1000.0))
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.counters: dict[str, int] = collections.Counter()
        if start:
            self.start()

    def offer(self, signed: bytes) -> bool:
        """Adopt a signed list if it verifies and is newer than the one held."""
        try:
            lst = verify_list(signed, self.cfg.keys, run_id=self.run_id, now=self._clock())
        except DistError:
            self.counters["lists_refused"] += 1
            return False
        with self._lock:
            if self._newest is not None and lst.seq <= self._newest.seq:
                return False
            self._newest = lst
            self._lists[lst.seq] = lst
            while len(self._lists) > 8:
                self._lists.popitem(last=False)
            self.counters["lists_adopted"] += 1
        return True

    def current(self) -> MirrorList | None:
        with self._lock:
            lst = self._newest
        if lst is None or lst.expires <= self._clock():
            return None
        return lst

    def get(self, seq: int) -> MirrorList | None:
        with self._lock:
            return self._lists.get(int(seq))

    def refresh(self) -> bool:
        """One pass over every address known; True when a newer list was adopted."""
        with self._lock:
            known = list(self._newest.mirrors) if self._newest is not None else []
        adopted = False
        for url in list(dict.fromkeys(known + list(self.bootstrap))):
            if self._stop.is_set():
                break
            try:
                status, _h, body = self._http.request(url, "GET", "/list", limit=MAX_LIST_BYTES)
            except (OSError, http.client.HTTPException):
                self.counters["list_read_failed"] += 1
                continue
            if status == 200 and self.offer(body):
                adopted = True
        self.counters["refreshes"] += 1
        return adopted

    def poke(self) -> None:
        self._wake.set()

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, name="dist-list", daemon=True)
            self._thread.start()

    def _loop(self) -> None:
        every = max(1.0, self.cfg.list_ttl_s / 8.0)
        while not self._stop.is_set():
            try:
                self.refresh()
            except Exception:  # noqa: BLE001 - the follower must outlive any one bad answer
                self.counters["refresh_errors"] += 1
            if self._stop.wait(1.0):               # at most one pass a second, however often it is asked for
                break
            self._wake.wait(every if self.current() is not None else min(every, 2.0))
            self._wake.clear()
        self._http.close()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=10.0)
            self._thread = None


class _Avoid:
    """Which mirrors to pass over for now: a failure avoids a mirror for ``avoid_s``, doubling to 16 times."""

    def __init__(self, avoid_s: float) -> None:
        self.avoid_s = float(avoid_s)
        self._lock = threading.Lock()
        self._until: dict[str, float] = {}
        self._strikes: dict[str, int] = {}

    def avoided(self, url: str, now: float | None = None) -> bool:
        with self._lock:
            return self._until.get(url, 0.0) > (time.monotonic() if now is None else now)

    def failed(self, url: str, *, worst: bool = False) -> float:
        with self._lock:
            strikes = _AVOID_CAP.bit_length() if worst else min(self._strikes.get(url, 0) + 1, _AVOID_CAP.bit_length())
            self._strikes[url] = strikes
            period = self.avoid_s * min(_AVOID_CAP, 2 ** (strikes - 1))
            self._until[url] = time.monotonic() + period
            return period

    def worked(self, url: str) -> None:
        with self._lock:
            self._strikes.pop(url, None)
            self._until.pop(url, None)

    def busy(self, url: str, seconds: float = 2.0) -> None:
        """Passed over for a moment, without a strike: it said it is busy."""
        with self._lock:
            self._until[url] = max(self._until.get(url, 0.0), time.monotonic() + seconds)


# --------------------------------------------------------------------------
# the home's side: push before the record is built
# --------------------------------------------------------------------------

class MirrorPusher:
    """Pushes a published blob to the mirrors of the current list and reports which acknowledged it.

    ``push`` returns when every mirror has answered, or ``k`` have acknowledged and ``push_grace_ms``
    passed, or ``push_wait_ms`` passed: never later. Pushes still running go on in the background.
    The answer is the two record statistics, or nothing when no list is held."""

    def __init__(self, cfg: DistConfig, run_id: str, signing_key: Any, follower: MirrorListFollower, *, workers: int = 16) -> None:
        self.cfg, self.run_id, self.follower = cfg, str(run_id), follower
        self._key = _signing_key(signing_key)
        if bytes(self._key.verify_key) not in cfg.keys:
            raise DistError("this distribution key is not one the run sealed")
        self._http = _Http(timeout_s=max(5.0, cfg.push_wait_ms / 1000.0))
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=int(workers), thread_name_prefix="dist-push")
        self._avoid = _Avoid(cfg.avoid_s)
        self._lock = threading.Lock()
        self._slow: dict[str, int] = {}      # mirror -> pushes nobody waits for any more that it still owes an answer to
        self.counters: dict[str, Any] = collections.Counter()

    def _put(self, url: str, name: str, blob: bytes) -> bool:
        try:
            status, _h, _b = self._http.request(url, "PUT", f"/b/{name}", body=blob, headers={
                AUTH_HEADER: put_auth(self._key, run_id=self.run_id, name=name, length=len(blob)),
                "Content-Type": "application/octet-stream"}, limit=4096)
        except (OSError, http.client.HTTPException):
            status = 0
        ok = status in (200, 201)
        with self._lock:
            self.counters["acks" if ok else "push_failed"] += 1
            if ok:
                self.counters["bytes_pushed"] += len(blob)
        if ok:
            self._avoid.worked(url)
        else:
            self._avoid.failed(url)
        return ok

    def push(self, cid: str, blob: bytes) -> dict[str, float]:
        lst = self.follower.current()
        if lst is None:
            with self._lock:
                self.counters["push_no_list"] += 1
            return {}
        name = name_of_cid(cid)
        t0 = time.monotonic()
        cond = threading.Condition()
        state = {"mask": 0, "answered": 0, "t_k": None}
        finished: set[str] = set()           # under self._lock: the mirrors whose push of this blob has ended
        marked: set[str] = set()             # under self._lock: the mirrors this push marked as owing an answer
        with self._lock:
            # not a mirror that failed lately, and not one that still owes an answer to an earlier push: a mirror
            # that hangs holds ONE of the pusher's threads, not one per version
            targets = [(i, u) for i, u in enumerate(lst.mirrors) if not self._avoid.avoided(u) and u not in self._slow]

        def one(index: int, url: str) -> None:
            try:
                ok = self._put(url, name, blob)
            finally:
                with self._lock:
                    finished.add(url)
                    if url in marked:
                        if self._slow.get(url, 0) <= 1:
                            self._slow.pop(url, None)
                        else:
                            self._slow[url] -= 1
            with cond:
                state["answered"] += 1
                if ok:
                    state["mask"] |= 1 << index
                    if state["t_k"] is None and bin(state["mask"]).count("1") >= max(1, self.cfg.k):
                        state["t_k"] = time.monotonic()
                cond.notify_all()

        for index, url in targets:
            self._pool.submit(one, index, url)
        deadline = t0 + self.cfg.push_wait_ms / 1000.0
        with cond:
            while state["answered"] < len(targets):
                now = time.monotonic()
                until = deadline if state["t_k"] is None else min(deadline, state["t_k"] + self.cfg.push_grace_ms / 1000.0)
                if now >= until:
                    break
                cond.wait(until - now)
            mask = int(state["mask"])
        with self._lock:
            late = [u for _i, u in targets if u not in finished]
            for u in late:                   # marked and unmarked under one lock: a push that ends now is not left marked
                marked.add(u)
                self._slow[u] = self._slow.get(u, 0) + 1
            if late:
                self.counters["pushes_not_waited_for"] += 1
        waited = time.monotonic() - t0
        with self._lock:
            self.counters["pushes"] += 1
            self.counters["push_wait_s"] = float(self.counters.get("push_wait_s", 0.0)) + waited
            self.counters["push_wait_max_s"] = max(float(self.counters.get("push_wait_max_s", 0.0)), waited)
            if bin(mask).count("1") < self.cfg.k:
                self.counters["pushes_under_k"] += 1
        return {STAT_SEQ: float(lst.seq), STAT_MASK: float(mask)}

    def snapshot(self) -> dict:
        with self._lock:
            return {k: (round(v, 4) if isinstance(v, float) else int(v)) for k, v in self.counters.items()}

    def close(self) -> None:
        self._pool.shutdown(wait=False)
        self.follower.stop()


# --------------------------------------------------------------------------
# the learner's side
# --------------------------------------------------------------------------

@dataclass
class FetchResult:
    blob: bytes | None
    url: str = ""                 # the mirror the blob came from
    why: str = ""                 # when blob is None: no_list | not_held | all_avoided | failed
    bytes_wasted: int = 0         # bytes received and dropped (garbage, or a transfer that broke)
    tried: int = 0
    seconds: float = 0.0


class MirrorFetcher:
    """Fetch a blob by content id from the mirrors: those its record names first, in this node's own
    order, then the other mirrors of the list. Everything received is checked against the content id.
    Outbound HTTP on persistent connections only."""

    def __init__(self, cfg: DistConfig, run_id: str, node_id: int | str, follower: MirrorListFollower, *,
                 max_blob_bytes: int = 1 << 30, identity: Mapping[str, Any] | None = None, trusted_only: bool = False,
                 store_dir: str | os.PathLike | None = None, store_max_bytes: int = 2 << 30, own_url: str = "") -> None:
        self.cfg, self.run_id, self.node_id, self.follower = cfg, str(run_id), str(node_id), follower
        self.max_blob_bytes = int(max_blob_bytes)
        # volunteer mirrors (section 5a). identity: this learner's {"seed", "participant_id", "incarnation"}, to sign
        # complaints and byte counts; trusted_only: the learner's own choice never to dial a volunteer;
        # store_dir: where verified blobs are written for this learner's own serve process (if it runs one)
        self.identity = dict(identity) if identity else None
        self.trusted_only = bool(trusted_only)
        self.own_url = str(own_url).rstrip("/")
        self._store = _Store(Path(store_dir), int(store_max_bytes)) if store_dir else None
        self._volunteers: frozenset[str] = frozenset()
        self._complaints: list[tuple[str, str]] = []      # (volunteer, content id) to send to the registrar
        self._taken: dict[str, int] = {}                  # volunteer -> verified bytes taken from it, not yet reported
        self._t_report = time.monotonic()
        self._reporting = threading.Lock()
        self._http = _Http(timeout_s=cfg.mirror_timeout_ms / 1000.0)
        self._avoid = _Avoid(cfg.avoid_s)
        self._lock = threading.Lock()
        self.counters: dict[str, int] = collections.Counter()
        self.by_mirror: dict[str, dict[str, int]] = {}
        self.avoid_events: list[list] = []        # [mirror, why, seconds avoided]
        self._slow: dict[str, int] = {}           # mirror -> requests that were hedged over and that it still owes an answer to
        self._pool: concurrent.futures.ThreadPoolExecutor | None = None     # only with sealed hedge_ms

    def _order(self, urls: Sequence[str]) -> list[str]:
        """This node's own order of the mirrors: learners spread over them, each keeps its connections warm."""
        return sorted(urls, key=lambda u: hashlib.blake2b(f"{self.node_id}|{u}".encode(), digest_size=8).digest())

    def _note(self, url: str, what: str, n: int = 1) -> None:
        with self._lock:
            self.counters[what] += n
            row = self.by_mirror.setdefault(url, collections.Counter())
            row[what] += n

    def _set_aside(self, url: str, why: str, *, worst: bool = False) -> None:
        period = self._avoid.failed(url, worst=worst)
        with self._lock:
            self.counters["avoided"] += 1
            if len(self.avoid_events) < 256:
                self.avoid_events.append([url, why, round(period, 1)])

    def _volunteer_choice(self, lst: MirrorList, cid: str) -> list[str]:
        """The volunteers to ask for this blob before a trusted mirror: this node keeps to a few of the listed
        ones (its connections stay bounded) and asks ``volunteer_tries`` of those, in an order that depends on
        the blob so that its load spreads over them."""
        if not self.cfg.volunteers or self.trusted_only or self.cfg.volunteer_tries <= 0 or not lst.volunteers:
            self._volunteers = frozenset()
            return []
        urls = [u for u, _n, _k in lst.volunteers if u != self.own_url]
        self._volunteers = frozenset(urls)
        mine = self._order(urls)[: self.cfg.volunteer_neighbours]
        by_blob = sorted(mine, key=lambda u: hashlib.blake2b(f"{self.node_id}|{cid}|{u}".encode(), digest_size=8).digest())
        return [u for u in by_blob if not self._avoid.avoided(u)][: self.cfg.volunteer_tries]

    def candidates(self, stats: Mapping[str, Any] | None, cid: str = "") -> tuple[list[str], str]:
        lst = self.follower.current()
        if lst is None:
            self.follower.poke()
            return [], "no_list"
        first = self._volunteer_choice(lst, cid)
        named: list[str] = []
        if stats is not None and stats.get(STAT_SEQ) is not None and stats.get(STAT_MASK) is not None:
            seq, mask = int(stats[STAT_SEQ]), int(stats[STAT_MASK])
            at = lst if lst.seq == seq else self.follower.get(seq)
            if at is None:
                self.follower.poke()              # the home uses a list this node has not seen: read it soon
            else:
                named = [u for u in at.named(mask) if u in lst.mirrors]
        rest = [u for u in lst.mirrors if u not in named]
        order = self._order(named) + self._order(rest)
        live = first + [u for u in order if not self._avoid.avoided(u)]
        return live, ("" if live else "all_avoided")

    def _one(self, url: str, name: str, cid: str, have: bytes, job: dict) -> tuple[str, bytes, int]:
        """One request to one mirror, judged here so that a request nobody waits for any more is still
        counted and its mirror still set aside. Returns (what, bytes, bytes dropped): what is ``ok`` (the
        verified blob), ``miss``, ``partial`` (the head of a transfer that broke, worth resuming) or ``bad``."""
        headers = {"Range": f"bytes={len(have)}-"} if have else {}
        try:
            try:
                status, hdrs, body = self._http.request(url, "GET", f"/b/{name}", headers=headers, limit=self.max_blob_bytes,
                                                        on_answer=lambda n, u=url: self._answered(job, u, n))
            except http.client.IncompleteRead as exc:
                got = bytes(exc.partial or b"")
                self._note(url, "errors")
                self._set_aside(url, "broke")
                return ("partial", got, 0) if len(got) >= 1 << 20 and not have else ("bad", b"", len(got))
            except (OSError, http.client.HTTPException):
                self._note(url, "errors")
                self._set_aside(url, "unreachable")
                return "bad", b"", 0
            if status == 404:
                self._note(url, "misses")           # it lags: no blame, next source
                return "miss", b"", 0
            if status == 503 and url in self._volunteers:
                self._note(url, "busy")             # a volunteer at its participant's cap: no blame, passed over for a moment
                self._avoid.busy(url)
                return "miss", b"", 0
            if status == 206 and have and hdrs.get("content-range", "").startswith(f"bytes {len(have)}-"):
                body = have + body
            elif status != 200:
                self._note(url, "errors")
                self._set_aside(url, f"status_{status}")
                return "bad", b"", len(body)
            if cid_of_bytes(body) != str(cid):
                self._note(url, "garbage")
                self._note(url, "bytes_wasted", len(body))
                self._set_aside(url, "garbage", worst=True)
                if url in self._volunteers:
                    with self._lock:                # told to the registrar, which checks it itself
                        if len(self._complaints) < 64:
                            self._complaints.append((url, str(cid)))
                return "bad", b"", len(body)
            self._avoid.worked(url)
            with self._lock:
                first, job["done"] = not job["done"], True
            if not first:
                self._note(url, "bytes_duplicate", len(body))     # another mirror delivered the same blob first
                return "bad", b"", 0
            self._note(url, "blobs")
            self._note(url, "bytes", len(body))
            if url in self._volunteers:
                with self._lock:
                    self.counters["blobs_volunteer"] += 1
                    self.counters["bytes_volunteer"] += len(body)
                    self._taken[url] = self._taken.get(url, 0) + len(body)
            else:
                with self._lock:
                    self.counters["bytes_trusted"] += len(body)
            if self._store is not None:
                try:
                    self._store.put(name, body)     # verified: this learner's serve process may hand it on
                except OSError:
                    pass
            return "ok", body, 0
        finally:
            with self._lock:
                job["finished"].add(url)
                if url in job["marked"]:
                    self._avoid.busy(url, float(self.cfg.avoid_s))   # it was hedged over: passed over for a while, without a strike
                    if self._slow.get(url, 0) <= 1:
                        self._slow.pop(url, None)
                    else:
                        self._slow[url] -= 1

    def _answered(self, job: dict, url: str, length: int) -> None:
        """A mirror has begun its answer: it is waited for, for as long as a transfer of that length takes at a
        floor rate (1 Mbit/s) and the hedge time; past that it counts as silent again."""
        job.setdefault("until", {})[url] = time.monotonic() + self.cfg.hedge_ms / 1000.0 + int(length) / _HEDGE_FLOOR_BPS
        job["answered"][url].set()

    @staticmethod
    def _answering(job: dict, url: str, now: float) -> bool:
        return job["answered"][url].is_set() and now < job.get("until", {}).get(url, float("inf"))

    def fetch(self, cid: str, stats: Mapping[str, Any] | None = None) -> FetchResult:
        t0 = time.monotonic()
        name = name_of_cid(cid)
        urls, why = self.candidates(stats, str(cid))
        res = FetchResult(blob=None, why=why or "not_held")
        self._report_soon()
        with self._lock:
            self.counters["fetches"] += 1
            # a mirror that still owes an answer to an earlier request (it was hedged over) is asked last
            urls = [u for u in urls if u not in self._slow] + [u for u in urls if u in self._slow]
        hedge_s = self.cfg.hedge_ms / 1000.0
        if hedge_s <= 0 or len(urls) < 2:
            have = b""                              # the head of the blob from a transfer that broke
            for url in urls:
                res.tried += 1
                job = {"done": False, "answered": {url: threading.Event()}, "finished": set(), "marked": set()}
                what, body, dropped = self._one(url, name, cid, have, job)
                res.bytes_wasted += dropped
                if what == "partial":
                    have = body
                elif what == "ok":
                    res.blob, res.url, res.why = body, url, ""
                    break
                elif what == "bad" and dropped:
                    have = b""
            res.bytes_wasted += len(have) if res.blob is None else 0
        else:
            self._fetch_hedged(urls, name, cid, hedge_s, res)
        if res.blob is None:
            with self._lock:
                self.counters["fetch_failed"] += 1
                self.counters[f"failed_{res.why}"] += 1
        res.seconds = time.monotonic() - t0
        return res

    def _fetch_hedged(self, urls: list[str], name: str, cid: str, hedge_s: float, res: FetchResult) -> None:
        """Ask the first mirror; when a mirror has not begun to answer after ``hedge_s``, ask the next one as
        well. The first blob that verifies is taken; a request still out is left to end by itself (it is
        counted, and its mirror set aside if it fails). A mirror that has begun to answer is never hedged
        over: a large blob is not fetched twice because it is large."""
        if self._pool is None:
            self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=8, thread_name_prefix="dist-fetch")
        job: dict[str, Any] = {"done": False, "answered": {u: threading.Event() for u in urls}, "finished": set(), "marked": set()}
        queue = list(urls)
        pending: dict[Any, str] = {}
        have = b""

        def start_next() -> bool:
            if not queue:
                return False
            url = queue.pop(0)
            pending[self._pool.submit(self._one, url, name, cid, have, job)] = url
            res.tried += 1
            return True

        start_next()
        while pending:
            # while some mirror asked is sending its answer at a fair pace nobody else is asked; otherwise the next
            # one is asked after hedge_s
            now = time.monotonic()
            answering = [u for u in pending.values() if self._answering(job, u, now)]
            if not queue:
                timeout = None
            elif answering:
                timeout = max(0.01, min(job["until"][u] for u in answering) - now)
            else:
                timeout = hedge_s
            done, _ = concurrent.futures.wait(list(pending), timeout=timeout, return_when=concurrent.futures.FIRST_COMPLETED)
            if not done:
                now = time.monotonic()
                with self._lock:                    # marked and unmarked under one lock: a request that ends now is not left marked
                    late = [u for u in pending.values()
                            if not self._answering(job, u, now) and u not in job["finished"] and u not in job["marked"]]
                    for u in late:
                        job["marked"].add(u)
                        self._slow[u] = self._slow.get(u, 0) + 1
                    if late:
                        self.counters["hedged"] += 1
                if not any(self._answering(job, u, now) for u in pending.values()):
                    start_next()                    # (a mirror that is sending its answer at a fair pace is waited for)
                continue
            for fut in done:
                url = pending.pop(fut)
                what, body, dropped = fut.result()
                res.bytes_wasted += dropped
                if what == "ok":
                    res.blob, res.url, res.why = body, url, ""
                elif what == "partial" and not have:
                    have = body
            if res.blob is not None:
                return
            if not pending:
                start_next()
        res.bytes_wasted += len(have)

    def _report_soon(self) -> None:
        """Complaints about volunteers and the bytes taken from each go to the registrar the list names, signed
        with this learner's key, in a thread of their own, at most every five seconds."""
        if self.identity is None or not self.cfg.volunteers:
            return
        with self._lock:
            due = (self._complaints or self._taken) and time.monotonic() - self._t_report >= 5.0
            if due:
                self._t_report = time.monotonic()
        if due and self._reporting.acquire(blocking=False):
            threading.Thread(target=self._report, name="dist-report", daemon=True).start()

    def _report(self) -> None:
        try:
            lst = self.follower.current()
            if lst is None or not lst.registrar:
                return
            with self._lock:
                complaints, self._complaints = self._complaints, []
                taken, self._taken = self._taken, {}
            http_ = _Http(timeout_s=5.0)
            try:
                for url, cid in complaints:
                    msg = sign_learner_message(self.identity, self.run_id, "complaint", {"volunteer": url, "cid": cid})
                    http_.request(lst.registrar, "POST", "/complaint", body=msg, limit=4096)
                    with self._lock:
                        self.counters["complaints_sent"] += 1
                if taken:
                    http_.request(lst.registrar, "POST", "/account", limit=4096,
                                  body=sign_learner_message(self.identity, self.run_id, "account", {"taken": taken}))
            except (OSError, http.client.HTTPException):
                with self._lock:
                    self.counters["reports_failed"] += 1
            finally:
                http_.close()
        finally:
            self._reporting.release()

    def snapshot(self) -> dict:
        with self._lock:
            return {"counters": {k: int(v) for k, v in self.counters.items()},
                    "by_mirror": {u: {k: int(v) for k, v in row.items()} for u, row in self.by_mirror.items()},
                    "avoid_events": [list(e) for e in self.avoid_events],
                    "connections_opened": int(self._http.connections_opened),
                    "list": dict(self.follower.counters)}

    def close(self) -> None:
        self.follower.stop()
        if self._pool is not None:
            self._pool.shutdown(wait=False)
        self._http.close()


def merge_snapshots(a: Mapping[str, Any] | None, b: Mapping[str, Any] | None) -> dict:
    """Two ``MirrorFetcher.snapshot`` values as one (a learner that makes a new fetcher when it joins again
    reports all of them together)."""
    a, b = dict(a or {}), dict(b or {})
    if not a or not b:
        return a or b
    out: dict[str, Any] = {"counters": dict(a.get("counters") or {}), "by_mirror": {u: dict(r) for u, r in (a.get("by_mirror") or {}).items()}}
    for k, v in (b.get("counters") or {}).items():
        out["counters"][k] = out["counters"].get(k, 0) + int(v)
    for u, row in (b.get("by_mirror") or {}).items():
        acc = out["by_mirror"].setdefault(u, {})
        for k, v in row.items():
            acc[k] = acc.get(k, 0) + int(v)
    out["avoid_events"] = (list(a.get("avoid_events") or []) + list(b.get("avoid_events") or []))[:256]
    out["connections_opened"] = int(a.get("connections_opened", 0)) + int(b.get("connections_opened", 0))
    out["list"] = {k: int((a.get("list") or {}).get(k, 0)) + int((b.get("list") or {}).get(k, 0))
                   for k in set(a.get("list") or {}) | set(b.get("list") or {})}
    out["fetchers"] = int(a.get("fetchers", 1)) + int(b.get("fetchers", 1))
    return out


class MirrorBlobTransport:
    """A learner transport whose published blobs come from the mirrors. Everything but the record reads
    goes to the wrapped relay transport unchanged (heads, offers, absolutes, proofs); a blob the mirrors
    do not deliver is read from the relay, whose egress budget applies as before."""

    def __init__(self, inner: Any, fetcher: MirrorFetcher) -> None:
        self._inner = inner
        self.dist_fetcher = fetcher
        self.dist_counters: dict[str, int] = {"blobs_from_mirrors": 0, "blobs_from_relay": 0, "bytes_from_mirrors": 0,
                                              "bytes_from_relay": 0, "bytes_wasted": 0, "mirrors_failed": 0}
        self._lock = threading.Lock()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in ("_inner", "dist_fetcher", "dist_counters", "_lock"):
            object.__setattr__(self, name, value)
        else:
            setattr(self._inner, name, value)       # settings (reader_id, offer_coding, ...) belong to the relay transport

    def _count(self, **inc: int) -> None:
        with self._lock:
            for key, value in inc.items():
                self.dist_counters[key] = self.dist_counters.get(key, 0) + int(value)

    def poll_records(self, fragment_id: int, since_version: int, *, max_records: int = 0, include_blobs: bool = True):
        if not include_blobs:
            return self._inner.poll_records(fragment_id, since_version, max_records=max_records, include_blobs=False)
        records = self._inner.poll_records(fragment_id, since_version, max_records=max_records, include_blobs=False)
        out = []
        for record, _none in records:
            if str(record.kind) != "UPDATE" or not record.blob_cid:
                out.append((record, None))
                continue
            res = self.dist_fetcher.fetch(str(record.blob_cid), record.stats)
            self._count(bytes_wasted=res.bytes_wasted)
            blob = res.blob
            if blob is None:
                self._count(mirrors_failed=1)
                page = self._inner.poll_records(fragment_id, int(record.version) - 1, max_records=1, include_blobs=True)
                blob = next((b for r, b in page if int(r.version) == int(record.version) and b), None)
                if blob is None:
                    break                             # the relay does not hold it either: stop the page here
                self._count(blobs_from_relay=1, bytes_from_relay=len(blob))
            else:
                self._count(blobs_from_mirrors=1, bytes_from_mirrors=len(blob))
            out.append((record, blob))
        return out

    def poll_next_record(self, fragment_id: int, since_version: int):
        return self.poll_records(fragment_id, since_version, max_records=1)

    def close(self) -> None:
        try:
            self.dist_fetcher.close()
        finally:
            self._inner.close()


_LEARNER_KIND = "mesh-dist-learner"


def sign_learner_message(identity: Mapping[str, Any], run_id: str, what: str, payload: Mapping[str, Any]) -> bytes:
    """A learner's complaint or byte count for the registrar, signed with its node key."""
    from nacl.signing import SigningKey

    key = SigningKey(bytes(identity["seed"]))
    body = json.dumps({"v": 1, "kind": _LEARNER_KIND, "what": str(what), "run_id": str(run_id), "ts": int(time.time()),
                       "participant_id": str(identity.get("participant_id", "")), "incarnation": int(identity.get("incarnation", 1) or 1),
                       "node_key": bytes(key.verify_key).hex(), "payload": dict(payload)}, sort_keys=True, separators=(",", ":"))
    return json.dumps({"body": body, "sig": key.sign(_LEARNER_KIND.encode() + b"\n" + body.encode()).signature.hex()}).encode()


def verify_learner_message(raw: bytes, *, run_id: str, what: str, now: float | None = None) -> dict:
    """The message's fields if its signature is the node key's it names, for this run, and it is fresh.
    Whether that key is an admitted learner's is the caller's check."""
    from nacl.exceptions import BadSignatureError
    from nacl.signing import VerifyKey

    try:
        outer = json.loads(bytes(raw).decode("utf-8"))
        body_s, sig = outer["body"], bytes.fromhex(outer["sig"])
        body = json.loads(body_s)
        key = bytes.fromhex(body["node_key"])
        VerifyKey(key).verify(_LEARNER_KIND.encode() + b"\n" + body_s.encode(), sig)
        ts = int(body["ts"])
    except (ValueError, KeyError, TypeError, BadSignatureError) as exc:
        raise DistError("learner message does not verify") from exc
    now = time.time() if now is None else now
    if body.get("kind") != _LEARNER_KIND or body.get("what") != what or str(body.get("run_id")) != str(run_id) or abs(now - ts) > 300:
        raise DistError("learner message is not for this")
    return {"node_key": key, "participant_id": str(body.get("participant_id", "")), "incarnation": int(body.get("incarnation", 1)),
            "payload": dict(body.get("payload") or {})}


def learner_fetcher(sealed: Any, *, run_id: str, node_id: int | str, bootstrap: Sequence[str],
                    identity: Mapping[str, Any] | None = None, trusted_only: bool = False,
                    store_dir: str | os.PathLike | None = None, own_url: str = "") -> MirrorFetcher | None:
    """The fetcher a learner uses under the sealed key; None without the key or without an address to
    start from (then every blob comes from the relay, as before)."""
    cfg = config_from_sealed(sealed)
    urls = [u for u in (bootstrap or ()) if str(u).strip()]
    if cfg is None or not urls:
        return None
    return MirrorFetcher(cfg, run_id, node_id, MirrorListFollower(cfg, run_id, urls), identity=identity, trusted_only=trusted_only,
                         store_dir=store_dir, own_url=own_url)


def home_pusher(sealed: Any, *, run_id: str, key_file: str | os.PathLike | None, bootstrap: Sequence[str]) -> MirrorPusher | None:
    """The pusher a trunk home uses under the sealed key; None without the key, a key file or an address."""
    cfg = config_from_sealed(sealed)
    urls = [u for u in (bootstrap or ()) if str(u).strip()]
    if cfg is None or not key_file or not urls:
        return None
    return MirrorPusher(cfg, run_id, load_key(key_file), MirrorListFollower(cfg, run_id, urls))


# --------------------------------------------------------------------------
# the mirror server
# --------------------------------------------------------------------------

class _Store:
    """A directory of blobs by name, oldest out first under a size bound."""

    def __init__(self, directory: Path, max_bytes: int) -> None:
        self.dir, self.max_bytes = Path(directory), int(max_bytes)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._sizes: "collections.OrderedDict[str, int]" = collections.OrderedDict()
        self.total = 0
        for p in sorted(self.dir.iterdir(), key=lambda q: q.stat().st_mtime):
            if _is_name(p.name):
                self._sizes[p.name] = p.stat().st_size
                self.total += self._sizes[p.name]

    def has(self, name: str) -> bool:
        with self._lock:
            return name in self._sizes

    def size(self, name: str) -> int | None:
        with self._lock:
            return self._sizes.get(name)

    def put(self, name: str, blob: bytes) -> bool:
        """Store VERIFIED bytes under their name; False when already held."""
        with self._lock:
            if name in self._sizes:
                return False
        tmp = self.dir / f".{name}.{os.getpid()}.{threading.get_ident()}.tmp"
        with open(tmp, "wb") as fh:
            fh.write(blob)
        os.replace(tmp, self.dir / name)
        drop: list[str] = []
        with self._lock:
            if name not in self._sizes:
                self._sizes[name] = len(blob)
                self.total += len(blob)
            while self.total > self.max_bytes and len(self._sizes) > 1:
                old, n = self._sizes.popitem(last=False)
                self.total -= n
                drop.append(old)
        for old in drop:
            try:
                (self.dir / old).unlink()
            except OSError:
                pass
        return True

    def count(self) -> int:
        with self._lock:
            return len(self._sizes)

    def recent(self, n: int) -> list[str]:
        with self._lock:
            return list(self._sizes)[-int(n):]


class MirrorState:
    """What one mirror process holds: the store, the sealed public keys, the newest list, its counters."""

    def __init__(self, directory: str | os.PathLike, *, run_id: str, cfg: DistConfig, public_url: str = "",
                 peers: Sequence[str] = (), max_bytes: int = 8 << 30, max_blob_bytes: int = 1 << 30,
                 export_directory: str | os.PathLike | None = None) -> None:
        self.store = _Store(Path(directory), max_bytes)
        # a directory of the run's export blobs (the cold join's bytes), each a file named by its 72 hex
        # character content id, as mesh/participant/blob_mirror.py serves them: read only, never evicted
        self.export_dir = Path(export_directory) if export_directory else None
        self.run_id, self.cfg = str(run_id), cfg
        self.public_url = _clean_url(public_url) if public_url else ""
        self.static_peers = tuple(_clean_url(p) for p in peers)
        self.max_blob_bytes = int(max_blob_bytes)
        self.lock = threading.Lock()
        self.list: MirrorList | None = None
        self.counters: dict[str, int] = collections.Counter()
        self.instance = os.urandom(8).hex()          # sent with every answer: how a mirror knows a peer address is its own
        self._own_urls: set[str] = set()
        self._pull_wanted: "collections.OrderedDict[str, None]" = collections.OrderedDict()
        self._pull_event = threading.Event()
        self._stop = threading.Event()
        self._http = _Http(timeout_s=5.0)
        self._puller = threading.Thread(target=self._pull_loop, name="dist-pull", daemon=True)
        self._puller.start()

    def count(self, what: str, n: int = 1) -> None:
        with self.lock:
            self.counters[what] += n

    def offer_list(self, signed: bytes) -> bool:
        lst = verify_list(signed, self.cfg.keys, run_id=self.run_id)
        with self.lock:
            if self.list is not None and lst.seq <= self.list.seq:
                return False
            self.list = lst
        return True

    def peers(self) -> list[str]:
        with self.lock:
            listed = list(self.list.mirrors) if self.list is not None else []
        return [u for u in dict.fromkeys(listed + list(self.static_peers)) if u != self.public_url and u not in self._own_urls]

    def want(self, name: str) -> None:
        """A blob somebody asked for and this mirror does not hold: pull it from a peer, in the background."""
        with self.lock:
            if name in self._pull_wanted or len(self._pull_wanted) >= 4096:
                return
            self._pull_wanted[name] = None
        self._pull_event.set()

    def _pull_loop(self) -> None:
        while not self._stop.is_set():
            self._pull_event.wait(1.0)
            self._pull_event.clear()
            while not self._stop.is_set():
                with self.lock:
                    if not self._pull_wanted:
                        break
                    name = next(iter(self._pull_wanted))
                try:
                    self._pull(name)
                finally:
                    with self.lock:
                        self._pull_wanted.pop(name, None)

    def _pull(self, name: str) -> None:
        if self.store.has(name):
            return
        for url in self.peers():
            try:
                # the header tells the peer not to pull in turn: a blob no mirror holds is not chased in circles
                status, hdrs, body = self._http.request(url, "GET", f"/b/{name}", headers={"X-Mesh-Dist-Peer": "1"},
                                                        limit=self.max_blob_bytes)
            except (OSError, http.client.HTTPException):
                continue
            if hdrs.get("x-mesh-dist-id") == self.instance:
                self._own_urls.add(url)             # this mirror's own address in the list: never asked again
                continue
            if status == 200 and cid_of_bytes(body) == _cid_of_name(name):
                self.store.put(name, body)
                self.count("pulled")
                self.count("bytes_pulled", len(body))
                return
        self.count("pull_failed")

    def snapshot(self) -> dict:
        with self.lock:
            out = {k: int(v) for k, v in self.counters.items()}
            out["list_seq"] = int(self.list.seq) if self.list is not None else 0
        out["blobs_held"] = self.store.count()
        out["bytes_held"] = int(self.store.total)
        return out

    def stop(self) -> None:
        self._stop.set()
        self._pull_event.set()


class MirrorHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    # an answer is written as headers, then body: without this the body waits for the reader's delayed
    # acknowledgement of the headers (about 40 ms a request on Linux)
    disable_nagle_algorithm = True
    state: MirrorState                      # set on the subclass by ``serve_mirror``

    def log_message(self, *_args: Any) -> None:
        return

    def _answer(self, code: int, body: bytes = b"", headers: Mapping[str, str] | None = None) -> None:
        self.send_response(code)
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.send_header("X-Mesh-Dist-Id", self.state.instance)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if body and self.command != "HEAD":
            self.wfile.write(body)

    def _blob_name(self) -> str | None:
        path = self.path.split("?", 1)[0]
        if not path.startswith("/b/"):
            return None
        name = path[3:]
        return name if _is_name(name) else None

    def do_GET(self) -> None:  # noqa: N802
        st = self.state
        path = self.path.split("?", 1)[0]
        if path == "/list":
            with st.lock:
                signed = st.list.signed if st.list is not None else b""
            return self._answer(200 if signed else 404, signed, {"Content-Type": "application/json"})
        if path == "/health":
            return self._answer(200, json.dumps(st.snapshot(), sort_keys=True).encode(), {"Content-Type": "application/json"})
        if path.startswith("/c/") and getattr(st, "compose", False):
            # a chain of held blobs composed into one delta (compact.py; sealed sync_compact on the learners).
            # Only a mirror started with --compose answers it; any other answers as it did before the route.
            from mesh.runtime.trunk_syncer import compact as _compact
            return _compact.serve_compose(self, path[3:])
        if path == "/recent":                   # the newest names held (public: what the trusted side tests volunteers with)
            return self._answer(200, json.dumps(st.store.recent(32)).encode(), {"Content-Type": "application/json"})
        name = self._blob_name()
        if name is None:
            return self.send_export_blob(path.rsplit("/", 1)[-1])
        self.send_blob(name)

    do_HEAD = do_GET  # noqa: N815

    def send_export_blob(self, name: str) -> None:
        """A blob of the run's export (the cold join), by the name the join's mirror client asks for."""
        st = self.state
        if st.export_dir is None or len(name) != 72 or not set(name) <= _HEX:
            return self._answer(404)
        try:
            fd = os.open(st.export_dir / name, os.O_RDONLY)
        except OSError:
            st.count("export_misses")
            return self._answer(404)
        self._send_file(fd, "export_gets", "export_bytes_served")

    def send_blob(self, name: str) -> None:
        st = self.state
        try:
            fd = os.open(st.store.dir / name, os.O_RDONLY) if st.store.has(name) else -1
        except OSError:
            fd = -1
        if fd < 0:
            if self.headers.get("X-Mesh-Dist-Peer"):
                st.count("peer_misses")
            else:
                st.count("misses")
                st.want(name)
            return self._answer(404)
        self._send_file(fd, "gets", "bytes_served")

    def _send_file(self, fd: int, count_name: str, bytes_name: str) -> None:
        """The whole file or the byte range asked for; closes ``fd``."""
        st = self.state
        try:
            size = os.fstat(fd).st_size
            start, end, code = 0, size - 1, 200
            rng = self.headers.get("Range", "")
            if rng.startswith("bytes=") and "," not in rng:
                a, _, b = rng[6:].partition("-")
                try:
                    start = int(a)
                    end = min(size - 1, int(b)) if b else size - 1
                    code = 206
                except ValueError:
                    start, end, code = 0, size - 1, 200
                if code == 206 and not 0 <= start <= end:
                    return self._answer(416, headers={"Content-Range": f"bytes */{size}"})
            self.send_response(code)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(end - start + 1))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Cache-Control", "public, max-age=31536000, immutable")
            if code == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            if self.command != "HEAD":
                pos = start
                out_fd = self.wfile.fileno()
                while pos <= end:
                    if hasattr(os, "sendfile"):
                        try:
                            n = os.sendfile(out_fd, fd, pos, min(1 << 22, end - pos + 1))    # no copy through this process
                        except (BlockingIOError, InterruptedError):
                            continue
                    else:
                        buf = os.pread(fd, min(1 << 20, end - pos + 1), pos)
                        self.wfile.write(buf)
                        n = len(buf)
                    if n <= 0:
                        self.close_connection = True      # the answer is short of what its header said
                        break
                    pos += n
                st.count(count_name)
                st.count(bytes_name, end - start + 1)
        except OSError:
            self.close_connection = True
        finally:
            os.close(fd)

    def do_PUT(self) -> None:  # noqa: N802
        st = self.state
        path = self.path.split("?", 1)[0]
        try:
            length = int(self.headers.get("Content-Length", "-1"))
        except ValueError:
            length = -1
        if path == "/list":
            if not 0 < length <= MAX_LIST_BYTES:
                self.close_connection = True
                return self._answer(413)
            signed = self.rfile.read(length)
            try:
                st.offer_list(signed)
            except DistError:
                st.count("lists_refused")
                return self._answer(403)
            return self._answer(200)
        name = self._blob_name()
        if name is None or not 0 < length <= st.max_blob_bytes:
            self.close_connection = True            # the body is not read
            return self._answer(404 if name is None else 413)
        try:
            check_put_auth(self.headers.get(AUTH_HEADER, ""), st.cfg.keys, run_id=st.run_id, name=name, length=length)
        except DistError:
            st.count("puts_refused")
            self.close_connection = True
            return self._answer(403)
        body = self.rfile.read(length)
        if len(body) != length or cid_of_bytes(body) != _cid_of_name(name):
            st.count("puts_wrong_bytes")
            self.close_connection = True
            return self._answer(422)
        self.store_pushed(name, body)

    def store_pushed(self, name: str, body: bytes) -> None:
        st = self.state
        created = st.store.put(name, body)
        st.count("puts")
        st.count("bytes_put", len(body))
        self._answer(201 if created else 200)


class _MirrorServer(ThreadingHTTPServer):
    request_queue_size = 1024
    daemon_threads = True
    allow_reuse_address = True


def serve_mirror(state: MirrorState, host: str, port: int, *, handler: type = MirrorHandler) -> ThreadingHTTPServer:
    """A mirror server over ``state`` (not yet serving: call ``serve_forever``)."""
    cls = type("BoundMirrorHandler", (handler,), {"state": state})
    return _MirrorServer((host, int(port)), cls)


# --------------------------------------------------------------------------
# volunteer mirrors: the registrar and the prober (trusted side; DIST_TIER.md section 5a)
# --------------------------------------------------------------------------

class Registrar:
    """Takes learners' announcements that they serve, TESTS each address before it is listed and again
    every ``volunteer_probe_s`` and on complaint, and keeps the set the director lists.

    The test: the address may be listed at all (public, or loopback in a proof run); a dial-back with a
    fresh nonce that only the serve process the learner set up can answer (so nobody volunteers another
    machine's address); the learner's key is an admitted learner's; blobs the PROBER chooses from the
    trusted mirrors come back byte for byte, whole and by a random range; throughput is measured (what the
    learner claims is not believed). A complaint is checked by fetching the blob complained about from
    the volunteer: wrong bytes delist it and bar its learner; right bytes change nothing."""

    def __init__(self, cfg: DistConfig, run_id: str, *, admitted: Callable[[str, int, bytes], bool] | None,
                 trusted_mirrors: Callable[[], Sequence[str]], on_change: Callable[[], None] | None = None) -> None:
        self.cfg, self.run_id = cfg, str(run_id)
        self._admitted = admitted
        self._trusted = trusted_mirrors
        self._on_change = on_change or (lambda: None)
        self.lock = threading.Lock()
        self.entries: dict[str, dict] = {}            # address -> what is known of the volunteer there
        self.barred: dict[bytes, float] = {}          # node key -> until when it may not volunteer
        self.taken: dict[str, int] = {}               # address -> verified bytes learners say they took from it
        self.events: list[dict] = []                  # listings, delistings, complaints: with times
        self.counters: dict[str, int] = collections.Counter()
        self._http = _Http(timeout_s=5.0)
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=8, thread_name_prefix="dist-probe")
        self._blobs: "collections.OrderedDict[str, bytes]" = collections.OrderedDict()   # name -> bytes, from trusted mirrors
        self._stop = threading.Event()
        threading.Thread(target=self._loop, name="dist-prober", daemon=True).start()

    # ---- what learners send (each over a connection the learner opened)

    def _is_admitted(self, participant_id: str, incarnation: int, node_key: bytes) -> bool:
        if self._admitted is None:
            return False
        try:
            return bool(self._admitted(str(participant_id), int(incarnation), bytes(node_key)))
        except Exception:  # noqa: BLE001 - a check that cannot answer admits nobody
            return False

    def announce(self, cert: bytes) -> tuple[int, str]:
        from mesh.runtime.trunk_syncer import dist_serve

        try:
            f = dist_serve.verify_cert(cert, run_id=self.run_id)
        except ValueError as exc:
            self.counters["announce_refused"] += 1
            return 403, str(exc)
        why = dist_serve.public_address_refusal(f["url"], allow_loopback=bool(self.cfg.volunteer_loopback))
        if why:
            self.counters["announce_refused_address"] += 1
            return 403, f"address refused: {why}"
        if not self._is_admitted(f["participant_id"], f["incarnation"], f["node_key"]):
            self.counters["announce_refused_not_admitted"] += 1
            return 403, "not an admitted learner"
        now = time.time()
        with self.lock:
            if self.barred.get(f["node_key"], 0.0) > now:
                self.counters["announce_refused_barred"] += 1
                return 403, "barred"
            e = self.entries.get(f["url"])
            if e is None:
                if len(self.entries) >= 4 * self.cfg.volunteer_max:
                    return 503, "full"
                e = self.entries[f["url"]] = {"state": "pending", "t_first": now, "t_probe": 0.0, "kbps": 0, "probes_ok": 0, "why": ""}
                self.counters["announced"] += 1
            elif e["cert_fields"]["node_key"] != f["node_key"]:
                return 403, "address is another learner's"
            e["cert_fields"], e["t_announce"] = f, now
        return 200, "ok"

    def complaint(self, raw: bytes) -> tuple[int, str]:
        try:
            m = verify_learner_message(raw, run_id=self.run_id, what="complaint")
            url, cid = _clean_url(str(m["payload"]["volunteer"])), str(m["payload"]["cid"])
            name = name_of_cid(cid)
        except (DistError, KeyError) as exc:
            return 403, str(exc)
        if not self._is_admitted(m["participant_id"], m["incarnation"], m["node_key"]):
            return 403, "not an admitted learner"
        with self.lock:
            self.counters["complaints"] += 1
            e = self.entries.get(url)
            if e is None or e["state"] != "listed" or e.get("checking"):
                return 200, "nothing to check"
            e["checking"] = True
            if len(self.events) < 4096:
                self.events.append({"what": "complaint", "url": url, "t": time.time()})
        self._pool.submit(self._check_complaint, url, name)
        return 200, "will be checked"

    def account(self, raw: bytes) -> tuple[int, str]:
        try:
            m = verify_learner_message(raw, run_id=self.run_id, what="account")
            taken = {str(u): int(n) for u, n in dict(m["payload"]["taken"]).items()}
        except (DistError, KeyError, TypeError, ValueError) as exc:
            return 403, str(exc)
        if not self._is_admitted(m["participant_id"], m["incarnation"], m["node_key"]):
            return 403, "not an admitted learner"
        with self.lock:
            for u, n in taken.items():
                if u in self.entries and 0 < n < 1 << 40:
                    self.taken[u] = self.taken.get(u, 0) + n
        return 200, "ok"

    # ---- the prober

    def _reference(self) -> list[tuple[str, bytes]]:
        """A few recent blobs with their bytes, from the trusted mirrors (checked against their names)."""
        for url in self._trusted():
            try:
                status, _h, body = self._http.request(url, "GET", "/recent", limit=1 << 16)
                names = [n for n in json.loads(body) if _is_name(n)] if status == 200 else []
            except (OSError, http.client.HTTPException, ValueError):
                continue
            # not the very newest: a volunteer holds a version once its own learner has fetched it, a few seconds
            # after the mirrors. Three names at random from those that are a little older (the newest eight left out
            # when there are enough).
            pool = names[:-8] if len(names) >= 16 else names
            picked = [pool[int.from_bytes(os.urandom(4), "big") % len(pool)] for _ in range(3)] if pool else []
            out = []
            for name in dict.fromkeys(picked):
                blob = self._blobs.get(name)
                if blob is None:
                    try:
                        status, _h, blob = self._http.request(url, "GET", f"/b/{name}", limit=1 << 30)
                    except (OSError, http.client.HTTPException):
                        continue
                    if status != 200 or cid_of_bytes(blob) != _cid_of_name(name):
                        continue
                    with self.lock:
                        self._blobs[name] = blob
                        while len(self._blobs) > 48:
                            self._blobs.popitem(last=False)
                out.append((name, blob))
            if out:
                return out
        return []

    def _probe(self, url: str) -> tuple[str, int]:
        """("ok" | "not_yet" | a reason it fails, measured kbit/s)."""
        from mesh.runtime.trunk_syncer import dist_serve

        with self.lock:
            e = self.entries.get(url)
            fields = dict(e["cert_fields"]) if e else None
        if fields is None:
            return "gone", 0
        nonce = os.urandom(16).hex()
        http_ = _Http(timeout_s=5.0)
        try:
            try:
                status, _h, answer = http_.request(url, "GET", f"/probe/{nonce}", limit=2 * dist_serve.MAX_CERT_BYTES)
            except (OSError, http.client.HTTPException):
                return "unreachable", 0
            try:
                got = dist_serve.verify_probe_answer(answer, nonce, run_id=self.run_id) if status == 200 else None
            except ValueError:
                got = None
            if got is None or got["url"] != url or got["node_key"] != fields["node_key"]:
                return "dial_back_failed", 0             # whoever answers there is not the process that learner set up
            refs = self._reference()
            if not refs:
                return "not_yet", 0                      # nothing to test with yet
            held = 0
            kbps: list[float] = []
            for name, blob in refs:
                t0 = time.monotonic()
                try:
                    status, _h, body = http_.request(url, "GET", f"/b/{name}", limit=len(blob) + 1)
                except (OSError, http.client.HTTPException):
                    return "stalled_or_broke", 0
                took = max(1e-4, time.monotonic() - t0)
                if status in (404, 503):                 # not held yet, or at its cap this moment
                    continue
                if status != 200 or body != blob:
                    return "wrong_bytes", 0
                held += 1
                kbps.append(len(blob) * 8 / 1000.0 / took)
                if len(blob) > 1:
                    a = int.from_bytes(os.urandom(4), "big") % (len(blob) - 1)
                    b = min(len(blob) - 1, a + 1 + int.from_bytes(os.urandom(4), "big") % 65536)
                    try:
                        status, _h, part = http_.request(url, "GET", f"/b/{name}", headers={"Range": f"bytes={a}-{b}"}, limit=b - a + 2)
                    except (OSError, http.client.HTTPException):
                        return "stalled_or_broke", 0
                    if status != 206 or part != blob[a:b + 1]:
                        return "wrong_range", 0
            if not held:
                return "not_yet", 0                      # it has fetched none of the newest versions yet
            measured = int(max(kbps))
            if measured < self.cfg.volunteer_min_kbps:
                return "too_slow", measured
            return "ok", measured
        finally:
            http_.close()

    def _apply(self, url: str, verdict: str, kbps: int) -> None:
        now = time.time()
        changed = False
        with self.lock:
            e = self.entries.get(url)
            if e is None:
                return
            e["t_probe"], e["why"], e["probing"] = now, verdict, False
            self.counters[f"probe_{verdict}"] += 1
            if verdict == "ok":
                e["kbps"], e["probes_ok"] = kbps, e["probes_ok"] + 1
                if e["state"] != "listed":
                    e["state"], e["t_listed"], changed = "listed", now, True
                    self.events.append({"what": "listed", "url": url, "t": now, "kbps": kbps,
                                        "claimed_kbps": int(e["cert_fields"].get("claimed_kbps", 0))})
            elif verdict == "not_yet":
                e["not_yet"] = e.get("not_yet", 0) + 1
                if e["state"] == "listed" and e["not_yet"] >= 3:
                    e["state"], changed = "pending", True
                    self.events.append({"what": "delisted", "url": url, "t": now, "why": "holds none of the newest blobs"})
            else:
                if e["state"] == "listed":
                    changed = True
                    self.events.append({"what": "delisted", "url": url, "t": now, "why": verdict, "t_first": e["t_first"],
                                        "t_listed": e.get("t_listed")})
                e["state"] = "failed"
                if verdict in ("wrong_bytes", "wrong_range"):
                    self.barred[e["cert_fields"]["node_key"]] = now + self.cfg.volunteer_bar_s
                    self.counters["barred"] += 1
            if verdict != "not_yet":
                e["not_yet"] = 0
        if changed:
            self._on_change()

    def _check_complaint(self, url: str, name: str) -> None:
        """Fetch the blob complained about from the volunteer and look at it ourselves."""
        verdict = "complaint_not_confirmed"
        http_ = _Http(timeout_s=5.0)
        try:
            status, _h, body = http_.request(url, "GET", f"/b/{name}", limit=1 << 30)
            if status == 200 and cid_of_bytes(body) != _cid_of_name(name):
                verdict = "wrong_bytes"
        except (OSError, http.client.HTTPException):
            verdict = "stalled_or_broke"
        finally:
            http_.close()
        with self.lock:
            e = self.entries.get(url)
            if e is not None:
                e["checking"] = False
            self.counters[f"complaint_{verdict}"] += 1
        if verdict != "complaint_not_confirmed":
            self._apply(url, verdict, 0)

    def _loop(self) -> None:
        while not self._stop.wait(1.0):
            now = time.time()
            due = []
            changed = False
            with self.lock:
                for url, e in list(self.entries.items()):
                    gone = now - e.get("t_announce", 0.0) > 90.0 or e["cert_fields"]["expires"] <= now
                    if gone:                              # the learner left, or its certificate ran out
                        if e["state"] == "listed":
                            changed = True
                            self.events.append({"what": "delisted", "url": url, "t": now, "why": "no announcement"})
                        del self.entries[url]
                        continue
                    if e.get("probing") or e["state"] == "failed" and now - e["t_probe"] < self.cfg.volunteer_probe_s:
                        continue
                    every = self.cfg.volunteer_probe_s if e["state"] == "listed" else min(5.0, self.cfg.volunteer_probe_s)
                    if now - e["t_probe"] >= every:
                        e["probing"] = True
                        due.append(url)
            for url in due:
                self._pool.submit(lambda u=url: self._apply(u, *self._probe(u)))
            if changed:
                self._on_change()

    def listed(self) -> list[tuple[str, str, int]]:
        with self.lock:
            rows = [(u, str(e["cert_fields"]["participant_id"])[:16], int(e["kbps"])) for u, e in self.entries.items() if e["state"] == "listed"]
        return sorted(rows)[: self.cfg.volunteer_max]

    def snapshot(self) -> dict:
        with self.lock:
            states = collections.Counter(e["state"] for e in self.entries.values())
            return {"counters": {k: int(v) for k, v in self.counters.items()}, "states": dict(states),
                    "events": [dict(ev) for ev in self.events[-2048:]], "taken_by_volunteer": dict(self.taken),
                    "volunteers": {u: {"state": e["state"], "kbps": e["kbps"], "why": e["why"], "probes_ok": e["probes_ok"],
                                       "claimed_kbps": int(e["cert_fields"].get("claimed_kbps", 0))} for u, e in self.entries.items()}}

    def stop(self) -> None:
        self._stop.set()
        self._pool.shutdown(wait=False)


def serve_registrar(registrar: Registrar, host: str, port: int) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True
        timeout = 30

        def log_message(self, *_a: Any) -> None:
            return

        def do_POST(self) -> None:  # noqa: N802
            try:
                length = int(self.headers.get("Content-Length", "-1"))
            except ValueError:
                length = -1
            if not 0 < length <= 16384:
                self.close_connection = True
                code, text = 413, "too long"
            else:
                raw = self.rfile.read(length)
                fn = {"/volunteer": registrar.announce, "/complaint": registrar.complaint, "/account": registrar.account}.get(
                    self.path.split("?", 1)[0])
                code, text = fn(raw) if fn else (404, "unknown")
            body = text.encode()
            self.send_response(code)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return _MirrorServer((host, int(port)), Handler)


# --------------------------------------------------------------------------
# processes
# --------------------------------------------------------------------------

def _write_json(path: str | os.PathLike, doc: Mapping[str, Any]) -> None:
    p = Path(path)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, sort_keys=True), encoding="utf-8")
    os.replace(tmp, p)


def _stop_event(also: threading.Event | None = None) -> threading.Event:
    stop = threading.Event()

    def _on(*_a: Any) -> None:
        stop.set()
        if also is not None:
            also.set()

    signal.signal(signal.SIGTERM, _on)
    signal.signal(signal.SIGINT, _on)
    return stop


def raise_open_file_limit(want: int = 65536) -> int:
    """A server holds one socket per reader: lift this process's limit on open files to what the host allows
    (a mirror started under the usual 1,024 died at about a thousand learners). Returns the limit in force."""
    try:
        import resource

        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        target = want if hard == resource.RLIM_INFINITY else min(want, hard)
        if soft < target:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
        return int(resource.getrlimit(resource.RLIMIT_NOFILE)[0])
    except (ImportError, ValueError, OSError):
        return -1


def run_mirror(args: argparse.Namespace, *, handler: type = MirrorHandler) -> int:
    open_files = raise_open_file_limit()
    cfg = config_from_sealed(json.loads(Path(args.sealed_json).read_text(encoding="utf-8")))
    if cfg is None:
        print(f"{SEALED_KEY} is not sealed: no mirror is started", file=sys.stderr)
        return 2
    state = MirrorState(args.directory, run_id=args.run_id, cfg=cfg, public_url=args.public_url, peers=args.peer or (),
                        max_bytes=int(args.max_bytes), export_directory=(args.export_directory or None))
    state.compose = bool(getattr(args, "compose", False))
    server = serve_mirror(state, args.host, args.port, handler=handler)
    port = int(server.server_address[1])
    if args.port_file:
        _write_json(args.port_file, {"port": port, "pid": os.getpid()})
    print(f"DIST_MIRROR_READY host={args.host} port={port} directory={args.directory} open_files_limit={open_files}", flush=True)
    stop = _stop_event()
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.2}, name="dist-mirror", daemon=True).start()

    def write_status() -> None:
        if args.status_out:
            try:
                _write_json(args.status_out, dict(state.snapshot(), now_unix=time.time(), port=port, open_files_limit=open_files))
            except OSError:
                state.count("status_write_failed")       # (out of files or disk: the mirror goes on serving)

    while not stop.is_set():
        write_status()
        stop.wait(1.0)
    write_status()
    server.shutdown()
    server.server_close()
    state.stop()
    return 0


def director_pass(key: Any, cfg: DistConfig, run_id: str, mirrors: Sequence[str], *, last_seq: int, http_: _Http,
                  previous: Sequence[str] = (), volunteers: Sequence[Sequence[Any]] = (), registrar: str = "") -> tuple[int, list[str], dict]:
    """One pass of the director: probe every mirror of the operator's file, sign a list of those that
    answer, hand it to every one of them and to the mirrors of the list before (``previous``: a reader
    that knows only those learns of the new list there). Returns (the sequence number used, the listed
    mirrors, a report)."""
    alive: list[str] = []
    report: dict[str, Any] = {"probed": len(mirrors), "dead": []}
    for url in mirrors:
        try:
            status, _h, _b = http_.request(url, "GET", "/health", limit=1 << 20)
        except (OSError, http.client.HTTPException):
            status = 0
        if status == 200:
            alive.append(url)
        else:
            report["dead"].append(url)
    seq = max(int(last_seq) + 1, int(time.time()) & 0xFFFFFFFF)
    signed = sign_list(key, run_id=run_id, seq=seq, mirrors=alive[:MAX_MIRRORS], ttl_s=cfg.list_ttl_s,
                       volunteers=volunteers, registrar=registrar)
    report["volunteers_listed"] = len(volunteers)
    handed = 0
    for url in dict.fromkeys(list(alive) + [u for u in previous if u not in alive]):
        try:
            status, _h, _b = http_.request(url, "PUT", "/list", body=signed, limit=4096)
            handed += 1 if status == 200 else 0
        except (OSError, http.client.HTTPException):
            pass
    report.update(seq=seq, listed=list(alive[:MAX_MIRRORS]), handed=handed)
    return seq, alive[:MAX_MIRRORS], report


def _read_mirrors_file(path: str | os.PathLike) -> list[str]:
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            out.append(_clean_url(line))
    return list(dict.fromkeys(out))


def run_director(args: argparse.Namespace) -> int:
    cfg = config_from_sealed(json.loads(Path(args.sealed_json).read_text(encoding="utf-8")))
    if cfg is None:
        print(f"{SEALED_KEY} is not sealed: no director is started", file=sys.stderr)
        return 2
    key = load_key(args.key_file)
    if bytes(key.verify_key) not in cfg.keys:
        print("this distribution key is not one the run sealed", file=sys.stderr)
        return 2
    raise_open_file_limit()
    every = float(args.every) if float(args.every) > 0 else max(1.0, cfg.list_ttl_s / 4.0)
    http_ = _Http(timeout_s=2.0)
    stop = _stop_event(wake := threading.Event())
    seq = 0
    listed: list[str] = []
    registrar: Registrar | None = None
    registrar_url = ""
    if cfg.volunteers and int(args.registrar_port) >= 0 and args.registrar_host:
        # sealed volunteers: this process is also the registrar and the prober of learners that serve
        admitted = None
        if args.admitted_nodes_file:
            from mesh.runtime.trunk_syncer.swarm_seed import admission_check_of_file
            admitted = admission_check_of_file(args.admitted_nodes_file)
        elif args.run_object and args.etcd_endpoints:
            from mesh.runtime.trunk_syncer.swarm_seed import _admission_check
            admitted = _admission_check(args.run_object, args.etcd_endpoints, args.hwm_path)
        registrar = Registrar(cfg, args.run_id, admitted=admitted, trusted_mirrors=lambda: list(listed), on_change=wake.set)
        server = serve_registrar(registrar, args.registrar_host, int(args.registrar_port))
        registrar_url = args.registrar_public_url or f"http://{args.registrar_host}:{server.server_address[1]}"
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.2}, name="dist-registrar", daemon=True).start()
        print(f"DIST_REGISTRAR_READY url={registrar_url} admission={'yes' if admitted is not None else 'NONE: nobody can volunteer'}", flush=True)
    print(f"DIST_DIRECTOR_READY every_s={every}", flush=True)
    while not stop.is_set():
        try:
            mirrors = _read_mirrors_file(args.mirrors_file)
            seq, listed, report = director_pass(key, cfg, args.run_id, mirrors, last_seq=seq, http_=http_, previous=listed,
                                                volunteers=(registrar.listed() if registrar is not None else ()), registrar=registrar_url)
            print("DIST_LIST " + json.dumps(report, sort_keys=True), flush=True)
            if args.status_out:
                _write_json(args.status_out, dict(report, now_unix=time.time(), registrar_url=registrar_url,
                                                  **({"registrar": registrar.snapshot()} if registrar is not None else {})))
        except (OSError, DistError) as exc:
            print(f"DIST_DIRECTOR_ERROR {type(exc).__name__}: {exc}", flush=True)
        wake.wait(every)                              # a volunteer listed or delisted: a new list at once
        wake.clear()
        if stop.is_set():
            break
    return 0


def _init_key(path: Path) -> int:
    from nacl.signing import SigningKey

    if path.exists():
        print(f"refusing to overwrite {path}", file=sys.stderr)
        return 2
    key = SigningKey.generate()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as fh:
        fh.write(bytes(key))
    print(bytes(key.verify_key).hex())
    return 0


def mirror_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--directory", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--sealed-json", required=True, help=f"the {SEALED_KEY} value of the run object")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--port-file", default="")
    parser.add_argument("--public-url", default="", help="this mirror's own address in the list (so it does not pull from itself)")
    parser.add_argument("--peer", action="append", default=[], help="another mirror to pull missing blobs from (besides the list's)")
    parser.add_argument("--max-bytes", type=int, default=8 << 30)
    parser.add_argument("--export-directory", default="",
                        help="also serve the run's export blobs (the cold join) from this directory, read only")
    parser.add_argument("--status-out", default="")
    parser.add_argument("--compose", action="store_true",
                        help="also answer GET /c/<names> with the named chain of exact deltas composed into one "
                             "(compact.py); for runs that seal sync_compact")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("init-key")
    k.add_argument("--key-file", required=True)
    mirror_arguments(sub.add_parser("mirror"))
    d = sub.add_parser("director")
    d.add_argument("--key-file", required=True)
    d.add_argument("--run-id", required=True)
    d.add_argument("--sealed-json", required=True)
    d.add_argument("--mirrors-file", required=True, help="the operator's mirrors, one address per line; read again on every pass")
    d.add_argument("--every", type=float, default=0.0, help="seconds between lists (default: a quarter of list_ttl_s)")
    d.add_argument("--status-out", default="")
    d.add_argument("--registrar-host", default="", help="sealed volunteers: listen here for learners' announcements, complaints and counts")
    d.add_argument("--registrar-port", type=int, default=0)
    d.add_argument("--registrar-public-url", default="", help="the registrar's address as learners reach it (default: host and port)")
    d.add_argument("--run-object", default="", help="with --etcd-endpoints: who is an admitted learner (the run's admission records)")
    d.add_argument("--etcd-endpoints", default="")
    d.add_argument("--hwm-path", default="")
    d.add_argument("--admitted-nodes-file", default="", help="or the relays' own file of admitted node keys")
    args = ap.parse_args(argv)
    if args.cmd == "init-key":
        return _init_key(Path(args.key_file))
    if args.cmd == "mirror":
        return run_mirror(args)
    return run_director(args)


if __name__ == "__main__":
    raise SystemExit(main())
