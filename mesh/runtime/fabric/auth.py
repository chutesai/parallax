"""Node-principal auth: sidecar-owned nonce, restart-complete replay.

Transcript (LIBP2P_BACKBONE v8 §4.4b):

    DOMAIN || audience || auth_epoch || capability_ref || method ||
    run_id || node_id || claimed_composer_id || role || budget_ms ||
    traffic_class || nonce || request_digest

``auth_epoch`` lives INSIDE the signed transcript. A store restore
requires an operator epoch bump; any transcript with
``auth_epoch <= retired_epoch_floor`` is rejected regardless of nonce.

The allocator is a durable monotonic counter. Concurrent ranks serialize
through it. A restart resumes strictly above the persisted value.

The verifier keeps a contiguous high-water plus a bounded gap bitmap,
both persistable, plus a nonce->(digest, ack) cache so a legitimate
retry of the SAME request returns the cached ack and a different digest
under the same nonce is ``nonce_reuse_mismatch``.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from dataclasses import dataclass

DOMAIN = b"mesh/backbone-auth/v1"
WINDOW = 256


class AuthError(RuntimeError):
    """A transcript failed verification or a nonce was reused wrongly."""


@dataclass(frozen=True)
class Nonce:
    auth_epoch: int
    counter: int

    def encode(self) -> bytes:
        return self.auth_epoch.to_bytes(8, "little") + self.counter.to_bytes(8, "little")


@dataclass(frozen=True)
class SignedAuth:
    nonce: Nonce
    transcript: bytes
    signature: bytes


def build_transcript(
    *,
    audience: str,
    auth_epoch: int,
    capability_ref: str,
    method: str,
    run_id: str,
    node_id: int,
    claimed_composer_id: int,
    role: str,
    budget_ms: int,
    traffic_class: str,
    nonce: Nonce,
    request_digest: bytes,
) -> bytes:
    parts = [
        DOMAIN,
        audience.encode(),
        auth_epoch.to_bytes(8, "little", signed=False),
        capability_ref.encode(),
        method.encode(),
        run_id.encode(),
        int(node_id).to_bytes(8, "little", signed=False),
        int(claimed_composer_id).to_bytes(8, "little", signed=False),
        role.encode(),
        int(budget_ms).to_bytes(8, "little", signed=False),
        traffic_class.encode(),
        nonce.encode(),
        request_digest,
    ]
    return b"\x1f".join(parts)


def request_digest(payload: bytes) -> bytes:
    return hashlib.blake2b(payload, digest_size=32).digest()


class DurableNonce:
    """Sidecar-owned allocator. fsyncs BEFORE returning."""

    def __init__(self, path: str, *, auth_epoch: int = 1) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._epoch = int(auth_epoch)
        self._counter = 0
        directory = os.path.dirname(os.path.abspath(path))
        if directory:
            os.makedirs(directory, exist_ok=True)
        self._load()

    def _load(self) -> None:
        if not os.path.exists(self.path):
            self._persist()
            return
        with open(self.path, "r", encoding="utf-8") as handle:
            raw = handle.read().strip()
        if not raw:
            return
        epoch_s, counter_s = raw.split()
        stored_epoch = int(epoch_s)
        stored_counter = int(counter_s)
        if stored_epoch > self._epoch:
            self._epoch = stored_epoch
            self._counter = stored_counter
        elif stored_epoch == self._epoch:
            self._counter = stored_counter
        # stored_epoch < requested epoch: start this epoch at 0 (already).

    def _persist(self) -> None:
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as handle:
            handle.write(f"{self._epoch} {self._counter}\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, self.path)
        # Directory fsync is best-effort: some test tmps are on ramfs.
        directory = os.path.dirname(os.path.abspath(self.path))
        try:
            fd = os.open(directory, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        except OSError:
            pass

    def allocate(self, *, auth_epoch: int | None = None) -> Nonce:
        with self._lock:
            if auth_epoch is not None and int(auth_epoch) > self._epoch:
                self._epoch = int(auth_epoch)
                self._counter = 0
            if auth_epoch is not None and int(auth_epoch) < self._epoch:
                raise AuthError(
                    f"allocator epoch {self._epoch} refuses older {auth_epoch}"
                )
            self._counter += 1
            self._persist()
            return Nonce(auth_epoch=self._epoch, counter=self._counter)

    @property
    def epoch(self) -> int:
        return self._epoch

    @property
    def counter(self) -> int:
        return self._counter


class ReplayWindow:
    """Per (run, node, epoch): high-water + gap bitmap + retry cache."""

    def __init__(
        self,
        *,
        retired_epoch_floor: int = 0,
        window: int = WINDOW,
    ) -> None:
        self.retired_epoch_floor = int(retired_epoch_floor)
        self.window = int(window)
        self.high_water = 0
        self._accepted: set[int] = set()
        self._cache: dict[int, tuple[bytes, object]] = {}

    def retire_through(self, epoch: int) -> None:
        if epoch > self.retired_epoch_floor:
            self.retired_epoch_floor = int(epoch)

    def accept(
        self,
        nonce: Nonce,
        request_digest: bytes,
        *,
        ack: object | None = None,
    ) -> object | None:
        """Return cached ack on idempotent retry; None on first accept.

        Raises AuthError on replay-as-attack, retired epoch, or out of window.
        """
        if nonce.auth_epoch <= self.retired_epoch_floor:
            raise AuthError(
                f"auth_epoch {nonce.auth_epoch} <= retired floor "
                f"{self.retired_epoch_floor}"
            )
        n = int(nonce.counter)
        if n <= 0:
            raise AuthError("nonce counter must be > 0")
        cached = self._cache.get(n)
        if cached is not None:
            if cached[0] != request_digest:
                raise AuthError("nonce_reuse_mismatch")
            return cached[1]
        if n <= self.high_water and n not in self._accepted:
            # Below high-water and not in the open gap: already consumed.
            # A retry this old is only legal if the cache still holds it.
            raise AuthError("nonce already consumed")
        if n > self.high_water + self.window:
            raise AuthError(
                f"nonce {n} is outside accepted window "
                f"(high_water={self.high_water}, window={self.window})"
            )
        self._accepted.add(n)
        self._cache[n] = (request_digest, ack)
        self._advance()
        return None

    def store_ack(self, nonce: Nonce, request_digest: bytes, ack: object) -> None:
        self._cache[int(nonce.counter)] = (request_digest, ack)

    def snapshot(self) -> dict:
        return {
            "retired_epoch_floor": self.retired_epoch_floor,
            "high_water": self.high_water,
            "accepted": sorted(self._accepted),
            "cache": {
                str(k): (v[0].hex(), v[1])
                for k, v in self._cache.items()
            },
        }

    @classmethod
    def restore(cls, snap: dict, *, window: int = WINDOW) -> "ReplayWindow":
        inst = cls(
            retired_epoch_floor=int(snap.get("retired_epoch_floor") or 0),
            window=window,
        )
        inst.high_water = int(snap.get("high_water") or 0)
        inst._accepted = {int(x) for x in snap.get("accepted") or ()}
        cache = {}
        for key, (digest_hex, ack) in (snap.get("cache") or {}).items():
            cache[int(key)] = (bytes.fromhex(digest_hex), ack)
        inst._cache = cache
        return inst

    def persist_json(self, path: str) -> None:
        directory = os.path.dirname(os.path.abspath(path))
        if directory:
            os.makedirs(directory, exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(self.snapshot(), handle, separators=(",", ":"))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)

    @classmethod
    def load_json(cls, path: str, *, window: int = WINDOW) -> "ReplayWindow":
        with open(path, "r", encoding="utf-8") as handle:
            return cls.restore(json.load(handle), window=window)

    def _advance(self) -> None:
        nxt = self.high_water + 1
        while nxt in self._accepted:
            self._accepted.discard(nxt)
            self._cache.pop(nxt, None)
            self.high_water = nxt
            nxt += 1
        # Drop cache entries that fell below high-water - window.
        floor = self.high_water - self.window
        if floor > 0:
            stale = [k for k in self._cache if k < floor]
            for key in stale:
                self._cache.pop(key, None)
            self._accepted = {n for n in self._accepted if n >= floor}
