"""The admitted set a relay pushes to its own sidecar (sealed admission gate).

A relay that seals ``relay_tier_policy.sidecar_admission_gate`` starts its
sidecar with ``--admission-gate on``. The sidecar then serves a peer outside
the relay set in full only while that peer is in the set pushed here; anyone
else gets the first-contact documents inside a small budget and a refusal
named ``REFUSED_NOT_ADMITTED`` otherwise.

The relay process is the authority: it pushes only node keys whose admission
it has verified (a live learner session carries a record checked against the
validator quorum) and that are not revoked. The sidecar checks shape, bound
and sequence, nothing else.

* Replace-all: each push is the whole set. A key left out is no longer admitted.
* Sequence: strictly increasing; the sidecar refuses a push at or below the one
  it holds, so a delayed push cannot restore a removed key.
* Expiry: every entry expires at the earlier of its own expiry and
  ``now + PUSH_TTL_MS``. A relay process that stops pushing therefore admits
  nobody ``PUSH_TTL_MS`` later (fail closed).
* Bound: at most ``ADMITTED_BOUND`` entries; a larger set is an error here and
  is refused whole by the sidecar.
"""

from __future__ import annotations

import threading
import time
from typing import Callable, Iterable

from mesh.wire import ids
from mesh.wire.status import DynError, DynStatus

ADMITTED_BOUND = 4096
PUSH_PERIOD_S = 5.0
PUSH_CHECK_S = 1.0
PUSH_TTL_MS = 30_000
REFUSED_NOT_ADMITTED = "REFUSED_NOT_ADMITTED"


def admitted_entries(rows: Iterable[tuple[bytes, int]], *, now_ms: int, ttl_ms: int = PUSH_TTL_MS) -> list[dict]:
    """``(node_pubkey, expires_unix_ms)`` rows -> the entries of one push.

    The peer id is the one the learner's sidecar has: it is derived from the
    same Ed25519 node key the admission record binds (``mesh.wire.ids.peer_id``).
    Rows already expired are left out; a key given twice keeps its later expiry.
    """
    if type(now_ms) is not int or type(ttl_ms) is not int or now_ms < 0 or ttl_ms <= 0:
        raise DynError(DynStatus.RECORD_REJECTED, "admitted set time")
    kept: dict[bytes, int] = {}
    for row in rows:
        try:
            pubkey, expires = row
        except (TypeError, ValueError):
            raise DynError(DynStatus.RECORD_REJECTED, "admitted row") from None
        if type(pubkey) is not bytes or len(pubkey) != 32 or type(expires) is not int:
            raise DynError(DynStatus.RECORD_REJECTED, "admitted row")
        if expires <= now_ms:
            continue
        peer = ids.peer_id(pubkey)
        kept[peer] = max(kept.get(peer, 0), min(expires, now_ms + ttl_ms))
    if len(kept) > ADMITTED_BOUND:
        raise DynError(DynStatus.SIZE_LIMIT, f"admitted set has {len(kept)} entries over {ADMITTED_BOUND}")
    return [{"peer_id_hex": peer.hex(), "expires_unix_ms": kept[peer]} for peer in sorted(kept)]


def rows_from_session_entries(entries: Iterable) -> list[tuple[bytes, int]]:
    """Rows from a relay's live learner sessions (``RelayLearnerSessionTable.snapshot_entries()``).

    A session is in that table only after the relay verified the learner's admission record, and it
    is removed when it expires, is revoked or is fenced, so the table is the verified admitted set.
    """
    return [(bytes(entry.leaf["node_pubkey"]), int(entry.leaf["session_expires_ms"])) for entry in entries]


def push_admitted(client, rows: Iterable[tuple[bytes, int]], *, sequence: int, now_ms: int,
                  ttl_ms: int = PUSH_TTL_MS) -> dict:
    """Push one whole admitted set to the sidecar behind ``client``. Returns the sidecar's reply."""
    if type(sequence) is not int or sequence < 1:
        raise DynError(DynStatus.RECORD_REJECTED, "admitted set sequence")
    entries = admitted_entries(rows, now_ms=now_ms, ttl_ms=ttl_ms)
    return client._call("POST", "/v1/admitted", {"sequence": sequence, "entries": entries})


class AdmittedPusher:
    """Keeps one sidecar's admitted set current: a push on change and every ``PUSH_PERIOD_S``.

    ``source`` returns the verified rows; it is called on this object's own thread. A source that
    raises, or a push the sidecar does not accept, pushes nothing: the entries already pushed then
    expire on their own.
    """

    def __init__(self, client, source: Callable[[], Iterable[tuple[bytes, int]]], *, stop: threading.Event,
                 period_s: float = PUSH_PERIOD_S, check_s: float = PUSH_CHECK_S, ttl_ms: int = PUSH_TTL_MS):
        self._client = client
        self._source = source
        self._stop = stop
        self._period_s = float(period_s)
        self._check_s = float(check_s)
        self._ttl_ms = int(ttl_ms)
        self._sequence = 0
        self._last_keys = None
        self._last_push_mono = None
        self.pushes = 0
        self.error = None
        self._thread = None

    def push_once(self, *, force: bool = False) -> bool:
        now_ms = int(time.time() * 1000)
        rows = list(self._source())
        keys = frozenset(pubkey for pubkey, expires in rows if expires > now_ms)
        due = (self._last_push_mono is None
               or time.monotonic() - self._last_push_mono >= self._period_s)
        if not (force or due or keys != self._last_keys):
            return False
        # Wall-clock sequence: still increasing after this process restarts beside a live sidecar.
        self._sequence = max(self._sequence + 1, now_ms)
        push_admitted(self._client, rows, sequence=self._sequence, now_ms=now_ms, ttl_ms=self._ttl_ms)
        self._last_keys = keys
        self._last_push_mono = time.monotonic()
        self.pushes += 1
        return True

    def _run(self):
        while not self._stop.is_set():
            try:
                self.push_once()
                self.error = None
            except Exception as exc:    # the next turn tries again; nothing is admitted meanwhile
                self.error = exc
            self._stop.wait(self._check_s)

    def start(self):
        self._thread = threading.Thread(target=self._run, name="relay-sidecar-admitted", daemon=True)
        self._thread.start()
        return self

    def join(self, timeout=None):
        if self._thread is not None:
            self._thread.join(timeout)
