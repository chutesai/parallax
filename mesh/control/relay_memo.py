"""Sealed ``relay_tier_policy.pure_memo``: a relay does not recompute pure functions of bytes it has seen.

Measured (unpublished engineering notes section 2, an unpublished measurement): the role proof
that every elected service and projection of a relay repeats on every tick (``RelayRuntime._assert_relay``)
verifies 24 Ed25519 signatures and makes about 6,400 canonical encoding calls per call, all of them over
the documents of the SAME adopted head, and takes a third of the processor time a relay spends outside
request handling. Nothing in those inputs changes between two heads.

What is kept across calls with the key sealed, and only then (absent: every byte and every call is the
base's):

* ``signatures``: the fact that ``Ed25519.verify(public key, message, signature)`` accepted, by the
  SHA-256 of the exact triple, in a bounded least-recently-used set. Verification is a deterministic
  predicate of those three byte strings: a remembered acceptance is the answer the function would give
  again. A refusal is never remembered. WHICH key is asked about (the resolver, the certificate chain, the
  CRL, time, floors) is decided exactly as before on every call: only the curve arithmetic is skipped.
* the six documents of the relay's adopted head after ONE pass through the canonical encoder and the strict
  decoder (``CurrentHead.peek`` does that pass for all six on every call, three calls per role proof, and
  ``CurrentHead._closure_key`` encodes them again three times), kept for as long as the acceptor's adopted
  object is that same object. Each caller still gets its own copy with its own lists and maps.
* the decoded body of a trust document, by the exact bytes of the signed body and the schema, after its
  envelope has been verified on that call (a schema decode is a pure function of the bytes).
* the prepared closure of the adopted head (the bytes of every blob the head cites, each checked against
  its content id when read, and the snapshot cover computed from them): the head reader already keeps it
  for two seconds per closure; sealed, it is kept for as long as that closure is the live adoption.

* the public key of a node identity's seed (``NodeIdentity.node_pubkey`` derives it from the seed on every
  read: three derivations per role proof), kept with the seed it was derived from.

Nothing here remembers an authority result: no role, eligibility, lease, fence, floor, time or CRL decision.
"""
from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from collections.abc import Mapping

from mesh.wire.status import DynError, DynStatus as D

KEY = "pure_memo"
SIGNATURES_MIN, SIGNATURES_MAX = 256, 65536
DOCUMENTS = 64                  # decoded trust documents kept (five per head are read)


def validate(value) -> dict:
    """The sealed block: ``{"v": 1, "signatures": 256..65536}``, nothing else."""
    if (not isinstance(value, Mapping) or set(value) != {"v", "signatures"}
            or type(value["v"]) is not int or value["v"] != 1
            or type(value["signatures"]) is not int
            or not SIGNATURES_MIN <= value["signatures"] <= SIGNATURES_MAX):
        raise DynError(D.RECORD_REJECTED,
                       f"relay_tier_policy.pure_memo must be {{v: 1, signatures: {SIGNATURES_MIN}..{SIGNATURES_MAX}}}")
    return dict(value)


def settings(run_object) -> dict | None:
    """The validated sealed block of a run object (or policy copy), or None when it is not sealed."""
    pol = run_object.get("relay_tier_policy") if isinstance(run_object, Mapping) else None
    block = pol.get(KEY) if isinstance(pol, Mapping) else None
    return None if block is None else validate(block)


class SignatureMemo:
    """Bounded set of accepted (public key, message, signature) triples, by SHA-256 of the triple."""

    def __init__(self, entries: int):
        self.entries = int(entries)
        self._seen: OrderedDict[bytes, None] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def tag(public_key: bytes, message: bytes, signature: bytes) -> bytes:
        h = hashlib.sha256()
        # fixed-length fields first: no two different triples share an input to the hash
        h.update(len(public_key).to_bytes(8, "big"))
        h.update(public_key)
        h.update(len(signature).to_bytes(8, "big"))
        h.update(signature)
        h.update(message)
        return h.digest()

    def seen(self, tag: bytes) -> bool:
        with self._lock:
            if tag in self._seen:
                self._seen.move_to_end(tag)
                self.hits += 1
                return True
            self.misses += 1
            return False

    def add(self, tag: bytes) -> None:
        with self._lock:
            self._seen[tag] = None
            self._seen.move_to_end(tag)
            while len(self._seen) > self.entries:
                self._seen.popitem(last=False)


class DocumentMemo:
    """Bounded map (schema name, exact body bytes) -> decoded body. Values are shared: read only."""

    def __init__(self, entries: int = DOCUMENTS):
        self.entries = int(entries)
        self._docs: OrderedDict[tuple[str, bytes], object] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, name: str, body: bytes):
        with self._lock:
            hit = self._docs.get((name, body))
            if hit is not None:
                self._docs.move_to_end((name, body))
            return hit

    def put(self, name: str, body: bytes, value) -> None:
        with self._lock:
            self._docs[(name, body)] = value
            self._docs.move_to_end((name, body))
            while len(self._docs) > self.entries:
                self._docs.popitem(last=False)


def activate(run_object, current_sources=None) -> dict | None:
    """Called once by a relay runtime with its verified run object. Sealed: installs the signature memo
    in this process (``mesh.wire.ed25519``) and switches the head reader's document memos on. Not
    sealed: does nothing at all and returns None."""
    block = settings(run_object)
    if block is None:
        return None
    from mesh.wire import ed25519
    if ed25519._VERIFIED is None or ed25519._VERIFIED.entries != block["signatures"]:
        ed25519._VERIFIED = SignatureMemo(block["signatures"])
    from mesh.identity import keys
    keys._PUBKEY_MEMO = True
    if current_sources is not None:
        current_sources.pure_memo = DocumentMemo()
    return block
