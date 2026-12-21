"""Sealed envelopes at the relay's serving edge (sealed ``transport_security.content_keys``).

The signed record, the relay's store, the homes and the checker keep working on plaintext: a
version's content id stays the digest of its plaintext. What changes is what a relay SERVES on
the three blob-carrying trunk reads (``TrunkFetchVersion`` with blobs, ``TrunkFetchAbsolute``
with a payload, ``TrunkHomeFetchBlob``):

  caller announces ``x-mesh-trunk-accept-sealed``   the envelope (``content_keys.seal_blob`` under
                                                    the newest epoch key this relay holds), named
                                                    by the content id of the envelope bytes; sealed
                                                    once per blob and epoch, then served from memory
  caller proves it is a relay of the signed set     plaintext, as before (links between trusted
  or a registered home (its signed statement)       nodes)
  anyone else                                       refused by name; never plaintext

A relay that holds no epoch key refuses the first kind by name (``REFUSED_CONTENT_KEY_MISSING``)
and does not fall back. These reads carry no caller authentication for learners (they are public
reads today), so "learner" here means every caller that did not prove it is a trusted node: an
envelope is useless without an epoch key, and the validators decide who gets one.

The relay obtains epoch keys as a sealed publisher (its identity key is in
``content_key_publishers``) through the gateway, keeps them in memory only, and asks for the
newest epoch every 30 s and when a caller names an epoch newer than any it holds.

Nothing here runs without the sealed key: ``for_relay`` returns None and the handlers do not
look further.
"""
from __future__ import annotations

import collections
import threading
import time
from typing import Any, Mapping

from mesh.control import content_keys as CK

ACCEPT_HEADER = "x-mesh-trunk-accept-sealed"
KIND_VERSION = "trunk-version"
KIND_ABSOLUTE = "trunk-absolute"
KIND_BLOB = "trunk-blob"
NOT_ANNOUNCED = "REFUSED_CONTENT_KEY_SEALED_ONLY"
_CACHE_BYTES = 256 * 1024 * 1024


class SealedServe:
    def __init__(self, run_object: Mapping[str, Any], *, relay_id: str, relay_seed: bytes | None, cache_bytes: int = _CACHE_BYTES,
                 record: Any = None):
        # ``record(name, value)``: the relay's own metric table (served by Health), so a proof reads the
        # counters from the running relay: sealed_serve_<what>_<caller class>
        self._record = record if callable(record) else (lambda _name, _value=1.0: None)
        self._record("sealed_serve_plaintext_serves_learner", 0.0)
        self._ring = None
        self._ring_error = ""
        if relay_seed is None:
            self._ring_error = "REFUSED_CONTENT_KEY_MISSING: this relay has no identity key to ask for epoch keys with"
        else:
            from mesh.control.content_key_service import EpochKeyRing

            self._ring = EpochKeyRing(run_object, role="publisher", participant_id=str(relay_id), signer_seed=bytes(relay_seed))
        self._lock = threading.Lock()
        self._cache: "collections.OrderedDict[tuple[str, str, int], tuple[bytes, str]]" = collections.OrderedDict()
        self._cache_bytes = 0
        self._cache_cap = int(cache_bytes)
        self.counters: dict[str, float] = collections.defaultdict(float)

    # -- who is asking ----------------------------------------------------------
    def decide(self, servicer: Any, context: Any, *, rpc: str, run_id: str, request: Any, detail: Mapping[str, Any]) -> tuple[str, int]:
        """("envelope", epoch the caller named) | ("plaintext", 0) | ("refuse", 0)."""
        md = servicer._context_meta_map(context)
        announced = md.get(ACCEPT_HEADER, "").strip()
        if announced:
            return "envelope", (int(announced) if announced.isdigit() and len(announced) <= 9 else 0)
        if self._trusted(servicer, context, md, rpc=rpc, run_id=run_id, request=request, detail=detail):
            return "plaintext", 0
        return "refuse", 0

    @staticmethod
    def _trusted(servicer: Any, context: Any, md: Mapping[str, str], *, rpc: str, run_id: str, request: Any,
                 detail: Mapping[str, Any]) -> bool:
        """Proven, never assumed: a verified relay statement for this call, or a registered home's
        signature over this read. A run that checks neither has no trusted reader here."""
        from . import relay_caller_auth as _rca
        from .trunk_auth import HOME_AUTH_HEADER, TrunkAuthError, home_auth_claimed_holder

        if _rca.metadata_value(context, _rca.METADATA_KEY):
            _enforced, caller, _err = servicer._verify_relay_caller(context, rpc, request)
            if caller is not None:
                return True
        if md.get(HOME_AUTH_HEADER):
            try:
                servicer._trunk_auth().verify_home_rpc(
                    context, rpc=rpc, run_id=run_id, holder_id=home_auth_claimed_holder(context), detail=dict(detail))
                return True
            except TrunkAuthError:
                return False
        return False

    # -- sealing ----------------------------------------------------------------
    def seal(self, kind: str, cid: str, blob: bytes, *, caller_epoch: int = 0) -> tuple[bytes, str]:
        """(envelope, content id of the envelope) under the newest epoch this relay holds.
        Raises ``ContentKeyError`` (``REFUSED_CONTENT_KEY_MISSING``) when it holds none."""
        from .store import BlobStore

        if self._ring is None:
            raise CK.ContentKeyError(self._ring_error)
        try:
            held = self._ring.epochs()
            epoch, key = self._ring.newest(force=bool(caller_epoch and (not held or caller_epoch > held[-1])))
        except CK.ContentKeyError as exc:
            text = str(exc)
            raise CK.ContentKeyError(
                text if text.startswith("REFUSED_CONTENT_KEY_MISSING")
                else f"REFUSED_CONTENT_KEY_MISSING: this relay holds no epoch key ({text[:300]})") from None
        slot = (str(kind), str(cid), int(epoch))
        with self._lock:
            hit = self._cache.get(slot)
            if hit is not None:
                self._cache.move_to_end(slot)
                self.counters["envelope_cache_hits"] += 1
                self._record("sealed_serve_envelope_cache_hits")
                return hit
        t0 = time.process_time()
        envelope = CK.seal_blob(key, epoch, kind, blob)
        out = (envelope, BlobStore.cid_of(envelope))
        with self._lock:
            self.counters["envelopes_sealed"] += 1
            self.counters["seal_cpu_s"] += time.process_time() - t0
            self.counters["sealed_plain_bytes"] += len(blob)
            self._record("sealed_serve_envelopes_sealed")
            self._record("sealed_serve_seal_cpu_s", time.process_time() - t0)
            self._record("sealed_serve_sealed_plain_bytes", float(len(blob)))
            self._record("sealed_serve_epoch_newest", float(epoch) - float(self.counters.get("epoch_newest", 0.0)))
            self.counters["epoch_newest"] = float(epoch)
            if slot not in self._cache and len(envelope) <= self._cache_cap:
                self._cache[slot] = out
                self._cache_bytes += len(envelope)
                while self._cache_bytes > self._cache_cap and self._cache:
                    _old, (old_env, _cid) = self._cache.popitem(last=False)
                    self._cache_bytes -= len(old_env)
        return out

    def note(self, what: str, caller: str, n: int = 1) -> None:
        with self._lock:
            self.counters[f"{what}:{caller}"] += n
        self._record(f"sealed_serve_{what}_{caller}", float(n))

    def status(self) -> dict[str, Any]:
        with self._lock:
            out: dict[str, Any] = {k: (int(v) if float(v).is_integer() else round(v, 6)) for k, v in sorted(self.counters.items())}
            out["envelope_cache_entries"] = len(self._cache)
            out["envelope_cache_bytes"] = self._cache_bytes
        # the line a proof reads: plaintext blobs served to callers that did not prove they are trusted nodes
        out.setdefault("plaintext_serves:learner", 0)
        out["epochs_held"] = self._ring.epochs() if self._ring is not None else []
        out["key_ring"] = dict(self._ring.stats) if self._ring is not None else {"error": self._ring_error}
        return out


def for_relay(servicer: Any, run_object: Mapping[str, Any] | None) -> SealedServe | None:
    """The relay's sealed-serve state, or None when the run does not seal content keys."""
    try:
        if CK.policy_from_run_object(run_object)["mode"] != "required":
            return None
    except CK.ContentKeyError:
        raise
    disp = getattr(servicer, "dyn_dispatcher", None)
    rt = getattr(getattr(disp, "context", None), "relay_runtime", None)
    node = getattr(rt, "node", None)
    seed = getattr(node, "seed", None)
    peer = getattr(node, "peer_id", None)
    seed = bytes(seed) if isinstance(seed, (bytes, bytearray)) and len(seed) == 32 else None
    relay_id = bytes(peer).hex() if isinstance(peer, (bytes, bytearray)) else "relay"
    return SealedServe(run_object, relay_id=relay_id, relay_seed=seed, record=getattr(servicer, "_record", None))


def serve_mode(servicer: Any, context: Any, *, rpc: str, run_id: str, request: Any, detail: Mapping[str, Any]):
    """For a blob-carrying trunk read: ``None`` (the run seals no content keys, or the caller is a
    proven trusted node: serve as stored), or ``(state, caller_epoch)`` to serve envelopes. Aborts
    the call by name for a caller that neither announced sealed support nor proved itself."""
    import grpc

    state = servicer._trunk_sealed_serve()
    if state is None:
        return None
    mode, caller_epoch = state.decide(servicer, context, rpc=rpc, run_id=run_id, request=request, detail=detail)
    if mode == "plaintext":
        state.note("plaintext_serves", "trusted")
        return None
    if mode == "refuse":
        state.note("refused_not_announced", "learner")
        context.abort(
            grpc.StatusCode.PERMISSION_DENIED,
            f"{NOT_ANNOUNCED}: {rpc}: this run seals content keys: a reader announces sealed support "
            f"({ACCEPT_HEADER}) or proves it is a relay or a home; plaintext is not served to anyone else")
    return state, caller_epoch


def seal_or_abort(state: SealedServe, context: Any, kind: str, cid: str, blob: bytes, caller_epoch: int) -> tuple[bytes, str]:
    import grpc

    try:
        out = state.seal(kind, cid, blob, caller_epoch=caller_epoch)
    except CK.ContentKeyError as exc:
        state.note("refused_no_epoch_key", "learner")
        context.abort(grpc.StatusCode.FAILED_PRECONDITION, str(exc)[:600])
        raise
    state.note("envelope_serves", "learner")
    return out


def require_trusted(servicer: Any, context: Any, *, rpc: str, run_id: str, request: Any, detail: Mapping[str, Any]) -> None:
    """A read of model state that has no envelope form (a checkpoint's payloads): under the sealed
    key only a proven relay or home, whatever else the run seals. Nothing without the key."""
    import grpc

    state = servicer._trunk_sealed_serve()
    if state is None:
        return
    if state._trusted(servicer, context, servicer._context_meta_map(context), rpc=rpc, run_id=run_id, request=request, detail=detail):
        state.note("plaintext_serves", "trusted")
        return
    state.note("refused_not_trusted", "learner")
    context.abort(grpc.StatusCode.PERMISSION_DENIED,
                  f"{NOT_ANNOUNCED}: {rpc}: this run seals content keys: this read is for relays and homes only")
