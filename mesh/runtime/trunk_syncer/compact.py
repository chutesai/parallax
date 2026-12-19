"""Chain compaction: the published blobs of versions v+1 .. v+k of a fragment summed into ONE exact
delta from v to v+k (sealed ``legacy_trunk_home.sync_compact``; BANDWIDTH_LEVERS.md lever A).

A learner that installs a fragment every k versions needs ``bits(Pub[v+k]) - bits(Pub[v])``. Each
published exact delta carries ``bits(Pub[i+1]) - bits(Pub[i])`` for the positions where it is not
zero (``exact_delta.py``: wrapping 16-bit differences; the router's fp32 form, ``router_avg.py``:
wrapping 32-bit differences), so the sum of a chain per position IS the delta across it, and positions
that moved and came back drop out. The result is built in the canonical encoding: it is byte for byte
what ``exact_delta.encode(Pub[v], Pub[v+k])`` gives.

No trust is needed to do this. Any node that holds the k blobs (a mirror, a relay, the learner
itself) can compose them; the learner installs the result and compares the digest of the state it
gets with the digest in the home-signed record of version v+k, exactly as it does for a single
version. A wrong or malicious composition is refused there and costs one transfer.

A chain can be composed only if every blob in it is an exact delta of the same kind and size. A
version published as the standard 4-bit blob (the home keeps it when the delta would be larger) cannot
be: the caller then installs the chain as before.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from mesh.runtime.trunk_syncer import exact_delta, zblob

__all__ = ["MAX_CHAIN", "ComposeError", "compose", "compose_for_wire"]

MAX_CHAIN = 4096


class ComposeError(ValueError):
    """The chain cannot be composed (not exact deltas of one fragment, malformed, or too large)."""


def _inner(blob: bytes, max_numel: int) -> bytes:
    blob = bytes(blob)
    if zblob.is_zblob(blob):
        try:
            blob = zblob.unwrap(blob, numel=int(max_numel))
        except zblob.ZBlobError as exc:
            raise ComposeError(f"container: {exc}") from exc
    return blob


def _compose_exact(inners: Sequence[bytes], max_numel: int) -> bytes:
    acc = None
    for blob in inners:
        try:
            numel, idx, vals = exact_delta.parse(blob)
        except exact_delta.ExactDeltaError as exc:
            raise ComposeError(f"exact delta: {exc}") from exc
        if numel > int(max_numel):
            raise ComposeError(f"the chain addresses {numel} parameters, more than the {int(max_numel)} allowed")
        if acc is None:
            acc = np.zeros(numel, dtype=np.int16)
        elif int(acc.size) != numel:
            raise ComposeError("the blobs of the chain address fragments of different sizes")
        if idx.size:
            acc[idx] = acc[idx] + vals                      # positions are unique inside one blob; int16 wraps
    return exact_delta.encode_diff(acc)


def _compose_bits(inners: Sequence[bytes], max_numel: int) -> bytes:
    """Router bit deltas (fp32): each is applied to a running sum of differences, which is what
    ``bit_delta_apply`` does to a state whose bits are zero."""
    import torch

    from mesh.runtime.trunk_syncer import router_avg

    acc = None
    for blob in inners:
        if len(blob) < 16:
            raise ComposeError("truncated router delta")
        numel = int.from_bytes(blob[8:16], "little")
        if numel > int(max_numel):
            raise ComposeError(f"the chain addresses {numel} parameters, more than the {int(max_numel)} allowed")
        if acc is None:
            acc = torch.zeros(numel, dtype=torch.int32).view(torch.float32)
        elif int(acc.numel()) != numel:
            raise ComposeError("the blobs of the chain address fragments of different sizes")
        try:
            acc = router_avg.bit_delta_apply(acc, blob)
        except ValueError as exc:
            raise ComposeError(f"router delta: {exc}") from exc
    zero = torch.zeros(int(acc.numel()), dtype=torch.int32).view(torch.float32)
    return router_avg.bit_delta_encode(zero, acc)


def compose(blobs: Sequence[bytes], *, max_numel: int) -> bytes:
    """ONE delta equal to the chain ``blobs`` (published blobs of consecutive versions of one
    fragment, oldest first; each an exact delta or a router bit delta, plain or in the zstd
    container), in the canonical encoding, not compressed. ``max_numel`` bounds every allocation.
    ComposeError when the chain cannot be composed."""
    if not blobs:
        raise ComposeError("empty chain")
    if len(blobs) > MAX_CHAIN:
        raise ComposeError(f"a chain of {len(blobs)} blobs is longer than {MAX_CHAIN}")
    inners = [_inner(b, max_numel) for b in blobs]
    kinds = {bytes(b[:4]) for b in inners}
    if kinds == {exact_delta.MAGIC}:
        return _compose_exact(inners, max_numel)
    if kinds == {b"MTRD"}:
        return _compose_bits(inners, max_numel)
    raise ComposeError("the chain holds a blob that is not an exact delta, or deltas of two kinds")


def compose_for_wire(blobs: Sequence[bytes], *, max_numel: int, zstd_level: int = 3) -> bytes:
    """``compose`` and, when smaller, the zstd container around it: what a mirror sends. The bytes of
    the container are not canonical (zstd differs between libraries) and need not be: the receiver
    checks the state it installs, not these bytes."""
    inner = compose(blobs, max_numel=max_numel)
    if int(zstd_level) <= 0:
        return inner
    z = zblob.wrap(inner, int(zstd_level))
    return z if len(z) < len(inner) else inner


# --------------------------------------------------------------------------
# the sealed key
# --------------------------------------------------------------------------

SEALED_KEY = "sync_compact"
_INT_KEYS = {"v": (1, 1), "max_chain": (2, 128), "period_s": (0, 7200), "dyadic": (0, 1)}


def validate_sealed(value) -> None:
    """Refuse a malformed sealed ``sync_compact`` value (ValueError). ``max_chain``: the longest chain a
    learner asks a mirror to compose (it installs a longer backlog in several steps). ``period_s``: 0 =
    a learner installs as soon as it sees a version, as before (only a learner that is behind gets a
    composed delta); > 0 = a learner leaves a fragment where it is until its own turn on it comes, an
    offer of its own waits for its record, ``max_chain`` versions wait, or this many seconds passed.
    ``dyadic``: 1 = a learner asks for the chain in pieces cut at power-of-two aligned versions
    (``aligned_pieces``) and composes them itself: every learner asks for the same pieces whatever its
    base, so a mirror builds each once; the pieces together are larger than the one composed delta."""
    if not isinstance(value, dict):
        raise ValueError(f"{SEALED_KEY} must be a map")
    unknown = sorted(set(value) - set(_INT_KEYS))
    if unknown:
        raise ValueError(f"{SEALED_KEY} has unknown keys {unknown}")
    if value.get("v") != 1 or "max_chain" not in value:
        raise ValueError(f"{SEALED_KEY} needs v = 1 and max_chain")
    for key, raw in value.items():
        lo, hi = _INT_KEYS[key]
        if isinstance(raw, bool) or not isinstance(raw, int) or not lo <= raw <= hi:
            raise ValueError(f"{SEALED_KEY}.{key} must be an integer in {lo}..{hi}")


# --------------------------------------------------------------------------
# on a mirror: GET /c/<name>,<name>,...   (dist.py MirrorHandler.do_GET hands the path here)
# --------------------------------------------------------------------------

import collections
import hashlib
import threading

COMPOSE_MAX_NAMES = 128
COMPOSE_MAX_NUMEL = 1 << 26                 # the largest fragment install.blob_numel accepts by default
_CACHE_BYTES = 256 << 20
_WORKERS = 4


class _ComposeService:
    """What a mirror keeps for composing: a few results (the learners of one class ask for the same
    chain within seconds of each other), one computation per chain at a time, a bound on how many run."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.cache: "collections.OrderedDict[str, bytes]" = collections.OrderedDict()
        self.cache_bytes = 0
        self.inflight: dict[str, threading.Event] = {}
        self.slots = threading.BoundedSemaphore(_WORKERS)

    def get(self, key: str):
        with self.lock:
            blob = self.cache.get(key)
            if blob is not None:
                self.cache.move_to_end(key)
            return blob

    def put(self, key: str, blob: bytes) -> None:
        with self.lock:
            if key in self.cache:
                return
            self.cache[key] = blob
            self.cache_bytes += len(blob)
            while self.cache_bytes > _CACHE_BYTES and len(self.cache) > 1:
                _old, dropped = self.cache.popitem(last=False)
                self.cache_bytes -= len(dropped)


def _service(state) -> _ComposeService:
    svc = getattr(state, "_compose_service", None)
    if svc is None:
        with state.lock:
            svc = getattr(state, "_compose_service", None)
            if svc is None:
                svc = state._compose_service = _ComposeService()
    return svc


def serve_compose(handler, names_part: str) -> None:
    """Answer ``GET /c/<name>,<name>,...`` on a mirror: the blobs it holds under those names (the
    published blobs of consecutive versions of one fragment, oldest first) composed into one delta.
    404 when a name is not held (the mirror then pulls it from its peers, as for a blob), 422 when the
    chain cannot be composed (the reader installs the chain blob by blob), 503 when too many
    compositions run. The mirror holds no key and judges nothing: the reader verifies what it installs."""
    from mesh.runtime.trunk_syncer import dist as _dist

    st = handler.state
    names = [n for n in names_part.split(",") if n]
    if not 2 <= len(names) <= COMPOSE_MAX_NAMES or not all(_dist._is_name(n) for n in names) or len(set(names)) != len(names):
        st.count("compose_bad_requests")
        return handler._answer(400)
    missing = [n for n in names if not st.store.has(n)]
    if missing:
        st.count("compose_misses")
        if not handler.headers.get("X-Mesh-Dist-Peer"):
            for n in missing[:8]:
                st.want(n)
        return handler._answer(404)
    key = hashlib.blake2b(",".join(names).encode(), digest_size=20).hexdigest()
    svc = _service(st)
    blob = svc.get(key)
    if blob is None:
        with svc.lock:
            waiter = svc.inflight.get(key)
            mine = waiter is None
            if mine:
                waiter = svc.inflight[key] = threading.Event()
        if not mine:
            waiter.wait(30.0)
            blob = svc.get(key)
            if blob is None:
                st.count("compose_busy")
                return handler._answer(503)
        else:
            try:
                if not svc.slots.acquire(timeout=5.0):
                    st.count("compose_busy")
                    return handler._answer(503)
                try:
                    blobs = []
                    for n in names:
                        with open(st.store.dir / n, "rb") as fh:
                            blobs.append(fh.read())
                    blob = compose_for_wire(blobs, max_numel=COMPOSE_MAX_NUMEL)
                    st.count("compose_built")
                    st.count("compose_bytes_in", sum(len(b) for b in blobs))
                    svc.put(key, blob)
                except (ComposeError, OSError) as exc:
                    st.count("compose_refused")
                    return handler._answer(422, str(exc)[:200].encode())
                finally:
                    svc.slots.release()
            finally:
                with svc.lock:
                    svc.inflight.pop(key, None)
                waiter.set()
    st.count("compose_gets")
    st.count("compose_bytes_served", len(blob))
    handler._answer(200, blob, {"Content-Type": "application/octet-stream"})


# --------------------------------------------------------------------------
# on a learner
# --------------------------------------------------------------------------

def fetch_composed(fetcher, cids: Sequence[str], stats=None) -> tuple[bytes | None, str]:
    """ONE delta for the chain of published blobs ``cids`` (oldest first) from the mirrors of
    ``fetcher`` (``dist.MirrorFetcher``): (blob, the mirror that sent it), or (None, "") when no mirror
    composes it. NOTHING here is verified: the caller installs the blob and compares the digest of the
    result with the signed record of the last version, and calls ``report_bad`` when it differs."""
    from mesh.runtime.trunk_syncer import dist as _dist

    if not 2 <= len(cids) <= COMPOSE_MAX_NAMES:
        return None, ""
    path = "/c/" + ",".join(_dist.name_of_cid(str(c)) for c in cids)
    urls, _why = fetcher.candidates(stats)
    with fetcher._lock:
        fetcher.counters["compose_asked"] += 1
    for url in urls[:3]:
        try:
            status, _hdrs, body = fetcher._http.request(url, "GET", path, limit=fetcher.max_blob_bytes)
        except Exception:  # noqa: BLE001 - a mirror that cannot be reached, as for a blob
            fetcher._note(url, "errors")
            fetcher._set_aside(url, "compose_unreachable")
            continue
        if status == 200 and body:
            fetcher._note(url, "composed")
            fetcher._note(url, "compose_bytes", len(body))
            return body, url
        fetcher._note(url, f"compose_status_{int(status)}")
    return None, ""


def report_bad(fetcher, url: str, nbytes: int = 0) -> None:
    """The delta ``url`` composed did not install to the signed digest: set that mirror aside for the
    longest time at once, as for garbage under a content id."""
    if not url:
        return
    fetcher._note(url, "compose_garbage")
    fetcher._note(url, "bytes_wasted", int(nbytes))
    fetcher._set_aside(url, "compose_garbage", worst=True)


def aligned_pieces(lo: int, hi: int) -> list[tuple[int, int]]:
    """Versions ``lo+1 .. hi`` as consecutive pieces ``(a, b]`` whose length is a power of two and whose
    start ``a`` is a multiple of that length: the largest such piece that fits, again and again. A piece
    does not depend on where a reader's chain starts, so readers with different bases share them."""
    lo, hi = int(lo), int(hi)
    out, v = [], lo
    while v < hi:
        size = 1
        while v % (size * 2) == 0 and v + size * 2 <= hi:
            size *= 2
        out.append((v, v + size))
        v += size
    return out


def fetch_aligned(transport, chain, base_version: int, *, max_numel: int) -> tuple[bytes | None, list[str], int]:
    """Sealed ``sync_compact.dyadic``: the chain of records ``chain`` (versions base_version+1 ..) as
    aligned pieces. A piece with one published blob is that blob, read by its content id; a piece with
    more is asked of a mirror as a composition; the pieces are composed here. Returns (one delta or None,
    the mirrors that composed a piece, bytes received). Verified by the caller, as ``fetch_composed``."""
    fetcher = getattr(transport, "dist_fetcher", None)
    if fetcher is None:
        return None, [], 0
    by_version = {int(r.version): r for r in chain}
    parts, sources, received = [], [], 0
    for a, b in aligned_pieces(int(base_version), int(chain[-1].version)):
        ups = [by_version[v] for v in range(a + 1, b + 1) if str(by_version[v].kind) == "UPDATE" and by_version[v].blob_cid]
        if not ups:
            continue
        if len(ups) == 1:
            res = fetcher.fetch(str(ups[0].blob_cid), getattr(ups[0], "stats", None))
            blob, url = res.blob, ""
            received += int(res.bytes_wasted)
        else:
            blob, url = fetch_composed(fetcher, [str(r.blob_cid) for r in ups], getattr(ups[-1], "stats", None))
        if blob is None:
            return None, sources, received
        received += len(blob)
        parts.append(blob)
        if url:
            sources.append(url)
    if not parts:
        return None, sources, received
    try:
        return compose(parts, max_numel=int(max_numel)), sources, received
    except ComposeError:
        return None, sources, received


def fetch_for_records(transport, records) -> tuple[bytes | None, str]:
    """``fetch_composed`` for the UPDATE records of a chain through a learner's transport; (None, "")
    when the transport has no mirrors (then there is nobody to compose: the chain is read as before)."""
    fetcher = getattr(transport, "dist_fetcher", None)
    if fetcher is None:
        return None, ""
    cids = [str(r.blob_cid) for r in records]
    return fetch_composed(fetcher, cids, getattr(records[-1], "stats", None))
