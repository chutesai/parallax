"""Trainer-view and RelayHealth checks for the Stage 1 simulator.

RelayHealth is signed here because the R0 runtime does not publish it.
Trainers accept the bytes only through package Y's ``verify_relay_health``.

PullView bodies are verified by package L1's ``verify_with_keeper``. The head
and its closure are read from the relays' published CID directory (the same
bytes L1's end-to-end test reads through its sidecar). This module does not
reimplement B3.3.2.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path

from mesh.discovery.selection import (
    HEALTH_ENVELOPE_MAX,
    RELAY_HEALTH_LIFETIME_MS,
    verify_relay_health,
)
from mesh.wire import envelope, ids
from mesh.wire.status import DynError
from mesh.wire.status import DynStatus as D

_VIEW_CIDS = ("head_cid", "relay_set_cid", "run_object_cid", "crl_cid")


def load_ppm(attached: int, capacity_slots: int) -> int:
    slots = int(capacity_slots)
    if slots < 1:
        raise ValueError("capacity_slots")
    return min(1_000_000, int(attached) * 1_000_000 // slots)


def sign_relay_health(
    *,
    seed: bytes,
    peer_id: bytes,
    run_genesis_id: str,
    run_id: str,
    lineage_id: str,
    seq: int,
    time_unix_ms: int,
    attached: int,
    capacity_slots: int,
    capacity_bps: int,
    mesh_rtt_us: int = 0,
    autonat: str = "public",
) -> bytes:
    """Sign one RelayHealth advert with that relay's node seed."""
    when = int(time_unix_ms)
    body = {
        "v": 1,
        "run_genesis_id": run_genesis_id,
        "run_id": run_id,
        "lineage_id": lineage_id,
        "peer_id": bytes(peer_id),
        "seq": int(seq),
        "time_unix_ms": when,
        "expiry_unix_ms": when + RELAY_HEALTH_LIFETIME_MS,
        "load_ppm": load_ppm(attached, capacity_slots),
        "attached": int(attached),
        "capacity_slots": int(capacity_slots),
        "capacity_bps": int(capacity_bps),
        "mesh_rtt_us": int(mesh_rtt_us),
        "autonat": autonat,
    }
    return envelope.sign("relay-health", body, seed, max_size=HEALTH_ENVELOPE_MAX)


def _peer_ids(body: dict) -> set[bytes]:
    entries = body.get("entries") if isinstance(body, dict) else None
    if not isinstance(entries, list):
        return set()
    found = set()
    for entry in entries:
        peer = entry.get("peer_id") if isinstance(entry, dict) else None
        if isinstance(peer, bytes):
            found.add(peer)
    return found


def matching_relay_set(
    initial_env: bytes,
    cited_cid: bytes,
    *,
    blob_dir=None,
    control_pub: bytes | None = None,
) -> bytes:
    """Bytes whose CID is the view's ``relay_set_cid``.

    The genesis file matches directly. A later head signs a new RelaySet over
    the same peers; that blob is accepted when the control service signed it
    and the peer set is unchanged. Any other CID is rejected.
    """
    initial = bytes(initial_env)
    cited = bytes(cited_cid)
    if not ids.is_cid(cited):
        raise DynError(D.RECORD_REJECTED, "trainer-view relay_set_cid")
    if ids.cid(initial) == cited:
        return initial
    if blob_dir is None or control_pub is None:
        raise DynError(D.RECORD_REJECTED, "trainer-view relay_set_cid")
    path = Path(blob_dir) / cited.hex()
    try:
        blob = path.read_bytes()
    except OSError as exc:
        raise DynError(D.RECORD_REJECTED, "trainer-view relay_set_cid") from exc
    if ids.cid(blob) != cited:
        raise DynError(D.RECORD_REJECTED, "trainer-view relay_set_cid")
    published = envelope.verify("relay-set", blob, control_pub).body
    initial_body = envelope.open_envelope(initial)["_body"]
    left = _peer_ids(published)
    right = _peer_ids(initial_body)
    if not left or left != right:
        raise DynError(D.RECORD_REJECTED, "trainer-view relay_set peers")
    return blob


def check_view_cids(view: dict, relay_set_env: bytes, *, run_object_env: bytes | None = None) -> None:
    """Reject a trainer view whose CIDs are not the genesis artifacts.

    ``relay_set_cid`` must be the CID of the signed initial RelaySet.
    ``run_object_cid`` must match when the caller has the run object.
    The other head CIDs must be well-formed CIDs.
    """
    if not isinstance(view, dict):
        raise DynError(D.RECORD_REJECTED, "trainer-view")
    for name in _VIEW_CIDS:
        if not ids.is_cid(view.get(name, b"")):
            raise DynError(D.RECORD_REJECTED, f"trainer-view {name}")
    expected = ids.cid(bytes(relay_set_env))
    if view["relay_set_cid"] != expected:
        raise DynError(D.RECORD_REJECTED, "trainer-view relay_set_cid")
    if run_object_env is not None and view["run_object_cid"] != ids.cid(bytes(run_object_env)):
        raise DynError(D.RECORD_REJECTED, "trainer-view run_object_cid")


@dataclass(frozen=True)
class _HeadView:
    """The fields L1's HeadKeeper reads off a discovery fetch."""

    head: bytes
    pointer: bytes
    served_by: frozenset


class PublishedClosure:
    """CID directory the relays publish into (``latest.cbor`` plus ``<cid hex>``).

    This is the fetch source, not a verifier. L1's HeadKeeper decides whether
    the bytes are an acceptable head.
    """

    def __init__(self, blob_dir, served_by: bytes | None = None):
        self.blob_dir = Path(blob_dir)
        self.served_by = frozenset() if served_by is None else frozenset({bytes(served_by)})

    def fetch_control_head(self):
        try:
            pointer = (self.blob_dir / "latest.cbor").read_bytes()
        except OSError as exc:
            raise DynError(D.RETRY_UNAVAILABLE, "published head pointer missing") from exc
        try:
            body = envelope.open_envelope(pointer)["_body"]
            head_cid = body["head_cid"]
        except (DynError, KeyError, TypeError) as exc:
            raise DynError(D.RECORD_REJECTED, "published head pointer") from exc
        head = self._get(head_cid)
        if head is None:
            raise DynError(D.RETRY_UNAVAILABLE, "published head missing")
        return _HeadView(head, pointer, self.served_by)

    def head_fetcher(self):
        return self._get

    def relays(self):
        return []

    def _get(self, cid: bytes):
        if not isinstance(cid, (bytes, bytearray)) or not ids.is_cid(bytes(cid)):
            return None
        path = self.blob_dir / bytes(cid).hex()
        try:
            data = path.read_bytes()
        except OSError:
            return None
        if ids.cid(data) != bytes(cid):
            return None
        return data


class ViewVerifier:
    """One L1 HeadKeeper per worker, over the relays' published closure.

    ``verify`` adopts the cited head when the view names a newer one. The
    serving relay is the peer that returned the view. H's control checks run
    inside L1's ``check_view_shape``.
    """

    def __init__(self, run_dir, blob_dir):
        self.run_dir = Path(run_dir)
        self.blob_dir = Path(blob_dir)
        self._lock = threading.Lock()
        self._keeper = None
        self._discovery: PublishedClosure | None = None

    def _ensure(self) -> None:
        if self._keeper is not None:
            return
        with self._lock:
            if self._keeper is not None:
                return
            from ops.qual.dyn_sim.l1_bridge import install
            install()
            from mesh.node_supervisor.status_codes import ConfigError, FirstContactError
            from mesh.participant.session import ClosureStore, HeadKeeper, TrustAnchors, read_image_root
            # [DECISION] Anchors are the fleet bundle: root.pub, cluster genesis,
            # and the control-service cert. L1 exposes from_envelopes, not load.
            # A missing bundle is RETRY_UNAVAILABLE. A rejected bootstrap is
            # CERT_INVALID. Body checks stay in verify_trainer_view.
            try:
                root = read_image_root(self.run_dir)
                genesis = (self.run_dir / "cluster-genesis.cbor").read_bytes()
                cert = (self.run_dir / "control-service-cert.cbor").read_bytes()
                anchors = TrustAnchors.from_envelopes(
                    root, genesis, cert, now_ms=int(time.time_ns() // 1_000_000),
                )
            except FirstContactError as exc:
                raise DynError(D.CERT_INVALID, f"trust anchors: {exc}") from None
            except (OSError, ConfigError):
                raise DynError(D.RETRY_UNAVAILABLE, "trust anchors unavailable") from None
            discovery = PublishedClosure(self.blob_dir)
            # Private cache. L1's retain() must not delete the relays' blobs.
            store = ClosureStore(self.blob_dir.parent / "l1-closure", writable=True)
            self._discovery = discovery
            self._keeper = HeadKeeper(
                anchors, discovery, floor_path=None, store=store, remote=True,
            )

    def verify(self, view_env: bytes, relay_peer_id: bytes, participant_id: str, incarnation: int) -> dict:
        self._ensure()
        from mesh.participant.session import verify_with_keeper
        with self._lock:
            assert self._discovery is not None and self._keeper is not None
            self._discovery.served_by = frozenset({bytes(relay_peer_id)})
            return verify_with_keeper(
                self._keeper, bytes(view_env),
                participant_id=participant_id, incarnation=int(incarnation),
                relay_peer_id=bytes(relay_peer_id),
            )


def accept_view(
    raw: bytes,
    signer_pub: bytes,
    relay_set_env: bytes,
    *,
    incarnation: int | None = None,
    run_object_env: bytes | None = None,
    blob_dir=None,
    control_pub: bytes | None = None,
    verifier: ViewVerifier | None = None,
    participant_id: str | None = None,
    relay_peer_id: bytes | None = None,
) -> dict:
    """Verify the relay signature, then L1's trainer-view checks.

    A bad signature is rejected before any head is fetched. Without a
    HeadKeeper there is no closure to authenticate, so the view is rejected.
    ``relay_set_env`` is retained for callers that already hold the genesis
    artifact; membership of the cited RelaySet is L1's check against the head.
    """
    del run_object_env, blob_dir, control_pub, relay_set_env
    envelope.verify("trainer-view", bytes(raw), signer_pub)
    if verifier is None or relay_peer_id is None or participant_id is None or incarnation is None:
        raise DynError(D.RECORD_REJECTED, "trainer-view head not fetched")
    return verifier.verify(bytes(raw), bytes(relay_peer_id), participant_id, int(incarnation))


def verified_health(raw: bytes, relay_set, now_ms: int, last_seq: int | None = None) -> dict:
    """Package Y's RelayHealth validator. Re-exported so callers do not skip it."""
    return verify_relay_health(raw, relay_set, now_ms, last_seq)
