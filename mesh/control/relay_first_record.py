"""A relay's peer record issued on the relay's own host, by the relay's own key, while the relay is stopped.

The ceremony signs every relay's FIRST peer record (sequence 1 in ``relays.cbor``) and a peer record lives at
most ten minutes (``MAX_LIFETIME_MS``; a running relay renews its own every five). A relay that is first
started later than that was refused for good: the control runtime does not install the genesis while a first
record is expired (``mesh/control/relays.py``, "genesis peer record expired"), and the relay's sidecar does not
start with an expired record of its own (``dyn_relay/sidecar.py``, "peer record expired").

Nothing about the record needs the ceremony: it is a statement of the relay's node key ("these are my
addresses, now"), and the node key is on the relay's host. ``issue`` makes that statement there, with the next
sequence of the relay's volume, exactly as the running relay would at its next renewal. It can be used only
while the relay does not run on this volume (the sidecar's own lock is held for the whole step) and only when
the volume holds the relay's newest sequence (a control store that knows a newer record than the volume means
the volume is an old copy: refused; a lost volume is not brought back by this, the relay gets a new key).

``genesis_stand_ins_live`` is the other half, read by the control runtime before it installs the genesis:
an expired first record is acceptable there only when, for EVERY relay whose first record has expired, the
control store holds a newer record the same key signed that says the same thing and is alive now. What the
check asked for (each genesis relay vouches for its addresses at the time of the install) still holds.

No key but the relay's own is used. Nothing here is reachable unless ``issue`` was run on a relay host.
"""
from __future__ import annotations

import fcntl
import os
import time
from pathlib import Path

from mesh.control import schema as S
from mesh.control.client import Put
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D

LIFETIME_MS = 595_000          # what the ceremony gives a first record
MAX_LIFETIME_MS = 600_000      # the bound every verifier of a genesis record applies
RENEW_BELOW_MS = 300_000       # a record with less life left than this is replaced (a running relay renews at 299 s)
SKEW_MS = 5_000
_TIME_FIELDS = ("seq", "time_unix_ms", "expiry_unix_ms")
_MAX_RECORD = 16 * 1024


def mirror_key(run_id: str, peer: bytes) -> str:
    """Where a relay's newest self-signed record is kept in the control store (dyn_relay/runtime.py)."""
    return f"/peer-records/{run_id}/{peer.hex()}"


def _statement(body: dict) -> dict:
    return {k: v for k, v in body.items() if k not in _TIME_FIELDS}


def _verify(raw: bytes, node_pubkey: bytes) -> dict:
    from mesh.discovery.records import PARALLAX_PEER_RECORD

    doc = envelope.verify("peer-record", raw, node_pubkey, max_size=_MAX_RECORD)
    PARALLAX_PEER_RECORD.validate(doc.body)
    return doc.body


def check_stand_in(raw: bytes, first: dict, node_pubkey: bytes, *, now_ms: int, skew_ms: int = SKEW_MS) -> dict:
    """The body of ``raw`` when it is a live, newer record of the same key that says what ``first`` says."""
    body = _verify(raw, node_pubkey)
    if body["peer_id"] != first["peer_id"] or body["node_pubkey"] != node_pubkey:
        raise DynError(D.CERT_INVALID, "stand-in peer record identity")
    if _statement(body) != _statement(first):
        raise DynError(D.CERT_INVALID, "stand-in peer record says something else than the first record")
    if not first["seq"] < body["seq"] <= first["seq"] + 1_000_000:
        raise DynError(D.SEQ_REGRESSION, "stand-in peer record sequence")
    if not body["time_unix_ms"] <= body["expiry_unix_ms"] <= body["time_unix_ms"] + MAX_LIFETIME_MS:
        raise DynError(D.CERT_INVALID, "stand-in peer record lifetime")
    if body["time_unix_ms"] > now_ms + skew_ms:
        raise DynError(D.NOT_YET_VALID, "stand-in peer record")
    if now_ms > body["expiry_unix_ms"] + skew_ms:
        raise DynError(D.EXPIRED, "stand-in peer record expired")
    return body


def genesis_stand_ins_live(store, binding: dict, relay_rows, trust) -> bool:
    """True only when every genesis relay whose first record has expired has a live stand-in in the store.

    ``relay_rows`` are the rows of ``relays.cbor``; their certificate chains are verified by the caller
    (``mesh.control.relays.genesis_rows``), which this does not replace. Any doubt is ``False``.
    """
    now = trust.clock()
    skew = trust.max_skew_ms
    stood_in = 0
    try:
        for row in relay_rows:
            pub = bytes(row["node_pubkey"])
            first = _verify(bytes(row["peer_record"]), pub)
            if first["peer_id"] != bytes(row["peer_id"]):
                return False
            if now <= first["expiry_unix_ms"] + skew:
                continue
            got, _ = store.get(mirror_key(binding["run_id"], bytes(row["peer_id"])))
            if got is None:
                return False
            check_stand_in(bytes(got.value), first, pub, now_ms=now, skew_ms=skew)
            stood_in += 1
    except Exception:  # noqa: BLE001 - a store error, a bad signature, a dead stand-in: the genesis stays refused
        return False
    return stood_in > 0


def _write_private(path: Path, raw: bytes) -> None:
    tmp = path.with_name(path.name + ".issue.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as fh:
        os.fchmod(fh.fileno(), 0o600)
        fh.write(raw)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _node_key(volume: Path) -> tuple[bytes, bytes]:
    """(seed, public key) of the relay's node key, read as the relay's own sidecar reads it
    (dyn_relay/sidecar.py ``_load_seed``): a regular file, never a link, raw or in the libp2p form."""
    from nacl.signing import SigningKey

    from mesh.node_supervisor.node_key import decode_libp2p_private

    try:
        fd = os.open(volume / "node.key", os.O_RDONLY | os.O_NOFOLLOW)
    except OSError as exc:
        raise DynError(D.REFUSED_STATE, "the relay's node.key is missing or is not a regular file") from exc
    with os.fdopen(fd, "rb") as fh:
        raw = fh.read(4096)
    try:
        seed = raw if len(raw) == 32 else decode_libp2p_private(raw)[0]
        return bytes(seed), bytes(SigningKey(bytes(seed)).verify_key)
    except Exception as exc:  # noqa: BLE001
        raise DynError(D.REFUSED_STATE, "the relay's node.key is unreadable") from exc


def issue(*, run_dir: Path, volume: Path, store, state_dir: Path | None = None, now_ms: int | None = None,
          renew_below_ms: int = RENEW_BELOW_MS) -> dict:
    """Give the stopped relay of ``volume`` a live peer record signed by its own node key.

    Returns ``{"issued": bool, "seq": int, "expiry_unix_ms": int, "peer_id": hex, "why": str}``. Raises
    ``DynError`` when the relay runs, when this volume is not the newest state of the relay, or when the
    record could not be placed in the control store (the volume keeps what was written: run it again).
    """
    run_dir, volume = Path(run_dir).resolve(), Path(volume).resolve()
    state = Path(state_dir).resolve() if state_dir is not None else volume / "control-state" / "pxp2p"
    now = int(time.time_ns() // 1_000_000) if now_ms is None else int(now_ms)
    seed, pubkey = _node_key(volume)
    peer = ids.peer_id(pubkey)
    run_id = envelope.open_envelope((run_dir / "run-object.cbor").read_bytes())["_body"]["run_id"]
    ours = next((r for r in cbor.decode((run_dir / "relays.cbor").read_bytes()) if bytes(r["peer_id"]) == peer), None)
    if ours is None:
        raise DynError(D.CERT_INVALID, "this volume's key is not a relay of the ceremony (a relay admitted later "
                                       "gets its record from its admission)")
    first = _verify(bytes(ours["peer_record"]), pubkey)
    state.mkdir(parents=True, exist_ok=True, mode=0o700)
    lock = os.open(state / "sidecar.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise DynError(D.REFUSED_STATE, "the relay runs on this volume: it renews its own record") from exc
        best_raw, best = bytes(ours["peer_record"]), first
        top = first["seq"]
        rec_path, seq_path = state / "peer-record.cbor", state / "peer.seq"
        if rec_path.exists():
            try:
                disk_raw = rec_path.read_bytes()
                disk = _verify(disk_raw, pubkey)
            except (OSError, DynError) as exc:
                raise DynError(D.REFUSED_STATE, "unreadable persisted peer record") from exc
            if disk["peer_id"] != peer:
                raise DynError(D.CERT_INVALID, "persisted peer record identity")
            if disk["seq"] == first["seq"] and disk_raw != best_raw:
                raise DynError(D.PAYLOAD_FORK, "persisted peer record conflicts with the first record")
            if disk["seq"] > best["seq"]:
                best_raw, best = disk_raw, disk
            top = max(top, disk["seq"])
        if seq_path.exists():
            try:
                top = max(top, int(seq_path.read_text().strip()))
            except (OSError, ValueError) as exc:
                raise DynError(D.REFUSED_STATE, "unreadable peer.seq") from exc
        # The volume must hold the relay's newest sequence. The control store keeps what the relay published.
        key = mirror_key(run_id, peer)
        got, _ = store.get(key)
        stored_seq = 0
        if got is not None:
            try:
                stored_seq = _verify(bytes(got.value), pubkey)["seq"]
            except DynError:
                stored_seq = 0
        registry, _ = store.get(S.Partition(run_id, "relays").key("relay/" + peer.hex()))
        if registry is not None:
            try:
                stored_seq = max(stored_seq, int(S.RELAY_RECORD.decode(registry.value)["peer_seq"]))
            except Exception:  # noqa: BLE001 - an unreadable registry row is no proof either way
                pass
        if stored_seq > top:
            raise DynError(D.SEQ_REGRESSION, f"the control store knows sequence {stored_seq} of this relay, this volume "
                                             f"only {top}: the volume is an old copy and cannot speak for the relay "
                                             "(a relay whose volume is lost is replaced under a new key)")
        if best["seq"] == top and best["expiry_unix_ms"] - now >= renew_below_ms and best["time_unix_ms"] <= now + SKEW_MS:
            if stored_seq < best["seq"]:
                store.txn((), [Put(key, best_raw)])
            return {"issued": False, "seq": best["seq"], "expiry_unix_ms": best["expiry_unix_ms"], "peer_id": peer.hex(),
                    "why": "the record of this volume is alive"}
        body = dict(best)
        body["seq"] = top + 1
        body["time_unix_ms"] = now
        body["expiry_unix_ms"] = now + LIFETIME_MS
        from mesh.discovery.records import PARALLAX_PEER_RECORD

        PARALLAX_PEER_RECORD.validate(body)
        raw = envelope.sign("peer-record", cbor.encode(body), seed)
        _verify(raw, pubkey)
        # the record first, then the sequence: a record ahead of peer.seq is kept by the sidecar, the reverse is lost state
        _write_private(rec_path, raw)
        _write_private(seq_path, str(body["seq"]).encode())
        store.txn((), [Put(key, raw)])
        return {"issued": True, "seq": body["seq"], "expiry_unix_ms": body["expiry_unix_ms"], "peer_id": peer.hex(),
                "why": "first record expired or expiring" if best is first else "persisted record expired or expiring"}
    finally:
        os.close(lock)
