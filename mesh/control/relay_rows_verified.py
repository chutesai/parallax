"""The committed relay set, read VERIFIED.

Every relay holds the same control store credentials, so a relay row (``relays/relay/<peer>``)
proves nothing by being there: one compromised relay can write a row for a key nobody admitted,
or put another address into an honest relay's row.  Whoever SIGNS or ROUTES on those rows (the
validators' bootstrap record, the trunk seat directory, a validator's check that a seat holder is
an active relay) must read them through this module.

What proves that a relay KEY serves at an ADDRESS, with what the tree keeps today:

* a relay admitted while the run is up: the validators' probe receipts.  The registry stores them
  in the same transaction as the row (``relays/cert-blob/<cid>``; the row names the cid in
  ``probe_receipts_cid``).  Each receipt is one validator's signature over (run, relay key, the
  endpoint it dialled).  A host counts as proven for a key when a quorum of the run's validators
  signed receipts for that key at that host;
* a relay of the ceremony (no probe receipts): an ANCHOR the caller brings from outside the store:
  the sealed ``legacy_trunk_home.relay_ids`` (seat address -> relay key, ``sealed_anchor``), or the
  entries of the control-signed initial relay set of the caller's own run directory
  (``anchor_from_initial_relay_set``).

A row counts only for a key with such a proof, and only with the endpoints whose host is proven;
everything else is left out and counted by reason.  Nothing here falls back to an unproven row.

NOT covered, stated: the store keeps no signed record of a relay LEAVING (the quorum-signed leave
record is checked at the time and not stored), so a holder of store credentials can set a relay
that left back to ``active`` and its old receipts still verify; and a receipt proves the host, not
each port (a relay's own ports on a proven host are believed).  Receipts are checked against the
CURRENT validator set of the run.
"""
from __future__ import annotations

import hashlib
import ipaddress
from collections.abc import Iterable, Mapping
from typing import Any

from mesh.control import schema as S
from mesh.wire import cbor, ids

PROBE_DOMAIN = b"parallax/relay-probe/v1\x00"          # mesh.control.relay_membership.RELAY_PROBE_DOMAIN_PREFIX
MAX_PROBE_BYTES = 65536
MAX_ROWS = 1024

Anchor = Mapping[bytes, Iterable[str]]


def host_of(multiaddr: Any) -> str | None:
    """The IP host of an endpoint multiaddr (text ``/ip4/a/...`` or binary), whatever follows it;
    None when it does not start with a literal ip4 or ip6 address (never guessed, never resolved)."""
    if isinstance(multiaddr, str):
        multiaddr = multiaddr.encode("utf-8", "replace")
    if not isinstance(multiaddr, (bytes, bytearray)) or not multiaddr:
        return None
    data = bytes(multiaddr)
    try:
        if data.startswith(b"/"):
            parts = data.decode("ascii").split("/")
            if len(parts) < 3 or parts[1] not in ("ip4", "ip6"):
                return None
            return str(ipaddress.ip_address(parts[2]))
        if data[0] == 0x04 and len(data) >= 5:
            return str(ipaddress.IPv4Address(data[1:5]))
        if data[0] == 0x29 and len(data) >= 17:
            return str(ipaddress.IPv6Address(data[1:17]))
    except (ValueError, UnicodeDecodeError):
        return None
    return None


def _host_of_hostport(text: str) -> str | None:
    text = str(text).strip()
    host = text[1:].split("]", 1)[0] if text.startswith("[") else text.rsplit(":", 1)[0]
    try:
        return str(ipaddress.ip_address(host))
    except ValueError:
        return None


def sealed_anchor(run_object: Mapping[str, Any] | None) -> dict[bytes, set[str]]:
    """Relay key -> hosts the RUN OBJECT seals for it (``legacy_trunk_home.relay_ids``: the seat's
    sealed address is where its genesis holder serves).  Empty when the key is not sealed or an
    address is not a literal IP."""
    out: dict[bytes, set[str]] = {}
    lth = run_object.get("legacy_trunk_home") if isinstance(run_object, Mapping) else None
    seats = lth.get("relay_ids") if isinstance(lth, Mapping) else None
    if not isinstance(seats, Mapping):
        return out
    for address, rid in seats.items():
        host = _host_of_hostport(str(address))
        try:
            peer = bytes.fromhex(str(rid))
        except ValueError:
            continue
        if host is not None and peer:
            out.setdefault(peer, set()).add(host)
    return out


def anchor_from_entries(entries: Iterable[Mapping[str, Any]]) -> dict[bytes, set[str]]:
    """Relay key -> hosts from relay records the CALLER has verified (never rows of the store)."""
    out: dict[bytes, set[str]] = {}
    for entry in entries or ():
        peer = entry.get("peer_id") if isinstance(entry, Mapping) else None
        if not isinstance(peer, (bytes, bytearray)):
            continue
        for ep in entry.get("public_endpoints") or ():
            host = host_of(ep.get("multiaddr")) if isinstance(ep, Mapping) else None
            if host is not None:
                out.setdefault(bytes(peer), set()).add(host)
    return out


def anchor_from_initial_relay_set(relay_set_env: bytes, control_service_pubkey: bytes, binding: Mapping[str, Any]
                                  ) -> dict[bytes, set[str]]:
    """The ceremony's relays from the control-signed initial relay set (sequence 1) of the caller's
    own run directory; the signature and the run binding are checked here."""
    from mesh.wire import envelope
    from mesh.wire.status import DynError, DynStatus as D

    body = S.RELAY_SET.decode(envelope.verify("relay-set", bytes(relay_set_env), bytes(control_service_pubkey)).body_bytes)
    if any(body[k] != binding[k] for k in S.binding_of(binding)) or int(body["set_seq"]) != 1:
        raise DynError(D.WRONG_RUN, "initial relay set is of another run or is not sequence 1")
    return anchor_from_entries(body["entries"])


def merge_anchors(*anchors: Anchor | None) -> dict[bytes, set[str]]:
    out: dict[bytes, set[str]] = {}
    for anchor in anchors:
        for peer, hosts in (anchor or {}).items():
            out.setdefault(bytes(peer), set()).update(str(h) for h in hosts)
    return out


def probe_proven_hosts(raw: bytes, run_object: Mapping[str, Any], peer_id: bytes) -> set[str]:
    """Hosts at which a quorum of the run's current validators signed a probe receipt for
    ``peer_id``.  Empty for anything malformed, of another run or key, or short of the quorum.
    The receipts' age is not judged: they are the record of an admission, not a liveness claim."""
    from nacl.exceptions import BadSignatureError
    from nacl.signing import VerifyKey

    from mesh.control import open_admission as OA

    if not isinstance(raw, (bytes, bytearray)) or not 0 < len(raw) <= MAX_PROBE_BYTES:
        return set()
    try:
        vmap, threshold, _pol = OA.validator_map(dict(run_object))
        bundle = cbor.decode(bytes(raw), max_size=MAX_PROBE_BYTES)
        binding = S.binding_of(run_object)
    except Exception:  # noqa: BLE001
        return set()
    if (not isinstance(bundle, dict) or bundle.get("v") != 1 or bundle.get("target_peer_id") != bytes(peer_id)
            or any(bundle.get(k) != run_object[k] for k in binding) or not isinstance(bundle.get("receipts"), list)):
        return set()
    by_kid = {ids.kid(bytes(pub)): bytes(pub) for pub in vmap.values()}
    signers: dict[str, set[bytes]] = {}
    for item in bundle["receipts"][:256]:
        if not isinstance(item, dict) or set(item) != {"body", "kid", "sig"}:
            return set()
        body_raw, kid, sig = item["body"], item["kid"], item["sig"]
        if not isinstance(body_raw, bytes) or not isinstance(kid, bytes) or not isinstance(sig, bytes) or len(sig) != 64:
            return set()
        pub = by_kid.get(kid)
        if pub is None:
            continue
        try:
            VerifyKey(pub).verify(PROBE_DOMAIN + body_raw, sig)
            body = cbor.decode(body_raw)
        except (BadSignatureError, Exception):  # noqa: BLE001
            return set()
        if (not isinstance(body, dict) or body.get("v") != 1 or body.get("target_peer_id") != bytes(peer_id)
                or body.get("validator_kid") != kid or any(body.get(k) != run_object[k] for k in binding)):
            return set()
        host = host_of(body.get("endpoint"))
        if host is not None:
            signers.setdefault(host, set()).add(kid)
    return {host for host, kids in signers.items() if len(kids) >= int(threshold)}


class VerifiedRelays:
    """``records``: the active relay records that are proven, each with only its proven public
    endpoints; ``revision``: the store revision all of it was read at; ``ignored``: reason -> count."""

    def __init__(self, records: list[dict], revision: int, ignored: dict[str, int], set_seq: int | None) -> None:
        self.records, self.revision, self.ignored, self.set_seq = records, int(revision), dict(ignored), set_seq

    def as_relay_set(self) -> dict[str, Any]:
        return {"entries": list(self.records)}


def read_verified(store, run_object: Mapping[str, Any], *, anchor: Anchor | None = None, revision: int = 0,
                  record: Any = None) -> VerifiedRelays:
    """The ACTIVE relay rows of the control store that carry a proof (module text), at one revision.

    ``anchor``: relay key -> hosts proven outside the store, beside what the run object itself
    seals.  ``record``: an optional ``callable(name)`` counter hook.
    """
    from mesh.control.relays import RELAY_INDEX

    run_id = str(run_object["run_id"])
    p = S.Partition(run_id, "relays")
    rows, rev = store.range_prefix(p.key("relay/"), revision=revision) if revision else store.range_prefix(p.key("relay/"))
    anchors = merge_anchors(sealed_anchor(run_object), anchor)
    ignored: dict[str, int] = {}

    def skip(reason: str) -> None:
        ignored[reason] = ignored.get(reason, 0) + 1
        if callable(record):
            try:
                record(f"relay_row_ignored_{reason}")
            except Exception:  # noqa: BLE001
                pass

    out: list[dict] = []
    for row in rows[:MAX_ROWS]:
        try:
            rec = S.RELAY_RECORD.decode(row.value)
        except Exception:  # noqa: BLE001
            skip("malformed")
            continue
        peer = bytes(rec["peer_id"])
        if row.key != p.key("relay/" + peer.hex()):
            skip("identity_differs_from_path")
            continue
        if rec.get("status") != "active":
            continue
        proven: set[str] = set(anchors.get(peer, ()))
        cid = rec.get("probe_receipts_cid")
        if isinstance(cid, (bytes, bytearray)):
            blob, _ = store.get(p.key("cert-blob/" + bytes(cid).hex()), revision=rev)
            if blob is not None and blob.value and ids.cid(bytes(blob.value)) == bytes(cid):
                proven |= probe_proven_hosts(bytes(blob.value), run_object, peer)
        if not proven:
            skip("key_unproven")
            continue
        eps = [e for e in rec.get("public_endpoints") or ()
               if isinstance(e, Mapping) and host_of(e.get("multiaddr")) in proven]
        if not eps:
            skip("address_unproven")
            continue
        if len(eps) != len(rec.get("public_endpoints") or ()):
            skip("endpoint_unproven")          # the row is kept, without the endpoints nobody proved
        out.append(dict(rec, public_endpoints=eps))
    index_row, _ = store.get(p.key("relay-set/index"), revision=rev)
    set_seq = None
    if index_row is not None:
        try:
            set_seq = int(RELAY_INDEX.decode(index_row.value)["set_seq"])
        except Exception:  # noqa: BLE001
            set_seq = None
    out.sort(key=lambda r: bytes(r["peer_id"]))
    return VerifiedRelays(out, rev, ignored, set_seq)


def set_digest(records: Iterable[Mapping[str, Any]]) -> bytes:
    """A digest of a verified set (keys and proven endpoints), for callers that compare sets."""
    h = hashlib.sha256()
    for rec in records:
        h.update(cbor.encode({"peer_id": bytes(rec["peer_id"]),
                              "endpoints": sorted(bytes(e["multiaddr"]) for e in rec["public_endpoints"])}))
    return h.digest()
