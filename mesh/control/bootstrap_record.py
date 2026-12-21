"""The signed bootstrap record: how a node that was away finds a fleet whose addresses have changed.

Selected by the sealed key ``relay_tier_policy.signed_bootstrap`` (a map; absent: nothing here runs).

The record is the CURRENT list of active relays (peer id, region, public bulk and discovery
endpoints) taken from the committed relay records, with the relay set sequence, an issue epoch
and a short lifetime. Each validator derives it from the control store on its own and signs it
with its OWN key in its own process; a threshold of signatures over identical bytes is the record.

    validators  ->  control store  (one partial signature row per validator, and the assembled record)
    relays      ->  serve the assembled record to anyone over their public port (DynBootstrap/GetRecord)
    operator    ->  may copy the record to any plain HTTP location (``python -m mesh.control.bootstrap_record publish``)
    learner     ->  ``Resolver``: cached relay addresses, then the join bundle's, then well-known
                    locations (URLs and DNS names carried in the join bundle)

A location is only a place to ASK. What comes back is used only when a validator quorum signed it
for this run, it has not expired, and it is not older than the record already held. A hijacked
location can therefore answer nothing, garbage, or an old record that is still inside its
lifetime: the first two are refused, the third is used only if one of its relays answers and
never replaces a newer record. It cannot name a relay the validators did not sign.

Order of two records: ``(set_seq, issue_epoch)``; ``set_seq`` is the committed relay set's own
sequence and never goes back, ``issue_epoch`` is wall time divided by the signing period.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from mesh.control import open_admission as OA
from mesh.control import schema as S
from mesh.wire import cbor
from mesh.wire.status import DynError, DynStatus as D

DOMAIN = b"parallax/bootstrap-record/v1\x00"
PARTITION = "services"
PARTIAL_PREFIX = "cluster/bootstrap/partial/"
RECORD_KEY = "cluster/bootstrap/record"
POLICY_KEY = "signed_bootstrap"
DEFAULT_PERIOD_S = 600
DEFAULT_LIFETIME_S = 1800
MAX_SKEW_MS = 60_000
MAX_RELAYS = 256
MAX_RECORD_BYTES = 256 * 1024
SERVICE_NAME = "mesh.dyn.v1.DynBootstrap"
METHOD_GET = f"/{SERVICE_NAME}/GetRecord"
CACHE_FILE = "bootstrap-record.cbor"
BUNDLE_FILE = "bootstrap-bundle.json"


# ---------------------------------------------------------------------------------------------
# The sealed policy
# ---------------------------------------------------------------------------------------------
def validate_policy(m: Any) -> None:
    """Schema check of ``relay_tier_policy.signed_bootstrap`` (called by ``mesh.control.schema``)."""
    if type(m) is not dict:
        raise DynError(D.RECORD_REJECTED, "signed_bootstrap must be a map")
    unknown = set(m) - {"v", "period_s", "lifetime_s"}
    if unknown:
        raise DynError(D.UNKNOWN_FIELD, f"signed_bootstrap has {sorted(unknown)}")
    if m.get("v") != 1:
        raise DynError(D.RECORD_REJECTED, "signed_bootstrap.v must be 1")
    period = m.get("period_s", DEFAULT_PERIOD_S)
    life = m.get("lifetime_s", DEFAULT_LIFETIME_S)
    if type(period) is not int or not 5 <= period <= 3600:
        raise DynError(D.RECORD_REJECTED, "signed_bootstrap.period_s 5..3600")
    if type(life) is not int or not 2 * period <= life <= 86_400:
        raise DynError(D.RECORD_REJECTED, "signed_bootstrap.lifetime_s must be 2 x period_s .. 86400")


def policy(run_object: Mapping | None) -> dict | None:
    """``{"period_s", "lifetime_s"}`` when the run seals the key, else None."""
    if not isinstance(run_object, Mapping):
        return None
    rtp = run_object.get("relay_tier_policy")
    m = rtp.get(POLICY_KEY) if isinstance(rtp, Mapping) else None
    if not isinstance(m, Mapping):
        return None
    return {"period_s": int(m.get("period_s", DEFAULT_PERIOD_S)), "lifetime_s": int(m.get("lifetime_s", DEFAULT_LIFETIME_S))}


def gate(run_object: Mapping | None) -> bool:
    return policy(run_object) is not None


def _now_ms(now_ms: int | None = None) -> int:
    return int(time.time_ns() // 1_000_000) if now_ms is None else int(now_ms)


def _binding(run_object: Mapping) -> dict[str, str]:
    return {k: str(run_object[k]) for k in ("run_id", "run_genesis_id", "lineage_id")}


def order_key(payload: Mapping) -> tuple[int, int]:
    return int(payload["set_seq"]), int(payload["issue_epoch"])


# ---------------------------------------------------------------------------------------------
# Validator side: derive, sign one partial, store it
# ---------------------------------------------------------------------------------------------
MAX_SET_SEQ = (1 << 53) - 1


def derive_payload(store, run_object: Mapping, *, now_ms: int | None = None, anchor: Mapping | None = None,
                   ignored: dict | None = None) -> dict:
    """The record body from the committed relay records that are PROVEN, read at ONE store revision.

    A validator signs a relay's address into the record only when that key is proven at that
    address (``mesh.control.relay_rows_verified``: a quorum of validators' probe receipts stored
    with the row, or the caller's ``anchor`` for the ceremony's relays, or the run's sealed seat
    addresses).  The control store's rows alone are any relay's word: every relay holds the store's
    credentials.  Rows without a proof are left out (``ignored``: reason -> count).

    Two validators that read the same committed set in the same signing period get identical
    bytes (entries sorted by peer id, endpoints sorted, times derived from the period).
    """
    pol = policy(run_object)
    if pol is None:
        raise DynError(D.REFUSED_POLICY, "signed_bootstrap is not sealed")
    from mesh.control import relay_rows_verified as RV

    verified = RV.read_verified(store, run_object, anchor=anchor)
    if ignored is not None:
        ignored.update(verified.ignored)
    if verified.set_seq is None:
        raise DynError(D.RETRY_UNAVAILABLE, "no committed relay set index")
    set_seq = int(verified.set_seq)
    if not 0 <= set_seq <= MAX_SET_SEQ:
        # the index row is unsigned too: a sequence no registry reaches is not signed (a learner
        # keeps the highest sequence it saw as its floor)
        raise DynError(D.RETRY_UNAVAILABLE, "committed relay set sequence out of range")
    relays = []
    for rec in verified.records:
        eps = sorted(
            ({"service": str(e["service"]), "multiaddr": bytes(e["multiaddr"])}
             for e in rec.get("public_endpoints") or ()
             if e.get("family", "public") == "public" and e.get("service") in ("bulk", "discovery")),
            key=lambda e: (e["service"], e["multiaddr"]))
        relays.append({"peer_id": bytes(rec["peer_id"]), "region": str(rec["region"]),
                       "peer_seq": int(rec["peer_seq"]), "endpoints": eps})
    relays.sort(key=lambda r: r["peer_id"])
    if not relays or len(relays) > MAX_RELAYS:
        raise DynError(D.RETRY_UNAVAILABLE, f"committed relay set has {len(relays)} active relays")
    period_ms = pol["period_s"] * 1000
    epoch = _now_ms(now_ms) // period_ms
    return {"v": 1, **_binding(run_object), "set_seq": set_seq, "issue_epoch": int(epoch),
            "issued_unix_ms": int(epoch * period_ms), "expiry_unix_ms": int(epoch * period_ms + pol["lifetime_s"] * 1000),
            "relays": relays}


def partial_key(run_id: str, validator_id: str) -> str:
    return S.Partition(str(run_id), PARTITION).key(PARTIAL_PREFIX + str(validator_id))


def record_key(run_id: str) -> str:
    return S.Partition(str(run_id), PARTITION).key(RECORD_KEY)


def publish_partial(store, run_object: Mapping, *, validator_id: str, validator_seed: bytes,
                    now_ms: int | None = None, anchor: Mapping | None = None) -> dict:
    """ONE validator signs the record it derived itself and stores its partial signature."""
    from mesh.control.client import Put

    vmap, _threshold, _ = OA.validator_map(dict(run_object))
    if vmap.get(str(validator_id)) != OA.public_from_seed(validator_seed):
        raise DynError(D.REFUSED_SIGNATURE, f"{validator_id!r} is not a validator of this run with this key")
    payload = derive_payload(store, run_object, now_ms=now_ms, anchor=anchor)
    sig = OA.sign_partial(DOMAIN, payload, validator_seed=validator_seed)
    raw = cbor.encode({"payload": payload, "validator_id": str(validator_id), "sig": sig})
    store.txn([], [Put(partial_key(run_object["run_id"], validator_id), raw)])
    return payload


class ValidatorBootstrapSigner(threading.Thread):
    """A validator's own signing loop: re-derives every ``poll_s`` and signs when the body changed
    (a relay set change, or a new signing period). Also assembles and stores the quorum record."""

    def __init__(self, store, run_object: Mapping, *, validator_id: str, validator_seed: bytes,
                 poll_s: float | None = None, anchor: Mapping | None = None) -> None:
        super().__init__(name=f"bootstrap-signer-{validator_id}", daemon=True)
        # relay key -> hosts this validator knows from outside the store (the ceremony's relays,
        # from its own run directory); None: only rows that carry their proof in the store count
        self.anchor = None if anchor is None else {bytes(k): set(v) for k, v in anchor.items()}
        self.ignored: dict[str, int] = {}
        pol = policy(run_object)
        if pol is None:
            raise DynError(D.REFUSED_POLICY, "signed_bootstrap is not sealed")
        self.store, self.run_object = store, dict(run_object)
        self.validator_id, self._seed = str(validator_id), bytes(validator_seed)
        self.poll_s = float(poll_s) if poll_s is not None else max(1.0, min(5.0, pol["period_s"] / 4.0))
        self._stop_ev = threading.Event()
        self.signed = 0
        self.errors = 0
        self.last_error = ""
        self._last: tuple | None = None

    def tick(self) -> bool:
        seen: dict[str, int] = {}
        payload = derive_payload(self.store, self.run_object, anchor=self.anchor, ignored=seen)
        self.ignored = seen
        key = (order_key(payload), cbor.encode(payload["relays"]))
        signed = False
        if key != self._last:
            publish_partial(self.store, self.run_object, validator_id=self.validator_id, validator_seed=self._seed,
                            anchor=self.anchor)
            self._last = key
            self.signed += 1
            signed = True
        assemble(self.store, self.run_object)
        return signed

    def run(self) -> None:
        while not self._stop_ev.is_set():
            try:
                self.tick()
            except Exception as exc:  # noqa: BLE001 - the loop outlives a store outage
                self.errors += 1
                self.last_error = f"{type(exc).__name__}: {exc}"[:300]
            self._stop_ev.wait(self.poll_s)

    def stop(self) -> None:
        self._stop_ev.set()


def start_validator_signer_if_sealed(store, run_object: Mapping | None, *, validator_id: str,
                                     validator_seed: bytes, anchor: Mapping | None = None,
                                     ) -> ValidatorBootstrapSigner | None:
    """The one call a validator process makes. None (and nothing started) without the sealed key.
    ``anchor``: see ``ValidatorBootstrapSigner``."""
    if store is None or not gate(run_object):
        return None
    signer = ValidatorBootstrapSigner(store, run_object, validator_id=validator_id, validator_seed=validator_seed,
                                      anchor=anchor)
    signer.start()
    return signer


# ---------------------------------------------------------------------------------------------
# Anyone: verify; trusted hosts: assemble from the store
# ---------------------------------------------------------------------------------------------
def verify_record(raw: bytes, run_object: Mapping, *, now_ms: int | None = None, held: Mapping | None = None,
                  check_time: bool = True) -> dict:
    """The record body, or ``DynError``. Refused: not a quorum envelope of this run's validators,
    another run, malformed, expired or not yet valid (``check_time``), older than ``held``; and
    every record in a run that does not seal ``relay_tier_policy.signed_bootstrap`` (such a run has
    no bootstrap record: nothing that verifies, assembles or resolves one can be given one)."""
    if not gate(run_object):
        raise DynError(D.REFUSED_POLICY, "signed_bootstrap is not sealed: this run has no bootstrap record")
    if not isinstance(raw, (bytes, bytearray)) or not 0 < len(raw) <= MAX_RECORD_BYTES:
        raise DynError(D.RECORD_REJECTED, "bootstrap record size")
    try:
        obj = cbor.decode(bytes(raw), max_size=MAX_RECORD_BYTES)
    except Exception as exc:
        raise DynError(D.RECORD_REJECTED, f"bootstrap record is not signed CBOR: {exc}") from None
    payload, _signers = OA.verify_validator_quorum(dict(run_object), DOMAIN, obj)
    if payload.get("v") != 1:
        raise DynError(D.RECORD_REJECTED, "bootstrap record version")
    for k, v in _binding(run_object).items():
        if str(payload.get(k, "")) != v:
            raise DynError(D.REFUSED_BINDING, f"bootstrap record {k} is another run's")
    for k in ("set_seq", "issue_epoch", "issued_unix_ms", "expiry_unix_ms"):
        if type(payload.get(k)) is not int or payload[k] < 0:
            raise DynError(D.RECORD_REJECTED, f"bootstrap record {k}")
    relays = payload.get("relays")
    if not isinstance(relays, list) or not 1 <= len(relays) <= MAX_RELAYS:
        raise DynError(D.RECORD_REJECTED, "bootstrap record relays")
    for r in relays:
        if (type(r) is not dict or set(r) != {"peer_id", "region", "peer_seq", "endpoints"}
                or type(r["peer_id"]) is not bytes or not isinstance(r["endpoints"], list)
                or any(type(e) is not dict or set(e) != {"service", "multiaddr"} or type(e["multiaddr"]) is not bytes
                       for e in r["endpoints"])):
            raise DynError(D.RECORD_REJECTED, "bootstrap record relay entry")
    # No record lives longer than the run seals (a validator derives both times from the sealed
    # period): one issued "for ever" is refused whoever signed it.
    if not 0 < payload["expiry_unix_ms"] - payload["issued_unix_ms"] <= policy(run_object)["lifetime_s"] * 1000:
        raise DynError(D.RECORD_REJECTED, "bootstrap record lifetime is not the sealed one")
    if check_time:
        now = _now_ms(now_ms)
        if now > payload["expiry_unix_ms"]:
            raise DynError(D.REFUSED_STATE, "bootstrap record expired")
        if now + MAX_SKEW_MS < payload["issued_unix_ms"]:
            raise DynError(D.REFUSED_STATE, "bootstrap record issued in the future")
    if held is not None and order_key(payload) < order_key(held):
        raise DynError(D.REFUSED_STATE, f"bootstrap record {order_key(payload)} is older than the one held {order_key(held)}")
    return payload


def assemble(store, run_object: Mapping, *, now_ms: int | None = None) -> bytes | None:
    """The newest valid quorum record the store can give: the stored one, or one assembled now from
    the validators' partial signatures (then stored). None when there is none."""
    from mesh.control.client import Cmp, Put

    run_id = str(run_object["run_id"])
    vmap, threshold, _ = OA.validator_map(dict(run_object))
    best_raw, best = None, None
    row, _ = store.get(record_key(run_id))
    if row is not None:
        try:
            best = verify_record(bytes(row.value), run_object, now_ms=now_ms)
            best_raw = bytes(row.value)
        except DynError:
            best = None
    prefix = S.Partition(run_id, PARTITION).key(PARTIAL_PREFIX)
    rows, _ = store.range_prefix(prefix)
    groups: dict[bytes, dict[str, bytes]] = {}
    bodies: dict[bytes, dict] = {}
    for prow in rows:
        try:
            part = cbor.decode(bytes(prow.value), max_size=MAX_RECORD_BYTES)
            vid, sig, payload = part["validator_id"], part["sig"], part["payload"]
            if prow.key != prefix + str(vid) or vid not in vmap:
                continue
            body = cbor.encode(payload)
        except Exception:
            continue
        groups.setdefault(body, {})[str(vid)] = bytes(sig)
        bodies[body] = payload
    for body, sigs in groups.items():
        if len(sigs) < threshold:
            continue
        payload = bodies[body]
        try:
            raw = OA.assemble_quorum_envelope(dict(run_object), DOMAIN, payload, sigs)
            got = verify_record(raw, run_object, now_ms=now_ms)
        except DynError:
            continue
        if best is None or order_key(got) > order_key(best):
            best, best_raw = got, raw
    if best_raw is not None and (row is None or bytes(row.value) != best_raw):
        cmp_ = (Cmp(record_key(run_id), "VERSION", "EQUAL", 0) if row is None
                else Cmp(record_key(run_id), "MOD", "EQUAL", int(row.mod_revision)))
        try:
            store.txn([cmp_], [Put(record_key(run_id), best_raw)])
        except Exception:
            pass
    return best_raw


def read_stored(store, run_object: Mapping, *, now_ms: int | None = None) -> dict | None:
    """The stored quorum record's body, read only (nothing assembled, nothing written). None when
    there is none or it does not verify."""
    row, _ = store.get(record_key(str(run_object["run_id"])))
    if row is None:
        return None
    try:
        return verify_record(bytes(row.value), run_object, now_ms=now_ms)
    except DynError:
        return None


def relays_of(payload: Mapping) -> list[dict[str, Any]]:
    """``[{"peer_id_hex", "region", "bulk": [host:port], "discovery": [text multiaddr with /p2p/]}]``."""
    from mesh.participant.rpc import multiaddr_hostport

    out = []
    for r in payload["relays"]:
        bulk, disc = [], []
        for e in r["endpoints"]:
            ma = bytes(e["multiaddr"])
            try:
                if e["service"] == "bulk":
                    bulk.append(multiaddr_hostport(ma))
                elif e["service"] == "discovery":
                    disc.append(_discovery_text(ma, bytes(r["peer_id"])))
            except Exception:
                continue
        out.append({"peer_id_hex": bytes(r["peer_id"]).hex(), "region": str(r["region"]), "bulk": bulk, "discovery": disc})
    return out


def _b58(data: bytes) -> str:
    alphabet = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
    n, chars = int.from_bytes(data, "big"), []
    while n:
        n, r = divmod(n, 58)
        chars.append(alphabet[r])
    pad = len(data) - len(data.lstrip(b"\0"))
    return "1" * pad + "".join(reversed(chars))


def _discovery_text(ma: bytes, peer_id: bytes) -> str:
    """``/ip4/a/tcp/p/p2p/<peer id>`` from a text or binary discovery multiaddr."""
    if ma.startswith(b"/"):
        text = ma.decode("ascii")
        return text if "/p2p/" in text else f"{text}/p2p/{_b58(peer_id)}"
    # binary: ip4 (code 4, 4 bytes) or ip6 (code 41, 16 bytes), then tcp (code 6, 2 bytes), optional p2p
    import ipaddress
    if ma[:1] == b"\x04":
        host, rest, fam = str(ipaddress.IPv4Address(ma[1:5])), ma[5:], "ip4"
    elif ma[:1] == b"\x29":
        host, rest, fam = str(ipaddress.IPv6Address(ma[1:17])), ma[17:], "ip6"
    else:
        raise ValueError("discovery multiaddr address family")
    if rest[:1] != b"\x06" or len(rest) < 3:
        raise ValueError("discovery multiaddr is not tcp")
    port = int.from_bytes(rest[1:3], "big")
    return f"/{fam}/{host}/tcp/{port}/p2p/{_b58(peer_id)}"


# ---------------------------------------------------------------------------------------------
# Relay side: serve the record on the public port
# ---------------------------------------------------------------------------------------------
class RecordProvider:
    """The assembled record, read from the store at most once every ``ttl_s`` whatever the request
    rate (the reply to an unauthenticated caller costs one cached byte string)."""

    def __init__(self, store, run_object: Mapping, *, ttl_s: float = 5.0) -> None:
        self.store, self.run_object, self.ttl_s = store, dict(run_object), float(ttl_s)
        self._lock = threading.Lock()
        self._raw: bytes = b""
        self._at = 0.0

    def get(self) -> bytes:
        with self._lock:
            now = time.monotonic()
            if not self._raw or now - self._at >= self.ttl_s:
                self._at = now
                try:
                    self._raw = assemble(self.store, self.run_object) or self._raw
                except Exception:
                    pass
            return self._raw


def mount_bootstrap_servicer(grpc_server, provider: Callable[[], bytes]) -> None:
    """``mesh.dyn.v1.DynBootstrap/GetRecord``: empty request, the raw record (or empty) back."""
    import grpc

    def _get(_raw_req: bytes, _ctx) -> bytes:
        try:
            return bytes(provider() or b"")
        except Exception:
            return b""

    grpc_server.add_generic_rpc_handlers((grpc.method_handlers_generic_handler(
        SERVICE_NAME, {"GetRecord": grpc.unary_unary_rpc_method_handler(_get)}),))


def mount_if_sealed(grpc_server, servicer) -> bool:
    """The relay's one call (``dyn_service.mount_servicer``). False and nothing mounted without the key."""
    runtime = getattr(getattr(getattr(servicer, "dyn_dispatcher", None), "context", None), "relay_runtime", None)
    ro, store = getattr(runtime, "ro", None), getattr(runtime, "store", None)
    if store is None or not gate(ro):
        return False
    mount_bootstrap_servicer(grpc_server, RecordProvider(store, ro).get)
    return True


# ---------------------------------------------------------------------------------------------
# Fetching: from a relay, from a URL, through a DNS name
# ---------------------------------------------------------------------------------------------
def fetch_from_relay(endpoint: str, *, timeout_s: float = 3.0) -> bytes:
    """Ask one relay address for the record. The answer authenticates itself (validator quorum), so
    nothing is assumed about who answers: no separate check of the server's run binding."""
    from mesh.runtime.backbone import tls as btls

    with btls.make_grpc_channel(str(endpoint), verify_run_binding=False) as ch:
        return bytes(ch.unary_unary(METHOD_GET)(b"", timeout=float(timeout_s)))


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D401, ANN001
        raise urllib.error.HTTPError(req.full_url, code, "bootstrap location redirects: refused", headers, fp)


def fetch_from_url(url: str, *, timeout_s: float = 5.0) -> bytes:
    """Plain GET; the body is the raw record or its base64 text. No trust is placed in the server."""
    if not str(url).startswith(("http://", "https://")):
        raise ValueError("bootstrap location must be http(s)")
    ctx = None
    if str(url).startswith("https://"):
        # The answer authenticates itself (validator quorum) or is refused; who served it and over
        # which certificate adds nothing, and a relay's certificate is from the run's own authority.
        import ssl
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        # Sealed transport_security.pq_kex of this process, when it holds a run object. Before
        # that (a first contact) nothing but this GET is sent, and the answer is a public record.
        from mesh.runtime.backbone import pq_kex
        pq_kex.apply_to_context(ctx, what="bootstrap location")
    # A location is asked where it is: a redirect (to another host, to loopback, to a cloud
    # metadata address on the learner's own machine) is an error, never followed.
    handlers: list = [_NoRedirect()]
    if ctx is not None:
        handlers.append(urllib.request.HTTPSHandler(context=ctx))
    opener = urllib.request.build_opener(*handlers)
    with opener.open(str(url), timeout=float(timeout_s)) as resp:  # noqa: S310 - scheme checked above
        if int(getattr(resp, "status", 200) or 200) != 200:
            raise ValueError(f"bootstrap location answered {resp.status}")
        body = resp.read(MAX_RECORD_BYTES * 2 + 1)
    if len(body) > MAX_RECORD_BYTES * 2:
        raise ValueError("bootstrap location answer too large")
    stripped = body.strip()
    try:
        if stripped and all(c in b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/=\r\n" for c in stripped):
            return base64.b64decode(stripped, validate=False)
    except Exception:
        pass
    return body


def resolve_dns(name: str) -> list[str]:
    infos = socket.getaddrinfo(str(name), None, proto=socket.IPPROTO_TCP)
    return list(dict.fromkeys(str(i[4][0]) for i in infos))


def _tcp_answers(hostport: str, timeout_s: float = 2.0) -> bool:
    host, _, port = str(hostport).rpartition(":")
    try:
        with socket.create_connection((host.strip("[]"), int(port)), timeout=timeout_s):
            return True
    except OSError:
        return False


# ---------------------------------------------------------------------------------------------
# The join bundle part and the learner-side resolver
# ---------------------------------------------------------------------------------------------
def bundle_from_record(raw: bytes, run_object: Mapping, locations: Sequence[str]) -> dict:
    """What a join bundle carries for later: the relay addresses of today and the well-known
    locations (``http(s)://...`` URLs and ``dns:<name>:<port>`` names, from more than one provider)."""
    payload = verify_record(raw, run_object, check_time=False)
    return {"schema": "bootstrap-bundle:1", "run_id": str(run_object["run_id"]),
            "relays": [ep for r in relays_of(payload) for ep in r["bulk"]],
            "locations": [str(x) for x in locations], "record_b64": base64.b64encode(bytes(raw)).decode("ascii")}


class Resolved:
    def __init__(self, payload: dict, raw: bytes, source: str, reachable: bool, attempts: list[dict]) -> None:
        self.payload, self.raw, self.source, self.reachable, self.attempts = payload, raw, source, reachable, attempts

    @property
    def relays(self) -> list[dict[str, Any]]:
        return relays_of(self.payload)


class Resolver:
    """Finds the current signed relay list for a node that knows only old addresses.

    Order: (1) the bulk endpoints of the relays in the record it cached, (2) the relay addresses
    in its join bundle, (3) the bundle's well-known locations. A candidate's answer is USED only if
    it verifies (quorum of this run's validators, not expired, not older than the cached record)
    and, when ``probe`` is given, at least one relay it names answers. Every candidate is asked and the
    record with the highest (set sequence, issue epoch) wins (never the first to answer); it is cached
    and becomes the floor for every later answer.
    """

    def __init__(self, run_object: Mapping, *, cache_dir: Path | str, bundle: Mapping | None = None,
                 fetch_relay: Callable[[str], bytes] = fetch_from_relay,
                 fetch_url: Callable[[str], bytes] = fetch_from_url,
                 dns: Callable[[str], list[str]] = resolve_dns,
                 probe: Callable[[str], bool] | None = _tcp_answers,
                 clock_ms: Callable[[], int] = _now_ms, max_candidates: int = 64) -> None:
        self.run_object = dict(run_object)
        self.cache_dir = Path(cache_dir)
        self.bundle = dict(bundle or {})
        self._fetch_relay, self._fetch_url, self._dns, self._probe = fetch_relay, fetch_url, dns, probe
        self._clock_ms = clock_ms
        self.max_candidates = int(max_candidates)

    # -- what the node holds ------------------------------------------------------------------
    def held(self) -> dict | None:
        """The cached record's body (signature checked; it may have expired: it is still the floor
        and its relays are still addresses to try)."""
        best = None
        raws = []
        path = self.cache_dir / CACHE_FILE
        if path.is_file():
            raws.append(path.read_bytes())
        if self.bundle.get("record_b64"):
            try:
                raws.append(base64.b64decode(str(self.bundle["record_b64"])))
            except Exception:
                pass
        for raw in raws:
            try:
                got = verify_record(raw, self.run_object, check_time=False)
            except DynError:
                continue
            if best is None or order_key(got) > order_key(best):
                best = got
        return best

    def candidates(self) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        held = self.held()
        if held is not None:
            out += [("cached-relay", ep) for r in relays_of(held) for ep in r["bulk"]]
        out += [("bundle-relay", str(ep)) for ep in self.bundle.get("relays") or ()]
        for loc in self.bundle.get("locations") or ():
            loc = str(loc)
            out.append(("dns", loc[4:]) if loc.startswith("dns:") else ("url", loc))
        seen, uniq = set(), []
        for kind, target in out:
            if target not in seen:
                seen.add(target)
                uniq.append((kind, target))
        return uniq[: self.max_candidates]

    # -- the search ---------------------------------------------------------------------------
    def _fetch(self, kind: str, target: str) -> list[tuple[str, bytes]]:
        if kind == "url":
            return [(target, self._fetch_url(target))]
        if kind == "dns":
            name, _, port = target.rpartition(":")
            out = []
            for addr in self._dns(name)[:8]:           # every address is only a place to ask
                try:
                    out.append((f"{addr}:{port}", self._fetch_relay(f"{addr}:{port}")))
                except Exception:  # noqa: BLE001
                    out.append((f"{addr}:{port}", b""))
            return out
        return [(target, self._fetch_relay(target))]

    RESOLVE_BUDGET_S = 30.0

    def resolve(self) -> Resolved | None:
        """EVERY candidate is asked (all at once, inside one bounded wait), every answer is
        verified, and the record with the HIGHEST (set sequence, issue epoch) among those that
        verify wins; among equals the earlier candidate.  A location that answers first with an
        older record that still verifies decides nothing.  A record none of whose relays answers
        is taken only when no record with an answering relay exists."""
        held = self.held()
        attempts: list[dict] = []
        candidates = self.candidates()
        asked: dict[int, tuple[Any, float]] = {}

        def _ask(i: int, kind: str, target: str) -> None:
            t = time.monotonic()
            try:
                got = [(target, self._fetch_relay(target))] if kind in ("cached-relay", "bundle-relay") \
                    else self._fetch(kind, target)
                asked[i] = (got, time.monotonic() - t)
            except Exception as exc:  # noqa: BLE001
                asked[i] = (exc, time.monotonic() - t)

        pool = [threading.Thread(target=_ask, args=(i, kind, tg), daemon=True)
                for i, (kind, tg) in enumerate(candidates)]
        for t in pool:
            t.start()
        deadline = time.monotonic() + float(self.RESOLVE_BUDGET_S)
        for t in pool:
            t.join(timeout=max(0.0, deadline - time.monotonic()))
        valid: list[tuple[tuple[int, int], int, dict, bytes, str, dict]] = []
        for i, (kind, target) in enumerate(candidates):
            got, took = asked.get(i, (TimeoutError(target), float(self.RESOLVE_BUDGET_S)))
            if isinstance(got, Exception):
                attempts.append({"kind": kind, "target": target, "ok": False, "s": round(took, 3),
                                 "why": f"no answer: {type(got).__name__}"})
                continue
            for where, raw in got:
                entry = {"kind": kind, "target": where, "ok": False, "s": round(took, 3)}
                attempts.append(entry)
                try:
                    payload = verify_record(raw, self.run_object, now_ms=self._clock_ms(), held=held)
                except DynError as exc:
                    entry["why"] = f"refused: {exc}"[:200]
                    continue
                entry["order"] = list(order_key(payload))
                valid.append((order_key(payload), -i, payload, bytes(raw), f"{kind}:{where}", entry))
        valid.sort(key=lambda v: (v[0], v[1]), reverse=True)
        fallback: Resolved | None = None
        probed: dict[bytes, bool] = {}
        for _order, _i, payload, raw, source, entry in valid:
            reachable = True
            if self._probe is not None:
                if raw not in probed:
                    probed[raw] = any(self._probe(ep) for r in relays_of(payload) for ep in r["bulk"])
                reachable = probed[raw]
            if not reachable:
                entry["why"] = "valid, but no relay it names answers"
                if fallback is None:
                    fallback = Resolved(payload, raw, source, False, attempts)
                continue
            entry["ok"] = True
            for _o, _j, _p, _r, _s, other in valid:
                if other is not entry and "why" not in other and not other["ok"]:
                    other["why"] = "valid, not the newest"
            self._store(raw)
            return Resolved(payload, raw, source, True, attempts)
        return fallback

    def _store(self, raw: bytes) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.cache_dir / (CACHE_FILE + ".tmp")
        tmp.write_bytes(raw)
        os.replace(tmp, self.cache_dir / CACHE_FILE)


def learner_bootstraps_if_sealed(trust_dir: Path | str, volume: Path | str, bootstrap: str,
                                 fallbacks: Sequence[str] = (), *, log: Callable[[str], None] | None = None,
                                 resolver_kwargs: Mapping | None = None,
                                 report: dict | None = None) -> tuple[str, list[str]]:
    """What a learner's supervisor calls each time it starts, before it starts its sidecar.

    Returns ``(bootstrap, fallbacks)``: unchanged when the run does not seal the key or when
    nothing newer could be found; otherwise the discovery addresses of the relays in the newest
    quorum-signed record first (those whose port answers before the others), then the addresses
    the learner was given at onboarding. Files read: ``<trust_dir>/run-object.cbor`` (signed, kept
    from onboarding), ``<trust_dir>/bootstrap-bundle.json`` (relay addresses and well-known
    locations from onboarding), ``<volume>/bootstrap-record.cbor`` (the record it last accepted).
    """
    original = (str(bootstrap), [str(x) for x in fallbacks])
    say = log or (lambda _m: None)
    try:
        from mesh.wire import envelope
        body = envelope.open_envelope((Path(trust_dir) / "run-object.cbor").read_bytes())["body"]
        ro = cbor.decode(body) if isinstance(body, (bytes, bytearray)) else dict(body)
    except Exception:
        return original
    if not gate(ro):
        return original
    bundle: dict = {}
    bpath = Path(trust_dir) / BUNDLE_FILE
    if bpath.is_file():
        try:
            bundle = json.loads(bpath.read_text(encoding="utf-8"))
        except Exception:
            bundle = {}
    try:
        resolver = Resolver(ro, cache_dir=volume, bundle=bundle, **dict(resolver_kwargs or {}))
        got = resolver.resolve()
        if got is None:
            held = resolver.held()           # nothing new anywhere: the relays it last knew are still worth a try
            if held is not None:
                got = Resolved(held, b"", "cache", False, [])
    except Exception as exc:  # noqa: BLE001 - never worse than the addresses the learner already has
        say(f"bootstrap record: resolver failed ({type(exc).__name__}: {exc}); using the addresses on file")
        return original
    if got is None:
        say("bootstrap record: no valid record from any known relay or location; using the addresses on file")
        return original
    found = [d for r in got.relays for d in r["discovery"]]
    # Which of the record's relays answer NOW: a relay that returns a record that verifies (a port
    # that merely accepts a connection proves nothing). Asked in parallel, a few seconds in all.
    answering: list[str] = []

    def _ask(relay: dict) -> None:
        for ep in relay["bulk"]:
            try:
                # a relay counts as answering when what it serves is current: not expired, and not
                # older than the record just resolved (a retired relay keeps serving its last one)
                verify_record(resolver._fetch_relay(ep), ro, held=got.payload)
            except Exception:  # noqa: BLE001
                continue
            answering.append(relay["peer_id_hex"])
            return

    askers = [threading.Thread(target=_ask, args=(r,), daemon=True) for r in got.relays[:MAX_RELAYS]]
    for t in askers:
        t.start()
    for t in askers:
        t.join(timeout=8.0)
    alive = set(answering)
    live = [d for r in got.relays if r["peer_id_hex"] in alive for d in r["discovery"]]
    ordered = list(dict.fromkeys(live + found + [original[0]] + original[1]))
    say(f"bootstrap record: order {list(order_key(got.payload))} from {got.source}; {len(got.relays)} relays, {len(alive)} answering")
    if report is not None:
        report.update({"source": got.source, "order": list(order_key(got.payload)), "reachable": bool(got.reachable),
                       "attempts": list(got.attempts), "relays": got.relays,
                       "relays_answering": [ep for r in got.relays if r["peer_id_hex"] in alive for ep in r["bulk"]]})
    return ordered[0], ordered[1:]


class CacheRefresher(threading.Thread):
    """While a learner runs, keep the record it would start from next time as new as the fleet's:
    every ``period_s`` ask the relays it knows (then its locations) and store a newer valid record.
    Outbound only; nothing is done with the answer except caching it."""

    def __init__(self, run_object: Mapping, *, trust_dir: Path | str, volume: Path | str, period_s: float,
                 resolver_kwargs: Mapping | None = None) -> None:
        super().__init__(name="bootstrap-cache-refresher", daemon=True)
        self.run_object, self.trust_dir, self.volume = dict(run_object), Path(trust_dir), Path(volume)
        self.period_s = float(period_s)
        self._kwargs = dict(resolver_kwargs or {})
        self._stop_ev = threading.Event()
        self.refreshed = 0
        self.last_order: tuple[int, int] | None = None

    def tick(self) -> bool:
        bundle: dict = {}
        bpath = self.trust_dir / BUNDLE_FILE
        if bpath.is_file():
            try:
                bundle = json.loads(bpath.read_text(encoding="utf-8"))
            except Exception:
                bundle = {}
        got = Resolver(self.run_object, cache_dir=self.volume, bundle=bundle, **self._kwargs).resolve()
        if got is None or not got.reachable:
            return False
        newer = self.last_order is None or order_key(got.payload) > self.last_order
        self.last_order = order_key(got.payload)
        self.refreshed += int(newer)
        return newer

    def run(self) -> None:
        while not self._stop_ev.wait(self.period_s):
            try:
                self.tick()
            except Exception:  # noqa: BLE001 - a refresh that fails changes nothing
                pass

    def stop(self) -> None:
        self._stop_ev.set()


def start_cache_refresher_if_sealed(trust_dir: Path | str, volume: Path | str) -> CacheRefresher | None:
    """The supervisor's second call, after it started: None (and no thread) without the sealed key."""
    try:
        from mesh.wire import envelope
        body = envelope.open_envelope((Path(trust_dir) / "run-object.cbor").read_bytes())["body"]
        ro = cbor.decode(body) if isinstance(body, (bytes, bytearray)) else dict(body)
    except Exception:
        return None
    pol = policy(ro)
    if pol is None:
        return None
    refresher = CacheRefresher(ro, trust_dir=trust_dir, volume=volume, period_s=float(pol["period_s"]))
    refresher.start()
    return refresher


def write_onboarding_bundle(trust_dir: Path | str, cluster_public: Mapping) -> bool:
    """Onboarding (``learner_join``): keep the well-known locations the operator published in the
    public parameters. Nothing is written when there are none."""
    locations = [str(x) for x in (cluster_public.get("bootstrap_locations") or []) if str(x).strip()]
    relays = [str(x) for x in (cluster_public.get("bootstrap_relays") or []) if str(x).strip()]
    for row in cluster_public.get("relays") or ():          # the kit's public parameters: one row per genesis relay
        if isinstance(row, Mapping) and row.get("public_ip") and row.get("backbone_port"):
            relays.append(f"{row['public_ip']}:{int(row['backbone_port'])}")
    relays = list(dict.fromkeys(relays))
    if not locations:
        return False
    doc = {"schema": "bootstrap-bundle:1", "run_id": str(cluster_public.get("run_id", "")),
           "relays": relays, "locations": locations}
    path = Path(trust_dir) / BUNDLE_FILE
    path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return True


def current_relays_from_store(store, run_object: Mapping | None) -> list[dict[str, Any]] | None:
    """For a trusted host that has the control store (relay, trunk home, owner host): the relays of
    the newest quorum record. None without the sealed key or before the first record."""
    if store is None or not gate(run_object):
        return None
    raw = assemble(store, run_object)
    if raw is None:
        return None
    return relays_of(verify_record(raw, run_object))


# ---------------------------------------------------------------------------------------------
# Operator command
# ---------------------------------------------------------------------------------------------
def _load_run_object(run_dir: Path) -> dict:
    from mesh.wire import envelope
    return S.RUN_OBJECTS.decode(envelope.open_envelope((Path(run_dir) / "run-object.cbor").read_bytes())["body"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="signed bootstrap record: publish it to a file, show it, resolve it")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("publish", "show", "bundle"):
        sp = sub.add_parser(name)
        sp.add_argument("--run-dir", required=True)
        sp.add_argument("--etcd-endpoints", required=True)
        if name == "publish":
            sp.add_argument("--out", action="append", required=True, help="file to write (repeat for several locations)")
            sp.add_argument("--base64", action="store_true")
            sp.add_argument("--dry-run", action="store_true")
        if name == "bundle":
            sp.add_argument("--out", required=True)
            sp.add_argument("--location", action="append", default=[])
    rs = sub.add_parser("resolve")
    rs.add_argument("--run-dir", required=True)
    rs.add_argument("--cache-dir", required=True)
    rs.add_argument("--bundle", default="")
    args = ap.parse_args(argv)
    ro = _load_run_object(Path(args.run_dir))
    # this command's own TLS clients (control store, locations, relays) are under the sealed pq_kex
    from mesh.runtime.backbone import tls as _btls
    _btls.adopt_sealed_pq_kex(ro)
    if not gate(ro):
        print("REFUSED: this run does not seal relay_tier_policy.signed_bootstrap", file=sys.stderr)
        return 2
    if args.cmd == "resolve":
        bundle = json.loads(Path(args.bundle).read_text(encoding="utf-8")) if args.bundle else {}
        got = Resolver(ro, cache_dir=args.cache_dir, bundle=bundle).resolve()
        print(json.dumps({"found": got is not None, "reachable": bool(got and got.reachable),
                          "source": got.source if got else "", "order": list(order_key(got.payload)) if got else [],
                          "relays": got.relays if got else [], "attempts": got.attempts if got else []}, indent=2))
        return 0 if got is not None and got.reachable else 1
    from mesh.control.client import EtcdControlStore
    store = EtcdControlStore([e.strip() for e in args.etcd_endpoints.split(",") if e.strip()])
    raw = assemble(store, ro)
    if raw is None:
        print("REFUSED: the control store holds no valid quorum-signed bootstrap record (are the validators signing?)",
              file=sys.stderr)
        return 3
    payload = verify_record(raw, ro)
    summary = {"order": list(order_key(payload)), "issued_unix_ms": payload["issued_unix_ms"],
               "expiry_unix_ms": payload["expiry_unix_ms"], "relays": relays_of(payload), "bytes": len(raw)}
    if args.cmd == "show":
        print(json.dumps(summary, indent=2))
        return 0
    if args.cmd == "bundle":
        Path(args.out).write_text(json.dumps(bundle_from_record(raw, ro, args.location), indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"written": args.out, **summary}, indent=2))
        return 0
    body = base64.b64encode(raw) if args.base64 else raw
    for out in args.out:
        if args.dry_run:
            continue
        tmp = Path(out).with_name(Path(out).name + ".tmp")
        tmp.write_bytes(body)
        os.replace(tmp, out)
    print(json.dumps({"dry_run": bool(args.dry_run), "written": [] if args.dry_run else list(args.out), **summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
