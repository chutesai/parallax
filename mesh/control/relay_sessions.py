"""Q relay-role session and T-48 probe seam.

Probe receipts are not an S1 wire type (C-RC2-14). X2/Y produce them. This
module defines the existing ``ProbeEvidence`` protocol, its fixture producer,
and the relay-auth / relay-session quorum values. Schema owns the versioned
eligibility source; a source-local reader never supplies a measurement producer.

The auth key is ``relay-auth/<peer_hex>`` and the session key is
``relay-sess/<peer_hex>``. Neither starts with ``sess``, ``auth``, or ``svc``,
so a lease is attached by choice (N-09 ``session_ttl``) rather than by the
unleased-key ban. Explicit v2 Registry effects pin both rows and their lease;
the retained v1 verifier remains a read-only bootstrap-era seam.
"""

from __future__ import annotations

import hashlib
import threading
from copy import copy
from typing import Protocol, runtime_checkable

from mesh.control import schema as S
from mesh.control.client import Put
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D


class CertifiedRelayRoles:
    """Register current RoleCerts from the accepted RelaySet/VoterList closure.

    Registration retains only the exact identity of a certificate, never its
    authorization result. Every lookup repeats chain, role, scope, receipt-time
    and current CRL checks. This is a key directory, not T-48 admission.
    """

    def __init__(self, sources):
        self.sources = sources
        self._registered = {}
        # One lock order for head, directory and TrustStore; no directory->head
        # inversion between registration and concurrent eligibility readers.
        self._lock = sources._lock

    def _verifier(self):
        trust = self.sources.trust
        local = copy(trust)
        for field in ("operators", "controls", "_peers", "_issued_serials"):
            setattr(local, field, dict(getattr(trust, field)))
        return local

    def _verify(self, accepted, peer, role, cid, handshake_peer_id, *, verifier=None):
        trust = self.sources.trust
        if handshake_peer_id != peer:
            raise DynError(D.CERT_INVALID, "certificate differs from authenticated peer")
        rows = [r for r in accepted.relay_set["entries"] if r["peer_id"] == peer]
        if len(rows) != 1:
            raise DynError(D.NOT_IN_RELAY_SET, "current relay eligibility is absent")
        record = rows[0]
        if role == "relay":
            allowed = {record["role_cert_cid"]}
        elif role == "control-member":
            # A candidate may register before promotion only when its cert is
            # already in the control-signed RelayRecord's certificate closure.
            members = accepted.voter_list["voters"] + accepted.voter_list["learners"]
            current = {m["role_cert_cid"] for m in members if m["peer_id"] == peer}
            allowed = current or set(record["certificates"])
        elif role == "head-signer":
            allowed = set(record["certificates"])
        else:
            raise DynError(D.REFUSED_ROLE, "unsupported relay service role")
        if cid not in allowed:
            raise DynError(D.CERT_INVALID, "certificate is outside current signed closure")
        raw = self.sources.blob(cid)
        hint = envelope.open_envelope(raw, max_size=8192)
        operators = []
        for op_cid in record["certificates"]:
            data = self.sources.blob(op_cid)
            body = envelope.open_envelope(data, max_size=8192)["_body"]
            if {"caps", "operator_id"} <= body.keys():
                verified = trust.verify_operator(data)
                if (verified.body["operator_id"] == record["operator_id"]
                        and ids.kid(verified.body["subject_pubkey"]) == hint["signer_key_id"]):
                    if trust.is_revoked(verified) is not False:
                        raise DynError(D.REVOKED)
                    operators.append(data)
        if len(operators) != 1:
            raise DynError(D.CERT_INVALID, "exact certified operator closure required")
        # A read may discover an issuer, but must not install it into the shared
        # TrustStore. Verify the complete chain in a private directory instead.
        local = self._verifier() if verifier is None else verifier
        local.add_operator(operators[0])
        verified, _ = local.verify_role_with_subject(raw, handshake_peer_id=peer, role=role)
        if verified.body["operator_id"] != record["operator_id"]:
            raise DynError(D.CERT_INVALID, "role operator differs from signed relay")
        return verified

    def register(self, peer, role, cid, *, handshake_peer_id):
        with self._lock:
            with self.sources.cut() as accepted:
                verified = self._verify(accepted, peer, role, cid, handshake_peer_id)
            self._registered[(peer, role)] = cid
            return verified

    def role_cert_live(self, cid, peer):
        """Q callback: definite refusal is False; retryable cut failure propagates.

        The callback neither retries nor replaces a workflow identity/deadline.
        Q's existing retry/ambiguity handling retains those original values.
        """
        with self._lock:
            if self._registered.get((peer, "control-member")) != cid:
                return False
            try:
                with self.sources.cut() as accepted:
                    self._verify(accepted, peer, "control-member", cid, peer)
                return True
            except DynError as exc:
                if exc.status in (D.RETRY_UNAVAILABLE, D.RETRY_NOT_LEADER, D.REFUSED_PREDECESSOR):
                    raise
                return False
            except (ValueError, KeyError, TypeError):
                return False


RELAY_AUTH = S.Schema(
    "relay-auth",
    (
        S.F("v", S.UINT),
        S.F("peer_id", S.PEER_ID),
        S.F("pubkey", S.BSTR, length=32),
        S.F("role", S.TSTR, choices=("relay",)),
        S.F("term", S.UINT),
        S.F("lease_id", S.TSTR),
    ),
)

RELAY_SESSION = S.Schema(
    "relay-session",
    (
        S.F("v", S.UINT),
        S.F("peer_id", S.PEER_ID),
        S.F("term", S.UINT),
        S.F("lease_id", S.TSTR),
    ),
)


@runtime_checkable
class ProbeEvidence(Protocol):
    """What an X2/Y probe producer must hand T-48. Not a signed S1 record."""

    def autonat(self) -> str:
        """``public``, ``private``, or ``unknown`` (B4.7)."""

    def witnesses(self) -> tuple:
        """Two relay peer ids, distinct from each other and from the candidate."""

    def receipts_cid(self) -> bytes:
        """CID of ``canonical_bytes``. Must equal RelayRecord.probe_receipts_cid."""

    def canonical_bytes(self) -> bytes:
        """Bytes Registry.admit hashes into the admission payload."""

    def endpoint_probes(self) -> tuple:
        """``(multiaddr, witness, ok, observed_unix_ms)`` for each bulk probe.

        B4.7 item 2: every advertised ``service=bulk`` endpoint, from two other
        relays. ``probe_accepts`` reads this tuple only to require that it equals
        the array inside ``canonical_bytes``. Freshness uses that array.
        """


# B4.7 item 1: an observation older than this is not fresh.
PROBE_FRESH_MS = 600_000


class FixtureProbe:
    """Test producer for ``ProbeEvidence``. Not an X2/Y witness implementation.

    ``FixtureProbe(candidate, witnesses)`` still constructs. Pass ``probes``
    when the relay record advertises bulk endpoints; ``probe_accepts`` compares
    those endpoints.
    """

    def __init__(self, candidate: bytes, witnesses, *, autonat: str = "public", probes=()):
        self._autonat = autonat
        self._witnesses = tuple(witnesses)
        self._probes = tuple(
            (bytes(addr), bytes(witness), bool(ok), int(observed))
            for addr, witness, ok, observed in probes
        )
        rows = cbor.sorted_iarray(
            [
                {
                    "multiaddr": addr,
                    "witness": witness,
                    "ok": ok,
                    "observed_unix_ms": observed,
                }
                for addr, witness, ok, observed in self._probes
            ],
            ("multiaddr", "witness"),
        )
        body = {
            "v": 1,
            "candidate": bytes(candidate),
            "autonat": autonat,
            "witnesses": cbor.sorted_set([bytes(w) for w in witnesses]),
            "endpoint_probes": rows,
        }
        self._bytes = cbor.encode(body)

    def autonat(self) -> str:
        return self._autonat

    def witnesses(self) -> tuple:
        return self._witnesses

    def receipts_cid(self) -> bytes:
        return ids.cid(self._bytes)

    def canonical_bytes(self) -> bytes:
        return self._bytes

    def endpoint_probes(self) -> tuple:
        return self._probes


def _bulk_probe_ok(record: dict, probes, *, now_ms) -> bool:
    """Every advertised bulk multiaddr has two fresh successful probes."""
    candidate = bytes(record["peer_id"])
    advertised = []
    for endpoint in record.get("public_endpoints") or []:
        if isinstance(endpoint, dict) and endpoint.get("service") == "bulk":
            advertised.append(bytes(endpoint["multiaddr"]))
    for addr in advertised:
        witnesses = []
        for item in probes:
            if len(item) != 4:
                return False
            got, witness, ok, observed = item
            if bytes(got) != addr or ok is not True:
                continue
            if not isinstance(observed, int) or isinstance(observed, bool):
                return False
            if now_ms is not None and (observed > int(now_ms) or int(now_ms) - observed > PROBE_FRESH_MS):
                return False
            witness = bytes(witness)
            if witness == candidate or witness in witnesses:
                continue
            witnesses.append(witness)
        if len(witnesses) < 2:
            return False
    return True


def _as_probes(raw):
    """Probe tuples. ``ok`` must be ``True`` and the timestamp a non-bool int.

    A string such as ``"false"`` is not coerced. ``None`` means some item lied.
    """
    try:
        items = list(raw or ())
    except TypeError:
        return None
    found = []
    for item in items:
        if isinstance(item, dict):
            try:
                addr = item["multiaddr"]
                witness = item["witness"]
                ok = item["ok"]
                observed = item["observed_unix_ms"]
            except KeyError:
                return None
        else:
            try:
                addr, witness, ok, observed = item
            except (TypeError, ValueError):
                return None
        if ok is not True:
            return None
        if isinstance(observed, bool) or not isinstance(observed, int):
            return None
        try:
            found.append((bytes(addr), bytes(witness), True, observed))
        except (TypeError, ValueError):
            return None
    return tuple(found)


def probe_accepts(record: dict, evidence: ProbeEvidence, now_ms=None) -> bool:
    """B4.7: public AutoNAT, two witnesses, and fresh bulk endpoint probes.

    Coverage and the 10-minute clock read the probes inside ``canonical_bytes``.
    ``endpoint_probes()`` must be that same set. ``admission_verifier`` does not
    apply the clock; ``Registry.admit`` has no ``now_ms`` argument (Q-R0-1).
    """
    try:
        if evidence.autonat() != "public":
            return False
        if evidence.receipts_cid() != record.get("probe_receipts_cid"):
            return False
        canonical_bytes = evidence.canonical_bytes()
        if ids.cid(canonical_bytes) != record.get("probe_receipts_cid"):
            return False
        witnesses = tuple(bytes(w) for w in evidence.witnesses())
        if len(witnesses) != 2 or len(set(witnesses)) != 2:
            return False
        if bytes(record["peer_id"]) in witnesses:
            return False
        body = cbor.decode(canonical_bytes)
        if bytes(body.get("candidate", b"")) != bytes(record["peer_id"]):
            return False
        canonical = _as_probes(body.get("endpoint_probes") or [])
        if canonical is None:
            return False
        if not _bulk_probe_ok(record, canonical, now_ms=now_ms):
            return False
        accessor = _as_probes(evidence.endpoint_probes())
        if accessor is None or set(accessor) != set(canonical):
            return False
        return True
    except (DynError, TypeError, ValueError):
        return False


def no_obligation_proof(peer: bytes) -> bytes:
    """Digest of an empty obligation set. ``Registry.gone`` compares this."""
    return hashlib.sha256(
        cbor.encode({"obligations": [], "peer_id": bytes(peer)})
    ).digest()


def install_relay_auth(store, partition, peer: bytes, pubkey: bytes, *, ttl_s: int, term: int = 1):
    """Install fixture authority and durable bootstrap closure; return the lease id.

    Retain the same identity-bound auth record without a lease, atomically with
    auth/session establishment. This history only closes A0-09 bootstrap; it
    never supplies current authorization after the session lease disappears.
    Source relays/0 must close every singleton election partition before its
    authority becomes live. Each closure write stays partition-local; a failed
    destination write leaves source auth/session uninstalled.
    """
    if ttl_s < 1:
        raise ValueError("relay session ttl must be positive")
    lease_id, _granted = store.lease_grant(int(ttl_s))
    lease_text = str(lease_id)
    auth = RELAY_AUTH.encode(
        {
            "v": 1,
            "peer_id": bytes(peer),
            "pubkey": bytes(pubkey),
            "role": "relay",
            "term": term,
            "lease_id": lease_text,
        }
    )
    sess = RELAY_SESSION.encode(
        {"v": 1, "peer_id": bytes(peer), "term": term, "lease_id": lease_text}
    )
    if partition == S.Partition(partition.run_id, "relays"):
        for domain in S.DOMAINS:
            if domain != "relays":
                destination = S.Partition(partition.run_id, domain)
                store.txn([], [Put(destination.key(S.rest("relay-bootstrap-closed", peer)), auth)])
    store.txn(
        [],
        [
            Put(partition.key(S.rest("relay-auth", peer)), auth, lease_id),
            Put(partition.key(S.rest("relay-sess", peer)), sess, lease_id),
            Put(partition.key(S.rest("relay-bootstrap-closed", peer)), auth),
        ],
    )
    return lease_id


def admission_verifier(store, partition, identity_ok):
    """Closure Registry.admit requires. Fail closed. No default identity."""

    if not callable(identity_ok):
        raise ValueError("identity_ok is required")

    def verify(record, evidence, policy) -> bool:
        try:
            if not isinstance(evidence, (bytes, bytearray)):
                return False
            if not isinstance(policy, dict):
                return False
            # The v2 policy is a closed, independently versioned record. Never
            # infer its allowlist from a legacy key or accept mixed versions.
            if "operator_ids" in policy:
                operators = S.RELAY_OPERATOR_POLICY.validate(policy)["operator_ids"]
            else:
                if type(policy.get("v", 1)) is not int or policy.get("v", 1) != 1:
                    return False
                operators = policy.get("operators") or []
            if not isinstance(operators, list) or any(type(op) is not str for op in operators):
                return False
            if record.get("operator_id") not in operators:
                return False
            if record.get("status") != "active" or "probe_receipts_cid" not in record:
                return False
            if ids.cid(bytes(evidence)) != record["probe_receipts_cid"]:
                return False
            body = cbor.decode(bytes(evidence))
            if body.get("autonat") != "public":
                return False
            witnesses = body.get("witnesses") or []
            if len(witnesses) != 2 or len(set(bytes(w) for w in witnesses)) != 2:
                return False
            if bytes(record["peer_id"]) in {bytes(w) for w in witnesses}:
                return False
            if bytes(body.get("candidate", b"")) != bytes(record["peer_id"]):
                return False
            probes = _as_probes(body.get("endpoint_probes") or [])
            # now_ms stays None: admit's verifier has no clock argument (Q-R0-1).
            # ``ok`` is not coerced. The string ``"false"`` fails ``_as_probes``.
            if probes is None or not _bulk_probe_ok(record, probes, now_ms=None):
                return False
            floor = policy.get("min_capacity_slots", 1)
            if not isinstance(floor, int) or record.get("capacity_slots", 0) < floor:
                return False
            if identity_ok(record) is not True:
                return False
            row, _ = store.get(partition.key(S.rest("relay-auth", record["peer_id"])))
            if row is None:
                return False
            auth = RELAY_AUTH.decode(row.value)
            if auth["peer_id"] != record["peer_id"] or auth["role"] != "relay":
                return False
            if row.lease <= 0:
                return False
            return True
        except DynError as exc:
            if exc.status in (D.RETRY_UNAVAILABLE, D.RETRY_NOT_LEADER, D.REFUSED_PREDECESSOR):
                raise
            return False
        except (TypeError, ValueError, KeyError):
            return False

    return verify


__all__ = [
    "CertifiedRelayRoles",
    "FixtureProbe",
    "ProbeEvidence",
    "RELAY_AUTH",
    "RELAY_SESSION",
    "admission_verifier",
    "install_relay_auth",
    "no_obligation_proof",
    "PROBE_FRESH_MS",
    "probe_accepts",
]
