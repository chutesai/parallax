"""Multi-source first contact (T6). Pure: no sockets and no routing table.

[RULING-PENDING T-8] Operator-run seed nodes only. This module has no public-DHT
bootstrap. D8 stays off unless a caller passes an explicit true.

``bootstrap-source`` is the shared B1.4 name (64 KiB envelope cap, image-root
signer). ``sign_source_doc`` and ``validate_source_doc`` call only
``envelope.sign`` / ``envelope.verify``. A missing name is ``RECORD_REJECTED``.
There is no second envelope and no draft-domain verifier. An unsigned,
wrong-key, or unverified source fails closed.

The process dial, sidecar argv, and offline root signature are mounted by
nativefix, relayfix2, and artifactfix. This module plans the order, persists
the certified cache, and checks a returned signature. It does not dial.

A certified file keeps a per-peer sequence floor for every verified row. Omitted,
expired, revoked, and evicted peers stay in that floor as ``"floor": true`` rows.
Those rows are not dialed. Submitted rows are sequence-checked before the bound
evicts any of them. T-7 bounds and T-8 (no public DHT) are needs-seal drafts.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, replace
from pathlib import Path

from nacl.signing import SigningKey

from mesh.wire import cbor, envelope
from mesh.wire.ids import cid, is_cid, kid, peer_id, pubkey_from_peer_id
from mesh.wire.status import DynError, DynStatus

# [RULING-PENDING T-7] Draft cache bound. The AT matrix uses k in {1, 2, 4, 8}.
BOOTSTRAP_CACHE_BOUND = 32
# [RULING-PENDING T-7] Draft cap on sources in one signed document.
SOURCE_LIST_MAX = 32
# [RULING-PENDING T-7] B7 draft: a source document lives at most 24 h.
DOC_LIFETIME_MS = 24 * 60 * 60 * 1000
MAX_SKEW_MS = 5000
SOURCE_RECORD = "bootstrap-source"
# B4.5 T_bootstrap. One budget for the whole attempt. Not extended per source.
DEFAULT_DEADLINE_MS = 60_000
_CACHE_FILE_MAX = 1024 * 1024
_DOC_FIELDS = ("v", "seq", "time_unix_ms", "expiry_unix_ms", "run_id", "sources")
_SOURCE_FIELDS = ("ordinal", "peer_id", "multiaddr", "operator_id", "role")
_PIN = bytes((0xA5, 0x03, 0x26))

# [DECISION] T6-RATE: AT-17 socket budget applied to the D8 responder is the
# B4.8 RPC cap. A hit at time t counts while now - t < 1000. Over budget is
# RATE_LIMITED (B6.3 code 30). B4.5 has no rate-limit row.
WINDOW_MS = 1000
PER_PEER = 4
TOTAL = 32

# [DECISION] T6-SOCKET: non_loopback_socket stays false. listens is the
# permission bit for the X2 wiring window. This module binds nothing.


@dataclass(frozen=True)
class BootstrapCode:
    """B4.5 planner code. These numbers are not the B6.3 DynStatus table.

    Document checks use DynStatus. Planner steps use this type. CERT_INVALID
    here is 13. DynStatus.CERT_INVALID is 21.
    """

    code: int
    name: str


OK = BootstrapCode(0, "OK")
UNREACHABLE = BootstrapCode(10, "UNREACHABLE")
B45_CERT_INVALID = BootstrapCode(13, "CERT_INVALID")
ROLE_REFUSED = BootstrapCode(15, "ROLE_REFUSED")
DIVERSITY_UNMET = BootstrapCode(20, "DIVERSITY_UNMET")
TIMEOUT = BootstrapCode(22, "TIMEOUT")
D8_DISABLED = BootstrapCode(23, "D8_DISABLED")
# B4.5: anything that does not fit the closed enum is INTERNAL.
INTERNAL = BootstrapCode(24, "INTERNAL")
# B6.3. Responder replies use this, not B4.5 ROLE_REFUSED (15) or D8_DISABLED (23).
ROLE_DENIED = 22


class BootstrapError(Exception):
    """One B4.5 planner status. Not a DynStatus."""

    def __init__(self, code: BootstrapCode):
        self.code = code
        super().__init__(code.name)


@dataclass(frozen=True)
class ProvisionalIdentity:
    """B2.4.3 result. Present only after the trust-store seam accepts the chain."""

    peer_id: bytes
    role: str


@dataclass
class Source:
    ordinal: int
    peer_id: bytes
    multiaddr: bytes
    operator_id: str
    role: str
    # Document rows are pinned by the source signature and carry no cert CIDs.
    # B4.5.1 step 4 is the certificate gate. This flag is not that gate.
    pinned_signed: bool = True
    cert_cids: tuple[bytes, ...] = ()
    expiry_unix_ms: int = (1 << 64) - 1
    revoked: bool = False
    failed: bool = False


@dataclass
class CacheEntry:
    peer_id: bytes
    envelope: bytes
    cert_cids: tuple[bytes, ...]
    seq: int
    expiry_unix_ms: int
    role: str
    operator_id: str
    multiaddr: bytes
    revoked: bool = False


class PeerCache:
    """Certified peer-record cache. The dial address is the signed multiaddr."""

    def __init__(self, bound: int = BOOTSTRAP_CACHE_BOUND) -> None:
        self._bound = min(BOOTSTRAP_CACHE_BOUND, max(1, bound))
        self._rows: list[CacheEntry] = []

    @property
    def bound(self) -> int:
        return self._bound

    def __len__(self) -> int:
        return len(self._rows)

    def entries(self) -> tuple[CacheEntry, ...]:
        return tuple(self._rows)

    def admit(
        self,
        peer: bytes,
        raw: bytes,
        now: int,
        revoked_cids: set[bytes] | frozenset[bytes] = frozenset(),
        operator_id: str = "",
        expected_role: str | None = None,
    ) -> None:
        """Store one signature-checked peer record. Never grows past the bound.

        Already-expired or already-revoked records are refused and not stored.
        ``expected_role``, when set, must equal the role inside the signed
        record. A sidecar claim of relay does not promote a rendezvous row,
        and an operator or image-root certificate is not a peer record.
        """
        try:
            entry = _checked_entry(peer, raw, now, revoked_cids, operator_id)
            if expected_role is not None and entry.role != expected_role:
                raise DynError(DynStatus.CERT_INVALID, "role")
        except DynError as exc:
            if exc.status in (DynStatus.SEQ_REGRESSION, DynStatus.REFUSED_STATE):
                raise
            raise DynError(DynStatus.CERT_INVALID, exc.status.name) from None
        for idx, old in enumerate(self._rows):
            if old.peer_id == entry.peer_id:
                _sequence(entry.seq, raw, (old.seq, old.envelope))
                self._rows[idx] = entry
                return
        if len(self._rows) == self._bound:
            victim = min(range(len(self._rows)), key=lambda i: (self._rows[i].expiry_unix_ms, self._rows[i].peer_id))
            if entry.expiry_unix_ms <= self._rows[victim].expiry_unix_ms:
                raise DynError(DynStatus.SIZE_LIMIT, "bootstrap cache bound")
            del self._rows[victim]
        self._rows.append(entry)
        self._rows.sort(key=lambda row: row.peer_id)
        if len(self._rows) > self._bound:
            raise DynError(DynStatus.SIZE_LIMIT, "bootstrap cache grew past its bound")

    def mark_revoked_cids(self, cids: set[bytes] | frozenset[bytes]) -> None:
        for row in self._rows:
            if any(c in cids for c in row.cert_cids):
                row.revoked = True

    def dialable(self, now: int) -> tuple[CacheEntry, ...]:
        """Certified, unexpired, unrevoked rows, in ascending peer-id order."""
        return tuple(
            row for row in self._rows
            if not row.revoked and not _expired(row.expiry_unix_ms, now) and row.cert_cids
        )

    def load_peerstore_json(
        self,
        text: str,
        now: int,
        revoked_cids: set[bytes] | frozenset[bytes] = frozenset(),
    ) -> int:
        """Read an X2 ``peerstore.json``. ``addrs_hex`` is ignored.

        [DECISION] T6-ADDR: the dial address is the signed multiaddr inside the
        envelope. A substituted address in the JSON is not dialed.
        """
        rows = _parse_peerstore(text)
        # Validate every row before mutating. A later bad row must not leave
        # earlier rows admitted.
        scratch = PeerCache(self._bound)
        scratch._rows = [replace(row) for row in self._rows]
        for peer, raw, operator_id, role in rows:
            scratch.admit(peer, raw, now, revoked_cids, operator_id, role)
        self._rows = scratch._rows
        return len(rows)

    def certified_snapshot(self, now: int) -> str:
        """Canonical JSON of currently dialable rows. Revoked rows are absent.

        The role and operator id are copies of the signed record. They are
        checked again on load and never grant a role the record does not name.
        """
        rows = []
        for row in self.dialable(now):
            rows.append({
                "envelope_hex": row.envelope.hex(),
                "operator_id": row.operator_id,
                "peer_id_hex": row.peer_id.hex(),
                "role": row.role,
            })
        return json.dumps(rows, separators=(",", ":"), sort_keys=True)


@dataclass(frozen=True)
class VerifiedSourceDoc:
    seq: int
    run_id: str
    expiry_unix_ms: int
    envelope: bytes
    sources: tuple[Source, ...]


@dataclass(frozen=True)
class DocCheck:
    root: bytes
    now: int
    stored: tuple[int, bytes] | None = None
    expected_run: str | None = None


def sign_source_doc(body: dict, seed: bytes) -> bytes:
    """Sign a bootstrap-source body with the wire envelope only.

    A name absent from ``SIGNED_RECORDS`` is ``RECORD_REJECTED``. No second signer.
    """
    if len(seed) != 32:
        raise DynError(DynStatus.CERT_INVALID, "seed")
    cap = envelope.envelope_limit(SOURCE_RECORD)
    try:
        return envelope.sign(SOURCE_RECORD, body, seed, max_size=cap)
    except ValueError as exc:
        raise DynError(DynStatus.RECORD_REJECTED, "B1.4") from exc


def validate_source_doc(data: bytes, check: DocCheck) -> VerifiedSourceDoc:
    """[DECISION] T6-DOC-STATUS: one status.

    Authenticity, schema, lifetime, and an unpinned source collapse to
    CERT_INVALID (21). A lower sequence is SEQ_REGRESSION (14), the wire code
    for the BAD_SEQUENCE class. A mismatched expected run is WRONG_RUN after
    the signature check.
    """
    try:
        if len(check.root) != 32:
            raise DynError(DynStatus.CERT_INVALID, "root")
        cap = envelope.envelope_limit(SOURCE_RECORD)
        try:
            verified = envelope.verify(
                SOURCE_RECORD, bytes(data), check.root, max_size=cap
            )
        except ValueError as exc:
            raise DynError(DynStatus.RECORD_REJECTED, "B1.4") from exc
        if verified.signer_pubkey != bytes(check.root):
            raise DynError(DynStatus.CERT_INVALID, "image root")
        body = verified.body
        _schema_doc(body)
        seq = _uint(body, "seq")
        run = _text(body, "run_id")
        if not _hex32(run):
            raise DynError(DynStatus.CERT_INVALID, "run_id")
        if check.expected_run is not None and check.expected_run != run:
            raise DynError(DynStatus.WRONG_RUN, "run_id")
        time_ms = _uint(body, "time_unix_ms")
        expiry = _uint(body, "expiry_unix_ms")
        if expiry < time_ms or expiry - time_ms > DOC_LIFETIME_MS:
            raise DynError(DynStatus.CERT_INVALID, "lifetime")
        if time_ms > check.now + MAX_SKEW_MS or _expired(expiry, check.now):
            raise DynError(DynStatus.CERT_INVALID, "lifetime")
        _sequence(seq, bytes(data), check.stored)
        sources = [replace(s, expiry_unix_ms=expiry) for s in _parse_sources(body.get("sources"))]
    except DynError as exc:
        if exc.status in (
            DynStatus.SEQ_REGRESSION,
            DynStatus.WRONG_RUN,
            DynStatus.RECORD_REJECTED,
            DynStatus.SIZE_LIMIT,
        ):
            raise
        raise DynError(DynStatus.CERT_INVALID, exc.status.name) from None
    return VerifiedSourceDoc(seq, run, expiry, bytes(data), tuple(sources))


def source_body(seq: int, now: int, run_id: str, sources: list[Source] | tuple[Source, ...]) -> dict:
    """Body helper. Sources must already be in ordinal order. Expiry is now + 60 s."""
    return {
        "v": 1,
        "seq": seq,
        "time_unix_ms": now,
        "expiry_unix_ms": now + 60_000,
        "run_id": run_id,
        "sources": [
            {
                "ordinal": s.ordinal,
                "peer_id": s.peer_id,
                "multiaddr": s.multiaddr,
                "operator_id": s.operator_id,
                "role": s.role,
            }
            for s in sources
        ],
    }


def pinned(multiaddr: bytes, peer: bytes) -> bool:
    """True when the multiaddr ends in the ``/p2p/<PeerId>`` identity-hash component."""
    if len(peer) != 38 or len(multiaddr) < len(peer) + 3:
        return False
    tail = multiaddr[-(len(peer) + 3):]
    return tail[:3] == _PIN and tail[3:] == peer


def node_peer_id(seed: bytes) -> bytes:
    if len(seed) != 32:
        raise DynError(DynStatus.CERT_INVALID, "seed")
    return peer_id(bytes(SigningKey(seed).verify_key))


def ordered_sources(doc: VerifiedSourceDoc | None, cache: PeerCache, now: int) -> tuple[Source, ...]:
    """Document order wins. With no document, dial the cache in peer-id order."""
    if doc is not None:
        return tuple(replace(s) for s in doc.sources)
    return tuple(
        Source(
            ordinal=i,
            peer_id=row.peer_id,
            multiaddr=row.multiaddr,
            operator_id=row.operator_id,
            role=row.role,
            pinned_signed=True,
            cert_cids=row.cert_cids,
            expiry_unix_ms=row.expiry_unix_ms,
        )
        for i, row in enumerate(cache.dialable(now))
    )


def _role_name(trust, operator_certificate: bytes, role_certificate: bytes) -> str | None:
    """Role text on certificates the seam already had to accept.

    ``verify_provisional_identity`` does not return the role. This is the same
    gap as Rust ``peek_role``. Ask T6-X1-ROLE (``certificates.py:291``).
    """
    try:
        operator = envelope.verify("operator-cert", bytes(operator_certificate), trust.roots.get)
        role = envelope.verify("role-cert", bytes(role_certificate), operator.body["subject_pubkey"])
    except (DynError, ValueError, KeyError, AttributeError):
        return None
    name = role.body.get("role")
    return name if isinstance(name, str) else None


def _provisional_refusal(exc: DynError, trust, operator_certificate: bytes, role_certificate: bytes, d8: bool) -> BootstrapCode:
    """Map a B6.3 seam error onto one B4.5 planner code."""
    if exc.status != DynStatus.ROLE_DENIED:
        return B45_CERT_INVALID
    role = _role_name(trust, operator_certificate, role_certificate)
    if role == "rendezvous" and not d8:
        return D8_DISABLED
    if role is None:
        return B45_CERT_INVALID
    return ROLE_REFUSED


class FirstContact:
    """B4.5.1 planner. Adoption is step 7. Route insertion is step 8.

    Nothing is adopted or inserted before step 7. Step 4 requires a stored
    ``provisional`` result for the selected cursor. An earlier refusal does not
    block a later live relay. The deadline is the original budget and is not
    extended per source.
    """

    def __init__(self, sources: list[Source] | tuple[Source, ...], deadline_ms: int, start_ms: int, d8: bool) -> None:
        self.sources = [replace(s) for s in sources]
        self.phase = 0
        self.adopted = False
        self.routes_inserted = 0
        self.dials: list[bytes] = []
        self._provisional_for: tuple[int, ProvisionalIdentity] | None = None
        self.deadline_ms = deadline_ms
        self.start_ms = start_ms
        self.d8 = d8
        self._served: set[str] = set()
        self.relay_ops = 0
        self.failure: BootstrapCode | None = None
        self.cursor = 0
        self._dial_cursor: int | None = None
        self.trace: list[int] = []

    @classmethod
    def from_cache(cls, cache: PeerCache, now: int, deadline_ms: int, start_ms: int, d8: bool) -> FirstContact:
        return cls(list(ordered_sources(None, cache, now)), deadline_ms, start_ms, d8)

    @classmethod
    def from_plan(cls, plan: DialPlan, d8: bool) -> FirstContact:
        """Dial ``plan`` inside its original deadline. The budget is not extended."""
        return cls(list(plan.sources), plan.deadline_ms, plan.start_ms, d8)

    def may_insert_route(self) -> bool:
        """True only after step 7 adopted a provisional relay (or D8 rendezvous).

        Image-root and operator certificates do not authorize a route.
        """
        stored = self._provisional_for
        if not self.adopted or self.phase < 7 or stored is None or stored[0] != self.cursor:
            return False
        return grants_relay_authority(stored[1].role, self.d8)

    def set_relay_operators(self, n: int) -> None:
        self.relay_ops = n

    def note_served_operator(self, operator_id: str) -> None:
        if operator_id:
            self._served.add(operator_id)

    def select(self, now: int) -> Source:
        """Next pinned source. Unpinned, expired, and revoked rows are not dialed."""
        self._ensure_time(now)
        while self.cursor < len(self.sources):
            source = self.sources[self.cursor]
            if source.failed or not source.pinned_signed or source.revoked or _expired(source.expiry_unix_ms, now):
                self.cursor += 1
                continue
            self._dial_cursor = self.cursor
            self.dials.append(source.peer_id)
            return source
        raise BootstrapError(self._finish_empty())

    def fail_dial(self, now: int, code: BootstrapCode) -> None:
        del now
        if self.cursor < len(self.sources):
            self.sources[self.cursor].failed = True
            self.cursor += 1
        # The next source starts at step 1. A carried phase would skip its gate.
        self.phase = 0
        self.adopted = False
        self._provisional_for = None
        self._note(code)

    def advance(self, now: int) -> int:
        self._ensure_time(now)
        live = None
        if self.cursor < len(self.sources) and not self.sources[self.cursor].failed:
            live = self.sources[self.cursor]
        dialed = live is not None and self._dial_cursor == self.cursor
        if not dialed:
            self.adopted = False
            raise BootstrapError(self.failure or UNREACHABLE)
        nxt = self.phase + 1
        if nxt > 8:
            raise BootstrapError(self.failure or B45_CERT_INVALID)
        if nxt == 4:
            source = self.sources[self.cursor]
            stored = self._provisional_for
            stored_ok = (
                stored is not None
                and stored[0] == self.cursor
                and stored[1].peer_id == source.peer_id
            )
            if not stored_ok:
                # B2.4.3 did not succeed for this cursor. Do not read Source.role.
                self._note(B45_CERT_INVALID)
                source.failed = True
                self.cursor += 1
                self.phase = 0
                self.adopted = False
                self._provisional_for = None
                raise BootstrapError(B45_CERT_INVALID)
        if nxt == 6:
            code = self._diversity_gate()
            if code is not None:
                self._note(code)
                self.adopted = False
                self.routes_inserted = 0
                raise BootstrapError(code)
        if nxt == 7:
            self.failure = None
            self.adopted = True
        if nxt == 8:
            if not self.adopted or self.phase != 7:
                # An order violation is not a role failure. B4.5 INTERNAL (24).
                self.routes_inserted = 0
                self.adopted = False
                raise BootstrapError(INTERNAL)
            stored = self._provisional_for
            role = stored[1].role if stored is not None and stored[0] == self.cursor else ""
            if not grants_relay_authority(role, self.d8):
                self.routes_inserted = 0
                self.adopted = False
                self._note(ROLE_REFUSED)
                raise BootstrapError(ROLE_REFUSED)
            self.routes_inserted += 1
        self.phase = nxt
        self.trace.append(nxt)
        return nxt

    def provisional(
        self,
        trust,
        peer_record: bytes,
        role_certificate: bytes,
        operator_certificate: bytes,
        *,
        node_pubkey: bytes,
        handshake_peer_id: bytes,
        peer_schema_validator,
    ) -> ProvisionalIdentity:
        """B2.4.3 for the selected cursor, via ``TrustStore.verify_provisional_identity``.

        A caller-supplied peer id is not a result. The identity is stored only
        when that seam accepts the chain, the role is relay (or rendezvous with
        D8 on), and the peer id is the source ``select`` just chose. The seam
        returns the authenticated role and certificate; those exact bytes
        remain bound to this selected source.
        """
        if self._dial_cursor != self.cursor or self.cursor >= len(self.sources):
            self._note(B45_CERT_INVALID)
            raise BootstrapError(B45_CERT_INVALID)
        selected = self.sources[self.cursor].peer_id
        try:
            verified = trust.verify_provisional_identity(
                bytes(peer_record),
                bytes(role_certificate),
                bytes(operator_certificate),
                node_pubkey=bytes(node_pubkey),
                handshake_peer_id=bytes(handshake_peer_id),
                peer_schema_validator=peer_schema_validator,
            )
        except DynError as exc:
            code = _provisional_refusal(
                exc, trust, operator_certificate, role_certificate, self.d8
            )
            self._note(code)
            raise BootstrapError(code) from None
        except (AttributeError, TypeError, ValueError):
            self._note(B45_CERT_INVALID)
            raise BootstrapError(B45_CERT_INVALID) from None
        role = verified.role
        if verified.role_certificate.envelope_bytes != bytes(role_certificate):
            self._note(B45_CERT_INVALID)
            raise BootstrapError(B45_CERT_INVALID)
        if role == "rendezvous" and not self.d8:
            self._note(D8_DISABLED)
            raise BootstrapError(D8_DISABLED)
        if role != "relay" and not (role == "rendezvous" and self.d8):
            code = ROLE_REFUSED if role is not None else B45_CERT_INVALID
            self._note(code)
            raise BootstrapError(code)
        body = verified.body
        if body.get("peer_id") != selected or bytes(handshake_peer_id) != selected:
            # The chain is for a different peer than the source select chose.
            self._note(B45_CERT_INVALID)
            raise BootstrapError(B45_CERT_INVALID)
        roles = body.get("roles")
        cids = body.get("role_cert_cids")
        role_cid = cid(bytes(role_certificate))
        if not (
            isinstance(roles, list)
            and role in roles
            and isinstance(cids, list)
            and role_cid in cids
        ):
            self._note(ROLE_REFUSED)
            raise BootstrapError(ROLE_REFUSED)
        identity = ProvisionalIdentity(bytes(selected), role)
        self._provisional_for = (self.cursor, identity)
        return identity

    def _diversity_gate(self) -> BootstrapCode | None:
        """Same threshold as check_diversity: two operators require two servers."""
        need = 2 if self.relay_ops >= 2 else 1
        if self.relay_ops == 0 or len(self._served) < need:
            return DIVERSITY_UNMET
        return None

    def _ensure_time(self, now: int) -> None:
        elapsed = now - self.start_ms if now >= self.start_ms else 0
        if elapsed > self.deadline_ms:
            self._note(TIMEOUT)
            self.adopted = False
            raise BootstrapError(self.failure or TIMEOUT)

    def _note(self, code: BootstrapCode) -> None:
        if code == OK:
            return
        if self.failure is None or _precedence(code) < _precedence(self.failure):
            self.failure = code

    def _finish_empty(self) -> BootstrapCode:
        if (
            not self.dials
            and self.sources
            and all(s.role == "rendezvous" for s in self.sources)
            and not self.d8
        ):
            self._note(D8_DISABLED)
        return self.failure or UNREACHABLE


def rendezvous_only_status(d8_enabled: bool) -> BootstrapCode:
    """Joiner side: a bootstrap that offers only a rendezvous cert."""
    return OK if d8_enabled else D8_DISABLED


@dataclass
class ServeOutcome:
    """One B6.3 code. ``detail`` is ``D8_DISABLED`` or the refused kind."""

    served: bool
    code: int
    name: str
    detail: str = ""


class ServeKind:
    IDENTIFY = "identify"
    PEER_RECORD = "peer-record"
    BOOTSTRAP = "bootstrap"
    KAD = "kad"
    TRAINING = "training"
    TRUNK = "trunk"
    MAILBOX = "mailbox"
    CORPUS = "corpus"
    OTHER = "other"


class RendezvousResponder:
    """D8 responder planner. Default off.

    Serves Identify, peer records the caller's resolver accepts, and bootstrap
    bundles this node assembled (keyed by CID). [RULING-PENDING T-8] Kad,
    training, trunk, mailbox, and corpus are refused.
    """

    def __init__(self, enabled: bool) -> None:
        self._enabled = enabled
        self._verified: set[bytes] = set()
        self._bundles: set[bytes] = set()
        self._hits: list[tuple[int, bytes]] = []

    @classmethod
    def from_run_flag(cls, flag: bool | None) -> RendezvousResponder:
        """None and False stay off. Only an explicit true opens the responder.

        The trust-store resolver is supplied per record, not stored here.
        """
        return cls(flag is True)

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def listens(self) -> bool:
        return self._enabled

    @property
    def non_loopback_socket(self) -> bool:
        return False

    def served_in_window(self) -> int:
        """Hits that survived the last ``serve`` retain. The window is 1000 ms."""
        return len(self._hits)

    def note_verified_record(self, raw: bytes, resolver) -> None:
        """Remember a peer-record ``envelope.verify`` accepts with ``resolver``."""
        envelope.verify("peer-record", bytes(raw), resolver)
        self._verified.add(bytes(raw))

    def note_assembled_bundle(self, bundle: bytes) -> None:
        """Remember a BootstrapBundle this node assembled. Serve looks up its CID."""
        self._bundles.add(cid(bytes(bundle)))

    def serve(self, kind: str, peer: bytes, now: int, payload: bytes | None = None) -> ServeOutcome:
        if not self._enabled:
            return ServeOutcome(False, ROLE_DENIED, "ROLE_DENIED", "D8_DISABLED")
        if not _allowed(kind, payload, self._verified, self._bundles):
            return ServeOutcome(False, ROLE_DENIED, "ROLE_DENIED", kind)
        self._hits = [(t, p) for t, p in self._hits if now - t < WINDOW_MS]
        peer_n = sum(1 for _, p in self._hits if p == peer)
        if peer_n >= PER_PEER or len(self._hits) >= TOTAL:
            return ServeOutcome(False, int(DynStatus.RATE_LIMITED), "RATE_LIMITED", "")
        self._hits.append((now, bytes(peer)))
        return ServeOutcome(True, 0, "OK", "")


def _allowed(kind: str, payload: bytes | None, verified: set[bytes], bundles: set[bytes]) -> bool:
    if kind == ServeKind.IDENTIFY:
        return True
    if kind == ServeKind.PEER_RECORD:
        return payload is not None and bytes(payload) in verified
    if kind == ServeKind.BOOTSTRAP:
        return payload is not None and cid(bytes(payload)) in bundles
    return False


def _schema_doc(body: dict) -> None:
    if not isinstance(body, dict) or body.get("v") != 1 or isinstance(body.get("v"), bool):
        raise DynError(DynStatus.CERT_INVALID, "schema")
    if any(name not in body for name in _DOC_FIELDS) or any(name not in _DOC_FIELDS for name in body):
        raise DynError(DynStatus.CERT_INVALID, "schema")


def _parse_sources(rows: object) -> list[Source]:
    if not isinstance(rows, list) or not rows or len(rows) > SOURCE_LIST_MAX:
        raise DynError(DynStatus.CERT_INVALID, "sources")
    try:
        cbor.check_iarray(rows, ("ordinal",), effect=False)
    except cbor.CanonicalError as exc:
        raise DynError(DynStatus.CERT_INVALID, exc.status) from None
    return [_parse_source(row) for row in rows]


def _parse_source(row: object) -> Source:
    if not isinstance(row, dict):
        raise DynError(DynStatus.CERT_INVALID, "source")
    if any(name not in row for name in _SOURCE_FIELDS) or any(name not in _SOURCE_FIELDS for name in row):
        raise DynError(DynStatus.CERT_INVALID, "source")
    ordinal = _uint(row, "ordinal")
    peer = _bytes(row, "peer_id")
    try:
        pubkey_from_peer_id(peer)
    except ValueError:
        raise DynError(DynStatus.CERT_INVALID, "peer_id") from None
    multi = _bytes(row, "multiaddr")
    if not multi or len(multi) > 256 or not pinned(multi, peer):
        raise DynError(DynStatus.CERT_INVALID, "multiaddr")
    operator_id = _text(row, "operator_id")
    if not _label_ok(operator_id):
        raise DynError(DynStatus.CERT_INVALID, "operator_id")
    role = _text(row, "role")
    if role not in ("relay", "rendezvous"):
        raise DynError(DynStatus.CERT_INVALID, "role")
    return Source(
        ordinal=ordinal,
        peer_id=peer,
        multiaddr=multi,
        operator_id=operator_id,
        role=role,
        pinned_signed=True,
    )


def _checked_entry(
    peer: bytes,
    raw: bytes,
    now: int,
    revoked_cids: set[bytes] | frozenset[bytes],
    operator_id: str,
) -> CacheEntry:
    try:
        public = pubkey_from_peer_id(peer)
    except ValueError:
        raise DynError(DynStatus.CERT_INVALID, "peer_id") from None
    doc = envelope.verify("peer-record", raw, public)
    body = doc.body
    if body.get("peer_id") != peer or body.get("node_pubkey") != public:
        raise DynError(DynStatus.CERT_INVALID, "binding")
    seq = _uint(body, "seq")
    expiry = _uint(body, "expiry_unix_ms")
    if _expired(expiry, now):
        raise DynError(DynStatus.CERT_INVALID, "expiry")
    cids = body.get("role_cert_cids")
    if not isinstance(cids, list) or not cids:
        raise DynError(DynStatus.CERT_INVALID, "role_cert_cids")
    certs: list[bytes] = []
    for item in cids:
        if not is_cid(item):
            raise DynError(DynStatus.CERT_INVALID, "role_cert_cids")
        certs.append(bytes(item))
    if any(item in revoked_cids for item in certs):
        raise DynError(DynStatus.CERT_INVALID, "revoked")
    roles = body.get("roles")
    if not isinstance(roles, list):
        raise DynError(DynStatus.CERT_INVALID, "roles")
    role = ""
    for name in roles:
        if not isinstance(name, str):
            raise DynError(DynStatus.CERT_INVALID, "roles")
        if name == "relay":
            role = "relay"
            break
        if name == "rendezvous" and not role:
            role = "rendezvous"
    if not role:
        raise DynError(DynStatus.CERT_INVALID, "roles")
    addrs = body.get("multiaddrs")
    if not isinstance(addrs, list):
        raise DynError(DynStatus.CERT_INVALID, "multiaddrs")
    multi = next((bytes(item) for item in addrs if isinstance(item, (bytes, bytearray)) and pinned(bytes(item), peer)), None)
    if multi is None:
        raise DynError(DynStatus.CERT_INVALID, "multiaddr")
    if operator_id and not _label_ok(operator_id):
        raise DynError(DynStatus.CERT_INVALID, "operator_id")
    return CacheEntry(
        peer_id=bytes(peer),
        envelope=bytes(raw),
        cert_cids=tuple(certs),
        seq=seq,
        expiry_unix_ms=expiry,
        role=role,
        operator_id=operator_id,
        multiaddr=multi,
    )


def _sequence(seq: int, blob: bytes, stored: tuple[int, bytes] | None) -> None:
    n, old = (0, b"") if stored is None else stored
    if seq < n:
        raise DynError(DynStatus.SEQ_REGRESSION, "seq")
    if seq == n:
        if stored is not None and old == blob:
            return
        raise DynError(DynStatus.CERT_INVALID, "payload fork")
    if seq - n > 1_000_000:
        raise DynError(DynStatus.CERT_INVALID, "seq jump")


def _parse_peerstore(text: str, *, include_floors=False) -> list[tuple]:
    try:
        rows = json.loads(text)
    except json.JSONDecodeError:
        raise DynError(DynStatus.REFUSED_STATE, "peerstore") from None
    if not isinstance(rows, list):
        raise DynError(DynStatus.REFUSED_STATE, "peerstore")
    out = []
    for row in rows:
        if not isinstance(row, dict):
            raise DynError(DynStatus.REFUSED_STATE, "peerstore")
        floor = row.get("floor", False)
        if floor is True:
            try:
                bytes.fromhex(row["peer_id_hex"])
                bytes.fromhex(row["envelope_hex"])
            except (KeyError, TypeError, ValueError):
                raise DynError(DynStatus.REFUSED_STATE, "peerstore") from None
            if not include_floors:
                continue
        if floor is not False and floor is not True:
            raise DynError(DynStatus.REFUSED_STATE, "peerstore")
        try:
            peer = bytes.fromhex(row["peer_id_hex"])
            raw = bytes.fromhex(row["envelope_hex"])
        except (KeyError, TypeError, ValueError):
            raise DynError(DynStatus.REFUSED_STATE, "peerstore") from None
        operator_id = row.get("operator_id", "")
        role = row.get("role")
        if not isinstance(operator_id, str) or (role is not None and not isinstance(role, str)):
            raise DynError(DynStatus.REFUSED_STATE, "peerstore")
        out.append((peer, raw, operator_id, role, floor) if include_floors
                   else (peer, raw, operator_id, role))
    return out


def _expired(expiry: int, now: int) -> bool:
    return now > expiry + MAX_SKEW_MS


def _uint(body: dict, key: str) -> int:
    value = body.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise DynError(DynStatus.CERT_INVALID, key)
    return value


def _text(body: dict, key: str) -> str:
    value = body.get(key)
    if not isinstance(value, str):
        raise DynError(DynStatus.CERT_INVALID, key)
    return value


def _bytes(body: dict, key: str) -> bytes:
    value = body.get(key)
    if not isinstance(value, (bytes, bytearray)):
        raise DynError(DynStatus.CERT_INVALID, key)
    return bytes(value)


def _label_ok(text: str) -> bool:
    return 1 <= len(text) <= 32 and all(ch.islower() or ch.isdigit() or ch == "-" for ch in text) and text.isascii()


def _hex32(text: str) -> bool:
    return len(text) == 32 and all(ch in "0123456789abcdef" for ch in text)


# C-RC2-46.5: WITHHELD (17), ROLE_REFUSED (15), D8_DISABLED (23), TIMEOUT (22),
# INTERNAL (24). A refused role is more specific than a disabled responder.
def _precedence(code: BootstrapCode) -> int:
    return {
        19: 0, 14: 1, 13: 2, 20: 3, 18: 4, 16: 5, 17: 6, 15: 7, 23: 8, 22: 9, 24: 10,
    }.get(code.code, 11)


def grants_relay_authority(role: str, d8: bool) -> bool:
    """Relay authority is a relay role, or rendezvous only while D8 is on.

    An image root, an operator id, or an operator certificate is not a relay.
    """
    if role == "relay":
        return True
    return role == "rendezvous" and d8 is True


@dataclass(frozen=True)
class DialPlan:
    """Ordered dial list and the one original deadline. Abuse mounts the dials."""

    sources: tuple[Source, ...]
    deadline_ms: int
    start_ms: int
    origin: str


def plan_dials(
    *,
    bootstrap: Source | None = None,
    document: VerifiedSourceDoc | None = None,
    cache: PeerCache | None = None,
    now: int,
    deadline_ms: int,
    start_ms: int,
) -> DialPlan:
    """One pinned bootstrap, or one document, or the certified cache.

    C-RC2-46.4: a pinned ``--bootstrap`` and a bootstrap-source document are
    never both dialed. A document's ordinal order wins over the cache. With
    neither a pin nor a document, dialable cache rows are walked in peer-id
    order. The deadline is the caller's original budget.
    """
    if isinstance(deadline_ms, bool) or not isinstance(deadline_ms, int) or deadline_ms <= 0:
        raise BootstrapError(TIMEOUT)
    if isinstance(start_ms, bool) or not isinstance(start_ms, int):
        raise BootstrapError(B45_CERT_INVALID)
    if bootstrap is not None and document is not None:
        raise BootstrapError(B45_CERT_INVALID)
    if document is not None:
        return DialPlan(tuple(replace(s) for s in document.sources), deadline_ms, start_ms, "document")
    if bootstrap is not None:
        if not bootstrap.pinned_signed or not pinned(bootstrap.multiaddr, bootstrap.peer_id):
            raise BootstrapError(B45_CERT_INVALID)
        return DialPlan((replace(bootstrap),), deadline_ms, start_ms, "bootstrap")
    rows = () if cache is None else ordered_sources(None, cache, now)
    return DialPlan(rows, deadline_ms, start_ms, "cache")


def sidecar_flags(*, source: str | None, cache: str | None, deadline_ms: int) -> tuple[str, ...]:
    """Argv relay passes to one pxp2p. No second ``--bootstrap`` and no D8 flag."""
    if isinstance(deadline_ms, bool) or not isinstance(deadline_ms, int) or deadline_ms <= 0:
        raise BootstrapError(B45_CERT_INVALID)
    flags: list[str] = []
    if source is not None:
        if not isinstance(source, str) or not source or source.startswith("-"):
            raise BootstrapError(B45_CERT_INVALID)
        flags.extend(("--bootstrap-source", source))
    if cache is not None:
        if not isinstance(cache, str) or not cache or cache.startswith("-"):
            raise BootstrapError(B45_CERT_INVALID)
        flags.extend(("--bootstrap-cache", cache))
    flags.extend(("--bootstrap-deadline-ms", str(deadline_ms)))
    if flags.count("--bootstrap-source") > 1 or flags.count("--bootstrap-cache") > 1:
        raise BootstrapError(B45_CERT_INVALID)
    if "--bootstrap" in flags or "--rendezvous" in flags:
        raise BootstrapError(D8_DISABLED)
    return tuple(flags)


def production_recipe(*, source: str | None, cache: str | None, deadline_ms: int = DEFAULT_DEADLINE_MS) -> dict:
    """Production source/cache/dial recipe for netqual. Mac loopback does not qualify Linux.

    ``cache_bound`` is the T-7 draft. It is not a sealed production value.
    """
    return {
        "v": 1,
        "d8": False,
        "public_dht": False,
        "needs_seal": ("T-7", "T-8"),
        "deadline_ms": deadline_ms,
        "flags": sidecar_flags(source=source, cache=cache, deadline_ms=deadline_ms),
        "phases": ("dial", "provisional", "adopted"),
        "cache_bound": BOOTSTRAP_CACHE_BOUND,
        "source_cap": envelope.envelope_limit(SOURCE_RECORD),
        "mac_loopback_closes_linux": False,
        "linux_snat": "OPEN",
        "linux_autonat": "OPEN",
        "linux_copy": "OPEN",
        "evidence": "protocol",
    }


def native_contract() -> dict:
    """CLI, cache JSON, dial order, deadline, and error spec for nativefix and relayfix2.

    Numeric T-7 bounds and the T-8 public-DHT ban stay needs-seal. A CPU fixture
    must not copy them into a sealed production constant.
    """
    return {
        "v": 1,
        "d8": False,
        "public_dht": False,
        "needs_seal": ["BOOTSTRAP_CACHE_BOUND", "SOURCE_LIST_MAX", "DOC_LIFETIME_MS", "T-8"],
        "flags": ["--bootstrap-source", "--bootstrap-cache", "--bootstrap-deadline-ms"],
        "flag_arity": 1,
        "flag_repeat": "once",
        "forbidden_flags": ["--bootstrap", "--rendezvous"],
        "deadline": "original",
        "deadline_zero_plan": "TIMEOUT",
        "deadline_zero_flags": "CERT_INVALID",
        "dial_order": ["document", "bootstrap", "cache"],
        "pin_xor_document": "CERT_INVALID",
        "cache_json": "array",
        "floor_field": "floor",
        "source_record": SOURCE_RECORD,
        "source_cap": envelope.envelope_limit(SOURCE_RECORD),
        "cache_bound": BOOTSTRAP_CACHE_BOUND,
        "source_list_max": SOURCE_LIST_MAX,
        "doc_lifetime_ms": DOC_LIFETIME_MS,
        "default_deadline_ms": DEFAULT_DEADLINE_MS,
        "seq_regression": "SEQ_REGRESSION",
        "payload_fork": "CERT_INVALID",
        "over_cap": "SIZE_LIMIT",
        "malformed_cache": "REFUSED_STATE",
        "bad_cache_keeps_bytes": True,
        "cache_wrong_peer": "CERT_INVALID",
        "identity_trainer": "ROLE_DENIED",
        "planner_trainer": "ROLE_REFUSED",
        "planner_rendezvous_d8_off": "D8_DISABLED",
        "planner_wrong_peer": "CERT_INVALID",
        "provisional": (
            "validate_provisional_identity(root,operator,role,peer,handshake,now)"
            "->ProvisionalIdentity"
        ),
        "provisional_routes": False,
    }


def validate_provisional_identity(root, operator, role, peer, handshake, now):
    """Authenticate one provisional identity. This grants no route, CRL, or head.

    Signature matches the Rust export. A trainer role is ``ROLE_DENIED``. A peer
    that does not bind the handshake is ``CERT_INVALID``. The returned object is
    not routing authority; ``grants_relay_authority`` is a separate check.
    """
    if isinstance(now, bool) or not isinstance(now, int):
        raise DynError(DynStatus.CERT_INVALID, "now")
    if not isinstance(root, (bytes, bytearray)) or len(root) != 32:
        raise DynError(DynStatus.CERT_INVALID, "root")
    if not isinstance(handshake, (bytes, bytearray)):
        raise DynError(DynStatus.CERT_INVALID, "handshake")
    try:
        node = pubkey_from_peer_id(bytes(handshake))
    except ValueError:
        raise DynError(DynStatus.CERT_INVALID, "handshake") from None
    from mesh.identity.certificates import TrustStore

    trust = TrustStore(
        [bytes(root)],
        binding={
            "run_genesis_id": "00" * 16,
            "run_id": "00" * 16,
            "lineage_id": "00" * 16,
        },
        clock=lambda: now,
        testing=False,
    )

    def schema(body: dict) -> None:
        if body.get("peer_id") != bytes(handshake) or body.get("node_pubkey") != node:
            raise DynError(DynStatus.CERT_INVALID, "binding")

    verified = trust.verify_provisional_identity(
        bytes(peer),
        bytes(role),
        bytes(operator),
        node_pubkey=node,
        handshake_peer_id=bytes(handshake),
        peer_schema_validator=schema,
    )
    role_name = verified.role
    body = verified.body
    role_cid = cid(bytes(role))
    roles = body.get("roles")
    cids = body.get("role_cert_cids")
    if not (
        isinstance(role_name, str)
        and isinstance(roles, list)
        and role_name in roles
        and isinstance(cids, list)
        and role_cid in cids
    ):
        raise DynError(DynStatus.ROLE_DENIED, "role")
    return ProvisionalIdentity(bytes(handshake), role_name)


def prepare_source_signing(body: dict) -> dict:
    """Canonical bytes an air-gapped image root signs. This function does not sign."""
    if not isinstance(body, dict):
        raise DynError(DynStatus.CERT_INVALID, "body")
    body_bytes = cbor.encode(body)
    cbor.check(body_bytes)
    preimage = envelope.preimage(SOURCE_RECORD, body_bytes)
    return {
        "v": 1,
        "record": SOURCE_RECORD,
        "domain": envelope.domain_bytes(SOURCE_RECORD).decode("ascii"),
        "body": body_bytes,
        "body_digest": hashlib.sha256(body_bytes).digest(),
        "preimage": preimage,
        "preimage_digest": hashlib.sha256(preimage).digest(),
        "cap": envelope.envelope_limit(SOURCE_RECORD),
    }


def accept_source_signature(
    recipe: dict,
    signature: bytes,
    root_pub: bytes,
    *,
    now: int,
    expected_run: str | None,
    stored: tuple[int, bytes] | None = None,
) -> VerifiedSourceDoc:
    """Validate an offline signature, sequence, pins, and run. No root key is used to sign."""
    if not isinstance(recipe, dict) or recipe.get("record") != SOURCE_RECORD:
        raise DynError(DynStatus.RECORD_REJECTED, "record")
    body = recipe.get("body")
    digest = recipe.get("body_digest")
    preimage = recipe.get("preimage")
    if (
        not isinstance(body, (bytes, bytearray))
        or not isinstance(digest, (bytes, bytearray))
        or hashlib.sha256(bytes(body)).digest() != bytes(digest)
        or not isinstance(preimage, (bytes, bytearray))
        or hashlib.sha256(bytes(preimage)).digest() != hashlib.sha256(
            envelope.preimage(SOURCE_RECORD, bytes(body))
        ).digest()
        or bytes(preimage) != envelope.preimage(SOURCE_RECORD, bytes(body))
    ):
        raise DynError(DynStatus.CERT_INVALID, "digest")
    if recipe.get("cap") != envelope.envelope_limit(SOURCE_RECORD):
        raise DynError(DynStatus.SIZE_LIMIT, "cap")
    if len(root_pub) != 32 or not isinstance(signature, (bytes, bytearray)) or len(signature) != 64:
        raise DynError(DynStatus.CERT_INVALID, "signature")
    env = cbor.encode({
        "v": envelope.ENVELOPE_V,
        "alg": envelope.ALG,
        "signer_key_id": kid(bytes(root_pub)),
        "body": bytes(body),
        "sig": bytes(signature),
    })
    if len(env) > int(recipe["cap"]):
        raise DynError(DynStatus.SIZE_LIMIT, "cap")
    return validate_source_doc(env, DocCheck(bytes(root_pub), now, stored, expected_run))


def replace_certified_file(
    path: Path,
    new_text: str,
    now: int,
    revoked_cids: set[bytes] | frozenset[bytes] = frozenset(),
    bound: int = BOOTSTRAP_CACHE_BOUND,
) -> PeerCache:
    """Validate ``new_text`` fully, then atomically replace ``path``.

    Every submitted row is signature-checked and sequence-checked against the
    retained floors before the bound evicts anyone. Malformed, stale, forked,
    revoked, expired, or over-cap input leaves the previous bytes in place.
    An empty snapshot does not replace a file that still has a floor. Omitted
    peers keep the previous sequence. Evicted peers keep the sequence this
    submission just proved.
    """
    path = Path(path)
    if not isinstance(new_text, str):
        raise DynError(DynStatus.REFUSED_STATE, "peerstore")
    raw_in = new_text.encode("utf-8")
    if len(raw_in) > _CACHE_FILE_MAX:
        raise DynError(DynStatus.SIZE_LIMIT, "cache file")
    baselines = _file_baselines(path)
    submitted = _validated_rows(new_text, now, revoked_cids)
    floors = _guard_submitted(baselines, submitted)
    if baselines and not submitted:
        raise DynError(DynStatus.REFUSED_STATE, "empty cache")
    candidate = PeerCache(bound)
    candidate.load_peerstore_json(new_text, now, revoked_cids)
    blob = _snapshot_with_floors(candidate, now, floors).encode("utf-8")
    if len(blob) > _CACHE_FILE_MAX:
        raise DynError(DynStatus.SIZE_LIMIT, "cache file")
    text = blob.decode("utf-8")
    check = PeerCache(bound)
    check.load_peerstore_json(text, now, revoked_cids)
    if [row.peer_id for row in check.entries()] != [row.peer_id for row in candidate.dialable(now)]:
        raise DynError(DynStatus.REFUSED_STATE, "partial")
    written = _baselines_from_text(text)
    for peer, (seq, env) in floors.items():
        got = written.get(peer)
        if got is None or got[0] < seq or (got[0] == seq and got[1] != env):
            raise DynError(DynStatus.REFUSED_STATE, "floor")
    _atomic_write(path, blob)
    return check


def _file_baselines(path: Path) -> dict[bytes, tuple[int, bytes]]:
    """Signed sequence of every verifiable row, including expired and revoked rows.

    One stale row must not drop the baselines of the peers that remain. A
    symlink is refused. A file that cannot be read as certified rows contributes
    no baseline, except an over-cap file, which is refused outright.
    """
    if path.is_symlink():
        raise DynError(DynStatus.REFUSED_STATE, "symlink")
    if not path.exists():
        return {}
    try:
        text = _read_nofollow(path).decode("utf-8")
    except DynError as exc:
        if exc.status == DynStatus.SIZE_LIMIT:
            raise
        return {}
    except UnicodeError:
        return {}
    return _baselines_from_text(text)


def _baselines_from_text(text: str) -> dict[bytes, tuple[int, bytes]]:
    try:
        rows = json.loads(text)
    except json.JSONDecodeError:
        return {}
    if not isinstance(rows, list):
        return {}
    out: dict[bytes, tuple[int, bytes]] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        try:
            peer = bytes.fromhex(row["peer_id_hex"])
            raw = bytes.fromhex(row["envelope_hex"])
        except (KeyError, TypeError, ValueError):
            continue
        try:
            # now=0 keeps an already-expired record. Revocation is not applied:
            # a revoked row is still a sequence baseline.
            entry = _checked_entry(peer, raw, 0, frozenset(), "")
        except DynError:
            continue
        old = out.get(entry.peer_id)
        if old is None or entry.seq > old[0] or (entry.seq == old[0] and entry.envelope == old[1]):
            out[entry.peer_id] = (entry.seq, entry.envelope)
    return out


def _validated_rows(
    text: str,
    now: int,
    revoked_cids: set[bytes] | frozenset[bytes],
) -> list[CacheEntry]:
    """Authenticate dial rows and imported floors without making floors dialable."""
    rows = _parse_peerstore(text, include_floors=True)
    out: list[CacheEntry] = []
    for peer, raw, operator_id, role, floor in rows:
        try:
            entry = _checked_entry(peer, raw, 0 if floor else now,
                                   frozenset() if floor else revoked_cids, operator_id)
        except DynError as exc:
            if exc.status in {DynStatus.SEQ_REGRESSION, DynStatus.REFUSED_STATE}:
                raise
            raise DynError(DynStatus.CERT_INVALID, "cache certificate") from None
        if role is not None and entry.role != role:
            raise DynError(DynStatus.CERT_INVALID, "role")
        out.append(entry)
    return out


def _guard_submitted(
    baselines: dict[bytes, tuple[int, bytes]],
    submitted: list[CacheEntry],
) -> dict[bytes, tuple[int, bytes]]:
    """Sequence-check every submitted row before any bound eviction.

    The returned map is the floor to persist, including omitted peers and rows
    that a later eviction will drop from the dialable set.
    """
    running = dict(baselines)
    for entry in submitted:
        old = running.get(entry.peer_id)
        if old is not None:
            _sequence(entry.seq, entry.envelope, old)
        running[entry.peer_id] = (entry.seq, entry.envelope)
    return running


def _snapshot_with_floors(
    cache: PeerCache,
    now: int,
    floors: dict[bytes, tuple[int, bytes]],
) -> str:
    rows = json.loads(cache.certified_snapshot(now))
    kept = {bytes.fromhex(row["peer_id_hex"]) for row in rows}
    extras = []
    for peer in sorted(floors):
        if peer in kept:
            continue
        seq, env = floors[peer]
        extras.append({
            "envelope_hex": env.hex(),
            "floor": True,
            "peer_id_hex": peer.hex(),
            "seq": seq,
        })
    rows.extend(extras)
    return json.dumps(rows, separators=(",", ":"), sort_keys=True)


def _read_nofollow(path: Path) -> bytes:
    if path.is_symlink():
        raise DynError(DynStatus.REFUSED_STATE, "symlink")
    flags = os.O_RDONLY | os.O_NOFOLLOW
    fd = os.open(path, flags)
    try:
        chunks: list[bytes] = []
        total = 0
        while True:
            block = os.read(fd, 65536)
            if not block:
                break
            total += len(block)
            if total > _CACHE_FILE_MAX:
                raise DynError(DynStatus.SIZE_LIMIT, "cache file")
            chunks.append(block)
        return b"".join(chunks)
    finally:
        os.close(fd)


def _atomic_write(path: Path, data: bytes) -> None:
    parent = path.parent
    parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    if path.is_symlink() or parent.is_symlink():
        raise DynError(DynStatus.REFUSED_STATE, "symlink")
    tmp = parent / f".{path.name}.{os.getpid()}.tmp"
    if tmp.is_symlink():
        raise DynError(DynStatus.REFUSED_STATE, "symlink")
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    fd = os.open(tmp, flags, 0o600)
    try:
        view = memoryview(data)
        while view:
            wrote = os.write(fd, view)
            view = view[wrote:]
        os.fsync(fd)
    except Exception:
        os.close(fd)
        tmp.unlink(missing_ok=True)
        raise
    os.close(fd)
    os.replace(tmp, path)
    dir_flags = os.O_RDONLY | os.O_NOFOLLOW
    dirfd = os.open(parent, dir_flags)
    try:
        os.fsync(dirfd)
    finally:
        os.close(dirfd)


def peer_record_cid(raw: bytes) -> bytes:
    return cid(raw)
