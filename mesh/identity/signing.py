"""B3.5.3 request signing, negotiation and relay-local reply acceleration.

Effect idempotency across relays is supplied by A0-15 transaction op/q receipts,
where q binds (participant_id, incarnation, method, sequence). This cache alone
is neither a durable receipt nor permission to execute an effect.

Wrapper evaluation (B6.3.1): extract outer envelope, verify signature over the
original opaque body, canonical-check envelope/body, check duplicated protobuf
protocol equality, then required/unknown fields, version, package, binding,
method/digest, incarnation currency and sequence. An unresolved signer stops
after structural classification, without evaluating semantic statuses.
Unparseable or ambiguous outer bytes cannot expose a signature and yield
BAD_CANONICAL. Recovery of signature material uses the shared CBOR reader only;
recovered data never bypasses envelope.verify or the canonical check.
"""
from __future__ import annotations
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
import math
import os
import re
import threading
import time
from typing import Callable, Mapping, Protocol
from nacl.signing import VerifyKey
from nacl.exceptions import BadSignatureError
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as S
from .keys import NodeIdentity, SeqStateLost
from .certificates import CONTEXT, context_check, schema, digest_check, reject

RPC_SCHEMA = {'v': int, **CONTEXT, 'participant_id': str, 'incarnation': int, 'method': str, 'protocol_version': int, 'package_digest': bytes, 'payload_digest': bytes, 'sequence': int}
UINT64_MAX = (1 << 64)-1
Scope = tuple[str, str, int, str]
RequestKey = tuple[str, str, int, str, int]


@dataclass(frozen=True)
class KeyEntry:
    node_pubkey: bytes
    live: bool
    fenced: bool


class KeyDirectory(Protocol):
    def lookup(self, participant_id: str, incarnation: int) -> KeyEntry | None: ...


@dataclass(frozen=True)
class AuthContext:
    run_genesis_id: str
    run_id: str
    lineage_id: str
    participant_id: str
    incarnation: int
    method: str
    sequence: int
    protocol_version: int
    package_digest: bytes
    payload_digest: bytes
    signer_pubkey: bytes
    rpc_auth_cid: bytes
    relay_partial: bool = False

    @property
    def request_key(self) -> RequestKey:
        return (self.run_genesis_id, self.participant_id, self.incarnation, self.method, self.sequence)


class ReplyCache(Protocol):
    def check(self, key: RequestKey, payload_digest: bytes) -> None: ...
    def store(self, key: RequestKey, payload_digest: bytes, reply: bytes) -> None: ...


class MemoryReplyCache:
    """Bounded reply bytes and replay-safe per-identity sequence floors (Item 5 / F10).

    - Reply bytes (``_replies``) and digest markers (``_digests``) are bounded by
      ``max_replies`` and ``max_total_bytes`` and may be LRU-evicted at any time.
    - Per-scope sequence floors (``_highest``) are NEVER idle-evicted while an
      identity is still live: eviction ONLY removes scopes belonging to departed,
      fenced, or revoked identities confirmed not-live by ``is_scope_live``.
    - Liveness probes (``is_scope_live``) run OUTSIDE ``self._lock`` so control-store
      I/O never blocks concurrent cache lookups or holds ``_lock`` across I/O.
    - Default ``max_scopes`` is 4,096 (exact 589306942 default); callers running under
      a sealed 1k policy size ``max_scopes`` explicitly for live fleet capacity.
    - If all ``max_scopes`` slots are held by live identities, fails closed with
      ``REFUSED_LIMIT`` rather than dropping a replay floor an attacker could exploit.
    """
    def __init__(
        self,
        *,
        max_replies: int = 256,
        max_scopes: int = 4096,
        max_reply_bytes: int = 96*1024,
        max_total_bytes: int = 24*1024*1024,
        is_scope_live: Callable[[Scope], bool] | None = None,
        scope_ttl_s: float | None = None,
        probe_cooldown_s: float = 5.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        if min(max_replies, max_scopes, max_reply_bytes, max_total_bytes) < 1:
            raise ValueError('positive cache bounds required')
        if scope_ttl_s is not None and scope_ttl_s <= 0:
            raise ValueError('scope_ttl_s must be positive or None')
        self.max_replies = max_replies
        self.max_scopes = max_scopes
        self.max_reply_bytes = max_reply_bytes
        self.max_total_bytes = max_total_bytes
        self._is_scope_live = is_scope_live
        # Retained as attribute for backward API inspection; live identities are
        # never floor-evicted by idle TTL (Item 5 / N7).
        self.scope_ttl_s = scope_ttl_s
        self._probe_cooldown_s = max(0.0, float(probe_cooldown_s))
        self._clock = clock
        self._replies: OrderedDict[RequestKey, tuple[bytes, bytes]] = OrderedDict()
        self._highest: OrderedDict[Scope, int] = OrderedDict()
        self._scope_touched: dict[Scope, float] = {}
        self._scope_keys: dict[Scope, set[RequestKey]] = {}
        self._identity_probed_at: dict[tuple[str, str, int], float] = {}
        self._digests: OrderedDict[RequestKey, bytes] = OrderedDict()
        self._bytes = 0
        self.evicted_scopes_total = 0
        self._lock = threading.RLock()

    def _drop_scope_locked(self, scope: Scope) -> None:
        if scope not in self._highest:
            return
        self._highest.pop(scope, None)
        self._scope_touched.pop(scope, None)
        keys = self._scope_keys.pop(scope, None)
        if keys:
            for k in keys:
                removed = self._replies.pop(k, None)
                if removed is not None:
                    self._bytes -= len(removed[0]) + len(removed[1])
                self._digests.pop(k, None)
        self.evicted_scopes_total += 1

    def evict_identity(self, run_genesis_id: str, participant_id: str, incarnation: int) -> int:
        """Eagerly remove all scopes for an identity whose admission has ended."""
        ident = (run_genesis_id, participant_id, incarnation)
        with self._lock:
            targets = [s for s in self._highest if s[:3] == ident]
            for s in targets:
                self._drop_scope_locked(s)
            self._identity_probed_at.pop(ident, None)
            return len(targets)

    def _evict_dead_scopes_unlocked(self, now: float) -> None:
        """Probe candidate identities OUTSIDE ``self._lock`` and drop only confirmed-dead scopes."""
        if self._is_scope_live is None:
            return
        candidates: list[tuple[tuple[str, str, int], Scope]] = []
        seen_idents: set[tuple[str, str, int]] = set()
        with self._lock:
            if len(self._highest) < self.max_scopes:
                return
            for scope in self._highest:
                ident = scope[:3]
                if ident in seen_idents:
                    continue
                last_probed = self._identity_probed_at.get(ident)
                if last_probed is not None and (now - last_probed) < self._probe_cooldown_s:
                    continue
                seen_idents.add(ident)
                candidates.append((ident, scope))
                if len(candidates) >= 256:
                    break
        if not candidates:
            return
        dead_idents: set[tuple[str, str, int]] = set()
        probed_idents: list[tuple[str, str, int]] = []
        for ident, sample_scope in candidates:
            try:
                live = bool(self._is_scope_live(sample_scope))
            except Exception:
                live = True
            probed_idents.append(ident)
            if not live:
                dead_idents.add(ident)
        probe_done = self._clock()
        with self._lock:
            for ident in probed_idents:
                if ident in dead_idents:
                    self._identity_probed_at.pop(ident, None)
                else:
                    self._identity_probed_at[ident] = probe_done
            if dead_idents:
                to_drop = [s for s in self._highest if s[:3] in dead_idents]
                for s in to_drop:
                    self._drop_scope_locked(s)

    def _touch_scope_locked(self, scope: Scope, now: float) -> None:
        if scope in self._highest:
            self._highest.move_to_end(scope)
        self._scope_touched[scope] = now

    def check(self, key: RequestKey, payload_digest: bytes) -> None:
        scope = key[:-1]
        need_evict = False
        now = self._clock()
        with self._lock:
            digest = self._digests.get(key)
            if digest is not None and digest != payload_digest:
                reject(S.PAYLOAD_FORK, 'same sequence, different digest')
            old = self._replies.get(key)
            if old is not None:
                if old[0] != payload_digest:
                    reject(S.PAYLOAD_FORK, 'same sequence, different digest')
                self._touch_scope_locked(scope, now)
                err = DynError(S.IDEMPOTENT_REPLAY, 'cached reply')
                err.reply = old[1]
                raise err
            if scope in self._highest:
                self._touch_scope_locked(scope, now)
                if key[-1] <= self._highest[scope]:
                    reject(S.REPLAY, 'sequence is below uncached acceptance floor')
                return
            if len(self._highest) >= self.max_scopes:
                need_evict = True
        if need_evict:
            self._evict_dead_scopes_unlocked(now)
            with self._lock:
                if scope in self._highest:
                    self._touch_scope_locked(scope, self._clock())
                    if key[-1] <= self._highest[scope]:
                        reject(S.REPLAY, 'sequence is below uncached acceptance floor')
                elif len(self._highest) >= self.max_scopes:
                    reject(S.REFUSED_LIMIT, 'reply-cache scope budget exhausted')

    def store(self, key: RequestKey, payload_digest: bytes, reply: bytes) -> None:
        scope = key[:-1]
        now = self._clock()
        need_evict = False
        with self._lock:
            if scope not in self._highest and len(self._highest) >= self.max_scopes:
                need_evict = True
        if need_evict:
            self._evict_dead_scopes_unlocked(now)
        with self._lock:
            now = self._clock()
            digest = self._digests.get(key)
            if digest is not None and digest != payload_digest:
                reject(S.PAYLOAD_FORK, 'attempt to replace accepted digest')
            old = self._replies.get(key)
            if old:
                if old != (payload_digest, reply):
                    reject(S.PAYLOAD_FORK, 'attempt to replace cached result')
                return
            if scope not in self._highest and len(self._highest) >= self.max_scopes:
                reject(S.REFUSED_LIMIT, 'reply-cache scope budget exhausted')
            self._digests[key] = bytes(payload_digest)
            skeys = self._scope_keys.setdefault(scope, set())
            skeys.add(key)
            while len(self._digests) > self.max_replies:
                ev_k, _ = self._digests.popitem(last=False)
                ev_s = ev_k[:-1]
                if ev_k not in self._replies:
                    ek = self._scope_keys.get(ev_s)
                    if ek is not None:
                        ek.discard(ev_k)
                        if not ek:
                            self._scope_keys.pop(ev_s, None)
            self._highest[scope] = max(key[-1], self._highest.get(scope, -1))
            self._touch_scope_locked(scope, now)
            if len(reply) > min(self.max_reply_bytes, self.max_total_bytes):
                # Keep a bounded digest marker even when reply bytes cannot fit.
                return
            self._replies[key] = (bytes(payload_digest), bytes(reply))
            self._bytes += len(payload_digest)+len(reply)
            while len(self._replies) > self.max_replies or self._bytes > self.max_total_bytes:
                ev_k, (digest, cached) = self._replies.popitem(last=False)
                self._bytes -= len(digest)+len(cached)
                if ev_k not in self._digests:
                    ev_s = ev_k[:-1]
                    ek = self._scope_keys.get(ev_s)
                    if ek is not None:
                        ek.discard(ev_k)
                        if not ek:
                            self._scope_keys.pop(ev_s, None)


@dataclass(frozen=True)
class NegotiationPolicy:
    min_protocol_version: int
    max_protocol_version: int
    implemented_versions: frozenset[int]
    packages: Mapping[bytes, int]
    packages_revoked: frozenset[bytes] = frozenset()
    token_clock: int = 0

    def __post_init__(self):
        if not 0 <= self.min_protocol_version <= self.max_protocol_version or self.token_clock < 0:
            raise ValueError('invalid version interval/token clock')
        if self.packages.keys() & self.packages_revoked or any(len(d) != 32 for d in (*self.packages, *self.packages_revoked)) or any(type(v) is not int or v < 0 for v in self.packages.values()):
            raise ValueError('invalid package policy')
        object.__setattr__(self, 'packages', dict(self.packages))

    def check_version(self, version: int):
        if version < self.min_protocol_version:
            reject(S.VERSION_TOO_OLD, 'protocol below min')
        if version > self.max_protocol_version:
            reject(S.VERSION_TOO_NEW, 'protocol above max')
        if version not in self.implemented_versions:
            reject(S.UNSUPPORTED_VERSION, 'protocol not implemented')

    def check_package(self, digest: bytes):
        if digest in self.packages_revoked:
            reject(S.PACKAGE_REVOKED, 'package revoked')
        if digest in self.packages and self.token_clock < self.packages[digest]:
            reject(S.PACKAGE_NOT_YET_VALID, 'package token clock')
        if digest not in self.packages:
            reject(S.PACKAGE_DIGEST_UNKNOWN, 'unknown package')


def _rpc_schema(b: dict):
    schema(b, RPC_SCHEMA)
    if not ids.is_hex64(b['participant_id']) or not re.fullmatch('[A-Za-z0-9_]{1,64}', b['method']):
        reject(S.RECORD_REJECTED, 'participant/method')
    for key in ('package_digest', 'payload_digest'):
        digest_check(b[key], key)
    for key in CONTEXT:
        if not ids.is_hex32(b[key]):
            reject(S.RECORD_REJECTED, key)


@contextmanager
def _signing_window(lock, deadline):
    if type(deadline) not in (int, float) or not math.isfinite(deadline):
        reject(S.REFUSED_DEADLINE, 'invalid signing deadline')
    remaining = deadline-time.monotonic()
    if remaining <= 0 or not lock.acquire(timeout=min(remaining, threading.TIMEOUT_MAX)):
        reject(S.REFUSED_DEADLINE, 'signer unavailable before deadline')
    try:
        if time.monotonic() >= deadline:
            reject(S.REFUSED_DEADLINE, 'signing deadline')
        yield
    finally:
        lock.release()


class RpcSigner:
    def __init__(self, seed: bytes, *, run_genesis_id: str, run_id: str, lineage_id: str, incarnation: int, protocol_version: int, package_digest: bytes, max_pending: int = 256, node_identity: NodeIdentity | None = None, testing: bool = False):
        if max_pending < 1:
            raise ValueError('positive pending request budget required')
        self.max_pending = max_pending
        self.seed = bytes(seed)
        self.pubkey = envelope.pubkey_of_seed(self.seed)
        self.binding = dict(run_genesis_id=run_genesis_id, run_id=run_id, lineage_id=lineage_id)
        context_check(self.binding, self.binding)
        if type(incarnation) is not int or not 0 <= incarnation <= UINT64_MAX or type(protocol_version) is not int or not 0 <= protocol_version <= UINT64_MAX or len(package_digest) != 32:
            raise ValueError('invalid signing context')
        self.incarnation = incarnation
        self.protocol_version = protocol_version
        self.package_digest = bytes(package_digest)
        self.participant_id = ids.participant_id(self.pubkey)
        self.node_identity = node_identity
        if incarnation == 0 and node_identity is None and not testing:
            raise SeqStateLost('incarnation-zero signer requires durable node identity')
        if node_identity is not None and node_identity.seed != self.seed:
            raise ValueError('signer differs from durable node identity')
        self._highest: dict[str, int] = {}
        if incarnation == 0 and node_identity is not None:
            self._highest['Join'] = node_identity.join_sequence_floor(run_genesis_id)
        self._pending: dict[tuple[str, int], tuple[bytes, bytes]] = {}
        self._lock = threading.RLock()

    def sign(self, method: str, payload_preimage: bytes, *, sequence: int | None = None,
             deadline: float | None = None, budget=None) -> bytes:
        """Explicit sequence permits monotone gaps; retries enforce byte equality.

        Incarnation-zero Join reserves a durable per-genesis sequence. Other
        incarnations start at 1; supervisors Join after each restart.
        """
        if budget is None:
            guard = self._lock if deadline is None else _signing_window(self._lock, deadline)
        else:
            if deadline is not None:
                raise ValueError('supply the signing deadline in the request budget')
            guard = budget.locked(self._lock)
        with guard:
            if self.incarnation == 0 and method != 'Join':
                reject(S.WRONG_INCARNATION, 'incarnation zero is Join-only')
            if sequence is not None and (type(sequence) is not int or not 1 <= sequence <= UINT64_MAX):
                reject(S.RECORD_REJECTED, 'sequence must be a positive uint64')
            if sequence is None:
                sequence = self._highest.get(method, 0)+1
            old = self._pending.get((method, sequence))
            if old is not None:
                if old[0] != payload_preimage:
                    reject(S.PAYLOAD_FORK, 'same sequence has different payload bytes')
                return old[1]
            if sequence <= self._highest.get(method, 0):
                reject(S.REPLAY, 'explicit sequence is not monotone')
            if len(self._pending) >= self.max_pending:
                reject(S.REFUSED_LIMIT, 'pending retry budget exhausted')
            b = {'v': 1, **self.binding, 'participant_id': self.participant_id, 'incarnation': self.incarnation, 'method': method, 'protocol_version': self.protocol_version, 'package_digest': self.package_digest, 'payload_digest': ids.sha256(payload_preimage), 'sequence': sequence}
            _rpc_schema(b)
            if budget is not None:
                budget.check()
            elif deadline is not None and time.monotonic() >= deadline:
                reject(S.REFUSED_DEADLINE, 'signing deadline')
            signed = envelope.sign('rpc-auth', b, self.seed)
            if budget is not None:
                budget.check()
            elif deadline is not None and time.monotonic() >= deadline:
                reject(S.REFUSED_DEADLINE, 'signing deadline')
            if self.incarnation == 0 and self.node_identity is not None:
                self.node_identity.reserve_join_sequence(self.binding['run_genesis_id'], sequence)
            self._highest[method] = max(sequence, self._highest.get(method, 0))
            self._pending[(method, sequence)] = (bytes(payload_preimage), signed)
            return signed

    def retry(self, method: str, sequence: int, payload_preimage: bytes) -> bytes:
        with self._lock:
            old = self._pending.get((method, sequence))
            if old is None:
                reject(S.REPLAY, 'retry has no original request')
            if old[0] != payload_preimage:
                reject(S.PAYLOAD_FORK, 'retry payload bytes changed')
            return old[1]

    def forget_reply(self, method: str, sequence: int, *, budget=None):
        """Release pending retry bytes after the caller has durably received a reply."""
        with self._lock if budget is None else budget.locked(self._lock):
            self._pending.pop((method, sequence), None)


class _MaterialReader(cbor._Reader):
    """Nonvalidating length reader used ONLY for B6.3.1 error classification.

    [DECISION] Use the shared CBOR decoder primitives to recover an outer map
    with non-shortest lengths/order. No alternate encoder or Signed format.
    A strict second pass always rejects these bytes, even with a valid signature.
    Indefinite containers/duplicate keys remain unresolvable, fail BAD_CANONICAL.
    """
    def head(self):
        start = self.pos
        ib = self.take(1)[0]
        major, info = ib >> 5, ib & 31
        if major == 7 or info < 24:
            return major, info, start
        if info > 27:
            raise cbor.CanonicalError('unrecoverable indefinite/reserved header')
        return major, int.from_bytes(self.take(1 << (info-24)), 'big'), start


def _signature_material(data: bytes) -> dict:
    try:
        raw = cbor.decode(data)
    except cbor.CanonicalError as original:
        try:
            reader = _MaterialReader(data)
            major, count, _ = reader.head()
            if major != 5 or count > 32:
                raise original
            raw = {}
            for _ in range(count):
                key = cbor._dec(reader, 1)
                if not isinstance(key, str) or key in raw:
                    raise original
                raw[key] = cbor._dec(reader, 1)
            if reader.pos != len(data):
                raise original
        except (cbor.CanonicalError, IndexError):
            raise DynError(S.BAD_CANONICAL, str(original)) from None
    if not isinstance(raw, dict):
        reject(S.BAD_CANONICAL, 'RpcAuth envelope not a map')
    return raw


class CertifiedRelayPartialKey:
    """RoleCert authentication for the exact F partial arm, without AuthKeys.

    lookup(peer) must return the currently active relay's public key and exact
    RoleCert bytes from the accepted relay closure. TrustStore checks the
    operator chain, run, expiry and accepted-head CRL on every request.
    """
    def __init__(self, trust, lookup, *, binding):
        self.trust, self.lookup, self.binding = trust, lookup, dict(binding)

    def __call__(self, pid, inc, preimage):
        request = cbor.decode(preimage)
        if type(request) is not dict or set(request) != {'partial', 'contributions'}:
            reject(S.REFUSED_ROLE, 'relay credential is F partial only')
        if type(inc) is not int or inc < 1 or type(request['contributions']) is not list:
            reject(S.RECORD_REJECTED, 'partial RPC identity/packets')
        body = envelope.open_envelope(request['partial'])['_body']
        peer = body.get('relay_peer_id')
        pub, cert = self.lookup(peer)
        if ids.participant_id(pub) != pid:
            reject(S.REFUSED_ROLE, 'relay wrapper signer differs')
        self.trust.verify_role(cert, node_pubkey=pub, handshake_peer_id=peer, role='relay')
        return KeyEntry(pub, live=True, fenced=False)

    def verify(self, preimage, pub):
        # Called only AFTER the original RpcAuth signature, canonical checks,
        # package/run/method and payload digest have passed B6 precedence.
        request = cbor.decode(preimage)
        verified = envelope.verify('trunk-partial', request['partial'], pub)
        if verified.body.get('relay_peer_id') != ids.peer_id(pub):
            reject(S.REFUSED_ROLE, 'partial peer differs from authenticated relay')
        context_check(verified.body, self.binding)


class FairnessKeyCache:
    """Revision-bounded, size-bounded local cache of verified live participant public keys (Item 6 / N5).

    Populated strictly AFTER authoritative authentication inside an admission slot (or
    from a non-linearizable local watch projection). Prevents unauthenticated requests
    from triggering linearizable control-store reads ahead of admission.
    """

    def __init__(
        self,
        *,
        max_entries: int = 65536,
        max_rev_lag: int = 64,
        ttl_s: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_entries < 1 or max_rev_lag < 0 or ttl_s <= 0:
            raise ValueError("invalid FairnessKeyCache bounds")
        self.max_entries = int(max_entries)
        self.max_rev_lag = int(max_rev_lag)
        self.ttl_s = float(ttl_s)
        self._clock = clock
        self._entries: OrderedDict[tuple[str, int], tuple[bytes, int, float]] = OrderedDict()
        self._lock = threading.Lock()

    def put(self, participant_id: str, incarnation: int, node_pubkey: bytes, *, revision: int = 0) -> None:
        if not isinstance(node_pubkey, (bytes, bytearray)) or len(node_pubkey) != 32:
            return
        key = (str(participant_id), int(incarnation))
        now = self._clock()
        with self._lock:
            self._entries[key] = (bytes(node_pubkey), int(revision), now)
            self._entries.move_to_end(key)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)

    def get(self, participant_id: str, incarnation: int, *, current_revision: int | None = None) -> bytes | None:
        key = (str(participant_id), int(incarnation))
        now = self._clock()
        with self._lock:
            row = self._entries.get(key)
            if row is None:
                return None
            pub, rev, cached_at = row
            if (now - cached_at) > self.ttl_s:
                self._entries.pop(key, None)
                return None
            if current_revision is not None and (int(current_revision) - rev) > self.max_rev_lag:
                self._entries.pop(key, None)
                return None
            self._entries.move_to_end(key)
            return pub

    def invalidate(self, participant_id: str, incarnation: int | None = None) -> None:
        with self._lock:
            if incarnation is None:
                for k in [k for k in self._entries if k[0] == participant_id]:
                    self._entries.pop(k, None)
            else:
                self._entries.pop((str(participant_id), int(incarnation)), None)


def verify_signed_rpc_auth_identity(
    signed_rpc_auth: bytes,
    key_directory=None,
    *,
    method: str | None = None,
    payload_bytes: bytes | None = None,
    key_cache: FairnessKeyCache | None = None,
    current_revision: int | None = None,
    allow_store_read: bool = False,
) -> str | None:
    """Cryptographically verify ``signed_rpc_auth`` for fair queuing with ZERO pre-admission store reads (F7 / N5).

    1. Parses the canonical envelope and validates ``method`` and ``payload_digest``
       before touching any key table (closes F7 captured-wrapper replay residue).
    2. Resolves ``node_pubkey`` strictly from ``key_cache`` (revision-bounded) or
       ``key_directory.lookup_cached`` (in-memory watch projection). Never triggers a
       linearizable control-store read unless ``allow_store_read=True`` (default False).
    3. Verifies ``signer_key_id == kid(pub)`` and the Ed25519 signature over the
       ``rpc-auth`` preimage. Returns ``"pid:<participant_id>"`` ONLY on full pass.
    """
    if not isinstance(signed_rpc_auth, (bytes, bytearray)) or not (0 < len(signed_rpc_auth) <= 4096):
        return None
    try:
        env = envelope.open_envelope(bytes(signed_rpc_auth))
        body = env.get("_body")
        raw_body = env.get("body")
        sig = env.get("sig")
        signer_kid = env.get("signer_key_id")
        if not isinstance(body, dict) or not isinstance(raw_body, bytes) or not isinstance(sig, bytes):
            return None
        pid = body.get("participant_id")
        inc = body.get("incarnation")
        if not isinstance(pid, str) or not pid or type(inc) is not int or inc < 1 or inc > UINT64_MAX:
            return None
        if method is not None and body.get("method") != method:
            return None
        if payload_bytes is not None:
            want_digest = ids.sha256(bytes(payload_bytes))
            if body.get("payload_digest") != want_digest:
                return None
        if not ids.is_kid(signer_kid):
            return None
        pub: bytes | None = None
        if key_cache is not None:
            pub = key_cache.get(pid, inc, current_revision=current_revision)
        if pub is None and key_directory is not None:
            lookup_cached = getattr(key_directory, "lookup_cached", None)
            if callable(lookup_cached):
                entry = lookup_cached(pid, inc)
                if entry is not None and entry.live and not entry.fenced:
                    pub = entry.node_pubkey
            elif allow_store_read:
                entry = key_directory.lookup(pid, inc)
                if entry is not None and entry.live and not entry.fenced:
                    pub = entry.node_pubkey
        if not isinstance(pub, bytes) or len(pub) != 32:
            return None
        if signer_kid != ids.kid(pub):
            return None
        VerifyKey(pub).verify(envelope.preimage("rpc-auth", raw_body), sig)
        return "pid:" + pid
    except Exception:
        return None


class RpcAuthenticator:
    def __init__(self, key_directory: KeyDirectory, *, binding: Mapping[str, str], policy: NegotiationPolicy, reply_cache: ReplyCache | None = None, trunk_contribution_key: Callable[[str, int, bytes], KeyEntry | None] | None = None, relay_partial_key=None, relay_partial_verify=None):
        context_check(binding, binding)
        self.trunk_contribution_key = trunk_contribution_key
        self.relay_partial_key = relay_partial_key
        self.relay_partial_verify = relay_partial_verify or getattr(relay_partial_key, 'verify', None)
        self.key_directory = key_directory
        self.binding = dict(binding)
        self.policy = policy
        self.reply_cache = reply_cache if reply_cache is not None else MemoryReplyCache()

    def verify_fairness_identity(self, signed_rpc_auth: bytes, *, method: str = "",
                                 payload_bytes: bytes | None = None) -> str | None:
        """Verify Ed25519 signature against key_directory without replay-cache side effects (F7).

        The wrapper must be signed for THIS method and THIS payload: a wrapper captured from another
        request of the participant names nobody (the caller then charges the connection)."""
        return verify_signed_rpc_auth_identity(
            signed_rpc_auth, self.key_directory, method=method or None, payload_bytes=payload_bytes)

    def authenticate(self, signed_rpc_auth: bytes, *, service: str, method: str, payload_preimage: bytes, pb_protocol_version: int, join_node_pubkey: bytes | None) -> AuthContext:
        if len(signed_rpc_auth) > 4096:
            reject(S.RECORD_REJECTED, 'RpcAuth envelope exceeds 4 KiB')
        raw = _signature_material(signed_rpc_auth)
        # Body is opaque until signature verification. Missing key-directory fields
        # cannot resolve a signer, but canonical/schema classification still runs.
        body_hint = None
        if isinstance(raw.get('body'), bytes):
            try:
                body_hint = _signature_material(raw['body'])
            except DynError:
                pass
        entry = None
        frozen_contribution = False
        relay_partial = False
        pub = join_node_pubkey if method == 'Join' else None
        if isinstance(body_hint, dict) and type(body_hint.get('incarnation')) is int and 0 <= body_hint['incarnation'] <= UINT64_MAX and ids.is_hex64(body_hint.get('participant_id')):
            if body_hint['incarnation'] != 0:
                entry = self.key_directory.lookup(body_hint['participant_id'], body_hint['incarnation'])
                # B3.5.3: only DynTrunk.Contribute can use a frozen key.
                # at round open. F supplies the signed freeze/round validator.
                if (entry is None or entry.fenced or not entry.live) and (service, method) == ('DynTrunk', 'Contribute') and self.trunk_contribution_key is not None:
                    frozen_entry = self.trunk_contribution_key(body_hint['participant_id'], body_hint['incarnation'], payload_preimage)
                    if frozen_entry is not None:
                        entry = frozen_entry
                        frozen_contribution = True
                if (service, method) == ('DynTrunk', 'Contribute'):
                    try:
                        partial = 'partial' in cbor.decode(payload_preimage)
                    except (cbor.CanonicalError, TypeError):
                        partial = False
                    if partial:
                        if self.relay_partial_key is None:
                            reject(S.REFUSED_ROLE, 'certified relay partial authenticator unavailable')
                        entry = self.relay_partial_key(body_hint['participant_id'], body_hint['incarnation'], payload_preimage)
                        if entry is None:
                            reject(S.REFUSED_ROLE, 'uncertified relay partial')
                        relay_partial = True
                        frozen_contribution = False
                pub = entry.node_pubkey if entry else None
            elif join_node_pubkey is not None:
                pub = join_node_pubkey
        if pub is not None and isinstance(pub, bytes) and len(pub) == 32 and isinstance(raw.get('body'), bytes) and isinstance(raw.get('sig'), bytes):
            try:
                VerifyKey(pub).verify(envelope.preimage('rpc-auth', raw['body']), raw['sig'])
            except (BadSignatureError, ValueError):
                reject(S.BAD_SIGNATURE, 'RpcAuth signature')
            if ids.is_kid(raw.get('signer_key_id')) and raw['signer_key_id'] != ids.kid(pub):
                reject(S.BAD_SIGNATURE, 'RpcAuth signer_key_id')
        env = envelope.open_envelope(signed_rpc_auth)
        b = env['_body']
        if pub is None or not isinstance(pub, bytes) or len(pub) != 32:
            # No cryptographic result is possible: stop after structural checks.
            try:
                schema(b, RPC_SCHEMA)
            except DynError as exc:
                if exc.status == S.RECORD_REJECTED:
                    reject(S.BAD_CANONICAL, 'unverified RpcAuth field type')
                raise
            reject(S.WRONG_INCARNATION if b['incarnation'] == 0 else S.INCARNATION_STALE,
                   'RpcAuth signer cannot be resolved')
        # B6.3.1: authenticated duplicate-field canonical failures precede
        # missing/unknown wrapper fields, after signature and canonical decoding.
        if type(pb_protocol_version) is not int or b.get('protocol_version') != pb_protocol_version:
            reject(S.BAD_CANONICAL, 'protobuf/signed protocol mismatch')
        schema(b, RPC_SCHEMA)
        _rpc_schema(b)
        self.policy.check_version(b['protocol_version'])
        self.policy.check_package(b['package_digest'])
        context_check(b, self.binding)
        if b['method'] != method:
            reject(S.RECORD_REJECTED, 'RPC method differs from signature')
        if b['payload_digest'] != ids.sha256(payload_preimage):
            reject(S.PAYLOAD_FORK, 'payload digest differs from signed wrapper')
        if b['incarnation'] == 0:
            if method != 'Join':
                reject(S.WRONG_INCARNATION, 'incarnation zero is Join-only (G21)')
            if join_node_pubkey is None or len(join_node_pubkey) != 32 or b['participant_id'] != ids.participant_id(join_node_pubkey):
                reject(S.WRONG_INCARNATION, 'Join identity differs from node key')
            pub = join_node_pubkey
        else:
            # [DECISION] Unknown, fenced and not-live all map to INCARNATION_STALE;
            # WRONG_INCARNATION is reserved for zero/non-Join and key/id mismatch.
            # A's lookup must linearizably re-read on cache currency mismatch.
            if entry is None or ((entry.fenced or not entry.live) and not frozen_contribution):
                reject(S.INCARNATION_STALE, 'unknown, fenced or non-live incarnation')
            pub = entry.node_pubkey
            if len(pub) != 32 or b['participant_id'] != ids.participant_id(pub):
                reject(S.WRONG_INCARNATION, 'directory key does not bind participant')
        v = envelope.verify('rpc-auth', signed_rpc_auth, pub)
        if relay_partial:
            if not callable(self.relay_partial_verify):
                reject(S.REFUSED_ROLE, 'certified relay partial verifier unavailable')
            self.relay_partial_verify(payload_preimage, pub)
        ctx = AuthContext(**{k: b[k] for k in RPC_SCHEMA if k != 'v'}, signer_pubkey=pub,
                          rpc_auth_cid=v.record_cid, relay_partial=relay_partial)
        self.reply_cache.check(ctx.request_key, ctx.payload_digest)
        return ctx

    def remember_reply(self, context: AuthContext, reply: bytes):
        """Call only after receiving the durable transaction result."""
        self.reply_cache.store(context.request_key, context.payload_digest, reply)
