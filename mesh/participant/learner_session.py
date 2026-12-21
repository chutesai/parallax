"""Learner-side two-tier session client (opens session on ONE relay, renews, fails over)."""
from __future__ import annotations

import os
import random
import threading
import time
from typing import Any, Callable, Mapping, Sequence

from mesh.control import learner_tier as LT
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D


def note_grant_refused(learner) -> bool:
    """The supervisor's grant dispatch reports a ``REFUSED_AUTH`` answer to the learner's session client,
    if the learner has one (see ``LearnerSessionClient.note_grant_refused``). Never raises."""
    try:
        client = getattr(getattr(getattr(learner, "session", None), "sink", None), "learner_session_client", None)
        note = getattr(client, "note_grant_refused", None)
        return bool(note()) if callable(note) else False
    except Exception:
        return False


def shuffle_relays_for_learner(relays: Sequence[bytes], participant_id: str) -> list[bytes]:
    """Deterministic per-learner Fisher-Yates shuffle so relay kills fan out evenly across all R-1 survivors."""
    seen: set[bytes] = set()
    uniq: list[bytes] = []
    for r in relays:
        b = bytes(r)
        if b not in seen:
            seen.add(b)
            uniq.append(b)
    uniq.sort()
    seed_int = int.from_bytes(ids.sha256(str(participant_id).encode("utf-8"))[:8], "big")
    random.Random(seed_int).shuffle(uniq)
    return uniq


class LearnerSessionClient:
    """Maintains a single live relay-vouched session for a two-tier learner.

    * Opens a session bound to ONE relay with a fresh 16-byte ``session_nonce``.
    * Renews via the same ``(relay, session_nonce)`` (0 store writes on the relay).
    * On relay failure or ``RELAY_BUSY`` ("relay full"), applies randomized jitter +
      exponential backoff, generates a new ``session_nonce``, switches to the next relay
      in its per-learner shuffled order (atomically superseding the old session fleet-wide),
      and refreshes ``current_proof``.
    * Exposes ``proof()`` as a thread-safe ``learner_proof_provider`` callback for
      ``TrainerDataClient`` (grants), ``LearnerTrunkAuth`` (trunk offers), and
      ``BackboneClient`` (expert evidence).
    """

    def __init__(
        self,
        run_object: Mapping[str, Any],
        *,
        seed: bytes,
        incarnation: int,
        relays: Sequence[bytes],
        admission_record: bytes | None = None,
        send_fn: Callable[[bytes, dict[str, Any]], dict[str, Any]] | None = None,
        pool: Any = None,
        signer: Any = None,
        clock_ms: Callable[[], int] | None = None,
        on_proof_update: Callable[[bytes, bytes], None] | None = None,
        shuffle_relays: bool = False,
        composer_count: int = 1,
        failover_jitter_s: float = 0.5,
        failover_backoff_base_s: float = 0.1,
        failover_backoff_max_s: float = 2.0,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        if not relays:
            raise DynError(D.RETRY_UNAVAILABLE, "LearnerSessionClient requires at least one relay")
        self.ro = dict(run_object)
        self.seed = bytes(seed)
        self.pubkey = envelope.pubkey_of_seed(self.seed)
        self.participant_id = ids.participant_id(self.pubkey)
        self.incarnation = int(incarnation)
        self._shuffle_relays = bool(shuffle_relays)
        self._relays: list[bytes] = (
            shuffle_relays_for_learner(relays, self.participant_id)
            if self._shuffle_relays
            else [bytes(r) for r in relays]
        )
        self._relay_idx = 0
        self._admission_record = None if admission_record is None else bytes(admission_record)
        self._send_fn = send_fn
        self._pool = pool
        self._signer = signer
        self._clock_ms = clock_ms or (lambda: int(time.time() * 1000))
        self.on_proof_update = on_proof_update
        self._failover_jitter_s = max(0.0, float(failover_jitter_s))
        self._failover_backoff_base_s = max(0.0, float(failover_backoff_base_s))
        self._failover_backoff_max_s = max(self._failover_backoff_base_s, float(failover_backoff_max_s))
        self._sleep_fn = sleep_fn or time.sleep
        self._rng = random.Random(int.from_bytes(os.urandom(8), "big"))
        self._consecutive_failures: int = 0
        self._lock = threading.RLock()
        self._nonce: bytes = os.urandom(16)
        self._session_seq: int = 0
        self._rpc_seq: int = 0
        self._current_proof: bytes | None = None
        self._session_expires_ms: int = 0
        self._composer_count: int = max(1, min(64, int(composer_count)))
        self._composer_base: int = 0
        self._keepalive_thread: threading.Thread | None = None
        self._keepalive_stop = threading.Event()
        self.keepalive_renewals: int = 0
        self.keepalive_failures: int = 0
        # The one request the active relay answered last (``heartbeat`` fails over inside one call, and a
        # relay that does not answer costs its timeout first): this client's clock just before that request
        # left, the relay it went to, and whether it opened a session (the first request of a fresh nonce,
        # which no earlier vouch can hold). Read by the boot to bracket the relay's signed time.
        self.last_attempt_sent_ms: int | None = None
        self.last_attempt_peer: bytes | None = None
        self.last_attempt_opened_session: bool = False
        # Sealed attestation only: the learner's continuity chain (mesh.participant.attest.client.Continuity),
        # set by the boot. None: this client sends and expects nothing about attestation.
        self.attestation: Any = None
        self.attestation_holds: int = 0
        # Set only inside ``open_on``: one request to the named relay with this many seconds at most,
        # and no failover inside the call. None everywhere else (every request as before).
        self._one_attempt_timeout_s: float | None = None
        # Sealed legacy_trunk_home.outage.relay_loss_wait_s only (see note_grant_refused); never set otherwise.
        _home = self.ro.get("legacy_trunk_home")
        _outage = _home.get("outage") if isinstance(_home, Mapping) else None
        _wait = _outage.get("relay_loss_wait_s") if isinstance(_outage, Mapping) else None
        self._reopen_on_refusal: bool = type(_wait) is int and _wait > 0
        self._refused_nonce: bytes | None = None
        self._last_refusal_reopen_ms: int = 0
        self.refusal_reopens: int = 0

    @property
    def active_relay(self) -> bytes:
        with self._lock:
            return self._relays[self._relay_idx]

    @property
    def composer_base(self) -> int:
        with self._lock:
            return self._composer_base

    @property
    def composer_count(self) -> int:
        with self._lock:
            return self._composer_count

    @property
    def current_proof(self) -> bytes | None:
        with self._lock:
            return self._current_proof

    def set_relays(self, relays: Sequence[bytes]) -> None:
        """Follow live signed RelaySet updates while keeping the current active relay if still present."""
        new_relays = (
            shuffle_relays_for_learner(relays, self.participant_id)
            if self._shuffle_relays
            else [bytes(r) for r in relays]
        )
        if not new_relays:
            return
        with self._lock:
            cur = self._relays[self._relay_idx] if self._relays else None
            self._relays = new_relays
            if cur is not None and cur in new_relays:
                self._relay_idx = new_relays.index(cur)
            else:
                self._relay_idx = 0

    def note_grant_refused(self) -> bool:
        """A grant request sent with this session's proof was refused for authorization (``REFUSED_AUTH``).

        Acts only in a run that seals ``legacy_trunk_home.outage.relay_loss_wait_s``; otherwise nothing.
        The grants authority takes a learner's session back (``learner-reclaimed``, at the session's
        epoch) when the relay that vouches for it stops vouching for longer than the vouch allows: a
        relay that stood still, or was cut off. From then on every proof of that epoch is refused
        (``learner session epoch already reclaimed after departure``) and only a session of a higher
        epoch is accepted. Nothing tells the learner: the relay, once it runs again, still knows the
        session and goes on renewing it, so this client never sees a lapse and never opens another
        one; the learner was refused for as long as it lived (seen with real processes: two relays
        stopped for 45 s, the heartbeat in flight answered when they were continued).

        This only records the refusal against the session in use. The next ``heartbeat`` (or the
        next ``proof`` a request asks for) then opens a NEW session, with a new nonce and so the next
        epoch, instead of renewing the refused one: at most once per session lease, and only while
        this client holds the refused session as live (one that lapsed here is replaced anyway).
        A learner that is fenced or revoked is refused the new session by the relay as it was
        refused the old one. Nothing is sent from here.
        """
        if not self._reopen_on_refusal:
            return False
        self._refused_nonce = self._nonce
        return True

    def _refusal_reopen_due(self, now_ms: int) -> bool:
        refused = self._refused_nonce
        if refused is None or refused != self._nonce or self._current_proof is None:
            return False
        if self._session_expires_ms <= 0 or now_ms >= self._session_expires_ms:
            return False  # lapsed here: the next heartbeat rotates it anyway
        pol = LT.optional(self.ro) or {}
        lease_ms = int(pol.get("session_lease_ms", LT.DEFAULT_SESSION_LEASE_MS))
        return not (self._last_refusal_reopen_ms and now_ms - self._last_refusal_reopen_ms < lease_ms)

    def _reopen_if_refused(self, now_ms: int) -> None:
        """Under the lock, at the start of a heartbeat: rotate the session a grant refusal was recorded for."""
        due = self._refusal_reopen_due(now_ms)
        self._refused_nonce = None
        if not due:
            return
        self._last_refusal_reopen_ms = now_ms
        self.refusal_reopens += 1
        print(f"LEARNER_SESSION_REOPENED_AFTER_REFUSAL participant={self.participant_id[:12]} "
              f"incarnation={self.incarnation} reopens={self.refusal_reopens} (a grant request was refused for "
              f"authorization while this session was held as live: a new session, of the next epoch, is opened)",
              flush=True)
        self._rotate_session()

    def proof(self) -> bytes | None:
        """Callable provider suitable for grants, trunk auth, and expert evidence.

        Proactively refreshes the relay-vouched session when the cached proof is within
        one quarter of ``session_lease_ms`` (capped at 5s) of expiry so callers never
        ship an expired proof on the wire after a long step/startup pause.
        """
        with self._lock:
            cur = self._current_proof
            exp = self._session_expires_ms
            if self._refused_nonce is not None and self._refusal_reopen_due(int(self._clock_ms())):
                # Sealed relay-loss wait only (the field is never set otherwise): see note_grant_refused.
                try:
                    return self.heartbeat()
                except Exception:
                    return self._current_proof if self._current_proof is not None else cur
            if cur is not None and exp > 0 and (self._send_fn is not None or (self._pool is not None and self._signer is not None)):
                pol = LT.optional(self.ro) or {}
                lease_ms = int(pol.get("session_lease_ms", LT.DEFAULT_SESSION_LEASE_MS))
                margin_ms = min(3_000, max(1_000, lease_ms // 5))
                if int(self._clock_ms()) >= exp - margin_ms:
                    try:
                        return self.heartbeat()
                    except DynError as exc:
                        if exc.status in (D.REVOKED, D.REFUSED_AUTH):
                            return cur
                        return cur
                    except Exception:
                        return cur
            return self._current_proof

    def proof_and_composer(self) -> tuple[bytes | None, int]:
        """The session proof and the composer id base of the SAME session, read together.

        A caller that signs something naming its composer id must not combine the id of one
        session with the proof of the next (``proof()`` can reopen a lapsed session)."""
        with self._lock:
            proof = self.proof()
            return proof, int(self._composer_base)

    def start_keepalive(self, *, period_s: float | None = None) -> bool:
        """Renew the session from a thread of its own, so that a caller blocked in a long
        operation (a pull of expert versions longer than the session lease) does not let the
        session lapse.  Not started by this class: a caller that wants it calls this once.
        Renews when a third of the lease has passed since the last renewal by anyone."""
        with self._lock:
            if self._keepalive_thread is not None and self._keepalive_thread.is_alive():
                return False
            pol = LT.optional(self.ro) or {}
            lease_s = int(pol.get("session_lease_ms", LT.DEFAULT_SESSION_LEASE_MS)) / 1000.0
            period = float(period_s) if period_s else max(0.5, lease_s / 3.0)
            self._keepalive_stop = stop = threading.Event()

            def _loop() -> None:
                while not stop.wait(min(1.0, period / 2.0)):
                    with self._lock:
                        exp = self._session_expires_ms
                    # Nothing to renew before the first open; skip when someone renewed recently.
                    if exp <= 0 or int(self._clock_ms()) < exp - int((lease_s - period) * 1000.0):
                        continue
                    try:
                        self.heartbeat()
                        self.keepalive_renewals += 1
                    except Exception:  # noqa: BLE001 - the next tick tries again
                        self.keepalive_failures += 1

            self._keepalive_thread = threading.Thread(target=_loop, name="learner-session-keepalive", daemon=True)
            self._keepalive_thread.start()
            return True

    def stop_keepalive(self) -> None:
        self._keepalive_stop.set()
        t = self._keepalive_thread
        if t is not None and t is not threading.current_thread():
            t.join(timeout=5.0)
        self._keepalive_thread = None

    def _default_send_via_pool(self, relay_peer: bytes, payload: dict[str, Any]) -> dict[str, Any]:
        if self._pool is None or self._signer is None:
            raise DynError(D.RETRY_UNAVAILABLE, "no transport configured for LearnerSessionClient")
        raw = cbor.encode(payload)
        self._rpc_seq += 1
        seq = self._rpc_seq
        auth = self._signer.sign("Heartbeat", raw, sequence=seq)
        _lt_pol = LT.optional(self.ro) or {}
        _vouch_s = float(_lt_pol.get("vouch_period_ms", LT.DEFAULT_VOUCH_PERIOD_MS)) / 1000.0
        _hb_timeout_s = max(12.0, _vouch_s + 6.0)
        _budget_s = max(20.0, _hb_timeout_s * 1.5)
        if self._one_attempt_timeout_s is not None:
            _hb_timeout_s = _budget_s = max(0.05, min(_hb_timeout_s, float(self._one_attempt_timeout_s)))
        try:
            client = self._pool.client_for(relay_peer) if hasattr(self._pool, "client_for") else None
            if client is not None:
                reply = client.heartbeat(auth, raw, timeout_s=_hb_timeout_s)
            else:
                _peer, reply = self._pool.call(
                    lambda c, t, cn: c.heartbeat(auth, raw, timeout_s=t, cancel=cn),
                    budget_s=_budget_s,
                    attempt_s=_hb_timeout_s,
                )
        finally:
            if hasattr(self._signer, "forget_reply"):
                self._signer.forget_reply("Heartbeat", seq)
        if not reply.ok:
            raise DynError(reply.status, "learner_tier heartbeat refused")
        doc = cbor.decode(reply.body) if reply.body else {}
        links = doc.get("validator_set_links") if isinstance(doc, dict) else None
        if links:
            # Sealed validator rotation only (a relay of another run sends no such field): take the signed
            # validator set links. Each is verified from the sealed set; a bad or forked one is ignored.
            from mesh.control import validator_set as _vs
            if _vs.feed_links(self.ro, links) > 0:
                _vs.keep_links(self.ro)          # beside the admission record, for the rank process and later starts
        return doc

    def _rotate_session(self) -> None:
        self._nonce = os.urandom(16)
        self._session_seq = 0
        self._current_proof = None
        self._session_expires_ms = 0

    def _failover_delay_s(self, fail_step: int) -> float:
        jitter = self._rng.uniform(0.0, self._failover_jitter_s) if self._failover_jitter_s > 0.0 else 0.0
        exp_step = max(0, int(fail_step))
        backoff = (
            min(self._failover_backoff_max_s, self._failover_backoff_base_s * (2 ** min(exp_step, 6)))
            if self._failover_backoff_base_s > 0.0 and exp_step > 0
            else 0.0
        )
        return backoff + jitter

    def reopen_on_next_relay(self) -> bytes:
        """Move this session to the next relay of the list, as a failover does (a fresh session nonce, the
        next relay), without waiting for a failure. Used at start by a learner whose outside time query gave
        no measurement: it needs the signed time of several distinct relays (mesh/participant/boot.py)."""
        with self._lock:
            if len(self._relays) < 2:
                raise DynError(D.RETRY_UNAVAILABLE, "no other relay to open the session on")
            self._relay_idx = (self._relay_idx + 1) % len(self._relays)
            self._rotate_session()
            return self.heartbeat()

    def reopen_on(self, relay: bytes) -> bytes:
        """Move this session to ``relay`` (one of the list), as a failover does: a fresh session nonce on
        that relay. Used by a learner whose own measurement says a nearer relay answers again."""
        with self._lock:
            relay = bytes(relay)
            if relay not in self._relays:
                raise DynError(D.RETRY_UNAVAILABLE, "relay is not in the session's relay list")
            if relay == self._relays[self._relay_idx] and self._current_proof is not None:
                return self._current_proof
            self._relay_idx = self._relays.index(relay)
            self._rotate_session()
            return self.heartbeat()

    def relays_from_active(self) -> list[bytes]:
        """This client's relays in its own order, beginning with the active one."""
        with self._lock:
            return [bytes(r) for r in self._relays[self._relay_idx:] + self._relays[:self._relay_idx]]

    def open_on(self, relay_peer: bytes, *, timeout_s: float) -> bytes:
        """Open this learner's session on the NAMED relay (a fresh session nonce, as a failover does) with
        ONE request that waits at most ``timeout_s``, and no failover inside the call: a relay that does
        not answer costs that time and raises. After a failure no session is held (the nonce is rotated,
        as after any failed request); the caller opens one again. Used at start by a learner that samples
        the signed time of several relays (mesh/participant/boot.py, the majority rule)."""
        with self._lock:
            self._relay_idx = self._relays.index(bytes(relay_peer))
            self._rotate_session()
            self._one_attempt_timeout_s = float(timeout_s)
            try:
                return self.heartbeat()
            finally:
                self._one_attempt_timeout_s = None

    def heartbeat(self) -> bytes:
        """Send a relay-bound heartbeat; rotate nonce after a lapse and fail over with jitter/backoff."""
        with self._lock:
            now0 = int(self._clock_ms())
            if self._refused_nonce is not None:
                self._reopen_if_refused(now0)
            if self._session_expires_ms > 0 and now0 >= self._session_expires_ms:
                # Local session lease lapsed: MUST open a brand-new session with a fresh nonce
                # so session_epoch bumps past any departure/reclaim marker (Item 2).
                self._rotate_session()
            last_exc: Exception | None = None
            n = len(self._relays)
            attempts = n if self._one_attempt_timeout_s is None else 1   # ``open_on``: no failover
            nonce_rotated_same_relay = False
            attest_overdue = False
            attempt = 0
            while attempt < attempts:
                target_peer = self._relays[self._relay_idx]
                now = int(self._clock_ms())
                next_seq = self._session_seq + 1
                hb_bytes = LT.sign_session_heartbeat(
                    self.ro,
                    learner_seed=self.seed,
                    incarnation=self.incarnation,
                    session_seq=next_seq,
                    time_unix_ms=now,
                    relay_peer_id=target_peer,
                    session_nonce=self._nonce,
                )
                payload: dict[str, Any] = {
                    "v": 1,
                    "kind": "learner_tier_hb",
                    "heartbeat": hb_bytes,
                    "composer_count": self._composer_count,
                }
                if self._admission_record is not None:
                    payload["admission_record"] = self._admission_record
                try:
                    sender = self._send_fn or self._default_send_via_pool
                    if self.attestation is not None:   # sealed attestation only: a renewal travels with the heartbeat
                        payload.update(self.attestation.heartbeat_extra(
                            lambda p, _t=target_peer: sender(_t, p), force=attest_overdue))
                    resp = sender(target_peer, payload)
                    if self.attestation is not None:
                        self.attestation.note_reply(resp.get("attest") if isinstance(resp, dict) else None)
                    proof = resp.get("proof") if isinstance(resp, dict) else None
                    if not isinstance(proof, bytes) or not proof:
                        raise DynError(D.RETRY_UNAVAILABLE, "relay reply missing learner session proof")
                    self._session_seq = next_seq
                    self._current_proof = proof
                    self.last_attempt_sent_ms = now
                    self.last_attempt_peer = bytes(target_peer)
                    self.last_attempt_opened_session = next_seq == 1
                    self._session_expires_ms = int(resp.get("session_expires_ms", 0) or 0)
                    cbase = int(resp.get("composer_base", 0) or 0)
                    if cbase > 0:
                        self._composer_base = cbase
                    ccount = int(resp.get("composer_count", 0) or 0)
                    if ccount > 0:
                        self._composer_count = ccount
                    self._consecutive_failures = 0
                    cb = self.on_proof_update
                    if callable(cb):
                        try:
                            cb(proof, target_peer)
                        except Exception:
                            pass
                    return proof
                except DynError as exc:
                    if exc.status == D.REFUSED_DEADLINE and self.attestation is not None and not attest_overdue:
                        # The relay refused the session because this learner's attestation is overdue. Hold:
                        # same relay, same session, and present a fresh proof with the next heartbeat.
                        attest_overdue = True
                        self.attestation_holds += 1
                        last_exc = exc
                        continue
                    if exc.status in (D.REFUSED_REPLAY, D.REFUSED_TERM) and not nonce_rotated_same_relay:
                        # Relay evicted our prior session (e.g. clock skew) and refused nonce reuse loudly:
                        # rotate to a fresh session_nonce and reopen cleanly on this relay.
                        self._rotate_session()
                        nonce_rotated_same_relay = True
                        last_exc = exc
                        continue
                    # Relay full (RELAY_BUSY / RATE_LIMITED / capacity REFUSED_LIMIT) is non-terminal:
                    # try the next relay with jitter + backoff (Item 6).
                    is_relay_full = exc.status in (D.RELAY_BUSY, D.RATE_LIMITED) or (
                        exc.status == D.REFUSED_LIMIT
                        and any(tok in str(exc).lower() for tok in ("max_learners", "full", "capacity", "busy"))
                    )
                    if not is_relay_full and exc.status in (
                        D.REVOKED, D.REFUSED_AUTH, D.INCARNATION_STALE, D.REFUSED_LIMIT, D.REFUSED_BINDING,
                    ):
                        raise
                    last_exc = exc
                except Exception as exc:
                    last_exc = exc
                # Failover: advance to next relay in shuffled order, rotate session_nonce, apply jitter/backoff
                self._relay_idx = (self._relay_idx + 1) % n
                self._rotate_session()
                nonce_rotated_same_relay = False
                self._consecutive_failures += 1
                attempt += 1
                if attempt < attempts:
                    delay_s = self._failover_delay_s(self._consecutive_failures - 1)
                    if delay_s > 0.0:
                        self._sleep_fn(delay_s)
            if isinstance(last_exc, DynError):
                raise last_exc
            raise DynError(D.RETRY_UNAVAILABLE, f"all relays failed for learner session: {last_exc}")
