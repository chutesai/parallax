"""The relay's check of a learner's evidence delivery when trusted owner hosts are sealed.

A learner signs a delivery under its relay-vouched session and names, in the
header and in every row, a composer id its session was leased.  The relay's
ordinary check is tied to the present: the session of the proof must be the
learner's current one, and the id must be inside the lease that session holds
now.  A session can end between the signature and the check (the learner's
session lapsed during a long pull and was reopened, under another composer
id): the delivery was right when it was signed and the relay refused it
("learner session superseded", "signer names another id").

Under the sealed owner-host profile the relay records the lease of every
session it ends (``expert_owner_hosts.note_lease_ending``).  With that record a
delivery that fails the ordinary check is accepted when all of this holds:

* the statement is for exactly this delivery and is signed by the key of the
  proof's leaf, and that key holds a valid admission that is not revoked or
  fenced now;
* the proof was valid WHEN THE STATEMENT WAS SIGNED: a vouch signed by an
  active relay and committed by it (current or in its recorded history), the
  leaf inside it, neither expired at the signing time;
* the signature is recent (the same bound as the ordinary check: one session
  lease plus the allowed clock difference), so an old statement cannot be
  replayed later;
* the session of the proof has really ended or been superseded by a later
  session of the same participant;
* every id the delivery names is inside the lease the signer's session holds
  now, or inside a recorded ended lease of the same participant and
  incarnation whose session epoch is the proof's or a later one.

Nobody can name an id of another participant's lease, and a statement made
under a later session cannot use the ended lease of an earlier one.  Nothing
here is used unless the sealed profile selects trusted owner hosts.
"""
from __future__ import annotations

import hashlib
import threading
import time
from types import SimpleNamespace
from typing import Any, Callable

_COUNT_LOCK = threading.Lock()
COUNTERS = {"accepted_signed_under_ended_session": 0, "named_on_ended_lease": 0}


def _bump(name: str, record: Callable[[str], Any] | None) -> None:
    with _COUNT_LOCK:
        COUNTERS[name] = COUNTERS.get(name, 0) + 1
    if callable(record):
        try:
            record(f"learner_evidence_{name}")
        except Exception:  # noqa: BLE001
            pass


# Whether a run object seals trusted owner hosts, remembered per run object. The entry keeps the run
# object itself, so its address cannot be reused by another object while the entry stands, and a hit
# is a hit only for that very object.
_SEALED_BY_RO: dict[int, tuple[Any, bool]] = {}
_GUARD_CLASS: Any = None


def relay_delivery_guard(verifier: Any, run_object: Any, *, record: Callable[[str], Any] | None = None):
    """The guard a relay uses for learner evidence, or None when trusted owner
    hosts are not sealed (the relay then uses its ordinary guard, unchanged)."""
    ro = run_object if isinstance(run_object, dict) else getattr(verifier, "ro", None)
    if not isinstance(ro, dict) or getattr(verifier, "admission_store", None) is None:
        return None
    entry = _SEALED_BY_RO.get(id(ro))
    if entry is not None and entry[0] is ro:
        sealed = entry[1]
    else:
        from mesh.runtime import expert_owner_hosts as OH

        try:
            sealed = OH.owner_hosting_policy(ro) is not None
        except Exception:  # noqa: BLE001
            sealed = False
        if len(_SEALED_BY_RO) >= 64:
            _SEALED_BY_RO.clear()
        _SEALED_BY_RO[id(ro)] = (ro, sealed)
    if not sealed:
        return None
    global _GUARD_CLASS
    if _GUARD_CLASS is None:
        _GUARD_CLASS = _make_guard_class()
    guard = _GUARD_CLASS(verifier)
    guard._record_metric = record
    return guard


def _make_guard_class():
    from nacl.signing import VerifyKey

    from mesh.control import learner_tier as LT
    from mesh.runtime import expert_owner_hosts as OH
    from mesh.runtime.legacy_expert_binding import LearnerEvidenceGuard
    from mesh.wire import cbor

    class RelayDeliveryGuard(LearnerEvidenceGuard):
        _record_metric = None

        def _ended_leases(self, pid: str) -> list[dict[str, int]]:
            store = self._verifier.admission_store
            return OH.read_ended_leases(store.store, str(store.ro["run_id"]), str(pid))

        def signer_may_name(self, verified, composer_id):
            if super().signer_may_name(verified, composer_id):
                return True
            cid = int(composer_id)
            pid = getattr(verified, "participant_id", None)
            inc = getattr(verified, "incarnation", None)
            epoch = getattr(verified, "session_epoch", None)
            if not pid or inc is None or epoch is None:
                return False
            try:
                leases = self._ended_leases(str(pid))
            except Exception:  # noqa: BLE001
                return False
            for lease in leases:
                if (
                    int(lease["incarnation"]) == int(inc)
                    and int(lease["session_epoch"]) >= int(epoch)
                    and lease["composer_base"] > 0
                    and lease["composer_base"] <= cid < lease["composer_base"] + lease["composer_count"]
                ):
                    _bump("named_on_ended_lease", self._record_metric)
                    return True
            return False

        def _signed_under_a_session_since_ended(self, *, auth_bytes, run_id, dest_composer, idempotency_key, payload_digest, now_ms):
            v = self._verifier
            # Bounded before it is decoded, as in the ordinary check (this path runs on every delivery
            # the ordinary check refuses, so on every hostile one).
            raw = bytes(auth_bytes or b"")
            limit = LT.MAX_PROOF_BYTES + 4096
            if not 0 < len(raw) <= limit:
                raise ValueError("statement missing or oversized")
            obj = cbor.decode(raw, max_size=limit)
            if type(obj) is not dict or set(obj) != {"v", "body", "sig", "learner_proof"}:
                raise ValueError("malformed statement")
            body, sig, proof_bytes = obj["body"], obj["sig"], obj["learner_proof"]
            if (
                type(body) is not dict or type(sig) is not bytes or len(sig) != 64
                or type(proof_bytes) is not bytes or not 0 < len(proof_bytes) <= LT.MAX_PROOF_BYTES
            ):
                raise ValueError("malformed statement")
            if (
                body["run_id"] != str(run_id)
                or int(body["dest_composer"]) != int(dest_composer)
                or body["idempotency_key"] != str(idempotency_key)
                or bytes(body["payload_digest"]) != bytes(payload_digest)
                or bytes(body["proof_digest"]) != hashlib.sha256(proof_bytes).digest()
            ):
                raise ValueError("statement is not for this delivery")
            pid, inc, ts = str(body["participant_id"]), int(body["incarnation"]), int(body["signed_at_ms"])
            now = int(now_ms) if now_ms is not None else int(time.time() * 1000)
            ro_v = getattr(v, "ro", None) or {}
            max_skew = int((ro_v.get("timing") or {}).get("max_skew", 5_000))
            lease_ms = int((getattr(v, "policy", None) or {}).get("session_lease_ms", LT.DEFAULT_SESSION_LEASE_MS))
            if not (ts <= now + max_skew and now - ts <= lease_ms + max_skew):
                raise ValueError("statement is not recent")
            proof = LT.decode_session_proof(proof_bytes)
            leaf = proof["leaf"]
            if leaf["participant_id"] != pid or int(leaf["incarnation"]) != inc:
                raise ValueError("proof is for another participant")
            # The statement's signature FIRST, by the key the proof's leaf names, before anything is read
            # from the control store: a session proof is seen by every relay it is shown to, and without
            # this order anyone holding one (and no key) made the relay read its vouch and vouch history
            # on each delivery. That the key is the admitted one, in a vouch a relay committed, is
            # established below, as before.
            pub = bytes(leaf["node_pubkey"])
            VerifyKey(pub).verify(LT.DOMAIN_EXPERT_EVIDENCE + cbor.encode(body), bytes(sig))
            # The proof as of the moment of the signature.
            vouch = LT.verify_relay_vouch(
                proof["vouch_bytes"], run_object=ro_v, active_relays=v.active_relays(), now_ms=ts, check_expiry=True,
            )
            if bytes(leaf["relay_peer_id"]) != bytes(vouch["relay_peer_id"]):
                raise ValueError("leaf is of another relay")
            if not LT.verify_merkle_proof(leaf, proof["merkle_path"], vouch["session_set_root"]):
                raise ValueError("leaf is not in the vouch")
            if not ts < int(leaf["session_expires_ms"]):
                raise ValueError("session had expired when the statement was signed")
            # The vouch was committed by its relay: the current one or one in its recorded history.
            store = v.admission_store
            committed_ok = False
            row, _rev = store._safe_get(store.vouch_key(bytes(vouch["relay_peer_id"])))
            if row is not None:
                try:
                    cur = LT.verify_relay_vouch(row.value, run_object=ro_v, active_relays=v.active_relays(), check_expiry=False)
                    committed_ok = (
                        (cur["vouch_seq"] == vouch["vouch_seq"] and cur["session_set_root"] == vouch["session_set_root"])
                        or (cur["prev_vouch_seq"] == vouch["vouch_seq"] and cur["prev_session_set_root"] == vouch["session_set_root"])
                    )
                except Exception:  # noqa: BLE001
                    committed_ok = False
            if not committed_ok:
                hist, _lease = store.read_vouch_history(bytes(vouch["relay_peer_id"]))
                entry = hist.get(int(vouch["vouch_seq"])) if hist else None
                committed_ok = bool(
                    entry is not None and entry[0] == vouch["session_set_root"] and entry[1] == vouch["expires_unix_ms"]
                )
            if not committed_ok:
                raise ValueError("vouch of the proof was not committed")
            admit_raw, admit = store.read_admission_record(pid, incarnation=inc, now_ms=now)
            if (
                bytes(admit["node_pubkey"]) != pub
                or hashlib.sha256(admit_raw).digest() != bytes(leaf["admission_record_digest"])
            ):
                raise ValueError("admission record is for another key")
            store.check_not_revoked_or_fenced(pid, inc)
            # The session of the proof is gone: ended, or superseded by a later one of this participant.
            epoch = int(leaf["session_epoch"])
            ptr = store.read_session_pointer(pid)
            if ptr is not None:
                if int(ptr["incarnation"]) != inc or int(ptr["session_epoch"]) <= epoch:
                    raise ValueError("the session of the proof is the current one")
            elif not any(
                int(e["incarnation"]) == inc and int(e["session_epoch"]) >= epoch for e in self._ended_leases(pid)
            ):
                raise ValueError("no record that the session of the proof ended")
            return SimpleNamespace(
                participant_id=pid, incarnation=inc, node_pubkey=pub, session_epoch=epoch,
                relay_peer_id=bytes(vouch["relay_peer_id"]), signed_under_ended_session=True,
            )

        def verify_signed_evidence(self, *, auth_bytes, run_id, dest_composer, idempotency_key, payload_digest, now_ms=None):
            try:
                return super().verify_signed_evidence(
                    auth_bytes=auth_bytes, run_id=run_id, dest_composer=dest_composer,
                    idempotency_key=idempotency_key, payload_digest=payload_digest, now_ms=now_ms,
                )
            except Exception as first:  # noqa: BLE001
                try:
                    verified = self._signed_under_a_session_since_ended(
                        auth_bytes=auth_bytes, run_id=run_id, dest_composer=dest_composer,
                        idempotency_key=idempotency_key, payload_digest=payload_digest, now_ms=now_ms,
                    )
                except Exception:  # noqa: BLE001
                    raise first from None
                self.rejected_count -= 1
                self.verified_count += 1
                _bump("accepted_signed_under_ended_session", self._record_metric)
                return verified

    return RelayDeliveryGuard
