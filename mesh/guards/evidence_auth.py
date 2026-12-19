"""Signed expert evidence: who sent it, and has the owner seen it before.

An expert owner folds evidence that learners deliver through a relay. With the sealed key
`require_signed_expert_evidence` the owner itself checks, for every delivery:

1. the delivery is signed by the participant it names, and that participant holds a live admitted
   session. The key comes from the validator-quorum-signed admission record inside the learner's
   session proof, the same record and proof the relays verify when a learner-tier member opens a
   session (`mesh.control.learner_tier.verify_expert_evidence_auth`); the owner is fed no key list;
2. the signed body carries a per-identity sequence number above every number already accepted
   from that identity, so a copy of a genuine delivery is dropped, and dropped without a strike
   against its author (anybody on the path can replay somebody else's bytes);
3. the evidence does not name a participant other than its signer.

Nothing here strikes the NAMED participant: a forged signature proves nothing about the name in
it. Only a sender whose signature verified can be struck, and only for what it signed.

Learner side: `next_evidence_seq` returns the number to put into the signed body (``None`` unless
sealed, and then the body is exactly what it was before).
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

_MAX_IDENTITIES = 65_536
_SEQ_LOCK = threading.Lock()
_LAST_SEQ: dict[tuple[str, int], int] = {}


def required(run_object: Mapping[str, Any] | None) -> bool:
    """Whether the sealed block asks owners to check evidence signatures and sequence numbers."""
    from mesh.control import update_guards as UG

    pol = UG.UpdateGuardsPolicy.from_run_object(run_object) if run_object is not None else None
    return bool(pol is not None and pol.require_signed_expert_evidence)


def next_evidence_seq(run_object: Mapping[str, Any] | None, participant_id: str, incarnation: int) -> int | None:
    """Learner side: the next sequence number of this identity, or ``None`` when not sealed.

    Microseconds since the epoch, forced strictly increasing within the process: a restarted
    learner continues above everything it sent before without keeping a file.
    """
    if not required(run_object):
        return None
    key = (str(participant_id), int(incarnation))
    with _SEQ_LOCK:
        val = max(_LAST_SEQ.get(key, 0) + 1, time.time_ns() // 1000)
        _LAST_SEQ[key] = val
        if len(_LAST_SEQ) > _MAX_IDENTITIES:
            _LAST_SEQ.pop(next(iter(_LAST_SEQ)))
        return val


def evidence_grant_ids(run_object: Mapping[str, Any] | None, participant_id: str, incarnation: int, key: str) -> tuple[str, ...]:
    """Learner side: the completed grants this evidence delivery cites (``()`` unless grant-bound
    weights are sealed). ``key`` names what the evidence is for (an owner destination or an expert):
    a grant is cited once per key. Same ledger as the trunk offers (`mesh.guards.grant_citation`)."""
    from mesh.guards import grant_citation as GC

    led = GC.ledger_for(run_object, participant_id, incarnation, create=False)
    if led is None:
        return ()
    return tuple(led.cite(f"evidence:{key}").grant_ids)


def owner_control_store(run_object: Mapping[str, Any] | None, env: Mapping[str, str] | None = None) -> Any | None:
    """An owner's read access to the control store, from the same deployment setting the trunk
    homes use for theirs (where the store is, not what the run does). ``None`` when not configured:
    grant-bound evidence is then refused retryably, nobody is struck, and the owner says so."""
    env_map = os.environ if env is None else env
    eps_raw = str(env_map.get("MESH_OPEN_ADMISSION_ETCD_ENDPOINTS", "") or "").strip()
    if not eps_raw or not isinstance(run_object, Mapping):
        return None
    from mesh.control.client import EtcdControlStore

    eps = [(e if "://" in e else f"http://{e}") for e in (x.strip() for x in eps_raw.split(",")) if e]
    cid_hex = str(env_map.get("MESH_OPEN_ADMISSION_ETCD_CLUSTER_ID", "") or "").strip()
    return EtcdControlStore(eps, timeout=2.0, expected_cluster_id=(int(cid_hex, 16) if cid_hex else None)) if eps else None


@dataclass(frozen=True)
class EvidenceAuth:
    ok: bool
    reason: str = ""
    participant_id: str = ""
    incarnation: int = 0
    node_pubkey: bytes = b""
    seq: int = 0
    retryable: bool = False
    grant_ids: tuple[str, ...] = ()
    auth_tokens: int = 0
    # The authenticated sender to hold responsible, or "" when nobody can be (forged, replayed,
    # unavailable): the participant NAMED in a bad delivery is never it.
    strike_identity: str = ""


class OwnerEvidenceAuthenticator:
    """One per expert owner process. Thread-safe."""

    def __init__(
        self,
        learner_verifier: Any,
        *,
        state_dir: str | os.PathLike | None = None,
        clock_ms: Any = None,
        local_fence_check: Any = None,
        grant_registry: Any = None,
        require_grants: bool = False,
    ) -> None:
        self._verifier = learner_verifier
        # Grant-bound evidence (sealed): the cited grants are looked up in the data authority's
        # durable records through this registry (`mesh.guards.intake.GrantScopeRegistry`).
        self._grants = grant_registry
        self._require_grants = bool(require_grants)
        # Deliveries accepted recently: digest of the signed bytes -> (result, items seen). One
        # signed delivery can carry several evidence items (a batch); each item counts once.
        self._accepted: "OrderedDict[bytes, tuple[EvidenceAuth, set[str]]]" = OrderedDict()
        # Check-and-spend of cited grants is serialised per participant: a grant belongs to one
        # participant, so two deliveries can only race for the same grant under the same stripe.
        self._spend_locks = tuple(threading.Lock() for _ in range(64))
        self._local_fence_check = local_fence_check
        self._clock_ms = clock_ms or (lambda: int(time.time() * 1000))
        self._lock = threading.Lock()
        self._hwm: "OrderedDict[str, int]" = OrderedDict()  # "<participant>/<incarnation>" -> highest accepted seq
        self._state_path: Path | None = (Path(state_dir) / "evidence_seq_hwm.json") if state_dir else None
        self._dirty = 0
        # Without saved state a restarted owner cannot know what it accepted: nothing signed before
        # this moment is taken (the learner signs a fresh delivery).
        self._floor_ms = int(self._clock_ms())
        self.counts: dict[str, int] = {}
        if self._state_path is not None and self._state_path.is_file():
            try:
                doc = json.loads(self._state_path.read_text(encoding="utf-8"))
                for k, v in (doc.get("hwm") or {}).items():
                    self._hwm[str(k)] = int(v)
                self._floor_ms = 0
            except Exception:
                pass

    def _count(self, key: str) -> None:
        self.counts[key] = self.counts.get(key, 0) + 1

    def _refuse(self, reason: str, **kw: Any) -> EvidenceAuth:
        with self._lock:
            self._count(reason)
        return EvidenceAuth(ok=False, reason=reason, **kw)

    def authenticate(
        self,
        *,
        auth_bytes: bytes | None,
        run_id: str,
        dest_composer: int,
        idempotency_key: str,
        payload_digest: bytes,
        named_participant: str | None = None,
        now_ms: int | None = None,
        item_id: str | None = None,
        expert_key: tuple[int, int] | None = None,
        claimed_assignments: int = 1,
    ) -> EvidenceAuth:
        """``item_id``: which evidence item of the signed delivery this is (a batch delivers many
        under one signature); the same item under the same signed bytes twice is a replay.
        ``expert_key`` and ``claimed_assignments``: what the cited grants must cover."""
        import hashlib

        from mesh.control import learner_tier as LT

        if self._verifier is None:
            return self._refuse("guard_retry_evidence_verifier_unavailable", retryable=True)
        if not auth_bytes:
            return self._refuse("guard_unauthenticated_evidence_unsigned")
        digest = hashlib.sha256(bytes(auth_bytes) + bytes(payload_digest)).digest()
        with self._lock:
            prior = self._accepted.get(digest)
        if prior is not None:
            res0, items = prior
            # Same order as below: the participant's spend lock, then the state lock.
            with self._spend_locks[hash(res0.participant_id) % len(self._spend_locks)]:
                with self._lock:
                    if item_id is None or str(item_id) in items:
                        self._count("guard_duplicate_replay")
                        return EvidenceAuth(ok=False, reason="guard_duplicate_replay", participant_id=res0.participant_id,
                                            incarnation=res0.incarnation, seq=res0.seq)
                    if named_participant is not None and str(named_participant) != res0.participant_id:
                        self._count("guard_evidence_names_other_participant")
                        return EvidenceAuth(ok=False, reason="guard_evidence_names_other_participant", participant_id=res0.participant_id,
                                            incarnation=res0.incarnation, strike_identity=res0.participant_id)
                if self._require_grants and expert_key is not None:
                    # A further item of the same signed delivery, for another expert: the cited
                    # grants are checked and spent for that expert too.
                    bad, _tokens = self._check_grants(res0.participant_id, res0.incarnation, res0.grant_ids, expert_key, dest_composer, claimed_assignments)
                    if bad is not None:
                        with self._lock:
                            self._count(bad.reason)
                        return bad
                with self._lock:
                    items.add(str(item_id))
                    self._count("accepted")
                return res0
        seq_out: list = []
        try:
            verified = LT.verify_expert_evidence_auth(
                bytes(auth_bytes),
                verifier=self._verifier,
                run_id=str(run_id),
                dest_composer=int(dest_composer),
                idempotency_key=str(idempotency_key),
                payload_digest=bytes(payload_digest),
                now_ms=now_ms,
                local_fence_check=self._local_fence_check,
                seq_out=seq_out,
            )
        except Exception:
            # Bad signature, wrong key, no live admitted session, stale, or bound to other bytes.
            return self._refuse("guard_unauthenticated_evidence_forged")
        pid = str(verified.participant_id)
        inc = int(verified.incarnation)
        pub = bytes(verified.node_pubkey)
        if named_participant is not None and str(named_participant) != pid:
            # Signed by an admitted participant, attributed to another: the signer answers for it.
            return self._refuse(
                "guard_evidence_names_other_participant", participant_id=pid, incarnation=inc,
                node_pubkey=pub, strike_identity=pid,
            )
        seq = seq_out[0] if seq_out else None
        cited = tuple(seq_out[1]) if len(seq_out) > 1 else ()
        if type(seq) is not int:
            return self._refuse("guard_retry_evidence_seq_missing", participant_id=pid, incarnation=inc, retryable=True)
        key = f"{pid}/{inc}"
        # Sequence check, grant check, grant spend and sequence update are ONE step for a
        # participant: a concurrent delivery of the same participant waits, then sees the
        # sequence and the spent grants this one left. Nothing is spent for a delivery that is
        # then refused as a replay.
        with self._spend_locks[hash(pid) % len(self._spend_locks)]:
            with self._lock:
                if self._floor_ms and seq // 1000 < self._floor_ms - 60_000 and key not in self._hwm:
                    self._count("guard_retry_evidence_before_owner_start")
                    return EvidenceAuth(ok=False, reason="guard_retry_evidence_before_owner_start",
                                        participant_id=pid, incarnation=inc, retryable=True)
                if seq <= self._hwm.get(key, 0):
                    self._count("guard_duplicate_replay")
                    return EvidenceAuth(ok=False, reason="guard_duplicate_replay", participant_id=pid, incarnation=inc, seq=seq)
            auth_tokens = 0
            if self._require_grants:
                bad, auth_tokens = self._check_grants(pid, inc, cited, expert_key, dest_composer, claimed_assignments)
                if bad is not None:
                    with self._lock:
                        self._count(bad.reason)
                    return bad
            with self._lock:
                self._hwm[key] = max(seq, self._hwm.get(key, 0))
                self._hwm.move_to_end(key)
                while len(self._hwm) > _MAX_IDENTITIES:
                    self._hwm.popitem(last=False)
                self._count("accepted")
                self._dirty += 1
                flush = self._dirty >= 64
                res = EvidenceAuth(ok=True, participant_id=pid, incarnation=inc, node_pubkey=pub, seq=seq, grant_ids=cited, auth_tokens=auth_tokens)
                self._accepted[digest] = (res, {str(item_id)} if item_id is not None else set())
                while len(self._accepted) > 4096:
                    self._accepted.popitem(last=False)
        if flush:
            self.save()
        return res

    def _check_grants(self, pid: str, inc: int, cited, expert_key, dest_composer: int, claimed_assignments: int) -> tuple[EvidenceAuth | None, int]:
        """Grant-bound evidence: the cited grants must be this participant's, completed, not used
        before for this expert, and cover the claimed assignments; the record decides. Spends them
        for this expert and returns ``(None, tokens the grants authorize)``, or ``(refusal, 0)``.
        The caller holds the participant's spend lock (or the state lock)."""
        if self._grants is None:
            return EvidenceAuth(ok=False, reason="guard_retry_grant_unavailable", participant_id=pid, incarnation=inc, retryable=True), 0
        lay, exp = (int(expert_key[0]), int(expert_key[1])) if expert_key is not None else (-1, int(dest_composer))
        n = max(1, int(claimed_assignments))
        gv = self._grants.verify_expert_grant_ids(pid, lay, exp, tuple(cited), claimed_assignments=n, require_grant_ids=True)
        if not gv.ok:
            why = str(gv.reason).split(":", 1)[0]
            soft = bool(gv.retryable) or why.startswith("guard_retry_")
            return EvidenceAuth(ok=False, reason=why, participant_id=pid, incarnation=inc, retryable=soft, strike_identity=("" if soft else pid)), 0
        self._grants.consume_expert_work(pid, layer=lay, expert=exp, assignments=n, grant_ids=tuple(cited))
        return None, int(gv.auth_tokens)

    def save(self) -> None:
        if self._state_path is None:
            return
        with self._lock:
            doc = {"v": 1, "hwm": dict(self._hwm)}
            self._dirty = 0
        tmp = self._state_path.with_suffix(".tmp")
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(doc), encoding="utf-8")
        os.replace(tmp, self._state_path)

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {"counts": dict(self.counts), "identities": len(self._hwm)}


def authenticator_for_owner(
    run_object: Mapping[str, Any] | None,
    learner_verifier: Any,
    *,
    state_dir: str | os.PathLike | None = None,
    local_fence_check: Any = None,
    control_store: Any = None,
) -> OwnerEvidenceAuthenticator | None:
    """The owner's authenticator, or ``None`` when the sealed block does not ask for it.

    With grant-bound weights sealed as well, evidence must cite completed grants; the owner looks
    them up through ``control_store`` (default: `owner_control_store`).
    """
    if not required(run_object):
        return None
    from mesh.control import update_guards as UG

    pol = UG.UpdateGuardsPolicy.from_run_object(run_object)
    registry = None
    need = bool(pol is not None and pol.enforce_grant_scope and pol.require_grant_ids)
    if need:
        store = control_store if control_store is not None else owner_control_store(run_object)
        if store is not None:
            from mesh.guards.intake import GrantScopeRegistry

            registry = GrantScopeRegistry()
            registry.attach_control_store(store, run_object, tokens_per_step=int(pol.tokens_per_step))
            registry.retention_tokens = int(pol.grant_record_retention_tokens)
            registry.has_synced = True  # every cited grant is resolved by point lookup
        else:
            import logging

            logging.getLogger(__name__).error(
                "ALARM update_guards: grant-bound expert evidence is sealed but this owner has no control store configured "
                "(MESH_OPEN_ADMISSION_ETCD_ENDPOINTS): every evidence delivery will be refused (retryably, without strikes)")
    return OwnerEvidenceAuthenticator(learner_verifier, state_dir=state_dir, local_fence_check=local_fence_check,
                                      grant_registry=registry, require_grants=need)
